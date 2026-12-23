#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "command.h"
#include "devices.h"
#include "exchange.h"
#include "gpu.h"
#include "graph.h"
#include "net.h"
#include "pipelinecache.h"
#include "yuv.h"

#include "yuv_in.comp.hex.h"
#include "yuv_out.comp.hex.h"

#if _WIN32
#include <windows.h>
#define EXPORT extern "C" __declspec(dllexport)
#else
#include <dlfcn.h>
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

template <class Base>
struct Watched : Base {
    using Base::Base;
    using Base::fastFree;
    using Base::fastMalloc;
    bool lost = false;
    size_t live = 0;
    std::atomic<size_t> peak { 0 };

    ncnn::VkBufferMemory* fastMalloc(size_t size) override
    {
        ncnn::VkBufferMemory* ptr = Base::fastMalloc(size);
        if (!ptr)
            lost = true;
        else {
            live += ptr->capacity;
            peak = std::max(peak.load(), live);
        }
        return ptr;
    }

    void fastFree(ncnn::VkBufferMemory* ptr) override
    {
        live -= ptr->capacity;
        Base::fastFree(ptr);
    }
};

// what one frame in work owns
struct Slot {
    Watched<ncnn::VkBlobAllocator> blobs;
    ncnn::VkCompute cmd;
    std::unique_ptr<Exchange> uploads[2], download;

    explicit Slot(const ncnn::VulkanDevice* gpu)
        : blobs(gpu)
        , cmd(gpu)
    {
    }

    Exchange& exchange(std::unique_ptr<Exchange>& kept, const ncnn::VulkanDevice* gpu, int size, Exchange::Way way)
    {
        if (!kept)
            kept = std::make_unique<Exchange>(gpu, size, way);
        return *kept;
    }
};

enum { DONE, FAILED, STARVED };

// windows resets a gpu after 2 s on one submit, 4 GMAC take 0.5 s at 8 GMAC/s
constexpr int64_t SUBMIT_MACS = 4LL << 30;

thread_local char failure[512];
// the nvidia driver loses the gpu when frames run on several queues, also from two rifes
std::mutex lock;
std::map<int, std::mutex> queues;
// the last ncnn log line tells why a call failed
thread_local char logged[512];

void set_text(char (&dst)[512], const char* text) noexcept
{
    if (!text) {
        dst[0] = '\0';
        return;
    }
    const size_t n = std::min(std::strlen(text), sizeof(dst) - 1);
    std::memcpy(dst, text, n);
    dst[n] = '\0';
}

// nvenc and the motion search use cuda device 0
bool cuda_uuid(uint8_t (&uuid)[16])
{
#if _WIN32
    HMODULE library = LoadLibraryA("nvcuda.dll");
    const auto find = [&](const char* name) { return library ? (void*)GetProcAddress(library, name) : nullptr; };
#else
    void* library = dlopen("libcuda.so.1", RTLD_LAZY);
    const auto find = [&](const char* name) { return library ? dlsym(library, name) : nullptr; };
#endif
    const auto init = (int (*)(unsigned))find("cuInit");
    const auto get = (int (*)(int*, int))find("cuDeviceGet");
    const auto ask = (int (*)(uint8_t*, int))find("cuDeviceGetUuid");
    int device = 0;
    return init && get && ask && init(0) == 0 && get(&device, 0) == 0 && ask(uuid, device) == 0;
}

std::vector<int> ranked()
{
    uint8_t wanted[16];
    const bool known = cuda_uuid(wanted);
    const int count = ncnn::get_gpu_count();
    struct Candidate {
        int index;
        bool cuda;
        uint64_t score;
    };
    std::vector<Candidate> list;
    list.reserve(count);
    for (int index = 0; index < count; index++) {
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(index);
        VkPhysicalDeviceIDProperties id = {};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2KHR properties = {};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR;
        properties.pNext = &id;
        ncnn::vkGetPhysicalDeviceProperties2KHR(info.physicalDevice(), &properties);
        const bool cuda = known && memcmp(id.deviceUUID, wanted, sizeof(wanted)) == 0;
        const VkPhysicalDeviceMemoryProperties& memory = info.physicalDeviceMemoryProperties();
        uint64_t largest = 0;
        for (uint32_t heap = 0; heap < memory.memoryHeapCount; heap++) {
            if (memory.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                largest = std::max<uint64_t>(largest, memory.memoryHeaps[heap].size);
        }
        const uint64_t kind = info.type() == 0 ? 2 : info.type() == 1 ? 1 : 0;
        list.push_back({ index, cuda, (kind << 60) | (largest & ((uint64_t(1) << 60) - 1)) });
    }
    std::stable_sort(list.begin(), list.end(), [](const Candidate& a, const Candidate& b) {
        if (a.cuda != b.cuda)
            return a.cuda;
        return a.score > b.score;
    });
    std::vector<int> order;
    order.reserve(list.size());
    for (const auto& candidate : list)
        order.push_back(candidate.index);
    return order;
}

struct Held {
    int id = 0;
    // the picture of the frame, and after it the features
    ncnn::VkMat mat;
    bool ready = false, failed = false;
};

struct Rife : YuvLayout {
    ncnn::VulkanDevice* gpu = nullptr;
    std::mutex* queue = nullptr;
    ncnn::Option opt;
    Graph graph;
    std::filesystem::path pending_cache;
    // two frames keep the gpu busy, one runs alone after the gpu ran out of memory
    std::mutex busy;
    std::condition_variable room;
    int working = 0;
    bool solo = false;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<Slot*> idle;
    uint32_t heap = 0;
    std::atomic<bool> dead { false };
    ncnn::Pipeline* in = nullptr;
    ncnn::Pipeline* out = nullptr;
    int padding = 32;
    // guards the frames and their allocator
    std::mutex cache;
    std::condition_variable settled;
    std::vector<std::shared_ptr<Held>> held;
    ncnn::VkAllocator* kept = nullptr;

    struct Turn {
        Rife& rife;
        const bool alone;
        Slot* const slot;

        Turn(Rife& rife, bool alone)
            : rife(rife)
            , alone(alone)
            , slot(rife.enter(alone))
        {
        }

        ~Turn() { rife.leave(slot, alone); }
    };

    ~Rife()
    {
        held.clear();
        delete kept;
        delete in;
        delete out;
    }

    size_t available() const
    {
        if (!gpu->info.support_VK_EXT_memory_budget())
            return std::max<int64_t>(0, (int64_t)gpu->get_heap_budget() * 1024 * 1024 - (int64_t)reserved());
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2KHR properties = {};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2_KHR;
        properties.pNext = &budget;
        ncnn::vkGetPhysicalDeviceMemoryProperties2KHR(gpu->info.physicalDevice(), &properties);
        return budget.heapBudget[heap] > budget.heapUsage[heap] ? budget.heapBudget[heap] - budget.heapUsage[heap] : 0;
    }

    size_t reserved() const
    {
        size_t bytes = 0;
        for (const auto& slot : slots)
            bytes += slot->blobs.peak;
        return bytes;
    }

    // a second frame needs the most a slot held, less what this one holds
    Slot* enter(bool alone)
    {
        std::unique_lock<std::mutex> hold(busy);
        room.wait(hold, [&] {
            if (solo || (alone ? working > 0 : working >= 2))
                return false;
            if (alone || working == 0)
                return true;
            size_t most = 0, own = 0;
            for (const auto& slot : slots)
                most = std::max(most, slot->blobs.peak.load());
            for (const Slot* slot : idle)
                own = std::max(own, slot->blobs.peak.load());
            return available() >= most - own;
        });
        if (idle.empty()) {
            slots.push_back(std::make_unique<Slot>(gpu));
            idle.push_back(slots.back().get());
        }
        const auto best = std::max_element(idle.begin(), idle.end(), [](const Slot* a, const Slot* b) { return a->blobs.peak < b->blobs.peak; });
        Slot* slot = *best;
        idle.erase(best);
        slot->blobs.lost = false;
        working++;
        solo = alone;
        return slot;
    }

    void leave(Slot* slot, bool alone)
    {
        slot->cmd.reset();
        {
            const std::lock_guard<std::mutex> hold(busy);
            working--;
            if (alone)
                solo = false;
            idle.push_back(slot);
        }
        room.notify_all();
    }

    void trim()
    {
        const std::lock_guard<std::mutex> turns(busy);
        {
            const std::lock_guard<std::mutex> hold(cache);
            held.clear();
        }
        kept->clear();
        for (const auto& slot : slots) {
            slot->blobs.clear();
            slot->uploads[0].reset();
            slot->uploads[1].reset();
            slot->download.reset();
        }
    }

    ncnn::Pipeline* pipeline(const char* data, int size, int x, int y, int z)
    {
        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(data, size, opt, spirv))
            return nullptr;
        ncnn::Pipeline* pipeline = new ncnn::Pipeline(gpu);
        pipeline->set_optimal_local_size_xyz(x, y, z);
        pipeline->create(spirv.data(), spirv.size() * 4, {});
        return pipeline;
    }

    bool load(const std::string& folder, int index, bool first)
    {
        {
            const std::lock_guard<std::mutex> guard(lock);
            queue = &queues[index];
        }
        const std::lock_guard<std::mutex> hold(*queue);
        gpu = ncnn::get_gpu_device(index);
        if (!gpu)
            return false;
        opt.use_vulkan_compute = true;
        // the shaders of the graph read halves only from fp16 storage
        opt.use_fp16_storage = opt.use_fp16_packed = gpu->info.support_fp16_storage();
        // amd and intel gpus do fp16 math at up to twice the rate of fp32
        opt.use_fp16_arithmetic = true;
        opt.use_int8_storage = false;
        // the gemm kernels on cooperative matrices beat winograd
        opt.use_winograd_convolution = !gpu->info.support_cooperative_matrix();
        // what ncnn does to the options of a net
        opt.use_fp16_packed = opt.use_fp16_packed && gpu->info.support_fp16_packed();
        opt.use_fp16_uniform = opt.use_fp16_uniform && gpu->info.support_fp16_uniform();
        opt.use_fp16_arithmetic = opt.use_fp16_arithmetic && gpu->info.support_fp16_arithmetic() && (opt.use_fp16_packed || opt.use_fp16_storage);
        opt.use_fp16_uniform = opt.use_fp16_uniform && opt.use_fp16_arithmetic;
        opt.use_cooperative_matrix = opt.use_cooperative_matrix && gpu->info.support_cooperative_matrix();
        opt.use_subgroup_ops = opt.use_subgroup_ops && gpu->info.support_subgroup_ops();
        opt.use_shader_local_memory = opt.use_shader_local_memory && gpu->info.type() == 0;
        const VkPhysicalDeviceMemoryProperties& memory = gpu->info.physicalDeviceMemoryProperties();
        VkDeviceSize largest = 0;
        for (uint32_t index = 0; index < memory.memoryHeapCount; index++) {
            if ((memory.memoryHeaps[index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && memory.memoryHeaps[index].size > largest) {
                largest = memory.memoryHeaps[index].size;
                heap = index;
            }
        }
        const auto path = std::filesystem::u8path(folder) / (first ? "vulkan-3.cache" : "vulkan-3-" + std::to_string(index) + ".cache");
        if (!gpu->info.bug_corrupted_online_pipeline_cache() && gpu->get_pipeline_cache()->load_cache(path.c_str()) != 0)
            pending_cache = path;
        logged[0] = '\0';
        // the newer models take the picture in larger steps of size
        padding = folder.find("rife-v4.25-lite") != std::string::npos ? 128
            : folder.find("rife-v4.25") != std::string::npos || folder.find("rife-v4.26") != std::string::npos ? 64
            : 32;
        in = pipeline(yuv_in_comp_data, sizeof(yuv_in_comp_data), 8, 8, 1);
        out = pipeline(yuv_out_comp_data, sizeof(yuv_out_comp_data), 64, 1, 1);
        kept = new ncnn::VkBlobAllocator(gpu);
        if (!in || !out)
            return false;
        try {
            graph.load(std::filesystem::u8path(folder), gpu, opt);
        } catch (const std::runtime_error& error) {
            set_text(failure, error.what());
            return false;
        }
        return true;
    }

    void prepare(int w, int h, int matrix, bool full, bool yuv444, int bits)
    {
        trim();
        layout(w, h, matrix, full, yuv444, bits);
        {
            // lowering uploads weights and tables
            const std::lock_guard<std::mutex> hold(*queue);
            graph.lower((w + padding - 1) / padding * padding, (h + padding - 1) / padding * padding);
            if (!pending_cache.empty()) {
                gpu->get_pipeline_cache()->save_cache(pending_cache.c_str());
                pending_cache.clear();
                logged[0] = '\0';
            }
        }
    }

    int process(const Picture& first, const Picture& second, float time, const Picture& output)
    {
        failure[0] = '\0';
        logged[0] = '\0';
        if (dead) {
            set_text(failure, "the gpu stopped responding");
            return 1;
        }
        int code = run(first, second, time, output, false);
        if (code == STARVED)
            code = run(first, second, time, output, true);
        if (dead)
            set_text(failure, "the gpu stopped responding");
        else if (code == STARVED)
            set_text(failure, "not enough gpu memory");
        else if (code == FAILED)
            set_text(failure, "rife could not render the frame");
        return code != DONE;
    }

    int run(const Picture& first, const Picture& second, float time, const Picture& output, bool alone)
    {
        const int wide = (width + padding - 1) / padding * padding;
        const int high = (height + padding - 1) / padding * padding;
        const Picture* pictures[2] = { &first, &second };

        // the turn ends last, after this frame left the allocators
        const Turn turn(*this, alone);
        if (alone)
            trim();
        Slot& slot = *turn.slot;
        ncnn::Option options = opt;
        options.blob_vkallocator = &slot.blobs;
        options.workspace_vkallocator = &slot.blobs;
        const size_t element = options.use_fp16_storage ? 2u : 4u;
        ncnn::VkCompute& cmd = slot.cmd;

        std::shared_ptr<Held> frames[2];
        bool fresh[2] = {}, empty = false;
        ncnn::VkMat mats[2];
        // the tensors of the net, which hold the frames too
        std::vector<ncnn::VkMat> tensors;
        {
            const std::lock_guard<std::mutex> hold(cache);
            for (int index = 0; index < 2; index++) {
                const auto found = std::find_if(held.begin(), held.end(), [&](const auto& frame) { return frame->id == pictures[index]->id; });
                if (found != held.end()) {
                    frames[index] = *found;
                    held.erase(found);
                } else {
                    frames[index] = std::make_shared<Held>();
                    frames[index]->id = pictures[index]->id;
                    frames[index]->mat.create(wide, high, graph.channels(), element, 1, kept);
                    empty |= frames[index]->mat.empty();
                    fresh[index] = true;
                }
                held.push_back(frames[index]);
                mats[index] = frames[index]->mat;
            }
            while (held.size() > 4)
                held.erase(held.begin());
        }
        // the allocator holds only these frames, so free them under the lock
        const auto finish = [&](bool done) {
            const std::lock_guard<std::mutex> hold(cache);
            tensors.clear();
            for (int index = 0; index < 2; index++) {
                if (fresh[index]) {
                    if (!done) {
                        frames[index]->failed = true;
                        held.erase(std::remove(held.begin(), held.end(), frames[index]), held.end());
                    }
                }
                mats[index].release();
                frames[index].reset();
            }
            settled.notify_all();
        };
        const auto fail = [&](int code) {
            finish(false);
            return code;
        };
        if (empty)
            return fail(STARVED);
        const auto packed = [&](Exchange& exchange) { return ncnn::VkMat(packed_size / 4, &exchange.block, (size_t)4u, 1, &slot.blobs); };

        Exchange* download = nullptr;
        try {
            // what the first submit waits for
            std::vector<Exchange*> uploads;
            // ready after its convert or make call, which the first submit waits for
            bool waited = false, gone = false;
            const auto settle = [&] {
                std::unique_lock<std::mutex> hold(cache);
                settled.wait(hold, [&] {
                    for (int index = 0; index < 2; index++) {
                        const Held& frame = *frames[index];
                        if (frame.failed)
                            return true;
                        if (!fresh[index] && !(index == 1 && frames[1] == frames[0]) && !frame.ready)
                            return false;
                    }
                    return true;
                });
                return frames[0]->failed || frames[1]->failed;
            };
            const auto submit = [&](bool more) {
                if (!std::exchange(waited, true) && (gone = settle()))
                    return 1;
                bool sent = true;
                {
                    const std::lock_guard<std::mutex> hold(*queue);
                    std::vector<VkSemaphore> copied;
                    for (Exchange* upload : std::exchange(uploads, {})) {
                        sent = sent && upload->submit();
                        copied.push_back(upload->handed);
                    }
                    sent = sent && cmd.submit(copied, more ? 0 : download->handed) == 0 && (more || download->submit());
                }
                // the barriers of this submit also order the later ones of the other lane
                if (sent && !more) {
                    const std::lock_guard<std::mutex> hold(cache);
                    for (int index = 0; index < 2; index++)
                        frames[index]->ready |= fresh[index];
                    settled.notify_all();
                }
                if (!sent || cmd.wait() || !(more || download->wait())) {
                    dead = true;
                    return 1;
                }
                if (more)
                    cmd.reset();
                return 0;
            };
            const auto flush = [&] { return submit(true); };
            const int64_t budget = gpu->info.type() == 0 && opt.use_cooperative_matrix && opt.use_fp16_arithmetic ? 64LL << 30 : SUBMIT_MACS;
            int64_t work = 0;
            ncnn::VkMat result;
            try {
                for (int index = 0; index < 2; index++) {
                    if (!fresh[index])
                        continue;
                    Exchange& upload = slot.exchange(slot.uploads[index], gpu, packed_size, Exchange::TO_GPU);
                    pack(*pictures[index], upload.bytes, true);
                    uploads.push_back(&upload);
                    std::vector<ncnn::vk_constant_type> constants(16);
                    constants[15].i = depth;
                    const int sizes[8] = { width, height, planes[1], planes[2], half, wide, high, (int)mats[index].cstep };
                    for (int i = 0; i < 8; i++)
                        constants[i].i = sizes[i];
                    for (int i = 0; i < 7; i++)
                        constants[8 + i].f = color[i];
                    ncnn::VkMat dispatcher;
                    dispatcher.w = wide;
                    dispatcher.h = high;
                    dispatcher.c = 1;
                    cmd.record_pipeline(in, { packed(upload), mats[index] }, constants, dispatcher);
                    if (graph.frame.steps.empty())
                        continue;
                    // the net sees the picture alone, and writes the features after it
                    tensors.assign(graph.frame.tensors, ncnn::VkMat());
                    tensors[0] = mats[index];
                    tensors[0].c = 3;
                    tensors[graph.frame.output] = mats[index];
                    if (graph.run(graph.frame, tensors, 0.f, cmd, options, flush, work, budget))
                        return fail(slot.blobs.lost || gone ? STARVED : FAILED);
                }
                tensors.assign(graph.pair.tensors, ncnn::VkMat());
                tensors[0] = mats[0];
                tensors[1] = mats[1];
                if (graph.run(graph.pair, tensors, time, cmd, options, flush, work, budget))
                    return fail(slot.blobs.lost || gone ? STARVED : FAILED);
                result = tensors[graph.pair.output];
                tensors.clear();
                download = &slot.exchange(slot.download, gpu, packed_size, Exchange::TO_CPU);
            } catch (const Lost&) {
                return fail(STARVED);
            }

            for (int chroma = depth > 8 || !half; chroma < 2; chroma++) {
                std::vector<ncnn::vk_constant_type> constants(17);
                constants[16].i = depth;
                const int sizes[8] = { width, height, (int)result.cstep, result.w, chroma, planes[1], planes[2], half };
                for (int i = 0; i < 8; i++)
                    constants[i].i = sizes[i];
                constants[8].f = color[0];
                for (int i = 0; i < 7; i++)
                    constants[9 + i].f = color[7 + i];
                ncnn::VkMat dispatcher;
                const int count = chroma ? (width >> half) * (height >> half) : width * height;
                const int per = depth > 8 ? 2 : 4;
                const int words = (count + per - 1) / per;
                dispatcher.w = std::min(words, 65536);
                dispatcher.h = (words + 65535) / 65536;
                dispatcher.c = 1;
                cmd.record_pipeline(out, { result, packed(*download) }, constants, dispatcher);
            }
            if (submit(false))
                return fail(gone ? STARVED : FAILED);
        } catch (const std::bad_alloc&) {
            return fail(FAILED);
        }
        finish(true);
        pack(output, download->bytes, false);
        return DONE;
    }
};

struct Group : Devices<Rife> {
    std::string models;
    std::vector<int> fallback;
};
std::set<Group*> alive;

// ncnn destroys the gpu at exit, and the nvidia driver corrupted its heap when pipelines were still alive then
void release()
{
    const std::lock_guard<std::mutex> guard(lock);
    for (Group* rife : alive)
        delete rife;
    alive.clear();
}

}

extern "C" void rife_log(const char* format, ...)
{
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(logged, sizeof logged, format, arguments);
    va_end(arguments);
}

// an exception must not leave the library, the app gets the error
template <class F>
auto guard(F body, decltype(body()) error) noexcept -> decltype(body())
{
    try {
        return body();
    } catch (const std::bad_alloc&) {
        set_text(failure, "not enough memory");
    } catch (const Lost&) {
        set_text(failure, "vulkan gpu lost or out of memory");
    } catch (const std::exception& e) {
        set_text(failure, e.what());
    } catch (...) {
        set_text(failure, "rife gpu operation failed");
    }
    return error;
}

namespace {

struct VkDeviceId {
    int index = -1;
    bool has_uuid = false;
    uint8_t uuid[16] = {};
    bool has_pci = false;
    uint32_t pci[4] = {};
};

// VK_EXT_pci_bus_info layout (spec 1.0, structure type 1000212000)
struct VkPciBusInfoExt {
    VkStructureType sType;
    void* pNext;
    uint32_t domain;
    uint32_t bus;
    uint32_t device;
    uint32_t function;
};

bool has_device_ext(VkPhysicalDevice phys, const char* name)
{
    if (!ncnn::vkEnumerateDeviceExtensionProperties)
        return false;
    uint32_t count = 0;
    if (ncnn::vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, nullptr) != VK_SUCCESS || count == 0)
        return false;
    std::vector<VkExtensionProperties> exts(count);
    if (ncnn::vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, exts.data()) != VK_SUCCESS)
        return false;
    for (const auto& ext : exts) {
        if (std::strcmp(ext.extensionName, name) == 0)
            return true;
    }
    return false;
}

VkDeviceId query_vk_id(int index)
{
    VkDeviceId out;
    out.index = index;
    if (!ncnn::vkGetPhysicalDeviceProperties2KHR)
        return out;
    const ncnn::GpuInfo& info = ncnn::get_gpu_info(index);
    VkPhysicalDevice phys = info.physicalDevice();
    VkPhysicalDeviceIDProperties id = {};
    id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPciBusInfoExt pci = {};
    const bool want_pci = has_device_ext(phys, "VK_EXT_pci_bus_info");
    if (want_pci) {
        pci.sType = (VkStructureType)1000212000;
        id.pNext = &pci;
    }
    VkPhysicalDeviceProperties2KHR properties = {};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR;
    properties.pNext = &id;
    ncnn::vkGetPhysicalDeviceProperties2KHR(phys, &properties);
    for (uint8_t b : id.deviceUUID) {
        if (b != 0) {
            out.has_uuid = true;
            break;
        }
    }
    if (out.has_uuid)
        std::memcpy(out.uuid, id.deviceUUID, sizeof(out.uuid));
    if (want_pci) {
        out.has_pci = true;
        out.pci[0] = pci.domain;
        out.pci[1] = pci.bus;
        out.pci[2] = pci.device;
        out.pci[3] = pci.function;
    }
    return out;
}

std::vector<int> match_vk_keys(const std::vector<int>& order, const char* const* keys, int count)
{
    std::vector<VkDeviceId> ids;
    ids.reserve(order.size());
    for (int index : order)
        ids.push_back(query_vk_id(index));
    std::vector<int> picked;
    for (int i = 0; i < count; i++) {
        const char* raw = keys ? keys[i] : nullptr;
        const GpuKey key = parse_gpu_key(raw);
        int matched = -1;
        if (key.kind == GpuKey::UUID) {
            for (const auto& dev : ids) {
                if (dev.has_uuid && std::memcmp(dev.uuid, key.uuid, sizeof(key.uuid)) == 0) {
                    matched = dev.index;
                    break;
                }
            }
        } else if (key.kind == GpuKey::PCI) {
            for (const auto& dev : ids) {
                if (dev.has_pci && std::memcmp(dev.pci, key.pci, sizeof(key.pci)) == 0) {
                    matched = dev.index;
                    break;
                }
            }
        } else if (key.kind == GpuKey::RANK) {
            if (key.rank >= 0 && (size_t)key.rank < order.size())
                matched = order[(size_t)key.rank];
        }
        if (matched < 0) {
            std::fprintf(stderr, "precotti: vulkan gpu key '%s' did not match\n", raw ? raw : "");
            continue;
        }
        if (std::find(picked.begin(), picked.end(), matched) == picked.end())
            picked.push_back(matched);
    }
    return picked;
}

}

EXPORT void* rife_create_on(const char* models, const char* const* keys, int count)
{
    return guard([&]() -> void* {
        failure[0] = '\0';
        ncnn::create_gpu_instance();
        if (ncnn::get_gpu_count() == 0) {
            set_text(failure, "rife needs a vulkan gpu");
            return nullptr;
        }
        logged[0] = '\0';
        // exit handlers run in reverse, so this one runs before the one of ncnn
        static const int registered = atexit(release);
        (void)registered;
        auto group = std::make_unique<Group>();
        group->models = models ? models : "";
        auto candidates = ranked();
        const std::vector<int> chosen = (keys && count > 0) ? match_vk_keys(candidates, keys, count) : std::vector<int> {};
        if (!chosen.empty()) {
            for (size_t i = 0; i < chosen.size(); i++) {
                auto rife = std::make_unique<Rife>();
                if (guard([&] { return rife->load(group->models, chosen[i], i == 0); }, false))
                    group->add(std::move(rife));
            }
        } else {
            for (size_t i = 0; i < candidates.size(); i++) {
                auto rife = std::make_unique<Rife>();
                if (guard([&] { return rife->load(group->models, candidates[i], true); }, false)) {
                    group->add(std::move(rife));
                    group->fallback.assign(candidates.begin() + (ptrdiff_t)i + 1, candidates.end());
                    break;
                }
            }
        }
        if (!group->count()) {
            if (failure[0] == '\0')
                set_text(failure, "rife could not load its model on the gpu");
            return nullptr;
        }
        const std::lock_guard<std::mutex> hold(lock);
        alive.insert(group.get());
        return group.release();
    }, nullptr);
}

EXPORT void* rife_create(const char* models)
{
    return rife_create_on(models, nullptr, 0);
}

// the app calls it before exit, so no gpu call runs at unload
EXPORT void rife_shutdown()
{
    release();
    ncnn::destroy_gpu_instance();
}

// the model is lowered for the size of the picture
EXPORT int rife_prepare_depth(void* rife, int width, int height, int matrix, int full, int yuv444, int bits, void (*)(void*, float), void*)
{
    return guard(
        [&] {
            if (bits != 8 && bits != 10 && bits != 12 && bits != 16)
                return 0;
            auto& group = *(Group*)rife;
            auto init = [&](Rife& engine) {
                return guard(
                    [&] {
                        engine.prepare(width, height, matrix, full, yuv444, bits);
                        return 2;
                    },
                    0);
            };
            if (group.prepare(init) == 0)
                return 0;
            while (!group.fallback.empty()) {
                const int index = group.fallback.front();
                group.fallback.erase(group.fallback.begin());
                group.clear();
                auto engine = std::make_unique<Rife>();
                if (!guard([&] { return engine->load(group.models.c_str(), index, true); }, false))
                    continue;
                group.add(std::move(engine));
                if (group.prepare(init) == 0)
                    return 0;
            }
            group.clear();
            return 1;
        },
        1);
}

EXPORT int rife_prepare(void* rife, int width, int height, int bt601, int full, int yuv444, void (*report)(void*, float), void* user)
{
    return rife_prepare_depth(rife, width, height, bt601, full, yuv444, 8, report, user);
}

EXPORT int rife_process(void* rife, const Picture* first, const Picture* second, float time, const Picture* output)
{
    return ((Group*)rife)->process(first->id, [&](Rife& engine) { return guard([&] { return engine.process(*first, *second, time, *output); }, 1); });
}

EXPORT int rife_devices(void* rife, int* slots)
{
    auto& group = *(Group*)rife;
    *slots = group.capacity();
    return group.count();
}

EXPORT void rife_destroy(void* rife)
{
    const std::lock_guard<std::mutex> guard(lock);
    alive.erase((Group*)rife);
    delete (Group*)rife;
}

EXPORT const char* rife_error()
{
    static thread_local char text[1028];
    if (logged[0] == '\0' || failure[0] == '\0')
        return failure;
    snprintf(text, sizeof text, "%s: %s", failure, logged);
    return text;
}
