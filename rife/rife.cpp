#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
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
        if (size > this->vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange)
            return nullptr;
        ncnn::VkBufferMemory* ptr = Base::fastMalloc(size);
        if (!ptr)
            lost = true;
        else {
            // the last shader can still read what the block held before
            ptr->access_flags = VK_ACCESS_SHADER_WRITE_BIT;
            ptr->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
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
    // the blocks of the net, by tensor
    std::map<int, std::vector<std::unique_ptr<Texture>>> textures;
    std::atomic<size_t> textures_size { 0 };
    std::optional<Download> download;
    // the images of the frame, until ncnn has let go of them
    std::deque<ncnn::VkImageMemory> images;
    ncnn::VkCompute cmd;

    explicit Slot(const ncnn::VulkanDevice* gpu)
        : blobs(gpu)
        , cmd(gpu)
    {
    }

    size_t size() const
    {
        return blobs.peak + textures_size;
    }

    ncnn::VkImageMat image(const Texture& texture, bool written)
    {
        images.push_back(texture.state(written));
        return ncnn::VkImageMat(texture.w, texture.h, &images.back(), (size_t)4u, 1, nullptr);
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
    Upload upload;
    std::optional<Texture> features;
    bool ready = false, failed = false;

    Held(const ncnn::VulkanDevice* gpu, const YuvLayout& layout, const Graph& graph)
        : upload(gpu, layout)
    {
        if (graph.has_features()) {
            const Leaf& made = graph.frame.spreads[0];
            features.emplace(gpu, made.w, made.h, Graph::formats(made)[0], Texture::SHADER);
        }
    }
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
    int padding = 32;
    // guards the frames
    std::mutex cache;
    std::condition_variable settled;
    std::vector<std::shared_ptr<Held>> held;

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
            bytes += slot->size();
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
                most = std::max(most, slot->size());
            for (const Slot* slot : idle)
                own = std::max(own, slot->size());
            return available() >= most - own;
        });
        if (idle.empty()) {
            slots.push_back(std::make_unique<Slot>(gpu));
            idle.push_back(slots.back().get());
        }
        const auto best = std::max_element(idle.begin(), idle.end(), [](const Slot* a, const Slot* b) { return a->size() < b->size(); });
        Slot* slot = *best;
        idle.erase(best);
        slot->blobs.lost = false;
        working++;
        solo = alone;
        return slot;
    }

    void leave(Slot* slot, bool alone)
    {
        if (slot->cmd.reset())
            dead = true;
        slot->images.clear();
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
        for (const auto& slot : slots) {
            slot->blobs.clear();
            slot->blobs.peak = 0;
            slot->textures.clear();
            slot->textures_size = 0;
            slot->download.reset();
        }
    }

    // a frame that no lane reads makes room for the next one
    std::shared_ptr<Held> recycled()
    {
        const auto found = held.size() < 4 ? held.end() : std::find_if(held.begin(), held.end(), [](const auto& frame) { return frame.use_count() == 1; });
        if (found == held.end())
            return std::make_shared<Held>(gpu, *this, graph);
        const std::shared_ptr<Held> frame = *found;
        held.erase(found);
        frame->ready = false;
        return frame;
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
        opt.vulkan_device_index = index;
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
        const auto path = std::filesystem::u8path(folder) / (first ? "vulkan-5.cache" : "vulkan-5-" + std::to_string(index) + ".cache");
        if (!gpu->info.bug_corrupted_online_pipeline_cache() && gpu->get_pipeline_cache()->load_cache(path.c_str()) != 0)
            pending_cache = path;
        logged[0] = '\0';
        // the newer models take the picture in larger steps of size
        padding = folder.find("rife-v4.25-lite") != std::string::npos ? 128
            : folder.find("rife-v4.25") != std::string::npos || folder.find("rife-v4.26") != std::string::npos ? 64
            : 32;
        try {
            graph.load(std::filesystem::u8path(folder), gpu, opt);
        } catch (const std::runtime_error& error) {
            set_text(failure, error.what());
            return false;
        }
        return true;
    }

    void prepare(int w, int h, int matrix, bool full, bool yuv444, int bits, int ratio)
    {
        trim();
        layout(w, h, matrix, full, yuv444, bits, ratio);
        {
            // lowering uploads weights
            const std::lock_guard<std::mutex> hold(*queue);
            const int step = padding * shrink;
            graph.lower(*this, (w + step - 1) / step * padding, (h + step - 1) / step * padding);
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
        if (code == STARVED && !dead)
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
        const Picture* pictures[2] = { &first, &second };

        // the turn ends last, after this frame left the allocators
        const Turn turn(*this, alone);
        if (dead)
            return FAILED;
        if (alone)
            trim();
        Slot& slot = *turn.slot;
        ncnn::Option options = opt;
        options.blob_vkallocator = &slot.blobs;
        options.workspace_vkallocator = &slot.blobs;
        ncnn::VkCompute& cmd = slot.cmd;

        std::shared_ptr<Held> frames[2];
        bool fresh[2] = {};

        const auto finish = [&](bool done) {
            const std::lock_guard<std::mutex> hold(cache);
            for (int index = 0; index < 2; index++) {
                if (fresh[index] && !done) {
                    frames[index]->failed = true;
                    held.erase(std::remove(held.begin(), held.end(), frames[index]), held.end());
                }
                frames[index].reset();
            }
            settled.notify_all();
        };
        const auto fail = [&](int code) {
            finish(false);
            return code;
        };
        try {
            {
                const std::lock_guard<std::mutex> hold(cache);
                for (int index = 0; index < 2; index++) {
                    const auto found = std::find_if(held.begin(), held.end(), [&](const auto& frame) { return frame->id == pictures[index]->id; });
                    if (found != held.end()) {
                        frames[index] = *found;
                        held.erase(found);
                    } else {
                        frames[index] = recycled();
                        frames[index]->id = pictures[index]->id;
                        fresh[index] = true;
                    }
                    held.push_back(frames[index]);
                }
            }
            std::vector<const Upload*> uploads;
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
                std::vector<VkSemaphore> copied;
                for (const Upload* upload : uploads)
                    copied.push_back(upload->handed);
                bool sent = true;
                {
                    const std::lock_guard<std::mutex> hold(*queue);
                    if (dead)
                        return 1;
                    for (const Upload* upload : uploads)
                        sent = sent && upload->submit();
                    uploads.clear();
                    try {
                        sent = sent && cmd.submit(copied, more ? 0 : slot.download->handed) == 0 && (more || slot.download->submit());
                    } catch (const std::bad_alloc&) {
                        sent = false;
                    }
                }
                // the barriers of this submit also order the later ones of the other lane
                if (sent && !more) {
                    const std::lock_guard<std::mutex> hold(cache);
                    for (int index = 0; index < 2; index++)
                        frames[index]->ready |= fresh[index];
                    settled.notify_all();
                }
                if (!sent || cmd.wait() || (!more && !slot.download->wait()) || (more && cmd.reset())) {
                    const std::lock_guard<std::mutex> hold(*queue);
                    dead = true;
                    ncnn::vkDeviceWaitIdle(gpu->vkdevice());
                    return 1;
                }
                return 0;
            };
            const auto flush = [&] { return submit(true); };
            const int64_t budget = gpu->info.type() == 0 && opt.use_cooperative_matrix && opt.use_fp16_arithmetic ? 64LL << 30 : SUBMIT_MACS;
            int64_t work = 0;
            if (!slot.download)
                slot.download.emplace(gpu, packed_size);
            std::vector<Tensor> tensors(graph.pair.tensors);
            for (int index = 0; index < 2; index++) {
                Held& frame = *frames[index];
                if (index == 1 && frames[1] == frames[0]) {
                    tensors[1] = tensors[0];
                    if (graph.has_features())
                        tensors[3] = tensors[2];
                    break;
                }
                if (fresh[index]) {
                    write(*pictures[index], frame.upload.staging.bytes);
                    uploads.push_back(&frame.upload);
                }
                tensors[index].images = { slot.image(frame.upload.luma, true), slot.image(frame.upload.chroma, true) };
                if (!graph.has_features())
                    continue;
                const Leaf& made = graph.frame.spreads[0];
                tensors[2 + index].images = { slot.image(*frame.features, !fresh[index]) };
                if (!fresh[index])
                    continue;
                std::vector<Tensor> parts(graph.frame.tensors);
                parts[0] = tensors[index];
                parts[made.id] = tensors[2 + index];
                if (graph.run(graph.frame, parts, time, cmd, options, flush, work, budget))
                    return fail(slot.blobs.lost || gone ? STARVED : FAILED);
            }
            for (const Leaf& made : graph.pair.spreads) {
                auto& textures = slot.textures[made.id];
                const std::vector<VkFormat> formats = Graph::formats(made);
                while (textures.size() < formats.size()) {
                    textures.push_back(std::make_unique<Texture>(gpu, made.w, made.h, formats[textures.size()], Texture::SHADER));
                    slot.textures_size += textures.back()->size;
                }
                for (const auto& texture : textures)
                    tensors[made.id].images.push_back(slot.image(*texture, false));
            }
            tensors[graph.pair.output].buffer = ncnn::VkMat(packed_size / 4, &slot.download->block, (size_t)4u, 1, &slot.blobs);
            if (graph.run(graph.pair, tensors, time, cmd, options, flush, work, budget))
                return fail(slot.blobs.lost || gone ? STARVED : FAILED);
            if (submit(false))
                return fail(gone ? STARVED : FAILED);
        } catch (const Lost& error) {
            if (error.result == VK_ERROR_DEVICE_LOST)
                dead = true;
            return fail(dead ? FAILED : STARVED);
        } catch (const std::bad_alloc&) {
            return fail(STARVED);
        } catch (...) {
            finish(false);
            throw;
        }
        finish(true);
        read(slot.download->host.bytes, output);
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
EXPORT int rife_prepare_half_size(
    void* rife, int width, int height, int matrix, int full, int yuv444, int bits, int half_size, void (*)(void*, float), void*)
{
    return guard(
        [&] {
            if (!YuvLayout::valid(width, height, yuv444, bits)) {
                set_text(failure, "unsupported frame format");
                return 1;
            }
            auto& group = *(Group*)rife;
            auto init = [&](Rife& engine) {
                return guard(
                    [&] {
                        engine.prepare(width, height, matrix, full, yuv444, bits, half_size ? 2 : 1);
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

EXPORT int rife_prepare_depth(void* rife, int width, int height, int matrix, int full, int yuv444, int bits, void (*report)(void*, float), void* user)
{
    return rife_prepare_half_size(rife, width, height, matrix, full, yuv444, bits, 0, report, user);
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
