#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "devices.h"
#include "yuv.h"
#include "glue.h"
#include "network.h"

namespace {

struct Network : Backend {
    INetworkDefinition& net;
    // tensorrt takes the size of the picture from it
    ITensor* size;
    int padding;
    // what the last spread gave, the steps that read its textures wait for it
    ITensor* done = nullptr;
    int spreads = 0;
    std::vector<ITensor*> tensors;
    // the builder reads both until the engine is ready
    std::deque<std::vector<uint16_t>> keep;
    std::vector<std::unique_ptr<Step>> steps;

    Network(INetworkDefinition& net, ITensor* size, int padding)
        : net(net)
        , size(size)
        , padding(padding)
    {
        unfolded_side = 3;
    }

    template <class T>
    T* check(T* object)
    {
        if (!object)
            throw std::runtime_error("tensorrt could not change the model");
        return object;
    }

    Weights half(const std::vector<float>& numbers)
    {
        keep.emplace_back(numbers.size());
        std::transform(numbers.begin(), numbers.end(), keep.back().begin(), float_to_half);
        return Weights { DataType::kHALF, keep.back().data(), (int64_t)numbers.size() };
    }

    Leaf wrap(ITensor* tensor, int c, int h, int w)
    {
        tensors.push_back(tensor);
        return { (int)tensors.size() - 1, c, h, w };
    }

    ITensor* step(const std::string& name, const Spec& spec, ITensor* input)
    {
        ITensor* inputs[] = { size, input, done };
        steps.push_back(std::make_unique<Step>(spec));
        IPluginV3Layer* layer = check(net.addPluginV3(inputs, spec.kind == Spec::JOIN && done ? 3 : 2, nullptr, 0, *steps.back()));
        layer->setName(name.c_str());
        return layer->getOutput(0);
    }

    Motion motion(const Glue& glue, size_t count) const
    {
        if (count > max_blocks)
            throw std::runtime_error("the model has too many blocks");
        Motion motion = { };
        for (size_t i = 0; i < count; i++) {
            motion.scales[i] = (float)glue.pictures[0].w / (float)glue.blocks[i].w;
            motion.shrinks[i] = 1 / motion.scales[i];
        }
        return motion;
    }

    Leaf convolution(const Leaf& input, const Kernel& kernel) override
    {
        const int stride = kernel.stride;
        IConvolutionLayer* conv = check(net.addConvolutionNd(*tensors[input.id], kernel.outputs, DimsHW(3, 3), half(kernel.weight), half(kernel.bias)));
        conv->setPaddingNd(DimsHW(1, 1));
        conv->setStrideNd(DimsHW(stride, stride));
        conv->setName(kernel.name.c_str());
        ITensor* result = conv->getOutput(0);
        if (kernel.activated) {
            IActivationLayer* activation = check(net.addActivation(*result, ActivationType::kLEAKY_RELU));
            activation->setAlpha(kernel.slope);
            result = activation->getOutput(0);
        }
        return wrap(result, kernel.outputs, (input.h + stride - 1) / stride, (input.w + stride - 1) / stride);
    }

    Leaf join(const Glue& glue, const Kernel& kernel) override
    {
        const int inputs = kernel.inputs, packs = (inputs + 3) / 4, groups = (inputs + 7) / 8, outputs = (kernel.outputs + 7) / 8 * 8;
        const int moved = (int)glue.blocks.size();
        const Spec spec = { Spec::JOIN, moved, motion(glue, moved), glue.scale, padding, packs, kernel.outputs, kernel.slope, 0, glue.sums_mask };
        if (!kernels.joins.count(spec.join()) || padding % (glue.scale * 2))
            throw std::runtime_error("the model has a block that is not supported");
        std::vector<float> packed((size_t)9 * groups * outputs * 8 + outputs, 0.f);
        for (int o = 0; o < kernel.outputs; o++) {
            for (int q = 0; q < inputs; q++)
                for (int k = 0; k < 9; k++)
                    packed[((size_t)(k * groups + q / 8) * outputs + o) * 8 + q % 8] = kernel.weight[((size_t)o * inputs + q) * 9 + k];
            packed[(size_t)9 * groups * outputs * 8 + o] = kernel.bias[o];
        }
        IConstantLayer* weights = check(net.addConstant(Dims4(1, (int64_t)packed.size(), 1, 1), half(packed)));
        const Leaf& picture = glue.pictures[0];
        return wrap(step(kernel.name, spec, weights->getOutput(0)), kernel.outputs, picture.h / glue.scale / 2, picture.w / glue.scale / 2);
    }

    Leaf unfold(const Leaf& input, const Kernel& kernel, int shift) override
    {
        const int pixels = 1 << (2 * shift);
        const size_t size = kernel.weight.size() / kernel.outputs;
        std::vector<float> weight(kernel.weight.size()), bias(kernel.outputs);
        for (int o = 0; o < kernel.outputs; o++) {
            const int place = tile_place(o / pixels, o % pixels, pixels);
            std::copy_n(kernel.weight.begin() + o * size, size, weight.begin() + place * size);
            bias[place] = kernel.bias[o];
        }
        return convolution(input, { kernel.name, weight, bias, kernel.inputs, kernel.outputs, 1, 0, false });
    }

    Leaf spread(const Leaf& tiles, int shift) override
    {
        Spec spec = { Spec::SPREAD };
        spec.moved = spreads++;
        spec.shift = shift;
        done = step("spread " + std::to_string(spreads), spec, tensors[tiles.id]);
        return wrap(done, tiles.c, tiles.h, tiles.w);
    }

    void finish(const Glue& glue) override
    {
        const int moved = (int)glue.blocks.size() - 1;
        Spec spec = { Spec::FINISH, moved, motion(glue, moved) };
        spec.shift = 2;
        spec.sums_mask = glue.sums_mask;
        if (!kernels.finishes.count({ moved, spec.sums_mask }))
            throw std::runtime_error("the model has a block that is not supported");
        done = step("finish", spec, tensors[glue.blocks.back().id]);
    }
};

// the sizes of the blocks that go to textures
struct Sizes : Backend {
    std::vector<Leaf> spreads;
    int count = 0;

    Leaf convolution(const Leaf& input, const Kernel& kernel) override
    {
        return { count++, kernel.outputs, input.h / kernel.stride, input.w / kernel.stride };
    }

    Leaf join(const Glue& glue, const Kernel& kernel) override
    {
        return { count++, kernel.outputs, glue.pictures[0].h / glue.scale / 2, glue.pictures[0].w / glue.scale / 2 };
    }

    Leaf unfold(const Leaf& input, const Kernel&, int) override
    {
        return input;
    }

    Leaf spread(const Leaf& tiles, int) override
    {
        spreads.push_back(tiles);
        return { count++, tiles.c, tiles.h, tiles.w };
    }

    void finish(const Glue&) override
    {
    }
};

const int MAX_SIDE = 4096;

enum { MAKING, READY, BROKEN };

// a picture for the texture units
struct Texture {
    void* array = nullptr;
    unsigned long long texture = 0, surface = 0;

    ~Texture()
    {
        if (surface)
            cuda_surface_destroy(surface);
        if (texture)
            cuda_texture_destroy(texture);
        if (array)
            cuda_array_free(array);
    }

    // samples of 8 or 16 bits, or halves that a kernel writes
    bool open(int w, int h, int channels, int bits, bool written)
    {
        ChannelFormat format = { { }, written ? FLOAT : UNSIGNED };
        std::fill_n(format.bits, channels, bits);
        if (!cuda_ok(cuda_array_create(&array, &format, w, h, written ? WRITABLE : 0)))
            return false;
        const ArrayResource resource = { 0, array };
        TextureFormat read = { { CLAMP, CLAMP, CLAMP }, LINEAR };
        read.read = written ? 0 : AS_FLOAT;
        return cuda_ok(cuda_texture_create(&texture, &resource, &read, nullptr)) && (!written || cuda_ok(cuda_surface_create(&surface, &resource)));
    }
};

struct Frame {
    Texture luma, chroma, features;
    cudaEvent_t done = nullptr;
    int id = 0;
    int state = MAKING;

    ~Frame()
    {
        if (done)
            cuda_event_destroy(done);
    }
};

struct Slot {
    IExecutionContext* pair = nullptr;
    IExecutionContext* frame = nullptr;
    Texture blocks[max_blocks + 1][PLANE_COUNT];
    void* memory = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    Scene scene = { };
    // the input of the engines, the finished picture and the output of the engines
    uint8_t* device = nullptr;
    // two new pictures and a finished one
    uint8_t* host = nullptr;

    ~Slot()
    {
        // the gpu may still use the buffers of a frame that failed
        if (stream)
            cuda_stream_wait(stream);
        delete pair;
        delete frame;
        if (memory)
            cuda_free(memory);
        if (done)
            cuda_event_destroy(done);
        if (stream)
            cuda_stream_destroy(stream);
        if (device)
            cuda_free(device);
        if (host)
            cuda_free_host(host);
    }
};

struct OnDevice {
    int previous = -1;
    bool ready;

    explicit OnDevice(int index)
    {
        int current;
        ready = cuda_ok(cuda_get_device(&current));
        if (ready && current != index) {
            ready = cuda_ok(cuda_set_device(index));
            if (ready)
                previous = current;
        }
    }

    ~OnDevice()
    {
        if (previous >= 0)
            cuda_set_device(previous);
    }
};

struct Rife : YuvLayout {
    int device = 0;
    std::string suffix = "-trt" + std::to_string(NV_TENSORRT_VERSION);
    std::filesystem::path folder;
    Monitor monitor;
    IRuntime* runtime = nullptr;
    ICudaEngine* pair = nullptr;
    ICudaEngine* frame = nullptr;
    bool loaded = false;
    Model model;
    Plan plan;
    std::string engines;
    int padding = 32;
    int wide = 0, high = 0;
    std::vector<Leaf> spreads;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<Slot*> idle;
    std::mutex lock;
    std::condition_variable ready;
    std::mutex cache;
    std::condition_variable settled;
    std::vector<std::shared_ptr<Frame>> held;

    ~Rife()
    {
        OnDevice active(device);
        slots.clear();
        held.clear();
        delete pair;
        delete frame;
        delete runtime;
    }

    std::shared_ptr<Frame> acquire(int id, bool& fresh)
    {
        const std::lock_guard<std::mutex> guard(cache);
        const auto found = std::find_if(held.begin(), held.end(), [&](const auto& item) { return item->id == id; });
        fresh = found == held.end();
        if (!fresh) {
            std::shared_ptr<Frame> frame = *found;
            held.erase(found);
            held.push_back(frame);
            return frame;
        }
        std::shared_ptr<Frame> made;
        if (held.size() >= 4) {
            const auto free = std::find_if(held.begin(), held.end(), [](const auto& item) { return item.use_count() == 1; });
            if (free != held.end()) {
                made = *free;
                held.erase(free);
            }
        }
        if (!made) {
            made = std::make_shared<Frame>();
            const int bits = depth > 8 ? 16 : 8;
            if (!made->luma.open(width, height, 1, bits, false) || !made->chroma.open(width >> half, height >> half, 2, bits, false)
                || (frame && !made->features.open(wide, high, 4, 16, true)) || !cuda_ok(cuda_event_create(&made->done, DISABLE_TIMING)))
                return nullptr;
        }
        made->id = id;
        made->state = MAKING;
        held.push_back(made);
        return made;
    }

    void publish(const std::shared_ptr<Frame>& frame, int state)
    {
        {
            const std::lock_guard<std::mutex> guard(cache);
            frame->state = state;
            if (state == BROKEN)
                held.erase(std::remove(held.begin(), held.end(), frame), held.end());
        }
        settled.notify_all();
    }

    // tensorrt wants tensors on 256 bytes
    static size_t align(size_t size)
    {
        return (size + 255) / 256 * 256;
    }

    Dims4 input_size() const
    {
        return Dims4(1, 1, high / padding, wide / padding);
    }

    size_t input_bytes() const
    {
        return align(sizeof(float) * (high / padding) * (wide / padding));
    }

    IExecutionContext* context(ICudaEngine& engine, Slot& slot, size_t& memory) const
    {
        attached = &slot.scene;
        IExecutionContext* made = engine.createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED);
        attached = nullptr;
        if (!made || !made->setInputShape("size", input_size()) || !made->setTensorAddress("size", slot.device)
            || !made->setTensorAddress("done", slot.device + input_bytes() + align(packed_size))) {
            delete made;
            return nullptr;
        }
        memory = std::max<size_t>(memory, made->updateDeviceMemorySizeForShapes());
        return made;
    }

    bool open(Slot& slot)
    {
        if (!cuda_ok(cuda_malloc((void**)&slot.device, input_bytes() + align(packed_size) + 256))
            || !cuda_ok(cuda_malloc_host((void**)&slot.host, 3 * align(packed_size))))
            return false;
        size_t memory = 0;
        if (!(slot.pair = context(*pair, slot, memory)) || (frame && !(slot.frame = context(*frame, slot, memory))))
            return false;
        if (memory && !cuda_ok(cuda_malloc(&slot.memory, memory)))
            return false;
        slot.pair->setDeviceMemoryV2(slot.memory, (int64_t)memory);
        if (slot.frame)
            slot.frame->setDeviceMemoryV2(slot.memory, (int64_t)memory);
        for (size_t i = 0; i < spreads.size(); i++) {
            const int c = spreads[i].c, w = spreads[i].w, h = spreads[i].h;
            for (int plane = 0; plane < (c > 5 ? PLANE_COUNT : 2); plane++) {
                if (!slot.blocks[i][plane].open(w, h, plane == MASK ? 1 : 4, 16, true))
                    return false;
            }
        }
        return cuda_ok(cuda_stream_create(&slot.stream, NON_BLOCKING)) && cuda_ok(cuda_event_create(&slot.done, BLOCKING_SYNC | DISABLE_TIMING));
    }

    ICudaEngine* engine(const std::string& kind, const Edit& edit, float base, float span)
    {
        const auto hd = [](int64_t w, int64_t h) { return w * h >= 1280 * 720; };
        const bool large = hd(wide, high);
        const auto name = folder / (engines + "warp" + suffix + (large ? "-hd-" : "-sd-") + kind + ".engine");
        monitor.base = base;
        monitor.span = span;
        const auto fits = [&](ICudaEngine& found) {
            const Dims low = found.getProfileShape("size", 0, OptProfileSelector::kMIN),
                       top = found.getProfileShape("size", 0, OptProfileSelector::kMAX);
            const int h = high / padding, w = wide / padding;
            return low.d[2] <= h && low.d[3] <= w && top.d[2] >= h && top.d[3] >= w;
        };
        return load_engine(runtime, name, suffix, edit, fits, monitor);
    }

    // the network has to live until the engine is built
    template <class F>
    Edit editor(std::unique_ptr<Network>& network, F body)
    {
        return [&network, body, this](INetworkDefinition& net, IOptimizationProfile& profile) {
            try {
                ITensor* size = net.addInput("size", DataType::kFLOAT, Dims4(1, 1, -1, -1));
                if (!size)
                    throw std::runtime_error("tensorrt could not change the model");
                // any size up to a square of this side, a larger video builds again
                const int side = std::max({ MAX_SIDE, high, wide }) / padding;
                profile.setDimensions("size", OptProfileSelector::kMIN, Dims4(1, 1, 1, 1));
                profile.setDimensions("size", OptProfileSelector::kOPT, input_size());
                profile.setDimensions("size", OptProfileSelector::kMAX, Dims4(1, 1, side, side));
                size->setAllowedFormats(1U << (int)TensorFormat::kLINEAR);
                network = std::make_unique<Network>(net, size, padding);
                body(*network);
                network->done->setName("done");
                net.markOutput(*network->done);
                network->done->setAllowedFormats(1U << (int)TensorFormat::kLINEAR);
                return true;
            } catch (const std::runtime_error& error) {
                fail(error.what());
                return false;
            }
        };
    }

    void lower_frame(Backend& backend) const
    {
        Lowering(backend, model, plan).frame({ -2, 3, high, wide });
    }

    // the kernels read the pictures from the scene, the ids only tell them apart
    void lower_pair(Backend& backend) const
    {
        const auto both = [&](int id, int c) { return std::vector<Leaf> { { id, c, high, wide }, { id - 1, c, high, wide } }; };
        Lowering(backend, model, plan).pair(both(-2, 3), plan.cached[0] >= 0 ? both(-4, plan.features) : std::vector<Leaf>());
    }

    // a rife that ran before keeps its engines, and its slots when the size is the same
    bool prepare(int w, int h, int matrix, bool full, bool yuv444, int bits, int ratio)
    {
        forget();
        const bool same = w == width && h == height && half == !yuv444 && bits == depth && ratio == shrink;
        layout(w, h, matrix, full, yuv444, bits, ratio);
        held.clear();
        if (!slots.empty() && same)
            return true;
        slots.clear();
        idle.clear();
        // the newer models take the picture in larger steps of size
        const std::string name = folder.u8string();
        padding = name.find("rife-v4.25-lite") != std::string::npos                                        ? 128
            : name.find("rife-v4.25") != std::string::npos || name.find("rife-v4.26") != std::string::npos ? 64
                                                                                                           : 32;
        const int step = padding * shrink;
        wide = (w + step - 1) / step * padding;
        high = (h + step - 1) / step * padding;

        if (!loaded) {
            try {
                model = read_model(folder);
                engines = "graph5-" + std::to_string(model.hash) + "-";
                plan = plan_of(model);
            } catch (const std::exception& error) {
                fail(error.what());
                return false;
            }
            loaded = true;
        }
        if (!runtime && !(runtime = (IRuntime*)create_runtime(&logger, NV_TENSORRT_VERSION)))
            return false;
        register_glue();
        delete pair;
        delete frame;
        pair = frame = nullptr;
        std::unique_ptr<Network> encoder, joiner;
        const float split = plan.cached[0] >= 0 ? 0.1f : 0.f;
        try {
            Sizes sizes;
            sizes.spreads_last = shrink > 1;
            lower_pair(sizes);
            spreads = sizes.spreads;
        } catch (const std::runtime_error& error) {
            fail(error.what());
            return false;
        }
        if (plan.cached[0] >= 0) {
            frame = engine("frame", editor(encoder, [&](Network& network) { lower_frame(network); }), 0, split);
            if (!frame)
                return false;
        }
        pair = engine("pair", editor(joiner, [&](Network& network) { lower_pair(network); }), split, 1 - split);
        if (!pair)
            return false;
        std::error_code error;
        for (const auto& file : std::filesystem::directory_iterator(folder, error)) {
            if (file.path().extension() == ".engine" && file.path().filename().string().rfind(engines, 0) != 0)
                std::filesystem::remove(file.path(), error);
        }
        // more slots gain little
        for (int count = 0; count < 2; count++) {
            auto slot = std::make_unique<Slot>();
            if (open(*slot)) {
                slots.push_back(std::move(slot));
                idle.push_back(slots.back().get());
            } else if (idle.empty()) {
                fail("tensorrt could not set up the engine");
                return false;
            }
        }
        forget();
        return true;
    }

    Slot* take()
    {
        std::unique_lock<std::mutex> guard(lock);
        ready.wait(guard, [&] { return !idle.empty(); });
        Slot* slot = idle.back();
        idle.pop_back();
        return slot;
    }

    void give(Slot* slot)
    {
        {
            const std::lock_guard<std::mutex> guard(lock);
            idle.push_back(slot);
        }
        ready.notify_one();
    }

    // what all steps of a picture need
    Scene scene() const
    {
        Scene scene = { };
        scene.color = color;
        scene.width = width;
        scene.height = height;
        scene.half = half;
        scene.depth = depth;
        scene.pitch = pitch;
        scene.rows = rows;
        scene.shrink = (float)shrink;
        scene.unit = unit;
        return scene;
    }

    bool make(Slot& slot, Frame& frame, const Picture& picture, int index)
    {
        uint8_t* host = slot.host + index * align(packed_size);
        YuvLayout::write(picture, host);
        const int size = depth > 8 ? 2 : 1;
        if (cuda_array_copy(frame.luma.array, 0, 0, host, pitch * size, width * size, height, TO_DEVICE, slot.stream)
            || cuda_array_copy(frame.chroma.array, 0, 0, host + chroma_start() * size, (pitch >> half) * 2 * size, (width >> half) * 2 * size, height >> half,
                TO_DEVICE, slot.stream))
            return false;
        if (slot.frame) {
            Scene& scene = slot.scene = this->scene();
            scene.luma[0] = frame.luma.texture;
            scene.chroma[0] = frame.chroma.texture;
            scene.write[0][FLOW] = frame.features.surface;
            if (!slot.frame->enqueueV3(slot.stream))
                return false;
        }
        return !cuda_event_record(frame.done, slot.stream);
    }

    bool run(Slot& slot, const Picture& first, const Picture& second, float time, const Picture& output)
    {
        const Picture* pictures[2] = { &first, &second };
        std::shared_ptr<Frame> frames[2];
        bool fresh[2] = { };
        struct Clean {
            Slot& slot;
            bool done = false;
            ~Clean()
            {
                if (!done)
                    cuda_stream_wait(slot.stream);
            }
        } clean { slot };
        struct Open {
            Rife& rife;
            std::shared_ptr<Frame> frame;
            ~Open()
            {
                if (frame)
                    rife.publish(frame, BROKEN);
            }
        } open[2] { { *this }, { *this } };
        for (int index = 0; index < 2; index++) {
            if (!(frames[index] = acquire(pictures[index]->id, fresh[index])))
                return false;
            if (fresh[index])
                open[index].frame = frames[index];
        }
        bool made = true;
        for (int index = 0; index < 2; index++) {
            if (fresh[index]) {
                made = made && make(slot, *frames[index], *pictures[index], index);
                publish(frames[index], made ? READY : BROKEN);
                open[index].frame = nullptr;
            }
        }
        if (!made)
            return false;
        for (int index = 0; index < 2; index++) {
            if (fresh[index])
                continue;
            std::unique_lock<std::mutex> guard(cache);
            settled.wait(guard, [&] { return frames[index]->state != MAKING; });
            if (frames[index]->state == BROKEN || cuda_stream_wait_event(slot.stream, frames[index]->done, 0))
                return false;
        }
        Scene& scene = slot.scene = this->scene();
        for (int side = 0; side < 2; side++) {
            scene.luma[side] = frames[side]->luma.texture;
            scene.chroma[side] = frames[side]->chroma.texture;
            scene.features[side] = frames[side]->features.texture;
        }
        for (int block = 0; block <= max_blocks; block++) {
            for (int plane = 0; plane < PLANE_COUNT; plane++) {
                scene.read[block][plane] = slot.blocks[block][plane].texture;
                scene.write[block][plane] = slot.blocks[block][plane].surface;
            }
        }
        scene.time = time;
        scene.yuv = slot.device + input_bytes();
        uint8_t* host = slot.host + 2 * align(packed_size);
        if (!slot.pair->enqueueV3(slot.stream) || cuda_memcpy(host, scene.yuv, packed_size, TO_HOST, slot.stream)
            || cuda_event_record(slot.done, slot.stream) || cuda_event_wait(slot.done))
            return false;
        clean.done = true;
        YuvLayout::read(host, output);
        return true;
    }

    int process(const Picture& first, const Picture& second, float time, const Picture& output)
    {
        struct Lease {
            Rife& rife;
            Slot* slot;
            ~Lease()
            {
                rife.give(slot);
            }
        } lease { *this, take() };
        return run(*lease.slot, first, second, time, output) ? 0 : 1;
    }
};

}

// an exception must not leave the library, the app gets the error
template <class F>
auto guard(F body, decltype(body()) error) -> decltype(body())
{
    try {
        return body();
    } catch (const std::exception& e) {
        fail(e.what());
    } catch (...) {
        fail("unknown error");
    }
    return error;
}

EXPORT int rife_tensorrt_major()
{
    return NV_TENSORRT_MAJOR;
}

namespace {

struct CudaDeviceId {
    int index = -1;
    bool has_uuid = false;
    uint8_t uuid[16] = {};
    bool has_pci = false;
    uint32_t pci[4] = {};
};

std::vector<CudaDeviceId> query_cuda_ids(int count)
{
#if _WIN32
    HMODULE driver = LoadLibraryA("nvcuda.dll");
    const auto find = [&](const char* name) { return driver ? (void*)GetProcAddress(driver, name) : nullptr; };
#else
    void* driver = dlopen("libcuda.so.1", RTLD_LAZY);
    const auto find = [&](const char* name) { return driver ? dlsym(driver, name) : nullptr; };
#endif
    const auto cu_init = (int (*)(unsigned))find("cuInit");
    const auto cu_get = (int (*)(int*, int))find("cuDeviceGet");
    const auto cu_by_pci = (int (*)(int*, const char*))find("cuDeviceGetByPCIBusId");
    const auto cu_uuid = (int (*)(uint8_t*, int))find("cuDeviceGetUuid");
    const bool driver_ok = cu_init && cu_uuid && cu_init(0) == 0;

    std::vector<CudaDeviceId> ids;
    ids.reserve((size_t)count);
    for (int i = 0; i < count; i++) {
        CudaDeviceId dev;
        dev.index = i;
        char bus[64] = {};
        if (cuda_device_pci(bus, (int)sizeof(bus), i) == 0 && parse_pci_text(bus, dev.pci))
            dev.has_pci = true;
        if (driver_ok) {
            int cu_dev = -1;
            const bool found = (dev.has_pci && cu_by_pci && cu_by_pci(&cu_dev, bus) == 0)
                || (cu_get && cu_get(&cu_dev, i) == 0);
            if (found && cu_uuid(dev.uuid, cu_dev) == 0) {
                for (uint8_t b : dev.uuid) {
                    if (b != 0) {
                        dev.has_uuid = true;
                        break;
                    }
                }
            }
        }
        ids.push_back(dev);
    }
    return ids;
}

std::vector<int> match_cuda_keys(int device_count, const char* const* keys, int count)
{
    const std::vector<CudaDeviceId> ids = query_cuda_ids(device_count);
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
            if (key.rank >= 0 && key.rank < device_count)
                matched = key.rank;
        }
        if (matched < 0) {
            std::fprintf(stderr, "precotti: tensorrt gpu key '%s' did not match\n", raw ? raw : "");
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
    return guard(
        [&]() -> void* {
            forget();
            if (!load_libraries())
                return nullptr;
            int devices = 0;
            if (!cuda_ok(cuda_device_count(&devices)) || devices < 1)
                return nullptr;
            std::vector<int> chosen = (keys && count > 0) ? match_cuda_keys(devices, keys, count) : std::vector<int> {};
            if (chosen.empty())
                chosen.push_back(0);
            auto group = std::make_unique<Devices<Rife>>();
            for (int device : chosen) {
                auto engine = std::make_unique<Rife>();
                engine->folder = std::filesystem::u8path(models ? models : "");
                engine->device = device;
                group->add(std::move(engine));
            }
            return group.release();
        },
        nullptr);
}

EXPORT void* rife_create(const char* models)
{
    return rife_create_on(models, nullptr, 0);
}

EXPORT int rife_prepare_half_size(
    void* rife, int width, int height, int matrix, int full, int yuv444, int bits, int half_size, void (*report)(void*, float), void* user)
{
    if (!YuvLayout::valid(width, height, yuv444, bits)) {
        fail("unsupported frame format");
        return 1;
    }
    auto& group = *(Devices<Rife>*)rife;
    int index = 0;
    return group.prepare([&](Rife& engine) {
        engine.monitor.index = index++;
        engine.monitor.count = group.count();
        return guard(
            [&] {
                OnDevice active(engine.device);
                if (!active.ready)
                    return 0;
                engine.monitor.report = report;
                engine.monitor.user = user;
                const bool ready = engine.prepare(width, height, matrix, full, yuv444, bits, half_size ? 2 : 1);
                engine.monitor.report = nullptr;
                return ready ? (int)engine.slots.size() : 0;
            },
            0);
    });
}

EXPORT int rife_prepare_depth(void* rife, int width, int height, int matrix, int full, int yuv444, int bits, void (*report)(void*, float), void* user)
{
    return rife_prepare_half_size(rife, width, height, matrix, full, yuv444, bits, 0, report, user);
}

// thread safe
EXPORT int rife_prepare(void* rife, int width, int height, int bt601, int full, int yuv444, void (*report)(void*, float), void* user)
{
    return rife_prepare_depth(rife, width, height, bt601, full, yuv444, 8, report, user);
}

EXPORT int rife_process(void* rife, const Picture* first, const Picture* second, float time, const Picture* output)
{
    return ((Devices<Rife>*)rife)->process(first->id, [&](Rife& engine) {
        return guard(
            [&] {
                OnDevice active(engine.device);
                return active.ready ? engine.process(*first, *second, time, *output) : 1;
            },
            1);
    });
}

EXPORT int rife_devices(void* rife, int* slots)
{
    auto& group = *(Devices<Rife>*)rife;
    *slots = group.capacity();
    return group.count();
}

EXPORT void rife_destroy(void* rife) { delete (Devices<Rife>*)rife; }

EXPORT const char* rife_error()
{
    return failure_text();
}
