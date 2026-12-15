#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "devices.h"
#include "glue.h"
#include "network.h"

namespace {

struct Network : Backend {
    INetworkDefinition& net;
    std::vector<ITensor*> tensors;
    std::deque<std::vector<uint16_t>> keep;
    std::vector<std::unique_ptr<Glue>> plugins;
    ITensor* time = nullptr;
    int warped = -1;
    std::vector<ITensor*> sources;
    std::vector<Part> warp;

    explicit Network(INetworkDefinition& net)
        : net(net)
    {
    }

    template <class T>
    T* check(T* object)
    {
        if (!object)
            throw std::runtime_error("tensorrt could not change the model");
        return object;
    }

    Weights half(const std::vector<float>& numbers, bool pack = false)
    {
        const size_t count = numbers.size();
        keep.emplace_back(count);
        const size_t block = pack ? count / feature_channels : 0;
        const size_t plain = block ? feature_start * block : count;
        for (size_t i = 0; i < plain; i++)
            keep.back()[i] = float_to_half(numbers[i]);
        for (size_t i = plain; i < count; i++) {
            const size_t c = (i - plain) / block;
            const size_t dest = feature_start + (c % phase_count) * 8 + c / phase_count;
            keep.back()[dest * block + i % block] = float_to_half(numbers[i]);
        }
        return Weights { DataType::kHALF, keep.back().data(), (int64_t)count };
    }

    Leaf wrap(ITensor* tensor, int c, int h, int w)
    {
        tensors.push_back(tensor);
        return { (int)tensors.size() - 1, c, h, w };
    }

    Leaf convolution(const std::string& name, const Leaf& input, const std::vector<float>& weight, const std::vector<float>& bias, int outputs,
        int stride, float slope, bool activated, int kernel) override
    {
        if (input.id == warped && kernel == 3 && stride == 2 && activated && outputs == (input.c == 28 ? 16 : 32)) {
            warped = -1;
            const int groups = (input.c + 7) / 8;
            std::vector<float> packed(9 * groups * outputs * 8, 0.f);
            for (int k = 0; k < 9; k++)
                for (int q = 0; q < input.c; q++)
                    for (int o = 0; o < outputs; o++)
                        packed[((k * groups + q / 8) * outputs + o) * 8 + q % 8] = weight[(o * input.c + q) * 9 + k];
            packed.insert(packed.end(), bias.begin(), bias.end());
            auto* weights = check(net.addConstant(Dims4(1, (int)packed.size(), 1, 1), half(packed)));
            sources.push_back(weights->getOutput(0));
            plugins.push_back(std::make_unique<Glue>(glue_spec(4, true, input.c, input.h, input.w, input.h, input.w, warp, outputs, slope)));
            IPluginV3Layer* layer = check(net.addPluginV3(sources.data(), (int)sources.size(), nullptr, 0, *plugins.back()));
            layer->setName(name.c_str());
            return wrap(layer->getOutput(0), outputs, input.h / 2, input.w / 2);
        }
        const bool pack = kernel == 2 && outputs == feature_channels;
        IConvolutionLayer* conv
            = check(net.addConvolutionNd(*tensors[input.id], outputs, DimsHW(kernel, kernel), half(weight, pack), half(bias, pack)));
        conv->setPaddingNd(DimsHW(1, 1));
        conv->setStrideNd(DimsHW(stride, stride));
        conv->setName(name.c_str());
        const int h = stride == 2 ? (input.h - 1) / 2 + 1 : input.h, w = stride == 2 ? (input.w - 1) / 2 + 1 : input.w;
        if (!activated)
            return wrap(conv->getOutput(0), outputs, h, w);
        IActivationLayer* activation = check(net.addActivation(*conv->getOutput(0), ActivationType::kLEAKY_RELU));
        activation->setAlpha(slope);
        return wrap(activation->getOutput(0), outputs, h, w);
    }

    static bool fuse(const std::vector<Leaf>& inputs, const std::vector<Part>& parts, int channels, int w, int h)
    {
        if (channels == 3 || !paired_warp(parts.data(), (int)parts.size(), channels, (int)inputs.size()) || w % 2 || h % 2)
            return false;
        const bool features = channels == 28;
        for (int i = 0; i < 3; i++) {
            if (inputs[i].w != w || inputs[i].h != h || inputs[i].c != (i == 1 ? 4 : features ? 7 : 3))
                return false;
        }
        const Src& flow = parts.back().s[0];
        if (flow.stages || flow.shift || flow.c0 || flow.k != 1)
            return false;
        const Src& mask = parts[features ? 5 : 3].s[0];
        if (!features)
            return !mask.stages && !mask.shift && !mask.c0 && mask.k == 1 && inputs[3].c == 1 && inputs[3].w == w && inputs[3].h == h;
        const Src& extra = parts[6].s[0];
        return inputs[3].c == feature_channels && inputs[3].w * 8 == w && inputs[3].h * 8 == h && mask.stages == 1 && extra.stages == 1
            && mask.shift == 2 && extra.shift == 2 && mask.c0 == 4 && extra.c0 == 5 && mask.k == 1 && extra.k == 1 && mask.w[0] == extra.w[0]
            && mask.h[0] == extra.h[0] && mask.w[1] == extra.w[1] && mask.h[1] == extra.h[1];
    }

    Leaf compose(const std::vector<Leaf>& inputs, const std::vector<Part>& parts, bool timed, int channels, int w, int h) override
    {
        std::vector<ITensor*> all;
        for (const Leaf& input : inputs)
            all.push_back(tensors[input.id]);
        if (timed) {
            if (!time)
                throw std::runtime_error("the model reads the time in the frame step");
            all.push_back(time);
        }
        if (timed && fuse(inputs, parts, channels, w, h)) {
            warped = (int)tensors.size();
            sources = all;
            warp = parts;
        }
        plugins.push_back(std::make_unique<Glue>(glue_spec((int)inputs.size(), timed, channels, h, w, inputs[0].h, inputs[0].w, parts)));
        IPluginV3Layer* layer = check(net.addPluginV3(all.data(), (int)all.size(), nullptr, 0, *plugins.back()));
        layer->setName(("glue " + std::to_string(plugins.size())).c_str());
        return wrap(layer->getOutput(0), channels, h, w);
    }
};

struct Picture {
    uint8_t* data[3];
    ptrdiff_t stride[3];
    int id;
};

const int MAX_SIDE = 4096;

enum { MAKING, READY, BROKEN };

struct Frame {
    void* data = nullptr;
    cudaEvent_t done = nullptr;
    int id = 0;
    int state = MAKING;

    ~Frame()
    {
        if (done)
            cuda_event_destroy(done);
        if (data)
            cuda_free(data);
    }
};

struct Slot {
    IExecutionContext* pair = nullptr;
    IExecutionContext* frame = nullptr;
    void* memory = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    uint8_t* device = nullptr;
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

struct Rife {
    int device = 0;
    std::string suffix;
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
    int width = 0, height = 0, wide = 0, high = 0;
    size_t planes[3] = { }, bytes = 0, tensor = 0;
    int channels = 3;
    // 1 when the color planes are half the size of the picture
    int half = 1;
    float color[15] = { };
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<Slot*> idle;
    std::mutex lock;
    std::condition_variable ready;
    std::mutex cache;
    std::condition_variable settled;
    std::vector<std::shared_ptr<Frame>> held;
    std::mutex spare;
    std::vector<std::unique_ptr<Frame>> pool;

    ~Rife()
    {
        OnDevice active(device);
        slots.clear();
        held.clear();
        pool.clear();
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
        // the oldest frame goes first, so a free one is used before a new one is made
        if (held.size() >= 4)
            held.erase(held.begin());
        std::unique_ptr<Frame> made;
        {
            const std::lock_guard<std::mutex> inner(spare);
            if (!pool.empty()) {
                made = std::move(pool.back());
                pool.pop_back();
            }
        }
        if (!made) {
            made = std::make_unique<Frame>();
            if (!cuda_ok(cuda_malloc(&made->data, (size_t)channels * wide * high * 2)) || !cuda_ok(cuda_event_create(&made->done, DISABLE_TIMING)))
                return nullptr;
        }
        made->id = id;
        made->state = MAKING;
        std::shared_ptr<Frame> frame(made.release(), [this](Frame* item) {
            const std::lock_guard<std::mutex> inner(spare);
            pool.emplace_back(item);
        });
        held.push_back(frame);
        return frame;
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

    void drop()
    {
        const std::lock_guard<std::mutex> guard(cache);
        held.clear();
        const std::lock_guard<std::mutex> inner(spare);
        pool.clear();
    }

    bool open(Slot& slot)
    {
        if (!(slot.pair = pair->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED)))
            return false;
        if (!slot.pair->setInputShape("frame0", Dims4(1, channels, high, wide))
            || !slot.pair->setInputShape("frame1", Dims4(1, channels, high, wide)))
            return false;
        size_t memory = slot.pair->updateDeviceMemorySizeForShapes();
        if (frame) {
            if (!(slot.frame = frame->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED))
                || !slot.frame->setInputShape("rgb", Dims4(1, 3, high, wide)))
                return false;
            memory = std::max<size_t>(memory, slot.frame->updateDeviceMemorySizeForShapes());
        }
        // tensorrt wants tensors on 256 bytes
        const auto align = [](size_t size) { return (size + 255) / 256 * 256; };
        const size_t device = align(bytes) + align(tensor) + 256;
        const size_t host = 3 * align(bytes) + 256;
        if (!cuda_ok(cuda_malloc(&slot.memory, memory)) || !cuda_ok(cuda_malloc((void**)&slot.device, device))
            || !cuda_ok(cuda_malloc_host((void**)&slot.host, host)))
            return false;
        slot.pair->setDeviceMemoryV2(slot.memory, (int64_t)memory);
        if (slot.frame)
            slot.frame->setDeviceMemoryV2(slot.memory, (int64_t)memory);
        return cuda_ok(cuda_stream_create(&slot.stream, NON_BLOCKING)) && cuda_ok(cuda_event_create(&slot.done, BLOCKING_SYNC | DISABLE_TIMING));
    }

    ICudaEngine* engine(const std::string& kind, const char* input, const Edit& edit, float base, float span)
    {
        const auto hd = [](int64_t w, int64_t h) { return w * h >= 1280 * 720; };
        const bool large = hd(wide, high);
        const auto name = folder / (engines + "warp" + suffix + (large ? "-hd-" : "-sd-") + kind + ".engine");
        monitor.base = base;
        monitor.span = span;
        const auto fits = [&](ICudaEngine& found) {
            const Dims low = found.getProfileShape(input, 0, OptProfileSelector::kMIN),
                       top = found.getProfileShape(input, 0, OptProfileSelector::kMAX);
            return low.d[2] <= high && low.d[3] <= wide && top.d[2] >= high && top.d[3] >= wide;
        };
        return load_engine(runtime, name, suffix, edit, fits, monitor);
    }

    template <class F>
    Edit editor(F body)
    {
        return [body](INetworkDefinition& net, IOptimizationProfile& profile) {
            try {
                body(net, profile);
                return true;
            } catch (const std::runtime_error& error) {
                fail(error.what());
                return false;
            }
        };
    }

    ITensor* input(INetworkDefinition& net, IOptimizationProfile& profile, const char* name, int c)
    {
        ITensor* tensor = net.addInput(name, DataType::kHALF, Dims4(1, c, -1, -1));
        if (!tensor)
            throw std::runtime_error("tensorrt could not change the model");
        // any size up to a square of this side, a larger video builds again
        const int side = std::max({ MAX_SIDE, high, wide });
        profile.setDimensions(name, OptProfileSelector::kMIN, Dims4(1, c, padding, padding));
        profile.setDimensions(name, OptProfileSelector::kOPT, Dims4(1, c, high, wide));
        profile.setDimensions(name, OptProfileSelector::kMAX, Dims4(1, c, side, side));
        tensor->setAllowedFormats(1U << (int)TensorFormat::kLINEAR);
        return tensor;
    }

    void output(INetworkDefinition& net, ITensor* tensor, const char* name)
    {
        tensor->setName(name);
        net.markOutput(*tensor);
        tensor->setAllowedFormats(1U << (int)TensorFormat::kLINEAR);
    }

    // a rife that ran before keeps its engines, and its slots when the size is the same
    bool prepare(int w, int h, bool bt601, bool full, bool yuv444)
    {
        forget();
        const float kr = bt601 ? 0.299f : 0.2126f, kb = bt601 ? 0.114f : 0.0722f, kg = 1 - kr - kb;
        const float luma = full ? 255 : 219, chroma = full ? 255 : 224;
        const float rv = 2 * (1 - kr), bu = 2 * (1 - kb);
        const float numbers[15]
            = { full ? 0.f : 16.f, 1 / luma, 1 / chroma, rv, bu * kb / kg, rv * kr / kg, bu, luma, chroma, kr, kg, kb, 1 / bu, 1 / rv, 0 };
        std::copy(numbers, numbers + 15, color);
        drop();
        if (!slots.empty() && w == width && h == height && half == !yuv444)
            return true;
        slots.clear();
        idle.clear();
        width = w;
        height = h;
        half = !yuv444;
        // the newer models take the picture in larger steps of size
        const std::string name = folder.u8string();
        padding = name.find("rife-v4.25-lite") != std::string::npos                                        ? 128
            : name.find("rife-v4.25") != std::string::npos || name.find("rife-v4.26") != std::string::npos ? 64
                                                                                                           : 32;
        wide = (w + padding - 1) / padding * padding;
        high = (h + padding - 1) / padding * padding;
        // ncnn copies a mat in blocks of 16 bytes
        const auto word = [](size_t count) { return (count + 15) / 16 * 16; };
        const size_t area = (size_t)(w >> half) * (h >> half);
        planes[1] = word((size_t)w * h);
        planes[2] = planes[1] + word(area);
        bytes = planes[2] + word(area);
        tensor = (size_t)3 * wide * high * 2;

        if (!loaded) {
            try {
                model = read_model(folder);
                engines = "graph3-" + std::to_string(model.hash) + "-";
                plan = plan_of(model);
            } catch (const std::exception& error) {
                fail(error.what());
                return false;
            }
            loaded = true;
        }
        channels = plan.cached[0] >= 0 ? 3 + plan.features : 3;
        if (!runtime && !(runtime = (IRuntime*)create_runtime(&logger, NV_TENSORRT_VERSION)))
            return false;
        register_glue();
        delete pair;
        delete frame;
        pair = frame = nullptr;
        std::unique_ptr<Network> encoder, joiner;
        const float split = plan.cached[0] >= 0 ? 0.1f : 0.f;
        if (plan.cached[0] >= 0) {
            frame = engine("frame", "rgb", editor([&](INetworkDefinition& net, IOptimizationProfile& profile) {
                encoder = std::make_unique<Network>(net);
                const Leaf picture = encoder->wrap(input(net, profile, "rgb", 3), 3, high, wide);
                const Leaf features = Lowering(*encoder, model, plan).frame(picture);
                output(net, encoder->tensors[features.id], "feat");
            }),
                0, split);
            if (!frame)
                return false;
        }
        pair = engine("pair", "frame0", editor([&](INetworkDefinition& net, IOptimizationProfile& profile) {
            joiner = std::make_unique<Network>(net);
            const Leaf first = joiner->wrap(input(net, profile, "frame0", channels), channels, high, wide);
            const Leaf second = joiner->wrap(input(net, profile, "frame1", channels), channels, high, wide);
            joiner->time = net.addInput("time", DataType::kFLOAT, Dims4(1, 1, 1, 1));
            const Leaf result = Lowering(*joiner, model, plan).pair(first, second);
            output(net, joiner->tensors[result.id], "out0");
        }),
            split, 1 - split);
        if (!pair)
            return false;
        std::error_code error;
        for (const auto& file : std::filesystem::directory_iterator(folder, error)) {
            if (file.path().extension() == ".engine" && file.path().filename().string().rfind(engines, 0) != 0)
                std::filesystem::remove(file.path(), error);
        }
        // more slots gain little
        for (int count = 0; count < 2; count++) {
            slots.push_back(std::make_unique<Slot>());
            if (open(*slots.back()))
                idle.push_back(slots.back().get());
            else {
                slots.pop_back();
                if (idle.empty()) {
                    fail("tensorrt could not set up the engine");
                    return false;
                }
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

    void pack(const Picture& picture, uint8_t* block, bool in)
    {
        for (int plane = 0; plane < 3; plane++) {
            const int shift = plane > 0 ? half : 0;
            const size_t line = (size_t)width >> shift;
            for (int y = 0; y < height >> shift; y++) {
                uint8_t* outside = picture.data[plane] + y * picture.stride[plane];
                uint8_t* inside = block + planes[plane] + y * line;
                if (in)
                    memcpy(inside, outside, line);
                else
                    memcpy(outside, inside, line);
            }
        }
    }

    Yuv yuv() const
    {
        return { width, height, (int)planes[1], (int)planes[2], half, wide, high, wide * high, color[0], color[1], color[2], color[3], color[4],
            color[5], color[6], color[7], color[8], color[9], color[10], color[11], color[12], color[13] };
    }

    bool make(Slot& slot, Frame& frame, const Picture& picture, uint8_t* host)
    {
        pack(picture, host, true);
        Yuv args = yuv();
        const uint8_t* source = slot.device;
        void* in[] = { &source, &frame.data, &args };
        const Dim3 block = { 16, 16, 1 }, grid = { (unsigned)(wide + 15) / 16, (unsigned)(high + 15) / 16, 1 };
        if (cuda_memcpy(slot.device, host, bytes, TO_DEVICE, slot.stream) || cuda_launch(kernels.yuv_in, grid, block, in, 0, slot.stream))
            return false;
        if (slot.frame) {
            if (!slot.frame->setTensorAddress("rgb", frame.data)
                || !slot.frame->setTensorAddress("feat", (char*)frame.data + (size_t)3 * wide * high * 2) || !slot.frame->enqueueV3(slot.stream))
                return false;
        }
        return !cuda_event_record(frame.done, slot.stream);
    }

    bool run(Slot& slot, const Picture& first, const Picture& second, float time, const Picture& output)
    {
        const auto align = [](size_t size) { return (size + 255) / 256 * 256; };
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
                made = made && make(slot, *frames[index], *pictures[index], slot.host + index * align(bytes));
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
        const size_t result = align(bytes), moment = result + align(tensor);
        float* stored = (float*)(slot.host + 3 * align(bytes));
        *stored = time;
        if (cuda_memcpy(slot.device + moment, stored, sizeof(float), TO_DEVICE, slot.stream)
            || !slot.pair->setTensorAddress("frame0", frames[0]->data) || !slot.pair->setTensorAddress("frame1", frames[1]->data)
            || !slot.pair->setTensorAddress("time", slot.device + moment) || !slot.pair->setTensorAddress("out0", slot.device + result)
            || !slot.pair->enqueueV3(slot.stream))
            return false;
        Yuv args = yuv();
        const void* rgb = slot.device + result;
        void* sink = slot.device;
        void* out[] = { &rgb, &sink, &args };
        const unsigned count = (unsigned)(width * height + (width >> half) * (height >> half));
        uint8_t* host = slot.host + 2 * align(bytes);
        if (cuda_launch(kernels.yuv_out, { (count + 255) / 256, 1, 1 }, { 256, 1, 1 }, out, 0, slot.stream)
            || cuda_memcpy(host, slot.device, bytes, TO_HOST, slot.stream) || cuda_event_record(slot.done, slot.stream) || cuda_event_wait(slot.done))
            return false;
        clean.done = true;
        pack(output, host, false);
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

EXPORT void* rife_create(const char* models)
{
    return guard(
        [&]() -> void* {
            forget();
            if (!load_libraries())
                return nullptr;
            int count = 0;
            if (!cuda_ok(cuda_device_count(&count)) || count < 1)
                return nullptr;
            auto group = std::make_unique<Devices<Rife>>();
            for (int i = 0; i < count; i++) {
                auto engine = std::make_unique<Rife>();
                engine->folder = std::filesystem::u8path(models);
                engine->device = i;
                if (i)
                    engine->suffix = "-gpu" + std::to_string(i);
                group->add(std::move(engine));
            }
            return group.release();
        },
        nullptr);
}

EXPORT int rife_prepare(void* rife, int width, int height, int bt601, int full, int yuv444, void (*report)(void*, float), void* user)
{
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
                const bool ready = engine.prepare(width, height, bt601, full, yuv444);
                engine.monitor.report = nullptr;
                return ready ? (int)engine.slots.size() : 0;
            },
            0);
    });
}

// thread safe
EXPORT int rife_process(void* rife, const Picture* first, const Picture* second, float time, const Picture* output)
{
    return ((Devices<Rife>*)rife)->process([&](Rife& engine) {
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
