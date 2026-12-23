#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "command.h"
#include "gpu.h"
#include "layer.h"
#include "modelbin.h"
#include "net.h"
#include "paramdict.h"
#include "pipeline.h"

#include "exchange.h"
#include "network.h"
#include "yuv.h"

#include "conv.comp.hex.h"
#include "fill.comp.hex.h"
#include "finish.comp.hex.h"
#include "glue.comp.hex.h"
#include "join.comp.hex.h"
#include "spread.comp.hex.h"

namespace {

// the convolutions work on buffers, all that moves or resizes a picture reads images
struct Tensor {
    ncnn::VkMat buffer;
    std::vector<ncnn::VkImageMat> images;
};

// the flow net of rife in one command buffer
// the convolutions are cooperative matrix shaders on tensors with 16 channels in a pixel, or those of ncnn without that support
class Graph : public Backend {
public:
    struct Step {
        enum Kind { LAYER, CONVOLVE, JOIN, FILL, SPREAD, FINISH } kind;
        const ncnn::Layer* layer = nullptr;
        const ncnn::Pipeline* shader = nullptr;
        // the tensor in a buffer that the step reads, and if it is the last step that does
        int input = -1;
        bool last = false;
        // a tensor and which of its images
        std::vector<std::pair<int, int>> textures;
        int output = -1;
        int w = 0, h = 0, channels = 0;
        ncnn::VkMat weights;
        float slope = 1;
        int64_t macs = 0;
    };

    struct Program {
        std::vector<Step> steps;
        int tensors = 0;
        // the tensors in images that the steps write
        std::vector<Leaf> spreads;
        int output = -1;
    };

    // the features of a frame, if the model has them, and the net of a pair
    Program frame, pair;

    ~Graph()
    {
        clear();
    }

    void load(const std::filesystem::path& folder, const ncnn::VulkanDevice* device, const ncnn::Option& options)
    {
        gpu = device;
        opt = options;
        model = read_model(folder);
        plan = plan_of(model);
        const auto& info = gpu->info;
        if (opt.use_cooperative_matrix && opt.use_fp16_storage && opt.use_fp16_arithmetic && info.support_VK_KHR_cooperative_matrix()
            && info.queryCooperativeMatrixFeatures().cooperativeMatrix && info.queryMaintenance4Features().maintenance4 && info.subgroup_size() == 32
            && ((info.min_subgroup_size() == 32 && info.max_subgroup_size() == 32)
                || (info.support_subgroup_size_control()
                    && (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)))
            && info.max_compute_workgroup_subgroups() >= 4 && info.max_shared_memory_size() >= 20480) {
            for (const auto& m : info.queryCooperativeMatrixSubProperties()) {
                if (m.MSize == 16 && m.NSize == 16 && m.KSize == 16 && m.scope == VK_SCOPE_SUBGROUP_KHR && m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR
                    && m.BType == m.AType && m.CType == m.AType && m.ResultType == m.AType && !m.saturatingAccumulation) {
                    if (ncnn::compile_spirv_module(conv_comp_data, sizeof(conv_comp_data), opt, conv_code))
                        conv_code.clear();
                    break;
                }
            }
        }
    }

    bool has_features() const
    {
        return plan.cached[0] >= 0;
    }

    static std::vector<VkFormat> formats(const Leaf& spread)
    {
        const VkFormat four = VK_FORMAT_R16G16B16A16_SFLOAT, one = VK_FORMAT_R16_SFLOAT;
        switch (spread.c) {
        case 4:
            return { four };
        case 5:
            return { four, one };
        case 13:
            return { four, one, four, four };
        }
        throw std::runtime_error("the model has a block that is not supported");
    }

    void lower(const YuvLayout& layout, int wide, int high)
    {
        const VkPhysicalDevice device = gpu->info.physicalDevice();
        const bool deep = layout.depth > 8;
        if (!Texture::supported(device, layout.width, layout.height, Upload::luma_formats[deep], Texture::TRANSFER)
            || !Texture::supported(device, layout.width >> layout.half, layout.height >> layout.half, Upload::chroma_formats[deep], Texture::TRANSFER)
            || !Texture::supported(device, wide, high, VK_FORMAT_R16G16B16A16_SFLOAT, Texture::SHADER)
            || !Texture::supported(device, wide, high, VK_FORMAT_R16_SFLOAT, Texture::SHADER))
            throw std::runtime_error("the gpu does not support the textures for this video");
        if (layout.packed_size > gpu->info.physicalDeviceProperties().limits.maxStorageBufferRange)
            throw std::runtime_error("the output exceeds the gpu buffer limit");

        const bool same = wide == width && high == height && layout.half == yuv.half && layout.depth == yuv.depth && layout.shrink == yuv.shrink;
        yuv = layout;
        spreads_last = yuv.shrink > 1;
        if (same)
            return;
        clear();
        width = height = 0;
        weights = new ncnn::VkWeightAllocator(gpu);
        if (has_features()) {
            current = &frame;
            const Leaf features = Lowering(*this, model, plan).frame(leaf(3, wide, high));
            if (frame.spreads.size() != 1 || frame.spreads[0].id != features.id || features.c != plan.features)
                throw std::runtime_error("the model has frame features that are not supported");
            seal(frame);
        }
        current = &pair;
        const auto both = [&](int channels) { return std::vector<Leaf> { leaf(channels, wide, high), leaf(channels, wide, high) }; };
        const std::vector<Leaf> pictures = both(3);
        Lowering(*this, model, plan).pair(pictures, has_features() ? both(4) : std::vector<Leaf>());
        seal(pair);
        width = wide;
        height = high;
    }

    // the images and the output of the program are there, the other buffers are made here and let go after their last step
    int run(const Program& program, std::vector<Tensor>& tensors, float time, ncnn::VkCompute& cmd, const ncnn::Option& options,
        const std::function<int()>& flush, int64_t& work, int64_t submit) const
    {
        for (const Step& step : program.steps) {
            // a submit ends after this many multiply-adds
            if (work >= submit) {
                work = 0;
                if (flush())
                    return 1;
            }
            Tensor& out = tensors[step.output];
            if (step.kind == Step::LAYER) {
                if (step.layer->forward(tensors[step.input].buffer, out.buffer, cmd, options))
                    return 1;
            } else {
                if (out.images.empty() && out.buffer.empty())
                    out.buffer = step.kind == Step::FILL ? plain_tensor(step, options) : wide_tensor(step, options);
                record(step, tensors, time, cmd);
            }
            work += step.macs;
            if (step.last)
                tensors[step.input].buffer.release();
        }
        return 0;
    }

    Leaf convolution(const Leaf& input, const Kernel& kernel) override
    {
        return convolve(input, kernel, 3, (input.w - 1) / kernel.stride + 1, (input.h - 1) / kernel.stride + 1);
    }

    // the kernel makes one row and one column more
    Leaf unfold(const Leaf& input, const Kernel& kernel, int) override
    {
        return convolve(input, kernel, 2, input.w + 1, input.h + 1);
    }

    Leaf join(const Glue& glue, const Kernel& kernel) override
    {
        const bool matrix = !conv_code.empty();
        const int side = matrix ? 2 : 1;
        const Leaf last = glue.blocks.empty() ? Leaf() : glue.blocks.back();
        Source source(glue, glue.blocks.size(), matrix);
        source.define("PACKS", (glue.channels + 3) / 4);
        source.define("PICTURES", glue.pictures.size());
        source.define("FEATURES", !glue.features.empty());
        source.define("FLOWS", glue.blocks.size());
        source.define("SCALE", std::to_string(glue.scale) + ".0");
        source.define("SHRINK", yuv.shrink);
        // an input that is smaller than the picture takes the mean of the 4 pixels around its center
        source.define("SAMPLES", !glue.blocks.empty() && glue.scale > 1 ? 4 : 1);
        source.define("EXTRAS", last.c > 5 ? glue.pictures[0].w / last.w : 0);
        source.define("OUTPUT", source.textures.size());
        source.define("BLOCKS", blocks_of(kernel.outputs));
        source.define("CHANNELS", glue.channels);
        source.add(glue_comp_data);

        Step step = { matrix ? Step::JOIN : Step::FILL };
        step.textures = source.textures;
        step.w = glue.pictures[0].w / glue.scale / side;
        step.h = glue.pictures[0].h / glue.scale / side;
        step.channels = matrix ? kernel.outputs : glue.channels;
        if (!matrix) {
            source.add(fill_comp_data);
            step.shader = shader(source.text, false);
            return convolution(emit(step), kernel);
        }
        source.add(join_comp_data);
        step.shader = shader(source.text, true);
        weigh(step, kernel, true);
        return emit(step);
    }

    Leaf spread(const Leaf& tiles, int shift) override
    {
        Source source({ }, 0, false);
        source.define("CHANNELS", tiles.c);
        source.define("SHIFT", shift);
        source.define("PACK", conv_code.empty() ? 4 : 16);
        source.add(spread_comp_data);
        Step step = { Step::SPREAD };
        step.shader = shader(source.text, false);
        step.input = tiles.id;
        step.w = tiles.w;
        step.h = tiles.h;
        step.channels = tiles.c;
        const Leaf made = emit(step);
        current->spreads.push_back(made);
        return made;
    }

    void finish(const Glue& glue) override
    {
        const int bits = yuv.depth > 8 ? 16 : 8;
        Source source(glue, glue.blocks.size() - !spreads_last, false);
        source.define("TILED", !spreads_last);
        source.define("SHRINK", yuv.shrink);
        source.define("OUTPUT", source.textures.size());
        source.define("BITS", bits);
        source.define("HALF", yuv.half);
        source.define("PACK", conv_code.empty() ? 4 : 16);
        source.add(finish_comp_data);
        Step step = { Step::FINISH };
        step.shader = shader(source.text, false);
        step.textures = source.textures;
        step.input = spreads_last ? -1 : glue.blocks.back().id;
        step.channels = 3;
        current->output = emit(step).id;
    }

private:
    // a shader that reads both frames through the flow of the blocks
    struct Source {
        std::string text = "#version 450\n#extension GL_EXT_control_flow_attributes : require\n";
        std::vector<std::pair<int, int>> textures;

        Source(const Glue& glue, size_t blocks, bool matrix)
        {
            text += matrix ? "#extension GL_KHR_shader_subgroup_basic : require\n"
                             "#extension GL_KHR_memory_scope_semantics : require\n"
                             "#extension GL_EXT_shader_explicit_arithmetic_types : require\n"
                             "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n"
                             "#extension GL_EXT_shader_16bit_storage : require\n"
                             "#extension GL_KHR_cooperative_matrix : require\n"
                           : "#if NCNN_fp16_storage\n"
                             "#extension GL_EXT_shader_16bit_storage : require\n"
                             "#endif\n";
            for (size_t side = 0; side < glue.pictures.size(); side++) {
                sampler("luma" + std::to_string(side), glue.pictures[side].id, 0);
                sampler("chroma" + std::to_string(side), glue.pictures[side].id, 1);
            }
            for (size_t side = 0; side < glue.features.size(); side++)
                sampler("features" + std::to_string(side), glue.features[side].id, 0);
            std::string flow = "vec4(0.0)", mask = "0.0";
            for (size_t index = 0; index < blocks; index++) {
                const Leaf& block = glue.blocks[index];
                const std::string name = std::to_string(index), scale = std::to_string(glue.pictures[0].w / block.w) + ".0";
                const bool last = index + 1 == glue.blocks.size();
                sampler("flow" + name, block.id, 0);
                flow += " + " + scale + " * textureLod(flow" + name + ", at / " + scale + ", 0.0)";
                if (glue.sums_mask || last) {
                    sampler("mask" + name, block.id, 1);
                    mask += " + textureLod(mask" + name + ", at / " + scale + ", 0.0).r";
                }
                if (last && block.c > 5) {
                    sampler("extra0", block.id, 2);
                    sampler("extra1", block.id, 3);
                }
            }
            text += "vec4 flow_at(vec2 at)\n{\n    return " + flow + ";\n}\n\nfloat mask_at(vec2 at)\n{\n    return " + mask + ";\n}\n\n";
        }

        void define(const std::string& name, const std::string& value) { text += "#define " + name + " " + value + "\n"; }
        void define(const std::string& name, size_t value) { define(name, std::to_string(value)); }

        void sampler(const std::string& name, int tensor, int image)
        {
            text += "layout(binding = " + std::to_string(textures.size()) + ") uniform sampler2D " + name + ";\n";
            textures.push_back({ tensor, image });
        }

        template <size_t N> void add(const char (&code)[N])
        {
            text.append(code, N);
        }
    };

    const ncnn::VulkanDevice* gpu = nullptr;
    ncnn::Option opt;
    std::vector<uint32_t> conv_code;
    std::map<std::string, std::unique_ptr<ncnn::Pipeline>> shaders;
    std::map<std::vector<int>, std::unique_ptr<ncnn::Pipeline>> matrix_shaders;
    ncnn::VkAllocator* weights = nullptr;
    Model model;
    Plan plan;
    YuvLayout yuv;
    std::vector<ncnn::Layer*> layers;
    Program* current = nullptr;
    int width = 0, height = 0;

    ncnn::Pipeline* shader(const std::string& text, bool matrix)
    {
        std::unique_ptr<ncnn::Pipeline>& made = shaders[text];
        if (!made) {
            std::vector<uint32_t> spirv;
            if (ncnn::compile_spirv_module(text.data(), (int)text.size(), opt, spirv))
                throw std::runtime_error("rife could not load its model on the gpu");
            made = pipeline(spirv, { }, matrix ? 4 : 0);
        }
        return made.get();
    }

    // a shader with matrices runs in this many subgroups
    std::unique_ptr<ncnn::Pipeline> pipeline(const std::vector<uint32_t>& code, const std::vector<ncnn::vk_specialization_type>& specs, int subgroups) const
    {
        auto made = std::make_unique<ncnn::Pipeline>(gpu);
        if (subgroups) {
            made->set_subgroup_size(32);
            made->set_local_size_xyz(32, subgroups, 1);
        } else {
            made->set_optimal_local_size_xyz(8, 8, 1);
        }
        if (made->create(code.data(), code.size() * sizeof(uint32_t), specs))
            throw std::runtime_error("rife could not load its model on the gpu");
        return made;
    }

    void clear()
    {
        for (Program* program : { &frame, &pair })
            *program = Program();
        for (ncnn::Layer* layer : layers) {
            layer->destroy_pipeline(opt);
            delete layer;
        }
        layers.clear();
        // the allocator of the weights frees its memory only when it goes
        delete weights;
        weights = nullptr;
    }

    Leaf leaf(int channels, int w, int h)
    {
        return { current->tensors++, channels, h, w };
    }

    Leaf emit(Step& step)
    {
        const Leaf made = leaf(step.channels, step.w, step.h);
        step.output = made.id;
        current->steps.push_back(std::move(step));
        return made;
    }

    static void seal(Program& program)
    {
        std::set<int> read;
        for (auto step = program.steps.rbegin(); step != program.steps.rend(); ++step)
            step->last = step->input >= 0 && read.insert(step->input).second;
    }

    static int blocks_of(int channels)
    {
        return (channels + 15) / 16;
    }

    static int pitch_of(int w)
    {
        return (w + 31) / 16 * 16;
    }

    // a row starts and ends with a pixel of zeros, and a tile of 16 pixels that starts in a row ends before the next one
    static ncnn::VkMat wide_tensor(const Step& step, const ncnn::Option& options)
    {
        ncnn::VkMat mat;
        mat.create(pitch_of(step.w) * step.h + 16, 1, blocks_of(step.channels), (size_t)32, 16, options.blob_vkallocator);
        if (mat.empty())
            throw Lost();
        mat.w = step.w;
        mat.h = step.h;
        return mat;
    }

    static ncnn::VkMat plain_tensor(const Step& step, const ncnn::Option& options)
    {
        const int pack = step.channels % 4 == 0 ? 4 : 1;
        ncnn::VkMat mat;
        mat.create(step.w, step.h, step.channels / pack, (size_t)(pack * (options.use_fp16_storage ? 2 : 4)), pack, options.blob_vkallocator);
        if (mat.empty())
            throw Lost();
        return mat;
    }

    // the rows and the blocks of 16 channels that one subgroup makes, a small picture needs more subgroups to fill the gpu
    static std::pair<int, int> tile_of(const Step& step)
    {
        const int size = step.w * step.h, blocks = blocks_of(step.channels);
        if (size < 1024)
            return { 1, 1 };
        const int rows = size < 4096 ? 2 : 4;
        return { rows, std::min(blocks, blocks % 3 == 0 ? 3 : blocks % 5 == 0 ? 5 : blocks % 4 == 0 ? rows : 2) };
    }

    Leaf convolve(const Leaf& input, const Kernel& kernel, int side, int w, int h)
    {
        Step step = { conv_code.empty() ? Step::LAYER : Step::CONVOLVE };
        step.input = input.id;
        step.w = w;
        step.h = h;
        step.channels = kernel.outputs;
        if (conv_code.empty()) {
            step.layer = make_layer(kernel, side);
            step.macs = (int64_t)w * h * (int64_t)kernel.weight.size();
            return emit(step);
        }
        const auto [rows, blocks] = tile_of(step);
        std::unique_ptr<ncnn::Pipeline>& made = matrix_shaders[{ blocks_of(kernel.outputs), blocks_of(kernel.inputs), side, kernel.stride, rows, blocks }];
        if (!made) {
            std::vector<ncnn::vk_specialization_type> specs(6);
            const int numbers[6] = { blocks_of(kernel.outputs), blocks_of(kernel.inputs), side, kernel.stride, rows, blocks };
            for (int index = 0; index < 6; index++)
                specs[index].i = numbers[index];
            made = pipeline(conv_code, specs, 1);
        }
        step.shader = made.get();
        weigh(step, kernel, false);
        return emit(step);
    }

    // the bias, then the weights in the order in which the shader reads them
    void weigh(Step& step, const Kernel& kernel, bool joined)
    {
        const int inputs = kernel.inputs, outputs = kernel.outputs, blocks = blocks_of(outputs), taps = (int)kernel.weight.size() / inputs / outputs;
        const int groups = joined ? (inputs + 3) / 4 * 3 : blocks_of(inputs) * taps;
        ncnn::Mat packed(blocks * 16 * (1 + groups * 16));
        if (packed.empty())
            throw Lost();
        packed.fill(0.f);
        std::copy(kernel.bias.begin(), kernel.bias.end(), (float*)packed.data);
        for (int o = 0; o < outputs; o++) {
            for (int c = 0; c < inputs; c++) {
                for (int tap = 0; tap < taps; tap++) {
                    const int at = joined ? ((c / 4 * 3 + tap / 3) * 16 + tap % 3 * 4 + c % 4) * blocks * 16 + o
                                          : ((o / 16 * groups + c / 16 * taps + tap) * 16 + c % 16) * 16 + o % 16;
                    packed[blocks * 16 + at] = kernel.weight[((size_t)o * inputs + c) * taps + tap];
                }
            }
        }
        ncnn::VkWeightStagingAllocator staging(gpu);
        ncnn::Option options = opt;
        options.blob_vkallocator = weights;
        options.staging_vkallocator = &staging;
        ncnn::VkTransfer cmd(gpu);
        cmd.record_upload(packed, step.weights, options);
        if (cmd.submit_and_wait() || step.weights.empty())
            throw Lost();
        step.slope = kernel.activated ? kernel.slope : 1.f;
        step.macs = (int64_t)step.w * step.h * (int64_t)kernel.weight.size();
    }

    ncnn::Layer* make_layer(const Kernel& kernel, int side)
    {
        ncnn::Layer* made = ncnn::create_layer_vulkan("Convolution");
        layers.push_back(made);
        made->vkdev = gpu;
        ncnn::ParamDict pd;
        pd.set(0, kernel.outputs);
        pd.set(1, side);
        pd.set(3, kernel.stride);
        pd.set(4, 1);
        pd.set(5, 1);
        pd.set(6, (int)kernel.weight.size());
        if (kernel.activated) {
            pd.set(9, 2);
            ncnn::Mat params(1);
            params[0] = kernel.slope;
            pd.set(10, params);
        }
        const ncnn::Mat parts[2] = { ncnn::Mat((int)kernel.weight.size(), (void*)kernel.weight.data()).clone(),
            ncnn::Mat(kernel.outputs, (void*)kernel.bias.data()).clone() };
        ncnn::VkWeightStagingAllocator staging(gpu);
        ncnn::Option options = opt;
        options.blob_vkallocator = weights;
        options.staging_vkallocator = &staging;
        ncnn::VkTransfer cmd(gpu);
        if (made->load_param(pd) || made->load_model(ncnn::ModelBinFromMatArray(parts)) || made->create_pipeline(opt)
            || made->upload_model(cmd, options) || cmd.submit_and_wait())
            throw std::runtime_error("rife could not load its model on the gpu");
        return made;
    }

    void record(const Step& step, const std::vector<Tensor>& tensors, float time, ncnn::VkCompute& cmd) const
    {
        const Tensor& out = tensors[step.output];
        std::vector<ncnn::VkMat> buffers;
        if (step.input >= 0)
            buffers.push_back(tensors[step.input].buffer);
        const ncnn::VkMat in = buffers.empty() ? ncnn::VkMat() : buffers[0];
        if (out.images.empty())
            buffers.push_back(out.buffer);
        if (!step.weights.empty())
            buffers.push_back(step.weights);
        std::vector<ncnn::VkImageMat> images = out.images;
        for (const auto& [tensor, image] : step.textures)
            images.push_back(tensors[tensor].images[image]);

        std::vector<ncnn::vk_constant_type> constants;
        const auto integers = [&](std::initializer_list<int> values) {
            for (int value : values)
                constants.emplace_back().i = value;
        };
        const auto reals = [&](std::initializer_list<float> values) {
            for (float value : values)
                constants.emplace_back().f = value;
        };
        ncnn::VkMat grid;
        grid.w = step.w;
        grid.h = step.h;
        grid.c = 1;
        const int pitch = in.elempack == 16 ? pitch_of(in.w) : in.w;
        if (step.kind == Step::CONVOLVE) {
            const auto [rows, blocks] = tile_of(step);
            integers({ in.h, pitch, (int)in.cstep, step.w, step.h, pitch_of(step.w), (int)out.buffer.cstep });
            reals({ step.slope });
            grid.w = (step.w + 15) / 16 * 32;
            grid.h = (step.h + rows - 1) / rows;
            grid.c = (out.buffer.c + blocks - 1) / blocks;
        } else if (step.kind == Step::SPREAD) {
            integers({ step.w, step.h, pitch, (int)in.cstep });
        } else if (step.kind == Step::FINISH) {
            // the output is counted in words, a step makes a word of each chroma plane
            const int size = yuv.depth > 8 ? 2 : 1, wide = 4 / size << yuv.half;
            const int u = (int)yuv.chroma_start() * size / 4, v = u + (int)yuv.chroma_size() * size / 4;
            integers({ pitch, (int)in.cstep, yuv.pitch * size / 4, u, v });
            reals({ yuv.unit });
            grid.w = (yuv.width + wide - 1) / wide;
            grid.h = (yuv.height + yuv.half) >> yuv.half;
        } else {
            const Color& color = yuv.color;
            integers({ step.w, step.h, pitch_of(step.w), (int)out.buffer.cstep });
            reals({ step.slope, time, color.luma_scale, color.luma_bias, color.chroma_scale, color.chroma_bias });
            reals({ color.r_v, color.g_u, color.g_v, color.b_u, color.chroma_step });
            if (step.kind == Step::JOIN) {
                grid.w = (step.w + 15) / 16 * 32;
                grid.h = (step.h + 3) / 4 * 4;
            }
        }
        cmd.record_pipeline(step.shader, buffers, images, constants, grid);
    }
};

}
