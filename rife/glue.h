#pragma once

#include <mutex>

#include "tensorrt.h"

namespace {

const char* const GLUE = "RifeGlue";

struct Spec {
    enum Kind { JOIN, SPREAD, FINISH } kind;
    // the blocks before this step
    int moved;
    Motion motion;
    // the pixels of the picture in a pixel of the input of a join, and in one of the input of the engine
    int scale, padding;
    int packs, outputs;
    float slope;
    int shift;
    bool sums_mask;

    JoinKind join() const
    {
        return { packs, (outputs + 7) / 8, moved, moved && scale > 1 ? 4 : 1 };
    }
};

// the steps of an execution context take the scene that is set while tensorrt makes it
thread_local const Scene* attached = nullptr;

// a step between the convolutions, the scene names what it reads and writes besides its tensors
class Step : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    explicit Step(const Spec& spec, const Scene* scene = nullptr)
        : spec(spec)
        , scene(scene)
    {
        fields.nbFields = 1;
        fields.fields = &field;
    }

    Step(const Step& other)
        : Step(other.spec, other.scene)
    {
    }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD)
            return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME)
            return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }

    IPluginV3* clone() noexcept override
    {
        try {
            return new Step(*this);
        } catch (...) {
            return nullptr;
        }
    }

    const char* getPluginName() const noexcept override
    {
        return GLUE;
    }
    const char* getPluginVersion() const noexcept override
    {
        return "5";
    }
    const char* getPluginNamespace() const noexcept override
    {
        return "interpolini";
    }

    int32_t configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* types, int32_t, const DataType*, int32_t) const noexcept override
    {
        types[0] = DataType::kHALF;
        return 0;
    }

    // a step without a tensor as its result gives one number, which the steps after it wait for
    int32_t getOutputShapes(
        const DimsExprs* inputs, int32_t, const DimsExprs*, int32_t, DimsExprs* outputs, int32_t, IExprBuilder& builder) noexcept override
    {
        const bool join = spec.kind == Spec::JOIN;
        const auto side = [&](int d) {
            return join ? builder.operation(DimensionOperation::kPROD, *inputs[0].d[d], *builder.constant(spec.padding / spec.scale / 2))
                        : builder.constant(1);
        };
        outputs[0].nbDims = 4;
        outputs[0].d[0] = builder.constant(1);
        outputs[0].d[1] = builder.constant(join ? spec.outputs : 1);
        outputs[0].d[2] = side(2);
        outputs[0].d[3] = side(3);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* inOut, int32_t inputs, int32_t) noexcept override
    {
        const PluginTensorDesc& desc = inOut[pos].desc;
        if (pos == 0)
            return desc.type == DataType::kFLOAT && desc.format == TensorFormat::kLINEAR;
        const bool pixels = spec.kind == Spec::JOIN ? pos == inputs : pos == 1;
        return desc.type == DataType::kHALF && desc.format == (pixels ? TensorFormat::kHWC8 : TensorFormat::kLINEAR);
    }

    int32_t getNbOutputs() const noexcept override
    {
        return 1;
    }

    int32_t onShapeChange(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void*,
        cudaStream_t stream) noexcept override
    {
        // tensorrt also times the steps of a build
        if (!scene)
            return 0;
        if (spec.kind == Spec::JOIN) {
            const Dims& size = outputDesc[0].dims;
            const unsigned w = (unsigned)size.d[3], h = (unsigned)size.d[2];
            Join args = { *scene, inputs[1], outputs[0], (int)w, (int)h, spec.motion, (float)spec.scale, 1.f / spec.scale, spec.slope };
            void* params[] = { &args };
            return cuda_launch(kernels.joins[spec.join()], { (w + 15) / 16, (h + 3) / 4, 1 }, { 32, 4, 1 }, params, 0, stream);
        }
        const Dims& size = inputDesc[1].dims;
        const unsigned w = (unsigned)size.d[3], h = (unsigned)size.d[2];
        const Tiles tiles = { inputs[1], (int)w, (int)h, (int)size.d[1], spec.shift };
        const auto launch = [&](void* kernel, void* args, unsigned wide, unsigned high) {
            return cuda_launch(
                kernel, { ((w << spec.shift) + wide - 1) / wide, ((h << spec.shift) + high - 1) / high, 1 }, { 32, 8, 1 }, &args, 0, stream);
        };
        if (spec.kind == Spec::SPREAD || scene->shrink > 1) {
            Spread args = { { }, tiles };
            std::copy_n(scene->write[spec.moved], PLANE_COUNT, args.surfaces);
            const int error = launch(kernels.spread, &args, 32, 8);
            if (error || spec.kind == Spec::SPREAD)
                return error;
        }
        Finish args = { *scene, tiles, spec.motion };
        return launch(kernels.finishes[{ spec.moved, spec.sums_mask }], &args, 256 / scene->shrink, 16 / scene->shrink);
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override
    {
        return new (std::nothrow) Step(spec, attached);
    }

    const PluginFieldCollection* getFieldsToSerialize() noexcept override
    {
        return &fields;
    }

private:
    Spec spec;
    const Scene* scene;
    PluginField field = PluginField("spec", &spec, PluginFieldType::kINT8, sizeof(Spec));
    PluginFieldCollection fields = { };
};

struct StepCreator : IPluginCreatorV3One {
    PluginFieldCollection names = { 0, nullptr };

    IPluginV3* createPlugin(const char*, const PluginFieldCollection* fields, TensorRTPhase) noexcept override
    {
        if (!fields || fields->nbFields != 1 || !fields->fields[0].data || fields->fields[0].length != sizeof(Spec))
            return nullptr;
        Spec spec;
        memcpy(&spec, fields->fields[0].data, sizeof(spec));
        return new (std::nothrow) Step(spec);
    }

    const PluginFieldCollection* getFieldNames() noexcept override
    {
        return &names;
    }
    const char* getPluginName() const noexcept override
    {
        return GLUE;
    }
    const char* getPluginVersion() const noexcept override
    {
        return "5";
    }
    const char* getPluginNamespace() const noexcept override
    {
        return "interpolini";
    }
};

void register_glue()
{
    static StepCreator creator;
    static std::mutex lock;
    static bool registered = false;
    const std::lock_guard<std::mutex> guard(lock);
    if (!registered)
        registered = plugin_registry()->registerCreator(creator, "interpolini");
}

}
