#pragma once

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "model.h"

namespace {

enum { ADD, SUB, MUL, DIV, RSUB = 7 };

// a tensor of a runtime, which names it by an id
struct Leaf {
    int id = -1;
    int c = 0, h = 0, w = 0;
};

// the input of a block: both frames moved by the flow of the blocks before it, and what the last block gave
struct Glue {
    std::vector<Leaf> pictures, features;
    // flow, mask and maybe 8 more channels of each block, a flow counts in pixels of its block
    std::vector<Leaf> blocks;
    // the mask is the sum of all blocks, or that of the last one
    bool sums_mask = false;
    // the pixels of the picture in a pixel of the input
    int scale = 1;
    int channels = 0;
};

struct Kernel {
    std::string name;
    const std::vector<float>& weight;
    const std::vector<float>& bias;
    int inputs, outputs, stride;
    float slope;
    bool activated;
};

struct Backend {
    // the side of the kernels that unfold, a tile lies around the pixel of its input with 2 and on it with 3
    int unfolded_side = 2;
    // the last block also goes to a texture, for a picture that is larger than the net
    bool spreads_last = false;

    virtual ~Backend() = default;
    virtual Leaf convolution(const Leaf& input, const Kernel& kernel) = 0;
    // a convolution with a stride of 2
    virtual Leaf join(const Glue& glue, const Kernel& kernel) = 0;
    // gives the pixels of a tile of 1 << shift pixels as channels
    virtual Leaf unfold(const Leaf& input, const Kernel& kernel, int shift) = 0;
    virtual Leaf spread(const Leaf& tiles, int shift) = 0;
    // the picture between both frames, the last block is still in tiles unless it was spread
    virtual void finish(const Glue& glue) = 0;
};

struct Size {
    int w = 0, h = 0;

    bool operator==(const Size& other) const
    {
        return w == other.w && h == other.h;
    }

    bool operator!=(const Size& other) const
    {
        return !(*this == other);
    }
};

struct Channel;

// a channel of a tensor that is moved by a flow, weighted by a sigmoid and then resized to each of the sizes
struct Term {
    int leaf = -1, c = 0;
    float k = 1;
    std::vector<Size> sizes;
    std::vector<Channel> flow, weight;
};

struct Channel {
    std::vector<Term> terms;
    float bias = 0, time = 0;
    // 1 for the sigmoid of the sum, -1 for 1 minus the sigmoid
    int sigmoid = 0;
};

bool operator==(const Channel& a, const Channel& b);

bool operator==(const Term& a, const Term& b)
{
    return a.leaf == b.leaf && a.c == b.c && a.k == b.k && a.sizes == b.sizes && a.flow == b.flow && a.weight == b.weight;
}

bool operator==(const Channel& a, const Channel& b)
{
    return a.bias == b.bias && a.time == b.time && a.sigmoid == b.sigmoid && a.terms.size() == b.terms.size()
        && std::is_permutation(a.terms.begin(), a.terms.end(), b.terms.begin());
}

// a constant has no size
struct Value {
    Size size;
    std::vector<Channel> channels;

    int n() const
    {
        return (int)channels.size();
    }

    bool constant() const
    {
        return std::all_of(channels.begin(), channels.end(), [](const Channel& c) { return c.terms.empty() && !c.time && !c.sigmoid; });
    }
};

Value whole(const Leaf& leaf)
{
    Value value;
    value.size = { leaf.w, leaf.h };
    for (int c = 0; c < leaf.c; c++) {
        Term term;
        term.leaf = leaf.id;
        term.c = c;
        term.sizes = { value.size };
        value.channels.push_back({ { term } });
    }
    return value;
}

Value timestep()
{
    Channel channel;
    channel.time = 1;
    return { { }, { channel } };
}

Value crop(const Value& value, int from, int to)
{
    return { value.size, { value.channels.begin() + from, value.channels.begin() + to } };
}

Value concat(const std::vector<Value>& parts)
{
    Value result;
    for (const Value& part : parts) {
        if (part.size.w && result.size.w && part.size != result.size)
            throw std::runtime_error("the model joins values of different sizes");
        if (part.size.w)
            result.size = part.size;
        result.channels.insert(result.channels.end(), part.channels.begin(), part.channels.end());
    }
    return result;
}

Value resize(Value value, Size size)
{
    if (!value.size.w || value.size == size)
        return value;
    value.size = size;
    for (Channel& channel : value.channels) {
        if (channel.sigmoid)
            throw std::runtime_error("the model resizes a sigmoid");
        for (Term& term : channel.terms)
            term.sizes.push_back(size);
    }
    return value;
}

Value scaled(Value value, float k, float bias = 0)
{
    for (Channel& channel : value.channels) {
        if (channel.sigmoid) {
            if (k != -1 || bias != 1)
                throw std::runtime_error("the model scales a sigmoid");
            channel.sigmoid = -channel.sigmoid;
            continue;
        }
        if (k == 0)
            channel.terms.clear();
        for (Term& term : channel.terms)
            term.k *= k;
        channel.bias = channel.bias * k + bias;
        channel.time *= k;
    }
    return value;
}

Value sum(const Value& a, const Value& b)
{
    if (a.n() < b.n())
        return sum(b, a);
    if ((b.n() != a.n() && (b.n() != 1 || !b.constant())) || (a.size.w && b.size.w && a.size != b.size))
        throw std::runtime_error("the model adds values of different sizes");
    Value result = a;
    if (!a.size.w)
        result.size = b.size;
    for (int c = 0; c < a.n(); c++) {
        Channel& to = result.channels[c];
        const Channel& from = b.channels[b.n() == 1 ? 0 : c];
        if (to.sigmoid || from.sigmoid)
            throw std::runtime_error("the model adds to a sigmoid");
        to.terms.insert(to.terms.end(), from.terms.begin(), from.terms.end());
        to.bias += from.bias;
        to.time += from.time;
    }
    return result;
}

Value warp(Value image, const Value& flow)
{
    if (flow.n() != 2 || flow.size != image.size)
        throw std::runtime_error("the model moves an image by a flow of another size");
    for (Channel& channel : image.channels) {
        for (Term& term : channel.terms) {
            if (!term.flow.empty() || !term.weight.empty())
                throw std::runtime_error("the model moves an image twice");
            term.flow = flow.channels;
        }
    }
    return image;
}

Value product(const Value& a, const Value& b)
{
    const auto factor = [](const Value& value) { return value.constant() || (value.n() == 1 && value.channels[0].sigmoid); };
    if (factor(a) && !factor(b))
        return product(b, a);
    Value result = a;
    if (b.constant() && (b.n() == 1 || b.n() == a.n())) {
        for (int c = 0; c < a.n(); c++)
            result.channels[c] = scaled(crop(a, c, c + 1), b.channels[b.n() == 1 ? 0 : c].bias).channels[0];
        return result;
    }
    if (!factor(b) || a.size != b.size)
        throw std::runtime_error("the model has a product that is not supported");
    for (Channel& channel : result.channels) {
        if (channel.sigmoid || channel.bias || channel.time)
            throw std::runtime_error("the model has a product that is not supported");
        for (Term& term : channel.terms)
            term.weight = b.channels;
    }
    return result;
}

struct Plan {
    int inputs[3] = { };
    int output = -1;
    std::vector<int> frame;
    int cached[2] = { -1, -1 };
    int features = 0;
};

bool unfoldable(const Layer& layer)
{
    return layer.is("Deconvolution") && layer.integer(1, 0) == 4 && layer.integer(11, 4) == 4 && layer.integer(3, 1) == 2 && layer.integer(13, 2) == 2
        && layer.integer(2, 1) == 1 && layer.integer(12, 1) == 1 && layer.integer(4, 0) == 1 && layer.integer(15, 1) == 1 && layer.integer(14, 1) == 1
        && layer.integer(16, 1) == 1 && layer.integer(18, 0) == 0 && layer.integer(19, 0) == 0 && layer.integer(20, 0) == 0
        && layer.integer(9, 0) == 0;
}

// the channels from and to of a crop, negative ones count from the end
std::pair<int, int> cropped(const Layer& layer, int n)
{
    const float start = layer.array(9)[0], end = layer.array(10)[0];
    int from = (int)start, to = end >= (float)n ? n : (int)end;
    from = from < 0 ? from + n : from;
    to = to < 0 ? to + n : to;
    if (from < 0 || from >= to || to > n)
        throw std::runtime_error("the model has a crop that is not supported");
    return { from, to };
}

// the channel where each part of a slice starts, and the end, -233 takes the rest
std::vector<int> sliced(const Layer& layer, int n)
{
    std::vector<int> ends = { 0 };
    for (float size : layer.array(0)) {
        const int end = size == -233.f ? n : ends.back() + (int)size;
        if (end <= ends.back() || end > n)
            throw std::runtime_error("the model has a slice that is not supported");
        ends.push_back(end);
    }
    return ends;
}

Plan plan_of(const Model& model)
{
    Plan plan;
    for (int blob = 0; blob < model.blobs; blob++) {
        for (int input = 0; input < 3; input++) {
            if (model.names[blob] == "in" + std::to_string(input))
                plan.inputs[input] = blob;
        }
        if (model.names[blob] == "out0")
            plan.output = blob;
    }
    std::vector<int> depends(model.blobs, 0);
    plan.frame.assign(model.layers.size(), 0);
    for (size_t index = 0; index < model.layers.size(); index++) {
        const Layer& layer = model.layers[index];
        int mask = 0;
        for (int bottom : layer.bottoms)
            mask |= depends[bottom];
        if (layer.is("Input"))
            mask = 1 << (layer.tops[0] == plan.inputs[0] ? 0 : layer.tops[0] == plan.inputs[1] ? 1 : 2);
        for (int top : layer.tops)
            depends[top] = mask;
        if ((mask == 1 || mask == 2) && !layer.is("Input") && !layer.is("Split") && !layer.is("Crop") && !layer.is("Slice") && !layer.bottoms.empty())
            plan.frame[index] = mask;
    }
    std::vector<char> needed(model.layers.size(), 0);
    for (size_t index = model.layers.size(); index-- > 0;) {
        needed[index] |= plan.frame[index] && unfoldable(model.layers[index]);
        for (int bottom : model.layers[index].bottoms) {
            const int writer = model.producer[bottom];
            needed[writer] |= needed[index] && plan.frame[writer];
        }
    }
    for (size_t index = 0; index < model.layers.size(); index++) {
        if (!needed[index])
            plan.frame[index] = 0;
    }
    for (int role = 0; role < 2; role++) {
        std::vector<int> leaving;
        for (size_t index = 0; index < model.layers.size(); index++) {
            for (int bottom : model.layers[index].bottoms) {
                const int writer = model.producer[bottom];
                if (plan.frame[writer] == role + 1 && plan.frame[index] != role + 1
                    && std::find(leaving.begin(), leaving.end(), bottom) == leaving.end())
                    leaving.push_back(bottom);
            }
        }
        const int writer = leaving.size() == 1 ? model.producer[leaving[0]] : -1;
        if (writer < 0 || !unfoldable(model.layers[writer])) {
            plan.frame.assign(model.layers.size(), 0);
            plan.cached[0] = plan.cached[1] = -1;
            return plan;
        }
        plan.cached[role] = leaving[0];
        plan.features = model.layers[writer].integer(0, 0);
    }
    std::vector<const Layer*> frames[2];
    for (size_t index = 0; index < model.layers.size(); index++) {
        if (plan.frame[index])
            frames[plan.frame[index] - 1].push_back(&model.layers[index]);
    }
    bool same = frames[0].size() == frames[1].size();
    for (size_t index = 0; same && index < frames[0].size(); index++) {
        const Layer &a = *frames[0][index], &b = *frames[1][index];
        same = a.type == b.type && a.params == b.params && a.weight == b.weight && a.bias == b.bias;
    }
    if (!same)
        throw std::runtime_error("the model does not encode both frames the same way");
    return plan;
}

struct Lowering {
    Backend& backend;
    const Model& model;
    const Plan& plan;
    std::vector<Value> values;
    std::vector<char> folded;
    Size full;
    std::vector<Leaf> pictures, features, blocks;

    Lowering(Backend& backend, const Model& model, const Plan& plan)
        : backend(backend)
        , model(model)
        , plan(plan)
        , values(model.blobs)
        , folded(model.layers.size(), 0)
    {
    }

    const Value& value_of(int blob) const
    {
        if (blob < 0 || !values[blob].n())
            throw std::runtime_error("the model uses a value that is not there");
        return values[blob];
    }

    static Leaf leaf_of(const Value& value)
    {
        const std::vector<Term>& terms = value.channels[0].terms;
        const Leaf leaf = { terms.empty() ? -1 : terms[0].leaf, value.n(), value.size.h, value.size.w };
        if (!(value.channels == whole(leaf).channels))
            throw std::runtime_error("the model has a value that is not supported");
        return leaf;
    }

    // both pictures and the features of both, moved by the flow of the blocks
    std::vector<Value> moved(const Glue& glue, const Value& flow) const
    {
        std::vector<Value> result;
        for (const std::vector<Leaf>& frames : { glue.pictures, glue.features }) {
            for (size_t side = 0; side < frames.size(); side++) {
                const Value image = whole(frames[side]);
                result.push_back(glue.blocks.empty() ? image : warp(image, crop(flow, (int)side * 2, (int)side * 2 + 2)));
            }
        }
        return result;
    }

    // the flow, the mask and the other channels at the size of the picture
    Value estimate(const Glue& glue) const
    {
        Value flow, mask;
        for (const Leaf& block : glue.blocks) {
            const Value value = resize(whole(block), full);
            const Value step = scaled(crop(value, 0, 4), (float)full.w / (float)block.w);
            flow = flow.n() ? sum(flow, step) : step;
            mask = glue.sums_mask && mask.n() ? sum(mask, crop(value, 4, 5)) : crop(value, 4, 5);
        }
        const Leaf& last = glue.blocks.back();
        return concat({ flow, mask, crop(resize(whole(last), full), 5, last.c) });
    }

    Value input_of(const Glue& glue) const
    {
        const Size size = { full.w / glue.scale, full.h / glue.scale };
        if (glue.pictures.size() == 1)
            return resize(whole(glue.pictures[0]), size);
        const Value state = glue.blocks.empty() ? Value() : estimate(glue);
        std::vector<Value> parts = moved(glue, state);
        parts.push_back(timestep());
        if (state.n()) {
            parts.push_back(crop(state, 4, state.n()));
            parts.push_back(scaled(crop(state, 0, 4), 1 / (float)glue.scale));
        }
        return resize(concat(parts), size);
    }

    Value output_of(const Glue& glue) const
    {
        const Value state = estimate(glue);
        const std::vector<Value> sides = moved(glue, state);
        Value weight = crop(state, 4, 5);
        weight.channels[0].sigmoid = 1;
        return sum(product(sides[0], weight), product(sides[1], scaled(weight, -1, 1)));
    }

    // the glue that gives the value, or an error
    template <typename Make> Glue matching(Glue glue, const Value& value, Make make) const
    {
        for (bool sums : { false, true }) {
            glue.sums_mask = sums;
            const Value made = make(glue);
            if (made.size == value.size && made.channels == value.channels)
                return glue;
        }
        throw std::runtime_error("the model has an input that is not supported");
    }

    Value made(const Value& input, const Kernel& kernel)
    {
        if (kernel.stride == 1)
            return whole(backend.convolution(leaf_of(input), kernel));
        const std::vector<Term>& terms = input.channels[0].terms;
        const bool stored = !terms.empty() && std::none_of(pictures.begin(), pictures.end(), [&](const Leaf& p) { return p.id == terms[0].leaf; });
        if (stored)
            return whole(backend.convolution(leaf_of(input), kernel));
        Glue glue = { pictures, features, blocks };
        glue.scale = std::max(1, full.w / std::max(1, input.size.w));
        glue.channels = input.n();
        return whole(backend.join(matching(glue, input, [&](const Glue& glue) { return input_of(glue); }), kernel));
    }

    int root(int blob) const
    {
        while (model.layers[model.producer[blob]].is("Split"))
            blob = model.layers[model.producer[blob]].bottoms[0];
        return blob;
    }

    bool binary(int index, int op) const
    {
        const Layer& layer = model.layers[index];
        return layer.is("BinaryOp") && layer.bottoms.size() == 2 && layer.integer(0, 0) == op;
    }

    void convolve(int index)
    {
        const Layer& layer = model.layers[index];
        const int outputs = layer.integer(0, 0), stride = layer.integer(3, 1);
        const bool square = layer.integer(1, 0) == 3 && layer.integer(11, 3) == 3 && layer.integer(2, 1) == 1 && layer.integer(12, 1) == 1
            && stride == layer.integer(13, stride) && layer.integer(4, 0) == 1 && layer.integer(14, 1) == 1 && layer.integer(15, 1) == 1
            && layer.integer(16, 1) == 1 && layer.integer(7, 1) == 1 && (stride == 1 || stride == 2);
        const Value& input = value_of(layer.bottoms[0]);
        const int inputs = input.n();
        const int activation = layer.integer(9, 0);
        if (!square || (activation != 0 && activation != 2) || (int)layer.weight.size() != outputs * inputs * 9)
            throw std::runtime_error("the model has a convolution that is not supported");
        const std::vector<float> bias = layer.bias.empty() ? std::vector<float>(outputs, 0.f) : layer.bias;
        const float slope = activation == 2 ? layer.array(10)[0] : 0.f;

        int top = layer.tops[0];
        int fused[3] = { -1, -1, -1 };
        std::vector<float> weight = layer.weight, shifted = bias;
        bool residual = false;
        if (stride == 1 && activation == 0 && inputs == outputs && model.readers[top].size() == 1) {
            int at = model.readers[top][0];
            const float* beta = nullptr;
            bool possible = true;
            if (binary(at, MUL) && model.layers[at].bottoms[0] == top) {
                const Layer& constant = model.layers[model.producer[model.layers[at].bottoms[1]]];
                possible
                    = constant.is("MemoryData") && constant.integer(0, 0) == 1 && constant.integer(1, 1) == 1 && constant.integer(2, 1) == outputs;
                beta = possible ? constant.data.data() : nullptr;
                fused[0] = at;
                top = model.layers[at].tops[0];
                possible = possible && model.readers[top].size() == 1;
                if (possible)
                    at = model.readers[top][0];
            }
            if (possible && binary(at, ADD)) {
                const Layer& add = model.layers[at];
                const int other = add.bottoms[add.bottoms[0] == top ? 1 : 0];
                top = add.tops[0];
                if (root(other) == root(layer.bottoms[0]) && model.readers[top].size() == 1 && model.layers[model.readers[top][0]].is("ReLU")) {
                    fused[1] = at;
                    fused[2] = model.readers[top][0];
                    residual = true;
                }
            }
            if (residual) {
                for (int o = 0; o < outputs; o++) {
                    const float scale = beta ? beta[o] : 1.f;
                    shifted[o] = bias[o] * scale;
                    for (int k = 0; k < outputs * 9; k++)
                        weight[(size_t)o * outputs * 9 + k] *= scale;
                    weight[((size_t)o * outputs + o) * 9 + 4] += 1;
                }
            } else {
                fused[0] = -1;
            }
        }
        if (residual) {
            for (int index : fused) {
                if (index >= 0)
                    folded[index] = 1;
            }
            const Layer& relu = model.layers[fused[2]];
            values[relu.tops[0]] = made(input, { layer.name, weight, shifted, inputs, outputs, 1, relu.number(0, 0), true });
            return;
        }
        values[layer.tops[0]] = made(input, { layer.name, weight, bias, inputs, outputs, stride, slope, activation == 2 });
    }

    int used_channels(int blob, int channels) const
    {
        if (blob == plan.output || blob == plan.cached[0] || blob == plan.cached[1])
            return channels;
        int end = 0;
        for (int reader : model.readers[blob]) {
            const Layer& layer = model.layers[reader];
            if (layer.is("Split") || layer.is("Interp")) {
                for (int top : layer.tops)
                    end = std::max(end, used_channels(top, channels));
            } else if (layer.is("Crop") && layer.array(9)[0] >= 0 && layer.array(10)[0] >= 0) {
                end = std::max(end, cropped(layer, channels).second);
            } else {
                return channels;
            }
        }
        return end ? end : channels;
    }

    void deconvolve(int index)
    {
        const Layer& layer = model.layers[index];
        if (!unfoldable(layer))
            throw std::runtime_error("the model has a deconvolution that is not supported");
        int outputs = layer.integer(0, 0);
        const Leaf input = leaf_of(value_of(layer.bottoms[0]));
        const int inputs = input.c;
        if ((int)layer.weight.size() != outputs * inputs * 16)
            throw std::runtime_error("the model has a deconvolution that is not supported");
        const int top = layer.tops[0];
        const int reader = model.readers[top].size() == 1 ? model.readers[top][0] : -1;
        const bool joined = reader >= 0 && model.layers[reader].is("PixelShuffle") && model.layers[reader].integer(0, 0) == 2
            && model.layers[reader].integer(1, 0) == 0 && outputs % 4 == 0;
        if (joined)
            outputs = 4 * used_channels(model.layers[reader].tops[0], outputs / 4);
        const int shift = joined ? 2 : 1;
        const auto spot = [&](int p, int py, int px) {
            if (!joined)
                return p * 4 + py * 2 + px;
            const int c = p / 4, dy = p % 4 / 2, dx = p % 2;
            return c * 16 + (py * 2 + dy) * 4 + px * 2 + dx;
        };
        const int side = backend.unfolded_side, turn = side == 3 ? 1 : -1;
        std::vector<float> weight((size_t)outputs * 4 * inputs * side * side, 0.f), bias(outputs * 4, 0.f);
        for (int p = 0; p < outputs; p++) {
            for (int py = 0; py < 2; py++) {
                for (int px = 0; px < 2; px++) {
                    const int o = spot(p, py, px);
                    bias[o] = layer.bias.empty() ? 0.f : layer.bias[p];
                    for (int q = 0; q < inputs; q++) {
                        for (int ty = 0; ty < side; ty++) {
                            for (int tx = 0; tx < side; tx++) {
                                const int ky = 3 + turn * py - 2 * ty, kx = 3 + turn * px - 2 * tx;
                                if (ky >= 0 && ky < 4 && kx >= 0 && kx < 4)
                                    weight[(((size_t)o * inputs + q) * side + ty) * side + tx]
                                        = layer.weight[((size_t)p * inputs + q) * 16 + ky * 4 + kx];
                            }
                        }
                    }
                }
            }
        }
        const int channels = outputs * 4 >> (2 * shift);
        const Leaf unfolded = backend.unfold(input, { layer.name, weight, bias, inputs, outputs * 4, 1, 0, false }, shift);
        Leaf spread = { unfolded.id, channels, input.h << shift, input.w << shift };
        if (!joined || backend.spreads_last || spread.w != full.w || spread.h != full.h)
            spread = backend.spread(spread, shift);
        if (joined) {
            folded[reader] = 1;
            blocks.push_back(spread);
        }
        values[joined ? model.layers[reader].tops[0] : top] = whole(spread);
    }

    void walk(bool pair)
    {
        for (size_t index = 0; index < model.layers.size(); index++) {
            const Layer& layer = model.layers[index];
            if (folded[index] || layer.is("Input") || layer.is("MemoryData") || (pair && plan.frame[index]))
                continue;
            // the frame pass has only the values of the first picture
            if (!pair && std::any_of(layer.bottoms.begin(), layer.bottoms.end(), [&](int bottom) { return !values[bottom].n(); }))
                continue;
            layer_of((int)index);
        }
    }

    void layer_of(int index)
    {
        const Layer& layer = model.layers[index];
        const auto input = [&](int at) -> const Value& { return value_of(layer.bottoms.at(at)); };
        const int top = layer.tops[0];
        if (layer.is("Split")) {
            const Value value = input(0);
            for (int copy : layer.tops)
                values[copy] = value;
        } else if (layer.is("Crop")) {
            const auto [from, to] = cropped(layer, input(0).n());
            values[top] = crop(input(0), from, to);
        } else if (layer.is("Slice")) {
            const std::vector<int> ends = sliced(layer, input(0).n());
            for (size_t part = 0; part < layer.tops.size(); part++)
                values[layer.tops[part]] = crop(input(0), ends[part], ends[part + 1]);
        } else if (layer.is("Concat") && layer.integer(0, 0) == 0) {
            std::vector<Value> parts;
            for (int bottom : layer.bottoms)
                parts.push_back(value_of(bottom));
            values[top] = concat(parts);
        } else if (layer.is("Interp") && layer.integer(0, 0) == 2 && !layer.integer(6, 0) && !layer.integer(5, 0)) {
            const Value& value = input(0);
            const int w = layer.integer(4, 0) ? layer.integer(4, 0) : (int)((float)value.size.w * layer.number(2, 1.f));
            const int h = layer.integer(3, 0) ? layer.integer(3, 0) : (int)((float)value.size.h * layer.number(1, 1.f));
            values[top] = resize(value, { w, h });
        } else if (layer.is("BinaryOp")) {
            values[top] = layer.integer(1, 0) ? shifted(input(0), layer.integer(0, 0), layer.number(2, 0)) : combined(input(0), layer.integer(0, 0), input(1));
        } else if (layer.is("Eltwise") && layer.integer(0, 0) == 1) {
            const std::vector<float> factors = layer.array(1);
            values[top] = sum(scaled(input(0), factors.empty() ? 1.f : factors[0]), scaled(input(1), factors.empty() ? 1.f : factors[1]));
        } else if (layer.is("Sigmoid") && input(0).n() == 1 && !input(0).channels[0].sigmoid) {
            Value value = input(0);
            value.channels[0].sigmoid = 1;
            values[top] = value;
        } else if (layer.is("rife.Warp")) {
            values[top] = warp(input(0), input(1));
        } else if (layer.is("Convolution")) {
            convolve(index);
        } else if (layer.is("Deconvolution")) {
            deconvolve(index);
        } else {
            throw std::runtime_error("the model has a layer that is not supported: " + layer.type);
        }
    }

    static Value shifted(const Value& a, int op, float b)
    {
        switch (op) {
        case ADD:
            return scaled(a, 1, b);
        case SUB:
            return scaled(a, 1, -b);
        case MUL:
            return scaled(a, b);
        case DIV:
            return scaled(a, 1 / b);
        case RSUB:
            return scaled(a, -1, b);
        }
        throw std::runtime_error("the model has an operation that is not supported");
    }

    static Value combined(const Value& a, int op, const Value& b)
    {
        switch (op) {
        case ADD:
            return sum(a, b);
        case SUB:
            return sum(a, scaled(b, -1));
        case MUL:
            return product(a, b);
        }
        throw std::runtime_error("the model has an operation that is not supported");
    }

    Leaf frame(const Leaf& picture)
    {
        pictures = { picture };
        full = { picture.w, picture.h };
        values[plan.inputs[0]] = whole(picture);
        walk(false);
        return leaf_of(value_of(plan.cached[0]));
    }

    void pair(const std::vector<Leaf>& frames, const std::vector<Leaf>& cached)
    {
        pictures = frames;
        features = cached;
        full = { frames[0].w, frames[0].h };
        for (int role = 0; role < 2; role++) {
            values[plan.inputs[role]] = whole(frames[role]);
            if (!cached.empty())
                values[plan.cached[role]] = whole(cached[role]);
        }
        values[plan.inputs[2]] = timestep();
        walk(true);
        if (blocks.empty() || blocks.back().w != full.w || blocks.back().h != full.h)
            throw std::runtime_error("the model has no output at the size of the picture");
        const Glue glue = matching({ pictures, { }, blocks }, value_of(plan.output), [&](const Glue& glue) { return output_of(glue); });
        backend.finish(glue);
    }
};

}
