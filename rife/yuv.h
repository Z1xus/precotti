#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "color.h"

struct Picture {
    uint8_t* data[3];
    ptrdiff_t stride[3];
    int id;
};

// a picture in one block of memory
// a new one has a plane of luma and a plane of chroma pairs, a finished one has three planes
struct YuvLayout {
    int width = 0, height = 0, half = 1, depth = 8;
    // the pixels of a side of the picture in a pixel of the net
    int shrink = 1;
    // the size of the luma plane, with room after the picture
    int pitch = 0, rows = 0;
    size_t packed_size = 0;
    // what a sample of a texture is worth, the brightest one is 1
    float unit = 0;
    Color color = {};

    static bool valid(int w, int h, bool yuv444, int bits)
    {
        return w > 0 && h > 0 && (yuv444 || (w % 2 == 0 && h % 2 == 0)) && (bits == 8 || bits == 10 || bits == 12 || bits == 16);
    }

    void layout(int w, int h, int matrix, bool full, bool yuv444, int bits, int ratio)
    {
        width = w;
        height = h;
        half = !yuv444;
        depth = bits;
        shrink = ratio;
        const int size = bits > 8 ? 2 : 1;
        // cuda reads textures from rows of 32 bytes
        pitch = ((w * size + 63) & ~63) / size;
        // 8 invocations of a shader write up to 16 rows at once
        rows = (h + 15) & ~15;
        packed_size = (size_t)size * (chroma_start() + 2 * chroma_size());

        const float kr = matrix == 2 ? 0.2627f : matrix == 1 ? 0.299f : 0.2126f;
        const float kb = matrix == 2 ? 0.0593f : matrix == 1 ? 0.114f : 0.0722f;
        const float kg = 1 - kr - kb, rv = 2 * (1 - kr), bu = 2 * (1 - kb);
        const float scale = float(1 << (bits - 8)), peak = float((1 << bits) - 1);
        const float luma = full ? peak : 219 * scale, chroma = full ? peak : 224 * scale;
        unit = bits > 8 ? 65535.f / float(1 << (16 - bits)) : 255.f;
        color = { unit / luma, full ? 0.f : -16 * scale / luma, unit / chroma, -float(1 << (bits - 1)) / chroma, rv, -bu * kb / kg, -rv * kr / kg, bu,
            half ? .5f : 1.f };
    }

    size_t chroma_start() const
    {
        return (size_t)pitch * rows;
    }

    size_t chroma_size() const
    {
        return chroma_start() >> (2 * half);
    }

    void write(const Picture& picture, uint8_t* block) const
    {
        if (depth > 8)
            write(picture, (uint16_t*)block, 16 - depth);
        else
            write(picture, block, 0);
    }

    void read(const uint8_t* block, const Picture& picture) const
    {
        const int size = depth > 8 ? 2 : 1;
        for (int plane = 0; plane < 3; plane++) {
            const int shift = plane > 0 ? half : 0;
            const uint8_t* from = block + (plane ? chroma_start() + (plane - 1) * chroma_size() : 0) * size;
            for (int y = 0; y < height >> shift; y++)
                std::memcpy(picture.data[plane] + y * picture.stride[plane], from + (size_t)y * (pitch >> shift) * size, (size_t)(width >> shift) * size);
        }
    }

private:
    // a sample fills all bits of its type, as the textures read it
    template <class Sample> void write(const Picture& picture, Sample* block, int shift) const
    {
        const auto row = [&](int plane, int y) { return (const Sample*)(picture.data[plane] + y * picture.stride[plane]); };
        for (int y = 0; y < height; y++) {
            const Sample* from = row(0, y);
            std::transform(from, from + width, block + (size_t)y * pitch, [shift](Sample luma) { return Sample(luma << shift); });
        }
        for (int y = 0; y < height >> half; y++) {
            const Sample *u = row(1, y), *v = row(2, y);
            Sample* to = block + chroma_start() + (size_t)y * (pitch >> half) * 2;
            for (int x = 0; x < width >> half; x++) {
                to[2 * x] = Sample(u[x] << shift);
                to[2 * x + 1] = Sample(v[x] << shift);
            }
        }
    }
};
