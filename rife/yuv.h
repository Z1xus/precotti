#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

struct Picture {
    uint8_t* data[3];
    ptrdiff_t stride[3];
    int id;
};

struct YuvLayout {
    int width = 0, height = 0, half = 1, depth = 8;
    int planes[3] = { }, packed_size = 0;
    float color[14] = { };

    void layout(int w, int h, int matrix, bool full, bool yuv444, int bits)
    {
        width = w;
        height = h;
        half = !yuv444;
        depth = bits;
        const int size = bits > 8 ? 2 : 1;
        const auto align = [size](int samples) { return ((samples * size + 15) & ~15) / size; };
        const int area = align((w >> half) * (h >> half));
        planes[1] = align(w * h);
        planes[2] = planes[1] + area;
        packed_size = (planes[2] + area) * size;

        const float kr = matrix == 2 ? 0.2627f : matrix == 1 ? 0.299f : 0.2126f;
        const float kb = matrix == 2 ? 0.0593f : matrix == 1 ? 0.114f : 0.0722f;
        const float kg = 1 - kr - kb, rv = 2 * (1 - kr), bu = 2 * (1 - kb);
        const float scale = float(1 << (bits - 8)), peak = float((1 << bits) - 1);
        const float luma = full ? peak : 219 * scale, chroma = full ? peak : 224 * scale;
        const float values[] = { full ? 0.f : 16 * scale, 1 / luma, 1 / chroma, rv, bu * kb / kg, rv * kr / kg, bu, luma, chroma, kr, kg, kb, 1 / bu, 1 / rv };
        std::memcpy(color, values, sizeof(color));
    }

    void pack(const Picture& picture, uint8_t* block, bool into) const
    {
        const int size = depth > 8 ? 2 : 1;
        for (int plane = 0; plane < 3; plane++) {
            const int shift = plane > 0 ? half : 0;
            const size_t line = (width >> shift) * size;
            const int rows = height >> shift;
            uint8_t* inside = block + planes[plane] * size;
            uint8_t* outside = picture.data[plane];
            const ptrdiff_t pitch = picture.stride[plane];
            if (pitch == ptrdiff_t(line)) {
                std::memcpy(into ? inside : outside, into ? outside : inside, line * rows);
                continue;
            }
            for (int y = 0; y < rows; y++) {
                auto* a = inside + y * line;
                auto* b = outside + y * pitch;
                std::memcpy(into ? a : b, into ? b : a, line);
            }
        }
    }
};
