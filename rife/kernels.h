#pragma once

#include "color.h"

constexpr int max_blocks = 4;

// the numbers of a pixel of a block: 4 for the flow, the mask and 8 more, each with its own size
enum { FLOW, MASK, EXTRA0, EXTRA1, PLANE_COUNT };

// what the kernels read of a frame and write for it
struct Scene {
    unsigned long long luma[2], chroma[2], features[2];
    // the last block comes after those that moved the pictures, when the picture is larger than the net
    unsigned long long read[max_blocks + 1][PLANE_COUNT], write[max_blocks + 1][PLANE_COUNT];
    Color color;
    float time;
    void* yuv;
    // like a YuvLayout
    int width, height, half, depth, pitch, rows;
    float shrink, unit;
};

// the blocks that moved the pictures before, with the pixels of the picture in a pixel of each
struct Motion {
    float scales[max_blocks], shrinks[max_blocks];
};

struct Join {
    Scene scene;
    const void* weights;
    void* out;
    int w, h;
    Motion motion;
    float scale, shrink;
    float slope;
};

struct Tiles {
    const void* data;
    int w, h, channels, shift;
};

struct Spread {
    unsigned long long surfaces[PLANE_COUNT];
    Tiles tiles;
};

struct Finish {
    Scene scene;
    Tiles tiles;
    Motion motion;
};

// the numbers of a pixel lie side by side
constexpr int tile_place(int c, int pixel, int pixels)
{
    return c < 4 ? pixel * 4 + c : c == 4 ? pixels * 4 + pixel : pixels * 5 + pixel * 8 + c - 5;
}

// the joins of all models: the inputs in 4 channels, the outputs in 8, the blocks before and the samples of a pixel
#define JOINS(JOIN) \
    JOIN(2, 12, 0, 1) JOIN(3, 8, 1, 4) JOIN(3, 6, 2, 4) JOIN(3, 4, 3, 1) \
    JOIN(1, 2, 0, 1) JOIN(4, 8, 0, 1) JOIN(5, 6, 1, 4) JOIN(5, 4, 2, 4) JOIN(5, 3, 3, 1) \
    JOIN(4, 12, 0, 1) JOIN(7, 8, 1, 4) JOIN(7, 6, 2, 4) JOIN(7, 4, 2, 4) JOIN(7, 4, 3, 4) JOIN(7, 2, 3, 1) JOIN(7, 2, 4, 1)

// the blocks before the last one, and if the picture takes the masks of all or that of the last
#define FINISHES(FINISH) FINISH(3, 1) FINISH(3, 0) FINISH(4, 0)
