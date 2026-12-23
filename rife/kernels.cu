#include "kernels.h"

#define __global__ __attribute__((global))
#define __device__ __attribute__((device, always_inline))
#define __shared__ __attribute__((shared))

typedef unsigned short half;
typedef unsigned char byte;
typedef unsigned int v2 __attribute__((ext_vector_type(2)));
typedef unsigned int v4 __attribute__((ext_vector_type(4)));
typedef float f2 __attribute__((ext_vector_type(2)));
typedef float f4 __attribute__((ext_vector_type(4)));

namespace {

// clang 14 has no half type for nvptx
__device__ float to_float(half value)
{
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(value));
    return result;
}

__device__ half to_half(float value)
{
    half result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
}

__device__ unsigned bits(float a, float b)
{
    return to_half(a) | (unsigned)to_half(b) << 16;
}

__device__ f4 unpack(v2 packed)
{
    return { to_float((half)packed.x), to_float((half)(packed.x >> 16)), to_float((half)packed.y), to_float((half)(packed.y >> 16)) };
}

__device__ f4 sample(unsigned long long texture, f2 at)
{
    float x, y, z, w;
    asm("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}];" : "=f"(x), "=f"(y), "=f"(z), "=f"(w) : "l"(texture), "f"(at.x), "f"(at.y));
    return { x, y, z, w };
}

__device__ void store(unsigned long long surface, int x, int y, v2 value)
{
    asm volatile("sust.b.2d.v2.b32.zero [%0, {%1, %2}], {%3, %4};" : : "l"(surface), "r"(x * 8), "r"(y), "r"(value.x), "r"(value.y));
}

__device__ void store(unsigned long long surface, int x, int y, half value)
{
    asm volatile("sust.b.2d.b16.zero [%0, {%1, %2}], %3;" : : "l"(surface), "r"(x * 2), "r"(y), "h"(value));
}

__device__ int thread_x()
{
    return __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x();
}

__device__ int thread_y()
{
    return __nvvm_read_ptx_sreg_ctaid_y() * __nvvm_read_ptx_sreg_ntid_y() + __nvvm_read_ptx_sreg_tid_y();
}

__device__ float unit(float v)
{
    return v < 0 ? 0 : v > 1 ? 1 : v;
}

__device__ float sigmoid(float v)
{
    return 1 / (1 + __nvvm_ex2_approx_f(-v * 1.4426950408889634f));
}

// in pixels of the picture
template <int MOVED> __device__ f4 flow_at(const Scene& scene, const Motion& motion, f2 at)
{
    f4 flow = 0;
#pragma unroll
    for (int i = 0; i < MOVED; i++)
        flow += motion.scales[i] * sample(scene.read[i][FLOW], at * motion.shrinks[i]);
    return flow;
}

template <int MOVED, bool SUMS> __device__ float mask_at(const Scene& scene, const Motion& motion, f2 at)
{
    float mask = 0;
#pragma unroll
    for (int i = SUMS ? 0 : MOVED - 1; i < MOVED; i++)
        mask += sample(scene.read[i][MASK], at * motion.shrinks[i]).x;
    return mask;
}

__device__ f4 rgb_at(const Scene& scene, int side, f2 at)
{
    const Color& c = scene.color;
    at *= scene.shrink;
    const float y = sample(scene.luma[side], at).x * c.luma_scale + c.luma_bias;
    const f2 uv = sample(scene.chroma[side], at * c.chroma_step).xy * c.chroma_scale + c.chroma_bias;
    return { unit(y + c.r_v * uv.y), unit(y + c.g_u * uv.x + c.g_v * uv.y), unit(y + c.b_u * uv.x), 0 };
}

constexpr int LINE = 33, PATCH = LINE * 9, ROWS = 4;

// the input of a block for a pixel, 4 channels in a pack
template <int PACKS, int MOVED, int SAMPLES> __device__ void glue(const Join& p, int x, int y, f4* packs)
{
    const Scene& scene = p.scene;
    const f2 center = { (x + .5f) * p.scale, (y + .5f) * p.scale };
    if (PACKS == 1) {
        packs[0] = rgb_at(scene, 0, center);
        return;
    }
    constexpr bool features = PACKS > 3;
    f4 color[2] = { }, feature[2] = { }, flow = 0;
#pragma unroll
    for (int i = 0; i < SAMPLES; i++) {
        const f2 at = SAMPLES == 1 ? center : center + (f2) { (i & 1) - .5f, (i >> 1) - .5f };
        flow = flow_at<MOVED>(scene, p.motion, at);
#pragma unroll
        for (int side = 0; side < 2; side++) {
            const f2 from = at + (side ? flow.zw : flow.xy);
            color[side] += rgb_at(scene, side, from);
            if (features)
                feature[side] += sample(scene.features[side], from);
        }
    }
#pragma unroll
    for (int side = 0; side < 2; side++) {
        color[side] /= SAMPLES;
        feature[side] /= SAMPLES;
    }
    const float mask = MOVED ? mask_at<MOVED, !features>(scene, p.motion, center) : 0;
    packs[0] = { color[0].x, color[0].y, color[0].z, color[1].x };
    if (features) {
        packs[1] = { color[1].y, color[1].z, feature[0].x, feature[0].y };
        packs[2] = { feature[0].z, feature[0].w, feature[1].x, feature[1].y };
        packs[3] = { feature[1].z, feature[1].w, scene.time, mask };
    } else
        packs[1] = { color[1].y, color[1].z, scene.time, mask };
    if (PACKS == 7) {
        const f2 at = center * p.motion.shrinks[MOVED - 1];
        packs[4] = sample(scene.read[MOVED - 1][EXTRA0], at);
        packs[5] = sample(scene.read[MOVED - 1][EXTRA1], at);
    }
    if (MOVED)
        packs[PACKS - 1] = (SAMPLES == 1 ? flow : flow_at<MOVED>(scene, p.motion, center)) * p.shrink;
}

// 8x4 pixels of a warp lie in squares of 2x2, which the texture units read at once, the last row and column come after them
__device__ int place(int i, int& x, int& y)
{
    if (i < 256) {
        x = (i >> 5 & 3) * 8 + (i & 1 | i >> 1 & 6);
        y = (i >> 7) * 4 + (i >> 1 & 1 | i >> 3 & 2);
    } else {
        x = i < 288 ? i - 256 : 32;
        y = i < 288 ? 8 : i - 288;
    }
    return y * LINE + x;
}

// a warp makes 16 pixels of a row
template <int PACKS, int BLOCKS, int MOVED, int SAMPLES> __device__ void join(const Join& p, v2* pixels)
{
    constexpr int GROUPS = (PACKS + 1) / 2;
    const int lane = __nvvm_read_ptx_sreg_tid_x(), warp = __nvvm_read_ptx_sreg_tid_y();
    const int left = __nvvm_read_ptx_sreg_ctaid_x() * 16, top = __nvvm_read_ptx_sreg_ctaid_y() * ROWS;

    for (int i = lane + warp * 32; i < PATCH; i += 32 * ROWS) {
        int x, y;
        const int j = place(i, x, y);
        x += left * 2 - 1;
        y += top * 2 - 1;
        f4 packs[PACKS] = { };
        if ((unsigned)x < (unsigned)p.w * 2 && (unsigned)y < (unsigned)p.h * 2)
            glue<PACKS, MOVED, SAMPLES>(p, x, y, packs);
#pragma unroll
        for (int k = 0; k < PACKS; k++)
            pixels[k * PATCH + j] = { bits(packs[k].x, packs[k].y), bits(packs[k].z, packs[k].w) };
    }
    asm volatile("bar.sync 0;" ::: "memory");

    float sum[BLOCKS][4] = { };
    const int row = lane / 4, column = lane % 4;
    // clang 16 takes the index of a vector for a global address
    const unsigned* words = (const unsigned*)pixels;
    const unsigned* weights = (const unsigned*)p.weights;
#pragma unroll
    for (int tap = 0; tap < 9; tap++) {
        const int first = (2 * warp + tap / 3) * LINE + 2 * row + tap % 3;
#pragma unroll
        for (int g = 0; g < GROUPS; g++) {
            unsigned a = 0, b = 0;
            if (g * 2 + 1 < PACKS || column < 2) {
                const int word = ((g * 2 + column / 2) * PATCH + first) * 2 + column % 2;
                a = words[word];
                b = words[word + 32];
            }
#pragma unroll
            for (int o = 0; o < BLOCKS; o++) {
                const unsigned weight = weights[(((tap * GROUPS + g) * BLOCKS + o) * 8 + row) * 4 + column];
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                    : "+f"(sum[o][0]), "+f"(sum[o][1]), "+f"(sum[o][2]), "+f"(sum[o][3])
                    : "r"(a), "r"(b), "r"(weight));
            }
        }
    }
    const half* bias = (const half*)(weights + 9 * GROUPS * BLOCKS * 32);
    unsigned* out = (unsigned*)p.out;
    const int y = top + warp;
    if (y >= p.h)
        return;
#pragma unroll
    for (int o = 0; o < BLOCKS; o++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int x = left + row + i * 8, c = o * 8 + column * 2;
            const float a = sum[o][2 * i] + to_float(bias[c]), b = sum[o][2 * i + 1] + to_float(bias[c + 1]);
            if (x < p.w)
                out[(y * p.w + x) * BLOCKS * 4 + c / 2] = bits(a < 0 ? a * p.slope : a, b < 0 ? b * p.slope : b);
        }
    }
}

__device__ const half* tile_at(const Tiles& p, int x, int y)
{
    return (const half*)p.data + ((y >> p.shift) * p.w + (x >> p.shift)) * ((p.channels + 7) / 8 * 8);
}

template <class Sample, int COUNT> __device__ void write(Sample* row, const float* values)
{
    constexpr int SPAN = 4 / sizeof(Sample);
#pragma unroll
    for (int i = 0; i < COUNT; i += SPAN) {
        unsigned word = 0;
#pragma unroll
        for (int j = 0; j < SPAN; j++)
            word |= (unsigned)(values[i + j] + .5f) << (j * 8 * sizeof(Sample));
        *(unsigned*)(row + i) = word;
    }
}

// at a sample of the finished picture
template <int COUNT> __device__ void write(const Scene& scene, int at, const float* values)
{
    if (scene.depth > 8)
        write<half, COUNT>((half*)scene.yuv + at, values);
    else
        write<byte, COUNT>((byte*)scene.yuv + at, values);
}

// a thread makes 8x2 pixels, the last block is still in tiles when the picture has the size of the net
template <int MOVED, bool SUMS, int HALF, bool TILED> __device__ void finished(const Finish& p, int left, int top)
{
    const Scene& scene = p.scene;
    constexpr int STEP = 1 << HALF, WIDE = 8 / STEP, HIGH = 2 / STEP;
    f4 flow[HIGH][WIDE] = { };
    float share[HIGH][WIDE] = { };
#pragma unroll
    for (int y = 0; y < 2; y++) {
        float luma[8];
#pragma unroll
        for (int x = 0; x < 8; x++) {
            const f2 at = { left + x + .5f, top + y + .5f };
            const f2 from = TILED ? at : at / scene.shrink;
            f4 moved = flow_at<MOVED>(scene, p.motion, from);
            float mask = SUMS ? mask_at<MOVED, true>(scene, p.motion, from) : 0;
            if (TILED) {
                const half* tile = tile_at(p.tiles, left + x, top + y);
                const int pixel = (top + y & 3) * 4 + (x & 3);
                moved += unpack(*(const v2*)(tile + tile_place(0, pixel, 16)));
                mask += to_float(tile[tile_place(4, pixel, 16)]);
            } else {
                moved = (moved + sample(scene.read[MOVED][FLOW], from)) * scene.shrink;
                mask += sample(scene.read[MOVED][MASK], from).x;
            }
            const float first = sigmoid(mask);
            const float a = sample(scene.luma[0], at + moved.xy).x, b = sample(scene.luma[1], at + moved.zw).x;
            luma[x] = (b + (a - b) * first) * scene.unit;
            flow[y / STEP][x / STEP] += moved;
            share[y / STEP][x / STEP] += first;
        }
        write<8>(scene, (top + y) * scene.pitch + left, luma);
    }
    const int start = scene.pitch * scene.rows, size = start >> (2 * HALF);
#pragma unroll
    for (int y = 0; y < HIGH; y++) {
        float u[WIDE], v[WIDE];
#pragma unroll
        for (int x = 0; x < WIDE; x++) {
            const f2 at = { left / STEP + x + .5f, top / STEP + y + .5f };
            const f4 moved = flow[y][x] / (STEP * STEP * STEP);
            const f2 a = sample(scene.chroma[0], at + moved.xy).xy, b = sample(scene.chroma[1], at + moved.zw).xy;
            const f2 mixed = (b + (a - b) * (share[y][x] / (STEP * STEP))) * scene.unit;
            u[x] = mixed.x;
            v[x] = mixed.y;
        }
        const int place = start + (top / STEP + y) * (scene.pitch >> HALF) + left / STEP;
        write<WIDE>(scene, place, u);
        write<WIDE>(scene, place + size, v);
    }
}

}

#define JOIN(PACKS, BLOCKS, MOVED, SAMPLES)                                          \
    extern "C" __global__ void join_##PACKS##_##BLOCKS##_##MOVED##_##SAMPLES(Join p) \
    {                                                                                \
        __shared__ v2 pixels[PACKS * PATCH];                                         \
        join<PACKS, BLOCKS, MOVED, SAMPLES>(p, pixels);                              \
    }
JOINS(JOIN)

extern "C" __global__ void spread(Spread p)
{
    const Tiles& tiles = p.tiles;
    const int x = thread_x(), y = thread_y(), side = 1 << tiles.shift, pixels = side * side;
    if (x >= tiles.w << tiles.shift || y >= tiles.h << tiles.shift)
        return;
    const half* tile = tile_at(tiles, x, y);
    const int pixel = (y & (side - 1)) * side + (x & (side - 1));
    store(p.surfaces[FLOW], x, y, *(const v2*)(tile + tile_place(0, pixel, pixels)));
    if (tiles.channels > 4 * pixels)
        store(p.surfaces[MASK], x, y, tile[tile_place(4, pixel, pixels)]);
    if (tiles.channels > 5 * pixels) {
        const v4 extra = *(const v4*)(tile + tile_place(5, pixel, pixels));
        store(p.surfaces[EXTRA0], x, y, extra.xy);
        store(p.surfaces[EXTRA1], x, y, extra.zw);
    }
}

#define FINISH(MOVED, SUMS)                                             \
    extern "C" __global__ void finish_##MOVED##_##SUMS(Finish p)        \
    {                                                                   \
        const int x = thread_x() * 8, y = thread_y() * 2;               \
        if (x >= p.scene.width || y >= p.scene.height)                  \
            return;                                                     \
        if (p.scene.shrink > 1 && p.scene.half)                         \
            finished<MOVED, SUMS, 1, false>(p, x, y);                   \
        else if (p.scene.shrink > 1)                                    \
            finished<MOVED, SUMS, 0, false>(p, x, y);                   \
        else if (p.scene.half)                                          \
            finished<MOVED, SUMS, 1, true>(p, x, y);                    \
        else                                                            \
            finished<MOVED, SUMS, 0, true>(p, x, y);                    \
    }
FINISHES(FINISH)
