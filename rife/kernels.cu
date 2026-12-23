#include "kernels.h"

#define __global__ __attribute__((global))
#define __device__ __attribute__((device, always_inline))
#define __shared__ __attribute__((shared))

typedef unsigned short half;
typedef unsigned char byte;
typedef unsigned int v4 __attribute__((ext_vector_type(4)));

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

namespace {

__device__ int thread_x()
{
    return __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x();
}
__device__ int thread_y()
{
    return __nvvm_read_ptx_sreg_ctaid_y() * __nvvm_read_ptx_sreg_ntid_y() + __nvvm_read_ptx_sreg_tid_y();
}

__device__ float floor(float v)
{
    return __builtin_floorf(v);
}
__device__ float mix(float a, float b, float t)
{
    return a * (1.f - t) + b * t;
}
__device__ float clamp(float v, float low, float high)
{
    return v < low ? low : v > high ? high : v;
}
__device__ int clamp(int v, int low, int high)
{
    return v < low ? low : v > high ? high : v;
}
__device__ int min(int a, int b)
{
    return a < b ? a : b;
}
__device__ int max(int a, int b)
{
    return a > b ? a : b;
}

struct Tap {
    int a, b;
    float f;
};

__device__ Tap pick(int x, float scale, int size)
{
    const float s = ((float)x + 0.5f) * scale - 0.5f;
    int i = (int)floor(s);
    float f = s - (float)i;
    if (i < 0) {
        i = 0;
        f = 0.f;
    } else if (i > size - 2) {
        i = max(size - 2, 0);
        f = size > 1 ? 1.f : 0.f;
    }
    return { i, min(i + 1, size - 1), f };
}

struct At {
    int pixel, first, step, cs;
    bool packed;

    __device__ int channel(int i) const
    {
        int q = first + i * step;
        if (packed && q >= feature_start)
            q = feature_start + (q % phase_count) * 8 + (q - feature_start) / phase_count;
        return pixel + q * cs;
    }
};

__device__ At locate(const Bind& t, const Src& s, int x, int y)
{
    const int mask = s.shuffle - 1;
    const int q = (s.c0 * s.shuffle + (y & mask)) * s.shuffle + (x & mask);
    const int offset = s.shuffle / 2;
    const int pixel = (((y + offset) >> s.shift) * t.w + ((x + offset) >> s.shift)) * t.ps;
    return { pixel, q, s.shuffle * s.shuffle, t.cs, s.shift != 0 && t.channels == feature_channels };
}

__device__ void gather(const Bind& t, const Src& s, int x, int y, float weight, int lo, int count, float* acc)
{
    const At at = locate(t, s, x, y);
    const half* data = (const half*)t.data;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        if (i < count)
            acc[i] += weight * to_float(data[at.channel(i + lo)]);
    }
}

__device__ void add(const Bind& t, const Src& s, float k, int x, int y, int lo, int count, float* acc)
{
    Tap ox = { }, oy = { };
    if (s.stages == 2) {
        ox = pick(x, s.sx[1], s.w[1]);
        oy = pick(y, s.sy[1], s.h[1]);
    }
#pragma unroll 1
    for (int o = 0; o < (s.stages == 2 ? 4 : 1); o++) {
        const int fx = s.stages == 2 ? ((o & 1) ? ox.b : ox.a) : x, fy = s.stages == 2 ? ((o & 2) ? oy.b : oy.a) : y;
        const float outer = s.stages == 2 ? ((o & 1) ? ox.f : 1.f - ox.f) * ((o & 2) ? oy.f : 1.f - oy.f) : 1.f;
        if (outer == 0.f)
            continue;
        Tap tx = { }, ty = { };
        if (s.stages > 0) {
            tx = pick(fx, s.sx[0], s.w[0]);
            ty = pick(fy, s.sy[0], s.h[0]);
        }
#pragma unroll 1
        for (int j = 0; j < (s.stages > 0 ? 4 : 1); j++) {
            const float weight = s.stages > 0 ? ((j & 1) ? tx.f : 1.f - tx.f) * ((j & 2) ? ty.f : 1.f - ty.f) : 1.f;
            if (weight != 0.f)
                gather(t, s, s.stages > 0 ? ((j & 1) ? tx.b : tx.a) : fx, s.stages > 0 ? ((j & 2) ? ty.b : ty.a) : fy, k * outer * weight, lo, count,
                    acc);
        }
    }
}

// a variable index into a parameter copies it to the stack
__device__ Bind bound(const Compose& p, int i)
{
    switch (i) {
    case 0:
        return p.in[0];
    case 1:
        return p.in[1];
    case 2:
        return p.in[2];
    case 3:
        return p.in[3];
    case 4:
        return p.in[4];
    case 5:
        return p.in[5];
    case 6:
        return p.in[6];
    case 7:
        return p.in[7];
    case 8:
        return p.in[8];
    case 9:
        return p.in[9];
    case 10:
        return p.in[10];
    default:
        return p.in[11];
    }
}

__device__ void warp(const Bind& source, const Src& image, const Bind& flowing, const Src& flow, int x, int y, int lo, int count, float* acc)
{
    const int w = image.w[0], h = image.h[0];
    const Tap tx = pick(x, image.sx[0], w), ty = pick(y, image.sy[0], h);
#pragma unroll 1
    for (int j = 0; j < 4; j++) {
        const float resize = ((j & 1) ? tx.f : 1.f - tx.f) * ((j & 2) ? ty.f : 1.f - ty.f);
        if (resize == 0.f)
            continue;
        const int px = (j & 1) ? tx.b : tx.a, py = (j & 2) ? ty.b : ty.a;
        const At at = locate(flowing, flow, px, py);
        const half* flows = (const half*)flowing.data;
        const float sx = (float)px + to_float(flows[at.channel(0)]), sy = (float)py + to_float(flows[at.channel(1)]);
        const int x0 = (int)floor(sx), y0 = (int)floor(sy);
        const int left = clamp(x0, 0, w - 1), right = clamp(x0 + 1, 0, w - 1);
        const int top = clamp(y0, 0, h - 1), bottom = clamp(y0 + 1, 0, h - 1);
        const float ax = sx - (float)left, ay = sy - (float)top;
        At off[4];
#pragma unroll
        for (int k = 0; k < 4; k++)
            off[k] = locate(source, image, (k & 1) ? right : left, (k & 2) ? bottom : top);
        const half* data = (const half*)source.data;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if (i < count) {
                // nested like vulkan: a flow far outside the image gives weights far outside 0 to 1
                const float sum
                    = (to_float(data[off[0].channel(lo + i)]) * (1.f - ax) + to_float(data[off[1].channel(lo + i)]) * ax) * (1.f - ay)
                    + (to_float(data[off[2].channel(lo + i)]) * (1.f - ax) + to_float(data[off[3].channel(lo + i)]) * ax) * ay;
                acc[i] += image.k * resize * to_float(to_half(sum));
            }
        }
    }
}

__device__ float sigmoid(float v)
{
    return 1.f / (1.f + __nvvm_ex2_approx_f(-v * 1.4426950408889634f));
}

__device__ float rounded(float v)
{
    return to_float(to_half(v));
}

__device__ unsigned bits(float a, float b)
{
    return (unsigned)to_half(a) | ((unsigned)to_half(b) << 16);
}

}

extern "C" __global__ __attribute__((launch_bounds(128, 8))) void compose(Compose p)
{
    __shared__ float tile[8][128];
    extern __shared__ unsigned list[];
    const int slot = __nvvm_read_ptx_sreg_tid_y() * 32 + __nvvm_read_ptx_sreg_tid_x();
    for (int i = slot; i < p.count * (int)(sizeof(Part) / 4); i += 128)
        list[i] = ((const unsigned*)p.parts)[i];
    __nvvm_bar_sync(0);
    const int x = thread_x(), y = thread_y();
    if (x >= p.out.w || y >= p.out.h)
        return;
    const Part* parts = (const Part*)list;
    const float time = p.time ? *p.time : 0.f;
    half* out = (half*)p.out.data;
    for (int base = 0; base < p.channels; base += 8) {
#pragma unroll
        for (int i = 0; i < 8; i++)
            tile[i][slot] = 0.f;
        for (int n = 0; n < p.count; n++) {
            const Part& part = parts[n];
            if (part.out_c >= base + 8 || part.out_c + part.n <= base)
                continue;
            const int lo = max(part.out_c, base) - part.out_c, hi = min(part.out_c + part.n, base + 8) - part.out_c;
            const int count = hi - lo, at = part.out_c + lo - base;
            float acc[8];
#pragma unroll
            for (int i = 0; i < 8; i++)
                acc[i] = 0.f;
            if (part.kind == LIN) {
#pragma unroll 1
                for (int t = 0; t < part.terms; t++)
                    add(bound(p, part.s[t].input), part.s[t], part.s[t].k, x, y, lo, count, acc);
                const float constant = part.bias + part.time * time;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (i < count)
                        tile[at + i][slot] = part.sigmoid ? sigmoid(acc[i] + constant) : acc[i] + constant;
                }
            } else if (part.kind == WARP) {
                warp(bound(p, part.s[0].input), part.s[0], bound(p, part.s[1].input), part.s[1], x, y, lo, count, acc);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (i < count)
                        tile[at + i][slot] = acc[i];
                }
            } else {
                float other[8];
#pragma unroll
                for (int i = 0; i < 8; i++)
                    other[i] = 0.f;
                warp(bound(p, part.s[0].input), part.s[0], bound(p, part.s[1].input), part.s[1], x, y, lo, count, acc);
                warp(bound(p, part.s[2].input), part.s[2], bound(p, part.s[3].input), part.s[3], x, y, lo, count, other);
                float mask[8];
#pragma unroll
                for (int i = 0; i < 8; i++)
                    mask[i] = 0.f;
                add(bound(p, part.s[4].input), part.s[4], 1.f, x, y, 0, 1, mask);
                // vulkan stores each step of the blend in fp16
                const float m = mask[0], rest = rounded(1.f - m);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (i < count)
                        tile[at + i][slot] = rounded(rounded(acc[i]) * m) + rounded(rounded(other[i]) * rest);
                }
            }
        }
        if (p.out.ps == 1) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                if (base + i < p.channels)
                    out[(base + i) * p.out.cs + y * p.out.w + x] = to_half(tile[i][slot]);
            }
        } else {
            v4 packed = { bits(tile[0][slot], tile[1][slot]), bits(tile[2][slot], tile[3][slot]), bits(tile[4][slot], tile[5][slot]),
                bits(tile[6][slot], tile[7][slot]) };
            *(v4*)(out + (y * p.out.w + x) * p.out.ps + base) = packed;
        }
    }
}

template <int C> constexpr int rows = C == 28 ? feature_rows : rgb_rows;
template <int C> constexpr int patch = 33 * (2 * rows<C> + 1);

template <int N> __device__ void sample_image(const Bind& image, float sx, float sy, float* value)
{
    const int x = (int)floor(sx), y = (int)floor(sy);
    const int l = clamp(x, 0, image.w - 1), r = clamp(x + 1, 0, image.w - 1);
    const int t = clamp(y, 0, image.h - 1), b = clamp(y + 1, 0, image.h - 1);
    const float ax = sx - l, ay = sy - t;
#pragma unroll
    for (int q = 0; q < N; q++) {
        const half* a = (const half*)image.data + q * image.cs;
        value[q] = mix(mix(to_float(a[t * image.w + l]), to_float(a[t * image.w + r]), ax),
            mix(to_float(a[b * image.w + l]), to_float(a[b * image.w + r]), ax), ay);
    }
}

__device__ void features(const Bind& b, int x, int y, float* values)
{
    const Tap tx = pick(x, 0.5f, (b.w - 1) * 4), ty = pick(y, 0.5f, (b.h - 1) * 4);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int px = j & 1 ? tx.b : tx.a, py = j & 2 ? ty.b : ty.a;
        const int pos = (py & 3) * 4 + (px & 3);
        const half* data = (const half*)b.data + (((py + 2) >> 2) * b.w + ((px + 2) >> 2)) * b.ps;
        const float k = (j & 1 ? tx.f : 1.f - tx.f) * (j & 2 ? ty.f : 1.f - ty.f);
        values[0] += k * to_float(data[(64 + pos) * b.cs]);
        const half* v = data + (feature_start + pos * 8) * b.cs;
        if (b.cs == 1) {
            v4 packed = *(const v4*)v;
#pragma unroll
            for (int i = 0; i < 8; i++)
                values[1 + i] += k * to_float((half)(packed[i / 2] >> ((i % 2) * 16)));
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++)
                values[1 + i] += k * to_float(v[i * b.cs]);
        }
    }
}

template <int C> __device__ void fetch(const Compose& p, v4* dest, int x, int y)
{
    const int pixel = y * p.in[0].w + x;
    const half* f = (const half*)p.in[1].data + pixel;
    float a[7] = { }, b[7] = { };
    const float u = to_float(f[0]), v = to_float(f[p.in[1].cs]), z = to_float(f[2 * p.in[1].cs]), w = to_float(f[3 * p.in[1].cs]);
    sample_image<C == 28 ? 7 : 3>(p.in[0], x + u, y + v, a);
    sample_image<C == 28 ? 7 : 3>(p.in[2], x + z, y + w, b);
    float mask;
    if (C == 28) {
        float values[9] = { };
        features(p.in[3], x, y, values);
        mask = values[0];
        dest[patch<C>] = { bits(a[5], a[6]), bits(b[3], b[4]), bits(b[5], b[6]), bits(*p.time, mask) };
        dest[2 * patch<C>]
            = { bits(values[1], values[2]), bits(values[3], values[4]), bits(values[5], values[6]), bits(values[7], values[8]) };
    } else
        mask = to_float(((const half*)p.in[3].data)[pixel]);
    dest[0] = { bits(a[0], a[1]), bits(a[2], b[0]), bits(b[1], b[2]), C == 28 ? bits(a[3], a[4]) : bits(*p.time, mask) };
    dest[(C == 28 ? 3 : 1) * patch<C>] = { bits(u, v), bits(z, w), 0, 0 };
}

template <int C> __device__ void joined(const Compose& p, const unsigned* weight, float slope, v4* tile)
{
    constexpr int M = C == 28 ? 16 : 32, groups = (C + 7) / 8;
    const int lane = __nvvm_read_ptx_sreg_tid_x(), warp = __nvvm_read_ptx_sreg_tid_y();
    const int ox = __nvvm_read_ptx_sreg_ctaid_x() * 16, oy = __nvvm_read_ptx_sreg_ctaid_y() * rows<C>;

    for (int j = lane + warp * 32; j < patch<C>; j += 32 * rows<C>) {
        const int x = ox * 2 - 1 + j % 33, y = oy * 2 - 1 + j / 33;
        if ((unsigned)x < (unsigned)p.in[0].w && (unsigned)y < (unsigned)p.in[0].h)
            fetch<C>(p, tile + j, x, y);
        else {
#pragma unroll
            for (int i = 0; i < groups; i++)
                tile[j + i * patch<C>] = v4 { };
        }
    }
    asm volatile("bar.sync 0;" ::: "memory");
    float sum[M / 8][4] = { };
    const int row = lane / 4, col = lane % 4;
    // clang 16 takes tile[i][col] for a global address
    const unsigned* words = (const unsigned*)tile;

#pragma unroll
    for (int t = 0; t < 9; t++) {
        const int base = (2 * warp + t / 3) * 33 + 2 * row + t % 3;
#pragma unroll
        for (int g = 0; g < groups; g++) {
            const unsigned a = words[(g * patch<C> + base) * 4 + col], b = words[(g * patch<C> + base + 16) * 4 + col];
#pragma unroll
            for (int o = 0; o < M / 8; o++) {
                const unsigned f = weight[((t * groups + g) * M + o * 8 + row) * 4 + col];
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                    : "+f"(sum[o][0]), "+f"(sum[o][1]), "+f"(sum[o][2]), "+f"(sum[o][3])
                    : "r"(a), "r"(b), "r"(f));
            }
        }
    }
    const half* bias = (const half*)(weight + 9 * groups * M * 4);
    unsigned* dest = (unsigned*)p.out.data;
#pragma unroll
    for (int o = 0; o < M / 8; o++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int y = oy + warp, x = ox + row + i * 8, c = o * 8 + col * 2;
            const float a = sum[o][2 * i] + to_float(bias[c]), b = sum[o][2 * i + 1] + to_float(bias[c + 1]);
            if (x < p.out.w && y < p.out.h)
                dest[(y * p.out.w + x) * (M / 2) + c / 2] = bits(a < 0 ? a * slope : a, b < 0 ? b * slope : b);
        }
    }
}

extern "C" __global__ void join_conv(Compose p, const unsigned* weights, float slope)
{
    __shared__ v4 tile[patch<12> * 2];
    joined<12>(p, weights, slope, tile);
}

extern "C" __global__ void join_features(Compose p, const unsigned* weights, float slope)
{
    __shared__ v4 tile[patch<28> * 4];
    joined<28>(p, weights, slope, tile);
}

__device__ void pyramid(const Bind& b, int scale, int x, int y, float* value)
{
    const Tap tx = pick(x, 0.5f, (b.w - 1) * 4), ty = pick(y, 0.5f, (b.h - 1) * 4);
    v4 taps[4];
    float mask[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int px = j & 1 ? tx.b : tx.a, py = j & 2 ? ty.b : ty.a;
        const int phase = (py & 3) * 4 + (px & 3);
        const half* data = (const half*)b.data + (((py + 2) >> 2) * b.w + ((px + 2) >> 2)) * b.ps;
        mask[j] = to_float(data[64 + phase]);
        taps[j] = *(const v4*)(data + feature_start + phase * 8);
    }
    const float d = 0.25f / scale;
#pragma unroll 1
    for (int t = 0; t < 4; t++) {
        const float ax = tx.f == 0.f || tx.f == 1.f ? tx.f : tx.f + (t & 1 ? d : -d);
        const float ay = ty.f == 0.f || ty.f == 1.f ? ty.f : ty.f + (t & 2 ? d : -d);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float k = 0.25f * (j & 1 ? ax : 1.f - ax) * (j & 2 ? ay : 1.f - ay);
            value[0] += k * mask[j];
#pragma unroll
            for (int i = 0; i < 8; i++)
                value[i + 1] += k * to_float((half)(taps[j][i / 2] >> ((i % 2) * 16)));
        }
    }
}

template <int C> __device__ void paired(const Compose& p, int x, int y)
{
    constexpr int n = C == 28 ? 7 : 3;
    constexpr int mask = C == 28 ? 5 : 3;
    const Part* parts = p.parts;
    const Src& image = parts[0].s[0];
    const int pixel = y * p.out.w + x;
    float a[8] = { }, b[8] = { }, m[8] = { };
    const Tap tx = pick(x, image.sx[0], image.w[0]), ty = pick(y, image.sy[0], image.h[0]);
#pragma unroll 1
    for (int j = 0; j < 4; j++) {
        const float k = (j & 1 ? tx.f : 1.f - tx.f) * (j & 2 ? ty.f : 1.f - ty.f);
        if (k == 0.f)
            continue;
        const int px = j & 1 ? tx.b : tx.a, py = j & 2 ? ty.b : ty.a;
        const int cs = p.in[1].cs;
        const half* f = (const half*)p.in[1].data + py * p.in[1].w + px;
        float first[n], second[n];
        sample_image<n>(p.in[0], px + to_float(f[0]), py + to_float(f[cs]), first);
        sample_image<n>(p.in[2], px + to_float(f[cs * 2]), py + to_float(f[cs * 3]), second);
#pragma unroll
        for (int i = 0; i < n; i++) {
            a[i] += k * rounded(first[i]);
            b[i] += k * rounded(second[i]);
        }
    }
    const Src& s = C == 3 ? parts[0].s[4] : parts[mask].s[0];
    float values[9] = { };
    const bool packed = C == 28 && p.in[3].ps == feature_channels && p.scale;
    if (packed) {
        pyramid(p.in[3], p.scale, x, y, values);
        m[0] = values[0];
    } else
        add(p.in[3], s, s.k, x, y, 0, 1, m);
    half* out = (half*)p.out.data;
    if (C == 3) {
        const float rest = rounded(1.f - m[0]);
#pragma unroll
        for (int i = 0; i < 3; i++)
            out[i * p.out.cs + pixel] = to_half(rounded(rounded(a[i]) * m[0]) + rounded(rounded(b[i]) * rest));
        return;
    }

    float flow[8] = { };
    const Src& f = parts[C == 28 ? 7 : 4].s[0];
    add(p.in[1], f, f.k, x, y, 0, 4, flow);
    v4* dest = (v4*)(out + pixel * p.out.ps);
    dest[0] = { bits(a[0], a[1]), bits(a[2], b[0]), bits(b[1], b[2]), C == 28 ? bits(a[3], a[4]) : bits(*p.time, m[0]) };
    if (C == 28) {
        float* features = values + 1;
        const Src& t = parts[6].s[0];
        if (!packed)
            add(p.in[3], t, t.k, x, y, 0, 8, features);
        dest[1] = { bits(a[5], a[6]), bits(b[3], b[4]), bits(b[5], b[6]), bits(*p.time, m[0]) };
        dest[2]
            = { bits(features[0], features[1]), bits(features[2], features[3]), bits(features[4], features[5]), bits(features[6], features[7]) };
    }
    dest[C == 28 ? 3 : 1] = { bits(flow[0], flow[1]), bits(flow[2], flow[3]), 0, 0 };
}

extern "C" __global__ void pair_warp(Compose p)
{
    const int x = thread_x(), y = thread_y();
    if (x >= p.out.w || y >= p.out.h)
        return;
    if (p.channels == 3)
        paired<3>(p, x, y);
    else if (p.channels == 12)
        paired<12>(p, x, y);
    else
        paired<28>(p, x, y);
}

template <int N>
__device__ void sum_of(const Bind& t, const Src& s, const int (&x)[4], const int (&y)[4], const float (&weight)[4], int count, float* acc)
{
    float v[4][N];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const At at = locate(t, s, x[j], y[j]);
        const half* data = (const half*)t.data;
#pragma unroll
        for (int i = 0; i < N; i++)
            v[j][i] = weight[j] != 0.f && i < count ? to_float(data[at.channel(i)]) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < N; i++)
        acc[i] += (v[0][i] * weight[0] + v[1][i] * weight[1]) + (v[2][i] * weight[2] + v[3][i] * weight[3]);
}

__device__ void samples(const Src& s, int stage, int x, int y, float k, int (&px)[4], int (&py)[4], float (&weight)[4])
{
    const Tap tx = pick(x, s.sx[stage], s.w[stage]), ty = pick(y, s.sy[stage], s.h[stage]);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        px[j] = (j & 1) ? tx.b : tx.a;
        py[j] = (j & 2) ? ty.b : ty.a;
        weight[j] = k * ((j & 1) ? tx.f : 1.f - tx.f) * ((j & 2) ? ty.f : 1.f - ty.f);
    }
}

template <int N>
__device__ void add_all(const Bind& t, const Src& s, float k, int x, int y, int count, float* acc)
{
    int px[4], py[4];
    float weight[4];
    if (s.stages == 0) {
        px[0] = x;
        py[0] = y;
        weight[0] = k;
        for (int j = 1; j < 4; j++) {
            px[j] = x;
            py[j] = y;
            weight[j] = 0.f;
        }
        sum_of<N>(t, s, px, py, weight, count, acc);
    } else if (s.stages == 1) {
        samples(s, 0, x, y, k, px, py, weight);
        sum_of<N>(t, s, px, py, weight, count, acc);
    } else {
        int ox[4], oy[4];
        float outer[4];
        samples(s, 1, x, y, k, ox, oy, outer);
#pragma unroll 1
        for (int o = 0; o < 4; o++) {
            if (outer[o] == 0.f)
                continue;
            samples(s, 0, ox[o], oy[o], outer[o], px, py, weight);
            sum_of<N>(t, s, px, py, weight, count, acc);
        }
    }
}

__device__ int phase(const Bind& b, int x, int y)
{
    return ((y & 3) * 4 + (x & 3)) * b.cs + (((y + 2) >> 2) * b.w + ((x + 2) >> 2)) * b.ps;
}

extern "C" __global__ void finish(Compose p)
{
    const int x = thread_x(), y = thread_y();
    if (x >= p.out.w || y >= p.out.h)
        return;
    const int pixel = y * p.out.w + x;
    const Bind& b = p.in[3];
    const half* delta = (const half*)b.data + phase(b, x, y);
    const half* previous = (const half*)p.in[1].data + pixel;
    float f[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
        f[i] = rounded(to_float(previous[i * p.in[1].cs]) + to_float(delta[i * 16 * b.cs]));
    float a[3], c[3];
    sample_image<3>(p.in[0], x + f[0], y + f[1], a);
    sample_image<3>(p.in[2], x + f[2], y + f[3], c);
    const float prior = p.in[4].data ? to_float(((const half*)p.in[4].data)[pixel]) : 0.f;
    const float m = rounded(sigmoid(prior + to_float(delta[64 * b.cs]))), rest = rounded(1.f - m);
#pragma unroll
    for (int i = 0; i < 3; i++)
        ((half*)p.out.data)[i * p.out.cs + pixel] = to_half(rounded(rounded(a[i]) * m) + rounded(rounded(c[i]) * rest));
}

template <int N> __device__ void update_flow(const Compose& p, int x, int y)
{
    const bool prev = p.parts[0].terms == 2;
    const Src& s = p.parts[0].s[prev ? 1 : 0];
    const Bind& b = prev ? p.in[1] : p.in[0];
    const half* data = (const half*)b.data + (N == 1 ? 64 : 0) * b.cs;
    const int pixel = y * p.out.w + x;
    int at[4];
    float k[4];
    if (s.stages == 0) {
        at[0] = phase(b, x, y);
        k[0] = s.k;
    } else {
        int px[4], py[4];
        samples(s, 0, x, y, s.k, px, py, k);
#pragma unroll
        for (int j = 0; j < 4; j++)
            at[j] = phase(b, px[j], py[j]);
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
        const half* q = data + i * 16 * b.cs;
        float v = to_float(q[at[0]]) * k[0];
        if (s.stages)
            v = (v + to_float(q[at[1]]) * k[1]) + (to_float(q[at[2]]) * k[2] + to_float(q[at[3]]) * k[3]);
        if (prev)
            v += to_float(((const half*)p.in[0].data)[i * p.in[0].cs + pixel]);
        ((half*)p.out.data)[i * p.out.cs + pixel] = to_half(v);
    }
}

__device__ void update_quad(const Compose& p, int x, int y)
{
    const bool prev = p.parts[0].terms == 2;
    const Src& s = p.parts[0].s[prev ? 1 : 0];
    const Bind& b = prev ? p.in[1] : p.in[0];
    const Tap tx = pick(x, s.sx[0], s.w[0]), ty = pick(y, s.sy[0], s.h[0]);
    const int at[] = { phase(b, tx.a, ty.a), phase(b, tx.b, ty.a), phase(b, tx.a, ty.b), phase(b, tx.b, ty.b) };
    const float next_x = tx.f > 0 && tx.f < 1 ? tx.f + s.sx[0] : tx.f;
    const float next_y = ty.f > 0 && ty.f < 1 ? ty.f + s.sy[0] : ty.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const half* q = (const half*)b.data + i * 16 * b.cs;
        const float ul = to_float(q[at[0]]), ur = to_float(q[at[1]]), dl = to_float(q[at[2]]), dr = to_float(q[at[3]]);
#pragma unroll
        for (int row = 0; row < 2; row++) {
            const int pixel = (y + row) * p.out.w + x;
            const unsigned last = prev ? ((const unsigned*)p.in[0].data)[(i * p.in[0].cs + pixel) / 2] : 0;
            const float v = row ? next_y : ty.f;
            float pair[2];
#pragma unroll
            for (int col = 0; col < 2; col++) {
                const float u = col ? next_x : tx.f;
                const float left = s.k * (1.f - u), right = s.k * u;
                pair[col] = (ul * (left * (1.f - v)) + ur * (right * (1.f - v))) + (dl * (left * v) + dr * (right * v));
                if (prev)
                    pair[col] += to_float((half)(last >> (col * 16)));
            }
            ((unsigned*)p.out.data)[(i * p.out.cs + pixel) / 2] = bits(pair[0], pair[1]);
        }
    }
}

extern "C" __global__ void update(Compose p)
{
    const int x = thread_x(), y = thread_y();
    if (x >= p.out.w || y >= p.out.h)
        return;
    if (p.scale == 2) {
        if (2 * x < p.out.w && 2 * y < p.out.h)
            update_quad(p, 2 * x, 2 * y);
    } else if (p.channels == 1)
        update_flow<1>(p, x, y);
    else
        update_flow<4>(p, x, y);
}

template <int N>
__device__ void sum_terms(const Compose& p, const Part& part, int x, int y)
{
    float acc[N];
#pragma unroll
    for (int i = 0; i < N; i++)
        acc[i] = 0.f;
    add_all<N>(bound(p, part.s[0].input), part.s[0], part.s[0].k, x, y, part.n, acc);
    if (part.terms > 1)
        add_all<N>(bound(p, part.s[1].input), part.s[1], part.s[1].k, x, y, part.n, acc);
    const float constant = part.bias + (p.time ? part.time * *p.time : 0.f);
    half* out = (half*)p.out.data;
    if (p.out.ps == 1) {
#pragma unroll
        for (int i = 0; i < N; i++) {
            if (i < part.n)
                out[i * p.out.cs + y * p.out.w + x] = to_half(acc[i] + constant);
        }
    } else {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
            v[i] = i < N && i < part.n ? acc[i < N ? i : 0] + constant : 0.f;
        v4 packed = { bits(v[0], v[1]), bits(v[2], v[3]), bits(v[4], v[5]), bits(v[6], v[7]) };
        *(v4*)((half*)p.out.data + (y * p.out.w + x) * p.out.ps) = packed;
    }
}

extern "C" __global__ __attribute__((launch_bounds(128, 8))) void simple(Compose p)
{
    const int x = thread_x(), y = thread_y();
    if (x >= p.out.w || y >= p.out.h)
        return;
    const Part& part = p.parts[0];
    if (part.n <= 1)
        sum_terms<1>(p, part, x, y);
    else if (part.n <= 4)
        sum_terms<4>(p, part, x, y);
    else
        sum_terms<8>(p, part, x, y);
}

namespace {

template <class T> __device__ float chroma(const Yuv& p, const T* data, int plane, int x, int y)
{
    const float center = float(1 << (p.depth - 1));
    if (!p.sub)
        return (float(data[plane + y * p.w + x]) - center) * p.chroma_scale;
    const int cw = p.w >> p.sub, ch = p.h >> p.sub;
    const float step = p.sub ? 0.5f : 1.f;
    const float cx = clamp(((float)x + 0.5f) * step - 0.5f, 0.f, (float)(cw - 1));
    const float cy = clamp(((float)y + 0.5f) * step - 0.5f, 0.f, (float)(ch - 1));
    const int x0 = (int)cx, y0 = (int)cy;
    const int x1 = min(x0 + 1, cw - 1), y1 = min(y0 + 1, ch - 1);
    const float fx = cx - (float)x0, fy = cy - (float)y0;
    const float top = mix(float(data[plane + y0 * cw + x0]), float(data[plane + y0 * cw + x1]), fx);
    const float bottom = mix(float(data[plane + y1 * cw + x0]), float(data[plane + y1 * cw + x1]), fx);
    return (mix(top, bottom, fy) - center) * p.chroma_scale;
}

}

template <class T> __device__ void unpack_yuv(const T* data, half* out, Yuv p)
{
    const int gx = thread_x(), gy = thread_y();
    if (gx >= p.padw || gy >= p.padh)
        return;
    const int x = min(gx, p.w - 1), y = min(gy, p.h - 1);
    const float luma = (float(data[y * p.w + x]) - p.luma) * p.luma_scale;
    const float u = chroma(p, data, p.u, x, y), v = chroma(p, data, p.v, x, y);
    const int at = gy * p.padw + gx;
    out[at] = to_half(clamp(luma + p.r_v * v, 0.f, 1.f));
    out[p.cstep + at] = to_half(clamp(luma - p.g_u * u - p.g_v * v, 0.f, 1.f));
    out[2 * p.cstep + at] = to_half(clamp(luma + p.b_u * u, 0.f, 1.f));
}

extern "C" __global__ void yuv_in(const byte* data, half* out, Yuv p)
{
    if (p.depth == 8)
        unpack_yuv(data, out, p);
    else
        unpack_yuv((const unsigned short*)data, out, p);
}

template <int B, class T> __device__ void convert(const half* data, T* out, const Yuv& p)
{
    const float peak = float((1 << p.depth) - 1), center = float(1 << (p.depth - 1));
    const int cx = thread_x(), cy = thread_y();
    const int x = B * cx, y = B * cy;
    if (x >= p.w || y >= p.h)
        return;
    float u = 0.f, v = 0.f;
#pragma unroll
    for (int dy = 0; dy < B; dy++) {
        const half* row = data + (y + dy) * p.padw + x;
        const unsigned r2 = B == 2 ? *(const unsigned*)row : row[0];
        const unsigned g2 = B == 2 ? *(const unsigned*)(row + p.cstep) : row[p.cstep];
        const unsigned b2 = B == 2 ? *(const unsigned*)(row + 2 * p.cstep) : row[2 * p.cstep];
#pragma unroll
        for (int dx = 0; dx < B; dx++) {
            const float r = clamp(to_float((half)(r2 >> (16 * dx))), 0.f, 1.f);
            const float g = clamp(to_float((half)(g2 >> (16 * dx))), 0.f, 1.f);
            const float b = clamp(to_float((half)(b2 >> (16 * dx))), 0.f, 1.f);
            const float luma = p.k_r * r + p.k_g * g + p.k_b * b;
            if (x + dx < p.w && y + dy < p.h)
                out[(y + dy) * p.w + x + dx] = (T)clamp(luma * p.luma_range + p.luma + 0.5f, 0.f, peak);
            u += (b - luma) * p.u_b;
            v += (r - luma) * p.v_r;
        }
    }
    if (x + B > p.w || y + B > p.h)
        return;
    const int j = cy * (p.w / B) + cx;
    const float mean = 1.f / (B * B);
    out[p.u + j] = (T)clamp(__builtin_fmaf(u * mean, p.chroma_range, center) + 0.5f, 0.f, peak);
    out[p.v + j] = (T)clamp(__builtin_fmaf(v * mean, p.chroma_range, center) + 0.5f, 0.f, peak);
}

template <class T> __device__ void pack_yuv(const half* data, T* out, const Yuv& p)
{
    if (p.sub)
        convert<2>(data, out, p);
    else
        convert<1>(data, out, p);
}

extern "C" __global__ void yuv_out(const half* data, byte* out, Yuv p)
{
    if (p.depth == 8)
        pack_yuv(data, out, p);
    else
        pack_yuv(data, (unsigned short*)out, p);
}
