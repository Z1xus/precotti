#pragma once

enum { MAX_INPUTS = 12, LIN = 0, WARP = 1, BLEND = 2, FINISH = 3 };

struct Src {
    int input;
    int c0;
    int shuffle;
    int shift;
    int stages;
    int w[3], h[3];
    float sx[2], sy[2];
    float k;
};

struct Part {
    int kind;
    int out_c;
    int n;
    int terms;
    int sigmoid;
    Src s[5];
    float bias;
    float time;
};

struct Bind {
    const void* data;
    int cs, ps, w, h, channels;
};

struct Compose {
    Bind in[MAX_INPUTS];
    Bind out;
    const float* time;
    const Part* parts;
    int count;
    int channels;
    int scale;
};

constexpr int phase_count = 16;
constexpr int feature_start = 5 * phase_count;
constexpr int feature_channels = feature_start + 8 * phase_count;
constexpr int rgb_rows = 6;
constexpr int feature_rows = 4;

struct Yuv {
    int w, h, u, v, sub, padw, padh, cstep, depth;
    float luma, luma_scale, chroma_scale, r_v, g_u, g_v, b_u;
    float luma_range, chroma_range, k_r, k_g, k_b, u_b, v_r;
};

inline bool paired_warp(const Part* parts, int count, int channels, int inputs)
{
    if (inputs != 4)
        return false;
    const auto warp = [&](const Src* s, int side, int c) {
        const Src& image = s[0];
        const Src& flow = s[1];
        const Src& first = parts[0].s[0];
        return image.input == side * 2 && image.c0 == c && image.shuffle == 1 && image.k == 1 && image.w[0] == first.w[0]
            && image.h[0] == first.h[0] && image.w[1] == first.w[1] && image.h[1] == first.h[1] && flow.input == 1 && flow.c0 == side * 2
            && flow.shuffle == 1;
    };
    if (count == 1 && channels == 3 && parts[0].kind == BLEND && parts[0].n == 3)
        return warp(parts[0].s, 0, 0) && warp(parts[0].s + 2, 1, 0) && parts[0].s[4].input == 3;

    const bool features = channels == 28;
    if (features ? count != 8 : channels != 12 || count != 5)
        return false;
    const int n = features ? 4 : 2;
    for (int i = 0; i < n; i++) {
        if (parts[i].kind != WARP || parts[i].n != (i < 2 ? 3 : 4) || !warp(parts[i].s, i % 2, i < 2 ? 0 : 3))
            return false;
    }
    const Part& time = parts[n];
    if (time.kind != LIN || time.n != 1 || time.terms || time.bias || time.time != 1 || time.sigmoid)
        return false;
    const auto linear = [&](int index, int size, int input) {
        const Part& part = parts[index];
        return part.kind == LIN && part.n == size && part.terms == 1 && part.bias == 0 && part.time == 0 && !part.sigmoid
            && part.s[0].input == input;
    };
    return linear(n + 1, 1, 3) && (!features || linear(n + 2, 8, 3)) && linear(count - 1, 4, 1);
}

inline bool flow_update(const Part& p, int inputs)
{
    if (p.kind != LIN || (p.n != 4 && p.n != 1) || p.terms != inputs || inputs < 1 || inputs > 2 || p.bias || p.time)
        return false;
    const Src& s = p.s[inputs - 1];
    const Src& a = p.s[0];
    return s.input == inputs - 1 && s.shift == 2 && s.c0 == (p.n == 4 ? 0 : 4) && s.stages <= 1
        && (inputs == 1 || (a.input == 0 && !a.c0 && !a.shift && !a.stages && a.k == 1));
}

inline int pyramid_scale(const Part* parts, int w, int h)
{
    const Src& image = parts[0].s[0];
    const int scale = image.w[0] / w;
    if ((scale != 2 && scale != 4 && scale != 8) || image.w[0] != w * scale || image.h[0] != h * scale)
        return 0;
    for (int i = 5; i <= 6; i++) {
        const Src& s = parts[i].s[0];
        if (s.shift != 2 || s.stages != 2 || s.k != 1 || s.c0 != i - 1 || s.w[0] * 2 != w || s.h[0] * 2 != h || s.w[1] != image.w[0]
            || s.h[1] != image.h[0] || s.w[2] != w || s.h[2] != h)
            return 0;
    }
    return scale;
}
