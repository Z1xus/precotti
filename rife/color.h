#pragma once

// the shaders read a sample of a texture as a part of its brightest value
struct Color {
    float luma_scale, luma_bias, chroma_scale, chroma_bias, r_v, g_u, g_v, b_u;
    // from the place in the luma plane to the one in the chroma plane
    float chroma_step;
};
