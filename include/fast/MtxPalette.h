#pragma once

#include <stddef.h>
#include <stdint.h>

namespace Fast {

// A run of matrices replaced as one item, for one rendered frame (sturdy-bassoon#331). The port's frame
// interpolation hands the interpreter "two pose palettes and a blend factor" instead of one replacement a matrix:
// a G_MTX whose address falls in [dest, dest + count * sizeof(Mtx)) loads
//     lerp(prev[i], now[i], t) * base
// where i is its index in the run. Nothing is computed for a slot the display list never loads.
// This is also what a skinning shader would be given: the two palettes, t and base, unblended.
struct MtxPalette {
    const void* dest;  // the first Mtx of the run, as the display list addresses it
    uint32_t count;    // matrices in the run
    float base[4][4];  // applied after the slot's own matrix, in the interpreter's layout (an MtxF's mf)
    const float* prev; // count * 12 floats: a row-major 3x4 a slot, translation in each row's fourth
    const float* now;  // the same, this tick's
    float t;           // 0 = prev, 1 = now
};

} // namespace Fast
