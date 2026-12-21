#pragma once

#include <stdint.h>

// Render-side instrumentation for the Fast3D interpreter.
//
// Nothing outside libultraship can see how much of a frame the display list actually costs: a
// host's frame timer measures the whole present loop and is pinned by any fps cap, and a host's
// game-tick timer stops before submission begins. These counters answer "how long did walking
// the display list take, and how much geometry came out of it" - the numbers any geometry-caching
// or batching work has to beat, and the only way to tell per-vertex cost apart from draw-call
// count.
//
// Cost budget: one steady_clock pair per rendered frame, three integer adds per flush, and a few
// integer operations per texture-cache lookup. No allocation, no logging, no locking -
// instrumentation that moved the figures it measures would be worthless.
//
// Threading: written only from the thread that runs Interpreter::Run, and meant to be read from
// that same thread. Values are plain rather than atomic because making them atomic would cost
// more than the work being measured; a cross-thread reader could observe a torn 64-bit field.

namespace Fast {

struct PerfCounters {
    // Monotonic totals since process start.
    uint64_t frames;   // Interpreter::Run calls, i.e. rendered frames - NOT host game ticks, of
                       // which there are typically several rendered frames each.
    double interpMs;   // summed wall time spent inside Interpreter::Run
    uint64_t flushes;  // Interpreter::Flush calls, including those with nothing buffered
    uint64_t draws;      // GPU draw calls: flushes that issued geometry, plus replayed baked draws
    uint64_t tris;       // triangles submitted through the *interpreted* draws
    uint64_t drawsBaked; // the subset of draws that replayed a baked static mesh (#40 Stage 1)
    uint64_t trisBaked;  // triangles those replays drew. Deliberately not folded into tris: baked
                         // geometry never reaches GfxSpTri1, so it is neither CPU-culled nor
                         // counted there, and adding the two would compare unlike numbers

    // The texture cache (Interpreter::TextureCacheLookup, sturdy-bassoon#141). Past texCacheMax
    // entries a miss frees the least recently used entry, and that texture is uploaded again the
    // next time anything draws it. Nothing else reports that, so without these a frame bound by
    // re-uploads would read like any other draw cost.
    uint64_t texUploads;     // cache misses: each allocates an entry and uploads its texture
    uint64_t texEvictions;   // entries freed by the LRU to make room for a miss. Clears and
                             // gSPInvalidateTexCache deletes are not evictions and do not count
    uint64_t texEntriesUsed; // summed over frames: an entry counts once in each frame that binds it

    // Gauges, not totals: read them as they are, never as a difference between two snapshots.
    uint64_t texCacheSize; // texture-cache entries resident when the last frame ended. Falls only
                           // when entries are cleared or deleted, never on a scene change of its own
    uint64_t texCacheMax;  // the cap the eviction test uses (TEXTURE_CACHE_MAX_SIZE)

    // The most recently completed rendered frame on its own, published by PerfCountersEndFrame.
    // A fixed viewpoint makes these stable frame to frame, so lastTris is directly comparable to
    // a scene's known triangle count in a way a windowed mean would not be.
    double lastFrameMs;
    uint64_t lastFlushes;
    uint64_t lastDraws;
    uint64_t lastTris;
    uint64_t lastDrawsBaked;
    uint64_t lastTrisBaked;
    uint64_t lastTexEntriesUsed; // distinct cache entries the frame bound: its texture working set,
                                 // which is what has to fit under texCacheMax to avoid re-uploads

    // The rest of the frame, outside Interpreter::Run. Written only while gPerfFrameDetail is on (see
    // below); totals in ms since it was switched on, except the *MaxMs gauges, which their reader zeroes.
    double uiMs;          // Gui::StartDraw + Gui::EndDraw: ImGui's new frame, menus and windows, its render
    double endFrameMs;    // the whole of Interpreter::EndFrame: backend flush, limiter, Present, latency wait
    double waitMs;        // the limiter's sleep and spin plus the frame-latency waitable wait (DXGI)
    double latWaitMs;     // the frame-latency waitable wait alone: blocked on the GPU and the present queue
    double presentMs;     // the IDXGISwapChain::Present call alone
    uint64_t presents;    // frames that reached Present (DXGI)
    double readbackMs;    // backend GetPixelDepth calls: a synchronous GPU readback, or a late one's issue and collect
    uint64_t readbacks;   // how many of those calls
    double readbackMaxMs; // gauge: the longest single readback since the reader last zeroed it
    uint64_t readbacksNotReady; // late readback (gLateDepthReadback, DX11): calls that found the previous read
                                // still on the GPU, issued nothing and answered from an older one. Counted
                                // whatever gPerfFrameDetail says: it is an event, not a timer
    double gpuMs;         // GPU time from the backend's StartFrame to its EndFrame, summed over timed frames (DX11)
    uint64_t gpuFrames;   // frames whose GPU time resolved
    uint64_t gpuSkipped;  // frames left untimed: no free query slot, or a disjoint (unreliable) interval
    double gpuMaxMs;      // gauge: the longest resolved GPU frame since the reader last zeroed it
};

// Switches on the frame-detail timers above: about a dozen steady_clock reads a rendered frame and, on
// DX11, a GPU timestamp query pair. Off by default, so an ordinary session pays one predictable branch per
// timer and creates no GPU queries; a host turns it on for a measuring session (Ship of Harkinian: agent
// mode). Read once per function, so flipping it mid-frame cannot pair a real clock read with a skipped one.
// A plain bool rather than an atomic: the host's game loop, its console and the renderer share one thread.
extern bool gPerfFrameDetail;

// The live block. The hot path increments it directly so a flush costs an add rather than a
// call; everyone else should go through PerfCountersGet().
extern PerfCounters gPerfCounters;

// Wall-clock bracket around one Interpreter::Run. Prefer PerfCountersFrameScope.
void PerfCountersBeginFrame();
void PerfCountersEndFrame();

struct PerfCountersFrameScope {
    PerfCountersFrameScope() {
        PerfCountersBeginFrame();
    }
    ~PerfCountersFrameScope() {
        PerfCountersEndFrame();
    }
};

// A copy of the counters, for a host that wants to report them. Cheap enough to call every tick.
// Totals are cumulative, so a caller wanting per-window figures should keep its own previous
// snapshot and subtract.
PerfCounters PerfCountersGet();

// Milliseconds since an arbitrary epoch, from the same steady_clock as the frame bracket: the clock the
// frame-detail timers take their two reads from.
double PerfCountersNowMs();

} // namespace Fast
