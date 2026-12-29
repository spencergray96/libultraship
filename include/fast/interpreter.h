#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <unordered_map>
#include <map>
#include <list>
#include <cstddef>
#include <vector>
#include <stack>
#include <string>
#include <string_view>
#include <memory>

#include "fast/lus_gbi.h"
#include "fast/types.h"
#include "fast/MtxPalette.h"
#include "fast/ucodehandlers.h"
#include "backends/gfx_rendering_api.h"
#include "fast/debug/GfxDebugger.h"

#include "fast/resource/type/Texture.h"
#include "ship/resource/Resource.h"

// TODO figure out why changing these to 640x480 makes the game only render in a quarter of the window
#define SCREEN_WIDTH 320
#define SCREEN_HEIGHT 240

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
#include <compare>
#endif

/*enum {
    CC_0,
    CC_TEXEL0,
    CC_TEXEL1,
    CC_PRIM,
    CC_SHADE,
    CC_ENV,
    CC_TEXEL0A,
    CC_LOD
};*/

enum {
    SHADER_0,
    SHADER_INPUT_1,
    SHADER_INPUT_2,
    SHADER_INPUT_3,
    SHADER_INPUT_4,
    SHADER_INPUT_5,
    SHADER_INPUT_6,
    SHADER_INPUT_7,
    SHADER_TEXEL0,
    SHADER_TEXEL0A,
    SHADER_TEXEL1,
    SHADER_TEXEL1A,
    SHADER_1,
    SHADER_COMBINED,
    SHADER_NOISE
};

#ifdef __cplusplus
enum class ShaderOpts {
    ALPHA,
    FOG,
    TEXTURE_EDGE,
    NOISE,
    _2CYC,
    ALPHA_THRESHOLD,
    INVISIBLE,
    GRAYSCALE,
    TEXEL0_CLAMP_S,
    TEXEL0_CLAMP_T,
    TEXEL1_CLAMP_S,
    TEXEL1_CLAMP_T,
    TEXEL0_MASK,
    TEXEL1_MASK,
    TEXEL0_BLEND,
    TEXEL1_BLEND,
    PRIM_DEPTH,
    // The edge layer (sturdy-bassoon#230): the program also carries the boundary fog factor (FOGEDGE) to the pixel
    // stage, whose share of the fog goes toward the sky copy. Drawn only while the edge layer is live.
    FOG_EDGE,
    PRISM_SHADER, // 16-bit width
    MAX
};

#define SHADER_OPT(opt) ((uint64_t)(1 << static_cast<int>(ShaderOpts::opt)))
#endif

struct ColorCombinerKey {
    uint64_t combine_mode;
    uint64_t options;
    uint64_t shader_id;

#ifdef __cplusplus
    auto operator<=>(const ColorCombinerKey&) const = default;
#endif
};

#define SHADER_MAX_TEXTURES 6
#define SHADER_FIRST_TEXTURE 0
#define SHADER_FIRST_MASK_TEXTURE 2
#define SHADER_FIRST_REPLACEMENT_TEXTURE 4

struct CCFeatures {
    int c[2][2][4];
    bool opt_alpha;
    bool opt_fog;
    bool opt_texture_edge;
    bool opt_noise;
    bool opt_2cyc;
    bool opt_alpha_threshold;
    bool opt_invisible;
    bool opt_grayscale;
    bool opt_prim_depth;
    bool usedTextures[2];
    bool used_masks[2];
    bool used_blend[2];
    bool clamp[2][2];
    int numInputs;
    bool do_single[2][2];
    bool do_multiply[2][2];
    bool do_mix[2][2];
    bool color_alpha_same[2];
    int16_t shader_id;
    bool opt_fog_edge; // ShaderOpts::FOG_EDGE (sturdy-bassoon#230)
};

void gfx_cc_get_features(uint64_t shader_id0, uint64_t shader_id1, struct CCFeatures* cc_features);

union Gfx;

namespace Fast {

class GfxRenderingAPI;
class GfxWindowBackend;

constexpr size_t MAX_SEGMENT_POINTERS = 16;
// ShaderOpts::PRISM_SHADER. Options go below it, never above bit 32: an empty shader stack ORs in -1 << this, which
// sets every bit from here up (sturdy-bassoon#230 moved it from 17 for FOG_EDGE). ShaderIdUnmask reads the id through
// an int, so a prism shader id must stay below 2^(31 - this): 8192 at 18.
constexpr size_t SHADER_ID_SHIFT = 18;
static_assert(SHADER_ID_SHIFT == static_cast<size_t>(ShaderOpts::PRISM_SHADER), "the id sits above the last option");
constexpr int16_t ShaderIdUnmask(int id) {
    return (id >> SHADER_ID_SHIFT) & 0xFFFF;
}

struct GfxExecStack {
    // This is a dlist stack used to handle dlist calls.
    std::stack<F3DGfx*> cmd_stack = {};
    // This is also a dlist stack but a std::vector is used to make it possible
    // to iterate on the elements.
    // The purpose of this is to identify an instruction at a poin in time
    // which would not be possible with just a F3DGfx* because a dlist can be called multiple times
    // what we do instead is store the call path that leads to the instruction (including branches)
    std::vector<const F3DGfx*> gfx_path = {};
    struct CodeDisp {
        const char* file;
        int line;
    };
    // stack for OpenDisp/CloseDisps
    std::vector<CodeDisp> disp_stack{};

    void start(F3DGfx* dlist);
    void stop();
    F3DGfx*& currCmd();
    void openDisp(const char* file, int line);
    void closeDisp();
    const std::vector<CodeDisp>& getDisp() const;
    void branch(F3DGfx* caller);
    void call(F3DGfx* caller, F3DGfx* callee);
    F3DGfx* ret();
};

struct XYWidthHeight {
    int16_t x, y;
    uint32_t width, height;
};

struct GfxDimensions {
    float internal_mul;
    uint32_t width, height;
    float aspect_ratio;
};

struct TextureCacheKey {
    const uint8_t* texture_addr;
    const uint8_t* palette_addrs[2];
    uint8_t fmt, siz;
    uint8_t palette_index;
    uint32_t size_bytes;

    bool operator==(const TextureCacheKey&) const noexcept = default;

    struct Hasher {
        size_t operator()(const TextureCacheKey& key) const noexcept {
            uintptr_t addr = (uintptr_t)key.texture_addr;
            return (size_t)(addr ^ (addr >> 5));
        }
    };
};

typedef std::unordered_map<TextureCacheKey, struct TextureCacheValue, TextureCacheKey::Hasher> TextureCacheMap;
typedef std::pair<const TextureCacheKey, struct TextureCacheValue> TextureCacheNode;

struct TextureCacheValue {
    uint32_t texture_id;
    uint8_t cms, cmt;
    bool linear_filter;
    // The frame that last bound this entry, as PerfCounters::frames + 1 so a fresh (zeroed) entry
    // never matches. Feeds the per-frame working-set counter; nothing else reads it.
    uint64_t used_in_frame;
    // Whether the miss that created this entry really uploaded a texture. Several import paths
    // return without uploading, and the entry then binds whatever its reused id held before. Only
    // the static bake reads it (a recording refuses such an entry rather than freezing it), and it
    // is only set on a backend that counts uploads (GfxRenderingAPI::TexturesUploaded).
    bool uploaded;

    std::list<struct TextureCacheMapIter>::iterator lru_location;
};

struct TextureCacheMapIter {
    TextureCacheMap::iterator it;
};

struct RGBA {
    uint8_t r, g, b, a;
};

struct LoadedVertex {
    float x, y, z, w;
    float u, v;
    struct RGBA color;
    uint8_t clip_rej;
    // For the static bake (fast/StaticMeshCache.h): whether GfxSpVertex lit this vertex, and the
    // normal it lit it from. A recording stores these instead of the lit colour, so the replay
    // shader can light the vertex under whatever lights are current.
    bool lit;
    int8_t normal[3];
    // Wind in the replay (sturdy-bassoon#209 W1): the wind code (StaticBakeWindCode) a record pass
    // carries into the recording's w, 0 for a vertex without wind and outside a record pass.
    // In a skinned list's record pass it is the vertex's slot and cloth instead (StaticBakeSkinCode, #331, #359).
    uint32_t windCode;
    // Wobble in the replay (sturdy-bassoon#216 W): the wobble code (StaticBakeWobbleCode), 0 for a vertex
    // that does not wobble or while nothing decodes it. A record pass carries it into the recording's w;
    // anything drawn now multiplies every alpha input by `wobbleFactor`, which GfxSpVertex worked out.
    uint16_t wobbleCode;
    float wobbleFactor;
    // The edge layer (sturdy-bassoon#230): the boundary fog term alone, 0..255, as GfxSpVertex floored it into
    // color.a's total. 0 without a boundary term. Drawn only by a FOG_EDGE program.
    uint8_t fogEdge;
};

struct RawTexMetadata {
    uint16_t width, height;
    float h_byte_scale = 1, v_pixel_scale = 1;
    std::shared_ptr<Fast::Texture> resource;
    Fast::TextureType type;
};

#define MAX_LIGHTS 32
#define MAX_VERTICES 64

struct RSP {
    float modelview_matrix_stack[11][4][4];
    uint8_t modelview_matrix_stack_size;

    float MP_matrix[4][4];
    float P_matrix[4][4];

    F3DLight_t lookat[2];
    F3DLight current_lights[MAX_LIGHTS + 1];
    float current_lights_coeffs[MAX_LIGHTS][3];
    float current_lookat_coeffs[2][3]; // lookat_x, lookat_y
    uint8_t current_num_lights;        // includes ambient light
    bool lights_changed;

    uint32_t geometry_mode;
    int16_t fog_mul, fog_offset;

    uint32_t extra_geometry_mode;

    struct {
        // U0.16
        uint16_t s, t;
    } texture_scaling_factor;

    struct LoadedVertex loaded_vertices[MAX_VERTICES + 4];

    // World-unit fog (sturdy-bassoon#167). G_FOG_WORLD sets fog_world and its band, as the factor's 0..255
    // line over view depth: fog = w * fog_world_mul + fog_world_offset. A G_MW_FOG moveword clears it, so
    // the last fog command in the stream is the one in force; fog_mul/fog_offset keep the vanilla band.
    bool fog_world;
    float fog_world_mul;
    float fog_world_offset;
};

struct RDP {
    const uint8_t* palettes[2];
    // Original DRAM source address of the most recent TLUT load per palette half.
    // Used in texture cache keys instead of palettes[] (which always points to staging).
    const uint8_t* palette_dram_addr[2];
    // CI4 palette staging buffer: N64 TMEM holds up to 16 CI4 palettes (16 entries x 2 bytes each = 32 bytes per
    // palette). palettes[0] covers indices 0-7 (256 bytes), palettes[1] covers 8-15 (256 bytes). GfxDpLoadTlut copies
    // TLUT data here at the correct offset so multi-palette CI4 models work.
    uint8_t palette_staging[2][256];
    struct {
        const uint8_t* addr;
        uint8_t siz;
        uint32_t width;
        uint32_t tex_flags;
        struct RawTexMetadata raw_tex_metadata;
    } texture_to_load;
    struct {
        const uint8_t* addr;
        uint32_t orig_size_bytes;
        uint32_t size_bytes;
        uint32_t full_image_line_size_bytes;
        uint32_t line_size_bytes;
        uint32_t tex_flags;
        struct RawTexMetadata raw_tex_metadata;
        bool masked;
        bool blended;
    } loaded_texture[2];
    struct {
        uint8_t fmt;
        uint8_t siz;
        uint8_t cms, cmt;
        uint8_t masks, maskt; // mask exponents from SetTile; 2^mask is the WRAP/MIRROR period
        uint8_t shifts, shiftt;
        float uls, ult, lrs, lrt;
        uint16_t tmem; // 0-511, in 64-bit word units
        uint32_t line_size_bytes;
        uint8_t palette;
        uint8_t tmem_index; // 0 or 1 for offset 0 kB or offset 2 kB, respectively
    } texture_tile[8];
    bool textures_changed[2];

    uint8_t first_tile_index;

    uint32_t other_mode_l, other_mode_h;
    uint64_t combine_mode;
    bool grayscale;
    uint8_t fade; // how far a gSPFade has faded what is drawn, 0 (none, the zeroed default) to 255 (sturdy-bassoon#284)
    bool fade_depth; // its depth-only pass (G_FADE_DEPTH)

    uint8_t prim_lod_fraction;
    uint16_t prim_depth;
    struct RGBA env_color, prim_color, fog_color, blend_color, fill_color, grayscale_color;

    // Chroma key parameters (G_SETKEYR / G_SETKEYGB)
    struct RGBA key_center;
    struct RGBA key_scale;
    int16_t convert_k[6]; // YUV convert coefficients (G_SETCONVERT) — K0-K5

    struct XYWidthHeight viewport, scissor;
    bool viewport_or_scissor_changed;
    void* z_buf_address;
    void* color_image_address;
};

typedef enum Attribute {
    MTX_PROJECTION,
    MTX_LOAD,
    MTX_PUSH,
    MTX_NOPUSH,
    CULL_FRONT,
    CULL_BACK,
    CULL_BOTH,
    MV_VIEWPORT,
    MV_LIGHT,
} Attribute;

extern GfxExecStack g_exec_stack;

struct GfxTextureCache {
    TextureCacheMap map;
    std::list<TextureCacheMapIter> lru;
    std::vector<uint32_t> free_texture_ids;
};

struct ColorCombiner {
    uint64_t shader_id0;
    uint64_t shader_id1;
    bool usedTextures[2];
    struct ShaderProgram* prg[16];
    uint8_t shader_input_mapping[2][7];
};

struct RenderingState {
    uint8_t depth_test_and_mask; // 1: depth test, 2: depth mask
    bool decal_mode;
    bool alpha_blend;
    struct XYWidthHeight viewport, scissor;
    struct ShaderProgram* mShaderProgram;
    TextureCacheNode* mTextures[SHADER_MAX_TEXTURES];
};

struct FBInfo {
    uint32_t orig_width, orig_height;       // Original shape
    uint32_t applied_width, applied_height; // Up-scaled for the viewport
    uint32_t native_width, native_height;   // Max "native" size of the screen, used for up-scaling
    bool resize;                            // Scale to match the viewport
    bool forceFixedAspect;                  // Preserve aspect ratio even if resize is true
};

struct MaskedTextureEntry {
    uint8_t* mask;
    uint8_t* replacementData;
};

class Interpreter {
  public:
    Interpreter();
    ~Interpreter();

    void Init(GfxWindowBackend* wapi, class GfxRenderingAPI* rapi, const char* game_name, bool start_in_fullscreen,
              uint32_t width, uint32_t height, uint32_t posX, uint32_t posY);
    void Destroy();
    void SetGfxDebugger(std::shared_ptr<GfxDebugger> debugger);
    std::shared_ptr<GfxDebugger> GetGfxDebugger() const;
    void GetDimensions(uint32_t* width, uint32_t* height, int32_t* posX, int32_t* posY);
    GfxRenderingAPI* GetCurrentRenderingAPI();
    void StartFrame();
    void RunGuiOnly();
    void Run(Gfx* commands, const std::unordered_map<Mtx*, MtxF>& mtx_replacements);
    void EndFrame();
    void HandleWindowEvents();
    bool IsFrameReady();
    bool ViewportMatchesRendererResolution();
    int GetTargetFps();
    void SetTargetFps(int fps);
    void SetMaxFrameLatency(int latency);
    int CreateFrameBuffer(uint32_t width, uint32_t height, uint32_t native_width, uint32_t native_height,
                          uint8_t resize, bool forceFixedAspect = false);
    void SetFrameBuffer(int fb, float noiseScale);
    void CopyFrameBuffer(int fb_dst_id, int fb_src_id, bool copyOnce, bool* hasCopiedPtr);
    // Sky-colour fog (sturdy-bassoon#226; SkyFogSet below). A copy into the framebuffer SkyFogSet names arms it for
    // the rest of the rendered frame; Run disarms it at both ends, and it is held off while an off-screen framebuffer
    // (G_SETFB) is the target, whose pixels are not the screen's. UpdateSkyFog tells the backend on a change.
    void ArmSkyFog(int fb_dst_id, int fb_src_id, int srcX0, int srcY0, int width, int height);
    void HandOverSkyFog();
    void UpdateSkyFog();
    void DumpSkyFog();
    bool mSkyFogArmed = false;
    bool mSkyFogBound = false;
    // The edge layer (sturdy-bassoon#230): bound with scope edge on a backend that draws sky fog, so a fogged
    // world-mode triangle takes a FOG_EDGE program. Kept with mSkyFogBound by UpdateSkyFog.
    bool mSkyFogEdge = false;
    int mSkyFogSrcFb = 0;
    SkyFogParams mSkyFogParams;
    // The sky's colour (sturdy-bassoon#229; SkyColourSet below): the reduction at the copy, and what it last ran with.
    void FillSkyColour(SkyFogParams& params, bool reducing);
    void ReduceSkyColour(const SkyFogParams& params, float pxPerTan);
    void FinishSkyColour();
    double mSkyColourLastTime = 0.0;
    void ResetFrameBuffer();
    void AdjustPixelDepthCoordinates(float& x, float& y);
    void AddPixelDepthRequest(float x, float y);
    void GetPixelDepthPrepare(float x, float y);
    uint16_t GetPixelDepth(float x, float y);
    bool PixelDepthIsLate();
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff> GetPixelDepthLate();
    void RegisterBlendedTexture(const char* name, uint8_t* mask, uint8_t* replacement);
    void UnregisterBlendedTexture(const char* name);

    // Register a CPU address as a mirror of a GPU framebuffer texture.
    // When ImportTexture encounters this address, it uses SelectTextureFb instead
    // of reading from CPU memory — giving full GPU resolution with no readback.
    void RegisterFbTexture(const void* cpuAddr, int fbId);
    void UnregisterFbTexture(const void* cpuAddr);

    void SetNativeDimensions(float width, float height);
    void SetResolutionMultiplier(float multiplier);
    void SetMsaaLevel(uint32_t level);
    void GetCurDimensions(uint32_t* width, uint32_t* height);

    // private: TODO make these private
    void Flush();
    ShaderProgram* LookupOrCreateShaderProgram(uint64_t id0, uint64_t id1);
    ColorCombiner* LookupOrCreateColorCombiner(const ColorCombinerKey& key);
    void ShaderCacheClear();
    void TextureCacheClear();
    std::shared_ptr<Ship::IResource> ResolveResourceCached(const char* path);
    // sturdy-bassoon#330: G_SETTIMG_OTR_HASH's texture and its path, memoized by the hash beside the path memo
    // above, on the same switch and cleared with it. Null for a hash that names nothing.
    std::shared_ptr<Ship::IResource> ResolveHashCached(uint64_t hash, const char** path);
    bool TextureCacheLookup(int i, const TextureCacheKey& key);
    void TextureCacheDelete(const uint8_t* origAddr);
    void ImportTextureRgba16(int tile, bool importReplacement);
    void ImportTextureRgba32(int tile, bool importReplacement);
    void ImportTextureIA4(int tile, bool importReplacement);
    void ImportTextureIA8(int tile, bool importReplacement);
    void ImportTextureIA16(int tile, bool importReplacement);
    void ImportTextureI4(int tile, bool importReplacement);
    void ImportTextureI8(int tile, bool importReplacement);
    void ImportTextureCi4(int tile, bool importReplacement);
    void ImportTextureCi8(int tile, bool importReplacement);
    void ImportTextureRaw(int tile, bool importReplacement);
    void ImportTextureImg(int tile, bool importReplacement);
    void ImportTexture(int i, int tile, bool importReplacement);
    void ImportTextureMask(int i, int tile);
    void CalculateNormalDir(const F3DLight_t*, float coeffs[3]);
    // Opt-in memoization of OTR texture-path resolution, keyed by display-list
    // pointer and dropped with the texture cache; off by default. A hit is only
    // trusted when the address still holds the path it was memoized with, because
    // a port may reuse one buffer for many paths (SoH's message font buffer).
    void SetResolvedResourceCacheEnabled(bool enabled);
    bool IsResolvedResourceCacheEnabled() const;
    // How many hits found their address holding a different path since startup.
    uint64_t GetResolvedResourceCacheRepaths() const;

    void GfxSpMatrix(uint8_t params, const int32_t* addr);
    void GfxSpPopMatrix(uint32_t count);
    // `archiveFlags`: the vertices came from an archive's XML vertex resource, whose flags may carry
    // wind (fast/StaticMeshCache.h, "Wind in the replay"); no other vertex's flag is ever read.
    void GfxSpVertex(size_t numVertices, size_t destIndex, const F3DVtx* vertices, bool archiveFlags = false);
    void GfxSpModifyVertex(uint16_t vtxIdx, uint8_t where, uint32_t val);
    void GfxSpTri1(uint8_t vtx1Idx, uint8_t vtx2Idx, uint8_t vtx3Idx, bool isRect);
    void GfxSpGeometryMode(uint32_t clear, uint32_t set);
    void GfxSpExtraGeometryMode(uint32_t clear, uint32_t set);
    void GfxSpMovememF3dex2(uint8_t index, uint8_t offset, const void* data);
    void GfxSpMovememF3d(uint8_t index, uint8_t offset, const void* data);
    void GfxSpMovewordF3dex2(uint8_t index, uint16_t offset, uintptr_t data);
    void GfxSpMovewordF3d(uint8_t index, uint16_t offset, uintptr_t data);
    void GfxSpTexture(uint16_t sc, uint16_t tc, uint8_t level, uint8_t tile, uint8_t on);
    void GfxDpSetScissor(uint32_t mode, uint32_t ulx, uint32_t uly, uint32_t lrx, uint32_t lry);
    void GfxDpSetTextureImage(uint32_t format, uint32_t size, uint32_t width, const char* texPath, uint32_t texFlags,
                              RawTexMetadata rawTexMetdata, const void* addr);
    void GfxDpSetTile(uint8_t fmt, uint32_t siz, uint32_t line, uint32_t tmem, uint8_t tile, uint32_t palette,
                      uint32_t cmt, uint32_t maskt, uint32_t shiftt, uint32_t cms, uint32_t masks, uint32_t shifts);
    void GfxDpSetTileSize(uint8_t tile, uint16_t uls, uint16_t ult, uint16_t lrs, uint16_t lrt);
    void GfxDpLoadTlut(uint8_t tile, uint32_t high_index);
    void GfxDpLoadBlock(uint8_t tile, uint32_t uls, uint32_t ult, uint32_t lrs, uint32_t dxt);
    void GfxDpLoadTile(uint8_t tile, uint32_t uls, uint32_t ult, uint32_t lrs, uint32_t lrt);
    void GfxDpSetCombineMode(uint32_t rgb, uint32_t alpha, uint32_t rgb_cyc2, uint32_t alpha_cyc2);
    void GfxDpSetGrayscaleColor(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
    void GfxDpSetEnvColor(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
    void GfxDpSetPrimColor(uint8_t m, uint8_t r, uint8_t l, uint8_t g, uint8_t b, uint8_t a);
    void GfxDpSetFogColor(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
    void GfxDpSetBlendColor(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
    void GfxDpSetFillColor(uint32_t pickedColor);
    void GfxDrawRectangle(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry);
    void GfxDpTextureRectangle(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry, uint8_t tile, int16_t uls,
                               int16_t ult, int16_t dsdx, int16_t dtdy, bool flip);
    void GfxDpImageRectangle(int32_t tile, int32_t w, int32_t h, int32_t ulx, int32_t uly, int16_t uls, int16_t ult,
                             int32_t lrx, int32_t lry, int16_t lrs, int16_t lrt);
    void GfxDpFillRectangle(int32_t ulx, int32_t uly, int32_t lrx, int32_t lry);
    void GfxDpSetZImage(void* zBufAddr);
    void GfxDpSetColorImage(uint32_t format, uint32_t size, uint32_t width, void* address);
    void GfxSpSetOtherMode(uint32_t shift, uint32_t num_bits, uint64_t mode);
    void GfxDpSetOtherMode(uint32_t h, uint32_t l);

    void Gfxs2dexBgCopy(F3DuObjBg* bg);
    void Gfxs2dexBg1cyc(F3DuObjBg* bg);
    void Gfxs2dexRecyCopy(F3DuObjSprite* spr);

    void AdjustWidthHeightForScale(uint32_t& width, uint32_t& height, uint32_t nativeWidth,
                                   uint32_t nativeHeight) const;
    float AdjXForAspectRatio(float x) const;
    void AdjustVIewportOrScissor(XYWidthHeight* area);
    void CalcAndSetViewport(const F3DVp_t* viewport);

    void SpReset();
    void* SegAddr(uintptr_t w1);

    static const char* CCMUXtoStr(uint32_t ccmux);
    static const char* ACMUXtoStr(uint32_t acmux);
    static void GenerateCC(ColorCombiner* comb, const ColorCombinerKey& key);
    static std::string_view GetBaseTexturePath(std::string_view path);
    static void NormalizeVector(float v[3]);
    static void TransposedMatrixMul(float res[3], const float a[3], const float b[4][4]);
    static void MatrixMul(float res[4][4], const float a[4][4], const float b[4][4]);

    RSP* mRsp;
    RDP* mRdp;
    RenderingState mRenderingState{};

    GfxTextureCache mTextureCache{};
    struct ResolvedResource {
        std::string Path;
        std::shared_ptr<Ship::IResource> Resource;
    };
    std::unordered_map<const void*, ResolvedResource> mResolvedResourceCache;
    struct ResolvedHash {
        const char* Path; // the archive manager's own string, which lives as long as the archives
        std::shared_ptr<Ship::IResource> Resource;
    };
    std::unordered_map<uint64_t, ResolvedHash> mResolvedHashCache; // sturdy-bassoon#330
    bool mResolvedResourceCacheEnabled = false;
    uint64_t mResolvedResourceCacheRepaths = 0;
    std::map<ColorCombinerKey, ColorCombiner> mColorCombinerPool; // color_combiner_pool;
    std::map<ColorCombinerKey, ColorCombiner>::iterator mPrevCombiner = mColorCombinerPool.end();
    uint8_t* mTexUploadBuffer = nullptr;

    GfxDimensions mGfxCurrentWindowDimensions{}; // gfx_current_window_dimensions;
    int32_t mCurWindowPosX{};
    int32_t mCurWindowPosY{};
    GfxDimensions mCurDimensions{};        // gfx_current_dimensions;
    GfxDimensions mPrvDimensions{};        // gfx_prev_dimensions;
    XYWidthHeight mGameWindowViewport{};   // gfx_current_game_window_viewport;
    XYWidthHeight mNativeDimensions{};     // gfx_native_dimensions;
    XYWidthHeight mPrevNativeDimensions{}; // gfx_prev_native_dimensions;
    uintptr_t mGfxFrameBuffer{};

    unsigned int mMsaaLevel = 1;
    bool mDroppedFrame{};
    float* mBufVbo; // 3 vertices in a triangle and 32 floats per vtx
    size_t mBufVboLen{};
    size_t mBufVboNumTris{};
    // Wind in the replay (sturdy-bassoon#209 W1): the vectors GfxSpVertex last worked out
    // (StaticBakeWindVectors), and the modelview and wind generation they were for.
    struct WindVectors {
        bool valid = false;
        uint32_t generation = 0;
        float modelview[4][4]{};
        float k[4]{};
        float b[4]{};
        float lineScale = 0.0f; // |b.xyz|: the length a vertex with its own line bends by
    } mWind;
    // Cloth (sturdy-bassoon#359), kept the same way: the frame's vectors in world space, and the inverse of the 3x3 of
    // the modelview they were last used under, which brings a world-space bend back to the vertex's own space.
    struct {
        bool valid = false;
        bool bends = false; // false under a matrix that cannot be inverted
        uint32_t generation = 0;
        float modelview[4][4]{};
        float inverse[3][3]{};
        float k[4]{};
        float b[4]{};
    } mCloth;
    void BendForCloth(float ob[3], uint16_t code);
    GfxWindowBackend* mWapi = nullptr;
    GfxRenderingAPI* mRapi = nullptr;
    std::shared_ptr<GfxDebugger> mGfxDebugger;

    uintptr_t mSegmentPointers[MAX_SEGMENT_POINTERS]{};

    bool mFbActive{};
    bool mRendersToFb{}; // game_renders_to_framebuffer;
    std::map<int, FBInfo>::iterator mActiveFrameBuffer;
    std::map<int, FBInfo> mFrameBuffers;

    int mGameFb{};             // game_framebuffer;
    int mGameFbMsaaResolved{}; // game_framebuffer_msaa_resolved;

    std::set<std::pair<float, float>> mGetPixelDepthPending; // get_pixel_depth_pending;
    std::vector<std::pair<float, float>> mGetPixelDepthOrder; // mGetPixelDepthPending in the order it was asked for
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff> mGetPixelDepthCached; // get_pixel_depth_cached;
    // The late depth readback (gLateDepthReadback): the request order of the read in flight, and of the last one
    // collected beside its values. Each late answer pairs this call's requests with the collected read's by order.
    std::vector<std::pair<float, float>> mLateDepthInFlightOrder;
    std::vector<std::pair<float, float>> mLateDepthLastOrder;
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff> mLateDepthLast;
    std::map<std::string, MaskedTextureEntry, std::less<>> mMaskedTextures;
    std::unordered_map<uintptr_t, int> mFbTextures; // CPU addr -> GPU FB id

    const std::unordered_map<Mtx*, MtxF>* mCurMtxReplacements;
    bool mMarkerOn; // This was originally a debug feature. Now it seems to control s2dex?
    std::unordered_map<size_t, const char*> mShaders;

    typedef size_t ShaderId;
    std::stack<ShaderId> mShaderStack;
    size_t mShadersIndex;
    int mInterpolationIndex;
    int mInterpolationIndexTarget;
    // Interpolation factor for the current rendered frame within a game tick:
    // 0 = previous tick, 1 = current tick. Set by the port before each
    // DrawAndRunGraphicsCommands call, like mInterpolationIndex.
    float mInterpolationT = 1.0f;
    // This frame's matrix palettes (MtxPalette.h, sturdy-bassoon#331), sorted by dest and not overlapping. Set by
    // the port before each DrawAndRunGraphicsCommands call; Run clears it when it returns, because the addresses
    // are the tick's own and mean something else a tick later.
    const MtxPalette* mMtxPalettes = nullptr;
    size_t mMtxPaletteCount = 0;
    // The palettes are for skinned replays alone (StaticMeshCache.h): a matrix load reads the display list's own
    // matrix. The host sets it on a tick's last frame, whose matrices are the tick's.
    bool mMtxPalettesSkinOnly = false;
    // Which set of poses mMtxPalettes points into (sturdy-bassoon#335): the same id for every frame whose palettes read
    // the same recorded poses, so a skinned replay uploads them once a set, not once a frame. 0: none.
    uint64_t mMtxPaletteSetId = 0;
    // Runs of matrices the display list addresses and nobody wrote (sturdy-bassoon#342): addresses handed out from
    // [mMtxRunsBegin, mMtxRunsEnd), which stands for matrices and holds none. A load from there that mMtxPalettes and
    // the replacements leave to memory is worked out from mMtxRuns instead: the tick's own poses, sorted by dest, one
    // for every address handed out this tick. The matrix is bit for bit the one the port would have written. Set by the
    // port before each DrawAndRunGraphicsCommands call; Run clears the runs, not the range.
    const MtxPalette* mMtxRuns = nullptr;
    size_t mMtxRunCount = 0;
    uintptr_t mMtxRunsBegin = 0;
    uintptr_t mMtxRunsEnd = 0;
    // For tests: the port wrote the matrices there too, so each one worked out is compared with the one in memory.
    bool mMtxRunsVerify = false;

  private:
    static bool PaletteMatrix(const MtxPalette* palettes, size_t count, const int32_t* addr, float matrix[4][4]);
    void UnwrittenMatrix(const int32_t* addr, float matrix[4][4]) const;
};

void gfx_set_target_ucode(UcodeHandlers ucode);
void gfx_push_current_dir(char* path);
int32_t gfx_check_image_signature(const char* imgData);
const char* gfx_get_shader(int16_t id);
const char* GfxGetOpcodeName(int8_t opcode);

// Boundary fog (sturdy-bassoon#169): under world-unit fog (fog_world), a vertex's fog factor is the larger of
// its depth fog and a ramp by how far its world position lies past the playable area - clear out to b0 world
// units outside it, complete at b1. The area is a list of axis-aligned rectangles {x0, z0, x1, z1} in world
// units (x0 < x1, z0 < z1), the grid tool's playableRects; the distance past it is the least Euclidean
// distance to any of them, 0 inside. Set by the game once per frame (not a display-list command: it is one
// per scene, and no list needs its own); GfxSpVertex and the bake's replay read the same copy. It draws only
// while the RSP is in world-unit fog, so a vanilla fog command switches it off with the band. At most
// FOG_BOUNDARY_MAX_RECTS rectangles (gfx_rendering_api.h).
struct FogBoundary {
    uint32_t count;                         // 0: no boundary term
    float mul;                              // 255 / (b1 - b0)
    float offset;                           // -b0 * mul: the ramp is distance * mul + offset, 0..255
    float rects[FOG_BOUNDARY_MAX_RECTS][4]; // {x0, z0, x1, z1}
};
// The caller applies the cap: past FOG_BOUNDARY_MAX_RECTS it passes the area's bounding box, which never fogs
// playable ground (WorldFog_SetBoundary, sceneTemplate.ts fogBoundaryRects). A count past it here is a caller bug,
// and only the first FOG_BOUNDARY_MAX_RECTS are kept. b1 <= b0 is drawn as b1 = b0 + 1.
void FogBoundarySet(const float (*rects)[4], uint32_t count, float b0, float b1);
void FogBoundaryClear();
const FogBoundary& FogBoundaryNow();
// The distance past the boundary at world (x, z): what GfxSpVertex ramps, and what `fog edge status` reports.
// 0 inside; with no rectangles, 0.
float FogBoundaryDistance(const FogBoundary& boundary, float x, float z);

// Sky-colour fog (sturdy-bassoon#226): fogged pixels blend toward the sky behind them instead of toward the fog
// colour. The sky is a copy of the frame taken just before the rooms draw - a G_COPYFB into framebuffer fb, which
// Play_Draw emits only while it is on - and the pixel shader reads it at its own screen position (DX11 only;
// gfx_rendering_api.h SKY_FOG_*). Only the colour changes: the fog factor, shade alpha and every vertex path are
// untouched. Set by the game when the console changes it (WorldFog_SetSky); mode SKY_FOG_OFF or fb < 0 switches it
// off.
// scope (sturdy-bassoon#230, SKY_FOG_SCOPE_*): ALL recolours every fogged pixel, as #226 merged; EDGE sends only the
// boundary fog term's share of a pixel's fog toward the copy (the edge layer), and every other fog keeps its colour.
void SkyFogSet(int fb, uint32_t mode, uint32_t scope = SKY_FOG_SCOPE_ALL);
struct SkyFogStatus {
    int fb = -1;
    uint32_t mode = 0;      // SKY_FOG_*
    uint64_t runs = 0;      // rendered frames (Interpreter::Run calls)
    uint64_t copies = 0;    // copies into fb that armed it
    uint64_t lastCopyRun = 0;
    SkyFogParams last;      // what the last copy armed: size, origin, horizon line
    uint32_t msaa = 1;
    uint64_t dumps = 0;     // `fog sky dump` requests written
    bool hold = false;      // SkyFogHold
    bool holding = false;   // hold has a copy of its own: the first copy since it went on was taken
    bool lastDumpOk = false;
    bool dumpPending = false;
    // The edge layer (sturdy-bassoon#230), appended.
    uint32_t scope = 0;           // SKY_FOG_SCOPE_*
    uint64_t edgeTris = 0;        // triangles drawn by a FOG_EDGE program in the current rendered frame, interpreted
    uint64_t edgeBakedDraws = 0;  // baked draws replayed by an edge twin in the current rendered frame
    uint64_t lastEdgeTris = 0;    // the same two, for the last finished rendered frame
    uint64_t lastEdgeBakedDraws = 0;
};
const SkyFogStatus& SkyFogNow();
// The DX11 backend counts a baked draw it replayed with an edge twin (sturdy-bassoon#230):
// SkyFogStatus::edgeBakedDraws.
void SkyFogNoteEdgeBakedDraw();
// `fog sky dump` (a debug readback): at the end of the next rendered frame that armed sky fog, write the copy and the
// finished game image (before ImGui), same frame, 8 bits, as <prefix>-copy.ppm and <prefix>-frame.ppm.
void SkyFogRequestDump(const std::string& prefix);
// `fog sky hold` (a measurement aid): while on, a copy into the sky framebuffer after the first is skipped and the
// frame arms with the copy it already has, so captures a moment apart fog toward the same sky (the sky itself drifts).
// Switching it on always takes one fresh copy first, so it never holds one from another scene or window size.
// The horizon line is the held copy's too: for a camera that does not move.
void SkyFogHold(bool hold);

// The sky's colour (sturdy-bassoon#229): depth fog takes the live sky's colour just above the horizon instead of the
// scene's fog colour. At each copy into copyFb (the sky copy, which Play_Draw emits while this or sky fog wants it),
// the backend averages the copy's band loDeg..hiDeg above #226's horizon line across the viewport's width, smooths
// it with time constant tau seconds (0: none), and writes it into the 1x1 framebuffer colourFb. Every fogged pixel
// whose fog colour is sceneFog (lightCtx.fogColor, as Play_SetFog emitted it this tick) then blends toward it; the
// amount is untouched, and so is any fog toward another colour. Off while sky fog's scope is all (#226's per-pixel
// colour wins), under an off-screen G_SETFB target, on a backend without it (SkyColourSupported), and in a frame
// without a copy. Set by the game every tick (WorldFog_SetColour).
struct SkyColourSettings {
    bool on = false;
    int copyFb = -1;
    int colourFb = -1;
    uint8_t sceneFog[3] = {};
    float loDeg = 0.5f;
    float hiDeg = 3.0f;
    float tau = 0.25f;
};
void SkyColourSet(const SkyColourSettings& settings);
// Whether this backend reduces the colour at all (DX11 at feature level 11_0 and up), so the game can draw the haze
// band with it rather than with the fog colour.
bool SkyColourSupported();
// The next reduction starts again from that frame's average, as after a frame without a copy.
void SkyColourSnap();
// A snap that, with nothing of the band on screen, starts from the scene's fog colour rather than holding the last one:
// for a scene load, so a scene whose first frames are letterboxed or look down never starts from another scene's
// colour (sturdy-bassoon#241). Pause, `fog sky hold` and a resize snap without it and keep holding.
void SkyColourReset();
// Debug readbacks: the last reduction read back at the end of the next rendered frame that ran one (status), and
// a log of every reduction's result, one line a rendered frame, through a staging ring that never waits for the GPU
// (path empty stops it). False when the file cannot be opened.
void SkyColourRequestReadout();
bool SkyColourLog(const std::string& path);
struct SkyColourStatus {
    SkyColourSettings settings;
    uint64_t reductions = 0;
    uint64_t lastRun = 0;          // SkyFogStatus::runs of the last reduction
    SkyColourParams last;          // what it ran with
    float lastDt = 0.0f;           // seconds since the one before
    bool live = false;             // the last rendered frame's depth fog took the colour
    SkyColourReadout readout;      // the last readback
    uint64_t readoutRun = 0;
    bool readoutOk = false;
    bool readoutPending = false;
    bool logging = false;
    uint64_t logged = 0;           // lines written since the log started
};
const SkyColourStatus& SkyColourNow();

} // namespace Fast

extern "C" void gfx_texture_cache_clear();
extern "C" void gfx_shader_cache_clear();
extern "C" int gfx_create_framebuffer(uint32_t width, uint32_t height, uint32_t native_width, uint32_t native_height,
                                      uint8_t resize, bool forceFixedAspect = false);