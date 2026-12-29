#pragma once

#include <stdint.h>

#include <unordered_map>
#include <set>
#include <vector>
#include "imconfig.h"

namespace Fast {
struct ShaderProgram;

struct GfxClipParameters {
    bool z_is_from_0_to_1;
    bool invertY;
};

enum FilteringMode { FILTER_THREE_POINT, FILTER_LINEAR, FILTER_NONE };

// Face culling for a baked draw. The interpreter culls per triangle on the CPU, in clip space,
// which a recording cannot do: at record time the vertices are in object space and there is no
// camera to be facing away from. The recorded draw therefore carries the RSP's cull mode and the
// backend asks the rasterizer for it instead - the same decision, one stage later.
enum StaticBakeCull : uint8_t {
    STATIC_BAKE_CULL_NONE = 0,
    STATIC_BAKE_CULL_FRONT,
    STATIC_BAKE_CULL_BACK,
    STATIC_BAKE_CULL_BOTH, // recording-side only: GfxSpTri1 drops these, so the bake is refused
};

// Directional lights the replay shader can light a baked vertex with. OoT binds at most 7
// (Lights_FindSlot), and rooms get two - the environment's dirLight1/2. A frame that has more is
// interpreted instead of replayed (StaticBakeIntercept), so this is a limit on the bake, never on
// the picture.
constexpr int STATIC_BAKE_MAX_DIR_LIGHTS = 7;

// Boundary fog's rectangles (sturdy-bassoon#169; interpreter.h FogBoundary): the most the playable area is
// drawn with, in the interpreter and in the replay shader's cbuffer alike. F2P's 6 x 6 needs 1. The game's
// WorldFog.h and the grid tool's sceneTemplate.ts mirror it; past it the export writes the area's bounding box.
constexpr uint32_t FOG_BOUNDARY_MAX_RECTS = 8;

// Sky-colour fog (sturdy-bassoon#226; interpreter.h SkyFogSet): fogged pixels blend toward the sky copy's texel
// under them instead of the fog colour. Mirror reads the copy as it is, the skybox's mirror below the horizon
// included; clamp reads a pixel below the horizon from just above it, in the same column.
constexpr uint32_t SKY_FOG_OFF = 0;
constexpr uint32_t SKY_FOG_MIRROR = 1;
constexpr uint32_t SKY_FOG_CLAMP = 2;
// The pixel shader's slot for the copy: t0-t1 are the combiner's textures, t2-t3 masks, t4-t5 blends. The HLSL
// template (default.shader.hlsl) hard-codes it and SKY_FOG_CLAMP's 2, beside a comment pointing here.
constexpr uint32_t SKY_FOG_TEXTURE_SLOT = 6;
// Which fog takes the sky (sturdy-bassoon#230): all of it (#226 as merged), or only the boundary fog term's share
// (the edge layer), which a FOG_EDGE program carries to the pixel stage. default.shader.hlsl hard-codes ALL's 0.
constexpr uint32_t SKY_FOG_SCOPE_ALL = 0;
constexpr uint32_t SKY_FOG_SCOPE_EDGE = 1;
// Below this |b| the horizon line is near vertical (the camera rolled a quarter turn) and clamp leaves the pixel
// alone. default.shader.hlsl's SkyFogColor uses the same value.
constexpr float SKY_FOG_HORIZON_EPSILON = 1e-6f;

// What the pixel shader needs to read the copy, from the interpreter at the copy (Interpreter::CopyFrameBuffer).
struct SkyFogParams {
    uint32_t mode = SKY_FOG_OFF;
    int fbId = -1;              // the framebuffer holding the copy
    int32_t origin[2] = {};     // the render-target pixel the copy's texel (0, 0) came from
    int32_t size[2] = {};       // the copy's size in texels
    float horizon[3] = {};      // a, b, c over render-target pixels (x right, y down): a x + b y + c > 0 above it
    uint32_t scope = SKY_FOG_SCOPE_ALL; // sturdy-bassoon#230, appended
    // The sky's colour (sturdy-bassoon#229), appended: the 1x1 framebuffer the reduction writes, and whether depth fog
    // takes it - every fogged pixel whose fog colour is sceneFog (lightCtx.fogColor, 0..255) blends toward it instead.
    int colourFbId = -1;
    uint32_t colourOn = 0;
    float sceneFog[3] = {};
    // The copy texels the sky drew (sturdy-bassoon#241), appended: x0, y0, x1, y1, the 3D viewport cut to the scissor
    // in force at the copy. A letterbox (View_ApplyLetterbox: aiming, cutscenes, talking) scissors its bars out of the
    // skybox, so outside this the copy holds the frame's clear colour, not the sky.
    int32_t drawn[4] = {};
};

// The sky's colour (sturdy-bassoon#229; interpreter.h SkyColourSet): the pixel shader's slot for the 1x1 framebuffer
// holding it, beside the copy's. default.shader.hlsl hard-codes it.
constexpr uint32_t SKY_COLOUR_TEXTURE_SLOT = 7;

// What the reduction reads, from the interpreter at the copy (Interpreter::ArmSkyFog): every copy texel whose centre
// lies loPx..hiPx above the horizon line (perpendicular to it), inside the texels the sky drew, averaged, then smoothed
// toward by k (1 snaps). With no such texel the colour holds; with no colour yet, or after a reset, it is sceneFog.
struct SkyColourParams {
    int copyFbId = -1;
    int colourFbId = -1;
    int32_t origin[2] = {};    // the render-target pixel the copy's texel (0, 0) came from
    int32_t size[2] = {};      // the copy's size in texels
    int32_t viewport[4] = {};  // x0, y0, x1, y1: the copy texels the sky drew (SkyFogParams::drawn)
    float horizon[3] = {};     // as SkyFogParams::horizon
    float loPx = 0.0f;
    float hiPx = 0.0f;
    float k = 1.0f;
    // Forget the history: 1 starts again from this frame, holding the last colour with nothing on screen; 2 (a scene
    // load, SkyColourReset - sturdy-bassoon#241) starts from sceneFog instead when nothing is on screen.
    uint32_t snap = 0;
    float sceneFog[3] = {};    // 0..255
};

// One reduction's result, read back for the console and `fog sky dump` (debug paths only). Colours 0..255.
struct SkyColourReadout {
    uint64_t tag = 0;       // what the caller tagged the snapshot with (SnapshotSkyColour)
    float colour[3] = {};   // what depth fog draws with, before the 8-bit store
    float raw[3] = {};      // this frame's average
    uint32_t samples = 0;   // texels averaged; 0 = held
    float k = 0.0f;         // the smoothing step used
};

// A recorded vertex that was lit under G_LIGHTING carries its raw object-space normal where its
// lit colour would have gone, and this value in position.w to say so. Recorded w is otherwise
// always exactly 1 (the record pass runs under a near-identity matrix), and the replay shader
// rebuilds w from the camera, so the slot is free.
constexpr float STATIC_BAKE_LIT_W = 2.0f;

// Wind in the replay (sturdy-bassoon#209 W1): a recorded w of (1 or STATIC_BAKE_LIT_W) +
// STATIC_BAKE_WIND_W_SCALE x code carries a vertex's wind code (StaticBakeWindCode in
// fast/StaticMeshCache.h: q + 256 x direction, 0-32767; at most 131070, exact in a float), so the lit
// flag is w mod this. A vertex without wind records w = 1 or 2, exactly as before wind existed.
// The wobble (sturdy-bassoon#216 W) rides the same scale with codes from 32768 up
// (STATIC_BAKE_WOBBLE_W_CODE_BASE + (63 - depth) x 256 + phase, at most 49151 with #222's depth; w at
// most 196606, exact in a float): a code below that is wind's, one at or above it the wobble's, so a
// recorded vertex carries one or the other.
constexpr float STATIC_BAKE_WIND_W_SCALE = 4.0f;

// Everything a baked (pre-recorded, object-space) draw needs that used to be folded into the
// vertex payload by the CPU. See fast/StaticMeshCache.h. Laid out to be memcpy'd straight into a
// 16-byte-aligned constant buffer: the HLSL cbuffer in StaticBakePatchSource mirrors it member for
// member, and HLSL packs each float4 (and each array element) on a 16-byte register.
struct StaticBakeUniforms {
    // Camera * projection as the interpreter would have applied it, with the widescreen X
    // adjustment folded in. Row-major, i.e. the same memory order as RSP::MP_matrix, so
    // clip = mul(float4(objectPos, 1), mvp) in HLSL.
    float mvp[4][4];
    float fogColor[4];
    float fogMul;          // RSP fog_mul, as G_MW_FOG left it
    float fogOffset;       // RSP fog_offset
    uint32_t numDirLights; // RSP current_num_lights - 1 (the last light is the ambient one)
    float smoothShade;     // 1 for a smooth-shade list (StaticBakeSetSmoothShade, sturdy-bassoon#360), else 0
    // The light state GfxSpVertex would have lit a vertex with, in the same units it uses:
    // colours are the lights' 0..255 bytes, and each direction is CalculateNormalDir's output - the
    // light's direction in the display list's object space, normalised. Only xyz / rgb are read.
    float ambient[4];
    float lightDir[STATIC_BAKE_MAX_DIR_LIGHTS][4];
    float lightColor[STATIC_BAKE_MAX_DIR_LIGHTS][4];
    // World-unit fog (sturdy-bassoon#167), from the RSP state G_FOG_WORLD left: x fog_world_mul, y
    // fog_world_offset (the factor is clip w * x + y, 0..255), z 1 in world mode and 0 for vanilla, w 0.
    // Boundary fog's uniforms (sturdy-bassoon#169 stage 2) go after this one.
    float fogWorld[4];
    // Boundary fog (sturdy-bassoon#169; interpreter.h FogBoundary), filled only while fogWorld.z is 1: x the
    // ramp's mul, y its offset (the ramp is distance * x + y, 0..255), z the rectangle count (0: no term), w 0.
    float fogEdge[4];
    // The modelview's world-x and world-z columns, so the term reads the world position under any modelview:
    // world x = dot(float4(objectPos, 1), fogEdgeModel[0]), world z with [1]. Room lists run under the identity.
    float fogEdgeModel[2][4];
    // The playable area's rectangles, {x0, z0, x1, z1} in world units; the first fogEdge.z are read.
    float fogEdgeRects[FOG_BOUNDARY_MAX_RECTS][4];
};
static_assert(sizeof(StaticBakeUniforms) % 16 == 0, "StaticBakeCB is a whole number of float4 registers");

// What moves in a baked draw: the second constant buffer on the replay's vertex stage
// (sturdy-bassoon#187 A1, laid out by #208's record, section 7, so wind lands here as two filled
// registers rather than a rework). Separate from StaticBakeUniforms because it changes at a different
// rate: those are per list entry, the offset is per draw. Each buffer is re-sent only when its own
// contents change, so in a frame with no scrolling draw this one is not re-sent at all (it holds
// zeros), and where scrolling and still draws alternate it is re-sent at each change between them.
// Mirrored member for member by the HLSL cbuffer StaticBakeAnimCB in StaticBakePatchSource.
struct StaticBakeAnimUniforms {
    // Per draw. xy: the offset added to TEXEL0's texture coordinate, frac(rate x clock), in texture
    // widths and heights. zw: TEXEL1's (#231, the second layer of a two-layer material); 0 where it holds still.
    float uvOffset[4];
    // Per list entry, wind in the replay (#209 W1; StaticBakeWindVectors). windK: xyz the wave vector
    // in the list's own space, w the phase now. windB: xyz the bend at weight 1 along the wind in the
    // list's own space, w the ripple. 0 for a list with no weighted vertex, or with the amplitude 0,
    // which bends nothing and keeps such a list's buffer exactly what it was before wind.
    float windK[4];
    float windB[4];
    // Per list entry, the wobble (#216 W; StaticBakeWobbleNow): x the cycle now, frac(speed x clock); y the
    // strength; zw 0. 0 for a list with no wobble vertex, or with the strength 0, which fades nothing and
    // keeps such a list's buffer exactly what it was before the wobble.
    float wobble[4];
};
static_assert(sizeof(StaticBakeAnimUniforms) == 64, "StaticBakeAnimCB is four float4 registers");

// Texture slots a baked draw can bind: TEXEL0 and TEXEL1. The HD mask and blend slots behind them
// (SHADER_FIRST_MASK_TEXTURE on) are refused at record time, so a baked draw never needs them.
constexpr int STATIC_BAKE_TEXTURE_SLOTS = 2;

// One replayed draw, as the backend needs it. Everything that is per draw rather than per room
// travels in here; the per-room camera, fog and lights are StaticBakeUniforms.
struct StaticBakeDraw {
    uint32_t bufferId; // CreateStaticBuffer's handle for the room
    size_t byteOffset; // where this draw's vertices start in that buffer
    size_t numTris;
    ShaderProgram* prg; // the interpreted program; the backend binds its transform-enabled twin
    uint8_t shadeMask;  // colour inputs that are SHADE, which the twin lights
    uint8_t cullMode;   // StaticBakeCull
    bool zmodeDecal;
    // HoldStaticTexture handles, one per slot the program samples, taken when the draw was recorded.
    // 0 binds no texture to that slot.
    uint32_t textures[STATIC_BAKE_TEXTURE_SLOTS];
};

// A skinned replay (sturdy-bassoon#335; the ADR "limb NPCs are skinned on the GPU", 2026-12-10): what the draws
// after SetStaticBakeSkin read. A recorded vertex of a skinned list carries its slot in w (lit flag + 4 x slot,
// where a room's vertex carries a wind code), in the slot's own space; the twin's vertex stage builds the slot's
// matrix,
//     lerp(prev[slot], now[slot], t) * base
// as Interpreter::PaletteMatrix does, and transforms, lights and fogs the vertex under it. The uniforms' mvp is
// then the projection alone and its light directions are the lights' own (dir / 127), not CalculateNormalDir's.
//
// THE POSES are uploaded once a palette set (UploadStaticBakeSkinPoses: every NPC's, about twice a tick), three float4
// rows a slot, and a draw names its own by row: prev's first row and now's. Per draw only this block is sent.
// The slot rides in w as a float, exact far past the recorder's 16-bit slot, which is the cap.
constexpr int STATIC_BAKE_SKIN_MAX_SLOTS = 65535;
struct StaticBakeSkin {
    float base[4][4]; // MtxPalette's base
    float t;          // 0 = prev, 1 = now
    uint32_t prevRow; // the previous pose's first row in the uploaded poses
    uint32_t nowRow;  // this tick's
    uint32_t pad;
};
static_assert(sizeof(StaticBakeSkin) == 80, "StaticBakeSkinCB is five float4 registers");

// A hash function used to hash a: pair<float, float>
struct hash_pair_ff {
    size_t operator()(const std::pair<float, float>& p) const {
        const auto hash1 = std::hash<float>{}(p.first);
        const auto hash2 = std::hash<float>{}(p.second);

        // If hash1 == hash2, their XOR is zero.
        return (hash1 != hash2) ? hash1 ^ hash2 : hash1;
    }
};

class GfxRenderingAPI {
  public:
    virtual ~GfxRenderingAPI() = default;
    virtual const char* GetName() = 0;
    virtual int GetMaxTextureSize() = 0;
    virtual GfxClipParameters GetClipParameters() = 0;
    virtual void UnloadShader(ShaderProgram* oldPrg) = 0;
    virtual void LoadShader(ShaderProgram* newPrg) = 0;
    virtual void ClearShaderCache() = 0;
    virtual ShaderProgram* CreateAndLoadNewShader(uint64_t shaderId0, uint64_t shaderId1) = 0;
    virtual ShaderProgram* LookupShader(uint64_t shaderId0, uint64_t shaderId1) = 0;
    virtual void ShaderGetInfo(ShaderProgram* prg, uint8_t* numInputs, bool usedTextures[2]) = 0;
    virtual uint32_t NewTexture() = 0;
    virtual void SelectTexture(int tile, uint32_t textureId) = 0;
    virtual void UploadTexture(const uint8_t* rgba32Buf, uint32_t width, uint32_t height) = 0;
    virtual void SetSamplerParameters(int sampler, bool linear_filter, uint32_t cms, uint32_t cmt) = 0;
    virtual void SetDepthTestAndMask(bool depth_test, bool z_upd) = 0;
    virtual void SetZmodeDecal(bool decal) = 0;
    virtual void SetViewport(int x, int y, int width, int height) = 0;
    virtual void SetScissor(int x, int y, int width, int height) = 0;
    virtual void SetUseAlpha(bool useAlpha) = 0;
    virtual void DrawTriangles(float buf_vbo[], size_t buf_vbo_len, size_t buf_vbo_num_tris) = 0;
    virtual void Init() = 0;
    virtual void OnResize() = 0;
    virtual void StartFrame() = 0;
    virtual void EndFrame() = 0;
    virtual void FinishRender() = 0;
    virtual int CreateFramebuffer() = 0;
    virtual void UpdateFramebufferParameters(int fb_id, uint32_t width, uint32_t height, uint32_t msaa_level,
                                             bool opengl_invertY, bool render_target, bool has_depth_buffer,
                                             bool can_extract_depth) = 0;
    virtual void StartDrawToFramebuffer(int fbId, float noiseScale) = 0;
    virtual void CopyFramebuffer(int fbDstId, int fbSrcId, int srcX0, int srcY0, int srcX1, int srcY1, int dstX0,
                                 int dstY0, int dstX1, int dstY1) = 0;
    virtual void ClearFramebuffer(bool color, bool depth) = 0;
    virtual void ClearDepthRegion(int x, int y, int w, int h) {
        // Default: full depth clear. Backends that support scissored depth clears
        // (e.g. OpenGL) should override for a more precise partial clear.
        ClearFramebuffer(false, true);
    }
    virtual void ReadFramebufferToCPU(int fbId, uint32_t width, uint32_t height, uint16_t* rgba16Buf) = 0;
    virtual void ResolveMSAAColorBuffer(int fbIdTarger, int fbIdSrc) = 0;
    // The depth at each coordinate, in framebuffer pixels: waits for the GPU to finish everything queued first.
    virtual std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>
    GetPixelDepth(int fb_id, const std::set<std::pair<float, float>>& coordinates) = 0;
    // The late readback (gLateDepthReadback, below), where SupportsLateDepthReadback(): issues a read of `coordinates`
    // without waiting for it, and collects the read issued before it if the GPU has finished that one. Returns true
    // when it collected, with the values in `collected` keyed by the coordinates that read was issued for. `issued`
    // says whether this call's read went out: it does not while the earlier one is still on the GPU, whose buffer
    // it would reuse. Only one read is ever in flight, so a collected read is always the one last issued.
    // `issued` and `collected` are references (`&`): the function writes the caller's own variables, its two
    // results beside the returned bool.
    virtual bool SupportsLateDepthReadback() const {
        return false;
    }
    virtual bool GetPixelDepthLate(int fb_id, const std::set<std::pair<float, float>>& coordinates, bool& issued,
                                   std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>& collected) {
        issued = false;
        return false;
    }
    virtual void* GetFramebufferTextureId(int fbId) = 0;
    virtual void SelectTextureFb(int fbId) = 0;
    virtual void DeleteTexture(uint32_t texId) = 0;
    virtual void SetTextureFilter(FilteringMode mode) = 0;
    virtual FilteringMode GetTextureFilter() = 0;
    virtual void SetSrgbMode() = 0;
    virtual ImTextureID GetTextureById(int id) = 0;
    virtual void SetCurrentPrimDepth(float depth) = 0;

    // ---- Static-geometry bake (sturdy-bassoon#40). ----
    // Defaults are no-ops so a backend that has not implemented the path still compiles and
    // simply never bakes: StaticBakeIntercept refuses to record when SupportsStaticBake() is
    // false, and every display list stays interpreted. DX11 is the only implementation today.
    virtual bool SupportsStaticBake() {
        return false;
    }
    // Upload an immutable vertex buffer. Returns 0 on failure; ids are otherwise opaque.
    virtual uint32_t CreateStaticBuffer(const void* data, size_t sizeBytes) {
        return 0;
    }
    virtual void DeleteStaticBuffer(uint32_t bufferId) {
    }
    // Build (or find) the transform-enabled twin of an already-created shader program. Returning
    // false rejects the bake rather than drawing something wrong. shadeMask has bit j set when the
    // program's colour input j is SHADE: the twin lights those inputs from the recorded normal.
    // The program alone cannot say which input that is (inputs are numbered by first use in the
    // combiner), so the same program can need more than one twin.
    virtual bool PrepareStaticShader(struct ShaderProgram* prg, uint8_t shadeMask) {
        return false;
    }
    // Floats per vertex the given program's input layout expects - used to cross-check the stride
    // the recording actually produced before anything is drawn with it.
    virtual uint8_t GetShaderNumFloats(struct ShaderProgram* prg) {
        return 0;
    }
    // Take a reference to the texture and sampler bound to `slot` right now, for a baked draw to
    // bind on replay. The reference is to the GPU objects themselves, not to a texture-cache id, so
    // nothing the cache does afterwards - an eviction, an id handed to another texture, a full clear -
    // can change what the baked draw samples. Holding the same objects twice returns the same handle
    // with one more reference, so two handles compare equal exactly when they bind the same texture
    // with the same sampler and the same filter flag. 0 means nothing is bound.
    virtual uint32_t HoldStaticTexture(int slot) {
        return 0;
    }
    virtual void ReleaseStaticTexture(uint32_t handle) {
    }
    // One replayed draw. The caller has already applied depth/decal/prim-depth state through the
    // normal setters; this binds the persistent buffer, the transform-enabled shader, the draw's
    // held textures and both uniform blocks, draws, and leaves the backend's "currently bound" memo
    // true (or invalidated) so the next interpreted draw rebinds whatever it needs.
    virtual void DrawStaticTriangles(const StaticBakeDraw& draw, const StaticBakeUniforms& uniforms,
                                     const StaticBakeAnimUniforms& anim) {
    }

    // The palette for the baked draws that follow (sturdy-bassoon#335, StaticBakeSkin), or null for plain ones.
    // The pointer is read at the next PrepareStaticShader and DrawStaticTriangles, so it outlives them.
    virtual void SetStaticBakeSkin(const StaticBakeSkin* skin) {
    }
    // The poses those draws index (StaticBakeSkin's rows): `rows` float4s. False when they could not be sent, and
    // the caller draws the skinned lists interpreted.
    virtual bool UploadStaticBakeSkinPoses(const float* data, size_t rows) {
        return false;
    }

    // ---- Mipmaps for the host's own textures (sturdy-bassoon#146, fast/TextureMips.h). ----
    // Set by the interpreter around one texture import: the next UploadTexture should build a mip
    // chain. A backend that ignores it (every one but DX11 today) uploads one level, as before.
    virtual void SetNextUploadMipmaps(bool mipmaps) {
    }
    // How the shader picks a mipmapped texture's level: fast/TextureMips.h TextureMipsLodMode, and a
    // bias added to it. Takes effect from the next draw.
    virtual void SetMipLod(int mode, float bias) {
    }

    // ---- Sky-colour fog (sturdy-bassoon#226). ----
    // Arms (mode != SKY_FOG_OFF) or disarms the sky copy for the pixel shader's fog colour, from the next draw.
    // The interpreter calls it only on a change. A backend that ignores it, every one but DX11, fogs as before.
    virtual void SetSkyFog(const SkyFogParams& params) {
    }
    // Whether SetSkyFog draws anything here (sturdy-bassoon#230): the interpreter only draws a FOG_EDGE program, with
    // its extra vertex float, on a backend whose shaders read it.
    virtual bool SupportsSkyFog() {
        return false;
    }
    // ---- The sky's colour (sturdy-bassoon#229). ----
    // Whether ReduceSkyColour writes anything here. A backend without it leaves colourOn's fog on the fog colour.
    virtual bool SupportsSkyColour() {
        return false;
    }
    // Averages the copy's band above the horizon on the GPU and writes the smoothed colour into params.colourFbId,
    // once per copy, before anything drawn after the copy reads it.
    virtual void ReduceSkyColour(const SkyColourParams& params) {
    }
    // Debug readbacks of the last reduction: Snapshot queues one tagged copy of it, and Poll returns the oldest that
    // is ready without waiting for the GPU (false when none is); Read waits for it.
    virtual void SnapshotSkyColour(uint64_t tag) {
    }
    virtual bool PollSkyColour(SkyColourReadout& out) {
        return false;
    }
    virtual bool ReadSkyColour(SkyColourReadout& out) {
        return false;
    }
    // Reads a framebuffer's pixels as 8-bit RGBA (a debug readback for `fog sky dump`, sturdy-bassoon#226): the
    // rectangle x, y (top-left origin) by w x h, resolving MSAA first. False where unsupported or out of bounds.
    virtual bool ReadFramebufferRGBA8(int fbId, int x, int y, int w, int h, std::vector<uint8_t>& out) {
        return false;
    }
    // Uploads that really built more than one level: a texture that is not a power of two gets one
    // level even when asked, and so does every texture on a backend that ignores the request.
    uint64_t MippedUploads() const {
        return mMippedUploads;
    }
    // Levels the most recent UploadTexture built (1 = no chain), for the host's per-texture status
    // (sturdy-bassoon#171). Set only by a backend that counts its uploads, like TexturesUploaded.
    uint32_t LastUploadLevels() const {
        return mLastUploadLevels;
    }

    // Textures the backend has actually created through UploadTexture. The static bake compares it
    // across a texture-cache miss to tell an import that uploaded from one that returned early and
    // left the id holding its previous occupant's picture. Only backends that bake count.
    uint64_t TexturesUploaded() const {
        return mTexturesUploaded;
    }

  protected:
    uint64_t mTexturesUploaded = 0;
    uint64_t mMippedUploads = 0;
    uint32_t mLastUploadLevels = 0;
    int8_t mCurrentDepthTest = 0;
    int8_t mCurrentDepthMask = 0;
    int8_t mCurrentZmodeDecal = 0;
    int8_t mLastDepthTest = -1;
    int8_t mLastDepthMask = -1;
    int8_t mLastZmodeDecal = -1;
    bool mSrgbMode = false;
    float mCurrentPrimDepth = 0.0f;
    bool mPrimDepthDirty = true;
};

// The late depth readback. On (the default) and on a backend that supports it, Interpreter::GetPixelDepth does not
// wait for the GPU: each call issues its read and answers from the one the previous call issued, so a host that
// reads once a game tick sees depth one tick older. Off, it waits for this call's own read. DX11 supports it;
// OpenGL and Metal always read synchronously and ignore it.
//
// Why: the synchronous read blocks until the GPU has finished everything queued before it, which costs
// 0.1-0.7 ms of CPU a tick on a busy GPU (sturdy-bassoon#346).
// A plain bool rather than an atomic: the host's game loop, its console and the renderer share one thread.
extern bool gLateDepthReadback;
} // namespace Fast
