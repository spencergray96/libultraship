#pragma once

#if defined(ENABLE_DX11) || defined(ENABLE_DX12)

#ifdef __cplusplus
#include "../interpreter.h"
#include <cstdint>
#include <string>
#include <tuple>
#include "gfx_rendering_api.h"
#include "d3d11.h"
#include "d3dcompiler.h"

namespace Fast {

struct PerFrameCB {
    uint32_t noise_frame;
    float noise_scale;
    uint32_t padding[2]; // constant buffers must be multiples of 16 bytes in size
    // Sky-colour fog (sturdy-bassoon#226; SkyFogParams), appended. The HLSL cbuffer in default.shader.hlsl has the
    // same layout (padding is its per_frame_pad; sky_padding only rounds the size up): sky_origin and sky_size share
    // one 16-byte register, sky_horizon has its own.
    int32_t sky_origin[2] = {};
    int32_t sky_size[2] = {};
    float sky_horizon[4] = {}; // a, b, c, unused
    uint32_t sky_fog_mode = 0; // SKY_FOG_OFF until the interpreter arms it
    uint32_t sky_fog_scope = 0; // SKY_FOG_SCOPE_*, appended in sky_padding's first word (sturdy-bassoon#230)
    // The sky's colour (sturdy-bassoon#229), appended: sky_colour_mode in sky_padding's first word, then a register
    // of its own for the scene's fog colour (0..1, w unused) that the pixel shader matches a draw's fog colour against.
    uint32_t sky_colour_mode = 0;
    uint32_t sky_padding = 0;
    float sky_scene_fog[4] = {};
    // The copy texels the sky drew (sturdy-bassoon#241; SkyFogParams::drawn), appended in a register of its own.
    int32_t sky_drawn[4] = {};
};
static_assert(sizeof(PerFrameCB) == 96, "PerFrameCB must match the HLSL cbuffer's 16-byte registers");

struct PerDrawCB {
    struct Texture {
        uint32_t width;
        uint32_t height;
        uint32_t linear_filtering;
        // Levels in the bound view (sturdy-bassoon#146): 1 for every texture but the host's own
        // mipmapped ones, and the three-point shader keeps its original path at 1. Was padding.
        uint32_t mip_levels;
        // How the shader picks a mipmapped texture's level (fast/TextureMips.h). The same for every
        // texture; per slot because this is the buffer the shader already reads per texture.
        float lod_bias;
        uint32_t lod_mode;
        uint32_t padding[2];
    } mTextures[SHADER_MAX_TEXTURES];
};

struct PerPrimDepthCB {
    float prim_depth;
    float _pad[3]; // 16-byte CB alignment
};

// Vertex-stage constant buffer for baked draws (fast/StaticMeshCache.h). Bound at b3 because
// b0-b2 are already spoken for by the pixel-stage buffers above, and HLSL will not accept two
// cbuffers on the same register in one translation unit even when different entry points use
// them. Nothing but the baked vertex shader ever reads it.
constexpr uint32_t STATIC_BAKE_CB_SLOT = 3;
// The baked draws' second vertex-stage buffer, StaticBakeAnimUniforms (sturdy-bassoon#187 A1): the
// next register, so one VSSetConstantBuffers call binds both.
constexpr uint32_t STATIC_BAKE_ANIM_CB_SLOT = STATIC_BAKE_CB_SLOT + 1;
// A skinned list (sturdy-bassoon#335), vertex stage only: StaticBakeSkinCB (the base, t and the rows), and the
// poses as a buffer of float4s in texture slot STATIC_BAKE_SKIN_POSE_SLOT, which no pixel stage reads.
constexpr uint32_t STATIC_BAKE_SKIN_CB_SLOT = STATIC_BAKE_CB_SLOT + 2;
constexpr uint32_t STATIC_BAKE_SKIN_POSE_SLOT = 8;

struct Coord {
    int x, y;
};

struct TextureData {
    Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> resource_view;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> sampler_state;
    uint32_t width;
    uint32_t height;
    bool linear_filtering;
    uint32_t mip_levels = 1; // sturdy-bassoon#146
};

struct FramebufferDX11 {
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> render_target_view;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilView> depth_stencil_view;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> depth_stencil_srv;
    uint32_t texture_id;
    bool has_depth_buffer;
    uint32_t msaa_level;
};

struct ShaderProgramD3D11 {
    Microsoft::WRL::ComPtr<ID3D11VertexShader> vertex_shader;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> pixel_shader;
    Microsoft::WRL::ComPtr<ID3D11InputLayout> input_layout;
    Microsoft::WRL::ComPtr<ID3D11BlendState> blend_state;

    uint64_t shader_id0;
    uint64_t shader_id1;
    uint8_t numInputs;
    uint8_t numFloats;
    bool usedTextures[SHADER_MAX_TEXTURES];
    // Whether the pixel stage was generated with three-point filtering, which is what makes it read
    // PerDrawCB. Fixed at creation from the filter mode then in force; a later SetTextureFilter
    // does not rebuild programs, so the mode now and the program can disagree.
    bool threePointFiltering;
};

// A texture a baked draw holds (HoldStaticTexture): the GPU objects, and the three-point filter's
// inputs copied from the texture-cache slot at the moment of the hold.
struct StaticTextureHoldDX11 {
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> view;
    Microsoft::WRL::ComPtr<ID3D11SamplerState> sampler;
    uint32_t width;
    uint32_t height;
    bool linearFiltering;
    uint32_t mipLevels; // a property of the view, so not part of the dedup key
    uint32_t refs;      // 0 = a free slot
};

class GfxWindowBackendDXGI;

class GfxRenderingAPIDX11 final : public GfxRenderingAPI {
  public:
    GfxRenderingAPIDX11() = default;
    ~GfxRenderingAPIDX11() override;
    GfxRenderingAPIDX11(GfxWindowBackendDXGI* backend);
    const char* GetName() override;
    int GetMaxTextureSize() override;
    GfxClipParameters GetClipParameters() override;
    void UnloadShader(struct ShaderProgram* oldPrg) override;
    void LoadShader(struct ShaderProgram* newPrg) override;
    struct ShaderProgram* CreateAndLoadNewShader(uint64_t shaderId0, uint64_t shaderId1) override;
    struct ShaderProgram* LookupShader(uint64_t shaderId0, uint64_t shaderId1) override;
    void ShaderGetInfo(struct ShaderProgram* prg, uint8_t* numInputs, bool usedTextures[2]) override;
    void ClearShaderCache() override;
    uint32_t NewTexture() override;
    void SelectTexture(int tile, uint32_t textureId) override;
    void UploadTexture(const uint8_t* rgba32Buf, uint32_t width, uint32_t height) override;
    void SetNextUploadMipmaps(bool mipmaps) override;
    void SetMipLod(int mode, float bias) override;
    void SetSamplerParameters(int sampler, bool linear_filter, uint32_t cms, uint32_t cmt) override;
    void SetDepthTestAndMask(bool depth_test, bool z_upd) override;
    void SetCurrentPrimDepth(float depth) override;
    void SetZmodeDecal(bool decal) override;
    void SetViewport(int x, int y, int width, int height) override;
    void SetScissor(int x, int y, int width, int height) override;
    void SetUseAlpha(bool useAlpha) override;
    void DrawTriangles(float buf_vbo[], size_t buf_vbo_len, size_t buf_vbo_num_tris) override;
    void Init() override;
    void OnResize() override;
    void StartFrame() override;
    void EndFrame() override;
    void FinishRender() override;
    int CreateFramebuffer() override;
    void UpdateFramebufferParameters(int fb_id, uint32_t width, uint32_t height, uint32_t msaa_level,
                                     bool opengl_invertY, bool render_target, bool has_depth_buffer,
                                     bool can_extract_depth) override;
    void StartDrawToFramebuffer(int fbId, float noiseScale) override;
    void CopyFramebuffer(int fbDstId, int fbSrcId, int srcX0, int srcY0, int srcX1, int srcY1, int dstX0, int dstY0,
                         int dstX1, int dstY1) override;
    void ClearFramebuffer(bool color, bool depth) override;
    void ReadFramebufferToCPU(int fbId, uint32_t width, uint32_t height, uint16_t* rgba16Buf) override;
    bool ReadFramebufferRGBA8(int fbId, int x, int y, int w, int h, std::vector<uint8_t>& out) override;
    void SetSkyFog(const SkyFogParams& params) override;
    bool SupportsSkyFog() override;
    bool SupportsSkyColour() override;
    void ReduceSkyColour(const SkyColourParams& params) override;
    void SnapshotSkyColour(uint64_t tag) override;
    bool PollSkyColour(SkyColourReadout& out) override;
    bool ReadSkyColour(SkyColourReadout& out) override;
    void ResolveMSAAColorBuffer(int fbIdTarger, int fbIdSrc) override;
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>
    GetPixelDepth(int fb_id, const std::set<std::pair<float, float>>& coordinates) override;
    bool SupportsLateDepthReadback() const override {
        return true;
    }
    bool GetPixelDepthLate(int fb_id, const std::set<std::pair<float, float>>& coordinates, bool& issued,
                           std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>& collected) override;
    void* GetFramebufferTextureId(int fbId) override;
    void SelectTextureFb(int fbId) override;
    void DeleteTexture(uint32_t texId) override;
    void SetTextureFilter(FilteringMode mode) override;
    FilteringMode GetTextureFilter() override;
    void SetSrgbMode() override;
    ImTextureID GetTextureById(int id) override;

    bool SupportsStaticBake() override;
    uint32_t CreateStaticBuffer(const void* data, size_t sizeBytes) override;
    void DeleteStaticBuffer(uint32_t bufferId) override;
    bool PrepareStaticShader(struct ShaderProgram* prg, uint8_t shadeMask) override;
    uint8_t GetShaderNumFloats(struct ShaderProgram* prg) override;
    uint32_t HoldStaticTexture(int slot) override;
    void ReleaseStaticTexture(uint32_t handle) override;
    void DrawStaticTriangles(const StaticBakeDraw& draw, const StaticBakeUniforms& uniforms,
                             const StaticBakeAnimUniforms& anim) override;
    void SetStaticBakeSkin(const StaticBakeSkin* skin) override;
    bool UploadStaticBakeSkinPoses(const float* data, size_t rows) override;

    PFN_D3D11_CREATE_DEVICE mDX11CreateDevice;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> mContext;
    Microsoft::WRL::ComPtr<ID3D11Device> mDevice;
    GfxWindowBackendDXGI* mWindowBackend = nullptr;
    D3D_FEATURE_LEVEL mFeatureLevel;

  private:
    void CreateDepthStencilObjects(uint32_t width, uint32_t height, uint32_t msaa_count, ID3D11DepthStencilView** view,
                                   ID3D11ShaderResourceView** srv);
    // Shared by the interpreted and baked shader paths: compile one generated HLSL source into a
    // ShaderProgramD3D11 (vertex + pixel shader, input layout, blend state).
    void BuildShaderProgram(struct ShaderProgramD3D11* prg, const std::string& source, const CCFeatures& cc_features,
                            uint64_t shader_id0, uint64_t shader_id1, size_t numFloats);
    // Depth-stencil and rasterizer state, applied lazily from mCurrent*/mLast*. Factored out of
    // DrawTriangles so a baked draw goes through exactly the same state transitions.
    void ApplyDepthAndRasterState();
    // Build the rasterizer description the interpreted path uses, for a given decal mode.
    D3D11_RASTERIZER_DESC MakeRasterizerDesc(bool zmodeDecal);
    // Bind a rasterizer that culls the way the RSP asked, for one baked draw. Invalidates the
    // interpreted path's rasterizer memo so it rebinds its own (cull-none) state afterwards.
    void ApplyStaticRasterState(uint8_t cullMode, bool zmodeDecal);
    // Upload PerDrawCB / PerPrimDepthCB when what the GPU holds is not what the pixel stage should
    // read. Shared by both draw paths, so each sees the other's uploads.
    void UploadPerDrawCb();
    void ApplyPrimDepthCb();
    // Bind a baked draw's held textures, samplers and three-point inputs for the twin's used slots.
    void BindStaticTextures(const StaticBakeDraw& draw, const struct ShaderProgramD3D11* variant);
    // One of the baked draws' vertex-stage constant buffers: create it on first use, and re-send it
    // only when `data` differs from `shadow`, what it last received. False when it could not be
    // created or mapped, and the caller skips the draw rather than draw with stale constants.
    bool UploadStaticBakeCb(Microsoft::WRL::ComPtr<ID3D11Buffer>& cb, void* shadow, bool& valid, const void* data,
                            UINT size);
    // The transform-enabled twin of a program, compiled on first use, lighting the colour inputs
    // in shadeMask. Null if shadeMask names an input the program lacks, if the generated HLSL did
    // not carry the markers the patch needs (see StaticBakePatchSource), or if it did not compile.
    // edgeTwin (sturdy-bassoon#230): the edge twin, whose vertex stage also outputs the boundary fog term to the edge
    // layer's pixel stage, from the same recorded stream.
    struct ShaderProgramD3D11* LookupOrCreateStaticShader(struct ShaderProgramD3D11* base, uint8_t shadeMask,
                                                          bool edgeTwin = false, bool skinned = false,
                                                          bool smoothShade = false);

    HMODULE mDX11Module;

    HMODULE mCompilerModule;
    pD3DCompile mD3dCompile;

    uint32_t mMsaaNumQualityLevels[D3D11_MAX_MULTISAMPLE_SAMPLE_COUNT];

    Microsoft::WRL::ComPtr<ID3D11RasterizerState> mRasterizerState;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilState> mDepthStencilState;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mVertexBuffer;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mPerFrameCb;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mPerDrawCb;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mPerPrimDepthCb;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mCoordBuffer;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> mCoordBufferSrv;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mDepthValueOutputBuffer;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mDepthValueOutputBufferCopy;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> mDepthValueOutputUav;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> mComputeShader;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> mComputeShaderMsaa;
    Microsoft::WRL::ComPtr<ID3DBlob> mComputeShaderMsaaBlob;
    size_t mCoordBufferSize;

    // The late depth readback (GetPixelDepthLate). While mLateDepthInFlight, mDepthValueOutputBufferCopy holds a read
    // the GPU may not have finished, issued for mLateDepthIssued (in buffer order).
    void IssueDepthRead(int fb_id, const std::set<std::pair<float, float>>& coordinates);
    bool mLateDepthInFlight = false;
    std::vector<std::pair<float, float>> mLateDepthIssued;

    // The sky's colour (sturdy-bassoon#229; ReduceSkyColour). Built on the first SupportsSkyColour, feature level 11_0
    // and up: two compute passes (the band's columns into per-group partials, then those into the colour), the float
    // state they smooth in, a 1x1 UAV texture copied into the colour framebuffer, and a staging ring for the debug
    // readbacks. Unused until the game asks for the colour.
    bool CreateSkyColourObjects();
    enum class SkyColourObjects { NotTried, Ready, Failed };
    SkyColourObjects mSkyColourState = SkyColourObjects::NotTried;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> mSkyColourColumnsCs;
    Microsoft::WRL::ComPtr<ID3D11ComputeShader> mSkyColourResolveCs;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mSkyColourCb;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mSkyColourPartials;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> mSkyColourPartialsUav;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mSkyColourStateBuf;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> mSkyColourStateUav;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> mSkyColourTexel;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> mSkyColourTexelUav;
    static constexpr int kSkyColourRing = 4;
    static constexpr int kSkyColourMaxGroups = 256; // pass 1's groups of 64 columns: 16,384 columns, then they stride
    // The most rows one column reads: a camera rolled near a quarter turn stretches the band down the column.
    static constexpr int kSkyColourMaxRows = 1024;
    static constexpr int kSkyColourStateFloat4s = 4;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mSkyColourStaging[kSkyColourRing];
    uint64_t mSkyColourStagingTag[kSkyColourRing] = {};
    Microsoft::WRL::ComPtr<ID3D11Buffer> mSkyColourReadStaging; // ReadSkyColour's, outside the ring
    int mSkyColourRingHead = 0;  // the next slot Snapshot writes
    int mSkyColourRingCount = 0; // snapshots queued and not yet polled

#if DEBUG_D3D
    Microsoft::WRL::ComPtr<ID3D11Debug> debug;
#endif

    PerFrameCB mPerFrameCbData;
    // The three-point inputs of the textures bound right now, slot by slot. Both draw paths write the
    // slots they bind, so it always describes what is bound, whichever path bound it.
    PerDrawCB mPerDrawCbData;
    // What mPerDrawCb holds on the GPU, so an upload is skipped when nothing changed.
    PerDrawCB mPerDrawCbGpu = {};
    bool mPerDrawCbGpuValid = false;
    PerPrimDepthCB mPerPrimDepthCbData;

    std::map<std::pair<uint64_t, uint32_t>, struct ShaderProgramD3D11> mShaderProgramPool;
    // Transform-enabled twins, keyed as above plus the shade mask they light. A separate pool so
    // LookupShader() can never hand the interpreter a baked program by accident. std::map nodes are
    // address-stable, which is what lets StaticMeshCache hold raw ShaderProgram* across further
    // insertions.
    // Keyed by the edge twin flag too (sturdy-bassoon#230).
    // And by the skinned flag (sturdy-bassoon#331): a skinned list's twin reads a palette.
    // And by the smooth-shade flag, last (sturdy-bassoon#360): a rocking boat's twin dithers its light.
    std::map<std::tuple<uint64_t, uint32_t, uint8_t, bool, bool, bool>, struct ShaderProgramD3D11> mStaticShaderPool;
    // The palette the next baked draws read (SetStaticBakeSkin), its block and what the block holds; and the
    // poses (UploadStaticBakeSkinPoses), a dynamic buffer of float4s that grows to the largest set sent.
    const StaticBakeSkin* mStaticSkin = nullptr;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mStaticSkinCb;
    StaticBakeSkin mStaticSkinCbData = {};
    bool mStaticSkinCbValid = false;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mStaticSkinPoses;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> mStaticSkinPosesSrv;
    size_t mStaticSkinPoseRows = 0;
    // Persistent vertex buffers for baked meshes. Index 0 is never handed out (0 means failure).
    std::vector<Microsoft::WRL::ComPtr<ID3D11Buffer>> mStaticBuffers;
    Microsoft::WRL::ComPtr<ID3D11Buffer> mStaticBakeCb;
    // What mStaticBakeCb holds. Every draw of a replayed room passes the same uniforms, so this
    // turns a map-and-upload per draw into one per room.
    StaticBakeUniforms mStaticBakeCbData = {};
    bool mStaticBakeCbValid = false;
    // The second one, StaticBakeAnimUniforms (sturdy-bassoon#187 A1), and what it holds. It changes
    // only at a scrolling draw and at the still draw after one, so it is re-sent about twice per
    // scrolling draw in a frame, and never in a frame with nothing scrolling.
    Microsoft::WRL::ComPtr<ID3D11Buffer> mStaticBakeAnimCb;
    StaticBakeAnimUniforms mStaticBakeAnimCbData = {};
    bool mStaticBakeAnimCbValid = false;
    // Rasterizer states for baked draws, indexed cullMode * 2 + zmodeDecal. Built on demand and
    // kept, because a baked draw binds one every frame.
    Microsoft::WRL::ComPtr<ID3D11RasterizerState> mStaticRasterizers[6];
    // Textures held by baked draws (HoldStaticTexture). Index 0 is never handed out. Refcounted and
    // deduplicated through mStaticTextureIndex, keyed on (view, sampler, linear filter), so a room
    // that draws one texture in 40 batches holds it once, and a handle is equal to another exactly
    // when it binds the same view and sampler and filters the same way.
    std::vector<StaticTextureHoldDX11> mStaticTextures;
    std::map<std::tuple<void*, void*, bool>, uint32_t> mStaticTextureIndex;

    std::vector<struct TextureData> mTextures;
    // The next UploadTexture builds a mip chain (sturdy-bassoon#146); the interpreter sets it around
    // one import of the host's own texture.
    bool mNextUploadMipmaps = false;
    // The level choice for mipmapped textures (SetMipLod), written into PerDrawCB at every bind.
    uint32_t mMipLodMode = 0;
    float mMipLodBias = 0.0f;
    // SetMipLod changed the choice: the next DrawTriangles writes it into every slot and uploads.
    bool mMipLodDirty = false;
    int mCurrentTile;
    uint32_t mCurrentTextureIds[SHADER_MAX_TEXTURES] = {};

    std::vector<FramebufferDX11> mFrameBuffers;

    // Current state

    struct ShaderProgramD3D11* mShaderProgram;

    int32_t mRenderTargetHeight;
    int mCurrentFramebuffer;
    FilteringMode mCurrentFilterMode = FILTER_NONE;

    // Previous states (to prevent setting states needlessly)

    struct ShaderProgramD3D11* mLastShaderProgram = nullptr;
    uint32_t mLastVertexBufferStride = 0;
    Microsoft::WRL::ComPtr<ID3D11BlendState> mLastBlendState = nullptr;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> mLastResourceViews[SHADER_MAX_TEXTURES] = { nullptr, nullptr };
    Microsoft::WRL::ComPtr<ID3D11SamplerState> mLastSamplerStates[SHADER_MAX_TEXTURES] = { nullptr, nullptr };

    D3D_PRIMITIVE_TOPOLOGY mLastPrimitaveTopology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;

    // Cached staging texture for ReadFramebufferToCPU — avoids CreateTexture2D/Release per frame
    Microsoft::WRL::ComPtr<ID3D11Texture2D> mReadbackStaging;
    uint32_t mReadbackStagingW = 0;
    uint32_t mReadbackStagingH = 0;
};

std::string gfx_direct3d_common_build_shader(size_t& numFloats, const CCFeatures& cc_features,
                                             bool include_root_signature, bool three_point_filtering, bool use_srgb);
} // namespace Fast
#endif
#endif
