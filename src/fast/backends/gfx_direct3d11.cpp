#ifdef ENABLE_DX11

#include <cstdio>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>

#include <map>
#include <unordered_map>

#include <windows.h>
#include <versionhelpers.h>
#include <wrl/client.h>

#include <dxgi1_3.h>
#include <d3d11.h>
#include <d3dcompiler.h>

#ifndef _LANGUAGE_C
#define _LANGUAGE_C
#endif

#include "fast/backends/gfx_window_manager_api.h"
#include "fast/backends/gfx_direct3d_common.h"

#define DECLARE_GFX_DXGI_FUNCTIONS
#include "fast/backends/gfx_dxgi.h"

#include "fast/backends/gfx_screen_config.h"
#include "ship/window/gui/Gui.h"
#include "fast/Fast3dGui.h"
#include "ship/Context.h"
#include "ship/config/ConsoleVariable.h"
#include "ship/window/Window.h"

#include "fast/backends/gfx_rendering_api.h"
#include "fast/interpreter.h"
#include "fast/StaticMeshCache.h"
#include "fast/PerfCounters.h"

#include <prism/processor.h>
#include "ship/config/ConsoleVariable.h"
#include <ship/resource/factory/ShaderFactory.h>
#include <ship/resource/ResourceManager.h>
#include "spdlog/spdlog.h"
#include "nlohmann/json.hpp"

#include "fast/Fast3dWindow.h"

#define DEBUG_D3D 0

using namespace Microsoft::WRL; // For ComPtr

namespace Fast {

GfxRenderingAPIDX11::~GfxRenderingAPIDX11() {
}

GfxRenderingAPIDX11::GfxRenderingAPIDX11(GfxWindowBackendDXGI* backend) {
    mWindowBackend = backend;
}

void GfxRenderingAPIDX11::CreateDepthStencilObjects(uint32_t width, uint32_t height, uint32_t msaa_count,
                                                    ID3D11DepthStencilView** view, ID3D11ShaderResourceView** srv) {
    D3D11_TEXTURE2D_DESC texture_desc;
    texture_desc.Width = width;
    texture_desc.Height = height;
    texture_desc.MipLevels = 1;
    texture_desc.ArraySize = 1;
    texture_desc.Format =
        mFeatureLevel >= D3D_FEATURE_LEVEL_10_0 ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_R24G8_TYPELESS;
    texture_desc.SampleDesc.Count = msaa_count;
    texture_desc.SampleDesc.Quality = 0;
    texture_desc.Usage = D3D11_USAGE_DEFAULT;
    texture_desc.BindFlags = D3D11_BIND_DEPTH_STENCIL | (srv != nullptr ? D3D11_BIND_SHADER_RESOURCE : 0);
    texture_desc.CPUAccessFlags = 0;
    texture_desc.MiscFlags = 0;

    ComPtr<ID3D11Texture2D> texture;
    ThrowIfFailed(mDevice->CreateTexture2D(&texture_desc, nullptr, texture.GetAddressOf()));

    D3D11_DEPTH_STENCIL_VIEW_DESC view_desc;
    view_desc.Format = mFeatureLevel >= D3D_FEATURE_LEVEL_10_0 ? DXGI_FORMAT_D32_FLOAT : DXGI_FORMAT_D24_UNORM_S8_UINT;
    view_desc.Flags = 0;
    if (msaa_count > 1) {
        view_desc.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DMS;
        view_desc.Texture2DMS.UnusedField_NothingToDefine = 0;
    } else {
        view_desc.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        view_desc.Texture2D.MipSlice = 0;
    }

    ThrowIfFailed(mDevice->CreateDepthStencilView(texture.Get(), &view_desc, view));

    if (srv != nullptr) {
        D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc;
        srv_desc.Format =
            mFeatureLevel >= D3D_FEATURE_LEVEL_10_0 ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        srv_desc.ViewDimension = msaa_count > 1 ? D3D11_SRV_DIMENSION_TEXTURE2DMS : D3D11_SRV_DIMENSION_TEXTURE2D;
        srv_desc.Texture2D.MostDetailedMip = 0;
        srv_desc.Texture2D.MipLevels = -1;

        ThrowIfFailed(mDevice->CreateShaderResourceView(texture.Get(), &srv_desc, srv));
    }
}
static bool CreateDeviceFunc(class GfxRenderingAPIDX11* self, bool SoftwareRenderer) {
#if DEBUG_D3D
    UINT device_creation_flags = D3D11_CREATE_DEVICE_DEBUG;
#else
    UINT device_creation_flags = 0;
#endif
    bool CreationFailed = false;
    const char HardwareText[320] = "\nUsing software renderer. Performance issues are to be expected.\n\n"
                                   "Please check your preferred GPU in Windows graphics or GPU driver settings and "
                                   "make sure you have the correct GPU drivers installed.\n\n"
                                   "You can also try to change the graphic backend of the port in its config file.\n"
                                   "Window->Backend->Id\n"
                                   "0 = DX11, 1 = OpenGL";
    const char SoftwareText[33] = "\nUsing software renderer failed.";

    if (SoftwareRenderer) {
        SPDLOG_INFO("Using software renderer.");
    }

    HRESULT res = self->mDX11CreateDevice(
        NULL, SoftwareRenderer ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE, nullptr, device_creation_flags, NULL,
        NULL, D3D11_SDK_VERSION, self->mDevice.GetAddressOf(), &self->mFeatureLevel, self->mContext.GetAddressOf());

    // Get and log name of adapter
    IDXGIDevice* DXGIDevice = nullptr;
    IDXGIAdapter* Adapter = nullptr;
    DXGI_ADAPTER_DESC adapterDesc;
    std::wstring adapterName;
    char adapterNameCStr[128] = "";
    char error_message[512];
    HRESULT res2;

    res2 = self->mDevice->QueryInterface(__uuidof(IDXGIDevice), (void**)&DXGIDevice);
    if (SUCCEEDED(res2)) {
        res2 = DXGIDevice->GetAdapter(&Adapter);
        if (SUCCEEDED(res2)) {
            res2 = Adapter->GetDesc(&adapterDesc);
            if (SUCCEEDED(res2)) {
                adapterName = adapterDesc.Description;
                wcstombs(adapterNameCStr, adapterName.c_str(), 128);
            }
            Adapter->Release();
        }
        DXGIDevice->Release();
    }
    SPDLOG_INFO("Using D3D adapter: {0}", adapterNameCStr);

    if (FAILED(res)) {
        CreationFailed = true;
        SPDLOG_WARN("Failed to create a D3D device. HRESULT: 0x{0:08x}", res);
        snprintf(error_message, sizeof(error_message), "Failed to create a D3D device on %s\nHRESULT: 0x%08X%s",
                 adapterNameCStr, res, SoftwareRenderer ? SoftwareText : HardwareText);
    }

    else if (self->mFeatureLevel < D3D_FEATURE_LEVEL_10_0) {
        CreationFailed = true;
        SPDLOG_WARN("D3D adapter doesn't support D3D feature level 10_0 or greater.");
        snprintf(error_message, sizeof(error_message), "%s doesn't support D3D feature level 10_0 or greater.%s",
                 adapterNameCStr, SoftwareRenderer ? SoftwareText : HardwareText);
    }

    else if (self->mFeatureLevel < D3D_FEATURE_LEVEL_10_1) {
        SPDLOG_WARN("D3D adapter doesn't support D3D feature level 10_1 or greater. MSAA setting will be ignored.");

    } else {
        // Check for Compute Shader support
        if (self->mDevice != NULL) {
            D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS features;
            self->mDevice->CheckFeatureSupport(D3D11_FEATURE_D3D10_X_HARDWARE_OPTIONS, &features,
                                               sizeof(D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS));
            if (features.ComputeShaders_Plus_RawAndStructuredBuffers_Via_Shader_4_x == false) {
                CreationFailed = true;
                SPDLOG_WARN("D3D adapter doesn't support compute shaders.");
                snprintf(error_message, sizeof(error_message), "%s doesn't support compute shaders.%s", adapterNameCStr,
                         SoftwareRenderer ? SoftwareText : HardwareText);
            }
        }
    }

    if (CreationFailed) {
        if (self->mContext) {
            self->mContext->Release();
        }
        if (self->mDevice) {
            self->mDevice->Release();
        }
        MessageBoxA(self->mWindowBackend->GetWindowHandle(), error_message, "Warning", MB_OK | MB_ICONWARNING);
        return false;
    }
    return true;
};

void GfxRenderingAPIDX11::Init() {
    // Load d3d11.dll
    mDX11Module = LoadLibraryW(L"d3d11.dll");
    if (mDX11Module == nullptr) {
        ThrowIfFailed(HRESULT_FROM_WIN32(GetLastError()), mWindowBackend->GetWindowHandle(), "d3d11.dll not found");
    }
    mDX11CreateDevice = (PFN_D3D11_CREATE_DEVICE)GetProcAddress(mDX11Module, "D3D11CreateDevice");

    // Load D3DCompiler_47.dll
    mCompilerModule = LoadLibraryW(L"D3DCompiler_47.dll");
    if (mCompilerModule == nullptr) {
        ThrowIfFailed(HRESULT_FROM_WIN32(GetLastError()), mWindowBackend->GetWindowHandle(),
                      "D3DCompiler_47.dll not found");
    }
    mD3dCompile = (pD3DCompile)GetProcAddress(mCompilerModule, "D3DCompile");

    // Create D3D11 mDevice

    mWindowBackend->CreateFactoryAndDevice(DEBUG_D3D, 11, this, CreateDeviceFunc);

    // Create the swap chain
    mWindowBackend->CreateSwapChain(mDevice.Get(), [this]() {
        mFrameBuffers[0].render_target_view.Reset();
        mTextures[mFrameBuffers[0].texture_id].texture.Reset();
        mContext->ClearState();
        mContext->Flush();

        mLastShaderProgram = nullptr;
        mLastVertexBufferStride = 0;
        mLastBlendState.Reset();
        for (int i = 0; i < SHADER_MAX_TEXTURES; i++) {
            mLastResourceViews[i].Reset();
            mLastSamplerStates[i].Reset();
        }
        mLastDepthTest = -1;
        mLastDepthMask = -1;
        mLastZmodeDecal = -1;
        mLastPrimitaveTopology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    });

    // Create D3D Debug mDevice if in debug mode

#if DEBUG_D3D
    ThrowIfFailed(mDevice->QueryInterface(__uuidof(ID3D11Debug), (void**)debug.GetAddressOf()),
                  mWindowBackend->GetWindowHandle(), "Failed to get ID3D11Debug device.");
#endif

    // Create the default framebuffer which represents the window
    FramebufferDX11& fb = mFrameBuffers[CreateFramebuffer()];

    // Check the size of the window
    DXGI_SWAP_CHAIN_DESC1 swap_chain_desc;
    ThrowIfFailed(mWindowBackend->GetSwapChain()->GetDesc1(&swap_chain_desc));
    mTextures[fb.texture_id].width = swap_chain_desc.Width;
    mTextures[fb.texture_id].height = swap_chain_desc.Height;
    fb.msaa_level = 1;

    for (uint32_t sample_count = 1; sample_count <= D3D11_MAX_MULTISAMPLE_SAMPLE_COUNT; sample_count++) {
        ThrowIfFailed(mDevice->CheckMultisampleQualityLevels(DXGI_FORMAT_R8G8B8A8_UNORM, sample_count,
                                                             &mMsaaNumQualityLevels[sample_count - 1]));
    }

    // Create main vertex buffer

    D3D11_BUFFER_DESC vertex_buffer_desc;
    ZeroMemory(&vertex_buffer_desc, sizeof(D3D11_BUFFER_DESC));

    vertex_buffer_desc.Usage = D3D11_USAGE_DYNAMIC;
    vertex_buffer_desc.ByteWidth = 256 * 32 * 3 * sizeof(float); // Same as buf_vbo size in gfx_pc
    vertex_buffer_desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    vertex_buffer_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    vertex_buffer_desc.MiscFlags = 0;

    ThrowIfFailed(mDevice->CreateBuffer(&vertex_buffer_desc, nullptr, mVertexBuffer.GetAddressOf()),
                  mWindowBackend->GetWindowHandle(), "Failed to create vertex buffer.");

    // Create per-frame constant buffer

    D3D11_BUFFER_DESC constant_buffer_desc;
    ZeroMemory(&constant_buffer_desc, sizeof(D3D11_BUFFER_DESC));

    constant_buffer_desc.Usage = D3D11_USAGE_DYNAMIC;
    constant_buffer_desc.ByteWidth = sizeof(PerFrameCB);
    constant_buffer_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    constant_buffer_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    constant_buffer_desc.MiscFlags = 0;

    ThrowIfFailed(mDevice->CreateBuffer(&constant_buffer_desc, nullptr, mPerFrameCb.GetAddressOf()),
                  mWindowBackend->GetWindowHandle(), "Failed to create per-frame constant buffer.");

    // Create per-draw constant buffer

    constant_buffer_desc.Usage = D3D11_USAGE_DYNAMIC;
    constant_buffer_desc.ByteWidth = sizeof(PerDrawCB);
    constant_buffer_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    constant_buffer_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    constant_buffer_desc.MiscFlags = 0;

    ThrowIfFailed(mDevice->CreateBuffer(&constant_buffer_desc, nullptr, mPerDrawCb.GetAddressOf()),
                  mWindowBackend->GetWindowHandle(), "Failed to create per-draw constant buffer.");

    // Create per-prim-depth constant buffer (G_ZS_PRIM), uploaded only when mPrimDepthDirty

    constant_buffer_desc.ByteWidth = sizeof(PerPrimDepthCB);
    ThrowIfFailed(mDevice->CreateBuffer(&constant_buffer_desc, nullptr, mPerPrimDepthCb.GetAddressOf()),
                  mWindowBackend->GetWindowHandle(), "Failed to create per-prim-depth constant buffer.");

    // Create compute shader that can be used to retrieve depth buffer values

    const char* shader_source = R"(
sampler my_sampler : register(s0);
Texture2D<float> tex : register(t0);
StructuredBuffer<int2> coord : register(t1);
RWStructuredBuffer<float> output : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID) {
    output[DTid.x] = tex.Load(int3(coord[DTid.x], 0));
}
)";

    const char* shader_source_msaa = R"(
sampler my_sampler : register(s0);
Texture2DMS<float, 2> tex : register(t0);
StructuredBuffer<int2> coord : register(t1);
RWStructuredBuffer<float> output : register(u0);

[numthreads(1, 1, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID) {
    output[DTid.x] = tex.Load(coord[DTid.x], 0);
}
)";

#if DEBUG_D3D
    UINT compile_flags = D3DCOMPILE_DEBUG;
#else
    UINT compile_flags = D3DCOMPILE_OPTIMIZATION_LEVEL2;
#endif

    ComPtr<ID3DBlob> cs, error_blob;
    HRESULT hr;

    hr = mD3dCompile(shader_source, strlen(shader_source), nullptr, nullptr, nullptr, "CSMain", "cs_4_0", compile_flags,
                     0, cs.GetAddressOf(), error_blob.GetAddressOf());

    if (FAILED(hr)) {
        char* err = (char*)error_blob->GetBufferPointer();
        MessageBoxA(mWindowBackend->GetWindowHandle(), err, "Error", MB_OK | MB_ICONERROR);
        throw Ship::HResultException(hr, "Compute shader compilation failed");
    }

    ThrowIfFailed(mDevice->CreateComputeShader(cs->GetBufferPointer(), cs->GetBufferSize(), nullptr,
                                               mComputeShader.GetAddressOf()));

    hr = mD3dCompile(shader_source_msaa, strlen(shader_source_msaa), nullptr, nullptr, nullptr, "CSMain", "cs_4_1",
                     compile_flags, 0, mComputeShaderMsaaBlob.GetAddressOf(), error_blob.ReleaseAndGetAddressOf());

    if (FAILED(hr)) {
        char* err = (char*)error_blob->GetBufferPointer();
        MessageBoxA(mWindowBackend->GetWindowHandle(), err, "Error", MB_OK | MB_ICONERROR);
        throw Ship::HResultException(hr, "MSAA compute shader compilation failed");
    }

    // Create ImGui

    Fast::GuiWindowInitData window_impl;
    window_impl.Dx11 = { mWindowBackend->GetWindowHandle(), mContext.Get(), mDevice.Get() };
    window_impl.Backend = WindowBackend::FAST3D_DXGI_DX11;
    std::dynamic_pointer_cast<Fast::Fast3dGui>(Ship::Context::GetRawInstance()->GetWindow()->GetGui())
        ->Init(window_impl);
}

int GfxRenderingAPIDX11::GetMaxTextureSize() {
    return D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;
}

const char* GfxRenderingAPIDX11::GetName() {
    return "DirectX 11";
}

struct GfxClipParameters GfxRenderingAPIDX11::GetClipParameters() {
    return { true, false };
}

void GfxRenderingAPIDX11::UnloadShader(struct ShaderProgram* old_prg) {
}

void GfxRenderingAPIDX11::LoadShader(struct ShaderProgram* new_prg) {
    mShaderProgram = (struct ShaderProgramD3D11*)new_prg;
}

void GfxRenderingAPIDX11::ClearShaderCache() {
    mShaderProgramPool.clear();
    // The baked twins are keyed off the same shader ids and are worthless without them. Anything
    // holding a ShaderProgram* across this (StaticMeshCache does) is invalidated by the
    // interpreter side of ShaderCacheClear.
    mStaticShaderPool.clear();
    mLastShaderProgram = nullptr;
}

struct ShaderProgram* GfxRenderingAPIDX11::CreateAndLoadNewShader(uint64_t shader_id0, uint64_t shader_id1) {
    CCFeatures cc_features;
    gfx_cc_get_features(shader_id0, shader_id1, &cc_features);

    size_t numFloats;

    const bool threePoint = mCurrentFilterMode == FILTER_THREE_POINT;
    auto shader = gfx_direct3d_common_build_shader(numFloats, cc_features, false, threePoint, mSrgbMode);

    struct ShaderProgramD3D11* prg = &mShaderProgramPool[std::make_pair(shader_id0, shader_id1)];
    BuildShaderProgram(prg, shader, cc_features, shader_id0, shader_id1, numFloats);
    prg->threePointFiltering = threePoint;

    return (struct ShaderProgram*)(mShaderProgram = prg);
}

// Compile one generated HLSL source into a program. Split out of CreateAndLoadNewShader so the
// static-bake path can reuse every step for its patched twin - in particular the input layout,
// which must stay byte-identical to the interpreted one or a baked draw reads the vertex stream
// wrong.
void GfxRenderingAPIDX11::BuildShaderProgram(struct ShaderProgramD3D11* prg, const std::string& source,
                                             const CCFeatures& cc_features, uint64_t shader_id0, uint64_t shader_id1,
                                             size_t numFloats) {
    const char* buf = source.data();
    size_t len = source.size();

    ComPtr<ID3DBlob> vs, ps;
    ComPtr<ID3DBlob> error_blob;

#if DEBUG_D3D
    UINT compile_flags = D3DCOMPILE_DEBUG;
#else
    UINT compile_flags = D3DCOMPILE_OPTIMIZATION_LEVEL2;
#endif

    HRESULT hr = mD3dCompile(buf, len, nullptr, nullptr, nullptr, "VSMain", "vs_4_0", compile_flags, 0,
                             vs.GetAddressOf(), error_blob.GetAddressOf());

    if (FAILED(hr)) {
        char* err = (char*)error_blob->GetBufferPointer();
        MessageBoxA(mWindowBackend->GetWindowHandle(), err, "Error", MB_OK | MB_ICONERROR);
        throw Ship::HResultException(hr, "Vertex shader compilation failed");
    }

    hr = mD3dCompile(buf, len, nullptr, nullptr, nullptr, "PSMain", "ps_4_0", compile_flags, 0, ps.GetAddressOf(),
                     error_blob.GetAddressOf());

    if (FAILED(hr)) {
        char* err = (char*)error_blob->GetBufferPointer();
        MessageBoxA(mWindowBackend->GetWindowHandle(), err, "Error", MB_OK | MB_ICONERROR);
        throw Ship::HResultException(hr, "Pixel shader compilation failed");
    }

    ThrowIfFailed(mDevice->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), nullptr,
                                              prg->vertex_shader.GetAddressOf()));
    ThrowIfFailed(mDevice->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), nullptr,
                                             prg->pixel_shader.GetAddressOf()));

    // Input Layout

    D3D11_INPUT_ELEMENT_DESC ied[16];
    uint8_t ied_index = 0;
    ied[ied_index++] = {
        "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, D3D11_APPEND_ALIGNED_ELEMENT, D3D11_INPUT_PER_VERTEX_DATA, 0
    };
    for (UINT i = 0; i < 2; i++) {
        if (cc_features.usedTextures[i]) {
            ied[ied_index++] = {
                "TEXCOORD", i, DXGI_FORMAT_R32G32_FLOAT, 0, D3D11_APPEND_ALIGNED_ELEMENT, D3D11_INPUT_PER_VERTEX_DATA, 0
            };
            if (cc_features.clamp[i][0]) {
                ied[ied_index++] = { "TEXCLAMPS",
                                     i,
                                     DXGI_FORMAT_R32_FLOAT,
                                     0,
                                     D3D11_APPEND_ALIGNED_ELEMENT,
                                     D3D11_INPUT_PER_VERTEX_DATA,
                                     0 };
            }
            if (cc_features.clamp[i][1]) {
                ied[ied_index++] = { "TEXCLAMPT",
                                     i,
                                     DXGI_FORMAT_R32_FLOAT,
                                     0,
                                     D3D11_APPEND_ALIGNED_ELEMENT,
                                     D3D11_INPUT_PER_VERTEX_DATA,
                                     0 };
            }
        }
    }
    if (cc_features.opt_fog) {
        ied[ied_index++] = {
            "FOG", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, D3D11_APPEND_ALIGNED_ELEMENT, D3D11_INPUT_PER_VERTEX_DATA, 0
        };
        // The edge layer (sturdy-bassoon#230): the boundary fog term, one float, only in a FOG_EDGE program.
        if (cc_features.opt_fog_edge) {
            ied[ied_index++] = { "FOGEDGE",
                                 0,
                                 DXGI_FORMAT_R32_FLOAT,
                                 0,
                                 D3D11_APPEND_ALIGNED_ELEMENT,
                                 D3D11_INPUT_PER_VERTEX_DATA,
                                 0 };
        }
    }
    if (cc_features.opt_grayscale) {
        ied[ied_index++] = { "GRAYSCALE",
                             0,
                             DXGI_FORMAT_R32G32B32A32_FLOAT,
                             0,
                             D3D11_APPEND_ALIGNED_ELEMENT,
                             D3D11_INPUT_PER_VERTEX_DATA,
                             0 };
    }
    for (unsigned int i = 0; i < cc_features.numInputs; i++) {
        DXGI_FORMAT format = cc_features.opt_alpha ? DXGI_FORMAT_R32G32B32A32_FLOAT : DXGI_FORMAT_R32G32B32_FLOAT;
        ied[ied_index++] = { "INPUT", i, format, 0, D3D11_APPEND_ALIGNED_ELEMENT, D3D11_INPUT_PER_VERTEX_DATA, 0 };
    }

    ThrowIfFailed(mDevice->CreateInputLayout(ied, ied_index, vs->GetBufferPointer(), vs->GetBufferSize(),
                                             prg->input_layout.GetAddressOf()));

    // Blend state

    D3D11_BLEND_DESC blend_desc;
    ZeroMemory(&blend_desc, sizeof(D3D11_BLEND_DESC));

    if (cc_features.opt_alpha) {
        blend_desc.RenderTarget[0].BlendEnable = true;
        blend_desc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
        blend_desc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
        blend_desc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        blend_desc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ZERO;
        blend_desc.RenderTarget[0].DestBlendAlpha =
            D3D11_BLEND_ONE; // We initially clear alpha to 1.0f and want to keep it at 1.0f
        blend_desc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        blend_desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    } else {
        blend_desc.RenderTarget[0].BlendEnable = false;
        blend_desc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    }

    ThrowIfFailed(mDevice->CreateBlendState(&blend_desc, prg->blend_state.GetAddressOf()));

    // Save some values

    prg->shader_id0 = shader_id0;
    prg->shader_id1 = shader_id1;
    prg->numInputs = cc_features.numInputs;
    prg->numFloats = (uint8_t)numFloats;
    prg->usedTextures[0] = cc_features.usedTextures[0];
    prg->usedTextures[1] = cc_features.usedTextures[1];
    prg->usedTextures[2] = cc_features.used_masks[0];
    prg->usedTextures[3] = cc_features.used_masks[1];
    prg->usedTextures[4] = cc_features.used_blend[0];
    prg->usedTextures[5] = cc_features.used_blend[1];
}

struct ShaderProgram* GfxRenderingAPIDX11::LookupShader(uint64_t shader_id0, uint64_t shader_id1) {
    auto it = mShaderProgramPool.find(std::make_pair(shader_id0, shader_id1));
    return it == mShaderProgramPool.end() ? nullptr : (struct ShaderProgram*)&it->second;
}

void GfxRenderingAPIDX11::ShaderGetInfo(struct ShaderProgram* prg, uint8_t* numInputs, bool usedTextures[2]) {
    struct ShaderProgramD3D11* p = (struct ShaderProgramD3D11*)prg;

    *numInputs = p->numInputs;
    usedTextures[0] = p->usedTextures[0];
    usedTextures[1] = p->usedTextures[1];
}

uint32_t GfxRenderingAPIDX11::NewTexture() {
    mTextures.resize(mTextures.size() + 1);
    return (uint32_t)(mTextures.size() - 1);
}

void GfxRenderingAPIDX11::DeleteTexture(uint32_t texID) {
    // glDeleteTextures(1, &texID);
}

void GfxRenderingAPIDX11::SelectTexture(int tile, uint32_t texture_id) {
    mCurrentTile = tile;
    mCurrentTextureIds[tile] = texture_id;
}

static D3D11_TEXTURE_ADDRESS_MODE gfx_cm_to_d3d11(uint32_t val) {
    // TODO: handle G_TX_MIRROR | G_TX_CLAMP
    if (val & G_TX_CLAMP) {
        return D3D11_TEXTURE_ADDRESS_CLAMP;
    }
    return (val & G_TX_MIRROR) ? D3D11_TEXTURE_ADDRESS_MIRROR : D3D11_TEXTURE_ADDRESS_WRAP;
}

// One level of a mip chain (sturdy-bassoon#146): each texel the box average of the 2x2 (or 2x1) it
// covers. Colour is weighted by alpha, so a cut-out's transparent texels - whose colour is whatever
// the palette left there - do not bleed into its edge; alpha is a plain average. Averaged in the
// texture's own (gamma) space rather than linear light on purpose: the three-point filter blends
// level 0 in that space, so a linear-light chain would step in brightness where it takes over.
static void DownsampleRgba32(const uint8_t* src, uint32_t w, uint32_t h, uint8_t* dst, uint32_t dw, uint32_t dh) {
    for (uint32_t y = 0; y < dh; y++) {
        // Parenthesised: <windows.h> may define min and max as macros.
        const uint32_t y0 = (std::min)(y * 2, h - 1);
        const uint32_t y1 = (std::min)(y * 2 + 1, h - 1);
        for (uint32_t x = 0; x < dw; x++) {
            const uint32_t x0 = (std::min)(x * 2, w - 1);
            const uint32_t x1 = (std::min)(x * 2 + 1, w - 1);
            const uint8_t* p[4] = { src + (y0 * w + x0) * 4, src + (y0 * w + x1) * 4, src + (y1 * w + x0) * 4,
                                    src + (y1 * w + x1) * 4 };
            uint32_t a = 0;
            uint32_t c[3] = { 0, 0, 0 };
            uint32_t plain[3] = { 0, 0, 0 };
            for (const uint8_t* t : p) {
                a += t[3];
                for (int k = 0; k < 3; k++) {
                    c[k] += t[k] * t[3];
                    plain[k] += t[k];
                }
            }
            uint8_t* out = dst + (y * dw + x) * 4;
            for (int k = 0; k < 3; k++) {
                // All four transparent: nothing to weight by, so the plain average (it is invisible).
                out[k] = (uint8_t)(a != 0 ? (c[k] + a / 2) / a : (plain[k] + 2) / 4);
            }
            out[3] = (uint8_t)((a + 2) / 4);
        }
    }
}

void GfxRenderingAPIDX11::SetNextUploadMipmaps(bool mipmaps) {
    mNextUploadMipmaps = mipmaps;
}

void GfxRenderingAPIDX11::SetMipLod(int mode, float bias) {
    if ((uint32_t)mode == mMipLodMode && bias == mMipLodBias) {
        return;
    }
    mMipLodMode = (uint32_t)mode;
    mMipLodBias = bias;
    // DrawTriangles rewrites a slot's PerDrawCB entry only when the slot's view changes, so the next
    // one writes the new choice into every slot and uploads (the memos are left alone: they say what
    // is really bound). Baked draws write theirs on every bind anyway (BindStaticTextures).
    mMipLodDirty = true;
}

// A D3D11 texture side is at most 16384 (D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION), so a full chain is at
// most 15 levels; the arrays below are sized for that.
static constexpr uint32_t kMaxMipLevels = 15;

void GfxRenderingAPIDX11::UploadTexture(const uint8_t* rgba32_buf, uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) {
        return;
    }

    // Create texture

    TextureData* texture_data = &mTextures[mCurrentTextureIds[mCurrentTile]];
    texture_data->width = width;
    texture_data->height = height;

    // A full chain down to 1x1 when the interpreter asked for one (sturdy-bassoon#146), built here on
    // the CPU: the textures are a few KB, and GenerateMips would need a render-target texture instead
    // of an immutable one. Powers of two only, so each level is exactly half the one above and the
    // sampler's wrap lines up at every level.
    const bool pow2 = (width & (width - 1)) == 0 && (height & (height - 1)) == 0;
    uint32_t levels = 1;
    if (mNextUploadMipmaps && pow2) {
        for (uint32_t m = (std::max)(width, height); m > 1 && levels < kMaxMipLevels; m >>= 1) {
            levels++;
        }
    }
    texture_data->mip_levels = levels;
    mLastUploadLevels = levels;
    if (levels > 1) {
        mMippedUploads++;
    }

    D3D11_TEXTURE2D_DESC texture_desc;
    ZeroMemory(&texture_desc, sizeof(D3D11_TEXTURE2D_DESC));

    texture_desc.Width = width;
    texture_desc.Height = height;
    texture_desc.Usage = D3D11_USAGE_IMMUTABLE;
    texture_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    texture_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    texture_desc.CPUAccessFlags = 0;
    texture_desc.MiscFlags = 0;
    texture_desc.ArraySize = 1;
    texture_desc.MipLevels = levels;
    texture_desc.SampleDesc.Count = 1;
    texture_desc.SampleDesc.Quality = 0;

    D3D11_SUBRESOURCE_DATA resource_data[kMaxMipLevels];
    std::vector<uint8_t> chain[kMaxMipLevels - 1];
    resource_data[0].pSysMem = rgba32_buf;
    resource_data[0].SysMemPitch = width * 4;
    resource_data[0].SysMemSlicePitch = resource_data[0].SysMemPitch * height;
    const uint8_t* src = rgba32_buf;
    uint32_t w = width;
    uint32_t h = height;
    for (uint32_t level = 1; level < levels; level++) {
        const uint32_t dw = (std::max)(w / 2, 1u);
        const uint32_t dh = (std::max)(h / 2, 1u);
        chain[level - 1].resize((size_t)dw * dh * 4);
        DownsampleRgba32(src, w, h, chain[level - 1].data(), dw, dh);
        resource_data[level].pSysMem = chain[level - 1].data();
        resource_data[level].SysMemPitch = dw * 4;
        resource_data[level].SysMemSlicePitch = dw * 4 * dh;
        src = chain[level - 1].data();
        w = dw;
        h = dh;
    }

    ThrowIfFailed(
        mDevice->CreateTexture2D(&texture_desc, resource_data, texture_data->texture.ReleaseAndGetAddressOf()));

    // Create shader resource view from texture

    ThrowIfFailed(mDevice->CreateShaderResourceView(texture_data->texture.Get(), nullptr,
                                                    texture_data->resource_view.ReleaseAndGetAddressOf()));
    mTexturesUploaded++;
}

void GfxRenderingAPIDX11::SetSamplerParameters(int tile, bool linear_filter, uint32_t cms, uint32_t cmt) {
    D3D11_SAMPLER_DESC sampler_desc;
    ZeroMemory(&sampler_desc, sizeof(D3D11_SAMPLER_DESC));

    sampler_desc.Filter = linear_filter && mCurrentFilterMode == FILTER_LINEAR ? D3D11_FILTER_MIN_MAG_MIP_LINEAR
                                                                               : D3D11_FILTER_MIN_MAG_MIP_POINT;

    sampler_desc.AddressU = gfx_cm_to_d3d11(cms);
    sampler_desc.AddressV = gfx_cm_to_d3d11(cmt);
    sampler_desc.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    sampler_desc.MinLOD = 0;
    sampler_desc.MaxLOD = D3D11_FLOAT32_MAX;

    TextureData* texture_data = &mTextures[mCurrentTextureIds[tile]];
    texture_data->linear_filtering = linear_filter;

    // This function is called twice per texture, the first one only to set default values.
    // Maybe that could be skipped? Anyway, make sure to release the first default sampler
    // state before setting the actual one.
    texture_data->sampler_state.Reset();

    ThrowIfFailed(mDevice->CreateSamplerState(&sampler_desc, texture_data->sampler_state.GetAddressOf()));
}

void GfxRenderingAPIDX11::SetDepthTestAndMask(bool depth_test, bool depth_mask) {
    mCurrentDepthTest = depth_test;
    mCurrentDepthMask = depth_mask;
}

void GfxRenderingAPIDX11::SetCurrentPrimDepth(float depth) {
    if (depth != mCurrentPrimDepth) {
        mCurrentPrimDepth = depth;
        mPrimDepthDirty = true;
    }
}

void GfxRenderingAPIDX11::SetZmodeDecal(bool zmode_decal) {
    mCurrentZmodeDecal = zmode_decal;
}

void GfxRenderingAPIDX11::SetViewport(int x, int y, int width, int height) {
    D3D11_VIEWPORT viewport;
    viewport.TopLeftX = x;
    viewport.TopLeftY = mRenderTargetHeight - y - height;
    viewport.Width = width;
    viewport.Height = height;
    viewport.MinDepth = 0.0f;
    viewport.MaxDepth = 1.0f;

    mContext->RSSetViewports(1, &viewport);
}

void GfxRenderingAPIDX11::SetScissor(int x, int y, int width, int height) {
    D3D11_RECT rect;
    rect.left = x;
    rect.top = mRenderTargetHeight - y - height;
    rect.right = x + width;
    rect.bottom = mRenderTargetHeight - y;

    mContext->RSSetScissorRects(1, &rect);
}

void GfxRenderingAPIDX11::SetUseAlpha(bool use_alpha) {
    // Already part of the pipeline state from shader info
}

// Depth-stencil and rasterizer state, rebuilt only when the requested state actually moved.
// Shared by the interpreted and the baked draw paths so both go through identical transitions -
// a baked draw that set state some other way would leave the memo lying to the next interpreted
// one.
void GfxRenderingAPIDX11::ApplyDepthAndRasterState() {
    if (mLastDepthTest != mCurrentDepthTest || mLastDepthMask != mCurrentDepthMask) {
        mLastDepthTest = mCurrentDepthTest;
        mLastDepthMask = mCurrentDepthMask;

        mDepthStencilState.Reset();

        D3D11_DEPTH_STENCIL_DESC depth_stencil_desc;
        ZeroMemory(&depth_stencil_desc, sizeof(D3D11_DEPTH_STENCIL_DESC));

        depth_stencil_desc.DepthEnable = mCurrentDepthTest || mCurrentDepthMask;
        depth_stencil_desc.DepthWriteMask =
            mCurrentDepthMask ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
        depth_stencil_desc.DepthFunc = mCurrentDepthTest
                                           ? (mCurrentZmodeDecal ? D3D11_COMPARISON_LESS_EQUAL : D3D11_COMPARISON_LESS)
                                           : D3D11_COMPARISON_ALWAYS;
        depth_stencil_desc.StencilEnable = false;

        ThrowIfFailed(mDevice->CreateDepthStencilState(&depth_stencil_desc, mDepthStencilState.GetAddressOf()));
        mContext->OMSetDepthStencilState(mDepthStencilState.Get(), 0);
    }

    if (mLastZmodeDecal != mCurrentZmodeDecal) {
        mLastZmodeDecal = mCurrentZmodeDecal;

        mRasterizerState.Reset();
        D3D11_RASTERIZER_DESC rasterizer_desc = MakeRasterizerDesc(mCurrentZmodeDecal != 0);
        ThrowIfFailed(mDevice->CreateRasterizerState(&rasterizer_desc, mRasterizerState.GetAddressOf()));
        mContext->RSSetState(mRasterizerState.Get());
    }
}

// The interpreted path's rasterizer description. Culling is left to the CPU (GfxSpTri1 rejects
// backfacing triangles before they are ever buffered), so this is always CULL_NONE; the baked path
// overrides just that field.
D3D11_RASTERIZER_DESC GfxRenderingAPIDX11::MakeRasterizerDesc(bool zmodeDecal) {
    D3D11_RASTERIZER_DESC rasterizer_desc;
    ZeroMemory(&rasterizer_desc, sizeof(D3D11_RASTERIZER_DESC));

    rasterizer_desc.FillMode = D3D11_FILL_SOLID;
    rasterizer_desc.CullMode = D3D11_CULL_NONE;
    rasterizer_desc.FrontCounterClockwise = true;
    rasterizer_desc.DepthBias = 0;
    // SSDB = SlopeScaledDepthBias 120 leads to -2 at 240p which is the same as N64 mode which has very little
    // fighting
    const int n64modeFactor = 120;
    const int noVanishFactor = 100;
    float SSDB = -2;

    switch (Ship::Context::GetRawInstance()->GetConsoleVariables()->GetInteger(CVAR_Z_FIGHTING_MODE, 0)) {
        case 1: // scaled z-fighting (N64 mode like)
            SSDB = -1.0f * (float)mRenderTargetHeight / n64modeFactor;
            break;
        case 2: // no vanishing paths
            SSDB = -1.0f * (float)mRenderTargetHeight / noVanishFactor;
            break;
        case 0: // disabled
        default:
            SSDB = -2;
    }
    rasterizer_desc.SlopeScaledDepthBias = zmodeDecal ? SSDB : 0.0f;
    rasterizer_desc.DepthBiasClamp = 0.0f;
    rasterizer_desc.DepthClipEnable = false;
    rasterizer_desc.ScissorEnable = true;
    rasterizer_desc.MultisampleEnable = false;
    rasterizer_desc.AntialiasedLineEnable = false;
    return rasterizer_desc;
}

// Cull for a baked draw the way GfxSpTri1 would have.
//
// The mapping is direct - G_CULL_BACK to D3D11_CULL_BACK, G_CULL_FRONT to D3D11_CULL_FRONT - and
// it is *not* what following the winding through on paper predicts. That reasoning
// (GfxSpTri1 keeps counter-clockwise-in-Y-up for G_CULL_BACK; the viewport flips Y; with
// FrontCounterClockwise = true a clockwise-on-screen triangle is a back face; therefore
// G_CULL_BACK should map to CULL_FRONT) leaves out a second handedness flip - the game's own
// projection matrix, which is built to the N64's convention rather than D3D's. The two flips
// cancel. Verified against the fixtures rather than argued: with the mapping inverted the test
// level renders its floor away and its outward-facing boundary wall in, which is the exact
// signature to look for if this is ever touched again.
void GfxRenderingAPIDX11::ApplyStaticRasterState(uint8_t cullMode, bool zmodeDecal) {
    const uint32_t slot = (uint32_t)cullMode * 2u + (zmodeDecal ? 1u : 0u);
    if (slot >= 6) {
        return;
    }
    if (!mStaticRasterizers[slot]) {
        D3D11_RASTERIZER_DESC desc = MakeRasterizerDesc(zmodeDecal);
        switch (cullMode) {
            case STATIC_BAKE_CULL_FRONT:
                desc.CullMode = D3D11_CULL_FRONT;
                break;
            case STATIC_BAKE_CULL_BACK:
                desc.CullMode = D3D11_CULL_BACK;
                break;
            default:
                desc.CullMode = D3D11_CULL_NONE;
                break;
        }
        ThrowIfFailed(mDevice->CreateRasterizerState(&desc, mStaticRasterizers[slot].GetAddressOf()));
    }
    mContext->RSSetState(mStaticRasterizers[slot].Get());
    // The interpreted path believes its own CULL_NONE state is still bound. Make it rebind.
    mLastZmodeDecal = -1;
}

void GfxRenderingAPIDX11::UploadPerDrawCb() {
    if (mPerDrawCbGpuValid && memcmp(&mPerDrawCbGpu, &mPerDrawCbData, sizeof(PerDrawCB)) == 0) {
        return;
    }
    D3D11_MAPPED_SUBRESOURCE ms;
    ZeroMemory(&ms, sizeof(D3D11_MAPPED_SUBRESOURCE));
    mContext->Map(mPerDrawCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms);
    memcpy(ms.pData, &mPerDrawCbData, sizeof(PerDrawCB));
    mContext->Unmap(mPerDrawCb.Get(), 0);
    mPerDrawCbGpu = mPerDrawCbData;
    mPerDrawCbGpuValid = true;
}

void GfxRenderingAPIDX11::ApplyPrimDepthCb() {
    if (mPrimDepthDirty) {
        mPerPrimDepthCbData.prim_depth = mCurrentPrimDepth;
        D3D11_MAPPED_SUBRESOURCE ms;
        ZeroMemory(&ms, sizeof(D3D11_MAPPED_SUBRESOURCE));
        mContext->Map(mPerPrimDepthCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms);
        memcpy(ms.pData, &mPerPrimDepthCbData, sizeof(PerPrimDepthCB));
        mContext->Unmap(mPerPrimDepthCb.Get(), 0);
        mPrimDepthDirty = false;
    }
}

void GfxRenderingAPIDX11::DrawTriangles(float buf_vbo[], size_t buf_vbo_len, size_t buf_vbo_num_tris) {

    ApplyDepthAndRasterState();

    bool textures_changed = false;

    for (int i = 0; i < SHADER_MAX_TEXTURES; i++) {
        if (mShaderProgram->usedTextures[i]) {
            // mTextures is append-only (NewTexture just resizes +1, DeleteTexture is a no-op),
            // so this is really just catching stale IDs left over from before we zero-initialized
            // mCurrentTextureIds. No entries are ever removed, so gaps aren't a concern.
            if (mCurrentTextureIds[i] >= mTextures.size()) {
                continue;
            }
            if (mLastResourceViews[i].Get() != mTextures[mCurrentTextureIds[i]].resource_view.Get()) {
                mLastResourceViews[i] = mTextures[mCurrentTextureIds[i]].resource_view.Get();
                mContext->PSSetShaderResources(i, 1, mTextures[mCurrentTextureIds[i]].resource_view.GetAddressOf());

                if (mCurrentFilterMode == FILTER_THREE_POINT) {
                    mPerDrawCbData.mTextures[i].width = mTextures[mCurrentTextureIds[i]].width;
                    mPerDrawCbData.mTextures[i].height = mTextures[mCurrentTextureIds[i]].height;
                    mPerDrawCbData.mTextures[i].linear_filtering = mTextures[mCurrentTextureIds[i]].linear_filtering;
                    mPerDrawCbData.mTextures[i].mip_levels = mTextures[mCurrentTextureIds[i]].mip_levels;
                    mPerDrawCbData.mTextures[i].lod_bias = mMipLodBias;
                    mPerDrawCbData.mTextures[i].lod_mode = mMipLodMode;
                    textures_changed = true;
                }

                if (mLastSamplerStates[i].Get() != mTextures[mCurrentTextureIds[i]].sampler_state.Get()) {
                    mLastSamplerStates[i] = mTextures[mCurrentTextureIds[i]].sampler_state.Get();
                }
            }
            mContext->PSSetSamplers(i, 1, mTextures[mCurrentTextureIds[i]].sampler_state.GetAddressOf());
        }
    }

    if (mMipLodDirty) {
        for (auto& t : mPerDrawCbData.mTextures) {
            t.lod_bias = mMipLodBias;
            t.lod_mode = mMipLodMode;
        }
        mMipLodDirty = false;
        textures_changed = true;
    }

    // Set per-draw constant buffer
    if (textures_changed) {
        UploadPerDrawCb();
    }

    // G_ZS_PRIM: upload prim_depth cbuffer when it changed
    ApplyPrimDepthCb();

    // Set vertex buffer data

    D3D11_MAPPED_SUBRESOURCE ms;
    ZeroMemory(&ms, sizeof(D3D11_MAPPED_SUBRESOURCE));
    mContext->Map(mVertexBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms);
    memcpy(ms.pData, buf_vbo, buf_vbo_len * sizeof(float));
    mContext->Unmap(mVertexBuffer.Get(), 0);

    uint32_t stride = mShaderProgram->numFloats * sizeof(float);
    uint32_t offset = 0;

    if (mLastVertexBufferStride != stride) {
        mLastVertexBufferStride = stride;
        mContext->IASetVertexBuffers(0, 1, mVertexBuffer.GetAddressOf(), &stride, &offset);
    }

    if (mLastShaderProgram != mShaderProgram) {
        mLastShaderProgram = mShaderProgram;
        mContext->IASetInputLayout(mShaderProgram->input_layout.Get());
        mContext->VSSetShader(mShaderProgram->vertex_shader.Get(), 0, 0);
        mContext->PSSetShader(mShaderProgram->pixel_shader.Get(), 0, 0);

        if (mLastBlendState.Get() != mShaderProgram->blend_state.Get()) {
            mLastBlendState = mShaderProgram->blend_state.Get();
            mContext->OMSetBlendState(mShaderProgram->blend_state.Get(), 0, 0xFFFFFFFF);
        }
    }

    if (mLastPrimitaveTopology != D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) {
        mLastPrimitaveTopology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        mContext->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    }

    mContext->Draw(buf_vbo_num_tris * 3, 0);
}

// ---------------------------------------------------------------------------
// Static-geometry bake (fast/StaticMeshCache.h)
// ---------------------------------------------------------------------------

// Turn a generated shader into its transform-enabled twin by patching the two lines the vertex
// stage would otherwise pass straight through.
//
// This is a textual splice on the prism output rather than a new option in
// shaders/directx/default.shader.hlsl on purpose: that template is loaded from soh.o2r at
// runtime, so editing it means regenerating and redistributing the archive alongside the exe -
// a much bigger moving part than a prototype wants. Both markers are asserted rather than
// assumed; if either is missing the caller rejects the bake and the display list stays
// interpreted, so a template change degrades to "no speedup" and never to "wrong pixels".
//
// What the patched vertex stage does that the original did not:
//   * multiplies the (now object-space) position by the camera, and applies the DX11 0..1 depth
//     remap that GfxSpTri1 used to do per vertex on the CPU;
//   * recomputes the fog factor from the *unremapped* clip z/w (or, in world-unit fog, from clip w
//     alone, sturdy-bassoon#167) with the same clamp and the same
//     division-by-zero guard as GfxSpVertex, and takes the fog colour from the uniform - the
//     recorded fog bytes are dead weight (the record pass saw an identity matrix), which is why
//     fog changes need no rebake;
//   * lights each colour input in shadeMask (the SHADE inputs) from the normal a lit vertex was
//     recorded with, under the current lights - which is why light changes need no rebake either.
//     Only a vertex flagged lit in position.w is lit; an unlit one keeps its recorded colour;
//   * adds the draw's scroll offset to TEXEL0's texture coordinate (sturdy-bassoon#187 A1), and to
//     TEXEL1's in a program that samples it (#231, the second layer), from the second buffer,
//     StaticBakeAnimCB: xy and zw. A still draw's offset is 0;
//   * bends a vertex that carries a wind code in position.w, from the same buffer (wind in the
//     replay, #209 W1): along uWindB, or along its own direction at uWindB's length. A vertex
//     recorded without wind (w = 1 or 2) is not touched;
//   * fades every alpha input of a vertex that carries a wobble code in position.w, from the same
//     buffer (the wobble, sturdy-bassoon#216 W): result.inputN.a times StaticBakeWobble's factor. Only
//     a program with alpha has alpha inputs to fade. A vertex recorded without one is not touched.
static bool StaticBakePatchSource(std::string& src, bool hasFog, uint8_t shadeMask, bool samplesTexel0,
                                  bool samplesTexel1, bool hasAlpha, int numInputs, bool edgeTwin,
                                  bool skinned, bool smoothShade) {
    static const char* kPosMarker = "result.position = position;";
    static const char* kFogMarker = "result.fog = fog;";
    static const char* kUv0Marker = "result.uv0 = uv0;";
    static const char* kUv1Marker = "result.uv1 = uv1;";
    // The edge twin (sturdy-bassoon#230): the source is the FOG_EDGE program's, whose pixel stage reads fogEdge; the
    // recorded stream has no such float, so its vertex input goes and the vertex stage computes it instead.
    static const char* kFogEdgeInput = ", float fogEdge : FOGEDGE";
    static const char* kFogEdgeMarker = "result.fogEdge = fogEdge;";

    const size_t posAt = src.find(kPosMarker);
    if (posAt == std::string::npos) {
        return false;
    }
    if (hasFog && src.find(kFogMarker) == std::string::npos) {
        return false;
    }
    if (edgeTwin && (!hasFog || src.find(kFogEdgeInput) == std::string::npos ||
                    src.find(kFogEdgeMarker) == std::string::npos)) {
        return false;
    }
    // A program that samples TEXEL0 has to have its pass-through line, or a scrolling draw would
    // replay still while the interpreter scrolls it.
    if (samplesTexel0 && src.find(kUv0Marker) == std::string::npos) {
        return false;
    }
    if (samplesTexel1 && src.find(kUv1Marker) == std::string::npos) {
        return false;
    }

    const size_t vsAt = src.find("PSInput VSMain(");
    if (vsAt == std::string::npos) {
        return false;
    }

    // Member for member the layout of StaticBakeUniforms: HLSL starts every float4 and every array
    // element on a new 16-byte register, and packs the float2, uint and float between them into one.
    const std::string maxLights = std::to_string(STATIC_BAKE_MAX_DIR_LIGHTS);
    std::string cb = "cbuffer StaticBakeCB : register(b";
    cb += std::to_string(STATIC_BAKE_CB_SLOT);
    cb += ") {\n"
          "    row_major float4x4 uMVP;\n"
          "    float4 uFogColor;\n"
          "    float2 uFogParams;\n" // x = fog_mul, y = fog_offset
          "    uint uNumDirLights;\n"
          "    float uSmoothShade;\n" // picks the variant (sturdy-bassoon#360); no stage reads it
          "    float4 uAmbient;\n"
          "    float4 uLightDir[" +
          maxLights +
          "];\n"
          "    float4 uLightColor[" +
          maxLights +
          "];\n"
          "    float4 uFogWorld;\n" // sturdy-bassoon#167: x mul, y offset (over clip w), z 1 = world mode
          "    float4 uFogEdge;\n"  // sturdy-bassoon#169: x mul, y offset (over the distance past), z rect count
          "    float4 uFogEdgeModel[2];\n" // the modelview's world-x and world-z columns
          "    float4 uFogEdgeRects[" +
          std::to_string(FOG_BOUNDARY_MAX_RECTS) +
          "];\n" // {x0, z0, x1, z1}, world units
          "};\n\n";
    // StaticBakeAnimUniforms, member for member: four float4 registers.
    cb += "cbuffer StaticBakeAnimCB : register(b";
    cb += std::to_string(STATIC_BAKE_ANIM_CB_SLOT);
    cb += ") {\n"
          "    float4 uUvOffset;\n" // xy TEXEL0's scroll offset; zw TEXEL1's (#231)
          "    float4 uWindK;\n"    // wave vector (xyz), phase now (w); #209 W1
          "    float4 uWindB;\n"    // bend at weight 1 along the wind (xyz), ripple (w); #209 W1
          "    float4 uWobble;\n"   // cycle now (x), strength (y); #216 W
          "};\n\n";
    // The wobble's factor for a recorded w (#216 W), named after its mirror, the interpreter's
    // StaticBakeWobbleFactor, and computed in the same order: 1 for a code below
    // STATIC_BAKE_WOBBLE_W_CODE_BASE, wind's or none; otherwise 1 - strength x depth x (1 / 63) x
    // (1 - cos(2 pi (cycle + phase / 256))) / 2. The code above the base is (63 - depth) x 256 + phase
    // (#222), so a depth of 63, every code before #222, scales the strength by exactly 1. A list without
    // wobble vertices has uWobble at 0, so the factor is 1 there too.
    // The bend below splits wind's codes from the wobble's at the same value.
    const std::string wobbleFrom = std::to_string(STATIC_BAKE_WOBBLE_W_CODE_BASE) + ".0";
    cb += "float StaticBakeWobbleFactor(float w) {\n"
          "    float code = floor(w * 0.25);\n"
          "    if (code < " +
          wobbleFrom +
          ") { return 1.0; }\n"
          "    float rel = code - " +
          wobbleFrom +
          ";\n"
          "    float inv = floor(rel * (1.0 / 256.0));\n"
          "    float p = (rel - inv * 256.0) * (1.0 / 256.0);\n"
          "    float d = (63.0 - inv) * (1.0 / 63.0);\n"
          "    return 1.0 - uWobble.y * d * 0.5 * (1.0 - cos(6.28318531 * (uWobble.x + p)));\n"
          "}\n\n";

    // A skinned list (sturdy-bassoon#335): the block, StaticBakeSkin member for member, the poses, and the slot's
    // matrix as Interpreter::PaletteMatrix builds it, in its order: each of the slot's three rows blended between
    // the two poses, the 3x4 they make times the base, every element rounded to s15.16 as a matrix load is. The slot
    // is the code a recorded w carries, where a room's vertex carries a wind code; a cloth vertex's code holds its
    // slot and its cloth, above every slot (StaticBakeSkinCode, sturdy-bassoon#359). The four rows out are the
    // modelview's, so a vertex is x * r0 + y * r1 + z * r2 + r3.
    const std::string clothFrom = std::to_string(STATIC_BAKE_SKIN_CLOTH_CODE_BASE) + "u";
    const std::string clothSlots = std::to_string(STATIC_BAKE_SKIN_CLOTH_SLOTS) + "u";
    if (skinned) {
        cb += "cbuffer StaticBakeSkinCB : register(b";
        cb += std::to_string(STATIC_BAKE_SKIN_CB_SLOT);
        cb += ") {\n"
              "    row_major float4x4 uSkinBase;\n"
              "    float uSkinT;\n"
              "    uint uSkinPrevRow;\n"
              "    uint uSkinNowRow;\n"
              "    uint uSkinPad;\n"
              "};\n"
              "Buffer<float4> uSkinPoses : register(t" +
              std::to_string(STATIC_BAKE_SKIN_POSE_SLOT) +
              ");\n\n"
              "void StaticBakeSkinRows(float w, out float3 r0, out float3 r1, out float3 r2, out float3 r3) {\n"
              "    uint code = (uint)floor(w * 0.25);\n"
              "    uint s = 3 * (code < " +
              clothFrom + " ? code : (code - " + clothFrom + ") % " + clothSlots +
              ");\n"
              "    float4 o0 = uSkinPoses.Load(uSkinPrevRow + s);\n"
              "    float4 o1 = uSkinPoses.Load(uSkinPrevRow + s + 1);\n"
              "    float4 o2 = uSkinPoses.Load(uSkinPrevRow + s + 2);\n"
              "    float4 n0 = uSkinPoses.Load(uSkinNowRow + s);\n"
              "    float4 n1 = uSkinPoses.Load(uSkinNowRow + s + 1);\n"
              "    float4 n2 = uSkinPoses.Load(uSkinNowRow + s + 2);\n"
              "    precise float4 l0 = o0 + (n0 - o0) * uSkinT;\n"
              "    precise float4 l1 = o1 + (n1 - o1) * uSkinT;\n"
              "    precise float4 l2 = o2 + (n2 - o2) * uSkinT;\n"
              "    float3 b0 = uSkinBase[0].xyz;\n"
              "    float3 b1 = uSkinBase[1].xyz;\n"
              "    float3 b2 = uSkinBase[2].xyz;\n"
              "    precise float3 v0 = l0.x * b0 + l1.x * b1 + l2.x * b2;\n"
              "    precise float3 v1 = l0.y * b0 + l1.y * b1 + l2.y * b2;\n"
              "    precise float3 v2 = l0.z * b0 + l1.z * b1 + l2.z * b2;\n"
              "    precise float3 v3 = l0.w * b0 + l1.w * b1 + l2.w * b2 + uSkinBase[3].xyz;\n"
              "    r0 = trunc(v0 * 65536.0) * (1.0 / 65536.0);\n"
              "    r1 = trunc(v1 * 65536.0) * (1.0 / 65536.0);\n"
              "    r2 = trunc(v2 * 65536.0) * (1.0 / 65536.0);\n"
              "    r3 = trunc(v3 * 65536.0) * (1.0 / 65536.0);\n"
              "}\n\n";
    }

    if (shadeMask != 0 && skinned) {
        // The same sum as below, with CalculateNormalDir's step done here for the vertex's own slot: the light's
        // direction (uLightDir holds dir / 127, not a coefficient) through the transposed rows, normalised.
        cb += "float3 StaticBakeLight(float3 n, float3 r0, float3 r1, float3 r2) {\n"
              "    precise float3 c = uAmbient.rgb;\n"
              "    for (uint i = 0; i < uNumDirLights; i++) {\n"
              "        float3 d = uLightDir[i].xyz;\n"
              "        precise float3 k;\n"
              "        k.x = d.x * r0.x + d.y * r0.y + d.z * r0.z;\n"
              "        k.y = d.x * r1.x + d.y * r1.y + d.z * r1.z;\n"
              "        k.z = d.x * r2.x + d.y * r2.y + d.z * r2.z;\n"
              "        precise float len = sqrt(k.x * k.x + k.y * k.y + k.z * k.z);\n"
              "        k = k / len;\n"
              "        precise float intensity = n.x * k.x;\n"
              "        intensity = intensity + n.y * k.y;\n"
              "        intensity = intensity + n.z * k.z;\n"
              "        intensity = intensity / 127.0;\n"
              "        if (intensity > 0.0) {\n"
              "            c = trunc(c + intensity * uLightColor[i].rgb);\n"
              "        }\n"
              "    }\n"
              "    return min(c, 255.0) / 255.0;\n"
              "}\n\n";
    } else if (shadeMask != 0) {
        // GfxSpVertex's directional-light sum, in its own order and units: start from the ambient
        // bytes, add (n . dir) / 127 x colour per light that faces the vertex, truncating to a whole
        // number after each light, and clamp at 255. `precise` stops the compiler fusing or
        // reordering any of it, so each step rounds where the CPU's does. It does not make the GPU's
        // division bit-exact, so a vertex can still land one step away in a channel.
        cb += "float3 StaticBakeLight(float3 n) {\n"
              "    precise float3 c = uAmbient.rgb;\n"
              "    for (uint i = 0; i < uNumDirLights; i++) {\n"
              "        precise float intensity = n.x * uLightDir[i].x;\n"
              "        intensity = intensity + n.y * uLightDir[i].y;\n"
              "        intensity = intensity + n.z * uLightDir[i].z;\n"
              "        intensity = intensity / 127.0;\n"
              "        if (intensity > 0.0) {\n"
              "            c = trunc(c + intensity * uLightColor[i].rgb);\n"
              "        }\n"
              "    }\n"
              "    return min(c, 255.0) / 255.0;\n"
              "}\n\n";
    }
    if (smoothShade) {
        // Smooth shade (sturdy-bassoon#360): the light sum keeps its fractions, and the pixel stage dithers what the
        // render target would round away. The pattern (interleaved gradient noise) is fixed to the screen, so a face
        // holding still is still. A pixel already at a whole level keeps it.
        static const char* kTruncLine = "c = trunc(c + intensity * uLightColor[i].rgb);";
        static const char* kReturn = "return output;";
        const size_t truncAt = cb.find(kTruncLine);
        const size_t returnAt = src.find(kReturn, src.find("PSMain("));
        if (truncAt == std::string::npos || returnAt == std::string::npos) {
            return false;
        }
        cb.replace(truncAt, strlen(kTruncLine), "c = c + intensity * uLightColor[i].rgb;");
        src.insert(returnAt, "float bakeDither = frac(52.9829189 * frac(dot(floor(screenSpace.xy), "
                             "float2(0.06711056, 0.00583715))));\n"
                             "    output.color.rgb += (bakeDither - 0.5) * (0.99 / 255.0);\n    ");
    }
    src.insert(vsAt, cb);

    // Where colour input j's pass-through line ends (its `;`), within VSMain rather than PSMain, or npos when
    // the program has no such line. The lighting and the wobble each insert right after it.
    const auto passThroughEnd = [&](int j) {
        const size_t at = src.find("result.input" + std::to_string(j + 1) + " = ", vsAt + cb.size());
        return at == std::string::npos ? std::string::npos : src.find(';', at);
    };

    // Each SHADE input's pass-through line is `result.inputN = inputN;`, or
    // `result.inputN = float4(inputN, 1.0);` without alpha. Light it right after, from what it just
    // copied: for a lit vertex that is the normal in .rgb, with the vertex's own alpha untouched.
    // Recorded w is 1 or 2 plus 4 x a wind weight (STATIC_BAKE_WIND_W_SCALE), so the lit flag is
    // w mod 4. While no recording carries a weight this is exactly the old `w > 1.5`.
    static_assert(STATIC_BAKE_LIT_W == 2.0f, "the lit test below splits recorded w = 1 from w = 2");
    static_assert(STATIC_BAKE_WIND_W_SCALE == 4.0f, "the lit test and the bend below read w in steps of 4");
    for (int j = 0; (shadeMask >> j) != 0; j++) {
        if ((shadeMask & (1 << j)) == 0) {
            continue;
        }
        const std::string name = "result.input" + std::to_string(j + 1);
        const size_t end = passThroughEnd(j);
        if (end == std::string::npos) {
            return false;
        }
        src.insert(end + 1, "\n    if (fmod(position.w, 4.0) > 1.5) { " + name + ".rgb = StaticBakeLight(" + name +
                                (skinned ? ".rgb, skinR0, skinR1, skinR2); }" : ".rgb); }"));
    }

    // The wobble (#216 W): each alpha input's pass-through line, `result.inputN = inputN;` in a program with
    // alpha, gains a fade by the vertex's factor right after, as GfxSpTri1 multiplies the same value. Every
    // input, as the interpreter does: prim alpha fades (the import's translucent material reads it), and so
    // does the 1 a fogged material's shade alpha is forced to. The fog factor and its slot are untouched.
    if (hasAlpha) {
        for (int j = 0; j < numInputs; j++) {
            const std::string name = "result.input" + std::to_string(j + 1);
            const size_t end = passThroughEnd(j);
            if (end == std::string::npos) {
                return false;
            }
            src.insert(end + 1, "\n    " + name + ".a *= StaticBakeWobbleFactor(position.w);");
        }
    }

    // The scroll: the texture slides under triangles that never move. Added after the recorded,
    // already tile-normalised coordinate, which is what the interpreter's mirror adds it to as well.
    if (samplesTexel0) {
        const size_t uvAt = src.find(kUv0Marker, vsAt + cb.size());
        if (uvAt == std::string::npos) {
            return false;
        }
        src.replace(uvAt, strlen(kUv0Marker), "result.uv0 = uv0 + uUvOffset.xy;");
    }
    // And TEXEL1's (#231): the second layer of a two-layer material, at its own rate. A draw whose TEXEL1
    // holds still has zw 0, which leaves the coordinate as it was.
    if (samplesTexel1) {
        const size_t uvAt = src.find(kUv1Marker, vsAt + cb.size());
        if (uvAt == std::string::npos) {
            return false;
        }
        src.replace(uvAt, strlen(kUv1Marker), "result.uv1 = uv1 + uUvOffset.zw;");
    }

    // The bend (wind in the replay, #209 W1): a vertex whose recorded w carries a wind code moves by a
    // sine of time and its position, before the camera - GfxSpVertex's formula on the same unbent
    // position. The code is q + 256 x line (StaticBakeWindCode): weight q / 255; line 0 bends along the
    // wind (uWindB), 1-127 along that horizontal line of the list's own space at the same length. A
    // vertex recorded without wind has code 0 and is not touched, and nor does a wobble code (32768 and
    // up, #216 W), which is faded above rather than bent.
    static_assert(STATIC_BAKE_WIND_LINES == 127, "the bend below splits 180 degrees into 127 lines");
    std::string posCode = "float3 bakePos = position.xyz;\n"
                          "    float bakeCode = floor(position.w * 0.25);\n"
                          "    if (bakeCode > 0.0 && bakeCode < " +
                          wobbleFrom +
                          ") {\n"
                          "        float bakeDir = floor(bakeCode * (1.0 / 256.0));\n"
                          "        float bakeWt = (bakeCode - bakeDir * 256.0) * (1.0 / 255.0);\n"
                          "        float3 bakeBend = uWindB.xyz;\n"
                          "        if (bakeDir > 0.0) {\n"
                          "            float bakeA = (bakeDir - 1.0) * (3.14159265 / 127.0);\n"
                          "            bakeBend = length(uWindB.xyz) * float3(sin(bakeA), 0.0, cos(bakeA));\n"
                          "        }\n"
                          "        bakePos += bakeBend * (bakeWt * sin(dot(uWindK.xyz, position.xyz) + uWindK.w + "
                          "uWindB.w * bakeWt));\n"
                          "    }\n"
                          "    float4 bakeClip = mul(float4(bakePos, 1.0), uMVP);\n"
                          "    result.position = float4(bakeClip.x, bakeClip.y, "
                          "(bakeClip.z + bakeClip.w) * 0.5, bakeClip.w);";
    if (skinned) {
        // The code in w is the slot. The position goes through the slot's rows to world space, which is what the fog
        // below reads as bakePos (Replay hands a skinned list the identity for uFogEdgeModel). A cloth vertex
        // (sturdy-bassoon#359) then billows out from the body: StaticBakeClothBend, the interpreter's, on the wind
        // vectors Replay worked out for the identity.
        static_assert(STATIC_BAKE_CLOTH_DIRECTIONS == 16, "the bend below splits the circle into 16 ways out");
        posCode = "float3 skinR0, skinR1, skinR2, skinR3;\n"
                  "    StaticBakeSkinRows(position.w, skinR0, skinR1, skinR2, skinR3);\n"
                  "    precise float3 bakePos = position.x * skinR0 + position.y * skinR1 + position.z * skinR2 + "
                  "skinR3;\n"
                  "    uint bakeCode = (uint)floor(position.w * 0.25);\n"
                  "    if (bakeCode >= " +
                  clothFrom +
                  ") {\n"
                  "        uint bakeCloth = (bakeCode - " +
                  clothFrom + ") / " + clothSlots +
                  ";\n"
                  "        float bakeWt = (float)(bakeCloth % 256u) * (1.0 / 127.5);\n"
                  "        float bakeA = (float)(bakeCloth / 256u) * (6.28318531 / 16.0);\n"
                  "        float2 bakeOut = sin(bakeA) * skinR0.xz + cos(bakeA) * skinR2.xz;\n"
                  "        float bakeLen = length(bakeOut);\n"
                  "        if (bakeLen > 1.0e-9) {\n"
                  "            float bakeSwing = length(uWindB.xyz) * bakeWt * (1.0 + sin(dot(uWindK.xyz, bakePos) + "
                  "uWindK.w + uWindB.w * bakeWt));\n"
                  "            bakePos.xz += bakeOut / bakeLen * bakeSwing;\n"
                  "        }\n"
                  "    }\n"
                  "    float4 bakeClip = mul(float4(bakePos, 1.0), uMVP);\n"
                  "    result.position = float4(bakeClip.x, bakeClip.y, "
                  "(bakeClip.z + bakeClip.w) * 0.5, bakeClip.w);";
    }
    const size_t posAt2 = src.find(kPosMarker);
    src.replace(posAt2, strlen(kPosMarker), posCode);

    if (hasFog) {
        // Mirrors GfxSpVertex exactly, including the division-by-zero guard, the 0..255 clamp and
        // the floor: the interpreter stores the factor in a uint8_t colour channel, so the
        // quantization is part of the picture, not an artefact of it. World-unit fog
        // (sturdy-bassoon#167) is the same line over the guarded clip w, the view depth, as GfxSpVertex's.
        // Boundary fog (sturdy-bassoon#169) is GfxSpVertex's next line in its order: the bent position to world
        // x and z through the modelview's columns, each rectangle's per-axis gap, the hypotenuse, the least of
        // them, the ramp, and the larger of it and the depth fog before the clamp. Replay leaves uFogEdge.z at
        // 0 outside world-unit fog, so the term never draws then.
        std::string fogCode = "float bakeW = abs(bakeClip.w) < 0.001 ? 0.001 : bakeClip.w;\n"
                              "        float bakeWinv = 1.0 / bakeW;\n"
                              "        if (bakeWinv < 0.0) { bakeWinv = 32767.0; }\n"
                              "        float bakeFogIn = uFogWorld.z > 0.5 ? bakeW * uFogWorld.x + uFogWorld.y\n"
                              "            : bakeClip.z * bakeWinv * uFogParams.x + uFogParams.y;\n"
                              "        if (uFogEdge.z > 0.5) {\n"
                              "            float4 bakeP = float4(bakePos, 1.0);\n"
                              "            float2 bakeXZ = float2(dot(bakeP, uFogEdgeModel[0]), dot(bakeP, uFogEdgeModel[1]));\n"
                              "            float bakeDist = 3.0e38;\n"
                              "            uint bakeRects = (uint)uFogEdge.z;\n"
                              "            for (uint bakeI = 0; bakeI < bakeRects; bakeI++) {\n"
                              "                float2 bakeGap = max(max(uFogEdgeRects[bakeI].xy - bakeXZ, bakeXZ - uFogEdgeRects[bakeI].zw), 0.0);\n"
                              "                bakeDist = min(bakeDist, sqrt(bakeGap.x * bakeGap.x + bakeGap.y * bakeGap.y));\n"
                              "            }\n"
                              "            bakeFogIn = max(bakeFogIn, bakeDist * uFogEdge.x + uFogEdge.y);\n"
                              "        }\n"
                              "        float bakeFog = floor(clamp(bakeFogIn, 0.0, 255.0)) / 255.0;\n"
                              "        result.fog = float4(uFogColor.rgb, bakeFog);";
        if (edgeTwin) {
            // The edge twin (sturdy-bassoon#230): GfxSpVertex's fogEdge - the ramp alone, clamped and floored like
            // the total, so it never exceeds result.fog.a. The plain twin's text above is left exactly as it was.
            static const char* kRampLine = "bakeFogIn = max(bakeFogIn, bakeDist * uFogEdge.x + uFogEdge.y);";
            static const char* kEdgeIf = "if (uFogEdge.z > 0.5) {";
            fogCode.replace(fogCode.find(kRampLine), strlen(kRampLine),
                            "bakeEdgeIn = bakeDist * uFogEdge.x + uFogEdge.y;\n"
                            "            bakeFogIn = max(bakeFogIn, bakeEdgeIn);");
            fogCode.insert(fogCode.find(kEdgeIf), "float bakeEdgeIn = 0.0;\n        ");
            fogCode += "\n        result.fogEdge = floor(clamp(bakeEdgeIn, 0.0, 255.0)) / 255.0;";
            src.erase(src.find(kFogEdgeInput), strlen(kFogEdgeInput));
            src.erase(src.find(kFogEdgeMarker), strlen(kFogEdgeMarker));
        }
        const size_t fogAt = src.find(kFogMarker);
        src.replace(fogAt, strlen(kFogMarker), fogCode);
    }
    return true;
}

struct ShaderProgramD3D11* GfxRenderingAPIDX11::LookupOrCreateStaticShader(struct ShaderProgramD3D11* base,
                                                                           uint8_t shadeMask, bool edgeTwin,
                                                                           bool skinned, bool smoothShade) {
    const auto key =
        std::make_tuple(base->shader_id0, (uint32_t)base->shader_id1, shadeMask, edgeTwin, skinned, smoothShade);
    auto it = mStaticShaderPool.find(key);
    if (it != mStaticShaderPool.end()) {
        // A failed compile leaves a program with no vertex shader; remember that rather than
        // retrying (and re-messageboxing) on every frame.
        return it->second.vertex_shader ? &it->second : nullptr;
    }

    CCFeatures cc_features;
    gfx_cc_get_features(base->shader_id0, base->shader_id1, &cc_features);
    // The edge twin (sturdy-bassoon#230) is generated as the FOG_EDGE program, for its pixel stage, but keeps the
    // base's input layout and stride: the recorded stream has no edge float (a record pass never sets the option).
    const CCFeatures layoutFeatures = cc_features;
    cc_features.opt_fog_edge = edgeTwin && cc_features.opt_fog;
    if (edgeTwin && !cc_features.opt_fog_edge) {
        return nullptr;
    }

    // Filtered the way its base was, not the way the current mode says: a SetTextureFilter after the
    // base was built does not rebuild it, and the twin has to draw what the base would have drawn.
    size_t numFloats;
    std::string source =
        gfx_direct3d_common_build_shader(numFloats, cc_features, false, base->threePointFiltering, mSrgbMode);
    if (edgeTwin) {
        numFloats = base->numFloats;
    }

    struct ShaderProgramD3D11* prg = &mStaticShaderPool[key];
    prg->threePointFiltering = base->threePointFiltering;
    if ((shadeMask >> cc_features.numInputs) != 0) {
        // The recorder named a colour input this program does not have: a recording bug, not a
        // template one, so there is no vertex stage worth dumping.
        SPDLOG_ERROR("[staticbake] shade mask {:#x} names an input past the {} of shader {:#x}/{:#x}; it will stay "
                     "interpreted",
                     shadeMask, cc_features.numInputs, base->shader_id0, base->shader_id1);
        return nullptr;
    }
    if (!StaticBakePatchSource(source, cc_features.opt_fog, shadeMask, cc_features.usedTextures[0],
                               cc_features.usedTextures[1], cc_features.opt_alpha, cc_features.numInputs, edgeTwin,
                               skinned, smoothShade)) {
        // Dump the vertex stage as generated, so a template change that moves the markers is one
        // log read to diagnose rather than a rebuild.
        const size_t at = source.find("VSMain");
        SPDLOG_ERROR("[staticbake] generated HLSL did not carry the expected vertex-stage markers; "
                     "shader {:#x}/{:#x} (shade mask {:#x}) will stay interpreted. Vertex stage as generated:\n{}",
                     base->shader_id0, base->shader_id1, shadeMask,
                     at == std::string::npos ? source.substr(0, 600) : source.substr(at, 900));
        return nullptr;
    }

    // BuildShaderProgram signals a compile failure by throwing, and this runs from inside the render
    // loop - letting it escape would crash rather than degrade. The contract here is no-bake, never
    // wrong pixels, so a patched stage that will not compile just drops back to interpreted.
    try {
        BuildShaderProgram(prg, source, layoutFeatures, base->shader_id0, base->shader_id1, numFloats);
    } catch (...) {
        SPDLOG_ERROR("[staticbake] patched shader failed to compile; shader {:#x}/{:#x} will stay interpreted",
                     base->shader_id0, base->shader_id1);
        return nullptr;
    }
    // Reaching here means the twin is complete. Its input layout came from the same cc_features as
    // the original, so the recorded vertex stream still parses byte for byte.
    return prg;
}

bool GfxRenderingAPIDX11::SupportsStaticBake() {
    // The recorded payload keeps the interpreter's own clip conventions, and the patched vertex
    // shader hard-codes the matching ones. GetClipParameters() is a compile-time constant for this
    // backend ({ z 0..1, no Y flip }); assert it rather than trusting the comment.
    const GfxClipParameters clip = GetClipParameters();
    return clip.z_is_from_0_to_1 && !clip.invertY;
}

uint32_t GfxRenderingAPIDX11::CreateStaticBuffer(const void* data, size_t sizeBytes) {
    if (data == nullptr || sizeBytes == 0) {
        return 0;
    }

    D3D11_BUFFER_DESC desc;
    ZeroMemory(&desc, sizeof(desc));
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.ByteWidth = (UINT)sizeBytes;
    desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    desc.CPUAccessFlags = 0;
    desc.MiscFlags = 0;

    D3D11_SUBRESOURCE_DATA init;
    ZeroMemory(&init, sizeof(init));
    init.pSysMem = data;

    ComPtr<ID3D11Buffer> buffer;
    if (FAILED(mDevice->CreateBuffer(&desc, &init, buffer.GetAddressOf()))) {
        SPDLOG_ERROR("[staticbake] failed to create a {} byte static vertex buffer", sizeBytes);
        return 0;
    }

    if (mStaticBuffers.empty()) {
        mStaticBuffers.emplace_back(nullptr); // id 0 is reserved for "no buffer"
    }
    // Reuse a slot freed by DeleteStaticBuffer before growing: a scene change frees every buffer,
    // so without this the vector would grow by one room per load for the life of the process.
    for (size_t i = 1; i < mStaticBuffers.size(); i++) {
        if (!mStaticBuffers[i]) {
            mStaticBuffers[i] = buffer;
            return (uint32_t)i;
        }
    }
    mStaticBuffers.emplace_back(buffer);
    return (uint32_t)(mStaticBuffers.size() - 1);
}

void GfxRenderingAPIDX11::DeleteStaticBuffer(uint32_t bufferId) {
    if (bufferId != 0 && bufferId < mStaticBuffers.size()) {
        mStaticBuffers[bufferId].Reset();
    }
}

bool GfxRenderingAPIDX11::PrepareStaticShader(struct ShaderProgram* prg, uint8_t shadeMask) {
    if (prg == nullptr) {
        return false;
    }
    return LookupOrCreateStaticShader((struct ShaderProgramD3D11*)prg, shadeMask, false, mStaticSkin != nullptr) !=
           nullptr;
}

void GfxRenderingAPIDX11::SetStaticBakeSkin(const StaticBakeSkin* skin) {
    mStaticSkin = skin;
}

// The poses (sturdy-bassoon#335): once a palette set, every NPC's in one dynamic buffer the vertex stage reads by row.
// It grows to the largest set sent, by half again, so a scene filling up does not recreate it every tick.
bool GfxRenderingAPIDX11::UploadStaticBakeSkinPoses(const float* data, size_t rows) {
    if (rows == 0) {
        return true;
    }
    if (rows > mStaticSkinPoseRows) {
        const size_t want = rows + rows / 2;
        D3D11_BUFFER_DESC desc;
        ZeroMemory(&desc, sizeof(desc));
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.ByteWidth = (UINT)(want * 4 * sizeof(float));
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        Microsoft::WRL::ComPtr<ID3D11Buffer> buffer;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
        D3D11_SHADER_RESOURCE_VIEW_DESC view;
        ZeroMemory(&view, sizeof(view));
        view.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        view.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        view.Buffer.FirstElement = 0;
        view.Buffer.NumElements = (UINT)want;
        if (FAILED(mDevice->CreateBuffer(&desc, nullptr, buffer.GetAddressOf())) ||
            FAILED(mDevice->CreateShaderResourceView(buffer.Get(), &view, srv.GetAddressOf()))) {
            SPDLOG_ERROR("[staticbake] could not create the skinned poses' buffer ({} rows)", want);
            return false;
        }
        mStaticSkinPoses = buffer;
        mStaticSkinPosesSrv = srv;
        mStaticSkinPoseRows = want;
    }
    D3D11_MAPPED_SUBRESOURCE ms;
    ZeroMemory(&ms, sizeof(ms));
    if (FAILED(mContext->Map(mStaticSkinPoses.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
        return false;
    }
    memcpy(ms.pData, data, rows * 4 * sizeof(float));
    mContext->Unmap(mStaticSkinPoses.Get(), 0);
    return true;
}

uint8_t GfxRenderingAPIDX11::GetShaderNumFloats(struct ShaderProgram* prg) {
    return prg == nullptr ? 0 : ((struct ShaderProgramD3D11*)prg)->numFloats;
}

// Why a reference to the objects is enough: UploadTexture and SetSamplerParameters never write into
// an existing texture, view or sampler - they create new ones into the id's slot
// (ReleaseAndGetAddressOf / Reset). So once a baked draw holds the objects, whatever the texture
// cache later does to that id replaces the cache's reference and leaves ours alone. The cost is VRAM
// the cache no longer counts: a texture the cache has let go stays resident while a bake holds it.
uint32_t GfxRenderingAPIDX11::HoldStaticTexture(int slot) {
    if (slot < 0 || slot >= STATIC_BAKE_TEXTURE_SLOTS) {
        return 0;
    }
    const uint32_t id = mCurrentTextureIds[slot];
    if (id >= mTextures.size() || !mTextures[id].resource_view) {
        return 0;
    }
    const TextureData& td = mTextures[id];
    // The filter flag is part of what a hold is, not just the objects: under three-point filtering
    // every sampler is a point sampler, and D3D11 hands back the same object for the same
    // description, so a point and a bilinear batch of one texture share both objects and differ only
    // in the flag the three-point shader branches on.
    const auto key = std::make_tuple((void*)td.resource_view.Get(), (void*)td.sampler_state.Get(), td.linear_filtering);
    auto it = mStaticTextureIndex.find(key);
    if (it != mStaticTextureIndex.end()) {
        mStaticTextures[it->second].refs++;
        return it->second;
    }

    if (mStaticTextures.empty()) {
        mStaticTextures.emplace_back(); // handle 0 is reserved for "nothing bound"
    }
    uint32_t handle = 0;
    for (uint32_t i = 1; i < mStaticTextures.size(); i++) {
        if (mStaticTextures[i].refs == 0) {
            handle = i;
            break;
        }
    }
    if (handle == 0) {
        mStaticTextures.emplace_back();
        handle = (uint32_t)(mStaticTextures.size() - 1);
    }
    StaticTextureHoldDX11& hold = mStaticTextures[handle];
    hold.view = td.resource_view;
    hold.sampler = td.sampler_state;
    hold.width = td.width;
    hold.height = td.height;
    hold.linearFiltering = td.linear_filtering;
    hold.mipLevels = td.mip_levels;
    hold.refs = 1;
    mStaticTextureIndex.emplace(key, handle);
    return handle;
}

void GfxRenderingAPIDX11::ReleaseStaticTexture(uint32_t handle) {
    if (handle == 0 || handle >= mStaticTextures.size() || mStaticTextures[handle].refs == 0) {
        return;
    }
    StaticTextureHoldDX11& hold = mStaticTextures[handle];
    if (--hold.refs != 0) {
        return;
    }
    mStaticTextureIndex.erase(std::make_tuple((void*)hold.view.Get(), (void*)hold.sampler.Get(), hold.linearFiltering));
    hold.view.Reset();
    hold.sampler.Reset();
}

// The interpreted path's binding loop (DrawTriangles), fed from the draw's held objects instead of
// the texture cache's current ids. The memos are left saying what is really bound, so the next
// interpreted draw rebinds exactly the slots whose texture differs - and PerDrawCB's shadow is
// written the same way, so it keeps describing whatever is bound whichever path bound it.
void GfxRenderingAPIDX11::BindStaticTextures(const StaticBakeDraw& draw, const struct ShaderProgramD3D11* variant) {
    bool anyUsed = false;
    for (int i = 0; i < STATIC_BAKE_TEXTURE_SLOTS; i++) {
        if (!variant->usedTextures[i]) {
            continue;
        }
        anyUsed = true;
        const uint32_t handle = draw.textures[i];
        const StaticTextureHoldDX11* hold =
            (handle != 0 && handle < mStaticTextures.size() && mStaticTextures[handle].refs != 0)
                ? &mStaticTextures[handle]
                : nullptr;
        ID3D11ShaderResourceView* view = hold != nullptr ? hold->view.Get() : nullptr;
        ID3D11SamplerState* sampler = hold != nullptr ? hold->sampler.Get() : nullptr;
        if (mLastResourceViews[i].Get() != view) {
            mContext->PSSetShaderResources(i, 1, &view);
            mLastResourceViews[i] = view;
        }
        mContext->PSSetSamplers(i, 1, &sampler);
        mLastSamplerStates[i] = sampler;

        PerDrawCB::Texture& cb = mPerDrawCbData.mTextures[i];
        cb.width = hold != nullptr ? hold->width : 0;
        cb.height = hold != nullptr ? hold->height : 0;
        cb.linear_filtering = hold != nullptr && hold->linearFiltering ? 1 : 0;
        cb.mip_levels = hold != nullptr ? hold->mipLevels : 1;
        cb.lod_bias = mMipLodBias;
        cb.lod_mode = mMipLodMode;
    }
    // Uploaded whether or not this program reads it: the next interpreted draw decides by the current
    // filter mode rather than its program's, and skips the upload when its view is unchanged. The
    // compare inside makes an unchanged buffer free.
    if (anyUsed) {
        UploadPerDrawCb();
    }
}

bool GfxRenderingAPIDX11::UploadStaticBakeCb(ComPtr<ID3D11Buffer>& cb, void* shadow, bool& valid, const void* data,
                                             UINT size) {
    if (!cb) {
        D3D11_BUFFER_DESC desc;
        ZeroMemory(&desc, sizeof(desc));
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.ByteWidth = size;
        desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(mDevice->CreateBuffer(&desc, nullptr, cb.GetAddressOf()))) {
            SPDLOG_ERROR("[staticbake] failed to create a {} byte vertex-stage constant buffer", size);
            return false;
        }
        valid = false;
    }

    // Nothing else writes these buffers, so what one last received is what it holds.
    if (!valid || memcmp(shadow, data, size) != 0) {
        D3D11_MAPPED_SUBRESOURCE ms;
        ZeroMemory(&ms, sizeof(ms));
        if (FAILED(mContext->Map(cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
            // Skipping the draw beats drawing with stale lights. Once is enough to say so: this
            // runs per draw, every frame.
            static bool sReported = false;
            if (!sReported) {
                SPDLOG_ERROR("[staticbake] could not map a vertex-stage constant buffer; baked draws are skipped");
                sReported = true;
            }
            valid = false;
            return false;
        }
        memcpy(ms.pData, data, size);
        mContext->Unmap(cb.Get(), 0);
        memcpy(shadow, data, size);
        valid = true;
    }
    return true;
}

void GfxRenderingAPIDX11::DrawStaticTriangles(const StaticBakeDraw& draw, const StaticBakeUniforms& uniforms,
                                              const StaticBakeAnimUniforms& anim) {
    const uint32_t bufferId = draw.bufferId;
    if (bufferId == 0 || bufferId >= mStaticBuffers.size() || !mStaticBuffers[bufferId] || draw.numTris == 0) {
        return;
    }
    // The edge layer (sturdy-bassoon#230), on the interpreter's gate read from the same state: sky fog bound with
    // scope edge, and a boundary term in the uniforms (Replay fills its count only under world-unit fog). A program
    // without fog has no edge twin. An edge twin that will not build falls back to the plain one, whose fog keeps its
    // colour - today's picture.
    const bool edgeTwin = mPerFrameCbData.sky_fog_mode != SKY_FOG_OFF &&
                         mPerFrameCbData.sky_fog_scope == SKY_FOG_SCOPE_EDGE && uniforms.fogEdge[2] > 0.5f &&
                         (((struct ShaderProgramD3D11*)draw.prg)->shader_id1 & SHADER_OPT(FOG)) != 0;
    const bool skinned = mStaticSkin != nullptr;
    // A smooth list's lit draws only (sturdy-bassoon#360): an unlit one has no light to smooth. A smooth variant that
    // will not build falls back to the stepped one, which the recorder checked (PrepareStaticShader).
    bool smoothShade = uniforms.smoothShade > 0.5f && draw.shadeMask != 0 && !skinned;
    struct ShaderProgramD3D11* const base = (struct ShaderProgramD3D11*)draw.prg;
    if (smoothShade && LookupOrCreateStaticShader(base, draw.shadeMask, false, false, true) == nullptr) {
        smoothShade = false;
    }
    struct ShaderProgramD3D11* variant = nullptr;
    if (edgeTwin) {
        variant = LookupOrCreateStaticShader(base, draw.shadeMask, true, skinned, smoothShade);
        if (variant != nullptr) {
            SkyFogNoteEdgeBakedDraw();
        }
    }
    if (variant == nullptr) {
        variant = LookupOrCreateStaticShader(base, draw.shadeMask, false, skinned, smoothShade);
    }
    if (variant == nullptr) {
        return;
    }
    // A skinned draw (sturdy-bassoon#335): its block, re-sent only when it changes (once an NPC a frame), and the poses.
    if (skinned) {
        if (!mStaticSkinPosesSrv ||
            !UploadStaticBakeCb(mStaticSkinCb, &mStaticSkinCbData, mStaticSkinCbValid, mStaticSkin,
                                sizeof(StaticBakeSkin))) {
            return;
        }
        mContext->VSSetConstantBuffers(STATIC_BAKE_SKIN_CB_SLOT, 1, mStaticSkinCb.GetAddressOf());
        mContext->VSSetShaderResources(STATIC_BAKE_SKIN_POSE_SLOT, 1, mStaticSkinPosesSrv.GetAddressOf());
    }

    ApplyDepthAndRasterState();
    ApplyStaticRasterState(draw.cullMode, draw.zmodeDecal);
    BindStaticTextures(draw, variant);
    ApplyPrimDepthCb();

    if (!UploadStaticBakeCb(mStaticBakeCb, &mStaticBakeCbData, mStaticBakeCbValid, &uniforms,
                            sizeof(StaticBakeUniforms)) ||
        !UploadStaticBakeCb(mStaticBakeAnimCb, &mStaticBakeAnimCbData, mStaticBakeAnimCbValid, &anim,
                            sizeof(StaticBakeAnimUniforms))) {
        return;
    }
    static_assert(STATIC_BAKE_ANIM_CB_SLOT == STATIC_BAKE_CB_SLOT + 1, "both buffers bind in one call");
    ID3D11Buffer* const cbs[2] = { mStaticBakeCb.Get(), mStaticBakeAnimCb.Get() };
    mContext->VSSetConstantBuffers(STATIC_BAKE_CB_SLOT, 2, cbs);

    const uint32_t stride = variant->numFloats * sizeof(float);
    const uint32_t offset = (uint32_t)draw.byteOffset;
    mContext->IASetVertexBuffers(0, 1, mStaticBuffers[bufferId].GetAddressOf(), &stride, &offset);
    mContext->IASetInputLayout(variant->input_layout.Get());
    mContext->VSSetShader(variant->vertex_shader.Get(), 0, 0);
    mContext->PSSetShader(variant->pixel_shader.Get(), 0, 0);
    mContext->OMSetBlendState(variant->blend_state.Get(), 0, 0xFFFFFFFF);

    if (mLastPrimitaveTopology != D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) {
        mLastPrimitaveTopology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        mContext->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    }

    mContext->Draw((UINT)(draw.numTris * 3), 0);

    // Everything this draw bound behind the interpreted path's back has to be forgotten, or the
    // next interpreted DrawTriangles will skip a rebind it actually needs and read the wrong
    // buffer through the wrong shader. Stride 0 is not a legal stride, so it reads as "unknown".
    // (The texture memos need no reset: BindStaticTextures left them true.)
    mLastVertexBufferStride = 0;
    mLastShaderProgram = nullptr;
    mLastBlendState.Reset();
}

void GfxRenderingAPIDX11::OnResize() {
    // create_render_target_views(true);
}

// The GPU frame timer behind gpu_ms (PerfCounters.h, frame detail only). A ring of query sets, one per frame:
// a TIMESTAMP_DISJOINT query bracketing a begin and an end TIMESTAMP, begun in StartFrame and ended in EndFrame
// before its Flush. Results are read a few frames later with DONOTFLUSH, so the CPU never waits on the GPU: a set
// whose result is not ready stays pending, and with every set pending the frame goes untimed (gpuSkipped). A
// disjoint interval (the GPU clock changed mid-frame) is dropped and counted the same way.
//
// Elapsed GPU time includes any stretch where the GPU sat idle waiting for the CPU's commands, so it over-reads a
// CPU-bound frame. It does not cover the depth readback's copy, which runs between frames. Switched off and on
// again, the first interval also collects the frames still pending from before.
//
// The anonymous namespace makes everything in it private to this file. `(std::max)` in parentheses keeps the
// Windows headers' `max` macro from expanding it.
namespace {
constexpr int kGpuTimerSlots = 6;
struct GpuTimerSlot {
    ComPtr<ID3D11Query> disjoint;
    ComPtr<ID3D11Query> begin;
    ComPtr<ID3D11Query> end;
    enum State { Free, Open, Pending } state = Free;
};
GpuTimerSlot sGpuTimerSlots[kGpuTimerSlots];
bool sGpuTimerCreated = false;
bool sGpuTimerFailed = false; // a query could not be created: the timer stays off for the session
int sGpuTimerNext = 0;        // the slot the next frame opens
int sGpuTimerOldest = 0;      // the oldest slot that may be pending
int sGpuTimerOpen = -1;       // the slot this frame opened, or -1

// Reads every pending slot whose result is ready, oldest first, and stops at the first that is not.
void GpuTimerCollect(ID3D11DeviceContext* ctx) {
    while (sGpuTimerSlots[sGpuTimerOldest].state == GpuTimerSlot::Pending) {
        GpuTimerSlot& s = sGpuTimerSlots[sGpuTimerOldest];
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj;
        UINT64 t0 = 0;
        UINT64 t1 = 0;
        if (ctx->GetData(s.disjoint.Get(), &dj, sizeof(dj), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK ||
            ctx->GetData(s.begin.Get(), &t0, sizeof(t0), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK ||
            ctx->GetData(s.end.Get(), &t1, sizeof(t1), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) {
            return;
        }
        if (dj.Disjoint || dj.Frequency == 0 || t1 < t0) {
            gPerfCounters.gpuSkipped++;
        } else {
            const double ms = (double)(t1 - t0) * 1000.0 / (double)dj.Frequency;
            gPerfCounters.gpuMs += ms;
            gPerfCounters.gpuFrames++;
            gPerfCounters.gpuMaxMs = (std::max)(gPerfCounters.gpuMaxMs, ms);
        }
        s.state = GpuTimerSlot::Free;
        sGpuTimerOldest = (sGpuTimerOldest + 1) % kGpuTimerSlots;
    }
}

// Opens this frame's slot. If StartFrame is reached again before EndFrame (Interpreter::Run and RunGuiOnly each
// call it), the slot already open covers it.
void GpuTimerBeginFrame(ID3D11Device* device, ID3D11DeviceContext* ctx) {
    if (!sGpuTimerCreated) {
        sGpuTimerCreated = true;
        const D3D11_QUERY_DESC disjointDesc = { D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
        const D3D11_QUERY_DESC stampDesc = { D3D11_QUERY_TIMESTAMP, 0 };
        for (GpuTimerSlot& s : sGpuTimerSlots) {
            if (FAILED(device->CreateQuery(&disjointDesc, s.disjoint.GetAddressOf())) ||
                FAILED(device->CreateQuery(&stampDesc, s.begin.GetAddressOf())) ||
                FAILED(device->CreateQuery(&stampDesc, s.end.GetAddressOf()))) {
                sGpuTimerFailed = true;
            }
        }
    }
    if (sGpuTimerFailed || sGpuTimerOpen >= 0) {
        return;
    }
    GpuTimerCollect(ctx);
    GpuTimerSlot& s = sGpuTimerSlots[sGpuTimerNext];
    if (s.state != GpuTimerSlot::Free) {
        gPerfCounters.gpuSkipped++;
        return;
    }
    ctx->Begin(s.disjoint.Get());
    ctx->End(s.begin.Get()); // a timestamp query has no Begin: End records the time
    s.state = GpuTimerSlot::Open;
    sGpuTimerOpen = sGpuTimerNext;
    sGpuTimerNext = (sGpuTimerNext + 1) % kGpuTimerSlots;
}

// Closes the frame's slot. Runs whether or not frame detail is still on, so a slot opened before the
// switch went off is never left open.
void GpuTimerEndFrame(ID3D11DeviceContext* ctx) {
    if (sGpuTimerOpen < 0) {
        return;
    }
    GpuTimerSlot& s = sGpuTimerSlots[sGpuTimerOpen];
    ctx->End(s.end.Get());
    ctx->End(s.disjoint.Get());
    s.state = GpuTimerSlot::Pending;
    sGpuTimerOpen = -1;
}
} // namespace

void GfxRenderingAPIDX11::StartFrame() {
    if (gPerfFrameDetail) {
        GpuTimerBeginFrame(mDevice.Get(), mContext.Get());
    }

    // Set per-frame constant buffer
    ID3D11Buffer* buffers[3] = { mPerFrameCb.Get(), mPerDrawCb.Get(), mPerPrimDepthCb.Get() };
    mContext->PSSetConstantBuffers(0, 3, buffers);

    mPerFrameCbData.noise_frame++;
    if (mPerFrameCbData.noise_frame > 150) {
        // No high values, as noise starts to look ugly
        mPerFrameCbData.noise_frame = 0;
    }
}

void GfxRenderingAPIDX11::EndFrame() {
    GpuTimerEndFrame(mContext.Get());
    mContext->Flush();
}

void GfxRenderingAPIDX11::FinishRender() {
}

int GfxRenderingAPIDX11::CreateFramebuffer() {
    uint32_t texture_id = NewTexture();
    TextureData& t = mTextures[texture_id];

    size_t index = mFrameBuffers.size();
    mFrameBuffers.resize(mFrameBuffers.size() + 1);
    FramebufferDX11& data = mFrameBuffers.back();
    data.texture_id = texture_id;

    uint32_t tile = 0;
    uint32_t saved = mCurrentTextureIds[tile];
    mCurrentTextureIds[tile] = texture_id;
    SetSamplerParameters(0, true, G_TX_WRAP, G_TX_WRAP);
    mCurrentTextureIds[tile] = saved;

    return (int)index;
}

void GfxRenderingAPIDX11::UpdateFramebufferParameters(int fb_id, uint32_t width, uint32_t height, uint32_t msaa_level,
                                                      bool opengl_invertY, bool render_target, bool has_depth_buffer,
                                                      bool can_extract_depth) {
    FramebufferDX11& fb = mFrameBuffers[fb_id];
    TextureData& tex = mTextures[fb.texture_id];

    width = ((width) > (1U) ? (width) : (1U));
    height = ((height) > (1U) ? (height) : (1U));
    // We can't use MSAA the way we are using it on feature level 10_0 hardware, so disable it altogether.
    msaa_level = mFeatureLevel < D3D_FEATURE_LEVEL_10_1 ? 1 : msaa_level;
    while (msaa_level > 1 && mMsaaNumQualityLevels[msaa_level - 1] == 0) {
        --msaa_level;
    }

    bool diff = tex.width != width || tex.height != height || fb.msaa_level != msaa_level;

    if (diff || (fb.render_target_view.Get() != nullptr) != render_target) {
        if (fb_id != 0) {
            D3D11_TEXTURE2D_DESC texture_desc;
            texture_desc.Width = width;
            texture_desc.Height = height;
            texture_desc.Usage = D3D11_USAGE_DEFAULT;
            texture_desc.BindFlags =
                (msaa_level <= 1 ? D3D11_BIND_SHADER_RESOURCE : 0) | (render_target ? D3D11_BIND_RENDER_TARGET : 0);
            texture_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            texture_desc.CPUAccessFlags = 0;
            texture_desc.MiscFlags = 0;
            texture_desc.ArraySize = 1;
            texture_desc.MipLevels = 1;
            texture_desc.SampleDesc.Count = msaa_level;
            texture_desc.SampleDesc.Quality = 0;

            ThrowIfFailed(mDevice->CreateTexture2D(&texture_desc, nullptr, tex.texture.ReleaseAndGetAddressOf()));

            if (msaa_level <= 1) {
                ThrowIfFailed(mDevice->CreateShaderResourceView(tex.texture.Get(), nullptr,
                                                                tex.resource_view.ReleaseAndGetAddressOf()));
            }
        } else if (diff || (render_target && tex.texture.Get() == nullptr)) {
            DXGI_SWAP_CHAIN_DESC1 desc1;
            IDXGISwapChain1* swap_chain = mWindowBackend->GetSwapChain();
            ThrowIfFailed(swap_chain->GetDesc1(&desc1));
            if (desc1.Width != width || desc1.Height != height) {
                fb.render_target_view.Reset();
                tex.texture.Reset();
                ThrowIfFailed(swap_chain->ResizeBuffers(0, width, height, DXGI_FORMAT_UNKNOWN, desc1.Flags));
            }
            ThrowIfFailed(
                swap_chain->GetBuffer(0, __uuidof(ID3D11Texture2D), (LPVOID*)tex.texture.ReleaseAndGetAddressOf()));
        }
        if (render_target) {
            ThrowIfFailed(mDevice->CreateRenderTargetView(tex.texture.Get(), nullptr,
                                                          fb.render_target_view.ReleaseAndGetAddressOf()));
        }

        tex.width = width;
        tex.height = height;
    }

    if (has_depth_buffer &&
        (diff || !fb.has_depth_buffer || (fb.depth_stencil_srv.Get() != nullptr) != can_extract_depth)) {
        fb.depth_stencil_srv.Reset();
        CreateDepthStencilObjects(width, height, msaa_level, fb.depth_stencil_view.ReleaseAndGetAddressOf(),
                                  can_extract_depth ? fb.depth_stencil_srv.GetAddressOf() : nullptr);
    }
    if (!has_depth_buffer) {
        fb.depth_stencil_view.Reset();
        fb.depth_stencil_srv.Reset();
    }

    fb.has_depth_buffer = has_depth_buffer;
    fb.msaa_level = msaa_level;
}

void GfxRenderingAPIDX11::StartDrawToFramebuffer(int fb_id, float noise_scale) {
    FramebufferDX11& fb = mFrameBuffers[fb_id];
    mRenderTargetHeight = mTextures[fb.texture_id].height;

    mContext->OMSetRenderTargets(1, fb.render_target_view.GetAddressOf(),
                                 fb.has_depth_buffer ? fb.depth_stencil_view.Get() : nullptr);

    mCurrentFramebuffer = fb_id;

    if (noise_scale != 0.0f) {
        mPerFrameCbData.noise_scale = 1.0f / noise_scale;
    }

    D3D11_MAPPED_SUBRESOURCE ms;
    ZeroMemory(&ms, sizeof(D3D11_MAPPED_SUBRESOURCE));
    mContext->Map(mPerFrameCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms);
    memcpy(ms.pData, &mPerFrameCbData, sizeof(PerFrameCB));
    mContext->Unmap(mPerFrameCb.Get(), 0);
}

void GfxRenderingAPIDX11::ClearFramebuffer(bool color, bool depth) {
    FramebufferDX11& fb = mFrameBuffers[mCurrentFramebuffer];
    if (color) {
        const float clearColor[] = { 0.0f, 0.0f, 0.0f, 1.0f };
        mContext->ClearRenderTargetView(fb.render_target_view.Get(), clearColor);
    }
    if (depth && fb.has_depth_buffer) {
        mContext->ClearDepthStencilView(fb.depth_stencil_view.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
    }
}

void GfxRenderingAPIDX11::ResolveMSAAColorBuffer(int fb_id_target, int fb_id_source) {
    FramebufferDX11& fb_dst = mFrameBuffers[fb_id_target];
    FramebufferDX11& fb_src = mFrameBuffers[fb_id_source];

    mContext->ResolveSubresource(mTextures[fb_dst.texture_id].texture.Get(), 0,
                                 mTextures[fb_src.texture_id].texture.Get(), 0, DXGI_FORMAT_R8G8B8A8_UNORM);
}

void* GfxRenderingAPIDX11::GetFramebufferTextureId(int fb_id) {
    return (void*)mTextures[mFrameBuffers[fb_id].texture_id].resource_view.Get();
}

void GfxRenderingAPIDX11::SelectTextureFb(int fbID) {
    int tile = 0;
    SelectTexture(tile, mFrameBuffers[fbID].texture_id);
}

void GfxRenderingAPIDX11::CopyFramebuffer(int fb_dst_id, int fb_src_id, int srcX0, int srcY0, int srcX1, int srcY1,
                                          int dstX0, int dstY0, int dstX1, int dstY1) {
    if (fb_src_id >= (int)mFrameBuffers.size() || fb_dst_id >= (int)mFrameBuffers.size()) {
        return;
    }

    FramebufferDX11& fb_dst = mFrameBuffers[fb_dst_id];
    FramebufferDX11& fb_src = mFrameBuffers[fb_src_id];

    TextureData& td_dst = mTextures[fb_dst.texture_id];
    TextureData& td_src = mTextures[fb_src.texture_id];

    // Textures are the same size so we can do a direct copy or resolve
    if (td_src.height == td_dst.height && td_src.width == td_dst.width) {
        if (fb_src.msaa_level <= 1) {
            mContext->CopyResource(td_dst.texture.Get(), td_src.texture.Get());
        } else {
            mContext->ResolveSubresource(td_dst.texture.Get(), 0, td_src.texture.Get(), 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        }
        return;
    }

    if (srcY1 > (int)td_src.height || srcX1 > (int)td_src.width || srcX0 < 0 || srcY0 < 0 ||
        dstY1 > (int)td_dst.height || dstX1 > (int)td_dst.width || dstX0 < 0 || dstY0 < 0) {
        // Using a source region larger than the source resource or copy outside of the destination resource is
        // considered undefined behavior and could lead to removal of the rendering mDevice
        return;
    }

    D3D11_BOX region;
    region.left = srcX0;
    region.right = srcX1;
    region.top = srcY0;
    region.bottom = srcY1;
    region.front = 0;
    region.back = 1;

    // We can't region copy a multi-sample texture to a single sample texture
    if (fb_src.msaa_level <= 1) {
        mContext->CopySubresourceRegion(td_dst.texture.Get(), dstX0, dstY0, 0, 0, td_src.texture.Get(), 0, &region);
    } else {
        // Setup a temporary texture
        TextureData td_resolved;
        td_resolved.width = td_src.width;
        td_resolved.height = td_src.height;

        D3D11_TEXTURE2D_DESC texture_desc;
        texture_desc.Width = td_src.width;
        texture_desc.Height = td_src.height;
        texture_desc.Usage = D3D11_USAGE_DEFAULT;
        texture_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        texture_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        texture_desc.CPUAccessFlags = 0;
        texture_desc.MiscFlags = 0;
        texture_desc.ArraySize = 1;
        texture_desc.MipLevels = 1;
        texture_desc.SampleDesc.Count = 1;
        texture_desc.SampleDesc.Quality = 0;

        ThrowIfFailed(mDevice->CreateTexture2D(&texture_desc, nullptr, td_resolved.texture.GetAddressOf()));

        // Resolve multi-sample to temporary
        mContext->ResolveSubresource(td_resolved.texture.Get(), 0, td_src.texture.Get(), 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        // Then copy the region to the destination
        mContext->CopySubresourceRegion(td_dst.texture.Get(), dstX0, dstY0, 0, 0, td_resolved.texture.Get(), 0,
                                        &region);
    }
}

void GfxRenderingAPIDX11::ReadFramebufferToCPU(int fb_id, uint32_t width, uint32_t height, uint16_t* rgba16_buf) {
    if (fb_id >= (int)mFrameBuffers.size()) {
        return;
    }

    FramebufferDX11& fb = mFrameBuffers[fb_id];
    TextureData& td = mTextures[fb.texture_id];

    // Query actual texture dimensions — CopyResource requires matching sizes
    D3D11_TEXTURE2D_DESC srcDesc;
    td.texture->GetDesc(&srcDesc);

    // Reuse cached staging texture when dimensions match — avoids per-frame CreateTexture2D
    if (!mReadbackStaging || mReadbackStagingW != srcDesc.Width || mReadbackStagingH != srcDesc.Height) {
        mReadbackStaging.Reset();

        D3D11_TEXTURE2D_DESC texture_desc;
        texture_desc.Width = srcDesc.Width;
        texture_desc.Height = srcDesc.Height;
        texture_desc.Usage = D3D11_USAGE_STAGING;
        texture_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        texture_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        texture_desc.BindFlags = 0;
        texture_desc.MiscFlags = 0;
        texture_desc.ArraySize = 1;
        texture_desc.MipLevels = 1;
        texture_desc.SampleDesc.Count = 1;
        texture_desc.SampleDesc.Quality = 0;

        ThrowIfFailed(mDevice->CreateTexture2D(&texture_desc, nullptr, mReadbackStaging.GetAddressOf()));
        mReadbackStagingW = srcDesc.Width;
        mReadbackStagingH = srcDesc.Height;
    }

    // Copy the framebuffer texture to the staging texture
    mContext->CopyResource(mReadbackStaging.Get(), td.texture.Get());

    // Map the staging texture to a resource that we can read
    D3D11_MAPPED_SUBRESOURCE resource = {};
    ThrowIfFailed(mContext->Map(mReadbackStaging.Get(), 0, D3D11_MAP_READ, 0, &resource));

    if (!resource.pData) {
        mContext->Unmap(mReadbackStaging.Get(), 0);
        return;
    }

    // Convert RGBA32 → RGBA16 with nearest-neighbor scaling from actual texture
    // dimensions to requested output dimensions, respecting RowPitch for row stride
    for (uint32_t j = 0; j < height; j++) {
        uint32_t srcY = j * srcDesc.Height / height;
        uint8_t* srcRow = (uint8_t*)resource.pData + srcY * resource.RowPitch;
        for (uint32_t i = 0; i < width; i++) {
            uint32_t srcX = i * srcDesc.Width / width;
            uint32_t pixel = ((uint32_t*)srcRow)[srcX];
            uint8_t r = (((pixel & 0xFF) + 4) * 0x1F) / 0xFF;
            uint8_t g = ((((pixel >> 8) & 0xFF) + 4) * 0x1F) / 0xFF;
            uint8_t b = ((((pixel >> 16) & 0xFF) + 4) * 0x1F) / 0xFF;
            uint8_t a = ((pixel >> 24) & 0xFF) ? 1 : 0;

            rgba16_buf[i + (j * width)] = (r << 11) | (g << 6) | (b << 1) | a;
        }
    }

    mContext->Unmap(mReadbackStaging.Get(), 0);
}

// Sky-colour fog (sturdy-bassoon#226): the copy goes on its own pixel-shader slot, which nothing else binds, and
// its parameters into PerFrameCB (b0, bound for every pixel shader, the bake's replay included). Off unbinds it, so
// the copy's texture is never left bound into the next frame.
void GfxRenderingAPIDX11::SetSkyFog(const SkyFogParams& params) {
    ID3D11ShaderResourceView* view = nullptr;
    if (params.mode != SKY_FOG_OFF && params.fbId >= 0 && params.fbId < (int)mFrameBuffers.size()) {
        view = mTextures[mFrameBuffers[params.fbId].texture_id].resource_view.Get();
    }
    mContext->PSSetShaderResources(SKY_FOG_TEXTURE_SLOT, 1, &view);

    mPerFrameCbData.sky_fog_mode = view != nullptr ? params.mode : SKY_FOG_OFF;
    mPerFrameCbData.sky_fog_scope = params.scope; // sturdy-bassoon#230
    for (int i = 0; i < 2; i++) {
        mPerFrameCbData.sky_origin[i] = params.origin[i];
        mPerFrameCbData.sky_size[i] = params.size[i];
    }
    for (int i = 0; i < 3; i++) {
        mPerFrameCbData.sky_horizon[i] = params.horizon[i];
    }
    mPerFrameCbData.sky_horizon[3] = 0.0f;
    for (int i = 0; i < 4; i++) {
        mPerFrameCbData.sky_drawn[i] = params.drawn[i]; // sturdy-bassoon#241
    }

    // The sky's colour (sturdy-bassoon#229): the 1x1 framebuffer the reduction wrote, on a slot of its own.
    ID3D11ShaderResourceView* colourView = nullptr;
    if (params.colourOn != 0 && params.colourFbId >= 0 && params.colourFbId < (int)mFrameBuffers.size()) {
        colourView = mTextures[mFrameBuffers[params.colourFbId].texture_id].resource_view.Get();
    }
    mContext->PSSetShaderResources(SKY_COLOUR_TEXTURE_SLOT, 1, &colourView);
    mPerFrameCbData.sky_colour_mode = colourView != nullptr ? 1 : 0;
    for (int i = 0; i < 3; i++) {
        mPerFrameCbData.sky_scene_fog[i] = params.sceneFog[i] / 255.0f;
    }
    mPerFrameCbData.sky_scene_fog[3] = 0.0f;

    D3D11_MAPPED_SUBRESOURCE ms;
    ZeroMemory(&ms, sizeof(D3D11_MAPPED_SUBRESOURCE));
    mContext->Map(mPerFrameCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms);
    memcpy(ms.pData, &mPerFrameCbData, sizeof(PerFrameCB));
    mContext->Unmap(mPerFrameCb.Get(), 0);
}

bool GfxRenderingAPIDX11::SupportsSkyFog() {
    return true;
}

// The sky's colour (sturdy-bassoon#229). Pass 1, one thread a column: every copy texel in the band - its centre loPx
// to hiPx above the horizon line, measured across the line, inside the texels the sky drew (sturdy-bassoon#241) -
// summed per group of 64 columns. Pass 2, one group: the partials summed into this frame's average, smoothed into the
// colour by k (state[0], float, so a slow drift is not held behind 8-bit steps), and stored as the 1x1 texel depth fog
// and the haze band read. No texel in the band holds the colour; no colour yet, or a reset (band.w 2, a scene load)
// with nothing on screen, starts it at the scene's. A plain snap (band.w 1) only drops the smoothing.
static const char* kSkyColourCsSource = R"(
cbuffer SkyColourCB : register(b0) {
    float4 horizon;   // a, b, c over render-target pixels (above > 0), and |(a, b)|
    int4 viewport;    // x0, y0, x1, y1 in copy texels: what the sky drew (SkyFogParams::drawn)
    int4 dims;        // the copy's origin in the render target (x, y), pass 1's group count, the most rows a column
                      // reads
    float4 band;      // loPx, hiPx, k, snap
    float4 sceneFog;  // rgb 0..1
};
Texture2D<float4> copyTex : register(t0);
RWStructuredBuffer<float4> partials : register(u0);
RWStructuredBuffer<float4> state : register(u1);
RWTexture2D<unorm float4> texel : register(u2);
groupshared float4 gs[64];

void ReduceGroup(uint t) {
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32; s > 0; s >>= 1) {
        if (t < s) {
            gs[t] += gs[t + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

[numthreads(64, 1, 1)]
void ColumnsMain(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    if (abs(horizon.y) > 1e-6 && horizon.w > 0.0) {
        uint stride = (uint)dims.z * 64;
        for (int x = viewport.x + (int)(gid.x * 64 + tid.x); x < viewport.z; x += (int)stride) {
            float px = x + dims.x + 0.5;
            float ya = (band.x * horizon.w - horizon.x * px - horizon.z) / horizon.y - dims.y - 0.5;
            float yb = (band.y * horizon.w - horizon.x * px - horizon.z) / horizon.y - dims.y - 0.5;
            int r0 = max((int)floor(clamp(min(ya, yb), -1e6, 1e6)) - 1, viewport.y);
            int r1 = min((int)ceil(clamp(max(ya, yb), -1e6, 1e6)) + 1, viewport.w - 1);
            r1 = min(r1, r0 + dims.w);
            for (int y = r0; y <= r1; y++) {
                float d = (horizon.x * px + horizon.y * (y + dims.y + 0.5) + horizon.z) / horizon.w;
                if (d >= band.x && d <= band.y) {
                    acc += float4(copyTex.Load(int3(x, y, 0)).rgb, 1.0);
                }
            }
        }
    }
    gs[tid.x] = acc;
    ReduceGroup(tid.x);
    if (tid.x == 0) {
        partials[gid.x] = gs[0];
    }
}

[numthreads(64, 1, 1)]
void ResolveMain(uint3 tid : SV_GroupThreadID) {
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (uint i = tid.x; i < (uint)dims.z; i += 64) {
        acc += partials[i];
    }
    gs[tid.x] = acc;
    ReduceGroup(tid.x);
    if (tid.x == 0) {
        float4 sum = gs[0];
        float4 prev = state[0];
        // Nothing on screen holds the colour there is; only with none yet, or on a reset (band.w 2: a scene load,
        // sturdy-bassoon#241), does it start at the scene's. A snap only drops the smoothing.
        float3 raw = sum.w > 0.0 ? sum.rgb / sum.w : (prev.w == 0.0 || band.w > 1.5 ? sceneFog.rgb : prev.rgb);
        float k = prev.w == 0.0 || band.w != 0.0 ? 1.0 : band.z;
        float3 colour = sum.w > 0.0 ? lerp(prev.rgb, raw, k) : raw;
        state[0] = float4(colour, 1.0);
        state[1] = float4(raw, sum.w);
        state[2] = float4(sum.w > 0.0 ? k : 0.0, 0.0, 0.0, 0.0);
        texel[uint2(0, 0)] = float4(colour, 1.0);
    }
}
)";

// The reduction's constants, mirroring SkyColourCB in kSkyColourCsSource register for register.
struct SkyColourCB {
    float horizon[4];
    int32_t viewport[4];
    int32_t dims[4];
    float band[4];
    float sceneFog[4];
};
static_assert(sizeof(SkyColourCB) == 80, "SkyColourCB's five registers");

bool GfxRenderingAPIDX11::CreateSkyColourObjects() {
    if (mSkyColourState != SkyColourObjects::NotTried) {
        return mSkyColourState == SkyColourObjects::Ready;
    }
    mSkyColourState = SkyColourObjects::Failed;
    if (mFeatureLevel < D3D_FEATURE_LEVEL_11_0) {
        SPDLOG_INFO("[skycolour] feature level below 11_0: depth fog keeps the fog colour");
        return false;
    }
    UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL2;
    ComPtr<ID3DBlob> columns, resolve, error;
    const size_t len = strlen(kSkyColourCsSource);
    if (FAILED(mD3dCompile(kSkyColourCsSource, len, nullptr, nullptr, nullptr, "ColumnsMain", "cs_5_0", flags, 0,
                           columns.GetAddressOf(), error.ReleaseAndGetAddressOf())) ||
        FAILED(mD3dCompile(kSkyColourCsSource, len, nullptr, nullptr, nullptr, "ResolveMain", "cs_5_0", flags, 0,
                           resolve.GetAddressOf(), error.ReleaseAndGetAddressOf()))) {
        SPDLOG_ERROR("[skycolour] compute shaders did not compile: {}",
                     error ? (const char*)error->GetBufferPointer() : "");
        return false;
    }
    auto ok = [](HRESULT hr) { return SUCCEEDED(hr); };
    bool good = ok(mDevice->CreateComputeShader(columns->GetBufferPointer(), columns->GetBufferSize(), nullptr,
                                                mSkyColourColumnsCs.GetAddressOf())) &&
                ok(mDevice->CreateComputeShader(resolve->GetBufferPointer(), resolve->GetBufferSize(), nullptr,
                                                mSkyColourResolveCs.GetAddressOf()));

    D3D11_BUFFER_DESC cb = {};
    cb.Usage = D3D11_USAGE_DYNAMIC;
    cb.ByteWidth = sizeof(SkyColourCB);
    cb.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cb.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    good = good && ok(mDevice->CreateBuffer(&cb, nullptr, mSkyColourCb.GetAddressOf()));

    // A structured float4 buffer with a UAV over all of it.
    auto structured = [&](UINT count, ComPtr<ID3D11Buffer>& buf, ComPtr<ID3D11UnorderedAccessView>& uav) {
        D3D11_BUFFER_DESC desc = {};
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.ByteWidth = count * 16;
        desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        desc.StructureByteStride = 16;
        D3D11_SUBRESOURCE_DATA zero = {};
        std::vector<float> zeros(count * 4, 0.0f);
        zero.pSysMem = zeros.data();
        D3D11_UNORDERED_ACCESS_VIEW_DESC view = {};
        view.Format = DXGI_FORMAT_UNKNOWN;
        view.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        view.Buffer.NumElements = count;
        return ok(mDevice->CreateBuffer(&desc, &zero, buf.GetAddressOf())) &&
               ok(mDevice->CreateUnorderedAccessView(buf.Get(), &view, uav.GetAddressOf()));
    };
    good = good && structured(kSkyColourMaxGroups, mSkyColourPartials, mSkyColourPartialsUav) &&
           structured(kSkyColourStateFloat4s, mSkyColourStateBuf, mSkyColourStateUav);

    D3D11_TEXTURE2D_DESC tex = {};
    tex.Width = 1;
    tex.Height = 1;
    tex.MipLevels = 1;
    tex.ArraySize = 1;
    tex.Format = DXGI_FORMAT_R8G8B8A8_UNORM; // the framebuffers' format, so CopyResource takes it
    tex.SampleDesc.Count = 1;
    tex.Usage = D3D11_USAGE_DEFAULT;
    tex.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    good = good && ok(mDevice->CreateTexture2D(&tex, nullptr, mSkyColourTexel.GetAddressOf())) &&
           ok(mDevice->CreateUnorderedAccessView(mSkyColourTexel.Get(), nullptr, mSkyColourTexelUav.GetAddressOf()));

    D3D11_BUFFER_DESC staging = {};
    staging.Usage = D3D11_USAGE_STAGING;
    staging.ByteWidth = kSkyColourStateFloat4s * 16;
    staging.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    for (int i = 0; i < kSkyColourRing && good; i++) {
        good = ok(mDevice->CreateBuffer(&staging, nullptr, mSkyColourStaging[i].GetAddressOf()));
    }
    good = good && ok(mDevice->CreateBuffer(&staging, nullptr, mSkyColourReadStaging.GetAddressOf()));

    if (!good) {
        SPDLOG_ERROR("[skycolour] could not create its GPU objects: depth fog keeps the fog colour");
        return false;
    }
    mSkyColourState = SkyColourObjects::Ready;
    return true;
}

bool GfxRenderingAPIDX11::SupportsSkyColour() {
    return CreateSkyColourObjects();
}

void GfxRenderingAPIDX11::ReduceSkyColour(const SkyColourParams& params) {
    if (!CreateSkyColourObjects() || params.copyFbId < 0 || params.copyFbId >= (int)mFrameBuffers.size() ||
        params.colourFbId < 0 || params.colourFbId >= (int)mFrameBuffers.size()) {
        return;
    }
    const int width = std::max(params.viewport[2] - params.viewport[0], 0);
    const int groups = std::clamp((width + 63) / 64, 1, kSkyColourMaxGroups);

    SkyColourCB cb;
    const float n = std::sqrt(params.horizon[0] * params.horizon[0] + params.horizon[1] * params.horizon[1]);
    cb = { { params.horizon[0], params.horizon[1], params.horizon[2], n },
           { params.viewport[0], params.viewport[1], params.viewport[2], params.viewport[3] },
           { params.origin[0], params.origin[1], groups, kSkyColourMaxRows },
           { params.loPx, params.hiPx, params.k, (float)params.snap },
           { params.sceneFog[0] / 255.0f, params.sceneFog[1] / 255.0f, params.sceneFog[2] / 255.0f, 0.0f } };
    D3D11_MAPPED_SUBRESOURCE ms;
    if (FAILED(mContext->Map(mSkyColourCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
        return;
    }
    memcpy(ms.pData, &cb, sizeof(cb));
    mContext->Unmap(mSkyColourCb.Get(), 0);

    ID3D11ShaderResourceView* copy = mTextures[mFrameBuffers[params.copyFbId].texture_id].resource_view.Get();
    ID3D11UnorderedAccessView* uavs[3] = { mSkyColourPartialsUav.Get(), mSkyColourStateUav.Get(),
                                           mSkyColourTexelUav.Get() };
    mContext->CSSetConstantBuffers(0, 1, mSkyColourCb.GetAddressOf());
    mContext->CSSetShaderResources(0, 1, &copy);
    mContext->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
    mContext->CSSetShader(mSkyColourColumnsCs.Get(), nullptr, 0);
    mContext->Dispatch(groups, 1, 1);
    mContext->CSSetShader(mSkyColourResolveCs.Get(), nullptr, 0);
    mContext->Dispatch(1, 1, 1);

    // Unbound again, so the copy's texture and these buffers are never left on the compute stage.
    ID3D11ShaderResourceView* noSrv = nullptr;
    ID3D11UnorderedAccessView* noUavs[3] = {};
    mContext->CSSetShaderResources(0, 1, &noSrv);
    mContext->CSSetUnorderedAccessViews(0, 3, noUavs, nullptr);
    mContext->CSSetShader(nullptr, nullptr, 0);

    mContext->CopyResource(mTextures[mFrameBuffers[params.colourFbId].texture_id].texture.Get(),
                           mSkyColourTexel.Get());
}

static void SkyColourFromState(const float* f, SkyColourReadout& out) {
    for (int i = 0; i < 3; i++) {
        out.colour[i] = f[i] * 255.0f;
        out.raw[i] = f[4 + i] * 255.0f;
    }
    out.samples = (uint32_t)f[7];
    out.k = f[8];
}

void GfxRenderingAPIDX11::SnapshotSkyColour(uint64_t tag) {
    if (mSkyColourState != SkyColourObjects::Ready) {
        return;
    }
    // A full ring drops its oldest snapshot.
    if (mSkyColourRingCount == kSkyColourRing) {
        mSkyColourRingCount--;
    }
    mContext->CopyResource(mSkyColourStaging[mSkyColourRingHead].Get(), mSkyColourStateBuf.Get());
    mSkyColourStagingTag[mSkyColourRingHead] = tag;
    mSkyColourRingHead = (mSkyColourRingHead + 1) % kSkyColourRing;
    mSkyColourRingCount++;
}

bool GfxRenderingAPIDX11::PollSkyColour(SkyColourReadout& out) {
    if (mSkyColourState != SkyColourObjects::Ready || mSkyColourRingCount == 0) {
        return false;
    }
    const int slot = (mSkyColourRingHead - mSkyColourRingCount + kSkyColourRing) % kSkyColourRing;
    D3D11_MAPPED_SUBRESOURCE ms;
    if (mContext->Map(mSkyColourStaging[slot].Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &ms) != S_OK) {
        return false; // still in flight
    }
    SkyColourFromState((const float*)ms.pData, out);
    mContext->Unmap(mSkyColourStaging[slot].Get(), 0);
    out.tag = mSkyColourStagingTag[slot];
    mSkyColourRingCount--;
    return true;
}

bool GfxRenderingAPIDX11::ReadSkyColour(SkyColourReadout& out) {
    if (mSkyColourState != SkyColourObjects::Ready) {
        return false;
    }
    mContext->CopyResource(mSkyColourReadStaging.Get(), mSkyColourStateBuf.Get());
    D3D11_MAPPED_SUBRESOURCE ms;
    if (FAILED(mContext->Map(mSkyColourReadStaging.Get(), 0, D3D11_MAP_READ, 0, &ms))) {
        return false;
    }
    SkyColourFromState((const float*)ms.pData, out);
    mContext->Unmap(mSkyColourReadStaging.Get(), 0);
    return true;
}

// `fog sky dump`'s readback (sturdy-bassoon#226): full 8 bits, unlike ReadFramebufferToCPU's RGBA16. A debug path
// taken once per request, so it makes its own textures rather than caching them.
bool GfxRenderingAPIDX11::ReadFramebufferRGBA8(int fbId, int x, int y, int w, int h, std::vector<uint8_t>& out) {
    if (fbId < 0 || fbId >= (int)mFrameBuffers.size() || w <= 0 || h <= 0) {
        return false;
    }
    FramebufferDX11& fb = mFrameBuffers[fbId];
    ID3D11Texture2D* src = mTextures[fb.texture_id].texture.Get();
    if (src == nullptr) {
        return false;
    }
    D3D11_TEXTURE2D_DESC srcDesc;
    src->GetDesc(&srcDesc);
    if (x < 0 || y < 0 || x + w > (int)srcDesc.Width || y + h > (int)srcDesc.Height) {
        return false;
    }
    if (srcDesc.Format != DXGI_FORMAT_R8G8B8A8_UNORM && srcDesc.Format != DXGI_FORMAT_B8G8R8A8_UNORM) {
        return false;
    }

    D3D11_TEXTURE2D_DESC desc = {};
    desc.Width = srcDesc.Width;
    desc.Height = srcDesc.Height;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = srcDesc.Format;
    desc.SampleDesc.Count = 1;

    // A multisampled target is resolved first, as CopyFramebuffer does.
    Microsoft::WRL::ComPtr<ID3D11Texture2D> resolved;
    if (srcDesc.SampleDesc.Count > 1) {
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(mDevice->CreateTexture2D(&desc, nullptr, resolved.GetAddressOf()))) {
            return false;
        }
        mContext->ResolveSubresource(resolved.Get(), 0, src, 0, srcDesc.Format);
        src = resolved.Get();
    }

    desc.Width = (UINT)w;
    desc.Height = (UINT)h;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> staging;
    if (FAILED(mDevice->CreateTexture2D(&desc, nullptr, staging.GetAddressOf()))) {
        return false;
    }
    D3D11_BOX box = { (UINT)x, (UINT)y, 0, (UINT)(x + w), (UINT)(y + h), 1 };
    mContext->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, src, 0, &box);

    D3D11_MAPPED_SUBRESOURCE map = {};
    if (FAILED(mContext->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &map)) || map.pData == nullptr) {
        return false;
    }
    const bool bgra = srcDesc.Format == DXGI_FORMAT_B8G8R8A8_UNORM;
    out.resize((size_t)w * h * 4);
    for (int j = 0; j < h; j++) {
        const uint8_t* row = (const uint8_t*)map.pData + (size_t)j * map.RowPitch;
        uint8_t* dst = out.data() + (size_t)j * w * 4;
        memcpy(dst, row, (size_t)w * 4);
        if (bgra) {
            for (int i = 0; i < w; i++) {
                std::swap(dst[i * 4], dst[i * 4 + 2]);
            }
        }
    }
    mContext->Unmap(staging.Get(), 0);
    return true;
}

void GfxRenderingAPIDX11::SetTextureFilter(FilteringMode mode) {
    mCurrentFilterMode = mode;
    gfx_texture_cache_clear();
}

FilteringMode GfxRenderingAPIDX11::GetTextureFilter() {
    return mCurrentFilterMode;
}

// Copies the depth at each coordinate into mDepthValueOutputBufferCopy, in the set's order: one compute thread per
// point samples the depth target (the multisampled one directly when MSAA is on) into a small buffer, which is then
// copied into the staging buffer. Nothing here waits; mapping the staging buffer is what waits for the GPU.
void GfxRenderingAPIDX11::IssueDepthRead(int fb_id, const std::set<std::pair<float, float>>& coordinates) {
    FramebufferDX11& fb = mFrameBuffers[fb_id];
    TextureData& td = mTextures[fb.texture_id];

    if (coordinates.size() > mCoordBufferSize) {
        mCoordBuffer.Reset();
        mCoordBufferSrv.Reset();
        mDepthValueOutputBuffer.Reset();
        mDepthValueOutputUav.Reset();
        mDepthValueOutputBufferCopy.Reset();

        D3D11_BUFFER_DESC coord_buf_desc;
        coord_buf_desc.Usage = D3D11_USAGE_DYNAMIC;
        coord_buf_desc.ByteWidth = sizeof(Coord) * coordinates.size();
        coord_buf_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        coord_buf_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        coord_buf_desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        coord_buf_desc.StructureByteStride = sizeof(Coord);

        ThrowIfFailed(mDevice->CreateBuffer(&coord_buf_desc, nullptr, mCoordBuffer.GetAddressOf()));

        D3D11_SHADER_RESOURCE_VIEW_DESC coord_buf_srv_desc;
        coord_buf_srv_desc.Format = DXGI_FORMAT_UNKNOWN;
        coord_buf_srv_desc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        coord_buf_srv_desc.Buffer.FirstElement = 0;
        coord_buf_srv_desc.Buffer.NumElements = coordinates.size();

        ThrowIfFailed(
            mDevice->CreateShaderResourceView(mCoordBuffer.Get(), &coord_buf_srv_desc, mCoordBufferSrv.GetAddressOf()));

        D3D11_BUFFER_DESC output_buffer_desc;
        output_buffer_desc.Usage = D3D11_USAGE_DEFAULT;
        output_buffer_desc.ByteWidth = sizeof(float) * coordinates.size();
        output_buffer_desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        output_buffer_desc.CPUAccessFlags = 0;
        output_buffer_desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        output_buffer_desc.StructureByteStride = sizeof(float);
        ThrowIfFailed(mDevice->CreateBuffer(&output_buffer_desc, nullptr, mDepthValueOutputBuffer.GetAddressOf()));

        D3D11_UNORDERED_ACCESS_VIEW_DESC output_buffer_uav_desc;
        output_buffer_uav_desc.Format = DXGI_FORMAT_UNKNOWN;
        output_buffer_uav_desc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        output_buffer_uav_desc.Buffer.FirstElement = 0;
        output_buffer_uav_desc.Buffer.NumElements = coordinates.size();
        output_buffer_uav_desc.Buffer.Flags = 0;
        ThrowIfFailed(mDevice->CreateUnorderedAccessView(mDepthValueOutputBuffer.Get(), &output_buffer_uav_desc,
                                                         mDepthValueOutputUav.GetAddressOf()));

        output_buffer_desc.Usage = D3D11_USAGE_STAGING;
        output_buffer_desc.BindFlags = 0;
        output_buffer_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ThrowIfFailed(mDevice->CreateBuffer(&output_buffer_desc, nullptr, mDepthValueOutputBufferCopy.GetAddressOf()));

        mCoordBufferSize = coordinates.size();
    }

    D3D11_MAPPED_SUBRESOURCE ms;

    if (fb.msaa_level > 1 && mComputeShaderMsaa.Get() == nullptr) {
        ThrowIfFailed(mDevice->CreateComputeShader(mComputeShaderMsaaBlob->GetBufferPointer(),
                                                   mComputeShaderMsaaBlob->GetBufferSize(), nullptr,
                                                   mComputeShaderMsaa.GetAddressOf()));
    }

    // ImGui overwrites these values, so we cannot set them once at init
    mContext->CSSetShader(fb.msaa_level > 1 ? mComputeShaderMsaa.Get() : mComputeShader.Get(), nullptr, 0);
    mContext->CSSetUnorderedAccessViews(0, 1, mDepthValueOutputUav.GetAddressOf(), nullptr);

    ThrowIfFailed(mContext->Map(mCoordBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &ms));
    Coord* coord_cb = (Coord*)ms.pData;
    {
        size_t i = 0;
        for (const auto& coord : coordinates) {
            coord_cb[i].x = coord.first;
            // We invert y because the gfx_pc assumes OpenGL coordinates (bottom-left corner is origin), while DX's
            // origin is top-left corner
            coord_cb[i].y = td.height - 1 - coord.second;
            ++i;
        }
    }
    mContext->Unmap(mCoordBuffer.Get(), 0);

    // The depth stencil texture can only have one mapping at a time, so unbind from the OM
    ID3D11RenderTargetView* null_arr1[1] = { nullptr };
    mContext->OMSetRenderTargets(1, null_arr1, nullptr);

    ID3D11ShaderResourceView* srvs[2] = { fb.depth_stencil_srv.Get(), mCoordBufferSrv.Get() };
    mContext->CSSetShaderResources(0, 2, srvs);

    mContext->Dispatch(coordinates.size(), 1, 1);

    mContext->CopyResource(mDepthValueOutputBufferCopy.Get(), mDepthValueOutputBuffer.Get());

    ID3D11ShaderResourceView* null_arr[2] = { nullptr, nullptr };
    mContext->CSSetShaderResources(0, 2, null_arr);
}

std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>
GfxRenderingAPIDX11::GetPixelDepth(int fb_id, const std::set<std::pair<float, float>>& coordinates) {
    // A late read still in flight is dropped: this read's copy overwrites its staging buffer.
    mLateDepthInFlight = false;
    IssueDepthRead(fb_id, coordinates);

    // Waits for the GPU to finish everything queued before the copy.
    D3D11_MAPPED_SUBRESOURCE ms;
    ThrowIfFailed(mContext->Map(mDepthValueOutputBufferCopy.Get(), 0, D3D11_MAP_READ, 0, &ms));
    std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff> res;
    {
        size_t i = 0;
        for (const auto& coord : coordinates) {
            res.emplace(coord, ((float*)ms.pData)[i++] * 65532.0f);
        }
    }
    mContext->Unmap(mDepthValueOutputBufferCopy.Get(), 0);
    return res;
}

bool GfxRenderingAPIDX11::GetPixelDepthLate(int fb_id, const std::set<std::pair<float, float>>& coordinates,
                                            bool& issued,
                                            std::unordered_map<std::pair<float, float>, uint16_t, hash_pair_ff>& collected) {
    issued = false;
    bool got = false;
    if (mLateDepthInFlight) {
        D3D11_MAPPED_SUBRESOURCE ms;
        const HRESULT hr =
            mContext->Map(mDepthValueOutputBufferCopy.Get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &ms);
        if (hr == DXGI_ERROR_WAS_STILL_DRAWING) {
            // Its staging buffer is still the GPU's, so this call's read cannot be copied into it either.
            gPerfCounters.readbacksNotReady++;
            return false;
        }
        ThrowIfFailed(hr);
        collected.clear();
        for (size_t i = 0; i < mLateDepthIssued.size(); i++) {
            collected.emplace(mLateDepthIssued[i], static_cast<uint16_t>(static_cast<float*>(ms.pData)[i] * 65532.0f));
        }
        mContext->Unmap(mDepthValueOutputBufferCopy.Get(), 0);
        mLateDepthInFlight = false;
        got = true;
    }
    IssueDepthRead(fb_id, coordinates);
    mLateDepthIssued.assign(coordinates.begin(), coordinates.end());
    mLateDepthInFlight = true;
    issued = true;
    return got;
}

ImTextureID GfxRenderingAPIDX11::GetTextureById(int id) {
    return mTextures[id].resource_view.Get();
}

void GfxRenderingAPIDX11::SetSrgbMode() {
    mSrgbMode = true;
}

#define RAND_NOISE "((random(float3(floor(screenSpace.xy * noise_scale), noise_frame)) + 1.0) / 2.0)"

static const char* prism_shader_item_to_str(uint32_t item, bool with_alpha, bool only_alpha, bool inputs_have_alpha,
                                            bool first_cycle, bool hint_single_element) {
    if (!only_alpha) {
        switch (item) {
            default:
            case SHADER_0:
                return with_alpha ? "float4(0.0, 0.0, 0.0, 0.0)" : "float3(0.0, 0.0, 0.0)";
            case SHADER_1:
                return with_alpha ? "float4(1.0, 1.0, 1.0, 1.0)" : "float3(1.0, 1.0, 1.0)";
            case SHADER_INPUT_1:
                return with_alpha || !inputs_have_alpha ? "input.input1" : "input.input1.rgb";
            case SHADER_INPUT_2:
                return with_alpha || !inputs_have_alpha ? "input.input2" : "input.input2.rgb";
            case SHADER_INPUT_3:
                return with_alpha || !inputs_have_alpha ? "input.input3" : "input.input3.rgb";
            case SHADER_INPUT_4:
                return with_alpha || !inputs_have_alpha ? "input.input4" : "input.input4.rgb";
            case SHADER_TEXEL0:
                return first_cycle ? (with_alpha ? "texVal0" : "texVal0.rgb")
                                   : (with_alpha ? "texVal1" : "texVal1.rgb");
            case SHADER_TEXEL0A:
                return first_cycle
                           ? (hint_single_element ? "texVal0.a"
                                                  : (with_alpha ? "float4(texVal0.a, texVal0.a, texVal0.a, texVal0.a)"
                                                                : "float3(texVal0.a, texVal0.a, texVal0.a)"))
                           : (hint_single_element ? "texVal1.a"
                                                  : (with_alpha ? "float4(texVal1.a, texVal1.a, texVal1.a, texVal1.a)"
                                                                : "float3(texVal1.a, texVal1.a, texVal1.a)"));
            case SHADER_TEXEL1A:
                return first_cycle
                           ? (hint_single_element ? "texVal1.a"
                                                  : (with_alpha ? "float4(texVal1.a, texVal1.a, texVal1.a, texVal1.a)"
                                                                : "float3(texVal1.a, texVal1.a, texVal1.a)"))
                           : (hint_single_element ? "texVal0.a"
                                                  : (with_alpha ? "float4(texVal0.a, texVal0.a, texVal0.a, texVal0.a)"
                                                                : "float3(texVal0.a, texVal0.a, texVal0.a)"));
            case SHADER_TEXEL1:
                return first_cycle ? (with_alpha ? "texVal1" : "texVal1.rgb")
                                   : (with_alpha ? "texVal0" : "texVal0.rgb");
            case SHADER_COMBINED:
                return with_alpha ? "texel" : "texel.rgb";
            case SHADER_NOISE:
                return with_alpha ? "float4(" RAND_NOISE ", " RAND_NOISE ", " RAND_NOISE ", " RAND_NOISE ")"
                                  : "float3(" RAND_NOISE ", " RAND_NOISE ", " RAND_NOISE ")";
        }
    } else {
        switch (item) {
            default:
            case SHADER_0:
                return "0.0";
            case SHADER_1:
                return "1.0";
            case SHADER_INPUT_1:
                return "input.input1.a";
            case SHADER_INPUT_2:
                return "input.input2.a";
            case SHADER_INPUT_3:
                return "input.input3.a";
            case SHADER_INPUT_4:
                return "input.input4.a";
            case SHADER_TEXEL0:
                return first_cycle ? "texVal0.a" : "texVal1.a";
            case SHADER_TEXEL0A:
                return first_cycle ? "texVal0.a" : "texVal1.a";
            case SHADER_TEXEL1A:
                return first_cycle ? "texVal1.a" : "texVal0.a";
            case SHADER_TEXEL1:
                return first_cycle ? "texVal1.a" : "texVal0.a";
            case SHADER_COMBINED:
                return "texel.a";
            case SHADER_NOISE:
                return RAND_NOISE;
        }
    }
}

bool prism_get_bool(prism::ContextTypes* value) {
    if (std::holds_alternative<int>(*value)) {
        return std::get<int>(*value) == 1;
    }
    return false;
}

#undef RAND_NOISE

prism::ContextTypes* prism_append_formula(prism::ContextTypes* _, prism::ContextTypes* a_arg,
                                          prism::ContextTypes* a_single, prism::ContextTypes* a_mult,
                                          prism::ContextTypes* a_mix, prism::ContextTypes* a_with_alpha,
                                          prism::ContextTypes* a_only_alpha, prism::ContextTypes* a_alpha,
                                          prism::ContextTypes* a_first_cycle) {
    auto c = std::get<prism::MTDArray<int>>(*a_arg);
    bool do_single = prism_get_bool(a_single);
    bool do_multiply = prism_get_bool(a_mult);
    bool do_mix = prism_get_bool(a_mix);
    bool with_alpha = prism_get_bool(a_with_alpha);
    bool only_alpha = prism_get_bool(a_only_alpha);
    bool opt_alpha = prism_get_bool(a_alpha);
    bool first_cycle = prism_get_bool(a_first_cycle);
    std::string out = "";
    if (do_single) {
        out += prism_shader_item_to_str(c.at(only_alpha, 3), with_alpha, only_alpha, opt_alpha, first_cycle, false);
    } else if (do_multiply) {
        out += prism_shader_item_to_str(c.at(only_alpha, 0), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += " * ";
        out += prism_shader_item_to_str(c.at(only_alpha, 2), with_alpha, only_alpha, opt_alpha, first_cycle, true);
    } else if (do_mix) {
        out += "lerp(";
        out += prism_shader_item_to_str(c.at(only_alpha, 1), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += ", ";
        out += prism_shader_item_to_str(c.at(only_alpha, 0), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += ", ";
        out += prism_shader_item_to_str(c.at(only_alpha, 2), with_alpha, only_alpha, opt_alpha, first_cycle, true);
        out += ")";
    } else {
        out += "(";
        out += prism_shader_item_to_str(c.at(only_alpha, 0), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += " - ";
        out += prism_shader_item_to_str(c.at(only_alpha, 1), with_alpha, only_alpha, opt_alpha, first_cycle, false);
        out += ") * ";
        out += prism_shader_item_to_str(c.at(only_alpha, 2), with_alpha, only_alpha, opt_alpha, first_cycle, true);
        out += " + ";
        out += prism_shader_item_to_str(c.at(only_alpha, 3), with_alpha, only_alpha, opt_alpha, first_cycle, false);
    }
    return new prism::ContextTypes{ out };
}

static size_t raw_numFloats = 0;

prism::ContextTypes* update_raw_floats(prism::ContextTypes* _, prism::ContextTypes* num) {
    raw_numFloats += std::get<int>(*num);
    return nullptr;
}

std::optional<std::string> dx_include_fs(const std::string& path) {
    auto init = std::make_shared<Ship::ResourceInitData>();
    init->Type = (uint32_t)Ship::ResourceType::Shader;
    init->ByteOrder = Ship::Endianness::Native;
    init->Format = RESOURCE_FORMAT_BINARY;
    auto res = static_pointer_cast<Ship::Shader>(
        Ship::Context::GetRawInstance()->GetResourceManager()->LoadResource(path, true, init));
    if (res == nullptr) {
        return std::nullopt;
    }

    auto inc = static_cast<std::string*>(res->GetRawPointer());
    return *inc;
}

std::string gfx_direct3d_common_build_shader(size_t& numFloats, const CCFeatures& cc_features,
                                             bool include_root_signature, bool three_point_filtering, bool use_srgb) {
    raw_numFloats = 4;

    prism::Processor processor;
    prism::ContextItems mContext = {
        { "SHADER_0", SHADER_0 },
        { "SHADER_INPUT_1", SHADER_INPUT_1 },
        { "SHADER_INPUT_2", SHADER_INPUT_2 },
        { "SHADER_INPUT_3", SHADER_INPUT_3 },
        { "SHADER_INPUT_4", SHADER_INPUT_4 },
        { "SHADER_INPUT_5", SHADER_INPUT_5 },
        { "SHADER_INPUT_6", SHADER_INPUT_6 },
        { "SHADER_INPUT_7", SHADER_INPUT_7 },
        { "SHADER_TEXEL0", SHADER_TEXEL0 },
        { "SHADER_TEXEL0A", SHADER_TEXEL0A },
        { "SHADER_TEXEL1", SHADER_TEXEL1 },
        { "SHADER_TEXEL1A", SHADER_TEXEL1A },
        { "SHADER_1", SHADER_1 },
        { "SHADER_COMBINED", SHADER_COMBINED },
        { "SHADER_NOISE", SHADER_NOISE },
        { "o_c", M_ARRAY(cc_features.c, int, 2, 2, 4) },
        { "o_alpha", cc_features.opt_alpha },
        { "o_fog", cc_features.opt_fog },
        { "o_texture_edge", cc_features.opt_texture_edge },
        { "o_noise", cc_features.opt_noise },
        { "o_2cyc", cc_features.opt_2cyc },
        { "o_alpha_threshold", cc_features.opt_alpha_threshold },
        { "o_invisible", cc_features.opt_invisible },
        { "o_grayscale", cc_features.opt_grayscale },
        { "o_prim_depth", cc_features.opt_prim_depth },
        { "o_fog_edge", cc_features.opt_fog && cc_features.opt_fog_edge },
        { "o_textures", M_ARRAY(cc_features.usedTextures, bool, 2) },
        { "o_masks", M_ARRAY(cc_features.used_masks, bool, 2) },
        { "o_blend", M_ARRAY(cc_features.used_blend, bool, 2) },
        { "o_clamp", M_ARRAY(cc_features.clamp, bool, 2, 2) },
        { "o_inputs", cc_features.numInputs },
        { "o_do_mix", M_ARRAY(cc_features.do_mix, bool, 2, 2) },
        { "o_do_single", M_ARRAY(cc_features.do_single, bool, 2, 2) },
        { "o_do_multiply", M_ARRAY(cc_features.do_multiply, bool, 2, 2) },
        { "o_color_alpha_same", M_ARRAY(cc_features.color_alpha_same, bool, 2) },
        { "o_root_signature", include_root_signature },
        { "o_three_point_filtering", three_point_filtering },
        { "srgb_mode", use_srgb },
        { "append_formula", (InvokeFunc)prism_append_formula },
        { "update_floats", (InvokeFunc)update_raw_floats },
    };
    processor.populate(mContext);
    auto init = std::make_shared<Ship::ResourceInitData>();
    init->Type = (uint32_t)Ship::ResourceType::Shader;
    init->ByteOrder = Ship::Endianness::Native;
    init->Format = RESOURCE_FORMAT_BINARY;
    const char* shaderName = Fast::gfx_get_shader(cc_features.shader_id);
    std::string path = "shaders/directx/default.shader.hlsl";

    if (nullptr != shaderName) {
        path = std::string(shaderName) + ".hlsl";
    }

    auto res = static_pointer_cast<Ship::Shader>(Ship::Context::GetRawInstance()->GetResourceManager()->LoadResource(
        "shaders/directx/default.shader.hlsl", true, init));

    if (res == nullptr) {
        SPDLOG_ERROR("Failed to load default directx shader, missing f3d.o2r?");
        abort();
    }

    auto shader = static_cast<std::string*>(res->GetRawPointer());
    processor.load(*shader);
    processor.bind_include_loader(dx_include_fs);
    auto result = processor.process();
    numFloats = raw_numFloats;
    // SPDLOG_INFO("=========== DX11 SHADER ============");
    // SPDLOG_INFO(result);
    // SPDLOG_INFO("====================================");
    return result;
}
} // namespace Fast
#endif
