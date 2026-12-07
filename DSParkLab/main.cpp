// DSParkLab - Main entry point
// Win32 window + D3D11 + Dear ImGui + AudioEngine main loop.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d11.h>
#include <tchar.h>

#include "vendor/imgui/imgui.h"
#include "vendor/imgui/imgui_impl_win32.h"
#include "vendor/imgui/imgui_impl_dx11.h"

#include "EffectRegistry.h"
#include "AudioEngine.h"
#include "Gui.h"

#include <filesystem>

// Forward declare message handler from imgui_impl_win32.cpp
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg,
                                                              WPARAM wParam, LPARAM lParam);

// --- D3D11 globals -----------------------------------------------------------

static ID3D11Device*            g_pd3dDevice        = nullptr;
static ID3D11DeviceContext*     g_pd3dDeviceContext  = nullptr;
static IDXGISwapChain*          g_pSwapChain         = nullptr;
static ID3D11RenderTargetView*  g_mainRenderTargetView = nullptr;

static bool CreateDeviceD3D(HWND hWnd);
static void CleanupDeviceD3D();
static void CreateRenderTarget();
static void CleanupRenderTarget();

// --- Window proc -------------------------------------------------------------

static LRESULT WINAPI WndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    if (ImGui_ImplWin32_WndProcHandler(hWnd, msg, wParam, lParam))
        return true;

    switch (msg)
    {
    case WM_SIZE:
        if (g_pd3dDevice && wParam != SIZE_MINIMIZED)
        {
            CleanupRenderTarget();
            g_pSwapChain->ResizeBuffers(0,
                static_cast<UINT>(LOWORD(lParam)),
                static_cast<UINT>(HIWORD(lParam)),
                DXGI_FORMAT_UNKNOWN, 0);
            CreateRenderTarget();
        }
        return 0;
    case WM_DPICHANGED:
        // Moved to a monitor with another scale: take the size Windows
        // suggests, so the window keeps its physical size (the text stays
        // sharp: the process draws at the monitor's own resolution).
        if (const RECT* r = reinterpret_cast<const RECT*>(lParam))
            SetWindowPos(hWnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                         SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

// --- Entry point -------------------------------------------------------------

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, LPWSTR cmdLine, int)
{
    // Draw at the monitor's own resolution: without this, Windows stretches
    // the window as a bitmap on a scaled display and every text is blurred.
    ImGui_ImplWin32_EnableDpiAwareness();

    // Register window class
    WNDCLASSEXW wc = {};
    wc.cbSize        = sizeof(wc);
    wc.style         = CS_CLASSDC;
    wc.lpfnWndProc   = WndProc;
    wc.hInstance     = hInstance;
    wc.lpszClassName = L"DSParkLabClass";
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowW(
        wc.lpszClassName, L"DSParkLab",
        WS_OVERLAPPEDWINDOW,
        80, 60, 1480, 940,
        nullptr, nullptr, wc.hInstance, nullptr);

    // The scale of the monitor (1 at 96 dpi): the window, the fonts and every
    // size of the layout follow it. The window takes 1480 x 940 at that
    // scale, kept inside the monitor's work area and centred on it.
    const float scale = std::max(1.0f, ImGui_ImplWin32_GetDpiScaleForHwnd(hwnd));
    {
        MONITORINFO mi = {};
        mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mi))
        {
            const RECT wa = mi.rcWork;
            const int areaW = wa.right - wa.left, areaH = wa.bottom - wa.top;
            const int w = std::min(static_cast<int>(1480.0f * scale), areaW - 40);
            const int h = std::min(static_cast<int>(940.0f * scale), areaH - 40);
            SetWindowPos(hwnd, nullptr, wa.left + (areaW - w) / 2, wa.top + (areaH - h) / 2, w, h,
                         SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }

    if (!CreateDeviceD3D(hwnd))
    {
        CleanupDeviceD3D();
        UnregisterClassW(wc.lpszClassName, wc.hInstance);
        return 1;
    }

    ShowWindow(hwnd, SW_SHOWDEFAULT);
    UpdateWindow(hwnd);

    // Init ImGui
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr;   // the layout is fixed: nothing to remember
    ImGui::StyleColorsDark();
    dsplab::Gui::applyTheme();
    ImGui::GetStyle().ScaleAllSizes(scale);
    dsplab::Gui::setScale(scale);

    // Segoe UI from the system when it is there, rasterized at the monitor's
    // resolution (the size in pixels is the size in points times the scale),
    // and its bold face for the titles; the built-in font otherwise.
    {
        ImFontConfig cfg;
        cfg.OversampleH = 2;
        cfg.OversampleV = 2;
        cfg.PixelSnapH = true;
        bool loaded = false;
        char winDir[MAX_PATH] = {};
        const UINT len = GetWindowsDirectoryA(winDir, MAX_PATH);
        if (len > 0 && len < MAX_PATH)
        {
            const std::string fonts = std::string(winDir) + "\\Fonts\\";
            const std::string body = fonts + "segoeui.ttf", bold = fonts + "segoeuib.ttf";
            if (GetFileAttributesA(body.c_str()) != INVALID_FILE_ATTRIBUTES)
            {
                loaded = io.Fonts->AddFontFromFileTTF(body.c_str(), std::round(16.0f * scale), &cfg) != nullptr;
                if (loaded && GetFileAttributesA(bold.c_str()) != INVALID_FILE_ATTRIBUTES)
                    dsplab::Gui::setTitleFont(io.Fonts->AddFontFromFileTTF(bold.c_str(), std::round(21.0f * scale), &cfg));
            }
        }
        if (!loaded)
        {
            ImFontConfig def;
            def.SizePixels = std::round(13.0f * scale);
            io.Fonts->AddFontDefault(&def);
        }
    }

    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_pd3dDevice, g_pd3dDeviceContext);

    // Init DSParkLab
    auto effects = dsplab::createAllEffects();
    // "DSParkLab.exe Compressor" opens with that effect shown (the name, any case).
    if (cmdLine && *cmdLine)
    {
        std::string wanted;
        for (const wchar_t* c = cmdLine; *c; ++c)
            if (*c != L'"') wanted.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*c < 128 ? *c : L'?'))));
        while (!wanted.empty() && wanted.back() == ' ') wanted.pop_back();
        for (auto& e : effects)
        {
            std::string name = e.name;
            for (auto& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (name == wanted) { e.selected = true; break; }
        }
    }
    dsplab::AudioEngine engine;
    engine.setEffects(&effects);
    // The output chosen last time (device, mode, block) and the master volume,
    // kept per user.
    std::filesystem::path settingsFile;
    {
        wchar_t appData[MAX_PATH] = {};
        const DWORD n = GetEnvironmentVariableW(L"APPDATA", appData, MAX_PATH);
        if (n > 0 && n < MAX_PATH)
            settingsFile = std::filesystem::path(appData) / L"DSParkLab" / L"output.ini";
    }
    const dsplab::AudioEngine::SavedSettings saved = dsplab::AudioEngine::loadSettings(settingsFile);
    engine.setOutput(saved.output);
    engine.setMasterDb(saved.masterDb);
    // The audio is up before any file is opened: the Synthesizer slot and the
    // test tone are heard with no file.
    engine.startWithoutFile();
    dsplab::Gui gui;
    gui.setSettingsFile(settingsFile);

    // Main loop
    ImVec4 clearColor(0.06f, 0.06f, 0.08f, 1.0f);
    MSG msg = {};

    while (true)
    {
        while (PeekMessage(&msg, nullptr, 0U, 0U, PM_REMOVE))
        {
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }
        if (msg.message == WM_QUIT)
            break;

        // Drive the async file-load state machine each frame
        engine.update();

        // ImGui frame
        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();

        gui.render(engine, effects);

        // Render
        ImGui::Render();
        g_pd3dDeviceContext->OMSetRenderTargets(1, &g_mainRenderTargetView, nullptr);
        g_pd3dDeviceContext->ClearRenderTargetView(g_mainRenderTargetView,
                                                    reinterpret_cast<const float*>(&clearColor));
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());

        g_pSwapChain->Present(1, 0);  // VSync
    }

    // Cleanup
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();

    CleanupDeviceD3D();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);

    return 0;
}

// --- D3D11 helpers -----------------------------------------------------------

static bool CreateDeviceD3D(HWND hWnd)
{
    DXGI_SWAP_CHAIN_DESC sd = {};
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hWnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    D3D_FEATURE_LEVEL featureLevel;
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_0 };

    HRESULT hr = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
        levels, 1, D3D11_SDK_VERSION,
        &sd, &g_pSwapChain, &g_pd3dDevice, &featureLevel, &g_pd3dDeviceContext);
    if (FAILED(hr)) return false;

    CreateRenderTarget();
    return true;
}

static void CleanupDeviceD3D()
{
    CleanupRenderTarget();
    if (g_pSwapChain)        { g_pSwapChain->Release();        g_pSwapChain = nullptr; }
    if (g_pd3dDeviceContext)  { g_pd3dDeviceContext->Release();  g_pd3dDeviceContext = nullptr; }
    if (g_pd3dDevice)        { g_pd3dDevice->Release();         g_pd3dDevice = nullptr; }
}

static void CreateRenderTarget()
{
    ID3D11Texture2D* pBackBuffer = nullptr;
    g_pSwapChain->GetBuffer(0, IID_PPV_ARGS(&pBackBuffer));
    if (pBackBuffer)
    {
        g_pd3dDevice->CreateRenderTargetView(pBackBuffer, nullptr, &g_mainRenderTargetView);
        pBackBuffer->Release();
    }
}

static void CleanupRenderTarget()
{
    if (g_mainRenderTargetView) { g_mainRenderTargetView->Release(); g_mainRenderTargetView = nullptr; }
}
