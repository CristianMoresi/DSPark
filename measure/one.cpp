// The oscillator one sample at a time against reference A one sample at a
// time, the reference called three ways: in calls of a block length the
// compiler does not know (1 at run time), in calls of the constant length 1
// on a local object the compiler keeps in registers, and the same on an
// object in memory, as the oscillator's own is and as a caller's object is.
// Every waveform under PolyBLEP or (BUILD_TABLE) on the correction table, eleven
// pitches; held (getNextSample()) and moving (setFrequency() before each
// sample, a vibrato of 5.5 Hz, 0.3 % deep; the reference the same
// frequencies). The samples of both, whole, hashed. Rows:
//   ON set mode wave f oursHeld oursMoving | refHeldBlock1 refHeldLocal
//      refHeldMemory refMovingLocal refMovingMemory hash held moving
// BUILD_WAVE: 0 the analog triangle, 1 the saw, 2 the square, 3 the sine, 4
// the linear triangle. BUILD_PAD (MSVC): code linked ahead of the rest.
#include "Core/Oscillator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

#define ONE_STR2(x) #x
#define ONE_STR(x) ONE_STR2(x)
#if defined(SET_ID)
#define SET_NAME ONE_STR(SET_ID)
#else
#define SET_NAME "main"
#endif
#if defined(BUILD_TABLE)
#define MODE_NAME "table"
#else
#define MODE_NAME "poly"
#endif
#if !defined(BUILD_WAVE)
#define BUILD_WAVE 0
#endif

#if defined(NO_REFS)
static void refA_render(int, float, float, float*, int, int) {}
static void refA_persample(int, const float*, float, float*, int) {}
static void refA_persample_mem(int, const float*, float, float*, int) {}
#else
extern "C" void refA_render(int shape, float fnorm, float pw, float* out, int n, int block);
extern "C" void refA_persample(int shape, const float* fn, float pw, float* out, int n);
extern "C" void refA_persample_mem(int shape, const float* fn, float pw, float* out, int n);
#endif

#if defined(_MSC_VER)
#define HARNESS_NOINLINE __declspec(noinline)
#else
#define HARNESS_NOINLINE __attribute__((noinline))
#endif

#if defined(BUILD_PAD) && defined(_MSC_VER)
#include <intrin.h>
#define PAD8 __nop(); __nop(); __nop(); __nop(); __nop(); __nop(); __nop(); __nop();
// Code linked ahead of everything else (the first name of the link order):
// 16 bytes of it per BUILD_PAD, so that a build has several layouts.
extern "C" HARNESS_NOINLINE void layoutPad()
{
    PAD8
#if BUILD_PAD >= 2
    PAD8 PAD8
#endif
#if BUILD_PAD >= 3
    PAD8 PAD8
#endif
}
#endif

#ifdef _MSC_VER
namespace timed_calls {
#else
namespace {
#endif

constexpr int kCostN = 1 << 16;
constexpr const char* kWaveName[5] = { "tri", "saw", "sq", "sin", "lin" };
// The reference's shape for each waveform (0: none, the sine).
constexpr int kRefShape[5] = { 2, 1, 4, 0, 2 };

using Osc = dspark::Oscillator<float>;

std::uint64_t hashOf(const float* x, size_t n)
{
    std::uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i)
    {
        std::uint32_t b = 0;
        std::memcpy(&b, &x[i], sizeof(float));
        h = (h ^ b) * 1099511628211ull;
    }
    return h;
}

// Keep initialization after the timed functions in both executables.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
__attribute__((section(".osc_setup")))
#endif
void setUp(Osc& o, double f)
{
    o.prepare(48000.0);
    if constexpr (BUILD_WAVE == 1) o.setWaveform(Osc::Waveform::Saw);
    else if constexpr (BUILD_WAVE == 2) o.setWaveform(Osc::Waveform::Square);
    else if constexpr (BUILD_WAVE == 3) o.setWaveform(Osc::Waveform::Sine);
    else o.setWaveform(Osc::Waveform::Triangle);
    if constexpr (BUILD_WAVE == 4) o.setTriangleShape(Osc::TriangleShape::Linear);
#if defined(BUILD_TABLE)
    o.setAntiAliasing(Osc::AntiAliasing::MinBLEP);
#else
    o.setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
#endif
    o.setFrequency(static_cast<float>(f));
    o.reset();
}

// One loop to a function: loops that share a function share its registers.
HARNESS_NOINLINE void renderHeldSamples(Osc& o, float* out, int n)
{
    for (int i = 0; i < n; ++i) out[i] = o.getNextSample();
}

HARNESS_NOINLINE void renderMovingSamples(Osc& o, float* out, const float* hz, int n)
{
    for (int i = 0; i < n; ++i)
    {
        o.setFrequency(hz[i]);
        out[i] = o.getNextSample();
    }
}

alignas(4096) unsigned char gArena[1 << 16];
int gPass = 0;
constexpr std::size_t kPlace[4] = { 0, 96, 224, 352 };

struct Placed
{
    Osc* o;
    Placed() : o(new (gArena + 32768 + kPlace[gPass & 3]) Osc()) {}
    ~Placed() { o->~Osc(); }
    Placed(const Placed&) = delete;
    Placed& operator=(const Placed&) = delete;
};

template <class Run>
double costNs(Run run, double samples)
{
    double best = 1e30;
    for (int pass = 0; pass < 8; ++pass)
    {
        gPass = pass;
        const auto t0 = std::chrono::steady_clock::now();
        run();
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() / samples);
    }
    return best;
}

// Record the second triangle on precisely the same calls, compiler and
// buffer as the first, including its response to a pitch ramp.
template <class Run>
void recordIntegrated(const char* way, double pitch, int block, float* buffer, Run execute)
{
    constexpr int kN = 1 << 12;
    const double best = costNs([&] {
        for (int i = 0; i < kCostN; i += kN)
            execute(7, i, kN);
    }, kCostN);
    const auto integrated = hashOf(buffer, kN);
    execute(2, kCostN - kN, kN);
    const auto linear = hashOf(buffer, kN);
    std::printf("INT %s %s %s %.1f %d %.5f %016llx %016llx\n", SET_NAME, MODE_NAME, way, pitch, block, best,
                static_cast<unsigned long long>(integrated), static_cast<unsigned long long>(linear));
}

} // namespace
#ifdef _MSC_VER
using namespace timed_calls;
#endif

int main()
{
#if defined(BUILD_PAD) && defined(_MSC_VER)
    layoutPad();
#endif
    std::printf("SZ %s %zu %zu\n", SET_NAME, sizeof(dspark::Oscillator<float>), sizeof(dspark::Oscillator<double>));
    std::vector<float> hz(kCostN), held(kCostN), norm(kCostN), heldNorm(kCostN), whole(kCostN);
    float* const chunk = reinterpret_cast<float*>(gArena);
    constexpr int kChunk = 1 << 12;
    const double pitches[11] = { 110.0, 440.0, 880.0, 1760.0, 2640.0, 3520.0, 5280.0, 7040.0, 10560.0, 11900.0, 14080.0 };
    const int shape = kRefShape[BUILD_WAVE];
    for (const double f : pitches)
    {
        for (int i = 0; i < kCostN; ++i)
        {
            hz[static_cast<size_t>(i)] = static_cast<float>(f * (1.0 + 0.003 * std::sin(6.283185307179586 * 5.5 * i / 48000.0)));
            held[static_cast<size_t>(i)] = static_cast<float>(f);
            norm[static_cast<size_t>(i)] = hz[static_cast<size_t>(i)] / 48000.0f;
            heldNorm[static_cast<size_t>(i)] = static_cast<float>(f / 48000.0);
        }
        const double oursHeld = costNs([&] {
            Placed p;
            setUp(*p.o, f);
            for (int i = 0; i < kCostN; i += kChunk) renderHeldSamples(*p.o, chunk, kChunk);
        }, kCostN);
        const double oursMoving = costNs([&] {
            Placed p;
            setUp(*p.o, f);
            for (int i = 0; i < kCostN; i += kChunk) renderMovingSamples(*p.o, chunk, hz.data() + i, kChunk);
        }, kCostN);
        // The samples of both renders, whole, for the hashes.
        std::uint64_t hashHeld = 0, hashMoving = 0;
        {
            gPass = 0;
            Placed p;
            setUp(*p.o, f);
            for (int i = 0; i < kCostN; i += kChunk) renderHeldSamples(*p.o, whole.data() + i, kChunk);
            hashHeld = hashOf(whole.data(), kCostN);
        }
        {
            gPass = 0;
            Placed p;
            setUp(*p.o, f);
            for (int i = 0; i < kCostN; i += kChunk) renderMovingSamples(*p.o, whole.data() + i, hz.data() + i, kChunk);
            hashMoving = hashOf(whole.data(), kCostN);
        }
        double r[5] = { 0, 0, 0, 0, 0 };
        if (shape != 0)
        {
            r[0] = costNs([&] {
                for (int i = 0; i < kCostN; i += kChunk) refA_render(shape, heldNorm[0], 0.5f, chunk, kChunk, 1);
            }, kCostN);
            r[1] = costNs([&] {
                for (int i = 0; i < kCostN; i += kChunk) refA_persample(shape, heldNorm.data() + i, 0.5f, chunk, kChunk);
            }, kCostN);
            r[2] = costNs([&] {
                for (int i = 0; i < kCostN; i += kChunk) refA_persample_mem(shape, heldNorm.data() + i, 0.5f, chunk, kChunk);
            }, kCostN);
            r[3] = costNs([&] {
                for (int i = 0; i < kCostN; i += kChunk) refA_persample(shape, norm.data() + i, 0.5f, chunk, kChunk);
            }, kCostN);
            r[4] = costNs([&] {
                for (int i = 0; i < kCostN; i += kChunk) refA_persample_mem(shape, norm.data() + i, 0.5f, chunk, kChunk);
            }, kCostN);
        }
        std::printf("ON %s %s %s %.1f %.3f %.3f | %.3f %.3f %.3f %.3f %.3f hash %016llx %016llx\n", SET_NAME, MODE_NAME,
                    kWaveName[BUILD_WAVE], f, oursHeld, oursMoving, r[0], r[1], r[2], r[3], r[4],
                    static_cast<unsigned long long>(hashHeld), static_cast<unsigned long long>(hashMoving));
        if constexpr (BUILD_WAVE == 0)
        {
            recordIntegrated("held", f, 1, chunk, [&](int wave, int, int count) {
                refA_render(wave, heldNorm[0], 0.5f, chunk, count, 1);
            });
            recordIntegrated("heldLocal", f, 1, chunk, [&](int wave, int i, int count) {
                refA_persample(wave, heldNorm.data() + i, 0.5f, chunk, count);
            });
            recordIntegrated("heldMemory", f, 1, chunk, [&](int wave, int i, int count) {
                refA_persample_mem(wave, heldNorm.data() + i, 0.5f, chunk, count);
            });
            recordIntegrated("movingLocal", f, 1, chunk, [&](int wave, int i, int count) {
                refA_persample(wave, norm.data() + i, 0.5f, chunk, count);
            });
            recordIntegrated("movingMemory", f, 1, chunk, [&](int wave, int i, int count) {
                refA_persample_mem(wave, norm.data() + i, 0.5f, chunk, count);
            });
        }
    }
    std::printf("ONEND %s %s %s\n", SET_NAME, MODE_NAME, kWaveName[BUILD_WAVE]);
    return 0;
}
