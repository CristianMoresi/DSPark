// What the oscillator costs against reference A: every waveform, under
// PolyBLEP or (BUILD_TABLE) on the correction table, in blocks of 16, 64 and
// 512 and one sample at a time, four rows a pitch:
//   held     processBlock(out, n); the reference in the same blocks.
//   moving   processBlock(out, n, frequencies), a vibrato of 5.5 Hz, 0.3 %
//            deep (setFrequency() before each sample in the column of one
//            sample); the reference in the same blocks, its pitch moved
//            before every call through sixteen steps (not the same signal).
//   moving1  moving's own figures against the reference called one sample
//            at a time with the same frequencies (the same signal).
//   ramp     the same signal for both: the reference's sixteen steps, each
//            block a line from the step before to its own, reached at the
//            block's last sample (the reference's own interpolation). With
//            HAS_RAMP processBlock() with a FrequencyRamp; without it
//            processBlock() with the line's frequencies, filled per block.
//            The column of one sample: setFrequency() before each.
// BUILD_WAVE: 0 the analog triangle, 1 the saw, 2 the square, 3 the sine, 4
// the linear triangle.
#include "Core/Oscillator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

#define CENSUS_STR2(x) #x
#define CENSUS_STR(x) CENSUS_STR2(x)
#if defined(SET_ID)
#define SET_NAME CENSUS_STR(SET_ID)
#elif defined(BUILD_ALT)
#define SET_NAME "main2"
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
static void refA_moving(int, const float*, float, float*, int, int) {}
static void refA_render(int, float, float, float*, int, int) {}
static void refA_persample(int, const float*, float, float*, int) {}
#else
extern "C" void refA_moving(int shape, const float* f16, float pw, float* out, int n, int block);
extern "C" void refA_render(int shape, float fnorm, float pw, float* out, int n, int block);
extern "C" void refA_persample(int shape, const float* fn, float pw, float* out, int n);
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

// The lines of the ramp row for one block length: the start and the step of
// the line of each of the sixteen blocks, in Hz.
struct Lines
{
    double start[16];
    double step[16];
};

// One loop to a function: loops that share a function share its registers.
HARNESS_NOINLINE void renderHeldBlocks(Osc& o, float* out, int n, int block)
{
    for (int i = 0; i < n; i += block) o.processBlock(out + i, static_cast<size_t>(std::min(block, n - i)));
}

HARNESS_NOINLINE void renderMovingBlocks(Osc& o, float* out, const float* hz, int n, int block)
{
    for (int i = 0; i < n; i += block) o.processBlock(out + i, static_cast<size_t>(std::min(block, n - i)), hz + i);
}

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

#if defined(HAS_RAMP)
HARNESS_NOINLINE void renderRampBlocks(Osc& o, float* out, const Lines& lines, int n, int block)
{
    int j = 0;
    for (int i = 0; i < n; i += block, j = (j + 1) & 15)
    {
        dspark::FrequencyRamp r;
        r.start = lines.start[j];
        r.step = lines.step[j];
        r.at = 1;
        o.processBlock(out + i, static_cast<size_t>(std::min(block, n - i)), r);
    }
}
#else
HARNESS_NOINLINE void renderRampBlocks(Osc& o, float* out, const Lines& lines, int n, int block)
{
    float hz[512];
    int j = 0;
    for (int i = 0; i < n; i += block, j = (j + 1) & 15)
    {
        const int m = std::min(block, n - i);
        for (int k = 0; k < m; ++k) hz[k] = static_cast<float>(lines.start[j] + lines.step[j] * (1 + k));
        o.processBlock(out + i, static_cast<size_t>(m), hz);
    }
}
#endif

// way 0 held, 1 moving, 2 ramp (blocks); 3 held, 4 moving or ramp (one
// sample at a time, the frequencies of hz).
inline void render(Osc& o, float* out, const float* hz, const Lines& lines, int n, int block, int way)
{
    switch (way)
    {
        case 0: renderHeldBlocks(o, out, n, block); break;
        case 1: renderMovingBlocks(o, out, hz, n, block); break;
        case 2: renderRampBlocks(o, out, lines, n, block); break;
        case 3: renderHeldSamples(o, out, n); break;
        default: renderMovingSamples(o, out, hz, n); break;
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

#if BUILD_WAVE == 2 && !defined(BUILD_TABLE)
using Pulse64 = dspark::Oscillator<double>;

alignas(4096) double pulseBuffer[kCostN];
alignas(4096) double pulsePitch[kCostN];
alignas(4096) float pulseNorm[kCostN];
alignas(4096) float pulseRef[kCostN];

HARNESS_NOINLINE void renderPulse64(Pulse64& osc, int block)
{
    for (int i = 0; i < kCostN; i += block)
        osc.processBlock(pulseBuffer + i, static_cast<size_t>(block), pulsePitch + i);
}

// Off-grid and exact widths, with steps on both sides of the
// correction threshold as well as a continuously moving pitch.
HARNESS_NOINLINE void pulseWidths()
{
    const int blocks[] = {16, 64, 512, 1};
    const double pitch[] = {0, 0, 0, 27.5, 110, 440, 880, 2640, 5280};
    const double width[] = {0.01, 0.1, 0.5, 0.01, 0.1, 0.125, 0.9, 0.3, 0.49};
    for (int row = 0; row < 9; ++row)
    {
        for (int i = 0; i < kCostN; ++i)
        {
            if (row < 3)
            {
                const int ticks[] = {450358, 450361, 450359, 450360, 0, 1};
                pulsePitch[i] = 48000.0 * (ticks[i % 6] * 0x1p-52);
            }
            else
            {
                const double ratio = 1.0 + 0.003 * std::sin(6.283185307179586 * 5.5 * i / 48000.0);
                pulseNorm[i] = static_cast<float>(pitch[row] * ratio / 48000.0);
                pulsePitch[i] = static_cast<double>(pulseNorm[i]) * 48000.0;
            }
        }
        // The reference has a positive minimum step. Only the six
        // normal pitches are in its supported range.
        if (row >= 3)
        {
            const double ref = costNs([&] {
                refA_persample(kRefShape[2], pulseNorm, static_cast<float>(width[row]), pulseRef, kCostN);
            }, kCostN);
            std::printf("WREF %s %d %.5f %016llx\n", SET_NAME, row, ref,
                        static_cast<unsigned long long>(hashOf(pulseRef, kCostN)));
        }
        for (int block : blocks)
        {
            const double ns = costNs([&] {
                auto* osc = new (gArena + 32768 + kPlace[gPass & 3]) Pulse64();
                osc->prepare(48000.0);
                osc->setWaveform(Pulse64::Waveform::Square);
                osc->setAntiAliasing(Pulse64::AntiAliasing::PolyBLEP);
                osc->setPulseWidth(width[row]);
                osc->setFrequency(pulsePitch[0]);
                osc->reset();
                renderPulse64(*osc, block);
                osc->~Pulse64();
            }, kCostN);
            std::uint64_t hash = 1469598103934665603ull;
            for (double sample : pulseBuffer)
            {
                std::uint64_t bits = 0;
                std::memcpy(&bits, &sample, sizeof(bits));
                hash = (hash ^ bits) * 1099511628211ull;
            }
            std::printf("LOW %s %d %d %.5f %016llx\n", SET_NAME, row, block, ns,
                        static_cast<unsigned long long>(hash));
        }
    }
}
#endif

void printRow(const char* way, double f, const double* ns, const double* ra, const std::uint64_t* hash)
{
    std::printf("CE %s %s %s %s %.1f %.3f %.3f %.3f %.3f ref %.3f %.3f %.3f %.3f hash %016llx %016llx %016llx %016llx\n",
                SET_NAME, MODE_NAME, kWaveName[BUILD_WAVE], way, f, ns[0], ns[1], ns[2], ns[3], ra[0], ra[1], ra[2],
                ra[3], static_cast<unsigned long long>(hash[0]), static_cast<unsigned long long>(hash[1]),
                static_cast<unsigned long long>(hash[2]), static_cast<unsigned long long>(hash[3]));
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
    std::vector<float> hz(kCostN), held(kCostN), whole(kCostN), steps(kCostN), norm(kCostN);
    float* const chunk = reinterpret_cast<float*>(gArena);
    constexpr int kChunk = 1 << 12;
    const int blocks[4] = { 16, 64, 512, 1 };
    const double pitches[17] = { 110, 440, 880, 1760, 2640, 3520, 5280, 7040, 10560, 11900, 14080, 375, 750, 1500, 3000, 6000, 12000 };
    const int shape = kRefShape[BUILD_WAVE];
    for (const double f : pitches)
    {
        for (int i = 0; i < kCostN; ++i)
        {
            hz[static_cast<size_t>(i)] = static_cast<float>(f * (1.0 + 0.003 * std::sin(6.283185307179586 * 5.5 * i / 48000.0)));
            held[static_cast<size_t>(i)] = static_cast<float>(f);
            norm[static_cast<size_t>(i)] = hz[static_cast<size_t>(i)] / 48000.0f;
        }
        // The reference's sixteen steps, as it takes them, and the lines of
        // the ramp row for each block length; one sample at a time, each
        // sample at its step.
        float norms[16];
        for (int k = 0; k < 16; ++k) norms[k] = static_cast<float>(f * (1.0 + 0.0005 * k) / 48000.0);
        for (int i = 0; i < kCostN; ++i) steps[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(norms[i & 15]) * 48000.0);
        Lines lines[3];
        for (int b = 0; b < 3; ++b)
            for (int j = 0; j < 16; ++j)
            {
                const double from = static_cast<double>(norms[(j + 15) & 15]) * 48000.0;
                const double to = static_cast<double>(norms[j]) * 48000.0;
                lines[b].start[j] = from;
                lines[b].step[j] = (to - from) / blocks[b];
            }
        double movingNs[4] = { 0, 0, 0, 0 }, movingRa[4] = { 0, 0, 0, 0 };
        std::uint64_t movingHash[4] = { 0, 0, 0, 0 };
        for (int way = 0; way < 3; ++way)
        {
            const float* const freq = (way == 0) ? held.data() : (way == 1) ? hz.data() : steps.data();
            double ns[4];
            std::uint64_t hash[4];
            for (int b = 0; b < 4; ++b)
            {
                const int block = blocks[b];
                const Lines& ln = lines[b < 3 ? b : 0];
                const int w = b < 3 ? way : (way == 0 ? 3 : 4);
                ns[b] = costNs([&] {
                    Placed p;
                    setUp(*p.o, f);
                    for (int i = 0; i < kCostN; i += kChunk) render(*p.o, chunk, freq + i, ln, kChunk, block, w);
                }, kCostN);
                // The samples of the same render, whole, for the hash.
                Osc& o = *new (gArena + 49152) Osc();
                setUp(o, f);
                for (int i = 0; i < kCostN; i += kChunk) render(o, whole.data() + i, freq + i, ln, kChunk, block, w);
                hash[b] = hashOf(whole.data(), kCostN);
                o.~Osc();
            }
            double ra[4] = { 0, 0, 0, 0 };
            if (shape != 0 && way != 2)
                for (int b = 0; b < 4; ++b)
                    ra[b] = costNs([&] {
                        for (int i = 0; i < kCostN; i += kChunk)
                        {
                            if (way) refA_moving(shape, norms, 0.5f, chunk, kChunk, blocks[b]);
                            else refA_render(shape, norms[0], 0.5f, chunk, kChunk, blocks[b]);
                        }
                    }, kCostN);
            if (way == 1)
            {
                std::copy(ns, ns + 4, movingNs);
                std::copy(ra, ra + 4, movingRa);
                std::copy(hash, hash + 4, movingHash);
                printRow("moving", f, ns, ra, hash);
                // The same figures against the reference one sample at a
                // time with the same frequencies.
                double one[4] = { 0, 0, 0, 0 };
                if (shape != 0)
                {
                    const double r = costNs([&] {
                        for (int i = 0; i < kCostN; i += kChunk)
                            refA_persample(shape, norm.data() + i, 0.5f, chunk, kChunk);
                    }, kCostN);
                    for (double& x : one) x = r;
                }
                printRow("moving1", f, ns, one, hash);
            }
            else if (way == 2)
            {
                printRow("ramp", f, ns, movingRa, hash);
            }
            else
            {
                printRow("held", f, ns, ra, hash);
            }
        }
        (void) movingNs;
        (void) movingHash;
    }
#if BUILD_WAVE == 2 && !defined(BUILD_TABLE)
    pulseWidths();
#endif
    std::printf("CEND %s %s %s\n", SET_NAME, MODE_NAME, kWaveName[BUILD_WAVE]);
    return 0;
}
