// Check all pitches and block lengths on the signals in the timed census.
#ifdef TRACE
#define _CRT_SECURE_NO_WARNINGS
inline int steadyTrialEntries = 0;
#endif
#include "Core/Oscillator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>
#include <cfenv>
#if defined(_MSC_VER)
#define HARNESS_NOINLINE __declspec(noinline)
#else
#define HARNESS_NOINLINE __attribute__((noinline))
#endif

namespace profiles {

constexpr int kCostN = 1 << 16;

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

void setUp(Osc& o, double f, int wave, bool table)
{
    o.prepare(48000.0);
    if (wave == 1) o.setWaveform(Osc::Waveform::Saw);
    else if (wave == 2) o.setWaveform(Osc::Waveform::Square);
    else if (wave == 3) o.setWaveform(Osc::Waveform::Sine);
    else o.setWaveform(Osc::Waveform::Triangle);
    if (wave == 4) o.setTriangleShape(Osc::TriangleShape::Linear);
    o.setAntiAliasing(table ? Osc::AntiAliasing::MinBLEP : Osc::AntiAliasing::PolyBLEP);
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
} // namespace profiles

int main()
{
    using namespace profiles;
    bool ok = true;
#ifdef TRACE
    std::FILE* rampFile = std::fopen("ramp.bin", "wb");
    if (!rampFile) return 1;
#endif
    std::vector<float> hz(kCostN), held(kCostN), whole(kCostN), steps(kCostN);
    constexpr int kChunk = 1 << 12;
    const int blocks[4] = { 16, 64, 512, 1 };
    const double pitches[17] = { 110, 440, 880, 1760, 2640, 3520, 5280, 7040, 10560, 11900, 14080, 375, 750, 1500, 3000, 6000, 12000 };
    for (const double f : pitches)
    {
        for (int i = 0; i < kCostN; ++i)
        {
            hz[static_cast<size_t>(i)] = static_cast<float>(f * (1.0 + 0.003 * std::sin(6.283185307179586 * 5.5 * i / 48000.0)));
            held[static_cast<size_t>(i)] = static_cast<float>(f);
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
        for (int wave = 0; wave < 5; ++wave)
        for (int mode = 0; mode < 2; ++mode)
        for (int way = 0; way < 3; ++way)
        {
            const float* const freq = way == 0 ? held.data() : way == 1 ? hz.data() : steps.data();
            std::uint64_t first = 0;
            for (int b = 0; b < 4; ++b)
            {
                const int block = blocks[b];
#ifdef TRACE
                if (mode != 1 || way != 2 || block != 16 ||
                    !((wave == 1 && f == 3000) || ((wave == 2 || wave == 4) && f == 1500))) continue;
#endif
                const Lines& ln = lines[b < 3 ? b : 0];
                const int w = b < 3 ? way : (way == 0 ? 3 : 4);
                Osc o;
                setUp(o, f, wave, mode != 0);
#ifdef TRACE
                steadyTrialEntries = 0;
#endif
                std::feclearexcept(FE_ALL_EXCEPT);
                for (int i = 0; i < kCostN; i += kChunk)
                    render(o, whole.data() + i, freq + i, ln, kChunk, block, w);
                const int flags = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
                const auto hash = hashOf(whole.data(), kCostN);
#ifdef TRACE
                const int entries = steadyTrialEntries;
                const int mask = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
                setUp(o, f, wave, true);
                steadyTrialEntries = 0;
                int at = -1;
                std::feclearexcept(FE_ALL_EXCEPT);
                for (int i = 0; i < kCostN; ++i)
                {
                    const int j = (i / 16) & 15;
                    o.setFrequency(static_cast<float>(ln.start[j] + ln.step[j] * (1 + (i & 15))));
                    if (o.getNextSample() != whole[static_cast<std::size_t>(i)]) ok = false;
                    if (at < 0 && steadyTrialEntries) at = i;
                }
                std::printf("RAMP %d %.0f %016llx %d %d %d %d\n", wave, f,
                    static_cast<unsigned long long>(hash), entries, steadyTrialEntries, at, flags);
                if (std::fetestexcept(mask) || entries != steadyTrialEntries) ok = false;
                if (std::fwrite(whole.data(), sizeof(float), whole.size(), rampFile) != whole.size()) return 1;
#endif
                if (b == 0) first = hash;
                if (flags != 0 || (way != 2 && hash != first)) ok = false;
                for (float val : whole) if (!std::isfinite(val)) ok = false;
                std::printf("PROFILE %d %d %d %.0f %d %016llx %d\n", mode, wave, way, f,
                            block, static_cast<unsigned long long>(hash), flags);
            }
        }
    }
#ifdef TRACE
    if (std::fclose(rampFile) != 0) return 1;
#endif
    return ok ? 0 : 1;
}
