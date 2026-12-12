// Interleave both readers with held, stopped and moving notes. Save both
// streams for the comparison with the same guard and the original store.
#define _CRT_SECURE_NO_WARNINGS
#include "Core/Oscillator.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace seams {

template <typename T>
bool check(std::FILE* file)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    constexpr W waves[] = { W::Saw, W::Square, W::Triangle, W::Triangle, W::Sine };
    constexpr size_t lengths[] = { 0, 1, 2, 7, 17, 63, 64, 127, 128, 129, 255, 256, 257, 511 };
    constexpr T pitches[] = { T(0), T(32), T(512), T(8192), T(32768), T(0), T(1536), T(8000) };
    std::array<T, 511> out{}, pitch{}, expected{};
    const bool dispatch = dspark::simd::isRuntimeDispatchActive();
    size_t read = 0, wrong = 0;
    for (int set = 0; set <= static_cast<int>(dispatch); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        for (size_t w = 0; w < 5; ++w)
            for (size_t sync = 0; sync < 3; ++sync)
                for (size_t offset = 0; offset < 16; ++offset)
                {
                    O direct, mixed;
                    O* const all[] = { &direct, &mixed };
                    for (auto* osc : all)
                    {
                        osc->prepare(65536.0);
                        osc->setAntiAliasing(O::AntiAliasing::MinBLEP);
                        osc->setSyncAntiAliasing(O::AntiAliasing::MinBLEP);
                        osc->setWaveform(waves[w]);
                        if (w == 3) osc->setTriangleShape(O::TriangleShape::Linear);
                        osc->setFrequency(T(512));
                        osc->setPhase(static_cast<T>(offset) / T(16));
                    }
                    for (size_t k = 0; k < 112; ++k)
                    {
                        const size_t n = lengths[(k + offset) % 14];
                        const size_t way = (k + offset / 4) % 4;
                        const T f = pitches[(k * 5 + offset) % 8];
                        const bool moving = way == 3;
                        for (auto* osc : all)
                        {
                            if (sync != 0 && k % 5 == 0)
                                osc->setSyncRatio(sync == 1 || k % 10 == 0 ? T(2.375) : T(0));
                            if (w == 1 && k % 3 == 0) osc->setPulseWidth(k % 2 ? T(0.0625) : T(0.625));
                            if (!moving) osc->setFrequency(f);
                        }
                        for (size_t j = 0; j < n; ++j)
                        {
                            pitch[j] = pitches[(j / 17 + k + offset) % 8];
                            if (moving) direct.setFrequency(pitch[j]);
                            expected[j] = direct.getNextSample();
                        }
                        if (moving)
                            mixed.processBlock(out.data(), n, pitch.data());
                        else if (way == 0)
                            for (size_t j = 0; j < n; ++j) out[j] = mixed.getNextSample();
                        else
                            mixed.processBlock(out.data(), n);
                        for (size_t j = 0; j < n; ++j)
                            if (!std::isfinite(out[j]) || std::memcmp(&expected[j], &out[j], sizeof(T)) != 0)
                            {
                                if (wrong < 3) std::printf("SEAM %zu %zu %zu %zu %zu %zu %.16g %.16g\n",
                                    sizeof(T), w, sync, offset, k, j, static_cast<double>(expected[j]),
                                    static_cast<double>(out[j]));
                                ++wrong;
                            }
                        if (direct.getPhase() != mixed.getPhase()) ++wrong;
                        if (std::fwrite(out.data(), sizeof(T), n, file) != n ||
                            std::fwrite(expected.data(), sizeof(T), n, file) != n) return false;
                        read += n;
                    }
                }
    }
    dspark::simd::setRuntimeDispatch(dispatch);
    std::printf("SEAMS %zu %zu %zu\n", sizeof(T), read, wrong);
    return wrong == 0;
}


// The longest eligible period is shorter than one correction. Exercise
// both sides of each pitch limit and the final read before the store
// empties. Compare every value with the version that observes all reads.
template <typename T>
bool drains(std::FILE* file)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    constexpr W waves[] = { W::Saw, W::Square, W::Square, W::Triangle, W::Triangle };
    constexpr int counts[] = { 6, 7, 8, 9, 11, 12, 14, 15, 16, 18, 21, 24, 28, 36, 42 };
    constexpr size_t waits[] = { 0, 1, 63, 79, 80, 127, 128, 129, 255, 511 };
    const bool dispatch = dspark::simd::isRuntimeDispatchActive();
    std::array<T, 512> y{}, steps{};
    size_t read = 0, wrong = 0;
    for (int set = 0; set <= static_cast<int>(dispatch); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        for (size_t w = 0; w < 5; ++w)
        {
            O a, b;
            O* const all[] = { &a, &b };
            for (auto* p : all)
            {
                p->prepare(65536.0);
                p->setAntiAliasing(O::AntiAliasing::MinBLEP);
                p->setWaveform(waves[w]);
                if (w == 2) p->setPulseWidth(T(0.0625));
                if (w == 4) p->setTriangleShape(O::TriangleShape::Linear);
            }
            for (int terms : counts)
                for (int side = -1; side <= 1; ++side)
                    for (size_t wait : waits)
                    {
                        const double step = 0.54 / (terms + 1);
                        const T f = static_cast<T>((step + side * (sizeof(T) == 4 ? 0x1p-25 : 0x1p-50)) * 65536.0);
                        const T start = T((wait * 83 + static_cast<size_t>(terms) * 157) & 4095) * T(0x1p-12);
                        for (auto* p : all)
                        {
                            p->setFrequency(f);
                            p->setPhase(start);
                        }
                        auto section = [&](T hz, size_t n, bool moving)
                        {
                            if (moving)
                            {
                                steps.fill(hz);
                                b.processBlock(y.data(), n, steps.data());
                            }
                            else
                            {
                                b.setFrequency(hz);
                                b.processBlock(y.data(), n);
                            }
                            a.setFrequency(hz);
                            for (size_t i = 0; i < n; ++i)
                            {
                                const T v = a.getNextSample();
                                if (!std::isfinite(v) || std::memcmp(&v, &y[i], sizeof(T)) != 0)
                                {
                                    if (wrong < 3)
                                        std::printf("DRAIN %zu %zu %d %d %zu %zu %.16g %.16g\n", sizeof(T),
                                                    w, terms, side, wait, i, double(v), double(y[i]));
                                    ++wrong;
                                }
                            }
                            if (std::fwrite(y.data(), sizeof(T), n, file) != n ||
                                a.getPhase() != b.getPhase() || a.getFrequency() != b.getFrequency()) ++wrong;
                            read += n;
                        };
                        section(f, 1 + (wait & 7), false);
                        section(T(0), wait, false);
                        section(f, 16, true);
                        section(T(32), 128, true);
                        section(f, 512, false);
                    }
        }
    }
    dspark::simd::setRuntimeDispatch(dispatch);
    std::printf("DRAINS %zu %zu %zu\n", sizeof(T), read, wrong);
    return wrong == 0;
}

} // namespace seams

int main()
{
    auto* f = std::fopen("seams.bin", "wb");
    if (f == nullptr) return 1;
    const bool single = seams::check<float>(f);
    const bool dual = seams::check<double>(f);
    const bool shortPitch = seams::drains<float>(f);
    const bool longPitch = seams::drains<double>(f);
    return std::fclose(f) == 0 && single && dual && shortPitch && longPitch ? 0 : 1;
}
