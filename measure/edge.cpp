// Check the public sample and block interfaces on grid boundaries,
// discontinuities, abrupt changes and stationary phases. No timing here.
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "Core/Oscillator.h"
#include "Core/SimdOps.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace edges {
std::FILE* saved = nullptr;
#ifdef MATCH_LAST
std::FILE* source = nullptr;
#endif
template<class T>
using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template<class T>
bool equal(T a, T b)
{
    return std::bit_cast<Bits<T>>(a) == std::bit_cast<Bits<T>>(b);
}

constexpr double unit = 0x1p-52;
constexpr std::array<double, 31> increments{
    0.0, unit, 2 * unit, 511 * unit, 512 * unit, 1023 * unit, 1024 * unit,
    450359 * unit, 450360 * unit, 450361 * unit, 1.e-7, 0.001, 0.025,
    0.03125 - unit, 0.03125, 0.03125 + unit, 0.0625 - unit, 0.0625, 0.0625 + unit,
    0.125 - unit, 0.125, 0.125 + unit, 0.25 - unit, 0.25, 0.25 + unit, 0.33, 0.49,
    0.5 - unit, 0.5, 0.55, -0.5};
constexpr std::array<double, 8> starts{0.0, unit, 0.1, 0.5 - unit, 0.5, 0.75, 0.99, 1.0 - unit};
constexpr std::array<double, 5> widths{0.01, 0.1, 0.5, 0.9, 0.99};
constexpr std::array<double, 4> rates{44100.0, 48000.0, 65536.0, 96000.0};
constexpr std::array<size_t, 16> spans{1, 2, 3, 5, 16, 7, 32, 63, 64, 65, 16, 127, 512, 3, 16, 1};

template<class T>
void check(int wave, bool table, bool wide)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    using S = typename O::TriangleShape;
    constexpr std::array<W, 5> waves{W::Sine, W::Saw, W::Square, W::Triangle, W::Triangle};
    std::uint64_t hash = 1469598103934665603ull;
    std::size_t count = 0, mismatch = 0, state = 0, flags = 0, nonfinite = 0;
    std::array<T, 512> hz{}, ref{}, out{};
    for (double rate : rates)
        for (double width : widths)
            for (double ph : starts)
                for (int pattern = 0; pattern < 5; ++pattern)
                {
                    if (wave != 2 && width != 0.5) continue;
                    O a, b;
                    O* const pair[] = {&a, &b};
                    for (auto* p : pair)
                    {
                        p->prepare(rate);
                        p->setWaveform(waves[wave]);
                        if (wave == 4) p->setTriangleShape(S::Linear);
                        p->setPulseWidth(T(width));
                        p->setAntiAliasing(table ? A::MinBLEP : A::PolyBLEP);
                        p->setFrequency(T(rate * (pattern == 1 ? 0.125 : 0.001)));
                        p->reset();
                        p->setPhase(T(ph));
                    }
                    std::size_t at = 0;
                    for (std::size_t k = 0; k < spans.size(); ++k)
                    {
                        const auto n = spans[k];
                        const bool held = k % 5 == 1 || k % 5 == 3;
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            const auto j = held ? at : at + i;
                            double f = increments[j % increments.size()];
                            if (pattern == 1) f = (j % 4 == 0) ? 0.0 : (j % 4 == 1 ? 0.5 : 0.25);
                            if (pattern == 2) f = increments[1 + j % 10];
                            if (pattern == 3) f = 0.03125 + (int(j % 5) - 2) * unit;
                            if (pattern == 4) f = 0.23 + 0.22 * std::sin(static_cast<double>(j) * 0.0253);
                            hz[i] = T(f * rate);
                        }
                        if (k % 3 == 2 && wave == 2)
                        {
                            a.setPulseWidth(T(1.0 - width));
                            b.setPulseWidth(T(1.0 - width));
                        }
                        std::feclearexcept(FE_ALL_EXCEPT);
                        if (held) { a.setFrequency(hz[0]); b.setFrequency(hz[0]); }
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            if (!held) a.setFrequency(hz[i]);
                            ref[i] = a.getNextSample();
                        }
                        const int scalar = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
                        std::feclearexcept(FE_ALL_EXCEPT);
                        b.processBlock(out.data(), 0);
                        b.processBlock(out.data(), 0, hz.data());
                        if (held) b.processBlock(out.data(), n);
                        else b.processBlock(out.data(), n, hz.data());
                        const int block = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
                        if ((scalar || block) && ++flags <= 3)
                            std::printf("FLAGS wave %d table %d bytes %zu rate %.0f phase %.17g pattern %d block %zu n %zu flags %d %d\n",
                                        wave, table, sizeof(T), rate, ph, pattern, k, n, scalar, block);
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            hash = (hash ^ std::bit_cast<Bits<T>>(out[i])) * 1099511628211ull;
                            nonfinite += !std::isfinite(out[i]) || !std::isfinite(ref[i]);
                            if (!equal(ref[i], out[i]) && ++mismatch <= 4)
                                std::printf("DIFF wave %d table %d bytes %zu rate %.0f width %.17g phase %.17g pattern %d block %zu n %zu held %d index %zu hz %.17g out %.17g ref %.17g\n",
                                            wave, table, sizeof(T), rate, width, ph, pattern, k, n, held, i,
                                            double(hz[i]), double(out[i]), double(ref[i]));
                        }
                        if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++state;
                        count += n;
                        at += n;
                    }
                }
    std::printf("GRID scalar %zu wide %d wave %d table %d count %zu differences %zu states %zu nonfinite %zu flagged %zu hash %llu\n",
                sizeof(T), wide, wave, table, count, mismatch, state, nonfinite, flags, static_cast<unsigned long long>(hash));
    std::fflush(stdout);
}

// Repeat switches while the previous sample may have left a residual.
// Compare the scalar path and mixed callbacks within a build, and the
// complete hashes of both across builds of the same target.
template<class T>
void interchange(bool line, bool wide)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    using S = typename O::TriangleShape;
    constexpr std::array<std::size_t, 13> sizes{1, 0, 3, 64, 2, 1, 5, 16, 1, 33, 512, 7, 1};
    constexpr std::array<T, 8> duties{T(0.5), T(0.5), T(0.01), T(0.5), T(0.37), T(0.99), T(0.5), T(0.499999999)};
    std::array<T, 512> hz{}, x{}, y{};
    std::uint64_t ha = 1469598103934665603ull, hb = ha;
    std::size_t errors = 0, state = 0, count = 0;
    for (double rate : rates)
    {
        O a, b;
        O* const pair[] = {&a, &b};
        for (auto* p : pair)
        {
            p->prepare(rate);
            p->setWaveform(line ? W::Triangle : W::Square);
            p->setTriangleShape(S::Linear);
            p->setAntiAliasing(A::PolyBLEP);
            p->setFrequency(T(rate * 0.125));
            p->reset();
        }
        std::uint32_t random = 17;
        for (std::size_t k = 0; k < 8000; ++k)
        {
            const std::size_t n = sizes[k % sizes.size()];
            const bool moving = k % 7 < 4;
            const bool table = k % 131 >= 124;
            const bool sync = k % 83 >= 75;
            for (std::size_t i = 0; i < std::max(n, std::size_t(1)); ++i)
            {
                random = random * 1664525u + 1013904223u;
                const double inc = (k % 11 < 2) ? increments[random % increments.size()]
                                                : static_cast<double>(random) * 0x1p-33;
                hz[i] = static_cast<T>(rate * inc);
            }
            for (auto* p : pair)
            {
                if (k % 911 == 0) p->reset();
                if (k % 41 == 0) p->setPhase(T(starts[(k / 41) % starts.size()]));
                if (k % 113 == 0) p->setWaveform(W::Saw);
                if (k % 113 == 1) p->setWaveform(line ? W::Triangle : W::Square);
                p->setAntiAliasing(table ? A::MinBLEP : A::PolyBLEP);
                p->setSyncAntiAliasing(k % 166 < 83 ? A::PolyBLEP : A::MinBLEP);
                p->setSyncRatio(sync ? T(2.75) : T(0));
                if (!moving) p->setFrequency(hz[0]);
                p->setPulseWidth(duties[(k / 3) % duties.size()]);
                p->setTriangleShape((line ? (k % 71 < 67) : (k % 2 == 0)) ? S::Linear : S::Analog);
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                if (moving) a.setFrequency(hz[i]);
                x[i] = a.getNextSample();
            }
            const std::size_t lead = (n != 0 && k % 3 != 0) ? 1 : 0;
            if (lead != 0)
            {
                if (moving) b.setFrequency(hz[0]);
                y[0] = b.getNextSample();
            }
            if (moving) b.processBlock(y.data() + lead, n - lead, hz.data() + lead);
            else b.processBlock(y.data() + lead, n - lead);
            for (std::size_t i = 0; i < n; ++i)
            {
                ha = (ha ^ std::bit_cast<Bits<T>>(x[i])) * 1099511628211ull;
                hb = (hb ^ std::bit_cast<Bits<T>>(y[i])) * 1099511628211ull;
                if ((!equal(x[i], y[i]) || !std::isfinite(x[i])) && ++errors <= 4)
                    std::printf("SWITCH line %d scalar %zu rate %.0f k %zu n %zu i %zu hz %.17g x %.17g y %.17g\n",
                                line, sizeof(T), rate, k, n, i, double(hz[i]), double(x[i]), double(y[i]));
            }
            count += n;
            if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++state;
        }
    }
    std::printf("MIX scalar %zu wide %d line %d count %zu differences %zu states %zu hash %llu %llu\n",
                sizeof(T), wide, line, count, errors, state,
                static_cast<unsigned long long>(ha), static_cast<unsigned long long>(hb));
}

template<class T>
void unrelated()
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    using S = typename O::TriangleShape;
    constexpr std::array<W, 2> waves{W::Saw, W::Square};
    for (auto wave : waves)
    {
        O a, b;
        O* const pair[] = {&a, &b};
        for (auto* p : pair)
        {
            p->prepare(65536.0);
            p->setWaveform(wave);
            p->setAntiAliasing(A::PolyBLEP);
            p->setFrequency(T(8192));
            p->setPhase(T(0.9375));
            (void) p->getNextSample();
            p->setFrequency(T(2048));
        }
        b.setTriangleShape(S::Linear);
        const double x = a.getNextSample(), y = b.getNextSample();
        std::printf("UNCHANGED wave %d bytes %zu before %.17g after %.17g equal %d\n",
                    int(wave), sizeof(T), x, y, x == y);
    }
}
// Count long enough to switch to harmonics, move pitch and width, and
// compare a new run at a held pitch with one sample at a time.
template<class T>
void sustained(bool wide)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    using S = typename O::TriangleShape;
    constexpr std::array<W, 4> forms{W::Saw, W::Square, W::Triangle, W::Triangle};
    constexpr std::array<double, 9> steps{0.011, 0.1, 0.25, 0.125, 0.499, 0.0, 0.5, 0.016, 0.2};
    constexpr std::array<double, 4> skew{0.5, 0.01, 0.99, 0.175};
    constexpr std::array<std::size_t, 9> chunks{1, 16, 512, 33, 2, 19, 127, 64, 3};
    std::array<T, 512> hz{}, out{};
    for (std::size_t wave = 0; wave < forms.size(); ++wave)
    {
        std::uint64_t hash = 1469598103934665603ull;
        std::size_t count = 0, states = 0, diff = 0, flags = 0;
        for (const double rate : rates)
        {
            O a, b;
            const std::array<O*, 2> players{&a, &b};
            for (auto* p : players)
            {
                p->prepare(rate);
                p->setWaveform(forms[wave]);
                if (wave == 3) p->setTriangleShape(S::Linear);
                p->setAntiAliasing(A::MinBLEP);
                p->setFrequency(T(rate * 0.002));
                p->setPhase(T(0.75));
            }
            std::size_t block = 0;
            for (std::size_t p = 0; p < steps.size(); ++p)
            {
                const T width = T(skew[p % skew.size()]);
                a.setPulseWidth(width);
                b.setPulseWidth(width);
                for (std::size_t i = 0; i < 8192; )
                {
                    const bool moving = i < 768;
                    const std::size_t end = moving ? 768 : 8192;
                    const std::size_t n = std::min(chunks[block++ % chunks.size()], end - i);
                    for (std::size_t j = 0; j < n; ++j)
                    {
                        const double ratio = moving ? steps[(i + j) % steps.size()] : steps[p];
                        hz[j] = T(ratio * rate);
                    }
                    std::feclearexcept(FE_ALL_EXCEPT);
                    if (moving) b.processBlock(out.data(), n, hz.data());
                    else
                    {
                        b.setFrequency(hz[0]);
                        b.processBlock(out.data(), n);
                    }
                    const int mask = FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW;
                    const int fromBlock = std::fetestexcept(mask);
                    if constexpr (sizeof(T) == 8)
                        if (std::fwrite(out.data(), sizeof(T), n, saved) != n) std::abort();
                    std::feclearexcept(FE_ALL_EXCEPT);
                    for (std::size_t j = 0; j < n; ++j)
                    {
                        a.setFrequency(hz[j]);
                        const T ref = a.getNextSample();
                        if (!equal(ref, out[j]) && ++diff <= 2)
                            std::printf("DIFF wave %zu rate %.0f bytes %zu pitch %zu i %zu n %zu j %zu ref %.17g out %.17g\n",
                                        wave, rate, sizeof(T), p, i, n, j, double(ref), double(out[j]));
                        hash = (hash ^ std::bit_cast<Bits<T>>(out[j])) * 1099511628211ull;
                    }
                    states += a.getFrequency() != b.getFrequency() || a.getPhase() != b.getPhase();
                    const int fromSamples = std::fetestexcept(mask);
                    if ((fromBlock | fromSamples) != 0 && ++flags <= 3)
                        std::printf("EXCEPTION rate %.0f wave %zu bytes %zu pitch %zu start %zu hz %g block %d samples %d div %d invalid %d overflow %d\n",
                                    rate, wave, sizeof(T), p, i, double(hz[0]), fromBlock, fromSamples,
                                    FE_DIVBYZERO, FE_INVALID, FE_OVERFLOW);
                    count += n;
                    i += n;
                }
#ifdef MATCH_LAST
                if constexpr (sizeof(T) == 8)
                {
                    if (std::fseek(source, 8191L * 8, SEEK_CUR) != 0) std::abort();
                    T value{};
                    if (std::fread(&value, sizeof(T), 1, source) != 1) std::abort();
                    if (wave == 2 && (p == 2 || p == 3 || p == 6))
                    {
                        a.restoreAnalogLast(value);
                        b.restoreAnalogLast(value);
                    }
                }
#endif
            }
        }
        std::printf("HOLD scalar %zu wide %d wave %zu count %zu differences %zu states %zu flagged %zu hash %llu\n",
                    sizeof(T), wide, wave, count, diff, states, flags, static_cast<unsigned long long>(hash));
    }
}
} // namespace edges

int main()
{
#ifdef MATCH_LAST
    edges::saved = std::fopen("matched.bin", "wb");
    edges::source = std::fopen("held.bin", "rb");
    if (!edges::source) return 1;
#else
    edges::saved = std::fopen("held.bin", "wb");
#endif
    if (!edges::saved) return 1;
    const bool wide = dspark::simd::isRuntimeDispatchActive();
    for (int set = 0; set <= int(wide); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        for (int line = 0; line < 2; ++line)
        {
            edges::interchange<float>(line != 0, set != 0);
            edges::interchange<double>(line != 0, set != 0);
        }
        edges::sustained<float>(set != 0);
        edges::sustained<double>(set != 0);
        edges::unrelated<float>();
        edges::unrelated<double>();
        for (int mode = 0; mode < 2; ++mode)
            for (int wave = 0; wave < 5; ++wave)
            {
                edges::check<float>(wave, mode != 0, set != 0);
                edges::check<double>(wave, mode != 0, set != 0);
            }
    }
#ifdef MATCH_LAST
    if (std::fgetc(edges::source) != EOF || std::fclose(edges::source) != 0) return 1;
#endif
    return std::fclose(edges::saved) != 0;
}
