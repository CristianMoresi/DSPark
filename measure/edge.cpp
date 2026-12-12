// Check the public sample and block interfaces on grid boundaries,
// discontinuities, abrupt changes and stationary phases. No timing here.
#include "Core/Oscillator.h"
#include "Core/SimdOps.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <vector>

#ifndef DSPARK_ARC_MODE
#define DSPARK_ARC_MODE 0
#endif

namespace edges {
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
            }
        }
        std::printf("HOLD scalar %zu wide %d wave %zu count %zu differences %zu states %zu flagged %zu hash %llu\n",
                    sizeof(T), wide, wave, count, diff, states, flags, static_cast<unsigned long long>(hash));
    }
}
// The correction, phase history and edge factors must survive all the
// ways to leave and reenter a held triangle. Compare the entire sequence
// and its final state between builds as well as within each build.
template<class T>
void revisit(bool wide)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    using S = typename O::TriangleShape;
    constexpr std::array<std::size_t, 9> blocks{1, 16, 0, 3, 64, 512, 2, 33, 7};
    constexpr std::array<double, 8> pitch{0.0, unit, 0.125, 0.25, 0.25 + unit, 0.374, 0.5 - unit, 0.5};
    constexpr std::array<W, 4> forms{W::Sine, W::Saw, W::Square, W::Triangle};
    std::array<T, 512> y{};
    std::size_t count = 0, states = 0, errors = 0, flags = 0;
    std::uint64_t hash = 1469598103934665603ull;
    for (double rate : rates)
    {
        O a, b;
        O* const pair[] = {&a, &b};
        for (auto* p : pair)
        {
            p->prepare(rate);
            p->setWaveform(W::Triangle);
            p->setAntiAliasing(A::PolyBLEP);
            p->reset();
        }
        for (std::size_t j = 0; j < 2048; ++j)
        {
            const T value = T(pitch[j % 8] * rate);
            const T start = T((j & 8) ? 0.5 - pitch[j % 8] : starts[(j / 16) % starts.size()]);
            const auto select = (j / 8) % 16;
            for (std::size_t pass = 0; pass < 4; ++pass)
            {
                const auto n = pass == 0 ? std::size_t(17) : blocks[(j + pass) % blocks.size()];
                for (auto* p : pair)
                {
                    if (pass == 0)
                    {
                        p->setFrequency(value);
                        p->setPhase(start);
                    }
                    else if (pass == 1)
                    {
                        p->setWaveform(forms[select % 4]);
                        p->setTriangleShape((select & 4) ? S::Linear : S::Analog);
                        p->setPulseWidth(T(0.25));
                        p->setAntiAliasing((select & 8) ? A::MinBLEP : A::PolyBLEP);
                        p->setSyncAntiAliasing((j & 128) ? A::MinBLEP : A::PolyBLEP);
                        if (j & 256) p->setSyncRatio(T(2.75));
                        if (j & 512) p->setFrequency(T(pitch[(j + 3) % 8] * rate));
                        if (j & 1024) p->reset();
                    }
                    else if (pass == 2)
                    {
                        p->setSyncRatio(T(0));
                        p->setAntiAliasing(A::PolyBLEP);
                        p->setTriangleShape(S::Analog);
                        p->setWaveform(W::Triangle);
                        p->setFrequency(value);
                    }
                    else p->setFrequency(T(pitch[(j + 1) % 8] * rate));
                }
                std::feclearexcept(FE_ALL_EXCEPT);
                b.processBlock(y.data(), n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const T x = a.getNextSample();
                    hash = (hash ^ std::bit_cast<Bits<T>>(x)) * 1099511628211ull;
                    if ((!equal(x, y[i]) || !std::isfinite(x)) && ++errors <= 5)
                        std::printf("DIFF rate %.0f bytes %zu j %zu pass %zu at %zu x %.17g y %.17g\n",
                                    rate, sizeof(T), j, pass, i, double(x), double(y[i]));
                }
                if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW)) ++flags;
                count += n;
                if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++states;
                hash = (hash ^ std::bit_cast<Bits<T>>(a.getPhase())) * 1099511628211ull;
                hash = (hash ^ std::bit_cast<Bits<T>>(a.getFrequency())) * 1099511628211ull;
            }
        }
    }
    std::printf("REVISIT bytes %zu wide %d count %zu differences %zu states %zu flagged %zu hash %llu\n",
                sizeof(T), wide, count, errors, states, flags, static_cast<unsigned long long>(hash));
}

} // namespace edges

namespace sweep {
using namespace dspark;

bool check()
{
    using O = Oscillator<double>;
    std::printf("SIZE float %zu double %zu\n", sizeof(Oscillator<float>), sizeof(O));
    bool ok = true;
    // Gauss-Legendre on [-1, 1], eight nodes (the positive four).
    static constexpr double kNode[4] = { 0.18343464249564978, 0.525532409916329, 0.7966664774136267,
                                         0.9602898564975362 };
    static constexpr double kWeight[4] = { 0.36268378337836166, 0.3137066458778869, 0.22238103445337443,
                                           0.10122853629037706 };
    const auto weightOf = [](double inc, double fs) {
        // A harmonic at f times the rate folds back to 20 kHz or below from
        // f = low to 2 - low (the whole band under 40 kHz).
        const double low = std::max(0.5, 1.0 - 20000.0 / fs);
        if (!(inc > 0 && inc < 0.5)) return 0.0;
        // At one grid tick the first harmonic can be 52 bits wide.
        // Begin one odd term before the estimate, then use the product.
        const auto start = static_cast<std::int64_t>(low / inc) | 1;
        for (std::int64_t k = std::max<std::int64_t>(1, start - 2);
             static_cast<double>(k) * inc <= 2.0 - low; k += 2)
        {
            const double f = static_cast<double>(k) * inc;
            if (f < low) continue;
            const double x = 2.0 * pi<double> * f;
            const double par = 3.0 * (std::sin(x) - x * std::cos(x)) / (x * x * x);
            const double tri = std::sin(pi<double> * f) / (pi<double> * f);
            return (par < 0.0) ? par / (par - tri * tri) : 0.0;
        }
        return 0.0;
    };
    const auto curveAt = [](double ph, double inc) {
        const double decay = std::log1p(-inc) / inc;   // ln of the leak per unit of phase
        const double q = std::exp(0.5 * decay);
        const double peak = (1.0 - q) / (1.0 + q);
        ph -= std::floor(ph);
        const double v = (ph < 0.5) ? -peak - (1.0 + peak) * std::expm1(ph * decay)
                                    : peak + (1.0 + peak) * std::expm1((ph - 0.5) * decay);
        return v / peak;
    };
    // The integral over the kernel's two samples, cut at its centre and at
    // the curve's corners.
    const auto smoothedAt = [&](double ph, double inc, double b) {
        std::vector<double> cuts { -1.0, 0.0, 1.0 };
        for (double e = std::floor(2.0 * (ph - inc)) * 0.5; e <= ph + inc; e += 0.5)
        {
            const double t = (e - ph) / inc;
            if (t > -1.0 && t < 1.0) cuts.push_back(t);
        }
        std::sort(cuts.begin(), cuts.end());
        double sum = 0.0;
        constexpr std::array<double, 2> sides{-1.0, 1.0};
        for (size_t i = 0; i + 1 < cuts.size(); ++i)
        {
            const double mid = 0.5 * (cuts[i] + cuts[i + 1]), half = 0.5 * (cuts[i + 1] - cuts[i]);
            for (size_t j = 0; j < 4; ++j)
                for (const double side : sides)
                {
                    const double t = mid + side * half * kNode[j];
                    const double kernel = (1.0 - b) * 0.75 * (1.0 - t * t) + b * (1.0 - std::abs(t));
                    sum += half * kWeight[j] * kernel * curveAt(ph + t * inc, inc);
                }
        }
        return sum;
    };
    constexpr std::array<double, 6> sampleRates{32000.0, 44100.0, 48000.0, 65536.0, 96000.0, 192000.0};
    for (const double fs : sampleRates)
    {
        double worst = 0.0, power = 0.0, at = 0.0, tinyWorst = 0.0;
        int n = 0;
        O osc;
        osc.setAntiAliasing(O::AntiAliasing::PolyBLEP);
        osc.prepare(fs);
        osc.setWaveform(O::Waveform::Triangle);
        constexpr std::array<double, 6> boundaries{
            0.0, 0x1p-52, 0.5 - 0x1p-52, 0.5, 0.5 + 0x1p-52, 1.0 - 0x1p-52 };
        constexpr std::uint64_t halfTurn = std::uint64_t(1) << 51;
        std::uint64_t seed = 0x672ad5843bull;
        for (int pitch = 0; pitch < 4096; ++pitch)
        {
            const int k = pitch % 1024 + 1;
            const double gap = pitch < 1024 ? 0.0 : (pitch < 2048 ? 0x1p-12 : 0x1p-52);
            double step = static_cast<double>(k) * 0x1p-11 - gap;
            if (pitch >= 3072)
            {
                const int slot = pitch - 3072;
                std::uint64_t ticks = 1;
                if (slot < 192)
                    ticks = (static_cast<std::uint64_t>(slot / 3 + 1) << 45)
                            + static_cast<std::uint64_t>(slot % 3) - 1;
                else if (slot < 348)
                    ticks = (std::uint64_t(1) << ((slot - 192) / 3)) + static_cast<std::uint64_t>(slot % 3) - 1;
                else
                {
                    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                    ticks = seed >> 13;
                }
                step = static_cast<double>(std::clamp<std::uint64_t>(ticks, 1, halfTurn)) * 0x1p-52;
            }
            const double hz = fs * step;
            const double inc = std::floor(hz * (0x1p52 / fs) + 0.5) * 0x1p-52;
            const double blend = weightOf(inc, fs);
            osc.setFrequency(hz);
            osc.reset();
            // Keep the 65 running samples and add a full phase sweep.
            for (int j = 0; j < 65 + 257 + 6; ++j)
            {
                if (j >= 65 + 257) osc.setPhase(boundaries[static_cast<std::size_t>(j - 65 - 257)]);
                else if (j >= 65) osc.setPhase(static_cast<double>(j - 65) / 257.0);
                else if (j % 17 == 0) osc.setPhase(std::fmod(j * 0.145917 + k * 0.250373, 1.0));
                const double ref = smoothedAt(osc.getPhase(), inc, blend);
                const double err = std::abs(osc.getNextSample() - ref);
                if (!std::isfinite(err)) ok = false;
                if (err > worst) { at = hz; worst = err; }
                if (inc <= 0x1p-42) tinyWorst = std::max(tinyWorst, err);
                power += err * err;
                ++n;
            }
        }
        std::printf("TINY %.0f max %.12g\n", fs, tinyWorst);
        if (DSPARK_ARC_MODE != 0 && !(worst < 3e-8)) ok = false;
        std::printf("AUDIO %.0f samples %d max %.12g rms %.12g at %.8g\n", fs, n, worst, std::sqrt(power / n), at);

        // Independent, direct one-step recurrence with the integral of
        // the kernel driving each step. Include samples at a stop and
        // overlap of the two corners after a large change of pitch.
        const auto integral = [](const auto& value) {
            double total = 0.0;
            for (std::size_t j = 0; j < 4; ++j)
            {
                const double t = 0.5 + 0.5 * kNode[j];
                total += 0.5 * kWeight[j] * (value(t) + value(1.0 - t));
            }
            return total;
        };
        const auto fourth = [&](double x) {
            return integral([&](double t) {
                const double u = 1.0 - t;
                return u * u * u * std::exp(t * x) / 6.0;
            });
        };
        constexpr int count = 65536;
        constexpr int warm = 512;
        constexpr std::array<double, 9> specialSteps {
            0.0, 0x1p-52, 0x1p-51, 0x1p-30, 0.03125, 0.125, 0.25, 0.5 - 0x1p-52, 0.5 };
        double state = 0.0, in = 0.25, maximum = 0.0, energy = 0.0;
        int worstStep = -1;
        osc.setFrequency(fs * in);
        osc.reset();
        osc.setPhase(0.0625);
        for (int i = -warm; i < count; ++i)
        {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            double proposed = 0.25;
            if (i >= 0)
            {
                if (i < 32768)
                    proposed = static_cast<double>(i) * 0x1p-16;
                else if (i % 7 == 0)
                    proposed = specialSteps[static_cast<std::size_t>(seed % specialSteps.size())];
                else
                    proposed = static_cast<double>(seed >> 13) * 0x1p-52;
            }
            const double hz = proposed * fs;
            const double units = hz * (0x1p52 / fs);
            const double inc = std::floor(units + 0.5) * 0x1p-52;
            osc.setFrequency(hz);
            const double ph = osc.getPhase();
            const double level = ph < 0.5 ? 1.0 : -1.0;
            const double r = ph < 0.5 ? ph : ph - 0.5;
            double corner = 0.0, factor = 4.0;
            if (inc > 0.0)
            {
                const double w = weightOf(inc, fs);
                const double decay = -std::log1p(-inc);
                const double ell = decay / inc;
                factor = 1.0 / std::tanh(0.25 * ell);
                const double mass = integral([&](double t) {
                    const double kernel = (1.0 - t) * (w + 0.75 * (1.0 - w) * (1.0 + t));
                    const double u = std::sinh(0.5 * decay * t);
                    return 4.0 * kernel * u * u;
                });
                const double gain = (1.0 - inc) * mass / inc;
                const double head = (3.0 - w) * decay;
                const double tail = 3.0 * (1.0 - w) * decay;
                double drive = 1.0;
                if (r < in)
                {
                    const double q = 1.0 - r / in;
                    drive -= 2.0 * (gain + (gain + (1.0 - inc) / inc) * std::expm1(decay * q));
                    corner += q*q*q * (head / 6.0 + q * (head * decay - tail) * fourth(decay * q));
                }
                if (r > 0.5 - inc)
                {
                    const double d = (r - (0.5 - inc)) / inc;
                    corner -= d*d*d * (head / 6.0 - d * (head * decay + tail) * fourth(-decay * d));
                }
                state = (1.0 - inc) * state + inc * level * drive;
            }
            const double err = std::abs(osc.getNextSample() - (state + level * corner) * factor);
            in = inc;
            if (i < 0) continue;
            if (!std::isfinite(err)) ok = false;
            if (err > maximum) { maximum = err; worstStep = i; }
            energy += err * err;
        }
        std::printf("MOTION %.0f samples %d max %.12g rms %.12g at %d\n",
                    fs, count, maximum, std::sqrt(energy / count), worstStep);
        if (DSPARK_ARC_MODE != 0 && !(maximum < 3e-8)) ok = false;
    }
    return ok;
}
} // namespace sweep

#if DSPARK_ARC_MODE != 0 && !DSPARK_ANCHOR
namespace frequency_test {
using Curve = dspark::detail::TriangleCurve;
using U = std::uint64_t;
bool check() {
    U comparisons = 0, differences = 0, samples = 0, shared = 0, same = 0;
    for (U j = 0; j < 65536; ++j) {
        const double rate = j < 4 ? (j == 0 ? 40000.0 : j == 1 ? 44100.0 : j == 2 ? 48000.0 : 96000.0)
                                  : 32000.0 + static_cast<double>(j) * 13.193417;
        const double inverse = 1.0 / rate;
        const auto band = Curve::bandFor(1.0 / inverse);
        for (const int k : {3, 5, 7, 9, 11}) {
            const U center = std::bit_cast<U>(band.low / k);
            for (U bits = center - 3; bits <= center + 3; ++bits) {
                const double d = std::bit_cast<double>(bits);
                const auto harmonic = static_cast<std::int64_t>(std::ceil(band.low / d)) | 1;
                const double target = static_cast<double>(harmonic) * d;
                differences += target != Curve::folded(d, band);
                ++comparisons;
            }
        }
        const U random = (j * 0x7f4a7c159e3779b9ULL) & ((U(1) << 51) - 1);
        for (const U step : {random, U(1) << 51, U(1), U(j % 256) << 43}) {
            const double d = static_cast<double>(step) * 0x1p-52;
            differences += Curve::triangleCurveAt<false>(d) != Curve::gridAt<false>(step, d);
            differences += Curve::triangleCurveAt<true>(d) != Curve::gridAt<true>(step, d);
            comparisons += 2;
        }
        // Sample both sides of a candidate interval and its interior.
        // Include the odd-harmonic thresholds and the weight table ends.
        const U top = U(1) << 51;
        const auto onGrid = [](double d) noexcept {
            return static_cast<U>(d * 0x1p52);
        };
        for (const U center : { random, top, U(1), U(j % 256) << 43,
                                onGrid(band.low / 3.0), onGrid(band.low / 5.0), onGrid(band.low / 11.0),
                                onGrid(0.7 / 3.0), onGrid(1.25 / 3.0), onGrid((2.0 - band.low) / 3.0) })
        {
            for (const U delta : { U(0), U(1), U(9), random >> 9 })
            {
                const U start = center > delta ? center - delta : U(0);
                const U stop = std::min(top, center + delta);
                const auto phase = [](U v) noexcept { return static_cast<double>(v) * 0x1p-52; };
                Curve::Interval span;
                const bool valid = Curve::share(span, phase(start), phase(stop), band);
                const bool pitch = Curve::rowFor(start) == Curve::rowFor(stop);
                for (const U position : {start, start + (stop-start)/4, (stop+start)/2,
                                         stop - (stop-start)/4, stop})
                {
                    const double value = phase(position);
                    if (valid)
                        differences += Curve::weightIn(value, span) != Curve::triangleBlendAt(value, band);
                    if (pitch)
                    {
                        differences += Curve::inRow<false>(Curve::rowFor(start), value) != Curve::triangleCurveAt<false>(value);
                        differences += Curve::inRow<true>(Curve::rowFor(start), value) != Curve::triangleCurveAt<true>(value);
                    }
                    samples += 1;
                    shared += valid;
                    same += pitch;
                }
            }
        }
    }
    std::printf("SHARED samples %llu blend %llu pitch %llu\n", static_cast<unsigned long long>(samples),
                static_cast<unsigned long long>(shared), static_cast<unsigned long long>(same));
    if (shared == 0 || same == 0 || samples != 13107200) return false;
    std::printf("BOUNDARY %llu differences %llu\n", static_cast<unsigned long long>(comparisons),
                static_cast<unsigned long long>(differences));
    return differences == 0;
}
} // namespace frequency_test
#endif

int main()
{
#if DSPARK_ARC_MODE != 0 && !DSPARK_ANCHOR
    if (!frequency_test::check()) return 2;
#endif
    const bool wide = dspark::simd::isRuntimeDispatchActive();
    for (int set = 0; set <= int(wide); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        for (int line = 0; line < 2; ++line)
        {
            edges::interchange<float>(line != 0, set != 0);
            edges::interchange<double>(line != 0, set != 0);
        }
#if DSPARK_ARC_MODE != 0
        edges::revisit<float>(set != 0);
        edges::revisit<double>(set != 0);
#endif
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
    return sweep::check() ? 0 : 1;
}
