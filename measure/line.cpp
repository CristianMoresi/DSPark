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

namespace edges {
template<class T>
using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template<class T>
bool equal(T a, T b)
{
    return std::bit_cast<Bits<T>>(a) == std::bit_cast<Bits<T>>(b);
}

constexpr double unit = 0x1p-52;
constexpr std::array<double, 8> starts{0.0, unit, 0.1, 0.5 - unit, 0.5, 0.75, 0.99, 1.0 - unit};
constexpr std::array<double, 4> rates{44100.0, 48000.0, 65536.0, 96000.0};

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
            const auto caseIndex = (j / 8) % 16;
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
                        p->setWaveform(forms[caseIndex % 4]);
                        p->setTriangleShape((caseIndex & 4) ? S::Linear : S::Analog);
                        p->setPulseWidth(T(0.25));
                        p->setAntiAliasing((caseIndex & 8) ? A::MinBLEP : A::PolyBLEP);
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

template<class T>
void line(bool wide)
{
    using O = dspark::Oscillator<T>;
    O a, b;
    O* const pair[] = {&a, &b};
    std::array<T, 512> y{};
    std::size_t count = 0, states = 0, bad = 0, flags = 0;
    std::uint64_t hash = 1469598103934665603ull;
    std::uint64_t state = 0x9e3779b97f4a7c15ull;
    const auto draw = [&]() {
        state = state * 6364136223846793005ull + 1;
        return static_cast<double>(state >> 12) * unit;
    };
    constexpr std::array<double, 10> exact{0.0, unit, 2 * unit, 450359 * unit, 450360 * unit,
        0.0625 - unit, 0.0625, 0.0625 + unit, 0.125, 0.5};
    constexpr std::array<int, 9> blocks{0, 1, 2, 4, 8, 16, 33, 64, 512};
    for (double rate : rates)
    {
        for (auto* p : pair)
        {
            p->prepare(rate);
            p->setWaveform(O::Waveform::Triangle);
            p->setTriangleShape(O::TriangleShape::Linear);
            p->setAntiAliasing(O::AntiAliasing::PolyBLEP);
            p->reset();
        }
        for (size_t j = 0; j < 65536; ++j)
        {
            const size_t n = static_cast<size_t>(blocks[j % blocks.size()]);
            const T start = T((j & 16) ? starts[(j / 16) % starts.size()] : draw());
            const double step = j % 3 == 0 ? exact[(j / 3) % exact.size()] : draw() * 0.0625;
            const T hz = T(step * rate);
            for (auto* p : pair)
            {
                if (j % 7 == 0) p->setPhase(start);
                p->setFrequency(hz);
            }
            std::feclearexcept(FE_ALL_EXCEPT);
            b.processBlock(y.data(), n);
            for (size_t i = 0; i < n; ++i)
            {
                const T x = a.getNextSample();
                hash = (hash ^ std::bit_cast<Bits<T>>(x)) * 1099511628211ull;
                if (!equal(x, y[i]) || !std::isfinite(x)) ++bad;
            }
            if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW)) ++flags;
            count += n;
            if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++states;
        }
    }
    std::printf("LINE bytes %zu wide %d count %zu differences %zu states %zu flagged %zu hash %llu\n",
                sizeof(T), wide, count, bad, states, flags, static_cast<unsigned long long>(hash));
}
// Compare the line with itself in both interfaces, then repeat the
// comparison immediately after the analog shape has taken over. Record
// each path separately to detect a change even if both paths agree.
template<class T>
void returnToCurve(bool wide)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    using S = typename O::TriangleShape;
    constexpr double pitches[] = {55.0, 220.0, 938.0, 3000.0, 9000.0, 15000.0};
    constexpr std::size_t lengths[] = {2, 3, 16, 33, 64, 128, 257, 512};
    for (int kind = 0; kind < 4; ++kind)
    {
        std::array<T, 512> y{}, hz{};
        O a, b;
        O* const all[] = {&a, &b};
        std::uint64_t left = 1469598103934665603ull, right = left;
        std::size_t count = 0, onLine = 0, after = 0, states = 0, cases = 0;
        double worst = 0.0;
        for (const double rate : rates)
        {
            for (auto* p : all) p->prepare(rate);
            for (const double pitch : pitches)
                for (const auto n : lengths)
                    for (int path = 0; path < 20; ++path)
                    {
                        const T ratio = (kind >= 2) ? T(1.75) : T(0);
                        for (auto* p : all)
                        {
                            p->setSyncRatio(T(0));
                            p->setWaveform(W::Triangle);
                            p->setTriangleShape(S::Analog);
                            p->setAntiAliasing((kind & 1) ? A::MinBLEP : A::PolyBLEP);
                            p->setFrequency(T(pitch));
                            p->setPhase(T(0.0625));
                            p->setTriangleShape(S::Linear);
                            p->setSyncAntiAliasing(path & 1 ? A::MinBLEP : A::PolyBLEP);
                            p->setSyncRatio(ratio);
                        }
                        for (std::size_t k = 0; k < n; ++k)
                        {
                            const double z = double(k) / double(n - 1);
                            hz[k] = T(pitch * (1.01 + 0.0004 * z));
                            if (path == 1 || path == 7) hz[k] = T(pitch * (0.735 + 0.228 * z));
                            if (path == 2 && k == n / 2) hz[k] = T(0);
                            if (path == 3 && k == n / 2) hz[k] = T(0.5 * rate);
                            if (path == 4 && k == n / 2) hz[k] = std::numeric_limits<T>::quiet_NaN();
                            if (path >= 12)
                            {
                                // Test either side of the window, at and beside
                                // integer multiples of one thousand grid units.
                                using I = std::int64_t;
                                const I base = static_cast<I>(pitch * 1.01 * 0x1p52 / rate / 1000.0) * 1000;
                                const I sign = path & 1 ? -1 : 1;
                                const I offset = static_cast<I>((path - 12) / 2) - 1;
                                const I first = base + offset;
                                const I jump = path >= 18 ? first / 1024 : first / 1000;
                                I dest = first;
                                if (k % 64 != 0)
                                    dest = first + sign * (jump + offset + static_cast<I>(k % 3) - 1);
                                if (path < 18 && k > n / 2 && k % 7 == 0) dest += sign * (first / 500);
                                hz[k] = T(static_cast<double>(dest) * 0x1p-52 * rate);
                            }
                        }
                        if (path == 5)
                        {
                            a.setFrequency(hz[0]);
                            b.setFrequency(hz[0]);
                        }
                        b.processBlock(y.data(), n, hz.data());
                        for (std::size_t k = 0; k < n; ++k)
                        {
                            a.setFrequency(hz[k]);
                            const T x = a.getNextSample();
                            onLine += !equal(x, y[k]);
                            left = (left ^ std::bit_cast<Bits<T>>(x)) * 1099511628211ull;
                            right = (right ^ std::bit_cast<Bits<T>>(y[k])) * 1099511628211ull;
                        }
                        for (auto* p : all)
                        {
                            if (path == 6) p->setPhase(T(0.75));
                            if (path == 7) p->reset();
                            if (path == 8) p->setWaveform(W::Saw);
                            if (path == 9) p->setAntiAliasing(A::PolyBLEP);
                            if (path == 10) p->setFrequency(T(0));
                            if (path == 11) p->setSyncRatio(T(2.375));
                            p->setTriangleShape(S::Analog);
                            p->setWaveform(W::Triangle);
                            if (path == 10) p->setFrequency(hz[n - 1]);
                            if (path == 11) p->setSyncRatio(T(0));
                        }
                        std::size_t bad = 0;
                        for (int i = 0; i < 128; ++i)
                        {
                            const T x = a.getNextSample(), z = b.getNextSample();
                            if (!equal(x, z)) ++bad;
                            if (!std::isfinite(x) || !std::isfinite(z)) ++states;
                            left = (left ^ std::bit_cast<Bits<T>>(x)) * 1099511628211ull;
                            right = (right ^ std::bit_cast<Bits<T>>(z)) * 1099511628211ull;
                            worst = std::max(worst, std::abs(double(x) - double(z)));
                            ++count;
                        }
                        cases += bad != 0;
                        after += bad;
                        if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++states;
                    }
        }
        std::printf("CURVE %zu %d %d count %zu before %zu after %zu cases %zu states %zu max %.12g %016llx %016llx\n",
                    sizeof(T), int(wide), kind, count, onLine, after, cases, states, worst,
                    static_cast<unsigned long long>(left), static_cast<unsigned long long>(right));
    }
}
template<class T>
void movingLine(bool wide)
{
    using O = dspark::Oscillator<T>;
    using A = typename O::AntiAliasing;
    O a, b;
    O* const pair[] = {&a, &b};
    std::array<T, 512> y{}, hz{};
    std::uint64_t state = 0x2cab719f15238bd1ull;
    const auto draw = [&]() {
        state = state * 6364136223846793005ull + 1;
        return static_cast<double>(state >> 12) * unit;
    };
    constexpr std::array<double, 16> exact{0.0, unit, 450359 * unit, 450360 * unit,
        0.0625 - unit, 0.0625, 0.0625 + unit, 0.125, 0.25 - unit, 0.25,
        0.25 + unit, 0.375, 0.5 - 2 * unit, 0.5 - unit, 0.5, 0.5};
    constexpr std::array<std::size_t, 16> sizes{1, 2, 3, 5, 7, 8, 15, 16, 17, 33, 63, 64, 65, 127, 128, 512};
    for (auto aa : {A::PolyBLEP, A::MinBLEP})
    {
        std::size_t count = 0, states = 0, bad = 0, flags = 0;
        std::uint64_t hash = 1469598103934665603ull;
        for (double rate : rates)
        {
            for (auto* p : pair)
            {
                p->prepare(rate);
                p->setWaveform(O::Waveform::Triangle);
                p->setTriangleShape(O::TriangleShape::Linear);
                p->setAntiAliasing(aa);
                p->setFrequency(T(rate * 0.125));
                p->reset();
            }
            for (std::size_t j = 0; j < 8192; ++j)
            {
                const std::size_t n = sizes[j % sizes.size()];
                const std::size_t pos = j / sizes.size();
                const T start = T((j & 1) ? starts[(pos / 8) % starts.size()] : draw());
                if (pos % 5 == 0) for (auto* p : pair) p->setPhase(start);
                for (std::size_t i = 0; i < n; ++i)
                {
                    double step = 0.0;
                    switch (pos & 7)
                    {
                        case 0: step = exact[(pos / 8 + i) % exact.size()]; break;
                        case 1: step = exact[8 + ((pos / 8 + i) & 7)]; break;
                        case 2: step = 0.5 * draw(); break;
                        case 3: step = 0.125 + (draw() - 0.5) * 0.00025; break;
                        case 4: step = (i & 1) ? 0.5 : 0.25 + unit; break;
                        case 5: step = (i & 1) ? 0.5 - unit : 450360 * unit; break;
                        case 6: step = i < 128 ? 0.25 : 0.0625; break;
                        default: step = exact[(pos / 8) % exact.size()]; break;
                    }
                    hz[i] = T(rate * step);
                }
                std::feclearexcept(FE_ALL_EXCEPT);
                b.processBlock(y.data(), n, hz.data());
                for (std::size_t i = 0; i < n; ++i)
                {
                    a.setFrequency(hz[i]);
                    const T x = a.getNextSample();
                    hash = (hash ^ std::bit_cast<Bits<T>>(x)) * 1099511628211ull;
                    if (!equal(x, y[i]) || !std::isfinite(x)) ++bad;
                }
                if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW)) ++flags;
                count += n;
                if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++states;
            }
        }
        std::printf("SPANS %zu %d %d count %zu differences %zu states %zu flagged %zu hash %llu\n",
                    sizeof(T), int(wide), int(aa == A::MinBLEP), count, bad, states, flags,
                    static_cast<unsigned long long>(hash));
    }
}

// Read the first four delayed points at every position of the sync
// history, after a stop, at a reset and on leaving a harmonic run.
template<class T>
void lineHistory(bool wide)
{
    using O = dspark::Oscillator<T>;
    using A = typename O::AntiAliasing;
    using W = typename O::Waveform;
    const A choices[] = { A::MinBLEP, A::PolyBLEP };
    std::array<T, 128> y{};
    std::size_t count = 0, states = 0, flags = 0, bad = 0;
    std::uint64_t hash = 1469598103934665603ull;
    const auto mix = [&](T x) {
        hash = (hash ^ std::bit_cast<Bits<T>>(x)) * 1099511628211ull;
    };
    O a, b;
    O* const pair[] = {&a, &b};
    const auto read = [&](std::size_t n) {
        std::feclearexcept(FE_ALL_EXCEPT);
        b.processBlock(y.data(), n);
        for (std::size_t k = 0; k < n; ++k)
        {
            const T x = a.getNextSample();
            mix(x);
            mix(y[k]);
            if (!equal(x, y[k]) || !std::isfinite(x)) ++bad;
        }
        count += n;
        if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW)) ++flags;
        if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++states;
    };
    for (double rate : rates)
    {
        for (auto* p : pair)
        {
            p->prepare(rate);
            p->setWaveform(W::Triangle);
            p->setTriangleShape(O::TriangleShape::Linear);
            p->setAntiAliasing(A::MinBLEP);
        }
        for (A sync : choices)
        for (double pos : starts)
        for (std::size_t j = 0; j < 256; ++j)
        {
            for (auto* p : pair)
            {
                p->setSyncRatio(T(0));
                p->setFrequency(T(rate * ((j & 1) ? 0.125 : (j & 2) ? unit : 0.113)));
                p->setPhase(T(pos));
                p->setSyncAntiAliasing(sync);
                p->setSyncRatio(T((j & 4) ? 2.375 : 1.113));
            }
            read(j & 7);
            for (auto* p : pair)
            {
                if (j & 8) p->setFrequency(T(0));
                else p->setSyncRatio(T(0));
            }
            read((j >> 4) & 7);
            for (auto* p : pair)
            {
                p->setSyncRatio(T(0));
                p->setFrequency(T(rate * ((j & 128) ? 0.5 : 0.125)));
            }
            read(128);
            for (auto* p : pair)
            {
                p->setFrequency(T(rate * (0.25 + unit)));
                if (j & 32) p->reset();
                if (j & 64) p->setPhase(T(pos));
            }
            read(17);
        }
    }
    std::printf("HISTORY %zu %d count %zu differences %zu states %zu flagged %zu hash %llu\n",
                sizeof(T), int(wide), count, bad, states, flags,
                static_cast<unsigned long long>(hash));
}
// Every phase and every positive incoming step of the 8-bit grid,
// then two consecutive corners, an exact zero, and near ties on the
// oscillator's own grid. The last sample starts a second piece.
template<class T>
void linePairs(bool wide)
{
    using O = dspark::Oscillator<T>;
    O a, b;
    O* const pair[] = {&a, &b};
    std::array<T, 65> y{}, hz{};
    std::size_t count = 0, states = 0, bad = 0, flags = 0;
    std::uint64_t hash = 1469598103934665603ull;
    for (auto* p : pair)
    {
        p->prepare(65536.0);
        p->setWaveform(O::Waveform::Triangle);
        p->setTriangleShape(O::TriangleShape::Linear);
        p->setAntiAliasing(O::AntiAliasing::PolyBLEP);
    }
    for (int position = 0; position < 256; ++position)
    for (int d = 1; d <= 128; ++d)
    {
        std::feclearexcept(FE_ALL_EXCEPT);
        for (auto* p : pair)
        {
            p->setFrequency(T(d * 256));
            p->setPhase(T(position * 0x1p-8));
        }
        for (std::size_t k = 0; k < hz.size(); ++k)
        {
            const int index = static_cast<int>(k);
            const int next = 1 + ((111 * index + 29 * d + position) & 127);
            const double nudge = (index % 3 - 1) * (65536.0 * unit);
            hz[k] = (k < 2) ? T(32768) : (k == 2 ? T(16384) :
                T(std::min(32768.0, next * 256.0 + nudge)));
        }
        b.processBlock(y.data(), y.size(), hz.data());
        for (std::size_t k = 0; k < y.size(); ++k)
        {
            a.setFrequency(hz[k]);
            const T value = a.getNextSample();
            if (!equal(value, y[k]) || !std::isfinite(value)) ++bad;
            hash = (hash ^ std::bit_cast<Bits<T>>(y[k])) * 1099511628211ull;
            ++count;
        }
        if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++states;
        if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW)) ++flags;
    }
    std::printf("PAIRS %zu %d count %zu differences %zu states %zu flagged %zu hash %llu\n",
                sizeof(T), int(wide), count, bad, states, flags,
                static_cast<unsigned long long>(hash));
}
} // namespace edges

int main()
{
    const bool wide = dspark::simd::isRuntimeDispatchActive();
    for (int set = 0; set <= int(wide); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        edges::revisit<float>(set != 0);
        edges::revisit<double>(set != 0);
        edges::line<float>(set != 0);
        edges::line<double>(set != 0);
        edges::movingLine<float>(set != 0);
        edges::movingLine<double>(set != 0);
        edges::lineHistory<float>(set != 0);
        edges::lineHistory<double>(set != 0);
        edges::linePairs<float>(set != 0);
        edges::linePairs<double>(set != 0);
        edges::returnToCurve<float>(set != 0);
        edges::returnToCurve<double>(set != 0);
    }
}
