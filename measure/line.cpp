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
    }
}
