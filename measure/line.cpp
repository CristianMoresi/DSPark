// Check the pulse against both sides of each discontinuity, with the
// preceding step taken from a separate integer walk. No timing here.
#include "Core/Oscillator.h"
#include "Core/SimdOps.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdint>
#include <type_traits>

namespace edges {
template<class T>
using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template<class T>
bool equal(T a, T b)
{
    return std::bit_cast<Bits<T>>(a) == std::bit_cast<Bits<T>>(b);
}

// The pulse does not move. Only the frequency changes. The incoming
// step remains in reach even when the new step needs no correction.
void falling(bool wide)
{
    using O = dspark::Oscillator<double>;
    constexpr double unit = 0x1p-52;
    constexpr double rate = 65536;
    constexpr double widths[] = {0.01, 0.1, 0.125, 0.5, 0.9, 0.99};
    constexpr unsigned before[] = {450360, 450361, 450400, 900720};
    constexpr unsigned after[] = {0, 1, 2, 450358, 450359, 450360, 450361};
    constexpr unsigned offsets[] = {0, 1, 2, 8, 1024, 112590, 225180, 337770, 450359, 450360};
    constexpr std::size_t lengths[] = {1, 2, 16, 63, 64, 65};
    O a, b;
    O* const all[] = {&a, &b};
    std::array<double, 65> hz{}, y{};
    for (auto* p : all)
    {
        p->prepare(rate);
        p->setWaveform(O::Waveform::Square);
        p->setAntiAliasing(O::AntiAliasing::PolyBLEP);
    }
    std::size_t count = 0, states = 0, bad = 0, flags = 0;
    double worst = 0.0;
    for (double width : widths)
    for (unsigned prev : before)
    for (unsigned step : after)
    for (unsigned offset : offsets)
    for (std::size_t n : lengths)
    {
        for (auto* p : all)
        {
            p->setPulseWidth(width);
            p->setFrequency(rate * (prev * unit));
            p->setPhase(width + offset * unit);
        }
        std::feclearexcept(FE_ALL_EXCEPT);
        hz.fill(rate * (step * unit));
        b.processBlock(y.data(), n, hz.data());
        for (std::size_t j = 0; j < n; ++j)
        {
            a.setFrequency(hz[j]);
            const double v = a.getNextSample();
            if (!equal(v, y[j]) || !std::isfinite(v))
            {
                if (bad < 3)
                    std::printf("DIFF falling %.17g %u %u %u %zu %zu %.17g %.17g\n",
                                width, prev, step, offset, n, j, v, y[j]);
                worst = std::max(worst, std::abs(v - y[j]));
                ++bad;
            }
            ++count;
        }
        if (!equal(a.getPhase(), b.getPhase()) || !equal(a.getFrequency(), b.getFrequency())) ++states;
        if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW)) ++flags;
    }
    std::printf("FALLING %d count %zu differences %zu states %zu flagged %zu worst %.16g\n",
                int(wide), count, bad, states, flags, worst);
}
}

int main()
{
    const bool wide = dspark::simd::isRuntimeDispatchActive();
    for (int i = 0; i <= int(wide); ++i)
    {
        dspark::simd::setRuntimeDispatch(i != 0);
        edges::falling(i != 0);
    }
    dspark::simd::setRuntimeDispatch(wide);
}
