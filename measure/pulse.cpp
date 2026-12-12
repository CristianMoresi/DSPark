// Check the pulse against both sides of each discontinuity, with the
// preceding step taken from a separate integer walk. No timing here.
#include "Core/Oscillator.h"
#include "Core/SimdOps.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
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

double residual(int position, int incoming, int outgoing)
{
    if (position < incoming)
    {
        const double r = double(incoming - position) / incoming;
        return -r * r;
    }
    const int ahead = 4096 - position;
    if (ahead < outgoing)
    {
        const double r = double(outgoing - ahead) / outgoing;
        return r * r;
    }
    return 0.0;
}

template<class T>
void check(bool wide)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    constexpr int lengths[] = {1, 2, 1, 15, 16, 17, 1, 32, 63, 64, 1, 65, 127, 128, 257, 512};
    constexpr int seeds[] = {0, 1, 64, 511, 1024, 2047, 2048, 320, 420, 777, 1832, 16, 2, 1216, 2046, 7};
    constexpr int widths[] = {64, 1024, 2048, 2560, 4032, 42, 4054, 103};
    constexpr double rates[] = {44100, 48000, 65536, 96000, 192000};
    std::array<T, 512> y{}, hz{};
    std::array<int, 512> steps{};
    std::size_t count = 0, states = 0, errors = 0, flags = 0, disagreements = 0;
    std::uint64_t hash = 1469598103934665603ull;
    double worst = 0.0;
    for (double rate : rates)
    {
        O a, b, block;
        O* const all[] = {&a, &b, &block};
        const auto freq = [rate](int u) { return static_cast<T>(rate * (u * 0x1p-12)); };
        for (auto* p : all)
        {
            p->prepare(rate);
            p->setWaveform(W::Square);
            p->setAntiAliasing(A::PolyBLEP);
            p->setFrequency(freq(256));
            p->setPhase(T(0.1875));
        }
        int ph = 768, last = 256;
        std::uint64_t draw = 0x531cd79a1fdb1b4eull;
        const auto next = [&draw]() {
            draw = draw * 6364136223846793005ull + 1442695040888963407ull;
            return int(draw >> 32 & 0x7fffffffu);
        };
        std::feclearexcept(FE_ALL_EXCEPT);
        for (int j = 0; j < 8192; ++j)
        {
            const int n = lengths[next() % 16];
            const bool moving = (next() & 1) != 0;
            const int w = (j & 1) ? widths[next() % 8] : std::clamp(ph - last / 2, 42, 4054);
            const T width = T(w * 0x1p-12);
            const int start = seeds[next() % 16];
            for (int k = 0; k < n; ++k)
            {
                const int step = moving && k ? seeds[next() % 16] : start;
                // The exact pitch and the reciprocal multiplication must
                // round to the same grid step. Keep float pitches exact
                // at the rates which are not powers of two.
                steps[k] = (sizeof(T) == 4 && rate != 65536.0) ? (step & ~31) : step;
                hz[k] = freq(steps[k]);
            }
            a.setFrequency(hz[0]);
            a.setPulseWidth(width);
            b.setPulseWidth(width);
            b.setFrequency(hz[0]);
            if (j % 4 == 0) block.setFrequency(freq(1024));
            if (j % 3 != 0) block.setFrequency(hz[0]);
            T dummy = T(7);
            block.processBlock(&dummy, 0);
            block.processBlock(&dummy, 0, hz.data());
            if (dummy != T(7)) ++states;
            block.setPulseWidth(width);
            if (moving) block.processBlock(y.data(), static_cast<std::size_t>(n), hz.data());
            else
            {
                block.setFrequency(hz[0]);
                block.processBlock(y.data(), static_cast<std::size_t>(n));
            }
            for (int k = 0; k < n; ++k)
            {
                if (k)
                {
                    a.setFrequency(hz[k]);
                    b.setFrequency(hz[k]);
                }
                const T x = a.getNextSample(), z = b.getNextSample();
                const int step = steps[k];
                const int fall = (ph + 4096 - w) & 4095;
                const double exact = (ph < w ? 1.0 : -1.0) + residual(ph, last, step) -
                                     residual(fall, last, step) - (w * 0x1p-11 - 1.0);
                const double err = std::max({std::abs(x - exact), std::abs(y[k] - exact), std::abs(z - exact)});
                worst = std::max(worst, err);
                const bool bad = !(err < (sizeof(T) == 4 ? 1.2e-7 : 1.e-12)) ||
                                 !std::isfinite(x) || !std::isfinite(z) || !std::isfinite(y[k]);
                const bool differs = !(equal(x, z) && equal(x, y[k]));
                if ((bad || differs) && errors + disagreements < 3)
                    std::printf("DIFF %.0f %d %d %d %d %d %d %d %.17g %.17g %.17g %.17g\n",
                                rate, j, k, n, ph, w, last, step, exact, double(x), double(z), double(y[k]));
                errors += bad;
                disagreements += differs;
                hash = (hash ^ std::bit_cast<Bits<T>>(y[k])) * 1099511628211ull;
                ph = (ph + step) & 4095;
                last = step;
                ++count;
            }
            for (const auto* p : all)
                if (p->getPhase() != T(ph * 0x1p-12) || p->getFrequency() != hz[n-1] ||
                    p->getPulseWidth() != width) ++states;
        }
        flags += std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW) != 0;
    }
    std::printf("PULSE %zu %d count %zu differences %zu states %zu order %zu flagged %zu max %.12g %016llx\n",
                sizeof(T), int(wide), count, errors, states, disagreements, flags, worst,
                static_cast<unsigned long long>(hash));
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
        edges::check<float>(i != 0);
        edges::check<double>(i != 0);
        edges::falling(i != 0);
    }
    dspark::simd::setRuntimeDispatch(wide);
}
