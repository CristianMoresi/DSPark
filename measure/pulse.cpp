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
// A pitch without a sample is not an incoming step. Include empty
// callbacks, a first non-number, release of the slave and a stop.
template<class T>
void resume(bool wide)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    constexpr int lengths[] = {1, 2, 3, 8, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 257, 512};
    constexpr int steps[] = {1, 63, 256, 511, 1024, 2047, 2048, 3, 0, 115, 377, 1023, 2, 2046, 199, 512};
    const T missing = std::numeric_limits<T>::quiet_NaN();
    std::array<T, 512> y{}, hz{};
    std::size_t count = 0, states = 0, errors = 0, flags = 0, disagreements = 0, invalid = 0;
    std::uint64_t hash = 1469598103934665603ull;
    double worst = 0.0;
    O a, block;
    O* const all[] = {&a, &block};
    for (auto* p : all)
    {
        p->prepare(65536.0);
        p->setWaveform(W::Square);
        p->setAntiAliasing(A::PolyBLEP);
    }
    for (int j = 0; j < 8192; ++j)
    {
        const int n = lengths[(j ^ (j >> 8)) & 15];
        const int mode = (j >> 4) & 7;
        int last = steps[(j >> 7) & 15];
        if (mode >= 4 && !last) last = 2048;
        int ph = (j * 631 + 71) & 4095;
        int step = steps[(j * 3 + (j >> 4) * 5 + 2) & 15];
        std::feclearexcept(FE_ALL_EXCEPT);
        for (auto* p : all)
        {
            p->setSyncAntiAliasing((j & 1) ? A::PolyBLEP : A::MinBLEP);
            p->setPulseWidth(T(0.5));
            p->setFrequency(T(last * 16));
            p->setPhase(T(ph * 0x1p-12));
            if (mode >= 4) p->setSyncRatio(T(2.375));
            for (int i = 0; i <= (j & 3); ++i)
                if (!std::isfinite(p->getNextSample())) ++errors;
            if (mode >= 6) p->setFrequency(T(0));
            if (mode >= 4) p->setSyncRatio(T(0));
        }
        ph = (ph + (1 + (j & 3)) * last) & 4095;
        const int w = std::clamp(ph - last / 2, 42, 4054);
        for (auto* p : all)
        {
            p->setFrequency(T(1234 * 16));
            p->setPulseWidth(T(0.375));
            p->setFrequency(T(0));
            T dummy = T(7);
            p->processBlock(&dummy, 0);
            p->processBlock(&dummy, 0, hz.data());
            if (dummy != T(7)) ++states;
            if (j & 1) p->setFrequency(T(step * 16));
            p->setPulseWidth(T(w * 0x1p-12));
            if (!(j & 1)) p->setFrequency(T(step * 16));
        }
        const bool fixed = (mode & 3) == 1;
        for (int k = 0; k < n; ++k)
        {
            const bool skip = (k % 17 < 3) && ((mode & 3) != 0);
            hz[k] = skip ? missing : T(steps[(j * 3 + k * 5 + 7) & 15] * 16);
        }
        if (fixed) block.processBlock(y.data(), static_cast<std::size_t>(n));
        else block.processBlock(y.data(), static_cast<std::size_t>(n), hz.data());
        for (int k = 0; k < n; ++k)
        {
            if (!fixed)
            {
                a.setFrequency(hz[k]);
                if (hz[k] == hz[k]) step = int(hz[k]) / 16;
            }
            const T x = a.getNextSample();
            const int fall = (ph + 4096 - w) & 4095;
            const double exact = (ph < w ? 1.0 : -1.0) + residual(ph, last, step) -
                                 residual(fall, last, step) - (w * 0x1p-11 - 1.0);
            const double err = std::max(std::abs(x - exact), std::abs(y[k] - exact));
            const bool bad = !(err < (sizeof(T) == 4 ? 1.2e-7 : 1.e-12)) ||
                             !std::isfinite(x) || !std::isfinite(y[k]);
            const bool diff = !equal(x, y[k]);
            if ((bad || diff) && errors + disagreements < 4)
                std::printf("DIFF resume %d %d %d %d %d %d %d %d %.17g %.17g %.17g\n",
                            j, k, n, mode, ph, w, last, step, exact, double(x), double(y[k]));
            errors += bad;
            disagreements += diff;
            worst = std::max(worst, err);
            hash = (hash ^ std::bit_cast<Bits<T>>(y[k])) * 1099511628211ull;
            ph = (ph + step) & 4095;
            last = step;
            ++count;
        }
        for (const auto* p : all)
            if (p->getPhase() != T(ph * 0x1p-12) || p->getFrequency() != T(last * 16) ||
                p->getPulseWidth() != T(w * 0x1p-12)) ++states;
        flags += std::fetestexcept(FE_DIVBYZERO | FE_OVERFLOW) != 0;
        invalid += std::fetestexcept(FE_INVALID) != 0;
    }
    std::printf("RESUME %zu %d count %zu differences %zu states %zu order %zu flagged %zu max %.12g %016llx invalid %zu\n",
                sizeof(T), int(wide), count, errors, states, disagreements, flags, worst,
                static_cast<unsigned long long>(hash), invalid);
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
        edges::resume<float>(i != 0);
        edges::resume<double>(i != 0);
    }
    dspark::simd::setRuntimeDispatch(wide);
}
