// A double width down to 0.01 fits in 59 fractional bits. Resolve both
// sides of a discontinuity in integers, before taking the quotient.
#include "Core/Oscillator.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdint>

namespace pulse_test {
using I = std::int64_t;
using O = dspark::Oscillator<double>;
constexpr I scale = I(1) << 59;
constexpr I period = I(1) << 52;
constexpr double unit = 0x1p-52;

double residual(I ph, I edge, I lead, I lag)
{
    const I past = (ph * 128 + scale - edge) & (scale - 1);
    const I future = scale - past;
    const bool after = past < future;
    const I span = after ? lag : lead;
    const I left = span * 128 - (after ? past : future);
    if (span < 450360 || left <= 0) return 0.0;
    volatile I denom = std::max<I>(span, 1) * 128;
    const double r = double(left) / double(denom);
    return after ? -r * r : r * r;
}

double ideal(I ph, double width, I lead, I lag)
{
    const I edge = I(width * double(scale));
    const double level = 2.0 * ((128 * ph < edge ? 1.0 : 0.0) - width);
    return level + residual(ph, 0, lead, lag) - residual(ph, edge, lead, lag);
}

// The pulse at the edge of the range handled by the pitch kernels.
// Include the history after each request and both directions across a stop.
void stepHistory(int set, bool absent)
{
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    constexpr double rates[] = {44100., 48000., 65536., 192000.};
    constexpr double widths[] = {0.01, 0.1, 0.2, 0.25, 0.3, 0.5, 0.97, 0.99};
    constexpr size_t lengths[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 65, 255, 256, 257, 511, 512, 513};
    constexpr I ticks[] = {450358, 450361, 450359, 450360, 0, 1};
    const double missing = std::numeric_limits<double>::quiet_NaN();
    std::array<double, 513> pitch{}, y{};
    int setup = 0, block = 0, scalar = 0;
    long requests = 0, flagged = 0;
    long count = 0, states = 0, changed = 0, failed = 0;
    double peak = 0.0;
    std::uint64_t hash = 0;
    std::feclearexcept(flags);
    for (double fs : rates)
    for (double width : widths)
    for (int mode = 0; mode < 8; ++mode)
    for (I off = 0; off < 8; ++off)
    for (int path = 0; path < 2; ++path)
    for (size_t n : lengths)
    {
        if (absent != (mode == 4 || mode == 5)) continue;
        const double inv = 1.0 / fs;
        const auto units = [inv](double f) {
            double q = std::min(f * inv, 0.5);
            return I(q * double(period) + 0.5);
        };
        const double initial = double(ticks[off % 6]) * unit * fs;
        I lag = units(initial);
        const I edge = (off < 4) ? I(std::ceil(width * double(period))) : 0;
        I ph = (edge + period + (off % 4) - 2) & (period - 1);
        O a, b;
        O* const all[] = {&a, &b};
        for (auto* p : all)
        {
            p->prepare(fs);
            p->setWaveform(O::Waveform::Square);
            p->setAntiAliasing(O::AntiAliasing::PolyBLEP);
            p->setPulseWidth(width);
            p->setFrequency(initial);
            p->setPhase(double(ph) * unit);
        }
        for (size_t j = 0; j < n; ++j)
        {
            double v = fs * (unit * double(ticks[j % 6]));
            switch (mode)
            {
            case 1: if ((j % 7) == 1) v = -fs; break;
            case 2: if ((j % 3) == 0) v = fs; break;
            case 3: if ((j % 4) == 1) v = 0.5 * fs; break;
            case 4: if (j % 64 == 0 || j + 1 == n || j % 64 == 63) v = missing; break;
            case 5: v = missing; break;
            case 6: v = (j % 9) ? fs * unit * (double(ticks[j % 6]) + 0.5) : 440.125; break;
            case 7: v = (j % 5) ? fs * (double((j * 7297 + 1) % 65536) * 0x1p-17) : -0.; break;
            default: break;
            }
            pitch[j] = v;
            y[j] = v;
        }
        const int before = std::fetestexcept(flags);
        setup |= before;
        std::feclearexcept(flags);
        b.processBlock(y.data(), n, path ? y.data() : pitch.data());
        const int during = std::fetestexcept(flags);
        block |= during;
        std::feclearexcept(flags);
        for (size_t j = 0; j < n + 4; ++j)
        {
            if (j < n) a.setFrequency(pitch[j]);
            const I d = units(a.getFrequency());
            const double x = a.getNextSample();
            const double v = j < n ? y[j] : b.getNextSample();
            const double e = ideal(ph, width, d, lag);
            const double error = std::max(std::abs(x - e), std::abs(v - e));
            if (!std::isfinite(x) || !std::isfinite(v) || !(error <= 1e-14)) ++failed;
            if (std::bit_cast<std::uint64_t>(x) != std::bit_cast<std::uint64_t>(v)) ++changed;
            peak = std::max(peak, error);
            hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(v);
            ph = (ph + d) & (period - 1);
            lag = d;
            ++count;
            if (j + 1 >= n && (a.getFrequency() != b.getFrequency() || a.getPhase() != b.getPhase() ||
                                b.getPhase() != double(ph) * unit)) ++states;
        }
        const int direct = std::fetestexcept(flags);
        scalar |= direct;
        ++requests;
        if (before || during || direct)
        {
            ++flagged;
            std::printf("TRACE %d %d %ld %d %d %d\n",
                        set, static_cast<int>(absent), requests, before, during, direct);
        }
        std::feclearexcept(flags);
    }
    std::printf("REQUESTS %d %d %ld %ld %d\n", set, static_cast<int>(absent),
                requests, flagged, (setup | block | scalar) & ~FE_INVALID);
    std::printf("BY_INPUT %d %d %ld %ld %ld %ld %.17g %d %d %d %016llx\n",
                set, static_cast<int>(absent), count, states, changed, failed, peak,
                setup, block, scalar, static_cast<unsigned long long>(hash));
}

#if defined(__AVX2__) && !defined(_MSC_VER)
// Check rejected and accepted frequencies in every exponent range.
void productRanges(int set)
{
    using U = std::uint64_t;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW;
    constexpr U suffixes[] = {0, 1, 0xffffffffffffULL, 0x123456789abcULL};
    constexpr int lengths[] = {4, 16, 64, 256};
    dspark::detail::MovingBlepSetup s;
    s.top = 24000.0;
    s.apart = double(period) / 16.0;
    s.least = 450359.5;
    s.scale = (1.0 / 48000.0) * double(period);
    const U top = std::bit_cast<U>(s.top);
    alignas(32) std::array<double, 256> pitch{};
    alignas(32) std::array<U, 256> steps{};
    for (int i = 0; i < 256; ++i) pitch[i] = 440.0 + i * 0.25;
    int count = 0, quiet = 0, passed = 0, failed = 0, missing = 0;
    std::feclearexcept(flags);
    const auto probe = [&](U bits, int n) {
        if ((bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)
        {
            bits |= 0x0008000000000000ULL;
            ++quiet;
        }
        const int pos = int((bits ^ (bits >> 48)) % U(n));
        const double saved = pitch[pos];
        pitch[pos] = std::bit_cast<double>(bits);
        const int active = dspark::simd::movingUnitsIn<1>(pitch.data(), n, s, steps.data());
        int expected = 0;
        if (bits <= top && static_cast<long double>(pitch[pos]) * static_cast<long double>(s.scale) >= 1.0L)
        {
            volatile double product = pitch[pos] * s.scale;
            if (product >= s.least && product <= double(period) * 0.5)
                expected = product <= s.apart ? 3 : 1;
        }
        if (active)
        {
            ++passed;
            if (expected != active) ++failed;
            else for (int i = 0; i < n; ++i)
            {
                volatile double product = pitch[i] * s.scale;
                if (steps[i] != U(product + 0.5)) ++failed;
            }
        }
        else if (expected) ++missing;
        pitch[pos] = saved;
        ++count;
    };
    for (int n : lengths)
    {
        for (U high = 0; high < 65536; ++high)
            for (U low : suffixes) probe((high << 48) | low, n);
        const double bounds[] = {s.least / s.scale, s.apart / s.scale, s.top};
        for (double d : bounds)
        {
            const U bits = std::bit_cast<U>(d);
            probe(bits - 1, n);
            probe(bits, n);
            probe(bits + 1, n);
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("PRODUCTS %d %d %d %d %d %d %d\n", set, count, quiet, passed, failed, missing, raised);
}
#endif
}

int main()
{
    const bool wide = dspark::simd::isRuntimeDispatchActive();
    for (int set = 0; set <= static_cast<int>(wide); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        pulse_test::stepHistory(set, false);
        pulse_test::stepHistory(set, true);
#if defined(__AVX2__) && !defined(_MSC_VER)
        pulse_test::productRanges(set);
#endif
    }
    dspark::simd::setRuntimeDispatch(wide);
}
