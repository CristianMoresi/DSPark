// A double width down to 0.01 fits in 59 fractional bits. Resolve both
// sides of a discontinuity in integers, before taking the quotient.
#include "Core/Oscillator.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdint>

namespace pulse_test {
using I = std::int64_t;
using O = dspark::Oscillator<double>;
constexpr I scale = I(1) << 59;
constexpr I period = I(1) << 52;
constexpr double unit = 0x1p-52;
constexpr double rate = 65536.0;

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

void start(O& o, I initial, double width, I incoming)
{
    o.prepare(rate);
    o.setWaveform(O::Waveform::Square);
    o.setAntiAliasing(O::AntiAliasing::PolyBLEP);
    o.setPulseWidth(width);
    o.setFrequency(double(incoming) * (rate * unit));
    o.setPhase(double(initial) * unit);
}

// An active output interval with a stopped incoming interval. In the
// first register both a zero and a positive numerator are possible.
void origin(int set)
{
    constexpr I previous[] = {0, 1, 450359, 450360, period/32};
    constexpr I current[] = {period/32, period/16, period/8, period/4, period/2};
    constexpr I offsets[] = {-1, 0, 1, 450359};
    constexpr double widths[] = {0.01, 0.2, 0.25, 0.5, 0.99};
    constexpr size_t lengths[] = {2, 4, 8, 16, 64, 256, 512};
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::array<double, 512> hz{}, y{};
    int count = 0, blockFlags = 0, singleFlags = 0, diff = 0, bad = 0;
    for (double width : widths)
    for (I in : previous)
    for (I d : current)
    for (I off : offsets)
    for (size_t n : lengths)
    {
        const I ph = I(width * double(period)) + off;
        O a,b;
        start(a,ph,width,in);
        start(b,ph,width,in);
        hz.fill(double(d)*(rate*unit));
        std::feclearexcept(flags);
        b.processBlock(y.data(),n,hz.data());
        const int raised = std::fetestexcept(flags);
        if (raised && blockFlags++ == 0)
            std::printf("START %d %.17g %.17g %.17g %.17g %zu %d\n",
                        set, width, double(ph)*unit, double(in)*unit, double(d)*unit, n, raised);
        std::feclearexcept(flags);
        for (size_t j = 0; j < n; ++j)
        {
            a.setFrequency(hz[j]);
            const double v = a.getNextSample();
            diff += v != y[j] || !std::isfinite(v);
        }
        singleFlags += !!std::fetestexcept(flags);
        bad += std::abs(y[0]-ideal(ph,width,d,in)) > 1e-14;
        ++count;
    }
    std::printf("ORIGIN %d %d %d %d %d %d\n",set,count,blockFlags,singleFlags,diff,bad);
}

void check(int set, int path)
{
    constexpr I steps[] = {0, 1, 450359, 450360, 450361, I(1)<<28, I(1)<<42, I(1)<<47,
                           period/16, period/8, period/4, period/2 - 1, period/2};
    constexpr I offsets[] = {-450361, -450360, -450359, -2, -1, 0, 1, 2, 8, 450359, 450360, 450361};
    constexpr size_t lengths[] = {1, 2, 4, 15, 16, 31, 32, 63, 64, 65, 256, 257, 512, 513};
    const double widths[] = {0.01, 0.1, 0.2, 0.25, 0.3, 0.4, 0.49, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.99,
                             std::nextafter(0.25, 1.0), std::nextafter(0.25, 0.0),
                             std::nextafter(0.5, 1.0), std::nextafter(0.5, 0.0),
                             std::nextafter(0.75, 1.0), std::nextafter(0.75, 0.0)};
    std::array<double, 513> hz{}, y{};
    std::array<I, 513> advance{};
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    long total = 0, state = 0, diff = 0, bad = 0, severe = 0;
    double peak = 0.0;
    std::uint64_t hash = 0;
    for (double width : widths)
    {
        long large = 0;
        double maxError = 0.0;
        for (I in : steps)
            for (I offset : offsets)
                for (size_t n : lengths)
                {
                    I phase = I(width * double(period)) + offset;
                    I lag = in;
                    O block, single;
                    start(block, phase, width, in);
                    start(single, phase, width, in);
                    for (size_t j = 0; j < n; ++j)
                    {
                        I d = in;
                        if (path == 2) d = steps[(7 * j + n) % std::size(steps)];
                        if (path == 3) d = in + (j % 5 == 0 ? 0 : (in == period / 2 ? -1 : 1));
                        advance[j] = d;
                        hz[j] = double(d) * (rate * unit);
                    }
                    if (path == 0) block.processBlock(y.data(), n);
                    else block.processBlock(y.data(), n, hz.data());
                    for (size_t j = 0; j < n; ++j)
                    {
                        if (path) single.setFrequency(hz[j]);
                        const double one = single.getNextSample();
                        const double ref = ideal(phase, width, advance[j], lag);
                        if (one != y[j] || !std::isfinite(one)) ++diff;
                        const double err = std::max(std::abs(y[j] - ref), std::abs(one - ref));
                        if (err > 1e-14) ++bad;
                        if (err > 0.1) ++large;
                        maxError = std::max(maxError, err);
                        if (path == 0 && n == 513 && offset == 0 && in == period / 16 && !j)
                            std::printf("POINT %d %.17g %.17g %.17g %.17g %.17g\n",
                                        set, width, double(phase)*unit, one, y[j], ref);
                        hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
                        phase = (phase + advance[j]) & (period - 1);
                        lag = advance[j];
                        ++total;
                    }
                    if (single.getPhase() != block.getPhase() || single.getFrequency() != block.getFrequency() ||
                        block.getPhase() != double(phase) * unit || single.getNextSample() != block.getNextSample()) ++state;
                }
        if (large) std::printf("NEAR %d %d %.17g %ld %.17g\n", set, path, width, large, maxError);
        peak = std::max(peak, maxError);
        severe += large;
    }
    const int raised = std::fetestexcept(flags);
    std::printf("SIDES %d %d %ld %ld %ld %ld %ld %.17g %d %016llx\n",
                set, path, total, state, diff, bad, severe, peak, raised, static_cast<unsigned long long>(hash));
}

// Resolve all 128 possible fractional parts relative to an integer
// phase at the first and last samples reached by either step.
void intervals(int set)
{
    constexpr I center = period / 64;
    constexpr I halfWidth = center / 2;
    constexpr I spans[] = {0, 1, 450359, 450360, 450361, I(1) << 28,
                           halfWidth - 4503601, halfWidth - 1, halfWidth,
                           halfWidth + 1, center, period / 8, period / 2 - 1, period / 2};
    std::array<double, 65> hz{}, y{};
    std::array<I, 65> delta{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    for (I fraction = 0; fraction < 128; ++fraction)
    {
        const double width = double(center * 128 - fraction) * 0x1p-59;
        if (I(width * double(scale)) != center * 128 - fraction) ++state;
        for (size_t i = 0; i < std::size(spans); ++i)
        for (int path = 0; path < 4; ++path)
        {
            const I step = spans[i];
            const I in = path == 0 ? step : path == 3 ? 0 : spans[(5 * i + 2) % std::size(spans)];
            const I ends[] = {center - step, center, center + in};
            for (size_t j = 0; j < hz.size(); ++j)
            {
                delta[j] = path == 2 && j % 2 ? (step == period / 2 ? step - 1 : step + 1) : step;
                hz[j] = double(delta[j]) * (rate * unit);
            }
            for (I end : ends)
            for (I shift = -1; shift <= 1; ++shift)
            {
                I phase = (end + period + shift) & (period - 1);
                I lag = in;
                O block, single;
                start(block, phase, width, in);
                start(single, phase, width, in);
                if (path == 0) block.processBlock(y.data(), y.size());
                else block.processBlock(y.data(), y.size(), hz.data());
                for (size_t j = 0; j < y.size(); ++j)
                {
                    if (path != 0) single.setFrequency(hz[j]);
                    const double v = single.getNextSample();
                    const double exact = ideal(phase, width, delta[j], lag);
                    const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                    if (v != y[j] || !std::isfinite(v)) ++different;
                    if (!(err <= 1e-14)) ++failed;
                    peak = std::max(peak, err);
                    hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
                    phase = (phase + delta[j]) & (period - 1);
                    lag = delta[j];
                    ++count;
                }
                if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                    single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
            }
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("INTERVALS %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// The closest periodic copy of the edge changes half a cycle
// away. Compare both turns, including next to a tie at Nyquist.
template <bool Shared>
void midpoints(int set)
{
    constexpr I half = period / 2;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    constexpr I steps[] = {0, 1, 450359, 450360, half / 2, half - 2, half - 1, half};
    std::array<double, 65> hz{}, y{};
    std::array<I, 65> delta{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    std::feclearexcept(flags);
    for (I fraction = 0; fraction < 128; ++fraction)
    {
        const double a = double(fraction) * 0x1p-59;
        const double b = double(fraction) * unit;
        const double widths[] = {0.015625 - a, 0.984375 + a, 0.25 - a, 0.75 + a,
                                 0.5 - a, 0.5 + a, 0.5 - b, 0.5 + b};
        for (double width : widths)
        for (size_t i = 0; i < std::size(steps); ++i)
        for (int path = Shared ? 3 : 0; path < 4; ++path)
        {
            const I center = I(std::ceil(width * double(period)));
            const I step = steps[i];
            const I initial = path == 0 ? step : steps[(i + 3) % std::size(steps)];
            for (size_t j = 0; j < hz.size(); ++j)
            {
                delta[j] = path >= 2 && j % 2 ? steps[(i + 7) % std::size(steps)] : step;
                hz[j] = double(delta[j]) * (rate * unit);
            }
            for (I shift = -2; shift <= 2; ++shift)
            {
                I phase = (center + half + shift) & (period - 1);
                I lag = initial;
                O block, single;
                start(block, phase, width, initial);
                start(single, phase, width, initial);
                if (path == 0) block.processBlock(y.data(), y.size());
                else if (path != 3) block.processBlock(y.data(), y.size(), hz.data());
                else
                    for (size_t j = 0; j < y.size(); ++j)
                    {
                        y[j] = hz[j];
                        block.processBlock(&y[j], 1, Shared ? &y[j] : &hz[j]);
                    }
                for (size_t j = 0; j < y.size(); ++j)
                {
                    if (path != 0) single.setFrequency(hz[j]);
                    const double v = single.getNextSample();
                    const double exact = ideal(phase, width, delta[j], lag);
                    const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                    if (v != y[j] || !std::isfinite(v)) ++different;
                    if (!(err <= 1e-14)) ++failed;
                    peak = std::max(peak, err);
                    hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
                    phase = (phase + delta[j]) & (period - 1);
                    lag = delta[j];
                    ++count;
                }
                if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                    single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
            }
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("%s %d %ld %ld %ld %ld %.17g %d %016llx\n",
                Shared ? "ALIAS" : "MIDPOINTS", set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Touch either end of each pulse interval, including the boundary
// where one step can no longer reach two different edges.
void endpoints(int set)
{
    std::array<double, 33> hz{}, y{};
    std::array<I, 33> delta{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    for (I fraction = 0; fraction < 128; ++fraction)
    {
        const double offset = double(fraction) * 0x1p-59;
        const double widths[] = {0.015625 - offset, 0.2 + offset, 0.5 - offset, 0.984375 + offset};
        for (double width : widths)
        {
            const I center = I(std::ceil(width * double(period)));
            const I mid = I(std::min(width, 1.0 - width) * (double(period) / 2));
            const I spans[] = {450360, mid/2, mid - 4503601, mid - 2, mid - 1, mid, mid + 1, mid + 2};
            for (size_t i = 0; i < std::size(spans); ++i)
            for (int path = 0; path < 4; ++path)
            {
                const I step = spans[i];
                const I in = path == 0 ? step : path == 3 ? 0 : spans[(5 * i + 2) % std::size(spans)];
                const I ends[] = {center - step, center, center + in, period - step, 0, in};
                for (size_t j = 0; j < hz.size(); ++j)
                {
                    delta[j] = path == 2 && j % 2 ? (step == period / 2 ? step - 1 : step + 1) : step;
                    hz[j] = double(delta[j]) * (rate * unit);
                }
                for (I end : ends)
                for (I shift = -1; shift <= 1; ++shift)
                {
                    I phase = (end + period + shift) & (period - 1);
                    I lag = in;
                    O block, single;
                    start(block, phase, width, in);
                    start(single, phase, width, in);
                    if (path == 0) block.processBlock(y.data(), y.size());
                    else block.processBlock(y.data(), y.size(), hz.data());
                    for (size_t j = 0; j < y.size(); ++j)
                    {
                        if (path != 0) single.setFrequency(hz[j]);
                        const double v = single.getNextSample();
                        const double exact = ideal(phase, width, delta[j], lag);
                        const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                        if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) || !std::isfinite(v)) ++different;
                        if (!(err <= 1e-14)) ++failed;
                        peak = std::max(peak, err);
                        hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
                        phase = (phase + delta[j]) & (period - 1);
                        lag = delta[j];
                        ++count;
                    }
                    if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                        single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
                }
            }
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("ENDPOINTS %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Put either side of a falling edge at each register boundary.
// Compare translated phases with the integer distances in ideal().
void markers(int set)
{
    std::array<double, 257> hz{}, y{};
    std::array<I, 257> delta{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    const I positions[] = {0, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256};
    const I steps[] = {450360, period / 64, period / 10, period / 4, period / 2};
    for (I k = -4; k < 4; ++k)
    for (I anchor : {period / 64, period / 2, 63 * (period / 64)})
    {
        const double edge = double(anchor + k) * unit;
        const double widths[] = {std::nextafter(edge, 0.0), edge, std::nextafter(edge, 1.0)};
        for (double width : widths)
        {
            const I center = I(std::ceil(width * double(period)));
            for (I step : steps)
            for (int path = 0; path < 3; ++path)
            {
                const I in = path == 2 ? 0 : step;
                for (size_t j = 0; j < hz.size(); ++j)
                {
                    delta[j] = path == 2 && j % 2 ? (step == period / 2 ? step - 1 : step + 1) : step;
                    hz[j] = double(delta[j]) * (rate * unit);
                }
                for (I position : positions)
                for (I shift = -1; shift <= 1; ++shift)
                {
                    I phase = center + shift;
                    for (I j = 0; j < position; ++j)
                        phase = (phase + period - delta[static_cast<size_t>(j)]) & (period - 1);
                    I lag = in;
                    O block, single;
                    start(block, phase, width, in);
                    start(single, phase, width, in);
                    if (path == 0) block.processBlock(y.data(), y.size());
                    else block.processBlock(y.data(), y.size(), hz.data());
                    for (size_t j = 0; j < y.size(); ++j)
                    {
                        if (path != 0) single.setFrequency(hz[j]);
                        const double v = single.getNextSample();
                        const double exact = ideal(phase, width, delta[j], lag);
                        const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                        if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) || !std::isfinite(v)) ++different;
                        if (!(err <= 1e-14)) ++failed;
                        peak = std::max(peak, err);
                        hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
                        phase = (phase + delta[j]) & (period - 1);
                        lag = delta[j];
                        ++count;
                    }
                    if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                        single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
                }
            }
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("MARKERS %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Put either side of a falling edge at each register boundary.
// Compare translated phases with the integer distances in ideal().
// Exercise the first and last phase affected by each edge.
// Compare translated phases with the integer distances in ideal().
void boundsFloat(int set)
{
    std::array<float, 257> hz{}, y{};
    std::array<I, 257> delta{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    const I positions[] = {0, 1, 15, 64, 256};
    const I steps[] = {0, 1, 450359, 450360, 450361, period / 64, 3 * (period / 32), period / 4, period / 2};
    for (I k = -4; k < 4; ++k)
    for (I anchor : {period / 64, period / 2, 63 * (period / 64)})
    {
        const float width = static_cast<float>(double(anchor) * unit + double(k) * 0x1p-20);
        const I center = I(std::ceil(width * double(period)));
        for (I step : steps)
        for (int path = 0; path < 3; ++path)
        {
            const I in = path == 2 ? 0 : step;
            const I jump = step <= 450361 ? 1 : period >> 24;
            for (size_t j = 0; j < hz.size(); ++j)
            {
                delta[j] = path == 2 && j % 2 ? (step == period / 2 ? step - jump : step + jump) : step;
                hz[j] = static_cast<float>(double(delta[j]) * (rate * unit));
            }
            for (I edge : {I(0), center})
            for (I limit : {edge - step, edge, edge + step})
            for (I position : positions)
            for (I shift = -1; shift <= 1; ++shift)
            {
                I phase = (limit + shift + period) & (period - 1);
                for (I j = 0; j < position; ++j)
                    phase = (phase + period - delta[static_cast<size_t>(j)]) & (period - 1);
                I lag = in;
                using S = dspark::Oscillator<float>;
                S block, single;
                const I from = (phase + period - in) & (period - 1);
                for (S* source : {&block, &single})
                {
                    source->prepare(rate);
                    source->setWaveform(S::Waveform::Square);
                    source->setAntiAliasing(S::AntiAliasing::PolyBLEP);
                    source->setPulseWidth(width);
                    // Build every starting phase exactly through two
                    // short increments and a final incoming step.
                    source->setPhase(static_cast<float>(double((from >> 32) << 32) * unit));
                    for (I move : {((from >> 16) & 65535) << 16, from & 65535, in})
                    {
                        source->setFrequency(static_cast<float>(double(move) * (rate * unit)));
                        (void) source->getNextSample();
                    }
                    if (source->getPhase() != static_cast<float>(double(phase) * unit)) ++state;
                }
                if (path == 0) block.processBlock(y.data(), y.size());
                else block.processBlock(y.data(), y.size(), hz.data());
                for (size_t j = 0; j < y.size(); ++j)
                {
                    if (path != 0) single.setFrequency(hz[j]);
                    const float v = single.getNextSample();
                    const double exact = ideal(phase, width, delta[j], lag);
                    const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                    if (std::bit_cast<std::uint32_t>(v) != std::bit_cast<std::uint32_t>(y[j]) || !std::isfinite(v)) ++different;
                    if (!(err <= 6e-8)) ++failed;
                    peak = std::max(peak, err);
                    hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint32_t>(y[j]);
                    phase = (phase + delta[j]) & (period - 1);
                    lag = delta[j];
                    ++count;
                }
                if (block.getFrequency() != single.getFrequency() || block.getPhase() != static_cast<float>(double(phase) * unit) ||
                    single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
            }
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("FBOUNDS %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

void marksFloat(int set)
{
    std::array<float, 257> hz{}, y{};
    std::array<I, 257> delta{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    const I positions[] = {0, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256};
    const I steps[] = {450360, period / 64, 3 * (period / 32), period / 4, period / 2};
    for (I k = -4; k < 4; ++k)
    for (I anchor : {period / 64, period / 2, 63 * (period / 64)})
    {
        const float width = static_cast<float>(double(anchor) * unit + double(k) * 0x1p-20);
        const I center = I(std::ceil(width * double(period)));
        for (I step : steps)
        for (int path = 0; path < 3; ++path)
        {
            const I in = path == 2 ? 0 : step;
            const I jump = step == 450360 ? 1 : period >> 24;
            for (size_t j = 0; j < hz.size(); ++j)
            {
                delta[j] = path == 2 && j % 2 ? (step == period / 2 ? step - jump : step + jump) : step;
                hz[j] = static_cast<float>(double(delta[j]) * (rate * unit));
            }
            for (I position : positions)
            for (I shift = -1; shift <= 1; ++shift)
            {
                I phase = center + shift;
                for (I j = 0; j < position; ++j)
                    phase = (phase + period - delta[static_cast<size_t>(j)]) & (period - 1);
                I lag = in;
                using S = dspark::Oscillator<float>;
                S block, single;
                const I from = (phase + period - in) & (period - 1);
                for (S* source : {&block, &single})
                {
                    source->prepare(rate);
                    source->setWaveform(S::Waveform::Square);
                    source->setAntiAliasing(S::AntiAliasing::PolyBLEP);
                    source->setPulseWidth(width);
                    // Build every starting phase exactly through two
                    // short increments and a final incoming step.
                    source->setPhase(static_cast<float>(double((from >> 32) << 32) * unit));
                    for (I move : {((from >> 16) & 65535) << 16, from & 65535, in})
                    {
                        source->setFrequency(static_cast<float>(double(move) * (rate * unit)));
                        (void) source->getNextSample();
                    }
                    if (source->getPhase() != static_cast<float>(double(phase) * unit)) ++state;
                }
                if (path == 0) block.processBlock(y.data(), y.size());
                else block.processBlock(y.data(), y.size(), hz.data());
                for (size_t j = 0; j < y.size(); ++j)
                {
                    if (path != 0) single.setFrequency(hz[j]);
                    const float v = single.getNextSample();
                    const double exact = ideal(phase, width, delta[j], lag);
                    const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                    if (std::bit_cast<std::uint32_t>(v) != std::bit_cast<std::uint32_t>(y[j]) || !std::isfinite(v)) ++different;
                    if (!(err <= 6e-8)) ++failed;
                    peak = std::max(peak, err);
                    hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint32_t>(y[j]);
                    phase = (phase + delta[j]) & (period - 1);
                    lag = delta[j];
                    ++count;
                }
                if (block.getFrequency() != single.getFrequency() || block.getPhase() != static_cast<float>(double(phase) * unit) ||
                    single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
            }
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("FPOINTS %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Held pitch, a single change at either end or in the middle, and
// unrelated steps. Check both separate storage and the in-place call.
void repeated(int set)
{
    constexpr I half = period / 2;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    constexpr size_t lengths[] = {1, 2, 3, 4, 7, 16, 63, 64, 65, 129, 256, 257, 513};
    std::array<double, 513> hz{}, y{};
    std::array<I, 513> delta{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0, random = 53;
    auto draw = [&random]() -> I {
        random = random * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        return static_cast<I>(random >> 13);
    };
    std::feclearexcept(flags);
    for (I fraction = 0; fraction < 128; ++fraction)
    {
        const double a = double(fraction) * 0x1p-59;
        const double widths[] = {0.015625 - a, 0.2 + a, 0.5 - a, 0.984375 + a};
        for (double width : widths)
        for (size_t n : lengths)
        for (int path = 0; path < 8; ++path)
        {
            const I first = draw();
            const I paths[] = { 0, 1, 450359, 450360, half, first, period / 16, first };
            const I step = paths[path];
            const I initial = path == 6 ? 0 : step;
            const I pos = (I(std::ceil(width * double(period))) + period - step - 1 + (fraction % 3)) & (period - 1);
            for (size_t j = 0; j < n; ++j)
            {
                const bool changed = (path == 5 && fraction % 3 == 0 && j == 0)
                    || (path == 5 && fraction % 3 == 1 && j + 1 == n)
                    || (path == 5 && fraction % 3 == 2 && j == n / 2);
                delta[j] = path == 7 || changed ? draw() : step;
                hz[j] = double(delta[j]) * (rate * unit);
            }
            for (int shared = 0; shared <= 1; ++shared)
            {
                I phase = pos, lag = initial;
                O block, single;
                start(block, phase, width, initial);
                start(single, phase, width, initial);
                std::copy_n(hz.data(), n, y.data());
                block.processBlock(y.data(), n, shared ? y.data() : hz.data());
                for (size_t j = 0; j < n; ++j)
                {
                    single.setFrequency(hz[j]);
                    const double v = single.getNextSample();
                    const double exact = ideal(phase, width, delta[j], lag);
                    const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                    if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) || !std::isfinite(v)) ++different;
                    if (!(err <= 1e-14)) ++failed;
                    peak = std::max(peak, err);
                    hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
                    phase = (phase + delta[j]) & (period - 1);
                    lag = delta[j];
                    ++count;
                }
                if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                    single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
            }
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("REPEATED %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Held steps under and around the correction cutoff. A step into
// the block can be much larger than the one the block plays.
void heldCuts(int set)
{
    std::array<double, 8193> y{};
    constexpr size_t lengths[] = {1, 2, 16, 63, 257, 4095, 4096, 4097, 8193};
    constexpr I steps[] = {0, 1, 450358, 450359, 450360};
    constexpr double widths[] = {0.01, 0.2, 0.5, 0.875, 0.99};
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    long count = 0, states = 0, different = 0, failed = 0;
    double peak = 0.0;
    std::uint64_t hash = 0;
    std::feclearexcept(flags);
    for (double width : widths)
    for (I d : steps)
    for (size_t n : lengths)
    {
        const I edges[] = {0, I(std::ceil(width * double(period)))};
        const I incoming[] = {d, period / 8};
        const I at[] = {0, I(n - 1), I(n)};
        for (I edge : edges)
        for (I lag : incoming)
        for (I j : at)
        for (I shift = -1; shift <= 1; ++shift)
        {
            I phase = (edge + period - j*d + shift) & (period - 1);
            O block, single;
            start(block, phase, width, lag);
            start(single, phase, width, lag);
            block.setFrequency(double(d) * (rate*unit));
            single.setFrequency(double(d) * (rate*unit));
            block.processBlock(y.data(),n);
            for (size_t i = 0; i < n; ++i)
            {
                const double x = single.getNextSample();
                const double ref = ideal(phase,width,d,i == 0 ? lag : d);
                const double error = std::max(std::abs(x-ref),std::abs(y[i]-ref));
                if (!std::isfinite(x) || !std::isfinite(y[i]) ||
                    std::bit_cast<std::uint64_t>(x) != std::bit_cast<std::uint64_t>(y[i])) ++different;
                if (!(error <= 1e-14)) ++failed;
                peak = std::max(peak,error);
                hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[i]);
                phase = (phase + d) & (period - 1);
                ++count;
            }
            if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                single.getPhase() != block.getPhase()) ++states;
            block.setFrequency(375.0);
            single.setFrequency(375.0);
            for (int i = 0; i < 17; ++i)
                if (block.getNextSample() != single.getNextSample()) ++states;
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("CUTS %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, states, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// The crossing ends just before, on or after the first grid phase
// at the fall. Exercise the first and last samples and piece boundaries.
void adjacentSteps(int set)
{
    constexpr size_t lengths[] = {1, 2, 3, 7, 15, 16, 17, 63, 64, 65, 129};
    constexpr I steps[] = {1, 450359, 450360, period / 32 - 1, period / 32,
                           period / 16, period / 4, period / 2 - 1, period / 2};
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    long count = 0, states = 0, different = 0, failed = 0;
    double peak = 0.0;
    std::uint64_t hash = 0;
    std::array<double, 129> f{}, y{};
    std::array<I, 130> walk{};
    std::feclearexcept(flags);
    for (I fraction = 0; fraction < 128; ++fraction)
    for (I step : steps)
    for (size_t n : lengths)
    {
        const double width = double(scale / 64 - 128 + fraction) / double(scale);
        const I edge = I(std::ceil(width * double(period)));
        const I lag = (fraction & 1) ? period / 2 : 0;
        for (size_t i = 0; i < n; ++i)
        {
            const I d = (i % 3 == 2) ? period / 2 - fraction : step;
            walk[i + 1] = walk[i] + d;
            f[i] = double(d) * (rate*unit);
        }
        const size_t locations[] = {0, 1, n / 2, std::min<size_t>(64, n), n - 1, n};
        for (auto j : locations)
        for (I shift = -1; shift <= 1; ++shift)
        for (int shared = 0; shared != 2; ++shared)
        {
            I phase = (edge - walk[j] + shift) & (period - 1);
            O block, single;
            start(block, phase, width, lag);
            start(single, phase, width, lag);
            if (shared) std::copy_n(f.data(), n, y.data());
            block.processBlock(y.data(), n, shared ? y.data() : f.data());
            I incoming = lag;
            for (size_t i = 0; i < n; ++i)
            {
                single.setFrequency(f[i]);
                const double x = single.getNextSample();
                const I lead = walk[i + 1] - walk[i];
                const double ref = ideal(phase, width, lead, incoming);
                const double error = std::max(std::abs(x-ref), std::abs(y[i]-ref));
                if (!std::isfinite(x) || !std::isfinite(y[i]) ||
                    std::bit_cast<std::uint64_t>(x) != std::bit_cast<std::uint64_t>(y[i])) ++different;
                if (!(error <= 1e-14)) ++failed;
                peak = std::max(peak,error);
                hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[i]);
                incoming = lead;
                phase = (phase + lead) & (period - 1);
                ++count;
            }
            if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                single.getPhase() != block.getPhase()) ++states;
            for (int i = 0; i < 17; ++i)
                if (std::bit_cast<std::uint64_t>(block.getNextSample()) !=
                    std::bit_cast<std::uint64_t>(single.getNextSample())) ++states;
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("ADJACENT %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, states, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Endpoints of a whole interval, one tick inside and one tick outside.
// The last sample's departure and first sample's arrival are independent.
void levels(int set)
{
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    constexpr size_t lengths[] = {4, 8, 12, 16, 20, 28, 32, 63, 64, 65, 255, 256, 257, 513};
    std::array<double, 513> hz{}, y{};
    std::array<I, 513> delta{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    std::feclearexcept(flags);
    for (I fraction = 0; fraction < 128; ++fraction)
    {
        const double a = double(fraction) * 0x1p-59;
        const double widths[] = {0.015625 - a, 0.2 + a, 0.5 - a, 0.984375 + a};
        for (double width : widths)
        for (size_t n : lengths)
        {
            const I fall = I(std::ceil(width * double(period)));
            const I base = period / (256 * I(n));
            I distance = 0;
            for (size_t j = 0; j < n; ++j)
            {
                delta[j] = base + (I(j) * 317 + fraction) % 211;
                hz[j] = double(delta[j]) * (rate * unit);
                distance += delta[j];
            }
            const I incoming[] = {0, delta[0], period / 16};
            for (I initial : incoming)
            for (int path = 0; path < 4; ++path)
            for (I shift = -1; shift <= 1; ++shift)
            {
                const I edge = (path & 1) ? fall : 0;
                const I pos = (edge + period + shift + (path < 2 ? initial : -distance)) & (period - 1);
                I phase = pos, lag = initial;
                O block, single;
                start(block, phase, width, initial);
                start(single, phase, width, initial);
                std::copy_n(hz.data(), n, y.data());
                block.processBlock(y.data(), n, hz.data());
                for (size_t j = 0; j < n; ++j)
                {
                    single.setFrequency(hz[j]);
                    const double v = single.getNextSample();
                    const double exact = ideal(phase, width, delta[j], lag);
                    const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                    if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) || !std::isfinite(v)) ++different;
                    if (!(err <= 1e-14)) ++failed;
                    peak = std::max(peak, err);
                    hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
                    phase = (phase + delta[j]) & (period - 1);
                    lag = delta[j];
                    ++count;
                }
                if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                    single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
            }
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("LEVELS %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Alternate a held pitch and explicit increments at both limits
// of the falling correction. The width may lie between grid points.
// Exercise the single request, continuation and crossings of both
// the shared and the full-precision edge around a short block.
void shortRequests(int set)
{
    std::array<double, 513> hz{}, y{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0.0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    const I halfHz = (period + 48000) / 96000;
    const I steps[] = {-halfHz, -7, -1, 0, 1, 7, halfHz};
    for (double width : {0.01, 0.2, 0.3, static_cast<double>(0.3f),
                         std::nextafter(0.3, 0.), std::nextafter(0.3, 1.), 0.49, 0.99})
    for (I change : steps)
    for (int path = 0; path < 4; ++path)
    for (I place = 0; place < 32; ++place)
    for (int size : {0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65})
    {
        const I step = (period * 11 + 100) / 200 + change;
        const I first = path >= 2 ? (place % 2 == 0 ? 0 : step + 1) : step;
        const I shift = I(std::ceil(width * double(period))) + (place * 29 % 9) - 4;
        I phase = (shift + 4 * period - place * step) & (period - 1);
        O block, single;
        start(block, phase, width, first);
        start(single, phase, width, first);
        I lag = first;
        for (int j = 0; j < size; ++j)
        {
            const I d = path >= 2 ? step + (j * 17 + place) % 31 - 15 : step;
            hz[j] = double(d) * (rate * unit);
        }
        if (path == 0) block.processBlock(y.data(), size_t(size));
        else if (path == 3)
        {
            y = hz;
            block.processBlock(y.data(), size_t(size), y.data());
        }
        else block.processBlock(y.data(), size_t(size), hz.data());
        for (int j = 0; j < size; ++j)
        {
            if (path) single.setFrequency(hz[j]);
            const I d = I(hz[j] / (rate * unit));
            const double v = single.getNextSample();
            const double exact = ideal(phase, width, d, lag);
            const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
            if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) ||
                !std::isfinite(v) || !std::isfinite(y[j])) ++different;
            if (!(err <= 1e-14)) ++failed;
            peak = std::max(peak, err);
            hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
            phase = (phase + d) & (period - 1);
            lag = d;
            ++count;
        }
        if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
            single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
    }
    const int raised = std::fetestexcept(flags);
    std::printf("SHORT %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Check narrow and broad pulses just before and after the threshold
// for correcting a whole register. No lane may miss an edge.
void spanLimits(int set)
{
    std::array<double, 513> hz{}, y{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0.0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    constexpr I steps[] = {period/20, period/20+1, period/16-1, period/16, period/16+1,
                           period/8, period/4, period/2};
    const double widths[] = {0.01, std::nextafter(0.1, 0.), 0.125, 0.2, std::nextafter(0.5, 0.),
                             std::nextafter(0.5, 1.), 0.8, 0.875, std::nextafter(0.9, 1.), 0.99};
    constexpr int lengths[] = {15, 16, 17, 63, 64, 65, 127, 128, 129, 511, 512, 513};
    for (double width : widths)
    for (I step : steps)
    for (int path = 0; path < 4; ++path)
    for (I place = 0; place < 16; ++place)
    for (int size : lengths)
    {
        const I first = path >= 2 ? (place % 2 == 0 ? 0 : step - 1) : step;
        const I shift = (place < 8 ? I(std::ceil(width * double(period))) : 0) + place % 3 - 1;
        I phase = (shift + 9 * period - place * step) & (period - 1);
        O block, single;
        start(block, phase, width, first);
        start(single, phase, width, first);
        I lag = first;
        for (int j = 0; j < size; ++j)
        {
            const I scaleStep = (j % 7 == 0) ? (step / 137) : 1;
            const I d = path >= 2 ? std::min(period / 2, step + scaleStep * ((j * 17 + place) % 31 - 15)) : step;
            hz[j] = double(d) * (rate * unit);
        }
        if (path == 0) block.processBlock(y.data(), size_t(size));
        else if (path == 3)
        {
            y = hz;
            block.processBlock(y.data(), size_t(size), y.data());
        }
        else block.processBlock(y.data(), size_t(size), hz.data());
        for (int j = 0; j < size; ++j)
        {
            if (path) single.setFrequency(hz[j]);
            const I d = I(hz[j] / (rate * unit));
            const double v = single.getNextSample();
            const double exact = ideal(phase, width, d, lag);
            const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
            if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) ||
                !std::isfinite(v) || !std::isfinite(y[j])) ++different;
            if (!(err <= 1e-14)) ++failed;
            peak = std::max(peak, err);
            hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
            phase = (phase + d) & (period - 1);
            lag = d;
            ++count;
        }
        if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
            single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
    }
    const int raised = std::fetestexcept(flags);
    std::printf("CLEAR %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Endpoints of the two-sample windows. Keep the start and the last
// sample at either edge, and cross the short-block thresholds in both
// directions. Compare the block, each sample and an integer reference.
void pairsAtEnds(int set)
{
    std::array<double, 4097> y{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0.0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    constexpr I steps[] = {0, 1, 450359, 450360, 450361, period / 128, period / 32 - 1,
                           period / 32, period / 32 + 1, period / 20 - 1, period / 20,
                           period / 20 + 1, period / 16, period / 8, period / 5,
                           period / 5 + 1, period / 4 - 1};
    const double widths[] = {0.01, std::nextafter(0.03125, 0.), 0.03125, 0.0625,
                             0.1, 0.2, 0.5, 0.8, 0.9375, std::nextafter(0.99, 0.), 0.99};
    constexpr int lengths[] = {1, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129,
                               511, 512, 513, 4095, 4096, 4097};
    for (double width : widths)
    for (I d : steps)
    for (int size : lengths)
    for (I place = 0; place < 12; ++place)
    {
        const I edge = place < 6 ? I(std::ceil(width * double(period))) : 0;
        const I offset = place % 3 - 1;
        const I at = (place / 3) % 2 ? size - 1 : 0;
        I phase = (edge + period + offset - (at * d) % period) & (period - 1);
        O block, single;
        start(block, phase, width, d);
        start(single, phase, width, d);
        block.processBlock(y.data(), size_t(size));
        for (int j = 0; j < size; ++j)
        {
            const double v = single.getNextSample();
            const double exact = ideal(phase, width, d, d);
            const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
            if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) ||
                !std::isfinite(v) || !std::isfinite(y[j])) ++different;
            if (!(err <= 1e-14)) ++failed;
            peak = std::max(peak, err);
            hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
            phase = (phase + d) & (period - 1);
            ++count;
        }
        if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
            single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
    }
    const int raised = std::fetestexcept(flags);
    std::printf("PAIRS %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Sample the transition from marked lanes to the dense formula,
// including non-repeating phases and pitches which move within a block.
void closePitches(int set)
{
    std::array<double, 513> hz{}, y{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0.0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    const I halfHz = (period + 48000) / 96000;
    const I steps[] = {-halfHz, -7, -1, 0, 1, 7, halfHz};
    for (double width : {0.01, std::nextafter(0.01, 1.), 0.01875, 0.0625,
                         std::nextafter(0.125, 0.), 0.49, 0.9375, 0.99})
    for (I change : steps)
    for (int path = 0; path < 3; ++path)
    for (I place = 0; place < 32; ++place)
    for (int size : {15, 16, 17, 63, 64, 65, 511, 512, 513})
    {
        const I step = period / 16 + change;
        const I first = path == 2 ? (place % 2 == 0 ? 0 : step + 1) : step;
        const I shift = I(std::ceil(width * double(period))) + (place * 29 % 9) - 4;
        I phase = (shift + 4 * period - place * step) & (period - 1);
        O block, single;
        start(block, phase, width, first);
        start(single, phase, width, first);
        I lag = first;
        for (int j = 0; j < size; ++j)
        {
            const I d = path == 2 ? step + (j * 17 + place) % 31 - 15 : step;
            hz[j] = double(d) * (rate * unit);
        }
        if (path == 0) block.processBlock(y.data(), size_t(size));
        else block.processBlock(y.data(), size_t(size), hz.data());
        for (int j = 0; j < size; ++j)
        {
            if (path) single.setFrequency(hz[j]);
            const I d = I(hz[j] / (rate * unit));
            const double v = single.getNextSample();
            const double exact = ideal(phase, width, d, lag);
            const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
            if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) ||
                !std::isfinite(v) || !std::isfinite(y[j])) ++different;
            if (!(err <= 1e-14)) ++failed;
            peak = std::max(peak, err);
            hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
            phase = (phase + d) & (period - 1);
            lag = d;
            ++count;
        }
        if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
            single.getPhase() != block.getPhase() || single.getNextSample() != block.getNextSample()) ++state;
    }
    const int raised = std::fetestexcept(flags);
    std::printf("CLOSE %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
#if !defined(__clang__)
// Check the production conversion at every exponent starting at 2^19,
// with both neighbors of half a unit, then test the mode guard.
void halfUnits(int set)
{
    using U = std::uint64_t;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW;
    dspark::detail::MovingBlepSetup s;
    s.top = 0x1p51;
    s.apart = s.top;
    s.scale = 1.;
    s.least = 450359.5;
    alignas(32) std::array<double, 64> pitch{};
    alignas(32) std::array<U, 64> steps{};
    int count = 0, wrong = 0, refused = 0, missing = 0;
    const unsigned saved = _mm_getcsr();
    _MM_SET_ROUNDING_MODE(_MM_ROUND_NEAREST);
    std::feclearexcept(flags);
    for (int exponent = 19; exponent <= 50; ++exponent)
    for (int side : {-1, 0, 1})
    for (int start = 0; start < 32768; start += 64)
    {
        const U base = U(1) << exponent;
        for (int i = 0; i < 64; ++i)
        {
            const U j = U(start + i);
            const U pos = j == 32767 ? base - 1 : (j * 0x9e3779b97f4a7c15ULL) & (base - 1);
            const double half = double(base + pos) + .5;
            pitch[i] = side ? std::nextafter(half, side > 0 ? s.top : 0.) : half;
        }
        const int active = dspark::simd::movingUnitsIn<1>(pitch.data(), 64, s, steps.data());
        if (active != 3) ++missing;
        for (int i = 0; i < 64; ++i)
        {
            const U floor = U(pitch[i]);
            if (steps[i] != floor + U(pitch[i] - double(floor) >= .5)) ++wrong;
            ++count;
        }
    }
    pitch.fill(0x1p20);
    const unsigned modes[] = {_MM_ROUND_NEAREST, _MM_ROUND_DOWN, _MM_ROUND_UP, _MM_ROUND_TOWARD_ZERO};
    for (unsigned mode : modes)
    for (double least : {.5, 450359.5})
    {
        s.least = least;
        _MM_SET_ROUNDING_MODE(mode);
        steps.fill(0);
        const int n = dspark::simd::movingUnitsIn<1>(pitch.data(), 64, s, steps.data());
        if (n == 0)
        {
            if (mode == _MM_ROUND_NEAREST && least >= 1.) ++wrong;
            ++refused;
        }
        else if (n != 3) ++wrong;
        for (U v : steps) if (v != (n ? U(1) << 20 : 0)) ++wrong;
        if (_MM_GET_ROUNDING_MODE() != mode) ++wrong;
    }
    const int active = std::fetestexcept(flags);
    _mm_setcsr(saved);
    std::printf("HALF_UNITS %d %d %d %d %d %d\n", set, count, refused, missing, wrong, active);
}
#endif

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

// Check the guard at the limits of the sample-rate exponent as well.
void ratesOfProducts(int set)
{
    using U = std::uint64_t;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW;
    constexpr double rates[] = {0x1p-971, 0x1p-700, 0x1p-128, 0x1p-16, 1.0, 8000.0, 44100.0,
                                48000.0, 384000.0, 0x1p+87, 0x1p+1023, 0x1.fffffffffffffp+1023};
    int count = 0, accepted = 0, wrong = 0, raised = 0;
    alignas(32) std::array<double, 16> pitch{};
    alignas(32) std::array<U, 16> steps{};
    for (double fs : rates)
    {
        dspark::detail::MovingBlepSetup s;
        s.scale = (1.0 / fs) * double(period);
        s.top = fs * 0.5;
        s.least = 450359.5;
        s.apart = double(period) / 16.0;
        const U top = std::bit_cast<U>(s.top);
        const double fill = fs * (1.0 / 32.0);
        pitch.fill(fill);
        const auto probe = [&](U bits)
        {
            if ((bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) bits |= 0x0008000000000000ULL;
            const int k = count & 15;
            pitch[k] = std::bit_cast<double>(bits);
            std::feclearexcept(flags);
            const int got = dspark::simd::movingUnitsIn<1>(pitch.data(), 16, s, steps.data());
            raised |= std::fetestexcept(flags);
            int want = 0;
            if (bits <= top && static_cast<long double>(pitch[k]) * static_cast<long double>(s.scale) >= 1.0L)
            {
                volatile double value = pitch[k] * s.scale;
                if (value >= s.least && value <= double(period) * 0.5)
                    want = value <= s.apart ? 3 : 1;
            }
            if (want != got) ++wrong;
            if (got)
            {
                ++accepted;
                for (int j = 0; j < 16; ++j)
                {
                    volatile double value = pitch[j] * s.scale;
                    if (steps[j] != U(value + 0.5)) ++wrong;
                }
            }
            pitch[k] = fill;
            ++count;
        };
        for (U j = 0; j < 65536; ++j) probe((j << 48) | 0x0123456789abULL);
        const U head = top & ~0xffffffffULL;
        const U edges[] = {top, top - (U(36) << 52), head - (U(36) << 52), head + 0x100000000ULL,
                           std::bit_cast<U>(s.least / s.scale), std::bit_cast<U>(s.apart / s.scale)};
        for (U edge : edges) for (U j = 0; j < 5; ++j) probe(edge - 2 + j);
    }
    std::feclearexcept(flags);
    std::printf("RATE_PRODUCTS %d %d %d %d %d\n", set, count, accepted, wrong, raised);
}

#endif

void switchPitch(int set)
{
    std::array<double, 65> hz{}, y{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
    std::feclearexcept(flags);
    const I steps[] = {450360, period / 64, period / 16, period / 4, period / 2 - 1, period / 2};
    for (double width : {0.01, std::nextafter(0.01, 1.), std::nextafter(0.5, 0.),
                         0.5, std::nextafter(0.5, 1.), std::nextafter(0.99, 0.), 0.99})
    for (I step : steps)
    for (int first = 0; first < 2; ++first)
    for (I place = 0; place < 65; ++place)
    for (I shift = -2; shift <= 2; ++shift)
    for (I border = -1; border <= 1; ++border)
    {
        const I center = I(std::ceil(width * double(period)));
        I phase = (center + shift + border * step + period * 64 - place * step) & (period - 1);
        O block, single;
        start(block, phase, width, step);
        start(single, phase, width, step);
        I lag = step;
        for (int part = 0; part < 4; ++part)
        {
            const bool moving = ((first + part) & 1) != 0;
            const size_t n = part < 2 ? 65 : 64;
            for (size_t j = 0; j < n; ++j)
            {
                const I d = part >= 1 && j + 1 == n ? (step == period / 2 ? step - 1 : step + 1) : step;
                hz[j] = double(d) * (rate * unit);
            }
            if (moving) block.processBlock(y.data(), n, hz.data());
            else block.processBlock(y.data(), n);
            for (size_t j = 0; j < n; ++j)
            {
                if (moving) single.setFrequency(hz[j]);
                const I d = moving ? I(hz[j] / (rate * unit)) : lag;
                const double v = single.getNextSample();
                const double exact = ideal(phase, width, d, lag);
                const double err = std::max(std::abs(v - exact), std::abs(y[j] - exact));
                if (std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(y[j]) ||
                    !std::isfinite(v) || !std::isfinite(y[j])) ++different;
                if (!(err <= 1e-14)) ++failed;
                peak = std::max(peak, err);
                hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(y[j]);
                phase = (phase + d) & (period - 1);
                lag = d;
                ++count;
            }
            if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                single.getPhase() != block.getPhase()) ++state;
        }
        if (single.getNextSample() != block.getNextSample()) ++state;
    }
    const int raised = std::fetestexcept(flags);
    std::printf("SWITCH %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}

// Compare complete phase periods with their two closest nonrepeating
// increments. Include partial tails and another pitch after the last block.
void cycles(int set)
{
    constexpr int flags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW;
    std::feclearexcept(flags);
    const double widths[] = {0.01, 0.2, std::nextafter(0.25, 1.0), 0.49, 0.5, 0.99};
    const I changes[] = {-1, 0, 1};
    std::array<double, 8197> y{};
    long count = 0, state = 0, different = 0, failed = 0;
    double peak = 0;
    std::uint64_t hash = 0;
    for (double width : widths)
    for (I span = 2; span <= 2048; span *= 2)
    {
        const I edge = I(width * double(period));
        const I origins[] = {0, edge, edge + 1, period - 1};
        const I strides[] = {1, (span / 8) | 1, (span / 2 - 1) | 1};
        const I lengths[] = {1, 16, 63, 64, 65, 127, 128, 129, 512,
                             span - 1, span, span + 1, 2 * span - 1, 2 * span, 2 * span + 1, 4 * span + 3};
        for (I startAt : origins)
        for (I stride : strides)
        for (I change : changes)
        {
            I phase = startAt;
            const I step = std::min(period / 2, stride * (period / span) + change);
            O block, single;
            start(block, phase, width, step);
            start(single, phase, width, step);
            for (I size : lengths)
            {
                const size_t n = static_cast<size_t>(size);
                y[0] = y[n + 1] = -9.;
                block.processBlock(y.data() + 1, n);
                if (y[0] != -9. || y[n + 1] != -9.) ++state;
                for (size_t j = 0; j < n; ++j)
                {
                    const double v = single.getNextSample(), actual = y[j + 1];
                    const double target = ideal(phase, width, step, step);
                    const double error = std::max(std::abs(v - target), std::abs(actual - target));
                    if (!std::isfinite(v) || !std::isfinite(actual) ||
                        std::bit_cast<std::uint64_t>(v) != std::bit_cast<std::uint64_t>(actual)) ++different;
                    if (!(error <= 1e-14)) ++failed;
                    peak = std::max(peak, error);
                    hash = hash * UINT64_C(0x9e3779b97f4a7c15) + std::bit_cast<std::uint64_t>(actual);
                    phase = (phase + step) & (period - 1);
                    ++count;
                }
                if (block.getFrequency() != single.getFrequency() || block.getPhase() != double(phase) * unit ||
                    single.getPhase() != block.getPhase()) ++state;
            }
            block.setFrequency(443.);
            single.setFrequency(443.);
            if (block.getNextSample() != single.getNextSample() || block.getPhase() != single.getPhase()) ++state;
        }
    }
    const int raised = std::fetestexcept(flags);
    std::printf("CYCLES %d %ld %ld %ld %ld %.17g %d %016llx\n",
                set, count, state, different, failed, peak, raised, static_cast<unsigned long long>(hash));
}
}

int main()
{
    const bool wide = dspark::simd::isRuntimeDispatchActive();
    for (int set = 0; set <= static_cast<int>(wide); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        pulse_test::cycles(set);
        pulse_test::origin(set);
        pulse_test::heldCuts(set);
        pulse_test::adjacentSteps(set);
        pulse_test::levels(set);
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
#if !defined(__clang__)
        pulse_test::halfUnits(set);
#endif
        pulse_test::productRanges(set);
        pulse_test::ratesOfProducts(set);
#endif
        pulse_test::switchPitch(set);
        pulse_test::shortRequests(set);
        pulse_test::spanLimits(set);
        pulse_test::pairsAtEnds(set);
        pulse_test::closePitches(set);
        pulse_test::endpoints(set);
        pulse_test::markers(set);
        pulse_test::marksFloat(set);
        pulse_test::boundsFloat(set);
        pulse_test::repeated(set);
        pulse_test::intervals(set);
        pulse_test::midpoints<false>(set);
        pulse_test::midpoints<true>(set);
        for (int path = 0; path < 4; ++path) pulse_test::check(set, path);
    }
    dspark::simd::setRuntimeDispatch(wide);
}
