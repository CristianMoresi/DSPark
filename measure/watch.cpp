// Compare the held-note transition against a run of the table alone and
// a pair of one-unit moves around the steps which cross an edge.
#if defined(TRACE)
inline int steadyTrialEntries = 0;
#endif
#include "Core/Oscillator.h"
#include "Core/SimdOps.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace trajectory {
constexpr std::size_t length = 8192;
constexpr double rate = 65536.0;
template <class T>
using Word = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template <class T>
struct Result {
    std::vector<T> out = std::vector<T>(length);
    double phase = 0;
    int entered = 0;
    int first = -1;
    int errors = 0;
};

template <class T>
Result<T> render(int wave, int pattern, bool adjacent, int path)
{
    using O = dspark::Oscillator<T>;
    using W = typename O::Waveform;
    using A = typename O::AntiAliasing;
    using S = typename O::TriangleShape;
    constexpr std::array<W, 4> forms{W::Saw, W::Square, W::Triangle, W::Triangle};
    constexpr std::array<std::size_t, 9> blocks{16, 512, 1, 33, 3, 64, 5, 2, 31};
    constexpr double tiny = std::is_same_v<T, float> ? 0x1p-26 : 0x1p-52;
    O osc;
    osc.prepare(rate);
    osc.setAntiAliasing(A::MinBLEP);
    if (pattern >= 8) osc.setSyncAntiAliasing(pattern == 10 || pattern == 11 ? A::PolyBLEP : A::MinBLEP);
    osc.setWaveform(forms[static_cast<std::size_t>(wave)]);
    if (wave == 3) osc.setTriangleShape(S::Linear);
    osc.setFrequency(T(rate * 0.125));
    osc.reset();
    osc.setPhase(T(0.03125));
    std::vector<T> pitch(length);
    std::vector<T> width(length, T(0.5));
    for (std::size_t i = 0; i < length; ++i)
    {
        const auto j = i % 8;
        double step = 0.125;
        if (pattern == 1 && i == 0) step += 0.0625;
        if (pattern == 2 || pattern == 5)
        {
            if (j == 0) step += 0.0625;
            if (j == 4) step -= 0.0625;
        }
        if (pattern == 3 && i == 1) width[i] = T(0.0625);
        if ((pattern == 4 || pattern == 5) && j == 1) width[i] = T(0.0625);
        if (pattern == 6 && j == 0) { step = 0.0625; }
        if (pattern == 6 && j == 1) { step = 0.1875; }
        if (pattern == 7 && (i == 0 || i == 1)) step = i == 0 ? 0.0625 : 0.1875;
        if (adjacent && i % 4 == 3) step += (i % 16 < 8 ? tiny : -tiny);
        pitch[i] = T(step * rate);
    }
    Result<T> result;
#if defined(TRACE)
    steadyTrialEntries = 0;
#endif
    std::feclearexcept(FE_ALL_EXCEPT);
    std::size_t block = 0;
    for (std::size_t i = 0; i < length;)
    {
        std::size_t n = path == 0 ? 1 : std::min(length - i, blocks[block++ % blocks.size()]);
        if (pattern >= 8)
        {
            const bool repeat = (pattern & 1) != 0;
            const auto time = [repeat](std::size_t k) { return repeat ? k % 8 : k; };
            if (time(i) == 0) osc.setSyncRatio(T(2.375));
            if (time(i) == 3)
            {
                if (pattern >= 12) osc.setFrequency(T(0));
                osc.setSyncRatio(T(0));
            }
            for (std::size_t k = 1; k < n; ++k)
                if (time(i + k) == 0 || time(i + k) == 3) { n = k; break; }
        }
        if (wave == 1)
        {
            osc.setPulseWidth(width[i]);
            for (std::size_t k = 1; k < n; ++k)
                if (width[i + k] != width[i]) { n = k; break; }
        }
        if (path == 0)
        {
            osc.setFrequency(pitch[i]);
            result.out[i] = osc.getNextSample();
        }
        else if (path == 1) osc.processBlock(result.out.data() + i, n, pitch.data() + i);
        else
        {
            for (std::size_t k = 1; k < n; ++k)
                if (pitch[i + k] != pitch[i]) { n = k; break; }
            osc.setFrequency(pitch[i]);
            osc.processBlock(result.out.data() + i, n);
        }
#if defined(TRACE)
        if (steadyTrialEntries && result.first < 0) result.first = static_cast<int>(i);
#endif
        i += n;
    }
    result.phase = static_cast<double>(osc.getPhase());
    result.errors = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
#if defined(TRACE)
    result.entered = steadyTrialEntries;
#endif
    return result;
}

template <class T>
bool check(int wide)
{
    bool ok = true;
    for (int wave = 0; wave < 4; ++wave)
    for (int pattern = 0; pattern <= 13; ++pattern)
    {
        if (wave != 1 && pattern >= 3 && pattern <= 5) continue;
        const auto actual = render<T>(wave, pattern, false, 0);
        const auto moved = render<T>(wave, pattern, true, 0);
        const auto changing = render<T>(wave, pattern, false, 1);
        const auto fixed = render<T>(wave, pattern, false, 2);
        unsigned long long hash = 1469598103934665603ull, neighbor = hash;
        unsigned long long prefix = 0;
        int bad = 0, split = 0, other = 0, at = -1;
        double early = 0, late = 0, sum = 0;
        for (std::size_t j = 0; j < length; ++j)
        {
            const T value = actual.out[j];
            const auto v = std::bit_cast<Word<T>>(value);
            hash = (hash ^ v) * 1099511628211ull;
            if (j == 4095) prefix = hash;
            neighbor = (neighbor ^ std::bit_cast<Word<T>>(moved.out[j])) * 1099511628211ull;
            if (v != std::bit_cast<Word<T>>(changing.out[j])) ++split;
            if (v != std::bit_cast<Word<T>>(fixed.out[j])) ++other;
            if (!std::isfinite(value) || !std::isfinite(moved.out[j])) ++bad;
            const double error = std::abs(static_cast<double>(value) - static_cast<double>(moved.out[j]));
            if (j < 4096) early = std::max(early, error);
            else late = std::max(late, error);
            if (error > (sizeof(T) == 4 ? 1.e-5 : 1.e-10) && at < 0) at = static_cast<int>(j);
            sum += error * error;
        }
        if (actual.phase != fixed.phase || actual.phase != changing.phase || actual.phase != moved.phase) ++bad;
        const int flags = actual.errors | changing.errors | fixed.errors | moved.errors;
        std::printf("WATCH %zu %d %d %d %d %d %d %d %.12g %.12g %.12g %d %d %d %d %016llx %016llx %016llx\n",
                    sizeof(T), wide, wave, pattern, actual.entered, actual.first, moved.entered, at, early, late,
                    std::sqrt(sum / static_cast<double>(length)), split, other, bad, flags, hash, neighbor, prefix);
        if (bad || flags || split || other) ok = false;
    }
    return ok;
}
} // namespace trajectory

int main()
{
    const bool wide = dspark::simd::isRuntimeDispatchActive();
    bool ok = true;
    for (int set = 0; set <= int(wide); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        if (!trajectory::check<float>(set)) ok = false;
        if (!trajectory::check<double>(set)) ok = false;
    }
    return ok ? 0 : 1;
}
