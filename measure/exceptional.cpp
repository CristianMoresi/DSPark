// Compare the two interfaces with a missing or unbounded pitch at
// the start, middle or end. Record each exception separately.
#include "Core/Oscillator.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <type_traits>

namespace limits_check {

template<class F>
void check(int set)
{
    using O = dspark::Oscillator<F>;
    using U = std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
    constexpr int lengths[] = {1, 4, 8, 12, 16, 17, 20, 31, 32, 63, 64, 65, 128, 512};
    constexpr double rates[] = {8000, 44100, 48000, 65536, 192000};
    constexpr auto modes = std::array{O::Waveform::Sine, O::Waveform::Saw,
                                      O::Waveform::Square, O::Waveform::Triangle};
    constexpr F cases[] = {std::numeric_limits<F>::quiet_NaN(), std::numeric_limits<F>::infinity(),
                           -std::numeric_limits<F>::infinity()};
    for (int kind = 0; kind < 3; ++kind)
    for (int at = 0; at < 3; ++at)
    {
        const F f = cases[kind];
        int calls = 0, bad = 0, invalid = 0, zero = 0, overflow = 0, singleInvalid = 0;
        for (const double rate : rates)
        {
            for (int shape = 0; shape < 5; ++shape)
            for (auto aa : {O::AntiAliasing::PolyBLEP, O::AntiAliasing::MinBLEP})
            for (F width : std::array<F, 4>{F(0.5), F(0.21875), F(0.011), F(0.987)})
            for (F phase : std::array<F, 4>{F(0), width, F(0.9375), std::nextafter(F(1), F(0))})
            for (int n : lengths)
            {
                const int j = (at == 0) ? 0 : (at == 1) ? n / 2 : n - 1;
                O a, b;
                for (auto* osc : std::array<O*, 2>{&a, &b})
                {
                    osc->prepare(rate);
                    osc->setAntiAliasing(aa);
                    osc->setWaveform(modes[std::min(shape, 3)]);
                    if (shape == 4) osc->setTriangleShape(O::TriangleShape::Linear);
                    osc->setFrequency(F(33));
                    osc->setPulseWidth(width);
                    osc->reset();
                    osc->setPhase(phase);
                }
                std::array<F, 512> hz{}, block{};
                for (int i = 0; i < n; ++i) hz[i] = static_cast<F>(33 + i % 127);
                hz[j] = f;
                std::feclearexcept(FE_ALL_EXCEPT);
                a.processBlock(block.data(), n, hz.data());
                invalid += !!std::fetestexcept(FE_INVALID);
                zero += !!std::fetestexcept(FE_DIVBYZERO);
                overflow += !!std::fetestexcept(FE_OVERFLOW);
                std::feclearexcept(FE_ALL_EXCEPT);
                for (int i = 0; i < n; ++i)
                {
                    b.setFrequency(hz[i]);
                    bad += std::bit_cast<U>(b.getNextSample()) != std::bit_cast<U>(block[i]);
                }
                singleInvalid += !!std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
                bad += a.getFrequency() != b.getFrequency() || a.getPhase() != b.getPhase();
                bad += std::bit_cast<U>(a.getNextSample()) != std::bit_cast<U>(b.getNextSample());
                ++calls;
            }
        }
        std::printf("exceptional %zu %d %d %d blocks %d differences %d invalid %d zero %d overflow %d single %d\n",
                    sizeof(F), set, kind, at, calls, bad, invalid, zero, overflow, singleInvalid);
    }
}
}
int main()
{
    const bool wide = dspark::simd::isRuntimeDispatchActive();
    for (int set = 0; set <= static_cast<int>(wide); ++set)
    {
        dspark::simd::setRuntimeDispatch(set != 0);
        limits_check::check<float>(set);
        limits_check::check<double>(set);
    }
    dspark::simd::setRuntimeDispatch(wide);
}
