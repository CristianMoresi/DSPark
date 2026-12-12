// Exceptional inputs must not invalidate an otherwise finite block.
// Compare the public interfaces and count floating-point exceptions.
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
void check()
{
    using O = dspark::Oscillator<F>;
    using U = std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
    constexpr int lengths[] = {1, 4, 8, 12, 16, 17, 20, 31, 32, 63, 64, 65, 128, 512};
    constexpr double rates[] = {8000, 44100, 48000, 65536, 192000};
    constexpr auto modes = std::array{O::Waveform::Sine, O::Waveform::Saw,
                                      O::Waveform::Square, O::Waveform::Triangle};
    constexpr double factors[] = {-4096, -2048, -0.5, 0, -0.0, -1.0e-100, 1.0e-100, 0.5, 2047, 2048, 2049, 3000, 4095, 4096,
                                  1.0e20, 1.0e100, -1.0e100, 0x1p-53, 0x1p-52, 0x1p-51, 0x1p-50, 0x1p-49, 0x1p-48,
                                  1e-10, 0x1p-47, 0x1p-46, 0x1p-45, 0x1p-44};
    for (double multiple : factors)
    {
        int calls = 0, bad = 0, invalid = 0, overflow = 0, singleInvalid = 0;
        for (const double rate : rates)
        {
            F f = (multiple == 1.0e100) ? std::numeric_limits<F>::max()
                : (multiple == -1.0e100) ? -std::numeric_limits<F>::max() : static_cast<F>(rate * multiple);
            if (multiple == -1.0e-100) f = -std::numeric_limits<F>::denorm_min();
            if (multiple == 1.0e-100) f = std::numeric_limits<F>::denorm_min();
            if (multiple == 0x1p-51) f = std::nextafter(static_cast<F>(rate * 0x1p-53), F(0));
            if (multiple == 0x1p-50) f = std::nextafter(static_cast<F>(rate * 0x1p-53), F(1));
            if (multiple == 0x1p-49) f = std::nextafter(static_cast<F>(rate * 0x1p-52), F(0));
            if (multiple == 0x1p-48) f = std::nextafter(static_cast<F>(rate * 0x1p-52), F(1));
            if (multiple == 0x1p-47) f = std::nextafter(static_cast<F>(rate * (450359.5 * 0x1p-52)), F(0));
            if (multiple == 0x1p-46) f = std::nextafter(static_cast<F>(rate * (450359.5 * 0x1p-52)), F(1));
            if (multiple == 0x1p-45) f = std::nextafter(static_cast<F>(rate * 0.5), F(0));
            if (multiple == 0x1p-44) f = std::nextafter(static_cast<F>(rate * 0.5), static_cast<F>(rate));
            for (int shape = 0; shape < 5; ++shape)
            for (auto aa : {O::AntiAliasing::PolyBLEP, O::AntiAliasing::MinBLEP})
            for (F width : std::array<F, 4>{F(0.5), F(0.21875), F(0.011), F(0.987)})
            for (F phase : std::array<F, 4>{F(0), width, F(0.9375), std::nextafter(F(1), F(0))})
            for (int n : lengths)
            for (int j : std::array<int, 3>{0, n / 2, n - 1})
            {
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
                invalid += !!std::fetestexcept(FE_INVALID | FE_DIVBYZERO);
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
        std::printf("bound %zu %g blocks %d differences %d invalid %d overflow %d single %d\n",
                    sizeof(F), multiple, calls, bad, invalid, overflow, singleInvalid);
    }
}
}
int main()
{
    limits_check::check<float>();
    limits_check::check<double>();
}
