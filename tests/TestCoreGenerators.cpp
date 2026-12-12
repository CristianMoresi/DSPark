// DSPark Tests -- Core Generators
// Oscillator, Phasor, WavetableOscillator, WavetableBank, EnvelopeGenerator, AnalogRandom

#include "dspark_test.h"
#include "TestSignals.h"

#include "../Core/Oscillator.h"
#include "../Core/Phasor.h"
#include "../Core/WavetableOscillator.h"
#include "../Core/WavetableBank.h"
#include "../Core/EnvelopeGenerator.h"
#include "../Core/ModulationRouter.h"
#include "../Core/Sampler.h"
#include "../Core/AnalogRandom.h"
#include "../Core/FFT.h"
#include "../Core/WindowFunctions.h"
#include "../Core/SimdOps.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <thread>
#include <vector>

using namespace dspark;
using namespace dspark::test;

// ============================================================================
// Phasor
// ============================================================================

DSPARK_TEST(Phasor_range_0_to_1)
{
    Phasor<float> p;
    p.prepare(44100.0);
    p.setFrequency(440.0f);

    for (int i = 0; i < 44100; ++i)
    {
        float phase = p.advance();
        EXPECT_TRUE(phase >= 0.0f);
        EXPECT_TRUE(phase < 1.0f);
    }
}

DSPARK_TEST(Phasor_frequency_accuracy)
{
    Phasor<float> p;
    p.prepare(44100.0);
    p.setFrequency(100.0f);

    // 100 Hz = 441 samples per cycle at 44100 Hz
    // Count zero-crossings (phase wraps)
    int wraps = 0;
    float prev = 0.0f;
    for (int i = 0; i < 44100; ++i)
    {
        float phase = p.advance();
        if (phase < prev) ++wraps; // Wrapped around
        prev = phase;
    }
    // Should have ~100 wraps in 1 second
    EXPECT_NEAR(wraps, 100, 1);
}

DSPARK_TEST(Phasor_hardSync)
{
    Phasor<float> p;
    p.prepare(44100.0);
    p.setFrequency(440.0f);

    for (int i = 0; i < 100; ++i)
        (void)p.advance();

    p.hardSync();
    EXPECT_NEAR(p.getPhase(), 0.0f, 1e-6f);
}

DSPARK_TEST(Phasor_reset)
{
    Phasor<float> p;
    p.prepare(44100.0);
    p.setFrequency(440.0f);

    for (int i = 0; i < 1000; ++i) (void)p.advance();
    p.reset(0.5f);
    EXPECT_NEAR(p.getPhase(), 0.5f, 1e-6f);
}

DSPARK_TEST(Phasor_slow_lfo_neither_stalls_nor_drifts)
{
    // Ultra-slow LFO rates must keep moving at the exact requested rate.
    // With a float accumulator, 0.002 Hz at 96 kHz freezes completely (the
    // per-sample increment rounds to zero against the phase's ulp) and
    // 0.02 Hz runs ~8% slow; the double accumulator is exact.
    auto measure = [](double freq, double fs, double seconds)
    {
        Phasor<float> p;
        p.prepare(fs);
        p.setFrequency(static_cast<float>(freq));
        p.reset(0.6f); // upper half of the cycle, where float ulp is largest

        const long long n = static_cast<long long>(seconds * fs);
        float first = p.getPhase(), last = first, prev = first;
        long long wraps = 0;
        for (long long i = 0; i < n; ++i)
        {
            last = p.advance();
            if (last < prev) ++wraps;
            prev = last;
        }
        const double moved = static_cast<double>(wraps)
                           + static_cast<double>(last) - static_cast<double>(first);
        const double expected = static_cast<double>(n - 1) * (freq / fs);
        return moved / expected;
    };

    EXPECT_NEAR(measure(0.002, 96000.0, 60.0), 1.0, 0.01); // frozen -> 0.0 before
    EXPECT_NEAR(measure(0.02, 96000.0, 60.0), 1.0, 0.01);  // ~0.92 before
}

DSPARK_TEST(Phasor_advanceWithFM_matches_advance_and_wraps)
{
    // Zero FM must be bit-identical to the unmodulated path.
    Phasor<float> a, b;
    a.prepare(48000.0);
    b.prepare(48000.0);
    a.setFrequency(440.0f);
    b.setFrequency(440.0f);
    for (int i = 0; i < 1000; ++i)
        EXPECT_TRUE(a.advanceWithFM(0.0f) == b.advance());

    // Through-zero FM produces a descending ramp.
    Phasor<float> tz;
    tz.prepare(48000.0);
    tz.setFrequency(100.0f);
    (void)tz.advance();
    float p0 = tz.getPhase();
    (void)tz.advanceWithFM(-300.0f); // net -200 Hz
    float p1 = tz.getPhase();
    EXPECT_TRUE(p1 < p0 || p1 > 0.9f); // moved backwards (or wrapped below 0)

    // Wild FM excursions (way beyond the sample rate, both signs) never
    // leave [0, 1) and never hang.
    Phasor<float> wild;
    wild.prepare(48000.0);
    wild.setFrequency(440.0f);
    for (int i = 0; i < 2000; ++i)
    {
        const float fm = ((i & 1) ? 1.0f : -1.0f) * 3.7f * 48000.0f
                       + ((i % 100 == 0) ? 1.0e9f : 0.0f);
        float ph = wild.advanceWithFM(fm);
        EXPECT_TRUE(ph >= 0.0f && ph < 1.0f);
    }
}

DSPARK_TEST(Phasor_nan_inputs_do_not_poison_the_phase)
{
    // setFrequency(NaN) is ignored: frequency and motion stay intact.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Phasor<float> p, twin;
    p.prepare(48000.0);
    twin.prepare(48000.0);
    p.setFrequency(440.0f);
    twin.setFrequency(440.0f);
    p.setFrequency(nan);
    EXPECT_NEAR(p.getFrequency(), 440.0f, 1e-6f);
    for (int i = 0; i < 100; ++i)
        EXPECT_TRUE(p.advance() == twin.advance());

    // prepare with invalid rates (NaN / 0 / negative) is ignored too.
    p.prepare(std::numeric_limits<double>::quiet_NaN());
    p.prepare(0.0);
    p.prepare(-48000.0);
    for (int i = 0; i < 100; ++i)
        EXPECT_TRUE(p.advance() == twin.advance());

    // setPhase(NaN) resets to 0 instead of sticking.
    p.setPhase(nan);
    EXPECT_TRUE(p.getPhase() == 0.0f);

    // A single NaN FM excursion cannot poison the accumulator: the phase is
    // back in [0, 1) immediately and keeps advancing afterwards.
    Phasor<float> fm;
    fm.prepare(48000.0);
    fm.setFrequency(440.0f);
    (void)fm.advanceWithFM(nan);
    float ph = fm.getPhase();
    EXPECT_TRUE(ph >= 0.0f && ph < 1.0f);
    float before = fm.getPhase();
    (void)fm.advance();
    (void)fm.advance();
    EXPECT_TRUE(fm.getPhase() != before); // moving again
}

DSPARK_TEST(Phasor_sync_getters_and_range_contract)
{
    Phasor<float> p;
    p.prepare(48000.0);
    p.setFrequency(480.0f);

    // getIncrement reports freq / fs.
    EXPECT_NEAR(p.getIncrement(), 0.01f, 1e-9f);

    // softSync only fires at/above the threshold.
    p.setPhase(0.7f);
    p.softSync(0.5f);
    EXPECT_TRUE(p.getPhase() == 0.0f);
    p.setPhase(0.3f);
    p.softSync(0.5f);
    EXPECT_NEAR(p.getPhase(), 0.3f, 1e-7f);

    // hardSync and reset wrap their argument into [0, 1).
    p.hardSync(1.3f);
    EXPECT_NEAR(p.getPhase(), 0.3f, 1e-6f);
    p.reset(-0.25f);
    EXPECT_NEAR(p.getPhase(), 0.75f, 1e-6f);

    // Half-open contract at the wrap seam: crawl through the zone just below
    // 1.0 with a tiny increment; the T-rounded phase must never reach 1.0
    // (the double accumulator can round UP to exactly 1.0f without the guard).
    Phasor<float> seam;
    seam.prepare(96000.0);
    seam.setFrequency(1.04e-3f); // increment ~1.08e-8, well below float ulp at 1.0
    seam.setPhase(0.99999994f);  // largest float below 1.0
    for (int i = 0; i < 20; ++i)
    {
        float ph = seam.advance();
        EXPECT_TRUE(ph >= 0.0f && ph < 1.0f);
    }
}

// ============================================================================
// Oscillator
// ============================================================================

DSPARK_TEST(Oscillator_Sine_frequency)
{
    Oscillator<float> osc;
    osc.prepare(44100.0);
    osc.setFrequency(440.0f);
    osc.setWaveform(Oscillator<float>::Waveform::Sine);

    // Generate 1 second
    constexpr int N = 44100;
    std::vector<float> buf(N);
    for (int i = 0; i < N; ++i)
        buf[i] = osc.getNextSample();

    // Measure fundamental using DFT
    float mag440 = measureFrequencyMagnitude(buf.data(), N, 440.0f, 44100.0f);
    float mag880 = measureFrequencyMagnitude(buf.data(), N, 880.0f, 44100.0f);

    // Fundamental should be strong, second harmonic should be negligible for sine
    EXPECT_GT(mag440, 0.9f);
    EXPECT_LT(mag880, 0.01f);
}

DSPARK_TEST(Oscillator_Sine_amplitude)
{
    Oscillator<float> osc;
    osc.prepare(44100.0);
    osc.setFrequency(440.0f);
    osc.setWaveform(Oscillator<float>::Waveform::Sine);

    float peak = 0.0f;
    for (int i = 0; i < 44100; ++i)
    {
        float s = osc.getNextSample();
        float a = std::abs(s);
        if (a > peak) peak = a;
    }
    EXPECT_NEAR(peak, 1.0f, 0.01f);
}

// The sine of every plain way (one sample at a time, a block at a held
// pitch, a block with frequencies) is fastSin() of its phase times two pi,
// bit for bit: over the one cycle the phase covers, the oscillator takes
// fastSin()'s range reduction by a comparison instead of std::floor().
DSPARK_TEST(Oscillator_sine_is_fastSin_of_its_phase)
{
    using Osc = Oscillator<double>;
    constexpr double rate = 65536.0;
    constexpr std::uint64_t kUnits = std::uint64_t(1) << 52;   // a cycle on the phase grid
    long differing = 0, compared = 0;
    const std::array<double, 5> pitches = { 1.0, 440.3, 5000.7, 16384.0, 32767.9 };
    for (const double hz : pitches)
        for (int way = 0; way < 3; ++way)
        {
            Osc osc;
            osc.prepare(rate);
            osc.setWaveform(Osc::Waveform::Sine);
            osc.setFrequency(hz);
            osc.reset();
            std::vector<double> out(8192);
            const std::vector<double> f(out.size(), hz);
            if (way == 0)
                for (double& s : out) s = osc.getNextSample();
            else if (way == 1)
                osc.processBlock(out.data(), out.size());
            else
                osc.processBlock(out.data(), out.size(), f.data());
            // The increment on the phase grid, as the oscillator works it out.
            const auto d = static_cast<std::uint64_t>(static_cast<std::int64_t>(hz * (0x1p52 / rate) + 0.5));
            for (size_t n = 0; n < out.size(); ++n)
            {
                const std::uint64_t u = (static_cast<std::uint64_t>(n) * d) & (kUnits - 1);
                // Compare at the rounded argument. A fused product and
                // subtraction in the reference would skip that rounding.
                const volatile double argument = static_cast<double>(u) * (twoPi<double> / 0x1p52);
                const double expected = fastSin(static_cast<double>(argument));
                ++compared;
                if (std::bit_cast<std::uint64_t>(out[n]) != std::bit_cast<std::uint64_t>(expected)) ++differing;
            }
        }
    std::cout << "  sine against fastSin() of its phase, samples that differ: " << differing << " of " << compared
              << "\n";
    EXPECT_EQ(differing, 0L);
}

DSPARK_TEST(Oscillator_Saw_fundamental)
{
    Oscillator<float> osc;
    osc.prepare(44100.0);
    osc.setFrequency(440.0f);
    osc.setWaveform(Oscillator<float>::Waveform::Saw);

    constexpr int N = 44100;
    std::vector<float> buf(N);
    for (int i = 0; i < N; ++i)
        buf[i] = osc.getNextSample();

    float mag440 = measureFrequencyMagnitude(buf.data(), N, 440.0f, 44100.0f);
    EXPECT_GT(mag440, 0.5f);
}

DSPARK_TEST(Oscillator_Square_fundamental)
{
    Oscillator<float> osc;
    osc.prepare(44100.0);
    osc.setFrequency(440.0f);
    osc.setWaveform(Oscillator<float>::Waveform::Square);

    constexpr int N = 44100;
    std::vector<float> buf(N);
    for (int i = 0; i < N; ++i)
        buf[i] = osc.getNextSample();

    float mag440 = measureFrequencyMagnitude(buf.data(), N, 440.0f, 44100.0f);
    EXPECT_GT(mag440, 0.5f);
}

DSPARK_TEST(Oscillator_no_NaN)
{
    Oscillator<float> osc;
    osc.prepare(44100.0);
    osc.setFrequency(440.0f);

    for (auto wf : { Oscillator<float>::Waveform::Sine,
                     Oscillator<float>::Waveform::Saw,
                     Oscillator<float>::Waveform::Square,
                     Oscillator<float>::Waveform::Triangle })
    {
        osc.setWaveform(wf);
        osc.reset();
        for (int i = 0; i < 4096; ++i)
        {
            float s = osc.getNextSample();
            EXPECT_FALSE(std::isnan(s));
            EXPECT_FALSE(std::isinf(s));
        }
    }
}

DSPARK_TEST(Oscillator_double_template)
{
    Oscillator<double> osc;
    osc.prepare(48000.0);
    osc.setFrequency(1000.0);
    osc.setWaveform(Oscillator<double>::Waveform::Sine);

    double s = osc.getNextSample();
    EXPECT_FALSE(std::isnan(s));
}

// ============================================================================
// WavetableOscillator
// ============================================================================

DSPARK_TEST(WavetableOsc_Sine_fundamental)
{
    WavetableOscillator<float> wt;
    wt.prepare(44100.0);
    wt.buildSine();
    wt.setFrequency(440.0f);

    constexpr int N = 44100;
    std::vector<float> buf(N);
    for (int i = 0; i < N; ++i)
        buf[i] = wt.getSample();

    float mag440 = measureFrequencyMagnitude(buf.data(), N, 440.0f, 44100.0f);
    EXPECT_GT(mag440, 0.85f);
}

DSPARK_TEST(WavetableOsc_Saw_has_harmonics)
{
    WavetableOscillator<float> wt;
    wt.prepare(44100.0);
    wt.buildSaw();
    wt.setFrequency(440.0f);

    constexpr int N = 44100;
    std::vector<float> buf(N);
    for (int i = 0; i < N; ++i)
        buf[i] = wt.getSample();

    float mag440 = measureFrequencyMagnitude(buf.data(), N, 440.0f, 44100.0f);
    float mag880 = measureFrequencyMagnitude(buf.data(), N, 880.0f, 44100.0f);

    // Saw has harmonics at multiples
    EXPECT_GT(mag440, 0.3f);
    EXPECT_GT(mag880, 0.1f);
}

DSPARK_TEST(WavetableOsc_reset)
{
    WavetableOscillator<float> wt;
    wt.prepare(44100.0);
    wt.buildSine();
    wt.setFrequency(440.0f);

    float s1 = wt.getSample();
    wt.reset();
    float s2 = wt.getSample();
    EXPECT_NEAR(s1, s2, 1e-5f);
}

DSPARK_TEST(WavetableOsc_rate_change_after_build_keeps_antialiasing)
{
    // Build the tables at 96 kHz, then prepare at 44.1 kHz. prepare() must
    // re-derive the mip cutoffs; with the old fixed cutoffs the oscillator
    // picked levels designed for the higher rate and a 5 kHz saw aliased
    // loudly (harmonic 5 at 25 kHz folds to 19.1 kHz).
    WavetableOscillator<float> wt;
    wt.prepare(96000.0);
    wt.buildSaw();
    wt.prepare(44100.0);
    wt.setFrequency(5000.0f);

    constexpr int N = 44100;
    std::vector<float> buf(N);
    for (int i = 0; i < N; ++i)
        buf[i] = wt.getSample();

    float fund = measureFrequencyMagnitude(buf.data(), N, 5000.0f, 44100.0f);
    float alias = measureFrequencyMagnitude(buf.data(), N, 19100.0f, 44100.0f);
    EXPECT_GT(fund, 0.2f);
    EXPECT_LT(alias / fund, 0.03f); // < -30 dB (old header: ~-15 dB, fails)
}

DSPARK_TEST(WavetableOsc_build_before_prepare_works)
{
    // Table content is rate-independent; building before prepare() and then
    // preparing at a different rate must produce the requested pitch cleanly.
    WavetableOscillator<float> wt;
    wt.buildSaw(); // built with the default 48 kHz state
    wt.prepare(44100.0);
    wt.setFrequency(440.0f);

    constexpr int N = 44100;
    std::vector<float> buf(N);
    for (int i = 0; i < N; ++i)
        buf[i] = wt.getSample();

    float mag440 = measureFrequencyMagnitude(buf.data(), N, 440.0f, 44100.0f);
    EXPECT_GT(mag440, 0.3f);
}

DSPARK_TEST(WavetableOsc_loadWavetable_reconstructs_harmonics)
{
    // A custom cycle with known harmonic ratios (1st = 1.0, 3rd = 0.5) must
    // reproduce those ratios; DC content is discarded by design.
    constexpr int cycleN = 512;
    std::vector<float> cycle(cycleN);
    for (int i = 0; i < cycleN; ++i)
    {
        const double ph = 2.0 * 3.14159265358979323846 * i / cycleN;
        cycle[static_cast<size_t>(i)] =
            static_cast<float>(0.5 + std::sin(ph) + 0.5 * std::sin(3.0 * ph));
    }

    WavetableOscillator<float> wt;
    wt.prepare(48000.0);
    wt.loadWavetable(cycle.data(), cycleN);
    wt.setFrequency(200.0f);

    constexpr int N = 48000;
    std::vector<float> buf(N);
    double mean = 0.0;
    for (int i = 0; i < N; ++i)
    {
        buf[static_cast<size_t>(i)] = wt.getSample();
        mean += buf[static_cast<size_t>(i)];
    }
    mean /= N;

    float m1 = measureFrequencyMagnitude(buf.data(), N, 200.0f, 48000.0f);
    float m3 = measureFrequencyMagnitude(buf.data(), N, 600.0f, 48000.0f);
    EXPECT_GT(m1, 0.1f);
    EXPECT_NEAR(m1 / m3, 2.0f, 0.15f);      // 1.0 : 0.5 harmonic ratio kept
    EXPECT_NEAR(static_cast<float>(mean), 0.0f, 0.01f); // DC discarded

    // Degenerate sizes are safe no-ops.
    wt.loadWavetable(cycle.data(), 2);
    wt.loadWavetable(nullptr, 100);
    EXPECT_TRUE(std::isfinite(wt.getSample()));
}

DSPARK_TEST(WavetableOsc_saw_is_alias_free_and_bright)
{
    // Regression: the octave mipmaps crossfaded into the next BRIGHTER level,
    // whose top harmonics fold below 20 kHz: worst in-band alias of a 48 kHz
    // saw was -39 dB at 440 Hz, -22 dB at 3.52 kHz and -16 dB at 7.04 kHz.
    // Half-octave levels, blended only while audibly alias-free, measure
    // -98 dB or better while keeping the spectrum complete to ~18 kHz.
    constexpr double fs = 48000.0;
    constexpr size_t kN = 1 << 16;
    std::vector<double> win(kN), t(kN), f(kN + 2);
    WindowFunctions<double>::blackmanHarris(win.data(), (int)kN, false);
    FFTReal<double> fft(kN);

    WavetableOscillator<double> wt;
    wt.prepare(fs);
    wt.buildSaw();
    for (double f0 : { 440.0, 3520.0, 7040.0 })
    {
        wt.setFrequency(f0);
        wt.reset();
        for (size_t i = 0; i < kN; ++i)
            t[i] = wt.getSample() * win[i];
        fft.forward(t.data(), f.data());
        const double binHz = fs / static_cast<double>(kN);
        auto mag = [&](size_t k) { return std::hypot(f[2 * k], f[2 * k + 1]); };
        double fund = 0.0, worst = 0.0;
        for (size_t k = 8; k <= static_cast<size_t>(20000.0 / binHz); ++k)
        {
            const double h = static_cast<double>(k) * binHz / f0;
            if (std::abs(h - std::round(h)) * f0 / binHz <= 10.0)
            {
                if (std::round(h) == 1.0) fund = std::max(fund, mag(k));
            }
            else
            {
                worst = std::max(worst, mag(k));
            }
        }
        EXPECT_LT(20.0 * std::log10(worst / fund), -90.0);

        if (f0 == 440.0)
        {
            // Harmonic 32 (14.08 kHz) sits on the ideal 1/h saw spectrum.
            double h32 = 0.0;
            const auto k32 = static_cast<size_t>(std::lround(32.0 * f0 / binHz));
            for (size_t k = k32 - 3; k <= k32 + 3; ++k) h32 = std::max(h32, mag(k));
            EXPECT_NEAR(20.0 * std::log10(h32 / fund), 20.0 * std::log10(1.0 / 32.0), 1.0);
        }
    }
}

DSPARK_TEST(WavetableOsc_generateBlock_fills_all_channels)
{
    WavetableOscillator<float> wt;
    wt.prepare(48000.0);
    wt.buildSine();
    wt.setFrequency(1000.0f);

    AudioBuffer<float> buf;
    buf.resize(2, 512);
    wt.generateBlock(buf.toView());

    const float* l = buf.toView().getChannel(0);
    const float* r = buf.toView().getChannel(1);
    double rms = 0.0;
    for (int i = 0; i < 512; ++i)
    {
        EXPECT_TRUE(l[i] == r[i]); // mono source, all channels identical
        rms += static_cast<double>(l[i]) * static_cast<double>(l[i]);
    }
    EXPECT_GT(std::sqrt(rms / 512.0), 0.3); // not silence
}

// ============================================================================
// EnvelopeGenerator (ADSR)
// ============================================================================

DSPARK_TEST(ADSR_idle_state)
{
    ADSREnvelope<float> env;
    env.prepare(44100.0);
    env.setAttack(10.0f);
    env.setDecay(50.0f);
    env.setSustain(0.7f);
    env.setRelease(100.0f);

    EXPECT_NEAR(env.getNextValue(), 0.0f, 1e-6f);
    EXPECT_TRUE(env.getState() == ADSREnvelope<float>::State::Idle);
}

DSPARK_TEST(ADSR_attack_rises)
{
    ADSREnvelope<float> env;
    env.prepare(44100.0);
    env.setAttack(10.0f);
    env.setDecay(50.0f);
    env.setSustain(0.7f);
    env.setRelease(100.0f);

    env.noteOn();

    // After attack phase, should reach near 1.0
    float maxVal = 0.0f;
    int attackSamples = static_cast<int>(44100.0 * 0.010); // 10 ms
    for (int i = 0; i < attackSamples + 100; ++i)
    {
        float v = env.getNextValue();
        if (v > maxVal) maxVal = v;
    }
    EXPECT_GT(maxVal, 0.95f);
}

DSPARK_TEST(ADSR_sustain_holds)
{
    ADSREnvelope<float> env;
    env.prepare(44100.0);
    env.setAttack(5.0f);
    env.setDecay(20.0f);
    env.setSustain(0.5f);
    env.setRelease(100.0f);

    env.noteOn();

    // Run through attack + decay
    for (int i = 0; i < 4410; ++i) // ~100ms
        (void)env.getNextValue();

    // Should be near sustain level
    float v = env.getNextValue();
    EXPECT_NEAR(v, 0.5f, 0.05f);
}

DSPARK_TEST(ADSR_release_to_zero)
{
    ADSREnvelope<float> env;
    env.prepare(44100.0);
    env.setAttack(5.0f);
    env.setDecay(20.0f);
    env.setSustain(0.5f);
    env.setRelease(50.0f);

    env.noteOn();
    for (int i = 0; i < 4410; ++i) (void)env.getNextValue();

    env.noteOff();
    for (int i = 0; i < 4410; ++i) (void)env.getNextValue();

    float v = env.getNextValue();
    EXPECT_LT(v, 0.01f);
}

DSPARK_TEST(ADSR_reset)
{
    ADSREnvelope<float> env;
    env.prepare(44100.0);
    env.setAttack(10.0f);
    env.setDecay(50.0f);
    env.setSustain(0.7f);
    env.setRelease(100.0f);

    env.noteOn();
    for (int i = 0; i < 1000; ++i) (void)env.getNextValue();

    env.reset();
    EXPECT_TRUE(env.getState() == ADSREnvelope<float>::State::Idle);
    EXPECT_NEAR(env.getNextValue(), 0.0f, 1e-6f);
}

namespace {

// Samples until the envelope leaves `from` (cap = safety limit).
template <typename Env>
long long adsrSamplesUntilLeave(Env& env, typename Env::State from, long long cap)
{
    long long n = 0;
    while (env.getState() == from && n < cap)
    {
        (void)env.getNextValue();
        ++n;
    }
    return n;
}

} // namespace

// The stage parameters are hard time contracts: attack = 0 -> 1 in attackMs,
// decay = 1 -> sustain in decayMs (any sustain), release = full scale ->
// silence in releaseMs. The asymptotic targets must be the exact-completion
// overshoots: a first-order approximation runs ~7x long at curvature 0.1 and
// makes decay duration drift with the sustain level.
DSPARK_TEST(ADSR_stage_timings_are_exact)
{
    const double fs = 48000.0;
    for (float curve : { 0.5f, 3.0f })
    {
        for (float sus : { 0.3f, 0.7f })
        {
            const float aMs = 50.0f, dMs = 80.0f, rMs = 120.0f;
            const double aN = fs * 0.001 * aMs;
            const double dN = fs * 0.001 * dMs;
            const double rN = fs * 0.001 * rMs;

            ADSREnvelope<float> env;
            env.prepare(fs);
            env.setParameters(aMs, dMs, sus, rMs);
            env.setCurvature(curve);

            env.noteOn();
            const auto na = adsrSamplesUntilLeave(env, ADSREnvelope<float>::State::Attack,
                                                  static_cast<long long>(20 * aN));
            const auto nd = adsrSamplesUntilLeave(env, ADSREnvelope<float>::State::Decay,
                                                  static_cast<long long>(20 * dN));
            EXPECT_NEAR(na / aN, 1.0, 0.02);
            EXPECT_NEAR(nd / dN, 1.0, 0.02);

            // Release calibrated from full scale: retrigger to 1.0 first.
            env.noteOn();
            (void)adsrSamplesUntilLeave(env, ADSREnvelope<float>::State::Attack,
                                        static_cast<long long>(20 * aN));
            env.noteOff();
            const auto nr = adsrSamplesUntilLeave(env, ADSREnvelope<float>::State::Release,
                                                  static_cast<long long>(20 * rN));
            EXPECT_NEAR(nr / rN, 1.0, 0.02);
        }
    }
}

// Recursive state must be double regardless of T: in float, a 60 s attack at
// 96 kHz freezes short of 1.0 when the per-sample increment rounds to zero
// (the same stall class fixed in Smoothers).
DSPARK_TEST(ADSR_long_attack_completes_in_float)
{
    ADSREnvelope<float> env;
    env.prepare(96000.0);
    env.setParameters(60000.0f, 100.0f, 0.7f, 200.0f);
    env.noteOn();

    const double expected = 96000.0 * 60.0;
    const auto n = adsrSamplesUntilLeave(env, ADSREnvelope<float>::State::Attack,
                                         static_cast<long long>(1.1 * expected));
    EXPECT_NEAR(n / expected, 1.0, 0.02);
    EXPECT_TRUE(env.getState() == ADSREnvelope<float>::State::Decay);
}

// processBlock is the same arithmetic as getNextValue, sample-exact, with
// block boundaries landing mid-stage and across every state transition.
DSPARK_TEST(ADSR_processBlock_matches_getNextValue)
{
    ADSREnvelope<float> a, b;
    for (auto* e : { &a, &b })
    {
        e->prepare(48000.0);
        e->setParameters(3.0f, 10.0f, 0.55f, 25.0f);
        e->setCurvature(0.8f, 3.0f, 5.0f);
        e->noteOn();
    }

    float block[301];
    float maxDiff = 0.0f;
    bool released = false;
    for (int chunk = 0; chunk < 30; ++chunk)
    {
        if (chunk == 15 && !released) // mid-run noteOff on both
        {
            a.noteOff();
            b.noteOff();
            released = true;
        }
        a.processBlock(block, 301);
        for (int i = 0; i < 301; ++i)
            maxDiff = std::max(maxDiff, std::abs(block[i] - b.getNextValue()));
    }
    EXPECT_TRUE(maxDiff == 0.0f);
    EXPECT_TRUE(a.getState() == b.getState());
}

// Output stays in [0, 1] for every configuration (including sustain 0, where
// the decay target is negative), and a retrigger from mid-release continues
// from the current value (legato, rate-bounded steps, no jump).
DSPARK_TEST(ADSR_bounds_and_legato_retrigger)
{
    for (float curve : { 0.1f, 3.0f, 10.0f })
    {
        for (float sus : { 0.0f, 0.5f, 1.0f })
        {
            ADSREnvelope<float> env;
            env.prepare(48000.0);
            env.setParameters(2.0f, 5.0f, sus, 8.0f);
            env.setCurvature(curve);
            env.noteOn();
            for (int i = 0; i < 2000; ++i)
            {
                const float v = env.getNextValue();
                EXPECT_TRUE(v >= 0.0f && v <= 1.0f);
            }
            env.noteOff();
            for (int i = 0; i < 4000; ++i)
            {
                const float v = env.getNextValue();
                EXPECT_TRUE(v >= 0.0f && v <= 1.0f);
            }
        }
    }

    // Legato retrigger: release half-way, then noteOn must resume from the
    // current level with rate-bounded steps (no discontinuity toward 0 or 1).
    ADSREnvelope<float> env;
    env.prepare(48000.0);
    env.setParameters(10.0f, 30.0f, 0.6f, 100.0f);
    env.noteOn();
    for (int i = 0; i < 4000; ++i) (void)env.getNextValue();
    env.noteOff();
    for (int i = 0; i < 2000; ++i) (void)env.getNextValue();

    float prev = env.getCurrentValue();
    EXPECT_GT(prev, 0.05f); // still audibly releasing
    env.noteOn();
    float maxStep = 0.0f;
    for (int i = 0; i < 2000; ++i)
    {
        const float v = env.getNextValue();
        maxStep = std::max(maxStep, std::abs(v - prev));
        prev = v;
    }
    EXPECT_LT(maxStep, 0.01f);
}

// The release ends where it crosses zero: the last value before silence is
// no larger than the step that brought it there. It used to stop at 1e-4 and
// drop to zero from there, a step of -80 dB six times the release's own last
// step at the defaults (200 ms, curve 3, 48 kHz).
DSPARK_TEST(ADSR_release_ends_without_a_step)
{
    double worst = 0.0;
    bool ended = true;
    for (double curve : { 0.5, 3.0, 10.0 })
    {
        for (double releaseMs : { 20.0, 200.0, 2000.0 })
        {
            ADSREnvelope<double> env;
            env.prepare(48000.0);
            env.setParameters(1.0, 10.0, 0.8, releaseMs);
            env.setCurvature(curve);
            env.noteOn();
            for (int i = 0; i < 2000; ++i) (void)env.getNextValue();
            env.noteOff();
            double step = 0.0;   // the last step that stayed above zero
            double last = env.getCurrentValue();
            for (long long n = 0; n < 10 * 48 * static_cast<long long>(releaseMs) && env.isActive(); ++n)
            {
                const double v = env.getNextValue();
                if (v > 0.0)
                {
                    step = last - v;
                    last = v;
                }
            }
            ended = ended && !env.isActive();
            // The drop to zero against the step before it.
            worst = std::max(worst, step > 0.0 ? last / step : 1e30);
        }
    }
    std::printf("  release: the drop to zero is at most %.3f of the step before it\n", worst);
    EXPECT_TRUE(ended);
    EXPECT_TRUE(worst <= 1.0);
}

// A default-constructed envelope (no prepare) must be functional at the
// documented 48 kHz default -- the rates are computed in the constructor.
DSPARK_TEST(ADSR_default_constructed_is_functional)
{
    ADSREnvelope<float> env; // no prepare(), no setters: pure defaults
    env.noteOn();

    const double aN = 48000.0 * 0.001 * 10.0; // default attack = 10 ms
    const auto na = adsrSamplesUntilLeave(env, ADSREnvelope<float>::State::Attack,
                                          static_cast<long long>(20 * aN));
    EXPECT_NEAR(na / aN, 1.0, 0.02);
    EXPECT_NEAR(env.getCurrentValue(), 1.0f, 1e-6f);
}

DSPARK_TEST(ADSR_no_NaN)
{
    ADSREnvelope<float> env;
    env.prepare(44100.0);
    env.setAttack(1.0f);
    env.setDecay(10.0f);
    env.setSustain(0.5f);
    env.setRelease(50.0f);

    env.noteOn();
    for (int i = 0; i < 10000; ++i)
    {
        float v = env.getNextValue();
        EXPECT_FALSE(std::isnan(v));
        EXPECT_FALSE(std::isinf(v));
    }
    env.noteOff();
    for (int i = 0; i < 10000; ++i)
    {
        float v = env.getNextValue();
        EXPECT_FALSE(std::isnan(v));
    }
}

// ============================================================================
// AnalogRandom
// ============================================================================

DSPARK_TEST(AnalogRandom_seeded_stream_is_deterministic_and_bounded)
{
    using dspark::AnalogRandom::Generator;
    using dspark::AnalogRandom::NoiseType;

    Generator<float> a(42), b(42);
    for (Generator<float>* g : { &a, &b })
    {
        g->prepare(48000.0);
        g->setNoiseType(NoiseType::White);
        g->setRateHz(1000.0f);
        g->setRange(-0.25f, 0.25f);
    }

    int mismatches = 0, outOfRange = 0;
    for (int i = 0; i < 4800; ++i)
    {
        const float va = a.getNextSample();
        const float vb = b.getNextSample();
        if (va != vb) ++mismatches;
        if (va < -0.2501f || va > 0.2501f) ++outOfRange;
    }
    EXPECT_EQ(mismatches, 0);
    EXPECT_EQ(outOfRange, 0);
}

DSPARK_TEST(AnalogRandom_sample_hold_rate_and_quantization)
{
    using dspark::AnalogRandom::Generator;
    using dspark::AnalogRandom::NoiseType;

    Generator<float> g(7);
    g.prepare(48000.0);
    g.setNoiseType(NoiseType::White);
    g.setRateHz(100.0f);        // new target every 480 samples
    g.setRange(0.5f, 1.0f);     // strictly positive: keeps the denormal
    g.setQuantization(0.1f);    // flip below float resolution of the value

    // Without smoothing the output is piecewise constant on the 0.1 grid,
    // stepping at the S&H rate.
    float prev = g.getNextSample();
    int steps = 0, offGrid = 0;
    for (int i = 1; i < 48000; ++i)
    {
        const float v = g.getNextSample();
        if (v != prev) ++steps;
        const float snapped = std::round(v / 0.1f) * 0.1f;
        if (std::abs(v - snapped) > 1e-5f) ++offGrid;
        prev = v;
    }
    EXPECT_GT(steps, 60);   // ~100 retargets, minus same-level repeats
    EXPECT_LT(steps, 110);
    EXPECT_EQ(offGrid, 0);
}

DSPARK_TEST(AnalogRandom_smoothing_bounds_slew_and_zero_time_is_instant)
{
    using dspark::AnalogRandom::Generator;
    using dspark::AnalogRandom::NoiseType;

    Generator<float> g(3);
    g.prepare(48000.0);
    g.setNoiseType(NoiseType::White);
    g.setRateHz(2.0f);
    g.setRange(-1.0f, 1.0f);
    g.setSmoothing(true, 50.0f);

    float prev = g.getNextSample();
    float maxDelta = 0.0f;
    for (int i = 1; i < 48000; ++i)
    {
        const float v = g.getNextSample();
        maxDelta = std::max(maxDelta, std::abs(v - prev));
        prev = v;
    }
    // One-pole with tau 50 ms: per-sample move <= range * (1 - exp(-1/(fs*tau)))
    EXPECT_LT(maxDelta, 2.0f * 4.2e-4f + 1e-6f);

    // Regression: zero smoothing time means instantaneous. It used to keep
    // the previous coefficient (initially 0), silently freezing the output
    // short of every new target while smoothing was enabled.
    Generator<float> z(9);
    z.prepare(48000.0);
    z.setNoiseType(NoiseType::White);
    z.setRateHz(4800.0f);        // retarget every 10 samples
    z.setRange(0.5f, 1.0f);
    z.setSmoothing(true, 0.0f);
    float p = z.getNextSample();
    int moves = 0;
    for (int i = 1; i < 1000; ++i)
    {
        const float v = z.getNextSample();
        if (std::abs(v - p) > 1e-3f) ++moves;
        p = v;
    }
    EXPECT_GT(moves, 50);   // frozen output would report 0
}

DSPARK_TEST(AnalogRandom_discrete_mapping_stays_in_bounds)
{
    using dspark::AnalogRandom::Generator;
    using dspark::AnalogRandom::NoiseType;

    Generator<float> g(11);
    g.prepare(48000.0);
    g.setNoiseType(NoiseType::White);
    g.setRateHz(4800.0f);
    g.setRange(-1.0f, 1.0f);

    int histo[5] = {};
    int outOfBounds = 0;
    for (int i = 0; i < 5000; ++i)
    {
        const int v = g.getNextDiscreteInt(2, 6);
        if (v < 2 || v > 6) { ++outOfBounds; continue; }
        ++histo[v - 2];
    }
    EXPECT_EQ(outOfBounds, 0);
    for (int k = 0; k < 5; ++k)
        EXPECT_GT(histo[k], 100);   // every bucket reachable
}

DSPARK_TEST(AnalogRandom_reseed_is_deterministic_across_move)
{
    using dspark::AnalogRandom::Generator;
    using dspark::AnalogRandom::NoiseType;

    // Two generators with different histories, reseeded to the same value,
    // must produce identical streams; the pending seed and every setting
    // must survive a move (NoiseGenerator stores these in std::vector).
    Generator<float> g(5), h(999);
    for (Generator<float>* p : { &g, &h })
    {
        p->prepare(48000.0);
        p->setNoiseType(NoiseType::White);
        p->setRateHz(48000.0f);  // new value every sample
        p->setRange(-1.0f, 1.0f);
        (void)p->getNextSample();  // diverge the histories
    }

    g.reseed(1234);
    h.reseed(1234);
    Generator<float> moved(std::move(h));  // pending seed rides along

    int mismatches = 0;
    for (int i = 0; i < 64; ++i)
        if (g.getNextSample() != moved.getNextSample()) ++mismatches;
    EXPECT_EQ(mismatches, 0);
}


DSPARK_TEST(AnalogRandom_colored_targets_drift_and_smoothing_survives_prepare)
{
    using dspark::AnalogRandom::Generator;
    using dspark::AnalogRandom::NoiseType;

    // The pink/brown filters used to run once per audio sample while the
    // targets were sampled at the LFO rate, so successive targets were
    // uncorrelated for every noise type (measured at 2 Hz: lag-1
    // autocorrelation -0.03 white, -0.02 pink, 0.01 brown) and Brown never
    // drifted. The filters now advance once per target.
    auto lag1 = [](NoiseType type) {
        Generator<double> g(5);
        g.prepare(48000.0);
        g.setRange(-1.0, 1.0);
        g.setRateHz(240.0);    // a new target every 200 samples
        g.setNoiseType(type);
        std::vector<double> targets;
        double prev = 1e9;
        for (int i = 0; i < 200 * 4000; ++i)
        {
            const double v = g.getNextSample();
            if (std::abs(v - prev) > 1e-12) { targets.push_back(v); prev = v; }
        }
        double mean = 0.0;
        for (double v : targets) mean += v;
        mean /= static_cast<double>(targets.size());
        double c0 = 0.0, c1 = 0.0;
        for (size_t i = 0; i < targets.size(); ++i)
        {
            c0 += (targets[i] - mean) * (targets[i] - mean);
            if (i > 0) c1 += (targets[i] - mean) * (targets[i - 1] - mean);
        }
        return c1 / c0;
    };
    EXPECT_LT(std::abs(lag1(NoiseType::White)), 0.1);
    EXPECT_GT(lag1(NoiseType::Pink), 0.5);
    EXPECT_GT(lag1(NoiseType::Brown), 0.9);

    // setSmoothing() stores a time: set before prepare() (as setAnalogDefault()
    // callers do), the coefficient used to stay at its 44.1 kHz value.
    Generator<double> s(3);
    s.setNoiseType(NoiseType::White);
    s.setRange(-1.0, 1.0);
    s.setRateHz(0.5);
    s.setSmoothing(true, 50.0);
    s.prepare(96000.0);
    const double v0 = s.getNextSample();
    const double v1 = s.getNextSample();
    const double v2 = s.getNextSample();
    EXPECT_NEAR((v2 - v1) / (v1 - v0), std::exp(-1.0 / (96000.0 * 0.05)), 1e-6);
}

// ============================================================================
// Oscillator hard sync (table minBLEP corrected)
// ============================================================================

namespace {

double syncAliasFloorDb(Oscillator<float>::Waveform wf, float ratio)
{
    Oscillator<float> osc;
    osc.prepare(48000.0);
    osc.setWaveform(wf);
    osc.setFrequency(440.0f);
    osc.setSyncRatio(ratio);
    osc.reset();

    constexpr size_t kN = 1 << 16;   // long window: keeps harmonic leakage
    std::vector<float> x(kN);        // out of the non-harmonic measurement
    for (size_t i = 0; i < kN; ++i)
        x[i] = osc.getNextSample();

    // Blackman-Harris analysis window: its -92 dB sidelobes (vs -57 dB of
    // Hann leakage at the tolerance edge) keep the metric floor below the
    // minBLEP's own alias floor, so we measure the kernel and not the window.
    std::vector<double> win(kN);
    WindowFunctions<double>::blackmanHarris(win.data(), (int)kN, false);

    FFTReal<double> fft(kN);
    std::vector<double> t(kN), f(kN + 2);
    for (size_t i = 0; i < kN; ++i)
        t[i] = static_cast<double>(x[i]) * win[i];
    fft.forward(t.data(), f.data());

    const double binHz = 48000.0 / static_cast<double>(kN);
    const auto maxBin = static_cast<size_t>(20000.0 / binHz);
    double fund = 0, worst = 0;
    for (size_t k = 16; k <= maxBin; ++k)
    {
        const double p = f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1];
        const double harm = static_cast<double>(k) * binHz / 440.0;
        if (std::abs(harm - std::round(harm)) * 440.0 / binHz <= 10.0)
            fund = std::max(fund, p);
        else
            worst = std::max(worst, p);
    }
    return 10.0 * std::log10((worst + 1e-300) / (fund + 1e-300));
}

} // namespace

DSPARK_TEST(Oscillator_hard_sync_is_band_limited)
{
    using WF = Oscillator<float>::Waveform;
    // Table-minBLEP alias rejection (measured -98..-108 dB; the old 2-point
    // PolyBLEP kernel sat at -35..-44 dB on the same metric).
    EXPECT_LT(syncAliasFloorDb(WF::Saw, 1.5f), -90.0);
    EXPECT_LT(syncAliasFloorDb(WF::Saw, 2.7f), -90.0);
    EXPECT_LT(syncAliasFloorDb(WF::Square, 2.3f), -90.0);
    EXPECT_LT(syncAliasFloorDb(WF::Triangle, 3.1f), -90.0);
}

namespace {

double freeRunAliasFloorDb(Oscillator<float>::Waveform wf, double f0,
                           Oscillator<float>::AntiAliasing mode)
{
    Oscillator<float> osc;
    osc.prepare(48000.0);
    osc.setWaveform(wf);
    osc.setAntiAliasing(mode);
    osc.setFrequency(static_cast<float>(f0));
    osc.reset();

    constexpr size_t kN = 1 << 17;
    std::vector<double> win(kN);
    WindowFunctions<double>::blackmanHarris(win.data(), (int)kN, false);
    std::vector<double> t(kN), f(kN + 2);
    for (size_t i = 0; i < kN; ++i)
        t[i] = static_cast<double>(osc.getNextSample()) * win[i];
    FFTReal<double> fft(kN);
    fft.forward(t.data(), f.data());

    const double binHz = 48000.0 / static_cast<double>(kN);
    const auto maxBin = static_cast<size_t>(20000.0 / binHz);
    double fund = 0, worst = 0;
    for (size_t k = 16; k <= maxBin; ++k)
    {
        const double p = f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1];
        const double harm = static_cast<double>(k) * binHz / f0;
        if (std::abs(harm - std::round(harm)) * f0 / binHz <= 10.0)
            fund = std::max(fund, p);
        else
            worst = std::max(worst, p);
    }
    return 10.0 * std::log10((worst + 1e-300) / (fund + 1e-300));
}

} // namespace

DSPARK_TEST(Oscillator_free_running_waveforms_are_minblep_band_limited)
{
    // The default correction is the table minBLEP. The previous default, a
    // 2-point PolyBLEP, left a saw's worst in-band alias at -47 dB for 440 Hz
    // and -23 dB for 7040 Hz (48 kHz); the minBLEP measures -94 / -97 dB.
    using WF = Oscillator<float>::Waveform;
    using AA = Oscillator<float>::AntiAliasing;
    EXPECT_LT(freeRunAliasFloorDb(WF::Saw,      440.0, AA::MinBLEP), -88.0);
    EXPECT_LT(freeRunAliasFloorDb(WF::Saw,     7040.0, AA::MinBLEP), -88.0);
    EXPECT_LT(freeRunAliasFloorDb(WF::Square,  3520.0, AA::MinBLEP), -88.0);
    EXPECT_LT(freeRunAliasFloorDb(WF::Triangle, 3520.0, AA::MinBLEP), -88.0);
    // And PolyBLEP stays selectable, with its known weaker floor.
    EXPECT_GT(freeRunAliasFloorDb(WF::Saw, 7040.0, AA::PolyBLEP), -40.0);
}

DSPARK_TEST(Oscillator_minblep_saw_is_dc_free_and_starts_in_steady_state)
{
    // The minimum-phase step lags the ideal one by MinBlepTable::dcDelay()
    // (~2.17 samples); with the ramp left undelayed every wrap added area,
    // a DC offset of 2 * dcDelay * f0 / fs (+0.49 at 5 kHz, +1.47 at 15 kHz
    // on 44.1 kHz). And a cold start without the previous edges' tails
    // opened a 15 kHz saw at -2.47 instead of its steady state.
    for (double f0 : { 440.0, 5000.0, 15000.0 })
    {
        Oscillator<double> osc;
        osc.prepare(44100.0);
        osc.setWaveform(Oscillator<double>::Waveform::Saw);
        osc.setFrequency(f0);
        osc.reset();
        double dc = 0.0, peak = 0.0;
        constexpr int kN = 44100;
        for (int i = 0; i < kN; ++i)
        {
            const double v = osc.getNextSample();
            dc += v;
            peak = std::max(peak, std::abs(v));
        }
        EXPECT_NEAR(dc / kN, 0.0, 2e-3);
        EXPECT_LT(peak, 1.45);
        if (f0 > 11025.0)
            EXPECT_LT(peak, 0.70);  // only the fundamental is in band: 2/pi
    }
}

DSPARK_TEST(Oscillator_polyblep_mode_stays_within_unit_range)
{
    // LFO duty (Chorus, Phaser) selects PolyBLEP so the waveforms never
    // overshoot +-1; the minBLEP's band-limited step rings to ~1.09x.
    using WF = Oscillator<float>::Waveform;
    for (auto wf : { WF::Saw, WF::Square, WF::Triangle })
    {
        Oscillator<float> lfo;
        lfo.prepare(48000.0);
        lfo.setWaveform(wf);
        lfo.setAntiAliasing(Oscillator<float>::AntiAliasing::PolyBLEP);
        lfo.setFrequency(3.0f);
        lfo.reset();
        float peak = 0.0f;
        for (int i = 0; i < 48000; ++i)
            peak = std::max(peak, std::abs(lfo.getNextSample()));
        // The leaky-integrator triangle's analytic normalisation lands within
        // ~1.5e-4 of unity; the stepped waveforms are exact.
        EXPECT_LT(peak, 1.0f + (wf == WF::Triangle ? 1e-3f : 1e-5f));
    }
}

DSPARK_TEST(MinBlepTable_residual_shape)
{
    const auto& tab = MinBlepTable<float>::instance();

    // Starts at -1: right at the event the band-limited transition has
    // barely begun, so the correction must cancel ~the whole naive jump.
    EXPECT_NEAR(tab.residual(0.0f), -1.0f, 1e-2f);

    // Settles to exactly zero at the end (pinned during construction) and
    // beyond the table the step is considered settled; before the event
    // there is nothing to correct.
    constexpr auto taps = static_cast<float>(MinBlepTable<float>::kTaps);
    EXPECT_NEAR(tab.residual(taps - 0.001f), 0.0f, 1e-6f);
    EXPECT_EQ(tab.residual(taps), 0.0f);
    EXPECT_EQ(tab.residual(1000.0f), 0.0f);
    EXPECT_EQ(tab.residual(-0.5f), 0.0f);

    // Tail decay: the last quarter of the kernel is residual ripple only
    // (measured 1.1e-5 for the 128-tap Kaiser kernel).
    float tailMax = 0.0f;
    for (float t = 0.75f * taps; t < taps; t += 1.0f / 64.0f)
        tailMax = std::max(tailMax, std::abs(tab.residual(t)));
    EXPECT_LT(tailMax, 3e-5f);
}

// The float and double tables must agree to float precision everywhere:
// generation always runs in double internally and only the final store is
// cast to T. A regression that let T leak into the cepstral build (float
// FFTs, float log/exp) would show up here long before it audibly degraded
// the sync alias floor.
DSPARK_TEST(MinBlepTable_float_and_double_tables_agree)
{
    const auto& tf = MinBlepTable<float>::instance();
    const auto& td = MinBlepTable<double>::instance();

    float maxDiff = 0.0f;
    for (int i = 0; i < MinBlepTable<float>::kTableSize; ++i)
    {
        const float t = static_cast<float>(i) / MinBlepTable<float>::kOversample;
        const auto d = static_cast<float>(td.residual(static_cast<double>(t)));
        maxDiff = std::max(maxDiff, std::abs(tf.residual(t) - d));
    }
    EXPECT_LT(maxDiff, 1e-6f);
}

DSPARK_TEST(Oscillator_sync_triangle_is_dc_free)
{
    // The synced square has inherent duty-cycle DC (the slave always restarts
    // in its +1 half). Uncompensated, the triangle integrator turned that
    // into a +0.45 offset at ratio 2.7; the analytic compensation in
    // updatePhaseInc must keep the triangle centred.
    Oscillator<float> osc;
    osc.prepare(48000.0);
    osc.setWaveform(Oscillator<float>::Waveform::Triangle);
    osc.setFrequency(440.0f);
    osc.setSyncRatio(2.7f);
    osc.reset();

    double dc = 0.0;
    bool finite = true;
    constexpr int kN = 96000;
    for (int i = 0; i < kN; ++i)
    {
        const float v = osc.getNextSample();
        if (!std::isfinite(v)) finite = false;
        dc += v;
    }
    EXPECT_TRUE(finite);
    EXPECT_LT(std::abs(dc / kN), 0.01);
}

DSPARK_TEST(Oscillator_sync_off_is_unchanged)
{
    // syncRatio <= 1 must leave the classic path bit-identical.
    Oscillator<float> a, b;
    a.prepare(48000.0); b.prepare(48000.0);
    a.setWaveform(Oscillator<float>::Waveform::Saw);
    b.setWaveform(Oscillator<float>::Waveform::Saw);
    a.setFrequency(440.0f); b.setFrequency(440.0f);
    b.setSyncRatio(0.5f);   // below 1: off
    a.reset(); b.reset();
    for (int i = 0; i < 4096; ++i)
        EXPECT_EQ(a.getNextSample(), b.getNextSample());
}

DSPARK_TEST(Oscillator_prepare_reclamps_frequency_after_rate_drop)
{
    // A frequency legal at the old rate can exceed Nyquist at a new, lower
    // one. prepare() must re-clamp it: with increment > 0.5 the two PolyBLEP
    // correction branches overlap and the output is garbage.
    Oscillator<float> osc;
    osc.prepare(96000.0);
    osc.setFrequency(40000.0f);          // legal at 96 kHz (Nyquist 48 kHz)
    osc.prepare(44100.0);                // rate drops: 40 kHz is now illegal
    EXPECT_LT(osc.getFrequency(), 22050.5f);

    osc.setWaveform(Oscillator<float>::Waveform::Saw);
    osc.reset();
    bool bounded = true;
    for (int i = 0; i < 4096; ++i)
    {
        const float v = osc.getNextSample();
        if (!std::isfinite(v) || std::abs(v) > 1.5f) bounded = false;
    }
    EXPECT_TRUE(bounded);
}

DSPARK_TEST(Oscillator_setPhase_seeds_triangle_integrator)
{
    // A triangle LFO must land on the waveform point implied by setPhase()
    // immediately -- Chorus re-phases its spread LFOs this way. Without
    // seeding, the integrator eases in from its stale state over ~1/inc
    // samples: a full second of wrong modulation depth at 1 Hz.
    Oscillator<float> osc;
    osc.prepare(48000.0);
    osc.setWaveform(Oscillator<float>::Waveform::Triangle);
    osc.setFrequency(1.0f);

    osc.setPhase(0.5f);                  // positive peak of the triangle
    EXPECT_GT(osc.getNextSample(), 0.9f);

    osc.setPhase(0.75f);                 // falling zero crossing
    EXPECT_LT(std::abs(osc.getNextSample()), 0.05f);

    osc.setPhase(0.0f);                  // negative peak (matches reset())
    EXPECT_LT(osc.getNextSample(), -0.9f);
}

DSPARK_TEST(Oscillator_polyblep_rephase_continues_the_free_run)
{
    // PolyBLEP (the LFO duty) seeds a re-phased triangle on the leaky
    // integrator's own steady cycle, so an owner that re-phases a running
    // LFO every sample (as the Phaser spread glide does) continues the
    // free-running waveform. The piecewise-linear seed sat up to 12% of full
    // scale off it mid-slope.
    for (float rate : { 0.5f, 1.7f, 7.0f, 30.0f })
    {
        Oscillator<float> freeRun, rephased;
        for (auto* o : { &freeRun, &rephased })
        {
            o->prepare(48000.0);
            o->setAntiAliasing(Oscillator<float>::AntiAliasing::PolyBLEP);
            o->setWaveform(Oscillator<float>::Waveform::Triangle);
            o->setFrequency(rate);
            o->reset();   // seeds the free run on its steady cycle
        }
        float worst = 0.0f;
        for (int n = 0; n < 96000; ++n)
        {
            rephased.setPhase(freeRun.getPhase());
            const float a = freeRun.getNextSample(), b = rephased.getNextSample();
            worst = std::max(worst, std::abs(a - b));
        }
        EXPECT_LT(worst, 5e-4f);
    }
}

DSPARK_TEST(Oscillator_triangle_free_run_amplitude)
{
    // The leaky-integrator triangle is normalised to +-1 by the analytic
    // steady-state peak; verify the free-running amplitude actually lands there.
    Oscillator<float> osc;
    osc.prepare(48000.0);
    osc.setWaveform(Oscillator<float>::Waveform::Triangle);
    osc.setFrequency(440.0f);
    osc.reset();

    const int settle = 2 * 48000 / 440;  // skip the first two cycles
    float peak = -1e9f, trough = 1e9f;
    for (int i = 0; i < 48000; ++i)
    {
        const float v = osc.getNextSample();
        if (i >= settle)
        {
            peak   = std::max(peak, v);
            trough = std::min(trough, v);
        }
    }
    EXPECT_NEAR(peak,    1.0f, 0.08f);
    EXPECT_NEAR(trough, -1.0f, 0.08f);
}

DSPARK_TEST(Oscillator_sync_reengage_is_clean)
{
    // Re-engaging sync must not replay stale ring corrections nor keep an
    // incoherent slave phase. After a sync -> off -> sync round trip the
    // stream must equal a freshly-phased oscillator with identical
    // parameters: both are pure functions of (master phase, increments)
    // once the slave is re-seeded and the ring is clean. The phase runs in
    // double whatever T and getPhase() returns T, so the double oscillator
    // is the one whose phase round-trips exactly through the getter.
    Oscillator<double> a;
    a.prepare(48000.0);
    a.setWaveform(Oscillator<double>::Waveform::Saw);
    a.setFrequency(440.0);
    a.setSyncRatio(2.7);
    a.reset();
    for (int i = 0; i < 1000; ++i) (void) a.getNextSample();  // dirty the ring
    a.setSyncRatio(0.0);                                      // sync off
    for (int i = 0; i < 37; ++i) (void) a.getNextSample();    // free-run a bit
    a.setSyncRatio(2.7);                                      // re-engage

    Oscillator<double> b;
    b.prepare(48000.0);
    b.setWaveform(Oscillator<double>::Waveform::Saw);
    b.setFrequency(440.0);
    b.setSyncRatio(2.7);
    b.setPhase(a.getPhase());   // same master phase -> same slave state

    int mismatches = 0;
    for (int i = 0; i < 2048; ++i)
        if (a.getNextSample() != b.getNextSample()) ++mismatches;
    EXPECT_EQ(mismatches, 0);
}

// ===========================================================================
// Regression pins for the AnalogRandom and Oscillator fixes below. They
// exist so the CI suite goes red if any of those fixes is reverted: the
// probes that originally found the defects were throwaway programs, so the
// permanence lives here, in the suite.
// ===========================================================================

// Pink noise must measure ~-3 dB/oct across the audio band. The prior
// 3-of-7-pole filter produced -5 dB/oct; this pins the full Kellett filter.
DSPARK_TEST(AnalogRandom_pink_slope_is_minus3_dB_per_octave)
{
    using dspark::AnalogRandom::Generator;
    using dspark::AnalogRandom::NoiseType;

    const double fs = 48000.0; const int N = 8192; const int segs = 48;
    Generator<float> g(12345);
    g.prepare(fs);
    g.setNoiseType(NoiseType::Pink);
    g.setRateHz(static_cast<float>(fs)); // fresh sample every tick -> continuous noise
    g.setRange(-1.0f, 1.0f);
    g.setSmoothing(false);

    std::vector<double> psd(static_cast<size_t>(N / 2 + 1), 0.0);
    std::vector<float> win(static_cast<size_t>(N));
    WindowFunctions<float>::hann(win.data(), N, true);
    double wp = 0.0; for (int i = 0; i < N; ++i) wp += double(win[static_cast<size_t>(i)]) * win[static_cast<size_t>(i)];
    FFTReal<float> fft(static_cast<size_t>(N));
    std::vector<float> buf(static_cast<size_t>(N)), freq(static_cast<size_t>(N + 2)), mag(static_cast<size_t>(N / 2 + 1));
    for (int s = 0; s < segs; ++s)
    {
        for (int i = 0; i < N; ++i) buf[static_cast<size_t>(i)] = g.getNextSample() * win[static_cast<size_t>(i)];
        fft.forward(buf.data(), freq.data());
        fft.computeMagnitudes(freq.data(), mag.data());
        for (int k = 0; k <= N / 2; ++k) psd[static_cast<size_t>(k)] += double(mag[static_cast<size_t>(k)]) * double(mag[static_cast<size_t>(k)]);
    }
    double sx = 0, sy = 0, sxx = 0, sxy = 0; int n = 0;
    for (int k = 1; k <= N / 2; ++k)
    {
        const double f = k * fs / N; if (f < 100.0 || f > 8000.0) continue;
        const double x = std::log2(f);
        const double y = 10.0 * std::log10(psd[static_cast<size_t>(k)] / segs / wp + 1e-30);
        sx += x; sy += y; sxx += x * x; sxy += x * y; ++n;
    }
    const double slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    EXPECT_GT(slope, -3.75);
    EXPECT_LT(slope, -2.25);
}

// setFrequency(NaN) must not poison the oscillator (std::clamp(NaN)
// returns NaN); output stays finite and a valid frequency afterwards recovers.
DSPARK_TEST(Oscillator_setFrequency_NaN_recovers_finite)
{
    Oscillator<float> osc; osc.prepare(48000.0);
    osc.setWaveform(Oscillator<float>::Waveform::Sine);
    osc.setFrequency(std::numeric_limits<float>::quiet_NaN());

    bool allFinite = true;
    for (int i = 0; i < 256; ++i) if (!std::isfinite(osc.getNextSample())) allFinite = false;
    EXPECT_TRUE(allFinite);

    osc.setFrequency(440.0f); // recovery
    double energy = 0.0;
    for (int i = 0; i < 512; ++i) { const float s = osc.getNextSample(); if (!std::isfinite(s)) allFinite = false; energy += double(s) * s; }
    EXPECT_TRUE(allFinite);
    EXPECT_GT(energy, 1.0);
}

// ============================================================================
// Cross-thread publication pins (concurrent, with a reachability argument)
// ============================================================================

// Pin for the AnalogRandom readout fix: getCurrentValue()/getPhase() must be
// lock-free atomic readouts, race-free while the audio thread generates and
// the control thread reseeds and moves parameters.
// Reachability argument: before the fix (commit 3cb669e) both readouts
// returned PLAIN members the generator writes on every sample -- this exact
// three-thread interleaving is a C++ data race that CI ThreadSanitizer
// reports at the readout locators (locally proven by the DRD red run:
// conflicting plain-word frames at AnalogRandom.h getNextSample/updatePhase
// vs getCurrentValue/getPhase, which is exactly this interleaving).
// The primary failure path is the oracle: CI ThreadSanitizer (and the
// registered DRD harness, proven red pre-fix) reports the pre-fix plain-word
// reads in this exact interleaving. The bounds assertions are a secondary
// net scoped to targets and variants where torn or stale readouts are
// actually producible (weakly-ordered hardware, broken publication
// variants); on the x86 hosts running this suite an aligned float load does
// not tear, so pre-fix they would essentially never fire locally.
//
// Liveness is asserted in two separate places, because the two questions
// are different and only one of them can be answered deterministically:
//  - Part 1 asserts that the readouts are LIVE and PUBLISHED at all, on one
//    thread with no scheduler in the loop. That is what a dead or
//    unpublished readout would break, and it is checked hard.
//  - Part 2's overlap counter asserts that the two threads actually
//    interleaved, which is a property of the SCHEDULER, not of the code
//    under test. It used to be a hard floor (distinct > 100) and it failed
//    at random under sanitizer instrumentation, where thread start-up can
//    cost more than the reader's whole read budget: the reader then spins
//    out its 200000 reads against a generator that has not run yet, the
//    audio thread bursts past the 4096-sample gate in one scheduling slice,
//    and the reader exits having seen one value. Nothing was wrong; the
//    suite went red anyway, which is how people learn to stop reading CI.
//    It is now a bounded WAIT (the reader keeps reading until it has seen
//    the overlap, so the observation is made rather than hoped for) plus a
//    diagnostic if even that does not achieve it. The correctness
//    assertions above it stay hard and unchanged.
DSPARK_TEST(AnalogRandom_concurrent_readout_is_published_and_bounded)
{
    // ---- Part 1: publication liveness, single-threaded and deterministic.
    // getCurrentValue()/getPhase() must track generation. No threads, so
    // this cannot be flaky; it is the assertion that a dead readout breaks.
    {
        auto solo = std::make_unique<AnalogRandom::Generator<float>>(777u);
        solo->prepare(48000.0);
        solo->setNoiseType(AnalogRandom::NoiseType::Pink);
        solo->setRateHz(500.0f);
        solo->setSmoothing(true, 2.0f);
        solo->setRange(-1.0f, 1.0f);

        int distinctSolo = 0;
        int phaseMoves = 0;
        float lastSolo = solo->getCurrentValue();
        float lastPhase = solo->getPhase();
        for (int i = 0; i < 4096; ++i)
        {
            (void)solo->getNextSample();
            const float v = solo->getCurrentValue();
            const float p = solo->getPhase();
            EXPECT_TRUE(std::isfinite(v) && std::abs(v) <= 1.001f);
            EXPECT_TRUE(std::isfinite(p) && p >= 0.0f && p <= 1.0f);
            if (v != lastSolo) { ++distinctSolo; lastSolo = v; }
            if (p != lastPhase) { ++phaseMoves; lastPhase = p; }
        }
        EXPECT_GT(distinctSolo, 100); // the value readout is published
        EXPECT_GT(phaseMoves, 100);   // the phase readout is published
    }

    // ---- Part 2: the concurrent interleaving (the oracle's access pattern).
    auto gen = std::make_unique<AnalogRandom::Generator<float>>(777u);
    gen->prepare(48000.0);
    gen->setNoiseType(AnalogRandom::NoiseType::Pink);
    gen->setRateHz(500.0f);
    gen->setSmoothing(true, 2.0f);
    gen->setRange(-1.0f, 1.0f);

    std::atomic<bool> stop{ false };
    std::atomic<long long> generated{ 0 };

    std::thread audio([&] {
        std::array<float, 64> block{};
        while (!stop.load(std::memory_order_relaxed))
        {
            for (int i = 0; i < 64; ++i) (void)gen->getNextSample();
            gen->getNextBlock(std::span<float>(block.data(), block.size()));
            generated.fetch_add(128, std::memory_order_relaxed);
        }
    });
    std::thread control([&] {
        // 64-bit, and it has to be: this thread lives until the reader below
        // stops, and that is now bounded in WALL TIME (10 s), not in reads.
        // Measured, not predicted: this loop retires 226 M iterations/s built
        // with ASan+UBSan at -O2 and 905 M/s optimised, so a 32-bit counter
        // passes INT_MAX at t = 9.5 s and t = 2.4 s -- inside the deadline,
        // both of them. That is signed overflow, i.e. undefined behaviour, and
        // under -fno-sanitize-recover=all it aborts the whole binary instead
        // of letting this test report its own verdict.
        long long i = 0;
        while (!stop.load(std::memory_order_relaxed))
        {
            gen->setRange((i & 1) ? -0.5f : -1.0f, (i & 1) ? 0.5f : 1.0f);
            gen->setQuantization((i & 2) ? 0.05f : 0.0f);
            if ((i++ & 63) == 0) gen->reseed(static_cast<std::uint64_t>(i) + 5u);
        }
    });

    // 64-bit for the same reason as the control counter above, and here it is
    // the FAILURE path that needs it: a readout stuck on an out-of-range value
    // scores 2 violations per read, this loop retires ~1e9 reads inside the
    // deadline, and an int overflows at 9.3 s -- so the very assertion that
    // exists to report the failure would abort the binary instead of naming
    // it. Measured against a generator whose published words are frozen out of
    // range: as an int it dies on UBSan; as a long long it reports 1.9e9.
    long long violations = 0;
    int distinct = 0;   // safe as an int: it only advances on a published
                        // change, and whichever exit condition is keeping this
                        // loop alive also caps it (at 100, at 4096 or at
                        // 200000 -- see the three of them below).
    float lastV = 0.0f;
    long long reads = 0;
    const int kOverlapTarget = 100;
    // Hard cap: never hang, fail loudly -- but in WALL TIME, not in reads.
    // A read-count cap does not bound how long this loop runs, and worse, it
    // can expire before the other threads have even been scheduled: measured
    // at -O2 under ASan with a 150 ms thread start-up, the reader retires
    // 50 million reads first and then fails `generated > 4095` for a purely
    // scheduling reason (0/20 runs survived that). A deadline cannot be
    // outrun, so the floors below only fire when a thread is genuinely dead.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    // The liveness targets are part of the EXIT condition, not only of the
    // verdict: the reader keeps reading (with the writer still running)
    // until it has actually observed the interleaving, instead of stopping
    // at a fixed budget and hoping the scheduler cooperated.
    while (generated.load(std::memory_order_relaxed) < 4096 || reads < 200000
           || distinct < kOverlapTarget)
    {
        ++reads;
        const float v = gen->getCurrentValue();
        const float p = gen->getPhase();
        // Published value stays inside the widest configured range (the
        // smoother converges within [min, max]; the denormal offset is
        // 1e-18); the published phase is a wrapped accumulator in [0, 1].
        if (!std::isfinite(v) || std::abs(v) > 1.001f) ++violations;
        if (!std::isfinite(p) || p < 0.0f || p > 1.0f) ++violations;
        if (v != lastV) { ++distinct; lastV = v; }

        if ((reads & 0xFFFF) == 0)
        {
            if (std::chrono::steady_clock::now() >= deadline) break;
            std::this_thread::yield(); // never outrun a thread that has
                                       // not been given a core yet
        }
    }

    stop.store(true, std::memory_order_relaxed);
    audio.join();
    control.join();

    EXPECT_EQ(violations, 0);
    EXPECT_GT(generated.load(std::memory_order_relaxed), 4095LL); // real overlap
    // Scheduler observation, reported and not asserted: Part 1 already
    // proved the readouts are published, so a thin interleaving here means
    // this run exercised the concurrent pattern less than usual, not that
    // anything regressed. Failing on it would only teach people to ignore
    // a red suite.
    if (distinct < kOverlapTarget)
        std::cerr << "    NOTE: AnalogRandom concurrent overlap thin this run ("
                  << distinct << " distinct published values in " << reads
                  << " reads); correctness assertions unaffected.\n";
}

// ============================================================================
// Sampler
// ============================================================================

namespace {

constexpr double kSmpFs = 48000.0;
using Smp = Sampler<double>;

std::vector<double> smpTone(double f, double seconds, double amp = 0.5)
{
    std::vector<double> x(static_cast<size_t>(kSmpFs * seconds));
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = amp * std::sin(2.0 * pi<double> * f * static_cast<double>(i) / kSmpFs);
    return x;
}

// Renders `seconds` of mono output after a note-on at sample 0.
std::vector<double> smpPlay(Smp& s, int key, double seconds, int block = 512, double velocity = 1.0)
{
    std::vector<double> y(static_cast<size_t>(kSmpFs * seconds));
    s.noteOn(key, velocity, 0);
    for (size_t p = 0; p < y.size(); p += static_cast<size_t>(block))
    {
        double* ch[1] = { y.data() + p };
        s.processBlock(AudioBufferView<double>(ch, 1, static_cast<int>(std::min<size_t>(block, y.size() - p))));
    }
    return y;
}

// Residual after a least-squares fit of a tone at f over [a, b), in dB
// relative to the tone; `amp` receives the fitted amplitude.
double smpResidualDb(const std::vector<double>& y, size_t a, size_t b, double f, double* amp = nullptr)
{
    double ss = 0, sc = 0, cc = 0, ys = 0, yc = 0;
    for (size_t n = a; n < b; ++n)
    {
        const double s = std::sin(2.0 * pi<double> * f * static_cast<double>(n) / kSmpFs);
        const double c = std::cos(2.0 * pi<double> * f * static_cast<double>(n) / kSmpFs);
        ss += s * s; sc += s * c; cc += c * c; ys += y[n] * s; yc += y[n] * c;
    }
    const double det = ss * cc - sc * sc;
    const double A = (ys * cc - yc * sc) / det, B = (yc * ss - ys * sc) / det;
    double e = 0, sig = 0;
    for (size_t n = a; n < b; ++n)
    {
        const double fit = A * std::sin(2.0 * pi<double> * f * static_cast<double>(n) / kSmpFs)
                         + B * std::cos(2.0 * pi<double> * f * static_cast<double>(n) / kSmpFs);
        e += (y[n] - fit) * (y[n] - fit);
        sig += fit * fit;
    }
    if (amp != nullptr) *amp = std::sqrt(A * A + B * B);
    return 10.0 * std::log10(e / sig);
}

void smpLoad(Smp& s, const std::vector<double>& x, int root, int voices = 8)
{
    s.prepare(AudioSpec{ kSmpFs, 512, 1 }, voices);
    s.setVelocityRange(0.0);
    s.setEnvelope(0.1, 1.0, 1.0, 50.0);
    const double* p = x.data();
    EXPECT_TRUE(s.loadSample(AudioBufferView<const double>(&p, 1, static_cast<int>(x.size())), kSmpFs, root));
}

} // namespace

// Transposition is exact and clean in both directions: the played tone is at
// the equal-tempered frequency with the recording's amplitude, and the
// interpolation leaves less than -110 dB of error (measured -118 to -130 dB
// from -12 to +19 semitones). Notes played down use the gather form, notes
// played up the scatter form.
DSPARK_TEST(Sampler_transposes_exactly_and_cleanly)
{
    const auto x = smpTone(1000.0, 3.0);
    for (const int st : { -12, -5, 1, 7, 19 })
    {
        Smp s;
        smpLoad(s, x, 69);
        const auto y = smpPlay(s, 69 + st, 1.0);
        double amp = 0.0;
        const double r = smpResidualDb(y, 4800, 40000, 1000.0 * std::pow(2.0, st / 12.0), &amp);
        std::cout << "  " << st << " st: THD+N " << r << " dB, amplitude " << amp << "\n";
        EXPECT_LT(r, -110.0);
        EXPECT_NEAR(amp, 0.5, 1e-4);
    }
}

// Played up, whatever the recording holds above the output Nyquist frequency
// is removed before it can fold: an 18 kHz tone an octave up (36 kHz) and a
// 20 kHz tone a fifth up (30 kHz) leave less than -100 dB (measured -110 and
// -115 dB) at 48 kHz.
DSPARK_TEST(Sampler_transposing_up_does_not_alias)
{
    const std::pair<double, int> cases[] = { { 18000.0, 12 }, { 20000.0, 7 }, { 15000.0, 12 } };
    for (const auto& [f0, st] : cases)
    {
        const auto x = smpTone(f0, 1.0);
        Smp s;
        smpLoad(s, x, 60);
        const auto y = smpPlay(s, 60 + st, 0.5);
        double e = 0.0;
        for (size_t i = 4800; i < 20000; ++i) e += y[i] * y[i];
        const double db = 10.0 * std::log10(e / 15200.0 / 0.125);
        std::cout << "  " << f0 << " Hz +" << st << " st: " << db << " dB\n";
        EXPECT_LT(db, -100.0);
    }
}

// A loop of a whole number of periods plays as one continuous tone, untouched
// by the jumps, whether played at its own rate or transposed. A Sustain loop
// lets go at note-off and plays on into what follows the loop.
DSPARK_TEST(Sampler_loops_seamlessly_and_releases_a_sustain_loop)
{
    auto x = smpTone(1000.0, 1.0);
    const double* p = x.data();
    Smp::ZoneSpec z;
    z.audio = AudioBufferView<const double>(&p, 1, static_cast<int>(x.size()));
    z.sampleRate = kSmpFs;
    z.rootKey = 60;
    z.loopMode = Smp::LoopMode::Continuous;
    z.loopStart = 4800;
    z.loopEnd = 9600;   // 100 periods
    for (const int key : { 60, 67, 53 })
    {
        Smp s;
        s.prepare(AudioSpec{ kSmpFs, 512, 1 }, 4);
        s.setVelocityRange(0.0);
        EXPECT_TRUE(s.setZones(std::span<const Smp::ZoneSpec>(&z, 1)));
        const auto y = smpPlay(s, key, 3.0);
        const double r = smpResidualDb(y, 4800, y.size() - 100, 1000.0 * std::pow(2.0, (key - 60) / 12.0));
        std::cout << "  loop at key " << key << ": THD+N " << r << " dB\n";
        EXPECT_LT(r, -110.0);
    }

    // Sustain loop over a 1 kHz head; the recording turns to 3 kHz after it.
    std::vector<double> w(static_cast<size_t>(kSmpFs * 1.0));
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.5 * std::sin(2.0 * pi<double> * (i < 9600 ? 1000.0 : 3000.0) * static_cast<double>(i) / kSmpFs);
    const double* pw = w.data();
    z.audio = AudioBufferView<const double>(&pw, 1, static_cast<int>(w.size()));
    z.loopMode = Smp::LoopMode::Sustain;
    Smp s;
    s.prepare(AudioSpec{ kSmpFs, 512, 1 }, 4);
    s.setVelocityRange(0.0);
    s.setEnvelope(0.1, 1.0, 1.0, 2000.0);
    EXPECT_TRUE(s.setZones(std::span<const Smp::ZoneSpec>(&z, 1)));
    std::vector<double> y(static_cast<size_t>(kSmpFs * 1.5));
    s.noteOn(60, 1.0, 0);
    for (size_t q = 0; q < y.size(); q += 512)
    {
        if (q == 24064) s.noteOff(60, 0);   // ~0.5 s
        double* ch[1] = { y.data() + q };
        s.processBlock(AudioBufferView<double>(ch, 1, static_cast<int>(std::min<size_t>(512, y.size() - q))));
    }
    double held = 0.0, after = 0.0;
    (void)smpResidualDb(y, 12000, 24000, 1000.0, &held);   // looping: 1 kHz
    (void)smpResidualDb(y, 40000, 60000, 3000.0, &after);  // released: the tail's 3 kHz
    std::cout << "  sustain loop: 1 kHz while held " << held << ", 3 kHz after release " << after << "\n";
    EXPECT_GT(held, 0.45);
    EXPECT_GT(after, 0.2);
}

// Zones answer their key and velocity ranges, overlapping zones layer, and
// velocity scales the level by the configured range.
DSPARK_TEST(Sampler_zones_select_by_key_and_velocity_and_layer)
{
    const auto lo = smpTone(500.0, 1.0);
    const auto hi = smpTone(2000.0, 1.0);
    const double* pl = lo.data();
    const double* ph = hi.data();
    std::array<Smp::ZoneSpec, 2> zs;
    zs[0].audio = AudioBufferView<const double>(&pl, 1, static_cast<int>(lo.size()));
    zs[0].sampleRate = kSmpFs; zs[0].rootKey = 60; zs[0].keyLow = 48; zs[0].keyHigh = 72;
    zs[0].velocityHigh = 0.5;
    zs[1] = zs[0];
    zs[1].audio = AudioBufferView<const double>(&ph, 1, static_cast<int>(hi.size()));
    zs[1].velocityLow = 0.5; zs[1].velocityHigh = 1.0;

    bool loaded = true;
    auto render = [&](int key, double vel) {
        Smp s;
        s.prepare(AudioSpec{ kSmpFs, 512, 1 }, 8);
        s.setVelocityRange(20.0);
        loaded = loaded && s.setZones(std::span<const Smp::ZoneSpec>(zs.data(), zs.size()));
        return smpPlay(s, key, 0.5, 512, vel);
    };
    double a500 = 0, a2000 = 0;
    const auto soft = render(60, 0.25);
    (void)smpResidualDb(soft, 4800, 20000, 500.0, &a500);
    (void)smpResidualDb(soft, 4800, 20000, 2000.0, &a2000);
    EXPECT_NEAR(a500, 0.5 * std::pow(10.0, -15.0 / 20.0), 1e-3);   // 20 dB range, velocity 0.25
    EXPECT_LT(a2000, 1e-3);
    const auto loud = render(60, 1.0);
    (void)smpResidualDb(loud, 4800, 20000, 2000.0, &a2000);
    (void)smpResidualDb(loud, 4800, 20000, 500.0, &a500);
    EXPECT_NEAR(a2000, 0.5, 1e-3);
    EXPECT_LT(a500, 1e-3);   // the fit's leakage from the 2 kHz tone
    const auto both = render(60, 0.5);   // both ranges include 0.5: layered
    (void)smpResidualDb(both, 4800, 20000, 500.0, &a500);
    (void)smpResidualDb(both, 4800, 20000, 2000.0, &a2000);
    EXPECT_GT(a500, 0.1);
    EXPECT_GT(a2000, 0.1);
    const auto outside = render(80, 1.0);
    EXPECT_TRUE(loaded);
    double e = 0.0;
    for (const double v : outside) e += v * v;
    EXPECT_EQ(e, 0.0);

    // A centred mono zone is exactly mono, and opposite pans mirror exactly.
    auto stereo = [&](double pan) -> std::array<std::vector<double>, 2> {
        Smp::ZoneSpec z = zs[0];
        z.pan = pan;
        Smp s;
        s.prepare(AudioSpec{ kSmpFs, 512, 2 }, 2);
        loaded = loaded && s.setZones(std::span<const Smp::ZoneSpec>(&z, 1));
        std::array<std::vector<double>, 2> lr { std::vector<double>(512), std::vector<double>(512) };
        double* ch[2] = { lr[0].data(), lr[1].data() };
        s.noteOn(60, 0.25, 0);
        s.processBlock(AudioBufferView<double>(ch, 2, 512));
        return lr;
    };
    const auto centre = stereo(0.0), right = stereo(0.3), left = stereo(-0.3);
    EXPECT_TRUE(loaded);
    EXPECT_GT(std::abs(centre[0][300]), 0.01);
    EXPECT_TRUE(centre[0] == centre[1]);
    EXPECT_TRUE(right[0] == left[1] && right[1] == left[0]);
    EXPECT_FALSE(right[0] == right[1]);
}

// Events land on the sample they name, and the output does not depend on how
// the stream is blocked.
DSPARK_TEST(Sampler_events_are_sample_accurate_at_any_block_size)
{
    const std::vector<double> dc(48000, 0.5);
    auto render = [&](int block) {
        Smp s;
        smpLoad(s, dc, 60);
        s.setEnvelope(0.01, 1.0, 1.0, 5.0);
        std::vector<double> y(9600);
        const int noteAt = 1000, offAt = 5000, bendAt = 3000;
        for (int p = 0; p < 9600; p += block)
        {
            const int len = std::min(block, 9600 - p);
            if (noteAt >= p && noteAt < p + len) s.noteOn(60, 1.0, noteAt - p);
            if (bendAt >= p && bendAt < p + len) s.setPitchBend(2.0, bendAt - p);
            if (offAt >= p && offAt < p + len) s.noteOff(60, offAt - p);
            double* ch[1] = { y.data() + p };
            s.processBlock(AudioBufferView<double>(ch, 1, len));
        }
        return y;
    };
    const auto a = render(512), b = render(37), c = render(9600);
    EXPECT_TRUE(a == b);
    EXPECT_TRUE(a == c);
    EXPECT_EQ(a[999], 0.0);
    EXPECT_GT(std::abs(a[1000]), 0.0);
    EXPECT_GT(std::abs(a[4999]), 0.4);
    EXPECT_LT(std::abs(a[5000 + 480]), 0.01);   // 5 ms release, well past it
}

// With every voice busy a new note steals one, and the stolen voice fades
// out over 3 ms instead of being cut: the output never steps further in one
// sample than the tones themselves do.
DSPARK_TEST(Sampler_steals_voices_without_clicks)
{
    const auto x = smpTone(220.0, 3.0);
    Smp s;
    s.prepare(AudioSpec{ kSmpFs, 64, 1 }, 2);
    s.setVelocityRange(0.0);
    s.setEnvelope(5.0, 1.0, 1.0, 300.0);
    const double* p = x.data();
    EXPECT_TRUE(s.loadSample(AudioBufferView<const double>(&p, 1, static_cast<int>(x.size())), kSmpFs, 60));
    const int n = static_cast<int>(kSmpFs);
    std::vector<double> y(static_cast<size_t>(n));
    int maxVoices = 0;
    for (int q = 0; q < n; q += 64)
    {
        if (q % 2400 == 0) s.noteOn(60 + (q / 2400) % 12, 1.0, 0);
        if (q % 2400 == 1152) s.noteOff(60 + (q / 2400) % 12, 0);
        double* ch[1] = { y.data() + q };
        s.processBlock(AudioBufferView<double>(ch, 1, 64));
        maxVoices = std::max(maxVoices, s.getActiveVoiceCount());
    }
    double maxStep = 0.0;
    for (int i = 1; i < n; ++i) maxStep = std::max(maxStep, std::abs(y[static_cast<size_t>(i)] - y[static_cast<size_t>(i - 1)]));
    // Two voices of a 0.5 tone at up to 440 Hz step at most 2 * 0.5 * 2 pi 440 / fs.
    std::cout << "  max step " << maxStep << ", voices at most " << maxVoices << "\n";
    EXPECT_LT(maxStep, 2.0 * 0.5 * 2.0 * pi<double> * 440.0 / kSmpFs);
    EXPECT_TRUE(maxVoices <= 2 + 2 / 4 + 2);
}

// The pedal holds released keys until it lifts; a bend of +12 semitones
// doubles the frequency of every voice, and a voice started above its root
// and bent below it stays clean.
DSPARK_TEST(Sampler_pedal_and_pitch_bend)
{
    const auto x = smpTone(1000.0, 3.0);
    Smp s;
    smpLoad(s, x, 60);
    std::vector<double> y(static_cast<size_t>(kSmpFs));
    s.noteOn(60, 1.0, 0);
    s.setSustainPedal(true, 0);
    s.noteOff(60, 100);
    for (size_t q = 0; q < y.size(); q += 512)
    {
        if (q == 24064) s.setPitchBend(12.0, 0);
        double* ch[1] = { y.data() + q };
        s.processBlock(AudioBufferView<double>(ch, 1, static_cast<int>(std::min<size_t>(512, y.size() - q))));
    }
    double held = 0.0, bent = 0.0;
    (void)smpResidualDb(y, 10000, 24000, 1000.0, &held);
    const double r = smpResidualDb(y, 30000, 47000, 2000.0, &bent);
    EXPECT_NEAR(held, 0.5, 1e-3);
    EXPECT_NEAR(bent, 0.5, 1e-3);
    EXPECT_LT(r, -100.0);
    s.setSustainPedal(false, 0);
    for (int k = 0; k < 20; ++k)
    {
        double* ch[1] = { y.data() };
        s.processBlock(AudioBufferView<double>(ch, 1, 512));
    }
    EXPECT_EQ(s.getActiveVoiceCount(), 0);

    // Started a fifth up (scatter form), bent an octave down: 1000 * 2^(-5/12).
    Smp t;
    smpLoad(t, x, 60);
    t.setPitchBend(0.0, 0);
    std::vector<double> z(static_cast<size_t>(kSmpFs));
    t.noteOn(67, 1.0, 0);
    for (size_t q = 0; q < z.size(); q += 512)
    {
        if (q == 4608) t.setPitchBend(-12.0, 0);
        double* ch[1] = { z.data() + q };
        t.processBlock(AudioBufferView<double>(ch, 1, static_cast<int>(std::min<size_t>(512, z.size() - q))));
    }
    const double rz = smpResidualDb(z, 10000, 47000, 1000.0 * std::pow(2.0, -5.0 / 12.0));
    std::cout << "  scatter voice bent below its root: THD+N " << rz << " dB\n";
    EXPECT_LT(rz, -100.0);
}

// Zones can be replaced while notes sound: the sounding note finishes on the
// set it started with, new notes use the new set, and nothing blocks.
DSPARK_TEST(Sampler_replaces_zones_while_playing)
{
    const auto a = smpTone(500.0, 2.0);
    const auto b = smpTone(1500.0, 2.0);
    const double* pa = a.data();
    const double* pb = b.data();
    Smp s;
    s.prepare(AudioSpec{ kSmpFs, 512, 1 }, 8);
    s.setVelocityRange(0.0);
    EXPECT_TRUE(s.loadSample(AudioBufferView<const double>(&pa, 1, static_cast<int>(a.size())), kSmpFs, 60));
    std::vector<double> y(static_cast<size_t>(kSmpFs));
    s.noteOn(60, 1.0, 0);
    for (size_t q = 0; q < y.size(); q += 512)
    {
        if (q == 12288)
        {
            EXPECT_TRUE(s.loadSample(AudioBufferView<const double>(&pb, 1, static_cast<int>(b.size())), kSmpFs, 60));
            s.noteOn(72, 1.0, 0);   // on the new set: 3 kHz
        }
        double* ch[1] = { y.data() + q };
        s.processBlock(AudioBufferView<double>(ch, 1, static_cast<int>(std::min<size_t>(512, y.size() - q))));
    }
    double old500 = 0.0, new3k = 0.0;
    (void)smpResidualDb(y, 20000, 47000, 500.0, &old500);
    (void)smpResidualDb(y, 20000, 47000, 3000.0, &new3k);
    EXPECT_NEAR(old500, 0.5, 1e-3);
    EXPECT_NEAR(new3k, 0.5, 1e-3);
    // A second replacement reclaims the drained first set; clearing empties it.
    s.clearZones();
    EXPECT_FALSE(s.setZones(std::span<const Smp::ZoneSpec>()) == false);
    Smp::ZoneSpec bad;
    EXPECT_FALSE(s.setZones(std::span<const Smp::ZoneSpec>(&bad, 1)));   // no audio
}

// ============================================================================
// Band-limited generators: measured alias floors
// ============================================================================
//
// Pitches sit on an exact FFT bin (multiples of fs / 2^17), so every harmonic
// is a single bin and the Blackman-Harris window's own leakage stays out of
// the measurement: the floor read is the generator's, down to about -165 dB.

namespace {

constexpr size_t kFloorFft = 1 << 17;

/** Nearest pitch to `hz` that falls on an exact bin at `fs`. */
double binPitch(double hz, double fs)
{
    const double bin = fs / static_cast<double>(kFloorFft);
    return std::round(hz / bin) * bin;
}

/** Worst inharmonic component below min(20 kHz, fs/2) relative to the
 *  strongest harmonic, in dB, after a 4096-sample warm-up. With totalDb,
 *  also everything that is not a harmonic added up: what a floor of rounding
 *  noise is measured by (its largest component is a draw). */
template <typename Gen>
double inharmonicFloorDb(Gen&& gen, double f0, double fs, double guardHz = 0.0, bool periodicWindow = false,
                         double* totalDb = nullptr)
{
    // The symmetric window leaves the harmonics' own skirts some 165 dB
    // under them; the periodic one, on a pitch that is a whole number of
    // bins, leaves nothing.
    std::vector<double> win(kFloorFft), t(kFloorFft), f(kFloorFft + 2);
    WindowFunctions<double>::blackmanHarris(win.data(), static_cast<int>(kFloorFft), periodicWindow);
    for (int i = 0; i < 4096; ++i) (void)gen();
    for (size_t i = 0; i < kFloorFft; ++i) t[i] = static_cast<double>(gen()) * win[i];
    FFTReal<double> fft(kFloorFft);
    fft.forward(t.data(), f.data());
    const double bin = fs / static_cast<double>(kFloorFft);
    const double guard = std::max(guardHz, 8.0 * bin);
    double top = 0.0, worst = 0.0, all = 0.0;
    for (size_t k = 16; k <= static_cast<size_t>(std::min(20000.0, 0.5 * fs) / bin); ++k)
    {
        const double p = f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1];
        const double h = static_cast<double>(k) * bin / f0;
        if (std::abs(h - std::round(h)) * f0 <= guard)
        {
            top = std::max(top, p);
        }
        else
        {
            worst = std::max(worst, p);
            all += p;
        }
    }
    if (totalDb != nullptr) *totalDb = 10.0 * std::log10((all + 1e-300) / (top + 1e-300));
    return 10.0 * std::log10((worst + 1e-300) / (top + 1e-300));
}

double oscillatorFloorDb(Oscillator<double>::Waveform wf, double hz, double fs,
                         double width = 0.5, double syncRatio = 0.0)
{
    const double f0 = binPitch(hz, fs);
    Oscillator<double> osc;
    osc.prepare(fs);
    osc.setWaveform(wf);
    osc.setPulseWidth(width);
    osc.setFrequency(f0);
    osc.setSyncRatio(syncRatio);
    osc.reset();
    return inharmonicFloorDb([&] { return osc.getNextSample(); }, f0, fs);
}

} // namespace

DSPARK_TEST(Oscillator_minblep_floor_at_both_common_rates)
{
    // The 128-tap Kaiser kernel ends its transition near 23.4 kHz at 44.1 kHz,
    // below fs - 20 kHz, and 2048 sub-sample rows keep the interpolation
    // error under it. The previous 64-tap Blackman-Harris table with 64
    // positions measured -89 dB (14 kHz / 44.1 kHz) and -94 dB (9 kHz /
    // 48 kHz) on this metric; this one -143 to -166 dB.
    using WF = Oscillator<double>::Waveform;
    double worst = -400.0;
    for (double fs : { 44100.0, 48000.0 })
        for (double hz : { 110.0, 440.0, 1000.0, 2500.0, 5000.0, 9000.0, 14000.0 })
        {
            worst = std::max(worst, oscillatorFloorDb(WF::Saw, hz, fs));
            if (hz <= 9000.0)
                worst = std::max(worst, oscillatorFloorDb(WF::Square, hz, fs, 0.25));
        }
    std::cout << "  worst saw/pulse floor " << worst << " dB\n";
    EXPECT_LT(worst, -135.0);
}

DSPARK_TEST(Oscillator_hard_sync_floor_saw_square_triangle)
{
    // The waveforms come from a named array: GCC 13 on arm64 dropped the
    // stores of the braced list {Saw, Square, Triangle} here once another
    // test of this file looped over the braced list {1, 2, 3} (the same
    // bytes), so the helper was handed uninitialized waveforms.
    using WF = Oscillator<double>::Waveform;
    const WF waves[] = { WF::Saw, WF::Square, WF::Triangle };
    double worst = -400.0;
    for (const WF wf : waves)
        for (double hz : { 220.0, 880.0, 2500.0 })
            for (double ratio : { 1.5, 2.7, 4.3 })
                worst = std::max(worst, oscillatorFloorDb(wf, hz, 48000.0, 0.5, ratio));
    std::cout << "  worst synced floor " << worst << " dB\n";
    EXPECT_LT(worst, -130.0);
}

DSPARK_TEST(Oscillator_hard_synced_sine_corrects_jump_and_kink)
{
    // The synced sine changes value AND slope at every reset. With only the
    // step corrected it measured -82 dB (220 Hz x 1.5), -58 dB (880 Hz x 1.5)
    // and -36 dB (2.5 kHz x 4.3); the delayed-reference minBLAMP removes the
    // kink's aliasing. What remains at high slave frequencies comes from the
    // curvature and higher-order discontinuities, bounded here as measured.
    using WF = Oscillator<double>::Waveform;
    const double a = oscillatorFloorDb(WF::Sine, 220.0, 48000.0, 0.5, 1.5);
    const double b = oscillatorFloorDb(WF::Sine, 220.0, 48000.0, 0.5, 2.7);
    const double c = oscillatorFloorDb(WF::Sine, 880.0, 48000.0, 0.5, 1.5);
    const double d = oscillatorFloorDb(WF::Sine, 2500.0, 48000.0, 0.5, 4.3);
    std::cout << "  synced sine " << a << " / " << b << " / " << c << " / " << d << " dB\n";
    EXPECT_LT(a, -150.0);
    EXPECT_LT(b, -110.0);
    EXPECT_LT(c, -105.0);
    EXPECT_LT(d, -42.0);
}

namespace {

/** The hard-synced slave under setSyncAntiAliasing(PolyBLEP) written out
 *  from the kernels'
 *  definitions, the reference the oscillator is held to. A jump J at alpha
 *  of a step adds J (1 - alpha)^2 / 2 to the sample that starts the step and
 *  -J alpha^2 / 2 to the next; a change D of the slope per sample adds
 *  D (1 - alpha)^3 (3 + alpha) / 16 and D alpha^3 (4 - alpha) / 16. The
 *  slave's own edges and corners come in time order, the master's reset
 *  after them; what comes after the reset in its step is dropped. Kind 0 is
 *  the sine, 1 the saw, 2 the symmetric square, 3 the linear triangle; with
 *  corrected false, the uncorrected synced wave. */
struct PolySyncReference
{
    static constexpr double kTwoPi = 6.283185307179586476925;

    int kind = 1;
    double inc = 0.0;
    double slaveInc = 0.0;
    bool corrected = true;
    double master = 0.0;
    double slave = 0.0;
    double carry = 0.0;

    double value(double ph) const
    {
        if (kind == 0) return std::sin(kTwoPi * ph);
        if (kind == 1) return 2.0 * ph - 1.0;
        if (kind == 2) return (ph < 0.5) ? 1.0 : -1.0;
        return (ph < 0.5) ? 4.0 * ph - 1.0 : 3.0 - 4.0 * ph;
    }

    double slope(double ph) const
    {
        if (kind == 0) return kTwoPi * slaveInc * std::cos(kTwoPi * ph);
        if (kind == 3) return (ph < 0.5) ? 4.0 * slaveInc : -4.0 * slaveInc;
        return 0.0;
    }

    double next()
    {
        double now = 0.0;
        double later = 0.0;
        const auto jump = [&](double a, double j) {
            now += 0.5 * j * (1.0 - a) * (1.0 - a);
            later -= 0.5 * j * a * a;
        };
        const auto kink = [&](double a, double d) {
            now += d * (1.0 - a) * (1.0 - a) * (1.0 - a) * (3.0 + a) / 16.0;
            later += d * a * a * a * (4.0 - a) / 16.0;
        };
        const double naive = value(slave);
        const bool wrap = master + inc >= 1.0;
        const double aSync = wrap ? (1.0 - master) / inc : 2.0;
        const double end = slave + slaveInc;
        for (double c : { 0.5, 1.0 })
        {
            if (!(slave < c && c <= end)) continue;
            const double a = (c - slave) / slaveInc;
            if (a > aSync || a > 1.0) continue;
            if (kind == 1 && c == 1.0) jump(a, -2.0);
            if (kind == 2) jump(a, (c == 0.5) ? -2.0 : 2.0);
            if (kind == 3) kink(a, (c == 0.5) ? -8.0 * slaveInc : 8.0 * slaveInc);
        }
        if (wrap)
        {
            double at = slave + aSync * slaveInc;
            at -= std::floor(at);
            jump(aSync, value(0.0) - value(at));
            kink(aSync, slope(0.0) - slope(at));
            master = master + inc - 1.0;
            slave = master / inc * slaveInc;
            slave -= std::floor(slave);
        }
        else
        {
            master += inc;
            slave = (end >= 1.0) ? end - 1.0 : end;
        }
        if (!corrected) return naive;
        const double y = naive + carry + now;
        carry = later;
        return y;
    }
};

/** Sets @p osc up hard-synced under setSyncAntiAliasing(PolyBLEP) for
 *  PolySyncReference's kind (4: the analog triangle, the leaky integral of
 *  the synced square); the free-running waveforms keep the default. */
void setUpPolySync(Oscillator<double>& osc, int kind, double hz, double ratio)
{
    using Osc = Oscillator<double>;
    osc.prepare(48000.0);
    osc.setSyncAntiAliasing(Osc::AntiAliasing::PolyBLEP);
    osc.setWaveform(kind == 0   ? Osc::Waveform::Sine
                    : kind == 1 ? Osc::Waveform::Saw
                    : kind == 2 ? Osc::Waveform::Square
                                : Osc::Waveform::Triangle);
    if (kind == 3) osc.setTriangleShape(Osc::TriangleShape::Linear);
    osc.setFrequency(hz);
    osc.setSyncRatio(ratio);
    osc.reset();
}

} // namespace

DSPARK_TEST(Oscillator_polyblep_hard_sync_takes_the_two_point_kernels)
{
    // Under setSyncAntiAliasing(PolyBLEP) the synced slave is corrected as
    // the free-running waveforms are under PolyBLEP: each jump by the
    // triangular kernel two samples wide, each change of slope by the
    // parabolic one, with no delay. Hard sync had the minBLEP alone (up to
    // ~0.45 away from this). Pitches and ratios on which every phase is
    // exact; the analog
    // triangle is the leaky integral of the corrected square less its DC,
    // compared up to its normalization once its start has died away.
    const char* names[] = { "sine", "saw", "square", "linear triangle", "analog triangle" };
    double worst[5] = {};
    for (int kind = 0; kind < 5; ++kind)
        for (double hz : { 375.0, 562.5, 3750.0 })
            for (double ratio : { 1.5, 2.75, 4.375 })
            {
                Oscillator<double> osc;
                setUpPolySync(osc, kind, hz, ratio);
                PolySyncReference ref;
                ref.kind = (kind == 4) ? 2 : kind;
                ref.inc = hz / 48000.0;
                ref.slaveInc = ref.inc * ratio;
                constexpr int kN = 8192;
                std::vector<double> got(kN), want(kN);
                for (int i = 0; i < kN; ++i) got[static_cast<size_t>(i)] = osc.getNextSample();
                for (int i = 0; i < kN; ++i) want[static_cast<size_t>(i)] = ref.next();
                int from = 0;
                if (kind == 4)
                {
                    const double r = ref.slaveInc / ref.inc;
                    const double f = r - std::floor(r);
                    const double dc = (std::min(f, 0.5) - std::max(f - 0.5, 0.0)) / r;
                    double last = 0.0;
                    for (int i = 0; i < kN; ++i)
                    {
                        last = ref.slaveInc * (want[static_cast<size_t>(i)] - dc) + (1.0 - ref.slaveInc) * last;
                        want[static_cast<size_t>(i)] = last;
                    }
                    from = kN / 2;
                    size_t top = static_cast<size_t>(from);
                    for (size_t i = top; i < static_cast<size_t>(kN); ++i)
                        if (std::abs(want[i]) > std::abs(want[top])) top = i;
                    const double scale = got[top] / want[top];
                    for (size_t i = static_cast<size_t>(from); i < static_cast<size_t>(kN); ++i) want[i] *= scale;
                }
                for (size_t i = static_cast<size_t>(from); i < static_cast<size_t>(kN); ++i)
                    worst[kind] = std::max(worst[kind], std::abs(got[i] - want[i]));
            }
    for (int kind = 0; kind < 5; ++kind)
        std::cout << "  " << names[kind] << ": largest difference from the kernels " << worst[kind] << "\n";
    EXPECT_LT(worst[0], 1e-8);   // the oscillator's sine is a polynomial within 4e-9
    EXPECT_LT(worst[1], 1e-12);
    EXPECT_LT(worst[2], 1e-12);
    EXPECT_LT(worst[3], 1e-12);
    EXPECT_LT(worst[4], 1e-9);
}

DSPARK_TEST(Oscillator_polyblep_hard_sync_stays_within_full_scale)
{
    // The 2-point kernels leave each sample between the values on the two
    // sides of the jump or the corner, so under setSyncAntiAliasing(PolyBLEP)
    // the synced saw, symmetric square and linear triangle stay inside
    // [-1, 1] at any pitch and ratio. Hard sync had the minBLEP alone, whose
    // edges ring to ~1.45 full scale.
    // A named array, not a braced list (see
    // Oscillator_hard_sync_floor_saw_square_triangle).
    const int kinds[] = { 1, 2, 3 };
    double worst = 0.0;
    for (const int kind : kinds)
        for (double hz : { 110.0, 880.0, 3520.0, 7040.0, 12000.0 })
            for (double ratio : { 1.01, 1.5, 2.7, 4.3, 7.9, 15.3 })
            {
                Oscillator<double> osc;
                setUpPolySync(osc, kind, hz, ratio);
                for (int i = 0; i < 12000; ++i) worst = std::max(worst, std::abs(osc.getNextSample()));
            }
    std::cout << "  largest synced peak under PolyBLEP " << worst << "\n";
    EXPECT_LT(worst, 1.0 + 1e-9);
}

DSPARK_TEST(Oscillator_polyblep_hard_sync_floor_beats_the_uncorrected_wave)
{
    // What the 2-point kernels of setSyncAntiAliasing(PolyBLEP) take off the
    // synced wave left uncorrected, on the floor of the other tests (the
    // minBLEP, the default, goes much further: see
    // Oscillator_hard_sync_floor_saw_square_triangle).
    const char* names[] = { "sine", "saw", "square", "linear triangle" };
    const double fs = 48000.0;
    double least = 1e9;
    for (int kind = 0; kind < 4; ++kind)
        for (const auto& [hz, ratio] : { std::pair { 440.0, 1.5 }, std::pair { 440.0, 2.7 },
                                         std::pair { 880.0, 4.3 }, std::pair { 2500.0, 2.7 } })
        {
            const double f0 = binPitch(hz, fs);
            Oscillator<double> osc;
            setUpPolySync(osc, kind, f0, ratio);
            const double poly = inharmonicFloorDb([&] { return osc.getNextSample(); }, f0, fs);
            PolySyncReference ref;
            ref.kind = kind;
            ref.inc = f0 / fs;
            ref.slaveInc = std::min(ref.inc * ratio, 0.5);
            ref.corrected = false;
            const double naive = inharmonicFloorDb([&] { return ref.next(); }, f0, fs);
            std::cout << "  " << names[kind] << " " << hz << " Hz x" << ratio << ": uncorrected " << naive
                      << " dB, PolyBLEP " << poly << " dB\n";
            least = std::min(least, naive - poly);
        }
    std::cout << "  least gain " << least << " dB\n";
    EXPECT_GT(least, 10.0);
}

DSPARK_TEST(MinBlepTable_delayed_ramp_settles_and_matches_the_integral)
{
    // The delayed-reference ramp correction must vanish at the kernel's end
    // (it is truncated there) and equal the integral of the step residual
    // plus dcDelay, plus the analytic early term t - dcDelay before dcDelay.
    using Tab = MinBlepTable<double>;
    const auto& tab = Tab::instance();
    std::array<double, Tab::kTaps> ring {};
    tab.addDelayedRamp(ring.data(), 0, 1.0, 0.0);
    EXPECT_NEAR(ring[Tab::kTaps - 1], 0.0, 1e-7);
    double integral = 0.0, prev = tab.residual(0.0);
    const double dt = 1.0 / 4096.0;
    for (int j = 0; j < 8; ++j)
    {
        if (j > 0)
            for (int k = 1; k <= 4096; ++k)
            {
                const double r = tab.residual(static_cast<double>(j - 1) + k * dt);
                integral += 0.5 * (prev + r) * dt;
                prev = r;
            }
        const double t = static_cast<double>(j);
        const double early = (t < tab.dcDelay()) ? t - tab.dcDelay() : 0.0;
        EXPECT_NEAR(ring[static_cast<size_t>(j)], integral + tab.dcDelay() + early, 1e-5);
    }
}

DSPARK_TEST(Oscillator_pulse_width_spectrum_follows_the_fourier_series)
{
    // A pulse of width w has harmonics |sin(pi n w)| / n. Bin-centred pitch,
    // so each harmonic is one bin; the levels relative to the fundamental
    // must match the series (the window gain cancels in the ratio).
    const double fs = 48000.0, f0 = binPitch(750.0, fs);
    for (double w : { 0.1, 0.25, 0.4 })
    {
        Oscillator<double> osc;
        osc.prepare(fs);
        osc.setWaveform(Oscillator<double>::Waveform::Square);
        osc.setPulseWidth(w);
        osc.setFrequency(f0);
        osc.reset();
        std::vector<double> win(kFloorFft), t(kFloorFft), f(kFloorFft + 2);
        WindowFunctions<double>::blackmanHarris(win.data(), static_cast<int>(kFloorFft), false);
        double dc = 0.0;
        for (size_t i = 0; i < kFloorFft; ++i)
        {
            const double v = osc.getNextSample();
            dc += v;
            t[i] = v * win[i];
        }
        FFTReal<double> fft(kFloorFft);
        fft.forward(t.data(), f.data());
        auto mag = [&](int n) {
            const auto k = static_cast<size_t>(std::llround(n * f0 / (fs / kFloorFft)));
            return std::hypot(f[2 * k], f[2 * k + 1]);
        };
        const double ref = std::abs(std::sin(pi<double> * w));
        double worst = 0.0;
        for (int n = 2; n <= 12; ++n)
        {
            const double want = std::abs(std::sin(pi<double> * n * w)) / n / ref;
            if (want < 1e-3) continue;
            worst = std::max(worst, std::abs(20.0 * std::log10(mag(n) / mag(1) / want)));
        }
        EXPECT_LT(worst, 0.01);
        EXPECT_NEAR(dc / static_cast<double>(kFloorFft), 0.0, 1e-4);   // AC-coupled
    }
}

DSPARK_TEST(Oscillator_pulse_width_alias_floor)
{
    using WF = Oscillator<double>::Waveform;
    double worst = -400.0;
    for (double w : { 0.1, 0.25, 0.75, 0.9 })
        for (double hz : { 750.0, 3000.0, 9000.0 })
            worst = std::max(worst, oscillatorFloorDb(WF::Square, hz, 48000.0, w));
    const double synced = oscillatorFloorDb(WF::Square, 880.0, 48000.0, 0.2, 2.7);
    std::cout << "  worst pulse floor " << worst << " dB, synced pulse " << synced << " dB\n";
    EXPECT_LT(worst, -125.0);
    EXPECT_LT(synced, -125.0);
}

DSPARK_TEST(Oscillator_narrow_pulse_with_both_edges_in_one_interval_is_bounded)
{
    // At 12 kHz a 2% pulse puts its rising and falling edges inside one
    // sample interval: both are corrected, the output stays finite and small.
    for (double w : { 0.02, 0.98 })
    {
        Oscillator<double> osc;
        osc.prepare(48000.0);
        osc.setWaveform(Oscillator<double>::Waveform::Square);
        osc.setPulseWidth(w);
        osc.setFrequency(12000.0);
        osc.reset();
        double peak = 0.0;
        bool finite = true;
        for (int i = 0; i < 48000; ++i)
        {
            const double v = osc.getNextSample();
            finite = finite && std::isfinite(v);
            peak = std::max(peak, std::abs(v));
        }
        EXPECT_TRUE(finite);
        EXPECT_LT(peak, 0.2);
    }
}

DSPARK_TEST(Oscillator_pulse_width_modulated_every_sample_stays_band_limited)
{
    // A width change that moves the falling edge across the current phase is
    // itself a band-limited edge: a 3 Hz, +-0.2 PWM at 2.95 kHz keeps its
    // inharmonic floor (outside the modulation sidebands) low.
    const double fs = 48000.0, f0 = binPitch(2950.0, fs);
    Oscillator<double> osc;
    osc.prepare(fs);
    osc.setWaveform(Oscillator<double>::Waveform::Square);
    osc.setFrequency(f0);
    osc.reset();
    long n = 0;
    const double floorDb = inharmonicFloorDb([&] {
        osc.setPulseWidth(0.5 + 0.2 * std::sin(2.0 * pi<double> * 3.0 * static_cast<double>(n++) / fs));
        return osc.getNextSample();
    }, f0, fs, 120.0);
    std::cout << "  modulated pulse floor " << floorDb << " dB\n";
    EXPECT_LT(floorDb, -95.0);
}

DSPARK_TEST(Oscillator_float_phase_keeps_slow_rates_exact)
{
    // The phase runs in double whatever T: a float accumulator rounds every
    // step to the ulp of the phase, which detunes slow LFO rates. Count the
    // cycles of a 0.37 Hz float saw over 200 s through its wraps.
    Oscillator<float> osc;
    osc.prepare(48000.0);
    osc.setWaveform(Oscillator<float>::Waveform::Saw);
    osc.setAntiAliasing(Oscillator<float>::AntiAliasing::PolyBLEP);
    osc.setFrequency(0.37f);
    osc.reset();
    int wraps = 0;
    float prev = osc.getNextSample();
    long firstWrap = -1, lastWrap = -1;
    for (long i = 1; i < 48000L * 200; ++i)
    {
        const float v = osc.getNextSample();
        if (v < prev - 1.0f)
        {
            if (firstWrap < 0) firstWrap = i;
            lastWrap = i;
            ++wraps;
        }
        prev = v;
    }
    const double period = static_cast<double>(lastWrap - firstWrap) / (wraps - 1);
    const double expected = 48000.0 / static_cast<double>(0.37f);
    std::cout << "  0.37 Hz float saw period error " << (period / expected - 1.0) << "\n";
    EXPECT_NEAR(period / expected, 1.0, 2e-6);
}

// The PolyBLEP residual just before an edge is the square of d, the place of
// the sample after the edge over the increment: the quotient that sample
// divides for its own residual, so that one division serves the two samples
// of an edge. Every sample before a wrap of a double saw must be 2 p - 1 - d^2
// exactly, d = (p - (1 - inc)) / inc, at pitches from the lowest to Nyquist;
// and d must be the next sample's phase over the increment, bit for bit. On
// Apple's cores (DSPARK_OSC_SHARED_QUOTIENT off) the residual keeps the
// sample's own place t = (p - 1) / inc: t * t + t + t + 1, the square fused.
DSPARK_TEST(Oscillator_PolyBLEP_residual_before_an_edge_shares_the_quotient_after_it)
{
    long checked = 0, bad = 0;
    for (const double rate : { 48000.0, 44100.0 })
        for (const double f : { 27.5, 440.0, 1234.5678, 5274.0, 9600.0, 14080.0, 19000.0, 23990.0 })
        {
            Oscillator<double> osc;
            osc.prepare(rate);
            osc.setWaveform(Oscillator<double>::Waveform::Saw);
            osc.setAntiAliasing(Oscillator<double>::AntiAliasing::PolyBLEP);
            osc.setFrequency(f);
            osc.reset();
            osc.setPhase(0.123456789);
            double inc = 0.0;
            for (int i = 0; i < 20000; ++i)
            {
                const double p = osc.getPhase();
                const double y = osc.getNextSample();
                const double next = osc.getPhase();
                if (inc == 0.0)
                {
                    inc = next - p;
                    if (inc < 0.0) inc += 1.0;
                }
                if (p > 1.0 - inc)
                {
#if DSPARK_OSC_SHARED_QUOTIENT
                    const double d = (p - (1.0 - inc)) / inc;
                    // Held apart so that no compiler fuses the square into
                    // the difference.
                    volatile double square = d * d;
                    const double residual = square;
                    const bool shared = d == next / inc;
#else
                    const double t = (p - 1.0) / inc;
                    const double residual = (std::fma(t, t, t) + t) + 1.0;
                    const bool shared = true;
#endif
                    const double expected = 2.0 * p - 1.0 - residual;
                    ++checked;
                    if (std::bit_cast<std::uint64_t>(y) != std::bit_cast<std::uint64_t>(expected) || !shared) ++bad;
                }
            }
        }
    std::cout << "  samples before an edge checked: " << checked << ", off the shared quotient: " << bad << "\n";
    EXPECT_GT(checked, 10000L);
    EXPECT_EQ(bad, 0L);
}

DSPARK_TEST(Oscillator_phase_accumulator_is_exact)
{
    // The phase and its increment lie on a grid of 2^-52 of a cycle, where
    // every addition and wrap is exact: after any number of samples the phase
    // is the increment times that number, modulo one cycle, with no rounding
    // at all. An accumulator on arbitrary doubles drifted by about 1e-13 of a
    // cycle over these runs.
    constexpr double kGrid = 4503599627370496.0;   // 2^52
    constexpr std::uint64_t kMask = (std::uint64_t { 1 } << 52) - 1;
    for (const double f : { 440.0, 0.37, 1234.5678, 9999.99, 23999.0 })
    {
        Oscillator<double> osc;
        osc.prepare(48000.0);
        osc.setWaveform(Oscillator<double>::Waveform::Saw);
        osc.setAntiAliasing(Oscillator<double>::AntiAliasing::PolyBLEP);
        osc.setFrequency(f);
        osc.reset();
        const auto step = static_cast<std::uint64_t>(std::min(f * (1.0 / 48000.0), 0.5) * kGrid + 0.5);
        std::uint64_t units = 0;
        std::vector<double> block(977);
        for (int pass = 0; pass < 300; ++pass)
        {
            // Sample by sample and in blocks, alternately.
            if (pass % 2 == 0)
                for (size_t i = 0; i < block.size(); ++i) (void) osc.getNextSample();
            else
                osc.processBlock(block.data(), block.size());
            units = (units + step * block.size()) & kMask;
            EXPECT_EQ(osc.getPhase(), static_cast<double>(units) / kGrid);
        }
    }
}

namespace {

// Bits of a sample, so that equality tells +0 from -0 and compares NaNs.
template <typename T>
[[nodiscard]] std::uint64_t sampleBits(T v) noexcept
{
    if constexpr (sizeof(T) == sizeof(std::uint32_t))
        return std::bit_cast<std::uint32_t>(v);
    else
        return std::bit_cast<std::uint64_t>(v);
}

// Renders the same stream twice, one oscillator sample by sample and one
// through processBlock() in blocks of varying length, with the same parameter
// changes between blocks, and counts the samples that differ in any bit.
template <typename T>
[[nodiscard]] long oscillatorBlockMismatches(typename Oscillator<T>::Waveform wave,
                                             typename Oscillator<T>::AntiAliasing mode,
                                             double sampleRate, double frequency, double width,
                                             double syncRatio, bool modulate,
                                             typename Oscillator<T>::TriangleShape shape = Oscillator<T>::TriangleShape::Analog)
{
    Oscillator<T> single, blocked;
    for (auto* o : { &single, &blocked })
    {
        o->prepare(sampleRate);
        o->setWaveform(wave);
        o->setTriangleShape(shape);
        o->setAntiAliasing(mode);
        o->setPulseWidth(static_cast<T>(width));
        o->setFrequency(static_cast<T>(frequency));
        o->setSyncRatio(static_cast<T>(syncRatio));
        o->reset();
    }
    // Short and long blocks; below 1 Hz a stretch between discontinuities
    // outlasts the longest one processBlock() writes at once.
    static constexpr int kLengths[] = { 1, 2, 3, 5, 8, 16, 17, 64, 129, 300, 4, 1000, 7, 31, 32, 33, 9000 };
    std::vector<T> a, b;
    long bad = 0;
    int step = 0;
    for (int round = 0; round < 2; ++round)
        for (const int n : kLengths)
        {
            if (n > 1000 && frequency >= 1.0) continue;
            if (modulate)
            {
                // A new pitch, width or phase before some of the blocks.
                ++step;
                const auto f = static_cast<T>(frequency * (1.0 + 0.3 * std::sin(0.7 * step)));
                const auto w = static_cast<T>(std::clamp(width + 0.2 * std::sin(1.3 * step), 0.02, 0.98));
                for (auto* o : { &single, &blocked })
                {
                    if (step % 3 == 0) o->setFrequency(f);
                    if (step % 4 == 1) o->setPulseWidth(w);
                    if (step % 11 == 5) o->setPhase(static_cast<T>(0.37));
                }
            }
            a.assign(static_cast<size_t>(n), T(0));
            b.assign(static_cast<size_t>(n), T(0));
            for (auto& v : a) v = single.getNextSample();
            blocked.processBlock(b.data(), b.size());
            for (size_t i = 0; i < a.size(); ++i)
                if (sampleBits(a[i]) != sampleBits(b[i])) ++bad;
            // The state too: the next single sample of each agrees.
            if (sampleBits(single.getNextSample()) != sampleBits(blocked.getNextSample())) ++bad;
            if (sampleBits(single.getPhase()) != sampleBits(blocked.getPhase())) ++bad;
        }
    if (bad != 0)
        std::cout << "  block differs: wave " << static_cast<int>(wave) << " mode " << static_cast<int>(mode)
                  << " rate " << sampleRate << " f " << frequency << " width " << width << " sync " << syncRatio
                  << " modulated " << modulate << " shape " << static_cast<int>(shape) << " bytes " << sizeof(T)
                  << ": " << bad << "\n";
    return bad;
}

template <typename T>
[[nodiscard]] long oscillatorBlockMismatchesOverTheRange()
{
    using WF = typename Oscillator<T>::Waveform;
    using AA = typename Oscillator<T>::AntiAliasing;
    using TS = typename Oscillator<T>::TriangleShape;
    long bad = 0;
    for (const WF wave : { WF::Sine, WF::Saw, WF::Square, WF::Triangle })
        for (const AA mode : { AA::MinBLEP, AA::PolyBLEP })
            for (const double rate : { 48000.0, 44100.0 })
                for (const double f : { 0.0, 1e-6, 0.37, 27.5, 440.0, 1234.5678, 2600.0, 5000.0, 7000.0, 9600.0, 11000.0,
                                        19000.0, 23990.0 })
                    for (const double width : { 0.5, 0.07, 0.93 })
                    {
                        if (width != 0.5 && wave != WF::Square) continue;
                        bad += oscillatorBlockMismatches<T>(wave, mode, rate, f, width, 0.0, false);
                        bad += oscillatorBlockMismatches<T>(wave, mode, rate, f, width, 0.0, true);
                        if (wave == WF::Triangle)
                        {
                            bad += oscillatorBlockMismatches<T>(wave, mode, rate, f, width, 0.0, false, TS::Linear);
                            bad += oscillatorBlockMismatches<T>(wave, mode, rate, f, width, 0.0, true, TS::Linear);
                        }
                    }
    // Hard sync runs a loop of its own for each waveform inside processBlock()
    // (see Oscillator_hard_sync_blocks_match_getNextSample_bit_for_bit for
    // its range).
    for (const WF wave : { WF::Sine, WF::Saw, WF::Square, WF::Triangle })
        bad += oscillatorBlockMismatches<T>(wave, AA::MinBLEP, 48000.0, 330.0, 0.3, 2.7, true);
    bad += oscillatorBlockMismatches<T>(WF::Triangle, AA::MinBLEP, 48000.0, 330.0, 0.3, 2.7, true, TS::Linear);
    return bad;
}

} // namespace

// processBlock() writes the stretches between discontinuities in closed form
// with vector kernels; it must return what getNextSample() returns, bit for
// bit, for every waveform, correction, pitch (0 Hz to Nyquist), pulse width
// and block length, with parameters changing between blocks, on both kernel
// sets (each compared with its own per-sample path).
DSPARK_TEST(Oscillator_processBlock_matches_getNextSample_bit_for_bit)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        EXPECT_EQ(oscillatorBlockMismatchesOverTheRange<float>(), 0L);
        EXPECT_EQ(oscillatorBlockMismatchesOverTheRange<double>(), 0L);
    }
    simd::setRuntimeDispatch(dispatch);
}

namespace {

// Mismatches of processBlock() against getNextSample() for the PolyBLEP
// waveform `wave` (pulse width `width`) at increments k / 200 of a cycle
// (k = 1 .. 70), in blocks of `block` samples, the pitch steady or moved a
// little before every block.
template <typename T>
[[nodiscard]] long polyWayMismatches(typename Oscillator<T>::Waveform wave, double width, int block, bool moved,
                                     typename Oscillator<T>::TriangleShape shape = Oscillator<T>::TriangleShape::Analog)
{
    using Osc = Oscillator<T>;
    long bad = 0;
    std::vector<T> a(static_cast<size_t>(block)), b(static_cast<size_t>(block));
    for (int k = 1; k <= 70; ++k)
    {
        const double f = 48000.0 * k / 200.0;
        Osc single, blocked;
        for (Osc* o : { &single, &blocked })
        {
            o->prepare(48000.0);
            o->setWaveform(wave);
            o->setTriangleShape(shape);
            o->setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
            o->setPulseWidth(static_cast<T>(width));
            o->setFrequency(static_cast<T>(f));
            o->reset();
        }
        for (int j = 0; j < 1024 / block + 2; ++j)
        {
            if (moved)
            {
                const auto g = static_cast<T>(f * (1.0 + 0.0005 * (j % 16)));
                single.setFrequency(g);
                blocked.setFrequency(g);
            }
            for (auto& v : a) v = single.getNextSample();
            blocked.processBlock(b.data(), b.size());
            for (size_t i = 0; i < a.size(); ++i)
                if (sampleBits(a[i]) != sampleBits(b[i])) ++bad;
            if (sampleBits(single.getPhase()) != sampleBits(blocked.getPhase())) ++bad;
        }
    }
    return bad;
}

} // namespace

// processBlock() takes one of several ways for a PolyBLEP block (its own
// loop, stretches between the edges' windows, the per-sample formula on the
// phase in units, the vector kernels), chosen from bounds on the increment
// and the block's length. Every way gives what getNextSample() gives, bit for
// bit: the increment swept in steps of 1/200 of a cycle across all the
// bounds, in blocks of 16, 64 and 512, with the pitch steady and moved before
// every block, on both kernel sets.
DSPARK_TEST(Oscillator_PolyBLEP_blocks_match_samples_across_every_way_bound)
{
    using WF = Oscillator<float>::Waveform;
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        for (const int block : { 16, 64, 512 })
            for (const bool moved : { false, true })
            {
                bad += polyWayMismatches<float>(WF::Saw, 0.5, block, moved);
                bad += polyWayMismatches<float>(WF::Square, 0.5, block, moved);
                bad += polyWayMismatches<float>(WF::Square, 0.1, block, moved);
                bad += polyWayMismatches<float>(WF::Triangle, 0.5, block, moved);
                bad += polyWayMismatches<float>(WF::Triangle, 0.5, block, moved, Oscillator<float>::TriangleShape::Linear);
                bad += polyWayMismatches<double>(Oscillator<double>::Waveform::Triangle, 0.5, block, moved,
                                                 Oscillator<double>::TriangleShape::Linear);
                bad += polyWayMismatches<double>(Oscillator<double>::Waveform::Square, 0.1, block, moved);
            }
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

namespace {

// Mismatches of processBlock() with a frequency for each sample against
// setFrequency() and getNextSample() sample by sample, for one setting: a
// vibrato that glides, now and then a frequency below zero, above Nyquist or
// not a number, and a long steady block (where the sum of harmonics may take
// over within the block); blocks of several lengths.
template <typename T>
[[nodiscard]] long movingPitchMismatches(typename Oscillator<T>::Waveform wave,
                                         typename Oscillator<T>::AntiAliasing mode, double rate, double base,
                                         double width, double syncRatio,
                                         typename Oscillator<T>::TriangleShape shape = Oscillator<T>::TriangleShape::Analog)
{
    using Osc = Oscillator<T>;
    Osc single, blocked;
    for (Osc* o : { &single, &blocked })
    {
        o->prepare(rate);
        o->setWaveform(wave);
        o->setTriangleShape(shape);
        o->setAntiAliasing(mode);
        o->setPulseWidth(static_cast<T>(width));
        o->setFrequency(static_cast<T>(base));
        o->setSyncRatio(static_cast<T>(syncRatio));
        o->reset();
    }
    static constexpr int kLengths[] = { 1, 7, 16, 64, 300, 16, 5000, 31, 512 };
    std::vector<T> a, b, hz;
    long bad = 0;
    int step = 0;
    for (const int n : kLengths)
    {
        const auto size = static_cast<size_t>(n);
        a.assign(size, T(0));
        b.assign(size, T(0));
        hz.assign(size, T(0));
        for (size_t j = 0; j < size; ++j, ++step)
        {
            double f = base * (1.0 + 0.01 * std::sin(0.05 * step)) * (1.0 + 0.0001 * step);
            if (n == 5000)
            {
                hz[j] = static_cast<T>(base);
                continue;
            }
            if (step % 97 == 13) f = -5.0;
            if (step % 89 == 7) f = rate;
            hz[j] = (step % 101 == 3) ? std::numeric_limits<T>::quiet_NaN() : static_cast<T>(f);
        }
        for (size_t j = 0; j < size; ++j)
        {
            single.setFrequency(hz[j]);
            a[j] = single.getNextSample();
        }
        blocked.processBlock(b.data(), b.size(), hz.data());
        for (size_t j = 0; j < size; ++j)
            if (sampleBits(a[j]) != sampleBits(b[j])) ++bad;
        if (sampleBits(single.getPhase()) != sampleBits(blocked.getPhase())) ++bad;
        if (sampleBits(single.getFrequency()) != sampleBits(blocked.getFrequency())) ++bad;
        if (sampleBits(single.getNextSample()) != sampleBits(blocked.getNextSample())) ++bad;
    }
    if (bad != 0)
        std::cout << "  moving pitch differs: wave " << static_cast<int>(wave) << " mode " << static_cast<int>(mode)
                  << " rate " << rate << " f " << base << " width " << width << " sync " << syncRatio << " shape "
                  << static_cast<int>(shape) << " bytes " << sizeof(T) << ": " << bad << "\n";
    return bad;
}

template <typename T>
[[nodiscard]] long movingPitchMismatchesOverTheRange()
{
    using WF = typename Oscillator<T>::Waveform;
    using AA = typename Oscillator<T>::AntiAliasing;
    long bad = 0;
    for (const WF wave : { WF::Sine, WF::Saw, WF::Square, WF::Triangle })
        for (const AA mode : { AA::MinBLEP, AA::PolyBLEP })
            for (const double rate : { 48000.0, 44100.0 })
                for (const double f : { 27.5, 440.0, 1234.5678, 5000.0, 11000.0, 19000.0 })
                    for (const double width : { 0.5, 0.1 })
                    {
                        if (width != 0.5 && wave != WF::Square) continue;
                        bad += movingPitchMismatches<T>(wave, mode, rate, f, width, 0.0);
                        if (rate == 48000.0) bad += movingPitchMismatches<T>(wave, mode, rate, f, width, 2.7);
                        if (wave != WF::Triangle) continue;
                        bad += movingPitchMismatches<T>(wave, mode, rate, f, width, 0.0, Oscillator<T>::TriangleShape::Linear);
                        if (rate == 48000.0)
                            bad += movingPitchMismatches<T>(wave, mode, rate, f, width, 2.7, Oscillator<T>::TriangleShape::Linear);
                    }
    return bad;
}

} // namespace

// processBlock() with a frequency for each sample (a pitch that moves within
// the block) must give what setFrequency() and getNextSample() give sample by
// sample, bit for bit, and leave the same state: every waveform, correction,
// pulse width, with and without hard sync, frequencies out of range or not a
// number, on both kernel sets.
DSPARK_TEST(Oscillator_processBlock_with_frequencies_matches_setFrequency_and_getNextSample)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        bad += movingPitchMismatchesOverTheRange<float>();
        bad += movingPitchMismatchesOverTheRange<double>();
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

namespace {

// Mismatches of processBlock() with frequencies against setFrequency() and
// getNextSample() for a waveform whose pitch moves and stays in range, so
// that whole pieces of the block take their increments several at a time: a
// deep vibrato (the triangle's normalization crosses many cells of its
// lattice), a shallow one (it crosses few), a glide over two octaves either way (the
// PolyBLEP triangle's integrator crosses between its one- and two-sample
// recursions both ways) and a held note that turns into a vibrato (the
// minBLEP waveforms reach the sum of harmonics inside a block and leave it);
// blocks of several lengths, twice over.
template <typename T>
[[nodiscard]] long steadyRangeMovingMismatches(typename Oscillator<T>::Waveform wave,
                                               typename Oscillator<T>::AntiAliasing mode, double base, double width,
                                               int shape)
{
    using Osc = Oscillator<T>;
    Osc single, blocked;
    for (Osc* o : { &single, &blocked })
    {
        o->prepare(48000.0);
        o->setWaveform(wave);
        o->setAntiAliasing(mode);
        o->setPulseWidth(static_cast<T>(width));
        o->setFrequency(static_cast<T>(base));
        o->reset();
    }
    static constexpr int kLengths[] = { 16, 64, 512, 3, 100, 16, 1000, 64, 2048 };
    std::vector<T> a, b, hz;
    long bad = 0;
    int step = 0;
    for (int pass = 0; pass < 2 * static_cast<int>(std::size(kLengths)); ++pass)
    {
        const int n = kLengths[static_cast<size_t>(pass) % std::size(kLengths)];
        const auto size = static_cast<size_t>(n);
        a.assign(size, T(0));
        b.assign(size, T(0));
        hz.assign(size, T(0));
        for (size_t j = 0; j < size; ++j, ++step)
        {
            double f = base * std::exp2(2.0 * std::sin(0.004 * step));
            if (shape == 0) f = base * (1.0 + 0.03 * std::sin(0.01 * step));
            if (shape == 1) f = base * (1.0 + 0.0004 * std::sin(0.02 * step));
            if (shape == 3) f = (step < 5000) ? base : base * (1.0 + 0.03 * std::sin(0.01 * (step - 5000)));
            hz[j] = static_cast<T>(f);
        }
        for (size_t j = 0; j < size; ++j)
        {
            single.setFrequency(hz[j]);
            a[j] = single.getNextSample();
        }
        blocked.processBlock(b.data(), b.size(), hz.data());
        for (size_t j = 0; j < size; ++j)
            if (sampleBits(a[j]) != sampleBits(b[j])) ++bad;
        if (sampleBits(single.getPhase()) != sampleBits(blocked.getPhase())) ++bad;
        if (sampleBits(single.getFrequency()) != sampleBits(blocked.getFrequency())) ++bad;
        if (sampleBits(single.getNextSample()) != sampleBits(blocked.getNextSample())) ++bad;
    }
    if (bad != 0)
        std::cout << "  moving pitch in range differs: wave " << static_cast<int>(wave) << " mode "
                  << static_cast<int>(mode) << " f " << base << " width " << width << " shape " << shape << " bytes "
                  << sizeof(T) << ": " << bad << "\n";
    return bad;
}

template <typename T>
[[nodiscard]] long steadyRangeMovingMismatchesOverTheRange()
{
    using WF = typename Oscillator<T>::Waveform;
    using AA = typename Oscillator<T>::AntiAliasing;
    long bad = 0;
    for (const AA mode : { AA::PolyBLEP, AA::MinBLEP })
        for (const WF wave : { WF::Sine, WF::Saw, WF::Square, WF::Triangle })
            for (const double f : { 27.5, 440.0, 1234.5678, 1500.0, 5000.0, 11000.0, 19000.0 })
                for (const double width : { 0.5, 0.1 })
                    for (const int shape : { 0, 1, 2, 3 })
                    {
                        if (width != 0.5 && wave != WF::Square) continue;
                        if (mode == AA::MinBLEP && wave == WF::Sine) continue;
                        bad += steadyRangeMovingMismatches<T>(wave, mode, f, width, shape);
                    }
    return bad;
}

} // namespace

// The same for a pitch that moves and stays in range, as a vibrato or a
// glide played on a synthesizer has it: there processBlock() takes the
// increments of whole pieces several at a time and finds the edges on them
// in integers, which a block with a frequency out of range now and then
// mostly leaves to the per-sample steps. Both corrections: the minBLEP
// waveforms write the samples between two discontinuities over the
// corrections pending in their store.
DSPARK_TEST(Oscillator_processBlock_with_frequencies_in_range_matches_the_per_sample_path)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        bad += steadyRangeMovingMismatchesOverTheRange<float>();
        bad += steadyRangeMovingMismatchesOverTheRange<double>();
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

namespace {

// Mismatches of processBlock() with frequencies against setFrequency() and
// getNextSample() when the settings change between blocks (the pulse's
// width, the waveform, the sample rate, an oscillator never prepared): the
// block kernels must read the width, the waveform and the sample rate as
// they are at each block. The frequencies cross the pitch at which the
// pulse's two edges come within two increments of each other, run up to the
// Nyquist frequency and down to the least increment with residuals, and now
// and then leave the range (not a number, negative, far above it).
template <typename T>
[[nodiscard]] long settingChangeMovingMismatches(bool prepared)
{
    using Osc = Oscillator<T>;
    using WF = typename Osc::Waveform;
    using AA = typename Osc::AntiAliasing;
    Osc single, blocked;
    for (Osc* o : { &single, &blocked })
    {
        if (prepared) o->prepare(48000.0);
        o->setAntiAliasing(AA::PolyBLEP);
        o->setWaveform(WF::Square);
        o->setFrequency(T(440));
        o->reset();
    }
    double rate = 48000.0;
    double width = 0.5;
    std::vector<T> a, b, hz;
    long bad = 0;
    int step = 0;
    // shape 0: a sweep from lo to hi; 1: a vibrato of `depth` around lo;
    // 2: the vibrato with frequencies out of range and at the range's ends.
    const auto play = [&](int n, double lo, double hi, double depth, int shape) {
        const auto size = static_cast<size_t>(n);
        a.assign(size, T(0));
        b.assign(size, T(0));
        hz.assign(size, T(0));
        for (size_t j = 0; j < size; ++j, ++step)
        {
            double f = lo * (1.0 + depth * std::sin(0.013 * step));
            if (shape == 0) f = lo + (hi - lo) * static_cast<double>(j) / static_cast<double>(size);
            if (shape == 2)
            {
                if (j % 97 == 5) f = std::numeric_limits<double>::quiet_NaN();
                if (j % 89 == 7) f = rate * 0.5;
                if (j % 83 == 11) f = 4e-6;
                if (j % 81 == 12) f = 6e-6;
                if (j % 79 == 13) f = -3.0;
                if (j % 71 == 17) f = 1e9;
            }
            hz[j] = static_cast<T>(f);
        }
        for (size_t j = 0; j < size; ++j)
        {
            single.setFrequency(hz[j]);
            a[j] = single.getNextSample();
        }
        blocked.processBlock(b.data(), b.size(), hz.data());
        for (size_t j = 0; j < size; ++j)
            if (sampleBits(a[j]) != sampleBits(b[j])) ++bad;
        if (sampleBits(single.getPhase()) != sampleBits(blocked.getPhase())) ++bad;
        if (sampleBits(single.getFrequency()) != sampleBits(blocked.getFrequency())) ++bad;
    };
    // The pitch at which the pulse's edges lie two increments apart, about.
    const auto apart = [&] { return 0.5 * std::min(width, 1.0 - width) * rate; };
    const auto playRound = [&] {
        for (const int n : { 16, 64, 512, 37 })
        {
            play(n, apart() * 0.999, apart() * 1.001, 0.0, 0);
            play(n, apart(), 0.0, 0.002, 1);
            play(n, apart() * 0.5, 0.0, 0.01, 2);
            play(n, rate * 0.5 * 0.999, rate * 0.5, 0.0, 0);
            play(n, 110.0, 0.0, 0.003, 2);
        }
    };
    const auto setWidth = [&](double w) {
        width = w;
        single.setPulseWidth(static_cast<T>(w));
        blocked.setPulseWidth(static_cast<T>(w));
    };
    playRound();
    for (const double w : { 0.1, 0.9, 0.37, 0.5 })
    {
        setWidth(w);
        playRound();
    }
    single.setWaveform(WF::Saw);
    blocked.setWaveform(WF::Saw);
    playRound();
    setWidth(0.23);
    playRound();
    single.setWaveform(WF::Square);
    blocked.setWaveform(WF::Square);
    playRound();
    for (const double r : { 96000.0, 44100.0 })
    {
        rate = r;
        single.prepare(r);
        blocked.prepare(r);
        playRound();
        setWidth(0.61);
        playRound();
    }
    if (bad != 0)
        std::cout << "  settings changed between blocks differ: bytes " << sizeof(T) << " prepared " << prepared << ": "
                  << bad << "\n";
    return bad;
}

} // namespace

// processBlock() with frequencies after the pulse's width, the waveform or
// the sample rate changed between blocks gives what setFrequency() and
// getNextSample() give sample by sample, bit for bit, on both kernel sets:
// the block kernels read those settings as they are at each block.
DSPARK_TEST(Oscillator_processBlock_with_frequencies_follows_settings_changed_between_blocks)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        for (const bool prepared : { true, false })
        {
            bad += settingChangeMovingMismatches<float>(prepared);
            bad += settingChangeMovingMismatches<double>(prepared);
        }
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

namespace {

// The PolyBLEP residual of a sample at the phase x, its own step `own` and
// the step into it `in` (in cycles), worked out directly: just past an edge
// from the quotient of the step that crossed it, just before from its own.
[[nodiscard]] double edgeStepResidual(double x, double own, double in) noexcept
{
    if (in >= 1e-10 && x < in)
    {
        const double t = x / in;
        return t + t - t * t - 1.0;
    }
    if (own >= 1e-10 && x > 1.0 - own)
    {
        const double t = (x - 1.0) / own;
        return t * t + t + t + 1.0;
    }
    return 0.0;
}

// The largest difference of the PolyBLEP saw or pulse of a pitch that jumps
// (a new frequency every one to four samples, 50 Hz to 12 kHz) from the
// waveform with edgeStepResidual() at the phases the oscillator takes, per
// sample (`blocks` false) or by processBlock() with frequencies in blocks of
// several lengths; `crossed` counts the samples just past an edge whose step
// in differs from their own, where the quotient decides.
[[nodiscard]] double edgeStepError(Oscillator<double>::Waveform wave, double width, bool blocks, long& crossed)
{
    using Osc = Oscillator<double>;
    Osc played, traced;
    for (Osc* o : { &played, &traced })
    {
        o->prepare(48000.0);
        o->setWaveform(wave);
        o->setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
        o->setPulseWidth(width);
        o->setFrequency(440.0);
        o->reset();
    }
    constexpr int kN = 20000;
    std::vector<double> hz(static_cast<size_t>(kN)), out(static_cast<size_t>(kN));
    std::vector<double> ph(static_cast<size_t>(kN) + 1);
    std::uint64_t seed = 0x9E3779B97F4A7C15ull;
    const auto draw = [&seed] {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(seed >> 11) * 0x1p-53;
    };
    double f = 440.0;
    int left = 0;
    for (double& h : hz)
    {
        if (left-- == 0)
        {
            f = 50.0 * std::exp2(7.9 * draw());
            left = static_cast<int>(4.0 * draw());
        }
        h = f;
    }
    // The phases, from an oscillator played sample by sample.
    for (size_t i = 0; i < hz.size(); ++i)
    {
        ph[i] = traced.getPhase();
        traced.setFrequency(hz[i]);
        out[i] = traced.getNextSample();
    }
    ph[hz.size()] = traced.getPhase();
    if (blocks)
    {
        static constexpr int kLengths[] = { 16, 64, 512, 3, 100, 16, 1000 };
        size_t i = 0;
        for (int k = 0; i < hz.size(); ++k)
        {
            const size_t m = std::min(hz.size() - i, static_cast<size_t>(kLengths[static_cast<size_t>(k) % std::size(kLengths)]));
            played.processBlock(out.data() + i, m, hz.data() + i);
            i += m;
        }
    }
    const auto wrap = [](double x) { return (x < 0.0) ? x + 1.0 : x; };
    double worst = 0.0;
    for (size_t i = 1; i < hz.size(); ++i)
    {
        const double x = ph[i];
        const double own = wrap(ph[i + 1] - x);
        const double in = wrap(x - ph[i - 1]);
        if (x < in && in != own) ++crossed;
        double want = 0.0;
        if (wave == Osc::Waveform::Saw)
        {
            want = 2.0 * x - 1.0 - edgeStepResidual(x, own, in);
        }
        else
        {
            double half = x + (1.0 - width);
            if (half >= 1.0) half -= 1.0;
            want = ((x < width) ? 1.0 : -1.0) + edgeStepResidual(x, own, in) - edgeStepResidual(half, own, in)
                   - (2.0 * width - 1.0);
        }
        worst = std::max(worst, std::abs(out[i] - want));
    }
    return worst;
}

// The PolyBLEP pulse of a pitch that jumps between some samples and a width
// that jumps between others (never both between the same two samples), so
// that the falling edge often lands just behind the phase: the largest
// difference from the waveform with edgeStepResidual() at the phases and
// widths it takes, played sample by sample (`blocks` false) or by
// processBlock() in blocks of 1 to 16 samples between the changes. An edge
// the width places takes the step into the sample as its quotient, as one
// a step crosses. `placed` counts the samples whose falling edge the width
// has just placed behind the phase by less than that step.
[[nodiscard]] double widthStepError(bool blocks, long& placed)
{
    using Osc = Oscillator<double>;
    Osc played, traced;
    Osc* const both[] = { &played, &traced };
    for (Osc* o : both)
    {
        o->prepare(48000.0);
        o->setWaveform(Osc::Waveform::Square);
        o->setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
        o->setPulseWidth(0.5);
        o->setFrequency(440.0);
        o->reset();
    }
    constexpr size_t kN = 30000;
    std::vector<double> out(kN), width(kN), ph(kN + 1);
    std::vector<char> moved(kN, 0);
    std::uint64_t seed = 0xD1B54A32D192ED03ull;
    const auto draw = [&seed] {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(seed >> 11) * 0x1p-53;
    };
    double w = 0.5;
    size_t i = 0;
    while (i < kN)
    {
        // A pitch from 50 Hz to 12 kHz, or a width from 0.05 to 0.95.
        if (draw() < 0.4)
        {
            const double f = 50.0 * std::exp2(7.9 * draw());
            played.setFrequency(f);
            traced.setFrequency(f);
        }
        else
        {
            w = 0.05 + 0.9 * draw();
            played.setPulseWidth(w);
            traced.setPulseWidth(w);
            moved[i] = 1;
        }
        const size_t m = std::min(kN - i, static_cast<size_t>(1.0 + 16.0 * draw()));
        for (size_t k = i; k < i + m; ++k)
        {
            ph[k] = traced.getPhase();
            width[k] = w;
            out[k] = traced.getNextSample();
        }
        // The phases are the per-sample path's; in blocks the samples are
        // processBlock()'s.
        if (blocks) played.processBlock(out.data() + i, m);
        i += m;
    }
    ph[kN] = traced.getPhase();
    const auto wrap = [](double x) { return (x < 0.0) ? x + 1.0 : x; };
    double worst = 0.0;
    for (size_t k = 1; k < kN; ++k)
    {
        const double x = ph[k];
        const double own = wrap(ph[k + 1] - x);
        const double in = wrap(x - ph[k - 1]);
        const double wk = width[k];
        double half = x + (1.0 - wk);
        if (half >= 1.0) half -= 1.0;
        if (moved[k] != 0 && half < in) ++placed;
        const double want = ((x < wk) ? 1.0 : -1.0) + edgeStepResidual(x, own, in) - edgeStepResidual(half, own, in)
                            - (2.0 * wk - 1.0);
        worst = std::max(worst, std::abs(out[k] - want));
    }
    return worst;
}

} // namespace

// Under a pitch that moves, the sample just past an edge takes its PolyBLEP
// residual from the quotient of the step that crossed the edge, the one the
// sample before the edge took: one place of the edge for both. With its own
// increment instead, a jump of the pitch at an edge left part of the residual
// out, or added one where no edge had been crossed (up to a fifth of full
// scale). The saw and the pulse (on the grid and off it), per sample and by
// processBlock() with frequencies, on both kernel sets, against the residual
// worked out directly.
DSPARK_TEST(Oscillator_moving_pitch_takes_the_edge_from_the_step_that_crossed_it)
{
    using Osc = Oscillator<double>;
    const bool dispatch = simd::isRuntimeDispatchActive();
    double worst = 0.0;
    long crossed = 0;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        for (const bool blocks : { false, true })
        {
            worst = std::max(worst, edgeStepError(Osc::Waveform::Saw, 0.5, blocks, crossed));
            worst = std::max(worst, edgeStepError(Osc::Waveform::Square, 0.5, blocks, crossed));
            worst = std::max(worst, edgeStepError(Osc::Waveform::Square, 0.1, blocks, crossed));
        }
    }
    simd::setRuntimeDispatch(dispatch);
    std::cout << "  moving pitch at the edges, worst against the direct residual: " << worst << " (" << crossed
              << " samples past an edge after a jump)\n";
    EXPECT_GT(crossed, 100L);
    EXPECT_LT(worst, 1e-12);
}

// Every step below lies on the phase grid. Cross the two half-cycle
// boundaries in succession, stop on a boundary and leave it, and switch
// callers while both the preceding and the following edge contribute.
DSPARK_TEST(Oscillator_half_cycle_residuals_follow_both_steps_at_overlapping_edges)
{
    using O = Oscillator<double>;
    using W = O::Waveform;
    constexpr W waves[] = { W::Square, W::Triangle };
    constexpr double rate = 65536.0;
    constexpr double pitches[] = { 32768, 32767, 1, 0, 16384, 0, 32768, 30011, 29641, 23457, 259, 1047, 0 };
    constexpr size_t chunks[] = { 1, 2, 15, 16, 17, 33, 64, 65, 127 };
    const auto corner = [](double x, double future, double past) {
        const double step = x < 0.5 ? past : future;
        const double distance = std::min(x, 1.0 - x);
        if (distance >= step) return 0.0;
        const double t = 1.0 - distance / step;
        return 0.5 * step * t * t * t * (4.0 - t);
    };
    const bool dispatch = simd::isRuntimeDispatchActive();
    double worst = 0.0;
    long differences = 0;
    for (int wide = 0; wide <= static_cast<int>(dispatch); ++wide)
    {
        simd::setRuntimeDispatch(wide != 0);
        for (const auto wave : waves)
        {
            O single, block;
            O* const pair[] = { &single, &block };
            for (auto* osc : pair)
            {
                osc->prepare(rate);
                osc->setAntiAliasing(O::AntiAliasing::PolyBLEP);
                osc->setWaveform(wave);
                osc->setTriangleShape(O::TriangleShape::Linear);
                osc->setFrequency(0.0);
                osc->setPhase(0.0);
            }
            double phase = 0.0, past = 0.0;
            size_t k = 0;
            std::array<double, 127> hz{}, out{};
            for (int repeat = 0; repeat < 32; ++repeat)
                for (const size_t n : chunks)
                {
                    for (size_t j = 0; j < n; ++j) hz[j] = pitches[(k + j) % std::size(pitches)];
                    if (n == 1)
                    {
                        block.setFrequency(hz[0]);
                        out[0] = block.getNextSample();
                    }
                    else block.processBlock(out.data(), n, hz.data());
                    for (size_t j = 0; j < n; ++j, ++k)
                    {
                        const double future = hz[j] / rate;
                        const double half = phase < 0.5 ? phase + 0.5 : phase - 0.5;
                        const double want = wave == W::Square
                            ? (phase < 0.5 ? 1.0 : -1.0) + edgeStepResidual(phase, future, past)
                              - edgeStepResidual(half, future, past)
                            : 1.0 - 4.0 * std::abs(phase - 0.5) + corner(phase, future, past)
                              - corner(half, future, past);
                        single.setFrequency(hz[j]);
                        const double v = single.getNextSample();
                        if (!std::isfinite(v) || sampleBits(v) != sampleBits(out[j])) ++differences;
                        worst = std::max(worst, std::abs(v - want));
                        phase += future;
                        if (phase >= 1.0) phase -= 1.0;
                        past = future;
                    }
                    if (single.getPhase() != phase || block.getPhase() != phase) ++differences;
                }
        }
    }
    simd::setRuntimeDispatch(dispatch);
    std::cout << "  half-cycle residuals, worst " << worst << ", block or state differences " << differences << "\n";
    EXPECT_EQ(differences, 0L);
    EXPECT_LT(worst, 1e-14);
}

// An empty callback between a pitch change and the next sample must
// preserve the step that crossed the edge. The first nonempty callback
// still needs the old step, even when it uses a different block path.
DSPARK_TEST(Oscillator_empty_blocks_preserve_the_step_into_the_next_sample)
{
    const auto check = []<typename T>() {
        using O = Oscillator<T>;
        using W = typename O::Waveform;
        using S = typename O::TriangleShape;
        constexpr W waves[] = { W::Saw, W::Square, W::Triangle, W::Triangle };
        constexpr int rates[] = { 0, 2048, 16384, 32768 };
        long bad = 0;
        for (size_t w = 0; w < std::size(waves); ++w)
            for (const int pitch : rates)
                for (int moving = 0; moving < 2; ++moving)
                {
                    O direct, empty;
                    O* const pair[] = { &direct, &empty };
                    for (auto* osc : pair)
                    {
                        osc->prepare(65536.0);
                        osc->setWaveform(waves[w]);
                        osc->setTriangleShape(w == 3 ? S::Linear : S::Analog);
                        osc->setAntiAliasing(O::AntiAliasing::PolyBLEP);
                        osc->setFrequency(T(8192));
                        osc->setPhase(T(0.9375));
                        (void) osc->getNextSample();
                        osc->setFrequency(static_cast<T>(pitch));
                    }
                    T untouched = T(7);
                    const T hz = T(110);
                    if (moving) empty.processBlock(&untouched, 0, &hz);
                    else empty.processBlock(&untouched, 0);
                    if (untouched != T(7) || direct.getPhase() != empty.getPhase()
                        || direct.getFrequency() != empty.getFrequency()) ++bad;
                    for (int i = 0; i < 16; ++i)
                        if (sampleBits(direct.getNextSample()) != sampleBits(empty.getNextSample())) ++bad;
                }
        return bad;
    };
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (int wide = 0; wide <= static_cast<int>(dispatch); ++wide)
    {
        simd::setRuntimeDispatch(wide != 0);
        bad += check.template operator()<float>();
        bad += check.template operator()<double>();
    }
    simd::setRuntimeDispatch(dispatch);
    std::cout << "  differences across an empty block at a wrap " << bad << "\n";
    EXPECT_EQ(bad, 0L);
}

// A width that moves the falling edge to just behind the phase places it
// for the next sample as a step would have crossed it: the residual takes
// the quotient of the step into that sample, the increment kept since the
// last change of pitch, however many samples back that change was. Per
// sample and in blocks, on both kernel sets, against the residual worked out
// directly.
DSPARK_TEST(Oscillator_pulse_width_places_the_edge_with_the_step_into_the_sample)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    static constexpr bool kWide[] = { true, false };
    static constexpr bool kBlocks[] = { false, true };
    double worst = 0.0;
    long placed = 0;
    for (const bool vectorWide : kWide)
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        for (const bool blocks : kBlocks)
            worst = std::max(worst, widthStepError(blocks, placed));
    }
    simd::setRuntimeDispatch(dispatch);
    std::cout << "  widths that place the edge, worst against the direct residual: " << worst << " (" << placed
              << " samples with the edge just placed behind the phase)\n";
    EXPECT_GT(placed, 40L);
    EXPECT_LT(worst, 1e-12);
}

// The last step took the phase from 3/16 to 1/4. Neither edge was in
// reach at the old width, but the new fall at 7/32 lies half that step
// back. The next pitch and the order of its setter and the width setter
// must leave the residual at -1/4. The level after removing DC is then
// -1 - (-1/4) + 9/16 = -3/16.
DSPARK_TEST(Oscillator_simultaneous_pitch_and_width_keep_the_incoming_step)
{
    const auto check = []<typename T>() {
        using O = Oscillator<T>;
        constexpr int pitches[] = { 0, 2048, 8192, 20480, 32768 };
        long bad = 0;
        for (const int pitch : pitches)
            for (int path = 0; path < 3; ++path)
                for (int first = 0; first < 2; ++first)
                {
                    O o;
                    o.prepare(65536.0);
                    o.setWaveform(O::Waveform::Square);
                    o.setAntiAliasing(O::AntiAliasing::PolyBLEP);
                    o.setFrequency(T(1024));
                    o.setPhase(T(0.1875));
                    const T hz = T(4096);
                    T sample{};
                    if (path == 2) o.processBlock(&sample, 1, &hz);
                    else
                    {
                        o.setFrequency(hz);
                        if (path == 1) o.processBlock(&sample, 1);
                        else sample = o.getNextSample();
                    }
                    if (sample != T(1) || o.getPhase() != 0.25) ++bad;
                    if (first) o.setFrequency(static_cast<T>(pitch));
                    o.setPulseWidth(T(0.21875));
                    if (!first) o.setFrequency(static_cast<T>(pitch));
                    if (o.getNextSample() != T(-0.1875)) ++bad;
                }
        return bad;
    };
    const long f = check.template operator()<float>();
    const long d = check.template operator()<double>();
    std::cout << "  simultaneous pitch and width, differences in float " << f << ", double " << d << "\n";
    EXPECT_EQ(f, 0L);
    EXPECT_EQ(d, 0L);
}

// The reciprocal peak is (1 + q) / (1 - q), q = (1 - inc)^(1 / (2 inc)).
// Away from corners, two successive samples in one half of the cycle
// give the normalization through y1 = (1 - inc) y0 + inc level norm.
// Probe the old pitch grid and both sides of each polynomial boundary
// within the interval that has such pairs (up to one sixth of the rate).
DSPARK_TEST(Oscillator_triangle_normalization_stays_close_to_its_exact_value)
{
    using Osc = Oscillator<double>;
    constexpr double rate = 65536.0;
    constexpr std::uint64_t kUnits = std::uint64_t(1) << 52;   // a cycle on the phase grid
    constexpr std::uint64_t kHalf = kUnits / 2;
    double worst = 0.0;
    long pairs = 0;
    const auto probe = [&](double inc) {
        Osc osc;
        osc.prepare(rate);
        osc.setWaveform(Osc::Waveform::Triangle);
        osc.setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
        osc.setFrequency(inc * rate);
        osc.reset();
        const double q = std::exp(0.5 * std::log1p(-inc) / inc);
        const double exact = (1.0 + q) / (1.0 - q);
        const auto d = static_cast<std::uint64_t>(inc * 0x1p52);
        const auto samples = static_cast<std::uint64_t>(1.5 / inc) + 2;
        double before = osc.getNextSample();
        for (std::uint64_t n = 1; n < samples; ++n)
        {
            const double now = osc.getNextSample();
            // The phases of samples n - 1 and n in units of the grid,
            // and each within its half.
            const std::uint64_t was = ((n - 1) * d) & (kUnits - 1);
            const std::uint64_t at = (n * d) & (kUnits - 1);
            const std::uint64_t rWas = was & (kHalf - 1), r = at & (kHalf - 1);
            if ((was < kHalf) == (at < kHalf) && rWas >= d && r + d <= kHalf)
            {
                const double level = (at < kHalf) ? 1.0 : -1.0;
                const double norm = (now - (1.0 - inc) * before) / (inc * level);
                worst = std::max(worst, std::abs(norm / exact - 1.0));
                ++pairs;
            }
            before = now;
        }
    };
    for (double edge = 20.0 / rate; edge < 10900.0 / rate; edge *= 1.0137)
    {
        // First and last grid point at each sampled 9-bit mantissa.
        const std::uint64_t key = std::bit_cast<std::uint64_t>(edge) >> 43;
        probe(std::bit_cast<double>(key << 43));
        probe(std::bit_cast<double>((key + 1) << 43) - 0x1p-52);
    }
    for (int i = 1; i <= 10; ++i)
    {
        const double edge = i / 64.0;
        probe(edge - 0x1p-52);
        probe(edge);
        probe(edge + 0x1p-52);
    }
    std::cout << "  triangle normalization against its exact value, worst: " << worst << " (" << pairs
              << " pairs of samples)\n";
    EXPECT_GT(pairs, 100000L);
    EXPECT_LT(worst, 5e-9);
}

// The PolyBLEP triangle's normalization, its decay and its kernel's weight
// depend on the increment and rate alone. An oscillator
// brought to a pitch by way of a pitch near it (set, glided to in a block
// with frequencies, or left while it played the linear triangle or the
// correction table) and one set to it at once give the same samples, bit
// for bit, one at a time and in blocks. They took them from the increment
// the peak had last been solved at, up to 0.1 % away, so the level of a
// note depended on the pitches before it (by up to 7e-8), and so did the
// kernel's weight, which raised the loudest line between the harmonics by
// up to 14 dB.
DSPARK_TEST(Oscillator_triangle_level_and_kernel_follow_the_pitch_alone)
{
    using Osc = Oscillator<double>;
    long differing = 0, compared = 0;
    const std::array<double, 5> pitches = { 220.0, 1500.0, 3000.0, 9000.0, 15000.0 };
    const std::array<int, 4> ways = { 0, 1, 2, 3 };
    const std::array<bool, 2> kinds = { false, true };
    for (const double hz : pitches)
        for (const int way : ways)
            for (const bool blocks : kinds)
            {
                Osc direct, around;
                for (Osc* o : { &direct, &around })
                {
                    o->prepare(48000.0);
                    o->setWaveform(Osc::Waveform::Triangle);
                    o->setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
                }
                // Start 0.09 percent above the note.
                const double nearby = hz * 1.0009;
                around.setFrequency(nearby);
                switch (way)
                {
                    case 0:   // set
                        around.setFrequency(hz);
                        break;
                    case 1:   // glided to in a block with frequencies
                    {
                        std::vector<double> glide(64), sink(64);
                        for (size_t n = 0; n < glide.size(); ++n)
                            glide[n] = nearby + (hz - nearby) * (static_cast<double>(n + 1) / 64.0);
                        glide.back() = hz;
                        around.processBlock(sink.data(), sink.size(), glide.data());
                        break;
                    }
                    case 2:   // while drawn as straight segments
                        around.setTriangleShape(Osc::TriangleShape::Linear);
                        around.setFrequency(hz);
                        around.setTriangleShape(Osc::TriangleShape::Analog);
                        break;
                    default:   // while on the correction table
                        around.setAntiAliasing(Osc::AntiAliasing::MinBLEP);
                        around.setFrequency(hz);
                        around.setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
                        break;
                }
                direct.setFrequency(hz);
                direct.reset();
                around.reset();
                std::vector<double> a(2048), b(2048);
                if (blocks)
                {
                    for (size_t at = 0; at < a.size(); at += 64)
                    {
                        direct.processBlock(a.data() + at, 64);
                        around.processBlock(b.data() + at, 64);
                    }
                }
                else
                {
                    for (size_t n = 0; n < a.size(); ++n)
                    {
                        a[n] = direct.getNextSample();
                        b[n] = around.getNextSample();
                    }
                }
                for (size_t n = 0; n < a.size(); ++n)
                {
                    ++compared;
                    if (a[n] != b[n]) ++differing;
                }
            }
    std::cout << "  triangle at a pitch reached by way of another, samples that differ: " << differing << " of "
              << compared << "\n";
    EXPECT_GT(compared, 0L);
    EXPECT_EQ(differing, 0L);
}

// A change of pitch under the correction table needs the normalization
// alone. Once the oscillator plays the curve under PolyBLEP again its
// decay must follow the latest pitch, even after switching waveforms.
DSPARK_TEST(Oscillator_triangle_decay_is_current_after_another_mode)
{
    using Osc = Oscillator<double>;
    long differing = 0;
    // 0: by way of the table, the pitch set twice; 1: by way of the linear
    // triangle; 2: by way of the table, the pitch moved by a block.
    for (const int way : { 0, 1, 2 })
        for (const double hz : { 220.0, 3000.0, 9000.0, 15000.0 })
            for (const bool blocks : { false, true })
            {
                // Move by 1 percent and then glide another 0.04 percent.
                std::vector<double> moved(64);
                for (size_t i = 0; i < moved.size(); ++i)
                    moved[i] = hz * (1.01 + 0.0004 * static_cast<double>(i) / static_cast<double>(moved.size() - 1));
                Osc stayed, left;
                for (Osc* o : { &stayed, &left })
                {
                    o->prepare(48000.0);
                    o->setWaveform(Osc::Waveform::Triangle);
                    o->setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
                    o->setFrequency(hz);
                    o->reset();
                }
                stayed.setFrequency(moved.front());
                stayed.setFrequency(moved.back());
                if (way == 1)
                    left.setTriangleShape(Osc::TriangleShape::Linear);
                else
                    left.setAntiAliasing(Osc::AntiAliasing::MinBLEP);
                if (way == 2)
                {
                    std::vector<double> played(moved.size());
                    left.processBlock(played.data(), played.size(), moved.data());
                }
                else
                {
                    left.setFrequency(moved.front());
                    left.setFrequency(moved.back());
                }
                if (way == 1)
                    left.setTriangleShape(Osc::TriangleShape::Analog);
                else
                    left.setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
                stayed.reset();
                left.reset();
                std::vector<double> a(2048), b(2048);
                if (blocks)
                {
                    for (size_t at = 0; at < a.size(); at += 64)
                    {
                        stayed.processBlock(a.data() + at, 64);
                        left.processBlock(b.data() + at, 64);
                    }
                }
                else
                {
                    for (size_t n = 0; n < a.size(); ++n)
                    {
                        a[n] = stayed.getNextSample();
                        b[n] = left.getNextSample();
                    }
                }
                for (size_t n = 0; n < a.size(); ++n)
                    if (a[n] != b[n]) ++differing;
            }
    std::cout << "  triangle decay after the table or the line, samples that differ: " << differing << "\n";
    EXPECT_EQ(differing, 0L);
}

// getNextSample() takes the PolyBLEP triangle's kernel from the factors the
// oscillator keeps of it since its increment, its decay or its blend last
// changed, and so does a block at a held pitch in the builds whose blocks
// take them (such a block keeps the factors of the kernel it works out too);
// a block with frequencies works the kernel out at every edge. Played sample
// by sample, in blocks of 32 and of 512 samples, and in runs that alternate
// samples and blocks of several lengths (what one keeps the next takes),
// after each kind of change that moves any factor (a small or large
// pitch change, a change while the
// oscillator played on the table, the linear shape, another waveform or
// under hard sync, the sample rate, and the pitch moved by a block with
// frequencies) the two give the same samples, bit for bit: factors kept past
// such a change would not.
DSPARK_TEST(Oscillator_polyblep_triangle_keeps_its_kernel_only_while_it_holds)
{
    using Osc = Oscillator<double>;
    long differing = 0, compared = 0;
    // The lengths of the runs each way of playing takes in turn (a run of
    // one sample is a getNextSample() call): sample by sample, blocks of 32
    // (processBlock()'s own loop at the lowest pitch, the per-sample formula
    // on the phase grid above it), blocks of 512 (by stretches at the two
    // lowest pitches), and the three alternated.
    const std::vector<std::vector<size_t>> ways = { { 1 }, { 32 }, { 512 }, { 1, 1, 1, 32, 1, 1, 512, 1, 64, 1, 16 } };
    for (const double hz : { 220.0, 1200.0, 3000.0, 9000.0, 15000.0 })
        for (const std::vector<size_t>& way : ways)
        {
            Osc kept, worked;
            for (Osc* o : { &kept, &worked })
            {
                o->prepare(48000.0);
                o->setWaveform(Osc::Waveform::Triangle);
                o->setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
                o->setFrequency(hz);
                o->reset();
            }
            double now = hz;
            // 1024 samples at the pitch as it is: one oscillator by the
            // paths that keep the kernel, the other through a block with
            // frequencies.
            const auto play = [&] {
                std::vector<double> a(1024), b(1024);
                const std::vector<double> f(a.size(), now);
                size_t turn = 0;
                for (size_t at = 0; at < a.size(); ++turn)
                {
                    const size_t run = std::min(way[turn % way.size()], a.size() - at);
                    if (run == 1) a[at] = kept.getNextSample();
                    else kept.processBlock(a.data() + at, run);
                    at += run;
                }
                worked.processBlock(b.data(), b.size(), f.data());
                for (size_t n = 0; n < a.size(); ++n)
                {
                    ++compared;
                    if (a[n] != b[n]) ++differing;
                }
            };
            play();
            for (int change = 0; change < 9; ++change)
            {
                // The pitch each change leaves, never one played before.
                const double next = change == 0 ? hz * 1.0003
                                    : change == 7 ? now * 1.0004
                                    : change == 8 ? hz * 0.93
                                    : hz * (1.0 + 0.01 * (change * (change % 2 ? 7 : -5)));
                // A glide to it, for the changes a block with frequencies makes.
                std::vector<double> glide(64), sink(64);
                for (size_t n = 0; n < glide.size(); ++n)
                    glide[n] = now + (next - now) * (static_cast<double>(n + 1) / static_cast<double>(glide.size()));
                glide.back() = next;
                for (Osc* o : { &kept, &worked })
                {
                    switch (change)
                    {
                        case 0:   // a small change of pitch
                        case 1:   // a larger change
                            o->setFrequency(next);
                            break;
                        case 2:   // while on the correction table
                            o->setAntiAliasing(Osc::AntiAliasing::MinBLEP);
                            o->setFrequency(next);
                            o->setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
                            break;
                        case 3:   // while drawn as straight segments
                            o->setTriangleShape(Osc::TriangleShape::Linear);
                            o->setFrequency(next);
                            o->setTriangleShape(Osc::TriangleShape::Analog);
                            break;
                        case 4:   // while another waveform
                            o->setWaveform(Osc::Waveform::Saw);
                            o->setFrequency(next);
                            o->setWaveform(Osc::Waveform::Triangle);
                            break;
                        case 5:   // while under hard sync
                            o->setSyncRatio(2.5);
                            o->setFrequency(next);
                            o->setSyncRatio(0.0);
                            break;
                        case 6:   // another sample rate
                            o->prepare(44100.0);
                            o->setFrequency(next);
                            break;
                        default:   // by a block with frequencies, by 0.04 % (7) and beyond (8)
                            o->processBlock(sink.data(), sink.size(), glide.data());
                            break;
                    }
                    o->reset();
                }
                now = next;
                play();
            }
        }
    std::cout << "  PolyBLEP triangle, kernel kept against worked out: " << differing << " of " << compared
              << " samples differ\n";
    EXPECT_GT(compared, 0L);
    EXPECT_EQ(differing, 0L);
}

// getNextSample() takes its way from one byte kept with the settings (the
// waveform, the correction, hard sync and its correction, the sum of
// harmonics). After any of them changes and a reset(), it must give what an
// oscillator set that way from the start gives, bit for bit: a change that
// did not reach the byte would send the samples down another path.
DSPARK_TEST(Oscillator_every_setting_change_reaches_the_per_sample_path)
{
    using Osc = Oscillator<float>;
    using WF = Osc::Waveform;
    using AA = Osc::AntiAliasing;
    using TS = Osc::TriangleShape;
    struct Setting
    {
        WF wave;
        AA mode;
        AA syncMode;
        float sync;
        TS shape;
    };
    std::vector<Setting> settings;
    for (const WF w : { WF::Sine, WF::Saw, WF::Square, WF::Triangle })
        for (const AA m : { AA::MinBLEP, AA::PolyBLEP })
            for (const float s : { 0.0f, 2.7f })
                for (const AA sm : { AA::MinBLEP, AA::PolyBLEP })
                    for (const TS shape : { TS::Analog, TS::Linear })
                        if ((shape == TS::Analog || w == WF::Triangle) && (s > 0.0f || sm == AA::MinBLEP))
                            settings.push_back({ w, m, sm, s, shape });
    const auto setUp = [](Osc& o, const Setting& s) {
        o.setWaveform(s.wave);
        o.setAntiAliasing(s.mode);
        o.setSyncAntiAliasing(s.syncMode);
        o.setSyncRatio(s.sync);
        o.setTriangleShape(s.shape);
    };
    long bad = 0;
    // At 3520 Hz a steady saw, pulse or triangle becomes a sum of harmonics
    // before the change.
    for (const float f : { 220.0f, 3520.0f })
        for (const Setting& from : settings)
            for (const Setting& to : settings)
            {
                Osc moved, direct;
                moved.prepare(48000.0);
                moved.setFrequency(f);
                setUp(moved, from);
                moved.reset();
                for (int i = 0; i < 6000; ++i) (void) moved.getNextSample();
                setUp(moved, to);
                moved.reset();
                direct.prepare(48000.0);
                direct.setFrequency(f);
                setUp(direct, to);
                direct.reset();
                for (int i = 0; i < 2000; ++i)
                    if (sampleBits(moved.getNextSample()) != sampleBits(direct.getNextSample())) ++bad;
            }
    EXPECT_EQ(bad, 0L);
}

namespace {

// Change a control while its waveform is silent. Both halves of an edge
// belong to the same step, even when the pitch changes at the wrap.
template <typename T>
long inactiveControlEdges()
{
    using O = Oscillator<T>;
    using W = typename O::Waveform;
    using S = typename O::TriangleShape;
    constexpr W waves[] = { W::Saw, W::Square };
    long bad = 0;
    for (const W wave : waves)
        for (int block = 0; block < 2; ++block)
            for (int shape = 0; shape < 2; ++shape)
            {
                O osc;
                osc.prepare(65536.0);
                osc.setWaveform(wave);
                osc.setAntiAliasing(O::AntiAliasing::PolyBLEP);
                osc.setTriangleShape(shape ? S::Analog : S::Linear);
                osc.setFrequency(T(8192));
                osc.setPhase(T(0.9375));
                (void) osc.getNextSample();
                osc.setFrequency(T(2048));
                const S next = shape ? S::Linear : S::Analog;
                osc.setTriangleShape(next);
                if (osc.getTriangleShape() != next) ++bad;
                std::array<T, 16> out{};
                if (block) osc.processBlock(out.data(), out.size());
                else out[0] = osc.getNextSample();
                // Halfway through the old step, a quarter of the edge
                // correction remains on the sample at phase 1/16.
                if (out[0] != (wave == W::Saw ? T(-0.625) : T(0.75))) ++bad;
            }
    return bad;
}

// Changing an unused control must neither defer the change to the sum of
// harmonics nor make a voice already there start the table again.
template <typename T>
long inactiveControlHarmonics(bool width)
{
    using O = Oscillator<T>;
    using W = typename O::Waveform;
    using S = typename O::TriangleShape;
    constexpr W waves[] = { W::Saw, W::Square, W::Triangle };
    constexpr int starts[] = { 0, 6000 };
    long bad = 0;
    for (const W wave : waves)
    {
        if (wave == (width ? W::Square : W::Triangle)) continue;
        for (const int start : starts)
        {
            O a, b;
            O* const pair[] = { &a, &b };
            for (auto* osc : pair)
            {
                osc->prepare(48000.0);
                osc->setWaveform(wave);
                osc->setAntiAliasing(O::AntiAliasing::MinBLEP);
                osc->setFrequency(T(3520));
                osc->reset();
                for (int i = 0; i < start; ++i) (void) osc->getNextSample();
            }
            std::array<T, 31> x{}, y{};
            for (int pass = 0; pass < 64; ++pass)
            {
                if (width)
                {
                    const T duty = pass % 2 ? T(0.25) : T(0.75);
                    b.setPulseWidth(duty);
                    if (b.getPulseWidth() != duty) ++bad;
                }
                else b.setTriangleShape(pass % 2 ? S::Analog : S::Linear);
                if (sampleBits(a.getNextSample()) != sampleBits(b.getNextSample())) ++bad;
                a.processBlock(x.data(), x.size());
                b.processBlock(y.data(), y.size());
                for (size_t i = 0; i < x.size(); ++i)
                    if (sampleBits(x[i]) != sampleBits(y[i])) ++bad;
            }
        }
    }
    return bad;
}

template <typename T, size_t N>
long clampedPitchBlock()
{
    using O = Oscillator<T>;
    O single, block;
    single.prepare(48000.0);
    block.prepare(48000.0);
    single.setWaveform(O::Waveform::Sine);
    block.setWaveform(O::Waveform::Sine);
    std::array<T, N> hz{}, out{};
    for (size_t i = 0; i < hz.size(); ++i)
        hz[i] = T(750) * (static_cast<T>(i) - T(32));
    if constexpr (N == 63)
    {
        // Out of range even for a signed 64-bit step. Exercise both a
        // vector lane and the scalar tail before the block is rejected.
        hz[2] = T(3000 * 48000);
        hz.back() = T(3000 * 48000);
    }
    long bad = 0;
#if defined(FE_INVALID)
    std::fenv_t saved{};
    if (std::feholdexcept(&saved) != 0) return 1;
#endif
    block.processBlock(out.data(), out.size(), hz.data());
#if defined(FE_INVALID)
    const int invalid = std::fetestexcept(FE_INVALID);
    if (std::fesetenv(&saved) != 0 || invalid != 0) ++bad;
#endif
    for (size_t i = 0; i < hz.size(); ++i)
    {
        single.setFrequency(std::clamp(hz[i], T(0), T(24000)));
        if (sampleBits(single.getNextSample()) != sampleBits(out[i])) ++bad;
    }
    if (single.getPhase() != block.getPhase() || single.getFrequency() != block.getFrequency()) ++bad;
    return bad;
}

} // namespace

DSPARK_TEST(Oscillator_controls_for_an_inactive_waveform_leave_the_stream_intact)
{
    const long edges = inactiveControlEdges<float>() + inactiveControlEdges<double>();
    const long shape = inactiveControlHarmonics<float>(false) + inactiveControlHarmonics<double>(false);
    const long width = inactiveControlHarmonics<float>(true) + inactiveControlHarmonics<double>(true);
    std::cout << "  inactive controls, differences at edges " << edges << ", held shape " << shape
              << ", held width " << width << "\n";
    EXPECT_EQ(edges, 0L);
    EXPECT_EQ(shape, 0L);
    EXPECT_EQ(width, 0L);
}

DSPARK_TEST(Oscillator_controls_clamp_pitches_without_invalid_conversion)
{
    const long f = clampedPitchBlock<float, 64>() + clampedPitchBlock<float, 63>();
    const long d = clampedPitchBlock<double, 64>() + clampedPitchBlock<double, 63>();
    std::cout << "  clamped block, invalid or mismatched samples, float " << f << ", double " << d << "\n";
    EXPECT_EQ(f, 0L);
    EXPECT_EQ(d, 0L);
}

namespace {

template <typename T>
long finitePitchFlags()
{
    using O = Oscillator<T>;
    using W = typename O::Waveform;
    constexpr W waves[] = { W::Sine, W::Saw, W::Square, W::Triangle };
    constexpr T high = std::numeric_limits<T>::max();
    // The double just below half a grid unit rounds up when 0.5 is
    // added before truncation, but down if rounded directly.
    const T edge = std::nextafter(T(65536.0 * 0x1p-53), T(0));
    const T pitches[] = { T(0), -T(0), -std::numeric_limits<T>::denorm_min(), -high,
                          high, std::numeric_limits<T>::quiet_NaN(), edge };
    constexpr size_t lengths[] = { 16, 17, 31, 63, 64, 65, 127 };
    long bad = 0;
    for (const W wave : waves)
        for (const size_t n : lengths)
            for (const T f : pitches)
            {
                const long before = bad;
                O single, block;
                O* const pair[] = { &single, &block };
                for (auto* osc : pair)
                {
                    osc->prepare(f == edge ? 65536.0 : 48000.0);
                    osc->setAntiAliasing(O::AntiAliasing::PolyBLEP);
                    osc->setWaveform(wave);
                    osc->setFrequency(T(33));
                    osc->reset();
                }
                std::array<T, 127> hz{}, out{};
                for (size_t i = 0; i < n; ++i) hz[i] = static_cast<T>(33 + i);
                // Stop on a corner, or reject a pitch in the first
                // register before a later register overwrites its lanes.
                // Also put negative zero in the tail alone. Some kernels
                // defer an entire piece to scalar code on a zero lane.
                if (f != T(0) || !std::signbit(f))
                {
                    hz[0] = f;
                    hz[3] = f;
                }
                if (std::isfinite(f)) hz[n - 1] = f;
#if defined(FE_INVALID) && defined(FE_DIVBYZERO) && defined(FE_OVERFLOW)
                std::fenv_t saved{};
                if (std::feholdexcept(&saved) != 0) return 1;
#endif
                block.processBlock(out.data(), n, hz.data());
#if defined(FE_INVALID) && defined(FE_DIVBYZERO) && defined(FE_OVERFLOW)
                const int flags = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
                if (std::fesetenv(&saved) != 0) return 1;
                if (std::isfinite(f) && flags != 0)
                {
                    if (bad < 12)
                        std::cout << "flags " << flags << ", wave " << static_cast<int>(wave)
                                  << ", n " << n << ", f " << f << "\n";
                    ++bad;
                }
#endif
                for (size_t i = 0; i < n; ++i)
                {
                    single.setFrequency(hz[i]);
                    if (sampleBits(single.getNextSample()) != sampleBits(out[i])) ++bad;
                }
                if (single.getPhase() != block.getPhase() || single.getFrequency() != block.getFrequency()) ++bad;
                if (sampleBits(single.getNextSample()) != sampleBits(block.getNextSample())) ++bad;
                if (bad != before && before < 12)
                    std::cout << "changed " << bad - before << ", wave " << static_cast<int>(wave)
                              << ", n " << n << ", f " << f << "\n";
            }
    return bad;
}

// The first stopped block of a saw still consumes pending corrections.
// Updating its lane offsets must not divide by the new, zero, increment.
template <typename T>
long stoppedSawErrors()
{
    using O = Oscillator<T>;
    O single, block;
    O* const pair[] = { &single, &block };
    for (auto* osc : pair)
    {
        osc->prepare(48000.0);
        osc->setAntiAliasing(O::AntiAliasing::MinBLEP);
        osc->setWaveform(O::Waveform::Saw);
        osc->setFrequency(T(33));
        osc->setPhase(T(0.9375));
        osc->setFrequency(T(6000));
        (void) osc->getNextSample();
        osc->setFrequency(T(0));
    }
    const auto phase = single.getPhase();
    std::array<T, 257> out{};
    long bad = 0;
#if defined(FE_INVALID) && defined(FE_DIVBYZERO) && defined(FE_OVERFLOW)
    std::fenv_t saved{};
    if (std::feholdexcept(&saved) != 0) return 1;
#endif
    block.processBlock(out.data(), out.size());
#if defined(FE_INVALID) && defined(FE_DIVBYZERO) && defined(FE_OVERFLOW)
    const int flags = std::fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
    if (std::fesetenv(&saved) != 0) return 1;
    if (flags != 0)
    {
        std::cout << "  stopped saw flags " << flags << ", sample bytes " << sizeof(T) << "\n";
        ++bad;
    }
#endif
    for (const T v : out)
        if (!std::isfinite(v) || sampleBits(single.getNextSample()) != sampleBits(v)) ++bad;
    if (block.getPhase() != phase || out.front() == out.back()) ++bad;
    for (auto* osc : pair) osc->setFrequency(T(750));
    for (size_t i = 0; i < 64; ++i)
        if (sampleBits(single.getNextSample()) != sampleBits(block.getNextSample())) ++bad;
    return bad;
}

} // namespace

DSPARK_TEST(Oscillator_stopped_table_saw_finishes_the_edge_without_a_division_by_zero)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (int wide = 0; wide <= static_cast<int>(dispatch); ++wide)
    {
        simd::setRuntimeDispatch(wide != 0);
        bad += stoppedSawErrors<float>();
        bad += stoppedSawErrors<double>();
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

DSPARK_TEST(Oscillator_finite_pitch_blocks_avoid_invalid_division_and_overflow)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (int wide = 0; wide <= static_cast<int>(dispatch); ++wide)
    {
        simd::setRuntimeDispatch(wide != 0);
        const long f = finitePitchFlags<float>();
        const long d = finitePitchFlags<double>();
        std::cout << "  finite pitch errors or flags, wide " << wide << ", float " << f << ", double " << d << "\n";
        bad += f + d;
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

// A changing pitch gives way to a note long enough for a sum of
// harmonics, then moves again or stops. The effective crossing count
// and the period of the next edge must agree across the two callers.
DSPARK_TEST(Oscillator_table_pitch_changes_before_and_after_a_sustained_note)
{
    using O = Oscillator<double>;
    using W = O::Waveform;
    constexpr W waves[] = { W::Saw, W::Square, W::Triangle, W::Triangle };
    constexpr double steps[] = { 0.125, 0.011, 0.499, 0.0, 0.5, 0.016, 0.2 };
    constexpr size_t chunks[] = { 1, 16, 512, 33, 2, 19, 127, 64, 3 };
    constexpr double widths[] = { 0.5, 0.01, 0.99, 0.175 };
    constexpr double rate = 48000.0;
    const bool dispatch = simd::isRuntimeDispatchActive();
    std::array<double, 512> hz{}, out{};
    long differences = 0;
    for (int wide = 0; wide <= static_cast<int>(dispatch); ++wide)
    {
        simd::setRuntimeDispatch(wide != 0);
        for (size_t w = 0; w < std::size(waves); ++w)
        {
            O single, block;
            O* const pair[] = { &single, &block };
            for (auto* osc : pair)
            {
                osc->prepare(rate);
                osc->setWaveform(waves[w]);
                if (w == 3) osc->setTriangleShape(O::TriangleShape::Linear);
                osc->setAntiAliasing(O::AntiAliasing::MinBLEP);
                osc->setFrequency(rate * 0.002);
                osc->setPhase(0.75);
            }
            size_t k = 0;
            for (size_t p = 0; p < std::size(steps); ++p)
            {
                for (auto* osc : pair) osc->setPulseWidth(widths[p % std::size(widths)]);
                for (size_t i = 0; i < 8192;)
                {
                    const bool moving = i < 768;
                    const size_t end = moving ? 768 : 8192;
                    const size_t n = std::min(chunks[k++ % std::size(chunks)], end - i);
                    for (size_t j = 0; j < n; ++j)
                        hz[j] = rate * steps[moving ? (i + j) % std::size(steps) : p];
                    if (moving) block.processBlock(out.data(), n, hz.data());
                    else
                    {
                        block.setFrequency(hz[0]);
                        block.processBlock(out.data(), n);
                    }
                    for (size_t j = 0; j < n; ++j)
                    {
                        single.setFrequency(hz[j]);
                        const double v = single.getNextSample();
                        if (!std::isfinite(v) || sampleBits(v) != sampleBits(out[j])) ++differences;
                    }
                    if (single.getPhase() != block.getPhase() || single.getFrequency() != block.getFrequency())
                        ++differences;
                    i += n;
                }
            }
        }
    }
    simd::setRuntimeDispatch(dispatch);
    std::cout << "  table and held notes, sample or state differences " << differences << "\n";
    EXPECT_EQ(differences, 0L);
}

// A waveform that has held its pitch is written as the sum of its harmonics
// (Oscillator::enterHarmonic()), each the ideal waveform's times the
// correction kernel's response: the same samples as the correction table
// gives, to that table's stopband. A pitch with a whole number of samples to
// a few cycles repeats exactly, so the samples on either side of the
// change-over are compared one period apart, sample by sample and in blocks.
DSPARK_TEST(Oscillator_steady_waveform_as_harmonics_continues_the_table)
{
    using Osc = Oscillator<double>;
    using WF = Osc::Waveform;
    struct Pitch
    {
        int cycles;
        int samples;   // `cycles` cycles take this many samples
    };
    // From 533 Hz at 48 kHz up: the triangle and the square of half width
    // are sums of their odd harmonics from lower pitches than the others.
    // Between them every count of terms the kernels in use sum a waveform
    // from (1 to 21 with four doubles to a register, 14 on NEON and on
    // SSE2), so every size of the kernel's passes and the passes after a
    // full one.
    static constexpr Pitch kPitches[] = { { 1, 90 }, { 1, 60 }, { 1, 40 }, { 1, 38 }, { 1, 36 }, { 1, 34 },
                                          { 1, 32 }, { 1, 30 }, { 1, 29 }, { 2, 53 }, { 1, 25 }, { 1, 23 },
                                          { 1, 22 }, { 3, 64 }, { 1, 20 }, { 1, 17 }, { 1, 16 }, { 2, 27 },
                                          { 3, 32 }, { 1, 8 },  { 2, 9 },  { 1, 5 },  { 5, 12 } };
    struct Form
    {
        WF wave;
        double width;
        Osc::TriangleShape shape;
    };
    constexpr auto kAnalog = Osc::TriangleShape::Analog;
    static constexpr Form kForms[] = { { WF::Saw, 0.5, kAnalog },      { WF::Square, 0.5, kAnalog },
                                       { WF::Square, 0.3, kAnalog },   { WF::Square, 0.93, kAnalog },
                                       { WF::Triangle, 0.5, kAnalog }, { WF::Triangle, 0.5, Osc::TriangleShape::Linear } };
    double worst = 0.0;
    for (const Form& form : kForms)
        for (const Pitch& pitch : kPitches)
            for (const bool blocks : { false, true })
            {
                Osc osc;
                osc.prepare(48000.0);
                osc.setWaveform(form.wave);
                osc.setTriangleShape(form.shape);
                osc.setPulseWidth(form.width);
                osc.reset();
                // After the reset: the waveform then has to hold this
                // pitch for a while before it counts as steady.
                osc.setFrequency(48000.0 * pitch.cycles / pitch.samples);
                std::vector<double> y(12288);
                if (blocks)
                    for (size_t at = 0; at < y.size(); at += 96) osc.processBlock(y.data() + at, 96);
                else
                    for (auto& v : y) v = osc.getNextSample();
                const auto period = static_cast<size_t>(pitch.samples);
                for (size_t n = 2048; n + period < y.size(); ++n)
                    worst = std::max(worst, std::abs(y[n + period] - y[n]));
            }
    std::cout << "  table to harmonics, one period apart: " << worst << "\n";
    // The table's stopband, about -127 dB under each harmonic it leaves out.
    EXPECT_LT(worst, 2e-6);
}

// An oscillator is a member of larger objects, by the dozen in an effect
// with one LFO per voice and channel, and those live wherever their owner
// puts them, the stack included. What the sum of harmonics keeps (3.5 KB)
// is therefore on the heap, made by prepare() for an oscillator in MinBLEP
// mode, and the store of pending corrections is two kernels long: with both
// inside it, an oscillator of doubles took 8 KB and two choruses on a
// thread's stack no longer fitted in a megabyte.
DSPARK_TEST(Oscillator_instances_stay_small)
{
    // The store of pending corrections, two kernels and the slots a group
    // may reach beyond them, and 512 bytes for everything else.
    const auto bound = [](size_t sample) {
        return (2 * static_cast<size_t>(MinBlepTable<float>::kTaps) + static_cast<size_t>(MinBlepTable<float>::kStoreMargin))
                   * sample + 512;
    };
    std::cout << "  an oscillator takes " << sizeof(Oscillator<float>) << " bytes in float and "
              << sizeof(Oscillator<double>) << " in double (bounds " << bound(sizeof(float)) << " and "
              << bound(sizeof(double)) << ")\n";
    EXPECT_TRUE(sizeof(Oscillator<float>) <= bound(sizeof(float)));
    EXPECT_TRUE(sizeof(Oscillator<double>) <= bound(sizeof(double)));
    // One that never sees MinBLEP mode keeps nothing more, and still plays;
    // one prepared in it sums its harmonics.
    Oscillator<double> lfo, voice;
    lfo.setAntiAliasing(Oscillator<double>::AntiAliasing::PolyBLEP);
    for (Oscillator<double>* osc : { &lfo, &voice })
    {
        osc->prepare(48000.0);
        osc->setWaveform(Oscillator<double>::Waveform::Saw);
        osc->setFrequency(6000.0);
        osc->reset();
    }
    // Back in MinBLEP mode without a prepare(): on the correction table.
    lfo.setAntiAliasing(Oscillator<double>::AntiAliasing::MinBLEP);
    double apart = 0.0;
    for (int i = 0; i < 4096; ++i)
        apart = std::max(apart, std::abs(lfo.getNextSample() - voice.getNextSample()));
    // The table against the sum: the table's stopband.
    EXPECT_GT(apart, 1e-12);
    EXPECT_LT(apart, 2e-6);
}

// The sum of harmonics has nothing above the kernel's transition band to fold
// back, where the table leaves its stopband: a steady high saw's worst
// inharmonic component, -149 dB through the table at 10 and 14 kHz, goes down
// to what the analysis window resolves. At 3 and 6 kHz and 48 kHz too, where
// harmonics fall on multiples of an eighth of the sample rate and the sum
// keeps them in its second form.
DSPARK_TEST(Oscillator_steady_high_notes_have_no_alias_left)
{
    using WF = Oscillator<double>::Waveform;
    double worst = -400.0;
    for (const double fs : { 44100.0, 48000.0 })
        for (const double hz : { 3000.0, 5000.0, 6000.0, 9000.0, 10000.0, 14000.0 })
        {
            if (hz != 3000.0) worst = std::max(worst, oscillatorFloorDb(WF::Saw, hz, fs));
            worst = std::max(worst, oscillatorFloorDb(WF::Square, hz, fs, 0.25));
        }
    std::cout << "  worst steady high saw/pulse floor " << worst << " dB\n";
    EXPECT_LT(worst, -158.0);
}

// Each harmonic of the sum follows the recurrence of a sinusoid taken every
// four samples, seeded from the phase every so many groups. What it gives
// must not depend on where the seeds fell: a second oscillator set to the
// phase the first has reached is seeded elsewhere, and from there on the
// two write the same waveform. At ordinary pitches, and at pitches where
// harmonics advance by a whole number of half turns in a step, or miss it
// by a billionth: there the plain recurrence cannot hold their frequency
// (its factor is a rounding away from 2), and the sum keeps them as the
// samples they repeat, or as their samples and what they differ by. Pitches
// with eight harmonics at most below the end of the kernel's band, which
// every kernel set writes as their sum (a waveform left on the correction
// table depends, 180 dB down, on where its corrections fell in the store).
DSPARK_TEST(Oscillator_sum_of_harmonics_does_not_depend_on_its_seeding)
{
    using Osc = Oscillator<double>;
    using WF = Osc::Waveform;
    double worst = 0.0;
    for (const double hz : { 3703.0, 4186.01, 3000.0, 3000.0002, 6000.0, 6000.00001, 5512.5 })
        for (const double fs : { 48000.0, 44100.0 })
        {
            Osc first, second;
            for (Osc* osc : { &first, &second })
            {
                osc->prepare(fs);
                osc->setWaveform(WF::Square);
                osc->setPulseWidth(0.3);
                osc->setFrequency(hz);
                osc->reset();
            }
            // Steady, and some way into its groups.
            for (int i = 0; i < 9000 + 37; ++i) (void) first.getNextSample();
            second.setPhase(first.getPhase());
            // The second one is steady from its first discontinuity on.
            for (int i = 0; i < 2048; ++i)
            {
                (void) first.getNextSample();
                (void) second.getNextSample();
            }
            for (int i = 0; i < 6000; ++i)
                worst = std::max(worst, std::abs(first.getNextSample() - second.getNextSample()));
        }
    std::cout << "  the sum of harmonics, two seedings apart: " << worst << "\n";
    EXPECT_LT(worst, 5e-12);
}

// The sum of harmonics is taken in double precision whatever the sample
// type, so a float sample of it carries the rounding of its own conversion
// and nothing else. Taken in float, the rounding of the phasor that every
// step multiplies by left a noise that grew with the number of terms: all
// that is not a harmonic, added up, lay 5 to 8 dB above what the correction
// table leaves at the same pitch.
DSPARK_TEST(Oscillator_steady_float_notes_carry_only_their_own_rounding)
{
    using Osc = Oscillator<float>;
    using WF = Osc::Waveform;
    const auto noiseOf = [](WF wave, float width, double hz, double fs) {
        const double f0 = binPitch(hz, fs);
        Osc osc;
        osc.prepare(fs);
        osc.setWaveform(wave);
        osc.setPulseWidth(width);
        osc.setFrequency(static_cast<float>(f0));
        osc.reset();
        double total = 0.0;
        (void) inharmonicFloorDb([&] { return static_cast<double>(osc.getNextSample()); }, f0, fs, 0.0, true, &total);
        return total;
    };
    double saw = -400.0, square = -400.0, pulse = -400.0, triangle = -400.0;
    for (const double fs : { 44100.0, 48000.0 })
    {
        const double hz = 1760.0 * fs / 48000.0;
        saw = std::max(saw, noiseOf(WF::Saw, 0.5f, hz, fs));
        square = std::max(square, noiseOf(WF::Square, 0.5f, hz, fs));
        pulse = std::max(pulse, noiseOf(WF::Square, 0.1f, hz, fs));
        triangle = std::max(triangle, noiseOf(WF::Triangle, 0.5f, hz, fs));
    }
    std::cout << "  float steady notes, all that is not a harmonic: saw " << saw << " square " << square << " pulse "
              << pulse << " triangle " << triangle << " dB\n";
    // Between what the sum in float left (-130.6, -132.9 and -124.1 dB) and
    // what the correction table leaves where the kernels in use keep a
    // waveform on it at this pitch (-137.2, -140.7 and -130.0 dB); the sum
    // in double precision leaves -141.1, -143.4 and -134.6 dB.
    EXPECT_LT(saw, -135.0);
    EXPECT_LT(square, -138.0);
    EXPECT_LT(pulse, -128.0);
}

// The taps of the residual at a sub-sample position add up to the area
// between the band-limited step and the ideal one, which moves by exactly
// the position: a constant plus it. The kernel as designed misses that by up
// to 1.3e-7, differently at every position, and MinBlepTable::addStepAt()
// adds what brings a correction to its total when asked to (exactTotal: for
// a waveform that integrates). At the rows' own positions and between them.
DSPARK_TEST(MinBlepTable_corrections_add_up_to_their_total_when_asked)
{
    using Tab = MinBlepTable<double>;
    const auto& tab = Tab::instance();
    const auto totalAt = [&](double position, bool exactTotal) {
        std::vector<double> store(static_cast<size_t>(Tab::kTaps + Tab::kStoreMargin), 0.0);
        tab.addStepAt(store.data(), 0, 1.0, position, exactTotal);
        double sum = 0.0;
        for (int j = 0; j < Tab::kTaps; ++j) sum += store[static_cast<size_t>(j)];
        return sum;
    };
    const double first = totalAt(0.0, true), plain = totalAt(0.0, false);
    double worst = 0.0, asDesigned = 0.0;
    for (int quarter = 1; quarter < 4 * Tab::kPhases; ++quarter)
    {
        const double position = 0.25 * quarter / Tab::kPhases;
        worst = std::max(worst, std::abs(totalAt(position, true) - (first + position)));
        asDesigned = std::max(asDesigned, std::abs(totalAt(position, false) - (plain + position)));
    }
    std::cout << "  worst error of a correction's total: " << worst << " (as designed " << asDesigned << ")\n";
    // What is left: each correction takes the addition of its nearest row,
    // and the totals as designed move by up to this much within a row.
    EXPECT_LT(worst, 1e-8);
    // And the kernel as designed is what it was: nothing added to it.
    EXPECT_GT(asDesigned, 5e-8);
}

// The PolyBLEP triangle (TriangleShape::Analog) is its analog curve, the
// leaky integral of the square of 1 and -1 (two exponential arcs a cycle),
// smoothed by a kernel two samples wide and sampled at each sample's own
// phase. The kernel is the parabolic one 3/4 (1 - t^2) mixed with the
// triangular one 1 - |t| by the weight that puts the mixture's zero on the
// lowest odd harmonic whose alias lands at or below 20 kHz, where the
// parabolic kernel's response 3 (sin x - x cos x) / x^3 is negative, and
// by none elsewhere. Every sample, from a reset, after a re-phase and
// re-phased at every sample, is a quadrature of that smoothing written here
// from the definition, to a few parts in 1e8 of full scale.
DSPARK_TEST(Oscillator_polyblep_triangle_is_its_curve_through_the_kernel)
{
    using Osc = Oscillator<double>;
    // Gauss-Legendre on [-1, 1], eight nodes (the positive four).
    static constexpr double kNode[4] = { 0.18343464249564978, 0.525532409916329, 0.7966664774136267,
                                         0.9602898564975362 };
    static constexpr double kWeight[4] = { 0.36268378337836166, 0.3137066458778869, 0.22238103445337443,
                                           0.10122853629037706 };
    const auto weightOf = [](double inc, double fs) {
        // A harmonic at f times the rate folds back to 20 kHz or below from
        // f = low to 2 - low (the whole band under 40 kHz).
        const double low = std::max(0.5, 1.0 - 20000.0 / fs);
        for (int k = 1; k * inc <= 2.0 - low; k += 2)
        {
            const double f = k * inc;
            if (f < low) continue;
            const double x = 2.0 * pi<double> * f;
            const double par = 3.0 * (std::sin(x) - x * std::cos(x)) / (x * x * x);
            const double tri = std::sin(pi<double> * f) / (pi<double> * f);
            return (par < 0.0) ? par / (par - tri * tri) : 0.0;
        }
        return 0.0;
    };
    const auto curveAt = [](double ph, double inc) {
        const double decay = std::log1p(-inc) / inc;   // ln of the leak per unit of phase
        const double q = std::exp(0.5 * decay);
        const double peak = (1.0 - q) / (1.0 + q);
        ph -= std::floor(ph);
        const double v = (ph < 0.5) ? -peak - (1.0 + peak) * std::expm1(ph * decay)
                                    : peak + (1.0 + peak) * std::expm1((ph - 0.5) * decay);
        return v / peak;
    };
    // The integral over the kernel's two samples, cut at its centre and at
    // the curve's corners.
    const auto smoothedAt = [&](double ph, double inc, double b) {
        std::vector<double> cuts { -1.0, 0.0, 1.0 };
        for (double e = std::floor(2.0 * (ph - inc)) * 0.5; e <= ph + inc; e += 0.5)
        {
            const double t = (e - ph) / inc;
            if (t > -1.0 && t < 1.0) cuts.push_back(t);
        }
        std::sort(cuts.begin(), cuts.end());
        double sum = 0.0;
        for (size_t i = 0; i + 1 < cuts.size(); ++i)
        {
            const double mid = 0.5 * (cuts[i] + cuts[i + 1]), half = 0.5 * (cuts[i + 1] - cuts[i]);
            for (size_t j = 0; j < 4; ++j)
                for (const double side : { -1.0, 1.0 })
                {
                    const double t = mid + side * half * kNode[j];
                    const double kernel = (1.0 - b) * 0.75 * (1.0 - t * t) + b * (1.0 - std::abs(t));
                    sum += half * kWeight[j] * kernel * curveAt(ph + t * inc, inc);
                }
        }
        return sum;
    };
    double worst = 0.0;
    int mixed = 0;
    for (const double fs : { 44100.0, 48000.0 })
        for (const double hz : { 1.0, 55.0, 440.0, 1760.0, 7040.0, 9000.0, 13000.0 })
        {
            const double inc = hz / fs, b = weightOf(inc, fs);
            if (b > 0.1) ++mixed;
            const auto setUp = [&](Osc& osc) {
                osc.setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
                osc.prepare(fs);
                osc.setWaveform(Osc::Waveform::Triangle);
                osc.setFrequency(hz);
                osc.reset();
            };
            double off = 0.0;
            for (const double start : { -1.0, 0.3, 0.4999 })
            {
                Osc osc;
                setUp(osc);
                if (start >= 0.0) osc.setPhase(start);
                for (int i = 0; i < 3000; ++i)
                {
                    const double ph = osc.getPhase();
                    off = std::max(off, std::abs(osc.getNextSample() - smoothedAt(ph, inc, b)));
                }
            }
            Osc osc;
            setUp(osc);
            for (int i = 0; i < 500; ++i)
            {
                double ph = 0.1 + 0.6180339887498949 * i;
                ph -= std::floor(ph);
                osc.setPhase(ph);
                off = std::max(off, std::abs(osc.getNextSample() - smoothedAt(ph, inc, b)));
            }
            std::cout << "  PolyBLEP triangle " << hz << " Hz at " << fs << " (weight " << b << "): " << off
                      << " off its curve through the kernel\n";
            worst = std::max(worst, off);
        }
    // Near Nyquist the two halves of the smoothing kernel can both
    // straddle corners. Check the full phase interval at those pitches
    // against the same integral, including the end of the pitch range.
    constexpr double rates[] = { 32000.0, 44100.0, 48000.0, 65536.0, 96000.0, 192000.0 };
    constexpr double steps[] = { 0.25, 0.375, 0.4375, 1013.0 / 2048.0, 0.5 };
    double upper = 0.0;
    for (double fs : rates)
        for (double inc : steps)
        {
            Osc osc;
            osc.setAntiAliasing(Osc::AntiAliasing::PolyBLEP);
            osc.prepare(fs);
            osc.setWaveform(Osc::Waveform::Triangle);
            osc.setFrequency(fs * inc);
            const double b = weightOf(inc, fs);
            for (int j = 0; j < 257; ++j)
            {
                osc.setPhase(static_cast<double>(j) / 257.0);
                const double ref = smoothedAt(osc.getPhase(), inc, b);
                const double sample = osc.getNextSample();
                EXPECT_TRUE(std::isfinite(sample));
                upper = std::max(upper, std::abs(sample - ref));
            }
        }
    std::cout << "  triangle through Nyquist, worst against the integral " << upper << "\n";
    EXPECT_LT(upper, 3e-8);
    EXPECT_LT(worst, 3e-7);
    EXPECT_GT(mixed, 2);
}

// A waveform that integrates its discontinuities turns what their corrections'
// totals are off by into a component at the rate the sub-sample positions
// cycle at, a few Hz to a few hundred below the fundamental: the triangle's
// worst inharmonic component at pitches whose periods are a few hundredths
// of a sample off a whole number, and at others. With the rows at their
// totals it is 11 to 24 dB lower.
DSPARK_TEST(Oscillator_triangle_has_no_component_at_the_rate_of_its_edge_positions)
{
    using Osc = Oscillator<double>;
    double worst = -400.0;
    for (const double hz : { 233.08, 330.0, 404.4, 440.2, 587.33 })
        for (const double fs : { 44100.0, 48000.0 })
        {
            const double f0 = binPitch(hz, fs);
            Osc osc;
            osc.prepare(fs);
            osc.setWaveform(Osc::Waveform::Triangle);
            osc.setFrequency(f0);
            osc.reset();
            const double floor = inharmonicFloorDb([&] { return osc.getNextSample(); }, f0, fs, 0.0, true);
            std::cout << "  triangle " << hz << " Hz at " << fs << ": " << floor << " dB\n";
            worst = std::max(worst, floor);
        }
    EXPECT_LT(worst, -176.0);
}

// The linear triangle (TriangleShape::Linear) under PolyBLEP: straight
// segments from -1 to 1 and back, each corner rounded by the ramp through
// the parabolic kernel 3/4 (1 - t^2) one sample wide on either side, whose
// residual at u samples from the corner is 8 inc (1 - u)^3 (3 + u) / 16 on
// both sides. The analog curve, smoothed by the same kernel below about
// 4 kHz and by its mixture with the triangular one above, lets no more alias
// through at any pitch and far less at 14 kHz; under MinBLEP and under hard
// sync the line keeps the floors of the other waveforms.
DSPARK_TEST(Oscillator_linear_triangle_has_straight_segments_and_rounded_corners)
{
    using Osc = Oscillator<double>;
    using TS = Osc::TriangleShape;
    using AA = Osc::AntiAliasing;
    const auto lineAt = [](double ph, double inc) {
        double y = (ph < 0.5) ? 4.0 * ph - 1.0 : 3.0 - 4.0 * ph;
        for (const double corner : { 0.0, 0.5 })
        {
            double rel = ph - corner;
            if (rel < 0.0) rel += 1.0;
            const double u = std::min(rel, 1.0 - rel) / inc;
            if (u < 1.0)
                y += ((corner == 0.0) ? 8.0 : -8.0) * inc * (1.0 - u) * (1.0 - u) * (1.0 - u) * (3.0 + u) / 16.0;
        }
        return y;
    };
    double off = 0.0;
    for (const double hz : { 1.0, 440.0, 1234.5, 7040.0, 13000.0 })
        for (const double start : { 0.0, 0.3 })
        {
            Osc osc;
            osc.setAntiAliasing(AA::PolyBLEP);
            osc.prepare(48000.0);
            osc.setWaveform(Osc::Waveform::Triangle);
            osc.setTriangleShape(TS::Linear);
            osc.setFrequency(hz);
            osc.reset();
            osc.setPhase(start);
            for (int i = 0; i < 6000; ++i)
            {
                const double ph = osc.getPhase();
                off = std::max(off, std::abs(osc.getNextSample() - lineAt(ph, hz / 48000.0)));
            }
        }
    std::cout << "  linear triangle off its closed form: " << off << "\n";
    EXPECT_LT(off, 1e-12);

    const auto floorOf = [](TS shape, AA mode, double hz, double fs, double sync) {
        const double f0 = binPitch(hz, fs);
        Osc osc;
        osc.setAntiAliasing(mode);
        osc.prepare(fs);
        osc.setWaveform(Osc::Waveform::Triangle);
        osc.setTriangleShape(shape);
        osc.setFrequency(f0);
        osc.setSyncRatio(sync);
        osc.reset();
        return inharmonicFloorDb([&] { return osc.getNextSample(); }, f0, fs);
    };
    double above = -400.0, high = 400.0;
    for (const double fs : { 44100.0, 48000.0 })
        for (const double hz : { 110.0, 440.0, 1760.0, 3520.0, 7040.0, 10560.0, 14000.0 })
        {
            const double analog = floorOf(TS::Analog, AA::PolyBLEP, hz, fs, 0.0);
            const double line = floorOf(TS::Linear, AA::PolyBLEP, hz, fs, 0.0);
            std::cout << "  PolyBLEP triangle " << hz << " Hz at " << fs << ": analog " << analog << " dB, linear "
                      << line << " dB\n";
            above = std::max(above, analog - line);
            if (hz == 14000.0) high = std::min(high, line - analog);
        }
    EXPECT_LT(above, 0.2);
    EXPECT_GT(high, 15.0);
    double table = -400.0, synced = -400.0;
    for (const double fs : { 44100.0, 48000.0 })
        for (const double hz : { 110.0, 440.0, 1000.0, 2500.0, 5000.0, 9000.0, 14000.0 })
            table = std::max(table, floorOf(TS::Linear, AA::MinBLEP, hz, fs, 0.0));
    for (const double hz : { 220.0, 880.0, 2500.0 })
        for (const double ratio : { 1.5, 2.7, 4.3 })
            synced = std::max(synced, floorOf(TS::Linear, AA::MinBLEP, hz, 48000.0, ratio));
    std::cout << "  linear triangle, worst MinBLEP floor " << table << " dB, synced " << synced << " dB\n";
    EXPECT_LT(table, -135.0);
    EXPECT_LT(synced, -130.0);
}

// The linear triangle on the correction table is its segments read
// dcDelay() samples late plus the delayed minBLAMP of every corner (see
// MinBlepTable::addDelayedRampAt()). Read late as the pitch was played: a
// step of the pitch, a vibrato and a step every sample give the samples
// rebuilt here from the phases the oscillator went through and the table
// alone. (Read late at the increment of the moment, a step from 110 to
// 330 Hz put 0.057 on the next three samples.) The table adds a kernel in
// groups of slots counted from the store's slot 0, bit for bit alike only
// at the same place in a group (see
// MinBlepTable_addStepAt_adds_the_residual_at_every_slot), and the
// oscillator's store counts its slots from where it last emptied: each
// rebuilt sample may differ from the oscillator's by how far the kernels of
// the corrections on it differ between the places in a group, worked out
// here for every corner, and by nothing more.
DSPARK_TEST(Oscillator_linear_triangle_on_the_table_is_read_late_as_it_was_played)
{
    using Osc = Oscillator<double>;
    using Tab = MinBlepTable<double>;
    const auto& tab = Tab::instance();
    const double delay = tab.dcDelay();
    // The history the oscillator reads late keeps four samples.
    EXPECT_TRUE(delay >= 3.0 && delay < 4.0);
    constexpr int kN = 4000;
    Osc osc;
    osc.prepare(48000.0);
    osc.setWaveform(Osc::Waveform::Triangle);
    osc.setTriangleShape(Osc::TriangleShape::Linear);
    osc.setFrequency(110.0);
    osc.reset();
    // Below 533 Hz the waveform stays on the table (see enterHarmonic()).
    std::vector<double> ph(kN + 1), y(kN);
    for (int i = 0; i < kN; ++i)
    {
        double f = 110.0;
        if (i >= 1000) f = 330.0;
        if (i >= 1777) f = 147.0;
        if (i >= 2500) f = 220.0 * (1.0 + 0.05 * std::sin(0.01 * i));
        if (i >= 3300) f = (i % 2 == 0) ? 260.0 : 300.0;
        osc.setFrequency(f);
        ph[static_cast<size_t>(i)] = osc.getPhase();
        y[static_cast<size_t>(i)] = osc.getNextSample();
    }
    ph[static_cast<size_t>(kN)] = osc.getPhase();
    const auto stepOf = [&](int i) {
        double d = ph[static_cast<size_t>(i + 1)] - ph[static_cast<size_t>(i)];
        return (d < 0.0) ? d + 1.0 : d;
    };
    std::vector<double> store(static_cast<size_t>(kN + 2 * Tab::kTaps + 4 * Tab::kStoreMargin), 0.0);
    std::vector<double> slack(store.size(), 0.0);
    constexpr int kGroup = detail::kBlepGroup<double>;
    std::vector<double> scratch(static_cast<size_t>(Tab::kTaps + 4 * Tab::kStoreMargin + kGroup));
    std::array<double, Tab::kTaps> lo {}, hi {};
    const auto corner = [&](int at, double jump, double frac) {
        tab.addDelayedRampAt(store.data(), at, jump, frac);
        lo.fill(1.0e300);
        hi.fill(-1.0e300);
        for (int place = 0; place < kGroup; ++place)
        {
            std::fill(scratch.begin(), scratch.end(), 0.0);
            tab.addDelayedRampAt(scratch.data(), place, jump, frac);
            for (int j = 0; j < Tab::kTaps; ++j)
            {
                const double v = scratch[static_cast<size_t>(place + j)];
                lo[static_cast<size_t>(j)] = std::min(lo[static_cast<size_t>(j)], v);
                hi[static_cast<size_t>(j)] = std::max(hi[static_cast<size_t>(j)], v);
            }
        }
        for (int j = 0; j < Tab::kTaps; ++j)
            slack[static_cast<size_t>(at + j)] += hi[static_cast<size_t>(j)] - lo[static_cast<size_t>(j)];
    };
    double off = 0.0, allowed = 0.0, beyond = 0.0;
    for (int i = 0; i < kN; ++i)
    {
        const double now = ph[static_cast<size_t>(i)], inc = stepOf(i);
        if (i >= 4)
        {
            double rest = stepOf(i - 4) * (delay - 3.0);
            double late = ph[static_cast<size_t>(i - 3)] - rest;
            if (late < 0.0) late += 1.0;
            const double naive = (late < 0.5) ? 4.0 * late - 1.0 : 3.0 - 4.0 * late;
            // The corrections of the corners before the record started have
            // run out by then.
            if (i >= 2 * Tab::kTaps)
            {
                const double d = std::abs(y[static_cast<size_t>(i)] - (naive + store[static_cast<size_t>(i)]));
                off = std::max(off, d);
                allowed = std::max(allowed, slack[static_cast<size_t>(i)]);
                beyond = std::max(beyond, d - slack[static_cast<size_t>(i)]);
            }
        }
        // The corner's place in the interval as the oscillator works it out:
        // times the reciprocal of the increment.
        const double next = now + inc, perCycle = 1.0 / inc;
        if (now < 0.5 && next >= 0.5) corner(i + 1, -8.0 * inc, (next - 0.5) * perCycle);
        if (now >= 0.5 && next >= 1.0) corner(i + 1, 8.0 * inc, (next - 1.0) * perCycle);
    }
    std::cout << "  linear triangle on the table, off its rebuilt samples: " << off << " (the kernels' places in a group "
              << allowed << "), beyond them " << beyond << "\n";
    // Rounding of the sums alone beyond the places in a group, and those
    // places a few parts in 10^11 of the corrections.
    EXPECT_LT(beyond, 1e-14);
    EXPECT_LT(allowed, 1e-10);
}

// Under hard sync the sine and the linear triangle are the slave's waveform
// read dcDelay() samples late plus the delayed corrections of every reset
// (its jump and its kink) and of every corner of the triangle (see
// MinBlepTable::addDelayedStepAt() and addDelayedRampAt()). Read late as
// the slave was played: with the master's pitch and the ratio stepping,
// gliding and changing on every sample, and with two resets inside the
// delay, the samples are those rebuilt here from the phases the master went
// through, the slave's that follow from them and the table alone, the first
// four from the start of the stream among them. (Read at the slave's phase
// and increment of the moment, the samples after a change of pitch or of
// ratio were not the waveform that had been played.) The kernels' places in
// a group are allowed for as in
// Oscillator_linear_triangle_on_the_table_is_read_late_as_it_was_played.
DSPARK_TEST(Oscillator_synced_sine_and_linear_triangle_are_read_late_as_they_were_played)
{
    using Osc = Oscillator<double>;
    using Tab = MinBlepTable<double>;
    const auto& tab = Tab::instance();
    const double delay = tab.dcDelay();
    // The history the oscillator reads late keeps four samples.
    EXPECT_TRUE(delay > 3.0 && delay < 4.0);
    // How far through a step the instant lies that the sample four on reads.
    const double spot = 4.0 - delay;
    constexpr int kN = 7000;
    constexpr int kGroup = detail::kBlepGroup<double>;
    const auto lineOf = [](double p) { return (p < 0.5) ? 4.0 * p - 1.0 : 3.0 - 4.0 * p; };
    for (const bool line : { false, true })
    {
        Osc osc;
        osc.prepare(48000.0);
        osc.setWaveform(line ? Osc::Waveform::Triangle : Osc::Waveform::Sine);
        if (line) osc.setTriangleShape(Osc::TriangleShape::Linear);
        osc.setFrequency(220.0);
        osc.setSyncRatio(2.7);
        osc.reset();
        std::vector<double> ph(kN + 1), ratio(kN), y(kN);
        for (int i = 0; i < kN; ++i)
        {
            // A step of the master, a step of the ratio, a vibrato, a glide
            // of the ratio, a pitch that changes on every sample, a slave
            // near the top of the band and a master with two resets inside
            // the delay.
            double f = 220.0, r = 2.7;
            if (i >= 1000) f = 660.0;
            if (i >= 1700) r = 1.63;
            if (i >= 2400) f = 440.0 * (1.0 + 0.05 * std::sin(0.01 * i));
            if (i >= 3200) r = 3.1 + 1.2 * std::sin(0.003 * i);
            if (i >= 4200)
            {
                f = (i % 2 == 0) ? 2500.0 : 2900.0;
                r = 2.2;
            }
            if (i >= 5000) f = 9000.0;
            if (i >= 6000)
            {
                f = 16500.0 + 300.0 * std::sin(0.02 * i);
                r = 1.3;
            }
            osc.setFrequency(f);
            osc.setSyncRatio(r);
            ph[static_cast<size_t>(i)] = osc.getPhase();
            ratio[static_cast<size_t>(i)] = r;
            y[static_cast<size_t>(i)] = osc.getNextSample();
        }
        ph[static_cast<size_t>(kN)] = osc.getPhase();
        const auto stepOf = [&](int i) {
            double d = ph[static_cast<size_t>(i + 1)] - ph[static_cast<size_t>(i)];
            return (d < 0.0) ? d + 1.0 : d;
        };
        std::vector<double> store(static_cast<size_t>(kN + 2 * Tab::kTaps + 4 * Tab::kStoreMargin), 0.0);
        std::vector<double> slack(store.size(), 0.0);
        std::vector<double> scratch(static_cast<size_t>(Tab::kTaps + 4 * Tab::kStoreMargin + kGroup));
        std::array<double, Tab::kTaps> lo {}, hi {};
        // How far apart a correction's kernel is from one place in a group
        // to another, on every slot it reaches.
        const auto spread = [&](int at, const auto& add) {
            lo.fill(1.0e300);
            hi.fill(-1.0e300);
            for (int place = 0; place < kGroup; ++place)
            {
                std::fill(scratch.begin(), scratch.end(), 0.0);
                add(scratch.data(), place);
                for (int j = 0; j < Tab::kTaps; ++j)
                {
                    const double v = scratch[static_cast<size_t>(place + j)];
                    lo[static_cast<size_t>(j)] = std::min(lo[static_cast<size_t>(j)], v);
                    hi[static_cast<size_t>(j)] = std::max(hi[static_cast<size_t>(j)], v);
                }
            }
            for (int j = 0; j < Tab::kTaps; ++j)
                slack[static_cast<size_t>(at + j)] += hi[static_cast<size_t>(j)] - lo[static_cast<size_t>(j)];
        };
        const auto ramp = [&](int at, double slopeJump, double frac) {
            tab.addDelayedRampAt(store.data(), at, slopeJump, frac);
            spread(at, [&](double* to, int place) { tab.addDelayedRampAt(to, place, slopeJump, frac); });
        };
        const auto step = [&](int at, double jump, double frac) {
            tab.addDelayedStepAt(store.data(), at, jump, frac);
            spread(at, [&](double* to, int place) { tab.addDelayedStepAt(to, place, jump, frac); });
        };
        // The slave's phase at the instant each sample reads, kept by the
        // step that holds that instant; the first four from the stream's
        // start, the slave continued backwards from its phase.
        std::vector<double> late(kN);
        const double first = std::min(stepOf(0) * ratio[0], 0.5);
        double slave = 0.0, off = 0.0, allowed = 0.0, beyond = 0.0;
        for (int i = 0; i < kN; ++i)
        {
            const double now = ph[static_cast<size_t>(i)], inc = stepOf(i);
            const double slaveInc = std::min(inc * ratio[static_cast<size_t>(i)], 0.5);
            double lateNow;
            if (i >= 4)
            {
                lateNow = late[static_cast<size_t>(i - 4)];
            }
            else
            {
                lateNow = -first * (delay - static_cast<double>(i));
                lateNow -= std::floor(lateNow);
            }
            const double naive = line ? lineOf(lateNow) : fastSin(lateNow * twoPi<double>);
            const double d = std::abs(y[static_cast<size_t>(i)] - (naive + store[static_cast<size_t>(i)]));
            off = std::max(off, d);
            allowed = std::max(allowed, slack[static_cast<size_t>(i)]);
            beyond = std::max(beyond, d - slack[static_cast<size_t>(i)]);
            // The step to the next sample: the master's reset, if it holds
            // one, at alphaSync of it.
            const bool wrap = now + inc >= 1.0;
            const double alphaSync = wrap ? (1.0 - now) / inc : 2.0;
            const double slaveOld = slave;
            slave += slaveInc;
            double at = (spot < alphaSync) ? slaveOld + spot * slaveInc : (spot - alphaSync) * slaveInc;
            if (at >= 1.0) at -= 1.0;
            late[static_cast<size_t>(i)] = at;
            if (line)
            {
                // The triangle's corners before the reset.
                const auto corner = [&](double where, double slopeJump) {
                    const double alphaEdge = (where - slaveOld) / slaveInc;
                    if (alphaEdge <= alphaSync && alphaEdge <= 1.0) ramp(i + 1, slopeJump, 1.0 - alphaEdge);
                };
                if (slaveOld < 0.5 && slave >= 0.5) corner(0.5, -8.0 * slaveInc);
                if (slave >= 1.0) corner(1.0, 8.0 * slaveInc);
            }
            if (slave >= 1.0) slave -= 1.0;
            if (wrap)
            {
                // The reset: the jump to the waveform's start and the change
                // of slope there.
                double atJump = slaveOld + alphaSync * slaveInc;
                atJump -= std::floor(atJump);
                double jump, slopeJump;
                if (line)
                {
                    jump = lineOf(0.0) - lineOf(atJump);
                    slopeJump = (atJump < 0.5) ? 0.0 : 8.0 * slaveInc;
                }
                else
                {
                    jump = fastSin(0.0 * twoPi<double>) - fastSin(atJump * twoPi<double>);
                    slopeJump = twoPi<double> * slaveInc * (1.0 - std::cos(twoPi<double> * atJump));
                }
                step(i + 1, jump, 1.0 - alphaSync);
                ramp(i + 1, slopeJump, 1.0 - alphaSync);
                slave = (ph[static_cast<size_t>(i + 1)] / std::max(inc, 1e-12)) * slaveInc;
                slave -= std::floor(slave);
            }
        }
        std::cout << "  synced " << (line ? "linear triangle" : "sine") << ", off its rebuilt samples: " << off
                  << " (the kernels' places in a group " << allowed << "), beyond them " << beyond << "\n";
        // Rounding of the phases and of the sums alone beyond the places in
        // a group, and those places far below what a late phase read at the
        // wrong increment puts on a sample (0.05 and more).
        EXPECT_LT(beyond, 1e-13);
        EXPECT_LT(allowed, 1e-7);
    }
}

namespace {

// Mismatches of the blocks against the samples under hard sync for the
// waveform `kind` (0 the sine, 1 the saw, 2 the pulse, 3 the triangle's
// curve, 4 its straight segments) from the pitch `frequency` and the ratio
// `ratio`: processBlock() against getNextSample() in one round, and
// processBlock() with a frequency for each sample against setFrequency() and
// getNextSample() in the next, with the pitch, the ratio, the pulse width and
// the waveform itself changed between blocks, and among the frequencies of a
// block a pitch of zero (the sync ends there and comes back), one beyond
// Nyquist and one that is not a number. With `leaves`, every other change of
// the ratio takes it below one: the sync ends for some blocks, which the
// waveform then plays by itself, and comes back. The state they leave is
// compared after every block.
template <typename T>
[[nodiscard]] long syncBlockMismatches(int kind, typename Oscillator<T>::AntiAliasing mode,
                                       typename Oscillator<T>::AntiAliasing syncMode, double frequency, double ratio,
                                       double width, bool leaves)
{
    using Osc = Oscillator<T>;
    using WF = typename Osc::Waveform;
    using TS = typename Osc::TriangleShape;
    static constexpr WF kWaves[] = { WF::Sine, WF::Saw, WF::Square, WF::Triangle, WF::Triangle };
    const auto play = [](Osc& o, int which) {
        o.setWaveform(kWaves[which]);
        o.setTriangleShape(which == 4 ? TS::Linear : TS::Analog);
    };
    Osc single, blocked;
    for (Osc* o : { &single, &blocked })
    {
        o->prepare(48000.0);
        play(*o, kind);
        o->setAntiAliasing(mode);
        o->setSyncAntiAliasing(syncMode);
        o->setPulseWidth(static_cast<T>(width));
        o->setFrequency(static_cast<T>(frequency));
        o->setSyncRatio(static_cast<T>(ratio));
        o->reset();
    }
    static constexpr int kLengths[] = { 1, 2, 3, 16, 17, 64, 129, 300, 5, 1000, 31, 32, 33 };
    std::vector<T> a, b, hz;
    long bad = 0;
    int step = 0, playing = kind;
    for (int round = 0; round < 4; ++round)
        for (const int n : kLengths)
        {
            ++step;
            for (Osc* o : { &single, &blocked })
            {
                if (step % 4 == 2) o->setFrequency(static_cast<T>(frequency * (1.0 + 0.2 * std::sin(0.9 * step))));
                // The ratio moves and stays above the least one that syncs.
                if (step % 5 == 1)
                    o->setSyncRatio((leaves && step % 10 == 1)
                                        ? T(0.5)
                                        : static_cast<T>(1.05 + (ratio - 1.05) * (1.0 + 0.37 * std::sin(1.1 * step))));
                if (step % 7 == 3)
                    o->setPulseWidth(static_cast<T>(std::clamp(width + 0.3 * std::sin(1.3 * step), 0.02, 0.98)));
                if (step % 9 == 4) play(*o, (playing + 1) % 5);
            }
            if (step % 9 == 4) playing = (playing + 1) % 5;
            const auto size = static_cast<size_t>(n);
            a.assign(size, T(0));
            b.assign(size, T(0));
            if ((round & 1) == 0)
            {
                for (auto& v : a) v = single.getNextSample();
                blocked.processBlock(b.data(), b.size());
            }
            else
            {
                hz.assign(size, T(0));
                for (size_t j = 0; j < size; ++j)
                {
                    const double at = static_cast<double>(step) * 37.0 + static_cast<double>(j);
                    double f = frequency * (1.0 + 0.05 * std::sin(0.11 * at)) * (1.0 + 0.0002 * static_cast<double>(j));
                    if (j % 71 == 29) f = 48000.0;
                    if (step % 3 == 0 && j == size / 2) f = 0.0;
                    hz[j] = (j % 53 == 11) ? std::numeric_limits<T>::quiet_NaN() : static_cast<T>(f);
                }
                for (size_t j = 0; j < size; ++j)
                {
                    single.setFrequency(hz[j]);
                    a[j] = single.getNextSample();
                }
                blocked.processBlock(b.data(), b.size(), hz.data());
            }
            for (size_t j = 0; j < size; ++j)
                if (sampleBits(a[j]) != sampleBits(b[j])) ++bad;
            if (sampleBits(single.getPhase()) != sampleBits(blocked.getPhase())) ++bad;
            if (sampleBits(single.getFrequency()) != sampleBits(blocked.getFrequency())) ++bad;
            if (sampleBits(single.getNextSample()) != sampleBits(blocked.getNextSample())) ++bad;
        }
    if (bad != 0)
        std::cout << "  synced block differs: kind " << kind << " mode " << static_cast<int>(mode) << " sync mode "
                  << static_cast<int>(syncMode) << " f " << frequency << " ratio " << ratio << " width " << width
                  << " leaves " << leaves << " bytes " << sizeof(T) << ": " << bad << "\n";
    return bad;
}

template <typename T>
[[nodiscard]] long syncBlockMismatchesOverTheRange(bool leaves)
{
    using AA = typename Oscillator<T>::AntiAliasing;
    // A slow master under a fast slave, the usual ratios, a slave held at
    // Nyquist and a master near it.
    static constexpr double kNotes[][2] = { { 20.0, 30.0 },  { 110.0, 1.5 },   { 330.0, 2.7 },  { 1760.0, 4.3 },
                                            { 3520.0, 6.5 }, { 9000.0, 2.2 },  { 15000.0, 3.0 } };
    long bad = 0;
    for (int kind = 0; kind < 5; ++kind)
        for (const AA mode : { AA::MinBLEP, AA::PolyBLEP })
            for (const AA syncMode : { AA::MinBLEP, AA::PolyBLEP })
                for (const auto& note : kNotes)
                    for (const double width : { 0.5, 0.12 })
                    {
                        if (width != 0.5 && kind != 2) continue;
                        bad += syncBlockMismatches<T>(kind, mode, syncMode, note[0], note[1], width, leaves);
                    }
    return bad;
}

} // namespace

// Under hard sync processBlock() runs the slave's step in a loop of its own
// for each waveform, with the two phases, the triangle's integrator and the
// place in the correction store in registers, and processBlock() with
// frequencies takes each sample's increments without a call of
// setFrequency(). Both must give what getNextSample() gives (after
// setFrequency() for the second), bit for bit, and leave the same state:
// every waveform and both corrections, of the free-running waveforms and of
// the sync, slow and fast masters, a slave held
// at Nyquist, parameters and the waveform changed between blocks, a pitch of
// zero, one beyond Nyquist and one that is not a number inside a block; on
// both kernel sets, each compared with its own per-sample path.
DSPARK_TEST(Oscillator_hard_sync_blocks_match_getNextSample_bit_for_bit)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        bad += syncBlockMismatchesOverTheRange<float>(false);
        bad += syncBlockMismatchesOverTheRange<double>(false);
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

// The same streams with the ratio taken below one on every other change of
// it: hard sync ends, the waveform plays by itself for some blocks from the
// state the sync left (the corrections still pending in the store, the
// triangle's integrator, the phases read late) and the sync comes back.
// processBlock() and processBlock() with frequencies must go on giving what
// getNextSample() gives, bit for bit, across both changes.
DSPARK_TEST(Oscillator_blocks_match_getNextSample_when_hard_sync_ends_and_comes_back)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        bad += syncBlockMismatchesOverTheRange<float>(true);
        bad += syncBlockMismatchesOverTheRange<double>(true);
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

// The synced square's duty-cycle DC, which the triangle's integrator takes
// out of its drive, is kept current for the Triangle alone: a pitch and a
// ratio that moved while another waveform played under hard sync must not
// leave the Triangle that comes in afterwards with the DC of the ratio
// before (0.11 at 2.7 against 0.33 at 1.5: an offset of most of full scale
// on the triangle). Moved by the setters and inside processBlock() with
// frequencies.
DSPARK_TEST(Oscillator_sync_triangle_coming_in_after_a_moved_ratio_is_dc_free)
{
    using Osc = Oscillator<float>;
    for (const bool blocks : { false, true })
    {
        Osc osc;
        osc.prepare(48000.0);
        osc.setWaveform(Osc::Waveform::Saw);
        osc.setFrequency(440.0f);
        osc.setSyncRatio(2.7f);
        osc.reset();
        std::vector<float> out(512, 0.0f), hz(512, 300.0f);
        for (auto& v : out) v = osc.getNextSample();
        // The saw goes on while the ratio and the pitch move.
        osc.setSyncRatio(1.5f);
        if (blocks)
        {
            osc.processBlock(out.data(), out.size(), hz.data());
        }
        else
        {
            osc.setFrequency(300.0f);
            for (auto& v : out) v = osc.getNextSample();
        }
        osc.setWaveform(Osc::Waveform::Triangle);
        // The integrator settles from the saw's last value, then 300 whole
        // cycles of the master.
        for (int i = 0; i < 9600; ++i) (void) osc.getNextSample();
        double dc = 0.0;
        bool finite = true;
        constexpr int kN = 48000;
        for (int i = 0; i < kN; ++i)
        {
            const float v = osc.getNextSample();
            if (!std::isfinite(v)) finite = false;
            dc += v;
        }
        std::cout << "  triangle coming in under sync, pitch and ratio moved by " << (blocks ? "a block" : "the setters")
                  << ": mean " << dc / kN << "\n";
        EXPECT_TRUE(finite);
        EXPECT_LT(std::abs(dc / kN), 0.01);
    }
}

// MinBlepTable::addStepAt() adds its kernel in whole 32-byte groups counted
// from the store's slot 0, as many for every correction: whatever slot it
// starts at, the kTaps slots must receive jump * residual(j + frac) and the
// slots around them must keep their values. An event older than a sample
// (frac >= 1) takes the taps from there on. Both kernel sets.
DSPARK_TEST(MinBlepTable_addStepAt_adds_the_residual_at_every_slot)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    long bad = 0;
    double worst = 0.0, apart = 0.0;
    const auto each = [&](auto zero) {
        using S = decltype(zero);
        (void) zero;
        using Tab = MinBlepTable<S>;
        const auto& tab = Tab::instance();
        constexpr int kTaps = Tab::kTaps, kMargin = Tab::kStoreMargin;
        const S jump = S(-2);
        for (const double frac : { 0.0, 1.0 / 256.0, 0.3, 0.5, 0.71828, 0.999999, 1.0, 5.25, 127.5 })
            for (int slot = 0; slot < 2 * kMargin; ++slot)
            {
                // A store with a mark in every slot, so that a slot written
                // outside the kernel's span shows.
                std::vector<S> store(static_cast<size_t>(kTaps + 4 * kMargin));
                for (size_t k = 0; k < store.size(); ++k) store[k] = static_cast<S>(0.25 + 0.001 * static_cast<double>(k));
                const std::vector<S> before = store;
                tab.addStepAt(store.data(), slot, jump, frac);
                for (size_t k = 0; k < store.size(); ++k)
                {
                    // The reference is the double table at the exact time: a
                    // float time would round the position itself.
                    const auto tap = static_cast<long>(k) - slot;
                    const double t = static_cast<double>(tap) + frac;
                    const double added = (tap >= 0 && tap < kTaps && t < kTaps)
                        ? static_cast<double>(jump) * MinBlepTable<double>::instance().residual(t) : 0.0;
                    const double error = std::abs(static_cast<double>(store[k]) - (static_cast<double>(before[k]) + added));
                    worst = std::max(worst, error);
                    if (added == 0.0 && store[k] != before[k]) ++bad;
                }
                // The ring form adds the same kernel (its taps interpolated
                // as at slot 0; see addStepAt()).
                std::vector<S> ring(static_cast<size_t>(kTaps), S(0)), linear(static_cast<size_t>(kTaps + 4 * kMargin), S(0));
                tab.addStep(ring.data(), 0, jump, static_cast<S>(frac));
                tab.addStepAt(linear.data(), slot, jump, static_cast<double>(static_cast<S>(frac)));
                for (int k = 0; k < kTaps; ++k)
                {
                    const S a = ring[static_cast<size_t>(k)], b = linear[static_cast<size_t>(slot + k)];
                    apart = std::max(apart, static_cast<double>(std::abs(a - b)));
                    if (slot % detail::kBlepGroup<S> == 0 && sampleBits(a) != sampleBits(b)) ++bad;
                }
            }
    };
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        each(0.0f);
        each(0.0);
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
    // Rounding of a float sum next to 0.4, and the lower order of
    // interpolation along the kernel.
    std::cout << "  addStepAt against the residual " << worst << ", between slots " << apart << "\n";
    EXPECT_LT(worst, 4e-7);
    EXPECT_LT(apart, 4e-7);
}

// A correction is written around its row's own value (the row's slope and
// curvature come on top with the position's weights), so that it has the
// amplitude of its discontinuity exactly. Weights applied to rows would
// scale every correction by a rounding of their own, a gain that changes
// from one discontinuity to the next: noise under the float waveforms, most
// of all under the triangle, whose integrator keeps it. The float waveforms'
// worst inharmonic component at low pitches, where the corrections are few
// and nothing else is in the way.
DSPARK_TEST(Oscillator_float_waveforms_keep_their_floor_at_low_pitch)
{
    using Osc = Oscillator<float>;
    using WF = Osc::Waveform;
    const auto floorOf = [](WF wave, double hz, double fs) {
        const double f0 = binPitch(hz, fs);
        Osc osc;
        osc.prepare(fs);
        osc.setWaveform(wave);
        osc.setFrequency(static_cast<float>(f0));
        osc.reset();
        return inharmonicFloorDb([&] { return static_cast<double>(osc.getNextSample()); }, f0, fs, 0.0, true);
    };
    const double triangle = std::max(floorOf(WF::Triangle, 404.4, 44100.0), floorOf(WF::Triangle, 440.2, 48000.0));
    const double saw = std::max(floorOf(WF::Saw, 109.9, 48000.0), floorOf(WF::Saw, 440.2, 48000.0));
    const double square = std::max(floorOf(WF::Square, 109.9, 48000.0), floorOf(WF::Square, 440.2, 48000.0));
    std::cout << "  float floors at low pitch: triangle " << triangle << " saw " << saw << " square " << square << " dB\n";
    EXPECT_LT(triangle, -166.0);
    EXPECT_LT(saw, -167.0);
    EXPECT_LT(square, -168.0);
}

// The kernels that write a stretch of samples over the correction store step
// their phase lanes as integers, in units of the phase grid: every sample
// of the saw must equal, bit for bit, the one the per-sample recursion gives
// in doubles (and the pulse's level over its slots the plain sum),
// for every length, every place of the first slot in its group of the store
// and increments up to half a cycle, on both kernel sets. The closed-form ramps
// of the stretches without corrections too.
DSPARK_TEST(MinBlepTable_block_kernels_match_the_per_sample_recursion)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    uint32_t seed = 0x1234567u;
    const auto uniform = [&seed]() noexcept {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>(seed >> 8) * (1.0 / 16777216.0) * 2.0 - 1.0;
    };
    constexpr double kGrid = 4503599627370496.0;   // 2^52
    long bad = 0;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        for (int n = 0; n <= 41; ++n)
        {
            const auto count = static_cast<size_t>(n);
            // A phase and an increment on the phase grid, as the oscillator
            // keeps them, in units of it.
            const auto phaseUnits = static_cast<std::uint64_t>((0.5 + 0.5 * uniform()) * 0.999 * kGrid);
            const auto stepUnits = (n % 3 == 0) ? static_cast<std::uint64_t>(0.5 * kGrid)
                                                : static_cast<std::uint64_t>((0.5 + 0.5 * uniform()) * 0.5 * kGrid);
            const double ph = static_cast<double>(phaseUnits) / kGrid, inc = static_cast<double>(stepUnits) / kGrid;
            std::uint64_t steps[8];
            for (std::uint64_t k = 0; k < 8; ++k) steps[k] = k * stepUnits;
            const double v0 = std::floor(uniform() * 0.4 * kGrid) / kGrid;
            const double dv = std::floor((0.5 + 0.5 * uniform()) * 0.01 * kGrid) / kGrid;
            const auto each = [&](auto zero) {
                using S = decltype(zero);
                (void) zero;
                const auto differ = [&](const std::vector<S>& x, const std::vector<S>& y) {
                    for (size_t i = 0; i < count; ++i)
                        if (sampleBits(x[i]) != sampleBits(y[i])) ++bad;
                };
                const auto off = static_cast<S>(0.01 * uniform());
                std::vector<S> out(count), want(count);
                for (int shift = 0; shift < 9; ++shift)
                {
                    // The store's slots from `shift` on, with a group to
                    // spare on either side for the kernels to read.
                    std::vector<S> store(count + 32);
                    for (auto& v : store) v = static_cast<S>(uniform());
                    const S* const slots = store.data() + 8 + shift;

                    double p = ph;
                    for (size_t i = 0; i < count; ++i)
                    {
                        want[i] = (static_cast<S>(2.0 * p - 1.0) + slots[i]) - off;
                        p += inc;
                        if (p >= 1.0) p -= 1.0;
                    }
                    // From the first slot on, and in the store's groups
                    // from every place the first slot can have in one.
                    for (int lead = 0; lead < detail::kBlepGroup<S>; ++lead)
                    {
                        detail::sawOverBlepStore(out.data(), slots, n, phaseUnits, stepUnits, steps, off, lead);
                        differ(out, want);
                    }

                    // The pulse between two of its edges: a level.
                    const S level = (shift % 2 == 0) ? S(1) : S(-1);
                    for (size_t i = 0; i < count; ++i)
                        want[i] = (level + slots[i]) - off;
                    for (int lead = 0; lead < detail::kBlepGroup<S>; ++lead)
                    {
                        detail::levelOverBlepStore(out.data(), slots, n, level, off, lead);
                        differ(out, want);
                    }
                }

                detail::rampBlock(out.data(), n, v0, dv);
                for (size_t i = 0; i < count; ++i)
                    want[i] = static_cast<S>(v0 + static_cast<double>(i) * dv);
                differ(out, want);

                detail::rampMinusOffset(out.data(), n, v0, dv, off);
                for (size_t i = 0; i < count; ++i)
                    want[i] = static_cast<S>(v0 + static_cast<double>(i) * dv) - off;
                differ(out, want);

                // A level with no correction pending.
                std::fill(out.begin(), out.end(), S(0));
                detail::fillBlep(out.data(), n, off);
                std::fill(want.begin(), want.end(), off);
                differ(out, want);
            };
            each(0.0f);
            each(0.0);
        }
    }
    simd::setRuntimeDispatch(dispatch);
    EXPECT_EQ(bad, 0L);
}

// ============================================================================
// WavetableBank
// ============================================================================

DSPARK_TEST(WavetableBank_builtins_have_their_frames)
{
    using B = WavetableBank;
    EXPECT_EQ(B::builtin(B::Builtin::Basic).getNumFrames(), 6);
    EXPECT_EQ(B::builtin(B::Builtin::Harmonic).getNumFrames(), 8);
    EXPECT_EQ(B::builtin(B::Builtin::Formant).getNumFrames(), 9);
    EXPECT_EQ(B::builtin(B::Builtin::Fm).getNumFrames(), 8);
    EXPECT_EQ(B::builtin(B::Builtin::Basic).getNumHarmonics(), B::kMaxHarmonics);
    // Per frame, in float: 57344 table samples, the copies of the two bass
    // levels on their brighter neighbour's grid (8192 + 4096), and 6 guard
    // samples on each of the 22 tables; 2 floats of tail after the last frame.
    EXPECT_EQ(B::builtin(B::Builtin::Basic).getMemoryBytes(),
              sizeof(float) * (6u * (57344u + 12288u + 22u * 6u) + 2u));
}

// The two bass pairs whose grids differ (8192 and 4096 samples, 4096 and
// 2048) blend on one grid through a copy of the duller level, as every other
// pair does: inside both pairs the crossfade keeps the floor of a single
// level, and the block reader still returns read()'s values.
// (Near a pair's top, where the duller level dominates, the flat spectrum's
// floor is -141 dB, -136 dB before the copies.)
DSPARK_TEST(WavetableBank_bass_crossfades_blend_on_one_grid)
{
    WavetableBank flat;
    EXPECT_TRUE(flat.buildFromHarmonics(1, WavetableBank::kMaxHarmonics, [](int, int) {
        return WavetableBank::Harmonic { 0.0, 1.0 };
    }));
    const auto& basic = WavetableBank::builtin(WavetableBank::Builtin::Basic);
    const double fs = 48000.0;
    double worstSaw = -400.0, worstFlat = -400.0, worstBlock = 0.0;
    for (double hz : { 30.0, 33.0, 36.0, 60.0, 70.0 })
    {
        const double f0 = binPitch(hz, fs);
        for (int c = 0; c < 2; ++c)
        {
            const WavetableBank& bank = (c == 0) ? basic : flat;
            const auto mip = bank.selectMip(f0, fs);
            EXPECT_TRUE(mip.next == mip.level + 1 && mip.weight > 0.0f && mip.weight < 1.0f);
            const double pos = (c == 0) ? 2.0 : 0.0;
            double ph = 0.0;
            const double db = inharmonicFloorDb([&] {
                const double v = bank.read<double>(ph, pos, mip);
                ph += f0 / fs;
                if (ph >= 1.0) ph -= 1.0;
                return v;
            }, f0, fs);
            (c == 0 ? worstSaw : worstFlat) = std::max(c == 0 ? worstSaw : worstFlat, db);

            std::vector<double> phases(256);
            std::vector<float> block(256);
            double q = 0.37;
            for (auto& p : phases) { p = q; q += f0 / fs; if (q >= 1.0) q -= 1.0; }
            bank.readBlock<float>(phases.data(), pos, mip, block.data(), 256);
            for (size_t i = 0; i < phases.size(); ++i)
                worstBlock = std::max(worstBlock, std::abs(static_cast<double>(block[i])
                                      - static_cast<double>(bank.read<float>(phases[i], pos, mip))));
        }
    }
    std::cout << "  bass crossfades: saw " << worstSaw << " dB, flat spectrum " << worstFlat << " dB\n";
    EXPECT_LT(worstSaw, -160.0);
    EXPECT_LT(worstFlat, -147.0);
    EXPECT_LT(worstBlock, 1e-6);   // bit for bit unless read() is contracted into FMAs
}

DSPARK_TEST(WavetableBank_floor_holds_from_lowest_to_highest_pitch)
{
    // The 4-point Hermite reader over 2048-sample levels measured -72 dB at
    // 27.5 Hz (1/h spectrum) and -74 dB with every harmonic at full scale:
    // its interpolation images, not the mip levels, set that floor. The
    // optimal 6-point interpolator over levels with four samples per period
    // of their top harmonic measures -151 dB or better for the flat spectrum
    // and about -165 dB (float storage) for 1/h.
    WavetableBank flat;
    EXPECT_TRUE(flat.buildFromHarmonics(1, WavetableBank::kMaxHarmonics, [](int, int) {
        return WavetableBank::Harmonic { 0.0, 1.0 };
    }));
    const auto& basic = WavetableBank::builtin(WavetableBank::Builtin::Basic);
    double worstSaw = -400.0, worstFlat = -400.0;
    for (double hz : { 27.5, 110.0, 440.0, 2500.0, 9000.0 })
    {
        const double fs = 48000.0, f0 = binPitch(hz, fs);
        for (int c = 0; c < 2; ++c)
        {
            const WavetableBank& bank = (c == 0) ? basic : flat;
            const auto mip = bank.selectMip(f0, fs);
            const double pos = (c == 0) ? 2.0 : 0.0;   // Basic frame 2 is the saw
            double ph = 0.0;
            const double db = inharmonicFloorDb([&] {
                const double v = bank.read<double>(ph, pos, mip);
                ph += f0 / fs;
                if (ph >= 1.0) ph -= 1.0;
                return v;
            }, f0, fs);
            (c == 0 ? worstSaw : worstFlat) = std::max(c == 0 ? worstSaw : worstFlat, db);
        }
    }
    std::cout << "  worst floor: saw " << worstSaw << " dB, flat spectrum " << worstFlat << " dB\n";
    EXPECT_LT(worstSaw, -150.0);
    EXPECT_LT(worstFlat, -140.0);
}

DSPARK_TEST(WavetableBank_pre_emphasis_restores_exact_harmonic_levels)
{
    // The interpolator droops up to 0.4 dB at the top of a level's band; the
    // build divides each harmonic by the interpolator's response there, so
    // the played saw keeps 1/h exactly on the harmonics both levels share.
    const auto& basic = WavetableBank::builtin(WavetableBank::Builtin::Basic);
    EXPECT_NEAR(WavetableBank::interpolatorResponse(0.0), 1.0, 1e-8);
    EXPECT_LT(WavetableBank::interpolatorResponse(0.125), 0.999);   // the droop is real
    // At 55 Hz the pair is the 362- and 256-harmonic levels: harmonics above
    // 256 fade with the crossfade by design, those below are in both levels
    // (the 256-harmonic one read from its copy on the 4096-sample grid). At
    // 90 Hz it is the 256- and 181-harmonic levels, the first at the 0.125
    // cycles/sample band edge of its 2048-sample table.
    double worst = 0.0;
    for (const double hz : { 55.0, 90.0 })
    {
        const double fs = 48000.0, f0 = binPitch(hz, fs);
        const auto mip = basic.selectMip(f0, fs);
        std::vector<double> win(kFloorFft), t(kFloorFft), f(kFloorFft + 2);
        WindowFunctions<double>::blackmanHarris(win.data(), static_cast<int>(kFloorFft), false);
        double ph = 0.0;
        for (size_t i = 0; i < kFloorFft; ++i)
        {
            t[i] = basic.read<double>(ph, 2.0, mip) * win[i];
            ph += f0 / fs;
            if (ph >= 1.0) ph -= 1.0;
        }
        FFTReal<double> fft(kFloorFft);
        fft.forward(t.data(), f.data());
        auto mag = [&](int n) {
            const auto k = static_cast<size_t>(std::llround(n * f0 / (fs / kFloorFft)));
            return std::hypot(f[2 * k], f[2 * k + 1]);
        };
        const int top = (hz < 60.0) ? 256 : 181;
        for (int n = 2; n <= top; ++n)
            worst = std::max(worst, std::abs(20.0 * std::log10(mag(n) * n / mag(1))));
    }
    std::cout << "  worst harmonic error " << worst << " dB\n";
    EXPECT_LT(worst, 0.002);
}

DSPARK_TEST(WavetableBank_loadFrames_round_trips_power_of_two_and_odd_sizes)
{
    for (int size : { 2048, 600 })
    {
        std::vector<float> cycle(static_cast<size_t>(2 * size));
        for (int i = 0; i < size; ++i)
        {
            const double x = 2.0 * pi<double> * i / size;
            cycle[static_cast<size_t>(i)] = static_cast<float>(0.3 + std::sin(x) + 0.5 * std::cos(3.0 * x));
            cycle[static_cast<size_t>(size + i)] = static_cast<float>(std::sin(2.0 * x));
        }
        WavetableBank bank;
        EXPECT_TRUE(bank.loadFrames(cycle.data(), size, 2));
        EXPECT_EQ(bank.getNumFrames(), 2);
        EXPECT_EQ(bank.getNumHarmonics(), std::min((size - 1) / 2, WavetableBank::kMaxHarmonics));
        // Bank normalisation keeps the frames' relative levels: frame 1 is a
        // plain unit sine, frame 0 peaks above 1 before scaling.
        const double fs = 48000.0, f0 = binPitch(375.0, fs);
        const auto mip = bank.selectMip(f0, fs);
        double ph = 0.0, peak0 = 0.0, peak1 = 0.0, mean = 0.0;
        for (int i = 0; i < 48000; ++i)
        {
            const double a = bank.read<double>(ph, 0.0, mip);
            const double b = bank.read<double>(ph, 1.0, mip);
            peak0 = std::max(peak0, std::abs(a));
            peak1 = std::max(peak1, std::abs(b));
            mean += a;
            ph += f0 / fs;
            if (ph >= 1.0) ph -= 1.0;
        }
        EXPECT_NEAR(peak0, 1.0, 1e-3);
        EXPECT_GT(peak0 / peak1, 1.2);
        EXPECT_NEAR(mean / 48000.0, 0.0, 1e-3);   // DC discarded
    }
}

DSPARK_TEST(WavetableBank_rejects_invalid_builds_and_keeps_the_previous_bank)
{
    WavetableBank bank;
    EXPECT_FALSE(bank.loadFrames(static_cast<const float*>(nullptr), 64, 1));
    EXPECT_EQ(bank.getNumFrames(), 0);
    EXPECT_EQ(bank.read<float>(0.3, 0.0, {}), 0.0f);
    std::vector<float> silent(256, 0.0f);
    EXPECT_FALSE(bank.loadFrames(silent.data(), 256, 1));
    std::vector<float> sine(256);
    for (int i = 0; i < 256; ++i) sine[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * pi<double> * i / 256));
    EXPECT_TRUE(bank.loadFrames(sine.data(), 256, 1));
    EXPECT_FALSE(bank.buildFromHarmonics(1, 4, [](int, int) {
        return WavetableBank::Harmonic { std::numeric_limits<double>::quiet_NaN(), 0.0 };
    }));
    EXPECT_FALSE(bank.loadFrames(sine.data(), 2, 1));
    EXPECT_FALSE(bank.loadFrames(sine.data(), 256, 0));
    EXPECT_EQ(bank.getNumFrames(), 1);   // the sine survived every refusal
    // Non-finite and out-of-range reads are clamped, never out of bounds.
    const auto mip = bank.selectMip(440.0, 48000.0);
    EXPECT_TRUE(std::isfinite(bank.read<double>(std::numeric_limits<double>::quiet_NaN(), 5.0, mip)));
    EXPECT_TRUE(std::isfinite(bank.read<double>(-3.25, -1.0, WavetableBank::Mip { 99, -4, 7.0f })));
}

DSPARK_TEST(WavetableBank_morph_is_continuous)
{
    // Sweeping the position across all six Basic frames at 220 Hz never
    // steps further than the static saw's own largest sample step.
    const auto& basic = WavetableBank::builtin(WavetableBank::Builtin::Basic);
    const auto mip = basic.selectMip(220.0, 48000.0);
    double ph = 0.0, prev = 0.0, sweepStep = 0.0, staticStep = 0.0;
    for (int i = 0; i < 480000; ++i)
    {
        const double v = basic.read<double>(ph, 5.0 * i / 480000.0, mip);
        if (i) sweepStep = std::max(sweepStep, std::abs(v - prev));
        prev = v;
        ph += 220.0 / 48000.0;
        if (ph >= 1.0) ph -= 1.0;
    }
    ph = 0.0;
    for (int i = 0; i < 48000; ++i)
    {
        const double v = basic.read<double>(ph, 2.0, mip);
        if (i) staticStep = std::max(staticStep, std::abs(v - prev));
        prev = v;
        ph += 220.0 / 48000.0;
        if (ph >= 1.0) ph -= 1.0;
    }
    EXPECT_LT(sweepStep, staticStep * 1.01);
}

namespace {

/// readBlock() against read() sample by sample, over random pitches, frame
/// positions (fixed and per sample, in and out of range) and phases (a few
/// outside [0, 1) and NaN), with both level layouts and the weight extremes.
/// Returns the largest difference relative to max(1, |read()|).
template <typename T>
double wavetableBlockError(const WavetableBank& bank)
{
    uint64_t state = 0x9E3779B97F4A7C15ull;
    const auto uniform = [&state] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<double>(state >> 11) * 0x1.0p-53;
    };
    std::vector<double> phases(67), positions(67);
    std::vector<T> fixedOut(67), movingOut(67);
    const double frames = static_cast<double>(bank.getNumFrames() - 1);
    double worst = 0.0;
    for (int rep = 0; rep < 600; ++rep)
    {
        const double hz = 20.0 * std::pow(1000.0, uniform());
        WavetableBank::Mip mip = bank.selectMip(hz, 48000.0);
        if (rep % 11 == 0) mip.weight = 1.0f;
        if (rep % 13 == 0) mip.weight = 0.0f;
        const int n = 1 + static_cast<int>(uniform() * 66.0);
        const double fixedPos = (rep % 3 == 0) ? std::floor(uniform() * (frames + 1.0)) : uniform() * frames;
        const double p0 = uniform() * frames * 1.4 - 0.2, step = (uniform() - 0.5) * 0.3;
        double ph = uniform();
        for (int j = 0; j < n; ++j)
        {
            phases[static_cast<size_t>(j)] = ph;
            ph += hz / 48000.0;
            if (ph >= 1.0) ph -= 1.0;
            positions[static_cast<size_t>(j)] = p0 + step * j;
        }
        if (rep % 7 == 0 && n > 3) phases[3] = 1.25;
        if (rep % 9 == 0 && n > 2) phases[2] = std::numeric_limits<double>::quiet_NaN();
        if (rep % 17 == 0) positions[0] = std::numeric_limits<double>::quiet_NaN();
        bank.readBlock<T>(phases.data(), fixedPos, mip, fixedOut.data(), n);
        bank.readBlock<T>(phases.data(), positions.data(), mip, movingOut.data(), n);
        for (int j = 0; j < n; ++j)
        {
            const auto i = static_cast<size_t>(j);
            const T a = bank.read<T>(phases[i], fixedPos, mip);
            const T b = bank.read<T>(phases[i], positions[i], mip);
            worst = std::max(worst, std::abs(static_cast<double>(fixedOut[i] - a)) / std::max(1.0, std::abs(static_cast<double>(a))));
            worst = std::max(worst, std::abs(static_cast<double>(movingOut[i] - b)) / std::max(1.0, std::abs(static_cast<double>(b))));
            if (!std::isfinite(static_cast<double>(fixedOut[i])) || !std::isfinite(static_cast<double>(movingOut[i])))
                worst = 1e9;
        }
    }
    return worst;
}

} // namespace

// readBlock() interpolates four or eight samples at a time instead of one call
// per sample, each group's table indices derived while the previous group is
// interpolated: 1.8 instead of 14 ns per float sample on AVX2 (2.4 on SSE2),
// operation for operation the same arithmetic. It matches read() exactly
// where the compiler does not fuse the scalar multiply-adds; a contracting
// build moves the last bit (1.8e-7 float, 3.3e-16 double measured).
DSPARK_TEST(WavetableBank_readBlock_matches_read)
{
    const auto& basic = WavetableBank::builtin(WavetableBank::Builtin::Basic);
    WavetableBank one;   // a single frame, few harmonics: the one-level layout
    EXPECT_TRUE(one.buildFromHarmonics(1, 40, [](int, int h) {
        return WavetableBank::Harmonic { 0.0, 1.0 / h };
    }));
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        EXPECT_LT(wavetableBlockError<float>(basic), 1e-6);
        EXPECT_LT(wavetableBlockError<float>(one), 1e-6);
        EXPECT_LT(wavetableBlockError<double>(basic), 1e-13);
        EXPECT_LT(wavetableBlockError<double>(one), 1e-13);
    }
    simd::setRuntimeDispatch(dispatch);

    // An empty bank writes zeros; n <= 0 writes nothing.
    WavetableBank empty;
    std::vector<double> ph(5, 0.25);
    std::vector<float> out(5, 9.0f);
    empty.readBlock<float>(ph.data(), 0.0, WavetableBank::Mip {}, out.data(), 5);
    for (float v : out) EXPECT_EQ(v, 0.0f);
    out.assign(5, 9.0f);
    basic.readBlock<float>(ph.data(), 0.0, basic.selectMip(440.0, 48000.0), out.data(), 0);
    for (float v : out) EXPECT_EQ(v, 9.0f);
}

// The block kernels hand a group holding an out-of-range phase to read() and
// carry on with the vector kernels after it, on long blocks, wide and narrow,
// with per-sample positions that land on whole frames (a frame blend of 0)
// and run past both ends.
DSPARK_TEST(WavetableBank_readBlock_resumes_after_out_of_range_phases)
{
    const auto& bank = WavetableBank::builtin(WavetableBank::Builtin::Harmonic);
    const bool dispatch = simd::isRuntimeDispatchActive();
    std::vector<double> phases(300), positions(300);
    std::vector<float> outF(300);
    std::vector<double> outD(300);
    uint32_t s = 3u;
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        double worst = 0.0;
        for (int rep = 0; rep < 200; ++rep)
        {
            const double hz = 30.0 + 25.0 * rep;
            const auto mip = bank.selectMip(hz, 48000.0);
            double ph = 0.37;
            for (size_t j = 0; j < phases.size(); ++j)
            {
                phases[j] = ph;
                ph += hz / 48000.0;
                if (ph >= 1.0) ph -= 1.0;
                s = s * 1664525u + 1013904223u;
                positions[j] = (s >> 29) == 0 ? std::floor(static_cast<double>(s >> 20) / 4096.0 * 9.0) - 1.0
                                              : static_cast<double>(s >> 8) / 16777216.0 * 7.0;
                if ((s & 63u) == 5u) phases[j] = (s & 64u) ? 1.0 : -0.25;
            }
            const int n = 1 + rep % 300;
            bank.readBlock<float>(phases.data(), positions.data(), mip, outF.data(), n);
            bank.readBlock<double>(phases.data(), 3.0, mip, outD.data(), n);
            for (int j = 0; j < n; ++j)
            {
                const auto i = static_cast<size_t>(j);
                const double a = bank.read<float>(phases[i], positions[i], mip);
                const double b = bank.read<double>(phases[i], 3.0, mip);
                worst = std::max({ worst, std::abs(outF[i] - a) / std::max(1.0, std::abs(a)),
                                   1e7 * std::abs(outD[i] - b) / std::max(1.0, std::abs(b)) });
            }
        }
        EXPECT_LT(worst, 1e-6);
    }
    simd::setRuntimeDispatch(dispatch);
}

namespace {

/// How many samples readBlock() returns differently when a block is read in
/// pieces of random lengths: random pitches, levels and frame positions (one
/// for the block, and one per sample), every phase in [0, 1).
template <typename T>
int wavetableSplitDifferences(const WavetableBank& bank)
{
    uint64_t state = 0xD1B54A32D192ED03ull;
    const auto uniform = [&state] {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<double>(state >> 11) * 0x1.0p-53;
    };
    constexpr int n = 67;
    std::vector<double> phases(n), positions(n);
    std::vector<T> wholeFixed(n), wholeMoving(n), partFixed(n), partMoving(n);
    const double frames = static_cast<double>(bank.getNumFrames() - 1);
    int differing = 0;
    for (int rep = 0; rep < 300; ++rep)
    {
        const double hz = 20.0 * std::pow(1000.0, uniform());
        WavetableBank::Mip mip = bank.selectMip(hz, 48000.0);
        if (rep % 11 == 0) mip.weight = 1.0f;
        if (rep % 13 == 0) mip.weight = 0.0f;
        const double fixedPos = (rep % 3 == 0) ? std::floor(uniform() * (frames + 1.0)) : uniform() * frames;
        const double p0 = uniform() * frames, step = (uniform() - 0.5) * 0.3;
        double ph = uniform();
        for (int j = 0; j < n; ++j)
        {
            phases[static_cast<size_t>(j)] = ph;
            ph += hz / 48000.0;
            if (ph >= 1.0) ph -= 1.0;
            positions[static_cast<size_t>(j)] = p0 + step * j;
        }
        bank.readBlock<T>(phases.data(), fixedPos, mip, wholeFixed.data(), n);
        bank.readBlock<T>(phases.data(), positions.data(), mip, wholeMoving.data(), n);
        for (int j = 0; j < n;)
        {
            const int piece = std::min(n - j, 1 + static_cast<int>(uniform() * 11.0));
            bank.readBlock<T>(phases.data() + j, fixedPos, mip, partFixed.data() + j, piece);
            bank.readBlock<T>(phases.data() + j, positions.data() + j, mip, partMoving.data() + j, piece);
            j += piece;
        }
        for (int j = 0; j < n; ++j)
        {
            const auto i = static_cast<size_t>(j);
            if (std::memcmp(&wholeFixed[i], &partFixed[i], sizeof(T)) != 0) ++differing;
            if (std::memcmp(&wholeMoving[i], &partMoving[i], sizeof(T)) != 0) ++differing;
        }
    }
    return differing;
}

} // namespace

// A sample read in a block has the same value whatever the block: its length
// and the sample's place in it. readBlock() used to pass the short end of a
// block (what its kernels' groups left) to read(), whose multiply-adds a
// build may fuse and the kernels do not: there the same phase gave a value
// one bit away at the end of a block, and a synthesizer playing the bank
// changed its output with the host's block size. The widest kernel in use
// now reads the short end too, on both kernel sets.
DSPARK_TEST(WavetableBank_readBlock_value_ignores_the_block)
{
    const auto& basic = WavetableBank::builtin(WavetableBank::Builtin::Basic);
    WavetableBank one;   // a single frame, few harmonics: the one-level layout
    EXPECT_TRUE(one.buildFromHarmonics(1, 40, [](int, int h) {
        return WavetableBank::Harmonic { 0.0, 1.0 / h };
    }));
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        const int inFloat = wavetableSplitDifferences<float>(basic) + wavetableSplitDifferences<float>(one);
        const int inDouble = wavetableSplitDifferences<double>(basic) + wavetableSplitDifferences<double>(one);
        std::cout << "  [wavetable] blocks read in pieces, run-time dispatch " << (vectorWide && dispatch ? "on" : "off")
                  << ": " << inFloat << " float and " << inDouble << " double samples differ\n";
        EXPECT_EQ(inFloat, 0);
        EXPECT_EQ(inDouble, 0);
    }
    simd::setRuntimeDispatch(dispatch);
}

namespace {

/// The unit-scale gather from its definition: the two polyphase rows blended
/// at the read fraction, and eight partial sums of weight times sample, met
/// as ((s0 + s4) + (s1 + s5)) + ((s2 + s6) + (s3 + s7)).
template <typename T>
double gatherReference(const T* chan, double pos)
{
    using R = detail::SampleReader<T>;
    const auto& rows = R::polyphaseTable();
    const double fl = std::floor(pos);
    const double qf = (pos - fl) * R::kPhases;
    const int q = std::min(static_cast<int>(qf), R::kPhases - 1);
    const T g = static_cast<T>(qf - q);
    const T* r0 = rows.data() + static_cast<size_t>(q) * R::kTaps;
    const T* x = chan + static_cast<int64_t>(fl) - R::kHalfTaps + 1;
    T lane[8] = {};
    for (int t = 0; t < R::kTaps; ++t)
        lane[t % 8] += (r0[t] + g * (r0[t + R::kTaps] - r0[t])) * x[t];
    return static_cast<double>(((lane[0] + lane[4]) + (lane[1] + lane[5]))
                             + ((lane[2] + lane[6]) + (lane[3] + lane[7])));
}

template <typename T>
double gatherError(int channels, int outChannels, double ratio)
{
    const int length = 20000;
    std::vector<T> audio(static_cast<size_t>(2 * length));
    uint32_t state = 1234567u;
    for (auto& v : audio)
    {
        state = state * 1664525u + 1013904223u;
        v = static_cast<T>(static_cast<double>(state >> 8) / 16777216.0 - 0.5);
    }
    const T* ch[2] = { audio.data(), audio.data() + length };
    SampleZoneSpec<T> spec;
    spec.audio = AudioBufferView<const T>(ch, channels, length);
    spec.startOffset = 100;
    detail::SampleZoneData<T> zone;
    if (!detail::buildSampleZone(spec, zone)) return 1e9;
    using R = detail::SampleReader<T>;
    R reader;
    reader.allocate();
    reader.start(zone, ratio);
    std::vector<T> weights(R::kWeightsLength);
    double pos = 100.0, worst = 0.0;
    for (int i = 0; i < 4000; ++i, pos += ratio)
    {
        double a0 = 0.0, a1 = 0.0;
        if (reader.next(ratio, outChannels, weights.data(), a0, a1) != R::Frame::Produced) return 1e9;
        const double s0 = gatherReference(zone.audio.data(), pos);
        const double s1 = channels > 1 ? gatherReference(zone.audio.data() + length, pos) : s0;
        const double e0 = outChannels == 1 ? (channels > 1 ? s0 / 2 + s1 / 2 : s0) : s0;
        worst = std::max(worst, std::abs(a0 - e0) / std::max(1.0, std::abs(e0)));
        if (outChannels > 1 && channels > 1)
            worst = std::max(worst, std::abs(a1 - s1) / std::max(1.0, std::abs(s1)));
    }
    return worst;
}

} // namespace

// At or below the recording's rate the reader blends two polyphase rows and
// takes the dot product with both channels in one vector pass: 13.3 instead
// of 37.7 ns per stereo float frame on AVX2 (17.4 on SSE2), the same sums
// formed in the same order as the reference here (exact where the compiler
// does not fuse multiply-adds).
DSPARK_TEST(SampleReader_unit_gather_matches_its_kernel)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (const bool vectorWide : { true, false })
    {
        simd::setRuntimeDispatch(vectorWide && dispatch);
        for (const double ratio : { 0.5, 0.7491535, 1.0 })
        {
            EXPECT_LT(gatherError<float>(2, 2, ratio), 1e-6);
            EXPECT_LT(gatherError<float>(1, 2, ratio), 1e-6);
            EXPECT_LT(gatherError<float>(2, 1, ratio), 1e-6);
            EXPECT_LT(gatherError<double>(2, 2, ratio), 1e-13);
            EXPECT_LT(gatherError<double>(1, 1, ratio), 1e-13);
        }
    }
    simd::setRuntimeDispatch(dispatch);
}

DSPARK_TEST(WavetableOsc_low_pitch_floor_and_external_bank_morph)
{
    // The oscillator plays WavetableBank levels: the 27.5 Hz saw that measured
    // -72 dB with the previous reader now sits at the float storage floor.
    WavetableOscillator<double> wt;
    wt.prepare(48000.0);
    wt.buildSaw();
    const double f0 = binPitch(27.5, 48000.0);
    wt.setFrequency(f0);
    wt.reset();
    const double db = inharmonicFloorDb([&] { return wt.getSample(); }, f0, 48000.0);
    std::cout << "  27.5 Hz saw floor " << db << " dB\n";
    EXPECT_LT(db, -150.0);

    // An external bank and a position: frame 0 of Basic is a sine.
    wt.setBank(&WavetableBank::builtin(WavetableBank::Builtin::Basic));
    wt.setPosition(0.0);
    wt.setFrequency(1000.0);
    wt.reset();
    std::vector<double> buf(48000);
    for (auto& v : buf) v = wt.getSample();
    double peak = 0.0;
    for (double v : buf) peak = std::max(peak, std::abs(v));
    EXPECT_NEAR(peak, 1.0, 1e-3);
    wt.setBank(nullptr);   // back to the own saw
    EXPECT_TRUE(std::isfinite(wt.getSample()));
}

// ============================================================================
// Sampler and generators: regressions from the voice generator audit
// ============================================================================

namespace {

// Largest fourth difference: a low tone has almost none, a cut has plenty.
double smpClick(const std::vector<double>& x, size_t a, size_t b)
{
    double peak = 0.0;
    for (size_t i = std::max<size_t>(a, 4); i < b; ++i)
        peak = std::max(peak, std::abs(x[i] - 4.0 * x[i - 1] + 6.0 * x[i - 2] - 4.0 * x[i - 3] + x[i - 4]));
    return peak;
}

// Amplitude of a tone at f over [a, b).
double smpToneAmp(const std::vector<double>& y, size_t a, size_t b, double f)
{
    double amp = 0.0;
    (void)smpResidualDb(y, a, b, f, &amp);
    return amp;
}

} // namespace

// A gather read just after a loop wrap reaches behind the loop start, and those
// taps must continue the loop's end. They read the audio before the loop, or
// zeros for a loop from sample 0, so the note ticked at the loop rate: -77 dB
// for a whole-file loop and -45 dB after a noisy pre-roll (-243 dB expected).
DSPARK_TEST(Sampler_loop_reads_through_its_start)
{
    const auto cycle = smpTone(1000.0, 0.1);        // 100 periods
    auto preRoll = smpTone(1000.0, 0.3);
    uint32_t noise = 12345u;
    for (size_t i = 0; i < 4800; ++i)
    {
        noise = noise * 1664525u + 1013904223u;
        preRoll[i] = (static_cast<double>(noise >> 8) / 8388608.0 - 1.0) * 0.3;
    }
    struct Case { const std::vector<double>* audio; int64_t start, end; };
    const Case cases[] = { { &cycle, 0, 4800 }, { &preRoll, 4800, 9600 } };
    for (const Case& c : cases)
        for (const int key : { 60, 53 })
        {
            const double* p = c.audio->data();
            Smp::ZoneSpec z;
            z.audio = AudioBufferView<const double>(&p, 1, static_cast<int>(c.audio->size()));
            z.sampleRate = kSmpFs;
            z.rootKey = 60;
            z.loopMode = Smp::LoopMode::Continuous;
            z.loopStart = c.start;
            z.loopEnd = c.end;
            Smp s;
            s.prepare(AudioSpec{ kSmpFs, 512, 1 }, 4);
            s.setVelocityRange(0.0);
            EXPECT_TRUE(s.setZones(std::span<const Smp::ZoneSpec>(&z, 1)));
            const auto y = smpPlay(s, key, 0.5);
            const double f = 1000.0 * std::pow(2.0, (key - 60) / 12.0);
            EXPECT_LT(smpResidualDb(y, 12000, y.size() - 100, f), -110.0);
        }
}

// The 1/8 rate floor belongs to the scatter form. Applied to every voice, it
// held a note at -36 semitones: 249.8 Hz for the 62.5 Hz wanted at -60, so the
// fit at the wanted pitch left +45 dB of residual.
DSPARK_TEST(Sampler_stays_in_tune_far_below_the_root)
{
    const auto x = smpTone(2000.0, 1.0);
    for (const int st : { -48, -60 })
    {
        Smp s;
        smpLoad(s, x, 84);
        const auto y = smpPlay(s, 84 + st, 0.5);
        double amp = 0.0;
        const double r = smpResidualDb(y, 2400, 23000, 2000.0 * std::pow(2.0, st / 12.0), &amp);
        EXPECT_LT(r, -90.0);
        EXPECT_NEAR(amp, 0.5, 1e-3);
    }
}

// A host flush with no samples dropped the queued events: the note-off below
// was lost and 1 voice kept sounding.
DSPARK_TEST(Sampler_zero_sample_block_keeps_its_events)
{
    const auto x = smpTone(1000.0, 1.0);
    Smp s;
    smpLoad(s, x, 60);
    std::vector<double> y(512);
    double* ch[1] = { y.data() };
    s.noteOn(60, 1.0, 0);
    s.processBlock(AudioBufferView<double>(ch, 1, 512));
    s.noteOff(60, 0);
    s.processBlock(AudioBufferView<double>(ch, 1, 0));
    for (int b = 0; b < 20; ++b) s.processBlock(AudioBufferView<double>(ch, 1, 512));
    EXPECT_EQ(s.getActiveVoiceCount(), 0);
}

// A view with no channels reached channel 0 of an empty view: a segfault
// (exit 139) as soon as a voice sounded. The voice must run on silently.
DSPARK_TEST(Sampler_view_with_no_channels_is_safe)
{
    const auto x = smpTone(1000.0, 1.0);
    Smp s;
    smpLoad(s, x, 60);
    s.noteOn(60, 1.0, 0);
    double* ch[1] = { nullptr };
    s.processBlock(AudioBufferView<double>(ch, 0, 64));
    EXPECT_EQ(s.getActiveVoiceCount(), 1);
}

// Replacing every voice at one sample ran out of spare voices and cut the
// rest at full level: 4 of 4 stolen measured a click of 1.33, against the
// 0.006 of a 3 ms fade.
DSPARK_TEST(Sampler_replacing_every_voice_still_fades)
{
    const auto x = smpTone(55.0, 2.0);
    const double* p = x.data();
    Smp s;
    s.prepare(AudioSpec{ kSmpFs, 512, 1 }, 4);
    s.setVelocityRange(0.0);
    s.setEnvelope(20.0, 1.0, 1.0, 50.0);
    EXPECT_TRUE(s.loadSample(AudioBufferView<const double>(&p, 1, static_cast<int>(x.size())), kSmpFs, 60));
    std::vector<double> y(12288);
    for (int k = 0; k < 4; ++k) s.noteOn(60 + 2 * k, 1.0, 0);
    for (size_t q = 0; q < y.size(); q += 512)
    {
        if (q == 9216)
            for (int k = 0; k < 4; ++k) s.noteOn(72 + 2 * k, 1.0, 100);
        double* ch[1] = { y.data() + q };
        s.processBlock(AudioBufferView<double>(ch, 1, 512));
    }
    EXPECT_LT(smpClick(y, 9316, 9600), 0.05);
}

// A released Sustain loop waited for a position with the kernel clear of the
// crossfade, and a crossfade as long as the loop, or a loop shorter than the
// kernel, has none: the tail played at 0.0001 instead of 0.17.
DSPARK_TEST(Sampler_sustain_loop_always_lets_go)
{
    std::vector<double> w(72000);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.5 * std::sin(2.0 * pi<double> * (i < 19200 ? 1000.0 : 3000.0) * static_cast<double>(i) / kSmpFs);
    const double* p = w.data();
    struct Case { int64_t length, crossfade; int key; };
    const Case cases[] = { { 4800, 4800, 60 }, { 4800, 4800, 67 }, { 24, 0, 60 } };
    for (const Case& c : cases)
    {
        Smp::ZoneSpec z;
        z.audio = AudioBufferView<const double>(&p, 1, static_cast<int>(w.size()));
        z.sampleRate = kSmpFs;
        z.rootKey = 60;
        z.loopMode = Smp::LoopMode::Sustain;
        z.loopStart = 9600;
        z.loopEnd = 9600 + c.length;
        z.loopCrossfade = c.crossfade;
        Smp s;
        s.prepare(AudioSpec{ kSmpFs, 512, 1 }, 4);
        s.setVelocityRange(0.0);
        s.setEnvelope(0.1, 1.0, 1.0, 3000.0);
        EXPECT_TRUE(s.setZones(std::span<const Smp::ZoneSpec>(&z, 1)));
        std::vector<double> y(40960);
        s.noteOn(c.key, 1.0, 0);
        for (size_t q = 0; q < y.size(); q += 512)
        {
            if (q == 12288) s.noteOff(c.key, 0);
            double* ch[1] = { y.data() + q };
            s.processBlock(AudioBufferView<double>(ch, 1, 512));
        }
        const double f = 3000.0 * std::pow(2.0, (c.key - 60) / 12.0);
        EXPECT_GT(smpToneAmp(y, 28000, 40000, f), 0.1);
    }
}

// setGain stepped at the block edge: 0.27 on a tone moving 0.0065 per sample.
// It now moves per sample, and so the same whatever the block size.
DSPARK_TEST(Sampler_gain_change_is_smooth_at_any_block_size)
{
    const auto x = smpTone(100.0, 1.0);
    auto render = [&](int block) {
        Smp s;
        smpLoad(s, x, 60);
        std::vector<double> y(14400);
        s.noteOn(60, 1.0, 0);
        for (size_t q = 0; q < y.size(); q += static_cast<size_t>(block))
        {
            if (q == 4608) s.setGain(-24.0);
            double* ch[1] = { y.data() + q };
            s.processBlock(AudioBufferView<double>(ch, 1, std::min<int>(block, static_cast<int>(y.size() - q))));
        }
        return y;
    };
    const auto a = render(512);
    const auto b = render(64);
    double step = 0.0, different = 0.0;
    for (size_t i = 4600; i < 4900; ++i) step = std::max(step, std::abs(a[i] - a[i - 1]));
    for (size_t i = 0; i < a.size(); ++i) different = std::max(different, std::abs(a[i] - b[i]));
    EXPECT_LT(step, 0.02);
    EXPECT_EQ(different, 0.0);
    EXPECT_NEAR(smpToneAmp(a, 9600, 14300, 100.0), 0.5 * std::pow(10.0, -24.0 / 20.0), 1e-4);
}

// One NaN reached the envelope's recursive stages and held the output at NaN
// until reset(): 48000 of 48000 samples.
DSPARK_TEST(ADSREnvelope_ignores_nonfinite_parameters)
{
    const double bad = std::numeric_limits<double>::quiet_NaN();
    const std::function<void(ADSREnvelope<double>&)> poisons[] = {
        [&](ADSREnvelope<double>& e) { e.setAttack(bad); },
        [&](ADSREnvelope<double>& e) { e.setDecay(bad); },
        [&](ADSREnvelope<double>& e) { e.setSustain(bad); },
        [&](ADSREnvelope<double>& e) { e.setRelease(bad); },
        [&](ADSREnvelope<double>& e) { e.setParameters(10.0, bad, 0.5, 10.0); },
        [&](ADSREnvelope<double>& e) { e.setCurvature(bad); },
        [&](ADSREnvelope<double>& e) { e.setCurvature(bad, 3.0, 3.0); },
        [&](ADSREnvelope<double>& e) { e.prepare(bad); },
    };
    for (const auto& poison : poisons)
    {
        ADSREnvelope<double> e;
        e.prepare(48000.0);
        e.noteOn();
        for (int i = 0; i < 100; ++i) (void)e.getNextValue();
        poison(e);
        int nonFinite = 0;
        for (int i = 0; i < 4800; ++i) nonFinite += std::isfinite(e.getNextValue()) ? 0 : 1;
        e.noteOff();
        for (int i = 0; i < 48000; ++i) nonFinite += std::isfinite(e.getNextValue()) ? 0 : 1;
        EXPECT_EQ(nonFinite, 0);
    }
}

// setPhase(NaN) stuck in the phase accumulator: 4800 of 4800 samples NaN.
DSPARK_TEST(Oscillator_ignores_nonfinite_phase)
{
    Oscillator<double> o;
    o.setWaveform(Oscillator<double>::Waveform::Saw);
    o.prepare(48000.0);
    o.setFrequency(440.0);
    o.setPhase(std::numeric_limits<double>::quiet_NaN());
    o.setPhase(std::numeric_limits<double>::infinity());
    int nonFinite = 0;
    for (int i = 0; i < 4800; ++i) nonFinite += std::isfinite(o.getNextSample()) ? 0 : 1;
    EXPECT_EQ(nonFinite, 0);
}

// An infinite increment wrapped to NaN on every other sample (500 of 1000).
DSPARK_TEST(Phasor_wraps_infinity_into_its_range)
{
    Phasor<double> p;
    p.prepare(48000.0);
    p.setFrequency(std::numeric_limits<double>::infinity());
    int outside = 0;
    for (int i = 0; i < 1000; ++i)
    {
        const double v = p.advance();
        outside += (v >= 0.0 && v < 1.0) ? 0 : 1;
    }
    EXPECT_EQ(outside, 0);
    p.setPhase(std::numeric_limits<double>::infinity());
    EXPECT_EQ(p.getPhase(), 0.0);
}

// A NaN smoothing time or sample rate stuck in the route's one-pole, and a
// float state stalled 0.229 short of 1000 after 60 time constants.
DSPARK_TEST(ModulationRouter_settles_and_survives_nonfinite_timing)
{
    float value = 0.0f, source = 0.0f;
    ModulationRouter<float> settling;
    settling.addRoute([&] { return source; }, [&](float v) { value = v; }, 1.0f, 0.0f, 5000.0f);
    settling.update(32, 48000.0);
    source = 1000.0f;
    for (int i = 0; i < 450000; ++i) settling.update(32, 48000.0);
    EXPECT_NEAR(value, 1000.0f, 1e-3f);

    ModulationRouter<float> nanTime;
    nanTime.addRoute([] { return 1.0f; }, [&](float v) { value = v; }, 1.0f, 0.0f,
                     std::numeric_limits<float>::quiet_NaN());
    for (int i = 0; i < 3; ++i) nanTime.update(32, 48000.0);
    EXPECT_EQ(value, 1.0f);

    ModulationRouter<float> nanRate;
    nanRate.addRoute([] { return 1.0f; }, [&](float v) { value = v; }, 1.0f, 0.0f, 20.0f);
    nanRate.update(32, 48000.0);
    nanRate.update(32, std::numeric_limits<double>::quiet_NaN());
    nanRate.update(32, 48000.0);
    EXPECT_EQ(value, 1.0f);
}
