// DSPark Tests -- Synthesis
// Synthesizer and Lfo: pitch, timing, determinism, envelopes, voices,
// filters, modulation, FM against Bessel, the sample source against Sampler,
// oversampling latency, state.

#include "dspark_test.h"

#include "../Core/Synthesizer.h"
#include "../Core/Sampler.h"
#include "../Core/Lfo.h"
#include "../Core/TriggeredEnvelope.h"
#include "../Core/FFT.h"
#include "../Core/WindowFunctions.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <vector>

using namespace dspark;
using namespace dspark::test;

namespace {

using Synth = Synthesizer<double>;
using P = Synth::Param;
constexpr double kFs = 48000.0;

/** Renders `total` samples in blocks, calling `events(synth, blockStart,
 *  blockLength)` before each block; returns interleaved L/R. */
std::vector<double> renderStereo(Synth& s, int total, int block,
                                 const std::function<void(Synth&, int, int)>& events)
{
    std::vector<double> out(static_cast<size_t>(2 * total));
    std::vector<double> l(static_cast<size_t>(block)), r(static_cast<size_t>(block));
    for (int pos = 0; pos < total; pos += block)
    {
        const int n = std::min(block, total - pos);
        events(s, pos, n);
        double* ch[2] = { l.data(), r.data() };
        s.processBlock(AudioBufferView<double>(ch, 2, n));
        for (int i = 0; i < n; ++i)
        {
            out[static_cast<size_t>(2 * (pos + i))] = l[static_cast<size_t>(i)];
            out[static_cast<size_t>(2 * (pos + i) + 1)] = r[static_cast<size_t>(i)];
        }
    }
    return out;
}

std::vector<double> left(const std::vector<double>& stereo)
{
    std::vector<double> l(stereo.size() / 2);
    for (size_t i = 0; i < l.size(); ++i) l[i] = stereo[2 * i];
    return l;
}

/** An event at absolute sample `at`, delivered in the block that holds it. */
void at(int at, int pos, int n, const std::function<void(int)>& fire)
{
    if (at >= pos && at < pos + n) fire(at - pos);
}

/** Frequency of a near-sinusoid by the phase advance of its Hann-windowed
 *  demodulation between two consecutive 16384-sample windows. */
double toneHz(const std::vector<double>& x, size_t start, double expected)
{
    constexpr size_t N = 16384;
    auto phaseAt = [&](size_t a) {
        double re = 0.0, im = 0.0;
        for (size_t i = 0; i < N; ++i)
        {
            const double w = 0.5 - 0.5 * std::cos(2.0 * pi<double> * static_cast<double>(i) / N);
            const double t = static_cast<double>(a + i);
            re += x[a + i] * w * std::cos(2.0 * pi<double> * expected * t / kFs);
            im -= x[a + i] * w * std::sin(2.0 * pi<double> * expected * t / kFs);
        }
        return std::atan2(im, re);
    };
    double d = phaseAt(start + N) - phaseAt(start);
    while (d > pi<double>) d -= 2.0 * pi<double>;
    while (d < -pi<double>) d += 2.0 * pi<double>;
    return expected + d * kFs / (2.0 * pi<double> * static_cast<double>(N));
}

double cents(double measured, double expected) { return 1200.0 * std::log2(measured / expected); }

double rms(const std::vector<double>& x, size_t from, size_t to)
{
    double s = 0.0;
    for (size_t i = from; i < to; ++i) s += x[i] * x[i];
    return std::sqrt(s / static_cast<double>(to - from));
}

/** Bessel function of the first kind by its power series (|x| small). */
double besselJ(int n, double x)
{
    double sum = 0.0, term = std::pow(0.5 * x, n);
    for (int k = 1; k <= n; ++k) term /= k;
    for (int k = 0; k < 40; ++k)
    {
        sum += term;
        term *= -(0.25 * x * x) / (static_cast<double>(k + 1) * static_cast<double>(k + 1 + n));
    }
    return sum;
}

/** A plain sine voice: one sine oscillator, filter off, instant envelope. */
void sineVoice(Synth& s)
{
    s.setParameter(P::Osc1Wave, 0.0f);
    s.setParameter(P::FilterType, 0.0f);
    s.setParameter(P::Env1Attack, 0.0f);
    s.setParameter(P::MasterVolume, 0.0f);
}

} // namespace

// ============================================================================
// Parameter table
// ============================================================================

DSPARK_TEST(Synth_parameter_table_is_complete_and_addressable)
{
    EXPECT_EQ(Synth::kNumParams, static_cast<int>(synthesizer::kParams.size()));
    for (int i = 0; i < Synth::kNumParams; ++i)
    {
        const auto& info = Synth::getParamInfo(static_cast<P>(i));
        EXPECT_EQ(Synth::findParam(info.id), i);
        if (info.labels != nullptr)
        {
            // A choice names each of its steps + 1 positions.
            for (int k = 0; k <= info.steps; ++k)
                EXPECT_TRUE(info.labels[k] != nullptr && info.labels[k][0] != '\0');
        }
    }
    EXPECT_EQ(Synth::findParam("no.such.param"), -1);

    Synth s;
    s.setParameter(P::FilterCutoff, 1.0e9f);
    EXPECT_EQ(s.getParameter(P::FilterCutoff), 20000.0f);          // clamped
    s.setParameter(P::Unison, 3.4f);
    EXPECT_EQ(s.getParameter(P::Unison), 3.0f);                     // rounded to its steps
    s.setParameter(P::Unison, std::numeric_limits<float>::quiet_NaN());
    EXPECT_EQ(s.getParameter(P::Unison), 3.0f);                     // NaN ignored
    EXPECT_TRUE(s.setParameter("filter.resonance", 0.25f));
    EXPECT_EQ(s.getParameter(P::FilterResonance), 0.25f);
    EXPECT_FALSE(s.setParameter("filter.nope", 0.25f));
}

// ============================================================================
// Pitch
// ============================================================================

DSPARK_TEST(Synth_pitch_is_exact_on_every_engine_and_offset)
{
    // Sine on each engine: analog oscillator 1, FM carrier alone, wavetable
    // Basic frame 0. Expected 440 * 2^((key - 69) / 12) within 0.01 cent.
    double worst = 0.0;
    for (int engine = 0; engine < 3; ++engine)
        for (int key : { 33, 69, 93 })
        {
            Synth s;
            sineVoice(s);
            s.setParameter(P::Engine, static_cast<float>(engine));
            s.prepare({ kFs, 256, 2 }, 4);
            const auto x = left(renderStereo(s, 40000, 256, [&](Synth& sy, int pos, int n) {
                at(0, pos, n, [&](int o) { sy.noteOn(key, 1.0, o); });
            }));
            const double f = 440.0 * std::exp2((key - 69) / 12.0);
            worst = std::max(worst, std::abs(cents(toneHz(x, 4000, f), f)));
        }
    // Offsets: octave, semitone, fine, master tune and a full pitch bend.
    {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Osc1Octave, -1.0f);
        s.setParameter(P::Osc1Semitone, 7.0f);
        s.setParameter(P::Osc1Fine, 25.0f);
        s.setParameter(P::MasterTune, -10.0f);
        s.setParameter(P::BendRange, 5.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = left(renderStereo(s, 40000, 256, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(60, 1.0, o); sy.setPitchBend(-1.0, o); });
        }));
        const double f = 440.0 * std::exp2((60 - 69 - 12 + 7 + 0.25 - 0.10 - 5.0) / 12.0);
        worst = std::max(worst, std::abs(cents(toneHz(x, 4000, f), f)));
    }
    std::cout << "  worst pitch error " << worst << " cents\n";
    EXPECT_LT(worst, 0.01);
}

// osc.triangleShape picks the triangle of the three oscillators and of the
// sub-oscillator, and nothing else: a saw and a square sub play the same
// samples whichever shape is chosen.
DSPARK_TEST(Synth_triangle_shape_reaches_every_triangle_and_nothing_else)
{
    const auto play = [](float oscWave, float subLevel, float subWave, float shape) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Osc1Wave, oscWave);
        s.setParameter(P::Osc1Level, 1.0f - subLevel);
        s.setParameter(P::SubLevel, subLevel);
        s.setParameter(P::SubWave, subWave);
        s.setParameter(P::TriangleShape, shape);
        s.prepare({ kFs, 256, 2 }, 4);
        return left(renderStereo(s, 12000, 256, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(57, 1.0, o); });
        }));
    };
    const auto apart = [](const std::vector<double>& a, const std::vector<double>& b) {
        double d = 0.0;
        for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
        return d;
    };
    const double osc = apart(play(1.0f, 0.0f, 0.0f, 0.0f), play(1.0f, 0.0f, 0.0f, 1.0f));
    const double sub = apart(play(2.0f, 1.0f, 1.0f, 0.0f), play(2.0f, 1.0f, 1.0f, 1.0f));
    const double saw = apart(play(2.0f, 0.0f, 0.0f, 0.0f), play(2.0f, 0.0f, 0.0f, 1.0f));
    const double square = apart(play(2.0f, 1.0f, 0.0f, 0.0f), play(2.0f, 1.0f, 0.0f, 1.0f));
    std::cout << "  analog against linear: oscillator " << osc << ", sub " << sub << "\n";
    EXPECT_GT(osc, 0.01);
    EXPECT_GT(sub, 0.01);
    EXPECT_EQ(saw, 0.0);
    EXPECT_EQ(square, 0.0);
}

// ============================================================================
// Timing and determinism
// ============================================================================

DSPARK_TEST(Synth_note_starts_at_its_sample_offset)
{
    // A saw starts at its steady-state value (non-zero) with an instant
    // attack: nothing before the offset, sound from it on, in any block size.
    for (int block : { 64, 1000 })
    {
        Synth s;
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::FilterType, 0.0f);
        s.prepare({ kFs, 1024, 2 }, 4);
        const int onset = 777;
        const auto x = left(renderStereo(s, 2000, block, [&](Synth& sy, int pos, int n) {
            at(onset, pos, n, [&](int o) { sy.noteOn(57, 1.0, o); });
        }));
        double before = 0.0;
        for (int i = 0; i < onset; ++i) before = std::max(before, std::abs(x[static_cast<size_t>(i)]));
        EXPECT_EQ(before, 0.0);
        EXPECT_GT(std::abs(x[static_cast<size_t>(onset)]), 1e-3);
    }
}

DSPARK_TEST(Synth_output_is_identical_for_any_block_size)
{
    // Unison, drift, glide, sync, sub, noise, the filter envelope, free and
    // per-note LFOs, matrix routings, a bend, the wheel, overlapping notes
    // and a sample zone, at 1x and 2x: every value is a function of the
    // events and the seed, not of where blocks begin.
    std::vector<double> recording(30000);
    for (size_t i = 0; i < recording.size(); ++i)
        recording[i] = 0.4 * std::sin(2.0 * pi<double> * 300.0 * static_cast<double>(i) / 44100.0);
    const double* rec[1] = { recording.data() };
    for (int os : { 0, 1 })
    {
        auto setup = [&](Synth& s) {
            s.setParameter(P::Unison, 3.0f);
            s.setParameter(P::Drift, 0.7f);
            s.setParameter(P::Glide, 80.0f);
            s.setParameter(P::PhaseMode, 1.0f);
            s.setParameter(P::Osc1Wave, 3.0f);
            s.setParameter(P::Osc2Level, 0.6f);
            s.setParameter(P::Osc2Sync, 1.0f);
            s.setParameter(P::Osc2Semitone, 7.0f);
            s.setParameter(P::Osc3Level, 0.3f);
            s.setParameter(P::Osc3Wave, 1.0f);
            s.setParameter(P::SubLevel, 0.4f);
            s.setParameter(P::NoiseLevel, 0.05f);
            s.setParameter(P::SampleLevel, 0.5f);
            s.setParameter(P::FilterCutoff, 800.0f);
            s.setParameter(P::FilterResonance, 0.6f);
            s.setParameter(P::FilterEnvAmount, 3.0f);
            s.setParameter(P::Lfo1Rate, 5.5f);
            s.setParameter(P::Lfo2Shape, 6.0f);
            s.setParameter(P::Lfo2Mode, 0.0f);
            s.setParameter(P::Mod1Source, 9.0f);  s.setParameter(P::Mod1Destination, 1.0f);  s.setParameter(P::Mod1Amount, 0.3f);
            s.setParameter(P::Mod2Source, 10.0f); s.setParameter(P::Mod2Destination, 11.0f); s.setParameter(P::Mod2Amount, 0.3f);
            s.setParameter(P::Mod3Source, 13.0f); s.setParameter(P::Mod3Destination, 3.0f);  s.setParameter(P::Mod3Amount, 12.0f);
            s.setParameter(P::Mod4Source, 4.0f);  s.setParameter(P::Mod4Destination, 20.0f); s.setParameter(P::Mod4Amount, 2.0f);
            s.setParameter(P::Oversampling, static_cast<float>(os));
            s.prepare({ kFs, 512, 2 }, 6);
            s.loadSample(AudioBufferView<const double>(rec, 1, 30000), 44100.0, 62);
        };
        auto events = [](Synth& sy, int pos, int n) {
            static const int times[] = { 100, 3000, 9000, 9001, 20000, 33333, 41000, 52000 };
            static const int keys[] = { 48, 55, 60, 64, 67, 72, 48, 79 };
            for (int i = 0; i < 8; ++i)
            {
                at(times[i], pos, n, [&](int o) { sy.noteOn(keys[i], 0.5 + 0.05 * i, o); });
                at(times[i] + 15000, pos, n, [&](int o) { sy.noteOff(keys[i], 0.3, o); });
            }
            at(31000, pos, n, [&](int o) { sy.setPitchBend(0.5, o); });
            at(45000, pos, n, [&](int o) { sy.setModWheel(0.8, o); });
        };
        std::vector<double> reference;
        bool identical = true;
        for (int block : { 512, 1, 7, 64, 333 })
        {
            Synth s;
            setup(s);
            const auto out = renderStereo(s, 72000, block, events);
            if (reference.empty()) reference = out;
            else identical = identical && out == reference;
        }
        EXPECT_TRUE(identical);
        EXPECT_GT(rms(reference, 0, reference.size()), 1e-3);
    }
}

DSPARK_TEST(Synth_seed_repeats_and_changes_the_randomness)
{
    auto run = [](int seed) {
        Synth s;
        s.setParameter(P::Drift, 1.0f);
        s.setParameter(P::PhaseMode, 1.0f);
        s.setParameter(P::Unison, 2.0f);
        s.setParameter(P::NoiseLevel, 0.2f);
        s.setParameter(P::Seed, static_cast<float>(seed));
        s.prepare({ kFs, 256, 2 }, 4);
        return renderStereo(s, 20000, 256, [](Synth& sy, int pos, int n) {
            at(10, pos, n, [&](int o) { sy.noteOn(60, 0.8, o); });
        });
    };
    EXPECT_TRUE(run(7) == run(7));
    EXPECT_FALSE(run(7) == run(8));
}

// ============================================================================
// Envelope and velocity
// ============================================================================

DSPARK_TEST(Synth_amplifier_envelope_times_and_velocity)
{
    // Attack 50 ms reaches full level at 50 ms; velocity 0.5 with a 24 dB
    // range plays 12 dB down.
    Synth s;
    sineVoice(s);
    s.setParameter(P::Env1Attack, 50.0f);
    s.setParameter(P::Env1Decay, 10.0f);
    s.setParameter(P::Env1Sustain, 1.0f);
    s.prepare({ kFs, 256, 2 }, 4);
    const auto x = left(renderStereo(s, 12000, 256, [](Synth& sy, int pos, int n) {
        at(0, pos, n, [&](int o) { sy.noteOn(81, 1.0, o); });
    }));
    // Envelope reading: peak of each 1 ms window (48 samples, ~41 cycles of 880 Hz).
    int reached = -1;
    for (int w = 0; w + 48 <= 12000; w += 48)
    {
        double peak = 0.0;
        for (int i = w; i < w + 48; ++i) peak = std::max(peak, std::abs(x[static_cast<size_t>(i)]));
        if (reached < 0 && peak > 0.999) reached = w;
    }
    std::cout << "  full level reached in the window starting at " << reached / 48.0 << " ms\n";
    EXPECT_NEAR(reached / 48.0, 49.0, 1.5);

    auto level = [](double velocity) {
        Synth sv;
        sineVoice(sv);
        sv.prepare({ kFs, 256, 2 }, 4);
        const auto y = left(renderStereo(sv, 24000, 256, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(69, velocity, o); });
        }));
        return rms(y, 4800, 24000);
    };
    const double drop = 20.0 * std::log10(level(0.5) / level(1.0));
    std::cout << "  velocity 0.5: " << drop << " dB\n";
    EXPECT_NEAR(drop, -12.0, 0.01);
}

// ============================================================================
// Voices
// ============================================================================

DSPARK_TEST(Synth_stealing_and_release_never_click)
{
    // Polyphony 3, eight overlapping sine notes: stolen voices fade over 3 ms.
    // The largest sample step stays within that of the summed sines at full
    // level (each contributes at most 2 pi f / fs per sample).
    Synth s;
    sineVoice(s);
    s.setParameter(P::Polyphony, 3.0f);
    s.setParameter(P::Env1Release, 5.0f);
    s.prepare({ kFs, 256, 2 }, 8);
    double maxStep = 0.0;
    int maxActive = 0;
    std::vector<double> l(256), r(256);
    double* ch[2] = { l.data(), r.data() };
    double prev = 0.0;
    for (int b = 0; b < 200; ++b)
    {
        if (b % 10 == 0 && b < 80) s.noteOn(60 + b / 10 * 2, 1.0, (b * 37) % 256);
        if (b == 120) s.allNotesOff(100);
        s.processBlock(AudioBufferView<double>(ch, 2, 256));
        for (int i = 0; i < 256; ++i)
        {
            maxStep = std::max(maxStep, std::abs(l[static_cast<size_t>(i)] - prev));
            prev = l[static_cast<size_t>(i)];
        }
        maxActive = std::max(maxActive, s.getActiveVoiceCount());
    }
    // Three sustained sines up to 74 (587 Hz), plus one fading: bound by four.
    const double bound = 4.0 * 2.0 * pi<double> * 587.33 / kFs;
    std::cout << "  max step " << maxStep << " (bound " << bound << "), voices at most " << maxActive << "\n";
    EXPECT_LT(maxStep, bound);
    EXPECT_LT(maxActive, 5);
    EXPECT_EQ(s.getActiveVoiceCount(), 0);
}

DSPARK_TEST(Synth_legato_glides_without_retriggering)
{
    // Legato, 100 ms glide: the second key moves the pitch from 60 to 72
    // over 100 ms (midway at 66) and the level never dips.
    Synth s;
    sineVoice(s);
    s.setParameter(P::VoiceMode, 2.0f);
    s.setParameter(P::Glide, 100.0f);
    s.setParameter(P::Env1Attack, 20.0f);
    s.prepare({ kFs, 256, 2 }, 4);
    const int second = 9600;
    const auto x = left(renderStereo(s, 30000, 256, [&](Synth& sy, int pos, int n) {
        at(0, pos, n, [&](int o) { sy.noteOn(60, 1.0, o); });
        at(second, pos, n, [&](int o) { sy.noteOn(72, 1.0, o); });
    }));
    // Instantaneous frequency from zero crossings around 50 ms into the glide.
    auto crossingsHz = [&](int from, int to) {
        std::vector<double> times;
        for (int i = from + 1; i < to; ++i)
            if (x[static_cast<size_t>(i - 1)] < 0.0 && x[static_cast<size_t>(i)] >= 0.0)
                times.push_back(i - 1 + x[static_cast<size_t>(i - 1)] / (x[static_cast<size_t>(i - 1)] - x[static_cast<size_t>(i)]));
        return (times.size() - 1) * kFs / (times.back() - times.front());
    };
    const double mid = crossingsHz(second + 2400 - 300, second + 2400 + 300);
    const double midSemis = 69.0 + 12.0 * std::log2(mid / 440.0);
    std::cout << "  pitch halfway through the glide " << midSemis << "\n";
    EXPECT_NEAR(midSemis, 66.0, 0.3);
    const double end = crossingsHz(second + 6000, second + 9000);
    EXPECT_NEAR(69.0 + 12.0 * std::log2(end / 440.0), 72.0, 0.01);
    // No retrigger: the level around the second key stays at full scale.
    EXPECT_GT(rms(x, static_cast<size_t>(second), static_cast<size_t>(second) + 2400), 0.69);
    EXPECT_EQ(s.getActiveVoiceCount(), 1);
}

DSPARK_TEST(Synth_sustain_pedal_holds_released_keys)
{
    Synth s;
    sineVoice(s);
    s.setParameter(P::Env1Release, 10.0f);
    s.prepare({ kFs, 256, 2 }, 4);
    const auto x = left(renderStereo(s, 48000, 256, [](Synth& sy, int pos, int n) {
        at(0, pos, n, [&](int o) { sy.setSustainPedal(true, o); sy.noteOn(64, 1.0, o); });
        at(4800, pos, n, [&](int o) { sy.noteOff(64, 0.0, o); });
        at(24000, pos, n, [&](int o) { sy.setSustainPedal(false, o); });
    }));
    EXPECT_GT(rms(x, 9600, 24000), 0.6);     // held by the pedal
    EXPECT_LT(rms(x, 26400, 48000), 1e-4);   // released with it
}

// A note with a single oscillator copy keeps its repeatable attack. With
// unison, the default reproduces Random for every copy, also on a retrigger.
DSPARK_TEST(Synth_default_phase_spreads_only_unison)
{
    auto play = [](float copies, int mode, int block) {
        Synth s;
        s.setParameter(P::Unison, copies);
        s.setParameter(P::UnisonDetune, 35.0f);
        s.setParameter(P::UnisonSpread, 0.9f);
        s.setParameter(P::FilterType, 0.0f);
        if (mode >= 0) s.setParameter(P::PhaseMode, static_cast<float>(mode));
        s.prepare({ kFs, 256, 2 }, 2);
        return renderStereo(s, 4096, block, [](Synth& sy, int pos, int n) {
            at(33, pos, n, [&](int o) { sy.noteOn(57, 1.0, o); });
            at(1301, pos, n, [&](int o) { sy.noteOff(57, 0.0, o); });
            at(2057, pos, n, [&](int o) { sy.noteOn(57, 1.0, o); });
        });
    };
    for (int copies = 1; copies <= Synth::kMaxUnison; ++copies)
    {
        const float count = static_cast<float>(copies);
        const auto initial = play(count, -1, 127);
        const auto reset = play(count, 0, 256);
        const auto random = play(count, 1, 256);
        EXPECT_TRUE(reset != random);
        EXPECT_TRUE(initial == (copies == 1 ? reset : random));
    }
}

DSPARK_TEST(Synth_unison_detunes_spreads_and_keeps_its_level)
{
    auto run = [](int unison, double spread) {
        Synth s;
        s.setParameter(P::Unison, static_cast<float>(unison));
        s.setParameter(P::UnisonDetune, 30.0f);
        s.setParameter(P::UnisonSpread, static_cast<float>(spread));
        s.setParameter(P::PhaseMode, 1.0f);
        s.setParameter(P::FilterType, 0.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        return renderStereo(s, 48000, 256, [](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(57, 1.0, o); });
        });
    };
    const auto one = run(1, 0.0), four = run(4, 1.0), narrow = run(4, 0.0);
    const double levelDb = 20.0 * std::log10(rms(four, 9600, four.size()) / rms(one, 9600, one.size()));
    std::cout << "  unison 4 level " << levelDb << " dB against 1\n";
    EXPECT_NEAR(levelDb, 0.0, 2.0);
    double diffSpread = 0.0, diffNarrow = 0.0;
    for (size_t i = 0; i < four.size(); i += 2)
    {
        diffSpread = std::max(diffSpread, std::abs(four[i] - four[i + 1]));
        diffNarrow = std::max(diffNarrow, std::abs(narrow[i] - narrow[i + 1]));
    }
    EXPECT_GT(diffSpread, 0.1);    // spread: left and right differ
    EXPECT_EQ(diffNarrow, 0.0);    // no spread: mono

    // Opposite pans mirror exactly.
    auto panned = [](float pan) {
        Synth s;
        s.setParameter(P::AmpPan, pan);
        s.setParameter(P::FilterType, 0.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        return renderStereo(s, 4800, 256, [](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(57, 1.0, o); });
        });
    };
    const auto toRight = panned(0.3f), toLeft = panned(-0.3f);
    bool mirrored = true;
    for (size_t i = 0; i < toRight.size(); i += 2)
        mirrored = mirrored && toRight[i] == toLeft[i + 1] && toRight[i + 1] == toLeft[i];
    EXPECT_TRUE(mirrored);
    EXPECT_GT(rms(toRight, 0, toRight.size()), 0.1);
}

// ============================================================================
// Filter
// ============================================================================

DSPARK_TEST(Synth_filters_have_their_slopes)
{
    // White noise through each type, cutoff 1 kHz: the stopband falls by
    // about 24 dB per octave (ladder LP24) or 12 (SVF LP) between 4 and 8 kHz,
    // and the high-pass keeps the top while cutting below.
    auto spectrum = [](int type) {
        Synth s;
        s.setParameter(P::Osc1Level, 0.0f);
        s.setParameter(P::NoiseLevel, 1.0f);
        s.setParameter(P::FilterType, static_cast<float>(type));
        s.setParameter(P::FilterCutoff, 1000.0f);
        s.prepare({ kFs, 512, 2 }, 4);
        const auto x = left(renderStereo(s, 48000 * 4, 512, [](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(60, 1.0, o); });
        }));
        // Averaged power per band from 4096-point Hann spectra.
        constexpr size_t N = 4096;
        std::vector<double> win(N), t(N), f(N + 2), power(N / 2 + 1, 0.0);
        WindowFunctions<double>::hann(win.data(), static_cast<int>(N), false);
        FFTReal<double> fft(N);
        for (size_t start = 9600; start + N <= x.size(); start += N)
        {
            for (size_t i = 0; i < N; ++i) t[i] = x[start + i] * win[i];
            fft.forward(t.data(), f.data());
            for (size_t k = 0; k <= N / 2; ++k) power[k] += f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1];
        }
        return [power](double hz) {
            const auto k = static_cast<size_t>(std::llround(hz / (kFs / N)));
            double sum = 0.0;
            for (size_t j = k - 4; j <= k + 4; ++j) sum += power[j];
            return 10.0 * std::log10(sum);
        };
    };
    const auto ladder = spectrum(1), svf = spectrum(5), hp = spectrum(6);
    const double ladderSlope = ladder(4000.0) - ladder(8000.0);
    const double svfSlope = svf(4000.0) - svf(8000.0);
    std::cout << "  octave 4-8 kHz: ladder " << ladderSlope << " dB, svf " << svfSlope << " dB\n";
    EXPECT_NEAR(ladderSlope, 24.0, 3.0);
    EXPECT_NEAR(svfSlope, 12.0, 2.0);
    EXPECT_GT(hp(8000.0) - hp(250.0), 20.0);
}

DSPARK_TEST(Synth_filter_envelope_opens_and_closes_the_filter)
{
    // Cutoff 200 Hz plus 5 octaves of envelope (decay 200 ms, sustain 0): the
    // early sound carries far more energy above 1 kHz than the late one.
    Synth s;
    s.setParameter(P::FilterCutoff, 200.0f);
    s.setParameter(P::FilterEnvAmount, 5.0f);
    s.setParameter(P::Env2Attack, 1.0f);
    s.setParameter(P::Env2Decay, 200.0f);
    s.prepare({ kFs, 256, 2 }, 4);
    const auto x = left(renderStereo(s, 48000, 256, [](Synth& sy, int pos, int n) {
        at(0, pos, n, [&](int o) { sy.noteOn(45, 1.0, o); });
    }));
    // Share of the energy above 1 kHz in a 4096-sample window.
    auto highShareDb = [&](size_t from) {
        constexpr size_t N = 4096;
        std::vector<double> win(N), t(N), f(N + 2);
        WindowFunctions<double>::hann(win.data(), static_cast<int>(N), false);
        for (size_t i = 0; i < N; ++i) t[i] = x[from + i] * win[i];
        FFTReal<double> fft(N);
        fft.forward(t.data(), f.data());
        double high = 0.0, all = 0.0;
        for (size_t k = 1; k <= N / 2; ++k)
        {
            const double p = f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1];
            all += p;
            if (static_cast<double>(k) * kFs / N > 1000.0) high += p;
        }
        return 10.0 * std::log10(high / all);
    };
    const double early = highShareDb(480), late = highShareDb(40000);
    std::cout << "  energy above 1 kHz: early " << early << " dB, late " << late << " dB\n";
    EXPECT_GT(early - late, 30.0);
}

// ============================================================================
// Modulation
// ============================================================================

DSPARK_TEST(Synth_lfo_vibrato_depth_follows_the_matrix_and_the_wheel)
{
    // LFO 1 (sine, 4 Hz) to Pitch, 0.5 semitone, via the mod wheel: no
    // vibrato with the wheel down, +-0.5 semitone with it up.
    auto excursion = [](double wheel) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Lfo1Rate, 4.0f);
        s.setParameter(P::Mod1Source, static_cast<float>(Synth::ModSource::Lfo1));
        s.setParameter(P::Mod1Via, static_cast<float>(Synth::ModSource::ModWheel));
        s.setParameter(P::Mod1Destination, static_cast<float>(Synth::ModDest::Pitch));
        s.setParameter(P::Mod1Amount, 0.5f);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = left(renderStereo(s, 48000, 256, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.setModWheel(wheel, o); sy.noteOn(69, 1.0, o); });
        }));
        // Period-by-period frequency from zero crossings.
        double lo = 1e9, hi = 0.0, last = -1.0;
        for (size_t i = 1; i < x.size(); ++i)
            if (x[i - 1] < 0.0 && x[i] >= 0.0)
            {
                const double t = static_cast<double>(i - 1) + x[i - 1] / (x[i - 1] - x[i]);
                if (last > 4800.0)
                {
                    const double st = 12.0 * std::log2(kFs / (t - last) / 440.0);
                    lo = std::min(lo, st);
                    hi = std::max(hi, st);
                }
                last = t;
            }
        return std::make_pair(lo, hi);
    };
    const auto off = excursion(0.0), on = excursion(1.0);
    std::cout << "  vibrato wheel 0: " << off.first << ".." << off.second
              << " st, wheel 1: " << on.first << ".." << on.second << " st\n";
    EXPECT_NEAR(off.first, 0.0, 1e-3);
    EXPECT_NEAR(off.second, 0.0, 1e-3);
    EXPECT_NEAR(on.first, -0.5, 0.02);
    EXPECT_NEAR(on.second, 0.5, 0.02);
}

DSPARK_TEST(Synth_free_lfo_is_shared_by_every_voice)
{
    // A free-running square LFO on the amplifier gates two notes started at
    // different times in step; a per-note one restarts with each note.
    auto gates = [](int mode) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Lfo1Shape, 4.0f);
        s.setParameter(P::Lfo1Rate, 10.0f);
        s.setParameter(P::Lfo1Mode, static_cast<float>(mode));
        s.setParameter(P::Mod1Source, static_cast<float>(Synth::ModSource::Lfo1));
        s.setParameter(P::Mod1Destination, static_cast<float>(Synth::ModDest::Amp));
        s.setParameter(P::Mod1Amount, -1.0f);   // gain 1 - lfo: 0 on high, 2 on low halves
        s.prepare({ kFs, 256, 2 }, 4);
        Synth t;
        sineVoice(t);
        t.setParameter(P::Lfo1Shape, 4.0f);
        t.setParameter(P::Lfo1Rate, 10.0f);
        t.setParameter(P::Lfo1Mode, static_cast<float>(mode));
        t.setParameter(P::Mod1Source, static_cast<float>(Synth::ModSource::Lfo1));
        t.setParameter(P::Mod1Destination, static_cast<float>(Synth::ModDest::Amp));
        t.setParameter(P::Mod1Amount, -1.0f);
        t.prepare({ kFs, 256, 2 }, 4);
        // The same note started 1000 samples later in the second synth.
        const auto a = left(renderStereo(s, 24000, 256, [](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(69, 1.0, o); });
        }));
        const auto b = left(renderStereo(t, 24000, 256, [](Synth& sy, int pos, int n) {
            at(1000, pos, n, [&](int o) { sy.noteOn(69, 1.0, o); });
        }));
        // Silent stretches (gain 0) of each, sampled every 100 samples.
        int agree = 0, count = 0;
        for (size_t i = 6000; i + 100 < a.size(); i += 100)
        {
            const bool qa = rms(a, i, i + 48) < 1e-3;
            const bool qb = rms(b, i, i + 48) < 1e-3;
            agree += (qa == qb) ? 1 : 0;
            ++count;
        }
        return static_cast<double>(agree) / count;
    };
    const double freeAgreement = gates(0), retriggerAgreement = gates(1);
    std::cout << "  gate agreement: free " << freeAgreement << ", retrigger " << retriggerAgreement << "\n";
    EXPECT_GT(freeAgreement, 0.9);
    EXPECT_LT(retriggerAgreement, 0.7);
}

// ============================================================================
// FM
// ============================================================================

DSPARK_TEST(Synth_fm_sidebands_follow_the_bessel_functions)
{
    // Operator 2 (ratio 0.25, level 0.05: index 4 pi 0.05) modulates operator
    // 1 at 1500 Hz. Everything is a multiple of 375 Hz, whose period is 128
    // samples, so a rectangular DFT over whole periods is exact: the
    // sidebands at 1500 + 375 n relative to the carrier are J_n / J_0.
    Synth s;
    s.setParameter(P::Engine, 1.0f);
    s.setParameter(P::FilterType, 0.0f);
    s.setParameter(P::Op2Level, 0.05f);
    s.setParameter(P::Op2Ratio, 0.25f);
    s.setParameter(P::Op1Attack, 0.0f);
    s.setParameter(P::Op2Attack, 0.0f);
    const double key = 69.0 + 12.0 * std::log2(1500.0 / 440.0);
    s.setParameter(P::MasterTune, static_cast<float>(100.0 * (key - std::floor(key))));
    s.prepare({ kFs, 256, 2 }, 4);
    const auto x = left(renderStereo(s, 48000, 256, [&](Synth& sy, int pos, int n) {
        at(0, pos, n, [&](int o) { sy.noteOn(static_cast<int>(std::floor(key)), 1.0, o); });
    }));
    // Refine: measure the carrier frequency and confirm it sits on 1500 Hz.
    const double fc = toneHz(x, 8000, 1500.0);
    EXPECT_NEAR(cents(fc, 1500.0), 0.0, 0.005);
    auto amplitude = [&](double hz) {
        constexpr size_t N = 128 * 200;
        double re = 0.0, im = 0.0;
        for (size_t i = 0; i < N; ++i)
        {
            const double t = static_cast<double>(i);
            re += x[12000 + i] * std::cos(2.0 * pi<double> * hz * t / kFs);
            im += x[12000 + i] * std::sin(2.0 * pi<double> * hz * t / kFs);
        }
        return std::hypot(re, im);
    };
    const double beta = 4.0 * pi<double> * 0.05;
    const double carrier = amplitude(1500.0);
    double worst = 0.0;
    for (int n = 1; n <= 3; ++n)
    {
        const double measured = 20.0 * std::log10(amplitude(1500.0 + 375.0 * n) / carrier);
        const double expected = 20.0 * std::log10(std::abs(besselJ(n, beta) / besselJ(0, beta)));
        worst = std::max(worst, std::abs(measured - expected));
    }
    std::cout << "  worst sideband error " << worst << " dB\n";
    EXPECT_LT(worst, 0.01);
}

// ============================================================================
// Wavetable
// ============================================================================

DSPARK_TEST(Synth_wavetable_position_morphs_the_timbre)
{
    // Basic bank: position 0 is a sine (no second harmonic), position 0.4 is
    // frame 2, the saw (second harmonic at half the fundamental).
    auto secondHarmonicDb = [](double position) {
        Synth s;
        s.setParameter(P::Engine, 2.0f);
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Wt1Position, static_cast<float>(position));
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = left(renderStereo(s, 30000, 256, [](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(57, 1.0, o); });
        }));
        auto amp = [&](double hz) {
            double re = 0.0, im = 0.0;
            for (size_t i = 0; i < 19200; ++i)
            {
                const double t = static_cast<double>(i);
                re += x[9600 + i] * std::cos(2.0 * pi<double> * hz * t / kFs);
                im += x[9600 + i] * std::sin(2.0 * pi<double> * hz * t / kFs);
            }
            return std::hypot(re, im);
        };
        return 20.0 * std::log10(amp(440.0) / amp(220.0));
    };
    const double sine = secondHarmonicDb(0.0), saw = secondHarmonicDb(0.4);
    std::cout << "  second harmonic: sine frame " << sine << " dB, saw frame " << saw << " dB\n";
    EXPECT_LT(sine, -100.0);
    EXPECT_NEAR(saw, -6.0206, 0.01);
}

// ============================================================================
// Sample source
// ============================================================================

DSPARK_TEST(Synth_sample_source_matches_sampler)
{
    // The same looped zone through Sampler and through the synthesizer's
    // sample source (envelopes, velocity range and gains matched, filter
    // off): one note at the root (gather form) and one a fifth up (scatter
    // form). They share the zone reader, so they agree to rounding.
    std::vector<double> rec(40000);
    for (size_t i = 0; i < rec.size(); ++i)
    {
        const double t = static_cast<double>(i) / 44100.0;
        rec[i] = 0.5 * std::sin(2.0 * pi<double> * 330.0 * t) + 0.2 * std::sin(2.0 * pi<double> * 1271.0 * t);
    }
    const double* chans[1] = { rec.data() };
    SampleZoneSpec<double> zone;
    zone.audio = AudioBufferView<const double>(chans, 1, 40000);
    zone.sampleRate = 44100.0;
    zone.rootKey = 64;
    zone.tuneCents = 13.0;
    zone.loopMode = SampleLoopMode::Sustain;
    zone.loopStart = 10000;
    zone.loopEnd = 30000;
    zone.loopCrossfade = 800;

    for (int key : { 64, 71 })
    {
        Sampler<double> sampler;
        sampler.prepare({ kFs, 256, 2 }, 4);
        sampler.setZones(std::span<const SampleZoneSpec<double>>(&zone, 1));
        sampler.setEnvelope(1.0, 100.0, 1.0, 100.0);

        Synth synth;
        synth.setParameter(P::Osc1Level, 0.0f);
        synth.setParameter(P::SampleLevel, 1.0f);
        synth.setParameter(P::FilterType, 0.0f);
        synth.setParameter(P::MasterVolume, 0.0f);
        synth.setParameter(P::Env1Attack, 1.0f);
        synth.setParameter(P::Env1Decay, 100.0f);
        synth.setParameter(P::Env1Sustain, 1.0f);
        synth.setParameter(P::Env1Release, 100.0f);
        synth.prepare({ kFs, 256, 2 }, 4);
        synth.setSampleZones(std::span<const SampleZoneSpec<double>>(&zone, 1));

        std::vector<double> a(256), b(256), c(256), d(256);
        double* sa[2] = { a.data(), b.data() };
        double* sb[2] = { c.data(), d.data() };
        double worst = 0.0, peak = 0.0;
        for (int blk = 0; blk < 400; ++blk)
        {
            if (blk == 1) { sampler.noteOn(key, 0.8, 17); synth.noteOn(key, 0.8, 17); }
            if (blk == 250) { sampler.noteOff(key, 5); synth.noteOff(key, 0.0, 5); }
            sampler.processBlock(AudioBufferView<double>(sa, 2, 256));
            synth.processBlock(AudioBufferView<double>(sb, 2, 256));
            for (int i = 0; i < 256; ++i)
            {
                worst = std::max(worst, std::abs(a[static_cast<size_t>(i)] - c[static_cast<size_t>(i)]));
                worst = std::max(worst, std::abs(b[static_cast<size_t>(i)] - d[static_cast<size_t>(i)]));
                peak = std::max(peak, std::abs(a[static_cast<size_t>(i)]));
            }
        }
        std::cout << "  key " << key << ": peak " << peak << ", largest difference " << worst << "\n";
        EXPECT_GT(peak, 0.3);
        EXPECT_LT(worst, 1e-9);
    }
}

// ============================================================================
// Oversampling, state and robustness
// ============================================================================

DSPARK_TEST(Synth_oversampling_reports_its_latency_exactly)
{
    // A 1x and a 2x/4x render of the same slow-attack note: the half-level
    // crossing of the envelope moves by exactly the reported latency.
    auto crossing = [](int os, int& latency) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Env1Attack, 20.0f);
        s.setParameter(P::Oversampling, static_cast<float>(os));
        s.prepare({ kFs, 256, 2 }, 4);
        latency = s.getLatency();
        const auto x = left(renderStereo(s, 9600, 256, [](Synth& sy, int pos, int n) {
            at(300, pos, n, [&](int o) { sy.noteOn(45, 1.0, o); });
        }));
        // Envelope of a 110 Hz sine by the running peak over 436 samples (one period).
        for (size_t i = 436; i < x.size(); ++i)
        {
            double peak = 0.0;
            for (size_t j = i - 436; j < i; ++j) peak = std::max(peak, std::abs(x[j]));
            if (peak > 0.5) return static_cast<double>(i);
        }
        return -1.0;
    };
    int l1 = 0, l2 = 0, l4 = 0;
    const double c1 = crossing(0, l1), c2 = crossing(1, l2), c4 = crossing(2, l4);
    EXPECT_EQ(l1, 0);
    EXPECT_EQ(l2, 64);
    EXPECT_EQ(l4, 68);
    EXPECT_NEAR(c2 - c1, l2, 1.0);
    EXPECT_NEAR(c4 - c1, l4, 1.0);
}

DSPARK_TEST(Synth_new_and_saved_patches_keep_their_phase_and_ladder_choices)
{
    Synth s;
    EXPECT_EQ(s.getParameter(P::PhaseMode), 2.0f);
    EXPECT_EQ(s.getParameter(P::FilterLadderSelfOscillation), 1.0f);
    const auto fresh = s.getState();

    // Patches saved before either control was written used Reset and
    // stopped at the self-oscillation boundary.
    StateWriter legacy(stateId("SYNT"), 1);
    legacy.write("voice.unison", 7.0f);
    const auto old = legacy.blob();
    EXPECT_TRUE(s.setState(old.data(), old.size()));
    EXPECT_EQ(s.getParameter(P::Unison), 7.0f);
    EXPECT_EQ(s.getParameter(P::PhaseMode), 0.0f);
    EXPECT_EQ(s.getParameter(P::FilterLadderSelfOscillation), 0.0f);

    StateWriter selected(stateId("SYNT"), 1);
    selected.write("voice.phase", 1.0f);
    selected.write("filter.ladderSelfOscillation", 1.0f);
    const auto chosen = selected.blob();
    EXPECT_TRUE(s.setState(chosen.data(), chosen.size()));
    EXPECT_EQ(s.getParameter(P::PhaseMode), 1.0f);
    EXPECT_EQ(s.getParameter(P::FilterLadderSelfOscillation), 1.0f);

    s.setParameter(P::PhaseMode, 0.0f);
    s.setParameter(P::FilterLadderSelfOscillation, 0.0f);
    const auto disabled = s.getState();
    EXPECT_TRUE(s.setState(fresh.data(), fresh.size()));
    EXPECT_EQ(s.getParameter(P::PhaseMode), 2.0f);
    EXPECT_EQ(s.getParameter(P::FilterLadderSelfOscillation), 1.0f);
    EXPECT_TRUE(s.setState(disabled.data(), disabled.size()));
    EXPECT_EQ(s.getParameter(P::PhaseMode), 0.0f);
    EXPECT_EQ(s.getParameter(P::FilterLadderSelfOscillation), 0.0f);
}

DSPARK_TEST(Synth_state_round_trips_every_parameter)
{
    Synth a;
    for (int i = 0; i < Synth::kNumParams; ++i)
    {
        const auto& info = Synth::getParamInfo(static_cast<P>(i));
        // A value away from the default: 30% into the range, rounded for steps.
        a.setParameter(static_cast<P>(i), info.minValue + 0.3f * (info.maxValue - info.minValue));
    }
    const auto blob = a.getState();
    Synth b;
    EXPECT_TRUE(b.setState(blob.data(), blob.size()));
    int mismatches = 0;
    for (int i = 0; i < Synth::kNumParams; ++i)
        mismatches += a.getParameter(static_cast<P>(i)) != b.getParameter(static_cast<P>(i)) ? 1 : 0;
    EXPECT_EQ(mismatches, 0);
    // A foreign or damaged blob is refused and leaves the parameters alone.
    std::vector<uint8_t> junk = { 1, 2, 3 };
    EXPECT_FALSE(b.setState(junk.data(), junk.size()));
    EXPECT_EQ(b.getParameter(P::FilterCutoff), a.getParameter(P::FilterCutoff));
}

DSPARK_TEST(Synth_is_silent_and_finite_on_hostile_input)
{
    Synth s;
    double buffer[64] = {};
    double* ch[1] = { buffer };
    s.processBlock(AudioBufferView<double>(ch, 1, 64));   // before prepare: silence
    for (double v : buffer) EXPECT_EQ(v, 0.0);
    s.setParameter(P::FilterResonance, 1.0f);
    s.setParameter(P::FilterDrive, 10.0f);
    s.setParameter(P::Unison, 8.0f);
    s.setParameter(P::Engine, 1.0f);
    s.setParameter(P::Op2Level, 1.0f);
    s.setParameter(P::Op3Level, 1.0f);
    s.setParameter(P::Op4Level, 1.0f);
    s.setParameter(P::FmFeedback, 1.0f);
    s.prepare({ kFs, 64, 1 }, 2);
    s.noteOn(-5, std::numeric_limits<double>::quiet_NaN(), 3);
    s.noteOn(500, 2.0, -7);                 // clamped key, velocity and offset
    s.noteOn(127, 1.0, 1000);               // offset past the block: applied at its end
    s.setPitchBend(std::numeric_limits<double>::infinity());
    s.setController(64, 0.9);
    bool finite = true;
    double peak = 0.0;
    for (int b = 0; b < 400; ++b)
    {
        s.processBlock(AudioBufferView<double>(ch, 1, 64));
        for (double v : buffer)
        {
            finite = finite && std::isfinite(v);
            peak = std::max(peak, std::abs(v));
        }
    }
    EXPECT_TRUE(finite);
    EXPECT_GT(peak, 0.0);
    EXPECT_LT(peak, 16.0);
    // A block longer than prepared is rendered in pieces.
    std::vector<double> big(1000, 1.0);
    double* bigCh[1] = { big.data() };
    s.processBlock(AudioBufferView<double>(bigCh, 1, 1000));
    for (double v : big) EXPECT_TRUE(std::isfinite(v));
}

// ============================================================================
// Lfo
// ============================================================================

DSPARK_TEST(Lfo_shapes_rates_sync_delay_and_seeds)
{
    using L = Lfo<double>;
    // Shapes at quarter-cycle points.
    EXPECT_NEAR(L::valueAt(L::Shape::Sine, 0.25, 0), 1.0, 1e-12);
    EXPECT_NEAR(L::valueAt(L::Shape::Triangle, 0.25, 0), 1.0, 1e-12);
    EXPECT_NEAR(L::valueAt(L::Shape::Triangle, 0.75, 0), -1.0, 1e-12);
    EXPECT_NEAR(L::valueAt(L::Shape::SawUp, 0.0, 0), -1.0, 1e-12);
    EXPECT_NEAR(L::valueAt(L::Shape::SawDown, 0.5, 0), 0.0, 1e-12);
    EXPECT_EQ(L::valueAt(L::Shape::Square, 0.49, 0), 1.0);
    EXPECT_EQ(L::valueAt(L::Shape::Square, 0.51, 0), -1.0);
    // Sample and hold: constant within a cycle, repeatable per seed.
    EXPECT_EQ(L::valueAt(L::Shape::SampleAndHold, 3.1, 9), L::valueAt(L::Shape::SampleAndHold, 3.9, 9));
    EXPECT_NE(L::valueAt(L::Shape::SampleAndHold, 3.1, 9), L::valueAt(L::Shape::SampleAndHold, 4.1, 9));
    EXPECT_NE(L::valueAt(L::Shape::SampleAndHold, 3.1, 9), L::valueAt(L::Shape::SampleAndHold, 3.1, 10));
    // Smooth random: continuous at the cycle boundary.
    EXPECT_NEAR(L::valueAt(L::Shape::SmoothRandom, 5.0 - 1e-9, 4), L::valueAt(L::Shape::SmoothRandom, 5.0, 4), 1e-6);
    double lo = 1.0, hi = -1.0;
    for (int k = 0; k < 10000; ++k)
    {
        const double r = L::random(1, k);
        lo = std::min(lo, r);
        hi = std::max(hi, r);
    }
    EXPECT_TRUE(lo >= -1.0 && hi < 1.0 && lo < -0.99 && hi > 0.99);

    // Rate and tempo sync: 120 BPM eighth notes are 4 Hz.
    L lfo;
    lfo.prepare(48000.0);
    lfo.setRateHz(3.0);
    EXPECT_NEAR(lfo.getRateHz(), 3.0, 1e-12);
    lfo.setTempo(120.0);
    lfo.setDivision(L::Division::Eighth);
    lfo.setTempoSync(true);
    EXPECT_NEAR(lfo.getRateHz(), 4.0, 1e-12);
    lfo.reset();
    (void)lfo.advance(48000);
    EXPECT_NEAR(lfo.getCycles(), 4.0, 1e-9);

    // Delay 100 ms, fade-in 100 ms: silent, then a linear rise.
    lfo.setDelayMs(100.0);
    lfo.setFadeInMs(100.0);
    EXPECT_EQ(lfo.depthAt(4799), 0.0);
    EXPECT_NEAR(lfo.depthAt(4800 + 2400), 0.5, 1e-12);
    EXPECT_EQ(lfo.depthAt(9600), 1.0);
    // advance() reports the value, then moves.
    lfo.setTempoSync(false);
    lfo.setRateHz(1.0);
    lfo.setDelayMs(0.0);
    lfo.setFadeInMs(0.0);
    lfo.setStartPhase(0.25);
    lfo.reset();
    EXPECT_NEAR(lfo.advance(12000), 1.0, 1e-12);   // sine at 0.25
    EXPECT_NEAR(lfo.value(), 0.0, 1e-12);          // half a cycle later... at 0.5
}

// ============================================================================
// Individual note tuning
// ============================================================================

namespace {

template <typename T, typename Player, typename Events>
std::vector<double> tunedRender(Player& player, int total, int block, Events events)
{
    std::vector<double> out(static_cast<size_t>(total));
    std::vector<T> l(static_cast<size_t>(block)), r(static_cast<size_t>(block));
    for (int pos = 0; pos < total; pos += block)
    {
        const int n = std::min(block, total - pos);
        events(player, pos, n);
        T* channels[2] { l.data(), r.data() };
        player.processBlock(AudioBufferView<T>(channels, 2, n));
        for (int i = 0; i < n; ++i) out[static_cast<size_t>(pos + i)] = l[static_cast<size_t>(i)];
    }
    return out;
}

template <typename T>
void tunedSine(Synthesizer<T>& s, int engine = 0)
{
    using Q = typename Synthesizer<T>::Param;
    s.setParameter(Q::Engine, static_cast<float>(engine));
    s.setParameter(Q::Osc1Wave, 0.0f);
    s.setParameter(Q::FilterType, 0.0f);
    s.setParameter(Q::Env1Attack, 0.0f);
    s.setParameter(Q::MasterVolume, 0.0f);
    s.prepare({ kFs, 256, 2 }, 8);
}

template <typename T>
void tunedSample(Sampler<T>& s, double zoneCents = 0.0)
{
    std::vector<T> recording(48000);
    for (size_t i = 0; i < recording.size(); ++i)
        recording[i] = static_cast<T>(0.5 * std::sin(2.0 * pi<double> * 440.0 * static_cast<double>(i) / kFs));
    const T* input[1] { recording.data() };
    SampleZoneSpec<T> zone;
    zone.audio = AudioBufferView<const T>(input, 1, 48000);
    zone.sampleRate = kFs;
    zone.rootKey = 69;
    zone.tuneCents = zoneCents;
    zone.loopMode = SampleLoopMode::Continuous;
    zone.loopEnd = 48000;
    s.prepare({ kFs, 256, 2 }, 8);
    s.setEnvelope(T(0.01), T(1), T(1), T(10));
    s.setVelocityRange(T(0));
    EXPECT_TRUE(s.setZones(std::span<const SampleZoneSpec<T>>(&zone, 1)));
}

double tunedDifference(const std::vector<double>& a, const std::vector<double>& b)
{
    double error = 0.0;
    for (size_t i = 0; i < a.size(); ++i) error = std::max(error, std::abs(a[i] - b[i]));
    return error;
}

} // namespace

DSPARK_TEST(NoteTuning_synth_pitch_float_and_double_all_engines)
{
    auto run = []<typename T>() {
        double worst = 0.0;
        for (int engine : { 0, 1, 2 })
            for (int key : { 33, 69, 93 })
                for (double tuning : { -100.0, -37.5, 45.25, 100.0 })
                {
                    Synthesizer<T> s;
                    tunedSine(s, engine);
                    const auto x = tunedRender<T>(s, 40000, 256, [&](auto& sy, int pos, int n) {
                        at(17, pos, n, [&](int o) { sy.noteOnTuned(key, T(1), static_cast<T>(tuning), o); });
                    });
                    const double f = 440.0 * std::exp2((key - 69 + tuning / 100.0) / 12.0);
                    worst = std::max(worst, std::abs(cents(toneHz(x, 4000, f), f)));
                    EXPECT_GT(rms(x, 4000, 39000), 0.1);
                }
        std::cout << "  tuned synth " << sizeof(T) << "-byte worst pitch error " << worst << " cents\n";
        EXPECT_LT(worst, 0.01);
    };
    run.template operator()<float>();
    run.template operator()<double>();
}

DSPARK_TEST(NoteTuning_sampler_pitch_adds_zone_tuning_and_bend)
{
    auto run = []<typename T>() {
        double worst = 0.0;
        for (int key : { 57, 69, 81 })
            for (double tuning : { -100.0, -37.5, 45.25, 100.0 })
            {
                Sampler<T> s;
                tunedSample(s, 13.0);
                const auto x = tunedRender<T>(s, 40000, 127, [&](auto& sy, int pos, int n) {
                    at(17, pos, n, [&](int o) {
                        sy.setPitchBend(T(-0.5), o);
                        sy.noteOnTuned(key, T(1), static_cast<T>(tuning), o);
                    });
                });
                const double f = 440.0 * std::exp2((key - 69 + (13.0 + tuning) / 100.0 - 0.5) / 12.0);
                worst = std::max(worst, std::abs(cents(toneHz(x, 4000, f), f)));
                EXPECT_GT(rms(x, 4000, 39000), 0.2);
            }
        std::cout << "  tuned sampler " << sizeof(T) << "-byte worst pitch error " << worst << " cents\n";
        EXPECT_LT(worst, 0.01);
    };
    run.template operator()<float>();
    run.template operator()<double>();
}

DSPARK_TEST(NoteTuning_legacy_zero_and_event_partition_are_identical)
{
    auto run = []<typename T>() {
        auto render = [&](bool sampler, int block, bool tuned, T tuning) {
            auto events = [&](auto& s, int pos, int n) {
                at(37, pos, n, [&](int o) {
                    if (tuned) s.noteOnTuned(69, T(0.8), tuning, o);
                    else s.noteOn(69, T(0.8), o);
                });
                at(1451, pos, n, [&](int o) { s.setSustainPedal(true, o); });
                at(2103, pos, n, [&](int o) { s.noteOnTuned(69, T(0), T(70), o); });
                at(3177, pos, n, [&](int o) { s.setSustainPedal(false, o); });
            };
            if (sampler) { Sampler<T> s; tunedSample(s); return tunedRender<T>(s, 4800, block, events); }
            Synthesizer<T> s;
            tunedSine(s);
            s.setParameter(Synthesizer<T>::Param::Env1Release, 10.0f);
            return tunedRender<T>(s, 4800, block, events);
        };
        for (bool sampler : { false, true })
        {
            const auto legacy = render(sampler, 256, false, T(0));
            EXPECT_EQ(tunedDifference(legacy, render(sampler, 256, true, T(0))), 0.0);
            const auto reference = render(sampler, 256, true, T(-62.5));
            EXPECT_EQ(tunedDifference(reference, render(sampler, 1, true, T(-62.5))), 0.0);
            EXPECT_EQ(tunedDifference(reference, render(sampler, 17, true, T(-62.5))), 0.0);
            EXPECT_EQ(rms(reference, 0, 37), 0.0);
            EXPECT_GT(rms(reference, 2200, 3000), 0.1);
            EXPECT_EQ(rms(reference, 4400, 4800), 0.0);
        }
    };
    run.template operator()<float>();
    run.template operator()<double>();
}

DSPARK_TEST(NoteTuning_nonfinite_refused_and_cents_clamped)
{
    auto run = []<typename T>() {
        for (bool sampler : { false, true })
        {
            auto render = [&](T tuning, T velocity = T(1)) {
                auto events = [&](auto& s, int pos, int n) {
                    at(0, pos, n, [&](int o) { s.noteOnTuned(69, velocity, tuning, o); });
                };
                if (sampler) { Sampler<T> s; tunedSample(s); return tunedRender<T>(s, 1000, 256, events); }
                Synthesizer<T> s; tunedSine(s); return tunedRender<T>(s, 1000, 256, events);
            };
            EXPECT_EQ(tunedDifference(render(T(1000)), render(T(100))), 0.0);
            EXPECT_EQ(tunedDifference(render(T(-1000)), render(T(-100))), 0.0);
            for (T value : { std::numeric_limits<T>::infinity(), std::numeric_limits<T>::quiet_NaN() })
            {
                EXPECT_EQ(rms(render(value), 0, 1000), 0.0);
                EXPECT_EQ(rms(render(T(0), value), 0, 1000), 0.0);
            }
        }
    };
    run.template operator()<float>();
    run.template operator()<double>();
}

DSPARK_TEST(NoteTuning_mono_and_legato_restore_held_tuning)
{
    for (float mode : { 1.0f, 2.0f })
    {
        Synth s;
        sineVoice(s);
        s.setParameter(P::VoiceMode, mode);
        s.setParameter(P::Glide, 20.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = left(renderStereo(s, 100000, 127, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOnTuned(69, 1.0, -70.0, o); });
            at(40000, pos, n, [&](int o) { sy.noteOnTuned(76, 1.0, 100.0, o); });
            at(50000, pos, n, [&](int o) { sy.noteOff(76, 0.0, o); });
        }));
        const double f = 440.0 * std::exp2(-0.7 / 12.0);
        EXPECT_NEAR(cents(toneHz(x, 4000, f), f), 0.0, 0.01);
        EXPECT_NEAR(cents(toneHz(x, 55000, f), f), 0.0, 0.01);
        EXPECT_EQ(s.getActiveVoiceCount(), 1);
    }
}

DSPARK_TEST(NoteTuning_glide_accepts_pitch_below_key_zero)
{
    // A -100 cent note at key 0 is a valid previous pitch, not an unset
    // sentinel. Adding +100 master cents is the independent equivalent.
    auto render = [](bool tuned) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::MasterTune, tuned ? 100.0f : 0.0f);
        s.setParameter(P::Glide, 100.0f);
        s.setParameter(P::Env1Release, 0.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        return left(renderStereo(s, 12000, 256, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOnTuned(0, 1.0, tuned ? -100.0 : 0.0, o); });
            at(800, pos, n, [&](int o) { sy.noteOff(0, 0.0, o); });
            at(1000, pos, n, [&](int o) { sy.noteOnTuned(72, 1.0, tuned ? -100.0 : 0.0, o); });
        }));
    };
    const double worst = tunedDifference(render(false), render(true));
    std::cout << "  equivalent tuned glide residual " << worst << "\n";
    EXPECT_LT(worst, 1e-10);
}

DSPARK_TEST(NoteTuning_polyphonic_notes_have_independent_pitch)
{
    auto render = [](int which) {
        Synth s;
        sineVoice(s);
        s.prepare({ kFs, 256, 2 }, 4);
        return left(renderStereo(s, 4000, 256, [&](Synth& sy, int pos, int n) {
            if (which != 2) at(0, pos, n, [&](int o) { sy.noteOnTuned(60, 1.0, -100.0, o); });
            if (which != 1) at(0, pos, n, [&](int o) { sy.noteOnTuned(69, 1.0, 65.0, o); });
        }));
    };
    const auto a = render(1), b = render(2), sum = render(0);
    double worst = 0.0;
    for (size_t i = 0; i < sum.size(); ++i) worst = std::max(worst, std::abs(sum[i] - a[i] - b[i]));
    EXPECT_LT(worst, 1e-12);
}

DSPARK_TEST(NoteTuning_sample_zone_selection_uses_integer_key)
{
    std::vector<double> rec(4096, 0.5);
    const double* input[1] { rec.data() };
    SampleZoneSpec<double> zone;
    zone.audio = AudioBufferView<const double>(input, 1, 4096);
    zone.sampleRate = kFs;
    zone.rootKey = zone.keyLow = zone.keyHigh = 69;
    Sampler<double> sampler;
    sampler.prepare({ kFs, 256, 2 });
    sampler.setEnvelope(0.01, 1.0, 1.0, 10.0);
    EXPECT_TRUE(sampler.setZones(std::span<const SampleZoneSpec<double>>(&zone, 1)));
    Synth synth;
    sineVoice(synth);
    synth.setParameter(P::Osc1Level, 0.0f);
    synth.setParameter(P::SampleLevel, 1.0f);
    synth.prepare({ kFs, 256, 2 });
    EXPECT_TRUE(synth.setSampleZones(std::span<const SampleZoneSpec<double>>(&zone, 1)));
    auto outside = [](auto& s, int pos, int n) {
        at(0, pos, n, [&](int o) { s.noteOnTuned(68, 1.0, 100.0, o); });
    };
    EXPECT_EQ(rms(tunedRender<double>(sampler, 1000, 256, outside), 0, 1000), 0.0);
    EXPECT_EQ(rms(tunedRender<double>(synth, 1000, 256, outside), 0, 1000), 0.0);
    auto inside = [](auto& s, int pos, int n) {
        at(0, pos, n, [&](int o) { s.noteOnTuned(69, 1.0, 100.0, o); });
    };
    EXPECT_GT(rms(tunedRender<double>(sampler, 1000, 256, inside), 100, 1000), 0.4);
    EXPECT_GT(rms(tunedRender<double>(synth, 1000, 256, inside), 100, 1000), 0.4);
}


DSPARK_TEST(NoteTuning_published_event_capacity_is_usable_and_resets)
{
    auto check = []<typename Player>(Player& s) {
        static_assert(Player::kMaxEvents >= 256);
        for (int e = 0; e < Player::kMaxEvents - 1; ++e) s.setPitchBend(0.0, 0);
        s.noteOnTuned(69, 1.0, -37.5, 17);
        s.noteOnTuned(69, 0.0, 0.0, 18); // excess event must not corrupt the queue
        const auto x = tunedRender<double>(s, 256, 256, [](auto&, int, int) {});
        EXPECT_EQ(rms(x, 0, 17), 0.0);
        EXPECT_GT(rms(x, 64, 256), 0.1);
        EXPECT_EQ(s.getActiveVoiceCount(), 1);
        s.allNotesOff(0);
        const auto tail = tunedRender<double>(s, 48000, 256, [](auto&, int, int) {});
        EXPECT_EQ(rms(tail, 47000, 48000), 0.0);
        EXPECT_EQ(s.getActiveVoiceCount(), 0);
    };
    Synth synth;
    tunedSine(synth);
    Sampler<double> sampler;
    tunedSample(sampler);
    check(synth);
    check(sampler);
}

// ============================================================================
// Regressions from the voice generator audit
// ============================================================================

namespace {

/** A voice that plays the sample source alone, filter and master out of the way. */
void sampleVoice(Synth& s, int oversampling = 0)
{
    s.setParameter(P::Osc1Level, 0.0f);
    s.setParameter(P::SampleLevel, 1.0f);
    s.setParameter(P::FilterType, 0.0f);
    s.setParameter(P::MasterVolume, 0.0f);
    s.setParameter(P::Env1Attack, 1.0f);
    s.setParameter(P::Oversampling, static_cast<float>(oversampling));
}

std::vector<double> sineTable(double hz, int length)
{
    std::vector<double> x(static_cast<size_t>(length));
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = 0.5 * std::sin(2.0 * pi<double> * hz * static_cast<double>(i) / kFs);
    return x;
}

/** Amplitude of the component at `hz` over [from, to), by correlation. */
double toneLevel(const std::vector<double>& x, size_t from, size_t to, double hz)
{
    double re = 0.0, im = 0.0;
    for (size_t i = from; i < to; ++i)
    {
        const double w = 2.0 * pi<double> * hz * static_cast<double>(i) / kFs;
        re += x[i] * std::cos(w);
        im += x[i] * std::sin(w);
    }
    return 2.0 * std::hypot(re, im) / static_cast<double>(to - from);
}

/** Largest fourth difference: a low tone has almost none, a cut has plenty. */
double clickOf(const std::vector<double>& x, size_t from, size_t to)
{
    double peak = 0.0;
    for (size_t i = std::max<size_t>(from, 4); i < to; ++i)
        peak = std::max(peak, std::abs(x[i] - 4.0 * x[i - 1] + 6.0 * x[i - 2] - 4.0 * x[i - 3] + x[i - 4]));
    return peak;
}

} // namespace

// The 1/8 rate floor applied to the internal rate, so oversampling moved it:
// 999.8 Hz for the 500 Hz wanted at -24 st at 4x, and 500.2 for 250 at -36 st at 2x.
DSPARK_TEST(Synth_sample_stays_in_tune_at_every_oversampling)
{
    const auto x = sineTable(2000.0, 48000);
    const double* p = x.data();
    SampleZoneSpec<double> z;
    z.audio = AudioBufferView<const double>(&p, 1, 48000);
    z.sampleRate = kFs;
    z.rootKey = 84;
    const std::pair<int, int> cases[] = { { 0, -36 }, { 1, -36 }, { 2, -24 } };
    for (const auto& [oversampling, st] : cases)
    {
        Synth s;
        sampleVoice(s, oversampling);
        s.prepare({ kFs, 512, 2 }, 2);
        EXPECT_TRUE(s.setSampleZones(std::span<const SampleZoneSpec<double>>(&z, 1)));
        const int key = 84 + st;
        const auto y = left(renderStereo(s, 24000, 512, [key](Synth& sy, int pos, int) {
            if (pos == 0) sy.noteOn(key, 1.0, 0);
        }));
        EXPECT_NEAR(toneLevel(y, 4800, 23800, 2000.0 * std::pow(2.0, st / 12.0)), 0.5, 0.02);
    }
}

// A host flush with no samples dropped the queued events: the note-off was
// lost and 1 voice kept sounding.
DSPARK_TEST(Synth_zero_sample_block_keeps_its_events)
{
    Synth s;
    s.setParameter(P::Env1Release, 5.0f);
    s.prepare({ kFs, 512, 2 }, 4);
    std::vector<double> l(512), r(512);
    double* ch[2] = { l.data(), r.data() };
    s.noteOn(60, 1.0);
    s.processBlock(AudioBufferView<double>(ch, 2, 512));
    s.noteOff(60);
    s.processBlock(AudioBufferView<double>(ch, 2, 0));
    for (int b = 0; b < 20; ++b) s.processBlock(AudioBufferView<double>(ch, 2, 512));
    EXPECT_EQ(s.getActiveVoiceCount(), 0);
}

// reset() read the parameters of the last block: a volume set just before it
// came in from the old one, so a note after it started at -6 dB on its way to
// -30 dB (its first block 0.43 away from the right one, whose peak is 0.043).
// After a reset the synthesizer must play as one prepared with those
// parameters.
DSPARK_TEST(Synth_reset_takes_the_parameters_set_now)
{
    const auto firstBlock = [](Synth& s) {
        std::vector<double> l(512), r(512);
        double* ch[2] = { l.data(), r.data() };
        s.noteOn(60, 1.0);
        s.processBlock(AudioBufferView<double>(ch, 2, 512));
        return l;
    };
    Synth moved;
    moved.setParameter(P::Env1Attack, 0.5f);
    moved.prepare({ kFs, 512, 2 }, 4);
    {
        std::vector<double> l(512), r(512);
        double* ch[2] = { l.data(), r.data() };
        moved.noteOn(64, 1.0);
        moved.processBlock(AudioBufferView<double>(ch, 2, 512));
    }
    moved.setParameter(P::MasterVolume, -30.0f);
    moved.reset();
    const auto afterReset = firstBlock(moved);

    Synth fresh;
    fresh.setParameter(P::Env1Attack, 0.5f);
    fresh.setParameter(P::MasterVolume, -30.0f);
    fresh.prepare({ kFs, 512, 2 }, 4);
    const auto reference = firstBlock(fresh);

    double most = 0.0, worst = 0.0;
    for (size_t i = 0; i < reference.size(); ++i)
    {
        most = std::max(most, std::abs(reference[i]));
        worst = std::max(worst, std::abs(afterReset[i] - reference[i]));
    }
    std::cout << "  after a reset: worst difference " << worst << " against a peak of " << most << "\n";
    EXPECT_GT(most, 1.0e-3);
    EXPECT_TRUE(worst <= 1.0e-9 * most);
}

DSPARK_TEST(Synth_mono_return_restores_the_sample_velocity_layer)
{
    const auto soft = sineTable(500.0, 24000);
    const auto loud = sineTable(3000.0, 24000);
    const double* a = soft.data();
    const double* b = loud.data();
    std::array<SampleZoneSpec<double>, 2> zones;
    zones[0].audio = AudioBufferView<const double>(&a, 1, 24000);
    zones[1].audio = AudioBufferView<const double>(&b, 1, 24000);
    for (auto& zone : zones)
    {
        zone.rootKey = 60;
        zone.sampleRate = kFs;
    }
    zones[0].velocityHigh = 0.5;
    zones[1].velocityLow = 0.5;
    for (const float mode : { 1.0f, 2.0f })
    {
        Synth s;
        sampleVoice(s);
        s.setParameter(P::VoiceMode, mode);
        s.setParameter(P::AmpVelocity, 0.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        EXPECT_TRUE(s.setSampleZones(std::span<const SampleZoneSpec<double>>(zones)));
        const auto x = left(renderStereo(s, 14400, 127, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOn(60, 0.25, o); });
            at(2401, pos, n, [&](int o) { sy.noteOn(72, 1.0, o); });
            at(7202, pos, n, [&](int o) { sy.noteOff(72, 0.0, o); });
        }));
        EXPECT_GT(toneLevel(x, 3600, 6000, 6000.0), 0.2);
        EXPECT_GT(toneLevel(x, 9600, 14400, 500.0), 0.2);
        EXPECT_LT(toneLevel(x, 9600, 14400, 3000.0), 0.01);
    }
}

// A mono move kept the reader of the note before it. A finished one-shot stayed
// silent after a retrigger (rms 0.00000 against 0.35), and a move kept the old
// zone (its 1 kHz at 0.5, the new zone's 3 kHz at 0.0001).
DSPARK_TEST(Synth_mono_moves_restart_the_sample_source)
{
    const auto shot = sineTable(1000.0, 2400);
    const double* ps = shot.data();
    SampleZoneSpec<double> oneShot;
    oneShot.audio = AudioBufferView<const double>(&ps, 1, 2400);
    oneShot.sampleRate = kFs;
    oneShot.rootKey = 60;
    {
        Synth s;
        sampleVoice(s);
        s.setParameter(P::VoiceMode, 1.0f);
        s.prepare({ kFs, 512, 2 }, 4);
        EXPECT_TRUE(s.setSampleZones(std::span<const SampleZoneSpec<double>>(&oneShot, 1)));
        const auto y = left(renderStereo(s, 24576, 512, [](Synth& sy, int pos, int) {
            if (pos == 0) sy.noteOn(60, 1.0, 0);
            if (pos == 12288) sy.noteOn(62, 1.0, 0);
        }));
        EXPECT_GT(rms(y, 12800, 14000), 0.2);
    }
    const auto low = sineTable(500.0, 96000);
    const auto high = sineTable(3000.0, 96000);
    const double* pl = low.data();
    const double* ph = high.data();
    std::array<SampleZoneSpec<double>, 2> zones;
    zones[0].audio = AudioBufferView<const double>(&pl, 1, 96000);
    zones[0].sampleRate = kFs;
    zones[0].rootKey = 60;
    zones[0].keyHigh = 64;
    zones[1].audio = AudioBufferView<const double>(&ph, 1, 96000);
    zones[1].sampleRate = kFs;
    zones[1].rootKey = 72;
    zones[1].keyLow = 65;
    for (const float mode : { 1.0f, 2.0f })   // Mono retriggers, Legato does not
    {
        Synth s;
        sampleVoice(s);
        s.setParameter(P::VoiceMode, mode);
        s.prepare({ kFs, 512, 2 }, 4);
        EXPECT_TRUE(s.setSampleZones(std::span<const SampleZoneSpec<double>>(zones.data(), 2)));
        const auto y = left(renderStereo(s, 24576, 512, [](Synth& sy, int pos, int) {
            if (pos == 0) sy.noteOn(60, 1.0, 0);
            if (pos == 12288) sy.noteOn(72, 1.0, 0);
        }));
        EXPECT_NEAR(toneLevel(y, 14400, 24400, 3000.0), 0.5, 0.02);
        EXPECT_LT(toneLevel(y, 14400, 24400, 1000.0), 0.01);
    }
}

// Without unison a mono zone rendered one channel for both outputs, carrying
// the left gain: pan +1 was silent and pan -1 sounded in both. A stereo zone
// reached through the matrix lost its right channel the same way (0.001 for
// the 0.5 wanted).
DSPARK_TEST(Synth_zone_pan_and_stereo_match_the_sampler)
{
    const auto x = sineTable(440.0, 48000);
    const double* p = x.data();
    for (const double pan : { -1.0, 1.0 })
    {
        SampleZoneSpec<double> z;
        z.audio = AudioBufferView<const double>(&p, 1, 48000);
        z.sampleRate = kFs;
        z.rootKey = 69;
        z.pan = pan;
        Synth s;
        sampleVoice(s);
        s.prepare({ kFs, 512, 2 }, 2);
        EXPECT_TRUE(s.setSampleZones(std::span<const SampleZoneSpec<double>>(&z, 1)));
        const auto y = renderStereo(s, 12000, 512, [](Synth& sy, int pos, int) {
            if (pos == 0) sy.noteOn(69, 1.0, 0);
        });
        double l = 0.0, r = 0.0;
        for (size_t i = 4800; i < 12000; ++i)
        {
            l += y[2 * i] * y[2 * i];
            r += y[2 * i + 1] * y[2 * i + 1];
        }
        EXPECT_GT(pan < 0.0 ? l : r, 1000.0);
        EXPECT_LT(pan < 0.0 ? r : l, 1e-3);
    }
    const auto y2 = sineTable(880.0, 48000);
    const double* both[2] = { x.data(), y2.data() };
    SampleZoneSpec<double> z;
    z.audio = AudioBufferView<const double>(both, 2, 48000);
    z.sampleRate = kFs;
    z.rootKey = 69;
    Synth s;
    sampleVoice(s);
    s.setParameter(P::SampleLevel, 0.0f);
    s.setParameter(P::Mod1Source, static_cast<float>(static_cast<int>(Synth::ModSource::Velocity)));
    s.setParameter(P::Mod1Destination, static_cast<float>(static_cast<int>(Synth::ModDest::SampleLevel)));
    s.setParameter(P::Mod1Amount, 1.0f);
    s.prepare({ kFs, 512, 2 }, 2);
    EXPECT_TRUE(s.setSampleZones(std::span<const SampleZoneSpec<double>>(&z, 1)));
    const auto out = renderStereo(s, 12000, 512, [](Synth& sy, int pos, int) {
        if (pos == 0) sy.noteOn(69, 1.0, 0);
    });
    std::vector<double> right(out.size() / 2);
    for (size_t i = 0; i < right.size(); ++i) right[i] = out[2 * i + 1];
    EXPECT_NEAR(toneLevel(right, 4800, 11800, 880.0), 0.5, 0.01);
}

// Replacing every voice at one sample ran out of spare voices and cut the
// rest at full level: 4 of 4 stolen measured a click of 1.35, against the
// 0.01 of a 3 ms fade.
DSPARK_TEST(Synth_replacing_every_voice_still_fades)
{
    Synth s;
    s.setParameter(P::Osc1Wave, 0.0f);
    s.setParameter(P::FilterType, 0.0f);
    s.setParameter(P::MasterVolume, 0.0f);
    s.setParameter(P::AmpVelocity, 0.0f);
    s.setParameter(P::Env1Attack, 200.0f);
    s.prepare({ kFs, 512, 2 }, 4);
    const auto y = left(renderStereo(s, 26112, 512, [](Synth& sy, int pos, int) {
        if (pos == 0) for (int k = 0; k < 4; ++k) sy.noteOn(36 + 2 * k, 0.25, 0);
        if (pos == 24064) for (int k = 0; k < 4; ++k) sy.noteOn(70 + k, 0.25, 100);
    }));
    EXPECT_LT(clickOf(y, 24164, 24600), 0.05);
}

// Noise is white at the internal rate and the decimator keeps 1 / factor of
// its power, so `noise.level` fell with the quality setting: -4.76, -7.82 and
// -10.85 dB at 1x, 2x and 4x.
DSPARK_TEST(Synth_noise_level_is_independent_of_oversampling)
{
    double reference = 0.0;
    for (const int oversampling : { 0, 1, 2 })
    {
        Synth s;
        s.setParameter(P::Osc1Level, 0.0f);
        s.setParameter(P::NoiseLevel, 1.0f);
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::MasterVolume, 0.0f);
        s.setParameter(P::Oversampling, static_cast<float>(oversampling));
        s.prepare({ kFs, 512, 2 }, 2);
        const auto y = left(renderStereo(s, 24000, 512, [](Synth& sy, int pos, int) {
            if (pos == 0) sy.noteOn(60, 1.0, 0);
        }));
        const double level = 20.0 * std::log10(rms(y, 4800, 24000));
        if (oversampling == 0) reference = level;
        EXPECT_NEAR(level, reference, 0.25);
    }
}

// The rate slots run before the LFOs, so an LFO source read zero there: LFO 2
// aimed two octaves at LFO 1's rate left it at 5 Hz instead of 20.
DSPARK_TEST(Synth_lfo_source_reaches_lfo_rate)
{
    Synth s;
    sineVoice(s);
    s.setParameter(P::Lfo1Rate, 5.0f);
    s.setParameter(P::Lfo2Rate, 0.2f);
    s.setParameter(P::Lfo2Shape, 4.0f);   // square: +1 for the first 2.5 s
    s.setParameter(P::Mod1Source, static_cast<float>(static_cast<int>(Synth::ModSource::Lfo1)));
    s.setParameter(P::Mod1Destination, static_cast<float>(static_cast<int>(Synth::ModDest::Pitch)));
    s.setParameter(P::Mod1Amount, 2.0f);
    s.setParameter(P::Mod2Source, static_cast<float>(static_cast<int>(Synth::ModSource::Lfo2)));
    s.setParameter(P::Mod2Destination, static_cast<float>(static_cast<int>(Synth::ModDest::Lfo1Rate)));
    s.setParameter(P::Mod2Amount, 2.0f);
    s.prepare({ kFs, 512, 2 }, 2);
    const auto y = left(renderStereo(s, 48000, 512, [](Synth& sy, int pos, int) {
        if (pos == 0) sy.noteOn(69, 1.0, 0);
    }));
    // Vibrato rate: upward crossings of the mean of the tone's periods.
    std::vector<double> periods;
    size_t last = 0;
    for (size_t i = 1; i < y.size(); ++i)
        if (y[i - 1] <= 0.0 && y[i] > 0.0)
        {
            if (last != 0) periods.push_back(static_cast<double>(i - last));
            last = i;
        }
    double mean = 0.0;
    for (const double v : periods) mean += v;
    mean /= static_cast<double>(periods.size());
    int cycles = 0;
    for (size_t i = 1; i < periods.size(); ++i)
        cycles += (periods[i - 1] < mean && periods[i] >= mean) ? 1 : 0;
    EXPECT_NEAR(static_cast<double>(cycles), 20.0, 2.0);
}

// The Steps shape: held and gliding steps exact, random steps drawn per
// cycle from the seed and always away from the step before, the swing, the
// grid, any cycle read alike whatever was read before it, and a retrigger
// that glides instead of stepping.
DSPARK_TEST(Lfo_steps_glide_draw_swing_and_retrigger)
{
    using L = Lfo<double>;
    L lfo;
    lfo.prepare(48000.0);
    lfo.setShape(L::Shape::Steps);
    lfo.setNumSteps(4);
    lfo.setStep(0, -0.5);
    lfo.setStep(1, 0.5, 0.5);         // glides over its first half
    lfo.setStep(2, 1.0, 1.0, 1.0);    // over all of it, fast start
    lfo.setStep(3, 0.0);
    // Held, and the straight glide of step 1 (0.25..0.5 of the cycle).
    EXPECT_NEAR(lfo.stepsAt(0.1), -0.5, 1e-12);
    EXPECT_NEAR(lfo.stepsAt(0.25), -0.5, 1e-12);
    EXPECT_NEAR(lfo.stepsAt(0.25 + 0.0625), 0.0, 1e-12);   // halfway through its glide
    EXPECT_NEAR(lfo.stepsAt(0.40), 0.5, 1e-12);
    // The curved glide of step 2: above the straight line, then on the value.
    EXPECT_GT(lfo.stepsAt(0.5 + 0.0625), 0.5 + 0.5 * 0.25);
    EXPECT_NEAR(lfo.stepsAt(0.75 - 1e-12), 1.0, 1e-6);
    // The first step of the next cycle comes from the last of this one.
    EXPECT_NEAR(lfo.stepsAt(1.1), -0.5, 1e-12);

    // Random steps: drawn per cycle, repeatable per seed, away from the step before.
    lfo.setSeed(11);
    lfo.setStep(1, 0.5);              // no glides: read at the middle of each step
    lfo.setStep(2, 1.0);
    for (int s = 0; s < 4; ++s) lfo.setStepRandom(s, s != 3);
    std::vector<double> first;
    for (int c = 0; c < 400; ++c)
        for (int s = 0; s < 4; ++s)
        {
            const double v = lfo.stepsAt(c + (s + 0.5) / 4.0);
            first.push_back(v);
            const double before = s == 0 ? 0.0 : first[first.size() - 2];   // step 3 is set to 0
            const double room = before < 0.0 ? 1.0 - before : before + 1.0;
            if (s != 3) EXPECT_GT(std::abs(v - before), 0.25 * room - 1e-9);
            EXPECT_TRUE(v >= -1.0 && v <= 1.0);
        }
    EXPECT_NE(first[0], first[4]);
    // Read backwards, or by another instance with the same seed, every cycle
    // is the same.
    L other = lfo;
    for (int c = 399; c >= 0; --c)
        for (int s = 0; s < 4; ++s)
            EXPECT_EQ(other.stepsAt(c + (s + 0.5) / 4.0), first[static_cast<size_t>(c * 4 + s)]);
    other.setSeed(12);
    EXPECT_NE(other.stepsAt(0.125), first[0]);

    // The grid.
    lfo.setStepQuantize(12);
    for (int c = 0; c < 50; ++c)
    {
        const double v = lfo.stepsAt(c + 0.125) * 12.0;
        EXPECT_NEAR(v, std::round(v), 1e-9);
    }
    lfo.setStepQuantize(0);

    // The swing: at 0.5 the first step of a pair lasts 1.25 steps.
    L sw;
    sw.prepare(48000.0);
    sw.setShape(L::Shape::Steps);
    sw.setNumSteps(4);
    sw.setStep(0, 1.0);
    sw.setStep(1, -1.0);
    sw.setStepSwing(0.5);
    EXPECT_NEAR(sw.stepsAt(0.30), 1.0, 1e-12);    // past a plain step boundary (0.25), before 0.3125
    EXPECT_NEAR(sw.stepsAt(0.32), -1.0, 1e-12);

    // A retrigger glides from where the output was over the glide time.
    L rt;
    rt.prepare(48000.0);
    rt.setShape(L::Shape::Steps);
    rt.setNumSteps(2);
    rt.setStep(0, -1.0);
    rt.setStep(1, 1.0);
    rt.setRateHz(2.0);
    rt.setRetriggerGlideMs(2.0);
    rt.reset();
    for (int i = 0; i < 18000; ++i) (void)rt.advance();   // in step 1, at +1
    double last = rt.value();
    rt.reset();                                          // back to step 0, at -1
    double maxStep = 0.0;
    for (int i = 0; i < 200; ++i)
    {
        const double v = rt.advance();
        maxStep = std::max(maxStep, std::abs(v - last));
        last = v;
    }
    EXPECT_NEAR(last, -1.0, 1e-12);
    EXPECT_LT(maxStep, 2.0 / 96.0 + 1e-9);   // 2 over 96 samples, no jump
}

// ============================================================================
// TriggeredEnvelope
// ============================================================================

// Every stage takes exactly its samples; a curve or a sustain that changes in
// the middle of a stage keeps the output where it is; the audio trigger
// starts above its threshold and lets go only after the key has stayed 6 dB
// below it for the wait; the bipolar output is centred on the sustain.
DSPARK_TEST(TriggeredEnvelope_stages_curves_and_audio_trigger)
{
    using E = TriggeredEnvelope<double>;
    E env;
    env.prepare(48000.0);
    env.setTimes(1.0, 2.0, 1.0, 4.0, 2.0);   // 48, 96, 48, 192, 96 samples
    env.setSustain(0.5);
    env.setCurves(0.7, -0.5, 0.3);
    env.noteOn();
    std::vector<double> out;
    for (int i = 0; i < 48 + 96 + 48 + 192 + 50; ++i) out.push_back(env.process());
    EXPECT_EQ(out[47], 0.0);                        // the delay
    EXPECT_GT(out[48], 0.0);
    EXPECT_LT(out[48 + 94], 1.0);
    EXPECT_EQ(out[48 + 95], 1.0);                   // the attack lands on its 96th sample
    EXPECT_EQ(out[48 + 96 + 47], 1.0);              // the hold
    EXPECT_LT(out[48 + 96 + 48], 1.0);
    EXPECT_NEAR(out[48 + 96 + 48 + 191], 0.5, 1e-12);   // the decay lands on its 192nd
    EXPECT_TRUE(env.getStage() == E::Stage::Sustain);
    // Fast-start attack: above the straight line at a quarter of it.
    EXPECT_GT(out[48 + 23], 0.25 + 0.1);

    // A curve and a sustain changed in the middle of the decay: no jump.
    E mid;
    mid.prepare(48000.0);
    mid.setTimes(0.0, 1.0, 0.0, 20.0, 10.0);
    mid.setSustain(0.3);
    mid.noteOn();
    double last = 0.0, worst = 0.0, typical = 0.0;
    for (int i = 0; i < 2000; ++i)
    {
        if (i == 400) mid.setCurves(0.0, 0.9, 0.0);
        if (i == 600) mid.setSustain(0.6);
        if (i == 1200) mid.setSustain(0.2);   // in the sustain: moves at the decay's pace
        if (i == 1300) mid.setCurves(0.0, -0.9, 0.0);
        const double v = mid.process();
        const double step = std::abs(v - last);
        if (i == 400 || i == 600 || i == 1200 || i == 1300) worst = std::max(worst, step);
        else if (i > 60 && i < 1900) typical = std::max(typical, step);
        last = v;
    }
    EXPECT_LT(worst, typical * 1.25);   // a slope that changes, not a value that jumps
    EXPECT_NEAR(last, 0.2, 1e-12);

    // The audio trigger.
    E key;
    key.prepare(48000.0);
    key.setTrigger(E::Trigger::Audio);
    key.setThresholdDb(-20.0);
    key.setTimes(0.0, 1.0, 0.0, 5.0, 5.0);
    key.setSustain(0.8);
    auto burst = [&](double amp, int n) {
        for (int i = 0; i < n; ++i) (void)key.process(amp * std::sin(0.3 * i));
    };
    burst(0.05, 4800);                               // below the threshold: nothing
    EXPECT_TRUE(key.getStage() == E::Stage::Idle);
    burst(0.2, 4800);                                // above: it starts
    EXPECT_TRUE(key.getStage() == E::Stage::Sustain);
    burst(0.07, 9600);                               // 3 dB under the threshold: inside the hysteresis
    EXPECT_TRUE(key.getStage() == E::Stage::Sustain);
    burst(0.02, 1200);                               // 14 dB under, for 25 ms: still waiting
    EXPECT_TRUE(key.getStage() == E::Stage::Sustain);
    burst(0.02, 2400);                               // past the 50 ms wait: it lets go
    EXPECT_TRUE(key.getStage() == E::Stage::Release || key.getStage() == E::Stage::Idle);

    // Bipolar: 0 while it sustains, -1 at rest, +1 at the top.
    E bi;
    bi.prepare(48000.0);
    bi.setBipolar(true);
    bi.setSustain(0.25);
    bi.setTimes(0.0, 1.0, 1.0, 1.0, 1.0);
    EXPECT_EQ(bi.process(), -1.0);
    bi.noteOn();
    double top = -1.0, held = 0.0;
    for (int i = 0; i < 400; ++i) { const double v = bi.process(); top = std::max(top, v); held = v; }
    EXPECT_EQ(top, 1.0);
    EXPECT_NEAR(held, 0.0, 1e-12);
}

// ============================================================================
// Tuning
// ============================================================================

// A new Tuning is twelve-tone equal temperament with key 69 at 440 Hz. Its
// table of pitches is the key numbers themselves, bit for bit, so a
// synthesizer that is handed it plays as it does without a tuning.
DSPARK_TEST(Synth_tuning_default_is_equal_temperament)
{
    const synthesizer::Tuning tuning;
    EXPECT_EQ(tuning.scaleSize(), 12);
    for (int key = 0; key < 128; ++key)
    {
        EXPECT_TRUE(tuning.isMapped(key));
        EXPECT_NEAR(tuning.keyPitch(key), static_cast<double>(key), 1e-9);
        const double equal = 440.0 * std::exp2(static_cast<double>(key - 69) / 12.0);
        EXPECT_NEAR(tuning.keyFrequency(key) / equal, 1.0, 1e-9);
    }
    EXPECT_EQ(tuning.keyFrequency(69), 440.0);
    EXPECT_NEAR(tuning.keyFrequency(60) / 261.6255653005986, 1.0, 1e-9);

    const auto pitches = tuning.keyPitches();
    for (size_t k = 0; k < pitches.size(); ++k) EXPECT_EQ(pitches[k], static_cast<float>(k));

    // A key outside 0..127 reads the nearest one.
    EXPECT_EQ(tuning.keyFrequency(-1), tuning.keyFrequency(0));
    EXPECT_EQ(tuning.keyPitch(128), tuning.keyPitch(127));
    EXPECT_TRUE(tuning.isMapped(1000));
}

// Scales given as ratios and in cents, a period that is not an octave, and
// keyboard mappings: a reference key and frequency of their own, keys left
// out, a formal octave, a range of keys. Comments, both line ends and text
// after a value are read through.
DSPARK_TEST(Synth_tuning_reads_scala_scales_and_keyboard_mappings)
{
    const auto ratioError = [](double hz, double expected) { return std::abs(hz / expected - 1.0); };
    const double justRatios[8] = { 1.0, 9.0 / 8.0, 5.0 / 4.0, 4.0 / 3.0, 3.0 / 2.0, 5.0 / 3.0, 15.0 / 8.0, 2.0 };

    // A 5-limit just major scale as ratios, with comments, CR LF line ends
    // and text after the values (a point in that text does not make the
    // value cents).
    synthesizer::Tuning just;
    EXPECT_TRUE(just.loadScale(
        "! Just major scale\r\n"
        "!\r\n"
        "5-limit just major\r\n"
        " 7\r\n"
        "!\r\n"
        " 9/8   major whole tone\r\n"
        " 5/4\r\n"
        " 4/3\r\n"
        " 3/2 a pure fifth, 701.955 cents\r\n"
        " 5/3\r\n"
        " 15/8\r\n"
        " 2/1\r\n"));
    EXPECT_EQ(just.scaleSize(), 7);
    // The default mapping: degree 0 on key 60, and key 69, an octave and a
    // major third above it, at 440 Hz.
    EXPECT_EQ(just.keyFrequency(69), 440.0);
    for (int d = 0; d < 8; ++d)
        EXPECT_LT(ratioError(just.keyFrequency(60 + d), 176.0 * justRatios[d]), 1e-9);
    EXPECT_LT(ratioError(just.keyFrequency(59), 165.0), 1e-9);   // degree -1
    EXPECT_LT(ratioError(just.keyFrequency(53), 88.0), 1e-9);    // degree -7
    EXPECT_LT(ratioError(just.keyFrequency(74), 704.0), 1e-9);   // degree 14
    for (int key = 0; key < 128; ++key)
        EXPECT_NEAR(just.keyPitch(key), 69.0 + 12.0 * std::log2(just.keyFrequency(key) / 440.0), 1e-9);

    // Pitches in cents, one of them negative; a lone integer for the ratio
    // of the period, an empty description and a tab before a value.
    synthesizer::Tuning inCents;
    EXPECT_TRUE(inCents.loadScale(
        "! Pitches in cents\n"
        "\n"
        "4\n"
        "-50.0\n"
        "203.910001730775\n"
        "\t701.955000865387 cents: a pure fifth\n"
        "2\n"));
    EXPECT_EQ(inCents.scaleSize(), 4);
    // Key 69 is degree 9: two periods and the first step, 2350 cents above
    // key 60.
    const double tonic = 440.0 / std::exp2(2350.0 / 1200.0);
    EXPECT_LT(ratioError(inCents.keyFrequency(60), tonic), 1e-9);
    EXPECT_LT(ratioError(inCents.keyFrequency(61), tonic * std::exp2(-50.0 / 1200.0)), 1e-9);
    EXPECT_LT(ratioError(inCents.keyFrequency(62), tonic * 9.0 / 8.0), 1e-9);
    EXPECT_LT(ratioError(inCents.keyFrequency(63), tonic * 3.0 / 2.0), 1e-9);
    EXPECT_LT(ratioError(inCents.keyFrequency(64), tonic * 2.0), 1e-9);

    // A period that is not an octave: thirteen equal steps to the 3/1.
    synthesizer::Tuning tritave;
    EXPECT_TRUE(tritave.loadScale(
        "Thirteen equal steps to 3/1\n"
        "13\n"
        "146.304230835799\n"
        "292.608461671598\n"
        "438.912692507397\n"
        "585.216923343196\n"
        "731.521154178995\n"
        "877.825385014794\n"
        "1024.129615850593\n"
        "1170.433846686392\n"
        "1316.738077522191\n"
        "1463.042308357990\n"
        "1609.346539193789\n"
        "1755.650770029588\n"
        "3/1\n"));
    EXPECT_EQ(tritave.scaleSize(), 13);
    for (int key = 0; key < 128; ++key)
    {
        const double closed = 440.0 * std::pow(3.0, static_cast<double>(key - 69) / 13.0);
        EXPECT_LT(ratioError(tritave.keyFrequency(key), closed), 1e-9);
    }

    // A linear mapping (map size 0) with a reference of its own: key 60 at
    // 261.625565 Hz, read to the nearest double. Its formal octave of twelve
    // is not used: the scale repeats at its own thirteen steps.
    EXPECT_TRUE(tritave.loadKeyboardMapping(
        "! Linear mapping\n"
        "0\n"
        "0\n"
        "127\n"
        "48\n"
        "60\n"
        "261.625565\n"
        "12\n"));
    EXPECT_EQ(tritave.keyFrequency(60), 261.625565);
    for (int key = 0; key < 128; ++key)
    {
        EXPECT_TRUE(tritave.isMapped(key));
        const double closed = 261.625565 * std::pow(3.0, static_cast<double>(key - 60) / 13.0);
        EXPECT_LT(ratioError(tritave.keyFrequency(key), closed), 1e-9);
    }

    // The seven degrees on the white keys: a map of twelve keys with the
    // black ones left out, the octave seven degrees up, the reference on key
    // 57 at 220 Hz and keys 36 to 96 tuned.
    EXPECT_TRUE(just.loadKeyboardMapping(
        "! White keys\r\n"
        "! Size of the map:\r\n"
        "12\r\n"
        "! First and last key to tune:\r\n"
        "36\r\n"
        "96\r\n"
        "! Middle key, where degree 0 sits:\r\n"
        "60\r\n"
        "! Reference key and its frequency:\r\n"
        "57\r\n"
        "220.0 Hz\r\n"
        "! Formal octave:\r\n"
        "7\r\n"
        "! The map:\r\n"
        "0\r\n"
        "x\r\n"
        "1\r\n"
        "x\r\n"
        "2\r\n"
        "3\r\n"
        "x\r\n"
        "4\r\n"
        "X\r\n"
        "5\r\n"
        "x\r\n"
        "6\r\n"));
    const int whiteKeys[8] = { 60, 62, 64, 65, 67, 69, 71, 72 };
    for (int d = 0; d < 8; ++d)
    {
        EXPECT_TRUE(just.isMapped(whiteKeys[d]));
        EXPECT_LT(ratioError(just.keyFrequency(whiteKeys[d]), 264.0 * justRatios[d]), 1e-9);
    }
    EXPECT_EQ(just.keyFrequency(57), 220.0);
    EXPECT_LT(ratioError(just.keyFrequency(48), 132.0), 1e-9);
    EXPECT_LT(ratioError(just.keyFrequency(96), 2112.0), 1e-9);
    for (const int blackKey : { 61, 63, 66, 68, 70 })
    {
        EXPECT_FALSE(just.isMapped(blackKey));
        EXPECT_EQ(just.keyFrequency(blackKey), 0.0);
        EXPECT_EQ(just.keyPitch(blackKey), static_cast<double>(blackKey));
    }
    // White keys on either side of the range to tune.
    EXPECT_TRUE(just.isMapped(36));
    EXPECT_FALSE(just.isMapped(35));
    EXPECT_TRUE(just.isMapped(96));
    EXPECT_FALSE(just.isMapped(98));
    EXPECT_EQ(just.keyFrequency(98), 0.0);
    const auto pitches = just.keyPitches();
    EXPECT_EQ(pitches[61], 61.0f);
    EXPECT_NEAR(static_cast<double>(pitches[69]), 69.0, 1e-5);
    EXPECT_NEAR(static_cast<double>(pitches[60]), 69.0 + 12.0 * std::log2(264.0 / 440.0), 1e-5);

    // A map of two keys that spans one degree: every other key climbs the
    // scale. Its second entry is not in the text, which leaves that key out.
    EXPECT_TRUE(just.loadKeyboardMapping("2\n0\n127\n60\n60\n264.0\n1\n0\n"));
    for (int d = 0; d < 8; ++d)
    {
        EXPECT_LT(ratioError(just.keyFrequency(60 + 2 * d), 264.0 * justRatios[d]), 1e-9);
        EXPECT_FALSE(just.isMapped(61 + 2 * d));
    }
    EXPECT_LT(ratioError(just.keyFrequency(58), 247.5), 1e-9);   // degree -1

    // The reference on a key the map leaves out: it takes the degree a
    // linear mapping would give it (61 - 60 = 1), so degree 1 sounds 297 Hz
    // and the key itself stays silent.
    EXPECT_TRUE(just.loadKeyboardMapping("2\n0\n127\n60\n61\n297.0\n1\n0\nx\n"));
    EXPECT_FALSE(just.isMapped(61));
    EXPECT_EQ(just.keyFrequency(62), 297.0);
    EXPECT_LT(ratioError(just.keyFrequency(60), 264.0), 1e-9);

    // Without the mapping the scale stays; reset() drops the scale too.
    just.clearKeyboardMapping();
    EXPECT_EQ(just.scaleSize(), 7);
    EXPECT_TRUE(just.isMapped(61));
    EXPECT_LT(ratioError(just.keyFrequency(60), 176.0), 1e-9);
    just.reset();
    EXPECT_EQ(just.scaleSize(), 12);
    const synthesizer::Tuning fresh;
    for (int key = 0; key < 128; ++key)
    {
        EXPECT_EQ(just.keyPitch(key), fresh.keyPitch(key));
        EXPECT_EQ(just.keyFrequency(key), fresh.keyFrequency(key));
    }
}

// A text that is not a scale or a keyboard mapping is refused, and the
// tuning then gives exactly what it gave before: the scale size, which keys
// sound, and the frequency and the pitch of every key.
DSPARK_TEST(Synth_tuning_rejects_malformed_text_and_keeps_its_state)
{
    synthesizer::Tuning tuning;
    EXPECT_TRUE(tuning.loadScale("Just major\n7\n9/8\n5/4\n4/3\n3/2\n5/3\n15/8\n2/1\n"));
    EXPECT_TRUE(tuning.loadKeyboardMapping("12\n36\n96\n60\n57\n220.0\n7\n0\nx\n1\nx\n2\n3\nx\n4\nx\n5\nx\n6\n"));

    const auto snapshot = [](const synthesizer::Tuning& t) {
        std::vector<double> values;
        values.push_back(static_cast<double>(t.scaleSize()));
        for (int key = 0; key < 128; ++key)
        {
            values.push_back(t.isMapped(key) ? 1.0 : 0.0);
            values.push_back(t.keyFrequency(key));
            values.push_back(t.keyPitch(key));
        }
        return values;
    };
    const std::vector<double> before = snapshot(tuning);
    EXPECT_EQ(tuning.scaleSize(), 7);
    EXPECT_FALSE(tuning.isMapped(61));
    EXPECT_EQ(tuning.keyFrequency(57), 220.0);

    const char* const badScales[] = {
        "",
        "! Only a comment\n",
        "A description and nothing else\n",
        "No count\n9/8\n5/4\n3/2\n2/1\n",
        "Count not a number\nseven\n9/8\n2/1\n",
        "Count with a fraction\n2.5\n9/8\n5/4\n2/1\n",
        "Fewer lines than the count\n5\n9/8\n5/4\n2/1\n",
        "More lines than the count\n2\n9/8\n5/4\n2/1\n",
        "No notes\n0\n",
        "Negative count\n-2\n9/8\n2/1\n",
        "Too many notes\n4097\n2/1\n",
        "Zero numerator\n2\n0/1\n2/1\n",
        "Zero denominator\n2\n3/0\n2/1\n",
        "Negative ratio\n2\n-3/2\n2/1\n",
        "Negative denominator\n2\n3/-2\n2/1\n",
        "Ratio cut short\n2\n3/\n2/1\n",
        "A lone zero\n1\n0\n",
        "Garbage\n3\n9/8\nfifth\n2/1\n",
    };
    int scaleCase = 0;
    for (const char* text : badScales)
    {
        const bool loaded = tuning.loadScale(text);
        const bool kept = snapshot(tuning) == before;
        if (loaded || !kept) std::cerr << "    malformed scale " << scaleCase << '\n';
        EXPECT_FALSE(loaded);
        EXPECT_TRUE(kept);
        ++scaleCase;
    }

    const char* const badMappings[] = {
        "",
        "! Only a comment\n",
        "12\n0\n127\n60\n69\n",
        "0\n0\n127\n60\n69\n440.0\n",
        "0\n0\n127\n60\n69\n0.0\n12\n",
        "0\n0\n127\n60\n69\n-440.0\n12\n",
        "0\n0\n127\n60\n69\nfast\n12\n",
        "0\n0\n128\n60\n69\n440.0\n12\n",
        "0\n-1\n127\n60\n69\n440.0\n12\n",
        "0\n100\n20\n60\n69\n440.0\n12\n",
        "0\n0\n127\n60.5\n69\n440.0\n12\n",
        "0\n0\n127\n60\n200\n440.0\n12\n",
        "-1\n0\n127\n60\n69\n440.0\n12\n",
        "2000\n0\n127\n60\n69\n440.0\n12\n",
        "twelve\n0\n127\n60\n69\n440.0\n12\n",
        "2\n0\n127\n60\n69\n440.0\n2\n0\nfoo\n",
        "1\n0\n127\n60\n69\n440.0\n1\n0\n1\n",
        "Just major\n7\n9/8\n5/4\n4/3\n3/2\n5/3\n15/8\n2/1\n",
    };
    int mappingCase = 0;
    for (const char* text : badMappings)
    {
        const bool loaded = tuning.loadKeyboardMapping(text);
        const bool kept = snapshot(tuning) == before;
        if (loaded || !kept) std::cerr << "    malformed keyboard mapping " << mappingCase << '\n';
        EXPECT_FALSE(loaded);
        EXPECT_TRUE(kept);
        ++mappingCase;
    }

    // It still loads what is well formed.
    EXPECT_TRUE(tuning.loadScale("Octaves\n1\n2/1\n"));
    EXPECT_EQ(tuning.scaleSize(), 1);
    EXPECT_TRUE(tuning.loadKeyboardMapping("0\n0\n127\n60\n69\n440.0\n1\n"));
    EXPECT_EQ(tuning.keyFrequency(69), 440.0);
    EXPECT_NEAR(tuning.keyFrequency(70) / 880.0, 1.0, 1e-9);
}

// ============================================================================
// Newer filters, engines, sources and note expression
// ============================================================================

namespace {

/** Amplitude of the component at `hz` in `n` samples from `start` (a
 *  Hann-windowed single-bin transform; a sine of amplitude 1 reads 1). */
double levelAt(const std::vector<double>& x, double hz, size_t start, size_t n)
{
    double re = 0.0, im = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        const double w = 0.5 - 0.5 * std::cos(2.0 * pi<double> * (static_cast<double>(i) + 0.5) / static_cast<double>(n));
        const double t = static_cast<double>(i);
        re += x[start + i] * w * std::cos(2.0 * pi<double> * hz * t / kFs);
        im += x[start + i] * w * std::sin(2.0 * pi<double> * hz * t / kFs);
    }
    return 4.0 * std::hypot(re, im) / static_cast<double>(n);
}

double toDb(double ratio) { return 20.0 * std::log10(std::max(ratio, 1e-300)); }

/** The value of a choice parameter for one of its enumerators. */
template <class E> float choiceOf(E e) { return static_cast<float>(static_cast<int>(e)); }

/** One held note of `key` from sample 0: `total` samples of the left channel. */
std::vector<double> playNote(Synth& s, int key, int total)
{
    return left(renderStereo(s, total, 256, [&](Synth& sy, int pos, int n) {
        at(0, pos, n, [&](int o) { sy.noteOn(key, 1.0, o); });
    }));
}

/** A sine voice tuned to 12 kHz, whose period is four samples: the root of
 *  the squares of two neighbouring samples is its amplitude. Returns the key
 *  to play. */
int quarterRateVoice(Synth& s)
{
    sineVoice(s);
    const double key = 69.0 + 12.0 * std::log2(12000.0 / 440.0);
    s.setParameter(P::MasterTune, static_cast<float>(100.0 * (key - std::floor(key))));
    return static_cast<int>(std::floor(key));
}

std::vector<double> amplitudeOf(const std::vector<double>& x)
{
    std::vector<double> a(x.size() - 1);
    for (size_t i = 0; i + 1 < x.size(); ++i) a[i] = std::hypot(x[i], x[i + 1]);
    return a;
}

} // namespace

// A 440 Hz sine through each newer filter without resonance, against the
// same note with the filter off: the level is the magnitude of the filter's
// transfer function at the tone, with the frequencies mapped as the
// trapezoidal integrators map them (tan(pi f / fs)).
DSPARK_TEST(Synth_newer_filters_follow_their_transfer_functions)
{
    using FT = synthesizer::FilterType;
    auto level = [](FT type, float cutoff, float resonance, float morph) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::FilterType, choiceOf(type));
        s.setParameter(P::FilterCutoff, cutoff);
        s.setParameter(P::FilterResonance, resonance);
        s.setParameter(P::FilterMorph, morph);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = playNote(s, 69, 30000);
        return levelAt(x, 440.0, 12000, 16384);
    };
    const double open = level(FT::Off, 1000.0f, 0.0f, 0.0f);
    EXPECT_GT(open, 0.01);
    double worst = 0.0;
    auto check = [&](const char* name, FT type, float cutoff, float morph, double expected) {
        const double measured = level(type, cutoff, 0.0f, morph) / open;
        std::cout << "  " << name << ", cutoff " << cutoff << " Hz: " << toDb(measured) << " dB (model "
                  << toDb(expected) << ")\n";
        worst = std::max(worst, std::abs(toDb(measured / expected)));
    };
    for (float cutoff : { 110.0f, 440.0f, 1760.0f })
    {
        const double w = std::tan(pi<double> * 440.0 / kFs) / std::tan(pi<double> * static_cast<double>(cutoff) / kFs);
        // The diode ladder's stages sit sqrt(2) above its cutoff:
        // 1 / (8 s^4 + 32 s^3 + 40 s^2 + 16 s + 1).
        const double d = w / std::sqrt(2.0);
        const double re = 8.0 * d * d * d * d - 40.0 * d * d + 1.0;
        const double im = 16.0 * d - 32.0 * d * d * d;
        check("diode ladder", FT::DiodeLp, cutoff, 0.0f, 1.0 / std::hypot(re, im));
        check("K35 low-pass", FT::K35Lp, cutoff, 0.0f, 1.0 / (1.0 + w * w));
        check("K35 high-pass", FT::K35Hp, cutoff, 0.0f, w * w / (1.0 + w * w));
        check("SEM low-pass", FT::Sem, cutoff, 0.0f, 1.0 / (1.0 + w * w));
        check("SEM high-pass", FT::Sem, cutoff, 1.0f, w * w / (1.0 + w * w));
        if (cutoff != 440.0f)
            check("SEM notch", FT::Sem, cutoff, 0.5f, std::abs(1.0 - w * w) / (1.0 + w * w));
    }
    std::cout << "  worst departure from the models " << worst << " dB\n";
    EXPECT_LT(worst, 0.01);
    // Halfway along its morph the SEM filter is a notch on the cutoff.
    EXPECT_LT(toDb(level(FT::Sem, 440.0f, 0.0f, 0.5f) / open), -60.0);

    // The comb: a peak where the tone is a multiple of the cutoff, a notch
    // halfway between two of them, by its feedback of 0.98 times the resonance.
    const double feedback = 0.98 * static_cast<double>(0.9f);
    const double peak = toDb(level(FT::Comb, 440.0f, 0.9f, 0.0f) / open);
    const double notch = toDb(level(FT::Comb, 440.0f / 1.5f, 0.9f, 0.0f) / open);
    const double scale = std::sqrt(1.0 - feedback * feedback);
    std::cout << "  comb: peak " << peak << " dB (model " << toDb(scale / (1.0 - feedback)) << "), notch " << notch
              << " dB (model " << toDb(scale / (1.0 + feedback)) << ")\n";
    EXPECT_NEAR(peak, toDb(scale / (1.0 - feedback)), 0.05);
    EXPECT_NEAR(notch, toDb(scale / (1.0 + feedback)), 0.05);

    // The formant filter: with the first formant of the vowel A set on the
    // tone it passes far more of it than the vowel I, whose formants lie to
    // either side.
    const float shift = 440.0f / 650.0f * 1000.0f;
    const double onFormant = level(FT::Formant, shift, 1.0f, 0.0f);
    const double offFormant = level(FT::Formant, shift, 1.0f, 0.5f);
    std::cout << "  formant: on " << toDb(onFormant / open) << " dB, off " << toDb(offFormant / open) << " dB\n";
    EXPECT_GT(toDb(onFormant / offFormant), 12.0);
}

// At full resonance the diode ladder and the two K35 filters oscillate by
// themselves, at the cutoff.
DSPARK_TEST(Synth_diode_ladder_and_k35_self_oscillate_at_the_cutoff)
{
    using FT = synthesizer::FilterType;
    double worst = 0.0, quietest = 1.0e9;
    for (FT type : { FT::DiodeLp, FT::K35Lp, FT::K35Hp })
        for (float cutoff : { 440.0f, 2000.0f })
        {
            Synth s;
            s.setParameter(P::Osc1Level, 0.0f);
            s.setParameter(P::NoiseLevel, 0.0005f);   // something for the loop to start from
            s.setParameter(P::FilterType, choiceOf(type));
            s.setParameter(P::FilterCutoff, cutoff);
            s.setParameter(P::FilterResonance, 1.0f);
            s.setParameter(P::Env1Attack, 0.0f);
            s.setParameter(P::MasterVolume, 0.0f);
            s.prepare({ kFs, 256, 2 }, 4);
            const auto x = playNote(s, 60, 144000);
            const double off = cents(toneHz(x, 96000, static_cast<double>(cutoff)), static_cast<double>(cutoff));
            const double level = rms(x, 96000, 144000);
            std::cout << "  type " << static_cast<int>(type) << ", cutoff " << cutoff << " Hz: " << off << " cents, rms "
                      << level << "\n";
            worst = std::max(worst, std::abs(off));
            quietest = std::min(quietest, level);
        }
    EXPECT_LT(worst, 2.0);
    EXPECT_GT(quietest, 0.05);
}

// filter.ladderSelfOscillation: at resonance 1 the ladder oscillates by
// itself at the cutoff, at a level its saturation sets and not the size of
// what feeds it; without it the loop sits on its boundary and rings at the
// level of what excites it (here noise 40 dB apart).
DSPARK_TEST(Synth_ladder_self_oscillation_sets_its_own_level)
{
    using FT = synthesizer::FilterType;
    auto play = [](FT type, float cutoff, float noise, bool self) {
        Synth s;
        s.setParameter(P::Osc1Level, 0.0f);
        s.setParameter(P::NoiseLevel, noise);
        s.setParameter(P::FilterType, choiceOf(type));
        s.setParameter(P::FilterCutoff, cutoff);
        s.setParameter(P::FilterResonance, 1.0f);
        s.setParameter(P::FilterLadderSelfOscillation, self ? 1.0f : 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::MasterVolume, 0.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        return playNote(s, 60, 144000);
    };
    double worstCents = 0.0, worstSpread = 0.0, quietest = 1.0e9, loudest = 0.0, leastSpreadOff = 1.0e9;
    for (FT type : { FT::LadderLp24, FT::LadderLp12 })
        for (float cutoff : { 440.0f, 2000.0f })
        {
            const auto soft = play(type, cutoff, 1.0e-4f, true);
            const auto loud = play(type, cutoff, 1.0e-2f, true);
            const double off = cents(toneHz(loud, 96000, static_cast<double>(cutoff)), static_cast<double>(cutoff));
            const double a = rms(soft, 96000, 144000), b = rms(loud, 96000, 144000);
            const double spread = std::abs(toDb(b / a));
            const double spreadOff = std::abs(toDb(rms(play(type, cutoff, 1.0e-2f, false), 96000, 144000)
                                                   / rms(play(type, cutoff, 1.0e-4f, false), 96000, 144000)));
            std::cout << "  type " << static_cast<int>(type) << ", cutoff " << cutoff << " Hz: " << off << " cents, rms "
                      << a << " and " << b << " (" << spread << " dB apart; without the option " << spreadOff
                      << " dB apart)\n";
            worstCents = std::max(worstCents, std::abs(off));
            worstSpread = std::max(worstSpread, spread);
            quietest = std::min(quietest, std::min(a, b));
            loudest = std::max(loudest, std::max(a, b));
            leastSpreadOff = std::min(leastSpreadOff, spreadOff);
        }
    EXPECT_LT(worstCents, 2.0);
    EXPECT_LT(worstSpread, 1.0);
    EXPECT_GT(quietest, 0.05);
    EXPECT_LT(loudest, 2.0);
    EXPECT_GT(leastSpreadOff, 20.0);
}

// The default master.volume plays a full-scale saw at velocity 1 at -12 dB,
// the gain of an initial patch elsewhere, which leaves room for a chord: the
// saw's RMS, 1 / sqrt(3) of full scale, comes out at -16.8 dBFS (its band
// limit and the default ladder open at 20 kHz take under 0.1 dB of it at
// 220 Hz). Its peak, past full scale where the minimum-phase edges ring, is
// printed beside it.
DSPARK_TEST(Synth_default_volume_plays_a_full_scale_saw_at_minus_12_db)
{
    Synth s;
    s.prepare({ kFs, 256, 2 }, 4);
    const auto x = playNote(s, 57, 48000);
    double peak = 0.0, sum = 0.0;
    for (double v : x) peak = std::max(peak, std::abs(v));
    // A tenth of a second in, past the attack.
    for (size_t i = 4800; i < x.size(); ++i) sum += x[i] * x[i];
    const double rms = std::sqrt(sum / static_cast<double>(x.size() - 4800));
    const double expected = -12.0 - 10.0 * std::log10(3.0);
    std::cout << "  rms " << toDb(rms) << " dBFS (a full-scale saw at -12 dB: " << expected << "), peak " << toDb(peak)
              << " dBFS\n";
    EXPECT_NEAR(toDb(rms), expected, 0.1);
}

// The second filter in series and side by side, the saturator before the
// filter and the filter FM.
DSPARK_TEST(Synth_second_filter_saturation_and_filter_fm)
{
    using F2 = synthesizer::Filter2Type;
    auto play = [](const std::function<void(Synth&)>& setup) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::FilterType, choiceOf(synthesizer::FilterType::SvfLp));
        setup(s);
        s.prepare({ kFs, 256, 2 }, 4);
        return playNote(s, 69, 30000);
    };
    auto tone = [](const std::vector<double>& x, double hz) { return levelAt(x, hz, 12000, 16384); };
    const double open = tone(play([](Synth& s) { s.setParameter(P::FilterType, 0.0f); }), 440.0);

    // A low-pass and a high-pass, both at 880 Hz and without resonance
    // (Q 0.5): 1 / (s + 1)^2 and s^2 / (s + 1)^2.
    const double w = std::tan(pi<double> * 440.0 / kFs) / std::tan(pi<double> * 880.0 / kFs);
    const auto serial = play([](Synth& s) {
        s.setParameter(P::FilterCutoff, 880.0f);
        s.setParameter(P::Filter2Type, choiceOf(F2::Hp));
        s.setParameter(P::Filter2Cutoff, 880.0f);
    });
    const auto parallel = play([](Synth& s) {
        s.setParameter(P::FilterCutoff, 880.0f);
        s.setParameter(P::Filter2Type, choiceOf(F2::Hp));
        s.setParameter(P::Filter2Cutoff, 880.0f);
        s.setParameter(P::FilterRouting, choiceOf(synthesizer::FilterRouting::Parallel));
    });
    const double serialDb = toDb(tone(serial, 440.0) / open);
    const double parallelDb = toDb(tone(parallel, 440.0) / open);
    const double serialModel = toDb(w * w / ((1.0 + w * w) * (1.0 + w * w)));
    const double parallelModel = toDb(0.5 * (1.0 - w * w) / (1.0 + w * w));
    std::cout << "  in series " << serialDb << " dB (model " << serialModel << "), side by side " << parallelDb
              << " dB (model " << parallelModel << ")\n";
    EXPECT_NEAR(serialDb, serialModel, 0.01);
    EXPECT_NEAR(parallelDb, parallelModel, 0.01);

    // The saturator makes odd harmonics of a sine; at zero it makes none.
    auto third = [&](float amount) {
        const auto x = play([&](Synth& s) { s.setParameter(P::FilterSaturation, amount); });
        return toDb(tone(x, 1320.0) / tone(x, 440.0));
    };
    const double clean = third(0.0f), saturated = third(1.0f);
    std::cout << "  third harmonic: " << clean << " dB without saturation, " << saturated << " dB with it\n";
    EXPECT_LT(clean, -80.0);
    EXPECT_GT(saturated, -30.0);

    // Filter FM at the pitch of the note moves the cutoff once per cycle:
    // the tone gains a second harmonic.
    auto second = [&](float depth) {
        const auto x = play([&](Synth& s) {
            s.setParameter(P::FilterCutoff, 880.0f);
            s.setParameter(P::FilterFm, depth);
            s.setParameter(P::FilterFmRatio, 1.0f);
        });
        return toDb(tone(x, 880.0) / tone(x, 440.0));
    };
    const double still = second(0.0f), moved = second(2.0f);
    std::cout << "  second harmonic: " << still << " dB without filter FM, " << moved << " dB with it\n";
    EXPECT_LT(still, -80.0);
    EXPECT_GT(moved, -40.0);
}

// Oscillator 2 into oscillator 1: the ring and the frequency modulation of
// the analog engine, and the warps of the wavetable engine.
DSPARK_TEST(Synth_oscillator_fm_ring_and_wavetable_warps)
{
    auto tone = [](const std::vector<double>& x, double hz) { return levelAt(x, hz, 12000, 16384); };
    // The product of two sines an octave apart is their sum and difference
    // tones at the same level, and nothing at the upper sine.
    {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Osc1Level, 0.0f);
        s.setParameter(P::Osc2Wave, 0.0f);
        s.setParameter(P::Osc2Octave, 1.0f);
        s.setParameter(P::OscRing, 1.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = playNote(s, 69, 30000);
        const double difference = tone(x, 440.0), sum = tone(x, 1320.0), upper = tone(x, 880.0);
        std::cout << "  ring: sum over difference " << toDb(sum / difference) << " dB, upper sine "
                  << toDb(upper / difference) << " dB\n";
        EXPECT_GT(difference, 0.01);
        EXPECT_NEAR(toDb(sum / difference), 0.0, 0.01);
        EXPECT_LT(toDb(upper / difference), -80.0);
    }
    // A sine two octaves below moves the frequency of oscillator 1 by a
    // quarter of it either side: a modulation index of 1, sidebands every
    // 110 Hz at J_n(1) / J_0(1). Oscillator 2 is not heard itself.
    {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Osc2Wave, 0.0f);
        s.setParameter(P::Osc2Octave, -2.0f);
        s.setParameter(P::OscFm, 0.25f);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = playNote(s, 69, 30000);
        const double carrier = tone(x, 440.0);
        const double first = toDb(tone(x, 550.0) / carrier);
        const double second = toDb(tone(x, 660.0) / carrier);
        const double firstModel = toDb(besselJ(1, 1.0) / besselJ(0, 1.0));
        const double secondModel = toDb(besselJ(2, 1.0) / besselJ(0, 1.0));
        std::cout << "  osc FM: sidebands " << first << " and " << second << " dB (Bessel " << firstModel << " and "
                  << secondModel << ")\n";
        EXPECT_NEAR(first, firstModel, 0.05);
        EXPECT_NEAR(second, secondModel, 0.05);
    }
    // The Basic bank's first frame is a sine. Each warp bends it its own way.
    using W = synthesizer::WarpMode;
    auto warped = [](W mode, float amount) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Engine, choiceOf(synthesizer::Engine::Wavetable));
        s.setParameter(P::Wt1Warp, choiceOf(mode));
        s.setParameter(P::Wt1WarpAmount, amount);
        s.prepare({ kFs, 256, 2 }, 4);
        return playNote(s, 57, 30000);   // 220 Hz
    };
    auto harmonic = [&](const std::vector<double>& x, int n) { return tone(x, 220.0 * n); };
    const auto plain = warped(W::Off, 0.0f);
    EXPECT_LT(toDb(harmonic(plain, 2) / harmonic(plain, 1)), -50.0);
    for (W mode : { W::Bend, W::Squeeze, W::PhaseDistortion })
    {
        const auto none = warped(mode, 0.0f);
        const auto full = warped(mode, 1.0f);
        const double before = toDb(harmonic(none, 2) / harmonic(none, 1));
        const double after = toDb(harmonic(full, 2) / harmonic(full, 1));
        std::cout << "  warp " << static_cast<int>(mode) << ": second harmonic " << before << " dB at 0, " << after
                  << " dB at 1\n";
        EXPECT_LT(before, -50.0);   // an amount of 0 leaves the table as it is
        EXPECT_GT(after, -20.0);
    }
    for (W mode : { W::Sync, W::Formant })
    {
        const auto full = warped(mode, 1.0f);
        const double eighth = toDb(harmonic(full, 8) / harmonic(full, 1));
        std::cout << "  warp " << static_cast<int>(mode) << ": eighth harmonic over the first " << eighth << " dB\n";
        EXPECT_GT(eighth, 6.0);   // eight cycles of the table in the period
    }
    const auto soft = warped(W::SoftSync, 1.0f);
    EXPECT_GT(rms(soft, 12000, 28000), 0.01);
    EXPECT_TRUE(soft != plain);
}

namespace {
double offHarmonicsDb(const std::vector<double>& x, double hz);
} // namespace

// Oscillator 2 at the pitch of oscillator 1 moves its frequency by twice
// itself, f (1 + 2 sin): below zero for a third of every cycle, where the
// phase runs backwards. The note stays on its pitch. The sine's harmonics
// are those of the phase the increments add up to (to third order: the
// increment between two samples is the parabola through the last three),
// rendered here, and between them it reads what that phase reads (the
// window's leakage from the lines); every other waveform leaves nothing
// between its harmonics, at 220 Hz and at 1760 Hz. Stopped at zero instead,
// the phase gained 1.218 cycles a cycle and every line fell 0.218 of the
// note off the harmonics; with the phase constant over each sample, every
// edge was off by an error that depends on where the samples fall, which
// left a saw at 1760 Hz 37 dB over what is not a harmonic. Every figure is
// printed before the checks.
DSPARK_TEST(Synth_oscillator_fm_runs_through_zero)
{
    using W = synthesizer::OscWave;
    const double f = 220.0;
    auto tone = [](const std::vector<double>& x, double hz) { return levelAt(x, hz, 12000, 16384); };
    auto play = [](W wave, bool line, int key = 57, int total = 30000) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Osc1Wave, choiceOf(wave));
        s.setParameter(P::TriangleShape, line ? 1.0f : 0.0f);
        s.setParameter(P::Osc2Wave, 0.0f);
        s.setParameter(P::Osc2Level, 0.0f);
        s.setParameter(P::OscFm, 2.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        return playNote(s, key, total);   // key 57: 220 Hz
    };
    // Between the harmonics, against the strongest of the first eight.
    auto between = [&](const std::vector<double>& x) {
        double strongest = 0.0;
        for (int k = 1; k <= 8; ++k) strongest = std::max(strongest, tone(x, k * f));
        return toDb(std::max(tone(x, 0.2184 * f), tone(x, 1.2184 * f)) / strongest);
    };

    const auto sine = play(W::Sine, false);
    std::vector<double> ideal(sine.size());
    auto incAt = [&](size_t n) { return f / kFs * (1.0 + 2.0 * std::sin(2.0 * pi<double> * f * static_cast<double>(n) / kFs)); };
    double phase = 0.0;
    for (size_t n = 0; n < ideal.size(); ++n)
    {
        if (n > 0)
        {
            const double i0 = incAt(n > 1 ? n - 2 : 0), i1 = incAt(n - 1), i2 = incAt(n);
            phase += i1 + 0.25 * (i2 - i0) + (i2 - 2.0 * i1 + i0) / 6.0;
            phase -= std::floor(phase);
        }
        ideal[n] = std::sin(2.0 * pi<double> * phase);
    }
    double worst = 0.0;
    for (int k = 2; k <= 6; ++k)
    {
        const double got = toDb(tone(sine, k * f) / tone(sine, f));
        const double model = toDb(tone(ideal, k * f) / tone(ideal, f));
        worst = std::max(worst, std::abs(got - model));
    }
    const double sineOff = between(sine), idealOff = between(ideal);
    std::cout << "  sine through zero: harmonics 2 to 6 within " << worst << " dB of the phase's; between them "
              << sineOff << " dB, the phase's own " << idealOff << " dB\n";

    const struct { const char* name; W wave; bool line; } shapes[] = {
        { "saw", W::Saw, false }, { "pulse", W::Pulse, false },
        { "triangle", W::Triangle, false }, { "linear triangle", W::Triangle, true },
    };
    std::array<double, 4> off {}, level {};
    for (size_t i = 0; i < off.size(); ++i)
    {
        const auto x = play(shapes[i].wave, shapes[i].line);
        off[i] = between(x);
        level[i] = rms(x, 12000, 28000);
        std::cout << "  " << shapes[i].name << " through zero: " << off[i] << " dB between the harmonics\n";
    }
    // At 1760 Hz (key 93) the edges come eight times as often: what is not a
    // harmonic, up to 20 kHz, against the whole note.
    std::array<double, 4> high {};
    for (size_t i = 0; i < high.size(); ++i)
    {
        high[i] = offHarmonicsDb(play(shapes[i].wave, shapes[i].line, 93, 60000), 1760.0);
        std::cout << "  " << shapes[i].name << " through zero at 1760 Hz: " << high[i] << " dB off the harmonics\n";
    }

    // osc.fm coming in during a held note: the through-zero oscillator takes
    // over where the Oscillator stands, its pending corrections and the
    // triangle's integrator with it, so at a depth of 1e-6 the note goes on
    // as it would without, at a low pitch and a high one.
    std::array<double, 8> step {}, held {};
    const int keys[2] = { 57, 93 };
    for (size_t c = 0; c < step.size(); ++c)
    {
        const int key = keys[c / 4];
        const auto& shape = shapes[c % 4];
        auto hold = [&](bool fm) {
            Synth s;
            sineVoice(s);
            s.setParameter(P::Osc1Wave, choiceOf(shape.wave));
            s.setParameter(P::TriangleShape, shape.line ? 1.0f : 0.0f);
            s.setParameter(P::Osc2Wave, 0.0f);
            s.setParameter(P::Osc2Level, 0.0f);
            s.prepare({ kFs, 256, 2 }, 4);
            return left(renderStereo(s, 8192, 256, [&](Synth& sy, int pos, int n) {
                at(0, pos, n, [&](int o) { sy.noteOn(key, 1.0, o); });
                if (fm && pos == 4096) sy.setParameter(P::OscFm, 1.0e-6f);
            }));
        };
        const auto with = hold(true), without = hold(false);
        for (size_t n = 0; n < with.size(); ++n) step[c] = std::max(step[c], std::abs(with[n] - without[n]));
        held[c] = rms(without, 4096, 8192);
        std::cout << "  " << shape.name << " at key " << key << ": osc.fm comes in " << toDb(step[c])
                  << " dB from the note without\n";
    }

    EXPECT_LT(worst, 0.01);
    EXPECT_LT(sineOff, idealOff + 1.0);
    for (size_t i = 0; i < off.size(); ++i)
    {
        EXPECT_GT(level[i], 0.01);
        EXPECT_LT(off[i], -60.0);
        EXPECT_LT(high[i], -60.0);
    }
    for (size_t c = 0; c < step.size(); ++c)
    {
        EXPECT_GT(held[c], 0.01);
        EXPECT_LT(step[c], 1.0e-3);
    }
}

// The six-operator engine: which operators each of the 32 algorithms lets
// be heard, modulation through two of them against the Bessel functions,
// six carriers side by side and the feedback.
DSPARK_TEST(Synth_six_operator_fm_routes_its_algorithms)
{
    static const P levels[6] = { P::Op1Level, P::Op2Level, P::Op3Level, P::Op4Level, P::Op5Level, P::Op6Level };
    static const P ratios[6] = { P::Op1Ratio, P::Op2Ratio, P::Op3Ratio, P::Op4Ratio, P::Op5Ratio, P::Op6Ratio };
    static const P attacks[6] = { P::Op1Attack, P::Op2Attack, P::Op3Attack, P::Op4Attack, P::Op5Attack, P::Op6Attack };
    auto fresh = [](Synth& s, int algorithm) {
        s.setParameter(P::Engine, choiceOf(synthesizer::Engine::Fm6));
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::MasterVolume, 0.0f);
        s.setParameter(P::Fm6Algorithm, static_cast<float>(algorithm));
        for (int k = 0; k < 6; ++k)
        {
            s.setParameter(levels[k], 0.0f);
            s.setParameter(attacks[k], 0.0f);
        }
    };
    // Bit n - 1: operator n is heard.
    static const int carriers[32] = { 5, 5, 9, 9, 21, 21, 5, 5, 5, 9, 9, 5, 5, 5, 5, 1,
                                      1, 1, 25, 11, 27, 29, 27, 31, 31, 11, 11, 37, 23, 39, 31, 63 };
    int wrong = 0;
    for (int a = 0; a < 32; ++a)
        for (int k = 0; k < 6; ++k)
        {
            Synth s;
            fresh(s, a);
            s.setParameter(levels[k], 1.0f);
            s.prepare({ kFs, 256, 2 }, 2);
            const auto x = playNote(s, 69, 2048);
            const bool heard = rms(x, 0, x.size()) > 1e-4;
            const bool carrier = ((carriers[a] >> k) & 1) != 0;
            if (heard != carrier) ++wrong;
        }
    EXPECT_EQ(wrong, 0);

    // A modulator at ratio 0.25 and level 0.05 (index 4 pi 0.05) under a
    // carrier at 1500 Hz: sidebands every 375 Hz at J_n / J_0, as the
    // four-operator engine gives them.
    auto sidebandError = [&](int algorithm, int carrierOp, int modulatorOp) {
        Synth s;
        fresh(s, algorithm);
        s.setParameter(levels[carrierOp], 1.0f);
        s.setParameter(levels[modulatorOp], 0.05f);
        s.setParameter(ratios[modulatorOp], 0.25f);
        const double key = 69.0 + 12.0 * std::log2(1500.0 / 440.0);
        s.setParameter(P::MasterTune, static_cast<float>(100.0 * (key - std::floor(key))));
        s.prepare({ kFs, 256, 2 }, 2);
        const auto x = playNote(s, static_cast<int>(std::floor(key)), 48000);
        const double beta = 4.0 * pi<double> * 0.05;
        const double carrier = levelAt(x, 1500.0, 12000, 25600);
        double worst = 0.0;
        for (int n = 1; n <= 3; ++n)
        {
            const double measured = toDb(levelAt(x, 1500.0 + 375.0 * n, 12000, 25600) / carrier);
            const double expected = toDb(std::abs(besselJ(n, beta) / besselJ(0, beta)));
            worst = std::max(worst, std::abs(measured - expected));
        }
        return worst;
    };
    const double pair = sidebandError(4, 0, 1);    // algorithm 5: operator 2 into 1
    const double stack = sidebandError(0, 2, 3);   // algorithm 1: operator 4 into 3
    const double fan = sidebandError(21, 3, 5);    // algorithm 22: operator 6 into 4
    std::cout << "  worst sideband error: " << pair << ", " << stack << ", " << fan << " dB\n";
    EXPECT_LT(pair, 0.01);
    EXPECT_LT(stack, 0.01);
    EXPECT_LT(fan, 0.01);

    // Algorithm 32: six carriers at ratios 1 to 6, all at the same level.
    {
        Synth s;
        fresh(s, 31);
        for (int k = 0; k < 6; ++k)
        {
            s.setParameter(levels[k], 1.0f);
            s.setParameter(ratios[k], static_cast<float>(k + 1));
        }
        s.prepare({ kFs, 256, 2 }, 2);
        const auto x = playNote(s, 57, 30000);
        double spread = 0.0;
        for (int n = 2; n <= 6; ++n)
            spread = std::max(spread, std::abs(toDb(levelAt(x, 220.0 * n, 12000, 16384) / levelAt(x, 220.0, 12000, 16384))));
        std::cout << "  six carriers: levels within " << spread << " dB\n";
        EXPECT_LT(spread, 0.01);
    }
    // The feedback of operator 6 on itself turns its sine into a brighter wave.
    auto secondHarmonic = [&](float feedback) {
        Synth s;
        fresh(s, 31);
        s.setParameter(levels[5], 1.0f);
        s.setParameter(P::FmFeedback, feedback);
        s.prepare({ kFs, 256, 2 }, 2);
        const auto x = playNote(s, 57, 30000);
        return toDb(levelAt(x, 440.0, 12000, 16384) / levelAt(x, 220.0, 12000, 16384));
    };
    const double sine = secondHarmonic(0.0f), fed = secondHarmonic(1.0f);
    std::cout << "  operator 6 second harmonic: " << sine << " dB without feedback, " << fed << " dB with it\n";
    EXPECT_LT(sine, -80.0);
    EXPECT_GT(fed, -40.0);
}

// An older key must regain its own expression channel on a mono return.
// Two member channels may hold the same MIDI key at the same time.
DSPARK_TEST(Synth_mono_return_keeps_the_held_channel)
{
    for (const float mode : { 1.0f, 2.0f })
        for (const int otherKey : { 76, 69 })
        {
            Synth s;
            sineVoice(s);
            s.setParameter(P::VoiceMode, mode);
            s.setParameter(P::MpeBendRange, 12.0f);
            s.setParameter(P::Env1Release, 3.0f);
            s.prepare({ kFs, 256, 2 }, 4);
            const auto x = left(renderStereo(s, 15000, 127, [&](Synth& sy, int pos, int n) {
                at(0, pos, n, [&](int o) { sy.noteOnChannel(2, 69, 1.0, o); });
                at(1201, pos, n, [&](int o) { sy.noteOnChannel(3, otherKey, 1.0, o); });
                at(2403, pos, n, [&](int o) { sy.noteOffChannel(3, otherKey, 0.0, o); });
                at(3000, pos, n, [&](int o) { sy.setNotePitchBend(2, 1.0, o); });
                at(11009, pos, n, [&](int o) { sy.noteOffChannel(2, 69, 0.0, o); });
            }));
            const double bent = levelAt(x, 880.0, 6000, 4096);
            const double plain = levelAt(x, 440.0, 6000, 4096);
            std::cout << "  mode " << mode << ", key " << otherKey << ", 880 Hz " << bent
                      << ", 440 Hz " << plain << ", voices left " << s.getActiveVoiceCount() << "\n";
            EXPECT_GT(bent, 0.1);
            EXPECT_LT(plain, 1e-4);
            EXPECT_EQ(s.getActiveVoiceCount(), 0);
        }
}

DSPARK_TEST(Synth_mono_return_keeps_poly_pressure_on_its_key)
{
    Synth s;
    sineVoice(s);
    s.setParameter(P::VoiceMode, 2.0f);
    s.setParameter(P::Mod1Source, choiceOf(synthesizer::ModSource::Pressure));
    s.setParameter(P::Mod1Destination, choiceOf(synthesizer::ModDest::Pitch));
    s.setParameter(P::Mod1Amount, 12.0f);
    s.prepare({ kFs, 256, 2 }, 4);
    const auto x = left(renderStereo(s, 21600, 127, [&](Synth& sy, int pos, int n) {
        at(0, pos, n, [&](int o) { sy.noteOn(69, 1.0, o); });
        at(64, pos, n, [&](int o) { sy.setPolyPressure(69, 1.0, o); });
        at(6001, pos, n, [&](int o) { sy.noteOn(81, 1.0, o); });
        at(12601, pos, n, [&](int o) { sy.noteOff(81, 0.0, o); });
    }));
    // The lower key is bent up an octave by its pressure. The upper
    // key has none. Both intervals and the return must give 880 Hz.
    for (size_t start : { 1200u, 7500u, 15000u })
        EXPECT_GT(levelAt(x, 880.0, start, 4096), 0.9);
}

// Notes on their own channels take their own bend, pressure and timbre; a
// bend that jumps does not break the wave; the pitch envelope starts a note
// high and lets it settle on its pitch.
DSPARK_TEST(Synth_per_note_expression_and_pitch_envelope)
{
    auto hz = [](double pitch) { return 440.0 * std::exp2((pitch - 69.0) / 12.0); };
    {
        Synth s;
        sineVoice(s);
        s.setParameter(P::MpeBendRange, 24.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = left(renderStereo(s, 48000, 256, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) {
                sy.noteOnChannel(2, 60, 1.0, o);
                sy.noteOnChannel(3, 67, 1.0, o);
                sy.setNotePitchBend(2, 0.5, o);   // half of 24 semitones, on channel 2 only
            });
        }));
        const double bent = std::abs(cents(toneHz(x, 8000, hz(72.0)), hz(72.0)));
        const double plain = std::abs(cents(toneHz(x, 8000, hz(67.0)), hz(67.0)));
        std::cout << "  note bend: " << bent << " and " << plain << " cents off\n";
        EXPECT_LT(bent, 0.01);
        EXPECT_LT(plain, 0.01);
    }
    {
        Synth s;
        sineVoice(s);
        s.setParameter(P::Mod1Source, choiceOf(synthesizer::ModSource::Timbre));
        s.setParameter(P::Mod1Destination, choiceOf(synthesizer::ModDest::Pitch));
        s.setParameter(P::Mod1Amount, 12.0f);
        s.setParameter(P::Mod2Source, choiceOf(synthesizer::ModSource::Pressure));
        s.setParameter(P::Mod2Destination, choiceOf(synthesizer::ModDest::Pitch));
        s.setParameter(P::Mod2Amount, -12.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = left(renderStereo(s, 48000, 256, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) {
                sy.noteOnChannel(2, 60, 1.0, o);
                sy.noteOnChannel(3, 67, 1.0, o);
                sy.setNoteTimbre(2, 0.5, o);      // six semitones up, channel 2
                sy.setNotePressure(3, 0.25, o);   // three semitones down, channel 3
            });
        }));
        const double timbre = std::abs(cents(toneHz(x, 8000, hz(66.0)), hz(66.0)));
        const double pressure = std::abs(cents(toneHz(x, 8000, hz(64.0)), hz(64.0)));
        std::cout << "  note timbre and pressure: " << timbre << " and " << pressure << " cents off\n";
        EXPECT_LT(timbre, 0.01);
        EXPECT_LT(pressure, 0.01);
    }
    {
        // An octave of bend at once: the sine's steepest step stays that of
        // its highest pitch, and it arrives there.
        Synth s;
        sineVoice(s);
        s.setParameter(P::MpeBendRange, 12.0f);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = left(renderStereo(s, 60000, 256, [&](Synth& sy, int pos, int n) {
            at(0, pos, n, [&](int o) { sy.noteOnChannel(2, 69, 1.0, o); });
            at(12000, pos, n, [&](int o) { sy.setNotePitchBend(2, 1.0, o); });
        }));
        double peak = 0.0, step = 0.0;
        for (size_t i = 6000; i < 24000; ++i)
        {
            peak = std::max(peak, std::abs(x[i]));
            step = std::max(step, std::abs(x[i] - x[i - 1]));
        }
        const double steepest = peak * 2.0 * pi<double> * 880.0 / kFs;
        std::cout << "  bend jump: largest step " << step << ", a sine at the top pitch allows " << steepest << "\n";
        EXPECT_LT(step, 1.02 * steepest);
        EXPECT_LT(std::abs(cents(toneHz(x, 27000, 880.0), 880.0)), 0.01);
    }
    {
        // An octave of pitch envelope: high at the start, exactly on pitch later.
        auto play = [](float decay) {
            Synth s;
            sineVoice(s);
            s.setParameter(P::PitchEnvAmount, 12.0f);
            s.setParameter(P::PitchEnvAttack, 0.0f);
            s.setParameter(P::PitchEnvDecay, decay);
            s.prepare({ kFs, 256, 2 }, 4);
            return playNote(s, 69, 60000);
        };
        const auto slow = play(400.0f);
        int crossings = 0;
        for (size_t i = 49; i < 481; ++i)
            if (slow[i - 1] < 0.0 && slow[i] >= 0.0) ++crossings;
        std::cout << "  pitch envelope: " << crossings << " cycles in the first 9 ms (4 without it)\n";
        EXPECT_GT(crossings, 5);
        const auto fast = play(20.0f);
        EXPECT_LT(std::abs(cents(toneHz(fast, 24000, 440.0), 440.0)), 0.01);
    }
}

// A tuning table handed to the synthesizer moves every key to its pitch;
// a key the table leaves out does not sound.
DSPARK_TEST(Synth_tuning_table_retunes_the_keys)
{
    synthesizer::Tuning tuning;
    EXPECT_TRUE(tuning.loadScale("! five equal steps to the octave\nfive\n5\n240.0\n480.0\n720.0\n960.0\n2/1\n"));
    EXPECT_TRUE(tuning.loadKeyboardMapping("! every key, key 60 at 256 Hz\n0\n0\n127\n60\n60\n256.0\n5\n"));
    EXPECT_NEAR(tuning.keyFrequency(65), 512.0, 1e-9);
    double worst = 0.0;
    for (int key : { 60, 63, 65, 52 })
    {
        Synth s;
        sineVoice(s);
        s.prepare({ kFs, 256, 2 }, 4);
        s.setTuning(tuning);
        const auto x = playNote(s, key, 44000);
        const double expected = tuning.keyFrequency(key);
        worst = std::max(worst, std::abs(cents(toneHz(x, 4000, expected), expected)));
    }
    std::cout << "  worst pitch error under the table " << worst << " cents\n";
    EXPECT_LT(worst, 0.01);

    EXPECT_TRUE(tuning.loadKeyboardMapping("! keys 60 to 72 only\n0\n60\n72\n60\n60\n256.0\n5\n"));
    Synth s;
    sineVoice(s);
    s.prepare({ kFs, 256, 2 }, 4);
    s.setTuning(tuning);
    const auto silent = playNote(s, 50, 4096);
    EXPECT_EQ(rms(silent, 0, silent.size()), 0.0);
    EXPECT_EQ(s.getActiveVoiceCount(), 0);
    s.clearTuning();
    const auto x = playNote(s, 69, 44000);
    EXPECT_LT(std::abs(cents(toneHz(x, 4000, 440.0), 440.0)), 0.01);
}

// A drawn envelope and the step sequencer as sources. Routed to the
// amplifier of a 12 kHz sine, whose amplitude two neighbouring samples give:
// the envelope's lines are lines sample by sample, with no step at the
// control rate, its loop repeats, and the sequencer holds each step.
DSPARK_TEST(Synth_drawn_envelopes_and_sequencer_move_without_steps)
{
    auto drawn = [](bool loop) {
        Synth s;
        const int key = quarterRateVoice(s);
        s.setParameter(P::Mod1Source, choiceOf(synthesizer::ModSource::Mseg1));
        s.setParameter(P::Mod1Destination, choiceOf(synthesizer::ModDest::Amp));
        s.setParameter(P::Mod1Amount, 1.0f);
        s.setParameter(P::Mseg1Points, 2.0f);
        s.setParameter(P::Mseg1Time1, 100.0f);
        s.setParameter(P::Mseg1Level1, 1.0f);
        s.setParameter(P::Mseg1Time2, 100.0f);
        s.setParameter(P::Mseg1Level2, 0.0f);
        s.setParameter(P::Mseg1Loop, loop ? 1.0f : 0.0f);
        s.setParameter(P::Mseg1LoopStart, 1.0f);
        s.setParameter(P::Mseg1LoopEnd, 2.0f);
        s.prepare({ kFs, 256, 2 }, 2);
        return amplitudeOf(playNote(s, key, 24000));
    };
    {
        // Up to 1 in 100 ms and back in 100 ms: the gain is 1 plus the envelope.
        const auto a = drawn(false);
        const double rest = a[20000];
        EXPECT_GT(rest, 0.01);
        EXPECT_NEAR(a[2400] / rest, 1.5, 0.02);
        EXPECT_NEAR(a[4800] / rest, 2.0, 0.02);
        EXPECT_NEAR(a[7200] / rest, 1.5, 0.02);
        EXPECT_NEAR(a[12000] / rest, 1.0, 0.01);
        double biggest = 0.0;
        for (size_t i = 200; i < 9000; ++i) biggest = std::max(biggest, std::abs(a[i + 1] - a[i]));
        const double slope = rest / 4800.0;   // the envelope's own change per sample
        std::cout << "  drawn envelope: largest change per sample " << biggest / slope
                  << " times its slope (16 would be a step per control period)\n";
        EXPECT_LT(biggest, 3.5 * slope);
    }
    {
        const auto a = drawn(true);
        const double low = a[9600];   // back at 0 after 200 ms, then up again
        EXPECT_NEAR(a[12000] / low, 1.5, 0.03);
        EXPECT_NEAR(a[14400] / low, 2.0, 0.03);
        EXPECT_NEAR(a[19200] / low, 1.0, 0.03);
    }
    {
        // Four steps, ten a second: 4800 samples each, and the pattern repeats.
        Synth s;
        const int key = quarterRateVoice(s);
        s.setParameter(P::Mod1Source, choiceOf(synthesizer::ModSource::Sequencer));
        s.setParameter(P::Mod1Destination, choiceOf(synthesizer::ModDest::Amp));
        s.setParameter(P::Mod1Amount, 1.0f);
        s.setParameter(P::SeqSteps, 4.0f);
        s.setParameter(P::SeqRate, 10.0f);
        s.setParameter(P::SeqStep1, 0.25f);
        s.setParameter(P::SeqStep2, 1.0f);
        s.setParameter(P::SeqStep3, 0.5f);
        s.setParameter(P::SeqStep4, 0.75f);
        s.prepare({ kFs, 256, 2 }, 2);
        const auto a = amplitudeOf(playNote(s, key, 30000));
        const double first = a[2400] / 1.25;   // the gain is 1 plus the step
        std::cout << "  sequencer steps: " << a[2400] / first - 1.0 << " " << a[7200] / first - 1.0 << " "
                  << a[12000] / first - 1.0 << " " << a[16800] / first - 1.0 << " then " << a[21600] / first - 1.0 << "\n";
        EXPECT_GT(first, 0.01);
        EXPECT_NEAR(a[7200] / first, 2.0, 0.01);
        EXPECT_NEAR(a[12000] / first, 1.5, 0.01);
        EXPECT_NEAR(a[16800] / first, 1.75, 0.01);
        EXPECT_NEAR(a[21600] / first, 1.25, 0.01);
    }
}

// The string engine: in tune whatever the damping and the oversampling, and
// its fundamental dies away in string.decay.
DSPARK_TEST(Synth_string_engine_is_in_tune_and_decays_in_its_time)
{
    auto pluck = [](int key, float damping, float decayMs, float oversampling) {
        Synth s;
        s.setParameter(P::Engine, choiceOf(synthesizer::Engine::String));
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::MasterVolume, 0.0f);
        s.setParameter(P::StringDamping, damping);
        s.setParameter(P::StringDecay, decayMs);
        s.setParameter(P::Oversampling, oversampling);
        s.prepare({ kFs, 256, 2 }, 2);
        return playNote(s, key, 48000);
    };
    double worst = 0.0;
    for (int key : { 45, 69, 81 })
        for (float damping : { 0.0f, 0.3f })
        {
            const double f = 440.0 * std::exp2((key - 69) / 12.0);
            worst = std::max(worst, std::abs(cents(toneHz(pluck(key, damping, 8000.0f, 0.0f), 4000, f), f)));
        }
    const double twice = std::abs(cents(toneHz(pluck(69, 0.3f, 8000.0f, 1.0f), 4000, 440.0), 440.0));
    std::cout << "  string pitch: worst " << worst << " cents, " << twice << " cents at 2x\n";
    EXPECT_LT(worst, 0.1);
    EXPECT_LT(twice, 0.1);

    // 60 dB in one second: 30 dB between two points half a second apart.
    const auto x = pluck(57, 0.3f, 1000.0f, 0.0f);
    const double fall = toDb(levelAt(x, 220.0, 9600, 8192) / levelAt(x, 220.0, 33600, 8192));
    std::cout << "  string decay: " << fall << " dB in half a second (30 asked)\n";
    EXPECT_NEAR(fall, 30.0, 1.0);
    // Where the damping alone loses more than string.decay asks, the
    // fundamental dies in the damping's own time: at key 88 with 0.3, 60 dB
    // in 0.564 s (3 s asked), 26.6 dB in a quarter of a second.
    const auto high = pluck(88, 0.3f, 3000.0f, 0.0f);
    const double hz88 = 440.0 * std::exp2(19.0 / 12.0);
    const double highFall = toDb(levelAt(high, hz88, 9600, 4096) / levelAt(high, hz88, 21600, 4096));
    std::cout << "  string decay at key 88: " << highFall << " dB in a quarter of a second (the damping's 26.6)\n";
    EXPECT_NEAR(highFall, 26.6, 1.5);
    // Nothing is left standing in the output.
    double mean = 0.0;
    for (size_t i = 40000; i < 48000; ++i) mean += x[i];
    EXPECT_LT(std::abs(mean / 8000.0), 1e-3);
    EXPECT_GT(rms(x, 0, 4800), 0.01);
}

// The string at 1x, 2x and 4x: the same harmonics at the same levels while
// the pluck dies away. Its loop runs at one rate whatever the factor; at the
// voices' own rate its damping and brightness, a filter per sample, changed
// with the factor.
DSPARK_TEST(Synth_string_sounds_the_same_at_every_oversampling)
{
    auto pluck = [](float oversampling, size_t& latency) {
        Synth s;
        s.setParameter(P::Engine, choiceOf(synthesizer::Engine::String));
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::MasterVolume, 0.0f);
        s.setParameter(P::StringDecay, 2000.0f);
        s.setParameter(P::Oversampling, oversampling);
        s.prepare({ kFs, 256, 2 }, 2);
        latency = static_cast<size_t>(s.getLatency());
        return playNote(s, 57, 40000);
    };
    size_t l1 = 0, l2 = 0, l4 = 0;
    const auto x1 = pluck(0.0f, l1);
    const auto x2 = pluck(1.0f, l2);
    const auto x4 = pluck(2.0f, l4);
    double worst = 0.0;
    for (size_t start : { size_t { 4800 }, size_t { 24000 } })
        for (int k = 1; k <= 8; ++k)
        {
            const double hz = 220.0 * k;
            const double one = levelAt(x1, hz, start + l1, 8192);
            worst = std::max(worst, std::abs(toDb(levelAt(x2, hz, start + l2, 8192) / one)));
            worst = std::max(worst, std::abs(toDb(levelAt(x4, hz, start + l4, 8192) / one)));
        }
    std::cout << "  string harmonics 1 to 8 at 2x and 4x against 1x: worst " << worst << " dB\n";
    EXPECT_LT(worst, 0.05);
}

// A tone at the comb's cutoff, its damping at 0, half and full, at 1x, 2x
// and 4x: it comes out by scale / (1 - g |H|), g the feedback and H the
// damping one-pole at the tone (its pole 0.95 times the damping at 48 kHz,
// with the same time constant at the comb's rate). That is the peak only
// while the loop is in tune: the damping's own delay left it flat (1.3
// semitones at 220 Hz and full damping without oversampling).
DSPARK_TEST(Synth_comb_rings_at_its_cutoff_whatever_the_damping_and_the_oversampling)
{
    using FT = synthesizer::FilterType;
    auto level = [](FT type, float morph, float oversampling) {
        Synth s;
        sineVoice(s);
        s.setParameter(P::FilterType, choiceOf(type));
        s.setParameter(P::FilterCutoff, 440.0f);
        s.setParameter(P::FilterResonance, 0.9f);
        s.setParameter(P::FilterMorph, morph);
        s.setParameter(P::Oversampling, oversampling);
        s.prepare({ kFs, 256, 2 }, 4);
        const auto x = playNote(s, 69, 40000);
        return levelAt(x, 440.0, 20000, 16384);
    };
    const double rate = 4.0 * kFs;   // the comb's rate at 48 kHz, at every factor
    const double feedback = 0.98 * static_cast<double>(0.9f);
    const double scale = std::sqrt(1.0 - feedback * feedback);
    const double w = 2.0 * pi<double> * 440.0 / rate;
    double worst = 0.0;
    for (float oversampling : { 0.0f, 1.0f, 2.0f })
    {
        const double open = level(FT::Off, 0.0f, oversampling);
        for (float morph : { 0.0f, 0.5f, 1.0f })
        {
            const double b = std::pow(0.95 * static_cast<double>(morph), 48000.0 / rate);
            const double loss = (1.0 - b) / std::sqrt(1.0 - 2.0 * b * std::cos(w) + b * b);
            const double model = scale / (1.0 - feedback * loss);
            const double measured = level(FT::Comb, morph, oversampling) / open;
            std::cout << "  comb at " << (1 << static_cast<int>(oversampling)) << "x, damping " << morph << ": "
                      << toDb(measured) << " dB (model " << toDb(model) << ")\n";
            worst = std::max(worst, std::abs(toDb(measured / model)));
        }
    }
    EXPECT_LT(worst, 0.05);
}

// FM whose sidebands reach far past half the sample rate, without
// oversampling: they used to fold back between the note's harmonics; at the
// engines' own rate they stay where they are.
DSPARK_TEST(Synth_fm_at_1x_keeps_its_sidebands_from_folding_back)
{
    // A modulator at ratio 4 and full level (index 4 pi) on a carrier at
    // 880 Hz: sidebands every 3520 Hz out to some 48 kHz, all on the
    // harmonics of 880 Hz. 48 kHz is not a multiple of 880 Hz, so a sideband
    // folded back lands between them.
    static const P levels[6] = { P::Op1Level, P::Op2Level, P::Op3Level, P::Op4Level, P::Op5Level, P::Op6Level };
    static const P attacks[6] = { P::Op1Attack, P::Op2Attack, P::Op3Attack, P::Op4Attack, P::Op5Attack, P::Op6Attack };
    auto offHarmonics = [](synthesizer::Engine engine) {
        Synth s;
        s.setParameter(P::Engine, choiceOf(engine));
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::MasterVolume, 0.0f);
        s.setParameter(P::FmFeedback, 0.0f);
        s.setParameter(P::FmAlgorithm, 0.0f);    // four operators: 4 into 3 into 2 into 1
        s.setParameter(P::Fm6Algorithm, 4.0f);   // six operators: 2 into 1 among others
        for (int k = 0; k < 6; ++k)
        {
            s.setParameter(levels[k], k < 2 ? 1.0f : 0.0f);
            s.setParameter(attacks[k], 0.0f);
        }
        s.setParameter(P::Op2Ratio, 4.0f);
        s.prepare({ kFs, 256, 2 }, 2);
        const auto x = playNote(s, 81, 60000);
        constexpr size_t N = 32768;
        std::vector<double> win(N), t(N), f(N + 2);
        WindowFunctions<double>::kaiser(win.data(), static_cast<int>(N), 20.0, false);
        for (size_t i = 0; i < N; ++i) t[i] = x[24000 + i] * win[i];
        FFTReal<double> fft(N);
        fft.forward(t.data(), f.data());
        const double bin = kFs / static_cast<double>(N);
        double off = 0.0, all = 0.0;
        for (size_t k = 1; k <= N / 2; ++k)
        {
            const double power = f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1];
            all += power;
            const double hz = static_cast<double>(k) * bin;
            const double fromHarmonic = std::abs(hz - 880.0 * std::round(hz / 880.0));
            if (hz >= 20.0 && hz <= 20000.0 && fromHarmonic > 16.0 * bin) off += power;
        }
        return 10.0 * std::log10(std::max(off, 1e-300) / std::max(all, 1e-300));
    };
    const double four = offHarmonics(synthesizer::Engine::Fm);
    const double six = offHarmonics(synthesizer::Engine::Fm6);
    std::cout << "  power off the harmonics up to 20 kHz, against the whole note: " << four
              << " dB (four operators), " << six << " dB (six)\n";
    EXPECT_LT(four, -80.0);
    EXPECT_LT(six, -80.0);
}

namespace {

/** Power of @p x (from sample 24000, a Kaiser window of 32768) between 20 Hz
 *  and 20 kHz and more than 16 bins from every harmonic of @p hz, against
 *  the whole note, in dB. */
double offHarmonicsDb(const std::vector<double>& x, double hz)
{
    constexpr size_t N = 32768;
    std::vector<double> win(N), t(N), f(N + 2);
    WindowFunctions<double>::kaiser(win.data(), static_cast<int>(N), 20.0, false);
    for (size_t i = 0; i < N; ++i) t[i] = x[24000 + i] * win[i];
    FFTReal<double> fft(N);
    fft.forward(t.data(), f.data());
    const double bin = kFs / static_cast<double>(N);
    double off = 0.0, all = 0.0;
    for (size_t k = 1; k <= N / 2; ++k)
    {
        const double power = f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1];
        all += power;
        const double freq = static_cast<double>(k) * bin;
        if (freq >= 20.0 && freq <= 20000.0 && std::abs(freq - hz * std::round(freq / hz)) > 16.0 * bin) off += power;
    }
    return 10.0 * std::log10(std::max(off, 1e-300) / std::max(all, 1e-300));
}

/** Levels in dB of the first @p count harmonics of @p hz in @p x (from
 *  sample 24000, a Kaiser window of 32768, three bins either side). */
std::vector<double> harmonicsDb(const std::vector<double>& x, double hz, int count)
{
    constexpr size_t N = 32768;
    std::vector<double> win(N), t(N), f(N + 2);
    WindowFunctions<double>::kaiser(win.data(), static_cast<int>(N), 20.0, false);
    for (size_t i = 0; i < N; ++i) t[i] = x[24000 + i] * win[i];
    FFTReal<double> fft(N);
    fft.forward(t.data(), f.data());
    const double bin = kFs / static_cast<double>(N);
    std::vector<double> levels;
    for (int h = 1; h <= count; ++h)
    {
        const long c = std::lround(hz * h / bin);
        double power = 0.0;
        for (long k = c - 3; k <= c + 3; ++k)
            power += f[static_cast<size_t>(2 * k)] * f[static_cast<size_t>(2 * k)]
                   + f[static_cast<size_t>(2 * k + 1)] * f[static_cast<size_t>(2 * k + 1)];
        levels.push_back(10.0 * std::log10(std::max(power, 1e-300)));
    }
    return levels;
}

const P kOpRatios[6] = { P::Op1Ratio, P::Op2Ratio, P::Op3Ratio, P::Op4Ratio, P::Op5Ratio, P::Op6Ratio };
const P kOpLevels[6] = { P::Op1Level, P::Op2Level, P::Op3Level, P::Op4Level, P::Op5Level, P::Op6Level };
const P kOpAttacks[6] = { P::Op1Attack, P::Op2Attack, P::Op3Attack, P::Op4Attack, P::Op5Attack, P::Op6Attack };
const P kOpSustains[6] = { P::Op1Sustain, P::Op2Sustain, P::Op3Sustain, P::Op4Sustain, P::Op5Sustain, P::Op6Sustain };

/** An FM voice with nothing after its operators, each held at its level. */
void heldFmVoice(Synth& s, synthesizer::Engine engine, int fmRate, int oversampling)
{
    s.setParameter(P::Engine, choiceOf(engine));
    s.setParameter(P::FilterType, 0.0f);
    s.setParameter(P::Env1Attack, 0.0f);
    s.setParameter(P::Env1Sustain, 1.0f);
    s.setParameter(P::MasterVolume, 0.0f);
    s.setParameter(P::FmRate, static_cast<float>(fmRate));
    s.setParameter(P::Oversampling, static_cast<float>(oversampling));
    for (int k = 0; k < 6; ++k)
    {
        s.setParameter(kOpAttacks[k], 0.0f);
        s.setParameter(kOpSustains[k], 1.0f);
    }
}

} // namespace

// An oversampling change may keep the FM engine rate or take it to a
// different slot. Each note starts with a fresh decimator in either case.
DSPARK_TEST(Synth_high_fm_restarts_after_each_rate_change)
{
    for (double rate : { 44100.0, 48000.0, 96000.0, 192000.0 })
    {
        const auto setup = [&](Synth& s) {
            sineVoice(s);
            s.setParameter(P::Engine, 3.0f);
            s.setParameter(P::FmRate, 1.0f);
            s.setParameter(P::Op2Level, 0.6f);
            s.setParameter(P::FmFeedback, 0.5f);
            s.prepare({ rate, 128, 2 }, 2);
        };
        Synth reused;
        setup(reused);
        for (const float factor : { 0.0f, 1.0f, 2.0f, 1.0f, 0.0f })
        {
            Synth fresh;
            fresh.setParameter(P::Oversampling, factor);
            setup(fresh);
            reused.setParameter(P::Oversampling, factor);
            reused.reset();
            const auto oneNote = [](Synth& s, int pos, int) {
                if (pos == 0) s.noteOn(70, 0.8, 3);
            };
            const auto x = renderStereo(reused, 768, 73, oneNote);
            const auto y = renderStereo(fresh, 768, 128, oneNote);
            EXPECT_GT(rms(x, 512, 1536), 1e-4);
            EXPECT_TRUE(x == y);
        }
    }
}

// fm.rate High against Standard on stacks whose sidebands pass half the
// engines' standard rate. Six operators in their first arrangement (6 into
// 5 into 4 into 3, 2 into 1, operators 1 and 3 heard) at ratios 1, 3, 2, 5,
// 7 and 11 on C5, the modulators at level 0.5 (index 2 pi each) and at 1;
// the four operators' stack of the same ratios onto operator 3 (4 into 3
// into 2 into 1 at ratios 2, 5, 7 and 11). The stacks are periodic: what lies
// between the note's harmonics folded back.
DSPARK_TEST(Synth_fm_rate_high_keeps_deep_stacks_from_folding_back)
{
    using E = synthesizer::Engine;
    auto offHarmonics = [](E engine, double depth, int fmRate, int oversampling) {
        Synth s;
        heldFmVoice(s, engine, fmRate, oversampling);
        s.setParameter(P::FmFeedback, 0.0f);
        s.setParameter(P::FmAlgorithm, 0.0f);
        s.setParameter(P::Fm6Algorithm, 0.0f);
        const double six[6] = { 1, 3, 2, 5, 7, 11 };
        const double four[4] = { 2, 5, 7, 11 };
        for (int k = 0; k < 6; ++k)
        {
            const bool carrier = engine == E::Fm6 ? (k == 0 || k == 2) : k == 0;
            s.setParameter(kOpRatios[k], static_cast<float>(engine == E::Fm6 ? six[k] : (k < 4 ? four[k] : 1.0)));
            s.setParameter(kOpLevels[k], carrier ? 1.0f : static_cast<float>(depth));
        }
        s.prepare({ kFs, 256, 2 }, 2);
        return offHarmonicsDb(playNote(s, 72, 60000), 523.2511306011972);
    };
    const double sixStandard = offHarmonics(E::Fm6, 0.5, 0, 0);
    const double sixHigh1x = offHarmonics(E::Fm6, 0.5, 1, 0);
    const double sixHigh4x = offHarmonics(E::Fm6, 0.5, 1, 2);
    const double fourStandard = offHarmonics(E::Fm, 0.5, 0, 0);
    const double fourHigh = offHarmonics(E::Fm, 0.5, 1, 0);
    const double fullStandard = offHarmonics(E::Fm6, 1.0, 0, 0);
    const double fullHigh1x = offHarmonics(E::Fm6, 1.0, 1, 0);
    const double fullHigh4x = offHarmonics(E::Fm6, 1.0, 1, 2);
    std::cout << "  power off the harmonics up to 20 kHz, against the whole note, in dB:\n"
              << "  six operators, modulators at 0.5: Standard " << sixStandard << ", High " << sixHigh1x
              << " at 1x and " << sixHigh4x << " at 4x\n"
              << "  four operators, modulators at 0.5: Standard " << fourStandard << ", High " << fourHigh << "\n"
              << "  six operators, modulators at 1: Standard " << fullStandard << ", High " << fullHigh1x
              << " at 1x and " << fullHigh4x << " at 4x\n";
    EXPECT_LT(sixHigh1x, -100.0);
    EXPECT_LT(sixHigh4x, -100.0);
    EXPECT_LT(fourHigh, -100.0);
    EXPECT_LT(fullHigh1x, -26.0);
    EXPECT_LT(fullHigh4x, -26.0);
    EXPECT_LT(fullHigh1x, fullStandard - 15.0);
}

// fm.rate High feeds back the source's mean over the time the standard
// rate's last two samples span, so a patch keeps its timbre: one operator
// alone at ratio 11 on C5 (5.76 kHz) fed back onto itself at fm.feedback
// 0.4 has the same first three harmonics at both settings, on either engine.
DSPARK_TEST(Synth_fm_rate_high_keeps_the_feedback_in_time)
{
    using E = synthesizer::Engine;
    auto harmonics = [](E engine, int fmRate) {
        Synth s;
        heldFmVoice(s, engine, fmRate, 0);
        s.setParameter(P::FmFeedback, 0.4f);
        s.setParameter(P::FmAlgorithm, 7.0f);    // four carriers, operator 4 fed back
        s.setParameter(P::Fm6Algorithm, 31.0f);  // six carriers, operator 6 fed back
        const int alone = engine == E::Fm6 ? 5 : 3;
        for (int k = 0; k < 6; ++k)
        {
            s.setParameter(kOpRatios[k], 11.0f);
            s.setParameter(kOpLevels[k], k == alone ? 1.0f : 0.0f);
        }
        s.prepare({ kFs, 256, 2 }, 2);
        return harmonicsDb(playNote(s, 72, 60000), 11.0 * 523.2511306011972, 3);
    };
    for (E engine : { E::Fm, E::Fm6 })
    {
        const auto standard = harmonics(engine, 0);
        const auto high = harmonics(engine, 1);
        std::cout << "  " << (engine == E::Fm6 ? "six" : "four") << " operators, harmonics 1 to 3 in dB: Standard "
                  << standard[0] << " " << standard[1] << " " << standard[2] << ", High " << high[0] << " "
                  << high[1] << " " << high[2] << "\n";
        for (size_t h = 0; h < 3; ++h) EXPECT_LT(std::abs(high[h] - standard[h]), 0.5);
    }
}

// fm.rate High at full depth: the stack of the first test with every
// operator at level 1, on six operators and on four (sidebands out to some
// 12 MHz on C5), and one operator at ratio 11 alone, fed back onto itself at
// full. At 32 times the engines' rate the stack keeps what lies between the
// note's harmonics over 50 dB under it without feedback, and the lone
// operator's feedback renders whole (34 dB at sixteen times).
DSPARK_TEST(Synth_fm_rate_high_folds_back_less_at_full_depth)
{
    using E = synthesizer::Engine;
    auto offHarmonics = [](E engine, int oversampling, float feedback = 0.0f) {
        Synth s;
        heldFmVoice(s, engine, 1, oversampling);
        s.setParameter(P::FmFeedback, feedback);
        s.setParameter(P::FmAlgorithm, 0.0f);
        s.setParameter(P::Fm6Algorithm, 0.0f);
        const double six[6] = { 1, 3, 2, 5, 7, 11 };
        const double four[4] = { 2, 5, 7, 11 };
        for (int k = 0; k < 6; ++k)
        {
            s.setParameter(kOpRatios[k], static_cast<float>(engine == E::Fm6 ? six[k] : (k < 4 ? four[k] : 1.0)));
            s.setParameter(kOpLevels[k], 1.0f);
        }
        s.prepare({ kFs, 256, 2 }, 2);
        return offHarmonicsDb(playNote(s, 72, 60000), 523.2511306011972);
    };
    auto fedBack = [](int oversampling) {
        Synth s;
        heldFmVoice(s, E::Fm6, 1, oversampling);
        s.setParameter(P::FmFeedback, 1.0f);
        s.setParameter(P::Fm6Algorithm, 31.0f);   // six carriers, operator 6 fed back
        for (int k = 0; k < 6; ++k)
        {
            s.setParameter(kOpRatios[k], 11.0f);
            s.setParameter(kOpLevels[k], k == 5 ? 1.0f : 0.0f);
        }
        s.prepare({ kFs, 256, 2 }, 2);
        return offHarmonicsDb(playNote(s, 72, 60000), 11.0 * 523.2511306011972);
    };
    const double loop = offHarmonics(E::Fm6, 0, 1.0f);
    const double six1x = offHarmonics(E::Fm6, 0);
    const double six4x = offHarmonics(E::Fm6, 2);
    const double four1x = offHarmonics(E::Fm, 0);
    const double alone1x = fedBack(0);
    const double alone4x = fedBack(2);
    std::cout << "  every operator at full index, power off the harmonics up to 20 kHz against the whole note:\n"
              << "  six operators " << six1x << " dB at 1x and " << six4x << " dB at 4x, four operators " << four1x
              << " dB at 1x; one operator fed back at full " << alone1x << " dB at 1x and " << alone4x
              << " dB at 4x\n";
    std::cout << "  six operators under full feedback " << loop << " dB at 1x\n";
    EXPECT_LT(loop, -40.0);
    EXPECT_LT(six1x, -65.0);
    EXPECT_LT(six4x, -65.0);
    EXPECT_LT(four1x, -26.0);
    EXPECT_LT(alone1x, -90.0);
    EXPECT_LT(alone4x, -90.0);
}

namespace {

constexpr int kFmKernelCount = 128;
constexpr double kFmKernelDepth = 0.002;

/** The feedback source's outputs over the two stretches before the kernel's. */
std::vector<double> fmKernelFed()
{
    std::vector<double> fed(static_cast<size_t>(2 * kFmKernelCount));
    for (int i = 0; i < 2 * kFmKernelCount; ++i) fed[static_cast<size_t>(i)] = 0.3 * std::sin(0.37 * i) + 0.2 * std::cos(0.05 * i);
    return fed;
}

/** fm.rate High's kernel on fixed inputs: six operators in their first
 *  arrangement with the feedback into operator 6, every operator sounding.
 *  Returns the rows, the feedback's among them, and after them the sum heard. */
std::vector<double> fmKernelRun(void (*kernel)(const detail::FmStretch&, double*, double*),
                                double depth = kFmKernelDepth, int count = kFmKernelCount)
{
    const auto fed = fmKernelFed();
    detail::FmStretch s;
    s.ops = 6;
    s.count = count;
    s.index = 2.0;   // turns: 4 pi radians
    s.depth = depth;
    s.before = fed.data();
    s.last = fed.data() + count;
    const unsigned char modulators[6] = { 2, 0, 8, 16, 32, 64 };
    for (int k = 0; k < 6; ++k)
    {
        s.modulators[k] = modulators[k];
        s.phase[k] = 0.137 * k + 0.05;
        s.step[k] = 2.1e-4 * (k + 1);
        s.amp[k] = 1.0 - 0.07 * k;
    }
    s.live = 63;
    s.carriers = 5;
    // A previous stretch may have left nonzero feedback in the scratch row.
    std::vector<double> rows(static_cast<size_t>(8 * count), 1.0);
    kernel(s, rows.data(), rows.data() + 7 * count);
    return rows;
}

/** The same stretch by its definition with std::sin: operator k's sample i
 *  from the last operator to the first, and the feedback as its definition
 *  reads, sample by sample. */
std::vector<double> fmKernelReference(double depth = kFmKernelDepth)
{
    constexpr int kCount = kFmKernelCount;
    const auto fed = fmKernelFed();
    std::vector<double> rows(static_cast<size_t>(8 * kCount), 0.0);
    const unsigned modulators[6] = { 2, 0, 8, 16, 32, 64 };
    for (int i = 0; i < kCount; ++i)
    {
        // Integrate the whole interval directly, including both endpoints.
        double window = fed[static_cast<size_t>(i)] + fed[static_cast<size_t>(i + kCount)];
        for (int t = 1; t < kCount; ++t)
            window += (t % 2 == 0 ? 2.0 : 4.0) * fed[static_cast<size_t>(i + t)];
        rows[static_cast<size_t>(6 * kCount + i)] = depth * (window / 3.0);
        double heard = 0.0;
        for (int k = 5; k >= 0; --k)
        {
            double pm = 0.0;
            for (int b = k + 1; b <= 6; ++b)
                if (((modulators[k] >> b) & 1) != 0) pm += rows[static_cast<size_t>(b * kCount + i)];
            const double phase = 0.137 * k + 0.05 + i * (2.1e-4 * (k + 1));
            const double out = (1.0 - 0.07 * k) * std::sin(twoPi<double> * phase + 4.0 * pi<double> * pm);
            rows[static_cast<size_t>(k * kCount + i)] = out;
            if (k == 0 || k == 2) heard += out;
        }
        rows[static_cast<size_t>(7 * kCount + i)] = heard;
    }
    return rows;
}

double largestDifference(const std::vector<double>& a, const std::vector<double>& b)
{
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
    return worst;
}

/** fm.rate High's filter down by eight on fixed inputs: sixteen outputs of a
 *  filter of 29 taps, read as 32 (three zeros). */
std::vector<double> fmDecimateRun(void (*kernel)(const double*, const double*, int, int, int, double*))
{
    std::vector<double> x(160), taps(32, 0.0), out(16, 0.0);
    for (size_t n = 0; n < x.size(); ++n) x[n] = std::sin(0.11 * static_cast<double>(n)) + 0.25 * std::cos(1.7 * static_cast<double>(n));
    for (size_t t = 0; t < 29; ++t) taps[t] = 1.0 + static_cast<double>(t * (28 - t)) / 64.0;
    kernel(x.data(), taps.data(), 32, 8, 16, out.data());
    for (int q = 0; q < 16; ++q)
    {
        double direct = 0.0;
        for (size_t t = 0; t < 29; ++t) direct += taps[t] * x[static_cast<size_t>(q * 8) + t];
        out[static_cast<size_t>(q)] -= direct;
    }
    return out;
}

} // namespace

// fm.rate High's kernel takes its lanes along the time: on each kernel set
// the build carries, its vector form gives its scalar form's samples to the
// rounding of the arithmetic (the stack multiplies a sine's rounding by the
// index at each operator), and both give the stretch's definition with
// std::sin to 1e-6 through a stack of four operators at an index of 4 pi
// (each operator's sine within 1.2e-9 leaves some 6e-7 there; a sine within
// 3.7e-9 leaves 2e-6).
DSPARK_TEST(Synth_fm_kernel_matches_its_scalar_form)
{
    const auto reference = fmKernelReference();
    const auto zero = fmKernelReference(0.0);
    EXPECT_LT(largestDifference(fmKernelRun(&simd::fmStretchKernel, 0.0), zero), 1e-6);
    EXPECT_LT(largestDifference(fmKernelRun(&simd::fmStretchLanes<1>, 0.0), zero), 1e-6);
    const auto wide = fmKernelRun(&simd::fmStretchKernel);
    const auto scalar = fmKernelRun(&simd::fmStretchLanes<1>);
    const double apart = largestDifference(wide, scalar);
    const double fromDefinition = largestDifference(scalar, reference);
    const double wideFromDefinition = largestDifference(wide, reference);
    const std::vector<double> none(16, 0.0);
    const double down = largestDifference(fmDecimateRun(&simd::fmDecimateKernel), none);
    const double downOne = largestDifference(fmDecimateRun(&simd::fmDecimateLanes<1>), none);
    std::cout << "  " << simd::kVecWidth<double> << " lanes against one: " << apart
              << "; against the definition, one lane " << fromDefinition << " and " << wideFromDefinition
              << "; the filter down against its sum: " << down << " and " << downOne << " on one lane\n";
    EXPECT_LT(apart, 1e-9);
    EXPECT_LT(fromDefinition, 1e-6);
    EXPECT_LT(wideFromDefinition, 1e-6);
    EXPECT_LT(down, 1e-12);
    EXPECT_LT(downOne, 1e-12);
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::runtimeDispatchSupported())
    {
        EXPECT_LT(largestDifference(fmKernelRun(&simd::avx2::fmStretchKernel, 0.0), zero), 1e-6);
        const auto wide2 = fmKernelRun(&simd::avx2::fmStretchKernel);
        const auto scalar2 = fmKernelRun(&simd::avx2::fmStretchLanes<1>);
        const double apart2 = largestDifference(wide2, scalar2);
        const double fromDefinition2 = largestDifference(scalar2, reference);
        const double wideFromDefinition2 = largestDifference(wide2, reference);
        const double down2 = largestDifference(fmDecimateRun(&simd::avx2::fmDecimateKernel), none);
        std::cout << "  AVX2 set, four lanes against one: " << apart2 << "; against the definition, one lane "
                  << fromDefinition2 << " and " << wideFromDefinition2 << "; the filter down against its sum: "
                  << down2 << "\n";
        EXPECT_LT(apart2, 1e-9);
        EXPECT_LT(fromDefinition2, 1e-6);
        EXPECT_LT(wideFromDefinition2, 1e-6);
        EXPECT_LT(down2, 1e-12);
    }
#endif
}

namespace {

// A block of fm.rate Standard's kernel: 31 samples of the voice at F = 2 from
// position 1 of the control period (62 samples, so its last group of four is
// half padding), every pitch moving.
constexpr int kFmRunCount = 62;
constexpr int kFmRunFactor = 2;
constexpr int kFmRunPosition = 1;
constexpr int kFmRunRow = detail::kFmRunLength;

struct FmRunCase
{
    const char* name;
    unsigned char modulators[6];
    unsigned char carriers;
    int from, to;
    unsigned char loop;   // the feedback loop's operators
    double depth;         // the feedback's turns per unit, at the block's start
};

// The six-operator engine's first arrangement (operator 6 fed back by itself)
// and its fourth (the loop 6, 5, 4, fed back from 4 into 6), as its table has
// them; the second loop's depth is low enough that the loop does not amplify
// the sine's rounding from sample to sample.
const FmRunCase kFmRunCases[2] = { { "one operator fed back", { 2, 0, 8, 16, 32, 0 }, 5, 5, 5, 32, 0.05 },
                                   { "a loop of three", { 2, 4, 0, 16, 32, 0 }, 9, 3, 5, 56, 0.002 } };

struct FmRunInputs
{
    std::vector<double> amp, depth, weight;
};

FmRunInputs fmRunInputs(const FmRunCase& c)
{
    FmRunInputs in;
    in.amp.assign(static_cast<size_t>(6 * kFmRunRow), 0.0);
    in.depth.assign(static_cast<size_t>(kFmRunRow), 0.0);
    in.weight.assign(static_cast<size_t>(kFmRunRow), 0.0);
    int below = 0;
    for (int t = 0; t < kFmRunRow; ++t)
    {
        const int j = t / kFmRunFactor;
        if (t < kFmRunCount)
        {
            for (int k = 0; k < 6; ++k) in.amp[static_cast<size_t>(k * kFmRunRow + t)] = 0.9 - 0.1 * k + 0.002 * j;
            in.depth[static_cast<size_t>(t)] = c.depth * (1.0 + 0.01 * j);
        }
        in.weight[static_cast<size_t>(t)] = static_cast<double>(t * kFmRunPosition + below);
        below += t / kFmRunFactor;
    }
    return in;
}

double fmRunGrid(double x)
{
    return (x + 384.0) - 384.0;
}

void fmRunSetup(detail::FmRun& s, const FmRunCase& c, const FmRunInputs& in)
{
    s.ops = 6;
    s.count = kFmRunCount;
    s.index = 2.0;
    s.gain = 0.5;
    s.amp = in.amp.data();
    s.depth = in.depth.data();
    s.weight = in.weight.data();
    for (int k = 0; k < 6; ++k)
    {
        s.modulators[k] = c.modulators[k];
        s.phase[k] = fmRunGrid(0.137 * k + 0.05);
        s.step[k] = fmRunGrid(2.1e-3 * (k + 1));
        s.slope[k] = fmRunGrid(1e-6 * (k + 1));
    }
    s.live = 63;
    s.carriers = c.carriers;
    s.cycle = c.loop;
    s.from = c.from;
    s.to = c.to;
    s.fb1 = 0.3;
    s.fb2 = -0.2;
    s.folded = true;   // every amplitude lies in [0, 1]
}

/** The kernel's rows, its sum heard and the feedback source's last two
 *  outputs; `folded` false: the loop's long form, as for amplitudes past 1. */
std::vector<double> fmRunRun(void (*kernel)(detail::FmRun&, double*, double*), const FmRunCase& c,
                             bool folded = true)
{
    const auto in = fmRunInputs(c);
    detail::FmRun s;
    fmRunSetup(s, c, in);
    s.folded = folded;
    std::vector<double> rows(static_cast<size_t>(7 * kFmRunRow), 0.0);
    kernel(s, rows.data(), rows.data() + 6 * kFmRunRow);
    std::vector<double> out;
    for (int r = 0; r < 7; ++r)
        for (int t = 0; t < kFmRunCount; ++t) out.push_back(rows[static_cast<size_t>(r * kFmRunRow + t)]);
    out.push_back(s.fb1);
    out.push_back(s.fb2);
    return out;
}

/** The same block from its definition, sample by sample and operator by
 *  operator from the last, with std::sin: operator k at sample t is
 *  amp sin(2 pi (phase + 2 times its modulators' sum)), the loop's target's
 *  turns raised by depth times the source's last two outputs. */
std::vector<double> fmRunReference(const FmRunCase& c)
{
    const auto in = fmRunInputs(c);
    detail::FmRun s;
    fmRunSetup(s, c, in);
    std::vector<double> rows(static_cast<size_t>(7 * kFmRunCount), 0.0);
    double f1 = s.fb1, f2 = s.fb2;
    for (int t = 0; t < kFmRunCount; ++t)
    {
        const auto ts = static_cast<size_t>(t);
        double out[6] = {};
        for (int k = 5; k >= 0; --k)
        {
            double turns = s.phase[k] + t * s.step[k] + in.weight[ts] * s.slope[k];
            for (int b = k + 1; b < 6; ++b)
                if (((c.modulators[k] >> b) & 1) != 0) turns += 2.0 * out[b];
            if (k == c.to) turns += in.depth[ts] * (f1 + f2);
            out[k] = in.amp[static_cast<size_t>(k * kFmRunRow + t)] * std::sin(2.0 * pi<double> * turns);
            rows[static_cast<size_t>(k * kFmRunCount + t)] = out[k];
        }
        double heard = 0.0;
        for (int k = 5; k >= 0; --k)
            if (((c.carriers >> k) & 1) != 0) heard += out[k];
        rows[static_cast<size_t>(6 * kFmRunCount + t)] = 0.5 * heard;
        f2 = f1;
        f1 = out[c.from];
    }
    rows.push_back(f1);
    rows.push_back(f2);
    return rows;
}

} // namespace

// Compare the two-operator sum and both feedback history samples with
// the full graph on the same instruction set. One sample carries the
// preceding feedback value into the next call.
DSPARK_TEST(Synth_two_active_fm_operators_match_the_full_graph)
{
    const auto& c = kFmRunCases[0];
    const auto in = fmRunInputs(c);
    const auto run = [&](void (*kernel)(detail::FmRun&, double*, double*), int count) {
        detail::FmRun s;
        fmRunSetup(s, c, in);
        s.live = 3;
        s.count = count;
        std::array<double, 6 * kFmRunRow> rows {};
        std::array<double, kFmRunRow + 2> out {};
        kernel(s, rows.data(), out.data());
        out[static_cast<size_t>(count)] = s.fb1;
        out[static_cast<size_t>(count + 1)] = s.fb2;
        return out;
    };
    for (int count : { 1, 2, 7, 16, 31, kFmRunCount })
    {
        const auto whole = run(&simd::fmRunLanes<simd::kVecWidth<double>>, count);
        EXPECT_TRUE(run(&simd::fmRunKernel, count) == whole);
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
        if (simd::runtimeDispatchSupported())
        {
            const auto wide = run(&simd::avx2::fmRunLanes<4>, count);
            EXPECT_TRUE(run(&simd::avx2::fmRunKernel, count) == wide);
        }
#endif
    }
}

// At a common phase the held path must give the same samples and leave
// both feedback delays as the block with a separate row for each operator.
DSPARK_TEST(Synth_held_fm_stacks_match_their_time_varying_kernel)
{
    const auto& c = kFmRunCases[0];
    const auto run = [&](void (*kernel)(detail::FmRun&, double*, double*), int count, bool pair, bool held) {
        auto in = fmRunInputs(c);
        detail::FmRun s;
        fmRunSetup(s, c, in);
        s.count = count;
        s.live = pair ? 3 : 63;
        std::fill(in.depth.begin(), in.depth.end(), 0.125);
        const double levels[6] = { 1.0, 0.375, 0.4, 0.6, 0.7, 0.9 };
        for (int k = 0; k < 6; ++k)
        {
            s.phase[k] = fmRunGrid(0.43);
            s.step[k] = fmRunGrid(0.019);
            s.slope[k] = 0.0;
            std::fill_n(in.amp.data() + k * kFmRunRow, kFmRunRow, levels[k]);
        }
        if (held) s.amp = levels;
        std::array<double, 6 * kFmRunRow> rows {};
        std::array<double, kFmRunRow> out {};
        kernel(s, held ? nullptr : rows.data(), out.data());
        std::vector<double> samples(out.begin(), out.begin() + count);
        samples.push_back(s.fb1);
        samples.push_back(s.fb2);
        return samples;
    };
    for (int n : { 2, 4, 14, 16, 62, 64 })
        for (bool pair : { true, false })
        {
            EXPECT_TRUE(run(&simd::fmRunKernel, n, pair, true) == run(&simd::fmRunKernel, n, pair, false));
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
            if (simd::runtimeDispatchSupported())
                EXPECT_TRUE(run(&simd::avx2::fmRunKernel, n, pair, true)
                            == run(&simd::avx2::fmRunKernel, n, pair, false));
#endif
        }
}

// fm.rate Standard's kernel against its definition evaluated with std::sin,
// with one operator fed back by itself and with a loop through three: on each
// kernel set the build carries, its vector form and its scalar form stay
// within the sine's 1.06e-11 times what the stack of modulators makes of it.
DSPARK_TEST(Synth_fm_standard_kernel_matches_its_definition)
{
    for (const FmRunCase& c : kFmRunCases)
    {
        const auto reference = fmRunReference(c);
        const double wide = largestDifference(fmRunRun(&simd::fmRunKernel, c), reference);
        const double one = largestDifference(fmRunRun(&simd::fmRunLanes<1>, c), reference);
        const double unfolded = largestDifference(fmRunRun(&simd::fmRunKernel, c, false), reference);
        std::cout << "  " << c.name << ": " << simd::kVecWidth<double> << " lanes " << wide << ", one lane " << one
                  << ", the loop's long form " << unfolded << " from the definition\n";
        EXPECT_LT(wide, 1e-7);
        EXPECT_LT(one, 1e-7);
        EXPECT_LT(unfolded, 1e-7);
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
        if (simd::runtimeDispatchSupported())
        {
            const double wide2 = largestDifference(fmRunRun(&simd::avx2::fmRunKernel, c), reference);
            const double one2 = largestDifference(fmRunRun(&simd::avx2::fmRunLanes<1>, c), reference);
            std::cout << "  " << c.name << ", AVX2 set: four lanes " << wide2 << ", one lane " << one2 << "\n";
            EXPECT_LT(wide2, 1e-7);
            EXPECT_LT(one2, 1e-7);
        }
#endif
    }
}

namespace {

// The additive kernel's inputs: count partials (phasors on the unit circle,
// each turned by its harmonic's rotation, levels that move by a step).
struct AdditiveState
{
    std::array<double, 64> c {}, s {}, a {}, rc {}, rs {}, step {};
};

AdditiveState additiveInputs(int count)
{
    AdditiveState x;
    for (int n = 0; n < count; ++n)
    {
        const auto i = static_cast<size_t>(n);
        const double start = 0.37 * n + 0.11;
        const double turn = 0.0123 * (n + 1);
        x.c[i] = std::cos(start);
        x.s[i] = std::sin(start);
        x.rc[i] = std::cos(turn);
        x.rs[i] = std::sin(turn);
        x.a[i] = 1.0 / (n + 1);
        x.step[i] = (n % 3 == 0 ? -1e-4 : 2e-4) / (n + 1);
    }
    return x;
}

using AdditiveKernel = void (*)(double*, double*, double*, const double*, const double*, const double*, int, int,
                                double*);

// The sum of 64 samples through the kernel, in pieces of the given sizes.
std::vector<double> additiveRun(AdditiveKernel kernel, int count, std::initializer_list<int> pieces)
{
    AdditiveState x = additiveInputs(count);
    std::vector<double> out;
    for (const int m : pieces)
    {
        std::array<double, 64> sum {};
        kernel(x.c.data(), x.s.data(), x.a.data(), x.rc.data(), x.rs.data(), x.step.data(), count, m, sum.data());
        out.insert(out.end(), sum.begin(), sum.begin() + m);
    }
    return out;
}

// The same sum written out partial by partial.
std::vector<double> additiveReference(int count)
{
    AdditiveState x = additiveInputs(count);
    std::vector<double> out(64, 0.0);
    for (int n = 0; n < count; ++n)
    {
        const auto i = static_cast<size_t>(n);
        double c = x.c[i], s = x.s[i], a = x.a[i];
        for (size_t j = 0; j < out.size(); ++j)
        {
            out[j] += a * s;
            const double next = c * x.rc[i] - s * x.rs[i];
            s = s * x.rc[i] + c * x.rs[i];
            c = next;
            a += x.step[i];
        }
    }
    return out;
}

} // namespace

// The additive engine's kernel against its scalar form: the partials in the
// lanes of a vector (two vectors at a time, one, then one by one for the
// rest) give the same sum to rounding on each kernel set the build carries,
// and the same samples bit for bit in any pieces.
DSPARK_TEST(Synth_additive_kernel_matches_its_scalar_form)
{
    for (const int count : { 3, 13, 64 })
    {
        const auto reference = additiveReference(count);
        const auto whole = additiveRun(&simd::additiveKernel, count, { 64 });
        const auto pieces = additiveRun(&simd::additiveKernel, count, { 1, 7, 16, 40 });
        const double wide = largestDifference(whole, reference);
        const double one = largestDifference(additiveRun(&simd::additiveLanes<1>, count, { 64 }), reference);
        std::cout << "  " << count << " partials: " << simd::kVecWidth<double> << " lanes " << wide
                  << ", one lane " << one << " from the scalar form, pieces "
                  << (pieces == whole ? "identical" : "DIFFERENT") << "\n";
        EXPECT_LT(wide, 1e-12);
        EXPECT_LT(one, 1e-12);
        EXPECT_TRUE(pieces == whole);
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
        if (simd::runtimeDispatchSupported())
        {
            const auto whole2 = additiveRun(&simd::avx2::additiveKernel, count, { 64 });
            const auto pieces2 = additiveRun(&simd::avx2::additiveKernel, count, { 1, 7, 16, 40 });
            const double wide2 = largestDifference(whole2, reference);
            std::cout << "  " << count << " partials, AVX2 set: four lanes " << wide2 << ", pieces "
                      << (pieces2 == whole2 ? "identical" : "DIFFERENT") << "\n";
            EXPECT_LT(wide2, 1e-12);
            EXPECT_TRUE(pieces2 == whole2);
        }
#endif
    }
}

// The modal engine: the modes of a free bar at their ratios, the first one
// on the note and dying away in modal.decay.
DSPARK_TEST(Synth_modal_engine_rings_at_its_modes)
{
    Synth s;
    s.setParameter(P::Engine, choiceOf(synthesizer::Engine::Modal));
    s.setParameter(P::FilterType, 0.0f);
    s.setParameter(P::Env1Attack, 0.0f);
    s.setParameter(P::MasterVolume, 0.0f);
    s.setParameter(P::ModalMaterial, choiceOf(synthesizer::ModalMaterial::Bar));
    s.setParameter(P::ModalDecay, 1000.0f);
    s.setParameter(P::ModalBrightness, 1.0f);   // every mode as long as the first
    s.setParameter(P::ModalStrike, 0.13f);
    s.prepare({ kFs, 256, 2 }, 2);
    const auto x = playNote(s, 57, 48000);
    const double second = 25.0 / (3.0112 * 3.0112), third = 49.0 / (3.0112 * 3.0112);
    const double between = levelAt(x, 440.0, 2400, 16384);
    const double modes[3] = { levelAt(x, 220.0, 2400, 16384), levelAt(x, 220.0 * second, 2400, 16384),
                              levelAt(x, 220.0 * third, 2400, 16384) };
    std::cout << "  modes over the gap between them: " << toDb(modes[0] / between) << " " << toDb(modes[1] / between)
              << " " << toDb(modes[2] / between) << " dB\n";
    for (double mode : modes)
    {
        EXPECT_GT(toDb(mode / between), 30.0);
    }
    EXPECT_LT(std::abs(cents(toneHz(x, 2400, 220.0), 220.0)), 0.1);
    const double fall = toDb(levelAt(x, 220.0, 9600, 8192) / levelAt(x, 220.0, 33600, 8192));
    std::cout << "  first mode: " << fall << " dB in half a second (30 asked)\n";
    EXPECT_NEAR(fall, 30.0, 0.5);
}

// The modal engine's stiff string: its first mode on the note (the
// stiffness raises the modes above it, not the note).
DSPARK_TEST(Synth_modal_string_rings_on_its_note)
{
    Synth s;
    s.setParameter(P::Engine, choiceOf(synthesizer::Engine::Modal));
    s.setParameter(P::FilterType, 0.0f);
    s.setParameter(P::Env1Attack, 0.0f);
    s.setParameter(P::MasterVolume, 0.0f);
    s.setParameter(P::ModalMaterial, choiceOf(synthesizer::ModalMaterial::String));
    s.setParameter(P::ModalDecay, 1000.0f);
    s.setParameter(P::ModalBrightness, 0.5f);
    s.prepare({ kFs, 256, 2 }, 2);
    const auto x = playNote(s, 57, 48000);
    const double off = cents(toneHz(x, 2400, 220.0), 220.0);
    std::cout << "  stiff string's first mode: " << off << " cents from the note\n";
    EXPECT_LT(std::abs(off), 0.02);
}

// The additive engine: partials at 1 / n, the even ones taken out, the
// count kept, and stretched partials where the stiffness puts them.
DSPARK_TEST(Synth_additive_engine_sums_its_partials)
{
    auto additive = [](float partials, float oddEven, float stretch) {
        Synth s;
        s.setParameter(P::Engine, choiceOf(synthesizer::Engine::Additive));
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::MasterVolume, 0.0f);
        s.setParameter(P::AdditivePartials, partials);
        s.setParameter(P::AdditiveTilt, 1.0f);
        s.setParameter(P::AdditiveOddEven, oddEven);
        s.setParameter(P::AdditiveStretch, stretch);
        s.prepare({ kFs, 256, 2 }, 2);
        return playNote(s, 57, 44000);
    };
    auto at220 = [](const std::vector<double>& x, double ratio) { return levelAt(x, 220.0 * ratio, 8000, 16384); };
    {
        const auto x = additive(8.0f, 0.0f, 0.0f);
        double worst = 0.0;
        for (int n = 2; n <= 8; ++n)
            worst = std::max(worst, std::abs(toDb(at220(x, n) / at220(x, 1)) - toDb(1.0 / n)));
        std::cout << "  additive: partials within " << worst << " dB of 1 / n, the ninth at "
                  << toDb(at220(x, 9) / at220(x, 1)) << " dB\n";
        EXPECT_LT(worst, 0.01);
        EXPECT_LT(toDb(at220(x, 9) / at220(x, 1)), -100.0);
        EXPECT_LT(std::abs(cents(toneHz(x, 4000, 220.0), 220.0)), 0.01);
        EXPECT_GT(rms(x, 8000, 24000), 0.05);
    }
    {
        const auto x = additive(8.0f, 1.0f, 0.0f);   // odd partials only
        EXPECT_LT(toDb(at220(x, 2) / at220(x, 1)), -100.0);
        EXPECT_NEAR(toDb(at220(x, 3) / at220(x, 1)), toDb(1.0 / 3.0), 0.01);
    }
    {
        // Full stretch: partial n at n sqrt(1 + 0.004 (n^2 - 1)) times the note.
        const auto x = additive(8.0f, 0.0f, 1.0f);
        const double fourth = 4.0 * std::sqrt(1.0 + 0.004 * 15.0);
        std::cout << "  additive stretch: the fourth partial at " << fourth << " times the note, "
                  << toDb(at220(x, fourth) / at220(x, 4.0)) << " dB over where a harmonic would be\n";
        EXPECT_GT(toDb(at220(x, fourth) / at220(x, 4.0)), 20.0);
        EXPECT_NEAR(toDb(at220(x, fourth) / at220(x, 1)), toDb(0.25), 0.05);
    }
}

// The granular engine plays grains of the note's sample at the note's
// pitch, repeats with its seed, and is silent without a sample.
DSPARK_TEST(Synth_granular_engine_plays_grains_of_the_sample)
{
    std::vector<double> recording(30000);
    for (size_t i = 0; i < recording.size(); ++i)
        recording[i] = 0.5 * std::sin(2.0 * pi<double> * 300.0 * static_cast<double>(i) / 44100.0);
    const double* rec[1] = { recording.data() };
    auto grains = [&](int key, bool withSample) {
        Synth s;
        s.setParameter(P::Engine, choiceOf(synthesizer::Engine::Granular));
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Osc1Level, 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::MasterVolume, 0.0f);
        s.prepare({ kFs, 256, 2 }, 2);
        if (withSample) s.loadSample(AudioBufferView<const double>(rec, 1, 30000), 44100.0, 62);
        return playNote(s, key, 40000);
    };
    const auto root = grains(62, true);
    const auto octave = grains(74, true);
    const double atRoot = toDb(levelAt(root, 300.0, 12000, 16384) / levelAt(root, 450.0, 12000, 16384));
    const double atOctave = toDb(levelAt(octave, 600.0, 12000, 16384) / levelAt(octave, 300.0, 12000, 16384));
    std::cout << "  grains: the sample's tone " << atRoot << " dB over its surroundings at the root, " << atOctave
              << " dB an octave up, rms " << rms(root, 12000, 36000) << "\n";
    EXPECT_GT(atRoot, 20.0);
    EXPECT_GT(atOctave, 20.0);
    EXPECT_GT(rms(root, 12000, 36000), 0.01);
    EXPECT_TRUE(grains(62, true) == root);
    const auto none = grains(62, false);
    EXPECT_EQ(rms(none, 0, none.size()), 0.0);
}

// A bin-centred sine through the driven four-pole ladder. The third
// harmonic is about 30 dB below the fundamental. Sum every bin between
// the harmonics, including the noise from rounding the feedback state.
DSPARK_TEST(Synth_float_ladder_keeps_its_noise_floor_at_four_times_the_rate)
{
    constexpr int n = 65536;
    constexpr int bin = 2053;
    constexpr int start = 24000;
    constexpr int length = n + start;
    const double hz = bin * kFs / n;
    Synthesizer<float> s;
    s.setParameter(P::Env1Attack, 0.0f);
    s.setParameter(P::Env1Decay, 0.0f);
    s.setParameter(P::Env1Sustain, 1.0f);
    s.setParameter(P::AmpVelocity, 0.0f);
    s.setParameter(P::MasterVolume, 0.0f);
    s.setParameter(P::Osc1Level, 0.0f);
    s.setParameter(P::SampleLevel, 1.0f);
    s.setParameter(P::SampleKeyTrack, 0.0f);
    s.setParameter(P::FilterType, choiceOf(synthesizer::FilterType::LadderLp24));
    s.setParameter(P::FilterCutoff, static_cast<float>(3.0 * hz));
    s.setParameter(P::FilterResonance, 0.3f);
    s.setParameter(P::FilterDrive, 4.0f);
    s.setParameter(P::FilterSaturation, 1.0f);
    s.setParameter(P::FilterLadderSelfOscillation, 1.0f);
    s.setParameter(P::Oversampling, 2.0f);
    s.prepare({ kFs, 512, 2 }, 8);
    std::vector<float> sample(length + 2048), l(length), r(length);
    for (size_t i = 0; i < sample.size(); ++i)
        sample[i] = static_cast<float>(0.08857023 * std::sin(twoPi<double> * hz * static_cast<double>(i) / kFs));
    const float* input[] = { sample.data() };
    s.loadSample(AudioBufferView<const float>(input, 1, static_cast<int>(sample.size())), kFs, 60);
    s.noteOn(60, 1.0f, 0);
    for (int i = 0; i < length; i += 512)
    {
        float* output[] = { l.data() + i, r.data() + i };
        s.processBlock(AudioBufferView<float>(output, 2, std::min(512, length - i)));
    }
    std::vector<double> x(l.begin() + start, l.end()), f(n + 2);
    FFTReal<double> fft(n);
    fft.forward(x.data(), f.data());
    double off = 0.0, all = 0.0;
    for (size_t k = 1; static_cast<double>(k) * kFs <= 20000.0 * n; ++k)
    {
        const double power = f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1];
        all += power;
        if (k % bin != 0) off += power;
    }
    const double db = 10.0 * std::log10(std::max(off, 1e-300) / std::max(all, 1e-300));
    std::cout << "  Ladder floor " << db << " dB\n";
    EXPECT_GT(all, 0.0);
    EXPECT_LT(db, -140.0);
}

// Every newer engine, filter and source, with notes on their own channels
// and their bends: the output does not depend on where the blocks begin.
DSPARK_TEST(Synth_newer_engines_filters_and_sources_ignore_the_block_size)
{
    std::vector<double> recording(30000);
    for (size_t i = 0; i < recording.size(); ++i)
        recording[i] = 0.4 * std::sin(2.0 * pi<double> * 300.0 * static_cast<double>(i) / 44100.0);
    const double* rec[1] = { recording.data() };
    using E = synthesizer::Engine;
    using FT = synthesizer::FilterType;
    using MS = synthesizer::ModSource;
    using MD = synthesizer::ModDest;
    struct Case
    {
        const char* name;
        std::function<void(Synth&)> setup;
    };
    const Case cases[] = {
        { "six operators, diode ladder", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Fm6));
            s.setParameter(P::Fm6Algorithm, 3.0f);
            s.setParameter(P::Op2Level, 0.4f);  s.setParameter(P::Op2Ratio, 2.0f);
            s.setParameter(P::Op4Level, 0.8f);  s.setParameter(P::Op5Level, 0.3f);
            s.setParameter(P::Op6Level, 0.5f);  s.setParameter(P::Op6Ratio, 3.0f);
            s.setParameter(P::FmFeedback, 0.6f);
            s.setParameter(P::Unison, 2.0f);
            s.setParameter(P::FilterType, choiceOf(FT::DiodeLp));
            s.setParameter(P::FilterCutoff, 900.0f);
            s.setParameter(P::FilterResonance, 0.8f);
            s.setParameter(P::FilterEnvAmount, 2.0f);
            s.setParameter(P::PitchEnvAmount, 7.0f);
            s.setParameter(P::PitchEnvDecay, 150.0f);
        } },
        { "six operators at FM Rate High, fed back", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Fm6));
            s.setParameter(P::FmRate, 1.0f);
            s.setParameter(P::Fm6Algorithm, 0.0f);
            s.setParameter(P::Op2Level, 0.6f);  s.setParameter(P::Op2Ratio, 3.0f);
            s.setParameter(P::Op4Level, 0.7f);  s.setParameter(P::Op4Ratio, 5.0f);
            s.setParameter(P::Op6Level, 0.5f);  s.setParameter(P::Op6Ratio, 2.0f);
            s.setParameter(P::FmFeedback, 0.8f);
            s.setParameter(P::Lfo1Rate, 5.0f);
            s.setParameter(P::Mod1Source, choiceOf(MS::Lfo1));
            s.setParameter(P::Mod1Destination, choiceOf(MD::Pitch));
            s.setParameter(P::Mod1Amount, 0.3f);
            s.setParameter(P::FilterCutoff, 5000.0f);
        } },
        { "four operators fed back, with vibrato, at 2x", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Fm));
            s.setParameter(P::FmAlgorithm, 0.0f);
            s.setParameter(P::Op2Level, 0.5f);  s.setParameter(P::Op2Ratio, 2.0f);
            s.setParameter(P::Op3Level, 0.4f);  s.setParameter(P::Op3Ratio, 3.0f);
            s.setParameter(P::Op4Level, 0.6f);
            s.setParameter(P::FmFeedback, 0.7f);
            s.setParameter(P::Unison, 2.0f);
            s.setParameter(P::Lfo1Rate, 6.0f);
            s.setParameter(P::Mod1Source, choiceOf(MS::Lfo1));
            s.setParameter(P::Mod1Destination, choiceOf(MD::Pitch));
            s.setParameter(P::Mod1Amount, 0.4f);
            s.setParameter(P::Oversampling, 1.0f);
            s.setParameter(P::FilterCutoff, 5000.0f);
        } },
        { "six operators fed back by one, at 4x", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Fm6));
            s.setParameter(P::Fm6Algorithm, 0.0f);
            s.setParameter(P::Op2Level, 0.6f);  s.setParameter(P::Op2Ratio, 3.0f);
            s.setParameter(P::Op4Level, 0.7f);  s.setParameter(P::Op4Ratio, 5.0f);
            s.setParameter(P::Op5Level, 0.4f);
            s.setParameter(P::Op6Level, 0.5f);  s.setParameter(P::Op6Ratio, 2.0f);
            s.setParameter(P::FmFeedback, 0.5f);
            s.setParameter(P::PitchEnvAmount, -5.0f);
            s.setParameter(P::PitchEnvDecay, 120.0f);
            s.setParameter(P::Oversampling, 2.0f);
            s.setParameter(P::FilterCutoff, 5000.0f);
        } },
        { "string, K35 and a second filter", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::String));
            s.setParameter(P::Glide, 60.0f);
            s.setParameter(P::FilterType, choiceOf(FT::K35Lp));
            s.setParameter(P::FilterCutoff, 3000.0f);
            s.setParameter(P::FilterResonance, 0.5f);
            s.setParameter(P::Filter2Type, 3.0f);
            s.setParameter(P::Filter2Cutoff, 1200.0f);
            s.setParameter(P::Filter2Resonance, 0.4f);
            s.setParameter(P::FilterRouting, 1.0f);
            s.setParameter(P::Mod1Source, choiceOf(MS::NoteBend));
            s.setParameter(P::Mod1Destination, choiceOf(MD::Filter2Cutoff));
            s.setParameter(P::Mod1Amount, 2.0f);
        } },
        { "modal, comb and saturation", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Modal));
            s.setParameter(P::ModalMaterial, 3.0f);
            s.setParameter(P::FilterType, choiceOf(FT::Comb));
            s.setParameter(P::FilterCutoff, 300.0f);
            s.setParameter(P::FilterResonance, 0.7f);
            s.setParameter(P::FilterMorph, 0.3f);
            s.setParameter(P::FilterSaturation, 0.5f);
            s.setParameter(P::Mod1Source, choiceOf(MS::Timbre));
            s.setParameter(P::Mod1Destination, choiceOf(MD::EngineColor));
            s.setParameter(P::Mod1Amount, 0.5f);
        } },
        { "additive, formant and filter FM", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Additive));
            s.setParameter(P::AdditiveStretch, 0.5f);
            s.setParameter(P::AdditiveOddEven, -0.5f);
            s.setParameter(P::FilterType, choiceOf(FT::Formant));
            s.setParameter(P::FilterCutoff, 1200.0f);
            s.setParameter(P::FilterResonance, 0.5f);
            s.setParameter(P::FilterFm, 1.0f);
            s.setParameter(P::FilterFmRatio, 2.0f);
            s.setParameter(P::Lfo3Rate, 3.0f);
            s.setParameter(P::Mod1Source, choiceOf(MS::Lfo3));
            s.setParameter(P::Mod1Destination, choiceOf(MD::FilterMorph));
            s.setParameter(P::Mod1Amount, 0.5f);
            s.setParameter(P::Mod9Source, choiceOf(MS::Lfo4));
            s.setParameter(P::Mod9Destination, choiceOf(MD::EngineColor));
            s.setParameter(P::Mod9Amount, 0.4f);
        } },
        { "granular, SEM, drawn envelope and sequencer", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Granular));
            s.setParameter(P::GrainDensity, 60.0f);
            s.setParameter(P::GrainSpray, 0.4f);
            s.setParameter(P::FilterType, choiceOf(FT::Sem));
            s.setParameter(P::FilterCutoff, 1500.0f);
            s.setParameter(P::FilterResonance, 0.6f);
            s.setParameter(P::FilterMorph, 0.5f);
            s.setParameter(P::Mseg1Loop, 1.0f);
            s.setParameter(P::Mseg1Time1, 30.0f);
            s.setParameter(P::Mseg1Time2, 45.0f);
            s.setParameter(P::Mseg1Curve1, 0.6f);
            s.setParameter(P::Mseg1Curve2, -0.6f);
            s.setParameter(P::Mod1Source, choiceOf(MS::Mseg1));
            s.setParameter(P::Mod1Destination, choiceOf(MD::Cutoff));
            s.setParameter(P::Mod1Amount, 2.0f);
            s.setParameter(P::SeqRate, 25.0f);
            s.setParameter(P::SeqGlide, 0.5f);
            s.setParameter(P::SeqStep1, 0.8f);
            s.setParameter(P::SeqStep3, -0.6f);
            s.setParameter(P::SeqStep6, 0.4f);
            s.setParameter(P::Mod16Source, choiceOf(MS::Sequencer));
            s.setParameter(P::Mod16Destination, choiceOf(MD::Amp));
            s.setParameter(P::Mod16Amount, 0.5f);
        } },
        { "analog, oscillator 2 into 1", [](Synth& s) {
            s.setParameter(P::Unison, 3.0f);
            s.setParameter(P::Drift, 0.5f);
            s.setParameter(P::Osc1Wave, 2.0f);
            s.setParameter(P::Osc2Wave, 1.0f);
            s.setParameter(P::Osc2Level, 0.3f);
            s.setParameter(P::Osc2Semitone, 7.0f);
            s.setParameter(P::Osc3Level, 0.2f);
            s.setParameter(P::OscFm, 1.5f);
            s.setParameter(P::OscRing, 0.5f);
            s.setParameter(P::Mseg2Time1, 60.0f);
            s.setParameter(P::Mod1Source, choiceOf(MS::Mseg2));
            s.setParameter(P::Mod1Destination, choiceOf(MD::OscFm));
            s.setParameter(P::Mod1Amount, 1.0f);
            s.setParameter(P::Mod2Source, choiceOf(MS::Pressure));
            s.setParameter(P::Mod2Destination, choiceOf(MD::RingLevel));
            s.setParameter(P::Mod2Amount, 0.5f);
            s.setParameter(P::FilterCutoff, 4000.0f);
        } },
        { "wavetable, two tables and a moving position", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Wavetable));
            s.setParameter(P::Unison, 3.0f);
            s.setParameter(P::Wt2Level, 0.6f);
            s.setParameter(P::Wt2Position, 0.7f);
            s.setParameter(P::Lfo1Rate, 3.0f);
            s.setParameter(P::Mod1Source, choiceOf(MS::Lfo1));
            s.setParameter(P::Mod1Destination, choiceOf(MD::WtPosition));
            s.setParameter(P::Mod1Amount, 0.4f);
            s.setParameter(P::FilterCutoff, 5000.0f);
        } },
        { "wavetable warps at 2x", [](Synth& s) {
            s.setParameter(P::Engine, choiceOf(E::Wavetable));
            s.setParameter(P::Unison, 2.0f);
            s.setParameter(P::PhaseMode, 1.0f);
            s.setParameter(P::Wt1Warp, 1.0f);
            s.setParameter(P::Wt1WarpAmount, 0.4f);
            s.setParameter(P::Wt2Warp, 4.0f);
            s.setParameter(P::Wt2WarpAmount, 0.6f);
            s.setParameter(P::Wt2Level, 0.5f);
            s.setParameter(P::Wt1Position, 0.3f);
            s.setParameter(P::OscFm, 0.7f);
            s.setParameter(P::OscRing, 0.3f);
            s.setParameter(P::Lfo4Rate, 7.0f);
            s.setParameter(P::Mod1Source, choiceOf(MS::Lfo4));
            s.setParameter(P::Mod1Destination, choiceOf(MD::WtWarp));
            s.setParameter(P::Mod1Amount, 0.4f);
            s.setParameter(P::Oversampling, 1.0f);
            s.setParameter(P::FilterCutoff, 6000.0f);
        } },
    };
    auto events = [](Synth& sy, int pos, int n) {
        static const int times[] = { 100, 2500, 9000, 9001, 15000, 21000 };
        static const int keys[] = { 45, 57, 60, 64, 69, 76 };
        for (int i = 0; i < 6; ++i)
        {
            const int channel = 2 + i % 3;
            at(times[i], pos, n, [&](int o) { sy.noteOnChannel(channel, keys[i], 0.5 + 0.08 * i, o); });
            at(times[i] + 9000, pos, n, [&](int o) { sy.noteOffChannel(channel, keys[i], 0.3, o); });
        }
        at(5000, pos, n, [&](int o) { sy.setNotePitchBend(2, 0.25, o); });
        at(12345, pos, n, [&](int o) { sy.setNotePressure(3, 0.7, o); });
        at(17000, pos, n, [&](int o) { sy.setNoteTimbre(4, 0.6, o); });
        at(19000, pos, n, [&](int o) { sy.setPitchBend(-0.5, o); });
    };
    for (const Case& c : cases)
    {
        std::vector<double> reference;
        bool identical = true;
        for (int block : { 512, 1, 7, 64, 333 })
        {
            Synth s;
            c.setup(s);
            s.prepare({ kFs, 512, 2 }, 6);
            s.loadSample(AudioBufferView<const double>(rec, 1, 30000), 44100.0, 62);
            const auto out = renderStereo(s, 36000, block, events);
            if (reference.empty()) reference = out;
            else identical = identical && out == reference;
        }
        std::cout << "  " << c.name << ": " << (identical ? "identical" : "DIFFERENT") << ", rms "
                  << rms(reference, 0, reference.size()) << "\n";
        EXPECT_TRUE(identical);
        EXPECT_GT(rms(reference, 0, reference.size()), 1e-3);
    }
}

// Every engine through every filter with everything at its end stop, at
// each oversampling: the output stays finite.
DSPARK_TEST(Synth_newer_engines_and_filters_stay_finite_at_their_extremes)
{
    std::vector<double> recording(8000);
    for (size_t i = 0; i < recording.size(); ++i)
        recording[i] = 0.9 * std::sin(2.0 * pi<double> * 500.0 * static_cast<double>(i) / 44100.0);
    const double* rec[1] = { recording.data() };
    static const P levels[6] = { P::Op1Level, P::Op2Level, P::Op3Level, P::Op4Level, P::Op5Level, P::Op6Level };
    bool finite = true;
    double loudest = 0.0;
    for (int engine = 0; engine < 8; ++engine)
        for (int filter = 0; filter < 15; ++filter)
        {
            Synth s;
            s.setParameter(P::Engine, static_cast<float>(engine));
            s.setParameter(P::FilterType, static_cast<float>(filter));
            s.setParameter(P::FilterCutoff, filter % 2 == 0 ? 20.0f : 20000.0f);
            s.setParameter(P::FilterResonance, 1.0f);
            s.setParameter(P::FilterDrive, 10.0f);
            s.setParameter(P::FilterMorph, 1.0f);
            s.setParameter(P::FilterSaturation, 1.0f);
            s.setParameter(P::FilterFm, 4.0f);
            s.setParameter(P::FilterFmRatio, 16.0f);
            s.setParameter(P::FilterRouting, static_cast<float>(filter % 2));
            s.setParameter(P::Filter2Type, static_cast<float>(1 + filter % 4));
            s.setParameter(P::Filter2Cutoff, engine % 2 == 0 ? 20.0f : 20000.0f);
            s.setParameter(P::Filter2Resonance, 1.0f);
            s.setParameter(P::Osc2Level, 1.0f);
            s.setParameter(P::Osc3Level, 1.0f);
            s.setParameter(P::NoiseLevel, 1.0f);
            s.setParameter(P::SampleLevel, 1.0f);
            s.setParameter(P::OscFm, 4.0f);
            s.setParameter(P::OscRing, 1.0f);
            s.setParameter(P::Wt2Level, 1.0f);
            s.setParameter(P::Wt1Warp, static_cast<float>(1 + filter % 6));
            s.setParameter(P::Wt1WarpAmount, 1.0f);
            s.setParameter(P::Wt2Warp, static_cast<float>(1 + (filter + 3) % 6));
            s.setParameter(P::Wt2WarpAmount, 1.0f);
            s.setParameter(P::FmFeedback, 1.0f);
            s.setParameter(P::FmRate, static_cast<float>(filter % 2));
            s.setParameter(P::Fm6Algorithm, static_cast<float>((5 * engine + filter) % 32));
            for (P level : levels) s.setParameter(level, 1.0f);
            s.setParameter(P::PitchEnvAmount, 48.0f);
            s.setParameter(P::MpeBendRange, 96.0f);
            s.setParameter(P::StringDamping, filter % 2 == 0 ? 0.0f : 1.0f);
            s.setParameter(P::StringDecay, 20000.0f);
            s.setParameter(P::ModalDecay, 20000.0f);
            s.setParameter(P::ModalMaterial, static_cast<float>(filter % 4));
            s.setParameter(P::AdditivePartials, 64.0f);
            s.setParameter(P::AdditiveStretch, 1.0f);
            s.setParameter(P::GrainDensity, 200.0f);
            s.setParameter(P::GrainSize, 500.0f);
            s.setParameter(P::GrainSpray, 1.0f);
            s.setParameter(P::Oversampling, static_cast<float>((engine + filter) % 3));
            s.prepare({ kFs, 128, 2 }, 4);
            s.loadSample(AudioBufferView<const double>(rec, 1, 8000), 44100.0, 60);
            const auto x = renderStereo(s, 6000, 128, [](Synth& sy, int pos, int n) {
                at(0, pos, n, [&](int o) {
                    sy.noteOnChannel(1, 0, 1.0, o);
                    sy.noteOnChannel(2, 64, 1.0, o);
                    sy.noteOnChannel(3, 127, 1.0, o);
                    sy.setNotePitchBend(2, 1.0, o);
                    sy.setNotePitchBend(3, -1.0, o);
                    sy.setNotePressure(2, 1.0, o);
                    sy.setNoteTimbre(3, 1.0, o);
                });
                at(3000, pos, n, [&](int o) { sy.noteOffChannel(2, 64, 1.0, o); });
            });
            for (double v : x)
            {
                finite = finite && std::isfinite(v);
                loudest = std::max(loudest, std::abs(v));
            }
        }
    std::cout << "  loudest sample at the end stops " << loudest << "\n";
    EXPECT_TRUE(finite);
    EXPECT_LT(loudest, 1.0e6);
}

// The voices' filters run interleaved, several in flight at a time (two, or
// four for the models and the cores that gain from it), each voice with its
// own arithmetic: a chord is the sum of its notes played alone, to the
// rounding of the master gain, for every filter model, with and without the
// second filter, with voices that start and end at different times.
DSPARK_TEST(Synth_voices_filtered_together_equal_the_voices_alone)
{
    static const int keys[7] = { 40, 47, 52, 55, 59, 64, 67 };
    static const int starts[7] = { 0, 0, 0, 0, 300, 1700, 1701 };
    static const int stops[7] = { 5200, 2100, 3900, 2101, 4700, 5000, 2600 };
    double worst = 0.0;
    for (int filter = 1; filter <= 14; ++filter)
        for (int second = 0; second < 2; ++second)
        {
            const auto render = [&](int only) {
                Synth s;
                s.setParameter(P::Drift, 0.0f);
                s.setParameter(P::FilterType, static_cast<float>(filter));
                s.setParameter(P::FilterCutoff, 1500.0f);
                s.setParameter(P::FilterResonance, 0.5f);
                s.setParameter(P::FilterEnvAmount, 2.0f);
                s.setParameter(P::Filter2Type, second != 0 ? 2.0f : 0.0f);
                s.setParameter(P::Filter2Cutoff, 900.0f);
                s.setParameter(P::Env1Release, 20.0f);
                s.prepare({ kFs, 512, 2 }, 16);
                return renderStereo(s, 7000, 512, [&](Synth& sy, int pos, int n) {
                    for (int i = 0; i < 7; ++i)
                    {
                        if (only >= 0 && i != only) continue;
                        at(starts[i], pos, n, [&](int o) { sy.noteOn(keys[i], 0.7, o); });
                        at(stops[i], pos, n, [&](int o) { sy.noteOff(keys[i], 0.3, o); });
                    }
                });
            };
            const auto together = render(-1);
            std::vector<double> sum(together.size(), 0.0);
            for (int i = 0; i < 7; ++i)
            {
                const auto alone = render(i);
                for (size_t k = 0; k < sum.size(); ++k) sum[k] += alone[k];
            }
            double peak = 0.0, apart = 0.0;
            for (size_t k = 0; k < sum.size(); ++k)
            {
                peak = std::max(peak, std::abs(together[k]));
                apart = std::max(apart, std::abs(together[k] - sum[k]));
            }
            EXPECT_GT(peak, 1e-3);
            worst = std::max(worst, apart / std::max(peak, 1e-30));
        }
    std::cout << "  seven voices against each alone, every filter model, with and without the second: worst "
              << worst << " of the peak\n";
    EXPECT_LT(worst, 1e-12);
}

// A voice ending inside a block can leave its partner to finish the
// block alone. The remainder and the pair must round the two filters
// alike, also when a stolen voice leaves partway through its fade.
DSPARK_TEST(Synth_voice_pairs_keep_both_filters_independent_of_block_size)
{
    for (int type = 5; type <= 8; ++type)
        for (int routing = 0; routing <= 1; ++routing)
        {
            Synthesizer<float> s;
            s.setParameter(P::Polyphony, 3.0f);
            s.setParameter(P::FilterType, static_cast<float>(type));
            s.setParameter(P::FilterCutoff, 4700.0f);
            s.setParameter(P::FilterResonance, 0.4f);
            s.setParameter(P::Filter2Type, 2.0f);
            s.setParameter(P::Filter2Cutoff, 900.0f);
            s.setParameter(P::FilterRouting, static_cast<float>(routing));
            s.setParameter(P::Env1Attack, 0.0f);
            s.setParameter(P::Env1Release, 2.0f);
            s.prepare({ 44100.0, 128, 2 }, 4);
            const auto render = [&](int block) {
                s.reset();
                return tunedRender<float>(s, 2304, block, [](auto& syn, int pos, int n) {
                    at(3, pos, n, [&](int o) { syn.noteOn(59, 0.7f, o); });
                    at(127, pos, n, [&](int o) { syn.noteOn(68, 0.82f, o); });
                    at(509, pos, n, [&](int o) { syn.noteOff(68, 0.0f, o); });
                    at(699, pos, n, [&](int o) { syn.noteOn(71, 0.67f, o); });
                    at(707, pos, n, [&](int o) { syn.noteOn(46, 1.0f, o); });
                    at(718, pos, n, [&](int o) { syn.noteOn(72, 0.5f, o); });
                    at(997, pos, n, [&](int o) { syn.noteOff(46, 0.3f, o); });
                    at(1379, pos, n, [&](int o) { syn.allNotesOff(o); });
                });
            };
            const auto reference = render(512);
            EXPECT_GT(rms(reference, 200, 1000), 1e-4);
            EXPECT_TRUE(render(1) == reference);
            EXPECT_TRUE(render(7) == reference);
        }
}

// Two notes with identical phases and controls on distinct channels
// must give the sum of two independent copies of the single-voice path.
DSPARK_TEST(Synth_fixed_filter_pair_matches_separate_voices)
{
    using F = synthesizer::FilterType;
    for (auto filter : { F::SvfLp, F::SvfHp, F::SvfBp, F::SvfNotch })
    {
        Synthesizer<float> s;
        s.setParameter(P::FilterType, choiceOf(filter));
        s.setParameter(P::FilterCutoff, 1700.0f);
        s.setParameter(P::FilterResonance, 0.62f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::Env1Decay, 0.0f);
        s.setParameter(P::Env1Sustain, 1.0f);
        s.prepare({ kFs, 256, 2 }, 2);
        const auto play = [&](bool pair) {
            s.reset();
            return tunedRender<float>(s, 2059, 127, [pair](auto& syn, int pos, int) {
                if (pos != 0) return;
                syn.noteOnChannel(2, 61, 0.4f);
                if (pair) syn.noteOnChannel(3, 61, 0.4f);
            });
        };
        auto single = play(false);
        EXPECT_GT(rms(single, 512, 2048), 1e-6);
        for (auto& sample : single) sample *= 2.0;
        EXPECT_TRUE(play(true) == single);
    }
}

// Exercise the mono decimator and the paired filters on a held chord.
// One voice ends during another's bend. The block size changes which
// samples hit the ends of the vector and which voices finish alone.
DSPARK_TEST(Synth_held_sources_and_paired_filters_are_block_independent)
{
    using E = synthesizer::Engine;
    using F = synthesizer::FilterType;
    for (auto engine : { E::Fm6, E::String, E::Analog })
        for (auto filter : { F::SvfBp, F::LadderLp24 })
            for (float os : { 0.0f, 1.0f, 2.0f })
            {
                Synthesizer<float> s;
                s.setParameter(P::Engine, choiceOf(engine));
                s.setParameter(P::Oversampling, os);
                s.setParameter(P::FilterType, choiceOf(filter));
                s.setParameter(P::FilterResonance, 0.55f);
                s.setParameter(P::FilterDrive, 2.0f);
                s.setParameter(P::Env1Attack, 0.0f);
                s.setParameter(P::Env1Decay, 0.0f);
                s.setParameter(P::Env1Sustain, 1.0f);
                s.setParameter(P::Env1Release, 3.0f);
                if (engine == E::Analog)
                {
                    // The delayed release leaves a single voice. The
                    // filter follows the bend out of a held interval.
                    s.setParameter(P::FilterKeyTrack, 1.0f);
                    s.setParameter(P::Osc1Wave, 0.0f);
                    s.setParameter(P::Osc2Wave, 0.0f);
                    s.setParameter(P::OscFm, 2.0f);
                }
                s.setParameter(P::Fm6Algorithm, 0.0f);
                s.setParameter(P::FmFeedback, 0.3f);
                for (int k = 0; k < 6; ++k)
                {
                    s.setParameter(kOpAttacks[k], 0.0f);
                    s.setParameter(kOpSustains[k], 1.0f);
                    s.setParameter(kOpRatios[k], 1.0f);
                    s.setParameter(kOpLevels[k], 0.5f);
                }
                s.prepare({ kFs, 256, 2 }, 4);
                const auto play = [&](int block) {
                    s.reset();
                    return tunedRender<float>(s, 3584, block, [](auto& syn, int pos, int n) {
                        at(0, pos, n, [&](int o) { syn.noteOn(48, 0.8f, o); syn.noteOn(60, 0.6f, o); });
                        at(1519, pos, n, [&](int o) { syn.setPitchBend(0.7f, o); });
                        at(1543, pos, n, [&](int o) { syn.noteOff(48, 0.0f, o); });
                        at(2095, pos, n, [&](int o) { syn.setPitchBend(0.0f, o); });
                    });
                };
                const auto reference = play(256);
                EXPECT_GT(rms(reference, 200, 1500), 1e-6);
                EXPECT_TRUE(play(7) == reference);
                EXPECT_TRUE(play(1) == reference);
            }
}

// Check the sine at both sides of each wrap, including a continuous
// reversal of the increment and the next phase after a short block.
DSPARK_TEST(Synth_sine_matches_the_full_phase_reduction_in_either_direction)
{
    using Z = detail::ThroughZeroOscillator<double>;
    Z osc;
    constexpr size_t n = 1024;
    std::array<double, n> inc {}, whole {}, split {};
    for (size_t j = 0; j < n; ++j)
        inc[j] = 0.45 * std::cos(twoPi<double> * static_cast<double>(j) / 103.0);
    for (double phase : { 0.0, 0.5, 0.9999999999999999 })
    {
        osc.start(Z::Wave::Sine, phase, inc[0], 0.5);
        osc.run<Z::Wave::Sine>(whole.data(), static_cast<int>(n), inc.data(), nullptr);
        const double next = osc.nextPhase(-0.45);
        osc.start(Z::Wave::Sine, phase, inc[0], 0.5);
        for (size_t j = 0; j < n; ++j)
        {
            osc.run<Z::Wave::Sine>(split.data() + j, 1, inc.data() + j, nullptr);
            const double turn = static_cast<double>(j) / n;
            EXPECT_TRUE(detail::sineOfTurn(turn) == fastSin(turn * twoPi<double>));
        }
        EXPECT_TRUE(whole == split);
        EXPECT_TRUE(next == osc.nextPhase(-0.45));
    }
}

// A silent oscillator keeps its phase. Changing its pitch, waveform and
// sync while it is off must not leave audible history when it comes in.
DSPARK_TEST(Synth_secondary_oscillators_restart_with_the_current_settings)
{
    for (bool third : { false, true })
    {
        const auto level = third ? P::Osc3Level : P::Osc2Level;
        const auto wave = third ? P::Osc3Wave : P::Osc2Wave;
        const auto pitch = third ? P::Osc3Semitone : P::Osc2Semitone;
        const auto sync = third ? P::Osc3Sync : P::Osc2Sync;
        const auto play = [&](bool change) {
            Synth s;
            s.setParameter(P::FilterType, 0.0f);
            s.setParameter(P::Osc1Level, 0.0f);
            s.setParameter(level, 0.0f);
            s.setParameter(wave, 1.0f);
            s.setParameter(pitch, 5.0f);
            s.setParameter(P::Env1Attack, 0.0f);
            s.prepare({ kFs, 128, 2 }, 2);
            return left(renderStereo(s, 8192, 128, [&](Synth& player, int pos, int) {
                if (pos == 0) player.noteOn(62, 0.8);
                if (change && pos == 512)
                {
                    player.setParameter(wave, 3.0f);
                    player.setParameter(pitch, -7.0f);
                    player.setParameter(sync, 1.0f);
                }
                if (change && pos == 2048)
                {
                    player.setParameter(wave, 1.0f);
                    player.setParameter(pitch, 5.0f);
                    player.setParameter(sync, 0.0f);
                }
                if (pos == 4096) player.setParameter(level, 0.75f);
            }));
        };
        const auto reference = play(false);
        EXPECT_LT(rms(reference, 0, 4096), 1e-12);
        EXPECT_GT(rms(reference, 6144, 8192), 1e-3);
        EXPECT_TRUE(play(true) == reference);
    }
}

// An extra sample layer can be stereo even when the engine is mono.
// Opposite samples cancel in the mid channel, leaving just the engine.
DSPARK_TEST(Synth_modes_and_partials_stay_centred_under_a_stereo_layer)
{
    const auto x = sineTable(440.0, 4096);
    auto y = x;
    for (auto& sample : y) sample = -sample;
    const double* both[] = { x.data(), y.data() };
    SampleZoneSpec<double> zone;
    zone.audio = AudioBufferView<const double>(both, 2, 4096);
    zone.sampleRate = kFs;
    zone.rootKey = 69;
    for (const auto engine : { synthesizer::Engine::Modal, synthesizer::Engine::Additive })
    {
        Synth s;
        s.setParameter(P::Engine, choiceOf(engine));
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::SampleLevel, 0.5f);
        s.prepare({ kFs, 256, 2 }, 2);
        const auto note = [](Synth& player, int pos, int) {
            if (pos == 0) player.noteOn(69, 0.9, 3);
        };
        const auto dry = renderStereo(s, 3072, 256, note);
        s.reset();
        EXPECT_TRUE(s.setSampleZones(std::span<const SampleZoneSpec<double>>(&zone, 1)));
        const auto layered = renderStereo(s, 3072, 73, note);
        double error = 0.0, side = 0.0;
        for (size_t i = 0; i < dry.size(); i += 2)
        {
            error = std::max(error, std::abs(0.5 * (layered[i] + layered[i + 1]) - dry[i]));
            side = std::max(side, std::abs(layered[i] - layered[i + 1]));
        }
        EXPECT_GT(rms(dry, 256, dry.size()), 1e-4);
        EXPECT_GT(side, 1e-3);
        EXPECT_LT(error, 1e-12);
    }
}

// Short blocks interrupt a held pitch as well as a bend. Every unison
// copy must start the next block at the phase it reached independently.
DSPARK_TEST(Synth_phases_survive_block_edges_on_held_and_bent_notes)
{
    using E = synthesizer::Engine;
    for (const auto engine : { E::Wavetable, E::Fm, E::Fm6 })
    {
        Synth s;
        s.setParameter(P::Engine, choiceOf(engine));
        s.setParameter(P::FilterType, 0.0f);
        s.setParameter(P::Env1Attack, 0.0f);
        s.setParameter(P::Unison, 3.0f);
        s.setParameter(P::UnisonDetune, 17.0f);
        s.setParameter(P::Wt2Level, 0.4f);
        s.setParameter(P::FmRate, 1.0f);
        s.setParameter(P::FmFeedback, 0.7f);
        s.setParameter(P::Op2Level, 0.6f);
        s.setParameter(P::Op4Level, 0.45f);
        s.setParameter(P::Op6Level, 0.35f);
        s.prepare({ 44100.0, 256, 2 }, 2);
        const auto play = [&](int block) {
            s.reset();
            return renderStereo(s, 3072, block, [](Synth& player, int pos, int n) {
                at(5, pos, n, [&](int o) { player.noteOn(63, 0.8, o); });
                at(739, pos, n, [&](int o) { player.setPitchBend(0.7, o); });
                at(1713, pos, n, [&](int o) { player.setPitchBend(0.0, o); });
            });
        };
        const auto reference = play(256);
        EXPECT_GT(rms(reference, 512, reference.size()), 1e-4);
        EXPECT_TRUE(play(7) == reference);
        EXPECT_TRUE(play(1) == reference);
    }
}

// A silent stereo layer sends the same FM voice through the general
// operator graph and both decimators. Check the held interval, leaving
// it during a pitch bend and picking up the feedback history again.
DSPARK_TEST(Synth_held_fm_voice_follows_the_full_graph_across_turns_and_bends)
{
    std::array<double, 128> silence {};
    const double* both[] = { silence.data(), silence.data() };
    SampleZoneSpec<double> zone;
    zone.audio = AudioBufferView<const double>(both, 2, 128);
    zone.sampleRate = kFs;
    zone.rootKey = 60;
    constexpr int keys[] = { 48, 62, 71 };
    for (bool pair : { true, false })
        for (int key : keys)
        {
            Synth s;
            heldFmVoice(s, synthesizer::Engine::Fm6, 0, 0);
            s.setParameter(P::SampleLevel, 0.0f);
            s.setParameter(P::Fm6Algorithm, 0.0f);
            s.setParameter(P::FmFeedback, pair ? 0.0f : 0.3f);
            for (int k = 0; k < 6; ++k)
            {
                s.setParameter(kOpRatios[k], 1.0f);
                s.setParameter(kOpLevels[k], pair ? (k == 0 ? 1.0f : k == 1 ? 0.2f : 0.0f) : 0.5f);
            }
            s.prepare({ kFs, 256, 2 }, 2);
            const auto play = [&](int block) {
                s.reset();
                return renderStereo(s, 8192, block, [key](Synth& player, int pos, int n) {
                    at(3, pos, n, [&](int o) { player.noteOn(key, 0.8, o); });
                    at(3293, pos, n, [&](int o) { player.setPitchBend(0.8, o); });
                    at(5117, pos, n, [&](int o) { player.setPitchBend(0.0, o); });
                    at(7509, pos, n, [&](int o) { player.noteOff(key, 0.0, o); });
                });
            };
            const auto held = play(256);
            EXPECT_GT(rms(held, 1000, 6000), 1e-3);
            EXPECT_TRUE(held == play(7));
            s.reset();
            EXPECT_TRUE(s.setSampleZones(std::span<const SampleZoneSpec<double>>(&zone, 1)));
            const double error = largestDifference(held, play(137));
            std::cout << "  held phase, " << (pair ? 2 : 6) << " operators, key " << key << ", error " << error << '\n';
            EXPECT_LT(error, 1e-8);
        }
}

// A High FM voice renders 32 samples at a time. Compare all six rows,
// the feedback history's contribution and the sum of the carriers.
DSPARK_TEST(Synth_high_fm_voice_stretch_matches_the_general_kernel)
{
    constexpr int count = 32;
    constexpr int width = simd::kVecWidth<double>;
    for (double depth : { 0.0, kFmKernelDepth })
    {
        const auto voice = fmKernelRun(&simd::fmStretchKernel, depth, count);
        const auto general = fmKernelRun(&simd::fmStretchLanes<width>, depth, count);
        const auto scalar = fmKernelRun(&simd::fmStretchLanes<1>, depth, count);
        EXPECT_TRUE(voice == general);
        EXPECT_LT(largestDifference(voice, scalar), 1e-9);
    }

    // Exercise the mean carrier at zero and at the upper frequency
    // limit, including a half-turn crossing. Check it against a direct
    // sine using the actual modulator rows, independently of their error.
    const auto fed = fmKernelFed();
    for (double step : { 0.0, 0.0001, 0.499 / count })
    {
        detail::FmStretch s;
        s.count = count;
        s.ops = 6;
        s.live = 63;
        s.carriers = 5;
        s.index = 2.0;
        s.before = fed.data();
        s.last = fed.data() + count;
        for (int k = 0; k < 6; ++k)
        {
            s.modulators[k] = static_cast<unsigned char>(k == 1 ? 0 : (2 << k));
            s.amp[k] = 1.0;
        }
        s.step[5] = 0.49 / count;
        s.phase[2] = 0.498;
        s.step[2] = step;
        s.paths[0] = { 2, 3, 4, 4.0 * pi<double>, 0.25 };
        s.pathCount = 1;
        double rows[8 * count] {};
        double* const heard = rows + 7 * count;
        detail::fmStretch(s, rows, heard);
        const double* const driver = rows + 4 * count;
        double maxWeight = 0.0;
        for (int i = 0; i < count; ++i)
        {
            double change;
            if (i == 0 || i == count - 1)
            {
                const int dir = i == 0 ? 1 : -1;
                const double a = driver[i + dir] - driver[i];
                const double b = driver[i + 2 * dir] - driver[i + dir];
                change = dir * (3.0 * a - b);
            }
            else change = driver[i + 1] - driver[i - 1];
            const double slope = 4.0 * pi<double> * pi<double> * std::abs(change);
            const double w = std::clamp(slope - 2.0, 0.0, 1.0);
            maxWeight = std::max(maxWeight, w);
            const double mean = 0.25 * std::sin(twoPi<double> * (s.phase[2] + i * step));
            const double carrier = rows[2 * count + i];
            const double direct = rows[i] + carrier + w * (mean - carrier);
            EXPECT_LT(std::abs(heard[i] - direct), 1e-9);
        }
        EXPECT_GT(maxWeight, 0.9);
    }
}
