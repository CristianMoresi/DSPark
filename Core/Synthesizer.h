// DSPark - Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi - MIT License

#pragma once

/**
 * @file Synthesizer.h
 * @brief Polyphonic synthesizer: analog-style, FM, wavetable, string, modal,
 *        additive and granular engines, a sample source, two filters per
 *        voice, envelopes, LFOs, drawn envelopes, a step sequencer and a
 *        modulation matrix, with per-note expression, tuning tables,
 *        sample-accurate events and block-size invariant output.
 *
 * One voice plays one note. Its sources are summed, filtered and amplified:
 *
 * - **Engines** (parameter `engine`, latched per note): Analog - three
 *   band-limited oscillators (Oscillator: sine, triangle, saw, pulse with
 *   width modulation, hard sync to the voice pitch; `osc.triangleShape`
 *   picks the triangle of these and of the sub-oscillator: the analog-style
 *   curve, the default, or straight segments); oscillator 2 can move the
 *   frequency of oscillator 1 through zero (`osc.fm`, in units of
 *   oscillator 1's own frequency) and multiply it (`osc.ring`). FM - four
 *   sine operators in the eight classic four-operator algorithms, feedback
 *   on operator 4, an ADSR per operator. FM 6 - six operators in the
 *   thirty-two classic six-operator algorithms (`fm6.algorithm`), the
 *   feedback where each algorithm has it. Wavetable - two oscillators
 *   morphing across a WavetableBank (four built-in banks or a user bank),
 *   each with a warp of its phase (`wt1.warp`, `wt2.warp`: bend, squeeze,
 *   sync, soft sync, phase distortion, formant); table 2 can push the phase
 *   of table 1 (`osc.fm`, in cycles) and multiply it (`osc.ring`). String -
 *   a plucked string: a delay line read through a cubic and a damping
 *   filter whose own delay is taken off the line, so the note is in tune
 *   whatever the damping; `string.decay` is the time the fundamental takes
 *   to fall 60 dB, as far as the damping allows: the loop never gains, so
 *   where the damping alone loses more, the note dies in the damping's own
 *   time, about eight times shorter an octave up, as a real string's high
 *   notes do (at the default damping, 0.3, 2.7 s at key 79 and 0.56 s at
 *   key 88, whatever longer `string.decay` asks). The damping and the
 *   pluck's brightness are one-poles defined at 48 kHz and kept to the same
 *   time constant at every rate.
 *   Modal - sixteen resonators on the modes of a string, a bar, a membrane
 *   or a bell (`modal.material`), struck at `modal.strike`. Additive - up
 *   to 64 partials summed one by one, with a tilt, an odd/even balance and
 *   the stretch of a stiff string; a partial fades out before it reaches
 *   the Nyquist frequency. Granular - grains of the note's sample zone
 *   under a raised cosine (`grain.size`, `grain.density`, `grain.position`,
 *   `grain.spray`); without a zone for the note it is silent. The Engine
 *   Color destination of the matrix moves the timbre of the string, modal
 *   and additive engines.
 * - **Sources common to every engine**: a sub-oscillator one or two octaves
 *   down, white noise, and a sample source that plays the first loaded zone
 *   answering the key and velocity, through the same band-limited reader as
 *   Sampler (SampleZoneSpec zones: one recording over the keyboard, a
 *   multisample, velocity layers, loops).
 * - **Unison**: 1..8 copies of the engine's oscillators (and of the sample
 *   source) per note, detuned symmetrically and spread across the stereo
 *   field, normalised by 1/sqrt(count). The default `voice.phase` mode
 *   (Random Unison) gives each oscillator an independent starting phase
 *   when a note uses more than one copy. A single copy starts at zero.
 *   Reset starts every copy at zero and Random varies even a single copy.
 * - **Filter per voice**: ladder (LP24, LP12, BP12, HP24). By default
 *   `filter.ladderSelfOscillation` takes the loop gain to 1.1 times the
 *   boundary at resonance 1. From resonance 0.91 the ladder sustains a tone
 *   at the cutoff once excited. Feedback saturation sets its level. When
 *   disabled, resonance 1 puts the loop on its boundary (k = 4) and the
 *   excitation sets the level. Other filters include state
 *   variable (LP, HP, BP at unit peak gain, notch; Q 0.5..50), a diode
 *   ladder and a K35 low-pass and high-pass (each self-oscillates at the
 *   cutoff at resonance 1, at a bounded level), a two-pole filter of gentle
 *   resonance that `filter.morph` takes from low-pass through a notch to
 *   high-pass, a comb (the cutoff is its pitch whatever the damping, the
 *   resonance its feedback, `filter.morph` its damping, defined as the
 *   string's) and a formant filter (three band-passes on
 *   the vowels A E I O U along `filter.morph`; the cutoff shifts them, 1000
 *   Hz leaving them in place). All with key tracking, an envelope amount in
 *   octaves scaled by velocity, and the cutoff interpolated every sample;
 *   the ladder and the state-variable filters run on the shared
 *   zero-delay-feedback kernels (detail/LadderZdf.h, detail/TptSvf.h).
 *   `filter.fm` moves the cutoff at audio rate (a sine at `filter.fmRatio`
 *   times the note's frequency, the depth in octaves), `filter.saturation`
 *   drives the sources into a saturator ahead of the filter, and a second
 *   state-variable filter (`filter2.type`) follows the first or runs beside
 *   it (`filter.routing`).
 * - **Modulation**: envelope 1 drives the amplifier, envelope 2 the filter
 *   (filter.envAmount), envelope 3 is free; a pitch envelope
 *   (`pitchEnv.amount` semitones, rising in its attack and falling back to
 *   the note in its decay); four LFOs (Lfo: seven shapes, Hz or tempo
 *   divisions, delay, fade-in, free-running or restarted per note); two
 *   drawn envelopes of up to eight points (`mseg1`, `mseg2`), each point
 *   reached in its time with its curve, with a loop between two points
 *   while the key is held; a step sequencer of up to sixteen steps per
 *   voice (`seq`), paced in Hz or tempo divisions, with glide;
 *   a sixteen-slot matrix (source x via x amount -> destination; amounts are
 *   in the destination's unit: semitones for pitch, octaves for cutoff and
 *   LFO rate, linear units for levels, width, position, resonance, pan and
 *   the amplifier's gain factor).
 * - **Voices**: polyphonic, mono or legato; constant-time glide; Sampler's
 *   stealing policy (the oldest released voice, else the quietest, else the
 *   oldest) with a 3 ms fade in a spare voice, one spare per voice, so that
 *   replacing the whole polyphony at one sample does not click; a mono move
 *   that retriggers or changes sample zone restarts the sample source through
 *   the same fade; sustain pedal; analog drift (AnalogRandom) of pitch and
 *   cutoff.
 * - **Expression and tuning**: a note started with noteOnChannel() takes
 *   the pitch bend, the pressure and the timbre of its channel alone
 *   (setNotePitchBend() scaled by `mpe.bendRange`, setNotePressure(),
 *   setNoteTimbre(): the member channels of MIDI polyphonic expression);
 *   pressure and timbre are matrix sources. setTuning() retunes the
 *   keyboard from a synthesizer::Tuning, which reads Scala scale and
 *   keyboard mapping text.
 *
 * Timing and determinism: events carry a sample offset into the next block
 * and apply at that sample. Modulation is evaluated every kControlPeriod
 * samples on a grid anchored at each note's start and interpolated linearly
 * every sample, so pitch, levels and cutoff never step; parameter changes
 * are also smoothed per voice (10 ms). Every value a voice computes is a
 * function of the events, the parameters and the seed, never of where a
 * block boundary falls: the same event stream renders bit-identically with
 * any block size. Randomness (per-note values, random start phases, drift,
 * noise, random LFO shapes) derives from `voice.seed` and the note count
 * since reset().
 *
 * Oversampling (parameter `quality.oversampling`): the voices render at 2x
 * or 4x and are decimated by Oversampling's Maximum preset (~-100 dB
 * stopband) through its decimation-only path. It suppresses the aliasing of
 * the ladder's saturation and of the hard-synced sine at high pitch.
 * The voices start their content a fraction of a sample later so the
 * reported latency (getLatency()) is an integer: 64 samples at 2x and 68 at
 * 4x. Changing the factor stops the sounding voices.
 *
 * The FM engines, the string engine and the comb filter run at a rate of
 * their own whatever the factor: kEngineRate (176.4 kHz) or more, the
 * power of two times the voices' rate that reaches it, up to four times
 * the base rate (4x at 44.1 and 48 kHz without oversampling, 2x with 2x,
 * none at 4x or from 176.4 kHz up). Each voice brings them down through
 * elliptic half-bands of its own (Oversampling's polyphase IIR mode at the
 * Maximum preset, the band fitted to 20 kHz), which delay them a few
 * samples against the voice's other sources. So an FM sideband, a string's
 * loop and the comb's pitch, damping and brightness are those of the same
 * rate at every factor, and FM at 1x folds back no more than at 4x.
 *
 * `fm.rate` High runs both FM engines at 32 times the standard rate
 * (6.14 MHz at 48 kHz) at every oversampling factor. The feedback spans
 * the same interval in time at both rates. High integrates it with
 * Simpson's rule. On a steep modulation chain, the carrier approaches
 * its mean over the modulator's phase as the phase excursion approaches
 * a full turn per high-rate sample. The modulation paths keep the full
 * signal. High comes down by eight through a compensated moving-average
 * filter, then by four through elliptic decimators.
 *
 * A voice takes the setting when it starts. In the six-operator C5
 * example in the cookbook, full levels and full feedback leave the
 * power between harmonics 42 dB below the note at High and 7 dB below
 * it at Standard. High still has residual aliasing at large indices.
 * Memory: prepare() reserves, besides the voices and their sample readers,
 * three delay lines per voice for the string engine and the comb filter,
 * each the power of two that holds four times the sample rate over 27.5 Hz
 * (8192 samples at 48 kHz), per voice two engine decimators and two comb
 * round trips (one each for 1x and 2x, where they are needed), a
 * fourfold decimator per distinct engine rate for FM Rate High and,
 * per unison copy, the last 64 feedback samples and the carrier filter's
 * history. The voices share a stereo block for FM Rate High.
 * Output: stereo on the first two channels of the view (a single channel
 * receives the mean); further channels are silent. No limiting is applied:
 * the voices are added as they are, so leave headroom for chords. At the
 * default master.volume of -12 dB a full-scale saw at velocity 1 plays at
 * -12 dB (-16.8 dBFS RMS); its edges, band-limited by a minimum-phase
 * kernel, ring past full scale, so its peaks reach about -9.4 dBFS.
 *
 * Threading:
 * - prepare(): setup thread (allocates; not concurrent with anything else).
 * - setParameter() / setTempo() / setTuning() / clearTuning(): any thread,
 *   lock free (relaxed atomics; the parameters are read at the start of
 *   every block, the tuning by each note as it starts).
 * - setSampleZones() / loadSample() / clearSampleZones() /
 *   loadUserWavetable(): control thread, one at a time. They build the new
 *   content off the audio thread and hand it over through a lock-free
 *   exchange, as Sampler does: the audio thread adopts it at a block start
 *   once no voice reads the previous one and hands that back to be freed by
 *   the next control call (or the destructor).
 * - getState() / setState(): setup or UI thread (allocate).
 * - noteOn() ... allNotesOff(), processBlock(), reset(): audio thread, the
 *   stream owner. Events are queued, allocation free.
 * - getActiveVoiceCount() / getLatency(): any thread, lock free.
 *
 * Dependencies: DspMath.h, AudioSpec.h, AudioBuffer.h, DenormalGuard.h,
 * Oscillator.h, EnvelopeGenerator.h, Lfo.h, WavetableBank.h, SampleZone.h,
 * AnalogRandom.h, Oversampling.h, StateBlob.h, detail/LadderZdf.h,
 * detail/TptSvf.h, detail/SampleReader.h.
 */

#include "DspMath.h"
#include "AudioSpec.h"
#include "AudioBuffer.h"
#include "DenormalGuard.h"
#include "Oscillator.h"
#include "EnvelopeGenerator.h"
#include "Lfo.h"
#include "WavetableBank.h"
#include "SampleZone.h"
#include "AnalogRandom.h"
#include "Oversampling.h"
#include "StateBlob.h"
#include "detail/LadderZdf.h"
#include "detail/TptSvf.h"
#include "detail/SampleReader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace dspark {
namespace detail {

/// One stretch of an FM voice's operators at fm.rate High, as the kernel of
/// detail/FmKernels.inl reads it (see Synthesizer::renderFmHigh()).
struct FmStretch
{
    double phase[6] {};               ///< Each operator's phase at the first sample, in turns.
    double step[6] {};                ///< Its phase step per sample, in turns.
    double amp[6] {};                 ///< Its amplitude: level times envelope.
    double index = 0.0;               ///< Turns of phase per unit of a modulator's output.
    double depth = 0.0;               ///< The feedback row's scale (see simd::fmFeedbackRow()).
    const double* before = nullptr;   ///< The feedback source's outputs over the stretch before last.
    const double* last = nullptr;     ///< And over the last stretch.
    unsigned char modulators[6] {};   ///< Bit b of entry k: row b modulates operator k (b > k; bit 6: the feedback).
    unsigned char live = 0;           ///< Bit k: operator k sounds (a silent one's row is zeros).
    unsigned char carriers = 0;       ///< Bit k: operator k is heard.
    int ops = 0;                      ///< Operators: 4 or 6.
    int count = 0;                    ///< Samples: a multiple of four.
    struct Path
    {
        int carrier, middle, driver;
        double index = -1.0, mean = 0.0;
    };
    Path paths[6] {};
    int pathCount = 0;
};

/// The length of a row of detail::FmRun: one control period at 4x.
inline constexpr int kFmRunLength = 64;

/// One block of an FM voice's operators at fm.rate Standard, as the kernel
/// of detail/FmKernels.inl reads it (see Synthesizer::renderFmBlock()).
/// Phases are in turns, on the grid of 2^-44 turns.
/// With no scratch rows, the held operators share phase[0] and step[0],
/// amp holds one level per operator and depth holds one value.
struct FmRun
{
    const double* amp = nullptr;      ///< Operator k's amplitudes at amp + k * kFmRunLength (zeros past count).
    const double* depth = nullptr;    ///< The feedback's turns per unit of its source's output, per sample.
    const double* weight = nullptr;   ///< Sample t's multiple of an operator's slope (see Synthesizer::renderFmBlock()).
    double phase[6] {};               ///< Each operator's phase at the first sample.
    double step[6] {};                ///< Its phase step at the control period's first position.
    double slope[6] {};               ///< The step's change per position of the control period.
    double index = 0.0;               ///< Turns of phase per unit of a modulator's output.
    double gain = 1.0;                ///< The scale of the carriers' sum.
    double fb1 = 0.0, fb2 = 0.0;      ///< The feedback source's last two outputs: before the block, then after.
    bool folded = false;              ///< The loop's target's amplitudes lie in [0, 1] (see simd::fmRunChain()).
    unsigned char modulators[6] {};   ///< Bit b of entry k: operator b modulates operator k (b > k).
    unsigned char live = 0;           ///< Bit k: operator k sounds (a silent one's row is neither written nor read).
    unsigned char carriers = 0;       ///< Bit k: operator k is heard.
    unsigned char cycle = 0;          ///< Bit k: operator k is in the feedback's loop (none while it is off).
    int from = 0, to = 0;             ///< The feedback's source and target operators.
    int ops = 0;                      ///< Operators: 4 or 6.
    int count = 0;                    ///< Samples, at most kFmRunLength.
};

} // namespace detail
} // namespace dspark

// The kernels of the FM engines (detail/FmKernels.inl) and of the additive
// engine (detail/AdditiveKernels.inl), once per copy of the vector
// abstraction: the build's own and, in x86-64 builds that select kernels at
// run time, the AVX2+FMA one.
#if defined(_MSC_VER)
  #define DSPARK_FM_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
  #define DSPARK_FM_INLINE inline __attribute__((always_inline))
#else
  #define DSPARK_FM_INLINE inline
#endif
namespace dspark {
namespace simd {
#include "detail/FmKernels.inl"
#include "detail/AdditiveKernels.inl"
} // namespace simd
} // namespace dspark
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
DSPARK_SIMD_AVX2_BEGIN
namespace dspark {
namespace simd {
namespace avx2 {
#include "detail/FmKernels.inl"
#include "detail/AdditiveKernels.inl"
} // namespace avx2
} // namespace simd
} // namespace dspark
DSPARK_SIMD_AVX2_END
#endif
#undef DSPARK_FM_INLINE

namespace dspark {
namespace detail {

/// simd::fmStretchKernel() on the kernel set in use.
inline void fmStretch(const FmStretch& s, double* rows, double* heard) noexcept
{
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive())
    {
        simd::avx2::fmStretchKernel(s, rows, heard);
        return;
    }
#endif
    simd::fmStretchKernel(s, rows, heard);
}

/// simd::fmRunKernel() on the kernel set in use.
inline void fmRun(FmRun& s, double* rows, double* heard) noexcept
{
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive())
    {
        simd::avx2::fmRunKernel(s, rows, heard);
        return;
    }
#endif
    simd::fmRunKernel(s, rows, heard);
}

/// simd::additiveKernel() on the kernel set in use.
inline void additive(double* c, double* s, double* a, const double* rc, const double* rs, const double* step,
                     int count, int m, double* sum) noexcept
{
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive())
    {
        simd::avx2::additiveKernel(c, s, a, rc, rs, step, count, m, sum);
        return;
    }
#endif
    simd::additiveKernel(c, s, a, rc, rs, step, count, m, sum);
}

/// simd::fmDecimateKernel() on the kernel set in use.
inline void fmDecimate(const double* x, const double* taps, int length, int rate, int outputs, double* out) noexcept
{
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive())
    {
        simd::avx2::fmDecimateKernel(x, taps, length, rate, outputs, out);
        return;
    }
#endif
    simd::fmDecimateKernel(x, taps, length, rate, outputs, out);
}

/**
 * Oscillator 1 of the analog engine under `osc.fm`, whose frequency
 * f (1 + depth wave) falls below zero once the depth passes 1: the phase
 * then runs backwards, and the waveform with it (through-zero FM). The
 * waveforms are Oscillator's, with its phase, levels and corrections: every
 * discontinuity is corrected by MinBlepTable's minimum-phase step in the
 * direction the phase crosses it, the saw's ramp is delayed by that step's
 * own delay, the analog triangle is the leaky integral of the square at the
 * speed of the phase, normalized at that speed, and the linear triangle is
 * read dcDelay() samples late with band-limited corners. A pulse width that
 * moves across the phase makes its step at the sample.
 *
 * The increment moves every sample, so the phase is integrated to third
 * order: between two samples the increment is the parabola through the last
 * three (Adams-Moulton), the phase its cubic integral, and each edge is
 * placed where that cubic crosses it, on either side of the moment the
 * phase turns. Taken as constant over each sample instead, the phase put
 * every edge off by an error that depends on where the samples fall, which
 * left what is not a harmonic 37 dB under a saw at 1760 Hz (48 kHz, depth
 * 2); on the cubic, 88 dB in the model the generator was designed on.
 */
template <typename T>
class ThroughZeroOscillator
{
public:
    enum class Wave { Sine, Saw, Pulse, Triangle, Line };

    /** Starts @p wave at @p phase (cycles), the increment @p inc (cycles per
     *  sample) and the pulse width @p width as the continuation of a stream
     *  that had been running there: the tails of the edges it crossed over
     *  the last kTaps samples are pending (Oscillator::primeMinBlep()). The
     *  analog triangle's integrator is set so that the first sample is
     *  @p first, the sample the stream it takes over gives next; with none
     *  (NaN) it stands on its steady curve where the late square stood a
     *  sample before. The first sample is at @p phase itself. */
    void start(Wave wave, double phase, double inc, double width,
               double first = std::numeric_limits<double>::quiet_NaN()) noexcept
    {
        store_.fill(T(0));
        head_ = 0;
        wave_ = wave;
        phase_ = phase - std::floor(phase);
        fresh_ = true;
        prev_ = inc;
        prev2_ = inc;
        width_ = width;
        steps_.fill(inc);
        at_ = 0;
        tri_ = 0.0;
        const double a = std::abs(inc);
        if (!(a > 0.0) || wave == Wave::Sine) return;
        const auto& table = MinBlepTable<T>::instance();
        const double period = 1.0 / a;
        const bool forward = inc > 0.0;
        // An edge at @p edge, crossed forwards with the jump @p jump (the
        // opposite backwards; a corner's change of slope is the same either
        // way), once a period over the store's length.
        const auto prime = [&](double edge, T jump, bool ramp) noexcept {
            double age = (forward ? phase_ - edge : edge - phase_) * period;
            if (age < 0.0) age += period;
            for (; age < static_cast<double>(kTaps); age += period)
            {
                if (ramp) table.addDelayedRampAt(store_.data(), 0, jump, age);
                else table.addStepAt(store_.data(), 0, forward ? jump : -jump, age, wave == Wave::Triangle);
            }
        };
        switch (wave)
        {
            case Wave::Saw: prime(0.0, T(-2), false); break;
            case Wave::Pulse: prime(0.0, T(2), false); prime(width, T(-2), false); break;
            case Wave::Triangle: prime(0.0, T(2), false); prime(0.5, T(-2), false); break;
            case Wave::Line: prime(0.0, T(8.0 * a), true); prime(0.5, T(-8.0 * a), true); break;
            case Wave::Sine: break;
        }
        if (wave == Wave::Triangle && std::isfinite(first))
        {
            // run()'s first step, solved for the state before it.
            const double drive = (phase_ < 0.5 ? 1.0 : -1.0) + static_cast<double>(store_[0]);
            tri_ = (first / normAt(a) - inc * drive) / (1.0 - a);
        }
        else if (wave == Wave::Triangle)
        {
            // Backwards the integrator follows the forward curve at 1 - phase.
            double late = phase_ - inc * (1.0 + static_cast<double>(table.dcDelay()));
            late -= std::floor(late);
            const double u = forward ? late : 1.0 - late;
            const double p = 1.0 / normAt(a);
            const double decay = std::log1p(-a) / a;
            tri_ = u < 0.5 ? 1.0 - (1.0 + p) * std::exp(decay * u)
                           : -1.0 + (1.0 + p) * std::exp(decay * (u - 0.5));
        }
    }

private:
    void runSine(T* out, int m, const double* inc) noexcept
    {
        double ph = phase_, prev = prev_, older = prev2_;
        int j = 0;
        if (fresh_ && m > 0)
        {
            fresh_ = false;
            older = prev;
            prev = inc[0];
            out[0] = static_cast<T>(sineOfTurn(ph));
            j = 1;
        }
        // Keep the phase recurrence in sample order. Evaluate the
        // independent sines together, also on a short final block.
        while (j < m)
        {
            double turns[64];
            const int n = std::min(m - j, 64);
            int h = 0;
#if defined(DSPARK_SIMD_NEON) && defined(__GNUC__) && defined(__aarch64__) && !defined(__clang__)
            // Compute adjacent increments together. The phase still
            // wraps after each sample in its original order.
            auto prevs = vsetq_lane_f64(prev, vdupq_n_f64(older), 1);
            for (; h + 1 < n; h += 2)
            {
                const auto next = vld1q_f64(inc + j + h);
                const auto mid = vextq_f64(prevs, next, 1);
                const auto b = vmulq_n_f64(vsubq_f64(next, prevs), 0.5);
                const auto c = vmulq_n_f64(vaddq_f64(vfmsq_n_f64(next, mid, 2.0), prevs), 0.5);
                const auto step = vaddq_f64(vfmaq_n_f64(mid, b, 0.5), vdivq_f64(c, vdupq_n_f64(3.0)));
                ph += vgetq_lane_f64(step, 0);
                if (ph >= 1.0) ph -= 1.0;
                else if (ph < 0.0) ph += 1.0;
                turns[h] = ph;
                ph += vgetq_lane_f64(step, 1);
                if (ph >= 1.0) ph -= 1.0;
                else if (ph < 0.0) ph += 1.0;
                turns[h + 1] = ph;
                prevs = next;
            }
            older = vgetq_lane_f64(prevs, 0);
            prev = vgetq_lane_f64(prevs, 1);
#endif
            for (int k = h; k < n; ++k)
            {
                const double i = inc[j + k];
                const double b = 0.5 * (i - older);
                const double c = 0.5 * (i - 2.0 * prev + older);
                ph += prev + 0.5 * b + c / 3.0;
                older = prev;
                prev = i;
                // The three increments have weights -1/12, 2/3 and 5/12.
                // At 0.45 cycles per sample this crosses at most one wrap.
                if (ph >= 1.0) ph -= 1.0;
                else if (ph < 0.0) ph += 1.0;
                turns[k] = ph;
            }
            int k = 0;
#if defined(DSPARK_SIMD_NEON) && defined(__GNUC__) && defined(__aarch64__) && !defined(__clang__)
            for (; k + 1 < n; k += 2)
                writeSinePair(out + j + k, vld1q_f64(turns + k));
#endif
            for (; k < n; ++k) out[j + k] = static_cast<T>(sineOfTurn(turns[k]));
            j += n;
        }
        phase_ = ph;
        prev_ = prev;
        prev2_ = older;
    }

public:
    /** @p m samples into @p out at the increments @p inc (cycles per sample,
     *  |inc| at most 0.45) and, for the pulse, the widths @p width. */
    template <Wave W>
    void run(T* out, int m, const double* inc, [[maybe_unused]] const double* width) noexcept
    {
        // A waveform change starts the new waveform with a fresh history.
        // Only the two increments survive a block of the sine.
        if constexpr (W == Wave::Sine)
            return runSine(out, m, inc);
        [[maybe_unused]] const auto& table = MinBlepTable<T>::instance();
        const double delay = static_cast<double>(table.dcDelay());
        [[maybe_unused]] const int whole = std::min(static_cast<int>(delay), kSteps - 2);
        [[maybe_unused]] const double part = delay - static_cast<double>(whole);
        double ph = phase_;
        for (int j = 0; j < m; ++j)
        {
            const double i = inc[j];
            double next = ph;
            if (!fresh_)
            {
                // The increment from the last sample to this one: the
                // parabola a + b t + c t^2 through the last three.
                const double a = prev_;
                const double b = 0.5 * (i - prev2_);
                const double c = 0.5 * (i - 2.0 * prev_ + prev2_);
                next = ph + (a + 0.5 * b + c / 3.0);
                if constexpr (W != Wave::Sine)
                {
                    // An edge between the two phases, or an increment that
                    // passes zero inside the sample (its end is i): only
                    // then is the cubic solved.
                    const double lo = std::min(ph, next), hi = std::max(ph, next);
                    bool edge = std::floor(hi) > lo;
                    if constexpr (W == Wave::Pulse) edge = edge || width_ + std::floor(hi - width_) > lo;
                    else if constexpr (W != Wave::Saw) edge = edge || 0.5 + std::floor(hi - 0.5) > lo;
                    const bool turns = (a < 0.0) != (i < 0.0)
                                    || (a * c > 0.0 && a * b < 0.0 && std::abs(b) < 2.0 * std::abs(c) && 4.0 * a * c < b * b);
                    if (edge || turns) [[unlikely]] cross<W>(ph, next, a, b, c);
                }
                push(next - ph);
            }
            fresh_ = false;
            prev2_ = prev_;
            prev_ = i;
            next -= std::floor(next);
            if constexpr (W == Wave::Pulse)
            {
                // The width moved across the phase: its step at this sample.
                const double w = width[j];
                if ((next < w) != (next < width_)) table.addStepAt(store_.data(), head_, T(next < w ? 2 : -2), 0.0);
                width_ = w;
            }
            if constexpr (W == Wave::Saw)
            {
                // The ramp dcDelay() samples late, as the edges' corrections are.
                out[j] = static_cast<T>(2.0 * (next - lag(whole, part)) - 1.0) + take();
            }
            else if constexpr (W == Wave::Pulse)
            {
                out[j] = ((next < width_ ? T(1) : T(-1)) + take()) - static_cast<T>(2.0 * width_ - 1.0);
            }
            else if constexpr (W == Wave::Triangle)
            {
                // The square drives the integrator dcDelay() samples late:
                // the increment there.
                const double s = (1.0 - part) * step(whole) + part * step(whole + 1);
                const double a = std::abs(s);
                const T drive = (next < 0.5 ? T(1) : T(-1)) + take();
                tri_ = (1.0 - a) * tri_ + s * static_cast<double>(drive);
                out[j] = static_cast<T>(tri_ * normAt(a));
            }
            else
            {
                double late = next - lag(whole, part);
                late -= std::floor(late);
                out[j] = static_cast<T>(late < 0.5 ? 4.0 * late - 1.0 : 3.0 - 4.0 * late) + take();
            }
            ph = next;
        }
        phase_ = ph;
    }

    /** The phase of the last sample (of the next one before any after start()). */
    [[nodiscard]] double phase() const noexcept { return phase_; }
    [[nodiscard]] Wave wave() const noexcept { return wave_; }
    /** The phase of the sample after the last one at the increment @p inc. */
    [[nodiscard]] double nextPhase(double inc) const noexcept
    {
        if (fresh_) return phase_;
        const double p = phase_ + prev_ + 0.25 * (inc - prev2_) + (inc - 2.0 * prev_ + prev2_) / 6.0;
        return p - std::floor(p);
    }

private:
    static constexpr int kTaps = MinBlepTable<T>::kTaps;
    /// Two kernels and the margin the table writes past one (see
    /// MinBlepTable::addStepAt()): a correction starts at most kTaps - 1 in.
    static constexpr int kStore = 2 * kTaps + MinBlepTable<T>::kStoreMargin;
    static constexpr int kSteps = 8;   ///< Phase steps kept (the late reads go back dcDelay() + 1).

    /** The edges of @p W the phase crossed from @p from (the last sample) to
     *  @p to (this one, unwrapped) on the cubic from + a t + b t^2 / 2 +
     *  c t^3 / 3, split where its increment a + b t + c t^2 passes zero:
     *  each correction starts at this sample, 1 - t after its crossing. */
    template <Wave W>
    DSPARK_NOINLINE void cross(double from, double to, double a, double b, double c) noexcept
    {
        // Where the increment passes zero inside the sample, if it does.
        double t1 = 1.0, t2 = 1.0;
        const double end = a + b + c;
        const bool turns = (a < 0.0) != (end < 0.0);
        if (c != 0.0)
        {
            const double v = -0.5 * b / c;   // the increment's extremum
            const bool dips = v > 0.0 && v < 1.0 && ((a + b * v + c * v * v) < 0.0) != (a < 0.0);
            if (turns || dips) [[unlikely]]
            {
                const double disc = std::max(b * b - 4.0 * a * c, 0.0);
                const double q = -0.5 * (b + (b < 0.0 ? -std::sqrt(disc) : std::sqrt(disc)));
                double r1 = q / c, r2 = q != 0.0 ? a / q : 1.0;
                if (r1 > r2) std::swap(r1, r2);
                if (r1 > 0.0 && r1 < 1.0) t1 = r1;
                if (r2 > 0.0 && r2 < 1.0) { if (t1 < 1.0) t2 = r2; else t1 = r2; }
            }
        }
        else if (turns) [[unlikely]]
        {
            t1 = -a / b;
        }
        if (t1 >= 1.0) [[likely]]
        {
            crossPiece<W>(from, to, from, a, b, c, 0.0, 1.0);
            return;
        }
        const double p1 = cubic(from, a, b, c, t1);
        crossPiece<W>(from, p1, from, a, b, c, 0.0, t1);
        if (t2 >= 1.0)
        {
            crossPiece<W>(p1, to, from, a, b, c, t1, 1.0);
            return;
        }
        const double p2 = cubic(from, a, b, c, t2);
        crossPiece<W>(p1, p2, from, a, b, c, t1, t2);
        crossPiece<W>(p2, to, from, a, b, c, t2, 1.0);
    }

    /** The phase on the cubic at @p t. */
    static double cubic(double from, double a, double b, double c, double t) noexcept
    {
        return from + t * (a + t * (0.5 * b + t * (c / 3.0)));
    }

    /** cross() on a stretch [@p t0, @p t1] where the phase moves one way,
     *  from @p p0 to @p p1. */
    template <Wave W>
    void crossPiece(double p0, double p1, double from, double a, double b, double c, double t0, double t1) noexcept
    {
        if (p0 == p1) return;
        const double lo = std::min(p0, p1), hi = std::max(p0, p1);
        const bool up = p1 > p0;
        const auto& blep = MinBlepTable<T>::instance();
        // The edge at @p e (0 to 1) as the stretch would cross it (once at
        // most: it moves less than a cycle), and whether it does.
        const auto edgeOf = [&](double e) noexcept { return e + std::floor(hi - e); };
        const auto when = [&](double edge) noexcept {
            // Newton from the chord, kept inside the stretch.
            double t = t0 + (t1 - t0) * (edge - p0) / (p1 - p0);
            double below = t0, above = t1;
            for (int k = 0; k < 5; ++k)
            {
                const double v = cubic(from, a, b, c, t) - edge;
                if ((v > 0.0) == up) above = t; else below = t;
                const double slope = a + t * (b + t * c);
                double n = slope != 0.0 ? t - v / slope : 0.5 * (below + above);
                if (!(n >= below && n <= above)) n = 0.5 * (below + above);
                t = n;
            }
            return t;
        };
        [[maybe_unused]] const auto jumpAt = [&](double e, T jump) noexcept {
            const double edge = edgeOf(e);
            if (edge > lo) blep.addStepAt(store_.data(), head_, up ? jump : -jump, 1.0 - when(edge), W == Wave::Triangle);
        };
        if constexpr (W == Wave::Saw)
        {
            jumpAt(0.0, T(-2));
        }
        else if constexpr (W == Wave::Pulse)
        {
            jumpAt(0.0, T(2));
            jumpAt(width_, T(-2));
        }
        else if constexpr (W == Wave::Triangle)
        {
            jumpAt(0.0, T(2));
            jumpAt(0.5, T(-2));
        }
        else
        {
            // The corners change the slope by 8 times the speed of the
            // phase there: up at the trough, down at the peak, either way.
            const auto corner = [&](double e, double sign) noexcept {
                const double edge = edgeOf(e);
                if (!(edge > lo)) return;
                const double t = when(edge);
                const double speed = std::abs(a + t * (b + t * c));
                blep.addDelayedRampAt(store_.data(), head_, static_cast<T>(sign * 8.0 * speed), 1.0 - t);
            };
            corner(0.0, 1.0);
            corner(0.5, -1.0);
        }
    }

    /** The phase step @p k samples back (0: into this sample). */
    [[nodiscard]] double step(int k) const noexcept { return steps_[static_cast<size_t>((at_ - k) & (kSteps - 1))]; }

    void push(double s) noexcept
    {
        at_ = (at_ + 1) & (kSteps - 1);
        steps_[static_cast<size_t>(at_)] = s;
    }

    /** How far the phase moved over the last dcDelay() samples. */
    [[nodiscard]] double lag(int whole, double part) const noexcept
    {
        double sum = part * step(whole);
        for (int k = 0; k < whole; ++k) sum += step(k);
        return sum;
    }

    /** The correction pending for this sample, moving on to the next one's;
     *  past the first kernel's length the rest moves back to the start. */
    T take() noexcept
    {
        const T value = store_[static_cast<size_t>(head_)];
        store_[static_cast<size_t>(head_)] = T(0);
        if (++head_ == kTaps)
        {
            std::copy(store_.begin() + kTaps, store_.end(), store_.begin());
            std::fill(store_.begin() + (kStore - kTaps), store_.end(), T(0));
            head_ = 0;
        }
        return value;
    }

    /** The analog triangle's normalization at the increment @p a (0 to
     *  0.45): 1 / p for the integrator's steady peak p = (1 - q) / (1 + q),
     *  q = (1 - a)^(1 / (2 a)) (Oscillator's), by its polynomial of degree
     *  10 on that range, within 1e-11 of its value: under FM the increment
     *  moves every sample. */
    [[nodiscard]] static double normAt(double a) noexcept
    {
        constexpr double c[] = { 4.082988165053507, -1.95884903394701, -0.3061555955081998,
                                 -0.14644169945137045, -0.0900723006090205, -0.05655459335403217,
                                 -0.07757283540820957, 0.08571951440296473, -0.3165543628777162,
                                 0.37044872954639557, -0.27368136827317696 };
        double v = c[10];
        for (int k = 9; k >= 0; --k) v = v * a + c[k];
        return v;
    }

    alignas(64) std::array<T, kStore> store_ {};
    int head_ = 0;
    int at_ = 0;
    Wave wave_ = Wave::Sine;
    bool fresh_ = true;
    double phase_ = 0.0;
    double prev_ = 0.0, prev2_ = 0.0;   ///< The increments of the last two samples, the latest first.
    double width_ = 0.5;
    double tri_ = 0.0;
    std::array<double, kSteps> steps_ {};   ///< The last phase steps, a ring (push(), step()).
};

} // namespace detail

/**
 * @namespace dspark::synthesizer
 * @brief Synthesizer's sample-type-independent vocabulary: choice values,
 *        parameter ids and the parameter table.
 */
namespace synthesizer {

enum class Engine { Analog, Fm, Wavetable, Fm6, String, Modal, Additive, Granular };
enum class VoiceMode { Poly, Mono, Legato };
enum class GlideMode { Always, Legato };
enum class PhaseMode { Reset, Random, RandomUnison };
enum class OscWave { Sine, Triangle, Saw, Pulse };
enum class TriangleShape { Analog, Linear };
enum class SubWave { Square, Triangle, Sine };
enum class FilterType
{
    Off, LadderLp24, LadderLp12, LadderBp12, LadderHp24, SvfLp, SvfHp, SvfBp, SvfNotch,
    DiodeLp, K35Lp, K35Hp, Sem, Comb, Formant
};
enum class Filter2Type { Off, Lp, Hp, Bp, Notch };
enum class FilterRouting { Serial, Parallel };
enum class WarpMode { Off, Bend, Squeeze, Sync, SoftSync, PhaseDistortion, Formant };
enum class ModalMaterial { String, Bar, Membrane, Bell };
enum class LfoMode { Free, Retrigger };

/** @brief Modulation sources (values: velocity, pressure, wheel, expression,
 *  breath and timbre 0..1; key (key - 60) / 60; bend, note bend, LFOs, the
 *  drawn envelopes, the sequencer and random -1..1; envelopes 0..1). Timbre
 *  and Note Bend are the per-note controllers of setNoteTimbre() and
 *  setNotePitchBend(). */
enum class ModSource
{
    None, Velocity, ReleaseVelocity, Key, ModWheel, Pressure, PitchBend,
    Expression, Breath, Lfo1, Lfo2, Env1, Env2, Env3, Random,
    Lfo3, Lfo4, Mseg1, Mseg2, Sequencer, Timbre, NoteBend
};
inline constexpr int kNumModSources = 22;

/** @brief Modulation destinations. OscN Pitch and OscN Level reach analog
 *  oscillator N and wavetable oscillator N; FM operators have their own.
 *  LFO Rate acts on retriggered LFOs only (a free LFO is shared by every
 *  voice) and sees an LFO source one control period late. */
enum class ModDest
{
    None, Pitch, Osc1Pitch, Osc2Pitch, Osc3Pitch, Osc1Level, Osc2Level, Osc3Level,
    SubLevel, NoiseLevel, SampleLevel, PulseWidth, WtPosition, Wt1Position, Wt2Position,
    Op1Level, Op2Level, Op3Level, Op4Level, FmFeedback, Cutoff, Resonance, Amp, Pan,
    Lfo1Rate, Lfo2Rate,
    Op5Level, Op6Level, Lfo3Rate, Lfo4Rate, OscFm, RingLevel, WtWarp, FilterMorph,
    Filter2Cutoff, FilterFm, EngineColor
};
inline constexpr int kNumModDests = 37;

/** @brief Every parameter, in the order of the parameter table. */
enum class Param : int
{
    Engine, VoiceMode, Polyphony, Glide, GlideMode, BendRange, Unison, UnisonDetune,
    UnisonSpread, Drift, Seed, PhaseMode, MasterVolume, MasterTune, Oversampling, TriangleShape,
    Osc1Wave, Osc1Level, Osc1Octave, Osc1Semitone, Osc1Fine, Osc1PulseWidth, Osc1Sync,
    Osc2Wave, Osc2Level, Osc2Octave, Osc2Semitone, Osc2Fine, Osc2PulseWidth, Osc2Sync,
    Osc3Wave, Osc3Level, Osc3Octave, Osc3Semitone, Osc3Fine, Osc3PulseWidth, Osc3Sync,
    SubLevel, SubOctave, SubWave, NoiseLevel,
    SampleLevel, SampleOctave, SampleSemitone, SampleFine, SampleKeyTrack,
    FmAlgorithm, FmFeedback,
    Op1Ratio, Op1Detune, Op1Fixed, Op1Frequency, Op1Level, Op1Velocity, Op1KeyScale,
    Op1Attack, Op1Decay, Op1Sustain, Op1Release,
    Op2Ratio, Op2Detune, Op2Fixed, Op2Frequency, Op2Level, Op2Velocity, Op2KeyScale,
    Op2Attack, Op2Decay, Op2Sustain, Op2Release,
    Op3Ratio, Op3Detune, Op3Fixed, Op3Frequency, Op3Level, Op3Velocity, Op3KeyScale,
    Op3Attack, Op3Decay, Op3Sustain, Op3Release,
    Op4Ratio, Op4Detune, Op4Fixed, Op4Frequency, Op4Level, Op4Velocity, Op4KeyScale,
    Op4Attack, Op4Decay, Op4Sustain, Op4Release,
    Wt1Bank, Wt1Position, Wt1Level, Wt1Octave, Wt1Semitone, Wt1Fine,
    Wt2Bank, Wt2Position, Wt2Level, Wt2Octave, Wt2Semitone, Wt2Fine,
    FilterType, FilterCutoff, FilterResonance, FilterDrive, FilterKeyTrack,
    FilterEnvAmount, FilterVelocity,
    AmpVelocity, AmpPan,
    Env1Attack, Env1Decay, Env1Sustain, Env1Release, Env1Curve,
    Env2Attack, Env2Decay, Env2Sustain, Env2Release, Env2Curve,
    Env3Attack, Env3Decay, Env3Sustain, Env3Release, Env3Curve,
    Lfo1Shape, Lfo1Rate, Lfo1Sync, Lfo1Division, Lfo1Delay, Lfo1FadeIn, Lfo1Phase, Lfo1Mode,
    Lfo2Shape, Lfo2Rate, Lfo2Sync, Lfo2Division, Lfo2Delay, Lfo2FadeIn, Lfo2Phase, Lfo2Mode,
    Mod1Source, Mod1Via, Mod1Destination, Mod1Amount,
    Mod2Source, Mod2Via, Mod2Destination, Mod2Amount,
    Mod3Source, Mod3Via, Mod3Destination, Mod3Amount,
    Mod4Source, Mod4Via, Mod4Destination, Mod4Amount,
    Mod5Source, Mod5Via, Mod5Destination, Mod5Amount,
    Mod6Source, Mod6Via, Mod6Destination, Mod6Amount,
    Mod7Source, Mod7Via, Mod7Destination, Mod7Amount,
    Mod8Source, Mod8Via, Mod8Destination, Mod8Amount,
    FilterMorph, FilterFm, FilterFmRatio, FilterSaturation, FilterRouting,
    Filter2Type, Filter2Cutoff, Filter2Resonance,
    OscFm, OscRing, Wt1Warp, Wt1WarpAmount, Wt2Warp, Wt2WarpAmount,
    Fm6Algorithm,
    Op5Ratio, Op5Detune, Op5Fixed, Op5Frequency, Op5Level, Op5Velocity, Op5KeyScale,
    Op5Attack, Op5Decay, Op5Sustain, Op5Release,
    Op6Ratio, Op6Detune, Op6Fixed, Op6Frequency, Op6Level, Op6Velocity, Op6KeyScale,
    Op6Attack, Op6Decay, Op6Sustain, Op6Release,
    PitchEnvAmount, PitchEnvAttack, PitchEnvDecay,
    Lfo3Shape, Lfo3Rate, Lfo3Sync, Lfo3Division, Lfo3Delay, Lfo3FadeIn, Lfo3Phase, Lfo3Mode,
    Lfo4Shape, Lfo4Rate, Lfo4Sync, Lfo4Division, Lfo4Delay, Lfo4FadeIn, Lfo4Phase, Lfo4Mode,
    Mod9Source, Mod9Via, Mod9Destination, Mod9Amount,
    Mod10Source, Mod10Via, Mod10Destination, Mod10Amount,
    Mod11Source, Mod11Via, Mod11Destination, Mod11Amount,
    Mod12Source, Mod12Via, Mod12Destination, Mod12Amount,
    Mod13Source, Mod13Via, Mod13Destination, Mod13Amount,
    Mod14Source, Mod14Via, Mod14Destination, Mod14Amount,
    Mod15Source, Mod15Via, Mod15Destination, Mod15Amount,
    Mod16Source, Mod16Via, Mod16Destination, Mod16Amount,
    Mseg1Points, Mseg1Loop, Mseg1LoopStart, Mseg1LoopEnd,
    Mseg1Time1, Mseg1Time2, Mseg1Time3, Mseg1Time4, Mseg1Time5, Mseg1Time6, Mseg1Time7, Mseg1Time8,
    Mseg1Level1, Mseg1Level2, Mseg1Level3, Mseg1Level4, Mseg1Level5, Mseg1Level6, Mseg1Level7, Mseg1Level8,
    Mseg1Curve1, Mseg1Curve2, Mseg1Curve3, Mseg1Curve4, Mseg1Curve5, Mseg1Curve6, Mseg1Curve7, Mseg1Curve8,
    Mseg2Points, Mseg2Loop, Mseg2LoopStart, Mseg2LoopEnd,
    Mseg2Time1, Mseg2Time2, Mseg2Time3, Mseg2Time4, Mseg2Time5, Mseg2Time6, Mseg2Time7, Mseg2Time8,
    Mseg2Level1, Mseg2Level2, Mseg2Level3, Mseg2Level4, Mseg2Level5, Mseg2Level6, Mseg2Level7, Mseg2Level8,
    Mseg2Curve1, Mseg2Curve2, Mseg2Curve3, Mseg2Curve4, Mseg2Curve5, Mseg2Curve6, Mseg2Curve7, Mseg2Curve8,
    SeqSteps, SeqRate, SeqSync, SeqDivision, SeqGlide,
    SeqStep1, SeqStep2, SeqStep3, SeqStep4, SeqStep5, SeqStep6, SeqStep7, SeqStep8,
    SeqStep9, SeqStep10, SeqStep11, SeqStep12, SeqStep13, SeqStep14, SeqStep15, SeqStep16,
    MpeBendRange,
    StringDamping, StringBrightness, StringPick, StringDecay,
    ModalMaterial, ModalDecay, ModalBrightness, ModalStrike,
    AdditivePartials, AdditiveTilt, AdditiveOddEven, AdditiveStretch,
    GrainSize, GrainDensity, GrainPosition, GrainSpray,
    FmRate,
    FilterLadderSelfOscillation,
    Count
};
inline constexpr int kNumParams = static_cast<int>(Param::Count);

/**
 * @brief Description of one parameter (the shape of the plugin layer's
 *        parameter declarations, so a host can map them one to one).
 *
 * `steps` is 0 for a continuous value, 1 for a toggle and N for N + 1
 * discrete positions; a choice's `labels` name every position and its value
 * is the position index.
 */
struct ParamInfo
{
    Param param;
    const char* id;     ///< Stable text id (state keys, automation identity).
    const char* name;   ///< Display name.
    float minValue;
    float maxValue;
    float defValue;
    const char* unit;   ///< "ms", "Hz", "dB", "cents", "st", "oct", "voices" or "".
    int steps;
    const char* const* labels;
};

inline constexpr int kMaxUnison = 8;
inline constexpr int kModSlots = 16;
inline constexpr int kNumLfos = 4;
inline constexpr int kNumOperators = 6;
inline constexpr int kNumMsegs = 2;
inline constexpr int kMsegPoints = 8;
inline constexpr int kSeqSteps = 16;
inline constexpr int kMaxPartials = 64;
inline constexpr int kNumModes = 16;
inline constexpr int kMaxPolyphony = 64;

inline constexpr const char* kEngineLabels[] = {
    "Analog", "FM", "Wavetable", "FM 6", "String", "Modal", "Additive", "Granular" };
inline constexpr const char* kVoiceModeLabels[] = { "Poly", "Mono", "Legato" };
inline constexpr const char* kGlideModeLabels[] = { "Always", "Legato" };
inline constexpr const char* kPhaseLabels[] = { "Reset", "Random", "Random Unison" };
inline constexpr const char* kOversamplingLabels[] = { "1x", "2x", "4x" };
inline constexpr const char* kOscWaveLabels[] = { "Sine", "Triangle", "Saw", "Pulse" };
inline constexpr const char* kTriangleShapeLabels[] = { "Analog", "Linear" };
inline constexpr const char* kSubOctaveLabels[] = { "-1", "-2" };
inline constexpr const char* kSubWaveLabels[] = { "Square", "Triangle", "Sine" };
inline constexpr const char* kAlgorithmLabels[] = {
    "1: 4>3>2>1", "2: (3+4)>2>1", "3: (4 + 3>2)>1", "4: (4>3 + 2)>1",
    "5: 4>3, 2>1", "6: 4>(1, 2, 3)", "7: 4>3, 2, 1", "8: 1, 2, 3, 4" };
inline constexpr const char* kBankLabels[] = { "Basic", "Harmonic", "Formant", "FM", "User" };
inline constexpr const char* kFilterLabels[] = {
    "Off", "Ladder LP24", "Ladder LP12", "Ladder BP12", "Ladder HP24",
    "SVF LP", "SVF HP", "SVF BP", "SVF Notch",
    "Diode Ladder", "K35 LP", "K35 HP", "SEM", "Comb", "Formant" };
inline constexpr const char* kFilter2Labels[] = { "Off", "LP", "HP", "BP", "Notch" };
inline constexpr const char* kRoutingLabels[] = { "Serial", "Parallel" };
inline constexpr const char* kWarpLabels[] = {
    "Off", "Bend", "Squeeze", "Sync", "Soft Sync", "Phase Distortion", "Formant" };
inline constexpr const char* kMaterialLabels[] = { "String", "Bar", "Membrane", "Bell" };
inline constexpr const char* kFmRateLabels[] = { "Standard", "High" };
inline constexpr const char* kAlgorithm6Labels[] = {
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32" };
inline constexpr const char* kLfoShapeLabels[] = {
    "Sine", "Triangle", "Saw Up", "Saw Down", "Square", "Sample and Hold", "Smooth Random" };
inline constexpr const char* kDivisionLabels[] = {
    "8 bars", "4 bars", "2 bars", "1/1", "1/2.", "1/2", "1/2T", "1/4.", "1/4", "1/4T",
    "1/8.", "1/8", "1/8T", "1/16.", "1/16", "1/16T", "1/32", "1/32T", "1/64" };
inline constexpr const char* kLfoModeLabels[] = { "Free", "Retrigger" };
inline constexpr const char* kModSourceLabels[] = {
    "None", "Velocity", "Release Velocity", "Key", "Mod Wheel", "Pressure", "Pitch Bend",
    "Expression", "Breath", "LFO 1", "LFO 2", "Env 1", "Env 2", "Env 3", "Random",
    "LFO 3", "LFO 4", "MSEG 1", "MSEG 2", "Sequencer", "Timbre", "Note Bend" };
inline constexpr const char* kModDestLabels[] = {
    "None", "Pitch", "Osc 1 Pitch", "Osc 2 Pitch", "Osc 3 Pitch", "Osc 1 Level",
    "Osc 2 Level", "Osc 3 Level", "Sub Level", "Noise Level", "Sample Level",
    "Pulse Width", "WT Position", "WT 1 Position", "WT 2 Position", "Op 1 Level",
    "Op 2 Level", "Op 3 Level", "Op 4 Level", "FM Feedback", "Cutoff", "Resonance",
    "Amp", "Pan", "LFO 1 Rate", "LFO 2 Rate",
    "Op 5 Level", "Op 6 Level", "LFO 3 Rate", "LFO 4 Rate", "Osc FM", "Ring Level",
    "WT Warp", "Filter Morph", "Filter 2 Cutoff", "Filter FM", "Engine Color" };

namespace table {
constexpr ParamInfo cont(Param p, const char* id, const char* name, float lo, float hi,
                         float def, const char* unit) noexcept
{
    return { p, id, name, lo, hi, def, unit, 0, nullptr };
}
constexpr ParamInfo integer(Param p, const char* id, const char* name, int lo, int hi,
                            int def, const char* unit) noexcept
{
    return { p, id, name, static_cast<float>(lo), static_cast<float>(hi),
             static_cast<float>(def), unit, hi - lo, nullptr };
}
constexpr ParamInfo toggle(Param p, const char* id, const char* name, bool def) noexcept
{
    return { p, id, name, 0.0f, 1.0f, def ? 1.0f : 0.0f, "", 1, nullptr };
}
template <size_t N>
constexpr ParamInfo choice(Param p, const char* id, const char* name,
                           const char* const (&labels)[N], int def) noexcept
{
    return { p, id, name, 0.0f, static_cast<float>(N - 1), static_cast<float>(def), "",
             static_cast<int>(N - 1), labels };
}
} // namespace table

/** @brief The parameter table, indexed by Param. */
inline constexpr std::array<ParamInfo, kNumParams> kParams = {{
    table::choice(Param::Engine, "engine", "Engine", kEngineLabels, 0),
    table::choice(Param::VoiceMode, "voice.mode", "Voice Mode", kVoiceModeLabels, 0),
    table::integer(Param::Polyphony, "voice.polyphony", "Polyphony", 1, kMaxPolyphony, 16, "voices"),
    table::cont(Param::Glide, "voice.glide", "Glide", 0.0f, 10000.0f, 0.0f, "ms"),
    table::choice(Param::GlideMode, "voice.glideMode", "Glide Mode", kGlideModeLabels, 0),
    table::integer(Param::BendRange, "voice.bendRange", "Bend Range", 0, 48, 2, "st"),
    table::integer(Param::Unison, "voice.unison", "Unison", 1, kMaxUnison, 1, ""),
    table::cont(Param::UnisonDetune, "voice.unisonDetune", "Unison Detune", 0.0f, 100.0f, 20.0f, "cents"),
    table::cont(Param::UnisonSpread, "voice.unisonSpread", "Unison Spread", 0.0f, 1.0f, 0.5f, ""),
    table::cont(Param::Drift, "voice.drift", "Analog Drift", 0.0f, 1.0f, 0.0f, ""),
    table::integer(Param::Seed, "voice.seed", "Seed", 0, 65535, 0, ""),
    table::choice(Param::PhaseMode, "voice.phase", "Oscillator Phase", kPhaseLabels, 2),
    table::cont(Param::MasterVolume, "master.volume", "Volume", -60.0f, 12.0f, -12.0f, "dB"),
    table::cont(Param::MasterTune, "master.tune", "Tune", -100.0f, 100.0f, 0.0f, "cents"),
    table::choice(Param::Oversampling, "quality.oversampling", "Oversampling", kOversamplingLabels, 0),
    table::choice(Param::TriangleShape, "osc.triangleShape", "Triangle Shape", kTriangleShapeLabels, 0),

    table::choice(Param::Osc1Wave, "osc1.wave", "Osc 1 Wave", kOscWaveLabels, 2),
    table::cont(Param::Osc1Level, "osc1.level", "Osc 1 Level", 0.0f, 1.0f, 1.0f, ""),
    table::integer(Param::Osc1Octave, "osc1.octave", "Osc 1 Octave", -3, 3, 0, ""),
    table::integer(Param::Osc1Semitone, "osc1.semitone", "Osc 1 Semitone", -12, 12, 0, "st"),
    table::cont(Param::Osc1Fine, "osc1.fine", "Osc 1 Fine", -100.0f, 100.0f, 0.0f, "cents"),
    table::cont(Param::Osc1PulseWidth, "osc1.pulseWidth", "Osc 1 Pulse Width", 0.01f, 0.99f, 0.5f, ""),
    table::toggle(Param::Osc1Sync, "osc1.sync", "Osc 1 Sync", false),
    table::choice(Param::Osc2Wave, "osc2.wave", "Osc 2 Wave", kOscWaveLabels, 2),
    table::cont(Param::Osc2Level, "osc2.level", "Osc 2 Level", 0.0f, 1.0f, 0.0f, ""),
    table::integer(Param::Osc2Octave, "osc2.octave", "Osc 2 Octave", -3, 3, 0, ""),
    table::integer(Param::Osc2Semitone, "osc2.semitone", "Osc 2 Semitone", -12, 12, 0, "st"),
    table::cont(Param::Osc2Fine, "osc2.fine", "Osc 2 Fine", -100.0f, 100.0f, 0.0f, "cents"),
    table::cont(Param::Osc2PulseWidth, "osc2.pulseWidth", "Osc 2 Pulse Width", 0.01f, 0.99f, 0.5f, ""),
    table::toggle(Param::Osc2Sync, "osc2.sync", "Osc 2 Sync", false),
    table::choice(Param::Osc3Wave, "osc3.wave", "Osc 3 Wave", kOscWaveLabels, 2),
    table::cont(Param::Osc3Level, "osc3.level", "Osc 3 Level", 0.0f, 1.0f, 0.0f, ""),
    table::integer(Param::Osc3Octave, "osc3.octave", "Osc 3 Octave", -3, 3, 0, ""),
    table::integer(Param::Osc3Semitone, "osc3.semitone", "Osc 3 Semitone", -12, 12, 0, "st"),
    table::cont(Param::Osc3Fine, "osc3.fine", "Osc 3 Fine", -100.0f, 100.0f, 0.0f, "cents"),
    table::cont(Param::Osc3PulseWidth, "osc3.pulseWidth", "Osc 3 Pulse Width", 0.01f, 0.99f, 0.5f, ""),
    table::toggle(Param::Osc3Sync, "osc3.sync", "Osc 3 Sync", false),

    table::cont(Param::SubLevel, "sub.level", "Sub Level", 0.0f, 1.0f, 0.0f, ""),
    table::choice(Param::SubOctave, "sub.octave", "Sub Octave", kSubOctaveLabels, 0),
    table::choice(Param::SubWave, "sub.wave", "Sub Wave", kSubWaveLabels, 0),
    table::cont(Param::NoiseLevel, "noise.level", "Noise Level", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SampleLevel, "sample.level", "Sample Level", 0.0f, 1.0f, 0.0f, ""),
    table::integer(Param::SampleOctave, "sample.octave", "Sample Octave", -3, 3, 0, ""),
    table::integer(Param::SampleSemitone, "sample.semitone", "Sample Semitone", -12, 12, 0, "st"),
    table::cont(Param::SampleFine, "sample.fine", "Sample Fine", -100.0f, 100.0f, 0.0f, "cents"),
    table::toggle(Param::SampleKeyTrack, "sample.keyTrack", "Sample Key Track", true),

    table::choice(Param::FmAlgorithm, "fm.algorithm", "FM Algorithm", kAlgorithmLabels, 0),
    table::cont(Param::FmFeedback, "fm.feedback", "FM Feedback", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op1Ratio, "op1.ratio", "Op 1 Ratio", 0.25f, 32.0f, 1.0f, ""),
    table::cont(Param::Op1Detune, "op1.detune", "Op 1 Detune", -100.0f, 100.0f, 0.0f, "cents"),
    table::toggle(Param::Op1Fixed, "op1.fixed", "Op 1 Fixed", false),
    table::cont(Param::Op1Frequency, "op1.frequency", "Op 1 Frequency", 1.0f, 20000.0f, 440.0f, "Hz"),
    table::cont(Param::Op1Level, "op1.level", "Op 1 Level", 0.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Op1Velocity, "op1.velocity", "Op 1 Velocity", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op1KeyScale, "op1.keyScale", "Op 1 Key Scale", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op1Attack, "op1.attack", "Op 1 Attack", 0.0f, 20000.0f, 1.0f, "ms"),
    table::cont(Param::Op1Decay, "op1.decay", "Op 1 Decay", 0.0f, 20000.0f, 500.0f, "ms"),
    table::cont(Param::Op1Sustain, "op1.sustain", "Op 1 Sustain", 0.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Op1Release, "op1.release", "Op 1 Release", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Op2Ratio, "op2.ratio", "Op 2 Ratio", 0.25f, 32.0f, 1.0f, ""),
    table::cont(Param::Op2Detune, "op2.detune", "Op 2 Detune", -100.0f, 100.0f, 0.0f, "cents"),
    table::toggle(Param::Op2Fixed, "op2.fixed", "Op 2 Fixed", false),
    table::cont(Param::Op2Frequency, "op2.frequency", "Op 2 Frequency", 1.0f, 20000.0f, 440.0f, "Hz"),
    table::cont(Param::Op2Level, "op2.level", "Op 2 Level", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op2Velocity, "op2.velocity", "Op 2 Velocity", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op2KeyScale, "op2.keyScale", "Op 2 Key Scale", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op2Attack, "op2.attack", "Op 2 Attack", 0.0f, 20000.0f, 1.0f, "ms"),
    table::cont(Param::Op2Decay, "op2.decay", "Op 2 Decay", 0.0f, 20000.0f, 500.0f, "ms"),
    table::cont(Param::Op2Sustain, "op2.sustain", "Op 2 Sustain", 0.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Op2Release, "op2.release", "Op 2 Release", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Op3Ratio, "op3.ratio", "Op 3 Ratio", 0.25f, 32.0f, 1.0f, ""),
    table::cont(Param::Op3Detune, "op3.detune", "Op 3 Detune", -100.0f, 100.0f, 0.0f, "cents"),
    table::toggle(Param::Op3Fixed, "op3.fixed", "Op 3 Fixed", false),
    table::cont(Param::Op3Frequency, "op3.frequency", "Op 3 Frequency", 1.0f, 20000.0f, 440.0f, "Hz"),
    table::cont(Param::Op3Level, "op3.level", "Op 3 Level", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op3Velocity, "op3.velocity", "Op 3 Velocity", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op3KeyScale, "op3.keyScale", "Op 3 Key Scale", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op3Attack, "op3.attack", "Op 3 Attack", 0.0f, 20000.0f, 1.0f, "ms"),
    table::cont(Param::Op3Decay, "op3.decay", "Op 3 Decay", 0.0f, 20000.0f, 500.0f, "ms"),
    table::cont(Param::Op3Sustain, "op3.sustain", "Op 3 Sustain", 0.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Op3Release, "op3.release", "Op 3 Release", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Op4Ratio, "op4.ratio", "Op 4 Ratio", 0.25f, 32.0f, 1.0f, ""),
    table::cont(Param::Op4Detune, "op4.detune", "Op 4 Detune", -100.0f, 100.0f, 0.0f, "cents"),
    table::toggle(Param::Op4Fixed, "op4.fixed", "Op 4 Fixed", false),
    table::cont(Param::Op4Frequency, "op4.frequency", "Op 4 Frequency", 1.0f, 20000.0f, 440.0f, "Hz"),
    table::cont(Param::Op4Level, "op4.level", "Op 4 Level", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op4Velocity, "op4.velocity", "Op 4 Velocity", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op4KeyScale, "op4.keyScale", "Op 4 Key Scale", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op4Attack, "op4.attack", "Op 4 Attack", 0.0f, 20000.0f, 1.0f, "ms"),
    table::cont(Param::Op4Decay, "op4.decay", "Op 4 Decay", 0.0f, 20000.0f, 500.0f, "ms"),
    table::cont(Param::Op4Sustain, "op4.sustain", "Op 4 Sustain", 0.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Op4Release, "op4.release", "Op 4 Release", 0.0f, 20000.0f, 300.0f, "ms"),

    table::choice(Param::Wt1Bank, "wt1.bank", "WT 1 Bank", kBankLabels, 0),
    table::cont(Param::Wt1Position, "wt1.position", "WT 1 Position", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Wt1Level, "wt1.level", "WT 1 Level", 0.0f, 1.0f, 1.0f, ""),
    table::integer(Param::Wt1Octave, "wt1.octave", "WT 1 Octave", -3, 3, 0, ""),
    table::integer(Param::Wt1Semitone, "wt1.semitone", "WT 1 Semitone", -12, 12, 0, "st"),
    table::cont(Param::Wt1Fine, "wt1.fine", "WT 1 Fine", -100.0f, 100.0f, 0.0f, "cents"),
    table::choice(Param::Wt2Bank, "wt2.bank", "WT 2 Bank", kBankLabels, 0),
    table::cont(Param::Wt2Position, "wt2.position", "WT 2 Position", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Wt2Level, "wt2.level", "WT 2 Level", 0.0f, 1.0f, 0.0f, ""),
    table::integer(Param::Wt2Octave, "wt2.octave", "WT 2 Octave", -3, 3, 0, ""),
    table::integer(Param::Wt2Semitone, "wt2.semitone", "WT 2 Semitone", -12, 12, 0, "st"),
    table::cont(Param::Wt2Fine, "wt2.fine", "WT 2 Fine", -100.0f, 100.0f, 0.0f, "cents"),

    table::choice(Param::FilterType, "filter.type", "Filter Type", kFilterLabels, 1),
    table::cont(Param::FilterCutoff, "filter.cutoff", "Cutoff", 20.0f, 20000.0f, 20000.0f, "Hz"),
    table::cont(Param::FilterResonance, "filter.resonance", "Resonance", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::FilterDrive, "filter.drive", "Drive", 1.0f, 10.0f, 1.0f, ""),
    table::cont(Param::FilterKeyTrack, "filter.keyTrack", "Key Track", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::FilterEnvAmount, "filter.envAmount", "Env Amount", -10.0f, 10.0f, 0.0f, "oct"),
    table::cont(Param::FilterVelocity, "filter.velocity", "Velocity to Env", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::AmpVelocity, "amp.velocity", "Velocity Range", 0.0f, 60.0f, 24.0f, "dB"),
    table::cont(Param::AmpPan, "amp.pan", "Pan", -1.0f, 1.0f, 0.0f, ""),

    table::cont(Param::Env1Attack, "env1.attack", "Env 1 Attack", 0.0f, 20000.0f, 2.0f, "ms"),
    table::cont(Param::Env1Decay, "env1.decay", "Env 1 Decay", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Env1Sustain, "env1.sustain", "Env 1 Sustain", 0.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Env1Release, "env1.release", "Env 1 Release", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Env1Curve, "env1.curve", "Env 1 Curve", 0.1f, 10.0f, 3.0f, ""),
    table::cont(Param::Env2Attack, "env2.attack", "Env 2 Attack", 0.0f, 20000.0f, 2.0f, "ms"),
    table::cont(Param::Env2Decay, "env2.decay", "Env 2 Decay", 0.0f, 20000.0f, 400.0f, "ms"),
    table::cont(Param::Env2Sustain, "env2.sustain", "Env 2 Sustain", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Env2Release, "env2.release", "Env 2 Release", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Env2Curve, "env2.curve", "Env 2 Curve", 0.1f, 10.0f, 3.0f, ""),
    table::cont(Param::Env3Attack, "env3.attack", "Env 3 Attack", 0.0f, 20000.0f, 2.0f, "ms"),
    table::cont(Param::Env3Decay, "env3.decay", "Env 3 Decay", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Env3Sustain, "env3.sustain", "Env 3 Sustain", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Env3Release, "env3.release", "Env 3 Release", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Env3Curve, "env3.curve", "Env 3 Curve", 0.1f, 10.0f, 3.0f, ""),

    table::choice(Param::Lfo1Shape, "lfo1.shape", "LFO 1 Shape", kLfoShapeLabels, 0),
    table::cont(Param::Lfo1Rate, "lfo1.rate", "LFO 1 Rate", 0.01f, 100.0f, 5.0f, "Hz"),
    table::toggle(Param::Lfo1Sync, "lfo1.sync", "LFO 1 Tempo Sync", false),
    table::choice(Param::Lfo1Division, "lfo1.division", "LFO 1 Division", kDivisionLabels, 8),
    table::cont(Param::Lfo1Delay, "lfo1.delay", "LFO 1 Delay", 0.0f, 10000.0f, 0.0f, "ms"),
    table::cont(Param::Lfo1FadeIn, "lfo1.fadeIn", "LFO 1 Fade In", 0.0f, 10000.0f, 0.0f, "ms"),
    table::cont(Param::Lfo1Phase, "lfo1.phase", "LFO 1 Phase", 0.0f, 1.0f, 0.0f, ""),
    table::choice(Param::Lfo1Mode, "lfo1.mode", "LFO 1 Mode", kLfoModeLabels, 1),
    table::choice(Param::Lfo2Shape, "lfo2.shape", "LFO 2 Shape", kLfoShapeLabels, 0),
    table::cont(Param::Lfo2Rate, "lfo2.rate", "LFO 2 Rate", 0.01f, 100.0f, 5.0f, "Hz"),
    table::toggle(Param::Lfo2Sync, "lfo2.sync", "LFO 2 Tempo Sync", false),
    table::choice(Param::Lfo2Division, "lfo2.division", "LFO 2 Division", kDivisionLabels, 8),
    table::cont(Param::Lfo2Delay, "lfo2.delay", "LFO 2 Delay", 0.0f, 10000.0f, 0.0f, "ms"),
    table::cont(Param::Lfo2FadeIn, "lfo2.fadeIn", "LFO 2 Fade In", 0.0f, 10000.0f, 0.0f, "ms"),
    table::cont(Param::Lfo2Phase, "lfo2.phase", "LFO 2 Phase", 0.0f, 1.0f, 0.0f, ""),
    table::choice(Param::Lfo2Mode, "lfo2.mode", "LFO 2 Mode", kLfoModeLabels, 1),

    table::choice(Param::Mod1Source, "mod1.source", "Mod 1 Source", kModSourceLabels, 0),
    table::choice(Param::Mod1Via, "mod1.via", "Mod 1 Via", kModSourceLabels, 0),
    table::choice(Param::Mod1Destination, "mod1.destination", "Mod 1 Destination", kModDestLabels, 0),
    table::cont(Param::Mod1Amount, "mod1.amount", "Mod 1 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod2Source, "mod2.source", "Mod 2 Source", kModSourceLabels, 0),
    table::choice(Param::Mod2Via, "mod2.via", "Mod 2 Via", kModSourceLabels, 0),
    table::choice(Param::Mod2Destination, "mod2.destination", "Mod 2 Destination", kModDestLabels, 0),
    table::cont(Param::Mod2Amount, "mod2.amount", "Mod 2 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod3Source, "mod3.source", "Mod 3 Source", kModSourceLabels, 0),
    table::choice(Param::Mod3Via, "mod3.via", "Mod 3 Via", kModSourceLabels, 0),
    table::choice(Param::Mod3Destination, "mod3.destination", "Mod 3 Destination", kModDestLabels, 0),
    table::cont(Param::Mod3Amount, "mod3.amount", "Mod 3 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod4Source, "mod4.source", "Mod 4 Source", kModSourceLabels, 0),
    table::choice(Param::Mod4Via, "mod4.via", "Mod 4 Via", kModSourceLabels, 0),
    table::choice(Param::Mod4Destination, "mod4.destination", "Mod 4 Destination", kModDestLabels, 0),
    table::cont(Param::Mod4Amount, "mod4.amount", "Mod 4 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod5Source, "mod5.source", "Mod 5 Source", kModSourceLabels, 0),
    table::choice(Param::Mod5Via, "mod5.via", "Mod 5 Via", kModSourceLabels, 0),
    table::choice(Param::Mod5Destination, "mod5.destination", "Mod 5 Destination", kModDestLabels, 0),
    table::cont(Param::Mod5Amount, "mod5.amount", "Mod 5 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod6Source, "mod6.source", "Mod 6 Source", kModSourceLabels, 0),
    table::choice(Param::Mod6Via, "mod6.via", "Mod 6 Via", kModSourceLabels, 0),
    table::choice(Param::Mod6Destination, "mod6.destination", "Mod 6 Destination", kModDestLabels, 0),
    table::cont(Param::Mod6Amount, "mod6.amount", "Mod 6 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod7Source, "mod7.source", "Mod 7 Source", kModSourceLabels, 0),
    table::choice(Param::Mod7Via, "mod7.via", "Mod 7 Via", kModSourceLabels, 0),
    table::choice(Param::Mod7Destination, "mod7.destination", "Mod 7 Destination", kModDestLabels, 0),
    table::cont(Param::Mod7Amount, "mod7.amount", "Mod 7 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod8Source, "mod8.source", "Mod 8 Source", kModSourceLabels, 0),
    table::choice(Param::Mod8Via, "mod8.via", "Mod 8 Via", kModSourceLabels, 0),
    table::choice(Param::Mod8Destination, "mod8.destination", "Mod 8 Destination", kModDestLabels, 0),
    table::cont(Param::Mod8Amount, "mod8.amount", "Mod 8 Amount", -48.0f, 48.0f, 0.0f, ""),

    table::cont(Param::FilterMorph, "filter.morph", "Filter Morph", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::FilterFm, "filter.fm", "Filter FM", 0.0f, 4.0f, 0.0f, "oct"),
    table::cont(Param::FilterFmRatio, "filter.fmRatio", "Filter FM Ratio", 0.25f, 16.0f, 1.0f, ""),
    table::cont(Param::FilterSaturation, "filter.saturation", "Filter Saturation", 0.0f, 1.0f, 0.0f, ""),
    table::choice(Param::FilterRouting, "filter.routing", "Filter Routing", kRoutingLabels, 0),
    table::choice(Param::Filter2Type, "filter2.type", "Filter 2 Type", kFilter2Labels, 0),
    table::cont(Param::Filter2Cutoff, "filter2.cutoff", "Filter 2 Cutoff", 20.0f, 20000.0f, 20000.0f, "Hz"),
    table::cont(Param::Filter2Resonance, "filter2.resonance", "Filter 2 Resonance", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::OscFm, "osc.fm", "Osc 2 to 1 FM", 0.0f, 4.0f, 0.0f, ""),
    table::cont(Param::OscRing, "osc.ring", "Ring Level", 0.0f, 1.0f, 0.0f, ""),
    table::choice(Param::Wt1Warp, "wt1.warp", "WT 1 Warp", kWarpLabels, 0),
    table::cont(Param::Wt1WarpAmount, "wt1.warpAmount", "WT 1 Warp Amount", 0.0f, 1.0f, 0.0f, ""),
    table::choice(Param::Wt2Warp, "wt2.warp", "WT 2 Warp", kWarpLabels, 0),
    table::cont(Param::Wt2WarpAmount, "wt2.warpAmount", "WT 2 Warp Amount", 0.0f, 1.0f, 0.0f, ""),

    table::choice(Param::Fm6Algorithm, "fm6.algorithm", "FM 6 Algorithm", kAlgorithm6Labels, 0),
    table::cont(Param::Op5Ratio, "op5.ratio", "Op 5 Ratio", 0.25f, 32.0f, 1.0f, ""),
    table::cont(Param::Op5Detune, "op5.detune", "Op 5 Detune", -100.0f, 100.0f, 0.0f, "cents"),
    table::toggle(Param::Op5Fixed, "op5.fixed", "Op 5 Fixed", false),
    table::cont(Param::Op5Frequency, "op5.frequency", "Op 5 Frequency", 1.0f, 20000.0f, 440.0f, "Hz"),
    table::cont(Param::Op5Level, "op5.level", "Op 5 Level", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op5Velocity, "op5.velocity", "Op 5 Velocity", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op5KeyScale, "op5.keyScale", "Op 5 Key Scale", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op5Attack, "op5.attack", "Op 5 Attack", 0.0f, 20000.0f, 1.0f, "ms"),
    table::cont(Param::Op5Decay, "op5.decay", "Op 5 Decay", 0.0f, 20000.0f, 500.0f, "ms"),
    table::cont(Param::Op5Sustain, "op5.sustain", "Op 5 Sustain", 0.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Op5Release, "op5.release", "Op 5 Release", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::Op6Ratio, "op6.ratio", "Op 6 Ratio", 0.25f, 32.0f, 1.0f, ""),
    table::cont(Param::Op6Detune, "op6.detune", "Op 6 Detune", -100.0f, 100.0f, 0.0f, "cents"),
    table::toggle(Param::Op6Fixed, "op6.fixed", "Op 6 Fixed", false),
    table::cont(Param::Op6Frequency, "op6.frequency", "Op 6 Frequency", 1.0f, 20000.0f, 440.0f, "Hz"),
    table::cont(Param::Op6Level, "op6.level", "Op 6 Level", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op6Velocity, "op6.velocity", "Op 6 Velocity", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op6KeyScale, "op6.keyScale", "Op 6 Key Scale", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Op6Attack, "op6.attack", "Op 6 Attack", 0.0f, 20000.0f, 1.0f, "ms"),
    table::cont(Param::Op6Decay, "op6.decay", "Op 6 Decay", 0.0f, 20000.0f, 500.0f, "ms"),
    table::cont(Param::Op6Sustain, "op6.sustain", "Op 6 Sustain", 0.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Op6Release, "op6.release", "Op 6 Release", 0.0f, 20000.0f, 300.0f, "ms"),
    table::cont(Param::PitchEnvAmount, "pitchEnv.amount", "Pitch Env Amount", -48.0f, 48.0f, 0.0f, "st"),
    table::cont(Param::PitchEnvAttack, "pitchEnv.attack", "Pitch Env Attack", 0.0f, 20000.0f, 0.0f, "ms"),
    table::cont(Param::PitchEnvDecay, "pitchEnv.decay", "Pitch Env Decay", 0.0f, 20000.0f, 200.0f, "ms"),

    table::choice(Param::Lfo3Shape, "lfo3.shape", "LFO 3 Shape", kLfoShapeLabels, 0),
    table::cont(Param::Lfo3Rate, "lfo3.rate", "LFO 3 Rate", 0.01f, 100.0f, 5.0f, "Hz"),
    table::toggle(Param::Lfo3Sync, "lfo3.sync", "LFO 3 Tempo Sync", false),
    table::choice(Param::Lfo3Division, "lfo3.division", "LFO 3 Division", kDivisionLabels, 8),
    table::cont(Param::Lfo3Delay, "lfo3.delay", "LFO 3 Delay", 0.0f, 10000.0f, 0.0f, "ms"),
    table::cont(Param::Lfo3FadeIn, "lfo3.fadeIn", "LFO 3 Fade In", 0.0f, 10000.0f, 0.0f, "ms"),
    table::cont(Param::Lfo3Phase, "lfo3.phase", "LFO 3 Phase", 0.0f, 1.0f, 0.0f, ""),
    table::choice(Param::Lfo3Mode, "lfo3.mode", "LFO 3 Mode", kLfoModeLabels, 1),
    table::choice(Param::Lfo4Shape, "lfo4.shape", "LFO 4 Shape", kLfoShapeLabels, 0),
    table::cont(Param::Lfo4Rate, "lfo4.rate", "LFO 4 Rate", 0.01f, 100.0f, 5.0f, "Hz"),
    table::toggle(Param::Lfo4Sync, "lfo4.sync", "LFO 4 Tempo Sync", false),
    table::choice(Param::Lfo4Division, "lfo4.division", "LFO 4 Division", kDivisionLabels, 8),
    table::cont(Param::Lfo4Delay, "lfo4.delay", "LFO 4 Delay", 0.0f, 10000.0f, 0.0f, "ms"),
    table::cont(Param::Lfo4FadeIn, "lfo4.fadeIn", "LFO 4 Fade In", 0.0f, 10000.0f, 0.0f, "ms"),
    table::cont(Param::Lfo4Phase, "lfo4.phase", "LFO 4 Phase", 0.0f, 1.0f, 0.0f, ""),
    table::choice(Param::Lfo4Mode, "lfo4.mode", "LFO 4 Mode", kLfoModeLabels, 1),

    table::choice(Param::Mod9Source, "mod9.source", "Mod 9 Source", kModSourceLabels, 0),
    table::choice(Param::Mod9Via, "mod9.via", "Mod 9 Via", kModSourceLabels, 0),
    table::choice(Param::Mod9Destination, "mod9.destination", "Mod 9 Destination", kModDestLabels, 0),
    table::cont(Param::Mod9Amount, "mod9.amount", "Mod 9 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod10Source, "mod10.source", "Mod 10 Source", kModSourceLabels, 0),
    table::choice(Param::Mod10Via, "mod10.via", "Mod 10 Via", kModSourceLabels, 0),
    table::choice(Param::Mod10Destination, "mod10.destination", "Mod 10 Destination", kModDestLabels, 0),
    table::cont(Param::Mod10Amount, "mod10.amount", "Mod 10 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod11Source, "mod11.source", "Mod 11 Source", kModSourceLabels, 0),
    table::choice(Param::Mod11Via, "mod11.via", "Mod 11 Via", kModSourceLabels, 0),
    table::choice(Param::Mod11Destination, "mod11.destination", "Mod 11 Destination", kModDestLabels, 0),
    table::cont(Param::Mod11Amount, "mod11.amount", "Mod 11 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod12Source, "mod12.source", "Mod 12 Source", kModSourceLabels, 0),
    table::choice(Param::Mod12Via, "mod12.via", "Mod 12 Via", kModSourceLabels, 0),
    table::choice(Param::Mod12Destination, "mod12.destination", "Mod 12 Destination", kModDestLabels, 0),
    table::cont(Param::Mod12Amount, "mod12.amount", "Mod 12 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod13Source, "mod13.source", "Mod 13 Source", kModSourceLabels, 0),
    table::choice(Param::Mod13Via, "mod13.via", "Mod 13 Via", kModSourceLabels, 0),
    table::choice(Param::Mod13Destination, "mod13.destination", "Mod 13 Destination", kModDestLabels, 0),
    table::cont(Param::Mod13Amount, "mod13.amount", "Mod 13 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod14Source, "mod14.source", "Mod 14 Source", kModSourceLabels, 0),
    table::choice(Param::Mod14Via, "mod14.via", "Mod 14 Via", kModSourceLabels, 0),
    table::choice(Param::Mod14Destination, "mod14.destination", "Mod 14 Destination", kModDestLabels, 0),
    table::cont(Param::Mod14Amount, "mod14.amount", "Mod 14 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod15Source, "mod15.source", "Mod 15 Source", kModSourceLabels, 0),
    table::choice(Param::Mod15Via, "mod15.via", "Mod 15 Via", kModSourceLabels, 0),
    table::choice(Param::Mod15Destination, "mod15.destination", "Mod 15 Destination", kModDestLabels, 0),
    table::cont(Param::Mod15Amount, "mod15.amount", "Mod 15 Amount", -48.0f, 48.0f, 0.0f, ""),
    table::choice(Param::Mod16Source, "mod16.source", "Mod 16 Source", kModSourceLabels, 0),
    table::choice(Param::Mod16Via, "mod16.via", "Mod 16 Via", kModSourceLabels, 0),
    table::choice(Param::Mod16Destination, "mod16.destination", "Mod 16 Destination", kModDestLabels, 0),
    table::cont(Param::Mod16Amount, "mod16.amount", "Mod 16 Amount", -48.0f, 48.0f, 0.0f, ""),

    table::integer(Param::Mseg1Points, "mseg1.points", "MSEG 1 Points", 1, 8, 2, ""),
    table::toggle(Param::Mseg1Loop, "mseg1.loop", "MSEG 1 Loop", false),
    table::integer(Param::Mseg1LoopStart, "mseg1.loopStart", "MSEG 1 Loop Start", 1, 8, 1, ""),
    table::integer(Param::Mseg1LoopEnd, "mseg1.loopEnd", "MSEG 1 Loop End", 1, 8, 2, ""),
    table::cont(Param::Mseg1Time1, "mseg1.time1", "MSEG 1 Time 1", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg1Time2, "mseg1.time2", "MSEG 1 Time 2", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg1Time3, "mseg1.time3", "MSEG 1 Time 3", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg1Time4, "mseg1.time4", "MSEG 1 Time 4", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg1Time5, "mseg1.time5", "MSEG 1 Time 5", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg1Time6, "mseg1.time6", "MSEG 1 Time 6", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg1Time7, "mseg1.time7", "MSEG 1 Time 7", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg1Time8, "mseg1.time8", "MSEG 1 Time 8", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg1Level1, "mseg1.level1", "MSEG 1 Level 1", -1.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Mseg1Level2, "mseg1.level2", "MSEG 1 Level 2", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Level3, "mseg1.level3", "MSEG 1 Level 3", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Level4, "mseg1.level4", "MSEG 1 Level 4", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Level5, "mseg1.level5", "MSEG 1 Level 5", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Level6, "mseg1.level6", "MSEG 1 Level 6", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Level7, "mseg1.level7", "MSEG 1 Level 7", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Level8, "mseg1.level8", "MSEG 1 Level 8", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Curve1, "mseg1.curve1", "MSEG 1 Curve 1", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Curve2, "mseg1.curve2", "MSEG 1 Curve 2", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Curve3, "mseg1.curve3", "MSEG 1 Curve 3", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Curve4, "mseg1.curve4", "MSEG 1 Curve 4", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Curve5, "mseg1.curve5", "MSEG 1 Curve 5", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Curve6, "mseg1.curve6", "MSEG 1 Curve 6", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Curve7, "mseg1.curve7", "MSEG 1 Curve 7", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg1Curve8, "mseg1.curve8", "MSEG 1 Curve 8", -1.0f, 1.0f, 0.0f, ""),
    table::integer(Param::Mseg2Points, "mseg2.points", "MSEG 2 Points", 1, 8, 2, ""),
    table::toggle(Param::Mseg2Loop, "mseg2.loop", "MSEG 2 Loop", false),
    table::integer(Param::Mseg2LoopStart, "mseg2.loopStart", "MSEG 2 Loop Start", 1, 8, 1, ""),
    table::integer(Param::Mseg2LoopEnd, "mseg2.loopEnd", "MSEG 2 Loop End", 1, 8, 2, ""),
    table::cont(Param::Mseg2Time1, "mseg2.time1", "MSEG 2 Time 1", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg2Time2, "mseg2.time2", "MSEG 2 Time 2", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg2Time3, "mseg2.time3", "MSEG 2 Time 3", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg2Time4, "mseg2.time4", "MSEG 2 Time 4", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg2Time5, "mseg2.time5", "MSEG 2 Time 5", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg2Time6, "mseg2.time6", "MSEG 2 Time 6", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg2Time7, "mseg2.time7", "MSEG 2 Time 7", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg2Time8, "mseg2.time8", "MSEG 2 Time 8", 0.0f, 20000.0f, 100.0f, "ms"),
    table::cont(Param::Mseg2Level1, "mseg2.level1", "MSEG 2 Level 1", -1.0f, 1.0f, 1.0f, ""),
    table::cont(Param::Mseg2Level2, "mseg2.level2", "MSEG 2 Level 2", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Level3, "mseg2.level3", "MSEG 2 Level 3", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Level4, "mseg2.level4", "MSEG 2 Level 4", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Level5, "mseg2.level5", "MSEG 2 Level 5", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Level6, "mseg2.level6", "MSEG 2 Level 6", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Level7, "mseg2.level7", "MSEG 2 Level 7", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Level8, "mseg2.level8", "MSEG 2 Level 8", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Curve1, "mseg2.curve1", "MSEG 2 Curve 1", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Curve2, "mseg2.curve2", "MSEG 2 Curve 2", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Curve3, "mseg2.curve3", "MSEG 2 Curve 3", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Curve4, "mseg2.curve4", "MSEG 2 Curve 4", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Curve5, "mseg2.curve5", "MSEG 2 Curve 5", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Curve6, "mseg2.curve6", "MSEG 2 Curve 6", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Curve7, "mseg2.curve7", "MSEG 2 Curve 7", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::Mseg2Curve8, "mseg2.curve8", "MSEG 2 Curve 8", -1.0f, 1.0f, 0.0f, ""),

    table::integer(Param::SeqSteps, "seq.steps", "Sequencer Steps", 1, 16, 8, ""),
    table::cont(Param::SeqRate, "seq.rate", "Sequencer Rate", 0.01f, 100.0f, 2.0f, "Hz"),
    table::toggle(Param::SeqSync, "seq.sync", "Sequencer Tempo Sync", false),
    table::choice(Param::SeqDivision, "seq.division", "Sequencer Division", kDivisionLabels, 8),
    table::cont(Param::SeqGlide, "seq.glide", "Sequencer Glide", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep1, "seq.step1", "Sequencer Step 1", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep2, "seq.step2", "Sequencer Step 2", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep3, "seq.step3", "Sequencer Step 3", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep4, "seq.step4", "Sequencer Step 4", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep5, "seq.step5", "Sequencer Step 5", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep6, "seq.step6", "Sequencer Step 6", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep7, "seq.step7", "Sequencer Step 7", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep8, "seq.step8", "Sequencer Step 8", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep9, "seq.step9", "Sequencer Step 9", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep10, "seq.step10", "Sequencer Step 10", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep11, "seq.step11", "Sequencer Step 11", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep12, "seq.step12", "Sequencer Step 12", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep13, "seq.step13", "Sequencer Step 13", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep14, "seq.step14", "Sequencer Step 14", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep15, "seq.step15", "Sequencer Step 15", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::SeqStep16, "seq.step16", "Sequencer Step 16", -1.0f, 1.0f, 0.0f, ""),

    table::integer(Param::MpeBendRange, "mpe.bendRange", "Note Bend Range", 0, 96, 48, "st"),

    table::cont(Param::StringDamping, "string.damping", "String Damping", 0.0f, 1.0f, 0.3f, ""),
    table::cont(Param::StringBrightness, "string.brightness", "String Brightness", 0.0f, 1.0f, 0.7f, ""),
    table::cont(Param::StringPick, "string.pick", "String Pick Position", 0.02f, 0.5f, 0.2f, ""),
    table::cont(Param::StringDecay, "string.decay", "String Decay", 50.0f, 20000.0f, 3000.0f, "ms"),
    table::choice(Param::ModalMaterial, "modal.material", "Modal Material", kMaterialLabels, 1),
    table::cont(Param::ModalDecay, "modal.decay", "Modal Decay", 50.0f, 20000.0f, 2000.0f, "ms"),
    table::cont(Param::ModalBrightness, "modal.brightness", "Modal Brightness", 0.0f, 1.0f, 0.5f, ""),
    table::cont(Param::ModalStrike, "modal.strike", "Modal Strike Position", 0.02f, 0.5f, 0.2f, ""),
    table::integer(Param::AdditivePartials, "additive.partials", "Additive Partials", 1, 64, 32, ""),
    table::cont(Param::AdditiveTilt, "additive.tilt", "Additive Tilt", 0.0f, 3.0f, 1.0f, ""),
    table::cont(Param::AdditiveOddEven, "additive.oddEven", "Additive Odd Even", -1.0f, 1.0f, 0.0f, ""),
    table::cont(Param::AdditiveStretch, "additive.stretch", "Additive Stretch", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::GrainSize, "grain.size", "Grain Size", 5.0f, 500.0f, 80.0f, "ms"),
    table::cont(Param::GrainDensity, "grain.density", "Grain Density", 1.0f, 200.0f, 25.0f, "Hz"),
    table::cont(Param::GrainPosition, "grain.position", "Grain Position", 0.0f, 1.0f, 0.0f, ""),
    table::cont(Param::GrainSpray, "grain.spray", "Grain Spray", 0.0f, 1.0f, 0.1f, ""),
    table::choice(Param::FmRate, "fm.rate", "FM Rate", kFmRateLabels, 0),
    table::toggle(Param::FilterLadderSelfOscillation, "filter.ladderSelfOscillation", "Ladder Self Oscillation", true),
}};

/** @brief True when the table is in Param order, ids are unique and every
 *  default lies in its range. */
constexpr bool tableIsConsistent() noexcept
{
    std::array<std::string_view, kNumParams> ids {};
    for (int i = 0; i < kNumParams; ++i)
    {
        const ParamInfo& a = kParams[static_cast<size_t>(i)];
        if (static_cast<int>(a.param) != i) return false;
        if (!(a.minValue <= a.defValue && a.defValue <= a.maxValue)) return false;
        ids[static_cast<size_t>(i)] = a.id;
    }
    // Sorted, so duplicates are neighbours: within every compiler's
    // constant-evaluation budget, unlike comparing all pairs.
    std::sort(ids.begin(), ids.end());
    return std::adjacent_find(ids.begin(), ids.end()) == ids.end();
}
static_assert(tableIsConsistent(), "Synthesizer parameter table out of order, duplicated or out of range");

/** @brief Index of the parameter with this id, or -1. */
[[nodiscard]] inline int findParam(std::string_view id) noexcept
{
    for (int i = 0; i < kNumParams; ++i)
        if (id == kParams[static_cast<size_t>(i)].id) return i;
    return -1;
}

/**
 * @brief Keyboard tuning: the pitch of each of the 128 MIDI keys, from a
 *        scale and a keyboard mapping in the Scala text formats.
 *
 * A new Tuning is twelve-tone equal temperament with key 69 at 440 Hz.
 * loadScale() replaces the scale and loadKeyboardMapping() the way its
 * degrees lie on the keys; each can be loaded, replaced or dropped without
 * the other.
 *
 * **Scale (.scl text).** Lines whose first non-blank character is `!` are
 * comments. The first other line is a description (any text, it may be
 * empty), the next one the number of notes N (1 to 4096), and then come N
 * pitches, one per line: a value written with a point is in cents and may
 * be negative (`701.955`), any other is a ratio of positive integers
 * (`3/2`, or `2` for 2/1). Text after the value is ignored. Degree 0 is 1/1
 * and is not listed; the last pitch is the period the scale repeats at,
 * which need not be an octave.
 *
 * **Keyboard mapping (.kbm text).** Comments as above, then one value per
 * line, in this order: the size M of the map (0 to 1024; 0 is a linear
 * mapping), the first and the last key to tune, the middle key (where scale
 * degree 0, the first entry of the map, sits), the reference key, the
 * frequency of the reference key in Hz, the formal octave (the scale degree
 * that one repetition of the map spans) and up to M entries: the scale
 * degree of each key of the pattern, or `x` for a key that does not sound.
 * Entries left out at the end are `x`.
 *
 * Both texts may end their lines with LF, CR LF or CR. Blank lines are
 * skipped (the description aside), and a line left over after the last
 * pitch or the last entry makes the text malformed: its count does not
 * describe it.
 *
 * Pitch of a key: with a linear mapping, key k plays the scale degree
 * (k - middle) and the formal octave is not used: the scale repeats at its
 * own size. With a map, it plays the entry at (k - middle) modulo M plus the
 * formal octave for every whole repetition of the map between the two keys,
 * and the pattern continues below the middle key. Degree d of a scale of N
 * notes lies floor(d / N) periods, plus its own pitch inside the period,
 * above degree 0. The frequency of a key is the reference frequency times
 * 2^(c / 1200), where c is the cents from the reference key's degree up to
 * its own. A reference key that the map leaves out takes the degree a
 * linear mapping would give it (reference - middle), so that its frequency
 * still places the scale; the key itself stays silent. Keys outside the
 * first and last key and keys on an `x` are unmapped: they have no
 * frequency, and a note should not start on them.
 *
 * Integers beyond a million in magnitude (a degree, a formal octave) are
 * refused as malformed. A tuned pitch is kept within twenty octaves of
 * 440 Hz, MIDI pitch -171 to 309, so every mapped key has a finite, positive
 * frequency whatever the text holds.
 *
 * Threading: a plain value type without synchronization. loadScale() and
 * loadKeyboardMapping() allocate and belong on a control thread; reset(),
 * clearKeyboardMapping() and the queries do not allocate. The queries read
 * tables that the other calls rewrite, so a Tuning shared between threads
 * needs the caller's own hand-over; keyPitches() returns a copy for that.
 */
class Tuning
{
public:
    /** @brief Twelve-tone equal temperament with key 69 at 440 Hz. */
    Tuning() noexcept { rebuild(); }

    /**
     * @brief Returns to twelve-tone equal temperament with key 69 at 440 Hz:
     *        the scale and the keyboard mapping are dropped. Does not
     *        allocate.
     */
    void reset() noexcept
    {
        scaleCents_.clear();
        clearKeyboardMapping();
    }

    /**
     * @brief Replaces the scale with the one a Scala .scl text describes
     *        (format in the class notes). The keyboard mapping stays.
     *        Allocates: control thread.
     * @param scl  The whole text of the file.
     * @return False, the tuning unchanged, when the text is malformed: no
     *         note count, a count outside 1 to 4096 or different from the
     *         number of pitch lines, a ratio that is zero or negative, a
     *         pitch further than a thousand octaves from 1/1, or a line that
     *         is not a pitch.
     */
    [[nodiscard]] bool loadScale(std::string_view scl)
    {
        std::string_view rest = withoutByteOrderMark(scl);
        std::string_view line;
        if (!nextLine(rest, line, true)) return false;   // the description: any text
        int notes = 0;
        if (!nextLine(rest, line, false) || !parseInteger(line, notes)) return false;
        if ((notes < 1) || (notes > kMaxScaleSize)) return false;

        std::vector<double> parsed;
        parsed.reserve(static_cast<size_t>(notes));
        for (int i = 0; i < notes; ++i)
        {
            double pitchCents = 0.0;
            if (!nextLine(rest, line, false) || !parsePitch(line, pitchCents)) return false;
            parsed.push_back(pitchCents);
        }
        if (nextLine(rest, line, false)) return false;   // more pitches than the count

        scaleCents_.swap(parsed);
        rebuild();
        return true;
    }

    /**
     * @brief Replaces the keyboard mapping with the one a Scala .kbm text
     *        describes (format in the class notes). The scale stays.
     *        Allocates: control thread.
     * @param kbm  The whole text of the file.
     * @return False, the tuning unchanged, when the text is malformed: a
     *         value missing or not a number, a map size outside 0 to 1024, a
     *         key outside 0 to 127, a first key above the last, a reference
     *         frequency that is not positive and finite, an entry that is
     *         neither an integer nor `x`, or more entries than the map size.
     */
    [[nodiscard]] bool loadKeyboardMapping(std::string_view kbm)
    {
        std::string_view rest = withoutByteOrderMark(kbm);
        std::string_view line;
        const auto integer = [&rest, &line](int& out) noexcept {
            return nextLine(rest, line, false) && parseInteger(line, out);
        };
        int mapSize = 0;
        int firstKey = 0;
        int lastKey = 0;
        int middleKey = 0;
        int referenceKey = 0;
        int formalOctave = 0;
        double referenceHz = 0.0;
        if (!integer(mapSize) || !integer(firstKey) || !integer(lastKey)) return false;
        if (!integer(middleKey) || !integer(referenceKey)) return false;
        if (!nextLine(rest, line, false) || !parseFrequency(line, referenceHz)) return false;
        if (!integer(formalOctave)) return false;

        if ((mapSize < 0) || (mapSize > kMaxMapSize)) return false;
        if (!isKey(firstKey) || !isKey(lastKey) || !isKey(middleKey) || !isKey(referenceKey)) return false;
        if (firstKey > lastKey) return false;

        std::vector<int> parsed(static_cast<size_t>(mapSize), kUnmapped);
        for (int& entry : parsed)
        {
            if (!nextLine(rest, line, false)) break;   // entries left out at the end stay unmapped
            if (!parseMapEntry(line, entry)) return false;
        }
        if (nextLine(rest, line, false)) return false;   // more entries than the map size

        map_.swap(parsed);
        firstKey_ = firstKey;
        lastKey_ = lastKey;
        middleKey_ = middleKey;
        referenceKey_ = referenceKey;
        referenceHz_ = referenceHz;
        formalOctave_ = formalOctave;
        rebuild();
        return true;
    }

    /**
     * @brief Returns to the default keyboard mapping: linear over every key,
     *        scale degree 0 on key 60, key 69 at 440 Hz. The scale stays.
     *        Does not allocate.
     */
    void clearKeyboardMapping() noexcept
    {
        map_.clear();
        firstKey_ = 0;
        lastKey_ = 127;
        middleKey_ = 60;
        referenceKey_ = 69;
        referenceHz_ = 440.0;
        formalOctave_ = 0;
        rebuild();
    }

    /**
     * @brief Whether a key sounds.
     * @param key  MIDI key, clamped to 0..127.
     * @return False for a key the mapping leaves out (`x`) or that lies
     *         outside its first and last key.
     */
    [[nodiscard]] bool isMapped(int key) const noexcept { return hertz_[slot(key)] > 0.0; }

    /**
     * @brief Frequency of a key.
     * @param key  MIDI key, clamped to 0..127.
     * @return Hz; 0 for an unmapped key.
     */
    [[nodiscard]] double keyFrequency(int key) const noexcept { return hertz_[slot(key)]; }

    /**
     * @brief Pitch of a key on the equal-tempered MIDI scale where key 69 is
     *        440 Hz: 69 + 12 log2(frequency / 440).
     * @param key  MIDI key, clamped to 0..127.
     * @return Fractional MIDI pitch; the key itself for an unmapped key.
     */
    [[nodiscard]] double keyPitch(int key) const noexcept { return pitch_[slot(key)]; }

    /**
     * @brief Number of notes in one period of the scale.
     * @return The note count of the loaded scale; 12 without one.
     */
    [[nodiscard]] int scaleSize() const noexcept
    {
        return scaleCents_.empty() ? 12 : static_cast<int>(scaleCents_.size());
    }

    /**
     * @brief The pitch of every key, as a table to hand to the audio thread.
     * @return keyPitch() of keys 0 to 127, in float.
     */
    [[nodiscard]] std::array<float, 128> keyPitches() const noexcept
    {
        std::array<float, 128> pitches {};
        for (size_t k = 0; k < pitches.size(); ++k) pitches[k] = static_cast<float>(pitch_[k]);
        return pitches;
    }

private:
    static constexpr int kMaxScaleSize = 4096;
    static constexpr int kMaxMapSize = 1024;
    // Largest magnitude of an integer in a text (a count, a key, a degree):
    // with it the degree of any key, and its cents, stay far inside an int
    // and a double.
    static constexpr double kMaxInteger = 1.0e6;
    // Furthest a pitch of a scale may lie from 1/1: a thousand octaves.
    static constexpr double kMaxCents = 1.2e6;
    // Decimals read after a point. The ones beyond change nothing a double
    // holds at these magnitudes, and the divisor stays an exact power of ten.
    static constexpr int kMaxDecimals = 20;
    // Twenty octaves either side of 440 Hz (about 0.0004 Hz to 460 MHz).
    static constexpr double kMinPitch = 69.0 - 240.0;
    static constexpr double kMaxPitch = 69.0 + 240.0;
    // Map entry of a key that does not sound.
    static constexpr int kUnmapped = std::numeric_limits<int>::min();

    static constexpr bool isKey(int key) noexcept { return (key >= 0) && (key <= 127); }
    static constexpr bool isDigit(char c) noexcept { return (c >= '0') && (c <= '9'); }
    static constexpr bool isBlank(char c) noexcept { return c == ' ' || c == '\t'; }

    static size_t slot(int key) noexcept { return static_cast<size_t>(std::clamp(key, 0, 127)); }

    // Quotient rounded towards minus infinity (divisor above 0), so that keys
    // and degrees below the origin continue the pattern above it.
    static constexpr int floorDiv(int value, int divisor) noexcept
    {
        const int quotient = value / divisor;
        return (value % divisor < 0) ? quotient - 1 : quotient;
    }

    // -- Text ------------------------------------------------------------------

    // A text saved as UTF-8 by some editors starts with a byte order mark,
    // which would turn a first comment line into data.
    static std::string_view withoutByteOrderMark(std::string_view text) noexcept
    {
        if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
        return text;
    }

    static size_t skipBlanks(std::string_view text, size_t pos) noexcept
    {
        while (pos < text.size() && isBlank(text[pos])) ++pos;
        return pos;
    }

    // Takes the next line that is not a comment off the front of `rest`; the
    // line ends at LF, CR LF or CR. Blank lines are skipped too unless
    // `keepBlank` (the description of a scale may be empty). False at the end
    // of the text.
    static bool nextLine(std::string_view& rest, std::string_view& line, bool keepBlank) noexcept
    {
        while (!rest.empty())
        {
            const size_t end = rest.find_first_of("\r\n");
            if (end == std::string_view::npos)
            {
                line = rest;
                rest = std::string_view {};
            }
            else
            {
                line = rest.substr(0, end);
                const bool twoBytes = rest[end] == '\r' && end + 1 < rest.size() && rest[end + 1] == '\n';
                rest.remove_prefix(end + (twoBytes ? size_t { 2 } : size_t { 1 }));
            }
            const size_t first = skipBlanks(line, 0);
            if (first == line.size())
            {
                if (keepBlank) return true;
            }
            else if (line[first] != '!')
            {
                return true;
            }
        }
        return false;
    }

    // Reads a run of decimal digits at `pos` into `value` (times ten plus
    // the digit: exact up to 2^53, rounded beyond) and returns how many.
    static size_t readDigits(std::string_view text, size_t& pos, double& value) noexcept
    {
        size_t digits = 0;
        while (pos < text.size() && isDigit(text[pos]))
        {
            value = value * 10.0 + static_cast<double>(text[pos] - '0');
            ++pos;
            ++digits;
        }
        return digits;
    }

    // Ten to a whole power by repeated multiplication: exact up to 10^22,
    // which a library's pow() does not promise.
    static double powerOfTen(int exponent) noexcept
    {
        double power = 1.0;
        for (int i = 0; i < exponent; ++i) power *= 10.0;
        return power;
    }

    // Reads "digits", "digits.digits", "digits." or ".digits" at `pos` as one
    // integer, `mantissa`, and the number of `decimals` it carries: the value
    // is the mantissa over ten to the decimals. With up to 15 digits both are
    // exact, so that one division gives the double nearest to the text.
    // False without a digit.
    static bool readDecimal(std::string_view text, size_t& pos, double& mantissa, int& decimals,
                            bool& hasPoint) noexcept
    {
        mantissa = 0.0;
        decimals = 0;
        size_t digits = readDigits(text, pos, mantissa);
        hasPoint = pos < text.size() && text[pos] == '.';
        if (hasPoint)
        {
            ++pos;
            while (pos < text.size() && isDigit(text[pos]))
            {
                if (decimals < kMaxDecimals)
                {
                    mantissa = mantissa * 10.0 + static_cast<double>(text[pos] - '0');
                    ++decimals;
                }
                ++pos;
                ++digits;
            }
        }
        return digits > 0;
    }

    // An integer at the start of the line (blanks and a sign allowed before
    // it) that a blank or the end of the line follows; the rest is ignored.
    // "100.0" and "9/8" are therefore not integers.
    static bool parseInteger(std::string_view line, int& out) noexcept
    {
        size_t pos = skipBlanks(line, 0);
        const bool negative = pos < line.size() && line[pos] == '-';
        if (pos < line.size() && (line[pos] == '-' || line[pos] == '+')) ++pos;
        double magnitude = 0.0;
        if (readDigits(line, pos, magnitude) == 0) return false;
        if (pos < line.size() && !isBlank(line[pos])) return false;
        if (!(magnitude <= kMaxInteger)) return false;
        out = static_cast<int>(negative ? -magnitude : magnitude);
        return true;
    }

    // One pitch of a scale, in cents above 1/1. A value with a point is in
    // cents and may carry a sign; any other is a ratio "a/b" or "a" of
    // positive integers, blanks allowed around the slash. What follows the
    // value is ignored, a point in that text included.
    static bool parsePitch(std::string_view line, double& cents) noexcept
    {
        size_t pos = skipBlanks(line, 0);
        const bool negative = pos < line.size() && line[pos] == '-';
        if (pos < line.size() && (line[pos] == '-' || line[pos] == '+')) ++pos;
        double mantissa = 0.0;
        int decimals = 0;
        bool hasPoint = false;
        if (!readDecimal(line, pos, mantissa, decimals, hasPoint)) return false;
        double value = 0.0;
        if (hasPoint)
        {
            value = mantissa / powerOfTen(decimals);
            if (negative) value = -value;
        }
        else
        {
            if (negative) return false;
            double denominator = 1.0;
            const size_t slash = skipBlanks(line, pos);
            if (slash < line.size() && line[slash] == '/')
            {
                size_t next = skipBlanks(line, slash + 1);
                double below = 0.0;
                if (readDigits(line, next, below) > 0) denominator = below;
                else if (slash == pos) return false;   // "5/" or "5/x": a ratio cut short
            }
            if (!(mantissa > 0.0) || !(denominator > 0.0)) return false;
            value = 1200.0 * std::log2(mantissa / denominator);
        }
        if (!std::isfinite(value) || std::abs(value) > kMaxCents) return false;
        cents = value;
        return true;
    }

    // The reference frequency: a positive decimal number, a power of ten
    // allowed after it ("4.4e2"). What follows is ignored.
    static bool parseFrequency(std::string_view line, double& hz) noexcept
    {
        size_t pos = skipBlanks(line, 0);
        if (pos < line.size() && line[pos] == '+') ++pos;
        double mantissa = 0.0;
        int decimals = 0;
        bool hasPoint = false;
        if (!readDecimal(line, pos, mantissa, decimals, hasPoint)) return false;
        int exponent = -decimals;
        if (pos < line.size() && (line[pos] == 'e' || line[pos] == 'E'))
        {
            size_t next = pos + 1;
            const bool negative = next < line.size() && line[next] == '-';
            if (next < line.size() && (line[next] == '-' || line[next] == '+')) ++next;
            double power = 0.0;
            if (readDigits(line, next, power) > 0)
            {
                // A power beyond 400 is kept at 400: the result is 0 or
                // infinite either way, and both are refused below.
                const int whole = static_cast<int>(std::min(power, 400.0));
                exponent += negative ? -whole : whole;
            }
        }
        // One multiplication or one division by a power of ten.
        const double value = (exponent < 0) ? mantissa / powerOfTen(-exponent) : mantissa * powerOfTen(exponent);
        if (!std::isfinite(value) || !(value > 0.0)) return false;
        hz = value;
        return true;
    }

    // One entry of the map: a scale degree, or "x" for a key left out.
    static bool parseMapEntry(std::string_view line, int& entry) noexcept
    {
        const size_t pos = skipBlanks(line, 0);
        if (pos < line.size() && (line[pos] == 'x' || line[pos] == 'X'))
        {
            entry = kUnmapped;
            return true;
        }
        return parseInteger(line, entry);
    }

    // -- Pitch -----------------------------------------------------------------

    // Cents of any scale degree above degree 0: whole periods plus the pitch
    // of its step inside the period.
    [[nodiscard]] double degreeCents(int degree) const noexcept
    {
        if (scaleCents_.empty()) return 100.0 * static_cast<double>(degree);
        const int size = static_cast<int>(scaleCents_.size());
        const int periods = floorDiv(degree, size);
        const int step = degree - periods * size;
        const double inside = (step == 0) ? 0.0 : scaleCents_[static_cast<size_t>(step - 1)];
        return static_cast<double>(periods) * scaleCents_.back() + inside;
    }

    // Scale degree the mapping puts on a key, the first and last key not
    // considered. False when the key's entry is "x".
    [[nodiscard]] bool keyDegree(int key, int& degree) const noexcept
    {
        const int offset = key - middleKey_;
        if (map_.empty())
        {
            degree = offset;
            return true;
        }
        const int size = static_cast<int>(map_.size());
        const int repetition = floorDiv(offset, size);
        const int entry = map_[static_cast<size_t>(offset - repetition * size)];
        if (entry == kUnmapped) return false;
        degree = entry + repetition * formalOctave_;
        return true;
    }

    // Works the two tables out from the scale and the mapping.
    void rebuild() noexcept
    {
        // A reference key that the map leaves out still needs a degree for
        // its frequency to place the scale: it takes the one a linear mapping
        // from the middle key would give it, and nothing else of the map
        // changes. The key itself stays unmapped. The reference key need not
        // lie between the first and the last key either.
        int referenceDegree = 0;
        if (!keyDegree(referenceKey_, referenceDegree)) referenceDegree = referenceKey_ - middleKey_;
        const double referenceCents = degreeCents(referenceDegree);
        const double referencePitch = 69.0 + 12.0 * std::log2(referenceHz_ / 440.0);

        for (int key = 0; key < 128; ++key)
        {
            const size_t k = static_cast<size_t>(key);
            int degree = 0;
            if ((key < firstKey_) || (key > lastKey_) || !keyDegree(key, degree))
            {
                pitch_[k] = static_cast<double>(key);
                hertz_[k] = 0.0;
                continue;
            }
            // Cents above the reference key: exactly 0 on its own degree, so
            // that such a key sounds the reference frequency to the last bit.
            const double cents = (degree == referenceDegree) ? 0.0 : degreeCents(degree) - referenceCents;
            const double exact = referencePitch + cents / 100.0;
            const double pitch = std::clamp(exact, kMinPitch, kMaxPitch);
            double hz = referenceHz_ * std::exp2(cents / 1200.0);
            // A pitch that had to be brought into the range, or factors that
            // left the range of a double on the way: the frequency is that
            // of the pitch kept.
            if (pitch != exact || !std::isfinite(hz) || !(hz > 0.0))
                hz = 440.0 * std::exp2((pitch - 69.0) / 12.0);
            pitch_[k] = pitch;
            hertz_[k] = hz;
        }
    }

    std::vector<double> scaleCents_;     // Cents of degrees 1..N above degree 0; empty: twelve equal steps.
    std::vector<int> map_;               // Degree of each key of the pattern, kUnmapped for "x"; empty: linear.
    int firstKey_ = 0;                   // Keys outside first..last are unmapped.
    int lastKey_ = 127;
    int middleKey_ = 60;                 // Where degree 0, the first entry of the map, sits.
    int referenceKey_ = 69;
    int formalOctave_ = 0;               // Degrees one repetition of the map spans; unused while linear.
    double referenceHz_ = 440.0;
    std::array<double, 128> pitch_ {};   // MIDI pitch of each key; the key itself when unmapped.
    std::array<double, 128> hertz_ {};   // Frequency of each key; 0 when unmapped, above 0 otherwise.
};

} // namespace synthesizer

/**
 * @class Synthesizer
 * @brief Polyphonic synthesizer with analog, FM, wavetable, string, modal,
 *        additive and granular engines and a sample source.
 *
 * @code
 *   dspark::Synthesizer<float> synth;
 *   synth.prepare({ 48000.0, 512, 2 }, 16);
 *   using P = dspark::Synthesizer<float>::Param;
 *   synth.setParameter(P::Osc1Wave, 3.0f);          // pulse
 *   synth.setParameter(P::FilterCutoff, 1200.0f);
 *   synth.setParameter(P::FilterEnvAmount, 4.0f);   // octaves
 *   // audio thread, per block:
 *   synth.noteOn(48, 0.9f, offsetInBlock);
 *   synth.processBlock(output);
 * @endcode
 *
 * @tparam T Sample type (float or double).
 */
template <FloatType T>
class Synthesizer
{
public:
    /** Maximum queued events between processBlock calls. Events beyond
     *  this capacity are ignored; hosts must split dense spans beforehand.
     *  Every event kind shares the same queue. */
    static constexpr int kMaxEvents = 1024;

    using Engine = synthesizer::Engine;
    using VoiceMode = synthesizer::VoiceMode;
    using GlideMode = synthesizer::GlideMode;
    using PhaseMode = synthesizer::PhaseMode;
    using OscWave = synthesizer::OscWave;
    using TriangleShape = synthesizer::TriangleShape;
    using SubWave = synthesizer::SubWave;
    using FilterType = synthesizer::FilterType;
    using LfoMode = synthesizer::LfoMode;
    using Filter2Type = synthesizer::Filter2Type;
    using FilterRouting = synthesizer::FilterRouting;
    using WarpMode = synthesizer::WarpMode;
    using ModalMaterial = synthesizer::ModalMaterial;
    using Tuning = synthesizer::Tuning;
    using ModSource = synthesizer::ModSource;
    using ModDest = synthesizer::ModDest;
    using Param = synthesizer::Param;
    using ParamInfo = synthesizer::ParamInfo;

    static constexpr int kNumParams = synthesizer::kNumParams;
    static constexpr int kMaxUnison = synthesizer::kMaxUnison;
    static constexpr int kModSlots = synthesizer::kModSlots;
    static constexpr int kMaxPolyphony = synthesizer::kMaxPolyphony;
    static constexpr int kNumLfos = synthesizer::kNumLfos;
    static constexpr int kNumOperators = synthesizer::kNumOperators;
    static constexpr int kNumMsegs = synthesizer::kNumMsegs;
    static constexpr int kMsegPoints = synthesizer::kMsegPoints;
    static constexpr int kSeqSteps = synthesizer::kSeqSteps;
    static constexpr int kMaxPartials = synthesizer::kMaxPartials;
    static constexpr int kNumModes = synthesizer::kNumModes;
    /// Lowest pitch of the comb filter and of the string engine: the period
    /// their delay lines hold.
    static constexpr double kLowestDelayHz = 27.5;
    /// The rate the FM engines, the string engine and the comb filter run
    /// at, at least: they render at the power of two times the internal rate
    /// that reaches it (four times at 44.1 and 48 kHz without oversampling,
    /// within the four times the base rate their delay lines hold), so they
    /// sound the same at every quality.oversampling factor.
    static constexpr double kEngineRate = 176400.0;
    /// fm.rate High: the FM engines' rate over their standard rate.
    static constexpr int kHighFactor = 32;
    static_assert(kHighFactor % 8 == 0, "a stretch of fm.rate High is a multiple of eight samples (FmKernels.inl)");
    /// fm.rate High comes down in two stages: by kHighPre through a
    /// kHighOrder-fold moving average (its zeros lie on every multiple of the
    /// rate it brings down to) with its fall across the audio band made good
    /// (highTaps()), then by kHighStage through the elliptic decimators of the
    /// standard rate's kind.
    static constexpr int kHighStage = 4;
    static constexpr int kHighPre = kHighFactor / kHighStage;
    static constexpr int kHighOrder = 6;
    static constexpr int kHighTaps = kHighOrder * (kHighPre - 1) + 1 + 3 * kHighPre;
    /// kHighTaps up to a multiple of four (zeros), as the kernel reads them.
    static constexpr int kHighTapsRead = (kHighTaps + 3) / 4 * 4;
    /// Base-rate samples between modulation evaluations (interpolated between).
    static constexpr int kControlPeriod = 16;

    /** @brief The description of a parameter. */
    [[nodiscard]] static constexpr const ParamInfo& getParamInfo(Param p) noexcept
    {
        return synthesizer::kParams[static_cast<size_t>(std::clamp(static_cast<int>(p), 0, kNumParams - 1))];
    }

    /** @brief Index of the parameter with this id, or -1. */
    [[nodiscard]] static int findParam(std::string_view id) noexcept { return synthesizer::findParam(id); }

    // -- Construction ---------------------------------------------------------------

    Synthesizer() noexcept
    {
        for (int i = 0; i < kNumParams; ++i)
        {
            values_[static_cast<size_t>(i)].store(info(i).defValue, std::memory_order_relaxed);
            params_[static_cast<size_t>(i)] = info(i).defValue;
        }
        for (auto& t : tuning_) t.store(0.0f, std::memory_order_relaxed);
    }

    ~Synthesizer()
    {
        delete pending_.exchange(nullptr, std::memory_order_acq_rel);
        delete retired_.exchange(nullptr, std::memory_order_acq_rel);
        delete fading_;
        delete active_;
    }

    Synthesizer(const Synthesizer&) = delete;
    Synthesizer& operator=(const Synthesizer&) = delete;

    // -- Lifecycle ------------------------------------------------------------------

    /**
     * @brief Allocates the voices, buffers and oversamplers and builds the
     *        shared tables (minBLEP, sample kernel, built-in wavetables).
     * @param spec      Sample rate and the largest block (channels are taken
     *                  from the view at processBlock()).
     * @param maxVoices Polyphony available to `voice.polyphony`, 1..kMaxPolyphony.
     *                  Spare voices for stealing fades are added on top.
     */
    void prepare(const AudioSpec& spec, int maxVoices = 16)
    {
        if (!(spec.sampleRate > 0.0) || !std::isfinite(spec.sampleRate) || spec.maxBlockSize < 1)
            return;
        prepared_ = false;
        baseRate_ = spec.sampleRate;
        maxBlock_ = spec.maxBlockSize;
        maxVoices_ = std::clamp(maxVoices, 1, kMaxPolyphony);
        voices_ = std::vector<Voice>(static_cast<size_t>(2 * maxVoices_ + 2));
        for (auto& v : voices_)
            for (auto& u : v.uni) u.reader.allocate();
        weights_.assign(static_cast<size_t>(Reader::kWeightsLength), T(0));
        // One entry per key and member channel, plus unchannelled notes.
        // The audio thread only inserts after removing any matching note.
        held_.resize(128 * 17);
        // Delay lines of the comb filter and of the string engine: the
        // longest period they play, at four times the base rate.
        int lineLength = 64;
        while (lineLength < (1 << 22)
               && static_cast<double>(lineLength) < 4.0 * baseRate_ / kLowestDelayHz + 8.0)
            lineLength *= 2;
        lineMask_ = lineLength - 1;
        for (auto& v : voices_)
        {
            v.stringLine.assign(static_cast<size_t>(lineLength), T(0));
            for (auto& line : v.combLine) line.assign(static_cast<size_t>(lineLength), T(0));
        }
        for (auto& b : mix_) b.assign(static_cast<size_t>(maxBlock_), T(0));
        const AudioSpec osSpec { baseRate_, maxBlock_, 2 };
        os2_.prepare(osSpec);
        os4_.prepare(osSpec);
        // The engines' and the comb's own rate (configureRate()): for an
        // internal rate of 1x and of 2x, the factor that brings it to
        // kEngineRate. Elliptic half-bands keep 20 kHz and delay a few
        // samples; the 4x internal rate already reaches it.
        using Os = Oversampling<T, 2>;
        for (int slot = 0; slot < 2; ++slot)
        {
            const double rate = baseRate_ * static_cast<double>(1 << slot);
            const int extra = Os::factorForRate(rate, kEngineRate, 4 >> slot);
            if (extra < 2) continue;
            const AudioSpec slotSpec { rate, kSourceBlock, 2 };
            const auto s = static_cast<size_t>(slot);
            for (auto& v : voices_)
            {
                v.engineDown[s] = Os(extra, Os::Quality::Maximum, Os::Mode::PolyphaseIir, Os::Depth::Preset, Os::Band::Audible);
                v.engineDown[s].prepare(slotSpec);
                v.combTrip[s] = Os(extra, Os::Quality::Maximum, Os::Mode::PolyphaseIir, Os::Depth::Preset, Os::Band::Audible);
                v.combTrip[s].prepare(slotSpec);
            }
        }
        // One High FM decimator per distinct engine rate. The voice
        // factors can reach the same rate (all three reach 192 kHz at
        // 48 kHz). A factor change stops the voices and each new note
        // resets its own decimator, so those factors can use one slot.
        for (int slot = 0; slot < 3; ++slot)
        {
            const double rate = baseRate_ * static_cast<double>(1 << slot);
            if (Os::factorForRate(rate, kEngineRate, 4 >> slot) > 1) continue;
            const AudioSpec slotSpec { rate, kSourceBlock, 2 };
            for (auto& v : voices_)
            {
                auto& down = v.engineHigh[static_cast<size_t>(slot)];
                down = Os(kHighStage, Os::Quality::Maximum, Os::Mode::PolyphaseIir, Os::Depth::Preset, Os::Band::Audible);
                down.prepare(slotSpec);
            }
        }
        for (auto& b : high_) b.assign(static_cast<size_t>(kSourceBlock * kHighStage), 0.0);
        // Shared tables, built here and never on the audio thread.
        (void)Reader::polyphaseTable();
        for (int b = 0; b < WavetableBank::kNumBuiltins; ++b)
            (void)WavetableBank::builtin(static_cast<WavetableBank::Builtin>(b));
        (void)MinBlepTable<T>::instance();

        snapshotParameters(true);
        refreshMatrix();
        refreshPartials();
        configureRate(oversamplingFactor());
        reset();
        prepared_ = true;
    }

    /** @brief Silences every voice, drops queued events and restarts the
     *  note count, the controllers and the free LFOs, at the parameters as
     *  they are set now: the master volume starts at its value, not on its
     *  way there from the last block's. Audio thread. */
    void reset() noexcept
    {
        // The parameters are read at a block's start: one set since the last
        // block would otherwise reach this reset late (a volume set before a
        // reset came in from the old one, 3.5 dB over in the first 50 ms of
        // a chord whose volume had moved from -6 to -13.5 dB).
        if (prepared_) snapshotParameters(false);
        for (auto& v : voices_) v.active = false;
        eventCount_ = 0;
        sustainPedal_ = false;
        bend_ = 0.0;
        modWheel_ = 0.0;
        pressure_ = 0.0;
        expression_ = 1.0;
        breath_ = 0.0;
        noteCounter_ = 0;
        clock_ = 0;
        timeHi_ = 0;
        heldCount_ = 0;
        lastPitch_ = -1.0;
        haveLastPitch_ = false;
        noteBend_.fill(0.0);
        notePressure_.fill(0.0);
        noteTimbre_.fill(0.0);
        for (int k = 0; k < kNumLfos; ++k)
        {
            freeLfo_[static_cast<size_t>(k)].anchorCycles = p(lfoParam(k, 6));
            freeLfo_[static_cast<size_t>(k)].anchorTime = 0;
        }
        masterGain_ = decibelsToGain(static_cast<double>(p(Param::MasterVolume)), -200.0);
        os2_.reset();
        os4_.reset();
        activeVoices_.store(0, std::memory_order_relaxed);
    }

    /** @brief Output delay in base-rate samples (0 at 1x; 64 at 2x, 68 at 4x). */
    [[nodiscard]] int getLatency() const noexcept { return latency_.load(std::memory_order_relaxed); }

    /** @brief Voices sounding after the last block, stealing fades included. */
    [[nodiscard]] int getActiveVoiceCount() const noexcept
    {
        return activeVoices_.load(std::memory_order_relaxed);
    }

    /** @brief Polyphony prepared (the upper bound of `voice.polyphony`). */
    [[nodiscard]] int getMaxVoices() const noexcept { return maxVoices_; }

    // -- Parameters (any thread) ------------------------------------------------------

    /** @brief Sets a parameter, clamped to its range and rounded to its
     *  steps; NaN is ignored. Takes effect at the next block. */
    void setParameter(Param param, float value) noexcept
    {
        const int i = static_cast<int>(param);
        if (i < 0 || i >= kNumParams || value != value) return;
        const ParamInfo& pinfo = info(i);
        float v = std::clamp(value, pinfo.minValue, pinfo.maxValue);
        if (pinfo.steps > 0) v = std::round(v);
        values_[static_cast<size_t>(i)].store(v, std::memory_order_relaxed);
    }

    /** @brief Sets a parameter by id; false for an unknown id. */
    bool setParameter(std::string_view id, float value) noexcept
    {
        const int i = findParam(id);
        if (i < 0) return false;
        setParameter(static_cast<Param>(i), value);
        return true;
    }

    /** @brief The value last set (any thread). */
    [[nodiscard]] float getParameter(Param param) const noexcept
    {
        const int i = std::clamp(static_cast<int>(param), 0, kNumParams - 1);
        return values_[static_cast<size_t>(i)].load(std::memory_order_relaxed);
    }

    /** @brief Tempo for tempo-synced LFOs, 1..999 BPM (default 120). */
    void setTempo(double bpm) noexcept
    {
        if (!(bpm >= 1.0) || !(bpm <= 999.0)) return;
        tempo_.store(static_cast<float>(bpm), std::memory_order_relaxed);
    }

    // -- Tuning (any thread) ------------------------------------------------------------

    /**
     * @brief Retunes the keyboard: every key takes the pitch `tuning` gives
     *        it (a Scala scale and keyboard mapping, see synthesizer::Tuning).
     *
     * A key the mapping leaves out stops answering noteOn(). The pitch of a
     * key is read when its note starts (and when a mono voice moves to it),
     * so sounding notes keep theirs. Key tracking, key scaling and sample
     * zones still go by the key number. Lock free; the table is not part of
     * getState().
     */
    void setTuning(const Tuning& tuning) noexcept
    {
        for (int k = 0; k < 128; ++k)
        {
            const float offset = tuning.isMapped(k)
                ? static_cast<float>(tuning.keyPitch(k) - static_cast<double>(k))
                : std::numeric_limits<float>::quiet_NaN();
            tuning_[static_cast<size_t>(k)].store(offset, std::memory_order_relaxed);
        }
    }

    /** @brief Back to twelve-tone equal temperament, key 69 at 440 Hz. */
    void clearTuning() noexcept
    {
        for (auto& t : tuning_) t.store(0.0f, std::memory_order_relaxed);
    }

    // -- Samples and wavetables (control thread) ------------------------------------------

    /**
     * @brief Replaces the zones the sample source plays (sample.level).
     *
     * Validates and copies every zone (Sampler's rules) and publishes them
     * without blocking the audio thread. A note plays the FIRST zone whose key
     * and velocity ranges contain it, so velocity layers and multisamples
     * work, but zones are not layered as in Sampler. The user wavetable is
     * kept.
     * @return False (zones unchanged) when a zone is invalid.
     */
    bool setSampleZones(std::span<const SampleZoneSpec<T>> zones)
    {
        auto built = std::make_shared<std::vector<ZoneData>>();
        built->reserve(zones.size());
        for (const auto& z : zones)
        {
            ZoneData d;
            if (!detail::buildSampleZone(z, d)) return false;
            built->push_back(std::move(d));
        }
        controlZones_ = std::move(built);
        publishContent();
        return true;
    }

    /** @brief One zone over the whole keyboard and velocity range. */
    bool loadSample(AudioBufferView<const T> audio, double sampleRate, int rootKey = 60)
    {
        SampleZoneSpec<T> z;
        z.audio = audio;
        z.sampleRate = sampleRate;
        z.rootKey = rootKey;
        return setSampleZones(std::span<const SampleZoneSpec<T>>(&z, 1));
    }

    /** @brief Removes the sample zones (the user wavetable is kept). */
    void clearSampleZones()
    {
        controlZones_.reset();
        publishContent();
    }

    /**
     * @brief Loads the user wavetable (bank "User"): consecutive single-cycle
     *        frames, analysed as WavetableBank::loadFrames() does.
     * @return False (unchanged) on invalid frames.
     */
    bool loadUserWavetable(const T* frames, int frameSize, int numFrames)
    {
        auto bank = std::make_shared<WavetableBank>();
        if (!bank->loadFrames(frames, frameSize, numFrames)) return false;
        controlWavetable_ = std::move(bank);
        publishContent();
        return true;
    }

    // -- Events (audio thread) -------------------------------------------------------------

    /** @brief Starts a note `offset` samples into the next block; velocity
     *  0..1 (0 is a note-off, as in MIDI). */
    void noteOn(int key, T velocity, int offset = 0) noexcept
    {
        noteOnTuned(key, velocity, T(0), offset);
    }

    /** @brief Starts a note with individual fine tuning in cents, clamped to
     *  -100..100. The tuned pitch is the glide target and combines with
     *  master tuning, oscillators/zones and pitch bend. Key identity,
     *  key modulation/tracking and sample-zone selection use the integer key.
     *  Fixed-frequency FM operators and untracked sample sources ignore it. Mono/legato return
     *  restores the tuning of the most recent key still held.
     *  Non-finite velocity or tuning is ignored. Zero velocity is note-off.
     *  Audio thread; the event applies at offset in the next block. */
    void noteOnTuned(int key, T velocity, T tuningCents, int offset = 0) noexcept
    {
        if (!std::isfinite(velocity) || !std::isfinite(tuningCents)) return;
        if (velocity <= T(0)) { noteOff(key, T(0), offset); return; }
        push({ EventType::NoteOn, std::clamp(key, 0, 127),
               std::clamp(static_cast<double>(velocity), 0.0, 1.0), offset,
               std::clamp(static_cast<double>(tuningCents), -100.0, 100.0) });
    }

    /** @brief Releases a note; releaseVelocity 0..1 is a modulation source. */
    void noteOff(int key, T releaseVelocity = T(0), int offset = 0) noexcept
    {
        const double rv = std::isfinite(releaseVelocity) ? static_cast<double>(releaseVelocity) : 0.0;
        push({ EventType::NoteOff, std::clamp(key, 0, 127), std::clamp(rv, 0.0, 1.0), offset });
    }

    /** @brief Pitch bend, -1..+1 (scaled by voice.bendRange semitones). */
    void setPitchBend(T bend, int offset = 0) noexcept
    {
        if (!std::isfinite(bend)) return;
        push({ EventType::Bend, 0, std::clamp(static_cast<double>(bend), -1.0, 1.0), offset });
    }

    /** @brief Mod wheel (CC 1), 0..1. */
    void setModWheel(T value, int offset = 0) noexcept { pushController(EventType::ModWheel, 0, value, offset); }

    /** @brief Channel pressure, 0..1. */
    void setChannelPressure(T value, int offset = 0) noexcept { pushController(EventType::Pressure, 0, value, offset); }

    /** @brief Polyphonic pressure of one key, 0..1. */
    void setPolyPressure(int key, T value, int offset = 0) noexcept
    {
        pushController(EventType::PolyPressure, std::clamp(key, 0, 127), value, offset);
    }

    /**
     * @brief Starts a note on an expression channel, 1..16 (others count as
     *        no channel): the per-note controllers setNotePitchBend(),
     *        setNotePressure() and setNoteTimbre() of that channel reach the
     *        notes started on it and no others (MIDI polyphonic expression's
     *        member channels). Velocity as in noteOn().
     */
    void noteOnChannel(int channel, int key, T velocity, int offset = 0) noexcept
    {
        if (!std::isfinite(velocity)) return;
        if (velocity <= T(0)) { noteOffChannel(channel, key, T(0), offset); return; }
        Event e { EventType::NoteOn, std::clamp(key, 0, 127),
                  std::clamp(static_cast<double>(velocity), 0.0, 1.0), offset };
        e.channel = noteChannel(channel);
        push(e);
    }

    /** @brief Releases the notes of a key started on an expression channel.
     *  In mono and legato the last note still held resumes on its own
     *  channel, even if both channels played the same key. */
    void noteOffChannel(int channel, int key, T releaseVelocity = T(0), int offset = 0) noexcept
    {
        const double rv = std::isfinite(releaseVelocity) ? static_cast<double>(releaseVelocity) : 0.0;
        Event e { EventType::NoteOff, std::clamp(key, 0, 127), std::clamp(rv, 0.0, 1.0), offset };
        e.channel = noteChannel(channel);
        push(e);
    }

    /** @brief Pitch bend of an expression channel's notes, -1..+1 (scaled by
     *  mpe.bendRange semitones, added to the global bend). The pitch moves
     *  to it without a step. Also the Note Bend modulation source. */
    void setNotePitchBend(int channel, T bend, int offset = 0) noexcept
    {
        if (!std::isfinite(bend)) return;
        Event e { EventType::NoteBend, 0, std::clamp(static_cast<double>(bend), -1.0, 1.0), offset };
        e.channel = noteChannel(channel);
        push(e);
    }

    /** @brief Pressure of an expression channel's notes, 0..1 (the Pressure
     *  source takes the largest of it, the key's and the channel pressure). */
    void setNotePressure(int channel, T value, int offset = 0) noexcept
    {
        if (!std::isfinite(value)) return;
        Event e { EventType::NotePressure, 0, std::clamp(static_cast<double>(value), 0.0, 1.0), offset };
        e.channel = noteChannel(channel);
        push(e);
    }

    /** @brief Timbre of an expression channel's notes, 0..1 (MIDI controller
     *  74 of a member channel): the Timbre modulation source. */
    void setNoteTimbre(int channel, T value, int offset = 0) noexcept
    {
        if (!std::isfinite(value)) return;
        Event e { EventType::NoteTimbre, 0, std::clamp(static_cast<double>(value), 0.0, 1.0), offset };
        e.channel = noteChannel(channel);
        push(e);
    }

    /** @brief Sustain pedal: while down, released keys keep sounding. */
    void setSustainPedal(bool down, int offset = 0) noexcept
    {
        push({ EventType::Pedal, 0, down ? 1.0 : 0.0, offset });
    }

    /**
     * @brief A MIDI control change, value 0..1: 1 mod wheel, 2 breath,
     *        11 expression (it also scales the amplifier, as MIDI defines),
     *        64 sustain pedal (down at 0.5 and above), 120 and 123 all notes
     *        off. Other controllers are ignored.
     */
    void setController(int controller, T value, int offset = 0) noexcept
    {
        switch (controller)
        {
            case 1:  setModWheel(value, offset); break;
            case 2:  pushController(EventType::Breath, 0, value, offset); break;
            case 11: pushController(EventType::Expression, 0, value, offset); break;
            case 64: if (std::isfinite(value)) setSustainPedal(value >= T(0.5), offset); break;
            case 120:
            case 123: allNotesOff(offset); break;
            default: break;
        }
    }

    /** @brief Releases every sounding note (and lifts the pedal). */
    void allNotesOff(int offset = 0) noexcept { push({ EventType::AllOff, 0, 0.0, offset }); }

    // -- Processing (audio thread) ------------------------------------------------------

    /**
     * @brief Renders the block, overwriting `out`, and applies the queued
     *        events at their offsets. Allocation free, lock free. A block
     *        longer than prepare()'s maxBlockSize is rendered in pieces.
     */
    void processBlock(AudioBufferView<T> out) noexcept
    {
        DenormalGuard guard;
        const int n = out.getNumSamples();
        const int nCh = out.getNumChannels();
        for (int c = 0; c < nCh; ++c)
            std::fill_n(out.getChannel(c), n, T(0));
        if (!prepared_) { eventCount_ = 0; return; }
        if (n <= 0) return;   // a host flush: the queued events wait for real samples

        adoptPending();
        snapshotParameters(false);

        // The parameters hold for the whole block (the events change none of
        // them), so filter.ladderSelfOscillation is tested once here and
        // every other setting renders through main's renderPiece().
        const bool selfOscillating = ip(Param::FilterLadderSelfOscillation) != 0
                                  && isLadder(static_cast<FilterType>(ip(Param::FilterType)));
        int e = 0;
        for (int start = 0; start < n; start += maxBlock_)
        {
            const int len = std::min(maxBlock_, n - start);
            if (selfOscillating) [[unlikely]]
                renderSelfOscillatingPiece(out, start, len, e, start + len >= n);
            else
                renderPiece<false>(out, start, len, e, start + len >= n);
        }
        eventCount_ = 0;

        retireFadedContent();
        int count = 0;
        for (const auto& v : voices_) count += v.active ? 1 : 0;
        activeVoices_.store(count, std::memory_order_relaxed);
    }

    // -- State (setup/UI thread) ----------------------------------------------------------

    /** @brief Serializes every parameter by id (allocates). Samples and the
     *  user wavetable are data, not parameters: they are not included. */
    [[nodiscard]] std::vector<uint8_t> getState() const
    {
        StateWriter w(stateId("SYNT"), 2);
        for (int i = 0; i < kNumParams; ++i)
            w.write(info(i).id, values_[static_cast<size_t>(i)].load(std::memory_order_relaxed));
        return w.blob();
    }

    /** @brief Restores parameters by id. Missing keys take the defaults of
     *  the saved version. Unknown keys are ignored and foreign blobs rejected. */
    bool setState(const uint8_t* data, size_t size)
    {
        StateReader r(data, size);
        if (!r.isValid() || r.processorId() != stateId("SYNT")) return false;
        for (int i = 0; i < kNumParams; ++i)
        {
            const auto param = static_cast<Param>(i);
            const bool oldDefault = r.processorVersion() < 2
                                 && (param == Param::PhaseMode || param == Param::FilterLadderSelfOscillation);
            setParameter(param, r.read(info(i).id, oldDefault ? 0.0f : info(i).defValue));
        }
        return true;
    }

private:
    // ===================================================================================
    // Types
    // ===================================================================================

    using Reader = detail::SampleReader<T>;
    using ZoneData = detail::SampleZoneData<T>;

    [[nodiscard]] static constexpr const ParamInfo& info(int i) noexcept
    {
        return synthesizer::kParams[static_cast<size_t>(i)];
    }

    /** Data the control thread publishes: sample zones and the user wavetable. */
    struct Content
    {
        std::shared_ptr<const std::vector<ZoneData>> zones;
        std::shared_ptr<const WavetableBank> wavetable;
    };

    /** A value interpolated linearly across one control period: its value at
     *  position `pos` of the period is start + step * pos, whatever the block
     *  boundaries inside the period. */
    struct Ramp
    {
        double start = 0.0, step = 0.0, target = 0.0;
        [[nodiscard]] double at(int pos) const noexcept { return start + step * static_cast<double>(pos); }
        void to(double next, double invPeriod) noexcept
        {
            start = target;
            target = next;
            step = (next - start) * invPeriod;
        }
        void snap(double value) noexcept { start = target = value; step = 0.0; }
        [[nodiscard]] bool live() const noexcept { return start > 0.0 || target > 0.0; }
    };

    /** A transcendental of the control tick, recomputed only when its input
     *  moves: the last input (none at first) and its value, the same bits a
     *  call would give. */
    struct Memo
    {
        double in = -1.0e300, out = 0.0;
        template <typename Fn>
        [[nodiscard]] double operator()(double x, Fn f) noexcept
        {
            if (x != in)
            {
                in = x;
                out = f(x);
            }
            return out;
        }
    };

    struct UnisonVoice
    {
        std::array<Oscillator<T>, 3> osc;
        std::array<bool, 3> oscOn {};
        std::array<Ramp, 3> freq;          ///< Hz: analog oscillators, wavetable 1 and 2, the engine's pitch.
        std::array<Ramp, 3> master;        ///< Hz: sync masters.
        std::array<double, 2> wtPhase {};
        std::array<double, 2> warpPhase {};            ///< Soft sync: the slave's phase.
        std::array<double, 2> warpDir {{ 1.0, 1.0 }};   ///< Soft sync: the slave's direction.
        std::array<WavetableBank::Mip, 2> mip {};
        std::array<double, kNumOperators> opPhase {};
        std::array<Ramp, kNumOperators> opFreq;        ///< Hz.
        double fb1 = 0.0, fb2 = 0.0;       ///< The feedback operator's last two outputs.
        int grainLeft = 0;                 ///< Granular engine: samples this grain still plays (0: free).
        int grainLength = 1;
        double grainGainL = 0.0, grainGainR = 0.0;
        Reader reader;
        bool readerOn = false;
        Ramp sampleRatio;
        double gainL = 1.0, gainR = 1.0;   ///< Unison spread.
        double detune = 1.0;               ///< Unison detune ratio.
        std::array<double, 3> spread {};   ///< Per-oscillator static drift ratio.
        double driftCents = 0.0;
        AnalogRandom::Generator<double> drift { 1 };
        /// Oscillator 1 under osc.fm, from the first block that renders it
        /// to the end of the note (see renderAnalogCoupled()).
        detail::ThroughZeroOscillator<T> throughZero;
    };

    /** fm.rate High: what a unison copy of an FM voice keeps from one
     *  stretch of kHighFactor samples (one sample at engineRate_) to the
     *  next. The standard rate feeds back the mean of the source's last two
     *  outputs, one and two standard samples old; the high rate feeds back its
     *  mean over that same stretch of time, the kHighFactor + 1 outputs from
     *  2 kHighFactor to kHighFactor samples back (Simpson), so the loop
     *  keeps its delay and its timbre at either rate. Those outputs are the
     *  last two stretches' (fed, the older at older * kHighFactor), and a
     *  stretch's samples never feed one another back (renderFmHigh()).
     *  heard: the last samples of the sum heard, which the filter
     *  down by kHighPre reads again. */
    struct HighState
    {
        static constexpr int kHeld = kHighTaps - kHighPre;
        std::array<double, 2 * kHighFactor> fed {};
        std::array<double, std::max(kHeld, 1)> heard {};
        int older = 0;
    };

    // Indices of the smoothed values in Voice::smooth.
    enum Smoothed : int
    {
        kOsc1Level, kOsc2Level, kOsc3Level, kSubLevel, kNoiseLevel, kSampleLevel,
        kPw1, kPw2, kPw3, kWt1Pos, kWt2Pos, kWt1Level, kWt2Level,
        kOp1Level, kOp2Level, kOp3Level, kOp4Level, kFeedback,
        kCutoff, kResonance, kDrive, kPan,
        kOp5Level, kOp6Level, kMorph, kFilterFm, kSaturation, kCutoff2, kResonance2,
        kOscFm, kRing, kWarp1, kWarp2, kNumSmoothed
    };

    /** A drawn envelope's place: the point it moves to, how long it has
     *  moved and the level it left. */
    struct MsegState
    {
        int segment = 0;
        double time = 0.0;      ///< Seconds into the segment.
        double from = 0.0;
        double value = 0.0;
        bool released = false;
    };

    struct Voice
    {
        bool active = false;
        bool held = false;
        bool sustained = false;
        bool firstTick = true;
        bool stereo = false;
        int key = 60;
        int unison = 1;
        int stealLeft = -1;
        int tickLeft = 0;
        int tickPos = 0;
        Engine engine = Engine::Analog;
        uint64_t age = 0;
        uint64_t seed = 0;
        int64_t ageHi = 0;                 ///< Samples since note-on at the internal rate.
        double velocity = 1.0;
        double tuningCents = 0.0;         ///< Latched per note, independent of key identity.
        double releaseVelocity = 0.0;
        double polyPressure = 0.0;
        double random = 0.0;
        double velGain = 1.0;
        // Pitch in semitones: a glide from glideFrom to key over glideTotal samples.
        double glideFrom = 60.0;
        double glideLeft = 0.0;
        double glideTotal = 0.0;
        double pitch = 60.0;               ///< Glided note pitch at the last tick.
        const Content* content = nullptr;
        const ZoneData* zone = nullptr;
        double zoneGainL = 1.0, zoneGainR = 1.0;
        uint32_t noise = 1;
        ADSREnvelope<double> amp;
        ADSREnvelope<double> env2, env3;   ///< Control rate.
        ADSREnvelope<double> pitchEnv;     ///< Control rate.
        std::array<ADSREnvelope<double>, kNumOperators> opEnv;
        std::array<Lfo<double>, kNumLfos> lfo;
        std::array<double, kNumLfos> lfoValue {};  ///< Last tick's outputs (LFO Rate sources).
        Lfo<double> seq;                   ///< The step sequencer (Lfo's Steps shape).
        std::array<MsegState, kNumMsegs> mseg {};
        int channel = 0;                   ///< Expression channel (0: none).
        std::array<double, kNumSmoothed> smooth {};   ///< 10 ms smoothed parameters.
        std::array<Ramp, 3> oscLevel;
        Ramp subLevel, noiseLevel, sampleLevel;
        std::array<Ramp, 3> pulseWidth;
        std::array<Ramp, 2> wtPosition, wtLevel;
        std::array<Ramp, kNumOperators> opLevel;
        Ramp feedback, g, resonance, svfK, drive, ampGain, panL, panR, subFreq;
        Ramp morph, filterFm, saturation, g2, k2, fmHz, combDelay, combOpen, oscFm, ring;
        std::array<Ramp, 2> warp;
        std::array<Ramp, 3> formantG;      ///< Formant filter: each band's integrator gain.
        std::array<Ramp, 2> formantA;      ///< Formant filter: the second and third bands' levels.
        // Keep the four integrators in double, also on the float bus.
        // The diode and K35 use the same history at their own precision.
        std::array<std::array<double, 4>, 2> ladder {};
        std::array<detail::TptSvfState<T>, 2> svf {};
        std::array<detail::TptSvfState<T>, 2> svf2 {};
        std::array<std::array<detail::TptSvfState<T>, 3>, 2> formant {};
        std::array<double, 2> satIn {}, satArea {};   ///< Saturator: last input and its antiderivative.
        double fmPhase = 0.0;              ///< Filter FM's sine.
        std::array<std::vector<T>, 2> combLine;
        std::array<T, 2> combLp {};
        int combWrite = 0;
        bool combDirty = false;
        // String engine: a delay line with a damping filter in its loop.
        std::vector<T> stringLine;
        Ramp stringDelay;                  ///< Samples.
        double stringGain = 0.0, stringCoef = 0.0, stringLp = 0.0;
        double stringDc = 0.0;             ///< What the loop holds still, kept out of the output.
        int stringWrite = 0;
        bool stringDirty = false;
        // Modal engine: one rotating resonator per mode.
        std::array<double, kNumModes> modeC {}, modeS {}, modeCos {}, modeSin {};
        double modalHz = -1.0;
        uint32_t modalStamp = 0;
        // Additive engine: one rotating phasor per partial.
        std::array<double, kMaxPartials> addC {}, addS {}, addCos {}, addSin {}, addAmp {}, addStep {};
        int addCount = 0;
        double addHz = -1.0;
        uint32_t addStamp = 0;
        // Granular engine: the unison slots' readers play its grains.
        double grainWait = 0.0;
        uint32_t grainSeed = 1;
        std::array<double, kNumModes> modeRadius {};   ///< Modal engine: each mode's decay per sample.
        double engineColor = 0.0;          ///< The Engine Color modulation the engine last took.
        Oscillator<T> sub;
        AnalogRandom::Generator<double> cutoffDrift { 1 };
        std::array<UnisonVoice, kMaxUnison> uni;
        // The FM engines and the string render at engineRate_ and come down
        // through engineDown; the comb goes up and back through combTrip.
        // One of each for an internal rate of 1x and of 2x (engineSlot()).
        std::array<Oversampling<T, 2>, 2> engineDown;
        std::array<Oversampling<T, 2>, 2> combTrip;
        // dampingPole() of the string's and the comb's damping amounts last
        // asked (-1: none yet), recomputed only when the amount moves.
        double stringAmount = -1.0, stringPole = 0.0;
        double combAmount = -1.0, combPole = 0.0;
        // fm.rate High, taken when the voice starts: the FM engines at
        // kHighFactor times engineRate_, brought down to it by a moving
        // average and engineHigh (one per engine rate) and on through
        // engineDown; what each unison copy keeps in highState.
        bool fmHigh = false;
        std::array<Oversampling<T, 2>, 3> engineHigh;
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
        static_assert(sizeof(simd::FmPeriod) <= sizeof(std::array<HighState, kMaxUnison>));
        union
        {
            std::array<HighState, kMaxUnison> highState {};
            simd::FmPeriod fmPeriod;
        };
#else
        std::array<HighState, kMaxUnison> highState {};
#endif
        // The control tick's pitch ratios (2^(st / 12) of each oscillator and
        // table, 2^(cents / 1200) of each operator) and each operator's key
        // scaling (10^(dB / 20)), recomputed only when their inputs move.
        std::array<Memo, 3> oscRatioMemo;
        std::array<Memo, 2> wtRatioMemo;
        std::array<Memo, kNumOperators> opCentsMemo, opKeyMemo;
        // Oscillator 1 runs on each unison copy's throughZero from the first
        // block osc.fm moves it until the note ends (or hard sync takes it).
        bool throughZero = false;
    };

    /** One voice's share of a render chunk, gathered before its filter runs. */
    static constexpr int kChunk = 128;
    struct Lane
    {
        Voice* voice = nullptr;
        int start = 0;   ///< First high-rate output index.
        int count = 0;   ///< Samples that reach the output.
        std::array<double, kChunk> l {}, r {}, gain {}, panL {}, panR {};
        std::array<double, kChunk> combL {}, combR {};   ///< The comb's output (combLane()).
        std::array<std::array<T, 4>, 2> state {};   ///< Diode and K35 integrators during this chunk.
        std::array<T, kChunk> g {}, q {}, drive {};   ///< q: resonance (ladder) or k (SVF).
        std::array<T, kChunk> g2 {}, k2 {}, morph {}, aux {}, aux2 {};   ///< Second filter; morph (comb: its loop's opening); comb delay.
        Filter2Type second = Filter2Type::Off;
        bool parallel = false;
        // Constant SVF controls occupy just the first entry until a
        // ramp starts, a value changes or a general mixer needs them.
        bool fixed = false;

        void expandControls(int n) noexcept
        {
            if (!fixed) return;
            fixed = false;
            std::fill_n(g.data(), n, g[0]);
            std::fill_n(q.data(), n, q[0]);
            std::fill_n(gain.data(), n, gain[0]);
            std::fill_n(panL.data(), n, panL[0]);
            std::fill_n(panR.data(), n, panR[0]);
        }
    };

    /// The most voices whose filters run interleaved, sample by sample. A filter
    /// sample is a chain of dependent operations: how many chains a core
    /// keeps in flight at a gain is a property of the core. Measured with 8
    /// and 32 voices on every filter model, four chains cost less than two
    /// only on Apple's arm64 cores (see flightOf() for the models).
#if defined(__APPLE__) && defined(__aarch64__)
    static constexpr int kFlight = 4;
#else
    static constexpr int kFlight = 2;
#endif

    /// Voices in flight for a filter model: kFlight for the ladders, the
    /// diode ladder, the K35 and the state-variable models, two for the
    /// two-pole, comb and formant models (four gained nothing on them).
    [[nodiscard]] static constexpr int flightOf(FilterType type) noexcept
    {
        const bool two = type == FilterType::Sem || type == FilterType::Comb || type == FilterType::Formant;
        return two ? 2 : kFlight;
    }

    enum class EventType
    {
        NoteOn, NoteOff, Pedal, Bend, ModWheel, Pressure, PolyPressure, Expression, Breath, AllOff,
        NoteBend, NotePressure, NoteTimbre
    };
    struct Event
    {
        EventType type;
        int key;
        double value;
        int offset;
        double tuningCents = 0.0;
        int channel = 0;
    };

    [[nodiscard]] static int noteChannel(int channel) noexcept
    {
        return (channel >= 1 && channel <= 16) ? channel : 0;
    }

    struct FreeLfo
    {
        double anchorCycles = 0.0;
        int64_t anchorTime = 0;
        double increment = 0.0;
    };

    // ===================================================================================
    // Parameter access
    // ===================================================================================

    [[nodiscard]] float p(Param param) const noexcept { return params_[static_cast<size_t>(param)]; }
    [[nodiscard]] int ip(Param param) const noexcept { return static_cast<int>(params_[static_cast<size_t>(param)]); }
    [[nodiscard]] static Param at(Param first, int offset) noexcept
    {
        return static_cast<Param>(static_cast<int>(first) + offset);
    }
    // Field offsets inside each repeated group of the table.
    [[nodiscard]] static Param oscParam(int k, int field) noexcept { return at(Param::Osc1Wave, 7 * k + field); }
    // Operators 5 and 6, LFOs 3 and 4, slots 9 to 16 and the wavetable
    // warps sit in later groups of the table.
    [[nodiscard]] static Param opParam(int k, int field) noexcept
    {
        return k < 4 ? at(Param::Op1Ratio, 11 * k + field) : at(Param::Op5Ratio, 11 * (k - 4) + field);
    }
    [[nodiscard]] static Param wtParam(int k, int field) noexcept
    {
        return field < 6 ? at(Param::Wt1Bank, 6 * k + field) : at(Param::Wt1Warp, 2 * k + field - 6);
    }
    [[nodiscard]] static Param envParam(int k, int field) noexcept { return at(Param::Env1Attack, 5 * k + field); }
    [[nodiscard]] static Param lfoParam(int k, int field) noexcept
    {
        return k < 2 ? at(Param::Lfo1Shape, 8 * k + field) : at(Param::Lfo3Shape, 8 * (k - 2) + field);
    }
    [[nodiscard]] static Param modParam(int k, int field) noexcept
    {
        return k < 8 ? at(Param::Mod1Source, 4 * k + field) : at(Param::Mod9Source, 4 * (k - 8) + field);
    }
    /// Fields of a drawn envelope: 0 points, 1 loop, 2 loop start, 3 loop
    /// end, then eight times, eight levels and eight curves.
    [[nodiscard]] static Param msegParam(int m, int field) noexcept { return at(Param::Mseg1Points, 28 * m + field); }
    [[nodiscard]] static ModSource lfoSource(int k) noexcept
    {
        return k < 2 ? static_cast<ModSource>(static_cast<int>(ModSource::Lfo1) + k)
                     : static_cast<ModSource>(static_cast<int>(ModSource::Lfo3) + k - 2);
    }
    [[nodiscard]] static ModDest lfoRateDest(int k) noexcept
    {
        return k < 2 ? static_cast<ModDest>(static_cast<int>(ModDest::Lfo1Rate) + k)
                     : static_cast<ModDest>(static_cast<int>(ModDest::Lfo3Rate) + k - 2);
    }
    [[nodiscard]] static ModDest opLevelDest(int k) noexcept
    {
        return k < 4 ? static_cast<ModDest>(static_cast<int>(ModDest::Op1Level) + k)
                     : static_cast<ModDest>(static_cast<int>(ModDest::Op5Level) + k - 4);
    }
    [[nodiscard]] static int opSmoothed(int k) noexcept { return k < 4 ? kOp1Level + k : kOp5Level + k - 4; }
    [[nodiscard]] bool sourceInUse(ModSource s) const noexcept
    {
        return (sourceMask_ & (1u << static_cast<unsigned>(s))) != 0u;
    }
    [[nodiscard]] static ModDest dest(ModDest first, int k) noexcept
    {
        return static_cast<ModDest>(static_cast<int>(first) + k);
    }

    [[nodiscard]] int oversamplingFactor() const noexcept
    {
        const int choice = ip(Param::Oversampling);
        return choice == 2 ? 4 : (choice == 1 ? 2 : 1);
    }

    /** Loads every parameter at a block start and applies what changed. */
    void snapshotParameters(bool force) noexcept
    {
        std::array<float, kNumParams> next {};
        for (int i = 0; i < kNumParams; ++i)
            next[static_cast<size_t>(i)] = values_[static_cast<size_t>(i)].load(std::memory_order_relaxed);
        const float tempo = tempo_.load(std::memory_order_relaxed);
        const bool tempoChanged = tempo != tempoApplied_;

        auto changed = [&](Param a, Param b) noexcept {
            if (force) return true;
            for (int i = static_cast<int>(a); i <= static_cast<int>(b); ++i)
                if (next[static_cast<size_t>(i)] != params_[static_cast<size_t>(i)]) return true;
            return false;
        };
        const bool envs = changed(Param::Env1Attack, Param::Env3Curve)
                       || changed(Param::PitchEnvAmount, Param::PitchEnvDecay);
        const bool ops = changed(Param::Op1Ratio, Param::Op4Release) || changed(Param::Op5Ratio, Param::Op6Release);
        const bool lfos = changed(Param::Lfo1Shape, Param::Lfo2Mode) || changed(Param::Lfo3Shape, Param::Lfo4Mode)
                       || changed(Param::SeqSteps, Param::SeqStep16) || tempoChanged;
        const bool matrix = changed(Param::Mod1Source, Param::Mod8Amount)
                         || changed(Param::Mod9Source, Param::Mod16Amount);
        const bool engines = changed(Param::StringDamping, Param::GrainSpray);
        const bool rate = !force && next[static_cast<size_t>(Param::Oversampling)]
                                    != params_[static_cast<size_t>(Param::Oversampling)];

        // Free LFOs re-anchor where they are now, so a rate change keeps the
        // phase continuous.
        std::array<double, kNumLfos> cyclesNow {};
        for (int k = 0; k < kNumLfos; ++k) cyclesNow[static_cast<size_t>(k)] = freeCycles(k, timeHi_);
        params_ = next;
        tempoApplied_ = tempo;
        if (matrix) refreshMatrix();
        if (engines)
        {
            refreshPartials();
            ++engineStamp_;
        }

        if (rate && prepared_) configureRate(oversamplingFactor());
        if (envs)
            for (auto& v : voices_) applyEnvelopes(v);
        if (ops)
            for (auto& v : voices_) applyOperatorEnvelopes(v);
        if (lfos)
        {
            for (int k = 0; k < kNumLfos; ++k)
            {
                auto& f = freeLfo_[static_cast<size_t>(k)];
                f.anchorCycles = cyclesNow[static_cast<size_t>(k)];
                f.anchorTime = timeHi_;
                f.increment = lfoRateHz(k) / internalRate_;
            }
            for (auto& v : voices_)
            {
                for (int k = 0; k < kNumLfos; ++k) applyLfo(v, k);
                applySequencer(v);
            }
        }
    }

    /** The slots that do something, in their order, and the sources they read. */
    void refreshMatrix() noexcept
    {
        slotCount_ = 0;
        sourceMask_ = 0;
        for (int s = 0; s < kModSlots; ++s)
        {
            const int d = ip(modParam(s, 2));
            const int a = ip(modParam(s, 0));
            if (d == 0 || a == 0 || p(modParam(s, 3)) == 0.0f) continue;
            slots_[static_cast<size_t>(slotCount_++)] = s;
            sourceMask_ |= (1u << static_cast<unsigned>(a)) | (1u << static_cast<unsigned>(ip(modParam(s, 1))));
        }
    }

    /** Additive engine: each partial's level from the parameters, the sum
     *  scaled to a root mean square of one half. */
    void refreshPartials() noexcept
    {
        const int count = std::clamp(ip(Param::AdditivePartials), 1, kMaxPartials);
        const double tilt = static_cast<double>(p(Param::AdditiveTilt));
        const double oddEven = static_cast<double>(p(Param::AdditiveOddEven));
        double power = 0.0;
        for (int n = 1; n <= kMaxPartials; ++n)
        {
            double a = 0.0;
            if (n <= count)
            {
                a = std::pow(static_cast<double>(n), -tilt);
                const bool even = (n % 2) == 0;
                if (even && oddEven > 0.0) a *= 1.0 - oddEven;
                if (!even && oddEven < 0.0 && n > 1) a *= 1.0 + oddEven;
            }
            partialLevel_[static_cast<size_t>(n - 1)] = a;
            power += a * a;
        }
        const double scale = power > 0.0 ? 0.7071067811865476 / std::sqrt(power) : 0.0;
        for (auto& a : partialLevel_) a *= scale;
    }

    // ===================================================================================
    // Rate configuration
    // ===================================================================================

    void configureRate(int factor) noexcept
    {
        factor_ = factor;
        internalRate_ = baseRate_ * factor_;
        // The FM engines, the string and the comb: at kEngineRate or more,
        // through the voices' slots prepare() made for this factor.
        engineFactor_ = (factor_ <= 2) ? Oversampling<T, 2>::factorForRate(internalRate_, kEngineRate, 4 / factor_) : 1;
        engineRate_ = internalRate_ * static_cast<double>(engineFactor_);
        highRate_ = engineRate_ * static_cast<double>(kHighFactor);
        periodHi_ = kControlPeriod * factor_;
        invPeriod_ = 1.0 / static_cast<double>(periodHi_);
        const int delay = (factor_ == 2) ? os2_.getDecimationDelay()
                        : (factor_ == 4 ? os4_.getDecimationDelay() : 0);
        // The latency is the delay rounded up to whole base samples, and the
        // content starts later by what the rounding added. Written with the
        // remainder on purpose. The other way round (latency = (delay +
        // factor - 1) / factor, then latency * factor - delay) is the same
        // number, and one optimizer in use evaluates its second line short
        // by about the latency (MSVC 19.52.37029 for x64, at /O1 and /O2:
        // -63 where 1 is right at 2x, -65 for 3 at 4x), which put every
        // event 64 or 68 high-rate samples early.
        const int over = delay % factor_;
        const int latency = delay / factor_ + (over != 0 ? 1 : 0);
        shift_ = (over != 0) ? factor_ - over : 0;
        latency_.store(latency, std::memory_order_relaxed);
        smoothAlpha_ = 1.0 - std::exp(-static_cast<double>(kControlPeriod) / (0.010 * baseRate_));
        stealFade_ = std::max(1, static_cast<int>(std::lround(0.003 * internalRate_)));
        noiseScale_ = std::sqrt(static_cast<double>(factor_));   // decimation keeps 1 / factor of its power
        const double controlRate = baseRate_ / kControlPeriod;
        for (auto& v : voices_)
        {
            v.active = false;
            v.amp.prepare(internalRate_);
            v.env2.prepare(controlRate);
            v.env3.prepare(controlRate);
            v.pitchEnv.prepare(controlRate);
            for (auto& e : v.opEnv) e.prepare(internalRate_);
            for (auto& l : v.lfo) l.prepare(internalRate_);
            v.seq.prepare(internalRate_);
            v.sub.prepare(internalRate_);
            v.cutoffDrift.setNoiseType(AnalogRandom::NoiseType::Pink);
            v.cutoffDrift.setRange(-1.0, 1.0);
            v.cutoffDrift.setRateHz(1.5);
            v.cutoffDrift.setSmoothing(true, 150.0);
            v.cutoffDrift.prepare(controlRate);
            for (auto& u : v.uni)
            {
                for (auto& o : u.osc) o.prepare(internalRate_);
                u.drift.setNoiseType(AnalogRandom::NoiseType::Pink);
                u.drift.setRange(-1.0, 1.0);
                u.drift.setRateHz(2.0);
                u.drift.setSmoothing(true, 150.0);
                u.drift.prepare(controlRate);
            }
            applyEnvelopes(v);
            applyOperatorEnvelopes(v);
            for (int k = 0; k < kNumLfos; ++k) applyLfo(v, k);
            applySequencer(v);
        }
        os2_.reset();
        os4_.reset();
        for (int k = 0; k < kNumLfos; ++k)
            freeLfo_[static_cast<size_t>(k)].increment = lfoRateHz(k) / internalRate_;
    }

    /** The voices' engineDown and combTrip slot of the current factor (read
     *  only while engineFactor_ > 1, so at 1x or 2x). */
    [[nodiscard]] size_t engineSlot() const noexcept { return factor_ == 1 ? 0u : 1u; }

    /** The engine rate is 1, 2 or 4 times the base rate: slots 0, 1 or 2. */
    [[nodiscard]] size_t highSlot() const noexcept { return static_cast<size_t>((factor_ * engineFactor_) / 2); }

    /// The rate string.damping's and the comb's damping are defined at: a
    /// one-pole whose pole there is 0.95 times the amount. At other rates the
    /// pole with the same time constant, so the loop loses the same per
    /// second at every rate.
    static constexpr double kDampingRate = 48000.0;

    /** The damping one-pole's pole at engineRate_ for an amount 0..1. */
    [[nodiscard]] double dampingPole(double amount) const noexcept
    {
        return std::pow(0.95 * std::clamp(amount, 0.0, 1.0), kDampingRate / engineRate_);
    }

    /** The phase delay, in samples, of the one-pole y += (1 - b)(x - y) at
     *  @p w radians per sample. */
    [[nodiscard]] static double onePoleLag(double b, double w) noexcept
    {
        return onePoleLag(b, w, std::cos(w), std::sin(w));
    }

    /** onePoleLag() with the cosine and the sine of @p w already at hand. */
    [[nodiscard]] static double onePoleLag(double b, double w, double cw, double sw) noexcept
    {
        return std::atan2(b * sw, 1.0 - b * cw) / w;
    }

    // ===================================================================================
    // Content publication (as Sampler's zone sets)
    // ===================================================================================

    /** Control thread: offers the current zones and wavetable to the audio thread. */
    void publishContent()
    {
        delete retired_.exchange(nullptr, std::memory_order_acq_rel);
        auto* content = new Content { controlZones_, controlWavetable_ };
        delete pending_.exchange(content, std::memory_order_acq_rel);
    }

    void adoptPending() noexcept
    {
        if (fading_ != nullptr) return;   // one handover at a time
        Content* next = pending_.exchange(nullptr, std::memory_order_acq_rel);
        if (next == nullptr) return;
        fading_ = active_;
        active_ = next;
    }

    void retireFadedContent() noexcept
    {
        if (fading_ == nullptr) return;
        for (const auto& v : voices_)
            if (v.active && v.content == fading_) return;
        if (retired_.load(std::memory_order_acquire) != nullptr) return;
        retired_.store(fading_, std::memory_order_release);
        fading_ = nullptr;
    }

    // ===================================================================================
    // Events
    // ===================================================================================

    struct HeldNote
    {
        int key, channel;
        double velocity, tuningCents, polyPressure;
    };

    void push(const Event& e) noexcept
    {
        if (!prepared_ || eventCount_ >= kMaxEvents) return;
        // Ordered by offset; equal offsets keep their call order.
        int i = eventCount_++;
        while (i > 0 && events_[static_cast<size_t>(i - 1)].offset > e.offset)
        {
            events_[static_cast<size_t>(i)] = events_[static_cast<size_t>(i - 1)];
            --i;
        }
        events_[static_cast<size_t>(i)] = e;
    }

    void pushController(EventType type, int key, T value, int offset) noexcept
    {
        if (!std::isfinite(value)) return;
        push({ type, key, std::clamp(static_cast<double>(value), 0.0, 1.0), offset });
    }

    void apply(const Event& e) noexcept
    {
        switch (e.type)
        {
            case EventType::NoteOn:
            {
                // The key's pitch in the tuning joins the note's own fine tuning.
                const double retune = static_cast<double>(
                    tuning_[static_cast<size_t>(e.key)].load(std::memory_order_relaxed));
                if (retune != retune) break;   // a key the tuning leaves out
                noteOnNow(e.key, e.value, e.tuningCents + 100.0 * retune, e.channel);
                break;
            }
            case EventType::NoteOff:    noteOffNow(e.key, e.value, e.channel); break;
            case EventType::NoteBend:     noteBend_[static_cast<size_t>(e.channel)] = e.channel > 0 ? e.value : 0.0; break;
            case EventType::NotePressure: notePressure_[static_cast<size_t>(e.channel)] = e.channel > 0 ? e.value : 0.0; break;
            case EventType::NoteTimbre:   noteTimbre_[static_cast<size_t>(e.channel)] = e.channel > 0 ? e.value : 0.0; break;
            case EventType::Bend:       bend_ = e.value; break;
            case EventType::ModWheel:   modWheel_ = e.value; break;
            case EventType::Pressure:   pressure_ = e.value; break;
            case EventType::Expression: expression_ = e.value; break;
            case EventType::Breath:     breath_ = e.value; break;
            case EventType::PolyPressure:
                for (size_t i = 0; i < heldCount_; ++i)
                    if (held_[i].key == e.key) held_[i].polyPressure = e.value;
                for (auto& v : voices_)
                    if (v.active && v.key == e.key && v.stealLeft < 0) v.polyPressure = e.value;
                break;
            case EventType::Pedal:
                sustainPedal_ = e.value > 0.5;
                if (!sustainPedal_)
                    for (auto& v : voices_)
                        if (v.active && v.sustained && !v.held) release(v);
                break;
            case EventType::AllOff:
                sustainPedal_ = false;
                heldCount_ = 0;
                for (auto& v : voices_)
                    if (v.active && v.stealLeft < 0) release(v);
                break;
        }
    }

    [[nodiscard]] bool monophonic() const noexcept
    {
        return static_cast<VoiceMode>(ip(Param::VoiceMode)) != VoiceMode::Poly;
    }

    void noteOnNow(int key, double velocity, double tuningCents, int channel) noexcept
    {
        const bool anyHeldBefore = heldCount_ != 0;
        removeHeld(key, channel);
        auto& note = held_[heldCount_++];
        note = { key, channel, velocity, tuningCents, 0.0 };
        if (monophonic())
        {
            for (auto& v : voices_)
                if (v.active && v.stealLeft < 0)
                {
                    const bool legato = anyHeldBefore && v.held;
                    const bool retrigger = !(legato && static_cast<VoiceMode>(ip(Param::VoiceMode)) == VoiceMode::Legato);
                    if (moveRestartsSample(v, key, velocity, retrigger))
                    {
                        v.stealLeft = stealFade_;
                        break;
                    }
                    v.channel = channel;
                    v.polyPressure = 0.0;
                    moveMonoVoice(v, key, velocity, tuningCents, retrigger, legato);
                    return;
                }
        }
        else
        {
            // A retriggered key releases what it was playing.
            for (auto& v : voices_)
                if (v.active && v.key == key && v.stealLeft < 0 && (v.held || v.sustained)
                    && (channel == 0 || v.channel == channel))
                    release(v);
        }
        if (Voice* v = freeVoice()) startVoice(*v, note, anyHeldBefore);
    }

    void noteOffNow(int key, double releaseVelocity, int channel) noexcept
    {
        removeHeld(key, channel);
        for (auto& v : voices_)
        {
            if (!v.active || !v.held || v.key != key || v.stealLeft >= 0) continue;
            if (channel > 0 && v.channel != channel) continue;
            if (monophonic() && heldCount_ != 0)
            {
                // Return to the note as it was played, including its
                // expression channel and velocity layer.
                const auto& note = held_[heldCount_ - 1];
                if (moveRestartsSample(v, note.key, note.velocity, false))
                {
                    v.stealLeft = stealFade_;
                    if (Voice* next = freeVoice()) startVoice(*next, note, true);
                    continue;
                }
                v.channel = note.channel;
                v.polyPressure = note.polyPressure;
                moveMonoVoice(v, note.key, note.velocity, note.tuningCents, false, true);
                continue;
            }
            v.releaseVelocity = releaseVelocity;
            if (sustainPedal_) { v.held = false; v.sustained = true; }
            else release(v);
        }
    }

    /** The first zone of the active content answering a key and velocity. */
    [[nodiscard]] const ZoneData* zoneFor(int key, double velocity) const noexcept
    {
        if (active_ != nullptr && active_->zones != nullptr)
            for (const auto& z : *active_->zones)
                if (key >= z.keyLow && key <= z.keyHigh && velocity >= z.velLow && velocity <= z.velHigh)
                    return &z;
        return nullptr;
    }

    /** The sample source can sound: its level, or a matrix slot aimed at it. */
    [[nodiscard]] bool sampleSourceInUse() const noexcept
    {
        if (p(Param::SampleLevel) > 0.0f) return true;
        for (int s = 0; s < kModSlots; ++s)
            if (static_cast<ModDest>(ip(modParam(s, 2))) == ModDest::SampleLevel) return true;
        return false;
    }

    /** A mono move cannot carry a playing sample when it retriggers or lands
     *  in another zone: a reader jump would click and a finished one-shot
     *  would stay silent, so a new voice takes over while this one fades. */
    [[nodiscard]] bool moveRestartsSample(const Voice& v, int key, double velocity, bool retrigger) const noexcept
    {
        if (!sampleSourceInUse()) return false;
        const ZoneData* next = zoneFor(key, velocity);
        return next != v.zone || (retrigger && next != nullptr);
    }

    void removeHeld(int key, int channel) noexcept
    {
        size_t kept = 0;
        for (size_t i = 0; i < heldCount_; ++i)
        {
            if (held_[i].key == key && (channel == 0 || held_[i].channel == channel)) continue;
            if (kept != i) held_[kept] = held_[i];
            ++kept;
        }
        heldCount_ = kept;
    }

    void release(Voice& v) noexcept
    {
        v.held = false;
        v.sustained = false;
        v.amp.noteOff();
        v.env2.noteOff();
        v.env3.noteOff();
        v.pitchEnv.noteOff();
        for (auto& e : v.opEnv) e.noteOff();
        for (auto& m : v.mseg) m.released = true;
        for (int u = 0; u < v.unison; ++u) v.uni[static_cast<size_t>(u)].reader.release();
    }

    /** Mono and legato: the sounding voice moves to a new key. */
    void moveMonoVoice(Voice& v, int key, double velocity, double tuningCents, bool retrigger, bool legato) noexcept
    {
        const double glideMs = static_cast<double>(p(Param::Glide));
        const bool glide = glideMs > 0.0
            && (static_cast<GlideMode>(ip(Param::GlideMode)) == GlideMode::Always || legato);
        const double tunedPitch = static_cast<double>(key) + tuningCents / 100.0;
        v.glideFrom = glide ? v.pitch : tunedPitch;
        v.glideTotal = glide ? glideMs * 0.001 * internalRate_ : 0.0;
        v.glideLeft = v.glideTotal;
        v.key = key;
        v.tuningCents = tuningCents;
        v.held = true;
        v.sustained = false;
        lastPitch_ = tunedPitch;
        haveLastPitch_ = true;
        if (!retrigger) return;
        v.velocity = velocity;
        v.releaseVelocity = 0.0;
        v.velGain = velocityGain(velocity);
        v.amp.noteOn();
        v.env2.noteOn();
        v.env3.noteOn();
        v.pitchEnv.noteOn();
        for (auto& e : v.opEnv) e.noteOn();
        for (int k = 0; k < kNumLfos; ++k)
            if (static_cast<LfoMode>(ip(lfoParam(k, 7))) == LfoMode::Retrigger)
                v.lfo[static_cast<size_t>(k)].reset();
        v.seq.reset();
        v.mseg = {};
        if (v.engine == Engine::Modal) strikeModal(v);
        if (v.engine == Engine::String) exciteString(v);
    }

    [[nodiscard]] double velocityGain(double velocity) const noexcept
    {
        return std::pow(10.0, static_cast<double>(p(Param::AmpVelocity)) * (velocity - 1.0) / 20.0);
    }

    /** A voice for a new note: a free one within the polyphony, else a
     *  stolen one handed to a spare slot to fade out (Sampler's policy). */
    Voice* freeVoice() noexcept
    {
        const int polyphony = monophonic() ? 1 : std::min(ip(Param::Polyphony), maxVoices_);
        int sounding = 0;
        Voice* idle = nullptr;
        for (auto& v : voices_)
        {
            if (!v.active) { if (idle == nullptr) idle = &v; }
            else if (v.stealLeft < 0) ++sounding;
        }
        if (sounding < polyphony && idle != nullptr) return idle;

        // Steal: the oldest released voice, else the quietest, else the oldest.
        Voice* victim = nullptr;
        for (auto& v : voices_)
        {
            if (!v.active || v.stealLeft >= 0) continue;
            if (victim == nullptr) { victim = &v; continue; }
            const bool vr = !v.held && !v.sustained, cr = !victim->held && !victim->sustained;
            if (vr != cr) { if (vr) victim = &v; continue; }
            const double va = v.amp.getCurrentValue(), ca = victim->amp.getCurrentValue();
            if (va < ca - 1e-9 || (std::abs(va - ca) <= 1e-9 && v.age < victim->age)) victim = &v;
        }
        if (victim != nullptr) victim->stealLeft = stealFade_;
        if (idle != nullptr) return idle;
        // No spare slot left: the oldest stealing fade is cut short.
        Voice* oldest = nullptr;
        for (auto& v : voices_)
            if (v.active && v.stealLeft >= 0 && (oldest == nullptr || v.age < oldest->age)) oldest = &v;
        if (oldest != nullptr) oldest->active = false;
        return oldest;
    }

    // ===================================================================================
    // Voice start
    // ===================================================================================

    [[nodiscard]] static uint64_t mix64(uint64_t x) noexcept
    {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    /** Uniform value in [-1, 1) from a voice seed and a stream index. */
    [[nodiscard]] static double voiceRandom(uint64_t seed, int stream) noexcept
    {
        return Lfo<double>::random(seed, stream);
    }

    void startVoice(Voice& v, const HeldNote& note, bool anyHeldBefore) noexcept
    {
        const int key = note.key;
        const double velocity = note.velocity, tuningCents = note.tuningCents;
        v.active = true;
        v.held = true;
        v.sustained = false;
        v.firstTick = true;
        v.stealLeft = -1;
        v.key = key;
        v.tuningCents = tuningCents;
        v.velocity = velocity;
        v.releaseVelocity = 0.0;
        v.polyPressure = note.polyPressure;
        v.velGain = velocityGain(velocity);
        v.age = ++clock_;
        v.seed = mix64(static_cast<uint64_t>(ip(Param::Seed)) * 0x100000001B3ull + noteCounter_++);
        v.random = voiceRandom(v.seed, 0);
        v.engine = static_cast<Engine>(ip(Param::Engine));
        v.unison = std::clamp(ip(Param::Unison), 1, kMaxUnison);
        // One string, one resonator, one set of partials, one cloud of grains.
        if (v.engine == Engine::String || v.engine == Engine::Modal || v.engine == Engine::Additive
            || v.engine == Engine::Granular)
            v.unison = 1;
        v.channel = note.channel;
        v.content = active_;
        v.ageHi = 0;
        v.noise = static_cast<uint32_t>(mix64(v.seed ^ 0x6E6F697365ull)) | 1u;

        // Glide from the previous note.
        const double glideMs = static_cast<double>(p(Param::Glide));
        const bool glide = glideMs > 0.0 && haveLastPitch_
            && (static_cast<GlideMode>(ip(Param::GlideMode)) == GlideMode::Always || anyHeldBefore);
        const double tunedPitch = static_cast<double>(key) + tuningCents / 100.0;
        v.glideFrom = glide ? lastPitch_ : tunedPitch;
        v.glideTotal = glide ? glideMs * 0.001 * internalRate_ : 0.0;
        v.glideLeft = v.glideTotal;
        v.pitch = v.glideFrom;
        lastPitch_ = tunedPitch;
        haveLastPitch_ = true;

        // Sample zone: the first one answering the key and velocity.
        v.zone = zoneFor(key, velocity);
        if (v.zone != nullptr)
        {
            double mono = 1.0;
            detail::sampleZonePanGains(v.zone->pan, v.zone->channels, v.zone->gain,
                                       v.zoneGainL, v.zoneGainR, mono);
        }

        // Unison layout: symmetric detune, spread across the stereo field,
        // power normalised.
        const int U = v.unison;
        const double spread = static_cast<double>(p(Param::UnisonSpread));
        const double detuneCents = static_cast<double>(p(Param::UnisonDetune));
        const double drift = static_cast<double>(p(Param::Drift));
        const double norm = 1.0 / std::sqrt(static_cast<double>(U));
        // A multichannel or panned zone is stereo whatever its level is now:
        // the level can arrive later, or from the matrix.
        v.stereo = (U > 1 && spread > 0.0)
                || (v.zone != nullptr && (v.zone->channels > 1 || v.zone->pan != 0.0))
                || v.engine == Engine::Granular;
        for (auto& uv : v.uni) uv.grainLeft = 0;
        for (int u = 0; u < U; ++u)
        {
            auto& uv = v.uni[static_cast<size_t>(u)];
            const double x = (U > 1) ? 2.0 * static_cast<double>(u) / static_cast<double>(U - 1) - 1.0 : 0.0;
            uv.detune = std::exp2(0.5 * x * detuneCents / 1200.0);
            // cos on both sides (sin(a) = cos(pi/2 - a)): mirrored positions
            // get exactly mirrored gains, and the centre is exactly mono.
            uv.gainL = norm * std::cos(0.25 * pi<double> * (1.0 + x * spread)) * sqrt2<double>;
            uv.gainR = norm * std::cos(0.25 * pi<double> * (1.0 - x * spread)) * sqrt2<double>;
            for (int k = 0; k < 3; ++k)
                uv.spread[static_cast<size_t>(k)] =
                    std::exp2(drift * 3.0 * voiceRandom(v.seed, 10 + 3 * u + k) / 1200.0);
            uv.driftCents = 0.0;
            uv.drift.reseed(mix64(v.seed + 101u + static_cast<uint64_t>(u)) | 1u);
            uv.fb1 = uv.fb2 = 0.0;
            uv.readerOn = false;
            uv.oscOn = {};
            uv.warpPhase = {};
            uv.warpDir = {{ 1.0, 1.0 }};
        }
        v.cutoffDrift.reseed(mix64(v.seed + 77u) | 1u);

        // Envelopes and LFOs.
        applyEnvelopes(v);
        applyOperatorEnvelopes(v);
        v.amp.reset();
        v.amp.noteOn();
        v.env2.reset();
        v.env2.noteOn();
        v.env3.reset();
        v.env3.noteOn();
        v.pitchEnv.reset();
        v.pitchEnv.noteOn();
        for (auto& e : v.opEnv) { e.reset(); e.noteOn(); }
        applySequencer(v);
        v.seq.setSeed(mix64(v.seed + 250u));
        v.seq.reset();
        v.mseg = {};
        for (int k = 0; k < kNumLfos; ++k)
        {
            applyLfo(v, k);
            auto& l = v.lfo[static_cast<size_t>(k)];
            l.setSeed(mix64(v.seed + 200u + static_cast<uint64_t>(k)));
            l.reset();
            v.lfoValue[static_cast<size_t>(k)] = 0.0;
        }
        v.ladder = {};
        v.svf = {};
        v.svf2 = {};
        v.formant = {};
        v.satIn = {};
        v.satArea = {};
        v.fmPhase = 0.0;
        v.combLp = {};
        v.combWrite = 0;
        if (v.combDirty)
        {
            for (auto& line : v.combLine) std::fill(line.begin(), line.end(), T(0));
            v.combDirty = false;
        }
        if (engineFactor_ > 1)
        {
            v.engineDown[engineSlot()].reset();
            v.combTrip[engineSlot()].reset();
        }
        v.fmHigh = (v.engine == Engine::Fm || v.engine == Engine::Fm6) && ip(Param::FmRate) == 1;
        if (v.fmHigh)
        {
            v.engineHigh[highSlot()].reset();
            std::construct_at(&v.highState);
        }
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
        else if (v.engine == Engine::Fm || v.engine == Engine::Fm6)
            std::construct_at(&v.fmPeriod);
#endif
        v.modalHz = -1.0;
        v.addHz = -1.0;
        v.throughZero = false;
        v.stringAmount = -1.0;
        v.combAmount = -1.0;
        v.modeC = {};
        v.modeS = {};
        v.grainWait = 0.0;
        v.grainSeed = static_cast<uint32_t>(mix64(v.seed ^ 0x677261696Eull)) | 1u;

        // The first control tick sets every frequency and snaps every ramp;
        // the oscillators are phased after it, at their real frequencies.
        controlTick(v);
        const auto phaseMode = static_cast<PhaseMode>(ip(Param::PhaseMode));
        const bool randomPhase = phaseMode == PhaseMode::Random || (phaseMode == PhaseMode::RandomUnison && U > 1);
        for (int u = 0; u < U; ++u)
        {
            auto& uv = v.uni[static_cast<size_t>(u)];
            for (int k = 0; k < 3; ++k)
            {
                const double ph = randomPhase ? 0.5 + 0.5 * voiceRandom(v.seed, 40 + 3 * u + k) : 0.0;
                uv.osc[static_cast<size_t>(k)].setPhase(static_cast<T>(ph));
            }
            for (int k = 0; k < 2; ++k)
                uv.wtPhase[static_cast<size_t>(k)] = randomPhase ? 0.5 + 0.5 * voiceRandom(v.seed, 70 + 2 * u + k) : 0.0;
            for (int k = 0; k < kNumOperators; ++k)
                uv.opPhase[static_cast<size_t>(k)] = randomPhase
                    ? 0.5 + 0.5 * voiceRandom(v.seed, k < 4 ? 90 + 4 * u + k : 130 + 2 * u + k - 4) : 0.0;
            if (v.zone != nullptr && v.engine != Engine::Granular)
            {
                uv.reader.start(*v.zone, uv.sampleRatio.target);
                uv.readerOn = true;
            }
        }
        switch (v.engine)
        {
            case Engine::String:   exciteString(v); break;
            case Engine::Modal:    strikeModal(v); break;
            case Engine::Additive: startPartials(v, randomPhase); break;
            default: break;
        }
        v.sub.reset();
        v.tickLeft = periodHi_;
        v.tickPos = 0;
    }

    void applyEnvelopes(Voice& v) noexcept
    {
        auto set = [&](ADSREnvelope<double>& e, int k) noexcept {
            e.setParameters(p(envParam(k, 0)), p(envParam(k, 1)), p(envParam(k, 2)), p(envParam(k, 3)));
            e.setCurvature(p(envParam(k, 4)));
        };
        set(v.amp, 0);
        set(v.env2, 1);
        set(v.env3, 2);
        // The pitch envelope rises in its attack and falls back in its decay.
        v.pitchEnv.setParameters(p(Param::PitchEnvAttack), p(Param::PitchEnvDecay), 0.0f,
                                 p(Param::PitchEnvDecay));
    }

    /** The step sequencer is an Lfo of the Steps shape whose cycle is the
     *  whole pattern: seq.rate (or the tempo division) is the pace of a step. */
    void applySequencer(Voice& v) noexcept
    {
        auto& s = v.seq;
        const int steps = std::clamp(ip(Param::SeqSteps), 1, kSeqSteps);
        const double glide = static_cast<double>(p(Param::SeqGlide));
        s.setShape(Lfo<double>::Shape::Steps);
        s.setNumSteps(steps);
        for (int k = 0; k < kSeqSteps; ++k)
            s.setStep(k, static_cast<double>(p(at(Param::SeqStep1, k))), glide);
        double stepsPerSecond = static_cast<double>(p(Param::SeqRate));
        if (ip(Param::SeqSync) != 0)
        {
            const auto d = static_cast<typename Lfo<double>::Division>(ip(Param::SeqDivision));
            stepsPerSecond = (static_cast<double>(tempoApplied_) / 60.0) / Lfo<double>::beatsPerCycle(d);
        }
        s.setTempoSync(false);
        s.setRateHz(stepsPerSecond / static_cast<double>(steps));
    }

    // ===================================================================================
    // Engines beyond the classic three: what a note start sets up
    // ===================================================================================

    /** A xorshift step: uniform in [-1, 1). */
    [[nodiscard]] static double nextRandom(uint32_t& state) noexcept
    {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return static_cast<double>(x) * (2.0 / 4294967296.0) - 1.0;
    }

    /** String engine: fills the line with one period of filtered noise, as
     *  a pluck at string.pick of the string's length leaves it (at
     *  engineRate_). */
    void exciteString(Voice& v) noexcept
    {
        T* line = v.stringLine.data();
        const int size = lineMask_ + 1;
        if (size < 64) return;
        std::fill_n(line, size, T(0));
        const double delay = std::clamp(v.stringDelay.target, 2.0, static_cast<double>(size - 8));
        const int period = static_cast<int>(delay) + 3;
        const int pick = std::max(1, static_cast<int>(std::lround(static_cast<double>(p(Param::StringPick)) * delay)));
        const double bright = static_cast<double>(p(Param::StringBrightness));
        // The noise's smoothing: a one-pole defined at kDampingRate as
        // 1 - (0.02 + 0.98 bright^2), with the same time constant here.
        const double hold = std::pow(1.0 - (0.02 + 0.98 * bright * bright), kDampingRate / engineRate_);
        const double coef = 1.0 - hold;
        uint32_t state = static_cast<uint32_t>(mix64(v.seed ^ 0x737472696E67ull)) | 1u;
        double lp = 0.0, mean = 0.0;
        for (int i = 0; i < period; ++i)
        {
            lp += (nextRandom(state) - lp) * coef;
            line[i] = static_cast<T>(lp);
            mean += lp;
        }
        mean /= static_cast<double>(period);
        // The pick position: a comb whose notches fall on the harmonics that
        // have a node there. Backwards, so each sample still reads the plain
        // noise behind it.
        double power = 0.0;
        for (int i = period - 1; i >= 0; --i)
        {
            const double behind = i >= pick ? static_cast<double>(line[i - pick]) - mean : 0.0;
            const double value = static_cast<double>(line[i]) - mean - behind;
            line[i] = static_cast<T>(value);
            power += value * value;
        }
        // The level is set on the share of the power under half kDampingRate,
        // what a pluck at that rate holds whole and the voice keeps: the
        // smoothed noise's share is (2 / pi) atan((1 + hold) / (1 - hold)
        // tan(w / 2)) at that edge w (1 at kDampingRate itself).
        const double edge = pi<double> * kDampingRate / engineRate_;
        const double share = edge >= pi<double> ? 1.0
            : (2.0 / pi<double>) * std::atan((1.0 + hold) / (1.0 - hold) * std::tan(0.5 * edge));
        const double scale = power > 0.0 ? 0.35 / std::sqrt(share * power / static_cast<double>(period)) : 0.0;
        for (int i = 0; i < period; ++i) line[i] = static_cast<T>(static_cast<double>(line[i]) * scale);
        v.stringWrite = period & lineMask_;
        v.stringLp = 0.0;
        v.stringDc = 0.0;
        v.stringDirty = true;
    }

    /** Ratio of a mode's frequency to the note's, by material. */
    [[nodiscard]] static double modeRatio(ModalMaterial material, int k) noexcept
    {
        static constexpr double kMembrane[synthesizer::kNumModes] = {
            1.0, 1.5933, 2.1355, 2.2954, 2.6531, 2.9173, 3.1555, 3.5001,
            3.5985, 3.6475, 4.0589, 4.1317, 4.2304, 4.6010, 4.6099, 4.8319 };
        static constexpr double kBell[synthesizer::kNumModes] = {
            0.5, 1.0, 1.183, 1.506, 2.0, 2.514, 2.662, 3.011,
            4.166, 5.433, 6.796, 8.215, 9.70, 11.24, 12.83, 14.47 };
        const double n = static_cast<double>(k + 1);
        switch (material)
        {
            // A stiff string: n sqrt(1 + B n^2), over the first mode's own
            // factor so that the first mode is the note.
            case ModalMaterial::String:   return n * std::sqrt((1.0 + 0.0004 * n * n) / 1.0004);
            case ModalMaterial::Bar:
                // A free bar: the first mode, then the squares of the odd
                // numbers over the first mode's own factor.
                return k == 0 ? 1.0 : (2.0 * n + 1.0) * (2.0 * n + 1.0) / (3.0112 * 3.0112);
            case ModalMaterial::Membrane: return kMembrane[static_cast<size_t>(k)];
            case ModalMaterial::Bell:     return kBell[static_cast<size_t>(k)];
        }
        return n;
    }

    /** Modal engine: a strike at modal.strike of the body's length adds its
     *  share to every mode. */
    void strikeModal(Voice& v) noexcept
    {
        const auto material = static_cast<ModalMaterial>(ip(Param::ModalMaterial));
        const double position = static_cast<double>(p(Param::ModalStrike));
        const double tilt = 1.0 - static_cast<double>(p(Param::ModalBrightness));
        std::array<double, kNumModes> weight {};
        double sum = 0.0;
        for (int k = 0; k < kNumModes; ++k)
        {
            const double shape = std::sin(pi<double> * static_cast<double>(k + 1) * position);
            const double w = shape * std::pow(modeRatio(material, k) / modeRatio(material, 0), -tilt);
            weight[static_cast<size_t>(k)] = w;
            sum += std::abs(w);
        }
        const double scale = sum > 0.0 ? 1.0 / sum : 0.0;
        for (int k = 0; k < kNumModes; ++k)
            v.modeC[static_cast<size_t>(k)] += weight[static_cast<size_t>(k)] * scale;
    }

    /** Additive engine: every partial at its start phase and level. */
    void startPartials(Voice& v, bool randomPhase) noexcept
    {
        for (int n = 0; n < kMaxPartials; ++n)
        {
            const auto i = static_cast<size_t>(n);
            const double phase = randomPhase ? pi<double> * (1.0 + voiceRandom(v.seed, 200 + n)) : 0.0;
            v.addC[i] = std::cos(phase);
            v.addS[i] = std::sin(phase);
        }
    }

    void applyOperatorEnvelopes(Voice& v) noexcept
    {
        for (int k = 0; k < kNumOperators; ++k)
            v.opEnv[static_cast<size_t>(k)].setParameters(p(opParam(k, 7)), p(opParam(k, 8)),
                                                          p(opParam(k, 9)), p(opParam(k, 10)));
    }

    [[nodiscard]] double lfoRateHz(int k) const noexcept
    {
        if (ip(lfoParam(k, 2)) != 0)
        {
            const auto d = static_cast<typename Lfo<double>::Division>(ip(lfoParam(k, 3)));
            return (static_cast<double>(tempoApplied_) / 60.0) / Lfo<double>::beatsPerCycle(d);
        }
        return static_cast<double>(p(lfoParam(k, 1)));
    }

    void applyLfo(Voice& v, int k) noexcept
    {
        auto& l = v.lfo[static_cast<size_t>(k)];
        l.setShape(static_cast<typename Lfo<double>::Shape>(ip(lfoParam(k, 0))));
        l.setRateHz(static_cast<double>(p(lfoParam(k, 1))));
        l.setTempo(static_cast<double>(tempoApplied_));
        l.setDivision(static_cast<typename Lfo<double>::Division>(ip(lfoParam(k, 3))));
        l.setTempoSync(ip(lfoParam(k, 2)) != 0);
        l.setDelayMs(static_cast<double>(p(lfoParam(k, 4))));
        l.setFadeInMs(static_cast<double>(p(lfoParam(k, 5))));
        l.setStartPhase(static_cast<double>(p(lfoParam(k, 6))));
    }

    [[nodiscard]] double freeCycles(int k, int64_t t) const noexcept
    {
        const auto& f = freeLfo_[static_cast<size_t>(k)];
        return f.anchorCycles + f.increment * static_cast<double>(t - f.anchorTime);
    }

    // ===================================================================================
    // Control tick: modulation and the next period's targets
    // ===================================================================================

    [[nodiscard]] static double noteHz(double semitones) noexcept
    {
        return 440.0 * std::exp2((semitones - 69.0) / 12.0);
    }

    void controlTick(Voice& v) noexcept
    {
        const bool first = v.firstTick;
        v.firstTick = false;
        v.tickPos = 0;
        const int64_t now = timeHi_ + offsetHi_;

        // -- Glide: constant time, linear in semitones.
        const double keyPitch = static_cast<double>(v.key);
        const double tunedPitch = keyPitch + v.tuningCents / 100.0;
        if (v.glideLeft > 0.0)
        {
            v.pitch = tunedPitch + (v.glideFrom - tunedPitch) * (v.glideLeft / std::max(v.glideTotal, 1.0));
            v.glideLeft = std::max(0.0, v.glideLeft - static_cast<double>(periodHi_));
        }
        else
        {
            v.pitch = tunedPitch;
        }

        // -- Sources.
        std::array<double, synthesizer::kNumModSources> src {};
        auto source = [&](ModSource s) noexcept -> double& { return src[static_cast<size_t>(s)]; };
        source(ModSource::Velocity) = v.velocity;
        source(ModSource::ReleaseVelocity) = v.releaseVelocity;
        source(ModSource::Key) = (keyPitch - 60.0) / 60.0;
        source(ModSource::ModWheel) = modWheel_;
        const auto channel = static_cast<size_t>(v.channel);
        source(ModSource::Pressure) = std::max(std::max(pressure_, v.polyPressure), notePressure_[channel]);
        source(ModSource::Timbre) = noteTimbre_[channel];
        source(ModSource::NoteBend) = noteBend_[channel];
        source(ModSource::PitchBend) = bend_;
        source(ModSource::Expression) = expression_;
        source(ModSource::Breath) = breath_;
        source(ModSource::Env1) = v.amp.getCurrentValue();
        source(ModSource::Env2) = v.env2.getNextValue();
        source(ModSource::Env3) = v.env3.getNextValue();
        source(ModSource::Random) = v.random;
        source(ModSource::Lfo1) = v.lfoValue[0];
        source(ModSource::Lfo2) = v.lfoValue[1];
        source(ModSource::Lfo3) = v.lfoValue[2];
        source(ModSource::Lfo4) = v.lfoValue[3];
        // The drawn envelopes and the sequencer run when a slot reads them.
        if (sourceInUse(ModSource::Mseg1)) source(ModSource::Mseg1) = advanceMseg(v, 0);
        if (sourceInUse(ModSource::Mseg2)) source(ModSource::Mseg2) = advanceMseg(v, 1);
        if (sourceInUse(ModSource::Sequencer)) source(ModSource::Sequencer) = v.seq.advance(periodHi_);

        // -- Matrix: the LFO rate destinations first, since they shape the
        //    LFOs' advance (an LFO source is last tick's value there), then
        //    everything else with this tick's LFOs as sources.
        std::array<double, synthesizer::kNumModDests> dst {};
        auto runMatrix = [&](bool rateOnly) noexcept {
            for (int i = 0; i < slotCount_; ++i)
            {
                const int s = slots_[static_cast<size_t>(i)];
                const auto d = static_cast<ModDest>(ip(modParam(s, 2)));
                const auto a = static_cast<ModSource>(ip(modParam(s, 0)));
                const double amount = static_cast<double>(p(modParam(s, 3)));
                const bool isRate = d == ModDest::Lfo1Rate || d == ModDest::Lfo2Rate
                                 || d == ModDest::Lfo3Rate || d == ModDest::Lfo4Rate;
                if (isRate != rateOnly) continue;
                const auto via = static_cast<ModSource>(ip(modParam(s, 1)));
                const double scale = (via == ModSource::None) ? 1.0 : src[static_cast<size_t>(via)];
                dst[static_cast<size_t>(d)] += src[static_cast<size_t>(a)] * scale * amount;
            }
        };
        auto mod = [&](ModDest d) noexcept { return dst[static_cast<size_t>(d)]; };
        runMatrix(true);
        for (int k = 0; k < kNumLfos; ++k)
        {
            // LFO 3 and 4 run when a slot reads them.
            if (k >= 2 && !sourceInUse(lfoSource(k))) continue;
            auto& l = v.lfo[static_cast<size_t>(k)];
            double value;
            if (static_cast<LfoMode>(ip(lfoParam(k, 7))) == LfoMode::Retrigger)
            {
                value = l.advanceScaled(periodHi_, std::exp2(mod(lfoRateDest(k))));
            }
            else
            {
                const auto shape = static_cast<typename Lfo<double>::Shape>(ip(lfoParam(k, 0)));
                const uint64_t seed = mix64(static_cast<uint64_t>(ip(Param::Seed)) + 300u + static_cast<uint64_t>(k));
                value = Lfo<double>::valueAt(shape, freeCycles(k, now), seed) * l.depthAt(v.ageHi);
            }
            source(lfoSource(k)) = value;
            v.lfoValue[static_cast<size_t>(k)] = value;
        }
        runMatrix(false);

        // -- Smoothed base values (10 ms one-pole per control period).
        std::array<double, kNumSmoothed> base {};
        for (int k = 0; k < 3; ++k)
        {
            base[static_cast<size_t>(kOsc1Level + k)] = p(oscParam(k, 1));
            base[static_cast<size_t>(kPw1 + k)] = p(oscParam(k, 5));
        }
        base[kSubLevel] = p(Param::SubLevel);
        base[kNoiseLevel] = p(Param::NoiseLevel);
        base[kSampleLevel] = p(Param::SampleLevel);
        base[kWt1Pos] = p(wtParam(0, 1));
        base[kWt2Pos] = p(wtParam(1, 1));
        base[kWt1Level] = p(wtParam(0, 2));
        base[kWt2Level] = p(wtParam(1, 2));
        for (int k = 0; k < kNumOperators; ++k) base[static_cast<size_t>(opSmoothed(k))] = p(opParam(k, 4));
        base[kMorph] = p(Param::FilterMorph);
        base[kFilterFm] = p(Param::FilterFm);
        base[kSaturation] = p(Param::FilterSaturation);
        base[kCutoff2] = std::log2(static_cast<double>(p(Param::Filter2Cutoff)));
        base[kResonance2] = p(Param::Filter2Resonance);
        base[kOscFm] = p(Param::OscFm);
        base[kRing] = p(Param::OscRing);
        base[kWarp1] = p(Param::Wt1WarpAmount);
        base[kWarp2] = p(Param::Wt2WarpAmount);
        base[kFeedback] = p(Param::FmFeedback);
        base[kCutoff] = std::log2(static_cast<double>(p(Param::FilterCutoff)));
        base[kResonance] = p(Param::FilterResonance);
        base[kDrive] = p(Param::FilterDrive);
        base[kPan] = p(Param::AmpPan);
        for (int i = 0; i < kNumSmoothed; ++i)
        {
            double& s = v.smooth[static_cast<size_t>(i)];
            s = first ? base[static_cast<size_t>(i)] : s + (base[static_cast<size_t>(i)] - s) * smoothAlpha_;
        }
        auto sm = [&](int i) noexcept { return v.smooth[static_cast<size_t>(i)]; };
        auto setRamp = [&](Ramp& r, double value) noexcept {
            if (first) r.snap(value);
            else r.to(value, invPeriod_);
        };
        auto unit = [](double x) noexcept { return std::clamp(x, 0.0, 1.0); };

        // -- Pitches.
        const double bendSt = bend_ * static_cast<double>(p(Param::BendRange));
        // The note's own bend and the pitch envelope join it (zero at rest).
        const double pitchEnvSt = p(Param::PitchEnvAmount) != 0.0f
            ? static_cast<double>(p(Param::PitchEnvAmount)) * v.pitchEnv.getNextValue() : 0.0;
        const double notePitch = v.pitch + bendSt + static_cast<double>(p(Param::MasterTune)) / 100.0
                               + mod(ModDest::Pitch)
                               + (noteBend_[channel] * static_cast<double>(p(Param::MpeBendRange)) + pitchEnvSt);
        const double baseHz = noteHz(notePitch);
        const double limitHz = 0.499 * internalRate_;
        auto clampHz = [&](double hz) noexcept { return std::clamp(hz, 0.0, limitHz); };

        // Only the latched engine reads its pitches.
        const auto twoTo = [](double x) noexcept { return std::exp2(x); };
        std::array<double, 3> oscRatio {};
        if (v.engine == Engine::Analog)
            for (int k = 0; k < 3; ++k)
                oscRatio[static_cast<size_t>(k)] = v.oscRatioMemo[static_cast<size_t>(k)](
                    (12.0 * p(oscParam(k, 2)) + p(oscParam(k, 3)) + p(oscParam(k, 4)) / 100.0
                     + mod(dest(ModDest::Osc1Pitch, k))) / 12.0, twoTo);
        std::array<double, 2> wtRatio {};
        if (v.engine == Engine::Wavetable)
            for (int k = 0; k < 2; ++k)
                wtRatio[static_cast<size_t>(k)] = v.wtRatioMemo[static_cast<size_t>(k)](
                    (12.0 * p(wtParam(k, 3)) + p(wtParam(k, 4)) + p(wtParam(k, 5)) / 100.0
                     + mod(dest(ModDest::Osc1Pitch, k))) / 12.0, twoTo);
        const bool fm = v.engine == Engine::Fm || v.engine == Engine::Fm6;
        const int numOps = v.engine == Engine::Fm6 ? kNumOperators : 4;
        std::array<double, kNumOperators> opHz {};
        std::array<bool, kNumOperators> opFixed {};
        if (fm)
            for (int k = 0; k < numOps; ++k)
            {
                opFixed[static_cast<size_t>(k)] = ip(opParam(k, 2)) != 0;
                opHz[static_cast<size_t>(k)] = opFixed[static_cast<size_t>(k)]
                    ? static_cast<double>(p(opParam(k, 3)))
                    : static_cast<double>(p(opParam(k, 0)))
                          * v.opCentsMemo[static_cast<size_t>(k)](static_cast<double>(p(opParam(k, 1))) / 1200.0, twoTo);
            }

        const double driftAmount = static_cast<double>(p(Param::Drift));
        constexpr double centRatio = std::numbers::ln2 / 1200.0;   // 2^(c/1200) ~ 1 + c ln2 / 1200
        for (int u = 0; u < v.unison; ++u)
        {
            auto& uv = v.uni[static_cast<size_t>(u)];
            uv.driftCents = driftAmount > 0.0 ? 6.0 * driftAmount * uv.drift.getNextSample() : 0.0;
            const double unisonHz = baseHz * uv.detune * (1.0 + uv.driftCents * centRatio);
            switch (v.engine)
            {
                case Engine::Analog:
                    for (int k = 0; k < 3; ++k)
                    {
                        const double masterHz = unisonHz * uv.spread[static_cast<size_t>(k)];
                        setRamp(uv.freq[static_cast<size_t>(k)], clampHz(masterHz * oscRatio[static_cast<size_t>(k)]));
                        setRamp(uv.master[static_cast<size_t>(k)], clampHz(masterHz));
                    }
                    break;
                case Engine::Wavetable:
                    for (int k = 0; k < 2; ++k)
                        setRamp(uv.freq[static_cast<size_t>(k)],
                                clampHz(unisonHz * uv.spread[static_cast<size_t>(k)] * wtRatio[static_cast<size_t>(k)]));
                    break;
                case Engine::Fm:
                case Engine::Fm6:
                    // The operators run at engineRate_: up to its Nyquist frequency.
                    for (int k = 0; k < numOps; ++k)
                        setRamp(uv.opFreq[static_cast<size_t>(k)],
                                std::clamp(opFixed[static_cast<size_t>(k)] ? opHz[static_cast<size_t>(k)]
                                                                           : unisonHz * opHz[static_cast<size_t>(k)],
                                           0.0, 0.499 * engineRate_));
                    break;
                case Engine::String:
                case Engine::Modal:
                case Engine::Additive:
                    setRamp(uv.freq[0], clampHz(unisonHz));
                    break;
                case Engine::Granular:
                    break;
            }
            if (v.zone != nullptr)
            {
                const auto& z = *v.zone;
                const double offset = 12.0 * p(Param::SampleOctave) + p(Param::SampleSemitone)
                                    + p(Param::SampleFine) / 100.0;
                const double played = (ip(Param::SampleKeyTrack) != 0)
                    ? notePitch : static_cast<double>(z.rootKey) + bendSt + mod(ModDest::Pitch);
                const double st = played + offset - static_cast<double>(z.rootKey) + z.tuneCents / 100.0;
                const double ratio = z.sampleRate / internalRate_ * std::exp2(st / 12.0) * uv.detune
                                   * (1.0 + uv.driftCents * centRatio);
                const bool scatters = first ? ratio > 1.0 : uv.reader.scatters();
                setRamp(uv.sampleRatio, std::clamp(ratio, scatters ? Reader::kMinScatterRate : Reader::kMinGatherRate,
                                                   Reader::kMaxRate));
            }
        }
        setRamp(v.subFreq, clampHz(baseHz * (ip(Param::SubOctave) == 1 ? 0.25 : 0.5)));

        // -- Levels and timbre.
        for (int k = 0; k < 3; ++k)
        {
            setRamp(v.oscLevel[static_cast<size_t>(k)], unit(sm(kOsc1Level + k) + mod(dest(ModDest::Osc1Level, k))));
            setRamp(v.pulseWidth[static_cast<size_t>(k)], std::clamp(sm(kPw1 + k) + mod(ModDest::PulseWidth), 0.01, 0.99));
        }
        setRamp(v.subLevel, unit(sm(kSubLevel) + mod(ModDest::SubLevel)));
        setRamp(v.noiseLevel, unit(sm(kNoiseLevel) + mod(ModDest::NoiseLevel)));
        setRamp(v.sampleLevel, unit(sm(kSampleLevel) + mod(ModDest::SampleLevel)));
        for (int k = 0; k < 2; ++k)
        {
            setRamp(v.wtPosition[static_cast<size_t>(k)],
                    unit(sm(kWt1Pos + k) + mod(ModDest::WtPosition) + mod(dest(ModDest::Wt1Position, k))));
            setRamp(v.wtLevel[static_cast<size_t>(k)], unit(sm(kWt1Level + k) + mod(dest(ModDest::Osc1Level, k))));
        }
        const double keyOctaves = (keyPitch - 60.0) / 12.0;
        if (fm)
            for (int k = 0; k < numOps; ++k)
            {
                const double velSens = static_cast<double>(p(opParam(k, 5)));
                const double keyDb = 6.0 * static_cast<double>(p(opParam(k, 6))) * keyOctaves;
                const double level = unit(sm(opSmoothed(k)) + mod(opLevelDest(k)))
                                   * (1.0 - velSens * (1.0 - v.velocity))
                                   * v.opKeyMemo[static_cast<size_t>(k)](keyDb / 20.0, [](double x) noexcept {
                                         return std::pow(10.0, x);
                                     });
                setRamp(v.opLevel[static_cast<size_t>(k)], level);
            }
        setRamp(v.feedback, unit(sm(kFeedback) + mod(ModDest::FmFeedback)));
        setRamp(v.oscFm, std::clamp(sm(kOscFm) + mod(ModDest::OscFm), 0.0, 8.0));
        setRamp(v.ring, unit(sm(kRing) + mod(ModDest::RingLevel)));
        setRamp(v.warp[0], unit(sm(kWarp1) + mod(ModDest::WtWarp)));
        setRamp(v.warp[1], unit(sm(kWarp2) + mod(ModDest::WtWarp)));

        // -- Wavetable mip levels for this period's highest frequency.
        if (v.engine == Engine::Wavetable)
            for (int u = 0; u < v.unison; ++u)
                for (int k = 0; k < 2; ++k)
                {
                    auto& uv = v.uni[static_cast<size_t>(u)];
                    const auto& r = uv.freq[static_cast<size_t>(k)];
                    double reach = 1.0;   // how far a warp and the FM stretch the spectrum
                    const auto warp = static_cast<WarpMode>(ip(wtParam(k, 6)));
                    const auto& wr = v.warp[static_cast<size_t>(k)];
                    if (warp != WarpMode::Off) reach = warpReach(warp, std::max(wr.start, wr.target));
                    if (k == 0) reach *= 1.0 + std::max(v.oscFm.start, v.oscFm.target);
                    uv.mip[static_cast<size_t>(k)] =
                        bankFor(v, k).selectMip(std::max(r.start, r.target) * reach, internalRate_);
                }

        // -- Filter.
        const double cutDrift = driftAmount > 0.0 ? 0.15 * driftAmount * v.cutoffDrift.getNextSample() : 0.0;
        const double envScale = 1.0 - static_cast<double>(p(Param::FilterVelocity)) * (1.0 - v.velocity);
        const double octaves = sm(kCutoff)
                             + static_cast<double>(p(Param::FilterKeyTrack)) * keyOctaves
                             + static_cast<double>(p(Param::FilterEnvAmount)) * envScale * source(ModSource::Env2)
                             + mod(ModDest::Cutoff) + cutDrift;
        const auto filterType = static_cast<FilterType>(ip(Param::FilterType));
        double formantShift = 1.0;
        if (filterType != FilterType::Off || first)
        {
            const double cutoff = std::clamp(std::exp2(octaves), 10.0, std::min(0.49 * internalRate_, 40000.0));
            formantShift = std::clamp(cutoff / 1000.0, 0.5, 2.0);
            setRamp(v.g, std::tan(pi<double> * cutoff / internalRate_));
            // The comb runs at engineRate_. Its delay is the period of the
            // cutoff less the delay its damping adds there, so it rings at
            // the cutoff whatever the damping and the rate (without the
            // correction, filter.morph 1 left it 1.3 semitones flat at 220 Hz
            // and 48 kHz, and 0.4 at 4x).
            if (filterType == FilterType::Comb || first)
            {
                const double amount = unit(sm(kMorph) + mod(ModDest::FilterMorph));
                if (amount != v.combAmount)
                {
                    v.combAmount = amount;
                    v.combPole = dampingPole(amount);
                }
                const double pole = v.combPole;
                const double lag = onePoleLag(pole, twoPi<double> * cutoff / engineRate_);
                setRamp(v.combOpen, 1.0 - pole);
                setRamp(v.combDelay, std::clamp(engineRate_ / cutoff - lag, 2.0, static_cast<double>(lineMask_ - 4)));
            }
        }
        const double resonance = unit(sm(kResonance) + mod(ModDest::Resonance));
        setRamp(v.resonance, resonance);
        if (filterType == FilterType::Sem)
            setRamp(v.svfK, 2.0 - 1.9 * resonance);              // Q from 0.5 to 10
        else if (filterType == FilterType::Formant)
            setRamp(v.svfK, 0.5 / std::pow(5.0, resonance));     // Q from 2 to 10
        else if ((filterType >= FilterType::SvfLp && filterType <= FilterType::SvfNotch) || first)
            setRamp(v.svfK, 2.0 / std::pow(100.0, resonance));   // Q from 0.5 to 50
        setRamp(v.drive, std::max(sm(kDrive), 1.01));
        setRamp(v.morph, unit(sm(kMorph) + mod(ModDest::FilterMorph)));
        if (filterType == FilterType::Formant) tickFormant(v, formantShift, first);
        setRamp(v.saturation, unit(sm(kSaturation)));
        setRamp(v.filterFm, std::clamp(sm(kFilterFm) + mod(ModDest::FilterFm), 0.0, 8.0));
        if (v.filterFm.live() || first)
            setRamp(v.fmHz, clampHz(baseHz * static_cast<double>(p(Param::FilterFmRatio))));
        if (static_cast<Filter2Type>(ip(Param::Filter2Type)) != Filter2Type::Off || first)
        {
            const double cutoff2 = std::clamp(std::exp2(sm(kCutoff2) + mod(ModDest::Filter2Cutoff)), 10.0,
                                              std::min(0.49 * internalRate_, 40000.0));
            setRamp(v.g2, std::tan(pi<double> * cutoff2 / internalRate_));
            setRamp(v.k2, 2.0 / std::pow(100.0, unit(sm(kResonance2))));
        }

        // -- Amplifier and pan (MIDI expression scales the level).
        setRamp(v.ampGain, v.velGain * std::max(0.0, 1.0 + mod(ModDest::Amp)) * expression_);
        const double pan = std::clamp(sm(kPan) + mod(ModDest::Pan), -1.0, 1.0);
        if (v.stereo)
        {
            setRamp(v.panL, std::min(1.0, 1.0 - pan));
            setRamp(v.panR, std::min(1.0, 1.0 + pan));
        }
        else
        {
            // Constant power, symmetric as the unison spread: centred is mono.
            setRamp(v.panL, std::cos(0.25 * pi<double> * (1.0 + pan)) * sqrt2<double>);
            setRamp(v.panR, std::cos(0.25 * pi<double> * (1.0 - pan)) * sqrt2<double>);
        }

        // -- Oscillators at the period start (analog engine) and the sub.
        const auto triangleShape = (static_cast<TriangleShape>(ip(Param::TriangleShape)) == TriangleShape::Linear)
                                       ? Oscillator<T>::TriangleShape::Linear
                                       : Oscillator<T>::TriangleShape::Analog;
        if (v.engine == Engine::Analog)
            for (int u = 0; u < v.unison; ++u)
                for (int k = 0; k < 3; ++k)
                {
                    auto& uv = v.uni[static_cast<size_t>(u)];
                    auto& o = uv.osc[static_cast<size_t>(k)];
                    // Oscillator 2 also runs to modulate oscillator 1, and both for the ring.
                    const bool on = v.oscLevel[static_cast<size_t>(k)].live()
                                 || (k == 1 && (v.oscFm.live() || v.ring.live() || v.throughZero))
                                 || (k == 0 && v.ring.live());
                    // A silent secondary oscillator does not advance. Its
                    // ramps still follow the controls and a new start
                    // takes the current settings before restoring phase.
                    if (k != 0 && !first && !on)
                    {
                        uv.oscOn[static_cast<size_t>(k)] = false;
                        continue;
                    }
                    o.setWaveform(waveOf(static_cast<OscWave>(ip(oscParam(k, 0)))));
                    o.setTriangleShape(triangleShape);
                    o.setPulseWidth(static_cast<T>(v.pulseWidth[static_cast<size_t>(k)].start));
                    if (ip(oscParam(k, 6)) != 0)
                    {
                        const double m = uv.master[static_cast<size_t>(k)].start;
                        o.setFrequency(static_cast<T>(m));
                        o.setSyncRatio(static_cast<T>(m > 0.0 ? uv.freq[static_cast<size_t>(k)].start / m : 0.0));
                    }
                    else
                    {
                        o.setSyncRatio(T(0));
                        o.setFrequency(static_cast<T>(uv.freq[static_cast<size_t>(k)].start));
                    }
                    if (on && !uv.oscOn[static_cast<size_t>(k)] && !first)
                        o.setPhase(o.getPhase());   // restart cleanly after a silent stretch
                    uv.oscOn[static_cast<size_t>(k)] = on;
                }
        v.sub.setWaveform(subWaveOf(static_cast<SubWave>(ip(Param::SubWave))));
        v.sub.setTriangleShape(triangleShape);
        v.sub.setFrequency(static_cast<T>(v.subFreq.start));

        switch (v.engine)
        {
            case Engine::String:   tickString(v, mod(ModDest::EngineColor), first); break;
            case Engine::Modal:    tickModal(v, mod(ModDest::EngineColor)); break;
            case Engine::Additive: tickPartials(v, mod(ModDest::EngineColor), first); break;
            default: break;
        }
    }

    /** Formant filter: the three bands of the vowel filter.morph points at
     *  (A, E, I, O, U along its travel), moved by @p shift. */
    void tickFormant(Voice& v, double shift, bool first) noexcept
    {
        static constexpr double kHz[5][3] = {
            { 650.0, 1080.0, 2650.0 }, { 400.0, 1700.0, 2600.0 }, { 290.0, 1870.0, 2800.0 },
            { 400.0, 800.0, 2600.0 }, { 350.0, 600.0, 2700.0 } };
        static constexpr double kDb[5][2] = {
            { -6.0, -7.0 }, { -14.0, -12.0 }, { -15.0, -18.0 }, { -10.0, -12.0 }, { -20.0, -17.0 } };
        const double at = 4.0 * std::clamp(v.morph.target, 0.0, 1.0);
        const int i = std::min(static_cast<int>(at), 3);
        const double t = at - static_cast<double>(i);
        for (int b = 0; b < 3; ++b)
        {
            const double hz = shift * (kHz[i][b] + (kHz[i + 1][b] - kHz[i][b]) * t);
            const double g = std::tan(pi<double> * std::min(hz, 0.45 * internalRate_) / internalRate_);
            auto& r = v.formantG[static_cast<size_t>(b)];
            if (first) r.snap(g);
            else r.to(g, invPeriod_);
        }
        for (int b = 0; b < 2; ++b)
        {
            const double level = std::pow(10.0, (kDb[i][b] + (kDb[i + 1][b] - kDb[i][b]) * t) / 20.0);
            auto& r = v.formantA[static_cast<size_t>(b)];
            if (first) r.snap(level);
            else r.to(level, invPeriod_);
        }
    }

    /** How many times a warp can raise the slope of the phase: the factor a
     *  warped oscillator's band-limiting allows for. */
    [[nodiscard]] static double warpReach(WarpMode mode, double amount) noexcept
    {
        switch (mode)
        {
            case WarpMode::Off:             return 1.0;
            case WarpMode::Bend:            return std::exp2(3.0 * amount);
            case WarpMode::Squeeze:         return 1.0 / (1.0 - 0.9 * amount);
            case WarpMode::PhaseDistortion: return 0.5 / (0.5 - 0.45 * amount);
            case WarpMode::Sync:
            case WarpMode::SoftSync:
            case WarpMode::Formant:         return 1.0 + 7.0 * amount;
        }
        return 1.0;
    }

    /** A drawn envelope's value now; then it moves on one control period.
     *  Each point is reached from wherever the envelope is, in its time and
     *  with its curve, so no setting makes it jump. With the loop on, the
     *  points from loop start to loop end repeat while the key is held. */
    [[nodiscard]] double advanceMseg(Voice& v, int m) noexcept
    {
        auto& s = v.mseg[static_cast<size_t>(m)];
        const int points = std::clamp(ip(msegParam(m, 0)), 1, kMsegPoints);
        const bool loop = ip(msegParam(m, 1)) != 0 && !s.released;
        const int loopEnd = std::clamp(ip(msegParam(m, 3)), 1, points) - 1;
        const int loopStart = std::clamp(ip(msegParam(m, 2)) - 1, 0, loopEnd);
        // Segments that are over (those of no length too) are left behind, a
        // bounded number per tick.
        for (int guard = 0; guard < 2 * kMsegPoints && s.segment < points; ++guard)
        {
            const double length = 0.001 * static_cast<double>(p(msegParam(m, 4 + s.segment)));
            if (s.time < length) break;
            s.time -= length;
            s.from = static_cast<double>(p(msegParam(m, 12 + s.segment)));
            if (loop && s.segment == loopEnd) s.segment = loopStart;
            else ++s.segment;
        }
        double value = s.from;
        if (s.segment < points)
        {
            const double length = 0.001 * static_cast<double>(p(msegParam(m, 4 + s.segment)));
            const double x = length > 0.0 ? std::min(s.time / length, 1.0) : 1.0;
            const double c = static_cast<double>(p(msegParam(m, 20 + s.segment)));
            const double bent = c > 0.0 ? 1.0 - std::pow(1.0 - x, 1.0 + 4.0 * c)
                              : c < 0.0 ? std::pow(x, 1.0 - 4.0 * c) : x;
            value = s.from + (static_cast<double>(p(msegParam(m, 12 + s.segment))) - s.from) * bent;
        }
        s.value = value;
        s.time += static_cast<double>(kControlPeriod) / baseRate_;
        return value;
    }

    /** String engine: the line's length and the loop's gain for this pitch,
     *  at engineRate_. */
    void tickString(Voice& v, double color, bool first) noexcept
    {
        const double hz = std::max(v.uni[0].freq[0].target, kLowestDelayHz);
        const double damping = std::clamp(static_cast<double>(p(Param::StringDamping)) - color, 0.0, 1.0);
        // The damping filter loses as much per second at every rate.
        if (damping != v.stringAmount)
        {
            v.stringAmount = damping;
            v.stringPole = dampingPole(damping);
        }
        const double b = v.stringPole;
        const double w = twoPi<double> * hz / engineRate_;
        const double cw = std::cos(w), sw = std::sin(w);
        // The damping filter's delay and loss at the note's pitch: the line
        // is shorter by the one and the loop's gain makes up the other, so
        // the pitch and string.decay hold whatever the damping.
        const double lag = onePoleLag(b, w, cw, sw);
        const double loss = (1.0 - b) / std::sqrt(1.0 - 2.0 * b * cw + b * b);
        const double seconds = 0.001 * static_cast<double>(p(Param::StringDecay));
        const double trip = std::exp(-6.907755278982137 / (hz * seconds));
        v.stringCoef = b;
        v.stringGain = std::min(trip / loss, 1.0);
        const double delay = std::clamp(engineRate_ / hz - lag, 2.0, static_cast<double>(lineMask_ - 4));
        if (first) v.stringDelay.snap(delay);
        else v.stringDelay.to(delay, invPeriod_);
    }

    /** Modal engine: each mode's rotation for this pitch; its decay when the
     *  parameters move. */
    void tickModal(Voice& v, double color) noexcept
    {
        const double hz = v.uni[0].freq[0].target;
        const bool setup = v.modalStamp != engineStamp_ || color != v.engineColor || v.modalHz < 0.0;
        if (!setup && hz == v.modalHz) return;
        const auto material = static_cast<ModalMaterial>(ip(Param::ModalMaterial));
        if (setup)
        {
            const double bright = std::clamp(static_cast<double>(p(Param::ModalBrightness)) + color, 0.0, 1.0);
            const double seconds = 0.001 * static_cast<double>(p(Param::ModalDecay));
            for (int k = 0; k < kNumModes; ++k)
            {
                // Higher modes die sooner, the more so the duller the body.
                const double t60 = seconds / std::pow(std::max(modeRatio(material, k), 1.0), 2.0 * (1.0 - bright));
                v.modeRadius[static_cast<size_t>(k)] = std::exp(-6.907755278982137 / (t60 * internalRate_));
            }
        }
        v.modalHz = hz;
        v.modalStamp = engineStamp_;
        v.engineColor = color;
        for (int k = 0; k < kNumModes; ++k)
        {
            const auto i = static_cast<size_t>(k);
            const double f = hz * modeRatio(material, k);
            double c = 0.0, s = 0.0;
            if (f < 0.45 * internalRate_)
            {
                const double w = twoPi<double> * f / internalRate_;
                c = v.modeRadius[i] * std::cos(w);
                s = v.modeRadius[i] * std::sin(w);
            }
            v.modeCos[i] = c;
            v.modeSin[i] = s;
        }
    }

    /** Additive engine: each partial's rotation for this pitch and the level
     *  it moves to over the period (fading out towards Nyquist). */
    void tickPartials(Voice& v, double color, bool first) noexcept
    {
        const double hz = v.uni[0].freq[0].target;
        const int count = std::clamp(ip(Param::AdditivePartials), 1, kMaxPartials);
        const double stretch = static_cast<double>(p(Param::AdditiveStretch));
        const double inharmonic = 0.004 * stretch * stretch;
        const double limit = 0.48 * internalRate_;
        const double fade = 0.04 * internalRate_;
        const double w = twoPi<double> * hz / internalRate_;
        const bool moved = hz != v.addHz || v.addStamp != engineStamp_;
        v.addHz = hz;
        v.addStamp = engineStamp_;
        const double c1 = std::cos(w), s1 = std::sin(w);
        double c = 1.0, s = 0.0;
        int live = 0;
        for (int n = 0; n < kMaxPartials; ++n)
        {
            const auto i = static_cast<size_t>(n);
            const double h = static_cast<double>(n + 1);
            const double bend = inharmonic > 0.0 ? std::sqrt(1.0 + inharmonic * (h * h - 1.0)) : 1.0;
            double target = 0.0;
            if (n < count)
            {
                if (moved)
                {
                    if (inharmonic > 0.0)
                    {
                        c = std::cos(w * h * bend);
                        s = std::sin(w * h * bend);
                    }
                    else
                    {
                        // The next harmonic's rotation from this one's.
                        const double next = c * c1 - s * s1;
                        s = s * c1 + c * s1;
                        c = next;
                    }
                    v.addCos[i] = c;
                    v.addSin[i] = s;
                }
                const double room = std::clamp((limit - hz * h * bend) / fade, 0.0, 1.0);
                // Engine Color brightens (above zero) or dulls the upper partials.
                const double tint = std::clamp(1.0 + color * (1.0 - 1.0 / h), 0.0, 2.0);
                target = partialLevel_[i] * room * tint;
            }
            if (first)
            {
                v.addAmp[i] = target;
                v.addStep[i] = 0.0;
            }
            else
            {
                // Towards the target in 10 ms, a straight line inside the period.
                const double next = v.addAmp[i] + (target - v.addAmp[i]) * smoothAlpha_;
                v.addStep[i] = (next - v.addAmp[i]) * invPeriod_;
            }
            if (target > 0.0 || v.addAmp[i] > 1e-9) live = n + 1;
            // The phasor's length, kept at one.
            const double keep = 1.5 - 0.5 * (v.addC[i] * v.addC[i] + v.addS[i] * v.addS[i]);
            v.addC[i] *= keep;
            v.addS[i] *= keep;
        }
        v.addCount = live;
    }

    [[nodiscard]] static typename Oscillator<T>::Waveform waveOf(OscWave w) noexcept
    {
        using W = typename Oscillator<T>::Waveform;
        switch (w)
        {
            case OscWave::Sine:     return W::Sine;
            case OscWave::Triangle: return W::Triangle;
            case OscWave::Saw:      return W::Saw;
            case OscWave::Pulse:    return W::Square;
        }
        return W::Saw;
    }

    [[nodiscard]] static typename Oscillator<T>::Waveform subWaveOf(SubWave w) noexcept
    {
        using W = typename Oscillator<T>::Waveform;
        switch (w)
        {
            case SubWave::Square:   return W::Square;
            case SubWave::Triangle: return W::Triangle;
            case SubWave::Sine:     return W::Sine;
        }
        return W::Square;
    }

    [[nodiscard]] const WavetableBank& bankFor(const Voice& v, int k) const noexcept
    {
        const int b = ip(wtParam(k, 0));
        if (b >= WavetableBank::kNumBuiltins)
        {
            if (v.content != nullptr && v.content->wavetable != nullptr) return *v.content->wavetable;
            return WavetableBank::builtin(WavetableBank::Builtin::Basic);
        }
        return WavetableBank::builtin(static_cast<WavetableBank::Builtin>(b));
    }

    // ===================================================================================
    // Rendering
    // ===================================================================================

    /** renderPiece() for a ladder under filter.ladderSelfOscillation. */
    DSPARK_NOINLINE void renderSelfOscillatingPiece(AudioBufferView<T> out, int start, int len, int& e,
                                                    bool lastPiece) noexcept
    {
        renderPiece<true>(out, start, len, e, lastPiece);
    }

    template <bool SelfOscillating>
    void renderPiece(AudioBufferView<T> out, int start, int len, int& e, bool lastPiece) noexcept
    {
        const int lenHi = len * factor_;
        T* hiL = mix_[0].data();
        T* hiR = mix_[1].data();
        if (factor_ > 1)
        {
            const AudioBufferView<T> hi = (factor_ == 2) ? os2_.getHighRateBlock(len) : os4_.getHighRateBlock(len);
            hiL = hi.getChannel(0);
            hiR = hi.getChannel(1);
        }
        std::fill_n(hiL, lenHi, T(0));
        std::fill_n(hiR, lenHi, T(0));

        int cursor = 0;
        while (e < eventCount_)
        {
            const Event& ev = events_[static_cast<size_t>(e)];
            const int offset = std::max(ev.offset, 0);
            if (!lastPiece && offset >= start + len) break;
            const int local = std::clamp(offset - start, 0, len);
            const int atHi = (local >= len) ? lenHi : local * factor_ + shift_;
            if (atHi > cursor) { renderFilters<SelfOscillating>(hiL, hiR, cursor, atHi); cursor = atHi; }
            offsetHi_ = cursor;
            apply(ev);
            ++e;
        }
        if (cursor < lenHi) renderFilters<SelfOscillating>(hiL, hiR, cursor, lenHi);
        timeHi_ += lenHi;
        offsetHi_ = 0;

        T* baseL = mix_[0].data();
        T* baseR = mix_[1].data();
        if (factor_ > 1)
        {
            T* ch[2] = { baseL, baseR };
            const AudioBufferView<T> base(ch, 2, len);
            // Float bus: sum the symmetric half-band from its small
            // outer taps inward to keep the ladder's low noise floor.
            if (factor_ == 2) os2_.template downsampleBlock<std::is_same_v<T, float>>(base);
            else os4_.template downsampleBlock<std::is_same_v<T, float>>(base);
        }

        // Master volume, smoothed (10 ms) per output sample.
        const double targetGain = decibelsToGain(static_cast<double>(p(Param::MasterVolume)), -200.0);
        const double a = 1.0 - std::exp(-1.0 / (0.010 * baseRate_));
        const int nCh = out.getNumChannels();
        T* outL = nCh > 0 ? out.getChannel(0) : nullptr;
        T* outR = nCh > 1 ? out.getChannel(1) : nullptr;
        for (int i = 0; i < len; ++i)
        {
            masterGain_ += (targetGain - masterGain_) * a;
            const auto g = static_cast<T>(masterGain_);
            if (outR != nullptr)
            {
                outL[start + i] = baseL[i] * g;
                outR[start + i] = baseR[i] * g;
            }
            else if (outL != nullptr)
            {
                outL[start + i] = T(0.5) * (baseL[i] + baseR[i]) * g;
            }
        }
    }

    // Voices render in chunks, flightOf() of them at a time. Each lane first
    // gathers its voice's sources and the per-sample values of its filter and
    // amplifier; then the lanes' filter recursions run in one loop. A ZDF
    // ladder or SVF sample is a chain of dependent operations, so a second
    // independent chain in flight nearly halves the filter's cost (and four
    // lower it again on the cores named at kFlight). The arithmetic per voice is
    // unchanged and every output sample still sums the voices in index order,
    // so the output is identical to rendering the voices one after another.
    // Without a filter there is no recursion to interleave: each voice
    // renders its whole stretch and adds itself to the output as it goes.

    /** renderVoices(), or renderSelfOscillating() for a ladder under
     *  filter.ladderSelfOscillation (chosen once a block by processBlock()):
     *  apart from renderVoices(), the setting leaves the filters' loop and
     *  its kernels as those of every other setting. */
    template <bool SelfOscillating>
    void renderFilters(T* hiL, T* hiR, int from, int to) noexcept
    {
        if constexpr (SelfOscillating)
            renderSelfOscillating(static_cast<FilterType>(ip(Param::FilterType)), hiL, hiR, from, to);
        else
            renderVoices(hiL, hiR, from, to);
    }

    void renderVoices(T* hiL, T* hiR, int from, int to) noexcept
    {
        const auto type = static_cast<FilterType>(ip(Param::FilterType));
        if (type == FilterType::Off)
        {
            for (auto& v : voices_)
                if (v.active) gather(v, lanes_[0], from, to, type, hiL, hiR);
            return;
        }
        const bool second = static_cast<Filter2Type>(ip(Param::Filter2Type)) != Filter2Type::Off;
        const int flight = flightOf(type);
        for (int c0 = from; c0 < to; c0 += kChunk)
        {
            const int c1 = std::min(to, c0 + kChunk);
            int pending = 0;
            for (auto& v : voices_)
            {
                if (!v.active) continue;
                gather(v, lanes_[static_cast<size_t>(pending)], c0, c1, type, hiL, hiR);
                if (++pending == flight)
                {
                    mixLanes(type, hiL, hiR, pending, second);
                    pending = 0;
                }
            }
            if (pending > 0) mixLanes(type, hiL, hiR, pending, second);
        }
    }

    [[nodiscard]] static constexpr bool isLadder(FilterType type) noexcept
    {
        return type == FilterType::LadderLp24 || type == FilterType::LadderLp12
            || type == FilterType::LadderBp12 || type == FilterType::LadderHp24;
    }

    /** renderVoices() for a ladder under filter.ladderSelfOscillation. */
    DSPARK_NOINLINE void renderSelfOscillating(FilterType type, T* hiL, T* hiR, int from, int to) noexcept
    {
        const bool second = static_cast<Filter2Type>(ip(Param::Filter2Type)) != Filter2Type::Off;
        const int flight = flightOf(type);
        for (int c0 = from; c0 < to; c0 += kChunk)
        {
            const int c1 = std::min(to, c0 + kChunk);
            int pending = 0;
            for (auto& v : voices_)
            {
                if (!v.active) continue;
                gather(v, lanes_[static_cast<size_t>(pending)], c0, c1, type, hiL, hiR);
                if (++pending == flight)
                {
                    mixSelfOscillating(type, hiL, hiR, pending, second);
                    pending = 0;
                }
            }
            if (pending > 0) mixSelfOscillating(type, hiL, hiR, pending, second);
        }
    }

    /** Sources, control ticks and amplifier of one voice over [from, to):
     *  with a filter, at most one chunk gathered into the lane; without one,
     *  any stretch, added to the output. Deactivates the voice when it ends. */
    void gather(Voice& v, Lane& lane, int from, int to, FilterType type, T* outL, T* outR) noexcept
    {
        const bool filtered = type != FilterType::Off;
        const bool ladder = type == FilterType::LadderLp24 || type == FilterType::LadderLp12
                         || type == FilterType::LadderBp12 || type == FilterType::LadderHp24;
        // The filters whose lane carries the resonance itself, and those with a drive.
        const bool driven = ladder || type == FilterType::DiodeLp || type == FilterType::K35Lp
                         || type == FilterType::K35Hp;
        const bool byResonance = driven || type == FilterType::Comb;
        const bool newer = type > FilterType::SvfNotch;
        lane.voice = &v;
        lane.start = from;
        lane.second = filtered ? static_cast<Filter2Type>(ip(Param::Filter2Type)) : Filter2Type::Off;
        lane.parallel = static_cast<FilterRouting>(ip(Param::FilterRouting)) == FilterRouting::Parallel;
        int i = from;
        while (i < to)
        {
            if (v.tickLeft == 0)
            {
                offsetHi_ = i;
                controlTick(v);
                v.tickLeft = periodHi_;
            }
            const int m = std::min(to - i, v.tickLeft);
            const int at = filtered ? i - from : 0;   // unfiltered: scratch per segment
            double* L = lane.l.data() + at;
            double* R = lane.r.data() + at;
            std::fill_n(L, m, 0.0);
            std::fill_n(R, m, 0.0);
            renderSources(v, L, R, m);

            const int pos0 = v.tickPos;
            // What only the newer filters, the second one and the filter FM read.
            const bool extras = filtered && (newer || lane.second != Filter2Type::Off || v.filterFm.live());
            if (filtered && v.saturation.live()) saturateSources(v, L, R, m, pos0);
            // Reuse a settled volume and pan across this control interval.
            const bool steady = (!filtered || (type != FilterType::Formant && type != FilterType::Sem
                                               && !v.filterFm.live() && lane.second == Filter2Type::Off))
                             && v.stealLeft < 0 && v.amp.isAtSustain() && v.ampGain.step == 0.0
                             && v.panL.step == 0.0 && v.panR.step == 0.0;
            if (at == 0) lane.fixed = false;
            if (steady && type >= FilterType::SvfLp && type <= FilterType::SvfNotch
                && v.g.step == 0.0 && v.svfK.step == 0.0)
            {
                const T g = static_cast<T>(v.g.start), q = static_cast<T>(v.svfK.start);
                const double a = v.amp.getCurrentValue() * v.ampGain.start;
                if (at == 0)
                {
                    lane.fixed = true;
                    lane.g[0] = g;
                    lane.q[0] = q;
                    lane.gain[0] = a;
                    lane.panL[0] = v.panL.start;
                    lane.panR[0] = v.panR.start;
                }
                if (lane.fixed && lane.g[0] == g && lane.q[0] == q && lane.gain[0] == a
                    && lane.panL[0] == v.panL.start && lane.panR[0] == v.panR.start)
                {
                    v.tickLeft -= m;
                    v.tickPos += m;
                    v.ageHi += m;
                    i += m;
                    continue;
                }
            }
            if (lane.fixed) lane.expandControls(at);
            if (steady)
            {
                const double a = v.amp.getCurrentValue() * v.ampGain.start;
                if (!filtered)
                {
                    for (int j = 0; j < m; ++j)
                    {
                        const double l = L[j], r = v.stereo ? R[j] : l;
                        addPanned(outL[i + j], l * a, v.panL.start);
                        addPanned(outR[i + j], r * a, v.panR.start);
                    }
                }
                else if (type == FilterType::Comb)
                {
                    for (int j = 0; j < m; ++j)
                    {
                        const int pos = pos0 + j;
                        const auto k = static_cast<size_t>(at + j);
                        lane.q[k] = static_cast<T>(v.resonance.at(pos));
                        lane.morph[k] = static_cast<T>(v.combOpen.at(pos));
                        lane.aux[k] = static_cast<T>(std::clamp(v.combDelay.at(pos), 2.0,
                                                               static_cast<double>(lineMask_ - 4)));
                        lane.gain[k] = a;
                        lane.panL[k] = v.panL.start;
                        lane.panR[k] = v.panR.start;
                    }
                }
                else
                {
                    const auto& q = byResonance ? v.resonance : v.svfK;
                    for (int j = 0; j < m; ++j)
                    {
                        const auto k = static_cast<size_t>(at + j);
                        lane.g[k] = static_cast<T>(v.g.at(pos0 + j));
                        lane.q[k] = static_cast<T>(q.at(pos0 + j));
                        if (driven) lane.drive[k] = static_cast<T>(v.drive.at(pos0 + j));
                        lane.gain[k] = a;
                        lane.panL[k] = v.panL.start;
                        lane.panR[k] = v.panR.start;
                    }
                }
                v.tickLeft -= m;
                v.tickPos += m;
                v.ageHi += m;
                i += m;
                continue;
            }
            for (int j = 0; j < m; ++j)
            {
                const int pos = pos0 + j;
                const auto s = static_cast<size_t>(at + j);
                if (filtered)
                {
                    lane.g[s] = static_cast<T>(v.g.at(pos));
                    lane.q[s] = static_cast<T>(byResonance ? v.resonance.at(pos) : v.svfK.at(pos));
                    if (driven) lane.drive[s] = static_cast<T>(v.drive.at(pos));
                    if (extras) gatherExtras(v, lane, s, pos, type);
                }
                double gain = v.amp.getNextValue() * v.ampGain.at(pos);
                if (v.stealLeft >= 0)
                {
                    gain *= static_cast<double>(v.stealLeft) / static_cast<double>(stealFade_);
                    if (--v.stealLeft < 0)
                    {
                        lane.count = at + j;
                        v.active = false;
                        return;
                    }
                }
                if (filtered)
                {
                    lane.gain[s] = gain;
                    lane.panL[s] = v.panL.at(pos);
                    lane.panR[s] = v.panR.at(pos);
                }
                else
                {
                    const double l = L[j];
                    const double r = v.stereo ? R[j] : l;
                    addPanned(outL[i + j], l * gain, v.panL.at(pos));
                    addPanned(outR[i + j], r * gain, v.panR.at(pos));
                }
                if (!v.amp.isActive())
                {
                    lane.count = at + j + 1;
                    v.active = false;
                    return;
                }
            }
            v.tickLeft -= m;
            v.tickPos += m;
            v.ageHi += m;
            i += m;
        }
        lane.count = to - from;
    }

    /** What the newer filters, the second filter and the filter FM read at
     *  one sample of the lane. */
    void gatherExtras(Voice& v, Lane& lane, size_t s, int pos, FilterType type) noexcept
    {
        constexpr double kHighestG = 31.82;   // tan(0.49 pi)
        double swing = 1.0;
        if (v.filterFm.live())
        {
            // The cutoff moves filter.fm octaves either side, at the rate of a sine.
            swing = std::exp2(v.filterFm.at(pos) * fastSin(twoPi<double> * v.fmPhase));
            lane.g[s] = static_cast<T>(std::min(static_cast<double>(lane.g[s]) * swing, kHighestG));
            v.fmPhase += v.fmHz.at(pos) / internalRate_;
            if (v.fmPhase >= 1.0) v.fmPhase -= 1.0;
        }
        if (lane.second != Filter2Type::Off)
        {
            lane.g2[s] = static_cast<T>(v.g2.at(pos));
            lane.k2[s] = static_cast<T>(v.k2.at(pos));
        }
        if (type == FilterType::Sem)
        {
            lane.morph[s] = static_cast<T>(v.morph.at(pos));
        }
        else if (type == FilterType::Comb)
        {
            lane.morph[s] = static_cast<T>(v.combOpen.at(pos));
            lane.aux[s] = static_cast<T>(std::clamp(v.combDelay.at(pos) / swing, 2.0,
                                                    static_cast<double>(lineMask_ - 4)));
        }
        else if (type == FilterType::Formant)
        {
            lane.g[s] = static_cast<T>(std::min(v.formantG[0].at(pos) * swing, kHighestG));
            lane.aux[s] = static_cast<T>(std::min(v.formantG[1].at(pos) * swing, kHighestG));
            lane.drive[s] = static_cast<T>(std::min(v.formantG[2].at(pos) * swing, kHighestG));
            lane.morph[s] = static_cast<T>(v.formantA[0].at(pos));
            lane.aux2[s] = static_cast<T>(v.formantA[1].at(pos));
        }
    }

    /** tanh through its antiderivative (ln cosh), one sample to the next: the
     *  mean of tanh over the step the input took, which leaves far less alias
     *  than tanh of each sample. */
    [[nodiscard]] static double smoothTanh(double u, double& last, double& area) noexcept
    {
        const double a = std::abs(u);
        const double f = a + std::log1p(std::exp(-2.0 * a)) - 0.6931471805599453;
        const double du = u - last;
        const double y = std::abs(du) > 1e-5 ? (f - area) / du : std::tanh(0.5 * (u + last));
        last = u;
        area = f;
        return y;
    }

    /** The saturator before the filter: the sources pushed into a tanh, by
     *  up to 18 dB at filter.saturation 1. Unit gain as the amount reaches 0. */
    void saturateSources(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        for (int j = 0; j < m; ++j)
        {
            const double d = std::max(8.0 * v.saturation.at(pos0 + j), 1e-3);
            const double makeup = (1.0 + 0.35 * d) / d;
            L[j] = makeup * smoothTanh(d * L[j], v.satIn[0], v.satArea[0]);
            if (v.stereo) R[j] = makeup * smoothTanh(d * R[j], v.satIn[1], v.satArea[1]);
        }
    }

    template <class Kernel, FilterType Type>
    void mixBoth(T* outL, T* outR, int lanes, bool second) noexcept
    {
        // All ladder types share the voice's state when switching models.
        // Narrow it once per chunk for the diode and K35 recurrences.
        constexpr int stages = Type == FilterType::DiodeLp ? 4
                             : (Type == FilterType::K35Lp || Type == FilterType::K35Hp) ? 2 : 0;
        if constexpr (stages != 0)
            for (int j = 0; j < lanes; ++j)
            {
                auto& lane = lanes_[static_cast<size_t>(j)];
                for (size_t ch = 0; ch < (lane.voice->stereo ? 2u : 1u); ++ch)
                    for (size_t k = 0; k < stages; ++k)
                        lane.state[ch][k] = static_cast<T>(lane.voice->ladder[ch][k]);
            }
        if (second) mixWith<TwoFilters<Kernel>, flightOf(Type)>(outL, outR, lanes);
        else
        {
            if constexpr (Type >= FilterType::LadderLp24 && Type <= FilterType::LadderHp24)
                if (lanes == 2 && mixLadderPair<Kernel>(outL, outR)) return;
            if constexpr (Type >= FilterType::SvfLp && Type <= FilterType::SvfNotch)
            {
                if (lanes == 2 && mixMonoPair<Kernel>(outL, outR)) return;
                for (int l = 0; l < lanes; ++l)
                {
                    auto& row = lanes_[static_cast<size_t>(l)];
                    row.expandControls(row.count);
                }
            }
            mixWith<Kernel, flightOf(Type)>(outL, outR, lanes);
        }
        if constexpr (stages != 0)
            for (int j = 0; j < lanes; ++j)
            {
                auto& lane = lanes_[static_cast<size_t>(j)];
                if (lane.count == 0) continue;
                for (size_t ch = 0; ch < (lane.voice->stereo ? 2u : 1u); ++ch)
                    std::copy_n(lane.state[ch].begin(), stages, lane.voice->ladder[ch].begin());
            }
    }

    /** mixLanes() for a ladder under filter.ladderSelfOscillation. */
    void mixSelfOscillating(FilterType type, T* outL, T* outR, int lanes, bool second) noexcept
    {
        using detail::LadderTap;
        using F = FilterType;
        switch (type)
        {
            case FilterType::LadderLp12: mixBoth<LadderKernel<LadderTap::LP12, true>, F::LadderLp12>(outL, outR, lanes, second); break;
            case FilterType::LadderBp12: mixBoth<LadderKernel<LadderTap::BP12, true>, F::LadderBp12>(outL, outR, lanes, second); break;
            case FilterType::LadderHp24: mixBoth<LadderKernel<LadderTap::HP24, true>, F::LadderHp24>(outL, outR, lanes, second); break;
            default:                     mixBoth<LadderKernel<LadderTap::LP24, true>, F::LadderLp24>(outL, outR, lanes, second); break;
        }
    }

    // GCC can contract just one of the copies of a mixing loop. Make
    // the final rounding independent of the number of voices in a group.
    static void addPanned(T& sum, double value, double pan) noexcept
    {
#if defined(__GNUC__) && !defined(__clang__) && (defined(__aarch64__) || defined(__FMA__))
        if constexpr (std::is_same_v<T, double>)
        {
            sum = std::fma(value, pan, sum);
            return;
        }
#endif
        sum += static_cast<T>(value * pan);
    }

    // The pair of four-pole recurrences stays in registers, including
    // when the input and output buffers hold floats.
    template <class Kernel>
    DSPARK_NOINLINE bool mixLadderPair(T* outL, T* outR) noexcept
    {
        auto& a = lanes_[0];
        auto& b = lanes_[1];
        if (a.voice->stereo || b.voice->stereo || a.count != b.count || a.start != b.start) return false;
        auto x = a.voice->ladder[0], y = b.voice->ladder[0];
        for (int j = 0; j < a.count; ++j)
        {
            const auto i = static_cast<size_t>(j);
            const double u = Kernel::one(a, i, x) * a.gain[i];
            const double v = Kernel::one(b, i, y) * b.gain[i];
            addPanned(outL[a.start + j], u, a.panL[i]);
            addPanned(outR[a.start + j], u, a.panR[i]);
            addPanned(outL[a.start + j], v, b.panL[i]);
            addPanned(outR[a.start + j], v, b.panR[i]);
        }
        a.voice->ladder[0] = x;
        b.voice->ladder[0] = y;
        return true;
    }

    // In a pair of mono state-variable filters both recurrences
    // can stay in registers for the chunk.
    template <class Kernel>
    DSPARK_NOINLINE bool mixMonoPair(T* outL, T* outR) noexcept
    {
        auto& a = lanes_[0];
        auto& b = lanes_[1];
        if (!a.voice->stereo && !b.voice->stereo && a.count == b.count && a.start == b.start)
        {
            auto x = a.voice->svf[0], y = b.voice->svf[0];
            if (a.fixed && b.fixed && a.count != 0)
            {
                const T ga = a.g[0], gb = b.g[0], ka = a.q[0], kb = b.q[0];
                const T aa = T(1) / (T(1) + ga * (ga + ka));
                const T ba = T(1) / (T(1) + gb * (gb + kb));
                const T ab = ga * aa, bb = gb * ba;
                for (int j = 0; j < a.count; ++j)
                {
                    const auto i = static_cast<size_t>(j);
                    const double u = Kernel::step(static_cast<T>(a.l[i]), x, aa, ab, ga * ab, ka) * a.gain[0];
                    const double v = Kernel::step(static_cast<T>(b.l[i]), y, ba, bb, gb * bb, kb) * b.gain[0];
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
                    // Packing the two states of one filter costs a shuffle on
                    // every iteration. Keep the two recurrences independent.
                    if constexpr (std::is_same_v<T, float>)
                        __asm__ ("" : "+x"(x.ic1eq), "+x"(y.ic1eq));
#endif
                    addPanned(outL[a.start + j], u, a.panL[0]);
                    addPanned(outR[a.start + j], u, a.panR[0]);
                    addPanned(outL[a.start + j], v, b.panL[0]);
                    addPanned(outR[a.start + j], v, b.panR[0]);
                }
                a.voice->svf[0] = x;
                b.voice->svf[0] = y;
                return true;
            }
            a.expandControls(a.count);
            b.expandControls(b.count);
            const auto run = [](const Lane& lane, size_t i, auto& state) {
                const T g = lane.g[i], k = lane.q[i];
                const T a1 = T(1) / (T(1) + g * (g + k));
                const T a2 = g * a1;
                return Kernel::step(static_cast<T>(lane.l[i]), state, a1, a2, g * a2, k) * lane.gain[i];
            };
            for (int j = 0; j < a.count; ++j)
            {
                const auto i = static_cast<size_t>(j);
                const double u = run(a, i, x);
                const double v = run(b, i, y);
                addPanned(outL[a.start + j], u, a.panL[i]);
                addPanned(outR[a.start + j], u, a.panR[i]);
                addPanned(outL[a.start + j], v, b.panL[i]);
                addPanned(outR[a.start + j], v, b.panR[i]);
            }
            a.voice->svf[0] = x;
            b.voice->svf[0] = y;
            return true;
        }
        return false;
    }

    void mixLanes(FilterType type, T* outL, T* outR, int lanes, bool second) noexcept
    {
        using detail::LadderTap;
        using F = FilterType;
        switch (type)
        {
            case FilterType::LadderLp24: mixBoth<LadderKernel<LadderTap::LP24>, F::LadderLp24>(outL, outR, lanes, second); break;
            case FilterType::LadderLp12: mixBoth<LadderKernel<LadderTap::LP12>, F::LadderLp12>(outL, outR, lanes, second); break;
            case FilterType::LadderBp12: mixBoth<LadderKernel<LadderTap::BP12>, F::LadderBp12>(outL, outR, lanes, second); break;
            case FilterType::LadderHp24: mixBoth<LadderKernel<LadderTap::HP24>, F::LadderHp24>(outL, outR, lanes, second); break;
            case FilterType::SvfHp:      mixBoth<SvfKernel<FilterType::SvfHp>, F::SvfHp>(outL, outR, lanes, second); break;
            case FilterType::SvfBp:      mixBoth<SvfKernel<FilterType::SvfBp>, F::SvfBp>(outL, outR, lanes, second); break;
            case FilterType::SvfNotch:   mixBoth<SvfKernel<FilterType::SvfNotch>, F::SvfNotch>(outL, outR, lanes, second); break;
            case FilterType::DiodeLp:    mixBoth<DiodeKernel, F::DiodeLp>(outL, outR, lanes, second); break;
            case FilterType::K35Lp:      mixBoth<K35Kernel<false>, F::K35Lp>(outL, outR, lanes, second); break;
            case FilterType::K35Hp:      mixBoth<K35Kernel<true>, F::K35Hp>(outL, outR, lanes, second); break;
            case FilterType::Sem:        mixBoth<SemKernel, F::Sem>(outL, outR, lanes, second); break;
            case FilterType::Comb:
                for (int n = 0; n < lanes; ++n) combLane(lanes_[static_cast<size_t>(n)]);
                mixBoth<CombKernel, F::Comb>(outL, outR, lanes, second);
                break;
            case FilterType::Formant:    mixBoth<FormantKernel, F::Formant>(outL, outR, lanes, second); break;
            default:                     mixBoth<SvfKernel<FilterType::SvfLp>, F::SvfLp>(outL, outR, lanes, second); break;
        }
    }

    /** Filters the gathered lanes and adds them to the output; the samples
     *  the lanes in flight all hold are interleaved, the rest of each lane
     *  follows in lane order (so every output sample still adds its voices in
     *  that order). */
    template <class Kernel, int Flight>
    void mixWith(T* outL, T* outR, int lanes) noexcept
    {
        Lane& a = lanes_[0];
        Lane& b = lanes_[1];
        int done = 0;
        if constexpr (Flight >= 4)
        {
            if (lanes == 4)
            {
                Lane& c = lanes_[2];
                Lane& d = lanes_[3];
                done = std::min(std::min(a.count, b.count), std::min(c.count, d.count));
                for (int j = 0; j < done; ++j)
                {
                    mixSample<Kernel>(a, j, outL, outR);
                    mixSample<Kernel>(b, j, outL, outR);
                    mixSample<Kernel>(c, j, outL, outR);
                    mixSample<Kernel>(d, j, outL, outR);
                }
            }
        }
        const int both = lanes >= 2 ? std::min(a.count, b.count) : 0;
        for (int j = done; j < both; ++j)
        {
            mixSample<Kernel>(a, j, outL, outR);
            mixSample<Kernel>(b, j, outL, outR);
        }
        for (int j = std::max(done, both); j < a.count; ++j) mixSample<Kernel>(a, j, outL, outR);
        if (lanes >= 2)
            for (int j = std::max(done, both); j < b.count; ++j) mixSample<Kernel>(b, j, outL, outR);
        if constexpr (Flight > 2)
        {
            for (int n = 2; n < lanes; ++n)
            {
                Lane& lane = lanes_[static_cast<size_t>(n)];
                for (int j = done; j < lane.count; ++j) mixSample<Kernel>(lane, j, outL, outR);
            }
        }
    }

    template <class Kernel>
    static void mixSample(Lane& lane, int j, T* outL, T* outR) noexcept
    {
        const auto s = static_cast<size_t>(j);
        Voice& v = *lane.voice;
        double l = lane.l[s];
        double r = v.stereo ? lane.r[s] : l;
        Kernel::run(v, lane, s, l, r);
        addPanned(outL[lane.start + j], l * lane.gain[s], lane.panL[s]);
        addPanned(outR[lane.start + j], r * lane.gain[s], lane.panR[s]);
    }

    /// Loop gain of the ladder at resonance 1 under filter.ladderSelfOscillation,
    /// as a multiple of the boundary k = 4: it oscillates from resonance 1 / 1.1.
    static constexpr double kLadderSelfTop = 1.1;

    /** The ladder; @p Bounded is filter.ladderSelfOscillation: the loop gain
     *  reaches kLadderSelfTop times the boundary at resonance 1 and the
     *  feedback always passes the saturation, which then sets the level of
     *  the oscillation. */
    template <detail::LadderTap Tap, bool Bounded = false> struct LadderKernel
    {
        static double one(const Lane& lane, size_t i, std::array<double, 4>& z) noexcept
        {
            const double q = lane.q[i];
            const auto c = detail::makeLadderCoeffs<double, true>(lane.g[i], Bounded ? q * kLadderSelfTop : q);
            return detail::ladderStep<Tap, Bounded, double, true>(lane.l[i], z, c, lane.drive[i]);
        }

        static void run(Voice& v, const Lane& lane, size_t s, double& l, double& r) noexcept
        {
            const double q = lane.q[s];
            const auto c = detail::makeLadderCoeffs<double, true>(lane.g[s], Bounded ? q * kLadderSelfTop : q);
            const double drive = lane.drive[s];
            l = detail::ladderStep<Tap, Bounded, double, true>(l, v.ladder[0], c, drive);
            r = v.stereo ? detail::ladderStep<Tap, Bounded, double, true>(r, v.ladder[1], c, drive) : l;
        }
    };

    template <FilterType Type> struct SvfKernel
    {
        static T highpass(T x, T k, T bandpass, T lowpass) noexcept { return x - k * bandpass - lowpass; }

        static double step(T x, detail::TptSvfState<T>& state, T a1, T a2, T a3, T k) noexcept
        {
            const auto o = detail::tptSvfStep(x, state, a1, a2, a3);
            if constexpr (Type == FilterType::SvfHp)
                return static_cast<double>(highpass(x, k, o.bandpass, o.lowpass));
            else if constexpr (Type == FilterType::SvfBp)
                return static_cast<double>(k * o.bandpass);   // unit peak gain
            else if constexpr (Type == FilterType::SvfNotch)
                return static_cast<double>(o.lowpass + highpass(x, k, o.bandpass, o.lowpass));
            else
                return static_cast<double>(o.lowpass);
        }

        static void run(Voice& v, const Lane& lane, size_t s, double& l, double& r) noexcept
        {
            const T g = lane.g[s];
            const T k = lane.q[s];
            const T a1 = T(1) / (T(1) + g * (g + k));
            const T a2 = g * a1;
            const T a3 = g * a2;
            l = step(static_cast<T>(l), v.svf[0], a1, a2, a3, k);
            r = v.stereo ? step(static_cast<T>(r), v.svf[1], a1, a2, a3, k) : l;
        }
    };

    /** The feedback of the newer filters, bounded as the ladder bounds its own. */
    [[nodiscard]] static T bounded(T x, T drive) noexcept
    {
        return drive > T(1) ? fastTanh(x * drive) / drive : x;
    }

    /** A ladder of four stages that load one another, as a ladder of diodes
     *  does: each stage reads the mean of its neighbours, the first one the
     *  input and the second stage. Solved without a delay in the loop, as
     *  the transistor ladder is. Its resonance sits at 1 / sqrt(2) of the
     *  stages' own corner, so the stages are tuned that much higher and the
     *  peak (and the self-oscillation, from a resonance of about 0.97)
     *  stays at the cutoff. */
    struct DiodeKernel
    {
        struct Coeffs
        {
            T g, h, i4, G4, i3, G3, i2, G2, i1, G1, k, invDen, makeup;
        };

        static T step(T x, std::array<T, 4>& z, const Coeffs& c, T drive) noexcept
        {
            // Each stage's output is a gain times the stage before it plus
            // what its own state and the stages after it leave: G y + S.
            const T S4 = z[3] * c.i4;
            const T S3 = (c.h * S4 + z[2]) * c.i3;
            const T S2 = (c.h * S3 + z[1]) * c.i2;
            const T S1 = (c.g * S2 + z[0]) * c.i1;
            const T sigma = c.G4 * (c.G3 * (c.G2 * S1 + S2) + S3) + S4;
            const T u = (x - c.k * bounded(sigma, drive)) * c.invDen;
            const T y1 = c.G1 * u + S1;
            const T y2 = c.G2 * y1 + S2;
            const T y3 = c.G3 * y2 + S3;
            const T y4 = c.G4 * y3 + S4;
            z[0] = T(2) * y1 - z[0];
            z[1] = T(2) * y2 - z[1];
            z[2] = T(2) * y3 - z[2];
            z[3] = T(2) * y4 - z[3];
            return y4 * c.makeup;
        }

        static void run(Voice& v, Lane& lane, size_t s, double& l, double& r) noexcept
        {
            Coeffs c;
            c.g = T(1.4142135623730951) * lane.g[s];
            c.h = T(0.5) * c.g;
            c.i4 = T(1) / (T(1) + c.g);
            c.G4 = c.h * c.i4;
            c.i3 = T(1) / (T(1) + c.g - c.h * c.G4);
            c.G3 = c.h * c.i3;
            c.i2 = T(1) / (T(1) + c.g - c.h * c.G3);
            c.G2 = c.h * c.i2;
            c.i1 = T(1) / (T(1) + c.g - c.g * c.G2);
            c.G1 = c.g * c.i1;
            c.k = T(17.5) * lane.q[s];   // the loop oscillates from k = 17
            c.invDen = T(1) / (T(1) + c.k * c.G4 * c.G3 * c.G2 * c.G1);
            // The loop takes 1 / (1 + k) of the pass band; half of that loss (in dB) is given back.
            c.makeup = std::sqrt(T(1) + T(0.25) * c.k);
            const T drive = lane.drive[s];
            l = static_cast<double>(step(static_cast<T>(l), lane.state[0], c, drive));
            r = v.stereo ? static_cast<double>(step(static_cast<T>(r), lane.state[1], c, drive)) : l;
        }
    };

    /** Two one-pole stages with the difference of their outputs fed back to
     *  the input (a Sallen-Key loop): 12 dB per octave, a resonance that
     *  reaches self-oscillation at the cutoff (from about 0.96) and a bounded
     *  feedback. The loop is solved as if linear, which gives the signal
     *  that feeds back; bounded, it runs the two stages. */
    template <bool Highpass> struct K35Kernel
    {
        static T step(T x, std::array<T, 4>& z, T G, T k, T invDen, T drive) noexcept
        {
            const T s1 = (T(1) - G) * z[0];
            const T s2 = (T(1) - G) * z[1];
            const T first = (G * x - G * k * s2 + s1) * invDen;
            const T band = first - (G * first + s2);
            const T in = x + k * bounded(band, drive);
            const T y1 = G * in + s1;
            const T y2 = G * y1 + s2;
            z[0] = T(2) * y1 - z[0];
            z[1] = T(2) * y2 - z[1];
            if constexpr (Highpass) return in - T(2) * y1 + y2;
            else return y2;
        }

        static void run(Voice& v, Lane& lane, size_t s, double& l, double& r) noexcept
        {
            const T g = lane.g[s];
            const T G = g / (T(1) + g);
            const T k = T(2.08) * lane.q[s];   // the loop oscillates from k = 2
            const T invDen = T(1) / (T(1) - k * G * (T(1) - G));
            const T drive = lane.drive[s];
            l = static_cast<double>(step(static_cast<T>(l), lane.state[0], G, k, invDen, drive));
            r = v.stereo ? static_cast<double>(step(static_cast<T>(r), lane.state[1], G, k, invDen, drive)) : l;
        }
    };

    /** A two-pole state-variable filter whose output moves with filter.morph
     *  from the low-pass (0) through the notch (0.5) to the high-pass (1). */
    struct SemKernel
    {
        static double step(T x, detail::TptSvfState<T>& state, T a1, T a2, T a3, T k, T low, T high) noexcept
        {
            const auto o = detail::tptSvfStep(x, state, a1, a2, a3);
            return static_cast<double>(low * o.lowpass + high * (x - k * o.bandpass - o.lowpass));
        }

        static void run(Voice& v, const Lane& lane, size_t s, double& l, double& r) noexcept
        {
            const T g = lane.g[s];
            const T k = lane.q[s];
            const T a1 = T(1) / (T(1) + g * (g + k));
            const T a2 = g * a1;
            const T a3 = g * a2;
            const T m = lane.morph[s];
            const T low = std::min(T(1), T(2) * (T(1) - m));
            const T high = std::min(T(1), T(2) * m);
            l = step(static_cast<T>(l), v.svf[0], a1, a2, a3, k, low, high);
            r = v.stereo ? step(static_cast<T>(r), v.svf[1], a1, a2, a3, k, low, high) : l;
        }
    };

    /** The four weights of a cubic through four samples one apart, for a
     *  point @p mu of the way from the second to the third. */
    template <class V> static void cubicWeights(V mu, V& before, V& at, V& after, V& beyond) noexcept
    {
        before = -mu * (mu - V(1)) * (mu - V(2)) / V(6);
        at = (mu + V(1)) * (mu - V(1)) * (mu - V(2)) / V(2);
        after = -(mu + V(1)) * mu * (mu - V(2)) / V(2);
        beyond = (mu + V(1)) * mu * (mu - V(1)) / V(6);
    }

    /** A feedback comb whose delay is the period of the cutoff: the
     *  resonance is the feedback (up to 0.98), filter.morph damps the loop.
     *  The output is scaled so that noise keeps its power. combLane() runs
     *  it ahead of the per-sample filters, at engineRate_; the kernel hands
     *  its output on. */
    struct CombKernel
    {
        static void run(Voice& v, const Lane& lane, size_t s, double& l, double& r) noexcept
        {
            l = lane.combL[s];
            r = v.stereo ? lane.combR[s] : l;
        }
    };

    /** One channel of the comb over the lane's samples [c0, c0 + m), each
     *  of them @p f samples of @p x at engineRate_, in place. The line's
     *  write position starts at @p w; the one it reaches is returned. */
    static int combRun(Voice& v, const Lane& lane, int ch, T* x, int c0, int m, int f, int w) noexcept
    {
        const int mask = static_cast<int>(v.combLine[0].size()) - 1;
        T* line = v.combLine[static_cast<size_t>(ch)].data();
        T lp = v.combLp[static_cast<size_t>(ch)];
        for (int j = 0; j < m; ++j)
        {
            const auto s = static_cast<size_t>(c0 + j);
            const T feedback = T(0.98) * lane.q[s];
            const T open = lane.morph[s];
            const int i = std::clamp(static_cast<int>(lane.aux[s]), 2, mask - 4);
            const T mu = std::clamp(lane.aux[s] - static_cast<T>(i), T(0), T(1));
            T before, at, after, beyond;
            cubicWeights(mu, before, at, after, beyond);
            const T scale = std::sqrt(T(1) - feedback * feedback);
            for (int k = 0; k < f; ++k)
            {
                T& io = x[j * f + k];
                const T read = before * line[(w - i + 1) & mask] + at * line[(w - i) & mask]
                             + after * line[(w - i - 1) & mask] + beyond * line[(w - i - 2) & mask];
                lp += open * (read - lp);
                const T y = io + feedback * lp;
                line[w] = y;
                io = y * scale;
                w = (w + 1) & mask;
            }
        }
        v.combLp[static_cast<size_t>(ch)] = lp;
        return w;
    }

    /** The comb over a gathered lane, before its filters run sample by
     *  sample: at engineRate_, the lane's sources go up to it through the
     *  voice's combTrip, round the loop and back down (at the 4x internal
     *  rate, in place). Per-sample values hold for the samples between. */
    void combLane(Lane& lane) noexcept
    {
        Voice& v = *lane.voice;
        const int count = lane.count;
        const int channels = v.stereo ? 2 : 1;
        if (static_cast<int>(v.combLine[0].size()) < 64)
        {
            for (int j = 0; j < count; ++j)
            {
                lane.combL[static_cast<size_t>(j)] = lane.l[static_cast<size_t>(j)];
                lane.combR[static_cast<size_t>(j)] = lane.r[static_cast<size_t>(j)];
            }
            return;
        }
        const int f = engineFactor_;
        for (int c0 = 0; c0 < count; c0 += kSourceBlock)
        {
            const int m = std::min(kSourceBlock, count - c0);
            std::array<T, kSourceBlock> inL, inR;   // the first m entries are written
            for (int j = 0; j < m; ++j)
            {
                inL[static_cast<size_t>(j)] = static_cast<T>(lane.l[static_cast<size_t>(c0 + j)]);
                inR[static_cast<size_t>(j)] = static_cast<T>(lane.r[static_cast<size_t>(c0 + j)]);
            }
            T* io[2] = { inL.data(), inR.data() };
            const int w0 = v.combWrite;
            int w = w0;
            if (f == 1)
            {
                for (int ch = 0; ch < channels; ++ch) w = combRun(v, lane, ch, io[ch], c0, m, 1, w0);
            }
            else
            {
                auto& trip = v.combTrip[engineSlot()];
                const AudioBufferView<T> base(io, channels, m);
                const AudioBufferView<T> hi = trip.upsample(base);
                for (int ch = 0; ch < channels; ++ch) w = combRun(v, lane, ch, hi.getChannel(ch), c0, m, f, w0);
                trip.downsample(base);
            }
            v.combWrite = w;
            for (int j = 0; j < m; ++j)
            {
                const auto i = static_cast<size_t>(j);
                lane.combL[static_cast<size_t>(c0 + j)] = static_cast<double>(inL[i]);
                lane.combR[static_cast<size_t>(c0 + j)] = static_cast<double>(channels == 2 ? inR[i] : inL[i]);
            }
        }
        v.combDirty = true;
    }

    /** Three band-passes side by side on the formants of a vowel. The lane
     *  carries their integrator gains (g, aux, drive), the levels of the
     *  second and third (morph, aux2) and 1 / Q (q). */
    struct FormantKernel
    {
        static void run(Voice& v, const Lane& lane, size_t s, double& l, double& r) noexcept
        {
            constexpr T kMakeup = T(3);   // three narrow bands pass little of a wide source
            const T k = lane.q[s];
            const T g[3] = { lane.g[s], lane.aux[s], lane.drive[s] };
            const T level[3] = { kMakeup, kMakeup * lane.morph[s], kMakeup * lane.aux2[s] };
            const T inL = static_cast<T>(l);
            const T inR = static_cast<T>(r);
            T outL = T(0), outR = T(0);
            for (int b = 0; b < 3; ++b)
            {
                const T a1 = T(1) / (T(1) + g[b] * (g[b] + k));
                const T a2 = g[b] * a1;
                const T a3 = g[b] * a2;
                outL += level[b] * k * detail::tptSvfStep(inL, v.formant[0][static_cast<size_t>(b)], a1, a2, a3).bandpass;
                if (v.stereo)
                    outR += level[b] * k
                          * detail::tptSvfStep(inR, v.formant[1][static_cast<size_t>(b)], a1, a2, a3).bandpass;
            }
            l = static_cast<double>(outL);
            r = v.stereo ? static_cast<double>(outR) : l;
        }
    };

    /** A filter followed by the second one (a state-variable filter), or
     *  both side by side on the same input, their mean taken. */
    template <class First> struct TwoFilters
    {
        static double second(T x, detail::TptSvfState<T>& state, T a1, T a2, T a3, T k, Filter2Type type) noexcept
        {
            const auto o = detail::tptSvfStep(x, state, a1, a2, a3);
            const T high = x - k * o.bandpass - o.lowpass;
            switch (type)
            {
                case Filter2Type::Hp:    return static_cast<double>(high);
                case Filter2Type::Bp:    return static_cast<double>(k * o.bandpass);
                case Filter2Type::Notch: return static_cast<double>(o.lowpass + high);
                case Filter2Type::Off:
                case Filter2Type::Lp:    break;
            }
            return static_cast<double>(o.lowpass);
        }

        static void run(Voice& v, Lane& lane, size_t s, double& l, double& r) noexcept
        {
            const double inL = l;
            const double inR = r;
            First::run(v, lane, s, l, r);
            const T g = lane.g2[s];
            const T k = lane.k2[s];
            const T a1 = T(1) / (T(1) + g * (g + k));
            const T a2 = g * a1;
            const T a3 = g * a2;
            if (lane.parallel)
            {
                l = 0.5 * (l + second(static_cast<T>(inL), v.svf2[0], a1, a2, a3, k, lane.second));
                r = v.stereo ? 0.5 * (r + second(static_cast<T>(inR), v.svf2[1], a1, a2, a3, k, lane.second)) : l;
            }
            else
            {
                l = second(static_cast<T>(l), v.svf2[0], a1, a2, a3, k, lane.second);
                r = v.stereo ? second(static_cast<T>(r), v.svf2[1], a1, a2, a3, k, lane.second) : l;
            }
        }
    };

    /// Most samples renderSources() is asked for at once: one control period
    /// at the highest oversampling factor (gather() never passes more).
    static constexpr int kSourceBlock = kControlPeriod * 4;

    void renderSources(Voice& v, double* L, double* R, int m) noexcept
    {
        const int pos0 = v.tickPos;
        switch (v.engine)
        {
            case Engine::Analog:
                if (v.oscFm.live() || v.ring.live() || v.throughZero) renderAnalogCoupled(v, L, R, m, pos0);
                else renderAnalog(v, L, R, m, pos0);
                break;
            case Engine::Wavetable:
                if (v.oscFm.live() || v.ring.live()
                    || static_cast<WarpMode>(ip(Param::Wt1Warp)) != WarpMode::Off
                    || static_cast<WarpMode>(ip(Param::Wt2Warp)) != WarpMode::Off)
                    renderWavetableWarped(v, L, R, m, pos0);
                else
                    renderWavetable(v, L, R, m, pos0);
                break;
            case Engine::Fm:
            case Engine::Fm6:
            case Engine::String:    renderEngine(v, L, R, m, pos0); break;
            case Engine::Modal:
            case Engine::Additive:
            {
                // Both engines have one centred source. Accumulate in
                // the cleared left lane before adding the other layers.
                if (v.engine == Engine::Modal) renderModal(v, L, m);
                else renderAdditive(v, L, m);
                const double gain = v.uni[0].gainL;
                for (int j = 0; j < m; ++j)
                    L[j] = R[j] = 0.0 + L[j] * gain;
                break;
            }
            case Engine::Granular:  renderGranular(v, L, R, m, pos0); break;
        }

        // Sample source (every engine but the granular one, whose grains
        // read the sample). Its readers keep moving while the level is zero,
        // so the sample stays in time if it comes back.
        if (v.zone != nullptr && v.engine != Engine::Granular)
        {
            const bool audible = v.sampleLevel.live();
            const bool zoneStereo = v.zone->channels > 1;
            for (int u = 0; u < v.unison; ++u)
            {
                auto& uv = v.uni[static_cast<size_t>(u)];
                for (int j = 0; j < m && uv.readerOn; ++j)
                {
                    double a0 = 0.0, a1 = 0.0;
                    const auto frame = uv.reader.next(uv.sampleRatio.at(pos0 + j), 2, weights_.data(), a0, a1);
                    if (frame == Reader::Frame::Ended) { uv.readerOn = false; break; }
                    if (audible)
                    {
                        const double level = v.sampleLevel.at(pos0 + j);
                        L[j] += a0 * v.zoneGainL * level * uv.gainL;
                        R[j] += (zoneStereo ? a1 : a0) * v.zoneGainR * level * uv.gainR;
                    }
                    if (frame == Reader::Frame::Last) uv.readerOn = false;
                }
            }
        }

        // Sub-oscillator and noise, centred. A steady pitch is rendered as a
        // block (the same samples as one by one, see Oscillator::processBlock).
        if (v.subLevel.live())
        {
            std::array<T, kSourceBlock> wave;   // the first m entries are written
            if (v.subFreq.step == 0.0)
            {
                v.sub.processBlock(wave.data(), static_cast<size_t>(m));
            }
            else
            {
                // A moving pitch: each sample's frequency, as setFrequency()
                // would take it before each sample.
                std::array<T, kSourceBlock> hz;
                for (int j = 0; j < m; ++j) hz[static_cast<size_t>(j)] = static_cast<T>(v.subFreq.at(pos0 + j));
                v.sub.processBlock(wave.data(), static_cast<size_t>(m), hz.data());
            }
            for (int j = 0; j < m; ++j)
            {
                const double s = static_cast<double>(wave[static_cast<size_t>(j)]) * v.subLevel.at(pos0 + j);
                L[j] += s;
                R[j] += s;
            }
        }
        if (v.noiseLevel.live())
            for (int j = 0; j < m; ++j)
            {
                uint32_t x = v.noise;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                v.noise = x;
                const double s = (static_cast<double>(x) * (2.0 / 4294967296.0) - 1.0)
                               * noiseScale_ * v.noiseLevel.at(pos0 + j);
                L[j] += s;
                R[j] += s;
            }
    }

    /** The engine that runs at engineRate_, @p F (engineFactor_) samples
     *  for each of the voice's @p m. */
    template <int F>
    void renderEngineAt(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        if (v.engine == Engine::Fm || v.engine == Engine::Fm6)
            renderFmBlock<F>(v, L, R, m, pos0);
        else
            renderString<F>(v, L, R, m, pos0);
    }

    /** The FM engines and the string, at engineRate_: engineFactor_ samples
     *  for each of the voice's, brought down by its engineDown (fm.rate
     *  High: renderEngineHigh()). */
    void renderEngine(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        if (engineFactor_ == 1 && !v.fmHigh)
            renderEngineAt<1>(v, L, R, m, pos0);
        else
            renderEngineAbove(v, L, R, m, pos0);
    }

    /** renderEngine() above the voice's rate. A function of its own: its
     *  buffers stay out of the frame of the path at the voice's rate. */
    DSPARK_NOINLINE void renderEngineAbove(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        if (v.fmHigh)
        {
            renderEngineHigh(v, L, R, m, pos0);
            return;
        }
        const int f = engineFactor_;
        // A single centred source can write straight into the
        // decimator, with the same gain and rounding as the mix.
        if (v.unison == 1 && !v.stereo)
        {
            auto& down = v.engineDown[engineSlot()];
            T* dst = down.monoBuffer();
            if (v.engine == Engine::String)
            {
                if (f == 2) renderString<2, true>(v, nullptr, nullptr, m, pos0, dst);
                else renderString<4, true>(v, nullptr, nullptr, m, pos0, dst);
            }
            else
            {
                if (f == 2) renderFmBlock<2, true>(v, nullptr, nullptr, m, pos0, dst);
                else renderFmBlock<4, true>(v, nullptr, nullptr, m, pos0, dst);
            }
            std::array<T, kSourceBlock> out;
            down.monoDown(out.data(), m);
            for (int i = 0; i < m; ++i)
            {
                L[i] += static_cast<double>(out[static_cast<size_t>(i)]);
                R[i] += static_cast<double>(out[static_cast<size_t>(i)]);
            }
            return;
        }
        // m * f is at most one control period at 4x: kSourceBlock.
        const int n = m * f;
        std::array<double, kSourceBlock> hiL, hiR;   // the first n entries are written
        std::fill_n(hiL.data(), n, 0.0);
        std::fill_n(hiR.data(), n, 0.0);
        if (f == 2) renderEngineAt<2>(v, hiL.data(), hiR.data(), m, pos0);
        else renderEngineAt<4>(v, hiL.data(), hiR.data(), m, pos0);
        addDecimated(v.engineDown[engineSlot()], v.stereo, hiL.data(), hiR.data(), L, R, m, f);
    }

    /** fm.rate High: the FM engines at highRate_, kHighFactor samples for
     *  each at engineRate_ (renderFmHigh(), which brings them down by
     *  kHighPre), brought down to engineRate_ by the voice's engineHigh and
     *  on to the voice's rate by its engineDown. */
    DSPARK_NOINLINE void renderEngineHigh(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        const int f = engineFactor_;
        // m * f is at most one control period at 4x: kSourceBlock.
        const int n = m * f;
        if (v.unison == 1 && !v.stereo)
        {
            auto& high = v.engineHigh[highSlot()];
            renderFmHigh<true>(v, nullptr, nullptr, m, pos0, high.monoBuffer());
            std::array<T, kSourceBlock> mono;
            if (f == 1)
                high.monoDown(mono.data(), m);
            else
            {
                auto& down = v.engineDown[engineSlot()];
                high.monoDown(down.monoBuffer(), n);
                down.monoDown(mono.data(), m);
            }
            for (int j = 0; j < m; ++j)
            {
                L[j] += static_cast<double>(mono[static_cast<size_t>(j)]);
                R[j] += static_cast<double>(mono[static_cast<size_t>(j)]);
            }
            return;
        }
        double* hiL = high_[0].data();
        double* hiR = high_[1].data();
        std::fill_n(hiL, n * kHighStage, 0.0);
        std::fill_n(hiR, n * kHighStage, 0.0);
        renderFmHigh(v, hiL, hiR, m, pos0);
        auto& high = v.engineHigh[highSlot()];
        if (f == 1)
        {
            addDecimated(high, v.stereo, hiL, hiR, L, R, m, kHighStage);
            return;
        }
        std::array<double, kSourceBlock> midL, midR;   // the first n entries are written
        std::fill_n(midL.data(), n, 0.0);
        std::fill_n(midR.data(), n, 0.0);
        addDecimated(high, v.stereo, hiL, hiR, midL.data(), midR.data(), n, kHighStage);
        addDecimated(v.engineDown[engineSlot()], v.stereo, midL.data(), midR.data(), L, R, m, f);
    }

    /** First stage of FM High, down by eight. Six moving averages place
     *  zeros of order six at each image centre. A symmetric correction
     *  with taps four samples apart cancels their passband droop through
     *  degree six in frequency, preserving those zeros. */
    static constexpr std::array<double, kHighTapsRead> highTaps() noexcept
    {
        std::array<double, kHighTapsRead> w {};
        w[0] = 1.0;
        int length = 1;
        for (int o = 0; o < kHighOrder; ++o)
        {
            std::array<double, kHighTapsRead> next {};
            for (int i = 0; i < length; ++i)
                for (int b = 0; b < kHighPre; ++b) next[static_cast<size_t>(i + b)] += w[static_cast<size_t>(i)];
            length += kHighPre - 1;
            w = next;
        }
        double scale = 1.0;
        for (int o = 0; o < kHighOrder; ++o) scale *= static_cast<double>(kHighPre);
        for (auto& x : w) x /= scale;
        // Put z = 4 sin^2(2 w), w in radians per high-rate sample.
        // For one box the reciprocal response is
        //   (4 sin(w/2) / sin(2w)) / cos(2w).
        // Expand each factor through z^3 and raise to the number of boxes.
        constexpr int step = kHighPre / 2;
        constexpr double h = 1.0 / (step * step);
        constexpr double a = (1.0 - h) / 24.0;
        constexpr double b = a * (9.0 - h) / 80.0;
        constexpr double c = b * (25.0 - h) / 168.0;
        constexpr double a1 = a + 0.125;
        constexpr double b1 = b + a * 0.125 + 3.0 / 128.0;
        constexpr double c1 = c + b * 0.125 + a * 3.0 / 128.0 + 5.0 / 1024.0;
        constexpr double p = kHighOrder;
        constexpr double u = p * a1;
        constexpr double v = p * b1 + 0.5 * p * (p - 1) * a1 * a1;
        constexpr double r = p * c1 + p * (p - 1) * a1 * (b1 + (p - 2) * a1 * a1 / 6.0);
        // z is a centred second difference with weights -1, 2, -1.
        std::array<double, kHighTapsRead> made {};
        for (int i = 0; i < length; ++i)
        {
            const double x = w[static_cast<size_t>(i)];
            for (int j : { 0, 6 }) made[static_cast<size_t>(i + j * step)] -= r * x;
            for (int j : { 1, 5 }) made[static_cast<size_t>(i + j * step)] += (v + 6 * r) * x;
            for (int j : { 2, 4 }) made[static_cast<size_t>(i + j * step)] -= (u + 4 * v + 15 * r) * x;
            made[static_cast<size_t>(i + 3 * step)] += (1.0 + 2 * u + 6 * v + 20 * r) * x;
        }
        w = made;
        return w;
    }

    /** The four-operator engine's arrangements as the kernel reads them: bit
     *  n of modulators[k] when operator n + 1 modulates operator k + 1, the
     *  carriers, and the gain of their sum. Operator 4 feeds back to itself. */
    struct Algorithm4
    {
        uint8_t modulators[4];
        uint8_t carriers;
        double gain;
    };
    static constexpr Algorithm4 kAlgorithms4[8] = {
        { { 2, 4, 8, 0 }, 1, 1.0 },  { { 2, 12, 0, 0 }, 1, 1.0 },      { { 10, 4, 0, 0 }, 1, 1.0 },
        { { 6, 0, 8, 0 }, 1, 1.0 },  { { 2, 0, 8, 0 }, 5, 0.5 },       { { 8, 8, 8, 0 }, 7, 1.0 / 3.0 },
        { { 0, 0, 8, 0 }, 7, 1.0 / 3.0 }, { { 0, 0, 0, 0 }, 15, 0.25 } };

    // Choose the phase loops by the cost of the whole instrument. On
    // native AVX2 with GCC the larger wavetable loop changed inlining
    // in the grain reader, making a granular voice more expensive.
#if (defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)) || \
    ((defined(__x86_64__) || defined(_M_X64)) && !defined(__AVX2__))
    static constexpr bool kFixedWaveStep = true;
#else
    static constexpr bool kFixedWaveStep = false;
#endif
#if defined(__APPLE__) && defined(__aarch64__)
    static constexpr bool kCarryFmPhases = true;
#else
    static constexpr bool kCarryFmPhases = kFixedWaveStep;
#endif

    // Mean of sin(a + b sin(t)) over a turn of t is sin(a) J0(b).
    // Tabulate the power series on the ordinary range and use the first
    // terms of the large-argument expansion for high key scaling.
    [[nodiscard]] static double fmMean(double b) noexcept
    {
        static constexpr auto table = [] {
            std::array<double, 257> a {};
            for (size_t i = 0; i < a.size(); ++i)
            {
                const double x = static_cast<double>(i) / 32.0;
                double term = 1.0, sum = 1.0;
                for (int j = 1; j <= 32; ++j)
                {
                    term *= -x * x / static_cast<double>(j * j);
                    sum += term;
                }
                a[i] = sum;
            }
            return a;
        }();
        if (b >= 16.0)
        {
            const double x = b - 0.25 * pi<double>;
            const double r = 0.125 / b;
            return std::sqrt(2.0 / (pi<double> * b)) * ((1.0 - 4.5 * r * r) * std::cos(x) + r * std::sin(x));
        }
        const double at = b * 16.0;
        const auto i = static_cast<size_t>(at);
        return table[i] + (at - static_cast<double>(i)) * (table[i + 1] - table[i]);
    }


    /** fm.rate High: the voice's FM engine at highRate_, kHighFactor samples
     *  for each of engineFactor_ samples at engineRate_ for each of the
     *  voice's @p m, brought down by kHighPre into @p hiL and @p hiR
     *  (kHighStage samples for each at engineRate_).
     *
     *  A stretch of kHighFactor samples is one sample at engineRate_: the
     *  levels, pitches and feedback depth hold across it, and the feedback,
     *  which reaches back kHighFactor samples and more, comes from earlier
     *  stretches alone. So the kernel (detail::fmStretch()) takes a whole
     *  stretch at once, the lanes of its vectors along the time. */
    template <bool Direct = false>
    DSPARK_NOINLINE void renderFmHigh(Voice& v, double* hiL, double* hiR, int m, int pos0, T* dst = nullptr) noexcept
    {
        constexpr int K = kHighFactor;
        constexpr int kHeld = HighState::kHeld;
        static constexpr auto taps = highTaps();
        // An operator at full level and envelope deviates its target's phase
        // by up to 4 pi radians (as at the standard rate).
        constexpr double kIndex = 4.0 * pi<double>;
        constexpr int kRow = simd::kFmFeedbackRow;

        detail::FmStretch s;
        int from = 0;
        double gain = 1.0;
        if (v.engine == Engine::Fm)
        {
            const Algorithm4& a = kAlgorithms4[static_cast<size_t>(std::clamp(ip(Param::FmAlgorithm), 0, 7))];
            s.ops = 4;
            for (int k = 0; k < 4; ++k) s.modulators[k] = a.modulators[k];
            s.modulators[3] = static_cast<unsigned char>(s.modulators[3] | (1u << kRow));
            s.carriers = a.carriers;
            gain = a.gain;
            from = 3;
        }
        else
        {
            const Algorithm6& a = kAlgorithms6[static_cast<size_t>(std::clamp(ip(Param::Fm6Algorithm), 0, 31))];
            s.ops = kNumOperators;
            for (int k = 0; k < kNumOperators; ++k) s.modulators[k] = a.modulators[k];
            const int to = a.feedbackTo - 1;
            s.modulators[to] = static_cast<unsigned char>(s.modulators[to] | (1u << kRow));
            s.carriers = a.carriers;
            int voiced = 0;
            for (int k = 0; k < kNumOperators; ++k) voiced += (a.carriers >> k) & 1;
            gain = 1.0 / static_cast<double>(std::max(voiced, 1));
            from = a.feedbackFrom - 1;
        }
        // In turns: two.
        s.index = kIndex / twoPi<double>;
        s.count = K;
        const int ops = s.ops;
        for (int k = 0; k < ops; ++k)
            if (v.opLevel[static_cast<size_t>(k)].live()) s.live = static_cast<unsigned char>(s.live | (1u << k));

        // End of a single-modulator chain. A middle operator with two
        // inputs needs a different phase estimate.
        for (int k = 0; k < ops; ++k)
        {
            if (((s.live & s.carriers) >> k & 1u) == 0) continue;
            for (int a = k + 1; a < ops; ++a)
            {
                if (s.modulators[k] != (1u << a)) continue;
                for (int b = a + 1; b < ops; ++b)
                    if (s.modulators[a] == (1u << b) && ((s.live >> b) & 1u) && ((s.live >> a) & 1u))
                        s.paths[s.pathCount++] = { k, a, b };
            }
        }

        // Operator amplitudes (level times envelope), shared by the unison copies.
        std::array<std::array<double, kSourceBlock>, kNumOperators> amp {};
        for (int j = 0; j < m; ++j)
            for (int k = 0; k < ops; ++k)
                amp[static_cast<size_t>(k)][static_cast<size_t>(j)] =
                    v.opLevel[static_cast<size_t>(k)].at(pos0 + j) * v.opEnv[static_cast<size_t>(k)].getNextValue();

        // The operators' rows and the feedback's (kRow), then the sum heard
        // from kLead on, after the samples the filter down reads again
        // and before the few it reads past the stretch (zeros, times a zero).
        constexpr int kLead = (kHeld + 7) / 8 * 8;
        alignas(64) std::array<double, (kRow + 1) * K> rows {};
        alignas(64) std::array<double, kLead + K + 8> heard {};
        std::array<double, kHighStage> down {};
        double* const stretch = heard.data() + kLead;
        for (int u = 0; u < v.unison; ++u)
        {
            auto& uv = v.uni[static_cast<size_t>(u)];
            HighState& hs = v.highState[static_cast<size_t>(u)];
            std::copy(hs.heard.begin(), hs.heard.begin() + kHeld, stretch - kHeld);
            // Carry the phases between stretches in the kernel input.
            if constexpr (kCarryFmPhases)
                for (int k = 0; k < ops; ++k) s.phase[k] = uv.opPhase[static_cast<size_t>(k)];
            const double gainL = uv.gainL * gain, gainR = uv.gainR * gain;
            for (int j = 0; j < m; ++j)
            {
                const int pos = pos0 + j;
                for (int k = 0; k < ops; ++k)
                {
                    s.amp[k] = amp[static_cast<size_t>(k)][static_cast<size_t>(j)];
                    s.step[k] = uv.opFreq[static_cast<size_t>(k)].at(pos) / highRate_;
                }
                // The feedback in units of a modulator's output, so that the
                // kernel scales it by the index with the rest.
                s.depth = v.feedback.at(pos) * pi<double> / (kIndex * static_cast<double>(K));
                for (int i = 0; i < s.pathCount; ++i)
                {
                    auto& p = s.paths[i];
                    const double index = kIndex * std::abs(s.amp[p.middle]);
                    if (index != p.index)
                    {
                        p.index = index;
                        p.mean = fmMean(index);
                    }
                }
                for (int c = 0; c < engineFactor_; ++c)
                {
                    // Sample i's window: the last stretch but one from i on and
                    // the last up to i, including both endpoints.
                    double* const older = hs.fed.data() + hs.older * K;
                    s.before = older;
                    s.last = hs.fed.data() + (1 - hs.older) * K;
                    if constexpr (!kCarryFmPhases)
                        for (int k = 0; k < ops; ++k) s.phase[k] = uv.opPhase[static_cast<size_t>(k)];
                    detail::fmStretch(s, rows.data(), stretch);
                    for (int k = 0; k < ops; ++k)
                    {
                        double& ph = kCarryFmPhases ? s.phase[k] : uv.opPhase[static_cast<size_t>(k)];
                        ph += static_cast<double>(K) * s.step[k];
                        ph -= std::floor(ph);
                    }
                    // This stretch's source outputs take the older's place.
                    std::copy_n(rows.data() + from * K, K, older);
                    hs.older = 1 - hs.older;
                    // Down by kHighPre: kHighStage samples at the rate of the
                    // elliptic decimators.
                    detail::fmDecimate(stretch - kHeld, taps.data(), kHighTapsRead, kHighPre, kHighStage, down.data());
                    const int at = (j * engineFactor_ + c) * kHighStage;
                    for (int q = 0; q < kHighStage; ++q)
                    {
                        if constexpr (Direct)
                            dst[at + q] = static_cast<T>(down[static_cast<size_t>(q)] * gainL);
                        else
                        {
                            hiL[at + q] += down[static_cast<size_t>(q)] * gainL;
                            hiR[at + q] += down[static_cast<size_t>(q)] * gainR;
                        }
                    }
                    std::copy(stretch + K - kHeld, stretch + K, stretch - kHeld);
                }
            }
            if constexpr (kCarryFmPhases)
                for (int k = 0; k < ops; ++k) uv.opPhase[static_cast<size_t>(k)] = s.phase[k];
            std::copy(stretch - kHeld, stretch, hs.heard.begin());
        }
    }

    /** Brings @p f times @p m samples of a voice down through @p down and
     *  adds them to @p L and @p R. */
    static void addDecimated(Oversampling<T, 2>& down, bool stereo, const double* hiL, const double* hiR, double* L,
                             double* R, int m, int f) noexcept
    {
        const int n = m * f;
        const int channels = stereo ? 2 : 1;
        const AudioBufferView<T> hi = down.getHighRateBlock(m);
        for (int i = 0; i < n; ++i) hi.getChannel(0)[i] = static_cast<T>(hiL[i]);
        if (channels == 2)
            for (int i = 0; i < n; ++i) hi.getChannel(1)[i] = static_cast<T>(hiR[i]);
        std::array<T, kSourceBlock> outL, outR;   // the first m entries are written
        T* out[2] = { outL.data(), outR.data() };
        down.downsample(AudioBufferView<T>(out, channels, m));
        // A voice that is not stereo has the same samples on both sides.
        const T* right = channels == 2 ? outR.data() : outL.data();
        for (int j = 0; j < m; ++j)
        {
            L[j] += static_cast<double>(outL[static_cast<size_t>(j)]);
            R[j] += static_cast<double>(right[j]);
        }
    }

    void renderAnalog(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        for (int k = 0; k < 3; ++k)
        {
            const auto& lv = v.oscLevel[static_cast<size_t>(k)];
            if (!lv.live()) continue;
            const auto& pw = v.pulseWidth[static_cast<size_t>(k)];
            const bool sync = ip(oscParam(k, 6)) != 0;
            const bool pulse = static_cast<OscWave>(ip(oscParam(k, 0))) == OscWave::Pulse;
            for (int u = 0; u < v.unison; ++u)
            {
                auto& uv = v.uni[static_cast<size_t>(u)];
                auto& o = uv.osc[static_cast<size_t>(k)];
                const auto& fr = uv.freq[static_cast<size_t>(k)];
                const auto& ms = uv.master[static_cast<size_t>(k)];
                const bool moving = fr.step != 0.0 || ms.step != 0.0;
                if (!(pulse && pw.step != 0.0) && !(moving && sync))
                {
                    // Steady width and no sync: the oscillator renders the
                    // block, the same samples as one by one (a moving pitch
                    // with each sample's frequency, as setFrequency() would
                    // take it before each sample).
                    std::array<T, kSourceBlock> wave;   // the first m entries are written
                    if (moving)
                    {
                        std::array<T, kSourceBlock> hz;
                        for (int j = 0; j < m; ++j) hz[static_cast<size_t>(j)] = static_cast<T>(fr.at(pos0 + j));
                        o.processBlock(wave.data(), static_cast<size_t>(m), hz.data());
                    }
                    else
                    {
                        o.processBlock(wave.data(), static_cast<size_t>(m));
                    }
                    for (int j = 0; j < m; ++j)
                    {
                        const double s = static_cast<double>(wave[static_cast<size_t>(j)]) * lv.at(pos0 + j);
                        L[j] += s * uv.gainL;
                        R[j] += s * uv.gainR;
                    }
                    continue;
                }
                for (int j = 0; j < m; ++j)
                {
                    const int pos = pos0 + j;
                    if (moving)
                    {
                        if (sync)
                        {
                            const double mh = ms.at(pos);
                            o.setFrequency(static_cast<T>(mh));
                            o.setSyncRatio(static_cast<T>(mh > 0.0 ? fr.at(pos) / mh : 0.0));
                        }
                        else
                        {
                            o.setFrequency(static_cast<T>(fr.at(pos)));
                        }
                    }
                    if (pulse && pw.step != 0.0) o.setPulseWidth(static_cast<T>(pw.at(pos)));
                    const double s = static_cast<double>(o.getNextSample()) * lv.at(pos);
                    L[j] += s * uv.gainL;
                    R[j] += s * uv.gainR;
                }
            }
        }
    }

    void renderWavetable(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        for (int k = 0; k < 2; ++k)
        {
            const auto& lv = v.wtLevel[static_cast<size_t>(k)];
            if (!lv.live()) continue;
            const WavetableBank& bank = bankFor(v, k);
            const double frames = static_cast<double>(std::max(bank.getNumFrames() - 1, 0));
            const auto& wp = v.wtPosition[static_cast<size_t>(k)];
            // The bank reads a block per unison copy: the phases are
            // accumulated first (the same recursion as a per-sample loop),
            // then interpolated together, which the bank vectorises.
            constexpr int kWaveChunk = kControlPeriod * 4;
            for (int c0 = 0; c0 < m; c0 += kWaveChunk)
            {
                const int mc = std::min(kWaveChunk, m - c0);
                const bool morphing = wp.step != 0.0;
                std::array<double, kWaveChunk> positions;   // written below when morphing
                if (morphing)
                    for (int j = 0; j < mc; ++j)
                        positions[static_cast<size_t>(j)] = wp.at(pos0 + c0 + j) * frames;
                const double still = wp.at(pos0 + c0) * frames;
                for (int u = 0; u < v.unison; ++u)
                {
                    auto& uv = v.uni[static_cast<size_t>(u)];
                    const auto& fr = uv.freq[static_cast<size_t>(k)];
                    double& phase = uv.wtPhase[static_cast<size_t>(k)];
                    const auto mip = uv.mip[static_cast<size_t>(k)];
                    std::array<double, kWaveChunk> phases;   // the first mc entries are written
                    std::array<T, kWaveChunk> wave;
                    if (kFixedWaveStep && fr.step == 0.0)
                    {
                        const double inc = fr.start / internalRate_;
                        for (int j = 0; j < mc; ++j)
                        {
                            phases[static_cast<size_t>(j)] = phase;
                            phase += inc;
                            if (phase >= 1.0) phase -= 1.0;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < mc; ++j)
                        {
                            phases[static_cast<size_t>(j)] = phase;
                            phase += fr.at(pos0 + c0 + j) / internalRate_;
                            if (phase >= 1.0) phase -= 1.0;
                        }
                    }
                    if (morphing)
                        bank.readBlock<T>(phases.data(), positions.data(), mip, wave.data(), mc);
                    else
                        bank.readBlock<T>(phases.data(), still, mip, wave.data(), mc);
                    for (int j = 0; j < mc; ++j)
                    {
                        const double s = static_cast<double>(wave[static_cast<size_t>(j)]) * lv.at(pos0 + c0 + j);
                        L[c0 + j] += s * uv.gainL;
                        R[c0 + j] += s * uv.gainR;
                    }
                }
            }
        }
    }

    /** The FM engines at engineRate_ (fm.rate Standard; High:
     *  renderFmHigh()): @p F samples for each of the voice's @p m, the
     *  operators' levels and envelopes and the feedback's depth held across
     *  the F, through the kernel of detail/FmKernels.inl (detail::fmRun()).
     *
     *  Operator k's phase step at position p of the control period is its
     *  pitch there over engineRate_, step + p slope, each rounded to the grid
     *  of 2^-44 turns (1.1e-8 Hz at 192 kHz). Its phase at sample t of the
     *  block is then phase + t step + (t pos0 + G(t)) slope, with G(t) the sum
     *  of floor(i / F) for i below t: every term lies on that grid, so the sum
     *  is exact and a sample's phase the same in any block. */
    template <int F, bool Direct = false>
    void renderFmBlock(Voice& v, double* L, double* R, int m, int pos0, T* dst = nullptr) noexcept
    {
        static_assert(loopsAreClosed(), "an arrangement's feedback loop is not one the kernel runs");
        constexpr int kRow = detail::kFmRunLength;
        detail::FmRun s;
        if (v.engine == Engine::Fm)
        {
            const Algorithm4& a = kAlgorithms4[static_cast<size_t>(std::clamp(ip(Param::FmAlgorithm), 0, 7))];
            s.ops = 4;
            for (int k = 0; k < 4; ++k) s.modulators[k] = a.modulators[k];
            s.carriers = a.carriers;
            s.gain = a.gain;
            s.from = s.to = 3;
        }
        else
        {
            const Algorithm6& a = kAlgorithms6[static_cast<size_t>(std::clamp(ip(Param::Fm6Algorithm), 0, 31))];
            s.ops = kNumOperators;
            for (int k = 0; k < kNumOperators; ++k) s.modulators[k] = a.modulators[k];
            s.carriers = a.carriers;
            int heard = 0;
            for (int k = 0; k < kNumOperators; ++k) heard += (a.carriers >> k) & 1;
            s.gain = 1.0 / static_cast<double>(std::max(heard, 1));
            s.from = a.feedbackFrom - 1;
            s.to = a.feedbackTo - 1;
        }
        // An operator at full level and envelope moves its target's phase by
        // up to 4 pi radians: two turns.
        s.index = 2.0;
        const int ops = s.ops;
        const int n = m * F;
        const int padded = (n + 3) & ~3;
        s.count = n;
        // Operators at the same fixed pitch and phase share their phase
        // reduction. Check the envelopes of silent operators too, since
        // their next audible block must see the right envelope state.
        if constexpr (Direct)
        {
            auto& uv = v.uni[0];
            bool held = v.feedback.step == 0.0 && s.to == s.from;
            double level[6] {};
            unsigned mask = 0;
            for (int k = 0; k < ops; ++k)
            {
                const auto ki = static_cast<size_t>(k);
                const auto& fr = uv.opFreq[ki];
                held &= v.opEnv[ki].isAtSustain() && v.opLevel[ki].step == 0.0 && fr.step == 0.0
                        && fr.start == uv.opFreq[0].start && uv.opPhase[ki] == uv.opPhase[0];
                if (v.opLevel[ki].live()) mask |= 1u << k;
                level[k] = v.opLevel[ki].start * v.opEnv[ki].getCurrentValue();
            }
            const bool pair = mask == 3 && (s.carriers & 3u) == 1 && (s.modulators[0] & 2u) != 0 && s.from >= 2;
            const bool stacks = mask == 63 && s.from == 5 && s.carriers == 5 && s.modulators[0] == 2
                             && s.modulators[1] == 0 && s.modulators[2] == 8 && s.modulators[3] == 16
                             && s.modulators[4] == 32 && v.feedback.live() && level[5] <= 1.0 && level[5] >= 0.0
                             && std::abs(uv.fb1) <= 1.0 && std::abs(uv.fb2) <= 1.0;
            if (held && (pair || stacks))
            {
                const double amount = v.feedback.start * 0.25;
                s.depth = &amount;
                s.amp = level;
                s.live = static_cast<unsigned char>(mask);
                s.phase[0] = onGrid(uv.opPhase[0]);
                s.step[0] = onGrid(uv.opFreq[0].start / engineRate_);
                s.fb1 = uv.fb1;
                s.fb2 = uv.fb2;
                alignas(64) std::array<double, kRow> out;
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
                const std::span<T> line(v.stringLine);
                if (pair) v.fmPeriod.template run<false>(s, line, out.data(), pos0);
                else if (s.step[0] <= 1.0 / 640)
                    v.fmPeriod.template run<true>(s, line, out.data(), pos0);
                else v.fmPeriod.template run<true, true>(s, line, out.data(), pos0);
#else
                detail::fmRun(s, nullptr, out.data());
#endif
                uv.fb1 = s.fb1;
                uv.fb2 = s.fb2;
                const double ph = s.phase[0] + static_cast<double>(n) * s.step[0];
                std::fill_n(uv.opPhase.begin(), ops, ph - std::floor(ph));
                for (int t = 0; t < n; ++t)
                    dst[t] = static_cast<T>(0.0 + out[static_cast<size_t>(t)] * uv.gainL);
                return;
            }
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
            v.fmPeriod.step = 0.0;
#endif
        }

        // Operator amplitudes (level times envelope), shared by the unison
        // copies. Every envelope advances; a silent operator has no row. The
        // feedback's target's within [0, 1] (its key scaling may raise it
        // past 1) let the kernel's loop take its short form.
        alignas(64) std::array<std::array<double, kRow>, kNumOperators> amp;   // the live rows are written
        std::array<double, kRow> env;   // the first m entries are written
        double lowest = 0.0, highest = 0.0;
        for (int k = 0; k < ops; ++k)
        {
            const auto ki = static_cast<size_t>(k);
            const bool fixed = v.opEnv[ki].isAtSustain();
            if (!fixed) v.opEnv[ki].processBlock(env.data(), m);
            if (!v.opLevel[ki].live()) continue;
            s.live = static_cast<unsigned char>(s.live | (1u << k));
            double* row = amp[ki].data();
            if (fixed && v.opLevel[ki].step == 0.0)
            {
                const double a = v.opLevel[ki].start * v.opEnv[ki].getCurrentValue();
                std::fill_n(row, padded, a);
                if (k == s.to) lowest = highest = a;
                continue;
            }
            if (fixed) std::fill_n(env.data(), m, v.opEnv[ki].getCurrentValue());
            for (int j = 0; j < m; ++j)
            {
                const double a = v.opLevel[ki].at(pos0 + j) * env[static_cast<size_t>(j)];
                for (int e = 0; e < F; ++e) row[j * F + e] = a;
                if (k == s.to)
                {
                    lowest = std::min(lowest, a);
                    highest = std::max(highest, a);
                }
            }
            std::fill(row + n, row + padded, 0.0);
        }
        s.amp = amp[0].data();
        s.folded = lowest >= 0.0 && highest <= 1.0;

        // The feedback's loop, while it is on: the operators its target
        // reaches that reach its source. Its depth in turns per unit of the
        // source's output: f pi / 2 radians, over 2 pi.
        alignas(64) std::array<double, kRow> depth;   // the first n entries are written while the loop runs
        if (v.feedback.live())
        {
            if (s.from == s.to)
                s.cycle = static_cast<unsigned char>(1u << s.to);
            else
            {
                std::array<unsigned, kNumOperators> reach {};   // bit q of reach[k]: k is q or modulates it
                for (int k = 0; k < ops; ++k)
                {
                    reach[static_cast<size_t>(k)] = 1u << k;
                    for (int q = 0; q < k; ++q)
                        if ((s.modulators[q] >> k & 1u) != 0) reach[static_cast<size_t>(k)] |= reach[static_cast<size_t>(q)];
                }
                for (int k = 0; k < ops; ++k)
                    if ((reach[static_cast<size_t>(s.to)] >> k & 1u) != 0 && (reach[static_cast<size_t>(k)] >> s.from & 1u) != 0)
                        s.cycle = static_cast<unsigned char>(s.cycle | (1u << k));
            }
            for (int j = 0; j < m; ++j)
            {
                const double d = v.feedback.at(pos0 + j) * 0.25;
                for (int e = 0; e < F; ++e) depth[static_cast<size_t>(j * F + e)] = d;
            }
            s.depth = depth.data();
        }

        // Sample t's multiple of the slope, t pos0 + G(t), and the block
        // end's (G(n) = F q (q - 1) / 2 + r q, n = q F + r).
        // Most runs start at the tick boundary. Only a split block
        // needs the extra position offset.
        alignas(64) static constexpr auto first = [] {
            std::array<double, kRow> w {};
            int a = 0;
            for (int i = 0; i < kRow; ++i)
            {
                w[static_cast<size_t>(i)] = static_cast<double>(a);
                a += i / F;
            }
            return w;
        }();
        alignas(64) std::array<double, kRow> weight;
        s.weight = first.data();
        if (pos0 != 0)
        {
            for (int t = 0; t < padded; ++t)
                weight[static_cast<size_t>(t)] = first[static_cast<size_t>(t)] + static_cast<double>(t * pos0);
            s.weight = weight.data();
        }
        const int whole = n / F, part = n % F;
        const double endWeight = static_cast<double>(n * pos0 + F * whole * (whole - 1) / 2 + part * whole);

        alignas(64) std::array<double, kNumOperators * kRow> rows;   // the live rows are written
        alignas(64) std::array<double, kRow> heard;                  // the first `padded` entries are written
        for (int u = 0; u < v.unison; ++u)
        {
            auto& uv = v.uni[static_cast<size_t>(u)];
            for (int k = 0; k < ops; ++k)
            {
                const auto ki = static_cast<size_t>(k);
                s.phase[k] = onGrid(uv.opPhase[ki]);
                s.step[k] = onGrid(uv.opFreq[ki].start / engineRate_);
                s.slope[k] = onGrid(uv.opFreq[ki].step / engineRate_);
            }
            s.fb1 = uv.fb1;
            s.fb2 = uv.fb2;
            detail::fmRun(s, rows.data(), heard.data());
            uv.fb1 = s.fb1;
            uv.fb2 = s.fb2;
            for (int k = 0; k < ops; ++k)
            {
                // Exact, as every phase of the block.
                const double ph = s.phase[k] + static_cast<double>(n) * s.step[k] + endWeight * s.slope[k];
                uv.opPhase[static_cast<size_t>(k)] = ph - std::floor(ph);
            }
            for (int t = 0; t < n; ++t)
            {
                if constexpr (Direct)
                    dst[t] = static_cast<T>(0.0 + heard[static_cast<size_t>(t)] * uv.gainL);
                else
                {
                    L[t] += heard[static_cast<size_t>(t)] * uv.gainL;
                    R[t] += heard[static_cast<size_t>(t)] * uv.gainR;
                }
            }
        }
    }

    /** @p x rounded to the nearest multiple of 2^-44 for |x| below 128:
     *  adding and taking away 1.5 * 2^8 leaves 44 bits of fraction. */
    static double onGrid(double x) noexcept
    {
        constexpr double kShift = 384.0;
        return (x + kShift) - kShift;
    }

    // -- Oscillator 2 into oscillator 1 (analog engine) ---------------------------------

    /** One analog oscillator's stretch into @p wave: the samples
     *  renderAnalog() adds, before their level. */
    void renderOscillator(Voice& v, UnisonVoice& uv, int k, T* wave, int m, int pos0) noexcept
    {
        const auto& pw = v.pulseWidth[static_cast<size_t>(k)];
        const bool sync = ip(oscParam(k, 6)) != 0;
        const bool pulse = static_cast<OscWave>(ip(oscParam(k, 0))) == OscWave::Pulse;
        auto& o = uv.osc[static_cast<size_t>(k)];
        const auto& fr = uv.freq[static_cast<size_t>(k)];
        const auto& ms = uv.master[static_cast<size_t>(k)];
        const bool moving = fr.step != 0.0 || ms.step != 0.0;
        if (!(pulse && pw.step != 0.0) && !(moving && sync))
        {
            if (moving)
            {
                std::array<T, kSourceBlock> hz {};
                for (int j = 0; j < m; ++j) hz[static_cast<size_t>(j)] = static_cast<T>(fr.at(pos0 + j));
                o.processBlock(wave, static_cast<size_t>(m), hz.data());
            }
            else
            {
                o.processBlock(wave, static_cast<size_t>(m));
            }
            return;
        }
        for (int j = 0; j < m; ++j)
        {
            const int pos = pos0 + j;
            if (moving)
            {
                if (sync)
                {
                    const double mh = ms.at(pos);
                    o.setFrequency(static_cast<T>(mh));
                    o.setSyncRatio(static_cast<T>(mh > 0.0 ? fr.at(pos) / mh : 0.0));
                }
                else
                {
                    o.setFrequency(static_cast<T>(fr.at(pos)));
                }
            }
            if (pulse && pw.step != 0.0) o.setPulseWidth(static_cast<T>(pw.at(pos)));
            wave[j] = o.getNextSample();
        }
    }

#if defined(DSPARK_SIMD_NEON) && defined(__GNUC__) && defined(__aarch64__) && !defined(__clang__)
    static float64x2_t readWavePair(const T* wave) noexcept
    {
        if constexpr (std::is_same_v<T, float>) return vcvt_f64_f32(vld1_f32(wave));
        else if constexpr (std::is_same_v<T, double>) return vld1q_f64(wave);
        else return vsetq_lane_f64(static_cast<double>(wave[1]), vdupq_n_f64(static_cast<double>(wave[0])), 1);
    }
#endif

    /** The analog engine while osc.fm or osc.ring is up. Oscillator 2 is
     *  rendered first: its wave moves oscillator 1's frequency sample by
     *  sample, f (1 + depth wave), through zero (oscillator 1 then runs
     *  backwards, on each unison copy's throughZero from the first block of
     *  osc.fm to the end of the note; a synced oscillator 1 keeps its pitch
     *  on its Oscillator), and multiplies it for the ring. */
    void renderAnalogCoupled(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        using Tz = detail::ThroughZeroOscillator<T>;
        const bool synced = ip(oscParam(0, 6)) != 0;
        if (synced && v.throughZero)
        {
            // Hard sync takes oscillator 1 back where its phase stands: its
            // next sample's, at the pitch it keeps from here.
            for (int u = 0; u < v.unison; ++u)
            {
                auto& uv = v.uni[static_cast<size_t>(u)];
                const double inc = uv.freq[0].at(pos0) / internalRate_;
                uv.osc[0].setPhase(static_cast<T>(uv.throughZero.nextPhase(inc)));
            }
            v.throughZero = false;
        }
        const bool fm = (v.oscFm.live() || v.throughZero) && !synced;
        const bool starting = fm && !v.throughZero;
        const bool ring = v.ring.live();
        const bool one = v.oscLevel[0].live() || ring;
        const auto wave = static_cast<OscWave>(ip(oscParam(0, 0)));
        const bool line = static_cast<TriangleShape>(ip(Param::TriangleShape)) == TriangleShape::Linear;
        const auto kind = wave == OscWave::Sine    ? Tz::Wave::Sine
                        : wave == OscWave::Saw     ? Tz::Wave::Saw
                        : wave == OscWave::Pulse   ? Tz::Wave::Pulse
                        : line                     ? Tz::Wave::Line
                                                   : Tz::Wave::Triangle;
        const auto& pw = v.pulseWidth[0];
        const double top = 0.45 * internalRate_;
        const double perHz = 1.0 / internalRate_;
        for (int u = 0; u < v.unison; ++u)
        {
            auto& uv = v.uni[static_cast<size_t>(u)];
            std::array<T, kSourceBlock> wave1, wave2, wave3;
            renderOscillator(v, uv, 1, wave2.data(), m, pos0);
            if (one)
            {
                if (fm)
                {
                    auto& z = uv.throughZero;
                    const auto& fr = uv.freq[0];
                    std::array<double, kSourceBlock> inc, width;
                    if (fr.step == 0.0 && v.oscFm.step == 0.0)
                    {
                        int t = 0;
#if defined(DSPARK_SIMD_NEON) && defined(__GNUC__) && defined(__aarch64__) && !defined(__clang__)
                        for (; t + 1 < m; t += 2)
                        {
                            const auto mod = readWavePair(wave2.data() + t);
                            const auto swing = vdupq_n_f64(1.0) + mod * v.oscFm.start;
                            const auto hz = vmulq_n_f64(swing, fr.start);
                            const auto bound = vminq_f64(vmaxq_f64(hz, vdupq_n_f64(-top)), vdupq_n_f64(top));
                            vst1q_f64(inc.data() + t, vmulq_n_f64(bound, perHz));
                        }
#endif
                        for (; t < m; ++t)
                        {
                            const double swing = 1.0 + v.oscFm.start * static_cast<double>(wave2[static_cast<size_t>(t)]);
                            inc[static_cast<size_t>(t)] = std::clamp(fr.start * swing, -top, top) * perHz;
                        }
                    }
                    else
                    {
                        for (int j = 0; j < m; ++j)
                        {
                            const double swing = 1.0 + v.oscFm.at(pos0 + j) * static_cast<double>(wave2[static_cast<size_t>(j)]);
                            inc[static_cast<size_t>(j)] = std::clamp(fr.at(pos0 + j) * swing, -top, top) * perHz;
                        }
                    }
                    if (wave == OscWave::Pulse)
                        for (int j = 0; j < m; ++j) width[static_cast<size_t>(j)] = pw.at(pos0 + j);
                    // From the Oscillator's phase at the first block (the
                    // analog triangle from the sample it gives next: the
                    // Oscillator is not heard again before hard sync resets
                    // it), and afresh where the waveform changes (the
                    // pending tails belong to the other waveform's edges).
                    if (starting)
                    {
                        auto& o = uv.osc[0];
                        const double phase = static_cast<double>(o.getPhase());
                        const double first = kind == Tz::Wave::Triangle ? static_cast<double>(o.getNextSample())
                                                                       : std::numeric_limits<double>::quiet_NaN();
                        z.start(kind, phase, inc[0], pw.at(pos0), first);
                    }
                    else if (z.wave() != kind)
                    {
                        z.start(kind, z.nextPhase(inc[0]), inc[0], pw.at(pos0));
                    }
                    switch (kind)
                    {
                        case Tz::Wave::Sine:     z.template run<Tz::Wave::Sine>(wave1.data(), m, inc.data(), width.data()); break;
                        case Tz::Wave::Saw:      z.template run<Tz::Wave::Saw>(wave1.data(), m, inc.data(), width.data()); break;
                        case Tz::Wave::Pulse:    z.template run<Tz::Wave::Pulse>(wave1.data(), m, inc.data(), width.data()); break;
                        case Tz::Wave::Triangle: z.template run<Tz::Wave::Triangle>(wave1.data(), m, inc.data(), width.data()); break;
                        case Tz::Wave::Line:     z.template run<Tz::Wave::Line>(wave1.data(), m, inc.data(), width.data()); break;
                    }
                }
                else
                {
                    renderOscillator(v, uv, 0, wave1.data(), m, pos0);
                }
            }
            const bool three = v.oscLevel[2].live();
            // A silent modulator still moves the phase and the ring input.
            if (!three && one && !v.ring.live() && !v.oscLevel[1].live())
            {
                int t = 0;
#if defined(DSPARK_SIMD_NEON) && defined(__GNUC__) && defined(__aarch64__) && !defined(__clang__)
                if (v.oscLevel[0].step == 0.0)
                {
                    for (; t + 1 < m; t += 2)
                    {
                        const auto wave = readWavePair(wave1.data() + t);
                        const auto a = vmulq_n_f64(wave, v.oscLevel[0].start);
                        vst1q_f64(L + t, vld1q_f64(L + t) + a * uv.gainL);
                        vst1q_f64(R + t, vld1q_f64(R + t) + a * uv.gainR);
                    }
                }
#endif
                for (int j = t; j < m; ++j)
                {
                    const double a = static_cast<double>(wave1[static_cast<size_t>(j)]) * v.oscLevel[0].at(pos0 + j);
                    L[j] += a * uv.gainL;
                    R[j] += a * uv.gainR;
                }
                continue;
            }
            if (three) renderOscillator(v, uv, 2, wave3.data(), m, pos0);
            for (int j = 0; j < m; ++j)
            {
                const int pos = pos0 + j;
                const auto i = static_cast<size_t>(j);
                const double w2 = static_cast<double>(wave2[i]);
                double s = w2 * v.oscLevel[1].at(pos);
                if (one) s += static_cast<double>(wave1[i]) * (v.oscLevel[0].at(pos) + w2 * v.ring.at(pos));
                if (three) s += static_cast<double>(wave3[i]) * v.oscLevel[2].at(pos);
                L[j] += s * uv.gainL;
                R[j] += s * uv.gainR;
            }
        }
        if (fm && one) v.throughZero = true;
    }

    // -- Wavetable warps and table 2 into table 1 ----------------------------------------

    /** The phase a warped table is read at, for the phase @p p of its cycle
     *  and the warp's @p shape (warpReach() of its amount); @p window is what
     *  the read sample is multiplied by. */
    [[nodiscard]] static double warpRead(WarpMode mode, double p, double shape, double& window) noexcept
    {
        switch (mode)
        {
            case WarpMode::Bend:
                return p / (p + shape * (1.0 - p));
            case WarpMode::Squeeze:
            {
                // The whole cycle in a part of the period, then its end held.
                const double q = p * shape;
                return q < 1.0 ? q : 0.0;
            }
            case WarpMode::Sync:
            {
                // Several cycles in the period, faded to nothing where the period restarts them.
                const double q = p * shape;
                const double e = 2.0 * p - 1.0;
                const double e2 = e * e;
                const double e4 = e2 * e2;
                window = 1.0 - e4 * e4;
                return q - std::floor(q);
            }
            case WarpMode::PhaseDistortion:
            {
                // The first half of the cycle before a knee, the second half after it.
                const double knee = 0.5 / shape;
                return p < knee ? 0.5 * p / knee : 0.5 + 0.5 * (p - knee) / (1.0 - knee);
            }
            case WarpMode::Formant:
            {
                // The cycle played faster about its middle, under a raised cosine.
                const double q = 0.5 + (p - 0.5) * shape;
                window = 0.5 - 0.5 * fastCos(twoPi<double> * p);
                return q - std::floor(q);
            }
            case WarpMode::Off:
            case WarpMode::SoftSync:
                break;
        }
        return p;
    }

    /** The wavetable engine while a warp, osc.fm or osc.ring is up. Table 2
     *  is read first: its wave moves table 1's phase (by osc.fm cycles at
     *  full swing, forwards and backwards, so the frequency goes through
     *  zero) and multiplies it for the ring. */
    void renderWavetableWarped(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        const bool fm = v.oscFm.live();
        const bool ring = v.ring.live();
        for (int u = 0; u < v.unison; ++u)
        {
            auto& uv = v.uni[static_cast<size_t>(u)];
            std::array<std::array<T, kSourceBlock>, 2> wave {};
            std::array<bool, 2> have {};
            for (int k = 1; k >= 0; --k)
            {
                const auto ki = static_cast<size_t>(k);
                const bool needed = v.wtLevel[ki].live() || ring || (k == 1 && fm);
                if (!needed) continue;
                const auto mode = static_cast<WarpMode>(ip(wtParam(k, 6)));
                const WavetableBank& bank = bankFor(v, k);
                const double frames = static_cast<double>(std::max(bank.getNumFrames() - 1, 0));
                const auto& wp = v.wtPosition[ki];
                const auto& fr = uv.freq[ki];
                const auto& wr = v.warp[ki];
                double& phase = uv.wtPhase[ki];
                // The warp's shape moves in a straight line across the control
                // period, whatever stretch of it this call renders.
                const double shape0 = warpReach(mode, wr.start);
                const double shapeStep = (warpReach(mode, wr.target) - shape0) * invPeriod_;
                const bool modulated = k == 0 && fm && have[1];
                std::array<double, kSourceBlock> phases {}, positions {}, windows {};
                for (int j = 0; j < m; ++j)
                {
                    const int pos = pos0 + j;
                    const auto i = static_cast<size_t>(j);
                    const double inc = fr.at(pos) / internalRate_;
                    const double shape = shape0 + shapeStep * static_cast<double>(pos);
                    const double push = modulated ? v.oscFm.at(pos) * static_cast<double>(wave[1][i]) : 0.0;
                    double window = 1.0;
                    double read;
                    if (mode == WarpMode::SoftSync)
                    {
                        // A second phase runs faster and turns back each time the cycle restarts.
                        double& slave = uv.warpPhase[ki];
                        read = slave + push;
                        slave += uv.warpDir[ki] * inc * shape;
                        slave -= std::floor(slave);
                    }
                    else
                    {
                        double ph = phase + push;
                        ph -= std::floor(ph);
                        read = warpRead(mode, ph, shape, window);
                    }
                    read -= std::floor(read);
                    phases[i] = read < 1.0 ? read : 0.0;
                    windows[i] = window;
                    positions[i] = wp.at(pos) * frames;
                    phase += inc;
                    if (phase >= 1.0)
                    {
                        phase -= 1.0;
                        uv.warpDir[ki] = -uv.warpDir[ki];
                    }
                }
                bank.readBlock<T>(phases.data(), positions.data(), uv.mip[ki], wave[ki].data(), m);
                if (mode == WarpMode::Sync || mode == WarpMode::Formant)
                    for (int j = 0; j < m; ++j)
                        wave[ki][static_cast<size_t>(j)] = static_cast<T>(
                            static_cast<double>(wave[ki][static_cast<size_t>(j)]) * windows[static_cast<size_t>(j)]);
                have[ki] = true;
            }
            for (int j = 0; j < m; ++j)
            {
                const int pos = pos0 + j;
                const auto i = static_cast<size_t>(j);
                const double w2 = static_cast<double>(wave[1][i]);
                double s = 0.0;
                if (have[1]) s += w2 * v.wtLevel[1].at(pos);
                if (have[0]) s += static_cast<double>(wave[0][i]) * (v.wtLevel[0].at(pos) + w2 * v.ring.at(pos));
                L[j] += s * uv.gainL;
                R[j] += s * uv.gainR;
            }
        }
    }

    // -- Six operators --------------------------------------------------------------------

    /** One arrangement of the six operators: for each operator the ones that
     *  modulate it (bit n - 1 is operator n, always a higher one), the
     *  operators that are heard, and the feedback's source and target. */
    struct Algorithm6
    {
        uint8_t modulators[6];
        uint8_t carriers;
        uint8_t feedbackFrom;
        uint8_t feedbackTo;
    };

    static constexpr Algorithm6 kAlgorithms6[32] = {
        { { 2, 0, 8, 16, 32, 0 }, 5, 6, 6 },   { { 2, 0, 8, 16, 32, 0 }, 5, 2, 2 },
        { { 2, 4, 0, 16, 32, 0 }, 9, 6, 6 },   { { 2, 4, 0, 16, 32, 0 }, 9, 4, 6 },
        { { 2, 0, 8, 0, 32, 0 }, 21, 6, 6 },   { { 2, 0, 8, 0, 32, 0 }, 21, 5, 6 },
        { { 2, 0, 24, 0, 32, 0 }, 5, 6, 6 },   { { 2, 0, 24, 0, 32, 0 }, 5, 4, 4 },
        { { 2, 0, 24, 0, 32, 0 }, 5, 2, 2 },   { { 2, 4, 0, 48, 0, 0 }, 9, 3, 3 },
        { { 2, 4, 0, 48, 0, 0 }, 9, 6, 6 },    { { 2, 0, 56, 0, 0, 0 }, 5, 2, 2 },
        { { 2, 0, 56, 0, 0, 0 }, 5, 6, 6 },    { { 2, 0, 8, 48, 0, 0 }, 5, 6, 6 },
        { { 2, 0, 8, 48, 0, 0 }, 5, 2, 2 },    { { 22, 0, 8, 0, 32, 0 }, 1, 6, 6 },
        { { 22, 0, 8, 0, 32, 0 }, 1, 2, 2 },   { { 14, 0, 0, 16, 32, 0 }, 1, 3, 3 },
        { { 2, 4, 0, 32, 32, 0 }, 25, 6, 6 },  { { 4, 4, 0, 48, 0, 0 }, 11, 3, 3 },
        { { 4, 4, 0, 32, 32, 0 }, 27, 3, 3 },  { { 2, 0, 32, 32, 32, 0 }, 29, 6, 6 },
        { { 0, 4, 0, 32, 32, 0 }, 27, 6, 6 },  { { 0, 0, 32, 32, 32, 0 }, 31, 6, 6 },
        { { 0, 0, 0, 32, 32, 0 }, 31, 6, 6 },  { { 0, 4, 0, 48, 0, 0 }, 11, 6, 6 },
        { { 0, 4, 0, 48, 0, 0 }, 11, 3, 3 },   { { 2, 0, 8, 16, 0, 0 }, 37, 5, 5 },
        { { 0, 0, 8, 0, 32, 0 }, 23, 6, 6 },   { { 0, 0, 8, 16, 0, 0 }, 39, 5, 5 },
        { { 0, 0, 0, 0, 32, 0 }, 31, 6, 6 },   { { 0, 0, 0, 0, 0, 0 }, 63, 6, 6 } };

    /** What renderFmBlock() and its kernel take for granted of an
     *  arrangement: the feedback's target is modulated by nothing but the
     *  feedback, its source lies in the loop, and every operator of the loop
     *  is modulated only by others of the loop or by operators above its
     *  target (which a group computes before it). */
    static constexpr bool loopIsClosed(const uint8_t* modulators, int ops, int from, int to) noexcept
    {
        unsigned reach[6] {};
        for (int k = 0; k < ops; ++k)
        {
            reach[k] = 1u << k;
            for (int q = 0; q < k; ++q)
                if ((modulators[q] >> k & 1u) != 0) reach[k] |= reach[q];
        }
        unsigned loop = 0;
        for (int k = 0; k < ops; ++k)
            if ((reach[to] >> k & 1u) != 0 && (reach[k] >> from & 1u) != 0) loop |= 1u << k;
        if (modulators[to] != 0 || (loop >> from & 1u) == 0) return false;
        for (int k = 0; k < ops; ++k)
            if ((loop >> k & 1u) != 0)
                for (int b = 0; b <= to; ++b)
                    if ((modulators[k] >> b & 1u) != 0 && (loop >> b & 1u) == 0) return false;
        return true;
    }

    /** loopIsClosed() of every arrangement of both engines. */
    static constexpr bool loopsAreClosed() noexcept
    {
        for (const auto& a : kAlgorithms6)
            if (!loopIsClosed(a.modulators, kNumOperators, a.feedbackFrom - 1, a.feedbackTo - 1)) return false;
        for (const auto& a : kAlgorithms4)
            if (!loopIsClosed(a.modulators, 4, 3, 3)) return false;
        return true;
    }

    // -- String, modal, additive and granular engines -------------------------------------

    /** A delay line as long as the note's period with a damping filter in
     *  its loop, read between samples by a cubic: @p F samples at
     *  engineRate_ for each of the voice's @p m (the delay held across the F). */
    template <int F, bool Direct = false>
    void renderString(Voice& v, double* L, double* R, int m, int pos0, T* dst = nullptr) noexcept
    {
        const int mask = lineMask_;
        if (mask < 63) return;
        T* line = v.stringLine.data();
        const auto& uv = v.uni[0];
        int w = v.stringWrite;
        double lp = v.stringLp;
        double dc = v.stringDc;
        const double coef = v.stringCoef;
        const double gain = v.stringGain;
        // A loop at its full gain holds whatever mean the pluck left: an
        // 8 Hz high-pass keeps it out of the output.
        const double settle = twoPi<double> * 8.0 / engineRate_;
        if (v.stringDelay.step == 0.0)
        {
            // At a held pitch three of the four taps are the preceding
            // sample's. Read the one new tap after the last write, even
            // at the shortest delay, where that write feeds it.
            const double delay = v.stringDelay.start;
            const int i = std::clamp(static_cast<int>(delay), 2, mask - 4);
            const double mu = std::clamp(delay - static_cast<double>(i), 0.0, 1.0);
            double before, at, after, beyond;
            cubicWeights(mu, before, at, after, beyond);
            double x1 = static_cast<double>(line[(w - i) & mask]);
            double x2 = static_cast<double>(line[(w - i - 1) & mask]);
            double x3 = static_cast<double>(line[(w - i - 2) & mask]);
            for (int k = 0; k < m * F; ++k)
            {
                const double x0 = static_cast<double>(line[(w - i + 1) & mask]);
                const double out = before * x0 + at * x1 + after * x2 + beyond * x3;
                lp = out + coef * (lp - out);
                line[w] = static_cast<T>(gain * lp);
                w = (w + 1) & mask;
                dc += settle * (out - dc);
                if constexpr (Direct)
                    dst[k] = static_cast<T>(0.0 + (out - dc) * uv.gainL);
                else
                {
                    L[k] += (out - dc) * uv.gainL;
                    R[k] += (out - dc) * uv.gainR;
                }
                x3 = x2;
                x2 = x1;
                x1 = x0;
            }
        }
        else
        {
            for (int j = 0; j < m; ++j)
            {
                const double delay = v.stringDelay.at(pos0 + j);
                const int i = std::clamp(static_cast<int>(delay), 2, mask - 4);
                const double mu = std::clamp(delay - static_cast<double>(i), 0.0, 1.0);
                double before, at, after, beyond;
                cubicWeights(mu, before, at, after, beyond);
                for (int e = 0; e < F; ++e)
                {
                    const double out = before * static_cast<double>(line[(w - i + 1) & mask])
                                     + at * static_cast<double>(line[(w - i) & mask])
                                     + after * static_cast<double>(line[(w - i - 1) & mask])
                                     + beyond * static_cast<double>(line[(w - i - 2) & mask]);
                    lp = out + coef * (lp - out);
                    line[w] = static_cast<T>(gain * lp);
                    w = (w + 1) & mask;
                    dc += settle * (out - dc);
                    const int k = j * F + e;
                    if constexpr (Direct)
                        dst[k] = static_cast<T>(0.0 + (out - dc) * uv.gainL);
                    else
                    {
                        L[k] += (out - dc) * uv.gainL;
                        R[k] += (out - dc) * uv.gainR;
                    }
                }
            }
        }
        v.stringWrite = w;
        v.stringLp = lp;
        v.stringDc = dc;
        v.stringDirty = true;
    }

    /** One decaying rotation per mode of the body; the sum of their sines. */
    void renderModal(Voice& v, double* sum, int m) noexcept
    {
        for (int k = 0; k < kNumModes; ++k)
        {
            const auto ki = static_cast<size_t>(k);
            const double a = v.modeCos[ki];
            const double b = v.modeSin[ki];
            if (a == 0.0 && b == 0.0) continue;   // above the band
            double c = v.modeC[ki];
            double s = v.modeS[ki];
            for (int j = 0; j < m; ++j)
            {
                const double next = a * c - b * s;
                s = b * c + a * s;
                c = next;
                sum[static_cast<size_t>(j)] += s;
            }
            v.modeC[ki] = c;
            v.modeS[ki] = s;
        }
    }

    /** One rotation per partial, each at a level that moves in a straight
     *  line across the control period, the partials in the lanes of a vector
     *  (detail/AdditiveKernels.inl). */
    void renderAdditive(Voice& v, double* sum, int m) noexcept
    {
        static_assert(kSourceBlock <= simd::kAdditiveBlock, "a block the additive kernel does not take");
        detail::additive(v.addC.data(), v.addS.data(), v.addAmp.data(), v.addCos.data(), v.addSin.data(),
                         v.addStep.data(), v.addCount, m, sum);
    }

    /** Starts a grain in a free slot (none free: this grain is not played):
     *  a stretch of the note's sample from grain.position, moved at random
     *  by up to grain.spray of the recording, placed at random across the
     *  unison spread. */
    void startGrain(Voice& v, int length, double level) noexcept
    {
        UnisonVoice* slot = nullptr;
        for (auto& uv : v.uni)
            if (uv.grainLeft <= 0) { slot = &uv; break; }
        // The random numbers are drawn whether or not a slot is free, so the
        // sequence does not depend on it.
        const double scatter = 0.5 * (nextRandom(v.grainSeed) + 1.0);
        const double side = nextRandom(v.grainSeed);
        if (slot == nullptr) return;
        const ZoneData& z = *v.zone;
        const double where = std::clamp(static_cast<double>(p(Param::GrainPosition))
                                        + static_cast<double>(p(Param::GrainSpray)) * scatter, 0.0, 1.0);
        // A grain starts where it can end inside the recording: one cut short
        // would click.
        const double rate = std::max(v.uni[0].sampleRatio.target, 1.0e-9);
        const double room = static_cast<double>(z.length - 1);
        if (static_cast<double>(length) * rate > room) length = std::max(1, static_cast<int>(room / rate));
        const double last = std::max(room - static_cast<double>(length) * rate, 0.0);
        slot->reader.startAt(z, v.uni[0].sampleRatio.target, where * last);
        slot->grainLength = length;
        slot->grainLeft = length;
        const double pan = static_cast<double>(p(Param::UnisonSpread)) * side;
        slot->grainGainL = level * v.zoneGainL * std::cos(0.25 * pi<double> * (1.0 + pan)) * sqrt2<double>;
        slot->grainGainR = level * v.zoneGainR * std::cos(0.25 * pi<double> * (1.0 - pan)) * sqrt2<double>;
    }

    /** Grains of the note's sample, grain.density of them a second, each
     *  grain.size long under a raised cosine. Without a sample for the note
     *  the engine is silent. */
    void renderGranular(Voice& v, double* L, double* R, int m, int pos0) noexcept
    {
        if (v.zone == nullptr) return;
        const bool zoneStereo = v.zone->channels > 1;
        const double seconds = 0.001 * static_cast<double>(p(Param::GrainSize));
        const double density = std::max(static_cast<double>(p(Param::GrainDensity)), 0.1);
        const int length = std::max(16, static_cast<int>(seconds * internalRate_));
        const double gap = std::max(internalRate_ / density, 1.0);
        // As many grains sound at once as density times size (the slots at most).
        const double level = 1.0 / std::sqrt(std::clamp(density * seconds, 1.0, static_cast<double>(kMaxUnison)));
        const auto& ratio = v.uni[0].sampleRatio;
        int done = 0;
        while (done < m)
        {
            if (v.grainWait <= 0.0)
            {
                startGrain(v, length, level);
                v.grainWait += gap;
            }
            const int run = std::min(m - done, std::max(1, static_cast<int>(std::ceil(v.grainWait))));
            for (auto& uv : v.uni)
            {
                const int count = std::min(run, uv.grainLeft);
                for (int j = 0; j < count; ++j)
                {
                    double a0 = 0.0, a1 = 0.0;
                    const auto frame = uv.reader.next(std::max(ratio.at(pos0 + done + j), uv.reader.minRate()), 2,
                                                      weights_.data(), a0, a1);
                    if (frame == Reader::Frame::Ended) { uv.grainLeft = 0; break; }
                    const double x = (static_cast<double>(uv.grainLength - uv.grainLeft) + 0.5)
                                   / static_cast<double>(uv.grainLength);
                    const double window = 0.5 - 0.5 * fastCos(twoPi<double> * x);
                    L[done + j] += a0 * window * uv.grainGainL;
                    R[done + j] += (zoneStereo ? a1 : a0) * window * uv.grainGainR;
                    --uv.grainLeft;
                    if (frame == Reader::Frame::Last) { uv.grainLeft = 0; break; }
                }
            }
            v.grainWait -= static_cast<double>(run);
            done += run;
        }
    }

    // ===================================================================================
    // Members
    // ===================================================================================


    std::array<std::atomic<float>, kNumParams> values_ {};
    std::array<float, kNumParams> params_ {};
    std::atomic<float> tempo_ { 120.0f };
    float tempoApplied_ = 120.0f;

    double baseRate_ = 48000.0;
    double internalRate_ = 48000.0;
    int maxBlock_ = 512;
    int maxVoices_ = 16;
    int factor_ = 1;
    int engineFactor_ = 1;            ///< The FM engines', the string's and the comb's rate over internalRate_.
    double engineRate_ = 48000.0;     ///< internalRate_ * engineFactor_.
    // No padding between these scalars: the 8 bytes it saves keep every
    // member from voices_ on where it was before filter.ladderSelfOscillation
    // was added (the parameter arrays grew by 4 bytes each), so the filter
    // settings cost what they did wherever the object is placed (MSVC lost
    // 1 to 2 % of the filtered voice at half the offsets without it).
    int periodHi_ = kControlPeriod;
    int shift_ = 0;
    double invPeriod_ = 1.0 / kControlPeriod;
    int stealFade_ = 144;
    bool prepared_ = false;
    double noiseScale_ = 1.0;
    double smoothAlpha_ = 0.03;

    std::vector<Voice> voices_;
    std::vector<T> weights_;
    std::array<std::vector<T>, 2> mix_;
    std::array<Lane, kFlight> lanes_ {};
    Oversampling<T, 2> os2_ { 2, Oversampling<T, 2>::Quality::Maximum };
    Oversampling<T, 2> os4_ { 4, Oversampling<T, 2>::Quality::Maximum };

    std::array<Event, kMaxEvents> events_ {};
    int eventCount_ = 0;
    std::vector<HeldNote> held_;
    size_t heldCount_ = 0;
    bool sustainPedal_ = false;
    double bend_ = 0.0;
    double modWheel_ = 0.0;
    double pressure_ = 0.0;
    double expression_ = 1.0;
    double breath_ = 0.0;
    double lastPitch_ = -1.0;
    bool haveLastPitch_ = false;
    double masterGain_ = 0.5;
    uint64_t noteCounter_ = 0;
    uint64_t clock_ = 0;
    int64_t timeHi_ = 0;              ///< Internal-rate samples rendered since reset().
    int offsetHi_ = 0;                ///< Position inside the piece being rendered.
    std::array<FreeLfo, kNumLfos> freeLfo_ {};

    // Per-note expression by channel (index 0, no channel, stays at rest).
    std::array<double, 17> noteBend_ {};
    std::array<double, 17> notePressure_ {};
    std::array<double, 17> noteTimbre_ {};
    /// Pitch of each key away from equal temperament, in semitones (NaN: a
    /// key the tuning leaves out).
    std::array<std::atomic<float>, 128> tuning_ {};

    // What the matrix uses, worked out when its parameters change.
    std::array<int, kModSlots> slots_ {};
    int slotCount_ = 0;
    uint32_t sourceMask_ = 0;

    // Additive engine: the level of each partial, from its parameters.
    std::array<double, kMaxPartials> partialLevel_ {};
    uint32_t engineStamp_ = 1;        ///< Changes when an engine's parameters do.
    int lineMask_ = 0;                ///< Delay lines' length minus one.

    // Control thread's current content, shared with what it publishes.
    std::shared_ptr<const std::vector<ZoneData>> controlZones_;
    std::shared_ptr<const WavetableBank> controlWavetable_;

    Content* active_ = nullptr;                  ///< Audio thread's current content.
    Content* fading_ = nullptr;                  ///< Previous content, until its voices end.
    std::atomic<Content*> pending_ { nullptr };  ///< Offered by the control thread.
    std::atomic<Content*> retired_ { nullptr };  ///< Handed back for freeing.

    std::atomic<int> latency_ { 0 };
    std::atomic<int> activeVoices_ { 0 };

    // fm.rate High, after every member the standard paths read.
    double highRate_ = 192000.0 * kHighFactor;   ///< engineRate_ * kHighFactor.
    std::array<std::vector<double>, 2> high_;   ///< A voice's samples at engineRate_ * kHighStage.
};

} // namespace dspark
