// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

#pragma once

/**
 * @file MinBlepTable.h
 * @brief Shared minimum-phase band-limited step (minBLEP) residual table.
 *
 * Built once per process from first principles (no baked-in magic data): a
 * Kaiser-windowed sinc cutting at the base-rate Nyquist is converted to
 * minimum phase via the real cepstrum, integrated into a step and stored as
 * polyphase rows, 256 to the sample, read with an interpolation between
 * three or two of them. Oscillator uses it to correct every discontinuity
 * causally (no pre-ring, no look-ahead).
 *
 * Dependencies: FFT.h, SimdOps.h, detail/BlepKernels.inl.
 */

#include "FFT.h"
#include "SimdOps.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <type_traits>
#include <vector>

// Keeps a path taken once in a while out of the function that is called for
// every discontinuity. Locally defined and guarded, the same way Core/Biquad.h
// spells it.
#ifndef DSPARK_NOINLINE
  #if defined(_MSC_VER)
    #define DSPARK_NOINLINE __declspec(noinline)
  #elif defined(__GNUC__) || defined(__clang__)
    #define DSPARK_NOINLINE __attribute__((noinline))
  #else
    #define DSPARK_NOINLINE
  #endif
#endif

// The block kernels (detail/BlepKernels.inl), once per instruction set: the
// build's baseline (SSE2, NEON or scalar) and, in x86-64 builds, AVX2 with
// FMA, selected at run time in baseline builds. The two copies round the sum
// of a correction's products differently (see simd::setRuntimeDispatch());
// everything else in them is exact.
#if defined(DSPARK_SIMD_SSE2)
    #define DSPARK_BLEP_SSE2 1
#elif defined(DSPARK_SIMD_NEON)
    #define DSPARK_BLEP_NEON 1
#endif
namespace dspark {
namespace detail {
namespace blep_narrow {
#include "detail/BlepKernels.inl"
} // namespace blep_narrow
} // namespace detail
} // namespace dspark
#undef DSPARK_BLEP_SSE2
#undef DSPARK_BLEP_NEON

#if defined(DSPARK_SIMD_DISPATCH_AVX2)
// The AVX2+FMA copy, compiled for that target and called only after the check.
#define DSPARK_BLEP_SSE2 1
#define DSPARK_BLEP_AVX2 1
#define DSPARK_BLEP_FMA 1
#define DSPARK_BLEP_WIDE_DISPATCHED 1
DSPARK_SIMD_AVX2_BEGIN
namespace dspark {
namespace detail {
namespace blep_avx2 {
#include "detail/BlepKernels.inl"
} // namespace blep_avx2
} // namespace detail
} // namespace dspark
DSPARK_SIMD_AVX2_END
#undef DSPARK_BLEP_SSE2
#undef DSPARK_BLEP_AVX2
#undef DSPARK_BLEP_FMA
#elif defined(DSPARK_SIMD_SSE2) && defined(__AVX2__)
// A build for AVX2: its copy is the one in use.
#define DSPARK_BLEP_SSE2 1
#define DSPARK_BLEP_AVX2 1
#if defined(DSPARK_SIMD_FMA)
#define DSPARK_BLEP_FMA 1
#endif
#define DSPARK_BLEP_WIDE 1
namespace dspark {
namespace detail {
namespace blep_avx2 {
#include "detail/BlepKernels.inl"
} // namespace blep_avx2
} // namespace detail
} // namespace dspark
#undef DSPARK_BLEP_SSE2
#undef DSPARK_BLEP_AVX2
#undef DSPARK_BLEP_FMA
#endif

namespace dspark {
namespace detail {

// Each wrapper calls its kernel in the copy in use: the AVX2 one in AVX2
// builds, the one the run-time check selects in x86-64 baseline builds, the
// baseline one elsewhere.
#if defined(DSPARK_BLEP_WIDE)
    #define DSPARK_BLEP_CALL(kernel, ...) blep_avx2::kernel(__VA_ARGS__)
#elif defined(DSPARK_BLEP_WIDE_DISPATCHED)
    #define DSPARK_BLEP_CALL(kernel, ...)                                        \
        if (simd::isRuntimeDispatchActive()) blep_avx2::kernel(__VA_ARGS__);     \
        else blep_narrow::kernel(__VA_ARGS__)
#else
    #define DSPARK_BLEP_CALL(kernel, ...) blep_narrow::kernel(__VA_ARGS__)
#endif

/// Slots of T in one of the 32-byte groups the correction store is read and
/// rewritten in (see BlepKernels.inl).
template <typename T> inline constexpr int kBlepGroup = static_cast<int>(32 / sizeof(T));

/// The slots of a correction's groups interpolated between three rows (those
/// below kBlepQuadEnd) and two (the rest).
inline constexpr int kBlepQuadEnd = blep_narrow::kBlepQuadEnd;

/// One correction into the store, in `groups` whole groups from r: added to
/// its first `live` slots, written over the rest (see blepAddTapered() in
/// BlepKernels.inl).
template <typename T>
inline void addBlepTapered(const float* a, std::ptrdiff_t stride, const T* w, int lineFirst, T* r, int groups,
                           int live) noexcept
{
    DSPARK_BLEP_CALL(blepAddTapered, a, stride, w, lineFirst, r, groups, live);
}

/// out[k] = (T(2 * phase(k) - 1) + store[k]) - off for k < n, the phase
/// u0 + k * du in units of the oscillator's phase grid (2^-52 of a cycle),
/// wrapped. `steps` holds the multiples 0 .. 7 of du. With `lead` not zero
/// the store is read in its own groups, `store` being that many slots into
/// one of them (corrections just added to it).
template <typename T>
inline void sawOverBlepStore(T* out, const T* store, int n, std::uint64_t u0, std::uint64_t du,
                             const std::uint64_t* steps, T off, int lead) noexcept
{
    DSPARK_BLEP_CALL(blepSawOver, out, store, n, u0, du, steps, off, lead);
}

/// out[k] = (level + store[k]) - off for k < n: the pulse between two of
/// its edges. `lead` as in sawOverBlepStore().
template <typename T>
inline void levelOverBlepStore(T* out, const T* store, int n, T level, T off, int lead) noexcept
{
    DSPARK_BLEP_CALL(blepLevelOver, out, store, n, level, off, lead);
}

/// The store's `live` slots from slot `shift` on, moved back to its start
/// (whole groups: see blepMoveBack()).
template <typename T>
inline void moveBackBlepStore(T* store, int shift, int live) noexcept
{
    DSPARK_BLEP_CALL(blepMoveBack, store, shift, live);
}

/// Zeros over `slots` slots from `first` (whole groups: see blepClear()).
template <typename T>
inline void clearBlepStore(T* first, int slots) noexcept
{
    DSPARK_BLEP_CALL(blepClear, first, slots);
}

/// out[k] = value for k < n.
template <typename T>
inline void fillBlep(T* out, int n, T value) noexcept
{
    DSPARK_BLEP_CALL(blepFill, out, n, value);
}

/// out[j] = T(v0 + j * dv) - off for j < n, on a grid where every sum is exact.
template <typename T>
inline void rampMinusOffset(T* out, int n, double v0, double dv, T off) noexcept
{
    DSPARK_BLEP_CALL(blepRampOffset, out, n, v0, dv, off);
}

/// out[j] = T(v0 + j * dv) for j < n, on the same grid.
template <typename T>
inline void rampBlock(T* out, int n, double v0, double dv) noexcept
{
    DSPARK_BLEP_CALL(blepRamp, out, n, v0, dv);
}

#undef DSPARK_BLEP_CALL
#undef DSPARK_BLEP_WIDE
#undef DSPARK_BLEP_WIDE_DISPATCHED

} // namespace detail

/**
 * @class MinBlepTable
 * @brief Shared minimum-phase band-limited step (minBLEP) residual table.
 *
 * A discontinuity rendered naively into a sample stream aliases. The classic
 * fix is to replace the ideal step with a band-limited one; the *minimum-phase*
 * variant (Brandt, ICMC 2001) concentrates all of its energy at and after the
 * discontinuity, which has two practical consequences:
 *
 * - **Causal correction** -- the residual is zero before the event, so no
 *   look-ahead, no pre-ringing, and no kernel halves that must be predicted
 *   or un-queued when events collide (the failure mode that makes 2-point
 *   PolyBLEP hard-sync bookkeeping delicate).
 * - **Long kernel for free** -- since nothing precedes the event, the kernel
 *   can be long without adding latency. Its cost is per discontinuity, not
 *   per sample.
 *
 * Design, each choice measured on free-running saws and pulses at 44.1 and
 * 48 kHz (worst inharmonic component below 20 kHz, 110 Hz to 14 kHz):
 *
 * - **128 taps, Kaiser window (beta 13, about -127 dB stopband), cut at
 *   Nyquist.** The transition band then ends near 23.4 kHz at 44.1 kHz,
 *   below fs - 20 kHz, so nothing a sweep leaves partially attenuated
 *   folds below 20 kHz.
 * - **256 sub-sample rows, interpolated between three or two of them.** The
 *   minimum-phase step is built on a grid of 64 positions per sample (a
 *   2^17 FFT) and refined to 256 with Niemitalo's optimal 6-point, 5th-order
 *   interpolator for 32x oversampled data; row q holds the residual at
 *   j + q / kPhases for every tap j. The step is band-limited to the base
 *   Nyquist, far below that grid's, so the parabola through the three rows
 *   nearest a position leaves less error than the 2048 linearly
 *   interpolated rows it replaces while the table is 7 times smaller. The
 *   residual decays along the kernel, and with it what an interpolation of
 *   lower order leaves: past the first 72 slots a correction is added to it
 *   takes the line between two rows, inside the same error.
 * - **A table that stays in the cache.** 141 KB of float rows, whatever the
 *   sample type: a discontinuity reads three contiguous rows of it whatever
 *   its sub-sample position. The megabyte of the 2048-row table only stayed
 *   in the cache for pitches whose periods repeat a few positions.
 *
 * **Usage** -- for a discontinuity of amplitude `jump` occurring `frac`
 * samples before output sample `n` (`frac` >= 0), add
 * `jump * residual(j + frac)` to output sample `n + j` for
 * `j = 0 .. kTaps - 1`; addStep() does exactly that into a ring buffer and
 * addStepAt() into consecutive slots. The naive signal must already contain
 * the raw step.
 *
 * @note instance() builds the table on first call (FFT work and transient
 * buffers, about 5 MB while it runs). Call it once from a control thread --
 * e.g. inside `prepare()` -- never from the audio thread. After construction
 * the table is immutable and lock-free to read from any thread. The build is
 * noexcept by design: an allocation failure during it terminates (fail-fast;
 * the only caller path is a noexcept prepare() anyway).
 *
 * @tparam T Sample type (float or double). Table generation always runs in
 *           double precision internally; the rows are stored in float.
 */
template <typename T>
class MinBlepTable
{
    static_assert(std::is_floating_point_v<T>, "MinBlepTable requires float or double");

public:
    /// Correction span in base-rate samples (power of two, ring-buffer friendly).
    static constexpr int kTaps = 128;
    /// Sub-sample resolution: rows per sample, interpolated between three or two.
    static constexpr int kPhases = 256;
    /// Sub-sample positions per output sample (the same resolution).
    static constexpr int kOversample = kPhases;
    /// Points of the residual's domain [0, kTaps] at that resolution.
    static constexpr int kTableSize = kTaps * kOversample + 1;
    /// Slots addStepAt() may rewrite beyond the last one of a correction
    /// (see addStepAt()).
    static constexpr int kStoreMargin = 8;
    /// Highest frequency response() covers, in cycles per sample: beyond
    /// the end of the kernel's transition band.
    static constexpr double kResponseEnd = 0.5625;

    /** @brief A correction ready to be added: where its rows are and their
     *         weights (see prepareStep()). */
    struct Step
    {
        const float* rows;   ///< Tap 0 of the first of the three rows around the position.
        int lineFirst;       ///< First of the two rows of the kernel's later stretch (0 or 1).
        T w[5];              ///< Row weights of the two stretches (see detail::addBlepTapered()).
    };

    /**
     * @brief Returns the process-wide shared table, building it on first call.
     *
     * Thread-safe (C++11 magic static). The one-time build performs FFTs and
     * temporary allocations -- touch it from `prepare()`, not the audio thread.
     */
    static const MinBlepTable& instance() noexcept
    {
        static const MinBlepTable table;
        return table;
    }

    /**
     * @brief Residual of the minimum-phase band-limited step at position @p t.
     *
     * @param t Time since the discontinuity, in samples (fractional). Values
     *          below 0 or at and beyond kTaps return 0 (the step has settled).
     * @return `minBlepStep(t) - 1` -- starts near -1 right at the event (the
     *         band-limited transition has barely begun) and decays to exactly
     *         0 at the end of the table.
     */
    [[nodiscard]] T residual(T t) const noexcept
    {
        if (!(t >= T(0)) || !(t < static_cast<T>(kTaps)))
            return T(0);
        const auto whole = static_cast<int>(t);
        const Step step = prepare(rows_, T(1), static_cast<double>(t) - static_cast<double>(whole));
        const float* row = step.rows + whole;
        const T* w = step.w;
        const auto tap = [](const float* at) noexcept { return static_cast<T>(*at); };
        if (whole < detail::kBlepQuadEnd)
            return (w[0] * tap(row) + w[1] * tap(row + kStride)) + w[2] * tap(row + 2 * kStride);
        row += step.lineFirst * kStride;
        return w[3] * tap(row) + w[4] * tap(row + kStride);
    }

    /**
     * @brief Adds `jump * residual(j + frac)` to `ring[(head + j) & (kTaps - 1)]`
     *        for every tap j.
     *
     * @param ring A kTaps-long ring of pending corrections.
     * @param head Ring slot of the output sample the correction starts at.
     * @param jump Signed discontinuity amplitude (new value minus old).
     * @param frac Time from the event to that output sample, in samples
     *             (>= 0; ages of kTaps or more add nothing).
     */
    void addStep(T* ring, int head, T jump, T frac) const noexcept
    {
        addRowsToRing(rows_, ring, head, jump, static_cast<double>(frac));
    }

    /**
     * @brief addStep() into consecutive slots of a linear store: adds
     *        `jump * residual(j + frac)` to `store[slot + j]` for every tap j.
     *
     * The form for a store kept linear from its head, as Oscillator keeps
     * its own. Only the slots below @p liveEnd, rounded up to a whole group,
     * are taken to hold pending corrections: the correction is added to
     * those and written over the rest, so a store is never cleared, and on
     * return it holds its corrections up to `slot + kTaps`, rounded up the
     * same way (slots in between that the correction does not reach are
     * zeroed).
     *
     * The slots are rewritten in whole groups of 32 bytes counted from
     * `store[0]` (eight float slots, four double ones), so that every later
     * load of a group matches the instruction that stored it: the store must
     * reach kStoreMargin slots beyond `slot + kTaps`, and what a group holds
     * outside the kTaps slots is written back with its value unchanged, or
     * as zero where the store held nothing. Keep slot 0 on a 32-byte
     * boundary and no group straddles a cache line.
     *
     * A correction's taps are interpolated between three rows of the table
     * or two according to the group they fall in (see the class
     * description), so their last bits depend on `slot` modulo a group;
     * residual() is the slot-0 form.
     *
     * @param store   Slot 0 of the store.
     * @param slot    Slot of the output sample the correction starts at (>= 0).
     * @param jump    Signed discontinuity amplitude (new value minus old).
     * @param frac    Time from the event to that output sample, in samples
     *                (>= 0; ages of kTaps or more add nothing).
     * @param liveEnd One past the last slot of the store that holds a
     *                pending correction (0: none).
     */
    void addStepAt(T* store, int slot, T jump, double frac, int liveEnd) const noexcept
    {
        addRowsAt(rows_, store, slot, jump, frac, liveEnd);
    }

    /**
     * @brief The correction of a discontinuity of amplitude @p jump that
     *        occurred @p frac samples (0 <= frac < 1) before its first slot,
     *        ready for addPrepared().
     *
     * Splitting addStepAt() in two lets a caller with several corrections to
     * add work out all of them first: the weights take a chain of operations
     * that the additions would otherwise wait for one after another.
     */
    [[nodiscard]] Step prepareStep(T jump, double frac) const noexcept { return prepare(rows_, jump, frac); }

    /** @brief Adds a correction from prepareStep() from `store[slot]` on (see
     *         addStepAt() for the store and @p liveEnd). */
    static void addPrepared(const Step& step, T* store, int slot, int liveEnd) noexcept
    {
        constexpr int kGroup = detail::kBlepGroup<T>;
        const int first = slot & ~(kGroup - 1);
        const int live = (liveEnd + kGroup - 1) & ~(kGroup - 1);
        if (live < first) [[unlikely]] detail::clearBlepStore(store + live, first - live);
        detail::addBlepTapered(step.rows - (slot - first), static_cast<std::ptrdiff_t>(kStride), step.w, step.lineFirst,
                               store + first, (slot - first + kTaps + kGroup - 1) / kGroup, live - first);
    }

    /**
     * @brief Step correction for a waveform rendered dcDelay() samples late.
     *
     * A generator that evaluates its whole naive waveform dcDelay() samples
     * in the past (so its smooth segments line up with the band-limited
     * steps and ramps) corrects a jump of the CURRENT waveform with the
     * band-limited step minus the step delayed by dcDelay(): the residual
     * plus 1 before dcDelay(). The jump is still timed at the event.
     */
    void addDelayedStep(T* ring, int head, T jump, T frac) const noexcept
    {
        addRowsToRing(rows_, ring, head, jump, static_cast<double>(frac));
        addEarly(frac, [&](int j, T) noexcept { ring[(head + j) & (kTaps - 1)] += jump; });
    }

    /** @brief addDelayedStep() into consecutive slots (see addStepAt()). */
    void addDelayedStepAt(T* store, int slot, T jump, double frac, int liveEnd) const noexcept
    {
        addRowsAt(rows_, store, slot, jump, frac, liveEnd);
        addEarly(static_cast<T>(frac), [&](int j, T) noexcept { store[slot + j] += jump; });
    }

    /**
     * @brief Slope-change (kink) correction for a waveform rendered
     *        dcDelay() samples late: the minimum-phase band-limited ramp
     *        (minBLAMP) minus the ideal ramp delayed by dcDelay().
     *
     * @param ring      A kTaps-long ring of pending corrections.
     * @param head      Ring slot of the output sample the correction starts at.
     * @param slopeJump Change of the derivative at the event, per sample
     *                  (new slope minus old slope).
     * @param frac      Time from the event to the ring's head sample (>= 0).
     *
     * Unlike a ramp correction against the undelayed ideal ramp, which tends
     * to -dcDelay() * slopeJump and cannot be truncated, this one settles at
     * exactly 0 at the kernel's end.
     */
    void addDelayedRamp(T* ring, int head, T slopeJump, T frac) const noexcept
    {
        addRowsToRing(rampRows_, ring, head, slopeJump, static_cast<double>(frac));
        const T delay = dcDelay_;
        addEarly(frac, [&](int j, T t) noexcept { ring[(head + j) & (kTaps - 1)] += slopeJump * (t - delay); });
    }

    /** @brief addDelayedRamp() into consecutive slots (see addStepAt()). */
    void addDelayedRampAt(T* store, int slot, T slopeJump, double frac, int liveEnd) const noexcept
    {
        addRowsAt(rampRows_, store, slot, slopeJump, frac, liveEnd);
        const T delay = dcDelay_;
        addEarly(static_cast<T>(frac), [&](int j, T t) noexcept { store[slot + j] += slopeJump * (t - delay); });
    }

    /**
     * @brief The kernel as a filter: its response at @p f cycles per sample.
     *
     * A discontinuity corrected with this table is the ideal step through a
     * minimum-phase low-pass filter, and this is that filter. A steady train
     * of such steps, one every P samples, is therefore a sum of harmonics,
     * the k-th being the ideal train's times response(k / P): Oscillator
     * writes a steady note with few harmonics that way.
     *
     * @param f  Frequency in cycles per sample, 0 .. kResponseEnd (clamped).
     * @param re Real part of the response (1 at 0).
     * @param im Imaginary part.
     */
    void response(double f, double& re, double& im) const noexcept
    {
        // The six tabulated points around f, through their polynomial.
        const double pos = std::min(std::max(f, 0.0), kResponseEnd) * kResponseGrid;
        const int first = std::min(std::max(static_cast<int>(pos) - 2, 0), kResponseBins - 6);
        const double x = pos - static_cast<double>(first);
        re = 0.0;
        im = 0.0;
        for (int m = 0; m < 6; ++m)
        {
            double w = 1.0;
            for (int n = 0; n < 6; ++n)
                if (n != m) w *= (x - static_cast<double>(n)) / static_cast<double>(m - n);
            re += w * response_[static_cast<size_t>(2 * (first + m))];
            im += w * response_[static_cast<size_t>(2 * (first + m) + 1)];
        }
    }

    /**
     * @brief Low-frequency delay of the minimum-phase step, in samples.
     *
     * Equals minus the integral of the residual: the band-limited step
     * completes its rise about this much later than the ideal step it
     * replaces. A generator that adds the residuals to a naive waveform must
     * delay the waveform's continuous (sloped) segments by the same amount,
     * i.e. subtract slope * dcDelay(): otherwise every jump contributes
     * jump * -dcDelay() of area, a DC offset of 2 * dcDelay() * f0 / fs on a
     * sawtooth.
     */
    [[nodiscard]] T dcDelay() const noexcept { return dcDelay_; }

private:
    /// Positions per sample of the grid the minimum-phase step is built on.
    static constexpr int kCoarse = 64;
    /// Points of response() per cycle per sample, and how many are kept.
    static constexpr int kResponseGrid = 2048;
    static constexpr int kResponseBins = 1152 + 6;
    /// Kaiser window shape: about -127 dB of stopband.
    static constexpr double kBeta = 13.0;
    /// Zeros kept before the first tap of every row (and after the last
    /// row's): a group that begins before the first slot of a correction
    /// reads them, and so does one that ends beyond its last slot.
    static constexpr int kPad = 8;
    /// Samples from one row to the next.
    static constexpr int kStride = kTaps + kPad;
    /// Rows: the sub-sample positions -1 .. kPhases + 1, so that the three
    /// rows nearest any position are in the table.
    static constexpr int kRows = kPhases + 3;

    /**
     * The correction of an event `part` of a sample old (0 <= part < 1),
     * times `scale`: the first of the three rows nearest its sub-sample
     * position and the weights of the rows for each stretch of the kernel
     * (see detail::addBlepTapered()):
     *
     * - w[0 .. 2]: the parabola through the three rows around the nearest
     *   one;
     * - w[3], w[4]: the line between the two rows the position lies
     *   between, which are the first two of the three or the last two
     *   (lineFirst).
     *
     * Every weight is a product of sums, with no product inside a sum for a
     * compiler to fuse: the same rounding in every caller.
     */
    [[nodiscard]] static Step prepare(const std::vector<float>& rows, T jump, double part) noexcept
    {
        Step step;
        const double pos = part * kPhases;
        const int q = std::min(static_cast<int>(pos), kPhases - 1);
        // The position between two rows keeps its precision in T: the
        // weights are polynomials of it of the order of one.
        const T x = static_cast<T>(pos - static_cast<double>(q));
        const bool upper = x >= T(0.5);
        const T t = upper ? x - T(1) : x;   // from the nearest row
        const T half = jump * T(0.5);
        step.w[0] = (t * (t - T(1))) * half;
        step.w[1] = ((T(1) - t) * (T(1) + t)) * jump;
        step.w[2] = (t * (t + T(1))) * half;
        step.w[3] = (T(1) - x) * jump;
        step.w[4] = x * jump;
        step.lineFirst = upper ? 0 : 1;
        // The row of position p is the table's row p + 1; the nearest one is
        // q, or q + 1 from the middle of the interval on.
        step.rows = rows.data() + (static_cast<size_t>(q + (upper ? 1 : 0)) * kStride + kPad);
        return step;
    }

    MinBlepTable() noexcept { build(); }

    /** Niemitalo's optimal 32x 6-point, 5th-order interpolator (z-form);
     *  y holds the samples at offsets -2..3, x the fraction after y[2]. */
    [[nodiscard]] static double refine(const double* y, double x) noexcept
    {
        const double z = x - 0.5;
        const double even1 = y[3] + y[2], odd1 = y[3] - y[2];
        const double even2 = y[4] + y[1], odd2 = y[4] - y[1];
        const double even3 = y[5] + y[0], odd3 = y[5] - y[0];
        const double c0 = even1 * 0.42685983409379380 + even2 * 0.07238123511170030
                        + even3 * 0.00075893079450573;
        const double c1 = odd1 * 0.35831772348893259 + odd2 * 0.20451644554758297
                        + odd3 * 0.00562658797241955;
        const double c2 = even1 * -0.217009177221292431 + even2 * 0.20051376594086157
                        + even3 * 0.01649541128040211;
        const double c3 = odd1 * -0.25112715343740988 + odd2 * 0.04223025992200458
                        + odd3 * 0.02488727472995134;
        const double c4 = even1 * 0.04166946673533273 + even2 * -0.06250420114356986
                        + even3 * 0.02083473440841799;
        const double c5 = odd1 * 0.08349799235675044 + odd2 * -0.04174912841630993
                        + odd3 * 0.00834987866042734;
        return ((((c5 * z + c4) * z + c3) * z + c2) * z + c1) * z + c0;
    }

    void build() noexcept
    {
        constexpr int    n       = kTaps * kCoarse + 1;   // 8193 points, kCoarse to the sample
        constexpr size_t fftSize = 131072;                // 16x n keeps cepstral aliasing low
        constexpr double pi      = std::numbers::pi_v<double>;

        // -- 1. Linear-phase BLIT: sinc cutting at the base-rate Nyquist
        //       (zeros every kCoarse points), Kaiser windowed, normalised to
        //       unit DC gain so the integrated step settles at 1.
        auto besselI0 = [](double x) noexcept {
            double sum = 1.0, term = 1.0;
            for (int k = 1; k < 200; ++k)
            {
                term *= (x / (2.0 * k)) * (x / (2.0 * k));
                sum += term;
                if (term < sum * 1e-18) break;
            }
            return sum;
        };
        std::vector<double> x(fftSize, 0.0);
        const double center = 0.5 * (n - 1);
        const double norm = besselI0(kBeta);
        double dc = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double t = (static_cast<double>(i) - center) / kCoarse;
            const double s = (std::abs(t) < 1e-9) ? 1.0 : std::sin(pi * t) / (pi * t);
            const double r = (static_cast<double>(i) - center) / center;
            const double w = besselI0(kBeta * std::sqrt(std::max(0.0, 1.0 - r * r))) / norm;
            x[static_cast<size_t>(i)] = s * w;
            dc += s * w;
        }
        for (int i = 0; i < n; ++i)
            x[static_cast<size_t>(i)] /= dc;

        // -- 2. Real cepstrum. log|X| is a real, even function of frequency,
        //       so running it through the real inverse FFT (imaginary parts
        //       zero) yields the even cepstrum directly.
        FFTReal<double> fft(fftSize);
        std::vector<double> spec(fftSize + 2);
        std::vector<double> cep(fftSize);
        fft.forward(x.data(), spec.data());

        const size_t bins = fftSize / 2 + 1;
        for (size_t k = 0; k < bins; ++k)
        {
            const double re  = spec[2 * k];
            const double im  = spec[2 * k + 1];
            // Soft floor just below the window's stopband, blended in power:
            // hard, deep corners in log|X| make the cepstrum decay like 1/q^2
            // and alias through the causal fold, which comes back as
            // percent-level error in the reconstructed step.
            constexpr double floorMag = 1e-7;
            const double mag = std::sqrt(re * re + im * im + floorMag * floorMag);
            spec[2 * k]     = std::log(mag);
            spec[2 * k + 1] = 0.0;
        }
        fft.inverse(spec.data(), cep.data());

        // -- 3. Fold onto the causal part (Hilbert relation between log
        //       magnitude and minimum phase): keep q=0 and q=N/2, double
        //       1..N/2-1, zero the anticausal half.
        for (size_t q = 1; q < fftSize / 2; ++q)
        {
            cep[q]           *= 2.0;
            cep[fftSize - q]  = 0.0;
        }

        // -- 4. Back to the spectrum, exponentiate, back to time: the
        //       minimum-phase BLIT, energy packed at the front.
        fft.forward(cep.data(), spec.data());
        for (size_t k = 0; k < bins; ++k)
        {
            const double m  = std::exp(spec[2 * k]);
            const double ph = spec[2 * k + 1];
            spec[2 * k]     = m * std::cos(ph);
            spec[2 * k + 1] = m * std::sin(ph);
        }
        fft.inverse(spec.data(), x.data());

        // -- 5. Integrate into a step on the coarse grid, settling exactly
        //       at 1 at the end of the kernel. It is 0 before the event and
        //       1 after the kernel.
        std::vector<double> coarse(static_cast<size_t>(n));
        double acc = 0.0;
        for (int i = 0; i < n; ++i)
        {
            acc += x[static_cast<size_t>(i)];
            coarse[static_cast<size_t>(i)] = acc;
        }
        const double settle = acc;
        for (double& value : coarse) value /= settle;
        auto stepAt = [&](long i) noexcept {
            if (i < 0) return 0.0;
            if (i >= n) return 1.0;
            return coarse[static_cast<size_t>(i)];
        };

        // -- 5b. The kernel as a filter (see response()): the transform of
        //       the step's derivative. The coarse step's differences are x,
        //       normalised; their transform times
        //       j theta / (1 - e^(-j theta)), theta the angle per coarse
        //       point, is the derivative's, and the refinement of step 6
        //       multiplies it by the transform of what it puts at the rows'
        //       positions for one coarse sample.
        static_assert(fftSize / kCoarse == static_cast<size_t>(kResponseGrid), "response grid");
        constexpr int refined = kPhases / kCoarse;
        std::fill(cep.begin(), cep.end(), 0.0);
        for (int i = 0; i < n; ++i)
            cep[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] / settle;
        fft.forward(cep.data(), spec.data());
        double piece[6][refined];
        for (int p = 0; p < 6; ++p)
        {
            double unit[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            unit[p] = 1.0;
            for (int s = 0; s < refined; ++s)
                piece[p][s] = refine(unit, static_cast<double>(s) / refined);
        }
        response_.assign(static_cast<size_t>(2 * kResponseBins), 0.0);
        for (int k = 0; k < kResponseBins; ++k)
        {
            const double theta = 2.0 * pi * static_cast<double>(k) / static_cast<double>(fftSize);
            // Sample p of the six is p - 2 coarse points from the interval's
            // start, and its weight lands s / refined of a point into it.
            double kr = 0.0, ki = 0.0;
            for (int p = 0; p < 6; ++p)
                for (int s = 0; s < refined; ++s)
                {
                    const double angle = -theta * (static_cast<double>(s) / refined - static_cast<double>(p - 2));
                    kr += piece[p][s] * std::cos(angle) / refined;
                    ki += piece[p][s] * std::sin(angle) / refined;
                }
            const double half = 0.5 * theta;
            const double gain = (k == 0) ? 1.0 : half / std::sin(half);
            const double dr = gain * std::cos(half), di = gain * std::sin(half);
            const double xr = spec[static_cast<size_t>(2 * k)], xi = spec[static_cast<size_t>(2 * k + 1)];
            const double ar = xr * dr - xi * di, ai = xr * di + xi * dr;
            response_[static_cast<size_t>(2 * k)] = ar * kr - ai * ki;
            response_[static_cast<size_t>(2 * k + 1)] = ar * ki + ai * kr;
        }

        // -- 6. The residual at the rows' positions: step[f + 1] holds it at
        //       point f of the grid of kPhases to the sample, for f from -1
        //       to two beyond the kernel, refined from the coarse grid.
        //       Beyond the kernel it is 0 (settled), and its last point is
        //       pinned there. The point before the event
        //       is the one the cubic through the first four gives, so that
        //       the interpolation of the first interval never reaches
        //       across the event.
        constexpr int points = kTaps * kPhases;   // intervals; the kernel's points are 0 .. points
        constexpr int ratio = kPhases / kCoarse;
        std::vector<double> step(static_cast<size_t>(points) + 4, 0.0);
        for (int f = 0; f < points; ++f)
        {
            const long i = f / ratio;
            double y[6];
            for (int k = 0; k < 6; ++k) y[k] = stepAt(i - 2 + k);
            // Every point through the interpolator, the coarse ones too: it
            // is a smoothing one (flat only up to the base band's edge), so
            // the rows are samples of one curve, not of two in turn.
            step[static_cast<size_t>(f) + 1] = refine(y, static_cast<double>(f % ratio) / ratio) - 1.0;
        }
        step[0] = 4.0 * step[1] - 6.0 * step[2] + 4.0 * step[3] - step[4];

        // -- 7. The ramp residual: the running integral of the step residual
        //       (the integral of the cubic through four neighbouring points
        //       over their middle interval). It tends to -dcDelay (the
        //       band-limited ramp lags the ideal one), so it is stored plus
        //       dcDelay, which settles exactly at 0 at the kernel's end.
        std::vector<double> ramp(static_cast<size_t>(points) + 4, 0.0);
        acc = 0.0;
        for (int f = 0; f < points; ++f)
        {
            const auto at = static_cast<size_t>(f);
            acc += (13.0 * (step[at + 1] + step[at + 2]) - (step[at] + step[at + 3])) / (24.0 * kPhases);
            ramp[at + 2] = acc;
        }
        const double delay = -acc;
        for (int f = 0; f < points; ++f)
            ramp[static_cast<size_t>(f) + 1] += delay;
        ramp[static_cast<size_t>(points) + 1] = 0.0;
        ramp[0] = 4.0 * ramp[1] - 6.0 * ramp[2] + 4.0 * ramp[3] - ramp[4];
        dcDelay_ = static_cast<T>(delay);

        // -- 8. Polyphase rows: row q + 1, tap j holds the value at
        //       j + q / kPhases, after kPad zeros.
        rows_.assign(static_cast<size_t>(kRows) * kStride + kPad, 0.0f);
        rampRows_.assign(static_cast<size_t>(kRows) * kStride + kPad, 0.0f);
        for (int q = -1; q <= kPhases + 1; ++q)
            for (int j = 0; j < kTaps; ++j)
            {
                const auto point = static_cast<size_t>(j * kPhases + q + 1);
                const auto at = static_cast<size_t>(q + 1) * kStride + kPad + static_cast<size_t>(j);
                rows_[at] = static_cast<float>(step[point]);
                rampRows_[at] = static_cast<float>(ramp[point]);
            }
    }

    /** Calls `add(j, j + frac)` for every tap j whose time j + frac precedes
     *  dcDelay(): the part of a delayed-reference correction before the
     *  delayed naive waveform reaches the event. Exact, not tabulated. */
    template <typename Add>
    void addEarly(T frac, Add add) const noexcept
    {
        if (!(frac >= T(0))) return;
        for (int j = 0; j < kTaps; ++j)
        {
            const T t = static_cast<T>(j) + frac;
            if (!(t < dcDelay_)) break;
            add(j, t);
        }
    }

    /** Adds `scale * rows(j + frac)` to store[slot + j] for every tap j, in
     *  whole groups (see addStepAt()). */
    static void addRowsAt(const std::vector<float>& rows, T* store, int slot, T scale, double frac, int liveEnd) noexcept
    {
        if (frac >= 0.0 && frac < 1.0) [[likely]]
        {
            addPrepared(prepare(rows, scale, frac), store, slot, liveEnd);
            return;
        }
        addOlderRowsAt(rows, store, slot, scale, frac, liveEnd);
    }

    /** The whole kernel of an event `part` of a sample old, times `scale`,
     *  into kernel[0 .. kTaps) (32-byte aligned). */
    static void kernelOf(const std::vector<float>& rows, T* kernel, T scale, double part) noexcept
    {
        addPrepared(prepare(rows, scale, part), kernel, 0, 0);
    }

    /** The pending part of a store extended from `liveEnd` to `end`, both
     *  rounded up to whole groups: zeros over what it gains. */
    static void extendStore(T* store, int liveEnd, int end) noexcept
    {
        constexpr int kGroup = detail::kBlepGroup<T>;
        const int live = (liveEnd + kGroup - 1) & ~(kGroup - 1);
        const int to = (end + kGroup - 1) & ~(kGroup - 1);
        if (to > live) detail::clearBlepStore(store + live, to - live);
    }

    /** addRowsAt() for an event a sample old or more (a store primed with
     *  the tails of past events): the kernel's taps from there on. An event
     *  out of range adds nothing, and the store is extended all the same. */
    DSPARK_NOINLINE static void addOlderRowsAt(const std::vector<float>& rows, T* store, int slot, T scale, double frac,
                                               int liveEnd) noexcept
    {
        extendStore(store, liveEnd, slot + kTaps);
        if (!(frac >= 1.0) || !(frac < static_cast<double>(kTaps))) return;
        const auto whole = static_cast<int>(frac);
        alignas(32) T kernel[kTaps];
        kernelOf(rows, kernel, scale, frac - static_cast<double>(whole));
        T* const first = store + slot;
        for (int j = whole; j < kTaps; ++j)
            first[j - whole] += kernel[j];
    }

    /** Adds `scale * rows(j + frac)` into the ring for every tap j. */
    static void addRowsToRing(const std::vector<float>& rows, T* ring, int head, T scale, double frac) noexcept
    {
        if (!(frac >= 0.0) || !(frac < static_cast<double>(kTaps)))
            return;
        const auto whole = static_cast<int>(frac);
        alignas(32) T kernel[kTaps];
        kernelOf(rows, kernel, scale, frac - static_cast<double>(whole));
        for (int j = whole; j < kTaps; ++j)
            ring[(head + j - whole) & (kTaps - 1)] += kernel[j];
    }

    std::vector<float> rows_;       ///< kRows rows of kPad zeros and kTaps step residuals.
    std::vector<float> rampRows_;   ///< The same for the ramp residual plus dcDelay.
    std::vector<double> response_;   ///< The kernel's response, (real, imaginary) per point of its grid.
    T dcDelay_ = T(0);
};

} // namespace dspark
