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

// Marks a double as rounded where it stands (an empty statement on its
// register), so that a sum and the difference that undoes it are both carried
// out whatever the arithmetic mode: MinBlepTable rounds a position to a whole
// number that way, which is ready sooner than a conversion to an integer and
// back. Where there is no such statement the position is converted instead.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && defined(__x86_64__) && defined(__SSE2__)
  #define DSPARK_BLEP_ROUNDED(value) __asm__ volatile("" : "+x"(value))
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && defined(__aarch64__)
  #define DSPARK_BLEP_ROUNDED(value) __asm__ volatile("" : "+w"(value))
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

/// The slots of a correction's groups whose taps take the fine part of
/// their row too (those below kBlepFineEnd), those that follow the row's
/// curvature (below kBlepQuadEnd; the rest follow its slope), and the slots
/// a correction is added over.
inline constexpr int kBlepFineEnd = blep_narrow::kBlepFineEnd;
inline constexpr int kBlepQuadEnd = blep_narrow::kBlepQuadEnd;
inline constexpr int kBlepSpan = blep_narrow::kBlepSpan;

/// One correction into the store from its slot `slot` on (see
/// blepAddTapered() in BlepKernels.inl).
template <typename T>
inline void addBlepTapered(const T* row, const float* slopes, std::ptrdiff_t curveAt, const T* fine, T halfJump,
                           T weight, T offset, int sign, T* store, int slot) noexcept
{
    DSPARK_BLEP_CALL(blepAddTapered, row, slopes, curveAt, fine, halfJump, weight, offset, sign, store, slot);
}

/// A correction of a jump of 2 Sign (see blepAddEdge() in BlepKernels.inl).
template <int Sign, typename T>
inline void addBlepEdge(const T* row, const float* slopes, std::ptrdiff_t curveAt, const T* fine, T weight, T offset,
                        T* store, int slot) noexcept
{
    DSPARK_BLEP_CALL(blepAddEdge<Sign>, row, slopes, curveAt, fine, weight, offset, store, slot);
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

/// out[k] = (level(k) + store[k]) - off for k < n, the pulse across its
/// discontinuities: the level is 1 while the phase, u0 + k * du in units of
/// the grid and wrapped, is below `edgeUnits`, and -1 from there on. The
/// rest as in sawOverBlepStore().
template <typename T>
inline void pulseOverBlepStore(T* out, const T* store, int n, std::uint64_t u0, std::uint64_t du,
                               const std::uint64_t* steps, std::uint64_t edgeUnits, T off, int lead) noexcept
{
    // A phase in units is the mantissa of the double 2 + 2 * phase.
    const std::uint64_t edge = edgeUnits | blep_narrow::kBlepTwoBits;
    DSPARK_BLEP_CALL(blepPulseOver, out, store, n, u0, du, steps, edge, off, lead);
}

/// out[k] = (level + store[k]) - off for k < n: the pulse between two of
/// its edges. `lead` as in sawOverBlepStore().
template <typename T>
inline void levelOverBlepStore(T* out, const T* store, int n, T level, T off, int lead) noexcept
{
    DSPARK_BLEP_CALL(blepLevelOver, out, store, n, level, off, lead);
}

/// Whether the wide kernels are the ones in use: always in AVX2 builds, by
/// the run-time check in x86-64 baseline builds, never elsewhere.
[[nodiscard]] inline bool blepKernelsWide() noexcept
{
#if defined(DSPARK_BLEP_WIDE)
    return true;
#elif defined(DSPARK_BLEP_WIDE_DISPATCHED)
    return simd::isRuntimeDispatchActive();
#else
    return false;
#endif
}

/// The store moved back by `shift` slots, `live` of them, and cleared
/// behind them; and its first `slots` slots cleared (whole groups: see
/// blepMoveBack() and blepClear()). With the wide kernels' own registers
/// where those are in use (a library copy with wider ones, waiting for the
/// slots just written, holds them back); with the library's copy and fill
/// elsewhere, which there cost less than a loop of narrow registers.
template <typename T>
inline void moveBackBlepStore(T* store, int shift, int live) noexcept
{
#if defined(DSPARK_BLEP_WIDE) || defined(DSPARK_BLEP_WIDE_DISPATCHED)
    if (blepKernelsWide())
    {
        blep_avx2::blepMoveBack(store, shift, live);
        return;
    }
#endif
    std::copy_n(store + shift, static_cast<size_t>(live), store);
    std::fill_n(store + live, static_cast<size_t>(shift), T(0));
}

template <typename T>
inline void clearBlepStore(T* store, int slots) noexcept
{
#if defined(DSPARK_BLEP_WIDE) || defined(DSPARK_BLEP_WIDE_DISPATCHED)
    if (blepKernelsWide())
    {
        blep_avx2::blepClear(store, slots);
        return;
    }
#endif
    std::fill_n(store, static_cast<size_t>(slots), T(0));
}

/// out[k] = value for k < n.
template <typename T>
inline void fillBlep(T* out, int n, T value) noexcept
{
    DSPARK_BLEP_CALL(blepFill, out, n, value);
}

/// out[k] = src[k] for k < n, the two apart.
template <typename T>
inline void copyBlep(T* out, const T* src, int n) noexcept
{
    DSPARK_BLEP_CALL(blepCopy, out, src, n);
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
 * - **256 sub-sample rows, each with its slope and its curvature.** The
 *   minimum-phase step is built on a grid of 64 positions per sample (a
 *   2^17 FFT) and refined to 256 with Niemitalo's optimal 6-point, 5th-order
 *   interpolator for 32x oversampled data; row q holds the residual at
 *   j + q / kPhases for every tap j, and beside it what the residual moves
 *   by from that row to the next ones: its slope (half the difference
 *   between the rows on either side) and its curvature (half the second
 *   difference). A correction reads the row nearest its position and moves
 *   it along both, which is the parabola through that row and its two
 *   neighbours. The step is band-limited to the base Nyquist, far below
 *   that grid's, so the parabola leaves less error than the 2048 linearly
 *   interpolated rows it replaces. The residual decays along the kernel,
 *   and with it what the curvature adds: past the first 96 slots a
 *   correction is added to it follows the slope alone, inside the same
 *   error. The slopes and curvatures are small beside the taps, so they
 *   are kept in float in the double table too: what that rounds is 200 dB
 *   under the step.
 * - **One row per correction, the same instructions wherever it falls.**
 *   The differences between rows are worked out once, in double, when the
 *   table is built, not at every discontinuity: a correction reads a
 *   kilobyte and a half (two in double). Everything is kept at twice its
 *   value (an exact scaling), so the jump of 2 that every discontinuity of
 *   a free-running saw, pulse or triangle makes adds or takes away the row
 *   itself: a tap costs two products and two sums where the curvature
 *   counts and one product and two sums where it does not, against two
 *   products and three sums for a line between two rows. Nothing in it
 *   depends on which side of the row the position lies.
 * - **Corrections of exactly the discontinuity's amplitude.** A tap is the
 *   nearest row's value times the jump, plus the slope and the curvature
 *   with the position's weights: no correction is scaled by a rounding of
 *   its own, which would be a gain changing from one discontinuity to the
 *   next (noise under a float waveform, and most of all under an
 *   integrated one).
 * - **Float rows that are not 256 roundings.** A row of float is the value
 *   rounded to 24 bits, the same rounding for every discontinuity that
 *   lands on it: with 256 rows instead of 2048, that error would gather in
 *   an eighth of the components. The first 16 taps of every row, where
 *   the residual is large, keep what the rounding left out in a second
 *   float, and a correction adds its row's.
 * - **Rows whose taps add up to what they should, for a waveform that
 *   integrates.** The taps of a row add up to the area between the
 *   band-limited step and the ideal one, which moves by exactly the row's
 *   position. The kernel as designed misses that by up to 1.3e-7, by more
 *   at some sub-sample positions than at others, and a waveform that
 *   integrates its discontinuities (the triangle) turns the difference
 *   into a component at the rate those positions cycle at. addStepAt()
 *   with `exactTotal` adds, with the row, what brings its taps to their
 *   total: a correction of that size over the first 16, 11 to 24 dB off
 *   the triangle's worst inharmonic component. It moves a little of what
 *   lies under a waveform below 1 kHz up to a few kilohertz, which only an
 *   integrator gains from: without it the kernel is as designed.
 * - **Less than half the table.** 0.45 MB in float (0.59 MB in double)
 *   against the megabyte (two) of the 2048 rows, and 0.39 MB (0.53 MB) for
 *   the ramp's against as much again.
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
 *           double precision internally; the rows are stored in T.
 */
template <typename T>
class MinBlepTable
{
    static_assert(std::is_floating_point_v<T>, "MinBlepTable requires float or double");

public:
    /// Correction span in base-rate samples (power of two, ring-buffer friendly).
    static constexpr int kTaps = 128;
    /// Sub-sample resolution: rows per sample, each with its slope and curvature.
    static constexpr int kPhases = 256;
    /// Sub-sample positions per output sample (the same resolution).
    static constexpr int kOversample = kPhases;
    /// Points of the residual's domain [0, kTaps] at that resolution.
    static constexpr int kTableSize = kTaps * kOversample + 1;
    /// Slots addStepAt() may rewrite beyond the last one of a correction
    /// (see addStepAt()).
    static constexpr int kStoreMargin = detail::kBlepSpan - kTaps;
    /// Highest frequency response() covers, in cycles per sample: beyond
    /// the end of the kernel's transition band.
    static constexpr double kResponseEnd = 0.5625;

    /** @brief A correction ready to be added: where its row is and how far
     *         from it the position lies (see prepareStep()). */
    struct Step
    {
        const T* rows;   ///< Tap 0 of the row nearest the position.
        const float* slopes; ///< Tap 0 of that row's slopes (its curvatures follow them).
        const T* fine;   ///< Tap 0 of that row's fine part (null where the table keeps none).
        T half;          ///< Half the discontinuity's amplitude (the rows are kept at twice the residual).
        T weight;        ///< The position's distance from the row, in rows, times half the amplitude.
        T offset;        ///< That distance (-0.5 .. 0.5).
        int sign;        ///< 1 or -1 for a jump of 2 or -2, 0 for any other (see detail::addBlepTapered()).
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
        const Step step = prepare(stepRows(), T(1), static_cast<double>(t) - static_cast<double>(whole));
        T slope = static_cast<T>(step.slopes[whole]);
        if (whole < detail::kBlepQuadEnd)
        {
            const T curve = step.offset * static_cast<T>(step.slopes[kCurveAt + whole]);
            slope += curve;
        }
        T part = step.weight * slope;
        if (step.fine != nullptr && whole < detail::kBlepFineEnd) part += step.half * step.fine[whole];
        return step.half * step.rows[whole] + part;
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
        addRowsToRing(stepRows(), ring, head, jump, static_cast<double>(frac));
    }

    /**
     * @brief addStep() into consecutive slots of a linear store: adds
     *        `jump * residual(j + frac)` to `store[slot + j]` for every tap j.
     *
     * The form for a store kept linear from its head, as Oscillator keeps
     * its own. The slots are rewritten in whole registers of the kernels in
     * use counted from `store[0]` (16 or 32 bytes), so that every later load
     * of them matches the instruction that stored it, and as many registers
     * for every correction: the store must reach kStoreMargin slots beyond
     * `slot + kTaps`, and what the registers hold outside the kTaps slots is
     * written back with its value unchanged. Keep slot 0 on a 32-byte
     * boundary and no register straddles a cache line.
     *
     * A correction's taps follow their row's curvature or its slope alone
     * according to the group they fall in (see the class description), so
     * their last bits depend on `slot` modulo a group; residual() is the
     * slot-0 form.
     *
     * @param store Slot 0 of the store.
     * @param slot  Slot of the output sample the correction starts at (>= 0).
     * @param jump  Signed discontinuity amplitude (new value minus old).
     * @param frac  Time from the event to that output sample, in samples
     *              (>= 0; ages of kTaps or more add nothing).
     * @param exactTotal For a waveform that integrates its discontinuities:
     *              adds, over the correction's first 16 taps, what the
     *              kernel as designed leaves its taps short of the area
     *              between the band-limited step and the ideal one (up to
     *              1.3e-7 of the jump, by more at some sub-sample positions
     *              than at others). An integrator turns that into a
     *              component at the rate the positions cycle at; with it
     *              gone the triangle's worst inharmonic component falls by
     *              11 to 24 dB. Under a waveform that does not integrate,
     *              the same addition moves a little of what lies below
     *              1 kHz up to a few kilohertz: leave it off there.
     */
    void addStepAt(T* store, int slot, T jump, double frac, bool exactTotal = false) const noexcept
    {
        addRowsAt(exactTotal ? exactStepRows() : stepRows(), store, slot, jump, frac);
    }

    /**
     * @brief addStepAt() for a jump of 2 Sign (Sign 1 or -1), the sign known
     *        where it is called: every discontinuity of a free-running saw,
     *        pulse or triangle. The same correction, by a path that holds no
     *        test of the sign, which a caller adding rises and falls in turn
     *        would see change its answer at every discontinuity.
     */
    template <int Sign>
    void addEdgeAt(T* store, int slot, double frac, bool exactTotal = false) const noexcept
    {
        static_assert(Sign == 1 || Sign == -1, "a jump of 2 or -2");
        const Rows rows = exactTotal ? exactStepRows() : stepRows();
        if (frac >= 0.0 && frac < 1.0) [[likely]]
        {
            const Step step = prepare(rows, T(2 * Sign), frac);
            detail::addBlepEdge<Sign>(step.rows, step.slopes, static_cast<std::ptrdiff_t>(kCurveAt), step.fine,
                                      step.weight, step.offset, store, slot);
            return;
        }
        addOlderRowsAt(rows, store + slot, T(2 * Sign), frac);
    }

    /**
     * @brief The correction of a discontinuity of amplitude @p jump that
     *        occurred @p frac samples (0 <= frac < 1) before its first slot,
     *        ready for addPrepared().
     *
     * Splitting addStepAt() in two lets a caller with several corrections to
     * add work out all of them first: the weight takes a chain of operations
     * that the additions would otherwise wait for one after another.
     * @p exactTotal as in addStepAt().
     */
    [[nodiscard]] Step prepareStep(T jump, double frac, bool exactTotal = false) const noexcept
    {
        return prepare(exactTotal ? exactStepRows() : stepRows(), jump, frac);
    }

    /** @brief Adds a correction from prepareStep() from `store[slot]` on (see
     *         addStepAt() for the store). */
    static void addPrepared(const Step& step, T* store, int slot) noexcept
    {
        detail::addBlepTapered(step.rows, step.slopes, static_cast<std::ptrdiff_t>(kCurveAt), step.fine, step.half,
                               step.weight, step.offset, step.sign, store, slot);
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
        addRowsToRing(stepRows(), ring, head, jump, static_cast<double>(frac));
        addEarly(frac, [&](int j, T) noexcept { ring[(head + j) & (kTaps - 1)] += jump; });
    }

    /** @brief addDelayedStep() into consecutive slots (see addStepAt()). */
    void addDelayedStepAt(T* store, int slot, T jump, double frac) const noexcept
    {
        addRowsAt(stepRows(), store, slot, jump, frac);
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
        addRowsToRing(rampRows(), ring, head, slopeJump, static_cast<double>(frac));
        const T delay = dcDelay_;
        addEarly(frac, [&](int j, T t) noexcept { ring[(head + j) & (kTaps - 1)] += slopeJump * (t - delay); });
    }

    /** @brief addDelayedRamp() into consecutive slots (see addStepAt()). */
    void addDelayedRampAt(T* store, int slot, T slopeJump, double frac) const noexcept
    {
        addRowsAt(rampRows(), store, slot, slopeJump, frac);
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
    /// Zeros kept before the first tap of every run of taps: a group that
    /// begins before the first slot of a correction reads them, and so does
    /// one that ends beyond its last slot (the zeros before the next run).
    static constexpr int kPad = 8;
    /// Samples from one row's taps to the next row's.
    static constexpr int kStride = kTaps + kPad;
    /// Beside its taps a row has their slopes and the curvatures of the
    /// first kCurveTaps of them, in float, each run after kPad zeros. From a
    /// row's slopes to its curvatures, and to the next row's slopes.
    static constexpr int kCurveTaps = detail::kBlepQuadEnd;
    static constexpr int kCurveAt = kTaps + kPad;
    static constexpr int kSlopeStride = kCurveAt + kCurveTaps + kPad;
    /// Rows: the sub-sample positions 0 .. kPhases, the nearest to any
    /// position.
    static constexpr int kRows = kPhases + 1;

    /// Taps of every row that have a fine part, and samples from one row of
    /// those to the next: the taps between kPad zeros on either side.
    static constexpr int kFineTaps = 16;
    static constexpr int kFineStride = kFineTaps + 2 * kPad;
    static_assert(kFineTaps + kPad <= detail::kBlepFineEnd, "the fine taps fit the groups that take them");

    /// The rows of a table: tap 0 of row 0 after its zeros, and the same of
    /// its slopes and of the fine parts (null where there are none).
    struct Rows
    {
        const T* taps;
        const float* slopes;
        const T* fine;
    };
    [[nodiscard]] Rows stepRows() const noexcept
    {
        return { rows_.data() + kPad, slopes_.data() + kPad, lowRows_.empty() ? nullptr : lowRows_.data() + kPad };
    }
    [[nodiscard]] Rows exactStepRows() const noexcept
    {
        return { rows_.data() + kPad, slopes_.data() + kPad, exactRows_.data() + kPad };
    }
    [[nodiscard]] Rows rampRows() const noexcept
    {
        return { rampRows_.data() + kPad, rampSlopes_.data() + kPad, nullptr };
    }

    /** The row nearest the position `pos` (0 .. kPhases, in rows) and, in
     *  `t`, the position from it (-0.5 .. 0.5). */
    [[nodiscard]] static int nearestRow(double pos, double& t) noexcept
    {
#if defined(DSPARK_BLEP_ROUNDED)
        // 1.5 * 2^52 leaves a double no room for a fraction: the sum is the
        // nearest whole number, and the difference takes it back.
        double whole = pos + 6755399441055744.0;
        DSPARK_BLEP_ROUNDED(whole);
        whole -= 6755399441055744.0;
        t = pos - whole;
        return static_cast<int>(whole);
#else
        const int nearest = static_cast<int>(pos + 0.5);
        t = pos - static_cast<double>(nearest);
        return nearest;
#endif
    }

    /**
     * The correction of an event `part` of a sample old (0 <= part < 1) and
     * amplitude `jump`: the row nearest its sub-sample position (known
     * before anything else, so that its loads wait for nothing), the
     * position's distance from that row and the distance times the jump
     * (see detail::addBlepTapered()). A product of two values and two
     * conversions, with no product inside a sum for a compiler to fuse: the
     * same rounding in every caller.
     */
    [[nodiscard]] static Step prepare(const Rows& rows, T jump, double part) noexcept
    {
        Step step;
        double t = 0.0;
        const int nearest = nearestRow(part * kPhases, t);
        step.rows = rows.taps + static_cast<std::ptrdiff_t>(nearest) * kStride;
        step.slopes = rows.slopes + static_cast<std::ptrdiff_t>(nearest) * kSlopeStride;
        step.fine = rows.fine != nullptr ? rows.fine + static_cast<std::ptrdiff_t>(nearest) * kFineStride : nullptr;
        // Half a power of two times the jump: exact.
        step.half = jump * T(0.5);
        step.weight = static_cast<T>(static_cast<double>(step.half) * t);
        step.offset = static_cast<T>(t);
        step.sign = (jump == T(2)) ? 1 : (jump == T(-2)) ? -1 : 0;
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
        double dcWeight = 0.0;
        for (int p = 0; p < 6; ++p)
        {
            double unit[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            unit[p] = 1.0;
            for (int s = 0; s < refined; ++s)
            {
                piece[p][s] = refine(unit, static_cast<double>(s) / refined);
                dcWeight += piece[p][s] / refined;
            }
        }
        response_.assign(static_cast<size_t>(2 * kResponseBins), 0.0);
        // At DC the factor j theta / (1 - exp(-j theta)) tends to one.
        // Start the quotient at bin one so even a speculative division
        // has a nonzero denominator. The imaginary part at DC stays zero.
        response_[0] = spec[0] * dcWeight;
        for (int k = 1; k < kResponseBins; ++k)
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
            const double gain = half / std::sin(half);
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

        // -- 8. Polyphase rows: row q, tap j holds twice the value at
        //       j + q / kPhases, and beside it twice its slope and its
        //       curvature from one row to the next: the difference between
        //       the points on either side and their second difference,
        //       worked out here in double (see the class description).
        const auto fill = [](std::vector<T>& rows, std::vector<float>& slopes, const std::vector<double>& curve) noexcept {
            rows.assign(static_cast<size_t>(kRows) * kStride + kPad, T(0));
            slopes.assign(static_cast<size_t>(kRows) * kSlopeStride, 0.0f);
            for (int q = 0; q <= kPhases; ++q)
            {
                T* const row = rows.data() + static_cast<size_t>(q) * kStride + kPad;
                float* const slope = slopes.data() + static_cast<size_t>(q) * kSlopeStride + kPad;
                for (int j = 0; j < kTaps; ++j)
                {
                    const auto point = static_cast<size_t>(j * kPhases + q + 1);
                    const double before = curve[point - 1], value = curve[point], after = curve[point + 1];
                    // Twice the residual (see detail::addBlepTapered()): the
                    // slope is the difference across two rows, the curvature
                    // the second difference.
                    row[j] = static_cast<T>(2.0 * value);
                    slope[j] = static_cast<float>(after - before);
                    if (j < kCurveTaps) slope[kCurveAt + j] = static_cast<float>((after - value) - (value - before));
                }
            }
        };
        fill(rows_, slopes_, step);
        fill(rampRows_, rampSlopes_, ramp);

        // -- 9. The fine part of the step's rows. What a row of float leaves
        //       out of its first taps; and what brings a row to its total
        //       (see addStepAt()): the taps of the residual at a
        //       position add up to a constant plus the position, and what a
        //       row is off by comes out of its first taps with a smooth
        //       shape, a fall of 12 taps through the binomial of 5.
        double shape[kFineTaps] = {};
        {
            static constexpr double kBinomial[5] = { 1.0, 4.0, 6.0, 4.0, 1.0 };
            static_assert(12 + 5 - 1 == kFineTaps, "the shape's taps");
            double sum = 0.0;
            for (int i = 0; i < 12; ++i)
            {
                const double fall = std::cos(0.5 * pi * i / 12.0);
                for (int b = 0; b < 5; ++b)
                {
                    shape[i + b] += fall * fall * kBinomial[b];
                    sum += fall * fall * kBinomial[b];
                }
            }
            for (double& s : shape) s /= sum;
        }
        double total[kRows];
        double level = 0.0;
        for (int q = 0; q <= kPhases; ++q)
        {
            double sum = 0.0;
            for (int j = 0; j < kTaps; ++j)
                sum += step[static_cast<size_t>(j * kPhases + q + 1)];
            total[q] = sum;
            if (q < kPhases) level += sum - static_cast<double>(q) / kPhases;
        }
        level /= kPhases;

        if constexpr (sizeof(T) == sizeof(float))
            lowRows_.assign(static_cast<size_t>(kRows) * kFineStride, T(0));
        exactRows_.assign(static_cast<size_t>(kRows) * kFineStride, T(0));
        for (int q = 0; q <= kPhases; ++q)
        {
            const double off = total[q] - (level + static_cast<double>(q) / kPhases);
            for (int j = 0; j < kFineTaps; ++j)
            {
                const double value = 2.0 * step[static_cast<size_t>(j * kPhases + q + 1)];
                const double left = value - static_cast<double>(static_cast<T>(value));
                const auto at = static_cast<size_t>(q) * kFineStride + kPad + static_cast<size_t>(j);
                if constexpr (sizeof(T) == sizeof(float))
                    lowRows_[at] = static_cast<T>(left);
                exactRows_[at] = static_cast<T>(left - 2.0 * off * shape[j]);
            }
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
    static void addRowsAt(const Rows& rows, T* store, int slot, T scale, double frac) noexcept
    {
        if (frac >= 0.0 && frac < 1.0) [[likely]]
        {
            addPrepared(prepare(rows, scale, frac), store, slot);
            return;
        }
        addOlderRowsAt(rows, store + slot, scale, frac);
    }

    /** The whole kernel of an event `part` of a sample old, times `scale`,
     *  into kernel[0 .. kBlepSpan) (32-byte aligned, zeroed here). */
    static void kernelOf(const Rows& rows, T* kernel, T scale, double part) noexcept
    {
        std::fill_n(kernel, detail::kBlepSpan, T(0));
        addPrepared(prepare(rows, scale, part), kernel, 0);
    }

    /** addRowsAt() for an event a sample old or more (a store primed with
     *  the tails of past events): the kernel's taps from there on. */
    DSPARK_NOINLINE static void addOlderRowsAt(const Rows& rows, T* first, T scale, double frac) noexcept
    {
        if (!(frac >= 1.0) || !(frac < static_cast<double>(kTaps))) return;
        const auto whole = static_cast<int>(frac);
        alignas(32) T kernel[detail::kBlepSpan];
        kernelOf(rows, kernel, scale, frac - static_cast<double>(whole));
        for (int j = whole; j < kTaps; ++j)
            first[j - whole] += kernel[j];
    }

    /** Adds `scale * rows(j + frac)` into the ring for every tap j. */
    static void addRowsToRing(const Rows& rows, T* ring, int head, T scale, double frac) noexcept
    {
        if (!(frac >= 0.0) || !(frac < static_cast<double>(kTaps)))
            return;
        const auto whole = static_cast<int>(frac);
        alignas(32) T kernel[detail::kBlepSpan];
        kernelOf(rows, kernel, scale, frac - static_cast<double>(whole));
        for (int j = whole; j < kTaps; ++j)
            ring[(head + j - whole) & (kTaps - 1)] += kernel[j];
    }

    std::vector<T> rows_;       ///< kRows rows of kPad zeros and kTaps step residuals.
    std::vector<float> slopes_; ///< Their slopes and curvatures (see kSlopeStride).
    std::vector<T> rampRows_;   ///< The same for the ramp residual plus dcDelay,
    std::vector<float> rampSlopes_;   ///< and its slopes and curvatures.
    std::vector<T> lowRows_;    ///< What the float rows leave out of their first kFineTaps taps (float only).
    std::vector<T> exactRows_;  ///< The same plus what brings each row's taps to their total (see addStepAt()).
    std::vector<double> response_;   ///< The kernel's response, (real, imaginary) per point of its grid.
    T dcDelay_ = T(0);
};

} // namespace dspark

#undef DSPARK_BLEP_ROUNDED
