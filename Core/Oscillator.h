// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

#pragma once

/**
 * @file Oscillator.h
 * @brief Band-limited oscillator: table-minBLEP waveforms (PolyBLEP optional).
 *
 * Header-only C++20 oscillator for audio-rate synthesis and LFO duty. Saw and
 * square discontinuities are corrected with the shared minimum-phase
 * band-limited step table (MinBlepTable) by default, or with a 2-point
 * PolyBLEP when setAntiAliasing() selects it (LFO duty, where the minBLEP's
 * band-limited overshoot is unwanted). The triangle is the leaky integral of
 * the square (analog-style curve): of the minBLEP square, or under PolyBLEP
 * the curve itself smoothed by a kernel two samples wide, shaped by the
 * pitch so that its zero falls on the loudest alias; or, with
 * setTriangleShape(), straight segments whose corners are corrected as
 * band-limited changes of slope (a parabolic-kernel PolyBLAMP, or the
 * table's minBLAMP). Hard sync takes the minBLEP by default, whose causal
 * kernel survives the arbitrary jump amplitudes sync creates, or the 2-point
 * kernels of the free-running waveforms when setSyncAntiAliasing() selects
 * them (less work, and the saw, square and linear triangle inside [-1, 1]).
 *
 * Features:
 * - Sine / Saw / Square / Triangle, band-limited. Worst inharmonic component
 *   below 20 kHz, saw and pulse from 110 Hz to 14 kHz at 44.1 and 48 kHz:
 *   minBLEP -143 dB or better (double; measured on exact-bin pitches),
 *   against PolyBLEP's -59 dB at 110 Hz falling to -23 dB at 7 kHz.
 * - Pulse-width modulation of the Square (setPulseWidth()): both edges of
 *   every cycle are band-limited, including the case where they fall inside
 *   one sample interval, and a width change that moves the falling edge
 *   across the current phase is itself corrected as a band-limited edge. The
 *   pulse is AC-coupled (zero mean at every width), like an analog
 *   oscillator's output stage.
 * - Hard sync with table-minBLEP correction: saw, square and triangle -139 dB
 *   or better (220 Hz .. 2.5 kHz masters, ratios 1.5 .. 4.3). The synced
 *   sine's slope change is corrected too (minimum-phase band-limited ramp):
 *   -160 dB at 220 Hz x 1.5, -111 dB at 880 Hz x 1.5, and -47 dB at
 *   2.5 kHz x 4.3, where its higher-order discontinuities remain.
 * - Phase, increments and edge times in double whatever T, and the triangle
 *   integrator too (framework rule for recursive state). The phase and its
 *   increment are kept on a grid of 2^-52 of a cycle (1.1e-11 Hz at 48 kHz),
 *   on which the accumulator is exact: it carries no rounding error however
 *   long it runs.
 * - processBlock() writes the stretches between discontinuities in closed
 *   form with vector kernels and returns what getNextSample() returns, bit
 *   for bit.
 * - A table-minBLEP note that holds its pitch and width, with few enough
 *   harmonics below the end of the correction kernel's transition band, is
 *   written as the sum of them: the samples the corrections give, to their
 *   stopband, for less than they cost at those pitches and with no aliasing
 *   left. It goes back to the corrections at the first change.
 * - Pitch can change every sample: setFrequency() is cheap for every
 *   waveform (the triangle's normalization follows its increment by a
 *   first-order update, re-solved exactly beyond 0.1% of change).
 * - Zero allocations after prepare(); the shared minBLEP table builds once there.
 *
 * Dependencies: DspMath.h, AudioSpec.h, AudioBuffer.h, MinBlepTable.h
 * (and through it SimdOps.h and detail/BlepKernels.inl).
 */

#include "DspMath.h"
#include "AudioSpec.h"
#include "AudioBuffer.h"
#include "MinBlepTable.h"

#include <cmath>
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

// Keeps the per-sample loop of processBlock() out of line, so that
// getNextSample() has one call site in this header and a caller's own loop
// over it is inlined as before. Locally defined and guarded, the same way
// Core/Biquad.h spells it.
#ifndef DSPARK_NOINLINE
  #if defined(_MSC_VER)
    #define DSPARK_NOINLINE __declspec(noinline)
  #elif defined(__GNUC__) || defined(__clang__)
    #define DSPARK_NOINLINE __attribute__((noinline))
  #else
    #define DSPARK_NOINLINE
  #endif
#endif

// The two-line accessors of the correction store, always inside their callers.
#if defined(_MSC_VER)
  #define DSPARK_OSC_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
  #define DSPARK_OSC_INLINE inline __attribute__((always_inline))
#else
  #define DSPARK_OSC_INLINE inline
#endif

// MSVC decides about getNextSample() by its size and leaves polyBlep() as a
// call (two per sample of a PolyBLEP pulse). There both are
// forced into their callers, and the minBLEP path stays a function of its
// own so that what is inlined into a caller's loop remains small. GCC and
// Clang inline all three by themselves until the code grows past their
// limits, and then leave a call in every sample: there getNextSample() and
// the minBLEP path are forced into their callers (DSPARK_OSC_GNU_INLINE).
// setFrequency() is forced into its caller on every compiler for the same
// reason: a pitch that moves every sample runs it every sample, and a few
// statements more in it left a call there (GCC at -O2, MSVC).
#if defined(_MSC_VER) && !defined(__clang__)
  #define DSPARK_OSC_OUTLINE DSPARK_NOINLINE
  #define DSPARK_OSC_MSVC_INLINE __forceinline
  #define DSPARK_OSC_GNU_INLINE
#else
  #define DSPARK_OSC_OUTLINE
  #define DSPARK_OSC_MSVC_INLINE inline
  #define DSPARK_OSC_GNU_INLINE __attribute__((always_inline))
#endif

// Marks a value as rounded here: the compiler may not fuse the product that
// made it with a later sum (see Oscillator::TriangleState). An empty
// statement on the value's register where the compiler takes one, a pass
// through memory on other GCC targets, nothing where products and sums are
// only fused inside one expression.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) \
    && (defined(__x86_64__) || defined(__i386__)) && defined(__SSE2__)
  #define DSPARK_OSC_ROUNDED(value) __asm__ volatile("" : "+x"(value))
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && defined(__aarch64__)
  #define DSPARK_OSC_ROUNDED(value) __asm__ volatile("" : "+w"(value))
#elif defined(__GNUC__) && !defined(__clang__)
  #define DSPARK_OSC_ROUNDED(value) do { volatile double held = (value); (value) = held; } while (false)
#else
  #define DSPARK_OSC_ROUNDED(value) static_cast<void>(value)
#endif
// Where the PolyBLEP vector kernels run and a compiler may fuse a product
// with a sum across statements: x86 with GCC or Clang.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) \
    && (defined(__x86_64__) || defined(__i386__)) && defined(__SSE2__)
  #define DSPARK_OSC_X86_KERNELS 1
#endif
// Where the PolyBLEP vector kernels run with two doubles to a register: Clang
// on Apple's cores (elsewhere two lanes cost more than the per-sample
// formula's branches). There the per-sample formula fuses each square with
// the sum after it, as the kernels do: what Clang makes of the expression
// whole by default, held whatever the flags (see polyBlep()).
#if defined(__clang__) && !defined(_MSC_VER) && defined(__APPLE__) && defined(__aarch64__)
  #define DSPARK_OSC_APPLE_KERNELS 1
#endif
// Use the original extrema to check both the vector step and the tail.
#if defined(__GNUC__) && !defined(__clang__) && defined(__aarch64__) && defined(DSPARK_SIMD_NEON)
  #define DSPARK_OSC_NEON_LIMITS 1
#endif
// Clang on x64 can evaluate the linear triangle's reciprocal even at
// zero pitch. The AVX2 build reuses the guarded period and keeps the
// table loop out of the one-sample path. The baseline build counts
// samples in bounded spans and divides only at a corner.
#if defined(__clang__) && defined(__x86_64__) && !defined(_MSC_VER)
  #if defined(__AVX2__) && defined(__FMA__)
    #define DSPARK_OSC_LINE_PERIOD 1
  #else
    #define DSPARK_OSC_LINE_SPAN 1
  #endif
#endif
// The four-lane kernels can check a whole block without scalar extrema.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(DSPARK_SIMD_SSE2)
  #define DSPARK_OSC_AVX2_LIMITS 1
#endif

// The correction uses the same side of the falling edge as the level.
// Select the measured instruction order and block kernels once per build.
#if defined(DSPARK_OSC_AVX2_LIMITS)
  #define DSPARK_OSC_PULSE_AVX2 1
#elif defined(DSPARK_OSC_X86_KERNELS) && defined(__x86_64__)
  #if defined(__clang__) && defined(__AVX2__) && defined(__FMA__)
    #define DSPARK_OSC_PULSE_AVX2 1
    #define DSPARK_OSC_PULSE_CLANG_AVX2 1
  #elif defined(__clang__)
    #define DSPARK_OSC_PULSE_CLANG_BASE 1
  #elif !defined(__AVX2__) || !defined(__FMA__)
    #define DSPARK_OSC_PULSE_GCC_BASE 1
  #endif
#elif defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64) && !defined(_M_ARM64EC)
  #define DSPARK_OSC_PULSE_MSVC 1
#elif defined(__clang__) && !defined(_MSC_VER) && defined(__aarch64__) && !defined(__APPLE__)
  #define DSPARK_OSC_PULSE_CLANG_ARM 1
#endif

#if defined(DSPARK_OSC_PULSE_CLANG_BASE) || defined(DSPARK_OSC_PULSE_MSVC)
  #define DSPARK_OSC_PULSE_PREVIOUS_LEVEL 1
#endif
#if defined(DSPARK_OSC_PULSE_PREVIOUS_LEVEL) || defined(DSPARK_OSC_PULSE_GCC_BASE)
  #define DSPARK_OSC_PULSE_SAVE_LAST 1
#endif
#if defined(DSPARK_OSC_PULSE_SAVE_LAST) || defined(DSPARK_OSC_PULSE_AVX2)
  #define DSPARK_OSC_PULSE_VECTOR_WINDOWS 1
#endif
#if defined(DSPARK_OSC_NEON_LIMITS) || defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
  #define DSPARK_OSC_PULSE_FRACTION 1
#endif
#if defined(DSPARK_OSC_PULSE_CLANG_ARM)
  #define DSPARK_OSC_PULSE_HINT [[unlikely]]
#else
  #define DSPARK_OSC_PULSE_HINT
#endif

// Where processBlock() with frequencies writes the PolyBLEP saw and pulse by
// the vector kernels (x86, Apple's cores), the per-sample formula on the
// grid's units, which only some pitches take there, is a function of its own
// (Oscillator::renderMovingPolySteps()): inlined, it gave the kernels' caller
// a frame of 1.4 kB aligned to 32 bytes, and the pulse's blocks of 16
// samples ran 5 to 10 % slower. Elsewhere it is the only path and is forced
// in line, as it was written.
#if defined(DSPARK_OSC_APPLE_KERNELS) || defined(DSPARK_SIMD_SSE2)
  #define DSPARK_OSC_STEPS_OUTLINE DSPARK_NOINLINE
#else
  #define DSPARK_OSC_STEPS_OUTLINE DSPARK_OSC_GNU_INLINE
#endif
// The kernels' loop of the same (Oscillator::renderMovingPolyBlocks()) is a
// function of its own on Apple's cores, where most pitches take the
// per-sample formula: with the loop in their caller, the steps paid its
// frame on every call, and the saw and pulse in blocks of 16 ran 5 to 10 %
// slower. Elsewhere the kernels take most pitches and the loop is forced in
// line: a function of its own cost them 1 to 5 % in blocks of 16 on x64 (8 %
// in a few cells on one processor).
#if defined(DSPARK_OSC_APPLE_KERNELS)
  #define DSPARK_OSC_BLOCKS_INLINE DSPARK_NOINLINE
#else
  #define DSPARK_OSC_BLOCKS_INLINE DSPARK_OSC_GNU_INLINE
#endif
// How renderPoly() is laid out, by the build (each measured against the
// others): processBlock()'s own loop over a PolyBLEP block in a function of
// its own, reached by a tail call, except on MSVC, where it ran faster in
// line; the triangle's block in a function of its own too wherever the
// saw's and the pulse's per-sample loops are in line there (every such build
// but x86 with the AVX2 kernels, see DSPARK_OSC_UNITS_APART). The triangle's
// loop keeps its registers, and the other waveforms' loops theirs (they ran
// slower with the triangle's curve in the same function).
#if defined(_MSC_VER) && !defined(__clang__)
  #define DSPARK_OSC_QUIET_APART 0
#else
  #define DSPARK_OSC_QUIET_APART 1
#endif
#if DSPARK_OSC_QUIET_APART \
    && !((defined(__x86_64__) || defined(__i386__)) && (defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)))
  #define DSPARK_OSC_TRIANGLE_APART 1
#else
  #define DSPARK_OSC_TRIANGLE_APART 0
#endif
// getNextSample()'s PolyBLEP triangle works the sample next to an edge out
// in a function of its own on MSVC (Oscillator::triangleEdgeSample()): with
// the kernel in line there, a caller's loop of setFrequency() and
// getNextSample() loaded the kernel's constants again on every sample of
// every waveform (5 to 6 % of the sine's sample). GCC and Clang keep it in
// line: apart, the triangle's own sample cost up to a fifth more at high
// pitches and no other waveform gained.
#if defined(_MSC_VER) && !defined(__clang__)
  #define DSPARK_OSC_EDGE_APART 1
#else
  #define DSPARK_OSC_EDGE_APART 0
#endif
// Where the PolyBLEP block by the per-sample formula on the phase in units
// goes (see polyLoopUnits()): in line in renderPolyOf(), except on MSVC,
// where it ran faster in a function of its own (renderPolyUnits()) for every
// waveform (2), and for the saw and the pulse in x86 builds with the AVX2
// kernels (1): there those blocks are mostly the kernels', and the loop in
// line made renderPoly() keep more registers for every way through it.
#if defined(_MSC_VER) && !defined(__clang__)
  #define DSPARK_OSC_UNITS_APART 2
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2))
  #define DSPARK_OSC_UNITS_APART 1
#else
  #define DSPARK_OSC_UNITS_APART 0
#endif
// Whether the PolyBLEP residual just before an edge takes the quotient of the
// sample after the edge (see blepAhead()), so that one division serves both:
// everywhere but on Apple's cores, which keep the form of that residual in
// the sample's own place t = (phase - 1) / increment. There, with the pitch
// set before every sample, a division whose numerator waits for the new
// increment cost a pulse at 14 kHz a tenth to a quarter more a sample, and
// the per-sample blocks gain as much without sharing the quotient.
#if defined(DSPARK_OSC_APPLE_KERNELS)
  #define DSPARK_OSC_SHARED_QUOTIENT 0
#else
  #define DSPARK_OSC_SHARED_QUOTIENT 1
#endif

namespace dspark {
namespace detail {

#if defined(DSPARK_OSC_NEON_LIMITS)
/// sineOfTurn() at two successive phases. Evaluate in the same precision
/// and order as the scalar form, including the split turn reduction.
template <class T>
inline void writeSinePair(T* out, float64x2_t phase) noexcept
{
    const auto x0 = vmulq_n_f64(phase, twoPi<double>);
    const auto turn = x0 * invTwoPi<double> + vdupq_n_f64(0.5);
    const auto mask = vcgeq_f64(turn, vdupq_n_f64(1.0));
    auto x = vsubq_f64(x0, vbslq_f64(mask, vdupq_n_f64(6.28125), vdupq_n_f64(0.0)));
    x = vsubq_f64(x, vbslq_f64(mask, vdupq_n_f64(0.0019353071795864769253), vdupq_n_f64(0.0)));
    x = vminq_f64(x, vsubq_f64(vdupq_n_f64(pi<double>), x));
    x = vmaxq_f64(x, vsubq_f64(vdupq_n_f64(-pi<double>), x));
    const auto z = vmulq_f64(x, x);
    constexpr auto c = fastSinPolynomial<double>;
    const auto y = vdupq_n_f64(c[0]) + z * (vdupq_n_f64(c[1]) + z * (vdupq_n_f64(c[2])
                   + z * (vdupq_n_f64(c[3]) + z * c[4])));
    const auto value = vmulq_f64(x, y);
    if constexpr (std::is_same_v<T, float>) vst1_f32(out, vcvt_f32_f64(value));
    else if constexpr (std::is_same_v<T, double>) vst1q_f64(out, value);
    else
    {
        out[0] = static_cast<T>(vgetq_lane_f64(value, 0));
        out[1] = static_cast<T>(vgetq_lane_f64(value, 1));
    }
}
#endif

/// A safe input to the grid conversion, unchanged for a pitch in range.
/// The caller still checks the original minimum and maximum. Even a rejected
/// lane must be safe if the compiler converts before selecting a fallback.
/// The original bounds reject negative pitches, but allow either sign of
/// zero. Cap the magnitude so both zeros leave the phase at rest.
template <typename F>
inline F boundedGridInput(F v, F top) noexcept
{
    if constexpr (sizeof(F) == 4 || sizeof(F) == 8)
    {
        using Word = std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
        const Word magnitude = std::bit_cast<Word>(v) & (std::numeric_limits<Word>::max() >> 1);
        return std::bit_cast<F>(std::min(magnitude, std::bit_cast<Word>(top)));
    }
    else return (v >= F(0) && v <= top) ? v : F(0);
}

/// What the PolyBLEP kernels of Oscillator::processBlock() with frequencies
/// read of the oscillator, the same for every sample of a block (see
/// simd::movingBlepBlock() in detail/PolyBlepKernels.inl).
struct MovingBlepSetup
{
    double scale = 0.0;        ///< The reciprocal of the sample rate times 2^52.
    double least = 0.0;        ///< The least product of a frequency and scale with residuals.
    double top = 0.0;          ///< The Nyquist frequency.
    double width = 0.5;        ///< The pulse's width: its falling edge's phase.
    double dc = 0.0;           ///< The pulse's dc.
    double guard = 0.0;        ///< Twice the guard of Oscillator::polyApart().
    double highOut = 1.0;      ///< The pulse's high level less its dc, as the output rounds it.
    double lowOut = -1.0;      ///< Its low level less its dc.
    std::uint64_t below = 0;   ///< The falling edge in units of the grid.
    std::uint64_t dense = 0;   ///< The least increment in units from which every register takes the formula.
    double apart = -1.0;       ///< A product of a frequency and scale up to which the pulse's edges lie apart (none: -1); the AVX2 kernels' only.
};

} // namespace detail
} // namespace dspark

// The kernel that writes a steady waveform as the sum of its harmonics
// (detail/HarmonicKernels.inl), once per copy of the vector abstraction: the
// build's own and, in x86-64 builds that select kernels at run time, the
// AVX2+FMA one.
#define DSPARK_HARMONIC_INLINE DSPARK_OSC_INLINE
namespace dspark {
namespace simd {
#include "detail/HarmonicKernels.inl"
#include "detail/PolyBlepKernels.inl"
} // namespace simd
} // namespace dspark
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
DSPARK_SIMD_AVX2_BEGIN
namespace dspark {
namespace simd {
namespace avx2 {
#include "detail/HarmonicKernels.inl"
#include "detail/PolyBlepKernels.inl"
} // namespace avx2
} // namespace simd
} // namespace dspark
DSPARK_SIMD_AVX2_END
#endif
#undef DSPARK_HARMONIC_INLINE

namespace dspark {
namespace detail {

/**
 * A value kept on the heap, made on request, that copies with its owner.
 * It may be absent: before make(), or when the allocation did not succeed
 * (make() and a copy never throw; an owner copied without it finds none).
 */
template <typename X>
class Boxed
{
public:
    Boxed() noexcept = default;
    Boxed(const Boxed& other) noexcept : value_(other.value_ ? new (std::nothrow) X(*other.value_) : nullptr) {}
    Boxed(Boxed&&) noexcept = default;
    Boxed& operator=(const Boxed& other) noexcept
    {
        if (this == &other) return *this;
        if (!other.value_) value_.reset();
        else if (value_) *value_ = *other.value_;
        else value_.reset(new (std::nothrow) X(*other.value_));
        return *this;
    }
    Boxed& operator=(Boxed&&) noexcept = default;

    /** @brief Allocates the value if there is none; false if it could not. */
    bool make() noexcept
    {
        if (!value_) value_.reset(new (std::nothrow) X());
        return value_ != nullptr;
    }
    [[nodiscard]] explicit operator bool() const noexcept { return value_ != nullptr; }
    [[nodiscard]] X* operator->() noexcept { return value_.get(); }
    [[nodiscard]] const X* operator->() const noexcept { return value_.get(); }

private:
    std::unique_ptr<X> value_;
};

/// simd::kHarmonicGroup samples of a sum of harmonics (see
/// harmonicGroupKernel() in detail/HarmonicKernels.inl), on the kernel set
/// in use.
template <typename T>
inline void harmonicGroup(T* out, double* state, const double* turns, double* slowState, const double* slowFactors,
                          const double* still, int fastSlots, bool slowPass) noexcept
{
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive())
    {
        simd::avx2::harmonicGroupKernel(out, state, turns, slowState, slowFactors, still, fastSlots, slowPass);
        return;
    }
#endif
    simd::harmonicGroupKernel(out, state, turns, slowState, slowFactors, still, fastSlots, slowPass);
}

/// Whether the PolyBLEP vector kernels are worth their cost on the kernel
/// set in use: with four doubles to a register, and on Apple's cores with
/// two. They work out both branches of the per-sample formula on every lane;
/// with two to a register elsewhere (SSE2, Neoverse) that costs more than the
/// per-sample formula's branches (1.1 to 1.6 times its time at high notes).
[[nodiscard]] inline bool plainBlepWide() noexcept
{
#if defined(DSPARK_OSC_APPLE_KERNELS)
    return true;
#elif defined(DSPARK_SIMD_SSE2) || defined(DSPARK_SIMD_NEON)
  #if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive()) return true;
  #endif
    return simd::kVecWidth<double> >= 4;
#else
    return false;
#endif
}

/// simd::plainBlepKernel() on the kernel set in use, where plainBlepWide():
/// n samples from the grid units u on, by du a sample (steps its multiples
/// 0 .. 7, inc its phase).
template <int Kind, typename Out>
inline void plainBlepRun(Out* out, int n, std::uint64_t u, std::uint64_t du, const std::uint64_t* steps, double inc,
                         double width, double dc) noexcept
{
#if defined(DSPARK_SIMD_SSE2) || defined(DSPARK_SIMD_NEON)
  #if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive())
    {
        simd::avx2::plainBlepKernel<Kind>(out, n, u, du, steps, inc, width, dc);
        return;
    }
  #endif
    simd::plainBlepKernel<Kind>(out, n, u, du, steps, inc, width, dc);
#else
    // No vector kernels: never asked for here (see plainBlepWide()).
    (void) out;
    (void) n;
    (void) u;
    (void) du;
    (void) steps;
    (void) inc;
    (void) width;
    (void) dc;
#endif
}

/// The units of the phase grid of the frequency @p v (see
/// simd::movingUnitOf()), for builds without vector kernels too.
template <typename F>
inline std::uint64_t movingUnitOf(F v, double scale) noexcept
{
    double y = static_cast<double>(v) * scale;
    DSPARK_OSC_ROUNDED(y);
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(y + 0.5));
}

/// simd::movingPrepare() on the kernel set in use, otherwise one by one: the
/// units of the phase grid of the frequencies f[0 .. n) into du[0 .. n)
/// together with the least and largest frequencies. Accept the units only
/// if the function succeeds and the range lies within [0, top]. Under
/// DSPARK_OSC_NEON_LIMITS the caller also checks that the smallest step
/// is at least one grid unit. Every accepted step matches movingUnitOf().
/// The AVX2 copy on 128-bit registers where MSVC builds the code around it
/// without VEX (see DSPARK_SIMD_AVX2_NARROW).
template <typename F>
inline bool movingPrepare(const F* f, int n, double scale, std::uint64_t* du, F& lo, F& hi, F top) noexcept
{
#if defined(DSPARK_SIMD_SSE2) || defined(DSPARK_SIMD_NEON)
  #if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive())
        return simd::avx2::movingPrepare<4, DSPARK_SIMD_AVX2_NARROW != 0>(f, n, scale, du, lo, hi, top);
  #endif
    return simd::movingPrepare(f, n, scale, du, lo, hi, top);
#else
    F least = f[0], most = f[0];
    bool clean = true;
    for (int i = 0; i < n; ++i)
    {
        const F v = f[i];
        clean = clean && v == v;
        least = (v < least) ? v : least;
        most = (v > most) ? v : most;
        double y = static_cast<double>(boundedGridInput(v, top)) * scale;
        DSPARK_OSC_ROUNDED(y);
        const double z = y + 0.5;
        du[i] = (z >= 0.0 && z < 4503599627370496.0) ? static_cast<std::uint64_t>(static_cast<std::int64_t>(z)) : 0;
    }
    lo = least;
    hi = most;
    return clean;
#endif
}

/// Whether processBlock() with frequencies writes the PolyBLEP saw and pulse
/// on the vector kernels (simd::movingBlepBlock()): on x86, with four or two
/// doubles to a register, and on Apple's cores; elsewhere (Neoverse, where
/// two lanes cost more than the per-sample formula's branches) by that
/// formula on the units of the grid. With two doubles to a register the
/// formula still takes some pitches (see Oscillator::movingTakesBlocks()).
[[nodiscard]] inline bool movingBlepWide() noexcept
{
#if defined(DSPARK_OSC_APPLE_KERNELS) || defined(DSPARK_SIMD_SSE2)
    return true;
#else
    return false;
#endif
}

/// Whether the kernels of movingBlepWide() run with four doubles to a
/// register (AVX2, chosen at run time or built for).
[[nodiscard]] inline bool movingBlepFour() noexcept
{
#if defined(DSPARK_SIMD_SSE2)
  #if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive()) return true;
  #endif
    return simd::kVecWidth<double> >= 4;
#else
    return false;
#endif
}

/// simd::movingBlepBlock() on the kernel set in use, where movingBlepWide():
/// the samples of f[0 .. n) up to the last whole register from the grid
/// units u on, `last` the units of the step into the first (zero below the
/// least increment with residuals) and, once it wrote any, of the last
/// sample's step; how many it wrote.
template <int Kind, typename Out, typename F>
inline int movingBlepRun(Out* out, int n, const F* f, const MovingBlepSetup& s, std::uint64_t& u,
                         std::uint64_t& last) noexcept
{
#if defined(DSPARK_SIMD_SSE2) || defined(DSPARK_SIMD_NEON)
  #if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive()) return simd::avx2::movingBlepBlock<Kind>(out, n, f, s, u, last);
  #endif
    return simd::movingBlepBlock<Kind>(out, n, f, s, u, last);
#else
    // No vector kernels: never asked for here (see movingBlepWide()).
    (void) out;
    (void) n;
    (void) f;
    (void) s;
    (void) u;
    (void) last;
    return 0;
#endif
}

} // namespace detail

/**
 * @class Oscillator
 * @brief Band-limited oscillator featuring PolyBLEP anti-aliasing and analog-modeled integration.
 *
 * This oscillator provides high-quality waveform generation suitable for both
 * audio-rate synthesis and low-frequency modulation (LFO). Every discontinuity
 * of the Saw and Square waves is corrected with a table minBLEP (MinBlepTable)
 * -- a causal minimum-phase band-limited step whose alias rejection (-143 dB
 * or better, measured) is some 80-120 dB better than a 2-point PolyBLEP
 * across the keyboard. The Triangle wave is generated via a leaky integrator driven by
 * the square, providing an analog-style curve (band-limited by the minBLEP
 * square it integrates, or under PolyBLEP smoothed as a whole by a kernel
 * two samples wide); with
 * setTriangleShape(TriangleShape::Linear) it is straight segments instead,
 * each corner corrected as a band-limited change of slope. Under hard sync
 * (setSyncRatio) the same kernel corrects the slave edges and the reset jumps.
 * A hard-synced Sine also changes slope at every reset (a kink); it is
 * rendered dcDelay() samples late, at the phases the slave went through,
 * and both its jump and its kink are corrected against that delayed
 * reference (MinBlepTable's delayed step and minimum-phase band-limited
 * ramp), so it is band-limited too.
 *
 * A band-limited step rings (Gibbs), and a minimum-phase one puts all of that
 * ringing after the edge: minBLEP saw and square peaks reach about 1.45x full
 * scale, so leave ~3.5 dB of headroom. For modulation duty, where that
 * overshoot is unwanted and aliasing is irrelevant, select
 * AntiAliasing::PolyBLEP (the waveforms then stay within [-1, 1]).
 *
 * @note This class is not internally thread-safe: apply parameter changes
 * (e.g. setFrequency) from the audio thread between process calls, publishing
 * values from other threads via atomics, as the framework effects do.
 *
 * @tparam T Sample type (must be float or double).
 */
template <typename T>
class Oscillator
{
    static_assert(std::is_floating_point_v<T>, "Oscillator requires float or double");

    /// Phase-domain arithmetic (phases, increments, edge times): double
    /// whatever T, the framework rule for recursive state. A float phase
    /// accumulator jitters every edge by its rounding and capped a float
    /// oscillator's alias floor near -100 dB.
    using Phase = double;

public:
    enum class Waveform { Sine, Saw, Square, Triangle };

    /** @brief Discontinuity correction: of the free-running waveforms (see
     *         setAntiAliasing()) and of hard sync (see setSyncAntiAliasing()). */
    enum class AntiAliasing
    {
        MinBLEP,  ///< Minimum-phase band-limited step table (default; audio duty).
        PolyBLEP  ///< 2-point polynomial step (no overshoot; LFO duty).
    };

    /** @brief The Triangle's shape (see setTriangleShape()). */
    enum class TriangleShape
    {
        Analog,  ///< The leaky integral of the square, band-limited: an analog-style curve (default).
        Linear   ///< Straight segments with band-limited corners.
    };

    /**
     * @brief Prepares the oscillator with the system sample rate.
     *
     * Also re-clamps the stored frequency against the new Nyquist bound, so
     * calling prepare() again with a LOWER sample rate leaves the oscillator
     * in a valid state (the PolyBLEP correction assumes increment <= 0.5).
     *
     * @param sampleRate The operating sample rate in Hz. Must be > 0.
     */
    void prepare(double sampleRate) noexcept
    {
        assert(sampleRate > 0.0);
        if (!(sampleRate > 0.0) || !std::isfinite(sampleRate)) return;
        if (harmonic_) leaveHarmonic(phaseInc_);
        invSampleRate_ = 1.0 / sampleRate;
        nyquist_ = static_cast<T>(sampleRate * 0.5);
        // Touch the shared minBLEP table here so its one-time FFT build runs
        // on the control thread, never inside the audio callback.
        blepDelay_ = static_cast<Phase>(MinBlepTable<T>::instance().dcDelay());
        // What the sum of harmonics keeps, for an oscillator that may come
        // to it (see HarmonicBank). Without it the waveform stays on the
        // correction table.
        if (antiAliasing_ == AntiAliasing::MinBLEP) (void) harm_.make();
        // The PolyBLEP triangle's kernel depends on the rate (see
        // triangleBlendAt()): its anchor is solved again.
        triAnchorInc_ = -1.0;
        triNormInc_ = -1.0;
        applyFrequency(frequency_);
        clearStep();
        if (!syncOn_) primeMinBlep();
        // Under hard sync the slave's late history takes the delay and the
        // increment as they now are.
        else seedSyncPast();
        markPrimed();
    }

    /**
     * @brief Prepares the oscillator from an AudioSpec configuration.
     * @param spec The structural audio specification of the processing chain.
     */
    void prepare(const AudioSpec& spec) noexcept
    {
        prepare(spec.sampleRate);
    }

    /**
     * @brief Sets the oscillator's fundamental frequency.
     *
     * Under PolyBLEP the sample just past an edge takes its residual from
     * the step that crossed the edge, the quotient the sample before it
     * took, whatever increment it has itself: a change of the frequency
     * between the two leaves the edge in one place.
     *
     * Always inlined into the caller, like getNextSample(): a pitch moved
     * every sample runs both in the caller's loop.
     *
     * @param freq Frequency in Hz. Will be clamped between 0 and Nyquist.
     */
    DSPARK_OSC_MSVC_INLINE DSPARK_OSC_GNU_INLINE void setFrequency(T freq) noexcept
    {
        // Reject NaN before clamp: std::clamp(NaN, ...) returns NaN (all
        // comparisons false), which would poison phaseInc_ and the phase
        // accumulator forever. Matches Phasor/WavetableOscillator guards.
        if (freq != freq) return;
#if defined(DSPARK_OSC_AVX2_LIMITS)
        if constexpr (std::is_same_v<T, double>)
        {
            // A plain pulse has no pending step or sync to update. Match
            // both signs of zero separately. Before prepare() the initial
            // nonzero pitch need not have an increment yet.
            if (std::bit_cast<std::uint64_t>(freq) == std::bit_cast<std::uint64_t>(frequency_)
                && samplePath_ == kSamplePlain + 2 && (freq == 0.0 || phaseInc_ != 0.0))
                return;
        }
#endif
        applyFrequency(freq);
    }

    /**
     * @brief Changes the active waveform.
     * @param w The desired waveform type.
     */
    void setWaveform(Waveform w) noexcept
    {
        if (w == waveform_) return;
        if (harmonic_) leaveHarmonic(phaseInc_);
        const bool wasLate = lateOnSync();
        waveform_ = w;
        stepPending_ = false;
        refreshBlockPath();
        // The triangle's normalization is only kept current while it plays,
        // and its integrator goes on from its last value.
        if (w == Waveform::Triangle)
        {
            // Under hard sync the square's DC is only kept current while
            // the Triangle plays (see updateSync()).
            if (syncOn_) syncSquareDc_ = syncSquareDc(phaseInc_, slaveInc_);
            updateTriNorm();
            tri_.align(syncOn_ ? slaveInc_ : phaseInc_);
        }
        refreshEdgeUnits();
        // The pending minBLEP tails belong to the previous waveform's edges.
        if (!syncOn_) primeMinBlep();
        // Under hard sync a waveform read late starts its history here.
        else if (!wasLate && lateOnSync()) seedSyncPast();
        markPrimed();
    }

    /**
     * @brief Selects the discontinuity correction for the non-synced waveforms.
     *
     * MinBLEP (the default) is the audio-rate choice; its band-limited edges
     * ring to ~1.45x full scale. PolyBLEP keeps every waveform inside [-1, 1]
     * at the cost of far more aliasing: use it for LFOs and control signals. Pending minBLEP corrections are discarded on a
     * change. Hard sync takes its own (see setSyncAntiAliasing()).
     *
     * @param mode Correction method.
     */
    void setAntiAliasing(AntiAliasing mode) noexcept
    {
        if (mode == antiAliasing_) return;
        if (harmonic_) leaveHarmonic(phaseInc_);
        const AntiAliasing heldMode = antiAliasing_;
        antiAliasing_ = mode;
        // Kept under PolyBLEP alone (see updateTriNormAt()).
        if (mode == AntiAliasing::PolyBLEP) refreshTriDecay();
        stepPending_ = false;
        refreshBlockPath();
        crossTriangleSingle(phaseInc_, heldMode);
        if (!syncOn_) primeMinBlep();
        markPrimed();
    }

    /** @brief Returns the discontinuity correction in use (see setAntiAliasing()). */
    [[nodiscard]] AntiAliasing getAntiAliasing() const noexcept { return antiAliasing_; }

    /**
     * @brief Selects the discontinuity correction under hard sync (see
     *        setSyncRatio()), whatever setAntiAliasing() selects.
     *
     * MinBLEP (the default) corrects every jump and change of slope of the
     * slave with the minimum-phase table: no alias over -135 dB for the saw,
     * the square and the triangle (see the file's features), its edges
     * ringing past full scale. PolyBLEP corrects each jump (the slave's own
     * edges and the master's resets) with the triangular kernel two samples
     * wide and each change of slope (the sine's and the linear triangle's at
     * a reset, the linear triangle's corners) with the parabolic one, as the
     * free-running waveforms are corrected, with no delay: far less work and
     * the saw, the symmetric square and the linear triangle inside [-1, 1]
     * (the synced sine passes it with a slave near Nyquist), at the cost of
     * far more aliasing (-17 dB at a 3520 Hz master x 2.7). Pending
     * corrections are dropped on a change under sync.
     *
     * @param mode Correction method.
     */
    void setSyncAntiAliasing(AntiAliasing mode) noexcept
    {
        const bool poly = mode == AntiAliasing::PolyBLEP;
        if (poly == syncPoly()) return;
        syncPath_ = static_cast<std::uint8_t>((poly ? kSyncPolyBit : 0) | (syncOn_ ? kSyncOnBit : 0));
        if (!syncOn_) return;
        // Each correction keeps its own pending part (the store, or the
        // sample after a PolyBLEP step): the other's is dropped, and a
        // waveform read late starts its history here.
        clearCorrections();
        polyCarry_ = 0.0;
        seedSyncPast();
        markPrimed();
    }

    /** @brief Returns the correction hard sync takes (see setSyncAntiAliasing()). */
    [[nodiscard]] AntiAliasing getSyncAntiAliasing() const noexcept
    {
        return syncPoly() ? AntiAliasing::PolyBLEP : AntiAliasing::MinBLEP;
    }

    /**
     * @brief Selects the shape of the Triangle waveform.
     *
     * Analog (the default) is the leaky integral of the square, band-limited:
     * two exponential arcs a cycle, an analog-style curve that runs up to
     * 12.5 % of full scale off a straight line, its harmonics within 0.1 dB
     * of 1/n^2. Linear draws straight segments from -1 to 1 and back and
     * band-limits each corner, where the slope changes by 8 times the
     * increment a sample: under PolyBLEP with the 2-point polynomial of the
     * ramp through the parabolic kernel 3/4 (1 - t^2) (a PolyBLAMP), on the
     * table and under hard sync with the minimum-phase band-limited ramp,
     * the segments read dcDelay() samples late as the synced sine reads its
     * waveform (see MinBlepTable::addDelayedRampAt()), from the phases the
     * oscillator went through, so that a pitch or a sync ratio that moves is
     * read late as it was played (see lineLatePhase() and syncStep()).
     * The linear triangle keeps no integrator: processBlock() writes its
     * segments as ramps.
     * Under PolyBLEP both shapes are their ideal waveform smoothed by a
     * kernel two samples wide and sampled at each sample's own phase: the
     * line by the parabolic kernel, which lowers a harmonic at a quarter of
     * the sample rate by 2.2 dB, and the curve (see triangleValue()) by that
     * kernel too below about 4 kHz, where its worst inharmonic line lies
     * within 0.15 dB of the line's at 44.1 and 48 kHz, and above it by that
     * kernel mixed with the triangular one so that the loudest alias falls
     * on the mixture's zero (see triangleBlendAt()). Only the Triangle is
     * affected; a held note on the table goes on to the sum of its
     * harmonics in either shape.
     *
     * @param shape The shape; the default is Analog.
     */
    void setTriangleShape(TriangleShape shape) noexcept
    {
        const bool line = shape == TriangleShape::Linear;
        if (line == lineShape_) return;
        if (harmonic_ && waveform_ == Waveform::Triangle) leaveHarmonic(phaseInc_);
        lineShape_ = line;
        // The curve's decay is not kept while the segments play (see
        // updateTriNormAt()).
        if (!line && antiAliasing_ == AntiAliasing::PolyBLEP) refreshTriEll();
        // A step the saw or pulse took into this sample still belongs to it.
        if (waveform_ != Waveform::Triangle) return;
        stepPending_ = false;
        refreshBlockPath();
        // The analog curve picks up on its steady cycle at the phase (its
        // normalization is not kept while the segments play).
        if (!line) seedTriangle();
        // The pending corrections belong to the other shape.
        if (!syncOn_) primeMinBlep();
        // Under hard sync the segments are read late from here on.
        else if (line) seedSyncPast();
        markPrimed();
    }

    /** @brief Returns the Triangle's shape (see setTriangleShape()). */
    [[nodiscard]] TriangleShape getTriangleShape() const noexcept
    {
        return lineShape_ ? TriangleShape::Linear : TriangleShape::Analog;
    }

    /**
     * @brief Enables band-limited hard sync.
     *
     * The oscillator's frequency becomes the sync MASTER; an internal slave
     * runs at `ratio` times that frequency and is phase-reset every master
     * cycle -- the classic ripping sync timbre. Every discontinuity (the
     * slave's own edges and the reset jump, scaled to its actual amplitude)
     * is corrected as setSyncAntiAliasing() selects: by default with a table
     * minBLEP (see MinBlepTable), a minimum-phase band-limited step whose
     * correction is fully causal, pushing aliasing to the windowed-sinc
     * stopband instead of the ~-40 dB envelope of a 2-point polynomial
     * kernel; under PolyBLEP with that 2-point kernel, for less work.
     *
     * @note A band-limited (brickwall) rendition of the synced waveform
     * legitimately overshoots the naive one: on the minBLEP peaks may reach
     * ~1.5x full scale (Gibbs), unlike the sync-off waveforms which stay
     * within [-1, 1]. Leave headroom or follow with a gain stage. Under
     * setSyncAntiAliasing(PolyBLEP) the synced saw, symmetric square and
     * linear triangle stay within [-1, 1].
     *
     * @param ratio Slave/master frequency ratio. Values <= 1 disable sync
     *              (a small guard band just above 1 also disables it -- a
     *              1:1 slave adds nothing but correction noise).
     */
    void setSyncRatio(T ratio) noexcept
    {
        const T held = std::max(T(0), ratio);
        // Sync about to engage ends the sum of harmonics; a ratio that leaves
        // it off (a synthesizer sets it every control period) does not.
        if (harmonic_ && held > T(1.001)) leaveHarmonic(phaseInc_);
        syncRatio_ = held;
        updatePhaseInc();
    }

    /**
     * @brief Sets the Square's pulse width (duty cycle).
     *
     * The waveform is high for the first `width` of each cycle and low for the
     * rest; 0.5 (the default) is the symmetric square and leaves the output
     * unchanged from a waveform without pulse-width control. The pulse is
     * AC-coupled: its DC, 2 * width - 1, is removed, so its mean is zero at
     * every width and its peak rises toward 2 (minus the narrow side's share)
     * as the pulse narrows -- leave headroom for narrow pulses.
     *
     * Only the Square is affected; the Triangle stays the integral of the
     * symmetric square. Both edges are corrected with the minBLEP (or
     * PolyBLEP, see setAntiAliasing()). A change that moves the falling edge
     * across the current phase flips the output immediately, and on the
     * minBLEP paths that flip is band-limited like any other edge, so the
     * width can be modulated every sample.
     *
     * @param width Pulse width in [kMinPulseWidth, 1 - kMinPulseWidth];
     *              values outside are clamped and NaN is ignored.
     */
    void setPulseWidth(T width) noexcept
    {
        if (width != width) return;
        const T w = std::clamp(width, kMinPulseWidth, T(1) - kMinPulseWidth);
        if (w == pulseWidth_) return;
        if (harmonic_ && waveform_ == Waveform::Square) [[unlikely]] leaveHarmonic(phaseInc_);
        const T old = pulseWidth_;
        pulseWidth_ = w;
        pulseDc_ = T(2) * w - T(1);
        if (waveform_ != Waveform::Square)
        {
            // A width saved for a later pulse leaves the current waveform's
            // count toward the sum of harmonics intact.
            steadyWidth_ = w;
            return;
        }
        refreshEdgeUnits();

        // The falling edge moved across the current phase: the naive value
        // flips at this very sample. Queue that flip as a minBLEP edge whose
        // event time is the sample about to be emitted (age 0), so it is
        // band-limited instead of an instantaneous step.
        const Phase ph = syncOn_ ? slavePhase_ : phase_;
        const bool wasHigh = ph < old;
        const bool isHigh = ph < w;
        if (wasHigh != isHigh && (syncOn_ ? !syncPoly() : antiAliasing_ == AntiAliasing::MinBLEP))
            scheduleMinBlep(isHigh ? T(2) : T(-2), T(0));
    }

    /** @brief Narrowest pulse width setPulseWidth() accepts (and 1 minus it the widest). */
    static constexpr T kMinPulseWidth = T(0.01);

    /**
     * @brief Forces the oscillator phase to a specific value.
     *
     * The triangle integrator is re-seeded at its steady-state value for the
     * requested phase, so a Triangle LFO lands on the expected waveform point
     * immediately instead of easing in over ~1/increment samples (the
     * stereo-spread re-phasing pattern used by Chorus relies on this). Under
     * hard sync the slave is re-phased coherently and pending minBLEP
     * corrections are discarded.
     *
     * @param phase Normalized phase in the range [0.0, 1.0); a non-finite
     *              value is ignored.
     */
    void setPhase(T phase) noexcept
    {
        if (!std::isfinite(phase)) return;
        if (harmonic_) leaveHarmonic(phaseInc_);
        // Wrap (not clamp): a phase of exactly 1.0 must land on 0.0 so the
        // first sample is not a one-off discontinuity. The phase is kept on
        // the phase grid (see toGrid()).
        phase_ = toGrid(static_cast<Phase>(phase) - std::floor(static_cast<Phase>(phase)));
        if (phase_ >= 1.0) phase_ -= 1.0;
        clearStep();

        if (syncOn_)
        {
            reseedSlave();
        }
        else
        {
            // A forced phase is a new stream: rebuild the pending minBLEP
            // tails of the edges that stream would already have produced.
            primeMinBlep();
        }

        seedTriangle();
        markPrimed();
    }

    /** @brief Hard-resets the oscillator phase and integrator state.
     *
     * The triangle integrator is seeded at the negative steady-state peak
     * (phase 0 drives the underlying square positive, so the steady cycle
     * starts at -peak). Seeding at zero made the first half-cycle overshoot
     * to (1+q)x the nominal level -- an audible +4 dB pop on note retrigger. */
    void reset() noexcept
    {
        if (harmonic_) leaveHarmonic(phaseInc_);
        phase_ = 0.0;
        slavePhase_ = 0.0;
        clearStep();
        clearCorrections();
        polyCarry_ = 0.0;
        if (syncOn_) seedSyncPast();
        else primeMinBlep();
        seedTriangle();
        markPrimed();
    }

    /**
     * @brief Computes and returns the next single audio sample.
     * @return A band-limited sample. PolyBLEP output stays in [-1.0, 1.0]
     *         (under hard sync, see setSyncAntiAliasing(), the saw's, the
     *         symmetric square's and the linear triangle's);
     *         minBLEP edges (the default, and hard sync's) ring to ~1.45x
     *         full scale -- Gibbs, see setAntiAliasing().
     */
    [[nodiscard]] DSPARK_OSC_MSVC_INLINE DSPARK_OSC_GNU_INLINE T getNextSample() noexcept
    {
        // One byte holds the whole decision, kept with the settings (see
        // refreshBlockPath()): a single jump to the code of the waveform and
        // the correction as set, not a test of each setting every sample.
        switch (samplePath_)
        {
            case kSampleTable + 1: return tableSample<Waveform::Saw>();
            case kSampleTable + 2: return tableSample<Waveform::Square>();
            case kSampleTable + 3: return tableSample<Waveform::Triangle>();
            case kSamplePlain + 0: return plainSample<Waveform::Sine>();
            case kSamplePlain + 1: return plainSample<Waveform::Saw>();
            case kSamplePlain + 2: return plainSample<Waveform::Square>();
            case kSamplePlain + 3: return plainTriangle();
            default:               return nextSpecialSample();
        }
    }

private:
#if defined(DSPARK_OSC_PULSE_CLANG_AVX2)
    DSPARK_NOINLINE T pulseSample() noexcept
    {
        return plainSample<Waveform::Square>();
    }
#endif

    /** @brief getNextSample() for the PolyBLEP waveform (or the sine) @p W. */
    template <Waveform W>
    [[nodiscard]] DSPARK_OSC_INLINE T plainSample() noexcept
    {
        // The phase is advanced and stored first, and the waveform is worked
        // out from the value it had: the next sample's read of the phase then
        // never waits behind this sample's waveform. (Fast wrap: positive
        // frequencies only, enforced in setFrequency().)
        const Phase ph = phase_;
        const Phase inc = phaseInc_;
        Phase next = ph + inc;
#if defined(DSPARK_OSC_PULSE_CLANG_ARM) || defined(DSPARK_OSC_APPLE_KERNELS)
        if (next >= 1.0) [[unlikely]]
        {
            next -= 1.0;
            if constexpr (W == Waveform::Square && std::is_same_v<T, double>)
                DSPARK_OSC_ROUNDED(next);
        }
#else
        if (next >= 1.0) [[unlikely]] next -= 1.0;
#endif
        phase_ = next;
        // The triangle's formula takes its integrator, its decay and its
        // kernel besides (see triangleValue()): the other waveforms' stays
        // clear of them, in what it is handed too.
        if constexpr (W == Waveform::Triangle)
            return triangleValueHeld(ph, inc);
        else
            return plainValue<W>(ph, inc, pulseWidth_, pulseDc_);
    }

    /** @brief getNextSample() for the PolyBLEP triangle: plainSample(), the
     *         sample next to an edge in a function of its own where the
     *         build asks for it (see DSPARK_OSC_EDGE_APART). */
    [[nodiscard]] DSPARK_OSC_INLINE T plainTriangle() noexcept
    {
#if DSPARK_OSC_EDGE_APART
        const Phase ph = phase_;
        const Phase inc = phaseInc_;
        Phase next = ph + inc;
        if (next >= 1.0) [[unlikely]] next -= 1.0;
        phase_ = next;
        // triangleValue()'s own test and, clear of every edge, its own
        // statement: the same sample bit for bit.
        const bool high = ph < 0.5;
        const Phase r = high ? ph : ph - 0.5;
        if ((r < inc) | (r > 0.5 - inc)) [[unlikely]] return triangleEdgeSample(ph, inc);
        return triangleOutOf(high ? 1.0 : -1.0, 0.0, inc, triNorm_, tri_);
#else
        return plainSample<Waveform::Triangle>();
#endif
    }

#if DSPARK_OSC_EDGE_APART
    /** @brief plainTriangle()'s sample next to an edge, at the phase @p ph
     *         it had and the increment @p inc. */
    [[nodiscard]] DSPARK_NOINLINE T triangleEdgeSample(Phase ph, Phase inc) noexcept
    {
        return triangleValueHeld(ph, inc);
    }
#endif

    // A shifted phase may round to the next period just before the fall.
    // Work in signed distances and choose the step on the same side.
    template <bool Fixed>
    static DSPARK_OSC_INLINE Phase fallingResidual(Phase ph, Phase edge, Phase inc, Phase in) noexcept
    {
        if constexpr (std::is_same_v<T, float>)
        {
            Phase half = ph + (1.0 - edge);
            if (half >= 1.0) half -= 1.0;
            if constexpr (Fixed) return polyBlep(half, inc);
            else return polyBlepStep(half, inc, in);
        }
        else
        {
            Phase delta = ph - edge;
            if (delta < -0.5) delta = ph + (1.0 - edge);
            else if (delta >= 0.5) delta = (ph - 1.0) - edge;
            const bool before = delta < 0.0;
            Phase step = before ? inc : in;
#if DSPARK_OSC_SHARED_QUOTIENT
            if (step < 1e-10) return 0.0;
            const Phase numerator = before ? ((ph + inc) - (ph >= edge ? 1.0 : 0.0)) - edge : delta;
            if (before ? numerator <= 0.0 : numerator >= step) return 0.0;
#else
            if (step < 1e-10 || std::abs(delta) >= step) return 0.0;
#endif
            DSPARK_OSC_ROUNDED(step);
#if DSPARK_OSC_SHARED_QUOTIENT
            const Phase t = numerator / step;
            return before ? blepAhead(t) : blepAfter(t);
#else
            const Phase t = delta / step;
            return before ? blepBefore(t) : blepAfter(t);
#endif
        }
    }

    /**
     * @brief plainSample()'s sine, saw or pulse (W) at the phase @p ph and
     *        the increment @p inc: the pulse of @p width less its @p dc. The
     *        triangle's is triangleValue().
     *
     * One formula for getNextSample() and for processBlock() (see
     * renderPolyRun()), so that the two agree bit for bit.
     */
    template <Waveform W>
    [[nodiscard]] static DSPARK_OSC_INLINE T plainValue(Phase ph, Phase inc, [[maybe_unused]] T width,
                                                        [[maybe_unused]] T dc) noexcept
    {
        static_assert(W != Waveform::Triangle, "the triangle's sample is triangleValue()");
        if constexpr (W == Waveform::Sine)
        {
            // fastSin: minimax error ~2e-7 in float / 4e-9 in double
            // (-135 / -168 dB), 3-6x faster than std::sin.
            (void) inc;
            return static_cast<T>(fastSin(ph * twoPi<Phase>));
        }
        else if constexpr (W == Waveform::Saw)
        {
            return static_cast<T>(2.0 * ph - 1.0 - polyBlep(ph, inc));
        }
        else
        {
            if constexpr (std::is_same_v<T, double>)
            {
#if defined(DSPARK_OSC_AVX2_LIMITS)
                Phase raw = ph < width ? 1.0 : -1.0;
                if (inc < 1e-10) return raw - dc;
                const Phase end = ph + inc;
                DSPARK_OSC_ROUNDED(inc);
                // A wrap can put the fall in a neighboring cycle.
                if (ph < inc) [[unlikely]]
                {
                    raw += blepAfter(ph / inc);
                    if ((ph - inc) + 1.0 < width)
                        return (raw - blepAfter(((ph + 1.0) - width) / inc)) - dc;
                }
                else if (end > 1.0) [[unlikely]]
                {
                    raw += blepAhead((end - 1.0) / inc);
                    if (end - 1.0 > width)
                        return (raw - blepAhead(((end - 1.0) - width) / inc)) - dc;
                }
                // The endpoints are on the grid. A width past end is at
                // least one ulp of inc farther away since end >= inc.
                // At the other endpoint a distance rounded to inc gives
                // blepAfter(1), exactly zero.
                const Phase delta = ph - width;
                if (std::abs(delta) <= inc)
                    raw -= delta < 0.0 ? blepAhead((end - width) / inc) : blepAfter(delta / inc);
#elif defined(DSPARK_OSC_PULSE_CLANG_AVX2)
                const bool high = ph < width;
                Phase raw = 2.0 * static_cast<Phase>(high) - 1.0;
                if (inc < 1e-10) return raw - dc;
                const Phase end = ph + inc;
                DSPARK_OSC_ROUNDED(inc);
                // If the fall is between this sample and a wrap inside
                // the step, both edges need correction on the same side.
                if (ph < inc) [[unlikely]]
                {
                    raw += blepAfter(ph / inc);
                    if (!high) return (raw - blepAfter((ph - width) / inc)) - dc;
                    if ((ph - inc) + 1.0 < width)
                        return (raw - blepAfter(((ph + 1.0) - width) / inc)) - dc;
                }
                else if (end > 1.0) [[unlikely]]
                {
                    raw += blepAhead((end - 1.0) / inc);
                    if (high) return (raw - blepAhead((end - width) / inc)) - dc;
                    if (end - 1.0 > width)
                        return (raw - blepAhead(((end - 1.0) - width) / inc)) - dc;
                }
                if (high)
                {
                    if (end > width) raw -= blepAhead((end - width) / inc);
                }
                else if (ph - inc < width) raw -= blepAfter((ph - width) / inc);
#else
#if defined(DSPARK_OSC_PULSE_PREVIOUS_LEVEL)
                const Phase turn = ph < width ? 1.0 : 0.0;
                Phase raw = (turn + turn) - 1.0;
#else
                Phase raw = (ph < width) ? 1.0 : -1.0;
#endif
                if (inc < 1e-10) return raw - dc;
#if defined(DSPARK_OSC_APPLE_KERNELS)
                // The endpoints lie on the phase grid. Only the width
                // can fall between two consecutive points.
                const bool upper = ph < width;
                const Phase lo = upper ? 0.0 : width;
                const Phase hi = upper ? width : 1.0;
                if ((ph - inc >= lo) && (ph + inc <= hi))
                    return (upper ? 1.0 : -1.0) - dc;
#endif
                DSPARK_OSC_ROUNDED(inc);
                if (ph < inc) DSPARK_OSC_PULSE_HINT raw += blepAfter(ph / inc);
                else if (ph > 1.0 - inc) DSPARK_OSC_PULSE_HINT
                {
#if DSPARK_OSC_SHARED_QUOTIENT
                    raw += blepAhead((ph - (1.0 - inc)) / inc);
#else
                    raw += blepBefore((ph - 1.0) / inc);
#endif
                }
#if defined(DSPARK_OSC_PULSE_PREVIOUS_LEVEL) || defined(DSPARK_OSC_PULSE_CLANG_ARM) || defined(DSPARK_OSC_APPLE_KERNELS)
#if !defined(DSPARK_OSC_PULSE_PREVIOUS_LEVEL)
                const Phase turn = ph < width ? 1.0 : 0.0;
#endif
                const Phase previous = ph + turn;
#if defined(DSPARK_OSC_PULSE_PREVIOUS_LEVEL)
                const Phase next = previous - (1.0 - inc);
#else
                const Phase next = (ph + inc) - (1.0 - turn);
#endif
                if (previous - inc < width) DSPARK_OSC_PULSE_HINT
                {
                    raw -= blepAfter((previous - width) / inc);
                }
                else if (next > width) DSPARK_OSC_PULSE_HINT
                {
#if DSPARK_OSC_SHARED_QUOTIENT
                    raw -= blepAhead((next - width) / inc);
#else
                    raw -= blepBefore(((ph - (1.0 - turn)) - width) / inc);
#endif
                }
#else
                // Compare with the edge before subtracting the width.
                // The sum of phase and step is exact on the phase grid.
                const bool high = ph < width;
                const Phase past = high ? ph + (1.0 - width) : ph - width;
                if (past < inc) DSPARK_OSC_PULSE_HINT raw -= blepAfter(past / inc);
                else
                {
                    const Phase next = (ph + inc) - (high ? 0.0 : 1.0);
                    if (next > width) DSPARK_OSC_PULSE_HINT
                    {
#if DSPARK_OSC_SHARED_QUOTIENT
                        raw -= blepAhead((next - width) / inc);
#else
                        raw -= blepBefore(((ph - (high ? 0.0 : 1.0)) - width) / inc);
#endif
                    }
                }
#endif
#endif
                return raw - dc;
            }
            else
            {
                Phase raw = (ph < width) ? 1.0 : -1.0;
                raw += polyBlep(ph, inc);
#if !defined(DSPARK_OSC_NEON_LIMITS) && !defined(DSPARK_OSC_AVX2_LIMITS) && !defined(DSPARK_OSC_PULSE_GCC_BASE)
                Phase halfPhase = ph + (1.0 - static_cast<Phase>(width));
                if (halfPhase >= 1.0) halfPhase -= 1.0;
                raw -= polyBlep(halfPhase, inc);
#else
                raw -= fallingResidual<true>(ph, static_cast<Phase>(width), inc, inc);
#endif
                return static_cast<T>(raw - static_cast<Phase>(dc));
            }
        }
    }

    /// The factors of the PolyBLEP triangle's corrections at one increment
    /// (see triangleCorners()), worked out by triangleKernel(): once for a
    /// block at a held pitch, and by each sample next to an edge for itself.
    struct TriangleKernel
    {
        Phase lam = 0.0;      ///< The curve's decay over a sample, ell inc.
        Phase lead = 0.0;     ///< (3 - b) lam / 6: a corner's first term.
        Phase after = 0.0;    ///< (3 - b) lam^2 - 3 (1 - b) lam: its second term's factor past an edge.
        Phase before = 0.0;   ///< -((3 - b) lam^2 + 3 (1 - b) lam): the same before an edge.
        Phase k0 = 0.0;       ///< 2 ell (1 - inc) lam m: twice the drive's residual past an edge (see triangleMoment()).
        Phase k1 = 0.0;       ///< 2 (lam (1 - ell (1 - inc) lam m) - ell).
        Phase per = 0.0;      ///< 1 / inc: the samples a cycle, which place an edge in its interval.
    };

    /// Whether the part of keptTriangleKernel() that works the factors out
    /// and keeps them is a function of its own (keepTriangleKernel()), out
    /// of line, so that a sample next to an edge holds a test, four loads
    /// and three products of it. Both forms were measured per sample from
    /// 110 Hz to 14 kHz. In line with GCC: apart, a pitch moved before every
    /// sample cost 2 to 3 % more at the highest pitches (from 10 kHz on
    /// x86-64, from 7 kHz on arm64: it then calls the function at every
    /// edge), and a held one 2 % less in the mean on x86-64 alone. Apart
    /// with the other compilers: with MSVC the two cost the same in the
    /// mean, and a held pitch from 5 kHz up 2 to 4 % less apart; on Apple's
    /// cores a held pitch cost the same either way and one moved before
    /// every sample 2 to 4 % more apart from 10 kHz up, but the build with
    /// the part in line ran the triangle's blocks from 1.7 to 7 kHz 7 to
    /// 19 % slower in two samples (their function the same instruction for
    /// instruction in both builds, placed elsewhere).
#if !defined(__GNUC__) || defined(__clang__)
    static constexpr bool kTriangleKeepApart = true;
#else
    static constexpr bool kTriangleKeepApart = false;
#endif
    /// Whether a block of the PolyBLEP triangle at a held pitch takes its
    /// kernel from the factors kept where they stand, before its loop, and
    /// keeps those of the kernel it works out (see takeKeptKernel() and
    /// keepKernelOf()): from the second block of a pitch on, none works a
    /// kernel out. Measured in blocks of 16, 64 and 512 samples from 110 Hz
    /// to 14 kHz: such a block cost 5, 3 and 2 % less in the mean with GCC
    /// on x86-64, 3, 2 and 0 % less on arm64 and 3, 1 and 0 % less with
    /// MSVC, no pitch slower in two samples. With Clang on Apple's cores it
    /// gained nothing in the mean and the blocks at 7 kHz ran 4 to 6 %
    /// slower: there, and with Clang elsewhere (not measured), a block works
    /// its kernel out as before.
#if (defined(__GNUC__) || defined(_MSC_VER)) && !defined(__clang__)
    static constexpr bool kTriangleBlocksKeep = true;
#else
    static constexpr bool kTriangleBlocksKeep = false;
#endif

    /// The factors of the kernel that cost the most to work out (the moments
    /// and a division): what the object keeps of it while its increment,
    /// its decay and its blend hold (see keptTriangleKernel()).
    struct TriangleKept
    {
        Phase after = 0.0;    ///< TriangleKernel::after.
        Phase before = 0.0;   ///< TriangleKernel::before.
        Phase k0 = 0.0;       ///< Half TriangleKernel::k0.
        Phase per = 0.0;      ///< TriangleKernel::per.
    };

    /// What stands for the kernel where a block's waveform is not the
    /// triangle (see polyStretches()).
    struct NoKernel {};

    // With a changing step, defer the division until an outgoing
    // corner needs it on the two-lane Apple kernels.
#if defined(DSPARK_OSC_APPLE_KERNELS)
    static constexpr bool kDeferCornerPeriod = true;
#else
    static constexpr bool kDeferCornerPeriod = false;
#endif

    /** @brief The kernel of triangleCorners() at the increment @p inc, the
     *         decay @p ell and the weight @p blend of the triangular kernel.
     *
     * Every sum takes at most one product that is not exact, and that one
     * is used nowhere else: a product that two sums take ((3 - b) lam^2) or
     * that a sum takes with another (the first term, the tail, k0) is
     * rounded on its own. A compiler that fuses a product with a sum only
     * where it finds both together would otherwise fuse it in a block,
     * which works the kernel out whole, and not in a sample that needs one
     * of the two sums. */
    template <bool MayStop = false>
    [[nodiscard]] static DSPARK_OSC_INLINE TriangleKernel triangleKernel(Phase inc, Phase ell, Phase blend) noexcept
    {
        TriangleKernel kn;
        const Phase lam = ell * inc;
        const Phase lead = (3.0 - blend) * lam;
        Phase tail = (3.0 - 3.0 * blend) * lam;
        DSPARK_OSC_ROUNDED(tail);
        Phase first = lead * (1.0 / 6.0);
        DSPARK_OSC_ROUNDED(first);
        Phase square = lead * lam;
        DSPARK_OSC_ROUNDED(square);
        Phase k0 = ell * (1.0 - inc) * lam * triangleMoment(lam * lam, blend);
        DSPARK_OSC_ROUNDED(k0);
        kn.lam = lam;
        kn.lead = first;
        kn.after = square - tail;
        kn.before = -(square + tail);
        kn.k0 = k0 + k0;
        kn.k1 = 2.0 * (lam * (1.0 - k0) - ell);
        // A step into this sample can cross an edge just as the pitch
        // stops. Only a step out needs this reciprocal, and a stopped
        // phase cannot reach another edge.
        if constexpr (!MayStop || !kDeferCornerPeriod)
        {
            Phase divisor = (MayStop && inc == 0.0) ? 1.0 : inc;
            // Keep the select before the divide even if the caller uses
            // the reciprocal only on the nonzero path.
            if constexpr (MayStop) DSPARK_OSC_ROUNDED(divisor);
            kn.per = 1.0 / divisor;
        }
        return kn;
    }

    /** @brief The factors of triangleKernel() an oscillator keeps (see
     *         keptTriangleKernel()), @p lam the decay over a sample
     *         @p ell @p inc. */
    [[nodiscard]] static DSPARK_OSC_INLINE TriangleKept triangleKeptAt(Phase inc, Phase ell, Phase blend,
                                                                      Phase lam) noexcept
    {
        TriangleKept kept;
        const Phase lead = (3.0 - blend) * lam;
        Phase tail = (3.0 - 3.0 * blend) * lam;
        DSPARK_OSC_ROUNDED(tail);
        Phase square = lead * lam;
        DSPARK_OSC_ROUNDED(square);
        Phase k0 = ell * (1.0 - inc) * lam * triangleMoment(lam * lam, blend);
        DSPARK_OSC_ROUNDED(k0);
        kept.after = square - tail;
        kept.before = -(square + tail);
        kept.k0 = k0;
        kept.per = 1.0 / inc;
        return kept;
    }

    /** @brief triangleKernel() from the factors @p kept of it: the ones
     *         left take three products. */
    [[nodiscard]] static DSPARK_OSC_INLINE TriangleKernel triangleKernelOf(Phase ell, Phase blend, Phase lam,
                                                                          const TriangleKept& kept) noexcept
    {
        TriangleKernel kn;
        Phase first = ((3.0 - blend) * lam) * (1.0 / 6.0);
        DSPARK_OSC_ROUNDED(first);
        kn.lam = lam;
        kn.lead = first;
        kn.after = kept.after;
        kn.before = kept.before;
        kn.k0 = kept.k0 + kept.k0;
        kn.k1 = 2.0 * (lam * (1.0 - kept.k0) - ell);
        kn.per = kept.per;
        return kn;
    }

    /**
     * @brief triangleKernel() at the oscillator's own increment @p inc
     *        (phaseInc_), decay and blend, the same values bit for bit: the
     *        factors that cost the most are worked out by the first sample
     *        next to an edge after any of the three has changed and kept in
     *        the integrator's slots (see TriangleStateOf) for the samples
     *        after it.
     *
     * getNextSample() takes the kernel from here. A block at a held pitch
     * takes the factors kept where they stand and keeps those of the
     * kernel it works out where kTriangleBlocksKeep says so (see
     * takeKeptKernel() and keepKernelOf()); elsewhere it works its own out
     * once, at its first sample next to an edge, and neither reads nor
     * writes what is kept. A block with frequencies works a kernel out at
     * every edge, as a pitch moved before every sample makes this do, and
     * leaves nothing kept.
     */
    [[nodiscard]] DSPARK_OSC_INLINE TriangleKernel keptTriangleKernel(Phase inc) noexcept
    {
        if constexpr (kTriangleKeepApart)
        {
            if (!triKept_) [[unlikely]] keepTriangleKernel(inc);
            const Phase ell = triEll_;
            const Phase blend = triBlend_;
            const Phase lam = ell * inc;
            TriangleKept kept;
            kept.after = tri_.keptAfter;
            kept.before = tri_.keptBefore;
            kept.k0 = tri_.keptK0;
            kept.per = tri_.keptPer;
            return triangleKernelOf(ell, blend, lam, kept);
        }
        else
        {
            const Phase ell = triEll_;
            const Phase blend = triBlend_;
            const Phase lam = ell * inc;
            TriangleKept kept;
            if (triKept_)
            {
                kept.after = tri_.keptAfter;
                kept.before = tri_.keptBefore;
                kept.k0 = tri_.keptK0;
                kept.per = tri_.keptPer;
            }
            else
            {
                kept = triangleKeptAt(inc, ell, blend, lam);
                tri_.keptAfter = kept.after;
                tri_.keptBefore = kept.before;
                tri_.keptK0 = kept.k0;
                tri_.keptPer = kept.per;
                triKept_ = true;
            }
            return triangleKernelOf(ell, blend, lam, kept);
        }
    }

    /** @brief Works the factors keptTriangleKernel() keeps out at the
     *         increment @p inc and keeps them: out of line, once a change
     *         of pitch (see kTriangleKeepApart). */
    DSPARK_NOINLINE void keepTriangleKernel(Phase inc) noexcept
    {
        const Phase ell = triEll_;
        const Phase blend = triBlend_;
        const TriangleKept kept = triangleKeptAt(inc, ell, blend, ell * inc);
        tri_.keptAfter = kept.after;
        tri_.keptBefore = kept.before;
        tri_.keptK0 = kept.k0;
        tri_.keptPer = kept.per;
        triKept_ = true;
    }

    /** @brief A block's kernel at the increment @p inc (phaseInc_) from the
     *         factors kept, where they stand: @p kn takes it and @p known
     *         says so (see kTriangleBlocksKeep). */
    DSPARK_OSC_INLINE void takeKeptKernel([[maybe_unused]] Phase inc, [[maybe_unused]] TriangleKernel& kn,
                                          [[maybe_unused]] bool& known) noexcept
    {
        if constexpr (kTriangleBlocksKeep)
        {
            if (!triKept_) return;
            const Phase ell = triEll_;
            const Phase blend = triBlend_;
            TriangleKept kept;
            kept.after = tri_.keptAfter;
            kept.before = tri_.keptBefore;
            kept.k0 = tri_.keptK0;
            kept.per = tri_.keptPer;
            kn = triangleKernelOf(ell, blend, ell * inc, kept);
            known = true;
        }
    }

    /** @brief Keeps the factors of the kernel @p kn that a block worked out
     *         at the oscillator's own increment (half its k0 is the factor
     *         itself, exactly; see kTriangleBlocksKeep). */
    DSPARK_OSC_INLINE void keepKernelOf([[maybe_unused]] const TriangleKernel& kn) noexcept
    {
        if constexpr (kTriangleBlocksKeep)
        {
            tri_.keptAfter = kn.after;
            tri_.keptBefore = kn.before;
            tri_.keptK0 = 0.5 * kn.k0;
            tri_.keptPer = kn.per;
            triKept_ = true;
        }
    }

    /**
     * @brief triangleValue() for getNextSample(): at the oscillator's own
     *        increment @p inc, which the step into the sample took too, with
     *        the kernel from keptTriangleKernel().
     */
    [[nodiscard]] DSPARK_OSC_INLINE T triangleValueHeld(Phase ph, Phase inc) noexcept
    {
        const bool high = ph < 0.5;
        const Phase level = high ? 1.0 : -1.0;
        // The phase within its half (exact).
        const Phase r = high ? ph : ph - 0.5;
        Phase raw = level;
        Phase shape = 0.0;
        if ((r < inc) | (r > 0.5 - inc)) [[unlikely]]
        {
            Phase carry = -1.0;
            triangleCorners<true>(r, inc, inc, keptTriangleKernel(inc), level, carry, raw, shape);
        }
        return triangleOutOf(raw, shape, inc, triNorm_, tri_);
    }

    /**
     * @brief The PolyBLEP triangle's sample at the phase @p ph: the analog
     *        curve smoothed by a kernel of two samples' support, sampled at
     *        the sample's own phase and normalized by @p norm. @p inc is the
     *        sample's increment, @p in the increment of the step into it
     *        (@p inc while the pitch holds), @p ell the decay
     *        -ln(1 - inc) / inc of the integrator's leak 1 - inc (see
     *        triEll_), @p blend the weight of the triangular kernel
     *        1 - |t| beside the parabolic one 3/4 (1 - t^2) in the kernel
     *        (see triangleBlendAt()).
     *
     * The curve is the leaky integral of the square of 1 and -1, two
     * exponential arcs a cycle. Smoothed, it is the integrator @p tri driven
     * by the square's level, where only the samples within an increment of
     * an edge are corrected (see triangleCorners()); clear of every edge the
     * sample is the integrator's output itself, which processBlock() writes
     * in closed form. The recursion runs in double (framework rule for
     * recursive state): with a float accumulator, slow LFO rates quantise
     * near the peaks.
     *
     * One formula for getNextSample() and for every block (see
     * polyStretches(), polyLoopUnits() and movingTriangleRun()), so that they
     * agree bit for bit.
     */
    template <class Tri>
    [[nodiscard]] static DSPARK_OSC_INLINE T triangleValue(Phase ph, Phase inc, Phase in, Phase ell, Phase blend,
                                                           T norm, Tri& tri) noexcept
    {
        const bool high = ph < 0.5;
        const Phase level = high ? 1.0 : -1.0;
        // The phase within its half (exact).
        const Phase r = high ? ph : ph - 0.5;
        Phase raw = level;
        Phase shape = 0.0;
        if ((r < in) | (r > 0.5 - inc)) [[unlikely]]
        {
            Phase carry = -1.0;
            triangleCorners<false, kDeferCornerPeriod>(r, inc, in, triangleKernel<true>(inc, ell, blend),
                                                       level, carry, raw, shape);
        }
        return triangleOutOf(raw, shape, inc, norm, tri);
    }

    /**
     * @brief triangleValue() in a block at a held pitch: the kernel @p kn
     *        worked out once for the block (see triangleKernel()) and the
     *        quotient @p carry handed on from the sample before (see
     *        triangleCorners()).
     */
    template <class Tri>
    [[nodiscard]] static DSPARK_OSC_INLINE T triangleValueIn(Phase ph, Phase inc, const TriangleKernel& kn,
                                                             Phase& carry, T norm, Tri& tri) noexcept
    {
        Phase raw = 0.0;
        Phase shape = 0.0;
        triangleDriveIn(ph, inc, kn, carry, raw, shape);
        return triangleOutOf(raw, shape, inc, norm, tri);
    }

    /**
     * @brief What triangleValueIn() hands the integrator for the sample at
     *        the phase @p ph: its drive @p raw and the correction of its
     *        output @p shape. Neither depends on the integrator, so a block
     *        works them out ahead of the samples before (see
     *        polyStretches()).
     */
    static DSPARK_OSC_INLINE void triangleDriveIn(Phase ph, Phase inc, const TriangleKernel& kn, Phase& carry,
                                                  Phase& raw, Phase& shape) noexcept
    {
        const bool high = ph < 0.5;
        const Phase level = high ? 1.0 : -1.0;
        const Phase r = high ? ph : ph - 0.5;
        raw = level;
        shape = 0.0;
        if ((r < inc) | (r > 0.5 - inc)) [[unlikely]] triangleCorners<false>(r, inc, inc, kn, level, carry, raw, shape);
        else carry = -1.0;
    }

    /**
     * @brief triangleValue()'s corrections of a sample next to an edge: @p r
     *        its phase within the half it lies in, @p level that half's level
     *        (the edge after it changes the level by -2 @p level, the edge
     *        before it by 2 @p level). The drive @p raw takes the residual of
     *        the sample after an edge, and @p shape the correction of the
     *        output.
     *
     * Over a sample's interval the curve decays by lam = ell inc. With the
     * edge's place d in the interval (0 at the sample before it, 1 at the
     * sample after), the kernel centred on the sample before reaches past
     * the edge by d, and the one centred on the sample after reaches before
     * it by q = 1 - d. With b the kernel's weight on the triangular shape
     * (see triangleKernel()):
     *
     * - the sample before an edge, d = (r - (0.5 - inc)) / inc: its output
     *   less level d^3 ((3 - b) lam phi3(-lam d) - 3 (1 - b) lam d phi4(-lam d));
     * - the sample after it, q = 1 - r / in: its output plus
     *   level q^3 ((3 - b) lam phi3(lam q) - 3 (1 - b) lam q phi4(lam q)),
     *   and its drive plus level 2 (q phi1(lam q) k1 - k0), with
     *   k0 = ell (1 - inc) lam m, k1 = lam (1 - k0) - ell and m the kernel's
     *   moments against the exponential (see triangleMoment()), both kept
     *   doubled in the kernel: the integrator then holds the smoothed curve
     *   on every later sample clear of an edge.
     *
     * phi_j(x) is the sum of x^i / (i + j)! (phi4 to its fifth term, and
     * phi1 = 1 + x / 2 + x^2 / 6 + x^3 phi4 from it), and with
     * phi3(x) = 1/6 + x phi4(x) a corner is s^3 ((3 - b) lam / 6 + s phi4 B)
     * with B the kernel's factor past or before the edge: every sample stays
     * within 1e-7 of the exact smoothing up to 13 kHz at 44.1 kHz. Both
     * polynomials are summed from x and x^2 side by side: the drive of the
     * sample after an edge, which the integrator waits for, comes after
     * half the products in a row that a sum term by term would take.
     *
     * Every sum takes at most one product that is not exact, used nowhere
     * else, so that a compiler that fuses products with sums fuses the same
     * ones wherever this is inlined; a corner, which a sum takes with the
     * other, the level's share of k0 and each quotient are rounded on their
     * own.
     *
     * The quotients are products by the samples a cycle (1 / inc, in the
     * kernel; 1 / in for a sample after an edge that has to place it
     * itself, which getNextSample() takes from the kernel too, its step
     * into the sample having taken the sample's own increment: Same). The
     * sample after an edge multiplies the same numerator by
     * the same reciprocal as the sample before it (r - (0.5 - inc) there is
     * r + inc - 0.5 here, exactly on the grid): a block hands the quotient
     * on in @p carry (negative for none), and leaves there this sample's d
     * when it lies before an edge, so that a block at a held pitch divides
     * once. With DeferPeriod the caller leaves the outgoing reciprocal
     * to this function. Only a strictly positive step can need it.
     */
    template <bool Same, bool DeferPeriod = false>
    static DSPARK_OSC_INLINE void triangleCorners(Phase r, Phase inc, Phase in, const TriangleKernel& kn, Phase level,
                                                  Phase& carry, Phase& raw, Phase& shape) noexcept
    {
        Phase corner = 0.0;
        if (r < in)
        {
            Phase past = carry;
            if (past < 0.0)
            {
                Phase perIn = kn.per;
                if constexpr (!Same) perIn = 1.0 / in;
                past = r * perIn;
                DSPARK_OSC_ROUNDED(past);
            }
            const Phase q = 1.0 - past;
            const Phase x = kn.lam * q;
            const Phase x2 = x * x;
            const Phase p4 = trianglePhi4(x, x2);
            // phi1 (the product by a half is exact).
            const Phase p1Low = 1.0 + 0.5 * x;
            const Phase p1Mid = p1Low + x2 * (1.0 / 6.0);
            const Phase p1 = p1Mid + (x2 * x) * p4;
            // level (q phi1 k1 - k0), the level's products exact and off the
            // integrator's way.
            const Phase weight = (level * q) * kn.k1;
            Phase rest = level * kn.k0;
            DSPARK_OSC_ROUNDED(rest);
            const Phase residual = weight * p1 - rest;
            raw += residual;
            corner = triangleCorner(kn.lead, kn.after, q, p4);
        }
        carry = -1.0;
        if (r > 0.5 - inc)
        {
            Phase perOut = kn.per;
            if constexpr (DeferPeriod)
            {
                // A step can reach this corner only when it is positive.
                Phase step = inc;
                DSPARK_OSC_ROUNDED(step);
                perOut = 1.0 / step;
            }
            Phase d = (r - (0.5 - inc)) * perOut;
            DSPARK_OSC_ROUNDED(d);
            carry = d;
            const Phase x = -(kn.lam * d);
            corner -= triangleCorner(kn.lead, kn.before, d, trianglePhi4(x, x * x));
        }
        shape = level * corner;
    }

    /** @brief phi4(x) = 1/4! + x/5! + x^2/6! + x^3/7! + x^4/8! from x and
     *         @p x2 = x^2, two terms at a time (see triangleCorners()). */
    static DSPARK_OSC_INLINE Phase trianglePhi4(Phase x, Phase x2) noexcept
    {
        const Phase low = (1.0 / 24.0) + x * (1.0 / 120.0);
        const Phase mid = (1.0 / 720.0) + x * (1.0 / 5040.0);
        const Phase high = mid + x2 * (1.0 / 40320.0);
        return low + x2 * high;
    }

    /** @brief s^3 (@p lead + s @p p4 @p factor), rounded on its own: the
     *         output's correction of a corner reached by @p s (see
     *         triangleCorners()). */
    static DSPARK_OSC_INLINE Phase triangleCorner(Phase lead, Phase factor, Phase s, Phase p4) noexcept
    {
        const Phase s3 = s * s * s;
        const Phase t = s * p4;
        Phase c = s3 * (lead + t * factor);
        DSPARK_OSC_ROUNDED(c);
        return c;
    }

    /**
     * @brief The smoothing kernel's moment against the exponential at
     *        lam^2 = @p lam2, for the weight @p blend of the triangular
     *        kernel (see triangleCorners()): the integral of K(t) e^(lam t)
     *        over the kernel, less 1, over lam^2, to its third term.
     *
     * The parabolic kernel's is 1/10 + lam^2 / 280 + lam^4 / 15120, the
     * triangular one's 1/12 + lam^2 / 360 + lam^4 / 20160, and the mixture's
     * the sum of both weighted. Every sum takes one product.
     */
    static DSPARK_OSC_INLINE Phase triangleMoment(Phase lam2, Phase blend) noexcept
    {
        const Phase m0 = 0.1 - blend * (1.0 / 60.0);
        const Phase m1 = (1.0 / 280.0) - blend * (1.0 / 1260.0);
        const Phase m2 = (1.0 / 15120.0) - blend * (1.0 / 60480.0);
        return m0 + lam2 * (m1 + lam2 * m2);
    }

    /// The ways renderPoly() writes a PolyBLEP block (see polyWay()): by
    /// stretches, those clear of every edge in closed form and the samples
    /// next to an edge by the per-sample formula, the edges' windows walked
    /// by integer sums; on the vector kernels with every branch of that
    /// formula by a selection; through the formula one sample at a time with
    /// the state in registers.
    static constexpr int kPolyStretches = 0;
    static constexpr int kPolyVector = 1;
    static constexpr int kPolyLoop = 2;
    /// processBlock()'s own loop (a block below the pitch where nearly every
    /// sample is next to a discontinuity, which the kernels do not take).
    static constexpr int kPolyQuiet = 3;

    /**
     * @brief Where each way of writing a PolyBLEP block pays, for one
     *        waveform (see polyWay()).
     *
     * Chosen from a sweep of every way over the increments, in blocks of 16,
     * 64 and 512 with the pitch steady and moved before every block, and from
     * the cells of a fixed set of notes, on several processors of each
     * target: where they disagree, the bounds that are slower on none. A
     * block shorter than kPolyShortBlock goes by processBlock()'s own loop up
     * to `own`, on the vector kernels above `shortVector`, through the
     * per-sample formula on the phase in units between. A longer block that
     * spans `ownSpan` cycles at most (and lies below kBlockSawInc or
     * kBlockPulseInc) goes by processBlock()'s own loop; another on the vector
     * kernels above `midVector` (`longVector` from kPolyLongBlock samples),
     * through the formula on the units above `midUnits` (`longUnits`), by
     * stretches below.
     */
    struct PolyBounds
    {
        Phase own, shortVector, midUnits, midVector, longUnits, longVector, ownSpan;
    };
    /// A bound no increment reaches.
    static constexpr Phase kPolyNever = 1.0;
    /// The bounds by kernel set (without the vector kernels, then with them,
    /// see plainBlepWide()) and waveform (saw, pulse, triangle). The triangle
    /// never takes the vector kernels: its leaky integrator runs one sample
    /// at a time, and the formula on the units costs less there.
#if defined(DSPARK_OSC_APPLE_KERNELS)
    static constexpr PolyBounds kPolyBounds[2][3] = {
        { { 1.0 / 32.0, kPolyNever, 0.06, kPolyNever, 0.1, kPolyNever, 1.25 },
          { 0.01, kPolyNever, 0.02, kPolyNever, 0.04, kPolyNever, 0.5 },
          { 1.0 / 32.0, kPolyNever, 1.0 / 32.0, kPolyNever, 0.035, kPolyNever, 0.5 } },
        { { 1.0 / 32.0, kPolyNever, 0.06, kPolyNever, 0.1, kPolyNever, 1.25 },
          { 0.01, kPolyNever, 0.02, 0.2, 0.04, 0.2, 0.5 },
          { 1.0 / 32.0, kPolyNever, 1.0 / 32.0, kPolyNever, 0.035, kPolyNever, 0.5 } } };
#elif defined(__aarch64__) || defined(_M_ARM64)
    static constexpr PolyBounds kPolyBounds[2][3] = {
        { { 0.035, kPolyNever, 0.07, kPolyNever, 0.1, kPolyNever, 1.25 },
          { 0.02, kPolyNever, 0.045, kPolyNever, 0.06, kPolyNever, 0.5 },
          { 1.0 / 32.0, kPolyNever, 1.0 / 32.0, kPolyNever, 0.045, kPolyNever, 0.5 } },
        { { 0.035, kPolyNever, 0.07, kPolyNever, 0.1, kPolyNever, 1.25 },
          { 0.02, kPolyNever, 0.045, kPolyNever, 0.06, kPolyNever, 0.5 },
          { 1.0 / 32.0, kPolyNever, 1.0 / 32.0, kPolyNever, 0.045, kPolyNever, 0.5 } } };
#else
    static constexpr PolyBounds kPolyBounds[2][3] = {
        { { 0.04, kPolyNever, 0.055, kPolyNever, 0.075, kPolyNever, 3.0 },
          { 0.02, kPolyNever, 0.085, kPolyNever, 0.085, kPolyNever, 0.5 },
          { 1.0 / 32.0, kPolyNever, 1.0 / 32.0, kPolyNever, 0.045, kPolyNever, 1.5 } },
        { { 0.05, 0.05, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 3.0 },
          { 1.0 / 16.0, 1.0 / 16.0, 0.05, 0.05, 0.05, 0.05, 0.5 },
          { 1.0 / 32.0, kPolyNever, 1.0 / 32.0, kPolyNever, 0.045, kPolyNever, 1.5 } } };
#endif
    /// The pulse whose edges lie closer than two increments (see
    /// polyApart()) takes both residuals on every lane: on the kernels in
    /// longer blocks only from this increment.
    static constexpr Phase kPolyVectorTightInc = 1.0 / 20.0;
    /// The saw's short blocks between these two increments go by the
    /// per-sample formula on the units where the kernels would take them:
    /// above an eighth, a core with a fast predictor runs that formula as
    /// fast as the kernels' call costs (measured on a Xeon 6975P), up to
    /// where the corrections of nearly every sample repay the call
    /// everywhere.
    static constexpr Phase kPolySawShortLoopInc[2] = { 1.0 / 8.0, 0.21 };
    /// Blocks from which the long bounds hold.
    static constexpr size_t kPolyLongBlock = 128;
    /// Whether polyWay() sends a short block to the per-sample formula before
    /// any other test: on Apple's cores, where no short block takes the
    /// kernels, the block function so laid out ran up to a tenth faster;
    /// elsewhere the tests in the order below did (the per-sample loop in
    /// line in an x86 build without the AVX2 kernels up to a fifth).
#if defined(DSPARK_OSC_APPLE_KERNELS)
    static constexpr bool kPolyShortFirst = true;
#else
    static constexpr bool kPolyShortFirst = false;
#endif

    /** @brief Which way a PolyBLEP block of @p n samples of the waveform W
     *         goes at the increment @p inc (@p width the pulse's). */
    template <Waveform W>
    [[nodiscard]] static int polyWay(Phase inc, size_t n, [[maybe_unused]] double width) noexcept
    {
        constexpr int w = (W == Waveform::Saw) ? 0 : (W == Waveform::Square) ? 1 : 2;
        // Where the build has no vector kernels this is known when it is
        // compiled, and their ways drop out of the code. The order of the
        // tests decides how the compiler lays out the block function around
        // the per-sample loop in line (see kPolyShortFirst).
        const bool wide = detail::plainBlepWide();
        const PolyBounds& b = kPolyBounds[wide ? 1 : 0][w];
        if constexpr (kPolyShortFirst)
        {
            if (n < kPolyShortBlock) return kPolyLoop;
        }
        if constexpr (W != Waveform::Triangle)
        {
            if (wide && n >= kPlainBlepRun)
            {
                if (n < kPolyShortBlock)
                {
                    if (inc > b.shortVector)
                    {
                        bool take = true;
                        if constexpr (W == Waveform::Saw)
                            take = !(inc > kPolySawShortLoopInc[0] && inc <= kPolySawShortLoopInc[1]);
                        if (take) return kPolyVector;
                    }
                }
                else if (inc > ((n < kPolyLongBlock) ? b.midVector : b.longVector))
                {
                    if constexpr (W == Waveform::Saw) return kPolyVector;
                    else if (inc > kPolyVectorTightInc || polyApart(width, inc)) return kPolyVector;
                }
            }
            // processBlock() sends a short block here from `own` (see
            // polyLimit_).
            constexpr Phase limit = (W == Waveform::Saw) ? kBlockSawInc : kBlockPulseInc;
            if (inc <= limit
                && ((n < kPolyShortBlock) ? inc <= b.own
                                          : static_cast<Phase>(static_cast<std::int64_t>(n)) * inc <= b.ownSpan))
                return kPolyQuiet;
        }
        // polyStretches() takes increments below a third of a cycle.
        if (n < kPolyShortBlock || !(inc < 0.3)) return kPolyLoop;
        if (inc > ((n < kPolyLongBlock) ? b.midUnits : b.longUnits)) return kPolyLoop;
        return kPolyStretches;
    }

    /** @brief Whether the pulse of @p width has its edges at least two
     *         increments @p inc apart (and a guard against the rounding of
     *         the phase relative to the falling edge). */
    [[nodiscard]] static bool polyApart(double width, Phase inc) noexcept
    {
        const Phase gap = inc + inc + 2.0 * kPolyGuard;
        return width >= gap && width <= 1.0 - gap;
    }

    /**
     * @brief Samples from the phase @p r units past the start of an edge's
     *        window (outside it) to the start of its next one: the least s
     *        with r + s @p du at least a cycle. @p perUnit is 1 / du, for an
     *        estimate that integer sums then settle; @p du is at least one.
     */
    [[nodiscard]] static DSPARK_OSC_INLINE std::uint64_t toEdgeWindow(std::uint64_t r, std::uint64_t du, Phase perUnit) noexcept
    {
        const std::uint64_t left = kCycleUnits - r;
        auto s = static_cast<std::uint64_t>(static_cast<Phase>(static_cast<std::int64_t>(left)) * perUnit);
        while (s > 1 && (s - 1) * du >= left) --s;
        while (s * du < left) ++s;
        return s;
    }

    /**
     * @brief The windows of one edge as polyStretches() walks them: the
     *        samples whose phase lies within `span` units starting `reach`
     *        before the edge, about the cycle.
     *
     * `at` is the first sample of the window in hand (or of the next one),
     * `end` one past its last, `endOffset` how far the sample at `end` lies
     * past the window's start. Leaving a window, the next one starts either
     * `gap` or `gap + 1` samples after `end`: the sample at end is between
     * span and span + du past the start, and the windows recur every cycle.
     * The gap is worked out when a window is first left (0 until then): a
     * short block often leaves none. Every step is an integer sum on the
     * phase grid.
     */
    struct EdgeWindows
    {
        std::int64_t at = 0;
        std::int64_t end = 0;
        std::uint64_t endOffset = 0;
        std::uint64_t span = 0;
        std::uint64_t gap = 0;

        /** @brief The window from the sample at @p first, @p offset (below
         *         span) past its start. */
        DSPARK_OSC_INLINE void enter(std::int64_t first, std::uint64_t offset, std::uint64_t du) noexcept
        {
            at = first;
            std::int64_t len = 0;
            while (offset < span)
            {
                offset += du;
                ++len;
            }
            end = first + len;
            endOffset = offset;
        }
        /** @brief On to the next window (@p perUnit as toEdgeWindow()). */
        DSPARK_OSC_INLINE void next(std::uint64_t du, Phase perUnit) noexcept
        {
            if (gap == 0) gap = toEdgeWindow(span + du - 1, du, perUnit);
            const std::uint64_t s = (endOffset + gap * du >= kCycleUnits) ? gap : gap + 1;
            enter(end + static_cast<std::int64_t>(s), endOffset + s * du - kCycleUnits, du);
        }
    };

    /**
     * @brief The stretch of @p m samples (all clear of every edge's window)
     *        in closed form, as the per-sample formula with its residuals at
     *        zero gives it: the saw's ramp (exact on the grid), the pulse's
     *        level less @p dc, the triangle's integrator over its level.
     *        @p ph is the phase of the first sample, @p edgeAt the falling
     *        edge.
     */
    template <Waveform W, class Tri>
    static DSPARK_OSC_INLINE void polyStretch(T* to, int m, Phase ph, Phase inc, double edgeAt, [[maybe_unused]] T dc,
                                              [[maybe_unused]] T norm, [[maybe_unused]] Tri& tri) noexcept
    {
        if constexpr (W == Waveform::Saw)
        {
            (void) edgeAt;
            if (m >= 8)
            {
                detail::rampBlock(to, m, 2.0 * ph - 1.0, 2.0 * inc);
            }
            else
            {
                // The ramp's values one at a time: v0 + j dv, every sum
                // exact on the grid, as the ramp kernel's.
                const Phase v0 = 2.0 * ph - 1.0, dv = 2.0 * inc;
                for (int j = 0; j < m; ++j)
                    to[j] = static_cast<T>(v0 + static_cast<Phase>(j) * dv);
            }
        }
        else if constexpr (W == Waveform::Square)
        {
            const T level = static_cast<T>(((ph < edgeAt) ? 1.0 : -1.0) - static_cast<Phase>(dc));
            if (m >= 8) detail::fillBlep(to, m, level);
            else
                for (int j = 0; j < m; ++j) to[j] = level;
        }
        else
        {
            (void) edgeAt;
            const double level = (ph < 0.5) ? 1.0 : -1.0;
            triangleRun(tri, to, 0, m, inc, norm, inc > kTriangleSingleInc, [level](int) noexcept { return level; });
        }
    }

#if defined(DSPARK_OSC_PULSE_AVX2)
    // With a fixed nonzero step, a crossing has exactly two sample
    // positions, clipped at the block ends. The distance at the second
    // position is less than a step. Advance that distance by the
    // remainder of one period, with no accumulation of rounding.
    struct FixedPulseEdge
    {
        std::int64_t post;
        std::uint64_t distance;

        DSPARK_OSC_INLINE void advance(std::int64_t whole, std::uint64_t extra, std::uint64_t du) noexcept
        {
            const std::uint64_t sum = distance + extra;
            const bool early = sum >= du;
            distance = early ? sum - du : sum;
            post += whole - static_cast<int>(early);
        }
    };

    static DSPARK_OSC_INLINE FixedPulseEdge firstPulseEdge(std::uint64_t h, std::uint64_t du,
                                                           Phase perUnit, int n) noexcept
    {
        if (h < du) return {0, h};
        if (n <= 4096 && h + static_cast<std::uint64_t>(n) * du < kCycleUnits)
            return {static_cast<std::int64_t>(n) + 2, 0};
        const auto steps = toEdgeWindow(h, du, perUnit);
        return {static_cast<std::int64_t>(steps), h + steps * du - kCycleUnits};
    }

    template <bool Fall>
    static DSPARK_OSC_INLINE Phase fixedPulseFraction(std::uint64_t h, [[maybe_unused]] std::uint64_t edge,
                                                       [[maybe_unused]] Phase width, Phase span) noexcept
    {
        if constexpr (Fall)
            return (static_cast<Phase>(static_cast<std::int64_t>(h + edge)) - width * kGridUnits) / span;
        return static_cast<Phase>(static_cast<std::int64_t>(h)) / span;
    }

    template <class Tri>
    DSPARK_OSC_INLINE void fixedPulseSpans(T* out, int n, std::uint64_t u, std::uint64_t du,
                                            Phase inc, Phase perUnit, Tri& tri) noexcept
    {
        constexpr std::uint64_t mask = kCycleUnits - 1;
        const std::uint64_t edge = edgeUnits_;
        const Phase width = static_cast<Phase>(pulseWidth_);
        const Phase dc = static_cast<Phase>(pulseDc_);
        const std::int64_t count = n;
        auto rise = firstPulseEdge(u, du, perUnit, n);
        auto fall = firstPulseEdge((u - edge) & mask, du, perUnit, n);
        const auto period = toEdgeWindow(0, du, perUnit);
        const auto whole = static_cast<std::int64_t>(period);
        const auto extra = period * du - kCycleUnits;
        const bool active = du >= kLeastWhole;
        Phase span = static_cast<Phase>(static_cast<std::int64_t>(du));
        DSPARK_OSC_ROUNDED(span);
        std::int64_t k = 0;
        while (k < count)
        {
            const std::int64_t first = std::min(rise.post, fall.post) - 1;
            if (k < first)
            {
                const auto stop = std::min(first, count);
                const auto at = (u + static_cast<std::uint64_t>(k) * du) & mask;
                polyStretch<Waveform::Square>(out + k, static_cast<int>(stop - k), phaseOf(at), inc,
                                              width, pulseDc_, triNorm_, tri);
                k = stop;
                if (k == count) return;
            }

            const auto at = (u + static_cast<std::uint64_t>(k) * du) & mask;
            Phase raw = (at < edge) ? 1.0 : -1.0;
            if (rise.post <= k + 1)
            {
                if (active)
                {
                    const Phase t = fixedPulseFraction<false>(rise.distance, edge, width, span);
                    raw += (rise.post == k) ? blepAfter(t) : blepAhead(t);
                }
                if (rise.post == k) rise.advance(whole, extra, du);
            }
            if (fall.post <= k + 1)
            {
                if (active)
                {
                    const Phase t = fixedPulseFraction<true>(fall.distance, edge, width, span);
                    raw -= (fall.post == k) ? blepAfter(t) : blepAhead(t);
                }
                if (fall.post == k) fall.advance(whole, extra, du);
            }
            out[k++] = static_cast<T>(raw - dc);
        }
    }

#endif
    /**
     * @brief renderPolyRun() by stretches: @p n samples from the grid units
     *        @p u on, by @p du a sample (at least one unit, an increment below
     *        a third of a cycle).
     *
     * Every edge has a window of phases about it, at least an increment
     * either side (and the guard where the edge is not on the grid): only a
     * sample inside one can have a residual other than zero. Each stretch
     * clear of every window is written in closed form (polyStretch()), and
     * each sample inside a window by the per-sample formula; where the
     * pulse's edges lie apart (see polyApart()), by its part for the edge the
     * window belongs to, the other's residual being zero. Where a sample
     * lies against a window is an integer sum on the grid.
     */
    template <Waveform W, class Tri>
    DSPARK_OSC_INLINE void polyStretches(T* out, int n, std::uint64_t u, std::uint64_t du, Phase inc, Phase perUnit,
                                         [[maybe_unused]] bool apart, Tri& tri) noexcept
    {
        constexpr bool kTwoEdges = (W != Waveform::Saw);
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        constexpr std::int64_t kNever = std::int64_t(1) << 62;
        [[maybe_unused]] const T width = pulseWidth_, dc = pulseDc_, norm = triNorm_;
        [[maybe_unused]] const Phase ell = triEll_, blend = triBlend_;
        // The triangle's kernel, worked out at the first sample in a window,
        // and the quotient the sample after an edge takes from the one before
        // (see triangleCorners()). The drives and corrections of the two
        // samples a stretch ends before are worked out ahead of the stretch:
        // those of sample aheadAt and of the next, up to aheadEnd. (The
        // kernel is an empty object in the other waveforms' block.)
        [[maybe_unused]] std::conditional_t<W == Waveform::Triangle, TriangleKernel, NoKernel> kn;
        [[maybe_unused]] bool known = false;
        if constexpr (W == Waveform::Triangle) takeKeptKernel(inc, kn, known);
        [[maybe_unused]] Phase carry = -1.0;
        [[maybe_unused]] Phase aheadRaw = 0.0, aheadShape = 0.0;
        [[maybe_unused]] Phase nextRaw = 0.0, nextShape = 0.0;
        [[maybe_unused]] std::int64_t aheadAt = 0;
        [[maybe_unused]] std::int64_t aheadEnd = 0;
        const double edgeAt = (W == Waveform::Square) ? static_cast<double>(width) : 0.5;
        // The wrap window spans one increment on each side. The guard
        // widens the second window here. The formula still checks the
        // exact side of the pulse before it takes a residual.
        const std::uint64_t guard = (inc >= 1e-10) ? kPolyGuardUnits : 0;
        const std::uint64_t span0 = du + du;
        const std::uint64_t reach1 = du + guard, span1 = reach1 + reach1;
        const std::uint64_t r0 = (u + du) & kMask;
        const std::uint64_t r1 = kTwoEdges ? ((u - edgeUnits_ + reach1) & kMask) : 0;
        EdgeWindows w0, w1;
        // The block's last sample lies this far past its first.
        const std::uint64_t last = static_cast<std::uint64_t>(n - 1) * du;
        const auto start = [&](EdgeWindows& w, std::uint64_t r, std::uint64_t span) noexcept {
            w.span = span;
            if (r < span) w.enter(0, r, du);
            else if (n <= 4096 && r + last < kCycleUnits) w.at = w.end = kNever;   // no window in the block
            else
            {
                const std::uint64_t s = toEdgeWindow(r, du, perUnit);
                w.enter(static_cast<std::int64_t>(s), r + s * du - kCycleUnits, du);
            }
        };
        start(w0, r0, span0);
        if constexpr (kTwoEdges) start(w1, r1, span1);
        else w1.at = w1.end = kNever;
        const std::int64_t count = n;
        std::int64_t k = 0;
        for (;;)
        {
            const std::int64_t first = std::min(w0.at, w1.at);
            if (first >= count)
            {
                if (k < count)
                    polyStretch<W>(out + k, static_cast<int>(count - k), phaseOf((u + static_cast<std::uint64_t>(k) * du) & kMask),
                                   inc, edgeAt, dc, norm, tri);
                return;
            }
            if (first > k)
            {
                if constexpr (W == Waveform::Triangle)
                {
                    // What the integrator takes at the two samples past the
                    // stretch depends on their phases alone: worked out
                    // before the stretch is written, it is ready when the
                    // integrator gets there, where it would otherwise wait
                    // for the corrections of each edge. The sample before
                    // them lies in the stretch, clear of every edge.
                    if (!known)
                    {
                        kn = triangleKernel(inc, ell, blend);
                        known = true;
                        keepKernelOf(kn);
                    }
                    carry = -1.0;
                    aheadAt = first;
                    aheadEnd = std::min(first + 2, count);
                    const std::uint64_t firstUnits = u + static_cast<std::uint64_t>(first) * du;
                    triangleDriveIn(phaseOf(firstUnits & kMask), inc, kn, carry, aheadRaw, aheadShape);
                    if (first + 1 < count)
                        triangleDriveIn(phaseOf((firstUnits + du) & kMask), inc, kn, carry, nextRaw, nextShape);
                }
                polyStretch<W>(out + k, static_cast<int>(first - k), phaseOf((u + static_cast<std::uint64_t>(k) * du) & kMask),
                               inc, edgeAt, dc, norm, tri);
                k = first;
            }
            // Sample k lies in a window of one edge or of both.
            const bool wrap = w0.at <= k, fall = w1.at <= k;
            const Phase ph = phaseOf((u + static_cast<std::uint64_t>(k) * du) & kMask);
            if constexpr (W == Waveform::Saw)
            {
                out[k] = plainValue<W>(ph, inc, width, dc);
            }
            else if constexpr (W == Waveform::Triangle)
            {
                if (k < aheadEnd)
                {
                    const bool head = (k == aheadAt);
                    out[k] = triangleOutOf(head ? aheadRaw : nextRaw, head ? aheadShape : nextShape, inc, norm, tri);
                }
                else
                {
                    if (!known)
                    {
                        kn = triangleKernel(inc, ell, blend);
                        known = true;
                        keepKernelOf(kn);
                    }
                    out[k] = triangleValueIn(ph, inc, kn, carry, norm, tri);
                }
            }
            else
            {
                Phase drive;
                if (apart && wrap != fall)
                {
                    const Phase level = (ph < edgeAt) ? 1.0 : -1.0;
                    if (wrap)
                    {
                        drive = level + polyBlep(ph, inc);
                    }
                    else
                    {
                        drive = level - fallingResidual<true>(ph, edgeAt, inc, inc);
                    }
                }
                else
                {
                    Phase raw = (ph < edgeAt) ? 1.0 : -1.0;
                    raw += polyBlep(ph, inc);
                    drive = raw - fallingResidual<true>(ph, edgeAt, inc, inc);
                }
                out[k] = static_cast<T>(drive - static_cast<Phase>(dc));
            }
            ++k;
            if (wrap && k == w0.end) w0.next(du, perUnit);
            if (fall && k == w1.end) w1.next(du, perUnit);
            if (k >= count) return;
        }
    }

    /**
     * @brief A PolyBLEP block through getNextSample()'s formula one sample
     *        at a time, the state in registers and the phase in units of the
     *        grid: @p n samples from the units @p at on (left at the phase
     *        after them), by @p du a sample, the increment @p inc.
     *
     * Every sample is what plainValue() returns for it, bit for bit. Where
     * its phase lies more than an increment from every edge, all its
     * residuals are zero and that is the ramp (exact as a count of units)
     * or the pulse's level less its dc, written as such (every sample, at
     * an increment below the least that polyBlep() corrects). Which samples
     * those are is found on the units, one integer comparison an edge: the
     * phase the next sample takes, (u + du) wrapped, lies below 2 du
     * exactly when u lies within an increment of the wrap, and then u below
     * du is the side after it (polyBlep()'s first branch); likewise from
     * the falling edge. Round its position up to an integer, keeping the
     * fractional part for the residual. plainValue()'s sums take each
     * residual where the sample lies near its edge: the other, zero, leaves
     * the sum as it is. One division an edge on the grid: the sample before
     * it divides the phase the next sample takes, which is the quotient the
     * sample after it divides (see blepAhead()), and hands that sample its
     * residual from it. The triangle's samples are triangleValue() on the
     * units, its corrections worked out only next to an edge.
     */
    template <Waveform W, class Tri>
    DSPARK_OSC_INLINE void polyLoopUnits(T* out, int n, std::uint64_t& at, std::uint64_t du, Phase inc,
                                         [[maybe_unused]] Tri& tri) noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        [[maybe_unused]] const T width = pulseWidth_, dc = pulseDc_, norm = triNorm_;
        // Near the wrap: next below this (none below polyBlep()'s least
        // increment). Where the sample just before an edge takes the
        // quotient of the one after it (DSPARK_OSC_SHARED_QUOTIENT), that
        // sample's residual is handed on, except to a block's first sample,
        // which divides for itself.
        constexpr bool kShared = DSPARK_OSC_SHARED_QUOTIENT;
        const bool none = inc < 1e-10;
        [[maybe_unused]] const std::uint64_t reach = none ? 0 : du + du;
        std::uint64_t u = at;
        if constexpr (W == Waveform::Saw)
        {
            Phase wrapAfter = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const std::uint64_t next = (u + du) & kMask;
                if (next < reach)
                {
                    // plainValue()'s saw with the residual of the side of
                    // the wrap the sample lies on.
                    const Phase ph = phaseOf(u);
                    Phase b;
                    if (u < du)
                        b = (kShared && i != 0) ? wrapAfter : blepAfter(ph / inc);
                    else
                        b = blepBeforeEdge(ph, next, inc, wrapAfter);
                    out[i] = static_cast<T>(2.0 * ph - 1.0 - b);
                }
                else
                {
                    out[i] = static_cast<T>(static_cast<Phase>(static_cast<std::int64_t>(u + u) - static_cast<std::int64_t>(kCycleUnits))
                                            * (1.0 / kGridUnits));
                }
                u = next;
            }
        }
        else if constexpr (W == Waveform::Triangle)
        {
            // triangleValue() on the units: the level is the half they lie
            // in, and the phase within that half is the phase of the units
            // below the half, exactly. A sample within an increment of an
            // edge has the units the next sample takes below 2 du within
            // their half (as the pulse's next to its wrap, for both edges at
            // once); only such samples can have corrections other than zero
            // (triangleCorners() decides), the others are the integrator over
            // the level. The kernel is worked out at the first of them, and
            // the sample after an edge takes the quotient of the one before.
            constexpr std::uint64_t kHalf = kCycleUnits / 2;
            const std::uint64_t window = du + du;
            TriangleKernel kn;
            bool known = false;
            takeKeptKernel(inc, kn, known);
            Phase carry = -1.0;
            for (int i = 0; i < n; ++i)
            {
                const std::uint64_t next = (u + du) & kMask;
                const Phase level = (u < kHalf) ? 1.0 : -1.0;
                Phase raw = level;
                Phase shape = 0.0;
                if ((next & (kHalf - 1)) < window) [[unlikely]]
                {
                    if (!known)
                    {
                        kn = triangleKernel(inc, triEll_, triBlend_);
                        known = true;
                        keepKernelOf(kn);
                    }
                    triangleCorners<false>(phaseOf(u & (kHalf - 1)), inc, inc, kn, level, carry, raw, shape);
                }
                out[i] = triangleOutOf(raw, shape, inc, norm, tri);
                u = next;
            }
        }
        else
        {
            // The level: a phase on the grid lies below the edge exactly when
            // its units lie below edgeUnits_ (rounded up). The edge lies on
            // the grid for a width in float (at least kMinPulseWidth, whose
            // units are whole); the half phase is then the phase of the units
            // h, exactly.
            const std::uint64_t below = edgeUnits_;
            constexpr bool kOnGrid = std::is_same_v<T, float>;
            const bool fallOnGrid = kOnGrid || phaseOf(below) == static_cast<Phase>(width);
            const Phase edgeAt = static_cast<Phase>(width);
            std::uint64_t h = (u + kCycleUnits - below) & kMask;
            const T highOut = static_cast<T>(1.0 - static_cast<Phase>(dc));
            const T lowOut = static_cast<T>(-1.0 - static_cast<Phase>(dc));
            Phase wrapAfter = 0.0, fallAfter = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const std::uint64_t next = (u + du) & kMask;
                const std::uint64_t hNext = (h + du) & kMask;
                const bool nearWrap = next < reach;
                const bool nearFall = hNext < reach;
                if (!(nearWrap || nearFall))
                {
                    out[i] = (u < below) ? highOut : lowOut;
                    u = next;
                    h = hNext;
                    continue;
                }
                // plainValue()'s sums, each residual where it is not zero
                // (see above).
                Phase raw = (u < below) ? 1.0 : -1.0;
                if (nearWrap)
                {
                    if (u < du)
                        raw += (kShared && i != 0) ? wrapAfter : blepAfter(phaseOf(u) / inc);
                    else
                        raw += blepBeforeEdge(phaseOf(u), next, inc, wrapAfter);
                }
                if (nearFall)
                {
                    if (fallOnGrid)
                    {
                        // The half phase is the phase of the units h.
                        if (h < du)
                            raw -= (kShared && i != 0) ? fallAfter : blepAfter(phaseOf(h) / inc);
                        else
                            raw -= blepBeforeEdge(phaseOf(h), hNext, inc, fallAfter);
                    }
                    else
                    {
                        raw -= fallingResidual<true>(phaseOf(u), edgeAt, inc, inc);
                    }
                }
                out[i] = static_cast<T>(raw - static_cast<Phase>(dc));
                u = next;
                h = hNext;
            }
        }
        at = u;
    }

    /** @brief triangleValue() from its drive @p raw and the correction of
     *         its output @p shape: the integrator at the increment @p inc,
     *         normalized by @p norm. */
    template <class Tri>
    static DSPARK_OSC_INLINE T triangleOutOf(Phase raw, Phase shape, Phase inc, T norm, Tri& tri) noexcept
    {
        const double y = (inc > kTriangleSingleInc) ? tri.single(inc, 1.0 - inc, raw) : tri.step(inc, 1.0 - inc, raw);
        return static_cast<T>(y + shape) * norm;
    }

    /**
     * @brief polyBlep()'s residual just after an edge, t = phase / increment
     *        in [0, 1): the same expression as there (and so the same
     *        rounding, on every target), written again rather than called
     *        from there, where Clang laid out the branches otherwise.
     */
    static DSPARK_OSC_MSVC_INLINE Phase blepAfter(Phase t) noexcept
    {
#if defined(DSPARK_OSC_APPLE_KERNELS)
  #pragma clang fp contract(on)
#endif
#if defined(DSPARK_OSC_X86_KERNELS)
        Phase square = t * t;
        DSPARK_OSC_ROUNDED(square);
        return t + t - square - 1.0;
#else
        return t + t - t * t - 1.0;
#endif
    }

    /**
     * @brief polyBlep()'s residual just before an edge, from d = (phase -
     *        (1 - increment)) / increment in [0, 1): d squared, rounded on
     *        its own (the polynomial (t + 1)^2 of the sample's place t = d - 1
     *        before the edge).
     *
     * The numerator is exact (both terms within a factor of two), and on
     * the grid it is the phase the sample after the edge takes: d is then,
     * bit for bit, the quotient that sample divides for its own residual
     * (blepAfter()), and one division serves both. Against the residual
     * worked out exactly its error stays within a unit in the last place of
     * the output, as the form in t's does (blepBefore(), on Apple's cores,
     * see DSPARK_OSC_SHARED_QUOTIENT).
     */
    static DSPARK_OSC_MSVC_INLINE Phase blepAhead(Phase d) noexcept
    {
        // d held as it is: GCC would take one product d * d for this and
        // for blepAfter(d) at the same edge, and then fuse it with neither.
        DSPARK_OSC_ROUNDED(d);
        Phase square = d * d;
        DSPARK_OSC_ROUNDED(square);
        return square;
    }

#if !DSPARK_OSC_SHARED_QUOTIENT
    /** @brief polyBlep()'s residual just before an edge in the sample's own
     *         place t = (phase - 1) / increment in (-1, 0), on Apple's cores
     *         (see DSPARK_OSC_SHARED_QUOTIENT): t * t + t + t + 1, the square
     *         fused with the sum after it, as the vector kernels fuse it. */
    static DSPARK_OSC_MSVC_INLINE Phase blepBefore(Phase t) noexcept
    {
  #pragma clang fp contract(on)
        return t * t + t + t + 1.0;
    }
#endif

    /**
     * @brief The residual of a sample just before an edge, @p ph its phase
     *        relative to the edge and @p next the units of the phase the next
     *        sample takes; where one quotient serves both samples
     *        (DSPARK_OSC_SHARED_QUOTIENT), the residual of the sample after
     *        the edge to @p after.
     */
    static DSPARK_OSC_INLINE Phase blepBeforeEdge([[maybe_unused]] Phase ph, [[maybe_unused]] std::uint64_t next,
                                                  Phase inc, [[maybe_unused]] Phase& after) noexcept
    {
#if DSPARK_OSC_SHARED_QUOTIENT
        const Phase d = phaseOf(next) / inc;
        const Phase residual = blepAhead(d);
        after = blepAfter(d);
        return residual;
#else
        return blepBefore((ph - 1.0) / inc);
#endif
    }

    /** @brief The PolyBLEP block of the waveform W by the per-sample formula
     *         on the phase in units (see polyLoopUnits()), out of line (see
     *         DSPARK_OSC_UNITS_APART). */
    template <Waveform W>
    DSPARK_NOINLINE void renderPolyUnits(T* out, size_t n) noexcept
    {
        std::uint64_t u = blockUnits_;
        if (phase_ != blockPhase_) [[unlikely]] u = unitsAfterSamples();
        TriangleRun tri(tri_);
        polyLoopUnits<W>(out, static_cast<int>(n), u, blockIncUnits(), phaseInc_, tri);
        blockUnits_ = u;
        blockPhase_ = phaseOf(u);
        phase_ = blockPhase_;
        if constexpr (W == Waveform::Triangle) tri_.take(tri);
    }

    /**
     * @brief processBlock() for the PolyBLEP waveform W: what @p n calls of
     *        getNextSample() return, bit for bit, and the state they leave.
     *
     * Way kPolyStretches: by stretches (see polyStretches()), the residuals
     * worked out only for the samples next to an edge, where the branches
     * the formula takes come in a pattern. Way kPolyVector (see
     * plainBlepWide()): every sample's formula with its branches taken by
     * selections on the vector kernels (detail/PolyBlepKernels.inl): the
     * saw and the pulse only.
     */
    template <Waveform W, int Way>
    DSPARK_NOINLINE void renderPolyRun(T* out, size_t n) noexcept
    {
        const Phase inc = phaseInc_;
#if defined(DSPARK_SIMD_NEON)
        // The NEON kernels form their lanes from the increment (see
        // plainBlepLanes()): samplesPerCycle() by stretches only, and a pitch
        // that moves every block refreshes nothing for them.
        [[maybe_unused]] const Phase perCycle = (Way == kPolyStretches) ? samplesPerCycle() : 0.0;
        const std::uint64_t du = unitsOf(inc);
#else
        [[maybe_unused]] const Phase perCycle = samplesPerCycle();   // and laneSteps_ for this increment
        const std::uint64_t du = laneSteps_[1];
#endif
        const std::uint64_t u = unitsOf(phase_);
        [[maybe_unused]] const double width = (W == Waveform::Square) ? static_cast<double>(pulseWidth_) : 0.5;
        [[maybe_unused]] const bool apart = (W != Waveform::Saw) && polyApart(width, inc);
        TriangleRun tri(tri_);
        // Pieces of an int count each.
        constexpr size_t kPiece = size_t(1) << 24;
        for (size_t i = 0; i < n; i += kPiece)
        {
#if defined(DSPARK_OSC_AVX2_LIMITS) || defined(DSPARK_OSC_PULSE_GCC_BASE)
            const int count = static_cast<int>(std::min(kPiece, n - i));
            int m = count;
            if constexpr (Way == kPolyVector && W == Waveform::Square && std::is_same_v<T, double>)
            {
                // In the phase grid modulo 2^52, the order of the step
                // is 2^52 divided by its largest power-of-two factor.
                const auto period = kCycleUnits >> std::countr_zero(du | kCycleUnits);
                if (period < static_cast<std::uint64_t>(m))
                    m = static_cast<int>(period);
            }
#else
            const int m = static_cast<int>(std::min(kPiece, n - i));
#endif
            const std::uint64_t at = (u + static_cast<std::uint64_t>(i) * du) & (kCycleUnits - 1);
            if constexpr (Way == kPolyStretches)
            {
                if (du == 0)
                {
                    // No pitch: the phase stands, every residual is zero.
                    polyStretch<W>(out + i, m, phaseOf(at), inc, width, pulseDc_, triNorm_, tri);
                }
                else
                {
#if defined(DSPARK_OSC_PULSE_AVX2)
                    if constexpr (W == Waveform::Square && std::is_same_v<T, double>)
                        fixedPulseSpans(out + i, m, at, du, inc, perCycle * (1.0 / kGridUnits), tri);
                    else
#endif
                        polyStretches<W>(out + i, m, at, du, inc, perCycle * (1.0 / kGridUnits), apart, tri);
                }
            }
            else
            {
                static_assert(W != Waveform::Triangle, "the triangle never takes the vector kernels");
                const double dc = (W == Waveform::Square) ? static_cast<double>(pulseDc_) : 0.0;
                const std::uint64_t* const steps = laneSteps_.data();
                if constexpr (W == Waveform::Saw) detail::plainBlepRun<0>(out + i, m, at, du, steps, inc, width, dc);
                else if (apart) detail::plainBlepRun<2>(out + i, m, at, du, steps, inc, width, dc);
#if defined(DSPARK_OSC_PULSE_CLANG_AVX2)
                else if constexpr (std::is_same_v<T, double>)
                {
                    if (inc * 7.0 < std::max(width, 1.0 - width))
                        detail::plainBlepRun<4>(out + i, m, at, du, steps, inc, width, dc);
                    else
                        detail::plainBlepRun<1>(out + i, m, at, du, steps, inc, width, dc);
                }
#endif
                else detail::plainBlepRun<1>(out + i, m, at, du, steps, inc, width, dc);
#if defined(DSPARK_OSC_AVX2_LIMITS) || defined(DSPARK_OSC_PULSE_GCC_BASE)
                if constexpr (W == Waveform::Square && std::is_same_v<T, double>)
                {
                    for (int filled = m; filled < count; filled += filled)
                        std::copy_n(out + i, std::min(filled, count - filled), out + i + filled);
                }
#endif
            }
        }
        phase_ = phaseOf((u + static_cast<std::uint64_t>(n) * du) & (kCycleUnits - 1));
        if constexpr (W == Waveform::Triangle) tri_.take(tri);
    }

    /** @brief The PolyBLEP block for the waveform W on the way polyWay()
     *         chooses: the stretches and the vector kernels each in a
     *         function of its own, out of line, so that its loop has the
     *         registers to itself; the per-sample loop in line. */
    template <Waveform W>
    DSPARK_OSC_INLINE void renderPolyOf(T* out, size_t n) noexcept
    {
        const int way = polyWay<W>(phaseInc_, n, static_cast<double>(pulseWidth_));
        if (way == kPolyStretches)
        {
            renderPolyRun<W, kPolyStretches>(out, n);
        }
        else
        {
            // Off Apple's cores the triangle never takes these two ways: its
            // function stays as it was (grown, its loop below ran slower).
            if constexpr (W != Waveform::Triangle)
            {
                if (way == kPolyVector)
                {
                    renderPolyRun<W, kPolyVector>(out, n);
                    return;
                }
                if (way == kPolyQuiet)
                {
                    // As processBlock() writes such a block itself (see there).
#if DSPARK_OSC_QUIET_APART
                    renderQuietBlock(out, n);
#else
                    size_t i = 0;
                    while (i < n)
                    {
                        i += renderQuiet(out + i, n - i);
                        if (i < n) out[i++] = nextPlainEdge();
                    }
#endif
                    return;
                }
            }
            // The per-sample formula on the phase in units (see
            // polyLoopUnits()), with the state in registers: for a short
            // block at a high pitch, what it costs is the samples.
            if constexpr (DSPARK_OSC_UNITS_APART == 2 || (DSPARK_OSC_UNITS_APART == 1 && W != Waveform::Triangle))
            {
                renderPolyUnits<W>(out, n);
            }
            else
            {
                // The phase in units as the last block left it, unless a
                // sample or a setter has moved it since (see blockUnits_).
                std::uint64_t u = blockUnits_;
                if (phase_ != blockPhase_) [[unlikely]] u = unitsAfterSamples();
                TriangleRun tri(tri_);
                polyLoopUnits<W>(out, static_cast<int>(n), u, blockIncUnits(), phaseInc_, tri);
                blockUnits_ = u;
                blockPhase_ = phaseOf(u);
                phase_ = blockPhase_;
                if constexpr (W == Waveform::Triangle) tri_.take(tri);
            }
        }
    }

    /** @brief renderPolyOf() for the waveform as set, out of line:
     *         processBlock() stays small for the other ways. Every call
     *         here is a tail call (see DSPARK_OSC_QUIET_APART): one that
     *         returns here would make the function keep registers across it,
     *         and the triangle's loop in line ran slower for it. */
    DSPARK_NOINLINE void renderPoly(T* out, size_t n) noexcept
    {
        switch (waveform_)
        {
            case Waveform::Saw:      renderPolyOf<Waveform::Saw>(out, n); break;
            case Waveform::Square:   renderPolyOf<Waveform::Square>(out, n); break;
#if DSPARK_OSC_TRIANGLE_APART
            case Waveform::Triangle: renderPolyTriangle(out, n); break;
#else
            case Waveform::Triangle: renderPolyOf<Waveform::Triangle>(out, n); break;
#endif
            case Waveform::Sine:     renderSine(out, n); break;
        }
    }

#if DSPARK_OSC_QUIET_APART
    /** @brief processBlock()'s own loop over a PolyBLEP block (way
     *         kPolyQuiet), out of line: renderPolyOf() reaches it by a
     *         tail call. */
    DSPARK_NOINLINE void renderQuietBlock(T* out, size_t n) noexcept
    {
        size_t i = 0;
        while (i < n)
        {
            i += renderQuiet(out + i, n - i);
            if (i < n) out[i++] = nextPlainEdge();
        }
    }
#endif

#if DSPARK_OSC_TRIANGLE_APART
    /** @brief renderPolyOf() for the triangle, in a function of its own
     *         (see DSPARK_OSC_TRIANGLE_APART). */
    DSPARK_NOINLINE void renderPolyTriangle(T* out, size_t n) noexcept
    {
        renderPolyOf<Waveform::Triangle>(out, n);
    }
#endif

    /// Blocks shorter than this never go by the edges' windows (stretches):
    /// for so few samples walking them costs more than it saves. They go by
    /// processBlock()'s own loop, through the per-sample formula or on the
    /// vector kernels (see kPolyBounds).
    static constexpr size_t kPolyShortBlock = 32;

    /** @brief getNextSample() for the PolyBLEP waveform as set, for
     *         processBlock()'s samples next to a discontinuity: out of line on
     *         MSVC. */
    [[nodiscard]] DSPARK_OSC_OUTLINE T nextPlainEdge() noexcept
    {
        // The cases in this order: Clang lays out the blocks, and keeps the
        // triangle's in line, by it.
        switch (waveform_)
        {
            case Waveform::Sine:     return plainSample<Waveform::Sine>();
            case Waveform::Saw:      return plainSample<Waveform::Saw>();
            case Waveform::Square:   return plainSample<Waveform::Square>();
            case Waveform::Triangle: return plainSample<Waveform::Triangle>();
        }
        return T(0);
    }

    /**
     * @brief How many of the next samples (at most @p cap) advance without
     *        reaching @p limit: the count of j >= 0 with
     *        ph + (j + 1) * inc < limit.
     *
     * Exact: ph and inc lie on the phase grid, so every sum compared here is
     * the phase the per-sample recursion reaches.
     */
    [[nodiscard]] static size_t quietAdvances(Phase ph, Phase inc, Phase limit, size_t cap) noexcept
    {
        if (cap == 0) return 0;
        if (!(inc > 0.0)) return ph < limit ? cap : 0;
        // The usual case of a short block: all of it fits.
        if (ph + static_cast<Phase>(cap) * inc < limit) return cap;
        if (!(ph + inc < limit)) return 0;
        const Phase estimate = (limit - ph) / inc;
        size_t k = estimate >= static_cast<Phase>(cap) ? cap : static_cast<size_t>(estimate);
        if (k < 1) k = 1;
        while (k > 1 && !(ph + static_cast<Phase>(k) * inc < limit)) --k;
        while (k < cap && ph + static_cast<Phase>(k + 1) * inc < limit) ++k;
        return k;
    }

    /**
     * @brief Writes the PolyBLEP samples ahead whose intervals hold no
     *        correction, in closed form.
     *
     * Each of them is what getNextSample() returns for it, bit for bit, and
     * the state is left as that many calls leave it. Stops before the first
     * sample that needs the per-sample path; never called under hard sync.
     *
     * @return Samples written (0 when the next one is not such a sample).
     */
    [[nodiscard]] DSPARK_NOINLINE size_t renderQuiet(T* out, size_t n) noexcept
    {
        if (n == 0) return 0;
        n = std::min(n, kQuietCap);
        const Phase ph = phase_;
        const Phase inc = phaseInc_;
        size_t q = 0;

        // The stretch of a PolyBLEP square whose corrections are all zero:
        // phases at least one increment (and the guard) from both edges.
        const auto polyZone = [&](Phase edge, Phase& level) noexcept -> size_t {
            const Phase margin = inc + kPolyGuard;
            Phase limit;
            if (ph >= margin && ph < edge - margin)            { limit = edge - margin; level = 1.0; }
            else if (ph >= edge + margin && ph < 1.0 - margin) { limit = 1.0 - margin;  level = -1.0; }
            else return 0;
            return 1 + quietAdvances(ph, inc, limit, n - 1);
        };

        switch (waveform_)
        {
            case Waveform::Sine:
                return 0;   // processBlock() renders the sine in renderSine()

            case Waveform::Saw:
                // Past the rising correction (phase < increment); the
                // falling one begins where the advance would wrap.
                if (!(inc < 1e-10) && ph < inc) return 0;
                q = quietAdvances(ph, inc, 1.0, n);
                detail::rampBlock(out, static_cast<int>(q), 2.0 * ph - 1.0, 2.0 * inc);
                break;

            case Waveform::Square:
            {
                if constexpr (std::is_same_v<T, double>)
                {
#if defined(DSPARK_OSC_PULSE_AVX2) || defined(DSPARK_OSC_PULSE_GCC_BASE)
                    const bool high = ph < pulseWidth_;
                    if (inc >= 1e-10 && ph - inc < (high ? 0.0 : pulseWidth_)) return 0;
                    const Phase limit = high ? pulseWidth_ : 1.0;
#if defined(DSPARK_OSC_AVX2_LIMITS) || defined(DSPARK_OSC_PULSE_GCC_BASE)
                    q = quietAdvances(ph, inc, limit, n);
                    std::fill_n(out, q, (high ? 1.0 : -1.0) - pulseDc_);
                    break;
#else
                    int count = static_cast<int>(n);
                    Phase end = ph + static_cast<Phase>(count) * inc;
                    if (end >= limit)
                    {
                        if (ph + inc >= limit) return 0;
                        // This quotient is in [1, n], with n at most 4096.
                        // A quotient rounded up to an integer needs the
                        // same check as an edge exactly on that integer.
                        Phase step = inc;
                        DSPARK_OSC_ROUNDED(step);
                        const int whole = static_cast<int>((limit - ph) / step);
                        count = whole - static_cast<int>(ph + static_cast<Phase>(whole) * inc >= limit);
                        end = ph + static_cast<Phase>(count) * inc;
                    }
                    std::fill_n(out, count, (high ? 1.0 : -1.0) - pulseDc_);
                    phase_ = end;
                    return static_cast<size_t>(count);
#endif
#else
                    // Neither edge has a residual below the step threshold.
                    // A strict end test leaves a wrap for the usual loop.
                    if (inc < 1e-10)
                    {
                        const bool high = ph < pulseWidth_;
                        const Phase end = ph + static_cast<Phase>(n) * inc;
                        if (end < (high ? pulseWidth_ : 1.0))
                        {
                            phase_ = end;
                            std::fill_n(out, n, (high ? 1.0 : -1.0) - pulseDc_);
                            return n;
                        }
                    }
#endif
                }
                Phase level = 0.0;
                q = polyZone(fallingEdge(), level);
                // Short runs at any pitch worth a block: written in place,
                // with no kernel to call.
                std::fill_n(out, q, static_cast<T>(level - static_cast<Phase>(pulseDc_)));
                break;
            }

            case Waveform::Triangle:
            {
                Phase level = 0.0;
                q = polyZone(0.5, level);
                if (q == 0) break;
                TriangleRun tri(tri_);
                triangleRun(tri, out, 0, static_cast<int>(q), inc, triNorm_, inc > kTriangleSingleInc,
                            [level](int) noexcept { return level; });
                tri_.take(tri);
                break;
            }
        }
        phase_ = ph + static_cast<Phase>(q) * inc;
        return q;
    }

public:
    /**
     * @brief Fills a buffer with generated samples.
     *
     * Returns exactly what the same number of getNextSample() calls would,
     * bit for bit, and leaves the oscillator in the same state, so the two
     * can be mixed freely. Between two discontinuities the waveform is a
     * closed form of the phase: those stretches are written by vector
     * kernels (the ramp, the pending minBLEP corrections and the pulse
     * level, several samples at a time). With the table minBLEP a stretch
     * that holds several discontinuities has their corrections worked out
     * and added first and its samples written across them, and a note that
     * has held its pitch and width is written as the sum of its harmonics
     * where that costs less (see enterHarmonic()). The sine runs in a loop
     * of its own, its phase in a register. Under hard sync each waveform
     * runs the slave's step in a loop of its own, the two phases and the
     * place in the correction store in registers (see syncStep()). A
     * PolyBLEP block is written by stretches: those clear of every
     * correction in closed form, the samples next to each edge by the
     * per-sample formula, the edges found by integer sums on the phase grid;
     * or, at high pitches and in short blocks where a call of them repays
     * its cost, on the vector kernels with every branch of that formula
     * taken by a selection (see renderPolyRun()).
     *
     * @param buffer Destination pointer (any alignment).
     * @param numSamples Number of samples to generate.
     */
#if defined(DSPARK_OSC_AVX2_LIMITS) || defined(DSPARK_OSC_PULSE_GCC_BASE)
    DSPARK_OSC_INLINE void processBlock(T* buffer, size_t numSamples) noexcept
#else
    void processBlock(T* buffer, size_t numSamples) noexcept
#endif
    {
        // Which way a block goes is kept ready (see refreshBlockPath()): a
        // test for each of the two corrections, not one for every setting.
        const std::uint8_t path = blockPath_;
        if (path == kPathPoly)
        {
            if constexpr (std::is_same_v<T, double>)
            {
                if (numSamples == 1 && waveform_ == Waveform::Square)
                {
#if defined(DSPARK_OSC_PULSE_CLANG_AVX2)
                    buffer[0] = pulseSample();
#else
                    buffer[0] = plainSample<Waveform::Square>();
#endif
                    return;
                }
            }
            // Above polyLimit_, and a longer block that spans more than
            // polySpan_ cycles (see kPolyBounds), by renderPoly(); the others
            // by stretches found one at a time and the samples next to a
            // discontinuity, here.
            // The second test is laid out of the way of short blocks: their
            // path costs one comparison more. (This function stays this
            // small: grown, it is no longer inlined into a caller's loop.)
            if (phaseInc_ > polyLimit_)
            {
                renderPoly(buffer, numSamples);
                return;
            }
            if (numSamples >= kPolyShortBlock) [[unlikely]]
            {
                if (static_cast<Phase>(static_cast<std::int64_t>(numSamples)) * phaseInc_ > polySpan_)
                {
                    renderPoly(buffer, numSamples);
                    return;
                }
            }
            size_t i = 0;
            while (i < numSamples)
            {
                i += renderQuiet(buffer + i, numSamples - i);
                // The samples next to a discontinuity, one at a time, here:
                // what getNextSample() returns for them.
                if (i < numSamples) buffer[i++] = nextPlainEdge();
            }
            return;
        }
        if (path == kPathTable)
        {
            // A block more likely than not to hold no discontinuity tries
            // the short way; the others go straight to the general one.
            if (static_cast<std::uint64_t>(numSamples) * laneSteps_[1] < quietReach_) renderTableBlock(buffer, numSamples);
            else renderMinBlepBlock(buffer, numSamples);
            return;
        }
        if (harmonic_) renderHarmonic(buffer, numSamples);
        else if (!special_) renderSine(buffer, numSamples);
        else renderSamples(buffer, numSamples);
    }

    /**
     * @brief Fills a buffer with generated samples, each at its own
     *        frequency: what setFrequency(frequencies[i]) followed by
     *        getNextSample() returns for every i, bit for bit, and the state
     *        they leave.
     *
     * For a pitch that moves within the block (vibrato, glide, drift). Each
     * sample's increment is worked out as setFrequency() works it out, and
     * the samples are written without a call of either per sample. The
     * increments of up to 64 samples at a time come from one vector step, in
     * units of the phase grid, and every waveform finds its edges in integers
     * on those units. The PolyBLEP saw and pulse are written on the vector
     * kernels where those pay (x86, Apple's cores), the triangle steps its
     * integrator and its normalization (no division) with the state in
     * registers, and the sine reads its phase from them. The minBLEP
     * waveforms write the samples between two discontinuities the same way,
     * the corrections pending read from their store, and take each sample
     * whose interval holds a discontinuity through their per-sample step,
     * which queues its corrections. Under hard sync each sample takes the
     * master's and the slave's increments as setFrequency() leaves them and
     * the slave's step in the loop of its waveform, with no call of either
     * (see renderMovingSync()). While the sum of harmonics holds a steady
     * note the samples go through setFrequency() and getNextSample() as
     * they are. Under PolyBLEP a sample just past an
     * edge takes its residual from the step into it, as setFrequency()
     * leaves it (one quotient for both samples of an edge).
     *
     * @param buffer Destination pointer (any alignment).
     * @param numSamples Number of samples to generate.
     * @param frequencies The frequency in Hz of each sample, numSamples values
     *        (clamped to [0, Nyquist]; NaN keeps the frequency before it, as
     *        setFrequency() does).
     */
    void processBlock(T* buffer, size_t numSamples, const T* frequencies) noexcept
    {
        if (syncRatio_ > T(1.001)) [[unlikely]]
        {
            renderMovingSamples(buffer, numSamples, frequencies);
            return;
        }
        // samplePath_ is the special path's while special_ holds.
        switch (samplePath_)
        {
            case kSampleTable + 1: renderMovingTable<Waveform::Saw>(buffer, numSamples, frequencies); return;
            case kSampleTable + 2: renderMovingTable<Waveform::Square>(buffer, numSamples, frequencies); return;
            case kSampleTable + 3: renderMovingTable<Waveform::Triangle>(buffer, numSamples, frequencies); return;
            case kSamplePlain + 0: renderMovingSine(buffer, numSamples, frequencies); return;
            case kSamplePlain + 1: renderMovingPoly<Waveform::Saw>(buffer, numSamples, frequencies); return;
            case kSamplePlain + 2:
#if !defined(DSPARK_OSC_AVX2_LIMITS) && !defined(DSPARK_OSC_PULSE_GCC_BASE)
                if constexpr (std::is_same_v<T, double>)
                {
                    if (numSamples == 1)
                    {
                        buffer[0] = movingPulseSample(frequencies[0]);
                        return;
                    }
                }
#endif
                renderMovingPoly<Waveform::Square>(buffer, numSamples, frequencies);
                return;
            case kSamplePlain + 3: renderMovingTriangle(buffer, numSamples, frequencies); return;
            default: renderMovingSamples(buffer, numSamples, frequencies); return;
        }
    }

private:
    /** @brief processBlock() with frequencies through setFrequency() and
     *         getNextSample() themselves; hard sync that goes on by the loop
     *         of its waveform (see renderMovingSync()). */
    DSPARK_NOINLINE void renderMovingSamples(T* out, size_t n, const T* frequencies) noexcept
    {
        // A step held for the first sample (see holdStep()): that sample,
        // then the rest of the block its own way.
        if (stepPending_) [[unlikely]]
        {
            if (n == 0) return;
            setFrequency(frequencies[0]);
            out[0] = getNextSample();
            processBlock(out + 1, n - 1, frequencies + 1);
            return;
        }
        if (lineOn() && !harmonic_ && !(syncRatio_ > T(1.001)))
        {
            renderMovingLine(out, n, frequencies);
            return;
        }
        size_t i = 0;
        while (i < n)
        {
            // Hard sync that goes on: the waveform's own loop, up to a pitch
            // of zero, which ends the sync. That sample and those up to the
            // one that engages it again, here.
            if (syncOn_ && !harmonic_ && syncRatio_ > T(1.001))
            {
                i += renderMovingSyncBlock(out + i, n - i, frequencies + i);
                if (i >= n) break;
            }
            setFrequency(frequencies[i]);
            out[i] = getNextSample();
            ++i;
        }
    }

    /** @brief What setFrequency() leaves for @p freq without hard sync or the
     *         special path, for the minBLEP waveform (or the sine) W: the
     *         frequency, its increment on the grid, the saw's ramp delay and,
     *         for the triangle, its normalization. */
    template <Waveform W>
    DSPARK_OSC_INLINE void takeFrequency(T freq) noexcept
    {
        if (freq != freq) return;
        frequency_ = std::clamp(freq, T(0), nyquist_);
        phaseInc_ = toGrid(std::min(static_cast<Phase>(frequency_) * invSampleRate_, 0.5));
        sawDelay_ = static_cast<T>(2.0 * phaseInc_ * blepDelay_);
        if constexpr (W == Waveform::Triangle) updateTriNormAt(phaseInc_, false);
    }

    /**
     * @brief processBlock() with frequencies for the minBLEP waveform W.
     *
     * Each piece of up to kMovingPiece samples that movingPiece() takes (the
     * triangle's normalization anchored on the grid too) goes by
     * movingTablePiece(); any other through takeFrequency() and
     * tableSample() sample by sample. A steady note that reaches the sum of
     * harmonics within the block leaves the rest to renderMovingSamples().
     */
    template <Waveform W>
    DSPARK_NOINLINE void renderMovingTable(T* out, size_t n, const T* frequencies) noexcept
    {
        const double scale = invSampleRate_ * kGridUnits;
        alignas(32) std::uint64_t du[kMovingPiece];
        for (size_t i = 0; i < n; i += kMovingPiece)
        {
            const size_t m = std::min(kMovingPiece, n - i);
            const int count = static_cast<int>(m);
            const T* f = frequencies + i;
            bool anchored = true;
            if constexpr (W == Waveform::Triangle)
                anchored = triAnchorInc_ > 0.0 && triAnchorInc_ < 1.0
                           && phaseOf(unitsOnGrid(triAnchorInc_)) == triAnchorInc_;
            MovingRange range;
            const int done = (anchored && movingPiece(f, count, scale, range, du) && range.low != 0)
                                 ? movingTablePiece<W>(out + i, count, f, du)
                                 : movingTableSamples<W>(out + i, count, f);
            if (special_) [[unlikely]]
            {
                const auto taken = static_cast<size_t>(done);
                renderMovingSamples(out + i + taken, n - i - taken, f + taken);
                return;
            }
        }
    }

    /** @brief renderMovingTable() for a piece of @p count samples through
     *         takeFrequency() and tableSample(); how many it wrote (fewer
     *         once the sum of harmonics takes over). */
    template <Waveform W>
    DSPARK_NOINLINE int movingTableSamples(T* out, int count, const T* f) noexcept
    {
        for (int k = 0; k < count; ++k)
        {
            takeFrequency<W>(f[k]);
            out[k] = tableSample<W>();
            if (special_) [[unlikely]] return k + 1;
        }
        return count;
    }

    /// The units of the grid of the least and of the largest frequency of a
    /// piece (see movingPiece()).
    struct MovingRange
    {
        std::uint64_t low = 0;
        std::uint64_t high = 0;
    };

    /**
     * @brief Whether processBlock() with frequencies may take the units of
     *        the piece f[0 .. m) that detail::movingPrepare() works out into
     *        @p du several at a time: no NaN, every frequency within [0, the
     *        Nyquist frequency] and its increment at most half a cycle, so
     *        that setFrequency()'s clamps change none of them. @p range then
     *        holds the units of the least and of the largest (the units grow
     *        with the frequency).
     */
    [[nodiscard]] bool movingPiece(const T* f, int m, double scale, MovingRange& range,
                                   std::uint64_t* du) const noexcept
    {
        T lo, hi;
#if defined(DSPARK_OSC_NEON_LIMITS)
        if (!detail::movingPrepare(f, m, scale, du, lo, hi, nyquist_) ||
            !(static_cast<double>(lo) >= static_cast<double>(nyquist_) * 0x1p-51) || !(hi <= nyquist_)) return false;
#else
        if (!detail::movingPrepare(f, m, scale, du, lo, hi, nyquist_) || !(lo >= T(0)) || !(hi <= nyquist_)) return false;
#endif
        double most = static_cast<double>(hi) * scale;
        DSPARK_OSC_ROUNDED(most);
        if (!(most <= 0.5 * kGridUnits)) return false;
#if defined(DSPARK_OSC_NEON_LIMITS)
        double least = static_cast<double>(lo) * scale;
        DSPARK_OSC_ROUNDED(least);
        range.low = vcvtad_u64_f64(least);
        range.high = vcvtad_u64_f64(most);
#else
        range.low = detail::movingUnitOf(lo, scale);
        range.high = detail::movingUnitOf(hi, scale);
#endif
        return true;
    }

#if defined(DSPARK_OSC_AVX2_LIMITS)
    // Some paths need only an interval check. Compare all four lanes
    // without reducing the lowest and highest frequency to scalars.
    [[nodiscard]] DSPARK_OSC_GNU_INLINE bool movingWithin(const T* f, int m, double scale,
                                                          std::uint64_t* du, double lower) const noexcept
    {
        if ((m & 3) == 0)
        {
            detail::MovingBlepSetup setup;
            setup.scale = scale;
            setup.top = nyquist_;
            setup.least = lower;
            return simd::movingUnitsIn<0>(f, m, setup, du) != 0;
        }
        MovingRange range;
        return movingPiece(f, m, scale, range, du) && static_cast<double>(range.low) >= lower;
    }
#endif

    /**
     * @brief movingPiece() forced in, for the PolyBLEP saw and pulse
     *        (renderMovingPolySteps()). The same test twice, so that the
     *        compilers decide on each alone: with one function for both, the
     *        triangle's path with SSE2 took a call to it, and forced in
     *        everywhere it changed the table and the triangle where GCC
     *        chooses the AVX2 kernels at run time (3 to 8 % slower in blocks
     *        of 16).
     */
    [[nodiscard]] DSPARK_OSC_GNU_INLINE bool movingPieceTest(const T* f, int m, double scale, MovingRange& range,
                                                             std::uint64_t* du) const noexcept
    {
        T lo, hi;
#if defined(DSPARK_OSC_NEON_LIMITS)
        if (!detail::movingPrepare(f, m, scale, du, lo, hi, nyquist_) ||
            !(static_cast<double>(lo) >= static_cast<double>(nyquist_) * 0x1p-51) || !(hi <= nyquist_)) return false;
#else
        if (!detail::movingPrepare(f, m, scale, du, lo, hi, nyquist_) || !(lo >= T(0)) || !(hi <= nyquist_)) return false;
#endif
        double most = static_cast<double>(hi) * scale;
        DSPARK_OSC_ROUNDED(most);
        if (!(most <= 0.5 * kGridUnits)) return false;
#if defined(DSPARK_OSC_NEON_LIMITS)
        double least = static_cast<double>(lo) * scale;
        DSPARK_OSC_ROUNDED(least);
        range.low = vcvtad_u64_f64(least);
        range.high = vcvtad_u64_f64(most);
#else
        range.low = detail::movingUnitOf(lo, scale);
        range.high = detail::movingUnitOf(hi, scale);
#endif
        return true;
    }

    /** @brief What setFrequency() leaves after the last sample of a piece
     *         movingPiece() took: its frequency @p freq (in range) and its
     *         increment of @p units. */
    DSPARK_OSC_INLINE void takeMovingLast(T freq, std::uint64_t units) noexcept
    {
        frequency_ = freq;
        phaseInc_ = phaseOf(units);
        sawDelay_ = static_cast<T>(2.0 * phaseInc_ * blepDelay_);
    }

    /**
     * @brief processBlock() with frequencies for the sine: setFrequency()'s
     *        increment and plainSample()'s value for each sample, the phase in
     *        units of the grid in a register (each sum exact). A piece that
     *        movingPiece() cannot take goes through setFrequency()'s steps
     *        sample by sample.
     */
    DSPARK_NOINLINE void renderMovingSine(T* out, size_t n, const T* frequencies) noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        const double scale = invSampleRate_ * kGridUnits;
        alignas(32) std::uint64_t du[kMovingPiece];
        for (size_t i = 0; i < n; i += kMovingPiece)
        {
            const size_t m = std::min(kMovingPiece, n - i);
            const int count = static_cast<int>(m);
            const T* f = frequencies + i;
#if defined(DSPARK_OSC_AVX2_LIMITS)
            if (!movingWithin(f, count, scale, du, 0.0)) [[unlikely]]
#else
            MovingRange range;
            if (!movingPiece(f, count, scale, range, du)) [[unlikely]]
#endif
            {
                for (size_t k = 0; k < m; ++k)
                {
                    takeFrequency<Waveform::Sine>(f[k]);
                    out[i + k] = plainSample<Waveform::Sine>();
                }
                continue;
            }
            std::uint64_t u = unitsOf(phase_);
            for (int k = 0; k < count; ++k)
            {
                out[i + k] = static_cast<T>(fastSin(phaseOf(u) * twoPi<Phase>));
                u = (u + du[k]) & kMask;
            }
            phase_ = phaseOf(u);
            takeMovingLast(f[m - 1], du[m - 1]);
        }
    }

    /// The normalization's anchor as processBlock() with frequencies reads it
    /// (see updateTriNormAt()): its increment in units of the grid, the
    /// widest offset from it in units the expansion takes, and the
    /// normalization there and its change per unit.
    struct MovingNorm
    {
        std::uint64_t anchor = 0;
        std::uint64_t reach = 0;
        T base = T(4);
        T slope = T(0);
    };

    [[nodiscard]] MovingNorm movingNorm() const noexcept
    {
        MovingNorm nr;
        nr.anchor = unitsOnGrid(triAnchorInc_);
        nr.reach = static_cast<std::uint64_t>(triWindow_);
        nr.base = triAnchorNorm_;
        nr.slope = triNormSlope_;
        return nr;
    }

    /// MovingNorm for the PolyBLEP triangle: with the decay at the anchor,
    /// its change per unit and half its second derivative per unit squared,
    /// and the kernel's weight there.
    struct MovingCurve : MovingNorm
    {
        Phase ell = 1.0;
        Phase ellSlope = 0.0;
        Phase ellCurve = 0.0;
        Phase blend = 0.0;
    };

    [[nodiscard]] MovingCurve movingCurve() const noexcept
    {
        MovingCurve nr;
        static_cast<MovingNorm&>(nr) = movingNorm();
        nr.ell = triAnchorEll_;
        nr.ellSlope = static_cast<Phase>(triEllSlope_);
        nr.ellCurve = static_cast<Phase>(triEllCurve_);
        nr.blend = triBlend_;
        return nr;
    }

    /**
     * @brief n samples of the PolyBLEP triangle at the units du from @p u on,
     *        as setFrequency() and getNextSample() make them: every increment
     *        above kTriangleSingleInc (@p Single, the one-sample recursion) or
     *        none, and the integrator not to be aligned on the way in.
     *
     * Clear of both edges the corrections are zero and the drive is the
     * level of 1 or -1 itself; next to one, where the sample's own step or
     * the step into it (@p lag the units of the first's) takes the phase
     * over the edge, they are triangleCorners(), the sample after an edge
     * placed by the step into it (see stepValue()). The normalization and
     * the decay move with each increment as updateTriNormAt() moves them:
     * the offset from the anchor in units is its offset in the per-sample
     * formula (exact on the grid), and an increment outside the anchor's
     * window solves a new one there. Returns the units after the n samples,
     * @p norm the last normalization.
     */
    template <bool Single, class Tri>
    DSPARK_OSC_INLINE std::uint64_t movingTriangleRun(T* out, int n, std::uint64_t u, std::uint64_t lag,
                                                      const std::uint64_t* du, Tri& tri, MovingCurve& nr,
                                                      T& norm) noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        constexpr std::uint64_t kHalf = kCycleUnits / 2;
        // The phase not wrapped: one sum a sample on the chain, the wrap off it.
        std::uint64_t run = u;
        // The quotient the sample after an edge takes from the one before
        // (see triangleCorners()).
        Phase carry = -1.0;
        for (int i = 0; i < n; ++i)
        {
            const std::uint64_t d = du[i];
            run += d;
            const std::uint64_t next = run & kMask;
            const Phase inc = phaseOf(d);
            std::int64_t off = static_cast<std::int64_t>(d - nr.anchor);
            if (static_cast<std::uint64_t>(off) + nr.reach > nr.reach + nr.reach) [[unlikely]]
            {
                solveTrianglePeak(inc);
                nr = movingCurve();
                off = 0;
            }
            norm = triNormNear(nr.base, nr.slope, static_cast<T>(off));
            // Next to the wrap or to the half cycle (where two increments
            // are at most a sixteenth of a cycle, both by the phase within a
            // half).
            const std::uint64_t reach = d + lag;
            const bool nearEdge = Single ? (next < reach || (next ^ kHalf) < reach) : ((next & (kHalf - 1)) < reach);
            const Phase level = (u < kHalf) ? 1.0 : -1.0;
            Phase raw = level;
            Phase shape = 0.0;
            if (nearEdge) [[unlikely]]
                triangleCorners<false>(phaseOf(u & (kHalf - 1)), inc, phaseOf(lag),
                                       triangleKernel(inc, triEllNear(nr.ell, nr.ellSlope, nr.ellCurve,
                                                                      static_cast<Phase>(off)),
                                                      nr.blend),
                                       level, carry, raw, shape);
            else
                carry = -1.0;
            const double y = Single ? tri.single(inc, 1.0 - inc, raw) : tri.step(inc, 1.0 - inc, raw);
            out[i] = static_cast<T>(y + shape) * norm;
            u = next;
            lag = d;
        }
        return u;
    }

    /**
     * @brief The samples k .. of a piece on the minBLEP waveform W up to the
     *        first whose interval reaches the next discontinuity, at most up
     *        to @p stop: what tableSample() returns for them at the units du,
     *        the phase from @p u on (left after them) below @p limit, where
     *        that discontinuity lies.
     *
     * With @p Pending the corrections are read from @p slots (sample k's
     * first) and left there; without, none is pending and each sample is the
     * waveform's own value. The saw's ramp delay at each increment is the
     * product setFrequency() rounds, by one product (2 inc blepDelay_ is the
     * units times a power of two of it); the triangle's normalization moves
     * as in movingTriangleRun(), its integrator in @p tri. Returns where it
     * stopped.
     */
    template <Waveform W, bool Pending, class Tri>
    DSPARK_OSC_INLINE int movingTableStretch(T* out, int k, int stop, std::uint64_t& u, std::uint64_t limit,
                                             const std::uint64_t* du, const T* slots, int lead, Tri& tri,
                                             MovingNorm& nr, T& norm) noexcept
    {
        std::uint64_t run = u;
        int e = k;
        if constexpr (W == Waveform::Saw)
        {
            (void) lead;
            (void) tri;
            (void) nr;
            (void) norm;
            const double delayScale = blepDelay_ * 0x1p-51;
            for (; e < stop; ++e)
            {
                const std::uint64_t d = du[e];
                const std::uint64_t next = run + d;
                if (next >= limit) break;
                T delay = static_cast<T>(static_cast<double>(static_cast<std::int64_t>(d)) * delayScale);
                DSPARK_OSC_ROUNDED(delay);
                if constexpr (Pending)
                    out[e] = (rampOf(run) + slots[e - k]) - delay;
                else
                    out[e] = rampOf(run) - delay;
                run = next;
            }
        }
        else if constexpr (W == Waveform::Square)
        {
            (void) tri;
            (void) nr;
            (void) norm;
            while (e < stop && run + du[e] < limit)
            {
                run += du[e];
                ++e;
            }
            const T level = (u < edgeUnits_) ? T(1) : T(-1);
            if (e > k)
            {
                if constexpr (Pending)
                    detail::levelOverBlepStore(out + k, slots, e - k, level, pulseDc_, lead);
                else
                    detail::fillBlep(out + k, e - k, level - pulseDc_);
            }
        }
        else
        {
            (void) lead;
            const T level = (u < edgeUnits_) ? T(1) : T(-1);
            for (; e < stop; ++e)
            {
                const std::uint64_t d = du[e];
                const std::uint64_t next = run + d;
                if (next >= limit) break;
                const Phase inc = phaseOf(d);
                std::int64_t off = static_cast<std::int64_t>(d - nr.anchor);
                if (static_cast<std::uint64_t>(off) + nr.reach > nr.reach + nr.reach) [[unlikely]]
                {
                    solveTrianglePeak(inc);
                    nr = movingNorm();
                    off = 0;
                }
                norm = triNormNear(nr.base, nr.slope, static_cast<T>(off));
                T raw = level;
                if constexpr (Pending) raw = level + slots[e - k];
                out[e] = static_cast<T>(tri.step(inc, 1.0 - inc, static_cast<double>(raw))) * norm;
                run = next;
            }
        }
        u = run;
        return e;
    }

    /**
     * @brief renderMovingTable() for a piece of @p count samples at the units
     *        du of its frequencies f (all in range, none zero).
     *
     * The piece is walked in stretches with no discontinuity in their
     * samples' intervals, found in integers on the units of the grid, each
     * written by movingTableStretch() with the phase, the triangle's
     * integrator and its normalization in registers and the corrections
     * pending read from their store (up to where takeCorrection() would
     * settle it). The sample whose interval holds a discontinuity goes
     * through tableSample() itself (movingTableEdge()), which queues its
     * corrections. Returns how many samples it wrote: fewer once the sum of
     * harmonics takes over.
     */
    template <Waveform W>
    DSPARK_OSC_INLINE int movingTablePiece(T* out, int count, const T* f, const std::uint64_t* du) noexcept
    {
        constexpr int kGroup = detail::kBlepGroup<T>;
        std::uint64_t u = unitsOf(phase_);
        TriangleRun tri(tri_);
        MovingNorm nr = movingNorm();
        T norm = triNorm_;
        // Whether a sample here has queued corrections: what follows reads
        // the store in its own groups (see levelOverBlepStore()).
        bool written = false;
        int k = 0;
        while (k < count)
        {
            const std::uint64_t limit = (u < edgeUnits_) ? edgeUnits_ : kCycleUnits;
            int e;
            if (corrEnd_ != 0)
            {
                const int head = corrHead_;
                const int stop = std::min(count, k + (std::min(corrEnd_, kCorrHeadEnd) - head));
                e = movingTableStretch<W, true>(out, k, stop, u, limit, du, corrBase() + head,
                                                written ? head & (kGroup - 1) : 0, tri, nr, norm);
                if (e > k) advanceCorrections(e - k);
                // The head reached where takeCorrection() settles the store:
                // on from there. (A store with no slot left before it, which
                // the head never meets, would send its sample the per-sample
                // way below.)
                if (e == stop && stop > k)
                {
                    k = e;
                    continue;
                }
            }
            else
            {
                e = movingTableStretch<W, false>(out, k, count, u, limit, du, nullptr, 0, tri, nr, norm);
                if (e == count) break;
            }
            if constexpr (W == Waveform::Triangle)
            {
                // What updateTriNormAt() would have left for the sample before.
                if (e > 0) keepTriNorm(phaseOf(du[e - 1]), norm);
                tri_.take(tri);
            }
            phase_ = phaseOf(u);
            out[e] = movingTableEdge<W>(f[e], du[e]);
            k = e + 1;
            if (special_) [[unlikely]] return k;
            written = true;
            u = unitsOf(phase_);
            if constexpr (W == Waveform::Triangle)
            {
                tri = TriangleRun(tri_);
                nr = movingNorm();
                norm = triNorm_;
            }
        }
        phase_ = phaseOf(u);
        takeMovingLast(f[count - 1], du[count - 1]);
        if constexpr (W == Waveform::Triangle)
        {
            tri_.take(tri);
            keepTriNorm(phaseInc_, norm);
        }
        return count;
    }

    /** @brief The sample of renderMovingTable() at the frequency @p freq (in
     *         range, of @p units on the grid) whose interval holds a
     *         discontinuity: setFrequency()'s steps for it and tableSample(),
     *         out of line. */
    template <Waveform W>
    DSPARK_NOINLINE T movingTableEdge(T freq, std::uint64_t units) noexcept
    {
        takeMovingLast(freq, units);
        if constexpr (W == Waveform::Triangle) updateTriNormAt(phaseInc_, false);
        return tableSample<W>();
    }

    /**
     * @brief processBlock() with frequencies for the PolyBLEP triangle.
     *
     * A piece that movingPiece() takes, with a normalization anchored on the
     * grid, goes by movingTriangleRun() where its increments all lie on one
     * side of kTriangleSingleInc (and the integrator is not to be aligned on
     * the way in); the others go through movingTriangleSamples().
     */
    DSPARK_NOINLINE void renderMovingTriangle(T* out, size_t n, const T* frequencies) noexcept
    {
        constexpr std::uint64_t kSingleUnits = static_cast<std::uint64_t>(kTriangleSingleInc * kGridUnits);
        const double scale = invSampleRate_ * kGridUnits;
        alignas(32) std::uint64_t du[kMovingPiece];
        for (size_t i = 0; i < n; i += kMovingPiece)
        {
            const size_t m = std::min(kMovingPiece, n - i);
            const int count = static_cast<int>(m);
            const T* f = frequencies + i;
            MovingRange range;
            const bool anchored = triAnchorInc_ > 0.0 && triAnchorInc_ < 1.0
                                  && phaseOf(unitsOnGrid(triAnchorInc_)) == triAnchorInc_;
            if (!anchored || !movingPiece(f, count, scale, range, du) || range.low == 0) [[unlikely]]
            {
                movingTriangleSamples(out + i, m, f);
                continue;
            }
            const bool single = range.low > kSingleUnits;
            if (!single && !(range.high <= kSingleUnits && !(phaseInc_ > kTriangleSingleInc))) [[unlikely]]
            {
                movingTriangleSamples(out + i, m, f);
                continue;
            }
            TriangleRun tri(tri_);
            MovingCurve nr = movingCurve();
            T norm = triNorm_;
            std::uint64_t u = unitsOf(phase_);
            const std::uint64_t lag = unitsOnGrid(phaseInc_);
            u = single ? movingTriangleRun<true>(out + i, count, u, lag, du, tri, nr, norm)
                       : movingTriangleRun<false>(out + i, count, u, lag, du, tri, nr, norm);
            tri_.take(tri);
            phase_ = phaseOf(u);
            takeMovingLast(f[m - 1], du[m - 1]);
            keepTriNorm(phaseInc_, norm);
            refreshTriEll();
        }
    }

    /**
     * @brief processBlock() with frequencies for the PolyBLEP triangle, sample
     *        by sample: setFrequency()'s steps for the triangle (its
     *        increment, its normalization, the integrator aligned where it
     *        leaves the one-sample recursion) and getNextSample()'s (the
     *        residual past an edge from the step into the sample, see
     *        stepValue()), with the phase, the increment and the
     *        integrator's state in registers.
     */
    DSPARK_NOINLINE void movingTriangleSamples(T* out, size_t n, const T* frequencies) noexcept
    {
        TriangleRun tri(tri_);
        Phase ph = phase_, inc = phaseInc_, ell = triEll_, blend = triBlend_;
        T freq = frequency_, norm = triNorm_;
        const T top = nyquist_;
        const double perSample = invSampleRate_;
        for (size_t i = 0; i < n; ++i)
        {
            const T f = frequencies[i];
            const Phase in = inc;
            if (f == f)
            {
                freq = std::clamp(f, T(0), top);
                const Phase held = inc;
                inc = toGrid(std::min(static_cast<Phase>(freq) * perSample, 0.5));
                if (inc != triNormInc_)
                {
                    updateTriNormAt(inc, true);
                    norm = triNorm_;
                    ell = triEll_;
                    blend = triBlend_;
                }
                // crossTriangleSingle() under PolyBLEP.
                if (held > kTriangleSingleInc && !(inc > kTriangleSingleInc)) [[unlikely]] tri.align(inc);
            }
            Phase next = ph + inc;
            if (next >= 1.0) [[unlikely]] next -= 1.0;
            out[i] = triangleValue(ph, inc, in, ell, blend, norm, tri);
            ph = next;
        }
        phase_ = ph;
        phaseInc_ = inc;
        frequency_ = freq;
        sawDelay_ = static_cast<T>(2.0 * inc * blepDelay_);
        tri_.take(tri);
    }

    /** @brief polyBlep()'s residual of a sample just before an edge at its
     *         own increment @p inc: @p ph its phase relative to the edge and
     *         @p next the units of the phase the next sample takes (see
     *         blepBeforeEdge(); nothing is handed on, the next sample's
     *         increment may differ). */
    static DSPARK_OSC_INLINE Phase blepBeforeOwn([[maybe_unused]] Phase ph, [[maybe_unused]] std::uint64_t next,
                                                 Phase inc) noexcept
    {
#if DSPARK_OSC_SHARED_QUOTIENT
        return blepAhead(phaseOf(next) / inc);
#else
        return blepBefore((ph - 1.0) / inc);
#endif
    }

    /** @brief blepBeforeOwn() and, to @p after, the residual the sample after
     *         the edge takes from the same step: blepAfter() of the quotient
     *         of the units @p next it takes and @p inc, the one polyBlepStep()
     *         divides for it. One division where the quotient is shared
     *         (DSPARK_OSC_SHARED_QUOTIENT), two on Apple's cores. */
    static DSPARK_OSC_INLINE Phase blepBeforeCarry([[maybe_unused]] Phase ph, std::uint64_t next, Phase inc,
                                                   Phase& after) noexcept
    {
#if DSPARK_OSC_SHARED_QUOTIENT
        return blepBeforeEdge(ph, next, inc, after);
#else
        after = blepAfter(phaseOf(next) / inc);
        return blepBefore((ph - 1.0) / inc);
#endif
    }

    /// What processBlock() with frequencies reads of the pulse, the same for
    /// every sample (see movingPolyValue()).
    struct MovingPulse
    {
        std::uint64_t below = 0;   ///< edgeUnits_.
        bool fallOnGrid = true;    ///< The falling edge lies on the grid.
        Phase edgeAt = 0.5;        ///< The width.
        Phase dc = 0.0;            ///< pulseDc_.
        T highOut = T(1);          ///< The high level less the dc.
        T lowOut = T(-1);          ///< The low level less the dc.
    };

    [[nodiscard]] MovingPulse movingPulse() const noexcept
    {
        MovingPulse p;
        p.below = edgeUnits_;
        p.fallOnGrid = std::is_same_v<T, float> || phaseOf(p.below) == static_cast<Phase>(pulseWidth_);
        p.edgeAt = static_cast<Phase>(pulseWidth_);
        p.dc = static_cast<Phase>(pulseDc_);
        p.highOut = static_cast<T>(1.0 - p.dc);
        p.lowOut = static_cast<T>(-1.0 - p.dc);
        return p;
    }

    /// One pulse edge in reach. Select its step before dividing. Evaluating
    /// both quotients can raise invalid at a stop even though only the
    /// quotient of a nonzero step contributes to the sample.
    [[nodiscard]] static DSPARK_OSC_INLINE Phase pulseEdgeStep(std::uint64_t u,
                                                               [[maybe_unused]] std::uint64_t next,
                                                               std::uint64_t lead, std::uint64_t lag) noexcept
    {
        const bool after = u < lag;
        Phase step = phaseOf(after ? lag : lead);
        DSPARK_OSC_ROUNDED(step);
#if DSPARK_OSC_SHARED_QUOTIENT
        const Phase t = phaseOf(after ? u : next) / step;
        return after ? blepAfter(t) : blepAhead(t);
#else
        const Phase t = (phaseOf(u) - (after ? 0.0 : 1.0)) / step;
        return after ? blepAfter(t) : blepBefore(t);
#endif
    }

    // p.below is the first grid point at or after the fall. The
    // caller has checked that exactly one step covers the edge.
    [[nodiscard]] static DSPARK_OSC_INLINE Phase coveredFall(std::uint64_t h, std::uint64_t lead,
                                                             std::uint64_t lag, const MovingPulse& p) noexcept
    {
        const bool after = h < lag;
        const Phase fraction = phaseOf(p.below) - p.edgeAt;
#if DSPARK_OSC_SHARED_QUOTIENT
        const Phase delta = phaseOf(after ? h : h + lead - kCycleUnits) + fraction;
#else
        const Phase delta = (after ? phaseOf(h) : -phaseOf(kCycleUnits - h)) + fraction;
#endif
        Phase step = phaseOf(after ? lag : lead);
        DSPARK_OSC_ROUNDED(step);
#if DSPARK_OSC_SHARED_QUOTIENT
        const Phase t = delta / step;
        return after ? blepAfter(t) : blepAhead(t);
#else
        const Phase t = delta / step;
        return after ? blepAfter(t) : blepBefore(t);
#endif
    }

    /**
     * @brief stepValue()'s saw (W Saw) or pulse (W Square, @p p) for the
     *        sample at the grid units @p u, @p next the units of the sample
     *        after it: @p lead the units of its own step and @p lag those of
     *        the step into it, each zero below polyBlep()'s least increment.
     *
     * The samples clear of every edge are the ramp or the pulse's level less
     * its dc; one its own step takes over an edge takes the residual before
     * it from its own quotient, one the step into it took over an edge the
     * residual after it from that step's quotient (polyBlepStep()), the same
     * quotient the sample before took: next < lead is the wrap of the own
     * step, u < lag the wrap of the step before.
     */
#if defined(DSPARK_OSC_PULSE_CLANG_BASE)
    template <Waveform W, bool Joined = false>
#else
    template <Waveform W>
#endif
    static DSPARK_OSC_INLINE T movingPolyValue(std::uint64_t u, std::uint64_t next, std::uint64_t lead,
                                               std::uint64_t lag, [[maybe_unused]] const MovingPulse& p) noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        if constexpr (W == Waveform::Saw)
        {
            const Phase ph = phaseOf(u);
            if (u < lag) return static_cast<T>(2.0 * ph - 1.0 - blepAfter(ph / phaseOf(lag)));
            if (next < lead) return static_cast<T>(2.0 * ph - 1.0 - blepBeforeOwn(ph, next, phaseOf(lead)));
            return rampOf(u);
        }
        else
        {
            const std::uint64_t h = (u - p.below) & kMask;
            const std::uint64_t hNext = (next - p.below) & kMask;
            // The past distance in units is h plus a fraction in
            // [0,1). Its integer part decides the incoming interval.
            // A positive lead spans the fall exactly when hNext < lead,
            // including the zero residual at an exact endpoint.
#if defined(DSPARK_OSC_PULSE_CLANG_BASE)
            // A step below the threshold still advances the phase.
            // Test the windows at u + lead where lead is zero there.
            const std::uint64_t at = u + lead;
            const std::uint64_t reach = lag + lead;
            const bool nearWrap = Joined ? (at & kMask) < reach : (u < lag || next < lead);
            const bool nearFall = Joined ? ((at - p.below) & kMask) < reach : (h < lag || hNext < lead);
#else
            const bool nearWrap = u < lag || next < lead;
            const bool nearFall = h < lag || hNext < lead;
#endif
            if (!(nearWrap || nearFall)) return (u < p.below) ? p.highOut : p.lowOut;
            Phase raw = (u < p.below) ? 1.0 : -1.0;
            if (nearWrap)
            {
                raw += pulseEdgeStep(u, next, lead, lag);
            }
            if (nearFall)
            {
                if (p.fallOnGrid)
                {
                    // The half phase is the phase of the units h.
                    raw -= pulseEdgeStep(h, hNext, lead, lag);
                }
                else
                {
                    raw -= coveredFall(h, lead, lag, p);
                }
            }
            return static_cast<T>(raw - p.dc);
        }
    }

    /// The units @p d of an increment where it has residuals (polyBlep()'s
    /// least), zero below: movingPolyValue()'s lead and lag.
    static DSPARK_OSC_INLINE std::uint64_t movingReach(std::uint64_t d) noexcept
    {
        return (d < kLeastWhole) ? 0 : d;
    }

    /** @brief movingPolyValue() for @p n samples, each at the increment
     *         setFrequency() makes of its frequency (NaN keeps the one before):
     *         @p u, @p freq and @p inc carry the phase in units, the
     *         frequency and its increment from one sample to the next (on the
     *         way in the increment of the step into the first sample). */
    template <Waveform W>
    DSPARK_OSC_INLINE void movingPolySamples(T* out, size_t n, const T* frequencies, std::uint64_t& u, T& freq,
                                             Phase& inc, const MovingPulse& p) const noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        const T top = nyquist_;
        const double perSample = invSampleRate_;
        // Where the clock stays in grid units, convert only at entry and
        // exit. A missing frequency leaves the last increment in effect.
#if defined(DSPARK_OSC_PULSE_CLANG_BASE)
        constexpr bool useUnits = W == Waveform::Square && std::is_same_v<T, double>;
#else
        constexpr bool useUnits = false;
#endif
        std::uint64_t du = unitsOnGrid(inc);
        std::uint64_t lag = movingReach(du);
        for (size_t i = 0; i < n; ++i)
        {
            const T f = frequencies[i];
            if (f == f)
            {
                freq = std::clamp(f, T(0), top);
                const Phase step = std::min(static_cast<Phase>(freq) * perSample, 0.5);
                if constexpr (useUnits)
                    du = static_cast<std::uint64_t>(static_cast<std::int64_t>(step * kGridUnits + 0.5));
                else
                    inc = toGrid(step);
            }
            if constexpr (!useUnits) du = unitsOnGrid(inc);
            const std::uint64_t lead = movingReach(du);
            const std::uint64_t next = (u + du) & kMask;
#if defined(DSPARK_OSC_PULSE_CLANG_BASE)
            out[i] = movingPolyValue<W, W == Waveform::Square && std::is_same_v<T, double>>(u, next, lead, lag, p);
#else
            out[i] = movingPolyValue<W>(u, next, lead, lag, p);
#endif
            u = next;
            lag = lead;
        }
        if constexpr (useUnits) inc = phaseOf(du);
    }

    /** @brief The saw's ramp 2 ph - 1 at the grid units @p u, rounded once
     *         to T (the integer is exact, the scale a power of two): on
     *         AArch64 one conversion of the integer as a fixed-point number
     *         with 52 fractional bits, the same single rounding. */
    static DSPARK_OSC_INLINE T rampOf(std::uint64_t u) noexcept
    {
        const std::int64_t twice = static_cast<std::int64_t>(u + u) - static_cast<std::int64_t>(kCycleUnits);
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && defined(__aarch64__)
        if constexpr (std::is_same_v<T, float>)
        {
            float value;
            __asm__("scvtf %s0, %x1, #52" : "=w"(value) : "r"(twice));
            return value;
        }
        else if constexpr (std::is_same_v<T, double>)
        {
            double value;
            __asm__("scvtf %d0, %x1, #52" : "=w"(value) : "r"(twice));
            return value;
        }
        else
#endif
        if constexpr (std::is_same_v<T, float>)
            return static_cast<float>(twice) * 0x1p-52f;
        else
            return static_cast<T>(static_cast<Phase>(twice) * (1.0 / kGridUnits));
    }

    /**
     * @brief movingPolyValue() for @p n samples at the units du (none below
     *        polyBlep()'s least) from @p u on, du[-1] the lag of the first
     *        (see movingReach()); returns the units after them.
     *
     * The edges are found in integers on the units of the next sample (the
     * phase not wrapped runs on by one sum a sample, the wrap off that
     * chain): next < d + lag holds exactly where the sample's own step or
     * the step into it takes the phase over the edge. A sample clear of them
     * is the ramp or the level as it is, one next to an edge a branch taken
     * (rare at low pitches).
     */
    template <Waveform W>
    static DSPARK_OSC_INLINE std::uint64_t movingPolyRun(T* out, int n, std::uint64_t u, const std::uint64_t* du,
                                                         const MovingPulse& p) noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        std::uint64_t run = u;
        std::uint64_t lag = du[-1];
        const std::uint64_t* const end = du + n;
        for (; du != end; ++du, ++out)
        {
            const std::uint64_t d = *du;
            run += d;
            const std::uint64_t next = run & kMask;
            const std::uint64_t reach = d + lag;
            if constexpr (W == Waveform::Saw)
            {
                if (next < reach) [[unlikely]]
                    *out = movingPolyValue<W>(u, next, d, lag, p);
                else
                    *out = rampOf(u);
            }
            else
            {
                const std::uint64_t hNext = (next - p.below) & kMask;
                const bool nearFall = hNext < reach;
                if (next < reach || nearFall) [[unlikely]]
                    *out = movingPolyValue<W>(u, next, d, lag, p);
                else
                    *out = (u < p.below) ? p.highOut : p.lowOut;
            }
            u = next;
            lag = d;
        }
        return u;
    }

    /**
     * @brief movingPolyRun() in one pass that carries each edge's residual on
     *        to the sample after it. The saw and a pulse with an edge on
     *        the grid can pass the quotient to the next sample. Builds
     *        that also carry a fall between grid points add the fraction
     *        of a unit to the distance before dividing.
     *
     * A sample whose own step takes the phase over an edge (the sum of its
     * units and the step's at or past a cycle, the falling edge's on the half
     * phase h) takes its residual and leaves the residual of the sample after
     * it, the one that sample's step in gives it (polyBlepStep()); the first
     * sample takes its own from du[-1]. A sample is never past and before the
     * same edge (each increment at most half a cycle), and the sum of a
     * residual and zero is the residual: every sample is movingPolyValue()'s,
     * bit for bit. A sample clear of every edge and carrying nothing is the
     * ramp or the level as it is, one branch a sample that is rarely taken at
     * low pitches.
     */
    template <Waveform W>
    static DSPARK_OSC_INLINE std::uint64_t movingPolyCarry(T* out, int n, std::uint64_t u, const std::uint64_t* du,
                                                           [[maybe_unused]] const MovingPulse& p) noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        const std::uint64_t lag = du[-1];
        Phase wrapCarry = 0.0;
        [[maybe_unused]] Phase fallCarry = 0.0;
#if defined(DSPARK_OSC_PULSE_FRACTION)
        [[maybe_unused]] const Phase fraction =
            static_cast<Phase>(static_cast<std::int64_t>(p.below)) - p.edgeAt * kGridUnits;
#endif
        bool carried = false;
        if (u < lag) [[unlikely]]
        {
#if defined(DSPARK_OSC_PULSE_GCC_BASE)
            if constexpr (W == Waveform::Square && std::is_same_v<T, double>)
                wrapCarry = blepAfter(static_cast<Phase>(static_cast<std::int64_t>(u)) / static_cast<Phase>(static_cast<std::int64_t>(lag)));
            else
                wrapCarry = blepAfter(phaseOf(u) / phaseOf(lag));
#else
            wrapCarry = blepAfter(phaseOf(u) / phaseOf(lag));
#endif
            carried = true;
        }
        if constexpr (W != Waveform::Saw)
        {
            const std::uint64_t h = (u - p.below) & kMask;
            if (h < lag) [[unlikely]]
            {
#if defined(DSPARK_OSC_PULSE_FRACTION)
                if constexpr (std::is_same_v<T, double> && DSPARK_OSC_SHARED_QUOTIENT)
                {
                    Phase span = static_cast<Phase>(static_cast<std::int64_t>(lag));
                    DSPARK_OSC_ROUNDED(span);
                    fallCarry = blepAfter((static_cast<Phase>(static_cast<std::int64_t>(h)) + fraction) / span);
                }
                else
                    fallCarry = blepAfter(phaseOf(h) / phaseOf(lag));
#else
                fallCarry = blepAfter(phaseOf(h) / phaseOf(lag));
#endif
                carried = true;
            }
        }
        // The phase not wrapped runs on by one sum a sample (2^64 is a whole
        // number of cycles), the wrap off that chain: the next sample's units
        // below the step's own where the step took the phase over the edge.
        std::uint64_t run = u;
        for (int i = 0; i < n; ++i)
        {
            const std::uint64_t d = du[i];
            run += d;
            const std::uint64_t next = run & kMask;
            if constexpr (W == Waveform::Saw)
            {
                const bool edge = next < d;
                if (edge || carried) [[unlikely]]
                {
                    const Phase ph = phaseOf(u);
                    Phase after = 0.0;
                    const Phase residual = edge ? blepBeforeCarry(ph, next, phaseOf(d), after) : wrapCarry;
                    out[i] = static_cast<T>(2.0 * ph - 1.0 - residual);
                    wrapCarry = after;
                    carried = edge;
                }
                else
                {
                    out[i] = rampOf(u);
                }
            }
            else
            {
                const std::uint64_t hNext = (next - p.below) & kMask;
                const bool wrap = next < d;
                const bool fall = hNext < d;
                if (wrap || fall || carried) [[unlikely]]
                {
                    Phase raw = (u < p.below) ? 1.0 : -1.0;
                    Phase wrapAfter = 0.0, fallAfter = 0.0;
#if defined(DSPARK_OSC_PULSE_GCC_BASE)
                    if constexpr (std::is_same_v<T, double>)
                    {
                        if (wrap)
                        {
                            const Phase t = static_cast<Phase>(static_cast<std::int64_t>(next)) / static_cast<Phase>(static_cast<std::int64_t>(d));
                            raw += blepAhead(t);
                            wrapAfter = blepAfter(t);
                        }
                        else raw += wrapCarry;
                    }
                    else
                        raw += wrap ? blepBeforeCarry(phaseOf(u), next, phaseOf(d), wrapAfter) : wrapCarry;
#else
                    raw += wrap ? blepBeforeCarry(phaseOf(u), next, phaseOf(d), wrapAfter) : wrapCarry;
#endif
#if defined(DSPARK_OSC_PULSE_FRACTION)
                    if constexpr (std::is_same_v<T, double> && DSPARK_OSC_SHARED_QUOTIENT)
                    {
                        if (fall)
                        {
                            // The phase above the fall is the integer
                            // distance plus the part below the grid point.
                            Phase span = static_cast<Phase>(static_cast<std::int64_t>(d));
                            DSPARK_OSC_ROUNDED(span);
                            const Phase t = (static_cast<Phase>(static_cast<std::int64_t>(hNext)) + fraction) / span;
                            raw -= blepAhead(t);
                            fallAfter = blepAfter(t);
                        }
                        else raw -= fallCarry;
                    }
                    else
                    {
                        raw -= fall ? blepBeforeCarry(phaseOf((u - p.below) & kMask), hNext, phaseOf(d), fallAfter)
                                    : fallCarry;
                    }
#else
                    raw -= fall ? blepBeforeCarry(phaseOf((u - p.below) & kMask), hNext, phaseOf(d), fallAfter)
                                : fallCarry;
#endif
                    out[i] = static_cast<T>(raw - p.dc);
                    wrapCarry = wrapAfter;
                    fallCarry = fallAfter;
                    carried = wrap || fall;
                }
                else
                {
                    out[i] = (u < p.below) ? p.highOut : p.lowOut;
                }
            }
            u = next;
        }
        return u;
    }

    /**
     * @brief movingPolyRun() without a branch per sample, for pitches where
     *        many samples lie next to an edge (there the branch was
     *        mispredicted about one sample in three): every sample's clear
     *        value first, keeping a list of those next to an edge as it goes,
     *        then each of those by movingPolyValue().
     */
    template <Waveform W>
    static DSPARK_OSC_INLINE std::uint64_t movingPolyList(T* out, int n, std::uint64_t u, const std::uint64_t* du,
                                                          const MovingPulse& p) noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        std::uint64_t at[kMovingPiece];
        std::uint8_t listed[kMovingPiece];
        int count = 0;
        std::uint64_t run = u;
        for (int i = 0; i < n; ++i)
        {
            const std::uint64_t d = du[i];
            run += d;
            const std::uint64_t next = run & kMask;
            const std::uint64_t reach = d + du[i - 1];
            bool edge = next < reach;
            if constexpr (W == Waveform::Saw)
            {
                out[i] = rampOf(u);
            }
            else
            {
                const std::uint64_t hNext = (next - p.below) & kMask;
                edge = edge || hNext < reach;
                out[i] = (u < p.below) ? p.highOut : p.lowOut;
            }
            at[i] = u;
            listed[count] = static_cast<std::uint8_t>(i);
            count += edge ? 1 : 0;
            u = next;
        }
        for (int j = 0; j < count; ++j)
        {
            const int i = listed[j];
            out[i] = movingPolyValue<W>(at[i], (at[i] + du[i]) & kMask, du[i], du[i - 1], p);
        }
        return u;
    }

    /**
     * @brief What the kernels of processBlock() with frequencies read for the
     *        saw (W Saw) or the pulse of @p p (W Square), made by each call
     *        from the settings: kept in the object it took more than the room
     *        an oscillator has (an effect keeps dozens of them, on a thread's
     *        stack too), and the call's cost of making it is a few products.
     *
     * The pulse's edges lie apart (polyApart()) at every increment up to
     * (min(w, 1 - w) - guard) / 2 cycles; `apart` lies below the product of
     * the frequency of that increment and the scale by a millionth of it,
     * far more than the half unit a product's units add and any rounding, so
     * the kernels' formula for edges apart is only taken where it holds (the
     * other one gives the same values there too). Made only where the AVX2
     * kernels, which alone read it, exist.
     */
    template <Waveform W>
    [[nodiscard]] detail::MovingBlepSetup movingBlepSetup(const MovingPulse& p) const noexcept
    {
        detail::MovingBlepSetup s;
        s.scale = invSampleRate_ * kGridUnits;
        s.least = kLeastProduct;
        s.top = static_cast<double>(nyquist_);
        s.width = p.edgeAt;
        s.dc = p.dc;
        s.guard = 2.0 * kPolyGuard;
        s.highOut = static_cast<double>(p.highOut);
        s.lowOut = static_cast<double>(p.lowOut);
        s.below = p.below;
        s.dense = (W == Waveform::Saw) ? kMovingDenseSaw : kMovingDensePulse;
#if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
        if constexpr (W != Waveform::Saw) s.apart = movingApart(p);
#endif
        return s;
    }

    /// The product of a frequency and the scale up to which the edges of the
    /// pulse of @p p lie apart, or -1 where they never do (see
    /// movingBlepSetup()).
    [[nodiscard]] static double movingApart(const MovingPulse& p) noexcept
    {
        const double width = p.edgeAt;
        const double room = (std::min(width, 1.0 - width) - 2.0 * kPolyGuard) * 0.5;
        return (room > kPolyGuard) ? room * kGridUnits * (1.0 - 1.0 / 1048576.0) : -1.0;
    }

    /**
     * @brief Whether processBlock() with frequencies writes a block of @p n
     *        samples that starts at the frequency @p f by the vector kernels
     *        (the pulse of @p p) rather than by the per-sample formula on the
     *        units (where detail::movingBlepWide()).
     *
     * The formula carries each edge's residual to the sample after it
     * (movingPolyCarry()) and costs less at some pitches and block lengths,
     * measured cell by cell against the kernels on two processors or more of
     * each target (Apple M1 and M2 Pro; AVX2 and SSE2 on Intel Xeon 6975P-C,
     * AMD EPYC 7763, 9V45 and 9V74; MSVC; in blocks of 16, 64 and 512), and
     * taken where it costs less on all of them (where they disagree, the
     * kernels keep the cell, as before). With four doubles to a
     * register: blocks of up to kMovingShortBlock samples from a 32nd of the
     * sample rate up to an eighth (the saw) or a tenth (the pulse); on MSVC
     * the pulse's blocks of up to that length below a fifth from none. With
     * two: every block but those longer than kMovingShortBlock below a tenth
     * (the saw) or a 25th (the pulse). On Apple's cores below a quarter of
     * the sample rate, except for a pulse whose edges lie apart from a
     * seventh on (the square from 7 kHz). NaN takes the kernels or the
     * formula as its comparisons fall: each hands it to the per-sample steps.
     * Either way gives the same samples, so the test is as short as it can
     * be: the first frequency's increment against constants one instruction
     * loads (every instruction of it is paid by each call: on Apple's cores
     * the pulse in blocks of 16 ran 4 to 8 % slower with the kernels' own
     * bound worked out, and with AVX2 a pulse in blocks of 16 at low pitches
     * 3 to 5 % slower with the edges apart tested as well).
     */
    template <Waveform W>
    [[nodiscard]] bool movingTakesBlocks(T f, [[maybe_unused]] size_t n, [[maybe_unused]] const MovingPulse& p) const noexcept
    {
        [[maybe_unused]] const double inc = static_cast<double>(f) * invSampleRate_;
#if defined(DSPARK_OSC_APPLE_KERNELS)
        if constexpr (W == Waveform::Saw)
            return inc >= kMovingBlocksInc;
        else
            return inc >= kMovingBlocksInc || (inc * kMovingBlocksPulseSteps >= 1.0 && movingEdgesApart(inc, p));
#else
        if (detail::movingBlepFour())
        {
            if constexpr (W == Waveform::Saw)
                return !(n <= kMovingShortBlock && inc >= kMovingShortLow && inc < kMovingShortSaw);
  #if defined(_MSC_VER) && !defined(__clang__)
            else
                return !(n <= kMovingShortBlock && inc < kMovingShortWide);
  #else
            else
                return !(n <= kMovingShortBlock && inc >= kMovingShortLow && inc < kMovingShortPulse);
  #endif
        }
        if constexpr (W == Waveform::Saw)
            return n > kMovingShortBlock && inc < kMovingPairSaw;
        else
            return n > kMovingShortBlock && inc < kMovingPairPulse;
#endif
    }

    /// Whether the edges of the pulse of @p p lie two increments @p inc
    /// apart, give or take a rounding and polyApart()'s guard
    /// (movingTakesBlocks()'s choice of a path only: the kernels test it for
    /// themselves).
    [[nodiscard]] static bool movingEdgesApart(double inc, const MovingPulse& p) noexcept
    {
        return inc + inc <= std::min(p.edgeAt, 1.0 - p.edgeAt);
    }

    /**
     * @brief Whether renderMovingPolySteps() writes a piece whose largest
     *        increment is @p high units by movingPolyCarry(). The caller
     *        checks whether the falling edge is eligible.
     *
     * On x86 always: there the formula takes the pieces where it costs less
     * than the kernels (movingTakesBlocks()), and that is how it was
     * measured. Elsewhere from kMovingListUnits on: below, with an edge every
     * 32 samples or fewer, the loop from edge to edge (movingPolyRun()) costs
     * less than a test of every sample (3 to 9 % on Neoverse V3 and Apple
     * M1). On Apple's cores the saw only up to kMovingCarrySaw: above,
     * movingPolyList() costs a tenth less (both divide twice an edge there).
     * The paths give the same samples.
     */
    template <Waveform W>
    [[nodiscard]] static DSPARK_OSC_INLINE bool movingCarries([[maybe_unused]] std::uint64_t high) noexcept
    {
#if defined(DSPARK_SIMD_SSE2)
        return true;
#elif defined(DSPARK_OSC_APPLE_KERNELS)
        return high >= kMovingListUnits && (W != Waveform::Saw || high < kMovingCarrySaw);
#else
        return high >= kMovingListUnits;
#endif
    }

    // A one-sample pitch block can skip both residuals if neither
    // step leaves this half of the pulse. The grid sums are exact.
    [[nodiscard]] DSPARK_OSC_INLINE T movingPulseSample(T frequency) noexcept
    {
        const Phase ph = phase_;
        const Phase in = phaseInc_;
        takeFrequency<Waveform::Sine>(frequency);
        const Phase inc = phaseInc_;
        const Phase sum = ph + inc;
        phase_ = (sum >= 1.0) ? sum - 1.0 : sum;

        const bool high = ph < pulseWidth_;
        const Phase left = high ? 0.0 : pulseWidth_;
        const Phase right = high ? pulseWidth_ : 1.0;
        if (ph - in >= left && sum <= right)
            return static_cast<T>((high ? 1.0 : -1.0) - pulseDc_);
        return stepValue<Waveform::Square>(ph, inc, in, pulseWidth_, pulseDc_);
    }

    /**
     * @brief processBlock() with frequencies for the PolyBLEP saw (W Saw) or
     *        pulse (W Square).
     *
     * Every sample is what plainValue() returns for it at the increment
     * setFrequency() gives its frequency, bit for bit: the phase in units of
     * the grid moves on by each sample's own count of units (integer sums,
     * exact). Where detail::movingBlepWide() and movingTakesBlocks() at the
     * block's first frequency the vector kernels write the block
     * (detail::movingBlepRun(), reading movingBlepSetup()); elsewhere
     * (renderMovingPolySteps()) each piece of up to kMovingPiece samples has
     * its units worked out several at a time (movingPieceTest()) and is
     * written by the per-sample formula on them: in one pass that carries
     * each edge's residual on where movingCarries() (movingPolyCarry()),
     * or by movingPolyRun() and, from kMovingListUnits on, movingPolyList()
     * where the residual is computed on each side. What neither takes (a
     * frequency that is NaN or out of range, an increment below polyBlep()'s
     * least, samples past the kernels' last whole register) takes its
     * frequencies one by one.
     *
     * Only the choice of a path is written here: each path is a function of
     * its own (renderMovingPolyBlocks(), renderMovingPolySteps()), in line
     * or not by the build (DSPARK_OSC_BLOCKS_INLINE,
     * DSPARK_OSC_STEPS_OUTLINE).
     */
    template <Waveform W>
    DSPARK_NOINLINE void renderMovingPoly(T* out, size_t n, const T* frequencies) noexcept
    {
#if defined(DSPARK_OSC_AVX2_LIMITS) || defined(DSPARK_OSC_PULSE_GCC_BASE)
        if constexpr (W == Waveform::Square && std::is_same_v<T, double>)
        {
            if (n == 1)
            {
                out[0] = movingPulseSample(frequencies[0]);
                return;
            }
        }
#endif
#if !defined(DSPARK_OSC_PULSE_SAVE_LAST)
        if constexpr (W == Waveform::Square && std::is_same_v<T, double>)
        {
#if defined(DSPARK_OSC_NEON_LIMITS)
            // The scalar loop also accepts an empty block. Keep missing
            // pitches out of the vector conversions when working in place.
            if (out == frequencies) [[unlikely]]
#else
            if (n != 0 && out == frequencies) [[unlikely]]
#endif
            {
                renderMovingSamples(out, n, frequencies);
                return;
            }
        }
#endif
        if (!detail::movingBlepWide() || n == 0 || !movingTakesBlocks<W>(frequencies[0], n, movingPulse()))
            renderMovingPolySteps<W>(out, n, frequencies);
        else
            renderMovingPolyBlocks<W>(out, n, frequencies);
    }

    /** @brief renderMovingPoly() on the vector kernels
     *         (detail::movingBlepRun()), the samples they leave written by
     *         movingPolySamples(). */
    template <Waveform W>
    DSPARK_OSC_BLOCKS_INLINE void renderMovingPolyBlocks(T* out, size_t n, const T* frequencies) noexcept
    {
#if defined(DSPARK_OSC_PULSE_SAVE_LAST)
        if constexpr (W == Waveform::Square && std::is_same_v<T, double>)
        {
            if (n != 0 && out == frequencies) [[unlikely]]
            {
                renderMovingSamples(out, n, frequencies);
                return;
            }
        }
#endif
        const MovingPulse p = movingPulse();
        T freq = frequency_;
        Phase inc = phaseInc_;
        std::uint64_t u = unitsOf(phase_);
        const detail::MovingBlepSetup s = movingBlepSetup<W>(p);
        size_t i = 0;
        while (i < n)
        {
            const size_t span = std::min(n - i, kMovingSpan);
            // On the way in the lag of the first sample (see movingReach()).
            std::uint64_t last = movingReach(unitsOnGrid(inc));
            const auto done = static_cast<size_t>(detail::movingBlepRun<(W == Waveform::Saw) ? 0 : 1>(
                out + i, static_cast<int>(span), frequencies + i, s, u, last));
            if (done != 0)
            {
                inc = phaseOf(last);
                freq = frequencies[i + done - 1];
                i += done;
            }
            if (done < span)
            {
                const size_t m = std::min(kMovingRun, n - i);
                movingPolySamples<W>(out + i, m, frequencies + i, u, freq, inc, p);
                i += m;
            }
        }
        leaveMovingPoly(freq, inc, u);
    }

    /** @brief renderMovingPoly() by the per-sample formula on the units of
     *         the grid, a piece of up to kMovingPiece samples at a time (see
     *         DSPARK_OSC_STEPS_OUTLINE for where it is a function of its
     *         own). */
    template <Waveform W>
    DSPARK_OSC_STEPS_OUTLINE void renderMovingPolySteps(T* out, size_t n, const T* frequencies) noexcept
    {
        // Made here, not handed in by reference: the levels then stay in
        // registers (they are T, as the samples are, and every sample written
        // would load them again), and with float samples the falling edge is
        // on the grid as the compiler knows it (handed in, every sample tested
        // it, and the pulse on Apple's cores ran up to a third slower).
        const MovingPulse p = movingPulse();
        T freq = frequency_;
        Phase inc = phaseInc_;
        std::uint64_t u = unitsOf(phase_);
        const double scale = invSampleRate_ * kGridUnits;
        // du[-1]: the lag of a piece's first sample, the units of the step
        // into it (see movingReach()); the units stay aligned.
#if defined(DSPARK_OSC_AVX2_LIMITS)
        // With four native lanes movingTakesBlocks() sends only short
        // pulses here. Keep their increments in a single piece.
        constexpr bool kShort = W == Waveform::Square && std::is_same_v<T, float> && simd::kVecWidth<double> == 4;
#else
        constexpr bool kShort = false;
#endif
        assert(!kShort || n <= kMovingShortBlock);
        alignas(32) std::uint64_t units[(kShort ? kMovingShortBlock : kMovingPiece) + 4];
        std::uint64_t* const du = units + 4;
        for (size_t i = 0; i < n; i += (kShort ? n : kMovingPiece))
        {
            const size_t m = kShort ? n : std::min(kMovingPiece, n - i);
            const int count = static_cast<int>(m);
            const T* f = frequencies + i;
            MovingRange range;
            du[-1] = movingReach(unitsOnGrid(inc));
            if (!movingPieceTest(f, count, scale, range, du) || range.low < kLeastWhole) [[unlikely]]
            {
                movingPolySamples<W>(out + i, m, f, u, freq, inc, p);
                continue;
            }
#if defined(DSPARK_OSC_PULSE_SAVE_LAST)
            if constexpr (W == Waveform::Square && std::is_same_v<T, double>) freq = f[m - 1];
#endif
#if defined(DSPARK_OSC_PULSE_FRACTION)
            if ((W == Waveform::Saw || p.fallOnGrid || (std::is_same_v<T, double> && DSPARK_OSC_SHARED_QUOTIENT))
                && movingCarries<W>(range.high))
#else
            if ((W == Waveform::Saw || p.fallOnGrid) && movingCarries<W>(range.high))
#endif
                u = movingPolyCarry<W>(out + i, count, u, du, p);
            else
                u = (range.high >= kMovingListUnits) ? movingPolyList<W>(out + i, count, u, du, p)
                                                     : movingPolyRun<W>(out + i, count, u, du, p);
            inc = phaseOf(du[m - 1]);
#if defined(DSPARK_OSC_PULSE_SAVE_LAST)
            if constexpr (W != Waveform::Square || !std::is_same_v<T, double>) freq = f[m - 1];
#else
            freq = f[m - 1];
#endif
        }
        leaveMovingPoly(freq, inc, u);
    }

    /** @brief What renderMovingPoly() leaves after a block: the last
     *         sample's frequency @p freq and increment @p inc, and the phase
     *         at the grid units @p u. */
    DSPARK_OSC_INLINE void leaveMovingPoly(T freq, Phase inc, std::uint64_t u) noexcept
    {
        frequency_ = freq;
        phaseInc_ = inc;
        sawDelay_ = static_cast<T>(2.0 * inc * blepDelay_);
        phase_ = phaseOf(u);
    }

public:
    /** @brief Generator contract alias for getNextSample() (GeneratorProcessor). */
    [[nodiscard]] inline T getSample() noexcept { return getNextSample(); }

    /**
     * @brief Fills every channel of the view with the generated waveform.
     * Satisfies the GeneratorProcessor concept. The oscillator is mono, so all
     * channels receive the same signal (channel 0 is generated, the rest copy it).
     */
    void generateBlock(AudioBufferView<T> buffer) noexcept
    {
        const int nCh = buffer.getNumChannels();
        const int nS  = buffer.getNumSamples();
        if (nCh <= 0)
        {
            for (int i = 0; i < nS; ++i)
                (void) getNextSample();   // keep the phase advancing
            return;
        }
        T* ch0 = buffer.getChannel(0);
        processBlock(ch0, static_cast<size_t>(std::max(nS, 0)));
        for (int ch = 1; ch < nCh; ++ch)
            std::copy_n(ch0, static_cast<size_t>(nS), buffer.getChannel(ch));
    }

    [[nodiscard]] T getPhase() const noexcept { return static_cast<T>(phase_); }
    [[nodiscard]] T getFrequency() const noexcept { return frequency_; }
    [[nodiscard]] Waveform getWaveform() const noexcept { return waveform_; }
    [[nodiscard]] T getSyncRatio() const noexcept { return syncRatio_; }
    [[nodiscard]] T getPulseWidth() const noexcept { return pulseWidth_; }

private:
    /// Largest increments whose PolyBLEP stretches processBlock() finds one at
    /// a time: beyond them a stretch between corrections is too short to
    /// gain from it.
    static constexpr Phase kBlockSawInc = 1.0 / 8.0;
    static constexpr Phase kBlockPulseInc = 1.0 / 16.0;
    /// Shortest block the PolyBLEP vector kernels write (see polyWay()).
    static constexpr size_t kPlainBlepRun = 16;
    /// kPolyGuard in units of the phase grid, rounded up.
    static constexpr std::uint64_t kPolyGuardUnits = 4503600;

    /** @brief The per-sample loop of processBlock(), out of line; hard
     *         sync goes on to the loop of its waveform (see renderSync()). */
    DSPARK_NOINLINE void renderSamples(T* out, size_t n) noexcept
    {
        // A step held for the first sample (see holdStep()): that sample,
        // then the rest of the block its own way.
        if (stepPending_) [[unlikely]]
        {
            if (n == 0) return;
            out[0] = nextStepSample();
            processBlock(out + 1, n - 1);
            return;
        }
        if (syncOn_ && !harmonic_)
        {
            renderSyncBlock(out, n);
            return;
        }
        if (lineOn() && !syncOn_ && !harmonic_)
        {
            renderLine(out, n);
            return;
        }
        for (size_t i = 0; i < n; ++i)
            out[i] = getNextSample();
    }

    /// The values of the triangle's integrator (see TriangleStateOf) as a
    /// block's loop keeps them, in registers.
    template <bool Apart, class Unused = void>
    struct TriangleSlots
    {
        double last = 0.0;     ///< y[n-1], the integrator's output.
        double before = 0.0;   ///< y[n-2].
        double carry = 0.0;    ///< inc[n-1] x[n-1].
        double leak = 1.0;     ///< a[n-1].
    };
    /// And as the object keeps them: 16 bytes a value, and in the other half
    /// of each slot a factor of the PolyBLEP triangle's kernel (see
    /// keptTriangleKernel()).
    template <class Unused>
    struct TriangleSlots<true, Unused>
    {
        alignas(16) double last = 0.0;     ///< y[n-1], the integrator's output.
        double keptAfter = 0.0;            ///< TriangleKept::after.
        alignas(16) double before = 0.0;   ///< y[n-2].
        double keptBefore = 0.0;           ///< TriangleKept::before.
        alignas(16) double carry = 0.0;    ///< inc[n-1] x[n-1].
        double keptK0 = 0.0;               ///< TriangleKept::k0.
        alignas(16) double leak = 1.0;     ///< a[n-1].
        double keptPer = 0.0;              ///< TriangleKept::per.
    };

    /**
     * @brief The triangle's leaky integrator, y[n] = a[n] y[n-1] + inc[n] x[n]
     *        with a = 1 - inc, taken from the value two samples back:
     *        y[n] = (a[n] a[n-1]) y[n-2] + (a[n] (inc[n-1] x[n-1]) + inc[n] x[n]).
     *
     * The same recursion, two of them interleaved: a sample no longer waits
     * for the one before it, only for the one before that, so the chain of
     * products a run of samples is bound by is half as long. Under a pitch
     * that moves, the decay is the product of the two samples' own, as the
     * one-sample recursion has it.
     *
     * Every product but the decay's is rounded on its own before the sums,
     * so the only one a compiler can fuse with an addition is that one: the
     * same in getNextSample() and in processBlock(), which therefore agree
     * bit for bit on targets with a fused multiply-add too. (Left to itself
     * a compiler fuses whichever product it meets first, and that changes
     * with the code around the expression.)
     *
     * Two layouts of the same state. In the object (TriangleState) every
     * value has 16 bytes of its own: getNextSample() stores them every
     * sample, and a compiler that pairs two adjacent stores into one 16-byte
     * store leaves the next sample loading half of it, which processors
     * forward from the store late; on GCC the triangle's sample cost an
     * eighth more that way. A block's loop works on a compact copy
     * (TriangleRun) that stays in registers. The other half of each of the
     * object's slots keeps a factor of the PolyBLEP triangle's kernel (see
     * keptTriangleKernel()): read by a sample next to an edge, written by
     * the first of them after the pitch has changed, and so never paired
     * with the integrator's stores.
     */
    template <bool Apart>
    struct TriangleStateOf : TriangleSlots<Apart>
    {
        TriangleStateOf() = default;
        template <bool Other>
        explicit TriangleStateOf(const TriangleStateOf<Other>& s) noexcept
        {
            take(s);
        }

        /** @brief The integrator's values of @p s; whatever else this one
         *         keeps stays as it is. */
        template <bool Other>
        DSPARK_OSC_INLINE void take(const TriangleStateOf<Other>& s) noexcept
        {
            this->last = s.last;
            this->before = s.before;
            this->carry = s.carry;
            this->leak = s.leak;
        }

        /** @brief The next output for the increment @p inc, its leak @p leakNow
         *         (1 - inc) and the drive @p x. */
        [[nodiscard]] DSPARK_OSC_INLINE double step(double inc, double leakNow, double x) noexcept
        {
            double decay = leakNow * this->leak;
            DSPARK_OSC_ROUNDED(decay);
            return steady(inc, leakNow, decay, x);
        }

        /** @brief The one-sample recursion itself, y[n] = a[n] y[n-1] +
         *         inc[n] x[n] (see kTriangleSingleInc). It keeps `last` only:
         *         the setter that brings the increment back to two chains
         *         calls align(). */
        [[nodiscard]] DSPARK_OSC_INLINE double single(double inc, double leakNow, double x) noexcept
        {
            double drive = inc * x;
            DSPARK_OSC_ROUNDED(drive);
            const double out = leakNow * this->last + drive;
            this->last = out;
            return out;
        }

        /** @brief step() where the leak has not changed since the sample
         *         before: @p decay is leakNow * leakNow, rounded on its own. */
        [[nodiscard]] DSPARK_OSC_INLINE double steady(double inc, double leakNow, double decay, double x) noexcept
        {
            double drive = inc * x;
            DSPARK_OSC_ROUNDED(drive);
            double carried = leakNow * this->carry;
            DSPARK_OSC_ROUNDED(carried);
            const double fresh = carried + drive;
            const double out = decay * this->before + fresh;
            this->before = this->last;
            this->last = out;
            this->carry = drive;
            this->leak = leakNow;
            return out;
        }

        /** @brief Makes the next step() continue `last` as the one-sample
         *         recursion would, after `last` was set from elsewhere. */
        void align(double inc) noexcept
        {
            this->leak = 1.0 - inc;
            this->carry = 0.0;
            this->before = this->last / this->leak;
        }
    };
    using TriangleState = TriangleStateOf<true>;
    using TriangleRun = TriangleStateOf<false>;

    /// Increments above which the PolyBLEP triangle's integrator runs the
    /// one-sample recursion (TriangleStateOf::single()) rather than the one
    /// taken two samples back. There most samples are next to an edge, and
    /// getNextSample() with two chains, storing four values a sample rather
    /// than one, cost more (a fifth on Neoverse N2, a sixth above an eighth
    /// of a cycle on Intel Ice Lake). Both paths choose by the increment
    /// alone, so getNextSample() and processBlock() agree bit for bit; a
    /// setter that brings the increment from above it to below it aligns the
    /// state (see crossTriangleSingle()). On the correction table two chains
    /// pay at every pitch.
    static constexpr double kTriangleSingleInc = 1.0 / 32.0;

    /** @brief Whether the triangle runs single() at the increment @p inc
     *         under the correction @p mode. */
    [[nodiscard]] static bool triangleSingle(double inc, AntiAliasing mode) noexcept
    {
        return mode == AntiAliasing::PolyBLEP && inc > kTriangleSingleInc;
    }

    /** @brief After a change of the increment (from @p held) or of the
     *         correction (from @p heldMode): the triangle's state ready for
     *         two chains when it has just left single(). */
    void crossTriangleSingle(double held, AntiAliasing heldMode) noexcept
    {
        if (triangleSingle(held, heldMode) && !triangleSingle(phaseInc_, antiAliasing_)) tri_.align(phaseInc_);
    }

    /**
     * @brief out[k] for k in [@p from, @p to): the triangle's integrator over
     *        the drives @p x (k), normalized by @p norm, on two chains, or on
     *        one when @p single.
     */
    template <class Drive>
    static DSPARK_OSC_INLINE void triangleRun(TriangleRun& tri, T* out, int from, int to, double inc, T norm,
                                             bool single, const Drive& x) noexcept
    {
        if (from >= to) return;
        const double leak = 1.0 - inc;
        if (single)
        {
            for (int k = from; k < to; ++k)
                out[k] = static_cast<T>(tri.single(inc, leak, x(k))) * norm;
            return;
        }
        out[from] = static_cast<T>(tri.step(inc, leak, x(from))) * norm;
        double decay = leak * leak;
        DSPARK_OSC_ROUNDED(decay);
        // Two samples a turn, one of each chain: the values the chains hand
        // on then stay where they are, where a turn of one sample moves
        // both of them to other registers on the way (a move each, and two
        // on the chain's path, which a processor without move elimination
        // pays in latency).
        int k = from + 1;
        for (; k + 1 < to; k += 2)
        {
            out[k] = static_cast<T>(tri.steady(inc, leak, decay, x(k))) * norm;
            out[k + 1] = static_cast<T>(tri.steady(inc, leak, decay, x(k + 1))) * norm;
        }
        if (k < to) out[k] = static_cast<T>(tri.steady(inc, leak, decay, x(k))) * norm;
    }

    /** @brief processBlock() for the sine: what @p n calls of getNextSample()
     *         return, the phase kept in a register from one to the next. */
    DSPARK_NOINLINE void renderSine(T* out, size_t n) noexcept
    {
        Phase ph = phase_;
        const Phase inc = phaseInc_;
        size_t i = 0;
#if defined(DSPARK_OSC_NEON_LIMITS)
        for (; i + 1 < n; i += 2)
        {
            const Phase first = ph;
            ph += inc;
            if (ph >= 1.0) [[unlikely]] ph -= 1.0;
            const auto pair = vsetq_lane_f64(ph, vdupq_n_f64(first), 1);
            ph += inc;
            if (ph >= 1.0) [[unlikely]] ph -= 1.0;
            detail::writeSinePair(out + i, pair);
        }
#endif
        for (; i < n; ++i)
        {
            const Phase now = ph;
            Phase next = ph + inc;
            if (next >= 1.0) [[unlikely]] next -= 1.0;
            ph = next;
            out[i] = static_cast<T>(detail::sineOfTurn(now));
        }
        phase_ = ph;
    }

    /**
     * @brief Rounds a phase or an increment in [0, 1] to the phase grid.
     *
     * The grid is 2^-52 of a cycle, the spacing of the doubles in [1, 2).
     * Every multiple of it below 2 is a double, so with the phase and its
     * increment on the grid each `phase += increment` and each wrap is
     * exact: the accumulator carries no rounding error at all, and the phase
     * n samples ahead is exactly `phase + n * increment` while it stays
     * below the wrap. processBlock() relies on that to write a stretch in
     * closed form and still match getNextSample() bit for bit. The grid is
     * 1.1e-11 Hz wide at 48 kHz.
     */
    [[nodiscard]] static Phase toGrid(Phase x) noexcept
    {
        return static_cast<Phase>(static_cast<std::int64_t>(x * kGridUnits + 0.5)) * (1.0 / kGridUnits);
    }

    /// The phase grid: units to the cycle, and one unit (see toGrid()).
    static constexpr Phase kGridUnits = 4503599627370496.0;   // 2^52
    static constexpr std::uint64_t kCycleUnits = std::uint64_t(1) << 52;
    /// polyBlep()'s least increment in units of the grid: an increment below
    /// it has no residual (see polyLoopUnits()).
    static constexpr double kLeastUnits = 1e-10 * kGridUnits;
    /// The same as a count of units: d < kLeastWhole exactly where the double
    /// of d (exact below 2^53) is below kLeastUnits, with no conversion.
    static constexpr std::uint64_t kLeastWhole =
        static_cast<std::uint64_t>(kLeastUnits)
        + ((static_cast<double>(static_cast<std::uint64_t>(kLeastUnits)) < kLeastUnits) ? 1 : 0);
    /// The least product of a frequency and the scale (the reciprocal of the
    /// sample rate times 2^52) whose increment has polyBlep()'s residuals:
    /// its units, the product plus one half truncated, reach kLeastUnits.
    static constexpr double kLeastProduct = static_cast<double>(static_cast<std::uint64_t>(kLeastUnits) + 1) - 0.5;
    /// processBlock() with frequencies works out the increments of this many
    /// samples at a time where it writes them by the per-sample formula (see
    /// renderMovingPoly()).
    static constexpr size_t kMovingPiece = 64;
    /// The most samples the vector kernels of processBlock() with frequencies
    /// take in one call, and the samples it takes one by one where they stop
    /// at a frequency they cannot take (see detail::movingBlepRun()).
    static constexpr size_t kMovingSpan = size_t(1) << 20;
    static constexpr size_t kMovingRun = 256;
    /// The least increment in units from which those kernels take the
    /// per-sample formula on every register: an eighth of a cycle for the
    /// saw, a sixteenth for the pulse (two edges a cycle), where most
    /// registers hold a sample next to an edge.
    static constexpr std::uint64_t kMovingDenseSaw = kCycleUnits / 8;
    static constexpr std::uint64_t kMovingDensePulse = kCycleUnits / 16;
    /// The increment from which movingTakesBlocks() takes the vector kernels
    /// on Apple's cores, and the inverse of the one from which it takes them
    /// there for a pulse whose edges lie apart and up to which SSE2 leaves a
    /// pulse whose edges meet to the per-sample formula (a seventh: compared
    /// as a product with 7, a constant one instruction loads).
    static constexpr double kMovingBlocksInc = 0.25;
    static constexpr double kMovingBlocksPulseSteps = 7.0;
    /// Where the per-sample formula carrying the residual (movingPolyCarry())
    /// costs less than the vector kernels (see movingTakesBlocks()). With
    /// four doubles to a register: blocks of up to kMovingShortBlock samples
    /// with increments from kMovingShortLow up to kMovingShortSaw (the saw)
    /// or kMovingShortPulse (the pulse; on MSVC up to kMovingShortWide from
    /// none). With two: every block but the saw's longer than
    /// kMovingShortBlock below kMovingPairSaw and the pulse's below
    /// kMovingPairPulse.
    static constexpr size_t kMovingShortBlock = 16;
    static constexpr double kMovingShortLow = 1.0 / 32.0;
    static constexpr double kMovingShortSaw = 0.125;
    static constexpr double kMovingShortPulse = 0.1;
    static constexpr double kMovingShortWide = 0.2;
    static constexpr double kMovingPairSaw = 0.1;
    static constexpr double kMovingPairPulse = 0.04;
    /// The increment in units up to which renderMovingPolySteps() writes the
    /// saw on Apple's cores by movingPolyCarry() (see movingCarries()).
    static constexpr std::uint64_t kMovingCarrySaw = kCycleUnits / 5;
    /// The largest increment in units from which the per-sample formula on
    /// the units goes without a branch per sample (movingPolyList()): an
    /// edge every 32 samples.
    static constexpr std::uint64_t kMovingListUnits = kCycleUnits / 32;

    /**
     * @brief How many of the next samples (at most @p cap) advance without
     *        reaching @p limit, on phases in units of the phase grid: the
     *        count of j >= 0 with u + (j + 1) * du < limit.
     *
     * Integer sums, exact as the doubles are; @p perUnit is 1 / du (the
     * reciprocal of the increment the caller keeps), for the estimate that
     * those sums then settle.
     */
    [[nodiscard]] static size_t quietUnits(std::uint64_t u, std::uint64_t du, Phase perUnit, std::uint64_t limit,
                                           size_t cap) noexcept
    {
        const auto reaches = [u, du, limit](size_t k) noexcept { return !(u + static_cast<std::uint64_t>(k) * du < limit); };
        if (cap == 0) return 0;
        if (!reaches(cap)) return cap;   // the usual case of a short stretch: all of it fits
        if (reaches(1)) return 0;
        const Phase estimate = static_cast<Phase>(static_cast<std::int64_t>(limit - u)) * perUnit;
        size_t k = estimate >= static_cast<Phase>(cap) ? cap : static_cast<size_t>(estimate);
        if (k < 1) k = 1;
        while (k > 1 && reaches(k)) --k;
        while (k < cap && !reaches(k + 1)) ++k;
        return k;
    }

    /// Discontinuities renderOverStore() takes in one stretch, and the
    /// corrections it works out before it adds them.
    static constexpr int kQueueLen = 16;
    /// Which way processBlock() writes a block (blockPath_): the table
    /// minBLEP's, the PolyBLEP's, or the others (the sine, hard sync)
    /// or as the sum of harmonics.
    static constexpr std::uint8_t kPathTable = 0;
    static constexpr std::uint8_t kPathPoly = 1;
    static constexpr std::uint8_t kPathOther = 2;
    /// Which way getNextSample() takes (samplePath_): the table's code for
    /// the waveform w at kSampleTable + w, the PolyBLEP's or the sine's at
    /// kSamplePlain + w, nextSpecialSample() at kSampleSpecial (w the
    /// Waveform's value).
    static constexpr std::uint8_t kSampleTable = 0;
    static constexpr std::uint8_t kSamplePlain = 4;
    static constexpr std::uint8_t kSampleSpecial = 8;
    /// syncPath_ holds kSyncOnBit while hard sync runs (syncOn_) and
    /// kSyncPolyBit while setSyncAntiAliasing() selects PolyBLEP: one byte,
    /// in the padding after lateAt_, so that every other member keeps its
    /// place. nextSyncSample() compares it with kSyncPathTable, hard sync
    /// with the table, alone.
    static constexpr std::uint8_t kSyncOnBit = 1;
    static constexpr std::uint8_t kSyncPolyBit = 2;
    static constexpr std::uint8_t kSyncPathTable = kSyncOnBit;

    /** @brief setSyncAntiAliasing() selects PolyBLEP (see syncPath_). */
    [[nodiscard]] bool syncPoly() const noexcept { return (syncPath_ & kSyncPolyBit) != 0; }

    /** @brief syncPath_ after a change of syncOn_ (see updateSync() and
     *         endSpecial(), its only writers). */
    void refreshSyncPath() noexcept
    {
        syncPath_ = static_cast<std::uint8_t>((syncPath_ & kSyncPolyBit) | (syncOn_ ? kSyncOnBit : 0));
    }

    /** @brief blockPath_, samplePath_, polyLimit_ and polySpan_ for the
     *         settings as they are (and the kernel set in use): after every
     *         change of the waveform, the correction or special_. */
    void refreshBlockPath() noexcept
    {
        // A step held for the next sample (see holdStep()) only stands for a
        // PolyBLEP waveform played by itself; while it does, the samples and
        // the blocks go the special way, which takes that sample first.
        const bool poly = antiAliasing_ == AntiAliasing::PolyBLEP && waveform_ != Waveform::Sine;
        if (!poly || syncOn_ || harmonic_) stepPending_ = false;
        const bool plain = !(syncOn_ || harmonic_ || stepPending_);
        stepWatch_ = poly && plain;
        // The linear triangle's samples and blocks have paths of their own,
        // which the special way reaches (see nextSpecialSample()).
        special_ = !plain || lineOn();
        if (special_ || waveform_ == Waveform::Sine) blockPath_ = kPathOther;
        else blockPath_ = (antiAliasing_ == AntiAliasing::MinBLEP) ? kPathTable : kPathPoly;
        // polyLimit_ and polySpan_: below them processBlock() writes a
        // PolyBLEP block itself (see kPolyBounds).
        const int way = (waveform_ == Waveform::Saw) ? 0 : (waveform_ == Waveform::Square) ? 1 : 2;
        const PolyBounds& bounds = kPolyBounds[detail::plainBlepWide() ? 1 : 0][way];
        polyLimit_ = bounds.own;
        polySpan_ = bounds.ownSpan;
        static_assert(static_cast<int>(Waveform::Sine) == 0 && static_cast<int>(Waveform::Triangle) == 3,
                      "samplePath_ counts on the order of the waveforms");
        const auto w = static_cast<std::uint8_t>(waveform_);
        if (special_) samplePath_ = kSampleSpecial;
        else if (antiAliasing_ == AntiAliasing::MinBLEP && waveform_ != Waveform::Sine)
            samplePath_ = static_cast<std::uint8_t>(kSampleTable + w);
        else samplePath_ = static_cast<std::uint8_t>(kSamplePlain + w);
    }

    /// Samples to a run between a pulse's discontinuities from which it is
    /// written as a level, run by run (see renderOverStore()): with the wide
    /// kernels, and with the narrow ones, whose phase lanes take two samples
    /// to a register and cost twice as much a sample.
    static constexpr int kLevelRun = 32;
    static constexpr int kLevelRunNarrow = 16;

    /**
     * @brief processBlock() for the table-minBLEP Saw, Square and Triangle.
     *
     * Three kinds of stretch alternate. With no correction pending the
     * samples up to the next discontinuity, and the sample whose interval
     * holds it, are a closed form of the phase (a ramp, a level, the
     * integrator over a level): written here. With corrections pending and
     * no discontinuity before they or the block end, the same closed form
     * plus each sample's slot of the store. Otherwise the stretch finds its
     * discontinuities and adds their corrections first (renderOverStore()).
     * That pays where a stretch holds several discontinuities. Where it
     * holds one, the samples before it are read over the store and the
     * sample whose interval holds it is the per-sample path's, corrections
     * and all: the least there is to do around a single discontinuity. The
     * triangle's integrator then runs on across the discontinuities of the
     * stretch, its level changing at each, without its state going back to
     * the object in between.
     *
     * The phase is carried through the block as an integer, in units of the
     * phase grid: the same values as the doubles of the per-sample path,
     * which the grid makes exact, with sums that wrap by a mask. It stays in
     * units from one block to the next too (blockUnits_), so that a run of
     * short blocks does not chain two conversions per block.
     */
    /**
     * @brief processBlock() on the table for a block whose samples all end
     *        before the next discontinuity, the commonest block at every
     *        pitch: written with one call of a kernel, the ramp, the level or
     *        the integrator in closed form, over the pending corrections
     *        when there are some. False, with nothing written, for any other
     *        block (renderMinBlepBlock() takes it).
     *
     * What renderMinBlepBlock() does for such a block, without its frame:
     * a call of that function cost some 11 ns before its first sample (8 to
     * 15 on the processors measured), most of a short block's time. In line
     * in renderTableBlock(), a call of its own (in processBlock() it made
     * every other way's block dearer: PolyBLEP blocks of 16 at low pitches 9
     * to 20 %), and tried only where a block is more likely than not to hold
     * no discontinuity (quietReach_): at higher pitches the test that fails
     * cost blocks with one 4 to 6 %.
     */
    DSPARK_OSC_INLINE bool quietTableBlock(T* out, size_t n) noexcept
    {
        // The phase as the last block left it, the increment the lanes were
        // made for, and a block short enough for its sums.
        if (phase_ != blockPhase_ || perCycleInc_ != phaseInc_ || n > kQuietCap) [[unlikely]]
            return false;
        const std::uint64_t u = blockUnits_, du = laneSteps_[1];
        const std::uint64_t span = static_cast<std::uint64_t>(n) * du;
        if (span >= quietReach_) return false;
        const std::uint64_t end = u + span;
        const bool high = u < edgeUnits_;
        if (!(end < (high ? edgeUnits_ : kCycleUnits))) return false;
        if (corrEnd_ == 0)
        {
            writeSettled(out, n, phase_, phaseInc_);
        }
        else
        {
            const int head = corrHead_;
            const int m = static_cast<int>(n);
            if (head + m > std::min(corrEnd_, kCorrHeadEnd)) return false;
            writeOverStore(out, corrBase() + head, m, u, du, high, 0);
            advanceCorrections(m);
        }
        blockUnits_ = end;
        blockPhase_ = phaseOf(end);
        phase_ = blockPhase_;
        return true;
    }

    /** @brief processBlock() on the table: the short way for a block with
     *         no discontinuity in it (quietTableBlock()), renderMinBlepBlock()
     *         for any other. */
    DSPARK_NOINLINE void renderTableBlock(T* out, size_t n) noexcept
    {
        if (!quietTableBlock(out, n)) renderMinBlepBlock(out, n);
    }

    void renderMinBlepBlock(T* out, size_t n) noexcept
    {
        constexpr int kGroup = detail::kBlepGroup<T>;
        const Phase inc = phaseInc_;
        const std::uint64_t du = unitsOf(inc);
        const std::uint64_t edgeUnits = edgeUnits_;
        std::uint64_t u = blockUnits_;
        if (phase_ != blockPhase_) [[unlikely]] u = unitsAfterSamples();
        // Whether this block has written to the store: what it then reads
        // from it, it reads in the store's own groups.
        bool written = false;
        size_t i = 0;
        while (i < n)
        {
            const std::uint64_t limit = (u < edgeUnits) ? edgeUnits : kCycleUnits;
            if (corrEnd_ != 0)
            {
                const int head = corrHead_;
                const size_t span = std::min(n - i, static_cast<size_t>(std::min(corrEnd_, kCorrHeadEnd) - head));
                if (u + static_cast<std::uint64_t>(span) * du < limit) [[likely]]
                {
                    // No discontinuity in these samples' intervals.
                    writeOverStore(out + i, corrBase() + head, static_cast<int>(span), u, du, u < edgeUnits,
                                   written ? head & (kGroup - 1) : 0);
                    u += static_cast<std::uint64_t>(span) * du;
                    i += span;
                    advanceCorrections(static_cast<int>(span));
                    continue;
                }
                // What is read here was written by this block or it was not.
                const int lead = written ? head & (kGroup - 1) : 0;
                written = true;
                // The samples before the discontinuity, the phase after its
                // sample, and whether the stretch holds another one.
                const size_t before = quietUnits(u, du, samplesPerCycle() * (1.0 / kGridUnits), limit, span);
                const std::uint64_t reached = u + static_cast<std::uint64_t>(before + 1) * du;
                const std::uint64_t past = (reached >= kCycleUnits) ? reached - kCycleUnits : reached;
                const std::uint64_t pastLimit = (past < edgeUnits) ? edgeUnits : kCycleUnits;
                const bool single = past + static_cast<std::uint64_t>(span - before - 1) * du < pastLimit;
                if (single)
                {
                    if (before != 0)
                    {
                        writeOverStore(out + i, corrBase() + head, static_cast<int>(before), u, du, u < edgeUnits, lead);
                        u += static_cast<std::uint64_t>(before) * du;
                        i += before;
                        advanceCorrections(static_cast<int>(before));
                    }
                    phase_ = phaseOf(u);
                    out[i++] = nextMinBlepSample();
                    u = unitsOf(phase_);
                    if (harmonic_) [[unlikely]]
                    {
                        renderHarmonic(out + i, n - i);
                        return;
                    }
                    continue;
                }
                const OverStore over = renderOverStore(out + i, n - i, u, du, edgeUnits);
                i += over.written;
                u = over.phaseUnits;
                if (over.steady) [[unlikely]]
                {
                    goHarmonic(out + i, n - i, u);
                    return;
                }
                continue;
            }
            // Nothing pending: the closed form, up to and including the
            // sample whose interval holds the next discontinuity (its own
            // value has no correction yet).
            const size_t room = std::min(n - i, kQuietCap);
            size_t q = room;
            if (!(u + static_cast<std::uint64_t>(room) * du < limit))
                q = quietUnits(u, du, samplesPerCycle() * (1.0 / kGridUnits), limit, room);
            const bool crosses = q < room;
            const size_t count = q + (crosses ? 1 : 0);
            writeSettled(out + i, count, phaseOf(u), inc);
            i += count;
            u += static_cast<std::uint64_t>(q) * du;
            if (crosses)
            {
                const std::uint64_t next = u + du;
                queueCrossings(phaseOf(u), phaseOf(next));
                written = true;
                u = (next >= kCycleUnits) ? next - kCycleUnits : next;
                if (steadyAfterCrossing()) [[unlikely]]
                {
                    goHarmonic(out + i, n - i, u);
                    return;
                }
            }
        }
        blockUnits_ = u;
        blockPhase_ = phaseOf(u);
        phase_ = blockPhase_;
    }

    /**
     * @brief @p n samples with corrections pending and no discontinuity in
     *        their intervals: the waveform from the phase @p u on (@p high:
     *        before the falling edge), each sample plus its slot of the
     *        store. @p lead as in detail::sawOverBlepStore().
     */
    void writeOverStore(T* out, const T* slots, int n, std::uint64_t u, std::uint64_t du, bool high, int lead) noexcept
    {
        switch (waveform_)
        {
            case Waveform::Saw:
                (void) samplesPerCycle();   // brings laneSteps_ up to date
                detail::sawOverBlepStore(out, slots, n, u, du, laneSteps_.data(), sawDelay_, lead);
                break;
            case Waveform::Square:
                detail::levelOverBlepStore(out, slots, n, high ? T(1) : T(-1), pulseDc_, lead);
                break;
            case Waveform::Triangle:
            {
                if (n <= 0) break;
                TriangleRun tri(tri_);
                const T level = high ? T(1) : T(-1);
                triangleRun(tri, out, 0, n, phaseInc_, triNorm_, false,
                            [level, slots](int k) noexcept { return static_cast<double>(level + slots[k]); });
                tri_.take(tri);
                break;
            }
            case Waveform::Sine:
                break;   // processBlock() renders the sine in renderSine()
        }
    }

    /**
     * @brief One stretch of processBlock() over the correction store: at
     *        most @p room samples from the phase @p phaseUnits (in units of
     *        the grid), as far as the store reaches before it has to be brought
     *        back to its start, and no further than the pending corrections
     *        unless a discontinuity extends them.
     *
     * First every discontinuity inside the stretch is found from the phase
     * and its correction prepared, in time order; then the corrections are
     * added, exactly where getNextSample() adds them when it reaches those
     * samples; then the samples are written, each the waveform plus its slot
     * of the store. A correction only reaches the slots after its own
     * sample, so adding them ahead changes no value, and the output is
     * getNextSample()'s bit for bit.
     *
     * What decides the cost of a discontinuity is not the work but what
     * waits for what. The next one is looked for around the count of samples
     * the last one of its kind took, with three sums, instead of through a
     * quotient. The corrections are prepared first (their weights take a
     * chain of operations) and added afterwards, so that no addition waits
     * behind the weights of its own correction. And the samples are written
     * in whole groups: the saw from phases stepped as integers, the pulse as
     * a level from one discontinuity to the next.
     *
     * Its result is returned by value, so that the caller takes the address
     * of none of its locals: the phase stays in a register across the call,
     * and no stack guard is checked at every block.
     *
     * @return Samples written (at least one), the phase after them in units
     *         of the grid, and whether the stretch ended at the sample after
     *         which the waveform goes on as a sum of harmonics (see
     *         steadyAfterCrossing()).
     */
    struct OverStore
    {
        size_t written;
        std::uint64_t phaseUnits;
        bool steady;
    };
    [[nodiscard]] DSPARK_NOINLINE OverStore renderOverStore(T* out, size_t room, std::uint64_t phaseUnits,
                                                            std::uint64_t du, std::uint64_t edgeUnits) noexcept
    {
        bool steady = false;
        using Table = MinBlepTable<T>;
        constexpr int kGroup = detail::kBlepGroup<T>;
        const Phase perCycle = samplesPerCycle();   // brings laneSteps_ up to date too
        const Phase perUnit = perCycle * (1.0 / kGridUnits);
        const std::uint64_t u = phaseUnits;
        const bool saw = waveform_ == Waveform::Saw;
        // The triangle integrates its discontinuities: their corrections add
        // up to their totals exactly, as the per-sample path adds them.
        const bool exact = waveform_ == Waveform::Triangle;
        // Nothing to count towards a steady waveform while this pitch and
        // width cannot be one (see steadyAfterCrossing()).
        const bool counted = !(phaseInc_ == steadyInc_ && pulseWidth_ == steadyWidth_ && steadyNeed_ == kNeverSteady);
        // The phase a discontinuity is next met at: the wrap for the saw,
        // the falling edge and then the wrap for the pulse and the triangle.
        const auto limitFrom = [edgeUnits](std::uint64_t at) noexcept {
            return at < edgeUnits ? edgeUnits : kCycleUnits;
        };

        // The corrections of the stretch, prepared as they are found, and
        // where the waveform changes: the first sample after each
        // discontinuity's and the phase there.
        struct Queued
        {
            typename Table::Step step;
            int slot;
        };
        Queued queue[kQueueLen];
        int cut[kQueueLen];
        std::uint64_t cutUnits[kQueueLen];
        int queued = 0, cuts = 0;
        const Table& table = Table::instance();
        T* const store = corrBase();

        const int head = corrHead_;
        const int reach = static_cast<int>(std::min<size_t>(room, static_cast<size_t>(kCorrHeadEnd - head)));
        int m = std::min(reach, corrEnd_ - head);
        std::uint64_t at = u;
        int j = 0;
        // Advances the last discontinuity of each kind took (falling edge,
        // wrap), 0 before the first: the next one of that kind takes one
        // less, as many or one more.
        std::uint64_t taken[2] = { 0, 0 };
        // The phase one sample past a discontinuity whose corrections have
        // to wait for the stretch to end (0: none).
        std::uint64_t startsAfter = 0;
        while (j < m)
        {
            const std::uint64_t limit = limitFrom(at);
            const int kind = (limit == kCycleUnits) ? 1 : 0;
            std::uint64_t advances;   // the one that reaches the limit, counted from 1
            const std::uint64_t guess = taken[kind];
            const std::uint64_t t0 = at + (guess - 1) * du, t1 = t0 + du, t2 = t1 + du;
            if (guess != 0 && t2 >= limit && (guess == 1 || t0 - du < limit)) [[likely]]
                advances = guess - 1 + (t0 < limit ? 1 : 0) + (t1 < limit ? 1 : 0);
            else
                advances = static_cast<std::uint64_t>(quietUnits(at, du, perUnit, limit, static_cast<size_t>(m - j))) + 1;
            const std::uint64_t e = static_cast<std::uint64_t>(j) + advances - 1;
            if (e >= static_cast<std::uint64_t>(m)) break;
            taken[kind] = advances;
            // The sample e holds a discontinuity in its interval: its
            // corrections start at the next sample's slot.
            const std::uint64_t next = at + advances * du;
            at = (next >= kCycleUnits) ? next - kCycleUnits : next;
            j = static_cast<int>(e) + 1;
            if (cuts == 0 && j == corrEnd_ - head)
            {
                // It is also the last sample with a correction pending: the
                // store is empty once it is out, and its own corrections
                // start a new one (after the stretch).
                startsAfter = next;
                break;
            }
            const int slot = head + j;
            T jumps[3] = {};
            Phase fracs[3] = {};
            int found = 1;
            if (saw)
            {
                // One fall, at the wrap: the time from it to the next sample
                // is the phase past the cycle over the increment, here from
                // the units (the same double as crossings() works out: the
                // grid's scale is a power of two).
                jumps[0] = T(-2);
                fracs[0] = static_cast<Phase>(static_cast<std::int64_t>(next - kCycleUnits)) * perUnit;
            }
            else
            {
                found = crossings(phaseOf(next - du), phaseOf(next), perCycle, jumps, fracs);
            }
            for (int c = 0; c < found; ++c)
            {
                if (!(fracs[c] < 1.0)) [[unlikely]]
                {
                    // On the next sample itself, to the last bit: added as
                    // scheduleMinBlepAt() adds it, after those before it.
                    for (int k = 0; k < queued; ++k)
                        Table::addPrepared(queue[k].step, store, queue[k].slot);
                    queued = 0;
                    table.addStepAt(store, slot, jumps[c], fracs[c], exact);
                    continue;
                }
                queue[queued].step = table.prepareStep(jumps[c], fracs[c], exact);
                queue[queued].slot = slot;
                ++queued;
            }
            corrEnd_ = slot + kCorrLen;
            cut[cuts] = j;
            cutUnits[cuts] = at;
            ++cuts;
            m = reach;
            // The stretch ends here when the waveform is steady from the
            // next sample on, and when there is no room left for the next
            // interval's corrections (it holds up to three).
            if (counted) steady = steadyAfterCrossing();
            if (steady || queued > kQueueLen - 3 || cuts == kQueueLen)
            {
                m = j;
                break;
            }
        }
        for (int k = 0; k < queued; ++k)
            Table::addPrepared(queue[k].step, store, queue[k].slot);

        // Corrections just added are read back in the store's own groups.
        const T* const slots = store + head;
        const bool added = cuts != 0;
        switch (waveform_)
        {
            case Waveform::Saw:
                detail::sawOverBlepStore(out, slots, m, u, du, laneSteps_.data(), sawDelay_,
                                         added ? head & (kGroup - 1) : 0);
                break;
            case Waveform::Square:
            {
                // Short runs between discontinuities: one pass, the level of
                // every sample from its phase. Long ones: a level from one
                // discontinuity to the next, which costs less per sample and
                // more per run.
                if (m < (detail::blepKernelsWide() ? kLevelRun : kLevelRunNarrow) * (cuts + 1))
                {
                    detail::pulseOverBlepStore(out, slots, m, u, du, laneSteps_.data(), edgeUnits, pulseDc_,
                                               added ? head & (kGroup - 1) : 0);
                    break;
                }
                std::uint64_t from = u;
                int begun = 0;
                for (int c = 0; c <= cuts; ++c)
                {
                    const int to = (c < cuts) ? cut[c] : m;
                    if (to > begun)
                    {
                        detail::levelOverBlepStore(out + begun, slots + begun, to - begun, from < edgeUnits ? T(1) : T(-1),
                                                   pulseDc_, added ? (head + begun) & (kGroup - 1) : 0);
                        begun = to;
                    }
                    if (c < cuts) from = cutUnits[c];
                }
                break;
            }
            case Waveform::Triangle:
            {
                // The integrator across the whole stretch: each run between
                // discontinuities at its level, plus each sample's slot.
                TriangleRun tri(tri_);
                std::uint64_t from = u;
                int begun = 0;
                for (int c = 0; c <= cuts; ++c)
                {
                    const int to = (c < cuts) ? cut[c] : m;
                    const T level = from < edgeUnits ? T(1) : T(-1);
                    triangleRun(tri, out, begun, to, phaseInc_, triNorm_, false,
                                [level, slots](int k) noexcept { return static_cast<double>(level + slots[k]); });
                    if (to > begun) begun = to;
                    if (c < cuts) from = cutUnits[c];
                }
                tri_.take(tri);
                break;
            }
            case Waveform::Sine:
                break;   // processBlock() renders the sine in renderSine()
        }
        advanceCorrections(m);
        if (startsAfter != 0)
        {
            queueCrossings(phaseOf(startsAfter - du), phaseOf(startsAfter));
            steady = steadyAfterCrossing();
        }
        return { static_cast<size_t>(m), at + static_cast<std::uint64_t>(m - j) * du, steady };
    }

    /** @brief The rest of a block from the sample where the waveform became
     *         steady: as a sum of harmonics. */
    DSPARK_NOINLINE void goHarmonic(T* out, size_t n, std::uint64_t phaseUnits) noexcept
    {
        phase_ = phaseOf(phaseUnits);
        enterHarmonic();
        renderHarmonic(out, n);
    }

    /** @brief edgeUnits_ for the waveform and the width as set: where a
     *         block on the table meets its next discontinuity from the start
     *         of the cycle. */
    void refreshEdgeUnits() noexcept
    {
        edgeUnits_ = (waveform_ != Waveform::Saw) ? fallingEdgeUnits() : kCycleUnits;
        // Half the phase from one discontinuity to the next on average: the
        // span of a block that more likely than not holds none.
        quietReach_ = (waveform_ != Waveform::Saw) ? kCycleUnits / 4 : kCycleUnits / 2;
    }

    /** @brief The falling edge in units of the phase grid, rounded up: a
     *         phase on the grid is below the edge exactly when its units are
     *         below these. */
    [[nodiscard]] std::uint64_t fallingEdgeUnits() const noexcept
    {
        const Phase edge = fallingEdge();
        std::uint64_t units = unitsOf(edge);
        if (phaseOf(units) < edge) ++units;
        return units;
    }

    /** @brief A phase or an increment on the grid below 1, in units of it,
     *         with no conversion: the significand of 1 + x, which holds it
     *         exactly (an addition and a move where unitsOf() takes a product
     *         and a conversion, on the way into a block). */
    [[nodiscard]] static std::uint64_t unitsOnGrid(Phase x) noexcept
    {
        return std::bit_cast<std::uint64_t>(1.0 + x) - std::bit_cast<std::uint64_t>(1.0);
    }

    /** @brief The increment in units for a block: as the last block took
     *         it, unless a setter has changed it since (a setter that sets
     *         the pitch it had leaves the block nothing to wait for). */
    [[nodiscard]] DSPARK_OSC_INLINE std::uint64_t blockIncUnits() noexcept
    {
        if (phaseInc_ != blockInc_) [[unlikely]]
        {
            blockInc_ = phaseInc_;
            blockIncUnits_ = unitsOnGrid(phaseInc_);
        }
        return blockIncUnits_;
    }

    /** @brief A phase or an increment on the grid, in units of it. */
    [[nodiscard]] static std::uint64_t unitsOf(Phase x) noexcept
    {
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(x * kGridUnits));
    }

    /** @brief The phase of a count of grid units below two cycles: exact. */
    [[nodiscard]] static Phase phaseOf(std::uint64_t units) noexcept
    {
        return static_cast<Phase>(static_cast<std::int64_t>(units)) * (1.0 / kGridUnits);
    }

    /** @brief The phase in units when getNextSample() or a setter has moved
     *         it since the last block (out of line: a branch, never a
     *         conversion on the way from one block to the next). */
    [[nodiscard]] DSPARK_NOINLINE std::uint64_t unitsAfterSamples() const noexcept { return unitsOf(phase_); }

    /**
     * @brief The @p q samples from phase @p ph on with no correction pending
     *        and no discontinuity in their intervals, as getNextSample()
     *        returns them (the caller advances the phase).
     */
    void writeSettled(T* out, size_t q, Phase ph, Phase inc) noexcept
    {
        switch (waveform_)
        {
            case Waveform::Saw:
                detail::rampMinusOffset(out, static_cast<int>(q), 2.0 * ph - 1.0, 2.0 * inc, sawDelay_);
                break;
            case Waveform::Square:
                detail::fillBlep(out, static_cast<int>(q), (ph < fallingEdge() ? T(1) : T(-1)) - pulseDc_);
                break;
            case Waveform::Triangle:
            {
                if (q == 0) break;
                TriangleRun tri(tri_);
                const double drive = static_cast<double>(ph < 0.5 ? T(1) : T(-1));
                triangleRun(tri, out, 0, static_cast<int>(q), inc, triNorm_, false,
                            [drive](int) noexcept { return drive; });
                tri_.take(tri);
                break;
            }
            case Waveform::Sine:
                break;
        }
    }

    /// Longest stretch written in closed form in one go.
    static constexpr size_t kQuietCap = 4096;
    /// Guard band around the PolyBLEP corrections' ends, in cycles: wider
    /// than any rounding of the phases they test, far below an increment.
    static constexpr Phase kPolyGuard = 1e-9;

    /** @brief Raw (pre-BLEP) slave waveform value at a given phase. */
    [[nodiscard]] T rawSlaveValue(Phase ph) const noexcept
    {
        switch (waveform_)
        {
            case Waveform::Sine:     return static_cast<T>(fastSin(ph * twoPi<Phase>));
            case Waveform::Saw:      return static_cast<T>(2.0 * ph - 1.0);
            case Waveform::Square:   return (ph < pulseWidth_) ? T(1) : T(-1);
            case Waveform::Triangle: return (ph < 0.5) ? T(1) : T(-1);
        }
        return T(0);
    }

    /**
     * @brief Seeds the triangle integrator at its steady-state value.
     *
     * Phase 0 drives the underlying square positive, so the triangle rises
     * from -peak over [0, 0.5).
     *
     * PolyBLEP (the LFO duty): the free-running triangle is the leaky
     * integral of the +-1 square (leak = increment) smoothed by its kernel
     * (see triangleValue()), so its steady cycle is two exponential
     * arcs, not straight lines: over [0, 0.5) the curve is
     * 1 - (1 + peak) * (1 - inc)^(phase / inc), mirrored over [0.5, 1). The
     * seed is the integrator's state at the sample before the phase, the
     * curve's distance from the level raised by the kernel's gain on it, so
     * a re-phased oscillator continues the free-running waveform. (The
     * piecewise-linear seed sat 0.12 of full scale off it mid-slope and eased
     * back over about 1/increment samples: two seconds of modulation error at
     * a 0.5 Hz rate, and a jump wherever an owner re-phases while running.)
     *
     * MinBLEP: the free-running minBLEP square lags the naive one by
     * MinBlepTable::dcDelay() samples, so its triangle is seeded that much
     * earlier in phase on the piecewise-linear shape: seeding at the naive
     * phase opened a 5 kHz / 44.1 kHz triangle at 1.62x full scale. Under hard
     * sync the slave restarts every master cycle and the same linear seed is
     * used.
     */
    void seedTriangle() noexcept
    {
        // A new stream must not inherit the previous note's nearby
        // expansion point. Keep the cached solution only at this pitch.
        if (triAnchorInc_ != (syncOn_ ? slaveInc_ : phaseInc_))
            triAnchorInc_ = triNormInc_ = -1.0;
        updateTriNorm();   // the seed needs the peak of the current increment
        Phase ph = syncOn_ ? slavePhase_ : phase_;
        const Phase peak = triExpectedPeak();
        if (!syncOn_ && antiAliasing_ == AntiAliasing::PolyBLEP && phaseInc_ > 0.0 && phaseInc_ < 1.0)
        {
            // The state is the integrator's output at the sample before.
            const Phase inc = phaseInc_;
            ph -= inc;
            ph -= std::floor(ph);
            // Offsets from -peak and +peak keep the ends of each arc exact.
            const Phase lnLeak = std::log1p(-inc);
            const Phase decay = lnLeak / inc;   // ln of the leak per unit phase
            const bool high = ph < 0.5;
            const Phase curve = high ? -peak - (1.0 + peak) * std::expm1(ph * decay)
                                     :  peak + (1.0 + peak) * std::expm1((ph - 0.5) * decay);
            // The integrator holds the curve's distance from the level times
            // the kernel's gain on an exponential decaying by lam a sample
            // (see triangleCorners()).
            const Phase level = high ? 1.0 : -1.0;
            const Phase lam2 = lnLeak * lnLeak;
            const Phase gain = 1.0 + lam2 * triangleMoment(lam2, triBlend_);
            tri_.last = level + gain * (curve - level);
            tri_.align(inc);
            return;
        }
        if (!syncOn_ && antiAliasing_ == AntiAliasing::MinBLEP)
        {
            ph -= phaseInc_ * blepDelay_;
            ph -= std::floor(ph);
        }
        const Phase ideal = (ph < 0.5) ? (4.0 * ph - 1.0) : (3.0 - 4.0 * ph);
        tri_.last = ideal * peak;
        tri_.align(syncOn_ ? slaveInc_ : phaseInc_);
    }

    /**
     * @brief Rebuilds the minBLEP ring as if the oscillator had been running.
     *
     * The saw's ramp is delayed by the kernel's dcDelay() and every edge's
     * band-limited tail lasts kCorrLen samples, so a stream that starts cold
     * (reset(), setPhase(), a waveform or mode change) would open with the
     * ramp compensation but none of the tails it pairs with: a saw at
     * 15 kHz / 44.1 kHz started at -2.47 instead of its steady-state -0.48.
     * Queueing the tails of the edges the free-running waveform produced
     * during the last kCorrLen samples makes the first sample the
     * steady-state continuation.
     */
    void primeMinBlep() noexcept
    {
        clearCorrections();
        if (lineOn() && !syncOn_) seedLinePast(phaseInc_);
        if (antiAliasing_ != AntiAliasing::MinBLEP || waveform_ == Waveform::Sine
            || !(phaseInc_ > 0.0))
            return;

        const Phase period = 1.0 / phaseInc_;
        if (lineOn())
        {
            // The linear triangle's corners, with their ramp corrections:
            // the slope rises by 8 increments a sample at the wrap and falls
            // by as much at half the cycle.
            const auto& table = MinBlepTable<T>::instance();
            const auto primeCorner = [&](Phase cornerPhase, T slopeJump) noexcept {
                Phase age = (phase_ - cornerPhase) * period;
                if (age < 0.0) age += period;
                for (; age < static_cast<Phase>(kCorrLen); age += period)
                    table.addDelayedRampAt(corrBase(), corrHead_, slopeJump, age);
            };
            primeCorner(0.0, static_cast<T>(8.0 * phaseInc_));
            primeCorner(0.5, static_cast<T>(-8.0 * phaseInc_));
            corrEnd_ = corrHead_ + kCorrLen;
            return;
        }
        const auto primeEdge = [&](Phase edgePhase, T jump) noexcept {
            // Samples elapsed since the most recent edge at edgePhase, taken
            // relative to the sample about to be emitted.
            Phase age = (phase_ - edgePhase) * period;
            if (age < 0.0) age += period;
            for (; age < static_cast<Phase>(kCorrLen); age += period)
                scheduleMinBlep(jump, age);
        };
        if (waveform_ == Waveform::Saw)
        {
            primeEdge(0.0, T(-2));
        }
        else
        {
            primeEdge(0.0, T(2));
            primeEdge(fallingEdge(), T(-2));
        }
    }

    /** @brief Phase of the falling edge: the pulse width for the Square, the
     *  symmetric 0.5 for the Triangle's internal square. */
    [[nodiscard]] Phase fallingEdge() const noexcept
    {
        return waveform_ == Waveform::Square ? static_cast<Phase>(pulseWidth_) : 0.5;
    }

    /**
     * @brief One free-running Saw/Square/Triangle sample with table-minBLEP
     *        correction of every discontinuity.
     *
     * Same causal bookkeeping as the synced path: emit the raw value plus the
     * pending correction, advance the phase, and queue the band-limiting
     * residual of each edge crossed inside the interval (at most one: the
     * increment is clamped to 0.5).
     */
    [[nodiscard]] DSPARK_OSC_GNU_INLINE T nextMinBlepSample() noexcept
    {
        switch (waveform_)
        {
            case Waveform::Saw:      return tableSample<Waveform::Saw>();
            case Waveform::Square:   return tableSample<Waveform::Square>();
            case Waveform::Triangle: return tableSample<Waveform::Triangle>();
            case Waveform::Sine:     break;   // the sine has no discontinuity: never sent here
        }
        return T(0);
    }

    /** @brief nextMinBlepSample() for the waveform @p W. */
    template <Waveform W>
    [[nodiscard]] DSPARK_OSC_OUTLINE DSPARK_OSC_GNU_INLINE T tableSample() noexcept
    {
        // Each waveform is a straight run: this is the path of every sample.
        // The interval's discontinuities are handled out of line (an edge
        // comes once or twice a cycle; an increment of zero crosses nothing,
        // the phase does not move). The pulse and the triangle look for one
        // with a single comparison: against their falling edge while the
        // phase is below it (which takes in the wrap too), against the wrap
        // after it.
        const T pending = takeCorrection();
        const Phase old = phase_;
        const Phase next = old + phaseInc_;
        phase_ = next;
        if constexpr (W == Waveform::Saw)
        {
            // The ramp is delayed by the minBLEP's own low-frequency delay so
            // the band-limited jumps and the slope stay time-aligned (see
            // MinBlepTable::dcDelay): without this the saw carries a DC offset
            // of 2 * dcDelay * f0 / fs. The term is kept ready (sawDelay_),
            // one value for this path and for processBlock().
            const T out = (static_cast<T>(2.0 * old - 1.0) + pending) - sawDelay_;
            if (next >= 1.0) [[unlikely]] crossEdges(old);
            return out;
        }
        else if constexpr (W == Waveform::Square)
        {
            const Phase edge = static_cast<Phase>(pulseWidth_);
            const bool high = old < edge;
            const Phase reach = high ? edge : 1.0;
            // AC-coupled pulse (pulseDc_ is zero at the 0.5 default).
            const T out = ((high ? T(1) : T(-1)) + pending) - pulseDc_;
            if (next >= reach) [[unlikely]] crossEdges(old);
            return out;
        }
        else
        {
            // Leaky integration of the band-limited square (double state:
            // framework rule for recursive state).
            const bool high = old < 0.5;
            const Phase reach = high ? 0.5 : 1.0;
            const T raw = (high ? T(1) : T(-1)) + pending;
            const double inc = phaseInc_;
            const T out = static_cast<T>(tri_.step(inc, 1.0 - inc, static_cast<double>(raw))) * triNorm_;
            if (next >= reach) [[unlikely]] crossEdges(old);
            return out;
        }
    }

    /**
     * @brief The discontinuities inside the interval from @p old to @p next
     *        (the phase one sample on, before any wrap), in time order:
     *        their amplitudes into @p jumps and the time from each to the
     *        next sample into @p fracs (room for three).
     *
     * That time is the phase past the edge over the increment (@p perCycle
     * is samplesPerCycle()). The saw falls by 2 at its wrap. The square (or
     * the triangle's drive) rises by 2 at the wrap and falls by 2 at its
     * falling edge; a narrow or wide pulse can put both inside one interval
     * -- the falling edge before the wrap (width near 1) or after it (width
     * near 0). The symmetric square (increment <= 0.5) never reaches a
     * second one. getNextSample() and processBlock() both go through here,
     * with the same values.
     *
     * @return How many.
     */
    [[nodiscard]] DSPARK_OSC_INLINE int crossings(Phase old, Phase next, Phase perCycle, T* jumps,
                                                  Phase* fracs) const noexcept
    {
        if (waveform_ == Waveform::Saw)
        {
            jumps[0] = T(-2);
            fracs[0] = (next - 1.0) * perCycle;
            return 1;
        }
        int found = 0;
        const Phase edge = fallingEdge();
        if (old < edge && next >= edge)
        {
            jumps[found] = T(-2);
            fracs[found] = (next - edge) * perCycle;
            ++found;
        }
        if (next >= 1.0)
        {
            jumps[found] = T(2);
            fracs[found] = (next - 1.0) * perCycle;
            ++found;
            if (next >= 1.0 + edge)
            {
                jumps[found] = T(-2);
                fracs[found] = (next - (1.0 + edge)) * perCycle;
                ++found;
            }
        }
        return found;
    }

    /** @brief Queues the corrections of the discontinuities of the interval
     *         from @p old to @p next, from the head's slot on: the next
     *         sample's. */
    DSPARK_OSC_INLINE void scheduleCrossings(Phase old, Phase next) noexcept
    {
        // The discontinuities of crossings(), each straight into its
        // correction: the time from it to the next sample goes from one
        // register to the next, and the sample after this one waits for
        // nothing else.
        const int slot = corrHead_;
        const Phase perCycle = samplesPerCycle();
        if (waveform_ == Waveform::Saw)
        {
            addMinBlepAt<-1>(slot, (next - 1.0) * perCycle);
            return;
        }
        const Phase edge = fallingEdge();
        if (old < edge && next >= edge)
            addMinBlepAt<-1>(slot, (next - edge) * perCycle);
        if (next >= 1.0)
        {
            addMinBlepAt<1>(slot, (next - 1.0) * perCycle);
            // A pulse so narrow that its falling edge lies in the same
            // interval: rare, and out of line.
            if (next >= 1.0 + edge) [[unlikely]]
                scheduleMinBlepAt(slot, T(-2), (next - (1.0 + edge)) * perCycle);
        }
    }

    /** @brief scheduleCrossings() for processBlock(), out of line. */
    DSPARK_NOINLINE void queueCrossings(Phase old, Phase next) noexcept { scheduleCrossings(old, next); }

    /** @brief The discontinuities of the interval just advanced over (from
     *         @p old to the phase): their corrections, and the phase's wrap. */
    DSPARK_NOINLINE void crossEdges(Phase old) noexcept
    {
        scheduleCrossings(old, phase_);
        if (phase_ >= 1.0) phase_ -= 1.0;
        if (steadyAfterCrossing()) [[unlikely]] enterHarmonic();
    }

    // ---- A steady waveform as the sum of its harmonics ---------------------

    /// Terms a steady waveform is summed from at most (see harmonicLimit()):
    /// its harmonics, or the odd ones of a waveform that has no others. A
    /// note with more of them below kHarmonicEnd stays on the correction
    /// table.
    static constexpr int kMaxHarmonics = 21;
    static_assert(kMaxHarmonics < 256, "harmCount_ and harmFastSlots_ keep it in a byte");
    /// Where the sum stops, in cycles per sample: the end of the correction
    /// kernel's transition band (what lies beyond it is below -127 dB).
    static constexpr Phase kHarmonicEnd = 0.54;
    /// Samples a pitch and a pulse width hold before the waveform counts as
    /// steady: far beyond the kernel's span and the triangle integrator's
    /// memory, and long enough that a pitch changed every few blocks never
    /// pays for going back and forth.
    static constexpr Phase kHarmonicSettle = 4096.0;
    static constexpr int kHarmonicGroup = simd::kHarmonicGroup;
    static constexpr int kHarmonicStep = simd::kHarmonicStep;
    static constexpr int kHarmonicSlowPass = simd::kHarmonicSlowPass;
    /// Groups from one seeding of the harmonics from the phase to the next.
    /// What a harmonic's recurrence drifts by in between stays below 2e-11
    /// of it (see seedHarmonics()).
    static constexpr int kHarmonicReseed = 64;
    /// A harmonic that advances by a whole number of half turns in a step,
    /// to within this many of them, is kept in the kernel's second form;
    /// one within a rounding of it repeats its samples and is kept as them.
    static constexpr double kHarmonicSlowBand = 1.0 / 512.0;
    static constexpr double kHarmonicExact = 0x1p-50;
    /// harm_->termSlot: the term is kept in the second form (and the slot
    /// follows), or as the samples it repeats (and bit 0 is its sign).
    static constexpr unsigned kTermSlow = 0x40u;
    static constexpr unsigned kTermStill = 0x80u;

    /**
     * What the sum of harmonics keeps (see enterHarmonic()). On the heap,
     * made by prepare() for an oscillator in MinBLEP mode: one that never
     * sums its harmonics (an LFO, a PolyBLEP voice) does not carry its
     * 3.5 kilobytes, and an object that holds many oscillators stays as
     * small as they are.
     */
    struct HarmonicBank
    {
        /// The kernel's state: for every slot, the harmonic's samples of a
        /// step and those of the step before, four doubles each (see
        /// harmonicGroupKernel()), and what each multiplies by at every
        /// step, four times.
        alignas(32) std::array<double, 8 * kMaxHarmonics> state{};
        alignas(32) std::array<double, 4 * kMaxHarmonics> turns{};
        /// The same for the harmonics kept in the second form: their
        /// samples and what they differ by, and their two factors.
        alignas(32) std::array<double, 8 * simd::kHarmonicSlowPass> slowState{};
        alignas(32) std::array<double, 8 * simd::kHarmonicSlowPass> slowFactors{};
        /// The sum of the harmonics that repeat their samples: on the even
        /// steps, and on the odd ones.
        alignas(32) std::array<double, 2 * simd::kHarmonicStep> still{};
        /// The terms' coefficients, real and imaginary part, from the first
        /// harmonic up, and where each term is kept (see kTermSlow).
        std::array<double, 2 * kMaxHarmonics> coef{};
        std::array<std::uint8_t, kMaxHarmonics> termSlot{};
        /// The group getNextSample() reads from.
        std::array<T, simd::kHarmonicGroup> buf{};
    };
    static constexpr int kNeverSteady = 0x7fffffff;

    /** @brief Whether the waveform as set is worth writing as a sum of
     *         harmonics. */
    [[nodiscard]] bool harmonicFits() const noexcept
    {
        if (antiAliasing_ != AntiAliasing::MinBLEP || syncOn_ || waveform_ == Waveform::Sine || !harm_) return false;
        // The harmonics below kHarmonicEnd, and the terms they take.
        const int most = harmonicLimit() * (harmonicOdd() ? 2 : 1);
        return phaseInc_ * static_cast<Phase>(most + 1) > kHarmonicEnd;
    }

    /** @brief Whether the waveform has odd harmonics only: the triangle and
     *         the square of half width. */
    [[nodiscard]] bool harmonicOdd() const noexcept
    {
        return waveform_ == Waveform::Triangle || (waveform_ == Waveform::Square && pulseWidth_ == T(0.5));
    }

    /**
     * @brief The most terms the sum is worth for the waveform as set, on the
     *        kernels in use: with more of them the corrections cost less.
     *
     * Where the two cost the same, measured by waveform and term count on
     * every kernel set (a note as the sum and as the table at the same
     * pitch, in blocks of 16, 64 and 512): the saw has one discontinuity to
     * the cycle and the pulse two; the square of half width and the triangle
     * take a term for every two harmonics, and the triangle's samples over
     * the table also go through an integrator one by one. The sum costs a
     * product for every term and four samples: with half as many samples to
     * a register, or without a fused multiply-add, it pays for fewer terms.
     * The table is taken at positions that do not repeat, as a played note
     * has them, and the limit is the lowest that two processors of each kind
     * gave (x86-64 with GCC and with MSVC, Neoverse N2 and Apple M1).
     */
    [[nodiscard]] int harmonicLimit() const noexcept
    {
        // Saw, pulse, square of half width, triangle: four samples to a
        // register (the sum is taken in double precision); two with a fused
        // multiply-add (NEON) and without (SSE2); no vector registers at all.
        // One sample at a time a group of the sum, worked out at once every
        // 64 samples, adds to getNextSample()'s own cost instead of running
        // beside it, and that cost is high on NEON (some 5 ns a sample on
        // Apple's cores, the phase's chain through memory): there the limits
        // are those where the sum costs less one sample at a time too (on
        // Apple's cores from nine terms a note as the sum took up to 38 %
        // more one sample at a time than on the table, however much less in
        // blocks; on Neoverse N2 from 15).
        static constexpr int kLimits[5][4] = {
            { 15, 21, 18, 21 }, { 11, 14, 12, 14 }, { 9, 14, 7, 7 }, { 9, 14, 9, 14 }, { 6, 8, 6, 7 }
        };
#if defined(DSPARK_SIMD_NEON) && defined(__APPLE__)
        constexpr int kNarrow = 2;
#elif defined(DSPARK_SIMD_NEON)
        constexpr int kNarrow = 1;
#else
        constexpr int kNarrow = 3;
#endif
        const int lanes = harmonicLanes();
        const int* const limits = kLimits[lanes >= 4 ? 0 : lanes >= 2 ? kNarrow : 4];
        switch (waveform_)
        {
            case Waveform::Saw:      return limits[0];
            case Waveform::Square:   return limits[harmonicOdd() ? 2 : 1];
            case Waveform::Triangle: return limits[3];
            case Waveform::Sine:     break;
        }
        return 0;
    }

    /** @brief Samples to a register of the kernels the sum runs on. */
    [[nodiscard]] static int harmonicLanes() noexcept
    {
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
        if (simd::isRuntimeDispatchActive()) return simd::avx2::kVecWidth<double>;
#endif
        return simd::kVecWidth<double>;
    }

    /** @brief Samples with a discontinuity to count before the waveform is
     *         taken for steady, from a stream just primed or after a change. */
    [[nodiscard]] int steadyCount(bool primed) const noexcept
    {
        if (!harmonicFits()) return kNeverSteady;
        // A primed store is the steady state already, but the analog
        // triangle's integrator is only seeded near it.
        if (primed && !(waveform_ == Waveform::Triangle && !lineShape_)) return 1;
        return static_cast<int>(kHarmonicSettle * phaseInc_ * (waveform_ == Waveform::Saw ? 1.0 : 2.0)) + 2;
    }

    /** @brief After reset(), setPhase() and the setters that rebuild the
     *         store as the steady stream would have it. */
    void markPrimed() noexcept
    {
        steadyInc_ = phaseInc_;
        steadyWidth_ = pulseWidth_;
        steadyCrossings_ = 0;
        steadyNeed_ = steadyCount(true);
    }

    /**
     * @brief Counts a sample whose interval held a discontinuity; true when
     *        the waveform goes on as a sum of harmonics from the next one.
     *
     * getNextSample() and processBlock() both count here, once per such
     * sample, so they change over at the same sample. A pitch or a width
     * that has changed since the last count starts it again.
     */
    [[nodiscard]] bool steadyAfterCrossing() noexcept
    {
        if (phaseInc_ != steadyInc_ || pulseWidth_ != steadyWidth_) [[unlikely]]
        {
            steadyInc_ = phaseInc_;
            steadyWidth_ = pulseWidth_;
            steadyCrossings_ = 0;
            steadyNeed_ = steadyCount(false);
        }
        if (steadyNeed_ == kNeverSteady) return false;
        return ++steadyCrossings_ >= steadyNeed_;
    }

    /**
     * @brief From the next sample on the waveform is written as the sum of
     *        its harmonics.
     *
     * A discontinuity corrected with the table is the ideal step through a
     * low-pass filter (MinBlepTable::response()), so a waveform that has
     * held its pitch and width is exactly a sum of harmonics: the ideal
     * waveform's, each times the filter's response at its frequency, up to
     * the end of the filter's transition band (the triangle's times its
     * integrator's response too). With few enough of them (harmonicLimit())
     * the sum costs less than the corrections it replaces, which come every
     * few samples at those pitches, and it has no aliasing at all where the
     * table leaves its stopband's. The two agree to that stopband, so
     * nothing is heard at the change.
     *
     * The harmonics are summed kHarmonicGroup samples at a time on the
     * vector kernels, in double precision whatever the sample type: each
     * one by the recurrence of a sinusoid taken every four samples, a
     * product for the four (see harmonicGroupKernel()); the triangle and
     * the square of half width, which have no even harmonics, with half
     * the terms. No sample carries more than the rounding of its own type.
     * getNextSample() takes its samples from such a group, so both paths
     * return the same values.
     */
    DSPARK_NOINLINE void enterHarmonic() noexcept
    {
        const auto& table = MinBlepTable<T>::instance();
        const Phase inc = phaseInc_;
        // The harmonics below kHarmonicEnd: all of them, or the odd ones of
        // a waveform that has no others.
        const bool odd = harmonicOdd();
        const int top = std::min(static_cast<int>(kHarmonicEnd / inc), (odd ? 2 : 1) * kMaxHarmonics);
        const int count = odd ? (top + 1) / 2 : top;
        const Phase width = fallingEdge();
        // A harmonic advances by 8 k inc half turns in a step. One that
        // advances by a whole number of them repeats its samples at every
        // step and takes no recurrence (kind 2). One within
        // kHarmonicSlowBand of that goes to the kernel's second form (kind
        // 1), which has room for two of each sign: there are no more even
        // where the pitch divides the sample rate. The rest follow the
        // plain recurrence (kind 0).
        std::uint8_t kind[kMaxHarmonics] = {};
        int fastCount = 0, slowPlus = 0, slowMinus = 0;
        for (int n = 1; n <= count; ++n)
        {
            const double halfTurns = 8.0 * static_cast<double>(odd ? 2 * n - 1 : n) * inc;
            const double whole = std::floor(halfTurns + 0.5);
            const double off = std::abs(halfTurns - whole);
            int& used = (std::fmod(whole, 2.0) != 0.0) ? slowMinus : slowPlus;
            if (off <= kHarmonicExact * halfTurns)
            {
                kind[n - 1] = 2;
            }
            else if (off < kHarmonicSlowBand && used < kHarmonicSlowPass / 2)
            {
                kind[n - 1] = 1;
                ++used;
            }
            else
            {
                ++fastCount;
            }
        }
        harm_->state.fill(0.0);
        harm_->turns.fill(0.0);
        harm_->slowState.fill(0.0);
        harm_->slowFactors.fill(0.0);
        harm_->termSlot.fill(std::uint8_t(0));
        int fastAt = 0, plusAt = 0, minusAt = 0;
        for (int n = 1; n <= count; ++n)
        {
            const int k = odd ? 2 * n - 1 : n;
            double hr = 0.0, hi = 0.0;
            table.response(static_cast<double>(k) * inc, hr, hi);
            double dr = -hr, di = -hi;   // the saw: one fall of 2 per cycle
            if (waveform_ != Waveform::Saw)
            {
                // A rise of 2 at the wrap and a fall of 2 at the falling
                // edge: the response times 1 - e^(-j 2 pi k width).
                const double turn = twoPi<double> * static_cast<double>(k) * width;
                const double cr = 1.0 - std::cos(turn), ci = std::sin(turn);
                dr = hr * cr - hi * ci;
                di = hr * ci + hi * cr;
                if (waveform_ == Waveform::Triangle && lineShape_)
                {
                    // The straight segments rise by 4 times the square's
                    // integral over the cycle: (2 / (pi k)) e^(-j pi / 2).
                    // Their corrections band-limit them with the same kernel
                    // (see setTriangleShape()).
                    const double g = 2.0 / (pi<double> * static_cast<double>(k));
                    const double tr = g * di;
                    di = -g * dr;
                    dr = tr;
                }
                else if (waveform_ == Waveform::Triangle)
                {
                    // Through the leaky integrator, inc / (1 - (1 - inc) e^(-j theta)),
                    // and its normalization.
                    const double theta = twoPi<double> * static_cast<double>(k) * inc;
                    const double qr = 1.0 - (1.0 - inc) * std::cos(theta), qi = (1.0 - inc) * std::sin(theta);
                    const double gain = inc * static_cast<double>(triNorm_) / (qr * qr + qi * qi);
                    const double gr = gain * qr, gi = -gain * qi;
                    const double tr = dr * gr - di * gi;
                    di = dr * gi + di * gr;
                    dr = tr;
                }
            }
            // The term is the imaginary part of (dr + j di) e^(j k theta),
            // theta the fundamental's angle at the sample.
            const double scale = (2.0 / pi<double>) / static_cast<double>(k);
            const auto term = static_cast<size_t>(n - 1);
            harm_->coef[2 * term] = dr * scale;
            harm_->coef[2 * term + 1] = di * scale;

            // What the kernel multiplies by at every step, and where the
            // term is kept.
            const double halfTurns = 8.0 * static_cast<double>(k) * inc;
            const double whole = std::floor(halfTurns + 0.5);
            const bool minus = std::fmod(whole, 2.0) != 0.0;
            if (kind[term] == 0)
            {
                const auto slot = static_cast<size_t>(fastAt++);
                harm_->termSlot[term] = static_cast<std::uint8_t>(slot);
                const double factor = 2.0 * std::cos(pi<double> * halfTurns);
                for (size_t copy = 0; copy < 4; ++copy) harm_->turns[4 * slot + copy] = factor;
            }
            else if (kind[term] == 1)
            {
                // 1 - kappa and kappa, kappa = 4 sin^2 of half of what the
                // advance is off the half turns by.
                const double half = std::sin(0.5 * pi<double> * (halfTurns - whole));
                const double kappa = 4.0 * half * half;
                const auto slot = static_cast<size_t>(minus ? kHarmonicSlowPass / 2 + minusAt++ : plusAt++);
                harm_->termSlot[term] = static_cast<std::uint8_t>(kTermSlow | slot);
                for (size_t copy = 0; copy < 4; ++copy)
                {
                    harm_->slowFactors[8 * slot + copy] = 1.0 - kappa;
                    harm_->slowFactors[8 * slot + 4 + copy] = kappa;
                }
            }
            else
            {
                harm_->termSlot[term] = static_cast<std::uint8_t>(kTermStill | (minus ? 1u : 0u));
            }
        }
        harmCount_ = static_cast<std::uint8_t>(count);   // at most kMaxHarmonics
        harmOdd_ = odd;
        harmFastSlots_ = static_cast<std::uint8_t>(fastCount);
        harmSlowPass_ = (slowPlus + slowMinus) != 0;
        // The first group seeds the harmonics from the phase.
        harmGroups_ = kHarmonicReseed;

        // No group written yet; the last sample out is the stream's so far
        // (the triangle's integrator, for leaveHarmonic()).
        harmPos_ = kHarmonicGroup;
        harm_->buf[static_cast<size_t>(kHarmonicGroup - 1)] = static_cast<T>(tri_.last) * triNorm_;
        clearCorrections();
        harmonic_ = true;
        special_ = true;
        refreshBlockPath();
    }

    /**
     * @brief Sets every harmonic of the kernel's state to its exact values
     *        at the group whose first sample is at @p phase.
     *
     * A harmonic's samples are the imaginary part of its coefficient times
     * the harmonic's phasor, which is the fundamental's to the power of the
     * harmonic's number: one cosine and one sine for the phase, another pair
     * for the increment, and products from there on. Between two seedings a
     * recurrence gathers its roundings, kHarmonicReseed groups of them at
     * most, and what its factor is off the harmonic's own by: together below
     * 2e-11 of the harmonic, where the kernel in double precision leaves its
     * own stopband 150 dB down.
     */
    DSPARK_NOINLINE void seedHarmonics(Phase phase) noexcept
    {
        const double angle = twoPi<double> * phase, turn = twoPi<double> * phaseInc_;
        const double zr = std::cos(angle), zi = std::sin(angle);
        const double wr = std::cos(turn), wi = std::sin(turn);
        // From one term to the next both phasors turn once more, or twice.
        const bool odd = harmOdd_;
        const double zgr = odd ? zr * zr - zi * zi : zr, zgi = odd ? 2.0 * zr * zi : zi;
        const double wgr = odd ? wr * wr - wi * wi : wr, wgi = odd ? 2.0 * wr * wi : wi;
        double kr = zr, ki = zi;      // the fundamental's phasor to the harmonic's number
        double ur = wr, ui = wi;      // the harmonic's turn from one sample to the next
        harm_->still.fill(0.0);
        for (int n = 1; n <= harmCount_; ++n)
        {
            const auto term = static_cast<size_t>(n - 1);
            // The harmonic at the group's first sample, and one, two, three
            // and four samples on: e w^l.
            const double er = harm_->coef[2 * term] * kr - harm_->coef[2 * term + 1] * ki;
            const double ei = harm_->coef[2 * term] * ki + harm_->coef[2 * term + 1] * kr;
            const double u2r = ur * ur - ui * ui, u2i = 2.0 * ur * ui;
            const double u3r = u2r * ur - u2i * ui, u3i = u2r * ui + u2i * ur;
            const double u4r = u2r * u2r - u2i * u2i, u4i = 2.0 * u2r * u2i;
            const double lr[4] = { 1.0, ur, u2r, u3r }, li[4] = { 0.0, ui, u2i, u3i };
            double first[4];
            for (size_t l = 0; l < 4; ++l)
                first[l] = er * li[l] + ei * lr[l];
            const unsigned place = harm_->termSlot[term];
            if ((place & kTermStill) != 0)
            {
                // The same four samples at every step, with the sign of its
                // half turns on the odd ones.
                const double sign = ((place & 1u) != 0) ? -1.0 : 1.0;
                for (size_t l = 0; l < 4; ++l)
                {
                    harm_->still[l] += first[l];
                    harm_->still[4 + l] += sign * first[l];
                }
            }
            else if ((place & kTermSlow) != 0)
            {
                // What the step differs by from the one before, with the
                // sign of its half turns taken out: e w^l (1 - e^(-j eta)),
                // eta what the advance is off the half turns by.
                double* const state = harm_->slowState.data() + 8 * static_cast<size_t>(place & 0x3fu);
                const double halfTurns = 8.0 * static_cast<double>(odd ? 2 * n - 1 : n) * phaseInc_;
                const double eta = pi<double> * (halfTurns - std::floor(halfTurns + 0.5));
                const double half = std::sin(0.5 * eta);
                const double qr = 2.0 * half * half, qi = std::sin(eta);
                const double dr = er * qr - ei * qi, di = er * qi + ei * qr;
                for (size_t l = 0; l < 4; ++l)
                {
                    state[l] = first[l];
                    state[4 + l] = dr * li[l] + di * lr[l];
                }
            }
            else
            {
                // The step before: four samples back, e w^(l - 4).
                double* const state = harm_->state.data() + 8 * static_cast<size_t>(place);
                const double br = er * u4r + ei * u4i, bi = ei * u4r - er * u4i;
                for (size_t l = 0; l < 4; ++l)
                {
                    state[l] = first[l];
                    state[4 + l] = br * li[l] + bi * lr[l];
                }
            }
            const double nr = kr * zgr - ki * zgi;
            ki = kr * zgi + ki * zgr;
            kr = nr;
            const double mr = ur * wgr - ui * wgi;
            ui = ur * wgi + ui * wgr;
            ur = mr;
        }
    }

    /**
     * @brief Back to the correction table, as the stream that held
     *        @p heldInc as its increment would have it now: the store primed
     *        with the tails of its last discontinuities, the triangle's
     *        integrator at its last sample.
     */
    DSPARK_NOINLINE void leaveHarmonic(Phase heldInc) noexcept
    {
        harmonic_ = false;
        special_ = syncOn_;
        refreshBlockPath();
        if (waveform_ == Waveform::Triangle && !lineShape_ && harm_)
        {
            const T last = (harmPos_ > 0) ? harm_->buf[static_cast<size_t>(harmPos_ - 1)] : harmLast_;
            tri_.last = static_cast<double>(last) / static_cast<double>(triNorm_);
            tri_.align(phaseInc_);
        }
        const Phase now = phaseInc_;
        phaseInc_ = heldInc;
        primeMinBlep();
        phaseInc_ = now;
        steadyInc_ = -1.0;   // counts again from the next discontinuity
    }

    /** @brief The next group of the sum into @p dst; its first sample is at
     *         @p phase. */
    void renderHarmonicGroup(T* dst, Phase phase) noexcept
    {
        if (harmGroups_ >= kHarmonicReseed)
        {
            seedHarmonics(phase);
            harmGroups_ = 0;
        }
        ++harmGroups_;
        detail::harmonicGroup(dst, harm_->state.data(), harm_->turns.data(), harm_->slowState.data(), harm_->slowFactors.data(),
                              harm_->still.data(), harmFastSlots_, harmSlowPass_);
    }

    /** @brief getNextSample() while the waveform is a sum of harmonics. */
    [[nodiscard]] DSPARK_NOINLINE T nextHarmonicSample() noexcept
    {
        if (!harm_) [[unlikely]]
        {
            dropHarmonic();
            return nextMinBlepSample();
        }
        if (harmPos_ == kHarmonicGroup)
        {
            harmLast_ = harm_->buf[static_cast<size_t>(kHarmonicGroup - 1)];
            renderHarmonicGroup(harm_->buf.data(), phase_);
            harmPos_ = 0;
        }
        const T out = harm_->buf[static_cast<size_t>(harmPos_++)];
        Phase next = phase_ + phaseInc_;
        if (next >= 1.0) next -= 1.0;
        phase_ = next;
        return out;
    }

    /** @brief processBlock() while the waveform is a sum of harmonics: what
     *         is left of the group in hand, whole groups straight into the
     *         buffer, and the start of one more. */
    void renderHarmonic(T* out, size_t n) noexcept
    {
        if (!harm_) [[unlikely]]
        {
            dropHarmonic();
            renderMinBlepBlock(out, n);
            return;
        }
        // The commonest call in short blocks, what is left of the group in
        // hand: copied, and the phase moved on in units of the grid (kept
        // from the call before, as the table's blocks keep it).
        if (n <= static_cast<size_t>(kHarmonicGroup - harmPos_)) [[likely]]
        {
            detail::copyBlep(out, harm_->buf.data() + harmPos_, static_cast<int>(n));
            harmPos_ += static_cast<int>(n);
            const std::uint64_t from = (phase_ == blockPhase_) ? blockUnits_ : unitsOf(phase_);
            const std::uint64_t to = (from + static_cast<std::uint64_t>(n) * unitsOf(phaseInc_)) & (kCycleUnits - 1);
            blockUnits_ = to;
            blockPhase_ = phaseOf(to);
            phase_ = blockPhase_;
            return;
        }
        // The phase of the sample i of this call, exact on the phase grid:
        // the same value getNextSample() has there.
        const std::uint64_t u0 = unitsOf(phase_), du = unitsOf(phaseInc_);
        const auto phaseAt = [u0, du](size_t i) noexcept {
            return phaseOf((u0 + static_cast<std::uint64_t>(i) * du) & (kCycleUnits - 1));
        };
        size_t i = 0;
        while (i < n)
        {
            if (harmPos_ < kHarmonicGroup)
            {
                const size_t take = std::min(n - i, static_cast<size_t>(kHarmonicGroup - harmPos_));
                // With this copy's registers: a wider copy waiting here for
                // the group's samples would hold the kernels back.
                detail::copyBlep(out + i, harm_->buf.data() + harmPos_, static_cast<int>(take));
                harmPos_ += static_cast<int>(take);
                i += take;
            }
            else if (n - i >= static_cast<size_t>(kHarmonicGroup))
            {
                renderHarmonicGroup(out + i, phaseAt(i));
                // The group counts as taken from the buffer: its last sample
                // is the stream's last.
                harm_->buf[static_cast<size_t>(kHarmonicGroup - 1)] = out[i + static_cast<size_t>(kHarmonicGroup - 1)];
                i += static_cast<size_t>(kHarmonicGroup);
            }
            else
            {
                harmLast_ = harm_->buf[static_cast<size_t>(kHarmonicGroup - 1)];
                renderHarmonicGroup(harm_->buf.data(), phaseAt(i));
                harmPos_ = 0;
            }
        }
        phase_ = phaseAt(n);
    }

    /** @brief getNextSample() under hard sync, as a sum of harmonics, for the
     *         sample past a held step and for the linear triangle. */
    [[nodiscard]] T nextSpecialSample() noexcept
    {
        if (stepPending_) [[unlikely]] return nextStepSample();
        // The linear triangle without hard sync goes through nextSyncSample()
        // too: getNextSample(), which takes this function in, then keeps the
        // calls it had in its loop.
        return harmonic_ ? nextHarmonicSample() : nextSyncSample();
    }

    /** @brief getNextSample() for the linear triangle without hard sync, out
     *         of line (see nextSpecialSample()). */
    DSPARK_NOINLINE T nextLineSample() noexcept
    {
        return (antiAliasing_ == AntiAliasing::PolyBLEP) ? linePlainSample() : lineTableSample();
    }

    /** @brief Whether the waveform as set is the linear triangle (see
     *         setTriangleShape()). */
    [[nodiscard]] bool lineOn() const noexcept { return lineShape_ && waveform_ == Waveform::Triangle; }

    /**
     * @brief After a change of the increment, whether the next sample lies
     *        past an edge (the wrap or the falling edge) by less than the
     *        increment before the change or the one after it: then the step
     *        into it crossed that edge, or the new increment would take it
     *        for one, and holdStep() keeps the last step's increment for it.
     *        A margin far above any rounding: a sample held without need
     *        only takes the same formula one sample at a time.
     */
    DSPARK_OSC_INLINE void watchStep(Phase held) noexcept
    {
        const Phase reach = std::max(held, phaseInc_) + kStepMargin;
        Phase past = phase_ - phaseOf(edgeUnits_);
        if (past < 0.0) past += 1.0;
        if (phase_ < reach || past < reach) [[unlikely]] holdStep(held);
    }

    /// watchStep()'s margin.
    static constexpr Phase kStepMargin = 0x1p-40;

    /**
     * @brief Keeps @p held, the increment of the step that led to the phase
     *        as it is, for the next sample: the residual of a sample past an
     *        edge takes the quotient of the step that crossed the edge, as
     *        the sample before the edge took it (one place of the edge for
     *        both). Until that sample, getNextSample() and processBlock() go
     *        the special way (nextStepSample()).
     */
    DSPARK_NOINLINE void holdStep(Phase held) noexcept
    {
        // Only while stepWatch_ stands (a PolyBLEP waveform played by
        // itself), so with the step pending refreshBlockPath() would come to
        // this and leave the rest as it is; nextStepSample() refreshes all
        // of it. A pitch moved every sample reaches here at every edge.
        stepInc_ = held;
        stepPending_ = true;
        stepWatch_ = false;
        special_ = true;
        blockPath_ = kPathOther;
        samplePath_ = kSampleSpecial;
    }

    /// A step held by holdStep() given up (a new stream: reset(), setPhase(),
    /// prepare(), another waveform or correction).
    void clearStep() noexcept
    {
        if (!stepPending_) return;
        stepPending_ = false;
        refreshBlockPath();
    }

    /**
     * @brief getNextSample() for the sample after holdStep(): plainSample()
     *        with the residual past an edge from the held increment.
     */
    DSPARK_NOINLINE T nextStepSample() noexcept
    {
        stepPending_ = false;
        refreshBlockPath();
        const Phase in = stepInc_;
        const Phase ph = phase_;
        const Phase inc = phaseInc_;
        Phase next = ph + inc;
        if (next >= 1.0) next -= 1.0;
        phase_ = next;
        switch (waveform_)
        {
            case Waveform::Saw:    return stepValue<Waveform::Saw>(ph, inc, in, pulseWidth_, pulseDc_);
            case Waveform::Square: return stepValue<Waveform::Square>(ph, inc, in, pulseWidth_, pulseDc_);
            case Waveform::Triangle:
                if (lineShape_) [[unlikely]] return lineStepValue(ph, inc, in);
                // Placed by the step into it, with the decay and the kernel
                // of its own increment (see triangleValue()).
                return triangleValue(ph, inc, in, triEll_, triBlend_, triNorm_, tri_);
            case Waveform::Sine:   break;
        }
        return plainValue<Waveform::Sine>(ph, inc, pulseWidth_, pulseDc_);
    }

    /**
     * @brief plainValue() of the saw or the pulse at the phase @p ph and the
     *        increment @p inc, the residual of a sample past an edge from
     *        @p in, the increment of the step into it (see polyBlepStep()):
     *        the per-sample formula of a pitch that moves. The triangle's is
     *        triangleValue() with that increment.
     */
    template <Waveform W>
    [[nodiscard]] static DSPARK_OSC_INLINE T stepValue(Phase ph, Phase inc, Phase in, [[maybe_unused]] T width,
                                                       [[maybe_unused]] T dc) noexcept
    {
        static_assert(W == Waveform::Saw || W == Waveform::Square, "the saw's and the pulse's alone");
        if constexpr (W == Waveform::Saw)
        {
            return static_cast<T>(2.0 * ph - 1.0 - polyBlepStep(ph, inc, in));
        }
        else
        {
            Phase raw = (ph < width) ? 1.0 : -1.0;
            raw += polyBlepStep(ph, inc, in);
#if !defined(DSPARK_OSC_NEON_LIMITS) && !defined(DSPARK_OSC_AVX2_LIMITS) && !defined(DSPARK_OSC_PULSE_GCC_BASE)
            if constexpr (std::is_same_v<T, float>)
            {
                Phase halfPhase = ph + (1.0 - static_cast<Phase>(width));
                if (halfPhase >= 1.0) halfPhase -= 1.0;
                raw -= polyBlepStep(halfPhase, inc, in);
            }
            else
            {
#if defined(DSPARK_OSC_PULSE_CLANG_ARM)
                const Phase turn = ph < width ? 1.0 : 0.0;
                const Phase previous = ph + turn;
                const Phase next = (ph + inc) - (1.0 - turn);
                if (previous - in < width && in >= 1e-10)
                {
                    DSPARK_OSC_ROUNDED(in);
                    raw -= blepAfter((previous - width) / in);
                }
                else if (next > width && inc >= 1e-10)
                {
                    DSPARK_OSC_ROUNDED(inc);
#if DSPARK_OSC_SHARED_QUOTIENT
                    raw -= blepAhead((next - width) / inc);
#else
                    raw -= blepBefore(((ph - (1.0 - turn)) - width) / inc);
#endif
                }
#else
                raw -= fallingResidual<false>(ph, static_cast<Phase>(width), inc, in);
#endif
            }
#else
            raw -= fallingResidual<false>(ph, static_cast<Phase>(width), inc, in);
#endif
            return static_cast<T>(raw - static_cast<Phase>(dc));
        }
    }

    // ---- The linear triangle (see setTriangleShape()) ----------------------

    /**
     * @brief The linear triangle under PolyBLEP at the phase @p ph and the
     *        increment @p inc, the residual of a sample past a corner from
     *        @p in, the increment of the step into it (see polyBlepStep()):
     *        with @p in equal to @p inc, the waveform of a held pitch.
     *
     * The segments, 4 ph - 1 rising and 3 - 4 ph falling, are exact on the
     * phase grid. Each corner adds its PolyBLAMP residual (see lineAfter()
     * and lineBefore()): the slope rises by 8 a cycle at the wrap and falls
     * by as much at half the cycle. One formula for getNextSample() and for
     * processBlock(), so that the two agree bit for bit.
     */
    [[nodiscard]] static DSPARK_OSC_INLINE Phase lineValueStep(Phase ph, Phase inc, Phase in) noexcept
    {
        Phase v = lineNaive(ph);
        v += lineCornerStep(ph, inc, in);
        Phase half = ph + 0.5;
        if (half >= 1.0) half -= 1.0;
        v -= lineCornerStep(half, inc, in);
        return v;
    }

    /** @brief The PolyBLAMP residual of the corner at phase 0 for a sample of
     *         phase @p ph: just after it from @p in, just before it from the
     *         sample's own increment @p inc, whose step crosses it. */
    [[nodiscard]] static DSPARK_OSC_INLINE Phase lineCornerStep(Phase ph, Phase inc, Phase in) noexcept
    {
        if (in >= 1e-10 && ph < in) [[unlikely]]
            return lineAfter(ph / in, in);
        // The numerator is exact on the grid and is the phase of the sample
        // after the corner: the quotient is, bit for bit, the one that sample
        // divides (as in blepAhead()).
        if (inc >= 1e-10 && ph > 1.0 - inc) [[unlikely]]
            return lineBefore((ph - (1.0 - inc)) / inc, inc);
        return 0.0;
    }

    /**
     * @brief The corner's residual for the sample just after it, @p d = ph /
     *        inc in [0, 1) (the corner lies d samples back), the slope rising
     *        by 8 @p inc a sample: 8 inc (1 - d)^3 (3 + d) / 16.
     *
     * The ramp through the parabolic kernel 3/4 (1 - t^2) of two samples'
     * support less the ramp itself: f(t) = (1 - |t|)^3 (3 + |t|) / 16 a unit
     * of slope change, t the time from the corner. Its alias lies 5 to 10 dB
     * below that of the ramp through the triangular kernel (the integral of
     * the 2-point PolyBLEP) from 110 Hz to 10.5 kHz at 48 kHz. Every product
     * rounded on its own: the same bits wherever the formula is inlined.
     */
    [[nodiscard]] static DSPARK_OSC_INLINE Phase lineAfter(Phase d, Phase inc) noexcept
    {
        const Phase e = 1.0 - d;
        Phase e2 = e * e;
        DSPARK_OSC_ROUNDED(e2);
        Phase e3 = e2 * e;
        DSPARK_OSC_ROUNDED(e3);
        Phase poly = e3 * (3.0 + d);
        DSPARK_OSC_ROUNDED(poly);
        Phase r = poly * (0.5 * inc);
        DSPARK_OSC_ROUNDED(r);
        return r;
    }

    /** @brief The corner's residual for the sample just before it, @p d the
     *         quotient of the sample after it (the corner lies 1 - d samples
     *         ahead): 8 inc d^3 (4 - d) / 16 (see lineAfter()). */
    [[nodiscard]] static DSPARK_OSC_INLINE Phase lineBefore(Phase d, Phase inc) noexcept
    {
        Phase d2 = d * d;
        DSPARK_OSC_ROUNDED(d2);
        Phase d3 = d2 * d;
        DSPARK_OSC_ROUNDED(d3);
        Phase poly = d3 * (4.0 - d);
        DSPARK_OSC_ROUNDED(poly);
        Phase r = poly * (0.5 * inc);
        DSPARK_OSC_ROUNDED(r);
        return r;
    }

    /** @brief lineValueStep() as a sample, out of line: nextStepSample(),
     *         which every waveform's held step goes through, keeps its size. */
    [[nodiscard]] DSPARK_NOINLINE static T lineStepValue(Phase ph, Phase inc, Phase in) noexcept
    {
        return static_cast<T>(lineValueStep(ph, inc, in));
    }

    /** @brief The linear triangle's segments at the phase of @p u units:
     *         lineNaive() of it, bit for bit (every step exact), without a
     *         branch. */
    [[nodiscard]] static DSPARK_OSC_INLINE Phase lineNaiveUnits(std::uint64_t u) noexcept
    {
        return 1.0 - 4.0 * std::abs(phaseOf(u) - 0.5);
    }

    /**
     * @brief The residuals on either side of a corner that a step of @p d
     *        units crossed, its sample landing @p past units beyond the
     *        corner: lineBefore() of the sample whose step it was, returned,
     *        and lineAfter() of the sample after it, in @p after, from one
     *        quotient (bit for bit the one either sample divides in
     *        lineCornerStep(): its numerator is exact on the grid).
     */
    static DSPARK_OSC_INLINE Phase lineAround(std::uint64_t past, std::uint64_t d, Phase& after) noexcept
    {
        const Phase inc = phaseOf(d);
        const Phase q = phaseOf(past) / inc;
        after = lineAfter(q, inc);
        return lineBefore(q, inc);
    }

    /// The increment in units from which processBlock() writes the linear
    /// triangle under PolyBLEP by lineCarry() alone: from a sixteenth of a
    /// cycle on, the stretches between corners are too short for ramps.
    static constexpr std::uint64_t kLineCarryUnits = kCycleUnits / 16;

    /**
     * @brief The linear triangle under PolyBLEP for @p n samples from the
     *        phase of @p u units: lineValueStep() of each sample, bit for bit,
     *        with one quotient a corner. Sample k steps by du[k] units
     *        (du[0] for every sample where @p Held); @p lag is the units of
     *        the step into the first sample, or 0 where it carries no
     *        residual (see movingReach()). Every step at least kLeastWhole.
     *        Returns the units after the last sample.
     *
     * A sample whose own step crosses a corner (the units after it below
     * the step's, counted from the wrap or from half the cycle) takes the
     * corner's residual before it and leaves the next sample the residual
     * after it, from the same quotient; the first sample takes its own from
     * @p lag, as lineCornerStep() does. A step is at most half a cycle: a
     * sample is never after and before the same corner, and the two
     * corners' terms add in lineValueStep()'s order, the wrap's first. The
     * sum of a term and zero is the term, so a sample clear of both
     * corners is its segment, one branch a sample rarely taken at low
     * pitches.
     */
    template <bool Held>
    static DSPARK_OSC_INLINE std::uint64_t lineCarry(T* out, size_t n, std::uint64_t u, const std::uint64_t* du,
                                                     std::uint64_t lag) noexcept
    {
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        constexpr std::uint64_t kHalf = kCycleUnits / 2;
        Phase wrapCarry = 0.0, halfCarry = 0.0;
        bool carried = false;
        if (u < lag) [[unlikely]]
        {
            wrapCarry = lineAfter(phaseOf(u) / phaseOf(lag), phaseOf(lag));
            carried = true;
        }
        else if ((u ^ kHalf) < lag) [[unlikely]]
        {
            halfCarry = lineAfter(phaseOf(u ^ kHalf) / phaseOf(lag), phaseOf(lag));
            carried = true;
        }
        // The phase not wrapped runs on by one sum a sample (2^64 is a whole
        // number of cycles); the units from half the cycle flip its top bit.
        std::uint64_t run = u;
        for (size_t k = 0; k < n; ++k)
        {
            std::uint64_t d;
            if constexpr (Held) d = du[0];
            else d = du[k];
            run += d;
            const std::uint64_t next = run & kMask;
            const std::uint64_t halfNext = next ^ kHalf;
            const bool wrap = next < d;
            const bool half = halfNext < d;
            const Phase naive = lineNaiveUnits(u);
            if (wrap || half || carried) [[unlikely]]
            {
                Phase wrapAfter = 0.0, halfAfter = 0.0;
                const Phase atWrap = wrap ? lineAround(next, d, wrapAfter) : wrapCarry;
                const Phase atHalf = half ? lineAround(halfNext, d, halfAfter) : halfCarry;
                out[k] = static_cast<T>((naive + atWrap) - atHalf);
                wrapCarry = wrapAfter;
                halfCarry = halfAfter;
                carried = wrap || half;
            }
            else
            {
                out[k] = static_cast<T>(naive);
            }
            u = next;
        }
        return u;
    }

    /** @brief getNextSample() for the linear triangle under PolyBLEP. */
    [[nodiscard]] DSPARK_OSC_INLINE T linePlainSample() noexcept
    {
        const Phase ph = phase_;
        const Phase inc = phaseInc_;
        Phase next = ph + inc;
        if (next >= 1.0) [[unlikely]] next -= 1.0;
        phase_ = next;
        return static_cast<T>(lineValueStep(ph, inc, inc));
    }

    /// The whole samples of MinBlepTable::dcDelay() (3.10 samples), which
    /// lineLatePhase() reads its phases that far back for.
    static constexpr int kLineLateWhole = 3;

    /**
     * @brief The phase blepDelay_ samples before the sample of phase @p now,
     *        where the linear triangle on the table is read: the corrections
     *        of its corners settle against its segments that much late (see
     *        MinBlepTable::addDelayedRampAt()). Then the history moves on by
     *        that sample.
     *
     * From the phases the four samples before kept (past_): the one
     * kLineLateWhole samples back, less the rest of the delay at the
     * increment it was reached with. A pitch that moves is read late as it
     * was played, a step of it as well: no late segment takes the
     * increment of a later one.
     */
    [[nodiscard]] DSPARK_OSC_INLINE Phase lineLatePhase(Phase now) noexcept
    {
        const Phase back3 = past_[kLineLateWhole - 1];
        Phase step = back3 - past_[kLineLateWhole];
        if (step < 0.0) step += 1.0;
        Phase rest = step * (blepDelay_ - static_cast<Phase>(kLineLateWhole));
        DSPARK_OSC_ROUNDED(rest);
        Phase late = back3 - rest;
        if (late < 0.0) late += 1.0;
        past_[3] = past_[2];
        past_[2] = past_[1];
        past_[1] = past_[0];
        past_[0] = now;
        return late;
    }

    /** @brief The history lineLatePhase() reads, for a pitch held at the
     *         increment @p inc up to the phase now: the start of a stream. */
    void seedLinePast(Phase inc) noexcept
    {
        for (std::size_t k = 0; k < past_.size(); ++k)
        {
            Phase ph = phase_ - static_cast<Phase>(k + 1) * inc;   // exact on the phase grid
            ph -= std::floor(ph);
            past_[k] = ph;
        }
    }

    /** @brief The linear triangle's segments at the phase @p ph in [0, 1):
     *         -1 at the wrap, 1 at half the cycle. */
    [[nodiscard]] static DSPARK_OSC_INLINE Phase lineNaive(Phase ph) noexcept
    {
        return (ph < 0.5) ? 4.0 * ph - 1.0 : 3.0 - 4.0 * ph;
    }

    /**
     * @brief getNextSample() for the linear triangle on the correction table:
     *        its segments read late (lineLatePhase()) plus the pending correction;
     *        a corner inside the interval queues its correction.
     */
    [[nodiscard]] DSPARK_OSC_INLINE T lineTableSample() noexcept
    {
        const T pending = takeCorrection();
        const Phase old = phase_;
        const Phase inc = phaseInc_;
        const Phase next = old + inc;
        phase_ = next;
        const T out = static_cast<T>(lineNaive(lineLatePhase(old))) + pending;
        if (next >= ((old < 0.5) ? 0.5 : 1.0)) [[unlikely]] lineCrossCorner(old);
        return out;
    }

    /**
     * @brief The corner inside the interval from @p old to the phase one
     *        sample on (before its wrap): its minimum-phase ramp correction,
     *        timed at the corner, from the next sample's slot. The increment
     *        is at most half a cycle, so an interval holds one corner at most.
     */
    DSPARK_NOINLINE void lineCrossCorner(Phase old) noexcept
    {
        const auto& table = MinBlepTable<T>::instance();
        const Phase next = phase_;
        const Phase inc = phaseInc_;
        const Phase perCycle = samplesPerCycle();
        if (old < 0.5)
        {
            table.addDelayedRampAt(corrBase(), corrHead_, static_cast<T>(-8.0 * inc), (next - 0.5) * perCycle);
        }
        else
        {
            table.addDelayedRampAt(corrBase(), corrHead_, static_cast<T>(8.0 * inc), (next - 1.0) * perCycle);
            phase_ = next - 1.0;
        }
        corrEnd_ = corrHead_ + kCorrLen;
        if (steadyAfterCrossing()) [[unlikely]] enterHarmonic();
    }

    /** @brief processBlock() for the linear triangle (no hard sync, no sum
     *         of harmonics): what @p n calls of getNextSample() return. */
    DSPARK_NOINLINE void renderLine(T* out, size_t n) noexcept
    {
        if (antiAliasing_ == AntiAliasing::PolyBLEP)
        {
#if defined(DSPARK_OSC_LINE_PERIOD)
            if (n == 1)
            {
                out[0] = linePlainSample();
                return;
            }
#endif
            renderLinePoly(out, n);
            return;
        }
#if defined(DSPARK_OSC_LINE_PERIOD)
        renderLineTable(out, n);
    }

    /** @brief Render a held linear triangle with table corrections. */
    DSPARK_NOINLINE void renderLineTable(T* out, size_t n) noexcept
    {
#endif
        size_t i = 0;
        while (i < n)
        {
            i += lineTableRun<false>(out + i, n - i, nullptr, nullptr);
            // A held note goes on as the sum of its harmonics.
            if (harmonic_) [[unlikely]]
            {
                renderHarmonic(out + i, n - i);
                return;
            }
        }
    }

    /**
     * @brief The linear triangle on the table for up to @p n samples:
     *        lineTableSample() of each, bit for bit, with the phase and the
     *        history it is read late from (lineLatePhase()) in registers and
     *        the store's slots read in place (see advanceCorrections()).
     *        Returns the samples written: it stops after a sample whose
     *        interval holds a corner (lineCrossCorner() queues its
     *        correction from the next slot, and may start the sum of
     *        harmonics) and where the store must be settled.
     *
     * With @p Moving, sample k takes the increment of du[k] units, the one
     * takeFrequency() leaves for f[k] (see movingPiece()), else the one as
     * set. With no correction pending, the store is neither read nor moved
     * on, as takeCorrection() leaves it.
     */
    template <bool Moving>
    DSPARK_OSC_INLINE size_t lineTableRun(T* out, size_t n, [[maybe_unused]] const T* f,
                                          [[maybe_unused]] const std::uint64_t* du) noexcept
    {
        const bool pending = corrEnd_ != 0;
        size_t m = n;
        if (pending) m = std::min(m, static_cast<size_t>(std::min(corrEnd_, kCorrHeadEnd) - corrHead_));
        const T* const slots = corrBase() + corrHead_;
        const Phase rests = blepDelay_ - static_cast<Phase>(kLineLateWhole);
        Phase p0 = past_[0], p1 = past_[1], p2 = past_[2], p3 = past_[3];
        Phase ph = phase_;
        Phase inc = phaseInc_;
        for (size_t k = 0; k < m; ++k)
        {
            if constexpr (Moving) inc = phaseOf(du[k]);
            // lineLatePhase(), its history in registers.
            Phase step = p2 - p3;
            if (step < 0.0) step += 1.0;
            Phase rest = step * rests;
            DSPARK_OSC_ROUNDED(rest);
            Phase late = p2 - rest;
            if (late < 0.0) late += 1.0;
            p3 = p2;
            p2 = p1;
            p1 = p0;
            p0 = ph;
            const Phase old = ph;
            const Phase next = old + inc;
            ph = next;
            const T value = pending ? slots[k] : T(0);
            out[k] = static_cast<T>(lineNaive(late)) + value;
            if (next >= ((old < 0.5) ? 0.5 : 1.0)) [[unlikely]]
            {
                past_ = { p0, p1, p2, p3 };
                phase_ = next;
                if constexpr (Moving) takeFrequency<Waveform::Square>(f[k]);
                if (pending) advanceCorrections(static_cast<int>(k + 1));
                lineCrossCorner(old);
                return k + 1;
            }
        }
        past_ = { p0, p1, p2, p3 };
        phase_ = ph;
        if constexpr (Moving)
        {
            if (m != 0) takeMovingLast(f[m - 1], du[m - 1]);
        }
        if (pending) advanceCorrections(static_cast<int>(m));
        return m;
    }

    /**
     * @brief processBlock() for the linear triangle under PolyBLEP: from
     *        kLineCarryUnits on by lineCarry(); below, the samples clear of
     *        both corners' windows as ramps, exact on the phase grid, and
     *        the others by lineCarry(), a sample before a corner with the
     *        one after it (one quotient for both).
     *
     * A sample has a residual only where its phase lies within an increment
     * of a corner, 0 or 1/2 of the cycle, both on the grid: its units within
     * the half cycle, r, then lie below du (just past it) or above half less
     * du (just before it), as lineCornerStep() tests them. The samples
     * between are the segment, v0 + j dv with every sum exact, as the ramp
     * kernel writes them.
     */
    DSPARK_NOINLINE void renderLinePoly(T* out, size_t n) noexcept
    {
#if defined(DSPARK_OSC_LINE_SPAN)
        if (n == 1)
        {
            out[0] = linePlainSample();
            return;
        }
#endif
        constexpr std::uint64_t kMask = kCycleUnits - 1;
        constexpr std::uint64_t kHalf = kCycleUnits / 2;
        const Phase inc = phaseInc_;
        const std::uint64_t du = unitsOf(inc);
        std::uint64_t u = unitsOf(phase_);
        if (du >= kLineCarryUnits)
        {
            phase_ = phaseOf(lineCarry<true>(out, n, u, &du, du));
            return;
        }
        // The windows' reach in units (none where polyBlep() corrects none).
        const std::uint64_t reach = (du >= kLeastWhole) ? du : 0;
#if defined(DSPARK_OSC_LINE_PERIOD)
        // The cached period is zero at rest. The phase grid makes
        // scaling it by 2^-52 exact for every nonzero increment.
        const Phase perUnit = samplesPerCycle() * (1.0 / kGridUnits);
#elif defined(DSPARK_OSC_LINE_SPAN)
        if (du == 0)
        {
            std::fill_n(out, n, static_cast<T>(lineNaive(phaseOf(u))));
            return;
        }
#else
        const Phase perUnit = (du != 0) ? 1.0 / static_cast<Phase>(static_cast<std::int64_t>(du)) : 0.0;
#endif
        size_t i = 0;
        while (i < n)
        {
            const std::uint64_t r = u & (kHalf - 1);
            if (r < reach || r > kHalf - reach)
            {
                const size_t m = (r < reach) ? 1 : std::min<size_t>(2, n - i);
                u = lineCarry<true>(out + i, m, u, &du, reach);
                i += m;
                continue;
            }
            // The samples from this one on whose units stay at or below
            // half less the reach: the least s with r + s du beyond it.
#if defined(DSPARK_OSC_LINE_SPAN)
            // Below kLineCarryUnits, du is less than 2^48. The last
            // offset of a piece of up to 2^16 samples fits in 64 bits.
            const std::uint64_t room = kHalf - reach - r;
            std::uint64_t m = std::min<size_t>(n - i, 65536);
            if ((m - 1) * du > room) m = room / du + 1;
#else
            std::uint64_t m = n - i;
            if (du != 0)
            {
                const std::uint64_t room = kHalf - reach - r;
                auto s = static_cast<std::uint64_t>(static_cast<Phase>(static_cast<std::int64_t>(room)) * perUnit) + 1;
                while (s > 1 && (s - 1) * du > room) --s;
                while (s * du <= room) ++s;
                m = std::min<std::uint64_t>(m, s);
            }
#endif
            const auto count = static_cast<int>(m);
            const Phase ph = phaseOf(u);
            const Phase v0 = (u < kHalf) ? 4.0 * ph - 1.0 : 3.0 - 4.0 * ph;
            const Phase dv = (u < kHalf) ? 4.0 * inc : -4.0 * inc;
            if (count >= 8)
            {
                detail::rampBlock(out + i, count, v0, dv);
            }
            else
            {
                for (int j = 0; j < count; ++j)
                    out[i + static_cast<size_t>(j)] = static_cast<T>(v0 + static_cast<Phase>(j) * dv);
            }
            i += static_cast<size_t>(m);
            u = (u + m * du) & kMask;
        }
        phase_ = phaseOf(u);
    }

    /**
     * @brief processBlock() with frequencies for the linear triangle (no hard
     *        sync, no sum of harmonics): what setFrequency() and
     *        getNextSample() return sample by sample.
     *
     * Under PolyBLEP a sample past a corner takes its residual from the step
     * into it, which setFrequency() holds for it (see watchStep()). Where it
     * holds none, the sample lies more than both increments from every
     * corner and lineValueStep() gives the same with either, so every sample
     * takes it from the increment before its own.
     */
    DSPARK_NOINLINE void renderMovingLine(T* out, size_t n, const T* frequencies) noexcept
    {
        const double scale = invSampleRate_ * kGridUnits;
        alignas(32) std::uint64_t du[kMovingPiece];
        const bool poly = antiAliasing_ == AntiAliasing::PolyBLEP;
        for (size_t i = 0; i < n; i += kMovingPiece)
        {
            const size_t m = std::min(kMovingPiece, n - i);
            const T* const f = frequencies + i;
            T* const o = out + i;
#if defined(DSPARK_OSC_AVX2_LIMITS)
            const bool units = movingWithin(f, static_cast<int>(m), scale, du, poly ? kLeastProduct : 0.0);
            if (poly)
            {
                if (units) [[likely]]
#else
            MovingRange range;
#if defined(DSPARK_OSC_NEON_LIMITS)
            const bool units = movingPieceTest(f, static_cast<int>(m), scale, range, du);
#else
            const bool units = movingPiece(f, static_cast<int>(m), scale, range, du);
#endif
            if (poly)
            {
                if (units && range.low >= kLeastWhole) [[likely]]
#endif
                {
                    // The step into the first sample carries its residual.
                    const std::uint64_t lag = movingReach(unitsOnGrid(phaseInc_));
                    phase_ = phaseOf(lineCarry<false>(o, m, unitsOf(phase_), du, lag));
                    takeMovingLast(f[m - 1], du[m - 1]);
                    continue;
                }
                Phase ph = phase_;
                for (size_t k = 0; k < m; ++k)
                {
                    const Phase in = phaseInc_;
                    takeFrequency<Waveform::Square>(f[k]);   // the line keeps no normalization
                    const Phase inc = phaseInc_;
                    Phase next = ph + inc;
                    if (next >= 1.0) next -= 1.0;
                    o[k] = static_cast<T>(lineValueStep(ph, inc, in));
                    ph = next;
                }
                phase_ = ph;
                continue;
            }
            size_t k = 0;
            while (k < m)
            {
                if (units)
                {
                    k += lineTableRun<true>(o + k, m - k, f + k, du + k);
                }
                else
                {
                    takeFrequency<Waveform::Square>(f[k]);
                    o[k] = lineTableSample();
                    ++k;
                }
                if (harmonic_) [[unlikely]]
                {
                    renderMovingSamples(o + k, n - i - k, f + k);
                    return;
                }
            }
        }
    }

    /**
     * @brief Back on the correction table for an oscillator copied while it
     *        summed its harmonics, whose copy of the sum's state could not be
     *        allocated. The sum is only ever entered from the table, with no
     *        sync.
     */
    DSPARK_NOINLINE void dropHarmonic() noexcept
    {
        harmonic_ = false;
        special_ = syncOn_;
        refreshBlockPath();
        if (!syncOn_) primeMinBlep();
        markPrimed();
    }

    /// The waveform a run of hard-synced samples plays (see syncStep()): its
    /// Waveform's own number, and one more for the linear triangle.
    static constexpr int kSyncSine = 0;
    static constexpr int kSyncSaw = 1;
    static constexpr int kSyncSquare = 2;
    static constexpr int kSyncTriangle = 3;
    static constexpr int kSyncLine = 4;
    /// Added to a kind under setSyncAntiAliasing(PolyBLEP), whose run takes
    /// the 2-point corrections (see polySyncStep()).
    static constexpr int kSyncPoly = 5;

    /** @brief The waveform hard sync plays as set (see kSyncSine). */
    [[nodiscard]] int syncWave() const noexcept
    {
        static_assert(static_cast<int>(Waveform::Sine) == kSyncSine && static_cast<int>(Waveform::Saw) == kSyncSaw
                      && static_cast<int>(Waveform::Square) == kSyncSquare
                      && static_cast<int>(Waveform::Triangle) == kSyncTriangle, "a kind is its waveform's number");
        return lineOn() ? kSyncLine : static_cast<int>(waveform_);
    }

    /** @brief syncWave(), and kSyncPoly more under setSyncAntiAliasing(PolyBLEP). */
    [[nodiscard]] int syncKind() const noexcept
    {
        const int kind = syncWave();
        return syncPoly() ? kind + kSyncPoly : kind;
    }

    /// What a run of hard-synced samples keeps in registers from one sample
    /// to the next: the two phases and their increments, the analog
    /// triangle's integrator, the correction store's head and end and the
    /// place in the late history. A block copies it from the object once and
    /// back once; getNextSample() does for its one sample.
    struct SyncRun
    {
        Phase phase;      ///< The master's phase.
        Phase slave;      ///< The slave's.
        Phase inc;        ///< The master's increment.
        Phase slaveInc;   ///< The slave's.
        double last;      ///< The analog triangle's integrator (tri_.last).
        int head;         ///< corrHead_.
        int end;          ///< corrEnd_.
        int lateAt;       ///< lateAt_.
    };

    /** @brief The state of a run of the waveform @p Kind, from the object. */
    template <int Kind>
    [[nodiscard]] DSPARK_OSC_INLINE SyncRun beginSyncRun() const noexcept
    {
        SyncRun s;
        s.phase = phase_;
        s.slave = slavePhase_;
        s.inc = phaseInc_;
        s.slaveInc = slaveInc_;
        s.last = 0.0;
        if constexpr (Kind == kSyncTriangle) s.last = tri_.last;
        s.head = corrHead_;
        s.end = corrEnd_;
        s.lateAt = static_cast<int>(lateAt_);
        return s;
    }

    /** @brief The state of a run of the waveform @p Kind, back to the
     *         object (the increments are the setters' to keep). */
    template <int Kind>
    DSPARK_OSC_INLINE void endSyncRun(const SyncRun& s) noexcept
    {
        phase_ = s.phase;
        slavePhase_ = s.slave;
        if constexpr (Kind == kSyncTriangle) tri_.last = s.last;
        corrHead_ = s.head;
        corrEnd_ = s.end;
        if constexpr (Kind == kSyncSine || Kind == kSyncLine) lateAt_ = static_cast<std::uint8_t>(s.lateAt);
    }

    /**
     * @brief A natural edge of the slave, a jump of 2 Sign at the phase
     *        @p at inside the step from @p slaveOld at the increment
     *        @p slaveInc: its correction from store slot @p slot on, when
     *        the edge comes before the master's reset (at @p alphaSync of
     *        the step; 2 for none). On an exact tie the edge wins and the
     *        reset's jump measures zero. A rise and a fall each by a path
     *        of its own (see MinBlepTable::addEdgeAt()).
     * @return The store's end: @p end, or the correction's.
     */
    template <int Sign>
    DSPARK_NOINLINE int syncEdge(int slot, int end, Phase at, Phase slaveOld, Phase slaveInc, Phase alphaSync) noexcept
    {
        const Phase alphaEdge = (at - slaveOld) / slaveInc;
        if (alphaEdge <= alphaSync && alphaEdge <= 1.0)
        {
            // The triangle integrates its discontinuities, so their
            // corrections add up to their totals exactly (see
            // MinBlepTable::addStepAt()).
            MinBlepTable<T>::instance().template addEdgeAt<Sign>(corrBase(), slot, 1.0 - alphaEdge,
                                                                 waveform_ == Waveform::Triangle);
            return slot + kCorrLen;
        }
        return end;
    }

    /**
     * @brief The synced linear triangle's corners inside the slave's step
     *        from @p slaveOld to @p slaveNow (not yet wrapped) that come
     *        before the master's reset (at @p alphaSync of the step; 2 for
     *        none): its slope falls by 8 increments a sample at half the
     *        cycle and rises by as much at the wrap (one of them at most:
     *        the increment is at most half a cycle). Their corrections go
     *        from store slot @p slot on.
     * @return The store's end: @p end, or a correction's.
     */
    DSPARK_NOINLINE int lineSyncCorners(int slot, int end, Phase slaveOld, Phase slaveNow, Phase slaveInc,
                                        Phase alphaSync) noexcept
    {
        const auto& table = MinBlepTable<T>::instance();
        const auto corner = [&](Phase at, T slopeJump) noexcept {
            const Phase alphaEdge = (at - slaveOld) / slaveInc;
            if (alphaEdge <= alphaSync && alphaEdge <= 1.0)
            {
                table.addDelayedRampAt(corrBase(), slot, slopeJump, 1.0 - alphaEdge);
                end = slot + kCorrLen;
            }
        };
        if (slaveOld < 0.5 && slaveNow >= 0.5) corner(0.5, static_cast<T>(-8.0 * slaveInc));
        if (slaveNow >= 1.0) corner(1.0, static_cast<T>(8.0 * slaveInc));
        return end;
    }

    /**
     * @brief The master's reset inside the slave's step from @p slaveOld at
     *        the increment @p slaveInc, at @p alphaSync of the step: the
     *        jump from the slave's value the instant before it (the wrap
     *        folded in) to the freshly seeded phase-0 value, and for the
     *        waveforms read late the kink there too, from store slot
     *        @p slot on.
     * @return The store's end: @p end, or the correction's.
     */
    DSPARK_NOINLINE int syncReset(int slot, int end, Phase slaveOld, Phase slaveInc, Phase alphaSync) noexcept
    {
        Phase atJump = slaveOld + alphaSync * slaveInc;
        atJump -= std::floor(atJump);
        const bool line = lineOn();
        if (waveform_ == Waveform::Sine || line)
        {
            // Jump and kink, against the delayed naive waveform: the
            // sine's slope per sample goes from 2 pi inc cos(2 pi atJump)
            // to 2 pi inc; the linear triangle's to 4 inc from 4 inc
            // (rising) or -4 inc (falling, from half the cycle on).
            const auto& table = MinBlepTable<T>::instance();
            const Phase age = 1.0 - alphaSync;
            T jump, slopeJump;
            if (line)
            {
                jump = static_cast<T>(lineNaive(0.0) - lineNaive(atJump));
                slopeJump = static_cast<T>((atJump < 0.5) ? 0.0 : 8.0 * slaveInc);
            }
            else
            {
                jump = rawSlaveValue(0.0) - rawSlaveValue(atJump);
                slopeJump = static_cast<T>(twoPi<Phase> * slaveInc * (1.0 - std::cos(twoPi<Phase> * atJump)));
            }
            table.addDelayedStepAt(corrBase(), slot, jump, age);
            table.addDelayedRampAt(corrBase(), slot, slopeJump, age);
            return slot + kCorrLen;
        }
        const T jump = rawSlaveValue(0.0) - rawSlaveValue(atJump);
        if (jump != T(0))
        {
            MinBlepTable<T>::instance().addStepAt(corrBase(), slot, jump, 1.0 - alphaSync,
                                                  waveform_ == Waveform::Triangle);
            return slot + kCorrLen;
        }
        return end;
    }

    /**
     * @brief One sample of the hard-synced slave with table-minBLEP
     *        correction, for the waveform @p Kind, on the run's state @p s.
     *
     * The minBLEP kernel is causal (minimum phase): every correction lands at
     * or after its discontinuity, queued into the correction store. That
     * makes event handling purely chronological -- within one sample
     * interval, a natural slave edge happens only if it precedes the master
     * reset, and the reset jump is measured from the slave value at the
     * exact reset instant (which already includes any earlier edge). Nothing
     * has to be predicted before an event or un-queued after one, the
     * failure modes that made the 2-point kernel's bookkeeping delicate.
     *
     * One function to a waveform, with no test of the settings in it, in
     * line in getNextSample()'s sample (syncSample()) and in the loops of
     * the blocks (renderSync(), renderMovingSync()), which keep the state in
     * registers from one sample to the next. What a discontinuity adds lies
     * behind calls that take the values they need: the state's address
     * handed to one would keep the state in memory. A product a loop can
     * work out once is marked as rounded (DSPARK_OSC_ROUNDED) before the sum
     * that takes it, so that the sample and the blocks round alike where a
     * compiler fuses products with sums.
     */
    template <int Kind>
    [[nodiscard]] DSPARK_OSC_INLINE T syncStep(SyncRun& s) noexcept
    {
        // The sine and the linear triangle are read dcDelay() samples late,
        // at the phase the slave had then (see past_), and both their jumps
        // and their kinks are corrected against that.
        constexpr bool late = Kind == kSyncSine || Kind == kSyncLine;

        // --- emit: raw value plus the pending band-limiting correction ------
        T naive;
        if constexpr (Kind == kSyncSine)
            naive = static_cast<T>(fastSin(past_[static_cast<size_t>(s.lateAt)] * twoPi<Phase>));
        else if constexpr (Kind == kSyncLine)
            naive = static_cast<T>(lineNaive(past_[static_cast<size_t>(s.lateAt)]));
        else if constexpr (Kind == kSyncSaw)
            naive = static_cast<T>(2.0 * s.slave - 1.0);
        else if constexpr (Kind == kSyncSquare)
            naive = (s.slave < pulseWidth_) ? T(1) : T(-1);
        else
            naive = (s.slave < 0.5) ? T(1) : T(-1);

        // The correction pending for this sample, its slot zeroed as it is
        // read (see takeCorrection()).
        T pending = T(0);
        if (s.end != 0)
        {
            const auto slot = static_cast<size_t>(s.head);
            pending = corr_[slot];
            corr_[slot] = T(0);
            s.head += 1;
            if (s.head >= std::min(s.end, kCorrHeadEnd)) [[unlikely]]
            {
                corrHead_ = s.head;
                corrEnd_ = s.end;
                settleCorrections();
                s.head = corrHead_;
                s.end = corrEnd_;
            }
        }
        const T raw = naive + pending;

        T out = raw;
        if constexpr (Kind == kSyncSaw)
        {
            // Ramp aligned with the minBLEP delay (see nextMinBlepSample()).
            Phase ramp = 2.0 * s.slaveInc * blepDelay_;
            DSPARK_OSC_ROUNDED(ramp);
            out -= static_cast<T>(ramp);
        }
        else if constexpr (Kind == kSyncSquare)
        {
            out -= pulseDc_;   // the free-running pulse's DC (see setPulseWidth())
        }
        else if constexpr (Kind == kSyncTriangle)
        {
            // Feed the integrator with the duty-compensated square: the synced
            // square has inherent DC (see updatePhaseInc) and the integrator's
            // unity DC gain times triNorm_ would turn it into a large offset
            // (+0.45 measured at ratio 2.7 without compensation). What the
            // integrator keeps is rounded before the sum: the drive's
            // product alone may be fused with it.
            const double inc = static_cast<double>(s.slaveInc);
            double kept = (1.0 - inc) * s.last;
            DSPARK_OSC_ROUNDED(kept);
            s.last = inc * (static_cast<double>(raw) - static_cast<double>(syncSquareDc_)) + kept;
            out = static_cast<T>(s.last) * triNorm_;
        }

        // --- advance both phases; schedule corrections in time order --------
        const Phase masterOld = s.phase;
        const Phase slaveOld = s.slave;
        s.phase += s.inc;
        s.slave += s.slaveInc;

        const bool masterWrap = s.phase >= 1.0;
        const Phase alphaSync = masterWrap ? (1.0 - masterOld) / s.inc : 2.0;

        if constexpr (late)
        {
            // The slave lateSpot() of the way through this step, which the
            // sample kLineLateWhole + 1 from this one reads: before the
            // master's reset from the phase the step started at, from the
            // reset on from its zero, at this step's increment either way.
            // A pitch or a ratio that moves is read late as it was played.
            const Phase spot = lateSpot();
            Phase ahead = spot * s.slaveInc;
            DSPARK_OSC_ROUNDED(ahead);
            Phase at = (spot < alphaSync) ? slaveOld + ahead : (spot - alphaSync) * s.slaveInc;
            if (at >= 1.0) at -= 1.0;
            past_[static_cast<size_t>(s.lateAt)] = at;
            s.lateAt = (s.lateAt + 1) & kLineLateWhole;
        }

        // Natural slave edge inside this interval (at most one: the slave's
        // increment is clamped to 0.5). It only happens if the reset does
        // not pre-empt it; on an exact tie the edge wins and the reset jump
        // measures zero.
        if constexpr (Kind == kSyncLine)
        {
            if ((slaveOld < 0.5 && s.slave >= 0.5) || s.slave >= 1.0)
                s.end = lineSyncCorners(s.head, s.end, slaveOld, s.slave, s.slaveInc, alphaSync);
        }
        else if constexpr (Kind == kSyncSquare || Kind == kSyncTriangle)
        {
            // Falling edge, wrap, and (narrow pulse) the next falling edge,
            // in time order; the symmetric square crosses at most one.
            Phase edge = 0.5;
            if constexpr (Kind == kSyncSquare) edge = static_cast<Phase>(pulseWidth_);
            if (slaveOld < edge && s.slave >= edge)
                s.end = syncEdge<-1>(s.head, s.end, edge, slaveOld, s.slaveInc, alphaSync);
            if (s.slave >= 1.0)
            {
                s.end = syncEdge<1>(s.head, s.end, 1.0, slaveOld, s.slaveInc, alphaSync);
                if (s.slave >= 1.0 + edge)
                    s.end = syncEdge<-1>(s.head, s.end, 1.0 + edge, slaveOld, s.slaveInc, alphaSync);
            }
        }
        else if constexpr (Kind == kSyncSaw)
        {
            // The saw falls by 2 at its wrap.
            if (s.slave >= 1.0) s.end = syncEdge<-1>(s.head, s.end, 1.0, slaveOld, s.slaveInc, alphaSync);
        }
        if (s.slave >= 1.0) s.slave -= 1.0;

        if (masterWrap)
        {
            s.end = syncReset(s.head, s.end, slaveOld, s.slaveInc, alphaSync);
            s.phase -= 1.0;
            s.slave = (s.phase / std::max(s.inc, 1e-12)) * s.slaveInc;
            s.slave -= std::floor(s.slave);
        }
        return out;
    }

    /** @brief getNextSample() under hard sync for the waveform @p Kind: one
     *         step on the object's state. */
    template <int Kind>
    [[nodiscard]] DSPARK_NOINLINE T syncSample() noexcept
    {
        SyncRun s = beginSyncRun<Kind>();
        const T value = syncStep<Kind>(s);
        endSyncRun<Kind>(s);
        return value;
    }

    /** @brief getNextSample() under hard sync, and for the linear triangle
     *         without it (see nextSpecialSample()): out of line, one call in
     *         getNextSample()'s loop that goes on to the waveform's own
     *         function. */
    [[nodiscard]] DSPARK_NOINLINE T nextSyncSample() noexcept
    {
        // Hard sync with the table by one comparison of a byte kept with the
        // settings (syncPath_) in memory, as the sync flag alone was tested
        // before setSyncAntiAliasing(): a second test here cost 4 to 8 % of a
        // low note one sample at a time on x64, the byte kept in a register
        // for a second use 3 to 5 % of the synced linear triangle, and five
        // more cases in the switch made GCC jump through a table on every
        // sample. The table's way is the body of the test, so that MSVC
        // places it straight after the comparison (as the rare ways behind
        // it, it jumped to the table's way on every sample: 3 to 7 % of a
        // synced note one sample at a time). The special way without sync
        // (the linear triangle, see nextSpecialSample()) is told from the
        // 2-point corrections by the sync flag itself, here: behind one more
        // call it cost the linear triangle 6 % of a low note, and with this
        // test as a single jump to nextLineSample(), which then told the two
        // apart, the synced triangle lost 2 to 3 % one sample at a time on
        // MSVC.
        if (syncPath_ == kSyncPathTable) [[likely]]
        {
            switch (syncWave())
            {
                case kSyncSaw:      return syncSample<kSyncSaw>();
                case kSyncSquare:   return syncSample<kSyncSquare>();
                case kSyncTriangle: return syncSample<kSyncTriangle>();
                case kSyncLine:     return syncSample<kSyncLine>();
                default:            return syncSample<kSyncSine>();
            }
        }
        if (!syncOn_) return nextLineSample();
        return nextPolySyncSample();
    }

    /** @brief nextSyncSample() under setSyncAntiAliasing(PolyBLEP). */
    [[nodiscard]] DSPARK_NOINLINE T nextPolySyncSample() noexcept
    {
        switch (syncWave())
        {
            case kSyncSaw:      return polySyncSample<kSyncSaw>();
            case kSyncSquare:   return polySyncSample<kSyncSquare>();
            case kSyncTriangle: return polySyncSample<kSyncTriangle>();
            case kSyncLine:     return polySyncSample<kSyncLine>();
            default:            return polySyncSample<kSyncSine>();
        }
    }

    /** @brief processBlock() under hard sync for the waveform @p Kind: what
     *         getNextSample() returns for each sample, bit for bit, the
     *         run's state in registers throughout. */
    template <int Kind>
    DSPARK_NOINLINE void renderSync(T* out, size_t n) noexcept
    {
        SyncRun s = beginSyncRun<Kind>();
        for (size_t i = 0; i < n; ++i)
            out[i] = syncStep<Kind>(s);
        endSyncRun<Kind>(s);
    }

    /** @brief processBlock() under hard sync (see renderSync()). */
    void renderSyncBlock(T* out, size_t n) noexcept
    {
        switch (syncKind())
        {
            case kSyncSaw:                  renderSync<kSyncSaw>(out, n); return;
            case kSyncSquare:               renderSync<kSyncSquare>(out, n); return;
            case kSyncTriangle:             renderSync<kSyncTriangle>(out, n); return;
            case kSyncLine:                 renderSync<kSyncLine>(out, n); return;
            case kSyncPoly + kSyncSine:     renderPolySync<kSyncSine>(out, n); return;
            case kSyncPoly + kSyncSaw:      renderPolySync<kSyncSaw>(out, n); return;
            case kSyncPoly + kSyncSquare:   renderPolySync<kSyncSquare>(out, n); return;
            case kSyncPoly + kSyncTriangle: renderPolySync<kSyncTriangle>(out, n); return;
            case kSyncPoly + kSyncLine:     renderPolySync<kSyncLine>(out, n); return;
            default:                        renderSync<kSyncSine>(out, n); return;
        }
    }

    /**
     * @brief processBlock() with frequencies under hard sync for the
     *        waveform @p Kind: what setFrequency(frequencies[i]) followed by
     *        getNextSample() returns for each sample, bit for bit, and the
     *        state they leave, the run's state in registers throughout.
     *
     * Each sample takes its increments as setFrequency() works them out
     * (see updatePhaseInc() and updateSync()); what only the object's later
     * use reads of them is written once, after the last sample. A pitch of
     * zero ends the sync: the run stops before that sample, which
     * setFrequency() and getNextSample() then take.
     * @return The samples written: @p n, or those before a pitch of zero.
     */
    template <int Kind>
    [[nodiscard]] DSPARK_NOINLINE size_t renderMovingSync(T* out, size_t n, const T* frequencies) noexcept
    {
        SyncRun s = beginSyncRun<Kind>();
        const Phase ratio = static_cast<Phase>(syncRatio_);
        T frequency = frequency_;
        size_t i = 0;
        for (; i < n; ++i)
        {
            const T asked = frequencies[i];
            // A NaN keeps the frequency before it, as setFrequency() does.
            if (asked == asked)
            {
                const T clamped = std::clamp(asked, T(0), nyquist_);
                const Phase inc = toGrid(std::min(static_cast<Phase>(clamped) * invSampleRate_, 0.5));
                if (!(inc > 0.0)) [[unlikely]] break;
                [[maybe_unused]] const Phase held = s.inc;
                frequency = clamped;
                s.inc = inc;
                s.slaveInc = std::min(inc * ratio, 0.5);
                if constexpr (Kind == kSyncTriangle || Kind == kSyncLine)
                {
                    // The Triangle's part of a change of pitch (see
                    // updateSync() and moveTriangle()): the synced square's
                    // DC for the integrator, the normalization at the
                    // slave's increment and the state ready for two chains.
                    if constexpr (Kind == kSyncTriangle) syncSquareDc_ = syncSquareDc(inc, s.slaveInc);
                    updateTriNormAt(s.slaveInc, antiAliasing_ == AntiAliasing::PolyBLEP && !lineShape_);
                    if (triangleSingle(held, antiAliasing_) && !triangleSingle(inc, antiAliasing_)) [[unlikely]]
                    {
                        if constexpr (Kind == kSyncTriangle) tri_.last = s.last;
                        tri_.align(inc);
                    }
                }
            }
            out[i] = syncStep<Kind>(s);
        }
        endSyncRun<Kind>(s);
        // What setFrequency() leaves besides: pure functions of the last
        // frequency taken (the linear triangle keeps the square's DC
        // current without reading it).
        frequency_ = frequency;
        phaseInc_ = s.inc;
        slaveInc_ = s.slaveInc;
        sawDelay_ = static_cast<T>(2.0 * s.inc * blepDelay_);
        if constexpr (Kind == kSyncLine) syncSquareDc_ = syncSquareDc(s.inc, s.slaveInc);
        return i;
    }

    /** @brief processBlock() with frequencies under hard sync (see
     *         renderMovingSync()). */
    [[nodiscard]] size_t renderMovingSyncBlock(T* out, size_t n, const T* frequencies) noexcept
    {
        switch (syncKind())
        {
            case kSyncSaw:                  return renderMovingSync<kSyncSaw>(out, n, frequencies);
            case kSyncSquare:               return renderMovingSync<kSyncSquare>(out, n, frequencies);
            case kSyncTriangle:             return renderMovingSync<kSyncTriangle>(out, n, frequencies);
            case kSyncLine:                 return renderMovingSync<kSyncLine>(out, n, frequencies);
            case kSyncPoly + kSyncSine:     return renderMovingPolySync<kSyncSine>(out, n, frequencies);
            case kSyncPoly + kSyncSaw:      return renderMovingPolySync<kSyncSaw>(out, n, frequencies);
            case kSyncPoly + kSyncSquare:   return renderMovingPolySync<kSyncSquare>(out, n, frequencies);
            case kSyncPoly + kSyncTriangle: return renderMovingPolySync<kSyncTriangle>(out, n, frequencies);
            case kSyncPoly + kSyncLine:     return renderMovingPolySync<kSyncLine>(out, n, frequencies);
            default:                        return renderMovingSync<kSyncSine>(out, n, frequencies);
        }
    }

    /// The 2-point corrections of the discontinuities inside one step of the
    /// slave under PolyBLEP: what the sample at the start of the step takes
    /// and what the sample at its end takes (see polySyncStep()).
    struct PolyPair
    {
        Phase before;
        Phase after;
    };

    /** @brief The corrections @p a and @p b together. */
    [[nodiscard]] static DSPARK_OSC_INLINE PolyPair polySum(PolyPair a, PolyPair b) noexcept
    {
        return { a.before + b.before, a.after + b.after };
    }

    /**
     * @brief The 2-point correction of a jump @p jump at @p alpha of a step
     *        (in (0, 1]): the jump through the triangular kernel two samples
     *        wide, less the jump itself, at the two samples that bound the
     *        step. With t = 1 - alpha, the time from the jump to the second:
     *        jump t^2 / 2 at the first and -jump (1 - t)^2 / 2 at the second
     *        (polyBlep()'s residual). The two add up to jump (t - 1/2) for any
     *        place of the jump, so the integral of a corrected square (the
     *        synced triangle) takes every jump alike.
     */
    [[nodiscard]] static DSPARK_OSC_INLINE PolyPair polyJump(Phase jump, Phase alpha) noexcept
    {
        const Phase half = 0.5 * jump;
        const Phase t = 1.0 - alpha;
        Phase early = t * t;
        DSPARK_OSC_ROUNDED(early);
        Phase late = alpha * alpha;
        DSPARK_OSC_ROUNDED(late);
        return { half * early, -(half * late) };
    }

    /**
     * @brief The 2-point correction of a change @p slope of the slope (per
     *        sample) at @p alpha of a step: the corner through the parabolic
     *        kernel 3/4 (1 - x^2) two samples wide, less the corner itself,
     *        the PolyBLAMP the free-running linear triangle takes. With
     *        t = 1 - alpha: slope t^3 (4 - t) / 16 at the first sample and
     *        slope (1 - t)^3 (3 + t) / 16 at the second.
     */
    [[nodiscard]] static DSPARK_OSC_INLINE PolyPair polyKink(Phase slope, Phase alpha) noexcept
    {
        const Phase t = 1.0 - alpha;
        Phase early = t * t;
        DSPARK_OSC_ROUNDED(early);
        early *= t;
        DSPARK_OSC_ROUNDED(early);
        Phase late = alpha * alpha;
        DSPARK_OSC_ROUNDED(late);
        late *= alpha;
        DSPARK_OSC_ROUNDED(late);
        const Phase scale = 0.0625 * slope;
        return { scale * early * (4.0 - t), scale * late * (3.0 + t) };
    }

    /**
     * @brief polySyncStep()'s natural edge of the slave, a jump of 2 Sign at
     *        the phase @p at inside the step from @p slaveOld at the increment
     *        @p slaveInc: its correction when the edge comes before the
     *        master's reset (at @p alphaSync of the step; 2 for none), none
     *        otherwise. On an exact tie the edge wins and the reset's jump
     *        measures zero. A rise and a fall each by a call of its own (see
     *        syncEdge()).
     */
    template <int Sign>
    [[nodiscard]] DSPARK_NOINLINE static PolyPair polySyncEdge(Phase at, Phase slaveOld, Phase slaveInc,
                                                               Phase alphaSync) noexcept
    {
        const Phase alphaEdge = (at - slaveOld) / slaveInc;
        if (alphaEdge <= alphaSync && alphaEdge <= 1.0) return polyJump(2.0 * Sign, alphaEdge);
        return { 0.0, 0.0 };
    }

    /**
     * @brief polySyncStep()'s corners of the linear triangle inside the
     *        slave's step from @p slaveOld to @p slaveNow (not yet wrapped)
     *        that come before the master's reset (at @p alphaSync of the
     *        step; 2 for none): its slope falls by 8 increments a sample at
     *        half the cycle and rises by as much at the wrap (see
     *        lineSyncCorners()).
     */
    [[nodiscard]] DSPARK_NOINLINE static PolyPair polyLineCorners(Phase slaveOld, Phase slaveNow, Phase slaveInc,
                                                                  Phase alphaSync) noexcept
    {
        PolyPair c { 0.0, 0.0 };
        const Phase turn = 8.0 * slaveInc;
        if (slaveOld < 0.5 && slaveNow >= 0.5)
        {
            const Phase alphaEdge = (0.5 - slaveOld) / slaveInc;
            if (alphaEdge <= alphaSync && alphaEdge <= 1.0) c = polyKink(-turn, alphaEdge);
        }
        if (slaveNow >= 1.0)
        {
            const Phase alphaEdge = (1.0 - slaveOld) / slaveInc;
            if (alphaEdge <= alphaSync && alphaEdge <= 1.0)
            {
                const PolyPair r = polyKink(turn, alphaEdge);
                c.before += r.before;
                c.after += r.after;
            }
        }
        return c;
    }

    /**
     * @brief polySyncStep()'s master reset inside the slave's step from
     *        @p slaveOld at the increment @p slaveInc, at @p alphaSync of the
     *        step: the jump from the slave's value the instant before it (the
     *        wrap folded in) to its value at phase 0 and, for the sine and
     *        the linear triangle, the change of slope there too (see
     *        syncReset()).
     */
    template <int Kind>
    [[nodiscard]] DSPARK_NOINLINE PolyPair polySyncReset(Phase slaveOld, Phase slaveInc, Phase alphaSync) const noexcept
    {
        Phase atJump = slaveOld + alphaSync * slaveInc;
        atJump -= std::floor(atJump);
        if constexpr (Kind == kSyncSine || Kind == kSyncLine)
        {
            // The sine's slope per sample goes from 2 pi inc cos(2 pi atJump)
            // to 2 pi inc; the linear triangle's to 4 inc from 4 inc (rising)
            // or -4 inc (falling, from half the cycle on).
            Phase jump, slope;
            if constexpr (Kind == kSyncLine)
            {
                jump = lineNaive(0.0) - lineNaive(atJump);
                slope = (atJump < 0.5) ? 0.0 : 8.0 * slaveInc;
            }
            else
            {
                jump = -fastSin(atJump * twoPi<Phase>);
                slope = twoPi<Phase> * slaveInc * (1.0 - std::cos(twoPi<Phase> * atJump));
            }
            PolyPair c = polyJump(jump, alphaSync);
            const PolyPair r = polyKink(slope, alphaSync);
            c.before += r.before;
            c.after += r.after;
            return c;
        }
        else
        {
            Phase jump;
            if constexpr (Kind == kSyncSaw)
                jump = -1.0 - (2.0 * atJump - 1.0);
            else if constexpr (Kind == kSyncSquare)
                jump = (atJump < static_cast<Phase>(pulseWidth_)) ? 0.0 : 2.0;
            else
                jump = (atJump < 0.5) ? 0.0 : 2.0;
            if (jump == 0.0) return { 0.0, 0.0 };
            return polyJump(jump, alphaSync);
        }
    }

    /**
     * @brief One sample of the hard-synced slave under PolyBLEP, for the
     *        waveform @p Kind (kSyncSine to kSyncLine), on the run's state
     *        @p s and the correction @p carry the sample takes from the step
     *        before it.
     *
     * The same events as syncStep() (the slave's own edges and corners, in
     * time order, then the master's reset), each corrected by the 2-point
     * kernel of the free-running waveforms under PolyBLEP: a jump by the
     * triangular kernel, a change of slope by the parabolic one. That kernel
     * reaches one sample on each side of the event, so the sample emitted
     * takes the corrections of the step that starts at it (its increment is
     * known then, a pitch moved every sample included), and the sample after
     * it takes the rest (@p carry). Nothing is read late, and nothing goes
     * through the correction store: every waveform is its own value at the
     * sample plus at most two corrections. What a discontinuity adds lies
     * behind calls, which give the sample and the blocks the same rounding.
     */
    template <int Kind>
    [[nodiscard]] DSPARK_OSC_INLINE T polySyncStep(SyncRun& s, Phase& carry) noexcept
    {
        Phase naive;
        if constexpr (Kind == kSyncSine)
            naive = fastSin(s.slave * twoPi<Phase>);
        else if constexpr (Kind == kSyncLine)
            naive = lineNaive(s.slave);
        else if constexpr (Kind == kSyncSaw)
            naive = 2.0 * s.slave - 1.0;
        else if constexpr (Kind == kSyncSquare)
            naive = (s.slave < static_cast<Phase>(pulseWidth_)) ? 1.0 : -1.0;
        else
            naive = (s.slave < 0.5) ? 1.0 : -1.0;

        // --- advance both phases; the corrections in time order ------------
        const Phase masterOld = s.phase;
        const Phase slaveOld = s.slave;
        s.phase += s.inc;
        s.slave += s.slaveInc;

        const bool masterWrap = s.phase >= 1.0;
        const Phase alphaSync = masterWrap ? (1.0 - masterOld) / s.inc : 2.0;

        // The corrections of the step: no lambda that takes them by
        // reference, which a compiler may leave out of line and so keep them
        // in memory.
        PolyPair c { 0.0, 0.0 };
        if constexpr (Kind == kSyncLine)
        {
            if ((slaveOld < 0.5 && s.slave >= 0.5) || s.slave >= 1.0)
                c = polyLineCorners(slaveOld, s.slave, s.slaveInc, alphaSync);
        }
        else if constexpr (Kind == kSyncSquare || Kind == kSyncTriangle)
        {
            // Falling edge, wrap, and (narrow pulse) the next falling edge,
            // in time order; the symmetric square crosses at most one.
            Phase edge = 0.5;
            if constexpr (Kind == kSyncSquare) edge = static_cast<Phase>(pulseWidth_);
            if (slaveOld < edge && s.slave >= edge) c = polySyncEdge<-1>(edge, slaveOld, s.slaveInc, alphaSync);
            if (s.slave >= 1.0)
            {
                c = polySum(c, polySyncEdge<1>(1.0, slaveOld, s.slaveInc, alphaSync));
                if (s.slave >= 1.0 + edge) c = polySum(c, polySyncEdge<-1>(1.0 + edge, slaveOld, s.slaveInc, alphaSync));
            }
        }
        else if constexpr (Kind == kSyncSaw)
        {
            // The saw falls by 2 at its wrap.
            if (s.slave >= 1.0) c = polySyncEdge<-1>(1.0, slaveOld, s.slaveInc, alphaSync);
        }
        if (s.slave >= 1.0) s.slave -= 1.0;

        if (masterWrap)
        {
            c = polySum(c, polySyncReset<Kind>(slaveOld, s.slaveInc, alphaSync));
            s.phase -= 1.0;
            s.slave = (s.phase / std::max(s.inc, 1e-12)) * s.slaveInc;
            s.slave -= std::floor(s.slave);
        }

        const Phase raw = naive + carry + c.before;
        carry = c.after;
        if constexpr (Kind == kSyncSquare)
        {
            return static_cast<T>(raw - static_cast<Phase>(pulseDc_));   // the free-running pulse's DC
        }
        else if constexpr (Kind == kSyncTriangle)
        {
            // The integrator takes the corrected square less its duty's DC
            // (see syncStep()); what it keeps is rounded before the sum.
            const double inc = static_cast<double>(s.slaveInc);
            double kept = (1.0 - inc) * s.last;
            DSPARK_OSC_ROUNDED(kept);
            s.last = inc * (raw - syncSquareDc_) + kept;
            return static_cast<T>(s.last) * triNorm_;
        }
        else
        {
            return static_cast<T>(raw);
        }
    }

    /** @brief getNextSample() under hard sync and PolyBLEP for the waveform
     *         @p Kind: one step on the object's state. */
    template <int Kind>
    [[nodiscard]] DSPARK_NOINLINE T polySyncSample() noexcept
    {
        SyncRun s = beginSyncRun<Kind>();
        Phase carry = polyCarry_;
        const T value = polySyncStep<Kind>(s, carry);
        polyCarry_ = carry;
        endSyncRun<Kind>(s);
        return value;
    }

    /** @brief processBlock() under hard sync and PolyBLEP for the waveform
     *         @p Kind: what getNextSample() returns for each sample, bit for
     *         bit, the run's state in registers throughout. */
    template <int Kind>
    DSPARK_NOINLINE void renderPolySync(T* out, size_t n) noexcept
    {
        SyncRun s = beginSyncRun<Kind>();
        Phase carry = polyCarry_;
        for (size_t i = 0; i < n; ++i)
            out[i] = polySyncStep<Kind>(s, carry);
        polyCarry_ = carry;
        endSyncRun<Kind>(s);
    }

    /** @brief processBlock() with frequencies under hard sync and PolyBLEP
     *         for the waveform @p Kind (see renderMovingSync()).
     *  @return The samples written: @p n, or those before a pitch of zero. */
    template <int Kind>
    [[nodiscard]] DSPARK_NOINLINE size_t renderMovingPolySync(T* out, size_t n, const T* frequencies) noexcept
    {
        SyncRun s = beginSyncRun<Kind>();
        Phase carry = polyCarry_;
        const Phase ratio = static_cast<Phase>(syncRatio_);
        T frequency = frequency_;
        size_t i = 0;
        for (; i < n; ++i)
        {
            const T asked = frequencies[i];
            // A NaN keeps the frequency before it, as setFrequency() does.
            if (asked == asked)
            {
                const T clamped = std::clamp(asked, T(0), nyquist_);
                const Phase inc = toGrid(std::min(static_cast<Phase>(clamped) * invSampleRate_, 0.5));
                if (!(inc > 0.0)) [[unlikely]] break;
                [[maybe_unused]] const Phase held = s.inc;
                frequency = clamped;
                s.inc = inc;
                s.slaveInc = std::min(inc * ratio, 0.5);
                if constexpr (Kind == kSyncTriangle || Kind == kSyncLine)
                {
                    // The Triangle's part of a change of pitch (see
                    // renderMovingSync()).
                    if constexpr (Kind == kSyncTriangle) syncSquareDc_ = syncSquareDc(inc, s.slaveInc);
                    updateTriNormAt(s.slaveInc, antiAliasing_ == AntiAliasing::PolyBLEP && !lineShape_);
                    if (triangleSingle(held, antiAliasing_) && !triangleSingle(inc, antiAliasing_)) [[unlikely]]
                    {
                        if constexpr (Kind == kSyncTriangle) tri_.last = s.last;
                        tri_.align(inc);
                    }
                }
            }
            out[i] = polySyncStep<Kind>(s, carry);
        }
        polyCarry_ = carry;
        endSyncRun<Kind>(s);
        // What setFrequency() leaves besides (see renderMovingSync()).
        frequency_ = frequency;
        phaseInc_ = s.inc;
        slaveInc_ = s.slaveInc;
        sawDelay_ = static_cast<T>(2.0 * s.inc * blepDelay_);
        if constexpr (Kind == kSyncLine) syncSquareDc_ = syncSquareDc(s.inc, s.slaveInc);
        return i;
    }

    /**
     * @brief Queues the minBLEP residual of one discontinuity into the ring.
     * @param jump Signed discontinuity amplitude (new value minus old value).
     * @param frac Time from the event to the next output sample, in samples:
     *             `1 - alpha` of an event inside the just-finished interval
     *             (in [0, 1)), or an older event's age when priming the ring.
     */
    void scheduleMinBlep(T jump, Phase frac) noexcept
    {
        scheduleMinBlepAt(corrHead_, jump, frac);
    }

    /** @brief scheduleMinBlep() from store slot @p slot on (the head's, or
     *         one ahead of it when processBlock() queues a stretch's
     *         corrections before writing its samples). */
    DSPARK_NOINLINE void scheduleMinBlepAt(int slot, T jump, Phase frac) noexcept
    {
        MinBlepTable<T>::instance().addStepAt(corrBase(), slot, jump, frac, waveform_ == Waveform::Triangle);
        corrEnd_ = slot + kCorrLen;
    }

    /** @brief scheduleMinBlepAt() for a jump of 2 Sign, inside its caller:
     *         a discontinuity of the per-sample path is then two calls away
     *         from its kernel, the function that handles the interval and
     *         the kernel itself. */
    template <int Sign>
    DSPARK_OSC_INLINE void addMinBlepAt(int slot, Phase frac) noexcept
    {
        // The store is linear from its head (see corr_): one contiguous run.
        // The triangle integrates its discontinuities, so their corrections
        // add up to their totals exactly (see MinBlepTable::addStepAt()).
        // A rise and a fall each by a path of its own (see addEdgeAt()).
        MinBlepTable<T>::instance().template addEdgeAt<Sign>(corrBase(), slot, frac, waveform_ == Waveform::Triangle);
        corrEnd_ = slot + kCorrLen;
    }

    /** @brief The store's slot 0 (see corr_). */
    [[nodiscard]] T* corrBase() noexcept { return corr_.data(); }

    /** @brief The correction pending for the sample being emitted (0 when
     *         none is), moving on to the next sample's. */
    [[nodiscard]] DSPARK_OSC_INLINE T takeCorrection() noexcept
    {
        if (corrEnd_ == 0) return T(0);
        // The slot is zeroed as it is read, so a store read this way alone
        // needs no clearing at its end (see settleCorrections()).
        const auto slot = static_cast<size_t>(corrHead_);
        const T value = corr_[slot];
        corr_[slot] = T(0);
        corrHead_ += 1;
        if (corrHead_ >= std::min(corrEnd_, kCorrHeadEnd)) [[unlikely]] settleCorrections();
        return value;
    }

    /** @brief Moves the head past @p count slots that processBlock() read
     *         (and left as they were). */
    DSPARK_OSC_INLINE void advanceCorrections(int count) noexcept
    {
        storeRead_ = true;
        corrHead_ += count;
        if (corrHead_ >= std::min(corrEnd_, kCorrHeadEnd)) [[unlikely]] settleCorrections();
    }

    /**
     * @brief Brings the store back to its start once the head has reached
     *        the end of the pending corrections (none left: the slots used
     *        are cleared) or the second half of the store (the pending ones
     *        move back with it, by whole groups, and the slots they leave
     *        are cleared).
     */
    DSPARK_NOINLINE void settleCorrections() noexcept
    {
        // Whole groups, as the kernels wrote them.
        constexpr int kGroup = kCorrMargin;
        T* const base = corrBase();
        const int left = corrEnd_ - corrHead_;
        if (left > 0)
        {
            const int shift = corrHead_ & ~(kGroup - 1);
            detail::moveBackBlepStore(base, shift, (corrEnd_ - shift + kGroup - 1) & ~(kGroup - 1));
            corrHead_ -= shift;
            corrEnd_ -= shift;
        }
        else
        {
            // Slots one sample read are zero already; those a block read
            // are not.
            if (storeRead_) detail::clearBlepStore(base, (std::max(corrEnd_, 0) + kGroup - 1) & ~(kGroup - 1));
            storeRead_ = false;
            corrHead_ = 0;
            corrEnd_ = 0;
        }
    }

    /** @brief Drops every pending correction. */
    void clearCorrections() noexcept
    {
        if (corrEnd_ != 0)
            detail::clearBlepStore(corrBase(), (corrEnd_ + kCorrMargin - 1) & ~(kCorrMargin - 1));
        storeRead_ = false;
        corrHead_ = 0;
        corrEnd_ = 0;
    }

    /**
     * @brief Samples per cycle, 1 / increment, for the edge times.
     *
     * A division, kept until the increment changes: a steady pitch pays it
     * once, and a pitch that moves every sample pays it only at its edges.
     */
    [[nodiscard]] Phase samplesPerCycle() noexcept
    {
        if (perCycleInc_ != phaseInc_) [[unlikely]] refreshPerCycle();
        return perCycle_;
    }

    /** @brief What is kept per increment: samplesPerCycle() and the
     *         multiples of the increment, in grid units, that the block
     *         kernels start their phase lanes from. */
    DSPARK_NOINLINE void refreshPerCycle() noexcept
    {
        perCycleInc_ = phaseInc_;
#if defined(DSPARK_OSC_NEON_LIMITS)
        // Keep the reciprocal behind the test. The step also feeds the
        // lane offsets, so a change of pitch needs only one copy of it.
        Phase step = phaseInc_;
        if (step > 0.0)
        {
            DSPARK_OSC_ROUNDED(step);
            perCycle_ = 1.0 / step;
        }
        else perCycle_ = 0.0;
        const std::uint64_t du = unitsOf(step);
#else
        // A stopped saw can still empty the correction store. Keep the
        // reciprocal behind its test even if the compiler uses a select.
        if (phaseInc_ > 0.0)
        {
            Phase divisor = phaseInc_;
            DSPARK_OSC_ROUNDED(divisor);
            perCycle_ = 1.0 / divisor;
        }
        else perCycle_ = 0.0;
        const std::uint64_t du = unitsOf(phaseInc_);
#endif
        for (size_t k = 0; k < laneSteps_.size(); ++k)
            laneSteps_[k] = static_cast<std::uint64_t>(k) * du;
    }

    /**
     * @brief Re-phases the sync slave coherently from the master phase and
     *        discards any pending minBLEP corrections.
     *
     * Called when sync (re-)engages or the phase is forced: leftover ring
     * corrections belong to a stream that no longer exists, and the slave
     * phase must match where it would be had sync been running since the
     * last master reset.
     */
    void reseedSlave() noexcept
    {
        const Phase r = slaveInc_ / std::max(phaseInc_, 1e-12);
        slavePhase_ = phase_ * r;
        slavePhase_ -= std::floor(slavePhase_);
        clearCorrections();
        polyCarry_ = 0.0;
        seedSyncPast();
    }

    /** @brief Whether hard sync reads the waveform dcDelay() samples late:
     *         the sine and the linear triangle (see syncStep()). */
    [[nodiscard]] bool lateOnSync() const noexcept { return waveform_ == Waveform::Sine || lineOn(); }

    /**
     * @brief How far through a step of the slave, from its start, the
     *        instant lies that the sample kLineLateWhole + 1 from that step's
     *        reads: that sample reads blepDelay_ samples back.
     *
     * The minimum-phase ramp correction settles only against a waveform that
     * is that much late, so the synced sine and linear triangle are read at
     * the phase the slave had at that instant. Every step works the phase of
     * its own instant out, with its own increment and on its own side of the
     * master's reset, and keeps it in past_ for the sample that reads it
     * (see syncStep()): no late sample takes the increment or the
     * ratio of a later one. An oscillator that was never prepared has no
     * delay yet and reads the end of the step.
     */
    [[nodiscard]] Phase lateSpot() const noexcept
    {
        const Phase spot = static_cast<Phase>(kLineLateWhole + 1) - blepDelay_;
        return (spot < 1.0) ? spot : 1.0;
    }

    /** @brief The history the synced sine and linear triangle read late (see
     *         lateSpot()), for a slave that reached its phase at its
     *         increment with no reset on the way: the start of a stream, or
     *         of a waveform read late. The sample @c k from now reads the
     *         slave blepDelay_ - k samples ago. */
    void seedSyncPast() noexcept
    {
        static_assert(kLineLateWhole + 1 == 4, "past_ is a ring of four, lateAt_ its place");
        lateAt_ = 0;
        // blepDelay_, as the steps take it (see lateSpot()).
        const Phase back = static_cast<Phase>(kLineLateWhole + 1) - lateSpot();
        for (std::size_t k = 0; k < past_.size(); ++k)
        {
            Phase ph = slavePhase_ - slaveInc_ * (back - static_cast<Phase>(k));
            ph -= std::floor(ph);
            past_[k] = ph;
        }
    }

    /**
     * @brief Computes the PolyBLEP residual.
     * @param phase The current oscillator phase [0, 1).
     * @param inc The phase increment per sample. Must be <= 0.5 (enforced by
     *            updatePhaseInc) or the two correction branches would overlap.
     * @return The polynomial correction value.
     */
    static DSPARK_OSC_MSVC_INLINE Phase polyBlep(Phase phase, Phase inc) noexcept
    {
#if defined(DSPARK_OSC_APPLE_KERNELS)
        // Each square fused with the sum after it, whatever the flags: what
        // Clang makes of the expressions below by default, and what the
        // vector kernels compute (written as fused calls instead, the branches
        // around them compiled otherwise and cost a tenth more on Apple's
        // cores).
  #pragma clang fp contract(on)
#endif
        if (inc < 1e-10) [[unlikely]] return 0.0;

        // On x86 the square is rounded on its own, as the vector kernels of
        // processBlock() (detail/PolyBlepKernels.inl) round it: a compiler
        // with a fused multiply-add would fuse it with the sum here and not
        // there. On Apple's cores it is fused with the sum after it, there
        // too (see above). Elsewhere there are no such kernels to agree with,
        // and the expression is left whole (in a statement of its own the
        // square also changed how Clang compiled the branches around it).
        // Just before an edge the residual takes the quotient of the sample
        // after it (see blepAhead()), except on Apple's cores (see
        // DSPARK_OSC_SHARED_QUOTIENT).
        if (phase < inc) [[unlikely]]
        {
            Phase t = phase / inc;
#if defined(DSPARK_OSC_X86_KERNELS)
            Phase square = t * t;
            DSPARK_OSC_ROUNDED(square);
            return t + t - square - 1.0;
#else
            return t + t - t * t - 1.0;
#endif
        }
        else if (phase > 1.0 - inc) [[unlikely]]
        {
#if DSPARK_OSC_SHARED_QUOTIENT
            return blepAhead((phase - (1.0 - inc)) / inc);
#else
            Phase t = (phase - 1.0) / inc;
            return t * t + t + t + 1.0;
#endif
        }
        return 0.0;
    }

    /**
     * @brief polyBlep() of a pitch that moves: the residual of a sample past
     *        an edge from @p in, the increment of the step that crossed it,
     *        and of a sample before an edge from its own increment @p inc.
     *
     * Both samples of an edge then take one place of the edge, the quotient
     * of the step that crosses it: with a different increment after it, the
     * sample past it took its residual from its own, which left part of the
     * residual out or added one where no edge had been crossed (as far as
     * a fifth of full scale at a jump of a fifth). With @p in equal to
     * @p inc, polyBlep() itself, bit for bit.
     */
    static DSPARK_OSC_MSVC_INLINE Phase polyBlepStep(Phase phase, Phase inc, Phase in) noexcept
    {
#if defined(DSPARK_OSC_APPLE_KERNELS)
  #pragma clang fp contract(on)
#endif
        if (in >= 1e-10 && phase < in) [[unlikely]]
            return blepAfter(phase / in);
        if (inc >= 1e-10 && phase > 1.0 - inc) [[unlikely]]
        {
#if DSPARK_OSC_SHARED_QUOTIENT
            return blepAhead((phase - (1.0 - inc)) / inc);
#else
            return blepBefore((phase - 1.0) / inc);
#endif
        }
        return 0.0;
    }


    /** @brief Apply a pitch at the current rate, even if only the rate changed. */
    DSPARK_OSC_INLINE void applyFrequency(T freq) noexcept
    {
        frequency_ = std::clamp(freq, T(0), nyquist_);
        updatePhaseInc();
    }

    /** @brief Centralized method to update phase increment and normalization. */
    DSPARK_OSC_INLINE void updatePhaseInc() noexcept
    {
        // Defensive Nyquist clamp. setFrequency() already clamps, but prepare()
        // can lower the sample rate afterwards (it re-clamps too), and the
        // T-cast Nyquist bound may round up by an ulp; polyBlep() and the
        // sync event logic both assume inc <= 0.5. The increment is kept on
        // the phase grid (see toGrid()), which makes the accumulator exact.
        const Phase held = phaseInc_;
        phaseInc_ = toGrid(std::min(static_cast<Phase>(frequency_) * invSampleRate_, 0.5));
        // The saw's ramp delay (see nextMinBlepSample()), ready for both
        // render paths.
        sawDelay_ = static_cast<T>(2.0 * phaseInc_ * blepDelay_);
        // The slave's values are only read under sync and are worked out,
        // out of line, when it is asked for: without it (the usual case) a
        // pitch that changes every sample pays for none of that. Likewise
        // what ends with the pitch (sync that is no longer asked for, the
        // sum of harmonics of the pitch held so far).
        if (syncRatio_ > T(1.001)) updateSync();
        else if (special_) [[unlikely]] endSpecial(held);
        // The next sample may lie past an edge the last step crossed: its
        // residual then takes that step's increment (see holdStep()).
        if (stepWatch_ && phaseInc_ != held) watchStep(held);

        // Only the Triangle reads the normalization, and its solution would
        // otherwise run on every frequency change of every waveform: a voice
        // modulating its pitch per sample calls setFrequency() per sample.
        // setWaveform() and seedTriangle() refresh it when it is next needed,
        // from the same pure function of the increment. (The linear triangle
        // reads neither, but keeps them current at no cost to the analog
        // curve's test here.) The curve's decay is read by the analog curve
        // under PolyBLEP alone and worked out there alone: on the correction
        // table and for the linear triangle a change of pitch keeps the
        // normalization. This function is inside setFrequency(), and that
        // inside its caller: what a change of pitch runs stays in line, the
        // rare parts behind calls.
        if (waveform_ == Waveform::Triangle) moveTriangle(held);
    }

    /** @brief updatePhaseInc() for the Triangle: the normalization at the
     *         integrator's increment, with the curve's decay where the curve
     *         plays under PolyBLEP, and the state ready for two chains when
     *         the increment, @p held before, has just left single(). In line
     *         like its caller on every compiler: behind a call on MSVC a
     *         pitch moved every sample cost the triangle 5 to 6 % of its
     *         sample, and the sine gained 2 to 3 %. */
    DSPARK_OSC_INLINE void moveTriangle(Phase held) noexcept
    {
        // Under hard sync the integrator runs at the slave rate.
        updateTriNormAt(syncOn_ ? slaveInc_ : phaseInc_,
                        antiAliasing_ == AntiAliasing::PolyBLEP && !lineShape_);
        crossTriangleSingle(held, antiAliasing_);
    }

    /** @brief updatePhaseInc() without sync asked for, while the samples
     *         come from nextSpecialSample(): sync ends, and so does the sum
     *         of harmonics when the increment is no longer the one it held
     *         (@p held). */
    DSPARK_NOINLINE void endSpecial(Phase held) noexcept
    {
        if (syncOn_)
        {
            syncOn_ = false;
            special_ = false;
            refreshBlockPath();
            refreshSyncPath();
            // The synced triangle steps its integrator one sample at a time.
            tri_.align(phaseInc_);
            // The history the linear triangle reads late held the slave's.
            if (lineOn()) seedLinePast(phaseInc_);
        }
        else if (harmonic_ && phaseInc_ != held)
        {
            leaveHarmonic(held);
        }
    }

    /**
     * @brief The DC of the hard-synced square (it feeds the triangle's
     *        integrator) for the master's increment @p inc, above zero, and
     *        the slave's @p slaveInc. The slave always restarts in its +1
     *        half, so its duty cycle is asymmetric by construction: for an
     *        effective ratio r with fractional part f, the +1 time per
     *        master cycle exceeds the -1 time by min(f, 0.5) - max(f - 0.5,
     *        0) slave cycles.
     */
    [[nodiscard]] static Phase syncSquareDc(Phase inc, Phase slaveInc) noexcept
    {
        const Phase r = slaveInc / inc;   // effective (clamped) ratio
        const Phase f = r - std::floor(r);
        return (std::min(f, 0.5) - std::max(f - 0.5, 0.0)) / r;
    }

    /** @brief The slave's increment, the synced square's DC and the sync state
     *         for the current increment and ratio (see setSyncRatio()). */
    DSPARK_NOINLINE void updateSync() noexcept
    {
        // Sync that goes on, its pitch or its ratio moved: the slave's
        // increment alone changes, and the square's DC, which only the
        // Triangle reads and keeps current (setWaveform() works it out when
        // the Triangle comes in). Nothing of the paths changes then (see
        // refreshBlockPath()), and a pitch moved every sample pays for no
        // more than this.
        if (syncOn_ && phaseInc_ > 0.0) [[likely]]
        {
            slaveInc_ = std::min(phaseInc_ * static_cast<Phase>(syncRatio_), 0.5);
            if (waveform_ == Waveform::Triangle) syncSquareDc_ = syncSquareDc(phaseInc_, slaveInc_);
            return;
        }
        const bool wasOn = syncOn_;
        syncOn_ = phaseInc_ > 0.0;
        special_ = syncOn_;
        refreshBlockPath();
        refreshSyncPath();
        // Clamp the slave below Nyquist like any oscillator frequency.
        slaveInc_ = std::min(phaseInc_ * static_cast<Phase>(syncRatio_), 0.5);
        syncSquareDc_ = syncOn_ ? syncSquareDc(phaseInc_, slaveInc_) : 0.0;

        // Sync just (re-)engaged: the store may hold corrections from a
        // previous sync run and the slave phase is stale -- re-seed both.
        if (syncOn_ && !wasOn)
            reseedSlave();
    }

    /**
     * @brief Precomputes the normalization factor for the leaky integrator.
     */
    void updateTriNorm() noexcept
    {
        // Under hard sync the integrator runs at the slave rate.
        updateTriNormAt(syncOn_ ? slaveInc_ : phaseInc_, antiAliasing_ == AntiAliasing::PolyBLEP);
    }

    /** @brief updateTriNorm() for the integrator's increment @p inc, with
     *         the PolyBLEP triangle's decay there when @p decay: every
     *         caller that plays the curve under PolyBLEP asks for it, and
     *         the correction table and the linear triangle work out the
     *         normalization alone (setAntiAliasing() and setTriangleShape()
     *         bring the decay up to date when the curve comes in under
     *         PolyBLEP, see refreshTriDecay() and refreshTriEll()). */
    DSPARK_OSC_INLINE void updateTriNormAt(Phase inc, bool decay) noexcept
    {
        if (inc == triNormInc_)
            return;   // unchanged increment
        triNormInc_ = inc;
        if (inc > 0.0 && inc < 1.0)
        {
            // Steady-state peak of the leaky integrator driven by a +-1 square:
            // over a half period of n samples starting at -p, the state reaches
            // p = q*(-p) + (1 - q) with q = leak^n, so p = (1 - q) / (1 + q).
            // (Using just 1 - q under-normalised the triangle by ~4 dB.)
            //
            // A pitch modulated every sample (vibrato, glide, a synthesizer
            // voice) moves the increment every sample, and the exact form
            // costs a std::exp each time. Within 0.1% of the increment the
            // peak was last solved at, the first-order expansion of the
            // normalization itself around that anchor is used instead, in
            // units of the grid: its error is below 7e-8 of the value (the
            // expansion of the peak, then divided, came to 2.4e-7), and it
            // takes no division. The PolyBLEP triangle's decay (triEll_)
            // moves by its second-order expansion, within 2.2e-10 of its value
            // (the first order came to 2.8e-7 at half the rate).
            Phase off = (inc - triAnchorInc_) * kGridUnits;
            if (!(std::abs(off) <= triWindow_)) [[unlikely]]
            {
                solveTrianglePeak(inc);
                off = 0.0;
            }
            triNorm_ = triNormNear(triAnchorNorm_, triNormSlope_, static_cast<T>(off));
            if (decay)
            {
                triEll_ = triEllNear(triAnchorEll_, static_cast<Phase>(triEllSlope_),
                                     static_cast<Phase>(triEllCurve_), off);
                triKept_ = false;
            }
        }
        else
        {
            triNorm_ = T(4);
            if (decay)
            {
                triEll_ = 1.0;
                triKept_ = false;
            }
        }
    }

    /** @brief What updateTriNormAt(@p inc, false) leaves, after a block that
     *         moved the normalization along the anchor to @p norm at that
     *         increment (within the anchor's window). */
    void keepTriNorm(Phase inc, T norm) noexcept
    {
        triNormInc_ = inc;
        triNorm_ = norm;
    }

    /** @brief The PolyBLEP triangle's decay at the increment the
     *         normalization stands for (triNormInc_, within the anchor's
     *         window): what updateTriNormAt(inc, true) leaves there. */
    void refreshTriEll() noexcept
    {
        const Phase inc = triNormInc_;
        triEll_ = (inc > 0.0 && inc < 1.0)
                      ? triEllNear(triAnchorEll_, static_cast<Phase>(triEllSlope_), static_cast<Phase>(triEllCurve_),
                                   (inc - triAnchorInc_) * kGridUnits)
                      : 1.0;
        triKept_ = false;
    }

    /** @brief The decay as PolyBLEP keeps it, for a correction that has just
     *         become PolyBLEP: at the anchor the table left (see
     *         solveTrianglePeak()) and at the normalization's increment. */
    DSPARK_NOINLINE void refreshTriDecay() noexcept
    {
        const Phase anchor = triAnchorInc_;
        if (anchor > 0.0 && anchor < 1.0)
        {
            const LeakLogs logs = triangleLeakLogs(anchor);
            anchorTriDecay(anchor, logs.lnQ, logs.dLnQ);
        }
        refreshTriEll();
    }

    /** @brief The normalization @p base at the anchor moved on by @p off
     *         units of the grid at @p slope a unit, the product rounded on
     *         its own (one formula for every path). */
    static DSPARK_OSC_INLINE T triNormNear(T base, T slope, T off) noexcept
    {
        T change = slope * off;
        DSPARK_OSC_ROUNDED(change);
        return base + change;
    }

    /** @brief triNormNear() for the decay, to second order: @p base at the
     *         anchor moved on by @p off units at @p slope a unit and
     *         @p curve a unit squared, each product rounded on its own. */
    static DSPARK_OSC_INLINE Phase triEllNear(Phase base, Phase slope, Phase curve, Phase off) noexcept
    {
        Phase bend = curve * off;
        DSPARK_OSC_ROUNDED(bend);
        Phase change = off * (slope + bend);
        DSPARK_OSC_ROUNDED(change);
        return base + change;
    }

    /** @brief The integrator's exact steady-state peak at the increment the
     *         normalization was last worked out for (the seed of
     *         seedTriangle()). */
    [[nodiscard]] Phase triExpectedPeak() const noexcept
    {
        const Phase inc = triNormInc_;
        if (!(inc > 0.0 && inc < 1.0)) return 0.25;
        const Phase q = std::exp(0.5 * std::log1p(-inc) / inc);
        return (1.0 - q) / (1.0 + q);
    }

    /**
     * @brief The weight of the triangular kernel 1 - |t| beside the parabolic
     *        one 3/4 (1 - t^2) in the PolyBLEP triangle's smoothing at the
     *        increment @p inc and the rate @p sampleRate (see
     *        triangleCorners()).
     *
     * The harmonics above half the rate fold back, and the lowest one that
     * lands at or below 20 kHz is the loudest line between the harmonics.
     * At f times the rate the parabolic kernel passes
     * P = 3 (sin x - x cos x) / x^3 of a harmonic (x = 2 pi f), below zero
     * from f = 0.715 to 1.229, and the triangular one T = sinc^2 f, never
     * below zero: where that harmonic lies in between, the weight
     * P / (P - T) puts the mixture's zero on it, and elsewhere the parabolic
     * kernel alone passes less. From 6.5 to 18.5 kHz at 44.1 and 48 kHz this
     * lowers the worst line by up to 42 dB against the parabolic kernel
     * alone. The weight jumps where a harmonic's alias crosses 20 kHz.
     */
    [[nodiscard]] static Phase triangleBlendAt(Phase inc, double sampleRate) noexcept
    {
        if (!(inc > 0.0 && inc < 0.5)) return 0.0;
        // A harmonic at f times the rate from here to 2 - low folds back to
        // 20 kHz or below (to the whole band under 40 kHz).
        const Phase low = std::max(0.5, 1.0 - 20000.0 / sampleRate);
        Phase k = std::ceil(low / inc);
        if (std::fmod(k, 2.0) == 0.0) k += 1.0;   // the triangle's harmonics are odd
        const Phase f = k * inc;
        // Past 2 - low the next harmonic in the band lies past f = 1.5.
        if (!(f > 0.7 && f <= 2.0 - low)) return 0.0;
        const Phase half = pi<Phase> * f;
        const Phase s = std::sin(half), c = std::cos(half);
        const Phase x = 2.0 * half;
        const Phase par = 3.0 * (2.0 * s * c - x * (1.0 - 2.0 * s * s)) / (x * x * x);
        if (!(par < 0.0)) return 0.0;
        const Phase sincF = s / half;
        return par / (par - sincF * sincF);
    }

    /// For the leak 1 - inc of a sample: lnQ, the logarithm of what it
    /// leaves of the state over half a cycle, ln(1 - inc) / (2 inc), and
    /// dLnQ, its derivative with respect to the increment.
    struct LeakLogs
    {
        Phase lnQ = 0.0;
        Phase dLnQ = 0.0;
    };

    [[nodiscard]] static LeakLogs triangleLeakLogs(Phase inc) noexcept
    {
        LeakLogs logs;
        logs.lnQ = 0.5 * std::log1p(-inc) / inc;
        logs.dLnQ = 0.5 * (-inc / (1.0 - inc) - std::log1p(-inc)) / (inc * inc);
        return logs;
    }

    /** @brief The integrator's exact steady-state peak at @p inc, which
     *         becomes the anchor of updateTriNorm()'s update: the
     *         normalization there, its change per unit of the grid and the
     *         widest offset in units the expansion takes; under PolyBLEP the
     *         curve's decay there too (see anchorTriDecay()). */
    DSPARK_NOINLINE void solveTrianglePeak(Phase inc) noexcept
    {
        const LeakLogs logs = triangleLeakLogs(inc);
        const Phase lnQ = logs.lnQ, dLnQ = logs.dLnQ;
        const Phase q = std::exp(lnQ);
        const Phase expectedPeak = (1.0 - q) / (1.0 + q);
        triAnchorInc_ = inc;
        // dp/dinc = dp/dq * q * dlnQ/dinc
        const Phase peakSlope = -2.0 / ((1.0 + q) * (1.0 + q)) * q * dLnQ;
        // d(1/p)/dinc = -(dp/dinc) / p^2, per unit of the grid.
        const bool held = expectedPeak > 0.001;
        triAnchorNorm_ = held ? static_cast<T>(1.0 / expectedPeak) : T(4);
        triNormSlope_ = held ? static_cast<T>(-peakSlope / (expectedPeak * expectedPeak) * (1.0 / kGridUnits))
                             : T(0);
        triWindow_ = 1e-3 * inc * kGridUnits;
        if (antiAliasing_ == AntiAliasing::PolyBLEP) anchorTriDecay(inc, lnQ, dLnQ);
    }

    /**
     * @brief The PolyBLEP triangle's decay -ln(1 - inc) / inc at the anchor
     *        @p inc (@p lnQ and @p dLnQ: triangleLeakLogs() there), its change
     *        per unit of the grid and half its second derivative per unit
     *        squared, and its kernel there (see triangleBlendAt()).
     *
     * Only the PolyBLEP triangle reads them, so only an anchor solved under
     * PolyBLEP works them out; refreshTriDecay() does for the anchor the
     * table left. The change and the curvature are kept in single precision:
     * their rounding moves the decay by 2.1e-11 of its value at most, under
     * the 2e-10 of the expansion itself, and the anchor then keeps its
     * window beside them (see Oscillator_instances_stay_small).
     */
    void anchorTriDecay(Phase inc, Phase lnQ, Phase dLnQ) noexcept
    {
        // ell = -2 ln q (exactly the quotient -ln(1 - inc) / inc), and its
        // derivative -2 dlnQ.
        triAnchorEll_ = -2.0 * lnQ;
        triEllSlope_ = static_cast<float>(-2.0 * dLnQ * (1.0 / kGridUnits));
        // inc ell = -ln(1 - inc) gives ell' = (1 / (1 - inc) - ell) / inc and
        // ell'' = (1 / (1 - inc)^2 - 2 ell') / inc.
        const Phase leak = 1.0 - inc;
        triEllCurve_ = static_cast<float>(0.5 * (1.0 / (leak * leak) + 4.0 * dLnQ) / (inc * kGridUnits * kGridUnits));
        triBlend_ = triangleBlendAt(inc, 1.0 / invSampleRate_);
        triKept_ = false;
    }

    // Read or written on every sample: together at the front of the object,
    // in its first 64 bytes; the triangle's state (64 bytes of its own, see
    // TriangleStateOf) right after them.
    Phase    phase_      = 0.0;
    Phase    phaseInc_   = 0.0;
    T        triNorm_    = T(4);
    T        sawDelay_   = T(0);     ///< 2 * increment * blepDelay_: the saw's ramp delay term.
    T        pulseWidth_ = T(0.5);   ///< Square duty cycle (setPulseWidth()).
    T        pulseDc_    = T(0);     ///< 2 * pulseWidth_ - 1, removed from the Square.
    int      corrHead_   = 0;        ///< Slot of the next output sample (see corr_).
    int      corrEnd_    = 0;        ///< One past the last slot that may be non-zero (0: none pending).
    bool     storeRead_  = false;    ///< processBlock() has read slots without zeroing them (see takeCorrection()).
    bool     triKept_    = false;    ///< tri_ keeps the kernel's factors for the increment, the decay and the blend as they are (see keptTriangleKernel()).
    std::uint8_t lateAt_ = 0;        ///< Under hard sync, the slot of past_ the next sample reads and then writes (in the padding before waveform_).
    std::uint8_t syncPath_ = 0;      ///< Hard sync on, and its correction (see kSyncOnBit), in the last byte of that padding.
    Waveform waveform_   = Waveform::Sine;
    AntiAliasing antiAliasing_ = AntiAliasing::MinBLEP;
    bool     special_    = false;    ///< Sync, the sum of harmonics, a held step or the linear triangle: getNextSample() takes nextSpecialSample().
    std::uint8_t blockPath_ = kPathOther;   ///< Which way processBlock() goes (see refreshBlockPath()).
    std::uint8_t samplePath_ = kSamplePlain;   ///< Which way getNextSample() goes (see refreshBlockPath()).
    bool     syncOn_     = false;
    Phase    polySpan_   = 0.0;   ///< Cycles a PolyBLEP block spans at most to go by processBlock()'s own loop (in the padding before tri_).
    TriangleState tri_;               ///< Leaky-integrator state (double: recursive state rule).

    // Set up by prepare() and the setters.
    Phase    triEll_ = 1.0;          ///< -ln(1 - inc) / inc at triNormInc_: the PolyBLEP curve's decay (see updateTriNormAt()).
    Phase    polyLimit_  = kBlockPulseInc;  ///< The highest increment processBlock()'s own PolyBLEP loop takes.
    double   invSampleRate_ = 1.0 / 48000.0;
    T        nyquist_    = T(24000);
    T        frequency_  = T(440);
    T        triAnchorNorm_ = T(4);  ///< The normalization at triAnchorInc_.
    T        triNormSlope_ = T(0);   ///< Its change per unit of the grid.
    Phase    triNormInc_ = -1.0;     ///< Increment the tri norm was computed for (cache key).
    Phase    triAnchorInc_ = -1.0;   ///< Increment the peak was last solved exactly at.
    Phase    triAnchorEll_ = 1.0;    ///< The PolyBLEP triangle's decay at triAnchorInc_ (see anchorTriDecay()).
    float    triEllSlope_ = 0.0f;    ///< Its change per unit of the grid.
    float    triEllCurve_ = 0.0f;    ///< Half its second derivative per unit squared.
    Phase    triWindow_  = 0.0;      ///< Widest offset from the anchor in units the expansion takes (none yet).
    Phase    blepDelay_  = 0.0;      ///< MinBlepTable::dcDelay(), cached by prepare().
    Phase    perCycleInc_ = -1.0;    ///< Increment perCycle_ was computed for (cache key).
    Phase    perCycle_   = 0.0;      ///< 1 / increment (see samplesPerCycle()).
    std::uint64_t blockUnits_ = 0;   ///< The phase in grid units as the last block left it.
    Phase    blockPhase_ = 0.0;      ///< The phase blockUnits_ stands for (its key).
    std::uint64_t blockIncUnits_ = 0;   ///< The increment in grid units as the last block took it.
    Phase    blockInc_ = 0.0;        ///< The increment blockIncUnits_ stands for (its key).
    std::uint64_t edgeUnits_ = kCycleUnits;   ///< fallingEdgeUnits(), the wrap's for the saw (see refreshEdgeUnits()).
    std::uint64_t quietReach_ = kCycleUnits / 2;   ///< Half a stretch between discontinuities (see quietTableBlock()).
    std::array<std::uint64_t, 8> laneSteps_{};   ///< Multiples 0 .. 7 of the increment in grid units (see refreshPerCycle()).
    /// Two values never needed at once, in one place (the object stays
    /// within its size): the increment of the last step while stepPending_
    /// (see holdStep()), which only stands without hard sync and is written
    /// before it is read; and under hard sync and its PolyBLEP the correction
    /// the next sample takes from the step before it (see polySyncStep()),
    /// which the start of the sync (reseedSlave()), reset() and
    /// setSyncAntiAliasing() set to zero.
    union
    {
        Phase stepInc_ = 0.0;
        Phase polyCarry_;
    };
    Phase    triBlend_   = 0.0;      ///< triangleBlendAt() at triAnchorInc_: the PolyBLEP triangle's kernel.

    // A held step (see holdStep()) and a steady waveform as the sum of its
    // harmonics (see enterHarmonic()): the flags together, the two counts
    // of at most kMaxHarmonics in the bytes after them, then the others,
    // with no padding between them.
    bool     stepWatch_  = false;    ///< A PolyBLEP waveform played by itself: setFrequency() watches the step (see watchStep()).
    bool     stepPending_ = false;   ///< The next sample is past an edge its last step crossed at stepInc_.
    bool     harmonic_   = false;
    bool     harmOdd_    = false;    ///< The harmonics summed are the odd ones (see harmonicOdd()).
    bool     harmSlowPass_ = false;  ///< Some harmonic is kept in the kernel's second form.
    bool     lineShape_  = false;    ///< The Triangle is drawn as straight segments (see setTriangleShape()).
    std::uint8_t harmCount_ = 0;     ///< Terms summed.
    std::uint8_t harmFastSlots_ = 0; ///< Harmonics of the plain recurrence (its slots in use).
    int      harmPos_    = 0;        ///< Next sample of harm_->buf (kHarmonicGroup: none left).
    int      steadyCrossings_ = 0;   ///< Samples with a discontinuity since the pitch and width last changed.
    int      steadyNeed_ = kNeverSteady; ///< How many of them make the waveform steady.
    int      harmGroups_ = 0;        ///< Groups written since the harmonics were last seeded.
    Phase    steadyInc_  = -1.0;     ///< The increment and the width they were counted for.
    T        steadyWidth_ = T(-1);
    T        harmLast_   = T(0);     ///< Last sample of the group before the one in harm_->buf.
    detail::Boxed<HarmonicBank> harm_;   ///< The sum's state (see HarmonicBank); none until prepare() makes it.

    // Hard sync (slave) and minBLEP correction state.
    static constexpr int kCorrLen  = MinBlepTable<T>::kTaps;

    T        syncRatio_  = T(0);
    Phase    slavePhase_ = 0.0;
    Phase    slaveInc_   = 0.0;
    Phase    syncSquareDc_ = 0.0;      ///< Analytic duty-cycle DC of the synced square, current while the Triangle plays (see updateSync()).
    /// What a waveform read dcDelay() samples late keeps of its past.
    /// Under hard sync, for the synced sine and linear triangle: the phase
    /// the slave had at the instant each of the next four samples reads, a
    /// ring whose slot lateAt_ the next sample takes (see lateSpot()). The
    /// free-running linear triangle on the table: its phase at the last
    /// four samples, the newest first (see lineLatePhase()).
    std::array<Phase, 4> past_{};
    /// Slots kept free beyond the store's last one: a correction is added
    /// in whole groups of 32 bytes counted from slot 0.
    static constexpr int kCorrMargin = MinBlepTable<T>::kStoreMargin;
    /// Where the head stops and the store is brought back to its start: a
    /// kernel's length on, so that the store stays as long as two of them.
    static constexpr int kCorrHeadEnd = kCorrLen;
    /// Pending causal minBLEP corrections, linear from the head: the one
    /// for the sample j ahead is slot corrHead_ + j, j < kCorrLen, so a
    /// discontinuity adds its whole kernel as one contiguous run. The
    /// pending ones end before corrEnd_ and every slot from there on is
    /// zero; the slots behind the head are zero where one sample read them
    /// and keep what processBlock() read from them until the store is
    /// brought back to its start. With none pending both are
    /// 0, every slot is zero and nothing is read. The head stays below
    /// kCorrHeadEnd (see settleCorrections()), and a correction may start
    /// one stretch ahead of it, at slot kCorrHeadEnd at most. On a 32-byte
    /// boundary, like the groups the kernels read and write it in.
    /// getNextSample() and processBlock() keep the same slot for the same
    /// sample, and so the same place of every correction in its groups: the
    /// taps a group moves along their row's slope alone are the same ones
    /// on both paths.
    alignas(32) std::array<T, kCorrHeadEnd + kCorrLen + kCorrMargin> corr_{};
};

} // namespace dspark

#undef DSPARK_OSC_INLINE
#undef DSPARK_OSC_OUTLINE
#undef DSPARK_OSC_MSVC_INLINE
#undef DSPARK_OSC_ROUNDED
#undef DSPARK_OSC_X86_KERNELS
#undef DSPARK_OSC_PULSE_AVX2
#undef DSPARK_OSC_PULSE_CLANG_AVX2
#undef DSPARK_OSC_PULSE_CLANG_BASE
#undef DSPARK_OSC_PULSE_GCC_BASE
#undef DSPARK_OSC_PULSE_MSVC
#undef DSPARK_OSC_PULSE_CLANG_ARM
#undef DSPARK_OSC_PULSE_PREVIOUS_LEVEL
#undef DSPARK_OSC_PULSE_SAVE_LAST
#undef DSPARK_OSC_PULSE_VECTOR_WINDOWS
#undef DSPARK_OSC_PULSE_FRACTION
#undef DSPARK_OSC_PULSE_HINT
#undef DSPARK_OSC_APPLE_KERNELS
#undef DSPARK_OSC_NEON_LIMITS
#undef DSPARK_OSC_LINE_PERIOD
#undef DSPARK_OSC_LINE_SPAN
#undef DSPARK_OSC_AVX2_LIMITS
#undef DSPARK_OSC_STEPS_OUTLINE
#undef DSPARK_OSC_BLOCKS_INLINE
