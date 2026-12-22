// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

#pragma once

/**
 * @file DspMath.h
 * @brief Core mathematical utilities for digital signal processing.
 *
 * Provides constants, unit conversions, and fast approximations commonly needed
 * in audio DSP code. All functions are noexcept and suitable for real-time use.
 *
 * Dependencies: C++20 standard library only.
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <concepts>
#include <numbers>

namespace dspark {

// ============================================================================
// Concepts
// ============================================================================

/** @brief Constrains a type to IEEE floating-point (float or double). */
template <typename T>
concept FloatType = std::floating_point<T>;

namespace detail {
// Shared coefficients of the existing reduced-range odd sine polynomial.
// Nonlinear offline kernels also use its exact slope and residual bounds.
template <FloatType T> inline constexpr std::array<T, 5> fastSinPolynomial{
    T(0.99999997408724855), T(-0.16666646026660671), T(0.0083328727116396326),
    T(-0.00019799239565814083), T(2.5871610835732768e-6)};
} // namespace detail

// ============================================================================
// Constants
// ============================================================================

/** @brief Pi (3.14159...) for the given floating-point type. */
template <FloatType T> inline constexpr T pi       = std::numbers::pi_v<T>;

/** @brief 2 * Pi (6.28318...). */
template <FloatType T> inline constexpr T twoPi    = T(2) * std::numbers::pi_v<T>;

/** @brief 1 / (2 * Pi) (0.15915...). Useful for fast phase divisions. */
template <FloatType T> inline constexpr T invTwoPi = T(1) / twoPi<T>;

/** @brief Pi / 2 (1.57079...). Quarter period; sin/cos phase offset. */
template <FloatType T> inline constexpr T halfPi   = std::numbers::pi_v<T> / T(2);

/** @brief Square root of 2 (1.41421...). */
template <FloatType T> inline constexpr T sqrt2    = std::numbers::sqrt2_v<T>;

/** @brief 1 / square root of 2 (0.70710...). Butterworth Q factor. */
template <FloatType T> inline constexpr T invSqrt2 = T(1) / std::numbers::sqrt2_v<T>;

// ============================================================================
// Decibel / Gain Conversions
// ============================================================================

/**
 * @brief Converts a value in decibels to linear gain.
 *
 * @param dB              Value in decibels.
 * @param minusInfinityDb Values at or below this threshold return 0. Default: -100 dB.
 * @return Linear gain (0 for silence, 1 for unity, >1 for boost).
 */
template <FloatType T>
[[nodiscard]] inline T decibelsToGain(T dB, T minusInfinityDb = T(-100)) noexcept
{
    // exp(dB * ln(10)/20): the same accuracy as pow(10, dB/20) (measured
    // 2.97e-7 vs 2.78e-7 relative in float over +-60 dB) at half the cost.
    return dB <= minusInfinityDb ? T(0) : std::exp(dB * T(0.11512925464970228420));
}

/**
 * @brief Converts a linear gain value to decibels.
 *
 * @param gain            Linear gain (must be >= 0).
 * @param minusInfinityDb Returned for zero or negative gain. Default: -100 dB.
 * @return Value in decibels.
 */
template <FloatType T>
[[nodiscard]] inline T gainToDecibels(T gain, T minusInfinityDb = T(-100)) noexcept
{
    // 20/ln(10) * ln(gain): log() is about twice as fast as log10() in float
    // at the same accuracy (glibc's log10f is not the optimised kernel).
    return gain > T(0) ? std::max(minusInfinityDb, T(8.6858896380650365530) * std::log(gain))
                       : minusInfinityDb;
}

// ============================================================================
// Interpolation and Mapping
// ============================================================================

/**
 * @brief Maps a value from one range to another (linear interpolation).
 *
 * Includes a safety check to prevent division by zero if inMin == inMax.
 *
 * @param value  The input value to remap.
 * @param inMin  Lower bound of the input range.
 * @param inMax  Upper bound of the input range.
 * @param outMin Lower bound of the output range.
 * @param outMax Upper bound of the output range.
 * @return Remapped value. Returns outMin if input bounds are identical.
 */
template <FloatType T>
[[nodiscard]] inline T mapRange(T value, T inMin, T inMax, T outMin, T outMax) noexcept
{
    if (inMin == inMax) return outMin; // Safety: prevent NaN/Inf in audio pipeline
    return outMin + (outMax - outMin) * ((value - inMin) / (inMax - inMin));
}

/**
 * @brief Moves a value toward a target by at most a given distance.
 *
 * The rate-limiter step: lands exactly on the target once within reach.
 * Evaluated with maxDelta = step * (i + 1) it gives the i-th sample of a
 * rate-limited ramp in closed form (no loop-carried state), which is how the
 * framework's dry/wet ramps keep a minimum duration whatever the block size.
 *
 * @param from     Current value.
 * @param to       Target value.
 * @param maxDelta Largest allowed move (non-negative).
 * @return to when |to - from| <= maxDelta, else from moved by maxDelta toward to.
 */
template <FloatType T>
[[nodiscard]] inline T moveTowards(T from, T to, T maxDelta) noexcept
{
    // Return the target itself once within reach: from + (to - from) rounds
    // off it in about 10% of float cases, leaving a settled ramp one ulp away.
    const T delta = to - from;
    return std::abs(delta) <= maxDelta ? to : from + std::clamp(delta, -maxDelta, maxDelta);
}

// ============================================================================
// Fast Approximations
// ============================================================================

namespace detail {

/// Fold a gain and its divisor into the same rational evaluation.
template <FloatType T>
[[nodiscard]] inline T scaledTanh(T x, T gain, T divisor) noexcept
{
    x = std::clamp(x, T(-3), T(3));
    const T x2 = x * x;
    const T x4 = x2 * x2;
    return (gain * x) * (T(945) + T(105) * x2 + x4)
         / (divisor * (T(945) + T(420) * x2 + T(15) * x4));
}

} // namespace detail

/**
 * @brief Fast tanh approximation using a Pade [5,4] rational function.
 *
 * Input is clamped to [-3, 3] maintaining C0 continuity to prevent aliasing,
 * so the output is bounded by +-0.99545.
 *
 * Measured against std::tanh on a dense sweep (the error is the approximant's,
 * so float and double agree): at most 4.0e-4 absolute and 4.0e-4 relative for
 * |x| <= 3, and 4.5e-3 absolute beyond, where the clamp holds 0.99545 while
 * tanh tends to 1. Speed on MSVC x64: 4.0x std::tanh in throughput (1.0 vs
 * 4.1 ns float, 1.1 vs 3.7 ns double) and 1.6-1.9x in a dependent chain.
 *
 * @note The clamp at |x| = 3 is C0 but not C1: the derivative has a small
 * discontinuity there (output is already ~0.9954, so the resulting kink is
 * inaudible in practice). Use std::tanh where exact C1 behaviour matters.
 *
 * @param x Input value.
 * @return Approximation of tanh(x), smoothly bounded.
 */
template <FloatType T>
[[nodiscard]] inline T fastTanh(T x) noexcept
{
    return detail::scaledTanh(x, T(1), T(1));
}

/**
 * @brief Fast approximation of 10^x using exp2.
 *
 * Uses the identity 10^x = 2^(x * log2(10)).
 * Useful in dB conversions where exact precision is not critical.
 *
 * Accuracy is that of exp2 plus one rounding of the scaled argument, so the
 * relative error grows with |x| (about |x| * 1.4e-7 in float). Measured: at
 * most 4.1e-6 relative in float for |x| <= 30 (a gain of +-600 dB, where it
 * is 3.6e-5 dB) and 9.7e-14 in double for |x| <= 300. Speed on MSVC x64:
 * 3.1x (float) and 4.1x (double) std::pow(10, x) in throughput.
 *
 * @param x Exponent.
 * @return Approximation of 10^x.
 */
template <FloatType T>
[[nodiscard]] inline T fastPow10(T x) noexcept
{
    // log2(10) folded into one constant: rounding it once is more accurate
    // than multiplying log2(e) * ln(10) at runtime, and it saves a multiply
    // (compilers may not reassociate x * a * b without fast-math).
    constexpr T kLog2Of10 =
        static_cast<T>(std::numbers::ln10_v<long double> / std::numbers::ln2_v<long double>);
    return std::exp2(x * kLog2Of10);
}

/**
 * @brief e^x via std::exp2, using the identity e^x = 2^(x * log2(e)).
 *
 * Not faster than std::exp everywhere: measured on MSVC x64 its throughput
 * is 0.8x std::exp in float and 1.1x in double. Accuracy is that of exp2
 * plus one rounding of the scaled argument, so the relative error grows with
 * |x| (about |x| * 5e-8 in float): measured at most 3.8e-6 in float for
 * |x| <= 80 and 4.9e-14 in double for |x| <= 700.
 *
 * @param x Exponent. No range clamping is applied.
 * @return Approximation of e^x.
 */
template <FloatType T>
[[nodiscard]] inline T fastExp(T x) noexcept
{
    return std::exp2(x * std::numbers::log2e_v<T>);
}

/**
 * @brief e^(-x) for x >= 0 by a rational approximation: the coefficient of a
 *        one-pole whose time changes every sample.
 *
 * The [3/3] Pade approximant of the exponential,
 * (120 - 60x + 12x^2 - x^3) / (120 + 60x + 12x^2 + x^3): four multiplies and
 * one division, with no call into the math library. For a follower,
 * x = 1 / (rate * time): a time of one sample or more keeps x at 1 or under.
 * Relative error against std::exp: 1.1e-5 at x = 1 (under 1e-9 at 0.25), 1.5e-3 at
 * x = 2, 3.1 % at x = 3. The argument is held to [0, 4] (the approximant
 * turns negative past 4.6): beyond 4 the result stays at 0.013, a follower
 * that is instant either way.
 *
 * @param x Decay, in time constants (a number: NaN is not handled).
 * @return Approximation of e^(-x), in (0, 1].
 */
template <FloatType T>
[[nodiscard]] inline T fastDecay(T x) noexcept
{
    const T v = std::min(std::max(x, T(0)), T(4));
    const T v2 = v * v;
    const T even = T(120) + T(12) * v2;
    const T odd = v * (T(60) + v2);
    return (even - odd) / (even + odd);
}

/**
 * @brief Power of the dominant component of a stereo pair: the larger
 *        eigenvalue of the pair's covariance [ll lr; lr rr].
 *
 * A source in both channels in phase or out of phase gives ll + rr; two
 * uncorrelated channels give the larger of ll and rr.
 *
 * @param ll Mean square of the first channel.
 * @param rr Mean square of the second channel.
 * @param lr Mean product of the two.
 * @return The larger eigenvalue (0 or more).
 */
[[nodiscard]] inline double dominantPairPower(double ll, double rr, double lr) noexcept
{
    const double half = 0.5 * (ll - rr);
    return std::max(0.0, 0.5 * (ll + rr) + std::sqrt(half * half + lr * lr));
}

/**
 * @brief Level of the dominant component of a stereo pair from the levels
 *        of its two channels and their squared correlation.
 *
 * The level is the square root of half the dominant power of the covariance
 * the two levels and the correlation make: a source in both channels reads
 * its level in each, and a source moved by an equal-power pan reads the same
 * level anywhere in the image (panned hard, 3 dB under its level in the
 * channel it is in). Two uncorrelated channels read the louder 3 dB down.
 *
 * @param levelL Level (amplitude) of the first channel.
 * @param levelR Level of the second channel.
 * @param rho2   Squared correlation of the two, in [0, 1].
 * @return The level of the dominant component.
 */
template <FloatType T>
[[nodiscard]] inline T dominantPairLevel(T levelL, T levelR, double rho2) noexcept
{
    const double pl = static_cast<double>(levelL) * static_cast<double>(levelL);
    const double pr = static_cast<double>(levelR) * static_cast<double>(levelR);
    const double cross = std::sqrt(std::clamp(rho2, 0.0, 1.0) * pl * pr);
    return static_cast<T>(std::sqrt(0.5 * dominantPairPower(pl, pr, cross)));
}

/**
 * @brief Fast approximation of tan(x) using a Pade [5,4] rational approximant.
 *
 * Measured relative error against std::tan (the approximant's, so float and
 * double agree): at most 4.2e-5 for |x| <= 1.45 and 1.6e-4 at the 1.52
 * fallback limit. Outside that range, falls back to std::tan to avoid the
 * singularities at +-pi/2 producing absurd results.
 *
 * Useful for the bilinear-transform `tan(pi*f/Fs)` term: the 1.52 limit is
 * f = 0.484 Fs, and a 20 kHz cutoff at 44.1 kHz lands within 0.01 cent of
 * the target. Speed on MSVC x64: 2.3x (float) and 3.6x (double) std::tan in
 * throughput.
 *
 * @param x Argument in radians.
 * @return Approximation of tan(x).
 */
template <FloatType T>
[[nodiscard]] inline T fastTan(T x) noexcept
{
    constexpr T limit = T(1.520);  // ~pi/2 - 0.05
    if (std::abs(x) > limit) return std::tan(x);
    const T x2 = x * x;
    const T x4 = x2 * x2;
    // Pade [5,4]: tan(x) ~= x * (945 - 105*x^2 + x^4) / (945 - 420*x^2 + 15*x^4)
    return x * (T(945) - T(105) * x2 + x4) / (T(945) - T(420) * x2 + T(15) * x4);
}

namespace detail {

template <FloatType T>
[[nodiscard]] inline T sinePolynomial(T x) noexcept
{
    const T x2 = x * x;
    // Endpoint-constrained Remez minimax coefficients for sin on [-pi/2, pi/2]
    // (equiripple error 3.73e-9, p(pi/2) == 1). Near-Taylor coefficients of
    // the same degree leave ~3e-6 of error: a -110 dB harmonic floor.
    constexpr auto c = detail::fastSinPolynomial<T>;
    return x * (c[0] + x2 * (c[1] + x2 * (c[2] + x2 * (c[3] + x2 * c[4]))));
}

template <FloatType T>
[[nodiscard]] inline T sineReduced(T x) noexcept
{
    // Fold into [-pi/2, pi/2] where the polynomial converges fast:
    // sin(x) = sin(pi - x) for x > pi/2 (and the odd mirror for x < -pi/2).
    if (x > halfPi<T>)       x = pi<T> - x;
    else if (x < -halfPi<T>) x = -pi<T> - x;
    return sinePolynomial(x);
}

/// fastSin() at a wrapped phase in cycles. Only zero or one turn can
/// be taken away. Keep the same split and decision at the half turn.
[[nodiscard]] inline double sineOfTurn(double phase) noexcept
{
    double x = phase * twoPi<double>;
    const double k = static_cast<double>(x * invTwoPi<double> + 0.5 >= 1.0);
    x -= k * 6.28125;
    x -= k * 0.0019353071795864769253;
    x = std::min(x, pi<double> - x);
    x = std::max(x, -pi<double> - x);
    return sinePolynomial(x);
}

} // namespace detail

/**
 * @brief Fast sine approximation (degree-9 odd minimax polynomial).
 *
 * The coefficients are a Remez minimax fit of sin on [-pi/2, pi/2] under the
 * constraint that the polynomial is exactly 1 at pi/2, so the output never
 * overshoots the unit circle in double. Maximum absolute error is 3.73e-9 in
 * double (about -168 dB) and float-rounding-limited (1.8e-7, about -135 dB)
 * in float: a pure sine rendered with it is cleaner than a 24-bit converter.
 * Speed is close to the platform libm: 0.9-1.2x `std::sin` or `std::cos` in
 * throughput on MSVC x64; its value is the bounded, reproducible error on
 * every platform. The input is range-reduced internally (two-term
 * Cody-Waite). Measured error by argument range: double stays at 3.73e-9 up
 * to |x| = 1e5; float is 2.4e-7 at |x| <= 1e3 and 1.2e-6 at |x| <= 1e5,
 * because a float argument that large is itself quantised (wrap phase
 * accumulators instead of letting them grow).
 *
 * @param x Argument in radians.
 * @return Approximation of sin(x).
 */
template <FloatType T>
[[nodiscard]] inline T fastSin(T x) noexcept
{
    // Range-reduce to [-pi, pi] with a two-term Cody-Waite split of 2*pi so the
    // subtraction stays accurate in float even for arguments several periods out.
    const T k = std::floor(x * invTwoPi<T> + T(0.5));
    x -= k * T(6.28125);                  // high part (exactly representable)
    x -= k * T(0.0019353071795864769253); // low part of 2*pi
    return detail::sineReduced(x);
}

/**
 * @brief Fast cosine approximation. See fastSin() for accuracy notes
 * (the pi/2 offset costs float about one ulp more: 3.3e-7 measured for
 * |x| <= pi; double stays at 3.73e-9).
 * @param x Argument in radians.
 * @return Approximation of cos(x).
 */
template <FloatType T>
[[nodiscard]] inline T fastCos(T x) noexcept
{
    return fastSin(x + halfPi<T>);
}

/**
 * @brief Fast natural logarithm approximation.
 *
 * Splits the input into exponent and mantissa (read from the IEEE bit
 * pattern for normal float/double inputs, std::frexp otherwise), then
 * evaluates the classic 4-term atanh series (Cephes style) for ln of the
 * mantissa, centred on [sqrt(0.5), sqrt(2)). Measured over 1e-30..1e30: at
 * most 2.6e-7 relative in float (worst next to the sqrt(2) fold) and 9.5e-8
 * absolute on [0.5, 2]; ample for envelope/dB work. The series truncation
 * (2.9e-8 absolute) is the limit, so double reaches only 8.5e-8 relative:
 * use std::log where double precision matters. Throughput on MSVC x64:
 * float 1.7 ns (std::log 1.4 ns), double 1.8 ns (std::log 2.6 ns). The bit
 * split replaced a frexp call that cost 2.9 ns in float, with identical
 * results.
 *
 * @param x Input value. Must be > 0 (no guard: matches std::log contract).
 * @return Approximation of ln(x).
 */
template <FloatType T>
[[nodiscard]] inline T fastLog(T x) noexcept
{
    int e = 0;
    T m;                                 // x = m * 2^e, m in [0.5, 1)
    if constexpr (std::is_same_v<T, float>)
    {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
        if (bits - 0x00800000u < 0x7F000000u)  // positive, normal, finite
        {
            e = static_cast<int>(bits >> 23) - 126;
            m = std::bit_cast<float>((bits & 0x007FFFFFu) | 0x3F000000u);
        }
        else m = std::frexp(x, &e);
    }
    else if constexpr (std::is_same_v<T, double>)
    {
        const std::uint64_t bits = std::bit_cast<std::uint64_t>(x);
        if (bits - 0x0010000000000000ull < 0x7FE0000000000000ull)
        {
            e = static_cast<int>(bits >> 52) - 1022;
            m = std::bit_cast<double>((bits & 0x000FFFFFFFFFFFFFull) | 0x3FE0000000000000ull);
        }
        else m = std::frexp(x, &e);
    }
    else
    {
        m = std::frexp(x, &e);
    }
    // Normalise mantissa into [sqrt(0.5), sqrt(2)) so the series is centred.
    if (m < T(0.70710678118654752440)) { m *= T(2); --e; }

    // Classic atanh form (Cephes): ln(m) = 2*atanh(s), s = (m-1)/(m+1).
    // |s| <= 0.1716 so the odd series converges below 1e-7 with 4 terms.
    const T s  = (m - T(1)) / (m + T(1));
    const T s2 = s * s;
    const T lnm = T(2) * s * (T(1)
                + s2 * (T(1.0 / 3.0)
                + s2 * (T(1.0 / 5.0)
                + s2 *  T(1.0 / 7.0))));

    return lnm + static_cast<T>(e) * std::numbers::ln2_v<T>; // + e * ln2
}

// ============================================================================
// Utility
// ============================================================================

/**
 * @brief Normalises a phase value to the range [0, 2*pi).
 *
 * Optimized for hot paths: avoids std::fmod (slow, hostile to vectorisation)
 * in favour of inverse multiplication and flooring.
 *
 * The result is always inside [0, 2*pi) and as exact as the input allows:
 * measured over |phase| <= 1e6, double stays within 5.9e-11 rad of the exact
 * wrap, while float is off by up to 0.059 rad there, because a float phase
 * of 1e6 rad is itself quantised to 0.0625 rad before the call. Keep long
 * phase accumulators in double, or wrap them on every step.
 *
 * @param phase Phase in radians.
 * @return Phase wrapped safely to [0, 2*pi).
 */
template <FloatType T>
[[nodiscard]] inline T wrapPhase(T phase) noexcept
{
    // floor() correctly handles negative values, preventing branching
    T wrapped = phase - twoPi<T> * std::floor(phase * invTwoPi<T>);
    // Rounding in the k * twoPi product can land wrapped just outside
    // [0, 2*pi) on either side: large phases where the product overshoots
    // the input leave a slightly negative result, and tiny negative phases
    // can round the sum up to exactly twoPi. Enforce the documented
    // half-open range. Order matters: the += branch can itself round up to
    // exactly twoPi, which the second branch then folds to 0.
    if (wrapped < T(0))      wrapped += twoPi<T>;
    if (wrapped >= twoPi<T>) wrapped -= twoPi<T>;
    return wrapped;
}

} // namespace dspark
