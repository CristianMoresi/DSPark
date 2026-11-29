// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// HarmonicKernels.inl - the kernel that writes a steady waveform as the sum
// of its harmonics, on the vector abstraction of detail/SimdVec.inl. Written
// once and included once per instruction set into the namespace of that
// copy of Vec (no include guard on purpose): Oscillator.h includes it into
// dspark::simd and, in x86-64 builds that select kernels at run time, again
// into dspark::simd::avx2 inside SimdOps.h's AVX2+FMA region. The includer
// defines DSPARK_HARMONIC_INLINE (always inline). This file includes nothing.

/// Samples one call of harmonicGroupKernel() writes.
inline constexpr int kHarmonicGroup = 48;
/// Copies of every coefficient side by side where the kernel reads them: a
/// register's worth on the widest kernels, so that it takes them straight
/// from memory.
inline constexpr int kHarmonicCopies = 4;

/// One step of a sum over the harmonics, in place: `before` becomes
/// alpha * last - (before - c), the coefficient c read negated from negCoef.
/// The caller takes it for the last value from there on.
DSPARK_HARMONIC_INLINE void harmonicStep(const Vec<double, kVecWidth<double>>::V& last,
                                         Vec<double, kVecWidth<double>>::V& before,
                                         const Vec<double, kVecWidth<double>>::V& alpha, const double* negCoef) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    before = L::msub(alpha, last, L::add(before, L::load(negCoef)));
}

/**
 * @brief Writes kHarmonicGroup samples of a sum of harmonics.
 *
 * Sample j is the sum over the terms n = 1 .. count of
 * a_n cos(k theta) + b_n sin(k theta), theta the angle of
 * (zr + i zi) (laneCos[j] + i laneSin[j]): the unit phasor of the
 * fundamental at the group's first sample, turned by the phase the j-th
 * sample is ahead of it. With `odd` false the terms are the harmonics,
 * k = n; with `odd` true the odd ones alone, k = 2 n - 1: half the steps for
 * a waveform that has no even ones. The coefficients come negated, highest
 * term first and kHarmonicCopies times each: -a_n at
 * negCos[kHarmonicCopies * (count - n)] and -b_n at the same place of negSin.
 *
 * Each of the two sums is taken with the recurrence of the cosines and
 * sines of the multiples of an angle (Clenshaw's): u_k = c_k + alpha u_k+1
 * - u_k+2, alpha twice the cosine of the angle from one term to the next,
 * and the sum from the last two values. A product and two sums a term,
 * against the two products of a polynomial in the phasor, so the sums can
 * be taken in double precision, whatever the type of the samples, at the
 * cost of a polynomial in float: no sample carries more than the rounding
 * of its own conversion. In float the phasor's rounding alone, which every
 * step multiplies by, left a noise that grew with the number of terms.
 *
 * Three registers of samples run side by side, because each step waits for
 * the one before it: with their two sums, six recurrences that share out
 * the multipliers, their twelve values and three multipliers in the
 * registers of an x86-64.
 */
template <typename Out>
void harmonicGroupKernel(Out* out, double zr, double zi, const double* laneCos, const double* laneSin,
                         const double* negCos, const double* negSin, int count, bool odd) noexcept
{
    constexpr int kWidth = kVecWidth<double>;
    using L = Vec<double, kWidth>;
    using V = typename L::V;
    // The phasor of every sample of the group, and what the recurrence
    // multiplies by: twice the cosine of its angle, or of twice its angle.
    alignas(64) double zc[kHarmonicGroup];
    alignas(64) double zs[kHarmonicGroup];
    alignas(64) double turn[kHarmonicGroup];
    alignas(64) double sum[kHarmonicGroup];
    const V vr = L::set1(zr), vi = L::set1(zi);
    for (int j = 0; j < kHarmonicGroup; j += kWidth)
    {
        const V lc = L::load(laneCos + j), ls = L::load(laneSin + j);
        const V c = L::mulSub(vr, lc, vi, ls), s = L::mulAdd(vr, ls, vi, lc);
        L::store(zc + j, c);
        L::store(zs + j, s);
        const V twice = L::add(c, c);
        L::store(turn + j, odd ? L::mulSub(twice, c, L::add(s, s), s) : twice);
    }
    const V zero = L::set1(0.0);
    for (int j = 0; j < kHarmonicGroup; j += 3 * kWidth)
    {
        const V t0 = L::load(turn + j), t1 = L::load(turn + j + kWidth), t2 = L::load(turn + j + 2 * kWidth);
        // The cosines' sum (a: its last value, b: the one before) and the
        // sines' (c, d), for each of the three registers.
        V a0 = zero, a1 = zero, a2 = zero, b0 = zero, b1 = zero, b2 = zero;
        V c0 = zero, c1 = zero, c2 = zero, d0 = zero, d1 = zero, d2 = zero;
        int k = 0;
        // Two terms a turn: the value before the last is written over, and
        // the two change places.
        for (; k + 2 <= count; k += 2)
        {
            const double* const kc = negCos + kHarmonicCopies * k;
            const double* const ks = negSin + kHarmonicCopies * k;
            harmonicStep(a0, b0, t0, kc);
            harmonicStep(a1, b1, t1, kc);
            harmonicStep(a2, b2, t2, kc);
            harmonicStep(c0, d0, t0, ks);
            harmonicStep(c1, d1, t1, ks);
            harmonicStep(c2, d2, t2, ks);
            harmonicStep(b0, a0, t0, kc + kHarmonicCopies);
            harmonicStep(b1, a1, t1, kc + kHarmonicCopies);
            harmonicStep(b2, a2, t2, kc + kHarmonicCopies);
            harmonicStep(d0, c0, t0, ks + kHarmonicCopies);
            harmonicStep(d1, c1, t1, ks + kHarmonicCopies);
            harmonicStep(d2, c2, t2, ks + kHarmonicCopies);
        }
        if (k < count)
        {
            const double* const kc = negCos + kHarmonicCopies * k;
            const double* const ks = negSin + kHarmonicCopies * k;
            harmonicStep(a0, b0, t0, kc);
            harmonicStep(a1, b1, t1, kc);
            harmonicStep(a2, b2, t2, kc);
            harmonicStep(c0, d0, t0, ks);
            harmonicStep(c1, d1, t1, ks);
            harmonicStep(c2, d2, t2, ks);
            V held = a0; a0 = b0; b0 = held;
            held = a1; a1 = b1; b1 = held;
            held = a2; a2 = b2; b2 = held;
            held = c0; c0 = d0; d0 = held;
            held = c1; c1 = d1; d1 = held;
            held = c2; c2 = d2; d2 = held;
        }
        // The sums from the last two values of each recurrence. For the
        // harmonics, a cos - b and c sin; for the odd ones, (a - b) cos and
        // (c + d) sin.
        const V x0 = L::load(zc + j), x1 = L::load(zc + j + kWidth), x2 = L::load(zc + j + 2 * kWidth);
        const V y0 = L::load(zs + j), y1 = L::load(zs + j + kWidth), y2 = L::load(zs + j + 2 * kWidth);
        if (odd)
        {
            L::store(sum + j, L::madd(L::sub(a0, b0), x0, L::mul(L::add(c0, d0), y0)));
            L::store(sum + j + kWidth, L::madd(L::sub(a1, b1), x1, L::mul(L::add(c1, d1), y1)));
            L::store(sum + j + 2 * kWidth, L::madd(L::sub(a2, b2), x2, L::mul(L::add(c2, d2), y2)));
        }
        else
        {
            L::store(sum + j, L::madd(c0, y0, L::msub(a0, x0, b0)));
            L::store(sum + j + kWidth, L::madd(c1, y1, L::msub(a1, x1, b1)));
            L::store(sum + j + 2 * kWidth, L::madd(c2, y2, L::msub(a2, x2, b2)));
        }
    }
    for (int j = 0; j < kHarmonicGroup; ++j)
        out[j] = static_cast<Out>(sum[j]);
}
