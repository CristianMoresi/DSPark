// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// HarmonicKernels.inl - the kernel that writes a steady waveform as the sum
// of its harmonics, on the vector abstraction of detail/SimdVec.inl. Written
// once and included once per instruction set into the namespace of that
// copy of Vec (no include guard on purpose): Oscillator.h includes it into
// dspark::simd and, in x86-64 builds that select kernels at run time, again
// into dspark::simd::avx2 inside SimdOps.h's AVX2+FMA region. The includer
// defines DSPARK_HARMONIC_INLINE (always inline). This file includes nothing.

/// Samples one call of harmonicGroupKernel() writes, and those one step of
/// a harmonic's recurrence moves on by.
inline constexpr int kHarmonicGroup = 64;
inline constexpr int kHarmonicStep = 4;
/// Harmonics stepped side by side: with their two values each they fill the
/// registers of an x86-64 and leave two for the sums.
inline constexpr int kHarmonicPass = 7;

/// The sum of seven registers.
DSPARK_HARMONIC_INLINE Vec<double, kVecWidth<double>>::V harmonicSum(
    Vec<double, kVecWidth<double>>::V a, Vec<double, kVecWidth<double>>::V b, Vec<double, kVecWidth<double>>::V c,
    Vec<double, kVecWidth<double>>::V d, Vec<double, kVecWidth<double>>::V e, Vec<double, kVecWidth<double>>::V f,
    Vec<double, kVecWidth<double>>::V g) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    return L::add(L::add(L::add(a, b), L::add(c, d)), L::add(L::add(e, f), g));
}

/// What a pass adds to the samples of one step.
DSPARK_HARMONIC_INLINE void harmonicEmit(double* sum, Vec<double, kVecWidth<double>>::V total) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    L::store(sum, L::add(total, L::load(sum)));
}

/**
 * kHarmonicPass harmonics over a group, each by the recurrence of a sinusoid
 * taken every kHarmonicStep samples: x[J + 1] = turn * x[J] - x[J - 1], x[J]
 * the harmonic's samples of step J and turn twice the cosine of what it
 * advances by in a step. One product a harmonic and step, whatever the step
 * holds: the registers of a harmonic are the consecutive samples of a step
 * (or part of them: `s`, `t` and `sum` come moved on to the part's first
 * sample).
 *
 * s: for each harmonic, the samples of the group's first step and of the
 * step before it, kHarmonicStep doubles each; left as the next group's.
 * t: the turn of each harmonic, kHarmonicStep times.
 */
inline void harmonicFastPass(double* s, const double* t, double* sum) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    V c0 = L::load(s), p0 = L::load(s + 4), c1 = L::load(s + 8), p1 = L::load(s + 12);
    V c2 = L::load(s + 16), p2 = L::load(s + 20), c3 = L::load(s + 24), p3 = L::load(s + 28);
    V c4 = L::load(s + 32), p4 = L::load(s + 36), c5 = L::load(s + 40), p5 = L::load(s + 44);
    V c6 = L::load(s + 48), p6 = L::load(s + 52);
    // Two steps a turn: the older value is written over, and the two change
    // places.
    for (int j = 0; j < kHarmonicGroup; j += 2 * kHarmonicStep)
    {
        harmonicEmit(sum + j, harmonicSum(c0, c1, c2, c3, c4, c5, c6));
        p0 = L::msub(L::load(t), c0, p0);
        p1 = L::msub(L::load(t + 4), c1, p1);
        p2 = L::msub(L::load(t + 8), c2, p2);
        p3 = L::msub(L::load(t + 12), c3, p3);
        p4 = L::msub(L::load(t + 16), c4, p4);
        p5 = L::msub(L::load(t + 20), c5, p5);
        p6 = L::msub(L::load(t + 24), c6, p6);
        harmonicEmit(sum + j + kHarmonicStep, harmonicSum(p0, p1, p2, p3, p4, p5, p6));
        c0 = L::msub(L::load(t), p0, c0);
        c1 = L::msub(L::load(t + 4), p1, c1);
        c2 = L::msub(L::load(t + 8), p2, c2);
        c3 = L::msub(L::load(t + 12), p3, c3);
        c4 = L::msub(L::load(t + 16), p4, c4);
        c5 = L::msub(L::load(t + 20), p5, c5);
        c6 = L::msub(L::load(t + 24), p6, c6);
    }
    L::store(s, c0);
    L::store(s + 4, p0);
    L::store(s + 8, c1);
    L::store(s + 12, p1);
    L::store(s + 16, c2);
    L::store(s + 20, p2);
    L::store(s + 24, c3);
    L::store(s + 28, p3);
    L::store(s + 32, c4);
    L::store(s + 36, p4);
    L::store(s + 40, c5);
    L::store(s + 44, p5);
    L::store(s + 48, c6);
    L::store(s + 52, p6);
}

/// One step of a harmonic of harmonicSlowPass(): x = c x + s d and
/// d = k x + s d, both from the values before.
DSPARK_HARMONIC_INLINE void harmonicSlowStep(Vec<double, kVecWidth<double>>::V& x, Vec<double, kVecWidth<double>>::V& d,
                                             const double* c, const double* k) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    const L::V carried = L::mul(L::load(k + 4), d);
    d = L::madd(L::load(k), x, carried);
    x = L::madd(L::load(c), x, carried);
}

/**
 * kHarmonicPass harmonics over a group, for those that advance by almost a
 * whole number of half turns in a step. There the turn of harmonicFastPass()
 * is within a rounding of 2 or -2 and no longer holds the harmonic's
 * frequency, so the harmonic is kept as its samples x and what they differ
 * by from the step before, d = x[J] - sign * x[J - 1] (sign the turn's):
 * x[J + 1] = sign ((1 - kappa) x[J] + d[J]) and
 * d[J + 1] = sign (d[J] - kappa x[J]), kappa = 4 sin^2 of half of what the
 * advance is off the half turns by, small and held to its last bit.
 *
 * s: for each harmonic, x and d of the group's first step; left as the next
 * group's. c: sign (1 - kappa) of each, kHarmonicStep times. k: -sign kappa
 * and then sign, kHarmonicStep times each.
 */
inline void harmonicSlowPass(double* s, const double* c, const double* k, double* sum) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    V x0 = L::load(s), d0 = L::load(s + 4), x1 = L::load(s + 8), d1 = L::load(s + 12);
    V x2 = L::load(s + 16), d2 = L::load(s + 20), x3 = L::load(s + 24), d3 = L::load(s + 28);
    V x4 = L::load(s + 32), d4 = L::load(s + 36), x5 = L::load(s + 40), d5 = L::load(s + 44);
    V x6 = L::load(s + 48), d6 = L::load(s + 52);
    for (int j = 0; j < kHarmonicGroup; j += kHarmonicStep)
    {
        harmonicEmit(sum + j, harmonicSum(x0, x1, x2, x3, x4, x5, x6));
        harmonicSlowStep(x0, d0, c, k);
        harmonicSlowStep(x1, d1, c + 4, k + 8);
        harmonicSlowStep(x2, d2, c + 8, k + 16);
        harmonicSlowStep(x3, d3, c + 12, k + 24);
        harmonicSlowStep(x4, d4, c + 16, k + 32);
        harmonicSlowStep(x5, d5, c + 20, k + 40);
        harmonicSlowStep(x6, d6, c + 24, k + 48);
    }
    L::store(s, x0);
    L::store(s + 4, d0);
    L::store(s + 8, x1);
    L::store(s + 12, d1);
    L::store(s + 16, x2);
    L::store(s + 20, d2);
    L::store(s + 24, x3);
    L::store(s + 28, d3);
    L::store(s + 32, x4);
    L::store(s + 36, d4);
    L::store(s + 40, x5);
    L::store(s + 44, d5);
    L::store(s + 48, x6);
    L::store(s + 52, d6);
}

/**
 * @brief Writes kHarmonicGroup samples of a sum of harmonics and moves the
 *        harmonics on to the next group.
 *
 * Every harmonic is a sinusoid, and a sinusoid taken every kHarmonicStep
 * samples follows a recurrence of two terms: the kernel keeps, for each
 * harmonic, the samples of one step and of the step before, and each step
 * takes one product and one difference for the whole step. So the sum costs
 * a product for every harmonic and four samples, and it is taken in double
 * precision whatever the type of the samples: no sample carries more than
 * the rounding of its own conversion. (Taken as a polynomial of the
 * fundamental's phasor in float, the phasor's rounding, which every term
 * multiplies by, left a noise that grew with the number of terms.)
 *
 * `state` holds fastSlots harmonics for harmonicFastPass() and then
 * slowSlots for harmonicSlowPass(), eight doubles each; `turns` their turns
 * (the slow ones' first factor), four doubles each; `slow` the slow ones'
 * other two factors, eight doubles each. Both counts are multiples of
 * kHarmonicPass, and the slots that hold no harmonic are all zeros. The
 * caller seeds the state from the phase now and then:
 * what a recurrence drifts by in between is far below a double's own
 * rounding of the sum.
 */
template <typename Out>
void harmonicGroupKernel(Out* out, double* state, const double* turns, const double* slow, int fastSlots,
                         int slowSlots) noexcept
{
    constexpr int kWidth = kVecWidth<double>;
    alignas(64) double sum[kHarmonicGroup] = {};
    // A register holds kWidth of a step's samples: one part of the step at
    // a time, all its harmonics.
    for (int part = 0; part < kHarmonicStep; part += kWidth)
    {
        for (int h = 0; h < fastSlots; h += kHarmonicPass)
            harmonicFastPass(state + 8 * h + part, turns + 4 * h + part, sum + part);
        for (int h = 0; h < slowSlots; h += kHarmonicPass)
        {
            const int at = fastSlots + h;
            harmonicSlowPass(state + 8 * at + part, turns + 4 * at + part, slow + 8 * h + part, sum + part);
        }
    }
    for (int j = 0; j < kHarmonicGroup; ++j)
        out[j] = static_cast<Out>(sum[j]);
}
