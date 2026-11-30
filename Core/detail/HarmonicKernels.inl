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
/// Harmonics of harmonicSlowPass(): two of each sign.
inline constexpr int kHarmonicSlowPass = 4;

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

/// One step of a harmonic of harmonicSlowPass(): y = c y + h and
/// h = h - kappa y, both from the values before. k holds c and then kappa,
/// kHarmonicStep times each.
DSPARK_HARMONIC_INLINE void harmonicSlowStep(Vec<double, kVecWidth<double>>::V& y, Vec<double, kVecWidth<double>>::V& h,
                                             const double* k) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    const L::V held = y;
    y = L::madd(L::load(k), held, h);
    h = L::nmadd(L::load(k + 4), held, h);
}

/**
 * kHarmonicSlowPass harmonics over a group, for those that advance by almost
 * a whole number of half turns in a step. There the turn of
 * harmonicFastPass() is within a rounding of 2 or -2 and no longer holds
 * the harmonic's frequency, so the harmonic is kept as its samples and what
 * they differ by from the step before, both with the sign that the half
 * turns give them taken out: y[J] = sign^J x[J] and
 * h[J] = sign^J (x[J] - sign x[J - 1]) follow
 * y[J + 1] = (1 - kappa) y[J] + h[J] and h[J + 1] = h[J] - kappa y[J],
 * kappa = 4 sin^2 of half of what the advance is off the half turns by,
 * small and held to its last bit. The first two harmonics are those whose
 * sign is 1; the last two those whose sign is -1, taken off on the odd
 * steps (a group starts on an even one).
 *
 * s: for each harmonic, y and h of the group's first step; left as the next
 * group's. k: 1 - kappa and kappa of each, kHarmonicStep times each.
 */
inline void harmonicSlowPass(double* s, const double* k, double* sum) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    V y0 = L::load(s), h0 = L::load(s + 4), y1 = L::load(s + 8), h1 = L::load(s + 12);
    V y2 = L::load(s + 16), h2 = L::load(s + 20), y3 = L::load(s + 24), h3 = L::load(s + 28);
    for (int j = 0; j < kHarmonicGroup; j += 2 * kHarmonicStep)
    {
        harmonicEmit(sum + j, L::add(L::add(y0, y1), L::add(y2, y3)));
        harmonicSlowStep(y0, h0, k);
        harmonicSlowStep(y1, h1, k + 8);
        harmonicSlowStep(y2, h2, k + 16);
        harmonicSlowStep(y3, h3, k + 24);
        harmonicEmit(sum + j + kHarmonicStep, L::sub(L::add(y0, y1), L::add(y2, y3)));
        harmonicSlowStep(y0, h0, k);
        harmonicSlowStep(y1, h1, k + 8);
        harmonicSlowStep(y2, h2, k + 16);
        harmonicSlowStep(y3, h3, k + 24);
    }
    L::store(s, y0);
    L::store(s + 4, h0);
    L::store(s + 8, y1);
    L::store(s + 12, h1);
    L::store(s + 16, y2);
    L::store(s + 20, h2);
    L::store(s + 24, y3);
    L::store(s + 28, h3);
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
 * A harmonic that advances by exactly a whole number of half turns in a
 * step repeats its four samples at every step, or at every other one with
 * the sign changed: those take no recurrence at all. `still` is their sum
 * on the even steps and then on the odd ones, kHarmonicStep doubles each.
 * One that only nearly does goes to harmonicSlowPass() (`slowState` and
 * `slowFactors`, when `slowPass`).
 *
 * `state` holds fastSlots harmonics for harmonicFastPass(), eight doubles
 * each, and `turns` their turns, four doubles each. fastSlots is a multiple
 * of kHarmonicPass, and the slots that hold no harmonic are all zeros. The
 * caller seeds the state from the phase now and then: what a recurrence
 * drifts by in between is far below a double's own rounding of the sum.
 */
template <typename Out>
void harmonicGroupKernel(Out* out, double* state, const double* turns, double* slowState, const double* slowFactors,
                         const double* still, int fastSlots, bool slowPass) noexcept
{
    constexpr int kWidth = kVecWidth<double>;
    using L = Vec<double, kWidth>;
    alignas(64) double sum[kHarmonicGroup];
    // A register holds kWidth of a step's samples: one part of the step at
    // a time, all its harmonics.
    for (int part = 0; part < kHarmonicStep; part += kWidth)
    {
        const L::V even = L::load(still + part), odd = L::load(still + kHarmonicStep + part);
        for (int j = 0; j < kHarmonicGroup; j += 2 * kHarmonicStep)
        {
            L::store(sum + j + part, even);
            L::store(sum + j + kHarmonicStep + part, odd);
        }
        for (int h = 0; h < fastSlots; h += kHarmonicPass)
            harmonicFastPass(state + 8 * h + part, turns + 4 * h + part, sum + part);
        if (slowPass)
            harmonicSlowPass(slowState + part, slowFactors + part, sum + part);
    }
    for (int j = 0; j < kHarmonicGroup; ++j)
        out[j] = static_cast<Out>(sum[j]);
}
