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
inline constexpr int kHarmonicGroup = 32;

/// One step of the sum over the harmonics: (re, im) = (re, im) * (c, s) + (a, b).
template <typename T>
DSPARK_HARMONIC_INLINE void harmonicStep(typename Vec<T, kVecWidth<T>>::V& re, typename Vec<T, kVecWidth<T>>::V& im,
                                         typename Vec<T, kVecWidth<T>>::V c, typename Vec<T, kVecWidth<T>>::V s,
                                         typename Vec<T, kVecWidth<T>>::V a, typename Vec<T, kVecWidth<T>>::V b) noexcept
{
    using L = Vec<T, kVecWidth<T>>;
    const typename L::V next = L::madd(re, c, L::nmadd(im, s, a));
    im = L::madd(im, c, L::madd(re, s, b));
    re = next;
}

/**
 * @brief Writes kHarmonicGroup samples of a sum of harmonics.
 *
 * Sample j is the imaginary part of a polynomial at
 * z = (zr + i zi) (laneCos[j] + i laneSin[j]): the unit phasor of the
 * fundamental at the group's first sample, turned by the phase the j-th
 * sample is ahead of it. The coefficients come highest term first,
 * d_n = coefRe[count - n] + i coefIm[count - n] for n = 1 .. count.
 *
 * With `odd` false the terms are the harmonics, d_1 z + d_2 z^2 + ... +
 * d_count z^count, taken as (((d_count z + d_count-1) z + ...) z + d_1) z.
 * With `odd` true they are the odd harmonics alone, d_1 z + d_2 z^3 + ... +
 * d_count z^(2 count - 1), taken the same way in z squared and times z: half
 * the steps for a waveform that has no even ones. Either way a product and a
 * sum per term that stay as accurate as their terms.
 *
 * Four registers of samples run side by side, because each step waits for
 * the one before it: the group then costs what its operations cost, not
 * their latencies in a row.
 */
template <typename T>
void harmonicGroupKernel(T* out, T zr, T zi, const T* laneCos, const T* laneSin, const T* coefRe, const T* coefIm,
                         int count, bool odd) noexcept
{
    constexpr int kWidth = kVecWidth<T>;
    using L = Vec<T, kWidth>;
    using V = typename L::V;
    // The phasor of every sample of the group.
    alignas(64) T zc[kHarmonicGroup];
    alignas(64) T zs[kHarmonicGroup];
    const V vr = L::set1(zr), vi = L::set1(zi);
    for (int j = 0; j < kHarmonicGroup; j += kWidth)
    {
        const V lc = L::load(laneCos + j), ls = L::load(laneSin + j);
        L::store(zc + j, L::mulSub(vr, lc, vi, ls));
        L::store(zs + j, L::mulAdd(vr, ls, vi, lc));
    }
    // What the sum is a polynomial of: the phasor, or its square.
    alignas(64) T wc[kHarmonicGroup];
    alignas(64) T ws[kHarmonicGroup];
    const T* pc = zc;
    const T* ps = zs;
    if (odd)
    {
        for (int j = 0; j < kHarmonicGroup; j += kWidth)
        {
            const V c = L::load(zc + j), s = L::load(zs + j);
            const V cross = L::mul(c, s);
            L::store(wc + j, L::mulSub(c, c, s, s));
            L::store(ws + j, L::add(cross, cross));
        }
        pc = wc;
        ps = ws;
    }
    for (int j = 0; j < kHarmonicGroup; j += 4 * kWidth)
    {
        const T* const c = pc + j;
        const T* const s = ps + j;
        V re0 = L::set1(coefRe[0]), im0 = L::set1(coefIm[0]);
        V re1 = re0, im1 = im0, re2 = re0, im2 = im0, re3 = re0, im3 = im0;
        for (int k = 1; k < count; ++k)
        {
            const V a = L::set1(coefRe[k]), b = L::set1(coefIm[k]);
            harmonicStep<T>(re0, im0, L::load(c), L::load(s), a, b);
            harmonicStep<T>(re1, im1, L::load(c + kWidth), L::load(s + kWidth), a, b);
            harmonicStep<T>(re2, im2, L::load(c + 2 * kWidth), L::load(s + 2 * kWidth), a, b);
            harmonicStep<T>(re3, im3, L::load(c + 3 * kWidth), L::load(s + 3 * kWidth), a, b);
        }
        // The last product, by z: only its imaginary part is wanted.
        const T* const fc = zc + j;
        const T* const fs = zs + j;
        L::store(out + j, L::mulAdd(re0, L::load(fs), im0, L::load(fc)));
        L::store(out + j + kWidth, L::mulAdd(re1, L::load(fs + kWidth), im1, L::load(fc + kWidth)));
        L::store(out + j + 2 * kWidth, L::mulAdd(re2, L::load(fs + 2 * kWidth), im2, L::load(fc + 2 * kWidth)));
        L::store(out + j + 3 * kWidth, L::mulAdd(re3, L::load(fs + 3 * kWidth), im3, L::load(fc + 3 * kWidth)));
    }
}
