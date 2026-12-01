// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// PolyBlepKernels.inl - the PolyBLEP saw and pulse written several samples at
// a time, on the vector abstraction of detail/SimdVec.inl. Written once and
// included once per instruction set into the namespace of that copy of Vec
// (no include guard on purpose): Oscillator.h includes it into dspark::simd
// and, in x86-64 builds that select kernels at run time, again into
// dspark::simd::avx2 inside SimdOps.h's AVX2+FMA region. Only where Vec has
// at least two doubles to a register (SSE2, AVX2, NEON). The includer defines
// DSPARK_OSC_ROUNDED (see Oscillator.h). This file includes nothing.

#if defined(DSPARK_SIMD_SSE2) || defined(DSPARK_SIMD_NEON)

/// The PolyBLEP residual of every lane's phase x (`inc` the increment,
/// `top` = 1 - inc): what Oscillator's polyBlep() returns for each,
/// operation for operation, with the branch taken by a selection. One
/// division a lane: the position over the increment is (x - c) / inc, c 0
/// just after the discontinuity and 1 just before it, the same quotient the
/// per-sample formula takes in either case. Each square is rounded on its
/// own (a compiler fuses a vector product with the sum after it as readily
/// as a scalar one).
inline Vec<double, kVecWidth<double>>::V plainBlepOf(Vec<double, kVecWidth<double>>::V x, Vec<double, kVecWidth<double>>::V inc,
                                                     Vec<double, kVecWidth<double>>::V top) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    const L::V one = L::set1(1.0), zero = L::set1(0.0);
    const L::M before = L::lt(top, x);
    const L::V t = L::div(L::sub(x, L::select(before, one, zero)), inc);
    L::V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
    // Just after: t + t - t * t - 1; just before: t * t + t + t + 1.
    const L::V after = L::sub(L::sub(L::add(t, t), square), one);
    const L::V ahead = L::add(L::add(L::add(square, t), t), one);
    return L::select(L::lt(x, inc), after, L::select(before, ahead, zero));
}

/// A register's samples to `out`, converted to float in the register.
template <int W = kVecWidth<double>>
inline void plainBlepStore(float* out, typename Vec<double, W>::V v) noexcept
{
#if defined(DSPARK_SIMD_NEON)
    vst1_f32(out, vcvt_f32_f64(v));
#else
    if constexpr (W == 4) _mm_storeu_ps(out, _mm256_cvtpd_ps(v));
    else _mm_storel_pi(reinterpret_cast<__m64*>(out), _mm_cvtpd_ps(v));
#endif
}
template <int W = kVecWidth<double>>
inline void plainBlepStore(double* out, typename Vec<double, W>::V v) noexcept
{
    Vec<double, W>::store(out, v);
}

/**
 * @brief n samples of a PolyBLEP waveform from the phase `ph` on, by `inc`
 *        a sample (both on the oscillator's phase grid, inc at most 0.5):
 *        Kind 0 the saw, 1 the pulse of `width` less `dc`.
 *
 * Lane k of a register holds the phase k samples on, wrapped, and a register
 * moves on by the register's samples at once: every sum is exact on the
 * grid, so each lane holds the phase the per-sample recursion reaches. The
 * waveform is then Oscillator's per-sample formula on every lane (see
 * plainBlepOf()), and each sample is what getNextSample() returns, bit for
 * bit.
 */
template <int Kind, typename Out>
inline void plainBlepKernel(Out* out, int n, double ph, double inc, double width, double dc) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    constexpr int kWidth = kVecWidth<double>;
    const V incV = L::set1(inc), top = L::set1(1.0 - inc), one = L::set1(1.0);
    [[maybe_unused]] const V two = L::set1(2.0), minusOne = L::set1(-1.0);
    [[maybe_unused]] const V edge = L::set1(width), back = L::set1(1.0 - width), off = L::set1(dc);
    // The lanes' phases as the per-sample recursion reaches them, one
    // increment at a time: a sum of several could pass 2, where the grid's
    // last bit no longer fits a double.
    alignas(32) double lane[kWidth];
    double x = ph;
    for (int k = 0; k < kWidth; ++k)
    {
        lane[k] = x;
        x += inc;
        if (x >= 1.0) x -= 1.0;
    }
    V p = L::load(lane);
    double s = static_cast<double>(kWidth) * inc;
    while (s >= 1.0) s -= 1.0;
    const V step = L::set1(s);
    const auto valueAt = [&](V q) noexcept {
        if constexpr (Kind == 0)
        {
            return L::sub(L::sub(L::mul(two, q), one), plainBlepOf(q, incV, top));
        }
        else
        {
            V raw = L::add(L::select(L::lt(q, edge), one, minusOne), plainBlepOf(q, incV, top));
            V half = L::add(q, back);
            half = L::select(L::lt(half, one), half, L::sub(half, one));
            raw = L::sub(raw, plainBlepOf(half, incV, top));
            return L::sub(raw, off);
        }
    };
    int i = 0;
    for (; i + kWidth <= n; i += kWidth)
    {
        plainBlepStore(out + i, valueAt(p));
        p = L::add(p, step);
        p = L::select(L::lt(p, one), p, L::sub(p, one));
    }
    if (i < n)
    {
        L::store(lane, valueAt(p));
        for (int k = 0; i + k < n; ++k)
            out[i + k] = static_cast<Out>(lane[k]);
    }
}

#endif
