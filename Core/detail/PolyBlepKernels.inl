// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// PolyBlepKernels.inl - the PolyBLEP waveforms written several samples at a
// time, on the vector abstraction of detail/SimdVec.inl. Written once and
// included once per instruction set into the namespace of that copy of Vec
// (no include guard on purpose): Oscillator.h includes it into dspark::simd
// and, in x86-64 builds that select kernels at run time, again into
// dspark::simd::avx2 inside SimdOps.h's AVX2+FMA region. Only where Vec has
// at least two doubles to a register (SSE2, AVX2, NEON). The includer defines
// DSPARK_OSC_ROUNDED (see Oscillator.h). This file includes nothing.

#if defined(DSPARK_SIMD_SSE2) || defined(DSPARK_SIMD_NEON)

/// The PolyBLEP residual of every lane's phase x, for the increment whose
/// reciprocal is `r` (`inc` and `top` = 1 - inc): what Oscillator's
/// polyBlep() returns for each, operation for operation (each product
/// rounded on its own, as the per-sample formula has it), with the branch
/// taken by a selection.
inline Vec<double, kVecWidth<double>>::V plainBlepOf(Vec<double, kVecWidth<double>>::V x, Vec<double, kVecWidth<double>>::V inc,
                                                     Vec<double, kVecWidth<double>>::V top, Vec<double, kVecWidth<double>>::V r) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    const L::V one = L::set1(1.0);
    // Just after the discontinuity: t + t - t * t - 1, t = x / inc. The
    // square is rounded on its own (a compiler fuses a vector product with
    // the sum after it as readily as a scalar one).
    const L::V t1 = L::mul(x, r);
    L::V square1 = L::mul(t1, t1);
    DSPARK_OSC_ROUNDED(square1);
    const L::V after = L::sub(L::sub(L::add(t1, t1), square1), one);
    // Just before it: t * t + t + t + 1, t = (x - 1) / inc.
    const L::V t2 = L::mul(L::sub(x, one), r);
    L::V square2 = L::mul(t2, t2);
    DSPARK_OSC_ROUNDED(square2);
    const L::V before = L::add(L::add(L::add(square2, t2), t2), one);
    return L::select(L::lt(x, inc), after, L::select(L::lt(top, x), before, L::set1(0.0)));
}

/**
 * @brief n samples of a PolyBLEP waveform from the phase `ph` on, by `inc`
 *        a sample (both on the oscillator's phase grid, inc at most 0.5):
 *        Kind 0 the saw, 1 the pulse of `width` less `dc`, 2 the triangle's
 *        drive (the square of half width, before its integrator).
 *
 * Lane k of a register holds the phase k samples on, wrapped, and a register
 * moves on by the register's samples at once: every sum is exact on the
 * grid, so each lane holds the phase the per-sample recursion reaches. The
 * waveform is then Oscillator's per-sample formula on every lane (see
 * plainBlepOf()), and each sample is what getNextSample() returns, bit for
 * bit.
 *
 * Each register's samples go to `take(i, values, m)`: the m (at most a
 * register's) samples from the i-th on, as doubles. The caller stores them,
 * or runs the triangle's integrator over them, register by register: the
 * integrator's chain then runs beside the next register's waveform.
 */
template <int Kind, typename Take>
inline void plainBlepKernel(int n, double ph, double inc, double width, double dc, Take& take) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    constexpr int kWidth = kVecWidth<double>;
    const V incV = L::set1(inc), top = L::set1(1.0 - inc), r = L::set1(1.0 / inc), one = L::set1(1.0);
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
    for (int i = 0; i < n; i += kWidth)
    {
        V value;
        if constexpr (Kind == 0)
        {
            value = L::sub(L::sub(L::mul(two, p), one), plainBlepOf(p, incV, top, r));
        }
        else
        {
            V raw = L::add(L::select(L::lt(p, edge), one, minusOne), plainBlepOf(p, incV, top, r));
            V half = L::add(p, back);
            half = L::select(L::lt(half, one), half, L::sub(half, one));
            raw = L::sub(raw, plainBlepOf(half, incV, top, r));
            if constexpr (Kind == 1) value = L::sub(raw, off);
            else value = raw;
        }
        L::store(lane, value);
        take(i, lane, (n - i < kWidth) ? n - i : kWidth);
        p = L::add(p, step);
        p = L::select(L::lt(p, one), p, L::sub(p, one));
    }
}

#endif
