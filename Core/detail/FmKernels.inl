// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// FmKernels.inl - the kernels that compute the operators of an FM voice a
// stretch of samples at a time and bring the sum heard down to a lower rate,
// on the vector abstraction of detail/SimdVec.inl. Written once and included once per instruction set into
// the namespace of that copy of Vec (no include guard on purpose):
// Synthesizer.h includes it into dspark::simd and, in x86-64 builds that
// select kernels at run time, again into dspark::simd::avx2 inside SimdOps.h's
// AVX2+FMA region. The includer defines dspark::detail::FmStretch first and
// DSPARK_FM_INLINE (always inline). This file includes nothing.
//
// The samples of a stretch do not depend on one another: an operator reads
// its modulators' outputs at the same sample, and the feedback, which the
// caller works out beforehand from earlier stretches (its loop is at least a
// stretch long). So the lanes of a vector run along the time, and the
// operators are taken one after the other, each over the whole stretch.

/// The position of each lane in its vector, lanes 0 to 3.
inline constexpr double kFmLaneIndex[4] = { 0.0, 1.0, 2.0, 3.0 };

/// The row of a stretch's rows (dspark::detail::FmStretch) that holds the
/// feedback.
inline constexpr int kFmFeedbackRow = 6;

/**
 * sin(x) lane by lane: fastSin()'s reduction and polynomial (DspMath.h)
 * without its branches. x / (2 pi) is rounded to the nearest integer by
 * adding and taking away 1.5 * 2^52 (an FM argument stays far below 2^51),
 * and the fold into [-pi/2, pi/2] is min(|r|, pi - |r|) with r's sign.
 */
template <int W>
DSPARK_FM_INLINE typename Vec<double, W>::V fmSine(typename Vec<double, W>::V x) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    constexpr auto c = ::dspark::detail::fastSinPolynomial<double>;
    const V shift = L::set1(6755399441055744.0);
    const V k = L::sub(L::madd(x, L::set1(::dspark::invTwoPi<double>), shift), shift);
    V r = L::nmadd(k, L::set1(6.28125), x);
    r = L::nmadd(k, L::set1(0.0019353071795864769253), r);
    const V a = L::abs(r);
    const V y = L::flipSignBy(L::minNum(a, L::sub(L::set1(::dspark::pi<double>), a)), r);
    const V y2 = L::mul(y, y);
    V p = L::madd(y2, L::set1(c[4]), L::set1(c[3]));
    p = L::madd(y2, p, L::set1(c[2]));
    p = L::madd(y2, p, L::set1(c[1]));
    p = L::madd(y2, p, L::set1(c[0]));
    return L::mul(y, p);
}

/**
 * One operator over a stretch: the sum of its `Mods` modulator rows (any
 * number when negative: `modCount`) times `index`, then
 * amp * sin(2 pi (phase + i step) + pm) for each sample i.
 */
template <int W, int Mods>
inline void fmOperatorRow(const double* const* mods, int modCount, double phase, double step, double amp,
                          double index, int count, double* out) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    (void) mods;
    (void) modCount;
    const V ph0 = L::set1(phase), st = L::set1(step), level = L::set1(amp), scale = L::set1(index);
    const V turn = L::set1(::dspark::twoPi<double>), advance = L::set1(static_cast<double>(W));
    V at = L::load(kFmLaneIndex);
    for (int i = 0; i < count; i += W)
    {
        V pm;
        if constexpr (Mods == 0)
            pm = L::set1(0.0);
        else if constexpr (Mods == 1)
            pm = L::mul(L::load(mods[0] + i), scale);
        else if constexpr (Mods == 2)
            pm = L::mul(L::add(L::load(mods[0] + i), L::load(mods[1] + i)), scale);
        else
        {
            V sum = L::load(mods[0] + i);
            for (int t = 1; t < modCount; ++t) sum = L::add(sum, L::load(mods[t] + i));
            pm = L::mul(sum, scale);
        }
        const V x = L::madd(L::madd(at, st, ph0), turn, pm);
        L::store(out + i, L::mul(level, fmSine<W>(x)));
        at = L::add(at, advance);
    }
    if constexpr (W == 4) DSPARK_SIMD_AVX2_LEAVE();
}

/// The sum of `n` rows, sample by sample, into `out` (zeros when none).
template <int W>
inline void fmSumRows(const double* const* rows, int n, int count, double* out) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    for (int i = 0; i < count; i += W)
    {
        V sum = L::set1(0.0);
        for (int t = 0; t < n; ++t) sum = L::add(sum, L::load(rows[t] + i));
        L::store(out + i, sum);
    }
    if constexpr (W == 4) DSPARK_SIMD_AVX2_LEAVE();
}

/// A silent operator's row: zeros, and no sine.
template <int W>
inline void fmSilentRow(int count, double* out) noexcept
{
    using L = Vec<double, W>;
    for (int i = 0; i < count; i += W) L::store(out + i, L::set1(0.0));
    if constexpr (W == 4) DSPARK_SIMD_AVX2_LEAVE();
}

/**
 * The feedback's row: out[i] is `depth` times the sum of before[i] to
 * before[count - 1] and last[0] to last[i], those two ends halved (count + 1
 * outputs of the feedback's source, a trapezoid). That is the sum of `before`
 * plus the running sum of last - before less half its last term; the running
 * sum is taken in four quarters side by side and joined afterwards, so that no
 * chain of additions runs the whole stretch. `count` is a multiple of four.
 */
inline void fmFeedbackRow(const double* before, const double* last, double depth, int count, double* out) noexcept
{
    const int quarter = count / 4;
    double whole[4] = {};
    double run[4] = {};
    for (int i = 0; i < quarter; ++i)
        for (int c = 0; c < 4; ++c)
        {
            const int at = c * quarter + i;
            const double d = last[at] - before[at];
            whole[c] += before[at];
            run[c] += d;
            out[at] = run[c] - 0.5 * d;
        }
    double offset = (whole[0] + whole[1]) + (whole[2] + whole[3]);
    for (int c = 0; c < 4; ++c)
    {
        double* q = out + c * quarter;
        for (int i = 0; i < quarter; ++i) q[i] = depth * (q[i] + offset);
        offset += run[c];
    }
}

/**
 * @brief The operators of one FM voice over a stretch of `s.count` samples
 *        (a multiple of four), W lanes at a time.
 *
 * Row kFmFeedbackRow, at rows + kFmFeedbackRow * count, receives the
 * feedback first (fmFeedbackRow() of s.before, s.last and s.depth, in the
 * units of a modulator's output). Operator k's outputs then go to
 * rows + k * count, from the last operator to the first, so that every
 * modulator's row is written before it is read. A silent operator's row is
 * zeros. `heard` receives the sum of the carriers' rows, from the last carrier
 * to the first.
 */
template <int W>
inline void fmStretchLanes(const ::dspark::detail::FmStretch& s, double* rows, double* heard) noexcept
{
    const int count = s.count;
    fmFeedbackRow(s.before, s.last, s.depth, count, rows + kFmFeedbackRow * count);
    for (int k = s.ops - 1; k >= 0; --k)
    {
        double* out = rows + k * count;
        if (((s.live >> k) & 1) == 0)
        {
            fmSilentRow<W>(count, out);
            continue;
        }
        const double* mods[7] = {};
        int n = 0;
        for (int b = k + 1; b <= kFmFeedbackRow; ++b)
            if (((s.modulators[k] >> b) & 1) != 0) mods[n++] = rows + b * count;
        const double ph = s.phase[k], st = s.step[k], amp = s.amp[k];
        switch (n)
        {
            case 0:  fmOperatorRow<W, 0>(mods, n, ph, st, amp, s.index, count, out); break;
            case 1:  fmOperatorRow<W, 1>(mods, n, ph, st, amp, s.index, count, out); break;
            case 2:  fmOperatorRow<W, 2>(mods, n, ph, st, amp, s.index, count, out); break;
            default: fmOperatorRow<W, -1>(mods, n, ph, st, amp, s.index, count, out); break;
        }
    }
    const double* carriers[6] = {};
    int n = 0;
    for (int k = s.ops - 1; k >= 0; --k)
        if (((s.carriers >> k) & 1) != 0) carriers[n++] = rows + k * count;
    fmSumRows<W>(carriers, n, count, heard);
}

/// fmStretchLanes() at this copy's widest vector.
inline void fmStretchKernel(const ::dspark::detail::FmStretch& s, double* rows, double* heard) noexcept
{
    fmStretchLanes<kVecWidth<double>>(s, rows, heard);
}

/**
 * A filter brought down by `rate`: out[q] is the sum over t < length of
 * taps[t] x[q rate + t], for q < outputs (a multiple of four). `length` is a
 * multiple of four and the taps past the filter's own are zeros, so x is read
 * up to x[(outputs - 1) rate + length - 1].
 */
template <int W>
inline void fmDecimateLanes(const double* x, const double* taps, int length, int rate, int outputs,
                            double* out) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    for (int q = 0; q < outputs; q += 4)
    {
        const double* x0 = x + q * rate;
        V a0 = L::set1(0.0);
        V a1 = a0, a2 = a0, a3 = a0;
        for (int t = 0; t < length; t += W)
        {
            const V h = L::load(taps + t);
            a0 = L::madd(h, L::load(x0 + t), a0);
            a1 = L::madd(h, L::load(x0 + rate + t), a1);
            a2 = L::madd(h, L::load(x0 + 2 * rate + t), a2);
            a3 = L::madd(h, L::load(x0 + 3 * rate + t), a3);
        }
        L::sumLanes4(out + q, a0, a1, a2, a3);
    }
    if constexpr (W == 4) DSPARK_SIMD_AVX2_LEAVE();
}

/// fmDecimateLanes() at this copy's widest vector.
inline void fmDecimateKernel(const double* x, const double* taps, int length, int rate, int outputs,
                             double* out) noexcept
{
    fmDecimateLanes<kVecWidth<double>>(x, taps, length, rate, outputs, out);
}
