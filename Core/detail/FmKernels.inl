// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// FmKernels.inl - the kernels that compute the operators of an FM voice a
// stretch of samples at a time and bring the sum heard down to a lower rate,
// on the vector abstraction of detail/SimdVec.inl. Written once and included once per instruction set into
// the namespace of that copy of Vec (no include guard on purpose):
// Synthesizer.h includes it into dspark::simd and, in x86-64 builds that
// select kernels at run time, again into dspark::simd::avx2 inside SimdOps.h's
// AVX2+FMA region. The includer defines dspark::detail::FmStretch,
// dspark::detail::FmRun and dspark::detail::kFmRunLength first, and
// DSPARK_FM_INLINE (always inline). This file includes nothing.
//
// fm.rate High (fmStretchKernel()): the samples of a stretch do not depend on
// one another: an operator reads its modulators' outputs at the same sample,
// and the feedback, which the caller works out beforehand from earlier
// stretches (its loop is at least a stretch long). So the lanes of a vector
// run along the time, and the operators are taken one after the other, each
// over the whole stretch.
//
// fm.rate Standard (fmRunKernel()): the feedback reaches back one sample, so
// its loop runs sample by sample on its own (a chain of dependent operations),
// and every other operator runs W samples at a time. At a shared
// phase the two branches can advance together.

/// The position of each lane in its vector, lanes 0 to 3.
inline constexpr double kFmLaneIndex[4] = { 0.0, 1.0, 2.0, 3.0 };

/// The row of a stretch's rows (dspark::detail::FmStretch) that holds the
/// feedback.
inline constexpr int kFmFeedbackRow = 6;

/// x rounded to the nearest whole number, ties to even, for |x| below 2^51:
/// adding and taking away 1.5 * 2^52 leaves no fraction behind.
template <int W>
DSPARK_FM_INLINE typename Vec<double, W>::V fmNearest(typename Vec<double, W>::V x) noexcept
{
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__)
    if constexpr (W == 2) return vrndnq_f64(x);
#endif
    using L = Vec<double, W>;
    const typename L::V shift = L::set1(6755399441055744.0);
    return L::sub(L::add(x, shift), shift);
}

/**
 * The coefficients of sin(2 pi u) ~ u (c0 + c1 u^2 + ... + c7 u^14) on
 * u in [-1/2, 1/2]: a minimax fit of the absolute error, 1.06e-11 at most
 * (fastSin() leaves 3.73e-9), never past 1 in size.
 */
inline constexpr double kFmTurnSine[8] = { 6.283185306819422,  -41.34170217100622,  81.60524537527378,
                                           -76.705761236863,   42.05737285881898,  -15.084569373135265,
                                           3.7759965132113162, -0.6151015249811047 };

/// The polynomial of kFmTurnSine at u (without the factor u), by Estrin's
/// scheme. The regular kernel has four products in series after u^2.
template <int W, class L = Vec<double, W>, bool Seed = false>
DSPARK_FM_INLINE typename L::V fmTurnPoly(typename L::V u) noexcept
{
    // The period retained for later turns is interpolated, so use a
    // closer fit there. Interpolate sin(2 pi u) at the 19 roots of
    // T19(2 u). Odd symmetry leaves terms through degree 17.
    static constexpr double seed[8] = { 6.283185307176612, -41.341702239685596, 81.6052492257494,
                                        -76.70585814000931, 42.05866591441837, -15.094356065300259,
                                        3.818178542061625, -0.7115650886950196 };
    constexpr const double* c = Seed ? seed : kFmTurnSine;
    using V = typename L::V;
    const V z = L::mul(u, u);
    const V z2 = L::mul(z, z);
    const V z4 = L::mul(z2, z2);
    const V p01 = L::madd(L::set1(c[1]), z, L::set1(c[0]));
    const V p23 = L::madd(L::set1(c[3]), z, L::set1(c[2]));
    const V p45 = L::madd(L::set1(c[5]), z, L::set1(c[4]));
    const V p67 = L::madd(L::set1(c[7]), z, L::set1(c[6]));
    const V q0 = L::madd(p23, z2, p01);
    const V q1 = L::madd(p67, z2, p45);
    const V value = L::madd(q1, z4, q0);
    if constexpr (Seed) return L::madd(L::set1(0.0908283622463694), L::mul(z4, z4), value);
    return value;
}

// -- fm.rate High -------------------------------------------------------------------------

/**
 * The coefficients of sin(2 pi u) ~ u (c0 + c1 u^2 + ... + c6 u^12) on
 * u in [-1/2, 1/2]: a minimax fit of the absolute error, 1.15e-9 at most
 * (fastSin() leaves 3.73e-9). Through a stack of four operators at an index
 * of 4 pi the stretch stays within 6e-7 of its definition with std::sin.
 */
inline constexpr double kFmHighSine[7] = { 6.283185272722449,  -41.34169706895764, 81.6050246226222,
                                           -76.70155117682769, 42.01616582525241,  -14.868611005228466,
                                           3.199693669912895 };

/// The vectors fmOperatorRow() keeps in flight side by side, per instruction
/// set (its loop waits on the latency of one vector's chain, not on the
/// arithmetic units): four on arm64, two on 32-bit x86, one on x64 (SSE2 and
/// AVX2), each chosen there by measurement among one, two and four. On arm64
/// the sine's polynomial goes by Estrin's scheme, elsewhere by Horner's.
#if defined(DSPARK_SIMD_NEON)
inline constexpr int kFmRowVectors = 4;
inline constexpr bool kFmRowEstrin = true;
#elif defined(_M_IX86) || defined(__i386__)
inline constexpr int kFmRowVectors = 2;
inline constexpr bool kFmRowEstrin = false;
#else
inline constexpr int kFmRowVectors = 1;
inline constexpr bool kFmRowEstrin = false;
#endif

/// kFmHighSine's coefficients times an operator's amplitude, one vector each.
template <int W>
struct FmScaledSine
{
    typename Vec<double, W>::V c0, c1, c2, c3, c4, c5, c6;
};

template <int W>
DSPARK_FM_INLINE FmScaledSine<W> fmScaledSine(double amp) noexcept
{
    using L = Vec<double, W>;
    return { L::set1(amp * kFmHighSine[0]), L::set1(amp * kFmHighSine[1]), L::set1(amp * kFmHighSine[2]),
             L::set1(amp * kFmHighSine[3]), L::set1(amp * kFmHighSine[4]), L::set1(amp * kFmHighSine[5]),
             L::set1(amp * kFmHighSine[6]) };
}

/// fmNearest(), or on arm64 the vector's own rounding to nearest, ties to
/// even (the same result).
template <int W>
DSPARK_FM_INLINE typename Vec<double, W>::V fmRowNearest(typename Vec<double, W>::V x) noexcept
{
#if defined(DSPARK_SIMD_NEON)
    if constexpr (W == 2)
        return vrndnq_f64(x);
    else
        return fmNearest<W>(x);
#else
    return fmNearest<W>(x);
#endif
}

/**
 * amp sin(2 pi x) lane by lane, x in turns: u, x less its nearest whole
 * number, times the polynomial of kFmHighSine in u^2 with amp in its
 * coefficients (`c`).
 */
template <int W>
DSPARK_FM_INLINE typename Vec<double, W>::V fmScaledTurn(typename Vec<double, W>::V x, const FmScaledSine<W>& c) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    const V u = L::sub(x, fmRowNearest<W>(x));
    const V z = L::mul(u, u);
    V p;
    if constexpr (kFmRowEstrin)
    {
        const V z2 = L::mul(z, z);
        const V z4 = L::mul(z2, z2);
        const V p01 = L::madd(c.c1, z, c.c0);
        const V p23 = L::madd(c.c3, z, c.c2);
        const V p45 = L::madd(c.c5, z, c.c4);
        const V q0 = L::madd(p23, z2, p01);
        p = L::madd(L::madd(c.c6, z2, p45), z4, q0);
    }
    else
    {
        p = L::madd(c.c6, z, c.c5);
        p = L::madd(p, z, c.c4);
        p = L::madd(p, z, c.c3);
        p = L::madd(p, z, c.c2);
        p = L::madd(p, z, c.c1);
        p = L::madd(p, z, c.c0);
    }
    return L::mul(u, p);
}

/// One vector of fmOperatorRow() at sample i: its phase in turns (`at`)
/// plus `scale` times the sum of its modulators there.
template <int W, int Mods>
DSPARK_FM_INLINE typename Vec<double, W>::V fmRowVector(const double* const* mods, int modCount, int i,
                                                        typename Vec<double, W>::V at,
                                                        typename Vec<double, W>::V scale,
                                                        const FmScaledSine<W>& c) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    (void) mods;
    (void) modCount;
    (void) scale;
    V x = at;
    if constexpr (Mods == 1)
        x = L::madd(L::load(mods[0] + i), scale, x);
    else if constexpr (Mods == 2)
        x = L::madd(L::add(L::load(mods[0] + i), L::load(mods[1] + i)), scale, x);
    else if constexpr (Mods < 0)
    {
        V sum = L::load(mods[0] + i);
        for (int t = 1; t < modCount; ++t) sum = L::add(sum, L::load(mods[t] + i));
        x = L::madd(sum, scale, x);
    }
    return fmScaledTurn<W>(x, c);
}

/**
 * One operator over a stretch: amp sin(2 pi (phase + i step + index pm))
 * for each sample i, pm the sum of its `Mods` modulator rows (any number
 * when negative: `modCount`), phase, step and index in turns.
 * kFmRowVectors vectors at a time (`count` is a multiple of eight), each
 * vector's phase advanced by kFmRowVectors W steps.
 */
template <int W, int Mods>
DSPARK_FM_INLINE void fmOperatorRow(const double* const* mods, int modCount, double phase, double step, double amp,
                          double index, int count, double* out) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    constexpr int U = kFmRowVectors;
    static_assert(U == 1 || U == 2 || U == 4, "fmOperatorRow() keeps one, two or four vectors in flight");
    const FmScaledSine<W> c = fmScaledSine<W>(amp);
    const V ph0 = L::set1(phase), st = L::set1(step), scale = L::set1(index);
    const V lanes = L::load(kFmLaneIndex);
    V at0 = L::madd(lanes, st, ph0);
    V at1 = L::madd(L::add(lanes, L::set1(static_cast<double>(W))), st, ph0);
    V at2 = L::madd(L::add(lanes, L::set1(static_cast<double>(2 * W))), st, ph0);
    V at3 = L::madd(L::add(lanes, L::set1(static_cast<double>(3 * W))), st, ph0);
    const V advance = L::set1(static_cast<double>(U * W) * step);
    for (int i = 0; i < count; i += U * W)
    {
        const V y0 = fmRowVector<W, Mods>(mods, modCount, i, at0, scale, c);
        if constexpr (U >= 2)
        {
            const V y1 = fmRowVector<W, Mods>(mods, modCount, i + W, at1, scale, c);
            if constexpr (U >= 4)
            {
                const V y2 = fmRowVector<W, Mods>(mods, modCount, i + 2 * W, at2, scale, c);
                const V y3 = fmRowVector<W, Mods>(mods, modCount, i + 3 * W, at3, scale, c);
                L::store(out + i + 2 * W, y2);
                L::store(out + i + 3 * W, y3);
                at2 = L::add(at2, advance);
                at3 = L::add(at3, advance);
            }
            L::store(out + i + W, y1);
            at1 = L::add(at1, advance);
        }
        L::store(out + i, y0);
        at0 = L::add(at0, advance);
    }
    (void) at1;
    (void) at2;
    (void) at3;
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
 * For each i, integrate the source from before[i] to last[i], endpoints
 * included, with composite Simpson weights. The caller includes the
 * reciprocal of count in depth. The interval spans an even number of
 * samples and shifts by one sample per output.
 */
template <int N = kVecNarrowWidth<double>>
inline void fmFeedbackRow(const double* before, const double* last, double depth, int count, double* out) noexcept
{
    // Clear the scratch row even when the gain is zero. The caller still
    // saves the operator history for the next change of feedback depth.
    if (depth == 0.0)
    {
        std::fill_n(out, count, 0.0);
        return;
    }
    // Each time step shifts the two endpoint weights by one. Keep
    // separate even and odd sums to integrate with Simpson's rule.
    if constexpr (N == 2)
    {
        using V = Vec<double, N>;
        const auto scale = V::set1(depth / 3.0);
        const auto four = V::set1(4.0);
        auto sum = V::set1(0.0);
        // Start two independent sums. Each vector holds an even
        // and an odd sample of the integration window.
        auto first = sum, second = sum;
        int j = 0;
        for (; j + 4 <= count; j += 4)
        {
            first = V::add(first, V::load(before + j));
            second = V::add(second, V::load(before + j + 2));
        }
        sum = V::add(first, second);
        if (j < count) sum = V::add(sum, V::load(before + j));
        for (int i = 0; i < count; i += 2)
        {
            const auto delta = V::sub(V::load(last + i), V::load(before + i));
            const auto next = V::add(sum, delta);
            // The second window already includes the new even sample.
            const auto swapped = V::set2(V::lane1(sum), V::lane0(next));
            const auto pair = V::madd(swapped, four, V::add(sum, sum));
            V::store(out + i, V::mul(scale, V::add(pair, delta)));
            sum = next;
        }
    }
    else
    {
        double even = 0.0, odd = 0.0;
        for (int i = 0; i < count; i += 2)
        {
            even += before[i];
            odd += before[i + 1];
        }
        const double factor = depth / 3.0;
        for (int i = 0; i < count; i += 2)
        {
            const double a = last[i] - before[i];
            const double b = last[i + 1] - before[i + 1];
            out[i] = factor * (2.0 * even + 4.0 * odd + a);
            even += a;
            out[i + 1] = factor * (2.0 * odd + 4.0 * even + b);
            odd += b;
        }
    }
}

/// Correct just the audible sum. The carrier may still feed a modulator.
template <int W>
DSPARK_FM_INLINE void fmBlendMean(int i, typename Vec<double, W>::V mean, const double* d,
                                   typename Vec<double, W>::V rate, typename Vec<double, W>::V base,
                                   const double* x, double* heard) noexcept
{
    using L = Vec<double, W>;
    const auto v = L::abs(L::madd(rate, L::sub(L::load(d + i + 2), L::load(d + i)), base));
    const auto r = L::sub(v, L::set1(2.0));
    typename L::V w;
    if constexpr (W == 1) w = std::clamp(r, 0.0, 1.0);
    else w = L::minNum(L::set1(1.0), L::maxNum(L::set1(0.0), r));
    const auto change = L::sub(mean, L::load(x + i));
    L::store(heard + i, L::madd(w, change, L::load(heard + i)));
}

template <int W>
DSPARK_FM_INLINE typename Vec<double, W>::V fmMeanSeed(typename Vec<double, W>::V phase, double gain) noexcept
{
    using L = Vec<double, W>;
    const auto u = L::sub(phase, fmNearest<W>(phase));
    return L::mul(L::mul(L::set1(gain), u), fmTurnPoly<W>(u));
}

/**
 * @brief The operators of one FM voice over a stretch of `s.count` samples
 *        (a multiple of eight), W lanes at a time.
 *
 * Row kFmFeedbackRow, at rows + kFmFeedbackRow * count, receives the
 * feedback first (fmFeedbackRow() of s.before, s.last and s.depth, in the
 * units of a modulator's output). Operator k's outputs then go to
 * rows + k * count, from the last operator to the first, so that every
 * modulator's row is written before it is read. A silent operator's row is
 * zeros. `heard` receives the sum of the carriers' rows, from the last carrier
 * to the first.
 */
template <int W, int FixedCount = 0>
inline void fmStretchLanes(const ::dspark::detail::FmStretch& s, double* rows, double* heard) noexcept
{
    static_assert(FixedCount == 0 || (FixedCount > 0 && FixedCount % 8 == 0));
    const int count = FixedCount != 0 ? FixedCount : s.count;
    fmFeedbackRow(s.before, s.last, s.depth, count, rows + kFmFeedbackRow * count);
    // In the first six-operator arrangement both branches are simple
    // chains. Each input comes from the next row except for the free
    // modulator of operator 1. Operator 6 reads the feedback row.
    if (count == 32 && s.live == 63 && s.carriers == 5 && s.modulators[0] == 2 && s.modulators[1] == 0
        && s.modulators[2] == 8 && s.modulators[3] == 16 && s.modulators[4] == 32 && s.modulators[5] == 64)
    {
        for (int k = 5; k >= 0; --k)
        {
            double* out = rows + k * 32;
            const double* mod = out + 32;
            if (k == 1 || (k == 5 && s.depth == 0.0))
                fmOperatorRow<W, 0>(&mod, 0, s.phase[k], s.step[k], s.amp[k], s.index, 32, out);
            else fmOperatorRow<W, 1>(&mod, 1, s.phase[k], s.step[k], s.amp[k], s.index, 32, out);
        }
        for (int i = 0; i < 32; ++i) heard[i] = rows[2 * 32 + i] + rows[i];
    }
    else
    {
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

    // Only the audible sum is corrected. Modulator and feedback rows
    // stay intact. For a single input the average carrier over a full
    // cycle of modulation is sin(phase) J0(index). Crossfade towards
    // that value as the estimated phase excursion goes from 4 to 6
    // radians per high-rate sample, just before a complete turn folds
    // into the audio band. Estimate it from the driver's centred slope.
    using L = Vec<double, W>;
    for (int p = 0; p < s.pathCount; ++p)
    {
        assert(count == 32);
        const auto& path = s.paths[p];
        const int k = path.carrier;
        const double* x = rows + k * count;
        const double scale = ::dspark::pi<double> * path.index;
        const auto rate = L::set1(scale * 0.5 * s.index);
        const auto base = L::set1(scale * s.step[path.middle]);
        // At either end use the derivative of the parabola through the
        // three nearest samples. Supply the value that makes the centred
        // difference equal that derivative. No look-ahead or extra delay.
        double d[34];
        std::copy_n(rows + path.driver * count, 32, d + 1);
        d[0] = 3.0 * (d[1] - d[2]) + d[3];
        d[33] = 3.0 * (d[32] - d[31]) + d[30];
        // In the two parallel chains operator 2 is a free sine. Reuse
        // it if it plays the carrier phase. Leave a silent row alone.
        const double gain = s.amp[k] * path.mean;
        if (s.modulators[1] == 0 && s.step[k] == s.step[1] && s.phase[k] == s.phase[1]
            && s.amp[1] > 0.0 && (s.live & 2u) != 0)
        {
            const auto ratio = L::set1(gain / s.amp[1]);
            for (int i = 0; i < 32; i += W)
                fmBlendMean<W>(i, L::mul(L::load(rows + count + i), ratio), d, rate, base, x, heard);
            continue;
        }
        // An unmodulated sine over this stretch: one short recurrence
        // per lane. Seed both ends of a step with the more accurate
        // polynomial. The step spans at most W/64 turns (pi/8 radians
        // at W = 4). The next term of twice the cosine is below 6e-14.
        const auto a = L::madd(L::load(kFmLaneIndex), L::set1(s.step[k]), L::set1(s.phase[k]));
        auto y = fmMeanSeed<W>(a, gain);
        auto prev = fmMeanSeed<W>(L::sub(a, L::set1(W * s.step[k])), gain);
        const double omega = W * s.step[k] * ::dspark::twoPi<double>;
        const double z = omega * omega;
        const double c = 1.0 / 360.0 - z * (1.0 / 20160.0 - z / 1814400.0);
        const auto step = L::set1(2.0 - z * (1.0 - z * (1.0 / 12.0 - z * c)));
        for (int i = 0; i < 32; i += W)
        {
            fmBlendMean<W>(i, y, d, rate, base, x, heard);
            const auto next = L::sub(L::mul(y, step), prev);
            prev = y;
            y = next;
        }
    }
}

/// fmStretchLanes() at this copy's widest vector.
inline void fmStretchKernel(const ::dspark::detail::FmStretch& s, double* rows, double* heard) noexcept
{
    // The synthesizer uses 32 samples. Longer stretches use the
    // general kernel.
    if (s.count == 32)
        return fmStretchLanes<kVecWidth<double>, 32>(s, rows, heard);
    fmStretchLanes<kVecWidth<double>>(s, rows, heard);
}

/**
 * A filter brought down by `rate`: out[q] is the sum over t < length of
 * taps[t] x[q rate + t], for q < outputs (a multiple of four). `length` is a
 * multiple of four and the taps past the filter's own are zeros, so x is read
 * up to x[(outputs - 1) rate + length - 1].
 */
template <int W>
DSPARK_FM_INLINE void fmDecimateLanes(const double* x, const double* taps, int length, int rate, int outputs,
                            double* out) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    for (int q = 0; q < outputs; q += 4)
    {
        const double* x0 = x + q * rate;
        V a0 = L::set1(0.0);
        V a1 = a0, a2 = a0, a3 = a0;
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 34
#endif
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
    if (length == 68 && rate == 8 && outputs == 4)
        return fmDecimateLanes<kVecWidth<double>>(x, taps, 68, 8, 4, out);
    fmDecimateLanes<kVecWidth<double>>(x, taps, length, rate, outputs, out);
}

// -- fm.rate Standard ---------------------------------------------------------------------

/// Each sample's position in a block of fmRunLanes(): 0, 1, 2 and so on.
inline constexpr auto kFmRunTime = [] {
    std::array<double, ::dspark::detail::kFmRunLength> t {};
    for (int i = 0; i < ::dspark::detail::kFmRunLength; ++i) t[static_cast<size_t>(i)] = static_cast<double>(i);
    return t;
}();

/// Lane 0 of a vector of the chain's width.
template <int N>
DSPARK_FM_INLINE double fmLane0(typename Vec<double, N>::V v) noexcept
{
    if constexpr (N == 1)
        return v;
    else
        return Vec<double, N>::lane0(v);
}

/**
 * Operator k's phase at samples i to i + W - 1 of the block, in turns, less
 * its nearest whole turn: phase + t step + weight[t] slope, every term on the
 * grid of 2^-44 turns and below 2^9 in size, so that the sum, and the turn
 * taken away, are exact (and so the same whatever block the sample falls in).
 */
template <int W>
DSPARK_FM_INLINE typename Vec<double, W>::V fmRunTurn(const ::dspark::detail::FmRun& s, int k, int i) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    const V ph = L::madd(L::set1(s.slope[k]), L::load(s.weight + i),
                         L::madd(L::set1(s.step[k]), L::load(kFmRunTime.data() + i), L::set1(s.phase[k])));
    return L::sub(ph, fmNearest<W>(ph));
}

/**
 * The feedback's loop when it is one operator, s.to, fed back by itself:
 * samples [g, end) of its row, which holds fmRunTurn() there and receives
 * its outputs; y1 and y2 are its last two outputs, before and after.
 *
 * `Folded` (FmRun::folded, with both outputs before the block within 1 in
 * size): the phase, turn + depth (y1 + y2), lies within [-1, 1] turns
 * (depth is at most 1/4), so sin(2 pi x) is sign(x) sin(2 pi (1/2 - |x|)),
 * in reach of the polynomial with no whole turn taken away. The chain from
 * one output to the next is then a multiply-add, that fold and the
 * polynomial; the rest waits off it. It runs on the narrower vector, every
 * lane alike, so that every compiler fuses its multiply-adds where the
 * target has them.
 */
template <bool Folded>
DSPARK_FM_INLINE void fmRunChain(const ::dspark::detail::FmRun& s, double* row, int g, int end, double& y1,
                                 double& y2) noexcept
{
    constexpr int N = kVecNarrowWidth<double>;
    using C = Vec<double, N>;
    using CV = typename C::V;
    const double* amp = s.amp + s.to * ::dspark::detail::kFmRunLength;
    const CV half = C::set1(0.5);
    CV a1 = C::set1(y1), a2 = C::set1(y2);
    for (int t = g; t < end; ++t)
    {
        const CV d = C::set1(s.depth[t]);
        const CV c = C::madd(d, a2, C::set1(row[t]));
        const CV x = C::madd(d, a1, c);
        CV y;
        if constexpr (Folded)
        {
            const CV b = C::sub(half, C::abs(x));
            y = C::mul(C::mul(C::flipSignBy(C::set1(amp[t]), x), b), fmTurnPoly<N>(b));
        }
        else
        {
            const CV u = C::sub(x, fmNearest<N>(x));
            y = C::mul(C::mul(C::set1(amp[t]), u), fmTurnPoly<N>(u));
        }
        row[t] = fmLane0<N>(y);
        a2 = a1;
        a1 = y;
    }
    y1 = fmLane0<N>(a1);
    y2 = fmLane0<N>(a2);
}

/**
 * The feedback's loop through several operators, s.to down to s.from:
 * samples [g, end), each member from s.to down, its row holding fmRunTurn()
 * there and receiving its outputs; y1 and y2 are s.from's last two outputs,
 * before and after. Sample by sample and lane by lane: two arrangements of
 * the six-operator engine have such a loop.
 */
inline void fmRunCycle(const ::dspark::detail::FmRun& s, double* rows, const double* const* mods,
                                 const int* modCount, int g, int end, double& y1, double& y2) noexcept
{
    using C = Vec<double, 1>;
    constexpr int kRow = ::dspark::detail::kFmRunLength;
    const bool sounds = ((s.live >> s.from) & 1) != 0;
    for (int t = g; t < end; ++t)
    {
        for (int k = s.to; k >= s.from; --k)
        {
            if (((s.cycle & s.live) >> k & 1) == 0) continue;
            double* out = rows + k * kRow;
            double x = out[t];
            if (k == s.to)
                x = C::madd(s.depth[t], y1 + y2, x);
            else if (modCount[k] > 0)
            {
                const double* const* m = mods + k * 6;
                double sum = m[0][t];
                for (int q = 1; q < modCount[k]; ++q) sum += m[q][t];
                x = C::madd(sum, s.index, x);
            }
            const double u = x - fmNearest<1>(x);
            out[t] = s.amp[k * kRow + t] * u * fmTurnPoly<1>(u);
        }
        y2 = y1;
        y1 = sounds ? rows[s.from * kRow + t] : 0.0;
    }
}

/**
 * @brief One block of an FM voice's operators at its rate (fm.rate
 *        Standard): s.count samples, rows of detail::kFmRunLength.
 *
 * Operator k's outputs go to rows + k * kFmRunLength: amp times
 * sin(2 pi (turn + index times the sum of its modulators' rows)), turn from
 * fmRunTurn(). A silent operator's row is neither written nor read. The
 * members of s.cycle (empty when the feedback is off or its target silent)
 * run sample by sample (fmRunChain(), fmRunCycle()); every other operator W
 * samples at a time. Process each complete row before the next, from
 * the last operator to the first, so that every modulator's row is
 * written before it is read.
 * `heard` receives s.gain times the sum of the carriers' rows, from the last
 * carrier to the first. s.fb1 and s.fb2 then hold the feedback source's last
 * two outputs.
 */
template <int W>
inline void fmRunLanes(::dspark::detail::FmRun& s, double* rows, double* heard) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    constexpr int kRow = ::dspark::detail::kFmRunLength;
    const int count = s.count;
    const int padded = (count + 3) & ~3;
    const unsigned live = s.live;
    // The loop's live members; none while its target is silent.
    const unsigned loop = (live >> s.to & 1u) != 0 ? s.cycle & live : 0u;
    // Each live operator's live modulators, in rising order (six entries
    // for each operator), and the live carriers, falling.
    const double* mods[36] = {};
    int modCount[6] = {};
    for (int k = 0; k < s.ops; ++k)
        for (int b = k + 1; b < s.ops; ++b)
            if (((s.modulators[k] & live) >> b & 1u) != 0) mods[k * 6 + modCount[k]++] = rows + b * kRow;
    const double* carriers[6] = {};
    int carrierCount = 0;
    for (int k = s.ops - 1; k >= 0; --k)
        if (((s.carriers & live) >> k & 1u) != 0) carriers[carrierCount++] = rows + k * kRow;
    const V gain = L::set1(s.gain), index = L::set1(s.index);
    double y1 = s.fb1, y2 = s.fb2;
    const bool folded = s.folded && y1 <= 1.0 && y1 >= -1.0 && y2 <= 1.0 && y2 >= -1.0;
    for (int k = s.ops - 1; k >= 0; --k)
    {
        if ((live >> k & 1u) == 0) continue;
        if ((loop >> k & 1u) != 0)
        {
            // The loop's members, at its target (the highest of them).
            if (k != s.to) continue;
            for (int q = s.to; q >= s.from; --q)
                if ((loop >> q & 1u) != 0)
                    for (int i = 0; i < padded; i += W) L::store(rows + q * kRow + i, fmRunTurn<W>(s, q, i));
            const int end = count;
            if (s.from == s.to && folded)
                fmRunChain<true>(s, rows + s.to * kRow, 0, end, y1, y2);
            else if (s.from == s.to)
                fmRunChain<false>(s, rows + s.to * kRow, 0, end, y1, y2);
            else
                fmRunCycle(s, rows, mods, modCount, 0, end, y1, y2);
            for (int i = end; i < padded; ++i)
                for (int q = s.to; q >= s.from; --q)
                    if ((loop >> q & 1u) != 0) rows[q * kRow + i] = 0.0;
            continue;
        }
        double* out = rows + k * kRow;
        const double* amp = s.amp + k * kRow;
        const double* const* m = mods + k * 6;
        const int n = modCount[k];
        for (int i = 0; i < padded; i += W)
        {
            V u = fmRunTurn<W>(s, k, i);
            if (n > 0)
            {
                V sum = L::load(m[0] + i);
                for (int q = 1; q < n; ++q) sum = L::add(sum, L::load(m[q] + i));
                const V x = L::madd(sum, index, u);
                u = L::sub(x, fmNearest<W>(x));
            }
            L::store(out + i, L::mul(L::mul(L::load(amp + i), u), fmTurnPoly<W>(u)));
        }
    }
    for (int i = 0; i < padded; i += W)
    {
        V sum = L::set1(0.0);
        for (int q = 0; q < carrierCount; ++q) sum = L::add(sum, L::load(carriers[q] + i));
        L::store(heard + i, L::mul(sum, gain));
    }
    if (loop != 0)
    {
        s.fb1 = y1;
        s.fb2 = y2;
    }
    else
    {
        // The source's last two outputs (zeros while it is silent).
        const bool sounds = (live >> s.from & 1u) != 0;
        const double* src = rows + s.from * kRow;
        const double last = sounds ? src[count - 1] : 0.0;
        s.fb2 = count >= 2 ? (sounds ? src[count - 2] : 0.0) : s.fb1;
        s.fb1 = last;
    }
    if constexpr (W == 4) DSPARK_SIMD_AVX2_LEAVE();
}

// With just operator 2 into 1 and a silent feedback source, both
// operators fit in registers. Keep the same phase rounding, amplitude
// products and carrier gain as in fmRunLanes(), including a short block.
template <int W>
inline void fmRunPair(::dspark::detail::FmRun& s, double* heard) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    constexpr int kRow = ::dspark::detail::kFmRunLength;
    const V gain = L::set1(s.gain), index = L::set1(s.index);
    const int padded = (s.count + 3) & ~3;
    for (int i = 0; i < padded; i += W)
    {
        const V v = fmRunTurn<W>(s, 1, i);
        const V mod = L::mul(L::mul(L::load(s.amp + kRow + i), v), fmTurnPoly<W>(v));
        const V x = L::madd(mod, index, fmRunTurn<W>(s, 0, i));
        const V u = L::sub(x, fmNearest<W>(x));
        const V carrier = L::mul(L::mul(L::load(s.amp + i), u), fmTurnPoly<W>(u));
        L::store(heard + i, L::mul(L::add(L::set1(0.0), carrier), gain));
    }
    s.fb2 = s.count >= 2 ? 0.0 : s.fb1;
    s.fb1 = 0.0;
    if constexpr (W == 4) DSPARK_SIMD_AVX2_LEAVE();
}

/// One operator along a stack at a shared phase, in turns.
template <int W, bool Seed = false>
DSPARK_FM_INLINE typename Vec<double, W>::V fmFollow(typename Vec<double, W>::V x, typename Vec<double, W>::V index,
                                                     typename Vec<double, W>::V phase, double amp) noexcept
{
    using L = Vec<double, W>;
    const auto a = L::madd(index, x, phase);
    const auto b = L::sub(a, fmNearest<W>(a));
    return L::mul(L::mul(L::set1(amp), b), fmTurnPoly<W, L, Seed>(b));
}

#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
// Use a scalar register for the serial part. Its contractions must agree
// with the vector path even when automatic contraction is disabled.
struct FmFeedbackScalar : Vec<double, 1>
{
    static double madd(double a, double b, double c) noexcept { return std::fma(a, b, c); }
};
#endif

/// Held 2 -> 1, alone or with 6 -> 5 -> 4 -> 3 and feedback on 6.
/// Same operations as fmRunPair and the folded single-operator loop
/// unless saving a period, which uses the closer fit for the saved rows.
/// The caller supplies one level per operator and one feedback depth.
/// Only used at factors 2 and 4, so the count is even.
template <int W, bool Stacks, class Save = std::nullptr_t>
inline void fmSharedPhase(::dspark::detail::FmRun& s, double* heard, Save save = nullptr) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
    constexpr int N = 1;
    using C = FmFeedbackScalar;
#else
    constexpr int N = kVecNarrowWidth<double>;
    using C = Vec<double, N>;
#endif
    const V gain = L::set1(s.gain);
    const V index = L::set1(s.index);
    const int padded = (s.count + W - 1) & ~(W - 1);
    auto last = C::set1(s.fb1);
    auto before = C::set1(s.fb2);
    const auto depth = C::set1(*s.depth);
    constexpr bool seed = !std::is_same_v<Save, std::nullptr_t>;
    const auto fbLevel = C::set1(s.amp[5]);
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
    // Every sum on the phase grid is exact. Advance two lanes together
    // without reloading the sample offsets for each pair.
    const V step = L::set1(s.step[0] * 2.0);
    V phase = vsetq_lane_f64(s.phase[0] + s.step[0], L::set1(s.phase[0]), 1);
    // Keep the five feed-forward levels in registers across both vectors.
    const double level[5] = { s.amp[0], s.amp[1], s.amp[2], s.amp[3], s.amp[4] };
#pragma GCC unroll 2
#else
    const V step = L::set1(s.step[0]);
    const V start = L::set1(s.phase[0]);
    const auto* level = s.amp;
#endif
    for (int i = 0; i < padded; i += W)
    {
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
        const auto full = phase;
        phase = L::add(phase, step);
#else
        const auto full = L::madd(step, L::load(kFmRunTime.data() + i), start);
#endif
        const auto u = L::sub(full, fmNearest<W>(full));
        const V v2 = L::mul(L::mul(L::set1(level[1]), u), fmTurnPoly<W, L, seed>(u));
        V v1 = fmFollow<W, seed>(v2, index, u, level[0]);
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
        // Round both carriers before adding them, just as when the
        // full graph stores the rows before it reads the sum.
        __asm__ ("" : "+w"(v1));
#endif
        V head = L::set1(0.0);
        if constexpr (Stacks)
        {
            alignas(32) double p[W];
            L::store(p, u);
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 2
#endif
            for (int j = 0; j < W; ++j)
            {
                // Padded lanes must never advance the feedback.
                if constexpr (W > 2)
                    if (i + j >= s.count) break;
                const auto a = C::madd(depth, before, C::set1(p[j]));
                const auto x = C::madd(depth, last, a);
                const auto y = C::sub(C::set1(0.5), C::abs(x));
                before = last;
                last = C::mul(C::mul(C::flipSignBy(fbLevel, x), y), fmTurnPoly<N, C, seed>(y));
                p[j] = fmLane0<N>(last);
            }
            const V v5 = fmFollow<W, seed>(L::load(p), index, u, level[4]);
            if constexpr (seed) save(i, v1, v5, L::load(p));
            const V v4 = fmFollow<W>(v5, index, u, level[3]);
            head = L::add(head, fmFollow<W>(v4, index, u, level[2]));
#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
            __asm__ ("" : "+w"(head));
#endif
        }
        else if constexpr (seed) save(i, v1, head, head);
        L::store(heard + i, L::mul(L::add(head, v1), gain));
    }
    s.fb2 = Stacks ? fmLane0<N>(before) : 0.0;
    s.fb1 = Stacks ? fmLane0<N>(last) : 0.0;
    if constexpr (W == 4) DSPARK_SIMD_AVX2_LEAVE();
}

/// fmRunLanes() at this copy's widest vector.
inline void fmRunKernel(::dspark::detail::FmRun& s, double* rows, double* heard) noexcept
{
    if (rows == nullptr)
    {
        if (s.live == 3) fmSharedPhase<kVecWidth<double>, false>(s, heard);
        else fmSharedPhase<kVecWidth<double>, true>(s, heard);
    }
    else if (s.live == 3 && (s.carriers & 3u) == 1 && (s.modulators[0] & 2u) != 0 && s.from >= 2)
        fmRunPair<kVecWidth<double>>(s, heard);
    else
        fmRunLanes<kVecWidth<double>>(s, rows, heard);
}

#if defined(DSPARK_SIMD_NEON) && defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
// On this target the serial feedback loop dominates a held stack. For
// constant levels and one common phase its solution approaches a periodic
// function of that phase. Record one turn of operators 1, 5 and 6 on the
// actual sample grid. A later turn differs by a constant fractional delay.
// Never interpolate a previously interpolated turn. The two steepest
// stages, 4 and 3, still run at every sample.
//
// The string delay is idle during FM. Use it as byte storage for doubles,
// including on a float bus. The last part of the feedback row shares the
// inactive High history. Overlap the two pieces by one interpolation width
// so the last two feedback samples always come from a contiguous window.
struct FmPeriod
{
    static constexpr int kTick = ::dspark::detail::kFmRunLength;
    static_assert(kTick == 64); // At most 64 engine samples per control period.
    static constexpr int kOverlap = 16;
    static constexpr int kSplit = 12 * kTick;
    static constexpr int kLimit = 25 * kTick;

    double step, carrier, modulator, fifth, source, depth;
    int filled, length, offset;
    bool stacked;
    double position;
    double a[kOverlap], b[kOverlap], tail[kLimit - kSplit + kOverlap];

    // Lagrange basis at the fractional position between the middle
    // two nodes. Prefix and suffix products also work at a node.
    template <int N>
    static void weights(double* dst, double t) noexcept
    {
        static constexpr auto reciprocal = [] {
            std::array<double, N> r {};
            for (int j = 0; j < N; ++j) r[static_cast<size_t>(j)] = 1.0 / (j + 1);
            return r;
        }();
        double left = 1.0, right = 1.0;
        for (int i = 0; i < N; ++i)
        {
            dst[i] = left;
            left *= (t + (N / 2 - 1 - i)) * reciprocal[static_cast<size_t>(i)];
        }
        for (int i = N - 1; i >= 0; --i)
        {
            dst[i] *= right;
            right *= ((i + 1 - N / 2) - t) * reciprocal[static_cast<size_t>(N - 1 - i)];
        }
    }

    template <int N, class T>
    static DSPARK_FM_INLINE float64x2_t read(const T* ptr, const double* w) noexcept
    {
        static_assert(N % 2 == 0 && N <= kOverlap);
        const auto get = [ptr](int i) {
            float64x2_t v;
            std::memcpy(&v, ptr + i * (sizeof(double) / sizeof(T)), sizeof(v));
            return v;
        };
        auto even = vmulq_n_f64(get(0), w[0]);
        auto odd = vmulq_n_f64(get(1), w[1]);
#pragma GCC unroll 16
        for (int j = 2; j < N; j += 2)
        {
            even = vfmaq_n_f64(even, get(j), w[j]);
            odd = vfmaq_n_f64(odd, get(j + 1), w[j + 1]);
        }
        return vaddq_f64(even, odd);
    }

    template <bool Stacks, class T>
    void record(::dspark::detail::FmRun& s, T* line, double* out) noexcept
    {
        // The first turn uses the normal vector kernel as well. Each
        // pair starts at an even index, including at the storage split.
        fmSharedPhase<2, Stacks>(s, out, [&](int i, float64x2_t sum, float64x2_t x, float64x2_t y) {
            constexpr int per = sizeof(double) / sizeof(T);
            const int j = filled + i;
            T* ptr = line + j * per;
            std::memcpy(ptr, &sum, sizeof(sum));
            if constexpr (Stacks)
            {
                std::memcpy(ptr + length * per, &x, sizeof(x));
                if (j < kSplit) std::memcpy(ptr + 2 * length * per, &y, sizeof(y));
                if (j >= kSplit - kOverlap) vst1q_f64(tail + (j - (kSplit - kOverlap)), y);
            }
        });
        filled += s.count;
    }

    template <bool Stacks, bool Upper = false, class T>
    void run(::dspark::detail::FmRun& s, std::span<T> line, double* out, int pos) noexcept
    {
        constexpr int per = sizeof(double) / sizeof(T);
        constexpr int X = Upper ? 10 : 8;
        constexpr int Y = Upper ? 14 : 10;
        constexpr int lead = (Stacks ? Y : X) / 2 - 1;
        const double* level = s.amp;
        const int n = s.count;
        if (step == 0.0 || step != s.step[0] || stacked != Stacks || modulator != level[1]
            || carrier != level[0] || fifth != level[4] || source != level[5] || depth != *s.depth)
        {
            step = 0.0;
            // Keep the sampled functions smooth enough for these orders.
            // Feedback has Lipschitz constant 4 pi * depth * source.
            // Below 1/2, 128 samples suppress the initial state by at
            // least 64 halvings, as each step uses two previous outputs.
            if (pos != 0 || s.step[0] <= 0.0 || s.step[0] > 1.0 / 384
                || s.step[0] * static_cast<double>(line.size()) < 1.0
                || level[1] > (Stacks ? 0.5 : 0.25)
                || (Stacks && (level[5] > 0.5 || *s.depth * level[5] > 0.125 / ::dspark::pi<double>)))
                return fmSharedPhase<2, Stacks>(s, out);
            // Start and finish on a control boundary. The extra tick
            // lets one set of weights span a turn boundary as well.
            const int period = static_cast<int>(1.0 / s.step[0]);
            length = (period + kOverlap + 2 * kTick) & ~(kTick - 1);
            const int room = Stacks ? 2 * length + kSplit : length;
            if ((Stacks && length > kLimit) || static_cast<size_t>(room * per) > line.size())
                return fmSharedPhase<2, Stacks>(s, out);
            step = s.step[0];
            stacked = Stacks;
            carrier = level[0];
            modulator = level[1];
            fifth = level[4];
            source = level[5];
            depth = *s.depth;
            filled = Stacks ? -128 : 0;
        }
        if (filled < 0)
        {
            filled += n;
            return fmSharedPhase<2, Stacks>(s, out);
        }
        if (filled < length)
        {
            record<Stacks>(s, line.data(), out);
            if (filled == length) position = (length - lead) * step;
            return;
        }
        // The step and position are exact multiples of 2^-44 turns.
        if (pos == 0 && position >= 1.0)
        {
            position -= 1.0;
            const double start = position / step;
            const int at = static_cast<int>(start);
            offset = lead + at;
            weights<X>(a, start - at);
            if constexpr (Stacks) weights<Y>(b, start - at);
        }
        const T* first = line.data() + (offset + 1 - X / 2) * per;
        const T* second = Stacks ? line.data() + (length + offset + 1 - Y / 2) * per : nullptr;
        const auto delta = vdupq_n_f64(2 * step);
        const auto index = vdupq_n_f64(s.index);
        auto phase = vsetq_lane_f64(s.phase[0] + step, vdupq_n_f64(s.phase[0]), 1);
#pragma GCC unroll 2
        for (int i = 0; i < n; i += 2)
        {
            auto sum = read<X>(first + i * per, a);
            if constexpr (Stacks)
            {
                const auto v5 = read<Y>(second + i * per, b);
                const auto u = vsubq_f64(phase, vrndnq_f64(phase));
                phase = vaddq_f64(phase, delta);
                const auto v4 = fmFollow<2>(v5, index, u, level[3]);
                sum = vaddq_f64(sum, fmFollow<2>(v4, index, u, level[2]));
            }
            vst1q_f64(out + i, vmulq_n_f64(sum, s.gain));
        }
        offset += n;
        position += n * step;
        if constexpr (Stacks)
        {
            const int j = offset - 2 - lead;
            constexpr int split = kSplit - kOverlap;
            const auto last = j < split ? read<Y>(line.data() + (2 * length + j) * per, b)
                                        : read<Y>(tail + (j - split), b);
            s.fb2 = vgetq_lane_f64(last, 0);
            s.fb1 = vgetq_lane_f64(last, 1);
        }
        else s.fb2 = s.fb1 = 0.0;
    }
};
#endif
