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
// and every other operator runs W samples at a time beside it, four samples
// at a time for all of them so that the processor overlaps the two.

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

// -- fm.rate Standard ---------------------------------------------------------------------

/// Each sample's position in a block of fmRunLanes(): 0, 1, 2 and so on.
inline constexpr auto kFmRunTime = [] {
    std::array<double, ::dspark::detail::kFmRunLength> t {};
    for (int i = 0; i < ::dspark::detail::kFmRunLength; ++i) t[static_cast<size_t>(i)] = static_cast<double>(i);
    return t;
}();

/**
 * The coefficients of sin(2 pi u) ~ u (c0 + c1 u^2 + ... + c7 u^14) on
 * u in [-1/2, 1/2]: a minimax fit of the absolute error, 1.06e-11 at most
 * (fastSin() leaves 3.73e-9), never past 1 in size.
 */
inline constexpr double kFmTurnSine[8] = { 6.283185306819422,  -41.34170217100622,  81.60524537527378,
                                           -76.705761236863,   42.05737285881898,  -15.084569373135265,
                                           3.7759965132113162, -0.6151015249811047 };

/// The polynomial of kFmTurnSine at u (without the factor u), by Estrin's
/// scheme: its longest chain is four products deep after u^2.
template <int W>
DSPARK_FM_INLINE typename Vec<double, W>::V fmTurnPoly(typename Vec<double, W>::V u) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    const V z = L::mul(u, u);
    const V z2 = L::mul(z, z);
    const V z4 = L::mul(z2, z2);
    const V p01 = L::madd(L::set1(kFmTurnSine[1]), z, L::set1(kFmTurnSine[0]));
    const V p23 = L::madd(L::set1(kFmTurnSine[3]), z, L::set1(kFmTurnSine[2]));
    const V p45 = L::madd(L::set1(kFmTurnSine[5]), z, L::set1(kFmTurnSine[4]));
    const V p67 = L::madd(L::set1(kFmTurnSine[7]), z, L::set1(kFmTurnSine[6]));
    const V q0 = L::madd(p23, z2, p01);
    const V q1 = L::madd(p67, z2, p45);
    return L::madd(q1, z4, q0);
}

/// x rounded to the nearest whole number, ties to even, for |x| below 2^51:
/// adding and taking away 1.5 * 2^52 leaves no fraction behind.
template <int W>
DSPARK_FM_INLINE typename Vec<double, W>::V fmNearest(typename Vec<double, W>::V x) noexcept
{
    using L = Vec<double, W>;
    const typename L::V shift = L::set1(6755399441055744.0);
    return L::sub(L::add(x, shift), shift);
}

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
 * samples at a time. Groups of four samples go one after the other, the
 * operators of a group from the last to the first, so that every modulator's
 * row is written before it is read and the loop's chain and the rest overlap.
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
    for (int g = 0; g < padded; g += 4)
    {
        for (int k = s.ops - 1; k >= 0; --k)
        {
            if ((live >> k & 1u) == 0) continue;
            if ((loop >> k & 1u) != 0)
            {
                // The loop's members, at its target (the highest of them).
                if (k != s.to) continue;
                for (int q = s.to; q >= s.from; --q)
                    if ((loop >> q & 1u) != 0)
                        for (int i = g; i < g + 4; i += W) L::store(rows + q * kRow + i, fmRunTurn<W>(s, q, i));
                const int end = count < g + 4 ? count : g + 4;
                if (s.from == s.to && folded)
                    fmRunChain<true>(s, rows + s.to * kRow, g, end, y1, y2);
                else if (s.from == s.to)
                    fmRunChain<false>(s, rows + s.to * kRow, g, end, y1, y2);
                else
                    fmRunCycle(s, rows, mods, modCount, g, end, y1, y2);
                for (int i = end; i < g + 4; ++i)
                    for (int q = s.to; q >= s.from; --q)
                        if ((loop >> q & 1u) != 0) rows[q * kRow + i] = 0.0;
                continue;
            }
            double* out = rows + k * kRow;
            const double* amp = s.amp + k * kRow;
            const double* const* m = mods + k * 6;
            const int n = modCount[k];
            for (int i = g; i < g + 4; i += W)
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
        for (int i = g; i < g + 4; i += W)
        {
            V sum = L::set1(0.0);
            for (int q = 0; q < carrierCount; ++q) sum = L::add(sum, L::load(carriers[q] + i));
            L::store(heard + i, L::mul(sum, gain));
        }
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

/// fmRunLanes() at this copy's widest vector.
inline void fmRunKernel(::dspark::detail::FmRun& s, double* rows, double* heard) noexcept
{
    fmRunLanes<kVecWidth<double>>(s, rows, heard);
}
