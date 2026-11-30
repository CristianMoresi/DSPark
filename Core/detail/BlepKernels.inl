// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// BlepKernels.inl - the block kernels of MinBlepTable and Oscillator, written
// once and included once per instruction set into its own namespace (no
// include guard on purpose). MinBlepTable.h includes it into
// detail::blep_narrow (SSE2, NEON or scalar) and, in x86-64 builds, again
// into detail::blep_avx2 (AVX2, with FMA where the copy has it). The includer
// defines the copy's features: DSPARK_BLEP_SSE2, DSPARK_BLEP_AVX2 (with
// DSPARK_BLEP_SSE2), DSPARK_BLEP_FMA (with DSPARK_BLEP_AVX2) or
// DSPARK_BLEP_NEON; none of them leaves the scalar forms.
//
// The correction store of an oscillator is rewritten in whole groups of 32
// bytes (eight float slots, four double ones) counted from its slot 0,
// whichever slot a correction starts at, and read back the same way right
// after it: such a load matches the store instruction that wrote those bytes,
// and never waits for it.
//
// The phases of a stretch are stepped as integers, in units of the
// oscillator's phase grid (2^-52 of a cycle): a sum and a mask, which is
// exact and wraps by itself, so a lane holds exactly the phase the per-sample
// recursion reaches. This file includes nothing.

/// The slots of a correction's groups: those whose taps also take the fine
/// part of their row where the table keeps one (below kBlepFineEnd), those
/// that follow the row's curvature (below kBlepQuadEnd; the rest follow its
/// slope alone), and the most slots one correction is added over (kBlepSpan): the
/// kernel's taps and a group more, whatever slot of its group the correction
/// starts at. Multiples of a group's slots. See MinBlepTable.
inline constexpr int kBlepFineEnd = 24;
inline constexpr int kBlepQuadEnd = 96;
inline constexpr int kBlepSpan = 136;
/// The taps of a correction.
inline constexpr int kBlepTaps = 128;

/**
 * The lane operations of the correction kernel for rows and a store of S:
 * kWidth lanes to a register. madd(w, x, s) is s + w * x and nmadd(w, x, s)
 * is s - w * x, fused where the copy has a fused multiply-add. The pulse's
 * level over the store uses them too. loadSlopes() reads a register of the
 * rows' slopes or curvatures, which the table keeps in float whatever S is.
 */
template <typename S> struct BlepRow;

#if defined(DSPARK_BLEP_AVX2)
template <>
struct BlepRow<float>
{
    using V = __m256;
    static constexpr int kWidth = 8;
    static V load(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static V loadSlopes(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static void store(float* p, V v) noexcept { _mm256_storeu_ps(p, v); }
    static V set1(float x) noexcept { return _mm256_set1_ps(x); }
    static V mul(V a, V b) noexcept { return _mm256_mul_ps(a, b); }
    static V add(V a, V b) noexcept { return _mm256_add_ps(a, b); }
    static V sub(V a, V b) noexcept { return _mm256_sub_ps(a, b); }
#if defined(DSPARK_BLEP_FMA)
    static V madd(V w, V x, V s) noexcept { return _mm256_fmadd_ps(w, x, s); }
    static V nmadd(V w, V x, V s) noexcept { return _mm256_fnmadd_ps(w, x, s); }
#else
    static V madd(V w, V x, V s) noexcept { return _mm256_add_ps(s, _mm256_mul_ps(w, x)); }
    static V nmadd(V w, V x, V s) noexcept { return _mm256_sub_ps(s, _mm256_mul_ps(w, x)); }
#endif
};

template <>
struct BlepRow<double>
{
    using V = __m256d;
    static constexpr int kWidth = 4;
    static V load(const double* p) noexcept { return _mm256_loadu_pd(p); }
    static V loadSlopes(const float* p) noexcept { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
    static void store(double* p, V v) noexcept { _mm256_storeu_pd(p, v); }
    static V set1(double x) noexcept { return _mm256_set1_pd(x); }
    static V mul(V a, V b) noexcept { return _mm256_mul_pd(a, b); }
    static V add(V a, V b) noexcept { return _mm256_add_pd(a, b); }
    static V sub(V a, V b) noexcept { return _mm256_sub_pd(a, b); }
#if defined(DSPARK_BLEP_FMA)
    static V madd(V w, V x, V s) noexcept { return _mm256_fmadd_pd(w, x, s); }
    static V nmadd(V w, V x, V s) noexcept { return _mm256_fnmadd_pd(w, x, s); }
#else
    static V madd(V w, V x, V s) noexcept { return _mm256_add_pd(s, _mm256_mul_pd(w, x)); }
    static V nmadd(V w, V x, V s) noexcept { return _mm256_sub_pd(s, _mm256_mul_pd(w, x)); }
#endif
};
#elif defined(DSPARK_BLEP_SSE2)
template <>
struct BlepRow<float>
{
    using V = __m128;
    static constexpr int kWidth = 4;
    static V load(const float* p) noexcept { return _mm_loadu_ps(p); }
    static V loadSlopes(const float* p) noexcept { return _mm_loadu_ps(p); }
    static void store(float* p, V v) noexcept { _mm_storeu_ps(p, v); }
    static V set1(float x) noexcept { return _mm_set1_ps(x); }
    static V mul(V a, V b) noexcept { return _mm_mul_ps(a, b); }
    static V add(V a, V b) noexcept { return _mm_add_ps(a, b); }
    static V sub(V a, V b) noexcept { return _mm_sub_ps(a, b); }
    static V madd(V w, V x, V s) noexcept { return _mm_add_ps(s, _mm_mul_ps(w, x)); }
    static V nmadd(V w, V x, V s) noexcept { return _mm_sub_ps(s, _mm_mul_ps(w, x)); }
};

template <>
struct BlepRow<double>
{
    using V = __m128d;
    static constexpr int kWidth = 2;
    static V load(const double* p) noexcept { return _mm_loadu_pd(p); }
    static V loadSlopes(const float* p) noexcept
    {
        return _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
    }
    static void store(double* p, V v) noexcept { _mm_storeu_pd(p, v); }
    static V set1(double x) noexcept { return _mm_set1_pd(x); }
    static V mul(V a, V b) noexcept { return _mm_mul_pd(a, b); }
    static V add(V a, V b) noexcept { return _mm_add_pd(a, b); }
    static V sub(V a, V b) noexcept { return _mm_sub_pd(a, b); }
    static V madd(V w, V x, V s) noexcept { return _mm_add_pd(s, _mm_mul_pd(w, x)); }
    static V nmadd(V w, V x, V s) noexcept { return _mm_sub_pd(s, _mm_mul_pd(w, x)); }
};
#elif defined(DSPARK_BLEP_NEON)
template <>
struct BlepRow<float>
{
    using V = float32x4_t;
    static constexpr int kWidth = 4;
    static V load(const float* p) noexcept { return vld1q_f32(p); }
    static V loadSlopes(const float* p) noexcept { return vld1q_f32(p); }
    static void store(float* p, V v) noexcept { vst1q_f32(p, v); }
    static V set1(float x) noexcept { return vdupq_n_f32(x); }
    static V mul(V a, V b) noexcept { return vmulq_f32(a, b); }
    static V add(V a, V b) noexcept { return vaddq_f32(a, b); }
    static V sub(V a, V b) noexcept { return vsubq_f32(a, b); }
    static V madd(V w, V x, V s) noexcept { return vfmaq_f32(s, w, x); }
    static V nmadd(V w, V x, V s) noexcept { return vfmsq_f32(s, w, x); }
};

template <>
struct BlepRow<double>
{
    using V = float64x2_t;
    static constexpr int kWidth = 2;
    static V load(const double* p) noexcept { return vld1q_f64(p); }
    static V loadSlopes(const float* p) noexcept { return vcvt_f64_f32(vld1_f32(p)); }
    static void store(double* p, V v) noexcept { vst1q_f64(p, v); }
    static V set1(double x) noexcept { return vdupq_n_f64(x); }
    static V mul(V a, V b) noexcept { return vmulq_f64(a, b); }
    static V add(V a, V b) noexcept { return vaddq_f64(a, b); }
    static V sub(V a, V b) noexcept { return vsubq_f64(a, b); }
    static V madd(V w, V x, V s) noexcept { return vfmaq_f64(s, w, x); }
    static V nmadd(V w, V x, V s) noexcept { return vfmsq_f64(s, w, x); }
};
#else
template <typename S>
struct BlepRow
{
    using V = S;
    static constexpr int kWidth = 1;
    static V load(const S* p) noexcept { return *p; }
    static V loadSlopes(const float* p) noexcept { return static_cast<S>(*p); }
    static void store(S* p, V v) noexcept { *p = v; }
    static V set1(S x) noexcept { return x; }
    static V mul(V a, V b) noexcept { return a * b; }
    static V add(V a, V b) noexcept { return a + b; }
    static V sub(V a, V b) noexcept { return a - b; }
    // One product to a sum, in a statement of its own: the same rounding
    // wherever a compiler fuses products and sums.
    static V madd(V w, V x, V s) noexcept
    {
        s += w * x;
        return s;
    }
    static V nmadd(V w, V x, V s) noexcept
    {
        s -= w * x;
        return s;
    }
};
#endif

/// The row's taps added to the store with the correction's sign (Sign 1
/// or -1: the rows are kept at twice the residual, so a jump of 2 is the
/// row itself), or times half the jump (Sign 0).
template <int Sign, typename S>
inline typename BlepRow<S>::V blepWithRow(typename BlepRow<S>::V r, typename BlepRow<S>::V b,
                                          typename BlepRow<S>::V half) noexcept
{
    using L = BlepRow<S>;
    if constexpr (Sign > 0) return L::add(r, b);
    else if constexpr (Sign < 0) return L::sub(r, b);
    else return L::madd(half, b, r);
}

/// One register of a correction's taps where the row's curvature counts,
/// added to the store. The row's taps, b, go in with the whole amplitude,
/// and what the position's distance from the row moves them by comes on
/// top: r = (r + jump / 2 * b) + w * (d1 + t * d2), d1 the row's slope and
/// d2 its curvature, t the distance and w the distance times half the jump.
template <int Sign, typename S>
inline void blepCurveTaps(const S* b, const float* d1, const float* d2, S* r, typename BlepRow<S>::V half,
                          typename BlepRow<S>::V w, typename BlepRow<S>::V t) noexcept
{
    using L = BlepRow<S>;
    const typename L::V slope = L::madd(t, L::loadSlopes(d2), L::loadSlopes(d1));
    L::store(r, L::madd(w, slope, blepWithRow<Sign, S>(L::load(r), L::load(b), half)));
}

/// The same where the table keeps a fine part of the row (f): it goes in
/// with the small term, before the sum that rounds.
template <int Sign, typename S>
inline void blepFineTaps(const S* b, const float* d1, const float* d2, const S* f, S* r, typename BlepRow<S>::V half,
                         typename BlepRow<S>::V w, typename BlepRow<S>::V t) noexcept
{
    using L = BlepRow<S>;
    const typename L::V slope = L::madd(t, L::loadSlopes(d2), L::loadSlopes(d1));
    const typename L::V base = blepWithRow<Sign, S>(L::load(r), L::load(b), half);
    if constexpr (Sign == 0)
    {
        L::store(r, L::add(base, L::madd(half, L::load(f), L::mul(w, slope))));
    }
    else
    {
        // The fine part and the small term, then with the sign.
        const typename L::V minor = L::madd(t, slope, L::load(f));
        L::store(r, Sign > 0 ? L::add(base, minor) : L::sub(base, minor));
    }
}

/// One register of a correction's taps where the row's slope is enough:
/// r = (r + jump / 2 * b) + w * d1.
template <int Sign, typename S>
inline void blepSlopeTaps(const S* b, const float* d1, S* r, typename BlepRow<S>::V half, typename BlepRow<S>::V w) noexcept
{
    using L = BlepRow<S>;
    L::store(r, L::madd(w, L::loadSlopes(d1), blepWithRow<Sign, S>(L::load(r), L::load(b), half)));
}

/// blepAddTapered() for one sign of the jump (see blepWithRow()), over
/// kSpan slots.
template <int Sign, int kSpan, typename S>
inline void blepAddSigned(const S* b, const float* d1, std::ptrdiff_t curveAt, const S* fine, S halfJump, S weight,
                          S offset, S* r) noexcept
{
    using L = BlepRow<S>;
    using V = typename L::V;
    constexpr int kWidth = L::kWidth;
    const float* const d2 = d1 + curveAt;
    const V half = L::set1(halfJump), w = L::set1(weight), t = L::set1(offset);
    int k = 0;
    if (fine != nullptr)
        for (; k < kBlepFineEnd; k += kWidth)
            blepFineTaps<Sign, S>(b + k, d1 + k, d2 + k, fine + k, r + k, half, w, t);
    // Two registers to a turn.
    for (; k + 2 * kWidth <= kBlepQuadEnd; k += 2 * kWidth)
    {
        blepCurveTaps<Sign, S>(b + k, d1 + k, d2 + k, r + k, half, w, t);
        blepCurveTaps<Sign, S>(b + k + kWidth, d1 + k + kWidth, d2 + k + kWidth, r + k + kWidth, half, w, t);
    }
    for (; k < kBlepQuadEnd; k += kWidth)
        blepCurveTaps<Sign, S>(b + k, d1 + k, d2 + k, r + k, half, w, t);
    for (; k + 2 * kWidth <= kSpan; k += 2 * kWidth)
    {
        blepSlopeTaps<Sign, S>(b + k, d1 + k, r + k, half, w);
        blepSlopeTaps<Sign, S>(b + k + kWidth, d1 + k + kWidth, r + k + kWidth, half, w);
    }
    for (; k < kSpan; k += kWidth)
        blepSlopeTaps<Sign, S>(b + k, d1 + k, r + k, half, w);
}

/**
 * Adds one correction to the store from its slot `slot` on: whole registers
 * counted from the store's slot 0, as many of them for every correction (a
 * kernel's taps and a register more, whatever slot of its register the
 * correction starts at), so that the loops below have nothing to
 * mispredict. The slots of those registers beyond the kernel's taps are
 * written back with their value unchanged.
 *
 * b is the row nearest the correction's sub-sample position, from its first
 * tap: the kPad zeros kept before it are what a register that begins before
 * the correction's first slot reads, and the zeros after its last tap fill
 * the span. d1 is the row's slopes, the same way, and its curvatures are
 * curveAt further on. The table keeps its rows at twice the residual. A tap
 * is the row's times half the jump (`halfJump`), plus what the position's
 * distance from the row (`offset`, in rows; `weight` is that distance times
 * half the jump) moves it by: along the row's slope and curvature below
 * kBlepQuadEnd, along its slope from there on (slots counted from the first
 * register). Where the table keeps a fine part of its rows (`fine` not
 * null) the taps below kBlepFineEnd take it too.
 *
 * A jump of 2 or -2, every discontinuity of a free-running saw, pulse or
 * triangle, adds or takes away the row itself: a product less a tap than
 * any other jump, which multiplies it (`sign` 1, -1 or 0).
 *
 * Nothing here depends on which side of the row the position lies, so a
 * correction is the same instructions wherever it falls. The row itself is
 * scaled by half the jump and by nothing rounded: a correction has the
 * amplitude of its discontinuity exactly, and what is rounded is the small
 * part. And the weight is ready a product after the position is known,
 * which is what a sample read straight after the discontinuity waits for.
 */
template <typename S>
inline void blepAddTapered(const S* b, const float* d1, std::ptrdiff_t curveAt, const S* fine, S halfJump, S weight,
                           S offset, int sign, S* store, int slot) noexcept
{
    constexpr int kWidth = BlepRow<S>::kWidth;
    constexpr int kSpan = kBlepTaps + kWidth;
    static_assert(kSpan <= kBlepSpan, "a correction stays inside the store's margin");
    const int lead = slot & (kWidth - 1);
    b -= lead;
    d1 -= lead;
    if (fine != nullptr) fine -= lead;
    S* const r = store + (slot - lead);
    if (sign > 0) blepAddSigned<1, kSpan, S>(b, d1, curveAt, fine, halfJump, weight, offset, r);
    else if (sign < 0) blepAddSigned<-1, kSpan, S>(b, d1, curveAt, fine, halfJump, weight, offset, r);
    else blepAddSigned<0, kSpan, S>(b, d1, curveAt, fine, halfJump, weight, offset, r);
}

/// blepAddTapered() for a jump of 2 Sign, the sign known where it is
/// called: a caller that adds both rises and falls (a pulse, a triangle)
/// then has a call for each, not one test that changes its answer from one
/// discontinuity to the next.
template <int Sign, typename S>
inline void blepAddEdge(const S* b, const float* d1, std::ptrdiff_t curveAt, const S* fine, S weight, S offset, S* store,
                        int slot) noexcept
{
    constexpr int kWidth = BlepRow<S>::kWidth;
    constexpr int kSpan = kBlepTaps + kWidth;
    const int lead = slot & (kWidth - 1);
    b -= lead;
    d1 -= lead;
    if (fine != nullptr) fine -= lead;
    blepAddSigned<Sign, kSpan, S>(b, d1, curveAt, fine, S(Sign), weight, offset, store + (slot - lead));
}

/// The store brought back to its start: r[k] = r[k + shift] for k < live,
/// then zeros over the `shift` slots after those. Whole groups: shift and
/// live are multiples of a group's slots, as the corrections were added.
template <typename S>
inline void blepMoveBack(S* r, int shift, int live) noexcept
{
    using L = BlepRow<S>;
    int k = 0;
    for (; k < live; k += L::kWidth)
        L::store(r + k, L::load(r + k + shift));
    const typename L::V zero = L::set1(S(0));
    for (; k < live + shift; k += L::kWidth)
        L::store(r + k, zero);
}

/// Zeros over the first `slots` slots of the store (a multiple of a group's).
template <typename S>
inline void blepClear(S* r, int slots) noexcept
{
    using L = BlepRow<S>;
    const typename L::V zero = L::set1(S(0));
    for (int k = 0; k < slots; k += L::kWidth)
        L::store(r + k, zero);
}

/// out[k] = value for k < n: whole groups, the last one ending at the end.
template <typename S>
inline void blepFill(S* out, int n, S value) noexcept
{
    using L = BlepRow<S>;
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    if (n < kGroup)
    {
        for (int k = 0; k < n; ++k) out[k] = value;
        return;
    }
    const typename L::V v = L::set1(value);
    int done = 0;
    for (; done + kGroup <= n; done += kGroup)
        for (int k = 0; k < kGroup; k += L::kWidth)
            L::store(out + done + k, v);
    if (done < n)
        for (int k = 0; k < kGroup; k += L::kWidth)
            L::store(out + (n - kGroup) + k, v);
}

/// One cycle in units of the phase grid, and the mask that wraps a phase.
inline constexpr std::uint64_t kBlepCycle = std::uint64_t(1) << 52;
inline constexpr std::uint64_t kBlepPhaseMask = kBlepCycle - 1;
/// The bits of 2.0: with a phase in units for a mantissa they are the double
/// 2 + 2 * phase, in [2, 4), and the sawtooth's ramp is that minus 3.
inline constexpr std::uint64_t kBlepTwoBits = 0x4000000000000000ull;

/**
 * Phase lanes, kLanes at a time, each kept as the bits of the double
 * 2 + 2 * phase.
 *
 * from(u, steps) takes the phase u of its first lane, in units of the phase
 * grid, and the multiples of the increment for its lanes. advance() adds a
 * step in units to the mantissas and drops the carry out of them, which is
 * the wrap: a sum and a mask, exact. ramp() writes
 * (S(2 * phase - 1) + r) - off, the sawtooth over its slots of the store.
 */
struct BlepPhases
{
#if defined(DSPARK_BLEP_AVX2)
    static constexpr int kLanes = 4;
    __m256i u;

    [[nodiscard]] static BlepPhases from(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        const __m256i sum = _mm256_add_epi64(_mm256_set1_epi64x(static_cast<long long>(first)),
                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(steps)));
        return { _mm256_or_si256(_mm256_and_si256(sum, _mm256_set1_epi64x(static_cast<long long>(kBlepPhaseMask))),
                                 _mm256_set1_epi64x(static_cast<long long>(kBlepTwoBits))) };
    }
    void advance(std::uint64_t step) noexcept
    {
        u = _mm256_andnot_si256(_mm256_set1_epi64x(static_cast<long long>(kBlepCycle)),
                                _mm256_add_epi64(u, _mm256_set1_epi64x(static_cast<long long>(step))));
    }
    [[nodiscard]] __m256d saw() const noexcept { return _mm256_sub_pd(_mm256_castsi256_pd(u), _mm256_set1_pd(3.0)); }
    [[nodiscard]] __m256d level(std::uint64_t edge) const noexcept
    {
        const __m256d below = _mm256_cmp_pd(_mm256_castsi256_pd(u),
                                            _mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<long long>(edge))), _CMP_LT_OQ);
        return _mm256_xor_pd(_mm256_set1_pd(-1.0), _mm256_and_pd(below, _mm256_set1_pd(-0.0)));
    }
    static void emit(float* dst, const float* r, float off, __m256d value) noexcept
    {
        _mm_storeu_ps(dst, _mm_sub_ps(_mm_add_ps(_mm256_cvtpd_ps(value), _mm_loadu_ps(r)), _mm_set1_ps(off)));
    }
    static void emit(double* dst, const double* r, double off, __m256d value) noexcept
    {
        _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_add_pd(value, _mm256_loadu_pd(r)), _mm256_set1_pd(off)));
    }
#elif defined(DSPARK_BLEP_SSE2)
    static constexpr int kLanes = 2;
    __m128i u;

    [[nodiscard]] static BlepPhases from(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        const __m128i sum = _mm_add_epi64(_mm_set1_epi64x(static_cast<long long>(first)),
                                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(steps)));
        return { _mm_or_si128(_mm_and_si128(sum, _mm_set1_epi64x(static_cast<long long>(kBlepPhaseMask))),
                              _mm_set1_epi64x(static_cast<long long>(kBlepTwoBits))) };
    }
    void advance(std::uint64_t step) noexcept
    {
        u = _mm_andnot_si128(_mm_set1_epi64x(static_cast<long long>(kBlepCycle)),
                             _mm_add_epi64(u, _mm_set1_epi64x(static_cast<long long>(step))));
    }
    [[nodiscard]] __m128d saw() const noexcept { return _mm_sub_pd(_mm_castsi128_pd(u), _mm_set1_pd(3.0)); }
    [[nodiscard]] __m128d level(std::uint64_t edge) const noexcept
    {
        const __m128d below = _mm_cmplt_pd(_mm_castsi128_pd(u), _mm_castsi128_pd(_mm_set1_epi64x(static_cast<long long>(edge))));
        return _mm_xor_pd(_mm_set1_pd(-1.0), _mm_and_pd(below, _mm_set1_pd(-0.0)));
    }
    static void emit(float* dst, const float* r, float off, __m128d value) noexcept
    {
        // Two floats: the low halves of the registers.
        const __m128 slots = _mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(r)));
        const __m128 out = _mm_sub_ps(_mm_add_ps(_mm_cvtpd_ps(value), slots), _mm_set1_ps(off));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), _mm_castps_si128(out));
    }
    static void emit(double* dst, const double* r, double off, __m128d value) noexcept
    {
        _mm_storeu_pd(dst, _mm_sub_pd(_mm_add_pd(value, _mm_loadu_pd(r)), _mm_set1_pd(off)));
    }
    /// Four floats from two registers of phases.
    static void emitPair(float* dst, const float* r, float off, __m128d first, __m128d second) noexcept
    {
        const __m128 value = _mm_movelh_ps(_mm_cvtpd_ps(first), _mm_cvtpd_ps(second));
        _mm_storeu_ps(dst, _mm_sub_ps(_mm_add_ps(value, _mm_loadu_ps(r)), _mm_set1_ps(off)));
    }
#elif defined(DSPARK_BLEP_NEON)
    static constexpr int kLanes = 2;
    uint64x2_t u;

    [[nodiscard]] static BlepPhases from(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        return { vorrq_u64(vandq_u64(vaddq_u64(vdupq_n_u64(first), vld1q_u64(steps)), vdupq_n_u64(kBlepPhaseMask)),
                           vdupq_n_u64(kBlepTwoBits)) };
    }
    void advance(std::uint64_t step) noexcept
    {
        u = vbicq_u64(vaddq_u64(u, vdupq_n_u64(step)), vdupq_n_u64(kBlepCycle));
    }
    [[nodiscard]] float64x2_t saw() const noexcept { return vsubq_f64(vreinterpretq_f64_u64(u), vdupq_n_f64(3.0)); }
    [[nodiscard]] float64x2_t level(std::uint64_t edge) const noexcept
    {
        const uint64x2_t below = vcltq_f64(vreinterpretq_f64_u64(u), vreinterpretq_f64_u64(vdupq_n_u64(edge)));
        return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vdupq_n_f64(-1.0)),
                                               vandq_u64(below, vdupq_n_u64(0x8000000000000000ull))));
    }
    static void emit(float* dst, const float* r, float off, float64x2_t value) noexcept
    {
        vst1_f32(dst, vsub_f32(vadd_f32(vcvt_f32_f64(value), vld1_f32(r)), vdup_n_f32(off)));
    }
    static void emit(double* dst, const double* r, double off, float64x2_t value) noexcept
    {
        vst1q_f64(dst, vsubq_f64(vaddq_f64(value, vld1q_f64(r)), vdupq_n_f64(off)));
    }
    /// Four floats from two registers of phases.
    static void emitPair(float* dst, const float* r, float off, float64x2_t first, float64x2_t second) noexcept
    {
        const float32x4_t value = vcombine_f32(vcvt_f32_f64(first), vcvt_f32_f64(second));
        vst1q_f32(dst, vsubq_f32(vaddq_f32(value, vld1q_f32(r)), vdupq_n_f32(off)));
    }
#else
    static constexpr int kLanes = 1;
    std::uint64_t u;

    [[nodiscard]] static BlepPhases from(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        return { ((first + steps[0]) & kBlepPhaseMask) | kBlepTwoBits };
    }
    void advance(std::uint64_t step) noexcept { u = (u + step) & ~kBlepCycle; }
    [[nodiscard]] double saw() const noexcept { return std::bit_cast<double>(u) - 3.0; }
    [[nodiscard]] double level(std::uint64_t edge) const noexcept
    {
        return std::bit_cast<double>(u) < std::bit_cast<double>(edge) ? 1.0 : -1.0;
    }
    static void emit(float* dst, const float* r, float off, double value) noexcept
    {
        *dst = (static_cast<float>(value) + *r) - off;
    }
    static void emit(double* dst, const double* r, double off, double value) noexcept { *dst = (value + *r) - off; }
#endif

    template <typename S>
    void ramp(S* dst, const S* r, S off) const noexcept { emit(dst, r, off, saw()); }
    /// The pulse over its slots of the store: (S(level) + r) - off, the
    /// level 1 for the lanes below `edge` (the bits of the double
    /// 2 + 2 * falling edge) and -1 for the others.
    template <typename S>
    void pulse(S* dst, const S* r, S off, std::uint64_t edge) const noexcept { emit(dst, r, off, level(edge)); }
};

/**
 * The phase lanes of one 32-byte group of the store, in Parts registers of
 * BlepPhases::kLanes lanes. One, two and four parts are spelt out register
 * by register, so that a compiler keeps them in registers across the loop
 * over the groups; the general form (scalar code) is a loop over an array.
 * start(u, steps) puts the phases u + steps[i] in the lanes; steps holds the
 * multiples 0 .. 7 of the increment.
 */
template <int Parts>
struct BlepGroup
{
    BlepPhases part[Parts];

    void start(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        for (int p = 0; p < Parts; ++p) part[p] = BlepPhases::from(first, steps + p * BlepPhases::kLanes);
    }
    void advance(std::uint64_t step) noexcept
    {
        for (int p = 0; p < Parts; ++p) part[p].advance(step);
    }
    template <typename S>
    void ramp(S* dst, const S* r, S off) const noexcept
    {
        for (int p = 0; p < Parts; ++p) part[p].ramp(dst + p * BlepPhases::kLanes, r + p * BlepPhases::kLanes, off);
    }
    template <typename S>
    void pulse(S* dst, const S* r, S off, std::uint64_t edge) const noexcept
    {
        for (int p = 0; p < Parts; ++p)
            part[p].pulse(dst + p * BlepPhases::kLanes, r + p * BlepPhases::kLanes, off, edge);
    }
};

template <>
struct BlepGroup<1>
{
    BlepPhases a;

    void start(std::uint64_t first, const std::uint64_t* steps) noexcept { a = BlepPhases::from(first, steps); }
    void advance(std::uint64_t step) noexcept { a.advance(step); }
    template <typename S>
    void ramp(S* dst, const S* r, S off) const noexcept { a.ramp(dst, r, off); }
    template <typename S>
    void pulse(S* dst, const S* r, S off, std::uint64_t edge) const noexcept { a.pulse(dst, r, off, edge); }
};

template <>
struct BlepGroup<2>
{
    BlepPhases a, b;

    void start(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        a = BlepPhases::from(first, steps);
        b = BlepPhases::from(first, steps + BlepPhases::kLanes);
    }
    void advance(std::uint64_t step) noexcept
    {
        a.advance(step);
        b.advance(step);
    }
    template <typename S>
    void ramp(S* dst, const S* r, S off) const noexcept
    {
        a.ramp(dst, r, off);
        b.ramp(dst + BlepPhases::kLanes, r + BlepPhases::kLanes, off);
    }
    template <typename S>
    void pulse(S* dst, const S* r, S off, std::uint64_t edge) const noexcept
    {
        a.pulse(dst, r, off, edge);
        b.pulse(dst + BlepPhases::kLanes, r + BlepPhases::kLanes, off, edge);
    }
};

template <>
struct BlepGroup<4>
{
    BlepPhases a, b, c, d;

    void start(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        a = BlepPhases::from(first, steps);
        b = BlepPhases::from(first, steps + BlepPhases::kLanes);
        c = BlepPhases::from(first, steps + 2 * BlepPhases::kLanes);
        d = BlepPhases::from(first, steps + 3 * BlepPhases::kLanes);
    }
    void advance(std::uint64_t step) noexcept
    {
        a.advance(step);
        b.advance(step);
        c.advance(step);
        d.advance(step);
    }
    template <typename S>
    void ramp(S* dst, const S* r, S off) const noexcept
    {
        a.ramp(dst, r, off);
        b.ramp(dst + BlepPhases::kLanes, r + BlepPhases::kLanes, off);
        c.ramp(dst + 2 * BlepPhases::kLanes, r + 2 * BlepPhases::kLanes, off);
        d.ramp(dst + 3 * BlepPhases::kLanes, r + 3 * BlepPhases::kLanes, off);
    }
    template <typename S>
    void pulse(S* dst, const S* r, S off, std::uint64_t edge) const noexcept
    {
        a.pulse(dst, r, off, edge);
        b.pulse(dst + BlepPhases::kLanes, r + BlepPhases::kLanes, off, edge);
        c.pulse(dst + 2 * BlepPhases::kLanes, r + 2 * BlepPhases::kLanes, off, edge);
        d.pulse(dst + 3 * BlepPhases::kLanes, r + 3 * BlepPhases::kLanes, off, edge);
    }
#if (defined(DSPARK_BLEP_SSE2) && !defined(DSPARK_BLEP_AVX2)) || defined(DSPARK_BLEP_NEON)
    /// Floats: two registers of phases to a register of them.
    void ramp(float* dst, const float* r, float off) const noexcept
    {
        BlepPhases::emitPair(dst, r, off, a.saw(), b.saw());
        BlepPhases::emitPair(dst + 4, r + 4, off, c.saw(), d.saw());
    }
    void pulse(float* dst, const float* r, float off, std::uint64_t edge) const noexcept
    {
        BlepPhases::emitPair(dst, r, off, a.level(edge), b.level(edge));
        BlepPhases::emitPair(dst + 4, r + 4, off, c.level(edge), d.level(edge));
    }
#endif
};

/// The n samples (fewer than a group's) of the first group in `part`, to
/// `out`, in pieces of fixed size.
template <typename S>
inline void blepCopyShort(S* out, const S* part, int n) noexcept
{
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    int k = 0;
    if constexpr (kGroup == 8)
        if (n & 4)
        {
            std::memcpy(out, part, 4 * sizeof(S));
            k = 4;
        }
    if (n & 2)
    {
        std::memcpy(out + k, part + k, 2 * sizeof(S));
        k += 2;
    }
    if (n & 1) out[k] = part[k];
}

/// out[k] = src[k] for k < n (the two apart): whole groups, the last one
/// ending at the end, in this copy's registers whatever the length.
template <typename S>
inline void blepCopy(S* out, const S* src, int n) noexcept
{
    using L = BlepRow<S>;
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    if (n < kGroup)
    {
        blepCopyShort(out, src, n);
        return;
    }
    int done = 0;
    for (; done + kGroup <= n; done += kGroup)
        for (int k = 0; k < kGroup; k += L::kWidth)
            L::store(out + done + k, L::load(src + done + k));
    if (done < n)
        for (int k = 0; k < kGroup; k += L::kWidth)
            L::store(out + (n - kGroup) + k, L::load(src + (n - kGroup) + k));
}

/// One group of a waveform written from its phase lanes: the pulse's level
/// against `edge`, or the sawtooth's ramp.
template <bool Pulse, typename Lanes, typename S>
inline void blepLanesOut(const Lanes& lanes, S* dst, const S* r, S off, std::uint64_t edge) noexcept
{
    (void) edge;
    if constexpr (Pulse) lanes.pulse(dst, r, off, edge);
    else lanes.ramp(dst, r, off);
}

/**
 * A waveform written from its phase lanes over the correction store, n
 * samples from slot r on: the phase of sample k is u0 + k * du in units of
 * the phase grid, wrapped, and `steps` holds the multiples 0 .. 7 of du.
 *
 * Every sample is a function of its own slot and phase alone, so the groups
 * may overlap: a stretch is written as a group at its start, whole groups
 * after it and a group that ends at its end, with no remainder loop. With
 * `lead` not zero the whole groups begin that many slots before r + kGroup:
 * on the store's own groups, for a stretch whose corrections have just been
 * added there (see the top of the file), r being `lead` slots into one of
 * them; with zero they follow from the first. The slots are read up to a
 * group beyond a stretch shorter than one.
 */
template <bool Pulse, typename S>
inline void blepLanesOver(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, const std::uint64_t* steps,
                          std::uint64_t edge, S off, int lead) noexcept
{
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    constexpr int kParts = kGroup / BlepPhases::kLanes;
    BlepGroup<kParts> lanes;
    lanes.start(u0, steps);
    if (n < kGroup)
    {
        S part[kGroup];
        blepLanesOut<Pulse>(lanes, part, r, off, edge);
        blepCopyShort(out, part, n);
        return;
    }
    blepLanesOut<Pulse>(lanes, out, r, off, edge);
    const std::uint64_t step = (static_cast<std::uint64_t>(kGroup) * du) & kBlepPhaseMask;
    int done = kGroup;
    if (lead != 0)
    {
        done = kGroup - lead;
        lanes.start(u0 + static_cast<std::uint64_t>(done) * du, steps);
    }
    else
    {
        lanes.advance(step);
    }
    for (; done + kGroup <= n; done += kGroup)
    {
        blepLanesOut<Pulse>(lanes, out + done, r + done, off, edge);
        lanes.advance(step);
    }
    if (done < n)
    {
        lanes.start(u0 + static_cast<std::uint64_t>(n - kGroup) * du, steps);
        blepLanesOut<Pulse>(lanes, out + (n - kGroup), r + (n - kGroup), off, edge);
    }
}

/// The sawtooth over the correction store: out[k] = (S(2 * phase(k) - 1) +
/// r[k]) - off (see blepLanesOver()).
template <typename S>
inline void blepSawOver(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, const std::uint64_t* steps, S off,
                        int lead) noexcept
{
    blepLanesOver<false, S>(out, r, n, u0, du, steps, 0, off, lead);
}

/// The pulse over the correction store: out[k] = (level(k) + r[k]) - off,
/// the level 1 while the phase's lane, the double 2 + 2 * phase(k), is below
/// the one whose bits are `edge`, and -1 from there on (see blepLanesOver()).
template <typename S>
inline void blepPulseOver(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, const std::uint64_t* steps,
                          std::uint64_t edge, S off, int lead) noexcept
{
    blepLanesOver<true, S>(out, r, n, u0, du, steps, edge, off, lead);
}

/// One group of a level over the store: dst[k] = (level + r[k]) - off.
template <typename S>
inline void blepLevelGroup(S* dst, const S* r, typename BlepRow<S>::V level, typename BlepRow<S>::V off) noexcept
{
    using L = BlepRow<S>;
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    for (int k = 0; k < kGroup; k += L::kWidth)
        L::store(dst + k, L::sub(L::add(level, L::load(r + k)), off));
}

/**
 * A level over the correction store, n samples from slot r on:
 * out[k] = (level + r[k]) - off, the pulse between two of its edges. Written
 * in groups like blepSawOver(), with the same `lead`.
 */
template <typename S>
inline void blepLevelOver(S* out, const S* r, int n, S level, S off, int lead) noexcept
{
    using L = BlepRow<S>;
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    const typename L::V lv = L::set1(level), ov = L::set1(off);
    if (n < kGroup)
    {
        S part[kGroup];
        blepLevelGroup<S>(part, r, lv, ov);
        blepCopyShort(out, part, n);
        return;
    }
    blepLevelGroup<S>(out, r, lv, ov);
    int done = (lead != 0) ? kGroup - lead : kGroup;
    for (; done + kGroup <= n; done += kGroup)
        blepLevelGroup<S>(out + done, r + done, lv, ov);
    if (done < n)
        blepLevelGroup<S>(out + (n - kGroup), r + (n - kGroup), lv, ov);
}

/// out[j] = float(v0 + j * dv) for j < n.
inline void blepRamp(float* out, int n, double v0, double dv) noexcept
{
    int j = 0;
    [[maybe_unused]] const auto at = [v0, dv](int k) noexcept { return v0 + static_cast<double>(k) * dv; };
#if defined(DSPARK_BLEP_AVX2)
    if (n >= 8)
    {
        __m256d lo = _mm256_set_pd(at(3), at(2), at(1), at(0));
        __m256d hi = _mm256_set_pd(at(7), at(6), at(5), at(4));
        const __m256d step = _mm256_set1_pd(8.0 * dv);
        for (; j + 8 <= n; j += 8)
        {
            _mm256_storeu_ps(out + j,
                             _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo)), _mm256_cvtpd_ps(hi), 1));
            lo = _mm256_add_pd(lo, step);
            hi = _mm256_add_pd(hi, step);
        }
    }
#endif
#if defined(DSPARK_BLEP_SSE2)
    if (n - j >= 4)
    {
        __m128d lo = _mm_set_pd(at(j + 1), at(j));
        __m128d hi = _mm_set_pd(at(j + 3), at(j + 2));
        const __m128d step = _mm_set1_pd(4.0 * dv);
        for (; j + 4 <= n; j += 4)
        {
            _mm_storeu_ps(out + j, _mm_movelh_ps(_mm_cvtpd_ps(lo), _mm_cvtpd_ps(hi)));
            lo = _mm_add_pd(lo, step);
            hi = _mm_add_pd(hi, step);
        }
    }
#elif defined(DSPARK_BLEP_NEON)
    if (n >= 4)
    {
        const double first[4] = { at(0), at(1), at(2), at(3) };
        float64x2_t lo = vld1q_f64(first), hi = vld1q_f64(first + 2);
        const float64x2_t step = vdupq_n_f64(4.0 * dv);
        for (; j + 4 <= n; j += 4)
        {
            vst1q_f32(out + j, vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi)));
            lo = vaddq_f64(lo, step);
            hi = vaddq_f64(hi, step);
        }
    }
#endif
    for (; j < n; ++j)
        out[j] = static_cast<float>(v0 + static_cast<double>(j) * dv);
}

/// The double form: out[j] = v0 + j * dv.
inline void blepRamp(double* out, int n, double v0, double dv) noexcept
{
    for (int j = 0; j < n; ++j)
        out[j] = v0 + static_cast<double>(j) * dv;
}

/// out[j] = float(v0 + j * dv) - off for j < n.
inline void blepRampOffset(float* out, int n, double v0, double dv, float off) noexcept
{
    int j = 0;
    [[maybe_unused]] const auto at = [v0, dv](int k) noexcept { return v0 + static_cast<double>(k) * dv; };
#if defined(DSPARK_BLEP_AVX2)
    if (n >= 8)
    {
        __m256d lo = _mm256_set_pd(at(3), at(2), at(1), at(0));
        __m256d hi = _mm256_set_pd(at(7), at(6), at(5), at(4));
        const __m256d step = _mm256_set1_pd(8.0 * dv);
        const __m256 o = _mm256_set1_ps(off);
        for (; j + 8 <= n; j += 8)
        {
            const __m256 v = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo)), _mm256_cvtpd_ps(hi), 1);
            _mm256_storeu_ps(out + j, _mm256_sub_ps(v, o));
            lo = _mm256_add_pd(lo, step);
            hi = _mm256_add_pd(hi, step);
        }
    }
#endif
#if defined(DSPARK_BLEP_SSE2)
    if (n - j >= 4)
    {
        __m128d lo = _mm_set_pd(at(j + 1), at(j));
        __m128d hi = _mm_set_pd(at(j + 3), at(j + 2));
        const __m128d step = _mm_set1_pd(4.0 * dv);
        const __m128 o = _mm_set1_ps(off);
        for (; j + 4 <= n; j += 4)
        {
            _mm_storeu_ps(out + j, _mm_sub_ps(_mm_movelh_ps(_mm_cvtpd_ps(lo), _mm_cvtpd_ps(hi)), o));
            lo = _mm_add_pd(lo, step);
            hi = _mm_add_pd(hi, step);
        }
    }
#elif defined(DSPARK_BLEP_NEON)
    if (n >= 4)
    {
        const double first[4] = { at(0), at(1), at(2), at(3) };
        float64x2_t lo = vld1q_f64(first), hi = vld1q_f64(first + 2);
        const float64x2_t step = vdupq_n_f64(4.0 * dv);
        const float32x4_t o = vdupq_n_f32(off);
        for (; j + 4 <= n; j += 4)
        {
            vst1q_f32(out + j, vsubq_f32(vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi)), o));
            lo = vaddq_f64(lo, step);
            hi = vaddq_f64(hi, step);
        }
    }
#endif
    for (; j < n; ++j)
        out[j] = static_cast<float>(v0 + static_cast<double>(j) * dv) - off;
}

/// The double form: out[j] = (v0 + j * dv) - off.
inline void blepRampOffset(double* out, int n, double v0, double dv, double off) noexcept
{
    for (int j = 0; j < n; ++j)
        out[j] = (v0 + static_cast<double>(j) * dv) - off;
}
