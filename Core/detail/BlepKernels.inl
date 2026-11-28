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
// The correction store of an oscillator is rewritten in whole 32-byte groups
// (eight float slots, four double ones) that begin on 32-byte boundaries of
// memory, whichever slot a correction starts at, and read back the same way
// right after it: such a load matches the store instruction that wrote those
// bytes, and never waits for it.
//
// The phases of a stretch are stepped as integers, in units of the
// oscillator's phase grid (2^-52 of a cycle): a sum and a mask, which is
// exact and wraps by itself, so a lane holds exactly the phase the per-sample
// recursion reaches. This file includes nothing.

/// The taps of a correction that are interpolated between four rows (below
/// kBlepCubicEnd), three (below kBlepQuadEnd) and two (the rest): multiples
/// of a group's slots. See MinBlepTable.
inline constexpr int kBlepCubicEnd = 40;
inline constexpr int kBlepQuadEnd = 88;

/**
 * The lane operations of the correction kernel for rows and a store of S:
 * kWidth lanes to a register. madd(w, x, s) is s + w * x, fused where the
 * copy has a fused multiply-add; below(first, lead) marks the lanes whose
 * index first + i is below lead, and select(m, a, b) takes a there, b
 * elsewhere.
 */
template <typename S> struct BlepRow;

#if defined(DSPARK_BLEP_AVX2)
template <>
struct BlepRow<float>
{
    using V = __m256;
    using M = __m256;
    static constexpr int kWidth = 8;
    static V load(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static void store(float* p, V v) noexcept { _mm256_storeu_ps(p, v); }
    static V set1(float x) noexcept { return _mm256_set1_ps(x); }
    static V mul(V a, V b) noexcept { return _mm256_mul_ps(a, b); }
    static V add(V a, V b) noexcept { return _mm256_add_ps(a, b); }
#if defined(DSPARK_BLEP_FMA)
    static V madd(V w, V x, V s) noexcept { return _mm256_fmadd_ps(w, x, s); }
#else
    static V madd(V w, V x, V s) noexcept { return _mm256_add_ps(s, _mm256_mul_ps(w, x)); }
#endif
    static M below(int first, int lead) noexcept
    {
        const __m256i index = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(first));
        return _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(lead), index));
    }
    static V select(M m, V a, V b) noexcept { return _mm256_blendv_ps(b, a, m); }
};

template <>
struct BlepRow<double>
{
    using V = __m256d;
    using M = __m256d;
    static constexpr int kWidth = 4;
    static V load(const double* p) noexcept { return _mm256_loadu_pd(p); }
    static void store(double* p, V v) noexcept { _mm256_storeu_pd(p, v); }
    static V set1(double x) noexcept { return _mm256_set1_pd(x); }
    static V mul(V a, V b) noexcept { return _mm256_mul_pd(a, b); }
    static V add(V a, V b) noexcept { return _mm256_add_pd(a, b); }
#if defined(DSPARK_BLEP_FMA)
    static V madd(V w, V x, V s) noexcept { return _mm256_fmadd_pd(w, x, s); }
#else
    static V madd(V w, V x, V s) noexcept { return _mm256_add_pd(s, _mm256_mul_pd(w, x)); }
#endif
    static M below(int first, int lead) noexcept
    {
        const __m256i index = _mm256_add_epi64(_mm256_setr_epi64x(0, 1, 2, 3), _mm256_set1_epi64x(first));
        return _mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_set1_epi64x(lead), index));
    }
    static V select(M m, V a, V b) noexcept { return _mm256_blendv_pd(b, a, m); }
};
#elif defined(DSPARK_BLEP_SSE2)
template <>
struct BlepRow<float>
{
    using V = __m128;
    using M = __m128;
    static constexpr int kWidth = 4;
    static V load(const float* p) noexcept { return _mm_loadu_ps(p); }
    static void store(float* p, V v) noexcept { _mm_storeu_ps(p, v); }
    static V set1(float x) noexcept { return _mm_set1_ps(x); }
    static V mul(V a, V b) noexcept { return _mm_mul_ps(a, b); }
    static V add(V a, V b) noexcept { return _mm_add_ps(a, b); }
    static V madd(V w, V x, V s) noexcept { return _mm_add_ps(s, _mm_mul_ps(w, x)); }
    static M below(int first, int lead) noexcept
    {
        const __m128i index = _mm_add_epi32(_mm_setr_epi32(0, 1, 2, 3), _mm_set1_epi32(first));
        return _mm_castsi128_ps(_mm_cmpgt_epi32(_mm_set1_epi32(lead), index));
    }
    static V select(M m, V a, V b) noexcept { return _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b)); }
};

template <>
struct BlepRow<double>
{
    using V = __m128d;
    using M = __m128d;
    static constexpr int kWidth = 2;
    static V load(const double* p) noexcept { return _mm_loadu_pd(p); }
    static void store(double* p, V v) noexcept { _mm_storeu_pd(p, v); }
    static V set1(double x) noexcept { return _mm_set1_pd(x); }
    static V mul(V a, V b) noexcept { return _mm_mul_pd(a, b); }
    static V add(V a, V b) noexcept { return _mm_add_pd(a, b); }
    static V madd(V w, V x, V s) noexcept { return _mm_add_pd(s, _mm_mul_pd(w, x)); }
    static M below(int first, int lead) noexcept
    {
        return _mm_castsi128_pd(_mm_set_epi64x(first + 1 < lead ? -1 : 0, first < lead ? -1 : 0));
    }
    static V select(M m, V a, V b) noexcept { return _mm_or_pd(_mm_and_pd(m, a), _mm_andnot_pd(m, b)); }
};
#elif defined(DSPARK_BLEP_NEON)
template <>
struct BlepRow<float>
{
    using V = float32x4_t;
    using M = uint32x4_t;
    static constexpr int kWidth = 4;
    static V load(const float* p) noexcept { return vld1q_f32(p); }
    static void store(float* p, V v) noexcept { vst1q_f32(p, v); }
    static V set1(float x) noexcept { return vdupq_n_f32(x); }
    static V mul(V a, V b) noexcept { return vmulq_f32(a, b); }
    static V add(V a, V b) noexcept { return vaddq_f32(a, b); }
    static V madd(V w, V x, V s) noexcept { return vfmaq_f32(s, w, x); }
    static M below(int first, int lead) noexcept
    {
        const std::int32_t index[4] = { first, first + 1, first + 2, first + 3 };
        return vcltq_s32(vld1q_s32(index), vdupq_n_s32(lead));
    }
    static V select(M m, V a, V b) noexcept { return vbslq_f32(m, a, b); }
};

template <>
struct BlepRow<double>
{
    using V = float64x2_t;
    using M = uint64x2_t;
    static constexpr int kWidth = 2;
    static V load(const double* p) noexcept { return vld1q_f64(p); }
    static void store(double* p, V v) noexcept { vst1q_f64(p, v); }
    static V set1(double x) noexcept { return vdupq_n_f64(x); }
    static V mul(V a, V b) noexcept { return vmulq_f64(a, b); }
    static V add(V a, V b) noexcept { return vaddq_f64(a, b); }
    static V madd(V w, V x, V s) noexcept { return vfmaq_f64(s, w, x); }
    static M below(int first, int lead) noexcept
    {
        const std::int64_t index[2] = { first, first + 1 };
        return vcltq_s64(vld1q_s64(index), vdupq_n_s64(lead));
    }
    static V select(M m, V a, V b) noexcept { return vbslq_f64(m, a, b); }
};
#else
template <typename S>
struct BlepRow
{
    using V = S;
    using M = bool;
    static constexpr int kWidth = 1;
    static V load(const S* p) noexcept { return *p; }
    static void store(S* p, V v) noexcept { *p = v; }
    static V set1(S x) noexcept { return x; }
    static V mul(V a, V b) noexcept { return a * b; }
    static V add(V a, V b) noexcept { return a + b; }
    // One product to a sum, in a statement of its own: the same rounding
    // wherever a compiler fuses products and sums.
    static V madd(V w, V x, V s) noexcept
    {
        s += w * x;
        return s;
    }
    static M below(int first, int lead) noexcept { return first < lead; }
    static V select(M m, V a, V b) noexcept { return m ? a : b; }
};
#endif

/// r[k .. k + width) += w0 * a + w1 * b + w2 * c + w3 * d over those lanes:
/// the first product, then one product more to each sum, then the store.
template <typename S>
inline void blepAddFour(const S* a, const S* b, const S* c, const S* d, S* r, int k, typename BlepRow<S>::V w0,
                        typename BlepRow<S>::V w1, typename BlepRow<S>::V w2, typename BlepRow<S>::V w3) noexcept
{
    using L = BlepRow<S>;
    typename L::V s = L::mul(w0, L::load(a + k));
    s = L::madd(w1, L::load(b + k), s);
    s = L::madd(w2, L::load(c + k), s);
    s = L::madd(w3, L::load(d + k), s);
    L::store(r + k, L::add(L::load(r + k), s));
}

/**
 * Adds one correction to the store: its taps from r + lead on, in `groups`
 * whole 32-byte groups from r (the lead slots before the first tap meet the
 * zeros kept before the rows).
 *
 * The rows a, a + stride, a + 2 stride and a + 3 stride are the four around
 * the correction's sub-sample position, already offset so that a[lead] is
 * the first tap. w holds three sets of four row weights: w[0 .. 3] for the
 * taps below kBlepCubicEnd, w[4 .. 7] for those below kBlepQuadEnd (three
 * rows from row quadFirst; the fourth weight is zero) and w[8 .. 11] for the
 * rest (the two middle rows). A tap's sum is its set's products added in row
 * order, whichever group it falls in: a weight of zero adds nothing, so the
 * groups that hold taps of one set read only that set's rows, and the two
 * that hold taps of two (lead not zero) take each lane's own weights.
 */
template <typename S>
inline void blepAddTapered(const S* a, std::ptrdiff_t stride, const S* w, int quadFirst, S* r, int groups, int lead) noexcept
{
    using L = BlepRow<S>;
    using V = typename L::V;
    constexpr int kWidth = L::kWidth;
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    const S* const b = a + stride;
    const S* const c = b + stride;
    const S* const d = c + stride;
    const V c0 = L::set1(w[0]), c1 = L::set1(w[1]), c2 = L::set1(w[2]), c3 = L::set1(w[3]);
    const V q0 = L::set1(w[4]), q1 = L::set1(w[5]), q2 = L::set1(w[6]), q3 = L::set1(w[7]);
    const V l1 = L::set1(w[9]), l2 = L::set1(w[10]);
    const V zero = L::set1(S(0));
    int k = 0;
    for (; k < kBlepCubicEnd; k += kWidth)
        blepAddFour<S>(a, b, c, d, r, k, c0, c1, c2, c3);
    if (lead != 0)
        for (int i = 0; i < kGroup; i += kWidth, k += kWidth)
        {
            const auto first = L::below(i, lead);
            blepAddFour<S>(a, b, c, d, r, k, L::select(first, c0, q0), L::select(first, c1, q1), L::select(first, c2, q2),
                           L::select(first, c3, q3));
        }
    {
        const S* const p0 = a + quadFirst * stride;
        const S* const p1 = p0 + stride;
        const S* const p2 = p1 + stride;
        const V t0 = L::set1(w[4 + quadFirst]), t1 = L::set1(w[5 + quadFirst]), t2 = L::set1(w[6 + quadFirst]);
        for (; k < kBlepQuadEnd; k += kWidth)
        {
            V s = L::mul(t0, L::load(p0 + k));
            s = L::madd(t1, L::load(p1 + k), s);
            s = L::madd(t2, L::load(p2 + k), s);
            L::store(r + k, L::add(L::load(r + k), s));
        }
    }
    if (lead != 0)
        for (int i = 0; i < kGroup; i += kWidth, k += kWidth)
        {
            const auto first = L::below(i, lead);
            blepAddFour<S>(a, b, c, d, r, k, L::select(first, q0, zero), L::select(first, q1, l1), L::select(first, q2, l2),
                           L::select(first, q3, zero));
        }
    for (; k < kGroup * groups; k += kWidth)
    {
        V s = L::mul(l1, L::load(b + k));
        s = L::madd(l2, L::load(c + k), s);
        L::store(r + k, L::add(L::load(r + k), s));
    }
}

/// One cycle in units of the phase grid, and the mask that wraps a phase.
inline constexpr std::uint64_t kBlepCycle = std::uint64_t(1) << 52;
inline constexpr std::uint64_t kBlepPhaseMask = kBlepCycle - 1;
/// The bits of 1.0: with a phase in units for a mantissa they are the
/// double 1 + phase, in [1, 2).
inline constexpr std::uint64_t kBlepOneBits = 0x3FF0000000000000ull;

/**
 * Phase lanes, kLanes at a time, in units of the phase grid.
 *
 * from(u, steps) takes the phase u of its first lane and the multiples of
 * the increment for its lanes. ramp() writes (S(2 * phase - 1) + r) - off,
 * the sawtooth over its slots of the store; pulse() writes
 * (level + r) - off, the level 1 where the phase is below the falling edge
 * and -1 from it on. The edge comes as `edgeOne`, one plus the edge rounded
 * up to the grid: a phase on the grid is below the edge exactly when it is
 * below that.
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
        return { _mm256_and_si256(sum, _mm256_set1_epi64x(static_cast<long long>(kBlepPhaseMask))) };
    }
    void advance(std::uint64_t step) noexcept
    {
        u = _mm256_and_si256(_mm256_add_epi64(u, _mm256_set1_epi64x(static_cast<long long>(step))),
                             _mm256_set1_epi64x(static_cast<long long>(kBlepPhaseMask)));
    }
    [[nodiscard]] __m256d onePlus() const noexcept
    {
        return _mm256_castsi256_pd(_mm256_or_si256(u, _mm256_set1_epi64x(static_cast<long long>(kBlepOneBits))));
    }
    [[nodiscard]] __m256d saw() const noexcept
    {
        const __m256d x = onePlus();
        return _mm256_sub_pd(_mm256_add_pd(x, x), _mm256_set1_pd(3.0));
    }
    [[nodiscard]] __m256d level(double edgeOne) const noexcept
    {
        return _mm256_blendv_pd(_mm256_set1_pd(-1.0), _mm256_set1_pd(1.0),
                                _mm256_cmp_pd(onePlus(), _mm256_set1_pd(edgeOne), _CMP_LT_OQ));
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
        return { _mm_and_si128(sum, _mm_set1_epi64x(static_cast<long long>(kBlepPhaseMask))) };
    }
    void advance(std::uint64_t step) noexcept
    {
        u = _mm_and_si128(_mm_add_epi64(u, _mm_set1_epi64x(static_cast<long long>(step))),
                          _mm_set1_epi64x(static_cast<long long>(kBlepPhaseMask)));
    }
    [[nodiscard]] __m128d onePlus() const noexcept
    {
        return _mm_castsi128_pd(_mm_or_si128(u, _mm_set1_epi64x(static_cast<long long>(kBlepOneBits))));
    }
    [[nodiscard]] __m128d saw() const noexcept
    {
        const __m128d x = onePlus();
        return _mm_sub_pd(_mm_add_pd(x, x), _mm_set1_pd(3.0));
    }
    [[nodiscard]] __m128d level(double edgeOne) const noexcept
    {
        const __m128d below = _mm_cmplt_pd(onePlus(), _mm_set1_pd(edgeOne));
        return _mm_or_pd(_mm_and_pd(below, _mm_set1_pd(1.0)), _mm_andnot_pd(below, _mm_set1_pd(-1.0)));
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
#elif defined(DSPARK_BLEP_NEON)
    static constexpr int kLanes = 2;
    uint64x2_t u;

    [[nodiscard]] static BlepPhases from(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        return { vandq_u64(vaddq_u64(vdupq_n_u64(first), vld1q_u64(steps)), vdupq_n_u64(kBlepPhaseMask)) };
    }
    void advance(std::uint64_t step) noexcept
    {
        u = vandq_u64(vaddq_u64(u, vdupq_n_u64(step)), vdupq_n_u64(kBlepPhaseMask));
    }
    [[nodiscard]] float64x2_t onePlus() const noexcept
    {
        return vreinterpretq_f64_u64(vorrq_u64(u, vdupq_n_u64(kBlepOneBits)));
    }
    [[nodiscard]] float64x2_t saw() const noexcept
    {
        const float64x2_t x = onePlus();
        return vsubq_f64(vaddq_f64(x, x), vdupq_n_f64(3.0));
    }
    [[nodiscard]] float64x2_t level(double edgeOne) const noexcept
    {
        return vbslq_f64(vcltq_f64(onePlus(), vdupq_n_f64(edgeOne)), vdupq_n_f64(1.0), vdupq_n_f64(-1.0));
    }
    static void emit(float* dst, const float* r, float off, float64x2_t value) noexcept
    {
        vst1_f32(dst, vsub_f32(vadd_f32(vcvt_f32_f64(value), vld1_f32(r)), vdup_n_f32(off)));
    }
    static void emit(double* dst, const double* r, double off, float64x2_t value) noexcept
    {
        vst1q_f64(dst, vsubq_f64(vaddq_f64(value, vld1q_f64(r)), vdupq_n_f64(off)));
    }
#else
    static constexpr int kLanes = 1;
    std::uint64_t u;

    [[nodiscard]] static BlepPhases from(std::uint64_t first, const std::uint64_t* steps) noexcept
    {
        return { (first + steps[0]) & kBlepPhaseMask };
    }
    void advance(std::uint64_t step) noexcept { u = (u + step) & kBlepPhaseMask; }
    [[nodiscard]] double onePlus() const noexcept { return std::bit_cast<double>(u | kBlepOneBits); }
    [[nodiscard]] double saw() const noexcept
    {
        const double x = onePlus();
        return (x + x) - 3.0;
    }
    [[nodiscard]] double level(double edgeOne) const noexcept { return onePlus() < edgeOne ? 1.0 : -1.0; }
    static void emit(float* dst, const float* r, float off, double value) noexcept
    {
        *dst = (static_cast<float>(value) + *r) - off;
    }
    static void emit(double* dst, const double* r, double off, double value) noexcept { *dst = (value + *r) - off; }
#endif

    template <typename S>
    void ramp(S* dst, const S* r, S off) const noexcept { emit(dst, r, off, saw()); }
    template <typename S>
    void pulse(S* dst, const S* r, S off, double edgeOne) const noexcept { emit(dst, r, off, level(edgeOne)); }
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
    void pulse(S* dst, const S* r, S off, double edgeOne) const noexcept
    {
        for (int p = 0; p < Parts; ++p)
            part[p].pulse(dst + p * BlepPhases::kLanes, r + p * BlepPhases::kLanes, off, edgeOne);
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
    void pulse(S* dst, const S* r, S off, double edgeOne) const noexcept { a.pulse(dst, r, off, edgeOne); }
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
    void pulse(S* dst, const S* r, S off, double edgeOne) const noexcept
    {
        a.pulse(dst, r, off, edgeOne);
        b.pulse(dst + BlepPhases::kLanes, r + BlepPhases::kLanes, off, edgeOne);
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
    void pulse(S* dst, const S* r, S off, double edgeOne) const noexcept
    {
        a.pulse(dst, r, off, edgeOne);
        b.pulse(dst + BlepPhases::kLanes, r + BlepPhases::kLanes, off, edgeOne);
        c.pulse(dst + 2 * BlepPhases::kLanes, r + 2 * BlepPhases::kLanes, off, edgeOne);
        d.pulse(dst + 3 * BlepPhases::kLanes, r + 3 * BlepPhases::kLanes, off, edgeOne);
    }
};

/// One group of a stretch: the sawtooth or the pulse over its slots.
template <bool Pulse, class Lanes, typename S>
inline void blepEmitGroup(const Lanes& lanes, S* dst, const S* r, S off, double edgeOne) noexcept
{
    if constexpr (Pulse) lanes.pulse(dst, r, off, edgeOne);
    else
    {
        static_cast<void>(edgeOne);
        lanes.ramp(dst, r, off);
    }
}

/**
 * The samples of a stretch that reads the correction store, n of them from
 * slot r on: out[k] = (value(k) + r[k]) - off, where value(k) comes from the
 * phase u0 + k * du (units of the phase grid, wrapped): the sawtooth's ramp
 * 2 * phase - 1 (Pulse false) or the pulse's level against `edgeOne` (Pulse
 * true; see BlepPhases). `steps` holds the multiples 0 .. 7 of du.
 *
 * Every sample is a function of its own slot and phase alone, so the groups
 * may overlap: a stretch is written as a group at its start, whole groups
 * after it and a group that ends at its end, with no remainder loop. With
 * `grouped` the whole groups sit on the store's 32-byte boundaries, for a
 * stretch whose corrections have just been added there (see the top of the
 * file); otherwise they follow from the first. The slots are read up to a
 * group beyond a stretch shorter than one.
 */
template <typename S, bool Pulse>
inline void blepOverStore(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, const std::uint64_t* steps,
                          S off, double edgeOne, bool grouped) noexcept
{
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    constexpr int kParts = kGroup / BlepPhases::kLanes;
    using Lanes = BlepGroup<kParts>;
    Lanes lanes;
    lanes.start(u0, steps);
    if (n < kGroup)
    {
        // A stretch shorter than a group: through a temporary, copied out in
        // pieces of fixed size.
        S part[kGroup];
        blepEmitGroup<Pulse, Lanes, S>(lanes, part, r, off, edgeOne);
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
        return;
    }
    blepEmitGroup<Pulse, Lanes, S>(lanes, out, r, off, edgeOne);
    const std::uint64_t step = (static_cast<std::uint64_t>(kGroup) * du) & kBlepPhaseMask;
    const int lead = static_cast<int>((reinterpret_cast<std::uintptr_t>(r) / sizeof(S)) & static_cast<std::uintptr_t>(kGroup - 1));
    int done = kGroup;
    if (grouped && lead != 0)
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
        blepEmitGroup<Pulse, Lanes, S>(lanes, out + done, r + done, off, edgeOne);
        lanes.advance(step);
    }
    if (done < n)
    {
        lanes.start(u0 + static_cast<std::uint64_t>(n - kGroup) * du, steps);
        blepEmitGroup<Pulse, Lanes, S>(lanes, out + (n - kGroup), r + (n - kGroup), off, edgeOne);
    }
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

/// The sawtooth over the store: out[k] = (S(2 * phase(k) - 1) + r[k]) - off
/// for k < n, the phase u0 + k * du in units of the phase grid, wrapped
/// (see blepOverStore()).
template <typename S>
inline void blepSawOver(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, const std::uint64_t* steps, S off,
                        bool grouped) noexcept
{
    blepOverStore<S, false>(out, r, n, u0, du, steps, off, 0.0, grouped);
}

/// The pulse over the store: out[k] = (level + r[k]) - off for k < n, the
/// level 1 while the phase u0 + k * du is below the falling edge and -1 from
/// it on; `edgeOne` is one plus the edge rounded up to the phase grid.
template <typename S>
inline void blepPulseOver(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, const std::uint64_t* steps, S off,
                          double edgeOne, bool grouped) noexcept
{
    blepOverStore<S, true>(out, r, n, u0, du, steps, off, edgeOne, grouped);
}
