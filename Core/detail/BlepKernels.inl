// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// BlepKernels.inl - the block kernels of MinBlepTable and Oscillator, written
// once and included once per instruction set into its own namespace (no
// include guard on purpose). MinBlepTable.h includes it into
// detail::blep_narrow (SSE2, NEON or scalar) and, in x86-64 builds, again
// into detail::blep_avx2 (AVX2, with FMA where the copy has it). The includer
// defines the copy's features: DSPARK_BLEP_SSE2, DSPARK_BLEP_AVX2 (with
// DSPARK_BLEP_SSE2), DSPARK_BLEP_FMA (with DSPARK_BLEP_AVX2) or
// DSPARK_BLEP_NEON; none of them leaves the scalar loops.
//
// The correction store of an oscillator is read and rewritten in whole
// 32-byte groups (eight float slots, four double ones) that begin on 32-byte
// boundaries of memory, whichever slot a kernel starts at: every load of the
// store then matches the store instruction that wrote those bytes, and never
// waits for it.
//
// The phases of a stretch are stepped as integers, in units of the
// oscillator's phase grid (2^-52 of a cycle): a sum and a mask, which is
// exact and wraps by itself, so a lane holds exactly the phase the per-sample
// recursion reaches. This file includes nothing.

/// r[k] += w0 * a[k] + w1 * a[k + stride] + w2 * a[k + 2 * stride]
///       + w3 * a[k + 3 * stride] for k < 8 * groups: the products summed
/// in that order, then added to r.
inline void blepAddCubic(const float* a, std::ptrdiff_t stride, float w0f, float w1f, float w2f, float w3f,
                         float* r, int groups) noexcept
{
    const float* const b = a + stride;
    const float* const c = b + stride;
    const float* const d = c + stride;
#if defined(DSPARK_BLEP_AVX2)
    const __m256 w0 = _mm256_set1_ps(w0f), w1 = _mm256_set1_ps(w1f);
    const __m256 w2 = _mm256_set1_ps(w2f), w3 = _mm256_set1_ps(w3f);
    for (int k = 0; k < 8 * groups; k += 8)
    {
        __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(a + k));
#if defined(DSPARK_BLEP_FMA)
        s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(b + k), s);
        s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(c + k), s);
        s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(d + k), s);
#else
        s = _mm256_add_ps(s, _mm256_mul_ps(w1, _mm256_loadu_ps(b + k)));
        s = _mm256_add_ps(s, _mm256_mul_ps(w2, _mm256_loadu_ps(c + k)));
        s = _mm256_add_ps(s, _mm256_mul_ps(w3, _mm256_loadu_ps(d + k)));
#endif
        _mm256_storeu_ps(r + k, _mm256_add_ps(_mm256_loadu_ps(r + k), s));
    }
#elif defined(DSPARK_BLEP_SSE2)
    const __m128 w0 = _mm_set1_ps(w0f), w1 = _mm_set1_ps(w1f);
    const __m128 w2 = _mm_set1_ps(w2f), w3 = _mm_set1_ps(w3f);
    for (int k = 0; k < 8 * groups; k += 4)
    {
        __m128 s = _mm_mul_ps(w0, _mm_loadu_ps(a + k));
        s = _mm_add_ps(s, _mm_mul_ps(w1, _mm_loadu_ps(b + k)));
        s = _mm_add_ps(s, _mm_mul_ps(w2, _mm_loadu_ps(c + k)));
        s = _mm_add_ps(s, _mm_mul_ps(w3, _mm_loadu_ps(d + k)));
        _mm_storeu_ps(r + k, _mm_add_ps(_mm_loadu_ps(r + k), s));
    }
#elif defined(DSPARK_BLEP_NEON)
    const float32x4_t w0 = vdupq_n_f32(w0f), w1 = vdupq_n_f32(w1f);
    const float32x4_t w2 = vdupq_n_f32(w2f), w3 = vdupq_n_f32(w3f);
    for (int k = 0; k < 8 * groups; k += 4)
    {
        float32x4_t s = vmulq_f32(w0, vld1q_f32(a + k));
        s = vfmaq_f32(s, w1, vld1q_f32(b + k));
        s = vfmaq_f32(s, w2, vld1q_f32(c + k));
        s = vfmaq_f32(s, w3, vld1q_f32(d + k));
        vst1q_f32(r + k, vaddq_f32(vld1q_f32(r + k), s));
    }
#else
    // One product to a sum, as the vector forms above have it.
    for (int k = 0; k < 8 * groups; ++k)
    {
        float s = w0f * a[k];
        s += w1f * b[k];
        s += w2f * c[k];
        s += w3f * d[k];
        r[k] += s;
    }
#endif
}

/// The double form: the same sum for k < 4 * groups.
inline void blepAddCubic(const double* a, std::ptrdiff_t stride, double w0d, double w1d, double w2d, double w3d,
                         double* r, int groups) noexcept
{
    const double* const b = a + stride;
    const double* const c = b + stride;
    const double* const d = c + stride;
#if defined(DSPARK_BLEP_AVX2)
    const __m256d w0 = _mm256_set1_pd(w0d), w1 = _mm256_set1_pd(w1d);
    const __m256d w2 = _mm256_set1_pd(w2d), w3 = _mm256_set1_pd(w3d);
    for (int k = 0; k < 4 * groups; k += 4)
    {
        __m256d s = _mm256_mul_pd(w0, _mm256_loadu_pd(a + k));
#if defined(DSPARK_BLEP_FMA)
        s = _mm256_fmadd_pd(w1, _mm256_loadu_pd(b + k), s);
        s = _mm256_fmadd_pd(w2, _mm256_loadu_pd(c + k), s);
        s = _mm256_fmadd_pd(w3, _mm256_loadu_pd(d + k), s);
#else
        s = _mm256_add_pd(s, _mm256_mul_pd(w1, _mm256_loadu_pd(b + k)));
        s = _mm256_add_pd(s, _mm256_mul_pd(w2, _mm256_loadu_pd(c + k)));
        s = _mm256_add_pd(s, _mm256_mul_pd(w3, _mm256_loadu_pd(d + k)));
#endif
        _mm256_storeu_pd(r + k, _mm256_add_pd(_mm256_loadu_pd(r + k), s));
    }
#elif defined(DSPARK_BLEP_SSE2)
    const __m128d w0 = _mm_set1_pd(w0d), w1 = _mm_set1_pd(w1d);
    const __m128d w2 = _mm_set1_pd(w2d), w3 = _mm_set1_pd(w3d);
    for (int k = 0; k < 4 * groups; k += 2)
    {
        __m128d s = _mm_mul_pd(w0, _mm_loadu_pd(a + k));
        s = _mm_add_pd(s, _mm_mul_pd(w1, _mm_loadu_pd(b + k)));
        s = _mm_add_pd(s, _mm_mul_pd(w2, _mm_loadu_pd(c + k)));
        s = _mm_add_pd(s, _mm_mul_pd(w3, _mm_loadu_pd(d + k)));
        _mm_storeu_pd(r + k, _mm_add_pd(_mm_loadu_pd(r + k), s));
    }
#elif defined(DSPARK_BLEP_NEON)
    const float64x2_t w0 = vdupq_n_f64(w0d), w1 = vdupq_n_f64(w1d);
    const float64x2_t w2 = vdupq_n_f64(w2d), w3 = vdupq_n_f64(w3d);
    for (int k = 0; k < 4 * groups; k += 2)
    {
        float64x2_t s = vmulq_f64(w0, vld1q_f64(a + k));
        s = vfmaq_f64(s, w1, vld1q_f64(b + k));
        s = vfmaq_f64(s, w2, vld1q_f64(c + k));
        s = vfmaq_f64(s, w3, vld1q_f64(d + k));
        vst1q_f64(r + k, vaddq_f64(vld1q_f64(r + k), s));
    }
#else
    for (int k = 0; k < 4 * groups; ++k)
    {
        double s = w0d * a[k];
        s += w1d * b[k];
        s += w2d * c[k];
        s += w3d * d[k];
        r[k] += s;
    }
#endif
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
 * ramp() writes (S(2 * phase - 1) + r) - off, the sawtooth over its slots of
 * the store; pulse() writes (level + r) - off, the level 1 where the phase is
 * below the falling edge and -1 from it on. The edge comes as `edgeOne`, one
 * plus the edge rounded up to the grid: a phase on the grid is below the
 * edge exactly when it is below that.
 */
struct BlepPhases
{
#if defined(DSPARK_BLEP_AVX2)
    static constexpr int kLanes = 4;
    __m256i u;

    /// Lane i holds the phase u0 + (first + i) * du, wrapped.
    [[nodiscard]] static BlepPhases from(std::uint64_t u0, std::uint64_t du, int first) noexcept
    {
        const auto at = [u0, du, first](int i) noexcept {
            return static_cast<long long>((u0 + static_cast<std::uint64_t>(static_cast<std::int64_t>(first + i)) * du)
                                          & kBlepPhaseMask);
        };
        return { _mm256_set_epi64x(at(3), at(2), at(1), at(0)) };
    }
    /// Every lane moves on by `step` units.
    void advance(std::uint64_t step) noexcept
    {
        u = _mm256_and_si256(_mm256_add_epi64(u, _mm256_set1_epi64x(static_cast<long long>(step))),
                             _mm256_set1_epi64x(static_cast<long long>(kBlepPhaseMask)));
    }
    /// One plus the phase of every lane.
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

    [[nodiscard]] static BlepPhases from(std::uint64_t u0, std::uint64_t du, int first) noexcept
    {
        const auto at = [u0, du, first](int i) noexcept {
            return static_cast<long long>((u0 + static_cast<std::uint64_t>(static_cast<std::int64_t>(first + i)) * du)
                                          & kBlepPhaseMask);
        };
        return { _mm_set_epi64x(at(1), at(0)) };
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

    [[nodiscard]] static BlepPhases from(std::uint64_t u0, std::uint64_t du, int first) noexcept
    {
        const auto at = [u0, du, first](int i) noexcept {
            return (u0 + static_cast<std::uint64_t>(static_cast<std::int64_t>(first + i)) * du) & kBlepPhaseMask;
        };
        const std::uint64_t lanes[2] = { at(0), at(1) };
        return { vld1q_u64(lanes) };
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

    [[nodiscard]] static BlepPhases from(std::uint64_t u0, std::uint64_t du, int first) noexcept
    {
        return { (u0 + static_cast<std::uint64_t>(static_cast<std::int64_t>(first)) * du) & kBlepPhaseMask };
    }
    void advance(std::uint64_t step) noexcept { u = (u + step) & kBlepPhaseMask; }
    [[nodiscard]] double onePlus() const noexcept
    {
        return std::bit_cast<double>(u | kBlepOneBits);
    }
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
 */
template <int Parts>
struct BlepGroup
{
    BlepPhases part[Parts];

    void start(std::uint64_t u0, std::uint64_t du, int first) noexcept
    {
        for (int p = 0; p < Parts; ++p) part[p] = BlepPhases::from(u0, du, first + p * BlepPhases::kLanes);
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

    void start(std::uint64_t u0, std::uint64_t du, int first) noexcept { a = BlepPhases::from(u0, du, first); }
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

    void start(std::uint64_t u0, std::uint64_t du, int first) noexcept
    {
        a = BlepPhases::from(u0, du, first);
        b = BlepPhases::from(u0, du, first + BlepPhases::kLanes);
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

    void start(std::uint64_t u0, std::uint64_t du, int first) noexcept
    {
        a = BlepPhases::from(u0, du, first);
        b = BlepPhases::from(u0, du, first + BlepPhases::kLanes);
        c = BlepPhases::from(u0, du, first + 2 * BlepPhases::kLanes);
        d = BlepPhases::from(u0, du, first + 3 * BlepPhases::kLanes);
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

/**
 * The samples of a stretch that reads the correction store, n of them from
 * slot r on: out[k] = (value(k) + r[k]) - off, where value(k) comes from the
 * phase u0 + k * du (units of the phase grid, wrapped): the sawtooth's ramp
 * 2 * phase - 1 (Pulse false) or the pulse's level against `edgeOne` (Pulse
 * true; see BlepPhases).
 *
 * The store is read in whole 32-byte groups from the boundary at or below r
 * to the one at or above r + n; the groups that are not wholly inside the
 * stretch are computed into a temporary and their samples copied out.
 */
template <typename S, bool Pulse>
inline void blepOverStore(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, S off, double edgeOne) noexcept
{
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    constexpr int kParts = kGroup / BlepPhases::kLanes;
    static_cast<void>(edgeOne);   // only the pulse reads it
    const int lead = static_cast<int>((reinterpret_cast<std::uintptr_t>(r) / sizeof(S)) & static_cast<std::uintptr_t>(kGroup - 1));
    const std::uint64_t step = (static_cast<std::uint64_t>(kGroup) * du) & kBlepPhaseMask;
    BlepGroup<kParts> lanes;
    lanes.start(u0, du, -lead);
    const S* g = r - lead;
    int done = 0;
    if (lead != 0)
    {
        S part[kGroup];
        if constexpr (Pulse) lanes.pulse(part, g, off, edgeOne);
        else lanes.ramp(part, g, off);
        lanes.advance(step);
        const int take = (kGroup - lead < n) ? kGroup - lead : n;
        for (int k = 0; k < take; ++k) out[k] = part[lead + k];
        done = take;
        g += kGroup;
    }
    for (; n - done >= kGroup; done += kGroup, g += kGroup)
    {
        if constexpr (Pulse) lanes.pulse(out + done, g, off, edgeOne);
        else lanes.ramp(out + done, g, off);
        lanes.advance(step);
    }
    if (done < n)
    {
        S part[kGroup];
        if constexpr (Pulse) lanes.pulse(part, g, off, edgeOne);
        else lanes.ramp(part, g, off);
        for (int k = 0; done + k < n; ++k) out[done + k] = part[k];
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
/// for k < n, the phase u0 + k * du in units of the phase grid, wrapped.
template <typename S>
inline void blepSawOver(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, S off) noexcept
{
    blepOverStore<S, false>(out, r, n, u0, du, off, 0.0);
}

/// The pulse over the store: out[k] = (level + r[k]) - off for k < n, the
/// level 1 while the phase u0 + k * du is below the falling edge and -1 from
/// it on; `edgeOne` is one plus the edge rounded up to the phase grid.
template <typename S>
inline void blepPulseOver(S* out, const S* r, int n, std::uint64_t u0, std::uint64_t du, S off, double edgeOne) noexcept
{
    blepOverStore<S, true>(out, r, n, u0, du, off, edgeOne);
}
