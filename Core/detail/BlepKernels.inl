// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// BlepKernels.inl - the block kernels of MinBlepTable and Oscillator, written
// once and included once per instruction set into its own namespace (no
// include guard on purpose). MinBlepTable.h includes it into
// detail::blep_narrow (SSE2, NEON or scalar) and, in x86-64 builds, again
// into detail::blep_avx2 inside SimdOps.h's exact AVX2 region (AVX2 without
// FMA). The includer defines the copy's features: DSPARK_BLEP_SSE2,
// DSPARK_BLEP_AVX2 (with DSPARK_BLEP_SSE2) or DSPARK_BLEP_NEON; none of them
// leaves the scalar loops.
//
// The correction store of an oscillator is read and rewritten in whole
// 32-byte groups (eight float slots, four double ones) that begin on 32-byte
// boundaries of memory, whichever slot a kernel starts at: every load of the
// store then matches the store instruction that wrote those bytes, and never
// waits for it. The phase lanes are stepped by addition on a grid where
// every sum involved is exact (see Oscillator), so a lane holds exactly the
// value the per-sample recursion reaches. This file includes nothing.

/// r[k] += ((w[0] * a[k] + w[1] * a[k + stride]) + w[2] * a[k + 2 * stride])
///       + w[3] * a[k + 3 * stride] for k < 8 * groups.
inline void blepAddCubic(const float* a, std::ptrdiff_t stride, const float* w, float* r, int groups) noexcept
{
    const float* const b = a + stride;
    const float* const c = b + stride;
    const float* const d = c + stride;
#if defined(DSPARK_BLEP_AVX2)
    const __m256 w0 = _mm256_set1_ps(w[0]), w1 = _mm256_set1_ps(w[1]);
    const __m256 w2 = _mm256_set1_ps(w[2]), w3 = _mm256_set1_ps(w[3]);
    for (int k = 0; k < 8 * groups; k += 8)
    {
        __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(a + k));
        s = _mm256_add_ps(s, _mm256_mul_ps(w1, _mm256_loadu_ps(b + k)));
        s = _mm256_add_ps(s, _mm256_mul_ps(w2, _mm256_loadu_ps(c + k)));
        s = _mm256_add_ps(s, _mm256_mul_ps(w3, _mm256_loadu_ps(d + k)));
        _mm256_storeu_ps(r + k, _mm256_add_ps(_mm256_loadu_ps(r + k), s));
    }
#elif defined(DSPARK_BLEP_SSE2)
    const __m128 w0 = _mm_set1_ps(w[0]), w1 = _mm_set1_ps(w[1]);
    const __m128 w2 = _mm_set1_ps(w[2]), w3 = _mm_set1_ps(w[3]);
    for (int k = 0; k < 8 * groups; k += 4)
    {
        __m128 s = _mm_mul_ps(w0, _mm_loadu_ps(a + k));
        s = _mm_add_ps(s, _mm_mul_ps(w1, _mm_loadu_ps(b + k)));
        s = _mm_add_ps(s, _mm_mul_ps(w2, _mm_loadu_ps(c + k)));
        s = _mm_add_ps(s, _mm_mul_ps(w3, _mm_loadu_ps(d + k)));
        _mm_storeu_ps(r + k, _mm_add_ps(_mm_loadu_ps(r + k), s));
    }
#elif defined(DSPARK_BLEP_NEON)
    const float32x4_t w0 = vdupq_n_f32(w[0]), w1 = vdupq_n_f32(w[1]);
    const float32x4_t w2 = vdupq_n_f32(w[2]), w3 = vdupq_n_f32(w[3]);
    for (int k = 0; k < 8 * groups; k += 4)
    {
        float32x4_t s = vmulq_f32(w0, vld1q_f32(a + k));
        s = vaddq_f32(s, vmulq_f32(w1, vld1q_f32(b + k)));
        s = vaddq_f32(s, vmulq_f32(w2, vld1q_f32(c + k)));
        s = vaddq_f32(s, vmulq_f32(w3, vld1q_f32(d + k)));
        vst1q_f32(r + k, vaddq_f32(vld1q_f32(r + k), s));
    }
#else
    // One product to a sum, as the vector forms above have it.
    for (int k = 0; k < 8 * groups; ++k)
    {
        float s = w[0] * a[k];
        s += w[1] * b[k];
        s += w[2] * c[k];
        s += w[3] * d[k];
        r[k] += s;
    }
#endif
}

/// The double form: the same sum for k < 4 * groups.
inline void blepAddCubic(const double* a, std::ptrdiff_t stride, const double* w, double* r, int groups) noexcept
{
    const double* const b = a + stride;
    const double* const c = b + stride;
    const double* const d = c + stride;
#if defined(DSPARK_BLEP_AVX2)
    const __m256d w0 = _mm256_set1_pd(w[0]), w1 = _mm256_set1_pd(w[1]);
    const __m256d w2 = _mm256_set1_pd(w[2]), w3 = _mm256_set1_pd(w[3]);
    for (int k = 0; k < 4 * groups; k += 4)
    {
        __m256d s = _mm256_mul_pd(w0, _mm256_loadu_pd(a + k));
        s = _mm256_add_pd(s, _mm256_mul_pd(w1, _mm256_loadu_pd(b + k)));
        s = _mm256_add_pd(s, _mm256_mul_pd(w2, _mm256_loadu_pd(c + k)));
        s = _mm256_add_pd(s, _mm256_mul_pd(w3, _mm256_loadu_pd(d + k)));
        _mm256_storeu_pd(r + k, _mm256_add_pd(_mm256_loadu_pd(r + k), s));
    }
#elif defined(DSPARK_BLEP_SSE2)
    const __m128d w0 = _mm_set1_pd(w[0]), w1 = _mm_set1_pd(w[1]);
    const __m128d w2 = _mm_set1_pd(w[2]), w3 = _mm_set1_pd(w[3]);
    for (int k = 0; k < 4 * groups; k += 2)
    {
        __m128d s = _mm_mul_pd(w0, _mm_loadu_pd(a + k));
        s = _mm_add_pd(s, _mm_mul_pd(w1, _mm_loadu_pd(b + k)));
        s = _mm_add_pd(s, _mm_mul_pd(w2, _mm_loadu_pd(c + k)));
        s = _mm_add_pd(s, _mm_mul_pd(w3, _mm_loadu_pd(d + k)));
        _mm_storeu_pd(r + k, _mm_add_pd(_mm_loadu_pd(r + k), s));
    }
#elif defined(DSPARK_BLEP_NEON)
    const float64x2_t w0 = vdupq_n_f64(w[0]), w1 = vdupq_n_f64(w[1]);
    const float64x2_t w2 = vdupq_n_f64(w[2]), w3 = vdupq_n_f64(w[3]);
    for (int k = 0; k < 4 * groups; k += 2)
    {
        float64x2_t s = vmulq_f64(w0, vld1q_f64(a + k));
        s = vaddq_f64(s, vmulq_f64(w1, vld1q_f64(b + k)));
        s = vaddq_f64(s, vmulq_f64(w2, vld1q_f64(c + k)));
        s = vaddq_f64(s, vmulq_f64(w3, vld1q_f64(d + k)));
        vst1q_f64(r + k, vaddq_f64(vld1q_f64(r + k), s));
    }
#else
    for (int k = 0; k < 4 * groups; ++k)
    {
        double s = w[0] * a[k];
        s += w[1] * b[k];
        s += w[2] * c[k];
        s += w[3] * d[k];
        r[k] += s;
    }
#endif
}

/**
 * Phase lanes in double, kLanes at a time, as the output kernels step them.
 *
 * A lane holds a value of period `period` kept in [1 - period, 1): the phase
 * itself (period 1) or the sawtooth's ramp, twice the phase minus one
 * (period 2). from() needs |index * dx| <= 2 and advance() a step of at most
 * `period`; inside those bounds every sum is exact on the oscillator's phase
 * grid, so each lane equals the per-sample recursion's value.
 */
struct BlepPhases
{
#if defined(DSPARK_BLEP_AVX2)
    static constexpr int kLanes = 4;
    __m256d v;

    /// Lane i holds x0 + (first + i) * dx, brought into [1 - period, 1).
    [[nodiscard]] static BlepPhases from(double x0, double dx, int first, double period) noexcept
    {
        const double f = static_cast<double>(first);
        const __m256d top = _mm256_set1_pd(1.0), per = _mm256_set1_pd(period);
        __m256d x = _mm256_add_pd(_mm256_set1_pd(x0),
                                  _mm256_mul_pd(_mm256_set_pd(f + 3.0, f + 2.0, f + 1.0, f), _mm256_set1_pd(dx)));
        x = _mm256_sub_pd(x, _mm256_and_pd(_mm256_cmp_pd(x, top, _CMP_GE_OQ), per));
        x = _mm256_add_pd(x, _mm256_and_pd(_mm256_cmp_pd(x, _mm256_sub_pd(top, per), _CMP_LT_OQ), per));
        return { x };
    }
    /// Every lane moves on by `step`, wrapping where it reaches 1.
    void advance(double step, double period) noexcept
    {
        v = _mm256_add_pd(v, _mm256_set1_pd(step));
        v = _mm256_sub_pd(v, _mm256_and_pd(_mm256_cmp_pd(v, _mm256_set1_pd(1.0), _CMP_GE_OQ), _mm256_set1_pd(period)));
    }
    /// dst[i] = (float(lane i) + r[i]) - off.
    void ramp(float* dst, const float* r, float off) const noexcept
    {
        _mm_storeu_ps(dst, _mm_sub_ps(_mm_add_ps(_mm256_cvtpd_ps(v), _mm_loadu_ps(r)), _mm_set1_ps(off)));
    }
    void ramp(double* dst, const double* r, double off) const noexcept
    {
        _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_add_pd(v, _mm256_loadu_pd(r)), _mm256_set1_pd(off)));
    }
    /// dst[i] = (level + r[i]) - off, the level 1 where lane i < edge and -1 elsewhere.
    void pulse(float* dst, const float* r, float off, double edge) const noexcept
    {
        const __m256d level = _mm256_blendv_pd(_mm256_set1_pd(-1.0), _mm256_set1_pd(1.0),
                                               _mm256_cmp_pd(v, _mm256_set1_pd(edge), _CMP_LT_OQ));
        _mm_storeu_ps(dst, _mm_sub_ps(_mm_add_ps(_mm256_cvtpd_ps(level), _mm_loadu_ps(r)), _mm_set1_ps(off)));
    }
    void pulse(double* dst, const double* r, double off, double edge) const noexcept
    {
        const __m256d level = _mm256_blendv_pd(_mm256_set1_pd(-1.0), _mm256_set1_pd(1.0),
                                               _mm256_cmp_pd(v, _mm256_set1_pd(edge), _CMP_LT_OQ));
        _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_add_pd(level, _mm256_loadu_pd(r)), _mm256_set1_pd(off)));
    }
#elif defined(DSPARK_BLEP_SSE2)
    static constexpr int kLanes = 2;
    __m128d v;

    [[nodiscard]] static BlepPhases from(double x0, double dx, int first, double period) noexcept
    {
        const double f = static_cast<double>(first);
        const __m128d top = _mm_set1_pd(1.0), per = _mm_set1_pd(period);
        __m128d x = _mm_add_pd(_mm_set1_pd(x0), _mm_mul_pd(_mm_set_pd(f + 1.0, f), _mm_set1_pd(dx)));
        x = _mm_sub_pd(x, _mm_and_pd(_mm_cmpge_pd(x, top), per));
        x = _mm_add_pd(x, _mm_and_pd(_mm_cmplt_pd(x, _mm_sub_pd(top, per)), per));
        return { x };
    }
    void advance(double step, double period) noexcept
    {
        v = _mm_add_pd(v, _mm_set1_pd(step));
        v = _mm_sub_pd(v, _mm_and_pd(_mm_cmpge_pd(v, _mm_set1_pd(1.0)), _mm_set1_pd(period)));
    }
    /// The two floats of p (and whatever follows them in its register) as a pair.
    static void storePair(float* dst, __m128 p) noexcept
    {
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), _mm_castps_si128(p));
    }
    [[nodiscard]] static __m128 loadPair(const float* r) noexcept
    {
        return _mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(r)));
    }
    void ramp(float* dst, const float* r, float off) const noexcept
    {
        storePair(dst, _mm_sub_ps(_mm_add_ps(_mm_cvtpd_ps(v), loadPair(r)), _mm_set1_ps(off)));
    }
    void ramp(double* dst, const double* r, double off) const noexcept
    {
        _mm_storeu_pd(dst, _mm_sub_pd(_mm_add_pd(v, _mm_loadu_pd(r)), _mm_set1_pd(off)));
    }
    [[nodiscard]] __m128d levels(double edge) const noexcept
    {
        const __m128d below = _mm_cmplt_pd(v, _mm_set1_pd(edge));
        return _mm_or_pd(_mm_and_pd(below, _mm_set1_pd(1.0)), _mm_andnot_pd(below, _mm_set1_pd(-1.0)));
    }
    void pulse(float* dst, const float* r, float off, double edge) const noexcept
    {
        storePair(dst, _mm_sub_ps(_mm_add_ps(_mm_cvtpd_ps(levels(edge)), loadPair(r)), _mm_set1_ps(off)));
    }
    void pulse(double* dst, const double* r, double off, double edge) const noexcept
    {
        _mm_storeu_pd(dst, _mm_sub_pd(_mm_add_pd(levels(edge), _mm_loadu_pd(r)), _mm_set1_pd(off)));
    }
#elif defined(DSPARK_BLEP_NEON)
    static constexpr int kLanes = 2;
    float64x2_t v;

    [[nodiscard]] static float64x2_t masked(uint64x2_t mask, float64x2_t x) noexcept
    {
        return vreinterpretq_f64_u64(vandq_u64(mask, vreinterpretq_u64_f64(x)));
    }
    [[nodiscard]] static BlepPhases from(double x0, double dx, int first, double period) noexcept
    {
        const double index[2] = { static_cast<double>(first), static_cast<double>(first) + 1.0 };
        const float64x2_t top = vdupq_n_f64(1.0), per = vdupq_n_f64(period);
        float64x2_t x = vaddq_f64(vdupq_n_f64(x0), vmulq_f64(vld1q_f64(index), vdupq_n_f64(dx)));
        x = vsubq_f64(x, masked(vcgeq_f64(x, top), per));
        x = vaddq_f64(x, masked(vcltq_f64(x, vsubq_f64(top, per)), per));
        return { x };
    }
    void advance(double step, double period) noexcept
    {
        v = vaddq_f64(v, vdupq_n_f64(step));
        v = vsubq_f64(v, masked(vcgeq_f64(v, vdupq_n_f64(1.0)), vdupq_n_f64(period)));
    }
    void ramp(float* dst, const float* r, float off) const noexcept
    {
        vst1_f32(dst, vsub_f32(vadd_f32(vcvt_f32_f64(v), vld1_f32(r)), vdup_n_f32(off)));
    }
    void ramp(double* dst, const double* r, double off) const noexcept
    {
        vst1q_f64(dst, vsubq_f64(vaddq_f64(v, vld1q_f64(r)), vdupq_n_f64(off)));
    }
    [[nodiscard]] float64x2_t levels(double edge) const noexcept
    {
        return vbslq_f64(vcltq_f64(v, vdupq_n_f64(edge)), vdupq_n_f64(1.0), vdupq_n_f64(-1.0));
    }
    void pulse(float* dst, const float* r, float off, double edge) const noexcept
    {
        vst1_f32(dst, vsub_f32(vadd_f32(vcvt_f32_f64(levels(edge)), vld1_f32(r)), vdup_n_f32(off)));
    }
    void pulse(double* dst, const double* r, double off, double edge) const noexcept
    {
        vst1q_f64(dst, vsubq_f64(vaddq_f64(levels(edge), vld1q_f64(r)), vdupq_n_f64(off)));
    }
#else
    static constexpr int kLanes = 1;
    double v;

    [[nodiscard]] static BlepPhases from(double x0, double dx, int first, double period) noexcept
    {
        double x = x0 + static_cast<double>(first) * dx;
        if (x >= 1.0) x -= period;
        if (x < 1.0 - period) x += period;
        return { x };
    }
    void advance(double step, double period) noexcept
    {
        v += step;
        if (v >= 1.0) v -= period;
    }
    void ramp(float* dst, const float* r, float off) const noexcept { *dst = (static_cast<float>(v) + *r) - off; }
    void ramp(double* dst, const double* r, double off) const noexcept { *dst = (v + *r) - off; }
    void pulse(float* dst, const float* r, float off, double edge) const noexcept
    {
        *dst = ((v < edge ? 1.0f : -1.0f) + *r) - off;
    }
    void pulse(double* dst, const double* r, double off, double edge) const noexcept
    {
        *dst = ((v < edge ? 1.0 : -1.0) + *r) - off;
    }
#endif
};

/**
 * The samples of a stretch that reads the correction store, n of them from
 * slot r on: out[k] = (value(k) + r[k]) - off, where value(k) is the lane
 * x0 + k * dx wrapped into [1 - period, 1) itself (Pulse false: the
 * sawtooth's ramp) or the level it gives, 1 below `edge` and -1 from it on
 * (Pulse true). Needs dx <= period / 8.
 *
 * The store is read in whole 32-byte groups from the boundary at or below r
 * to the one at or above r + n; the groups that are not wholly inside the
 * stretch are computed into a temporary and their samples copied out.
 */
template <typename S, bool Pulse>
inline void blepOverStore(S* out, const S* r, int n, double x0, double dx, double period, S off, double edge) noexcept
{
    constexpr int kGroup = static_cast<int>(32 / sizeof(S));
    constexpr int kLanes = BlepPhases::kLanes;
    constexpr int kParts = kGroup / kLanes;
    static_cast<void>(edge);   // only the pulse reads it
    const int lead = static_cast<int>((reinterpret_cast<std::uintptr_t>(r) / sizeof(S)) & static_cast<std::uintptr_t>(kGroup - 1));
    BlepPhases lanes[kParts];
    for (int p = 0; p < kParts; ++p)
        lanes[p] = BlepPhases::from(x0, dx, p * kLanes - lead, period);
    const double step = static_cast<double>(kGroup) * dx;
    const auto group = [&](S* dst, const S* src) noexcept {
        for (int p = 0; p < kParts; ++p)
        {
            if constexpr (Pulse) lanes[p].pulse(dst + p * kLanes, src + p * kLanes, off, edge);
            else lanes[p].ramp(dst + p * kLanes, src + p * kLanes, off);
            lanes[p].advance(step, period);
        }
    };
    const S* g = r - lead;
    int done = 0;
    if (lead != 0)
    {
        S part[kGroup];
        group(part, g);
        const int take = (kGroup - lead < n) ? kGroup - lead : n;
        for (int k = 0; k < take; ++k) out[k] = part[lead + k];
        done = take;
        g += kGroup;
    }
    for (; n - done >= kGroup; done += kGroup, g += kGroup)
        group(out + done, g);
    if (done < n)
    {
        S part[kGroup];
        group(part, g);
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

/// The sawtooth over the store: out[k] = (S(ramp k) + r[k]) - off for k < n,
/// the ramp v0 + k * dv kept in [-1, 1) (dv at most a quarter).
template <typename S>
inline void blepSawOver(S* out, const S* r, int n, double v0, double dv, S off) noexcept
{
    blepOverStore<S, false>(out, r, n, v0, dv, 2.0, off, 0.0);
}

/// The pulse over the store: out[k] = (level + r[k]) - off for k < n, the
/// level 1 while the phase ph + k * inc, kept in [0, 1), is below `edge` and
/// -1 from it on (inc at most an eighth).
template <typename S>
inline void blepPulseOver(S* out, const S* r, int n, double ph, double inc, S off, double edge) noexcept
{
    blepOverStore<S, true>(out, r, n, ph, inc, 1.0, off, edge);
}
