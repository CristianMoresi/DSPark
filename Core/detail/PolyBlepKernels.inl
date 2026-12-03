// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// PolyBlepKernels.inl - the PolyBLEP saw and pulse written several samples
// at a time, on the vector abstraction of
// detail/SimdVec.inl. Written once and included once per instruction set
// into the namespace of that copy of Vec (no include guard on purpose):
// Oscillator.h includes it into dspark::simd
// and, in x86-64 builds that select kernels at run time, again into
// dspark::simd::avx2 inside SimdOps.h's AVX2+FMA region. Only where Vec has
// at least two doubles to a register (SSE2, AVX2, NEON). The includer defines
// DSPARK_OSC_ROUNDED (see Oscillator.h) and includes <cstdint>. This file
// includes nothing, and its kernels are plain functions (no lambdas: the
// region's target applies to functions).

#if defined(DSPARK_SIMD_SSE2) || defined(DSPARK_SIMD_NEON)

/// The PolyBLEP residual of every lane's phase x (`inc` the increment,
/// `top` = 1 - inc): what Oscillator's polyBlep() returns for each,
/// operation for operation, with the branch taken by a selection (where one
/// side is zero, by a mask: a variable blend costs three operations on some
/// x86 cores, a mask one). One
/// division a lane: (x - c) / inc, c 0 just after the discontinuity and
/// `top` just before it (1 on Apple's cores), the same quotient the
/// per-sample formula takes in either case (before it, the place of the
/// sample after the edge, whose square is the residual; on Apple's cores the
/// sample's own place). Each square is rounded on its own (a compiler
/// fuses a vector product with the sum after it as readily as a scalar one),
/// or fused with the sum after it where the per-sample formula fuses it
/// (Clang on Apple's cores, see Oscillator.h).
inline Vec<double, kVecWidth<double>>::V plainBlepOf(Vec<double, kVecWidth<double>>::V x, Vec<double, kVecWidth<double>>::V inc,
                                                     Vec<double, kVecWidth<double>>::V top) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    const L::V one = L::set1(1.0);
    const L::M before = L::lt(top, x);
#if defined(DSPARK_SIMD_NEON) && defined(DSPARK_OSC_APPLE_KERNELS)
    // Apple's cores (DSPARK_OSC_SHARED_QUOTIENT off): c is 1 just before the
    // discontinuity. Just after: t + t - t * t - 1; just before:
    // t * t + t + t + 1.
    const L::V t = L::div(L::sub(x, L::keep(before, one)), inc);
    const L::V after = vsubq_f64(vfmsq_f64(L::add(t, t), t, t), one);
    const L::V ahead = L::add(L::add(vfmaq_f64(t, t, t), t), one);
#else
    // Just after: t + t - t * t - 1; just before: t * t.
    const L::V t = L::div(L::sub(x, L::keep(before, top)), inc);
    L::V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
    const L::V after = L::sub(L::sub(L::add(t, t), square), one);
    const L::V ahead = square;
#endif
    return L::select(L::lt(x, inc), after, L::keep(before, ahead));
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

#if defined(DSPARK_SIMD_NEON)
/**
 * @brief A register of phases: lane k holds the phase of the grid units
 *        u + k * du, wrapped (du the increment in units; every lane below
 *        two cycles before the wrap).
 *
 * Integer sums and the conversion of a count of units below 2^52 to the
 * double it is, all exact. The lane's multiple of du is put in a register
 * here: read from memory just after it was stored for a new increment (a
 * pitch that moves every block), the register waited for the store.
 */
template <int W = kVecWidth<double>>
inline typename Vec<double, W>::V plainBlepLanes(std::uint64_t u, std::uint64_t du) noexcept
{
    constexpr std::uint64_t kMask = (std::uint64_t(1) << 52) - 1;
    constexpr double kUnit = 1.0 / 4503599627370496.0;
    const uint64x2_t steps = vsetq_lane_u64(du, vdupq_n_u64(0), 1);
    const uint64x2_t x = vandq_u64(vaddq_u64(vdupq_n_u64(u), steps), vdupq_n_u64(kMask));
    return vmulq_f64(vcvtq_f64_u64(x), vdupq_n_f64(kUnit));
}
#else
/**
 * @brief A register of phases: lane k holds the phase of the grid units
 *        u + steps[k], wrapped (steps: multiples of the increment in units,
 *        kept by the caller; every lane below two cycles before the wrap).
 *
 * Integer sums and the conversion of a count of units below 2^52 to the
 * double it is, all exact: the units under the exponent of 2^52 make that
 * double plus 2^52, which one subtraction takes away. The steps are read as
 * a register from where the caller keeps them: written lane by lane here, a
 * register read back from the stack waited for the writes (and formed from
 * the increment by masks and a shift, a block of 16 cost 3 to 6 % more with
 * MSVC).
 */
template <int W = kVecWidth<double>>
inline typename Vec<double, W>::V plainBlepLanes(std::uint64_t u, const std::uint64_t* steps) noexcept
{
    constexpr std::uint64_t kMask = (std::uint64_t(1) << 52) - 1;
    constexpr double kUnit = 1.0 / 4503599627370496.0;
    constexpr long long kTwoTo52Bits = 0x4330000000000000LL;
  #if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
    // Only where the AVX2 types are declared: a type in a template is
    // looked up even where `if constexpr` leaves its branch out.
    if constexpr (W == 4)
    {
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(steps));
        const __m256i x = _mm256_and_si256(_mm256_add_epi64(_mm256_set1_epi64x(static_cast<long long>(u)), s),
                                           _mm256_set1_epi64x(static_cast<long long>(kMask)));
        const __m256d d = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(x, _mm256_set1_epi64x(kTwoTo52Bits))),
                                        _mm256_set1_pd(4503599627370496.0));
        return _mm256_mul_pd(d, _mm256_set1_pd(kUnit));
    }
    else
  #endif
    {
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(steps));
        const __m128i x = _mm_and_si128(_mm_add_epi64(_mm_set1_epi64x(static_cast<long long>(u)), s),
                                        _mm_set1_epi64x(static_cast<long long>(kMask)));
        const __m128d d = _mm_sub_pd(_mm_castsi128_pd(_mm_or_si128(x, _mm_set1_epi64x(kTwoTo52Bits))),
                                     _mm_set1_pd(4503599627370496.0));
        return _mm_mul_pd(d, _mm_set1_pd(kUnit));
    }
}
#endif

/**
 * @brief One register of a PolyBLEP waveform at the phases `q`: Kind 0 the
 *        saw, 1 the pulse of the edge `edge` (its width) less `off`, 2 the
 *        same pulse when its two edges lie at least two increments apart.
 *
 * The waveform is Oscillator's per-sample formula on every lane (see
 * plainBlepOf()), bit for bit. Kind 2 takes one division a lane: a lane is
 * near one edge at most, so only that edge's residual can be other than
 * zero, and the formula's sum with the other one's zero is the same sum
 * without it (the falling edge's is subtracted, which adding it with its
 * sign flipped equals: a zero so flipped added to the level of 1 or -1 gives
 * the level too). The wrap of the falling edge's phase subtracts 1 or 0,
 * which is the same sum.
 */
template <int Kind>
inline Vec<double, kVecWidth<double>>::V plainBlepValue(Vec<double, kVecWidth<double>>::V q, Vec<double, kVecWidth<double>>::V inc,
                                                        [[maybe_unused]] Vec<double, kVecWidth<double>>::V edge,
                                                        [[maybe_unused]] Vec<double, kVecWidth<double>>::V off) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0);
    const V top = L::sub(one, inc);
    if constexpr (Kind == 0)
    {
        return L::sub(L::sub(L::mul(L::set1(2.0), q), one), plainBlepOf(q, inc, top));
    }
    else
    {
        const V level = L::select(L::lt(q, edge), one, L::set1(-1.0));
        V half = L::add(q, L::sub(one, edge));
        half = L::sub(half, L::keepNot(L::lt(half, one), one));
        if constexpr (Kind == 1)
        {
            const V raw = L::add(level, plainBlepOf(q, inc, top));
            return L::sub(L::sub(raw, plainBlepOf(half, inc, top)), off);
        }
        else
        {
            const auto nearWrap = L::either(L::lt(q, inc), L::lt(top, q));
            const V b = plainBlepOf(L::select(nearWrap, q, half), inc, top);
            return L::sub(L::add(level, L::negateUnless(nearWrap, b)), off);
        }
    }
}

/**
 * @brief n samples of plainBlepValue() from the grid units `u` on, by `du`
 *        units a sample (`steps` its multiples 0 .. 7, `inc` its phase, at
 *        most 0.5), each what getNextSample() returns for it, bit for bit.
 *
 * Lane k of a register holds the phase k samples on, and a register moves on
 * by the samples of two at once: every sum is exact on the grid and below 2,
 * so every lane holds the phase the per-sample recursion reaches. Two
 * registers a turn, each moving on by both: the phases' chain of sums and
 * selections is half as long. A register wraps by a selection, and with MSVC
 * by subtracting 1 or 0 (the same sum): there the kernels ran a fifth faster
 * so, while elsewhere the subtraction lengthens the chain and slowed the saw
 * (4 to 5 % on x64, 9 to 11 % on Apple's cores).
 */
template <int Kind, typename Out>
inline void plainBlepKernel(Out* out, int n, std::uint64_t u, std::uint64_t du, const std::uint64_t* steps, double inc,
                            double width, double dc) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    constexpr int kWidth = kVecWidth<double>;
    constexpr std::uint64_t kMask = (std::uint64_t(1) << 52) - 1;
    const V incV = L::set1(inc), edge = L::set1(width), off = L::set1(dc), one = L::set1(1.0);
#if defined(DSPARK_SIMD_NEON)
    (void) steps;
    V p = plainBlepLanes(u, du), r = plainBlepLanes(u + static_cast<std::uint64_t>(kWidth) * du, du);
#else
    V p = plainBlepLanes(u, steps), r = plainBlepLanes(u, steps + kWidth);
#endif
    const V step = L::set1(static_cast<double>(static_cast<std::int64_t>((static_cast<std::uint64_t>(2 * kWidth) * du) & kMask))
                           * (1.0 / 4503599627370496.0));
    alignas(32) double lane[kWidth];
    int i = 0;
    for (; i + 2 * kWidth <= n; i += 2 * kWidth)
    {
        plainBlepStore(out + i, plainBlepValue<Kind>(p, incV, edge, off));
        plainBlepStore(out + i + kWidth, plainBlepValue<Kind>(r, incV, edge, off));
#if defined(_MSC_VER) && !defined(__clang__)
        p = L::add(p, step);
        p = L::sub(p, L::keepNot(L::lt(p, one), one));
        r = L::add(r, step);
        r = L::sub(r, L::keepNot(L::lt(r, one), one));
#else
        p = L::add(p, step);
        p = L::select(L::lt(p, one), p, L::sub(p, one));
        r = L::add(r, step);
        r = L::select(L::lt(r, one), r, L::sub(r, one));
#endif
    }
    if (i + kWidth <= n)
    {
        plainBlepStore(out + i, plainBlepValue<Kind>(p, incV, edge, off));
        i += kWidth;
        p = r;
    }
    if (i < n)
    {
        L::store(lane, plainBlepValue<Kind>(p, incV, edge, off));
        for (int k = 0; i + k < n; ++k)
            out[i + k] = static_cast<Out>(lane[k]);
    }
}

/// The units of the phase grid that Oscillator's setFrequency() makes of the
/// frequency `v` where it lies in [0, the Nyquist frequency] and its product
/// with `scale` (the reciprocal of the sample rate times 2^52, the exact
/// product of the two) is at most 2^51, half a cycle: the product, plus one
/// half, truncated. The per-sample formula's steps on the same values (its
/// product times a power of two is this one exactly, its clamps change
/// nothing there, and every step after the product is exact or the same
/// rounding), so the units it reaches, bit for bit. The product is rounded
/// on its own, as the per-sample formula rounds it.
template <typename F>
inline std::uint64_t movingUnitOf(F v, double scale) noexcept
{
    double y = static_cast<double>(v) * scale;
    DSPARK_OSC_ROUNDED(y);
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(y + 0.5));
}

/**
 * @brief Whether the frequencies f[0 .. n) (n at least one) hold no NaN, and
 *        the least (`lo`) and the largest (`hi`) of them.
 */
template <typename F>
inline bool movingScan(const F* f, int n, F& lo, F& hi) noexcept
{
    constexpr int kLanes = 16 / static_cast<int>(sizeof(F));
    F least = f[0], most = f[0];
    bool clean = true;
    int i = 0;
    if (n >= kLanes)
    {
        alignas(16) F low[kLanes];
        alignas(16) F high[kLanes];
        alignas(16) std::uint64_t seen[2];
#if defined(DSPARK_SIMD_NEON)
        if constexpr (std::is_same_v<F, float>)
        {
            float32x4_t mn = vld1q_f32(f), mx = mn;
            uint32x4_t ok = vceqq_f32(mn, mn);
            for (i = kLanes; i + kLanes <= n; i += kLanes)
            {
                const float32x4_t v = vld1q_f32(f + i);
                ok = vandq_u32(ok, vceqq_f32(v, v));
                mn = vminq_f32(mn, v);
                mx = vmaxq_f32(mx, v);
            }
            vst1q_f32(low, mn);
            vst1q_f32(high, mx);
            vst1q_u64(seen, vreinterpretq_u64_u32(ok));
        }
        else
        {
            float64x2_t mn = vld1q_f64(f), mx = mn;
            uint64x2_t ok = vceqq_f64(mn, mn);
            for (i = kLanes; i + kLanes <= n; i += kLanes)
            {
                const float64x2_t v = vld1q_f64(f + i);
                ok = vandq_u64(ok, vceqq_f64(v, v));
                mn = vminq_f64(mn, v);
                mx = vmaxq_f64(mx, v);
            }
            vst1q_f64(low, mn);
            vst1q_f64(high, mx);
            vst1q_u64(seen, ok);
        }
#else
        if constexpr (std::is_same_v<F, float>)
        {
            __m128 mn = _mm_loadu_ps(f), mx = mn, ok = _mm_cmpord_ps(mn, mn);
            for (i = kLanes; i + kLanes <= n; i += kLanes)
            {
                const __m128 v = _mm_loadu_ps(f + i);
                ok = _mm_and_ps(ok, _mm_cmpord_ps(v, v));
                mn = _mm_min_ps(mn, v);
                mx = _mm_max_ps(mx, v);
            }
            _mm_store_ps(low, mn);
            _mm_store_ps(high, mx);
            _mm_store_si128(reinterpret_cast<__m128i*>(seen), _mm_castps_si128(ok));
        }
        else
        {
            __m128d mn = _mm_loadu_pd(f), mx = mn, ok = _mm_cmpord_pd(mn, mn);
            for (i = kLanes; i + kLanes <= n; i += kLanes)
            {
                const __m128d v = _mm_loadu_pd(f + i);
                ok = _mm_and_pd(ok, _mm_cmpord_pd(v, v));
                mn = _mm_min_pd(mn, v);
                mx = _mm_max_pd(mx, v);
            }
            _mm_store_pd(low, mn);
            _mm_store_pd(high, mx);
            _mm_store_si128(reinterpret_cast<__m128i*>(seen), _mm_castpd_si128(ok));
        }
#endif
        // Every lane of the mask set where no comparison met a NaN.
        clean = (seen[0] & seen[1]) == ~std::uint64_t(0);
        for (int k = 0; k < kLanes; ++k)
        {
            least = (low[k] < least) ? low[k] : least;
            most = (high[k] > most) ? high[k] : most;
        }
    }
    for (; i < n; ++i)
    {
        const F v = f[i];
        clean = clean && v == v;
        least = (v < least) ? v : least;
        most = (v > most) ? v : most;
    }
    lo = least;
    hi = most;
    return clean;
}

/**
 * @brief movingUnitOf() for each frequency f[0 .. n), several at a time, into
 *        du[0 .. n): every frequency in [0, the Nyquist frequency] and its
 *        product with `scale` at most 2^51 (the caller checks the least and
 *        the largest).
 *
 * The sum of one half and the rounded product is truncated by a rounding
 * toward zero (AVX2), by the conversion's own (NEON), and in SSE2, which has
 * neither for 64-bit integers, as the integer nearest to it less one where
 * that one lies above it.
 */
template <int W = kVecWidth<double>, typename F>
inline void movingUnits(const F* f, int n, double scale, std::uint64_t* du) noexcept
{
    int i = 0;
#if defined(DSPARK_SIMD_NEON)
    const float64x2_t s = vdupq_n_f64(scale), half = vdupq_n_f64(0.5);
    if constexpr (std::is_same_v<F, float>)
    {
        for (; i + 4 <= n; i += 4)
        {
            const float32x4_t v = vld1q_f32(f + i);
            float64x2_t y0 = vmulq_f64(vcvt_f64_f32(vget_low_f32(v)), s);
            float64x2_t y1 = vmulq_f64(vcvt_high_f64_f32(v), s);
            DSPARK_OSC_ROUNDED(y0);
            DSPARK_OSC_ROUNDED(y1);
            vst1q_u64(du + i, vcvtq_u64_f64(vaddq_f64(y0, half)));
            vst1q_u64(du + i + 2, vcvtq_u64_f64(vaddq_f64(y1, half)));
        }
    }
    else
    {
        for (; i + 2 <= n; i += 2)
        {
            float64x2_t y = vmulq_f64(vld1q_f64(f + i), s);
            DSPARK_OSC_ROUNDED(y);
            vst1q_u64(du + i, vcvtq_u64_f64(vaddq_f64(y, half)));
        }
    }
#else
    constexpr double kTwoTo52 = 4503599627370496.0;
    constexpr long long kTwoTo52Bits = 0x4330000000000000LL;
  #if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
    if constexpr (W == 4)
    {
        const __m256d s = _mm256_set1_pd(scale), half = _mm256_set1_pd(0.5), magic = _mm256_set1_pd(kTwoTo52);
        const __m256i magicBits = _mm256_set1_epi64x(kTwoTo52Bits);
        for (; i + 4 <= n; i += 4)
        {
            __m256d y;
            if constexpr (std::is_same_v<F, float>)
                y = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(f + i)), s);
            else
                y = _mm256_mul_pd(_mm256_loadu_pd(f + i), s);
            DSPARK_OSC_ROUNDED(y);
            const __m256d t = _mm256_round_pd(_mm256_add_pd(y, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i),
                                _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(t, magic)), magicBits));
        }
    }
    else
  #endif
    {
        const __m128d s = _mm_set1_pd(scale), half = _mm_set1_pd(0.5), magic = _mm_set1_pd(kTwoTo52);
        const __m128i magicBits = _mm_set1_epi64x(kTwoTo52Bits);
        for (; i + 2 <= n; i += 2)
        {
            __m128d y;
            if constexpr (std::is_same_v<F, float>)
                y = _mm_mul_pd(_mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(f + i)))), s);
            else
                y = _mm_mul_pd(_mm_loadu_pd(f + i), s);
            DSPARK_OSC_ROUNDED(y);
            const __m128d z = _mm_add_pd(y, half);
            // z + 2^52 holds z rounded to the nearest integer in its low bits.
            const __m128d rounded = _mm_add_pd(z, magic);
            const __m128d over = _mm_cmpgt_pd(_mm_sub_pd(rounded, magic), z);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(du + i),
                             _mm_add_epi64(_mm_sub_epi64(_mm_castpd_si128(rounded), magicBits), _mm_castpd_si128(over)));
        }
    }
#endif
    for (; i < n; ++i)
        du[i] = movingUnitOf(f[i], scale);
}

/**
 * @brief n samples (a whole number of registers) of plainBlepValue() for a
 *        pitch that moves, from the grid units `u` on: sample k at the units
 *        movingUnitOf() makes of f[k] (see movingUnits()), at the units u
 *        plus those of the samples before it (wrapped). Returns the units
 *        after the n samples.
 *
 * Each register works out its lanes' units as movingUnits() does, their
 * phases from those by a sum of integers across the register (exact) and as
 * plainBlepLanes() does; plainBlepValue() takes the increment as a register,
 * so each lane is the per-sample formula at its own increment, bit for bit.
 */
template <int Kind, int W = kVecWidth<double>, typename Out, typename F>
inline std::uint64_t movingBlepBody(Out* out, int n, std::uint64_t u, const F* f, double scale, double width,
                                    double dc) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    constexpr std::uint64_t kMask = (std::uint64_t(1) << 52) - 1;
    const L::V edge = L::set1(width), off = L::set1(dc);
#if defined(DSPARK_SIMD_NEON)
    const float64x2_t s = vdupq_n_f64(scale), half = vdupq_n_f64(0.5);
    const uint64x2_t mask = vdupq_n_u64(kMask), zero = vdupq_n_u64(0);
    uint64x2_t at = vdupq_n_u64(u);
    for (int i = 0; i < n; i += 2)
    {
        float64x2_t y;
        if constexpr (std::is_same_v<F, float>)
            y = vmulq_f64(vcvt_f64_f32(vld1_f32(f + i)), s);
        else
            y = vmulq_f64(vld1q_f64(f + i), s);
        DSPARK_OSC_ROUNDED(y);
        const uint64x2_t d = vcvtq_u64_f64(vaddq_f64(y, half));
        // The lane before's units added to the second lane: the units of
        // the samples before each.
        const uint64x2_t q = vandq_u64(vaddq_u64(at, vextq_u64(zero, d, 1)), mask);
        plainBlepStore(out + i, plainBlepValue<Kind>(vcvtq_n_f64_u64(q, 52), vcvtq_n_f64_u64(d, 52), edge, off));
        at = vandq_u64(vaddq_u64(at, vaddq_u64(d, vextq_u64(d, d, 1))), mask);
    }
    return vgetq_lane_u64(at, 0);
#else
    constexpr double kTwoTo52 = 4503599627370496.0;
    constexpr double kUnit = 1.0 / kTwoTo52;
    constexpr long long kTwoTo52Bits = 0x4330000000000000LL;
    alignas(32) std::uint64_t held[4];
  #if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
    if constexpr (W == 4)
    {
        const __m256d s = _mm256_set1_pd(scale), half = _mm256_set1_pd(0.5);
        const __m256d unit = _mm256_set1_pd(kUnit), magic = _mm256_set1_pd(kTwoTo52);
        const __m256i magicBits = _mm256_set1_epi64x(kTwoTo52Bits);
        const __m256i mask = _mm256_set1_epi64x(static_cast<long long>(kMask));
        __m256i at = _mm256_set1_epi64x(static_cast<long long>(u));
        for (int i = 0; i < n; i += 4)
        {
            __m256d y;
            if constexpr (std::is_same_v<F, float>)
                y = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(f + i)), s);
            else
                y = _mm256_mul_pd(_mm256_loadu_pd(f + i), s);
            DSPARK_OSC_ROUNDED(y);
            const __m256d t = _mm256_round_pd(_mm256_add_pd(y, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __m256i d = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(t, magic)), magicBits);
            // The sums of the lanes up to each (by one lane, then by two);
            // the lane's own taken away, the sum of the lanes before it.
            const __m256i byOne = _mm256_add_epi64(
                d, _mm256_blend_epi32(_mm256_permute4x64_epi64(d, _MM_SHUFFLE(2, 1, 0, 0)), _mm256_setzero_si256(), 0x03));
            const __m256i upTo = _mm256_add_epi64(byOne, _mm256_permute2x128_si256(byOne, byOne, 0x08));
            const __m256i q = _mm256_and_si256(_mm256_add_epi64(at, _mm256_sub_epi64(upTo, d)), mask);
            const __m256d phase = _mm256_mul_pd(_mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(q, magicBits)), magic), unit);
            plainBlepStore(out + i, plainBlepValue<Kind>(phase, _mm256_mul_pd(t, unit), edge, off));
            at = _mm256_and_si256(_mm256_add_epi64(at, _mm256_permute4x64_epi64(upTo, _MM_SHUFFLE(3, 3, 3, 3))), mask);
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(held), at);
    }
    else
  #endif
    {
        // No rounding instruction in SSE2: as movingUnits().
        const __m128d s = _mm_set1_pd(scale), half = _mm_set1_pd(0.5);
        const __m128d unit = _mm_set1_pd(kUnit), magic = _mm_set1_pd(kTwoTo52), one = _mm_set1_pd(1.0);
        const __m128i magicBits = _mm_set1_epi64x(kTwoTo52Bits);
        const __m128i mask = _mm_set1_epi64x(static_cast<long long>(kMask));
        __m128i at = _mm_set1_epi64x(static_cast<long long>(u));
        for (int i = 0; i < n; i += 2)
        {
            __m128d y;
            if constexpr (std::is_same_v<F, float>)
                y = _mm_mul_pd(_mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(f + i)))), s);
            else
                y = _mm_mul_pd(_mm_loadu_pd(f + i), s);
            DSPARK_OSC_ROUNDED(y);
            const __m128d z = _mm_add_pd(y, half);
            const __m128d rounded = _mm_add_pd(z, magic);
            const __m128d nearest = _mm_sub_pd(rounded, magic);
            const __m128d over = _mm_cmpgt_pd(nearest, z);
            const __m128d t = _mm_sub_pd(nearest, _mm_and_pd(over, one));
            const __m128i d = _mm_add_epi64(_mm_sub_epi64(_mm_castpd_si128(rounded), magicBits), _mm_castpd_si128(over));
            const __m128i q = _mm_and_si128(_mm_add_epi64(at, _mm_slli_si128(d, 8)), mask);
            const __m128d phase = _mm_mul_pd(_mm_sub_pd(_mm_castsi128_pd(_mm_or_si128(q, magicBits)), magic), unit);
            plainBlepStore(out + i, plainBlepValue<Kind>(phase, _mm_mul_pd(t, unit), edge, off));
            at = _mm_and_si128(_mm_add_epi64(at, _mm_add_epi64(d, _mm_shuffle_epi32(d, _MM_SHUFFLE(1, 0, 3, 2)))), mask);
        }
        _mm_store_si128(reinterpret_cast<__m128i*>(held), at);
    }
    return held[0];
#endif
}

/**
 * @brief movingBlepBody() for any n: the samples past the last whole
 *        register from a register of their frequencies padded with the last
 *        one. Returns the units after the n samples.
 */
template <int Kind, typename Out, typename F>
inline std::uint64_t movingBlepKernel(Out* out, int n, std::uint64_t u, const F* f, double scale, double width,
                                      double dc) noexcept
{
    constexpr int kWidth = kVecWidth<double>;
    constexpr std::uint64_t kMask = (std::uint64_t(1) << 52) - 1;
    const int whole = n - n % kWidth;
    if (whole > 0) u = movingBlepBody<Kind>(out, whole, u, f, scale, width, dc);
    if (whole < n)
    {
        alignas(32) F pad[kWidth];
        alignas(32) Out lane[kWidth];
        for (int k = 0; k < kWidth; ++k)
            pad[k] = f[(whole + k < n) ? whole + k : n - 1];
        movingBlepBody<Kind>(lane, kWidth, u, pad, scale, width, dc);
        for (int k = 0; whole + k < n; ++k)
        {
            out[whole + k] = lane[k];
            u = (u + movingUnitOf(pad[k], scale)) & kMask;
        }
    }
    return u;
}

#endif
