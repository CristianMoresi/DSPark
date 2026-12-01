// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// PolyBlepKernels.inl - the PolyBLEP saw and pulse written several samples at
// a time, on the vector abstraction of detail/SimdVec.inl. Written once and
// included once per instruction set into the namespace of that copy of Vec
// (no include guard on purpose): Oscillator.h includes it into dspark::simd
// and, in x86-64 builds that select kernels at run time, again into
// dspark::simd::avx2 inside SimdOps.h's AVX2+FMA region. Only where Vec has
// at least two doubles to a register (SSE2, AVX2, NEON). The includer defines
// DSPARK_OSC_ROUNDED (see Oscillator.h) and includes <cstdint>. This file
// includes nothing, and its kernels are plain functions (no lambdas: the
// region's target applies to functions).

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
 * @brief A register of phases: lane k holds the phase of the grid units
 *        u + steps[k], wrapped (steps: multiples of the increment in units,
 *        kept by the caller; every lane below two cycles before the wrap).
 *
 * Integer sums and the conversion of a count of units below 2^52 to the
 * double it is, all exact: on x86 the units under the exponent of 2^52 make
 * that double plus 2^52, which one subtraction takes away. The steps are
 * read as a register from where the caller keeps them: written lane by lane
 * here, a register read back from the stack waited for the writes.
 */
template <int W = kVecWidth<double>>
inline typename Vec<double, W>::V plainBlepLanes(std::uint64_t u, const std::uint64_t* steps) noexcept
{
    constexpr std::uint64_t kMask = (std::uint64_t(1) << 52) - 1;
    constexpr double kUnit = 1.0 / 4503599627370496.0;
#if defined(DSPARK_SIMD_NEON)
    const uint64x2_t x = vandq_u64(vaddq_u64(vdupq_n_u64(u), vld1q_u64(steps)), vdupq_n_u64(kMask));
    return vmulq_f64(vcvtq_f64_u64(x), vdupq_n_f64(kUnit));
#else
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
#endif
}

/**
 * @brief One register of a PolyBLEP waveform at the phases `q`: Kind 0 the
 *        saw, 1 the pulse of the edge `edge` (its width) less `off`, 2 the
 *        same pulse when its two edges lie at least two increments apart.
 *
 * The waveform is Oscillator's per-sample formula on every lane (see
 * plainBlepOf()), bit for bit. Kind 2 takes one division a lane: a lane is
 * near one edge at most, so only that edge's residual can be other than
 * zero, and the formula's sum with the other one's zero is the same sum
 * without it (the falling edge's is subtracted, which adding its negation
 * equals).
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
        half = L::select(L::lt(half, one), half, L::sub(half, one));
        if constexpr (Kind == 1)
        {
            const V raw = L::add(level, plainBlepOf(q, inc, top));
            return L::sub(L::sub(raw, plainBlepOf(half, inc, top)), off);
        }
        else
        {
            const auto nearWrap = L::either(L::lt(q, inc), L::lt(top, q));
            const V b = plainBlepOf(L::select(nearWrap, q, half), inc, top);
            return L::sub(L::add(level, L::select(nearWrap, b, L::sub(L::set1(0.0), b))), off);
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
 * selections is half as long.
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
    V p = plainBlepLanes(u, steps), r = plainBlepLanes(u, steps + kWidth);
    const V step = L::set1(static_cast<double>(static_cast<std::int64_t>((static_cast<std::uint64_t>(2 * kWidth) * du) & kMask))
                           * (1.0 / 4503599627370496.0));
    alignas(32) double lane[kWidth];
    int i = 0;
    for (; i + 2 * kWidth <= n; i += 2 * kWidth)
    {
        plainBlepStore(out + i, plainBlepValue<Kind>(p, incV, edge, off));
        plainBlepStore(out + i + kWidth, plainBlepValue<Kind>(r, incV, edge, off));
        p = L::add(p, step);
        p = L::select(L::lt(p, one), p, L::sub(p, one));
        r = L::add(r, step);
        r = L::select(L::lt(r, one), r, L::sub(r, one));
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

#endif
