// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// PolyBlepKernels.inl - the PolyBLEP saw and pulse (and the triangle's drive)
// written several samples at a time, on the vector abstraction of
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

/// Lane K of a register, as a double in a register: a register stored and
/// read back lane by lane kept a loop over the lanes waiting.
template <int K, int W = kVecWidth<double>>
inline double plainBlepLane(typename Vec<double, W>::V v) noexcept
{
#if defined(DSPARK_SIMD_NEON)
    return vgetq_lane_f64(v, K & 1);
#else
  #if defined(DSPARK_SIMD_AVX) || defined(DSPARK_SIMD_DISPATCH_AVX2)
    if constexpr (W == 4)
    {
        const __m128d half = (K < 2) ? _mm256_castpd256_pd128(v) : _mm256_extractf128_pd(v, 1);
        return (K % 2 == 0) ? _mm_cvtsd_f64(half) : _mm_cvtsd_f64(_mm_unpackhi_pd(half, half));
    }
    else
  #endif
    {
        return (K % 2 == 0) ? _mm_cvtsd_f64(v) : _mm_cvtsd_f64(_mm_unpackhi_pd(v, v));
    }
#endif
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

#endif
