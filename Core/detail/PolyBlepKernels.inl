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
// DSPARK_OSC_ROUNDED (see Oscillator.h), declares
// dspark::detail::MovingBlepSetup and includes <bit>, <cstdint> and
// <type_traits>. This file includes nothing, and its kernels are plain
// functions (no lambdas: the region's target applies to functions).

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

/// plainBlepOf() of a pitch that moves, Oscillator's polyBlepStep() on every
/// lane: a lane past the edge (x below `in`, the increment of the step into
/// it, which took the phase over the edge) takes its residual from that
/// step's quotient x / in, the quotient the lane before the edge took; a
/// lane before it from its own (`inc`, `top` = 1 - inc). `in` is zero where
/// the step into the lane has no residuals (below the least increment).
/// With `in` equal to `inc`, plainBlepOf() bit for bit.
inline Vec<double, kVecWidth<double>>::V plainBlepStepOf(Vec<double, kVecWidth<double>>::V x, Vec<double, kVecWidth<double>>::V inc,
                                                         Vec<double, kVecWidth<double>>::V top,
                                                         Vec<double, kVecWidth<double>>::V in) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    const L::V one = L::set1(1.0);
    const L::M before = L::lt(top, x);
    const L::M past = L::lt(x, in);
    const L::V den = L::select(past, in, inc);
#if defined(DSPARK_SIMD_NEON) && defined(DSPARK_OSC_APPLE_KERNELS)
    const L::V t = L::div(L::sub(x, L::keep(before, one)), den);
    const L::V after = vsubq_f64(vfmsq_f64(L::add(t, t), t, t), one);
    const L::V ahead = L::add(L::add(vfmaq_f64(t, t, t), t), one);
#else
    const L::V t = L::div(L::sub(x, L::keep(before, top)), den);
    L::V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
    const L::V after = L::sub(L::sub(L::add(t, t), square), one);
    const L::V ahead = square;
#endif
    return L::select(past, after, L::keep(before, ahead));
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

#if defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
// Between separated edges, at most one window contributes. Clamp
// a negative departure to zero and keep the sign of the edge separate.
inline Vec<double, kVecWidth<double>>::V separateLevel(Vec<double, kVecWidth<double>>::V q,
                                                      Vec<double, kVecWidth<double>>::V edge,
                                                      Vec<double, kVecWidth<double>>::V inc,
                                                      Vec<double, kVecWidth<double>>::V level) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0), zero = L::set1(0.0);
    const auto high = L::lt(q, edge);
    const V left = L::keepNot(high, edge);
    const V right = L::select(high, edge, one);
    const V x = L::sub(q, left);
    const V y = L::sub(L::add(q, inc), right);
    const auto past = L::lt(x, inc);
    const V t = L::div(L::select(past, x, L::maxNum(y, zero)), inc);
    V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
    const V r = L::sub(L::sub(L::keep(past, L::add(t, t)), square), L::keep(past, one));
    return L::madd(level, r, level);
}

#endif
#if defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
// Between separated edges, at most one window contributes. Clamp
// a negative departure to zero and keep the sign of the edge separate.
inline Vec<double, kVecWidth<double>>::V pulseBetween(Vec<double, kVecWidth<double>>::V q,
                                                      Vec<double, kVecWidth<double>>::V edge,
                                                      Vec<double, kVecWidth<double>>::V inc,
                                                      Vec<double, kVecWidth<double>>::V in) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0), zero = L::set1(0.0);
    const auto high = L::lt(q, edge);
    const V left = L::keepNot(high, edge);
    const V right = L::select(high, edge, one);
    const V x = L::sub(q, left);
    const V y = L::sub(L::add(q, inc), right);
    const auto past = L::lt(x, in);
    const V den = L::select(past, in, inc);
    const V t = L::div(L::select(past, x, L::maxNum(y, zero)), den);
    V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
    const V r = L::sub(L::sub(L::keep(past, L::add(t, t)), square), L::keep(past, one));
    return L::negateUnless(high, r);
}
#else
// The pulse interval containing q has a left and a right endpoint.
// This path is used only when the two steps cannot reach both ends.
// Test the arrival against the left end and departure against the right.
inline Vec<double, kVecWidth<double>>::V pulseBetween(Vec<double, kVecWidth<double>>::V q,
                                                      Vec<double, kVecWidth<double>>::V edge,
                                                      Vec<double, kVecWidth<double>>::V inc,
                                                      Vec<double, kVecWidth<double>>::V in) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0);
    const auto high = L::lt(q, edge);
    const V left = L::keepNot(high, edge);
    const V right = L::select(high, edge, one);
    const V next = L::add(q, inc);
    const auto past = L::lt(L::sub(q, in), left);
    const auto before = L::lt(right, next);
    const V den = L::select(past, in, inc);
#if defined(DSPARK_SIMD_NEON) && defined(DSPARK_OSC_APPLE_KERNELS)
    const V t = L::div(L::sub(q, L::select(past, left, right)), den);
    const V after = vsubq_f64(vfmsq_f64(L::add(t, t), t, t), one);
    const V ahead = L::add(L::add(vfmaq_f64(t, t, t), t), one);
#else
    const V num = L::sub(L::select(past, q, next), L::select(past, left, right));
    const V t = L::div(num, den);
    V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
    const V after = L::sub(L::sub(L::add(t, t), square), one);
    const V ahead = square;
#endif
    const V r = L::sub(L::keep(past, after), L::keep(before, ahead));
    return L::negateUnless(high, r);
}
#endif

#if defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
// The last phase before the wrap and the current phase are exact on
// the grid. Subtract the width only after selecting the interval.
template <bool Held>
inline Vec<double, kVecWidth<double>>::V spanFall(Vec<double, kVecWidth<double>>::V q,
                                                   Vec<double, kVecWidth<double>>::V edge,
                                                   Vec<double, kVecWidth<double>>::V inc,
                                                   Vec<double, kVecWidth<double>>::V in) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0);
    const V at = L::add(q, L::keep(L::lt(q, edge), one));
    const V top = L::sub(one, inc);
    const auto before = L::lt(edge, L::sub(at, top));
    const V distance = L::sub(L::sub(at, L::keep(before, top)), edge);
    if constexpr (Held)
    {
        // A lane outside both intervals has distance at least inc.
        // Its value at the end of the incoming polynomial is zero.
        const V t = _mm256_min_pd(one, L::div(distance, inc));
        V square = L::mul(t, t);
        DSPARK_OSC_ROUNDED(square);
        const V after = L::sub(L::sub(L::add(t, t), square), one);
        return L::select(before, square, after);
    }
    else
    {
        const auto past = L::lt(L::sub(at, edge), in);
        const V t = L::div(distance, L::select(past, in, inc));
        V square = L::mul(t, t);
        DSPARK_OSC_ROUNDED(square);
        const V after = L::sub(L::sub(L::add(t, t), square), one);
        return L::select(past, after, L::keep(before, square));
    }
}
#endif

// Both the phase and the next step are multiples of 2^-52. Keep
// the phase in [0,2) until the last subtraction so that a width
// between grid points cannot move the edge across a sample.
template <bool Fall>
inline Vec<double, kVecWidth<double>>::V windowPulse(Vec<double, kVecWidth<double>>::V q,
                                                      Vec<double, kVecWidth<double>>::V edge,
                                                      Vec<double, kVecWidth<double>>::V inc,
                                                      Vec<double, kVecWidth<double>>::V in) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0), zero = L::set1(0.0);
    const V top = L::sub(one, inc);
    const V at = Fall ? L::add(q, L::keep(L::lt(q, edge), one)) : q;
    const V x = Fall ? L::sub(at, edge) : at;
    const auto past = L::lt(x, in);
#if defined(DSPARK_OSC_PULSE_MASK_STEP)
    const V next = L::sub(at, L::keepNot(past, top));
    const V y = Fall ? L::sub(next, edge) : next;
    const V den = L::select(past, in, inc);
    const V t = L::div(L::maxNum(zero, y), den);
#else
    const V next = L::sub(at, top);
    const V y = Fall ? L::sub(next, edge) : next;
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
    const V den = L::select(past, in, inc);
    const V t = L::div(L::select(past, x, L::maxNum(zero, y)), den);
#else
    const V den = L::select(past, in, inc);
    const V t = L::div(L::maxNum(zero, L::select(past, x, y)), den);
#endif
#endif
    V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
#if defined(DSPARK_OSC_PULSE_CLANG_AVX2)
    // Multiplication by two is exact before the subtraction.
    const V after = L::sub(L::msub(t, L::set1(2.0), square), one);
    return L::select(past, after, square);
#else
    const V after = L::sub(L::sub(L::add(t, t), square), one);
    return L::select(past, after, square);
#endif
}
#endif
#if !defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)

// The first grid point on or after the fall is at g. Keep its
// small distance from the edge separate until the side is known.
// The fraction is in [0, 2^-52), so comparisons on the grid decide
// the two windows. Equality at the upper end may add an exact zero.
inline Vec<double, kVecWidth<double>>::V fallingResidualOf(Vec<double, kVecWidth<double>>::V q,
                                                         Vec<double, kVecWidth<double>>::V edge,
                                                         Vec<double, kVecWidth<double>>::V inc,
                                                         Vec<double, kVecWidth<double>>::V in) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0), zero = L::set1(0.0);
    const V nearest = L::sub(L::add(one, edge), one);
    const V g = L::add(nearest, L::keep(L::lt(nearest, edge), L::set1(0x1p-52)));
    const V shift = L::select(L::lt(q, edge), L::sub(one, g), L::sub(zero, g));
    const V top = L::sub(one, inc);
    const V h = L::add(q, shift);
    const V fraction = L::sub(g, edge);
    const auto past = L::lt(h, in);
    const auto before = L::le(top, h);
    const V den = L::select(past, in, inc);
#if defined(DSPARK_SIMD_NEON) && defined(DSPARK_OSC_APPLE_KERNELS)
    const V d = L::add(L::sub(h, L::keep(before, one)), fraction);
    const V t = L::div(d, den);
    const V after = vsubq_f64(vfmsq_f64(L::add(t, t), t, t), one);
    const V ahead = L::add(L::add(vfmaq_f64(t, t, t), t), one);
#else
    const V t = L::div(L::add(L::sub(h, L::keep(before, top)), fraction), den);
    V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
    const V after = L::sub(L::sub(L::add(t, t), square), one);
    const V ahead = square;
#endif
    return L::select(past, after, L::keep(before, ahead));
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
template <int Kind, typename Out>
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
        if constexpr (std::is_same_v<Out, double>)
        {
            if constexpr (Kind == 2)
            {
#if defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
                return L::sub(separateLevel(q, edge, inc, level), off);
#else
                return L::sub(L::add(level, pulseBetween(q, edge, inc, inc)), off);
#endif
            }
            else
            {
#if defined(DSPARK_OSC_PULSE_CLANG_AVX2)
                if constexpr (Kind == 4)
                {
                    // A step ending or starting exactly on a boundary contributes
                    // zero on its outer side. Compare unshifted grid points.
                    const auto low = L::lt(edge, L::set1(0.5));
                    const V left = L::keep(low, edge);
                    const V right = L::select(low, one, edge);
                    const auto active = L::either(L::lt(L::sub(q, inc), left), L::lt(right, L::add(q, inc)));
                    if (!L::any(active)) return L::sub(level, off);
                }
#endif
#if defined(DSPARK_OSC_PULSE_HOLD_RISE)
                const V raw = L::add(level, windowPulse<false>(q, edge, inc, inc));
#else
                const V raw = L::add(level, plainBlepOf(q, inc, top));
#endif
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
                return L::sub(L::sub(raw, spanFall<true>(q, edge, inc, inc)), off);
#elif defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
                return L::sub(L::sub(raw, windowPulse<true>(q, edge, inc, inc)), off);
#else
                return L::sub(L::sub(raw, fallingResidualOf(q, edge, inc, inc)), off);
#endif
            }
        }
        else
        {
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
}

/// plainBlepValue() of a pitch that moves (Oscillator's stepValue()): the
/// residuals by plainBlepStepOf(), `in` the increment of the step into each
/// lane. Kind 2 needs the edges two increments apart at the lane's own
/// increment and at `in` alike.
template <int Kind, typename Out>
inline Vec<double, kVecWidth<double>>::V plainBlepStepValue(Vec<double, kVecWidth<double>>::V q, Vec<double, kVecWidth<double>>::V inc,
                                                            Vec<double, kVecWidth<double>>::V in,
                                                            [[maybe_unused]] Vec<double, kVecWidth<double>>::V edge,
                                                            [[maybe_unused]] Vec<double, kVecWidth<double>>::V off) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0);
    const V top = L::sub(one, inc);
    if constexpr (Kind == 0)
    {
        return L::sub(L::sub(L::mul(L::set1(2.0), q), one), plainBlepStepOf(q, inc, top, in));
    }
    else
    {
        const V level = L::select(L::lt(q, edge), one, L::set1(-1.0));
        if constexpr (std::is_same_v<Out, double>)
        {
            if constexpr (Kind == 2)
            {
                return L::sub(L::add(level, pulseBetween(q, edge, inc, in)), off);
            }
            else
            {
#if defined(DSPARK_OSC_PULSE_HOLD_RISE) || defined(DSPARK_OSC_PULSE_CLANG_AVX2)
                const V raw = L::add(level, windowPulse<false>(q, edge, inc, in));
#else
                const V raw = L::add(level, plainBlepStepOf(q, inc, top, in));
#endif
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
                return L::sub(L::sub(raw, spanFall<false>(q, edge, inc, in)), off);
#elif defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
                return L::sub(L::sub(raw, windowPulse<true>(q, edge, inc, in)), off);
#else
                return L::sub(L::sub(raw, fallingResidualOf(q, edge, inc, in)), off);
#endif
            }
        }
        else
        {
            V half = L::add(q, L::sub(one, edge));
            half = L::sub(half, L::keepNot(L::lt(half, one), one));
            if constexpr (Kind == 1)
            {
                const V raw = L::add(level, plainBlepStepOf(q, inc, top, in));
                return L::sub(L::sub(raw, plainBlepStepOf(half, inc, top, in)), off);
            }
            else
            {
                const auto nearWrap = L::either(L::lt(q, in), L::lt(top, q));
                const V b = plainBlepStepOf(L::select(nearWrap, q, half), inc, top, in);
                return L::sub(L::add(level, L::negateUnless(nearWrap, b)), off);
            }
        }
    }
}

#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
// Shift the counter to wrap at a full turn, then put the 52 bits
// of phase under the exponent of 1. The subtraction is exact.
inline __m256d pulsePhase(__m256i count) noexcept
{
    const __m256i phase = _mm256_srli_epi64(count, 12);
    const __m256i bits = _mm256_or_si256(phase, _mm256_set1_epi64x(0x3ff0000000000000LL));
    return _mm256_sub_pd(_mm256_castsi256_pd(bits), _mm256_set1_pd(1.0));
}

// Evaluate a held pulse directly from the counter. Each step is
// an integer multiple of 2^-52. Keep that grid up to the last sum.
inline __m256d countedLevel(__m256i count, __m256d edge, __m256d inc, __m256d off) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    using V = L::V;
    const V one = L::set1(1.0), top = L::sub(one, inc);
    const V q = pulsePhase(count);
    const V nearest = L::sub(L::add(one, edge), one);
    const V grid = L::add(nearest, L::keep(L::lt(nearest, edge), L::set1(0x1p-52)));
    const auto high = L::lt(q, edge);
    const V at = L::add(q, L::keep(high, one));
    const auto before = L::le(L::add(grid, top), at);
    const V distance = L::sub(L::sub(at, L::keep(before, top)), edge);
    const auto upcoming = L::lt(top, q);
    const V reach = L::sub(q, L::keep(upcoming, top));
    const V a = _mm256_min_pd(one, L::div(reach, inc));
    V power = L::mul(a, a);
    DSPARK_OSC_ROUNDED(power);
    const V rise = L::select(upcoming, power, L::sub(L::sub(L::add(a, a), power), one));
    const V t = _mm256_min_pd(one, L::div(distance, inc));
    V square = L::mul(t, t);
    DSPARK_OSC_ROUNDED(square);
    const V fall = L::select(before, square, L::sub(L::sub(L::add(t, t), square), one));
    const V raw = L::add(L::select(high, one, L::set1(-1.0)), rise);
    return L::sub(L::sub(raw, fall), off);
}
#endif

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
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
    if constexpr (Kind == 1 && std::is_same_v<Out, double>)
    {
        const __m256i base = _mm256_set1_epi64x(static_cast<long long>(u));
        const __m256i delta = _mm256_set1_epi64x(static_cast<long long>(du << 15));
        const __m256i offsets = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(steps));
        __m256i first = _mm256_add_epi64(base, offsets);
        first = _mm256_slli_epi64(first, 12);
        const __m256i upper = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(steps + 4));
        __m256i second = _mm256_add_epi64(base, upper);
        second = _mm256_slli_epi64(second, 12);
        int index = 0;
        for (; index + 8 <= n; index += 8)
        {
            plainBlepStore(out + index, countedLevel(first, edge, incV, off));
            plainBlepStore(out + index + 4, countedLevel(second, edge, incV, off));
            first = _mm256_add_epi64(first, delta);
            second = _mm256_add_epi64(second, delta);
        }
        if (index + 4 <= n)
        {
            plainBlepStore(out + index, countedLevel(first, edge, incV, off));
            index += 4;
            first = second;
        }
        if (index < n)
        {
            alignas(32) double last[4];
            plainBlepStore(last, countedLevel(first, edge, incV, off));
            for (int j = 0; index + j < n; ++j)
                out[index + j] = last[j];
        }
        return;
    }
#endif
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
        plainBlepStore(out + i, plainBlepValue<Kind, Out>(p, incV, edge, off));
        plainBlepStore(out + i + kWidth, plainBlepValue<Kind, Out>(r, incV, edge, off));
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
        plainBlepStore(out + i, plainBlepValue<Kind, Out>(p, incV, edge, off));
        i += kWidth;
        p = r;
    }
    if (i < n)
    {
        L::store(lane, plainBlepValue<Kind, Out>(p, incV, edge, off));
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

/// movingUnitOf() where the frequency `v` lies in range, and some value
/// without undefined behaviour where it does not (NaN, a negative frequency,
/// one far out of range): the caller takes the units only where every
/// frequency lies in range.
template <typename F>
inline std::uint64_t movingUnitAny(F v, double scale) noexcept
{
    double y = static_cast<double>(v) * scale;
    DSPARK_OSC_ROUNDED(y);
    const double z = y + 0.5;
    return (z >= 0.0 && z < 4503599627370496.0) ? static_cast<std::uint64_t>(static_cast<std::int64_t>(z)) : 0;
}

#if !defined(DSPARK_SIMD_NEON)
/// The least and the largest of a register's lanes.
inline float movingLeastOf(__m128 v) noexcept
{
    v = _mm_min_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_min_ss(v, _mm_shuffle_ps(v, v, 1)));
}
inline float movingMostOf(__m128 v) noexcept
{
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v, v, 1)));
}
inline double movingLeastOf(__m128d v) noexcept { return _mm_cvtsd_f64(_mm_min_sd(v, _mm_unpackhi_pd(v, v))); }
inline double movingMostOf(__m128d v) noexcept { return _mm_cvtsd_f64(_mm_max_sd(v, _mm_unpackhi_pd(v, v))); }

/// movingUnitAny() of a register of two products y (already rounded) in
/// SSE2, which has no truncation to 64-bit integers: the integer nearest to
/// y + 1/2 less one where that one lies above it.
inline __m128i movingUnitsOf(__m128d y, __m128d half, __m128d magic, __m128i magicBits) noexcept
{
    const __m128d z = _mm_add_pd(y, half);
    // z + 2^52 holds z rounded to the nearest integer in its low bits.
    const __m128d rounded = _mm_add_pd(z, magic);
    const __m128d over = _mm_cmpgt_pd(_mm_sub_pd(rounded, magic), z);
    return _mm_add_epi64(_mm_sub_epi64(_mm_castpd_si128(rounded), magicBits), _mm_castpd_si128(over));
}
#endif

/**
 * @brief movingUnitAny() of each frequency f[0 .. n) (n at least one) into
 *        du[0 .. n), several at a time, and the least (`lo`) and the largest
 *        (`hi`) of the frequencies. False requests the scalar path.
 *        Check the original extrema even when the function succeeds.
 *
 * For accepted frequencies the units are movingUnitOf()'s, bit for bit.
 * AVX2 rounds the sum of one half and the rounded product toward zero,
 * SSE2 uses movingUnitsOf(). NEON rounds the product to the nearest
 * integer with ties up. For a nonnegative product up to half a cycle
 * this agrees except at the double just below 0.5, where adding 0.5
 * rounds to 1 before truncation. On NEON the minimum step of one grid
 * unit is checked here or, under DSPARK_OSC_NEON_LIMITS, by the caller.
 * On NEON the unsigned minimum of the input bits
 * with the bits of the positive limit @p top keeps the conversion in range
 * even on rejected lanes. The sign bit puts a negative value above the
 * limit in this comparison.
 * The least and largest use the original inputs. On x86 they may skip a
 * NaN. An unordered comparison returns all ones (itself a quiet NaN) for a
 * NaN in either operand. Comparing each new register with the last result
 * keeps every lane that saw a NaN without summing pitches that can overflow.
 * Doubles are bounded before scaling. Narrow
 * keeps the AVX2 copy to 128-bit registers, for code MSVC builds without
 * /arch:AVX (see DSPARK_SIMD_AVX2_NARROW); MSVC forces the function into its
 * callers, so that a kernel's own clears the upper halves after it.
 */
template <int W = kVecWidth<double>, bool Narrow = false, typename F>
DSPARK_OSC_MSVC_INLINE bool movingPrepare(const F* f, int n, double scale, std::uint64_t* du,
                                        F& lo, F& hi, F top) noexcept
{
    F least = f[0], most = f[0];
    bool clean = true;
    int i = 0;
#if defined(DSPARK_SIMD_NEON)
    const float64x2_t s = vdupq_n_f64(scale);
    if constexpr (std::is_same_v<F, float>)
    {
        if (n >= 4)
        {
            const uint32x4_t limit = vreinterpretq_u32_f32(vdupq_n_f32(top));
            float32x4_t mn = vld1q_f32(f), mx = mn;
            for (; i + 4 <= n; i += 4)
            {
                const float32x4_t v = vld1q_f32(f + i);
                mn = vminq_f32(mn, v);
                mx = vmaxq_f32(mx, v);
                const float32x4_t t = vreinterpretq_f32_u32(vminq_u32(vreinterpretq_u32_f32(v), limit));
                float64x2_t y0 = vmulq_f64(vcvt_f64_f32(vget_low_f32(t)), s);
                float64x2_t y1 = vmulq_f64(vcvt_high_f64_f32(t), s);
                DSPARK_OSC_ROUNDED(y0);
                DSPARK_OSC_ROUNDED(y1);
                vst1q_u64(du + i, vcvtaq_u64_f64(y0));
                vst1q_u64(du + i + 2, vcvtaq_u64_f64(y1));
            }
            least = vminvq_f32(mn);
            most = vmaxvq_f32(mx);
        }
    }
    else
    {
        if (n >= 2)
        {
            // Cap the high word only. All low words pass unchanged, and
            // the few extra low bits above top cannot double the product.
            const uint32x4_t limit = vreinterpretq_u32_u64(
                vdupq_n_u64(std::bit_cast<std::uint64_t>(top) | 0xffffffffULL));
            float64x2_t mn = vld1q_f64(f), mx = mn;
            for (; i + 2 <= n; i += 2)
            {
                const float64x2_t v = vld1q_f64(f + i);
                mn = vminq_f64(mn, v);
                mx = vmaxq_f64(mx, v);
                const float64x2_t t = vreinterpretq_f64_u32(vminq_u32(vreinterpretq_u32_f64(v), limit));
                float64x2_t y = vmulq_f64(t, s);
                DSPARK_OSC_ROUNDED(y);
                vst1q_u64(du + i, vcvtaq_u64_f64(y));
            }
            least = vminvq_f64(mn);
            most = vmaxvq_f64(mx);
        }
    }
#if !defined(DSPARK_OSC_NEON_LIMITS)
    // top is half the sample rate. The scalar tail adds one half itself.
    clean = static_cast<double>(least) >= static_cast<double>(top) * 0x1p-51 && most <= top;
#endif
#else
    constexpr double kTwoTo52 = 4503599627370496.0;
    constexpr long long kTwoTo52Bits = 0x4330000000000000LL;
  #if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
    // Only where the AVX2 types are declared (see plainBlepLanes()). Narrow:
    // the steps of the SSE2 kernel below, each product's units by a rounding
    // toward zero.
    if constexpr (W == 4 && Narrow)
    {
        const __m128d s = _mm_set1_pd(scale), half = _mm_set1_pd(0.5), magic = _mm_set1_pd(kTwoTo52);
        const __m128i magicBits = _mm_set1_epi64x(kTwoTo52Bits);
        if constexpr (std::is_same_v<F, float>)
        {
            if (n >= 4)
            {
                __m128 mn = _mm_loadu_ps(f), mx = mn, unordered = _mm_setzero_ps();
                for (; i + 4 <= n; i += 4)
                {
                    const __m128 v = _mm_loadu_ps(f + i);
                    mn = _mm_min_ps(mn, v);
                    mx = _mm_max_ps(mx, v);
                    unordered = _mm_cmpunord_ps(unordered, v);
                    __m128d y0 = _mm_mul_pd(_mm_cvtps_pd(v), s);
                    __m128d y1 = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(v, v)), s);
                    DSPARK_OSC_ROUNDED(y0);
                    DSPARK_OSC_ROUNDED(y1);
                    const __m128d t0 = _mm_round_pd(_mm_add_pd(y0, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                    const __m128d t1 = _mm_round_pd(_mm_add_pd(y1, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(du + i),
                                     _mm_sub_epi64(_mm_castpd_si128(_mm_add_pd(t0, magic)), magicBits));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(du + i + 2),
                                     _mm_sub_epi64(_mm_castpd_si128(_mm_add_pd(t1, magic)), magicBits));
                }
                least = movingLeastOf(mn);
                most = movingMostOf(mx);
                clean = _mm_movemask_ps(unordered) == 0;
            }
        }
        else
        {
            if (n >= 2)
            {
                __m128d mn = _mm_loadu_pd(f), mx = mn, unordered = _mm_setzero_pd();
                for (; i + 2 <= n; i += 2)
                {
                    const __m128d v = _mm_loadu_pd(f + i);
                    mn = _mm_min_pd(mn, v);
                    mx = _mm_max_pd(mx, v);
                    unordered = _mm_cmpunord_pd(unordered, v);
                    const __m128d safe = _mm_min_pd(_mm_max_pd(v, _mm_setzero_pd()), _mm_set1_pd(top));
                    __m128d y = _mm_mul_pd(safe, s);
                    DSPARK_OSC_ROUNDED(y);
                    const __m128d t = _mm_round_pd(_mm_add_pd(y, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(du + i),
                                     _mm_sub_epi64(_mm_castpd_si128(_mm_add_pd(t, magic)), magicBits));
                }
                least = movingLeastOf(mn);
                most = movingMostOf(mx);
                clean = _mm_movemask_pd(unordered) == 0;
            }
        }
    }
    else if constexpr (W == 4)
    {
        // The products held by DSPARK_OSC_ROUNDED() have a type that depends
        // on W: Clang checks the size of an asm operand where the template is
        // defined unless its type depends on a parameter, and the copy without
        // AVX refuses a 256-bit one there.
        using Wide = typename Vec<double, W>::V;
        const __m256d s = _mm256_set1_pd(scale), half = _mm256_set1_pd(0.5), magic = _mm256_set1_pd(kTwoTo52);
        const __m256i magicBits = _mm256_set1_epi64x(kTwoTo52Bits);
        if constexpr (std::is_same_v<F, float>)
        {
            if (n >= 8)
            {
                __m256 mn = _mm256_loadu_ps(f), mx = mn, unordered = _mm256_setzero_ps();
                for (; i + 8 <= n; i += 8)
                {
                    const __m256 v = _mm256_loadu_ps(f + i);
                    mn = _mm256_min_ps(mn, v);
                    mx = _mm256_max_ps(mx, v);
                    unordered = _mm256_cmp_ps(unordered, v, _CMP_UNORD_Q);
                    Wide y0 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), s);
                    Wide y1 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), s);
                    DSPARK_OSC_ROUNDED(y0);
                    DSPARK_OSC_ROUNDED(y1);
                    const __m256d t0 = _mm256_round_pd(_mm256_add_pd(y0, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                    const __m256d t1 = _mm256_round_pd(_mm256_add_pd(y1, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i),
                                        _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(t0, magic)), magicBits));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i + 4),
                                        _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(t1, magic)), magicBits));
                }
                least = movingLeastOf(_mm_min_ps(_mm256_castps256_ps128(mn), _mm256_extractf128_ps(mn, 1)));
                most = movingMostOf(_mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1)));
                clean = _mm256_movemask_ps(unordered) == 0;
            }
        }
        else
        {
            if (n >= 4)
            {
                __m256d mn = _mm256_loadu_pd(f), mx = mn, unordered = _mm256_setzero_pd();
                for (; i + 4 <= n; i += 4)
                {
                    const __m256d v = _mm256_loadu_pd(f + i);
                    mn = _mm256_min_pd(mn, v);
                    mx = _mm256_max_pd(mx, v);
                    unordered = _mm256_cmp_pd(unordered, v, _CMP_UNORD_Q);
                    const Wide safe = _mm256_min_pd(_mm256_max_pd(v, _mm256_setzero_pd()), _mm256_set1_pd(top));
                    Wide y = _mm256_mul_pd(safe, s);
                    DSPARK_OSC_ROUNDED(y);
                    const __m256d t = _mm256_round_pd(_mm256_add_pd(y, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i),
                                        _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(t, magic)), magicBits));
                }
                least = movingLeastOf(_mm_min_pd(_mm256_castpd256_pd128(mn), _mm256_extractf128_pd(mn, 1)));
                most = movingMostOf(_mm_max_pd(_mm256_castpd256_pd128(mx), _mm256_extractf128_pd(mx, 1)));
                clean = _mm256_movemask_pd(unordered) == 0;
            }
        }
    }
    else
  #endif
    {
        const __m128d s = _mm_set1_pd(scale), half = _mm_set1_pd(0.5), magic = _mm_set1_pd(kTwoTo52);
        const __m128i magicBits = _mm_set1_epi64x(kTwoTo52Bits);
        if constexpr (std::is_same_v<F, float>)
        {
            if (n >= 4)
            {
                __m128 mn = _mm_loadu_ps(f), mx = mn, unordered = _mm_setzero_ps();
                for (; i + 4 <= n; i += 4)
                {
                    const __m128 v = _mm_loadu_ps(f + i);
                    mn = _mm_min_ps(mn, v);
                    mx = _mm_max_ps(mx, v);
                    unordered = _mm_cmpunord_ps(unordered, v);
                    __m128d y0 = _mm_mul_pd(_mm_cvtps_pd(v), s);
                    __m128d y1 = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(v, v)), s);
                    DSPARK_OSC_ROUNDED(y0);
                    DSPARK_OSC_ROUNDED(y1);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(du + i), movingUnitsOf(y0, half, magic, magicBits));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(du + i + 2), movingUnitsOf(y1, half, magic, magicBits));
                }
                least = movingLeastOf(mn);
                most = movingMostOf(mx);
                clean = _mm_movemask_ps(unordered) == 0;
            }
        }
        else
        {
            if (n >= 2)
            {
                __m128d mn = _mm_loadu_pd(f), mx = mn, unordered = _mm_setzero_pd();
                for (; i + 2 <= n; i += 2)
                {
                    const __m128d v = _mm_loadu_pd(f + i);
                    mn = _mm_min_pd(mn, v);
                    mx = _mm_max_pd(mx, v);
                    unordered = _mm_cmpunord_pd(unordered, v);
                    const __m128d safe = _mm_min_pd(_mm_max_pd(v, _mm_setzero_pd()), _mm_set1_pd(top));
                    __m128d y = _mm_mul_pd(safe, s);
                    DSPARK_OSC_ROUNDED(y);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(du + i), movingUnitsOf(y, half, magic, magicBits));
                }
                least = movingLeastOf(mn);
                most = movingMostOf(mx);
                clean = _mm_movemask_pd(unordered) == 0;
            }
        }
    }
#endif
    for (; i < n; ++i)
    {
        const F v = f[i];
        clean = clean && v == v;
        least = (v < least) ? v : least;
        most = (v > most) ? v : most;
        du[i] = movingUnitAny(dspark::detail::boundedGridInput(v, top), scale);
    }
    lo = least;
    hi = most;
    return clean;
}

#if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
/**
 * @brief movingPrepare()'s units of the frequencies f[0 .. n) (n a whole
 *        number of registers) into du[0 .. n), with the test of the run:
 *        bit 0 where no frequency is NaN, every one is at most the Nyquist
 *        frequency and every product with the scale lies from the least with
 *        residuals to half a cycle, where the units are movingUnitOf()'s;
 *        bit 1 where, besides, every product is at most the one up to which
 *        the pulse's edges lie apart (Kind 1; see MovingBlepSetup::apart).
 *
 * Each register updates the least and largest frequency and the mask of
 * lanes with a NaN as movingPrepare() does. The tests are made once at
 * the end on every lane, with no
 * reduction across lanes. A product rounds a larger frequency to a product
 * that is not smaller, so the least and the largest product of the run are
 * those of its least and its largest frequency. Forced into
 * movingBlepBlock() with every compiler: left a call of its own, it cost a
 * block of 16 samples a call more than movingPrepare() did inlined. Four
 * doubles to a register only (see movingBlepBlock()).
 */
template <int Kind, int W = kVecWidth<double>, typename F>
DSPARK_OSC_MSVC_INLINE DSPARK_OSC_GNU_INLINE int movingUnitsIn(const F* f, int n, const dspark::detail::MovingBlepSetup& s, std::uint64_t* du) noexcept
{
    constexpr double kTwoTo52 = 4503599627370496.0;
    constexpr double kHalfCycle = 2251799813685248.0;
    constexpr long long kTwoTo52Bits = 0x4330000000000000LL;
    constexpr bool kFloat = std::is_same_v<F, float>;
    const F top = static_cast<F>(s.top);
    bool in = true;
    [[maybe_unused]] bool apart = true;
    int i = 0;
    static_assert(W == 4, "movingUnitsIn() takes four doubles to a register");
    if constexpr (W == 4)
    {
        using Wide = typename Vec<double, W>::V;
        const __m256d sc = _mm256_set1_pd(s.scale), half = _mm256_set1_pd(0.5), magic = _mm256_set1_pd(kTwoTo52);
        const __m256i magicBits = _mm256_set1_epi64x(kTwoTo52Bits);
        Wide least, most;
        if constexpr (kFloat)
        {
            __m256 mn = _mm256_set1_ps(f[0]), mx = mn, unordered = _mm256_setzero_ps();
            for (; i + 8 <= n; i += 8)
            {
                const __m256 v = _mm256_loadu_ps(f + i);
                mn = _mm256_min_ps(mn, v);
                mx = _mm256_max_ps(mx, v);
                unordered = _mm256_cmp_ps(unordered, v, _CMP_UNORD_Q);
                Wide y0 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), sc);
                Wide y1 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), sc);
                DSPARK_OSC_ROUNDED(y0);
                DSPARK_OSC_ROUNDED(y1);
                const __m256i d0 = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(_mm256_round_pd(_mm256_add_pd(y0, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), magic)), magicBits);
                const __m256i d1 = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(_mm256_round_pd(_mm256_add_pd(y1, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), magic)), magicBits);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i), d0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i + 4), d1);
            }
            if (i < n)
            {
                // Four left: in both halves of the eight lanes.
                const __m128 v = _mm_loadu_ps(f + i);
                const __m256 both = _mm256_insertf128_ps(_mm256_castps128_ps256(v), v, 1);
                mn = _mm256_min_ps(mn, both);
                mx = _mm256_max_ps(mx, both);
                unordered = _mm256_cmp_ps(unordered, both, _CMP_UNORD_Q);
                Wide y = _mm256_mul_pd(_mm256_cvtps_pd(v), sc);
                DSPARK_OSC_ROUNDED(y);
                const __m256i d = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(_mm256_round_pd(_mm256_add_pd(y, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), magic)), magicBits);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i), d);
            }
            const auto upper = _mm256_cmp_ps(mx, _mm256_set1_ps(top), _CMP_LE_OQ);
            in = _mm256_movemask_ps(_mm256_andnot_ps(unordered, upper)) == 0xFF;
            least = _mm256_min_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(mn)), _mm256_cvtps_pd(_mm256_extractf128_ps(mn, 1)));
            most = _mm256_max_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(mx)), _mm256_cvtps_pd(_mm256_extractf128_ps(mx, 1)));
        }
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
        else if constexpr (Kind == 1)
        {
            // A zero product rejects the whole group. Replace every
            // frequency outside the range by zero before arithmetic.
            // A frequency below top * 2^-36 advances by fewer than
            // 32769 units. A finite scale keeps both bounds normal,
            // so that shift subtracts 36 from the encoded exponent.
            if (!std::isfinite(s.scale)) return 0;
            Wide mn = _mm256_set1_pd(top), mx = _mm256_setzero_pd();
            for (; i < n; i += 4)
            {
                const __m256d v = _mm256_loadu_pd(f + i);
                const __m256i bits = _mm256_castpd_si256(v);
                const __m256i sign = _mm256_castpd_si256(_mm256_set1_pd(-0.0));
                const __m256i last = _mm256_xor_si256(_mm256_castpd_si256(_mm256_set1_pd(top)), sign);
                const __m256i width = _mm256_xor_si256(_mm256_set1_epi64x(36LL << 52), sign);
                const __m256i distance = _mm256_sub_epi64(last, bits);
                const __m256i over = _mm256_cmpgt_epi64(distance, width);
                const Wide safe = _mm256_castsi256_pd(_mm256_andnot_si256(over, bits));
                Wide y = _mm256_mul_pd(safe, sc);
                DSPARK_OSC_ROUNDED(y);
                mn = _mm256_min_pd(mn, safe);
                mx = _mm256_max_pd(mx, safe);
                const Wide whole = _mm256_round_pd(_mm256_add_pd(y, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                const __m256i d = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(whole, magic)), magicBits);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i), d);
            }
            least = mn;
            most = mx;
        }
#endif
        else
        {
            __m256d mn = _mm256_set1_pd(f[0]), mx = mn, unordered = _mm256_setzero_pd();
            for (; i < n; i += 4)
            {
                const __m256d v = _mm256_loadu_pd(f + i);
                mn = _mm256_min_pd(mn, v);
                mx = _mm256_max_pd(mx, v);
                unordered = _mm256_cmp_pd(unordered, v, _CMP_UNORD_Q);
                const Wide safe = _mm256_min_pd(_mm256_max_pd(v, _mm256_setzero_pd()), _mm256_set1_pd(top));
                Wide y = _mm256_mul_pd(safe, sc);
                DSPARK_OSC_ROUNDED(y);
                const __m256i d = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(_mm256_round_pd(_mm256_add_pd(y, half), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), magic)), magicBits);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(du + i), d);
            }
            const auto upper = _mm256_cmp_pd(mx, _mm256_set1_pd(top), _CMP_LE_OQ);
            const auto lower = _mm256_cmp_pd(mn, _mm256_setzero_pd(), _CMP_GE_OQ);
            if (_mm256_movemask_pd(_mm256_andnot_pd(unordered, _mm256_and_pd(upper, lower))) != 0xF)
                return 0;
            least = mn;
            most = mx;
        }
        Wide low = _mm256_mul_pd(least, sc), high = _mm256_mul_pd(most, sc);
        DSPARK_OSC_ROUNDED(low);
        DSPARK_OSC_ROUNDED(high);
        in = in && _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(low, _mm256_set1_pd(s.least), _CMP_GE_OQ),
                                                    _mm256_cmp_pd(high, _mm256_set1_pd(kHalfCycle), _CMP_LE_OQ))) == 0xF;
        if constexpr (Kind != 0)
            apart = _mm256_movemask_pd(_mm256_cmp_pd(high, _mm256_set1_pd(s.apart), _CMP_LE_OQ)) == 0xF;
    }
    if constexpr (Kind != 0) return in ? (apart ? 3 : 1) : 0;
    else return in ? 1 : 0;
}
#endif

/// The lanes movingPhases() marks on x86 (bit i for the sample i) from the
/// bits of n samples whose own step takes the phase over an edge: the sample
/// after each of them too (its step in crossed the edge), and the first
/// sample, at the units u, by its step in (`in`, du[-1]) over the wrap or,
/// for the pulse, over the falling edge at `below` (two units wider on either
/// side, as the lanes' test). The same samples as next < du + lag.
template <int Kind>
inline std::uint64_t movingMarksAfter(std::uint64_t bits, int n, std::uint64_t u, std::uint64_t in,
                                      [[maybe_unused]] std::uint64_t below) noexcept
{
    constexpr std::uint64_t kMask = (std::uint64_t(1) << 52) - 1;
    const std::uint64_t span = (n >= 64) ? ~std::uint64_t(0) : (std::uint64_t(1) << n) - 1;
    std::uint64_t first = static_cast<std::uint64_t>(u < in);
    if constexpr (Kind != 0) first |= static_cast<std::uint64_t>(((u - below + 2) & kMask) < in + 4);
    return bits | ((bits << 1) & span) | first;
}

/**
 * @brief The phases of n samples (a whole number of registers, n at most
 *        64) at the units du from the grid units `u` on, each sample's
 *        wrapped, into q[0 .. n); returns the units after them.
 *
 * With Clear, also each sample clear of every edge into `out` (Kind 0 the
 * saw's ramp, any other the pulse's level less its dc) and, in `edges`, the
 * registers with a sample next to an edge: one whose own step takes the
 * phase over the edge (next < du), or the step into it (the sample after
 * such a one). A change of level marks a single pulse crossing. When a
 * step can cover both edges the wrap also marks a double crossing. The
 * distance test allows a guard of two units on each side. A register
 * marked once too often still gets the same samples from the formula.
 * x86 marks the lanes (bit i for the
 * sample i): a lane's own crossing, then the bits moved up by one for the
 * samples after them, and the first sample's step in (du[-1]) on its own.
 * NEON marks the register (bit i / 2) by next < du + lag, lag the units of
 * the step into each lane: the register's moved up by a lane, the first the
 * last of the register before, carried in a register (a load across two of
 * the stores that wrote du would wait for both).
 *
 * Integer sums across a register, exact; the sum not wrapped runs on from
 * one register to the next and is wrapped where it is read (2^64 is a whole
 * number of cycles). The ramp 2 q 2^-52 - 1 is twice 1 + q 2^-52 (the
 * significand of 1 + x holds the units), less 3: all exact, rounded once to
 * the output's type, as Oscillator's rampOf() rounds it.
 */
template <int Kind, bool Clear, int W = kVecWidth<double>, typename Out>
inline std::uint64_t movingPhases([[maybe_unused]] Out* out, int n, std::uint64_t u, const std::uint64_t* du, std::uint64_t* q,
                                  const dspark::detail::MovingBlepSetup& s, std::uint64_t& edges) noexcept
{
    constexpr std::uint64_t kMask = (std::uint64_t(1) << 52) - 1;
    std::uint64_t bits = 0;
#if defined(DSPARK_SIMD_NEON)
    const uint64x2_t mask = vdupq_n_u64(kMask), zero = vdupq_n_u64(0);
    [[maybe_unused]] const uint64x2_t below = vdupq_n_u64(s.below), two = vdupq_n_u64(2), four = vdupq_n_u64(4);
    [[maybe_unused]] const float64x2_t one = vdupq_n_f64(1.0), high = vdupq_n_f64(s.highOut), low = vdupq_n_f64(s.lowOut);
    uint64x2_t at = vdupq_n_u64(u);
    [[maybe_unused]] uint64x2_t before = vld1q_dup_u64(du - 1);
    for (int i = 0; i < n; i += 2)
    {
        const uint64x2_t d = vld1q_u64(du + i);
        const uint64x2_t upTo = vaddq_u64(d, vextq_u64(zero, d, 1));
        const uint64x2_t end = vaddq_u64(at, upTo);
        const uint64x2_t qv = vandq_u64(vsubq_u64(end, d), mask);
        vst1q_u64(q + i, qv);
        at = vaddq_u64(at, vdupq_laneq_u64(upTo, 1));
        if constexpr (Clear)
        {
            const uint64x2_t next = vandq_u64(end, mask);
            const uint64x2_t reach = vaddq_u64(d, vextq_u64(before, d, 1));
            before = d;
            uint64x2_t beside = vcltq_u64(next, reach);
            float64x2_t v;
            if constexpr (Kind == 0)
            {
                // q 2^-51 exactly, less 1.
                v = vsubq_f64(vcvtq_n_f64_u64(qv, 51), one);
            }
            else
            {
                const uint64x2_t h = vandq_u64(vaddq_u64(vsubq_u64(next, below), two), mask);
                beside = vorrq_u64(beside, vcltq_u64(h, vaddq_u64(reach, four)));
                v = vbslq_f64(vcltq_u64(qv, below), high, low);
            }
            bits |= static_cast<std::uint64_t>(vmaxvq_u32(vreinterpretq_u32_u64(beside)) != 0) << (i >> 1);
            plainBlepStore(out + i, v);
        }
    }
    edges = bits;
    return vgetq_lane_u64(at, 0) & kMask;
#else
    [[maybe_unused]] constexpr long long kOneBits = 0x3FF0000000000000LL;
    alignas(32) std::uint64_t held[4];
  #if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
    if constexpr (W == 4)
    {
        const __m256i mask = _mm256_set1_epi64x(static_cast<long long>(kMask)), zero = _mm256_setzero_si256();
        [[maybe_unused]] const __m256i oneBits = _mm256_set1_epi64x(kOneBits);
        [[maybe_unused]] const __m256i below = _mm256_set1_epi64x(static_cast<long long>(s.below));
        [[maybe_unused]] const __m256i two = _mm256_set1_epi64x(2), four = _mm256_set1_epi64x(4);
        [[maybe_unused]] const __m256d three = _mm256_set1_pd(3.0), high = _mm256_set1_pd(s.highOut);
        [[maybe_unused]] const __m256d low = _mm256_set1_pd(s.lowOut);
        __m256i at = _mm256_set1_epi64x(static_cast<long long>(u));
        for (int i = 0; i < n; i += 4)
        {
            const __m256i d = _mm256_load_si256(reinterpret_cast<const __m256i*>(du + i));
            // The sums of the lanes up to each (by one lane, then by two).
            const __m256i byOne = _mm256_add_epi64(
                d, _mm256_blend_epi32(_mm256_permute4x64_epi64(d, _MM_SHUFFLE(2, 1, 0, 0)), zero, 0x03));
            const __m256i upTo = _mm256_add_epi64(byOne, _mm256_permute2x128_si256(byOne, byOne, 0x08));
            const __m256i end = _mm256_add_epi64(at, upTo);
            const __m256i qv = _mm256_and_si256(_mm256_sub_epi64(end, d), mask);
            _mm256_store_si256(reinterpret_cast<__m256i*>(q + i), qv);
            at = _mm256_add_epi64(at, _mm256_permute4x64_epi64(upTo, _MM_SHUFFLE(3, 3, 3, 3)));
            if constexpr (Clear)
            {
                const __m256i next = _mm256_and_si256(end, mask);
                // Both below 2^53: the signed comparison is the unsigned one.
                __m256i beside = _mm256_cmpgt_epi64(d, next);
                __m256d v;
                if constexpr (Kind == 0)
                {
                    const __m256d x = _mm256_castsi256_pd(_mm256_or_si256(qv, oneBits));
                    v = _mm256_sub_pd(_mm256_add_pd(x, x), three);
                }
#if defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
                else if constexpr (std::is_same_v<Out, double>)
                {
                    const __m256i start = _mm256_cmpgt_epi64(below, qv);
                    if constexpr (Kind == 3)
                        beside = _mm256_xor_si256(start, _mm256_cmpgt_epi64(below, next));
                    else
                    {
                        const __m256i finish = _mm256_cmpgt_epi64(below, next);
                        // A change of level marks a single crossing. Two
                        // crossings also wrap and end on the starting side.
                        const __m256i crossing = _mm256_xor_si256(start, finish);
                        beside = _mm256_or_si256(beside, crossing);
                    }
                    v = _mm256_blendv_pd(low, high, _mm256_castsi256_pd(start));
                }
#endif
                else
                {
                    const __m256i h = _mm256_and_si256(_mm256_add_epi64(_mm256_sub_epi64(next, below), two), mask);
                    beside = _mm256_or_si256(beside, _mm256_cmpgt_epi64(_mm256_add_epi64(d, four), h));
                    v = _mm256_blendv_pd(low, high, _mm256_castsi256_pd(_mm256_cmpgt_epi64(below, qv)));
                }
                bits |= static_cast<std::uint64_t>(_mm256_movemask_pd(_mm256_castsi256_pd(beside))) << i;
                plainBlepStore(out + i, v);
            }
        }
#if defined(DSPARK_OSC_PULSE_VECTOR_WINDOWS)
        if constexpr (Clear && Kind != 0 && std::is_same_v<Out, double>)
        {
            const auto in = du[-1];
            const auto span = n == 64 ? ~std::uint64_t(0) : (std::uint64_t(1) << n) - 1;
            const auto first = static_cast<std::uint64_t>(u < in) | static_cast<std::uint64_t>(((u - s.below) & kMask) < in);
            edges = bits | ((bits << 1) & span) | first;
        }
        else if constexpr (Clear) edges = movingMarksAfter<Kind>(bits, n, u, du[-1], s.below);
#else
        if constexpr (Clear) edges = movingMarksAfter<Kind>(bits, n, u, du[-1], s.below);
#endif
        else edges = 0;
#if defined(__x86_64__) || defined(_M_X64)
        (void) held;
        return static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm256_castsi256_si128(at))) & kMask;
#else
        _mm256_store_si256(reinterpret_cast<__m256i*>(held), at);
        return held[0] & kMask;
#endif
    }
    else
  #endif
    {
        const __m128i mask = _mm_set1_epi64x(static_cast<long long>(kMask));
        [[maybe_unused]] const __m128i oneBits = _mm_set1_epi64x(kOneBits);
        [[maybe_unused]] const __m128i below = _mm_set1_epi64x(static_cast<long long>(s.below));
        [[maybe_unused]] const __m128i two = _mm_set1_epi64x(2), four = _mm_set1_epi64x(4);
        [[maybe_unused]] const __m128d three = _mm_set1_pd(3.0), high = _mm_set1_pd(s.highOut);
        [[maybe_unused]] const __m128d low = _mm_set1_pd(s.lowOut);
        __m128i at = _mm_set1_epi64x(static_cast<long long>(u));
        for (int i = 0; i < n; i += 2)
        {
            const __m128i d = _mm_load_si128(reinterpret_cast<const __m128i*>(du + i));
            const __m128i upTo = _mm_add_epi64(d, _mm_slli_si128(d, 8));
            const __m128i end = _mm_add_epi64(at, upTo);
            const __m128i qv = _mm_and_si128(_mm_sub_epi64(end, d), mask);
            _mm_store_si128(reinterpret_cast<__m128i*>(q + i), qv);
            at = _mm_add_epi64(at, _mm_shuffle_epi32(upTo, _MM_SHUFFLE(3, 2, 3, 2)));
            if constexpr (Clear)
            {
                const __m128i next = _mm_and_si128(end, mask);
                // No 64-bit comparison in SSE2: the sign of the difference
                // (both terms below 2^53).
                __m128i beside = _mm_sub_epi64(next, d);
                __m128d v;
                if constexpr (Kind == 0)
                {
                    const __m128d x = _mm_castsi128_pd(_mm_or_si128(qv, oneBits));
                    v = _mm_sub_pd(_mm_add_pd(x, x), three);
                }
                else
                {
                    const __m128i h = _mm_and_si128(_mm_add_epi64(_mm_sub_epi64(next, below), two), mask);
                    beside = _mm_or_si128(beside, _mm_sub_epi64(h, _mm_add_epi64(d, four)));
                    // Every bit of a lane the sign of q - below.
                    const __m128d under = _mm_castsi128_pd(
                        _mm_shuffle_epi32(_mm_srai_epi32(_mm_sub_epi64(qv, below), 31), _MM_SHUFFLE(3, 3, 1, 1)));
                    v = _mm_or_pd(_mm_and_pd(under, high), _mm_andnot_pd(under, low));
                }
                bits |= static_cast<std::uint64_t>(_mm_movemask_pd(_mm_castsi128_pd(beside))) << i;
                plainBlepStore(out + i, v);
            }
        }
        if constexpr (Clear) edges = movingMarksAfter<Kind>(bits, n, u, du[-1], s.below);
        else edges = 0;
#if defined(__x86_64__) || defined(_M_X64)
        (void) held;
        return static_cast<std::uint64_t>(_mm_cvtsi128_si64(at)) & kMask;
#else
        _mm_store_si128(reinterpret_cast<__m128i*>(held), at);
        return held[0] & kMask;
#endif
    }
#endif
}

/// plainBlepStepValue() of one register at sample i, from its phases in
/// units q, its increments in units du and the units of the steps into its
/// samples (du from i - 1 on, the first read on its own as movingPhases()
/// reads it), each exact as a double.
template <int Kind, int W = kVecWidth<double>, typename Out>
inline void movingFormulaAt(Out* out, int i, const std::uint64_t* q, const std::uint64_t* du,
                            Vec<double, kVecWidth<double>>::V edge, Vec<double, kVecWidth<double>>::V off) noexcept
{
#if defined(DSPARK_SIMD_NEON)
    const uint64x2_t d = vld1q_u64(du + i);
    const float64x2_t ph = vcvtq_n_f64_u64(vld1q_u64(q + i), 52);
    const float64x2_t inc = vcvtq_n_f64_u64(d, 52);
    const float64x2_t in = vcvtq_n_f64_u64(vextq_u64(vld1q_dup_u64(du + i - 1), d, 1), 52);
    plainBlepStore(out + i, plainBlepStepValue<Kind, Out>(ph, inc, in, edge, off));
#else
    // 1 + x 2^-52 from the significand, less 1: x 2^-52 exactly.
    constexpr long long kOneBits = 0x3FF0000000000000LL;
  #if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
    if constexpr (W == 4)
    {
        const __m256i oneBits = _mm256_set1_epi64x(kOneBits);
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256i d = _mm256_load_si256(reinterpret_cast<const __m256i*>(du + i));
        const __m256i lag = _mm256_blend_epi32(_mm256_permute4x64_epi64(d, _MM_SHUFFLE(2, 1, 0, 0)),
                                               _mm256_set1_epi64x(static_cast<long long>(du[i - 1])), 0x03);
        const __m256d ph = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_or_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(q + i)), oneBits)), one);
        const __m256d inc = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(d, oneBits)), one);
        const __m256d in = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(lag, oneBits)), one);
        plainBlepStore(out + i, plainBlepStepValue<Kind, Out>(ph, inc, in, edge, off));
    }
    else
  #endif
    {
        const __m128i oneBits = _mm_set1_epi64x(kOneBits);
        const __m128d one = _mm_set1_pd(1.0);
        const __m128i d = _mm_load_si128(reinterpret_cast<const __m128i*>(du + i));
        const __m128i lag = _mm_or_si128(_mm_slli_si128(d, 8), _mm_loadl_epi64(reinterpret_cast<const __m128i*>(du + i - 1)));
        const __m128d ph = _mm_sub_pd(
            _mm_castsi128_pd(_mm_or_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(q + i)), oneBits)), one);
        const __m128d inc = _mm_sub_pd(_mm_castsi128_pd(_mm_or_si128(d, oneBits)), one);
        const __m128d in = _mm_sub_pd(_mm_castsi128_pd(_mm_or_si128(lag, oneBits)), one);
        plainBlepStore(out + i, plainBlepStepValue<Kind, Out>(ph, inc, in, edge, off));
    }
#endif
}

/// movingFormulaAt() on every register of n samples in order: the increment
/// of the step into each lane is the lane's before it, carried from one
/// register to the next in a register (into the first, du[-1]).
template <int Kind, int W = kVecWidth<double>, typename Out>
inline void movingFormulaRun(Out* out, int n, const std::uint64_t* q, const std::uint64_t* du,
                             Vec<double, kVecWidth<double>>::V edge, Vec<double, kVecWidth<double>>::V off) noexcept
{
#if defined(DSPARK_SIMD_NEON)
    float64x2_t before = vcvtq_n_f64_u64(vld1q_dup_u64(du - 1), 52);
    for (int i = 0; i < n; i += 2)
    {
        const float64x2_t ph = vcvtq_n_f64_u64(vld1q_u64(q + i), 52);
        const float64x2_t inc = vcvtq_n_f64_u64(vld1q_u64(du + i), 52);
        const float64x2_t in = vextq_f64(before, inc, 1);
        before = inc;
        plainBlepStore(out + i, plainBlepStepValue<Kind, Out>(ph, inc, in, edge, off));
    }
#else
    constexpr long long kOneBits = 0x3FF0000000000000LL;
  #if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
    if constexpr (W == 4)
    {
        const __m256i oneBits = _mm256_set1_epi64x(kOneBits);
        const __m256d one = _mm256_set1_pd(1.0);
        __m256d before = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_or_si256(_mm256_set1_epi64x(static_cast<long long>(du[-1])), oneBits)), one);
        for (int i = 0; i < n; i += 4)
        {
            const __m256d ph = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(q + i)), oneBits)), one);
            const __m256d inc = _mm256_sub_pd(
                _mm256_castsi256_pd(_mm256_or_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(du + i)), oneBits)), one);
            // (before 2, before 3, inc 0, inc 1), then lanes 3, 0, 1, 2.
            const __m256d in = _mm256_shuffle_pd(_mm256_permute2f128_pd(before, inc, 0x21), inc, 0x5);
            before = inc;
            plainBlepStore(out + i, plainBlepStepValue<Kind, Out>(ph, inc, in, edge, off));
        }
    }
    else
  #endif
    {
        const __m128i oneBits = _mm_set1_epi64x(kOneBits);
        const __m128d one = _mm_set1_pd(1.0);
        __m128d before = _mm_sub_pd(_mm_castsi128_pd(_mm_or_si128(_mm_set1_epi64x(static_cast<long long>(du[-1])), oneBits)), one);
        for (int i = 0; i < n; i += 2)
        {
            const __m128d ph = _mm_sub_pd(
                _mm_castsi128_pd(_mm_or_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(q + i)), oneBits)), one);
            const __m128d inc = _mm_sub_pd(
                _mm_castsi128_pd(_mm_or_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(du + i)), oneBits)), one);
            const __m128d in = _mm_shuffle_pd(before, inc, 0x1);
            before = inc;
            plainBlepStore(out + i, plainBlepStepValue<Kind, Out>(ph, inc, in, edge, off));
        }
    }
#endif
}

/**
 * @brief plainBlepStepValue() of Kind on the registers of n samples that
 *        `edges` marks (see movingPhases()), or on every one with All, from
 *        their phases q and increments du in units (du[-1] the step into
 *        the first): each lane the per-sample formula at its own increment
 *        and the step into it, bit for bit.
 */
template <int Kind, bool All, typename Out>
inline void movingFormula(Out* out, int n, std::uint64_t edges, const std::uint64_t* q, const std::uint64_t* du,
                          double width, double dc) noexcept
{
    using L = Vec<double, kVecWidth<double>>;
    constexpr int kWidth = kVecWidth<double>;
    const L::V edge = L::set1(width), off = L::set1(dc);
    if constexpr (All)
    {
        (void) edges;
        movingFormulaRun<Kind>(out, n, q, du, edge, off);
    }
    else
    {
        (void) n;
        while (edges != 0)
        {
            const int bit = std::countr_zero(edges);
#if defined(DSPARK_SIMD_NEON)
            const int i = bit * kWidth;
            edges &= edges - 1;
#else
            const int i = bit & ~(kWidth - 1);
            edges &= ~(((std::uint64_t(1) << kWidth) - 1) << i);
#endif
            movingFormulaAt<Kind>(out, i, q, du, edge, off);
        }
    }
}

/**
 * @brief processBlock() with frequencies for the PolyBLEP saw (Kind 0) or
 *        pulse (Kind 1) on the kernels: the samples of f[0 .. n) up to the
 *        last whole register, each what setFrequency() and getNextSample()
 *        make of its frequency, bit for bit, from the grid units `u` on
 *        (moved on past them); `last` on the way in the units of the step
 *        into the first sample (zero below the least increment with
 *        residuals), on the way out those of the last sample's step.
 *        Returns how many samples it wrote: fewer where a run of
 *        up to 256 frequencies holds one it cannot take (NaN, out of range,
 *        or an increment below the least with residuals), at whose start it
 *        stops.
 *
 * A run's units and its test first: with four doubles to a register on its
 * frequencies and products against the setup's range and the bound of the
 * pulse's edges apart (movingUnitsIn()), with two (SSE2, NEON) by its least
 * and largest frequency (movingPrepare()), which cost less there (the other
 * way the dense saw ran 3 to 4 % slower with SSE2 on a Xeon 6975P-C in blocks
 * of 64 and 512); then, by pieces of 64 samples, the phases, the samples
 * clear of every edge and the registers next to one (movingPhases()), and
 * those registers by the per-sample formula on every lane (movingFormula()),
 * each pass with short chains of its own. From the increment `s.dense` on
 * (the run's first with four doubles, its least with two), where most
 * registers hold a sample next to an edge, every register takes the formula:
 * either way gives every sample its value. The pulse takes one division a
 * lane where its edges lie two increments apart at every increment of the
 * run and at the step into it, as polyApart() decides it (with two doubles
 * at the largest of those: a smaller one only keeps them apart).
 */
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
template <int Kind, bool Single, typename Out, typename F>
DSPARK_OSC_INLINE int movingBlepPieces(Out* out, int n, const F* f, const dspark::detail::MovingBlepSetup& s, std::uint64_t& u,
                           std::uint64_t& last) noexcept
#else
template <int Kind, typename Out, typename F>
inline int movingBlepBlock(Out* out, int n, const F* f, const dspark::detail::MovingBlepSetup& s, std::uint64_t& u,
                           std::uint64_t& last) noexcept
#endif
{
    constexpr int kWidth = kVecWidth<double>;
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
    constexpr int kPiece = 64;
    constexpr int kRun = Single ? kPiece : 256;
#else
    constexpr int kRun = 256;
    constexpr int kPiece = 64;
#endif
    // du[-1]: the units of the step into a run's first sample; the units
    // stay aligned.
    alignas(32) std::uint64_t units[kRun + 4];
    std::uint64_t* const du = units + 4;
    alignas(32) std::uint64_t q[kPiece];
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
    const int whole = Single ? n : (n - n % kWidth);
    for (int c = 0; c < whole; c += (Single ? whole : kRun))
    {
        const int m = Single ? whole : ((whole - c < kRun) ? whole - c : kRun);
#else
    const int whole = n - n % kWidth;
    for (int c = 0; c < whole; c += kRun)
    {
        const int m = (whole - c < kRun) ? whole - c : kRun;
#endif
        du[-1] = last;
        [[maybe_unused]] bool apart = false;
        bool dense = false;
#if defined(__AVX2__) || defined(DSPARK_SIMD_DISPATCH_AVX2)
        if constexpr (kWidth == 4)
        {
            const int test = movingUnitsIn<Kind>(f + c, m, s, du);
            if ((test & 1) == 0)
            {
                if constexpr (kWidth == 4) DSPARK_SIMD_AVX2_LEAVE();
                return c;
            }
            // last below 2^52: the signed conversion, one instruction.
            apart = (test & 2) != 0 && static_cast<double>(static_cast<std::int64_t>(last)) <= s.apart;
            dense = du[0] >= s.dense;
        }
        else
#endif
        {
            F lo, hi;
            // Each way out clears the upper halves (see DSPARK_SIMD_AVX2_LEAVE();
            // MSVC forces movingPrepare() in, which leaves no call in the loop).
            if (!movingPrepare(f + c, m, s.scale, du, lo, hi, static_cast<F>(s.top))
                || !(lo >= F(0)) || !(static_cast<double>(hi) <= s.top))
            {
                if constexpr (kWidth == 4) DSPARK_SIMD_AVX2_LEAVE();
                return c;
            }
            double least = static_cast<double>(lo) * s.scale;
            double most = static_cast<double>(hi) * s.scale;
            DSPARK_OSC_ROUNDED(least);
            DSPARK_OSC_ROUNDED(most);
            if (!(least >= s.least) || !(most <= 2251799813685248.0))
            {
                if constexpr (kWidth == 4) DSPARK_SIMD_AVX2_LEAVE();
                return c;
            }
            // Both in range: the units of the least and of the largest increment.
            const std::uint64_t low = static_cast<std::uint64_t>(static_cast<std::int64_t>(least + 0.5));
            [[maybe_unused]] const std::uint64_t top = static_cast<std::uint64_t>(static_cast<std::int64_t>(most + 0.5));
            if constexpr (Kind != 0)
            {
                const std::uint64_t widest = (top > last) ? top : last;
                const double inc = static_cast<double>(static_cast<std::int64_t>(widest)) * (1.0 / 4503599627370496.0);
                const double gap = inc + inc + s.guard;
                apart = s.width >= gap && s.width <= 1.0 - gap;
            }
            dense = low >= s.dense;
        }
#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
        for (int p = 0; p < m; p += (Single ? m : kPiece))
        {
            const int len = Single ? m : ((m - p < kPiece) ? m - p : kPiece);
#else
        for (int p = 0; p < m; p += kPiece)
        {
            const int len = (m - p < kPiece) ? m - p : kPiece;
#endif
            Out* const o = out + c + p;
            const std::uint64_t* const d = du + p;
            std::uint64_t edges = 0;
            if (dense)
            {
                u = movingPhases<Kind, false>(o, len, u, d, q, s, edges);
                if constexpr (Kind == 0)
                    movingFormula<0, true>(o, len, 0, q, d, s.width, s.dc);
                else if (apart)
                    movingFormula<2, true>(o, len, 0, q, d, s.width, s.dc);
                else
                    movingFormula<1, true>(o, len, 0, q, d, s.width, s.dc);
            }
            else
            {
#if defined(DSPARK_OSC_PULSE_SPLIT_MARKS)
                if constexpr (Kind != 0 && std::is_same_v<Out, double> && kWidth == 4)
                {
                    if (apart) u = movingPhases<3, true>(o, len, u, d, q, s, edges);
                    else u = movingPhases<Kind, true>(o, len, u, d, q, s, edges);
                }
                else
#endif
                    u = movingPhases<Kind, true>(o, len, u, d, q, s, edges);
                if (edges != 0)
                {
                    if constexpr (Kind == 0)
                        movingFormula<0, false>(o, len, edges, q, d, s.width, s.dc);
                    else if (apart)
                        movingFormula<2, false>(o, len, edges, q, d, s.width, s.dc);
                    else
                        movingFormula<1, false>(o, len, edges, q, d, s.width, s.dc);
                }
            }
        }
        last = du[m - 1];
    }
    if constexpr (kWidth == 4) DSPARK_SIMD_AVX2_LEAVE();
    return whole;
}

#if defined(DSPARK_OSC_PULSE_GCC_AVX2)
template <int Kind, typename Out, typename F>
DSPARK_NOINLINE int movingBlepRuns(Out* out, int n, const F* f, const dspark::detail::MovingBlepSetup& s, std::uint64_t& u,
                           std::uint64_t& last) noexcept
{
    return movingBlepPieces<Kind, false>(out, n, f, s, u, last);
}

template <int Kind, typename Out, typename F>
inline int movingBlepBlock(Out* out, int n, const F* f, const dspark::detail::MovingBlepSetup& s, std::uint64_t& u,
                           std::uint64_t& last) noexcept
{
    // The four-lane pulse needs only one pass up to a full piece.
    if constexpr (Kind == 1 && std::is_same_v<Out, double> && std::is_same_v<F, double> && kVecWidth<double> == 4)
    {
        if (n > 0 && n <= 64 && n % 4 == 0)
            return movingBlepPieces<Kind, true>(out, n, f, s, u, last);
        return movingBlepRuns<Kind>(out, n, f, s, u, last);
    }
    else
        return movingBlepPieces<Kind, false>(out, n, f, s, u, last);
}
#endif

#endif
