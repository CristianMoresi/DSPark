// DSPark -- Professional Audio DSP Framework
// Copyright (c) 2026 Cristian Moresi -- MIT License

// AdditiveKernels.inl - the kernel of the synthesizer's additive engine on the
// vector abstraction of detail/SimdVec.inl: its partials, each a phasor turned
// by its own rotation at a level that moves in a straight line, summed sample
// by sample. Written once and included once per instruction set into the
// namespace of that copy of Vec (no include guard on purpose), as
// detail/FmKernels.inl is: Synthesizer.h includes it into dspark::simd and,
// in x86-64 builds that select kernels at run time, again into
// dspark::simd::avx2 inside SimdOps.h's AVX2+FMA region. This file includes
// nothing.
//
// A partial's samples depend on one another (each turns the one before), the
// partials do not: the lanes of a vector run along the partials, two vectors
// of them at a time so that the processor overlaps their chains, and the
// samples are taken one after the other.

/// The most samples additiveKernel() takes at a time.
inline constexpr int kAdditiveBlock = 64;

/**
 * Partials [0, count) over m samples (m at most kAdditiveBlock): at each
 * sample a partial adds a s to sum, then turns (c, s) by its rotation
 * (rc, rs) and moves a by its step. The phasors and levels are written
 * back; sum holds m values and is added to. Every partial takes the same
 * operations in every lane and in every block, so a sample does not depend
 * on where a block starts.
 */
template <int W>
inline void additiveLanes(double* c, double* s, double* a, const double* rc, const double* rs,
                          const double* step, int count, int m, double* sum) noexcept
{
    using L = Vec<double, W>;
    using V = typename L::V;
    alignas(64) double lanes[kAdditiveBlock * W];   // sample j's lane sums at j W
    for (int j = 0; j < m * W; ++j) lanes[j] = 0.0;
    int n = 0;
    for (; n + 2 * W <= count; n += 2 * W)
    {
        V c0 = L::load(c + n), s0 = L::load(s + n), a0 = L::load(a + n);
        V c1 = L::load(c + n + W), s1 = L::load(s + n + W), a1 = L::load(a + n + W);
        const V rc0 = L::load(rc + n), rs0 = L::load(rs + n), d0 = L::load(step + n);
        const V rc1 = L::load(rc + n + W), rs1 = L::load(rs + n + W), d1 = L::load(step + n + W);
        for (int j = 0; j < m; ++j)
        {
            double* at = lanes + j * W;
            L::store(at, L::add(L::load(at), L::mulAdd(a0, s0, a1, s1)));
            const V next0 = L::mulSub(c0, rc0, s0, rs0);
            const V next1 = L::mulSub(c1, rc1, s1, rs1);
            s0 = L::mulAdd(s0, rc0, c0, rs0);
            s1 = L::mulAdd(s1, rc1, c1, rs1);
            c0 = next0;
            c1 = next1;
            a0 = L::add(a0, d0);
            a1 = L::add(a1, d1);
        }
        L::store(c + n, c0);
        L::store(s + n, s0);
        L::store(a + n, a0);
        L::store(c + n + W, c1);
        L::store(s + n + W, s1);
        L::store(a + n + W, a1);
    }
    for (; n + W <= count; n += W)
    {
        V c0 = L::load(c + n), s0 = L::load(s + n), a0 = L::load(a + n);
        const V rc0 = L::load(rc + n), rs0 = L::load(rs + n), d0 = L::load(step + n);
        for (int j = 0; j < m; ++j)
        {
            double* at = lanes + j * W;
            L::store(at, L::madd(a0, s0, L::load(at)));
            const V next0 = L::mulSub(c0, rc0, s0, rs0);
            s0 = L::mulAdd(s0, rc0, c0, rs0);
            c0 = next0;
            a0 = L::add(a0, d0);
        }
        L::store(c + n, c0);
        L::store(s + n, s0);
        L::store(a + n, a0);
    }
    for (int j = 0; j < m; ++j)
    {
        double total = lanes[j * W];
        for (int l = 1; l < W; ++l) total += lanes[j * W + l];
        sum[j] += total;
    }
    // The partials past the last whole vector, one at a time.
    using One = Vec<double, 1>;
    for (; n < count; ++n)
    {
        double cn = c[n], sn = s[n], an = a[n];
        for (int j = 0; j < m; ++j)
        {
            sum[j] = One::madd(an, sn, sum[j]);
            const double next = One::mulSub(cn, rc[n], sn, rs[n]);
            sn = One::mulAdd(sn, rc[n], cn, rs[n]);
            cn = next;
            an += step[n];
        }
        c[n] = cn;
        s[n] = sn;
        a[n] = an;
    }
    if constexpr (W == 4) DSPARK_SIMD_AVX2_LEAVE();
}

/// additiveLanes() at this copy's widest vector.
inline void additiveKernel(double* c, double* s, double* a, const double* rc, const double* rs,
                           const double* step, int count, int m, double* sum) noexcept
{
    additiveLanes<kVecWidth<double>>(c, s, a, rc, rs, step, count, m, sum);
}
