// DSPark Tests - Core Spectral
// FFT, WindowFunctions, Convolver, Hilbert, Resampler

#include "dspark_test.h"
#include "TestSignals.h"

#include "../Core/FFT.h"
#include "../Core/WindowFunctions.h"
#include "../Core/Convolver.h"
#include "../Core/ZeroLatencyConvolver.h"
#include "../Core/Hilbert.h"
#include "../Core/Resampler.h"
#include "../Core/AuditoryBands.h"
#include "../Core/SpectralEnvelope.h"
#include "../Core/DetailAnalysis.h"
#include "../Core/DetailFilter.h"
#include "../Core/SpectralFilter.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

using namespace dspark;
using namespace dspark::test;

// ============================================================================
// FFT
// ============================================================================

DSPARK_TEST(FFTReal_forward_inverse_roundtrip)
{
    constexpr int N = 1024;
    FFTReal<float> fft(N);

    // Create a test signal
    std::vector<float> input(N);
    generateSine(input.data(), N, 440.0f, 44100.0f);

    // Save a copy
    std::vector<float> original(input.begin(), input.end());

    // Forward
    std::vector<float> freq(fft.getFrequencyDomainSize());
    fft.forward(input.data(), freq.data());

    // Inverse
    std::vector<float> output(N);
    fft.inverse(freq.data(), output.data());

    // Should match original
    for (int i = 0; i < N; ++i)
        EXPECT_NEAR(output[i], original[i], 1e-4f);
}

DSPARK_TEST(FFTReal_Parseval_energy_conservation)
{
    constexpr int N = 512;
    FFTReal<float> fft(N);

    std::vector<float> input(N);
    generateSine(input.data(), N, 1000.0f, 44100.0f);

    // Time-domain energy
    double timeEnergy = 0.0;
    for (int i = 0; i < N; ++i)
        timeEnergy += static_cast<double>(input[i]) * input[i];

    // Forward FFT
    std::vector<float> freq(fft.getFrequencyDomainSize());
    fft.forward(input.data(), freq.data());

    // Frequency-domain energy (Parseval)
    int numBins = N / 2 + 1;
    double freqEnergy = 0.0;
    for (int i = 0; i < numBins; ++i)
    {
        double re = freq[i * 2];
        double im = freq[i * 2 + 1];
        double binEnergy = re * re + im * im;
        // DC and Nyquist bins count once, others count twice
        if (i == 0 || i == N / 2)
            freqEnergy += binEnergy;
        else
            freqEnergy += 2.0 * binEnergy;
    }
    freqEnergy /= N;

    EXPECT_NEAR(static_cast<float>(timeEnergy), static_cast<float>(freqEnergy),
                static_cast<float>(timeEnergy) * 0.01f);
}

DSPARK_TEST(FFTReal_sine_peak_at_correct_bin)
{
    constexpr int N = 1024;
    FFTReal<float> fft(N);
    const float sr = 44100.0f;
    const float testFreq = 1000.0f;

    std::vector<float> input(N);
    generateSine(input.data(), N, testFreq, sr);

    std::vector<float> freq(fft.getFrequencyDomainSize());
    fft.forward(input.data(), freq.data());

    // Find peak bin
    int numBins = N / 2 + 1;
    int peakBin = 0;
    float peakMag = 0.0f;
    for (int i = 0; i < numBins; ++i)
    {
        float re = freq[i * 2];
        float im = freq[i * 2 + 1];
        float mag = std::sqrt(re * re + im * im);
        if (mag > peakMag) { peakMag = mag; peakBin = i; }
    }

    float expectedBin = testFreq * N / sr;
    EXPECT_NEAR(static_cast<float>(peakBin), expectedBin, 1.5f);
}

DSPARK_TEST(FFTReal_silence_is_zero)
{
    constexpr int N = 256;
    FFTReal<float> fft(N);

    std::vector<float> input(N, 0.0f);
    std::vector<float> freq(fft.getFrequencyDomainSize());
    fft.forward(input.data(), freq.data());

    for (size_t i = 0; i < fft.getFrequencyDomainSize(); ++i)
        EXPECT_NEAR(freq[i], 0.0f, 1e-10f);
}

DSPARK_TEST(FFTReal_double_template)
{
    constexpr int N = 256;
    FFTReal<double> fft(N);

    std::vector<double> input(N);
    generateSine(input.data(), N, 440.0, 44100.0);

    std::vector<double> freq(fft.getFrequencyDomainSize());
    fft.forward(input.data(), freq.data());

    std::vector<double> output(N);
    fft.inverse(freq.data(), output.data());

    for (int i = 0; i < N; ++i)
        EXPECT_NEAR(output[i], input[i], 1e-10);
}

// Forward transform against an INDEPENDENT reference: a naive O(N^2) DFT in
// double. A round-trip test alone would pass even if forward and inverse
// shared a compensating error (wrong twiddle sign, swapped bins, bad scale);
// this pins every bin of the forward spectrum on its own.
DSPARK_TEST(FFTReal_matches_reference_DFT)
{
    constexpr int N = 256;
    FFTReal<float> fft(N);

    std::vector<float> input(N);
    unsigned int rng = 0x9E3779B9u;
    for (int i = 0; i < N; ++i)
    {
        rng = rng * 1664525u + 1013904223u;
        input[i] = static_cast<float>(rng >> 8) / 8388608.0f - 1.0f;
    }

    std::vector<float> freq(fft.getFrequencyDomainSize());
    fft.forward(input.data(), freq.data());

    float maxErr = 0.0f, maxMag = 0.0f;
    for (int k = 0; k <= N / 2; ++k)
    {
        double re = 0.0, im = 0.0;
        for (int n = 0; n < N; ++n)
        {
            const double a = -2.0 * 3.14159265358979323846 * k * n / N;
            re += static_cast<double>(input[n]) * std::cos(a);
            im += static_cast<double>(input[n]) * std::sin(a);
        }
        maxErr = std::max(maxErr, std::fabs(freq[2 * k]     - static_cast<float>(re)));
        maxErr = std::max(maxErr, std::fabs(freq[2 * k + 1] - static_cast<float>(im)));
        maxMag = std::max(maxMag, static_cast<float>(std::sqrt(re * re + im * im)));
    }

    EXPECT_GT(maxMag, 1.0f);              // sanity: the spectrum is not trivial
    EXPECT_LT(maxErr / maxMag, 1e-5f);    // every bin matches the reference
}

// FFTComplex is public API but was only exercised indirectly through FFTReal.
// A shifted impulse has an exact analytic spectrum, X[k] = e^(-2*pi*i*k*n0/N):
// unit magnitude and linear phase on every bin. Also checks the inverse
// (conjugate twiddles + 1/N scale) recovers the impulse exactly.
DSPARK_TEST(FFTComplex_shifted_impulse_exact_spectrum)
{
    constexpr int N = 64;
    constexpr int n0 = 5;
    FFTComplex<float> fft(N);

    std::vector<float> data(2 * N, 0.0f);
    data[2 * n0] = 1.0f;

    fft.forward(data.data());
    for (int k = 0; k < N; ++k)
    {
        const double a = -2.0 * 3.14159265358979323846 * k * n0 / N;
        EXPECT_NEAR(data[2 * k],     static_cast<float>(std::cos(a)), 1e-5f);
        EXPECT_NEAR(data[2 * k + 1], static_cast<float>(std::sin(a)), 1e-5f);
    }

    fft.inverse(data.data());
    for (int i = 0; i < N; ++i)
    {
        EXPECT_NEAR(data[2 * i],     (i == n0) ? 1.0f : 0.0f, 1e-6f);
        EXPECT_NEAR(data[2 * i + 1], 0.0f, 1e-6f);
    }
}

// The engine is a Stockham radix-4 transform on split buffers with a radix-2
// pass for odd log2(N), SIMD kernels chosen per pass by stride and a vectorised
// real-FFT post-pass: every size from 2 to 1024 (both pass parities, every
// kernel width and every scalar remainder) must match a direct DFT, invert
// back to its input, and give the same result in place.
template <typename T>
static void checkFftAgainstDft(double tolerance)
{
    unsigned int rng = 12345u;
    auto uniform = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<double>(rng >> 8) / 8388608.0 - 1.0;
    };
    for (size_t n = 2; n <= 1024; n *= 2)
    {
        // Complex: forward against the DFT, inverse back to the input.
        std::vector<T> z(2 * n);
        for (auto& v : z) v = static_cast<T>(uniform());
        const std::vector<T> z0 = z;
        FFTComplex<T> fc(n);
        fc.forward(z.data());
        double err = 0.0, ref = 0.0;
        for (size_t k = 0; k < n; ++k)
        {
            double re = 0.0, im = 0.0;
            for (size_t j = 0; j < n; ++j)
            {
                const double a = -2.0 * 3.14159265358979323846 * static_cast<double>((j * k) % n)
                               / static_cast<double>(n);
                re += z0[2 * j] * std::cos(a) - z0[2 * j + 1] * std::sin(a);
                im += z0[2 * j] * std::sin(a) + z0[2 * j + 1] * std::cos(a);
            }
            err += (z[2 * k] - re) * (z[2 * k] - re) + (z[2 * k + 1] - im) * (z[2 * k + 1] - im);
            ref += re * re + im * im;
        }
        EXPECT_LT(std::sqrt(err / ref), tolerance);
        fc.inverse(z.data());
        double back = 0.0;
        for (size_t i = 0; i < 2 * n; ++i) back = std::max(back, std::abs(double(z[i] - z0[i])));
        EXPECT_LT(back, 10.0 * tolerance);

        if (n < 4) continue;
        // Real: forward against the DFT, in place, and the inverse.
        std::vector<T> x(n + 2, T(0));
        for (size_t i = 0; i < n; ++i) x[i] = static_cast<T>(uniform());
        const std::vector<T> x0 = x;
        FFTReal<T> fr(n);
        std::vector<T> spec(n + 2);
        fr.forward(x.data(), spec.data());
        err = 0.0; ref = 0.0;
        for (size_t k = 0; k <= n / 2; ++k)
        {
            double re = 0.0, im = 0.0;
            for (size_t j = 0; j < n; ++j)
            {
                const double a = -2.0 * 3.14159265358979323846 * static_cast<double>((j * k) % n)
                               / static_cast<double>(n);
                re += x0[j] * std::cos(a);
                im += x0[j] * std::sin(a);
            }
            err += (spec[2 * k] - re) * (spec[2 * k] - re) + (spec[2 * k + 1] - im) * (spec[2 * k + 1] - im);
            ref += re * re + im * im;
        }
        EXPECT_LT(std::sqrt(err / ref), tolerance);
        fr.forward(x.data(), x.data());                       // in place
        for (size_t i = 0; i < n + 2; ++i) EXPECT_EQ(x[i], spec[i]);
        std::vector<T> y(n);
        fr.inverse(spec.data(), y.data());
        fr.inverse(x.data(), x.data());                       // in place
        back = 0.0;
        for (size_t i = 0; i < n; ++i)
        {
            back = std::max(back, std::abs(double(y[i] - x0[i])));
            EXPECT_EQ(x[i], y[i]);
        }
        EXPECT_LT(back, 10.0 * tolerance);
    }
}

DSPARK_TEST(FFT_matches_the_direct_dft_at_every_size)
{
    checkFftAgainstDft<float>(1e-6);
    checkFftAgainstDft<double>(1e-14);
}

// The real transforms split and pack their half-size spectrum with one
// difference and one complex product per pair of bins k and N/2 - k
// (FFTReal's split factors). At every size from 4 to 65536, in float and
// double, on both kernel sets: the forward transform matches the complex
// transform of the same samples (a route that shares neither the split nor
// its table), the imaginary parts of DC and Nyquist are exactly zero, the
// inverse returns the input, and a unit impulse and a flat spectrum map to
// each other exactly (the split of equal mirror bins adds nothing).
template <typename T>
static void checkRealSplitAgainstComplex(double tolerance)
{
    unsigned int rng = 2468u;
    auto uniform = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<double>(rng >> 8) / 8388608.0 - 1.0;
    };
    for (size_t n = 4; n <= 65536; n *= 2)
    {
        std::vector<T> x(n), spec(n + 2), back(n);
        std::vector<double> z(2 * n, 0.0);
        for (size_t i = 0; i < n; ++i)
        {
            x[i] = static_cast<T>(uniform());
            z[2 * i] = static_cast<double>(x[i]);
        }
        FFTComplex<double> reference(n);
        reference.forward(z.data());
        FFTReal<T> fft(n);
        fft.forward(x.data(), spec.data());
        double err = 0.0, ref = 0.0;
        for (size_t k = 0; k <= n / 2; ++k)
        {
            const double dr = static_cast<double>(spec[2 * k]) - z[2 * k];
            const double di = static_cast<double>(spec[2 * k + 1]) - z[2 * k + 1];
            err += dr * dr + di * di;
            ref += z[2 * k] * z[2 * k] + z[2 * k + 1] * z[2 * k + 1];
        }
        EXPECT_LT(std::sqrt(err / ref), tolerance);
        EXPECT_EQ(spec[1], T(0));
        EXPECT_EQ(spec[n + 1], T(0));
        fft.inverse(spec.data(), back.data());
        double worst = 0.0;
        for (size_t i = 0; i < n; ++i)
            worst = std::max(worst, std::abs(static_cast<double>(back[i]) - static_cast<double>(x[i])));
        EXPECT_LT(worst, 10.0 * tolerance);

        std::fill(x.begin(), x.end(), T(0));
        x[0] = T(1);
        fft.forward(x.data(), spec.data());
        bool flat = true;
        for (size_t k = 0; k <= n / 2; ++k)
            flat = flat && spec[2 * k] == T(1) && spec[2 * k + 1] == T(0);
        EXPECT_TRUE(flat);
        fft.inverse(spec.data(), back.data());
        bool impulse = back[0] == T(1);
        for (size_t i = 1; i < n; ++i) impulse = impulse && back[i] == T(0);
        EXPECT_TRUE(impulse);
    }
}

DSPARK_TEST(FFTReal_split_matches_the_complex_transform_on_both_kernel_sets)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (const bool wide : { false, true })
    {
        simd::setRuntimeDispatch(wide && dispatch);
        checkRealSplitAgainstComplex<float>(2e-6);
        checkRealSplitAgainstComplex<double>(4e-15);
    }
    simd::setRuntimeDispatch(dispatch);
}

// A radix-4 pass reads its twiddles as one stream (TwiddleSpan). A strided
// pass, which broadcasts a group's factors, finds the six of a group side by
// side. The first pass, which loads vectors across groups, finds the six rows
// of a block of groups in one run, each row contiguous over the block. Kept
// as six arrays a quarter of the pass apart, the rows of a first pass met the
// four quarters of its input in the same cache sets from 4096 double points
// on. Either layout is a permutation of the pass's table, for every count of
// groups and both block sizes.
DSPARK_TEST(FFT_twiddles_of_a_pass_form_one_stream)
{
    using Span = detail::fft::TwiddleSpan<double>;
    EXPECT_EQ(detail::fft::kBlock<double>, size_t(4));
    EXPECT_EQ(detail::fft::kBlock<float>, size_t(8));
    for (const size_t block : { size_t(4), size_t(8) })
    {
        for (size_t n1 = 1; n1 <= 4096; n1 *= 2)
        {
            const size_t bf = Span::firstBlock(n1, block);
            EXPECT_EQ(bf, std::min(n1, block));
            std::vector<int> first(6 * n1, 0), strided(6 * n1, 0);
            bool inRange = true, groupTogether = true, blockTogether = true, rowsContiguous = true;
            for (size_t p = 0; p < n1; ++p)
            {
                size_t lo = 6 * n1, hi = 0;
                for (size_t row = 0; row < 6; ++row)
                {
                    const size_t s = Span::index(4, bf, row, p);
                    const size_t f = Span::index(1, bf, row, p);
                    lo = std::min(lo, s);
                    hi = std::max(hi, s);
                    if (s < strided.size()) ++strided[s]; else inRange = false;
                    if (f < first.size()) ++first[f]; else inRange = false;
                    // Within a block, a row advances with the group.
                    if (p % bf != 0)
                        rowsContiguous = rowsContiguous && f == Span::index(1, bf, row, p - 1) + 1;
                }
                groupTogether = groupTogether && lo == 6 * p && hi == 6 * p + 5;
            }
            for (size_t start = 0; start < n1; start += bf)
            {
                size_t lo = 6 * n1, hi = 0;
                for (size_t l = 0; l < bf; ++l)
                    for (size_t row = 0; row < 6; ++row)
                    {
                        const size_t f = Span::index(1, bf, row, start + l);
                        lo = std::min(lo, f);
                        hi = std::max(hi, f);
                    }
                blockTogether = blockTogether && lo == 6 * start && hi == 6 * (start + bf) - 1;
            }
            EXPECT_TRUE(inRange);
            EXPECT_TRUE(groupTogether);
            EXPECT_TRUE(blockTogether);
            EXPECT_TRUE(rowsContiguous);
            EXPECT_TRUE(std::all_of(first.begin(), first.end(), [](int c) { return c == 1; }));
            EXPECT_TRUE(std::all_of(strided.begin(), strided.end(), [](int c) { return c == 1; }));
        }
    }
}

// FFTReal::inverseStep() splits inverse() into its passes for callers that
// spread a long transform over several callbacks: the steps in order must
// write exactly what inverse() writes, at every size (both pass parities),
// in float and double, also when another instance runs in between.
template <typename T>
static void checkSteppedInverse()
{
    unsigned int rng = 777u;
    for (size_t n = 4; n <= 16384; n *= 2)
    {
        std::vector<T> spec(n + 2);
        for (auto& v : spec)
        {
            rng = rng * 1664525u + 1013904223u;
            v = static_cast<T>(static_cast<double>(rng >> 8) / 8388608.0 - 1.0);
        }
        FFTReal<T> whole(n), stepped(n), other(n);
        std::vector<T> a(n), b(n, T(-7)), scratch(n);
        whole.inverse(spec.data(), a.data());
        const int steps = stepped.getInverseStepCount();
        EXPECT_GT(steps, 1);
        for (int s = 0; s < steps; ++s)
        {
            stepped.inverseStep(s, spec.data(), b.data());
            other.inverse(spec.data(), scratch.data()); // an unrelated transform between steps
        }
        EXPECT_EQ(std::memcmp(a.data(), b.data(), n * sizeof(T)), 0);
    }
}

DSPARK_TEST(FFTReal_inverse_in_steps_matches_inverse)
{
    checkSteppedInverse<float>();
    checkSteppedInverse<double>();
}

// The engine's fused entry points (the resampler's stage 1 runs on them)
// must write what their unfused forms write. runFromSplit() only reads its
// input from elsewhere, so it matches filling the input buffers and run() bit
// for bit. runScaledSwap() never stores the spectrum product with swapped
// parts, which a build that contracts multiply-adds fuses into the first
// pass: it matches writing the product to the input buffers and run() to a
// few rounding steps (exactly where nothing is contracted). Every size (both
// pass parities, so the engine's own output lies in either work buffer), a
// repeated spectrum (mask), float and double.
template <typename T>
static void checkFusedSplitRuns()
{
    const double eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    // Largest difference between two transforms, relative to the second's peak.
    const auto worstRelative = [](const T* ar, const T* ai, const T* br, const T* bi, size_t count) {
        double worst = 0.0, peak = 0.0;
        for (size_t k = 0; k < count; ++k)
        {
            worst = std::max({ worst, std::abs(static_cast<double>(ar[k]) - static_cast<double>(br[k])),
                               std::abs(static_cast<double>(ai[k]) - static_cast<double>(bi[k])) });
            peak = std::max({ peak, std::abs(static_cast<double>(br[k])), std::abs(static_cast<double>(bi[k])) });
        }
        return peak > 0.0 ? worst / peak : worst;
    };
    unsigned int rng = 4242u;
    auto next = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<T>(static_cast<double>(rng >> 8) / 8388608.0 - 1.0);
    };
    for (size_t n = 4; n <= 8192; n *= 2)
    {
        std::vector<T> re(n), im(n), gain(n);
        for (size_t i = 0; i < n; ++i) { re[i] = next(); im[i] = next(); gain[i] = next(); }
        detail::fft::SplitFFT<T> fused(n), plain(n), half(n / 2);

        const T* fr = nullptr;
        const T* fi = nullptr;
        const T* pr = nullptr;
        const T* pi = nullptr;
        fused.runFromSplit(re.data(), im.data(), fr, fi);
        std::copy(re.begin(), re.end(), plain.inRe());
        std::copy(im.begin(), im.end(), plain.inIm());
        plain.run(pr, pi);
        EXPECT_EQ(std::memcmp(fr, pr, n * sizeof(T)), 0);
        EXPECT_EQ(std::memcmp(fi, pi, n * sizeof(T)), 0);

        for (const size_t mask : { n - 1, n / 2 - 1 })
        {
            if (mask + 1 < 2) continue;
            // The spectrum: this engine's own last output (full) or another's.
            const T* sr = nullptr;
            const T* si = nullptr;
            detail::fft::SplitFFT<T>& from = (mask == n - 1) ? fused : half;
            std::copy(re.begin(), re.begin() + static_cast<std::ptrdiff_t>(mask + 1), from.inRe());
            std::copy(im.begin(), im.begin() + static_cast<std::ptrdiff_t>(mask + 1), from.inIm());
            from.run(sr, si);
            std::vector<T> keepRe(sr, sr + mask + 1), keepIm(si, si + mask + 1);
            for (size_t k = 0; k < n; ++k)
            {
                plain.inRe()[k] = keepIm[k & mask] * gain[k];
                plain.inIm()[k] = keepRe[k & mask] * gain[k];
            }
            plain.run(pr, pi);
            fused.runScaledSwap(sr, si, gain.data(), mask, fr, fi);
            EXPECT_LT(worstRelative(fr, fi, pr, pi, n), 16.0 * eps);
        }

        // The folded form on a half-length engine: bin k sums the products
        // of bins k and k + n / 2 (a sum of products, which a contracting
        // build may fuse on one side only: compared to a few ulps).
        if (n >= 8)
        {
            detail::fft::SplitFFT<T> folded(n / 2), plainHalf(n / 2);
            const size_t h = n / 2;
            for (size_t k = 0; k < h; ++k)
            {
                plainHalf.inRe()[k] = im[k] * gain[k] + im[k + h] * gain[k + h];
                plainHalf.inIm()[k] = re[k] * gain[k] + re[k + h] * gain[k + h];
            }
            plainHalf.run(pr, pi);
            folded.runScaledSwapFolded(re.data(), im.data(), gain.data(), 2, fr, fi);
            EXPECT_LT(worstRelative(fr, fi, pr, pi, h), 64.0 * eps);
        }
    }
}

DSPARK_TEST(FFT_fused_split_runs_match_their_unfused_forms)
{
    checkFusedSplitRuns<float>();
    checkFusedSplitRuns<double>();
}

// The passes keep the data in blocks of real parts followed by imaginary
// parts, and an odd log2 size closes with a radix-8 pass where its rows stay
// closer than a way of the level-1 data cache (a radix-4 and a radix-2 pass
// further up): every size from 2 to 65536, complex and real, forward and
// inverse, against a plain radix-2 reference in double, with the vector
// kernels and with the baseline ones. The real inverse also ignores the imaginary parts of its
// DC and Nyquist bins, bit for bit, as a real signal has none there.
template <typename T>
static void checkFftAgainstReference(double tolerance)
{
    using C = std::complex<double>;
    const auto reference = [](std::vector<C>& a) {
        const size_t n = a.size();
        for (size_t i = 1, j = 0; i < n; ++i)
        {
            size_t bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (size_t len = 2; len <= n; len <<= 1)
            for (size_t k = 0; k < len / 2; ++k)
            {
                const double angle = -2.0 * 3.14159265358979323846 * static_cast<double>(k)
                                   / static_cast<double>(len);
                const C w(std::cos(angle), std::sin(angle));
                for (size_t i = 0; i < n; i += len)
                {
                    const C u = a[i + k], v = a[i + k + len / 2] * w;
                    a[i + k] = u + v;
                    a[i + k + len / 2] = u - v;
                }
            }
    };
    // RMS difference relative to the RMS of the reference.
    const auto relative = [](const std::vector<C>& got, const std::vector<C>& ref, size_t count) {
        double err = 0.0, sum = 0.0;
        for (size_t k = 0; k < count; ++k)
        {
            err += std::norm(got[k] - ref[k]);
            sum += std::norm(ref[k]);
        }
        return std::sqrt(err / sum);
    };
    unsigned int rng = 2024u;
    auto next = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<T>(static_cast<double>(rng >> 8) / 8388608.0 - 1.0);
    };
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (const bool wide : { true, false })
    {
        simd::setRuntimeDispatch(wide && dispatch);
        for (size_t n = 2; n <= 65536; n *= 2)
        {
            std::vector<T> z(2 * n);
            for (auto& v : z) v = next();
            std::vector<C> ref(n), got(n);
            for (size_t i = 0; i < n; ++i) ref[i] = C(z[2 * i], z[2 * i + 1]);
            const std::vector<T> z0 = z;
            reference(ref);
            FFTComplex<T> fc(n);
            fc.forward(z.data());
            for (size_t k = 0; k < n; ++k) got[k] = C(z[2 * k], z[2 * k + 1]);
            EXPECT_LT(relative(got, ref, n), tolerance);
            fc.inverse(z.data());
            double back = 0.0;
            for (size_t i = 0; i < 2 * n; ++i) back = std::max(back, std::abs(double(z[i]) - double(z0[i])));
            EXPECT_LT(back, 16.0 * tolerance);

            if (n < 4) continue;
            std::vector<T> x(n), spec(n + 2), y(n), y0(n);
            for (auto& v : x) v = next();
            for (size_t i = 0; i < n; ++i) ref[i] = C(x[i], 0.0);
            reference(ref);
            FFTReal<T> fr(n);
            fr.forward(x.data(), spec.data());
            for (size_t k = 0; k <= n / 2; ++k) got[k] = C(spec[2 * k], spec[2 * k + 1]);
            EXPECT_LT(relative(got, ref, n / 2 + 1), tolerance);
            fr.inverse(spec.data(), y.data());
            back = 0.0;
            for (size_t i = 0; i < n; ++i) back = std::max(back, std::abs(double(y[i]) - double(x[i])));
            EXPECT_LT(back, 16.0 * tolerance);

            for (auto& v : spec) v = next();
            spec[1] = T(0);
            spec[n + 1] = T(0);
            fr.inverse(spec.data(), y0.data());
            spec[1] = next();
            spec[n + 1] = next();
            fr.inverse(spec.data(), y.data());
            EXPECT_EQ(std::memcmp(y.data(), y0.data(), n * sizeof(T)), 0);
        }
    }
    simd::setRuntimeDispatch(dispatch);
}

DSPARK_TEST(FFT_blocked_engine_matches_a_reference_at_every_size)
{
    checkFftAgainstReference<float>(1e-6);
    checkFftAgainstReference<double>(1e-14);
}

// Interleaved data is read, and written, through permuted lanes where the
// vector width allows it (no shuffle then crosses 128-bit halves): every value
// must still be what the split route computes in natural order, bit for bit.
// Forward against runFromSplit(); inverse against runFromSplit() of the
// conjugated input, scaled and conjugated back. Every size, float and double,
// with the vector kernels and with the baseline ones.
template <typename T>
static void checkInterleavedMatchesSplit()
{
    unsigned int rng = 1357u;
    auto next = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<T>((static_cast<double>(rng >> 8) + 0.5) / 8388608.0 - 1.0);
    };
    const auto same = [](T a, T b) { return std::memcmp(&a, &b, sizeof(T)) == 0; };
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (const bool wide : { true, false })
    {
        simd::setRuntimeDispatch(wide && dispatch);
        for (size_t n = 2; n <= 16384; n *= 2)
        {
            std::vector<T> data(2 * n), re(n), im(n), conj(n);
            for (auto& v : data) v = next();
            for (size_t i = 0; i < n; ++i)
            {
                re[i] = data[2 * i];
                im[i] = data[2 * i + 1];
                conj[i] = -im[i];
            }
            FFTComplex<T> c(n);
            detail::fft::SplitFFT<T> split(n);
            const T* zr = nullptr;
            const T* zi = nullptr;
            std::vector<T> out = data;
            c.forward(out.data());
            split.runFromSplit(re.data(), im.data(), zr, zi);
            bool forwardSame = true;
            for (size_t k = 0; k < n; ++k)
                forwardSame = forwardSame && same(out[2 * k], zr[k]) && same(out[2 * k + 1], zi[k]);
            EXPECT_TRUE(forwardSame);

            out = data;
            c.inverse(out.data());
            split.runFromSplit(re.data(), conj.data(), zr, zi);
            const T scale = T(1) / static_cast<T>(n);
            bool inverseSame = true;
            for (size_t k = 0; k < n; ++k)
                inverseSame = inverseSame && same(out[2 * k], zr[k] * scale) && same(out[2 * k + 1], zi[k] * -scale);
            EXPECT_TRUE(inverseSame);
        }
    }
    simd::setRuntimeDispatch(dispatch);
}

DSPARK_TEST(FFT_interleaved_transforms_match_the_split_route)
{
    checkInterleavedMatchesSplit<float>();
    checkInterleavedMatchesSplit<double>();
}

// A transform split into steps keeps the kernel set its first engine step ran
// on, as one call does, even if the run-time dispatch changes in between:
// the work layout between the passes can differ between the sets, so mixing
// them would not just round differently. The steps then match inverse() on
// that set bit for bit.
template <typename T>
static void checkSteppedInverseKeepsItsKernels()
{
    unsigned int rng = 2468u;
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (size_t n = 4; n <= 16384; n *= 2)
    {
        std::vector<T> spec(n + 2);
        for (auto& v : spec)
        {
            rng = rng * 1664525u + 1013904223u;
            v = static_cast<T>(static_cast<double>(rng >> 8) / 8388608.0 - 1.0);
        }
        for (const bool first : { false, true })
        {
            const bool start = first && dispatch;
            FFTReal<T> whole(n), stepped(n);
            std::vector<T> a(n), b(n, T(-7));
            simd::setRuntimeDispatch(start);
            whole.inverse(spec.data(), a.data());
            const int steps = stepped.getInverseStepCount();
            for (int s = 0; s < steps; ++s)
            {
                // The pack and the engine's first step on `start`, the rest
                // alternating.
                simd::setRuntimeDispatch(s < 2 ? start : (((s & 1) != 0) != start) && dispatch);
                stepped.inverseStep(s, spec.data(), b.data());
            }
            EXPECT_EQ(std::memcmp(a.data(), b.data(), n * sizeof(T)), 0);
        }
    }
    simd::setRuntimeDispatch(dispatch);
}

DSPARK_TEST(FFTReal_inverse_steps_keep_the_kernel_set_they_begin_on)
{
    checkSteppedInverseKeepsItsKernels<float>();
    checkSteppedInverseKeepsItsKernels<double>();
}

// A twiddled radix-8 pass takes three bits of the transform in one pass over
// the data (the plans of the targets with registers for it use it between
// the first pass and the closing one). Every output against its definition,
// y[q + s(8p + k)] = w^(kp) * sum_r x[q + s(p + r n/8)] w8^(r k), in the
// blocked layout: scalar, at both vector widths and on the dispatched
// kernels, for strides of one block and of several.
template <typename T, typename Kernel>
static void checkTwiddledRadix8With(size_t lanes, Kernel kernel)
{
    using C = std::complex<double>;
    const size_t B = detail::fft::kBlock<T>;
    const double eps = static_cast<double>(std::numeric_limits<T>::epsilon());
    const double pi = 3.14159265358979323846;
    unsigned int rng = 20261117u;
    const auto next = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<double>(rng >> 8) / 8388608.0 - 1.0;
    };
    for (const size_t n : { size_t{ 8 }, size_t{ 16 }, size_t{ 64 } })
    {
        for (const size_t s : { B, 2 * B, 8 * B })
        {
            const size_t total = n * s, n1 = n / 8;
            std::vector<T> x(2 * total), y(2 * total, T(-3)), tw(14 * lanes * n1);
            std::vector<C> in(total);
            for (size_t i = 0; i < total; ++i)
            {
                const size_t at = detail::fft::blockedOffset<T>(i);
                x[at] = static_cast<T>(next());
                x[at + B] = static_cast<T>(next());
                in[i] = C(static_cast<double>(x[at]), static_cast<double>(x[at + B]));
            }
            for (size_t p = 0; p < n1; ++p)
            {
                for (size_t k = 1; k <= 7; ++k)
                {
                    const double a = -2.0 * pi * static_cast<double>(k * p) / static_cast<double>(n);
                    // Each factor as a vector of the kernel's width.
                    T* const at = tw.data() + lanes * (14 * p + 2 * (k - 1));
                    std::fill_n(at, lanes, static_cast<T>(std::cos(a)));
                    std::fill_n(at + lanes, lanes, static_cast<T>(std::sin(a)));
                }
            }
            kernel(x.data(), y.data(), n, s, tw.data());
            double worst = 0.0, peak = 0.0;
            for (size_t q = 0; q < s; ++q)
            {
                for (size_t p = 0; p < n1; ++p)
                {
                    for (size_t k = 0; k < 8; ++k)
                    {
                        C sum(0.0, 0.0);
                        for (size_t r = 0; r < 8; ++r)
                            sum += in[q + s * (p + r * n1)]
                                 * std::polar(1.0, -2.0 * pi * static_cast<double>((r * k) % 8) / 8.0);
                        sum *= std::polar(1.0, -2.0 * pi * static_cast<double>(k * p) / static_cast<double>(n));
                        const size_t at = detail::fft::blockedOffset<T>(q + s * (8 * p + k));
                        worst = std::max({ worst, std::abs(static_cast<double>(y[at]) - sum.real()),
                                           std::abs(static_cast<double>(y[at + B]) - sum.imag()) });
                        peak = std::max(peak, std::abs(sum));
                    }
                }
            }
            EXPECT_TRUE(worst <= 64.0 * eps * peak);
        }
    }
}

template <typename T>
static void checkTwiddledRadix8()
{
    checkTwiddledRadix8With<T>(1, [](const T* x, T* y, size_t n, size_t s, const T* tw) {
        detail::fft::radix8Blocked<T, 1>(x, y, n, s, tw);
    });
    checkTwiddledRadix8With<T>(static_cast<size_t>(detail::fft::kNarrow<T>),
                               [](const T* x, T* y, size_t n, size_t s, const T* tw) {
        detail::fft::radix8Blocked<T, detail::fft::kNarrow<T>>(x, y, n, s, tw);
    });
    checkTwiddledRadix8With<T>(static_cast<size_t>(detail::fft::kWide<T>),
                               [](const T* x, T* y, size_t n, size_t s, const T* tw) {
        detail::fft::radix8Blocked<T, detail::fft::kWide<T>>(x, y, n, s, tw);
    });
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::runtimeDispatchSupported())
    {
        checkTwiddledRadix8With<T>(static_cast<size_t>(detail::fft::avx2::kWide<T>),
                                   [](const T* x, T* y, size_t n, size_t s, const T* tw) {
            detail::fft::avx2::radix8Blocked<T, detail::fft::avx2::kWide<T>>(x, y, n, s, tw);
        });
    }
#endif
}

DSPARK_TEST(FFT_twiddled_radix8_pass_matches_its_definition)
{
    checkTwiddledRadix8<float>();
    checkTwiddledRadix8<double>();
}

// The engine's two work buffers share one allocation and each starts on a
// 64-byte boundary, so no vector of a pass lies across two cache lines. A
// copy places its own buffers: the contents must come along, and a move
// keeps the buffers where they are.
template <typename T>
static void checkWorkBuffers()
{
    using Buffers = detail::fft::WorkBuffers<T>;
    const auto onLine = [](const T* p) { return reinterpret_cast<std::uintptr_t>(p) % 64 == 0; };
    const auto holds = [](const Buffers& buffers, size_t count) {
        bool same = true;
        for (size_t i = 0; i < count; ++i)
            same = same && buffers.first()[i] == static_cast<T>(i + 1)
                        && buffers.second()[i] == -static_cast<T>(i + 1);
        return same;
    };
    for (size_t count : { size_t{ 1 }, size_t{ 4 }, size_t{ 7 }, size_t{ 16 }, size_t{ 100 },
                          size_t{ 512 }, size_t{ 4096 }, size_t{ 65536 } })
    {
        Buffers buffers(count);
        EXPECT_TRUE(onLine(buffers.first()));
        EXPECT_TRUE(onLine(buffers.second()));
        EXPECT_TRUE(buffers.second() >= buffers.first() + count);
        // From 4 KiB per buffer the second starts whole pages after the first.
        if (count * sizeof(T) >= 4096 && (count & (count - 1)) == 0)
        {
            EXPECT_EQ(static_cast<size_t>(buffers.second() - buffers.first()) * sizeof(T) % 4096, size_t{ 0 });
        }
        bool zeroed = true;
        for (size_t i = 0; i < count; ++i)
        {
            zeroed = zeroed && buffers.first()[i] == T(0) && buffers.second()[i] == T(0);
            buffers.first()[i] = static_cast<T>(i + 1);
            buffers.second()[i] = -static_cast<T>(i + 1);
        }
        EXPECT_TRUE(zeroed);

        Buffers copy(buffers);
        EXPECT_TRUE(copy.first() != buffers.first());
        EXPECT_TRUE(onLine(copy.first()));
        EXPECT_TRUE(onLine(copy.second()));
        EXPECT_TRUE(holds(copy, count));

        const T* const place = copy.first();
        Buffers moved(std::move(copy));
        EXPECT_TRUE(moved.first() == place);
        EXPECT_TRUE(holds(moved, count));

        Buffers assigned;
        assigned = buffers;
        EXPECT_TRUE(onLine(assigned.first()));
        EXPECT_TRUE(onLine(assigned.second()));
        EXPECT_TRUE(holds(assigned, count));
        assigned = std::move(moved);
        EXPECT_TRUE(assigned.first() == place);
        EXPECT_TRUE(holds(assigned, count));
        EXPECT_TRUE(holds(buffers, count));
    }
}

DSPARK_TEST(FFT_work_buffers_start_on_cache_lines_and_survive_copies)
{
    checkWorkBuffers<float>();
    checkWorkBuffers<double>();
}

// A transform that inverseStep() left half way lives in the work buffers: a
// copy of the instance must go on from the same values, whichever buffer the
// pass before the copy wrote, and so must the instance it was copied from.
template <typename T>
static void checkSteppedInverseSurvivesACopy()
{
    unsigned int rng = 31337u;
    for (size_t n : { size_t{ 16 }, size_t{ 128 }, size_t{ 1024 }, size_t{ 8192 } })
    {
        std::vector<T> spec(n + 2);
        for (auto& v : spec)
        {
            rng = rng * 1664525u + 1013904223u;
            v = static_cast<T>(static_cast<double>(rng >> 8) / 8388608.0 - 1.0);
        }
        FFTReal<T> whole(n);
        std::vector<T> expected(n), a(n), b(n);
        whole.inverse(spec.data(), expected.data());
        const int steps = whole.getInverseStepCount();
        for (int cut = 1; cut < steps; ++cut)
        {
            FFTReal<T> first(n);
            for (int s = 0; s < cut; ++s)
                first.inverseStep(s, spec.data(), a.data());
            FFTReal<T> second(first);
            for (int s = cut; s < steps; ++s)
            {
                first.inverseStep(s, spec.data(), a.data());
                second.inverseStep(s, spec.data(), b.data());
            }
            EXPECT_EQ(std::memcmp(a.data(), expected.data(), n * sizeof(T)), 0);
            EXPECT_EQ(std::memcmp(b.data(), expected.data(), n * sizeof(T)), 0);
        }
        // A copy is a transform of its own: whole ones give the same values.
        FFTReal<T> copy(whole);
        copy.inverse(spec.data(), a.data());
        EXPECT_EQ(std::memcmp(a.data(), expected.data(), n * sizeof(T)), 0);
    }
}

DSPARK_TEST(FFTReal_inverse_in_steps_goes_on_in_a_copy)
{
    checkSteppedInverseSurvivesACopy<float>();
    checkSteppedInverseSurvivesACopy<double>();
}

// The real transform by lanes (FftKernels.inl) at one lane count, on one copy
// of the kernels, from the smallest size that count takes to 4096 samples:
// the spectrum against the complex transform of the same samples (a route
// that shares nothing with it), the inverse back to the samples, and the
// three forms of the pass tables (each twiddle once, once per lane in the
// short passes, once per lane in all of them) to the same bits.
template <typename T, typename Forward, typename Inverse>
static void checkLaneKernels(size_t lanes, double tolerance, Forward forward, Inverse inverse)
{
    unsigned int rng = 4242u;
    for (size_t n = std::max(4 * lanes, 2 * lanes * lanes); n <= 4096; n *= 2)
    {
        std::vector<T> x(n), back(n), again(n);
        std::vector<double> z(2 * n, 0.0);
        for (size_t i = 0; i < n; ++i)
        {
            rng = rng * 1664525u + 1013904223u;
            x[i] = static_cast<T>(static_cast<double>(rng >> 8) / 8388608.0 - 1.0);
            z[2 * i] = static_cast<double>(x[i]);
        }
        FFTComplex<double> reference(n);
        reference.forward(z.data());

        detail::fft::WorkBuffers<T> work(n);
        // Twiddles kept once, as whole vectors up to 32 points, and as whole
        // vectors everywhere; the first joins its lanes with whole vectors,
        // the others by halves where the vectors have them. Same bits.
        const detail::fft::RealLaneTables<T> once(n, lanes, 0, 0), mixed(n, lanes, 32, n), all(n, lanes, n, n);
        EXPECT_TRUE(!once.plan().halves);
        EXPECT_EQ(all.plan().halves, lanes * sizeof(T) == 32);
        std::vector<T> spec(n + 2, T(-7)), specMixed(n + 2, T(-7)), specAll(n + 2, T(-7));
        forward(once.plan(), x.data(), spec.data(), work.first(), work.second());
        forward(mixed.plan(), x.data(), specMixed.data(), work.first(), work.second());
        forward(all.plan(), x.data(), specAll.data(), work.first(), work.second());
        EXPECT_EQ(std::memcmp(spec.data(), specMixed.data(), (n + 2) * sizeof(T)), 0);
        EXPECT_EQ(std::memcmp(spec.data(), specAll.data(), (n + 2) * sizeof(T)), 0);

        double err = 0.0, ref = 0.0;
        for (size_t k = 0; k <= n / 2; ++k)
        {
            const double dr = static_cast<double>(spec[2 * k]) - z[2 * k];
            const double di = static_cast<double>(spec[2 * k + 1]) - z[2 * k + 1];
            err += dr * dr + di * di;
            ref += z[2 * k] * z[2 * k] + z[2 * k + 1] * z[2 * k + 1];
        }
        EXPECT_LT(std::sqrt(err / ref), tolerance);

        inverse(once.plan(), spec.data(), back.data(), work.first(), work.second());
        inverse(all.plan(), spec.data(), again.data(), work.first(), work.second());
        EXPECT_EQ(std::memcmp(back.data(), again.data(), n * sizeof(T)), 0);
        double worst = 0.0;
        for (size_t i = 0; i < n; ++i)
            worst = std::max(worst, std::abs(static_cast<double>(back[i]) - static_cast<double>(x[i])));
        EXPECT_LT(worst, 10.0 * tolerance);
    }
}

template <typename T>
static void checkLaneKernelsAtEveryWidth(double tolerance)
{
    using Plan = detail::fft::RealPlan<T>;
    const auto forward = [](const Plan& p, const T* time, T* freq, T* a, T* b) {
        detail::fft::realForward(p, time, freq, a, b);
    };
    const auto inverse = [](const Plan& p, const T* freq, T* time, T* a, T* b) {
        detail::fft::realInverse(p, freq, time, a, b);
    };
    if (detail::fft::kWide<T> > 1)
        checkLaneKernels<T>(static_cast<size_t>(detail::fft::kWide<T>), tolerance, forward, inverse);
    if (detail::fft::kNarrow<T> > 1 && detail::fft::kNarrow<T> != detail::fft::kWide<T>)
        checkLaneKernels<T>(static_cast<size_t>(detail::fft::kNarrow<T>), tolerance, forward, inverse);
#if defined(DSPARK_SIMD_DISPATCH_AVX2)
    if (simd::isRuntimeDispatchActive())
    {
        const auto forwardWide = [](const Plan& p, const T* time, T* freq, T* a, T* b) {
            detail::fft::avx2::realForward(p, time, freq, a, b);
        };
        const auto inverseWide = [](const Plan& p, const T* freq, T* time, T* a, T* b) {
            detail::fft::avx2::realInverse(p, freq, time, a, b);
        };
        checkLaneKernels<T>(static_cast<size_t>(detail::fft::avx2::kWide<T>), tolerance, forwardWide, inverseWide);
        checkLaneKernels<T>(static_cast<size_t>(detail::fft::avx2::kNarrow<T>), tolerance, forwardWide, inverseWide);
    }
#endif
}

DSPARK_TEST(FFTReal_lane_kernels_match_the_complex_transform_at_every_width)
{
    checkLaneKernelsAtEveryWidth<float>(2e-6);
    checkLaneKernelsAtEveryWidth<double>(4e-15);
}

// The step that joins the lanes transposes W vectors (lane k of each into
// vector k), and the last inverse pass takes c - a b in one operation: both
// as written, at every width of the build's baseline (the dispatched copy's
// vectors only exist inside its own code; the kernel test above runs them).
template <typename O, typename T, int W>
static void checkTransposeAndNegatedProduct()
{
    T rows[8][8] = {}, out[8] = {};
    typename O::V v[W];
    for (int j = 0; j < W; ++j)
    {
        for (int k = 0; k < W; ++k) rows[j][k] = static_cast<T>(10 * j + k);
        v[j] = O::load(rows[j]);
    }
    O::transpose(v);
    bool transposed = true;
    for (int k = 0; k < W; ++k)
    {
        O::store(out, v[k]);
        for (int j = 0; j < W; ++j) transposed = transposed && out[j] == rows[j][k];
    }
    EXPECT_TRUE(transposed);

    T a[8] = {}, b[8] = {}, c[8] = {};
    for (int j = 0; j < W; ++j)
    {
        a[j] = static_cast<T>(j + 1);
        b[j] = static_cast<T>(3 - j);
        c[j] = static_cast<T>(100 + j);
    }
    O::store(out, O::nmadd(O::load(a), O::load(b), O::load(c)));
    bool product = true;
    for (int j = 0; j < W; ++j) product = product && out[j] == c[j] - a[j] * b[j];
    EXPECT_TRUE(product);
}

DSPARK_TEST(FFT_vectors_transpose_their_lanes_and_subtract_a_product)
{
    checkTransposeAndNegatedProduct<simd::Vec<float, 1>, float, 1>();
    checkTransposeAndNegatedProduct<simd::Vec<double, 1>, double, 1>();
    checkTransposeAndNegatedProduct<simd::Vec<float, simd::kVecWidth<float>>, float, simd::kVecWidth<float>>();
    checkTransposeAndNegatedProduct<simd::Vec<double, simd::kVecWidth<double>>, double, simd::kVecWidth<double>>();
    checkTransposeAndNegatedProduct<simd::Vec<float, simd::kVecNarrowWidth<float>>, float,
                                    simd::kVecNarrowWidth<float>>();
    checkTransposeAndNegatedProduct<simd::Vec<double, simd::kVecNarrowWidth<double>>, double,
                                    simd::kVecNarrowWidth<double>>();
}

// A mask keeps a lane or clears it to +0 (keep(), and keepNot() the other
// way round) and leaves a lane or flips its sign bit (negateUnless()): bit
// for bit what select() gives with a zero and the negation, signed zeros
// included, for every split of the lanes. Widths of the build's baseline with
// masks (more than one lane).
template <typename O, typename T, int W>
static void checkMaskedLanes()
{
    if constexpr (W > 1)
    {
        using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr Bits kSign = Bits(1) << (8 * sizeof(T) - 1);
        const auto bits = [](T x) noexcept {
            Bits b = 0;
            std::memcpy(&b, &x, sizeof(T));
            return b;
        };
        const T values[4] = { static_cast<T>(1.5), static_cast<T>(-2.25), static_cast<T>(0.0),
                              -static_cast<T>(0.0) };
        bool ok = true;
        for (int split = 0; split <= W; ++split)
        {
            T a[8] = {}, index[8] = {}, kept[8] = {}, dropped[8] = {}, flipped[8] = {}, chosen[8] = {};
            for (int j = 0; j < W; ++j)
            {
                a[j] = values[(j + split) & 3];
                index[j] = static_cast<T>(j);
            }
            const auto m = O::lt(O::load(index), O::set1(static_cast<T>(split)));   // lanes below split
            O::store(kept, O::keep(m, O::load(a)));
            O::store(dropped, O::keepNot(m, O::load(a)));
            O::store(flipped, O::negateUnless(m, O::load(a)));
            O::store(chosen, O::select(m, O::load(a), O::set1(static_cast<T>(0.0))));
            for (int j = 0; j < W; ++j)
            {
                const bool set = j < split;
                ok = ok && bits(kept[j]) == (set ? bits(a[j]) : Bits(0)) && bits(kept[j]) == bits(chosen[j]);
                ok = ok && bits(dropped[j]) == (set ? Bits(0) : bits(a[j]));
                ok = ok && bits(flipped[j]) == (set ? bits(a[j]) : (bits(a[j]) ^ kSign));
            }
        }
        EXPECT_TRUE(ok);
    }
}

DSPARK_TEST(SIMD_vectors_keep_clear_and_flip_lanes_by_a_mask)
{
    checkMaskedLanes<simd::Vec<float, simd::kVecWidth<float>>, float, simd::kVecWidth<float>>();
    checkMaskedLanes<simd::Vec<double, simd::kVecWidth<double>>, double, simd::kVecWidth<double>>();
    checkMaskedLanes<simd::Vec<float, simd::kVecNarrowWidth<float>>, float, simd::kVecNarrowWidth<float>>();
    checkMaskedLanes<simd::Vec<double, simd::kVecNarrowWidth<double>>, double, simd::kVecNarrowWidth<double>>();
}

// Along a vector of 32 bytes the step that joins the lanes holds the bins of
// a group in the order that taking interleaved pairs apart leaves when no
// value crosses the 128-bit halves (RealPlan::laneBin()), and its loads and
// stores work by halves in that order: each one as written, on the
// baseline's widest vectors where they have those operations (a build for
// AVX; the dispatched copy's run through the kernel test above).
template <typename O, typename T, int W>
static void checkHalfWiseVectors()
{
    using Plan = detail::fft::RealPlan<T>;
    const size_t w = static_cast<size_t>(W), h = w / 2;
    T pairs[16] = {}, re[8] = {}, im[8] = {}, back[16] = {};
    for (size_t k = 0; k < w; ++k)
    {
        pairs[2 * k] = static_cast<T>(10 * k + 1);
        pairs[2 * k + 1] = static_cast<T>(10 * k + 2);
    }
    typename O::V r, m;
    O::loadDeinterleaveInLane(pairs, r, m);
    O::store(re, r);
    O::store(im, m);
    bool rising = true;
    for (size_t p = 0; p < w; ++p)
    {
        const size_t bin = Plan::laneBin(w, p, true);
        rising = rising && re[p] == pairs[2 * bin] && im[p] == pairs[2 * bin + 1];
    }
    EXPECT_TRUE(rising);
    O::storeInterleave2InLane(back, r, m);
    EXPECT_EQ(std::memcmp(back, pairs, 2 * w * sizeof(T)), 0);

    O::loadDeinterleaveReversedInLane(pairs, r, m);
    O::store(re, r);
    O::store(im, m);
    bool falling = true;
    for (size_t p = 0; p < w; ++p)
    {
        const size_t bin = w - 1 - Plan::laneBin(w, p, true);
        falling = falling && re[p] == pairs[2 * bin] && im[p] == pairs[2 * bin + 1];
    }
    EXPECT_TRUE(falling);
    std::fill(back, back + 16, T(0));
    O::storeInterleave2ReversedInLane(back, r, m);
    EXPECT_EQ(std::memcmp(back, pairs, 2 * w * sizeof(T)), 0);

    // Two runs of W/2 values make a vector, and a vector goes back to two.
    T low[4] = {}, high[4] = {}, lowBack[4] = {}, highBack[4] = {};
    for (size_t k = 0; k < h; ++k)
    {
        low[k] = static_cast<T>(k + 1);
        high[k] = static_cast<T>(k + 51);
    }
    const typename O::V both = O::loadHalves(low, high);
    O::store(re, both);
    bool halves = true;
    for (size_t k = 0; k < h; ++k) halves = halves && re[k] == low[k] && re[h + k] == high[k];
    O::storeHalves(lowBack, highBack, both);
    for (size_t k = 0; k < h; ++k) halves = halves && lowBack[k] == low[k] && highBack[k] == high[k];
    EXPECT_TRUE(halves);

    // Vector g + a of each group of W/2 receives lane a of the group's
    // vectors in its first half and lane a + W/2 in its second.
    T rows[8][8] = {};
    typename O::V v[W];
    for (size_t j = 0; j < w; ++j)
    {
        for (size_t k = 0; k < w; ++k) rows[j][k] = static_cast<T>(10 * j + k);
        v[j] = O::load(rows[j]);
    }
    O::transposeHalves(v);
    bool transposed = true;
    for (size_t g = 0; g < w; g += h)
        for (size_t a = 0; a < h; ++a)
        {
            O::store(re, v[g + a]);
            for (size_t k = 0; k < h; ++k)
                transposed = transposed && re[k] == rows[g + k][a] && re[h + k] == rows[g + k][a + h];
        }
    EXPECT_TRUE(transposed);
}

template <typename T>
static void checkHalfWiseVectorsOf()
{
    constexpr int W = simd::kVecWidth<T>;
    using O = simd::Vec<T, W>;
    if constexpr (requires { &O::transposeHalves; })
        checkHalfWiseVectors<O, T, W>();
}

DSPARK_TEST(FFT_vectors_of_32_bytes_keep_the_lane_join_within_their_halves)
{
    using F = detail::fft::RealPlan<float>;
    using D = detail::fft::RealPlan<double>;
    const size_t eight[8] = { 0, 1, 4, 5, 2, 3, 6, 7 }, four[4] = { 0, 2, 1, 3 };
    bool order = true;
    for (size_t p = 0; p < 8; ++p) order = order && F::laneBin(8, p, true) == eight[p] && F::laneBin(8, p, false) == p;
    for (size_t p = 0; p < 4; ++p) order = order && D::laneBin(4, p, true) == four[p] && D::laneBin(4, p, false) == p;
    EXPECT_TRUE(order);
    // Only vectors of 32 bytes have halves, and only up to the reach.
    EXPECT_TRUE(F::halvesFor(1024, 8, 1024) && D::halvesFor(1024, 4, 1024));
    EXPECT_TRUE(!F::halvesFor(2048, 8, 1024) && !D::halvesFor(2048, 4, 1024));
    EXPECT_TRUE(!F::halvesFor(1024, 4, 1024) && !D::halvesFor(1024, 2, 1024) && !D::halvesFor(1024, 8, 1024));
    checkHalfWiseVectorsOf<float>();
    checkHalfWiseVectorsOf<double>();
}

// A real signal has no imaginary part at DC or at Nyquist: the inverse takes
// those two values as zero, whatever they hold, on either kernel set.
template <typename T>
static void checkInverseSkipsTheRealBinsImaginaryParts()
{
    unsigned int rng = 97531u;
    for (size_t n = 4; n <= 4096; n *= 2)
    {
        std::vector<T> spec(n + 2), a(n), b(n, T(-7));
        for (auto& v : spec)
        {
            rng = rng * 1664525u + 1013904223u;
            v = static_cast<T>(static_cast<double>(rng >> 8) / 8388608.0 - 1.0);
        }
        spec[1] = T(0);
        spec[n + 1] = T(0);
        std::vector<T> dirty(spec);
        dirty[1] = std::numeric_limits<T>::quiet_NaN();
        dirty[n + 1] = std::numeric_limits<T>::infinity();
        FFTReal<T> fft(n);
        fft.inverse(spec.data(), a.data());
        fft.inverse(dirty.data(), b.data());
        EXPECT_EQ(std::memcmp(a.data(), b.data(), n * sizeof(T)), 0);
    }
}

DSPARK_TEST(FFTReal_inverse_ignores_the_imaginary_parts_of_dc_and_nyquist)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    for (const bool wide : { false, true })
    {
        simd::setRuntimeDispatch(wide && dispatch);
        checkInverseSkipsTheRealBinsImaginaryParts<float>();
        checkInverseSkipsTheRealBinsImaginaryParts<double>();
    }
    simd::setRuntimeDispatch(dispatch);
}

// Callers size their schedules from getInverseStepCount() once: the count
// belongs to the object and does not follow the kernel set in use, and the
// steps of a set whose transform has fewer passes still end in the samples.
DSPARK_TEST(FFTReal_inverse_step_count_does_not_follow_the_kernel_set)
{
    const bool dispatch = simd::isRuntimeDispatchActive();
    unsigned int rng = 1357u;
    for (size_t n = 4; n <= 16384; n *= 2)
    {
        FFTReal<double> whole(n), stepped(n);
        simd::setRuntimeDispatch(false);
        const int steps = stepped.getInverseStepCount();
        simd::setRuntimeDispatch(dispatch);
        EXPECT_EQ(stepped.getInverseStepCount(), steps);

        std::vector<double> spec(n + 2), a(n), b(n, -7.0);
        for (auto& v : spec)
        {
            rng = rng * 1664525u + 1013904223u;
            v = static_cast<double>(rng >> 8) / 8388608.0 - 1.0;
        }
        for (const bool wide : { false, true })
        {
            simd::setRuntimeDispatch(wide && dispatch);
            whole.inverse(spec.data(), a.data());
            for (int s = 0; s < steps; ++s)
                stepped.inverseStep(s, spec.data(), b.data());
            EXPECT_EQ(std::memcmp(a.data(), b.data(), n * sizeof(double)), 0);
        }
    }
    simd::setRuntimeDispatch(dispatch);
}

// ============================================================================
// WindowFunctions
// ============================================================================

DSPARK_TEST(Window_Hann_symmetric)
{
    constexpr int N = 256;
    std::vector<float> win(N);
    WindowFunctions<float>::hann(win.data(), N, false); // Symmetric (not periodic)

    for (int i = 0; i < N / 2; ++i)
        EXPECT_NEAR(win[i], win[N - 1 - i], 1e-6f);
}

DSPARK_TEST(Window_Hann_endpoints)
{
    constexpr int N = 256;
    std::vector<float> win(N);
    WindowFunctions<float>::hann(win.data(), N, false);

    // Endpoints should be near zero
    EXPECT_NEAR(win[0], 0.0f, 0.01f);
    EXPECT_NEAR(win[N - 1], 0.0f, 0.01f);
}

DSPARK_TEST(Window_Hann_center_near_one)
{
    constexpr int N = 256;
    std::vector<float> win(N);
    WindowFunctions<float>::hann(win.data(), N, false);

    // Center should be near 1.0
    EXPECT_GT(win[N / 2], 0.95f);
}

DSPARK_TEST(Window_Rectangular_all_ones)
{
    constexpr int N = 64;
    std::vector<float> win(N);
    WindowFunctions<float>::rectangular(win.data(), N);

    for (int i = 0; i < N; ++i)
        EXPECT_NEAR(win[i], 1.0f, 1e-6f);
}

DSPARK_TEST(Window_Blackman_symmetric)
{
    constexpr int N = 128;
    std::vector<float> win(N);
    WindowFunctions<float>::blackman(win.data(), N, false);

    for (int i = 0; i < N / 2; ++i)
        EXPECT_NEAR(win[i], win[N - 1 - i], 1e-5f);
}

// The symmetric Kaiser window's endpoints equal 1/I0(beta) exactly (x = +-1
// makes the numerator I0(0) = 1) and its centre equals 1. Checking the
// endpoints against tabulated I0 values pins the whole Bessel series -- the
// engine behind every Kaiser FIR design in the framework (Oversampling,
// Resampler, FIRFilter). References: I0(1) = 1.2660658777520084,
// I0(2) = 2.2795853023360673, I0(5) = 27.239871823604450.
DSPARK_TEST(Window_Kaiser_endpoints_match_bessel_reference)
{
    struct Case { double beta; double i0; };
    const Case cases[] = {
        { 1.0, 1.2660658777520084 },
        { 2.0, 2.2795853023360673 },
        { 5.0, 27.239871823604450 },
    };

    constexpr int N = 33; // odd: exact centre sample
    for (const auto& c : cases)
    {
        std::vector<double> win(N);
        WindowFunctions<double>::kaiser(win.data(), N, c.beta, false);

        EXPECT_NEAR(win[0],     1.0 / c.i0, 1e-12);
        EXPECT_NEAR(win[N - 1], 1.0 / c.i0, 1e-12);
        EXPECT_NEAR(win[N / 2], 1.0, 1e-12);

        // float path goes through the same double engine
        std::vector<float> winF(N);
        WindowFunctions<float>::kaiser(winF.data(), N, static_cast<float>(c.beta), false);
        EXPECT_NEAR(winF[0], static_cast<float>(1.0 / c.i0), 1e-7f);
    }
}

// Periodic Hann is exactly COLA at 50% overlap: w[i] + w[i + N/2] == 1 for
// every i. This is the property STFT processors (SpectralProcessor,
// PitchShifter) build on; the symmetric variant does NOT satisfy it, which is
// why periodic is the default.
DSPARK_TEST(Window_Hann_periodic_is_COLA_at_half_overlap)
{
    constexpr int N = 512;
    std::vector<float> win(N);
    WindowFunctions<float>::hann(win.data(), N, true);

    for (int i = 0; i < N / 2; ++i)
        EXPECT_NEAR(win[i] + win[i + N / 2], 1.0f, 1e-6f);
}

// Periodic cosine-sum windows have ANALYTIC gains: the cosine terms average
// to zero over a full period, so coherent gain == a0 and the energy gain
// follows from the sum of squared coefficients (Hann: sqrt(0.25 + 0.125)).
DSPARK_TEST(Window_gains_match_analytic_values)
{
    constexpr int N = 1024;
    std::vector<float> win(N);
    WindowFunctions<float>::hann(win.data(), N, true);

    EXPECT_NEAR(WindowFunctions<float>::coherentGain(win.data(), N), 0.5f, 1e-6f);
    EXPECT_NEAR(WindowFunctions<float>::energyGain(win.data(), N),
                0.61237244f /* sqrt(3/8) */, 1e-6f);

    WindowFunctions<float>::blackman(win.data(), N, true);
    EXPECT_NEAR(WindowFunctions<float>::coherentGain(win.data(), N), 0.42f, 1e-6f);
}

// The flat-top window's reason to exist: a tone at the WORST-CASE frequency
// (exactly between two bins) still reads its true amplitude from the peak bin
// after coherent-gain calibration. Hann loses ~1.4 dB there (scallop loss);
// flat-top must stay within 0.02 dB.
DSPARK_TEST(Window_flattop_amplitude_accurate_off_bin)
{
    constexpr int N = 1024;
    FFTReal<float> fft(N);

    std::vector<float> win(N), sig(N), freq(fft.getFrequencyDomainSize());
    WindowFunctions<float>::flatTop(win.data(), N, true);
    const float cg = WindowFunctions<float>::coherentGain(win.data(), N);

    constexpr float amp = 0.5f;
    const float bin = 100.5f; // worst case: halfway between bins
    for (int i = 0; i < N; ++i)
        sig[i] = amp * std::cos(2.0f * 3.14159265f * bin * static_cast<float>(i) / N);

    WindowFunctions<float>::apply(sig.data(), win.data(), N);
    fft.forward(sig.data(), freq.data());

    float peak = 0.0f;
    for (int k = 1; k < N / 2; ++k)
    {
        const float re = freq[2 * k], im = freq[2 * k + 1];
        peak = std::max(peak, std::sqrt(re * re + im * im));
    }

    const float measured = peak * 2.0f / (static_cast<float>(N) * cg);
    const float errDb = 20.0f * std::log10(measured / amp);
    EXPECT_NEAR(errDb, 0.0f, 0.02f);
}

// ============================================================================
// Convolver
// ============================================================================

DSPARK_TEST(Convolver_identity_IR)
{
    // Convolving with a unit impulse [1, 0, 0, ...] should return the original signal
    // Note: overlap-save has blockSize latency - first block fills the pipeline
    constexpr int blockSize = 256;
    constexpr int irLen = 1;
    float ir[1] = { 1.0f };

    Convolver<float> conv;
    conv.prepare(blockSize, ir, irLen);

    std::vector<float> input(blockSize);
    generateSine(input.data(), blockSize, 440.0f, 44100.0f);

    std::vector<float> output(blockSize);

    // First block fills pipeline (output is latency)
    conv.process(input.data(), output.data(), blockSize);

    // Second block: feed same signal, now output should match the first input
    std::vector<float> input2(blockSize);
    generateSine(input2.data(), blockSize, 440.0f, 44100.0f, 1.0f);
    conv.process(input2.data(), output.data(), blockSize);

    // Output should match the first input (delayed by one block)
    float errSum = 0.0f;
    float sigSum = 0.0f;
    for (int i = 0; i < blockSize; ++i)
    {
        float err = output[i] - input[i];
        errSum += err * err;
        sigSum += input[i] * input[i];
    }
    float snr = -10.0f * std::log10(errSum / (sigSum + 1e-30f));
    EXPECT_GT(snr, 40.0f);
}

DSPARK_TEST(Convolver_silence_in_silence_out)
{
    constexpr int blockSize = 256;
    float ir[] = { 0.5f, 0.3f, 0.2f };

    Convolver<float> conv;
    conv.prepare(blockSize, ir, 3);

    std::vector<float> input(blockSize, 0.0f);
    std::vector<float> output(blockSize);
    conv.process(input.data(), output.data(), blockSize);

    EXPECT_SILENT(output.data(), blockSize, 1e-8f);
}

DSPARK_TEST(Convolver_impulse_reproduces_IR)
{
    // Input = impulse -> output should equal IR (delayed by blockSize due to overlap-save)
    constexpr int blockSize = 256;
    float ir[] = { 1.0f, 0.5f, 0.25f, 0.125f };
    constexpr int irLen = 4;

    Convolver<float> conv;
    conv.prepare(blockSize, ir, irLen);

    std::vector<float> input(blockSize, 0.0f);
    input[0] = 1.0f; // Impulse

    std::vector<float> output(blockSize);
    // First block: fills pipeline
    conv.process(input.data(), output.data(), blockSize);

    // Second block: silence input, get the delayed impulse response
    std::vector<float> silence(blockSize, 0.0f);
    conv.process(silence.data(), output.data(), blockSize);

    // The IR should appear at the start of this block
    for (int i = 0; i < irLen; ++i)
        EXPECT_NEAR(output[i], ir[i], 0.01f);
}

// Direct null test of the uniform partitioned convolver: a random 1000-sample
// IR (4 partitions at block 256) against a double-precision direct
// convolution, streamed with VARIABLE call lengths that cross block
// boundaries (including runs longer than the block size -- the documented
// "arbitrary lengths" contract, previously only exercised indirectly through
// ZeroLatencyConvolver).
DSPARK_TEST(Convolver_nulls_against_direct_convolution)
{
    constexpr int blockSize = 256;
    constexpr int irLen = 1000;
    constexpr int total = 6144;

    std::vector<float> ir(irLen), sig(total);
    unsigned int rng = 0x1234ABCDu;
    auto frand = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) / 8388608.0f - 1.0f;
    };
    for (auto& v : ir)  v = frand() * 0.5f;
    for (auto& v : sig) v = frand();

    Convolver<float> conv;
    conv.prepare(blockSize, ir.data(), irLen);
    const int latency = conv.getLatency();

    std::vector<float> out(total, 0.0f);
    int pos = 0;
    while (pos < total)
    {
        rng = rng * 1664525u + 1013904223u;
        int bs = 1 + static_cast<int>(rng % 384u); // 1..384 (can exceed blockSize)
        if (bs > total - pos) bs = total - pos;
        conv.process(sig.data() + pos, out.data() + pos, bs);
        pos += bs;
    }

    double errSum = 0.0, refSum = 0.0;
    for (int n = 0; n + latency < total; ++n)
    {
        double ref = 0.0;
        const int kMax = std::min(irLen - 1, n);
        for (int k = 0; k <= kMax; ++k)
            ref += static_cast<double>(ir[static_cast<size_t>(k)])
                 * static_cast<double>(sig[static_cast<size_t>(n - k)]);
        const double e = static_cast<double>(out[static_cast<size_t>(n + latency)]) - ref;
        errSum += e * e;
        refSum += ref * ref;
    }
    const float snrDb = static_cast<float>(-10.0 * std::log10(errSum / (refSum + 1e-30)));
    EXPECT_GT(snrDb, 90.0f);

    // In-place contract: process(data, data, n) must be bit-identical to the
    // out-of-place path (same code, same order).
    Convolver<float> convA, convB;
    convA.prepare(blockSize, ir.data(), irLen);
    convB.prepare(blockSize, ir.data(), irLen);
    std::vector<float> inPlace(sig), outB(total, 0.0f);
    for (int p = 0; p < total; p += blockSize)
    {
        convA.processInPlace(inPlace.data() + p, blockSize);
        convB.process(sig.data() + p, outB.data() + p, blockSize);
    }
    float maxDiff = 0.0f;
    for (int n = 0; n < total; ++n)
        maxDiff = std::max(maxDiff, std::abs(inPlace[static_cast<size_t>(n)] - outB[static_cast<size_t>(n)]));
    EXPECT_EQ(maxDiff, 0.0f);
}

// ============================================================================
// Hilbert
// ============================================================================

DSPARK_TEST(Hilbert_envelope_constant_for_sine)
{
    Hilbert<float> h;
    h.prepare(48000.0);

    // Warmup: allpass filters need settling time
    for (int i = 0; i < 8192; ++i)
    {
        float in = std::sin(twoPi<float> * 1000.0f * static_cast<float>(i) / 48000.0f);
        (void)h.process(in);
    }

    // Measure envelope: sqrt(real^2 + imag^2) should be approximately constant
    float minEnv = 10.0f, maxEnv = 0.0f;
    for (int i = 8192; i < 48000; ++i)
    {
        float in = std::sin(twoPi<float> * 1000.0f * static_cast<float>(i) / 48000.0f);
        auto [r, im] = h.process(in);
        float env = std::sqrt(r * r + im * im);
        if (env < minEnv) minEnv = env;
        if (env > maxEnv) maxEnv = env;
    }

    // The 191-tap windowed-sinc FIR Hilbert is essentially flat at 1 kHz, so the
    // analytic envelope sqrt(real^2 + imag^2) should be near-constant.
    float ratio = maxEnv / (minEnv + 1e-10f);
    EXPECT_LT(ratio, 1.05f); // < 5% ripple (measured ~0.03% for the FIR design at 1 kHz)
    EXPECT_GT(minEnv, 0.9f);  // Close to unity for a unit-amplitude sine
}

DSPARK_TEST(Hilbert_no_NaN)
{
    Hilbert<float> h;
    h.prepare(44100.0);

    for (int i = 0; i < 8192; ++i)
    {
        float in = std::sin(twoPi<float> * 440.0f * static_cast<float>(i) / 44100.0f);
        auto [r, im] = h.process(in);
        EXPECT_FALSE(std::isnan(r));
        EXPECT_FALSE(std::isnan(im));
    }
}

DSPARK_TEST(Hilbert_real_branch_is_exact_delayed_input)
{
    // The alignment contract a caller mixing the analytic pair against a dry
    // path relies on: real[n] == x[n - getLatencySamples()] BIT-exactly.
    Hilbert<float> h;
    h.prepare(48000.0);
    const int lat = Hilbert<float>::getLatencySamples();

    std::vector<float> x(2048);
    uint32_t rng = 777u;
    for (auto& v : x)
    {
        rng = rng * 1664525u + 1013904223u;
        v = static_cast<float>(rng >> 8) / static_cast<float>(1u << 24) - 0.5f;
    }

    for (int n = 0; n < 2048; ++n)
    {
        auto [re, im] = h.process(x[static_cast<size_t>(n)]);
        (void)im;
        const float expected = (n >= lat) ? x[static_cast<size_t>(n - lat)] : 0.0f;
        EXPECT_TRUE(re == expected);
    }
}

// The zero-latency IIR pair: in quadrature from 20 Hz up to 20 kHz at every
// supported rate (the analytic magnitude of a tone stays flat to 0.15 % peak
// to peak), imag lags real like the Hilbert transform, and the block path is
// bit-identical to the per-sample one.
DSPARK_TEST(HilbertIIR_is_in_quadrature_from_20_hz_at_every_rate)
{
    for (double fs : { 44100.0, 96000.0, 192000.0 })
    {
        for (double f : { 20.0, 100.0, 1000.0, 10000.0, 19000.0 })
        {
            HilbertIIR<double> h;
            const int n = static_cast<int>(fs);
            double lo = 1e9, hi = 0.0, lastAngle = 0.0;
            int backwards = 0;
            for (int i = 0; i < n; ++i)
            {
                const auto r = h.process(std::cos(twoPi<double> * f * i / fs));
                const double m = std::sqrt(r.real * r.real + r.imag * r.imag);
                const double angle = std::atan2(r.imag, r.real);
                if (i > n / 2)
                {
                    lo = std::min(lo, m);
                    hi = std::max(hi, m);
                    double d = angle - lastAngle;
                    if (d > pi<double>) d -= twoPi<double>;
                    if (d < -pi<double>) d += twoPi<double>;
                    if (d <= 0.0) ++backwards;
                }
                lastAngle = angle;
            }
            EXPECT_LT((hi - lo) / hi, 1.5e-3);
            EXPECT_EQ(backwards, 0);
        }
    }

    HilbertIIR<float> a, b;
    std::vector<float> x(1000), block(1000);
    for (int i = 0; i < 1000; ++i) x[static_cast<size_t>(i)] = std::sin(0.05f * i) * std::exp(-0.002f * i) + 0.1f * std::cos(1.3f * i);
    b.magnitudeBlock(x.data(), block.data(), 1000);
    int mismatches = 0;
    for (int i = 0; i < 1000; ++i)
        if (a.magnitude(x[static_cast<size_t>(i)]) != block[static_cast<size_t>(i)]) ++mismatches;
    EXPECT_EQ(mismatches, 0);
}

DSPARK_TEST(Hilbert_block_matches_per_sample_and_dc_rejection)
{
    // processBlock must be bit-identical to the per-sample path.
    Hilbert<float> blk, ref;
    blk.prepare(48000.0);
    ref.prepare(48000.0);

    std::vector<float> in(1024), outR(1024), outI(1024);
    for (int i = 0; i < 1024; ++i)
        in[static_cast<size_t>(i)] =
            std::sin(0.29f * static_cast<float>(i)) * 0.7f;

    blk.processBlock(std::span<const float>(in),
                     std::span<float>(outR), std::span<float>(outI));
    for (int i = 0; i < 1024; ++i)
    {
        auto [re, im] = ref.process(in[static_cast<size_t>(i)]);
        EXPECT_TRUE(outR[static_cast<size_t>(i)] == re);
        EXPECT_TRUE(outI[static_cast<size_t>(i)] == im);
    }

    // Antisymmetric (Type III) kernel: DC input produces ~zero quadrature.
    Hilbert<float> dc;
    dc.prepare(48000.0);
    float maxImag = 0.0f;
    for (int i = 0; i < 1000; ++i)
    {
        auto [re, im] = dc.process(1.0f);
        (void)re;
        if (i > 400) maxImag = std::max(maxImag, std::abs(im)); // after fill
    }
    EXPECT_LT(maxImag, 1e-5f);
}

// ============================================================================
// Resampler
// ============================================================================

DSPARK_TEST(Resampler_44100_to_48000_roundtrip)
{
    constexpr int N = 4096;
    std::vector<float> input(N);
    generateSine(input.data(), N, 440.0f, 44100.0f);

    // Upsample 44100 -> 48000
    Resampler<float> up;
    up.prepare(44100.0, 48000.0, Resampler<float>::Quality::High);
    auto upsampled = up.process(input.data(), N);

    // Downsample 48000 -> 44100
    Resampler<float> down;
    down.prepare(48000.0, 44100.0, Resampler<float>::Quality::High);
    auto output = down.process(upsampled.data(), static_cast<int>(upsampled.size()));

    // The sinc filters introduce group delay. Use cross-correlation to find alignment.
    int outLen = static_cast<int>(output.size());
    int bestOffset = 0;
    float bestCorr = -1.0f;
    int compareLen = std::min(outLen, N) - 200;

    if (compareLen > 200)
    {
        for (int offset = 0; offset < 100; ++offset)
        {
            float c = correlation(input.data() + 100, output.data() + 100 + offset,
                                  compareLen - 100);
            if (c > bestCorr) { bestCorr = c; bestOffset = offset; }
        }

        // After alignment, measure SNR
        float errSum = 0.0f, sigSum = 0.0f;
        for (int i = 200; i < 200 + compareLen / 2; ++i)
        {
            int j = i + bestOffset;
            if (j >= outLen) break;
            float err = output[j] - input[i];
            errSum += err * err;
            sigSum += input[i] * input[i];
        }
        float snrDb = -10.0f * std::log10(errSum / (sigSum + 1e-30f));
        EXPECT_GT(snrDb, 20.0f); // At least 20 dB SNR after aligned round-trip
        EXPECT_GT(bestCorr, 0.9f); // High correlation
    }
}

DSPARK_TEST(Resampler_same_rate_passthrough)
{
    constexpr int N = 512;
    std::vector<float> input(N);
    generateSine(input.data(), N, 440.0f, 44100.0f);

    Resampler<float> r;
    r.prepare(44100.0, 44100.0, Resampler<float>::Quality::Normal);
    auto output = r.process(input.data(), N);

    // Same rate should produce nearly identical output (within filter latency)
    EXPECT_TRUE(static_cast<int>(output.size()) >= N - 10);
}

DSPARK_TEST(Resampler_multichannel_AudioBufferView)
{
    constexpr int N = 1024;
    auto s = spec(44100.0, N, 2);

    Resampler<float> r;
    r.prepare(s, 48000.0, Resampler<float>::Quality::Normal);

    auto inBuf = makeBuffer(2, N);
    generateSine(inBuf.ch(0), N, 440.0f, 44100.0f);
    generateSine(inBuf.ch(1), N, 880.0f, 44100.0f);

    int maxOut = r.getMaxOutputSamples(N);
    auto outBuf = makeBuffer(2, maxOut);

    int produced = r.processBlock(inBuf.view(), outBuf.view());

    EXPECT_GT(produced, 0);
    // Expected: ~1024 * (48000/44100) ~ 1115
    EXPECT_NEAR(produced, 1115, 5);

    // Check output has signal on both channels
    float e0 = 0.0f, e1 = 0.0f;
    for (int i = 64; i < produced; ++i)
    {
        e0 += outBuf.ch(0)[i] * outBuf.ch(0)[i];
        e1 += outBuf.ch(1)[i] * outBuf.ch(1)[i];
    }
    EXPECT_GT(e0, 10.0f);
    EXPECT_GT(e1, 10.0f);
}

namespace {

// Least-squares fit of a sin/cos pair at frequency f over x[n0..n0+len).
// Returns the amplitude; optionally subtracts the fitted component in place.
// Fit-and-subtract measures residuals far below any window's leakage floor.
double resamplerFitTone(std::vector<double>& x, int n0, int len,
                        double f, double fs, bool subtract)
{
    double sss = 0, scc = 0, ssc = 0, sxs = 0, sxc = 0;
    const double w = 2.0 * 3.14159265358979323846 * f / fs;
    for (int i = 0; i < len; ++i)
    {
        const double ph = w * (n0 + i);
        const double s = std::sin(ph), c = std::cos(ph);
        sss += s * s; scc += c * c; ssc += s * c;
        sxs += x[static_cast<size_t>(n0 + i)] * s;
        sxc += x[static_cast<size_t>(n0 + i)] * c;
    }
    const double det = sss * scc - ssc * ssc;
    if (std::abs(det) < 1e-12) return 0.0;
    const double a = (sxs * scc - sxc * ssc) / det;
    const double b = (sxc * sss - sxs * ssc) / det;
    if (subtract)
        for (int i = 0; i < len; ++i)
        {
            const double ph = w * (n0 + i);
            x[static_cast<size_t>(n0 + i)] -= a * std::sin(ph) + b * std::cos(ph);
        }
    return std::sqrt(a * a + b * b);
}

// Streams a tone through a fresh resampler, returns the output as double.
std::vector<double> resamplerStreamTone(double srcRate, double dstRate,
                                        Resampler<float>::Quality q,
                                        double toneHz, int n)
{
    std::vector<float> in(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
        in[static_cast<size_t>(i)] = static_cast<float>(
            std::sin(2.0 * 3.14159265358979323846 * toneHz * i / srcRate));

    Resampler<float> r;
    r.prepare(srcRate, dstRate, q);
    std::vector<float> out(static_cast<size_t>(r.getMaxOutputSamples(n)), 0.0f);
    const int produced = r.processBlock(in.data(), n, out.data());
    return { out.begin(), out.begin() + produced };
}

} // namespace

// The streaming path delays the signal by exactly half the kernel length in
// input samples; getLatency() must report it. At integer output ratios the
// impulse peak index is exact; at fractional ratios the peak may land one
// sample off the rounded getter (the true delay is fractional in output
// samples). The peak of an on-grid impulse is the kernel's centre tap, which
// is 1 only at ratio 1: elsewhere the stopband starts at Nyquist, so the
// kernel is narrower than a half-band sinc and its centre tap below 1.
DSPARK_TEST(Resampler_streaming_latency_matches_getter)
{
    using Q = Resampler<float>::Quality;
    for (Q q : { Q::Draft, Q::Normal, Q::High, Q::Ultra })
    {
        struct Case { double src, dst; bool exact; };
        const Case cases[] = {
            { 48000.0, 48000.0, true },   // ratio 1: integer latency
            { 48000.0, 96000.0, true },   // ratio 2: integer latency
            { 44100.0, 48000.0, false },  // fractional latency
        };
        for (const auto& c : cases)
        {
            constexpr int n0 = 1024, N = 4096;
            std::vector<float> in(static_cast<size_t>(N), 0.0f);
            in[n0] = 1.0f;

            Resampler<float> r;
            r.prepare(c.src, c.dst, q);
            std::vector<float> out(static_cast<size_t>(r.getMaxOutputSamples(N)), 0.0f);
            const int produced = r.processBlock(in.data(), N, out.data());

            int kmax = 0; float vmax = 0.0f;
            for (int k = 0; k < produced; ++k)
                if (std::abs(out[static_cast<size_t>(k)]) > vmax)
                {
                    vmax = std::abs(out[static_cast<size_t>(k)]);
                    kmax = k;
                }

            const double ratio = c.dst / c.src;
            const double measured = kmax - n0 * ratio;
            if (c.exact)
            {
                EXPECT_NEAR(measured, static_cast<double>(r.getLatency()), 1e-9);
                if (c.src == c.dst)
                    EXPECT_NEAR(vmax, 1.0f, 1e-6f); // ratio 1: the impulse passes intact
            }
            else
            {
                EXPECT_NEAR(measured, static_cast<double>(r.getLatency()), 1.0);
            }
        }
    }
}

// At equal rates the kernel's phase-0 branch is an exact discrete delta, so
// streaming must be a pure delay of getLatency() samples (also fixes the
// one-output-per-input cadence).
DSPARK_TEST(Resampler_ratio_one_is_pure_delay)
{
    constexpr int N = 8192;
    std::vector<float> in(static_cast<size_t>(N));
    uint32_t rng = 12345u;
    for (auto& v : in)
    {
        rng = rng * 1664525u + 1013904223u;
        v = static_cast<float>(rng >> 8) / 8388608.0f - 1.0f;
    }

    Resampler<float> r;
    r.prepare(48000.0, 48000.0, Resampler<float>::Quality::Normal);
    std::vector<float> out(static_cast<size_t>(r.getMaxOutputSamples(N)), 0.0f);
    const int produced = r.processBlock(in.data(), N, out.data());
    EXPECT_EQ(produced, N);

    const int lat = r.getLatency();
    float maxErr = 0.0f;
    for (int k = lat; k < produced; ++k)
        maxErr = std::max(maxErr,
                          std::abs(out[static_cast<size_t>(k)] -
                                   in[static_cast<size_t>(k - lat)]));
    EXPECT_LT(maxErr, 1e-9f);
}

// Offline (time-aligned) and streaming (causal) share the same kernels: at
// ratio 2 the phase sequence is exact in both paths, so the streaming output
// must equal the offline output shifted by the latency, bit for bit.
DSPARK_TEST(Resampler_offline_matches_streaming_shifted)
{
    constexpr int N = 8192;
    std::vector<float> in(static_cast<size_t>(N));
    uint32_t rng = 777u;
    for (auto& v : in)
    {
        rng = rng * 1664525u + 1013904223u;
        v = static_cast<float>(rng >> 8) / 8388608.0f - 1.0f;
    }

    Resampler<float> r;
    r.prepare(48000.0, 96000.0, Resampler<float>::Quality::Normal);
    auto offline = r.process(in.data(), N);

    Resampler<float> rs;
    rs.prepare(48000.0, 96000.0, Resampler<float>::Quality::Normal);
    std::vector<float> streamed(static_cast<size_t>(rs.getMaxOutputSamples(N)), 0.0f);
    const int produced = rs.processBlock(in.data(), N, streamed.data());

    const int lat = rs.getLatency(); // 2 * halfSinc at ratio 2
    float maxDiff = 0.0f;
    int compared = 0;
    for (int k = 512; k < produced; ++k)
    {
        const int j = k - lat;
        if (j < 0 || j >= static_cast<int>(offline.size())) break;
        maxDiff = std::max(maxDiff,
                           std::abs(streamed[static_cast<size_t>(k)] -
                                    offline[static_cast<size_t>(j)]));
        ++compared;
    }
    EXPECT_GT(compared, 4096);
    EXPECT_TRUE(maxDiff == 0.0f);
}

// Upsampling image rejection per quality tier, on the float instantiation. A
// 20 kHz tone at 48->96 kHz leaves its image at 28 kHz; fit-and-subtract of
// the fundamental exposes everything else. Before the kernels were designed
// from a stopband specification: Draft -12, Normal -56, High -142, Ultra -139.
DSPARK_TEST(Resampler_quality_tiers_reject_upsampling_images)
{
    using Q = Resampler<float>::Quality;
    struct Tier { Q q; double maxResidualDb; };
    const Tier tiers[] = {
        { Q::Draft,  -70.0 },  // measured -76.9 dB
        { Q::Normal, -115.0 }, // measured -122.5 dB
        { Q::High,   -130.0 }, // measured -137.9 dB
        { Q::Ultra,  -140.0 }, // measured -145.8 dB (float arithmetic's floor)
    };

    for (const auto& t : tiers)
    {
        constexpr int N = 1 << 15;
        auto out = resamplerStreamTone(48000.0, 96000.0, t.q, 20000.0, N);
        const int n0 = 4096;
        const int len = static_cast<int>(out.size()) - 8192;

        const double fund = resamplerFitTone(out, n0, len, 20000.0, 96000.0, true);
        double rms = 0.0;
        for (int i = 0; i < len; ++i)
            rms += out[static_cast<size_t>(n0 + i)] * out[static_cast<size_t>(n0 + i)];
        rms = std::sqrt(rms / len);

        const double residualDb = 20.0 * std::log10(rms / (fund / std::sqrt(2.0)) + 1e-30);
        EXPECT_LT(residualDb, t.maxResidualDb);

        // High and Ultra must also keep the 20 kHz passband intact.
        if (t.q == Q::High || t.q == Q::Ultra)
            EXPECT_NEAR(fund, 1.0, 0.01);
    }
}

// Downsampling: a 26 kHz tone at 96->44.1 kHz sits above the target Nyquist
// and must be rejected (it would alias to 18.1 kHz), while an in-band 10 kHz
// tone must pass at unity. The stopband starts at the target Nyquist, so the
// tone is in every tier's stopband (before: Normal -27, High -69, Ultra -143).
DSPARK_TEST(Resampler_downsampling_rejects_aliases)
{
    using Q = Resampler<float>::Quality;
    struct Tier { Q q; double maxAliasDb; };
    const Tier tiers[] = {
        { Q::Draft,  -60.0 },  // measured -68.8 dB
        { Q::Normal, -110.0 }, // measured -119.2 dB
        { Q::High,   -150.0 }, // measured -159.5 dB
        { Q::Ultra,  -150.0 }, // measured -159.3 dB (float arithmetic's floor)
    };

    for (const auto& t : tiers)
    {
        constexpr int N = 1 << 16;
        auto out = resamplerStreamTone(96000.0, 44100.0, t.q, 26000.0, N);
        const int n0 = 4096;
        const int len = static_cast<int>(out.size()) - 8192;

        const double alias = resamplerFitTone(out, n0, len, 44100.0 - 26000.0, 44100.0, false);
        EXPECT_LT(20.0 * std::log10(alias + 1e-30), t.maxAliasDb);

        auto pass = resamplerStreamTone(96000.0, 44100.0, t.q, 10000.0, N);
        const int lenP = static_cast<int>(pass.size()) - 8192;
        const double level = resamplerFitTone(pass, n0, lenP, 10000.0, 44100.0, false);
        EXPECT_NEAR(level, 1.0, 0.01);
    }
}


// The double instantiation reaches Ultra's specification: at 44.1 <-> 48 kHz
// and at an irrational ratio (the 512-phase table read with cubic
// interpolation) a 19 kHz tone comes out at unity gain and everything else
// more than 200 dB below it. The exact polyphase path measured -218.8 and
// -220.8 dB, the table path -217.1 dB; the previous fixed 128-tap kernel
// with linear phase interpolation stopped at -105 dB.
DSPARK_TEST(Resampler_ultra_double_reaches_its_specification)
{
    using R = Resampler<double>;
    const std::pair<double, double> pairs[] = {
        { 44100.0, 48000.0 }, { 48000.0, 44100.0 }, { 44100.0, 48000.0 * 1.0000371 },
    };
    for (const auto& [src, dst] : pairs)
    {
        constexpr int n = 1 << 16;
        std::vector<double> in(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            in[static_cast<size_t>(i)] = 0.5 * std::sin(2.0 * 3.14159265358979323846 * 19000.0 * i / src);
        R r;
        r.prepare(src, dst, R::Quality::Ultra);
        auto out = r.process(in.data(), n);
        const int n0 = 4096;
        const int len = static_cast<int>(out.size()) - 8192;
        const double fund = resamplerFitTone(out, n0, len, 19000.0, dst, true);
        double rms = 0.0;
        for (int i = 0; i < len; ++i)
            rms += out[static_cast<size_t>(n0 + i)] * out[static_cast<size_t>(n0 + i)];
        rms = std::sqrt(rms / len);
        EXPECT_NEAR(fund, 0.5, 1e-8);
        EXPECT_LT(20.0 * std::log10(rms / (fund / std::sqrt(2.0)) + 1e-300), -200.0);
    }
}

namespace {

// Offline conversion of `x` with the given engine, returned as double.
template <typename T>
std::vector<double> resamplerOffline(double src, double dst, typename Resampler<T>::Quality q,
                                     typename Resampler<T>::OfflineEngine engine,
                                     const std::vector<double>& x)
{
    Resampler<T> r;
    r.prepare(src, dst, q);
    r.setOfflineEngine(engine);
    std::vector<T> in(x.size());
    for (size_t i = 0; i < x.size(); ++i) in[i] = static_cast<T>(x[i]);
    const auto y = r.process(in.data(), static_cast<int>(in.size()));
    return { y.begin(), y.end() };
}

} // namespace

// The two-stage offline engine (FFT band-limiting, then a short
// interpolator) meets the tier specifications of the direct kernels. Double
// Ultra, 19 kHz at 0.5: fundamental exact and residual -219.4 to -231.1 dB
// over the exact, table (irrational ratio), integer (48 -> 96 kHz, stage 2
// skipped) and downsampling paths. Float High computes in double inside, so
// it is limited only by the float output: the 48 -> 96 kHz image residual of
// a 20 kHz tone measured -162.9 dB (the direct engine in float: -141.0) and a
// 26 kHz tone at 96 -> 44.1 kHz aliases at -187.3 dB.
DSPARK_TEST(Resampler_two_stage_meets_the_tier_specification)
{
    constexpr double kPi = 3.14159265358979323846;
    using RD = Resampler<double>;
    const std::pair<double, double> pairs[] = {
        { 44100.0, 48000.0 }, { 48000.0, 44100.0 }, { 44100.0, 48000.0 * 1.0000371 },
        { 48000.0, 96000.0 }, { 96000.0, 44100.0 }, { 96000.0, 48000.0 },
    };
    for (const auto& [src, dst] : pairs)
    {
        constexpr int n = 1 << 16;
        std::vector<double> in(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            in[static_cast<size_t>(i)] = 0.5 * std::sin(2.0 * kPi * 19000.0 * i / src);
        auto out = resamplerOffline<double>(src, dst, RD::Quality::Ultra, RD::OfflineEngine::TwoStage, in);
        EXPECT_EQ(static_cast<int64_t>(out.size()),
                  static_cast<int64_t>(std::ceil(n * (dst / src))));
        const int n0 = 4096;
        const int len = static_cast<int>(out.size()) - 8192;
        const double fund = resamplerFitTone(out, n0, len, 19000.0, dst, true);
        double rms = 0.0;
        for (int i = 0; i < len; ++i)
            rms += out[static_cast<size_t>(n0 + i)] * out[static_cast<size_t>(n0 + i)];
        rms = std::sqrt(rms / len);
        EXPECT_NEAR(fund, 0.5, 1e-8);
        EXPECT_LT(20.0 * std::log10(rms / (fund / std::sqrt(2.0)) + 1e-300), -210.0);
    }

    using RF = Resampler<float>;
    constexpr int N = 1 << 16;
    std::vector<double> alias(N), pass(N);
    for (int i = 0; i < N; ++i)
    {
        alias[static_cast<size_t>(i)] = std::sin(2.0 * kPi * 26000.0 * i / 96000.0);
        pass[static_cast<size_t>(i)] = std::sin(2.0 * kPi * 10000.0 * i / 96000.0);
    }
    auto a = resamplerOffline<float>(96000.0, 44100.0, RF::Quality::High, RF::OfflineEngine::TwoStage, alias);
    auto p = resamplerOffline<float>(96000.0, 44100.0, RF::Quality::High, RF::OfflineEngine::TwoStage, pass);
    const double aliasLevel = resamplerFitTone(a, 4096, static_cast<int>(a.size()) - 8192,
                                               44100.0 - 26000.0, 44100.0, false);
    EXPECT_LT(20.0 * std::log10(aliasLevel + 1e-30), -170.0);
    EXPECT_NEAR(resamplerFitTone(p, 4096, static_cast<int>(p.size()) - 8192, 10000.0, 44100.0, false),
                1.0, 1e-3);

    std::vector<double> image(1 << 15);
    for (size_t i = 0; i < image.size(); ++i)
        image[i] = std::sin(2.0 * kPi * 20000.0 * static_cast<double>(i) / 48000.0);
    auto u = resamplerOffline<float>(48000.0, 96000.0, RF::Quality::High, RF::OfflineEngine::TwoStage, image);
    const int n0 = 4096;
    const int len = static_cast<int>(u.size()) - 8192;
    const double fund = resamplerFitTone(u, n0, len, 20000.0, 96000.0, true);
    double rms = 0.0;
    for (int i = 0; i < len; ++i)
        rms += u[static_cast<size_t>(n0 + i)] * u[static_cast<size_t>(n0 + i)];
    rms = std::sqrt(rms / len);
    EXPECT_NEAR(fund, 1.0, 1e-3);
    EXPECT_LT(20.0 * std::log10(rms / (fund / std::sqrt(2.0)) + 1e-30), -150.0);
}

// Both engines implement the same tier: on in-band material (12 tones up to
// 0.85 of the passband edge) they agree to within the tier's attenuation.
// Measured: High -152.4 to -164.5 dB, Ultra -223.1 to -229.8 dB re peak.
DSPARK_TEST(Resampler_two_stage_agrees_with_direct_in_band)
{
    constexpr double kPi = 3.14159265358979323846;
    using RD = Resampler<double>;
    const std::pair<double, double> pairs[] = {
        { 44100.0, 48000.0 }, { 96000.0, 44100.0 }, { 48000.0, 96000.0 }, { 96000.0, 48000.0 },
    };
    for (const auto& [src, dst] : pairs)
        for (const auto q : { RD::Quality::High, RD::Quality::Ultra })
        {
            constexpr int n = 40000;
            std::vector<double> x(static_cast<size_t>(n), 0.0);
            const double band = 0.5 * std::min(src, dst);
            uint32_t s = 7u;
            for (int t = 0; t < 12; ++t)
            {
                s = s * 1664525u + 1013904223u;
                const double f = 40.0 + static_cast<double>(s >> 8) / 16777216.0 * (0.85 * 0.91 * band - 40.0);
                s = s * 1664525u + 1013904223u;
                const double ph = static_cast<double>(s >> 8) / 16777216.0 * 6.28;
                for (int i = 0; i < n; ++i)
                    x[static_cast<size_t>(i)] += 0.08 * std::sin(2.0 * kPi * f * i / src + ph);
            }
            const auto a = resamplerOffline<double>(src, dst, q, RD::OfflineEngine::Direct, x);
            const auto b = resamplerOffline<double>(src, dst, q, RD::OfflineEngine::TwoStage, x);
            EXPECT_EQ(a.size(), b.size());
            double maxDiff = 0.0, peak = 0.0;
            const size_t edge = static_cast<size_t>(2000.0 * dst / src);
            for (size_t k = edge; k + edge < a.size(); ++k)
            {
                maxDiff = std::max(maxDiff, std::abs(a[k] - b[k]));
                peak = std::max(peak, std::abs(a[k]));
            }
            EXPECT_LT(20.0 * std::log10(maxDiff / peak + 1e-300),
                      q == RD::Quality::High ? -140.0 : -210.0);
        }
}

// The two-stage engine's transforms sit on a fixed grid, so any partition of
// the output into processRange() spans gives the same samples bit for bit,
// process() is the span [0, ceil(n * ratio)), outputs beyond getReach() are
// exactly zero, and the float instantiation (double inside) returns the
// double one rounded to float.
DSPARK_TEST(Resampler_two_stage_spans_agree_and_vanish_outside_reach)
{
    using RD = Resampler<double>;
    using RF = Resampler<float>;
    struct Case { double src, dst; RD::Quality q; };
    const Case cases[] = {
        { 96000.0, 44100.0, RD::Quality::Ultra },
        { 44100.0, 48000.0, RD::Quality::High },
        { 48000.0, 96000.0, RD::Quality::Normal },
        { 96000.0, 48000.0, RD::Quality::Ultra },
    };
    uint32_t s = 99u;
    auto next = [&s]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    for (const auto& c : cases)
    {
        constexpr int n = 9000;
        std::vector<float> xf(static_cast<size_t>(n));
        for (auto& v : xf) v = static_cast<float>(next()) / 8388608.0f - 1.0f;
        const std::vector<double> xd(xf.begin(), xf.end());

        RD r;
        r.prepare(c.src, c.dst, c.q);
        r.setOfflineEngine(RD::OfflineEngine::TwoStage);
        const auto whole = r.process(xd.data(), n);
        const int64_t reach = r.getReach();
        const int64_t body = static_cast<int64_t>(std::ceil(n * r.getRatio()));
        const auto range = r.processRange(xd.data(), n, -reach, body + 2 * reach);
        EXPECT_EQ(static_cast<int64_t>(whole.size()), body);
        if (static_cast<int64_t>(whole.size()) != body) continue;
        bool same = true;
        for (int64_t k = 0; k < body; ++k)
            same = same && whole[static_cast<size_t>(k)] == range[static_cast<size_t>(k + reach)];
        EXPECT_TRUE(same);

        std::vector<double> pieces;
        for (int64_t pos = -reach; pos < body + reach;)
        {
            const int64_t len = std::min<int64_t>(1 + static_cast<int64_t>(next() % 700), body + reach - pos);
            const auto part = r.processRange(xd.data(), n, pos, len);
            pieces.insert(pieces.end(), part.begin(), part.end());
            pos += len;
        }
        EXPECT_TRUE(pieces == range);

        double peak = 0.0;
        for (const double v : range) peak = std::max(peak, std::abs(v));
        EXPECT_LT(std::max(std::abs(range.front()), std::abs(range.back())), 1e-5 * peak);
        bool silent = true;
        for (const double v : r.processRange(xd.data(), n, -reach - 300, 300)) silent = silent && v == 0.0;
        for (const double v : r.processRange(xd.data(), n, body + reach, 300)) silent = silent && v == 0.0;
        EXPECT_TRUE(silent);

        RF f;
        f.prepare(c.src, c.dst, static_cast<RF::Quality>(c.q));
        f.setOfflineEngine(RF::OfflineEngine::TwoStage);
        const auto narrow = f.process(xf.data(), n);
        EXPECT_EQ(narrow.size(), whole.size());
        if (narrow.size() != whole.size()) continue;
        bool rounded = true;
        for (size_t k = 0; k < narrow.size(); ++k)
            rounded = rounded && narrow[k] == static_cast<float>(whole[k]);
        EXPECT_TRUE(rounded);
    }
}

// Stage 2 of the two-stage engine computes the outputs of up to eight phase
// cycles together, in sets that follow the span asked for. Every span still
// returns the samples of the whole conversion bit for bit: every length from
// one output to more than two cycles (or 26 short ones), at offsets that
// walk the cycle and cross both ends, for cycles of 3, 25, 147 and 160
// phases, up and down; and the float instantiation returns the double one
// rounded.
DSPARK_TEST(Resampler_two_stage_spans_of_every_length_agree)
{
    using RD = Resampler<double>;
    using RF = Resampler<float>;
    struct Case { double src, dst; RD::Quality q; int maxLength; };
    const Case cases[] = {
        { 44100.0, 96000.0, RD::Quality::Ultra, 380 },
        { 96000.0, 44100.0, RD::Quality::High, 330 },
        { 32000.0, 48000.0, RD::Quality::Ultra, 80 },
        { 48000.0, 50000.0, RD::Quality::Normal, 230 },
    };
    uint32_t s = 4242u;
    auto next = [&s]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    for (const auto& c : cases)
    {
        constexpr int n = 5000;
        std::vector<float> xf(static_cast<size_t>(n));
        for (auto& v : xf) v = static_cast<float>(next()) / 8388608.0f - 1.0f;
        const std::vector<double> xd(xf.begin(), xf.end());

        RD r;
        r.prepare(c.src, c.dst, c.q);
        r.setOfflineEngine(RD::OfflineEngine::TwoStage);
        const int64_t reach = r.getReach();
        const int64_t body = static_cast<int64_t>(std::ceil(n * r.getRatio()));
        const int64_t total = body + 2 * reach;
        const auto range = r.processRange(xd.data(), n, -reach, total);
        EXPECT_EQ(static_cast<int64_t>(range.size()), total);
        if (static_cast<int64_t>(range.size()) != total) continue;

        bool same = true;
        int64_t pos = 0;
        for (int length = 1; length <= c.maxLength; ++length)
        {
            const int64_t count = std::min<int64_t>(length, total - pos);
            const auto part = r.processRange(xd.data(), n, pos - reach, count);
            same = same && static_cast<int64_t>(part.size()) == count
                && std::equal(part.begin(), part.end(), range.begin() + static_cast<std::ptrdiff_t>(pos));
            pos = (pos + count + static_cast<int64_t>(next() % 97)) % total;
        }
        EXPECT_TRUE(same);

        const auto whole = r.process(xd.data(), n);
        EXPECT_EQ(static_cast<int64_t>(whole.size()), body);
        RF f;
        f.prepare(c.src, c.dst, static_cast<RF::Quality>(c.q));
        f.setOfflineEngine(RF::OfflineEngine::TwoStage);
        const auto narrow = f.process(xf.data(), n);
        EXPECT_EQ(narrow.size(), whole.size());
        if (narrow.size() != whole.size() || static_cast<int64_t>(whole.size()) != body) continue;
        bool rounded = true, inRange = true;
        for (size_t k = 0; k < whole.size(); ++k)
        {
            rounded = rounded && narrow[k] == static_cast<float>(whole[k]);
            inRange = inRange && whole[k] == range[k + static_cast<size_t>(reach)];
        }
        EXPECT_TRUE(rounded);
        EXPECT_TRUE(inRange);
    }
}

// The two-stage engine's stage-2 kernel is 24 taps at High and 32 or 36 at
// Ultra (a multiple of four, never shorter than the tier asks). A 19 kHz
// tone at 0.5 through both stages, double: the fundamental is exact and all
// that is left once it is removed (images, aliases, rounding) measured
// -167.6 / -173.4 / -167.7 / -182.7 dB re the tone at High over 44.1 -> 48,
// 48 -> 44.1, 44.1 -> 96 and 96 -> 44.1 kHz, and -221.1 dB at Ultra,
// 44.1 -> 96 kHz.
DSPARK_TEST(Resampler_two_stage_tones_stay_at_the_tier_up_and_down)
{
    constexpr double kPi = 3.14159265358979323846;
    using RD = Resampler<double>;
    struct Case { double src, dst; RD::Quality q; double fundamental, residualDb; };
    const Case cases[] = {
        { 44100.0, 48000.0, RD::Quality::High, 5e-8, -160.0 },
        { 48000.0, 44100.0, RD::Quality::High, 5e-8, -160.0 },
        { 44100.0, 96000.0, RD::Quality::High, 5e-8, -160.0 },
        { 96000.0, 44100.0, RD::Quality::High, 5e-8, -160.0 },
        { 44100.0, 96000.0, RD::Quality::Ultra, 1e-10, -215.0 },
    };
    for (const auto& c : cases)
    {
        constexpr int n = 1 << 16;
        std::vector<double> in(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            in[static_cast<size_t>(i)] = 0.5 * std::sin(2.0 * kPi * 19000.0 * i / c.src);
        auto out = resamplerOffline<double>(c.src, c.dst, c.q, RD::OfflineEngine::TwoStage, in);
        const int n0 = 4096;
        const int len = static_cast<int>(out.size()) - 8192;
        const double fund = resamplerFitTone(out, n0, len, 19000.0, c.dst, true);
        double rms = 0.0;
        for (int i = 0; i < len; ++i)
            rms += out[static_cast<size_t>(n0 + i)] * out[static_cast<size_t>(n0 + i)];
        rms = std::sqrt(rms / len);
        EXPECT_NEAR(fund, 0.5, c.fundamental);
        EXPECT_LT(20.0 * std::log10(rms / (fund / std::sqrt(2.0)) + 1e-300), c.residualDb);
    }
}

// A negative length used to size the output vector as a huge unsigned count
// (std::length_error or bad_alloc, or a crash where exceptions are off); an
// empty or null input converts to nothing, on both engines.
DSPARK_TEST(Resampler_process_rejects_negative_and_null_input)
{
    for (const auto engine : { Resampler<float>::OfflineEngine::Direct, Resampler<float>::OfflineEngine::TwoStage })
    {
        Resampler<float> r;
        r.prepare(48000.0, 44100.0, Resampler<float>::Quality::High);
        r.setOfflineEngine(engine);
        const float x[8] = { 0.5f, -0.25f, 0.125f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        EXPECT_TRUE(r.process(x, -5).empty());
        EXPECT_TRUE(r.process(x, std::numeric_limits<int>::min()).empty());
        EXPECT_TRUE(r.process(x, 0).empty());
        EXPECT_EQ(r.process(x, 8).size(), static_cast<size_t>(std::ceil(8 * 44100.0 / 48000.0)));
    }
    Resampler<double> r;
    r.prepare(96000.0, 44100.0, Resampler<double>::Quality::Ultra);
    r.setOfflineEngine(Resampler<double>::OfflineEngine::TwoStage);
    EXPECT_TRUE(r.process(nullptr, 100).empty());
}

// The overload into caller storage writes process()'s samples bit for bit,
// whole or truncated to its capacity, and nothing for unusable arguments.
DSPARK_TEST(Resampler_process_into_caller_storage_matches_process)
{
    using RD = Resampler<double>;
    uint32_t s = 5u;
    std::vector<double> x(30000);
    for (auto& v : x) { s = s * 1664525u + 1013904223u; v = static_cast<double>(s >> 8) / 16777216.0 - 0.5; }
    for (const auto engine : { RD::OfflineEngine::Direct, RD::OfflineEngine::TwoStage })
        for (const auto& [src, dst] : { std::pair<double, double>{ 96000.0, 44100.0 }, { 44100.0, 48000.0 },
                                        { 48000.0, 96000.0 }, { 44100.0, 48000.0 * 1.0000371 } })
        {
            RD r;
            r.prepare(src, dst, RD::Quality::High);
            r.setOfflineEngine(engine);
            const auto whole = r.process(x.data(), static_cast<int>(x.size()));
            std::vector<double> into(whole.size() + 5, 7.0);
            EXPECT_EQ(r.process(x.data(), static_cast<int>(x.size()), into.data(), static_cast<int64_t>(into.size())),
                      static_cast<int64_t>(whole.size()));
            bool same = true;
            for (size_t k = 0; k < whole.size(); ++k) same = same && into[k] == whole[k];
            EXPECT_TRUE(same);
            EXPECT_EQ(into[whole.size()], 7.0);
            std::vector<double> part(1000, 7.0);
            EXPECT_EQ(r.process(x.data(), static_cast<int>(x.size()), part.data(), 1000), 1000);
            for (size_t k = 0; k < part.size(); ++k) same = same && part[k] == whole[k];
            EXPECT_TRUE(same);
            EXPECT_EQ(r.process(x.data(), -3, part.data(), 1000), 0);
            EXPECT_EQ(r.process(nullptr, 100, part.data(), 1000), 0);
            EXPECT_EQ(r.process(x.data(), 100, nullptr, 1000), 0);
            EXPECT_EQ(r.process(x.data(), 100, part.data(), 0), 0);
        }
    RD unprepared;
    double out[4] = {};
    EXPECT_EQ(unprepared.process(x.data(), 100, out, 4), 0);
}

// ============================================================================
// ZeroLatencyConvolver (Gardner non-uniform partitioning)
// ============================================================================

namespace {

// Direct convolution in double as ground truth for null tests.
std::vector<double> zlcDirectConv(const std::vector<float>& x, const std::vector<float>& h)
{
    std::vector<double> y(x.size(), 0.0);
    for (size_t n = 0; n < x.size(); ++n)
    {
        double acc = 0.0;
        const size_t kMax = std::min(n + 1, h.size());
        for (size_t k = 0; k < kMax; ++k)
            acc += static_cast<double>(h[k]) * static_cast<double>(x[n - k]);
        y[n] = acc;
    }
    return y;
}

// Residual (dB) of the ZL convolver against direct convolution for a random
// IR of `irLen`, streaming with the given block size (0 = random sizes).
double zlcResidualDb(int irLen, int blockSize, int headSize = 128)
{
    uint32_t rng = 0x13572468u;
    auto frand = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) / 8388608.0f - 1.0f;
    };

    std::vector<float> ir(static_cast<size_t>(irLen));
    for (auto& v : ir) v = frand();
    const int total = 24000;
    std::vector<float> x(static_cast<size_t>(total));
    for (auto& v : x) v = 0.5f * frand();

    const auto ref = zlcDirectConv(x, ir);

    ZeroLatencyConvolver<float> conv;
    conv.prepare(ir.data(), irLen, headSize);

    std::vector<float> y = x;
    int i = 0;
    uint32_t br = 7u;
    while (i < total)
    {
        int n = blockSize;
        if (n <= 0)
        {
            br = br * 1103515245u + 12345u;
            n = 1 + static_cast<int>((br >> 16) % 700);
        }
        n = std::min(n, total - i);
        conv.processInPlace(y.data() + i, n);
        i += n;
    }

    double err = 0, refPow = 0;
    for (int k = 0; k < total; ++k)
    {
        const double e = static_cast<double>(y[static_cast<size_t>(k)]) - ref[static_cast<size_t>(k)];
        err += e * e;
        refPow += ref[static_cast<size_t>(k)] * ref[static_cast<size_t>(k)];
    }
    return 10.0 * std::log10((err + 1e-30) / (refPow + 1e-30));
}

} // namespace

DSPARK_TEST(ZeroLatencyConvolver_nulls_against_direct_all_levels)
{
    // 6000-tap IR exercises head + uniform mid + time-distributed tail.
    EXPECT_LT(zlcResidualDb(6000, 512), -100.0);
}

DSPARK_TEST(ZeroLatencyConvolver_head_and_mid_only)
{
    EXPECT_LT(zlcResidualDb(100, 512), -100.0);    // head only
    EXPECT_LT(zlcResidualDb(1500, 512), -100.0);   // head + mid
}

DSPARK_TEST(ZeroLatencyConvolver_arbitrary_block_sizes)
{
    EXPECT_LT(zlcResidualDb(6000, 32), -100.0);    // tiny
    EXPECT_LT(zlcResidualDb(6000, 480), -100.0);   // non-power-of-two
    EXPECT_LT(zlcResidualDb(6000, 0), -100.0);     // random 1..700 per call
}

DSPARK_TEST(ZeroLatencyConvolver_custom_head_sizes)
{
    // Both clamp corners, plus requests that must round (100 -> 128) and
    // clamp (4096 -> 512). The mid level's block follows the head size, so
    // this re-validates the whole level alignment at each resolved value.
    EXPECT_LT(zlcResidualDb(6000, 512, 32),   -100.0);
    EXPECT_LT(zlcResidualDb(6000, 512, 512),  -100.0);
    EXPECT_LT(zlcResidualDb(6000, 512, 100),  -100.0);
    EXPECT_LT(zlcResidualDb(6000, 512, 4096), -100.0);

    ZeroLatencyConvolver<float> conv;
    std::vector<float> ir(3000, 0.01f);
    conv.prepare(ir.data(), 3000, 100);
    EXPECT_EQ(conv.getHeadSize(), 128);
    conv.prepare(ir.data(), 3000, 4096);
    EXPECT_EQ(conv.getHeadSize(), 512);
}

// reset() in the middle of a time-distributed tail task must discard the
// half-done task and leave the engine bit-identical to a freshly prepared
// one (same IR, same subsequent input).
DSPARK_TEST(ZeroLatencyConvolver_reset_mid_task_matches_fresh)
{
    uint32_t rng = 0xBEEF1234u;
    auto frand = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) / 8388608.0f - 1.0f;
    };

    std::vector<float> ir(6000);
    for (auto& v : ir) v = frand();

    ZeroLatencyConvolver<float> used, fresh;
    used.prepare(ir.data(), static_cast<int>(ir.size()));
    fresh.prepare(ir.data(), static_cast<int>(ir.size()));

    // Drive 1500 samples: the first tail task launches at 1024 and is only
    // ~46% through its unit quota here.
    std::vector<float> warm(1500);
    for (auto& v : warm) v = frand();
    used.processInPlace(warm.data(), 1500);

    used.reset();

    std::vector<float> a(4096), b;
    for (auto& v : a) v = frand();
    b = a;
    used.processInPlace(a.data(), static_cast<int>(a.size()));
    fresh.processInPlace(b.data(), static_cast<int>(b.size()));

    float maxDiff = 0.0f;
    for (size_t n = 0; n < a.size(); ++n)
        maxDiff = std::max(maxDiff, std::abs(a[n] - b[n]));
    EXPECT_EQ(maxDiff, 0.0f);
}

DSPARK_TEST(ZeroLatencyConvolver_is_zero_latency)
{
    // ir[0] must land on the very first output sample.
    std::vector<float> ir(6000, 0.0f);
    ir[0] = 0.8f;
    ir[1] = -0.25f;

    ZeroLatencyConvolver<float> conv;
    conv.prepare(ir.data(), static_cast<int>(ir.size()));
    EXPECT_EQ(conv.getLatency(), 0);

    std::vector<float> x(64, 0.0f);
    x[0] = 1.0f;
    conv.processInPlace(x.data(), 64);
    EXPECT_NEAR(x[0], 0.8f, 1e-6f);
    EXPECT_NEAR(x[1], -0.25f, 1e-6f);
}

// ThreadSanitizer detection for the wall-clock case below.
#if defined(__has_feature)
#  if __has_feature(thread_sanitizer)
#    define DSPARK_TEST_UNDER_TSAN 1
#  endif
#endif
#if defined(__SANITIZE_THREAD__)
#  define DSPARK_TEST_UNDER_TSAN 1
#endif

DSPARK_TEST(ZeroLatencyConvolver_cpu_is_flat)
{
    // Acceptance criterion: no per-block spike above 2x the mean. The work
    // pattern is deterministic, so run the same block sequence several times
    // and keep the per-block MINIMUM - that filters OS scheduling noise out
    // of the wall-clock measurement while preserving any algorithmic spike.
    //
    // Not meaningful under ThreadSanitizer: this is a single-threaded
    // wall-clock assertion about the ALGORITHM's work distribution, and the
    // TSan runtime injects its own work into the timed region (shadow-memory
    // maintenance and periodic global resets keyed to the memory-access
    // stream, not to wall time). Because the block sequence here is
    // deliberately deterministic, that injected work can land on the same
    // block index in every run, which the min-of-5 filter then cannot
    // remove: a false spike verdict about TSan, not about the convolver.
    // The case contributes nothing to race detection (no second thread), so
    // under TSan it steps aside; it runs fully on all normal builds and
    // under ASan+UBSan (CI green there, run 30712892449).
#if defined(DSPARK_TEST_UNDER_TSAN)
    return;
#else
    std::vector<float> ir(48000);
    uint32_t rng = 99u;
    for (auto& v : ir)
    {
        rng = rng * 1664525u + 1013904223u;
        v = 0.01f * (static_cast<float>(rng >> 8) / 8388608.0f - 1.0f);
    }

    ZeroLatencyConvolver<float> conv;
    conv.prepare(ir.data(), static_cast<int>(ir.size()));

    constexpr int kBlock = 512;
    constexpr int kRuns = 7;
    std::vector<float> buf(kBlock, 0.1f);
    const int blocks = 48000 * 2 / kBlock;
    std::vector<double> best(static_cast<size_t>(blocks), 1e30);

    for (int run = 0; run < kRuns; ++run)
    {
        // Runs of identical length keep a periodic host interruption (a
        // system timer) on the same block index in every run, where the
        // minimum cannot filter it (seen once on a shared macOS runner:
        // 3.1x). A run-dependent pause breaks that phase lock.
        std::this_thread::sleep_for(std::chrono::microseconds(1000 + 1700 * run));
        conv.reset();
        for (int b = 0; b < blocks; ++b)
        {
            const auto t0 = std::chrono::steady_clock::now();
            conv.processInPlace(buf.data(), kBlock);
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            best[static_cast<size_t>(b)] = std::min(best[static_cast<size_t>(b)], us);
        }
    }

    double mean = 0, mx = 0;
    const int start = 16;
    for (int b = start; b < blocks; ++b)
    {
        mean += best[static_cast<size_t>(b)];
        mx = std::max(mx, best[static_cast<size_t>(b)]);
    }
    mean /= (blocks - start);
    EXPECT_LT(mx / mean, 2.0);
#endif
}

// prepare() took a non-finite rate at face value. With an infinite target the
// step between outputs was 0, so the output loop never left the first input
// sample and ran off the caller's buffer (a segmentation fault), and a NaN
// source made process() ask for size_t(INT_MIN) samples.
DSPARK_TEST(Resampler_ignores_unusable_rates)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    Resampler<float> resampler;
    resampler.prepare(48000.0, 96000.0);
    resampler.prepare(48000.0, inf);
    EXPECT_EQ(resampler.getRatio(), 2.0);
    resampler.prepare(nan, 48000.0);
    EXPECT_EQ(resampler.getRatio(), 2.0);
    resampler.prepare(inf, 48000.0);
    EXPECT_EQ(resampler.getRatio(), 2.0);
    resampler.prepare(1.0, 1.0e300);
    EXPECT_EQ(resampler.getRatio(), 2.0);

    std::vector<float> in(16, 0.25f);
    std::vector<float> out(static_cast<size_t>(resampler.getMaxOutputSamples(16)));
    EXPECT_EQ(resampler.processBlock(in.data(), 16, out.data()), 32);
    EXPECT_EQ(resampler.process(in.data(), 16).size(), size_t(32));
}

// Convolver::Partitioning::NonUniform (used by Reverb): the same convolution
// as the uniform engine, with the same block latency, for every block size
// and run length, across reset(). The option did not exist before; Reverb
// convolved long IRs in block-size partitions only (6 s at 64 samples: 16x
// the cost of a non-uniform engine).
DSPARK_TEST(Convolver_non_uniform_nulls_against_direct_convolution)
{
    uint32_t seed = 11u;
    auto next = [&seed](uint32_t mod) { seed = seed * 1664525u + 1013904223u; return (seed >> 8) % mod; };
    auto gauss = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>(static_cast<int32_t>(seed)) / 2147483648.0;
    };
    int split = 0;
    for (int trial = 0; trial < 24; ++trial)
    {
        const int bs = 1 << (1 + static_cast<int>(next(7)));
        const int len = trial < 4 ? 1 + static_cast<int>(next(3000)) : 4000 + static_cast<int>(next(40000));
        std::vector<double> ir(static_cast<size_t>(len));
        double env = 1.0;
        const double a = std::pow(10.0, -3.0 / (len + 1.0));
        for (auto& v : ir) { v = gauss() * env; env *= a; }
        const int n = len + 4000;
        std::vector<double> x(static_cast<size_t>(n), 0.0), ref(static_cast<size_t>(n), 0.0);
        for (int i = 0; i < 4000; ++i) x[static_cast<size_t>(i)] = 0.1 * gauss();
        for (int i = 0; i < 4000; ++i)
            for (int k = 0; k < len && i + k < n; ++k)
                ref[static_cast<size_t>(i + k)] += x[static_cast<size_t>(i)] * ir[static_cast<size_t>(k)];
        std::vector<float> irf(ir.size());
        std::transform(ir.begin(), ir.end(), irf.begin(), [](double v) { return static_cast<float>(v); });
        Convolver<float> conv;
        conv.prepare(bs, irf.data(), len, Convolver<float>::Partitioning::NonUniform);
        if (conv.getTailBlockSize() > 0) ++split;
        EXPECT_EQ(conv.getLatency(), bs);
        for (int pass = 0; pass < 2; ++pass)
        {
            if (pass == 1) conv.reset();
            std::vector<float> y(x.size());
            std::transform(x.begin(), x.end(), y.begin(), [](double v) { return static_cast<float>(v); });
            for (int i = 0; i < n;)
            {
                const int k = std::min(1 + static_cast<int>(next(1u << next(12))), n - i);
                conv.processInPlace(y.data() + i, k);
                i += k;
            }
            double err = 0.0, sig = 0.0;
            for (int i = bs; i < n; ++i)
            {
                const double d = y[static_cast<size_t>(i)] - ref[static_cast<size_t>(i - bs)];
                err += d * d;
                sig += ref[static_cast<size_t>(i - bs)] * ref[static_cast<size_t>(i - bs)];
            }
            EXPECT_LT(10.0 * std::log10(err / sig), -110.0);
        }
    }
    EXPECT_GT(split, 10);
}

// A long IR runs on growing tail partitions (1024, 2048, 4096, then 8192 for
// the rest): 280 of 1024 became 40 in four levels for a 6 s IR. A pure
// speed-up: the convolution must stay exact, at any block size.
DSPARK_TEST(ZeroLatencyConvolver_growing_partitions_null_against_exact)
{
    const int irLen = 288000; // 6 s at 48 kHz
    const int total = 320000;
    uint32_t rng = 0x5A5A5A5Au;
    auto frand = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) / 8388608.0f - 1.0f;
    };
    std::vector<float> ir(static_cast<size_t>(irLen));
    double env = 1.0;
    for (auto& v : ir) { v = static_cast<float>(frand() * env); env *= 0.99998; }
    std::vector<float> x(static_cast<size_t>(total));
    for (auto& v : x) v = 0.5f * frand();

    // Exact reference: one double-precision FFT convolution.
    int N = 4;
    while (N < total + irLen) N <<= 1;
    std::vector<double> a(static_cast<size_t>(N), 0.0), b(static_cast<size_t>(N), 0.0);
    std::vector<double> A(static_cast<size_t>(N) + 2), B(static_cast<size_t>(N) + 2), ref(static_cast<size_t>(N));
    for (int i = 0; i < total; ++i) a[static_cast<size_t>(i)] = x[static_cast<size_t>(i)];
    for (int i = 0; i < irLen; ++i) b[static_cast<size_t>(i)] = ir[static_cast<size_t>(i)];
    FFTReal<double> fft(N);
    fft.forward(a.data(), A.data());
    fft.forward(b.data(), B.data());
    for (int k = 0; k <= N / 2; ++k)
    {
        const double re = A[static_cast<size_t>(2 * k)] * B[static_cast<size_t>(2 * k)]
                        - A[static_cast<size_t>(2 * k + 1)] * B[static_cast<size_t>(2 * k + 1)];
        const double im = A[static_cast<size_t>(2 * k)] * B[static_cast<size_t>(2 * k + 1)]
                        + A[static_cast<size_t>(2 * k + 1)] * B[static_cast<size_t>(2 * k)];
        A[static_cast<size_t>(2 * k)] = re;
        A[static_cast<size_t>(2 * k + 1)] = im;
    }
    fft.inverse(A.data(), ref.data());
    double peak = 0.0;
    for (int i = 0; i < total; ++i) peak = std::max(peak, std::abs(ref[static_cast<size_t>(i)]));

    for (int block : { 64, 0 })
    {
        ZeroLatencyConvolver<float> conv;
        conv.prepare(ir.data(), irLen);
        EXPECT_EQ(conv.getNumTailLevels(), 4);
        EXPECT_EQ(conv.getNumTailPartitions(), 2 + 2 + 2 + 34);
        std::vector<float> y = x;
        uint32_t br = 11u;
        for (int i = 0; i < total;)
        {
            int n = block;
            if (n <= 0) { br = br * 1103515245u + 12345u; n = 1 + static_cast<int>((br >> 16) % 900); }
            n = std::min(n, total - i);
            conv.processInPlace(y.data() + i, n);
            i += n;
        }
        double err = 0.0;
        for (int i = 0; i < total; ++i)
            err = std::max(err, std::abs(static_cast<double>(y[static_cast<size_t>(i)]) - ref[static_cast<size_t>(i)]));
        const double db = 20.0 * std::log10(err / peak);
        std::cout << "  block " << block << ": max error " << db << " dB re peak\n";
        EXPECT_LT(db, -115.0);
    }
}

// ============================================================================
// Auditory bands, spectral envelope, spectral filter
// ============================================================================

// New: the published formulas of the auditory scale, the dominant power of a
// pair, and the band mapping (a bin's weights sum to one).
DSPARK_TEST(AuditoryBands_scale_loudness_and_band_mapping)
{
    EXPECT_NEAR(AuditoryScale::hzToBark(1000.0), 26.81 * 1000.0 / 2960.0 - 0.53, 1e-9);
    for (double f : { 50.0, 200.0, 1000.0, 5000.0, 15000.0 })
        EXPECT_NEAR(AuditoryScale::barkToHz(AuditoryScale::hzToBark(f)) / f, 1.0, 1e-9);
    EXPECT_NEAR(AuditoryScale::criticalBandwidth(1000.0), 25.0 + 75.0 * std::pow(2.4, 0.69), 1e-9);
    EXPECT_NEAR(AuditoryScale::thresholdInQuietDb(1000.0), 3.64 - 6.5 * std::exp(-0.6 * 2.3 * 2.3) + 1e-3, 1e-9);
    EXPECT_LT(AuditoryScale::thresholdInQuietDb(3300.0), -4.0);
    EXPECT_GT(AuditoryScale::loudnessExponent(50.0), AuditoryScale::loudnessExponent(3300.0));
    EXPECT_NEAR(AuditoryScale::dominantPower(0.5, 0.5, 0.5), 1.0, 1e-12);
    EXPECT_NEAR(AuditoryScale::dominantPower(0.5, 0.0, 0.0), 0.5, 1e-12);
    EXPECT_NEAR(AuditoryScale::dominantPower(0.5, 0.5, -0.5), 1.0, 1e-12);
    EXPECT_NEAR(AuditoryScale::dominantPower(0.5, 0.5, 0.0), 0.5, 1e-12);

    AuditoryBands<double> bands;
    bands.prepare(48000.0, 2048, 72);
    EXPECT_EQ(bands.getNumBands(), 72);
    EXPECT_NEAR(bands.getCentre(0), 20.0, 0.5);
    EXPECT_NEAR(bands.getCentre(71), 20000.0, 20.0);
    std::vector<double> power(1025, 0.0), out(72, 0.0);
    power[100] = 1.0;   // 2.3 kHz: bands wider than a bin there
    bands.bandPowers(power.data(), out.data());
    double sum = 0.0;
    int nonZero = 0;
    for (double v : out) { sum += v; nonZero += v > 0.0 ? 1 : 0; }
    EXPECT_NEAR(sum, 1.0, 1e-12);
    EXPECT_TRUE(nonZero <= 2);
    std::vector<double> specific(72), quiet(72, 0.0), loud(72, 1e-3);
    bands.specificLoudness(quiet.data(), specific.data());
    EXPECT_NEAR(bands.totalLoudness(specific.data()), 0.0, 1e-12);
    bands.specificLoudness(loud.data(), specific.data());
    const double l1 = bands.totalLoudness(specific.data());
    for (auto& v : loud) v *= 10.0;
    bands.specificLoudness(loud.data(), specific.data());
    EXPECT_GT(bands.totalLoudness(specific.data()), l1 * 1.5);
}

// New: the envelope smooths at a width that grows with frequency, and a peak
// stands over it as a resonance.
DSPARK_TEST(SpectralEnvelope_finds_a_resonance)
{
    SpectralEnvelope<double> env;
    env.prepare(1025, 1.0 / 3.0);
    std::vector<double> db(1025, -40.0), res(1025);
    db[400] = -20.0;
    env.resonances(db.data(), res.data());
    EXPECT_GT(res[400], 15.0);
    double away = 0.0;
    for (int k = 0; k < 1025; ++k) if (std::abs(k - 400) > 60) away = std::max(away, res[static_cast<size_t>(k)]);
    EXPECT_LT(away, 0.01);
    EXPECT_NEAR(env.getWidth(), 1.0 / 3.0, 1e-12);
}

namespace {

// Runs a SpectralFilter over a signal in blocks of a given size with a design.
template <typename Design>
std::vector<float> sfRun(SpectralFilter<float>& f, const std::vector<float>& in, int block, Design&& design,
                         const std::vector<float>* key = nullptr)
{
    std::vector<float> x = in;
    for (size_t off = 0; off < x.size(); off += static_cast<size_t>(block))
    {
        const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(block), x.size() - off));
        float* p[1] = { x.data() + off };
        AudioBufferView<float> v(p, 1, n);
        if (key != nullptr)
        {
            std::vector<float> k(key->begin() + static_cast<std::ptrdiff_t>(off), key->begin() + static_cast<std::ptrdiff_t>(off) + n);
            float* kp[1] = { k.data() };
            AudioBufferView<float> kv(kp, 1, n);
            f.processBlock(v, &kv, design);
        }
        else
        {
            f.processBlock(v, design);
        }
    }
    return x;
}

std::vector<float> sfNoise(size_t n, uint32_t seed)
{
    std::vector<float> v(n);
    for (auto& x : v) { seed = seed * 1664525u + 1013904223u; x = 0.3f * (static_cast<float>(seed >> 8) / 8388608.0f - 1.0f); }
    return v;
}

} // namespace

// New: the spectral filter. A gain of one is the input late by the window,
// whatever the blocks; a flat gain scales it; a cut leaves nothing before
// the event (minimum phase); the delta is the complement; a key replaces the
// power the design reads.
DSPARK_TEST(SpectralFilter_delay_scale_minimum_phase_removal_and_key)
{
    const AudioSpec s = spec(48000.0, 512, 1);
    const std::vector<float> in = sfNoise(24000, 3u);
    const auto unity = [](int, const float*, float*, int) noexcept {};
    SpectralFilter<float> f;
    f.prepare(s, 1024, 2, 4);
    EXPECT_EQ(f.getLatency(), 1024);
    const auto a = sfRun(f, in, 512, unity);
    double worst = 0.0;
    for (size_t i = 3000; i < in.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(a[i] - in[i - 1024])));
    EXPECT_LT(worst, 1e-5);
    f.reset();
    const auto b = sfRun(f, in, 77, unity);
    double chunk = 0.0;
    for (size_t i = 0; i < in.size(); ++i) chunk = std::max(chunk, std::abs(static_cast<double>(a[i] - b[i])));
    EXPECT_LT(chunk, 1e-6);

    f.reset();
    const auto c = sfRun(f, in, 512, [](int, const float*, float* g, int n) noexcept { for (int k = 0; k < n; ++k) g[k] = 0.1f; });
    double scaled = 0.0;
    for (size_t i = 3000; i < in.size(); ++i) scaled = std::max(scaled, std::abs(static_cast<double>(c[i] - 0.1f * in[i - 1024])));
    EXPECT_LT(scaled, 1e-4);

    // A low-pass curve on an impulse: nothing before the impulse comes out.
    const auto lowPass = [](int, const float*, float* g, int n) noexcept {
        for (int k = 0; k < n; ++k) g[k] = k * 48000.0f / 2048.0f < 2000.0f ? 1.0f : 0.01f;
    };
    std::vector<float> imp(12000, 0.0f);
    imp[6000] = 1.0f;
    f.reset();
    const auto d = sfRun(f, imp, 512, lowPass);
    double before = 0.0, total = 0.0;
    for (size_t i = 0; i < d.size(); ++i)
    {
        const double e = static_cast<double>(d[i]) * d[i];
        total += e;
        if (i < 6000 + 1024 - 1) before += e;
    }
    EXPECT_GT(total, 1e-3);
    EXPECT_LT(before, 1e-9 * total);

    f.reset();
    const auto kept = sfRun(f, in, 512, lowPass);
    f.reset();
    f.setRemovalListen(true);
    const auto taken = sfRun(f, in, 512, lowPass);
    f.setRemovalListen(false);
    double complement = 0.0;
    for (size_t i = 3000; i < in.size(); ++i)
        complement = std::max(complement, std::abs(static_cast<double>(kept[i] + taken[i] - in[i - 1024])));
    EXPECT_LT(complement, 1e-4);

    const std::vector<float> silence(in.size(), 0.0f);
    double seen = 0.0;
    f.reset();
    (void)sfRun(f, in, 512, [&](int, const float* p, float*, int n) noexcept { for (int k = 0; k < n; ++k) seen = std::max(seen, static_cast<double>(p[k])); }, &silence);
    EXPECT_EQ(seen, 0.0);
}

// New: the readout of a per-bin curve. A notch one bin wide shows at the
// point that covers it, its sign kept; the points span 20 Hz to 20 kHz; a
// point with no bin in it reads between the two around it; a frame of the
// wrong size or channel changes nothing.
DSPARK_TEST(SpectralReadout_keeps_the_largest_magnitude_between_points)
{
    using R = SpectralReadout<float>;
    const double binHz = 48000.0 / 4096.0;
    const int bins = 2049;
    auto r = std::make_unique<R>();
    r->prepare(binHz, bins);
    std::vector<double> curve(static_cast<size_t>(bins), 1.0);
    curve[85] = -9.0;                       // 996 Hz
    r->publish(0, curve.data(), bins);
    const auto pointOf = [](double hz) {
        return static_cast<int>(std::lround((R::kPoints - 1) * std::log(hz / 20.0) / std::log(1000.0)));
    };
    EXPECT_EQ(r->value(0, pointOf(1000.0)), -9.0f);
    EXPECT_EQ(r->value(0, pointOf(300.0)), 1.0f);
    EXPECT_EQ(r->value(0, 0), 1.0f);        // 20 Hz: narrower than a bin
    EXPECT_EQ(r->value(1, pointOf(1000.0)), 0.0f);
    EXPECT_EQ(r->extreme(), -9.0f);
    EXPECT_NEAR(R::frequency(0), 20.0, 1e-9);
    EXPECT_NEAR(R::frequency(R::kPoints - 1), 20000.0, 1e-6);

    std::vector<double> other(static_cast<size_t>(bins), 4.0);
    r->publish(0, other.data(), bins - 1);
    r->publish(2, other.data(), bins);
    r->publish(-1, other.data(), bins);
    EXPECT_EQ(r->value(0, pointOf(1000.0)), -9.0f);
    EXPECT_EQ(r->value(0, -1), 0.0f);
    EXPECT_EQ(r->value(0, R::kPoints), 0.0f);
    r->clear();
    EXPECT_EQ(r->extreme(), 0.0f);
}

// New: SpectralEnvelope::setPasses() and setTaper(). Two passes of a
// smoothing 1 / sqrt(2) as wide keep the equivalent width and lose the tails
// of one pass: a narrow line raises the envelope under itself less, so it
// stands over it more. The taper narrows the smoothing above its corner.
DSPARK_TEST(SpectralEnvelope_two_passes_and_taper)
{
    const int n = 2049, centre = 512;
    std::vector<float> in(static_cast<size_t>(n)), out(static_cast<size_t>(n));
    // A rise of 10 dB about an octave wide, in decibels, and a line of 20 dB on its crown.
    for (int k = 0; k < n; ++k)
    {
        const double oct = std::log2(std::max(1, k) / static_cast<double>(centre));
        in[static_cast<size_t>(k)] = static_cast<float>(10.0 * std::exp(-oct * oct / 0.5));
    }
    const std::vector<float> plain = in;
    in[static_cast<size_t>(centre)] += 20.0f;
    SpectralEnvelope<float> e;
    e.prepare(n, 1.0 / 3.0);
    const auto read = [&](const std::vector<float>& spectrum, double& rise, double& line) {
        e.resonances(spectrum.data(), out.data());
        rise = 0.0;
        for (int k = centre / 4; k < centre * 4; ++k) rise = std::max(rise, static_cast<double>(out[static_cast<size_t>(k)]));
        line = static_cast<double>(out[static_cast<size_t>(centre)]);
    };
    double rise1 = 0.0, rise2 = 0.0, riseTaper = 0.0, line1 = 0.0, line2 = 0.0, unused = 0.0;
    read(plain, rise1, unused);
    read(in, unused, line1);
    e.setPasses(2);
    EXPECT_EQ(e.getPasses(), 2);
    read(plain, rise2, unused);
    read(in, unused, line2);
    e.setTaper(128.0, 1.0);
    read(plain, riseTaper, unused);
    std::printf("  [envelope] the rise stands %.2f dB over one pass, %.2f over two, %.2f with the taper; the line %.2f and %.2f dB\n",
                rise1, rise2, riseTaper, line1, line2);
    EXPECT_GT(line2, line1);
    EXPECT_LT(riseTaper, rise2);
    e.setPasses(-3);
    EXPECT_EQ(e.getPasses(), 1);
    e.setTaper(std::numeric_limits<double>::quiet_NaN(), 1.0);
    e.setTaper(0.0, 0.0);
    read(plain, unused, line1);
    EXPECT_NEAR(unused, rise1, 1e-6);
}

// New: SpectralFilter::setShortKernel(). The impulse response is cut to half
// the transform and tapered over its whole length: a cut rings for a shorter
// time after the event (the energy of the response past half a window falls
// by some 10 dB) and keeps its depth.
DSPARK_TEST(SpectralFilter_short_kernel_rings_for_less_time)
{
    const AudioSpec s = spec(48000.0, 512, 1);
    for (const int half : { 3, 12 })
    {
        // A cut of 24 dB, `half` bins to each side of 3 kHz.
        const auto cut = [half](int, const float*, float* gain, int bins) noexcept {
            const int centre = static_cast<int>(std::lround(3000.0 / 24000.0 * (bins - 1)));
            for (int k = centre - half; k <= centre + half; ++k)
                if (k >= 0 && k < bins) gain[k] = 0.0631f;
        };
        double late[2] = { 0.0, 0.0 }, depth[2] = { 0.0, 0.0 };
        for (const int kind : { 0, 1 })
        {
            SpectralFilter<float> f;
            f.prepare(s, 1024, 2, 4);
            f.setShortKernel(kind == 1);
            EXPECT_TRUE(f.isShortKernel() == (kind == 1));
            std::vector<float> click(16384, 0.0f);
            click[4096] = 1.0f;
            const auto h = sfRun(f, click, 512, cut);
            // The response starts 1024 samples after the click: its energy from half a window on, against all of it.
            double all = 0.0, tail = 0.0;
            for (size_t i = 4096 + 1024; i < h.size(); ++i)
            {
                const double e = static_cast<double>(h[i]) * h[i];
                all += e;
                if (i >= 4096 + 1024 + 512) tail += e;
            }
            late[kind] = 10.0 * std::log10(std::max(tail / all, 1e-30));
            f.reset();
            std::vector<float> tone(24000);
            for (size_t i = 0; i < tone.size(); ++i) tone[i] = static_cast<float>(0.5 * std::sin(2.0 * 3.14159265358979323846 * 3000.0 * static_cast<double>(i) / 48000.0));
            const auto y = sfRun(f, tone, 512, cut);
            double in2 = 0.0, out2 = 0.0;
            for (size_t i = 12000; i < tone.size(); ++i) { in2 += static_cast<double>(tone[i]) * tone[i]; out2 += static_cast<double>(y[i]) * y[i]; }
            depth[kind] = 10.0 * std::log10(std::max(out2 / in2, 1e-30));
        }
        std::printf("  [filter] a cut %d bins wide: past half a window %.1f dB of the response's energy, %.1f with the short kernel; depth %.1f and %.1f dB\n",
                    2 * half + 1, late[0], late[1], depth[0], depth[1]);
        EXPECT_LT(late[1], late[0] - 3.0);
        EXPECT_LT(depth[1], -6.0);
    }
}

// New: SpectralFocus. The complex spectrum smoothed across frequency, with
// the time origin on the window's peak: each bin is read through a window of
// its own, shorter as frequency rises. A noise reads the same through it (the
// powers are scaled by each bin's own window), and a tone that starts is seen
// sooner in the top than through the whole window.
DSPARK_TEST(SpectralFocus_shortens_the_window_as_frequency_rises)
{
    constexpr int kN = 2048, kBins = kN / 2 + 1, kHop = 64;
    std::vector<double> window(kN);
    WindowFunctions<double>::hann(window.data(), kN, true);
    FFTReal<double> fft(kN);
    SpectralFocus<double> focus;
    focus.prepare(window.data(), kN, kN, 1.0 / 3.0);
    EXPECT_EQ(focus.getNumBins(), kBins);
    std::vector<double> frame(kN), spectrum(kN + 2), focused(kBins), plain(kBins);

    // A white noise, many frames: the mean power per octave through the focus against the plain one.
    {
        const std::vector<float> noise = sfNoise(48000 * 2, 5u);
        std::vector<double> sumFocused(kBins, 0.0), sumPlain(kBins, 0.0);
        for (size_t at = 0; at + kN <= noise.size(); at += 512)
        {
            for (int i = 0; i < kN; ++i) frame[static_cast<size_t>(i)] = static_cast<double>(noise[at + static_cast<size_t>(i)]) * window[static_cast<size_t>(i)];
            fft.forward(frame.data(), spectrum.data());
            focus.power(spectrum.data(), focused.data());
            for (int k = 0; k < kBins; ++k)
            {
                sumFocused[static_cast<size_t>(k)] += focused[static_cast<size_t>(k)];
                sumPlain[static_cast<size_t>(k)] += spectrum[2 * static_cast<size_t>(k)] * spectrum[2 * static_cast<size_t>(k)]
                                                  + spectrum[2 * static_cast<size_t>(k) + 1] * spectrum[2 * static_cast<size_t>(k) + 1];
            }
        }
        double worst = 0.0;
        for (int lo = 8; lo < kBins / 2; lo *= 2)
        {
            double a = 0.0, b = 0.0;
            for (int k = lo; k < 2 * lo; ++k) { a += sumFocused[static_cast<size_t>(k)]; b += sumPlain[static_cast<size_t>(k)]; }
            worst = std::max(worst, std::abs(10.0 * std::log10(a / b)));
            std::printf("  [focus] bins %d to %d: %+.2f dB\n", lo, 2 * lo - 1, 10.0 * std::log10(a / b));
        }
        std::printf("  [focus] a white noise by octaves: the focused power stands within %.2f dB of the plain one\n", worst);
        EXPECT_LT(worst, 0.4);
    }

    // A tone that starts: hops until its bin reaches 10 % and 90 % of its final power.
    const auto rise = [&](double hz, bool useFocus) {
        const int start = 4096, total = 4096 + 3 * kN;
        std::vector<double> x(static_cast<size_t>(total), 0.0);
        for (int i = start; i < total; ++i) x[static_cast<size_t>(i)] = std::sin(2.0 * 3.14159265358979323846 * hz * (i - start) / 48000.0);
        const int bin = static_cast<int>(std::lround(hz / 48000.0 * kN));
        std::vector<double> track;
        for (int at = start - kN; at + kN <= total; at += kHop)
        {
            for (int i = 0; i < kN; ++i) frame[static_cast<size_t>(i)] = x[static_cast<size_t>(at + i)] * window[static_cast<size_t>(i)];
            fft.forward(frame.data(), spectrum.data());
            if (useFocus)
            {
                focus.power(spectrum.data(), focused.data());
                track.push_back(focused[static_cast<size_t>(bin)]);
            }
            else
            {
                track.push_back(spectrum[2 * static_cast<size_t>(bin)] * spectrum[2 * static_cast<size_t>(bin)]
                              + spectrum[2 * static_cast<size_t>(bin) + 1] * spectrum[2 * static_cast<size_t>(bin) + 1]);
            }
        }
        const double last = track.back();
        int low = -1, high = -1;
        for (size_t i = 0; i < track.size(); ++i)
        {
            if (low < 0 && track[i] >= 0.1 * last) low = static_cast<int>(i);
            if (high < 0 && track[i] >= 0.9 * last) high = static_cast<int>(i);
        }
        return 1000.0 * (high - low) * kHop / 48000.0;   // ms
    };
    const double plainTop = rise(8000.0, false), focusTop = rise(8000.0, true);
    const double plainLow = rise(100.0, false), focusLow = rise(100.0, true), focusMid = rise(1000.0, true);
    std::printf("  [focus] a tone that starts, 10 to 90 %% of its power: 8 kHz in %.1f ms through the focus (%.1f plain), 1 kHz in %.1f, 100 Hz in %.1f (%.1f plain)\n",
                focusTop, plainTop, focusMid, focusLow, plainLow);
    EXPECT_LT(focusTop, 0.5 * plainTop);
    EXPECT_LT(focusTop, focusMid);
    EXPECT_LT(focusMid, focusLow + 1.0);
}

// New: SpectralFilter::setTimeFocus(). The design is given each bin's power
// through a stretch of the window of its own: a noise reads the same by
// octaves (the padded transform included), and a tone that starts at 8 kHz
// goes from nothing to all of its power in fewer frames.
DSPARK_TEST(SpectralFilter_time_focus_gives_the_design_a_shorter_window_at_the_top)
{
    const AudioSpec s = spec(48000.0, 512, 1);
    const double binHz = 48000.0 / 4096.0;
    const auto octave = [&](const std::vector<double>& mean, double lowHz) {
        double sum = 0.0;
        int count = 0;
        for (int k = static_cast<int>(lowHz / binHz); k < static_cast<int>(2.0 * lowHz / binHz); ++k) { sum += mean[static_cast<size_t>(k)]; ++count; }
        return 10.0 * std::log10(std::max(sum / std::max(count, 1), 1e-30));
    };
    std::vector<float> noise(48000 * 4);
    {
        uint32_t state = 12345u;
        for (auto& x : noise) { state = state * 1664525u + 1013904223u; x = 0.1f * (static_cast<float>(state >> 8) / 8388608.0f - 1.0f); }
    }
    std::vector<float> start(48000, 0.0f);
    for (size_t i = 24000; i < start.size(); ++i) start[i] = static_cast<float>(0.25 * std::sin(2.0 * 3.14159265358979323846 * 8000.0 * static_cast<double>(i) / 48000.0));
    double apart = 0.0;
    int between[2] = { 0, 0 };
    std::vector<double> means[2];
    for (const int kind : { 0, 1 })
    {
        SpectralFilter<float> f;
        f.prepare(s, 2048, 2, 4);
        f.setTimeFocus(kind == 1);
        EXPECT_TRUE(f.isTimeFocus() == (kind == 1));
        std::vector<double> mean;
        int frames = 0;
        (void)sfRun(f, noise, 512, [&](int, const float* power, float*, int bins) noexcept {
            if (mean.empty()) mean.assign(static_cast<size_t>(bins), 0.0);
            for (int k = 0; k < bins; ++k) mean[static_cast<size_t>(k)] += static_cast<double>(power[k]);
            ++frames;
        });
        for (auto& m : mean) m /= std::max(frames, 1);
        means[kind] = mean;
        f.reset();
        std::vector<double> lobe;
        (void)sfRun(f, start, 512, [&](int, const float* power, float*, int bins) noexcept {
            const int centre = static_cast<int>(std::lround(8000.0 / binHz));
            double sum = 0.0;
            for (int k = centre - 200; k <= centre + 200; ++k)
                if (k >= 0 && k < bins) sum += static_cast<double>(power[k]);
            lobe.push_back(sum);
        });
        for (const double v : lobe)
            if (v > 0.1 * lobe.back() && v < 0.9 * lobe.back()) ++between[kind];
    }
    for (const double low : { 250.0, 1000.0, 4000.0, 8000.0 })
        apart = std::max(apart, std::abs(octave(means[1], low) - octave(means[0], low)));
    std::printf("  [filter] with the focus a noise reads within %.2f dB by octaves; a tone that starts at 8 kHz: %d frames part of the way, %d with the focus\n",
                apart, between[0], between[1]);
    EXPECT_LT(apart, 0.4);
    EXPECT_LT(between[1], between[0]);
}

// More bands in the low end, and the same bands over a second spectrum. The
// layout starts from the 72 bands uniform in Bark and lets none be wider
// than a sixth of an octave: the octave rules in the low end and the Bark
// layout from where its bands are the narrower ones. A band stands for a
// stretch of the Bark axis, and the stretches add up to the whole of it. A
// spectrum of even density reads the same through a transform at the full
// rate and through a longer one at an eighth of it.
DSPARK_TEST(AuditoryBands_detailed_layout_and_a_second_spectrum)
{
    AuditoryBands<double> plain, fine, finest, slow;
    plain.prepare(48000.0, 2048, 72, 20.0, 20000.0);
    fine.prepareDetailed(48000.0, 2048, 72, 20.0, 20000.0, 6.0);
    finest.prepareDetailed(48000.0, 2048, 72, 20.0, 20000.0, 12.0);
    EXPECT_TRUE(plain.isUniform());
    EXPECT_FALSE(fine.isUniform());
    std::printf("  [bands] %d uniform in Bark, %d with a sixth of an octave, %d with a twelfth\n",
                plain.getNumBands(), fine.getNumBands(), finest.getNumBands());
    EXPECT_EQ(plain.getNumBands(), 72);
    EXPECT_EQ(fine.getNumBands(), 87);
    EXPECT_EQ(finest.getNumBands(), 122);

    const double span = AuditoryScale::hzToBark(20000.0) - AuditoryScale::hzToBark(20.0);
    for (const auto* bands : { &plain, &fine, &finest })
    {
        double total = 0.0;
        for (int b = 0; b < bands->getNumBands(); ++b) total += bands->getWidthBark(b);
        EXPECT_NEAR(total, span, 1e-9);
        EXPECT_NEAR(bands->getCentre(0), 20.0, 1e-9);
        EXPECT_NEAR(bands->getCentre(bands->getNumBands() - 1), 20000.0, 1e-6);
    }
    // Where each rule holds, and where they meet.
    double meet = 0.0;
    for (int b = 1; b < fine.getNumBands(); ++b)
    {
        const double step = std::log2(fine.getCentre(b) / fine.getCentre(b - 1));
        EXPECT_LT(step, 1.0 / 6.0 * 1.01);
        const double inBark = fine.getBark(b) - fine.getBark(b - 1);
        EXPECT_LT(inBark, plain.getSpacing() * 1.01);
        if (meet == 0.0 && step < 0.98 / 6.0) meet = fine.getCentre(b);   // the first step the Bark layout rules
    }
    std::printf("  [bands] the octave rules up to %.0f Hz\n", meet);
    EXPECT_GT(meet, 200.0);
    EXPECT_LT(meet, 400.0);

    // An even density through the two transforms.
    slow.prepareLike(fine, 6000.0, 2048);
    EXPECT_EQ(slow.getNumBands(), fine.getNumBands());
    std::vector<double> fast(1025, 48000.0 / 2048.0), slowBins(1025, 6000.0 / 2048.0);
    std::vector<double> a(static_cast<size_t>(fine.getNumBands())), b2(static_cast<size_t>(fine.getNumBands()));
    fine.bandPowers(fast.data(), a.data());
    slow.bandPowers(slowBins.data(), b2.data());
    double worst = 0.0;
    for (int b = 0; b < fine.getNumBands(); ++b)
    {
        const double hz = fine.getCentre(b);
        if (hz < 30.0 || hz > 2000.0) continue;
        worst = std::max(worst, std::abs(a[static_cast<size_t>(b)] / b2[static_cast<size_t>(b)] - 1.0));
    }
    std::printf("  [bands] an even density through the two transforms: %.4f apart at most, 30 Hz to 2 kHz\n", worst);
    EXPECT_LT(worst, 0.05);

    // A tone of 70 Hz: the long transform puts it in its band; the short one cannot.
    std::vector<double> line(1025, 0.0);
    line[static_cast<size_t>(std::lround(70.0 / (6000.0 / 2048.0)))] = 1.0;
    slow.bandPowers(line.data(), b2.data());
    int top = 0;
    for (int b = 0; b < slow.getNumBands(); ++b)
        if (b2[static_cast<size_t>(b)] > b2[static_cast<size_t>(top)]) top = b;
    EXPECT_NEAR(slow.getCentre(top), 70.0, 5.0);

    // The total loudness is the integral over Bark whatever the layout.
    std::vector<double> flat(static_cast<size_t>(fine.getNumBands()), 2.0), flatPlain(72, 2.0);
    EXPECT_NEAR(fine.totalLoudness(flat.data()), plain.totalLoudness(flatPlain.data()), 1e-9);
}

// Defect: where no bin fell between two points of the display the nearest
// one was held, so the low end was drawn as a staircase; and 128 points
// cannot draw a twelfth of an octave.
DSPARK_TEST(SpectralReadout_draws_between_bins_without_steps)
{
    using R = SpectralReadout<float>;
    auto r = std::make_unique<R>();
    const double binHz = 48000.0 / 4096.0;
    const int bins = 2049;
    r->prepare(binHz, bins);
    std::vector<double> ramp(static_cast<size_t>(bins));
    for (int k = 0; k < bins; ++k) ramp[static_cast<size_t>(k)] = 0.01 * static_cast<double>(k) * binHz;
    r->publish(0, ramp.data(), bins);
    int repeated = 0;
    double worst = 0.0;
    for (int i = 0; i < R::kPoints; ++i)
    {
        const double hz = R::frequency(i);
        if (hz > 200.0) break;
        if (i > 0 && r->value(0, i) == r->value(0, i - 1)) ++repeated;
        worst = std::max(worst, std::abs(static_cast<double>(r->value(0, i)) - 0.01 * hz));
    }
    const double pointsPerOctave = static_cast<double>(R::kPoints - 1) / std::log2(1000.0);
    std::printf("  [readout] %d points repeat the one before under 200 Hz, %.3f off the curve, %.1f points an octave\n", repeated, worst, pointsPerOctave);
    EXPECT_EQ(repeated, 0);
    EXPECT_LT(worst, 0.02);
    EXPECT_GT(pointsPerOctave, 96.0);
}

namespace {

constexpr double kDfPi = 3.14159265358979323846;

template <class Curve>
std::vector<float> dfRun(DetailFilter<float>& f, std::vector<float> x, int block, Curve&& curve)
{
    for (size_t off = 0; off < x.size(); off += static_cast<size_t>(block))
    {
        float* ch[1] = { x.data() + off };
        f.processBlock(AudioBufferView<float>(ch, 1, static_cast<int>(std::min(static_cast<size_t>(block), x.size() - off))),
                       [&](int, float* db) noexcept { curve(db); });
    }
    return x;
}

std::vector<float> dfNoise(size_t n, uint32_t seed)
{
    std::vector<float> x(n);
    for (auto& s : x)
    {
        seed = seed * 1664525u + 1013904223u;
        s = static_cast<float>(0.3 * static_cast<double>(static_cast<int32_t>(seed)) / 2147483648.0);
    }
    return x;
}

} // namespace

// New: DetailFilter. A flat curve is the programme, late by the latency it
// reports, at every rate; what it lets hear as removed is then silence, and
// with a curve it is the programme less the output.
DSPARK_TEST(DetailFilter_flat_curve_is_the_programme_late_by_its_latency)
{
    for (const double rate : { 8000.0, 22050.0, 44100.0, 48000.0, 88200.0, 96000.0, 176400.0, 192000.0 })
    {
        auto f = std::make_unique<DetailFilter<float>>();
        f->prepare(AudioSpec { rate, 256, 1 });
        const int expected = rate > 176000.0 ? 8192 : (rate > 88000.0 ? 4096 : 2048);
        EXPECT_EQ(f->getLatency(), expected);
        const std::vector<float> in = dfNoise(40000, 3u);
        const std::vector<float> out = dfRun(*f, in, 256, [](float* db) { std::fill_n(db, DetailFilter<float>::kPoints, 0.0f); });
        double worst = 0.0;
        const size_t late = static_cast<size_t>(f->getLatency());
        for (size_t i = late; i < in.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(out[i]) - in[i - late]));
        std::printf("  [detail filter] %.0f Hz: latency %d, a flat curve %.2e from the programme\n", rate, f->getLatency(), worst);
        EXPECT_LT(worst, 2e-6);
    }
    const auto wavy = [](float* db) {
        for (int i = 0; i < DetailFilter<float>::kPoints; ++i) db[i] = static_cast<float>(-6.0 + 6.0 * std::sin(0.07 * i));
    };
    const std::vector<float> in = dfNoise(48000, 5u);
    auto a = std::make_unique<DetailFilter<float>>(), b = std::make_unique<DetailFilter<float>>();
    b->setRemovalListen(true);
    a->prepare(AudioSpec { 48000.0, 256, 1 });
    b->prepare(AudioSpec { 48000.0, 256, 1 });
    const std::vector<float> kept = dfRun(*a, in, 256, wavy), taken = dfRun(*b, in, 256, wavy);
    double worst = 0.0;
    for (size_t i = 2048; i < in.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(kept[i] + taken[i]) - in[i - 2048]));
    EXPECT_LT(worst, 1e-5);
}

// DetailLatency::Block: at every rate a flat curve is the programme late by
// getLatency(), kept and taken out add up to it, whatever the blocks.
DSPARK_TEST(DetailFilter_by_the_block_is_exact_and_late_by_its_latency)
{
    using Filter = DetailFilter<float, DetailLatency::Block>;
    const auto run = [](Filter& f, std::vector<float> x, int block, double depth) {
        for (size_t off = 0; off < x.size(); off += static_cast<size_t>(block))
        {
            float* ch[1] = { x.data() + off };
            const int count = static_cast<int>(std::min(x.size() - off, static_cast<size_t>(block)));
            int hops = 0;
            f.processBlock(AudioBufferView<float>(ch, 1, count), [&](int, float* db) {
                ++hops;
                for (int i = 0; i < Filter::kPoints; ++i) db[i] = static_cast<float>(depth * std::sin(0.07 * i));
            });
        }
        return x;
    };
    for (const double rate : { 8000.0, 16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 88200.0, 96000.0, 176400.0, 192000.0, 384000.0 })
    {
        auto f = std::make_unique<Filter>();
        f->prepare(AudioSpec { rate, 256, 1 });
        const std::vector<float> in = dfNoise(30000, 3u);
        const auto late = static_cast<size_t>(f->getLatency());
        const std::vector<float> flat = run(*f, in, 256, 0.0);
        double worst = 0.0;
        for (size_t i = late; i < in.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(flat[i]) - in[i - late]));
        EXPECT_LT(worst, 2e-6);

        auto kept = std::make_unique<Filter>(), taken = std::make_unique<Filter>(), small = std::make_unique<Filter>();
        taken->setRemovalListen(true);
        for (auto* p : { kept.get(), taken.get(), small.get() }) p->prepare(AudioSpec { rate, 256, 1 });
        const std::vector<float> a = run(*kept, in, 256, 6.0), b = run(*taken, in, 256, 6.0), c = run(*small, in, 37, 6.0);
        worst = 0.0;
        for (size_t i = late; i < in.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(a[i] + b[i]) - in[i - late]));
        EXPECT_LT(worst, 1e-5);
        EXPECT_TRUE(a == c);
    }
}

// New: the output does not depend on how the stream is cut, with a curve on the move.
DSPARK_TEST(DetailFilter_does_not_depend_on_the_block_size)
{
    const auto render = [](int block) {
        auto f = std::make_unique<DetailFilter<float>>();
        f->prepare(AudioSpec { 48000.0, 512, 1 });
        int hop = 0;
        return dfRun(*f, dfNoise(48000, 7u), block, [&hop](float* db) {
            ++hop;
            for (int i = 0; i < DetailFilter<float>::kPoints; ++i) db[i] = static_cast<float>(5.0 * std::sin(0.05 * i + 0.4 * hop));
        });
    };
    const std::vector<float> whole = render(512);
    EXPECT_TRUE(render(37) == whole);
    EXPECT_TRUE(render(1) == whole);
}

// New: asked 12 dB between lines and the gaps next to them, the filter plays
// a sixth of an octave from 50 Hz, a twelfth from 100 Hz and a 24th from 200 Hz.
DSPARK_TEST(DetailFilter_plays_the_detail_at_every_frequency)
{
    using F = DetailFilter<float>;
    constexpr size_t look = 65536, at = 16384;
    struct Case { double hz, parts, least; };
    std::vector<Case> cases { { 50.0, 6.0, 0.7 } };
    for (const double hz : { 100.0, 200.0, 350.0, 500.0, 700.0, 850.0, 1000.0, 1400.0, 4000.0, 10000.0 })
    {
        cases.push_back({ hz, 6.0, 0.7 });
        cases.push_back({ hz, 12.0, 0.7 });
        if (hz >= 200.0) cases.push_back({ hz, 24.0, 0.5 });
    }
    for (const Case& c : cases)
    {
        auto f = std::make_unique<F>();
        f->prepare(AudioSpec { 48000.0, 512, 1 });
        std::array<float, static_cast<size_t>(F::kPoints)> asked {};
        for (int i = 0; i < F::kPoints; ++i)
        {
            const double away = std::log2(F::frequency(i) / c.hz) * c.parts;
            if (std::abs(away) <= 5.0) asked[static_cast<size_t>(i)] = static_cast<float>(-6.0 - 6.0 * std::cos(kDfPi * away));
        }
        std::vector<float> impulse(at + look + 4096, 0.0f);
        impulse[at] = 1.0f;
        const std::vector<float> out = dfRun(*f, impulse, 512, [&](float* db) { std::copy(asked.begin(), asked.end(), db); });
        FFTReal<double> fft(look);
        std::vector<double> h(look), spectrum(look + 2);
        for (size_t i = 0; i < look; ++i) h[i] = out[at + static_cast<size_t>(f->getLatency()) - 1024 + i];
        fft.forward(h.data(), spectrum.data());
        const auto played = [&](double steps) {
            const double hz = c.hz * std::pow(2.0, steps / c.parts), bin = hz * static_cast<double>(look) / 48000.0;
            const auto k = static_cast<size_t>(bin);
            const auto level = [&](size_t n) {
                return 10.0 * std::log10(spectrum[2 * n] * spectrum[2 * n] + spectrum[2 * n + 1] * spectrum[2 * n + 1] + 1e-30);
            };
            return level(k) + (bin - static_cast<double>(k)) * (level(k + 1) - level(k));
        };
        const double apart = 0.5 * (played(-1.0) + played(1.0)) - (played(-2.0) + played(0.0) + played(2.0)) / 3.0;
        std::printf("  [detail filter] %5.0f Hz 1/%2.0f oct: plays %6.2f dB of 12\n", c.hz, c.parts, apart);
        EXPECT_GT(apart, 12.0 * c.least);
    }
}

// New: the low part leaves no images of the programme and no aliases of the
// top, under cuts and boosts of everything it plays, and plays those levels.
DSPARK_TEST(DetailFilter_low_part_leaves_no_images)
{
    using F = DetailFilter<float>;
    for (const double amount : { -24.0, -12.0, 18.0 })
        for (const double hz : { 100.0, 300.0, 700.0, 1200.0, 2000.0, 2400.0, 2600.0, 2800.0, 3000.0, 3200.0, 3400.0, 4000.0, 5000.0, 5400.0, 5800.0, 11600.0 })
        {
            const auto asked = [amount](double at) { return amount * std::clamp(std::log2(900.0 / at), 0.0, 1.0); };
            auto f = std::make_unique<F>();
            f->prepare(AudioSpec { 48000.0, 512, 1 });
            std::vector<float> x(72000);
            for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(0.1 * std::sin(2.0 * kDfPi * hz * static_cast<double>(i) / 48000.0));
            const std::vector<float> out = dfRun(*f, x, 512, [&](float* db) {
                for (int i = 0; i < F::kPoints; ++i) db[i] = static_cast<float>(asked(F::frequency(i)));
            });
            const auto line = [&](double at) {
                double re = 0.0, im = 0.0;
                for (size_t i = out.size() - 24000; i < out.size(); ++i)
                {
                    re += out[i] * std::cos(2.0 * kDfPi * at * static_cast<double>(i) / 48000.0);
                    im += out[i] * std::sin(2.0 * kDfPi * at * static_cast<double>(i) / 48000.0);
                }
                return 20.0 * std::log10(2.0 * std::sqrt(re * re + im * im) / 24000.0 / 0.1 + 1e-15);
            };
            double image = -300.0;
            for (const double slow : { 6000.0, 12000.0, 18000.0 })
                for (const double at : { std::abs(slow - hz), slow + hz })
                    if (at > 20.0 && std::abs(at - hz) > 1.0) image = std::max(image, line(at));
            const double error = line(hz) - asked(hz);
            std::printf("  [detail filter] %+.0f dB below 900 at %5.0f Hz: off by %+.3f dB, images %.1f dBc\n", amount, hz, error, image);
            EXPECT_NEAR(error, 0.0, hz < 1000.0 ? 0.5 : 0.1);
            EXPECT_LT(image, -80.0);
        }
}

// New: a move of the curve reaches the low and the high part at the same
// instant of the programme, and the feed has given the whole hop by then.
DSPARK_TEST(DetailFilter_moves_both_parts_at_once)
{
    using F = DetailFilter<float>;
    const auto crossing = [](double hz) {
        auto f = std::make_unique<F>();
        f->prepare(AudioSpec { 48000.0, 512, 1 });
        std::vector<float> x(96000);
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(std::sin(2.0 * kDfPi * hz * static_cast<double>(i) / 48000.0));
        int given = 0;
        bool whole = true;
        for (size_t off = 0; off < x.size(); off += 375)
        {
            float* ch[1] = { x.data() + off };
            f->processBlock(AudioBufferView<float>(ch, 1, 375),
                            [&](int, int count) noexcept { given += count; },
                            [&](int, float* db) noexcept {
                                whole = whole && given % f->getHopSize() == 0;
                                std::fill_n(db, F::kPoints, given > 48000 ? -12.0f : 0.0f);
                            });
        }
        for (size_t at = 44000; at + 480 < x.size(); at += 8)
        {
            double re = 0.0, im = 0.0;
            for (size_t i = at; i < at + 480; ++i)
            {
                re += x[i] * std::cos(2.0 * kDfPi * hz * static_cast<double>(i) / 48000.0);
                im += x[i] * std::sin(2.0 * kDfPi * hz * static_cast<double>(i) / 48000.0);
            }
            if (std::sqrt(re * re + im * im) < 120.0) return whole ? static_cast<int>(at) : -1;
        }
        return -2;
    };
    const int low = crossing(100.0), high = crossing(5000.0);
    std::printf("  [detail filter] a move of -12 dB crosses its half at %d samples at 100 Hz, %d at 5 kHz\n", low, high);
    EXPECT_GT(low, 0);
    EXPECT_GT(high, 0);
    EXPECT_LT(std::abs(low - high), 384);
}

namespace {

using DaPower = std::array<float, static_cast<size_t>(DetailAnalysis<float>::kPoints)>;

DaPower daRead(double rate, double width, const std::vector<float>& x, int chunk = 256)
{
    auto a = std::make_unique<DetailAnalysis<float>>();
    a->setWidth(width);
    a->prepare(AudioSpec { rate, 512, 1 });
    const int hop = rate > 176000.0 ? 1024 : (rate > 88000.0 ? 512 : 256);
    int held = 0;
    for (size_t at = 0; at < x.size();)
    {
        const int n = std::min({ chunk, hop - held, static_cast<int>(x.size() - at) });
        a->feed(0, x.data() + at, n);
        at += static_cast<size_t>(n);
        held += n;
        if (held == hop)
        {
            held = 0;
            a->update(1);
        }
    }
    DaPower p {};
    a->read(0, p.data());
    return p;
}

double daAt(const DaPower& p, double hz)
{
    const double last = static_cast<double>(p.size() - 1);
    const double u = std::clamp(last * std::log(hz / 20.0) / std::log(1000.0), 0.0, last);
    const auto a = std::min(static_cast<size_t>(u), p.size() - 2);
    const double v = p[a] + (u - static_cast<double>(a)) * (p[a + 1] - p[a]);
    return 10.0 * std::log10(v + 1e-30);
}

void daAdd(std::vector<float>& x, double rate, double hz, double amp, double phase = 0.0)
{
    for (size_t i = 0; i < x.size(); ++i)
        x[i] += static_cast<float>(amp * std::sin(2.0 * kDfPi * hz * static_cast<double>(i) / rate + phase));
}

} // namespace

// New: DetailAnalysis. A line reads its level whatever the frequency, the
// width and the rate, so a threshold in dB means the same everywhere.
DSPARK_TEST(DetailAnalysis_line_reads_its_level)
{
    for (const double rate : { 22050.0, 44100.0, 48000.0, 96000.0, 192000.0 })
    {
        double worst = 0.0, worstHz = 0.0, worstWidth = 0.0;
        for (const double width : { 1.0, 1.0 / 3.0, 1.0 / 12.0, 1.0 / 24.0 })
            for (const double hz : { 50.0, 97.3, 203.0, 433.0, 997.0, 2311.0, 4001.0, 7919.0, 15013.0, 18500.0 })
            {
                if (hz > 0.4 * rate) continue;
                std::vector<float> x(static_cast<size_t>(0.75 * rate));
                daAdd(x, rate, hz, 0.1);
                const double off = daAt(daRead(rate, width, x), hz) + 20.0;
                if (std::abs(off) > std::abs(worst)) { worst = off; worstHz = hz; worstWidth = width; }
            }
        std::printf("  [detail analysis] %.0f Hz: a line at -20 dB off by %+.2f dB at worst (%.0f Hz, 1/%.0f oct)\n", rate, worst, worstHz, 1.0 / worstWidth);
        EXPECT_LT(std::abs(worst), 1.0);
    }
}

// New: five lines two widths apart and the gaps between them, a sixth of an
// octave from 50 Hz, a twelfth from 100 Hz, a 24th from 200 Hz; an octave
// wide, the same lines are one broad shape.
DSPARK_TEST(DetailAnalysis_tells_the_detail_apart)
{
    struct Case { double hz, parts; };
    std::vector<Case> cases { { 50.0, 6.0 } };
    for (const double hz : { 100.0, 200.0, 350.0, 500.0, 700.0, 1000.0, 1400.0, 2500.0, 4000.0, 10000.0 })
    {
        cases.push_back({ hz, 6.0 });
        cases.push_back({ hz, 12.0 });
        if (hz >= 200.0) cases.push_back({ hz, 24.0 });
    }
    for (const Case& c : cases)
    {
        std::vector<float> x(48000);
        for (int j = -2; j <= 2; ++j) daAdd(x, 48000.0, c.hz * std::exp2(2.0 * j / c.parts), 0.1, 1.3 * j);
        const auto apart = [&](const DaPower& p) {
            const auto at = [&](double steps) { return daAt(p, c.hz * std::exp2(steps / c.parts)); };
            return (at(-2.0) + at(0.0) + at(2.0)) / 3.0 - 0.5 * (at(-1.0) + at(1.0));
        };
        const double fine = apart(daRead(48000.0, 1.0 / c.parts, x)), wide = apart(daRead(48000.0, 1.0, x));
        std::printf("  [detail analysis] %5.0f Hz 1/%2.0f oct: lines %5.1f dB over the gaps, %4.1f an octave wide\n", c.hz, c.parts, fine, wide);
        EXPECT_GT(fine, 12.0);
        EXPECT_LT(wide, 3.0);
    }
}

// New: the top follows an onset in milliseconds at the finest width, and
// nothing above the levels' bands folds into the low end.
DSPARK_TEST(DetailAnalysis_top_is_quick_and_does_not_fold)
{
    std::vector<float> x(50304);
    for (size_t i = 48000; i < x.size(); ++i) x[i] = static_cast<float>(0.1 * std::sin(2.0 * kDfPi * 10000.0 * static_cast<double>(i) / 48000.0));
    const double onset = daAt(daRead(48000.0, 1.0 / 24.0, x), 10000.0) + 20.0;
    std::printf("  [detail analysis] 48 ms into a tone at 10 kHz: %+.2f dB from its level\n", onset);
    EXPECT_LT(std::abs(onset), 1.0);

    double folded = -300.0;
    for (const double hz : { 2900.0, 5900.0, 6100.0, 11800.0, 12200.0, 17900.0, 18100.0 })
    {
        std::vector<float> tone(48000);
        daAdd(tone, 48000.0, hz, 1.0);
        const DaPower p = daRead(48000.0, 1.0 / 24.0, tone);
        for (const double at : { 40.0, 70.0, 100.0, 140.0, 200.0, 300.0, 420.0, 600.0, 850.0 })
            folded = std::max(folded, daAt(p, at));
    }
    std::printf("  [detail analysis] full-scale tones up high read %.1f dB under 900 Hz\n", folded);
    EXPECT_LT(folded, -80.0);
}

// New: the reading does not depend on how the stream is fed.
DSPARK_TEST(DetailAnalysis_does_not_depend_on_how_it_is_fed)
{
    const std::vector<float> x = dfNoise(24000, 11u);
    const DaPower whole = daRead(48000.0, 1.0 / 12.0, x, 256);
    EXPECT_TRUE(daRead(48000.0, 1.0 / 12.0, x, 37) == whole);
    EXPECT_TRUE(daRead(48000.0, 1.0 / 12.0, x, 1) == whole);
}

// New: a level asked of the whole band is played in the whole band, the
// crossover and the decimator's transition included, at both usual rates.
DSPARK_TEST(DetailFilter_plays_a_level_at_every_frequency)
{
    using F = DetailFilter<float>;
    constexpr size_t look = 65536, at = 16384;
    for (const double rate : { 44100.0, 48000.0 })
        for (const double asked : { -24.0, -6.0, 12.0 })
        {
            auto f = std::make_unique<F>();
            f->prepare(AudioSpec { rate, 512, 1 });
            std::vector<float> x(at + look + 4096, 0.0f);
            x[at] = 1.0f;
            const std::vector<float> out = dfRun(*f, x, 512, [&](float* db) { std::fill_n(db, F::kPoints, static_cast<float>(asked)); });
            FFTReal<double> fft(look);
            std::vector<double> h(look), spectrum(look + 2);
            for (size_t i = 0; i < look; ++i) h[i] = out[at + static_cast<size_t>(f->getLatency()) - 1024 + i];
            fft.forward(h.data(), spectrum.data());
            double worst = 0.0, worstHz = 0.0;
            for (size_t k = 28; k < look / 2; ++k)
            {
                const double hz = static_cast<double>(k) * rate / static_cast<double>(look);
                if (hz > 20000.0) break;
                const double off = 10.0 * std::log10(spectrum[2 * k] * spectrum[2 * k] + spectrum[2 * k + 1] * spectrum[2 * k + 1] + 1e-30) - asked;
                if (std::abs(off) > std::abs(worst)) { worst = off; worstHz = hz; }
            }
            std::printf("  [detail filter] %+.0f dB everywhere at %.0f Hz: off by %+.3f dB at worst (%.0f Hz)\n", asked, rate, worst, worstHz);
            EXPECT_LT(std::abs(worst), 0.1);
        }
}

// New: nothing is heard ahead of an attack: whatever the curve, what comes
// out more than a millisecond before an impulse is 80 dB under it.
DSPARK_TEST(DetailFilter_does_not_ring_ahead_of_an_attack)
{
    using F = DetailFilter<float>;
    const auto check = [](const char* name, auto&& asked) {
        constexpr size_t at = 16384;
        auto f = std::make_unique<F>();
        f->prepare(AudioSpec { 48000.0, 512, 1 });
        std::vector<float> x(at + 32768, 0.0f);
        x[at] = 1.0f;
        const std::vector<float> out = dfRun(*f, x, 512, [&](float* db) {
            for (int i = 0; i < F::kPoints; ++i) db[i] = static_cast<float>(asked(F::frequency(i)));
        });
        const size_t event = at + static_cast<size_t>(f->getLatency());
        double all = 0.0, ahead = 0.0;
        for (size_t i = 0; i < out.size(); ++i)
        {
            const double e = static_cast<double>(out[i]) * out[i];
            all += e;
            if (i + 48 < event) ahead += e;
        }
        const double db = 10.0 * std::log10(ahead / all + 1e-30);
        std::printf("  [detail filter] %-28s %.1f dB over a millisecond ahead\n", name, db);
        EXPECT_LT(db, -80.0);
    };
    check("-24 everywhere", [](double) { return -24.0; });
    check("+12 everywhere", [](double) { return 12.0; });
    check("-24 under 900", [](double hz) { return -24.0 * std::clamp(std::log2(900.0 / hz), 0.0, 1.0); });
    check("comb of 12, 1/12 oct", [](double hz) { return -6.0 - 6.0 * std::cos(kDfPi * std::log2(hz / 100.0) * 12.0); });
    for (const double centre : { 100.0, 300.0, 1000.0, 1500.0 })
        check("notch of 12, 1/12 oct", [centre](double hz) {
            const double u = std::log2(hz / centre) * 12.0;
            return -12.0 * std::exp(-u * u);
        });
}

// New: setShortKernel(). The kernels of the high part are cut to its window
// and tapered over their whole length: a cut at the top rings for a shorter
// time after the event (the energy of the response half a window after its
// peak falls by 11 to 14 dB) and keeps its depth.
DSPARK_TEST(DetailFilter_short_kernel_rings_for_less_time)
{
    using F = DetailFilter<float>;
    for (const double half : { 0.02, 0.07 })
    {
        // A cut of 24 dB, `half` an octave to each side of 3 kHz.
        const auto cut = [half](float* db) {
            for (int i = 0; i < F::kPoints; ++i) db[i] = std::abs(std::log2(F::frequency(i) / 3000.0)) <= half ? -24.0f : 0.0f;
        };
        double late[2] = { 0.0, 0.0 }, depth[2] = { 0.0, 0.0 };
        for (const int kind : { 0, 1 })
        {
            auto f = std::make_unique<F>();
            f->prepare(AudioSpec { 48000.0, 512, 1 });
            f->setShortKernel(kind == 1);
            EXPECT_TRUE(f->isShortKernel() == (kind == 1));
            std::vector<float> click(32768, 0.0f);
            click[8192] = 1.0f;
            const std::vector<float> h = dfRun(*f, click, 512, cut);
            // From the peak of the response: its energy half a window on, against all of it.
            size_t peak = 0;
            for (size_t i = 0; i < h.size(); ++i)
                if (std::abs(h[i]) > std::abs(h[peak])) peak = i;
            double all = 0.0, tail = 0.0;
            for (size_t i = peak; i < h.size(); ++i)
            {
                const double e = static_cast<double>(h[i]) * h[i];
                all += e;
                if (i >= peak + 512) tail += e;
            }
            late[kind] = 10.0 * std::log10(std::max(tail / all, 1e-30));
            f->reset();
            std::vector<float> tone(48000);
            for (size_t i = 0; i < tone.size(); ++i) tone[i] = static_cast<float>(0.5 * std::sin(2.0 * kDfPi * 3000.0 * static_cast<double>(i) / 48000.0));
            const std::vector<float> y = dfRun(*f, tone, 512, cut);
            double in2 = 0.0, out2 = 0.0;
            for (size_t i = 24000; i < tone.size(); ++i)
            {
                in2 += static_cast<double>(tone[i]) * tone[i];
                out2 += static_cast<double>(y[i]) * y[i];
            }
            depth[kind] = 10.0 * std::log10(std::max(out2 / in2, 1e-30));
        }
        std::printf("  [detail filter] a cut %.2f oct wide: half a window after its peak %.1f dB of the response's energy, %.1f with the short kernel; depth %.1f and %.1f dB\n",
                    2.0 * half, late[0], late[1], depth[0], depth[1]);
        EXPECT_LT(late[1], late[0] - 8.0);
        EXPECT_LT(depth[1], -20.0);
    }
}

// New: what the filter says it plays is what it plays, point by point from
// 25 Hz to 18 kHz, where the grid is finer than its bins too.
DSPARK_TEST(DetailFilter_says_what_it_plays)
{
    using F = DetailFilter<float>;
    constexpr size_t look = 262144, at = 65536;
    const auto check = [](const char* name, auto&& asked) {
        auto f = std::make_unique<F>();
        f->prepare(AudioSpec { 48000.0, 512, 1 });
        std::vector<float> x(at + look + 4096, 0.0f);
        x[at] = 1.0f;
        const std::vector<float> out = dfRun(*f, x, 512, [&](float* db) {
            for (int i = 0; i < F::kPoints; ++i) db[i] = static_cast<float>(asked(F::frequency(i)));
        });
        std::array<float, static_cast<size_t>(F::kPoints)> said {};
        f->getPlayedCurve(0, said.data());
        FFTReal<double> fft(look);
        std::vector<double> h(look), spectrum(look + 2);
        for (size_t i = 0; i < look; ++i) h[i] = out[at + static_cast<size_t>(f->getLatency()) - 1024 + i];
        fft.forward(h.data(), spectrum.data());
        double worst = 0.0, worstHz = 0.0;
        for (int i = 0; i < F::kPoints; ++i)
        {
            const double hz = F::frequency(i);
            if (hz < 25.0 || hz > 18000.0) continue;
            const double bin = hz * static_cast<double>(look) / 48000.0;
            const auto k = static_cast<size_t>(bin);
            const auto level = [&](size_t n) {
                return 10.0 * std::log10(spectrum[2 * n] * spectrum[2 * n] + spectrum[2 * n + 1] * spectrum[2 * n + 1] + 1e-30);
            };
            const double played = level(k) + (bin - static_cast<double>(k)) * (level(k + 1) - level(k));
            const double off = static_cast<double>(said[static_cast<size_t>(i)]) - played;
            if (std::abs(off) > std::abs(worst)) { worst = off; worstHz = hz; }
        }
        std::printf("  [detail filter] %-26s says %+.3f dB from what it plays at worst (%.1f Hz)\n", name, worst, worstHz);
        EXPECT_LT(std::abs(worst), 0.5);
    };
    check("-24 everywhere", [](double) { return -24.0; });
    for (const double parts : { 6.0, 12.0, 24.0 })
        check("comb of 12 dB", [parts](double hz) { return -6.0 - 6.0 * std::cos(kDfPi * std::log2(hz / 100.0) * parts); });
    check("squares of 11, 1/6 oct", [](double hz) { return std::sin(kDfPi * std::log2(hz / 50.0) * 6.0) > 0.5 ? 0.0 : -11.0; });
    check("squares of 11, 1/24 oct", [](double hz) { return std::sin(kDfPi * std::log2(hz / 2000.0) * 24.0) > 0.5 ? 0.0 : -11.0; });
}
