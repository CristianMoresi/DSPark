// Compare identical pitch requests through all public block sizes.
// Use the pitch after float conversion to construct every input stream.
#ifndef OSC_EXTRA_REF
#error "Set OSC_EXTRA_REF to select the interface under test."
#endif
#include "Core/Oscillator.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <new>
#include <string>
#include <string_view>

#if defined(BUILD_PAD) && defined(_MSC_VER)
#include <intrin.h>
#define PAD8 __nop(); __nop(); __nop(); __nop(); __nop(); __nop(); __nop(); __nop();
// Code linked ahead of everything else (the first name of the link order):
// 16 bytes of it per BUILD_PAD, so that a build has several layouts.
extern "C" DSPARK_NOINLINE void layoutPad()
{
    PAD8
#if BUILD_PAD >= 2
    PAD8 PAD8
#endif
#if BUILD_PAD >= 3
    PAD8 PAD8
#endif
}
#endif


extern "C" {
std::size_t extraSize();
int extraStart(void*, double, double, double);
void extraPlay(void*, double*, const double*, int, int);
double extraStop(void*);
void extraDirect(void*, double*, const double*, int);
void extraHeld(void*, double*, int);
void extraFixed(void*, double*, int, int);
void pulseA(void*, int, const float*, const float*, float, float, float*, int, int);
void pulseC(void*, int, const double*, float, float*, int, int);
std::size_t sizeA();
void openA(void*);
void closeA(void*);
void runA(void*, int, int, const float*, const float*, float, float*, int, int);
int checkA(float, const float*, const float*, int, int);
int checkLines(float, const float*, int, int, int, double*);
std::size_t secondSize();
std::size_t secondTable();
void secondInit(void*);
void secondClose(void*);
void secondStart(void*, double);
void blocksB(void*, const double*, float*, int, int, int, int);
std::size_t sizeC();
void openC(void*);
void closeC(void*);
void runC(void*, int, int, const float*, float*, int, int);
}

#define STR2(x) #x
#define STR(x) STR2(x)
namespace bench {
using Osc = dspark::Oscillator<float>;
constexpr int total = 65536;
constexpr int pitches[] = {110, 440, 880, 1760, 2640, 3520, 5280, 7040, 10560, 11900, 14080,
                           375, 750, 1500, 3000, 6000, 12000};
constexpr int lengths[] = {16, 64, 512, 1};
constexpr int shapes[] = {0, 1, 2, 3, 4};
constexpr int positions[] = {0, 96, 224, 352};
constexpr int mask = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
alignas(4096) unsigned char memory[16384];
alignas(4096) float output[total], witness[total];
alignas(4096) float hz[total], step[total], mod[total];
alignas(4096) double delta[total];

struct Lines
{
    double start[16];
    double deltaHz[16];
};

struct Request
{
    int pitch, way, block;
    int clipped = 0;
    float carrier, initial;
    Lines lines{};

    void fill()
    {
        const double base = pitch / 48000.0;
        carrier = static_cast<float>(std::min(0.25, std::exp2(std::round(std::log2(base)))));
        float levels[16];
        for (int j = 0; j < 16; ++j)
            levels[j] = static_cast<float>(pitch * (1.0 + 0.0005*j) / 48000.0);
        initial = levels[15];
        for (int j = 0; j < 16; ++j)
        {
            const double a = double(levels[(j + 15) & 15]) * 48000.0;
            const double b = double(levels[j]) * 48000.0;
            lines.start[j] = a;
            lines.deltaHz[j] = (b-a) / block;
        }
        for (int i = 0; i < total; ++i)
        {
            float value = static_cast<float>(pitch);
            if (way == 1)
                value = static_cast<float>(pitch * (1.0 + 0.003 * std::sin(6.283185307179586 * 5.5 * i / 48000.0)));
            if (way == 2)
            {
                const int idx = (i / block) & 15;
                const double a = double(levels[(idx + 15) & 15]) * 48000.0;
                const double b = double(levels[idx]) * 48000.0;
                value = static_cast<float>(a + ((b-a) / block) * (1 + i % block));
            }
            hz[i] = value;
            step[i] = value / 48000.0f;
            const volatile double units = double(value) * (0x1p52 / 48000.0);
            delta[i] = std::floor(units + 0.5) * 0x1p-52;
            mod[i] = step[i] / carrier - 1.0f;
            clipped += step[i] > 0.25f || step[i] < 0.000001f;
        }
    }
};

std::uint64_t checksum(const float* x, int n, int& missing)
{
    std::uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i)
    {
        missing += !std::isfinite(x[i]);
        h = (h ^ std::bit_cast<std::uint32_t>(x[i])) * 1099511628211ull;
    }
    return h;
}

// One loop to a function: loops that share a function share its registers.
DSPARK_NOINLINE void renderHeldBlocks(Osc& o, float* out, int n, int block)
{
    for (int i = 0; i < n; i += block) o.processBlock(out + i, static_cast<size_t>(std::min(block, n - i)));
}

DSPARK_NOINLINE void renderMovingBlocks(Osc& o, float* out, const float* pitchHz, int n, int block)
{
    for (int i = 0; i < n; i += block) o.processBlock(out + i, static_cast<size_t>(std::min(block, n - i)), pitchHz + i);
}

DSPARK_NOINLINE void renderHeldSamples(Osc& o, float* out, int n)
{
    for (int i = 0; i < n; ++i) out[i] = o.getNextSample();
}

DSPARK_NOINLINE void renderMovingSamples(Osc& o, float* out, const float* pitchHz, int n)
{
    for (int i = 0; i < n; ++i)
    {
        o.setFrequency(pitchHz[i]);
        out[i] = o.getNextSample();
    }
}

DSPARK_NOINLINE void renderRampBlocks(Osc& o, float* out, const Lines& lines, int n, int block)
{
    float pitchHz[512];
    int j = 0;
    for (int i = 0; i < n; i += block, j = (j + 1) & 15)
    {
        const int m = std::min(block, n - i);
        for (int k = 0; k < m; ++k) pitchHz[k] = static_cast<float>(lines.start[j] + lines.deltaHz[j] * (1 + k));
        o.processBlock(out + i, static_cast<size_t>(m), pitchHz);
    }
}

template<class Start, class Play, class Stop>
int trace(const Request& req, int wave, const char* kind, Start start, Play play, Stop stop, int compare = 0)
{
    double best = std::numeric_limits<double>::max(), error = 0;
    int missing = 0, differences = 0, changed = 0, flags = 0;
    std::uint64_t first = 0;
    for (int pass = 0; pass < ROUNDS; ++pass)
    {
        void* place = memory + positions[pass & 3];
        start(place);
        std::feclearexcept(FE_ALL_EXCEPT);
        const auto begin = std::chrono::steady_clock::now();
        play(place);
        const auto end = std::chrono::steady_clock::now();
        flags |= std::fetestexcept(mask);
        best = std::min(best, std::chrono::duration<double, std::nano>(end - begin).count() / total);
        const auto hash = checksum(output,total,missing);
        if (!pass)
        {
            first = hash;
            if (compare == 1) std::copy(output, output + total, witness);
            if (compare == 2)
                for (int i = 0; i < total; ++i)
                {
                    differences += std::bit_cast<std::uint32_t>(output[i]) != std::bit_cast<std::uint32_t>(witness[i]);
                    error = std::max(error, std::abs(double(output[i]) - witness[i]));
                }
        }
        else changed += first != hash;
        stop(place);
    }
    std::printf("TR %s %d %d %d %d %s %.6f %016llx %d %d %d %d %.12g\n",
                STR(CODE_SET), wave, req.pitch, req.way, req.block, kind, best,
                static_cast<unsigned long long>(first), missing, changed, flags, differences, error);
    return missing || changed || flags || differences;
}

int measure(const Request& req, int wave)
{
    int bad = 0;
    const int block = req.block;
    const bool held = req.way == 0;
    for (int table = 0; table <= 1; ++table)
    {
        auto setup = [&](void* mem) {
            auto* p = new (mem) Osc;
            p->prepare(48000.0);
            p->setWaveform(wave == 1 ? Osc::Waveform::Saw : wave == 2 ? Osc::Waveform::Square :
                           wave == 3 ? Osc::Waveform::Sine : Osc::Waveform::Triangle);
            if (wave == 4) p->setTriangleShape(Osc::TriangleShape::Linear);
            p->setAntiAliasing(table ? Osc::AntiAliasing::MinBLEP : Osc::AntiAliasing::PolyBLEP);
            p->setFrequency(static_cast<float>(req.pitch));
            p->reset();
        };
        auto play = [&](void* mem) {
            auto& o = *static_cast<Osc*>(mem);
            if (block == 1)
            {
                if (held) renderHeldSamples(o, output, total);
                else renderMovingSamples(o, output, hz, total);
            }
            else if (held) renderHeldBlocks(o, output, total, block);
            else renderMovingBlocks(o, output, hz, total, block);
        };
        auto stop = [](void* mem) { static_cast<Osc*>(mem)->~Osc(); };
        const bool extra = block == 1 || req.way == 2;
        bad += trace(req,wave,table ? "table" : "poly",setup,play,stop,extra ? 1 : 0);
        if (extra)
        {
            auto process = [&](void* mem) {
                auto& o = *static_cast<Osc*>(mem);
                if (block != 1) renderRampBlocks(o, output, req.lines, total, block);
                else if (held) renderHeldBlocks(o, output, total, block);
                else renderMovingBlocks(o, output, hz, total, block);
            };
            const char* name = block != 1 ? (table ? "tableRamp" : "polyRamp") :
                                           (table ? "tableBlock" : "polyBlock");
            bad += trace(req,wave,name,setup,process,stop,2);
        }
    }
#if SOURCES
    if (wave == 3) return bad;
    const auto a = [&](const char* label, int path, float warm, int compare) {
        return trace(req, wave, label,
                     [&](void* mem) {
                         openA(mem);
                         runA(mem,wave,-1,step,mod,warm,output,total,block);
                     },
                     [&](void* mem) { runA(mem,wave,path,step,mod,path == 7 ? warm : req.carrier,output,total,block); },closeA,compare);
    };
    if (held)
    {
        const float steady = std::min(step[0],0.25f);
        bad += a("Aone",1,steady,1);
        bad += a("Alocal",7,steady,2);
        bad += a("Aheld",0,steady,2);
        bad += a("Areset",5,steady,0);
        bad += a("Asettled",6,steady,0);
    }
    else
    {
        bad += a("Aone",1,req.carrier,1);
        bad += a("Alocal",7,req.carrier,2);
        bad += a("Amod",2,req.carrier,2);
        bad += a("Apos",3,req.carrier,2);
        if (req.way == 2) bad += a("Aramp",4,req.initial,0);
    }
    if (wave == 1 || wave == 4)
    {
        bad += trace(req,wave,"B",[](void* mem) {
                secondInit(mem);
                secondStart(mem,delta[0]);
            },[&](void* mem) { blocksB(mem,delta,output,total,block,wave,req.way); },secondClose);
    }
    if (wave != 0)
    {
        auto run = [&](int shape, const char* label) {
            return trace(req,wave,label,[&](void* mem) {
                    openC(mem);
                    runC(mem,shape,-1,hz,output,total,block);
                },[&](void* mem) { runC(mem,shape,req.way,hz,output,total,block); },closeC);
        };
        bad += run(wave,"C");
        if (wave == 2) bad += run(3,"Csquare");
    }
#endif
    return bad;
}

using D = dspark::Oscillator<double>;
alignas(4096) double pulsePitch[total], pulseY[total];

#if OSC_EXTRA_REF
void* extraPlace = nullptr;
#endif
DSPARK_NOINLINE void renderPulse64(D& osc, int n, int block)
{
#if OSC_EXTRA_REF
    (void)osc;
    extraPlay(extraPlace, pulseY, pulsePitch, n, block);
#else
    for (int i = 0; i < n; i += block)
        osc.processBlock(pulseY+i, static_cast<std::size_t>(block), pulsePitch+i);
#endif
}

DSPARK_NOINLINE void renderPitchDirect(D& osc, int n)
{
#if OSC_EXTRA_REF
    (void)osc;
    extraDirect(extraPlace, pulseY, pulsePitch, n);
#else
    for (int j = 0; j < n; ++j)
    {
        osc.setFrequency(pulsePitch[j]);
        pulseY[j] = osc.getNextSample();
    }
#endif
}

DSPARK_NOINLINE void renderPitchHeld(D& osc, int n)
{
#if OSC_EXTRA_REF
    (void)osc;
    extraHeld(extraPlace, pulseY, n);
#else
    for (int j = 0; j < n; ++j) pulseY[j] = osc.getNextSample();
#endif
}

DSPARK_NOINLINE void renderPitchFixed(D& osc, int n, int block)
{
#if OSC_EXTRA_REF
    (void)osc;
    extraFixed(extraPlace, pulseY, n, block);
#else
    for (int i = 0; i < n; i += block)
        osc.processBlock(pulseY+i, static_cast<std::size_t>(block));
#endif
}

namespace pulse_test {
using I = std::int64_t;
constexpr I scale = I(1) << 59;
constexpr I period = I(1) << 52;
constexpr double unit = 0x1p-52;


double residual(I ph, I edge, I lead, I lag)
{
    const I past = (ph * 128 + scale - edge) & (scale - 1);
    const I future = scale - past;
    const bool after = past < future;
    const I span = after ? lag : lead;
    const I left = span * 128 - (after ? past : future);
    if (span < 450360 || left <= 0) return 0.0;
    volatile I denom = std::max<I>(span, 1) * 128;
    const double r = double(left) / double(denom);
    return after ? -r * r : r * r;
}

double ideal(I ph, double width, I lead, I lag)
{
    const I edge = I(width * double(scale));
    const double level = 2.0 * ((128 * ph < edge ? 1.0 : 0.0) - width);
    return level + residual(ph, 0, lead, lag) - residual(ph, edge, lead, lag);
}

// Check the exact grid only after the last timed render. All requested
// frequencies are exact grid multiples at this rate.
void truth(int row, int block, const char* kind, double width, double initial)
{
    I phase = I(initial * double(period));
    I lag = std::llround(pulsePitch[0] * double(period) / 48000.);
    int diff = 0, pos = -1;
    double peak = 0.0;
    for (int j = 0; j < total; ++j)
    {
        const I lead = std::llround(pulsePitch[j] * double(period) / 48000.);
        if (pulsePitch[j] != double(lead) * (48000.*unit)) ++diff;
        const double ref = ideal(phase, width, lead, lag);
        const double err = std::abs(ref-pulseY[j]);
        if (err > 1e-14) ++diff;
        if (err > peak) { pos = j; peak = err; }
        phase = (phase + lead) & (period-1);
        lag = lead;
    }
    std::printf("PWQ %s %d %d %s %d %d %.17g\n", STR(CODE_SET), row, block, kind, diff, pos, peak);
}
}

template<bool IsDouble, class Start, class Play, class Stop>
int pulseTime(int row, int block, const char* kind, Start start, Play play, Stop stop, bool verify = false)
{
    double firstPhase = 0.0, firstWidth = 0.0;
    double best = std::numeric_limits<double>::max();
    int missing = 0, changed = 0, flags = 0;
    std::uint64_t first = 0;
    for (int pass = 0; pass < ROUNDS; ++pass)
    {
        void* place = memory + positions[pass & 3];
        start(place);
        auto& current = *static_cast<D*>(place);
        const double initial = current.getPhase();
        firstPhase = initial;
        firstWidth = current.getPulseWidth();
#if OSC_EXTRA_REF
        void* other = memory + positions[pass & 3] + 4096;
        extraPlace = other;
        changed += extraStart(other,current.getPulseWidth(),initial,pulsePitch[0]);
#endif
        std::feclearexcept(FE_ALL_EXCEPT);
        const auto begin = std::chrono::steady_clock::now();
        play(place);
        const auto end = std::chrono::steady_clock::now();
        flags |= std::fetestexcept(mask);
        best = std::min(best, std::chrono::duration<double, std::nano>(end - begin).count() / total);
        std::uint64_t hash = 1469598103934665603ull;
#if OSC_EXTRA_REF
        const double finalPhase = extraStop(other);
#else
        const double finalPhase = current.getPhase();
#endif
        if (!pass)
        {
            auto ph = static_cast<std::int64_t>(initial * 0x1p52);
            for (double hzValue : pulsePitch)
            {
                const auto d = std::llround(hzValue * 0x1p52 / 48000.);
                changed += hzValue >= 12000. || hzValue / 48000. != double(d) * 0x1p-52;
                ph = (ph + d) & (pulse_test::period - 1);
            }
            changed += finalPhase != double(ph) * 0x1p-52;
        }
        if constexpr (IsDouble)
        {
            for (double v : pulseY)
            {
                missing += !std::isfinite(v);
                hash = (hash ^ std::bit_cast<std::uint64_t>(v)) * 1099511628211ull;
            }
        }
        else hash = checksum(output,total,missing);
        if (!pass) first = hash;
        else changed += first != hash;
        stop(place);
    }
    if (verify) pulse_test::truth(row,block,kind,firstWidth,firstPhase);
    std::printf("PW %s %d %d %s %.6f %016llx %d %d %d\n",STR(CODE_SET),row,block,kind,best,
                static_cast<unsigned long long>(first),missing,changed,flags);
    return missing || changed || flags;
}

template<class Start, class Play, class Stop>
int pulseSeries(int row, int block, const char* kind, Start start, Play play, Stop stop)
{
    // Do the pitch-array route last. Its output is also checked by the caller.
    int status = 0;
    const std::string_view input(kind);
    const bool held = input == "corner" || input == "tick" || input == "stopped";
    if (block == 1)
    {
        const std::string direct = std::string("apply_") + kind;
        status += pulseTime<true>(row,block,direct.c_str(),start,
            [](void* mem) { renderPitchDirect(*static_cast<D*>(mem),total); },stop,true);
        if (held)
        {
            const std::string single = std::string("held_") + kind;
            status += pulseTime<true>(row,block,single.c_str(),start,
                [](void* mem) { renderPitchHeld(*static_cast<D*>(mem),total); },stop,true);
        }
    }
    if (held)
    {
        const std::string fixed = std::string("fixed_") + kind;
        status += pulseTime<true>(row,block,fixed.c_str(),start,
            [block](void* mem) { renderPitchFixed(*static_cast<D*>(mem),total,block); },stop,true);
    }
    return status + pulseTime<true>(row,block,kind,start,play,stop);
}

int atEdge()
{
    const double widths[] = {0.01, 0.2, std::nextafter(0.25, 1.0), 0.3, 0.49, 0.5};
    int bad = 0;
    std::fill(pulsePitch, pulsePitch+total, 3000.);
    for (int row = 0; row < 6; ++row)
    {
        const double width = widths[row];
        const double initial = std::floor(width*0x1p52)*0x1p-52;
        for (int block : lengths)
        {
            bad += pulseSeries(row,block,"corner",[&](void* mem) {
                auto* o = new (mem) D;
                o->prepare(48000.0);
                o->setWaveform(D::Waveform::Square);
                o->setAntiAliasing(D::AntiAliasing::PolyBLEP);
                o->setPulseWidth(width);
                o->setFrequency(pulsePitch[0]);
                o->reset();
                o->setPhase(initial);
                bad += o->getPulseWidth() != width || o->getPhase() != initial;
            },[&](void* mem) { renderPulse64(*static_cast<D*>(mem),total,block); },
              [](void* mem) { static_cast<D*>(mem)->~D(); });
            pulse_test::truth(row,block,"corner",width,initial);
        }
    }
    return bad;
}

int stopsAtEdge()
{
    constexpr double unit = 0x1p-52, width = 0.3;
    constexpr int offset[] = {-1, 0, 3, 20000, 450358, 450361};
    const double edge = std::ceil(width / unit);
    int bad = 0;
    for (int stepUnits = 0; stepUnits <= 1; ++stepUnits)
    {
        const double f = static_cast<double>(stepUnits) * (48000.0 * unit);
        std::fill(pulsePitch,pulsePitch+total,f);
        for (int row = 0; row < 6; ++row)
        {
            const double initial = (edge + offset[row]) * unit;
            for (int block : lengths)
            {
                bad += pulseSeries(row,block,stepUnits ? "tick" : "stopped",[&](void* mem) {
                    auto* o = new (mem) D;
                    o->prepare(48000.0);
                    o->setWaveform(D::Waveform::Square);
                    o->setAntiAliasing(D::AntiAliasing::PolyBLEP);
                    o->setPulseWidth(width);
                    o->setFrequency(f);
                    o->reset();
                    o->setPhase(initial);
                    bad += o->getPulseWidth() != width || o->getPhase() != initial;
                },[&](void* mem) { renderPulse64(*static_cast<D*>(mem),total,block); },
                  [](void* mem) { static_cast<D*>(mem)->~D(); });
                pulse_test::truth(row,block,stepUnits ? "tick" : "stopped",width,initial);
            }
        }
    }
    return bad;
}

int pulseIntervals()
{
    const double pitch[] = {0, 0, 0, 27.5, 110, 440, 880, 2640, 5280};
    const double width[] = {0.01, 0.1, 0.5, 0.01, 0.1, 0.125, 0.9, 0.3, 0.49};
    int bad = 0;
    for (int row = 0; row < 9; ++row)
    {
        float common = static_cast<float>(width[row]);
        if (double(common) < 0.01) common = std::nextafter(common, 1.0f);
        const float carrier = row < 3 ? 0.0f :
            static_cast<float>(std::exp2(std::round(std::log2(pitch[row]/48000.0))));
        for (int i = 0; i < total; ++i)
        {
            if (row < 3)
            {
                const int ticks[] = {450358, 450361, 450359, 450360, 0, 1};
                pulsePitch[i] = 48000.0 * (ticks[i % 6] * 0x1p-52);
            }
            else
            {
                const double r = 1.0 + 0.003 * std::sin(6.283185307179586 * 5.5 * i / 48000.0);
                step[i] = static_cast<float>(pitch[row] * r / 48000.0);
                pulsePitch[i] = double(step[i]) * 48000.0;
                mod[i] = step[i] / carrier - 1.0f;
                bad += step[i] * 2.0f > std::min(common, 1.0f - common);
            }
        }
        for (int block : lengths)
        {
            auto dsp = [&](double duty, const char* kind) {
                return pulseSeries(row,block,kind,[&](void* mem) {
                    auto* o = new (mem) D;
                    o->prepare(48000.0);
                    o->setWaveform(D::Waveform::Square);
                    o->setAntiAliasing(D::AntiAliasing::PolyBLEP);
                    o->setPulseWidth(duty);
                    if (double(o->getPulseWidth()) != duty) ++bad;
                    o->setFrequency(pulsePitch[0]);
                    o->reset();
                },[&](void* mem) { renderPulse64(*static_cast<D*>(mem),total,block); },
                  [](void* mem) { static_cast<D*>(mem)->~D(); });
            };
            bad += dsp(width[row],"original");
            pulse_test::truth(row,block,"original",width[row],0.0);
            if (row < 3) continue;
            bad += dsp(common,"shared");
            pulse_test::truth(row,block,"shared",common,0.0);
#if SOURCES
            bad += checkA(carrier,step,mod,total,block) != 0;
            auto run = [&](int path, const char* label) {
                return pulseTime<false>(row,block,label,[&](void* mem) {
                    openA(mem);
                    pulseA(mem,-1,step,mod,carrier,common,output,total,block);
                },[&](void* mem) {
                    pulseA(mem,path,step,mod,carrier,common,output,total,block);
                },closeA);
            };
            bad += run(1,"Aone");
            bad += run(2,"Amod");
            bad += run(3,"Apos");
            bad += pulseTime<false>(row,block,"C",[&](void* mem) {
                openC(mem);
                pulseC(mem,-1,pulsePitch,common,output,total,block);
            },[&](void* mem) {
                pulseC(mem,1,pulsePitch,common,output,total,block);
            },closeC);
#endif
        }
    }
    return bad;
}

int collect(bool extraOnly)
{
    int bad = 0;
    std::printf("OBJECT %s %zu %zu\n",STR(CODE_SET),sizeof(Osc),sizeof(dspark::Oscillator<double>));
#if SOURCES
    std::printf("BYTES %zu %zu %zu %zu %zu\n",sizeof(Osc),sizeA(),secondSize(),secondTable(),sizeC());
    if (std::max({sizeof(Osc),sizeA(),secondSize(),sizeC()}) + 352 > sizeof(memory)) return 1;
#endif
#if OSC_EXTRA_REF
    std::printf("BYTES %zu %zu\n",sizeof(D),extraSize());
    if (sizeof(D) > 4096 || 4096 + 352 + extraSize() > sizeof(memory)) return 1;
#endif
    if (!extraOnly)
    for (int pitch : pitches)
    for (int way = 0; way < 3; ++way)
    for (int block : lengths)
    {
        Request req{pitch,way,block,0,0.0f,0.0f};
        req.fill();
#if SOURCES
        const int missed = checkA(req.carrier,step,mod,total,block);
        double peak = 0, resetPeak = 0;
        const int lines = checkLines(way == 0 ? std::min(step[0],0.25f) : req.initial,step,total,block,0,&peak);
        const int initial = checkLines(0.001f,step,total,block,1,&resetPeak);
        std::printf("PATH %d %d %d %d %d %d %.12g %d %.12g\n",pitch,way,block,req.clipped,missed,lines,peak,initial,resetPeak);
        if (missed || (way == 0 && lines)) ++bad;
#endif
        for (int wave : shapes) bad += measure(req,wave);
    }
    bad += pulseIntervals();
    bad += stopsAtEdge();
    bad += atEdge();
    std::printf("DONE %s %d\n",STR(CODE_SET),bad);
    return bad == 0 ? 0 : 1;
}
}

int main(int argc, char**)
{
#if defined(BUILD_PAD) && defined(_MSC_VER)
    layoutPad();
#endif
    return bench::collect(argc > 1);
}
