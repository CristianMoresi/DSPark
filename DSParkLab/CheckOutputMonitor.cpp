// DSParkLab - check of the output monitor
//
// A model of an output runs for ten simulated minutes per configuration: an
// engine that takes one period from the buffer at each pass, on a clock that
// drifts from the computer's, and a client thread that wakes a little after
// each pass (a random delay) and tops the buffer up with what its blocks
// render. Where the buffer holds less than a pass takes, the device plays
// silence for the rest and the model adds that time to what was lost.
//
// - Without stalls the monitor must count nothing.
// - With stalls of the client that empty the buffer it must count each
//   episode, and the time it reports lost must match the model's to within
//   1.5 ms an episode.
// - With stalls the buffer covers it must count nothing.
// - A reset must clear every count.
//
// The configurations are the shared mode (the engine's period of 10 ms, the
// client writing one block at a time) and the exclusive mode (the device
// taking the whole buffer at each pass, two buffers deep), at the rates and
// block sizes the laboratory offers.
//
// Prints one line per configuration and run, and exits non-zero on a failure.

#include "OutputMonitor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace check {

struct Config
{
    const char* name;
    double rate;           ///< Frames per second.
    int    passFrames;     ///< Frames the engine takes at each pass.
    int    blockFrames;    ///< Frames one callback renders.
    int    writeFrames;    ///< Frames the client writes at a time.
    int    capacity;       ///< Frames the buffer holds.
    double driftPpm;       ///< The engine's clock against the computer's.
    double jitterSeconds;  ///< Largest delay of a wake-up after a pass.
};

struct Stall
{
    double at;       ///< When the client stops, in seconds.
    double length;   ///< How long it stays stopped.
};

struct Outcome
{
    int    counted = 0;
    double countedLost = 0.0;
    int    episodes = 0;      ///< Stalls that made the device play silence.
    double lost = 0.0;        ///< Silence the device played, in seconds.
    bool   resetClears = false;
};

Outcome simulate(const Config& c, const std::vector<Stall>& stalls, double seconds, unsigned seed)
{
    constexpr double kRenderSeconds = 150.0e-6;   // what one block takes to render

    dsplab::OutputMonitor monitor;
    monitor.prepare(c.rate);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> jitter(0.0, c.jitterSeconds);

    long long fill = 0;            // frames written, not yet taken
    int intermediary = 0;          // frames rendered, not yet written
    double now = 0.0;

    const auto topUp = [&](double t) {
        now = t;
        while (c.capacity - fill >= c.writeFrames)
        {
            int need = c.writeFrames;
            while (need > 0)
            {
                if (intermediary == 0)
                {
                    monitor.blockStarted(now, c.blockFrames);
                    now += kRenderSeconds;
                    monitor.blockEnded(now);
                    intermediary = c.blockFrames;
                }
                const int n = std::min(need, intermediary);
                intermediary -= n;
                need -= n;
            }
            fill += c.writeFrames;
        }
    };

    Outcome out;
    const double passSeconds = c.passFrames / c.rate * (1.0 + c.driftPpm * 1.0e-6);
    const long long passes = static_cast<long long>(seconds / passSeconds);
    size_t nextStall = 0;
    double stalledUntil = 0.0;
    bool inEpisode = false;
    size_t episodeStall = 0;

    topUp(0.0);
    for (long long k = 1; k <= passes; ++k)
    {
        const double pass = static_cast<double>(k) * passSeconds;
        const long long taken = std::min<long long>(fill, c.passFrames);
        fill -= taken;
        if (taken < c.passFrames)
        {
            // An episode is the silence one stall causes, however many passes
            // it spans.
            if (!inEpisode || episodeStall != nextStall)
            {
                ++out.episodes;
                inEpisode = true;
                episodeStall = nextStall;
            }
            out.lost += static_cast<double>(c.passFrames - taken) / c.rate;
        }

        double wake = pass + jitter(rng);
        if (nextStall < stalls.size() && stalls[nextStall].at <= wake)
        {
            stalledUntil = wake + stalls[nextStall].length;
            ++nextStall;
        }
        if (wake < stalledUntil)
        {
            if (stalledUntil >= pass + passSeconds) continue;   // still stopped at the next pass
            wake = stalledUntil;
        }
        topUp(std::max(wake, now));
    }

    out.counted = monitor.dropouts();
    out.countedLost = monitor.lostSeconds();

    // The device takes everything, so the next top-up runs blocks: the first
    // of them adopts the reset.
    monitor.requestReset();
    fill = 0;
    topUp(now + 0.001);
    out.resetClears = monitor.dropouts() == 0 && monitor.lostSeconds() == 0.0
                   && monitor.worstBlockSeconds() <= kRenderSeconds * 1.01;
    return out;
}

bool run()
{
    const std::vector<Config> configs = {
        { "shared 48 kHz, block 512",       48000.0,  480,  512,  512, 1536,  80.0, 2.0e-3 },
        { "shared 48 kHz, block 2048",      48000.0,  480, 2048, 2048, 6144, -80.0, 2.0e-3 },
        { "shared 44.1 kHz, block 512",     44100.0,  441,  512,  512, 1536,  40.0, 2.0e-3 },
        { "shared 44.1 kHz, block 256",     44100.0,  441,  256,  256,  768, -40.0, 1.0e-3 },
        { "shared 96 kHz, block 1024",      96000.0,  960, 1024, 1024, 3072,   0.0, 2.0e-3 },
        { "exclusive 48 kHz, block 512",    48000.0, 1536,  512, 1536, 3072,  50.0, 2.0e-3 },
        { "exclusive 44.1 kHz, block 256",  44100.0,  768,  256,  768, 1536, -50.0, 1.0e-3 },
        { "exclusive 96 kHz, block 2048",   96000.0, 6144, 2048, 6144, 12288, 30.0, 2.0e-3 },
    };
    constexpr double kSeconds = 600.0;
    constexpr double kLostTolerance = 1.5e-3;

    bool ok = true;
    unsigned seed = 1;
    for (const Config& c : configs)
    {
        const double held = static_cast<double>(c.capacity) / c.rate;

        // 1. No stall.
        const Outcome clean = simulate(c, {}, kSeconds, seed++);
        const bool cleanOk = clean.counted == 0 && clean.episodes == 0 && clean.resetClears;
        std::printf("%-32s clean      : counted %d (model %d), lost %.2f ms  %s\n",
                    c.name, clean.counted, clean.episodes, clean.countedLost * 1e3,
                    cleanOk ? "PASS" : "FAIL");
        ok = ok && cleanOk;

        // 2. Stalls past what the buffer holds, 7 s apart.
        std::vector<Stall> deep;
        const double extra[] = { 0.025, 0.040, 0.060, 0.100, 0.160, 0.030, 0.075 };
        for (int i = 0; i < 7; ++i)
            deep.push_back({ 10.0 + 7.0 * i + 0.37 * i, held + extra[i] });
        const Outcome dropped = simulate(c, deep, kSeconds, seed++);
        const bool countOk = dropped.counted == dropped.episodes && dropped.episodes == 7;
        const bool lostOk = std::fabs(dropped.countedLost - dropped.lost) <= kLostTolerance * dropped.episodes;
        const bool droppedOk = countOk && lostOk && dropped.resetClears;
        std::printf("%-32s deep stalls: counted %d (model %d), lost %.2f ms (model %.2f ms)  %s\n",
                    c.name, dropped.counted, dropped.episodes, dropped.countedLost * 1e3,
                    dropped.lost * 1e3, droppedOk ? "PASS" : "FAIL");
        ok = ok && droppedOk;

        // 3. Stalls the buffer covers. The least the buffer holds after a pass
        //    decides: when it holds a whole pass more, the client may sleep
        //    through one pass (1.5 periods); otherwise it wakes before the next.
        const double period = static_cast<double>(c.passFrames) / c.rate;
        const long long leastAfterPass = static_cast<long long>(c.capacity) - c.writeFrames + 1 - c.passFrames;
        const double covered = leastAfterPass >= c.passFrames ? 1.5 * period : 0.6 * period;
        std::vector<Stall> shallow;
        for (int i = 0; i < 40; ++i)
            shallow.push_back({ 5.0 + 13.0 * i + 0.11 * i, covered });
        const Outcome held2 = simulate(c, shallow, kSeconds, seed++);
        const bool shallowOk = held2.counted == 0 && held2.episodes == 0 && held2.resetClears;
        std::printf("%-32s short stalls (%.1f ms): counted %d (model %d)  %s\n",
                    c.name, covered * 1e3, held2.counted, held2.episodes, shallowOk ? "PASS" : "FAIL");
        ok = ok && shallowOk;
    }
    return ok;
}

} // namespace check

int main()
{
    const bool ok = check::run();
    std::printf("%s\n", ok ? "Output monitor: all checks passed" : "Output monitor: FAILED");
    return ok ? 0 : 1;
}
