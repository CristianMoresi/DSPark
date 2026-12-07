// DSParkLab - check of the master volume
//
// The master volume is the last stage before the device, so everything heard
// goes through it. At each rate the laboratory runs at and each block size it
// offers, on an interleaved stereo stream:
//
// - At 0 dB the output must be the input bit for bit, also after a ramp away
//   and back.
// - A change must ramp: no step from one sample to the next larger than the
//   linear ramp's own step, arrival on the exact gain within a sample of
//   30 ms, both channels alike, and the gain held there afterwards.
// - Off must be exact silence once its ramp is over, and a level set from off
//   must ramp up the same way.
// - A change in the middle of a ramp must go on from where the ramp is,
//   without a step.
// - Setup at a new rate must start on the level already set, with no ramp.
// - The level must stay within [-60, 0] dB whatever is asked.
//
// Prints one line per configuration and check, and exits non-zero on a failure.

#include "MasterVolume.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace check {

using dsplab::MasterVolume;

constexpr int kChannels = 2;

/// Runs a constant 1 through the stage in blocks and returns the gain of each
/// frame; false when the two channels of a frame differ.
bool runConstant(MasterVolume& m, int blockFrames, int totalFrames, std::vector<float>& gains)
{
    gains.clear();
    std::vector<float> block(static_cast<size_t>(blockFrames * kChannels));
    bool alike = true;
    for (int done = 0; done < totalFrames; done += blockFrames)
    {
        const int frames = std::min(blockFrames, totalFrames - done);
        std::fill(block.begin(), block.end(), 1.0f);
        m.process(block.data(), frames, kChannels);
        for (int i = 0; i < frames; ++i)
        {
            const float left = block[static_cast<size_t>(i * kChannels)];
            for (int c = 1; c < kChannels; ++c)
                alike = alike && block[static_cast<size_t>(i * kChannels + c)] == left;
            gains.push_back(left);
        }
    }
    return alike;
}

/// Runs noise through the stage and tells whether it came out bit for bit.
bool passesUntouched(MasterVolume& m, int blockFrames, int totalFrames, std::mt19937& rng)
{
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> in(static_cast<size_t>(blockFrames * kChannels)), out(in.size());
    for (int done = 0; done < totalFrames; done += blockFrames)
    {
        const int frames = std::min(blockFrames, totalFrames - done);
        for (float& s : in) s = dist(rng);
        out = in;
        m.process(out.data(), frames, kChannels);
        if (std::memcmp(in.data(), out.data(), sizeof(float) * static_cast<size_t>(frames * kChannels)) != 0)
            return false;
    }
    return true;
}

struct Ramp
{
    float maxStep = 0.0f;   ///< Largest change from one frame to the next.
    int   arrival = -1;     ///< First frame on the final gain, -1 if never.
    bool  held = true;      ///< The gain stays on the final value after arrival.
};

Ramp measureRamp(const std::vector<float>& gains, float start, float finalGain)
{
    Ramp r;
    float previous = start;
    for (size_t i = 0; i < gains.size(); ++i)
    {
        r.maxStep = std::max(r.maxStep, std::fabs(gains[i] - previous));
        previous = gains[i];
        if (r.arrival < 0 && gains[i] == finalGain) r.arrival = static_cast<int>(i);
        else if (r.arrival >= 0 && gains[i] != finalGain) r.held = false;
    }
    return r;
}

bool run()
{
    const double rates[] = { 44100.0, 48000.0, 96000.0 };
    const int blocks[] = { 128, 512, 2048 };
    std::mt19937 rng(1);
    bool ok = true;

    auto report = [&ok](const char* what, double rate, int block, bool pass, const char* detail)
    {
        std::printf("%5.1f kHz, block %4d  %-22s %s  %s\n", rate / 1000.0, block, what, detail, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    };

    for (const double rate : rates)
    {
        const double rampFrames = MasterVolume::kRampMs * rate / 1000.0;
        // The linear ramp's own step for a change of size d is d / rampFrames;
        // the float rounding of the gain adds at most a few units in the last place.
        auto stepLimit = [rampFrames](float d) { return static_cast<float>(d / rampFrames) * 1.0001f + 2.0e-7f; };
        auto arrivesOnTime = [rampFrames](int arrival)
        {
            return arrival >= static_cast<int>(std::floor(rampFrames)) - 1
                && arrival <= static_cast<int>(std::ceil(rampFrames)) + 1;
        };
        const int span = static_cast<int>(std::ceil(rampFrames)) + 4096;
        char detail[160];

        for (const int block : blocks)
        {
            MasterVolume m;
            m.setDb(0.0f);
            m.prepare(rate);

            // 1. 0 dB is the input, bit for bit.
            report("0 dB untouched", rate, block, passesUntouched(m, block, span, rng), "");

            // 2. Down to -20 dB.
            std::vector<float> gains;
            const float g20 = MasterVolume::gainFor(-20.0f);
            m.setDb(-20.0f);
            bool alike = runConstant(m, block, span, gains);
            Ramp r = measureRamp(gains, 1.0f, g20);
            std::snprintf(detail, sizeof(detail), "step %.3g (limit %.3g), on gain at %.2f ms",
                          r.maxStep, stepLimit(1.0f - g20), r.arrival * 1000.0 / rate);
            report("ramp to -20 dB", rate, block,
                   alike && r.held && r.maxStep <= stepLimit(1.0f - g20) && arrivesOnTime(r.arrival), detail);

            // 3. Back to 0 dB: once the ramp is over, untouched again.
            m.setDb(0.0f);
            alike = runConstant(m, block, span, gains);
            r = measureRamp(gains, g20, 1.0f);
            const bool backOk = alike && r.held && r.maxStep <= stepLimit(1.0f - g20) && arrivesOnTime(r.arrival)
                             && passesUntouched(m, block, span, rng);
            std::snprintf(detail, sizeof(detail), "step %.3g, on gain at %.2f ms", r.maxStep, r.arrival * 1000.0 / rate);
            report("back to 0 dB", rate, block, backOk, detail);

            // 4. Off: exact silence after its ramp, then up to -6 dB.
            m.setDb(MasterVolume::kMinDb);
            alike = runConstant(m, block, span, gains);
            r = measureRamp(gains, 1.0f, 0.0f);
            const bool offOk = alike && r.held && r.maxStep <= stepLimit(1.0f) && arrivesOnTime(r.arrival)
                            && MasterVolume::isOff(m.getDb());
            std::snprintf(detail, sizeof(detail), "step %.3g, silent from %.2f ms", r.maxStep, r.arrival * 1000.0 / rate);
            report("off", rate, block, offOk, detail);

            const float g6 = MasterVolume::gainFor(-6.0f);
            m.setDb(-6.0f);
            alike = runConstant(m, block, span, gains);
            r = measureRamp(gains, 0.0f, g6);
            std::snprintf(detail, sizeof(detail), "step %.3g, on gain at %.2f ms", r.maxStep, r.arrival * 1000.0 / rate);
            report("off to -6 dB", rate, block,
                   alike && r.held && r.maxStep <= stepLimit(g6) && arrivesOnTime(r.arrival), detail);

            // 5. A change in mid ramp: -40 dB, then 0 dB a third of the way
            //    down. Each part may step by its own ramp's step, no more.
            const float g40 = MasterVolume::gainFor(-40.0f);
            m.setDb(-40.0f);
            const int third = static_cast<int>(rampFrames / 3.0);
            std::vector<float> first, second;
            alike = runConstant(m, block, third, first);
            const float reached = first.empty() ? g6 : first.back();
            m.setDb(0.0f);
            alike = runConstant(m, block, span, second) && alike;
            first.insert(first.end(), second.begin(), second.end());
            r = measureRamp(first, g6, 1.0f);
            const float midLimit = stepLimit(std::max(g6 - g40, 1.0f - reached));
            const bool midOk = alike && r.held && r.maxStep <= midLimit && passesUntouched(m, block, span, rng);
            std::snprintf(detail, sizeof(detail), "step %.3g (limit %.3g), turned at %.3f", r.maxStep, midLimit, reached);
            report("change in mid ramp", rate, block, midOk, detail);

            // 6. Setup at another rate starts on the level set, with no ramp.
            const float g12 = MasterVolume::gainFor(-12.0f);
            m.setDb(-12.0f);
            m.prepare(rate == 48000.0 ? 96000.0 : 48000.0);
            alike = runConstant(m, block, block, gains);
            bool flat = true;
            for (const float g : gains) flat = flat && g == g12;
            report("setup keeps the level", rate, block, alike && flat, "");
        }
    }

    // 7. The level stays within its range.
    MasterVolume m;
    m.setDb(6.0f);
    const float top = m.getDb();
    m.setDb(-100.0f);
    const float bottom = m.getDb();
    m.setDb(std::numeric_limits<float>::quiet_NaN());
    const float fromNan = m.getDb();
    const bool unityOk = MasterVolume::gainFor(0.0f) == 1.0f && MasterVolume::gainFor(MasterVolume::kMinDb) == 0.0f;
    const bool rangeOk = top == 0.0f && bottom == MasterVolume::kMinDb && MasterVolume::isOff(bottom)
                      && fromNan == 0.0f && unityOk;
    std::printf("range: +6 dB -> %.1f dB, -100 dB -> %.1f dB (off), NaN -> %.1f dB, gain 1 at 0 dB and 0 off  %s\n",
                static_cast<double>(top), static_cast<double>(bottom), static_cast<double>(fromNan),
                rangeOk ? "PASS" : "FAIL");
    ok = ok && rangeOk;
    return ok;
}

} // namespace check

int main()
{
    const bool ok = check::run();
    std::printf("%s\n", ok ? "Master volume: all checks passed" : "Master volume: FAILED");
    return ok ? 0 : 1;
}
