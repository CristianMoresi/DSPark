// DSParkLab - Synthesizer preset check
// A console program, not part of the application: it renders every preset of
// the Synthesizer slot as the slot plays it and fails when one of them names
// a control the slot does not have, or leaves the level the presets are set
// to. The build checks run it.
//
// The synthesizer adds its voices and limits nothing, and the slot's output
// goes to the converter, so a preset must leave room by its own Volume: the
// highest sample at kPeakDb, or lower where the loudest second would pass
// kLoudDb RMS. The check allows kSlackDb around that (the rendering is the
// same on every run; the kernels of two processors differ in rounding only).
// For a preset out of place it prints the Volume that puts it back.
//
// Build, from the repository root:
//   cl -std:c++20 -O2 -EHsc -bigobj -DUNICODE -DNOMINMAX -I . DSParkLab/CheckSynthesizerPresets.cpp
// Run with "table" as its argument to print every preset's reading.

#include "EffectRegistry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

// A named namespace: a constant at global scope would be hidden by the locals
// of the same name inside the headers, which the build reports as a warning.
namespace presetcheck {

constexpr double kRate = 48000.0;
constexpr int kBlock = 512;
constexpr double kSeconds = 30.0;   // every pattern repeats within it, and the slowest LFO of a preset goes round twice
constexpr double kPeakDb = -6.0;    // where the highest sample of a preset sits
constexpr double kLoudDb = -16.0;   // the RMS its loudest second may reach
constexpr double kSlackDb = 0.75;

struct Reading
{
    double peak = 0.0;            // highest sample, linear
    double loudestSecond = 0.0;   // mean square of the loudest second
    bool finite = true;
};

double toDb(double amplitude) { return 20.0 * std::log10(std::max(amplitude, 1.0e-12)); }

/// What the slot renders over silence for kSeconds, after one second that is
/// not read: the Volume a preset brings is reached within it (the
/// synthesizer moves its volume over some milliseconds), and every pattern
/// strikes again later.
Reading render(dsplab::EffectSlot& slot)
{
    dspark::AudioBuffer<float> buffer;
    buffer.resize(2, kBlock);
    Reading r;
    for (long long done = 0; done < static_cast<long long>(kRate); done += kBlock)
    {
        for (int ch = 0; ch < 2; ++ch) std::fill_n(buffer.getChannel(ch), kBlock, 0.0f);
        slot.process(buffer.toView());
    }
    const long long total = static_cast<long long>(kSeconds * kRate);
    double secondSum = 0.0;
    int secondCount = 0;
    for (long long done = 0; done < total; done += kBlock)
    {
        for (int ch = 0; ch < 2; ++ch) std::fill_n(buffer.getChannel(ch), kBlock, 0.0f);
        slot.process(buffer.toView());
        const float* left = buffer.getChannel(0);
        const float* right = buffer.getChannel(1);
        for (int i = 0; i < kBlock; ++i)
        {
            const double l = static_cast<double>(left[i]);
            const double rr = static_cast<double>(right[i]);
            if (!std::isfinite(l) || !std::isfinite(rr)) { r.finite = false; continue; }
            r.peak = std::max(r.peak, std::max(std::abs(l), std::abs(rr)));
            secondSum += 0.5 * (l * l + rr * rr);
            if (++secondCount == static_cast<int>(kRate))
            {
                r.loudestSecond = std::max(r.loudestSecond, secondSum / kRate);
                secondSum = 0.0;
                secondCount = 0;
            }
        }
    }
    return r;
}

} // namespace presetcheck

int main(int argc, char** argv)
{
    using namespace presetcheck;
    const bool table = argc > 1 && std::strcmp(argv[1], "table") == 0;
    const dspark::AudioSpec spec { kRate, kBlock, 2 };
    dsplab::EffectSlot slot = dsplab::makeSynthesizer();
    dsplab::addSynthesizerPresets(slot);
    slot.enabled = true;
    int failures = 0;

    if (!slot.presetErrors.empty())
    {
        std::printf("FAIL: a preset names a control the slot does not have:\n%s", slot.presetErrors.c_str());
        ++failures;
    }
    const int volume = slot.indexOf("Volume");
    const int limiter = slot.indexOf("Output Limiter");
    if (volume < 0 || limiter < 0)
    {
        std::printf("FAIL: the slot has no Volume or no Output Limiter control\n");
        return 1;
    }

    // Every preset, before the limiter: the level is the synthesizer's own.
    for (int k = 0; k < static_cast<int>(slot.presets.size()); ++k)
    {
        const std::string& name = slot.presets[static_cast<size_t>(k)].name;
        slot.prepare(spec);
        slot.applyPreset(k);
        slot.applyParam(limiter, 0.0f);
        const Reading r = render(slot);
        const double peakDb = toDb(r.peak);
        const double loudDb = 10.0 * std::log10(std::max(r.loudestSecond, 1.0e-24));
        // The gain that puts the preset where it belongs, and the Volume with it.
        const double gain = std::min(kPeakDb - peakDb, kLoudDb - loudDb);
        const double now = static_cast<double>(slot.values[static_cast<size_t>(volume)]);
        const bool placed = r.finite && r.peak > 0.0 && std::abs(gain) <= kSlackDb;
        if (table || !placed)
            std::printf("%s|%s|volume %.1f|peak %.2f dBFS|loudest second %.2f dBFS|set Volume to %.1f\n",
                        placed ? "ok" : "FAIL", name.c_str(), now, peakDb, loudDb, now + gain);
        if (!r.finite) std::printf("FAIL|%s|a sample that is not a number\n", name.c_str());
        if (!placed) ++failures;
        std::fflush(stdout);
    }

    // The limiter: the loudest the Volume control reaches stays under the ceiling.
    slot.prepare(spec);
    slot.applyPreset(0);
    slot.applyParam(volume, slot.params[static_cast<size_t>(volume)].max);
    const Reading hot = render(slot);
    const double ceiling = static_cast<double>(dsplab::SynthesizerPlayer::kCeilingDb);
    const bool held = hot.finite && toDb(hot.peak) <= ceiling + 0.1;
    if (table || !held)
        std::printf("%s|Output Limiter with Volume at its top|peak %.2f dBFS|ceiling %.1f dBFS\n",
                    held ? "ok" : "FAIL", toDb(hot.peak), ceiling);
    if (!held) ++failures;

    std::printf("%d presets, %d out of place\n", static_cast<int>(slot.presets.size()), failures);
    return failures == 0 ? 0 : 1;
}
