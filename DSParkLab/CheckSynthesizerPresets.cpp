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
// It also checks how the slot starts: its first sound after it is prepared
// comes at the level of the same start with every value taken whole, and a
// change of preset made while the audio runs (on a thread of its own, as a
// device runs it) never passes the level of the presets on either side.
//
// Build, from the repository root:
//   cl -std:c++20 -O2 -EHsc -bigobj -DUNICODE -DNOMINMAX -I . DSParkLab/CheckSynthesizerPresets.cpp
// Run with "table" as its argument to print every preset's reading.

#include "EffectRegistry.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

// A named namespace: a constant at global scope would be hidden by the locals
// of the same name inside the headers, which the build reports as a warning.
namespace presetcheck {

constexpr double kRate = 48000.0;
constexpr int kBlock = 512;
constexpr double kSeconds = 30.0;   // every pattern repeats within it, and the slowest LFO of a preset goes round twice
constexpr double kPeakDb = -6.0;    // where the highest sample of a preset sits
constexpr double kLoudDb = -16.0;   // the RMS its loudest second may reach
constexpr double kSlackDb = 0.75;
constexpr double kStartDb = 0.25;   // the first sound against the same start with every value taken whole
constexpr double kChangeDb = 0.5;   // a change of preset over the louder of the two presets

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

/// The highest sample of the next `samples` the slot renders over silence.
double peakOf(dsplab::EffectSlot& slot, long long samples)
{
    dspark::AudioBuffer<float> buffer;
    buffer.resize(2, kBlock);
    double peak = 0.0;
    for (long long done = 0; done < samples; done += kBlock)
    {
        const int len = static_cast<int>(std::min<long long>(kBlock, samples - done));
        for (int ch = 0; ch < 2; ++ch) std::fill_n(buffer.getChannel(ch), kBlock, 0.0f);
        slot.process(buffer.toView().getSubView(0, len));
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < len; ++i) peak = std::max(peak, std::abs(static_cast<double>(buffer.getChannel(ch)[i])));
    }
    return peak;
}

/// The first 50 ms of a synthesizer slot, every control at its default and
/// the limiter off: set after the slot is prepared, as the laboratory starts
/// it, or with `valuesFirst` before, so that the synthesizer is prepared
/// with them.
double firstSound(const dspark::AudioSpec& spec, bool valuesFirst)
{
    dsplab::EffectSlot fresh = dsplab::makeSynthesizer();
    fresh.enabled = true;
    const auto values = [&]() {
        fresh.applyAllDefaults();
        fresh.applyParam(fresh.indexOf("Output Limiter"), 0.0f);
    };
    if (valuesFirst) values();
    fresh.prepare(spec);
    if (!valuesFirst) values();
    return peakOf(fresh, static_cast<long long>(0.05 * kRate));
}

/// The highest sample before and after a change of preset.
struct Change
{
    double before = 0.0;
    double after = 0.0;
};

/// A change of preset while the audio runs on a thread of its own, as a
/// device runs it (here as fast as it can): a second of `from`, then `to`
/// applied by this thread, then two seconds of it from the moment its values
/// are all in. What the audio thread renders between the request and that
/// moment (the old sound fading out) counts as after the change.
Change changePreset(const dspark::AudioSpec& spec, int from, int to)
{
    dsplab::EffectSlot slot = dsplab::makeSynthesizer();
    dsplab::addSynthesizerPresets(slot);
    slot.enabled = true;
    slot.prepare(spec);
    slot.applyPreset(from);

    std::atomic<bool> changed { false };
    std::atomic<bool> applied { false };
    std::atomic<bool> stop { false };
    std::atomic<long long> rendered { 0 };
    std::atomic<long long> renderedAfter { 0 };
    Change c;   // written by the audio thread, read once it has ended
    const long long window = static_cast<long long>(2.0 * kRate);
    std::thread audio([&]() {
        dspark::AudioBuffer<float> buffer;
        buffer.resize(2, kBlock);
        long long inSamples = 0;   // rendered since the values were all in
        while (!stop.load(std::memory_order_acquire))
        {
            for (int ch = 0; ch < 2; ++ch) std::fill_n(buffer.getChannel(ch), kBlock, 0.0f);
            const bool after = changed.load(std::memory_order_acquire);
            const bool in = applied.load(std::memory_order_acquire);
            slot.process(buffer.toView());
            double peak = 0.0;
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < kBlock; ++i) peak = std::max(peak, std::abs(static_cast<double>(buffer.getChannel(ch)[i])));
            // Running free, this thread renders on until it sees the stop:
            // what comes past the window is not read.
            if (!after) c.before = std::max(c.before, peak);
            else if (inSamples < window) c.after = std::max(c.after, peak);
            if (in)
            {
                inSamples += kBlock;
                renderedAfter.store(inSamples, std::memory_order_release);
            }
            rendered.fetch_add(kBlock, std::memory_order_release);
        }
    });
    const auto waitFor = [](const std::atomic<long long>& count, long long samples) {
        while (count.load(std::memory_order_acquire) < samples) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };
    waitFor(rendered, static_cast<long long>(kRate));
    changed.store(true, std::memory_order_release);
    slot.applyPreset(to);
    applied.store(true, std::memory_order_release);
    waitFor(renderedAfter, window);
    stop.store(true, std::memory_order_release);
    audio.join();
    return c;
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

    // The first sound after the slot is prepared: the values set after
    // prepare() are taken whole, as if the synthesizer had been prepared with
    // them, not reached by smoothing from its own (its Volume is not the
    // slot's).
    {
        const double asStarted = toDb(firstSound(spec, false));
        const double reference = toDb(firstSound(spec, true));
        const bool same = std::abs(asStarted - reference) <= kStartDb;
        if (table || !same)
            std::printf("%s|first 50 ms after the slot is prepared|peak %.2f dBFS|prepared with its values %.2f dBFS\n",
                        same ? "ok" : "FAIL", asStarted, reference);
        if (!same) ++failures;
    }

    // A change of preset while the audio runs, from the highest Volume of the
    // presets to every other preset: the new notes must not start at the old
    // preset's volume, nor the old notes go on with the new values. Nothing
    // after the change may pass the louder of the preset before it and the
    // new one played from its own start.
    {
        const auto volumeOf = [&](int k) {
            float v = slot.params[static_cast<size_t>(volume)].defaultVal;
            for (const auto& value : slot.presets[static_cast<size_t>(k)].values)
                if (value.first == volume) v = value.second;
            return v;
        };
        int loudest = 0;
        for (int k = 1; k < static_cast<int>(slot.presets.size()); ++k)
            if (volumeOf(k) > volumeOf(loudest)) loudest = k;
        int changes = 0, over = 0;
        double worstDb = -300.0;
        for (int to = 0; to < static_cast<int>(slot.presets.size()); ++to)
        {
            if (to == loudest) continue;
            const Change c = changePreset(spec, loudest, to);
            dsplab::EffectSlot alone = dsplab::makeSynthesizer();
            dsplab::addSynthesizerPresets(alone);
            alone.enabled = true;
            alone.prepare(spec);
            alone.applyPreset(to);
            // As long as the window after the change, and the block in which
            // the new preset may already have started before it.
            const double own = peakOf(alone, static_cast<long long>(2.0 * kRate) + kBlock);
            const double excessDb = toDb(c.after) - toDb(std::max(c.before, own));
            const bool clean = excessDb <= kChangeDb;
            worstDb = std::max(worstDb, excessDb);
            ++changes;
            if (!clean) ++over;
            if (!clean)
                std::printf("FAIL|change of preset while the audio runs, %s to %s|before %.2f dBFS|after %.2f dBFS|the second preset alone %.2f dBFS\n",
                            slot.presets[static_cast<size_t>(loudest)].name.c_str(), slot.presets[static_cast<size_t>(to)].name.c_str(),
                            toDb(c.before), toDb(c.after), toDb(own));
            std::fflush(stdout);
        }
        if (table || over > 0)
            std::printf("%s|changes of preset while the audio runs, from %s|%d changes, %d over|most %.2f dB over the louder preset\n",
                        over == 0 ? "ok" : "FAIL", slot.presets[static_cast<size_t>(loudest)].name.c_str(), changes, over, worstDb);
        if (over > 0) ++failures;
    }

    std::printf("%d presets, %d checks failed\n", static_cast<int>(slot.presets.size()), failures);
    return failures == 0 ? 0 : 1;
}
