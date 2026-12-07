// DSParkLab - Master volume
// The level the program plays at: the last stage before the device, after the
// effect chain, the analysis and the meters, so every readout keeps the
// chain's own level whatever the listening level.
//
// It only attenuates, from 0 dB down to kMinDb, and is off at kMinDb: it never
// takes the output past what the chain and its limiter deliver. A change ramps
// linearly in gain over kRampMs, so a move of the control never steps, and at
// 0 dB the output is left untouched, bit for bit.
//
// Threading: setDb() and getDb() belong to the interface thread. prepare() is
// setup, while no device runs. process() runs on the audio thread alone, which
// reads the level from one atomic word once a block.

#pragma once

#include "../Core/SmoothedValue.h"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace dsplab {

class MasterVolume
{
public:
    /// The lowest level; the output is off there.
    static constexpr float kMinDb = -60.0f;
    /// The time a change of level takes, in milliseconds.
    static constexpr double kRampMs = 30.0;

    /// Interface thread. Clamped to [kMinDb, 0]; a NaN is taken as 0 dB.
    void setDb(float db) noexcept
    {
        if (std::isnan(db)) db = 0.0f;
        db_.store(std::clamp(db, kMinDb, 0.0f), std::memory_order_relaxed);
    }

    [[nodiscard]] float getDb() const noexcept { return db_.load(std::memory_order_relaxed); }

    [[nodiscard]] static bool isOff(float db) noexcept { return db <= kMinDb; }

    /// The gain of a level: exactly 1 at 0 dB, 0 when off.
    [[nodiscard]] static float gainFor(float db) noexcept
    {
        return isOff(db) ? 0.0f : std::pow(10.0f, db / 20.0f);
    }

    /// Setup, while no device runs: the ramp at this rate, settled on the
    /// level set now, so a device that starts does not ramp.
    void prepare(double sampleRate) noexcept
    {
        gain_.prepare(sampleRate, kRampMs);
        gain_.setSmoothingType(dspark::SmoothedValue<float>::SmoothingType::Linear);
        applied_ = getDb();
        gain_.reset(gainFor(applied_));
    }

    /// Audio thread. Scales an interleaved block in place.
    void process(float* out, int frames, int channels) noexcept
    {
        const float db = db_.load(std::memory_order_relaxed);
        if (db != applied_)
        {
            applied_ = db;
            gain_.setTargetValue(gainFor(db));
        }

        if (!gain_.isSmoothing())
        {
            const float g = gain_.getTargetValue();
            if (g == 1.0f) return;
            const int n = frames * channels;
            for (int i = 0; i < n; ++i) out[i] *= g;
            return;
        }

        for (int i = 0; i < frames; ++i)
        {
            const float g = gain_.getNextValue();
            for (int c = 0; c < channels; ++c) out[i * channels + c] *= g;
        }
    }

private:
    std::atomic<float> db_ { 0.0f };
    float applied_ = 0.0f;                 ///< The level the ramp heads for (audio thread).
    dspark::SmoothedValue<float> gain_;    ///< The gain, ramped (audio thread).
};

} // namespace dsplab
