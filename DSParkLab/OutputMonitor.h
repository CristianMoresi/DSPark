// DSParkLab - Output monitor
// Counts the moments the audio output fell behind real time, and the time
// each one lost.
//
// A playback client is told of no underrun, so the count is measured. The
// frames this program has rendered, taken as time, run ahead of a steady
// clock by what is buffered between the program and the converter. A block
// that comes late but within what the buffer holds changes nothing. A block
// so late that the device ran dry leaves the device playing silence for the
// gap, and every frame after it is heard that much later: the lead loses the
// gap for good. The monitor keeps the highest lead of each two-second window
// (the buffer's level moves the lead by up to one period from block to block,
// in a cycle much shorter than the window) and counts a dropout when a
// window's highest lead is more than 3 ms under the previous window's.
// Comparing with the previous window, not with the first one, keeps the drift
// between the device's clock and the computer's (tens of parts per million)
// out of the count.
//
// What it cannot see: a fault that leaves the device's clock running (a
// packet lost on the cable, a fault inside the device) changes no timing
// here, so it is not counted.
//
// Threading: prepare() is setup, while no device runs. blockStarted() and
// blockEnded() run on the audio thread only. requestReset() and the readouts
// run on any other thread; the audio thread is the only writer of the counts,
// and it adopts a reset at its next block.

#pragma once

#include <atomic>
#include <cstdint>

namespace dsplab {

class OutputMonitor
{
public:
    /// Length of the window whose highest lead is compared, in seconds.
    static constexpr double kWindowSeconds = 2.0;
    /// A window's highest lead this far under the previous one is a dropout.
    static constexpr double kThresholdSeconds = 0.003;

    /// Setup, while no device runs: the device's rate, and every count to zero.
    void prepare(double sampleRate) noexcept
    {
        rate_ = sampleRate > 0.0 ? sampleRate : 48000.0;
        clearWindows();
        resetRequested_.store(false, std::memory_order_relaxed);
        clearCounts();
    }

    /// Any thread but the audio one: every count back to zero. The audio
    /// thread adopts the request at its next block.
    void requestReset() noexcept { resetRequested_.store(true, std::memory_order_release); }

    /// Audio thread, at the start of each block: the time on a steady clock,
    /// in seconds, and the frames the block renders.
    void blockStarted(double now, int frames) noexcept
    {
        if (resetRequested_.exchange(false, std::memory_order_acq_rel))
        {
            clearWindows();
            clearCounts();
        }
        if (!started_)
        {
            started_ = true;
            t0_ = now;
            windowStart_ = now;
        }
        blockStart_ = now;
        frames_ += static_cast<std::uint64_t>(frames > 0 ? frames : 0);

        const double lead = static_cast<double>(frames_) / rate_ - (now - t0_);
        if (lead > windowMax_) windowMax_ = lead;

        if (now - windowStart_ >= kWindowSeconds)
        {
            const double drop = previousMax_ - windowMax_;
            if (havePrevious_ && drop > kThresholdSeconds)
            {
                dropouts_.store(dropouts_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
                lostSeconds_.store(lostSeconds_.load(std::memory_order_relaxed) + drop,
                                   std::memory_order_relaxed);
            }
            previousMax_ = windowMax_;
            havePrevious_ = true;
            windowStart_ = now;
            windowMax_ = kLowest;
        }
    }

    /// Audio thread, at the end of the same block: keeps the longest block.
    void blockEnded(double now) noexcept
    {
        const double took = now - blockStart_;
        if (took > worstBlockSeconds_.load(std::memory_order_relaxed))
            worstBlockSeconds_.store(took, std::memory_order_relaxed);
    }

    /// Dropouts counted since the device opened or the last reset.
    [[nodiscard]] int dropouts() const noexcept { return dropouts_.load(std::memory_order_relaxed); }
    /// The time those dropouts lost, in seconds.
    [[nodiscard]] double lostSeconds() const noexcept { return lostSeconds_.load(std::memory_order_relaxed); }
    /// The longest a block took to render, in seconds.
    [[nodiscard]] double worstBlockSeconds() const noexcept
    {
        return worstBlockSeconds_.load(std::memory_order_relaxed);
    }

private:
    static constexpr double kLowest = -1.0e300;

    void clearWindows() noexcept
    {
        started_ = false;
        havePrevious_ = false;
        frames_ = 0;
        t0_ = 0.0;
        windowStart_ = 0.0;
        windowMax_ = kLowest;
        previousMax_ = kLowest;
        blockStart_ = 0.0;
    }

    void clearCounts() noexcept
    {
        dropouts_.store(0, std::memory_order_relaxed);
        lostSeconds_.store(0.0, std::memory_order_relaxed);
        worstBlockSeconds_.store(0.0, std::memory_order_relaxed);
    }

    // Audio thread only (and setup).
    double        rate_ = 48000.0;
    bool          started_ = false;
    bool          havePrevious_ = false;
    std::uint64_t frames_ = 0;
    double        t0_ = 0.0;
    double        windowStart_ = 0.0;
    double        windowMax_ = kLowest;
    double        previousMax_ = kLowest;
    double        blockStart_ = 0.0;

    // Written by the audio thread only, read by any.
    std::atomic<int>    dropouts_ { 0 };
    std::atomic<double> lostSeconds_ { 0.0 };
    std::atomic<double> worstBlockSeconds_ { 0.0 };
    std::atomic<bool>   resetRequested_ { false };
};

} // namespace dsplab
