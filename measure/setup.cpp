// Isolate allocation accounting from the timed builds.
#include "Core/Oscillator.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>

namespace usage {
std::size_t active = 0, peak = 0, calls = 0;
#ifdef TRACK
struct Block { void* start; std::size_t bytes; };
void* obtain(std::size_t size, std::size_t align) {
    align = std::max(align, alignof(Block));
    if (size > std::numeric_limits<std::size_t>::max() - align - sizeof(Block))
        throw std::bad_alloc();
    std::size_t space = std::max(size, std::size_t(1)) + align - 1;
    auto* raw = static_cast<unsigned char*>(std::malloc(space + sizeof(Block)));
    if (!raw) throw std::bad_alloc();
    void* place = raw + sizeof(Block);
    std::align(align, std::max(size, std::size_t(1)), place, space);
    new (static_cast<unsigned char*>(place) - sizeof(Block)) Block{raw, size};
    active += size;
    peak = std::max(peak, active);
    ++calls;
    return place;
}
void release(void* p) noexcept {
    if (!p) return;
    auto* h = reinterpret_cast<Block*>(static_cast<unsigned char*>(p) - sizeof(Block));
    active -= h->bytes;
    std::free(h->start);
}
#endif
}
#ifdef TRACK
void* operator new(std::size_t size) { return usage::obtain(size, alignof(std::max_align_t)); }
void* operator new[](std::size_t size) { return usage::obtain(size, alignof(std::max_align_t)); }
void operator delete(void* p) noexcept { usage::release(p); }
void operator delete[](void* p) noexcept { usage::release(p); }
void operator delete(void* p, std::size_t) noexcept { usage::release(p); }
void operator delete[](void* p, std::size_t) noexcept { usage::release(p); }
void* operator new(std::size_t size, std::align_val_t a) {
    return usage::obtain(size, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept { usage::release(p); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept
{
    try { return ::operator new(size); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept
{
    try { return ::operator new[](size); } catch (...) { return nullptr; }
}
void* operator new(std::size_t size, std::align_val_t a, const std::nothrow_t&) noexcept
{
    try { return ::operator new(size, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t size, std::align_val_t a, const std::nothrow_t&) noexcept
{
    try { return ::operator new[](size, a); } catch (...) { return nullptr; }
}
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { ::operator delete[](p); }
void operator delete(void* p, std::align_val_t a, const std::nothrow_t&) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::align_val_t a, const std::nothrow_t&) noexcept { ::operator delete[](p, a); }
#endif

namespace usage {
using Watch = std::chrono::steady_clock;
template<class T>
void readout(const char* variant) {
    using Osc = dspark::Oscillator<T>;
    const auto initial = active;
    const auto cold = Watch::now();
    const auto& shared = dspark::MinBlepTable<T>::instance();
    const auto first = std::chrono::duration<double, std::micro>(Watch::now() - cold).count();
    const auto resident = active;
    const auto temporary = peak;
    double best = 1.e30;
    std::size_t voice = 0;
    for (int pass = 0; pass < 8; ++pass) {
        double witness = 0;
        auto t = Watch::now();
        for (int k = 0; k < 2048; ++k) {
            Osc o;
            o.prepare(44100.0 + k);
            o.setWaveform(Osc::Waveform::Triangle);
            o.setFrequency(static_cast<T>(k + 32));
            o.reset();
            voice = active - resident;
            witness += o.getFrequency() + o.getNextSample();
        }
        const double elapsed = std::chrono::duration<double, std::nano>(Watch::now() - t).count();
        if (witness == 0) std::abort();
        best = std::min(best, elapsed / 2048.0);
    }
    Osc control;
    control.prepare(48000.0);
    control.setWaveform(Osc::Waveform::Triangle);
    control.setFrequency(T(750));
    const auto before = calls;
    T hz[512]{}, result[512]{};
    for (int k = 0; k < 512; ++k) hz[k] = T(750 + k % 63);
    for (int r = 0; r < 8; ++r) control.processBlock(result, 512);
    control.processBlock(result, 512, hz);
    if (calls != before || !std::isfinite(result[0])) std::abort();
    std::printf("SET %s %zu %zu %zu %zu %zu %zu %.3f %.3f %.10f\n", variant, sizeof(T), sizeof(Osc),
                voice, sizeof(shared), resident - initial, temporary - initial, first, best, static_cast<double>(shared.dcDelay()));
    peak = active;
}
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    usage::readout<float>(argv[1]);
    usage::readout<double>(argv[1]);
    return 0;
}
