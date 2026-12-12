// Cost of the stateful reference on the same notes, grid and output buffer.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" std::size_t firstSize();
extern "C" void firstInit(void*);
extern "C" void firstClose(void*);
extern "C" std::size_t secondSize();
extern "C" std::size_t secondTable();
extern "C" void secondInit(void*);
extern "C" void secondClose(void*);
extern "C" void secondStart(void*, double);
extern "C" void secondRun(void*, const double*, float*, int, int, int);

namespace pole_clock {
constexpr int n = 1 << 16;
constexpr int chunk = 1 << 12;
constexpr int blocks[] = {16, 64, 512, 1};
constexpr int pitches[] = {110, 440, 880, 1760, 2640, 3520, 5280, 7040, 10560, 11900, 14080, 375, 750, 1500, 3000, 6000, 12000};
constexpr const char* profile[] = {"held", "moving", "ramp"};
alignas(4096) unsigned char storage[65536];
alignas(4096) double delta[n];
alignas(4096) float output[n];
constexpr int shift[] = {0, 96, 224, 352};

std::uint64_t hashOf(const float* x) {
    std::uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, x + i, sizeof(float));
        h = (h ^ bits) * 1099511628211ull;
    }
    return h;
}

template<class Run>
double cost(Run run, int samples) {
    const auto t = std::chrono::steady_clock::now();
    run();
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(end - t).count() / samples;
}

void setup(bool first) {
    auto init = first ? firstInit : secondInit;
    auto close = first ? firstClose : secondClose;
    const auto bytes = first ? firstSize() : secondSize();
    const auto table = first ? std::size_t(0) : secondTable();
    double best = 1e30;
    void* place = storage + 32768;
    const int count = first ? 32768 : 32;
    for (int pass = 0; pass < 8; ++pass)
        best = std::min(best, cost([&]{
            for (int i=0; i<count; ++i) { init(place); close(place); }
        }, count));
    std::printf("INIT %c %zu %zu %.3f\n", first ? 'A' : 'B', bytes, table, best);
}

void fill(int hz, int mode, int block) {
    float norm[16];
    for (int k = 0; k < 16; ++k) norm[k] = static_cast<float>(hz*(1.0 + 0.0005*k)/48000.0);
    for (int i=0; i<n; ++i) {
        float f = static_cast<float>(hz);
        if (mode == 1) f = static_cast<float>(hz * (1.0 + 0.003 * std::sin(6.283185307179586 * 5.5 * i / 48000.0)));
        if (mode == 2) {
            const int j = (i / block) & 15;
            const double a = static_cast<double>(norm[(j+15)&15]) * 48000.0;
            const double b = static_cast<double>(norm[j]) * 48000.0;
            f = static_cast<float>(a + ((b-a) / block) * (1 + i % block));
        }
        volatile double units = f * (0x1p52 / 48000.0);
        delta[i] = std::trunc(units+0.5) * 0x1p-52;
    }
}
void run(void* place, int block, int shape, int mode, bool hashing) {
    secondStart(place, delta[0]);
    const int span = block == 1 ? chunk : block;
    for (int offset=0; offset<n; offset+=chunk) {
        float* out = hashing ? output + offset : reinterpret_cast<float*>(storage);
        for (int i=0; i<chunk; i+=span)
            secondRun(place, delta+offset+i, out+i, span, shape, mode == 0);
    }
}
int check() {
    if (std::max(firstSize(), secondSize()) > 32000) return 1;
    setup(true);
    setup(false);
    for (int shape : {0, 1}) for (int pitch : pitches)
    for (int mode : {0, 1, 2}) for (int block : blocks) {
        fill(pitch, mode, block);
        double best = 1e30;
        std::uint64_t hash = 0;
        for (int pass = 0; pass < 8; ++pass) {
            void* p = storage + 32768 + shift[pass & 3];
            secondInit(p);
            best = std::min(best, cost([&]{ run(p, block, shape, mode, false); }, n));
            if (pass == 0) {
                run(p, block, shape, mode, true);
                for (const float v : output) if (!std::isfinite(v)) return 2;
                hash = hashOf(output);
            }
            secondClose(p);
        }
        std::printf("BR %s %d %s %d %.5f %016llx\n", shape ? "lin" : "saw", pitch, profile[mode],
                    block, best, static_cast<unsigned long long>(hash));
    }
    return 0;
}
}

int main() { return pole_clock::check(); }
