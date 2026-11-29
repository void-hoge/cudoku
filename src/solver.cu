#include "solver.hpp"
#include "triad.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

namespace cudoku {
namespace {

using namespace triad;
constexpr int kTile = 16;
constexpr int kBlockThreads = 128;
constexpr int kMaxTiles = 4096;
constexpr unsigned kChunkSize = 8;
constexpr int kBoxes = 9;
constexpr int kBands = 6;
// A band/digit starts with at most six configurations, so halving it
// down to one can leave at most three live continuations on a path.
constexpr int kDepth = kBands * 9 * 3;

// Compact snapshots keep three 9-bit fields per word. Live boxes use the
// register-friendly layout instead.
struct PackedBox {
    Triads a, b, c, h, v;

    __device__ static PackedBox encode(const Box& box) {
        return {compact(box.a), compact(box.b), compact(box.c),
                pack(unsigned(box.a >> 48), unsigned(box.b >> 48), unsigned(box.c >> 48)),
                compact(box.v)};
    }

    __device__ Box decode() const {
        return {spread(a) | (Row{field(h, 0)} << 48), spread(b) | (Row{field(h, 1)} << 48),
                spread(c) | (Row{field(h, 2)} << 48), spread(v)};
    }
};

struct Frame {
    PackedBox boxes[kBoxes];
    Band bands[kBands];
};
static_assert(sizeof(Frame) == 228);

struct Tile {
    int lane;
    unsigned mask;

    __device__ unsigned from(unsigned value, int source) const {
        return __shfl_sync(mask, value, source, kTile);
    }
    __device__ bool any(bool value) const { return __any_sync(mask, value); }
    __device__ unsigned min(unsigned value) const {
#if __CUDA_ARCH__ >= 800
        return __reduce_min_sync(mask, value);
#else
        for (int offset = kTile / 2; offset; offset /= 2) {
            const unsigned peer = __shfl_xor_sync(mask, value, offset, kTile);
            value = peer < value ? peer : value;
        }
        return value;
#endif
    }
};

// Logical deque [DFS continuations | unread roots], owned by one tile.
struct Deque {
    Frame* front;
    int depth = 0;

    __device__ void push(const Tile& tile, const Box& box, Band band) {
        auto& f = front[depth++];
        if (tile.lane < kBoxes) f.boxes[tile.lane] = PackedBox::encode(box);
        else if (tile.lane < kBoxes + kBands) f.bands[tile.lane - kBoxes] = band;
        __syncwarp(tile.mask);
    }

    __device__ void pop(const Tile& tile, Box& box, Band& band) {
        const auto& f = front[--depth];
        if (tile.lane < kBoxes) box = f.boxes[tile.lane].decode();
        else if (tile.lane < kBoxes + kBands) band = f.bands[tile.lane - kBoxes];
        __syncwarp(tile.mask);
    }
};

__device__ Box initial_box(const Puzzle& input, int box) {
    const int offset = box / 3 * 27 + box % 3 * 3;
    Row rows[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        Row row = kMargin;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const char ch = input.cells[offset + r * 9 + c];
            const unsigned digit = (ch >= '1' && ch <= '9') ? 1u << (ch - '1') : kDigits;
            row |= Row{digit} << (16 * c);
        }
        rows[r] = row;
    }
    return {rows[0], rows[1], rows[2], kReal};
}

__device__ void write_box(Result& out, int box, const Box& x) {
    const int offset = box / 3 * 27 + box % 3 * 3;
    const Row rows[]{x.a, x.b, x.c};
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            out.cells[offset + r * 9 + c] = '0' + __ffs(unsigned(rows[r] >> (16 * c)) & kDigits);
    }
}

// A box sends positive support to its horizontal and vertical band lanes.
// A band sends the support implied by its six persistent permutations back.
__device__ __forceinline__ bool band_step(Band& band, Triads h0, Triads h1, Triads h2,
                                         Triads& a, Triads& b, Triads& c, bool& changed) {
    const Band allowed = configurations(h0, h1, h2);
    Band next{band.lo & allowed.lo, band.hi & allowed.hi};
    support(next, a, b, c);
    const Band pinned = configurations(pin_triad(a), pin_triad(b), pin_triad(c));
    next = {next.lo & pinned.lo, next.hi & pinned.hi};
    support(next, a, b, c);
    const unsigned u = next.lo | next.hi;
    changed = next.lo != band.lo || next.hi != band.hi;
    band = next;
    return (field(u, 0) | field(u, 1) | field(u, 2)) == kDigits;
}

__device__ bool propagate(const Tile& tile, Box& box, Band& band) {
    const int lane = tile.lane;
    const bool is_box = lane < kBoxes;
    const bool is_band = lane >= kBoxes && lane < kBoxes + kBands;
    const bool vertical = lane >= 12;
    const int first = is_band ? (vertical ? lane - 12 : 3 * (lane - 9)) : 0;
    const int stride = vertical ? 3 : 1;
    const int row = lane / 3, col = lane % 3;

    while (true) {
        bool changed = false;
        Triads h = 0, v = 0;
        if (tile.any(is_box && !box_step(box, h, v, changed))) return false;

        // Two messages per box are needed: H for horizontal and V for vertical.
        const Triads h0 = tile.from(h, first), v0 = tile.from(v, first);
        const Triads h1 = tile.from(h, first + stride), v1 = tile.from(v, first + stride);
        const Triads h2 = tile.from(h, first + stride * 2), v2 = tile.from(v, first + stride * 2);
        const Triads p0 = vertical ? v0 : h0, p1 = vertical ? v1 : h1, p2 = vertical ? v2 : h2;
        Triads a = 0, b = 0, c = 0;
        if (tile.any(is_band && !band_step(band, p0, p1, p2, a, b, c, changed))) return false;

        // Pull the appropriate box message from each of the two band lanes.
        const unsigned ha = tile.from(a, 9 + row), va = tile.from(a, 12 + col);
        const unsigned hb = tile.from(b, 9 + row), vb = tile.from(b, 12 + col);
        const unsigned hc = tile.from(c, 9 + row), vc = tile.from(c, 12 + col);
        if (is_box) changed |= restrict_box(box, col == 0 ? ha : col == 1 ? hb : hc,
                                            row == 0 ? va : row == 1 ? vb : vc);
        if (!tile.any(changed)) return true;
    }
}

__device__ __forceinline__ unsigned band_score(Band band, unsigned lane) {
        const unsigned total = __popc(band.lo) + __popc(band.hi);
        if (total > 9) {
            // Count the six configuration bits for all nine digits at once.
            const unsigned a = field(band.lo, 0), b = field(band.lo, 1), c = field(band.lo, 2);
            const unsigned d = field(band.hi, 0), e = field(band.hi, 1), f = field(band.hi, 2);
            const unsigned l0 = a ^ b ^ c, h0 = (a & b) | ((a | b) & c);
            const unsigned l1 = d ^ e ^ f, h1 = (d & e) | ((d | e) & f);
            const unsigned carry = l0 & l1;
            const unsigned low = l0 ^ l1, mid = h0 ^ h1 ^ carry;
            const unsigned high = (h0 & h1) | ((h0 | h1) & carry);
            const unsigned counts[]{mid & ~(high | low), mid & low & ~high,
                                    high & ~(mid | low), high & low & ~mid, high & mid};
            #pragma unroll
            for (unsigned i = 0; i < 5; ++i) {
                if (counts[i]) {
                    const unsigned digit = __ffs(counts[i]) - 1;
                    // Minimize the digit's candidate count globally. Ties
                    // prefer the more constrained band, then lane and digit.
                    return ((i + 2) << 14) | (total << 8) | (lane << 4) | digit;
                }
            }
        }
    return ~0u;
}

__device__ unsigned choose(const Tile& tile, Band band) {
    const unsigned score = tile.lane >= kBoxes && tile.lane < kBoxes + kBands
        ? band_score(band, tile.lane) : ~0u;
    const unsigned best = tile.min(score);
    return best == ~0u ? best : best & 0xff;
}

__device__ __forceinline__ Band split(Band& band, unsigned digit) {
        const unsigned digits = (1u << digit) * 0x40201u;
        unsigned lo = band.lo & digits, hi = band.hi & digits;
        const unsigned half = (__popc(lo) + __popc(hi)) / 2;
        unsigned take_lo = 0, take_hi = 0;
        for (unsigned i = 0; i < half; ++i) {
            if (lo) {
                take_lo |= lo & -lo;
                lo &= lo - 1;
            } else {
                take_hi |= hi & -hi;
                hi &= hi - 1;
            }
        }
        const Band rest{band.lo ^ take_lo, band.hi ^ take_hi};
        band = {(band.lo & ~digits) | take_lo, (band.hi & ~digits) | take_hi};
        return rest;
}

__device__ void branch(const Tile& tile, Deque& deque, const Box& box, Band& band,
                       unsigned choice) {
    Band rest = band;
    if (tile.lane == choice >> 4) rest = split(band, choice & 15);
    deque.push(tile, box, rest);
}

template<bool Dynamic>
struct Roots {
    std::size_t next, end, tail = 0;

    __device__ Roots(std::size_t worker, std::size_t count, int workers, unsigned chunk) {
        if constexpr (Dynamic) {
            next = worker * chunk;
            end = min(next + chunk, count);
            tail = static_cast<std::size_t>(workers) * chunk;
        } else {
            const std::size_t size = count / workers, extra = count % workers;
            next = worker * size + (worker < extra ? worker : extra);
            end = next + size + (worker < extra);
        }
    }

    __device__ bool take(std::size_t& id, std::size_t count, unsigned chunk,
                         unsigned long long* cursor, const Tile& tile) {
        if (next >= end) {
            if constexpr (!Dynamic) return false;
            else {
                unsigned long long offset = 0;
                if (tile.lane == 0) offset = atomicAdd(cursor, static_cast<unsigned long long>(chunk));
                offset = __shfl_sync(tile.mask, offset, 0, kTile);
                if (offset >= count - tail) return false;
                next = tail + offset;
                end = min(next + chunk, count);
            }
        }
        id = next++;
        return true;
    }
};

template<bool Dynamic>
__global__ void solve_kernel(const Puzzle* input, Result* output, Frame* scratch,
                             std::size_t count, int workers, unsigned chunk,
                             unsigned long long* cursor) {
    const auto worker = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kTile;
    if (worker >= static_cast<std::size_t>(workers)) return;
    const Tile tile{static_cast<int>(threadIdx.x % kTile), 0xffffu << (threadIdx.x & 16)};
    Deque deque{scratch + worker * kDepth};
    Roots<Dynamic> roots(worker, count, workers, chunk);
    Box box{};
    Band band{};
    std::size_t id = 0;
    while (true) {
        if (deque.depth != 0) {
            deque.pop(tile, box, band);
        } else {
            if (!roots.take(id, count, chunk, cursor, tile)) break;
            if (tile.lane < kBoxes) box = initial_box(input[id], tile.lane);
            else band = {kTriplet, kTriplet};
        }
        while (propagate(tile, box, band)) {
            const unsigned choice = choose(tile, band);
            if (choice == ~0u) {
                // For each digit the fixed H/V mini-lines meet at one cell per box.
                if (tile.lane < kBoxes) write_box(output[id], tile.lane, box);
                deque.depth = 0;
                break;
            }
            branch(tile, deque, box, band, choice);
        }
    }
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        if (count) check(cudaMalloc(&data, count * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Event {
    cudaEvent_t handle = nullptr;
    Event() { check(cudaEventCreate(&handle), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

struct GpuBatch {
    const std::size_t count;
    const int workers = static_cast<int>(std::min<std::size_t>(count, kMaxTiles));
    // Keep an initial chunk for every tile, even on small batches. If the
    // initial chunks cover the entire input, static scheduling is identical.
    const unsigned chunk = static_cast<unsigned>(std::min<std::size_t>(kChunkSize, count / workers));
    const bool has_tail = static_cast<std::size_t>(workers) * chunk < count;
    DeviceBuffer<Puzzle> input{count};
    DeviceBuffer<Result> output{count};
    DeviceBuffer<Frame> scratch{static_cast<std::size_t>(workers) * kDepth};
    DeviceBuffer<unsigned long long> cursor{has_tail ? 1u : 0u};
    Event start, stop;

    explicit GpuBatch(const std::vector<Puzzle>& puzzles) : count(puzzles.size()) {
        check(cudaMemcpy(input.data, puzzles.data(), count * sizeof(Puzzle), cudaMemcpyHostToDevice),
              "copy puzzles to device");
        clear_output();
    }

    void clear_output() {
        check(cudaMemset(output.data, 0, count * sizeof(Result)), "clear results");
    }

    float run(int launches) {
        constexpr int workers_per_block = kBlockThreads / kTile;
        const int blocks = (workers - 1) / workers_per_block + 1;
        check(cudaEventRecord(start.handle), "record start");
        for (int i = 0; i < launches; ++i) {
            if (has_tail) {
                check(cudaMemsetAsync(cursor.data, 0, sizeof(*cursor.data)), "reset work cursor");
                solve_kernel<true><<<blocks, kBlockThreads>>>(
                    input.data, output.data, scratch.data, count, workers, chunk, cursor.data);
            } else {
                solve_kernel<false><<<blocks, kBlockThreads>>>(
                    input.data, output.data, scratch.data, count, workers, chunk, nullptr);
            }
            check(cudaGetLastError(), "launch solve_kernel");
        }
        check(cudaEventRecord(stop.handle), "record stop");
        check(cudaEventSynchronize(stop.handle), "run solve_kernel");
        float ms;
        check(cudaEventElapsedTime(&ms, start.handle, stop.handle), "read kernel time");
        return ms;
    }

    std::vector<Result> download() const {
        std::vector<Result> results(count);
        check(cudaMemcpy(results.data(), output.data, count * sizeof(Result), cudaMemcpyDeviceToHost),
              "copy results to host");
        return results;
    }
};

} // namespace

std::vector<Result> solve(const std::vector<Puzzle>& puzzles, float& kernel_ms) {
    kernel_ms = 0;
    if (puzzles.empty()) return {};
    GpuBatch batch(puzzles);
    kernel_ms = batch.run(1);
    return batch.download();
}

std::vector<Result> benchmark(const std::vector<Puzzle>& puzzles, double seconds,
                              BenchmarkStats& stats) {
    stats = {};
    if (!std::isfinite(seconds) || seconds <= 0)
        throw std::invalid_argument("benchmark duration must be finite and positive");
    if (puzzles.empty()) return {};
    GpuBatch batch(puzzles);

    double ms_per_round = batch.run(2) / 2.0;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    do {
        // Queue about 80 ms of work per synchronization, tapering near the deadline.
        const double target_ms = std::min(80.0, (seconds - stats.wall_ms / 1000) * 1000);
        const int launches = static_cast<int>(std::clamp(target_ms / std::max(ms_per_round, 0.001),
                                                         1.0, 64.0));
        const double gpu_ms = batch.run(launches);
        ms_per_round = gpu_ms / launches;
        stats.gpu_ms += gpu_ms;
        stats.rounds += launches;
        stats.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    } while (stats.wall_ms / 1000 < seconds);

    batch.clear_output(); // Ensure no earlier launch can mask a missing result.
    batch.run(1);
    return batch.download();
}

} // namespace cudoku
