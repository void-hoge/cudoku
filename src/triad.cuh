#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace cudoku::triad {

// Two 16-bit candidate fields per 32-bit word. Only rotations and field
// moves cross the word boundary; arithmetic on the fields never needs carry.
struct Row {
    uint32_t lo, hi;

    __host__ __device__ constexpr Row(uint64_t x = 0) : lo(x), hi(x >> 32) {}
    __host__ __device__ constexpr Row(uint32_t lo, uint32_t hi) : lo(lo), hi(hi) {}
    __device__ constexpr explicit operator unsigned() const { return lo; }
    __device__ constexpr explicit operator bool() const { return (lo | hi) != 0; }

    __device__ friend constexpr Row operator&(Row a, Row b) { return {a.lo & b.lo, a.hi & b.hi}; }
    __device__ friend constexpr Row operator|(Row a, Row b) { return {a.lo | b.lo, a.hi | b.hi}; }
    __device__ friend constexpr Row operator^(Row a, Row b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }
    __device__ friend constexpr Row operator~(Row a) { return {~a.lo, ~a.hi}; }
    __device__ friend constexpr bool operator!=(Row a, Row b) {
        return ((a.lo ^ b.lo) | (a.hi ^ b.hi)) != 0;
    }
    __device__ friend constexpr Row operator<<(Row x, unsigned n) {
        if (n == 0) return x;
        if (n >= 32) return {0, x.lo << (n - 32)};
        return {x.lo << n, (x.hi << n) | (x.lo >> (32 - n))};
    }
    __device__ friend constexpr Row operator>>(Row x, unsigned n) {
        if (n == 0) return x;
        if (n >= 32) return {x.hi >> (n - 32), 0};
        return {(x.lo >> n) | (x.hi << (32 - n)), x.hi >> n};
    }
    __device__ Row& operator|=(Row x) { return *this = *this | x; }
};
constexpr unsigned kDigits = 0x1ff;
constexpr Row kMargin = uint64_t{kDigits} << 48;
constexpr Row kReal = 0x01ff01ff01ffull;
constexpr Row kRow = 0x01ff01ff01ff01ffull;
constexpr Row kOnes = 0x0001000100010001ull;
constexpr Row kGuard = 0x8000800080008000ull;

// Four 16-bit fields per matrix row. The right
// column/bottom row encode the literals "digit not in this mini-line".
struct alignas(16) Box {
    Row a, b, c, v;
};
static_assert(sizeof(Box) == 32);

// Both types use three 9-bit fields per 32-bit word. In a Triads word,
// fields index mini-lines. In a Band, they index permutations (0..5).
using Triads = unsigned;
struct Band { unsigned lo, hi; };
static_assert(sizeof(Band) == 8);
constexpr unsigned kTriplet = (1u << 27) - 1;

__device__ __forceinline__ unsigned field(Triads x, int n) {
    return x >> (9 * n) & kDigits;
}

__device__ __forceinline__ Triads pack(unsigned a, unsigned b, unsigned c) {
    return a | (b << 9) | (c << 18);
}

__device__ __forceinline__ Row spread(Triads x) {
    return Row{x & kDigits} | (Row{x & (kDigits << 9)} << 7) |
           (Row{x & (kDigits << 18)} << 14);
}

__device__ __forceinline__ Triads compact(Row x) {
    return pack(unsigned(x) & kDigits, unsigned(x >> 16) & kDigits,
                unsigned(x >> 32) & kDigits);
}

__device__ __forceinline__ Triads other_triads(Triads x) {
    return ((x << 9 | x >> 18) | (x << 18 | x >> 9)) & kTriplet;
}

__device__ __forceinline__ Row row_peers(Row x) {
    return (x >> 16 | x << 48) | (x >> 32 | x << 32) | (x >> 48 | x << 16);
}

__device__ __forceinline__ unsigned row_union(Row x) {
    return unsigned(x | (x >> 16) | (x >> 32)) & kDigits; // real cells only
}

__device__ __forceinline__ Row counts(Row x) {
    return {unsigned(__popc(x.lo & kDigits) | (__popc(x.lo >> 16) << 16)),
            unsigned(__popc(x.hi & kDigits) | (__popc(x.hi >> 16) << 16))};
}

// Every call guards each 16-bit field against borrow, including the
// conversion of the top-bit flags to full masks below.
__device__ __forceinline__ Row sub_fields(Row a, Row b) {
    return {a.lo - b.lo, a.hi - b.hi};
}

__device__ __forceinline__ Row splat(unsigned m) {
    const unsigned pair = m | (m << 16);
    return {pair, pair};
}

// Subtraction of one per field, without borrowing across fields.
__device__ __forceinline__ Row multi_bits(Row x) {
    return x & sub_fields(x | kGuard, kOnes);
}

template<uint64_t Minimum>
__device__ __forceinline__ Row assertions(Row x, Row peers, Row n) {
    const Row above = sub_fields(n | kGuard, Row{Minimum + 0x0001000100010001ull}) & kGuard;
    return x & ~(peers & sub_fields(above, above >> 15));
}

__device__ __forceinline__ Row restrict_real(Row x, Row asserted, Row banned) {
    const Row nonempty = sub_fields(asserted | kGuard, kOnes) & kGuard;
    return (x & ~(banned | sub_fields(nonempty, nonempty >> 15))) | asserted;
}

// One parallel pass of the box clauses. The three real rows and columns
// each have an exactly-one clause per digit including the negative triad.
// The negative triads must each have at least six of the nine digits.
__device__ __forceinline__ bool box_step(Box& x, Triads& h, Triads& v, bool& changed) {
    constexpr uint64_t min_row = 0x0006000100010001ull;
    constexpr uint64_t min_v = 0x0000000600060006ull;
    const Row a = x.a, b = x.b, c = x.c, d = x.v;
    const Row ab = a | b, bc = b | c, ac = a | c;
    const Row na = counts(a), nb = counts(b), nc = counts(c), nd = counts(d);
    const Row minimum_ok = sub_fields(na | kGuard, min_row) & sub_fields(nb | kGuard, min_row) &
                           sub_fields(nc | kGuard, min_row) & sub_fields(nd | kGuard, min_v);
    const Row pa = row_peers(a), pb = row_peers(b), pc = row_peers(c);
    if ((minimum_ok & kGuard) != kGuard || ((ab | c | d) & kReal) != kReal ||
        ((a | pa) & (b | pb) & (c | pc)) != kRow) return false;

    const Row aa = assertions<min_row>(a, pa & (bc | d), na);
    const Row ba = assertions<min_row>(b, pb & (ac | d), nb);
    const Row ca = assertions<min_row>(c, pc & (ab | d), nc);
    // The margin row has no row clause, only the three real columns.
    const Row va = assertions<min_v>(d, ab | c, nd);
    const Row ar = aa & kReal, br = ba & kReal, cr = ca & kReal;
    const unsigned ah = row_union(ar), bh = row_union(br), ch = row_union(cr);
    if ((((ah & bh) | ((ah | bh) & ch)) != 0) ||
        (multi_bits(ar) | multi_bits(br) | multi_bits(cr)) ||
        ((ar & row_peers(ar)) | (br & row_peers(br)) | (cr & row_peers(cr)))) return false;

    const Row asserted_cols = ar | br | cr;
    const Row banned = splat(ah | bh | ch);
    x = {restrict_real(a, ar, (banned & kReal) | (Row{ah} << 48)),
         restrict_real(b, br, (banned & kReal) | (Row{bh} << 48)),
         restrict_real(c, cr, (banned & kReal) | (Row{ch} << 48)),
         d & ~asserted_cols};
    // An asserted cell also rules out the other two positions in each band.
    h = kTriplet ^ (pack(unsigned(aa >> 48), unsigned(ba >> 48), unsigned(ca >> 48)) |
                    other_triads(pack(ah, bh, ch)));
    v = kTriplet ^ (compact(va) | other_triads(compact(asserted_cols)));
    changed = ((a ^ x.a) | (b ^ x.b) | (c ^ x.c) | (d ^ x.v)) != 0;
    return true;
}

__device__ __forceinline__ bool restrict_box(Box& x, Triads h, Triads v) {
    const Row va = spread(v);
    const Row hs = spread(other_triads(h));
    const Row a = x.a & ((hs << 48) | (splat(field(h, 0)) & va));
    const Row b = x.b & ((hs << 32 & kMargin) | (splat(field(h, 1)) & va));
    const Row c = x.c & ((hs << 16 & kMargin) | (splat(field(h, 2)) & va));
    const Row d = x.v & spread(other_triads(v));
    const bool changed = ((a ^ x.a) | (b ^ x.b) | (c ^ x.c) | (d ^ x.v)) != 0;
    x = {a, b, c, d};
    return changed;
}

// Each permutation assigns distinct mini-line indices to the three boxes.
__device__ __forceinline__ Band configurations(Triads a, Triads b, Triads c) {
    const auto a0 = field(a, 0), a1 = field(a, 1), a2 = field(a, 2);
    const auto b0 = field(b, 0), b1 = field(b, 1), b2 = field(b, 2);
    const auto c0 = field(c, 0), c1 = field(c, 1), c2 = field(c, 2);
    return {pack(a0 & b1 & c2, a0 & b2 & c1, a1 & b0 & c2),
            pack(a1 & b2 & c0, a2 & b0 & c1, a2 & b1 & c0)};
}

__device__ __forceinline__ void support(Band x, Triads& a, Triads& b, Triads& c) {
    const auto p0 = field(x.lo, 0), p1 = field(x.lo, 1), p2 = field(x.lo, 2);
    const auto p3 = field(x.hi, 0), p4 = field(x.hi, 1), p5 = field(x.hi, 2);
    a = pack(p0 | p1, p2 | p3, p4 | p5);
    b = pack(p2 | p4, p0 | p5, p1 | p3);
    c = pack(p3 | p5, p1 | p4, p0 | p2);
}

// A mini-line with exactly three remaining digits must contain all of them.
__device__ __forceinline__ Triads pin_triad(Triads x) {
    const unsigned a = field(x, 0), b = field(x, 1), c = field(x, 2);
    const Triads pinned = pack(__popc(a) == 3 ? a : 0, __popc(b) == 3 ? b : 0,
                               __popc(c) == 3 ? c : 0);
    return kTriplet ^ other_triads(pinned);
}

} // namespace cudoku::triad
