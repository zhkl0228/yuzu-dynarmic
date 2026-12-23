/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/crypto/pac.h"

#include <array>

#include <mcl/stdint.hpp>

namespace Dynarmic::Common::Crypto::PAC {

namespace {

// The 64-bit state is sixteen 4-bit cells, cell i at bits 4i+3:4i

u64 Cell(u64 value, size_t i) {
    return (value >> (4 * i)) & 0xF;
}

// PACCellShuffle and PACCellInvShuffle: cell i of the output is cell order[i] of the input
u64 Permute(u64 value, const std::array<size_t, 16>& order) {
    u64 result = 0;
    for (size_t i = 0; i < 16; i++) {
        result |= Cell(value, order[i]) << (4 * i);
    }
    return result;
}

constexpr std::array<size_t, 16> cell_shuffle{13, 6, 11, 0, 7, 12, 1, 10, 8, 3, 14, 5, 2, 9, 4, 15};
constexpr std::array<size_t, 16> cell_inv_shuffle{3, 6, 12, 9, 14, 11, 1, 4, 8, 13, 7, 2, 5, 0, 10, 15};

// PACSub and PACInvSub: the 4-bit substitution of the PRINCE family, on every cell
u64 Substitute(u64 value, const std::array<u8, 16>& box) {
    u64 result = 0;
    for (size_t i = 0; i < 16; i++) {
        result |= u64{box[Cell(value, i)]} << (4 * i);
    }
    return result;
}

constexpr std::array<u8, 16> sub{0xB, 0x6, 0x8, 0xF, 0xC, 0x0, 0x9, 0xE, 0x3, 0x7, 0x4, 0x5, 0xD, 0x2, 0x1, 0xA};
constexpr std::array<u8, 16> inv_sub{0x5, 0xE, 0xD, 0x8, 0xA, 0xB, 0x1, 0x9, 0x2, 0x6, 0xF, 0x0, 0x4, 0xC, 0x7, 0x3};

// RotCell: a cell rotated left
u64 RotCell(u64 cell, size_t amount) {
    return ((cell << amount) | (cell >> (4 - amount))) & 0xF;
}

// PACMult: each column of four cells, i, i+4, i+8 and i+12, times the involutory matrix circ(0, rho, rho^2, rho)
u64 PACMult(u64 value) {
    u64 result = 0;
    for (size_t i = 0; i < 4; i++) {
        const u64 c0 = Cell(value, i);
        const u64 c4 = Cell(value, i + 4);
        const u64 c8 = Cell(value, i + 8);
        const u64 c12 = Cell(value, i + 12);
        const u64 t0 = RotCell(c8, 1) ^ RotCell(c4, 2) ^ RotCell(c0, 1);
        const u64 t1 = RotCell(c12, 1) ^ RotCell(c4, 1) ^ RotCell(c0, 2);
        const u64 t2 = RotCell(c12, 2) ^ RotCell(c8, 1) ^ RotCell(c0, 1);
        const u64 t3 = RotCell(c12, 1) ^ RotCell(c8, 2) ^ RotCell(c4, 1);
        result |= t3 << (4 * i);
        result |= t2 << (4 * (i + 4));
        result |= t1 << (4 * (i + 8));
        result |= t0 << (4 * (i + 12));
    }
    return result;
}

// TweakCellRot and TweakCellInvRot: the LFSR of the tweak cells and its inverse
u64 TweakCellRot(u64 cell) {
    return (((cell ^ (cell >> 1)) & 1) << 3) | (cell >> 1);
}

u64 TweakCellInvRot(u64 cell) {
    return ((cell << 1) & 0xE) | ((cell ^ (cell >> 3)) & 1);
}

// TweakShuffle and TweakInvShuffle: a permutation of the tweak cells, some of them through the LFSR
struct TweakCell {
    size_t from;
    bool rotate;
};

u64 Tweak(u64 value, const std::array<TweakCell, 16>& order, u64 (*rotate)(u64)) {
    u64 result = 0;
    for (size_t i = 0; i < 16; i++) {
        const u64 cell = Cell(value, order[i].from);
        result |= (order[i].rotate ? rotate(cell) : cell) << (4 * i);
    }
    return result;
}

constexpr std::array<TweakCell, 16> tweak_shuffle{{
    {4, false},
    {5, false},
    {6, true},
    {7, false},
    {11, true},
    {2, false},
    {3, false},
    {8, true},
    {12, false},
    {13, false},
    {14, false},
    {15, true},
    {0, true},
    {1, false},
    {10, true},
    {9, true},
}};

constexpr std::array<TweakCell, 16> tweak_inv_shuffle{{
    {12, true},
    {13, false},
    {5, false},
    {6, false},
    {0, false},
    {1, false},
    {2, true},
    {3, false},
    {7, true},
    {15, true},
    {14, true},
    {4, true},
    {8, false},
    {9, false},
    {10, false},
    {11, true},
}};

constexpr std::array<u64, 5> round_constants{
    0x0000000000000000,
    0x13198A2E03707344,
    0xA4093822299F31D0,
    0x082EFA98EC4E6C89,
    0x452821E638D01377,
};

constexpr u64 alpha = 0xC0AC29B7C97C50DD;

}  // namespace

u64 ComputePAC(u64 data, u64 modifier, u64 key0, u64 key1) {
    // modk0 = key0<0>:key0<63:2>:(key0<63> EOR key0<1>)
    const u64 modified_key0 = ((key0 & 1) << 63) | ((key0 >> 2) << 1) | (((key0 >> 63) ^ (key0 >> 1)) & 1);

    u64 running_modifier = modifier;
    u64 working = data ^ key0;

    for (size_t i = 0; i < 5; i++) {
        working ^= key1 ^ running_modifier;
        working ^= round_constants[i];
        if (i > 0) {
            working = Permute(working, cell_shuffle);
            working = PACMult(working);
        }
        working = Substitute(working, sub);
        running_modifier = Tweak(running_modifier, tweak_shuffle, TweakCellRot);
    }

    working ^= modified_key0 ^ running_modifier;
    working = Permute(working, cell_shuffle);
    working = PACMult(working);
    working = Substitute(working, sub);
    working = Permute(working, cell_shuffle);
    working = PACMult(working);
    working ^= key1;
    working = Permute(working, cell_inv_shuffle);
    working = Substitute(working, inv_sub);
    working = PACMult(working);
    working = Permute(working, cell_inv_shuffle);
    working ^= key0;
    working ^= running_modifier;

    for (size_t i = 0; i < 5; i++) {
        working = Substitute(working, inv_sub);
        if (i < 4) {
            working = PACMult(working);
            working = Permute(working, cell_inv_shuffle);
        }
        running_modifier = Tweak(running_modifier, tweak_inv_shuffle, TweakCellInvRot);
        working ^= round_constants[4 - i];
        working ^= key1 ^ running_modifier;
        working ^= alpha;
    }

    return working ^ modified_key0;
}

}  // namespace Dynarmic::Common::Crypto::PAC
