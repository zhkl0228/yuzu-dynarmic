/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

#include "dynarmic/ir/ir_emitter.h"

/// What the SHA1 instructions do, which are the same in A32 and A64
namespace Dynarmic::SHA1 {

inline IR::U32 Choose(IR::IREmitter& ir, IR::U32 x, IR::U32 y, IR::U32 z) {
    return ir.Eor(ir.And(ir.Eor(y, z), x), z);
}

inline IR::U32 Majority(IR::IREmitter& ir, IR::U32 x, IR::U32 y, IR::U32 z) {
    return ir.Or(ir.And(x, y), ir.And(ir.Or(x, y), z));
}

inline IR::U32 Parity(IR::IREmitter& ir, IR::U32 x, IR::U32 y, IR::U32 z) {
    return ir.Eor(ir.Eor(y, z), x);
}

using HashUpdateFunction = IR::U32(IR::IREmitter&, IR::U32, IR::U32, IR::U32);

/// SHA1C, SHA1M and SHA1P
inline IR::U128 HashUpdate(IR::IREmitter& ir, IR::U128 x, const IR::U128& n, const IR::U128& w, HashUpdateFunction fn) {
    IR::U32 y = ir.VectorGetElement(32, n, 0);

    for (size_t i = 0; i < 4; i++) {
        const IR::U32 low_x = ir.VectorGetElement(32, x, 0);
        const IR::U32 after_low_x = ir.VectorGetElement(32, x, 1);
        const IR::U32 before_high_x = ir.VectorGetElement(32, x, 2);
        const IR::U32 high_x = ir.VectorGetElement(32, x, 3);
        const IR::U32 t = fn(ir, after_low_x, before_high_x, high_x);
        const IR::U32 w_segment = ir.VectorGetElement(32, w, i);

        y = ir.Add(ir.Add(ir.Add(y, ir.RotateRight(low_x, ir.Imm8(27))), t), w_segment);
        x = ir.VectorSetElement(32, x, 1, ir.RotateRight(after_low_x, ir.Imm8(2)));

        // Move each 32-bit element to the left once
        // e.g. [3, 2, 1, 0], becomes [2, 1, 0, 3]
        const IR::U128 shuffled_x = ir.VectorRotateWholeVectorRight(x, 96);
        x = ir.VectorSetElement(32, shuffled_x, 0, y);
        y = high_x;
    }

    return x;
}

/// SHA1SU0
inline IR::U128 ScheduleUpdate0(IR::IREmitter& ir, const IR::U128& d, const IR::U128& n, const IR::U128& m) {
    const IR::U128 low = ir.VectorSetElement(64, ir.ZeroVector(), 0, ir.VectorGetElement(64, d, 1));
    const IR::U128 result = ir.VectorSetElement(64, low, 1, ir.VectorGetElement(64, n, 0));

    return ir.VectorEor(ir.VectorEor(result, d), m);
}

/// SHA1SU1
inline IR::U128 ScheduleUpdate1(IR::IREmitter& ir, const IR::U128& d, const IR::U128& n) {
    // Shuffle down the whole vector and zero out the top 32 bits
    const IR::U128 shuffled_n = ir.VectorSetElement(32, ir.VectorRotateWholeVectorRight(n, 32), 3, ir.Imm32(0));
    const IR::U128 t = ir.VectorEor(d, shuffled_n);
    const IR::U128 rotated_t = ir.VectorRotateLeft(32, t, 1);

    const IR::U32 low_rotated_t = ir.RotateRight(ir.VectorGetElement(32, rotated_t, 0), ir.Imm8(31));
    const IR::U32 high_t = ir.VectorGetElement(32, rotated_t, 3);
    return ir.VectorSetElement(32, rotated_t, 3, ir.Eor(low_rotated_t, high_t));
}

}  // namespace Dynarmic::SHA1
