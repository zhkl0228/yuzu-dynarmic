/* This file is part of the dynarmic project.
 * Copyright (c) 2019 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

/// N and Z are those of the low bits, and V tells whether a signed number of these bits has the one above them
static bool SetFlagsOfLowBits(TranslatorVisitor& v, size_t bits, Reg Rn) {
    const IR::U32 operand = v.ir.LeastSignificantWord(v.ir.GetX(Rn));
    const auto to_bit = [&](size_t from, u8 to) {
        return v.ir.And(v.ir.LogicalShiftLeft(operand, v.ir.Imm8(static_cast<u8>(to - from))), v.ir.Imm32(1U << to));
    };
    const IR::U32 n = to_bit(bits - 1, 31);
    const IR::U32 low = v.ir.And(operand, v.ir.Imm32((1U << bits) - 1));
    const IR::U32 is_zero = v.ir.LogicalShiftRight(IR::U32{v.ir.CountLeadingZeros(low)}, v.ir.Imm8(5));
    const IR::U32 z = v.ir.LogicalShiftLeft(is_zero, v.ir.Imm8(30));
    const IR::U32 c = v.ir.And(v.ir.GetNZCVRaw(), v.ir.Imm32(1U << 29));
    const IR::U32 o = v.ir.Eor(to_bit(bits, 28), to_bit(bits - 1, 28));
    v.ir.SetNZCVRaw(v.ir.Or(v.ir.Or(n, z), v.ir.Or(c, o)));
    return true;
}

bool TranslatorVisitor::SETF8(Reg Rn) {
    return SetFlagsOfLowBits(*this, 8, Rn);
}

bool TranslatorVisitor::SETF16(Reg Rn) {
    return SetFlagsOfLowBits(*this, 16, Rn);
}

bool TranslatorVisitor::CFINV() {
    const IR::U32 nzcv = ir.GetNZCVRaw();
    const IR::U32 result = ir.Eor(nzcv, ir.Imm32(0x20000000));

    ir.SetNZCVRaw(result);
    return true;
}

bool TranslatorVisitor::RMIF(Imm<6> lsb, Reg Rn, Imm<4> mask) {
    const u32 mask_value = mask.ZeroExtend();

    // If no bits are to be moved into the NZCV bits, then we
    // just preserve the bits and do no extra work.
    if (mask_value == 0) {
        ir.SetNZCVRaw(ir.GetNZCVRaw());
        return true;
    }

    const IR::U64 tmp_reg = ir.GetX(Rn);
    const IR::U64 rotated = ir.RotateRight(tmp_reg, ir.Imm8(lsb.ZeroExtend<u8>()));
    const IR::U32 shifted = ir.LeastSignificantWord(ir.LogicalShiftLeft(rotated, ir.Imm8(28)));

    // On the other hand, if all mask bits are set, then we move all four
    // relevant bits in the source register to the NZCV bits.
    if (mask_value == 0b1111) {
        ir.SetNZCVRaw(shifted);
        return true;
    }

    // Determine which bits from the PSTATE will be preserved during the operation.
    u32 preservation_mask = 0;
    if ((mask_value & 0b1000) == 0) {
        preservation_mask |= 1U << 31;
    }
    if ((mask_value & 0b0100) == 0) {
        preservation_mask |= 1U << 30;
    }
    if ((mask_value & 0b0010) == 0) {
        preservation_mask |= 1U << 29;
    }
    if ((mask_value & 0b0001) == 0) {
        preservation_mask |= 1U << 28;
    }

    const IR::U32 masked = ir.And(shifted, ir.Imm32(~preservation_mask));
    const IR::U32 nzcv = ir.And(ir.GetNZCVRaw(), ir.Imm32(preservation_mask));
    const IR::U32 result = ir.Or(nzcv, masked);

    ir.SetNZCVRaw(result);
    return true;
}

}  // namespace Dynarmic::A64
