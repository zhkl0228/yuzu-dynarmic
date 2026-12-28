/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {
namespace {
bool FPCompare(TranslatorVisitor& v, Imm<2> type, Vec Vm, Cond cond, Vec Vn, Imm<4> nzcv, bool exc_on_qnan) {
    const auto datasize = FPGetDataSize(type);
    if (!datasize) {
        return v.UnallocatedEncoding();
    }
    const u32 flags = nzcv.ZeroExtend<u32>() << 28;

    // Without the condition the numbers raise no exceptions: zeros do not
    const auto operand = [&](Vec vec) -> IR::U32U64 {
        if (*datasize == 64) {
            return v.ir.ConditionalSelect(cond, IR::U64{v.V_scalar(64, vec)}, v.ir.Imm64(0));
        }
        if (*datasize == 16) {
            const IR::U32 half = v.ir.ConditionalSelect(cond, v.ir.ZeroExtendToWord(v.V_scalar(16, vec)), v.ir.Imm32(0));
            return v.ir.FPHalfToSingle(v.ir.LeastSignificantHalf(half), v.ir.current_location->FPCR().RMode());
        }
        return v.ir.ConditionalSelect(cond, IR::U32{v.V_scalar(32, vec)}, v.ir.Imm32(0));
    };

    const IR::NZCV then_flags = v.ir.FPCompare(operand(Vn), operand(Vm), exc_on_qnan);
    const IR::NZCV else_flags = v.ir.NZCVFromPackedFlags(v.ir.Imm32(flags));
    v.ir.SetNZCV(v.ir.ConditionalSelect(cond, then_flags, else_flags));
    return true;
}
}  // Anonymous namespace

bool TranslatorVisitor::FCCMP_float(Imm<2> type, Vec Vm, Cond cond, Vec Vn, Imm<4> nzcv) {
    return FPCompare(*this, type, Vm, cond, Vn, nzcv, false);
}

bool TranslatorVisitor::FCCMPE_float(Imm<2> type, Vec Vm, Cond cond, Vec Vn, Imm<4> nzcv) {
    return FPCompare(*this, type, Vm, cond, Vn, nzcv, true);
}

}  // namespace Dynarmic::A64
