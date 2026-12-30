/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {
namespace {
/// Double precision has each word exactly, but not each doubleword. This replaces the bits below what it has by one that tells whether
/// any is set, for a doubleword that needs more: half precision rounds the result like the doubleword itself.
IR::U64 ExactDoubleword(IR::IREmitter& ir, const IR::U64& value, bool is_signed) {
    const IR::U64 magnitude = is_signed ? IR::U64(ir.Eor(value, ir.ArithmeticShiftRight(value, ir.Imm8(63)))) : value;
    const IR::U64 excess = ir.LogicalShiftRight(magnitude, ir.Imm8(53));
    const IR::U64 mask = ir.And(ir.ArithmeticShiftRight(ir.Sub(ir.Imm64(0), excess), ir.Imm8(63)), ir.Imm64(0xFFF));
    const IR::U64 sticky = ir.And(ir.Add(ir.And(value, mask), mask), ir.Imm64(0x1000));
    return ir.Or(ir.AndNot(value, mask), sticky);
}
}  // Anonymous namespace

bool TranslatorVisitor::SCVTF_float_fix(bool sf, Imm<2> type, Imm<6> scale, Reg Rn, Vec Vd) {
    const size_t intsize = sf ? 64 : 32;
    const auto fltsize = FPGetDataSize(type);
    if (!fltsize) {
        return UnallocatedEncoding();
    }
    if (!sf && !scale.Bit<5>()) {
        return UnallocatedEncoding();
    }
    const u8 fracbits = 64 - scale.ZeroExtend<u8>();
    const FP::RoundingMode rounding_mode = ir.current_location->FPCR().RMode();

    const IR::U32U64 intval = X(intsize, Rn);
    if (*fltsize == 16) {
        const IR::U32U64 exact = sf ? IR::U32U64(ExactDoubleword(ir, intval, true)) : intval;
        V_scalar(16, Vd, ir.FPDoubleToHalf(ir.FPSignedFixedToDouble(exact, fracbits, rounding_mode), rounding_mode));
        return true;
    }
    const IR::U32U64 fltval = [&]() -> IR::U32U64 {
        switch (*fltsize) {
        case 32:
            return ir.FPSignedFixedToSingle(intval, fracbits, rounding_mode);
        case 64:
            return ir.FPSignedFixedToDouble(intval, fracbits, rounding_mode);
        }
        UNREACHABLE();
    }();

    V_scalar(*fltsize, Vd, fltval);
    return true;
}

bool TranslatorVisitor::UCVTF_float_fix(bool sf, Imm<2> type, Imm<6> scale, Reg Rn, Vec Vd) {
    const size_t intsize = sf ? 64 : 32;
    const auto fltsize = FPGetDataSize(type);
    if (!fltsize) {
        return UnallocatedEncoding();
    }
    if (!sf && !scale.Bit<5>()) {
        return UnallocatedEncoding();
    }
    const u8 fracbits = 64 - scale.ZeroExtend<u8>();
    const FP::RoundingMode rounding_mode = ir.current_location->FPCR().RMode();

    const IR::U32U64 intval = X(intsize, Rn);
    if (*fltsize == 16) {
        const IR::U32U64 exact = sf ? IR::U32U64(ExactDoubleword(ir, intval, false)) : intval;
        V_scalar(16, Vd, ir.FPDoubleToHalf(ir.FPUnsignedFixedToDouble(exact, fracbits, rounding_mode), rounding_mode));
        return true;
    }
    const IR::U32U64 fltval = [&]() -> IR::U32U64 {
        switch (*fltsize) {
        case 32:
            return ir.FPUnsignedFixedToSingle(intval, fracbits, rounding_mode);
        case 64:
            return ir.FPUnsignedFixedToDouble(intval, fracbits, rounding_mode);
        }
        UNREACHABLE();
    }();

    V_scalar(*fltsize, Vd, fltval);
    return true;
}

bool TranslatorVisitor::FCVTZS_float_fix(bool sf, Imm<2> type, Imm<6> scale, Vec Vn, Reg Rd) {
    const size_t intsize = sf ? 64 : 32;
    const auto fltsize = FPGetDataSize(type);
    if (!fltsize) {
        return UnallocatedEncoding();
    }
    if (!sf && !scale.Bit<5>()) {
        return UnallocatedEncoding();
    }
    const u8 fracbits = 64 - scale.ZeroExtend<u8>();

    const IR::U32U64 fltval = V_single_or_double(*fltsize, Vn);
    IR::U32U64 intval;
    if (intsize == 32) {
        intval = ir.FPToFixedS32(fltval, fracbits, FP::RoundingMode::TowardsZero);
    } else if (intsize == 64) {
        intval = ir.FPToFixedS64(fltval, fracbits, FP::RoundingMode::TowardsZero);
    } else {
        UNREACHABLE();
    }

    X(intsize, Rd, intval);
    return true;
}

bool TranslatorVisitor::FCVTZU_float_fix(bool sf, Imm<2> type, Imm<6> scale, Vec Vn, Reg Rd) {
    const size_t intsize = sf ? 64 : 32;
    const auto fltsize = FPGetDataSize(type);
    if (!fltsize) {
        return UnallocatedEncoding();
    }
    if (!sf && !scale.Bit<5>()) {
        return UnallocatedEncoding();
    }
    const u8 fracbits = 64 - scale.ZeroExtend<u8>();

    const IR::U32U64 fltval = V_single_or_double(*fltsize, Vn);
    IR::U32U64 intval;
    if (intsize == 32) {
        intval = ir.FPToFixedU32(fltval, fracbits, FP::RoundingMode::TowardsZero);
    } else if (intsize == 64) {
        intval = ir.FPToFixedU64(fltval, fracbits, FP::RoundingMode::TowardsZero);
    } else {
        UNREACHABLE();
    }

    X(intsize, Rd, intval);
    return true;
}

}  // namespace Dynarmic::A64
