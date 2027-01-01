/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

bool TranslatorVisitor::SBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const size_t R = immr.ZeroExtend<size_t>();
    const size_t S = imms.ZeroExtend<size_t>();
    const auto src = X(datasize, Rn);

    if (R <= S) {
        X(datasize, Rd, ir.SignedExtractBits(src, R, S - R + 1));
    } else {
        X(datasize, Rd, ir.LogicalShiftLeft(ir.SignedExtractBits(src, 0, S + 1), ir.Imm8(static_cast<u8>(datasize - R))));
    }
    return true;
}

bool TranslatorVisitor::BFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const size_t R = immr.ZeroExtend<size_t>();
    const size_t S = imms.ZeroExtend<size_t>();
    const auto dst = X(datasize, Rd);
    const auto src = X(datasize, Rn);

    if (R == 0) {
        X(datasize, Rd, ir.InsertBits(dst, src, 0, S + 1));
    } else if (R <= S) {
        X(datasize, Rd, ir.InsertBits(dst, ir.ExtractBits(src, R, S - R + 1), 0, S - R + 1));
    } else {
        X(datasize, Rd, ir.InsertBits(dst, src, datasize - R, S + 1));
    }
    return true;
}

bool TranslatorVisitor::UBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const size_t R = immr.ZeroExtend<size_t>();
    const size_t S = imms.ZeroExtend<size_t>();
    const auto src = X(datasize, Rn);

    if (R <= S) {
        X(datasize, Rd, ir.ExtractBits(src, R, S - R + 1));
    } else if (S + 1 == R) {
        X(datasize, Rd, ir.LogicalShiftLeft(src, ir.Imm8(static_cast<u8>(datasize - R))));
    } else {
        X(datasize, Rd, ir.InsertBits(I(datasize, 0), src, datasize - R, S + 1));
    }
    return true;
}

bool TranslatorVisitor::ASR_1(Imm<5> immr, Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm32(immr.ZeroExtend<u32>()));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::ASR_2(Imm<6> immr, Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm64(immr.ZeroExtend<u64>()));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantByte(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantByte(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantHalf(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantHalf(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTW(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantWord(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::EXTR(bool sf, bool N, Reg Rm, Imm<6> imms, Reg Rn, Reg Rd) {
    if (N != sf) {
        return UnallocatedEncoding();
    }

    if (!sf && imms.Bit<5>()) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;

    const IR::U32U64 m = X(datasize, Rm);
    const IR::U32U64 n = X(datasize, Rn);
    const IR::U32U64 result = ir.ExtractRegister(m, n, ir.Imm8(imms.ZeroExtend<u8>()));

    X(datasize, Rd, result);
    return true;
}

}  // namespace Dynarmic::A64
