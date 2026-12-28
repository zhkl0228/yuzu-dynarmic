/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/fp/rounding_mode.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/ir_emitter.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Optimization {

namespace {

IR::U32 SHAchoose(IR::IREmitter& ir, IR::U32 x, IR::U32 y, IR::U32 z) {
    return ir.Eor(ir.And(ir.Eor(y, z), x), z);
}

IR::U32 SHAmajority(IR::IREmitter& ir, IR::U32 x, IR::U32 y, IR::U32 z) {
    return ir.Or(ir.And(x, y), ir.And(ir.Or(x, y), z));
}

IR::U32 SHAparity(IR::IREmitter& ir, IR::U32 x, IR::U32 y, IR::U32 z) {
    return ir.Eor(ir.Eor(y, z), x);
}

void PolyfillSHA1FixedRotate(IR::IREmitter& ir, IR::Inst& inst) {
    const IR::U32 low = ir.VectorGetElement(32, (IR::U128)inst.GetArg(0), 0);

    inst.ReplaceUsesWith(ir.ZeroExtendToQuad(ir.RotateRight(low, ir.Imm8(2))));
}

using SHA1HashFunction = IR::U32(IR::IREmitter&, IR::U32, IR::U32, IR::U32);

void PolyfillSHA1Hash(IR::IREmitter& ir, IR::Inst& inst, SHA1HashFunction fn) {
    IR::U128 x = (IR::U128)inst.GetArg(0);
    IR::U32 y = ir.VectorGetElement(32, (IR::U128)inst.GetArg(1), 0);
    const IR::U128 w = (IR::U128)inst.GetArg(2);

    for (size_t i = 0; i < 4; i++) {
        const IR::U32 low_x = ir.VectorGetElement(32, x, 0);
        const IR::U32 after_low_x = ir.VectorGetElement(32, x, 1);
        const IR::U32 before_high_x = ir.VectorGetElement(32, x, 2);
        const IR::U32 high_x = ir.VectorGetElement(32, x, 3);
        const IR::U32 t = fn(ir, after_low_x, before_high_x, high_x);
        const IR::U32 w_segment = ir.VectorGetElement(32, w, i);

        y = ir.Add(ir.Add(ir.Add(y, ir.RotateRight(low_x, ir.Imm8(27))), t), w_segment);
        x = ir.VectorSetElement(32, x, 1, ir.RotateRight(after_low_x, ir.Imm8(2)));

        // Shuffle all words left by 1 element: [3, 2, 1, 0] -> [2, 1, 0, 3]
        const IR::U128 shuffled_x = ir.VectorRotateWholeVectorRight(x, 96);
        x = ir.VectorSetElement(32, shuffled_x, 0, y);
        y = high_x;
    }

    inst.ReplaceUsesWith(x);
}

void PolyfillSHA1MessageSchedule0(IR::IREmitter& ir, IR::Inst& inst) {
    const IR::U128 x = (IR::U128)inst.GetArg(0);
    const IR::U128 y = (IR::U128)inst.GetArg(1);
    const IR::U128 z = (IR::U128)inst.GetArg(2);

    const IR::U128 t = ir.VectorExtract(x, y, 64);

    inst.ReplaceUsesWith(ir.VectorEor(ir.VectorEor(t, x), z));
}

void PolyfillSHA1MessageSchedule1(IR::IREmitter& ir, IR::Inst& inst) {
    const IR::U128 x = (IR::U128)inst.GetArg(0);
    const IR::U128 y = (IR::U128)inst.GetArg(1);

    // Shuffle down the whole vector and zero out the top 32 bits
    const IR::U128 shuffled_y = ir.VectorExtract(y, ir.ZeroVector(), 32);
    const IR::U128 t = ir.VectorRotateLeft(32, ir.VectorEor(x, shuffled_y), 1);

    const IR::U32 rotated_low_t = ir.RotateRight(ir.VectorGetElement(32, t, 0), ir.Imm8(31));
    const IR::U32 high_t = ir.VectorGetElement(32, t, 3);

    inst.ReplaceUsesWith(ir.VectorSetElement(32, t, 3, ir.Eor(rotated_low_t, high_t)));
}

void PolyfillSHA256MessageSchedule0(IR::IREmitter& ir, IR::Inst& inst) {
    const IR::U128 x = (IR::U128)inst.GetArg(0);
    const IR::U128 y = (IR::U128)inst.GetArg(1);

    const IR::U128 t = ir.VectorExtract(x, y, 32);

    IR::U128 result = ir.ZeroVector();
    for (size_t i = 0; i < 4; i++) {
        const IR::U32 modified_element = [&] {
            const IR::U32 element = ir.VectorGetElement(32, t, i);
            const IR::U32 tmp1 = ir.RotateRight(element, ir.Imm8(7));
            const IR::U32 tmp2 = ir.RotateRight(element, ir.Imm8(18));
            const IR::U32 tmp3 = ir.LogicalShiftRight(element, ir.Imm8(3));

            return ir.Eor(tmp1, ir.Eor(tmp2, tmp3));
        }();

        result = ir.VectorSetElement(32, result, i, modified_element);
    }
    result = ir.VectorAdd(32, result, x);

    inst.ReplaceUsesWith(result);
}

void PolyfillSHA256MessageSchedule1(IR::IREmitter& ir, IR::Inst& inst) {
    const IR::U128 x = (IR::U128)inst.GetArg(0);
    const IR::U128 y = (IR::U128)inst.GetArg(1);
    const IR::U128 z = (IR::U128)inst.GetArg(2);

    const IR::U128 T0 = ir.VectorExtract(y, z, 32);

    const IR::U128 lower_half = [&] {
        const IR::U128 T = ir.VectorRotateWholeVectorRight(z, 64);
        const IR::U128 tmp1 = ir.VectorRotateRight(32, T, 17);
        const IR::U128 tmp2 = ir.VectorRotateRight(32, T, 19);
        const IR::U128 tmp3 = ir.VectorLogicalShiftRight(32, T, 10);
        const IR::U128 tmp4 = ir.VectorEor(tmp1, ir.VectorEor(tmp2, tmp3));
        const IR::U128 tmp5 = ir.VectorAdd(32, tmp4, ir.VectorAdd(32, x, T0));
        return ir.VectorZeroUpper(tmp5);
    }();

    const IR::U64 upper_half = [&] {
        const IR::U128 tmp1 = ir.VectorRotateRight(32, lower_half, 17);
        const IR::U128 tmp2 = ir.VectorRotateRight(32, lower_half, 19);
        const IR::U128 tmp3 = ir.VectorLogicalShiftRight(32, lower_half, 10);
        const IR::U128 tmp4 = ir.VectorEor(tmp1, ir.VectorEor(tmp2, tmp3));

        // Shuffle the top two 32-bit elements downwards [3, 2, 1, 0] -> [1, 0, 3, 2]
        const IR::U128 shuffled_d = ir.VectorRotateWholeVectorRight(x, 64);
        const IR::U128 shuffled_T0 = ir.VectorRotateWholeVectorRight(T0, 64);

        const IR::U128 tmp5 = ir.VectorAdd(32, tmp4, ir.VectorAdd(32, shuffled_d, shuffled_T0));
        return ir.VectorGetElement(64, tmp5, 0);
    }();

    const IR::U128 result = ir.VectorSetElement(64, lower_half, 1, upper_half);

    inst.ReplaceUsesWith(result);
}

IR::U32 SHAhashSIGMA0(IR::IREmitter& ir, IR::U32 x) {
    const IR::U32 tmp1 = ir.RotateRight(x, ir.Imm8(2));
    const IR::U32 tmp2 = ir.RotateRight(x, ir.Imm8(13));
    const IR::U32 tmp3 = ir.RotateRight(x, ir.Imm8(22));

    return ir.Eor(tmp1, ir.Eor(tmp2, tmp3));
}

IR::U32 SHAhashSIGMA1(IR::IREmitter& ir, IR::U32 x) {
    const IR::U32 tmp1 = ir.RotateRight(x, ir.Imm8(6));
    const IR::U32 tmp2 = ir.RotateRight(x, ir.Imm8(11));
    const IR::U32 tmp3 = ir.RotateRight(x, ir.Imm8(25));

    return ir.Eor(tmp1, ir.Eor(tmp2, tmp3));
}

void PolyfillSHA256Hash(IR::IREmitter& ir, IR::Inst& inst) {
    IR::U128 x = (IR::U128)inst.GetArg(0);
    IR::U128 y = (IR::U128)inst.GetArg(1);
    const IR::U128 w = (IR::U128)inst.GetArg(2);
    const bool part1 = inst.GetArg(3).GetU1();

    for (size_t i = 0; i < 4; i++) {
        const IR::U32 low_x = ir.VectorGetElement(32, x, 0);
        const IR::U32 after_low_x = ir.VectorGetElement(32, x, 1);
        const IR::U32 before_high_x = ir.VectorGetElement(32, x, 2);
        const IR::U32 high_x = ir.VectorGetElement(32, x, 3);

        const IR::U32 low_y = ir.VectorGetElement(32, y, 0);
        const IR::U32 after_low_y = ir.VectorGetElement(32, y, 1);
        const IR::U32 before_high_y = ir.VectorGetElement(32, y, 2);
        const IR::U32 high_y = ir.VectorGetElement(32, y, 3);

        const IR::U32 choice = SHAchoose(ir, low_y, after_low_y, before_high_y);
        const IR::U32 majority = SHAmajority(ir, low_x, after_low_x, before_high_x);

        const IR::U32 t = [&] {
            const IR::U32 w_element = ir.VectorGetElement(32, w, i);
            const IR::U32 sig = SHAhashSIGMA1(ir, low_y);

            return ir.Add(high_y, ir.Add(sig, ir.Add(choice, w_element)));
        }();

        const IR::U32 new_low_x = ir.Add(t, ir.Add(SHAhashSIGMA0(ir, low_x), majority));
        const IR::U32 new_low_y = ir.Add(t, high_x);

        // Shuffle all words left by 1 element: [3, 2, 1, 0] -> [2, 1, 0, 3]
        const IR::U128 shuffled_x = ir.VectorRotateWholeVectorRight(x, 96);
        const IR::U128 shuffled_y = ir.VectorRotateWholeVectorRight(y, 96);

        x = ir.VectorSetElement(32, shuffled_x, 0, new_low_x);
        y = ir.VectorSetElement(32, shuffled_y, 0, new_low_y);
    }

    inst.ReplaceUsesWith(part1 ? x : y);
}

template<size_t esize, bool is_signed>
void PolyfillVectorMultiplyWiden(IR::IREmitter& ir, IR::Inst& inst) {
    IR::U128 n = (IR::U128)inst.GetArg(0);
    IR::U128 m = (IR::U128)inst.GetArg(1);

    const IR::U128 wide_n = is_signed ? ir.VectorSignExtend(esize, n) : ir.VectorZeroExtend(esize, n);
    const IR::U128 wide_m = is_signed ? ir.VectorSignExtend(esize, m) : ir.VectorZeroExtend(esize, m);

    const IR::U128 result = ir.VectorMultiply(esize * 2, wide_n, wide_m);

    inst.ReplaceUsesWith(result);
}

/// The half precision numbers of the lower half as single precision ones, which have each of them exactly. A signaling
/// NaN stays one, for the operation to process: a conversion makes a quiet NaN of it, which ranks lower than others.
IR::U128 WidenHalf(IR::IREmitter& ir, const IR::U128& a, bool fpcr_controlled) {
    const IR::U128 converted = ir.FPVectorFromHalf(32, a, FP::RoundingMode::ToNearest_TieEven, fpcr_controlled);

    const IR::U128 bits = ir.VectorSignExtend(16, a);
    const IR::U128 magnitude = ir.VectorAnd(bits, ir.VectorBroadcast(32, ir.Imm32(0x7fff)));
    const IR::U128 is_nan = ir.VectorGreaterSigned(32, magnitude, ir.VectorBroadcast(32, ir.Imm32(0x7c00)));
    const IR::U128 nan = ir.VectorOr(ir.VectorLogicalShiftLeft(32, bits, 13), ir.VectorBroadcast(32, ir.Imm32(0x7f800000)));

    return ir.VectorOr(ir.VectorAnd(nan, is_nan), ir.VectorAndNot(converted, is_nan));
}

/// Calls fn with each half of the operands in single precision, and puts together the lower halves of what it returns
template<typename Fn, typename... Operands>
IR::U128 PolyfillByHalves(IR::IREmitter& ir, Fn fn, const Operands&... operands) {
    const IR::U128 lower = fn(operands...);
    const IR::U128 upper = fn(ir.VectorRotateWholeVectorRight(operands, 64)...);
    return ir.VectorInterleaveLower(64, lower, upper);
}

/// Only the A64 front end has operations on half precision
FP::RoundingMode GuestRoundingMode(IR::Block& block, bool fpcr_controlled) {
    return fpcr_controlled ? A64::LocationDescriptor{block.Location()}.FPCR().RMode() : FP::RoundingMode::ToNearest_TieEven;
}

using HalfThreeOp = IR::U128 (IR::IREmitter::*)(size_t, const IR::U128&, const IR::U128&, bool);

/// Rounding the result of single precision again does not change it for these: it has more than twice the bits
void PolyfillHalfArithmetic(IR::IREmitter& ir, IR::Inst& inst, HalfThreeOp fn) {
    const bool fpcr_controlled = inst.GetArg(2).GetU1();
    const FP::RoundingMode rounding = GuestRoundingMode(ir.block, fpcr_controlled);
    const auto half = [&](const IR::U128& a, const IR::U128& b) {
        const IR::U128 result = (ir.*fn)(32, WidenHalf(ir, a, fpcr_controlled), WidenHalf(ir, b, fpcr_controlled), fpcr_controlled);
        return ir.FPVectorToHalf(32, result, rounding, fpcr_controlled);
    };

    inst.ReplaceUsesWith(PolyfillByHalves(ir, half, (IR::U128)inst.GetArg(0), (IR::U128)inst.GetArg(1)));
}

void PolyfillHalfComparison(IR::IREmitter& ir, IR::Inst& inst, HalfThreeOp fn) {
    const bool fpcr_controlled = inst.GetArg(2).GetU1();
    const auto half = [&](const IR::U128& a, const IR::U128& b) {
        return ir.VectorNarrow(32, (ir.*fn)(32, WidenHalf(ir, a, fpcr_controlled), WidenHalf(ir, b, fpcr_controlled), fpcr_controlled));
    };

    inst.ReplaceUsesWith(PolyfillByHalves(ir, half, (IR::U128)inst.GetArg(0), (IR::U128)inst.GetArg(1)));
}

void PolyfillHalfSqrt(IR::IREmitter& ir, IR::Inst& inst) {
    const bool fpcr_controlled = inst.GetArg(1).GetU1();
    const FP::RoundingMode rounding = GuestRoundingMode(ir.block, fpcr_controlled);
    const auto half = [&](const IR::U128& a) {
        return ir.FPVectorToHalf(32, ir.FPVectorSqrt(32, WidenHalf(ir, a, fpcr_controlled), fpcr_controlled), rounding, fpcr_controlled);
    };

    inst.ReplaceUsesWith(PolyfillByHalves(ir, half, (IR::U128)inst.GetArg(0)));
}

/// Single precision has each number of 16 bits exactly
template<bool is_signed>
void PolyfillHalfFromFixed(IR::IREmitter& ir, IR::Inst& inst) {
    const size_t fbits = inst.GetArg(1).GetU8();
    const auto rounding = static_cast<FP::RoundingMode>(inst.GetArg(2).GetU8());
    const bool fpcr_controlled = inst.GetArg(3).GetU1();
    const auto half = [&](const IR::U128& a) {
        const IR::U128 single = is_signed ? ir.FPVectorFromSignedFixed(32, ir.VectorSignExtend(16, a), fbits, rounding, fpcr_controlled)
                                          : ir.FPVectorFromUnsignedFixed(32, ir.VectorZeroExtend(16, a), fbits, rounding, fpcr_controlled);
        return ir.FPVectorToHalf(32, single, rounding, fpcr_controlled);
    };

    inst.ReplaceUsesWith(PolyfillByHalves(ir, half, (IR::U128)inst.GetArg(0)));
}

}  // namespace

void PolyfillPass(IR::Block& block, const PolyfillOptions& polyfill) {
    if (polyfill == PolyfillOptions{}) {
        return;
    }

    IR::IREmitter ir{block};

    for (auto& inst : block) {
        ir.SetInsertionPointBefore(&inst);

        switch (inst.GetOpcode()) {
        case IR::Opcode::FPVectorAdd16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorAdd);
            }
            break;
        case IR::Opcode::FPVectorDiv16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorDiv);
            }
            break;
        case IR::Opcode::FPVectorMax16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorMax);
            }
            break;
        case IR::Opcode::FPVectorMaxNumeric16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorMaxNumeric);
            }
            break;
        case IR::Opcode::FPVectorMin16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorMin);
            }
            break;
        case IR::Opcode::FPVectorMinNumeric16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorMinNumeric);
            }
            break;
        case IR::Opcode::FPVectorMul16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorMul);
            }
            break;
        case IR::Opcode::FPVectorMulX16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorMulX);
            }
            break;
        case IR::Opcode::FPVectorSub16:
            if (polyfill.half_precision) {
                PolyfillHalfArithmetic(ir, inst, &IR::IREmitter::FPVectorSub);
            }
            break;
        case IR::Opcode::FPVectorEqual16:
            if (polyfill.half_precision) {
                PolyfillHalfComparison(ir, inst, &IR::IREmitter::FPVectorEqual);
            }
            break;
        case IR::Opcode::FPVectorGreater16:
            if (polyfill.half_precision) {
                PolyfillHalfComparison(ir, inst, &IR::IREmitter::FPVectorGreater);
            }
            break;
        case IR::Opcode::FPVectorGreaterEqual16:
            if (polyfill.half_precision) {
                PolyfillHalfComparison(ir, inst, &IR::IREmitter::FPVectorGreaterEqual);
            }
            break;
        case IR::Opcode::FPVectorSqrt16:
            if (polyfill.half_precision) {
                PolyfillHalfSqrt(ir, inst);
            }
            break;
        case IR::Opcode::FPVectorFromSignedFixed16:
            if (polyfill.half_precision) {
                PolyfillHalfFromFixed<true>(ir, inst);
            }
            break;
        case IR::Opcode::FPVectorFromUnsignedFixed16:
            if (polyfill.half_precision) {
                PolyfillHalfFromFixed<false>(ir, inst);
            }
            break;
        case IR::Opcode::SHA1FixedRotate:
            if (polyfill.sha1) {
                PolyfillSHA1FixedRotate(ir, inst);
            }
            break;
        case IR::Opcode::SHA1HashChoose:
            if (polyfill.sha1) {
                PolyfillSHA1Hash(ir, inst, SHAchoose);
            }
            break;
        case IR::Opcode::SHA1HashMajority:
            if (polyfill.sha1) {
                PolyfillSHA1Hash(ir, inst, SHAmajority);
            }
            break;
        case IR::Opcode::SHA1HashParity:
            if (polyfill.sha1) {
                PolyfillSHA1Hash(ir, inst, SHAparity);
            }
            break;
        case IR::Opcode::SHA1MessageSchedule0:
            if (polyfill.sha1) {
                PolyfillSHA1MessageSchedule0(ir, inst);
            }
            break;
        case IR::Opcode::SHA1MessageSchedule1:
            if (polyfill.sha1) {
                PolyfillSHA1MessageSchedule1(ir, inst);
            }
            break;
        case IR::Opcode::SHA256MessageSchedule0:
            if (polyfill.sha256) {
                PolyfillSHA256MessageSchedule0(ir, inst);
            }
            break;
        case IR::Opcode::SHA256MessageSchedule1:
            if (polyfill.sha256) {
                PolyfillSHA256MessageSchedule1(ir, inst);
            }
            break;
        case IR::Opcode::SHA256Hash:
            if (polyfill.sha256) {
                PolyfillSHA256Hash(ir, inst);
            }
            break;
        case IR::Opcode::VectorMultiplySignedWiden8:
            if (polyfill.vector_multiply_widen) {
                PolyfillVectorMultiplyWiden<8, true>(ir, inst);
            }
            break;
        case IR::Opcode::VectorMultiplySignedWiden16:
            if (polyfill.vector_multiply_widen) {
                PolyfillVectorMultiplyWiden<16, true>(ir, inst);
            }
            break;
        case IR::Opcode::VectorMultiplySignedWiden32:
            if (polyfill.vector_multiply_widen) {
                PolyfillVectorMultiplyWiden<32, true>(ir, inst);
            }
            break;
        case IR::Opcode::VectorMultiplyUnsignedWiden8:
            if (polyfill.vector_multiply_widen) {
                PolyfillVectorMultiplyWiden<8, false>(ir, inst);
            }
            break;
        case IR::Opcode::VectorMultiplyUnsignedWiden16:
            if (polyfill.vector_multiply_widen) {
                PolyfillVectorMultiplyWiden<16, false>(ir, inst);
            }
            break;
        case IR::Opcode::VectorMultiplyUnsignedWiden32:
            if (polyfill.vector_multiply_widen) {
                PolyfillVectorMultiplyWiden<32, false>(ir, inst);
            }
            break;
        default:
            break;
        }
    }
}

}  // namespace Dynarmic::Optimization
