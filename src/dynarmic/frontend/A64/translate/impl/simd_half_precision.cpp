/* This file is part of the dynarmic project.
 * Copyright (c) 2026 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/fp/rounding_mode.h"
#include "dynarmic/frontend/A64/translate/impl/impl.h"

// The Advanced SIMD instructions on half precision numbers of ARMv8.2: scalars (_1) and vectors (_3, or _1 where there is
// no scalar). They are all operations on whole vectors: see TranslatorVisitor::V_repeated.

namespace Dynarmic::A64 {
namespace {
constexpr size_t esize = 16;

using ThreeOpFn = IR::U128 (IR::IREmitter::*)(size_t, const IR::U128&, const IR::U128&, bool);
using ConvertFn = IR::U128 (IR::IREmitter::*)(size_t, const IR::U128&, size_t, FP::RoundingMode, bool);

size_t VectorSize(bool Q) {
    return Q ? 128 : 64;
}

bool ThreeOp(TranslatorVisitor& v, size_t datasize, Vec Vm, Vec Vn, Vec Vd, ThreeOpFn fn) {
    v.V_first(datasize, Vd, (v.ir.*fn)(esize, v.V_repeated(datasize, Vn), v.V_repeated(datasize, Vm), true));
    return true;
}

bool AbsoluteCompare(TranslatorVisitor& v, size_t datasize, Vec Vm, Vec Vn, Vec Vd, ThreeOpFn fn) {
    const IR::U128 operand1 = v.ir.FPVectorAbs(esize, v.V_repeated(datasize, Vn));
    const IR::U128 operand2 = v.ir.FPVectorAbs(esize, v.V_repeated(datasize, Vm));
    v.V_first(datasize, Vd, (v.ir.*fn)(esize, operand1, operand2, true));
    return true;
}

bool AbsoluteDifference(TranslatorVisitor& v, size_t datasize, Vec Vm, Vec Vn, Vec Vd) {
    v.V_first(datasize, Vd, v.ir.FPVectorAbs(esize, v.ir.FPVectorSub(esize, v.V_repeated(datasize, Vn), v.V_repeated(datasize, Vm))));
    return true;
}

/// Compares with zero, or zero with the operand
bool CompareZero(TranslatorVisitor& v, size_t datasize, Vec Vn, Vec Vd, ThreeOpFn fn, bool zero_first = false) {
    const IR::U128 operand = v.V_repeated(datasize, Vn);
    const IR::U128 zero = v.ir.ZeroVector();
    v.V_first(datasize, Vd, zero_first ? (v.ir.*fn)(esize, zero, operand, true) : (v.ir.*fn)(esize, operand, zero, true));
    return true;
}

bool Convert(TranslatorVisitor& v, size_t datasize, Vec Vn, Vec Vd, ConvertFn fn, FP::RoundingMode rounding_mode, size_t fbits = 0) {
    v.V_first(datasize, Vd, (v.ir.*fn)(esize, v.V_repeated(datasize, Vn), fbits, rounding_mode, true));
    return true;
}

bool RoundToIntegral(TranslatorVisitor& v, bool Q, Vec Vn, Vec Vd, FP::RoundingMode rounding_mode, bool exact) {
    const size_t datasize = VectorSize(Q);
    v.V_first(datasize, Vd, v.ir.FPVectorRoundInt(esize, v.V_repeated(datasize, Vn), rounding_mode, exact));
    return true;
}

IR::U128 Pairwise(TranslatorVisitor& v, const IR::U128& operand1, const IR::U128& operand2, ThreeOpFn fn) {
    const IR::U128 even = v.ir.VectorDeinterleaveEven(esize, operand1, operand2);
    const IR::U128 odd = v.ir.VectorDeinterleaveOdd(esize, operand1, operand2);
    return (v.ir.*fn)(esize, even, odd, true);
}

bool PairwiseVector(TranslatorVisitor& v, bool Q, Vec Vm, Vec Vn, Vec Vd, ThreeOpFn fn) {
    if (Q) {
        v.V_first(128, Vd, Pairwise(v, v.V_repeated(128, Vn), v.V_repeated(128, Vm), fn));
    } else {
        const IR::U128 operands = v.ir.VectorInterleaveLower(64, v.ir.GetQ(Vn), v.ir.GetQ(Vm));
        v.V_first(64, Vd, Pairwise(v, operands, operands, fn));
    }
    return true;
}

bool PairwiseScalar(TranslatorVisitor& v, Vec Vn, Vec Vd, ThreeOpFn fn) {
    const IR::U128 operand = v.V_repeated(32, Vn);
    v.V_first(16, Vd, Pairwise(v, operand, operand, fn));
    return true;
}

bool AcrossLanes(TranslatorVisitor& v, bool Q, Vec Vn, Vec Vd, ThreeOpFn fn) {
    IR::U128 operand = v.V_repeated(VectorSize(Q), Vn);
    for (size_t elements = Q ? 8 : 4; elements > 1; elements /= 2) {
        operand = Pairwise(v, operand, operand, fn);
    }
    v.V_first(16, Vd, operand);
    return true;
}

IR::U128 Element(TranslatorVisitor& v, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H) {
    return v.ir.VectorBroadcastElement(esize, v.ir.GetQ(Vmlo.ZeroExtend<Vec>()), concatenate(H, L, M).ZeroExtend());
}

bool ByElement(TranslatorVisitor& v, size_t datasize, const IR::U128& element, Vec Vn, Vec Vd, ThreeOpFn fn) {
    v.V_first(datasize, Vd, (v.ir.*fn)(esize, v.V_repeated(datasize, Vn), element, true));
    return true;
}

bool MultiplyAdd(TranslatorVisitor& v, size_t datasize, const IR::U128& operand2, Vec Vn, Vec Vd, bool subtract) {
    const IR::U128 operand1 = v.V_repeated(datasize, Vn);
    const IR::U128 addend = v.V_repeated(datasize, Vd);
    v.V_first(datasize, Vd, v.ir.FPVectorMulAdd(esize, addend, subtract ? v.ir.FPVectorNeg(esize, operand1) : operand1, operand2));
    return true;
}

/// Adds the products of the numbers of one half of the operands to single precision numbers
/// @param operand2 has the numbers of that half, which it repeats
bool MultiplyAddLong(TranslatorVisitor& v, bool Q, size_t part, const IR::U128& operand2, Vec Vn, Vec Vd, bool subtract) {
    const size_t datasize = VectorSize(Q);
    const auto single = [&](const IR::U128& operand) {
        // Exact, but it makes signaling NaNs quiet, which come before the quiet ones of the other operands. This keeps them signaling.
        const IR::U128 converted = v.ir.FPVectorFromHalf(32, operand, FP::RoundingMode::ToNearest_TieEven);
        const auto word = [&](u32 value) { return v.ir.VectorBroadcast(32, v.ir.Imm32(value)); };
        const IR::U128 is_nan = v.ir.VectorGreaterSigned(32, v.ir.VectorAnd(converted, word(0x7fffffff)), word(0x7f800000));
        const IR::U128 is_quiet = v.ir.VectorLogicalShiftLeft(32, v.ir.VectorZeroExtend(16, operand), 13);
        return v.ir.VectorAndNot(converted, v.ir.VectorAnd(v.ir.VectorAndNot(is_nan, is_quiet), word(0x00400000)));
    };
    const IR::U128 operand1 = single(v.ir.VectorBroadcastElement(datasize / 2, v.ir.GetQ(Vn), part));
    v.V_first(datasize, Vd, v.ir.FPVectorMulAdd(32, v.V_repeated(datasize, Vd), subtract ? v.ir.FPVectorNeg(32, operand1) : operand1, single(operand2)));
    return true;
}

bool MultiplyAddLongVector(TranslatorVisitor& v, bool Q, bool sz, size_t part, Vec Vm, Vec Vn, Vec Vd, bool subtract) {
    if (sz) {
        return v.ReservedValue();
    }
    return MultiplyAddLong(v, Q, part, v.ir.VectorBroadcastElement(VectorSize(Q) / 2, v.ir.GetQ(Vm), part), Vn, Vd, subtract);
}

bool MultiplyAddLongElement(TranslatorVisitor& v, bool Q, bool sz, size_t part, const IR::U128& element, Vec Vn, Vec Vd, bool subtract) {
    if (sz) {
        return v.ReservedValue();
    }
    return MultiplyAddLong(v, Q, part, element, Vn, Vd, subtract);
}
}  // Anonymous namespace

/// Between a half precision number and a fixed point one: the scalar and vector instructions of the shifts by immediate have immh = 0b001x
/// for these
bool TranslatorVisitor::ConvertHalfFixed(size_t datasize, size_t fbits, Vec Vn, Vec Vd, bool is_signed, bool to_fixed) {
    if (to_fixed) {
        return Convert(*this, datasize, Vn, Vd, is_signed ? &IR::IREmitter::FPVectorToSignedFixed : &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::TowardsZero, fbits);
    }
    return Convert(*this, datasize, Vn, Vd, is_signed ? &IR::IREmitter::FPVectorFromSignedFixed : &IR::IREmitter::FPVectorFromUnsignedFixed, ir.current_location->FPCR().RMode(), fbits);
}

bool TranslatorVisitor::FADD_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorAdd);
}

bool TranslatorVisitor::FSUB_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorSub);
}

bool TranslatorVisitor::FMUL_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorMul);
}

bool TranslatorVisitor::FDIV_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorDiv);
}

bool TranslatorVisitor::FMAX_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorMax);
}

bool TranslatorVisitor::FMAXNM_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorMaxNumeric);
}

bool TranslatorVisitor::FMIN_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorMin);
}

bool TranslatorVisitor::FMINNM_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorMinNumeric);
}

bool TranslatorVisitor::FMULX_vec_1(Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, 16, Vm, Vn, Vd, &IR::IREmitter::FPVectorMulX);
}

bool TranslatorVisitor::FMULX_vec_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorMulX);
}

bool TranslatorVisitor::FRECPS_1(Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, 16, Vm, Vn, Vd, &IR::IREmitter::FPVectorRecipStepFused);
}

bool TranslatorVisitor::FRECPS_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorRecipStepFused);
}

bool TranslatorVisitor::FRSQRTS_1(Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, 16, Vm, Vn, Vd, &IR::IREmitter::FPVectorRSqrtStepFused);
}

bool TranslatorVisitor::FRSQRTS_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorRSqrtStepFused);
}

bool TranslatorVisitor::FCMEQ_reg_1(Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, 16, Vm, Vn, Vd, &IR::IREmitter::FPVectorEqual);
}

bool TranslatorVisitor::FCMEQ_reg_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorEqual);
}

bool TranslatorVisitor::FCMGE_reg_1(Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, 16, Vm, Vn, Vd, &IR::IREmitter::FPVectorGreaterEqual);
}

bool TranslatorVisitor::FCMGE_reg_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorGreaterEqual);
}

bool TranslatorVisitor::FCMGT_reg_1(Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, 16, Vm, Vn, Vd, &IR::IREmitter::FPVectorGreater);
}

bool TranslatorVisitor::FCMGT_reg_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeOp(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorGreater);
}

bool TranslatorVisitor::FACGE_1(Vec Vm, Vec Vn, Vec Vd) {
    return AbsoluteCompare(*this, 16, Vm, Vn, Vd, &IR::IREmitter::FPVectorGreaterEqual);
}

bool TranslatorVisitor::FACGE_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return AbsoluteCompare(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorGreaterEqual);
}

bool TranslatorVisitor::FACGT_1(Vec Vm, Vec Vn, Vec Vd) {
    return AbsoluteCompare(*this, 16, Vm, Vn, Vd, &IR::IREmitter::FPVectorGreater);
}

bool TranslatorVisitor::FACGT_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return AbsoluteCompare(*this, VectorSize(Q), Vm, Vn, Vd, &IR::IREmitter::FPVectorGreater);
}

bool TranslatorVisitor::FABD_1(Vec Vm, Vec Vn, Vec Vd) {
    return AbsoluteDifference(*this, 16, Vm, Vn, Vd);
}

bool TranslatorVisitor::FABD_3(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return AbsoluteDifference(*this, VectorSize(Q), Vm, Vn, Vd);
}

bool TranslatorVisitor::FMLA_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return MultiplyAdd(*this, VectorSize(Q), V_repeated(VectorSize(Q), Vm), Vn, Vd, false);
}

bool TranslatorVisitor::FMLS_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return MultiplyAdd(*this, VectorSize(Q), V_repeated(VectorSize(Q), Vm), Vn, Vd, true);
}

bool TranslatorVisitor::FCMEQ_zero_1(Vec Vn, Vec Vd) {
    return CompareZero(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorEqual);
}

bool TranslatorVisitor::FCMEQ_zero_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorEqual);
}

bool TranslatorVisitor::FCMGE_zero_1(Vec Vn, Vec Vd) {
    return CompareZero(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorGreaterEqual);
}

bool TranslatorVisitor::FCMGE_zero_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorGreaterEqual);
}

bool TranslatorVisitor::FCMGT_zero_1(Vec Vn, Vec Vd) {
    return CompareZero(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorGreater);
}

bool TranslatorVisitor::FCMGT_zero_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorGreater);
}

bool TranslatorVisitor::FCMLE_1(Vec Vn, Vec Vd) {
    return CompareZero(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorGreaterEqual, true);
}

bool TranslatorVisitor::FCMLE_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorGreaterEqual, true);
}

bool TranslatorVisitor::FCMLT_1(Vec Vn, Vec Vd) {
    return CompareZero(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorGreater, true);
}

bool TranslatorVisitor::FCMLT_3(bool Q, Vec Vn, Vec Vd) {
    return CompareZero(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorGreater, true);
}

bool TranslatorVisitor::FCVTNS_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::ToNearest_TieEven);
}

bool TranslatorVisitor::FCVTNS_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::ToNearest_TieEven);
}

bool TranslatorVisitor::FCVTNU_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::ToNearest_TieEven);
}

bool TranslatorVisitor::FCVTNU_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::ToNearest_TieEven);
}

bool TranslatorVisitor::FCVTPS_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::TowardsPlusInfinity);
}

bool TranslatorVisitor::FCVTPS_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::TowardsPlusInfinity);
}

bool TranslatorVisitor::FCVTPU_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::TowardsPlusInfinity);
}

bool TranslatorVisitor::FCVTPU_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::TowardsPlusInfinity);
}

bool TranslatorVisitor::FCVTMS_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::TowardsMinusInfinity);
}

bool TranslatorVisitor::FCVTMS_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::TowardsMinusInfinity);
}

bool TranslatorVisitor::FCVTMU_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::TowardsMinusInfinity);
}

bool TranslatorVisitor::FCVTMU_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::TowardsMinusInfinity);
}

bool TranslatorVisitor::FCVTZS_int_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FCVTZS_int_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FCVTZU_int_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FCVTZU_int_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::TowardsZero);
}

bool TranslatorVisitor::FCVTAS_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::ToNearest_TieAwayFromZero);
}

bool TranslatorVisitor::FCVTAS_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToSignedFixed, FP::RoundingMode::ToNearest_TieAwayFromZero);
}

bool TranslatorVisitor::FCVTAU_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::ToNearest_TieAwayFromZero);
}

bool TranslatorVisitor::FCVTAU_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorToUnsignedFixed, FP::RoundingMode::ToNearest_TieAwayFromZero);
}

bool TranslatorVisitor::SCVTF_int_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorFromSignedFixed, ir.current_location->FPCR().RMode());
}

bool TranslatorVisitor::SCVTF_int_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorFromSignedFixed, ir.current_location->FPCR().RMode());
}

bool TranslatorVisitor::UCVTF_int_1(Vec Vn, Vec Vd) {
    return Convert(*this, 16, Vn, Vd, &IR::IREmitter::FPVectorFromUnsignedFixed, ir.current_location->FPCR().RMode());
}

bool TranslatorVisitor::UCVTF_int_3(bool Q, Vec Vn, Vec Vd) {
    return Convert(*this, VectorSize(Q), Vn, Vd, &IR::IREmitter::FPVectorFromUnsignedFixed, ir.current_location->FPCR().RMode());
}

bool TranslatorVisitor::FRINTN_1(bool Q, Vec Vn, Vec Vd) {
    return RoundToIntegral(*this, Q, Vn, Vd, FP::RoundingMode::ToNearest_TieEven, false);
}

bool TranslatorVisitor::FRINTP_1(bool Q, Vec Vn, Vec Vd) {
    return RoundToIntegral(*this, Q, Vn, Vd, FP::RoundingMode::TowardsPlusInfinity, false);
}

bool TranslatorVisitor::FRINTM_1(bool Q, Vec Vn, Vec Vd) {
    return RoundToIntegral(*this, Q, Vn, Vd, FP::RoundingMode::TowardsMinusInfinity, false);
}

bool TranslatorVisitor::FRINTZ_1(bool Q, Vec Vn, Vec Vd) {
    return RoundToIntegral(*this, Q, Vn, Vd, FP::RoundingMode::TowardsZero, false);
}

bool TranslatorVisitor::FRINTA_1(bool Q, Vec Vn, Vec Vd) {
    return RoundToIntegral(*this, Q, Vn, Vd, FP::RoundingMode::ToNearest_TieAwayFromZero, false);
}

bool TranslatorVisitor::FRINTX_1(bool Q, Vec Vn, Vec Vd) {
    return RoundToIntegral(*this, Q, Vn, Vd, ir.current_location->FPCR().RMode(), true);
}

bool TranslatorVisitor::FRINTI_1(bool Q, Vec Vn, Vec Vd) {
    return RoundToIntegral(*this, Q, Vn, Vd, ir.current_location->FPCR().RMode(), false);
}

bool TranslatorVisitor::FABS_1(bool Q, Vec Vn, Vec Vd) {
    V_first(VectorSize(Q), Vd, ir.FPVectorAbs(esize, V_repeated(VectorSize(Q), Vn)));
    return true;
}

bool TranslatorVisitor::FNEG_1(bool Q, Vec Vn, Vec Vd) {
    V_first(VectorSize(Q), Vd, ir.FPVectorNeg(esize, V_repeated(VectorSize(Q), Vn)));
    return true;
}

bool TranslatorVisitor::FSQRT_1(bool Q, Vec Vn, Vec Vd) {
    V_first(VectorSize(Q), Vd, ir.FPVectorSqrt(esize, V_repeated(VectorSize(Q), Vn)));
    return true;
}

bool TranslatorVisitor::FRECPE_1(Vec Vn, Vec Vd) {
    V_first(16, Vd, ir.FPVectorRecipEstimate(esize, V_repeated(16, Vn)));
    return true;
}

bool TranslatorVisitor::FRECPE_3(bool Q, Vec Vn, Vec Vd) {
    V_first(VectorSize(Q), Vd, ir.FPVectorRecipEstimate(esize, V_repeated(VectorSize(Q), Vn)));
    return true;
}

bool TranslatorVisitor::FRSQRTE_1(Vec Vn, Vec Vd) {
    V_first(16, Vd, ir.FPVectorRSqrtEstimate(esize, V_repeated(16, Vn)));
    return true;
}

bool TranslatorVisitor::FRSQRTE_3(bool Q, Vec Vn, Vec Vd) {
    V_first(VectorSize(Q), Vd, ir.FPVectorRSqrtEstimate(esize, V_repeated(VectorSize(Q), Vn)));
    return true;
}

bool TranslatorVisitor::FADDP_pair_1(Vec Vn, Vec Vd) {
    return PairwiseScalar(*this, Vn, Vd, &IR::IREmitter::FPVectorAdd);
}

bool TranslatorVisitor::FADDP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return PairwiseVector(*this, Q, Vm, Vn, Vd, &IR::IREmitter::FPVectorAdd);
}

bool TranslatorVisitor::FMAXP_pair_1(Vec Vn, Vec Vd) {
    return PairwiseScalar(*this, Vn, Vd, &IR::IREmitter::FPVectorMax);
}

bool TranslatorVisitor::FMAXP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return PairwiseVector(*this, Q, Vm, Vn, Vd, &IR::IREmitter::FPVectorMax);
}

bool TranslatorVisitor::FMAXNMP_pair_1(Vec Vn, Vec Vd) {
    return PairwiseScalar(*this, Vn, Vd, &IR::IREmitter::FPVectorMaxNumeric);
}

bool TranslatorVisitor::FMAXNMP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return PairwiseVector(*this, Q, Vm, Vn, Vd, &IR::IREmitter::FPVectorMaxNumeric);
}

bool TranslatorVisitor::FMINP_pair_1(Vec Vn, Vec Vd) {
    return PairwiseScalar(*this, Vn, Vd, &IR::IREmitter::FPVectorMin);
}

bool TranslatorVisitor::FMINP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return PairwiseVector(*this, Q, Vm, Vn, Vd, &IR::IREmitter::FPVectorMin);
}

bool TranslatorVisitor::FMINNMP_pair_1(Vec Vn, Vec Vd) {
    return PairwiseScalar(*this, Vn, Vd, &IR::IREmitter::FPVectorMinNumeric);
}

bool TranslatorVisitor::FMINNMP_vec_1(bool Q, Vec Vm, Vec Vn, Vec Vd) {
    return PairwiseVector(*this, Q, Vm, Vn, Vd, &IR::IREmitter::FPVectorMinNumeric);
}

bool TranslatorVisitor::FMAXV_1(bool Q, Vec Vn, Vec Vd) {
    return AcrossLanes(*this, Q, Vn, Vd, &IR::IREmitter::FPVectorMax);
}

bool TranslatorVisitor::FMAXNMV_1(bool Q, Vec Vn, Vec Vd) {
    return AcrossLanes(*this, Q, Vn, Vd, &IR::IREmitter::FPVectorMaxNumeric);
}

bool TranslatorVisitor::FMINV_1(bool Q, Vec Vn, Vec Vd) {
    return AcrossLanes(*this, Q, Vn, Vd, &IR::IREmitter::FPVectorMin);
}

bool TranslatorVisitor::FMINNMV_1(bool Q, Vec Vn, Vec Vd) {
    return AcrossLanes(*this, Q, Vn, Vd, &IR::IREmitter::FPVectorMinNumeric);
}

bool TranslatorVisitor::FMUL_elt_1(Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ByElement(*this, 16, Element(*this, L, M, Vmlo, H), Vn, Vd, &IR::IREmitter::FPVectorMul);
}

bool TranslatorVisitor::FMUL_elt_3(bool Q, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ByElement(*this, VectorSize(Q), Element(*this, L, M, Vmlo, H), Vn, Vd, &IR::IREmitter::FPVectorMul);
}

bool TranslatorVisitor::FMULX_elt_1(Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ByElement(*this, 16, Element(*this, L, M, Vmlo, H), Vn, Vd, &IR::IREmitter::FPVectorMulX);
}

bool TranslatorVisitor::FMULX_elt_3(bool Q, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ByElement(*this, VectorSize(Q), Element(*this, L, M, Vmlo, H), Vn, Vd, &IR::IREmitter::FPVectorMulX);
}

bool TranslatorVisitor::FMLA_elt_1(Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyAdd(*this, 16, Element(*this, L, M, Vmlo, H), Vn, Vd, false);
}

bool TranslatorVisitor::FMLA_elt_3(bool Q, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyAdd(*this, VectorSize(Q), Element(*this, L, M, Vmlo, H), Vn, Vd, false);
}

bool TranslatorVisitor::FMLS_elt_1(Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyAdd(*this, 16, Element(*this, L, M, Vmlo, H), Vn, Vd, true);
}

bool TranslatorVisitor::FMLS_elt_3(bool Q, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyAdd(*this, VectorSize(Q), Element(*this, L, M, Vmlo, H), Vn, Vd, true);
}

bool TranslatorVisitor::FMLAL_vec_1(bool Q, bool sz, Vec Vm, Vec Vn, Vec Vd) {
    return MultiplyAddLongVector(*this, Q, sz, 0, Vm, Vn, Vd, false);
}

bool TranslatorVisitor::FMLAL_vec_2(bool Q, bool sz, Vec Vm, Vec Vn, Vec Vd) {
    return MultiplyAddLongVector(*this, Q, sz, 1, Vm, Vn, Vd, false);
}

bool TranslatorVisitor::FMLSL_vec_1(bool Q, bool sz, Vec Vm, Vec Vn, Vec Vd) {
    return MultiplyAddLongVector(*this, Q, sz, 0, Vm, Vn, Vd, true);
}

bool TranslatorVisitor::FMLSL_vec_2(bool Q, bool sz, Vec Vm, Vec Vn, Vec Vd) {
    return MultiplyAddLongVector(*this, Q, sz, 1, Vm, Vn, Vd, true);
}

bool TranslatorVisitor::FMLAL_elt_1(bool Q, bool sz, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyAddLongElement(*this, Q, sz, 0, Element(*this, L, M, Vmlo, H), Vn, Vd, false);
}

bool TranslatorVisitor::FMLAL_elt_2(bool Q, bool sz, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyAddLongElement(*this, Q, sz, 1, Element(*this, L, M, Vmlo, H), Vn, Vd, false);
}

bool TranslatorVisitor::FMLSL_elt_1(bool Q, bool sz, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyAddLongElement(*this, Q, sz, 0, Element(*this, L, M, Vmlo, H), Vn, Vd, true);
}

bool TranslatorVisitor::FMLSL_elt_2(bool Q, bool sz, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return MultiplyAddLongElement(*this, Q, sz, 1, Element(*this, L, M, Vmlo, H), Vn, Vd, true);
}

}  // namespace Dynarmic::A64
