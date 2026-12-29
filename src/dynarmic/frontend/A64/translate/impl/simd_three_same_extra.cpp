/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <utility>

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {
namespace {

using ExtensionFunction = IR::U32 (IREmitter::*)(const IR::UAny&);

bool DotProduct(TranslatorVisitor& v, bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd, ExtensionFunction extension) {
    if (size != 0b10) {
        return v.ReservedValue();
    }

    const size_t esize = 8 << size.ZeroExtend();
    const size_t datasize = Q ? 128 : 64;
    const size_t elements = datasize / esize;

    const IR::U128 operand1 = v.V(datasize, Vn);
    const IR::U128 operand2 = v.V(datasize, Vm);
    IR::U128 result = v.V(datasize, Vd);

    for (size_t i = 0; i < elements; i++) {
        IR::U32 res_element = v.ir.Imm32(0);

        for (size_t j = 0; j < 4; j++) {
            const IR::U32 elem1 = (v.ir.*extension)(v.ir.VectorGetElement(8, operand1, 4 * i + j));
            const IR::U32 elem2 = (v.ir.*extension)(v.ir.VectorGetElement(8, operand2, 4 * i + j));

            res_element = v.ir.Add(res_element, v.ir.Mul(elem1, elem2));
        }

        res_element = v.ir.Add(v.ir.VectorGetElement(32, result, i), res_element);
        result = v.ir.VectorSetElement(32, result, i, res_element);
    }

    v.V(datasize, Vd, result);
    return true;
}

/// The product of the elements, doubled, added to those of addend or subtracted: the upper half, rounded and saturated once.
/// Works on the lower halves of the operands.
IR::U128 RoundingDoublingMultiplyAccumulate(TranslatorVisitor& v, size_t esize, const IR::U128& addend, const IR::U128& operand1, const IR::U128& operand2, bool subtract) {
    // All of it divided by two, for the sum to fit in twice the size
    const u64 round = u64(1) << (esize - 2);
    const IR::U128 rounding = v.ir.VectorBroadcast(2 * esize, v.ir.LeastSignificant(2 * esize, v.ir.Imm64(round)));
    const IR::U128 accumulator = v.ir.VectorAdd(2 * esize, v.ir.VectorLogicalShiftLeft(2 * esize, v.ir.VectorSignExtend(esize, addend), static_cast<u8>(esize - 1)), rounding);
    const IR::U128 product = v.ir.VectorMultiplySignedWiden(esize, operand1, operand2);
    const IR::U128 sum = subtract ? v.ir.VectorSub(2 * esize, accumulator, product) : v.ir.VectorAdd(2 * esize, accumulator, product);
    return v.ir.VectorSignedSaturatedNarrowToSigned(2 * esize, v.ir.VectorArithmeticShiftRight(2 * esize, sum, static_cast<u8>(esize - 1)));
}

bool RoundingMultiplyAccumulateScalar(TranslatorVisitor& v, size_t esize, const IR::UAny& operand2, Vec Vn, Vec Vd, bool subtract) {
    const auto operand = [&](Vec vec) { return v.ir.ZeroExtendToQuad(v.ir.VectorGetElement(esize, v.V(128, vec), 0)); };
    v.V(128, Vd, RoundingDoublingMultiplyAccumulate(v, esize, operand(Vd), operand(Vn), v.ir.ZeroExtendToQuad(operand2), subtract));
    return true;
}

bool RoundingMultiplyAccumulateVector(TranslatorVisitor& v, bool Q, size_t esize, const IR::U128& operand2, Vec Vn, Vec Vd, bool subtract) {
    const auto half = [&](size_t part) {
        const IR::U128 part2 = v.ir.ZeroExtendToQuad(v.ir.VectorGetElement(64, operand2, part));
        return RoundingDoublingMultiplyAccumulate(v, esize, v.Vpart(64, Vd, part), v.Vpart(64, Vn, part), part2, subtract);
    };
    v.V(128, Vd, Q ? v.ir.VectorInterleaveLower(64, half(0), half(1)) : half(0));
    return true;
}

/// The vector and the element that the instructions by element take
std::pair<Vec, size_t> Element(Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H) {
    if (size == 0b01) {
        return {Vmlo.ZeroExtend<Vec>(), concatenate(H, L, M).ZeroExtend()};
    }
    return {concatenate(M, Vmlo).ZeroExtend<Vec>(), concatenate(H, L).ZeroExtend()};
}

bool ThreeSameScalar(TranslatorVisitor& v, Imm<2> size, Vec Vm, Vec Vn, Vec Vd, bool subtract) {
    if (size == 0b00 || size == 0b11) {
        return v.ReservedValue();
    }

    const size_t esize = 8 << size.ZeroExtend();
    return RoundingMultiplyAccumulateScalar(v, esize, v.ir.VectorGetElement(esize, v.V(128, Vm), 0), Vn, Vd, subtract);
}

bool ThreeSameVector(TranslatorVisitor& v, bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd, bool subtract) {
    if (size == 0b00 || size == 0b11) {
        return v.ReservedValue();
    }

    return RoundingMultiplyAccumulateVector(v, Q, 8 << size.ZeroExtend(), v.V(128, Vm), Vn, Vd, subtract);
}

bool ByElementScalar(TranslatorVisitor& v, Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd, bool subtract) {
    if (size == 0b00 || size == 0b11) {
        return v.ReservedValue();
    }

    const size_t esize = 8 << size.ZeroExtend();
    const auto [Vm, index] = Element(size, L, M, Vmlo, H);
    return RoundingMultiplyAccumulateScalar(v, esize, v.ir.VectorGetElement(esize, v.V(128, Vm), index), Vn, Vd, subtract);
}

bool ByElementVector(TranslatorVisitor& v, bool Q, Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd, bool subtract) {
    if (size == 0b00 || size == 0b11) {
        return v.ReservedValue();
    }

    const size_t esize = 8 << size.ZeroExtend();
    const auto [Vm, index] = Element(size, L, M, Vmlo, H);
    return RoundingMultiplyAccumulateVector(v, Q, esize, v.ir.VectorBroadcastElement(esize, v.V(128, Vm), index), Vn, Vd, subtract);
}

/// Negates the real parts, which are the even elements, and the imaginary parts
IR::U128 NegateParts(TranslatorVisitor& v, size_t esize, const IR::U128& operand, bool real, bool imaginary) {
    const u64 sign = u64(1) << (esize - 1);
    const auto pair = [&](size_t first) {
        u64 mask = 0;
        for (size_t bit = 0; bit < 64; bit += esize) {
            mask |= (((first + bit) / esize) % 2 == 0 ? real : imaginary) ? sign << bit : 0;
        }
        return v.ir.Imm64(mask);
    };
    return v.ir.VectorEor(operand, v.ir.Pack2x64To1x128(pair(0), pair(64)));
}

/// The imaginary part of each number first
IR::U128 SwapParts(TranslatorVisitor& v, size_t esize, const IR::U128& operand) {
    return v.ir.VectorTranspose(esize, v.ir.VectorTranspose(esize, operand, operand, true), v.ir.VectorTranspose(esize, operand, operand, false), false);
}

/// One part of the first operand with both of the second one, which is turned by 0, 90, 180 or 270 degrees.
/// The lower halves of 64 bits are repeated, see V_repeated, and so has to be operand2.
bool ComplexMultiplyAdd(TranslatorVisitor& v, size_t esize, size_t datasize, const IR::U128& operand2, Imm<2> rot, Vec Vn, Vec Vd) {
    const bool imaginary = rot.Bit<0>();
    const IR::U128 operand1 = v.V_repeated(datasize, Vn);
    const IR::U128 part = v.ir.VectorTranspose(esize, operand1, operand1, imaginary);
    const IR::U128 turned = NegateParts(v, esize, imaginary ? SwapParts(v, esize, operand2) : operand2, rot == 0b01 || rot == 0b10, rot.Bit<1>());
    v.V_first(datasize, Vd, v.ir.FPVectorMulAdd(esize, v.V_repeated(datasize, Vd), part, turned));
    return true;
}

}  // Anonymous namespace

bool TranslatorVisitor::SDOT_vec(bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return DotProduct(*this, Q, size, Vm, Vn, Vd, &IREmitter::SignExtendToWord);
}

bool TranslatorVisitor::UDOT_vec(bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return DotProduct(*this, Q, size, Vm, Vn, Vd, &IREmitter::ZeroExtendToWord);
}

bool TranslatorVisitor::SQRDMLAH_vec_1(Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeSameScalar(*this, size, Vm, Vn, Vd, false);
}

bool TranslatorVisitor::SQRDMLAH_vec_2(bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeSameVector(*this, Q, size, Vm, Vn, Vd, false);
}

bool TranslatorVisitor::SQRDMLSH_vec_1(Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeSameScalar(*this, size, Vm, Vn, Vd, true);
}

bool TranslatorVisitor::SQRDMLSH_vec_2(bool Q, Imm<2> size, Vec Vm, Vec Vn, Vec Vd) {
    return ThreeSameVector(*this, Q, size, Vm, Vn, Vd, true);
}

bool TranslatorVisitor::SQRDMLAH_elt_1(Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ByElementScalar(*this, size, L, M, Vmlo, H, Vn, Vd, false);
}

bool TranslatorVisitor::SQRDMLAH_elt_2(bool Q, Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ByElementVector(*this, Q, size, L, M, Vmlo, H, Vn, Vd, false);
}

bool TranslatorVisitor::SQRDMLSH_elt_1(Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ByElementScalar(*this, size, L, M, Vmlo, H, Vn, Vd, true);
}

bool TranslatorVisitor::SQRDMLSH_elt_2(bool Q, Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<1> H, Vec Vn, Vec Vd) {
    return ByElementVector(*this, Q, size, L, M, Vmlo, H, Vn, Vd, true);
}

bool TranslatorVisitor::FCMLA_vec(bool Q, Imm<2> size, Vec Vm, Imm<2> rot, Vec Vn, Vec Vd) {
    if (size == 0b00 || (!Q && size == 0b11)) {
        return ReservedValue();
    }

    const size_t datasize = Q ? 128 : 64;
    return ComplexMultiplyAdd(*this, 8U << size.ZeroExtend(), datasize, V_repeated(datasize, Vm), rot, Vn, Vd);
}

bool TranslatorVisitor::FCMLA_elt(bool Q, Imm<2> size, Imm<1> L, Imm<1> M, Imm<4> Vmlo, Imm<2> rot, Imm<1> H, Vec Vn, Vec Vd) {
    if (size == 0b00 || size == 0b11) {
        return ReservedValue();
    }

    if (size == 0b01 && H == 1 && !Q) {
        return ReservedValue();
    }

    if (size == 0b10 && (L == 1 || !Q)) {
        return ReservedValue();
    }

    const size_t esize = 8U << size.ZeroExtend();
    const size_t index = size == 0b01 ? concatenate(H, L).ZeroExtend() : H.ZeroExtend();
    const Vec Vm = concatenate(M, Vmlo).ZeroExtend<Vec>();
    return ComplexMultiplyAdd(*this, esize, Q ? 128 : 64, ir.VectorBroadcastElement(2 * esize, V(128, Vm), index), rot, Vn, Vd);
}

bool TranslatorVisitor::FCADD_vec(bool Q, Imm<2> size, Vec Vm, Imm<1> rot, Vec Vn, Vec Vd) {
    if (size == 0b00 || (!Q && size == 0b11)) {
        return ReservedValue();
    }

    const size_t esize = 8U << size.ZeroExtend();
    const size_t datasize = Q ? 128 : 64;
    const IR::U128 turned = NegateParts(*this, esize, SwapParts(*this, esize, V_repeated(datasize, Vm)), rot == 0, rot == 1);
    V_first(datasize, Vd, ir.FPVectorAdd(esize, V_repeated(datasize, Vn), turned));
    return true;
}

}  // namespace Dynarmic::A64
