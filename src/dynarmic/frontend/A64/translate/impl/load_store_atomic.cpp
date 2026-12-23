/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

namespace {

enum class Extension {
    Zero,
    Sign,
};

// LD<op> and SWP (ARMv8.1 LSE) of a byte, halfword, word or doubleword: reads the memory, writes operation(data, Rs)
// back and puts data, zero-extended, in Rt, with acquire (A) and release (R) ordering. The operation sees both operands
// extended to the register size as the extension says. The JIT runs one core, so the read and the write of one
// instruction are atomic.
template<typename Operation>
bool AtomicMemoryOperation(TranslatorVisitor& v, Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt, Extension extension, Operation operation) {
    const size_t datasize = 8 << size.ZeroExtend();
    const size_t regsize = datasize == 64 ? 64 : 32;
    const auto load_acctype = A ? IR::AccType::ORDERED : IR::AccType::ATOMIC;
    const auto store_acctype = R ? IR::AccType::ORDERED : IR::AccType::ATOMIC;
    const auto extend = [&](const IR::UAny& value) -> IR::U32U64 {
        return extension == Extension::Sign ? v.SignExtend(value, regsize) : v.ZeroExtend(value, regsize);
    };

    const IR::U64 address = Rn == Reg::SP ? IR::U64{v.SP(64)} : IR::U64{v.X(64, Rn)};
    const IR::UAny value = v.X(datasize, Rs);
    const IR::UAny data = v.Mem(address, datasize / 8, load_acctype);
    const IR::U32U64 result = operation(extend(data), extend(value));
    v.Mem(address, datasize / 8, store_acctype, datasize == regsize ? IR::UAny{result} : v.ir.LeastSignificant(datasize, result));
    v.X(regsize, Rt, v.ZeroExtend(data, regsize));
    return true;
}

}  // namespace

bool TranslatorVisitor::LDADD(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Zero, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.Add(data, value);
    });
}

bool TranslatorVisitor::LDCLR(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Zero, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.AndNot(data, value);
    });
}

bool TranslatorVisitor::LDEOR(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Zero, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.Eor(data, value);
    });
}

bool TranslatorVisitor::LDSET(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Zero, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.Or(data, value);
    });
}

bool TranslatorVisitor::LDSMAX(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Sign, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.MaxSigned(data, value);
    });
}

bool TranslatorVisitor::LDSMIN(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Sign, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.MinSigned(data, value);
    });
}

bool TranslatorVisitor::LDUMAX(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Zero, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.MaxUnsigned(data, value);
    });
}

bool TranslatorVisitor::LDUMIN(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Zero, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.MinUnsigned(data, value);
    });
}

bool TranslatorVisitor::SWP(Imm<2> size, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, size, A, R, Rs, Rn, Rt, Extension::Zero, [](const IR::U32U64&, const IR::U32U64& value) {
        return value;
    });
}

}  // namespace Dynarmic::A64
