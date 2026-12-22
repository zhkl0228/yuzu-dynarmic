/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

// LD<op> and SWP (ARMv8.1 LSE): reads the memory, writes operation(data, Rs) back and puts data in Rt, with acquire (A)
// and release (R) ordering. The JIT runs one core, so the read and the write of one instruction are atomic.
template<typename Operation>
static bool AtomicMemoryOperation(TranslatorVisitor& v, size_t datasize, bool A, bool R, Reg Rs, Reg Rn, Reg Rt, Operation operation) {
    const size_t regsize = datasize == 64 ? 64 : 32;
    const auto load_acctype = A ? IR::AccType::ORDERED : IR::AccType::ATOMIC;
    const auto store_acctype = R ? IR::AccType::ORDERED : IR::AccType::ATOMIC;

    const IR::U64 address = Rn == Reg::SP ? IR::U64{v.SP(64)} : IR::U64{v.X(64, Rn)};
    const IR::U32U64 value = v.ZeroExtend(v.X(datasize, Rs), regsize);
    const IR::U32U64 data = v.ZeroExtend(v.Mem(address, datasize / 8, load_acctype), regsize);
    const IR::U32U64 result = operation(data, value);
    v.Mem(address, datasize / 8, store_acctype, datasize == regsize ? IR::UAny{result} : v.ir.LeastSignificant(datasize, result));
    v.X(regsize, Rt, data);
    return true;
}

bool TranslatorVisitor::LDCLRH(bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, 16, A, R, Rs, Rn, Rt, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.AndNot(data, value);
    });
}

bool TranslatorVisitor::LDSETH(bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, 16, A, R, Rs, Rn, Rt, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.Or(data, value);
    });
}

bool TranslatorVisitor::LDSET(bool sz, bool A, bool R, Reg Rs, Reg Rn, Reg Rt) {
    return AtomicMemoryOperation(*this, sz ? 64 : 32, A, R, Rs, Rn, Rt, [this](const IR::U32U64& data, const IR::U32U64& value) {
        return ir.Or(data, value);
    });
}

}  // namespace Dynarmic::A64
