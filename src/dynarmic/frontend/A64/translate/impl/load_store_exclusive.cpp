/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <optional>

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

static bool ExclusiveSharedDecodeAndOperation(TranslatorVisitor& v, bool pair, size_t size, bool L, bool o0, std::optional<Reg> Rs, std::optional<Reg> Rt2, Reg Rn, Reg Rt) {
    // Shared Decode

    const auto acctype = o0 ? IR::AccType::ORDERED : IR::AccType::ATOMIC;
    const auto memop = L ? IR::MemOp::LOAD : IR::MemOp::STORE;
    const size_t elsize = 8 << size;
    const size_t regsize = elsize == 64 ? 64 : 32;
    const size_t datasize = pair ? elsize * 2 : elsize;

    // Operation

    const size_t dbytes = datasize / 8;

    if (memop == IR::MemOp::LOAD && pair && Rt == *Rt2) {
        return v.UnpredictableInstruction();
    } else if (memop == IR::MemOp::STORE && (*Rs == Rt || (pair && *Rs == *Rt2))) {
        if (!v.options.define_unpredictable_behaviour) {
            return v.UnpredictableInstruction();
        }
        // UNPREDICTABLE: The Constraint_NONE case is executed.
    } else if (memop == IR::MemOp::STORE && *Rs == Rn && Rn != Reg::R31) {
        return v.UnpredictableInstruction();
    }

    IR::U64 address;
    if (Rn == Reg::SP) {
        // TODO: Check SP Alignment
        address = v.SP(64);
    } else {
        address = v.X(64, Rn);
    }

    switch (memop) {
    case IR::MemOp::STORE: {
        IR::UAnyU128 data;
        if (pair && elsize == 64) {
            data = v.ir.Pack2x64To1x128(v.X(64, Rt), v.X(64, *Rt2));
        } else if (pair && elsize == 32) {
            data = v.ir.Pack2x32To1x64(v.X(32, Rt), v.X(32, *Rt2));
        } else {
            data = v.X(elsize, Rt);
        }
        const IR::U32 status = v.ExclusiveMem(address, dbytes, acctype, data);
        v.X(32, *Rs, status);
        break;
    }
    case IR::MemOp::LOAD: {
        const IR::UAnyU128 data = v.ExclusiveMem(address, dbytes, acctype);
        if (pair && elsize == 64) {
            v.X(64, Rt, v.ir.VectorGetElement(64, data, 0));
            v.X(64, *Rt2, v.ir.VectorGetElement(64, data, 1));
        } else if (pair && elsize == 32) {
            v.X(32, Rt, v.ir.LeastSignificantWord(data));
            v.X(32, *Rt2, v.ir.MostSignificantWord(data).result);
        } else {
            v.X(regsize, Rt, v.ZeroExtend(data, regsize));
        }
        break;
    }
    default:
        UNREACHABLE();
    }

    return true;
}

bool TranslatorVisitor::STXR(Imm<2> sz, Reg Rs, Reg Rn, Reg Rt) {
    const bool pair = false;
    const size_t size = sz.ZeroExtend<size_t>();
    const bool L = 0;
    const bool o0 = 0;
    return ExclusiveSharedDecodeAndOperation(*this, pair, size, L, o0, Rs, {}, Rn, Rt);
}

bool TranslatorVisitor::STLXR(Imm<2> sz, Reg Rs, Reg Rn, Reg Rt) {
    const bool pair = false;
    const size_t size = sz.ZeroExtend<size_t>();
    const bool L = 0;
    const bool o0 = 1;
    return ExclusiveSharedDecodeAndOperation(*this, pair, size, L, o0, Rs, {}, Rn, Rt);
}

bool TranslatorVisitor::STXP(Imm<1> sz, Reg Rs, Reg Rt2, Reg Rn, Reg Rt) {
    const bool pair = true;
    const size_t size = concatenate(Imm<1>{1}, sz).ZeroExtend<size_t>();
    const bool L = 0;
    const bool o0 = 0;
    return ExclusiveSharedDecodeAndOperation(*this, pair, size, L, o0, Rs, Rt2, Rn, Rt);
}

bool TranslatorVisitor::STLXP(Imm<1> sz, Reg Rs, Reg Rt2, Reg Rn, Reg Rt) {
    const bool pair = true;
    const size_t size = concatenate(Imm<1>{1}, sz).ZeroExtend<size_t>();
    const bool L = 0;
    const bool o0 = 1;
    return ExclusiveSharedDecodeAndOperation(*this, pair, size, L, o0, Rs, Rt2, Rn, Rt);
}

bool TranslatorVisitor::LDXR(Imm<2> sz, Reg Rn, Reg Rt) {
    const bool pair = false;
    const size_t size = sz.ZeroExtend<size_t>();
    const bool L = 1;
    const bool o0 = 0;
    return ExclusiveSharedDecodeAndOperation(*this, pair, size, L, o0, {}, {}, Rn, Rt);
}

bool TranslatorVisitor::LDAXR(Imm<2> sz, Reg Rn, Reg Rt) {
    const bool pair = false;
    const size_t size = sz.ZeroExtend<size_t>();
    const bool L = 1;
    const bool o0 = 1;
    return ExclusiveSharedDecodeAndOperation(*this, pair, size, L, o0, {}, {}, Rn, Rt);
}

bool TranslatorVisitor::LDXP(Imm<1> sz, Reg Rt2, Reg Rn, Reg Rt) {
    const bool pair = true;
    const size_t size = concatenate(Imm<1>{1}, sz).ZeroExtend<size_t>();
    const bool L = 1;
    const bool o0 = 0;
    return ExclusiveSharedDecodeAndOperation(*this, pair, size, L, o0, {}, Rt2, Rn, Rt);
}

bool TranslatorVisitor::LDAXP(Imm<1> sz, Reg Rt2, Reg Rn, Reg Rt) {
    const bool pair = true;
    const size_t size = concatenate(Imm<1>{1}, sz).ZeroExtend<size_t>();
    const bool L = 1;
    const bool o0 = 1;
    return ExclusiveSharedDecodeAndOperation(*this, pair, size, L, o0, {}, Rt2, Rn, Rt);
}

static bool OrderedSharedDecodeAndOperation(TranslatorVisitor& v, size_t size, bool L, bool o0, Reg Rn, Reg Rt) {
    // Shared Decode

    const auto acctype = !o0 ? IR::AccType::LIMITEDORDERED : IR::AccType::ORDERED;
    const auto memop = L ? IR::MemOp::LOAD : IR::MemOp::STORE;
    const size_t elsize = 8 << size;
    const size_t regsize = elsize == 64 ? 64 : 32;
    const size_t datasize = elsize;

    // Operation

    const size_t dbytes = datasize / 8;

    IR::U64 address;
    if (Rn == Reg::SP) {
        // TODO: Check SP Alignment
        address = v.SP(64);
    } else {
        address = v.X(64, Rn);
    }

    switch (memop) {
    case IR::MemOp::STORE: {
        const IR::UAny data = v.X(datasize, Rt);
        v.Mem(address, dbytes, acctype, data);
        break;
    }
    case IR::MemOp::LOAD: {
        const IR::UAny data = v.Mem(address, dbytes, acctype);
        v.X(regsize, Rt, v.ZeroExtend(data, regsize));
        break;
    }
    default:
        UNREACHABLE();
    }

    return true;
}

bool TranslatorVisitor::STLLR(Imm<2> sz, Reg Rn, Reg Rt) {
    const size_t size = sz.ZeroExtend<size_t>();
    const bool L = 0;
    const bool o0 = 0;
    return OrderedSharedDecodeAndOperation(*this, size, L, o0, Rn, Rt);
}

bool TranslatorVisitor::STLR(Imm<2> sz, Reg Rn, Reg Rt) {
    const size_t size = sz.ZeroExtend<size_t>();
    const bool L = 0;
    const bool o0 = 1;
    return OrderedSharedDecodeAndOperation(*this, size, L, o0, Rn, Rt);
}

bool TranslatorVisitor::LDLAR(Imm<2> sz, Reg Rn, Reg Rt) {
    const size_t size = sz.ZeroExtend<size_t>();
    const bool L = 1;
    const bool o0 = 0;
    return OrderedSharedDecodeAndOperation(*this, size, L, o0, Rn, Rt);
}

bool TranslatorVisitor::LDAR(Imm<2> sz, Reg Rn, Reg Rt) {
    const size_t size = sz.ZeroExtend<size_t>();
    const bool L = 1;
    const bool o0 = 1;
    return OrderedSharedDecodeAndOperation(*this, size, L, o0, Rn, Rt);
}

// LDAPR, LDAPRB and LDAPRH (ARMv8.3 LRCPC) are load-acquires with weaker ordering than LDAR: LDAR's ordering is one
// that the architecture allows them.

bool TranslatorVisitor::LDAPRB(Reg Rn, Reg Rt) {
    const bool L = 1;
    const bool o0 = 1;
    return OrderedSharedDecodeAndOperation(*this, 0b00, L, o0, Rn, Rt);
}

bool TranslatorVisitor::LDAPRH(Reg Rn, Reg Rt) {
    const bool L = 1;
    const bool o0 = 1;
    return OrderedSharedDecodeAndOperation(*this, 0b01, L, o0, Rn, Rt);
}

bool TranslatorVisitor::LDAPR(Imm<1> sz, Reg Rn, Reg Rt) {
    const size_t size = concatenate(Imm<1>{1}, sz).ZeroExtend<size_t>();
    const bool L = 1;
    const bool o0 = 1;
    return OrderedSharedDecodeAndOperation(*this, size, L, o0, Rn, Rt);
}

// STLUR{B,H,}, LDAPUR{B,H,} and LDAPURS{B,H,W} (ARMv8.4 LRCPC2): STLR and LDAPR with an offset, the loads sign-extending
// to 64 bits (opc 0b10) or to 32 (opc 0b11) as well
bool TranslatorVisitor::STLUR_LDAPUR(Imm<2> size, Imm<2> opc, Imm<9> imm9, Reg Rn, Reg Rt) {
    const size_t datasize = 8 << size.ZeroExtend();
    const auto acctype = IR::AccType::ORDERED;
    const bool is_signed = opc.Bit<1>();
    const size_t regsize = is_signed ? (opc.Bit<0>() ? 32 : 64) : (datasize == 64 ? 64 : 32);
    if (is_signed && datasize >= regsize) {
        return UnallocatedEncoding();
    }

    const IR::U64 base = Rn == Reg::SP ? IR::U64{SP(64)} : IR::U64{X(64, Rn)};
    const IR::U64 address = ir.Add(base, ir.Imm64(imm9.SignExtend<u64>()));

    if (opc == 0b00) {
        Mem(address, datasize / 8, acctype, X(datasize, Rt));
        return true;
    }
    const IR::UAny data = Mem(address, datasize / 8, acctype);
    X(regsize, Rt, is_signed ? SignExtend(data, regsize) : ZeroExtend(data, regsize));
    return true;
}

// The compare and swap instructions (ARMv8.1 LSE). The JIT runs one core, so the reads and the writes of one instruction
// are atomic. The write happens when the compare fails too, with the value read: memory keeps its contents, and the
// architecture treats a compare and swap as a load and a store for permissions and watchpoints either way.
namespace {

// All ones when the difference is zero, zero when not: the top bit of d | -d is set when d is not zero
IR::U32U64 EqualMask(TranslatorVisitor& v, size_t bitsize, const IR::U32U64& difference) {
    const IR::U32U64 not_equal = v.ir.LogicalShiftRight(v.ir.Or(difference, v.ir.Sub(v.I(bitsize, 0), difference)), v.ir.Imm8(static_cast<u8>(bitsize - 1)));
    return v.ir.Sub(not_equal, v.I(bitsize, 1));
}

IR::U32U64 Select(TranslatorVisitor& v, const IR::U32U64& mask, const IR::U32U64& if_set, const IR::U32U64& if_clear) {
    return v.ir.Or(v.ir.And(if_set, mask), v.ir.AndNot(if_clear, mask));
}

// CAS{,A,AL,L}{B,H,}: Rs gets the data, zero-extended
bool CompareAndSwap(TranslatorVisitor& v, size_t datasize, bool L, Reg Rs, bool o0, Reg Rn, Reg Rt) {
    const size_t regsize = datasize == 64 ? 64 : 32;
    const auto load_acctype = L ? IR::AccType::ORDERED : IR::AccType::ATOMIC;
    const auto store_acctype = o0 ? IR::AccType::ORDERED : IR::AccType::ATOMIC;

    const IR::U64 address = Rn == Reg::SP ? IR::U64{v.SP(64)} : IR::U64{v.X(64, Rn)};
    const IR::U32U64 compare = v.ZeroExtend(v.X(datasize, Rs), regsize);
    const IR::U32U64 new_value = v.ZeroExtend(v.X(datasize, Rt), regsize);
    const IR::U32U64 data = v.ZeroExtend(v.Mem(address, datasize / 8, load_acctype), regsize);

    const IR::U32U64 stored = Select(v, EqualMask(v, regsize, v.ir.Eor(data, compare)), new_value, data);
    v.Mem(address, datasize / 8, store_acctype, datasize == regsize ? IR::UAny{stored} : v.ir.LeastSignificant(datasize, stored));
    v.X(regsize, Rs, data);
    return true;
}

}  // namespace

bool TranslatorVisitor::CASB(bool L, Reg Rs, bool o0, Reg Rn, Reg Rt) {
    return CompareAndSwap(*this, 8, L, Rs, o0, Rn, Rt);
}

bool TranslatorVisitor::CASH(bool L, Reg Rs, bool o0, Reg Rn, Reg Rt) {
    return CompareAndSwap(*this, 16, L, Rs, o0, Rn, Rt);
}

bool TranslatorVisitor::CAS(bool sz, bool L, Reg Rs, bool o0, Reg Rn, Reg Rt) {
    return CompareAndSwap(*this, sz ? 64 : 32, L, Rs, o0, Rn, Rt);
}

// CASP{,A,AL,L}: the pair Rs, Rs+1 compares with the memory, Rs at the lower address, and gets it; Rt, Rt+1 is stored
bool TranslatorVisitor::CASP(bool sz, bool L, Reg Rs, bool o0, Reg Rn, Reg Rt) {
    if (static_cast<size_t>(Rs) % 2 == 1 || static_cast<size_t>(Rt) % 2 == 1) {
        return UnallocatedEncoding();
    }

    const auto load_acctype = L ? IR::AccType::ORDERED : IR::AccType::ATOMIC;
    const auto store_acctype = o0 ? IR::AccType::ORDERED : IR::AccType::ATOMIC;
    const IR::U64 address = Rn == Reg::SP ? IR::U64{SP(64)} : IR::U64{X(64, Rn)};

    if (!sz) { // The two words are one doubleword in memory
        const auto pack = [&](Reg low) {
            return ir.Or(ir.ZeroExtendToLong(X(32, low)), ir.LogicalShiftLeft(ir.ZeroExtendToLong(X(32, low + 1)), ir.Imm8(32)));
        };
        const IR::U64 compare = pack(Rs);
        const IR::U64 new_value = pack(Rt);
        const IR::U64 data = Mem(address, 8, load_acctype);

        Mem(address, 8, store_acctype, Select(*this, EqualMask(*this, 64, ir.Eor(data, compare)), new_value, data));
        X(32, Rs, ir.LeastSignificantWord(data));
        X(32, Rs + 1, ir.LeastSignificantWord(ir.LogicalShiftRight(data, ir.Imm8(32))));
        return true;
    }

    const IR::U64 high_address = ir.Add(address, ir.Imm64(8));
    const IR::U64 data_low = Mem(address, 8, load_acctype);
    const IR::U64 data_high = Mem(high_address, 8, load_acctype);
    const IR::U32U64 equal = EqualMask(*this, 64, ir.Or(ir.Eor(data_low, X(64, Rs)), ir.Eor(data_high, X(64, Rs + 1))));

    Mem(address, 8, store_acctype, Select(*this, equal, X(64, Rt), data_low));
    Mem(high_address, 8, store_acctype, Select(*this, equal, X(64, Rt + 1), data_high));
    X(64, Rs, data_low);
    X(64, Rs + 1, data_high);
    return true;
}

}  // namespace Dynarmic::A64
