/* This file is part of the dynarmic project.
 * Copyright (c) 2021 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/bit/bit_field.hpp>

#include "dynarmic/frontend/A32/translate/impl/a32_translate_impl.h"

namespace Dynarmic::A32 {
static bool ITBlockCheck(const A32::IREmitter& ir) {
    return ir.current_location.IT().IsInITBlock() && !ir.current_location.IT().IsLastInITBlock();
}

static bool TableBranch(TranslatorVisitor& v, Reg n, Reg m, bool half) {
    if (m == Reg::PC) {
        return v.UnpredictableInstruction();
    }
    if (ITBlockCheck(v.ir)) {
        return v.UnpredictableInstruction();
    }

    const auto reg_m = v.ir.GetRegister(m);
    const auto reg_n = v.ir.GetRegister(n);

    IR::U32 halfwords;
    if (half) {
        const auto data = v.ir.ReadMemory16(v.ir.Add(reg_n, v.ir.LogicalShiftLeft(reg_m, v.ir.Imm8(1))), IR::AccType::NORMAL);
        halfwords = v.ir.ZeroExtendToWord(data);
    } else {
        halfwords = v.ir.ZeroExtendToWord(v.ir.ReadMemory8(v.ir.Add(reg_n, reg_m), IR::AccType::NORMAL));
    }

    const auto current_pc = v.ir.Imm32(v.ir.PC());
    const auto branch_value = v.ir.Add(current_pc, v.ir.Add(halfwords, halfwords));

    v.ir.UpdateUpperLocationDescriptor();
    v.ir.BranchWritePC(branch_value);
    v.ir.SetTerm(IR::Term::FastDispatchHint{});
    return false;
}

static bool LoadDualImmediate(TranslatorVisitor& v, bool P, bool U, bool W, Reg n, Reg t, Reg t2, Imm<8> imm8) {
    if (W && (n == t || n == t2)) {
        return v.UnpredictableInstruction();
    }
    if (t == Reg::PC || t2 == Reg::PC || t == t2) {
        return v.UnpredictableInstruction();
    }

    const u32 imm = imm8.ZeroExtend() << 2;
    const IR::U32 reg_n = v.ir.GetRegister(n);
    const IR::U32 offset_address = U ? v.ir.Add(reg_n, v.ir.Imm32(imm))
                                     : v.ir.Sub(reg_n, v.ir.Imm32(imm));
    const IR::U32 address = P ? offset_address : reg_n;

    // A word at a time, as unicorn loads them: a fault at the second leaves Rt loaded
    v.ir.SetRegister(t, v.ir.ReadMemory32(address, IR::AccType::ATOMIC));
    v.ir.SetRegister(t2, v.ir.ReadMemory32(v.ir.Add(address, v.ir.Imm32(4)), IR::AccType::ATOMIC));

    if (W) {
        v.ir.SetRegister(n, offset_address);
    }
    return true;
}

static bool LoadDualLiteral(TranslatorVisitor& v, bool U, bool W, Reg t, Reg t2, Imm<8> imm8) {
    if (t == Reg::PC || t2 == Reg::PC || t == t2) {
        return v.UnpredictableInstruction();
    }
    if (W) {
        return v.UnpredictableInstruction();
    }

    const auto imm = imm8.ZeroExtend() << 2;
    const auto address = U ? v.ir.Add(v.ir.Imm32(v.ir.AlignPC(4)), v.ir.Imm32(imm))
                           : v.ir.Sub(v.ir.Imm32(v.ir.AlignPC(4)), v.ir.Imm32(imm));

    // A word at a time, as unicorn loads them: a fault at the second leaves Rt loaded
    v.ir.SetRegister(t, v.ir.ReadMemory32(address, IR::AccType::ATOMIC));
    v.ir.SetRegister(t2, v.ir.ReadMemory32(v.ir.Add(address, v.ir.Imm32(4)), IR::AccType::ATOMIC));

    return true;
}

static bool StoreDual(TranslatorVisitor& v, bool P, bool U, bool W, Reg n, Reg t, Reg t2, Imm<8> imm8) {
    if (W && (n == t || n == t2)) {
        return v.UnpredictableInstruction();
    }
    if (n == Reg::PC || t == Reg::PC || t2 == Reg::PC) {
        return v.UnpredictableInstruction();
    }

    const u32 imm = imm8.ZeroExtend() << 2;
    const IR::U32 reg_n = v.ir.GetRegister(n);
    const IR::U32 reg_t = v.ir.GetRegister(t);
    const IR::U32 reg_t2 = v.ir.GetRegister(t2);

    const IR::U32 offset_address = U ? v.ir.Add(reg_n, v.ir.Imm32(imm))
                                     : v.ir.Sub(reg_n, v.ir.Imm32(imm));
    const IR::U32 address = P ? offset_address : reg_n;

    // A word at a time, as unicorn stores them
    v.ir.WriteMemory32(address, reg_t, IR::AccType::ATOMIC);
    v.ir.WriteMemory32(v.ir.Add(address, v.ir.Imm32(4)), reg_t2, IR::AccType::ATOMIC);

    if (W) {
        v.ir.SetRegister(n, offset_address);
    }
    return true;
}

template<size_t bitsize>
static IR::U32 ReadExclusive(TranslatorVisitor& v, const IR::U32& address, IR::AccType acctype) {
    if constexpr (bitsize == 8) {
        return v.ir.ZeroExtendToWord(v.ir.ExclusiveReadMemory8(address, acctype));
    } else if constexpr (bitsize == 16) {
        return v.ir.ZeroExtendToWord(v.ir.ExclusiveReadMemory16(address, acctype));
    } else {
        return v.ir.ExclusiveReadMemory32(address, acctype);
    }
}

template<size_t bitsize>
static bool LoadExclusive(TranslatorVisitor& v, Reg n, Reg t, u32 offset, IR::AccType acctype) {
    if (t == Reg::PC || n == Reg::PC) {
        return v.UnpredictableInstruction();
    }

    const auto address = v.ir.Add(v.ir.GetRegister(n), v.ir.Imm32(offset));
    v.ir.SetRegister(t, ReadExclusive<bitsize>(v, address, acctype));
    return true;
}

static bool LoadExclusiveDual(TranslatorVisitor& v, Reg n, Reg t, Reg t2, IR::AccType acctype) {
    if (t == Reg::PC || t2 == Reg::PC || t == t2 || n == Reg::PC) {
        return v.UnpredictableInstruction();
    }

    const auto address = v.ir.GetRegister(n);
    const auto [lo, hi] = v.ir.ExclusiveReadMemory64(address, acctype);

    // DO NOT SWAP hi AND lo IN BIG ENDIAN MODE, THIS IS CORRECT BEHAVIOUR
    v.ir.SetRegister(t, lo);
    v.ir.SetRegister(t2, hi);
    return true;
}

template<size_t bitsize>
static bool StoreExclusive(TranslatorVisitor& v, Reg n, Reg t, Reg d, u32 offset, IR::AccType acctype) {
    if (d == Reg::PC || t == Reg::PC || n == Reg::PC) {
        return v.UnpredictableInstruction();
    }
    if (d == n || d == t) {
        return v.UnpredictableInstruction();
    }

    const auto address = v.ir.Add(v.ir.GetRegister(n), v.ir.Imm32(offset));
    const auto value = v.ir.GetRegister(t);
    IR::U32 passed;
    if constexpr (bitsize == 8) {
        passed = v.ir.ExclusiveWriteMemory8(address, v.ir.LeastSignificantByte(value), acctype);
    } else if constexpr (bitsize == 16) {
        passed = v.ir.ExclusiveWriteMemory16(address, v.ir.LeastSignificantHalf(value), acctype);
    } else {
        passed = v.ir.ExclusiveWriteMemory32(address, value, acctype);
    }
    v.ir.SetRegister(d, passed);
    return true;
}

static bool StoreExclusiveDual(TranslatorVisitor& v, Reg n, Reg t, Reg t2, Reg d, IR::AccType acctype) {
    if (d == Reg::PC || t == Reg::PC || t2 == Reg::PC || n == Reg::PC) {
        return v.UnpredictableInstruction();
    }
    if (d == n || d == t || d == t2) {
        return v.UnpredictableInstruction();
    }

    const auto address = v.ir.GetRegister(n);
    const auto value_lo = v.ir.GetRegister(t);
    const auto value_hi = v.ir.GetRegister(t2);
    v.ir.SetRegister(d, v.ir.ExclusiveWriteMemory64(address, value_lo, value_hi, acctype));
    return true;
}

bool TranslatorVisitor::thumb32_LDA(Reg n, Reg t) {
    if (t == Reg::PC || n == Reg::PC) {
        return UnpredictableInstruction();
    }

    const auto address = ir.GetRegister(n);
    ir.SetRegister(t, ir.ReadMemory32(address, IR::AccType::ORDERED));
    return true;
}

bool TranslatorVisitor::thumb32_LDAB(Reg n, Reg t) {
    if (t == Reg::PC || n == Reg::PC) {
        return UnpredictableInstruction();
    }

    const auto address = ir.GetRegister(n);
    ir.SetRegister(t, ir.ZeroExtendToWord(ir.ReadMemory8(address, IR::AccType::ORDERED)));
    return true;
}

bool TranslatorVisitor::thumb32_LDAH(Reg n, Reg t) {
    if (t == Reg::PC || n == Reg::PC) {
        return UnpredictableInstruction();
    }

    const auto address = ir.GetRegister(n);
    ir.SetRegister(t, ir.ZeroExtendToWord(ir.ReadMemory16(address, IR::AccType::ORDERED)));
    return true;
}

bool TranslatorVisitor::thumb32_LDAEX(Reg n, Reg t) {
    return LoadExclusive<32>(*this, n, t, 0, IR::AccType::ORDERED);
}

bool TranslatorVisitor::thumb32_LDAEXB(Reg n, Reg t) {
    return LoadExclusive<8>(*this, n, t, 0, IR::AccType::ORDERED);
}

bool TranslatorVisitor::thumb32_LDAEXD(Reg n, Reg t, Reg t2) {
    return LoadExclusiveDual(*this, n, t, t2, IR::AccType::ORDERED);
}

bool TranslatorVisitor::thumb32_LDAEXH(Reg n, Reg t) {
    return LoadExclusive<16>(*this, n, t, 0, IR::AccType::ORDERED);
}

bool TranslatorVisitor::thumb32_LDRD_imm_1(bool U, Reg n, Reg t, Reg t2, Imm<8> imm8) {
    return LoadDualImmediate(*this, false, U, true, n, t, t2, imm8);
}

bool TranslatorVisitor::thumb32_LDRD_imm_2(bool U, bool W, Reg n, Reg t, Reg t2, Imm<8> imm8) {
    return LoadDualImmediate(*this, true, U, W, n, t, t2, imm8);
}

bool TranslatorVisitor::thumb32_LDRD_lit_1(bool U, Reg t, Reg t2, Imm<8> imm8) {
    return LoadDualLiteral(*this, U, true, t, t2, imm8);
}

bool TranslatorVisitor::thumb32_LDRD_lit_2(bool U, bool W, Reg t, Reg t2, Imm<8> imm8) {
    return LoadDualLiteral(*this, U, W, t, t2, imm8);
}

bool TranslatorVisitor::thumb32_STRD_imm_1(bool U, Reg n, Reg t, Reg t2, Imm<8> imm8) {
    return StoreDual(*this, false, U, true, n, t, t2, imm8);
}

bool TranslatorVisitor::thumb32_STRD_imm_2(bool U, bool W, Reg n, Reg t, Reg t2, Imm<8> imm8) {
    return StoreDual(*this, true, U, W, n, t, t2, imm8);
}

bool TranslatorVisitor::thumb32_LDREX(Reg n, Reg t, Imm<8> imm8) {
    return LoadExclusive<32>(*this, n, t, imm8.ZeroExtend() << 2, IR::AccType::ATOMIC);
}

bool TranslatorVisitor::thumb32_LDREXB(Reg n, Reg t) {
    return LoadExclusive<8>(*this, n, t, 0, IR::AccType::ATOMIC);
}

bool TranslatorVisitor::thumb32_LDREXD(Reg n, Reg t, Reg t2) {
    return LoadExclusiveDual(*this, n, t, t2, IR::AccType::ATOMIC);
}

bool TranslatorVisitor::thumb32_LDREXH(Reg n, Reg t) {
    return LoadExclusive<16>(*this, n, t, 0, IR::AccType::ATOMIC);
}

bool TranslatorVisitor::thumb32_STL(Reg n, Reg t) {
    if (t == Reg::PC || n == Reg::PC) {
        return UnpredictableInstruction();
    }

    const auto address = ir.GetRegister(n);
    ir.WriteMemory32(address, ir.GetRegister(t), IR::AccType::ORDERED);
    return true;
}

bool TranslatorVisitor::thumb32_STLB(Reg n, Reg t) {
    if (t == Reg::PC || n == Reg::PC) {
        return UnpredictableInstruction();
    }

    const auto address = ir.GetRegister(n);
    ir.WriteMemory8(address, ir.LeastSignificantByte(ir.GetRegister(t)), IR::AccType::ORDERED);
    return true;
}

bool TranslatorVisitor::thumb32_STLH(Reg n, Reg t) {
    if (t == Reg::PC || n == Reg::PC) {
        return UnpredictableInstruction();
    }

    const auto address = ir.GetRegister(n);
    ir.WriteMemory16(address, ir.LeastSignificantHalf(ir.GetRegister(t)), IR::AccType::ORDERED);
    return true;
}

bool TranslatorVisitor::thumb32_STLEX(Reg n, Reg t, Reg d) {
    return StoreExclusive<32>(*this, n, t, d, 0, IR::AccType::ORDERED);
}

bool TranslatorVisitor::thumb32_STLEXB(Reg n, Reg t, Reg d) {
    return StoreExclusive<8>(*this, n, t, d, 0, IR::AccType::ORDERED);
}

bool TranslatorVisitor::thumb32_STLEXD(Reg n, Reg t, Reg t2, Reg d) {
    return StoreExclusiveDual(*this, n, t, t2, d, IR::AccType::ORDERED);
}

bool TranslatorVisitor::thumb32_STLEXH(Reg n, Reg t, Reg d) {
    return StoreExclusive<16>(*this, n, t, d, 0, IR::AccType::ORDERED);
}

bool TranslatorVisitor::thumb32_STREX(Reg n, Reg t, Reg d, Imm<8> imm8) {
    return StoreExclusive<32>(*this, n, t, d, imm8.ZeroExtend() << 2, IR::AccType::ATOMIC);
}

bool TranslatorVisitor::thumb32_STREXB(Reg n, Reg t, Reg d) {
    return StoreExclusive<8>(*this, n, t, d, 0, IR::AccType::ATOMIC);
}

bool TranslatorVisitor::thumb32_STREXD(Reg n, Reg t, Reg t2, Reg d) {
    return StoreExclusiveDual(*this, n, t, t2, d, IR::AccType::ATOMIC);
}

bool TranslatorVisitor::thumb32_STREXH(Reg n, Reg t, Reg d) {
    return StoreExclusive<16>(*this, n, t, d, 0, IR::AccType::ATOMIC);
}

bool TranslatorVisitor::thumb32_TBB(Reg n, Reg m) {
    return TableBranch(*this, n, m, false);
}

bool TranslatorVisitor::thumb32_TBH(Reg n, Reg m) {
    return TableBranch(*this, n, m, true);
}

}  // namespace Dynarmic::A32
