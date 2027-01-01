/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/emit_arm64_memory.h"

#include <optional>
#include <utility>

#include <mcl/bit_cast.hpp>
#include <boost/container/static_vector.hpp>
#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/frontend/A32/a32_types.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

namespace {

bool IsOrdered(IR::AccType acctype) {
    return acctype == IR::AccType::ORDERED || acctype == IR::AccType::ORDEREDRW || acctype == IR::AccType::LIMITEDORDERED;
}

LinkTarget ReadMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::ReadMemory8;
    case 16:
        return LinkTarget::ReadMemory16;
    case 32:
        return LinkTarget::ReadMemory32;
    case 64:
        return LinkTarget::ReadMemory64;
    case 128:
        return LinkTarget::ReadMemory128;
    }
    UNREACHABLE();
}

LinkTarget WriteMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::WriteMemory8;
    case 16:
        return LinkTarget::WriteMemory16;
    case 32:
        return LinkTarget::WriteMemory32;
    case 64:
        return LinkTarget::WriteMemory64;
    case 128:
        return LinkTarget::WriteMemory128;
    }
    UNREACHABLE();
}

LinkTarget WrappedReadMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::WrappedReadMemory8;
    case 16:
        return LinkTarget::WrappedReadMemory16;
    case 32:
        return LinkTarget::WrappedReadMemory32;
    case 64:
        return LinkTarget::WrappedReadMemory64;
    case 128:
        return LinkTarget::WrappedReadMemory128;
    }
    UNREACHABLE();
}

LinkTarget WrappedWriteMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::WrappedWriteMemory8;
    case 16:
        return LinkTarget::WrappedWriteMemory16;
    case 32:
        return LinkTarget::WrappedWriteMemory32;
    case 64:
        return LinkTarget::WrappedWriteMemory64;
    case 128:
        return LinkTarget::WrappedWriteMemory128;
    }
    UNREACHABLE();
}

LinkTarget ExclusiveReadMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::ExclusiveReadMemory8;
    case 16:
        return LinkTarget::ExclusiveReadMemory16;
    case 32:
        return LinkTarget::ExclusiveReadMemory32;
    case 64:
        return LinkTarget::ExclusiveReadMemory64;
    case 128:
        return LinkTarget::ExclusiveReadMemory128;
    }
    UNREACHABLE();
}

LinkTarget ExclusiveWriteMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::ExclusiveWriteMemory8;
    case 16:
        return LinkTarget::ExclusiveWriteMemory16;
    case 32:
        return LinkTarget::ExclusiveWriteMemory32;
    case 64:
        return LinkTarget::ExclusiveWriteMemory64;
    case 128:
        return LinkTarget::ExclusiveWriteMemory128;
    }
    UNREACHABLE();
}

LinkTarget WrappedExclusiveWriteMemoryLinkTarget(size_t bitsize) {
    switch (bitsize) {
    case 8:
        return LinkTarget::WrappedExclusiveWriteMemory8;
    case 16:
        return LinkTarget::WrappedExclusiveWriteMemory16;
    case 32:
        return LinkTarget::WrappedExclusiveWriteMemory32;
    case 64:
        return LinkTarget::WrappedExclusiveWriteMemory64;
    case 128:
        return LinkTarget::WrappedExclusiveWriteMemory128;
    }
    UNREACHABLE();
}

template<size_t bitsize>
void CallbackOnlyEmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall({}, args[1]);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    ctx.conf.emit_store_access_location(code, ctx, inst);
    EmitRelocation(code, ctx, ReadMemoryLinkTarget(bitsize));
    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    oaknut::Label end;
    ctx.conf.emit_check_memory_abort(code, ctx, inst, end);
    code.l(end);
    ctx.conf.emit_restore_location(code, ctx, inst);

    if constexpr (bitsize == 128) {
        code.MOV(Q8.B16(), Q0.B16());
        ctx.reg_alloc.DefineAsRegister(inst, Q8);
    } else {
        ctx.reg_alloc.DefineAsRegister(inst, X0);
    }
}

template<size_t bitsize>
void CallbackOnlyEmitExclusiveReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall({}, args[1]);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    ctx.conf.emit_store_access_location(code, ctx, inst);
    code.MOV(Wscratch0, 1);
    code.STRB(Wscratch0, Xstate, ctx.conf.state_exclusive_state_offset);
    EmitRelocation(code, ctx, ExclusiveReadMemoryLinkTarget(bitsize));
    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    oaknut::Label end;
    ctx.conf.emit_check_memory_abort(code, ctx, inst, end);
    code.l(end);
    ctx.conf.emit_restore_location(code, ctx, inst);

    if constexpr (bitsize == 128) {
        code.MOV(Q8.B16(), Q0.B16());
        ctx.reg_alloc.DefineAsRegister(inst, Q8);
    } else {
        ctx.reg_alloc.DefineAsRegister(inst, X0);
    }
}

template<size_t bitsize>
void CallbackOnlyEmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall({}, args[1], args[2]);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    ctx.conf.emit_store_access_location(code, ctx, inst);
    EmitRelocation(code, ctx, WriteMemoryLinkTarget(bitsize));
    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    oaknut::Label end;
    ctx.conf.emit_check_memory_abort(code, ctx, inst, end);
    code.l(end);
    ctx.conf.emit_restore_location(code, ctx, inst);
}

template<size_t bitsize>
void CallbackOnlyEmitExclusiveWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall({}, args[1], args[2]);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    oaknut::Label end;

    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    ctx.conf.emit_store_access_location(code, ctx, inst);
    code.MOV(W0, 1);
    code.LDRB(Wscratch0, Xstate, ctx.conf.state_exclusive_state_offset);
    code.CBZ(Wscratch0, end);
    code.STRB(WZR, Xstate, ctx.conf.state_exclusive_state_offset);
    EmitRelocation(code, ctx, ExclusiveWriteMemoryLinkTarget(bitsize));
    if (ordered) {
        code.DMB(oaknut::BarrierOp::ISH);
    }
    ctx.conf.emit_check_memory_abort(code, ctx, inst, end);
    code.l(end);
    ctx.conf.emit_restore_location(code, ctx, inst);
    ctx.reg_alloc.DefineAsRegister(inst, X0);
}

constexpr size_t page_bits = 12;
constexpr size_t page_size = 1 << page_bits;
constexpr size_t page_mask = (1 << page_bits) - 1;

// Clobbers Xscratch
// Trashes NZCV
template<size_t bitsize>
void EmitDetectMisalignedVAddr(oaknut::CodeGenerator& code, const EmitConfig& conf, oaknut::XReg Xaddr, oaknut::Label& fallback, size_t bytes, oaknut::XReg Xscratch) {
    static_assert(bitsize == 8 || bitsize == 16 || bitsize == 32 || bitsize == 64 || bitsize == 128);

    if (bitsize == 8 || (conf.detect_misaligned_access_via_page_table & bitsize) == 0) {
        return;
    }

    if (!conf.only_detect_misalignment_via_page_table_on_page_boundary) {
        const u64 align_mask = []() -> u64 {
            switch (bitsize) {
            case 16:
                return 0b1;
            case 32:
                return 0b11;
            case 64:
                return 0b111;
            case 128:
                return 0b1111;
            default:
                UNREACHABLE();
            }
        }();

        code.TST(Xaddr, align_mask);
        code.B(NE, fallback);
    } else {
        // If (addr & page_mask) > page_size - bytes, use fallback.
        code.AND(Xscratch, Xaddr, page_mask);
        code.CMP(Xscratch, page_size - bytes);
        code.B(HI, fallback);
    }
}

// The bytes are those of a group of accesses of this size
// Outputs Xbase = page_table[addr >> page_bits], of the table for the writes with write when it is a separate one
// May clobber Xoffset
// Address to read/write = [ret0 + ret1], ret0 is always Xbase and ret1 is either Xaddr or Xoffset
// Trashes NZCV
template<size_t bitsize>
std::pair<oaknut::XReg, oaknut::XReg> InlinePageTableEmitVAddrLookup(oaknut::CodeGenerator& code, const EmitConfig& conf, oaknut::XReg Xaddr, oaknut::Label& fallback, bool write, size_t bytes = bitsize / 8, oaknut::XReg Xbase = Xscratch0, oaknut::XReg Xoffset = Xscratch1) {
    const size_t valid_page_index_bits = conf.page_table_address_space_bits - page_bits;
    const size_t unused_top_bits = 64 - conf.page_table_address_space_bits;

    EmitDetectMisalignedVAddr<bitsize>(code, conf, Xaddr, fallback, bytes, Xbase);

    if (conf.silently_mirror_page_table || unused_top_bits == 0) {
        code.UBFX(Xbase, Xaddr, page_bits, valid_page_index_bits);
    } else {
        if (conf.ignore_top_byte) {
            code.UBFX(Xbase, Xaddr, page_bits, 56 - page_bits);
        } else {
            code.LSR(Xbase, Xaddr, page_bits);
        }
        code.TST(Xbase, u64(~u64(0)) << valid_page_index_bits);
        code.B(NE, fallback);
    }

    code.LDR(Xbase, write && conf.separate_page_table_for_writes ? Xwritepagetable : Xpagetable, Xbase, LSL, 3);

    if (conf.page_table_pointer_mask_bits != 0) {
        const u64 mask = u64(~u64(0)) << conf.page_table_pointer_mask_bits;
        code.AND(Xbase, Xbase, mask);
    }

    code.CBZ(Xbase, fallback);

    if (conf.absolute_offset_page_table) {
        return std::make_pair(Xbase, Xaddr);
    }
    code.AND(Xoffset, Xaddr, page_mask);
    return std::make_pair(Xbase, Xoffset);
}

template<std::size_t bitsize>
CodePtr EmitMemoryLdr(oaknut::CodeGenerator& code, int value_idx, oaknut::XReg Xbase, oaknut::XReg Xoffset, bool ordered, bool extend32 = false) {
    const auto index_ext = extend32 ? oaknut::IndexExt::UXTW : oaknut::IndexExt::LSL;
    const auto add_ext = extend32 ? oaknut::AddSubExt::UXTW : oaknut::AddSubExt::LSL;
    const auto Roffset = extend32 ? oaknut::RReg{Xoffset.toW()} : oaknut::RReg{Xoffset};

    CodePtr fastmem_location = code.xptr<CodePtr>();

    if (ordered) {
        code.ADD(Xscratch0, Xbase, Roffset, add_ext);

        fastmem_location = code.xptr<CodePtr>();

        switch (bitsize) {
        case 8:
            code.LDARB(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 16:
            code.LDARH(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 32:
            code.LDAR(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 64:
            code.LDAR(oaknut::XReg{value_idx}, Xscratch0);
            break;
        case 128:
            code.LDR(oaknut::QReg{value_idx}, Xscratch0);
            code.DMB(oaknut::BarrierOp::ISH);
            break;
        default:
            ASSERT_FALSE("Invalid bitsize");
        }
    } else {
        fastmem_location = code.xptr<CodePtr>();

        switch (bitsize) {
        case 8:
            code.LDRB(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 16:
            code.LDRH(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 32:
            code.LDR(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 64:
            code.LDR(oaknut::XReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 128:
            code.LDR(oaknut::QReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        default:
            ASSERT_FALSE("Invalid bitsize");
        }
    }

    return fastmem_location;
}

template<std::size_t bitsize>
CodePtr EmitMemoryStr(oaknut::CodeGenerator& code, int value_idx, oaknut::XReg Xbase, oaknut::XReg Xoffset, bool ordered, bool extend32 = false) {
    const auto index_ext = extend32 ? oaknut::IndexExt::UXTW : oaknut::IndexExt::LSL;
    const auto add_ext = extend32 ? oaknut::AddSubExt::UXTW : oaknut::AddSubExt::LSL;
    const auto Roffset = extend32 ? oaknut::RReg{Xoffset.toW()} : oaknut::RReg{Xoffset};

    CodePtr fastmem_location;

    if (ordered) {
        code.ADD(Xscratch0, Xbase, Roffset, add_ext);

        fastmem_location = code.xptr<CodePtr>();

        switch (bitsize) {
        case 8:
            code.STLRB(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 16:
            code.STLRH(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 32:
            code.STLR(oaknut::WReg{value_idx}, Xscratch0);
            break;
        case 64:
            code.STLR(oaknut::XReg{value_idx}, Xscratch0);
            break;
        case 128:
            code.DMB(oaknut::BarrierOp::ISH);
            code.STR(oaknut::QReg{value_idx}, Xscratch0);
            code.DMB(oaknut::BarrierOp::ISH);
            break;
        default:
            ASSERT_FALSE("Invalid bitsize");
        }
    } else {
        fastmem_location = code.xptr<CodePtr>();

        switch (bitsize) {
        case 8:
            code.STRB(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 16:
            code.STRH(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 32:
            code.STR(oaknut::WReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 64:
            code.STR(oaknut::XReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        case 128:
            code.STR(oaknut::QReg{value_idx}, Xbase, Roffset, index_ext);
            break;
        default:
            ASSERT_FALSE("Invalid bitsize");
        }
    }

    return fastmem_location;
}

bool IsStackAddress(const IR::Value& address, int max_depth = 4) {
    if (address.IsImmediate() || max_depth == 0) {
        return false;
    }
    const IR::Inst* inst = address.GetInst();
    switch (inst->GetOpcode()) {
    case IR::Opcode::A32GetRegister:
        return inst->GetArg(0).GetA32RegRef() == A32::Reg::SP;
    case IR::Opcode::A64GetSP:
        return true;
    case IR::Opcode::A64GetX:
        return inst->GetArg(0).GetA64RegRef() == A64::Reg::R29;  // the frame pointer
    case IR::Opcode::Identity:
    case IR::Opcode::Sub32:
    case IR::Opcode::Sub64:
    case IR::Opcode::And32:
    case IR::Opcode::And64:
        return IsStackAddress(inst->GetArg(0), max_depth - 1);
    case IR::Opcode::Add32:
    case IR::Opcode::Add64:
        return IsStackAddress(inst->GetArg(0), max_depth - 1) || IsStackAddress(inst->GetArg(1), max_depth - 1);
    default:
        return false;
    }
}

// Calls emit_access with the registers that have the address in the host as their sum, of which the first one is not Xscratch1.
// Goes to fallback when that address is not known. The code there has to start with EmitFindStack for the label that this returns.
template<size_t bitsize, typename AccessFn>
SharedLabel InlinePageTableEmitAccess(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::XReg Xaddr, size_t bytes, const SharedLabel& fallback, AccessFn emit_access) {
    const bool write = inst->IsMemoryWrite();
    const bool detects_misalignment = ctx.conf.detect_misaligned_access_via_page_table != 0 && !ctx.conf.only_detect_misalignment_via_page_table_on_page_boundary;
    const bool ordered = IsOrdered(inst->GetArg(write ? 3 : 2).GetAccType());

    if (ordered || detects_misalignment || ctx.conf.absolute_offset_page_table || !IsStackAddress(inst->GetArg(1))) {
        const auto [Xbase, Xoffset] = InlinePageTableEmitVAddrLookup<bitsize>(code, ctx.conf, Xaddr, *fallback, write, bytes);
        emit_access(Xbase, Xoffset);
        return nullptr;
    }

    static_assert(max_accesses_of_group * 16 <= max_stack_access_size);

    SharedLabel hit = GenSharedLabel();

    code.SUB(Xscratch0, Xaddr, Xstackstart);
    code.CMP(Xscratch0, Xstacklimit);
    code.B(HS, *fallback);
    code.l(*hit);
    emit_access(Xstackhost, Xscratch0);
    return hit;
}

// For an access that may have missed the range of the stack only because another one is the current one
void EmitFindStack(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr, const SharedLabel& hit) {
    if (hit) {
        code.MOV(Xscratch0, Xaddr);
        EmitRelocation(code, ctx, LinkTarget::FindStackRange);
        code.B(LO, *hit);
    }
}

// Calls emit_calls, which goes to the wrapped functions of the prelude
template<typename CallsFn>
void EmitWrappedCalls(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, FpsrManager::Status fp_status, CallsFn emit_calls) {
    ctx.fpsr.EmitBeforeWrappedCalls(fp_status);
    ctx.conf.emit_store_access_location(code, ctx, inst);
    emit_calls();
    ctx.conf.emit_restore_location(code, ctx, inst);
    ctx.fpsr.EmitAfterWrappedCalls(fp_status);
}

// Moves what the host function has read, which may have left anything above it
template<size_t bitsize, typename RegisterT>
void EmitMoveFromHost(oaknut::CodeGenerator& code, RegisterT Rvalue) {
    if constexpr (bitsize == 128) {
        code.MOV(Rvalue.B16(), Q0.B16());
    } else if constexpr (std::is_base_of_v<oaknut::VReg, RegisterT>) {
        code.FMOV(Rvalue, Rscratch0<bitsize>());
    } else if constexpr (bitsize == 8) {
        code.UXTB(Rvalue.toW(), Wscratch0);
    } else if constexpr (bitsize == 16) {
        code.UXTH(Rvalue.toW(), Wscratch0);
    } else if constexpr (bitsize == 32) {
        code.MOV(Rvalue.toW(), Wscratch0);
    } else {
        code.MOV(Rvalue.toX(), Xscratch0);
    }
}

// Moves the value that the host function is to write
template<size_t bitsize, typename RegisterT>
void EmitMoveToHost(oaknut::CodeGenerator& code, RegisterT Rvalue) {
    if constexpr (bitsize == 128) {
        code.MOV(Q0.B16(), Rvalue.B16());
    } else if constexpr (std::is_base_of_v<oaknut::VReg, RegisterT>) {
        code.FMOV(Rscratch1<bitsize>(), Rvalue);
    } else {
        code.MOV(Xscratch1, Rvalue.toX());
    }
}

template<size_t bitsize, typename RegisterT>
void InlinePageTableEmitReadMemoryTo(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, RAReg<RegisterT> Rvalue) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const SharedLabel hit = InlinePageTableEmitAccess<bitsize>(code, ctx, inst, *Xaddr, bitsize / 8, fallback, [&code, Rvalue = *Rvalue, ordered](oaknut::XReg Xbase, oaknut::XReg Xoffset) {
        if constexpr (bitsize != 128 && std::is_base_of_v<oaknut::VReg, RegisterT>) {
            ASSERT(!ordered);
            code.LDR(Rvalue, Xbase, Xoffset, oaknut::IndexExt::LSL);
        } else {
            EmitMemoryLdr<bitsize>(code, Rvalue.index(), Xbase, Xoffset, ordered);
        }
    });

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, fp_status = ctx.fpsr.GetStatus(), Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end, hit] {
        code.l(*fallback);
        EmitFindStack(code, ctx, Xaddr, hit);
        EmitWrappedCalls(code, ctx, inst, fp_status, [&] {
            code.MOV(Xscratch0, Xaddr);
            EmitRelocation(code, ctx, WrappedReadMemoryLinkTarget(bitsize));
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
            EmitMoveFromHost<bitsize>(code, Rvalue);
        });
        code.B(*end);
    });

    code.l(*end);
}

template<size_t bitsize>
void InlinePageTableEmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if constexpr (bitsize == 128) {
        InlinePageTableEmitReadMemoryTo<bitsize>(code, ctx, inst, ctx.reg_alloc.WriteQ(inst));
    } else {
        if constexpr (bitsize >= 32) {
            const auto& plan = inst->host_state;
            if (plan.wants_fpr && plan.fpr_uses == inst->UseCount() && !IsOrdered(inst->GetArg(2).GetAccType())) {
                InlinePageTableEmitReadMemoryTo<bitsize>(code, ctx, inst, ctx.reg_alloc.WriteVec<bitsize>(inst));
                return;
            }
        }
        InlinePageTableEmitReadMemoryTo<bitsize>(code, ctx, inst, ctx.reg_alloc.WriteReg<std::max<std::size_t>(bitsize, 32)>(inst));
    }
}

template<size_t bitsize, typename RegisterT>
void InlinePageTableEmitWriteMemoryFrom(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, RegAlloc::ArgumentInfo& args, RAReg<RegisterT> Rvalue) {
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const SharedLabel hit = InlinePageTableEmitAccess<bitsize>(code, ctx, inst, *Xaddr, bitsize / 8, fallback, [&code, Rvalue = *Rvalue, ordered](oaknut::XReg Xbase, oaknut::XReg Xoffset) {
        if constexpr (bitsize != 128 && std::is_base_of_v<oaknut::VReg, RegisterT>) {
            ASSERT(!ordered);
            code.STR(Rvalue, Xbase, Xoffset, oaknut::IndexExt::LSL);
        } else {
            EmitMemoryStr<bitsize>(code, Rvalue.index(), Xbase, Xoffset, ordered);
        }
    });

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, fp_status = ctx.fpsr.GetStatus(), Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end, hit] {
        code.l(*fallback);
        EmitFindStack(code, ctx, Xaddr, hit);
        EmitWrappedCalls(code, ctx, inst, fp_status, [&] {
            code.MOV(Xscratch0, Xaddr);
            EmitMoveToHost<bitsize>(code, Rvalue);
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
            EmitRelocation(code, ctx, WrappedWriteMemoryLinkTarget(bitsize));
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
        });
        code.B(*end);
    });

    code.l(*end);
}

template<size_t bitsize>
void InlinePageTableEmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if constexpr (bitsize == 128) {
        InlinePageTableEmitWriteMemoryFrom<bitsize>(code, ctx, inst, args, ctx.reg_alloc.ReadQ(args[2]));
    } else {
        if constexpr (bitsize >= 32) {
            if (args[2].IsInFpr() && !IsOrdered(args[3].GetImmediateAccType())) {
                InlinePageTableEmitWriteMemoryFrom<bitsize>(code, ctx, inst, args, ctx.reg_alloc.ReadVec<bitsize>(args[2]));
                return;
            }
        }
        InlinePageTableEmitWriteMemoryFrom<bitsize>(code, ctx, inst, args, ctx.reg_alloc.ReadReg<std::max<std::size_t>(bitsize, 32)>(args[2]));
    }
}

template<typename RegisterT>
using GroupValues = boost::container::static_vector<RAReg<RegisterT>, max_accesses_of_group>;

void EmitGroupAddress(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xresult, oaknut::XReg Xaddr, size_t offset) {
    if (ctx.conf.page_table_address_space_bits == 32) {
        code.ADD(Xresult.toW(), Xaddr.toW(), offset);
    } else {
        code.ADD(Xresult, Xaddr, offset);
    }
}

// Calls emit_pair(i, offset) and emit_single(i, offset) with Xscratch0 = the address in the host
template<typename PairFn, typename SingleFn>
void EmitGroup(oaknut::CodeGenerator& code, oaknut::XReg Xbase, oaknut::XReg Xoffset, size_t count, size_t size, PairFn emit_pair, SingleFn emit_single) {
    code.ADD(Xscratch0, Xbase, Xoffset);
    size_t i = 0;
    for (; i + 1 < count; i += 2) {
        emit_pair(i, i * size);
    }
    if (i < count) {
        emit_single(i, i * size);
    }
}

template<size_t bitsize, typename RegisterT>
void InlinePageTableEmitReadGroup(oaknut::CodeGenerator& code, EmitContext& ctx, const std::vector<IR::Inst*>& group, GroupValues<RegisterT> values) {
    constexpr size_t size = bitsize / 8;
    IR::Inst* inst = group.front();
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr);
    boost::container::static_vector<RegisterT, max_accesses_of_group> registers;
    for (auto& value : values) {
        RegAlloc::Realize(value);
        registers.push_back(*value);
    }

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const SharedLabel hit = InlinePageTableEmitAccess<bitsize>(code, ctx, inst, *Xaddr, registers.size() * size, fallback, [&code, registers](oaknut::XReg Xbase, oaknut::XReg Xoffset) {
        EmitGroup(
            code, Xbase, Xoffset, registers.size(), size,
            [&](size_t i, size_t offset) { code.LDP(registers[i], registers[i + 1], Xscratch0, offset); },
            [&](size_t i, size_t offset) { code.LDR(registers[i], Xscratch0, offset); });
    });

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, fp_status = ctx.fpsr.GetStatus(), Xaddr = *Xaddr, registers, fallback, end, hit] {
        code.l(*fallback);
        EmitFindStack(code, ctx, Xaddr, hit);
        EmitWrappedCalls(code, ctx, inst, fp_status, [&] {
            for (size_t i = 0; i < registers.size(); i++) {
                EmitGroupAddress(code, ctx, Xscratch0, Xaddr, i * size);
                EmitRelocation(code, ctx, WrappedReadMemoryLinkTarget(bitsize));
                EmitMoveFromHost<bitsize>(code, registers[i]);
            }
        });
        code.B(*end);
    });

    code.l(*end);
}

template<size_t bitsize>
void InlinePageTableEmitReadGroup(oaknut::CodeGenerator& code, EmitContext& ctx, const std::vector<IR::Inst*>& group) {
    const auto emit = [&](auto write) {
        GroupValues<std::remove_cvref_t<decltype(*write(group.front()))>> values;
        for (IR::Inst* inst : group) {
            values.emplace_back(write(inst));
        }
        InlinePageTableEmitReadGroup<bitsize>(code, ctx, group, std::move(values));
    };

    if constexpr (bitsize == 128) {
        emit([&](IR::Inst* inst) { return ctx.reg_alloc.WriteQ(inst); });
    } else if (std::all_of(group.begin(), group.end(), [](const IR::Inst* inst) { return inst->host_state.wants_fpr && inst->host_state.fpr_uses == inst->UseCount(); })) {
        emit([&](IR::Inst* inst) { return ctx.reg_alloc.WriteVec<bitsize>(inst); });
    } else {
        emit([&](IR::Inst* inst) { return ctx.reg_alloc.WriteReg<bitsize>(inst); });
    }
}

template<size_t bitsize, typename RegisterT>
void InlinePageTableEmitWriteGroup(oaknut::CodeGenerator& code, EmitContext& ctx, const std::vector<IR::Inst*>& group, Argument& address, GroupValues<RegisterT> values) {
    IR::Inst* inst = group.back();
    constexpr size_t size = bitsize / 8;
    auto Xaddr = ctx.reg_alloc.ReadX(address);
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr);
    boost::container::static_vector<RegisterT, max_accesses_of_group> registers;
    for (auto& value : values) {
        RegAlloc::Realize(value);
        registers.push_back(*value);
    }

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const SharedLabel hit = InlinePageTableEmitAccess<bitsize>(code, ctx, group.front(), *Xaddr, registers.size() * size, fallback, [&code, registers](oaknut::XReg Xbase, oaknut::XReg Xoffset) {
        EmitGroup(
            code, Xbase, Xoffset, registers.size(), size,
            [&](size_t i, size_t offset) { code.STP(registers[i], registers[i + 1], Xscratch0, offset); },
            [&](size_t i, size_t offset) { code.STR(registers[i], Xscratch0, offset); });
    });

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, fp_status = ctx.fpsr.GetStatus(), Xaddr = *Xaddr, registers, fallback, end, hit] {
        code.l(*fallback);
        EmitFindStack(code, ctx, Xaddr, hit);
        EmitWrappedCalls(code, ctx, inst, fp_status, [&] {
            for (size_t i = 0; i < registers.size(); i++) {
                EmitGroupAddress(code, ctx, Xscratch0, Xaddr, i * size);
                EmitMoveToHost<bitsize>(code, registers[i]);
                EmitRelocation(code, ctx, WrappedWriteMemoryLinkTarget(bitsize));
            }
        });
        code.B(*end);
    });

    code.l(*end);
}

template<size_t bitsize>
void InlinePageTableEmitWriteGroup(oaknut::CodeGenerator& code, EmitContext& ctx, const std::vector<IR::Inst*>& group) {
    boost::container::static_vector<RegAlloc::ArgumentInfo, max_accesses_of_group> args;
    for (IR::Inst* inst : group) {
        args.push_back(ctx.reg_alloc.GetArgumentInfo(inst));
    }

    const auto emit = [&](auto read) {
        GroupValues<std::remove_cvref_t<decltype(*read(args.front()[2]))>> values;
        for (auto& arg : args) {
            values.emplace_back(read(arg[2]));
        }
        InlinePageTableEmitWriteGroup<bitsize>(code, ctx, group, args.front()[1], std::move(values));
    };

    if constexpr (bitsize == 128) {
        emit([&](Argument& arg) { return ctx.reg_alloc.ReadQ(arg); });
    } else if (std::all_of(args.begin(), args.end(), [](auto& arg) { return arg[2].IsInFpr(); })) {
        emit([&](Argument& arg) { return ctx.reg_alloc.ReadVec<bitsize>(arg); });
    } else {
        emit([&](Argument& arg) { return ctx.reg_alloc.ReadReg<bitsize>(arg); });
    }
}

// Outputs Xscratch1 = what the exclusive monitor has for the address
void EmitMonitorAddress(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr) {
    if (ctx.conf.page_table_address_space_bits == 32) {
        code.MOV(Wscratch1, Xaddr.toW());
    } else if (ctx.conf.ignore_top_byte) {
        code.UBFX(Xscratch1, Xaddr, 0, 56);
    } else {
        code.MOV(Xscratch1, Xaddr);
    }
}

// The same as ExclusiveMonitor::ReadAndMark, for the only processor of the monitor
template<size_t bitsize>
void InlinePageTableEmitExclusiveReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = [&] {
        if constexpr (bitsize == 128) {
            return ctx.reg_alloc.WriteQ(inst);
        } else {
            return ctx.reg_alloc.WriteReg<std::max<std::size_t>(bitsize, 32)>(inst);
        }
    }();
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const auto [Xbase, Xoffset] = InlinePageTableEmitVAddrLookup<bitsize>(code, ctx.conf, Xaddr, *fallback, false);
    EmitMemoryLdr<bitsize>(code, Rvalue->index(), Xbase, Xoffset, ordered);

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, fp_status = ctx.fpsr.GetStatus(), Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end] {
        code.l(*fallback);
        code.STRB(WZR, Xstate, ctx.conf.state_exclusive_state_offset);  // a read that aborts marks nothing
        EmitWrappedCalls(code, ctx, inst, fp_status, [&] {
            code.MOV(Xscratch0, Xaddr);
            EmitRelocation(code, ctx, WrappedReadMemoryLinkTarget(bitsize));
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
            EmitMoveFromHost<bitsize>(code, Rvalue);
        });
        code.B(*end);
    });

    code.l(*end);

    code.MOVP2R(Xscratch0, ctx.conf.exclusive_address);
    EmitMonitorAddress(code, ctx, Xaddr);
    code.STR(Xscratch1, Xscratch0);
    code.MOVP2R(Xscratch0, ctx.conf.exclusive_value);
    if constexpr (bitsize == 128) {
        code.STR(Rvalue, Xscratch0);
    } else {
        code.STR(Rvalue->toX(), Xscratch0);
    }
    code.MOV(Wscratch0, 1);
    code.STRB(Wscratch0, Xstate, ctx.conf.state_exclusive_state_offset);
}

// Goes to the label when the memory at Xbase + Xoffset does not hold what the exclusive monitor has read. Clobbers Xscratch0, Xvalue
// and the vector registers that are not allocated.
template<size_t bitsize>
void EmitCompareExclusiveValue(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xbase, oaknut::XReg Xoffset, oaknut::XReg Xvalue, oaknut::Label& different) {
    if constexpr (bitsize == 128) {
        code.LDR(Q0, Xbase, Xoffset);
        code.MOVP2R(Xscratch0, ctx.conf.exclusive_value);
        code.LDR(Q1, Xscratch0);
        code.CMEQ(V0.B16(), V0.B16(), V1.B16());
        code.UMINV(B0, V0.B16());
        code.FMOV(Xvalue.toW(), S0);
        code.CBZ(Xvalue.toW(), different);
    } else {
        EmitMemoryLdr<bitsize>(code, Xvalue.index(), Xbase, Xoffset, false);
        code.MOVP2R(Xscratch0, ctx.conf.exclusive_value);
        if constexpr (bitsize == 8) {
            code.LDRB(Wscratch0, Xscratch0);
        } else if constexpr (bitsize == 16) {
            code.LDRH(Wscratch0, Xscratch0);
        } else {
            code.LDR(Rscratch0<bitsize>(), Xscratch0);
        }
        code.CMP(Xvalue, Xscratch0);
        code.B(NE, different);
    }
}

// The same as ExclusiveMonitor::DoExclusiveOperation, for the only processor of the monitor. It stores when the memory still holds
// what the exclusive load read, and only where both tables have the page: a store-exclusive reads as well.
template<size_t bitsize>
void InlinePageTableEmitExclusiveWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = [&] {
        if constexpr (bitsize == 128) {
            return ctx.reg_alloc.ReadQ(args[2]);
        } else {
            return ctx.reg_alloc.ReadReg<std::max<std::size_t>(bitsize, 32)>(args[2]);
        }
    }();
    auto Wstatus = ctx.reg_alloc.WriteW(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue, Wstatus);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    code.LDRB(Wscratch0, Xstate, ctx.conf.state_exclusive_state_offset);
    code.MOV(Wstatus, 1);
    code.CBZ(Wscratch0, *end);
    code.STRB(WZR, Xstate, ctx.conf.state_exclusive_state_offset);
    code.MOVP2R(Xscratch0, ctx.conf.exclusive_address);
    code.LDR(Xscratch0, Xscratch0);
    EmitMonitorAddress(code, ctx, Xaddr);
    code.CMP(Xscratch0, Xscratch1);
    code.B(NE, *end);

    const auto [Xread, Xread_offset] = InlinePageTableEmitVAddrLookup<bitsize>(code, ctx.conf, Xaddr, *fallback, false);
    SharedLabel different = GenSharedLabel();
    EmitCompareExclusiveValue<bitsize>(code, ctx, Xread, Xread_offset, Wstatus->toX(), *different);
    const auto [Xbase, Xoffset] = InlinePageTableEmitVAddrLookup<bitsize>(code, ctx.conf, Xaddr, *fallback, true);
    EmitMemoryStr<bitsize>(code, Rvalue->index(), Xbase, Xoffset, ordered);
    code.MOV(Wstatus, WZR);

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, fp_status = ctx.fpsr.GetStatus(), Xaddr = *Xaddr, Rvalue = *Rvalue, Wstatus = *Wstatus, ordered, fallback, different, end] {
        code.l(*different);
        code.MOV(Wstatus, 1);
        code.B(*end);

        code.l(*fallback);
        EmitWrappedCalls(code, ctx, inst, fp_status, [&] {
            code.MOV(Xscratch0, Xaddr);
            EmitMoveToHost<bitsize>(code, Rvalue);
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
            EmitRelocation(code, ctx, WrappedExclusiveWriteMemoryLinkTarget(bitsize));
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
            code.MOV(Wstatus, Wscratch0);
        });
        code.B(*end);
    });

    code.l(*end);
}

std::optional<DoNotFastmemMarker> ShouldFastmem(EmitContext& ctx, IR::Inst* inst) {
    if (!ctx.conf.fastmem_pointer || !ctx.fastmem.SupportsFastmem()) {
        return std::nullopt;
    }

    const auto marker = std::make_tuple(ctx.block.Location(), inst->GetName());
    if (ctx.fastmem.ShouldFastmem(marker)) {
        return marker;
    }
    return std::nullopt;
}

inline bool ShouldExt32(EmitContext& ctx) {
    return ctx.conf.fastmem_address_space_bits == 32 && ctx.conf.silently_mirror_fastmem;
}

// May use Xscratch0 as scratch register
// Address to read/write = [ret0 + ret1], ret0 is always Xfastmem and ret1 is either Xaddr or Xscratch0
// Trashes NZCV
template<size_t bitsize>
std::pair<oaknut::XReg, oaknut::XReg> FastmemEmitVAddrLookup(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg Xaddr, const SharedLabel& fallback) {
    if (ctx.conf.fastmem_address_space_bits == 64 || ShouldExt32(ctx)) {
        return std::make_pair(Xfastmem, Xaddr);
    }

    if (ctx.conf.silently_mirror_fastmem) {
        code.UBFX(Xscratch0, Xaddr, 0, ctx.conf.fastmem_address_space_bits);
        return std::make_pair(Xfastmem, Xscratch0);
    }

    code.LSR(Xscratch0, Xaddr, ctx.conf.fastmem_address_space_bits);
    code.CBNZ(Xscratch0, *fallback);
    return std::make_pair(Xfastmem, Xaddr);
}

template<size_t bitsize>
void FastmemEmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, DoNotFastmemMarker marker) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = [&] {
        if constexpr (bitsize == 128) {
            return ctx.reg_alloc.WriteQ(inst);
        } else {
            return ctx.reg_alloc.WriteReg<std::max<std::size_t>(bitsize, 32)>(inst);
        }
    }();
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const auto [Xbase, Xoffset] = FastmemEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback);
    const auto fastmem_location = EmitMemoryLdr<bitsize>(code, Rvalue->index(), Xbase, Xoffset, ordered, ShouldExt32(ctx));

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, marker, fp_status = ctx.fpsr.GetStatus(), Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end, fastmem_location] {
        ctx.ebi.fastmem_patch_info.emplace(
            fastmem_location - ctx.ebi.entry_point,
            FastmemPatchInfo{
                .marker = marker,
                .fc = FakeCall{
                    .call_pc = mcl::bit_cast<u64>(code.xptr<void*>()),
                },
                .recompile = ctx.conf.recompile_on_fastmem_failure,
            });

        code.l(*fallback);
        EmitWrappedCalls(code, ctx, inst, fp_status, [&] {
            code.MOV(Xscratch0, Xaddr);
            EmitRelocation(code, ctx, WrappedReadMemoryLinkTarget(bitsize));
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
            EmitMoveFromHost<bitsize>(code, Rvalue);
        });
        code.B(*end);
    });

    code.l(*end);
}

template<size_t bitsize>
void FastmemEmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, DoNotFastmemMarker marker) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Xaddr = ctx.reg_alloc.ReadX(args[1]);
    auto Rvalue = [&] {
        if constexpr (bitsize == 128) {
            return ctx.reg_alloc.ReadQ(args[2]);
        } else {
            return ctx.reg_alloc.ReadReg<std::max<std::size_t>(bitsize, 32)>(args[2]);
        }
    }();
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    ctx.reg_alloc.SpillFlags();
    RegAlloc::Realize(Xaddr, Rvalue);

    SharedLabel fallback = GenSharedLabel(), end = GenSharedLabel();

    const auto [Xbase, Xoffset] = FastmemEmitVAddrLookup<bitsize>(code, ctx, Xaddr, fallback);
    const auto fastmem_location = EmitMemoryStr<bitsize>(code, Rvalue->index(), Xbase, Xoffset, ordered, ShouldExt32(ctx));

    ctx.deferred_emits.emplace_back([&code, &ctx, inst, marker, fp_status = ctx.fpsr.GetStatus(), Xaddr = *Xaddr, Rvalue = *Rvalue, ordered, fallback, end, fastmem_location] {
        ctx.ebi.fastmem_patch_info.emplace(
            fastmem_location - ctx.ebi.entry_point,
            FastmemPatchInfo{
                .marker = marker,
                .fc = FakeCall{
                    .call_pc = mcl::bit_cast<u64>(code.xptr<void*>()),
                },
                .recompile = ctx.conf.recompile_on_fastmem_failure,
            });

        code.l(*fallback);
        EmitWrappedCalls(code, ctx, inst, fp_status, [&] {
            code.MOV(Xscratch0, Xaddr);
            EmitMoveToHost<bitsize>(code, Rvalue);
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
            EmitRelocation(code, ctx, WrappedWriteMemoryLinkTarget(bitsize));
            if (ordered) {
                code.DMB(oaknut::BarrierOp::ISH);
            }
        });
        code.B(*end);
    });

    code.l(*end);
}

// Calls the function for the address in Xscratch0 and the value in Xscratch1 or Q0. What it returns is in Xscratch0 or stays in Q0.
void EmitWrappedCall(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* function, RegisterList saved, oaknut::Label& return_from_run_code) {
    const bool checks_abort = conf.check_halt_on_memory_access || conf.precise_memory_callbacks;
    const bool is_64_bit = conf.state_pc_size == sizeof(u64);

    ABI_PushRegisters(code, saved, 16);
    if (checks_abort) {
        if (is_64_bit) {
            code.LDR(X0, Xstate, conf.state_pc_offset);
        } else {
            code.LDR(W0, Xstate, conf.state_pc_offset);
        }
        code.STR(X0, SP);
    }
    code.MOV(X1, Xscratch0);
    code.MOV(X2, Xscratch1);
    FpsrManager::EmitSpill(code, conf.state_fpsr_offset);
    EmitForgetStackRange(code);
    code.BL(function);
    FpsrManager::EmitLoad(code, conf.state_fpsr_offset);
    if (checks_abort) {
        code.LDAR(Wscratch0, Xhalt);
        code.TST(Wscratch0, static_cast<u32>(HaltReason::MemoryAbort));
        code.LDR(X1, SP);
        if (is_64_bit) {
            code.STR(X1, Xstate, conf.state_pc_offset);
        } else {
            code.STR(W1, Xstate, conf.state_pc_offset);
        }
    }
    code.MOV(Xscratch0, X0);
    ABI_PopRegisters(code, saved, 16);
    if (checks_abort) {
        code.B(NE, return_from_run_code);
    }
    code.RET();
}

// Does the access that emit_access is for and returns, or goes on behind this when that has to be a call
template<size_t bitsize, typename AccessFn>
void EmitWrappedPageTableAccess(oaknut::CodeGenerator& code, const EmitConfig& conf, bool write, AccessFn emit_access) {
    if (conf.page_table_pointer == 0) {
        return;
    }

    oaknut::Label call;

    code.STP(X0, X1, SP, PRE_INDEXED, -16);
    const auto [Xbase, Xoffset] = InlinePageTableEmitVAddrLookup<bitsize>(code, conf, Xscratch0, call, write, bitsize / 8, X0, X1);
    emit_access(Xbase, Xoffset);
    code.LDP(X0, X1, SP, POST_INDEXED, 16);
    code.RET();

    code.l(call);
    code.LDP(X0, X1, SP, POST_INDEXED, 16);
}

}  // namespace

template<size_t bitsize>
void EmitReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (const auto marker = ShouldFastmem(ctx, inst)) {
        FastmemEmitReadMemory<bitsize>(code, ctx, inst, *marker);
    } else if (ctx.conf.page_table_pointer != 0) {
        if constexpr (bitsize >= 32) {
            if (inst->host_state.emission == IR::Inst::HostState::Emission::Leader) {
                InlinePageTableEmitReadGroup<bitsize>(code, ctx, ctx.access_groups[inst->host_state.group]);
                return;
            }
        }
        InlinePageTableEmitReadMemory<bitsize>(code, ctx, inst);
    } else {
        CallbackOnlyEmitReadMemory<bitsize>(code, ctx, inst);
    }
}

template<size_t bitsize>
void EmitExclusiveReadMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (ctx.conf.page_table_pointer != 0 && ctx.conf.exclusive_address) {
        InlinePageTableEmitExclusiveReadMemory<bitsize>(code, ctx, inst);
    } else {
        CallbackOnlyEmitExclusiveReadMemory<bitsize>(code, ctx, inst);
    }
}

template<size_t bitsize>
void EmitWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (const auto marker = ShouldFastmem(ctx, inst)) {
        FastmemEmitWriteMemory<bitsize>(code, ctx, inst, *marker);
    } else if (ctx.conf.page_table_pointer != 0) {
        if constexpr (bitsize >= 32) {
            if (inst->host_state.emission == IR::Inst::HostState::Emission::Leader) {
                InlinePageTableEmitWriteGroup<bitsize>(code, ctx, ctx.access_groups[inst->host_state.group]);
                return;
            }
        }
        InlinePageTableEmitWriteMemory<bitsize>(code, ctx, inst);
    } else {
        CallbackOnlyEmitWriteMemory<bitsize>(code, ctx, inst);
    }
}

template<size_t bitsize>
void EmitExclusiveWriteMemory(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (ctx.conf.page_table_pointer != 0 && ctx.conf.exclusive_address) {
        InlinePageTableEmitExclusiveWriteMemory<bitsize>(code, ctx, inst);
    } else {
        CallbackOnlyEmitExclusiveWriteMemory<bitsize>(code, ctx, inst);
    }
}

template<size_t bitsize>
void* EmitWrappedReadMemory(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* read_memory, oaknut::Label& return_from_run_code) {
    void* target = code.xptr<void*>();
    EmitWrappedPageTableAccess<bitsize>(code, conf, false, [&](oaknut::XReg Xbase, oaknut::XReg Xoffset) {
        EmitMemoryLdr<bitsize>(code, bitsize == 128 ? 0 : Xscratch0.index(), Xbase, Xoffset, false);
    });
    EmitWrappedCall(code, conf, read_memory, bitsize == 128 ? ABI_CALLER_SAVE & ~ToRegList(Q0) : ABI_CALLER_SAVE, return_from_run_code);
    return target;
}

template<size_t bitsize>
void* EmitWrappedWriteMemory(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* write_memory, oaknut::Label& return_from_run_code) {
    void* target = code.xptr<void*>();
    EmitWrappedPageTableAccess<bitsize>(code, conf, true, [&](oaknut::XReg Xbase, oaknut::XReg Xoffset) {
        EmitMemoryStr<bitsize>(code, bitsize == 128 ? 0 : Xscratch1.index(), Xbase, Xoffset, false);
    });
    EmitWrappedCall(code, conf, write_memory, ABI_CALLER_SAVE, return_from_run_code);
    return target;
}

void* EmitWrappedExclusiveWriteMemory(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* exclusive_write_memory, oaknut::Label& return_from_run_code) {
    void* target = code.xptr<void*>();
    EmitWrappedCall(code, conf, exclusive_write_memory, ABI_CALLER_SAVE, return_from_run_code);
    return target;
}

template void EmitReadMemory<8>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitReadMemory<16>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitReadMemory<32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitReadMemory<64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitReadMemory<128>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<8>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<16>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveReadMemory<128>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<8>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<16>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitWriteMemory<128>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<8>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<16>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void EmitExclusiveWriteMemory<128>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
template void* EmitWrappedReadMemory<8>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* read_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedReadMemory<16>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* read_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedReadMemory<32>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* read_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedReadMemory<64>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* read_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedReadMemory<128>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* read_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedWriteMemory<8>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* write_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedWriteMemory<16>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* write_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedWriteMemory<32>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* write_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedWriteMemory<64>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* write_memory, oaknut::Label& return_from_run_code);
template void* EmitWrappedWriteMemory<128>(oaknut::CodeGenerator& code, const EmitConfig& conf, const void* write_memory, oaknut::Label& return_from_run_code);

}  // namespace Dynarmic::Backend::Arm64
