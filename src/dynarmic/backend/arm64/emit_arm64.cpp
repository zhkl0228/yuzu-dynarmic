/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/emit_arm64.h"

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/backend/arm64/verbose_debugging_output.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

template<>
void EmitIR<IR::Opcode::Void>(oaknut::CodeGenerator&, EmitContext&, IR::Inst*) {}

template<>
void EmitIR<IR::Opcode::Identity>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.DefineAsExisting(inst, args[0]);
}

template<>
void EmitIR<IR::Opcode::Breakpoint>(oaknut::CodeGenerator& code, EmitContext&, IR::Inst*) {
    code.BRK(0);
}

template<>
void EmitIR<IR::Opcode::CallHostFunction>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.PrepareForCall(args[1], args[2], args[3]);
    code.MOV(Xscratch0, args[0].GetImmediateU64());
    code.BLR(Xscratch0);
}

template<>
void EmitIR<IR::Opcode::PushRSB>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (!ctx.conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const IR::LocationDescriptor target{args[0].GetImmediateU64()};

    code.LDR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
    code.ADD(Wscratch2, Wscratch2, sizeof(RSBEntry));
    code.AND(Wscratch2, Wscratch2, RSBIndexMask);
    code.STR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
    code.ADD(Xscratch2, SP, Xscratch2);

    code.MOV(Xscratch0, target.Value());
    EmitBlockLinkRelocation(code, ctx, target, BlockRelocationType::MoveToScratch1);
    code.STP(Xscratch0, Xscratch1, Xscratch2, offsetof(StackLayout, rsb));
}

template<>
void EmitIR<IR::Opcode::GetCarryFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetOverflowFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetGEFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetNZCVFromOp>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.WasValueDefined(inst)) {
        return;
    }

    switch (args[0].GetType()) {
    case IR::Type::U32: {
        auto Wvalue = ctx.reg_alloc.ReadW(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Wvalue, flags);

        code.TST(*Wvalue, Wvalue);
        break;
    }
    case IR::Type::U64: {
        auto Xvalue = ctx.reg_alloc.ReadX(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Xvalue, flags);

        code.TST(*Xvalue, Xvalue);
        break;
    }
    default:
        ASSERT_FALSE("Invalid type for GetNZCVFromOp");
        break;
    }
}

template<>
void EmitIR<IR::Opcode::GetNZFromOp>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.WasValueDefined(inst)) {
        return;
    }

    switch (args[0].GetType()) {
    case IR::Type::U32: {
        auto Wvalue = ctx.reg_alloc.ReadW(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Wvalue, flags);

        code.TST(*Wvalue, *Wvalue);
        break;
    }
    case IR::Type::U64: {
        auto Xvalue = ctx.reg_alloc.ReadX(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Xvalue, flags);

        code.TST(*Xvalue, *Xvalue);
        break;
    }
    default:
        ASSERT_FALSE("Invalid type for GetNZFromOp");
        break;
    }
}

template<>
void EmitIR<IR::Opcode::GetUpperFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetLowerFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetCFlagFromNZCV>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    auto Wc = ctx.reg_alloc.WriteW(inst);
    auto Wnzcv = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wc, Wnzcv);

    code.AND(Wc, Wnzcv, 1 << 29);
}

template<>
void EmitIR<IR::Opcode::NZCVFromPackedFlags>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.DefineAsExisting(inst, args[0]);
}

static void EmitAddCycles(oaknut::CodeGenerator& code, EmitContext& ctx, size_t cycles_to_add) {
    if (!ctx.conf.enable_cycle_counting) {
        return;
    }
    if (cycles_to_add == 0) {
        return;
    }

    if (oaknut::AddSubImm::is_valid(cycles_to_add)) {
        code.SUB(Xticks, Xticks, cycles_to_add);
    } else {
        code.MOV(Xscratch1, cycles_to_add);
        code.SUB(Xticks, Xticks, Xscratch1);
    }
}

namespace {

enum class FprUse {
    None,     // it reads the value from a general-purpose register
    Either,   // from the one where it is, whatever is above it there
    Wanted,   // from a vector register, whatever is above it there
    Clean,    // from a vector register that has zeros above it
};

/// How an instruction reads those of its scalar arguments whose bit is set in the mask
struct FprUses {
    FprUse use;
    unsigned args = ~0u;
};

constexpr unsigned third_arg = 1 << 2;

FprUses GetFprUses(const IR::Inst& inst, const EmitConfig& conf) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::FPAbs32:
    case IR::Opcode::FPAbs64:
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPAdd64:
    case IR::Opcode::FPCompare32:
    case IR::Opcode::FPCompare64:
    case IR::Opcode::FPDiv32:
    case IR::Opcode::FPDiv64:
    case IR::Opcode::FPMax32:
    case IR::Opcode::FPMax64:
    case IR::Opcode::FPMaxNumeric32:
    case IR::Opcode::FPMaxNumeric64:
    case IR::Opcode::FPMin32:
    case IR::Opcode::FPMin64:
    case IR::Opcode::FPMinNumeric32:
    case IR::Opcode::FPMinNumeric64:
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPMul64:
    case IR::Opcode::FPMulAdd32:
    case IR::Opcode::FPMulAdd64:
    case IR::Opcode::FPMulSub32:
    case IR::Opcode::FPMulSub64:
    case IR::Opcode::FPMulX32:
    case IR::Opcode::FPMulX64:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPNeg64:
    case IR::Opcode::FPRecipEstimate32:
    case IR::Opcode::FPRecipEstimate64:
    case IR::Opcode::FPRecipExponent32:
    case IR::Opcode::FPRecipExponent64:
    case IR::Opcode::FPRecipStepFused32:
    case IR::Opcode::FPRecipStepFused64:
    case IR::Opcode::FPRoundInt32:
    case IR::Opcode::FPRoundInt64:
    case IR::Opcode::FPRSqrtEstimate32:
    case IR::Opcode::FPRSqrtEstimate64:
    case IR::Opcode::FPRSqrtStepFused32:
    case IR::Opcode::FPRSqrtStepFused64:
    case IR::Opcode::FPSqrt32:
    case IR::Opcode::FPSqrt64:
    case IR::Opcode::FPSub32:
    case IR::Opcode::FPSub64:
    case IR::Opcode::FPSingleToDouble:
    case IR::Opcode::FPSingleToHalf:
    case IR::Opcode::FPDoubleToHalf:
    case IR::Opcode::FPDoubleToSingle:
    case IR::Opcode::FPDoubleToFixedS32:
    case IR::Opcode::FPDoubleToFixedS64:
    case IR::Opcode::FPDoubleToFixedU32:
    case IR::Opcode::FPDoubleToFixedU64:
    case IR::Opcode::FPSingleToFixedS32:
    case IR::Opcode::FPSingleToFixedS64:
    case IR::Opcode::FPSingleToFixedU32:
    case IR::Opcode::FPSingleToFixedU64:
    case IR::Opcode::VectorBroadcast32:
    case IR::Opcode::VectorBroadcast64:
    case IR::Opcode::VectorBroadcastLower32:
    case IR::Opcode::Pack2x64To1x128:
    case IR::Opcode::A32SetExtendedRegister32:
    case IR::Opcode::A32SetExtendedRegister64:
        return {FprUse::Wanted};
    case IR::Opcode::VectorSetElement32:
    case IR::Opcode::VectorSetElement64:
        return {FprUse::Wanted, third_arg};
    case IR::Opcode::FPFixedU32ToSingle:
    case IR::Opcode::FPFixedS32ToSingle:
    case IR::Opcode::FPFixedU64ToDouble:
    case IR::Opcode::FPFixedS64ToDouble:
        return {FprUse::Either};
    case IR::Opcode::A32WriteMemory32:
    case IR::Opcode::A32WriteMemory64:
    case IR::Opcode::A64WriteMemory32:
    case IR::Opcode::A64WriteMemory64:
        return {conf.page_table_pointer ? FprUse::Either : FprUse::None, third_arg};
    case IR::Opcode::ZeroExtendLongToQuad:
        return {FprUse::Clean};
    case IR::Opcode::ConditionalSelect32:
    case IR::Opcode::ConditionalSelect64:
        return {inst.host_state.wants_fpr ? FprUse::Wanted : FprUse::None};
    case IR::Opcode::Identity:
    case IR::Opcode::ZeroExtendWordToLong: {
        // It stays in the same register
        const auto& state = inst.host_state;
        if (state.fpr_uses != inst.UseCount()) {
            return {FprUse::None};
        }
        if (inst.GetOpcode() == IR::Opcode::ZeroExtendWordToLong || state.wants_clean_fpr) {
            return {state.wants_fpr ? FprUse::Clean : FprUse::None};
        }
        return {state.wants_fpr ? FprUse::Wanted : FprUse::Either};
    }
    default:
        return {FprUse::None};
    }
}

/// Moving a value between the register files takes as long as several additions
void PlanFprUses(IR::Block& block, const EmitConfig& conf) {
    for (auto iter = block.rbegin(); iter != block.rend(); ++iter) {
        const IR::Inst& inst = *iter;
        const auto [use, args] = GetFprUses(inst, conf);
        if (use == FprUse::None) {
            continue;
        }
        for (size_t i = 0; i < inst.NumArgs(); i++) {
            const IR::Value arg = inst.GetArg(i);
            if ((args & (1u << i)) == 0 || arg.IsImmediate() || (arg.GetType() != IR::Type::U32 && arg.GetType() != IR::Type::U64)) {
                continue;
            }
            auto& state = arg.GetInst()->host_state;
            state.fpr_uses++;
            state.wants_fpr |= use != FprUse::Either;
            state.wants_clean_fpr |= use == FprUse::Clean;
        }
    }
}

/// The size of the accesses that are grouped
size_t GetGroupedAccessSize(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::A32ReadMemory32:
    case IR::Opcode::A64ReadMemory32:
    case IR::Opcode::A32WriteMemory32:
    case IR::Opcode::A64WriteMemory32:
        return 4;
    case IR::Opcode::A32ReadMemory64:
    case IR::Opcode::A64ReadMemory64:
    case IR::Opcode::A32WriteMemory64:
    case IR::Opcode::A64WriteMemory64:
        return 8;
    case IR::Opcode::A64ReadMemory128:
    case IR::Opcode::A64WriteMemory128:
        return 16;
    default:
        return 0;
    }
}

/// Whether an access may be emitted on the other side of it
bool IsIndependentOfAccesses(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::Identity:
    case IR::Opcode::Add32:
    case IR::Opcode::Add64:
    case IR::Opcode::A32GetRegister:
    case IR::Opcode::A32SetRegister:
    case IR::Opcode::A64GetW:
    case IR::Opcode::A64GetX:
    case IR::Opcode::A64GetS:
    case IR::Opcode::A64GetD:
    case IR::Opcode::A64GetQ:
    case IR::Opcode::VectorGetElement32:
    case IR::Opcode::VectorGetElement64:
        return true;
    default:
        return false;
    }
}

struct AccessAddress {
    const IR::Inst* base;
    u64 offset;
};

AccessAddress GetAccessAddress(const IR::Inst& access) {
    IR::Value value = access.GetArg(1);
    u64 offset = 0;
    while (!value.IsImmediate()) {
        const IR::Inst* inst = value.GetInst();
        if (inst->GetOpcode() == IR::Opcode::Identity) {
            value = inst->GetArg(0);
        } else if ((inst->GetOpcode() == IR::Opcode::Add32 || inst->GetOpcode() == IR::Opcode::Add64) && inst->GetArg(1).IsImmediate() && inst->GetArg(2).IsImmediate()) {
            offset += inst->GetArg(1).GetImmediateAsU64() + inst->GetArg(2).GetImmediateAsU64();
            value = inst->GetArg(0);
        } else if ((inst->GetOpcode() == IR::Opcode::Sub32 || inst->GetOpcode() == IR::Opcode::Sub64) && inst->GetArg(1).IsImmediate() && inst->GetArg(2).IsImmediate()) {
            offset += ~inst->GetArg(1).GetImmediateAsU64() + inst->GetArg(2).GetImmediateAsU64();
            value = inst->GetArg(0);
        } else {
            return {inst, offset};
        }
    }
    return {nullptr, offset + value.GetImmediateAsU64()};
}

/// The loads of a group go to the first one of them, the stores to the last one, where all values are there
void PlanAccessGroups(EmitContext& ctx) {
    const EmitConfig& conf = ctx.conf;
    if (!conf.page_table_pointer || conf.fastmem_pointer || !conf.only_detect_misalignment_via_page_table_on_page_boundary) {
        return;
    }

    using Emission = IR::Inst::HostState::Emission;

    for (auto iter = ctx.block.begin(); iter != ctx.block.end(); ++iter) {
        IR::Inst& first = *iter;
        const size_t size = GetGroupedAccessSize(first);
        if (size == 0 || first.host_state.emission != Emission::Normal || !(conf.detect_misaligned_access_via_page_table & (size * 8))) {
            continue;
        }
        const bool is_write = first.IsMemoryWrite();
        const size_t acc_type_index = is_write ? 3 : 2;
        const auto is_ordered = [&](const IR::Inst& inst) {
            const IR::AccType acc_type = inst.GetArg(acc_type_index).GetAccType();
            return acc_type == IR::AccType::ORDERED || acc_type == IR::AccType::ORDEREDRW || acc_type == IR::AccType::LIMITEDORDERED;
        };
        if (is_ordered(first)) {
            continue;
        }

        const AccessAddress start = GetAccessAddress(first);
        const u64 address_mask = first.GetArg(1).GetType() == IR::Type::U32 ? 0xffff'ffff : ~u64(0);

        std::vector<IR::Inst*> group{&first};
        for (auto next = std::next(iter); next != ctx.block.end() && group.size() < max_accesses_of_group; ++next) {
            if (next->GetOpcode() != first.GetOpcode()) {
                if (!IsIndependentOfAccesses(next->GetOpcode())) {
                    break;
                }
                continue;
            }
            const AccessAddress address = GetAccessAddress(*next);
            if (next->GetArg(0).GetU64() != first.GetArg(0).GetU64() || is_ordered(*next) || address.base != start.base || ((address.offset - start.offset) & address_mask) != group.size() * size) {
                break;
            }
            group.push_back(&*next);
        }
        if (group.size() == 1) {
            continue;
        }

        for (IR::Inst* inst : group) {
            inst->host_state.emission = is_write ? Emission::Later : Emission::Done;
            const IR::Value address = inst->GetArg(1);
            if (inst != &first && !address.IsImmediate() && address.GetInst() != start.base && address.GetInst()->UseCount() == 1 && !address.GetInst()->HasAssociatedPseudoOperation()) {
                address.GetInst()->host_state.emission = Emission::Unneeded;
            }
        }
        IR::Inst* leader = is_write ? group.back() : &first;
        leader->host_state.emission = Emission::Leader;
        leader->host_state.group = static_cast<u32>(ctx.access_groups.size());
        ctx.access_groups.push_back(std::move(group));
    }
}

}  // namespace

EmittedBlockInfo EmitArm64(oaknut::CodeGenerator& code, IR::Block& block, const EmitConfig& conf, FastmemManager& fastmem_manager) {
    if (conf.very_verbose_debugging_output) {
        std::puts(IR::DumpBlock(block).c_str());
    }

    EmittedBlockInfo ebi;

    PlanFprUses(block, conf);

    FpsrManager fpsr_manager{code, conf.state_fpsr_offset, conf.descriptor_to_fpcr(block.Location())};
    RegAlloc reg_alloc{code, fpsr_manager, GPR_ORDER, FPR_ORDER};
    EmitContext ctx{block, reg_alloc, conf, ebi, fpsr_manager, fastmem_manager, {}, {}};

    PlanAccessGroups(ctx);

    ebi.entry_point = code.xptr<CodePtr>();

    if (ctx.block.GetCondition() == IR::Cond::AL) {
        ASSERT(!ctx.block.HasConditionFailedLocation());
    } else {
        ASSERT(ctx.block.HasConditionFailedLocation());
        oaknut::Label pass;

        pass = conf.emit_cond(code, ctx, ctx.block.GetCondition());
        EmitAddCycles(code, ctx, ctx.block.ConditionFailedCycleCount());
        conf.emit_condition_failed_terminal(code, ctx);

        code.l(pass);
    }

    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst* inst = &*iter;

        switch (inst->host_state.emission) {
        case IR::Inst::HostState::Emission::Done:
        case IR::Inst::HostState::Emission::Unneeded:
            reg_alloc.GetArgumentInfo(inst);  // these are its uses nevertheless
            reg_alloc.UpdateAllUses();
            continue;
        case IR::Inst::HostState::Emission::Later:
            continue;
        default:
            break;
        }

        switch (inst->GetOpcode()) {
#define OPCODE(name, type, ...)                    \
    case IR::Opcode::name:                         \
        EmitIR<IR::Opcode::name>(code, ctx, inst); \
        break;
#define A32OPC(name, type, ...)                         \
    case IR::Opcode::A32##name:                         \
        EmitIR<IR::Opcode::A32##name>(code, ctx, inst); \
        break;
#define A64OPC(name, type, ...)                         \
    case IR::Opcode::A64##name:                         \
        EmitIR<IR::Opcode::A64##name>(code, ctx, inst); \
        break;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
        default:
            ASSERT_FALSE("Invalid opcode: {}", inst->GetOpcode());
            break;
        }

        reg_alloc.UpdateAllUses();
#ifndef NDEBUG
        reg_alloc.AssertAllUnlocked();
#endif

        if (conf.very_verbose_debugging_output) {
            EmitVerboseDebuggingOutput(code, ctx);
        }
    }

    fpsr_manager.EndBlock();

    reg_alloc.AssertNoMoreUses();

    EmitAddCycles(code, ctx, block.CycleCount());
    conf.emit_terminal(code, ctx);
    code.BRK(0);

    for (const auto& deferred_emit : ctx.deferred_emits) {
        deferred_emit();
    }
    code.BRK(0);

    ebi.size = code.xptr<CodePtr>() - ebi.entry_point;
    return ebi;
}

void EmitLoadStateFlags(oaknut::CodeGenerator& code, EmitContext& ctx) {
    if (ctx.reg_alloc.HasStateFlags()) {
        return;
    }
    ctx.reg_alloc.SpillFlags();
    code.LDR(Wscratch0, Xstate, ctx.conf.state_nzcv_offset);
    code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
    ctx.reg_alloc.SetHasStateFlags(true);
}

void EmitPreludeCall(oaknut::CodeGenerator& code, EmitContext& ctx, LinkTarget link_target) {
    const void* function = ctx.conf.prelude_functions[link_target];
    ASSERT(function);

    switch (link_target) {
    case LinkTarget::ReturnToDispatcher:
    case LinkTarget::FastDispatch:
    case LinkTarget::ReturnFromRunCode:
        code.B(function);
        break;
    default:
        code.BL(function);
        break;
    }
}

void EmitBlockLinkRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, const IR::LocationDescriptor& descriptor, BlockRelocationType type) {
    ctx.ebi.block_relocations.emplace_back(BlockRelocation{code.xptr<CodePtr>() - ctx.ebi.entry_point, type, descriptor});
    switch (type) {
    case BlockRelocationType::Branch:
        code.NOP();
        break;
    case BlockRelocationType::MoveToScratch1:
        code.BRK(0);
        code.NOP();
        break;
    default:
        UNREACHABLE();
    }
}

}  // namespace Dynarmic::Backend::Arm64
