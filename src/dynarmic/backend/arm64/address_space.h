/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <mcl/stdint.hpp>
#include <oaknut/code_block.hpp>
#include <oaknut/oaknut.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/backend/translation.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::Arm64 {

class AddressSpace {
public:
    /// @param request_clear is called when the address space is full, and halts the run
    AddressSpace(size_t code_cache_size, std::function<void()> request_clear);
    virtual ~AddressSpace();

    virtual IR::Block GenerateIR(IR::LocationDescriptor) const = 0;

    CodePtr Get(IR::LocationDescriptor descriptor);

    // Returns "most likely" LocationDescriptor assocated with the emitted code at that location
    std::optional<IR::LocationDescriptor> ReverseGetLocation(CodePtr host_pc);

    // Returns "most likely" entry_point associated with the emitted code at that location
    CodePtr ReverseGetEntryPoint(CodePtr host_pc);

    CodePtr GetOrEmit(IR::LocationDescriptor descriptor);

    /// Whether there may be no room for another block
    bool IsFull();

    void InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors);

    void ClearCache();

    void DumpDisassembly() const;

    TranslationFailure& GetTranslationFailure() {
        return translation_failure;
    }

protected:
    virtual EmitConfig GetEmitConfig() = 0;
    virtual void RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo& block_info) = 0;

    void ProtectCodeMemory() {
#if defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__APPLE__) || defined(__OpenBSD__)
        mem.protect();
#endif
    }

    void UnprotectCodeMemory() {
#if defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__APPLE__) || defined(__OpenBSD__)
        mem.unprotect();
#endif
    }

    /// What the dispatcher goes on with: the block, or the return from the run when there is no room for one or its translation fails
    CodePtr GetNext(IR::LocationDescriptor descriptor);

    size_t GetRemainingSize();
    CodePtr Emit(IR::Block ir_block);
    /// The wrapped functions of the prelude for up to 64 bits, which need the others for the same accesses
    void EmitWrappedAccesses(const EmitConfig& conf, oaknut::Label& return_from_run_code);
    /// Goes on with the block at the location in X0, which is the one of the state. Needs the two returns of the prelude.
    void* EmitFastDispatch(bool enable_cycle_counting);

    /// Fills the registers of the range of the stack for the address of the guest in Xscratch0, and compares its offset from the start,
    /// which goes to Xscratch0, with the limit. Changes nothing else but Xscratch1, Xscratch2 and NZCV.
    void* EmitFindStackRange(const EmitConfig& conf);

    void Link(const EmittedBlockInfo& block_info);
    void LinkBlock(CodePtr link, BlockRelocationType type, CodePtr target_ptr);
    /// Adds the code that it changes to written_code
    void RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr);
    /// Makes written_code visible to instruction fetches
    void SynchronizeWrittenCode();

    FakeCall FastmemCallback(u64 host_pc);

    const size_t code_cache_size;
    const std::function<void()> request_clear;
    oaknut::CodeBlock mem;
    oaknut::CodeGenerator code;

    struct EmittedBlock {
        IR::LocationDescriptor location;
        CodePtr entry_point;
    };

    /// The block that has the emitted code at that address or is the last one before it, null without one
    const EmittedBlock* FindBlock(CodePtr host_pc) const;

    // There are tens of thousands of blocks, so what is kept for each of them is small: the code is given by its offset.

    /// A place in the code that goes to a location
    struct BlockLink {
        u32 code_offset;
        BlockRelocationType type;
        /// The one before it that goes to the same location
        u32 previous;
    };
    static constexpr u32 no_link = ~u32(0);

    struct Target {
        /// Zero, where the prelude is, when the location has no block
        u32 entry_offset = 0;
        u32 last_link = no_link;
    };

    u32 GetCodeOffset(CodePtr ptr) const;
    CodePtr GetCode(u32 code_offset) const;

    // A IR::LocationDescriptor will have one current block.
    // However, there can be multiple others which are older, previously invalidated blocks. Their links are still here.
    tsl::robin_map<IR::LocationDescriptor, Target> targets;
    std::deque<BlockLink> block_links;
    // In the order of their entry points, as each block comes after the one emitted before it
    std::deque<EmittedBlock> emitted_blocks;
    tsl::robin_map<CodePtr, FastmemPatchInfo> fastmem_patches;

    /// Where the indirect branches go, for the code of the prelude. An entry has the complement of its location, so that the zeros of
    /// new memory are an entry for none.
    struct FastDispatchEntry {
        u64 not_location;
        CodePtr entry_point;
    };
    static constexpr size_t fast_dispatch_table_size = size_t(1) << 14;
    const std::unique_ptr<FastDispatchEntry[], decltype(&std::free)> fast_dispatch_table;

    FastDispatchEntry& GetFastDispatchEntry(IR::LocationDescriptor descriptor) const;

    // Synchronized at once, as the barriers take longer than the lines of the few instructions between them
    std::vector<std::pair<CodePtr, size_t>> written_code;

    ExceptionHandler exception_handler;
    FastmemManager fastmem_manager;
    TranslationFailure translation_failure;

    struct PreludeInfo {
        std::ptrdiff_t end_of_prelude;

        using RunCodeFuncType = HaltReason (*)(CodePtr entry_point, void* jit_state, volatile u32* halt_reason);
        RunCodeFuncType run_code;
        RunCodeFuncType step_code;
        void* return_to_dispatcher;
        void* fast_dispatch;
        void* find_stack_range;
        void* return_from_run_code;

        void* read_memory_8;
        void* read_memory_16;
        void* read_memory_32;
        void* read_memory_64;
        void* read_memory_128;
        void* wrapped_read_memory_8;
        void* wrapped_read_memory_16;
        void* wrapped_read_memory_32;
        void* wrapped_read_memory_64;
        void* wrapped_read_memory_128;
        void* exclusive_read_memory_8;
        void* exclusive_read_memory_16;
        void* exclusive_read_memory_32;
        void* exclusive_read_memory_64;
        void* exclusive_read_memory_128;
        void* write_memory_8;
        void* write_memory_16;
        void* write_memory_32;
        void* write_memory_64;
        void* write_memory_128;
        void* wrapped_write_memory_8;
        void* wrapped_write_memory_16;
        void* wrapped_write_memory_32;
        void* wrapped_write_memory_64;
        void* wrapped_write_memory_128;
        void* exclusive_write_memory_8;
        void* exclusive_write_memory_16;
        void* exclusive_write_memory_32;
        void* exclusive_write_memory_64;
        void* exclusive_write_memory_128;
        void* wrapped_exclusive_write_memory_8;
        void* wrapped_exclusive_write_memory_16;
        void* wrapped_exclusive_write_memory_32;
        void* wrapped_exclusive_write_memory_64;
        void* wrapped_exclusive_write_memory_128;

        void* call_svc;
        void* exception_raised;
        void* interpreter_fallback;
        void* dc_raised;
        void* ic_raised;
        void* isb_raised;

        void* get_cntpct;
        void* add_ticks;
        void* get_ticks_remaining;
    } prelude_info;
};

}  // namespace Dynarmic::Backend::Arm64
