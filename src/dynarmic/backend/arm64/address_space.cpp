/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <utility>

#include <mcl/bit_cast.hpp>
#include <mcl/scope_exit.hpp>

#include "dynarmic/backend/arm64/a64_address_space.h"
#include "dynarmic/backend/arm64/a64_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/emit_arm64_memory.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/llvm_disassemble.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::Arm64 {

/// Instructions are at even addresses. The bits above those of the index are mixed in, as libraries look alike.
constexpr size_t fast_dispatch_hash_shift = 16;

/// The most a BlockRelocation takes: ADRL is two instructions
constexpr size_t max_link_size = 8;

AddressSpace::AddressSpace(size_t code_cache_size, std::function<void()> request_clear)
        : code_cache_size(code_cache_size)
        , request_clear(std::move(request_clear))
        , mem(code_cache_size)
        , code(mem.ptr(), mem.ptr())
        , fast_dispatch_table(static_cast<FastDispatchEntry*>(std::calloc(fast_dispatch_table_size, sizeof(FastDispatchEntry))), &std::free)
        , fastmem_manager(exception_handler) {
    ASSERT_MSG(code_cache_size <= 128 * 1024 * 1024, "code_cache_size > 128 MiB not currently supported");

    exception_handler.Register(mem, code_cache_size);
    exception_handler.SetFastmemCallback([this](u64 host_pc) {
        return FastmemCallback(host_pc);
    });
}

AddressSpace::~AddressSpace() = default;

CodePtr AddressSpace::Get(IR::LocationDescriptor descriptor) {
    if (const auto iter = targets.find(descriptor); iter != targets.end() && iter->second.entry_offset) {
        return GetCode(iter->second.entry_offset);
    }
    return nullptr;
}

u32 AddressSpace::GetCodeOffset(CodePtr ptr) const {
    return static_cast<u32>(ptr - reinterpret_cast<CodePtr>(mem.ptr()));
}

CodePtr AddressSpace::GetCode(u32 code_offset) const {
    return reinterpret_cast<CodePtr>(mem.ptr()) + code_offset;
}

const AddressSpace::EmittedBlock* AddressSpace::FindBlock(CodePtr host_pc) const {
    const auto iter = std::upper_bound(emitted_blocks.begin(), emitted_blocks.end(), host_pc, [](CodePtr pc, const EmittedBlock& block) { return pc < block.entry_point; });
    // upper_bound locates the first value greater than host_pc, so the block is the one before
    return iter != emitted_blocks.begin() ? &*std::prev(iter) : nullptr;
}

std::optional<IR::LocationDescriptor> AddressSpace::ReverseGetLocation(CodePtr host_pc) {
    if (const EmittedBlock* block = FindBlock(host_pc)) {
        return block->location;
    }
    return std::nullopt;
}

CodePtr AddressSpace::ReverseGetEntryPoint(CodePtr host_pc) {
    if (const EmittedBlock* block = FindBlock(host_pc)) {
        return block->entry_point;
    }
    return nullptr;
}

CodePtr AddressSpace::GetOrEmit(IR::LocationDescriptor descriptor) {
    if (CodePtr block_entry = Get(descriptor)) {
        return block_entry;
    }

    const TranslationScope translating{true};
    return Emit(GenerateIR(descriptor));
}

bool AddressSpace::IsFull() {
    return GetRemainingSize() < 1024 * 1024;
}

CodePtr AddressSpace::GetNext(IR::LocationDescriptor descriptor) {
    if (IsFull()) {
        request_clear();
        return reinterpret_cast<CodePtr>(prelude_info.return_from_run_code);
    }
    const CodePtr next = translation_failure.Catch([&] { return GetOrEmit(descriptor); });
    if (!next) {
        return reinterpret_cast<CodePtr>(prelude_info.return_from_run_code);
    }
    GetFastDispatchEntry(descriptor) = {~descriptor.Value(), next};
    return next;
}

AddressSpace::FastDispatchEntry& AddressSpace::GetFastDispatchEntry(IR::LocationDescriptor descriptor) const {
    const u64 location = descriptor.Value();
    return fast_dispatch_table[((location ^ (location >> fast_dispatch_hash_shift)) >> 1) % fast_dispatch_table_size];
}

void AddressSpace::InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors) {
    UnprotectCodeMemory();

    for (const auto& descriptor : descriptors) {
        if (!Get(descriptor)) {
            continue;
        }

        // Unlink before removal because InvalidateBasicBlocks can be called within a fastmem callback,
        // and the currently executing block may have references to itself which need to be unlinked.
        RelinkForDescriptor(descriptor, nullptr);
        if (FastDispatchEntry& entry = GetFastDispatchEntry(descriptor); entry.not_location == ~descriptor.Value()) {
            entry = {};
        }

        targets[descriptor].entry_offset = 0;
    }

    SynchronizeWrittenCode();
    ProtectCodeMemory();
}

void AddressSpace::ClearCache() {
    targets.clear();
    block_links.clear();
    emitted_blocks.clear();
    fastmem_patches.clear();
    std::fill_n(fast_dispatch_table.get(), fast_dispatch_table_size, FastDispatchEntry{});
    code.set_offset(prelude_info.end_of_prelude);
}

void AddressSpace::DumpDisassembly() const {
    for (u32* ptr = mem.ptr(); ptr < code.xptr<u32*>(); ptr++) {
        std::printf("%s", Common::DisassembleAArch64(*ptr, mcl::bit_cast<u64>(ptr)).c_str());
    }
}

size_t AddressSpace::GetRemainingSize() {
    return code_cache_size - static_cast<size_t>(code.offset());
}

CodePtr AddressSpace::Emit(IR::Block block) {
    UnprotectCodeMemory();
    SCOPE_FAIL {
        ProtectCodeMemory();
    };

    const EmittedBlockInfo block_info = EmitArm64(code, block, GetEmitConfig(), fastmem_manager);
    emitted_blocks.push_back({block.Location(), block_info.entry_point});
    for (const auto& [ptr_offset, patch_info] : block_info.fastmem_patch_info) {
        fastmem_patches.insert_or_assign(block_info.entry_point + ptr_offset, patch_info);
    }

    ASSERT(!Get(block.Location()));
    targets[block.Location()].entry_offset = GetCodeOffset(block_info.entry_point);

    Link(block_info);
    RelinkForDescriptor(block.Location(), block_info.entry_point);

    written_code.emplace_back(block_info.entry_point, block_info.size);
    SynchronizeWrittenCode();
    ProtectCodeMemory();

    RegisterNewBasicBlock(block, block_info);

    return block_info.entry_point;
}

void AddressSpace::EmitWrappedAccesses(const EmitConfig& conf, oaknut::Label& return_from_run_code) {
    prelude_info.wrapped_read_memory_8 = EmitWrappedReadMemory<8>(code, conf, prelude_info.read_memory_8, return_from_run_code);
    prelude_info.wrapped_read_memory_16 = EmitWrappedReadMemory<16>(code, conf, prelude_info.read_memory_16, return_from_run_code);
    prelude_info.wrapped_read_memory_32 = EmitWrappedReadMemory<32>(code, conf, prelude_info.read_memory_32, return_from_run_code);
    prelude_info.wrapped_read_memory_64 = EmitWrappedReadMemory<64>(code, conf, prelude_info.read_memory_64, return_from_run_code);
    prelude_info.wrapped_write_memory_8 = EmitWrappedWriteMemory<8>(code, conf, prelude_info.write_memory_8, return_from_run_code);
    prelude_info.wrapped_write_memory_16 = EmitWrappedWriteMemory<16>(code, conf, prelude_info.write_memory_16, return_from_run_code);
    prelude_info.wrapped_write_memory_32 = EmitWrappedWriteMemory<32>(code, conf, prelude_info.write_memory_32, return_from_run_code);
    prelude_info.wrapped_write_memory_64 = EmitWrappedWriteMemory<64>(code, conf, prelude_info.write_memory_64, return_from_run_code);
    prelude_info.wrapped_exclusive_write_memory_8 = EmitWrappedExclusiveWriteMemory(code, conf, prelude_info.exclusive_write_memory_8, return_from_run_code);
    prelude_info.wrapped_exclusive_write_memory_16 = EmitWrappedExclusiveWriteMemory(code, conf, prelude_info.exclusive_write_memory_16, return_from_run_code);
    prelude_info.wrapped_exclusive_write_memory_32 = EmitWrappedExclusiveWriteMemory(code, conf, prelude_info.exclusive_write_memory_32, return_from_run_code);
    prelude_info.wrapped_exclusive_write_memory_64 = EmitWrappedExclusiveWriteMemory(code, conf, prelude_info.exclusive_write_memory_64, return_from_run_code);
}

void* AddressSpace::EmitFastDispatch(bool enable_cycle_counting) {
    using namespace oaknut::util;

    static_assert(sizeof(FastDispatchEntry) == 16 && offsetof(FastDispatchEntry, entry_point) == 8);

    oaknut::Label miss;

    void* target = code.xptr<void*>();
    code.LDR(Wscratch0, Xhalt);
    code.CBNZ(Wscratch0, miss);
    if (enable_cycle_counting) {
        code.CMP(Xticks, 0);
        code.B(LE, miss);
    }

    code.MOV(X1, mcl::bit_cast<u64>(fast_dispatch_table.get()));
    code.EOR(X2, X0, X0, LSR, fast_dispatch_hash_shift);
    code.AND(X2, X2, (fast_dispatch_table_size - 1) << 1);
    code.ADD(X1, X1, X2, LSL, 3);
    code.LDP(X2, X3, X1);
    code.EON(X2, X2, X0);
    code.CBNZ(X2, miss);
    code.BR(X3);

    code.l(miss);
    code.B(prelude_info.return_to_dispatcher);
    return target;
}

void* AddressSpace::EmitFindStackRange(const EmitConfig& conf) {
    using namespace oaknut::util;

    constexpr size_t page_bits = 12;
    constexpr u64 page_size = u64(1) << page_bits;
    constexpr int max_pages = 8;  // in each direction
    const u64 page_index_mask = (u64(1) << (conf.page_table_address_space_bits - page_bits)) - 1;

    oaknut::Label none, done;

    void* target = code.xptr<void*>();
    code.STP(X0, X1, SP, PRE_INDEXED, -48);
    code.STP(X2, X3, SP, 16);
    code.STP(X4, X5, SP, 32);

    // X0 = the entry of a page, when it is the same one for reads and writes. Xscratch1 = the index of the page
    const auto load_entry = [&](oaknut::Label& not_found) {
        code.LDR(X0, Xpagetable, Xscratch1, LSL, 3);
        if (conf.separate_page_table_for_writes) {
            code.LDR(X1, Xwritepagetable, Xscratch1, LSL, 3);
            code.CMP(X0, X1);
            code.B(NE, not_found);
        }
        if (conf.page_table_pointer_mask_bits != 0) {
            code.AND(X0, X0, ~u64(0) << conf.page_table_pointer_mask_bits);
        }
        code.CBZ(X0, not_found);
    };

    if (conf.ignore_top_byte) {
        code.UBFX(X2, Xscratch0, page_bits, 56 - page_bits);
    } else {
        code.LSR(X2, Xscratch0, page_bits);
    }
    if (conf.silently_mirror_page_table) {
        code.AND(X2, X2, page_index_mask);
    } else {
        code.TST(X2, ~page_index_mask);
        code.B(NE, none);
    }

    code.MOV(Xscratch1, X2);
    load_entry(none);
    code.MOV(Xstackhost, X0);
    code.AND(Xstackstart, Xscratch0, ~(page_size - 1));
    code.MOV(Xstacklimit, page_size);

    oaknut::Label down, down_end, up, up_end;

    code.MOV(W4, max_pages);
    code.l(down);
    code.CBZ(Xscratch1, down_end);
    code.SUB(Xscratch1, Xscratch1, 1);
    load_entry(down_end);
    code.SUB(X3, Xstackhost, page_size);
    code.CMP(X0, X3);
    code.B(NE, down_end);
    code.MOV(Xstackhost, X3);
    code.SUB(Xstackstart, Xstackstart, page_size);
    code.ADD(Xstacklimit, Xstacklimit, page_size);
    code.SUB(W4, W4, 1);
    code.CBNZ(W4, down);
    code.l(down_end);

    code.MOV(Xscratch1, X2);
    code.MOV(W4, max_pages);
    code.l(up);
    code.ADD(Xscratch1, Xscratch1, 1);
    code.TST(Xscratch1, ~page_index_mask);
    code.B(NE, up_end);
    load_entry(up_end);
    code.ADD(X3, Xstackhost, Xstacklimit);
    code.CMP(X0, X3);
    code.B(NE, up_end);
    code.ADD(Xstacklimit, Xstacklimit, page_size);
    code.SUB(W4, W4, 1);
    code.CBNZ(W4, up);
    code.l(up_end);

    // Any access that starts below the limit ends within the range
    code.SUB(Xstacklimit, Xstacklimit, max_stack_access_size - 1);
    code.B(done);

    code.l(none);
    EmitForgetStackRange(code);
    code.l(done);
    code.LDP(X4, X5, SP, 32);
    code.LDP(X2, X3, SP, 16);
    code.LDP(X0, X1, SP, POST_INDEXED, 48);
    code.SUB(Xscratch0, Xscratch0, Xstackstart);
    code.CMP(Xscratch0, Xstacklimit);
    code.RET();
    return target;
}

void AddressSpace::Link(const EmittedBlockInfo& block_info) {
    using namespace oaknut;
    using namespace oaknut::util;

    for (auto [ptr_offset, target] : block_info.relocations) {
        CodeGenerator c{mem.ptr(), mem.ptr()};
        c.set_xptr(reinterpret_cast<u32*>(block_info.entry_point + ptr_offset));

        switch (target) {
        case LinkTarget::ReturnToDispatcher:
            c.B(prelude_info.return_to_dispatcher);
            break;
        case LinkTarget::FastDispatch:
            c.B(prelude_info.fast_dispatch);
            break;
        case LinkTarget::FindStackRange:
            c.BL(prelude_info.find_stack_range);
            break;
        case LinkTarget::ReturnFromRunCode:
            c.B(prelude_info.return_from_run_code);
            break;
        case LinkTarget::ReadMemory8:
            c.BL(prelude_info.read_memory_8);
            break;
        case LinkTarget::ReadMemory16:
            c.BL(prelude_info.read_memory_16);
            break;
        case LinkTarget::ReadMemory32:
            c.BL(prelude_info.read_memory_32);
            break;
        case LinkTarget::ReadMemory64:
            c.BL(prelude_info.read_memory_64);
            break;
        case LinkTarget::ReadMemory128:
            c.BL(prelude_info.read_memory_128);
            break;
        case LinkTarget::WrappedReadMemory8:
            c.BL(prelude_info.wrapped_read_memory_8);
            break;
        case LinkTarget::WrappedReadMemory16:
            c.BL(prelude_info.wrapped_read_memory_16);
            break;
        case LinkTarget::WrappedReadMemory32:
            c.BL(prelude_info.wrapped_read_memory_32);
            break;
        case LinkTarget::WrappedReadMemory64:
            c.BL(prelude_info.wrapped_read_memory_64);
            break;
        case LinkTarget::WrappedReadMemory128:
            c.BL(prelude_info.wrapped_read_memory_128);
            break;
        case LinkTarget::ExclusiveReadMemory8:
            c.BL(prelude_info.exclusive_read_memory_8);
            break;
        case LinkTarget::ExclusiveReadMemory16:
            c.BL(prelude_info.exclusive_read_memory_16);
            break;
        case LinkTarget::ExclusiveReadMemory32:
            c.BL(prelude_info.exclusive_read_memory_32);
            break;
        case LinkTarget::ExclusiveReadMemory64:
            c.BL(prelude_info.exclusive_read_memory_64);
            break;
        case LinkTarget::ExclusiveReadMemory128:
            c.BL(prelude_info.exclusive_read_memory_128);
            break;
        case LinkTarget::WriteMemory8:
            c.BL(prelude_info.write_memory_8);
            break;
        case LinkTarget::WriteMemory16:
            c.BL(prelude_info.write_memory_16);
            break;
        case LinkTarget::WriteMemory32:
            c.BL(prelude_info.write_memory_32);
            break;
        case LinkTarget::WriteMemory64:
            c.BL(prelude_info.write_memory_64);
            break;
        case LinkTarget::WriteMemory128:
            c.BL(prelude_info.write_memory_128);
            break;
        case LinkTarget::WrappedWriteMemory8:
            c.BL(prelude_info.wrapped_write_memory_8);
            break;
        case LinkTarget::WrappedWriteMemory16:
            c.BL(prelude_info.wrapped_write_memory_16);
            break;
        case LinkTarget::WrappedWriteMemory32:
            c.BL(prelude_info.wrapped_write_memory_32);
            break;
        case LinkTarget::WrappedWriteMemory64:
            c.BL(prelude_info.wrapped_write_memory_64);
            break;
        case LinkTarget::WrappedWriteMemory128:
            c.BL(prelude_info.wrapped_write_memory_128);
            break;
        case LinkTarget::ExclusiveWriteMemory8:
            c.BL(prelude_info.exclusive_write_memory_8);
            break;
        case LinkTarget::ExclusiveWriteMemory16:
            c.BL(prelude_info.exclusive_write_memory_16);
            break;
        case LinkTarget::ExclusiveWriteMemory32:
            c.BL(prelude_info.exclusive_write_memory_32);
            break;
        case LinkTarget::ExclusiveWriteMemory64:
            c.BL(prelude_info.exclusive_write_memory_64);
            break;
        case LinkTarget::ExclusiveWriteMemory128:
            c.BL(prelude_info.exclusive_write_memory_128);
            break;
        case LinkTarget::WrappedExclusiveWriteMemory8:
            c.BL(prelude_info.wrapped_exclusive_write_memory_8);
            break;
        case LinkTarget::WrappedExclusiveWriteMemory16:
            c.BL(prelude_info.wrapped_exclusive_write_memory_16);
            break;
        case LinkTarget::WrappedExclusiveWriteMemory32:
            c.BL(prelude_info.wrapped_exclusive_write_memory_32);
            break;
        case LinkTarget::WrappedExclusiveWriteMemory64:
            c.BL(prelude_info.wrapped_exclusive_write_memory_64);
            break;
        case LinkTarget::WrappedExclusiveWriteMemory128:
            c.BL(prelude_info.wrapped_exclusive_write_memory_128);
            break;
        case LinkTarget::CallSVC:
            c.BL(prelude_info.call_svc);
            break;
        case LinkTarget::ExceptionRaised:
            c.BL(prelude_info.exception_raised);
            break;
        case LinkTarget::InterpreterFallback:
            c.BL(prelude_info.interpreter_fallback);
            break;
        case LinkTarget::InstructionSynchronizationBarrierRaised:
            c.BL(prelude_info.isb_raised);
            break;
        case LinkTarget::InstructionCacheOperationRaised:
            c.BL(prelude_info.ic_raised);
            break;
        case LinkTarget::DataCacheOperationRaised:
            c.BL(prelude_info.dc_raised);
            break;
        case LinkTarget::GetCNTPCT:
            c.BL(prelude_info.get_cntpct);
            break;
        case LinkTarget::AddTicks:
            c.BL(prelude_info.add_ticks);
            break;
        case LinkTarget::GetTicksRemaining:
            c.BL(prelude_info.get_ticks_remaining);
            break;
        default:
            ASSERT_FALSE("Invalid relocation target");
        }
    }

    for (const BlockRelocation& relocation : block_info.block_relocations) {
        const CodePtr link = block_info.entry_point + relocation.code_offset;
        LinkBlock(link, relocation.type, Get(relocation.target));

        u32& last_link = targets[relocation.target].last_link;
        block_links.push_back({GetCodeOffset(link), relocation.type, last_link});
        last_link = static_cast<u32>(block_links.size() - 1);
    }
}

void AddressSpace::LinkBlock(CodePtr link, BlockRelocationType type, CodePtr target_ptr) {
    using namespace oaknut;
    using namespace oaknut::util;

    CodeGenerator c{mem.ptr(), mem.ptr()};
    c.set_xptr(reinterpret_cast<u32*>(link));

    switch (type) {
    case BlockRelocationType::Branch:
        if (target_ptr) {
            c.B((void*)target_ptr);
        } else {
            c.NOP();
        }
        break;
    case BlockRelocationType::MoveToScratch1:
        if (target_ptr) {
            c.ADRL(Xscratch1, (void*)target_ptr);
        } else {
            c.ADRL(Xscratch1, prelude_info.return_to_dispatcher);
        }
        break;
    default:
        ASSERT_FALSE("Invalid BlockRelocationType");
    }
}

void AddressSpace::RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr) {
    const auto iter = targets.find(target_descriptor);
    if (iter == targets.end()) {
        return;
    }

    for (u32 index = iter->second.last_link; index != no_link; index = block_links[index].previous) {
        const BlockLink& block_link = block_links[index];
        const CodePtr link = GetCode(block_link.code_offset);
        LinkBlock(link, block_link.type, target_ptr);
        written_code.emplace_back(link, max_link_size);
    }
}

void AddressSpace::SynchronizeWrittenCode() {
#if defined(__APPLE__) || defined(_WIN32)
    for (const auto& [ptr, size] : written_code) {
        mem.invalidate(reinterpret_cast<u32*>(ptr), size);
    }
#else
    // The smallest of all processors that this has run on, which may differ
    static size_t icache_line_size = 0x10000;
    static size_t dcache_line_size = 0x10000;

    u64 ctr;
    asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
    icache_line_size = std::min<size_t>(icache_line_size, 4 << (ctr & 0xf));
    dcache_line_size = std::min<size_t>(dcache_line_size, 4 << ((ctr >> 16) & 0xf));

    const auto for_each_line = [this](size_t line_size, auto&& action) {
        for (const auto& [ptr, size] : written_code) {
            const u64 end = mcl::bit_cast<u64>(ptr) + size;
            for (u64 line = mcl::bit_cast<u64>(ptr) & ~u64(line_size - 1); line < end; line += line_size) {
                action(line);
            }
        }
    };

    for_each_line(dcache_line_size, [](u64 line) { asm volatile("dc cvau, %0" : : "r"(line) : "memory"); });
    asm volatile("dsb ish" : : : "memory");
    for_each_line(icache_line_size, [](u64 line) { asm volatile("ic ivau, %0" : : "r"(line) : "memory"); });
    asm volatile("dsb ish\nisb" : : : "memory");
#endif
    written_code.clear();
}

FakeCall AddressSpace::FastmemCallback(u64 host_pc) {
    {
        const auto patch_entry = fastmem_patches.find(mcl::bit_cast<CodePtr>(host_pc));
        if (patch_entry == fastmem_patches.end()) {
            goto fail;
        }

        const auto fc = patch_entry->second.fc;

        if (patch_entry->second.recompile) {
            const auto marker = patch_entry->second.marker;
            fastmem_manager.MarkDoNotFastmem(marker);
            InvalidateBasicBlocks({std::get<0>(marker)});
        }

        return fc;
    }

fail:
    fmt::print("dynarmic: Segfault happened within JITted code at host_pc = {:016x}\n", host_pc);
    fmt::print("Segfault wasn't at a fastmem patch location!\n");
    ASSERT_FALSE("segfault");
}

}  // namespace Dynarmic::Backend::Arm64
