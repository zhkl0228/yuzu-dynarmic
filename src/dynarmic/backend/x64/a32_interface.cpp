/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <functional>
#include <memory>

#include <boost/icl/interval_set.hpp>
#include <fmt/format.h>
#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/shared_code.h"
#include "dynarmic/backend/x64/a32_emit_x64.h"
#include "dynarmic/backend/x64/a32_jitstate.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/callback.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/backend/translation.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/common/x64_disassemble.h"
#include "dynarmic/frontend/A32/translate/a32_translate.h"
#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/location_descriptor.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::A32 {

using namespace Backend::X64;

static RunCodeCallbacks GenRunCodeCallbacks(A32::UserCallbacks* cb, CodePtr (*LookupBlock)(void* lookup_block_arg, void* jit_state), void* arg, const A32::UserConfig& conf) {
    return RunCodeCallbacks{
        std::make_unique<ArgCallback>(LookupBlock, reinterpret_cast<u64>(arg)),
        std::make_unique<ArgCallback>(Devirtualize<&A32::UserCallbacks::AddTicks>(cb)),
        std::make_unique<ArgCallback>(Devirtualize<&A32::UserCallbacks::GetTicksRemaining>(cb)),
        conf.enable_cycle_counting,
    };
}

static std::function<void(BlockOfCode&)> GenRCP(const A32::UserConfig& conf) {
    return [conf](BlockOfCode& code) {
        if (conf.page_table) {
            code.mov(code.r14, mcl::bit_cast<u64>(conf.page_table));
        }
        if (conf.fastmem_pointer) {
            code.mov(code.r13, *conf.fastmem_pointer);
        }
    };
}

static Optimization::PolyfillOptions GenPolyfillOptions(const BlockOfCode& code) {
    return Optimization::PolyfillOptions{
        .sha1 = true,
        .sha256 = !code.HasHostFeature(HostFeature::SHA),
        .vector_multiply_widen = true,
    };
}

/// A block of code with what the emitter knows of it, see SharedCode
class CodeSpace final {
public:
    CodeSpace(const UserConfig& conf, std::function<void()> request_clear)
            : conf(conf)
            , request_clear(std::move(request_clear))
            , block_of_code(GenRunCodeCallbacks(conf.callbacks, &GetNextThunk, this, conf), JitStateInfo{A32JitState{}}, conf.code_cache_size, GenRCP(conf))
            , emitter(block_of_code, conf)
            , polyfill_options(GenPolyfillOptions(block_of_code)) {}

    void SetOption(bool UserConfig::*option, bool value) { conf.*option = value; }

    /// Whether there may be no room for another block
    bool IsFull() const {
        return block_of_code.SpaceRemaining() < MINIMUM_REMAINING_CODESIZE;
    }

    void ClearCache() {
        block_of_code.ClearCache();
        emitter.ClearCache();
    }

    void InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges) {
        emitter.InvalidateCacheRanges(ranges);
    }

    CodePtr GetOrEmit(IR::LocationDescriptor descriptor) {
        if (auto block = emitter.GetBasicBlock(descriptor))
            return block->entrypoint;

        const Backend::TranslationScope translating{true};

        block_of_code.EnsureMemoryCommitted(MINIMUM_REMAINING_CODESIZE);

        IR::Block ir_block = A32::Translate(A32::LocationDescriptor{descriptor}, conf.callbacks,
                                            {.arch_version = conf.arch_version,
                                             .define_unpredictable_behaviour = conf.define_unpredictable_behaviour,
                                             .hook_hint_instructions = conf.hook_hint_instructions,
                                             .end_block_after_memory_access = conf.end_block_after_memory_access,
                                             .coprocessors = &conf.coprocessors});
        Optimization::PolyfillPass(ir_block, polyfill_options);
        Optimization::NamingPass(ir_block);
        if (conf.HasOptimization(OptimizationFlag::GetSetElimination) && !conf.check_halt_on_memory_access) {
            Optimization::A32GetSetElimination(ir_block, {.convert_nz_to_nzc = true, .keep_sets_before_memory_access = conf.keep_sets_before_memory_access});
            Optimization::DeadCodeElimination(ir_block);
        }
        if (conf.HasOptimization(OptimizationFlag::ConstProp)) {
            Optimization::A32ConstantMemoryReads(ir_block, conf.callbacks);
            Optimization::ConstantPropagation(ir_block);
            Optimization::DeadCodeElimination(ir_block);
        }
        Optimization::IdentityRemovalPass(ir_block);
#ifndef NDEBUG
        Optimization::VerificationPass(ir_block);
#endif
        return emitter.Emit(ir_block).entrypoint;
    }

    const BlockOfCode& GetBlockOfCode() const {
        return block_of_code;
    }

    Backend::TranslationFailure& GetTranslationFailure() {
        return translation_failure;
    }

private:
    static constexpr size_t MINIMUM_REMAINING_CODESIZE = 1 * 1024 * 1024;

    /// What the dispatcher goes on with: the block, or the return from the run when there is no room for one or its translation fails
    static CodePtr GetNextThunk(void* thisptr, void* jit_state) {
        CodeSpace& this_ = *static_cast<CodeSpace*>(thisptr);
        if (this_.IsFull()) {
            this_.request_clear();
            return this_.block_of_code.GetForceReturnFromRunCodeAddress();
        }
        const CodePtr next = this_.translation_failure.Catch([&] {
            return this_.GetOrEmit(IR::LocationDescriptor{static_cast<A32JitState*>(jit_state)->GetUniqueHash()});
        });
        return next ? next : this_.block_of_code.GetForceReturnFromRunCodeAddress();
    }

    UserConfig conf;
    const std::function<void()> request_clear;
    BlockOfCode block_of_code;
    A32EmitX64 emitter;
    Optimization::PolyfillOptions polyfill_options;
    Backend::TranslationFailure translation_failure;
};

struct Jit::Impl final {
    using Code = Backend::SharedCode<CodeSpace, UserConfig, u32>;

    Impl(Jit* jit_interface, std::shared_ptr<Code> shared_code)
            : jit_interface(jit_interface)
            , code(std::move(shared_code)) {
        code->AddJit(&jit_state.halt_reason);
    }

    ~Impl() {
        code->RemoveJit(&jit_state.halt_reason);
    }

    HaltReason Run() {
        return Execute([this](CodeSpace& space) {
            const CodePtr current_code_ptr = [&] {
                // RSB optimization
                const u32 new_rsb_ptr = (jit_state.rsb_ptr - 1) & A32JitState::RSBPtrMask;
                if (jit_state.GetUniqueHash() == jit_state.rsb_location_descriptors[new_rsb_ptr]) {
                    jit_state.rsb_ptr = new_rsb_ptr;
                    return reinterpret_cast<CodePtr>(jit_state.rsb_codeptrs[new_rsb_ptr]);
                }

                return space.GetOrEmit(GetCurrentLocation());
            }();

            return space.GetBlockOfCode().RunCode(&jit_state, current_code_ptr);
        });
    }

    HaltReason Step() {
        return Execute([this](CodeSpace& space) {
            const auto location = A32::LocationDescriptor{GetCurrentLocation()}.SetSingleStepping(true);
            return space.GetBlockOfCode().StepCode(&jit_state, space.GetOrEmit(location));
        });
    }

    void ClearCache() {
        code->RequestClear();
    }

    void SetEndBlockAfterMemoryAccess(bool value) {
        code->SetOption(&UserConfig::end_block_after_memory_access, value);
    }

    void SetKeepSetsBeforeMemoryAccess(bool value) {
        code->SetOption(&UserConfig::keep_sets_before_memory_access, value);
    }

    void InvalidateCacheRange(std::uint32_t start_address, std::size_t length) {
        code->RequestInvalidation(start_address, static_cast<u32>(start_address + length - 1));
    }

    void Reset() {
        ASSERT(!jit_interface->is_executing);
        jit_state = {};
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&jit_state.halt_reason, static_cast<u32>(hr));
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&jit_state.halt_reason, ~static_cast<u32>(hr));
    }

    void ClearExclusiveState() {
        jit_state.exclusive_state = 0;
    }

    std::array<u32, 16>& Regs() {
        return jit_state.Reg;
    }

    const std::array<u32, 16>& Regs() const {
        return jit_state.Reg;
    }

    std::array<u32, 64>& ExtRegs() {
        return jit_state.ExtReg;
    }

    const std::array<u32, 64>& ExtRegs() const {
        return jit_state.ExtReg;
    }

    u32 Cpsr() const {
        return jit_state.Cpsr();
    }

    void SetCpsr(u32 value) {
        return jit_state.SetCpsr(value);
    }

    u32 Fpscr() const {
        return jit_state.Fpscr();
    }

    void SetFpscr(u32 value) {
        return jit_state.SetFpscr(value);
    }

    void DumpDisassembly() const {
        const BlockOfCode& block_of_code = code->GetSpace().GetBlockOfCode();
        const size_t size = reinterpret_cast<const char*>(block_of_code.getCurr()) - reinterpret_cast<const char*>(block_of_code.GetCodeBegin());
        Common::DumpDisassembledX64(block_of_code.GetCodeBegin(), size);
    }

    std::vector<std::string> Disassemble() const {
        const BlockOfCode& block_of_code = code->GetSpace().GetBlockOfCode();
        const size_t size = reinterpret_cast<const char*>(block_of_code.getCurr()) - reinterpret_cast<const char*>(block_of_code.GetCodeBegin());
        return Common::DisassembleX64(block_of_code.GetCodeBegin(), size);
    }

    const std::shared_ptr<Code> code;

private:
    Jit* jit_interface;

    IR::LocationDescriptor GetCurrentLocation() const {
        return IR::LocationDescriptor{jit_state.GetUniqueHash()};
    }

    template<typename Function>
    HaltReason Execute(Function function) {
        ASSERT(!jit_interface->is_executing);
        code->RequestClearIfFull();
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)));

        jit_interface->is_executing = true;
        SCOPE_EXIT {
            jit_interface->is_executing = false;
        };

        const HaltReason hr = code->Run(function, &jit_state.halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    void PerformRequestedCacheInvalidation(HaltReason hr) {
        if (Has(hr, HaltReason::CacheInvalidation)) {
            code->PerformRequests(&jit_state.halt_reason);
            jit_state.ResetRSB();
        }
    }

    A32JitState jit_state;
};

Jit::Jit(UserConfig conf)
        : impl(std::make_unique<Impl>(this, std::make_shared<Impl::Code>(conf))) {}

Jit::Jit(Nested, const Jit& other)
        : impl(std::make_unique<Impl>(this, other.impl->code)) {}

Jit::~Jit() = default;

std::unique_ptr<Jit> Jit::MakeNested() {
    return std::unique_ptr<Jit>(new Jit(Nested{}, *this));
}

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::SetEndBlockAfterMemoryAccess(bool value) {
    impl->SetEndBlockAfterMemoryAccess(value);
}

void Jit::SetKeepSetsBeforeMemoryAccess(bool value) {
    impl->SetKeepSetsBeforeMemoryAccess(value);
}

void Jit::InvalidateCacheRange(std::uint32_t start_address, std::size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

std::array<std::uint32_t, 16>& Jit::Regs() {
    return impl->Regs();
}

const std::array<std::uint32_t, 16>& Jit::Regs() const {
    return impl->Regs();
}

std::array<std::uint32_t, 64>& Jit::ExtRegs() {
    return impl->ExtRegs();
}

const std::array<std::uint32_t, 64>& Jit::ExtRegs() const {
    return impl->ExtRegs();
}

std::uint32_t Jit::Cpsr() const {
    return impl->Cpsr();
}

void Jit::SetCpsr(std::uint32_t value) {
    impl->SetCpsr(value);
}

std::uint32_t Jit::Fpscr() const {
    return impl->Fpscr();
}

void Jit::SetFpscr(std::uint32_t value) {
    impl->SetFpscr(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

void Jit::DumpDisassembly() const {
    impl->DumpDisassembly();
}

}  // namespace Dynarmic::A32
