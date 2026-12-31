/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <cstring>
#include <functional>
#include <memory>

#include <boost/icl/interval_set.hpp>
#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/scope_exit.hpp>

#include "dynarmic/backend/shared_code.h"
#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/backend/translation.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/common/x64_disassemble.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::A64 {

using namespace Backend::X64;

static RunCodeCallbacks GenRunCodeCallbacks(A64::UserCallbacks* cb, CodePtr (*LookupBlock)(void* lookup_block_arg, void* jit_state), void* arg, const A64::UserConfig& conf) {
    return RunCodeCallbacks{
        std::make_unique<ArgCallback>(LookupBlock, reinterpret_cast<u64>(arg)),
        std::make_unique<ArgCallback>(Devirtualize<&A64::UserCallbacks::AddTicks>(cb)),
        std::make_unique<ArgCallback>(Devirtualize<&A64::UserCallbacks::GetTicksRemaining>(cb)),
        conf.enable_cycle_counting,
    };
}

static std::function<void(BlockOfCode&)> GenRCP(const A64::UserConfig& conf) {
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
        .half_precision = true,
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
            , block_of_code(GenRunCodeCallbacks(conf.callbacks, &GetNextThunk, this, conf), JitStateInfo{A64JitState{}}, conf.code_cache_size, GenRCP(conf))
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

    void InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges) {
        emitter.InvalidateCacheRanges(ranges);
    }

    CodePtr GetOrEmit(IR::LocationDescriptor descriptor) {
        if (auto block = emitter.GetBasicBlock(descriptor))
            return block->entrypoint;

        const Backend::TranslationScope translating{true};

        block_of_code.EnsureMemoryCommitted(MINIMUM_REMAINING_CODESIZE);

        const auto get_code = [this](u64 vaddr) { return conf.callbacks->MemoryReadCode(vaddr); };
        IR::Block ir_block = A64::Translate(A64::LocationDescriptor{descriptor}, get_code,
                                            {.define_unpredictable_behaviour = conf.define_unpredictable_behaviour,
                                             .wall_clock_cntpct = conf.wall_clock_cntpct,
                                             .end_block_after_memory_access = conf.end_block_after_memory_access});
        Optimization::PolyfillPass(ir_block, polyfill_options);
        Optimization::A64CallbackConfigPass(ir_block, conf);
        Optimization::NamingPass(ir_block);
        if (conf.HasOptimization(OptimizationFlag::GetSetElimination) && !conf.check_halt_on_memory_access) {
            Optimization::A64GetSetElimination(ir_block, {.keep_sets_before_memory_access = conf.keep_sets_before_memory_access});
            Optimization::DeadCodeElimination(ir_block);
        }
        if (conf.HasOptimization(OptimizationFlag::ConstProp)) {
            Optimization::ConstantPropagation(ir_block);
            Optimization::DeadCodeElimination(ir_block);
        }
        if (conf.HasOptimization(OptimizationFlag::MiscIROpt)) {
            Optimization::A64MergeInterpretBlocksPass(ir_block, conf.callbacks);
        }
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
            return this_.GetOrEmit(IR::LocationDescriptor{static_cast<A64JitState*>(jit_state)->GetUniqueHash()});
        });
        return next ? next : this_.block_of_code.GetForceReturnFromRunCodeAddress();
    }

    UserConfig conf;
    const std::function<void()> request_clear;
    BlockOfCode block_of_code;
    A64EmitX64 emitter;
    Optimization::PolyfillOptions polyfill_options;
    Backend::TranslationFailure translation_failure;
};

struct Jit::Impl final {
    using Code = Backend::SharedCode<CodeSpace, UserConfig, u64>;

    Impl(Jit*, std::shared_ptr<Code> shared_code)
            : code(std::move(shared_code)) {
        const UserConfig& conf = code->GetConfig();
        ASSERT(conf.page_table_address_space_bits >= 12 && conf.page_table_address_space_bits <= 64);
        code->AddJit(&jit_state.halt_reason);
    }

    ~Impl() {
        code->RemoveJit(&jit_state.halt_reason);
    }

    HaltReason Run() {
        return Execute([this](CodeSpace& space) {
            // TODO: Check code alignment

            const CodePtr current_code_ptr = [&] {
                // RSB optimization
                const u32 new_rsb_ptr = (jit_state.rsb_ptr - 1) & A64JitState::RSBPtrMask;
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
            const auto location = A64::LocationDescriptor{GetCurrentLocation()}.SetSingleStepping(true);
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

    void InvalidateCacheRange(u64 start_address, size_t length) {
        code->RequestInvalidation(start_address, static_cast<u64>(start_address + length - 1));
    }

    void Reset() {
        ASSERT(!is_executing);
        jit_state = {};
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&jit_state.halt_reason, static_cast<u32>(hr));
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&jit_state.halt_reason, ~static_cast<u32>(hr));
    }

    u64 GetSP() const {
        return jit_state.sp;
    }

    void SetSP(u64 value) {
        jit_state.sp = value;
    }

    u64 GetPC() const {
        return jit_state.pc;
    }

    void SetPC(u64 value) {
        jit_state.pc = value;
    }

    u64 GetRegister(size_t index) const {
        if (index == 31)
            return GetSP();
        return jit_state.reg.at(index);
    }

    void SetRegister(size_t index, u64 value) {
        if (index == 31)
            return SetSP(value);
        jit_state.reg.at(index) = value;
    }

    std::array<u64, 31> GetRegisters() const {
        return jit_state.reg;
    }

    void SetRegisters(const std::array<u64, 31>& value) {
        jit_state.reg = value;
    }

    Vector GetVector(size_t index) const {
        return {jit_state.vec.at(index * 2), jit_state.vec.at(index * 2 + 1)};
    }

    void SetVector(size_t index, Vector value) {
        jit_state.vec.at(index * 2) = value[0];
        jit_state.vec.at(index * 2 + 1) = value[1];
    }

    std::array<Vector, 32> GetVectors() const {
        std::array<Vector, 32> ret;
        static_assert(sizeof(ret) == sizeof(jit_state.vec));
        std::memcpy(ret.data(), jit_state.vec.data(), sizeof(jit_state.vec));
        return ret;
    }

    void SetVectors(const std::array<Vector, 32>& value) {
        static_assert(sizeof(value) == sizeof(jit_state.vec));
        std::memcpy(jit_state.vec.data(), value.data(), sizeof(jit_state.vec));
    }

    u32 GetFpcr() const {
        return jit_state.GetFpcr();
    }

    void SetFpcr(u32 value) {
        jit_state.SetFpcr(value);
    }

    u32 GetFpsr() const {
        return jit_state.GetFpsr();
    }

    void SetFpsr(u32 value) {
        jit_state.SetFpsr(value);
    }

    u32 GetPstate() const {
        return jit_state.GetPstate();
    }

    void SetPstate(u32 value) {
        jit_state.SetPstate(value);
    }

    void ClearExclusiveState() {
        jit_state.exclusive_state = 0;
    }

    bool IsExecuting() const {
        return is_executing;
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
    IR::LocationDescriptor GetCurrentLocation() const {
        return IR::LocationDescriptor{jit_state.GetUniqueHash()};
    }

    template<typename Function>
    HaltReason Execute(Function function) {
        ASSERT(!is_executing);
        code->RequestClearIfFull();
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)));

        is_executing = true;
        SCOPE_EXIT {
            is_executing = false;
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

    A64JitState jit_state;
    bool is_executing = false;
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

void Jit::InvalidateCacheRange(u64 start_address, size_t length) {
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

u64 Jit::GetSP() const {
    return impl->GetSP();
}

void Jit::SetSP(u64 value) {
    impl->SetSP(value);
}

u64 Jit::GetPC() const {
    return impl->GetPC();
}

void Jit::SetPC(u64 value) {
    impl->SetPC(value);
}

u64 Jit::GetRegister(size_t index) const {
    return impl->GetRegister(index);
}

void Jit::SetRegister(size_t index, u64 value) {
    impl->SetRegister(index, value);
}

std::array<u64, 31> Jit::GetRegisters() const {
    return impl->GetRegisters();
}

void Jit::SetRegisters(const std::array<u64, 31>& value) {
    impl->SetRegisters(value);
}

Vector Jit::GetVector(size_t index) const {
    return impl->GetVector(index);
}

void Jit::SetVector(size_t index, Vector value) {
    impl->SetVector(index, value);
}

std::array<Vector, 32> Jit::GetVectors() const {
    return impl->GetVectors();
}

void Jit::SetVectors(const std::array<Vector, 32>& value) {
    impl->SetVectors(value);
}

u32 Jit::GetFpcr() const {
    return impl->GetFpcr();
}

void Jit::SetFpcr(u32 value) {
    impl->SetFpcr(value);
}

u32 Jit::GetFpsr() const {
    return impl->GetFpsr();
}

void Jit::SetFpsr(u32 value) {
    impl->SetFpsr(value);
}

u32 Jit::GetPstate() const {
    return impl->GetPstate();
}

void Jit::SetPstate(u32 value) {
    impl->SetPstate(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

bool Jit::IsExecuting() const {
    return impl->IsExecuting();
}

void Jit::DumpDisassembly() const {
    return impl->DumpDisassembly();
}

std::vector<std::string> Jit::Disassemble() const {
    return impl->Disassemble();
}

}  // namespace Dynarmic::A64
