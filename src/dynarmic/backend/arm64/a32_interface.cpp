/* This file is part of the dynarmic project.
 * Copyright (c) 2021 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <memory>

#include <mcl/assert.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/arm64/a32_address_space.h"
#include "dynarmic/backend/arm64/a32_core.h"
#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/shared_code.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/interface/A32/a32.h"

namespace Dynarmic::A32 {

using namespace Backend::Arm64;

struct Jit::Impl final {
    using Code = Backend::SharedCode<A32AddressSpace, UserConfig, u32>;

    Impl(Jit* jit_interface, std::shared_ptr<Code> shared_code)
            : jit_interface(jit_interface)
            , code(std::move(shared_code))
            , core(code->GetConfig()) {
        code->AddJit(&halt_reason);
    }

    ~Impl() {
        code->RemoveJit(&halt_reason);
    }

    HaltReason Run() {
        return Execute([this](A32AddressSpace& space) { return core.Run(space, current_state, &halt_reason); });
    }

    HaltReason Step() {
        return Execute([this](A32AddressSpace& space) { return core.Step(space, current_state, &halt_reason); });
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
        current_state = {};
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&halt_reason, static_cast<u32>(hr));
        Atomic::Barrier();
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&halt_reason, ~static_cast<u32>(hr));
        Atomic::Barrier();
    }

    std::array<std::uint32_t, 16>& Regs() {
        return current_state.regs;
    }

    const std::array<std::uint32_t, 16>& Regs() const {
        return current_state.regs;
    }

    std::array<std::uint32_t, 64>& ExtRegs() {
        return current_state.ext_regs;
    }

    const std::array<std::uint32_t, 64>& ExtRegs() const {
        return current_state.ext_regs;
    }

    std::uint32_t Cpsr() const {
        return current_state.Cpsr();
    }

    void SetCpsr(std::uint32_t value) {
        current_state.SetCpsr(value);
    }

    std::uint32_t Fpscr() const {
        return current_state.Fpscr();
    }

    void SetFpscr(std::uint32_t value) {
        current_state.SetFpscr(value);
    }

    void ClearExclusiveState() {
        current_state.exclusive_state = false;
    }

    void DumpDisassembly() const {
        ASSERT_FALSE("Unimplemented");
    }

    const std::shared_ptr<Code> code;

private:
    Jit* jit_interface;

    template<typename Function>
    HaltReason Execute(Function function) {
        ASSERT(!jit_interface->is_executing);
        code->RequestClearIfFull();
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        jit_interface->is_executing = true;
        SCOPE_EXIT {
            jit_interface->is_executing = false;
        };

        HaltReason hr = code->Run(function, &halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    void PerformRequestedCacheInvalidation(HaltReason hr) {
        if (Has(hr, HaltReason::CacheInvalidation)) {
            code->PerformRequests(&halt_reason);
        }
    }

    A32JitState current_state{};
    A32Core core;

    volatile u32 halt_reason = 0;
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
