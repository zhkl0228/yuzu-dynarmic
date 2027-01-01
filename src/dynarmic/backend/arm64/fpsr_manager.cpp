/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/fpsr_manager.h"

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

FpsrManager::FpsrManager(oaknut::CodeGenerator& code, size_t state_fpsr_offset, FP::FPCR guest_fpcr)
        : code{code}, state_fpsr_offset{state_fpsr_offset}, guest_fpcr{guest_fpcr}, status{true, guest_fpcr} {}

void FpsrManager::Spill() {
    if (status.fpsr_loaded) {
        EmitSpill(code, state_fpsr_offset);
    }
    if (status.fpcr != guest_fpcr) {
        EmitFpcr(guest_fpcr);
    }
    status = {false, guest_fpcr};
    has_fpcr_of_block = false;
}

void FpsrManager::Load() {
    if (status.fpsr_loaded)
        return;

    EmitLoad(code, state_fpsr_offset);
    status.fpsr_loaded = true;
}

void FpsrManager::Load(FP::FPCR fpcr) {
    Load();

    if (status.fpcr != fpcr) {
        EmitFpcr(fpcr);
        status.fpcr = fpcr;
    }
}

void FpsrManager::EmitBeforeWrappedCalls(const Status& status) {
    if (!status.fpsr_loaded) {
        EmitLoad(code, state_fpsr_offset);
    }
    if (status.fpcr != guest_fpcr) {
        EmitFpcr(guest_fpcr);
    }
}

void FpsrManager::EmitAfterWrappedCalls(const Status& status) {
    if (status.fpcr != guest_fpcr) {
        EmitFpcr(status.fpcr);
    }
}

// Outputs Wscratch0 = the flags of the state, Wscratch1 = the flags that only the host has
static void EmitOnlyHostFlags(oaknut::CodeGenerator& code, size_t state_fpsr_offset) {
    code.LDR(Wscratch0, Xstate, state_fpsr_offset);
    code.MRS(Xscratch1, oaknut::SystemReg::FPSR);
    code.BIC(Wscratch1, Wscratch1, Wscratch0);
}

void FpsrManager::EmitSpill(oaknut::CodeGenerator& code, size_t state_fpsr_offset) {
    oaknut::Label nothing_new;

    EmitOnlyHostFlags(code, state_fpsr_offset);
    code.CBZ(Wscratch1, nothing_new);
    code.ORR(Wscratch0, Wscratch0, Wscratch1);
    code.STR(Wscratch0, Xstate, state_fpsr_offset);
    code.l(nothing_new);
}

void FpsrManager::EmitLoad(oaknut::CodeGenerator& code, size_t state_fpsr_offset) {
    oaknut::Label nothing_else;

    EmitOnlyHostFlags(code, state_fpsr_offset);
    code.CBZ(Wscratch1, nothing_else);
    code.MSR(oaknut::SystemReg::FPSR, XZR);
    code.l(nothing_else);
}

void FpsrManager::EmitFpcr(FP::FPCR fpcr) {
    code.MOV(Wscratch0, fpcr.Value());
    code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
}

void FpsrManager::GetFpsr(oaknut::WReg dest) {
    code.LDR(dest, Xstate, state_fpsr_offset);

    if (status.fpsr_loaded) {
        code.MRS(Xscratch1, oaknut::SystemReg::FPSR);
        code.ORR(dest, dest, Wscratch1);
    }
}

}  // namespace Dynarmic::Backend::Arm64
