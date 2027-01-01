/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>

#include <mcl/stdint.hpp>

#include "dynarmic/common/fp/fpcr.h"

namespace oaknut {
struct CodeGenerator;
struct WReg;
}  // namespace oaknut

namespace Dynarmic::Backend::Arm64 {

/// While translated code runs the FPSR of the host has flags of the guest only, and the cumulative flags of the guest are those in the
/// state and those in there. That holds from block to block, since both a read and a write of FPSR wait for the floating-point
/// instructions before them, which costs as much as dozens of instructions. So they only meet where code of the host runs: before it
/// the state gets the flags that it does not have, and after it the FPSR is cleared when the host has raised others.
///
/// The FPCR of the host is the one of the guest, but for the instructions with an FPCR of their own, such as those of Advanced SIMD in
/// A32. A write to it is as slow, so it stays for the next one of them.
class FpsrManager {
public:
    /// What the host has at some point of the block
    struct Status {
        bool fpsr_loaded;
        FP::FPCR fpcr;
    };

    explicit FpsrManager(oaknut::CodeGenerator& code, size_t state_fpsr_offset, FP::FPCR guest_fpcr);

    /// Has the flags in the state and the FPCR of the guest, before code of the host runs. Clobbers Xscratch0 and Xscratch1.
    void Spill();
    /// Has what the next block expects. Clobbers Xscratch0 and Xscratch1.
    void EndBlock() { Load(guest_fpcr); }
    /// Has to precede an instruction that sets flags. Clobbers Xscratch0 and Xscratch1.
    void Load();
    /// Has to precede an instruction that this FPCR controls. Clobbers Xscratch0 and Xscratch1.
    void Load(FP::FPCR fpcr);
    /// The state has been given other flags, whatever is in the FPSR of the host.
    void Overwrite() { status.fpsr_loaded = false; }
    /// The host has been given another FPCR of the guest, which ends the block.
    void OverwriteFpcr() {
        status.fpcr = guest_fpcr;
        has_fpcr_of_block = false;
    }
    /// Whether the guest still has the FPCR that the block is for: code of the host may change it as well.
    bool HasFpcrOfBlock() const { return has_fpcr_of_block; }

    /// For a path aside that calls wrapped functions of the prelude, which do what the FPSR needs around the code of the host, while the
    /// rest of the block goes on with the status that it has there. Both clobber Xscratch0 and Xscratch1.
    const Status& GetStatus() const { return status; }
    void EmitBeforeWrappedCalls(const Status& status);
    void EmitAfterWrappedCalls(const Status& status);
    /// Before the block is left right after code of the host ran. Clobbers Xscratch0 and Xscratch1.
    void EmitLeaveAfterCall() { EmitLoad(code, state_fpsr_offset); }

    /// Adds the flags of the host to the state. Clobbers Xscratch0 and Xscratch1.
    static void EmitSpill(oaknut::CodeGenerator& code, size_t state_fpsr_offset);
    /// Clears the flags of the host when it has others than the state. Clobbers Xscratch0 and Xscratch1.
    static void EmitLoad(oaknut::CodeGenerator& code, size_t state_fpsr_offset);

    void GetFpsr(oaknut::WReg);

private:
    void EmitFpcr(FP::FPCR fpcr);

    oaknut::CodeGenerator& code;
    size_t state_fpsr_offset;
    FP::FPCR guest_fpcr;
    Status status;
    bool has_fpcr_of_block = true;
};

}  // namespace Dynarmic::Backend::Arm64
