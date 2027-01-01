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

/// The cumulative flags of the guest are those in the state and, while loaded, those in the FPSR of the host. A flag that is in both is
/// left in both: a write to FPSR waits for everything before it, which costs as much as dozens of instructions, and a guest hardly
/// ever clears its flags. So this only looks whether the host has a flag that the state does not have.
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

    /// Moves the flags to the state and has the FPCR of the guest, before code of the host runs or the block ends.
    /// Clobbers Xscratch0 and Xscratch1.
    void Spill();
    /// Has to precede an instruction that sets flags. Clobbers Xscratch0 and Xscratch1.
    void Load();
    /// Has to precede an instruction that this FPCR controls. Clobbers Xscratch0 and Xscratch1.
    void Load(FP::FPCR fpcr);
    /// The state has been given other flags, whatever is in the FPSR of the host.
    void Overwrite() { status.fpsr_loaded = false; }
    /// The host has been given another FPCR of the guest, which ends the block.
    void OverwriteFpcr() { status.fpcr = guest_fpcr; }

    /// For a path aside that calls the host, while the rest of the block goes on with the status that it has there.
    /// Both clobber Xscratch0 and Xscratch1.
    const Status& GetStatus() const { return status; }
    void EmitBeforeCall(const Status& status);
    void EmitAfterCall(const Status& status);

    void GetFpsr(oaknut::WReg);

private:
    void EmitSpill();
    void EmitLoad();
    void EmitFpcr(FP::FPCR fpcr);

    oaknut::CodeGenerator& code;
    size_t state_fpsr_offset;
    FP::FPCR guest_fpcr;
    Status status;
};

}  // namespace Dynarmic::Backend::Arm64
