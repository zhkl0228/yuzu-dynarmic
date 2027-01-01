/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <memory>
#include <optional>

#include <catch2/catch_test_macros.hpp>
#include <mcl/macro/architecture.hpp>

#include "../fp_flags.h"
#include "./testenv.h"
#include "dynarmic/interface/A32/a32.h"

using namespace Dynarmic;

namespace {

constexpr u32 mapped = 0x5000;
constexpr u32 not_mapped = 0x7000;
constexpr u32 inexact = 0x10;
#ifdef MCL_ARCHITECTURE_X86_64
constexpr u32 input_denormal = 0;  // the host does not tell that it has taken one as zero
#else
constexpr u32 input_denormal = 0x80;
#endif
constexpr u32 towards_zero = 0x00C0'0000;

/// The callbacks compute with floating point as well, which is not to be seen by the guest.
struct FpStatusEnv final : ArmTestEnv {
    using PageTable = std::array<u8*, A32::UserConfig::NUM_PAGE_TABLE_ENTRIES>;
    std::unique_ptr<PageTable> page_table = std::make_unique<PageTable>();
    alignas(8) std::array<u8, 4096> page{};

    FpStatusEnv() {
        (*page_table)[mapped >> 12] = page.data();
    }

    A32::UserConfig Config() {
        A32::UserConfig conf;
        conf.callbacks = this;
        conf.page_table = page_table.get();
        return conf;
    }

    std::optional<std::uint32_t> MemoryReadCode(u32 vaddr) override {
        RaiseAllFlagsOfHost();
        return ArmTestEnv::MemoryReadCode(vaddr);
    }
    std::uint32_t MemoryRead32(u32 vaddr) override {
        RaiseAllFlagsOfHost();
        return ArmTestEnv::MemoryRead32(vaddr);
    }
    void MemoryWrite32(u32 vaddr, std::uint32_t value) override {
        RaiseAllFlagsOfHost();
        ArmTestEnv::MemoryWrite32(vaddr, value);
    }
};

}  // namespace

TEST_CASE("arm: Cumulative flags around memory accesses", "[arm][A32]") {
    for (const u32 address : {mapped, not_mapped}) {
        CAPTURE(address);
        FpStatusEnv env;
        A32::Jit jit{env.Config()};

        env.code_mem = {
            0xee302a00,  // VADD.F32 S4, S0, S0
            0xe5901000,  // LDR R1, [R0]
            0xee302a00,  // VADD.F32 S4, S0, S0
            0xe5801004,  // STR R1, [R0, #4]
            0xeef12a10,  // VMRS R2, FPSCR
            0xee802a20,  // VDIV.F32 S4, S0, S1
            0xe5901000,  // LDR R1, [R0]
            0xeef13a10,  // VMRS R3, FPSCR
            0xeee15a10,  // VMSR FPSCR, R5
            0xee302a00,  // VADD.F32 S4, S0, S0
            0xe5801004,  // STR R1, [R0, #4]
            0xeef14a10,  // VMRS R4, FPSCR
            0xeafffffe,  // B .
        };
        for (int i = 0; i < 2; i++) {
            RaiseAllFlagsOfHost();
            jit.Regs()[0] = address;
            jit.Regs()[5] = 0;
            jit.Regs()[15] = 0;
            jit.ExtRegs()[0] = 0x3f80'0000;  // 1.0
            jit.ExtRegs()[1] = 0x4040'0000;  // 3.0
            jit.SetCpsr(0x000001d0);         // User-mode
            jit.SetFpscr(0);
            env.ticks_left = env.code_mem.size();
            jit.Run();

            CHECK(jit.Regs()[2] == 0);
            CHECK(jit.Regs()[3] == inexact);
            CHECK(jit.Regs()[4] == 0);
            CHECK(jit.Fpscr() == 0);
        }
    }
}

// Advanced SIMD flushes denormals and rounds to nearest whatever FPSCR says, VFP does what FPSCR says.
TEST_CASE("arm: Advanced SIMD between VFP instructions", "[arm][A32]") {
    for (const u32 address : {mapped, not_mapped}) {
        CAPTURE(address);
        FpStatusEnv env;
        A32::Jit jit{env.Config()};

        env.code_mem = {
            0xee802a20,  // VDIV.F32 S4, S0, S1
            0xf2044d46,  // VADD.F32 Q2, Q2, Q3
            0xe5901000,  // LDR R1, [R0]
            0xf20a8d4c,  // VADD.F32 Q4, Q5, Q6
            0xee712aa1,  // VADD.F32 S5, S3, S3
            0xe5801004,  // STR R1, [R0, #4]
            0xf20a8d4c,  // VADD.F32 Q4, Q5, Q6
            0xeef12a10,  // VMRS R2, FPSCR
            0xee803a20,  // VDIV.F32 S6, S0, S1
            0xf20a8d4c,  // VADD.F32 Q4, Q5, Q6
            0xeee15a10,  // VMSR FPSCR, R5
            0xee803aa0,  // VDIV.F32 S6, S1, S1
            0xee803a20,  // VDIV.F32 S6, S0, S1
            0xeafffffe,  // B .
        };
        jit.Regs()[0] = address;
        jit.Regs()[5] = 0;
        jit.Regs()[15] = 0;
        jit.ExtRegs()[0] = 0x3f80'0000;   // 1.0
        jit.ExtRegs()[1] = 0x4040'0000;   // 3.0
        jit.ExtRegs()[3] = 0x0000'0001;   // the smallest denormal
        for (size_t i = 0; i < 4; i++) {
            jit.ExtRegs()[20 + i] = 0x0000'0003;  // Q5
            jit.ExtRegs()[24 + i] = 0x3f80'0000;  // Q6
        }
        jit.SetCpsr(0x000001d0);  // User-mode
        jit.SetFpscr(towards_zero);
        env.ticks_left = env.code_mem.size();
        jit.Run();

        CHECK(jit.ExtRegs()[4] == 0x3eaa'aaaa);
        CHECK(jit.ExtRegs()[5] == 0x0000'0002);
        CHECK(jit.ExtRegs()[16] == 0x3f80'0000);
        CHECK(jit.Regs()[2] == (towards_zero | inexact | input_denormal));
        CHECK(jit.ExtRegs()[6] == 0x3eaa'aaab);
        CHECK(jit.Fpscr() == inexact);
    }
}
