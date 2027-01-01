/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <oaknut/oaknut.hpp>

#include "../fp_flags.h"
#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;
using namespace oaknut::util;

namespace {

constexpr u64 mapped = 0x5000;
constexpr u64 not_mapped = 0x7000;
constexpr u32 inexact = 0x10;
constexpr u32 division_by_zero = 0x02;

/// The callbacks compute with floating point as well, which is not to be seen by the guest.
struct FpStatusEnv final : A64TestEnv {
    std::vector<void*> page_table = std::vector<void*>(size_t(1) << (24 - 12));
    alignas(16) std::array<u8, 4096> page{};

    FpStatusEnv() {
        page_table[mapped >> 12] = page.data();
    }

    A64::UserConfig Config() {
        A64::UserConfig conf{this};
        conf.page_table = page_table.data();
        conf.page_table_address_space_bits = 24;
        return conf;
    }

    std::uint64_t MemoryRead64(u64 vaddr) override {
        RaiseAllFlagsOfHost();
        return A64TestEnv::MemoryRead64(vaddr);
    }
    Vector MemoryRead128(u64 vaddr) override {
        RaiseAllFlagsOfHost();
        return A64TestEnv::MemoryRead128(vaddr);
    }
    void MemoryWrite64(u64 vaddr, std::uint64_t value) override {
        RaiseAllFlagsOfHost();
        A64TestEnv::MemoryWrite64(vaddr, value);
    }
    void CallSVC(std::uint32_t) override {
        RaiseAllFlagsOfHost();
    }
};

void Run(A64::Jit& jit, FpStatusEnv& env, u64 pc, u64 address) {
    jit.SetRegister(0, address);
    jit.SetVector(0, {0x3FF0'0000'0000'0000, 0});  // 1.0
    jit.SetVector(1, {0x4008'0000'0000'0000, 0});  // 3.0
    jit.SetVector(2, {0, 0});
    jit.SetPC(pc);
    env.ticks_left = env.code_mem.size();
    jit.Run();
}

}  // namespace

TEST_CASE("A64: Cumulative flags around memory accesses and calls", "[a64]") {
    for (const u64 address : {mapped, not_mapped}) {
        CAPTURE(address);
        FpStatusEnv env;
        A64::Jit jit{env.Config()};

        oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
        code.FADD(D3, D0, D0);  // exact
        code.LDR(X1, X0);
        code.FADD(D3, D3, D0);
        code.STR(X1, X0, 8);
        code.MRS(X10, oaknut::SystemReg::FPSR);
        code.FDIV(D4, D0, D1);  // inexact
        code.LDR(Q5, X0);
        code.MRS(X11, oaknut::SystemReg::FPSR);
        code.SVC(0);
        code.FADD(D3, D0, D0);
        code.MRS(X12, oaknut::SystemReg::FPSR);
        code.MSR(oaknut::SystemReg::FPSR, XZR);
        code.MRS(X13, oaknut::SystemReg::FPSR);
        code.FADD(D3, D0, D0);
        code.STR(X1, X0, 16);
        code.MRS(X14, oaknut::SystemReg::FPSR);
        code.FDIV(D4, D0, D2);  // by zero
        code.LDR(X1, X0);
        code.MRS(X15, oaknut::SystemReg::FPSR);
        code.FDIV(D4, D0, D1);
        code.MRS(X16, oaknut::SystemReg::FPSR);
        code.dw(0x14000000);  // B .

        for (int i = 0; i < 2; i++) {
            RaiseAllFlagsOfHost();
            jit.SetFpsr(0);
            Run(jit, env, 0, address);

            CHECK(jit.GetRegister(10) == 0);
            CHECK(jit.GetRegister(11) == inexact);
            CHECK(jit.GetRegister(12) == inexact);
            CHECK(jit.GetRegister(13) == 0);
            CHECK(jit.GetRegister(14) == 0);
            CHECK(jit.GetRegister(15) == division_by_zero);
            CHECK(jit.GetRegister(16) == (division_by_zero | inexact));
            CHECK(jit.GetFpsr() == (division_by_zero | inexact));
        }
    }
}

TEST_CASE("A64: Cumulative flags from one run to the next", "[a64]") {
    FpStatusEnv env;
    A64::Jit jit{env.Config()};

    oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
    code.FDIV(D4, D0, D1);  // inexact
    code.dw(0x14000000);  // B .
    code.FADD(D3, D0, D0);  // exact
    code.dw(0x14000000);  // B .

    Run(jit, env, 0, mapped);
    CHECK(jit.GetFpsr() == inexact);
    Run(jit, env, 8, mapped);
    CHECK(jit.GetFpsr() == inexact);

    jit.SetFpsr(0);
    Run(jit, env, 8, mapped);
    CHECK(jit.GetFpsr() == 0);

    jit.SetFpsr(division_by_zero);
    Run(jit, env, 8, mapped);
    CHECK(jit.GetFpsr() == division_by_zero);
    Run(jit, env, 0, mapped);
    CHECK(jit.GetFpsr() == (division_by_zero | inexact));
}
