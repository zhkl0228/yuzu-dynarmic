/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <oaknut/oaknut.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;
using namespace oaknut::util;

namespace {

constexpr u32 nop = 0xD503'201F;
constexpr u32 ret = 0xD65F'03C0;

constexpr u32 AddToX0(u32 imm12) {
    return 0x9100'0000 | imm12 << 10;  // ADD X0, X0, #imm12
}

/// The guest goes on until a system call or the last of some memory accesses.
struct FastDispatchEnv final : A64TestEnv {
    A64::Jit* jit = nullptr;
    size_t reads_left = 0;

    A64::UserConfig Config() {
        A64::UserConfig conf{this};
        conf.enable_cycle_counting = false;
        return conf;
    }

    void CallSVC(std::uint32_t) override {
        jit->HaltExecution();
    }
    std::uint64_t MemoryRead64(u64 vaddr) override {
        if (--reads_left == 0) {
            jit->HaltExecution();
        }
        return A64TestEnv::MemoryRead64(vaddr);
    }
};

}  // namespace

TEST_CASE("A64: Indirect calls of functions that change", "[a64]") {
    // The table of the arm64 backend has the same entry for both
    constexpr u64 first = 0x1000, second = 0x11000;

    FastDispatchEnv env;
    A64::Jit jit{env.Config()};
    env.jit = &jit;

    oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
    oaknut::Label loop;
    code.l(loop);
    code.BLR(X1);
    code.BLR(X2);
    code.BLR(X1);
    code.SUB(X3, X3, 1);
    code.CBNZ(X3, loop);
    code.SVC(0);
    env.code_mem.resize(second / 4 + 2, nop);

    const auto run = [&](u32 add_in_first, u32 add_in_second) {
        env.code_mem[first / 4] = AddToX0(add_in_first);
        env.code_mem[first / 4 + 1] = ret;
        env.code_mem[second / 4] = AddToX0(add_in_second);
        env.code_mem[second / 4 + 1] = ret;
        jit.SetRegister(0, 0);
        jit.SetRegister(1, first);
        jit.SetRegister(2, second);
        jit.SetRegister(3, 10);
        jit.SetPC(0);
        jit.Run();
        return jit.GetRegister(0);
    };

    CHECK(run(1, 100) == 1020);
    jit.InvalidateCacheRange(first, 4);
    CHECK(run(2, 100) == 1040);
    jit.InvalidateCacheRange(second, 4);
    CHECK(run(2, 200) == 2040);
    jit.ClearCache();
    CHECK(run(3, 300) == 3060);
}

TEST_CASE("A64: Halt a loop of indirect branches", "[a64]") {
    const bool is_return = GENERATE(false, true);
    CAPTURE(is_return);

    FastDispatchEnv env;
    A64::Jit jit{env.Config()};
    env.jit = &jit;
    env.reads_left = 100;

    oaknut::VectorCodeGenerator code{env.code_mem, nullptr};
    code.ADD(X0, X0, 1);
    code.LDR(X2, X3);
    if (is_return) {
        code.RET(X1);
    } else {
        code.BR(X1);
    }

    jit.SetRegister(1, 0);
    jit.SetRegister(3, 0x8000);
    jit.SetPC(0);
    jit.Run();

    CHECK(env.reads_left == 0);
    CHECK(jit.GetRegister(0) == 100);
    CHECK(jit.GetPC() == 0);
}
