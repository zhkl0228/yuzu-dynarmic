/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A32/a32.h"

using namespace Dynarmic;

namespace {

struct FastDispatchEnv final : ArmTestEnv {
    A32::Jit* jit = nullptr;
    size_t reads_left = 0;

    void CallSVC(std::uint32_t) override {
        jit->HaltExecution();
    }
    std::uint32_t MemoryRead32(u32 vaddr) override {
        if (--reads_left == 0) {
            jit->HaltExecution();
        }
        return ArmTestEnv::MemoryRead32(vaddr);
    }
};

}  // namespace

TEST_CASE("arm: Indirect calls of functions that change", "[arm][A32]") {
    // The table of the arm64 backend has the same entry for the first two
    constexpr u32 first = 0x1000, second = 0x11000, thumb = 0x2000;

    FastDispatchEnv env;
    A32::UserConfig conf;
    conf.callbacks = &env;
    conf.enable_cycle_counting = false;
    A32::Jit jit{conf};
    env.jit = &jit;

    env.code_mem = {
        0xe12fff31,  // BLX R1
        0xe12fff32,  // BLX R2
        0xe12fff34,  // BLX R4
        0xe12fff31,  // BLX R1
        0xe2533001,  // SUBS R3, R3, #1
        0x1afffff9,  // BNE 0
        0xef000000,  // SVC #0
    };
    env.code_mem.resize(second / 4 + 2, 0xe1a00000);  // NOP

    const auto run = [&](u32 add_in_first, u32 add_in_second, u32 add_in_thumb) {
        env.code_mem[first / 4] = 0xe2800000 | add_in_first;  // ADD R0, R0, #add_in_first
        env.code_mem[first / 4 + 1] = 0xe12fff1e;             // BX LR
        env.code_mem[second / 4] = 0xe2800000 | add_in_second;
        env.code_mem[second / 4 + 1] = 0xe12fff1e;
        env.code_mem[thumb / 4] = 0x47703000 | add_in_thumb;  // ADDS R0, #add_in_thumb; BX LR
        jit.Regs()[0] = 0;
        jit.Regs()[1] = first;
        jit.Regs()[2] = second;
        jit.Regs()[3] = 10;
        jit.Regs()[4] = thumb | 1;
        jit.Regs()[15] = 0;
        jit.SetCpsr(0x000001d0);  // User-mode
        jit.Run();
        return jit.Regs()[0];
    };

    CHECK(run(1, 100, 10) == 1120);
    jit.InvalidateCacheRange(first, 4);
    CHECK(run(2, 100, 10) == 1140);
    jit.InvalidateCacheRange(second, 4);
    CHECK(run(2, 200, 10) == 2140);
    jit.InvalidateCacheRange(thumb, 4);
    CHECK(run(2, 200, 20) == 2240);
    jit.ClearCache();
    CHECK(run(3, 250, 30) == 2860);
}

TEST_CASE("arm: Halt a loop of indirect branches", "[arm][A32]") {
    const bool is_return = GENERATE(false, true);
    CAPTURE(is_return);

    FastDispatchEnv env;
    A32::UserConfig conf;
    conf.callbacks = &env;
    conf.enable_cycle_counting = false;
    A32::Jit jit{conf};
    env.jit = &jit;
    env.reads_left = 100;

    env.code_mem = {
        0xe2800001,                           // ADD R0, R0, #1
        0xe5932000,                           // LDR R2, [R3]
        is_return ? 0xe12fff1e : 0xe12fff11,  // BX LR, BX R1
        0xe1a00000,                           // NOP
    };
    jit.Regs()[1] = 0;
    jit.Regs()[3] = 0x8000;
    jit.Regs()[14] = 0;
    jit.Regs()[15] = 0;
    jit.SetCpsr(0x000001d0);  // User-mode
    jit.Run();

    CHECK(env.reads_left == 0);
    CHECK(jit.Regs()[0] == 100);
    CHECK(jit.Regs()[15] == 0);
}
