/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <functional>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"

using namespace Dynarmic;

namespace {

/// SVC #0xffff ends a run, any other is a call of on_svc, where a run of the other Jit can begin.
class NestedEnv final : public ArmTestEnv {
public:
    std::function<void()> on_svc;
    size_t code_reads = 0;
    A32::Jit* jit = nullptr;

    std::optional<std::uint32_t> MemoryReadCode(u32 vaddr) override {
        code_reads++;
        return ArmTestEnv::MemoryReadCode(vaddr);
    }

    void CallSVC(u32 swi) override {
        if (swi == 0xffff) {
            jit->HaltExecution(HaltReason::UserDefined1);
        } else {
            on_svc();
        }
    }

    u32 Call(A32::Jit& called, u32 pc, u32 argument) {
        A32::Jit* const caller = jit;
        jit = &called;
        jit->SetCpsr(0x000001d0);  // User-mode
        jit->Regs()[15] = pc;
        jit->Regs()[0] = argument;
        HaltReason hr;
        do {
            ticks_left = 1000;
            hr = jit->Run();
        } while (!Has(hr, HaltReason::UserDefined1));
        const u32 result = jit->Regs()[0];
        jit = caller;
        return result;
    }
};

}  // namespace

TEST_CASE("arm: A nested run has the code of the others and its own registers", "[arm][A32]") {
    NestedEnv env;
    A32::Jit jit{A32::UserConfig{&env}};
    const std::unique_ptr<A32::Jit> nested = jit.MakeNested();
    env.code_mem = {
        0xe3a0100a,  // mov r1, #10
        0xef000001,  // svc #1
        0xe0800001,  // add r0, r0, r1
        0xef00ffff,  // svc #0xffff
        0xeafffffe,  // b +#0

        0xe3a01014,  // mov r1, #20
        0xe0800001,  // add r0, r0, r1
        0xef00ffff,  // svc #0xffff
        0xeafffffe,  // b +#0
    };

    REQUIRE(env.Call(jit, 20, 1) == 21);

    u32 nested_result = 0;
    size_t nested_code_reads = 0;
    const auto call_nested = [&] {
        const size_t before = env.code_reads;
        nested_result = env.Call(*nested, 20, 2);
        nested_code_reads = env.code_reads - before;
    };

    SECTION("the same code") {
        env.on_svc = call_nested;
        REQUIRE(env.Call(jit, 0, 100) == 110);
        REQUIRE(nested_result == 22);
        REQUIRE(nested_code_reads == 0);
    }
    SECTION("code that is dropped meanwhile") {
        env.on_svc = [&] {
            nested->ClearCache();
            call_nested();
            env.code_mem[2] = 0xe0400001;  // sub r0, r0, r1
            nested->InvalidateCacheRange(8, 4);
            nested->ClearCache();
        };
        REQUIRE(env.Call(jit, 0, 100) == 90);
        REQUIRE(nested_result == 22);
        REQUIRE(nested_code_reads > 0);
    }
}
