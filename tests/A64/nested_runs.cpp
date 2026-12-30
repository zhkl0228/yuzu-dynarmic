/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <functional>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u32 ReturnSvc = 0xffff;
constexpr u64 HookedAddress = 0x3000;

/// SVC #0xffff ends a run, any other calls on_callback, as a load from HookedAddress and an exclusive store to it do. A
/// run can begin there.
class NestedEnv final : public A64TestEnv {
public:
    explicit NestedEnv(size_t code_cache_size = 0) {
        A64::UserConfig conf{this};
        conf.global_monitor = &monitor;
        if (code_cache_size != 0) {
            conf.code_cache_size = code_cache_size;
        }
        jits.push_back(std::make_unique<A64::Jit>(conf));
    }

    std::function<void()> on_callback;
    size_t level = 0;
    size_t code_reads = 0;
    ExclusiveMonitor monitor{1};
    std::vector<std::unique_ptr<A64::Jit>> jits;

    A64::Jit& Jit() {
        return *jits[level];
    }

    std::optional<std::uint32_t> MemoryReadCode(u64 vaddr) override {
        code_reads++;
        return A64TestEnv::MemoryReadCode(vaddr);
    }

    void CallSVC(u32 swi) override {
        if (swi == ReturnSvc) {
            Jit().HaltExecution(HaltReason::UserDefined1);
        } else {
            Callback();
        }
    }

    std::uint64_t MemoryRead64(u64 vaddr) override {
        if (vaddr == HookedAddress) {
            Callback();
        }
        return A64TestEnv::MemoryRead64(vaddr);
    }

    bool MemoryWriteExclusive64(u64 vaddr, std::uint64_t value, std::uint64_t expected) override {
        if (vaddr == HookedAddress) {
            Callback();
        }
        return A64TestEnv::MemoryWriteExclusive64(vaddr, value, expected);
    }

    u64 Call(u64 pc, u64 argument) {
        Jit().SetPC(pc);
        Jit().SetRegister(0, argument);
        HaltReason hr;
        do {
            ticks_left = 1000000;
            hr = Jit().Run();
        } while (!Has(hr, HaltReason::UserDefined1));
        return Jit().GetRegister(0);
    }

private:
    void Callback() {
        level++;
        if (level == jits.size()) {
            jits.push_back(jits.front()->MakeNested());
        }
        on_callback();
        level--;
    }
};

}  // namespace

TEST_CASE("A64: A nested run has the code of the others and its own registers", "[a64]") {
    NestedEnv env;
    env.code_mem = {
        0xd2800141,  // MOV X1, #10
        0xd4000021,  // SVC #1
        0x8b010000,  // ADD X0, X0, X1
        0xd41fffe1,  // SVC #0xffff
        0x14000000,  // B .

        0xd2800281,  // MOV X1, #20
        0x8b010000,  // ADD X0, X0, X1
        0xd41fffe1,  // SVC #0xffff
        0x14000000,  // B .
    };

    REQUIRE(env.Call(20, 1) == 21);
    const size_t code_reads = env.code_reads;

    u64 nested_result = 0;
    size_t nested_code_reads = 0;
    env.on_callback = [&] {
        const size_t before = env.code_reads;
        nested_result = env.Call(20, 2);
        nested_code_reads = env.code_reads - before;
    };
    REQUIRE(env.Call(0, 100) == 110);
    REQUIRE(nested_result == 22);
    REQUIRE(code_reads > 0);
    REQUIRE(nested_code_reads == 0);
}

TEST_CASE("A64: To drop code during nested runs leaves that of the suspended ones", "[a64]") {
    NestedEnv env;
    env.code_mem = {
        0xaa0003e2,  // MOV X2, X0
        0xb4000082,  // CBZ X2, +16
        0xd4000021,  // SVC #1
        0xd1000442,  // SUB X2, X2, #1
        0x17fffffd,  // B -12
        0xd2800020,  // MOV X0, #1
        0xd41fffe1,  // SVC #0xffff
        0x14000000,  // B .
    };
    const u64 changed = 20;

    size_t calls = 0;
    std::function<void()> drop;
    env.on_callback = [&] {
        calls++;
        drop();
        if (env.level < 4) {
            const u64 result = env.Call(0, 2);
            REQUIRE(result == ((env.code_mem[changed / 4] >> 5) & 0xffff));
        }
        drop();
    };

    SECTION("all of it") {
        drop = [&] { env.Jit().ClearCache(); };
    }
    SECTION("all of it, by the first one") {
        drop = [&] { env.jits.front()->ClearCache(); };
    }
    SECTION("an option") {
        drop = [&] { env.Jit().SetEndBlockAfterMemoryAccess(calls % 2 == 0); };
    }
    SECTION("changed code") {
        drop = [&] {
            env.code_mem[changed / 4] += 1 << 5;
            env.Jit().InvalidateCacheRange(changed, 4);
        };
    }

    const u64 result = env.Call(0, 2);
    REQUIRE(result == ((env.code_mem[changed / 4] >> 5) & 0xffff));
    REQUIRE(calls == 2 + 4 + 8 + 16);
}

TEST_CASE("A64: The code cache gets full during nested runs", "[a64]") {
    // The x64 backend has almost 4 MB of code and constants of its own, and both leave the last MB free
    NestedEnv env{5632 * 1024};
    constexpr size_t Blocks = 120000;
    for (size_t i = 0; i < Blocks; i++) {
        if (i % (Blocks / 2) == Blocks / 4) {
            env.code_mem.push_back(0xd4000021);  // SVC #1
        }
        env.code_mem.push_back(0x91000400);  // ADD X0, X0, #1
        env.code_mem.push_back(0x14000001);  // B +4
    }
    env.code_mem.push_back(0xd41fffe1);  // SVC #0xffff
    env.code_mem.push_back(0x14000000);  // B .

    size_t calls = 0;
    env.on_callback = [&] {
        calls++;
        if (env.level < 3) {
            REQUIRE(env.Call(0, env.level) == Blocks + env.level);
        }
    };
    REQUIRE(env.Call(0, 0) == Blocks);
    REQUIRE(calls == 2 + 4 + 8);
    REQUIRE(env.Call(0, 5) == Blocks + 5);
    REQUIRE(env.code_reads > 2 * env.code_mem.size());
}

TEST_CASE("A64: An exclusive access goes on after a nested run", "[a64]") {
    NestedEnv env;
    env.code_mem = {
        0xd2820001,  // MOV X1, #0x1000
        0xd2860004,  // MOV X4, #0x3000
        0xf9000020,  // STR X0, [X1]
        0xc85f7c22,  // LDXR X2, [X1]
        0xf9400085,  // LDR X5, [X4]
        0x91000442,  // ADD X2, X2, #1
        0xc8037c22,  // STXR W3, X2, [X1]
        0xaa0303e0,  // MOV X0, X3
        0xd41fffe1,  // SVC #0xffff
        0x14000000,  // B .

        0xd2840001,  // MOV X1, #0x2000
        0xc85f7c22,  // LDXR X2, [X1]
        0xc8037c20,  // STXR W3, X0, [X1]
        0xaa0303e0,  // MOV X0, X3
        0xd41fffe1,  // SVC #0xffff
        0x14000000,  // B .
    };
    env.on_callback = [&] {
        REQUIRE(env.Call(40, 7) == 0);
    };
    REQUIRE(env.Call(0, 41) == 0);
    REQUIRE(env.MemoryRead64(0x1000) == 42);
    REQUIRE(env.MemoryRead64(0x2000) == 7);
}

TEST_CASE("A64: Runs nested in the callbacks of an exclusive access have the monitor", "[a64]") {
    NestedEnv env;
    env.code_mem = {
        0xd2860001,  // MOV X1, #0x3000
        0xc85f7c22,  // LDXR X2, [X1]
        0x91000442,  // ADD X2, X2, #1
        0xc8037c22,  // STXR W3, X2, [X1]
        0xaa0303e0,  // MOV X0, X3
        0xd41fffe1,  // SVC #0xffff
        0x14000000,  // B .

        0xd2840001,  // MOV X1, #0x2000
        0xc85f7c22,  // LDXR X2, [X1]
        0x91000442,  // ADD X2, X2, #1
        0xc8037c22,  // STXR W3, X2, [X1]
        0xaa0303e0,  // MOV X0, X3
        0xd41fffe1,  // SVC #0xffff
        0x14000000,  // B .
    };
    env.MemoryWrite64(HookedAddress, 41);
    env.MemoryWrite64(0x2000, 0);
    size_t calls = 0;
    env.on_callback = [&] {
        calls++;
        if (env.level == 1) {
            REQUIRE(env.Call(0, 0) == 0);  // The same access, whose callbacks begin runs too
        }
        REQUIRE(env.Call(28, 0) == 0);
    };
    REQUIRE(env.Call(0, 0) == 0);
    REQUIRE(calls == 2 + 2 * 2);
    REQUIRE(env.A64TestEnv::MemoryRead64(0x2000) == calls);
    // The load has the value that the runs in its callback stored, and the store replaces that of the runs in its own
    REQUIRE(env.A64TestEnv::MemoryRead64(HookedAddress) == 43);
}
