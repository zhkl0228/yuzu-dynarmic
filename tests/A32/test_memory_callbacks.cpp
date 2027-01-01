/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <cstring>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u32 page_size = 0x1000;
constexpr u32 data_start = 0x10000;
constexpr u32 it_bits = 0x0600'FC00;

using PageTable = std::array<u8*, A32::UserConfig::NUM_PAGE_TABLE_ENTRIES>;

/// Has a page in the page table and another one behind it that is not there
template<typename Env>
struct AbortingEnv final : Env {
    alignas(16) std::array<u8, 2 * page_size> data{};
    A32::Jit* jit = nullptr;
    bool aborts = false;
    size_t calls = 0;

    u8* Access(u32 vaddr) {
        calls++;
        if (aborts && vaddr >= data_start + page_size) {
            jit->HaltExecution(HaltReason::MemoryAbort);
        }
        return &data.at(vaddr - data_start);
    }

    std::uint32_t MemoryRead32(u32 vaddr) override {
        u32 value;
        std::memcpy(&value, Access(vaddr), sizeof(value));
        return value;
    }
    void MemoryWrite32(u32 vaddr, std::uint32_t value) override {
        std::memcpy(Access(vaddr), &value, sizeof(value));
    }
    bool MemoryWriteExclusive32(u32 vaddr, std::uint32_t value, std::uint32_t) override {
        MemoryWrite32(vaddr, value);
        return true;
    }
};

}  // namespace

TEST_CASE("thumb: A memory callback stops at the instruction in an IT block", "[thumb][A32]") {
    const auto page_table = std::make_unique<PageTable>();

    for (const bool with_page_table : {false, true}) {
        for (const bool precise : {false, true}) {
            struct Access {
                const char* name;
                std::vector<u16> code;
                bool load;
                size_t second_register = 0;  // of two words, whose first one is on the page that is there
            };
            for (const Access& access : std::vector<Access>{
                     {"ldr r2, [r5]", {0x682A}, true},
                     {"str r2, [r5]", {0x602A}, false},
                     {"ldm r5!, {r2, r3}", {0xCD0C}, true, 3},
                     {"ldm r5, {r2, r5}", {0xCD24}, true, 5},
                     {"ldm.w r5, {r2, r5}", {0xE895, 0x0024}, true, 5},
                     {"ldm.w r5!, {r2, r3}", {0xE8B5, 0x000C}, true, 3},
                     {"stm r5!, {r2, r3}", {0xC50C}, false, 3},
                     {"ldrex r2, [r5]", {0xE855, 0x2F00}, true},
                 }) {
                CAPTURE(with_page_table, precise, access.name);

                AbortingEnv<ThumbTestEnv> env;
                env.code_mem = {
                    0x4280,  // cmp r0, r0
                    0xBF02,  // ittt eq
                    0x6821,  // ldr r1, [r4]
                };
                env.code_mem.insert(env.code_mem.end(), access.code.begin(), access.code.end());
                env.code_mem.push_back(0x468A);  // mov r10, r1
                const u32 end = static_cast<u32>(env.code_mem.size() * 2);
                env.PadCodeMem();
                for (size_t i = 0; i < env.data.size(); i++) {
                    env.data[i] = static_cast<u8>(i * 7 + (i >> 8));
                }
                (*page_table)[data_start >> 12] = with_page_table ? env.data.data() : nullptr;

                ExclusiveMonitor monitor{1};
                A32::UserConfig conf;
                conf.callbacks = &env;
                conf.global_monitor = &monitor;
                conf.precise_memory_callbacks = precise;
                conf.check_halt_on_memory_access = !precise;
                if (with_page_table) {
                    conf.page_table = page_table.get();
                    conf.detect_misaligned_access_via_page_table = 16 | 32 | 64;
                    conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
                }
                A32::Jit jit{conf};
                env.jit = &jit;

                const auto word_at = [&](u32 offset) {
                    u32 value;
                    std::memcpy(&value, &env.data[offset], sizeof(value));
                    return value;
                };

                const u32 offset = page_size - (access.second_register ? 4 : 0);
                jit.Regs()[2] = 0x2222'2222;
                jit.Regs()[3] = 0x3333'3333;
                jit.Regs()[4] = data_start + 0x40;
                jit.Regs()[5] = data_start + offset;
                jit.SetCpsr(0x0000'0030);

                // The callback for the second page aborts
                env.aborts = true;
                env.ticks_left = 20;
                REQUIRE(Has(jit.Run(), HaltReason::MemoryAbort));
                REQUIRE(jit.Regs()[15] == 6);
                // Two of the three instructions are left
                REQUIRE((jit.Cpsr() & it_bits) == 1 << 10);
                REQUIRE(jit.Regs()[1] == word_at(0x40));
                // The instruction can run again. An LDM may have loaded other registers than its base.
                REQUIRE(jit.Regs()[5] == data_start + offset);

                env.aborts = false;
                env.calls = 0;
                env.ticks_left = 20;
                jit.Run();
                REQUIRE(env.calls != 0);
                REQUIRE(jit.Regs()[15] == end);
                REQUIRE((jit.Cpsr() & (it_bits | 0x20)) == 0x20);
                REQUIRE(jit.Regs()[10] == word_at(0x40));
                REQUIRE(jit.Regs()[2] == (access.load ? word_at(offset) : 0x2222'2222));
                REQUIRE(word_at(offset) == jit.Regs()[2]);
                if (access.second_register) {
                    REQUIRE(jit.Regs()[access.second_register] == word_at(offset + 4));
                }
                if (access.second_register != 3 || !access.load) {
                    REQUIRE(jit.Regs()[3] == 0x3333'3333);
                }
            }
        }
    }
}

TEST_CASE("arm: An abort of LDM leaves its base", "[arm][A32]") {
    for (const u32 ldm : {
             0xE895'0024,  // ldm r5, {r2, r5}
             0xE895'0060,  // ldm r5, {r5, r6}
         }) {
        CAPTURE(ldm);

        AbortingEnv<ArmTestEnv> env;
        env.code_mem = {ldm};
        env.PadCodeMem();

        A32::UserConfig conf;
        conf.callbacks = &env;
        conf.precise_memory_callbacks = true;
        A32::Jit jit{conf};
        env.jit = &jit;
        jit.Regs()[5] = data_start + page_size - 4;
        jit.SetCpsr(0x0000'0010);

        env.aborts = true;
        env.ticks_left = 20;
        REQUIRE(Has(jit.Run(), HaltReason::MemoryAbort));
        REQUIRE(jit.Regs()[15] == 0);
        REQUIRE(jit.Regs()[5] == data_start + page_size - 4);
    }
}
