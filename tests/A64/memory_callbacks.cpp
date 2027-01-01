/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <cstring>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 page_size = 0x1000;
constexpr u64 data_start = 0x10000;
constexpr size_t address_space_bits = 20;

/// Has a page in the page table and another one behind it that is not there
struct AbortingEnv final : A64TestEnv {
    alignas(16) std::array<u8, 2 * page_size> data{};
    A64::Jit* jit = nullptr;
    bool aborts = false;
    size_t calls = 0;

    u8* Access(u64 vaddr) {
        calls++;
        if (aborts && vaddr >= data_start + page_size) {
            jit->HaltExecution(HaltReason::MemoryAbort);
        }
        return &data.at(vaddr - data_start);
    }
    template<typename T>
    T Read(u64 vaddr) {
        T value;
        std::memcpy(&value, Access(vaddr), sizeof(value));
        return value;
    }

    std::uint64_t MemoryRead64(u64 vaddr) override { return Read<u64>(vaddr); }
    A64::Vector MemoryRead128(u64 vaddr) override { return Read<A64::Vector>(vaddr); }
    void MemoryWrite64(u64 vaddr, std::uint64_t value) override { std::memcpy(Access(vaddr), &value, sizeof(value)); }
    void MemoryWrite128(u64 vaddr, A64::Vector value) override { std::memcpy(Access(vaddr), &value, sizeof(value)); }
    bool MemoryWriteExclusive64(u64 vaddr, std::uint64_t value, std::uint64_t) override {
        MemoryWrite64(vaddr, value);
        return true;
    }
};

}  // namespace

TEST_CASE("A64: A memory callback stops at the instruction", "[a64]") {
    std::array<u8*, size_t(1) << (address_space_bits - 12)> page_table{};

    for (const bool with_page_table : {false, true}) {
        for (const bool precise : {false, true}) {
            struct Access {
                const char* name;
                u32 instruction;
                u64 before_second_page;
            };
            for (const Access& access : std::vector<Access>{
                     {"ldr x1, [x5]", 0xF94000A1, 0},
                     {"str x1, [x5]", 0xF90000A1, 0},
                     {"ldp x1, x2, [x5]", 0xA94008A1, 8},
                     {"stp x1, x2, [x5]", 0xA90008A1, 8},
                     {"ldp x1, x2, [sp]", 0xA9400BE1, 8},
                     {"stp x1, x2, [sp]", 0xA9000BE1, 8},
                     {"ldr q1, [x5]", 0x3DC000A1, 0},
                     {"ldp q1, q2, [x5]", 0xAD4008A1, 16},
                     {"stp q1, q2, [sp]", 0xAD000BE1, 16},
                     {"ldxr x1, [x5]", 0xC85F7CA1, 0},
                     {"ldar x1, [x5]", 0xC8DFFCA1, 0},
                 }) {
                CAPTURE(with_page_table, precise, access.name);

                AbortingEnv env;
                env.code_mem = {
                    0xD503201F,  // nop
                    access.instruction,
                    0x91000463,  // add x3, x3, #1
                    0x14000000,  // b .
                };
                for (size_t i = 0; i < env.data.size(); i++) {
                    env.data[i] = static_cast<u8>(i * 7 + (i >> 8));
                }
                page_table[data_start >> 12] = with_page_table ? env.data.data() : nullptr;

                ExclusiveMonitor monitor{1};
                A64::UserConfig conf;
                conf.callbacks = &env;
                conf.global_monitor = &monitor;
                conf.precise_memory_callbacks = precise;
                conf.check_halt_on_memory_access = !precise;
                if (with_page_table) {
                    conf.page_table = reinterpret_cast<void**>(page_table.data());
                    conf.page_table_address_space_bits = address_space_bits;
                    conf.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
                    conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
                }
                A64::Jit jit{conf};
                env.jit = &jit;

                const u64 address = data_start + page_size - access.before_second_page;
                jit.SetRegister(1, 0x1111'1111'1111'1111);
                jit.SetRegister(2, 0x2222'2222'2222'2222);
                jit.SetRegister(5, address);
                jit.SetSP(address);
                jit.SetVector(1, {0x1111, 0x1112});
                jit.SetVector(2, {0x2221, 0x2222});
                const auto registers = jit.GetRegisters();
                const auto vectors = jit.GetVectors();

                env.aborts = true;
                env.ticks_left = 20;
                REQUIRE(Has(jit.Run(), HaltReason::MemoryAbort));
                REQUIRE(jit.GetPC() == 4);
                REQUIRE(jit.GetRegisters() == registers);
                REQUIRE(jit.GetVectors() == vectors);

                env.aborts = false;
                env.calls = 0;
                env.ticks_left = 20;
                jit.Run();
                REQUIRE(env.calls != 0);
                REQUIRE(jit.GetPC() == 12);
                REQUIRE(jit.GetRegister(3) == 1);

                std::array<u64, 4> words;
                std::memcpy(words.data(), &env.data[address - data_start], sizeof(words));
                const bool quad = access.name[4] == 'q';
                const bool pair = access.name[2] == 'p';
                if (quad) {
                    REQUIRE(jit.GetVector(1) == A64::Vector{words[0], words[1]});
                    if (pair) {
                        REQUIRE(jit.GetVector(2) == A64::Vector{words[2], words[3]});
                    }
                } else {
                    REQUIRE(jit.GetRegister(1) == words[0]);
                    if (pair) {
                        REQUIRE(jit.GetRegister(2) == words[1]);
                    }
                }
            }
        }
    }
}
