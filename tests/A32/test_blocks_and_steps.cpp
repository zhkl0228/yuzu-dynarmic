/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/bit_cast.hpp>

#include "../fp_flags.h"
#include "./testenv.h"
#include "dynarmic/interface/A32/a32.h"

using namespace Dynarmic;

namespace {

constexpr u32 page_size = 0x1000;
constexpr u32 data_start = 0x10000;
constexpr size_t data_pages = 4;
/// Pages 0, 1 and 3 of the data are in the page table, which page 2 is not
constexpr u32 middle_of_mapped = data_start + page_size;
constexpr u32 end_of_mapped = data_start + 2 * page_size;

using PageTable = std::array<u8*, A32::UserConfig::NUM_PAGE_TABLE_ENTRIES>;

struct DataEnv final : ArmTestEnv {
    alignas(16) std::array<u8, data_pages * page_size> data{};
    PageTable& page_table;

    DataEnv(std::mt19937& rng, PageTable& page_table, bool with_page_table)
            : page_table(page_table) {
        for (u8& byte : data) {
            byte = static_cast<u8>(rng());
        }
        for (const size_t page : {0, 1, 3}) {
            page_table[(data_start >> 12) + page] = with_page_table ? &data[page * page_size] : nullptr;
        }
    }

    template<typename T>
    T Read(u32 vaddr) {
        RaiseAllFlagsOfHost();
        T value;
        std::memcpy(&value, &data.at(vaddr - data_start), sizeof(T));
        return value;
    }
    template<typename T>
    void Write(u32 vaddr, T value) {
        RaiseAllFlagsOfHost();
        std::memcpy(&data.at(vaddr - data_start), &value, sizeof(T));
    }

    std::uint8_t MemoryRead8(u32 vaddr) override { return Read<u8>(vaddr); }
    std::uint16_t MemoryRead16(u32 vaddr) override { return Read<u16>(vaddr); }
    std::uint32_t MemoryRead32(u32 vaddr) override { return Read<u32>(vaddr); }
    std::uint64_t MemoryRead64(u32 vaddr) override { return Read<u64>(vaddr); }
    void MemoryWrite8(u32 vaddr, std::uint8_t value) override { Write(vaddr, value); }
    void MemoryWrite16(u32 vaddr, std::uint16_t value) override { Write(vaddr, value); }
    void MemoryWrite32(u32 vaddr, std::uint32_t value) override { Write(vaddr, value); }
    void MemoryWrite64(u32 vaddr, std::uint64_t value) override { Write(vaddr, value); }

    A32::UserConfig Config() {
        A32::UserConfig conf;
        conf.callbacks = this;
        conf.page_table = &page_table;
        conf.detect_misaligned_access_via_page_table = 16 | 32 | 64;
        conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
        return conf;
    }
};

struct Generator {
    std::mt19937& rng;
    std::vector<u32>& code;

    u32 Below(u32 count) { return rng() % count; }
    // The fields of the registers, of which a few are used so that the instructions depend on each other
    u32 R() { return Below(6); }
    u32 Rn() { return R() << 16; }
    u32 Rd() { return R() << 12; }
    u32 Rs() { return R() << 8; }
    u32 Rm() { return R(); }
    /// Has an address within the data at the start, and nothing else writes it
    u32 Base() { return (Below(2) ? 13 : 8 + Below(3)) << 16; }
    u32 Shift() { return Below(3) ? 0 : Below(128) << 5; }
    u32 Sd() { return Below(2) << 22 | Below(4) << 12; }
    u32 Sn() { return Below(2) << 7 | Below(4) << 16; }
    u32 Sm() { return Below(2) << 5 | Below(4); }
    u32 Dd() { return Below(4) << 12; }
    u32 Dn() { return Below(4) << 16; }
    u32 Dm() { return Below(4); }
    u32 Qd() { return 2 * Below(2) << 12; }
    u32 Qn() { return 2 * Below(2) << 16; }
    u32 Qm() { return 2 * Below(2); }
    u32 List() { return 1 + Below(63); }

    void Emit() {
        u32 instruction = Instruction();
        if ((instruction >> 28) == 0xE && Below(8) == 0) {
            instruction = (instruction & 0x0FFF'FFFF) | Below(14) << 28;
        }
        code.push_back(instruction);
    }

    u32 Instruction() {
        switch (Below(66)) {
        case 0: return 0xE0800000 | Rn() | Rd() | Rm() | Shift();       // ADD
        case 1: return 0xE0900000 | Rn() | Rd() | Rm() | Shift();       // ADDS
        case 2: return 0xE0500000 | Rn() | Rd() | Rm() | Shift();       // SUBS
        case 3: return 0xE0B00000 | Rn() | Rd() | Rm();                 // ADCS
        case 4: return 0xE0C00000 | Rn() | Rd() | Rm();                 // SBC
        case 5: return 0xE0100000 | Rn() | Rd() | Rm() | Shift();       // ANDS
        case 6: return 0xE0300000 | Rn() | Rd() | Rm();                 // EORS
        case 7: return 0xE1800000 | Rn() | Rd() | Rm() | Shift();       // ORR
        case 8: return 0xE1500000 | Rn() | Rm();                        // CMP
        case 9: return 0xE1100000 | Rn() | Rm() | Shift();              // TST
        case 10: return 0xE2800000 | Rn() | Rd() | Below(4096);         // ADD
        case 11: return 0xE2500000 | Rn() | Rd() | Below(4096);         // SUBS
        case 12: return 0xE1B00000 | Rd() | Rm() | Below(128) << 5;     // MOVS
        case 13: return 0xE0100090 | Rn() | Rs() | Rm();                // MULS
        case 14: {
            const u32 low = R();
            return 0xE0800090 | ((low + 1) % 6) << 16 | low << 12 | Rs() | Rm();  // UMULL
        }
        case 15: {
            const u32 lsb = Below(32);
            return (Below(2) ? 0xE7E00050 : 0xE7A00050) | Below(32 - lsb) << 16 | Rd() | lsb << 7 | Rm();  // UBFX, SBFX
        }
        case 16: {
            const u32 lsb = Below(32);
            return 0xE7C00010 | (lsb + Below(32 - lsb)) << 16 | Rd() | lsb << 7 | Rm();  // BFI
        }
        case 17: return 0xE6EF0070 | Rd() | Rm();                       // UXTB
        case 18: return 0xE6BF0070 | Rd() | Rm();                       // SXTH
        case 19: return 0xE10F0000 | Rd();                              // MRS CPSR
        case 20: return 0xE128F000 | Rm();                              // MSR CPSR_f
        case 21: return 0xE1000050 | Rn() | Rd() | Rm();                // QADD
        case 22: return 0xE6100F90 | Rn() | Rd() | Rm();                // SADD8
        case 23: return 0xE6800FB0 | Rn() | Rd() | Rm();                // SEL
        case 24: return 0xE3A00000 | Rd();                              // MOV #0
        case 25: return 0xEE300A00 | Sd() | Sn() | Sm();                // VADD.F32
        case 26: return 0xEE300B00 | Dd() | Dn() | Dm();                // VADD.F64
        case 27: return 0xEE300A40 | Sd() | Sn() | Sm();                // VSUB.F32
        case 28: return 0xEE200A00 | Sd() | Sn() | Sm();                // VMUL.F32
        case 29: return 0xEE200B00 | Dd() | Dn() | Dm();                // VMUL.F64
        case 30: return 0xEE800B00 | Dd() | Dn() | Dm();                // VDIV.F64
        case 31: return 0xEE000A00 | Sd() | Sn() | Sm();                // VMLA.F32
        case 32: return 0xEEB10A40 | Sd() | Sm();                       // VNEG.F32
        case 33: return 0xEEB10BC0 | Dd() | Dm();                       // VSQRT.F64
        case 34: return 0xEEB70AC0 | Dd() | Sm();                       // VCVT.F64.F32
        case 35: return 0xEEB70BC0 | Sd() | Dm();                       // VCVT.F32.F64
        case 36: return 0xEEB40A40 | Sd() | Sm();                       // VCMP.F32
        case 37: return 0xEEB40B40 | Dd() | Dm();                       // VCMP.F64
        case 38: return 0xEEF1FA10;                                     // VMRS APSR_nzcv
        case 39: return 0xEEF10A10 | Rd();                              // VMRS
        case 40: return 0xEEE10A10 | 11 << 12;                          // VMSR, of 0
        case 41: return 0xEE000A10 | Sn() | Rd();                       // VMOV S, R
        case 42: return 0xEE100A10 | Sn() | Rd();                       // VMOV R, S
        case 43: return 0xEC400B10 | Rn() | Rd() | Dm();                // VMOV D, R, R
        case 44: {
            const u32 low = R();
            return 0xEC500B10 | ((low + 1) % 6) << 16 | low << 12 | Dm();  // VMOV R, R, D
        }
        case 45: return 0xEEBD0AC0 | Sd() | Sm();                       // VCVT.S32.F32
        case 46: return 0xEEB80AC0 | Sd() | Sm();                       // VCVT.F32.S32
        case 47: return 0xEEB80BC0 | Dd() | Sm();                       // VCVT.F64.S32
        case 48: return 0xEEBD0BC0 | Sd() | Dm();                       // VCVT.S32.F64
        case 49: return 0xF2000D40 | Qd() | Qn() | Qm();                // VADD.F32 Q
        case 50: return 0xF2200840 | Qd() | Qn() | Qm();                // VADD.I32 Q
        case 51: return 0xEEA00B10 | Qn() | Rd();                       // VDUP.32 Q
        default: return Access();
        }
    }

    u32 Access() {
        switch (Below(18)) {
        case 0: return 0xE5900000 | Base() | Rd() | 4 * Below(16);      // LDR
        case 1: return 0xE5800000 | Base() | Rd() | 4 * Below(16);      // STR
        case 2: return 0xE5D00000 | Base() | Rd() | Below(64);          // LDRB
        case 3: return 0xE1C000B0 | Base() | Rd() | Below(16);          // STRH
        case 4: return 0xE1C000D0 | Base() | 2 * Below(3) << 12 | Below(16);  // LDRD
        case 5: return 0xE1C000F0 | Base() | 2 * Below(3) << 12 | Below(16);  // STRD
        case 6: return 0xE8900000 | Base() | List();                    // LDM
        case 7: return 0xE9100000 | Base() | List();                    // LDMDB
        case 8: return 0xE8800000 | Base() | List();                    // STM
        case 9: return 0xE9000000 | Base() | List();                    // STMDB
        case 10: return 0xED900A00 | Base() | Sd() | Below(16);         // VLDR S
        case 11: return 0xED800A00 | Base() | Sd() | Below(16);         // VSTR S
        case 12: return 0xED900B00 | Base() | Dd() | Below(16);         // VLDR D
        case 13: return 0xED800B00 | Base() | Dd() | Below(16);         // VSTR D
        case 14: return 0xEC900B00 | Base() | Dd() | 2 * (1 + Below(4));  // VLDM
        case 15: return 0xEC800B00 | Base() | Dd() | 2 * (1 + Below(4));  // VSTM
        case 16: return 0xF4200A8F | Base() | Qd();                     // VLD1
        default: return 0xF4000A8F | Base() | Qd();                     // VST1
        }
    }
};

struct State {
    std::array<u32, 16> registers;
    std::array<u32, 64> ext_registers;
    u32 cpsr;
    u32 fpscr;
    std::array<u8, data_pages * page_size> data;
};

/// Runs until the end of the code, by single steps or not
State Run(const std::vector<u32>& program, unsigned seed, PageTable& page_table, bool with_page_table, bool steps) {
    std::mt19937 rng{seed};
    DataEnv env{rng, page_table, with_page_table};
    env.code_mem = program;
    A32::Jit jit{env.Config()};

    for (size_t i = 0; i < 6; i++) {
        jit.Regs()[i] = rng() % 4 ? static_cast<u32>(rng()) : rng() % 3;
    }
    jit.Regs()[8] = middle_of_mapped - rng() % 32;
    jit.Regs()[9] = end_of_mapped - 64 + rng() % 128;
    jit.Regs()[10] = data_start + 128 + 4 * (rng() % 256);
    // The pages around this one are looked up as those of a stack
    jit.Regs()[13] = rng() % 2 ? middle_of_mapped - rng() % 32 : end_of_mapped - 64 + rng() % 128;
    for (u32& value : jit.ExtRegs()) {
        value = rng() % 5 ? mcl::bit_cast<u32>((static_cast<int>(rng() % 2000) - 1000) / 7.0f) : static_cast<u32>(rng());
    }
    jit.SetCpsr(0x10 | (rng() & 0xF80F'0000));

    const u32 end = static_cast<u32>(4 * (program.size() - 1));
    if (steps) {
        while (jit.Regs()[15] != end) {
            env.ticks_left = 1;
            jit.Step();
        }
    } else {
        env.ticks_left = program.size() * 2;
        jit.Run();
        REQUIRE(jit.Regs()[15] == end);
    }

    return {jit.Regs(), jit.ExtRegs(), jit.Cpsr(), jit.Fpscr(), env.data};
}

}  // namespace

TEST_CASE("arm: Blocks do what the steps of their instructions do", "[arm][A32]") {
    std::mt19937 seeds{0x5eed};
    const auto page_table = std::make_unique<PageTable>();

    for (size_t i = 0; i < 5000; i++) {
        const unsigned seed = seeds();
        CAPTURE(i, seed);

        std::mt19937 rng{seed};
        std::vector<u32> program;
        Generator generator{rng, program};
        for (size_t count = 4 + rng() % 40; count > 0; count--) {
            generator.Emit();
        }
        program.push_back(ArmTestEnv::infinite_loop);

        const bool with_page_table = rng() % 4 != 0;
        const State expected = Run(program, seed, *page_table, with_page_table, true);
        const State actual = Run(program, seed, *page_table, with_page_table, false);

        CAPTURE(with_page_table, program);
        REQUIRE(actual.registers == expected.registers);
        REQUIRE(actual.ext_registers == expected.ext_registers);
        REQUIRE(actual.cpsr == expected.cpsr);
        REQUIRE(actual.fpscr == expected.fpscr);
        REQUIRE((actual.data == expected.data));
    }
}
