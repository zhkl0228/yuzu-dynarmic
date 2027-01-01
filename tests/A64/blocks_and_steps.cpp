/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <cstring>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/bit_cast.hpp>
#include <oaknut/oaknut.hpp>

#include "../fp_flags.h"
#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;
using namespace oaknut::util;

namespace {

using oaknut::DElem, oaknut::DReg, oaknut::QReg, oaknut::SElem, oaknut::SReg, oaknut::VReg_2D, oaknut::VReg_4S, oaknut::WReg, oaknut::XReg;

constexpr u64 page_size = 0x1000;
constexpr u64 data_start = 0x10000;
constexpr size_t data_pages = 4;
/// Pages 0, 1 and 3 of the data are in the page table, which page 2 is not
constexpr u64 middle_of_mapped = data_start + page_size;
constexpr u64 end_of_mapped = data_start + 2 * page_size;

struct DataEnv final : A64TestEnv {
    alignas(16) std::array<u8, data_pages * page_size> data{};
    std::vector<void*> page_table = std::vector<void*>(size_t(1) << (24 - 12));

    explicit DataEnv(std::mt19937& rng, bool with_page_table) {
        for (u8& byte : data) {
            byte = static_cast<u8>(rng());
        }
        if (with_page_table) {
            for (const size_t page : {0, 1, 3}) {
                page_table[(data_start >> 12) + page] = &data[page * page_size];
            }
        }
    }

    template<typename T>
    T Read(u64 vaddr) {
        RaiseAllFlagsOfHost();
        T value;
        std::memcpy(&value, &data.at(vaddr - data_start), sizeof(T));
        return value;
    }
    template<typename T>
    void Write(u64 vaddr, const T& value) {
        RaiseAllFlagsOfHost();
        std::memcpy(&data.at(vaddr - data_start), &value, sizeof(T));
    }

    std::uint8_t MemoryRead8(u64 vaddr) override { return Read<u8>(vaddr); }
    std::uint16_t MemoryRead16(u64 vaddr) override { return Read<u16>(vaddr); }
    std::uint32_t MemoryRead32(u64 vaddr) override { return Read<u32>(vaddr); }
    std::uint64_t MemoryRead64(u64 vaddr) override { return Read<u64>(vaddr); }
    Vector MemoryRead128(u64 vaddr) override { return Read<Vector>(vaddr); }
    void MemoryWrite8(u64 vaddr, std::uint8_t value) override { Write(vaddr, value); }
    void MemoryWrite16(u64 vaddr, std::uint16_t value) override { Write(vaddr, value); }
    void MemoryWrite32(u64 vaddr, std::uint32_t value) override { Write(vaddr, value); }
    void MemoryWrite64(u64 vaddr, std::uint64_t value) override { Write(vaddr, value); }
    void MemoryWrite128(u64 vaddr, Vector value) override { Write(vaddr, value); }

    A64::UserConfig Config() {
        A64::UserConfig conf{this};
        conf.page_table = page_table.data();
        conf.page_table_address_space_bits = 24;
        conf.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
        conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
        return conf;
    }
};

struct Generator {
    std::mt19937& rng;
    oaknut::VectorCodeGenerator& code;

    int Below(int count) { return static_cast<int>(rng() % static_cast<unsigned>(count)); }
    int R() { return Below(6); }
    WReg W() { return WReg{R()}; }
    XReg X() { return XReg{R()}; }
    SReg S() { return SReg{R()}; }
    DReg D() { return DReg{R()}; }
    QReg Q() { return QReg{R()}; }
    VReg_4S V4S() { return VReg_4S{R()}; }
    VReg_2D V2D() { return VReg_2D{R()}; }
    /// Has an address within the data at the start, and nothing writes it
    oaknut::XRegSp Base() {
        switch (const int base = Below(6)) {
        case 0: case 1: case 2: return XReg{20 + base};
        case 3: return X29;
        default: return SP;
        }
    }
    oaknut::Cond Condition() { return static_cast<oaknut::Cond>(Below(14)); }

    void Emit() {
        switch (Below(62)) {
        case 0: return code.ADD(W(), W(), W());
        case 1: return code.ADD(X(), X(), X());
        case 2: return code.ADDS(W(), W(), W());
        case 3: return code.SUBS(X(), X(), X());
        case 4: return code.SUB(W(), W(), Below(4096));
        case 5: return code.ADD(X(), X(), Below(4096));
        case 6: return code.SUBS(W(), W(), Below(4096));
        case 7: return code.ADCS(X(), X(), X());
        case 8: return code.SBC(W(), W(), W());
        case 9: return code.ANDS(W(), W(), W());
        case 10: return code.EOR(X(), X(), X());
        case 11: return code.CSEL(W(), W(), W(), Condition());
        case 12: return code.CSEL(X(), X(), X(), Condition());
        case 13: return code.CSINC(W(), W(), W(), Condition());
        case 14: return code.CSNEG(X(), X(), X(), Condition());
        case 15: return code.CCMP(W(), W(), Below(16), Condition());
        case 16: return code.CCMP(X(), Below(32), Below(16), Condition());
        case 17: return code.MOV(W(), 0);
        case 18: return code.MOVN(X(), Below(65536));
        case 19: return code.MADD(W(), W(), W(), W());
        case 20: return EmitBitField();
        case 21: return EmitBitField();
        case 22: return code.FADD(S(), S(), S());
        case 23: return code.FADD(D(), D(), D());
        case 24: return code.FMUL(S(), S(), S());
        case 25: return code.FMUL(D(), D(), D());
        case 26: return code.FDIV(D(), D(), D());
        case 27: return code.FMADD(D(), D(), D(), D());
        case 28: return code.FSUB(S(), S(), S());
        case 29: return code.FNEG(D(), D());
        case 30: return code.FSQRT(S(), S());
        case 31: return code.FCVT(D(), S());
        case 32: return code.FCVT(S(), D());
        case 33: return code.FCMP(D(), D());
        case 34: return code.FCMPE(S(), 0);
        case 35: return code.FCSEL(D(), D(), D(), Condition());
        case 36: return code.FCSEL(S(), S(), S(), Condition());
        case 37: return code.FMOV(X(), D());
        case 38: return code.FMOV(D(), X());
        case 39: return code.FMOV(W(), S());
        case 40: return code.FMOV(S(), W());
        case 41: return code.FMOV(D(), D());
        case 42: return code.SCVTF(D(), W());
        case 43: return code.SCVTF(D(), X());
        case 44: return code.UCVTF(S(), W());
        case 45: return code.FCVTZS(X(), D());
        case 46: return code.FCVTZU(W(), S());
        case 47: return code.FADD(V4S(), V4S(), V4S());
        case 48: return code.ADD(V2D(), V2D(), V2D());
        case 49: return code.DUP(V4S(), SElem{R(), static_cast<unsigned>(Below(4))});
        case 50: return code.MOV(DElem{R(), static_cast<unsigned>(Below(2))}, DElem{R(), static_cast<unsigned>(Below(2))});
        case 51: return code.MOV(SElem{R(), static_cast<unsigned>(Below(4))}, W());
        case 52: return code.MOV(W(), SElem{R(), static_cast<unsigned>(Below(4))});
        case 53: return code.MRS(X(), oaknut::SystemReg::NZCV);
        case 54: return code.MSR(oaknut::SystemReg::NZCV, X());
        case 55: return code.MRS(X(), oaknut::SystemReg::FPSR);
        case 56: return code.MSR(oaknut::SystemReg::FPSR, XZR);
        case 57: {
            oaknut::Label next;
            code.B(Condition(), next);
            Emit();
            code.l(next);
            return;
        }
        default: return EmitAccess();
        }
    }

    void EmitBitField() {
        const bool is_64_bit = Below(2);
        const int size = is_64_bit ? 64 : 32;
        const u32 fields = static_cast<u32>(Below(size) << 16 | Below(size) << 10 | R() << 5 | R());
        // SBFM, BFM and UBFM
        code.dw((is_64_bit ? 0x9340'0000 : 0x1300'0000) | Below(3) << 29 | fields);
    }

    void EmitAccess() {
        const int pair = R();
        const int other = (pair + 1 + Below(4)) % 6;
        switch (Below(18)) {
        case 0: return code.LDR(W(), Base(), 4 * Below(16));
        case 1: return code.LDR(X(), Base(), 8 * Below(8));
        case 2: return code.LDR(S(), Base(), 4 * Below(16));
        case 3: return code.LDR(D(), Base(), 8 * Below(8));
        case 4: return code.LDR(Q(), Base(), 16 * Below(4));
        case 5: return code.STR(W(), Base(), 4 * Below(16));
        case 6: return code.STR(X(), Base(), 8 * Below(8));
        case 7: return code.STR(S(), Base(), 4 * Below(16));
        case 8: return code.STR(D(), Base(), 8 * Below(8));
        case 9: return code.STR(Q(), Base(), 16 * Below(4));
        case 10: return code.LDP(XReg{pair}, XReg{other}, Base(), 8 * (Below(16) - 8));
        case 11: return code.LDP(WReg{pair}, WReg{other}, Base(), 4 * (Below(16) - 8));
        case 12: return code.LDP(DReg{pair}, DReg{other}, Base(), 8 * (Below(16) - 8));
        case 13: return code.LDP(QReg{pair}, QReg{other}, Base(), 16 * (Below(8) - 4));
        case 14: return code.STP(X(), X(), Base(), 8 * (Below(16) - 8));
        case 15: return code.STP(W(), W(), Base(), 4 * (Below(16) - 8));
        case 16: return code.STP(S(), S(), Base(), 4 * (Below(16) - 8));
        default: return code.STP(Q(), Q(), Base(), 16 * (Below(8) - 4));
        }
    }
};

struct State {
    std::array<u64, 31> registers;
    std::array<Vector, 32> vectors;
    u32 pstate;
    u32 fpsr;
    std::array<u8, data_pages * page_size> data;
};

/// Runs until the end of the code, by single steps or not
State Run(const std::vector<u32>& program, unsigned seed, bool with_page_table, bool steps) {
    std::mt19937 rng{seed};
    DataEnv env{rng, with_page_table};
    env.code_mem = program;
    A64::Jit jit{env.Config()};

    for (size_t i = 0; i < 20; i++) {
        jit.SetRegister(i, rng() % 4 ? (u64(rng()) << 32 | rng()) : rng() % 3);
    }
    const u64 offset = rng() % 32;
    jit.SetRegister(20, middle_of_mapped - offset);
    jit.SetRegister(21, end_of_mapped - 64 + rng() % 128);
    jit.SetRegister(22, data_start + 128 + rng() % 1024);
    // The pages around these are looked up as those of a stack
    jit.SetRegister(29, rng() % 2 ? end_of_mapped - 64 + rng() % 128 : data_start + 128 + rng() % 1024);
    jit.SetSP(rng() % 2 ? middle_of_mapped - rng() % 32 : end_of_mapped - 64 + rng() % 128);
    for (size_t i = 0; i < 32; i++) {
        const auto lane = [&] {
            const double value = (static_cast<int>(rng() % 2000) - 1000) / 7.0;
            return rng() % 5 ? mcl::bit_cast<u64>(value) : (u64(rng()) << 32 | rng());
        };
        jit.SetVector(i, {lane(), lane()});
    }
    jit.SetPstate(rng() & 0xf000'0000);

    const u64 end = 4 * (program.size() - 1);
    if (steps) {
        while (jit.GetPC() != end) {
            env.ticks_left = 1;
            jit.Step();
        }
    } else {
        env.ticks_left = program.size() * 2;
        jit.Run();
        REQUIRE(jit.GetPC() == end);
    }

    return {jit.GetRegisters(), jit.GetVectors(), jit.GetPstate(), jit.GetFpsr(), env.data};
}

}  // namespace

TEST_CASE("A64: Blocks do what the steps of their instructions do", "[a64]") {
    std::mt19937 seeds{0x5eed};

    for (size_t i = 0; i < 5000; i++) {
        const unsigned seed = seeds();
        CAPTURE(i, seed);

        std::mt19937 rng{seed};
        std::vector<u32> program;
        oaknut::VectorCodeGenerator code{program, nullptr};
        Generator generator{rng, code};
        for (size_t count = 4 + rng() % 40; count > 0; count--) {
            generator.Emit();
        }
        code.dw(0x1400'0000);  // B .

        const bool with_page_table = rng() % 4 != 0;
        const State expected = Run(program, seed, with_page_table, true);
        const State actual = Run(program, seed, with_page_table, false);

        CAPTURE(with_page_table, program);
        REQUIRE(actual.registers == expected.registers);
        REQUIRE(actual.vectors == expected.vectors);
        REQUIRE(actual.pstate == expected.pstate);
        REQUIRE(actual.fpsr == expected.fpsr);
        REQUIRE((actual.data == expected.data));
    }
}
