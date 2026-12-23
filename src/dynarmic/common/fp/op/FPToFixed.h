/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

namespace Dynarmic::FP {

class FPCR;
class FPSR;
enum class RoundingMode;

template<typename FPT>
u64 FPToFixed(size_t ibits, FPT op, size_t fbits, bool unsigned_, FPCR fpcr, RoundingMode rounding, FPSR& fpsr);

/// FJCVTZS: the double rounded toward zero, modulo 2^32, in the low word, and in bit 32 the Z flag.
u64 FPToFixedJS(u64 op, FPCR fpcr, FPSR& fpsr);

}  // namespace Dynarmic::FP
