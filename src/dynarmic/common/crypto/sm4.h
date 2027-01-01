/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/stdint.hpp>

namespace Dynarmic::Common::Crypto::SM4 {

extern const std::array<u8, 256> substitution_box;

u8 AccessSubstitutionBox(u8 index);

}  // namespace Dynarmic::Common::Crypto::SM4
