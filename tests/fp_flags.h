/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <limits>

/// Raises all cumulative flags of the floating-point status of the host.
inline void RaiseAllFlagsOfHost() {
    volatile double zero = 0, one = 1, three = 3, result;
    volatile double largest = std::numeric_limits<double>::max(), smallest = std::numeric_limits<double>::denorm_min();
    result = one / zero;
    result = one / three;
    result = zero / zero;
    result = largest * largest;
    result = smallest / three;
    (void)result;
}
