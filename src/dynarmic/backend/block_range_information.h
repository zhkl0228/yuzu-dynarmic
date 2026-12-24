/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <set>
#include <tuple>

#include <boost/icl/discrete_interval.hpp>
#include <boost/icl/interval_set.hpp>
#include <tsl/robin_set.h>

#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend {

template<typename ProgramCounterType>
class BlockRangeInformation {
public:
    void AddRange(boost::icl::discrete_interval<ProgramCounterType> range, IR::LocationDescriptor location);
    void ClearCache();
    tsl::robin_set<IR::LocationDescriptor> InvalidateRanges(const boost::icl::interval_set<ProgramCounterType>& ranges);

private:
    // The first address, the location and the last address of each block, by first address. Not an
    // icl::interval_map: it looks up intervals that overlap several keys of a std::map, which gives
    // all of them with libstdc++, but only one with libc++, so that adding a range loses others and
    // an invalidation misses blocks.
    std::set<std::tuple<ProgramCounterType, IR::LocationDescriptor, ProgramCounterType>> block_ranges;
    // The most the last address of a block has been after its first
    ProgramCounterType max_extent = 0;
};

}  // namespace Dynarmic::Backend
