/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <deque>

#include <boost/icl/discrete_interval.hpp>
#include <boost/icl/interval_set.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>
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
    static constexpr size_t page_bits = 12;
    static constexpr u32 none = ~u32(0);

    struct BlockRange {
        IR::LocationDescriptor location;
        ProgramCounterType first;
        /// How far the last address is from the first one
        u32 extent;
        /// Another one that begins in the same page, or one that is free as well
        u32 next;
    };

    /// Takes those of a page that reach the interval out of the list that begins with this index
    void InvalidatePage(u32& list, ProgramCounterType first, ProgramCounterType last, tsl::robin_set<IR::LocationDescriptor>& erase_locations);

    // There are tens of thousands of blocks, which begin in few pages. Not an icl::interval_map: it looks up
    // intervals that overlap several keys of a std::map, which gives all of them with libstdc++, but only one
    // with libc++, so that adding a range loses others and an invalidation misses blocks.
    std::deque<BlockRange> block_ranges;
    u32 free_ranges = none;
    /// The last range of each page that blocks begin in
    tsl::robin_map<ProgramCounterType, u32> pages;
    /// The most the last address of a block has been after its first
    ProgramCounterType max_extent = 0;
};

}  // namespace Dynarmic::Backend
