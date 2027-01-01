/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/block_range_information.h"

#include <algorithm>

#include <boost/icl/discrete_interval.hpp>
#include <boost/icl/interval_set.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_set.h>

namespace Dynarmic::Backend {

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::AddRange(boost::icl::discrete_interval<ProgramCounterType> range, IR::LocationDescriptor location) {
    if (boost::icl::is_empty(range)) {
        return;
    }
    const ProgramCounterType first = boost::icl::first(range);
    const ProgramCounterType extent = boost::icl::last(range) - first;
    max_extent = std::max(max_extent, extent);

    u32& list = pages.try_emplace(first >> page_bits, none).first.value();
    const BlockRange block_range{location, first, static_cast<u32>(extent), list};
    if (free_ranges == none) {
        list = static_cast<u32>(block_ranges.size());
        block_ranges.push_back(block_range);
    } else {
        list = free_ranges;
        free_ranges = block_ranges[list].next;
        block_ranges[list] = block_range;
    }
}

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::ClearCache() {
    block_ranges.clear();
    free_ranges = none;
    pages.clear();
    max_extent = 0;
}

template<typename ProgramCounterType>
void BlockRangeInformation<ProgramCounterType>::InvalidatePage(u32& list, ProgramCounterType first, ProgramCounterType last, tsl::robin_set<IR::LocationDescriptor>& erase_locations) {
    for (u32* index = &list; *index != none;) {
        BlockRange& block_range = block_ranges[*index];
        if (block_range.first > last || block_range.first + block_range.extent < first) {
            index = &block_range.next;
            continue;
        }
        erase_locations.insert(block_range.location);
        const u32 erased = *index;
        *index = block_range.next;
        block_range.next = free_ranges;
        free_ranges = erased;
    }
}

template<typename ProgramCounterType>
tsl::robin_set<IR::LocationDescriptor> BlockRangeInformation<ProgramCounterType>::InvalidateRanges(const boost::icl::interval_set<ProgramCounterType>& ranges) {
    tsl::robin_set<IR::LocationDescriptor> erase_locations;
    for (const auto& invalidate_interval : ranges) {
        const ProgramCounterType first = boost::icl::first(invalidate_interval);
        const ProgramCounterType last = boost::icl::last(invalidate_interval);
        // No block that begins before this reaches the interval
        const ProgramCounterType begin = first > max_extent ? first - max_extent : 0;
        const ProgramCounterType first_page = begin >> page_bits;
        const ProgramCounterType last_page = last >> page_bits;

        if (last_page - first_page < pages.size()) {
            for (ProgramCounterType page = first_page; page <= last_page; page++) {
                if (const auto iter = pages.find(page); iter != pages.end()) {
                    InvalidatePage(iter.value(), first, last, erase_locations);
                }
            }
        } else {
            for (auto iter = pages.begin(); iter != pages.end(); ++iter) {
                InvalidatePage(iter.value(), first, last, erase_locations);
            }
        }
    }
    return erase_locations;
}

template class BlockRangeInformation<u32>;
template class BlockRangeInformation<u64>;

}  // namespace Dynarmic::Backend
