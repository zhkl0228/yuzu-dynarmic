/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <algorithm>
#include <tuple>
#include <vector>

#include <boost/icl/interval_set.hpp>
#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "./rand_int.h"
#include "dynarmic/backend/block_range_information.h"

using namespace Dynarmic;

// Random blocks are added and invalidated, and a plain list tells which of them have to be found.
template<typename ProgramCounterType>
static void CompareWithList(ProgramCounterType base) {
    Backend::BlockRangeInformation<ProgramCounterType> block_ranges;
    std::vector<std::tuple<ProgramCounterType, ProgramCounterType, IR::LocationDescriptor>> expected;
    u64 locations = 0;

    const auto random_range = [base](ProgramCounterType max_size) {
        const ProgramCounterType first = base + RandInt<ProgramCounterType>(0, 0x3'ffff);
        return std::pair<ProgramCounterType, ProgramCounterType>{first, first + RandInt<ProgramCounterType>(0, max_size)};
    };

    for (size_t round = 0; round < 3000; round++) {
        for (size_t i = RandInt<size_t>(0, 40); i > 0; i--) {
            const auto [first, last] = random_range(round % 100 == 0 ? 0x2800 : 0x90);
            const IR::LocationDescriptor location{locations++};
            block_ranges.AddRange(boost::icl::discrete_interval<ProgramCounterType>::closed(first, last), location);
            expected.emplace_back(first, last, location);
        }

        boost::icl::interval_set<ProgramCounterType> invalid;
        for (size_t i = RandInt<size_t>(0, 3); i > 0; i--) {
            const auto [first, last] = random_range(round % 10 == 0 ? 0xffff : 0x1ff);
            invalid.add(boost::icl::discrete_interval<ProgramCounterType>::closed(first, last));
        }
        const auto found = block_ranges.InvalidateRanges(invalid);

        size_t count = 0;
        bool all_found = true;
        const auto is_invalid = [&](const auto& block) {
            const auto [first, last, location] = block;
            if (!boost::icl::intersects(invalid, boost::icl::discrete_interval<ProgramCounterType>::closed(first, last))) {
                return false;
            }
            count++;
            all_found &= found.count(location) == 1;
            return true;
        };
        expected.erase(std::remove_if(expected.begin(), expected.end(), is_invalid), expected.end());
        REQUIRE(all_found);
        REQUIRE(found.size() == count);

        if (round % 1000 == 999) {
            block_ranges.ClearCache();
            expected.clear();
        }
    }
}

TEST_CASE("Block ranges", "[a32][a64]") {
    CompareWithList<u32>(0x0000'0000);
    CompareWithList<u32>(0xfffb'0000);
    CompareWithList<u64>(0x0000'007f'8000'0000);
    CompareWithList<u64>(0xffff'ffff'fffb'0000);
}
