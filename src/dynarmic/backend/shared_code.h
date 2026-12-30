/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include <boost/icl/interval_set.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/translation.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic::Backend {

/// The translated code of the Jits that share it, see Jit::MakeNested, and the requests to drop code.
///
/// Runs of these Jits nest: one that begins in a callback of another suspends that, whose code has to stay until it goes on and returns.
/// Its level is how many are suspended then. To drop all of the code leaves the space of a suspended run as it is, and begins another
/// one; invalidated blocks are in their space until all of it goes.
///
/// Space has the code itself. It is made with the configuration and a function to request that all of the code is dropped, which it
/// calls when it is full: as every request does, that halts the run, which the space lets return.
template<typename Space, typename Config, typename ProgramCounterType>
class SharedCode {
public:
    explicit SharedCode(const Config& conf)
            : conf(conf)
            , space(MakeSpace()) {}

    const Config& GetConfig() const {
        return conf;
    }

    /// For a look at the code, from outside of its runs
    const Space& GetSpace() const {
        return *space;
    }

    /// @param halt_reason what halts the runs of the Jit
    void AddJit(volatile u32* halt_reason) {
        std::unique_lock lock{mutex};
        halt_reasons.push_back(halt_reason);
    }

    void RemoveJit(volatile u32* halt_reason) {
        std::unique_lock lock{mutex};
        halt_reasons.erase(std::find(halt_reasons.begin(), halt_reasons.end(), halt_reason));
    }

    void RequestClear() {
        std::unique_lock lock{mutex};
        clear_requested = true;
        HaltAll();
    }

    void RequestInvalidation(ProgramCounterType first, ProgramCounterType last) {
        std::unique_lock lock{mutex};
        invalid_ranges.add(boost::icl::discrete_interval<ProgramCounterType>::closed(first, last));
        HaltAll();
    }

    void SetOption(bool Config::*option, bool value) {
        conf.*option = value;
        space->SetOption(option, value);
        RequestClear();
    }

    /// Requests that the code is dropped when it leaves no room for more. A Jit calls this before it begins a run.
    void RequestClearIfFull() {
        if (space->IsFull()) {
            RequestClear();
        }
    }

    /// Does what was requested. A Jit calls this outside of its own runs when it was halted for that. One of the Jits does it for all,
    /// but each may have addresses of code that is gone.
    void PerformRequests(volatile u32* halt_reason) {
        std::unique_lock lock{mutex};
        Atomic::And(halt_reason, ~static_cast<u32>(HaltReason::CacheInvalidation));

        if (clear_requested) {
            if (space_level >= running) {
                space->ClearCache();
            } else {
                retired.push_back({std::move(space), space_level});
                space = MakeSpace();
                space_level = running;
            }
        } else if (!invalid_ranges.empty()) {
            space->InvalidateCacheRanges(invalid_ranges);
        }
        clear_requested = false;
        invalid_ranges.clear();
    }

    /// Runs code of the space.
    /// @param function gets the space, and gives why the run has halted
    /// @param halt_reason what halts the runs of the Jit
    template<typename Function>
    HaltReason Run(Function function, volatile u32* halt_reason) {
        const size_t level = running++;
        space_level = std::min(space_level, level);
        SCOPE_EXIT {
            running--;
            retired.erase(std::remove_if(retired.begin(), retired.end(), [level](const auto& each) { return each.level >= level; }), retired.end());
        };

        const TranslationScope not_translating{false};
        const auto run = [&](Space& own) {
            const HaltReason hr = function(own);
            own.GetTranslationFailure().Rethrow(hr, halt_reason);
            return hr;
        };

        if (level == 0 || !conf.global_monitor) {
            return run(*space);
        }

        // As if each level had a monitor
        const ExclusiveMonitor::Suspended suspended = conf.global_monitor->Suspend(conf.processor_id);
        SCOPE_EXIT {
            conf.global_monitor->Resume(conf.processor_id, suspended);
        };
        return run(*space);
    }

private:
    struct RetiredSpace {
        std::unique_ptr<Space> space;
        size_t level;
    };

    std::unique_ptr<Space> MakeSpace() {
        return std::make_unique<Space>(conf, [this] { RequestClear(); });
    }

    void HaltAll() {
        for (volatile u32* halt_reason : halt_reasons) {
            Atomic::Or(halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
        }
    }

    Config conf;

    size_t running = 0;
    std::unique_ptr<Space> space;
    /// The lowest level of a run that has run the code of the space
    size_t space_level = 0;
    /// Those that suspended runs return to
    std::vector<RetiredSpace> retired;

    std::mutex mutex;
    std::vector<volatile u32*> halt_reasons;
    bool clear_requested = false;
    boost::icl::interval_set<ProgramCounterType> invalid_ranges;
};

}  // namespace Dynarmic::Backend
