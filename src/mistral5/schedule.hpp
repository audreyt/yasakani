// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "window.hpp"
#include <string_view>

namespace yskn::nano {
struct Draft {
    Tokens lookup{};
    int mtp = 0;  // steps requested, even if confidence later cuts the window

    bool copy() const { return !lookup.empty(); }
    int depth() const { return copy() ? static_cast<int>(lookup.size()) : mtp; }
};

// One instance per generate(). The two sources have different costs and
// different chances of advancing the frontier, but share the plain-row time.
class Schedule {
    struct Source {
        std::array<double, max_rows> reach{};
        double step = 0.25;  // incremental cost in units of a plain window
        int limited = 0;

        Source() { reach.fill(1.0); }

        int depth(int cap) {
            // reach[i] estimates P(keep > i | requested at least i).
            // Shorter launches may have newer evidence about the prefix.
            double prefix = 1, tokens = 1, best = 1;
            int take = 0;
            for (int i = 1; i <= cap; ++i) {
                prefix = std::min(prefix, reach[i]);
                tokens += prefix;
                const double rate = tokens / (1 + i * step);
                if (rate > best) {
                    best = rate;
                    take = i;
                }
            }
            // Probe the whole available prefix: a one-step probe alone
            // would never relearn the value of a longer continuation.
            if (take == cap || ++limited == 8) {
                limited = 0;
                return cap;
            }
            return take;
        }

        void observe(int requested, int accepted, double relative_ms) {
            // Measure useful work per launch, not matches past a rejection.
            // Do not train unrequested positions on a short proposal.
            for (int i = 1; i <= requested; ++i)
                reach[i] += 0.25 * (double(i <= accepted) - reach[i]);
            if (relative_ms > 0) {
                // Bound graph-capture spikes and price even apparently free
                // steps so repeated failures eventually stop the launch.
                const double cost = std::clamp((relative_ms - 1) / requested, 0.05, 2.0);
                step += 0.25 * (cost - step);
            }
        }
    };

    const bool adaptive_;
    const int mtp_cap_;
    int misses_ = 0;
    Source neural_, history_;
    double plain_ms_ = 0;
    int plain_samples_ = 0, since_plain_ = 0;

public:
    Schedule(const char* setting, int max_window)
        : adaptive_(setting && std::string_view(setting) == "1"),
          mtp_cap_(std::clamp(max_window - 1, 0, 3)) {}

    Draft next(History& history, Token anchor, int room) {
        if (room <= 1) return {};
        if (misses_ < 2) {
            const auto suffix = history.propose(anchor, room);
            if (!suffix.empty()) {
                if (!adaptive_) return {suffix};
                const int count = history_.depth(static_cast<int>(suffix.size()));
                if (count) return {suffix.first(count)};
            }
        }
        const int cap = std::min(room - 1, mtp_cap_);
        if (!adaptive_) return {{}, cap};
        // Refresh the baseline without interrupting productive records.
        if (!cap || since_plain_ >= 31) return {};
        return {{}, neural_.depth(cap)};
    }

    void observe(Draft draft, int accepted, double ms) {
        if (!adaptive_) {
            misses_ = draft.copy() && accepted < 2 ? misses_ + 1 : 0;
            return;
        }
        if (draft.depth()) {
            if (!draft.copy()) ++since_plain_;
            auto& source = draft.copy() ? history_ : neural_;
            source.observe(draft.depth(), accepted, plain_ms_ > 0 ? ms / plain_ms_ : 0);
        } else {
            since_plain_ = 0;
            if (ms <= 0) return;
            // Early plain windows may include startup and graph capture.
            if (!plain_samples_) plain_ms_ = ms;
            else if (plain_samples_ < 3) plain_ms_ = std::min(plain_ms_, ms);
            else plain_ms_ += 0.25 * (ms - plain_ms_);
            ++plain_samples_;
        }
    }
};
}  // namespace yskn::nano
