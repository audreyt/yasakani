// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "window.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <list>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace yskn::nano {
// Rows of one prompt chunk in Basalt. A read that resumes on this grid has the chunks of a read from the start.
constexpr int64_t prompt_grid = 16384;

// What one position holds: a token, or a row of a picture.
using Key = uint64_t;

// Reads only the part of a prompt that is new. Some layers carry a running state, so a conversation can go on only from
// a mark, where that state was saved. The conversation on the card is "live"; others wait in RAM, up to a budget.
class Prefix {
    struct Mark {
        int64_t pos;
        std::shared_ptr<const std::vector<uint8_t>> state;
    };
    struct Talk {
        std::vector<Key> keys;
        std::vector<Mark> marks;
        std::vector<basalt::core::ConversationKv> cells;
        size_t bytes() const {
            size_t n = keys.size() * sizeof(Key);
            for (const auto& m : marks) n += m.state->size();
            for (const auto& c : cells) n += c.bytes();
            return n;
        }
    };
    static constexpr size_t max_marks = 6, max_pictures = 16;

    basalt::model::ModelSession& session_;
    size_t budget_;
    Talk live_;
    std::list<Talk> parked_;  // the newest first
    std::list<std::pair<Key, std::vector<uint8_t>>> pictures_;
    Key next_picture_ = 0;

    static void require(const basalt::model::Result& r) {
        if (!r.ok()) throw std::runtime_error(r.message);
    }

    static int64_t reach(const Talk& talk, const std::vector<Key>& keys) {
        const auto end = std::mismatch(talk.keys.begin(), talk.keys.end(), keys.begin(), keys.end()).first;
        const int64_t same = end - talk.keys.begin();
        int64_t at = 0;
        for (const auto& m : talk.marks)
            if (m.pos <= same) at = std::max(at, m.pos);
        return at;
    }

    void park() {
        Talk talk = std::move(live_);
        live_ = {};
        if (talk.marks.empty()) return;
        // Room first, so that RAM never holds more than the budget.
        const auto positions = static_cast<int64_t>(talk.keys.size());
        size_t held = talk.bytes() + session_.cells_bytes(positions);
        if (held > budget_) return;
        for (auto it = parked_.begin(); it != parked_.end();) {
            held += it->bytes();
            it = held > budget_ ? parked_.erase(it) : std::next(it);
        }
        require(session_.save_cells(talk.cells, positions));
        parked_.push_front(std::move(talk));
    }

public:
    Prefix(basalt::model::ModelSession& session, size_t budget) : session_(session), budget_(budget) {}

    // The key of a picture's first row. Pictures are the same when all their bytes are; one forgotten here is a new one.
    Key picture(const std::vector<uint8_t>& bytes) {
        auto it = std::ranges::find(pictures_, bytes, &std::pair<Key, std::vector<uint8_t>>::second);
        if (it == pictures_.end()) {
            pictures_.emplace_front(Key{1} << 63 | next_picture_++ << 32, bytes);
            if (pictures_.size() > max_pictures) pictures_.pop_back();
            it = pictures_.begin();
        }
        return it->first;
    }

    // Puts the conversation that shares the most with "keys" on the card. Returns the position to read on from.
    int64_t resume(const std::vector<Key>& keys) {
        int64_t at = reach(live_, keys);
        auto best = parked_.end();
        for (auto it = parked_.begin(); it != parked_.end(); ++it)
            if (const int64_t there = reach(*it, keys); there > at) {
                at = there;
                best = it;
            }
        if (best != parked_.end()) {
            Talk next = std::move(*best);
            parked_.erase(best);
            park();
            require(session_.restore_cells(next.cells, static_cast<int64_t>(next.keys.size())));
            next.cells.clear();
            live_ = std::move(next);
        } else if (static_cast<int64_t>(live_.keys.size()) - at > 2 * prompt_grid) {
            // Another conversation, or this one cut short: what the new rows overwrite may be asked for again.
            const Talk kept{{live_.keys.begin(), live_.keys.begin() + at}, live_.marks, {}};
            park();
            live_ = kept;
        }
        live_.keys.resize(static_cast<size_t>(at));
        std::erase_if(live_.marks, [&](const Mark& m) { return m.pos > at; });
        if (!at) return 0;
        const auto& mark = *std::ranges::find(live_.marks, at, &Mark::pos);
        basalt::core::RunningState state;
        std::string error;
        require(session_.running_state(at, false, state));
        if (!basalt::core::running_copy_in(state, mark.state->data(), error)) throw std::runtime_error(error);
        require(session_.running_restored(at, mark.state->data()));
        return at;
    }

    // The session has read up to "pos".
    void mark(int64_t pos) {
        basalt::core::RunningState state;
        std::string error;
        require(session_.running_state(pos, true, state));
        auto bytes = std::make_shared<std::vector<uint8_t>>(state.bytes());
        if (!basalt::core::running_copy_out(state, bytes->data(), error)) throw std::runtime_error(error);
        live_.marks.push_back({pos, std::move(bytes)});
        if (live_.marks.size() > max_marks) live_.marks.erase(live_.marks.begin() + max_marks / 2);
    }

    // The session has read all of "keys".
    void read(std::vector<Key> keys) { live_.keys = std::move(keys); }
};
}  // namespace yskn::nano
