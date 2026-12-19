// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "decode.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"

namespace yskn::nano {
void snapshot_out(const basalt::core::RunningState&, uint8_t*);
void snapshot_in(const basalt::core::RunningState&, const uint8_t*);

// One immutable CPU image per worker. Reusing just cells is incorrect:
// the GDP recurrence, convolution, and the drafter need the same frontier.
class Prefix {
    std::string key_;
    std::vector<Token> tokens_;
    std::vector<uint8_t> state_;
    std::vector<basalt::core::ConversationKv> kv_;
public:
    size_t budget = 0;
    size_t size() const { return tokens_.size(); }
    void clear() {
        Prefix empty;
        empty.budget = budget;
        *this = std::move(empty);
    }
    size_t restore(basalt::model::ModelSession& s, const std::string& key, Tokens prefix) const {
        if (key.empty() || key != key_ || tokens_.empty() || tokens_.size() > prefix.size() ||
            !std::equal(tokens_.begin(), tokens_.end(), prefix.begin())) return 0;
        const auto p = static_cast<int64_t>(tokens_.size());
        require(s.restore_cells(kv_, p));
        basalt::core::RunningState state;
        require(s.running_state(p, false, state));
        if (state.bytes() != state_.size()) throw std::runtime_error("checkpoint geometry changed");
        snapshot_in(state, state_.data());
        require(s.running_restored(p, state_.data()));
        require(s.set_history(tokens_.data(), static_cast<int>(tokens_.size())));
        return tokens_.size();
    }
    void save(basalt::model::ModelSession& s, const std::string& key, Tokens prefix) {
        if (key.empty() || prefix.empty()) return;
        const size_t cells = s.cells_bytes(prefix.size());
        if (!cells || cells > budget || prefix.size_bytes() > budget - cells) return;
        basalt::core::RunningState state;
        require(s.running_state(prefix.size(), true, state));
        if (!state.bytes() || state.bytes() > budget - cells - prefix.size_bytes()) return;
        // Evict first: never hold a second million-token snapshot while copying.
        clear();
        try {
            state_.resize(state.bytes());
            require(s.save_cells(kv_, prefix.size()));
            snapshot_out(state, state_.data());
            tokens_.assign(prefix.begin(), prefix.end());
            key_ = key;
        } catch (const std::bad_alloc&) {
            clear();  // The checkpoint is optional, even on a small host.
        } catch (...) {
            clear();
            throw;
        }
    }
};
}  // namespace yskn::nano
