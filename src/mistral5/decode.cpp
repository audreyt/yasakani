// SPDX-License-Identifier: Apache-2.0
#include "decode.hpp"
#include "prefix.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include <chrono>

namespace yskn::nano {
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void require(const basalt::model::Result& r) {
    if (r.status == basalt::model::Status::Refused) throw std::invalid_argument(r.message);
    if (!r.ok()) throw std::runtime_error(r.message);
}

void Engine::low_memory(bool low) {
    int64_t slots = -1;
    require(session.set_low_memory(low, slots));
    sleeping = low;
}

// Only called at a command boundary. The single-stream protocol has no
// in-flight generation here. Let the tier reclaim what the KV released.
void Engine::trim(int positions) {
    // A single large VMM extent cannot be split by kv_trim(n). No live
    // device prefix crosses a request boundary; checkpoints live in RAM.
    // Drop the extent and rewarm at most what was already in use.
    const int warm = std::min(high_water, positions);
    session.kv_trim(0);
    high_water = 0;
    if (warm > 0 && !sleeping) {
        const auto back = session.kv_back(warm);
        if (back.ok()) high_water = warm;
        else if (back.status != basalt::model::Status::Refused) require(back);
        // Under pressure keep the smaller ceiling but leave pages lazy.
    }
    if (!sleeping) low_memory(false);
}

void Engine::finish_request(int used) {
    high_water = std::max(high_water, used);
    if (idle_context >= 0 && high_water > idle_context) trim(idle_context);
}

namespace {
struct Window {
    std::array<Token, max_rows> ids{}, draws{};
    int rows = 1;
    bool copy = false;

    // The MTP produces at most three rows. Only spend the extra rows
    // where the preceding draws suggest a confident continuation.
    void neural(Engine& e, int pos, int room) {
        const int n = std::min({room - 1, e.session.max_window() - 1, 3});
        if (!n) return;
        std::array<float, max_rows> probabilities{};
        int count = 0;
        require(e.session.draft_begin(ids[0], pos, n));
        require(e.session.draft_end(ids.data() + 1, probabilities.data(), n, count, {}));
        float joint = 1;
        for (int i = 0; i < count; ++i) {
            joint *= probabilities[i];
            if (joint < 0.20f) break;
            ++rows;
        }
    }

    int run(Engine& e, int pos, const basalt::kernels::SamplerParams& sampler) {
        basalt::model::DecodeRequest r;
        r.tokens = ids.data();
        r.pos = pos;
        r.n_tokens = rows;
        r.row_tokens = draws.data();
        r.sampling = &sampler;
        require(e.session.decode_window(r));
        if (auto code = basalt::kernels::wait_abort_code())
            throw std::runtime_error(basalt::kernels::wait_abort_text(code));
        const int keep = verified(Tokens(ids).first(rows), Tokens(draws).first(rows), e.eos);
        auto* session = &e.session;
        require(session->decode_kept(&session, &keep, 1));
        return keep;
    }
};
}  // namespace

Result generate(Engine& e, const Request& q, const std::function<void(Tokens)>& emit) {
    if (e.sleeping) throw std::invalid_argument("experts lent; send WAKE before GEN");
    if (q.prompt.empty() || q.limit < 1 || q.prompt.size() + q.limit > static_cast<size_t>(e.context))
        throw std::invalid_argument("prompt and completion must fit context");
    const int cap = std::min(max_rows, e.session.max_verify_window());
    const auto start = Clock::now();
    const int before = static_cast<int>(q.prompt.size()) - 1;
    Result result;
    const auto prefix = Tokens(q.prompt).first(q.prompt.size() - 1);
    if (!q.cache.empty()) {
        if (!e.prefix || !e.prefix->budget) throw std::invalid_argument("enable --cache-mib first");
        result.reused = e.prefix->restore(e.session, q.cache, prefix);
    }
    if (prefix.size() > result.reused) {
        basalt::model::PrefillRequest p;
        p.pos = static_cast<int64_t>(result.reused);
        p.tokens = q.prompt.data() + result.reused;
        p.n_tokens = static_cast<int>(prefix.size() - result.reused);
        p.rows_after = 0;
        require(e.session.prefill_chunk(p));
        e.session.end_prompt();
        if (!q.cache.empty()) e.prefix->save(e.session, q.cache, prefix);
    }
    History history(Tokens(q.prompt).first(before));
    Token anchor = q.prompt.back();
    auto sampler = q.sampling;
    const auto initial = e.session.expert_counts();
    if (e.log) std::fprintf(e.log, "R temp=%g S=%d\n", sampler.temperature, cap);
    const auto decode_start = Clock::now();
    result.prefill_ms = elapsed(start, decode_start);
    int misses = 0;
    while (result.generated < q.limit && !result.stopped) {
        const auto t0 = Clock::now();
        const int pos = before + result.generated;
        const int room = std::min(cap, q.limit - result.generated);
        Window w;
        w.ids[0] = anchor;
        if (result.generated) {
            require(e.session.round_begin(1));
            const auto suffix = misses < 2 ? history.propose(anchor, room) : Tokens{};
            if (!suffix.empty()) {
                w.copy = true;
                w.rows += static_cast<int>(suffix.size());
                std::copy(suffix.begin(), suffix.end(), w.ids.begin() + 1);
            } else {
                w.neural(e, pos, room);
                misses = 0;
            }
        }
        // Absolute draw index, never the index of the speculative window.
        sampler.counter = result.generated;
        const auto t1 = Clock::now();
        const int keep = w.run(e, pos, sampler);
        const auto t2 = Clock::now();
        // The last target pick is the *next* frontier and is not in KV yet.
        history.append(Tokens(w.ids).first(keep));
        anchor = w.draws[keep - 1];
        result.stopped = anchor == e.eos;
        result.generated += keep;
        result.accepted += keep - 1;
        result.offered += w.rows - 1;
        ++result.windows;
        if (w.copy) {
            ++result.lookup;
            misses = keep < 3 ? misses + 1 : 0;
        }
        emit(Tokens(w.draws).first(keep));
        if (e.log) std::fprintf(e.log, "W %d %d %d %.3f %.3f %.3f\n", w.rows, keep - 1, int(w.copy),
                                elapsed(t0, t1), elapsed(t1, t2), elapsed(t2, Clock::now()));
    }
    if (e.log) std::fflush(e.log);
    result.decode_ms = elapsed(decode_start, Clock::now());
    const auto last = e.session.expert_counts();
    result.counts = {last.hits - initial.hits, last.lookups - initial.lookups,
                     last.offloaded - initial.offloaded, last.files - initial.files};
    std::fprintf(stderr, "yskn_nano: %d tokens, %.3f ms, %d windows (%d lookup), %lld file lookups\n",
                 result.generated, result.decode_ms, result.windows, result.lookup, (long long)result.counts.files);
    return result;
}
}  // namespace yskn::nano
