// SPDX-License-Identifier: Apache-2.0
#include "decode.hpp"
#include "schedule.hpp"
#include "cancel.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include <chrono>
#include <cstdlib>

namespace yskn::nano {
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void require(const basalt::model::Result& r) {
    if (!r.ok()) throw std::runtime_error(r.message);
}

namespace {
struct Window {
    std::array<Token, max_rows> ids{}, draws{};
    int rows = 1;
    Draft draft;

    void prepare(Engine& e, int pos) {
        if (draft.copy()) {
            rows += draft.depth();
            std::copy(draft.lookup.begin(), draft.lookup.end(), ids.begin() + 1);
            return;
        }
        // Limit the chain before launch. Confidence can still reduce the
        // rows sent to the target, but cannot refund steps already taken.
        const int n = draft.mtp;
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
    if (q.prompt.empty() || q.limit < 1 || q.prompt.size() + q.limit > static_cast<size_t>(e.context))
        throw std::invalid_argument("prompt and completion must fit context");
    bool stopped = false;
    auto stop = [&] { return stopped || (stopped = cancelled(e.cancel_fd, q.rid)); };
    auto check_stop = [&] {
        if (stop()) {
            // Basalt can report success with an incomplete read when stop
            // fired. Never capture or continue that partial state.
            e.session.kv_trim(0);
            throw std::invalid_argument("cancelled");
        }
    };
    check_stop();
    const int cap = std::min(max_rows, e.session.max_verify_window());
    const auto start = Clock::now();
    const int before = static_cast<int>(q.prompt.size()) - 1;
    if (before) {
        basalt::model::PrefillRequest p;
        p.tokens = q.prompt.data();
        p.n_tokens = before;
        p.rows_after = 0;
        if (q.rid && e.cancel_fd >= 0) p.stop = stop;
        const auto read = e.session.prefill_chunk(p);
        e.session.end_prompt();
        require(read);
        check_stop();
    }
    Result result;
    History history(Tokens(q.prompt).first(before));
    Token anchor = q.prompt.back();
    auto sampler = q.sampling;
    const auto initial = e.session.expert_counts();
    if (e.log) std::fprintf(e.log, "R temp=%g S=%d\n", sampler.temperature, cap);
    const auto decode_start = Clock::now();
    result.prefill_ms = elapsed(start, decode_start);
    Schedule schedule(std::getenv("YSKN_NANO_ADAPTIVE"), e.session.max_window());
    while (result.generated < q.limit && !result.stopped) {
        check_stop();
        const auto t0 = Clock::now();
        const int pos = before + result.generated;
        const int room = std::min(cap, q.limit - result.generated);
        Window w;
        w.ids[0] = anchor;
        if (result.generated) {
            require(e.session.round_begin(1));
            w.draft = schedule.next(history, anchor, room);
            w.prepare(e, pos);
        }
        // Absolute draw index, never the index of the speculative window.
        sampler.counter = result.generated;
        const auto t1 = Clock::now();
        const int keep = w.run(e, pos, sampler);
        check_stop();
        const auto t2 = Clock::now();
        schedule.observe(w.draft, keep - 1, elapsed(t0, t2));
        // The last target pick is the *next* frontier and is not in KV yet.
        history.append(Tokens(w.ids).first(keep));
        anchor = w.draws[keep - 1];
        result.stopped = anchor == e.eos;
        result.generated += keep;
        result.accepted += keep - 1;
        result.offered += w.rows - 1;
        ++result.windows;
        if (w.draft.copy()) ++result.lookup;
        emit(Tokens(w.draws).first(keep));
        if (e.log) std::fprintf(e.log, "W %d %d %d %.3f %.3f %.3f\n", w.rows, keep - 1, int(w.draft.copy()),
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
