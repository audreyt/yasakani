// SPDX-License-Identifier: Apache-2.0
#include "decode.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include <algorithm>
#include <chrono>
#include <limits>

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
struct EncodedImage {
    size_t offset = 0;
    std::vector<float> rows;
    int n_rows = 0;
    basalt::model::ImageGrid grid{};
};

struct ImagesScope {
    basalt::model::ModelSession& session;
    bool active = false;
    explicit ImagesScope(basalt::model::ModelSession& s) : session(s) {}
    void begin() {
        if (!active) {
            session.images_begin({});
            active = true;
        }
    }
    void end() {
        if (active) {
            active = false;
            session.images_done();
        }
    }
    ~ImagesScope() { end(); }
};
}  // namespace

Result generate(Engine& e, const Request& q, const std::function<void(Tokens)>& emit) {
    if (e.context < 1 || q.prompt.empty() || q.limit < 1)
        throw std::invalid_argument("prompt and completion must fit context");
    const auto ctx = static_cast<size_t>(e.context);
    if (q.prompt.size() > ctx || static_cast<size_t>(q.limit) > ctx - q.prompt.size())
        throw std::invalid_argument("prompt and completion must fit context");
    validate_request_images(q.prompt, q.images, e.vision, e.img_token);

    const int cap = std::min(max_rows, e.session.max_verify_window());
    const auto start = Clock::now();

    std::vector<EncodedImage> encoded;
    size_t expanded = q.prompt.size();
    if (!q.images.empty()) {
        if (e.n_embd <= 0) throw std::runtime_error("invalid model embedding width");
        encoded.reserve(q.images.size());
        ImagesScope scope(e.session);
        scope.begin();
        for (const auto& img : q.images) {
            EncodedImage blk;
            blk.offset = img.offset;
            const auto r = e.session.encode_image(img.bytes.data(), img.bytes.size(), blk.rows, blk.n_rows, blk.grid);
            if (!r.ok()) {
                if (auto code = basalt::kernels::wait_abort_code())
                    throw std::runtime_error(basalt::kernels::wait_abort_text(code));
                if (r.status == basalt::model::Status::Refused ||
                    r.status == basalt::model::Status::NotImplemented ||
                    (r.status == basalt::model::Status::Error && is_recoverable_encode_error(r.message)))
                    throw std::invalid_argument(r.message.empty() ? "image encoding refused" : r.message);
                throw std::runtime_error(r.message.empty() ? "image encoding failed" : r.message);
            }
            if (blk.n_rows < 1 ||
                static_cast<size_t>(blk.n_rows) > std::numeric_limits<size_t>::max() / static_cast<size_t>(e.n_embd) ||
                blk.rows.size() != static_cast<size_t>(blk.n_rows) * static_cast<size_t>(e.n_embd))
                throw std::runtime_error("image encoder returned inconsistent embedding shape");
            const size_t extra = static_cast<size_t>(blk.n_rows - 1);
            const size_t headroom = ctx - expanded - static_cast<size_t>(q.limit);
            if (extra > headroom)
                throw std::invalid_argument("expanded prompt and completion must fit context");
            expanded += extra;
            encoded.push_back(std::move(blk));
        }
        scope.end();
    }

    const int before = static_cast<int>(expanded) - 1;
    if (before > 0) {
        if (encoded.empty()) {
            basalt::model::PrefillRequest p;
            p.tokens = q.prompt.data();
            p.n_tokens = before;
            p.rows_after = 0;
            require(e.session.prefill_chunk(p));
        } else {
            int64_t pos = 0;
            size_t done = 0;
            const size_t n_pre = q.prompt.size() - 1;
            for (size_t i = 0; i <= encoded.size(); ++i) {
                const size_t end = i < encoded.size() ? encoded[i].offset : n_pre;
                if (end > done) {
                    basalt::model::PrefillRequest p;
                    p.tokens = q.prompt.data() + done;
                    p.n_tokens = static_cast<int>(end - done);
                    p.pos = pos;
                    p.rows_after = static_cast<int64_t>(before) - (pos + p.n_tokens);
                    require(e.session.prefill_chunk(p));
                    pos += p.n_tokens;
                    done = end;
                }
                if (i < encoded.size()) {
                    require(e.session.prefill_embeddings(encoded[i].rows.data(), encoded[i].n_rows,
                                                         pos, encoded[i].grid));
                    pos += encoded[i].n_rows;
                    done = encoded[i].offset + 1;
                    encoded[i].rows.clear();
                    encoded[i].rows.shrink_to_fit();
                }
            }
            if (pos != before) throw std::runtime_error("multimodal prefill position mismatch");
        }
        e.session.end_prompt();
    }

    Result result;
    result.prompt_tokens = expanded;
    History history(Tokens(q.prompt).first(q.prompt.size() - 1));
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
            auto suffix = misses < 2 ? history.propose(anchor, room) : Tokens{};
            if (e.img_token >= 0) {
                for (size_t i = 0; i < suffix.size(); ++i) {
                    if (suffix[i] == e.img_token) {
                        suffix = suffix.first(i);
                        break;
                    }
                }
            }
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

std::vector<std::vector<float>> score(Engine& e, const ScoreRequest& q, int vocab) {
    size_t longest = 0;
    for (const auto& tail : q.tails) {
        if (tail.empty()) throw std::invalid_argument("empty tail");
        longest = std::max(longest, tail.size());
    }
    if (e.context < 1 || vocab < 1 || q.picks.empty() || q.shared.empty() || !longest)
        throw std::invalid_argument("prompt must fit context");
    const auto ctx = static_cast<size_t>(e.context);
    if (q.shared.size() > ctx || longest > ctx - q.shared.size())
        throw std::invalid_argument("prompt must fit context");
    for (Token pick : q.picks) {
        if (pick < 0 || pick >= vocab) throw std::invalid_argument("token outside vocabulary");
    }
    const auto at = static_cast<int64_t>(q.shared.size());
    const auto read = [&](Tokens ids, int64_t pos) {
        if (ids.empty()) return;
        basalt::model::PrefillRequest p;
        p.tokens = ids.data();
        p.n_tokens = static_cast<int>(ids.size());
        p.pos = pos;
        p.rows_after = 0;
        require(e.session.prefill_chunk(p));
        e.session.end_prompt();
    };
    // Some layers carry a running state, so it takes more than a position to go back to the end of the shared part.
    std::vector<uint8_t> kept;
    const auto checkpoint = [&](bool save) {
        basalt::core::RunningState state;
        std::string error;
        require(e.session.running_state(at, save, state));
        if (save) {
            kept.resize(state.bytes());
            std::copy(state.head.begin(), state.head.end(), kept.begin());
        } else if (state.bytes() != kept.size()) {
            throw std::runtime_error("running state size changed");
        }
        if (!(save ? basalt::core::running_copy_out(state, kept.data(), error)
                   : basalt::core::running_copy_in(state, kept.data(), error)))
            throw std::runtime_error(error);
        if (!save) require(e.session.running_restored(at, kept.data()));
    };

    read(q.shared, 0);
    if (q.tails.size() > 1) checkpoint(true);
    std::vector<float> logits(static_cast<size_t>(vocab));
    std::vector<std::vector<float>> scores;
    for (const auto& tail : q.tails) {
        if (!scores.empty()) checkpoint(false);
        read(Tokens(tail).first(tail.size() - 1), at);
        basalt::model::DecodeRequest r;
        r.tokens = &tail.back();
        r.n_tokens = 1;
        r.pos = at + static_cast<int64_t>(tail.size()) - 1;
        r.logits = logits.data();
        require(e.session.decode_window(r));
        if (auto code = basalt::kernels::wait_abort_code())
            throw std::runtime_error(basalt::kernels::wait_abort_text(code));
        auto& row = scores.emplace_back();
        for (Token pick : q.picks) row.push_back(logits[static_cast<size_t>(pick)]);
    }
    return scores;
}
}  // namespace yskn::nano
