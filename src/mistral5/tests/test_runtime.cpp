// SPDX-License-Identifier: Apache-2.0
// Exercise the production scheduler and pipe protocol without a GPU.
#include "../protocol.hpp"
#include "../cancel.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include <cstdlib>
#include <unistd.h>

namespace basalt::kernels {
unsigned long long wait_abort_code() { return 0; }
std::string wait_abort_text(unsigned long long) { return "unexpected device timeout"; }
}

namespace {
using namespace yskn::nano;
using Call = basalt::model::Result;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Session : basalt::model::ModelSession {
    int cancel = -1, read = 0, decoded = 0;
    int64_t backed = 0;
    void kv_trim(int64_t end) override { backed = std::min(backed, end); }
    Call prefill_chunk(const basalt::model::PrefillRequest& p) override {
        for (int i = 0; i < p.n_tokens; ++i) {
            if (i == 1 && cancel >= 0) check(send(cancel, "29", 2, 0) == 2, "send cancellation");
            if (p.stop && p.stop()) return {};  // A short read can report success.
            ++read;
            backed = p.pos + i + 1;
        }
        return {};
    }
    Call decode_window(const basalt::model::DecodeRequest& r) override {
        ++decoded;
        backed = r.pos + r.n_tokens;
        for (int i = 0; i < r.n_tokens; ++i) r.row_tokens[i] = r.tokens[i] + 1;
        if (cancel >= 0) check(send(cancel, "31", 2, 0) == 2, "send decode cancellation");
        return {};
    }
};

// Deterministic target: no sampled token depends on the proposed window.
// A deliberately wrong drafter must increase work, never change the answer.
struct RejectDrafts : Session {
    int launches = 0;
    int max_window() const override { return 4; }
    Call draft_begin(int32_t, int64_t, int) override { ++launches; return {}; }
    Call draft_end(int32_t* ids, float* conf, int cap, int& n, const DraftNeed&) override {
        n = cap;
        std::fill_n(ids, n, 8);
        std::fill_n(conf, n, 1.0f);
        return {};
    }
    Call decode_window(const basalt::model::DecodeRequest& r) override {
        check(r.sampling && static_cast<int64_t>(r.sampling->counter) == r.pos, "counter advanced by proposals");
        for (int j = 0; j < r.n_tokens; ++j) r.row_tokens[j] = 1000 + r.pos + j;
        return {};
    }
};

void scheduler_parity() {
    auto run = [](const char* mode) {
        check(setenv("YSKN_NANO_ADAPTIVE", mode, 1) == 0, "set schedule");
        RejectDrafts session;
        Engine engine{session, 512, 2, nullptr};
        const auto q = parse_request("GEN 96 temperature=1 top_k=10 seed=123 7", 2048);
        int seen = 0;
        const auto result = generate(engine, q, [&](Tokens ids) {
            for (const auto id : ids) check(id == 1000 + seen++, "draft escaped verification");
        });
        check(seen == 96 && result.accepted == 0, "rejected draft affected length");
        return session.launches;
    };
    const int original = run("0"), adaptive = run("1");
    check(adaptive > 0 && adaptive < original, "adaptive mode did not back off");
    std::printf("PASS: same 96 target tokens; rejected draft launches %d -> %d\n", original, adaptive);
}

template<class F>
void interrupted(F fn) {
    try { fn(); } catch (const std::invalid_argument& ex) {
        check(std::string_view(ex.what()) == "cancelled", "wrong refusal");
        return;
    }
    throw std::runtime_error("missed cancellation");
}

void cancellation() {
    Session s;
    Engine e{s, 512, 2, nullptr};
    int pair[2];
    check(socketpair(AF_UNIX, SOCK_DGRAM, 0, pair) == 0, "socketpair");
    check_cancel_fd(pair[0]);
    e.cancel_fd = pair[0];
    s.cancel = pair[1];
    std::vector<Token> output;
    auto reply = [&](const char* line) {
        generate(e, parse_request(line, 100), [&](Tokens t) { output.insert(output.end(), t.begin(), t.end()); });
    };
    check(send(pair[1], "28", 2, 0) == 2, "send stale cancellation");
    interrupted([&] { reply("GEN 3 rid=29 4,5,6,7,8,9"); });
    check(!s.backed && s.read == 1 && !s.decoded && output.empty(), "partial prompt escaped cancellation");
    s.cancel = -1;
    check(send(pair[1], "29", 2, 0) == 2, "send late cancellation");
    reply("GEN 3 rid=30 4,5,6");
    check(output == std::vector<Token>{7,8,9}, "new turn inherited cancellation");
    output.clear();
    s.cancel = pair[1];
    interrupted([&] { reply("GEN 3 rid=31 6"); });
    check(!s.backed && output.empty(), "cancelled window escaped");
    close(pair[0]);
    close(pair[1]);
    std::puts("PASS: interrupted prefill and decode, stale IDs ignored, next turn usable");
}
}  // namespace

int main() try {
    cancellation();
    scheduler_parity();
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano runtime test: %s\n", ex.what());
    return 1;
}
