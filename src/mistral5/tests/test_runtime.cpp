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
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano runtime test: %s\n", ex.what());
    return 1;
}
