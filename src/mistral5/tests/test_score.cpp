// SPDX-License-Identifier: Apache-2.0
#include "../protocol.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/kernels/wait_abort.hpp"

#include <array>
#include <cstdio>
#include <cstring>

// Host stand-ins for the GPU functions that decode.cpp calls, so this test links without CUDA.
namespace basalt::kernels {
unsigned long long wait_abort_code() { return 0; }
std::string wait_abort_text(unsigned long long) { return {}; }
}  // namespace basalt::kernels
namespace basalt::core {
bool running_copy_out(const RunningState& state, uint8_t* host, std::string&) {
    host += state.head.size();
    for (const auto& region : state.regions) {
        if (region.bytes) host = static_cast<uint8_t*>(std::memcpy(host, region.dev, region.bytes)) + region.bytes;
    }
    return true;
}
bool running_copy_in(const RunningState& state, const uint8_t* host, std::string&) {
    host += state.head.size();
    for (const auto& region : state.regions) {
        if (region.bytes) {
            std::memcpy(region.dev, host, region.bytes);
            host += region.bytes;
        }
    }
    return true;
}
}  // namespace basalt::core

namespace {
using namespace yskn::nano;
constexpr int vocab = 100;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template <class F>
void refuses(F&& f, const char* why) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(why);
}

// Its running state depends on every token and on their order, as a recurrent layer's does.
struct Recurrent : basalt::model::ModelSession {
    uint64_t state = 0;
    int64_t at = 0;
    int read = 0, saves = 0;

    float logit(int token) const { return static_cast<float>((state >> (token % 40)) & 1023u); }
    void take(const int32_t* tokens, int n, int64_t pos) {
        if (pos == 0) state = 0, at = 0;
        check(pos == at, "read from a position that the running state is not at");
        for (int i = 0; i < n; ++i) state = state * 1099511628211u + static_cast<uint64_t>(tokens[i]) + 1;
        at += n;
        read += n;
    }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& p) override {
        take(p.tokens, p.n_tokens, p.pos);
        return {};
    }
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        check(r.n_tokens == 1 && !r.row_tokens && !r.next_token, "scoring must not generate");
        take(r.tokens, 1, r.pos);
        for (int t = 0; t < vocab; ++t) r.logits[t] = logit(t);
        return {};
    }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& running) override {
        if (save) check(pos == at, "saved another position"), ++saves;
        running.regions.push_back({&state, sizeof state});
        return {};
    }
    basalt::model::Result running_restored(int64_t pos, const uint8_t*) override {
        at = pos;
        return {};
    }
};

std::vector<std::vector<float>> run(Recurrent& session, const std::string& line, int context = 64) {
    Engine engine{session, context, 2, nullptr};
    return score(engine, parse_score(line, vocab), vocab);
}
}  // namespace

int main() try {
    Recurrent session;
    const auto shared = run(session, "SCORE 7,9 1,2,3,4 5,6 5,8 6");
    check(shared.size() == 3 && shared[0].size() == 2, "one row a tail, one score a pick");
    check(session.read == 4 + 2 + 2 + 1 && session.saves == 1, "read the shared part more than once");
    const std::array<const char*, 3> whole{"SCORE 7,9 1 2,3,4,5,6", "SCORE 7,9 1,2 3,4,5,8", "SCORE 7,9 1,2,3 4,6"};
    for (size_t i = 0; i < whole.size(); ++i)
        check(run(session, whole[i]).front() == shared[i], "a tail does not score as its whole prompt does");
    check(session.saves == 1, "one tail needs no checkpoint");
    const auto row = run(session, "SCORE 9,7,30 1,2,3,4 5,6").front();
    check(row == std::vector<float>({session.logit(9), session.logit(7), session.logit(30)}), "scores follow the order of the picks");

    for (const char* line : {"SCORE", "SCORE 1", "SCORE 1 2", "SCORE x 1 2", "SCORE 1 1 100", "SCORE 1 1,, 2", "SCORE 1 -1 2", "GEN 1 2 3"})
        refuses([&] { parse_score(line, vocab); }, line);
    refuses([&] { run(session, "SCORE 1 1,2,3 4,5", 4); }, "accepted more than the context holds");
    check(run(session, "SCORE 1 1,2,3 4,5", 5).size() == 1, "refused a prompt that just fits");
    check(parse_request("GEN 3 1,2,3", vocab).prompt == std::vector<Token>({1, 2, 3}), "GEN no longer reads its prompt");
    std::puts("Nano: shared prefix, picks, bounds and refusals of SCORE passed");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano test: %s\n", ex.what());
    return 1;
}
