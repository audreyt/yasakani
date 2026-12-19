// SPDX-License-Identifier: Apache-2.0
// Exercise the production scheduler and pipe protocol without a GPU.
#include "../protocol.hpp"
#include "basalt/kernels/wait_abort.hpp"

namespace yskn::nano {
// Stand in for a single GPU region without importing the CUDA runtime.
void snapshot_out(const basalt::core::RunningState& state, uint8_t* bytes) {
    std::memcpy(bytes, state.regions.at(0).dev, state.bytes());
}
void snapshot_in(const basalt::core::RunningState& state, const uint8_t* bytes) {
    std::memcpy(state.regions.at(0).dev, bytes, state.bytes());
}
}

namespace basalt::kernels {
unsigned long long wait_abort_code() { return 0; }
std::string wait_abort_text(unsigned long long) { return "unexpected device timeout"; }
}

namespace {
using namespace yskn::nano;
using Status = basalt::model::Status;
using Call = basalt::model::Result;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Session : basalt::model::ModelSession {
    int64_t backed = 0;
    int64_t slots = 16;
    int64_t ceiling = 1048576;
    int recurrent = 0, cells = 0;
    int64_t read = 0;
    size_t cells_bytes(int64_t) const override { return 4; }
    Call running_state(int64_t, bool, basalt::core::RunningState& state) override {
        state.regions.push_back({&recurrent, sizeof(recurrent)});
        return {};
    }
    Call save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t n) override {
        auto& row = kv.emplace_back();
        row.cells = n;
        row.format = cells;
        return {};
    }
    Call restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t n) override {
        check(kv.at(0).cells == n, "wrong restored length");
        cells = kv.at(0).format;
        return kv_back(n);
    }

    Call kv_back(int64_t end) override {
        if (end > ceiling) return {Status::Refused, "out of pages"};
        backed = std::max(end, backed);
        if (end > 131072) slots = 8;
        return {};
    }
    // A single grow mapped one indivisible extent. A partial logical trim
    // cannot return its tail, as on Basalt v0.9.0 with an empty reservoir.
    void kv_trim(int64_t end) override { if (end == 0) backed = 0; }
    Call set_low_memory(bool low, int64_t& count) override {
        count = slots = low ? 0 : (backed > 131072 ? 8 : 16);
        return {};
    }
    std::vector<CardExperts> experts_by_card() const override { return {{0, slots, 0}}; }
    std::string kv_pool_line() const override { return "backed=" + std::to_string(backed); }
    Call prefill_chunk(const basalt::model::PrefillRequest& p) override {
        if (p.pos == 0) recurrent = cells = 0;
        read += p.n_tokens;
        for (int i = 0; i < p.n_tokens; ++i) {
            recurrent = (31 * recurrent + p.tokens[i]) % 97;
            cells = (cells + p.tokens[i]) % 89;
        }
        return kv_back(p.pos + p.n_tokens);
    }
    Call decode_window(const basalt::model::DecodeRequest& r) override {
        if (auto b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
        for (int i = 0; i < r.n_tokens; ++i)
            r.row_tokens[i] = r.tokens[i] + 1 + cells + recurrent;
        return {};
    }
};

template<class F>
void refused(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted invalid operation");
}
}  // namespace

int main(int argc, char** argv) try {
    Session s;
    yskn::nano::Engine e{s, 1048576, 2, nullptr};
    yskn::nano::Prefix prefix;
    e.prefix = &prefix;
    prefix.budget = 1024;
    if (argc == 2 && std::string_view(argv[1]) == "--serve") {
        yskn::nano::serve(e, 262144);
        return 0;
    }
    control(e, "LIMIT 131072");
    check(!s.backed, "shrink from cold allocated pages");
    control(e, "LIMIT 1048576");
    control(e, "RESERVE 1048576");
    check(s.slots == 8 && s.backed == 1048576, "growth did not borrow expert space");
    control(e, "LIMIT 131072");
    check(s.slots == 16 && s.backed == 131072, "shrink did not return expert space");
    for (const char* bad : {"LIMIT 0", "LIMIT -1", "LIMIT 1048577", "RESERVE 131073", "TRIM 0", "LIMIT 15x"})
        refused([&] { control(e, bad); });
    check(e.context == 131072 && s.backed == 131072, "rejection changed limit or pages");
    control(e, "TRIM");
    control(e, "LIMIT 1048576");
    check(!s.backed && e.context == 1048576, "relaxed limit allocated eagerly");
    s.ceiling = 256;
    refused([&] { control(e, "RESERVE 257"); });
    check(!s.backed, "refusal left partial reservation");
    control(e, "RESERVE 200");
    s.ceiling = 50;
    control(e, "LIMIT 100");
    check(!s.backed && e.context == 100, "denied rewarm should leave pages lazy");
    s.ceiling = 256;
    control(e, "LIMIT 1048576");
    control(e, "SLEEP");
    const auto q = yskn::nano::parse_request("GEN 3 4,5,6", 100);
    auto run = [&] { return generate(e, q, [](yskn::nano::Tokens) {}); };
    refused(run);
    check(!s.slots && !s.backed, "sleeping session touched memory");
    control(e, "WAKE");
    e.idle_context = 1;
    const auto r = run();
    check(s.backed == 5 && r.generated == 3, "generation did not recover");
    e.finish_request(5);
    check(s.backed == 1, "unused KV retained after long turn");
    std::puts("PASS: elastic KV, admission, expert lending, sleep and recovery");
    auto reply = [&](const char* line, size_t reused) {
        std::vector<Token> tokens;
        const auto request = parse_request(line, 100);
        auto result = generate(e, request, [&](Tokens t) { tokens.insert(tokens.end(), t.begin(), t.end()); });
        check(result.reused == reused, "incorrect prefix hit");
        return tokens;
    };
    const auto cold = reply("GEN 3 cache=A 4,5,6", 0);
    control(e, "TRIM");
    s.recurrent = s.cells = -20;
    const auto old_reads = s.read;
    check(reply("GEN 3 cache=A 4,5,6", 2) == cold && s.read == old_reads, "cold vs restored");
    const auto warm = reply("GEN 3 cache=A 4,5,9,10", 2);
    check(s.read == old_reads + 1 && reply("GEN 3 4,5,9,10", 0) == warm, "extended suffix");
    reply("GEN 3 cache=B 4,5,9,10", 0);
    reply("GEN 3 cache=B 4,3,9,10", 0);
    control(e, "FORGET");
    check(prefix.size() == 0, "forgotten snapshot remained live");
    prefix.budget = 1;
    reply("GEN 3 cache=A 4,5,6", 0);
    check(prefix.size() == 0, "checkpoint exceeded budget");
    refused([] { parse_request("GEN 1 cache=bad/key 4", 100); });
    std::puts("PASS: exact-prefix reuse, state and cell restore, suffix reads, isolation and RAM budget");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano runtime test: %s\n", ex.what());
    return 1;
}
