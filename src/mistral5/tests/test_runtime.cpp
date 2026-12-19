// SPDX-License-Identifier: Apache-2.0
// Exercise the production scheduler and pipe protocol without a GPU.
#include "../protocol.hpp"
#include "basalt/kernels/wait_abort.hpp"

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

    Call kv_back(int64_t end) override {
        if (end > ceiling) return {Status::Refused, "out of pages"};
        backed = std::max(end, backed);
        if (end > 131072) slots = 8;
        return {};
    }
    void kv_trim(int64_t end) override { backed = std::min(backed, end); }
    Call set_low_memory(bool low, int64_t& count) override {
        count = slots = low ? 0 : (backed > 131072 ? 8 : 16);
        return {};
    }
    std::vector<CardExperts> experts_by_card() const override { return {{0, slots, 0}}; }
    std::string kv_pool_line() const override { return "backed=" + std::to_string(backed); }
    Call prefill_chunk(const basalt::model::PrefillRequest& p) override {
        return kv_back(p.pos + p.n_tokens);
    }
    Call decode_window(const basalt::model::DecodeRequest& r) override {
        if (auto b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
        for (int i = 0; i < r.n_tokens; ++i) r.row_tokens[i] = r.tokens[i] + 1;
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
    if (argc == 2 && std::string_view(argv[1]) == "--serve") {
        yskn::nano::serve(e, 262144);
        return 0;
    }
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
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano runtime test: %s\n", ex.what());
    return 1;
}
