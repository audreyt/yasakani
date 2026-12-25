// SPDX-License-Identifier: Apache-2.0
// A read that resumes must draw what a read from the start draws. The session here is a hash of all it was given, of
// the order, and of the chunks it came in. No GPU required.
#include "../protocol.hpp"
#include "../prefix.hpp"
#include "basalt/kernels/wait_abort.hpp"

#include <cstring>
#include <random>

namespace basalt::kernels {
unsigned long long wait_abort_code() { return 0; }
std::string wait_abort_text(unsigned long long) { return {}; }
}  // namespace basalt::kernels

namespace basalt::core {
bool running_copy_out(const RunningState& s, uint8_t* host, std::string&) {
    for (const auto& r : s.regions) { std::memcpy(host, r.dev, r.bytes); host += r.bytes; }
    return true;
}
bool running_copy_in(const RunningState& s, const uint8_t* host, std::string&) {
    for (const auto& r : s.regions) { std::memcpy(r.dev, host, r.bytes); host += r.bytes; }
    return true;
}
}  // namespace basalt::core

namespace {
using namespace yskn::nano;
using Call = basalt::model::Result;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

uint64_t mix(uint64_t h, uint64_t v) {
    h = (h ^ v) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}

struct HashSession : basalt::model::ModelSession {
    uint64_t state = 0;
    int64_t at = 0, read = 0;
    std::vector<uint64_t> cells = std::vector<uint64_t>(400000);
    std::vector<Token> window;

    void settle(int64_t pos) {
        if (!pos) { state = 0; at = 0; window.clear(); }
        check(pos >= at && pos - at <= static_cast<int64_t>(window.size()), "position is not reachable");
        for (int64_t i = at; i < pos; ++i) step(static_cast<uint64_t>(window[static_cast<size_t>(i - at)]), i);
        at = pos;
        window.clear();
    }
    void step(uint64_t v, int64_t pos) { cells[static_cast<size_t>(pos)] = state = mix(state, v); }

    Call prefill_chunk(const basalt::model::PrefillRequest& p) override {
        settle(p.pos);
        for (int done = 0; done < p.n_tokens;) {
            const int n = static_cast<int>(std::min<int64_t>(prompt_grid, p.n_tokens - done));
            for (int i = 0; i < n; ++i) step(static_cast<uint64_t>(p.tokens[done + i]), at + i);
            state = mix(state, static_cast<uint64_t>(n));
            done += n;
            at += n;
        }
        read += p.n_tokens;
        return {};
    }
    Call encode_image(const uint8_t* data, size_t, std::vector<float>& rows, int& n, basalt::model::ImageGrid&) override {
        n = 5;
        rows.assign(5, static_cast<float>(data[19]));
        return {};
    }
    Call prefill_embeddings(const float* rows, int n, int64_t pos, basalt::model::ImageGrid) override {
        settle(pos);
        for (int i = 0; i < n; ++i) step(static_cast<uint64_t>(rows[i]) + 1000, pos + i);
        at += n;
        return {};
    }
    Call decode_window(const basalt::model::DecodeRequest& r) override {
        settle(r.pos);
        uint64_t h = state;
        for (int64_t i = 0; i < r.pos; ++i) h += cells[static_cast<size_t>(i)] * static_cast<uint64_t>(2 * i + 1);
        for (int i = 0; i < r.n_tokens; ++i) {
            h = mix(h, static_cast<uint64_t>(r.tokens[i]));
            r.row_tokens[i] = static_cast<Token>(h % 200);
        }
        window.assign(r.tokens, r.tokens + r.n_tokens);
        return {};
    }
    Call running_state(int64_t pos, bool save, basalt::core::RunningState& s) override {
        if (save) settle(pos);
        s.regions.push_back({&state, sizeof state});
        return {};
    }
    Call running_restored(int64_t pos, const uint8_t*) override {
        at = pos;
        window.clear();
        return {};
    }
    size_t cells_bytes(int64_t n) const override { return static_cast<size_t>(n) * 8; }
    Call save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t n) override {
        kv.assign(1, {});
        kv[0].cells = n;
        kv[0].k.resize(static_cast<size_t>(n) * 8);
        kv[0].k.visit(0, kv[0].k.size(), [&](uint8_t* p, size_t len, size_t off) {
            std::memcpy(p, reinterpret_cast<uint8_t*>(cells.data()) + off, len);
            return true;
        });
        return {};
    }
    Call restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t n) override {
        check(kv.size() == 1 && kv[0].cells == n, "cells of another length");
        kv[0].k.visit(0, kv[0].k.size(), [&](const uint8_t* p, size_t len, size_t off) {
            std::memcpy(reinterpret_cast<uint8_t*>(cells.data()) + off, p, len);
            return true;
        });
        return {};
    }
};

std::vector<Token> draw(Engine& e, const Request& q) {
    std::vector<Token> out;
    generate(e, q, [&](Tokens t) { out.insert(out.end(), t.begin(), t.end()); });
    return out;
}

void test_random_conversations(size_t budget) {
    constexpr Token img = 256;
    HashSession warm, cold;
    Prefix prefix(warm, budget);
    Engine a{warm, 400000, 299, nullptr, true, img, 1, &prefix}, b{cold, 400000, 299, nullptr, true, img, 1};
    std::mt19937 rnd(1225);
    std::vector<Token> system(50000);
    for (auto& t : system) t = static_cast<Token>(rnd() % 200);
    std::vector<Request> talks(4);
    const auto add = [&](Request& q, size_t n) { for (; n; --n) q.prompt.push_back(static_cast<Token>(rnd() % 200)); };
    for (size_t i = 0; i < talks.size(); ++i) {
        if (i != 3) talks[i].prompt = system;
        add(talks[i], 100);
        talks[i].limit = 7;
    }
    for (int turn = 0; turn < 120; ++turn) {
        auto& q = talks[rnd() % talks.size()];
        const auto kind = rnd() % 12;
        if (q.prompt.size() > 200000 || kind == 0) {  // a compaction
            q.images.clear();
            q.prompt.resize(std::min<size_t>(q.prompt.size(), 50000));
            std::erase(q.prompt, img);
        }
        if (kind == 1 && q.images.size() < 3) {
            // The width is what this session sees of a picture.
            const std::vector<uint8_t> png{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0, 0, 0, 13, 'I', 'H', 'D', 'R',
                                           0, 0, 0, static_cast<uint8_t>(100 + rnd() % 100), 0, 0, 0, 8, 8, 0, 0, 0, 0, 0, 0, 0, 0,
                                           0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82};
            q.images.push_back({q.prompt.size(), png});
            q.prompt.push_back(img);
        }
        if (kind == 2 && !q.images.empty()) q.images.back().bytes[19] ^= 1;  // another picture in the same place
        add(q, 1 + rnd() % (kind == 3 ? 60000 : 4000));
        check(draw(a, q) == draw(b, q), "a resumed read draws other tokens");
    }
    std::printf("budget %zu MiB: read %lld of %lld rows\n", budget >> 20, (long long)warm.read, (long long)cold.read);
    check(warm.read * (budget >= 64 << 20 ? 5 : 1) < cold.read, "too little was reused");
}
}  // namespace

int main() try {
    test_random_conversations(64 << 20);
    test_random_conversations(2 << 20);
    test_random_conversations(0);
    std::puts("PASS: Nano prefix");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano prefix test: %s\n", ex.what());
    return 1;
}
