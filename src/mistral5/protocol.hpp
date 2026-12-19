// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "decode.hpp"

#include <charconv>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string_view>

namespace yskn::nano {
template<class T>
T number(std::string_view s) {
    T value{};
    const auto [p, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (error != std::errc{} || p != s.data() + s.size() || !std::isfinite(value))
        throw std::invalid_argument("invalid number: " + std::string(s));
    return value;
}

// Single stream, token IDs, no implicit cache or cross-request state.
inline Request parse_request(const std::string& line, int vocab) {
    std::istringstream in(line);
    std::string word;
    if (!(in >> word) || word != "GEN" || !(in >> word))
        throw std::invalid_argument("expected GEN N [sampling keys] ids");
    Request q;
    q.limit = number<int>(word);
    auto& s = q.sampling;
    s.top_p = 1;
    s.top_k = 0;
    bool seeded = false;
    while (in >> word) {
        const auto eq = word.find('=');
        if (eq == std::string::npos) {
            std::string_view ids(word);
            for (;;) {
                const auto end = ids.find(',');
                const Token t = number<Token>(ids.substr(0, end));
                if (t < 0 || t >= vocab) throw std::invalid_argument("token outside vocabulary");
                q.prompt.push_back(t);
                if (end == ids.npos) break;
                ids.remove_prefix(end + 1);
            }
            if (in >> word) throw std::invalid_argument("unexpected input after prompt");
            break;
        }
        const auto key = word.substr(0, eq);
        const auto val = std::string_view(word).substr(eq + 1);
        if (key == "temperature") s.temperature = number<float>(val);
        else if (key == "top_k") s.top_k = number<int>(val);
        else if (key == "top_p") s.top_p = number<float>(val);
        else if (key == "seed") { s.seed = number<uint64_t>(val); seeded = true; }
        else if (key == "rid") {
            if (q.rid || !(q.rid = number<uint64_t>(val))) throw std::invalid_argument("invalid request id");
        }
        else throw std::invalid_argument("unsupported sampling key: " + key);
    }
    if (q.prompt.empty() || q.limit <= 0) throw std::invalid_argument("empty prompt or nonpositive limit");
    s.greedy = s.temperature == 0;
    if (s.temperature < 0 || s.top_p <= 0 || s.top_p > 1 || s.top_k < 0 ||
        (!s.greedy && (!seeded || s.top_k < 1 || s.top_k > basalt::kernels::kSamplerNarrowMax)))
        throw std::invalid_argument("sampling requires a seed, top_k 1..64 and top_p in (0,1]");
    return q;
}

inline void serve(Engine& engine, int vocab) {
    std::printf("INFO engine=yskn_nano context=%d logit_bias=%d spec=%d %s\nREADY %d stop\n",
                engine.context, vocab, engine.session.max_window(), engine.session.info_words().c_str(), engine.context);
    std::fflush(stdout);
    for (std::string line; std::getline(std::cin, line) && line != "QUIT"; std::fflush(stdout)) {
        try {
            const auto q = parse_request(line, vocab);
            const auto r = generate(engine, q, [](Tokens rows) {
                for (Token t : rows) std::printf("T %d\n", t);
                std::fflush(stdout);
            });
            std::printf("DONE %d %zu %.3f %.3f %s %d %d 0 %lld %lld 0 %lld 0 %zu %lld %d %.3f\n",
                        r.generated, q.prompt.size(), r.prefill_ms, r.decode_ms, r.stopped ? "stop" : "length",
                        r.accepted, r.offered, (long long)r.counts.hits, (long long)r.counts.lookups,
                        (long long)r.counts.files, q.prompt.size() - 1, (long long)r.counts.offloaded,
                        r.windows, r.prefill_ms);
        } catch (const std::invalid_argument& error) {
            std::printf("ERR %s\n", error.what());
        }
    }
}
}  // namespace yskn::nano
