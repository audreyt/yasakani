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

inline std::string sanitize_error(std::string_view msg) {
    std::string out;
    out.reserve(msg.size());
    for (char c : msg) out.push_back((c == '\r' || c == '\n') ? ' ' : c);
    return out.find_first_not_of(' ') == std::string::npos ? std::string("invalid request") : out;
}

inline std::vector<Token> parse_ids(std::string_view ids, int vocab) {
    std::vector<Token> all;
    for (;;) {
        const auto end = ids.find(',');
        const Token t = number<Token>(ids.substr(0, end));
        if (t < 0 || t >= vocab) throw std::invalid_argument("token outside vocabulary");
        all.push_back(t);
        if (end == ids.npos) return all;
        ids.remove_prefix(end + 1);
    }
}

inline ScoreRequest parse_score(const std::string& line, int vocab) {
    std::istringstream in(line);
    std::string word, picks, shared;
    if (!(in >> word >> picks >> shared) || word != "SCORE")
        throw std::invalid_argument("expected SCORE picks shared tail [tail ...]");
    ScoreRequest q{parse_ids(picks, vocab), parse_ids(shared, vocab), {}};
    while (in >> word) q.tails.push_back(parse_ids(word, vocab));
    if (q.tails.empty()) throw std::invalid_argument("expected SCORE picks shared tail [tail ...]");
    return q;
}

// Single stream, token IDs (plus optional inline PNG/JPEG img=<offset>:<hex> when --vision is on),
// no implicit cache or cross-request state.
inline Request parse_request(const std::string& line, int vocab, bool vision = false, Token img_token = -1) {
    std::istringstream in(line);
    std::string word;
    if (!(in >> word) || word != "GEN" || !(in >> word))
        throw std::invalid_argument("expected GEN N [sampling keys] [img=offset:hex ...] ids");
    Request q;
    q.limit = number<int>(word);
    auto& s = q.sampling;
    s.top_p = 1;
    s.top_k = 0;
    bool seeded = false;
    size_t image_bytes = 0;
    while (in >> word) {
        const auto eq = word.find('=');
        if (eq == std::string::npos) {
            q.prompt = parse_ids(word, vocab);
            if (in >> word) throw std::invalid_argument("unexpected input after prompt");
            break;
        }
        const auto key = word.substr(0, eq);
        const auto val = std::string_view(word).substr(eq + 1);
        if (key == "temperature") s.temperature = number<float>(val);
        else if (key == "top_k") s.top_k = number<int>(val);
        else if (key == "top_p") s.top_p = number<float>(val);
        else if (key == "seed") { s.seed = number<uint64_t>(val); seeded = true; }
        else if (key == "img") {
            if (!vision) throw std::invalid_argument("vision is disabled");
            if (q.images.size() >= max_images) throw std::invalid_argument("too many images");
            ImageInput im = decode_hex_image(val, max_image_bytes - image_bytes);
            if (!q.images.empty() && im.offset <= q.images.back().offset)
                throw std::invalid_argument("image offsets must be strictly increasing");
            image_bytes += im.bytes.size();
            q.images.push_back(std::move(im));
        }
        else throw std::invalid_argument("unsupported sampling key: " + key);
    }
    if (q.prompt.empty() || q.limit <= 0) throw std::invalid_argument("empty prompt or nonpositive limit");
    s.greedy = s.temperature == 0;
    if (s.temperature < 0 || s.top_p <= 0 || s.top_p > 1 || s.top_k < 0 ||
        (!s.greedy && (!seeded || s.top_k < 1 || s.top_k > basalt::kernels::kSamplerNarrowMax)))
        throw std::invalid_argument("sampling requires a seed, top_k 1..64 and top_p in (0,1]");
    validate_request_images(q.prompt, q.images, vision, img_token);
    return q;
}

inline void serve(Engine& engine, int vocab) {
    std::printf("INFO engine=yskn_nano context=%d logit_bias=%d spec=%d%s %s\nREADY %d stop\n",
                engine.context, vocab, engine.session.max_window(),
                engine.vision ? " vision=1" : "", engine.session.info_words().c_str(), engine.context);
    std::fflush(stdout);
    for (std::string line; std::getline(std::cin, line) && line != "QUIT"; std::fflush(stdout)) {
        try {
            if (line == "SCORE" || line.starts_with("SCORE ")) {
                for (const auto& row : score(engine, parse_score(line, vocab), vocab)) {
                    std::printf("S");
                    for (float logit : row) std::printf(" %.6g", logit);
                    std::printf("\n");
                }
                std::printf("SCORED\n");
                continue;
            }
            const auto q = parse_request(line, vocab, engine.vision, engine.img_token);
            const auto r = generate(engine, q, [](Tokens rows) {
                for (Token t : rows) std::printf("T %d\n", t);
                std::fflush(stdout);
            });
            std::printf("DONE %d %zu %.3f %.3f %s %d %d 0 %lld %lld 0 %lld 0 %zu %lld %d %.3f\n",
                        r.generated, r.prompt_tokens, r.prefill_ms, r.decode_ms, r.stopped ? "stop" : "length",
                        r.accepted, r.offered, (long long)r.counts.hits, (long long)r.counts.lookups,
                        (long long)r.counts.files, r.prompt_tokens - 1, (long long)r.counts.offloaded,
                        r.windows, r.prefill_ms);
        } catch (const std::invalid_argument& error) {
            std::printf("ERR %s\n", sanitize_error(error.what()).c_str());
        }
    }
}
}  // namespace yskn::nano
