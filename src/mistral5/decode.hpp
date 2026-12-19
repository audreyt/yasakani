// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "window.hpp"
#include "basalt/model/adapter.hpp"
#include <cstdio>
#include <functional>

namespace yskn::nano {
struct Request {
    std::vector<Token> prompt;
    int limit = 512;
    std::string cache;
    basalt::kernels::SamplerParams sampling{};
    Request() { sampling.greedy = true; sampling.temperature = 0; }
};

class Prefix;
struct Engine {
    basalt::model::ModelSession& session;
    int context;
    Token eos;
    FILE* log;
    const int capacity = context;
    int idle_context = -1;
    bool sleeping = false;
    Prefix* prefix = nullptr;
    int high_water = 0;

    void trim(int positions);
    void low_memory(bool low);
    void finish_request(int used);
};

struct Result {
    int generated = 0, accepted = 0, offered = 0, windows = 0, lookup = 0;
    size_t reused = 0;
    double prefill_ms = 0, decode_ms = 0;
    bool stopped = false;
    basalt::model::ModelSession::ExpertCounts counts{};
};

void require(const basalt::model::Result& r);
Result generate(Engine& engine, const Request& request, const std::function<void(Tokens)>& emit);
}  // namespace yskn::nano
