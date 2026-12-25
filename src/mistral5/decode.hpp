// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "vision.hpp"
#include "basalt/model/adapter.hpp"
#include <cstdio>
#include <functional>

namespace yskn::nano {
class Prefix;

struct Request {
    std::vector<Token> prompt;
    std::vector<ImageInput> images;
    int limit = 512;
    basalt::kernels::SamplerParams sampling{};
    Request() { sampling.greedy = true; sampling.temperature = 0; }
};

struct Engine {
    basalt::model::ModelSession& session;
    int context;
    Token eos;
    FILE* log;
    bool vision = false;
    Token img_token = -1;
    int n_embd = 0;
    Prefix* prefix = nullptr;  // null: every prompt is read from the start
};

struct Result {
    int generated = 0, accepted = 0, offered = 0, windows = 0, lookup = 0;
    size_t prompt_tokens = 0, resumed = 0;
    double prefill_ms = 0, decode_ms = 0;
    bool stopped = false;
    basalt::model::ModelSession::ExpertCounts counts{};
};

void require(const basalt::model::Result& r);
Result generate(Engine& engine, const Request& request, const std::function<void(Tokens)>& emit);
}  // namespace yskn::nano
