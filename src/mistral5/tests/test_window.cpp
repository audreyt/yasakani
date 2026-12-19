// SPDX-License-Identifier: Apache-2.0
#include "../schedule.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>

using namespace yskn::nano;

static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static History records() {
    std::vector<Token> prompt;
    for (int i = 0; i < 4; ++i) {
        prompt.push_back(100 + i);
        for (Token field = 1; field <= 15; ++field) prompt.push_back(field);
    }
    return History(prompt);
}

static void legacy_unless_exactly_one() {
    History empty({});
    auto history = records();
    for (const char* setting : std::array<const char*, 6>{nullptr, "", "0", "01", "1x", "true"}) {
        Schedule policy(setting, 4);
        policy.observe({}, 0, 4);
        for (int i = 0; i < 40; ++i) {
            const auto d = policy.next(empty, 104, 16);
            check(d.mtp == 3, "legacy MTP changed after expensive misses");
            policy.observe(d, 0, 40);
        }
        for (int accepted : {0, 2, 1, 0}) {
            const auto d = policy.next(history, 104, 16);
            check(d.lookup.size() == 15 && !d.mtp, "legacy lookup or two-accept reset changed");
            policy.observe(d, accepted, 40);
        }
        const auto fallback = policy.next(history, 104, 16);
        check(fallback.mtp == 3 && !fallback.copy(), "two weak copies must skip one lookup");
        policy.observe(fallback, 0, 40);
        check(policy.next(history, 104, 16).lookup.size() == 15, "legacy lookup failed to resume");
    }
}

static void respect_window_caps() {
    History empty({});
    auto history = records();
    for (const char* setting : std::array<const char*, 2>{nullptr, "1"}) {
        Schedule wide(setting, 16), small(setting, 2), plain(setting, 1);
        check(wide.next(empty, 104, 16).mtp == 3, "MTP exceeded backend chain length");
        check(small.next(empty, 104, 16).mtp == 1, "ignored smaller session window");
        check(plain.next(empty, 104, 16).depth() == 0, "launched a disabled drafter");
        check(wide.next(empty, 104, 3).mtp == 2, "MTP consumed the anchor's room");
        check(plain.next(history, 104, 8).lookup.size() == 7, "lookup confused verify and MTP caps");
        check(wide.next(history, 104, 1).depth() == 0, "last row must be target only");
    }
}

static void back_off_and_recover() {
    History empty({});
    Schedule policy("1", 4);
    policy.observe({}, 0, 4);
    int steps = 0;
    for (int i = 0; i < 80; ++i) {
        const auto d = policy.next(empty, 104, 16);
        if (i >= 48) steps += d.mtp;
        // Also covers launches whose confidence filter left no drafts to verify.
        policy.observe(d, 0, 4 + d.mtp);
    }
    check(steps == 12, "expected four three-step probes in 32 failed rounds");
    Schedule fresh("1", 4);
    check(fresh.next(empty, 104, 16).mtp == 3, "backoff leaked to a new request");

    steps = 0;
    for (int i = 0; i < 64; ++i) {
        const auto d = policy.next(empty, 104, 16);
        if (i >= 32) steps += d.mtp;
        policy.observe(d, d.mtp, 4 + d.mtp);
    }
    check(steps == 31 * 3, "probes failed to recover full MTP with one plain refresh");
}

static void price_the_marginal_step() {
    History empty({});
    Schedule policy("1", 4);
    policy.observe({}, 0, 4);
    int twos = 0, threes = 0;
    for (int i = 0; i < 24; ++i) {
        const auto d = policy.next(empty, 104, 16);
        if (i >= 16) {
            twos += d.mtp == 2;
            threes += d.mtp == 3;
        }
        policy.observe(d, std::min(2, d.mtp), 4 + d.mtp);
    }
    check(twos == 7 && threes == 1, "kept paying for a rejected third step or never probed it");
}

static void same_acceptance_different_cost() {
    for (bool copy : {false, true}) {
        History history = copy ? records() : History({});
        Schedule cheap("1", 4), dear("1", 4);
        cheap.observe({}, 0, 4);
        dear.observe({}, 0, 4);
        const int depth = copy ? 15 : 3;
        for (int i = 0; i < 4; ++i) {
            const auto a = cheap.next(history, 104, 16);
            const auto b = dear.next(history, 104, 16);
            check(a.depth() == depth && b.depth() == depth, "cost comparison lost its matched inputs");
            cheap.observe(a, depth, 4 + depth);
            dear.observe(b, depth, 4 + 6 * depth);
        }
        check(cheap.next(history, 104, 16).depth() == depth, "dropped a profitable continuation");
        const auto fallback = dear.next(history, 104, 16);
        check(!fallback.copy() && fallback.mtp == (copy ? 3 : 0), "ignored cost at identical acceptance");
    }
}

static void lookup_recovers_independently() {
    auto history = records();
    Schedule policy("1", 4);
    policy.observe({}, 0, 4);
    int fallback = 0;
    for (int i = 0; i < 24; ++i) {
        const auto d = policy.next(history, 104, 16);
        if (i >= 8 && d.mtp == 3) ++fallback;
        policy.observe(d, d.mtp, 4 + d.depth());
    }
    check(fallback == 14, "bad lookup should yield to MTP except for two probes");
    for (int i = 0; i < 32; ++i) {
        const auto d = policy.next(history, 104, 16);
        policy.observe(d, d.depth(), 4 + d.depth());
    }
    // Every record has a changing ID followed by fifteen stable fields.
    for (Token id = 104; id < 168; ++id) {
        const auto d = policy.next(history, id, 16);
        check(d.lookup.size() == 15 && !d.mtp, "productive record lost its full lookup");
        std::array<Token, 16> ids{id}, target{};
        std::copy(d.lookup.begin(), d.lookup.end(), ids.begin() + 1);
        for (int i = 0; i < 15; ++i) target[i] = i + 1;
        target.back() = id + 1;
        const int keep = verified(ids, target, -1);
        check(keep == 16, "lookup did not predict the target's stable fields");
        policy.observe(d, keep - 1, 19);
        history.append(Tokens(ids).first(keep));
    }
}

int main() try {
    const std::array<Token, 6> input{9, 10, 20, 30, 40, 50};
    const std::array<Token, 6> draws{10, 20, 77, 40, 50, 60};
    check(verified(input, draws, 2) == 3, "discard every row after the first mismatch");
    check(verified(input, draws, 20) == 2, "stop at EOS even when later rows agree");
    check(verified(input, draws, 77) == 3, "keep EOS when it corrects a draft");
    check(verified(input, std::array<Token, 6>{10, 20, 30, 40, 50, 60}, 2) == 6,
          "bonus token after a fully accepted window");
    check(verified(input, std::array<Token, 6>{1, 20, 30, 40, 50, 60}, 2) == 1,
          "a wrong first draft still advances the target by one");

    // No known suffix: return control to the neural drafter.
    const std::array<Token, 16> line{31, 32, 33, 34, 35, 36, 37, 38, 81, 82, 83, 84, 85, 86, 87, 88};
    History history(line);
    check(history.propose(107, 16).empty(), "invented continuation");
    history.append(std::span(line).first(7));
    const auto draft = history.propose(38, 16);
    check(draft.size() >= 6 && std::equal(draft.begin(), draft.begin() + 6, line.begin() + 8),
          "lost the prior record's continuation");
    check(history.propose(38, 1).empty(), "one free row must hold the anchor");
    check(history.propose(38, 4).size() <= 3, "read beyond the context");
    History unrelated{Tokens(line).first(7)};
    check(unrelated.propose(38, 16).empty(), "a new request inherited the last answer");
    // The next record starts with a different field. Exact suffix copies
    // cannot follow it, but the other fields have followed a stable period.
    std::vector<Token> stream;
    const std::array<Token, 9> fields{61, 2, 77, 91, 23, 51, 42, 22, 73};
    for (int n = 0; n < 7; ++n) {
        stream.push_back(700 + 9 * n);
        stream.insert(stream.end(), fields.begin(), fields.end());
    }
    History series(stream);
    const auto next = series.propose(1229, 10);
    check(next.size() == fields.size() && std::equal(next.begin(), next.end(), fields.begin()),
          "failed to resume a repeating record after a changing field");
    check(series.propose(1229, 3).size() <= 2, "repeated record crossed the last two rows");
    std::puts("Nano: verified prefix, bonus, EOS, bounds and request isolation passed");
    legacy_unless_exactly_one();
    respect_window_caps();
    back_off_and_recover();
    price_the_marginal_step();
    same_acceptance_different_cost();
    lookup_recovers_independently();
    std::puts("Nano: legacy, depth caps, launch cost, backoff, probes and 15-token records passed");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano test: %s\n", ex.what());
    return 1;
}
