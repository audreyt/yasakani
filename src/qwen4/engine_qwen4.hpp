// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Standalone Engine Header (v7: DenseTurbo + Prefill TC + DFlash2 + Hybrid Lookup + Native LNORD + PLE4)
#pragma once

#include "q4_state_blob.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace yskn_q4 {

// ============================================================================
// Lossless Host-Side Prompt & History N-gram Matcher + Hybrid Spec Controller
//   - O(1) newest-first chained hash tables for n = 5, 4, 3 (longest-match-first)
//   - Reverse recency order so recent code/structure wins; exact O(removed) truncate()
//   - Strict defaults: YSKN_Q4_LOOKUP_MIN_N=5, YSKN_Q4_LOOKUP_MIN=6, YSKN_Q4_LOOKUP_MIN_HIST=384
//     (0% misfire on short chat/math/code prompts, full 2.1x speedup on verbatim quotes & long-context!)
//   - Adaptive DFlash2-competition guard + per-pattern 2x-zero suppression + soft cooldown
//   - Controlled via YSKN_Q4_HYBRID_LOOKUP (default 1), YSKN_Q4_LOOKUP_MIN (default 6),
//     YSKN_Q4_LOOKUP_MIN_N (default 5), YSKN_Q4_LOOKUP_MIN_HIST (default 384),
//     YSKN_Q4_LOOKUP_DEBUG (default 0)
// ============================================================================
struct HybridLookupStats {
  uint64_t total_rounds = 0;
  uint64_t lookup_queries = 0;
  uint64_t lookup_hits = 0;
  uint64_t lookup_suppressed = 0;
  uint64_t lookup_n5_hits = 0;
  uint64_t lookup_n4_hits = 0;
  uint64_t lookup_n3_hits = 0;
  uint64_t lookup_drafted_toks = 0;
  uint64_t lookup_accepted_toks = 0;
  uint64_t lookup_zero_acc = 0;
  uint64_t dflash_rounds = 0;
  uint64_t dflash_drafted_toks = 0;
  uint64_t dflash_accepted_toks = 0;
  double accept_ema = 5.5;
  double dflash_acc_ema = 3.5;
  double hit_rate_ema = 1.0;
};

struct HybridProposal {
  bool used_lookup = false;
  int n_cand = 0;
  int match_n = 0;
  int match_pos = -1;
  uint64_t pattern_key = 0;
};

class PromptNgramLookup {
 public:
  static constexpr int kMinN = 3;
  static constexpr int kMaxN = 5;
  static constexpr int kNumTables = kMaxN - kMinN + 1;  // 3 tables: n=3, 4, 5
  static constexpr uint32_t kInitBuckets = 4096u;
  static constexpr uint32_t kMaxBuckets = 262144u;      // 1 MiB/table cap even at 1M ctx
  static constexpr int kMaxProbe = 16;                  // O(1) bounded chain walk

  PromptNgramLookup() { reset(); }

  static inline uint64_t hash_ngram(const int32_t* p, int n) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(n);
    for (int i = 0; i < n; ++i) {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(p[i])) +
           0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
      h *= 0xBF58476D1CE4E5B9ull;
      h ^= h >> 27;
    }
    h *= 0x94D049BB133111EBull;
    return h ^ (h >> 31);
  }

  void set_active_min_n(int min_n) {
    const int clamped = std::max(kMinN, std::min(kMaxN, min_n));
    if (clamped == active_min_n_) return;
    active_min_n_ = clamped;
    if (!tokens_.empty()) {
      rehash(static_cast<uint32_t>(head_[kNumTables - 1].size()));
    }
  }
  int active_min_n() const noexcept { return active_min_n_; }

  void reset() {
    tokens_.clear();
    const int t0 = active_min_n_ - kMinN;
    for (int t = 0; t < kNumTables; ++t) {
      prev_[t].clear();
      if (t >= t0) {
        if (head_[t].size() != kInitBuckets) {
          head_[t].assign(kInitBuckets, -1);
        } else {
          std::fill(head_[t].begin(), head_[t].end(), -1);
        }
      } else {
        head_[t].clear();
      }
    }
    mask_ = kInitBuckets - 1u;
  }

  int size() const noexcept { return static_cast<int>(tokens_.size()); }
  uint32_t buckets() const noexcept { return static_cast<uint32_t>(head_[kNumTables - 1].size()); }
  // Buckets the growth policy guarantees for `n` tokens (it only grows, so a live table has at least this many).
  static uint32_t min_buckets_for(size_t n) noexcept {
    uint32_t c = kInitBuckets;
    while (c < kMaxBuckets && n * 2u > c) c <<= 1;
    return c;
  }
  // Rebuild from a saved history at a saved bucket count: index-order insertion at a fixed mask gives the same chains as
  // the incremental appends (growth rebuilds in index order too, and truncate is an exact LIFO undo).
  void rebuild(const int32_t* ids, size_t n, uint32_t n_buckets, int active_min_n) {
    active_min_n_ = active_min_n;
    tokens_.assign(ids, ids + n);
    rehash(n_buckets);
  }
  uint64_t digest() const noexcept {
    uint64_t h = 1469598103934665603ull ^ mask_ ^ (uint64_t(active_min_n_) << 40);
    auto mix = [&](const std::vector<int32_t>& v) {
      h = (h ^ v.size()) * 1099511628211ull;
      for (int32_t x : v) h = (h ^ uint32_t(x)) * 1099511628211ull;
    };
    mix(tokens_);
    // only the tables find_match reads (n >= active_min_n); the others are never read and may hold stale empty buckets
    for (int t = active_min_n_ - kMinN; t < kNumTables; ++t) { mix(head_[t]); mix(prev_[t]); }
    return h;
  }
  const std::vector<int32_t>& tokens() const noexcept { return tokens_; }

  void append_token(int32_t tok) {
    ensure_capacity_for(tokens_.size() + 1u);
    const int32_t idx = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);
    const int t0 = active_min_n_ - kMinN;
    for (int t = t0; t < kNumTables; ++t) {
      const int n = kMinN + t;
      if (idx >= n - 1) {
        const uint32_t b = static_cast<uint32_t>(hash_ngram(tokens_.data() + (idx - n + 1), n)) & mask_;
        prev_[t].push_back(head_[t][b]);
        head_[t][b] = idx;
      } else {
        prev_[t].push_back(-1);
      }
    }
  }

  void append_tokens(const int32_t* ids, int count) {
    if (!ids || count <= 0) return;
    const size_t new_sz = tokens_.size() + static_cast<size_t>(count);
    ensure_capacity_for(new_sz);
    tokens_.reserve(new_sz);
    const int t0 = active_min_n_ - kMinN;
    for (int t = t0; t < kNumTables; ++t) prev_[t].reserve(new_sz);
    for (int i = 0; i < count; ++i) {
      const int32_t idx = static_cast<int32_t>(tokens_.size());
      tokens_.push_back(ids[i]);
      for (int t = t0; t < kNumTables; ++t) {
        const int n = kMinN + t;
        if (idx >= n - 1) {
          const uint32_t b = static_cast<uint32_t>(hash_ngram(tokens_.data() + (idx - n + 1), n)) & mask_;
          prev_[t].push_back(head_[t][b]);
          head_[t][b] = idx;
        } else {
          prev_[t].push_back(-1);
        }
      }
    }
  }

  // Exact O(removed) LIFO hash-chain rollback to `new_pos` (0 <= new_pos <= size()).
  void truncate(int new_pos) {
    if (new_pos < 0) new_pos = 0;
    const int cur = static_cast<int>(tokens_.size());
    if (new_pos >= cur) return;
    if (new_pos == 0) {
      reset();
      return;
    }
    const int t0 = active_min_n_ - kMinN;
    for (int idx = cur - 1; idx >= new_pos; --idx) {
      for (int t = t0; t < kNumTables; ++t) {
        const int n = kMinN + t;
        if (idx >= n - 1) {
          const uint32_t b = static_cast<uint32_t>(hash_ngram(tokens_.data() + (idx - n + 1), n)) & mask_;
          head_[t][b] = prev_[t][static_cast<size_t>(idx)];
        }
      }
    }
    tokens_.resize(static_cast<size_t>(new_pos));
    for (int t = t0; t < kNumTables; ++t) {
      prev_[t].resize(static_cast<size_t>(new_pos));
    }
  }

  // Longest-match-first (n = 5 down to max(active_min_n_, min_ngram)) in strict reverse recency order.
  // Query suffix is `[tokens_[L-(n-1) .. L-1], frontier_tok]`.
  bool find_match(int32_t frontier_tok, int min_cand, int max_draft,
                  int32_t* out_cands, int& out_n_cand, int& out_match_n,
                  uint64_t& out_pattern_key, int& out_match_pos,
                  int min_ngram = kMinN) const noexcept {
    out_n_cand = 0;
    out_match_n = 0;
    out_pattern_key = 0;
    out_match_pos = -1;
    const int eff_min_n = std::max(active_min_n_, std::min(kMaxN, min_ngram));
    const int L = static_cast<int>(tokens_.size());
    if (L < eff_min_n - 1 || max_draft <= 0 || min_cand <= 0 || !out_cands) return false;

    int32_t q[kMaxN];
    const int q_len = std::min(kMaxN, L + 1);
    for (int i = 0; i < q_len - 1; ++i) {
      q[i] = tokens_[static_cast<size_t>(L - (q_len - 1) + i)];
    }
    q[q_len - 1] = frontier_tok;

    for (int n = std::min(kMaxN, q_len); n >= eff_min_n; --n) {
      const int t = n - kMinN;
      const int32_t* pat = q + (q_len - n);
      const uint64_t h64 = hash_ngram(pat, n);
      const uint32_t b = static_cast<uint32_t>(h64) & mask_;
      int steps = 0;
      for (int p = head_[t][b]; p >= n - 1 && steps < kMaxProbe;
           p = prev_[t][static_cast<size_t>(p)], ++steps) {
        const int avail = L - p;
        if (avail < min_cand) continue;
        const int32_t* cand_pat = tokens_.data() + (p - n + 1);
        bool eq = true;
        for (int k = 0; k < n; ++k) {
          if (cand_pat[k] != pat[k]) {
            eq = false;
            break;
          }
        }
        if (!eq) continue;

        const int n_cand = std::min(max_draft, avail);
        for (int k = 0; k < n_cand; ++k) {
          const int src_i = p + 1 + k;
          out_cands[k] = (src_i < L) ? tokens_[static_cast<size_t>(src_i)] : frontier_tok;
        }
        out_n_cand = n_cand;
        out_match_n = n;
        out_pattern_key = h64 ^ (static_cast<uint64_t>(n) << 56);
        out_match_pos = p;
        return true;
      }
    }
    return false;
  }

  // Longest-match-first with minimum contiguous match length `min_match` (TensorFold patch 0010 enter_match=8, Apache-2.0).
  // Uses the existing 5-gram hash table and extends backward up to 32 tokens to reject coincidental short/indentation hits
  // and pick the true longest match when identical short n-grams repeat across a file.
  bool find_match_longest(int32_t frontier_tok, int min_match, int min_cand, int max_draft,
                          int32_t* out_cands, int& out_n_cand, int& out_match_len,
                          uint64_t& out_pattern_key, int& out_match_pos,
                          int limit_pos = -1, int prefer_near = -1) const noexcept {
    out_n_cand = 0;
    out_match_len = 0;
    out_pattern_key = 0;
    out_match_pos = -1;
    const int L = static_cast<int>(tokens_.size());
    const int lim = (limit_pos > 0 && limit_pos < L) ? limit_pos : L;
    const int need_n = std::max(kMaxN, min_match);
    if (L < need_n - 1 || max_draft <= 0 || min_cand <= 0 || !out_cands) return false;

    int32_t q5[kMaxN];
    for (int i = 0; i < kMaxN - 1; ++i) {
      q5[i] = tokens_[static_cast<size_t>(L - (kMaxN - 1) + i)];
    }
    q5[kMaxN - 1] = frontier_tok;

    const int t = kMaxN - kMinN;
    const uint64_t h64 = hash_ngram(q5, kMaxN);
    const uint32_t b = static_cast<uint32_t>(h64) & mask_;

    int best_p = -1;
    int best_mlen = need_n - 1;
    bool best_near = false;
    int steps = 0;
    for (int p = head_[t][b]; p >= need_n - 1 && steps < kMaxProbe;
         p = prev_[t][static_cast<size_t>(p)], ++steps) {
      if (p >= lim) continue;
      const int avail = (lim - 1) - p;
      if (avail < min_cand) continue;
      const int32_t* cand_pat = tokens_.data() + (p - kMaxN + 1);
      bool eq = true;
      for (int k = 0; k < kMaxN; ++k) {
        if (cand_pat[k] != q5[k]) {
          eq = false;
          break;
        }
      }
      if (!eq) continue;
      int mlen = kMaxN;
      const int max_ext = std::min(32, std::min(p + 1, L + 1));
      while (mlen < max_ext &&
             tokens_[static_cast<size_t>(p - mlen)] == tokens_[static_cast<size_t>(L - mlen)]) {
        ++mlen;
      }
      if (mlen < need_n) continue;
      const bool is_near = (prefer_near >= 0 && p >= prefer_near - 4 && p <= prefer_near + 64);
      if (mlen > best_mlen || (mlen == best_mlen && is_near && !best_near)) {
        best_mlen = mlen;
        best_p = p;
        best_near = is_near;
        if (mlen >= 24 && (prefer_near < 0 || is_near)) break;
      }
    }
    if (best_p < 0) return false;
    const int avail = (lim - 1) - best_p;
    const int n_cand = std::min(max_draft, avail);
    for (int k = 0; k < n_cand; ++k) {
      out_cands[k] = tokens_[static_cast<size_t>(best_p + 1 + k)];
    }
    out_n_cand = n_cand;
    out_match_len = best_mlen;
    out_pattern_key = h64 ^ (static_cast<uint64_t>(std::min(best_mlen, 63)) << 56);
    out_match_pos = best_p;
    return true;
  }

  // Hybrid copy-tail & local cursor-resume matching adapted from TensorFold patch 0010 (Apache-2.0).
  // Query suffix is the tail of `[tokens_, suffix[0..suf_len-1]]`, requiring >= `min_match` (default 8) contiguous tokens.
  bool find_match_tail(const int32_t* suffix, int suf_len, int min_cand, int max_cand,
                       int32_t* out_cands, int& out_n_cand, int& out_match_pos,
                       int min_match = 8, int limit_pos = -1) const noexcept {
    out_n_cand = 0;
    out_match_pos = -1;
    const int L = static_cast<int>(tokens_.size());
    const int lim = (limit_pos > 0 && limit_pos < L) ? limit_pos : L;
    const int need_n = std::max(kMaxN, min_match);
    if (!suffix || suf_len <= 0 || L + suf_len < need_n || max_cand <= 0 || min_cand <= 0 || !out_cands) {
      return false;
    }
    auto joined_at = [&](int vpos) -> int32_t {
      return (vpos < L) ? tokens_[static_cast<size_t>(vpos)] : suffix[vpos - L];
    };
    const int tot = L + suf_len;
    int32_t q5[kMaxN];
    for (int i = 0; i < kMaxN; ++i) q5[i] = joined_at(tot - kMaxN + i);

    const int t = kMaxN - kMinN;
    const uint64_t h64 = hash_ngram(q5, kMaxN);
    const uint32_t b = static_cast<uint32_t>(h64) & mask_;

    int best_p = -1;
    int best_mlen = need_n - 1;
    int steps = 0;
    for (int p = head_[t][b]; p >= need_n - 1 && steps < kMaxProbe;
         p = prev_[t][static_cast<size_t>(p)], ++steps) {
      if (p >= lim) continue;
      const int avail = (lim - 1) - p;
      if (avail < min_cand) continue;
      const int32_t* cand_pat = tokens_.data() + (p - kMaxN + 1);
      bool eq = true;
      for (int k = 0; k < kMaxN; ++k) {
        if (cand_pat[k] != q5[k]) {
          eq = false;
          break;
        }
      }
      if (!eq) continue;
      int mlen = kMaxN;
      const int max_ext = std::min(32, std::min(p + 1, tot));
      while (mlen < max_ext &&
             tokens_[static_cast<size_t>(p - mlen)] == joined_at(tot - 1 - mlen)) {
        ++mlen;
      }
      if (mlen > best_mlen) {
        best_mlen = mlen;
        best_p = p;
        if (mlen >= 24) break;
      }
    }
    if (best_p < 0) return false;
    const int avail = (lim - 1) - best_p;
    const int n_cand = std::min(max_cand, avail);
    for (int k = 0; k < n_cand; ++k) {
      out_cands[k] = tokens_[static_cast<size_t>(best_p + 1 + k)];
    }
    out_n_cand = n_cand;
    out_match_pos = best_p;
    return true;
  }

  // Local cursor prefix resume: when a copy streak just broke at a 1-token edit (e.g. rename),
  // check if `dfl[0..match_len-1]` already re-enters the source within `[broke_src .. broke_src + max_reach]`.
  // If so, return a full agreed whole-copy continuation starting at `q` (`match_pos = q - 1`).
  bool try_resume_prefix(int broke_src, int limit_pos, const int32_t* dfl, int n_dfl,
                         int min_cand, int max_cand, int32_t* out_cands, int& out_n_cand,
                         int& out_match_pos, int match_len = 3, int max_reach = 24) const noexcept {
    out_n_cand = 0;
    out_match_pos = -1;
    const int L = static_cast<int>(tokens_.size());
    const int lim = std::min(L, limit_pos);
    if (!dfl || n_dfl < match_len || broke_src < 0 || lim <= broke_src + min_cand ||
        max_cand < min_cand || min_cand < match_len || !out_cands) {
      return false;
    }
    const int q_beg = std::max(1, broke_src);
    const int q_end = std::min(broke_src + max_reach, lim - min_cand);
    for (int q = q_beg; q <= q_end; ++q) {
      bool eq = true;
      for (int k = 0; k < match_len; ++k) {
        if (tokens_[static_cast<size_t>(q + k)] != dfl[k]) {
          eq = false;
          break;
        }
      }
      if (!eq) continue;
      const int avail = lim - q;
      const int n_cand = std::min(max_cand, avail);
      for (int k = 0; k < n_cand; ++k) {
        out_cands[k] = tokens_[static_cast<size_t>(q + k)];
      }
      out_n_cand = n_cand;
      out_match_pos = q - 1;
      return true;
    }
    return false;
  }

  // Local cursor resume: scan `[broke_src .. min(broke_src + max_reach, limit_pos - 1)]` for an exact
  // `match_len`-token match (default 3) against the end of `[tokens_, suffix[0..suf_len-1]]` (O(reach), 0 extra hash tables).
  bool try_resume(int broke_src, int limit_pos, const int32_t* suffix, int suf_len,
                  int min_cand, int max_cand, int32_t* out_cands, int& out_n_cand,
                  int& out_match_pos, int match_len = 3, int max_reach = 48) const noexcept {
    out_n_cand = 0;
    out_match_pos = -1;
    const int L = static_cast<int>(tokens_.size());
    const int lim = std::min(L, limit_pos);
    if (!suffix || suf_len < match_len || broke_src < 0 || lim <= broke_src + min_cand ||
        max_cand <= 0 || min_cand <= 0 || !out_cands) {
      return false;
    }
    const int32_t* pat = suffix + (suf_len - match_len);
    const int p_beg = std::max(match_len - 1, broke_src);
    const int p_end = std::min(broke_src + max_reach, lim - 1 - min_cand);
    for (int p = p_beg; p <= p_end; ++p) {
      bool eq = true;
      for (int k = 0; k < match_len; ++k) {
        if (tokens_[static_cast<size_t>(p - match_len + 1 + k)] != pat[k]) {
          eq = false;
          break;
        }
      }
      if (!eq) continue;
      const int avail = (lim - 1) - p;
      const int n_cand = std::min(max_cand, avail);
      for (int k = 0; k < n_cand; ++k) {
        out_cands[k] = tokens_[static_cast<size_t>(p + 1 + k)];
      }
      out_n_cand = n_cand;
      out_match_pos = p;
      return true;
    }
    return false;
  }

 private:
  void ensure_capacity_for(size_t target_tokens) {
    uint32_t cur_cap = static_cast<uint32_t>(head_[kNumTables - 1].size());
    if (cur_cap == 0u) cur_cap = kInitBuckets;
    if (cur_cap >= kMaxBuckets || target_tokens * 2u <= cur_cap) return;
    uint32_t new_cap = cur_cap;
    while (new_cap < kMaxBuckets && target_tokens * 2u > new_cap) new_cap <<= 1;
    rehash(new_cap);
  }

  void rehash(uint32_t new_cap) {
    if (new_cap < kInitBuckets) new_cap = kInitBuckets;
    mask_ = new_cap - 1u;
    const int L = static_cast<int>(tokens_.size());
    const int t0 = active_min_n_ - kMinN;
    for (int t = 0; t < kNumTables; ++t) {
      if (t < t0) {
        head_[t].clear();
        prev_[t].clear();
        continue;
      }
      head_[t].assign(new_cap, -1);
      prev_[t].resize(static_cast<size_t>(L));
      const int n = kMinN + t;
      for (int idx = 0; idx < L; ++idx) {
        if (idx >= n - 1) {
          const uint32_t b = static_cast<uint32_t>(hash_ngram(tokens_.data() + (idx - n + 1), n)) & mask_;
          prev_[t][static_cast<size_t>(idx)] = head_[t][b];
          head_[t][b] = idx;
        } else {
          prev_[t][static_cast<size_t>(idx)] = -1;
        }
      }
    }
  }

  std::vector<int32_t> tokens_;
  std::array<std::vector<int32_t>, kNumTables> head_{};
  std::array<std::vector<int32_t>, kNumTables> prev_{};
  uint32_t mask_ = kInitBuckets - 1u;
  int active_min_n_ = kMinN;
};

class HybridSpecController {
 public:
  HybridSpecController() = default;

  void init_from_env() {
    enabled_ = true;
    if (const char* e = std::getenv("YSKN_Q4_HYBRID_LOOKUP")) {
      enabled_ = (std::atoi(e) != 0);
    }
    min_cand_ = 6;
    if (const char* m = std::getenv("YSKN_Q4_LOOKUP_MIN")) {
      const int v = std::atoi(m);
      if (v >= 1 && v <= 7) min_cand_ = v;
    }
    min_ngram_ = 5;
    if (const char* mn = std::getenv("YSKN_Q4_LOOKUP_MIN_N")) {
      const int v = std::atoi(mn);
      if (v >= PromptNgramLookup::kMinN && v <= PromptNgramLookup::kMaxN) min_ngram_ = v;
    }
#if defined(YSKN_HIP_RDNA4)
    min_hist_ = 300;
#else
    min_hist_ = 384;
#endif
    if (const char* mh = std::getenv("YSKN_Q4_LOOKUP_MIN_HIST")) {
      const int v = std::atoi(mh);
      if (v >= 0) min_hist_ = v;
    }
    debug_log_ = false;
    if (const char* d = std::getenv("YSKN_Q4_LOOKUP_DEBUG")) {
      debug_log_ = (std::atoi(d) != 0);
    }
    lookup_.set_active_min_n(min_ngram_);
  }

  void configure(bool enabled, int min_cand = 6, int min_ngram = 5, bool debug_log = false,
                 int min_hist = 384) {
    enabled_ = enabled;
    min_cand_ = std::max(1, std::min(7, min_cand));
    min_ngram_ = std::max(PromptNgramLookup::kMinN, std::min(PromptNgramLookup::kMaxN, min_ngram));
    debug_log_ = debug_log;
    min_hist_ = std::max(0, min_hist);
    lookup_.set_active_min_n(min_ngram_);
  }

  bool enabled() const noexcept { return enabled_; }
  // A controller with these settings and nothing else (no history, stats, guards): what reset() leaves.
  HybridSpecController fresh_like() const {
    HybridSpecController h;
    h.configure(enabled_, min_cand_, min_ngram_, debug_log_, min_hist_);
    return h;
  }
  int min_cand() const noexcept { return min_cand_; }
  int min_ngram() const noexcept { return min_ngram_; }
  int min_hist() const noexcept { return min_hist_; }
  bool debug_log() const noexcept { return debug_log_; }
  int history_size() const noexcept { return lookup_.size(); }
  const std::vector<int32_t>& history_tokens() const noexcept { return lookup_.tokens(); }
  const HybridLookupStats& stats() const noexcept { return stats_; }

  // ---- saved host state (part of the saved conversation state; little-endian, fixed layout) ----
  //   0 "YQ4H" | 4 enabled | 8 min_cand | 12 min_ngram | 16 min_hist | 20 active_min_n | 24 buckets (u32) |
  //   28 n_tokens (u32) | 32 global_cooldown | 36 consec_global_zero | 40 stats: 13 u64 + 3 f64 (struct order) |
  //   168 64 guards x (u64 key + u8 consec_zero) | 744 tokens (n_tokens x i32; n_tokens = pos if enabled, else 0)
  static constexpr size_t kOffEnabled = 4, kOffMinCand = 8, kOffMinNgram = 12, kOffMinHist = 16, kOffActiveMinN = 20,
                          kOffBuckets = 24, kOffTokens = 28, kOffCooldown = 32, kOffConsecZero = 36, kOffStats = 40,
                          kOffGuards = 168, kHostFixedBytes = 744;
  size_t host_state_bytes(int pos) const noexcept { return kHostFixedBytes + (enabled_ ? size_t(pos > 0 ? pos : 0) * 4 : 0); }
  uint64_t tables_digest() const noexcept { return lookup_.digest(); }

  // False (nothing written) when the buffer is short or the history is not the conversation of `pos` tokens.
  bool save_host_state(void* out, size_t cap, int pos) const {
    const size_t n_tok = enabled_ ? size_t(pos) : 0;
    if (pos < 0 || size_t(lookup_.size()) != n_tok || !out || cap < host_state_bytes(pos)) return false;
    uint8_t* b = static_cast<uint8_t*>(out);
    std::memcpy(b, "YQ4H", 4);
    const int32_t i32[] = {enabled_ ? 1 : 0, min_cand_, min_ngram_, min_hist_, lookup_.active_min_n(),
                           int32_t(lookup_.buckets()), int32_t(n_tok), global_cooldown_, consec_global_zero_};
    std::memcpy(b + kOffEnabled, i32, sizeof i32);
    const uint64_t u64[] = {stats_.total_rounds, stats_.lookup_queries, stats_.lookup_hits, stats_.lookup_suppressed,
                            stats_.lookup_n5_hits, stats_.lookup_n4_hits, stats_.lookup_n3_hits,
                            stats_.lookup_drafted_toks, stats_.lookup_accepted_toks, stats_.lookup_zero_acc,
                            stats_.dflash_rounds, stats_.dflash_drafted_toks, stats_.dflash_accepted_toks};
    static_assert(sizeof(u64) == 104, "stats counters");
    std::memcpy(b + kOffStats, u64, sizeof u64);
    const double f64[] = {stats_.accept_ema, stats_.dflash_acc_ema, stats_.hit_rate_ema};
    std::memcpy(b + kOffStats + 104, f64, sizeof f64);
    for (size_t g = 0; g < kGuardSlots; ++g) {
      std::memcpy(b + kOffGuards + g * 9, &guards_[g].key, 8);
      b[kOffGuards + g * 9 + 8] = guards_[g].consec_zero;
    }
    if (n_tok) std::memcpy(b + kHostFixedBytes, lookup_.tokens().data(), n_tok * 4);
    return true;
  }

  // Checks everything first; on false (*why says why) this controller is untouched.  The settings must equal this one's.
  bool load_host_state(const void* in, size_t n, int pos, std::string* why) {
    auto no = [&](const char* s) { if (why) *why = s; return false; };
    if (why) why->clear();
    const uint8_t* b = static_cast<const uint8_t*>(in);
    if (!b || n < kHostFixedBytes) return no("saved lookup state shorter than its header");
    if (std::memcmp(b, "YQ4H", 4) != 0) return no("not a saved lookup state");
    int32_t i32[9];
    std::memcpy(i32, b + kOffEnabled, sizeof i32);
    if (i32[0] != (enabled_ ? 1 : 0) || i32[1] != min_cand_ || i32[2] != min_ngram_ || i32[3] != min_hist_)
      return no("saved lookup state has other lookup settings");
    if (i32[4] != lookup_.active_min_n()) return no("bad saved lookup n-gram order");
    const uint32_t nb = uint32_t(i32[5]), n_tok = uint32_t(i32[6]);
    if (pos < 0 || n_tok != (enabled_ ? uint32_t(pos) : 0u)) return no("saved lookup history is not the conversation");
    if (n != kHostFixedBytes + size_t(n_tok) * 4) return no("saved lookup state has a wrong size");
    if (nb < PromptNgramLookup::kInitBuckets || nb > PromptNgramLookup::kMaxBuckets || (nb & (nb - 1u)) != 0 ||
        nb < PromptNgramLookup::min_buckets_for(n_tok))
      return no("bad saved lookup table size");
    if (i32[7] < 0 || i32[8] < 0) return no("bad saved lookup counters");
    PromptNgramLookup lk;
    lk.rebuild(reinterpret_cast<const int32_t*>(b + kHostFixedBytes), n_tok, nb, i32[4]);
    HybridLookupStats st;
    uint64_t u64[13];
    std::memcpy(u64, b + kOffStats, sizeof u64);
    uint64_t* dst[] = {&st.total_rounds, &st.lookup_queries, &st.lookup_hits, &st.lookup_suppressed, &st.lookup_n5_hits,
                       &st.lookup_n4_hits, &st.lookup_n3_hits, &st.lookup_drafted_toks, &st.lookup_accepted_toks,
                       &st.lookup_zero_acc, &st.dflash_rounds, &st.dflash_drafted_toks, &st.dflash_accepted_toks};
    for (int i = 0; i < 13; ++i) *dst[i] = u64[i];
    double f64[3];
    std::memcpy(f64, b + kOffStats + 104, sizeof f64);
    st.accept_ema = f64[0]; st.dflash_acc_ema = f64[1]; st.hit_rate_ema = f64[2];
    std::array<PatternGuard, kGuardSlots> gd{};
    for (size_t g = 0; g < kGuardSlots; ++g) {
      std::memcpy(&gd[g].key, b + kOffGuards + g * 9, 8);
      gd[g].consec_zero = b[kOffGuards + g * 9 + 8];
    }
    lookup_ = std::move(lk);
    stats_ = st;
    guards_ = gd;
    global_cooldown_ = i32[7];
    consec_global_zero_ = i32[8];
    clear_copy_cursor();
    return true;
  }

  void reset(bool keep_stats = false) {
    if (debug_log_ && !keep_stats && stats_.total_rounds > 0) {
      print_stats(stderr);
    }
    lookup_.reset();
    clear_guards();
    if (!keep_stats) {
      stats_ = HybridLookupStats{};
    }
  }

  void truncate(int new_pos) {
    lookup_.truncate(new_pos);
    clear_guards();
  }

  void append_token(int32_t tok) {
    if (!enabled_) return;
    lookup_.append_token(tok);
  }

  void append_tokens(const int32_t* ids, int count) {
    if (!enabled_) return;
    lookup_.append_tokens(ids, count);
  }

  bool try_propose(int32_t frontier_tok, int max_draft, int32_t* out_cands, HybridProposal& prop) {
    prop = HybridProposal{};
    stats_.total_rounds++;
    if (!enabled_) return false;
    if (lookup_.size() < min_hist_) return false;

    // Adaptive DFlash2-competition threshold: when DFlash2 is already achieving high tau (>= 6.0),
    // never bypass DFlash2 unless lookup provides a full `max_draft` (7-token) continuation!
    int eff_min_cand = min_cand_;
    if (stats_.dflash_rounds >= 2 && stats_.dflash_acc_ema >= 5.0) {
      eff_min_cand = std::max(eff_min_cand, std::min(7, max_draft));
    }
    if (max_draft < eff_min_cand) return false;

    if (global_cooldown_ > 0) {
      --global_cooldown_;
      stats_.lookup_suppressed++;
      return false;
    }
    stats_.lookup_queries++;
    int n_cand = 0, match_n = 0, match_pos = -1;
    uint64_t pkey = 0;
    if (!lookup_.find_match(frontier_tok, eff_min_cand, max_draft, out_cands,
                            n_cand, match_n, pkey, match_pos, min_ngram_)) {
      return false;
    }
    const PatternGuard& g = guards_[pkey & (kGuardSlots - 1u)];
    if (g.key == pkey && g.consec_zero >= 2) {
      stats_.lookup_suppressed++;
      return false;
    }
    prop.used_lookup = true;
    prop.n_cand = n_cand;
    prop.match_n = match_n;
    prop.match_pos = match_pos;
    prop.pattern_key = pkey;
    stats_.lookup_hits++;
    if (match_n == 5) stats_.lookup_n5_hits++;
    else if (match_n == 4) stats_.lookup_n4_hits++;
    else if (match_n == 3) stats_.lookup_n3_hits++;
    return true;
  }

  void observe_lookup_result(const HybridProposal& prop, int n_drafted, int n_accepted) {
    const int d = std::max(0, n_drafted);
    const int a = std::max(0, n_accepted);
    stats_.lookup_drafted_toks += static_cast<uint64_t>(d);
    stats_.lookup_accepted_toks += static_cast<uint64_t>(a);
    stats_.accept_ema = 0.75 * stats_.accept_ema + 0.25 * static_cast<double>(a);
    stats_.hit_rate_ema = 0.75 * stats_.hit_rate_ema + 0.25 * (a > 0 ? 1.0 : 0.0);

    PatternGuard& g = guards_[prop.pattern_key & (kGuardSlots - 1u)];
    if (a == 0) {
      stats_.lookup_zero_acc++;
      if (g.key == prop.pattern_key) {
        g.consec_zero = (g.consec_zero < 255) ? static_cast<uint8_t>(g.consec_zero + 1) : 255;
      } else {
        g.key = prop.pattern_key;
        g.consec_zero = 1;
      }
      ++consec_global_zero_;
      if ((stats_.dflash_rounds >= 2 && stats_.dflash_acc_ema >= 3.0) || consec_global_zero_ >= 2) {
        global_cooldown_ = 4;
      }
    } else if (a <= 1 && stats_.dflash_rounds >= 2 && stats_.dflash_acc_ema >= 4.0) {
      // Editing / non-verbatim divergence while DFlash2 is strong: defer briefly to DFlash2.
      if (g.key == prop.pattern_key) g.consec_zero = 0;
      consec_global_zero_ = 0;
      global_cooldown_ = 3;
    } else {
      if (g.key == prop.pattern_key) g.consec_zero = 0;
      consec_global_zero_ = 0;
      if (stats_.lookup_hits >= 3 && stats_.dflash_rounds >= 2 &&
          stats_.accept_ema + 1.0 < stats_.dflash_acc_ema && a < std::min(5, d)) {
        global_cooldown_ = 4;
      } else {
        global_cooldown_ = 0;
      }
    }
  }

  void observe_dflash_result(int n_drafted, int n_accepted) {
    const int d = std::max(0, n_drafted);
    const int a = std::max(0, n_accepted);
    stats_.dflash_rounds++;
    stats_.dflash_drafted_toks += static_cast<uint64_t>(d);
    stats_.dflash_accepted_toks += static_cast<uint64_t>(a);
    stats_.dflash_acc_ema = 0.75 * stats_.dflash_acc_ema + 0.25 * static_cast<double>(a);
  }

#if defined(YSKN_HIP_RDNA4)
  // TensorFold patch 0010 hybrid copy/DFlash2 helpers (Apache-2.0):
  //   1) Active verbatim streak -> bypass DFlash2 with up to 15 copied drafts (M=16).
  //   2) DFlash2-first -> copy_agree=1 upgrades to up to 15 whole-copy drafts only when copy[0] == dflash[0].
  //   3) Otherwise try_resume(3, reach=48) or 5-gram copy_tail appends 3..8 copied tokens onto dflash[0..6] -> M=16.
  bool in_copy_streak() const noexcept { return copy_streak_; }
  int copy_cursor_src() const noexcept { return copy_cursor_src_; }

  bool try_streak_copy(int32_t frontier_tok, int min_cand, int max_draft,
                       int32_t* out_cands, HybridProposal& prop) {
    prop = HybridProposal{};
    if (!enabled_ || !copy_streak_ || max_draft < min_cand || lookup_.size() < min_hist_) return false;
    const auto& toks = lookup_.tokens();
    const int lim = std::min(static_cast<int>(toks.size()), copy_cursor_dest_);
    if (copy_cursor_src_ >= 0 && copy_cursor_src_ < lim && toks[static_cast<size_t>(copy_cursor_src_)] == frontier_tok) {
      const int avail = (lim - 1) - copy_cursor_src_;
      if (avail >= min_cand) {
        const int n_cand = std::min(max_draft, avail);
        for (int k = 0; k < n_cand; ++k) {
          out_cands[k] = toks[static_cast<size_t>(copy_cursor_src_ + 1 + k)];
        }
        stats_.total_rounds++;
        stats_.lookup_queries++;
        stats_.lookup_hits++;
        stats_.lookup_n5_hits++;
        prop.used_lookup = true;
        prop.n_cand = n_cand;
        prop.match_n = 5;
        prop.match_pos = copy_cursor_src_;
        prop.pattern_key = 0;
        return true;
      }
    }
    // Bonus token diverged (e.g. hit an edit): leave copy_cursor_src_ intact so DFlash2 + try_resume_prefix bridges it
    copy_streak_ = false;
    return false;
  }

  bool peek_whole_copy(int32_t frontier_tok, int min_cand, int max_draft,
                       int32_t* out_cands, HybridProposal& prop) const noexcept {
    prop = HybridProposal{};
    if (!enabled_ || max_draft < min_cand || lookup_.size() < min_hist_) return false;
    int n_cand = 0, match_len = 0, match_pos = -1;
    uint64_t pkey = 0;
    const int lim = (copy_cursor_src_ >= 0 && copy_cursor_dest_ > 0) ? copy_cursor_dest_ : -1;
    if (!lookup_.find_match_longest(frontier_tok, /*min_match=*/8, min_cand, max_draft, out_cands,
                                    n_cand, match_len, pkey, match_pos, lim, copy_cursor_src_)) {
      return false;
    }
    prop.used_lookup = true;
    prop.n_cand = n_cand;
    prop.match_n = 5;
    prop.match_pos = match_pos;
    prop.pattern_key = pkey;
    return true;
  }

  bool try_resume_whole_copy(const int32_t* dflash_toks, int n_dfl, int min_cand, int max_draft,
                             int32_t* out_cands, HybridProposal& prop) noexcept {
    prop = HybridProposal{};
    if (!enabled_ || copy_cursor_src_ < 0 || !dflash_toks || n_dfl < 3 || max_draft < min_cand) return false;
    int n_cand = 0, match_pos = -1;
    if (!lookup_.try_resume_prefix(copy_cursor_src_, copy_cursor_dest_, dflash_toks, n_dfl,
                                   min_cand, max_draft, out_cands, n_cand, match_pos, 3, 24)) {
      return false;
    }
    prop.used_lookup = true;
    prop.n_cand = n_cand;
    prop.match_n = 5;
    prop.match_pos = match_pos;
    prop.pattern_key = 0;
    record_whole_copy_hit(prop);
    return true;
  }

  void record_whole_copy_hit(const HybridProposal& prop) noexcept {
    stats_.total_rounds++;
    stats_.lookup_queries++;
    stats_.lookup_hits++;
    if (prop.match_n == 5) stats_.lookup_n5_hits++;
  }

  bool try_whole_copy_agree(int32_t frontier_tok, int32_t dflash0, int min_cand, int max_draft,
                            int32_t* out_cands, HybridProposal& prop) {
    if (!peek_whole_copy(frontier_tok, min_cand, max_draft, out_cands, prop)) return false;
    if (out_cands[0] != dflash0) { prop = HybridProposal{}; return false; }
    record_whole_copy_hit(prop);
    return true;
  }

  bool try_copy_tail_or_resume(int32_t frontier_tok, const int32_t* dflash_toks, int n_dfl,
                               int min_tail, int max_tail, int32_t* out_tail,
                               int& out_n_tail, int& out_match_pos, bool& out_resumed) {
    out_n_tail = 0;
    out_match_pos = -1;
    out_resumed = false;
    if (!enabled_ || !dflash_toks || n_dfl <= 0 || max_tail < min_tail || lookup_.size() < min_hist_) {
      return false;
    }
    int32_t suf[8];
    suf[0] = frontier_tok;
    const int use_dfl = std::min(7, n_dfl);
    for (int i = 0; i < use_dfl; ++i) suf[1 + i] = dflash_toks[i];
    if (copy_cursor_src_ >= 0 &&
        lookup_.try_resume(copy_cursor_src_, copy_cursor_dest_, suf, 1 + use_dfl,
                           min_tail, max_tail, out_tail, out_n_tail, out_match_pos, 3, 48)) {
      out_resumed = true;
      return true;
    }
    return lookup_.find_match_tail(suf, 1 + use_dfl, min_tail, max_tail,
                                   out_tail, out_n_tail, out_match_pos, /*min_match=*/8,
                                   (copy_cursor_src_ >= 0 && copy_cursor_dest_ > 0) ? copy_cursor_dest_ : -1);
  }

  // mode: 0=plain_dflash, 1=whole_copy (streak or agree), 2=copy_tail_or_resume (prefix=7 dflash)
  void observe_hybrid_round(int mode, int match_pos, bool was_resumed,
                            int n_dfl_prefix, int n_drafted, int n_accepted, bool hit_stop) {
    const int L_before = lookup_.size();
    if (mode == 1) {
      stats_.lookup_drafted_toks += static_cast<uint64_t>(std::max(0, n_drafted));
      stats_.lookup_accepted_toks += static_cast<uint64_t>(std::max(0, n_accepted));
      stats_.accept_ema = 0.75 * stats_.accept_ema + 0.25 * static_cast<double>(std::max(0, n_accepted));
      if (copy_cursor_src_ < 0 || match_pos < copy_cursor_src_ - 4 || match_pos > copy_cursor_src_ + 64) {
        copy_cursor_dest_ = L_before;
      }
      if (n_accepted == n_drafted && !hit_stop && n_drafted >= 6) {
        copy_cursor_src_ = match_pos + n_accepted + 1;
        copy_streak_ = true;
        cursor_misses_ = 0;
      } else if (n_accepted > 0) {
        copy_cursor_src_ = match_pos + n_accepted + 1;
        copy_streak_ = false;
        cursor_misses_ = 0;
      } else {
        copy_streak_ = false;
        copy_cursor_src_ = -1;
        cursor_misses_ = 0;
      }
    } else if (mode == 2) {
      stats_.total_rounds++;
      observe_dflash_result(n_drafted, n_accepted);
      if (!was_resumed || copy_cursor_dest_ <= 0) {
        copy_cursor_dest_ = L_before;
      }
      const int n_tail_drafted = std::max(0, n_drafted - n_dfl_prefix);
      const int n_tail_acc = std::max(0, n_accepted - n_dfl_prefix);
      if (n_accepted == n_drafted && !hit_stop && n_tail_drafted >= 2) {
        copy_cursor_src_ = match_pos + n_tail_acc + 1;
        copy_streak_ = true;
        cursor_misses_ = 0;
      } else if (n_accepted >= n_dfl_prefix) {
        copy_cursor_src_ = match_pos + n_tail_acc + 1;
        copy_streak_ = false;
        cursor_misses_ = 0;
      } else {
        copy_streak_ = false;
        if (copy_cursor_src_ >= 0 && ++cursor_misses_ >= 3) {
          copy_cursor_src_ = -1;
          cursor_misses_ = 0;
        }
      }
    } else {
      stats_.total_rounds++;
      observe_dflash_result(n_drafted, n_accepted);
      copy_streak_ = false;
      if (copy_cursor_src_ >= 0 && ++cursor_misses_ >= 3) {
        copy_cursor_src_ = -1;
        cursor_misses_ = 0;
      }
    }
  }
#endif

  void print_stats(FILE* fp = stdout) const {
    const double hit_pct = (stats_.total_rounds > 0)
                               ? (100.0 * double(stats_.lookup_hits) / double(stats_.total_rounds))
                               : 0.0;
    const double lkp_acc_pct = (stats_.lookup_drafted_toks > 0)
                                   ? (100.0 * double(stats_.lookup_accepted_toks) / double(stats_.lookup_drafted_toks))
                                   : 0.0;
    const double dfl_acc_pct = (stats_.dflash_drafted_toks > 0)
                                   ? (100.0 * double(stats_.dflash_accepted_toks) / double(stats_.dflash_drafted_toks))
                                   : 0.0;
    std::fprintf(fp,
                 "[HybridLookup] enabled=%d min_n=%d min=%d min_hist=%d hist=%d | rounds=%llu | lookup_hits=%llu (%.1f%%: n5=%llu n4=%llu n3=%llu, suppressed=%llu, zero_acc=%llu) | "
                 "lookup_acc=%llu/%llu (%.1f%%, ema=%.2f) | dflash_rnds=%llu acc=%llu/%llu (%.1f%%, ema=%.2f)\n",
                 enabled_ ? 1 : 0, min_ngram_, min_cand_, min_hist_, lookup_.size(),
                 static_cast<unsigned long long>(stats_.total_rounds),
                 static_cast<unsigned long long>(stats_.lookup_hits), hit_pct,
                 static_cast<unsigned long long>(stats_.lookup_n5_hits),
                 static_cast<unsigned long long>(stats_.lookup_n4_hits),
                 static_cast<unsigned long long>(stats_.lookup_n3_hits),
                 static_cast<unsigned long long>(stats_.lookup_suppressed),
                 static_cast<unsigned long long>(stats_.lookup_zero_acc),
                 static_cast<unsigned long long>(stats_.lookup_accepted_toks),
                 static_cast<unsigned long long>(stats_.lookup_drafted_toks), lkp_acc_pct, stats_.accept_ema,
                 static_cast<unsigned long long>(stats_.dflash_rounds),
                 static_cast<unsigned long long>(stats_.dflash_accepted_toks),
                 static_cast<unsigned long long>(stats_.dflash_drafted_toks), dfl_acc_pct, stats_.dflash_acc_ema);
    std::fflush(fp);
  }

 private:
  static constexpr size_t kGuardSlots = 64u;
  struct PatternGuard {
    uint64_t key = 0;
    uint8_t consec_zero = 0;
  };

  void clear_copy_cursor() {
    copy_cursor_src_ = -1;
    copy_cursor_dest_ = 0;
    copy_streak_ = false;
    cursor_misses_ = 0;
  }

  void clear_guards() {
    for (auto& g : guards_) g = PatternGuard{};
    consec_global_zero_ = 0;
    global_cooldown_ = 0;
    clear_copy_cursor();
  }

  PromptNgramLookup lookup_{};
  HybridLookupStats stats_{};
  std::array<PatternGuard, kGuardSlots> guards_{};
  bool enabled_ = true;
  int min_cand_ = 6;
  int min_ngram_ = 5;
#if defined(YSKN_HIP_RDNA4)
  int min_hist_ = 64;
#else
  int min_hist_ = 384;
#endif
  bool debug_log_ = false;
  int consec_global_zero_ = 0;
  int global_cooldown_ = 0;
  int copy_cursor_src_ = -1;
  int copy_cursor_dest_ = 0;
  bool copy_streak_ = false;
  int cursor_misses_ = 0;
};

// ============================================================================
// Exact Lossless Target-Distribution Sampler + Speculative Rejection Sampler
//   - Matches `qwen4_runner.py::sample_logits` mathematically:
//       temperature -> top_k -> softmax -> min_p -> top_p (double precision).
//   - Implements Leviathan et al. (2023) Theorem 1 for deterministic drafts:
//       accept draft d with probability p(d);
//       on reject (u >= p(d)), sample from residual p'(x) \propto 1[x != d] p(x).
//   - Pure host C++ (zero SM-specific PTX -> 100% V100 / AMD HIP / CPU-testable).
// ============================================================================
struct Q4SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int32_t top_k = 0;
  float min_p = 0.0f;
  uint64_t seed = 0;

  bool stochastic() const noexcept {
    return temperature > 0.0f && std::isfinite(temperature);
  }
};

struct Q4SplitMix64Rng {
  uint64_t state = 0x9E3779B97F4A7C15ULL;

  explicit Q4SplitMix64Rng(uint64_t seed = 0) noexcept { reseed(seed); }

  void reseed(uint64_t seed) noexcept {
    state = seed ^ 0x9E3779B97F4A7C15ULL;
    (void)next_u64();
  }

  uint64_t next_u64() noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  // Uniform double in [0, 1) with full 53-bit IEEE-754 mantissa resolution.
  double next_u01() noexcept {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }
};

struct Q4TokenProb {
  int32_t id = 0;
  double prob = 0.0;
};

struct Q4SpecAcceptResult {
  int32_t token = 0;
  bool accepted = false;
};

// Build exact normalized target probability distribution p(.) from FP32 logits[0..V-1]
// applying (temperature, top_k, softmax, min_p, top_p) in the exact same order as M=1 sampling.
inline void q4_build_target_distribution(const float* logits, int V,
                                         const Q4SamplingParams& cfg,
                                         std::vector<Q4TokenProb>& out_dist) {
  out_dist.clear();
  if (!logits || V <= 0) return;

  double max_fin = 0.0;
  double min_fin = 0.0;
  int n_fin = 0;
  int32_t best_id = 0;
  for (int i = 0; i < V; ++i) {
    const float v = logits[i];
    if (std::isfinite(v)) {
      const double dv = static_cast<double>(v);
      if (n_fin == 0 || dv > max_fin) {
        max_fin = dv;
        best_id = static_cast<int32_t>(i);
      }
      if (n_fin == 0 || dv < min_fin) {
        min_fin = dv;
      }
      ++n_fin;
    }
  }

  if (!cfg.stochastic()) {
    out_dist.push_back(Q4TokenProb{best_id, 1.0});
    return;
  }

  const double temp = static_cast<double>(cfg.temperature);
  const bool all_fin = (n_fin == V);
  const bool none_fin = (n_fin == 0);
  const double floor_val = (n_fin > 0) ? (min_fin - 1e6) : 0.0;
  const double max_score = none_fin ? 0.0 : max_fin;
  const double min_p = (std::isfinite(cfg.min_p) && cfg.min_p > 0.0f) ? static_cast<double>(cfg.min_p) : 0.0;
  const double top_p =
      (std::isfinite(cfg.top_p) && cfg.top_p > 0.0f && cfg.top_p < 1.0f) ? static_cast<double>(cfg.top_p) : 1.0;
  const int top_k = cfg.top_k;

  auto score_at = [&](int i) noexcept -> double {
    if (all_fin) return static_cast<double>(logits[i]);
    if (none_fin) return 0.0;
    const float v = logits[i];
    return std::isfinite(v) ? static_cast<double>(v) : floor_val;
  };

  bool min_p_applied = false;

  if (top_k > 0 && top_k < V) {
    struct Cand {
      int32_t id;
      double s;
    };
    // Returns true when `a` is strictly BETTER than `b` (higher score, tie -> lower id).
    // With std::make_heap, the WORST element sits at front (`heap[0]`).
    auto is_better = [](const Cand& a, const Cand& b) noexcept {
      return (a.s > b.s) || (a.s == b.s && a.id < b.id);
    };

    std::vector<Cand> cands;
    if (all_fin) {
      if (top_k <= 512) {
        cands.resize(static_cast<size_t>(top_k));
        for (int i = 0; i < top_k; ++i) {
          cands[static_cast<size_t>(i)] = Cand{static_cast<int32_t>(i), score_at(i)};
        }
        std::make_heap(cands.begin(), cands.end(), is_better);
        for (int i = top_k; i < V; ++i) {
          const double si = score_at(i);
          // Since i > cands[0].id always holds, a tie (si == cands[0].s) never beats cands[0].
          if (si > cands[0].s) {
            cands[0] = Cand{static_cast<int32_t>(i), si};
            int idx = 0;
            while (true) {
              const int left = 2 * idx + 1;
              if (left >= top_k) break;
              const int right = left + 1;
              const int worst_child =
                  (right < top_k && is_better(cands[static_cast<size_t>(left)], cands[static_cast<size_t>(right)]))
                      ? right
                      : left;
              if (!is_better(cands[static_cast<size_t>(idx)], cands[static_cast<size_t>(worst_child)])) break;
              std::swap(cands[static_cast<size_t>(idx)], cands[static_cast<size_t>(worst_child)]);
              idx = worst_child;
            }
          }
        }
      } else {
        cands.resize(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) {
          cands[static_cast<size_t>(i)] = Cand{static_cast<int32_t>(i), score_at(i)};
        }
        std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(), is_better);
        cands.resize(static_cast<size_t>(top_k));
      }
    } else if (none_fin) {
      out_dist.assign(1, Q4TokenProb{0, 1.0});
      return;
    } else {
      cands.reserve(static_cast<size_t>(top_k <= 512 ? top_k : V));
      for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        const double si = static_cast<double>(v);
        if (top_k > 512 || static_cast<int>(cands.size()) < top_k) {
          cands.push_back(Cand{static_cast<int32_t>(i), si});
          if (top_k <= 512 && static_cast<int>(cands.size()) == top_k) {
            std::make_heap(cands.begin(), cands.end(), is_better);
          }
        } else if (si > cands[0].s) {
          cands[0] = Cand{static_cast<int32_t>(i), si};
          int idx = 0;
          while (true) {
            const int left = 2 * idx + 1;
            if (left >= top_k) break;
            const int right = left + 1;
            const int worst_child =
                (right < top_k && is_better(cands[static_cast<size_t>(left)], cands[static_cast<size_t>(right)]))
                    ? right
                    : left;
            if (!is_better(cands[static_cast<size_t>(idx)], cands[static_cast<size_t>(worst_child)])) break;
            std::swap(cands[static_cast<size_t>(idx)], cands[static_cast<size_t>(worst_child)]);
            idx = worst_child;
          }
        }
      }
      if (top_k > 512 && static_cast<int>(cands.size()) > top_k) {
        std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(), is_better);
        cands.resize(static_cast<size_t>(top_k));
      }
      if (cands.empty()) {
        out_dist.assign(1, Q4TokenProb{best_id, 1.0});
        return;
      }
    }

    double max_c = cands[0].s;
    for (const auto& c : cands) {
      if (c.s > max_c) max_c = c.s;
    }
    out_dist.reserve(cands.size());
    double w_sum = 0.0;
    for (const auto& c : cands) {
      const double ds = (c.s - max_c) / temp;
      const double w = (ds >= -745.0) ? std::exp(ds) : 0.0;
      out_dist.push_back(Q4TokenProb{c.id, w});
      w_sum += w;
    }
    if (!std::isfinite(w_sum) || w_sum <= 0.0) {
      out_dist.assign(1, Q4TokenProb{best_id, 1.0});
      return;
    }
    const double inv_sum = 1.0 / w_sum;
    for (auto& tp : out_dist) tp.prob *= inv_sum;
  } else if (min_p > 0.0 && min_p <= 1.0) {
    // Full-vocab softmax followed by min_p:
    //   p(i) >= min_p * max_j p(j)  <=>  exp((s_i - max_s) / T) >= min_p
    // Normalization constant Z cancels out exactly!
    const double log_mp = std::log(min_p) - 1e-12;
    double w_sum = 0.0;
    for (int i = 0; i < V; ++i) {
      if (!all_fin && !none_fin && !std::isfinite(logits[i])) continue;
      const double ds = (score_at(i) - max_score) / temp;
      if (ds < log_mp) continue;
      const double w = std::exp(ds);
      if (w >= min_p) {
        out_dist.push_back(Q4TokenProb{static_cast<int32_t>(i), w});
        w_sum += w;
      }
    }
    if (out_dist.empty() || !std::isfinite(w_sum) || w_sum <= 0.0) {
      out_dist.assign(1, Q4TokenProb{best_id, 1.0});
      return;
    }
    const double inv_sum = 1.0 / w_sum;
    for (auto& tp : out_dist) tp.prob *= inv_sum;
    min_p_applied = true;
  } else {
    // Full-vocab softmax (no top_k, and min_p == 0 or min_p > 1 no-op).
    double w_sum = 0.0;
    double hi_sum = 0.0;
    const bool use_top_p_fast = (top_p < 1.0);
    constexpr double kHiLogCut = -16.0;
    for (int i = 0; i < V; ++i) {
      if (!all_fin && !none_fin && !std::isfinite(logits[i])) continue;
      const double ds = (score_at(i) - max_score) / temp;
      if (ds < -745.0) continue;
      const double w = std::exp(ds);
      w_sum += w;
      if (use_top_p_fast && ds >= kHiLogCut) {
        out_dist.push_back(Q4TokenProb{static_cast<int32_t>(i), w});
        hi_sum += w;
      }
    }
    if (!std::isfinite(w_sum) || w_sum <= 0.0) {
      out_dist.assign(1, Q4TokenProb{best_id, 1.0});
      return;
    }
    const double inv_sum = 1.0 / w_sum;
    if (use_top_p_fast && !out_dist.empty() && hi_sum * inv_sum >= top_p + 1e-12) {
      // Exact two-stage top_p pruning: every element outside `out_dist` has strictly smaller weight
      // than every element inside `out_dist`, and the inside mass already exceeds `top_p`.
      for (auto& tp : out_dist) tp.prob *= inv_sum;
    } else {
      out_dist.clear();
      out_dist.reserve(static_cast<size_t>(V));
      for (int i = 0; i < V; ++i) {
        if (!all_fin && !none_fin && !std::isfinite(logits[i])) continue;
        const double ds = (score_at(i) - max_score) / temp;
        if (ds < -745.0) continue;
        const double w = std::exp(ds);
        if (w > 0.0) {
          out_dist.push_back(Q4TokenProb{static_cast<int32_t>(i), w * inv_sum});
        }
      }
      if (out_dist.empty()) {
        out_dist.assign(1, Q4TokenProb{best_id, 1.0});
        return;
      }
    }
    min_p_applied = true;
  }

  // Apply min_p when top_k was active (matches sample_logits order: top_k -> softmax -> min_p -> top_p).
  if (!min_p_applied && min_p > 0.0 && min_p <= 1.0 && !out_dist.empty()) {
    double max_p = 0.0;
    for (const auto& tp : out_dist) {
      if (tp.prob > max_p) max_p = tp.prob;
    }
    const double thresh = min_p * max_p;
    size_t write = 0;
    double kept_sum = 0.0;
    for (size_t i = 0; i < out_dist.size(); ++i) {
      if (out_dist[i].prob >= thresh) {
        out_dist[write++] = out_dist[i];
        kept_sum += out_dist[i].prob;
      }
    }
    if (write > 0 && kept_sum > 0.0 && std::isfinite(kept_sum)) {
      out_dist.resize(write);
      const double inv_sum = 1.0 / kept_sum;
      for (auto& tp : out_dist) tp.prob *= inv_sum;
    }
  }

  // Apply top_p nucleus truncation (stable tie-break by ascending token ID).
  if (top_p < 1.0 && out_dist.size() > 1) {
    std::sort(out_dist.begin(), out_dist.end(), [](const Q4TokenProb& a, const Q4TokenProb& b) noexcept {
      return (a.prob > b.prob) || (a.prob == b.prob && a.id < b.id);
    });
    double csum = 0.0;
    size_t cutoff = out_dist.size();
    for (size_t i = 0; i < out_dist.size(); ++i) {
      csum += out_dist[i].prob;
      if (csum >= top_p) {
        cutoff = i + 1;
        break;
      }
    }
    if (cutoff < 1) cutoff = 1;
    out_dist.resize(cutoff);
    double kept_sum = 0.0;
    for (const auto& tp : out_dist) kept_sum += tp.prob;
    if (kept_sum > 0.0 && std::isfinite(kept_sum)) {
      const double inv_sum = 1.0 / kept_sum;
      for (auto& tp : out_dist) tp.prob *= inv_sum;
    }
  }
}

inline int32_t q4_sample_from_dist(const std::vector<Q4TokenProb>& dist,
                                   Q4SplitMix64Rng& rng) noexcept {
  if (dist.empty()) return 0;
  if (dist.size() == 1) return dist[0].id;
  const double u = rng.next_u01();
  double csum = 0.0;
  for (size_t i = 0; i < dist.size(); ++i) {
    csum += dist[i].prob;
    if (u < csum) return dist[i].id;
  }
  return dist.back().id;
}

inline int32_t q4_sample_from_logits(const float* logits, int V,
                                     const Q4SamplingParams& cfg,
                                     Q4SplitMix64Rng& rng,
                                     std::vector<Q4TokenProb>& scratch_dist) {
  q4_build_target_distribution(logits, V, cfg, scratch_dist);
  return q4_sample_from_dist(scratch_dist, rng);
}

// Exact lossless speculative sampling step for deterministic draft `draft_tok`
// (Leviathan et al. 2023 Theorem 1). Marginal distribution equals p(.) exactly.
inline Q4SpecAcceptResult q4_speculative_verify_slot(
    const float* logits, int V, int32_t draft_tok,
    const Q4SamplingParams& cfg, Q4SplitMix64Rng& rng,
    std::vector<Q4TokenProb>& scratch_dist) {
  q4_build_target_distribution(logits, V, cfg, scratch_dist);
  if (scratch_dist.empty()) return Q4SpecAcceptResult{0, false};

  double p_draft = 0.0;
  double rem_sum = 0.0;
  int32_t last_other = -1;
  for (const auto& tp : scratch_dist) {
    if (tp.id == draft_tok) {
      p_draft += tp.prob;
    } else if (tp.prob > 0.0) {
      rem_sum += tp.prob;
      last_other = tp.id;
    }
  }

  // Deterministic accept when draft carries 100% of probability mass (no residual support).
  if (rem_sum <= 0.0 && p_draft > 0.0) {
    return Q4SpecAcceptResult{draft_tok, true};
  }

  const double u = rng.next_u01();
  if (u < p_draft) {
    return Q4SpecAcceptResult{draft_tok, true};
  }

  // Reject: sample from residual p'(x) \propto 1[x != draft_tok] * p(x).
  const double target = rng.next_u01() * rem_sum;
  double csum = 0.0;
  for (const auto& tp : scratch_dist) {
    if (tp.id == draft_tok || tp.prob <= 0.0) continue;
    csum += tp.prob;
    if (target < csum) {
      return Q4SpecAcceptResult{tp.id, false};
    }
  }
  return Q4SpecAcceptResult{(last_other >= 0) ? last_other : scratch_dist.back().id, false};
}

// The host section of a v2 blob that passed q4_state_check (header `hd`) into *out, a controller with the settings of
// `live`.  `live` is never touched; on false *why says why and *out is unspecified.
inline bool q4_state_take_host(const HybridSpecController& live, const void* blob, uint64_t n, const Q4StateHeader& hd,
                               HybridSpecController* out, std::string* why) {
  if (!blob || !out || hd.total_bytes != n || hd.host_bytes > n) {
    if (why) *why = "bad saved state host section";
    return false;
  }
  HybridSpecController h = live.fresh_like();
  std::string w;
  if (!h.load_host_state(static_cast<const uint8_t*>(blob) + q4_state_host_offset(hd), hd.host_bytes, hd.pos, &w)) {
    if (why) *why = w;
    return false;
  }
  *out = std::move(h);
  if (why) why->clear();
  return true;
}

// state_restore refuses the blob (damaged, another load, other settings): nothing of the live state was written.
struct Q4StateRefused : std::runtime_error { using std::runtime_error::runtime_error; };
// save / restore asked where it cannot run (position 0, multimodal state, buffer too small).
struct Q4StateBadCall : std::runtime_error { using std::runtime_error::runtime_error; };

}  // namespace yskn_q4

#ifndef YSKN_Q4_HYBRID_LOOKUP_ONLY

#include "../core/cancel_token.hpp"
#include "q4_format.hpp"
#include "q4_kernels.cuh"
#include "q4_dense_turbo.cuh"
#include "q4_moe_turbo.cuh"
#include "q4_moe_lnord.cuh"
#include "q4_lnord_dense.cuh"
#include "q4_dflash2.hpp"
#include "q4_steer.hpp"
#include "q4_vision.hpp"
#include "q4_loop.hpp"
#include "q4_state_blob.hpp"
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
#include "q4_kv_vmm.hpp"
#endif
#include <atomic>
#include <cuda_runtime.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace yskn_q4 {

// Compile-time backend / virtual-silicon simulation predicates.
constexpr bool q4_is_hip_build() noexcept {
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
  return true;
#else
  return false;
#endif
}

constexpr bool q4_is_amd_sim_build() noexcept {
#if defined(YSKN_FORCE_AMD_SIM_PATH)
  return true;
#else
  return false;
#endif
}

constexpr bool q4_is_sm70_sim_build() noexcept {
#if defined(YSKN_FORCE_SM70_PATH)
  return true;
#else
  return false;
#endif
}

constexpr size_t kQ4AmdLdsLimitBytes   = 65536u;  // 64 KiB AMD RDNA LDS hard cap
constexpr size_t kQ4Sm70SmemLimitBytes = 98304u;  // 96 KiB NVIDIA Volta V100 SMEM hard cap

// Runtime dynamic shared-memory guard (100% catches >64 KiB LDS violations on HIP & AMD-SIM,
// and >96 KiB SMEM violations on V100 / SM70-SIM).
inline bool q4_validate_dynamic_smem(size_t smem_bytes, size_t max_allowed_bytes,
                                     const char* site, bool fatal_throw = true) {
  if (smem_bytes <= max_allowed_bytes) return true;
  const char* reason = (max_allowed_bytes <= kQ4AmdLdsLimitBytes)
                           ? "AMD RDNA 64 KiB LDS limit (65536 B)"
                           : "Volta V100 96 KiB SMEM limit (98304 B)";
  std::fprintf(stderr,
               "[EngineQwen4][LDS/SMEM GUARD] ERROR: %s requested %zu B dynamic shared memory, "
               "exceeding %s (max=%zu B)!\n",
               site ? site : "(unknown)", smem_bytes, reason, max_allowed_bytes);
  std::fflush(stderr);
  if (fatal_throw) {
    throw std::runtime_error(
        std::string("LDS/SMEM limit exceeded at ") + (site ? site : "(unknown)") + ": requested " +
        std::to_string(smem_bytes) + " B > limit " + std::to_string(max_allowed_bytes) + " B (" +
        reason + ")");
  }
  return false;
}

template <typename Fn>
inline cudaError_t q4_set_max_dynamic_smem_checked(Fn fn, size_t smem_bytes,
                                                   size_t max_allowed_bytes, const char* site) {
  if (!q4_validate_dynamic_smem(smem_bytes, max_allowed_bytes, site, /*fatal_throw=*/false)) {
    return cudaErrorInvalidValue;
  }
  return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(smem_bytes));
}

struct Q4LayerWeights {
  bool is_qsa = false;
  bool has_ple = false;
  int gdn_idx = -1;  // 0..29 for GDN layers
  int qsa_idx = -1;  // 0..9 for QSA layers

  float* attn_hc_norm = nullptr;
  Q4Weight attn_hc_down, attn_hc_inj, attn_hc_up;
  float* mlp_hc_norm = nullptr;
  Q4Weight mlp_hc_down, mlp_hc_inj, mlp_hc_up;

  Q4Weight ple_key, ple_val;
  float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv1d = nullptr;

  Q4Weight gdn_qkvz, gdn_ab, gdn_out;
  float *gdn_conv1d = nullptr, *gdn_A_log = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

  bool qsa_split_qkv = false;
  Q4Weight qsa_qkv_idx, qsa_qkv, qsa_idx_qk, qsa_o;
  float *qsa_q_norm = nullptr, *qsa_k_norm = nullptr, *qsa_iq_norm = nullptr, *qsa_ik_norm = nullptr;

  Q4Weight moe_router;
  Q4Weight sh_gu, sh_down;
  bool sh_gu_contiguous = false;
  float* sh_gate = nullptr;

  // NVFP4 MoE
  uint8_t *w13 = nullptr, *w13_sc = nullptr;
  float* w13_outer = nullptr;
  uint8_t *w2 = nullptr, *w2_sc = nullptr;
  float* w2_outer = nullptr;

  // Native YASAKANI LNORD MoE (K=4/6/8)
  bool moe_is_lnord = false;
  Q4MoeLnordWeights moe_lnord{};

  float *gdn_conv_st = nullptr, *gdn_S = nullptr;
  float* ple_conv_st = nullptr;
  uint16_t *k_bf16 = nullptr, *v_bf16 = nullptr;
  Q4RotG4Layer rotg4{};
  uint8_t* idx_kp_fp8 = nullptr;
  float* idx_kp_sc = nullptr;
  float* idx_tail_k = nullptr;
  int32_t *idx_tail_pos0 = nullptr, *idx_tail_len = nullptr;
};

// The caller owns every device allocation, including those made before an error.
Q4XCache make_q4_expert_cache(std::vector<Q4LayerWeights>& layers, int host_layers,
                            const std::function<void*(size_t)>& alloc_gpu);

// Lightweight per-pass state-only view for looped Extra Passes (0 B weight duplication;
// base layer weights are 100% shared from `layers_[layer_id]`).
struct Q4LoopLayerSlot {
  int layer_id = -1;
  bool is_qsa = false;
  int gdn_slot_idx = -1;  // [n_gdn_base_ .. n_gdn_total_-1]
  int qsa_slot_idx = -1;  // [n_qsa_base_ .. n_qsa_total_-1]

  float* gdn_conv_st = nullptr;
  float* gdn_S = nullptr;
  uint16_t* k_bf16 = nullptr;
  uint16_t* v_bf16 = nullptr;
  Q4RotG4Layer rotg4{};
  uint8_t* idx_kp_fp8 = nullptr;
  float* idx_kp_sc = nullptr;
  float* idx_tail_k = nullptr;
  int32_t* idx_tail_pos0 = nullptr;
  int32_t* idx_tail_len = nullptr;
};

struct LayerChecksum {
  int layer = 0;
  float rms = 0.0f;
  float sum = 0.0f;
  float head4[4] = {};
};

struct Q4KvRefused : std::runtime_error { using std::runtime_error::runtime_error; };

struct SpecRoundResult {
  int n_tokens = 0;    // Total emitted tokens written to out_tokens (1..8)
  int n_drafted = 0;   // Draft tokens proposed (7 for DFlash2, 0 if disabled)
  int n_accepted = 0;  // Draft tokens matched (0..7)
  bool stopped = false;
};

struct LogitTile;

class EngineQwen4 {
 public:
  EngineQwen4(const std::string& yq4_path, const std::string& ple_path,
              int max_ctx, bool use_rotg4 = true, const std::string& dflash2_path = "",
              int ple_mode_req = 0);
  ~EngineQwen4();

  EngineQwen4(const EngineQwen4&) = delete;
  EngineQwen4& operator=(const EngineQwen4&) = delete;

  void load_dflash2(const std::string& yskn_path);
  void set_dflash_tap_mode(int mode);

  // On-demand Vision Tower (0 GiB VRAM in text-only mode!) + 3D MRoPE Multimodal Prefill
  void load_vision(const std::string& yskn_path);
  void unload_vision();
  void add_steer(const std::string& steer_spec);
  void clear_steer();
  int steer_count() const noexcept { return steer_.count(); }
  size_t steer_vram_bytes() const noexcept { return steer_.vram_bytes(); }
  void steer_stats(uint64_t* out_fired, uint64_t* out_total) const { steer_.stats(out_fired, out_total, st_); }
  void steer_reset_stats() { steer_.reset_stats(st_); }
  bool has_vision() const { return vision_ && vision_->is_loaded(); }
  size_t vision_vram_bytes() const {
    return (vision_ && vision_->is_loaded()) ? (vision_->weight_bytes() + vision_->scratch_bytes()) : 0u;
  }
  int encode_image_patches(const float* patches_f32, int grid_t, int grid_h, int grid_w,
                           uint16_t* out_embeds_bf16, int max_out_toks);
  int encode_rgb_u8(const uint8_t* rgb_u8, int n_frames, int height_px, int width_px,
                    uint16_t* out_embeds_bf16, int max_out_toks);
  int32_t prefill_multimodal(const std::vector<int32_t>& ids,
                             const uint16_t* vis_embeds_bf16, int n_vis_toks,
                             const std::vector<GridTHW>& image_grids,
                             const std::vector<GridTHW>& video_grids = {},
                             std::vector<LayerChecksum>* out_chk = nullptr);

  void reset();
  void truncate_history(int new_pos);
  bool truncate(int32_t new_pos);
  int32_t prefill(const std::vector<int32_t>& ids, std::vector<LayerChecksum>* out_chk = nullptr,
                  float* out_hidden = nullptr);
  void prefill_pointer(const int32_t* ids, int n_tokens, const int32_t* spans, int n_spans,
                       float* out, int out_floats);
  int32_t decode_one(int32_t tok_id, bool use_graph = true, bool update_draft = true);
  SpecRoundResult decode_speculative_round(
      int32_t frontier_tok, int max_draft,
      const int32_t* stop_ids, int n_stop_ids,
      int32_t* out_tokens, int max_out, bool use_graph = true);
  void profile_decode(int iters = 16);
  void profile_verify_m8(int iters = 16);
  bool get_logits(std::vector<float>& out);
  bool get_selected_logits(const int32_t* token_ids, int n_tokens, float* out_logits);
  bool get_topk_logits(int k, int32_t* out_ids, float* out_vals);
  void verify_nll(const int32_t* tokens, int32_t n_tokens, int32_t eval_start,
                  float* nll_out, int32_t* argmax_out, float* margin_out,
                  int32_t* nonfinite_out);
  void verify_batch_logits(const int32_t* tokens, int32_t n,
                           float* logits_out, int32_t* argmax_out,
                           float* top1_val_out);
  void verify_stage_m8(const int32_t* ids, int M, float* out_logits_opt, int32_t* out_argmax);
  void verify_commit_m8(int n_commit);
  const HybridLookupStats& hybrid_lookup_stats() const { return hybrid_.stats(); }
  void print_hybrid_lookup_stats() const { hybrid_.print_stats(stdout); }

  // Saved conversation state (q4_state_blob.hpp).  state_bytes: bytes of the blob at the current position.  state_save:
  // writes it to `host` (pinned recommended) and keeps the live state.  state_restore: checks the whole blob first
  // (Q4StateRefused, live state untouched); a CUDA failure while writing resets the engine and throws.
  Q4StateConfig state_config() const;
  uint64_t state_bytes() const;
  uint64_t state_save(void* host, uint64_t cap);
  void state_restore(const void* host, uint64_t n);
  uint64_t instance_id() const { return instance_id_; }

  void request_cancel() noexcept { cancel_token_.request(); }
  void clear_cancel() noexcept { cancel_token_.clear(); }
  bool is_cancelled() const noexcept { return cancel_token_.is_cancelled(); }
  const yskn::core::CancelToken& cancel_token() const noexcept { return cancel_token_; }

  void set_sampling(float temperature, float top_p, int32_t top_k, float min_p, uint64_t seed) {
    samp_cfg_.temperature = (std::isfinite(temperature) && temperature > 0.0f) ? temperature : 0.0f;
    samp_cfg_.top_p = std::isfinite(top_p) ? top_p : 1.0f;
    samp_cfg_.top_k = top_k;
    samp_cfg_.min_p = (std::isfinite(min_p) && min_p > 0.0f) ? min_p : 0.0f;
    samp_cfg_.seed = seed;
    rng_.reseed(seed);
  }
  const Q4SamplingParams& sampling_params() const noexcept { return samp_cfg_; }

  void set_suppress(const int32_t* ids, int n);
  const std::vector<int32_t>& suppress_ids() const noexcept { return suppress_ids_; }
  bool suppress_active() const noexcept { return suppress_active_; }

  int vocab_size() const { return V_; }
  int hidden_size() const { return H_; }
  int num_layers() const { return L_; }
  int max_ctx() const { return kv_limit_; }
  int kv_capacity() const { return max_ctx_; }
  bool dynamic_kv() const;
  size_t kv_mapped_bytes() const;
  void set_kv_limit(int limit);
  void reserve_kv(int end);
  int position() const { return pos_; }
  bool kv_is_rotg4() const { return use_rotg4_; }
  bool has_dflash2() const { return dflash_ != nullptr; }
  bool is_lnord() const { return has_lnord_; }
  int ple_mode() const { return ple_is_mmap_ ? 3 : (ple_meta_.is_ple4 ? 2 : 1); }  // 1=FP8 pinned, 2=Q4 pinned, 3=mmap
  bool has_loop() const { return loop_.on; }
  int loop_passes() const { return loop_.on ? loop_.cfg.num_passes : 1; }
  float loop_omega() const { return loop_.on ? loop_.cfg.cd_omega : 0.0f; }
  void set_loop_omega(float omega);
  const Q4LoopConfig& loop_config() const { return loop_.cfg; }
  int64_t kv_bytes_per_tok() const {
    const int64_t nq = (n_qsa_total_ > 0) ? int64_t(n_qsa_total_) : 10LL;
    return nq * (use_rotg4_ ? 576LL : 2112LL);
  }
  size_t vram_bytes() const {
    return vram_alloc_ + kv_mapped_bytes() + (dflash_ ? dflash_->vram_bytes() : 0u) + vision_vram_bytes() +
           loop_.adapter_bytes + loop_.scratch_bytes + steer_.vram_bytes()
#if defined(YSKN_HIP_RDNA4)
           + head_screen_.vram_bytes()
#endif
           ;
  }
  size_t fixed_state_bytes() const {
    const size_t extra_gdn = (n_gdn_total_ > n_gdn_base_) ? size_t(n_gdn_total_ - n_gdn_base_) : 0u;
    const size_t extra_gdn_bytes = extra_gdn * (32ull * 128 * 128 + 8192ull * 3) * sizeof(float);
    return 64536576ULL + extra_gdn_bytes;
  }
  size_t host_ple_bytes() const { return host_ple_bytes_; }
  int sm_major() const { return sm_major_; }
  int sm_minor() const { return sm_minor_; }
  size_t max_smem_per_block() const { return max_smem_per_block_; }
  bool graph_allowed() const { return graph_allowed_; }
  bool use_gdn_chunk64() const { return use_gdn_chunk64_; }
  bool is_hip() const { return is_hip_; }
  bool is_sm70_mode() const { return is_sm70_mode_; }
  bool is_amd_mode() const { return is_amd_mode_; }
  const std::string& backend_tag() const { return backend_tag_; }
  void validate_dynamic_smem(size_t smem_bytes, const char* site) const {
    q4_validate_dynamic_smem(smem_bytes, max_smem_per_block_, site, /*fatal_throw=*/true);
  }

 private:
  void* alloc_gpu(size_t bytes);
  float* upload_f32(const Yqk4Container& c, const std::string& name);
  const int8_t* get_lnord_sign(int n, int offset);
  float* upload_f16_as_tau(const Yqk4Container& c, const std::string& sc_name, float gamma_K);
  Q4Weight upload_linear(const Yqk4Container& c, const std::string& name, bool has_rot_out = false);

  void run_linear(const Q4Weight& w, const float* x, const __half* x_h, float* y, int T, bool use_pdl,
                  bool lnord_pre_rotated = false, bool q8_prepped = false, bool verify_mode = false);
  void run_hc_pre(const Q4Weight& down, const Q4Weight* inj_opt, const Q4Weight& up,
                  const float* Hn, const __half* Hn_h, const int32_t* Hn_qx, const float* Hn_xsc,
                  float* x_out, __half* x_h_out, float* inj_out, int T, bool use_pdl,
                  bool quant_x_q8 = false, const float* inj_part4_opt = nullptr, bool use_hn_h = false,
                  bool hn_fp8_in = false, bool verify_mode = false);
  void run_out_hc_combine(const Q4Weight& w_out, const float* act_f32, const __half* act_h,
                          const Q4HcCombineNormDesc& hc_desc, int T, bool use_pdl, bool act_prepped = false,
                          int layer_idx = -1, bool verify_mode = false);
  void run_decoder_layer(int lid, const Q4LoopLayerSlot* extra_slot,
                         int T, bool verify_m8, bool sparse_now, int max_groups_cap,
                         bool use_pdl_hc, bool use_pdl_lin, bool pf_prof,
                         bool capture_dflash_tap,
                         const float* next_norm, float* next_Hn,
                         const int32_t* d_mrope_pos3,
                         std::vector<LayerChecksum>* out_chk,
                         const uint16_t* next_w_inj = nullptr,
                         bool next_hn_fp8 = false,
                         bool allow_sh_overlap = true,
                         bool attn_hc_pre_done = false,
                         bool* next_attn_hc_done_out = nullptr);
  void forward_tokens(int T, bool need_logits, std::vector<LayerChecksum>* out_chk,
                      int sparse_gcap_override = -1, bool verify_m8 = false,
                      const int32_t* d_mrope_pos3 = nullptr,
                      const uint16_t* d_vis_bf16 = nullptr,
                      const int32_t* d_vis_pos_idx = nullptr, int n_vis_toks = 0,
                      bool lm_argmax_only = false,
                      bool allow_sh_overlap = true);
  Q4QsaRingSnapshot qsa_ring_snapshot(size_t qsa_idx) const;
  void ensure_verify_buffers();
  void verify_stage_m8_impl(const int32_t* tokens, int32_t n,
                            float* logits_out, int32_t* argmax_out,
                            float* top1_val_out);
  void ensure_spec_sampling_host_buf();
  void apply_suppress_host(float* logits) const noexcept;
  int32_t argmax_unmasked_host(const float* logits) const noexcept;
  int32_t resolve_unmasked_greedy_last_tok(int32_t gpu_tok);
  void compute_slot_logits_to_host(int slot, float* h_out, bool apply_suppress = true);
  void commit_verify_tokens(const int32_t* ids_batch, int n_commit, int pos0);
  void ensure_commit_graph();
#if defined(YSKN_HIP_RDNA4)
  void ensure_commit_graph_m16();
#endif
  void destroy_graph();
  void release_resources() noexcept;
  void sync_streams_quiescent();
  void trim_kv();
  void reset_state();
  struct PointerCapture {
    const int32_t* spans;
    int fields, start_pos;
    float* scores;
  };
  const PointerCapture* pointer_capture_ = nullptr;
  int32_t prefill_internal(const int32_t* ids, int N, std::vector<LayerChecksum>* out_chk,
                           bool capture_prompt_ckpt, float* out_hidden = nullptr,
                           bool compute_logits = true);
  void build_ple_host(const int32_t* ids, int T, int32_t ctx_prev2, int32_t ctx_prev1,
                      float* dst_f32, uint16_t* dst_h) const;
  void upload_ple_host_async(int T, const float* src_f32, const uint16_t* src_h);
  void stage_ple_mmap_async(const int32_t* ids, int T);
  void materialize_logits();
  template <class Read> bool read_frontier_logits(Read&& read);
  bool has_frontier_logits() const noexcept { return frontier_logits_.valid_at(pos_); }
  template <class F> void state_segments(bool logits_valid, F&& f) const;
  template <class F> void ckpt_segments(F&& f) const;

  struct RecurrentCheckpointSlot {
    Q4CheckpointSlotMeta meta{};
    uint8_t* host_buf = nullptr;
    size_t host_cap = 0;
    bool host_pinned = false;
    std::vector<uint8_t> hybrid_blob;
  };
  bool ensure_ckpt_slot_buf(RecurrentCheckpointSlot& slot, size_t need_bytes) noexcept;
  void free_ckpt_slots() noexcept;
  void invalidate_checkpoints() noexcept;
  void reset_token_history(int32_t base_pos);
  void append_committed_tokens(const int32_t* ids, int count);
  uint64_t current_prefix_hash_at(int32_t pos) const noexcept;
  bool prefix_hash_matches(int32_t pos, uint64_t expected) const noexcept;
  bool capture_checkpoint_to_slot(int slot_idx) noexcept;
  void capture_prompt_boundary_checkpoint() noexcept;
  void maybe_capture_rolling_checkpoint() noexcept;

  int H_ = 2048, L_ = 40, V_ = 248320, hc_ = 4, hc_lr_ = 256;
  int max_ctx_ = 32768, pos_ = 0;
  int kv_limit_ = max_ctx_;  // max_ctx_ remains the immutable physical layout stride
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
  std::unique_ptr<Q4CudaKv> kv_pages_;
#endif
  int num_sms_ = 128;
  int sm_major_ = 0, sm_minor_ = 0, warp_size_ = 32;
  size_t max_smem_per_block_ = 98304u;
  bool is_hip_ = false;
  bool sim_sm70_ = false;
  bool sim_amd_ = false;
  bool is_sm70_mode_ = false;
  bool is_amd_mode_ = false;
  bool graph_allowed_ = true;
  bool use_gdn_chunk64_ = true;
  std::string backend_tag_;
  int n_gdn_base_ = 0, n_qsa_base_ = 0;
  int n_gdn_total_ = 0, n_qsa_total_ = 0;
  int ple_layer_idx_ = -1;
  float eps_ = 1e-6f, rope_theta_ = 1e7f;
  bool use_rotg4_ = true;
  bool hc_is_q8_ = false;
  bool hc_is_nvfp4_ = false;
  bool hc_is_mxfp8_ = false;
  bool has_lnord_ = false;
  bool moe_is_lnord_ = false;
  bool qsa_has_split_ = false;
  bool lnord_sh_gu_contig_ = false;
  uint32_t lnord_sign_seed_ = 7u;
  int dflash_tap_mode_ = 4;  // 4=next-layer attn_hc_mix (d_x_ at i-1, official SGLang 2.1-2.5x accept!), 0=entry(H), 1=exit(H), 2=post-attn-HC(x), 3=post-mlp-HC(x), 5=next-layer Hn
  size_t vram_alloc_ = 0;
  size_t host_ple_bytes_ = 0;
  yskn::core::CancelToken cancel_token_{};
  uint64_t instance_id_ = 0;  // random per load: a saved state only serves the load that wrote it

  cudaStream_t st_ = nullptr;
  cudaStream_t st_ple_ = nullptr;
  cudaEvent_t ev_ple_start_ = nullptr;
  cudaEvent_t ev_ple_done_ = nullptr;
#if defined(YSKN_HIP_RDNA4)
  cudaEvent_t ev_pf_chunk_[2] = {nullptr, nullptr};
#endif
  std::vector<void*> gpu_allocs_;

  // Shared LNORD global LUTs (idx 0=K4, 1=K6, 2=K8) and cached H512 sign vectors
  uint16_t* d_lnord_lut_f16_[3] = {nullptr, nullptr, nullptr};
  uint16_t* d_lnord_lut8_[3] = {nullptr, nullptr, nullptr};
  float lnord_gamma_[3] = {1.0f, 1.0f, 1.0f};
  std::map<std::pair<int, int>, int8_t*> d_lnord_signs_;

  uint8_t* h_ple_pinned_ = nullptr;
  // YSKN_Q4_HOST_EXPERT_LAYERS=N: routed-expert codes (w13_lno / w2_lno) of the last N MoE layers live in pinned,
  // mapped host RAM (one cudaHostAlloc per tensor) and the kernels read them over PCIe (zero-copy).  0 = all in VRAM.
  int host_expert_layers_ = 0;
  Q4XCache xcache_{};  // experimental VRAM expert cache (YSKN_Q4_EXPERT_CACHE_SLOTS), zero = off
  size_t host_expert_bytes_ = 0;
  // Owns the pinned blocks: a member's destructor also runs when the constructor throws half-way through the load.
  struct HostPinnedBlocks {
    std::vector<void*> p;
    void release() {
      if (p.empty()) return;
      (void)cudaDeviceSynchronize();  // no kernel may still read the mapped codes
      for (void* q : p) cudaFreeHost(q);
      p.clear();
    }
    ~HostPinnedBlocks() { release(); }
  };
  HostPinnedBlocks host_expert_allocs_;
  MmapFile ple_mmap_;
  bool ple_is_mmap_ = false;
  uint64_t ple_total_rows_ = 0;
  float* h_ple_stage_f32_ = nullptr;        // [kTmax, 2048] pinned staging for PLE_MMAP (4 MiB)
  uint16_t* h_ple_stage_h_ = nullptr;       // [kTmax, 2048] pinned staging for PLE_MMAP (2 MiB, IEEE f16)
#if !defined(YSKN_HIP_RDNA4)
  bool ple_pipeline_ = false;              // opt-in prefill CPU/GPU overlap, mmap only
  float* h_ple_stage_next_f32_ = nullptr;   // second pinned pair, allocated only with pipeline enabled
  uint16_t* h_ple_stage_next_h_ = nullptr;
#endif
  cudaEvent_t ev_ple_stage_done_ = nullptr;
  bool ple_stage_busy_ = false;
  float ple_e4m3_lut_[256] = {};
  PleGpuMeta ple_meta_{};
  int32_t* d_ple_ctx2_ = nullptr;
  int32_t ple_ctx2_h_[2] = {248044, 248044};

  Q4Weight embed_, lm_head_;
  float* final_hc_norm_ = nullptr;
  Q4Weight final_hc_down_, final_hc_up_;
  std::vector<Q4LayerWeights> layers_;
  float* d_gdn_S_pool_ = nullptr;     // Contiguous [n_gdn_total_, 32, 128, 128] FP32
  float* d_gdn_conv_pool_ = nullptr;  // Contiguous [n_gdn_total_, 8192, 3] FP32

  // Optional Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`)
  Q4LoopState loop_{};
  std::vector<std::vector<Q4LoopLayerSlot>> loop_slots_;  // [E][core_len], empty when !loop_.on

#if defined(YSKN_HIP_RDNA4)
  static constexpr int kTmax = 2048;
  static constexpr int kVerMaxT = 16;
#else
  static constexpr int kTmax = 512;
  static constexpr int kVerMaxT = 8;
#endif
  static constexpr int kArgScratchSize = kVerMaxT * 1024;
  int32_t *d_ids_ = nullptr, *d_pos0_ = nullptr, *d_tok_out_ = nullptr;
  float *d_H_ = nullptr, *d_Hn_ = nullptr, *d_hc_lo_ = nullptr, *d_hc_inj_ = nullptr;
#if defined(YSKN_HIP_RDNA4)
  float* d_hc_inj_part4_ = nullptr;
  float* d_hc_r_inv_ = nullptr;
#endif
  __half *d_Hn_h_ = nullptr, *d_hc_lo_h_ = nullptr, *d_x_h_ = nullptr;
  __half *d_ple_emb_h_ = nullptr, *d_gout_h_ = nullptr, *d_qsa_out_h_ = nullptr, *d_moe_act_h_ = nullptr;
  __half* d_sh_act_h_ = nullptr;
  int32_t* d_Hn_qx_ = nullptr;
  float* d_Hn_xsc_ = nullptr;
  float *d_x_ = nullptr, *d_y_ = nullptr;
  float *d_ple_emb_ = nullptr, *d_ple_k_ = nullptr, *d_ple_v_ = nullptr, *d_ple_gv_ = nullptr, *d_ple_gvn_ = nullptr;
  float *d_qkvz_ = nullptr, *d_ab_ = nullptr, *d_gq_ = nullptr, *d_gk_ = nullptr, *d_gv_ = nullptr, *d_gz_ = nullptr;
  float *d_gbeta_ = nullptr, *d_gg_ = nullptr, *d_gcore_ = nullptr, *d_gout_ = nullptr;
  float *d_qsa_in_ = nullptr, *d_qsa_qkv_tmp_ = nullptr, *d_qsa_idx_tmp_ = nullptr;
  float *d_qsa_q_ = nullptr, *d_qsa_gate_ = nullptr, *d_qsa_iq_ = nullptr, *d_qsa_out_ = nullptr;
  float *d_qsa_pm_ = nullptr, *d_qsa_pl_ = nullptr, *d_qsa_po_ = nullptr;
#if defined(YSKN_HIP_RDNA4)
  uint16_t* d_qsa_predec_k_ = nullptr;
  uint16_t* d_qsa_predec_v_ = nullptr;
  uint32_t* d_qsa_predec_mask_ = nullptr;
  int qsa_predec_cap_ = 0;
  int qsa_predec_mask_cap_ = 0;
#endif
  int32_t* d_sel_idx_ = nullptr;
  float* d_idx_scores_ = nullptr;
  int idx_score_rows_ = 0;  // rows of d_idx_scores_; the indexer scores longer prefill chunks in slices of this size
  float *d_rlog_ = nullptr, *d_ew_ = nullptr, *d_sh_g_ = nullptr;
  float *d_sh_gu_ = nullptr, *d_sh_act_ = nullptr, *d_sh_out_ = nullptr;
  uint32_t* d_eid_ = nullptr;
  float* d_logits_ = nullptr;     // [V] for T=1 / prefill last token
  float* d_arg_val_ = nullptr;    // [kArgScratchSize] for argmax and logit readout
  int32_t* d_arg_idx_ = nullptr;  // [kArgScratchSize]
  LogitTile* d_logit_tiles_ = nullptr;
  int32_t* d_bar_ = nullptr;
  int8_t* d_lnord_qx_ = nullptr;  // [kTmax, 4096] for LNORD Dense prefill
  float* d_lnord_al_ = nullptr;   // [kTmax, 8]
  int32_t* d_q8_qx_tmp_ = nullptr;  // [kTmax, 1024] (4096 int8) for Q8_32 prefill INT8 TC
  float* d_q8_xsc_tmp_ = nullptr;   // [kTmax, 128]

  // Turbo Workspaces
  Q4DenseTurboWorkspace dt_ws_{};
#if defined(YSKN_HIP_RDNA4)
  Q4HeadScreenTable head_screen_{};
#endif
  Q4GdnChunkHandle* gdn_wy_ = nullptr;
  Q4MoeTurboWorkspace moe_turbo_ws_{};
  Q4MoeLnordWorkspace moe_lnord_ws_{};

  // Optional DFlash2 Drafter + Hybrid Prompt-Lookup N-gram Controller + Zero-Copy M=8 Verify & 1-Graph Parallel Commit
  std::unique_ptr<Q4DFlash2> dflash_;
  HybridSpecController hybrid_{};
  bool verify_bufs_ready_ = false;
  float* d_logits_8_ = nullptr;           // [8, V] (allocated only for BF16/MXFP8 fallback)
  int32_t* d_ver_toks_out_ = nullptr;     // alias into d_ids_ + 8 (single 64B D2H readback!)
  int32_t* d_n_commit_ = nullptr;         // [1] device parameter for unified parallel commit_graph_
  int32_t* h_ver_pin_ = nullptr;          // [16] pinned host buffer [verify_ids[0..7], ver_toks[0..7]]
  float* h_spec_logits_ = nullptr;        // [V] pinned host buffer (lazily allocated only when temperature > 0)
  Q4SamplingParams samp_cfg_{};
  Q4SplitMix64Rng rng_{0};
  std::vector<Q4TokenProb> spec_dist_scratch_;
  Q4FrontierLogits frontier_logits_;
  Q4QsaVerifyMeta* d_qsa_metas_ = nullptr;  // [n_qsa_total_] device metadata for 1-kernel all-QSA snap/restore
  float* d_ver_gdn_qkvz8_ = nullptr;      // [30, 8, 8192] (7.50 MiB)
  float* d_ver_gdn_q8_ = nullptr;         // [30, 8, 2048] (1.88 MiB)
  float* d_ver_gdn_k8_ = nullptr;         // [30, 8, 2048] (1.88 MiB)
  float* d_ver_gdn_v8_ = nullptr;         // [30, 8, 4096] (3.75 MiB)
  float* d_ver_gdn_b8_ = nullptr;         // [30, 8, 32]   (30 KB)
  float* d_ver_gdn_g8_ = nullptr;         // [30, 8, 32]   (30 KB)
  int32_t* d_ver_rtag_snap_ = nullptr;    // [n_qsa_total_, kVerMaxT]
  uint16_t* d_ver_rk8_snap_ = nullptr;    // [n_qsa_total_, kVerMaxT, 2, 256]
  uint16_t* d_ver_rv8_snap_ = nullptr;    // [n_qsa_total_, kVerMaxT, 2, 256]
  float* d_ver_idx_k_snap_ = nullptr;     // [n_qsa_total_, kVerMaxT, 128]
  int32_t* d_ver_idx_m_snap_ = nullptr;   // [n_qsa_total_, kVerMaxT, 2]

  // Process-wide output token suppression state (applied strictly on host emission/sampling paths)
  std::vector<int32_t> suppress_ids_;
  std::vector<uint8_t> suppress_mask_;
  bool suppress_active_ = false;

  // On-Demand Vision Tower + 3D MRoPE State (0 GiB VRAM in text-only mode!)
  Q4SteerEngine steer_{};
  std::unique_ptr<Qwen4VisionEngine> vision_;
  int rope_delta_ = 0;  // 0 for text-only; mrope_position_delta after multimodal prefill

  cudaGraphExec_t decode_graph_ = nullptr;
  bool graph_sparse_ = false;
  int graph_gcap_ = 0;
  int graph_rope_delta_ = 0;

  cudaGraphExec_t verify_graph_ = nullptr;
  bool vgraph_sparse_ = false;
  int vgraph_gcap_ = 0;
  int vgraph_rope_delta_ = 0;

  cudaGraphExec_t verify_only_graph_ = nullptr;  // M=8 target Verify only (used on Hybrid Lookup hits & PLE_MMAP!)
  bool vonly_sparse_ = false;
  int vonly_gcap_ = 0;
  int vonly_rope_delta_ = 0;

#if defined(YSKN_HIP_RDNA4)
  cudaGraphExec_t verify_only_graph_m16_ = nullptr;  // M=16 target Verify only (Hybrid copy streak / agree / copy_tail)
  bool vonly16_sparse_ = false;
  int vonly16_gcap_ = 0;
  int vonly16_rope_delta_ = 0;
  cudaGraphExec_t commit_graph_m16_ = nullptr;       // M=9..16 commit graph (2-half DFlash2 KV commit)
#endif

  cudaGraphExec_t commit_graph_ = nullptr;  // single device-parameterized parallel (target || dflash_kv) DAG!

  bool staged_verify_active_ = false;
  int staged_verify_pos0_ = 0;
  int staged_verify_M_ = 0;
  int32_t staged_verify_ids8_[8] = {};
  bool rdna4_counted_ = false;
  // 4-slot lightweight host-pinned non-KV recurrent checkpoint ring (slots 0..2: prompt boundaries; slot 3: rolling/pre-commit)
  std::array<RecurrentCheckpointSlot, kQ4CkptTotalSlots> ckpt_slots_{};
  int ckpt_ring_cursor_ = 0;
  int32_t fed_history_base_pos_ = 0;
  std::vector<int32_t> fed_history_;
  std::vector<uint64_t> prefix_hashes_;
  uint64_t prefix_branch_epoch_ = 1;
};

}  // namespace yskn_q4

#endif  // YSKN_Q4_HYBRID_LOOKUP_ONLY
