// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>

namespace yskn_q4 {

constexpr int kQsaSinks = 16;
constexpr int kQsaRing = 512;
constexpr int kQsaSelectedKeys = 2051;

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q4_QSA_HD __host__ __device__
#else
#define Q4_QSA_HD
#endif

Q4_QSA_HD constexpr bool q4_qsa_is_sparse(int pos) {
  return pos >= kQsaSelectedKeys;
}

constexpr int qsa_dense_rows(int pos0, int rows) {
  return std::min(rows, std::max(0, kQsaSelectedKeys - pos0));
}

static_assert(!q4_qsa_is_sparse(kQsaSelectedKeys - 1));
static_assert(q4_qsa_is_sparse(kQsaSelectedKeys));

// Slot t saves the key evicted by the write at pos0 + t.
Q4_QSA_HD constexpr int qsa_eviction_slot(int pos0, int end, int pos, int key) {
  if (key < kQsaSinks || key > pos) return -1;
  const int eviction = key + kQsaRing;
  return eviction > pos && eviction < end ? eviction - pos0 : -1;
}

Q4_QSA_HD constexpr bool qsa_ring_tag_matches(int tag, int key) {
  return tag == key + 1;
}

Q4_QSA_HD constexpr int qsa_complete_groups(int pos) {
  return (pos + 1) / 4;
}

Q4_QSA_HD constexpr int qsa_tail_key(int pos, int tail_slot) {
  const int key = qsa_complete_groups(pos) * 4 + tail_slot;
  return key <= pos ? key : -1;
}

#undef Q4_QSA_HD

}  // namespace yskn_q4
