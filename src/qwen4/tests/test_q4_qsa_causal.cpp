// SPDX-License-Identifier: Apache-2.0
#include "q4_qsa_causal.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

using namespace yskn_q4;

static_assert(qsa_dense_rows(kQsaSelectedKeys - 32, 16) == 16);
static_assert(qsa_dense_rows(kQsaSelectedKeys - 16, 16) == 16);
static_assert(qsa_dense_rows(kQsaSelectedKeys - 3, 16) == 3);
static_assert(qsa_dense_rows(kQsaSelectedKeys, 16) == 0);

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

static void check_ring(int start, int rows) {
  std::array<int, kQsaRing> ring{};
  for (int key = 0; key < start; ++key) ring[key % ring.size()] = key + 1;
  auto final_ring = ring;
  for (int pos = start; pos < start + rows; ++pos) final_ring[pos % ring.size()] = pos + 1;

  for (int pos = start; pos < start + rows; ++pos) {
    ring[pos % ring.size()] = pos + 1;
    for (int key = 0; key <= pos + 1; ++key) {
      const int slot = qsa_eviction_slot(start, start + rows, pos, key);
      const bool live = key <= pos && key >= kQsaSinks && ring[key % ring.size()] == key + 1;
      const bool survives = final_ring[key % ring.size()] == key + 1;
      CHECK((slot >= 0) == (live && !survives));
      if (slot >= 0) CHECK(slot < rows && (start + slot) % ring.size() == key % ring.size());
    }
  }
}

int main() {
  for (int start : {0, 15, 16, 511, 512, 527, 528, 1023, 1537, 2047, 2051}) {
    for (int rows : {1, 8, 29, 33, 511, 512, 513, 2048}) check_ring(start, rows);
  }
  for (int pos = 2047; pos <= 2058; ++pos) {
    CHECK(q4_qsa_is_sparse(pos) == (pos + 1 > 2051));
    const int groups = qsa_complete_groups(pos);
    CHECK(groups * 4 <= pos + 1 && (groups + 1) * 4 > pos + 1);
    for (int slot = 0; slot < 3; ++slot) {
      const int key = qsa_tail_key(pos, slot);
      CHECK(key == ((slot < (pos + 1) % 4) ? groups * 4 + slot : -1));
    }
  }
  CHECK(!qsa_ring_tag_matches(0, 16));
  CHECK(!qsa_ring_tag_matches(17 + kQsaRing, 16));
  CHECK(qsa_ring_tag_matches(17, 16));
  std::puts("Qwen4 QSA causal rows, ring evictions, tags and tail padding passed");
}
