// SPDX-License-Identifier: Apache-2.0
#include "q4_kernels.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
}

int main() {
  constexpr int vocab = 248320;
  constexpr int rows = 8;
  constexpr int parts = 256;
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr float tiny = std::numeric_limits<float>::denorm_min();
  std::vector<float> logits(size_t(vocab) * rows, -inf);
  logits[3] = -3e30f;
  logits[vocab - 2] = -2e30f;
  logits[vocab + 127] = -0.0f;
  logits[vocab + 128] = +0.0f;
  logits[2 * vocab] = nan;
  logits[2 * vocab + 5] = 0.0f;
  logits[2 * vocab + 65536] = tiny;
  logits[3 * vocab + 9] = -2 * tiny;
  logits[3 * vocab + 65537] = -tiny;
  logits[4 * vocab] = nan;  // A real -inf must beat the NaN at token zero.
  // Row 5 is all -inf. Row 6 exercises the all-NaN fallback.
  std::fill_n(logits.begin() + 6 * vocab, vocab, nan);
  std::fill_n(logits.begin() + 7 * vocab, vocab, 1.0f);
  const std::array<int32_t, rows> expected{vocab - 2, 127, 65536, 65537, 1, 0, 0, 0};

  float *device_logits = nullptr, *scores = nullptr;
  int32_t *ids = nullptr, *winners = nullptr;
  check(cudaMalloc(&device_logits, logits.size() * sizeof(float)));
  check(cudaMalloc(&scores, rows * parts * sizeof(float)));
  check(cudaMalloc(&ids, rows * parts * sizeof(int32_t)));
  check(cudaMalloc(&winners, rows * sizeof(int32_t)));
  check(cudaMemcpy(device_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
  for (int mask : {0, 32}) {
    yskn_q4::q4_set_pdl_mask(mask);
    for (bool batch : {false, true}) {
      if (batch) {
        yskn_q4::launch_q4_argmax_batch(device_logits, vocab, rows, scores, ids, winners, nullptr);
      } else {
        for (int row = 0; row < rows; ++row) {
          yskn_q4::launch_q4_argmax(device_logits + size_t(row) * vocab, vocab, scores, ids, winners + row, nullptr);
        }
      }
      check(cudaGetLastError());
      std::array<int32_t, rows> actual{};
      check(cudaMemcpy(actual.data(), winners, actual.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
      for (int row = 0; row < rows; ++row) {
        if (actual[row] != expected[row]) {
          std::fprintf(stderr, "row %d, batch %d, PDL mask %d: got %d, expected %d\n",
                       row, int(batch), mask, actual[row], expected[row]);
          return 1;
        }
      }
    }
  }
  check(cudaFree(winners));
  check(cudaFree(ids));
  check(cudaFree(scores));
  check(cudaFree(device_logits));
  std::puts("Qwen4 GPU argmax preserves FP32 order, ignores NaNs, and returns token zero for an all-NaN row");
}
