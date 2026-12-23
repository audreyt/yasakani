// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA test of the private QSA kernels.
#define launch_q4_qsa_prep test_launch_q4_qsa_prep
#define launch_q4_qsa_pointer test_launch_q4_qsa_pointer
#define launch_q4_qsa_rotg4_snap_all test_launch_q4_qsa_rotg4_snap_all
#define launch_q4_qsa_restore_all test_launch_q4_qsa_restore_all
#define launch_q4_qsa_index_select test_launch_q4_qsa_index_select
#define launch_q4_qsa_attn test_launch_q4_qsa_attn
#include "../q4_qsa_rotg4.cu"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

using namespace yskn_q4;

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

template <typename T>
struct DeviceBuffer {
  explicit DeviceBuffer(size_t count) : size(count) {
    check(cudaMalloc(&data, size * sizeof(T)));
  }
  ~DeviceBuffer() { check(cudaFree(data)); }
  void zero() { check(cudaMemset(data, 0, size * sizeof(T))); }
  void upload(const T* host) { check(cudaMemcpy(data, host, size * sizeof(T), cudaMemcpyHostToDevice)); }
  void read(T* host) const { check(cudaMemcpy(host, data, size * sizeof(T), cudaMemcpyDeviceToHost)); }
  T* data = nullptr;
  size_t size;
};

static void check_indices() {
  constexpr int start = 2047;
  constexpr int rows = 12;
  constexpr int groups = 520;
  DeviceBuffer<int32_t> pos(1), selected(rows * kQsaSelectedKeys);
  DeviceBuffer<float> scores(rows * groups);
  std::vector<float> input(scores.size);
  for (int t = 0; t < rows; ++t) {
    for (int g = 0; g < groups; ++g) input[t * groups + g] = g >= 512 ? 1.0f : 0.0f;
  }
  pos.upload(&start);
  scores.upload(input.data());
  k_qsa_idx_topk512_pdl<false><<<rows, 256>>>(scores.data, pos.data, groups, selected.data, 0);
  std::vector<int32_t> actual(selected.size);
  selected.read(actual.data());

  for (int t = 0; t < rows; ++t) {
    const int count = start + t + 1;
    std::vector<int> ranked(count / 4);
    std::iota(ranked.begin(), ranked.end(), 0);
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
      return input[t * groups + a] > input[t * groups + b];
    });
    if (ranked.size() > 512) ranked.resize(512);
    std::sort(ranked.begin(), ranked.end());
    std::array<int, kQsaSelectedKeys> expected;
    expected.fill(-1);
    for (size_t g = 0; g < ranked.size(); ++g) {
      for (int k = 0; k < 4; ++k) expected[4 * g + k] = 4 * ranked[g] + k;
    }
    for (int k = 0; k < count % 4; ++k) expected[2048 + k] = count / 4 * 4 + k;
    if (!std::equal(expected.begin(), expected.end(), actual.begin() + t * kQsaSelectedKeys)) {
      std::fprintf(stderr, "Selected keys differ at query %d\n", start + t);
      std::exit(1);
    }
  }
  std::puts("Qwen4 QSA selected keys match the CPU reference, including cutoff ties and tail padding");
}

static void check_split_boundary() {
  constexpr int start = 2050;
  constexpr int rows = 2;
  constexpr int ctx = start + rows;
  constexpr int width = 4096;
  constexpr int parts = rows * 16 * QSA_SPLITS_DECODE;
  DeviceBuffer<uint16_t> keys(2 * ctx * 256), values(keys.size);
  DeviceBuffer<float> q(rows * width), gate(q.size), output(q.size);
  DeviceBuffer<float> part_m(parts), part_l(parts), part_o(parts * 256);
  DeviceBuffer<int32_t> pos(1), selected(rows * kQsaSelectedKeys);
  keys.zero();
  q.zero();
  gate.zero();
  pos.upload(&start);
  std::vector<uint16_t> host_values(values.size, 0x3f80u);  // BF16 1.0
  for (int head = 0; head < 2; ++head) {
    std::fill_n(host_values.data() + head * ctx * 256, 256, 0x4480u);  // key 0: BF16 1024.0
  }
  values.upload(host_values.data());
  std::vector<int32_t> indices(selected.size, -1);
  indices[0] = indices[kQsaSelectedKeys] = 1;  // Sparse rows omit key 0.
  selected.upload(indices.data());
  launch_q4_qsa_attn(q.data, gate.data, keys.data, values.data, {}, selected.data,
                    pos.data, rows, ctx, part_m.data, part_l.data, part_o.data, output.data,
                    nullptr, nullptr, nullptr, nullptr, 0, nullptr, /*force_split=*/true);
  std::vector<float> actual(output.size);
  output.read(actual.data());
  const float expected[rows] = {0.5f * (1.0f + 1023.0f / (start + 1)), 0.5f};
  for (int row = 0; row < rows; ++row) {
    for (int i = 0; i < width; ++i) {
      if (!(std::abs(actual[row * width + i] - expected[row]) <= 1e-6f)) {
        std::fprintf(stderr, "Split attention chose the wrong regime at query %d\n", start + row);
        std::exit(1);
      }
    }
  }
  std::puts("Qwen4 QSA split attention preserves dense and sparse rows in the same verification batch");
}

// Two queries on either side of each eviction, plus a permanent sink. Read the
// same saved BF16 vectors and block-final predecode used by tiled attention.
struct Probe { int query; int key; };
constexpr int kProbeCount = 9;
constexpr Probe kProbes[kProbeCount] = {
    {527, 16}, {528, 16}, {598, 87}, {599, 87}, {1023, 512}, {1024, 512},
    {2047, 0}, {2050, 1539}, {2051, 1539},
};
constexpr int kProbeWords = 2 * 2 * 256;

__global__ void fetch_probe(Probe probe, Q4QsaPrefillView view, int end,
                            const uint16_t* k_dec, const uint16_t* v_dec, uint16_t* found) {
  const int head = blockIdx.x;
  const int lane = threadIdx.x;
  const int saved = qsa_saved_slot(view, probe.query, probe.key);
  const size_t base = (size_t(head) * end + probe.key) * 256;
  const uint4 k = saved >= 0 ? qsa_load_saved(view.k, view, saved, head, lane)
                            : q4_ldca_u4(reinterpret_cast<const uint4*>(k_dec + base) + lane);
  const uint4 v = saved >= 0 ? qsa_load_saved(view.v, view, saved, head, lane)
                            : q4_ldca_u4(reinterpret_cast<const uint4*>(v_dec + base) + lane);
  reinterpret_cast<uint4*>(found + head * 256)[lane] = k;
  reinterpret_cast<uint4*>(found + (2 + head) * 256)[lane] = v;
}

struct Result {
  std::vector<int32_t> selected;
  std::vector<uint16_t> kv;
  std::vector<float> attention;
  std::vector<int> attention_dispatch;
};

static Result prefill(const std::vector<float>& input, const std::vector<int>& ends, bool inline_kv = false) {
  constexpr int ctx = 2080;
  constexpr int groups = ctx / 4;
  constexpr int max_rows = 2048;
  DeviceBuffer<float> qkv(input.size()), norm(256), q(max_rows * 4096), gate(max_rows * 4096),
      iq(max_rows * 512), scores(max_rows * groups), tail(128), output(max_rows * 4096);
  DeviceBuffer<int32_t> pos(1), tail_pos(1), tail_len(1), selected(max_rows * kQsaSelectedKeys);
  DeviceBuffer<uint8_t> idx_keys(groups * 128), kp(2 * ctx * 128), vp(2 * ctx * 128);
  DeviceBuffer<float> idx_sc(groups);
  DeviceBuffer<uint64_t> ks(2 * ctx), vs(2 * ctx);
  DeviceBuffer<uint16_t> sink_k(2 * kQsaSinks * 256), sink_v(2 * kQsaSinks * 256),
      ring_k(2 * kQsaRing * 256), ring_v(2 * kQsaRing * 256),
      saved_k(2 * max_rows * 256), saved_v(2 * max_rows * 256),
      dec_k(2 * ctx * 256), dec_v(2 * ctx * 256), probe_out(kProbeCount * kProbeWords);
  DeviceBuffer<int32_t> ring_tags(kQsaRing), saved_tags(max_rows);
  const Q4RotG4Layer rotg4{true, kp.data, vp.data, ks.data, vs.data, sink_k.data, sink_v.data,
                        ring_k.data, ring_v.data, ring_tags.data, ctx};
  const std::vector<float> ones(norm.size, 1.0f);
  norm.upload(ones.data());
  qkv.upload(input.data());
  tail_pos.zero();
  tail_len.zero();
  ring_tags.zero();
  Result result;
  result.selected.resize((ctx - kQsaSelectedKeys) * kQsaSelectedKeys);
  result.attention.resize(ctx * 4096);
  result.attention_dispatch.resize(ctx);
  int start = 0;
  for (int end : ends) {
    const int rows = end - start;
    const int n_splits = rows <= 8 ? QSA_SPLITS_DECODE : QSA_SPLITS_PREFILL;
    const size_t part_count = size_t(rows) * 16 * n_splits;
    DeviceBuffer<float> part_m(part_count), part_l(part_count), part_o(part_count * 256);
    const Q4QsaPrefillView view{start, rows, saved_k.data, saved_v.data, saved_tags.data};
    pos.upload(&start);
    launch_q4_qsa_prep(qkv.data + size_t(start) * 9856, norm.data, norm.data, norm.data, norm.data,
                     pos.data, rows, ctx, 10000.0f, 1e-6f, q.data, gate.data, iq.data, nullptr, nullptr,
                     rotg4, idx_keys.data, idx_sc.data, tail.data, tail_pos.data, tail_len.data,
                     nullptr, nullptr, nullptr, nullptr, 0, nullptr, view);
    const bool sparse = end > kQsaSelectedKeys;
    if (sparse) {
      launch_q4_qsa_index_select(iq.data, idx_keys.data, idx_sc.data, pos.data, rows, groups,
                               selected.data, scores.data, nullptr, 0);
      const int first = std::max(start, kQsaSelectedKeys);
      check(cudaMemcpy(result.selected.data() + size_t(first - kQsaSelectedKeys) * kQsaSelectedKeys,
                       selected.data + size_t(first - start) * kQsaSelectedKeys,
                       size_t(end - first) * kQsaSelectedKeys * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    const bool tiled = rows >= 16 &&
        (q4_runtime_has_sm80(k_qsa_attn_prefill_tc<false>) ||
         q4_runtime_use_wmma(k_qsa_attn_prefill_wmma<false>));
    const int dispatch = tiled ? (inline_kv ? 3 : 2) : (rows <= 8 ? 0 : 1);
    std::fill_n(result.attention_dispatch.begin() + start, rows, dispatch);
    launch_q4_qsa_attn(q.data, gate.data, nullptr, nullptr, rotg4, sparse ? selected.data : nullptr,
                     pos.data, rows, ctx, part_m.data, part_l.data, part_o.data, output.data, nullptr, nullptr,
                     inline_kv ? nullptr : dec_k.data, inline_kv ? nullptr : dec_v.data, end, nullptr, false, {}, view);
    check(cudaMemcpy(result.attention.data() + size_t(start) * 4096, output.data,
                     size_t(rows) * 4096 * sizeof(float), cudaMemcpyDeviceToHost));
    // Probe-only predecode: the ordinary T<16 split path does not populate
    // dec_k/dec_v, and direct-decode attention intentionally has no scratch.
    const bool has_probe = std::any_of(kProbes, kProbes + kProbeCount,
        [&](Probe probe) { return probe.query >= start && probe.query < end; });
    if (has_probe) {
      k_qsa_rotg4_decode_all_kv<<<dim3(2, (end + 3) / 4), 128>>>(rotg4, ctx, end, dec_k.data, dec_v.data);
    }
    for (int p = 0; p < kProbeCount; ++p) {
      if (kProbes[p].query >= start && kProbes[p].query < end) {
        fetch_probe<<<2, 32>>>(kProbes[p], view, end, dec_k.data, dec_v.data, probe_out.data + p * kProbeWords);
      }
    }
    start = end;
  }
  result.kv.resize(probe_out.size);
  probe_out.read(result.kv.data());
  return result;
}

int main() {
  q4_set_pdl_mask(0);
  check_indices();
  check_split_boundary();
  std::vector<float> input(size_t(2080) * 9856);
  uint32_t seed = 1;
  for (auto& x : input) {
    seed = seed * 1664525u + 1013904223u;
    x = float(int(seed >> 24) - 128) / 128.0f;
  }
  // The reference puts the probes at chunk ends, so their predecode has
  // exactly the ring tags that a one-token update would leave.
  const Result reference = prefill(input, {512, 528, 529, 599, 600, 1024, 1025, 1536, 2048, 2051, 2052, 2080});
  for (int probe = 0; probe < kProbeCount; ++probe) {
    const uint16_t* values = reference.kv.data() + size_t(probe) * kProbeWords;
    if (std::all_of(values, values + kProbeWords, [](uint16_t x) { return x == 0; })) {
      std::fprintf(stderr, "KV probe returned only zeros for query %d, key %d\n",
                   kProbes[probe].query, kProbes[probe].key);
      return 1;
    }
  }
  const auto compare = [&](const Result& expected, const Result& candidate) {
    if (candidate.selected != expected.selected || candidate.kv != expected.kv) {
      std::fputs("QSA selected indices or fetched KV differs across chunk schedules\n", stderr);
      std::exit(1);
    }
    int compared_rows = 0;
    int dispatch_mismatch_rows = 0;
    for (int query = 0; query < 2080; ++query) {
      if (candidate.attention_dispatch[query] != expected.attention_dispatch[query]) {
        ++dispatch_mismatch_rows;
        continue;
      }
      ++compared_rows;
      for (int channel = 0; channel < 4096; ++channel) {
        const size_t i = size_t(query) * 4096 + channel;
        if (std::memcmp(&candidate.attention[i], &expected.attention[i], sizeof(float)) != 0) {
          std::fprintf(stderr,
              "QSA attention arithmetic differs despite identical selected KV and dispatch "
              "at query %d, channel %d: %a vs %a\n",
              query, channel, candidate.attention[i], expected.attention[i]);
          std::exit(1);
        }
      }
    }
    std::printf("QSA selected indices and fetched KV match; checked bitwise attention on %d same-dispatch rows, "
                "skipped %d rows whose attention dispatch differed\n",
                compared_rows, dispatch_mismatch_rows);
  };
  compare(reference, prefill(input, {512, 1024, 1536, 2048, 2080}));
  compare(reference, prefill(input, {500, 1000, 1500, 2000, 2047, 2080}));
  compare(reference, prefill(input, {500, 1000, 1500, 2000, 2051, 2080}));
  compare(reference, prefill(input, {600, 1200, 1800, 2080}, true));
  const Result tiled_reference = prefill(input, {512, 1024, 1536, 2048, 2080});
  compare(tiled_reference, prefill(input, {2048, 2080}));
  compare(tiled_reference, prefill(input, {32, 2080}));
  const Result inline_reference = prefill(input, {512, 1024, 1536, 2048, 2080}, true);
  compare(inline_reference, prefill(input, {600, 1200, 1800, 2080}, true));
  std::puts("Qwen4 QSA selected indices and fetched KV match across chunk schedules; same-dispatch attention rows were checked bitwise");
}
