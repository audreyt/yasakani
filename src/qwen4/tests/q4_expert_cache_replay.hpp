// SPDX-License-Identifier: Apache-2.0
// Deterministic routes, not model traces. Time the real T=1 path from router IDs to the combined expert output.
#pragma once

namespace {
enum class Trace { Hot, Scan, Shift, Random };
constexpr int steps = 128;

std::vector<uint32_t> make_routes(Trace trace) {
  std::vector<uint32_t> route;
  std::mt19937 rng(1482);
  for (int t = 0; t < steps; ++t) {
    int first = 0;
    if (trace == Trace::Scan && t % 4 == 3) first = 8 + 8 * ((t / 4) % 31);
    if (trace == Trace::Shift) first = 8 * (t / 8);
    for (int l = 0; l < 2; ++l) {
      if (trace == Trace::Random) first = 8 * (rng() % 32);
      for (int i = 0; i < 8; ++i) route.push_back(first + i);
    }
  }
  return route;
}

struct Replay {
  Fixture fixture;
  cudaGraphExec_t exec{};
  cudaEvent_t start{}, stop{};
  int window;
  Replay(Trace trace, const char* setting) : fixture(setting, false), window(std::atoi(setting)) {
    auto& f = fixture;
    const auto* ids = f.upload(make_routes(trace));
    // Initialize dispatch before capture.
    warm(f);
    gpu(cudaEventCreate(&start));
    gpu(cudaEventCreate(&stop));
    gpu(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
    for (int t = 0; t < steps * 2; ++t) {
      const auto& w = f.layers[t % 2].moe_lnord;
      launch_q4_xcache_resolve_fill(f.cache, t % 2, ids + 8 * t, f.stream);
      launch_q4_moe_lnord_fused9(f.input, ids + 8 * t, f.weights, w, nullptr, nullptr, f.out,
                                1, 8, false, f.ws, f.stream);
    }
    cudaGraph_t g{};
    gpu(cudaStreamEndCapture(f.stream, &g));
    gpu(cudaGraphInstantiate(&exec, g, 0));
    gpu(cudaGraphDestroy(g));
    gpu(cudaGraphLaunch(exec, f.stream));
    gpu(cudaStreamSynchronize(f.stream));
  }
  ~Replay() {
    cudaGraphExecDestroy(exec);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
  void measure(const char* label) {
    auto& f = fixture;
    const auto before = f.stats();
    gpu(cudaEventRecord(start, f.stream));
    gpu(cudaGraphLaunch(exec, f.stream));
    gpu(cudaEventRecord(stop, f.stream));
    gpu(cudaEventSynchronize(stop));
    const auto after = f.stats();
    const auto hits = after[0] - before[0], misses = after[1] - before[1], bypass = after[3] - before[3];
    check(hits + misses == steps * 16 && bypass <= misses, "graph replay accounting");
    float ms = 0;
    gpu(cudaEventElapsedTime(&ms, start, stop));
    std::printf("replay,%s,%d,%llu,%llu,%llu,%.4f\n",
                label, window, hits, misses - bypass, bypass, ms * 1000 / (steps * 2));
  }
};

int benchmark() {
  std::puts("record,trace,window,hits,fills,bypasses,us_per_layer");
  for (const auto& item : {std::make_pair(Trace::Hot, "hot"), {Trace::Scan, "scan"},
                           {Trace::Shift, "shift"}, {Trace::Random, "random"}}) {
    Replay baseline(item.first, "0"), filtered(item.first, "8");
    for (int i = 0; i < 8; ++i) {
      (i % 2 ? baseline : filtered).measure(item.second);
      (i % 2 ? filtered : baseline).measure(item.second);
    }
  }
  return 0;
}
}  // namespace
