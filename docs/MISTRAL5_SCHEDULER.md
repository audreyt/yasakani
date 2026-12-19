# Nano: adaptive draft depth

Set `YSKN_NANO_ADAPTIVE=1` for the [single-stream Nano executable](MISTRAL5_NANO.md).
For example, with `PACK` pointing at the model:

```sh
YSKN_NANO_ADAPTIVE=1 build-nano/bin/yskn_nano --model "$PACK" --prompt 'What is 37 times 19?'
```

The switch is read once per `generate` call, including in `--serve`. Only the exact
value `1` enables it. Otherwise Nano keeps the original policy: try the full history
proposal, skip lookup once after two consecutive copies accepting fewer than two
drafts, and request up to three MTP steps when there is no copy.

## What changes

The first draw is still target-only. After that, `Schedule` prices a history
continuation first. If there is no match or the chosen copy length is zero,
it prices MTP. Both compete against a single target draw, not against each other.
History can supply 15 tokens in addition to the anchor. MTP is limited to three,
the session's draft capacity and the remaining room after the anchor.
Depth zero skips **both** `draft_begin` and `draft_end`. The existing joint
confidence cutoff of 0.20 can shorten verification after MTP runs.

Each source keeps separate estimates for this request:

- For each requested position `i` starting at 1, track how often the target
  kept at least `i` drafts. A step that was paid for but filtered out by
  confidence added no tokens. Positions beyond the requested depth get no update.
- Time the whole window through `decode_kept` (proposal and verification, not
  output or logging). For depth `d`, the cost sample per step is
  `(window_ms / plain_ms - 1) / d`, bounded to `[0.05, 2]` to limit the effects
  of timing noise and graph capture. Start at 0.25 with full prefix reach.
  Both estimates give each new sample 25% weight.
- Score a depth by `(1 + sum of prefix reaches) / (1 + depth * step_cost)`.
  Use running minima of the reaches: a later position cannot be more likely
  than an earlier one. The anchor scores 1. Ties favor less work.
- On every eighth consecutive opportunity where a source would shrink or
  skip, try its full available depth to detect recovery. Plain windows refresh
  the time baseline; after 31 MTP launches without a plain window, the next
  fallback refreshes it too. A productive copy is never interrupted for this.
  Use the minimum of the first three positive plain timings, then a 25% moving
  average. No timing or acceptance state persists into the next request.

The target still draws every output. `verified` stops at the first correction
or EOS, and the sampler counter advances only by the number emitted. `--draft-log`
still reports **verified rows**, not MTP steps requested before filtering.

## Stop a long read

Cancellation is independent of adaptive drafting. Launch `--serve` with
one end of a connected Unix datagram socket pair (`--cancel-fd FD`).
Give each `GEN` a distinct nonzero `rid=NUMBER` before the token IDs.
Send just that ID in decimal ASCII on the other end to cancel it.
The reader checks between Basalt prefill chunks and verification windows,
not inside an active GPU operation. Drain through `ERR cancelled` (or `DONE`
if the reply already completed) before sending another command. Packets
for old IDs cannot cancel the next generation.

## Checking the policy

```sh
c++ -std=c++20 -O2 src/mistral5/tests/test_window.cpp -o /tmp/test-nano-window
/tmp/test-nano-window
c++ -std=c++20 -O2 -I"$CORE/include" src/mistral5/tests/test_runtime.cpp src/mistral5/decode.cpp -o /tmp/test-nano-runtime
/tmp/test-nano-runtime
```

Use the Basalt source path `CORE` from the build instructions for the runtime
test. It runs the real request loop against a host session and a socket pair.
The window tests supply synthetic times, not wall-clock thresholds. They exercise
legacy selection, depth caps, equally accepted but differently priced windows,
rejection, recovery, isolation and long periodic records. They do not measure
GPU throughput. The linear cost estimate can miss changes in routing or context
length, and timing can change window boundaries between runs. For a device
comparison use the same prompts, seeds and pack with the switch unset and set;
check IDs including EOS with fixed expert placement separately from speed runs.
