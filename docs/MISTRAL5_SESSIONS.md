# Nano session controls

`yskn_nano --serve` serializes these line commands with `GEN`. They are
operator commands, not HTTP endpoints. Every success prints one `STATUS`
line with startup capacity, current limit, sleep state, expert slots on the
first card (-1 if unavailable) and the engine's own pool accounting. A token
limit is not a physical allocation or a guarantee of available VRAM.

| Command | Effect between requests |
| --- | --- |
| `STATUS` | Inspect without allocating. |
| `LIMIT N` | Require 1 ≤ N ≤ startup `--max-context`. Shrinking trims excess backing. Raising the ceiling does not reserve pages. |
| `RESERVE N` | Preflight mapping through position N within the limit. Basalt may lend expert slots to KV or refuse the request. |
| `TRIM` | Drop KV backing and ask the expert tier to reclaim room. |
| `SLEEP` | Trim KV and lend expert slots. Generation stays disabled until `WAKE`. This is not model unload. |
| `WAKE` | Reclaim expert slots as memory permits. |

`--idle-context N` also trims after a generation exceeding N positions.
The default leaves the high-water allocation alone. With `0`, every turn
can trade all its KV pages back to the tier. Physical release depends on
VMM support and allocation granularity. Returning pages to the tier can
improve expert residency without decreasing the driver memory counter.
`TRIM` cannot release weights, fixed scratch, or another process's memory.

On a limit reduction, one large driver allocation cannot necessarily be
partially unmapped. The worker drops it at the idle boundary and warms at
most the smaller of the limit and prior usage. A refused rewarm leaves
pages lazy; it does not invalidate the host checkpoint. A fixed allocation
on hardware without CUDA VMM cannot be reclaimed this way.

Build `test_nano_runtime` and run it without a GPU. Its `--serve` mode
exercises the same protocol against a deterministic host ModelSession;
it is not a benchmark or a substitute for measuring the real card.

## Carry a text prefix across calls

For a trusted single-user worker start with `--cache-mib 1024` (default 0).
Pass `cache=projectA` before the IDs in each `GEN`. Only the same key and
an exact token prefix can hit. The last prompt token is always re-evaluated.
A matching prefix is copied back from RAM; only the suffix is prefilled.
`STATUS` reports the saved token count. `FORGET` releases the one in-memory
checkpoint. `TRIM` and `SLEEP` do not discard it.

The payload budget covers token IDs, model cells and recurrent state. If a
prefix does not fit it is not saved. A new snapshot replaces the previous
one; there is no disk persistence or implicit reuse without a key. The key
is an isolation hint, not authentication. Do not share this worker between
untrusted clients. A restored prefix can change subsequent expert placement,
so use `--diag-tier-frozen` for numerical comparisons.
