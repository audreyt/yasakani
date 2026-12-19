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

Build `test_nano_runtime` and run it without a GPU. Its `--serve` mode
exercises the same protocol against a deterministic host ModelSession;
it is not a benchmark or a substitute for measuring the real card.
