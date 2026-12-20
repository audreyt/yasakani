# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = ["regex", "jinja2"]
# ///
# How to run: python3 tools/nano/serve.py --engine BIN --model PACK --basalt DIR --port 0
"""Start one yskn_nano worker and a loopback-only HTTP listener."""
from __future__ import annotations

import argparse
import signal
import sys
import threading
from contextlib import closing
from pathlib import Path
from types import FrameType

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "nano"

from .nano_codec import Codec
from .nano_http import LOOPBACK, Server
from .nano_request import Policy
from .nano_worker import Worker, WorkerError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--basalt", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--cancel", action="store_true", help="require native --cancel-fd and rid support")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--cache-mib", type=int, default=0)
    parser.add_argument("--max-context", type=int, default=32768)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or not 1024 <= args.max_context <= 1048576 or not 0 <= args.cache_mib <= 65536:
        parser.error("invalid port, context or cache size")
    engine = args.engine.resolve(strict=True)
    pack = args.model.resolve(strict=True)
    policy = Policy(args.max_context, args.vision, args.cache_mib, cancel=args.cancel)
    codec = Codec.load(args.basalt.resolve(strict=True), pack)
    stopping = threading.Event()

    def stop(signum: int, frame: FrameType | None) -> None:
        stopping.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        worker = Worker([str(engine), "--model", str(pack)], policy, stopping)
    except (WorkerError, OSError) as exc:
        parser.error(f"worker startup failed ({exc}); check the engine and pack. "
                     "For stock v0.7.8 omit --cancel, --cache-mib and --vision.")
    with closing(worker), Server(args.port, worker, codec) as server:
        server.timeout = 0.2
        print(f"Listening on http://{LOOPBACK}:{server.server_address[1]}", flush=True)
        while not stopping.is_set():
            server.handle_request()


if __name__ == "__main__":
    main()
