# SPDX-License-Identifier: Apache-2.0
"""Scripted child for local protocol tests only. Never imported by the server."""
from __future__ import annotations

import argparse
import os
import socket
import sys
from contextlib import ExitStack


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--serve", action="store_true", required=True)
    parser.add_argument("--kv", choices=["int8"], required=True)
    parser.add_argument("--max-context", type=int, required=True)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--cancel-fd", type=int)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--notify", type=int)
    parser.add_argument("--bad-ready", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        if args.stock and (args.cancel_fd is not None or args.vision or args.cache_mib):
            parser.error("stock engine rejects extensions")
        cancel = None
        if args.cancel_fd is not None:
            cancel = stack.enter_context(socket.socket(fileno=args.cancel_fd))
            cancel.settimeout(5)
        notify = None
        if args.notify:
            notify = stack.enter_context(socket.create_connection(("127.0.0.1", args.notify), timeout=5))
        print("INFO engine=yskn_nano")
        if args.bad_ready:
            assert notify and cancel
            notify.sendall(os.getpid().to_bytes(8, "big"))
            print("READY 0 stop", flush=True)
            cancel.recv(128)
            return
        print(f"READY {args.max_context} stop", flush=True)
        last = 0
        for line in sys.stdin:
            if line == "QUIT\n":
                return
            op, limit, *flags, text = line.split()
            assert op == "GEN"
            opts = dict(word.split("=", 1) for word in flags)
            ids = [int(value) for value in text.split(",")]
            if args.stock:
                assert opts.keys() <= {"temperature", "top_p", "top_k", "seed"}
            if cancel:
                rid = int(opts["rid"])
                assert rid > last
                last = rid
            else:
                assert "rid" not in opts
            pictures = [word[4:].split(":") for word in flags if word.startswith("img=")]
            if pictures:
                assert args.vision and "cache" not in opts
                assert [int(pos) for pos, _ in pictures] == [i for i, t in enumerate(ids) if t == 256]
                assert all(bytes.fromhex(data).startswith((b"\x89PNG", b"\xff\xd8")) for _, data in pictures)
            if "cache" in opts:
                assert args.cache_mib
            script = bytes(i for i in ids if i < 256)
            if script == b"drain" and notify:
                notify.sendall(b"started")
                assert notify.recv(1) == b"x"
            if script in (b"prefill", b"decode", b"ignore") and notify:
                assert cancel
                if script == b"decode":
                    print("T 88", flush=True)
                notify.sendall(b"started")
                got = cancel.recv(128)
                assert got == str(last).encode()
                notify.sendall(b"cancelled")
                if script == b"ignore":
                    cancel.recv(128)
                print("T 89\nERR cancelled", flush=True)
                continue
            if script == b"bad":
                print("T 65\nDONE 5 1 0 0 stop", flush=True)
                continue
            if script == b"refuse":
                print("ERR private path and request data", flush=True)
                continue
            if script == b"eof":
                return
            if script == b"oversize":
                print("T " + "0" * 20000, flush=True)
                continue
            answer = "好".encode()
            if script == b"cache":
                answer = opts.get("cache", "off").encode()
            if script == b"sample":
                answer = ",".join(opts[k] for k in ("temperature", "top_p", "top_k", "seed")).encode()
            if script == b"tool":
                answer = b"!"
            if args.model:
                answer = b'[THINK]ok[/THINK]Hi[TOOL_CALLS]f[ARGS]{"a":1}'
            tokens = [*answer, 257][:int(limit)]
            for value in tokens:
                print(f"T {value}")
            reason = "stop" if tokens[-1] == 257 else "length"
            print(f"DONE {len(tokens)} {len(ids)+5*len(pictures)} 1 2 {reason} 0 0", flush=True)
        raise SystemExit("expected QUIT")


if __name__ == "__main__":
    main()
