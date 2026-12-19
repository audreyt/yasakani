# Adjust a Qwen4 KV limit between requests

This optional supervisor interface requires a single Qwen4 CUDA `serve`
process with dynamic RotG4 KV enabled (PR #122). It is off by default.
There is no HTTP route, named socket, extra thread or automatic policy.

On Unix, start the server with one end of an anonymous datagram pair.
The supervisor keeps the other end private. For example, with `command`
set to your usual `yasakani serve` argument list:

```python
import os
import socket
import subprocess

parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
with child:
    fd = child.fileno()
    env = dict(os.environ, YSKN_Q4_DYNAMIC_KV="1", YSKN_Q4_KV_CONTROL_FD=str(fd))
    process = subprocess.Popen(command, env=env, pass_fds=(fd,))

# After the server is ready, send one command at a time.
parent.settimeout(2)
parent.send(b"status")
print(parent.recv(128))
parent.send(b"limit 131072")
print(parent.recv(128))
```

Keep `parent` open until done, then close it and shut down the server as
usual. Do not give the descriptor to untrusted processes. Send ASCII without
a newline. `status` reads the current state. `limit N` takes a positive
decimal token count up to the original capacity (no leading zeros). Setting
the limit trims unused backing to the live prefix. Use `limit` with the
original capacity to allow growth again; this does not preallocate memory.

The reply is `ok CAPACITY LIMIT POSITION MAPPED_BYTES`, `busy` (generation
lock held), `invalid` (bad command), or `refused` (engine error, including
a limit below the live prefix). A busy command is not queued for retry.
The server checks one datagram per 100 ms while enabled. A lost reply is
not proof that a limit was rejected: ask for `status` before relying on it.
An invalid descriptor, a fixed engine, or a scheduler prevents startup.
