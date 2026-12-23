# Adjust a Qwen4 KV limit between requests

This optional supervisor interface requires a single Qwen4 CUDA `serve`
process with dynamic RotG4 KV enabled (v0.7.8 or later). An unset, empty
or whitespace-only `YSKN_Q4_KV_CONTROL_FD` leaves control disabled.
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

With control enabled, `serve` consumes the variable, validates the inherited
endpoint and sets it nonblocking and close-on-exec (`FD_CLOEXEC`). It rejects
non-Qwen4 configurations before binding the HTTP port or loading weights.
The server closes the endpoint on rejection, bind failure or shutdown.
An invalid descriptor prevents startup. After setup the server also rejects
a fixed KV engine or a scheduler.

Each reply is one ASCII datagram:

* `ok CAPACITY LIMIT POSITION MAPPED_BYTES` reports the resulting state.
* `busy` means generation holds the lock. The command was not queued.
* `invalid` means the command was malformed.
* `refused` leaves the engine usable and the live prefix intact. This includes
  a limit below the live prefix or above capacity, and a pre-write reservation
  refusal (`KvReservationError`, status `-11`) after successful rollback.
* `fatal` means the engine can no longer be trusted, for example after a
  CUDA VMM unmap failure. The server closes the engine under the generation
  lock, attempts to send `fatal` and exits with status 1. Restart the server
  with a new socket pair; do not retry against that engine.

The server checks one datagram per 100 ms while enabled. Socket errors
(including `ENOBUFS`) do not stop inference or reverse a command. If a
reply is lost, check that the server is still running and ask for `status`
before relying on a limit. A lost `fatal` reply does not prevent shutdown.
