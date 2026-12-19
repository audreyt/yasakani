// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/un.h>

namespace yskn::nano {
// One serial producer, one consumer, one active ID. A late disconnect
// from a previous turn must never abort a subsequent request.
inline void check_cancel_fd(int fd) {
    int type = 0;
    socklen_t len = sizeof type;
    sockaddr_un peer{};
    socklen_t n = sizeof peer;
    if (fd < 3 || getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &len) != 0 || type != SOCK_DGRAM ||
        getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &n) != 0 || peer.sun_family != AF_UNIX)
        throw std::invalid_argument("--cancel-fd requires a connected Unix datagram socket");
}

inline bool cancelled(int fd, uint64_t id) {
    if (fd < 0 || !id) return false;
    for (int i = 0; i < 64; ++i) {
        char bytes[21];  // Too large for any valid uint64_t including a trailing byte.
        const auto n = recv(fd, bytes, sizeof bytes, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            if (errno == EINTR) continue;
            throw std::runtime_error("cancel socket failed");
        }
        if (!n || n == sizeof bytes) continue;
        uint64_t value = 0;
        const auto [end, ec] = std::from_chars(bytes, bytes + n, value);
        if (ec == std::errc{} && end == bytes + n && value == id) return true;
    }
    return false;
}
}  // namespace yskn::nano
