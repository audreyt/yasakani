// SPDX-License-Identifier: Apache-2.0
#include "prefix.hpp"
#include "basalt/core/checkpoint_transfer.hpp"

namespace yskn::nano {
void snapshot_out(const basalt::core::RunningState& state, uint8_t* bytes) {
    std::string err;
    if (!basalt::core::running_copy_out(state, bytes, err)) throw std::runtime_error(err);
}
void snapshot_in(const basalt::core::RunningState& state, const uint8_t* bytes) {
    std::string err;
    if (!basalt::core::running_copy_in(state, bytes, err)) throw std::runtime_error(err);
}
}  // namespace yskn::nano
