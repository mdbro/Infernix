#pragma once

#include "core/device.h"
#include <atomic>
#include <stdexcept>

namespace infernix {
// Kernel attributes belong to a CUDA device. A process-wide once flag would leave the second
// device unconfigured. Configure's distinct lambda type identifies the kernel or kernel group.
template <class Configure>
bool initialize_current_device(Configure configure) {
    static std::atomic<std::uint64_t> initialized{0};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= 64) { throw std::runtime_error("CUDA device ordinal exceeds initialization mask"); }
    const auto bit = std::uint64_t{1} << device;
    if ((initialized.load(std::memory_order_acquire) & bit) != 0) { return true; }
    if (!configure()) { return false; }
    initialized.fetch_or(bit, std::memory_order_release);
    return true;
}
} // namespace infernix
