#pragma once

#include "core/arena.h"
#include <cuda_runtime_api.h>
#include <span>

namespace infernix {

// A stream-ordered device boundary through portable pinned storage. The caller joins the
// destination back into the source's ordering before reusing this buffer. Both streams may
// participate in one capture; every event wait follows a record in that same invocation.
class StagedDeviceTransfer {
public:
    struct Region { const void* source; void* destination; std::size_t bytes; };
    StagedDeviceTransfer(int source_device, int destination_device, std::size_t capacity);
    ~StagedDeviceTransfer();
    StagedDeviceTransfer(const StagedDeviceTransfer&) = delete;
    StagedDeviceTransfer& operator=(const StagedDeviceTransfer&) = delete;
    void copy(std::span<const Region> regions, cudaStream_t source, cudaStream_t destination);
private:
    int source_device_, destination_device_;
    PinnedHostBuffer host_;
    cudaEvent_t ready_ = nullptr;
};

} // namespace infernix
