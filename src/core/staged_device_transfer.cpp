#include "core/staged_device_transfer.h"
#include "core/device.h"
#include <stdexcept>

namespace infernix {
StagedDeviceTransfer::StagedDeviceTransfer(int source_device, int destination_device, std::size_t capacity)
    : source_device_(source_device), destination_device_(destination_device), host_(capacity, true) {
    const ScopedDevice bind(source_device_);
    CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
}
StagedDeviceTransfer::~StagedDeviceTransfer() {
    const ScopedDevice bind(source_device_);
    if (ready_) { (void)cudaEventDestroy(ready_); }
}
void StagedDeviceTransfer::copy(std::span<const Region> regions, cudaStream_t source, cudaStream_t destination) {
    std::size_t offset = 0;
    for (const auto& region : regions) {
        if (region.bytes > host_.size() - offset) { throw std::out_of_range("stage transfer exceeds capacity"); }
        offset += region.bytes;
    }
    {
        const ScopedDevice bind(source_device_);
        offset = 0;
        for (const auto& region : regions) {
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(host_.data()) + offset, region.source,
                                       region.bytes, cudaMemcpyDeviceToHost, source));
            offset += region.bytes;
        }
        CUDA_CHECK(cudaEventRecord(ready_, source));
    }
    {
        const ScopedDevice bind(destination_device_);
        CUDA_CHECK(cudaStreamWaitEvent(destination, ready_, 0));
        offset = 0;
        for (const auto& region : regions) {
            CUDA_CHECK(cudaMemcpyAsync(region.destination, static_cast<std::byte*>(host_.data()) + offset,
                                       region.bytes, cudaMemcpyHostToDevice, destination));
            offset += region.bytes;
        }
    }
}
} // namespace infernix
