#include "core/staged_device_transfer.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace infernix;
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) { return 77; }
    try {
        DeviceContext primary(0);
        DeviceBuffer input(100 * 1024), output(input.bytes);
        StagedDeviceTransfer to_peer(0, 1, input.bytes), to_primary(1, 0, input.bytes);
        DeviceBuffer peer;
        cudaStream_t secondary = nullptr;
        {
            const ScopedDevice bind(1);
            peer = DeviceBuffer(input.bytes);
            CUDA_CHECK(cudaStreamCreateWithFlags(&secondary, cudaStreamNonBlocking));
        }
        const auto body = [&] {
            const StagedDeviceTransfer::Region a[] = {{input.p, peer.p, input.bytes}};
            const StagedDeviceTransfer::Region b[] = {{peer.p, output.p, input.bytes}};
            to_peer.copy(a, primary.stream, secondary);
            to_primary.copy(b, secondary, primary.stream);
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        std::vector<std::uint32_t> expected(input.bytes / 4), got(expected.size());
        for (int pass = 0; pass < 8; ++pass) {
            for (std::size_t i = 0; i < expected.size(); ++i) { expected[i] = i * 31337U + pass; }
            input.copy_from_host(expected.data(), input.bytes);
            if (pass == 1) { definition.capture(primary.stream, body); graph.instantiate(definition); }
            if (pass == 0 || pass == 5) { body(); } else { graph.launch(primary.stream); }
            primary.synchronize(); output.copy_to_host(got.data(), output.bytes);
            if (got != expected) { throw std::runtime_error("stage transfer changed bytes"); }
            // A commit records the same cross-device events eagerly between captured rounds.
            to_peer.copy({}, primary.stream, secondary);
            to_primary.copy({}, secondary, primary.stream);
            primary.synchronize();
        }
        graph.reset(); definition.reset();
        {
            const ScopedDevice bind(1);
            peer = DeviceBuffer{}; CUDA_CHECK(cudaStreamDestroy(secondary));
        }
        std::puts("stage transfer: eager, multi-device capture, replay and interleaved eager joins exact");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
