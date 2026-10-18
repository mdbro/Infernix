#pragma once

// GPU narrow route of offloaded_sparse_moe (docs/maintainer/qwen3_8-flash-next-design.md §8.5,
// §16.2): routed experts with n <= 8 token columns, computed from `nvfp4_expert_rg16_v1` records
// with the canonical W4A4 arithmetic. The output bits equal the CPU engine's
// (cpu/w4a4_expert.h) for every record, scale and input.
//
// A portable sm_86/sm_120a implementation. CTAs partition the K blocks and reduce exact int64
// sums before the canonical rounding boundaries. It needs neither PDL nor FP4 tensor cores.

#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::offloaded_moe {

// One routed expert of one layer call. Device pointers; x and y are [ncols][kHidden] BF16.
struct NarrowJob {
    const std::uint8_t* record; // a cache frame, a staging frame, or mapped host memory
    ExpertScales scales;
    const std::uint16_t* x;
    std::uint16_t* y;
    int ncols; // 1..kMaxColumns
    // Optional compact input-column mapping. Null uses contiguous x columns. The mapping has
    // ncols entries in device memory and remains live until the call completes.
    const std::int32_t* columns = nullptr;
    // Optional destination columns (e.g. original routed slots after expert grouping).
    const std::int32_t* output_columns = nullptr;
};

// Device workspace bytes for `jobs` jobs: A4 x for gate and up, and A4 h.
std::size_t narrow_workspace_bytes(int jobs);

// Runs `jobs` jobs (an array in device memory) on `stream`. `workspace` holds
// narrow_workspace_bytes(jobs) bytes of device memory.
void launch_narrow_experts(const NarrowJob* jobs, int job_count, void* workspace, cudaStream_t stream);

// One request at a time from the CPU service. The caller publishes descriptors/count before
// sequence, and consumes outputs only after completed matches. running becomes zero after the
// worker drains and exits; a request not completed by then must be computed by the CPU.
struct alignas(64) NarrowMailbox {
    std::uint32_t sequence = 0;
    std::uint32_t completed = 0;
    std::uint32_t running = 0;
    std::uint32_t stop = 0;
    std::int32_t count = 0;
};

// Cooperative resident grid, bounded to 250 ms plus the final job. Launch and join only at
// primary-round boundaries: the CPU responder itself must never enter the CUDA API.
int narrow_worker_blocks();
void launch_narrow_worker(NarrowMailbox* mailbox, const NarrowJob* jobs, int capacity,
                          void* workspace, int blocks, cudaStream_t stream);

} // namespace infernix::ops::offloaded_moe
