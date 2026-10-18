#include "ops/offloaded_sparse_moe/cuda/narrow_expert.h"

#include <cooperative_groups.h>

#include <stdexcept>
#include <string>

namespace infernix::ops::offloaded_moe {
namespace {

using canon::A4Block;

constexpr int kThreads = 256;

struct Workspace {
    NarrowJob* jobs; // device copy: repeatedly used descriptors must not stay across PCIe
    NarrowMailbox* command; // device-local broadcast for the cooperative worker
    A4Block* x_gate; // [job][kMaxColumns][kGateUpBlocks]
    A4Block* x_up;   // [job][kMaxColumns][kGateUpBlocks]
    A4Block* h;      // [job][kMaxColumns][kHBlocks]
};

__host__ __device__ inline Workspace carve(void* base, int jobs) {
    auto* command = static_cast<NarrowMailbox*>(base);
    auto* descriptors = reinterpret_cast<NarrowJob*>(command + 1);
    auto* p           = reinterpret_cast<A4Block*>(descriptors + jobs);
    const std::size_t x = static_cast<std::size_t>(jobs) * kMaxColumns * kGateUpBlocks;
    return {descriptors, command, p, p + x, p + 2 * x};
}

// Four doubled E2M1 codes of row r (0..15) at k = 4q..4q+3 of a unit, packed as signed bytes.
__device__ __forceinline__ int row_quad(const std::uint8_t* unit, int r, int q) {
    const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(unit + 32 * q + 4 * (r & 7));
    const int shift          = r < 8 ? 0 : 4;
    return static_cast<int>(canon::e2m1_x2_quad((word >> shift) & 0x0F0F0F0FU));
}

__device__ __forceinline__ int act_quad(const A4Block& a, int q) {
    return *reinterpret_cast<const int*>(&a.c2[4 * q]);
}

__device__ __forceinline__ void quantize_job(const NarrowJob* jobs, Workspace ws, int j) {
    const NarrowJob job = jobs[j];
    if (threadIdx.x == 0) { ws.jobs[j] = job; }
    if (job.ncols == 0) { return; }
    const std::size_t base = static_cast<std::size_t>(j) * kMaxColumns * kGateUpBlocks;
    for (int i = threadIdx.x; i < job.ncols * kGateUpBlocks; i += blockDim.x) {
        const int c = i / kGateUpBlocks, b = i % kGateUpBlocks;
        const int xc = job.columns ? job.columns[c] : c;
        const std::uint16_t* v = job.x + static_cast<std::size_t>(xc) * kHidden + 16 * b;
        ws.x_gate[base + i] = canon::quantize_a4_block(v, job.scales.input_gate);
        ws.x_up[base + i]   = job.scales.input_up == job.scales.input_gate
                                  ? ws.x_gate[base + i]
                                  : canon::quantize_a4_block(v, job.scales.input_up);
    }
}

// One CTA per (16-intermediate unit u, job): row groups 2u and 2u+1, gate rows even, up rows odd.
__device__ __forceinline__ void gate_up_job(const NarrowJob* jobs, Workspace ws, int j, int u) {
    const NarrowJob job = jobs[j];
    if (job.ncols == 0) { return; }
    __shared__ std::uint16_t y[kMaxColumns][32];
    __shared__ std::uint16_t h[kMaxColumns][16];
    __shared__ std::int64_t partial[8][kMaxColumns][32];
    const std::size_t xbase = static_cast<std::size_t>(j) * kMaxColumns * kGateUpBlocks;
    const int row = threadIdx.x % 32, part = threadIdx.x / 32;
    const bool gate = (row & 1) == 0;
    std::int64_t sums[kMaxColumns] = {};
    for (int b = part; b < kGateUpBlocks; b += 8) {
        const auto* unit = job.record + (static_cast<std::size_t>(2 * u + row / 16) * kGateUpBlocks + b) * kUnitBytes;
        const int scale = canon::e4m3_scaled(unit[128 + row % 16]);
        int weights[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) { weights[q] = row_quad(unit, row % 16, q); }
#pragma unroll
        for (int c = 0; c < kMaxColumns; ++c) {
            if (c >= job.ncols) { continue; }
            const A4Block& a = (gate ? ws.x_gate : ws.x_up)[xbase + c * kGateUpBlocks + b];
            int p = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) { p = __dp4a(weights[q], act_quad(a, q), p); }
            sums[c] += static_cast<std::int64_t>(p * scale) * a.scale_scaled;
        }
    }
#pragma unroll
    for (int c = 0; c < kMaxColumns; ++c) { partial[part][c][row] = sums[c]; }
    __syncthreads();
    if (threadIdx.x < 32 * job.ncols) {
        const int c = threadIdx.x / 32;
        std::int64_t s = 0;
#pragma unroll
        for (int p = 0; p < 8; ++p) { s += partial[p][c][row]; }
        y[c][row] = canon::a4_row_output(s, gate ? job.scales.alpha_gate : job.scales.alpha_up);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * job.ncols; i += blockDim.x) {
        const int k = i % 16, c = i / 16;
        h[c][k] = canon::swiglu_bf16(y[c][2 * k], y[c][2 * k + 1]);
    }
    __syncthreads();
    if (threadIdx.x < job.ncols) {
        const int c = threadIdx.x;
        ws.h[(static_cast<std::size_t>(j) * kMaxColumns + c) * kHBlocks + u] =
            canon::quantize_a4_block(h[c], job.scales.input_down);
    }
    __syncthreads(); // a worker CTA may immediately reuse this shared storage for another tile
}

// One CTA per (4 down row groups, job): 64 output rows for every column.
__device__ __forceinline__ void down_job(const NarrowJob* jobs, Workspace ws, int j, int tile) {
    const NarrowJob job = jobs[j];
    if (job.ncols == 0) { return; }
    const std::uint8_t* down = job.record + kGateUpBytes;
    __shared__ std::int64_t partial[4][kMaxColumns][64];
    const int row = threadIdx.x % 64, part = threadIdx.x / 64;
    const int rg = 4 * tile + row / 16;
    std::int64_t sums[kMaxColumns] = {};
    for (int b = part; b < kDownBlocks; b += 4) {
        const auto* unit = down + (static_cast<std::size_t>(rg) * kDownBlocks + b) * kUnitBytes;
        const int scale = canon::e4m3_scaled(unit[128 + row % 16]);
        int weights[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) { weights[q] = row_quad(unit, row % 16, q); }
#pragma unroll
        for (int c = 0; c < kMaxColumns; ++c) {
            if (c >= job.ncols) { continue; }
            const A4Block& a = ws.h[(static_cast<std::size_t>(j) * kMaxColumns + c) * kHBlocks + b];
            int p = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) { p = __dp4a(weights[q], act_quad(a, q), p); }
            sums[c] += static_cast<std::int64_t>(p * scale) * a.scale_scaled;
        }
    }
#pragma unroll
    for (int c = 0; c < kMaxColumns; ++c) { partial[part][c][row] = sums[c]; }
    __syncthreads();
    for (int i = threadIdx.x; i < 64 * job.ncols; i += blockDim.x) {
        const int c = i / 64;
        std::int64_t s = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) { s += partial[p][c][row]; }
        const int yc = job.output_columns ? job.output_columns[c] : c;
        job.y[static_cast<std::size_t>(yc) * kHidden + 16 * rg + row % 16] = canon::a4_row_output(s, job.scales.alpha_down);
    }
    __syncthreads();
}

__global__ void __launch_bounds__(kThreads) quantize_x_kernel(const NarrowJob* jobs, Workspace ws) {
    quantize_job(jobs, ws, blockIdx.x);
}
__global__ void __launch_bounds__(kThreads) gate_up_kernel(const NarrowJob* jobs, Workspace ws) {
    gate_up_job(jobs, ws, blockIdx.y, blockIdx.x);
}
__global__ void __launch_bounds__(kThreads) down_kernel(const NarrowJob* jobs, Workspace ws) {
    down_job(jobs, ws, blockIdx.y, blockIdx.x);
}

__device__ __forceinline__ std::uint64_t global_ns() {
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__global__ void __launch_bounds__(kThreads) worker_kernel(NarrowMailbox* mailbox, const NarrowJob* jobs,
                                                         Workspace ws) {
    const auto grid = cooperative_groups::this_grid();
    auto* host = reinterpret_cast<volatile NarrowMailbox*>(mailbox);
    auto* command = reinterpret_cast<volatile NarrowMailbox*>(ws.command);
    const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
    const std::uint64_t deadline = global_ns() + 250000000ULL;
    std::uint32_t seen = 0;
    for (;;) {
        if (leader) {
            while (host->sequence == seen && host->stop == 0 && global_ns() < deadline) {
                __nanosleep(256);
            }
            // Exit only between jobs, so the CPU may safely take over an uncompleted request
            // after running becomes zero. This bounds idle work on display/watchdog devices.
            command->stop = host->stop != 0 || global_ns() >= deadline;
            if (!command->stop) {
                __threadfence_system();
                command->sequence = host->sequence;
                command->count = host->count;
            }
        }
        grid.sync();
        if (command->stop) { break; }
        seen = command->sequence;
        const int count = command->count;
        for (int j = blockIdx.x; j < count; j += gridDim.x) { quantize_job(jobs, ws, j); }
        grid.sync();
        for (int tile = blockIdx.x; tile < count * kHBlocks; tile += gridDim.x) {
            gate_up_job(ws.jobs, ws, tile / kHBlocks, tile % kHBlocks);
        }
        grid.sync();
        constexpr int down_tiles = kDownRowGroups / 4;
        for (int tile = blockIdx.x; tile < count * down_tiles; tile += gridDim.x) {
            down_job(ws.jobs, ws, tile / down_tiles, tile % down_tiles);
        }
        // Every writer releases its mapped output before the leader publishes completion.
        __threadfence_system();
        grid.sync();
        if (leader) { host->completed = seen; }
        grid.sync();
    }
    if (leader) {
        __threadfence_system();
        host->running = 0;
    }
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { throw std::runtime_error(std::string("offloaded_moe narrow route: ") + what + ": " + cudaGetErrorString(e)); }
}

} // namespace

std::size_t narrow_workspace_bytes(int jobs) {
    return sizeof(NarrowMailbox) + static_cast<std::size_t>(jobs) *
           (sizeof(NarrowJob) + kMaxColumns * (2 * kGateUpBlocks + kHBlocks) * sizeof(canon::A4Block));
}

void launch_narrow_experts(const NarrowJob* jobs, int job_count, void* workspace, cudaStream_t stream) {
    if (job_count <= 0) { return; }
    if (job_count > 65535) { throw std::invalid_argument("offloaded_moe narrow route: too many jobs"); }
    const Workspace ws = carve(workspace, job_count);
    quantize_x_kernel<<<job_count, kThreads, 0, stream>>>(jobs, ws);
    check(cudaGetLastError(), "quantize");
    gate_up_kernel<<<dim3(kHBlocks, job_count), kThreads, 0, stream>>>(ws.jobs, ws);
    check(cudaGetLastError(), "gate/up");
    down_kernel<<<dim3(kDownRowGroups / 4, job_count), kThreads, 0, stream>>>(ws.jobs, ws);
    check(cudaGetLastError(), "down");
}

int narrow_worker_blocks() {
    int device = 0, sms = 0, cooperative = 0, active = 0;
    check(cudaGetDevice(&device), "worker device");
    check(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device), "cooperative support");
    if (!cooperative) { throw std::invalid_argument("peer experts require cooperative launch support"); }
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "worker SM count");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, worker_kernel, kThreads, 0), "worker occupancy");
    if (active < 1) { throw std::runtime_error("peer worker has no resident launch geometry"); }
    return sms * (active < 2 ? active : 2);
}

void launch_narrow_worker(NarrowMailbox* mailbox, const NarrowJob* jobs, int capacity,
                          void* workspace, int blocks, cudaStream_t stream) {
    Workspace ws = carve(workspace, capacity);
    void* args[] = {&mailbox, &jobs, &ws};
    check(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(worker_kernel), blocks, kThreads,
                                      args, 0, stream), "worker launch");
}

} // namespace infernix::ops::offloaded_moe
