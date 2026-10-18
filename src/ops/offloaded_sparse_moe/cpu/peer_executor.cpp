#include "ops/offloaded_sparse_moe/cpu/peer_executor.h"

#include "core/arena.h"
#include "core/device.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>

namespace infernix::ops::offloaded_moe {

struct PeerExpertExecutor::Impl {
    Source source;
    PinnedHostBuffer jobs{sizeof(NarrowJob) * kMaxCpuJobs, true};
    PinnedHostBuffer columns{sizeof(std::int32_t) * kMaxCpuJobs * kMaxColumns, true};
    PinnedHostBuffer mailbox{sizeof(NarrowMailbox), true};
    DeviceBuffer workspace;
    cudaStream_t stream = nullptr;
    int blocks = 0;
    std::uint32_t sequence = 0;
    bool pending = false;
    bool launched = false;

    explicit Impl(Source s) : source(s) { std::memset(mailbox.data(), 0, mailbox.size()); }
    volatile NarrowMailbox* control() const {
        return static_cast<volatile NarrowMailbox*>(mailbox.data());
    }
    ~Impl() {
        control()->stop = 1;
        const ScopedDevice bind(source.device);
        if (stream) { (void)cudaStreamSynchronize(stream); (void)cudaStreamDestroy(stream); }
        workspace = DeviceBuffer{};
    }
};

PeerExpertExecutor::PeerExpertExecutor(Source source) {
    if (source.device < 0 || source.experts_per_layer < 1 || !source.frames ||
        !source.frame_base || source.record_stride < kRecordBytes) {
        throw std::invalid_argument("peer experts: incomplete source");
    }
    const ScopedDevice bind(source.device);
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, source.device));
    if (!((props.major == 8 && props.minor == 6) || (props.major == 12 && props.minor == 0))) {
        throw std::invalid_argument("peer experts: supported secondary devices are sm_86 and sm_120");
    }
    impl_ = std::make_unique<Impl>(source);
    auto& p = *impl_;
    p.workspace = DeviceBuffer(narrow_workspace_bytes(kMaxCpuJobs));
    CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
    p.blocks = narrow_worker_blocks();
    // Load the worker before either device can enter a graph waiting for the host service.
    p.control()->stop = 1;
    launch_narrow_worker(static_cast<NarrowMailbox*>(p.mailbox.data()),
                         static_cast<const NarrowJob*>(p.jobs.data()), kMaxCpuJobs,
                         p.workspace.p, p.blocks, p.stream);
    CUDA_CHECK(cudaStreamSynchronize(p.stream));
}

PeerExpertExecutor::~PeerExpertExecutor() = default;

void PeerExpertExecutor::begin_round() {
    auto& p = *impl_;
    if (p.pending) { throw std::logic_error("peer experts: round begins with pending work"); }
    if (p.launched && p.control()->running != 0) { return; }
    const ScopedDevice bind(p.source.device);
    if (p.launched) { CUDA_CHECK(cudaStreamSynchronize(p.stream)); }
    std::memset(p.mailbox.data(), 0, p.mailbox.size());
    p.sequence = 0;
    p.control()->running = 1;
    std::atomic_thread_fence(std::memory_order_release);
    launch_narrow_worker(static_cast<NarrowMailbox*>(p.mailbox.data()),
                         static_cast<const NarrowJob*>(p.jobs.data()), kMaxCpuJobs,
                         p.workspace.p, p.blocks, p.stream);
    p.launched = true;
}

void PeerExpertExecutor::end_round() {
    auto& p = *impl_;
    if (!p.launched) { return; }
    p.control()->stop = 1;
    const ScopedDevice bind(p.source.device);
    CUDA_CHECK(cudaStreamSynchronize(p.stream));
    p.launched = false;
    p.pending = false;
}

bool PeerExpertExecutor::resident(int layer, int expert) const noexcept {
    const auto& s = impl_->source;
    return s.frames[static_cast<std::size_t>(layer) * s.experts_per_layer + expert] >= 0;
}

bool PeerExpertExecutor::submit(int layer, const std::uint16_t* mapped_x, std::span<const Job> jobs) {
    auto& p = *impl_;
    if (p.pending || jobs.empty() || jobs.size() > kMaxCpuJobs) {
        throw std::invalid_argument("peer experts: invalid or overlapping submission");
    }
    // No CUDA calls in this method or finish(): the primary graph may hold a driver lock while
    // waiting for this service. The round owner starts the bounded worker before that graph.
    if (p.control()->running == 0) { return false; }
    auto* target = static_cast<NarrowJob*>(p.jobs.data());
    auto* columns = static_cast<std::int32_t*>(p.columns.data());
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const auto& job = jobs[j];
        if (!resident(layer, job.expert) || job.columns < 1 || job.columns > kMaxColumns) {
            throw std::invalid_argument("peer experts: nonresident expert or invalid width");
        }
        const auto frame = p.source.frames[static_cast<std::size_t>(layer) * p.source.experts_per_layer + job.expert];
        auto* mapping = columns + j * kMaxColumns;
        std::copy_n(job.input_columns, job.columns, mapping);
        target[j] = {.record = p.source.frame_base + static_cast<std::size_t>(frame) * p.source.record_stride,
                     .scales = job.scales, .x = mapped_x, .y = job.output,
                     .ncols = job.columns, .columns = mapping};
    }
    p.control()->count = static_cast<std::int32_t>(jobs.size());
    std::atomic_thread_fence(std::memory_order_release);
    p.control()->sequence = ++p.sequence;
    p.pending = true;
    return true;
}

std::size_t PeerExpertExecutor::device_bytes() const noexcept { return impl_->workspace.bytes; }

bool PeerExpertExecutor::finish(volatile std::uint32_t* heartbeat, std::uint32_t& beat) {
    auto& p = *impl_;
    if (!p.pending) { return false; }
    while (p.control()->completed != p.sequence && p.control()->running != 0) { *heartbeat = ++beat; }
    std::atomic_thread_fence(std::memory_order_acquire);
    p.pending = false;
    return p.control()->completed == p.sequence;
}

} // namespace infernix::ops::offloaded_moe
