#include "models/qwen4_exp/program/peer_experts.h"
#include "models/qwen4_exp/program/expert_residency.h"
#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::qwen4_exp {

PeerExperts::PeerExperts(int device, std::size_t capacity_bytes, const TextConfig& c,
                         std::vector<const std::uint8_t*> banks, std::size_t stride)
    : device_(device), layers_(c.num_hidden_layers), experts_(c.moe.experts), top_k_(c.moe.top_k),
      stride_(stride), banks_(std::move(banks)), table_(layers_ * experts_ * sizeof(std::int32_t), true),
      primary_table_(table_.size()), seen_(experts_, 0), owned_(layers_ * experts_, 0) {
    if (banks_.size() != layers_ || std::any_of(banks_.begin(), banks_.end(), [](auto p) { return !p; })) {
        throw std::invalid_argument("peer experts require the full host expert banks");
    }
    std::fill_n(static_cast<std::int32_t*>(table_.data()), layers_ * experts_, -1);
    primary_table_.copy_from_host(table_.data(), table_.size());
    const ScopedDevice bind(device_);
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device_));
    if (!((props.major == 8 && props.minor == 6) || (props.major == 12 && props.minor == 0))) {
        throw std::invalid_argument("peer experts require an sm_86 or sm_120 secondary device");
    }
    std::size_t available = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&available, &total));
    constexpr std::size_t reserve = 1ULL << 30;
    available = available > reserve ? available - reserve : 0;
    if (capacity_bytes != 0 && capacity_bytes > available) {
        throw std::invalid_argument("peer expert cache exceeds free secondary VRAM minus 1 GiB reserve");
    }
    frame_count_ = std::min<std::size_t>((capacity_bytes ? capacity_bytes : available) / stride_, layers_ * experts_);
    if (frame_count_ == 0) { throw std::invalid_argument("peer expert cache has no usable frames"); }
    frames_ = DeviceBuffer(frame_count_ * stride_);
    policy_ = std::make_unique<expert_cache::LfruPolicy>(layers_ * experts_, frame_count_, 8192);
    for (std::uint32_t i = 0; i < frame_count_; ++i) { free_.push_back(i); }
    try {
        CUDA_CHECK(cudaStreamCreateWithFlags(&refill_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
        executor_ = std::make_unique<ops::offloaded_moe::PeerExpertExecutor>(
            ops::offloaded_moe::PeerExpertExecutor::Source{
                .device = device_, .experts_per_layer = static_cast<int>(experts_),
                .frames = static_cast<const std::int32_t*>(table_.data()),
                .frame_base = static_cast<const std::uint8_t*>(frames_.p), .record_stride = stride_});
    } catch (...) {
        if (ready_) { (void)cudaEventDestroy(ready_); }
        if (refill_) { (void)cudaStreamDestroy(refill_); }
        frames_ = DeviceBuffer{};
        throw;
    }
}

PeerExperts::~PeerExperts() {
    const ScopedDevice bind(device_);
    if (refill_) { (void)cudaStreamSynchronize(refill_); }
    executor_.reset();
    if (ready_) { (void)cudaEventDestroy(ready_); }
    if (refill_) { (void)cudaStreamDestroy(refill_); }
    frames_ = DeviceBuffer{};
}

void PeerExperts::before_round(cudaStream_t primary_stream, const std::int32_t* primary_frames) {
    auto* table = static_cast<std::int32_t*>(table_.data());
    {
        const ScopedDevice bind(device_);
        if (!pending_.empty()) {
            const auto result = cudaEventQuery(ready_);
            if (result == cudaSuccess) {
                for (const auto load : pending_) { table[load.key] = static_cast<std::int32_t>(load.frame); }
                pending_.clear();
                dirty_ = true;
            } else if (result != cudaErrorNotReady) { CUDA_CHECK(result); }
        }
    }
    // The primary may have admitted an expert while its secondary copy was in flight. Remove
    // duplicates only after that copy finishes, when the frame can safely be reused.
    duplicates_.clear();
    for (auto key : policy_->residents()) {
        if (table[key] >= 0 && primary_frames[key] >= 0) { duplicates_.push_back(key); }
    }
    for (auto key : duplicates_) {
        free_.push_back(static_cast<std::uint32_t>(table[key]));
        table[key] = -1;
        policy_->evict(key);
        owned_[key] = 0;
        dirty_ = true;
    }
    if (dirty_) {
        CUDA_CHECK(cudaMemcpyAsync(primary_table_.p, table, table_.size(), cudaMemcpyHostToDevice, primary_stream));
        // The host table must stay unchanged until the upload has consumed it. It changes next
        // only after the primary round using this stream has completed.
        dirty_ = false;
    }
    executor_->begin_round();
}

void PeerExperts::after_round(const std::int32_t* routes, std::size_t route_stride, int columns,
                              const ExpertResidency& primary, std::span<const std::uint8_t> live) {
    executor_->end_round();
    const ScopedDevice bind(device_);
    auto* table = static_cast<std::int32_t*>(table_.data());
    const bool can_load = pending_.empty();
    const expert_cache::LfruPolicy::Admissible admissible = [&](std::uint32_t key) {
        return !primary.assigned(key);
    };
    const expert_cache::LfruPolicy::Admissible evictable = [&](std::uint32_t key) { return table[key] >= 0; };
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        group_.clear();
        const auto* ids = routes + layer * route_stride;
        for (std::size_t i = 0; i < static_cast<std::size_t>(columns) * top_k_; ++i) {
            if (!live.empty() && !live[i / top_k_]) { continue; }
            const auto expert = static_cast<std::uint32_t>(ids[i]);
            if (expert >= experts_ || seen_[expert]) { continue; }
            seen_[expert] = 1;
            group_.push_back(layer * experts_ + expert);
        }
        for (auto key : group_) { seen_[key % experts_] = 0; }
        policy_->step(group_, step_, can_load ? 1 : 0, &admissible, &evictable);
        for (auto key : step_.victims) {
            if (table[key] < 0) { throw std::logic_error("peer cache evicted an unpublished frame"); }
            free_.push_back(static_cast<std::uint32_t>(table[key]));
            table[key] = -1;
            owned_[key] = 0;
            dirty_ = true;
        }
        for (auto key : step_.admitted) {
            if (free_.empty()) { throw std::logic_error("peer cache exhausted its physical frames"); }
            const auto frame = free_.back();
            free_.pop_back();
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(frames_.p) + frame * stride_,
                                       banks_[key / experts_] + (key % experts_) * stride_, stride_,
                                       cudaMemcpyHostToDevice, refill_));
            pending_.push_back({key, frame});
            owned_[key] = 1;
            ++promotions_;
        }
    }
    if (can_load && !pending_.empty()) { CUDA_CHECK(cudaEventRecord(ready_, refill_)); }
}

} // namespace infernix::models::qwen4_exp
