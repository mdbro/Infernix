#pragma once

#include "core/arena.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/program/expert_cache/expert_cache.h"
#include "ops/offloaded_sparse_moe/cpu/peer_executor.h"

#include <memory>
#include <span>
#include <vector>

namespace infernix::models::qwen4_exp {

class ExpertResidency;

// Program-owned complementary cache. All policy and table writes happen between primary
// rounds, after the miss service has finished its secondary work. A refill stays unpublished
// until its event completes. Primary CUDA Graphs borrow the stable primary_table address.
class PeerExperts {
public:
    PeerExperts(int device, std::size_t capacity_bytes, const TextConfig& config,
                std::vector<const std::uint8_t*> banks, std::size_t stride);
    ~PeerExperts();
    PeerExperts(const PeerExperts&) = delete;
    PeerExperts& operator=(const PeerExperts&) = delete;
    ops::offloaded_moe::PeerExpertExecutor* executor() const noexcept { return executor_.get(); }
    const std::int32_t* primary_table() const noexcept { return static_cast<const std::int32_t*>(primary_table_.p); }
    std::size_t device_bytes() const noexcept { return frames_.bytes + executor_->device_bytes(); }
    std::size_t frames() const noexcept { return frame_count_; }
    std::uint64_t promotions() const noexcept { return promotions_; }
    const std::uint8_t* ownership() const noexcept { return owned_.data(); }
    std::size_t assigned_frames() const noexcept { return policy_->resident_count(); }
    void before_round(cudaStream_t primary_stream, const std::int32_t* primary_frames);
    void after_round(const std::int32_t* routes, std::size_t stride, int columns,
                     const ExpertResidency& primary, std::span<const std::uint8_t> live = {});
private:
    int device_;
    std::uint32_t layers_, experts_, top_k_;
    std::size_t stride_, frame_count_ = 0;
    std::vector<const std::uint8_t*> banks_;
    PinnedHostBuffer table_;
    DeviceBuffer primary_table_; // primary GPU
    DeviceBuffer frames_; // secondary GPU
    std::unique_ptr<expert_cache::LfruPolicy> policy_;
    std::vector<std::uint32_t> free_, group_, duplicates_;
    std::vector<std::uint8_t> seen_;
    std::vector<std::uint8_t> owned_;
    expert_cache::LfruPolicy::Step step_;
    cudaStream_t refill_ = nullptr;
    cudaEvent_t ready_ = nullptr;
    struct Load { std::uint32_t key, frame; };
    std::vector<Load> pending_;
    bool dirty_ = false;
    std::uint64_t promotions_ = 0;
    std::unique_ptr<ops::offloaded_moe::PeerExpertExecutor> executor_;
};

} // namespace infernix::models::qwen4_exp
