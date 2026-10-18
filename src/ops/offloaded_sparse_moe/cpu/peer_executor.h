#pragma once

// Secondary-device execution resources for the canonical narrow expert Op. The caller owns
// the immutable weight frames and host residency table, and changes them only between completed
// primary rounds. The miss service owns each request until finish() confirms every output store.

#include "ops/offloaded_sparse_moe/cpu/miss_request.h"
#include "ops/offloaded_sparse_moe/cuda/narrow_expert.h"

#include <memory>
#include <span>

namespace infernix::ops::offloaded_moe {

class PeerExpertExecutor {
public:
    struct Source {
        int device = -1;
        int experts_per_layer = 0;
        const std::int32_t* frames = nullptr; // host [layers][experts]
        const std::uint8_t* frame_base = nullptr; // secondary device
        std::size_t record_stride = 0;
    };
    struct Job {
        int expert = 0;
        ExpertScales scales;
        int columns = 0;
        const std::int32_t* input_columns = nullptr; // host [columns]
        std::uint16_t* output = nullptr; // portable mapped host, contiguous columns
    };

    explicit PeerExpertExecutor(Source source);
    ~PeerExpertExecutor();
    PeerExpertExecutor(const PeerExpertExecutor&) = delete;
    PeerExpertExecutor& operator=(const PeerExpertExecutor&) = delete;
    // Called by the primary round owner, outside graph capture and before publishing any jobs.
    void begin_round();
    void end_round();
    [[nodiscard]] bool resident(int layer, int expert) const noexcept;
    // Neither method enters the CUDA API. False means the bounded worker has stopped; the
    // caller must compute those jobs on the CPU before publishing the primary response.
    bool submit(int layer, const std::uint16_t* mapped_x, std::span<const Job> jobs);
    bool finish(volatile std::uint32_t* heartbeat, std::uint32_t& beat);
    [[nodiscard]] std::size_t device_bytes() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::ops::offloaded_moe
