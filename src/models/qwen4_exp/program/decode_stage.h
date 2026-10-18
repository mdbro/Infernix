#pragma once

#include "models/qwen4_exp/execution/forward.h"
#include "infernix/ops/gdn_replay.h"
#include <memory>

namespace infernix::models::qwen4_exp {

// One contiguous decode stage. Prefill and MTP remain on the primary. The stage owns only its
// dense mirrors, recurrent state, KV planes, replay records, scratch and expert cache.
class DecodeStage {
public:
    struct Options {
        int device = -1;
        std::uint32_t first = 4, end = 16;
        int max_width = 5, max_context = 32768;
        KvCacheStorage storage = KvCacheStorage::Int8Group64;
        std::size_t expert_bytes = 0;
    };
    DecodeStage(const execution::Parameters& parameters, DeviceContext& primary, Options options,
                execution::ForwardState primary_state, execution::ForwardKV primary_kv,
                execution::ForwardExperts primary_experts);
    ~DecodeStage();
    DecodeStage(const DecodeStage&) = delete;
    DecodeStage& operator=(const DecodeStage&) = delete;
    void prepare(int frontier);
    void restore_primary(int frontier);
    void invalidate() noexcept;
    [[nodiscard]] bool active() const noexcept;
    [[nodiscard]] std::uint32_t first() const noexcept;
    [[nodiscard]] std::uint32_t end() const noexcept;
    [[nodiscard]] std::uint32_t first_gdn() const noexcept;
    [[nodiscard]] std::uint32_t end_gdn() const noexcept;
    [[nodiscard]] const std::uint8_t* ownership() const noexcept;
    [[nodiscard]] std::size_t device_bytes() const noexcept;
    [[nodiscard]] std::size_t expert_frames() const noexcept;
    void run(const execution::ForwardBatch& batch, Tensor& residual);
    void commit(int width, std::span<const ops::GdnReplayFoldRow> rows);
    void settle(const std::int32_t* routes, std::size_t stride, int columns,
                std::span<const std::uint8_t> live);
private:
    struct Impl;
    int device_;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::qwen4_exp
