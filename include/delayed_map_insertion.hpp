#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>

#include "parked_map_write.hpp"

namespace fast_lio
{

struct NoProvenance
{};

template<typename Cloud, typename Provenance>
struct DelayedMapBatch
{
  Cloud first;
  Cloud second;
  Provenance provenance;
  ParkedMapWriteInput write_pose{};
  std::uint64_t staged_scan = 0;  // queue-local matched scan, excluding freezes
};

// Single-owner queue of already transformed world-frame points. Reset it when
// that live-map history is discarded, after joining any previously dispatched
// add. It owns no worker and does not synchronize the map backend.
template<typename Cloud, typename Provenance = NoProvenance>
class DelayedMapInsertion
{
public:
  using Batch = DelayedMapBatch<Cloud, Provenance>;  // downsampled, non-downsampled, staging provenance

  std::optional<Batch> stage(Cloud downsampled, Cloud direct, int delayScans, Provenance provenance = Provenance{})
  {
    return advance(Batch{std::move(downsampled), std::move(direct), std::move(provenance)}, delayScans);
  }

  // One normal match elapsed. A parked scan brings no batch, but an already accepted one still ages.
  std::optional<Batch> advance(std::optional<Batch> batch, int delayScans)
  {
    if (delayScans <= 0)
      return batch;
    ++matched_scans_;
    if (batch) {
      batch->staged_scan = matched_scans_;
      pending_.push_back(std::move(*batch));
    }
    if (pending_.empty() || matched_scans_ - pending_.front().staged_scan < static_cast<std::uint64_t>(delayScans))
      return std::nullopt;
    Batch ready = std::move(pending_.front());
    pending_.pop_front();
    return ready;
  }

  void reset()
  {
    pending_.clear();
    matched_scans_ = 0;
  }
  std::size_t pendingSize() const { return pending_.size(); }
  // Owner-only diagnostic view; never associates an old payload with the current scan's timestamp.
  const std::deque<Batch> & pending() const { return pending_; }

private:
  std::uint64_t matched_scans_ = 0;
  std::deque<Batch> pending_;
};

}  // namespace fast_lio
