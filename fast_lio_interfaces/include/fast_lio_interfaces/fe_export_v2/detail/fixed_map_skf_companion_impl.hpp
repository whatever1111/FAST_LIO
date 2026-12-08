#pragma once

// The inline definitions of fixed_map_skf_companion.hpp, which includes this file last. This file includes
// that header back so that it also compiles when a consumer reaches it first; #pragma once ends the
// recursion, and that one include cycle is intended.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>  // NOLINT(misc-header-include-cycle)
#include <limits>
#include <optional>
#include <vector>

namespace lio_slam_core::fe_export_v2
{
namespace detail::companion
{

inline int liveDimForMode(MapInsertionPoseMode mode) noexcept
{
  return (mode == MapInsertionPoseMode::kMainFilterPose) ? kLiveDimStage2MainPose : kLiveDimStage1Levelled;
}

inline bool isValidEndpointGeometry(const EndpointSummary & ep) noexcept
{
  return !ep.stamp.clockDomain.empty() && ep.pOdomBase.allFinite() && isValidUnitQuaternion(ep.qOdomBase) &&
         ep.timeJacobianOdom.allFinite();
}

inline Matrix6d makeRigidTransportGamma(const Eigen::Vector3d & pAnchor, const Eigen::Vector3d & pScan) noexcept
{
  Matrix6d gamma = Matrix6d::Identity();
  gamma.topRightCorner<kPositionDim, kRotationDim>() = -skewSymmetric(pScan - pAnchor);
  return gamma;
}

inline Matrix6d rotateCovarianceOdomToBody(const Eigen::Quaterniond & qOdomAnchor, const Matrix6d & covOdom) noexcept
{
  const Eigen::Matrix3d rAT = qOdomAnchor.normalized().toRotationMatrix().transpose();
  Matrix6d rotBlock = Matrix6d::Zero();
  rotBlock.topLeftCorner<kPositionDim, kPositionDim>() = rAT;
  rotBlock.bottomRightCorner<kRotationDim, kRotationDim>() = rAT;
  const Matrix6d covBody = rotBlock * covOdom * rotBlock.transpose();
  return 0.5 * (covBody + covBody.transpose());
}

}  // namespace detail::companion

// ── PinRegistry ──────────────────────────────────────────────────────────────

inline void PinRegistry::clear() noexcept
{
  for (PinnedSlotEntry & slot : physicalSlots_) {
    slot = PinnedSlotEntry{};
  }
  for (PinHandleEntry & handle : handles_) {
    handle = PinHandleEntry{};
  }
  activeHandleCount_ = 0;
  activePhysicalSlotCount_ = 0;
  activeTrackerPhysicalSlotCount_ = 0;
}

inline std::optional<std::size_t> PinRegistry::findFreeHandleSlot() const noexcept
{
  for (std::size_t i = 0; i < handles_.size(); ++i) {
    if (!handles_[i].active) {
      return i;
    }
  }
  return std::nullopt;
}

inline std::optional<std::size_t> PinRegistry::findFreePhysicalSlot() const noexcept
{
  for (std::size_t i = 0; i < physicalSlots_.size(); ++i) {
    if (!physicalSlots_[i].active) {
      return i;
    }
  }
  return std::nullopt;
}

inline void PinRegistry::recordRetiredHandle(const PinHandleEntry & handle, bool expiredByEpoch) noexcept
{
  auditRing_[auditCursor_] = HandleAuditRecord{handle.handleId, handle.consumer, handle.exportEpoch, expiredByEpoch};
  auditCursor_ = (auditCursor_ + 1) % auditRing_.size();
  if (auditCount_ < auditRing_.size()) {
    ++auditCount_;
  }
}

inline bool PinRegistry::tryResolveExistingOrAlias(const ConsumerId & consumer,
                                                   ConsumerRole role,
                                                   const ClockStamp & targetStamp,
                                                   const ObservationId & callerObsId,
                                                   std::uint64_t currentExportEpoch,
                                                   SkfPackedUpperStorage & storage,
                                                   PinOutcome & out) noexcept
{
  // 1. Idempotency / conflict check on (consumer, callerObsId) in current exportEpoch.
  for (const PinHandleEntry & h : handles_) {
    if (!h.active || h.exportEpoch != currentExportEpoch) {
      continue;
    }
    if (h.consumer == consumer && h.callerObsId == callerObsId) {
      if (h.stamp != targetStamp || h.role != role) {
        out.error = PinError::kObservationIdConflict;
        return true;
      }
      const PinnedSlotEntry & phys = physicalSlots_[h.physicalEntryIndex];
      out.error = PinError::kNone;
      out.receipt.pinHandleId = h.handleId;
      out.receipt.physicalSlotIndex = h.physicalEntryIndex;
      out.receipt.storageSlot = phys.storageSlot;
      out.receipt.exportEpoch = currentExportEpoch;
      out.receipt.aliased = (phys.refCount > 1U);
      out.receipt.refCount = phys.refCount;
      out.receipt.endpoint = phys.endpoint;
      out.receipt.endpoint.pinHandleId = h.handleId;
      return true;
    }
  }

  // 2. Same-timestamp aliasing across consumers in current exportEpoch.
  for (std::size_t pIdx = 0; pIdx < physicalSlots_.size(); ++pIdx) {
    PinnedSlotEntry & phys = physicalSlots_[pIdx];
    if (!phys.active || phys.exportEpoch != currentExportEpoch || phys.stamp != targetStamp) {
      continue;
    }
    const std::optional<std::size_t> freeHandle = findFreeHandleSlot();
    if (!freeHandle.has_value()) {
      out.error = PinError::kPinCapacityExceeded;
      return true;
    }
    const bool isTracker = (role == ConsumerRole::kYawTracker);
    if (isTracker && phys.trackerRefCount == 0U && activeTrackerPhysicalSlotCount_ >= kMaxTrackerPinnedSlots) {
      out.error = PinError::kTrackerSlotQuotaExceeded;
      return true;
    }
    if (isTracker && phys.trackerRefCount == 0U) {
      if (!storage.setPinnedSlotTrackerFlag(phys.storageSlot, true)) {
        out.error = PinError::kTrackerSlotQuotaExceeded;
        return true;
      }
      ++activeTrackerPhysicalSlotCount_;
    }

    ++phys.refCount;
    if (isTracker) {
      ++phys.trackerRefCount;
    }
    PinHandleEntry & h = handles_[*freeHandle];
    h.active = true;
    h.handleId = nextHandleId_++;
    h.physicalEntryIndex = static_cast<std::uint8_t>(pIdx);
    h.exportEpoch = currentExportEpoch;
    h.consumer = consumer;
    h.role = role;
    h.callerObsId = callerObsId;
    h.stamp = targetStamp;
    ++activeHandleCount_;

    out.error = PinError::kNone;
    out.receipt.pinHandleId = h.handleId;
    out.receipt.physicalSlotIndex = h.physicalEntryIndex;
    out.receipt.storageSlot = phys.storageSlot;
    out.receipt.exportEpoch = currentExportEpoch;
    out.receipt.aliased = true;
    out.receipt.refCount = phys.refCount;
    out.receipt.endpoint = phys.endpoint;
    out.receipt.endpoint.pinHandleId = h.handleId;
    return true;
  }

  return false;
}

inline PinError PinRegistry::checkNewPhysicalSlotCapacity(ConsumerRole role) const noexcept
{
  if (activeHandleCount_ >= kMaxPinHandles || activePhysicalSlotCount_ >= kMaxPinnedBases) {
    return PinError::kPinCapacityExceeded;
  }
  if (role == ConsumerRole::kYawTracker && activeTrackerPhysicalSlotCount_ >= kMaxTrackerPinnedSlots) {
    return PinError::kTrackerSlotQuotaExceeded;
  }
  return PinError::kNone;
}

inline bool PinRegistry::hasActiveSlotAtStamp(const ClockStamp & targetStamp,
                                              std::uint64_t currentExportEpoch) const noexcept
{
  for (const PinnedSlotEntry & phys : physicalSlots_) {
    if (phys.active && phys.exportEpoch == currentExportEpoch && phys.stamp == targetStamp) {
      return true;
    }
  }
  return false;
}

inline PinError PinRegistry::checkCapacityAfterForeignRoleReclaim(const ConsumerId & consumer,
                                                                  ConsumerRole role,
                                                                  const ClockStamp & targetStamp,
                                                                  std::uint64_t currentExportEpoch) const noexcept
{
  const bool reclaim = isSingleInstanceRole(role) && consumer != ConsumerId{};
  std::size_t remHandles = 0;
  for (const PinHandleEntry & h : handles_) {
    if (!h.active) {
      continue;
    }
    if (h.exportEpoch == currentExportEpoch && h.consumer == consumer && h.role == role && h.stamp == targetStamp) {
      return PinError::kNone;
    }
    if (!(reclaim && h.role == role && h.consumer != consumer)) {
      ++remHandles;
    }
  }
  if (remHandles >= kMaxPinHandles) {
    return PinError::kPinCapacityExceeded;
  }
  std::size_t remPhys = 0;
  std::size_t remTrackerPhys = 0;
  bool matchActiveStamp = false;
  bool matchHasTrackerAfter = false;
  for (std::size_t pIdx = 0; pIdx < physicalSlots_.size(); ++pIdx) {
    const PinnedSlotEntry & phys = physicalSlots_[pIdx];
    if (!phys.active) {
      continue;
    }
    std::size_t refAfter = 0;
    std::size_t trackerAfter = 0;
    for (const PinHandleEntry & h : handles_) {
      if (!h.active || h.physicalEntryIndex != pIdx || (reclaim && h.role == role && h.consumer != consumer)) {
        continue;
      }
      ++refAfter;
      if (h.role == ConsumerRole::kYawTracker) {
        ++trackerAfter;
      }
    }
    if (refAfter > 0U) {
      ++remPhys;
      if (trackerAfter > 0U) {
        ++remTrackerPhys;
      }
    }
    if (phys.exportEpoch == currentExportEpoch && phys.stamp == targetStamp) {
      matchActiveStamp = true;
      matchHasTrackerAfter = (trackerAfter > 0U);
    }
  }
  if (matchActiveStamp) {
    return (role == ConsumerRole::kYawTracker && !matchHasTrackerAfter && remTrackerPhys >= kMaxTrackerPinnedSlots)
             ? PinError::kTrackerSlotQuotaExceeded
             : PinError::kNone;
  }
  if (remPhys >= kMaxPinnedBases) {
    return PinError::kPinCapacityExceeded;
  }
  return (role == ConsumerRole::kYawTracker && remTrackerPhys >= kMaxTrackerPinnedSlots)
           ? PinError::kTrackerSlotQuotaExceeded
           : PinError::kNone;
}

inline PinOutcome PinRegistry::registerNewPhysicalPin(const ConsumerId & consumer,
                                                      ConsumerRole role,
                                                      const ObservationId & callerObsId,
                                                      std::uint16_t storageSlot,
                                                      std::uint64_t currentExportEpoch,
                                                      const EndpointSummary & endpoint) noexcept
{
  PinOutcome out;
  const std::optional<std::size_t> pIdx = findFreePhysicalSlot();
  const std::optional<std::size_t> hIdx = findFreeHandleSlot();
  if (!pIdx.has_value() || !hIdx.has_value()) {
    out.error = PinError::kPinCapacityExceeded;
    return out;
  }

  const bool isTracker = (role == ConsumerRole::kYawTracker);
  PinnedSlotEntry & phys = physicalSlots_[*pIdx];
  phys = PinnedSlotEntry{};
  phys.active = true;
  phys.storageSlot = storageSlot;
  phys.pinInstanceSeq = nextPinInstanceSeq_++;
  phys.exportEpoch = currentExportEpoch;
  phys.stamp = endpoint.stamp;
  phys.endpoint = endpoint;
  phys.refCount = 1;
  phys.trackerRefCount = isTracker ? 1 : 0;
  phys.isVirtualPostCheckpoint = false;
  phys.causalSharedNoiseFolded = true;
  phys.causalBaseScanSeq = 0;
  phys.causalBaseStampNs = endpoint.stamp.ns;
  ++activePhysicalSlotCount_;
  if (isTracker) {
    ++activeTrackerPhysicalSlotCount_;
  }

  PinHandleEntry & h = handles_[*hIdx];
  h.active = true;
  h.handleId = nextHandleId_++;
  h.physicalEntryIndex = static_cast<std::uint8_t>(*pIdx);
  h.exportEpoch = currentExportEpoch;
  h.consumer = consumer;
  h.role = role;
  h.callerObsId = callerObsId;
  h.stamp = endpoint.stamp;
  ++activeHandleCount_;

  out.error = PinError::kNone;
  out.receipt.pinHandleId = h.handleId;
  out.receipt.physicalSlotIndex = h.physicalEntryIndex;
  out.receipt.storageSlot = storageSlot;
  out.receipt.exportEpoch = currentExportEpoch;
  out.receipt.aliased = false;
  out.receipt.refCount = 1;
  out.receipt.endpoint = endpoint;
  out.receipt.endpoint.pinHandleId = h.handleId;
  return out;
}

inline ReleaseStatus PinRegistry::release(const ConsumerId & consumer,
                                          std::uint64_t handleId,
                                          std::uint64_t currentExportEpoch,
                                          SkfPackedUpperStorage & storage,
                                          std::optional<RetiredPinIdentity> * outRetiredPhysical) noexcept
{
  if (outRetiredPhysical != nullptr)
    outRetiredPhysical->reset();
  for (PinHandleEntry & h : handles_) {
    if (!h.active || h.handleId != handleId) {
      continue;
    }
    if (h.consumer != consumer) {
      return ReleaseStatus::kConsumerMismatch;
    }
    const bool expired = (h.exportEpoch != currentExportEpoch);
    PinnedSlotEntry & phys = physicalSlots_[h.physicalEntryIndex];
    const bool wasTracker = (h.role == ConsumerRole::kYawTracker);
    recordRetiredHandle(h, expired);

    h = PinHandleEntry{};
    --activeHandleCount_;

    if (phys.active) {
      if (wasTracker && phys.trackerRefCount > 0U) {
        --phys.trackerRefCount;
        if (phys.trackerRefCount == 0U) {
          --activeTrackerPhysicalSlotCount_;
          storage.setPinnedSlotTrackerFlag(phys.storageSlot, false);
        }
      }
      if (phys.refCount > 0U) {
        --phys.refCount;
      }
      if (phys.refCount == 0U) {
        if (outRetiredPhysical != nullptr)
          *outRetiredPhysical = RetiredPinIdentity{phys.storageSlot, phys.pinInstanceSeq};
        storage.retireSlot(phys.storageSlot);
        phys = PinnedSlotEntry{};
        --activePhysicalSlotCount_;
      }
    }
    return expired ? ReleaseStatus::kEpochExpired : ReleaseStatus::kOk;
  }

  for (std::size_t i = 0; i < auditCount_; ++i) {
    const HandleAuditRecord & rec = auditRing_[i];
    if (rec.handleId != handleId) {
      continue;
    }
    if (rec.consumer != consumer) {
      return ReleaseStatus::kConsumerMismatch;
    }
    return rec.expiredByEpoch ? ReleaseStatus::kEpochExpired : ReleaseStatus::kAlreadyReleased;
  }
  return ReleaseStatus::kAlreadyReleased;
}

inline void
PinRegistry::expireAll(std::uint64_t expiredEpoch, SkfPackedUpperStorage & storage, bool retireStorageSlots) noexcept
{
  for (PinHandleEntry & h : handles_) {
    if (!h.active) {
      continue;
    }
    if (h.exportEpoch <= expiredEpoch) {
      recordRetiredHandle(h, true);
      h = PinHandleEntry{};
      --activeHandleCount_;
    }
  }
  for (PinnedSlotEntry & phys : physicalSlots_) {
    if (!phys.active) {
      continue;
    }
    if (phys.exportEpoch <= expiredEpoch) {
      if (retireStorageSlots && storage.isSlotActive(phys.storageSlot)) {
        storage.retireSlot(phys.storageSlot);
      }
      if (phys.trackerRefCount > 0U) {
        --activeTrackerPhysicalSlotCount_;
      }
      phys = PinnedSlotEntry{};
      --activePhysicalSlotCount_;
    }
  }
}

inline const PinnedSlotEntry * PinRegistry::lookupActiveHandleSlot(std::uint64_t handleId,
                                                                   std::uint64_t currentExportEpoch) const noexcept
{
  for (const PinHandleEntry & h : handles_) {
    if (h.active && h.handleId == handleId && h.exportEpoch == currentExportEpoch) {
      const PinnedSlotEntry & phys = physicalSlots_[h.physicalEntryIndex];
      return phys.active ? &phys : nullptr;
    }
  }
  return nullptr;
}

inline const PinHandleEntry * PinRegistry::lookupActiveHandle(std::uint64_t handleId) const noexcept
{
  for (const PinHandleEntry & h : handles_) {
    if (h.active && h.handleId == handleId) {
      return &h;
    }
  }
  return nullptr;
}

inline const PinHandleEntry * PinRegistry::findForeignRoleHandle(ConsumerRole role,
                                                                 const ConsumerId & consumer) const noexcept
{
  for (const PinHandleEntry & h : handles_) {
    if (h.active && h.role == role && h.consumer != consumer) {
      return &h;
    }
  }
  return nullptr;
}

inline const PinHandleEntry * PinRegistry::findForeignRoleHandleExceptStamp(ConsumerRole role,
                                                                            const ConsumerId & consumer,
                                                                            const ClockStamp & keepStamp) const noexcept
{
  for (const PinHandleEntry & h : handles_) {
    if (h.active && h.role == role && h.consumer != consumer && !(h.stamp == keepStamp)) {
      return &h;
    }
  }
  return nullptr;
}

inline std::uint64_t PinRegistry::pinInstanceAtSlot(std::uint16_t storageSlot) const noexcept
{
  for (const PinnedSlotEntry & phys : physicalSlots_) {
    if (phys.active && phys.storageSlot == storageSlot) {
      return phys.pinInstanceSeq;
    }
  }
  return 0;
}

// ── CausalCheckpointRing ─────────────────────────────────────────────────────

inline CausalCheckpointRing::CausalCheckpointRing(std::size_t capacity) : capacity_(std::max<std::size_t>(1, capacity))
{}

inline void CausalCheckpointRing::reserveBuffers()
{
  if (checkpoints_.size() != capacity_) {
    checkpoints_.resize(capacity_);
  }
  if (imuSegments_.size() != kMaxCausalImuSegments) {
    imuSegments_.resize(kMaxCausalImuSegments);
  }
}

inline void CausalCheckpointRing::clear() noexcept
{
  ckptHead_ = 0;
  ckptCount_ = 0;
  imuHead_ = 0;
  imuCount_ = 0;
}

inline void CausalCheckpointRing::push(const ScanCheckpoint & ckpt)
{
  if (checkpoints_.size() != capacity_) {
    reserveBuffers();
  }
  if (ckptCount_ == capacity_) {
    checkpoints_[ckptHead_] = ckpt;
    ckptHead_ = (ckptHead_ + 1) % capacity_;
  } else {
    checkpoints_[(ckptHead_ + ckptCount_) % capacity_] = ckpt;
    ++ckptCount_;
  }
  // Drop IMU segments older than the oldest retained checkpoint.
  const std::int64_t minKeepNs = ckptAt(0).endpoint.stamp.ns;
  while (imuCount_ > 0 && imuAt(0).tEndNs < minKeepNs) {
    imuHead_ = (imuHead_ + 1) % kMaxCausalImuSegments;
    --imuCount_;
  }
}

inline void CausalCheckpointRing::pushImuSegment(const CausalImuSegment & seg)
{
  if (seg.tEndNs <= seg.tStartNs) {
    return;
  }
  if (imuSegments_.size() != kMaxCausalImuSegments) {
    reserveBuffers();
  }
  // Fast O(1) path for monotonic chronological segments.
  if (imuCount_ == 0 || seg.tStartNs >= imuAt(imuCount_ - 1).tEndNs) {
    if (imuCount_ == kMaxCausalImuSegments) {
      imuSegments_[imuHead_] = seg;
      imuHead_ = (imuHead_ + 1) % kMaxCausalImuSegments;
    } else {
      imuSegments_[(imuHead_ + imuCount_) % kMaxCausalImuSegments] = seg;
      ++imuCount_;
    }
    return;
  }

  // Check exact match from newest backward (e.g. onImuStep confirming a pre-recorded causal segment).
  for (std::size_t i = imuCount_; i > 0; --i) {
    CausalImuSegment & existing = imuAt(i - 1);
    if (existing.tStartNs == seg.tStartNs && existing.tEndNs == seg.tEndNs) {
      existing = seg;
      return;
    }
    if (existing.tEndNs <= seg.tStartNs) {
      break;
    }
  }

  // Replace any strictly overlapping sub-segments in place (zero heap allocations).
  std::size_t ins = 0;
  while (ins < imuCount_ && imuAt(ins).tEndNs <= seg.tStartNs) {
    ++ins;
  }
  std::size_t endOverlap = ins;
  while (endOverlap < imuCount_ && imuAt(endOverlap).tStartNs < seg.tEndNs) {
    ++endOverlap;
  }
  const std::size_t del = endOverlap - ins;
  if (del == 1) {
    imuAt(ins) = seg;
  } else if (del > 1) {
    imuAt(ins) = seg;
    for (std::size_t k = endOverlap; k < imuCount_; ++k) {
      imuAt(ins + 1 + (k - endOverlap)) = imuAt(k);
    }
    imuCount_ -= (del - 1);
  } else {
    if (imuCount_ == kMaxCausalImuSegments) {
      imuHead_ = (imuHead_ + 1) % kMaxCausalImuSegments;
      --imuCount_;
      if (ins > 0) {
        --ins;
      }
    }
    for (std::size_t k = imuCount_; k > ins; --k) {
      imuAt(k) = imuAt(k - 1);
    }
    imuAt(ins) = seg;
    ++imuCount_;
  }
}

inline ScanCheckpoint * CausalCheckpointRing::findMutable(std::uint64_t exportEpoch,
                                                          std::uint64_t scanSequence) noexcept
{
  for (std::size_t i = ckptCount_; i > 0; --i) {
    ScanCheckpoint & ckpt = ckptAt(i - 1);
    if (ckpt.exportEpoch == exportEpoch && ckpt.scanSequence == scanSequence) {
      return &ckpt;
    }
  }
  return nullptr;
}

inline const ScanCheckpoint *
CausalCheckpointRing::nearest(std::uint64_t exportEpoch, std::int64_t targetNs, std::int64_t toleranceNs) const noexcept
{
  const ScanCheckpoint * best = nullptr;
  std::int64_t bestGapNs = toleranceNs;
  for (std::size_t i = 0; i < ckptCount_; ++i) {
    const ScanCheckpoint & ckpt = ckptAt(i);
    const std::int64_t gapNs =
      ckpt.endpoint.stamp.ns > targetNs ? ckpt.endpoint.stamp.ns - targetNs : targetNs - ckpt.endpoint.stamp.ns;
    if (ckpt.exportEpoch == exportEpoch && gapNs <= bestGapNs) {
      best = &ckpt;
      bestGapNs = gapNs;
    }
  }
  return best;
}

inline void CausalCheckpointRing::dropPinnedCross(const RetiredPinIdentity & retired) noexcept
{
  for (std::size_t i = 0; i < ckptCount_; ++i) {
    for (CheckpointPinnedCross & cross : ckptAt(i).pinnedCross) {
      if (cross.storageSlot == retired.storageSlot && cross.pinInstanceSeq == retired.pinInstanceSeq) {
        cross.active = false;
      }
    }
  }
}

inline std::int64_t CausalCheckpointRing::earliestStampNs() const noexcept
{
  return (ckptCount_ == 0) ? 0 : ckptAt(0).endpoint.stamp.ns;
}

inline std::int64_t CausalCheckpointRing::latestStampNs() const noexcept
{
  return (ckptCount_ == 0) ? 0 : ckptAt(ckptCount_ - 1).endpoint.stamp.ns;
}

inline bool CausalCheckpointRing::integrateImuInterval(std::int64_t tStartNs,
                                                       std::int64_t tEndNs,
                                                       int dX,
                                                       int dTheta,
                                                       LiveStateMatrix & outPhi,
                                                       LiveStateMatrix & outQ,
                                                       LiveThetaMatrix & outDeltaBTheta) const noexcept
{
  if (dX <= 0 || dX > kLiveDimStage1Levelled || dTheta < 0 || dTheta > kMaxThetaCols || tEndNs < tStartNs) {
    return false;
  }
  outPhi = LiveStateMatrix::Identity(dX, dX);
  outQ = LiveStateMatrix::Zero(dX, dX);
  outDeltaBTheta = LiveThetaMatrix::Zero(dX, dTheta);
  if (tEndNs == tStartNs) {
    return true;
  }

  std::int64_t cursorNs = tStartNs;
  for (std::size_t i = 0; i < imuCount_; ++i) {
    const CausalImuSegment & seg = imuAt(i);
    if (seg.tEndNs <= cursorNs) {
      continue;
    }
    if (seg.tStartNs > cursorNs) {
      return false;  // Causal IMU gap; refuse interpolation.
    }
    if (seg.fStep.rows() != dX || seg.fStep.cols() != dX || seg.qStep.rows() != dX || seg.qStep.cols() != dX ||
        seg.bThetaStep.rows() != dX || seg.bThetaStep.cols() != dTheta || !seg.fStep.allFinite() ||
        !seg.qStep.allFinite() || !seg.bThetaStep.allFinite()) {
      return false;
    }
    const auto segDur = static_cast<double>(seg.tEndNs - seg.tStartNs);
    const std::int64_t stepEndNs = std::min(seg.tEndNs, tEndNs);
    const double alphaSeg = static_cast<double>(stepEndNs - cursorNs) / segDur;

    LiveStateMatrix fPart(dX, dX);
    if (stepEndNs == seg.tEndNs && cursorNs == seg.tStartNs) {
      fPart = seg.fStep;
    } else {
      fPart = LiveStateMatrix::Identity(dX, dX);
      fPart.noalias() += alphaSeg * (seg.fStep - LiveStateMatrix::Identity(dX, dX));
    }

    LiveStateMatrix phiNext(dX, dX);
    phiNext.noalias() = fPart * outPhi;
    outPhi = phiNext;

    LiveStateMatrix fpQ(dX, dX);
    fpQ.noalias() = fPart * outQ;
    outQ.noalias() = fpQ * fPart.transpose() + alphaSeg * seg.qStep;
    fpQ = 0.5 * (outQ + outQ.transpose());
    outQ = fpQ;

    if (dTheta > 0) {
      LiveThetaMatrix bNext(dX, dTheta);
      bNext.noalias() = fPart * outDeltaBTheta + alphaSeg * seg.bThetaStep;
      outDeltaBTheta = bNext;
    }

    cursorNs = stepEndNs;
    if (cursorNs >= tEndNs) {
      break;
    }
  }
  return cursorNs == tEndNs;
}

inline bool CausalCheckpointRing::integrateSharedNoise(
  std::int64_t tOriginNs, std::int64_t tANs, std::int64_t tBNs, int dX, LiveStateMatrix & outCovAB) const noexcept
{
  if (dX <= 0 || dX > kLiveDimStage1Levelled || tANs < tOriginNs || tBNs < tANs) {
    return false;
  }
  const LiveStateMatrix identity = LiveStateMatrix::Identity(dX, dX);
  LiveStateMatrix prefix = LiveStateMatrix::Zero(dX, dX);  // Cov(n(cursor)) up to tA
  outCovAB = LiveStateMatrix::Zero(dX, dX);
  std::int64_t cursorNs = tOriginNs;
  for (std::size_t i = 0; i < imuCount_ && cursorNs < tBNs; ++i) {
    const CausalImuSegment & seg = imuAt(i);
    if (seg.tEndNs <= cursorNs) {
      continue;
    }
    if (seg.tStartNs > cursorNs || seg.fStep.rows() != dX || seg.fStep.cols() != dX || seg.qStep.rows() != dX ||
        seg.qStep.cols() != dX || !seg.fStep.allFinite() || !seg.qStep.allFinite()) {
      return false;
    }
    const auto duration = static_cast<double>(seg.tEndNs - seg.tStartNs);
    // The transition from the cursor to a stamp of this segment: the segment's own over all of it.
    const auto transitionTo = [&seg, &identity, cursorNs, duration](std::int64_t untilNs) -> LiveStateMatrix {
      if (cursorNs == seg.tStartNs && untilNs == seg.tEndNs) {
        return seg.fStep;
      }
      return identity + (static_cast<double>(untilNs - cursorNs) / duration) * (seg.fStep - identity);
    };
    const std::int64_t stepEndNs = std::min(seg.tEndNs, tBNs);
    const LiveStateMatrix toEnd = transitionTo(stepEndNs);
    if (stepEndNs <= tANs) {
      const LiveStateMatrix carried = toEnd * prefix * toEnd.transpose();
      prefix = carried + (static_cast<double>(stepEndNs - cursorNs) / duration) * seg.qStep;
      prefix = (0.5 * (prefix + prefix.transpose())).eval();
      if (stepEndNs == tANs) {
        outCovAB = prefix;
      }
    } else if (cursorNs < tANs) {
      // tA lies inside: both states branch off the cursor and share the noise up to tA.
      const LiveStateMatrix toA = transitionTo(tANs);
      outCovAB = toA * prefix * toEnd.transpose();
      outCovAB += (static_cast<double>(tANs - cursorNs) / duration) * seg.qStep;
    } else {
      outCovAB = (outCovAB * toEnd.transpose()).eval();
    }
    cursorNs = stepEndNs;
  }
  return cursorNs == tBNs;
}

/// The reconstruction of a state at `targetNs` before any prediction step has carried it away from its checkpoint.
inline ReconstructedEndpoint reconstructionAtCheckpoint(const ScanCheckpoint & ckpt, std::int64_t targetNs)
{
  const std::int64_t ckptNs = ckpt.endpoint.stamp.ns;
  const auto dX = static_cast<int>(ckpt.fBaseLive.cols());
  const auto dTheta = static_cast<int>(ckpt.lBaseTheta.cols());

  ReconstructedEndpoint out;
  out.checkpointScanSeq = ckpt.scanSequence;
  out.checkpointStampNs = ckptNs;
  out.endpoint = ckpt.endpoint;
  out.endpoint.stamp.ns = targetNs;
  out.endpoint.pinHandleId = 0;
  out.endpoint.construction =
    (targetNs == ckptNs) ? EndpointConstruction::kCommittedFeScan : EndpointConstruction::kCausalImuReconstruction;
  out.phiFromCheckpoint = LiveStateMatrix::Identity(dX, dX);
  out.qAdded = LiveStateMatrix::Zero(dX, dX);
  out.deltaBTheta = LiveThetaMatrix::Zero(dX, dTheta);
  out.fBaseLive = ckpt.fBaseLive;
  out.lBaseTheta = ckpt.lBaseTheta;
  return out;
}

/// Carries a reconstruction over the share `alphaSeg` of a prediction step; `fPart` is the step's transition over it.
inline void carryReconstruction(const CausalImuSegment & seg,
                                const LiveStateMatrix & fPart,
                                double alphaSeg,
                                ReconstructedEndpoint & out)
{
  const auto dX = static_cast<int>(fPart.rows());
  const auto dTheta = static_cast<int>(out.deltaBTheta.cols());

  LiveStateMatrix phiNext(dX, dX);
  phiNext.noalias() = fPart * out.phiFromCheckpoint;
  out.phiFromCheckpoint = phiNext;

  LiveStateMatrix fpQ(dX, dX);
  fpQ.noalias() = fPart * out.qAdded;
  out.qAdded.noalias() = fpQ * fPart.transpose() + alphaSeg * seg.qStep;
  fpQ = 0.5 * (out.qAdded + out.qAdded.transpose());
  out.qAdded = fpQ;

  if (dTheta > 0) {
    LiveThetaMatrix bNext(dX, dTheta);
    bNext.noalias() = fPart * out.deltaBTheta + alphaSeg * seg.bThetaStep;
    out.deltaBTheta = bNext;
  }
}

inline std::optional<ReconstructedEndpoint> CausalCheckpointRing::reconstructFromCheckpoint(const ScanCheckpoint & ckpt,
                                                                                            std::int64_t targetNs) const
{
  const std::int64_t ckptNs = ckpt.endpoint.stamp.ns;
  if (targetNs < ckptNs) {
    return std::nullopt;
  }

  const auto dX = static_cast<int>(ckpt.fBaseLive.cols());
  const auto dTheta = static_cast<int>(ckpt.lBaseTheta.cols());
  ReconstructedEndpoint out = reconstructionAtCheckpoint(ckpt, targetNs);
  if (targetNs == ckptNs) {
    return out;
  }

  std::int64_t cursorNs = ckptNs;
  Eigen::Vector3d pCur = ckpt.endpoint.pOdomBase;
  Eigen::Quaterniond qCur = ckpt.endpoint.qOdomBase.normalized();
  Vector6d timeJacCur = ckpt.endpoint.timeJacobianOdom;

  for (std::size_t i = 0; i < imuCount_; ++i) {
    const CausalImuSegment & seg = imuAt(i);
    if (seg.tEndNs <= cursorNs) {
      continue;
    }
    if (seg.tStartNs > cursorNs) {
      return std::nullopt;  // Causal IMU gap; refuse interpolation.
    }
    if (seg.fStep.rows() != dX || seg.fStep.cols() != dX || seg.qStep.rows() != dX || seg.qStep.cols() != dX ||
        seg.bThetaStep.rows() != dX || seg.bThetaStep.cols() != dTheta || !seg.fStep.allFinite() ||
        !seg.qStep.allFinite() || !seg.bThetaStep.allFinite() || !seg.pEndOdom.allFinite() ||
        !isValidUnitQuaternion(seg.qEndOdom) || !seg.timeJacobianEndOdom.allFinite()) {
      return std::nullopt;
    }
    const auto segDur = static_cast<double>(seg.tEndNs - seg.tStartNs);
    const auto remDur = static_cast<double>(seg.tEndNs - cursorNs);
    const std::int64_t stepEndNs = std::min(seg.tEndNs, targetNs);
    const double alphaSeg = static_cast<double>(stepEndNs - cursorNs) / segDur;
    const double alphaRem = static_cast<double>(stepEndNs - cursorNs) / remDur;

    LiveStateMatrix fPart(dX, dX);
    if (stepEndNs == seg.tEndNs && cursorNs == seg.tStartNs) {
      fPart = seg.fStep;
    } else {
      fPart = LiveStateMatrix::Identity(dX, dX);
      fPart.noalias() += alphaSeg * (seg.fStep - LiveStateMatrix::Identity(dX, dX));
    }

    carryReconstruction(seg, fPart, alphaSeg, out);

    pCur = pCur + alphaRem * (seg.pEndOdom - pCur);
    qCur = qCur.slerp(alphaRem, seg.qEndOdom.normalized()).normalized();
    timeJacCur = seg.timeJacobianEndOdom;
    cursorNs = stepEndNs;
    if (cursorNs >= targetNs) {
      break;
    }
  }

  if (cursorNs < targetNs) {
    return std::nullopt;
  }

  out.endpoint.pOdomBase = pCur;
  out.endpoint.qOdomBase = qCur;
  out.endpoint.timeJacobianOdom = timeJacCur;
  if (ckpt.bodyFrameAttitudeError) {
    out.fBaseLive.block<kRotationDim, kRotationDim>(kPositionDim, kPositionDim) = qCur.toRotationMatrix();
  }
  return out;
}

inline std::optional<ReconstructedEndpoint> CausalCheckpointRing::reconstructFromLatest(std::int64_t targetNs) const
{
  if (ckptCount_ == 0) {
    return std::nullopt;
  }
  return reconstructFromCheckpoint(ckptAt(ckptCount_ - 1), targetNs);
}

inline std::optional<ReconstructedEndpoint> CausalCheckpointRing::reconstructAt(std::int64_t targetNs,
                                                                                std::uint64_t exportEpoch,
                                                                                const ScanCheckpoint ** outCkpt) const
{
  for (std::size_t i = ckptCount_; i > 0; --i) {
    const ScanCheckpoint & ckpt = ckptAt(i - 1);
    if (ckpt.exportEpoch == exportEpoch && ckpt.endpoint.stamp.ns <= targetNs) {
      if (outCkpt != nullptr) {
        *outCkpt = &ckpt;
      }
      return reconstructFromCheckpoint(ckpt, targetNs);
    }
  }
  return std::nullopt;
}

// ── FixedMapSkfCompanion ─────────────────────────────────────────────────────

inline void FixedMapSkfCompanion::pushCurrentCheckpoint()
{
  ScanCheckpoint ckpt;
  ckpt.exportEpoch = exportEpoch_;
  ckpt.scanSequence = scanSequence_;
  ckpt.endpoint = latestEndpoint_;
  ckpt.fBaseLive = latestFBaseLive_;
  ckpt.lBaseTheta = latestLBaseTheta_;
  ckpt.pLl = storage_.pLl();
  ckpt.jL = storage_.jL();
  ckpt.mL = storage_.mL();
  ckpt.bodyFrameAttitudeError = cfg_.bodyFrameAttitudeError;

  LiveBy6Matrix pLPin;
  for (const PinnedSlotEntry & phys : pins_.physicalSlots()) {
    if (!phys.active || phys.exportEpoch != exportEpoch_) {
      continue;
    }
    if (storage_.extractSlotLiveCross(phys.storageSlot, pLPin)) {
      ckpt.recordPinnedCross(phys.storageSlot, phys.pinInstanceSeq, pLPin);
    }
  }
  ckptRing_.push(ckpt);
  replayLog_.openFrame(exportEpoch_, scanSequence_, storage_);
}

inline bool FixedMapSkfCompanion::initialize(const CompanionConfig & cfg,
                                             const Eigen::Ref<const Eigen::MatrixXd> & initPLl,
                                             const Eigen::Ref<const Eigen::MatrixXd> & initJL,
                                             const EndpointSummary & initEndpoint,
                                             const Eigen::Ref<const Eigen::MatrixXd> & initFBaseLive,
                                             const Eigen::Ref<const Eigen::MatrixXd> & initLBaseTheta,
                                             const LiveXiMatrix * initML)
{
  cfg_ = cfg;
  initialized_ = false;
  thetaCapacityExceeded_ = false;
  priorMapActive_ = cfg.priorMapActive;
  touchedPreEpochAnchor_ = false;
  preEpochAnchorsDecoupled_ = true;
  liveResetAlreadyDoubled_ = true;
  exportEpoch_ = 1;
  coordinateEpoch_ = 1;
  mapGeneration_ = 1;
  scanSequence_ = 0;
  pins_.clear();
  ckptRing_.clear();

  // Q3: Hard non-truncation check for thetaCols > kMaxThetaCols (32) or out-of-range group.
  const ValidateStatus layoutStatus = validateThetaLayout(cfg.thetaCols, cfg.thetaLayout);
  if (layoutStatus == ValidateStatus::kThetaColCapacityExceeded) {
    thetaCapacityExceeded_ = true;
    health_ = FrontendHealth::kDegraded;
    return false;
  }
  if (layoutStatus != ValidateStatus::kOk) {
    return false;
  }

  const int dX = detail::companion::liveDimForMode(cfg.mapInsertionMode);
  const int dTheta = static_cast<int>(cfg.thetaCols);
  if (initPLl.rows() != dX || initPLl.cols() != dX || initJL.rows() != dX || initJL.cols() != dTheta ||
      initFBaseLive.rows() != kPoseTangentDim || initFBaseLive.cols() != dX ||
      initLBaseTheta.rows() != kPoseTangentDim || initLBaseTheta.cols() != dTheta || !initPLl.allFinite() ||
      !initJL.allFinite() || !initFBaseLive.allFinite() || !initLBaseTheta.allFinite() ||
      !detail::companion::isValidEndpointGeometry(initEndpoint)) {
    return false;
  }

  if (!storage_.configure(dX, dTheta, cfg.keyframeConfig.mMaxSpatialKeyframes)) {
    return false;
  }
  if (!storage_.resetAll(initPLl, initJL, initML)) {
    return false;
  }
  if (!kfMgr_.configure(cfg.keyframeConfig, storage_.totalSlotCapacity())) {
    return false;
  }
  ckptRing_.reserveBuffers();
  replayLog_.reset(kCheckpointRingCapacity);
  replay_.begin(storage_.totalSlotCapacity());
  retiredSlotsScratch_.clear();
  retiredSlotsScratch_.reserve(static_cast<std::size_t>(storage_.totalSlotCapacity()));
  slotHasUnknownStochastic_.assign(static_cast<std::size_t>(storage_.totalSlotCapacity()), 0);
  liveHasUnknownStochastic_ = false;
  thetaHistoryUnknown_ = false;
  liveRevision_ = 1;

  health_ = FrontendHealth::kHealthy;
  stochasticRelationship_ = SourceRelationship::kKnown;
  stochasticBound_ = BoundBlock{};
  stochasticBound_.kind = BoundKind::kUnknown;

  latestEndpoint_ = initEndpoint;
  latestEndpoint_.qOdomBase.normalize();
  latestFBaseLive_ = initFBaseLive;
  latestLBaseTheta_ = initLBaseTheta;
  completeThrough_ = initEndpoint.stamp;
  epochStartStampNs_ = initEndpoint.stamp.ns;
  liveStateStampNs_ = initEndpoint.stamp.ns;

  pushCurrentCheckpoint();

  initialized_ = true;
  return true;
}

// What an IMU step shares with a base reconstructed at pinStampNs from the checkpoint before it: the
// term the step adds to Cov(x_L, e_base). False when the step shares nothing or the ring cannot give it.
inline bool FixedMapSkfCompanion::sharedPinNoise(const PassivePredictOp & step,
                                                 std::int64_t pinStampNs,
                                                 const Row6xLiveMatrix & fBaseLive,
                                                 LiveBy6Matrix & outDelta) const
{
  if (step.tEndNs <= step.tStartNs || pinStampNs <= step.tStartNs) {
    return false;
  }
  const int dX = storage_.liveDim();
  const int dTheta = storage_.thetaDim();
  LiveStateMatrix noise(dX, dX);
  if (step.tEndNs <= pinStampNs) {
    // The whole step precedes the base: Cov(w, e_base) = Q Phi(end -> base)^T F_base^T.
    LiveStateMatrix phiEndToPin = LiveStateMatrix::Identity(dX, dX);
    LiveStateMatrix unusedQ;
    LiveThetaMatrix unusedB;
    if (step.tEndNs < pinStampNs &&
        !ckptRing_.integrateImuInterval(step.tEndNs, pinStampNs, dX, dTheta, phiEndToPin, unusedQ, unusedB)) {
      return false;
    }
    noise.noalias() = step.q * phiEndToPin.transpose();
  } else {
    // The base lies inside the step: Cov(w, e_base) = Cov(n(end), n(base)) F_base^T, counted from the step's start.
    LiveStateMatrix covPinToEnd;
    if (ckptRing_.integrateSharedNoise(step.tStartNs, pinStampNs, step.tEndNs, dX, covPinToEnd)) {
      noise = covPinToEnd.transpose();
    } else if (!step.compound) {
      // A single step the ring holds no record of shares its noise in proportion to time.
      const auto dur = static_cast<double>(step.tEndNs - step.tStartNs);
      noise = (static_cast<double>(pinStampNs - step.tStartNs) / dur) * step.q;
    } else {
      return false;
    }
  }
  outDelta.resize(dX, kPoseTangentDim);
  outDelta.noalias() = noise * fBaseLive.transpose();
  return true;
}

inline void FixedMapSkfCompanion::foldSharedNoiseIntoVirtualPins(const PassivePredictOp & step)
{
  LiveBy6Matrix delta;
  for (PinnedSlotEntry & phys : pins_.mutablePhysicalSlots()) {
    if (!phys.active || phys.exportEpoch != exportEpoch_ || !phys.isVirtualPostCheckpoint ||
        phys.causalSharedNoiseFolded || phys.stamp.ns <= step.tStartNs) {
      continue;
    }
    if (sharedPinNoise(step, phys.stamp.ns, phys.causalFBaseLive, delta)) {
      storage_.addSlotLiveCrossCovariance(phys.storageSlot, delta);
    }
    phys.causalSharedNoiseFolded = step.tEndNs >= phys.stamp.ns;
  }
}

inline bool FixedMapSkfCompanion::predictImu(const ScanImuCompound & compound)
{
  if (!initialized_ || thetaCapacityExceeded_ || storage_.isOverflowLatched() || compound.substeps.empty() ||
      compound.tStartNs != liveStateStampNs_) {
    return false;
  }
  const int dX = storage_.liveDim();
  const int dTheta = storage_.thetaDim();
  for (const ImuSubstepRecord & sub : compound.substeps) {
    if (sub.dtNs <= 0 || sub.phiStep.rows() != dX || sub.phiStep.cols() != dX || sub.qStep.rows() != dX ||
        sub.qStep.cols() != dX || sub.bThetaStep.rows() != dX || sub.bThetaStep.cols() != dTheta ||
        !sub.phiStep.allFinite() || !sub.qStep.allFinite() || !sub.bThetaStep.allFinite() ||
        !sub.pEndOdom.allFinite() || !isValidUnitQuaternion(sub.qEndOdom) || !sub.timeJacobianEndOdom.allFinite()) {
      return false;
    }
  }

  CausalImuSegment seg;
  std::int64_t cursorNs = compound.tStartNs;
  for (const ImuSubstepRecord & sub : compound.substeps) {
    seg.tStartNs = cursorNs;
    seg.tEndNs = cursorNs + sub.dtNs;
    seg.fStep = sub.phiStep;
    seg.qStep = sub.qStep;
    seg.bThetaStep = sub.bThetaStep;
    seg.pEndOdom = sub.pEndOdom;
    seg.qEndOdom = sub.qEndOdom.normalized();
    seg.timeJacobianEndOdom = sub.timeJacobianEndOdom;
    ckptRing_.pushImuSegment(seg);
    cursorNs = seg.tEndNs;
  }

  // The product of the sub-steps the ring now holds is the one step the live state takes.
  LiveStateMatrix phi;
  LiveStateMatrix q;
  LiveThetaMatrix bTheta;
  const double xiDecay = gaitBiasDecay(1e-9 * static_cast<double>(cursorNs - compound.tStartNs));
  if (!ckptRing_.integrateImuInterval(compound.tStartNs, cursorNs, dX, dTheta, phi, q, bTheta) ||
      !storage_.predict(phi, q, bTheta, nullptr, xiDecay)) {
    return false;
  }
  foldSharedNoiseIntoVirtualPins(
    replayLog_.current()->recordPredict(compound.tStartNs, cursorNs, true, phi, q, nullptr, xiDecay));

  ++liveRevision_;
  liveStateStampNs_ = cursorNs;
  if (cursorNs > completeThrough_.ns) {
    completeThrough_.ns = cursorNs;
  }
  return true;
}

inline bool FixedMapSkfCompanion::onImuStep(const ImuStepWitness & witness)
{
  if (!initialized_ || thetaCapacityExceeded_ || storage_.isOverflowLatched()) {
    return false;
  }
  if (witness.tEndNs <= witness.tStartNs || !witness.pEndOdom.allFinite() || !isValidUnitQuaternion(witness.qEndOdom) ||
      !witness.timeJacobianEndOdom.allFinite()) {
    return false;
  }
  const double xiDecay = gaitBiasDecay(1e-9 * static_cast<double>(witness.tEndNs - witness.tStartNs));
  if (!storage_.predict(witness.fStep, witness.qStep, witness.bThetaStep, nullptr, xiDecay)) {
    return false;
  }

  foldSharedNoiseIntoVirtualPins(replayLog_.current()->recordPredict(
    witness.tStartNs, witness.tEndNs, false, witness.fStep, witness.qStep, nullptr, xiDecay));

  ++liveRevision_;
  liveStateStampNs_ = witness.tEndNs;
  if (witness.tEndNs > completeThrough_.ns) {
    completeThrough_.ns = witness.tEndNs;
  }

  CausalImuSegment seg;
  seg.tStartNs = witness.tStartNs;
  seg.tEndNs = witness.tEndNs;
  seg.fStep = witness.fStep;
  seg.qStep = witness.qStep;
  seg.bThetaStep = witness.bThetaStep;
  seg.pEndOdom = witness.pEndOdom;
  seg.qEndOdom = witness.qEndOdom.normalized();
  seg.timeJacobianEndOdom = witness.timeJacobianEndOdom;
  ckptRing_.pushImuSegment(seg);
  return true;
}

inline bool FixedMapSkfCompanion::recordCausalImuSegment(const CausalImuSegment & segment)
{
  if (!initialized_ || thetaCapacityExceeded_ || segment.tEndNs <= segment.tStartNs) {
    return false;
  }
  const int dX = storage_.liveDim();
  const int dTheta = storage_.thetaDim();
  if (segment.fStep.rows() != dX || segment.fStep.cols() != dX || segment.qStep.rows() != dX ||
      segment.qStep.cols() != dX || segment.bThetaStep.rows() != dX || segment.bThetaStep.cols() != dTheta ||
      !segment.fStep.allFinite() || !segment.qStep.allFinite() || !segment.bThetaStep.allFinite() ||
      !segment.pEndOdom.allFinite() || !isValidUnitQuaternion(segment.qEndOdom) ||
      !segment.timeJacobianEndOdom.allFinite()) {
    return false;
  }
  CausalImuSegment normalized = segment;
  normalized.qEndOdom.normalize();
  if (normalized.tEndNs > completeThrough_.ns) {
    completeThrough_.ns = normalized.tEndNs;
  }
  ckptRing_.pushImuSegment(normalized);
  return true;
}

inline bool FixedMapSkfCompanion::onTiltWindowClose(const TiltWindowCloseWitness & witness)
{
  if (!initialized_ || thetaCapacityExceeded_) {
    return false;
  }
  // Stage 2 (kMainFilterPose): ImuTiltReference is absent from map insertion; zero tilt coupling.
  if (cfg_.mapInsertionMode == MapInsertionPoseMode::kMainFilterPose) {
    return true;
  }
  if (!witness.closed || storage_.isOverflowLatched()) {
    return true;
  }
  if (!storage_.predict(witness.psiClose, witness.qEdge, witness.bThetaClose)) {
    return false;
  }
  replayLog_.current()->recordPredict(liveStateStampNs_, liveStateStampNs_, false, witness.psiClose, witness.qEdge);
  ++liveRevision_;
  // Q5 = A: Stage 1 walking window without proven kinematic envelope latches (kUnknown, kUnknown).
  if (!witness.windowStatic) {
    liveHasUnknownStochastic_ = true;
    stochasticRelationship_ = SourceRelationship::kUnknown;
    if (cfg_.hasProvenTiltMotionBound &&
        validateBoundBlock(cfg_.provenTiltMotionBound, static_cast<std::size_t>(kPoseTangentDim))) {
      stochasticBound_ = cfg_.provenTiltMotionBound;
    } else {
      stochasticBound_ = BoundBlock{};
      stochasticBound_.kind = BoundKind::kUnknown;
    }
  }
  return true;
}

inline bool FixedMapSkfCompanion::hitsUnknownStochasticAnchor(const LidarUpdateWitness & witness) const noexcept
{
  for (std::size_t h = 0; h < witness.hitSlots.size(); ++h) {
    const std::uint16_t slot = witness.hitSlots[h];
    const auto col = static_cast<Eigen::Index>(kPoseTangentDim * h);
    if (slot < slotHasUnknownStochastic_.size() && slotHasUnknownStochastic_[slot] != 0 &&
        !witness.wTop18.middleCols<kPoseTangentDim>(col).isZero(0.0)) {
      return true;
    }
  }
  return false;
}

inline void FixedMapSkfCompanion::clearUnknownStochasticAnchors() noexcept
{
  std::fill(slotHasUnknownStochastic_.begin(), slotHasUnknownStochastic_.end(), std::uint8_t{0});
}

inline bool FixedMapSkfCompanion::onLidarClusterUpdate(const LidarUpdateWitness & witness)
{
  if (!initialized_ || thetaCapacityExceeded_ || storage_.isOverflowLatched()) {
    return false;
  }

  const auto isPreEpochSlot = [this](std::uint16_t slot) noexcept {
    const SpatialAnchorRecord * rec = kfMgr_.anchorRecord(slot);
    return rec != nullptr && rec->bornExportEpoch < exportEpoch_;
  };

  // Detect hits on pre-epoch anchors retained after ResetFilterOnly / non-continuous recovery.
  bool hitPreEpoch = false;
  for (const std::uint16_t slot : witness.hitSlots) {
    if (isPreEpochSlot(slot)) {
      hitPreEpoch = true;
      break;
    }
  }

  if (witness.decoupledLivePrior) {
    storage_.scalePartitionStochasticBlocks(/*targetPreEpoch=*/false, 2.0, isPreEpochSlot);
    liveResetAlreadyDoubled_ = true;
  }
  if (hitPreEpoch && !preEpochAnchorsDecoupled_) {
    storage_.scalePartitionStochasticBlocks(/*targetPreEpoch=*/true, 2.0, isPreEpochSlot);
    preEpochAnchorsDecoupled_ = true;
  }

  const auto kHit = static_cast<int>(witness.hitSlots.size());
  const std::uint16_t * hitPtr = (kHit > 0) ? witness.hitSlots.data() : nullptr;
  if (!storage_.updateFixedMapSkf(witness.aTop18, hitPtr, kHit, witness.wTop18, witness.cThetaTop18, witness.qKTop18)) {
    return false;
  }
  replayLog_.current()->recordUpdate(witness.aTop18, witness.hitSlots, witness.wTop18);
  ++liveRevision_;
  // Monotonically latch pre-epoch contamination for the remainder of this export epoch.
  touchedPreEpochAnchor_ = touchedPreEpochAnchor_ || hitPreEpoch;
  // A nonzero gain on an anchor cloned from a tainted live state brings the unmodelled error back in,
  // whatever happened to the live covariance since. No envelope is proven for it through the gain. A row
  // without a keyframe for its map point does the same.
  if (!liveHasUnknownStochastic_ && (witness.unanchoredRows || hitsUnknownStochasticAnchor(witness))) {
    onUnwitnessedSource();
  }
  // Keep health_ == kLost intact until an explicit recovery epoch transition commits.
  if (health_ != FrontendHealth::kLost) {
    health_ = witness.degraded ? FrontendHealth::kDegraded : FrontendHealth::kHealthy;
  }
  return true;
}

inline void FixedMapSkfCompanion::onUnwitnessedSource() noexcept
{
  liveHasUnknownStochastic_ = true;
  stochasticRelationship_ = SourceRelationship::kUnknown;
  stochasticBound_ = BoundBlock{};
  stochasticBound_.kind = BoundKind::kUnknown;
}

inline bool FixedMapSkfCompanion::onLiveJosephStep(const LiveStateMatrix & aPost,
                                                   const LiveStateMatrix & qPost,
                                                   const LiveThetaMatrix & bThetaPost,
                                                   const LiveXiMatrix * bXiPost,
                                                   double xiDecay,
                                                   bool decoupledLivePrior)
{
  if (!initialized_ || thetaCapacityExceeded_ || storage_.isOverflowLatched()) {
    return false;
  }
  if (decoupledLivePrior) {
    const auto isPreEpochSlot = [this](std::uint16_t slot) noexcept {
      const SpatialAnchorRecord * rec = kfMgr_.anchorRecord(slot);
      return rec != nullptr && rec->bornExportEpoch < exportEpoch_;
    };
    storage_.scalePartitionStochasticBlocks(/*targetPreEpoch=*/false, 2.0, isPreEpochSlot);
    liveResetAlreadyDoubled_ = true;
  }
  if (!storage_.predict(aPost, qPost, bThetaPost, bXiPost, xiDecay)) {
    return false;
  }
  // A base pinned at a past stamp runs through this step as it does through a prediction of no duration.
  replayLog_.current()->recordPredict(liveStateStampNs_, liveStateStampNs_, false, aPost, qPost, bXiPost, xiDecay);
  ++liveRevision_;
  return true;
}

inline bool FixedMapSkfCompanion::onScanCommitted(const EndpointSummary & committedEndpoint,
                                                  const Eigen::Ref<const Eigen::MatrixXd> & fBaseLive,
                                                  const Eigen::Ref<const Eigen::MatrixXd> & lBaseTheta)
{
  if (!initialized_ || thetaCapacityExceeded_) {
    return false;
  }
  if (fBaseLive.rows() != kPoseTangentDim || fBaseLive.cols() != storage_.liveDim() ||
      lBaseTheta.rows() != kPoseTangentDim || lBaseTheta.cols() != storage_.thetaDim() || !fBaseLive.allFinite() ||
      !lBaseTheta.allFinite() || !detail::companion::isValidEndpointGeometry(committedEndpoint)) {
    return false;
  }

  ++scanSequence_;
  ++liveRevision_;
  latestEndpoint_ = committedEndpoint;
  latestEndpoint_.qOdomBase.normalize();
  latestFBaseLive_ = fBaseLive;
  latestLBaseTheta_ = lBaseTheta;
  liveStateStampNs_ = committedEndpoint.stamp.ns;
  if (committedEndpoint.stamp.ns > completeThrough_.ns || completeThrough_.clockDomain.empty()) {
    completeThrough_ = committedEndpoint.stamp;
  }

  pushCurrentCheckpoint();
  return true;
}

// The revisit gate input for the nearest exited-ball candidate of the current epoch and map generation;
// false when no gate applies. The exact rigid transport Gamma_{a->s} = [[I_3, -[p_s - p_a]_x], [0, I_3]]
// cancels the Odom yaw/translation gauge, and relCovAnchorToScan is expressed in the anchor body frame.
inline bool FixedMapSkfCompanion::prepareRevisitGate(const MapWriteWitness & witness,
                                                     const AnchorScanContext & scanCtx,
                                                     RevisitGateInput & outGate) const
{
  const std::optional<std::uint16_t> candSlot =
    kfMgr_.findNearestRevisitCandidate(scanCtx.positionOdom, scanCtx.currentExportEpoch, scanCtx.currentMapGeneration);
  const SpatialAnchorRecord * candRec = candSlot.has_value() ? kfMgr_.anchorRecord(*candSlot) : nullptr;
  if (candRec == nullptr) {
    return false;
  }
  const Matrix6d gammaCand = witness.gammaAnchorToCurOverride.value_or(
    detail::companion::makeRigidTransportGamma(candRec->positionOdom, scanCtx.positionOdom));
  if (witness.revisitGateOverride.has_value()) {
    outGate = *witness.revisitGateOverride;
    if (witness.useCompanionRelCovForRevisit && (!outGate.hasExplicitChi2 || !outGate.hasExplicitSigma10m) &&
        !outGate.relCovAnchorToScan.has_value()) {
      const Matrix6d deltaOdom = storage_.computeIntraAnchorDeltaSigma(*candSlot, witness.fWriteClone, gammaCand);
      outGate.relCovAnchorToScan = detail::companion::rotateCovarianceOdomToBody(candRec->rotationOdom, deltaOdom);
    }
    return true;
  }
  if (!witness.useCompanionRelCovForRevisit) {
    return false;
  }
  const Matrix6d deltaOdom = storage_.computeIntraAnchorDeltaSigma(*candSlot, witness.fWriteClone, gammaCand);
  outGate.relCovAnchorToScan = detail::companion::rotateCovarianceOdomToBody(candRec->rotationOdom, deltaOdom);
  return true;
}

inline MapWriteResult FixedMapSkfCompanion::onMapWriteCommitted(const MapWriteWitness & witness)
{
  MapWriteResult result;
  if (!initialized_ || thetaCapacityExceeded_) {
    result.decision.action = AnchorAction::kCapacityExceeded;
    return result;
  }
  if (storage_.isOverflowLatched() || kfMgr_.hasWritePoseBatch(witness.writeKey)) {
    result.decision.action = AnchorAction::kCapacityExceeded;
    return result;
  }
  if (!std::isfinite(witness.scanTimeSec) || !std::isfinite(witness.parkedDurationSec) ||
      !std::isfinite(witness.onlinePointSigma3mM) || !witness.positionOdom.allFinite() ||
      !isValidUnitQuaternion(witness.rotationOdom) || witness.fWriteClone.rows() != kPoseTangentDim ||
      witness.fWriteClone.cols() != storage_.liveDim() || !witness.fWriteClone.allFinite() ||
      witness.lWriteTheta.rows() != kPoseTangentDim || witness.lWriteTheta.cols() != storage_.thetaDim() ||
      !witness.lWriteTheta.allFinite() ||
      (witness.gammaAnchorToCurOverride.has_value() && !witness.gammaAnchorToCurOverride->allFinite())) {
    result.decision.action = AnchorAction::kCapacityExceeded;
    return result;
  }

  AnchorScanContext scanCtx;
  scanCtx.scanTimeSec = witness.scanTimeSec;
  scanCtx.positionOdom = witness.positionOdom;
  scanCtx.rotationOdom = witness.rotationOdom.normalized();
  scanCtx.parked = witness.parked;
  scanCtx.parkedDurationSec = witness.parkedDurationSec;
  scanCtx.onlinePointSigma3mM = witness.onlinePointSigma3mM;
  scanCtx.currentExportEpoch = exportEpoch_;
  scanCtx.currentMapGeneration = mapGeneration_;

  RevisitGateInput gateInput;
  result.decision =
    kfMgr_.selectAnchor(scanCtx, prepareRevisitGate(witness, scanCtx, gateInput) ? &gateInput : nullptr);

  if (result.decision.action == AnchorAction::kCreateNewAnchor) {
    const SlotAllocResult alloc =
      storage_.allocateClonedSlot(witness.fWriteClone, witness.lWriteTheta, SlotKind::kSpatialKeyframe, false);
    if (alloc.status != SlotAllocStatus::kOk) {
      result.decision.action = AnchorAction::kCapacityExceeded;
      result.decision.anchorSlot = kInvalidSlotIndex;
      kfMgr_.updateExitedBalls(scanCtx.positionOdom);
      return result;
    }
    const auto newSlot = static_cast<std::uint16_t>(alloc.slot);
    replayLog_.current()->recordSlotClone(newSlot, 0, witness.fWriteClone);
    slotHasUnknownStochastic_[newSlot] = liveHasUnknownStochastic_ ? 1 : 0;
    kfMgr_.registerCreatedAnchor(
      newSlot, witness.scanTimeSec, scanCtx.positionOdom, scanCtx.rotationOdom, exportEpoch_, mapGeneration_);
    result.decision.anchorSlot = alloc.slot;
    result.intraAnchorDeltaSigmaOdom = Matrix6d::Zero();
    kfMgr_.onWritePoseBatchStaged(witness.writeKey, newSlot, result.intraAnchorDeltaSigmaOdom);
    kfMgr_.updateExitedBalls(scanCtx.positionOdom);
    return result;
  }

  const auto anchorSlot = static_cast<std::uint16_t>(result.decision.anchorSlot);
  const SpatialAnchorRecord * anchorRec = kfMgr_.anchorRecord(anchorSlot);
  if (anchorRec != nullptr) {
    const Matrix6d gammaAnchor = witness.gammaAnchorToCurOverride.value_or(
      detail::companion::makeRigidTransportGamma(anchorRec->positionOdom, scanCtx.positionOdom));
    result.intraAnchorDeltaSigmaOdom =
      storage_.computeIntraAnchorDeltaSigma(anchorSlot, witness.fWriteClone, gammaAnchor);
  }
  kfMgr_.onWritePoseBatchStaged(witness.writeKey, anchorSlot, result.intraAnchorDeltaSigmaOdom);
  kfMgr_.updateExitedBalls(scanCtx.positionOdom);
  return result;
}

inline void FixedMapSkfCompanion::onNonWriteScan(double scanTimeSec,
                                                 double dtSec,
                                                 const Eigen::Vector3d & positionOdom,
                                                 bool parked) noexcept
{
  if (!initialized_) {
    return;
  }
  kfMgr_.onNonWriteScan(scanTimeSec, dtSec, positionOdom, parked);
}

inline std::size_t FixedMapSkfCompanion::onWritePosesRetired(const std::vector<WritePoseKey> & retiredKeys)
{
  if (!initialized_) {
    return 0;
  }
  kfMgr_.onWritePoseBatchesRetired(retiredKeys, retiredSlotsScratch_);
  for (const std::uint16_t slot : retiredSlotsScratch_) {
    storage_.retireSlot(slot);
    slotHasUnknownStochastic_[slot] = 0;
  }
  return retiredSlotsScratch_.size();
}

inline SlotAllocResult FixedMapSkfCompanion::allocateInternalAnchor(
  const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & fClone,
  const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & lTheta) noexcept
{
  if (!initialized_ || thetaCapacityExceeded_) {
    return {kInvalidSlotIndex, SlotAllocStatus::kInvalidDimensions};
  }
  const SlotAllocResult alloc = storage_.allocateClonedSlot(fClone, lTheta, SlotKind::kInternalAnchor, false);
  if (alloc.status == SlotAllocStatus::kOk) {
    replayLog_.current()->recordSlotClone(static_cast<std::uint16_t>(alloc.slot), 0, fClone);
  }
  return alloc;
}

inline bool FixedMapSkfCompanion::applyStaticHold(std::uint16_t internalAnchorSlot, double velSigma) noexcept
{
  if (!initialized_ || thetaCapacityExceeded_ || health_ == FrontendHealth::kLost || storage_.isOverflowLatched() ||
      storage_.slotKind(internalAnchorSlot) != SlotKind::kInternalAnchor) {
    return false;
  }
  if (!storage_.overwriteLivePoseFromSlot(internalAnchorSlot, velSigma)) {
    return false;
  }
  replayLog_.current()->recordStaticHold(internalAnchorSlot);
  ++liveRevision_;
  return true;
}

inline bool FixedMapSkfCompanion::retireInternalAnchor(std::uint16_t internalAnchorSlot) noexcept
{
  if (!initialized_ || storage_.slotKind(internalAnchorSlot) != SlotKind::kInternalAnchor) {
    return false;
  }
  return storage_.retireSlot(internalAnchorSlot);
}

inline bool FixedMapSkfCompanion::validateTransitionResets(const EpochTransition & transition) const noexcept
{
  const int dX = storage_.liveDim();
  const int dTheta = storage_.thetaDim();
  if (transition.resetPLl.has_value() != transition.resetJL.has_value()) {
    return false;
  }
  if (transition.resetPLl.has_value()) {
    if (transition.resetPLl->rows() != dX || transition.resetPLl->cols() != dX || !transition.resetPLl->allFinite() ||
        transition.resetJL->rows() != dX || transition.resetJL->cols() != dTheta || !transition.resetJL->allFinite()) {
      return false;
    }
  }
  if (transition.resetFBaseLive.has_value() &&
      (transition.resetFBaseLive->rows() != kPoseTangentDim || transition.resetFBaseLive->cols() != dX ||
       !transition.resetFBaseLive->allFinite())) {
    return false;
  }
  if (transition.resetLBaseTheta.has_value() &&
      (transition.resetLBaseTheta->rows() != kPoseTangentDim || transition.resetLBaseTheta->cols() != dTheta ||
       !transition.resetLBaseTheta->allFinite())) {
    return false;
  }
  if (transition.resetEndpoint.has_value() && !detail::companion::isValidEndpointGeometry(*transition.resetEndpoint)) {
    return false;
  }
  return true;
}

inline void FixedMapSkfCompanion::finishEpochTransition(const EpochTransition & transition)
{
  health_ = FrontendHealth::kHealthy;
  ++liveRevision_;
  // A continuous recovery keeps the live covariance, so it keeps whatever unmodelled error that carries.
  // Every other transition that ends here has just replaced the live covariance.
  const bool keepsLiveCovariance =
    transition.kind == EpochTransitionKind::kCommitRecoveryEpochOnCurrentMap && !transition.resetPLl.has_value();
  if (!keepsLiveCovariance) {
    liveHasUnknownStochastic_ = false;
    stochasticRelationship_ = SourceRelationship::kKnown;
    stochasticBound_ = BoundBlock{};
    stochasticBound_.kind = BoundKind::kUnknown;
    // A replaced covariance clears what the companion knew of the state, not what the state carries: one that
    // went on from an unwitnessed history is as unknown as before.
    thetaHistoryUnknown_ = transition.unwitnessedHistory;
    if (transition.unwitnessedHistory) {
      onUnwitnessedSource();
    }
  }
  if (transition.resetEndpoint.has_value()) {
    latestEndpoint_ = *transition.resetEndpoint;
    latestEndpoint_.qOdomBase.normalize();
    epochStartStampNs_ = latestEndpoint_.stamp.ns;
    completeThrough_ = latestEndpoint_.stamp;
  } else {
    epochStartStampNs_ = latestEndpoint_.stamp.ns;
  }
  liveStateStampNs_ = latestEndpoint_.stamp.ns;
  if (transition.resetFBaseLive.has_value()) {
    latestFBaseLive_ = *transition.resetFBaseLive;
  }
  if (transition.resetLBaseTheta.has_value()) {
    latestLBaseTheta_ = *transition.resetLBaseTheta;
  }
  ckptRing_.clear();
  replayLog_.reset(kCheckpointRingCapacity);
  pushCurrentCheckpoint();
}

inline void FixedMapSkfCompanion::applyResetPartitionScales(const EpochTransition & transition) noexcept
{
  bool hasPreAnchors = false;
  bool anyPreLidar = false;
  bool anyPreWheel = false;
  bool anyPreXi = false;
  const int dTheta = storage_.thetaDim();
  for (const std::uint16_t s : storage_.activeSlots()) {
    const SpatialAnchorRecord * rec = kfMgr_.anchorRecord(s);
    if (rec == nullptr || rec->bornExportEpoch >= exportEpoch_) {
      continue;
    }
    hasPreAnchors = true;
    const Eigen::Index off = storage_.poseOffset(s);
    if (dTheta >= 7 && !storage_.jB().block<kPoseTangentDim, 7>(off, 0).isZero(0.0)) {
      anyPreLidar = true;
    }
    if (dTheta > 7 && !storage_.jB().block(off, 7, kPoseTangentDim, dTheta - 7).isZero(0.0)) {
      anyPreWheel = true;
    }
    if (!storage_.mB().middleRows<kPoseTangentDim>(off).isZero(0.0)) {
      anyPreXi = true;
    }
  }
  const bool resetJLZeroLidar =
    !transition.resetJL.has_value() || transition.resetJL->cols() < 7 || transition.resetJL->leftCols<7>().isZero(0.0);
  const bool resetJLZeroWheel = !transition.resetJL.has_value() || transition.resetJL->cols() <= 7 ||
                                transition.resetJL->rightCols(transition.resetJL->cols() - 7).isZero(0.0);
  const bool resetMLZero = !transition.resetML.has_value() || transition.resetML->isZero(0.0);
  const bool lidarScaled = transition.lidarThetaScale.has_value() ? (*transition.lidarThetaScale > 1.0 + 1e-9)
                                                                  : (anyPreLidar && resetJLZeroLidar);
  const bool wheelScaled = transition.wheelThetaScale.has_value() ? (*transition.wheelThetaScale > 1.0 + 1e-9)
                                                                  : (anyPreWheel && resetJLZeroWheel);
  const bool xiScaled = transition.xiScale.has_value() ? (*transition.xiScale > 1.0 + 1e-9) : (anyPreXi && resetMLZero);
  storage_.applyIdempotentResetScales(lidarScaled, wheelScaled, xiScaled);
  preEpochAnchorsDecoupled_ = !hasPreAnchors;
  liveResetAlreadyDoubled_ = !hasPreAnchors || transition.liveResetAlreadyDoubled;
}

inline bool FixedMapSkfCompanion::applyRecoveryEpochTransition(const EpochTransition & transition)
{
  if (!validateTransitionResets(transition)) {
    return false;
  }
  const std::uint64_t oldEpoch = exportEpoch_;
  ++exportEpoch_;
  if (transition.incrementCoordinateEpoch) {
    ++coordinateEpoch_;
  }
  pins_.expireAll(oldEpoch, storage_, true);
  storage_.retireAllOfKind(SlotKind::kInternalAnchor);
  kfMgr_.breakFirstPassChain();
  if (transition.resetPLl.has_value() && transition.resetJL.has_value()) {
    touchedPreEpochAnchor_ = false;
    // Explicit non-continuous live reset: do NOT retag old anchors to new exportEpoch.
    if (!storage_.resetLiveOnly(*transition.resetPLl,
                                *transition.resetJL,
                                transition.resetML.has_value() ? &(*transition.resetML) : nullptr)) {
      return false;
    }
    applyResetPartitionScales(transition);
  } else {
    // Continuous recovery on current map: SKF stayed live during kLost observation.
    kfMgr_.retagActiveAnchorsOnGeneration(mapGeneration_, oldEpoch, exportEpoch_);
  }
  // Note: overflowLatched_ is intentionally NOT cleared without clearing the map
  // (kResetMapOnly/kResetMapAndFilter).
  finishEpochTransition(transition);
  return true;
}

inline bool FixedMapSkfCompanion::applyResetFilterOnlyTransition(const EpochTransition & transition)
{
  if (!validateTransitionResets(transition)) {
    return false;
  }
  const std::uint64_t oldEpoch = exportEpoch_;
  ++exportEpoch_;
  if (transition.incrementCoordinateEpoch) {
    ++coordinateEpoch_;
  }
  pins_.expireAll(oldEpoch, storage_, true);
  storage_.retireAllOfKind(SlotKind::kInternalAnchor);
  kfMgr_.breakFirstPassChain();
  if (transition.resetPLl.has_value() && transition.resetJL.has_value()) {
    if (!storage_.resetLiveOnly(*transition.resetPLl,
                                *transition.resetJL,
                                transition.resetML.has_value() ? &(*transition.resetML) : nullptr)) {
      return false;
    }
  } else {
    const LiveStateMatrix defaultP = LiveStateMatrix::Identity(storage_.liveDim(), storage_.liveDim());
    const LiveThetaMatrix defaultJ = LiveThetaMatrix::Zero(storage_.liveDim(), storage_.thetaDim());
    storage_.resetLiveOnly(defaultP, defaultJ);
  }
  touchedPreEpochAnchor_ = false;
  applyResetPartitionScales(transition);
  finishEpochTransition(transition);
  return true;
}

inline bool FixedMapSkfCompanion::applyResetMapAndFilterTransition(const EpochTransition & transition)
{
  if (!validateTransitionResets(transition)) {
    return false;
  }
  const std::uint64_t oldEpoch = exportEpoch_;
  ++exportEpoch_;
  if (transition.incrementCoordinateEpoch) {
    ++coordinateEpoch_;
  }
  ++mapGeneration_;
  pins_.expireAll(oldEpoch, storage_, false);
  kfMgr_.clear();
  clearUnknownStochasticAnchors();
  if (transition.resetPLl.has_value() && transition.resetJL.has_value()) {
    if (!storage_.resetAll(*transition.resetPLl,
                           *transition.resetJL,
                           transition.resetML.has_value() ? &(*transition.resetML) : nullptr)) {
      return false;
    }
  } else {
    const LiveStateMatrix defaultP = LiveStateMatrix::Identity(storage_.liveDim(), storage_.liveDim());
    const LiveThetaMatrix defaultJ = LiveThetaMatrix::Zero(storage_.liveDim(), storage_.thetaDim());
    storage_.resetAll(defaultP, defaultJ);
  }
  touchedPreEpochAnchor_ = false;
  preEpochAnchorsDecoupled_ = true;
  liveResetAlreadyDoubled_ = true;
  finishEpochTransition(transition);
  return true;
}

inline bool FixedMapSkfCompanion::onEpochTransition(const EpochTransition & transition)
{
  if (!initialized_ || thetaCapacityExceeded_) {
    return false;
  }

  switch (transition.kind) {
    case EpochTransitionKind::kEnterLost: {
      health_ = FrontendHealth::kLost;
      pins_.expireAll(exportEpoch_, storage_, true);
      storage_.retireAllOfKind(SlotKind::kInternalAnchor);
      kfMgr_.breakFirstPassChain();
      return true;
    }
    case EpochTransitionKind::kCommitRecoveryEpochOnCurrentMap:
      return applyRecoveryEpochTransition(transition);
    case EpochTransitionKind::kResetFilterOnly:
      return applyResetFilterOnlyTransition(transition);
    case EpochTransitionKind::kResetMapOnly: {
      // The map goes; the live covariance, and any unmodelled error in it, stays.
      ++mapGeneration_;
      kfMgr_.clear();
      storage_.retireAllOfKind(SlotKind::kSpatialKeyframe);
      clearUnknownStochasticAnchors();
      preEpochAnchorsDecoupled_ = true;
      liveResetAlreadyDoubled_ = true;
      return true;
    }
    case EpochTransitionKind::kResetMapAndFilter:
      return applyResetMapAndFilterTransition(transition);
    case EpochTransitionKind::kSetPriorMapActive: {
      priorMapActive_ = transition.priorMapActive;
      return true;
    }
  }
  return false;
}

inline void FixedMapSkfCompanion::reportScanDegraded(bool degraded) noexcept
{
  if (initialized_ && !thetaCapacityExceeded_ && health_ != FrontendHealth::kLost) {
    health_ = degraded ? FrontendHealth::kDegraded : FrontendHealth::kHealthy;
  }
}

inline PinError FixedMapSkfCompanion::checkPinPreconditions(const ClockStamp & targetStamp) const noexcept
{
  if (thetaCapacityExceeded_) {
    return PinError::kThetaColCapacityExceeded;
  }
  if (!initialized_) {
    return PinError::kFrontendLost;
  }
  if (priorMapActive_) {
    return PinError::kPriorMapSourceUnknown;
  }
  if (health_ == FrontendHealth::kLost) {
    return PinError::kFrontendLost;
  }
  if (storage_.isOverflowLatched()) {
    return PinError::kCompanionResourceOverflow;
  }
  if (touchedPreEpochAnchor_) {
    return PinError::kTargetBeforeCheckpointHorizon;
  }
  if (targetStamp.clockDomain != cfg_.clockDomain || targetStamp.clockEpoch != cfg_.clockEpoch) {
    return PinError::kClockDomainMismatch;
  }
  if (targetStamp.ns > completeThrough_.ns) {
    return PinError::kTargetInFuture;
  }
  if (targetStamp.ns < pinHorizonFloorNs()) {
    return PinError::kTargetBeforeCheckpointHorizon;
  }

  return PinError::kNone;
}

inline bool FixedMapSkfCompanion::preparePinCloneMatrices(const ClockStamp & targetStamp,
                                                          EndpointSummary & pinEndpoint,
                                                          Row6xLiveMatrix & fClone,
                                                          JacobianThetaMatrix & lClone,
                                                          Matrix6d & qExtra,
                                                          std::optional<ReconstructedEndpoint> & reconOpt) const
{
  const int dX = storage_.liveDim();
  const int dTheta = storage_.thetaDim();
  if (targetStamp.ns == latestEndpoint_.stamp.ns && liveStateStampNs_ == latestEndpoint_.stamp.ns) {
    pinEndpoint.construction = EndpointConstruction::kCommittedFeScan;
  } else if (targetStamp.ns > latestEndpoint_.stamp.ns && liveStateStampNs_ == latestEndpoint_.stamp.ns) {
    reconOpt = ckptRing_.reconstructFromLatest(targetStamp.ns);
    if (!reconOpt.has_value()) {
      return false;
    }
    pinEndpoint = reconOpt->endpoint;
    fClone.resize(kPoseTangentDim, dX);
    fClone.noalias() = reconOpt->fBaseLive * reconOpt->phiFromCheckpoint;
    lClone.resize(kPoseTangentDim, dTheta);
    if (dTheta > 0) {
      lClone.noalias() = reconOpt->fBaseLive * reconOpt->deltaBTheta + reconOpt->lBaseTheta;
    }
    Row6xLiveMatrix fQ(kPoseTangentDim, dX);
    fQ.noalias() = reconOpt->fBaseLive * reconOpt->qAdded;
    qExtra.noalias() = fQ * reconOpt->fBaseLive.transpose();
  } else {
    // Target predates the latest committed scan without an existing alias, or companion is mid-scan.
    return false;
  }

  return true;
}

inline void FixedMapSkfCompanion::accumulateVirtualPinSharedNoise(std::uint16_t storageSlot,
                                                                  const ClockStamp & targetStamp,
                                                                  const Matrix6d & qExtra,
                                                                  const ReconstructedEndpoint & recon)
{
  const int dX = storage_.liveDim();
  if (!qExtra.isZero(0.0)) {
    storage_.addAdditionalSlotDiagonalCovariance(storageSlot, qExtra);
  }
  // The IMU noise since the checkpoint that this base shares with every other active base reconstructed
  // from the same checkpoint: Cov(e_low, e_high) = F_low Cov(n(t_low), n(t_high)) F_high^T.
  for (const PinnedSlotEntry & other : pins_.physicalSlots()) {
    if (!other.active || other.exportEpoch != exportEpoch_ || !other.isVirtualPostCheckpoint ||
        other.causalBaseScanSeq != recon.checkpointScanSeq) {
      continue;
    }
    const bool otherFirst = other.stamp.ns <= targetStamp.ns;
    LiveStateMatrix covLowHigh;
    if (!ckptRing_.integrateSharedNoise(recon.checkpointStampNs,
                                        std::min(other.stamp.ns, targetStamp.ns),
                                        std::max(other.stamp.ns, targetStamp.ns),
                                        dX,
                                        covLowHigh)) {
      continue;
    }
    const Row6xLiveMatrix & fLow = otherFirst ? other.causalFBaseLive : recon.fBaseLive;
    const Row6xLiveMatrix & fHigh = otherFirst ? recon.fBaseLive : other.causalFBaseLive;
    Row6xLiveMatrix fLowCov(kPoseTangentDim, dX);
    fLowCov.noalias() = fLow * covLowHigh;
    Matrix6d deltaLowHigh;
    deltaLowHigh.noalias() = fLowCov * fHigh.transpose();
    storage_.addCrossSlotCovariance(
      otherFirst ? other.storageSlot : storageSlot, otherFirst ? storageSlot : other.storageSlot, deltaLowHigh);
  }
}

inline PinOutcome FixedMapSkfCompanion::pinBase(const ConsumerId & consumer,
                                                ConsumerRole role,
                                                const ClockStamp & targetStamp,
                                                const ObservationId & callerObsId,
                                                bool reclaimSingleInstanceRole)
{
  PinOutcome out;
  out.error = checkPinPreconditions(targetStamp);
  if (out.error != PinError::kNone)
    return out;

  const bool doReclaim = reclaimSingleInstanceRole && isSingleInstanceRole(role) && consumer != ConsumerId{};
  if (!doReclaim) {
    if (pins_.tryResolveExistingOrAlias(consumer, role, targetStamp, callerObsId, exportEpoch_, storage_, out)) {
      return out;
    }
    const PinError capErr = pins_.checkNewPhysicalSlotCapacity(role);
    if (capErr != PinError::kNone) {
      out.error = capErr;
      return out;
    }
  } else {
    out.error = pins_.checkCapacityAfterForeignRoleReclaim(consumer, role, targetStamp, exportEpoch_);
    if (out.error != PinError::kNone) {
      return out;
    }
    if (pins_.hasActiveSlotAtStamp(targetStamp, exportEpoch_)) {
      reclaimForeignRoleSlotsExceptStamp(role, consumer, targetStamp);
      if (pins_.tryResolveExistingOrAlias(consumer, role, targetStamp, callerObsId, exportEpoch_, storage_, out)) {
        if (out.error == PinError::kNone) {
          reclaimSingleInstanceRoleSlots(role, consumer);
          if (const PinnedSlotEntry * phys = pins_.lookupActiveHandleSlot(out.receipt.pinHandleId, exportEpoch_)) {
            out.receipt.aliased = (phys->refCount > 1U);
            out.receipt.refCount = phys->refCount;
          }
        }
        return out;
      }
    }
  }

  if (liveStateStampNs_ == latestEndpoint_.stamp.ns && targetStamp.ns >= latestEndpoint_.stamp.ns) {
    return pinFromLiveState(consumer, role, targetStamp, callerObsId, doReclaim);
  }
  // The live state has moved past the stamp: rebuild the base at its checkpoint and repeat on it what
  // happened since.
  PastPinPlan plan;
  if (!preparePastPin(targetStamp, plan) || !replayPastPin(targetStamp, plan)) {
    out.error = PinError::kTargetBeforeCheckpointHorizon;
    return out;
  }
  if (doReclaim) {
    reclaimSingleInstanceRoleSlots(role, consumer);
  }
  return commitPastPin(consumer, role, targetStamp, callerObsId, plan);
}

inline bool FixedMapSkfCompanion::preparePastPin(const ClockStamp & targetStamp, PastPinPlan & plan)
{
  const int dX = storage_.liveDim();
  const int dTheta = storage_.thetaDim();
  const ScanCheckpoint * ckpt = nullptr;
  const std::optional<ReconstructedEndpoint> recon = ckptRing_.reconstructAt(targetStamp.ns, exportEpoch_, &ckpt);
  if (!recon.has_value() || ckpt == nullptr || replayLog_.find(exportEpoch_, ckpt->scanSequence) == nullptr) {
    return false;
  }
  plan.checkpoint = ckpt;
  plan.recon = *recon;
  plan.fClone.resize(kPoseTangentDim, dX);
  plan.fClone.noalias() = recon->fBaseLive * recon->phiFromCheckpoint;
  plan.lClone.resize(kPoseTangentDim, dTheta);
  plan.jSelf.resize(kPoseTangentDim, dTheta);
  if (dTheta > 0) {
    plan.lClone.noalias() = recon->fBaseLive * recon->deltaBTheta + recon->lBaseTheta;
    plan.jSelf.noalias() = plan.fClone * ckpt->jL + plan.lClone;
  }
  Row6xLiveMatrix fQ(kPoseTangentDim, dX);
  fQ.noalias() = recon->fBaseLive * recon->qAdded;
  plan.qExtra.noalias() = fQ * recon->fBaseLive.transpose();

  // The blocks a clone of the checkpoint's live state has: its own covariance and Cov(x_L, e_base).
  Row6xLiveMatrix pNewL(kPoseTangentDim, dX);
  pNewL.noalias() = plan.fClone * ckpt->pLl;
  plan.pSelf.noalias() = plan.fClone * pNewL.transpose();
  plan.pSelf = (0.5 * (plan.pSelf + plan.pSelf.transpose())).eval();
  plan.mSelf.noalias() = plan.fClone * ckpt->mL;
  plan.column = pNewL.transpose();
  return true;
}

// Repeats every frame from the base's checkpoint to the live state on the base's column, and collects
// Cov(e_B, e_base) of every slot B on the way. False when a frame or a block is missing.
inline bool FixedMapSkfCompanion::replayPastPin(const ClockStamp & targetStamp, PastPinPlan & plan)
{
  const std::uint64_t firstSeq = plan.checkpoint->scanSequence;
  replay_.begin(storage_.totalSlotCapacity());
  replay_.seedAnchors(*replayLog_.find(exportEpoch_, firstSeq), plan.fClone);
  for (const CheckpointPinnedCross & entry : plan.checkpoint->pinnedCross) {
    if (entry.active) {
      Matrix6d basePin;
      basePin.noalias() = plan.fClone * entry.pLPin;
      replay_.setPin(entry.pinInstanceSeq, basePin.transpose());
    }
  }
  if (targetStamp.ns == plan.recon.checkpointStampNs) {
    replay_.keepColumn(firstSeq, plan.column);
  }

  const auto addSharedNoise = [this, &targetStamp, &plan](const PassivePredictOp & op, LiveBy6Matrix & column) {
    LiveBy6Matrix delta;
    if (sharedPinNoise(op, targetStamp.ns, plan.recon.fBaseLive, delta)) {
      column += delta;
    }
  };
  for (std::uint64_t seq = firstSeq; seq <= scanSequence_; ++seq) {
    const PassiveReplayFrame * frame = replayLog_.find(exportEpoch_, seq);
    if (frame == nullptr || !replay_.applyFrame(*frame, plan.column, addSharedNoise, &plan.mSelf)) {
      return false;
    }
    if (seq < scanSequence_) {
      replay_.keepColumn(seq + 1, plan.column);
    }
  }

  for (const std::uint16_t slot : storage_.activeSlots()) {
    const bool known = storage_.slotKind(slot) == SlotKind::kPinnedBase
                         ? replay_.pin(pins_.pinInstanceAtSlot(slot)) != nullptr
                         : replay_.anchor(slot) != nullptr;
    if (!known) {
      return false;
    }
  }
  return true;
}

inline PinOutcome FixedMapSkfCompanion::commitPastPin(const ConsumerId & consumer,
                                                      ConsumerRole role,
                                                      const ClockStamp & targetStamp,
                                                      const ObservationId & callerObsId,
                                                      const PastPinPlan & plan)
{
  PinOutcome out;
  const SlotAllocResult alloc =
    storage_.allocateClonedSlot(plan.fClone, plan.lClone, SlotKind::kPinnedBase, role == ConsumerRole::kYawTracker);
  if (alloc.status != SlotAllocStatus::kOk) {
    out.error = alloc.status == SlotAllocStatus::kTrackerSlotQuotaExceeded ? PinError::kTrackerSlotQuotaExceeded
                                                                           : PinError::kPinCapacityExceeded;
    return out;
  }
  const auto slot = static_cast<std::uint16_t>(alloc.slot);
  // The clone just made is of the present live state; the base is of the checkpoint's.
  storage_.overwriteSlotBlocks(
    slot,
    plan.pSelf,
    plan.jSelf,
    plan.column,
    [this](std::uint16_t other) {
      return storage_.slotKind(other) == SlotKind::kPinnedBase ? *replay_.pin(pins_.pinInstanceAtSlot(other))
                                                               : *replay_.anchor(other);
    },
    &plan.mSelf);
  accumulateVirtualPinSharedNoise(slot, targetStamp, plan.qExtra, plan.recon);

  out = pins_.registerNewPhysicalPin(consumer, role, callerObsId, slot, exportEpoch_, plan.recon.endpoint);
  PinnedSlotEntry * phys =
    out.error == PinError::kNone ? pins_.mutablePhysicalSlot(out.receipt.physicalSlotIndex) : nullptr;
  if (phys == nullptr) {
    return out;
  }
  phys->isVirtualPostCheckpoint = targetStamp.ns > plan.recon.checkpointStampNs;
  phys->causalSharedNoiseFolded = liveStateStampNs_ >= targetStamp.ns;
  phys->causalBaseScanSeq = plan.recon.checkpointScanSeq;
  phys->causalBaseStampNs = plan.recon.checkpointStampNs;
  phys->causalFBaseLive = plan.recon.fBaseLive;
  phys->causalPhiFromBase = plan.recon.phiFromCheckpoint;

  // The base enters the history as if pinned on time: its clone at the head of its frame, and its
  // column in every checkpoint since.
  replayLog_.find(exportEpoch_, plan.recon.checkpointScanSeq)
    ->recordSlotClone(slot, phys->pinInstanceSeq, plan.fClone, true);
  for (std::size_t i = 0; i < replay_.keptColumnCount(); ++i) {
    if (ScanCheckpoint * ckpt = ckptRing_.findMutable(exportEpoch_, replay_.keptColumnScanSequence(i))) {
      ckpt->recordPinnedCross(slot, phys->pinInstanceSeq, replay_.keptColumn(i));
    }
  }
  return out;
}

// A base at or after the latest committed scan while the live state is still at that scan: a clone of
// the live state, carried forward over the recorded IMU when the stamp is later.
inline PinOutcome FixedMapSkfCompanion::pinFromLiveState(const ConsumerId & consumer,
                                                         ConsumerRole role,
                                                         const ClockStamp & targetStamp,
                                                         const ObservationId & callerObsId,
                                                         bool reclaimSingleInstanceRole)
{
  PinOutcome out;
  EndpointSummary pinEndpoint = latestEndpoint_;
  Row6xLiveMatrix fClone = latestFBaseLive_;
  JacobianThetaMatrix lClone = latestLBaseTheta_;
  Matrix6d qExtra = Matrix6d::Zero();
  std::optional<ReconstructedEndpoint> reconOpt;

  if (!preparePinCloneMatrices(targetStamp, pinEndpoint, fClone, lClone, qExtra, reconOpt)) {
    out.error = PinError::kTargetBeforeCheckpointHorizon;
    return out;
  }
  if (reclaimSingleInstanceRole) {
    reclaimSingleInstanceRoleSlots(role, consumer);
  }

  const bool isTracker = (role == ConsumerRole::kYawTracker);
  const SlotAllocResult alloc = storage_.allocateClonedSlot(fClone, lClone, SlotKind::kPinnedBase, isTracker);
  if (alloc.status == SlotAllocStatus::kTrackerSlotQuotaExceeded) {
    out.error = PinError::kTrackerSlotQuotaExceeded;
    return out;
  }
  if (alloc.status != SlotAllocStatus::kOk) {
    out.error = PinError::kPinCapacityExceeded;
    return out;
  }

  const auto storageSlot = static_cast<std::uint16_t>(alloc.slot);
  if (reconOpt)
    accumulateVirtualPinSharedNoise(storageSlot, targetStamp, qExtra, *reconOpt);

  PinOutcome regOut = pins_.registerNewPhysicalPin(consumer, role, callerObsId, storageSlot, exportEpoch_, pinEndpoint);
  if (regOut.error == PinError::kNone) {
    PinnedSlotEntry * phys = pins_.mutablePhysicalSlot(regOut.receipt.physicalSlotIndex);
    if (phys != nullptr) {
      replayLog_.current()->recordSlotClone(storageSlot, phys->pinInstanceSeq, fClone);
      if (reconOpt) {
        phys->isVirtualPostCheckpoint = true;
        phys->causalSharedNoiseFolded = false;
        phys->causalBaseScanSeq = reconOpt->checkpointScanSeq;
        phys->causalBaseStampNs = reconOpt->checkpointStampNs;
        phys->causalFBaseLive = reconOpt->fBaseLive;
        phys->causalPhiFromBase = reconOpt->phiFromCheckpoint;
      } else if (ScanCheckpoint * latestCkpt = ckptRing_.latestMutable(); latestCkpt != nullptr) {
        phys->liveRevisionAtClone = liveRevision_;
        phys->causalBaseScanSeq = latestCkpt->scanSequence;
        phys->causalBaseStampNs = latestCkpt->endpoint.stamp.ns;
        LiveBy6Matrix pLPin;
        if (storage_.extractSlotLiveCross(storageSlot, pLPin)) {
          latestCkpt->recordPinnedCross(storageSlot, phys->pinInstanceSeq, pLPin);
        }
      }
    }
  }
  return regOut;
}

inline ReleaseStatus FixedMapSkfCompanion::releaseBase(const ConsumerId & consumer, std::uint64_t handleId) noexcept
{
  std::optional<RetiredPinIdentity> retired;
  const auto status = pins_.release(consumer, handleId, exportEpoch_, storage_, &retired);
  if (retired) {
    ckptRing_.dropPinnedCross(*retired);
  }
  return status;
}

inline std::size_t FixedMapSkfCompanion::reclaimForeignRoleSlotsExceptStamp(ConsumerRole role,
                                                                            const ConsumerId & activeConsumer,
                                                                            const ClockStamp & keepStamp) noexcept
{
  std::size_t released = 0;
  if (!isSingleInstanceRole(role) || activeConsumer == ConsumerId{}) {
    return released;
  }
  while (const PinHandleEntry * stale = pins_.findForeignRoleHandleExceptStamp(role, activeConsumer, keepStamp)) {
    const ConsumerId owner = stale->consumer;
    releaseBase(owner, stale->handleId);
    ++released;
  }
  return released;
}

inline std::size_t FixedMapSkfCompanion::reclaimSingleInstanceRoleSlots(ConsumerRole role,
                                                                        const ConsumerId & activeConsumer) noexcept
{
  std::size_t released = 0;
  if (!isSingleInstanceRole(role) || activeConsumer == ConsumerId{}) {
    return released;
  }
  while (const PinHandleEntry * stale = pins_.findForeignRoleHandle(role, activeConsumer)) {
    const ConsumerId owner = stale->consumer;
    releaseBase(owner, stale->handleId);
    ++released;
  }
  return released;
}

inline std::int64_t FixedMapSkfCompanion::pinHorizonFloorNs() const noexcept
{
  return std::max(epochStartStampNs_,
                  std::max(ckptRing_.earliestStampNs(), completeThrough_.ns - kMaxCheckpointHistoryNs));
}

inline void FixedMapSkfCompanion::computeAvailability(Availability & outAvail,
                                                      UnavailableReason & outReason) const noexcept
{
  if (thetaCapacityExceeded_) {
    outAvail = Availability::kNotAvailable;
    outReason = UnavailableReason::kThetaColCapacityExceeded;
    return;
  }
  if (!initialized_) {
    outAvail = Availability::kNotAvailable;
    outReason = UnavailableReason::kHistoryIncomplete;
    return;
  }
  // LOST first: whatever else holds, a LOST front end has no evidence because it is LOST.
  if (health_ == FrontendHealth::kLost) {
    outAvail = Availability::kNotAvailable;
    outReason = UnavailableReason::kFrontendLost;
    return;
  }
  if (priorMapActive_) {
    outAvail = Availability::kNotAvailable;
    outReason = UnavailableReason::kPriorMapSourceUnknown;
    return;
  }
  if (storage_.isOverflowLatched()) {
    outAvail = Availability::kNotAvailable;
    outReason = UnavailableReason::kResourceOverflow;
    return;
  }
  if (touchedPreEpochAnchor_) {
    outAvail = Availability::kNotAvailable;
    outReason = UnavailableReason::kHistoryIncomplete;
    return;
  }
  outAvail = Availability::kAvailable;
  outReason = UnavailableReason::kNone;
}

inline RelativeEvidenceV2 FixedMapSkfCompanion::makeUnavailableEvidence(FrontendHealth health,
                                                                        UnavailableReason reason) const
{
  RelativeEvidenceV2 ev;
  ev.contractVersion = kContractVersionV2;
  ev.contractHash = cfg_.contractHash;
  ev.producerInstance = cfg_.producerInstance;
  ev.exportEpoch = exportEpoch_;
  ev.coordinateEpoch = coordinateEpoch_;
  ev.mapGeneration = mapGeneration_;
  ev.modelId = cfg_.modelId;
  ev.availability = Availability::kNotAvailable;
  ev.health = health;
  ev.unavailableReason = reason;
  ev.boundMethod = BoundMethod::kUnspecified;
  ev.stochasticRelationship = SourceRelationship::kUnspecified;
  ev.stochasticBound.kind = BoundKind::kUnknown;
  ev.hasNumericPayload = false;
  ev.sigmaStoch = Matrix6d::Zero();
  ev.thetaCols = 0;
  ev.thetaLayout.clear();
  ev.jTheta = JacobianThetaMatrix::Zero(kPoseTangentDim, 0);
  return ev;
}

inline RelativeEvidenceV2 FixedMapSkfCompanion::buildPairwiseEvidence(const EndpointSummary & epA,
                                                                      const EndpointSummary & epB,
                                                                      const PairwiseSlotBlocks & blocks,
                                                                      bool sameLiveClone) const
{
  if (epA.stamp.ns > epB.stamp.ns) {
    return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
  }

  const Eigen::Matrix3d rA = epA.qOdomBase.normalized().toRotationMatrix();
  const Eigen::Matrix3d rB = epB.qOdomBase.normalized().toRotationMatrix();
  const Matrix6x12d jAb = makeRelativePoseJacobian(rA, epA.pOdomBase, epB.pOdomBase);

  Eigen::Matrix<double, 2 * kPoseTangentDim, 2 * kPoseTangentDim> pJoint;
  pJoint.topLeftCorner<kPoseTangentDim, kPoseTangentDim>() = blocks.pAA;
  pJoint.topRightCorner<kPoseTangentDim, kPoseTangentDim>() = blocks.pAB;
  pJoint.bottomLeftCorner<kPoseTangentDim, kPoseTangentDim>() = blocks.pAB.transpose();
  pJoint.bottomRightCorner<kPoseTangentDim, kPoseTangentDim>() = blocks.pBB;

  Matrix6d sigmaStoch = jAb * pJoint * jAb.transpose();
  sigmaStoch = (0.5 * (sigmaStoch + sigmaStoch.transpose())).eval();

  const int dTheta = storage_.thetaDim();
  JacobianThetaMatrix jTheta = JacobianThetaMatrix::Zero(kPoseTangentDim, dTheta);
  if (dTheta > 0) {
    Eigen::Matrix<double, 2 * kPoseTangentDim, Eigen::Dynamic, Eigen::RowMajor, 2 * kPoseTangentDim, kMaxThetaCols>
      jStack(2 * kPoseTangentDim, dTheta);
    jStack.topRows<kPoseTangentDim>() = blocks.jA;
    jStack.bottomRows<kPoseTangentDim>() = blocks.jB;
    jTheta.noalias() = jAb * jStack;
  }

  RelativeEvidenceV2 ev;
  ev.contractVersion = kContractVersionV2;
  ev.contractHash = cfg_.contractHash;
  ev.producerInstance = cfg_.producerInstance;
  ev.exportEpoch = exportEpoch_;
  ev.coordinateEpoch = coordinateEpoch_;
  ev.mapGeneration = mapGeneration_;
  ev.modelId = cfg_.modelId;
  ev.availability = Availability::kAvailable;
  ev.health = health_;
  ev.unavailableReason = UnavailableReason::kNone;
  ev.boundMethod = BoundMethod::kExactSpatialKeyframe;
  // Two endpoints that are one clone of the live state differ by exactly zero, so no source reaches the
  // relative, modelled or not. Any other pair inherits what the live state carries, and nothing is known
  // of it while the live state misses measurement updates of the main filter.
  if (sameLiveClone) {
    ev.stochasticRelationship = SourceRelationship::kKnown;
    ev.stochasticBound.kind = BoundKind::kUnknown;
  } else if (!cfg_.liveSourcesWitnessed) {
    ev.stochasticRelationship = SourceRelationship::kUnknown;
    ev.stochasticBound.kind = BoundKind::kUnknown;
  } else {
    ev.stochasticRelationship = stochasticRelationship_;
    ev.stochasticBound = stochasticBound_;
  }
  ev.endpointA = epA;
  ev.endpointB = epB;
  ev.dRelBa = rA.transpose() * (epB.pOdomBase - epA.pOdomBase);
  ev.qRelBaBb = Eigen::Quaterniond(rA.transpose() * rB).normalized();
  ev.hasNumericPayload = true;
  ev.sigmaStoch = sigmaStoch;
  ev.thetaCols = cfg_.thetaCols;
  ev.thetaLayout = cfg_.thetaLayout;
  if (thetaHistoryUnknown_) {
    for (ThetaColumnGroup & group : ev.thetaLayout) {
      group.relationship = SourceRelationship::kUnknown;
    }
  }
  ev.jTheta = jTheta;

  if (validateRelativeEvidenceV2(ev) != ValidateStatus::kOk) {
    return makeUnavailableEvidence(health_, UnavailableReason::kSelfCheckFailed);
  }
  return ev;
}

inline RelativeEvidenceV2 FixedMapSkfCompanion::queryRelativeBetweenPins(std::uint64_t baseHandleId,
                                                                         std::uint64_t targetHandleId) const
{
  Availability avail = Availability::kNotAvailable;
  UnavailableReason reason = UnavailableReason::kHistoryIncomplete;
  computeAvailability(avail, reason);
  if (avail != Availability::kAvailable) {
    return makeUnavailableEvidence(health_, reason);
  }

  const PinnedSlotEntry * slotA = pins_.lookupActiveHandleSlot(baseHandleId, exportEpoch_);
  const PinnedSlotEntry * slotB = pins_.lookupActiveHandleSlot(targetHandleId, exportEpoch_);
  if (slotA == nullptr || slotB == nullptr) {
    return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
  }

  PairwiseSlotBlocks blocks;
  if (!storage_.extractPairwiseBlocks(slotA->storageSlot, slotB->storageSlot, blocks)) {
    return makeUnavailableEvidence(health_, UnavailableReason::kSelfCheckFailed);
  }
  EndpointSummary epA = slotA->endpoint;
  epA.pinHandleId = baseHandleId;
  EndpointSummary epB = slotB->endpoint;
  epB.pinHandleId = targetHandleId;
  return buildPairwiseEvidence(epA, epB, blocks, slotA == slotB);
}

inline RelativeEvidenceV2 FixedMapSkfCompanion::queryRelativeToCurrent(std::uint64_t baseHandleId) const
{
  Availability avail = Availability::kNotAvailable;
  UnavailableReason reason = UnavailableReason::kHistoryIncomplete;
  computeAvailability(avail, reason);
  if (avail != Availability::kAvailable) {
    return makeUnavailableEvidence(health_, reason);
  }

  const PinnedSlotEntry * slotA = pins_.lookupActiveHandleSlot(baseHandleId, exportEpoch_);
  if (slotA == nullptr) {
    return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
  }

  PairwiseSlotBlocks blocks;
  if (!storage_.extractSlotToLiveBlocks(
        slotA->storageSlot, latestFBaseLive_, latestLBaseTheta_, Matrix6d::Zero(), blocks)) {
    return makeUnavailableEvidence(health_, UnavailableReason::kSelfCheckFailed);
  }
  EndpointSummary epA = slotA->endpoint;
  epA.pinHandleId = baseHandleId;
  return buildPairwiseEvidence(epA, latestEndpoint_, blocks, slotA->liveRevisionAtClone == liveRevision_);
}

/// Fills the blocks a state reconstructed from `ckpt` has of its own, its covariance and its parameter Jacobian, and
/// returns its row map from the checkpoint's live state, F_B Phi_{B<-ckpt}.
inline Row6xLiveMatrix reconstructedStateBlocks(const ReconstructedEndpoint & recon,
                                                const ScanCheckpoint & ckpt,
                                                int dTheta,
                                                PairwiseSlotBlocks & blocks)
{
  const auto dX = static_cast<int>(recon.phiFromCheckpoint.rows());
  Row6xLiveMatrix fLiveB(kPoseTangentDim, dX);
  fLiveB.noalias() = recon.fBaseLive * recon.phiFromCheckpoint;
  JacobianThetaMatrix lThetaB(kPoseTangentDim, dTheta);
  if (dTheta > 0) {
    lThetaB.noalias() = recon.fBaseLive * recon.deltaBTheta + recon.lBaseTheta;
  }
  Row6xLiveMatrix fQb(kPoseTangentDim, dX);
  fQb.noalias() = recon.fBaseLive * recon.qAdded;
  Matrix6d qExtraB;
  qExtraB.noalias() = fQb * recon.fBaseLive.transpose();

  Row6xLiveMatrix fBPll(kPoseTangentDim, dX);
  fBPll.noalias() = fLiveB * ckpt.pLl;
  Matrix6d pBB;
  pBB.noalias() = fBPll * fLiveB.transpose() + qExtraB;
  blocks.pBB = 0.5 * (pBB + pBB.transpose());
  blocks.jB.resize(kPoseTangentDim, dTheta);
  if (dTheta > 0) {
    blocks.jB.noalias() = fLiveB * ckpt.jL + lThetaB;
  }
  return fLiveB;
}

inline RelativeEvidenceV2 FixedMapSkfCompanion::queryRelativeToStamp(std::uint64_t baseHandleId,
                                                                     const ClockStamp & targetStamp) const
{
  Availability avail = Availability::kNotAvailable;
  UnavailableReason reason = UnavailableReason::kHistoryIncomplete;
  computeAvailability(avail, reason);
  if (avail != Availability::kAvailable) {
    return makeUnavailableEvidence(health_, reason);
  }
  if (targetStamp.clockDomain != cfg_.clockDomain || targetStamp.clockEpoch != cfg_.clockEpoch ||
      targetStamp.ns > completeThrough_.ns) {
    return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
  }
  const std::int64_t horizonFloorNs =
    std::max(epochStartStampNs_, std::max(ckptRing_.earliestStampNs(), completeThrough_.ns - kMaxCheckpointHistoryNs));
  if (targetStamp.ns < horizonFloorNs) {
    return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
  }
  if (targetStamp.ns == latestEndpoint_.stamp.ns && liveStateStampNs_ == latestEndpoint_.stamp.ns) {
    return queryRelativeToCurrent(baseHandleId);
  }

  const PinnedSlotEntry * slotA = pins_.lookupActiveHandleSlot(baseHandleId, exportEpoch_);
  if (slotA == nullptr || slotA->stamp.ns > targetStamp.ns) {
    return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
  }

  const ScanCheckpoint * ckpt = nullptr;
  const std::optional<ReconstructedEndpoint> recon = ckptRing_.reconstructAt(targetStamp.ns, exportEpoch_, &ckpt);
  if (!recon.has_value() || ckpt == nullptr) {
    return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
  }

  PairwiseSlotBlocks blocks;
  if (!storage_.extractSingleSlotBlocks(slotA->storageSlot, blocks.pAA, blocks.jA)) {
    return makeUnavailableEvidence(health_, UnavailableReason::kSelfCheckFailed);
  }
  const int dX = storage_.liveDim();
  const Row6xLiveMatrix fLiveB = reconstructedStateBlocks(*recon, *ckpt, storage_.thetaDim(), blocks);

  if (slotA->isVirtualPostCheckpoint && slotA->causalBaseScanSeq == ckpt->scanSequence) {
    // Both virtual pin A and target B stem causally from the same checkpoint without an intervening scan update:
    //   P_AB = F_A Phi_{A<-ckpt} P_LL(ckpt) Phi_{B<-ckpt}^T F_B^T + F_A Cov(n(t_A), n(t_B)) F_B^T,
    // the second term being the IMU noise since the checkpoint that both carry.
    LiveStateMatrix covAToB;
    if (!ckptRing_.integrateSharedNoise(ckpt->endpoint.stamp.ns, slotA->stamp.ns, targetStamp.ns, dX, covAToB)) {
      return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
    }
    Row6xLiveMatrix fLiveA(kPoseTangentDim, dX);
    fLiveA.noalias() = slotA->causalFBaseLive * slotA->causalPhiFromBase;
    Row6xLiveMatrix fAPll(kPoseTangentDim, dX);
    fAPll.noalias() = fLiveA * ckpt->pLl;
    Matrix6d pAB;
    pAB.noalias() = fAPll * fLiveB.transpose();
    Row6xLiveMatrix fACov(kPoseTangentDim, dX);
    fACov.noalias() = slotA->causalFBaseLive * covAToB;
    pAB.noalias() += fACov * recon->fBaseLive.transpose();
    blocks.pAB = pAB;
  } else {
    // Historical checkpoint cached exact Cov(x_L(t_ckpt), e_A) for every active pinned slot (Q2=A).
    const LiveBy6Matrix * pLPin = ckpt->findPinnedCross(slotA->storageSlot, slotA->pinInstanceSeq);
    if (pLPin == nullptr) {
      return makeUnavailableEvidence(health_, UnavailableReason::kHistoryIncomplete);
    }
    blocks.pAB.noalias() = pLPin->transpose() * fLiveB.transpose();
  }

  EndpointSummary epA = slotA->endpoint;
  epA.pinHandleId = baseHandleId;
  return buildPairwiseEvidence(epA, recon->endpoint, blocks, false);
}

// Cov(x_L, e_A) of the checkpoint's pose error e_A = F_A x_L(t_A), from P_LL(t_A) F_A^T through every frame
// since, as for a base pinned at the checkpoint: no step after t_A shares its noise with e_A. A replay of its
// own, on the stack. False when a frame or an anchor a frame needs is missing.
inline bool FixedMapSkfCompanion::replayCheckpointColumn(const ScanCheckpoint & ckpt, LiveBy6Matrix & column) const
{
  const PassiveReplayFrame * first = replayLog_.find(exportEpoch_, ckpt.scanSequence);
  if (first == nullptr) {
    return false;
  }
  PassiveColumnReplay replay;
  replay.begin(storage_.totalSlotCapacity());
  replay.seedAnchors(*first, ckpt.fBaseLive);
  column.resize(storage_.liveDim(), kPoseTangentDim);
  column.noalias() = ckpt.pLl * ckpt.fBaseLive.transpose();
  SlotXiMatrix mCkpt;
  mCkpt.noalias() = ckpt.fBaseLive * ckpt.mL;
  const auto noSharedNoise = [](const PassivePredictOp &, LiveBy6Matrix &) {
  };
  for (std::uint64_t seq = ckpt.scanSequence; seq <= scanSequence_; ++seq) {
    const PassiveReplayFrame * frame = replayLog_.find(exportEpoch_, seq);
    if (frame == nullptr || !replay.applyFrame(*frame, column, noSharedNoise, &mCkpt)) {
      return false;
    }
  }
  return true;
}

inline PairwiseCheckpointDiagnostic FixedMapSkfCompanion::queryCheckpointToCurrentDiagnostic(double targetLagSec,
                                                                                             double toleranceSec) const
{
  constexpr double kNsPerSec = 1e9;
  PairwiseCheckpointDiagnostic out;
  const ScanCheckpoint * ckpt =
    ckptRing_.nearest(exportEpoch_,
                      latestEndpoint_.stamp.ns - static_cast<std::int64_t>(std::llround(targetLagSec * kNsPerSec)),
                      static_cast<std::int64_t>(std::llround(toleranceSec * kNsPerSec)));
  if (!initialized_ || ckpt == nullptr || ckpt->scanSequence == scanSequence_ ||
      liveStateStampNs_ != latestEndpoint_.stamp.ns) {
    return out;
  }
  out.paired = true;
  out.scanA = ckpt->scanSequence;
  out.scanB = scanSequence_;
  out.stampASec = static_cast<double>(ckpt->endpoint.stamp.ns) / kNsPerSec;
  out.stampBSec = static_cast<double>(latestEndpoint_.stamp.ns) / kNsPerSec;
  Availability avail = Availability::kNotAvailable;
  UnavailableReason reason = UnavailableReason::kHistoryIncomplete;
  computeAvailability(avail, reason);
  LiveBy6Matrix column;
  if (avail == Availability::kAvailable && !replayCheckpointColumn(*ckpt, column)) {
    reason = UnavailableReason::kHistoryIncomplete;
    avail = Availability::kNotAvailable;
  }
  if (avail != Availability::kAvailable) {
    out.evidence = makeUnavailableEvidence(health_, reason);
    return out;
  }
  PairwiseSlotBlocks & blocks = out.blocksOdom;
  Row6xLiveMatrix fP(kPoseTangentDim, storage_.liveDim());
  fP.noalias() = ckpt->fBaseLive * ckpt->pLl;
  blocks.pAA.noalias() = fP * ckpt->fBaseLive.transpose();
  blocks.pAA = (0.5 * (blocks.pAA + blocks.pAA.transpose())).eval();
  blocks.pAB.noalias() = column.transpose() * latestFBaseLive_.transpose();
  fP.noalias() = latestFBaseLive_ * storage_.pLl();
  blocks.pBB.noalias() = fP * latestFBaseLive_.transpose();
  blocks.pBB = (0.5 * (blocks.pBB + blocks.pBB.transpose())).eval();
  blocks.jA = ckpt->lBaseTheta;
  blocks.jB = latestLBaseTheta_;
  if (storage_.thetaDim() > 0) {
    blocks.jA.noalias() += ckpt->fBaseLive * ckpt->jL;
    blocks.jB.noalias() += latestFBaseLive_ * storage_.jL();
  }
  out.evidence = buildPairwiseEvidence(ckpt->endpoint, latestEndpoint_, blocks, false);
  return out;
}

inline EpochHealthSnapshot FixedMapSkfCompanion::queryEpochHealth() const
{
  EpochHealthSnapshot snap;
  snap.producerInstance = cfg_.producerInstance;
  snap.exportEpoch = exportEpoch_;
  snap.coordinateEpoch = coordinateEpoch_;
  snap.mapGeneration = mapGeneration_;
  snap.health = health_;
  computeAvailability(snap.availability, snap.unavailableReason);
  snap.completeThrough = completeThrough_;
  snap.activePinHandles = pins_.activeHandleCount();
  snap.activePinnedSlots = pins_.activePhysicalSlotCount();
  snap.activeTrackerPinnedSlots = pins_.activeTrackerPhysicalSlotCount();
  snap.activeSpatialKeyframes = kfMgr_.activeAnchorCount();
  snap.overflowLatched = storage_.isOverflowLatched();
  return snap;
}

}  // namespace lio_slam_core::fe_export_v2
