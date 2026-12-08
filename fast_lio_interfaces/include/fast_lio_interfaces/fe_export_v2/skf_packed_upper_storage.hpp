#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/fe_export_contract_v2.hpp>
#include <vector>

namespace lio_slam_core::fe_export_v2
{

inline constexpr int kGatherTileAnchors = 32;       // B_hit = 32 strip-mined tile for L3-friendly Eigen FP64 dgemm
inline constexpr int kMaxTotalSlotCapacity = 4096;  // Hard uint16-safe capacity ceiling (>> Scheme alpha 460)
inline constexpr std::size_t kPoseBlockElements =
  static_cast<std::size_t>(kPoseTangentDim) * static_cast<std::size_t>(kPoseTangentDim);
inline constexpr std::int32_t kInvalidSlotIndex = -1;

enum class SlotKind : std::uint8_t
{
  kFree = 0,
  kSpatialKeyframe = 1,
  kPinnedBase = 2,
  kInternalAnchor = 3,
};

enum class SlotAllocStatus : std::uint8_t
{
  kOk = 0,
  kSpatialKfCapacityExceeded = 1,
  kPinCapacityExceeded = 2,
  kTrackerSlotQuotaExceeded = 3,
  kInternalAnchorCapacityExceeded = 4,
  kPoolExhausted = 5,
  kInvalidDimensions = 6,
  kOverflowLatched = 7,
};

struct SlotAllocResult
{
  std::int32_t slot = kInvalidSlotIndex;
  SlotAllocStatus status = SlotAllocStatus::kOk;
};

struct PairwiseSlotBlocks
{
  Matrix6d pAA = Matrix6d::Zero();
  Matrix6d pAB = Matrix6d::Zero();
  Matrix6d pBB = Matrix6d::Zero();
  JacobianThetaMatrix jA = JacobianThetaMatrix::Zero(kPoseTangentDim, 0);
  JacobianThetaMatrix jB = JacobianThetaMatrix::Zero(kPoseTangentDim, 0);
};

struct StorageMemoryFootprint
{
  std::size_t mMaxKf = 0;
  std::size_t mCap = 0;
  std::size_t numUpperBlocks = 0;
  std::size_t bytesPBbPacked = 0;
  std::size_t bytesPLb = 0;
  std::size_t bytesPLl = 0;
  std::size_t bytesJB = 0;
  std::size_t bytesJL = 0;
  std::size_t persistentStateBytes = 0;
  std::size_t bytesGatherTile = 0;
  std::size_t totalWithGatherTileBytes = 0;
};

class SkfPackedUpperStorage
{
public:
  using Block6RowMajor = Eigen::Matrix<double, kPoseTangentDim, kPoseTangentDim, Eigen::RowMajor>;
  using Matrix18d = Eigen::Matrix<double, kLiveUpdateDim, kLiveUpdateDim>;

  SkfPackedUpperStorage() = default;

  static constexpr StorageMemoryFootprint
  computeMemoryFootprint(int mMaxKf,
                         int dX = kLiveDimStage1Levelled,
                         int dTheta = kMaxThetaCols,
                         int mMaxPin = static_cast<int>(kMaxPinnedBases),
                         int mMaxInt = static_cast<int>(kMaxInternalAnchors)) noexcept
  {
    StorageMemoryFootprint fp{};
    if (mMaxKf < 0 || dX <= 0 || dTheta < 0 || mMaxPin < 0 || mMaxInt < 0) {
      return fp;
    }
    const auto kf = static_cast<std::size_t>(mMaxKf);
    const auto cap = kf + static_cast<std::size_t>(mMaxPin) + static_cast<std::size_t>(mMaxInt);
    const auto dx = static_cast<std::size_t>(dX);
    const auto dt = static_cast<std::size_t>(dTheta);
    const auto poseDim = static_cast<std::size_t>(kPoseTangentDim);
    const auto tileRows = static_cast<std::size_t>(kGatherTileAnchors) * poseDim;

    fp.mMaxKf = kf;
    fp.mCap = cap;
    fp.numUpperBlocks = (cap * (cap + 1)) / 2;
    fp.bytesPBbPacked = fp.numUpperBlocks * kPoseBlockElements * sizeof(double);
    fp.bytesPLb = dx * (poseDim * cap) * sizeof(double);
    fp.bytesPLl = dx * dx * sizeof(double);
    fp.bytesJB = (poseDim * cap) * dt * sizeof(double);
    fp.bytesJL = dx * dt * sizeof(double);
    fp.persistentStateBytes = fp.bytesPBbPacked + fp.bytesPLb + fp.bytesPLl + fp.bytesJB + fp.bytesJL;
    fp.bytesGatherTile = tileRows * (poseDim * cap) * sizeof(double);
    fp.totalWithGatherTileBytes = fp.persistentStateBytes + fp.bytesGatherTile;
    return fp;
  }

  static constexpr Eigen::Index poseOffset(int idx) noexcept
  {
    return static_cast<Eigen::Index>(kPoseTangentDim) * static_cast<Eigen::Index>(idx);
  }

  static constexpr Eigen::Index poseOffset(std::uint16_t slot) noexcept
  {
    return static_cast<Eigen::Index>(kPoseTangentDim) * static_cast<Eigen::Index>(slot);
  }

  static constexpr Eigen::Index poseOffset(std::size_t idx) noexcept
  {
    return static_cast<Eigen::Index>(kPoseTangentDim) * static_cast<Eigen::Index>(idx);
  }

  static constexpr std::size_t
  packedUpperBlockIndex(std::size_t slotA, std::size_t slotB, std::size_t mCap, bool & transposed) noexcept
  {
    std::size_t u = slotA;
    std::size_t v = slotB;
    transposed = false;
    if (slotA > slotB) {
      u = slotB;
      v = slotA;
      transposed = true;
    }
    const std::size_t triPrefix = (u > 0) ? ((u * (u - 1)) / 2) : 0;
    return u * mCap - triPrefix + (v - u);
  }

  bool configure(int dX,
                 int dTheta,
                 int mMaxKf,
                 int mMaxPin = static_cast<int>(kMaxPinnedBases),
                 int mMaxInt = static_cast<int>(kMaxInternalAnchors));

  bool resetAll(const Eigen::Ref<const Eigen::MatrixXd> & initPLl,
                const Eigen::Ref<const Eigen::MatrixXd> & initJL,
                const LiveXiMatrix * initML = nullptr) noexcept;

  bool resetLiveOnly(const Eigen::Ref<const Eigen::MatrixXd> & newPLl,
                     const Eigen::Ref<const Eigen::MatrixXd> & newJL,
                     const LiveXiMatrix * newML = nullptr) noexcept;

  void retireAllOfKind(SlotKind targetKind) noexcept;

  Matrix6d getBbBlock(std::uint16_t slotA, std::uint16_t slotB) const noexcept;

  bool predict(const Eigen::Ref<const Eigen::MatrixXd> & fL,
               const Eigen::Ref<const Eigen::MatrixXd> & qL,
               const Eigen::Ref<const Eigen::MatrixXd> & bTheta,
               const LiveXiMatrix * bXi = nullptr,
               double xiDecay = 1.0) noexcept;

  // Fixed-map SKF laser update (K_A == 0, K_tilt == 0 => d_update == 18).
  // P_BB and J_B are strictly read-only; full consider P_AA contribution (+W_H P_HH^- W_H^T)
  // enters P_LL exactly through P_{L, H}^+. Zero runtime heap allocations.
  bool updateFixedMapSkf(const Matrix18d & aTop18,
                         const std::uint16_t * hitSlots,
                         int kHit,
                         const Eigen::Ref<const Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic>> & wTop18,
                         const Eigen::Ref<const Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic>> & cThetaTop18,
                         const Matrix18d & qKTop18) noexcept;

  SlotAllocResult
  allocateClonedSlot(const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & fClone,
                     const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & lTheta,
                     SlotKind kind,
                     bool isTrackerPin = false) noexcept;

  static constexpr std::uint8_t kLidarThetaScaledBit = 1u << 0;
  static constexpr std::uint8_t kWheelThetaScaledBit = 1u << 1;
  static constexpr std::uint8_t kXiScaledBit = 1u << 2;

  void applyIdempotentResetScales(bool lidarScaled, bool wheelScaled, bool xiScaled) noexcept;

  template<typename IsPreEpochSlot>
  void scalePartitionStochasticBlocks(bool targetPreEpoch, double factor, IsPreEpochSlot && isPreEpoch) noexcept
  {
    if (!configured_ || !std::isfinite(factor)) {
      return;
    }
    if (!targetPreEpoch) {
      pLl_ *= factor;
      for (const std::uint16_t s : activeSlots_) {
        if (!isPreEpoch(s)) {
          pLb_.middleCols<kPoseTangentDim>(poseOffset(s)) *= factor;
        }
      }
    }
    for (std::size_t i = 0; i < activeSlots_.size(); ++i) {
      const std::uint16_t si = activeSlots_[i];
      if (isPreEpoch(si) != targetPreEpoch) {
        continue;
      }
      for (std::size_t j = i; j < activeSlots_.size(); ++j) {
        const std::uint16_t sj = activeSlots_[j];
        if (isPreEpoch(sj) != targetPreEpoch) {
          continue;
        }
        setBbBlock(si, sj, factor * getBbBlock(si, sj));
      }
    }
  }

  bool addAdditionalSlotDiagonalCovariance(std::uint16_t slot, const Matrix6d & qAdd) noexcept;

  bool addCrossSlotCovariance(std::uint16_t slotA, std::uint16_t slotB, const Matrix6d & deltaPAB) noexcept;

  bool addSlotLiveCrossCovariance(std::uint16_t slot, const Eigen::Ref<const Eigen::MatrixXd> & deltaPLb) noexcept;

  /// Replaces every block of an active slot whose endpoint is not a clone of the present live state: its own
  /// covariance, its sensitivity, Cov(x_L, e_slot) and, for each other active slot B, Cov(e_B, e_slot) as
  /// crossWithActive(B) returns it.
  template<typename CrossWithActive>
  bool overwriteSlotBlocks(std::uint16_t slot,
                           const Matrix6d & pSelf,
                           const Eigen::Ref<const Eigen::MatrixXd> & jSelf,
                           const Eigen::Ref<const Eigen::MatrixXd> & pLSlot,
                           CrossWithActive && crossWithActive,
                           const SlotXiMatrix * mSelf = nullptr) noexcept
  {
    if (!isSlotActive(slot) || jSelf.rows() != kPoseTangentDim || jSelf.cols() != dTheta_ || pLSlot.rows() != dX_ ||
        pLSlot.cols() != kPoseTangentDim || !pSelf.allFinite() || !jSelf.allFinite() || !pLSlot.allFinite()) {
      return false;
    }
    if (mSelf != nullptr && !mSelf->allFinite()) {
      return false;
    }
    pLb_.middleCols<kPoseTangentDim>(poseOffset(slot)) = pLSlot;
    for (const std::uint16_t sB : activeSlots_) {
      if (sB != slot) {
        setBbBlock(sB, slot, crossWithActive(sB));
      }
    }
    setBbBlock(slot, slot, pSelf);
    if (dTheta_ > 0) {
      jB_.middleRows<kPoseTangentDim>(poseOffset(slot)) = jSelf;
    }
    if (mSelf != nullptr) {
      mB_.middleRows<kPoseTangentDim>(poseOffset(slot)) = *mSelf;
    } else {
      mB_.middleRows<kPoseTangentDim>(poseOffset(slot)).setZero();
    }
    return true;
  }

  bool extractSingleSlotBlocks(std::uint16_t slot, Matrix6d & outPAA, JacobianThetaMatrix & outJA) const noexcept;

  bool extractSlotLiveCross(std::uint16_t slot, LiveBy6Matrix & outPLSlot) const noexcept;

  bool setPinnedSlotTrackerFlag(std::uint16_t slot, bool isTracker) noexcept;

  // O(1) swap-and-pop retirement (exact marginalization in covariance form, zero matrix moves).
  bool retireSlot(std::uint16_t slot) noexcept;

  // Models StaticHold (zupt_verdict.hold): copy pose 0..5 from internal anchor slot and reset vel 6..8.
  bool overwriteLivePoseFromSlot(std::uint16_t anchorSlot, double velSigma) noexcept;

  bool extractPairwiseBlocks(std::uint16_t slotA, std::uint16_t slotB, PairwiseSlotBlocks & out) const noexcept;

  // Extract pairwise blocks between an active static slot A and a live/reconstructed endpoint B:
  //   e_B = fLiveB * x_L + lThetaB * dTheta + w_B,  Cov(w_B) = qExtraB (independent of x_L, slotA).
  bool extractSlotToLiveBlocks(std::uint16_t slotA,
                               const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & fLiveB,
                               const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & lThetaB,
                               const Matrix6d & qExtraB,
                               PairwiseSlotBlocks & out) const noexcept;

  // Compute exact intra-anchor short-range covariance:
  //   DeltaSigma_{a->t} = Cov(F_write * x_L(t) - Gamma * y_a)
  Matrix6d computeIntraAnchorDeltaSigma(
    std::uint16_t anchorSlot,
    const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & fWriteCur,
    const Matrix6d & gammaAnchorToCur = Matrix6d::Identity()) const noexcept;

  // Reconstruct full dense (P, J) in a given slot order for oracle verification or batch queries.
  bool extractDenseOrdered(const std::vector<std::uint16_t> & slotOrder,
                           Eigen::MatrixXd & pFull,
                           Eigen::MatrixXd & jFull) const;

  bool isConfigured() const noexcept { return configured_; }
  bool isOverflowLatched() const noexcept { return overflowLatched_; }
  void clearOverflowLatch() noexcept { overflowLatched_ = false; }
  bool isSlotActive(std::uint16_t slot) const noexcept
  {
    return configured_ && static_cast<int>(slot) < mCap_ && slotToActivePos_[slot] != kInvalidSlotIndex;
  }

  int liveDim() const noexcept { return dX_; }
  int thetaDim() const noexcept { return dTheta_; }
  int maxSpatialKeyframes() const noexcept { return mMaxKf_; }
  int totalSlotCapacity() const noexcept { return mCap_; }
  int activeSpatialKeyframeCount() const noexcept { return nKf_; }
  int activePinnedBaseCount() const noexcept { return nPin_; }
  int activeTrackerPinCount() const noexcept { return nTrackerPin_; }
  int activeInternalAnchorCount() const noexcept { return nInternal_; }
  std::size_t activeSlotCount() const noexcept { return activeSlots_.size(); }
  const std::vector<std::uint16_t> & activeSlots() const noexcept { return activeSlots_; }
  SlotKind slotKind(std::uint16_t slot) const noexcept
  {
    return (configured_ && static_cast<int>(slot) < mCap_) ? slotKind_[slot] : SlotKind::kFree;
  }

  const LiveStateMatrix & pLl() const noexcept { return pLl_; }
  const Eigen::MatrixXd & pLb() const noexcept { return pLb_; }
  const LiveThetaMatrix & jL() const noexcept { return jL_; }
  const Eigen::MatrixXd & jB() const noexcept { return jB_; }
  const LiveXiMatrix & mL() const noexcept { return mL_; }
  const Eigen::Matrix<double, Eigen::Dynamic, kGaitBiasDim> & mB() const noexcept { return mB_; }
  const std::vector<double> & pBbPacked() const noexcept { return pBbPacked_; }

  StorageMemoryFootprint actualMemoryFootprint() const noexcept
  {
    return computeMemoryFootprint(mMaxKf_, dX_, dTheta_, mMaxPin_, mMaxInt_);
  }

private:
  void setBbBlock(std::uint16_t slotA, std::uint16_t slotB, const Matrix6d & block) noexcept;

  template<typename Derived>
  void readBbBlockInto(std::uint16_t slotA, std::uint16_t slotB, Eigen::MatrixBase<Derived> && dst) const noexcept;

  bool configured_ = false;
  bool overflowLatched_ = false;
  int dX_ = 0;
  int dTheta_ = 0;
  int mMaxKf_ = 0;
  int mMaxPin_ = 0;
  int mMaxInt_ = 0;
  int mCap_ = 0;

  LiveStateMatrix pLl_;
  Eigen::MatrixXd pLb_;
  std::vector<double> pBbPacked_;
  LiveThetaMatrix jL_;
  Eigen::MatrixXd jB_;
  LiveXiMatrix mL_;
  Eigen::Matrix<double, Eigen::Dynamic, kGaitBiasDim> mB_;

  // Pre-allocated runtime scratch buffers (zero steady-state heap allocation).
  Eigen::MatrixXd gatherTile_;
  Eigen::MatrixXd pLActInScratch_;
  Eigen::MatrixXd pLActOutScratch_;
  Eigen::MatrixXd pLHMinusScratch_;
  Eigen::MatrixXd pLHPlusScratch_;
  Eigen::MatrixXd jHScratch_;
  Eigen::Matrix<double, Eigen::Dynamic, kGaitBiasDim> mHScratch_;
  Eigen::Matrix<double, kGaitBiasDim, Eigen::Dynamic> mBActScratch_;
  Eigen::MatrixXd pLbPredictScratch_;
  LiveStateMatrix pLlPredictScratch_;
  LiveThetaMatrix jLPredictScratch_;
  LiveXiMatrix mLPredictScratch_;
  Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic, Eigen::ColMajor, kLiveUpdateDim, kTiltStateDim> p0tScratch_;
  Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic, Eigen::ColMajor, kLiveUpdateDim, kMaxThetaCols> jTopScratch_;
  Eigen::Matrix<double, kLiveUpdateDim, kGaitBiasDim> mTopScratch_;

  std::vector<std::uint16_t> freeList_;
  std::vector<std::uint16_t> activeSlots_;
  std::vector<std::int32_t> slotToActivePos_;
  std::vector<SlotKind> slotKind_;
  std::vector<std::uint8_t> slotIsTrackerPin_;
  std::vector<std::uint8_t> slotScaledMask_;
  std::uint8_t activeScaleMask_ = 0;

  int nKf_ = 0;
  int nPin_ = 0;
  int nTrackerPin_ = 0;
  int nInternal_ = 0;
};

}  // namespace lio_slam_core::fe_export_v2
