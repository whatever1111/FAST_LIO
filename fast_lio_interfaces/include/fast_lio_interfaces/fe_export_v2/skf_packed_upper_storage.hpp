#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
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
                 int mMaxInt = static_cast<int>(kMaxInternalAnchors))
  {
    if ((dX != kLiveDimStage2MainPose && dX != kLiveDimStage1Levelled) || dTheta < 0 || dTheta > kMaxThetaCols ||
        mMaxKf < 0 || mMaxPin < 0 || mMaxInt < 0) {
      configured_ = false;
      return false;
    }
    const std::int64_t cap64 =
      static_cast<std::int64_t>(mMaxKf) + static_cast<std::int64_t>(mMaxPin) + static_cast<std::int64_t>(mMaxInt);
    if (cap64 < 0 || cap64 > static_cast<std::int64_t>(kMaxTotalSlotCapacity)) {
      configured_ = false;
      return false;
    }

    dX_ = dX;
    dTheta_ = dTheta;
    mMaxKf_ = mMaxKf;
    mMaxPin_ = mMaxPin;
    mMaxInt_ = mMaxInt;
    mCap_ = static_cast<int>(cap64);

    const auto capSz = static_cast<std::size_t>(mCap_);
    const std::size_t numUpperBlocks = (capSz * (capSz + 1)) / 2;
    const Eigen::Index staticDim = poseOffset(mCap_);

    pLl_.setZero(dX_, dX_);
    pLb_.setZero(dX_, staticDim);
    pBbPacked_.assign(numUpperBlocks * kPoseBlockElements, 0.0);
    jL_.setZero(dX_, dTheta_);
    jB_.setZero(staticDim, dTheta_);
    mL_.setZero(dX_, kGaitBiasDim);
    mB_.setZero(staticDim, kGaitBiasDim);

    // Pre-allocate all runtime scratch buffers once so steady-state updates perform zero heap allocations.
    const int tileAnchors = std::min(kGatherTileAnchors, std::max(1, mCap_));
    gatherTile_.setZero(poseOffset(tileAnchors), staticDim);
    pLActInScratch_.setZero(kLiveUpdateDim, staticDim);
    pLActOutScratch_.setZero(kLiveUpdateDim, staticDim);
    pLHMinusScratch_.setZero(dX_, staticDim);
    pLHPlusScratch_.setZero(kLiveUpdateDim, staticDim);
    jHScratch_.setZero(staticDim, dTheta_);
    mHScratch_.setZero(staticDim, kGaitBiasDim);
    mBActScratch_.setZero(kGaitBiasDim, staticDim);
    pLbPredictScratch_.setZero(dX_, staticDim);
    pLlPredictScratch_.setZero(dX_, dX_);
    jLPredictScratch_.setZero(dX_, dTheta_);
    mLPredictScratch_.setZero(dX_, kGaitBiasDim);
    if (dX_ > kLiveUpdateDim) {
      p0tScratch_.setZero(kLiveUpdateDim, dX_ - kLiveUpdateDim);
    } else {
      p0tScratch_.resize(kLiveUpdateDim, 0);
    }
    jTopScratch_.setZero(kLiveUpdateDim, dTheta_);
    mTopScratch_.setZero();

    freeList_.clear();
    freeList_.reserve(capSz);
    for (int s = mCap_ - 1; s >= 0; --s) {
      freeList_.push_back(static_cast<std::uint16_t>(s));
    }
    activeSlots_.clear();
    activeSlots_.reserve(capSz);
    slotToActivePos_.assign(capSz, kInvalidSlotIndex);
    slotKind_.assign(capSz, SlotKind::kFree);
    slotIsTrackerPin_.assign(capSz, 0);
    slotScaledMask_.assign(capSz, 0);
    activeScaleMask_ = 0;

    nKf_ = 0;
    nPin_ = 0;
    nTrackerPin_ = 0;
    nInternal_ = 0;
    overflowLatched_ = false;
    configured_ = true;
    return true;
  }

  bool resetAll(const Eigen::Ref<const Eigen::MatrixXd> & initPLl,
                const Eigen::Ref<const Eigen::MatrixXd> & initJL,
                const LiveXiMatrix * initML = nullptr) noexcept
  {
    if (!configured_ || initPLl.rows() != dX_ || initPLl.cols() != dX_ || initJL.rows() != dX_ ||
        initJL.cols() != dTheta_ || !initPLl.allFinite() || !initJL.allFinite()) {
      return false;
    }
    if (initML != nullptr && (initML->rows() != dX_ || !initML->allFinite())) {
      return false;
    }
    pLlPredictScratch_ = 0.5 * (initPLl + initPLl.transpose());
    pLl_ = pLlPredictScratch_;
    pLb_.setZero();
    jL_ = initJL;
    jB_.setZero();
    if (initML != nullptr) {
      mL_ = *initML;
    } else {
      mL_.setZero(dX_, kGaitBiasDim);
    }
    mB_.setZero();

    freeList_.clear();
    for (int s = mCap_ - 1; s >= 0; --s) {
      freeList_.push_back(static_cast<std::uint16_t>(s));
    }
    activeSlots_.clear();
    std::fill(slotToActivePos_.begin(), slotToActivePos_.end(), kInvalidSlotIndex);
    std::fill(slotKind_.begin(), slotKind_.end(), SlotKind::kFree);
    std::fill(slotIsTrackerPin_.begin(), slotIsTrackerPin_.end(), static_cast<std::uint8_t>(0));
    std::fill(slotScaledMask_.begin(), slotScaledMask_.end(), static_cast<std::uint8_t>(0));
    activeScaleMask_ = 0;
    nKf_ = 0;
    nPin_ = 0;
    nTrackerPin_ = 0;
    nInternal_ = 0;
    overflowLatched_ = false;
    return true;
  }

  bool resetLiveOnly(const Eigen::Ref<const Eigen::MatrixXd> & newPLl,
                     const Eigen::Ref<const Eigen::MatrixXd> & newJL,
                     const LiveXiMatrix * newML = nullptr) noexcept
  {
    if (!configured_ || newPLl.rows() != dX_ || newPLl.cols() != dX_ || newJL.rows() != dX_ ||
        newJL.cols() != dTheta_ || !newPLl.allFinite() || !newJL.allFinite()) {
      return false;
    }
    if (newML != nullptr && (newML->rows() != dX_ || !newML->allFinite())) {
      return false;
    }
    pLlPredictScratch_ = 0.5 * (newPLl + newPLl.transpose());
    pLl_ = pLlPredictScratch_;
    pLb_.setZero();
    jL_ = newJL;
    if (newML != nullptr) {
      mL_ = *newML;
    } else {
      mL_.setZero(dX_, kGaitBiasDim);
    }
    return true;
  }

  void retireAllOfKind(SlotKind targetKind) noexcept
  {
    std::size_t idx = 0;
    while (idx < activeSlots_.size()) {
      const std::uint16_t slot = activeSlots_[idx];
      if (slotKind_[slot] == targetKind) {
        retireSlot(slot);
      } else {
        ++idx;
      }
    }
    if (targetKind == SlotKind::kSpatialKeyframe) {
      overflowLatched_ = false;
    }
  }

  Matrix6d getBbBlock(std::uint16_t slotA, std::uint16_t slotB) const noexcept
  {
    if (!configured_ || static_cast<int>(slotA) >= mCap_ || static_cast<int>(slotB) >= mCap_) {
      return Matrix6d::Zero();
    }
    bool transposed = false;
    const std::size_t blk = packedUpperBlockIndex(
      static_cast<std::size_t>(slotA), static_cast<std::size_t>(slotB), static_cast<std::size_t>(mCap_), transposed);
    const Eigen::Map<const Block6RowMajor> mapped(pBbPacked_.data() + blk * kPoseBlockElements);
    return transposed ? Matrix6d(mapped.transpose()) : Matrix6d(mapped);
  }

  bool predict(const Eigen::Ref<const Eigen::MatrixXd> & fL,
               const Eigen::Ref<const Eigen::MatrixXd> & qL,
               const Eigen::Ref<const Eigen::MatrixXd> & bTheta,
               const LiveXiMatrix * bXi = nullptr,
               double xiDecay = 1.0) noexcept
  {
    if (!configured_ || overflowLatched_) {
      return false;
    }
    if (fL.rows() != dX_ || fL.cols() != dX_ || qL.rows() != dX_ || qL.cols() != dX_ || bTheta.rows() != dX_ ||
        bTheta.cols() != dTheta_ || !fL.allFinite() || !qL.allFinite() || !bTheta.allFinite() ||
        !std::isfinite(xiDecay) || xiDecay < 0.0 || xiDecay > 1.0) {
      return false;
    }
    const bool hasBXi = bXi != nullptr && bXi->rows() == dX_ && !bXi->isZero(0.0);
    if (bXi != nullptr && (bXi->rows() != dX_ || !bXi->allFinite())) {
      return false;
    }
    if (xiDecay != 1.0) {
      mL_ *= xiDecay;
      for (const std::uint16_t sB : activeSlots_) {
        mB_.middleRows<kPoseTangentDim>(poseOffset(sB)) *= xiDecay;
      }
    }
    pLlPredictScratch_.noalias() = fL.lazyProduct(pLl_);
    pLl_.noalias() = pLlPredictScratch_.lazyProduct(fL.transpose());
    pLl_ += qL;
    mLPredictScratch_.noalias() = fL.lazyProduct(mL_);
    if (hasBXi) {
      pLl_.noalias() += mLPredictScratch_.lazyProduct(bXi->transpose());
      pLl_.noalias() += bXi->lazyProduct(mLPredictScratch_.transpose());
      pLl_.noalias() += bXi->lazyProduct(bXi->transpose());
    }
    pLlPredictScratch_ = 0.5 * (pLl_ + pLl_.transpose());
    pLl_ = pLlPredictScratch_;

    const auto mAct = static_cast<int>(activeSlots_.size());
    if (mAct > 0) {
      const Eigen::Index actDim = poseOffset(mAct);
      auto activeIn = pLbPredictScratch_.leftCols(actDim);
      auto activeOut = pLHMinusScratch_.leftCols(actDim);
      for (int c = 0; c < mAct; ++c) {
        activeIn.middleCols<kPoseTangentDim>(poseOffset(c)) =
          pLb_.middleCols<kPoseTangentDim>(poseOffset(activeSlots_[c]));
      }
      activeOut.noalias() = fL.lazyProduct(activeIn);
      if (hasBXi) {
        auto mBAct = mBActScratch_.leftCols(actDim);
        for (int c = 0; c < mAct; ++c) {
          mBAct.middleCols<kPoseTangentDim>(poseOffset(c)) =
            mB_.middleRows<kPoseTangentDim>(poseOffset(activeSlots_[c])).transpose();
        }
        activeOut.noalias() += bXi->lazyProduct(mBAct);
      }
      for (int c = 0; c < mAct; ++c) {
        pLb_.middleCols<kPoseTangentDim>(poseOffset(activeSlots_[c])) =
          activeOut.middleCols<kPoseTangentDim>(poseOffset(c));
      }
    }

    if (hasBXi) {
      mLPredictScratch_ += *bXi;
    }
    mL_ = mLPredictScratch_;

    if (dTheta_ > 0) {
      jLPredictScratch_.noalias() = fL.lazyProduct(jL_);
      jL_.noalias() = jLPredictScratch_ + bTheta;
    }
    return true;
  }

  // Fixed-map SKF laser update (K_A == 0, K_tilt == 0 => d_update == 18).
  // P_BB and J_B are strictly read-only; full consider P_AA contribution (+W_H P_HH^- W_H^T)
  // enters P_LL exactly through P_{L, H}^+. Zero runtime heap allocations.
  bool updateFixedMapSkf(const Matrix18d & aTop18,
                         const std::uint16_t * hitSlots,
                         int kHit,
                         const Eigen::Ref<const Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic>> & wTop18,
                         const Eigen::Ref<const Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic>> & cThetaTop18,
                         const Matrix18d & qKTop18) noexcept
  {
    if (!configured_ || overflowLatched_) {
      return false;
    }
    if (kHit < 0 || kHit > mCap_ || (kHit > 0 && hitSlots == nullptr) || wTop18.cols() != poseOffset(kHit) ||
        cThetaTop18.cols() != dTheta_ || !aTop18.allFinite() || !wTop18.allFinite() || !cThetaTop18.allFinite() ||
        !qKTop18.allFinite()) {
      return false;
    }
    for (int r = 0; r < kHit; ++r) {
      const std::uint16_t sH = hitSlots[r];
      if (static_cast<int>(sH) >= mCap_ || slotToActivePos_[sH] == kInvalidSlotIndex) {
        return false;
      }
    }

    const auto mAct = static_cast<int>(activeSlots_.size());
    const Eigen::Index hitDim = poseOffset(kHit);

    // 1. Gather P_{L, H}^- (d_x x 6*kHit), J_H (6*kHit x d_theta), and M_H (6*kHit x 3) BEFORE updating P_LB.
    if (kHit > 0) {
      auto pLHMinus = pLHMinusScratch_.leftCols(hitDim);
      auto jH = jHScratch_.topRows(hitDim);
      auto mH = mHScratch_.topRows(hitDim);
      for (int r = 0; r < kHit; ++r) {
        const std::uint16_t sH = hitSlots[r];
        pLHMinus.middleCols<kPoseTangentDim>(poseOffset(r)) = pLb_.middleCols<kPoseTangentDim>(poseOffset(sH));
        if (dTheta_ > 0) {
          jH.middleRows<kPoseTangentDim>(poseOffset(r)) = jB_.middleRows<kPoseTangentDim>(poseOffset(sH));
        }
        mH.middleRows<kPoseTangentDim>(poseOffset(r)) = mB_.middleRows<kPoseTangentDim>(poseOffset(sH));
      }
    }

    if (mAct > 0) {
      const Eigen::Index actDim = poseOffset(mAct);
      // 2. Pack active columns of P_LB[0:18, :] into contiguous scratch (18 x 6*mAct).
      auto pLActIn = pLActInScratch_.leftCols(actDim);
      auto pLActOut = pLActOutScratch_.leftCols(actDim);
      for (int c = 0; c < mAct; ++c) {
        pLActIn.middleCols<kPoseTangentDim>(poseOffset(c)) =
          pLb_.block<kLiveUpdateDim, kPoseTangentDim>(0, poseOffset(activeSlots_[c]));
      }
      pLActOut.noalias() = aTop18.lazyProduct(pLActIn);

      // 3. Strip-mined gather of P_{H, active} in tiles of B_hit = 32 + zero-allocation lazy product per tile.
      for (int rBase = 0; rBase < kHit; rBase += kGatherTileAnchors) {
        const int bCnt = std::min(kGatherTileAnchors, kHit - rBase);
        const Eigen::Index tileRows = poseOffset(bCnt);
        auto gTile = gatherTile_.block(0, 0, tileRows, actDim);
        for (int r = 0; r < bCnt; ++r) {
          const std::uint16_t sH = hitSlots[rBase + r];
          for (int c = 0; c < mAct; ++c) {
            const std::uint16_t sB = activeSlots_[c];
            readBbBlockInto(sH, sB, gTile.block<kPoseTangentDim, kPoseTangentDim>(poseOffset(r), poseOffset(c)));
          }
        }
        const auto wTile = wTop18.middleCols(poseOffset(rBase), tileRows);
        pLActOut.noalias() -= wTile.lazyProduct(gTile);
      }

      // 4. Scatter updated top-18 rows back to P_LB; rows 18..dX_ untouched (K_tilt == 0).
      for (int c = 0; c < mAct; ++c) {
        pLb_.block<kLiveUpdateDim, kPoseTangentDim>(0, poseOffset(activeSlots_[c])) =
          pLActOut.middleCols<kPoseTangentDim>(poseOffset(c));
      }
    }

    // 5. Gather P_{L, H}^+ (contains exact -W_H * P_{HH}^- consider term) and update P_LL.
    const Matrix18d p00 = pLl_.topLeftCorner<kLiveUpdateDim, kLiveUpdateDim>();
    Matrix18d u00;
    u00.noalias() = aTop18 * p00;
    if (kHit > 0) {
      const auto pLHMinusTop18 = pLHMinusScratch_.block(0, 0, kLiveUpdateDim, hitDim);
      u00.noalias() -= wTop18 * pLHMinusTop18.transpose();
    }

    Matrix18d p00Plus;
    p00Plus.noalias() = u00 * aTop18.transpose() + qKTop18;
    if (kHit > 0) {
      auto pLHPlusTop18 = pLHPlusScratch_.leftCols(hitDim);
      for (int r = 0; r < kHit; ++r) {
        const std::uint16_t sH = hitSlots[r];
        pLHPlusTop18.middleCols<kPoseTangentDim>(poseOffset(r)) =
          pLb_.block<kLiveUpdateDim, kPoseTangentDim>(0, poseOffset(sH));
      }
      p00Plus.noalias() -= pLHPlusTop18 * wTop18.transpose();
    }
    pLl_.topLeftCorner<kLiveUpdateDim, kLiveUpdateDim>() = 0.5 * (p00Plus + p00Plus.transpose());

    // Stage 1 (dX_ == 30): update cross-covariance between main 18D and 12D ImuTiltReference.
    if (dX_ > kLiveUpdateDim) {
      const int dTilt = dX_ - kLiveUpdateDim;
      p0tScratch_.noalias() = aTop18 * pLl_.block(0, kLiveUpdateDim, kLiveUpdateDim, dTilt);
      if (kHit > 0) {
        const auto pLHMinusTilt = pLHMinusScratch_.block(kLiveUpdateDim, 0, dTilt, hitDim);
        p0tScratch_.noalias() -= wTop18 * pLHMinusTilt.transpose();
      }
      pLl_.block(0, kLiveUpdateDim, kLiveUpdateDim, dTilt) = p0tScratch_;
      pLl_.block(kLiveUpdateDim, 0, dTilt, kLiveUpdateDim) = p0tScratch_.transpose();
    }

    // 6. Sensitivity & 3D gait-bias cross-covariance updates (rows 18..dX_ unchanged).
    if (dTheta_ > 0) {
      jTopScratch_.noalias() = aTop18 * jL_.topRows<kLiveUpdateDim>() - cThetaTop18;
      if (kHit > 0) {
        jTopScratch_.noalias() -= wTop18 * jHScratch_.topRows(hitDim);
      }
      jL_.topRows<kLiveUpdateDim>() = jTopScratch_;
    }
    mTopScratch_.noalias() = aTop18 * mL_.topRows<kLiveUpdateDim>();
    if (kHit > 0) {
      mTopScratch_.noalias() -= wTop18 * mHScratch_.topRows(hitDim);
    }
    mL_.topRows<kLiveUpdateDim>() = mTopScratch_;
    return true;
  }

  SlotAllocResult
  allocateClonedSlot(const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & fClone,
                     const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & lTheta,
                     SlotKind kind,
                     bool isTrackerPin = false) noexcept
  {
    if (!configured_ || fClone.cols() != dX_ || lTheta.cols() != dTheta_ || kind == SlotKind::kFree ||
        !fClone.allFinite() || !lTheta.allFinite()) {
      return {kInvalidSlotIndex, SlotAllocStatus::kInvalidDimensions};
    }

    if (kind == SlotKind::kSpatialKeyframe) {
      if (overflowLatched_) {
        return {kInvalidSlotIndex, SlotAllocStatus::kOverflowLatched};
      }
      if (nKf_ >= mMaxKf_) {
        overflowLatched_ = true;
        return {kInvalidSlotIndex, SlotAllocStatus::kSpatialKfCapacityExceeded};
      }
    } else if (kind == SlotKind::kPinnedBase) {
      if (nPin_ >= mMaxPin_) {
        return {kInvalidSlotIndex, SlotAllocStatus::kPinCapacityExceeded};
      }
      if (isTrackerPin && nTrackerPin_ >= static_cast<int>(kMaxTrackerPinnedSlots)) {
        return {kInvalidSlotIndex, SlotAllocStatus::kTrackerSlotQuotaExceeded};
      }
    } else if (kind == SlotKind::kInternalAnchor) {
      if (nInternal_ >= mMaxInt_) {
        return {kInvalidSlotIndex, SlotAllocStatus::kInternalAnchorCapacityExceeded};
      }
    }

    if (freeList_.empty()) {
      if (kind == SlotKind::kSpatialKeyframe) {
        overflowLatched_ = true;
      }
      return {kInvalidSlotIndex, SlotAllocStatus::kPoolExhausted};
    }

    const std::uint16_t slot = freeList_.back();
    freeList_.pop_back();

    Row6xLiveMatrix pNewL(kPoseTangentDim, dX_);
    pNewL.noalias() = fClone * pLl_;

    Matrix6d pNewNew;
    pNewNew.noalias() = fClone * pNewL.transpose();
    pNewNew = (0.5 * (pNewNew + pNewNew.transpose())).eval();

    const Eigen::Index slotCol = poseOffset(slot);
    pLb_.middleCols<kPoseTangentDim>(slotCol) = pNewL.transpose();
    for (const std::uint16_t sB : activeSlots_) {
      const Matrix6d cross = fClone * pLb_.middleCols<kPoseTangentDim>(poseOffset(sB));
      setBbBlock(slot, sB, cross);
    }
    setBbBlock(slot, slot, pNewNew);
    if (dTheta_ > 0) {
      jB_.middleRows<kPoseTangentDim>(slotCol).noalias() = fClone * jL_ + lTheta;
    }
    mB_.middleRows<kPoseTangentDim>(slotCol).noalias() = fClone * mL_;

    slotToActivePos_[slot] = static_cast<std::int32_t>(activeSlots_.size());
    activeSlots_.push_back(slot);
    slotKind_[slot] = kind;
    slotIsTrackerPin_[slot] = (kind == SlotKind::kPinnedBase && isTrackerPin) ? 1 : 0;
    slotScaledMask_[slot] = activeScaleMask_;
    if (kind == SlotKind::kSpatialKeyframe) {
      ++nKf_;
    } else if (kind == SlotKind::kPinnedBase) {
      ++nPin_;
      if (isTrackerPin) {
        ++nTrackerPin_;
      }
    } else if (kind == SlotKind::kInternalAnchor) {
      ++nInternal_;
    }
    return {static_cast<std::int32_t>(slot), SlotAllocStatus::kOk};
  }

  static constexpr std::uint8_t kLidarThetaScaledBit = 1u << 0;
  static constexpr std::uint8_t kWheelThetaScaledBit = 1u << 1;
  static constexpr std::uint8_t kXiScaledBit = 1u << 2;

  void applyIdempotentResetScales(bool lidarScaled, bool wheelScaled, bool xiScaled) noexcept
  {
    if (!configured_) {
      return;
    }
    const double s2 = std::sqrt(2.0);
    if (lidarScaled) {
      activeScaleMask_ |= kLidarThetaScaledBit;
    }
    if (wheelScaled) {
      activeScaleMask_ |= kWheelThetaScaledBit;
    }
    if (xiScaled) {
      activeScaleMask_ |= kXiScaledBit;
    } else {
      activeScaleMask_ = static_cast<std::uint8_t>(activeScaleMask_ & ~kXiScaledBit);
    }
    for (const std::uint16_t s : activeSlots_) {
      const Eigen::Index off = poseOffset(s);
      if (lidarScaled && !(slotScaledMask_[s] & kLidarThetaScaledBit) && dTheta_ >= 7) {
        jB_.block<kPoseTangentDim, 7>(off, 0) *= s2;
        slotScaledMask_[s] |= kLidarThetaScaledBit;
      }
      if (wheelScaled && !(slotScaledMask_[s] & kWheelThetaScaledBit) && dTheta_ > 7) {
        jB_.block(off, 7, kPoseTangentDim, dTheta_ - 7) *= s2;
        slotScaledMask_[s] |= kWheelThetaScaledBit;
      }
      if (xiScaled && !(slotScaledMask_[s] & kXiScaledBit)) {
        mB_.middleRows<kPoseTangentDim>(off) *= s2;
        slotScaledMask_[s] |= kXiScaledBit;
      } else if (!xiScaled && mB_.middleRows<kPoseTangentDim>(off).isZero(0.0)) {
        slotScaledMask_[s] = static_cast<std::uint8_t>(slotScaledMask_[s] & ~kXiScaledBit);
      }
    }
  }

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

  bool addAdditionalSlotDiagonalCovariance(std::uint16_t slot, const Matrix6d & qAdd) noexcept
  {
    if (!isSlotActive(slot) || !qAdd.allFinite()) {
      return false;
    }
    Matrix6d diag = getBbBlock(slot, slot) + qAdd;
    diag = (0.5 * (diag + diag.transpose())).eval();
    setBbBlock(slot, slot, diag);
    return true;
  }

  bool addCrossSlotCovariance(std::uint16_t slotA, std::uint16_t slotB, const Matrix6d & deltaPAB) noexcept
  {
    if (!isSlotActive(slotA) || !isSlotActive(slotB) || !deltaPAB.allFinite()) {
      return false;
    }
    if (slotA == slotB) {
      return addAdditionalSlotDiagonalCovariance(slotA, deltaPAB);
    }
    setBbBlock(slotA, slotB, getBbBlock(slotA, slotB) + deltaPAB);
    return true;
  }

  bool addSlotLiveCrossCovariance(std::uint16_t slot, const Eigen::Ref<const Eigen::MatrixXd> & deltaPLb) noexcept
  {
    if (!isSlotActive(slot) || deltaPLb.rows() != dX_ || deltaPLb.cols() != kPoseTangentDim || !deltaPLb.allFinite()) {
      return false;
    }
    pLb_.middleCols<kPoseTangentDim>(poseOffset(slot)) += deltaPLb;
    return true;
  }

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

  bool extractSingleSlotBlocks(std::uint16_t slot, Matrix6d & outPAA, JacobianThetaMatrix & outJA) const noexcept
  {
    if (!isSlotActive(slot)) {
      return false;
    }
    outPAA = getBbBlock(slot, slot);
    outJA.resize(kPoseTangentDim, dTheta_);
    if (dTheta_ > 0) {
      outJA = jB_.middleRows<kPoseTangentDim>(poseOffset(slot));
    }
    return true;
  }

  bool extractSlotLiveCross(std::uint16_t slot, LiveBy6Matrix & outPLSlot) const noexcept
  {
    if (!isSlotActive(slot)) {
      return false;
    }
    outPLSlot.resize(dX_, kPoseTangentDim);
    outPLSlot = pLb_.middleCols<kPoseTangentDim>(poseOffset(slot));
    return true;
  }

  bool setPinnedSlotTrackerFlag(std::uint16_t slot, bool isTracker) noexcept
  {
    if (!isSlotActive(slot) || slotKind_[slot] != SlotKind::kPinnedBase) {
      return false;
    }
    const bool currentlyTracker = slotIsTrackerPin_[slot] != 0;
    if (currentlyTracker == isTracker) {
      return true;
    }
    if (isTracker && nTrackerPin_ >= static_cast<int>(kMaxTrackerPinnedSlots)) {
      return false;
    }
    slotIsTrackerPin_[slot] = isTracker ? 1 : 0;
    nTrackerPin_ += isTracker ? 1 : -1;
    return true;
  }

  // O(1) swap-and-pop retirement (exact marginalization in covariance form, zero matrix moves).
  bool retireSlot(std::uint16_t slot) noexcept
  {
    if (!configured_ || static_cast<int>(slot) >= mCap_) {
      return false;
    }
    const std::int32_t pos = slotToActivePos_[slot];
    if (pos == kInvalidSlotIndex) {
      return false;
    }
    const SlotKind kind = slotKind_[slot];
    const bool wasTracker = slotIsTrackerPin_[slot] != 0;

    const std::uint16_t lastSlot = activeSlots_.back();
    activeSlots_[static_cast<std::size_t>(pos)] = lastSlot;
    slotToActivePos_[lastSlot] = pos;
    activeSlots_.pop_back();

    slotToActivePos_[slot] = kInvalidSlotIndex;
    slotKind_[slot] = SlotKind::kFree;
    slotIsTrackerPin_[slot] = 0;
    slotScaledMask_[slot] = 0;
    freeList_.push_back(slot);

    if (kind == SlotKind::kSpatialKeyframe) {
      --nKf_;
    } else if (kind == SlotKind::kPinnedBase) {
      --nPin_;
      if (wasTracker) {
        --nTrackerPin_;
      }
    } else if (kind == SlotKind::kInternalAnchor) {
      --nInternal_;
    }
    return true;
  }

  // Models StaticHold (zupt_verdict.hold): copy pose 0..5 from internal anchor slot and reset vel 6..8.
  bool overwriteLivePoseFromSlot(std::uint16_t anchorSlot, double velSigma) noexcept
  {
    if (!isSlotActive(anchorSlot) || velSigma < 0.0 || !std::isfinite(velSigma)) {
      return false;
    }
    constexpr int kVelOffset = 6;
    constexpr int kVelDim = 3;
    const Eigen::Index ancCol = poseOffset(anchorSlot);

    const Row6xLiveMatrix pAncL = pLb_.middleCols<kPoseTangentDim>(ancCol).transpose();
    const Matrix6d pAncAnc = getBbBlock(anchorSlot, anchorSlot);

    pLl_.topRows<kPoseTangentDim>() = pAncL;
    pLl_.leftCols<kPoseTangentDim>() = pAncL.transpose();
    pLl_.topLeftCorner<kPoseTangentDim, kPoseTangentDim>() = pAncAnc;
    for (const std::uint16_t sB : activeSlots_) {
      pLb_.block<kPoseTangentDim, kPoseTangentDim>(0, poseOffset(sB)) = getBbBlock(anchorSlot, sB);
    }
    if (dTheta_ > 0) {
      jL_.topRows<kPoseTangentDim>() = jB_.middleRows<kPoseTangentDim>(ancCol);
    }
    mL_.topRows<kPoseTangentDim>() = mB_.middleRows<kPoseTangentDim>(ancCol);

    // Reset velocity rows 6..8 to diag(velSigma^2), zero cross-covariance & sensitivity.
    pLl_.middleRows<kVelDim>(kVelOffset).setZero();
    pLl_.middleCols<kVelDim>(kVelOffset).setZero();
    pLl_.block<kVelDim, kVelDim>(kVelOffset, kVelOffset) = (velSigma * velSigma) * Eigen::Matrix3d::Identity();
    for (const std::uint16_t sB : activeSlots_) {
      pLb_.block<kVelDim, kPoseTangentDim>(kVelOffset, poseOffset(sB)).setZero();
    }
    if (dTheta_ > 0) {
      jL_.middleRows<kVelDim>(kVelOffset).setZero();
    }
    mL_.middleRows<kVelDim>(kVelOffset).setZero();
    return true;
  }

  bool extractPairwiseBlocks(std::uint16_t slotA, std::uint16_t slotB, PairwiseSlotBlocks & out) const noexcept
  {
    if (!isSlotActive(slotA) || !isSlotActive(slotB)) {
      return false;
    }
    out.pAA = getBbBlock(slotA, slotA);
    out.pAB = getBbBlock(slotA, slotB);
    out.pBB = getBbBlock(slotB, slotB);
    out.jA.resize(kPoseTangentDim, dTheta_);
    out.jB.resize(kPoseTangentDim, dTheta_);
    if (dTheta_ > 0) {
      out.jA = jB_.middleRows<kPoseTangentDim>(poseOffset(slotA));
      out.jB = jB_.middleRows<kPoseTangentDim>(poseOffset(slotB));
    }
    return true;
  }

  // Extract pairwise blocks between an active static slot A and a live/reconstructed endpoint B:
  //   e_B = fLiveB * x_L + lThetaB * dTheta + w_B,  Cov(w_B) = qExtraB (independent of x_L, slotA).
  bool extractSlotToLiveBlocks(std::uint16_t slotA,
                               const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & fLiveB,
                               const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & lThetaB,
                               const Matrix6d & qExtraB,
                               PairwiseSlotBlocks & out) const noexcept
  {
    if (!isSlotActive(slotA) || fLiveB.cols() != dX_ || lThetaB.cols() != dTheta_ || !fLiveB.allFinite() ||
        !lThetaB.allFinite() || !qExtraB.allFinite()) {
      return false;
    }
    const Eigen::Index colA = poseOffset(slotA);
    out.pAA = getBbBlock(slotA, slotA);
    out.pAB.noalias() = pLb_.middleCols<kPoseTangentDim>(colA).transpose() * fLiveB.transpose();
    Row6xLiveMatrix fPll(kPoseTangentDim, dX_);
    fPll.noalias() = fLiveB * pLl_;
    Matrix6d pBB;
    pBB.noalias() = fPll * fLiveB.transpose() + qExtraB;
    out.pBB = 0.5 * (pBB + pBB.transpose());
    out.jA.resize(kPoseTangentDim, dTheta_);
    out.jB.resize(kPoseTangentDim, dTheta_);
    if (dTheta_ > 0) {
      out.jA = jB_.middleRows<kPoseTangentDim>(colA);
      out.jB.noalias() = fLiveB * jL_ + lThetaB;
    }
    return true;
  }

  // Compute exact intra-anchor short-range covariance:
  //   DeltaSigma_{a->t} = Cov(F_write * x_L(t) - Gamma * y_a)
  Matrix6d computeIntraAnchorDeltaSigma(
    std::uint16_t anchorSlot,
    const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & fWriteCur,
    const Matrix6d & gammaAnchorToCur = Matrix6d::Identity()) const noexcept
  {
    if (!isSlotActive(anchorSlot) || fWriteCur.cols() != dX_ || !fWriteCur.allFinite() ||
        !gammaAnchorToCur.allFinite()) {
      return Matrix6d::Zero();
    }
    const Eigen::Index colA = poseOffset(anchorSlot);
    Row6xLiveMatrix fPll(kPoseTangentDim, dX_);
    fPll.noalias() = fWriteCur * pLl_;
    Matrix6d pCurCur;
    pCurCur.noalias() = fPll * fWriteCur.transpose();
    Matrix6d pCurA;
    pCurA.noalias() = fWriteCur * pLb_.middleCols<kPoseTangentDim>(colA);
    const Matrix6d pAA = getBbBlock(anchorSlot, anchorSlot);
    const Matrix6d delta = pCurCur - pCurA * gammaAnchorToCur.transpose() - gammaAnchorToCur * pCurA.transpose() +
                           gammaAnchorToCur * pAA * gammaAnchorToCur.transpose();
    return 0.5 * (delta + delta.transpose());
  }

  // Reconstruct full dense (P, J) in a given slot order for oracle verification or batch queries.
  bool extractDenseOrdered(const std::vector<std::uint16_t> & slotOrder,
                           Eigen::MatrixXd & pFull,
                           Eigen::MatrixXd & jFull) const
  {
    if (!configured_) {
      return false;
    }
    for (const std::uint16_t s : slotOrder) {
      if (!isSlotActive(s)) {
        return false;
      }
    }
    const Eigen::Index n = static_cast<Eigen::Index>(dX_) + poseOffset(slotOrder.size());
    pFull.setZero(n, n);
    jFull.setZero(n, dTheta_);
    pFull.topLeftCorner(dX_, dX_) = pLl_;
    if (dTheta_ > 0) {
      jFull.topRows(dX_) = jL_;
    }
    for (std::size_t i = 0; i < slotOrder.size(); ++i) {
      const std::uint16_t sI = slotOrder[i];
      const Eigen::Index r0 = static_cast<Eigen::Index>(dX_) + poseOffset(i);
      const auto pLbBlk = pLb_.middleCols<kPoseTangentDim>(poseOffset(sI));
      pFull.block(0, r0, dX_, kPoseTangentDim) = pLbBlk;
      pFull.block(r0, 0, kPoseTangentDim, dX_) = pLbBlk.transpose();
      if (dTheta_ > 0) {
        jFull.middleRows<kPoseTangentDim>(r0) = jB_.middleRows<kPoseTangentDim>(poseOffset(sI));
      }
      for (std::size_t j = 0; j < slotOrder.size(); ++j) {
        const std::uint16_t sJ = slotOrder[j];
        const Eigen::Index c0 = static_cast<Eigen::Index>(dX_) + poseOffset(j);
        pFull.block<kPoseTangentDim, kPoseTangentDim>(r0, c0) = getBbBlock(sI, sJ);
      }
    }
    return true;
  }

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
  void setBbBlock(std::uint16_t slotA, std::uint16_t slotB, const Matrix6d & block) noexcept
  {
    if (!configured_ || static_cast<int>(slotA) >= mCap_ || static_cast<int>(slotB) >= mCap_) {
      return;
    }
    bool transposed = false;
    const std::size_t blk = packedUpperBlockIndex(
      static_cast<std::size_t>(slotA), static_cast<std::size_t>(slotB), static_cast<std::size_t>(mCap_), transposed);
    Eigen::Map<Block6RowMajor> mapped(pBbPacked_.data() + blk * kPoseBlockElements);
    if (transposed) {
      mapped = block.transpose();
    } else {
      mapped = block;
    }
  }

  template<typename Derived>
  void readBbBlockInto(std::uint16_t slotA, std::uint16_t slotB, Eigen::MatrixBase<Derived> && dst) const noexcept
  {
    if (!configured_ || static_cast<int>(slotA) >= mCap_ || static_cast<int>(slotB) >= mCap_) {
      dst.setZero();
      return;
    }
    bool transposed = false;
    const std::size_t blk = packedUpperBlockIndex(
      static_cast<std::size_t>(slotA), static_cast<std::size_t>(slotB), static_cast<std::size_t>(mCap_), transposed);
    const Eigen::Map<const Block6RowMajor> mapped(pBbPacked_.data() + blk * kPoseBlockElements);
    if (transposed) {
      dst = mapped.transpose();
    } else {
      dst = mapped;
    }
  }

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
