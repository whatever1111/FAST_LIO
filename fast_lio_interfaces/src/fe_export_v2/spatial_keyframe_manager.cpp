#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <fast_lio_interfaces/fe_export_v2/spatial_keyframe_manager.hpp>
#include <limits>

namespace lio_slam_core::fe_export_v2
{

void WriteBatchTable::clear() noexcept
{
  std::fill(cells_.begin(), cells_.end(), Cell{});
  records_.clear();
  free_.clear();
  size_ = 0;
}

void WriteBatchTable::reserve(std::size_t batches)
{
  std::size_t cells = kMinCells;
  while (cells < kCellsPerBatch * batches)
    cells *= 2;
  if (cells > cells_.size())
    rebuild(cells);
}

const WriteBatchShortCovRecord * WriteBatchTable::find(const WritePoseKey & key) const noexcept
{
  if (size_ == 0)
    return nullptr;
  const Cell & cell = cells_[probe(key)];
  return cell.record == kEmpty ? nullptr : &records_[cell.record];
}

bool WriteBatchTable::insert(const WritePoseKey & key, const WriteBatchShortCovRecord & record)
{
  reserve(size_ + 1);
  Cell & cell = cells_[probe(key)];
  if (cell.record != kEmpty)
    return false;
  cell.key = key;
  if (free_.empty()) {
    cell.record = static_cast<std::uint32_t>(records_.size());
    records_.push_back(record);
  } else {
    cell.record = free_.back();
    free_.pop_back();
    records_[cell.record] = record;
  }
  ++size_;
  return true;
}

bool WriteBatchTable::erase(const WritePoseKey & key, std::uint16_t & anchorSlot)
{
  if (size_ == 0)
    return false;
  std::size_t hole = probe(key);
  if (cells_[hole].record == kEmpty)
    return false;
  anchorSlot = records_[cells_[hole].record].anchorSlot;
  free_.push_back(cells_[hole].record);
  // The keys after the hole that a probe from their own cell reaches only through it move back into it.
  const std::size_t mask = cells_.size() - 1;
  for (std::size_t next = (hole + 1) & mask; cells_[next].record != kEmpty; next = (next + 1) & mask) {
    if (((next - home(cells_[next].key)) & mask) >= ((next - hole) & mask)) {
      cells_[hole] = cells_[next];
      hole = next;
    }
  }
  cells_[hole] = Cell{};
  --size_;
  return true;
}

std::size_t WriteBatchTable::probe(const WritePoseKey & key) const noexcept
{
  const std::size_t mask = cells_.size() - 1;
  std::size_t at = home(key);
  while (cells_[at].record != kEmpty && !(cells_[at].key == key))
    at = (at + 1) & mask;
  return at;
}

void WriteBatchTable::rebuild(std::size_t cells)
{
  std::vector<Cell> old(cells, Cell{});
  old.swap(cells_);
  for (const Cell & cell : old) {
    if (cell.record != kEmpty)
      cells_[probe(cell.key)] = cell;
  }
}

double computeIntraAnchorNormalVariance(const Eigen::Vector3d & planeNormalUnit,
                                        const Eigen::Vector3d & leverArmOdom,
                                        const Matrix6d & deltaSigmaOdom) noexcept
{
  if (!planeNormalUnit.allFinite() || !leverArmOdom.allFinite() || !deltaSigmaOdom.allFinite() ||
      std::abs(planeNormalUnit.squaredNorm() - 1.0) > kQuaternionUnitNormTolerance) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  Eigen::Matrix<double, kPositionDim, kPoseTangentDim> jPoint =
    Eigen::Matrix<double, kPositionDim, kPoseTangentDim>::Zero();
  jPoint.leftCols<kPositionDim>() = Eigen::Matrix3d::Identity();
  jPoint.rightCols<kRotationDim>() = -skewSymmetric(leverArmOdom);

  const Eigen::Matrix3d sigmaPt = jPoint * deltaSigmaOdom * jPoint.transpose();
  const double v = planeNormalUnit.dot(sigmaPt * planeNormalUnit);
  if (!std::isfinite(v)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return (v < 0.0 && v >= kCovariancePsdMinEigenTolerance) ? 0.0 : v;
}

double computeClusterPlaneVariance(const double * supportPointVariances,
                                   std::size_t supportCount,
                                   double leverageH,
                                   double planeFitResidualVar) noexcept
{
  if (supportPointVariances == nullptr || supportCount == 0 || !std::isfinite(leverageH) || leverageH < 0.0 ||
      !std::isfinite(planeFitResidualVar) || planeFitResidualVar < 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double sumVar = 0.0;
  for (std::size_t i = 0; i < supportCount; ++i) {
    if (!std::isfinite(supportPointVariances[i]) || supportPointVariances[i] < 0.0) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    sumVar += supportPointVariances[i];
  }
  const auto n = static_cast<double>(supportCount);
  const double meanVar = sumVar / n;
  return ((1.0 + leverageH) / n) * meanVar + planeFitResidualVar;
}

double computeClusterNormalInformation(const double * queryPointVariances,
                                       std::size_t queryCount,
                                       double sigmaPlaneSq) noexcept
{
  if (queryPointVariances == nullptr || queryCount == 0 || !std::isfinite(sigmaPlaneSq) || sigmaPlaneSq < 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double sumInv = 0.0;
  for (std::size_t i = 0; i < queryCount; ++i) {
    const double vi = queryPointVariances[i];
    if (!std::isfinite(vi) || vi <= 0.0) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    sumInv += 1.0 / vi;
  }
  return sumInv / (1.0 + sigmaPlaneSq * sumInv);
}

void evaluateRevisitGeometry(const RevisitCandidateGeometry & geom,
                             double voxel,
                             double ell,
                             RevisitGateEvaluation & eval) noexcept
{
  if (!geom.geometryValid || geom.directRefs == 0 || geom.directRefs > geom.totalRefs || geom.activeHitAnchors == 0 ||
      !geom.sumNormalOuter.allFinite()) {
    return;
  }
  const auto hits = static_cast<double>(geom.directRefs);
  const auto d = std::max<std::uint64_t>(2U, geom.activeHitAnchors);
  eval.concentrationOk = geom.directRefs >= geom.totalRefs / d + (geom.totalRefs % d != 0U);
  eval.candidateShareEta = hits / static_cast<double>(geom.totalRefs);
  eval.candidateMeanAbsResidualM = geom.sumAbsResidualM / hits;
  eval.candidateResidualOk = eval.candidateMeanAbsResidualM >= 0.0 && eval.candidateMeanAbsResidualM <= ell;
  const Eigen::Matrix3d normal = (0.5 / hits) * (geom.sumNormalOuter + geom.sumNormalOuter.transpose());
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(normal, Eigen::EigenvaluesOnly);
  constexpr double unitTraceTolerance = 1e-4;
  if (solver.info() == Eigen::Success && solver.eigenvalues()[0] >= kCovariancePsdMinEigenTolerance &&
      std::abs(normal.trace() - 1.0) <= unitTraceTolerance) {
    const double lambda2 = std::max(0.0, solver.eigenvalues()[1]);
    eval.candidateNormalSqrtLambda2 = std::sqrt(lambda2);
    eval.normalObservabilityOk = voxel * voxel * lambda2 > 2.0 * ell * ell;
  }
  eval.oneHopShareOk = eval.concentrationOk && eval.normalObservabilityOk && eval.candidateResidualOk;
}

RevisitGateEvaluation evaluateRevisitGate(const SpatialAnchorRecord & anchor,
                                          double scanTimeSec,
                                          const RevisitGateInput & input,
                                          const B2CappedConfig & cfg) noexcept
{
  RevisitGateEvaluation eval;
  if (!std::isfinite(scanTimeSec) || !std::isfinite(anchor.bornTimeSec)) {
    return eval;
  }
  eval.ageSec = scanTimeSec - anchor.bornTimeSec;
  if (eval.ageSec < 0.0) {
    return eval;
  }
  if (eval.ageSec <= cfg.revisitAgeGateSec) {
    eval.ageBypassed = true;
    eval.passed = true;
    return eval;
  }

  // Gate 1: non-degraded & zero odom flags.
  eval.nonDegradedOk = (!input.reanchorDegraded && input.odomFlags == 0U);
  // Gate 2: minimum effective feature count (>= 200).
  eval.featureCountOk = (input.effectiveFeatureCount >= cfg.minEffectiveFeatures);
  // Gate 3: 3-sigma point-to-plane mean residual (<= 3 * sigma_range = 0.045 m).
  const double maxResidualM = kResidualSigmaMultiplier * cfg.lidarRangeSigmaM;
  eval.residualOk = std::isfinite(input.meanPlaneResidualM) && input.meanPlaneResidualM >= 0.0 &&
                    input.meanPlaneResidualM <= maxResidualM;

  const bool relCovSymmetric =
    input.relCovAnchorToScan && input.relCovAnchorToScan->allFinite() &&
    ((*input.relCovAnchorToScan - input.relCovAnchorToScan->transpose()).cwiseAbs().maxCoeff() <=
     kCovarianceSymmetryTolerance);

  // Gate 4: rank-revealing 6-DoF Mahalanobis chi2 <= 16.8119 (jitter-free).
  if (input.hasExplicitChi2) {
    eval.computedChi2 = input.explicitChi2;
    eval.chi2Ok =
      std::isfinite(eval.computedChi2) && eval.computedChi2 >= 0.0 && eval.computedChi2 <= cfg.maxMahalanobisChi2Dof6;
  } else if (relCovSymmetric && input.lidarCorrectionTangent.allFinite()) {
    const Matrix6d sym = 0.5 * (*input.relCovAnchorToScan + input.relCovAnchorToScan->transpose());
    const Eigen::SelfAdjointEigenSolver<Matrix6d> solver(sym);
    if (solver.info() == Eigen::Success && solver.eigenvalues().minCoeff() >= kCovariancePsdMinEigenTolerance) {
      constexpr double kRankRelTol = 1e-12;
      constexpr double kNullspaceProjectionTol = 1e-9;
      const double maxEig = std::max(0.0, solver.eigenvalues().maxCoeff());
      const double eigTol = std::max(kRankRelTol, kRankRelTol * maxEig);
      const Vector6d proj = solver.eigenvectors().transpose() * input.lidarCorrectionTangent;
      bool inNullspace = false;
      double chi2 = 0.0;
      for (int i = 0; i < kPoseTangentDim; ++i) {
        const double eig = solver.eigenvalues()[i];
        if (eig > eigTol) {
          chi2 += (proj[i] * proj[i]) / eig;
        } else if (std::abs(proj[i]) > kNullspaceProjectionTol) {
          inNullspace = true;
          break;
        }
      }
      if (!inNullspace && std::isfinite(chi2)) {
        eval.computedChi2 = chi2;
        eval.chi2Ok = (chi2 <= cfg.maxMahalanobisChi2Dof6);
      }
    }
  }

  // Gate 5: posterior 10 m point std <= sigma_{45deg}(10 m) = 0.0144906 m.
  if (input.hasExplicitSigma10m) {
    eval.computedSigma10mM = input.explicitSigma10mM;
    eval.sigma10mOk = std::isfinite(eval.computedSigma10mM) && eval.computedSigma10mM >= 0.0 &&
                      eval.computedSigma10mM <= cfg.maxPosteriorPointSigma10mM;
  } else if (relCovSymmetric) {
    const Matrix6d symFull = 0.5 * (*input.relCovAnchorToScan + input.relCovAnchorToScan->transpose());
    const Eigen::SelfAdjointEigenSolver<Matrix6d> fullPsdSolver(symFull, Eigen::EigenvaluesOnly);
    if (fullPsdSolver.info() == Eigen::Success &&
        fullPsdSolver.eigenvalues().minCoeff() >= kCovariancePsdMinEigenTolerance) {
      const Eigen::Matrix3d sigmaPos = symFull.topLeftCorner<kPositionDim, kPositionDim>();
      const Eigen::Matrix3d sigmaRot = symFull.bottomRightCorner<kRotationDim, kRotationDim>();
      const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> rotSolver(sigmaRot, Eigen::EigenvaluesOnly);
      if (rotSolver.info() == Eigen::Success && rotSolver.eigenvalues().minCoeff() >= kCovariancePsdMinEigenTolerance) {
        const double rotTrace = std::max(0.0, sigmaRot.trace());
        const Eigen::Matrix3d probeMat =
          sigmaPos + (kProbeRange10mSquaredM2 * 0.5 * rotTrace) * Eigen::Matrix3d::Identity();
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(probeMat, Eigen::EigenvaluesOnly);
        if (solver.info() == Eigen::Success && solver.eigenvalues().minCoeff() >= kCovariancePsdMinEigenTolerance) {
          const double maxVar = std::max(0.0, solver.eigenvalues().maxCoeff());
          eval.computedSigma10mM = std::sqrt(maxVar);
          eval.sigma10mOk =
            std::isfinite(eval.computedSigma10mM) && eval.computedSigma10mM <= cfg.maxPosteriorPointSigma10mM;
        }
      }
    }
  }

  evaluateRevisitGeometry(input.candidateGeometry, cfg.mapVoxelSizeM, maxResidualM, eval);

  eval.passed = eval.nonDegradedOk && eval.featureCountOk && eval.residualOk && eval.chi2Ok && eval.sigma10mOk &&
                eval.oneHopShareOk;
  return eval;
}

bool SpatialKeyframeManager::configure(const B2CappedConfig & cfg, int totalSlotCapacity)
{
  if (totalSlotCapacity <= 0 || cfg.mMaxSpatialKeyframes < 0 || cfg.deltaPosThreshM <= 0.0 ||
      cfg.deltaTimeMaxSec < 0.0 || cfg.parkingBreakSec < 0.0 || !std::isfinite(cfg.lidarRangeSigmaM) ||
      cfg.lidarRangeSigmaM <= 0.0 || !std::isfinite(cfg.mapVoxelSizeM) || cfg.mapVoxelSizeM <= 0.0) {
    return false;
  }
  cfg_ = cfg;
  totalSlotCapacity_ = totalSlotCapacity;
  const auto capSz = static_cast<std::size_t>(totalSlotCapacity_);
  anchors_.assign(capSz, SpatialAnchorRecord{});
  activeAnchorSlots_.clear();
  activeAnchorSlots_.reserve(capSz);
  writeBatches_.clear();
  constexpr std::size_t kWriteBatchReserveMultiplier = 4U;
  writeBatches_.reserve(capSz * kWriteBatchReserveMultiplier);
  currentFirstPassSlot_ = kInvalidSlotIndex;
  hasLastWriteTime_ = false;
  lastWriteTimeSec_ = 0.0;
  parkedAccumSec_ = 0.0;
  nextAnchorSeq_ = 1;
  return true;
}

void SpatialKeyframeManager::clear() noexcept
{
  for (SpatialAnchorRecord & rec : anchors_) {
    rec = SpatialAnchorRecord{};
  }
  activeAnchorSlots_.clear();
  writeBatches_.clear();
  currentFirstPassSlot_ = kInvalidSlotIndex;
  hasLastWriteTime_ = false;
  lastWriteTimeSec_ = 0.0;
  parkedAccumSec_ = 0.0;
}

void SpatialKeyframeManager::onNonWriteScan(double scanTimeSec,
                                            double dtSec,
                                            const Eigen::Vector3d & positionOdom,
                                            bool parked) noexcept
{
  if (parked && std::isfinite(dtSec) && dtSec > 0.0) {
    parkedAccumSec_ += dtSec;
  } else if (!parked) {
    parkedAccumSec_ = 0.0;
  }
  if (parkedAccumSec_ >= cfg_.parkingBreakSec ||
      (hasLastWriteTime_ && std::isfinite(scanTimeSec) && (scanTimeSec - lastWriteTimeSec_) >= cfg_.parkingBreakSec)) {
    currentFirstPassSlot_ = kInvalidSlotIndex;
  }
  updateExitedBalls(positionOdom);
}

std::optional<std::uint16_t>
SpatialKeyframeManager::findNearestRevisitCandidate(const Eigen::Vector3d & positionOdom,
                                                    std::uint64_t currentExportEpoch,
                                                    std::uint32_t currentMapGeneration) const noexcept
{
  if (!positionOdom.allFinite()) {
    return std::nullopt;
  }
  std::optional<std::uint16_t> bestSlot;
  double bestDist = cfg_.deltaPosThreshM;
  std::uint64_t bestSeq = std::numeric_limits<std::uint64_t>::max();

  for (const std::uint16_t slot : activeAnchorSlots_) {
    const SpatialAnchorRecord & anchor = anchors_[slot];
    if (!anchor.active || !anchor.exitedBall || anchor.bornExportEpoch != currentExportEpoch ||
        anchor.mapGeneration != currentMapGeneration) {
      continue;
    }
    const double dist = (positionOdom - anchor.positionOdom).norm();
    if (dist >= cfg_.deltaPosThreshM) {
      continue;
    }
    constexpr double kDistTieEps = 1e-12;
    if (!bestSlot.has_value() || dist < bestDist - kDistTieEps ||
        (std::abs(dist - bestDist) <= kDistTieEps && anchor.anchorSeq < bestSeq)) {
      bestDist = dist;
      bestSeq = anchor.anchorSeq;
      bestSlot = slot;
    }
  }
  return bestSlot;
}

AnchorDecision SpatialKeyframeManager::selectAnchor(const AnchorScanContext & ctx,
                                                    const RevisitGateInput * revisitGateForNearest) noexcept
{
  AnchorDecision decision;
  if (!ctx.positionOdom.allFinite() || !std::isfinite(ctx.scanTimeSec)) {
    decision.action = AnchorAction::kCreateNewAnchor;
    return decision;
  }

  // Rule 1: parking break severs first-pass chain.
  const bool gapBreak = hasLastWriteTime_ && ((ctx.scanTimeSec - lastWriteTimeSec_) >= cfg_.parkingBreakSec);
  if (ctx.parked || ctx.parkedDurationSec >= cfg_.parkingBreakSec || parkedAccumSec_ >= cfg_.parkingBreakSec ||
      gapBreak) {
    currentFirstPassSlot_ = kInvalidSlotIndex;
  }
  if (!ctx.parked) {
    parkedAccumSec_ = 0.0;
  }

  // Rule 2: first-pass continuous attachment to current un-exited anchor within (dp, dt[, online sigma cap])
  //         strictly within the same exportEpoch & mapGeneration.
  if (currentFirstPassSlot_ != kInvalidSlotIndex && currentFirstPassSlot_ < totalSlotCapacity_) {
    const SpatialAnchorRecord & cur = anchors_[static_cast<std::size_t>(currentFirstPassSlot_)];
    if (cur.active && !cur.exitedBall && cur.bornExportEpoch == ctx.currentExportEpoch &&
        cur.mapGeneration == ctx.currentMapGeneration) {
      const double dist = (ctx.positionOdom - cur.positionOdom).norm();
      const double age = ctx.scanTimeSec - cur.bornTimeSec;
      const bool sigmaCapOk =
        !cfg_.enableOnlinePointSigmaCap || (ctx.onlinePointSigma3mM <= cfg_.onlinePointSigma3mCapM);
      if (dist < cfg_.deltaPosThreshM && age >= 0.0 && age <= cfg_.deltaTimeMaxSec && sigmaCapOk) {
        decision.action = AnchorAction::kReuseFirstPass;
        decision.anchorSlot = currentFirstPassSlot_;
        hasLastWriteTime_ = true;
        lastWriteTimeSec_ = ctx.scanTimeSec;
        return decision;
      }
    }
  }

  // Rule 3: revisit pool search among exitedBall == true anchors within dp_th and same epoch/generation.
  const std::optional<std::uint16_t> candSlot =
    findNearestRevisitCandidate(ctx.positionOdom, ctx.currentExportEpoch, ctx.currentMapGeneration);
  if (candSlot.has_value()) {
    const SpatialAnchorRecord & cand = anchors_[*candSlot];
    const RevisitGateInput defaultInput{};
    const RevisitGateInput & gateInput = (revisitGateForNearest != nullptr) ? *revisitGateForNearest : defaultInput;
    decision.revisitGate = evaluateRevisitGate(cand, ctx.scanTimeSec, gateInput, cfg_);
    if (decision.revisitGate.passed) {
      decision.action = AnchorAction::kReuseRevisit;
      decision.anchorSlot = static_cast<std::int32_t>(*candSlot);
      currentFirstPassSlot_ = kInvalidSlotIndex;
      hasLastWriteTime_ = true;
      lastWriteTimeSec_ = ctx.scanTimeSec;
      return decision;
    }
    decision.rejectedRevisitCandidateSlot = static_cast<std::int32_t>(*candSlot);
  }

  // Rule 4: caller must allocate a new spatial keyframe anchor slot.
  decision.action = AnchorAction::kCreateNewAnchor;
  decision.anchorSlot = kInvalidSlotIndex;
  return decision;
}

bool SpatialKeyframeManager::registerCreatedAnchor(std::uint16_t slot,
                                                   double bornTimeSec,
                                                   const Eigen::Vector3d & positionOdom,
                                                   const Eigen::Quaterniond & rotationOdom,
                                                   std::uint64_t bornExportEpoch,
                                                   std::uint32_t mapGeneration)
{
  if (static_cast<int>(slot) >= totalSlotCapacity_ || anchors_[slot].active || !std::isfinite(bornTimeSec) ||
      !positionOdom.allFinite() || !isValidUnitQuaternion(rotationOdom)) {
    return false;
  }
  SpatialAnchorRecord & rec = anchors_[slot];
  rec.slot = slot;
  rec.anchorSeq = nextAnchorSeq_++;
  rec.bornExportEpoch = bornExportEpoch;
  rec.mapGeneration = mapGeneration;
  rec.bornTimeSec = bornTimeSec;
  rec.positionOdom = positionOdom;
  rec.rotationOdom = rotationOdom.normalized();
  rec.exitedBall = false;
  rec.liveWriteBatchCount = 0;
  rec.active = true;

  activeAnchorSlots_.push_back(slot);
  currentFirstPassSlot_ = static_cast<std::int32_t>(slot);
  hasLastWriteTime_ = true;
  lastWriteTimeSec_ = bornTimeSec;
  return true;
}

void SpatialKeyframeManager::updateExitedBalls(const Eigen::Vector3d & positionOdom) noexcept
{
  if (!positionOdom.allFinite()) {
    return;
  }
  for (const std::uint16_t slot : activeAnchorSlots_) {
    SpatialAnchorRecord & rec = anchors_[slot];
    if (!rec.active || rec.exitedBall) {
      continue;
    }
    if ((positionOdom - rec.positionOdom).norm() >= cfg_.deltaPosThreshM) {
      rec.exitedBall = true;
    }
  }
}

bool SpatialKeyframeManager::onWritePoseBatchStaged(const WritePoseKey & key,
                                                    std::uint16_t anchorSlot,
                                                    const Matrix6d & deltaSigmaOdom)
{
  if (static_cast<int>(anchorSlot) >= totalSlotCapacity_ || !anchors_[anchorSlot].active) {
    return false;
  }
  if (!writeBatches_.insert(key, WriteBatchShortCovRecord{anchorSlot, deltaSigmaOdom})) {
    return false;  // Duplicate key rejected.
  }
  ++anchors_[anchorSlot].liveWriteBatchCount;
  return true;
}

void SpatialKeyframeManager::onWritePoseBatchesRetired(const std::vector<WritePoseKey> & retiredKeys,
                                                       std::vector<std::uint16_t> & outRetiredAnchorSlots)
{
  outRetiredAnchorSlots.clear();
  for (const WritePoseKey & key : retiredKeys) {
    std::uint16_t anchorSlot = 0;
    if (!writeBatches_.erase(key, anchorSlot)) {
      continue;
    }

    if (static_cast<int>(anchorSlot) >= totalSlotCapacity_ || !anchors_[anchorSlot].active) {
      continue;
    }
    SpatialAnchorRecord & rec = anchors_[anchorSlot];
    if (rec.liveWriteBatchCount > 0) {
      --rec.liveWriteBatchCount;
    }
    if (rec.liveWriteBatchCount == 0) {
      retireAnchorRecord(anchorSlot);
      outRetiredAnchorSlots.push_back(anchorSlot);
    }
  }
}

bool SpatialKeyframeManager::commitRevisitReuse(std::uint16_t slot,
                                                double scanTimeSec,
                                                std::uint64_t currentExportEpoch,
                                                std::uint32_t currentMapGeneration) noexcept
{
  const auto * rec = anchorRecord(slot);
  if (!rec || !rec->exitedBall || rec->bornExportEpoch != currentExportEpoch ||
      rec->mapGeneration != currentMapGeneration || !std::isfinite(scanTimeSec))
    return false;
  currentFirstPassSlot_ = kInvalidSlotIndex;
  hasLastWriteTime_ = true;
  lastWriteTimeSec_ = scanTimeSec;
  return true;
}

void SpatialKeyframeManager::retagActiveAnchorsOnGeneration(std::uint32_t mapGeneration,
                                                            std::uint64_t oldExportEpoch,
                                                            std::uint64_t newExportEpoch) noexcept
{
  for (const std::uint16_t slot : activeAnchorSlots_) {
    SpatialAnchorRecord & rec = anchors_[slot];
    if (rec.active && rec.mapGeneration == mapGeneration && rec.bornExportEpoch == oldExportEpoch) {
      rec.bornExportEpoch = newExportEpoch;
    }
  }
}

const SpatialAnchorRecord * SpatialKeyframeManager::anchorRecord(std::uint16_t slot) const noexcept
{
  if (static_cast<int>(slot) >= totalSlotCapacity_ || !anchors_[slot].active) {
    return nullptr;
  }
  return &anchors_[slot];
}

void SpatialKeyframeManager::retireAnchorRecord(std::uint16_t slot) noexcept
{
  anchors_[slot].active = false;
  if (currentFirstPassSlot_ == static_cast<std::int32_t>(slot)) {
    currentFirstPassSlot_ = kInvalidSlotIndex;
  }
  const auto it = std::find(activeAnchorSlots_.begin(), activeAnchorSlots_.end(), slot);
  if (it != activeAnchorSlots_.end()) {
    *it = activeAnchorSlots_.back();
    activeAnchorSlots_.pop_back();
  }
}

}  // namespace lio_slam_core::fe_export_v2
