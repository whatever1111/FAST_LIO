#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <fast_lio_interfaces/fe_export_v2/fe_export_contract_v2.hpp>
#include <fast_lio_interfaces/fe_export_v2/skf_packed_upper_storage.hpp>
#include <limits>
#include <optional>
#include <vector>

namespace lio_slam_core::fe_export_v2
{

inline constexpr double kDefaultParkingBreakSec = 2.0;
inline constexpr double kDefaultDeltaPosThreshM = 3.0;
inline constexpr double kSchemeBetaDeltaTimeMaxSec = 1.5;
inline constexpr int kSchemeBetaMaxSpatialKeyframes = 320;
inline constexpr double kSchemeAlphaDeltaTimeMaxSec = 1.0;
inline constexpr int kSchemeAlphaMaxSpatialKeyframes = 450;
inline constexpr double kDefaultOnlinePointSigma3mCapM = 0.00419;
inline constexpr double kDefaultRevisitAgeGateSec = 10.0;
inline constexpr int kDefaultMinEffectiveFeatures = 200;
inline constexpr double kDefaultLidarRangeSigmaM = 0.015;
inline constexpr double kResidualSigmaMultiplier = 3.0;
inline constexpr double kChi2Dof6P99Threshold = 16.8119;
inline constexpr double kSigma45Deg10mThresholdM = 0.0144906;
inline constexpr double kDefaultMapVoxelSizeM = 0.5;
inline constexpr double kProbeRange10mSquaredM2 = 100.0;

struct B2CappedConfig
{
  double parkingBreakSec = kDefaultParkingBreakSec;
  double deltaPosThreshM = kDefaultDeltaPosThreshM;
  double deltaTimeMaxSec = kSchemeBetaDeltaTimeMaxSec;
  int mMaxSpatialKeyframes = kSchemeBetaMaxSpatialKeyframes;
  bool enableOnlinePointSigmaCap = false;
  double onlinePointSigma3mCapM = kDefaultOnlinePointSigma3mCapM;
  double revisitAgeGateSec = kDefaultRevisitAgeGateSec;
  int minEffectiveFeatures = kDefaultMinEffectiveFeatures;
  double lidarRangeSigmaM = kDefaultLidarRangeSigmaM;
  double maxMahalanobisChi2Dof6 = kChi2Dof6P99Threshold;
  double maxPosteriorPointSigma10mM = kSigma45Deg10mThresholdM;
  double mapVoxelSizeM = kDefaultMapVoxelSizeM;

  static constexpr B2CappedConfig schemeBeta() noexcept
  {
    B2CappedConfig cfg;
    cfg.deltaPosThreshM = kDefaultDeltaPosThreshM;
    cfg.deltaTimeMaxSec = kSchemeBetaDeltaTimeMaxSec;
    cfg.mMaxSpatialKeyframes = kSchemeBetaMaxSpatialKeyframes;
    return cfg;
  }

  static constexpr B2CappedConfig schemeAlpha() noexcept
  {
    B2CappedConfig cfg;
    cfg.deltaPosThreshM = kDefaultDeltaPosThreshM;
    cfg.deltaTimeMaxSec = kSchemeAlphaDeltaTimeMaxSec;
    cfg.mMaxSpatialKeyframes = kSchemeAlphaMaxSpatialKeyframes;
    return cfg;
  }
};

struct WritePoseKey
{
  std::uint64_t frameSeq = 0;
  std::uint32_t generation = 0;
  std::uint8_t origin = 0;

  bool operator==(const WritePoseKey & other) const noexcept
  {
    return frameSeq == other.frameSeq && generation == other.generation && origin == other.origin;
  }
};

struct WritePoseKeyHash
{
  std::size_t operator()(const WritePoseKey & key) const noexcept
  {
    constexpr std::uint64_t kMixA = 0x9e3779b97f4a7c15ULL;
    constexpr std::uint64_t kMixB = 0xbf58476d1ce4e5b9ULL;
    constexpr std::uint32_t kMixShiftA = 30U;
    constexpr std::uint32_t kMixShiftB = 27U;
    std::uint64_t h = key.frameSeq;
    h ^= (static_cast<std::uint64_t>(key.generation) << 8U) | static_cast<std::uint64_t>(key.origin);
    h *= kMixA;
    h ^= h >> kMixShiftA;
    h *= kMixB;
    h ^= h >> kMixShiftB;
    return static_cast<std::size_t>(h);
  }
};

struct WriteBatchShortCovRecord
{
  std::uint16_t anchorSlot = 0;
  Matrix6d deltaSigmaOdom = Matrix6d::Zero();
};

// The write batches by key. A scan's update looks up the batch of every map point its rows are fitted to, so
// a lookup reads the key's own cell in one array and, when another key took it first, the cells after it: no
// node is followed. The records stand apart from the cells and stay where they are, so a record found is valid
// until its key is erased or the table cleared, whatever is inserted meanwhile.
class WriteBatchTable
{
public:
  void clear() noexcept;

  // Room for this many batches without another table being built.
  void reserve(std::size_t batches);

  std::size_t size() const noexcept { return size_; }

  const WriteBatchShortCovRecord * find(const WritePoseKey & key) const noexcept;

  // False for a key the table holds already: its record stays as it is.
  bool insert(const WritePoseKey & key, const WriteBatchShortCovRecord & record);

  // Removes the key. True when the table held it, with the anchor of its record.
  bool erase(const WritePoseKey & key, std::uint16_t & anchorSlot);

private:
  static constexpr std::uint32_t kEmpty = std::numeric_limits<std::uint32_t>::max();
  // Two cells for each batch: a probe ends at an empty cell, and at half full it rarely passes the first.
  static constexpr std::size_t kCellsPerBatch = 2;
  static constexpr std::size_t kMinCells = 16;
  struct Cell
  {
    WritePoseKey key;
    std::uint32_t record = kEmpty;
  };

  std::size_t home(const WritePoseKey & key) const noexcept { return WritePoseKeyHash{}(key) & (cells_.size() - 1); }

  // The cell that holds the key, or the empty cell a search for it ends at.
  std::size_t probe(const WritePoseKey & key) const noexcept;

  void rebuild(std::size_t cells);

  std::vector<Cell> cells_;  // a power of two of them, or none
  std::deque<WriteBatchShortCovRecord> records_;
  std::vector<std::uint32_t> free_;  // records of erased keys, taken again by the next insert
  std::size_t size_ = 0;
};

struct SpatialAnchorRecord
{
  std::uint16_t slot = 0;
  std::uint64_t anchorSeq = 0;
  std::uint64_t bornExportEpoch = 0;
  std::uint32_t mapGeneration = 0;
  double bornTimeSec = 0.0;
  Eigen::Vector3d positionOdom = Eigen::Vector3d::Zero();
  Eigen::Quaterniond rotationOdom = Eigen::Quaterniond::Identity();
  bool exitedBall = false;
  std::size_t liveWriteBatchCount = 0;
  bool active = false;
};

struct RevisitCandidateGeometry
{
  bool geometryValid = false;
  std::uint64_t directRefs = 0;
  std::uint64_t totalRefs = 0;
  std::size_t activeHitAnchors = 0;
  double sumAbsResidualM = 0.0;
  Eigen::Matrix3d sumNormalOuter = Eigen::Matrix3d::Zero();
};

struct RevisitGateInput
{
  bool reanchorDegraded = false;
  std::uint32_t odomFlags = 0;
  int effectiveFeatureCount = 0;
  double meanPlaneResidualM = 0.0;
  Vector6d lidarCorrectionTangent = Vector6d::Zero();
  std::optional<Matrix6d> relCovAnchorToScan;
  RevisitCandidateGeometry candidateGeometry;
  bool hasExplicitChi2 = false;
  double explicitChi2 = 0.0;
  bool hasExplicitSigma10m = false;
  double explicitSigma10mM = 0.0;
};

struct RevisitGateEvaluation
{
  bool passed = false;
  bool ageBypassed = false;
  bool nonDegradedOk = false;
  bool featureCountOk = false;
  bool residualOk = false;
  bool chi2Ok = false;
  bool sigma10mOk = false;
  bool oneHopShareOk = false;
  bool concentrationOk = false;
  bool normalObservabilityOk = false;
  bool candidateResidualOk = false;
  double candidateShareEta = 0.0;
  double candidateNormalSqrtLambda2 = 0.0;
  double candidateMeanAbsResidualM = 0.0;
  double ageSec = 0.0;
  double computedChi2 = 0.0;
  double computedSigma10mM = 0.0;
};

struct AnchorScanContext
{
  double scanTimeSec = 0.0;
  Eigen::Vector3d positionOdom = Eigen::Vector3d::Zero();
  Eigen::Quaterniond rotationOdom = Eigen::Quaterniond::Identity();
  bool parked = false;
  double parkedDurationSec = 0.0;
  double onlinePointSigma3mM = 0.0;
  std::uint64_t currentExportEpoch = 0;
  std::uint32_t currentMapGeneration = 0;
};

enum class AnchorAction : std::uint8_t
{
  kReuseFirstPass = 1,
  kReuseRevisit = 2,
  kCreateNewAnchor = 3,
  kCapacityExceeded = 4,
};

struct AnchorDecision
{
  AnchorAction action = AnchorAction::kCreateNewAnchor;
  std::int32_t anchorSlot = kInvalidSlotIndex;
  std::int32_t rejectedRevisitCandidateSlot = kInvalidSlotIndex;
  RevisitGateEvaluation revisitGate;
};

// Intra-anchor short-range write-pose uncertainty projected onto plane normal n_c:
//   v_{s,intra}(n_c) = n_c^T [I_3, -[l_s]_x] DeltaSigma_{a->t} [I_3; [l_s]_x] n_c
double computeIntraAnchorNormalVariance(const Eigen::Vector3d & planeNormalUnit,
                                        const Eigen::Vector3d & leverArmOdom,
                                        const Matrix6d & deltaSigmaOdom) noexcept;

// Local plane cluster variance:
//   sigma_plane^2 = ((1 + h) / n) * (mean_s v_{p,s}) + s_dof^2
double computeClusterPlaneVariance(const double * supportPointVariances,
                                   std::size_t supportCount,
                                   double leverageH,
                                   double planeFitResidualVar) noexcept;

// Sherman-Morrison exact cluster normal information with ceiling < 1 / sigma_plane^2:
//   I_cluster = (sum_i v_i^{-1}) / (1 + sigma_plane^2 * sum_i v_i^{-1})
double computeClusterNormalInformation(const double * queryPointVariances,
                                       std::size_t queryCount,
                                       double sigmaPlaneSq) noexcept;

void evaluateRevisitGeometry(const RevisitCandidateGeometry & geom,
                             double voxel,
                             double ell,
                             RevisitGateEvaluation & eval) noexcept;

RevisitGateEvaluation evaluateRevisitGate(const SpatialAnchorRecord & anchor,
                                          double scanTimeSec,
                                          const RevisitGateInput & input,
                                          const B2CappedConfig & cfg) noexcept;

class SpatialKeyframeManager
{
public:
  SpatialKeyframeManager() = default;

  bool configure(const B2CappedConfig & cfg, int totalSlotCapacity);

  void breakFirstPassChain() noexcept { currentFirstPassSlot_ = kInvalidSlotIndex; }

  void clear() noexcept;

  void onNonWriteScan(double scanTimeSec, double dtSec, const Eigen::Vector3d & positionOdom, bool parked) noexcept;

  std::optional<std::uint16_t> findNearestRevisitCandidate(const Eigen::Vector3d & positionOdom,
                                                           std::uint64_t currentExportEpoch,
                                                           std::uint32_t currentMapGeneration) const noexcept;

  AnchorDecision selectAnchor(const AnchorScanContext & ctx,
                              const RevisitGateInput * revisitGateForNearest = nullptr) noexcept;

  bool registerCreatedAnchor(std::uint16_t slot,
                             double bornTimeSec,
                             const Eigen::Vector3d & positionOdom,
                             const Eigen::Quaterniond & rotationOdom,
                             std::uint64_t bornExportEpoch,
                             std::uint32_t mapGeneration);

  // Rule 5: monotonic latch of exitedBall for every active spatial anchor.
  void updateExitedBalls(const Eigen::Vector3d & positionOdom) noexcept;

  bool onWritePoseBatchStaged(const WritePoseKey & key, std::uint16_t anchorSlot, const Matrix6d & deltaSigmaOdom);

  void onWritePoseBatchesRetired(const std::vector<WritePoseKey> & retiredKeys,
                                 std::vector<std::uint16_t> & outRetiredAnchorSlots);

  bool commitRevisitReuse(std::uint16_t slot,
                          double scanTimeSec,
                          std::uint64_t currentExportEpoch,
                          std::uint32_t currentMapGeneration) noexcept;

  void retagActiveAnchorsOnGeneration(std::uint32_t mapGeneration,
                                      std::uint64_t oldExportEpoch,
                                      std::uint64_t newExportEpoch) noexcept;

  bool hasWritePoseBatch(const WritePoseKey & key) const noexcept { return writeBatches_.find(key) != nullptr; }

  // The record of a staged batch, valid until the batch is retired or the manager cleared; null without one.
  const WriteBatchShortCovRecord * lookupWriteBatchShortCov(const WritePoseKey & key) const noexcept
  {
    return writeBatches_.find(key);
  }

  const SpatialAnchorRecord * anchorRecord(std::uint16_t slot) const noexcept;

  const B2CappedConfig & config() const noexcept { return cfg_; }
  int totalSlotCapacity() const noexcept { return totalSlotCapacity_; }
  std::size_t activeAnchorCount() const noexcept { return activeAnchorSlots_.size(); }
  std::size_t activeWriteBatchCount() const noexcept { return writeBatches_.size(); }
  const std::vector<std::uint16_t> & activeAnchorSlots() const noexcept { return activeAnchorSlots_; }
  std::int32_t currentFirstPassSlot() const noexcept { return currentFirstPassSlot_; }

private:
  void retireAnchorRecord(std::uint16_t slot) noexcept;

  B2CappedConfig cfg_{};
  int totalSlotCapacity_ = 0;
  std::vector<SpatialAnchorRecord> anchors_;
  std::vector<std::uint16_t> activeAnchorSlots_;
  WriteBatchTable writeBatches_;
  std::int32_t currentFirstPassSlot_ = kInvalidSlotIndex;
  bool hasLastWriteTime_ = false;
  double lastWriteTimeSec_ = 0.0;
  double parkedAccumSec_ = 0.0;
  std::uint64_t nextAnchorSeq_ = 1;
};

}  // namespace lio_slam_core::fe_export_v2
