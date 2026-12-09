// A base pinned after the fact, at a stamp the live state has already left, must end with the blocks it
// would hold had it been pinned on time. Two companions take the same scans; one pins on time, the other
// afterwards, and every relative they then export is compared element by element.

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <fast_lio_interfaces/fe_export_v2/companion_async_worker.hpp>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace
{

using namespace lio_slam_core::fe_export_v2;

constexpr std::int64_t kStartNs = 1000000000LL;
constexpr std::int64_t kSubstepNs = 5000000LL;
constexpr int kSubstepsPerScan = 20;
constexpr std::int64_t kScanNs = kSubstepNs * kSubstepsPerScan;
constexpr double kNsToSec = 1e-9;
constexpr double kExactTolerance = 1e-13;
constexpr std::uint64_t kSeed = 20261203ULL;
// Each stream of the scenario draws from its own generator, seeded by the scan index.
constexpr std::uint64_t kImuSeedStride = 7919U;
constexpr std::uint64_t kScanSeedStride = 104729U;
constexpr std::uint64_t kSensitivitySeedStride = 31U;
constexpr double kInitialCorrelationScale = 1e-3;
constexpr double kSpeedMps = 10.0;
constexpr double kYawRateRadps = 0.2;
constexpr double kAnchorSpacingM = 1.5;
constexpr double kInitialVariance = 1e-3;
constexpr double kTransitionScale = 5e-4;
constexpr double kProcessNoiseScale = 3e-4;
constexpr double kSensitivityScale = 1e-3;
constexpr double kUpdateContraction = 0.9;
constexpr double kUpdateScale = 0.02;
constexpr double kGainScale = 0.05;
constexpr double kHoldVelocitySigma = 0.01;
constexpr int kTiltClosePeriod = 5;
constexpr int kMaxHitsPerScan = 3;

// The scans at which the scenario pins, releases, retires and holds.
constexpr int kEarlyPinScan = 2;
constexpr int kReleasedPinScan = 3;
constexpr int kPinScan = 6;
constexpr int kSecondPinScan = kPinScan + 3;
constexpr int kReleaseScan = kPinScan + 2;
constexpr int kInternalAnchorScan = kPinScan + 4;
constexpr int kStaticHoldScan = kPinScan + 6;
constexpr int kRetireScan = kPinScan + 8;
constexpr int kLatePinScan = kPinScan + 20;
constexpr int kFinalScan = kLatePinScan + 4;
// Offsets of the reconstructed bases inside the scan after kPinScan: inside a sub-step and on a boundary.
constexpr std::int64_t kInsideSubstepOffsetNs = 37500000LL;
constexpr std::int64_t kOnBoundaryOffsetNs = 60000000LL;

Eigen::MatrixXd randomMatrix(std::mt19937_64 & rng, int rows, int cols, double scale)
{
  std::normal_distribution<double> dist(0.0, scale);
  Eigen::MatrixXd m(rows, cols);
  for (int c = 0; c < cols; ++c) {
    for (int r = 0; r < rows; ++r) {
      m(r, c) = dist(rng);
    }
  }
  return m;
}

Eigen::MatrixXd randomPsd(std::mt19937_64 & rng, int dim, double scale)
{
  const Eigen::MatrixXd root = randomMatrix(rng, dim, dim, scale);
  return root * root.transpose();
}

Id128 makeId(std::uint8_t tag, std::uint64_t seq)
{
  Id128 id{};
  id[0] = tag;
  for (std::size_t i = 0; i < sizeof(seq); ++i) {
    id[sizeof(seq) + i] = static_cast<std::uint8_t>((seq >> (i * 8U)) & 0xffU);
  }
  return id;
}

std::vector<ThetaColumnGroup> thetaLayout(std::uint16_t cols)
{
  constexpr std::uint16_t kExtrinsicCols = 6;
  std::vector<ThetaColumnGroup> groups;
  std::uint16_t offset = 0;
  std::uint8_t head = 0;
  while (offset < cols) {
    ThetaColumnGroup g;
    g.kind = head == 0 ? ThetaGroupKind::kPrimaryLidarImuExtrinsic : ThetaGroupKind::kSecondaryHeadExtrinsic;
    g.headIndex = head;
    g.colOffset = offset;
    g.colDim = std::min<std::uint16_t>(kExtrinsicCols, static_cast<std::uint16_t>(cols - offset));
    g.calibrationRef.fill(static_cast<std::uint8_t>(head + 1));
    g.relationship = SourceRelationship::kKnown;
    g.bound.kind = BoundKind::kUnknown;
    groups.push_back(g);
    offset = static_cast<std::uint16_t>(offset + g.colDim);
    head = 2;
  }
  return groups;
}

ClockStamp stampAt(std::int64_t ns)
{
  return ClockStamp{"steady", 1, ns};
}

/// The pose of the scenario's trajectory: a constant speed and a constant yaw rate.
EndpointSummary endpointAt(std::int64_t ns)
{
  const double t = static_cast<double>(ns - kStartNs) * kNsToSec;
  EndpointSummary ep;
  ep.stamp = stampAt(ns);
  ep.pOdomBase = Eigen::Vector3d(kSpeedMps * t, 0.0, 0.0);
  ep.qOdomBase = Eigen::Quaterniond(Eigen::AngleAxisd(kYawRateRadps * t, Eigen::Vector3d::UnitZ()));
  ep.timeJacobianOdom << kSpeedMps, 0.0, 0.0, 0.0, 0.0, kYawRateRadps;
  ep.construction = EndpointConstruction::kCommittedFeScan;
  return ep;
}

/// Makes a scan's IMU known to the ring before the scan, as a consumer that pins ahead of it needs.
void recordAhead(FixedMapSkfCompanion & companion, const ScanImuCompound & scan)
{
  CausalImuSegment seg;
  seg.tStartNs = scan.tStartNs;
  for (const ImuSubstepRecord & sub : scan.substeps) {
    seg.tEndNs = seg.tStartNs + sub.dtNs;
    seg.fStep = sub.phiStep;
    seg.qStep = sub.qStep;
    seg.bThetaStep = sub.bThetaStep;
    seg.pEndOdom = sub.pEndOdom;
    seg.qEndOdom = sub.qEndOdom;
    seg.timeJacobianEndOdom = sub.timeJacobianEndOdom;
    ASSERT_TRUE(companion.recordCausalImuSegment(seg));
    seg.tStartNs = seg.tEndNs;
  }
}

/// One companion fed a scenario that depends only on the scan index, so two of them take the same scans
/// whatever is pinned in between.
class Drive
{
public:
  explicit Drive(MapInsertionPoseMode mode, bool liveSourcesWitnessed = true)
      : dX_(mode == MapInsertionPoseMode::kImuTiltLevelled ? kLiveDimStage1Levelled : kLiveDimStage2MainPose)
  {
    constexpr std::uint16_t kThetaCols = 12;
    CompanionConfig cfg;
    cfg.mapInsertionMode = mode;
    cfg.keyframeConfig.deltaPosThreshM = kAnchorSpacingM;
    cfg.thetaCols = kThetaCols;
    cfg.thetaLayout = thetaLayout(kThetaCols);
    cfg.liveSourcesWitnessed = liveSourcesWitnessed;
    dTheta_ = kThetaCols;
    fBase_ = Eigen::MatrixXd::Zero(kPoseTangentDim, dX_);
    fBase_.leftCols<kPoseTangentDim>().setIdentity();
    std::mt19937_64 rng(kSeed);
    const Eigen::MatrixXd initP =
      kInitialVariance * Eigen::MatrixXd::Identity(dX_, dX_) + randomPsd(rng, dX_, kInitialCorrelationScale);
    const Eigen::MatrixXd initJ = randomMatrix(rng, dX_, dTheta_, kSensitivityScale);
    initialized_ = companion.initialize(cfg, initP, initJ, endpoint(kStartNs), fBase_, lBase(0));
  }

  static std::int64_t scanStampNs(int scan) { return kStartNs + static_cast<std::int64_t>(scan) * kScanNs; }
  static ClockStamp stamp(std::int64_t ns) { return stampAt(ns); }

  /// The prediction steps of the scan that ends at scanStampNs(scan).
  ScanImuCompound compound(int scan) const
  {
    std::mt19937_64 rng(kSeed + static_cast<std::uint64_t>(scan) * kImuSeedStride);
    ScanImuCompound out;
    out.tStartNs = scanStampNs(scan - 1);
    out.substeps.resize(kSubstepsPerScan);
    std::int64_t endNs = out.tStartNs;
    for (ImuSubstepRecord & sub : out.substeps) {
      endNs += kSubstepNs;
      sub.dtNs = kSubstepNs;
      sub.phiStep = Eigen::MatrixXd::Identity(dX_, dX_) + randomMatrix(rng, dX_, dX_, kTransitionScale);
      sub.qStep = randomPsd(rng, dX_, kProcessNoiseScale);
      sub.bThetaStep = randomMatrix(rng, dX_, dTheta_, kSensitivityScale);
      const EndpointSummary end = endpoint(endNs);
      sub.pEndOdom = end.pOdomBase;
      sub.qEndOdom = end.qOdomBase;
      sub.timeJacobianEndOdom = end.timeJacobianOdom;
    }
    return out;
  }

  /// Makes the IMU of the next scan known to the ring, as a consumer that pins ahead of the scan needs.
  void prerecordNextScan() { recordAhead(companion, compound(scan_ + 1)); }

  /// One scan: prediction, the tilt window, the lidar update on earlier anchors, the commit and the map write.
  void advance()
  {
    ++scan_;
    std::mt19937_64 rng(kSeed + static_cast<std::uint64_t>(scan_) * kScanSeedStride);
    ASSERT_TRUE(companion.predictImu(compound(scan_)));
    if (dX_ == kLiveDimStage1Levelled && scan_ % kTiltClosePeriod == 0) {
      TiltWindowCloseWitness tilt;
      tilt.closed = true;
      tilt.psiClose = Eigen::MatrixXd::Identity(dX_, dX_) + randomMatrix(rng, dX_, dX_, kTransitionScale);
      tilt.qEdge = randomPsd(rng, dX_, kProcessNoiseScale);
      tilt.bThetaClose = randomMatrix(rng, dX_, dTheta_, kSensitivityScale);
      ASSERT_TRUE(companion.onTiltWindowClose(tilt));
    }
    if (scan_ == kStaticHoldScan) {
      ASSERT_TRUE(companion.applyStaticHold(internalAnchor_, kHoldVelocitySigma));
    }
    applyLidarUpdate(rng);
    ASSERT_TRUE(companion.onScanCommitted(endpoint(scanStampNs(scan_)), fBase_, lBase(scan_)));
    writeMap();
    if (scan_ == kInternalAnchorScan) {
      const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic> noTheta =
        Eigen::MatrixXd::Zero(kPoseTangentDim, dTheta_);
      const SlotAllocResult alloc = companion.allocateInternalAnchor(fBase_, noTheta);
      ASSERT_EQ(alloc.status, SlotAllocStatus::kOk);
      internalAnchor_ = static_cast<std::uint16_t>(alloc.slot);
    }
    if (scan_ == kRetireScan) {
      retiredAnchorSlot_ = anchors_.front();
      ASSERT_EQ(companion.onWritePosesRetired(firstAnchorWrites_), 1U);
      anchors_.erase(anchors_.begin());
    }
  }

  void advanceTo(int scan)
  {
    while (scan_ < scan && !::testing::Test::HasFatalFailure()) {
      advance();
    }
  }

  std::uint64_t pin(const std::string & name, std::int64_t stampNs, ConsumerRole role = ConsumerRole::kGraphBackend)
  {
    const PinOutcome out = companion.pinBase(consumer, role, stamp(stampNs), makeId(2, nextObservation_++));
    EXPECT_EQ(out.error, PinError::kNone) << name;
    handles[name] = out.receipt.pinHandleId;
    stamps[name] = stampNs;
    slots[name] = out.receipt.storageSlot;
    return out.receipt.pinHandleId;
  }

  int scan() const { return scan_; }
  bool initialized() const { return initialized_; }
  std::size_t anchorsCreated() const { return anchorsCreated_; }
  /// The storage slot of the anchor retired at kRetireScan.
  std::uint16_t retiredAnchorSlot() const { return retiredAnchorSlot_; }

  FixedMapSkfCompanion companion;
  ConsumerId consumer = makeId(1, 1);
  std::map<std::string, std::uint64_t> handles;
  std::map<std::string, std::int64_t> stamps;
  std::map<std::string, std::uint16_t> slots;

private:
  static EndpointSummary endpoint(std::int64_t ns) { return endpointAt(ns); }

  Eigen::MatrixXd lBase(int scan) const
  {
    std::mt19937_64 rng(kSeed + static_cast<std::uint64_t>(scan) * kSensitivitySeedStride);
    return randomMatrix(rng, kPoseTangentDim, dTheta_, kSensitivityScale);
  }

  // Hits the oldest anchors still alive: the same anchors in both companions, whatever slots they hold.
  void applyLidarUpdate(std::mt19937_64 & rng)
  {
    LidarUpdateWitness update;
    update.aTop18 = kUpdateContraction * SkfPackedUpperStorage::Matrix18d::Identity() +
                    randomMatrix(rng, kLiveUpdateDim, kLiveUpdateDim, kUpdateScale);
    const auto hits = std::min<std::size_t>(anchors_.size(), kMaxHitsPerScan);
    update.hitSlots.assign(anchors_.begin(), anchors_.begin() + static_cast<std::ptrdiff_t>(hits));
    update.wTop18 = randomMatrix(rng, kLiveUpdateDim, static_cast<int>(hits) * kPoseTangentDim, kGainScale);
    update.cThetaTop18 = randomMatrix(rng, kLiveUpdateDim, dTheta_, kSensitivityScale);
    update.qKTop18 = randomPsd(rng, kLiveUpdateDim, kProcessNoiseScale);
    ASSERT_TRUE(companion.onLidarClusterUpdate(update));
  }

  void writeMap()
  {
    const EndpointSummary ep = endpoint(scanStampNs(scan_));
    MapWriteWitness write;
    write.writeKey = WritePoseKey{static_cast<std::uint64_t>(scan_), 1, 0};
    write.scanTimeSec = static_cast<double>(scanStampNs(scan_)) * kNsToSec;
    write.positionOdom = ep.pOdomBase;
    write.rotationOdom = ep.qOdomBase;
    write.fWriteClone = fBase_;
    write.lWriteTheta = lBase(scan_);
    const MapWriteResult result = companion.onMapWriteCommitted(write);
    ASSERT_NE(result.decision.action, AnchorAction::kCapacityExceeded);
    const auto slot = static_cast<std::uint16_t>(result.decision.anchorSlot);
    if (result.decision.action == AnchorAction::kCreateNewAnchor) {
      anchors_.push_back(slot);
      ++anchorsCreated_;
    }
    if (anchorsCreated_ == 1) {
      firstAnchorWrites_.push_back(write.writeKey);
    }
  }

  int dX_;
  int dTheta_ = 0;
  bool initialized_ = false;
  int scan_ = 0;
  std::uint64_t nextObservation_ = 1;
  Eigen::MatrixXd fBase_;
  std::vector<std::uint16_t> anchors_;
  std::vector<WritePoseKey> firstAnchorWrites_;
  std::size_t anchorsCreated_ = 0;
  std::uint16_t internalAnchor_ = 0;
  std::uint16_t retiredAnchorSlot_ = 0;
};

void expectSameEvidence(const RelativeEvidenceV2 & onTime, const RelativeEvidenceV2 & late, const std::string & what)
{
  ASSERT_EQ(onTime.availability, Availability::kAvailable) << what;
  ASSERT_EQ(late.availability, Availability::kAvailable)
    << what << " reason " << static_cast<int>(late.unavailableReason);
  EXPECT_LT((onTime.sigmaStoch - late.sigmaStoch).cwiseAbs().maxCoeff(), kExactTolerance) << what;
  ASSERT_EQ(onTime.jTheta.cols(), late.jTheta.cols()) << what;
  EXPECT_LT((onTime.jTheta - late.jTheta).cwiseAbs().maxCoeff(), kExactTolerance) << what;
  EXPECT_LT((onTime.dRelBa - late.dRelBa).cwiseAbs().maxCoeff(), kExactTolerance) << what;
  EXPECT_LT(onTime.qRelBaBb.angularDistance(late.qRelBaBb), kExactTolerance) << what;
  EXPECT_EQ(onTime.stochasticRelationship, late.stochasticRelationship) << what;
  EXPECT_GT(onTime.sigmaStoch.cwiseAbs().maxCoeff(), 0.0) << what;
}

/// Every relative both companions can export: each ordered pair of bases, and each base to stamps in the
/// scan it was pinned in, in later scans and at the live state.
void expectSameExports(const Drive & onTime, const Drive & late, const std::vector<std::int64_t> & targets)
{
  for (const auto & [nameA, stampA] : onTime.stamps) {
    for (const auto & [nameB, stampB] : onTime.stamps) {
      if (stampA > stampB || nameA == nameB) {
        continue;
      }
      expectSameEvidence(onTime.companion.queryRelativeBetweenPins(onTime.handles.at(nameA), onTime.handles.at(nameB)),
                         late.companion.queryRelativeBetweenPins(late.handles.at(nameA), late.handles.at(nameB)),
                         nameA + " -> " + nameB);
    }
    for (const std::int64_t target : targets) {
      if (target <= stampA) {
        continue;
      }
      expectSameEvidence(onTime.companion.queryRelativeToStamp(onTime.handles.at(nameA), Drive::stamp(target)),
                         late.companion.queryRelativeToStamp(late.handles.at(nameA), Drive::stamp(target)),
                         nameA + " -> stamp " + std::to_string(target));
    }
  }
}

class PastPinTest : public ::testing::TestWithParam<MapInsertionPoseMode>
{};

TEST_P(PastPinTest, BasePinnedAfterwardsEqualsBasePinnedOnTime)
{
  Drive onTime(GetParam());
  Drive late(GetParam());
  ASSERT_TRUE(onTime.initialized());
  ASSERT_TRUE(late.initialized());
  const std::int64_t pinScanNs = Drive::scanStampNs(kPinScan);

  for (Drive * drive : {&onTime, &late}) {
    drive->advanceTo(kEarlyPinScan);
    drive->pin("early", Drive::scanStampNs(kEarlyPinScan), ConsumerRole::kYawTracker);
    drive->advanceTo(kReleasedPinScan);
    drive->pin("released", Drive::scanStampNs(kReleasedPinScan));
    drive->advanceTo(kPinScan);
  }
  ASSERT_FALSE(HasFatalFailure());

  // On time: at the scan itself, and ahead of the next scan over its recorded IMU.
  onTime.pin("at scan", pinScanNs);
  onTime.prerecordNextScan();
  onTime.pin("inside sub-step", pinScanNs + kInsideSubstepOffsetNs, ConsumerRole::kYawTracker);
  onTime.pin("on boundary", pinScanNs + kOnBoundaryOffsetNs);

  for (Drive * drive : {&onTime, &late}) {
    drive->advanceTo(kReleaseScan);
    // Frees a storage slot that later bases and anchors take.
    ASSERT_EQ(drive->companion.releaseBase(drive->consumer, drive->handles.at("released")), ReleaseStatus::kOk);
    drive->handles.erase("released");
    drive->stamps.erase("released");
    drive->advanceTo(kSecondPinScan);
  }
  onTime.pin("later scan", Drive::scanStampNs(kSecondPinScan));
  onTime.advanceTo(kLatePinScan);
  late.advanceTo(kLatePinScan);
  ASSERT_FALSE(HasFatalFailure());

  // Afterwards, twenty scans on and in another order.
  late.pin("later scan", Drive::scanStampNs(kSecondPinScan));
  late.pin("on boundary", pinScanNs + kOnBoundaryOffsetNs);
  late.pin("at scan", pinScanNs);
  late.pin("inside sub-step", pinScanNs + kInsideSubstepOffsetNs, ConsumerRole::kYawTracker);
  ASSERT_FALSE(HasFailure());
  ASSERT_GE(onTime.anchorsCreated(), 8U);

  const std::vector<std::int64_t> targets = {
    pinScanNs + kOnBoundaryOffsetNs + kSubstepNs,  // the scan the reconstructed bases lie in
    Drive::scanStampNs(kPinScan + 1),
    Drive::scanStampNs(kPinScan + 1) + kInsideSubstepOffsetNs,
    Drive::scanStampNs(kStaticHoldScan) + kOnBoundaryOffsetNs,
    Drive::scanStampNs(kLatePinScan - 1) + kInsideSubstepOffsetNs,
    Drive::scanStampNs(kLatePinScan),
  };
  expectSameExports(onTime, late, targets);

  // What comes later sees the same bases too: more scans, a base at the live state, a base in the past.
  for (Drive * drive : {&onTime, &late}) {
    drive->advanceTo(kFinalScan);
    drive->pin("final", Drive::scanStampNs(kFinalScan));
    drive->pin("past of final", Drive::scanStampNs(kFinalScan - 2) + kInsideSubstepOffsetNs);
  }
  ASSERT_FALSE(HasFatalFailure());
  std::vector<std::int64_t> laterTargets = targets;
  laterTargets.push_back(Drive::scanStampNs(kFinalScan - 1) + kOnBoundaryOffsetNs);
  laterTargets.push_back(Drive::scanStampNs(kFinalScan));
  expectSameExports(onTime, late, laterTargets);

  RecordProperty("replay_heap_bytes", static_cast<int>(late.companion.replayHeapBytes()));
  RecordProperty("active_slots", static_cast<int>(late.companion.storage().activeSlotCount()));
}

INSTANTIATE_TEST_SUITE_P(BothMapInsertionModes,
                         PastPinTest,
                         ::testing::Values(MapInsertionPoseMode::kMainFilterPose,
                                           MapInsertionPoseMode::kImuTiltLevelled));

// A base pinned afterwards takes the storage slot a retired anchor has left. Where that base's stamp lies
// the slot was still the anchor's, and the lidar updates up to its retirement hit it. A base pinned after
// that one at an earlier stamp is repeated through those updates and through the static hold between them,
// and must find the anchor in its slot.
TEST(PastPinSlotTest, ABaseInARetiredAnchorsSlotLeavesTheAnchorsPastInPlace)
{
  constexpr int kLaterScans = 4;
  Drive onTime(MapInsertionPoseMode::kMainFilterPose);
  Drive late(MapInsertionPoseMode::kMainFilterPose);
  ASSERT_TRUE(onTime.initialized());
  ASSERT_TRUE(late.initialized());
  const std::int64_t earlierNs = Drive::scanStampNs(kPinScan) + kInsideSubstepOffsetNs;
  const std::int64_t laterNs = Drive::scanStampNs(kSecondPinScan);

  onTime.advanceTo(kPinScan);
  onTime.prerecordNextScan();
  onTime.pin("earlier", earlierNs);
  onTime.advanceTo(kSecondPinScan);
  onTime.pin("later", laterNs);
  onTime.advanceTo(kRetireScan);
  late.advanceTo(kRetireScan);
  ASSERT_FALSE(HasFailure());

  // The anchor has just been retired and nothing has taken its slot yet: the next base does.
  late.pin("later", laterNs);
  ASSERT_EQ(late.slots.at("later"), late.retiredAnchorSlot());
  late.pin("earlier", earlierNs);
  ASSERT_FALSE(HasFailure());

  const std::vector<std::int64_t> targets = {
    Drive::scanStampNs(kSecondPinScan) + kInsideSubstepOffsetNs,
    Drive::scanStampNs(kStaticHoldScan) + kOnBoundaryOffsetNs,
    Drive::scanStampNs(kRetireScan),
  };
  expectSameExports(onTime, late, targets);
  for (Drive * drive : {&onTime, &late}) {
    drive->advanceTo(kRetireScan + kLaterScans);
  }
  ASSERT_FALSE(HasFatalFailure());
  expectSameExports(onTime, late, {Drive::scanStampNs(kRetireScan + kLaterScans)});
}

// A scan of two prediction steps whose attitude blocks turn about different axes: the transitions do not
// commute, and half of one applied twice is not the whole of it.
constexpr int kTurningSteps = 2;
constexpr double kTurnRad = 0.4;
constexpr double kInsideStepFraction = 0.5;
constexpr std::int64_t kInsideStepNs = kStartNs + kSubstepNs + kSubstepNs / 2;  // 7.5 ms on, inside the second step
constexpr std::int64_t kStepsEndNs = kStartNs + kTurningSteps * kSubstepNs;     // 10 ms on, the scan's end
constexpr int kStateDim = kLiveDimStage2MainPose;

class SharedNoiseCase
{
public:
  SharedNoiseCase()
  {
    CompanionConfig cfg;
    cfg.mapInsertionMode = MapInsertionPoseMode::kMainFilterPose;
    std::mt19937_64 rng(kSeed);
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(kStateDim, kStateDim);
    initP_ = kInitialVariance * identity + randomPsd(rng, kStateDim, kInitialCorrelationScale);
    const std::array<Eigen::Vector3d, kTurningSteps> axes = {Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY()};
    for (std::size_t i = 0; i < axes.size(); ++i) {
      transition_[i] = identity + randomMatrix(rng, kStateDim, kStateDim, kTransitionScale);
      transition_[i].block<kRotationDim, kRotationDim>(kPositionDim, kPositionDim) =
        Eigen::AngleAxisd(kTurnRad, axes[i]).toRotationMatrix();
      noise_[i] = randomPsd(rng, kStateDim, kProcessNoiseScale);
    }
    fBase_ = Eigen::MatrixXd::Zero(kPoseTangentDim, kStateDim);
    fBase_.leftCols<kPoseTangentDim>().setIdentity();
    initialized_ =
      companion.initialize(cfg, initP_, Eigen::MatrixXd::Zero(kStateDim, 0), endpointAt(kStartNs), fBase_, noTheta());
  }

  static Eigen::MatrixXd noTheta() { return Eigen::MatrixXd::Zero(kPoseTangentDim, 0); }
  bool initialized() const { return initialized_; }
  const Eigen::MatrixXd & fBase() const { return fBase_; }

  ScanImuCompound scan() const
  {
    ScanImuCompound out;
    out.tStartNs = kStartNs;
    out.substeps.resize(kTurningSteps);
    for (std::size_t i = 0; i < out.substeps.size(); ++i) {
      const EndpointSummary end = endpointAt(kStartNs + static_cast<std::int64_t>(i + 1) * kSubstepNs);
      ImuSubstepRecord & sub = out.substeps[i];
      sub.dtNs = kSubstepNs;
      sub.phiStep = transition_[i];
      sub.qStep = noise_[i];
      sub.bThetaStep.setZero(kStateDim, 0);
      sub.pEndOdom = end.pOdomBase;
      sub.qEndOdom = end.qOdomBase;
      sub.timeJacobianEndOdom = end.timeJacobianOdom;
    }
    return out;
  }

  /// The covariance of the relative pose from the state inside the second step to the state at its end,
  /// with the model written out. Its sources are independent: the initial state, the first step's noise,
  /// and the second step's noise before and after the inside stamp. The state inside the step branches
  /// off the step's start with that part of its transition and of its noise; the state at the step's end
  /// takes the whole transition and both parts of the noise.
  Matrix6d reference() const
  {
    constexpr int kSources = 4;
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(kStateDim, kStateDim);
    const Eigen::MatrixXd part = identity + kInsideStepFraction * (transition_[1] - identity);
    Eigen::MatrixXd toInside(kStateDim, kSources * kStateDim);
    Eigen::MatrixXd toEnd(kStateDim, kSources * kStateDim);
    toInside << part * transition_[0], part, identity, Eigen::MatrixXd::Zero(kStateDim, kStateDim);
    toEnd << transition_[1] * transition_[0], transition_[1], identity, identity;
    Eigen::MatrixXd sources = Eigen::MatrixXd::Zero(kSources * kStateDim, kSources * kStateDim);
    sources.block(0, 0, kStateDim, kStateDim) = initP_;
    sources.block(kStateDim, kStateDim, kStateDim, kStateDim) = noise_[0];
    sources.block(2 * kStateDim, 2 * kStateDim, kStateDim, kStateDim) = kInsideStepFraction * noise_[1];
    sources.block(3 * kStateDim, 3 * kStateDim, kStateDim, kStateDim) = (1.0 - kInsideStepFraction) * noise_[1];
    Eigen::MatrixXd bothEnds(2 * kPoseTangentDim, kSources * kStateDim);
    bothEnds << fBase_ * toInside, fBase_ * toEnd;
    const EndpointSummary inside = endpointAt(kInsideStepNs);
    const Matrix6x12d jacobian = makeRelativePoseJacobian(
      inside.qOdomBase.toRotationMatrix(), inside.pOdomBase, endpointAt(kStepsEndNs).pOdomBase);
    return jacobian * bothEnds * sources * bothEnds.transpose() * jacobian.transpose();
  }

  FixedMapSkfCompanion companion;

private:
  bool initialized_ = false;
  Eigen::MatrixXd initP_;
  std::array<Eigen::MatrixXd, kTurningSteps> transition_;
  std::array<Eigen::MatrixXd, kTurningSteps> noise_;
  Eigen::MatrixXd fBase_;
};

void expectReference(const RelativeEvidenceV2 & evidence, const Matrix6d & reference, const std::string & what)
{
  ASSERT_EQ(evidence.availability, Availability::kAvailable)
    << what << " reason " << static_cast<int>(evidence.unavailableReason);
  EXPECT_LT((evidence.sigmaStoch - reference).cwiseAbs().maxCoeff(), kExactTolerance) << what;
}

// What a state inside a prediction step shares with the state at the step's end is the same whichever way
// the two are brought together: by a question to a stamp, as two bases pinned ahead of the scan, or as a
// base and the live state once the scan has taken the step.
TEST(SharedNoiseTest, AStateInsideAStepSharesItsNoiseAlikeOnEveryPath)
{
  SharedNoiseCase steps;
  ASSERT_TRUE(steps.initialized());
  const Matrix6d reference = steps.reference();
  const ConsumerId consumer = makeId(1, 1);
  recordAhead(steps.companion, steps.scan());
  ASSERT_FALSE(HasFatalFailure());
  const PinOutcome inside =
    steps.companion.pinBase(consumer, ConsumerRole::kGraphBackend, stampAt(kInsideStepNs), makeId(2, 1));
  ASSERT_EQ(inside.error, PinError::kNone);
  const std::uint64_t insideHandle = inside.receipt.pinHandleId;

  expectReference(steps.companion.queryRelativeToStamp(insideHandle, stampAt(kStepsEndNs)), reference, "to a stamp");
  const PinOutcome end =
    steps.companion.pinBase(consumer, ConsumerRole::kGraphBackend, stampAt(kStepsEndNs), makeId(2, 2));
  ASSERT_EQ(end.error, PinError::kNone);
  const std::uint64_t endHandle = end.receipt.pinHandleId;
  expectReference(steps.companion.queryRelativeBetweenPins(insideHandle, endHandle), reference, "between two bases");

  ASSERT_TRUE(steps.companion.predictImu(steps.scan()));
  ASSERT_TRUE(steps.companion.onScanCommitted(endpointAt(kStepsEndNs), steps.fBase(), SharedNoiseCase::noTheta()));
  expectReference(steps.companion.queryRelativeToCurrent(insideHandle), reference, "to the live state");
  expectReference(
    steps.companion.queryRelativeBetweenPins(insideHandle, endHandle), reference, "between two bases after the scan");
  // The base at the scan's end and the live state are one state.
  const RelativeEvidenceV2 same = steps.companion.queryRelativeToCurrent(endHandle);
  ASSERT_EQ(same.availability, Availability::kAvailable);
  EXPECT_LT(same.sigmaStoch.cwiseAbs().maxCoeff(), kExactTolerance);
}

// A body that stands still and rolls at a constant rate through one scan, in a filter whose attitude error
// is the body's.
constexpr double kRollRad = 0.1;
constexpr double kHeadingRad = 0.3;
constexpr double kPitchRad = 0.2;
constexpr double kWorldYawSigmaRad = 0.1;
constexpr double kCancelTolerance = 1e-14;
// Read with a rotation half the roll off, the world yaw would leave about (0.05 rad * 0.1 rad)^2.
constexpr double kStaleRotationFloor = 1e-6;

Eigen::Vector3d standingPosition()
{
  return {1.0, 2.0, 0.5};
}

Eigen::Quaterniond rolledAttitude(int substeps)
{
  const double roll = kRollRad * static_cast<double>(substeps) / kSubstepsPerScan;
  return Eigen::AngleAxisd(kHeadingRad, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(kPitchRad, Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());
}

EndpointSummary rolledEndpoint(int substeps)
{
  EndpointSummary ep;
  ep.stamp = stampAt(kStartNs + static_cast<std::int64_t>(substeps) * kSubstepNs);
  ep.pOdomBase = standingPosition();
  ep.qOdomBase = rolledAttitude(substeps);
  ep.construction = EndpointConstruction::kCommittedFeScan;
  return ep;
}

/// The scan's prediction steps: each carries the attitude error into the next body frame and adds nothing.
ScanImuCompound rollingScan()
{
  ScanImuCompound scan;
  scan.tStartNs = kStartNs;
  scan.substeps.resize(kSubstepsPerScan);
  for (int i = 1; i <= kSubstepsPerScan; ++i) {
    const EndpointSummary end = rolledEndpoint(i);
    ImuSubstepRecord & sub = scan.substeps[static_cast<std::size_t>(i - 1)];
    sub.dtNs = kSubstepNs;
    sub.phiStep = Eigen::MatrixXd::Identity(kStateDim, kStateDim);
    sub.phiStep.block<kRotationDim, kRotationDim>(kPositionDim, kPositionDim) =
      (rolledAttitude(i).conjugate() * rolledAttitude(i - 1)).toRotationMatrix();
    sub.qStep = Eigen::MatrixXd::Zero(kStateDim, kStateDim);
    sub.bThetaStep.setZero(kStateDim, 0);
    sub.pEndOdom = end.pOdomBase;
    sub.qEndOdom = end.qOdomBase;
    sub.timeJacobianEndOdom = end.timeJacobianOdom;
  }
  return scan;
}

/// The largest covariance element among the relative poses between the scan's start, its middle and its
/// end, when all the filter is unsure of is one turn of the world about its vertical axis. That turn moves
/// every pose alike, so nothing of it is left in a relative pose.
void worldYawLeftInRelatives(bool bodyFrameAttitudeError, double & largest)
{
  constexpr int kMidScan = kSubstepsPerScan / 2;
  CompanionConfig cfg;
  cfg.mapInsertionMode = MapInsertionPoseMode::kMainFilterPose;
  cfg.bodyFrameAttitudeError = bodyFrameAttitudeError;
  Eigen::VectorXd worldYaw = Eigen::VectorXd::Zero(kStateDim);
  worldYaw.head<kPositionDim>() = Eigen::Vector3d::UnitZ().cross(standingPosition());
  worldYaw.segment<kRotationDim>(kPositionDim) = rolledAttitude(0).conjugate() * Eigen::Vector3d::UnitZ();
  const Eigen::MatrixXd initP = kWorldYawSigmaRad * kWorldYawSigmaRad * worldYaw * worldYaw.transpose();
  Eigen::MatrixXd fBase = Eigen::MatrixXd::Zero(kPoseTangentDim, kStateDim);
  fBase.block<kPositionDim, kPositionDim>(0, 0).setIdentity();
  fBase.block<kRotationDim, kRotationDim>(kPositionDim, kPositionDim) = rolledAttitude(0).toRotationMatrix();

  FixedMapSkfCompanion companion;
  ASSERT_TRUE(companion.initialize(
    cfg, initP, Eigen::MatrixXd::Zero(kStateDim, 0), rolledEndpoint(0), fBase, SharedNoiseCase::noTheta()));
  const ConsumerId consumer = makeId(1, 1);
  const ClockStamp middle = rolledEndpoint(kMidScan).stamp;
  const ClockStamp end = rolledEndpoint(kSubstepsPerScan).stamp;
  const PinOutcome atStart =
    companion.pinBase(consumer, ConsumerRole::kGraphBackend, rolledEndpoint(0).stamp, makeId(2, 1));
  ASSERT_EQ(atStart.error, PinError::kNone);
  recordAhead(companion, rollingScan());
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  const PinOutcome atMiddle = companion.pinBase(consumer, ConsumerRole::kGraphBackend, middle, makeId(2, 2));
  ASSERT_EQ(atMiddle.error, PinError::kNone);

  const std::vector<RelativeEvidenceV2> relatives = {
    companion.queryRelativeToStamp(atStart.receipt.pinHandleId, middle),
    companion.queryRelativeToStamp(atStart.receipt.pinHandleId, end),
    companion.queryRelativeBetweenPins(atStart.receipt.pinHandleId, atMiddle.receipt.pinHandleId),
    companion.queryRelativeToStamp(atMiddle.receipt.pinHandleId, end),
  };
  largest = 0.0;
  for (const RelativeEvidenceV2 & relative : relatives) {
    ASSERT_EQ(relative.availability, Availability::kAvailable);
    largest = std::max(largest, relative.sigmaStoch.cwiseAbs().maxCoeff());
  }
}

// The filter's attitude error is in the body frame, and the body's rotation at a state turns it into the
// odometry frame. A state reconstructed inside a scan takes the rotation reconstructed for it.
TEST(BodyFrameAttitudeTest, AWorldYawCancelsBetweenTheStatesOfARollingBody)
{
  double left = 0.0;
  worldYawLeftInRelatives(true, left);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_LT(left, kCancelTolerance);

  // With the rotation of the scan before it instead, the same states would seem turned against each other.
  double stale = 0.0;
  worldYawLeftInRelatives(false, stale);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_GT(stale, kStaleRotationFloor);
}

TEST(PastPinHorizonTest, StampOutsideTheRingOrTheEpochIsRefused)
{
  Drive drive(MapInsertionPoseMode::kMainFilterPose);
  ASSERT_TRUE(drive.initialized());
  const int scans = static_cast<int>(kCheckpointRingCapacity) + 4;
  drive.advanceTo(scans);
  ASSERT_FALSE(HasFatalFailure());

  const ObservationId observation = makeId(3, 1);
  EXPECT_EQ(
    drive.companion.pinBase(drive.consumer, ConsumerRole::kGraphBackend, Drive::stamp(kStartNs), observation).error,
    PinError::kTargetBeforeCheckpointHorizon);
  const std::int64_t floorNs = drive.companion.pinHorizonFloorNs();
  EXPECT_GT(floorNs, kStartNs);
  EXPECT_EQ(
    drive.companion.pinBase(drive.consumer, ConsumerRole::kGraphBackend, Drive::stamp(floorNs), observation).error,
    PinError::kNone);

  // A recovery epoch drops the history: a stamp of the old epoch can no longer be pinned.
  EpochTransition lost;
  lost.kind = EpochTransitionKind::kEnterLost;
  ASSERT_TRUE(drive.companion.onEpochTransition(lost));
  EpochTransition recovered;
  recovered.kind = EpochTransitionKind::kCommitRecoveryEpochOnCurrentMap;
  ASSERT_TRUE(drive.companion.onEpochTransition(recovered));
  EXPECT_EQ(
    drive.companion
      .pinBase(drive.consumer, ConsumerRole::kGraphBackend, Drive::stamp(Drive::scanStampNs(scans - 1)), makeId(3, 2))
      .error,
    PinError::kTargetBeforeCheckpointHorizon);
  EXPECT_EQ(
    drive.companion
      .pinBase(drive.consumer, ConsumerRole::kGraphBackend, Drive::stamp(Drive::scanStampNs(scans)), makeId(3, 3))
      .error,
    PinError::kNone);
}

TEST(CompoundPredictTest, GapBeforeTheCompoundIsRefused)
{
  Drive drive(MapInsertionPoseMode::kMainFilterPose);
  ASSERT_TRUE(drive.initialized());
  ScanImuCompound gapped = drive.compound(1);
  gapped.tStartNs += kSubstepNs;
  const Eigen::MatrixXd before = drive.companion.storage().pLl();
  EXPECT_FALSE(drive.companion.predictImu(gapped));
  EXPECT_EQ(drive.companion.storage().pLl(), before);
  EXPECT_TRUE(drive.companion.predictImu(drive.compound(1)));
}

TEST(SingleInstanceRoleTest, NewConsumerTakesOverTheOldOnesBases)
{
  Drive drive(MapInsertionPoseMode::kMainFilterPose);
  ASSERT_TRUE(drive.initialized());
  drive.advanceTo(3);
  ASSERT_FALSE(HasFatalFailure());
  const ConsumerId restarted = makeId(1, 2);
  drive.pin("tracker a", Drive::scanStampNs(1), ConsumerRole::kYawTracker);
  drive.pin("tracker b", Drive::scanStampNs(2), ConsumerRole::kYawTracker);
  drive.pin("backend", Drive::scanStampNs(3), ConsumerRole::kGraphBackend);
  ASSERT_EQ(drive.companion.pinRegistry().activeTrackerPhysicalSlotCount(), 2U);

  EXPECT_EQ(drive.companion.reclaimSingleInstanceRoleSlots(ConsumerRole::kYawTracker, drive.consumer), 0U);
  EXPECT_EQ(drive.companion.reclaimSingleInstanceRoleSlots(ConsumerRole::kGraphBackend, restarted), 0U);
  EXPECT_EQ(drive.companion.reclaimSingleInstanceRoleSlots(ConsumerRole::kYawTracker, ConsumerId{}), 0U);
  EXPECT_EQ(drive.companion.pinRegistry().activeHandleCount(), 3U);

  EXPECT_EQ(drive.companion.reclaimSingleInstanceRoleSlots(ConsumerRole::kYawTracker, restarted), 2U);
  EXPECT_EQ(drive.companion.pinRegistry().activeTrackerPhysicalSlotCount(), 0U);
  EXPECT_EQ(drive.companion.pinRegistry().activeHandleCount(), 1U);
  EXPECT_EQ(drive.companion.releaseBase(drive.consumer, drive.handles.at("tracker a")),
            ReleaseStatus::kAlreadyReleased);
  EXPECT_EQ(drive.companion.queryRelativeToCurrent(drive.handles.at("backend")).availability, Availability::kAvailable);
}

TEST(UnwitnessedSourcesTest, RelativeIsUnknownUnlessBothEndsAreOneClone)
{
  Drive drive(MapInsertionPoseMode::kMainFilterPose, false);
  ASSERT_TRUE(drive.initialized());
  drive.advanceTo(2);
  ASSERT_FALSE(HasFatalFailure());
  const std::uint64_t base = drive.pin("base", Drive::scanStampNs(2));
  EXPECT_EQ(drive.companion.queryRelativeToCurrent(base).stochasticRelationship, SourceRelationship::kKnown);
  drive.advanceTo(3);
  const RelativeEvidenceV2 moved = drive.companion.queryRelativeToCurrent(base);
  EXPECT_EQ(moved.availability, Availability::kAvailable);
  EXPECT_EQ(moved.stochasticRelationship, SourceRelationship::kUnknown);
  EXPECT_EQ(moved.stochasticBound.kind, BoundKind::kUnknown);
}

// A frame that hits k keyframes reads them through T, their transforms to its whitened statistic held side by
// side: the covariance of the live state with eta = T kappa is P_L,kf T^T and that of eta is T P_kf T^T. The
// update takes them keyframe by keyframe, a pair read once from the blocks on and above the diagonal and entered
// with its transpose; as matrix products over the whole blocks they are the same sums added in another order. A
// sum of n products of f factors, added in any order, lies within gamma_m = m u / (1 - m u) of the exact one
// relative to the sum of its terms' magnitudes, with m = n + f - 2 and u the unit roundoff (Higham, Accuracy and
// Stability of Numerical Algorithms, 2nd ed., 3.1 and 4.2): the two are each that close to the exact one.
TEST(CollectiveAnchorTest, KeyframesTakenOneByOneGiveTheProductsOfTheirBlocksSideBySide)
{
  using Live = Eigen::Matrix<double, kLiveUpdateDim, kLiveUpdateDim>;
  constexpr double kUnitRoundoff = 0.5 * std::numeric_limits<double>::epsilon();
  constexpr double kInformationRoot = 30.0;  // 1/m: rows of some 3 cm each
  const auto gamma = [](double m) {
    return m * kUnitRoundoff / (1.0 - m * kUnitRoundoff);
  };
  std::mt19937_64 rng(kSeed);
  const Live live = kInitialVariance * Live::Identity() + randomPsd(rng, kLiveUpdateDim, kInitialCorrelationScale);
  // One workspace through frames that hit more keyframes than the one before and fewer.
  lio_slam_core::CollectiveSkfUpdate<kPoseTangentDim, kLiveUpdateDim> update;
  for (const int hits : {2, 100, 1, 50}) {
    SCOPED_TRACE(hits);
    const int cols = kPoseTangentDim * hits;
    const Eigen::MatrixXd spread = randomPsd(rng, cols, kInitialVariance);
    const Eigen::MatrixXd anchor = 0.5 * (spread + spread.transpose());  // symmetric entry for entry
    lio_slam_core::HitKeyframePrior prior;
    prior.liveAnchor = randomMatrix(rng, kLiveUpdateDim, cols, kInitialVariance);
    // The update is handed the blocks on and above the diagonal alone.
    prior.anchor = Eigen::MatrixXd::Constant(cols, cols, std::numeric_limits<double>::quiet_NaN());
    lio_slam_core::SaturatedLidarNormalEquations<kPoseTangentDim> eq;
    eq.G = randomPsd(rng, kPoseTangentDim, kInformationRoot);
    eq.b = randomMatrix(rng, kPoseTangentDim, 1, kInformationRoot);
    for (int r = 0; r < hits; ++r) {
      const int from = kPoseTangentDim * r;
      prior.anchor.block(from, from, kPoseTangentDim, cols - from) =
        anchor.block(from, from, kPoseTangentDim, cols - from);
      prior.gamma.push_back(Matrix6d::Identity() +
                            randomMatrix(rng, kPoseTangentDim, kPoseTangentDim, kAnchorSpacingM));
      eq.hit_slots.push_back(static_cast<std::uint16_t>(r));
      eq.slot_G.push_back(randomMatrix(rng, kPoseTangentDim, kPoseTangentDim, kInformationRoot));
    }
    const Live transport = Live::Identity() + randomMatrix(rng, kLiveUpdateDim, kLiveUpdateDim, kTransitionScale);

    lio_slam_core::solveCollectiveGain(live, prior, eq, transport, nullptr, update);

    const Eigen::MatrixXd transform = update.anchor.transform.leftCols(cols);
    const Eigen::MatrixXd liveEta = transport * (prior.liveAnchor * transform.transpose());
    const Eigen::MatrixXd etaEta = transform * anchor * transform.transpose();
    // An entry of eta's covariance sums cols^2 products of three factors and is halved with its transpose; one
    // of its covariance with the live state sums kLiveUpdateDim * cols products of three.
    const Eigen::MatrixXd magnitude = transform.cwiseAbs();
    const Eigen::MatrixXd etaTerms = magnitude * anchor.cwiseAbs() * magnitude.transpose();
    const Eigen::MatrixXd liveTerms = transport.cwiseAbs() * prior.liveAnchor.cwiseAbs() * magnitude.transpose();
    const double etaRounding = 2.0 * gamma(cols * cols + 2);
    const double liveRounding = 2.0 * gamma(kLiveUpdateDim * cols + 1);
    EXPECT_TRUE(((update.etaEta - etaEta).cwiseAbs().array() <= etaRounding * etaTerms.array()).all())
      << (update.etaEta - etaEta).cwiseAbs().maxCoeff();
    EXPECT_TRUE(((update.liveEta - liveEta).cwiseAbs().array() <= liveRounding * liveTerms.array()).all())
      << (update.liveEta - liveEta).cwiseAbs().maxCoeff();
    EXPECT_TRUE((update.etaEta.array() == update.etaEta.transpose().array()).all());
    EXPECT_TRUE(update.gain.allFinite());
  }
}

// A calibration the update considers (HitKeyframePrior::thetaCov) moves the frame's rows through the live pose's
// sensitivity to it and the frame's own, and the hit keyframes' map through theirs. Written out over the joint error
// of the live state, the keyframes and the calibration, the rows' covariance with the live state and their own give
// the gain V S^-1 the update takes, whatever the transport since the prior was read. A keyframe the frame sees from
// where it was written, with the frame's own sensitivity, cancels the calibration's share; a frame that hits no
// keyframe keeps all of it.
TEST(CollectiveAnchorTest, ConfiguredCalibrationWithoutACompanionLoanKeepsExternalMapGain)
{
  lio_slam_core::HitKeyframePrior prior;
  prior.thetaCov = Eigen::MatrixXd::Identity(13, 13);
  prior.poseTheta = Eigen::MatrixXd::Zero(6, 13);
  prior.poseTheta(0, 0) = 1;
  lio_slam_core::LidarDeskewUpdate scan;
  Eigen::Matrix<double, 23, 13> history = Eigen::Matrix<double, 23, 13>::Zero();
  scan.live_calibration = &history;
  prior.deskew = &scan;
  ASSERT_TRUE(prior.useUnborrowedCalibration(true));
  lio_slam_core::SaturatedLidarNormalEquations<6> eq;
  eq.G(0, 0) = 1;
  using Cov = Eigen::Matrix<double, 23, 23>;
  const Cov p = Cov::Identity();
  lio_slam_core::CollectiveSkfUpdate<6, 23> update;
  lio_slam_core::solveCollectiveGain(p, prior, eq, p, nullptr, update);
  EXPECT_DOUBLE_EQ(update.kActive(0, 0), 1.0 / 3);
  EXPECT_FALSE(prior.useUnborrowedCalibration(false));
  EXPECT_TRUE(scan.calibration_unavailable);
  scan.live_calibration = nullptr;
  EXPECT_FALSE(prior.useUnborrowedCalibration(true));
}

TEST(CollectiveAnchorTest, ZeroSensitivityFastPathHasZeroUlpDriftAndOpticalLeverPreventsCollapse)
{
  using Cov = Eigen::Matrix<double, 23, 23>;
  std::mt19937_64 rng(kSeed + 17U);
  const Cov p = kInitialVariance * Cov::Identity() + randomPsd(rng, 23, kInitialCorrelationScale);
  const Cov transport = Cov::Identity() + randomMatrix(rng, 23, 23, kTransitionScale);
  lio_slam_core::SaturatedLidarNormalEquations<6> eq;
  eq.G = randomPsd(rng, 6, 25.0);
  eq.b = randomMatrix(rng, 6, 1, 25.0);

  lio_slam_core::HitKeyframePrior emptyPrior;
  lio_slam_core::CollectiveSkfUpdate<6, 23> emptyUpdate;
  lio_slam_core::solveCollectiveGain(p, emptyPrior, eq, transport, nullptr, emptyUpdate);

  // Route A without a lidar ledger and before any wheel update: thetaCov has I_6 on columns 7..12 while all
  // sensitivities are strictly zero. considerCalibration() must short-circuit and leave zero ULP drift.
  lio_slam_core::HitKeyframePrior zeroSensPrior;
  zeroSensPrior.thetaCov = Eigen::MatrixXd::Zero(13, 13);
  zeroSensPrior.thetaCov.diagonal().tail<6>().setOnes();
  zeroSensPrior.liveTheta = Eigen::MatrixXd::Zero(23, 13);
  zeroSensPrior.poseTheta = Eigen::MatrixXd::Zero(6, 13);
  lio_slam_core::CollectiveSkfUpdate<6, 23> zeroSensUpdate;
  const auto statistic = lio_slam_core::whitenLidarStatistic(eq);
  EXPECT_FALSE(lio_slam_core::considerCalibration(statistic, zeroSensPrior, transport, zeroSensUpdate));
  EXPECT_EQ(zeroSensUpdate.deltaTheta.rows(), 6);
  EXPECT_EQ(zeroSensUpdate.deltaTheta.cols(), 13);
  EXPECT_TRUE(zeroSensUpdate.deltaTheta.isZero(0.0));
  lio_slam_core::solveCollectiveGain(p, zeroSensPrior, eq, transport, nullptr, zeroSensUpdate);
  EXPECT_EQ(std::memcmp(emptyUpdate.gain.data(), zeroSensUpdate.gain.data(), sizeof(double) * emptyUpdate.gain.size()),
            0);

  // Carbon §3.2: a point at q_I(0) = (0.4, 0, 0) m on a ground plane n = (0, 0, 1) scanned at t = 0 during a
  // 0.2 s scan at v = 2 m/s lands at the scan-end body origin p'_I = 0, collapsing h.segment<3>(3) to zero.
  lio_slam_core::ClusterWoodburySolver<6> solver(4, 2, 1);
  lio_slam_core::ClusterPlaneUncertainty plane;
  plane.normal = Eigen::Vector3d::UnitZ();
  plane.e1 = Eigen::Vector3d::UnitX();
  plane.e2 = Eigen::Vector3d::UnitY();
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes{plane};
  lio_slam_core::ClusterLidarRow<6> row;
  row.h.head<3>() = Eigen::Vector3d::UnitZ();
  row.h.tail<3>().setZero();
  row.diagonalVariance = 1.0;
  row.cluster = 0;
  row.time = 0.0;
  std::vector<lio_slam_core::ClusterLidarRow<6>> rows{row};
  solver.solve(rows, planes);
  const auto collapsed = solver.deskewScore(rows, 0.2, 1.5, 0.0);
  EXPECT_DOUBLE_EQ(collapsed.noise.norm(), 0.0);

  rows[0].opticalLever = Eigen::Vector3d(0.4, 0.0, 0.0).cross(Eigen::Vector3d::UnitZ());
  solver.solve(rows, planes);
  const auto restored = solver.deskewScore(rows, 0.2, 1.5, 0.0);
  // Single row weight w = h / 1.0 = e_2; Gram integral over [0, 0.2] is dt * gyro_psd * |opticalLever|^2 * e_2 e_2^T.
  EXPECT_NEAR(restored.noise(2, 2), 0.2 * 1.5 * 0.16, 1e-15);
}

// The same shape and the same bits in every entry.
template<typename Derived>
bool sameBits(const Eigen::PlainObjectBase<Derived> & a, const Eigen::PlainObjectBase<Derived> & b)
{
  return a.rows() == b.rows() && a.cols() == b.cols() &&
         (a.size() == 0 ||
          std::memcmp(a.data(), b.data(), sizeof(typename Derived::Scalar) * static_cast<std::size_t>(a.size())) == 0);
}

// The deskew score with the rows' indices sorted in place, starting from the cluster order a solve leaves them in.
template<int Dim>
lio_slam_core::DeskewScore<Dim> indexSortedDeskewScore(const std::vector<lio_slam_core::ClusterLidarRow<Dim>> & rows,
                                                       const std::vector<Eigen::Matrix<double, Dim, 1>> & weights,
                                                       double duration,
                                                       double gyro_psd,
                                                       double accel_psd,
                                                       double tail_start)
{
  using Response = Eigen::Matrix<double, Dim, 3>;
  std::vector<std::size_t> order(rows.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(
    order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return rows[a].cluster < rows[b].cluster; });
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return rows[a].time != rows[b].time ? rows[a].time < rows[b].time : a < b;
  });
  lio_slam_core::DeskewScore<Dim> out;
  Response gyro = Response::Zero(), normals = Response::Zero(), acceleration = Response::Zero();
  double elapsed = 0.0;
  const auto integrate = [&](double time) {
    const double dt = time - elapsed;
    if (dt > 0.0) {
      const Response midpoint = acceleration + 0.5 * dt * normals;
      typename lio_slam_core::DeskewScore<Dim>::Square gram = (dt * gyro_psd) * gyro * gyro.transpose();
      gram.noalias() += (dt * accel_psd) * midpoint * midpoint.transpose();
      gram.noalias() += (dt * dt * dt * accel_psd / 12.0) * normals * normals.transpose();
      out.noise += gram;
      if (elapsed >= tail_start)
        out.tail_noise += gram;
      acceleration.noalias() += dt * normals;
      elapsed = time;
    }
  };
  for (const std::size_t i : order) {
    const auto time = std::clamp(rows[i].time, 0.0, duration);
    if (elapsed < tail_start && tail_start < time)
      integrate(tail_start);
    integrate(time);
    const Eigen::Vector3d gyroLever =
      rows[i].opticalLever.has_value() ? *rows[i].opticalLever : Eigen::Vector3d(rows[i].h.template segment<3>(3));
    gyro.noalias() += weights[i] * gyroLever.transpose();
    normals.noalias() += weights[i] * rows[i].h.template head<3>().transpose();
  }
  if (elapsed < tail_start && tail_start < duration)
    integrate(tail_start);
  integrate(duration);
  out.velocity = -acceleration;
  return out;
}

template<int Dim>
void expectTimeKeysReproduceTheIndexSort(std::mt19937_64 & rng)
{
  constexpr std::size_t kRows = 300;  // above the solver's threading threshold of 256
  constexpr double kDuration = 0.1, kGyroPsd = 1.7e-5, kAccelPsd = 3.1e-3, kGridS = 0.01;
  std::vector<std::size_t> clusters(kRows);
  std::iota(clusters.begin(), clusters.end(), std::size_t{0});
  std::shuffle(clusters.begin(), clusters.end(), rng);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_int_distribution<int> gridStep(0, 10);
  std::vector<lio_slam_core::ClusterLidarRow<Dim>> rows(kRows);
  std::vector<Eigen::Matrix<double, Dim, 1>> weights(kRows);
  for (std::size_t r = 0; r < kRows; ++r) {
    auto & row = rows[r];
    row.h = randomMatrix(rng, Dim, 1, 1.0);
    row.diagonalVariance = 0.5 + 3.5 * unit(rng);
    row.cluster = clusters[r];
    if (r % 3 == 0)
      row.opticalLever = Eigen::Vector3d(randomMatrix(rng, 3, 1, 1.0));
    const double draw = unit(rng);
    row.time = draw < 0.3   ? kGridS * gridStep(rng)                   // times shared by several rows
               : draw < 0.4 ? (r % 2 == 0 ? 0.0 : -0.0)                // both signed zeros
               : draw < 0.5 ? (r % 2 == 0 ? -0.02 : kDuration + 0.03)  // outside the scan
               : draw < 0.6 ? kDuration
                            : kDuration * unit(rng);
    // A row alone in its cluster, on a plane without uncertainty: column r of H^T R^-1 is h_r / R_rr.
    weights[r] = row.h / row.diagonalVariance;
  }
  const std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(kRows);
  lio_slam_core::ClusterWoodburySolver<Dim> solver(kRows, kRows);
  // The second pass sorts fewer keys than the first left behind.
  for (const std::size_t count : {kRows, kRows / 2}) {
    const std::vector<lio_slam_core::ClusterLidarRow<Dim>> used(rows.begin(), rows.begin() + count);
    solver.solve(used, planes);
    for (const double tail :
         {0.0437, kGridS * 5, 0.0, -1.0, kDuration + 1.0, std::numeric_limits<double>::infinity()}) {
      SCOPED_TRACE(::testing::Message() << "dim " << Dim << " rows " << count << " tail " << tail);
      const auto got = solver.deskewScore(used, kDuration, kGyroPsd, kAccelPsd, tail);
      const auto want = indexSortedDeskewScore<Dim>(used, weights, kDuration, kGyroPsd, kAccelPsd, tail);
      ASSERT_FALSE(want.noise.isZero(0.0));
      EXPECT_TRUE(sameBits(got.noise, want.noise));
      EXPECT_TRUE(sameBits(got.tail_noise, want.tail_noise));
      EXPECT_TRUE(sameBits(got.velocity, want.velocity));
    }
  }
}

// The deskew score integrates its rows in time order and rows of equal time in row order. For finite times that is
// one order, whatever the sort finds it with, so the score is the same to the bit: with equal times, both signed
// zeros, times outside the scan, and a tail that starts inside the scan, on a row, at its start, before it, after it
// or never.
TEST(DeskewScoreOrderTest, SortedTimeKeysGiveTheIndexSortsScoreToTheBit)
{
  std::mt19937_64 rng(kSeed + 29U);
  expectTimeKeysReproduceTheIndexSort<6>(rng);
  expectTimeKeysReproduceTheIndexSort<12>(rng);
}

template<int ActiveDim, int LiveDim>
void expectOneReductionServesEverySolve(std::mt19937_64 & rng, int hits, const Eigen::Matrix3d * keep)
{
  using Live = Eigen::Matrix<double, LiveDim, LiveDim>;
  using Update = lio_slam_core::CollectiveSkfUpdate<ActiveDim, LiveDim>;
  constexpr int kTheta = 13;
  constexpr double kInformationRoot = 30.0;
  constexpr double kPickedDeskewWeight = 0.37;
  const int cols = kPoseTangentDim * hits;
  lio_slam_core::SaturatedLidarNormalEquations<ActiveDim> eq;
  eq.G = randomPsd(rng, ActiveDim, kInformationRoot);
  eq.b = randomMatrix(rng, ActiveDim, 1, kInformationRoot);
  lio_slam_core::HitKeyframePrior prior;
  const Eigen::MatrixXd spread = randomPsd(rng, cols, kInitialVariance);
  prior.anchor = 0.5 * (spread + spread.transpose());
  prior.liveAnchor = randomMatrix(rng, LiveDim, cols, kInitialVariance);
  for (int r = 0; r < hits; ++r) {
    prior.gamma.push_back(Matrix6d::Identity() + randomMatrix(rng, kPoseTangentDim, kPoseTangentDim, kAnchorSpacingM));
    eq.hit_slots.push_back(static_cast<std::uint16_t>(r));
    eq.slot_G.push_back(randomMatrix(rng, ActiveDim, kPoseTangentDim, kInformationRoot));
  }
  prior.liveTheta = randomMatrix(rng, LiveDim, kTheta, kSensitivityScale);
  prior.poseTheta = randomMatrix(rng, kPoseTangentDim, kTheta, kSensitivityScale);
  prior.anchorTheta = randomMatrix(rng, cols, kTheta, kSensitivityScale);
  prior.gaugeLiveTheta = Eigen::MatrixXd::Zero(LiveDim, kTheta);
  prior.gaugePoseTheta = randomMatrix(rng, kPoseTangentDim, kTheta, kSensitivityScale);
  prior.gaugeAnchorTheta = randomMatrix(rng, cols, kTheta, kSensitivityScale);
  const Eigen::MatrixXd ledger = randomPsd(rng, kTheta, kSensitivityScale);
  lio_slam_core::LidarDeskewUpdate scan;
  scan.velocity = randomMatrix(rng, 12, 3, 1.0);
  scan.independent = randomPsd(rng, 12, 0.1);
  scan.shared = randomPsd(rng, 12, 0.1);
  scan.tail_shared = randomPsd(rng, 12, 0.1);
  prior.deskew = &scan;
  const Live transport = Live::Identity() + randomMatrix(rng, LiveDim, LiveDim, kTransitionScale);
  const Live picking = kInitialVariance * Live::Identity() + randomPsd(rng, LiveDim, kInitialCorrelationScale);
  const Live widened = picking + randomPsd(rng, LiveDim, kInitialCorrelationScale);
  const auto swapSensitivities = [&prior] {
    prior.liveTheta.swap(prior.gaugeLiveTheta);
    prior.poseTheta.swap(prior.gaugePoseTheta);
    prior.anchorTheta.swap(prior.gaugeAnchorTheta);
  };
  // The three solves of a filter iteration: the deskew weight picked under weight 0 with the measurement's ledger
  // zeroed, the gauge rows' with the tilt-only sensitivities and the filter's ledger, the Schmidt rows' with the whole.
  const auto solveStep = [&](int step, auto && solve) {
    scan.deskew_gamma = step == 0 ? 0.0 : kPickedDeskewWeight;
    prior.thetaCov = step == 0 ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(kTheta, kTheta)) : ledger;
    if (step == 1)
      swapSensitivities();
    solve(step == 0 ? picking : widened);
    if (step == 1)
      swapSensitivities();
  };
  Update blank;
  blank.gain.setZero();
  blank.kActive.setZero();
  blank.resetGain.setZero();
  blank.liveEta.setZero();
  blank.etaEta.setZero();
  blank.kh.setZero();
  blank.aTop18.setZero();
  blank.qKTop18.setZero();
  blank.thetaCross.setZero();
  blank.thetaInnovation.setZero();

  Update whole = blank;
  std::vector<Update> solves;
  for (int step = 0; step < 3; ++step) {
    solveStep(step,
              [&](const Live & pLl) { lio_slam_core::solveCollectiveGain(pLl, prior, eq, transport, keep, whole); });
    solves.push_back(whole);
  }
  Update split = blank;
  const auto statistic = lio_slam_core::reduceCollectiveAnchor(prior, eq, transport, split);
  const auto direct = lio_slam_core::whitenLidarStatistic(eq);
  EXPECT_TRUE(sameBits(statistic.modes, direct.modes));
  EXPECT_TRUE(sameBits(statistic.whiten, direct.whiten));
  EXPECT_TRUE(sameBits(statistic.z, direct.z));
  for (int step = 0; step < 3; ++step) {
    SCOPED_TRACE(step);
    solveStep(step, [&](const Live & pLl) {
      lio_slam_core::solveReducedCollectiveGain(pLl, prior, statistic, transport, keep, split);
    });
    const Update & want = solves[static_cast<std::size_t>(step)];
    ASSERT_TRUE(want.gain.allFinite());
    EXPECT_TRUE(sameBits(split.gain, want.gain));
    EXPECT_TRUE(sameBits(split.kh, want.kh));
    EXPECT_TRUE(sameBits(split.kActive, want.kActive));
    EXPECT_TRUE(sameBits(split.deltaTheta, want.deltaTheta));
    EXPECT_TRUE(sameBits(split.thetaCross, want.thetaCross));
    EXPECT_TRUE(sameBits(split.thetaInnovation, want.thetaInnovation));
    EXPECT_TRUE(sameBits(split.rowNoise, want.rowNoise));
    EXPECT_TRUE(sameBits(split.velocityRows, want.velocityRows));
    EXPECT_TRUE(sameBits(split.sharedNoise, want.sharedNoise));
    EXPECT_TRUE(sameBits(split.tailNoise, want.tailNoise));
    EXPECT_TRUE(sameBits(split.liveEta, want.liveEta));
    EXPECT_TRUE(sameBits(split.etaEta, want.etaEta));
    EXPECT_EQ(split.anchor.cols, want.anchor.cols);
    EXPECT_TRUE(sameBits(split.anchor.transform, want.anchor.transform));
  }
}

// A filter iteration solves the gain up to three times for one frame (solve_clustered_gain_impl): what changes between
// the solves, the deskew weight, the considered ledger and which sensitivities are swapped in, is nothing the anchor
// reduction reads. Reducing once and solving on that reduction gives each solve, and the whitened statistic the gauge
// rows and the contraction bound read, to the bit: with no keyframe hit, one and several, and both live dimensions.
TEST(CollectiveAnchorTest, OneReductionServesEverySolveOfAnIterationToTheBit)
{
  std::mt19937_64 rng(kSeed + 31U);
  const Eigen::Matrix3d keep = Eigen::Matrix3d::Identity() - 0.4 * Eigen::Matrix3d::Ones() / 3.0;
  for (const int hits : {0, 1, 4}) {
    for (const Eigen::Matrix3d * rotation : std::array<const Eigen::Matrix3d *, 2>{nullptr, &keep}) {
      SCOPED_TRACE(::testing::Message() << "hits " << hits << " rotation kept " << (rotation != nullptr));
      expectOneReductionServesEverySolve<6, 18>(rng, hits, rotation);
      expectOneReductionServesEverySolve<12, 18>(rng, hits, rotation);
      expectOneReductionServesEverySolve<6, 23>(rng, hits, rotation);
      expectOneReductionServesEverySolve<12, 23>(rng, hits, rotation);
    }
  }
}

TEST(CollectiveAnchorTest, RestartCarriesKnownLedgerAndLatchesUnknownHistory)
{
  fast_lio::CompanionAsyncWorker worker;
  CompanionConfig cfg;
  cfg.mapInsertionMode = MapInsertionPoseMode::kMainFilterPose;
  cfg.thetaLayout = thetaLayout(6);
  auto time = cfg.thetaLayout.front();
  time.kind = ThetaGroupKind::kHeadTimeOffset;
  time.colOffset = 6;
  time.colDim = 1;
  cfg.thetaLayout.push_back(time);
  cfg.thetaCols = 7;
  worker.configure(cfg, 1, [](const fast_lio::CompanionStatus &) {});
  for (int i = 0; i < 3; ++i) {
    auto feed = worker.acquireFeed(fast_lio::CompanionFeedKind::kScan);
    feed->forceRestart = true;
    feed->endpoint = endpointAt(kStartNs + i * kSubstepNs);
    feed->livePLl.setIdentity(kLiveUpdateDim, kLiveUpdateDim);
    feed->fBase.setZero(6, kLiveUpdateDim);
    feed->fBase.leftCols<6>().setIdentity();
    feed->calibrationUnknown = (i == 1);
    feed->resetJL.setZero(kLiveUpdateDim, 7);
    if (i != 1)
      feed->resetJL(0, 6) = 0.375;
    worker.submit(std::move(feed));
    auto lease = worker.acquireScanBorrow();
    if (i == 1) {
      EXPECT_EQ(lease.companion(), nullptr);
      continue;
    }
    ASSERT_NE(lease.companion(), nullptr);
    EXPECT_DOUBLE_EQ(lease.companion()->storage().jL()(0, 6), 0.375);
  }
}

TEST(CollectiveAnchorTest, AConsideredCalibrationEntersTheGainAsTheJointErrorItMoves)
{
  using Live = Eigen::Matrix<double, kLiveUpdateDim, kLiveUpdateDim>;
  using Update = lio_slam_core::CollectiveSkfUpdate<kPoseTangentDim, kLiveUpdateDim>;
  constexpr int kTheta = 7;
  constexpr int kHits = 3;
  constexpr int kCols = kPoseTangentDim * kHits;
  constexpr int kStochastic = kLiveUpdateDim + kCols;
  constexpr int kJoint = kStochastic + kTheta;
  constexpr double kInformationRoot = 30.0;  // 1/m: rows of some 3 cm each
  constexpr double kThetaSigma = 0.01;
  std::mt19937_64 rng(kSeed);
  const Eigen::MatrixXd stochastic = kInitialVariance * Eigen::MatrixXd::Identity(kStochastic, kStochastic) +
                                     randomPsd(rng, kStochastic, kInitialCorrelationScale);
  const Live transport = Live::Identity() + randomMatrix(rng, kLiveUpdateDim, kLiveUpdateDim, kTransitionScale);
  const Live live = transport * stochastic.topLeftCorner(kLiveUpdateDim, kLiveUpdateDim) * transport.transpose();
  lio_slam_core::HitKeyframePrior prior;
  prior.liveAnchor = stochastic.topRightCorner(kLiveUpdateDim, kCols);
  prior.anchor = stochastic.bottomRightCorner(kCols, kCols);
  prior.thetaCov = kThetaSigma * kThetaSigma * Eigen::MatrixXd::Identity(kTheta, kTheta);
  prior.liveTheta = randomMatrix(rng, kLiveUpdateDim, kTheta, 1.0);
  prior.poseTheta = randomMatrix(rng, kPoseTangentDim, kTheta, 1.0);
  prior.anchorTheta = randomMatrix(rng, kCols, kTheta, 1.0);
  lio_slam_core::SaturatedLidarNormalEquations<kPoseTangentDim> eq;
  eq.G = randomPsd(rng, kPoseTangentDim, kInformationRoot);
  eq.b = randomMatrix(rng, kPoseTangentDim, 1, kInformationRoot);
  for (int r = 0; r < kHits; ++r) {
    prior.gamma.push_back(Matrix6d::Identity() + randomMatrix(rng, kPoseTangentDim, kPoseTangentDim, kAnchorSpacingM));
    eq.hit_slots.push_back(static_cast<std::uint16_t>(r));
    eq.slot_G.push_back(randomMatrix(rng, kPoseTangentDim, kPoseTangentDim, kInformationRoot));
  }
  Update update;
  lio_slam_core::solveCollectiveGain(live, prior, eq, transport, nullptr, update);

  // The joint error y = (live state in the prior's tangent, keyframes, calibration), and what of it the update's live
  // state, the keyframes' map, the frame's observed pose and the frame's whitened rows are.
  Eigen::MatrixXd joint = Eigen::MatrixXd::Zero(kJoint, kJoint);
  joint.topLeftCorner(kStochastic, kStochastic) = stochastic;
  joint.bottomRightCorner(kTheta, kTheta) = prior.thetaCov;
  Eigen::MatrixXd liveOf = Eigen::MatrixXd::Zero(kLiveUpdateDim, kJoint);
  liveOf.leftCols(kLiveUpdateDim) = transport;
  liveOf.rightCols(kTheta) = transport * prior.liveTheta;
  Eigen::MatrixXd keyframesOf = Eigen::MatrixXd::Zero(kCols, kJoint);
  keyframesOf.middleCols(kLiveUpdateDim, kCols).setIdentity();
  keyframesOf.rightCols(kTheta) = prior.anchorTheta;
  Eigen::MatrixXd poseOf = liveOf.topRows(kPoseTangentDim);
  poseOf.rightCols(kTheta) += prior.poseTheta;
  const auto statistic = lio_slam_core::whitenLidarStatistic(eq);
  const Eigen::MatrixXd transform = update.anchor.transform.leftCols(kCols);
  const Eigen::MatrixXd rowsOf = statistic.modes * poseOf - transform * keyframesOf;
  const Eigen::MatrixXd v = liveOf * joint * rowsOf.transpose();
  const Eigen::MatrixXd s =
    Eigen::MatrixXd::Identity(kPoseTangentDim, kPoseTangentDim) + rowsOf * joint * rowsOf.transpose();
  const Eigen::MatrixXd gain = s.ldlt().solve(v.transpose()).transpose();
  lio_slam_core::HitKeyframePrior unconsidered = prior;
  unconsidered.thetaCov.resize(0, 0);
  Update plain;
  lio_slam_core::solveCollectiveGain(live, unconsidered, eq, transport, nullptr, plain);
  const double scale = gain.cwiseAbs().maxCoeff();
  ASSERT_GT((plain.gain - gain).cwiseAbs().maxCoeff(), 0.01 * scale);
  EXPECT_LT((update.gain - gain).cwiseAbs().maxCoeff(), 1e-10 * scale);

  const Live unmoved = Live::Identity();
  const Eigen::MatrixXd own = prior.liveTheta.topRows(kPoseTangentDim) + prior.poseTheta;
  const double share = (statistic.modes * own).cwiseAbs().maxCoeff();
  {
    lio_slam_core::HitKeyframePrior seen = prior;
    seen.gamma.assign(1, Matrix6d::Identity());
    seen.liveAnchor = Eigen::MatrixXd::Zero(kLiveUpdateDim, kPoseTangentDim);
    seen.anchor = kInitialVariance * Eigen::MatrixXd::Identity(kPoseTangentDim, kPoseTangentDim);
    seen.anchorTheta = own;
    lio_slam_core::SaturatedLidarNormalEquations<kPoseTangentDim> written = eq;
    written.hit_slots.assign(1, 0);
    written.slot_G.assign(1, eq.G);
    Update cancelled;
    lio_slam_core::solveCollectiveGain(live, seen, written, unmoved, nullptr, cancelled);
    // T = W G reaches C to the rounding of the eigenvectors, which grows with G's condition number.
    EXPECT_LT(cancelled.deltaTheta.cwiseAbs().maxCoeff(), 1e-10 * share);
    EXPECT_LT(cancelled.thetaInnovation.cwiseAbs().maxCoeff(), 1e-12 * share * share * prior.thetaCov.maxCoeff());
  }
  {
    lio_slam_core::HitKeyframePrior bare = prior;
    bare.gamma.clear();
    bare.liveAnchor = Eigen::MatrixXd::Zero(kLiveUpdateDim, 0);
    bare.anchor = Eigen::MatrixXd::Zero(0, 0);
    bare.anchorTheta = Eigen::MatrixXd::Zero(0, kTheta);
    lio_slam_core::SaturatedLidarNormalEquations<kPoseTangentDim> unhit = eq;
    unhit.hit_slots.clear();
    unhit.slot_G.clear();
    Update whole;
    lio_slam_core::solveCollectiveGain(live, bare, unhit, unmoved, nullptr, whole);
    EXPECT_LT((whole.deltaTheta - statistic.modes * own).cwiseAbs().maxCoeff(), 1e-12 * share);
  }
}

std::vector<ThetaColumnGroup> routeAThetaLayout13()
{
  Hash256 digest{};
  EXPECT_TRUE(parseHash256Hex("0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0", digest));
  std::vector<ThetaColumnGroup> layout = makeFixedExtrinsicThetaLayout(digest, false, SourceRelationship::kKnown);
  ThetaColumnGroup timeOffset;
  timeOffset.kind = ThetaGroupKind::kHeadTimeOffset;
  timeOffset.headIndex = 1;
  timeOffset.colOffset = 6;
  timeOffset.colDim = 1;
  timeOffset.calibrationRef = makeLedgerCalibrationRef(ThetaGroupKind::kHeadTimeOffset, digest);
  timeOffset.relationship = SourceRelationship::kKnown;
  layout.push_back(timeOffset);

  ThetaColumnGroup wheelRigid;
  wheelRigid.kind = ThetaGroupKind::kWheelRigidExtrinsic;
  wheelRigid.headIndex = 0;
  wheelRigid.colOffset = 7;
  wheelRigid.colDim = 6;
  wheelRigid.calibrationRef = makeUnitWheelCalibrationRef();
  wheelRigid.relationship = SourceRelationship::kKnown;
  layout.push_back(wheelRigid);
  return layout;
}

class RouteADrive13D
{
public:
  static constexpr std::uint16_t kThetaCols = 13;
  static constexpr int kLidarCols = 7;
  static constexpr int kWheelOffset = 7;
  static constexpr int kWheelCols = 6;

  RouteADrive13D()
  {
    CompanionConfig cfg;
    cfg.mapInsertionMode = MapInsertionPoseMode::kMainFilterPose;
    cfg.keyframeConfig.deltaPosThreshM = kAnchorSpacingM;
    cfg.thetaCols = kThetaCols;
    cfg.thetaLayout = routeAThetaLayout13();
    cfg.liveSourcesWitnessed = true;
    cfg.bodyFrameAttitudeError = true;
    fBase_ = Eigen::MatrixXd::Zero(kPoseTangentDim, kLiveDimStage2MainPose);
    fBase_.block<kPositionDim, kPositionDim>(0, 0).setIdentity();
    fBase_.block<kRotationDim, kRotationDim>(kPositionDim, kPositionDim) =
      endpointAt(kStartNs).qOdomBase.toRotationMatrix();
    std::mt19937_64 rng(kSeed + 901U);
    const Eigen::MatrixXd initP =
      kInitialVariance * Eigen::MatrixXd::Identity(kLiveDimStage2MainPose, kLiveDimStage2MainPose) +
      randomPsd(rng, kLiveDimStage2MainPose, kInitialCorrelationScale);
    const Eigen::MatrixXd initJ = randomMatrix(rng, kLiveDimStage2MainPose, kThetaCols, kSensitivityScale);
    initialized_ = companion.initialize(cfg, initP, initJ, endpointAt(kStartNs), fBase_, endpointTheta(kStartNs));
  }

  ScanImuCompound compound(int scan) const
  {
    std::mt19937_64 rng(kSeed + 5000U + static_cast<std::uint64_t>(scan) * kImuSeedStride);
    ScanImuCompound out;
    out.tStartNs = Drive::scanStampNs(scan - 1);
    out.substeps.resize(kSubstepsPerScan);
    std::int64_t endNs = out.tStartNs;
    for (ImuSubstepRecord & sub : out.substeps) {
      endNs += kSubstepNs;
      sub.dtNs = kSubstepNs;
      sub.phiStep = Eigen::MatrixXd::Identity(kLiveDimStage2MainPose, kLiveDimStage2MainPose) +
                    randomMatrix(rng, kLiveDimStage2MainPose, kLiveDimStage2MainPose, kTransitionScale);
      sub.qStep = randomPsd(rng, kLiveDimStage2MainPose, kProcessNoiseScale);
      sub.bThetaStep = LiveThetaMatrix::Zero(kLiveDimStage2MainPose, kThetaCols);
      const EndpointSummary end = endpointAt(endNs);
      sub.pEndOdom = end.pOdomBase;
      sub.qEndOdom = end.qOdomBase;
      sub.timeJacobianEndOdom = end.timeJacobianOdom;
    }
    return out;
  }

  void prerecordNextScan() { recordAhead(companion, compound(scan_ + 1)); }

  void advance()
  {
    ++scan_;
    std::mt19937_64 rng(kSeed + 9000U + static_cast<std::uint64_t>(scan_) * kScanSeedStride);
    ASSERT_TRUE(companion.predictImu(compound(scan_)));

    // Pre-LiDAR linear step (including a singular rank-2 scan-hole velocity clamp on kReleaseScan).
    if (scan_ % 3 == 2) {
      LiveStateMatrix preA = LiveStateMatrix::Identity(kLiveDimStage2MainPose, kLiveDimStage2MainPose);
      LiveStateMatrix preQ = LiveStateMatrix::Zero(kLiveDimStage2MainPose, kLiveDimStage2MainPose);
      if (scan_ == kReleaseScan) {
        const Eigen::Vector3d dir = Eigen::Vector3d(1.0, -0.5, 0.25).normalized();
        preA.block<3, 3>(6, 6) = 0.35 * (Eigen::Matrix3d::Identity() - dir * dir.transpose());
        preQ.block<3, 3>(6, 6) = 0.35 * 0.35 * (dir * dir.transpose()) + 1e-4 * Eigen::Matrix3d::Identity();
      } else {
        preA += randomMatrix(rng, kLiveDimStage2MainPose, kLiveDimStage2MainPose, kTransitionScale);
        preQ = randomPsd(rng, kLiveDimStage2MainPose, kProcessNoiseScale);
      }
      const LiveThetaMatrix preB = LiveThetaMatrix::Zero(kLiveDimStage2MainPose, kThetaCols);
      ASSERT_TRUE(companion.onLiveJosephStep(preA, preQ, preB));
    }

    // LiDAR clustered update: direct cThetaTop18 touches cols 0..6 only; cols 7..12 stay zero.
    LidarUpdateWitness lidar;
    lidar.aTop18 = kUpdateContraction * SkfPackedUpperStorage::Matrix18d::Identity() +
                   randomMatrix(rng, kLiveUpdateDim, kLiveUpdateDim, kUpdateScale);
    const auto hits = std::min<std::size_t>(anchors_.size(), kMaxHitsPerScan);
    lidar.hitSlots.assign(anchors_.begin(), anchors_.begin() + static_cast<std::ptrdiff_t>(hits));
    lidar.wTop18 = randomMatrix(rng, kLiveUpdateDim, static_cast<int>(hits) * kPoseTangentDim, kGainScale);
    lidar.cThetaTop18 = Eigen::MatrixXd::Zero(kLiveUpdateDim, kThetaCols);
    lidar.cThetaTop18.leftCols(kLidarCols) = randomMatrix(rng, kLiveUpdateDim, kLidarCols, kSensitivityScale);
    lidar.qKTop18 = randomPsd(rng, kLiveUpdateDim, kProcessNoiseScale);
    ASSERT_TRUE(companion.onLidarClusterUpdate(lidar));

    // Post-LiDAR wheel / gravity step: injects cols 7..12 only; cols 0..6 stay zero.
    LiveStateMatrix postA = LiveStateMatrix::Identity(kLiveDimStage2MainPose, kLiveDimStage2MainPose) +
                            randomMatrix(rng, kLiveDimStage2MainPose, kLiveDimStage2MainPose, kUpdateScale);
    LiveStateMatrix postQ = randomPsd(rng, kLiveDimStage2MainPose, kProcessNoiseScale);
    LiveThetaMatrix postB = LiveThetaMatrix::Zero(kLiveDimStage2MainPose, kThetaCols);
    postB.middleCols(kWheelOffset, kWheelCols) =
      randomMatrix(rng, kLiveDimStage2MainPose, kWheelCols, kSensitivityScale);
    ASSERT_TRUE(companion.onLiveJosephStep(postA, postQ, postB));

    const std::int64_t ns = Drive::scanStampNs(scan_);
    const EndpointSummary ep = endpointAt(ns);
    Row6xLiveMatrix fCommit = Row6xLiveMatrix::Zero(kPoseTangentDim, kLiveDimStage2MainPose);
    fCommit.block<kPositionDim, kPositionDim>(0, 0).setIdentity();
    fCommit.block<kRotationDim, kRotationDim>(kPositionDim, kPositionDim) = ep.qOdomBase.toRotationMatrix();
    ASSERT_TRUE(companion.onScanCommitted(ep, fCommit, endpointTheta(ns)));

    MapWriteWitness write;
    write.writeKey = WritePoseKey{static_cast<std::uint64_t>(scan_), 1, 0};
    write.scanTimeSec = static_cast<double>(ns) * kNsToSec;
    write.positionOdom = ep.pOdomBase;
    write.rotationOdom = ep.qOdomBase;
    write.fWriteClone = fCommit;
    write.lWriteTheta = Eigen::MatrixXd::Zero(kPoseTangentDim, kThetaCols);
    write.lWriteTheta.leftCols(kLidarCols) = randomMatrix(rng, kPoseTangentDim, kLidarCols, kSensitivityScale);
    write.lWriteTheta.col(6) = ep.timeJacobianOdom;
    const MapWriteResult result = companion.onMapWriteCommitted(write);
    ASSERT_NE(result.decision.action, AnchorAction::kCapacityExceeded);
    if (result.decision.action == AnchorAction::kCreateNewAnchor) {
      anchors_.push_back(static_cast<std::uint16_t>(result.decision.anchorSlot));
      ++anchorsCreated_;
    }
    if (anchorsCreated_ == 1) {
      firstAnchorWrites_.push_back(write.writeKey);
    }
    if (scan_ == kRetireScan && !anchors_.empty()) {
      ASSERT_EQ(companion.onWritePosesRetired(firstAnchorWrites_), 1U);
      anchors_.erase(anchors_.begin());
    }
  }

  void advanceTo(int target)
  {
    while (scan_ < target && !::testing::Test::HasFatalFailure()) {
      advance();
    }
  }

  std::uint64_t pin(const std::string & name, std::int64_t stampNs, ConsumerRole role = ConsumerRole::kGraphBackend)
  {
    const PinOutcome out = companion.pinBase(consumer, role, Drive::stamp(stampNs), makeId(4, nextObservation_++));
    EXPECT_EQ(out.error, PinError::kNone) << name;
    handles[name] = out.receipt.pinHandleId;
    stamps[name] = stampNs;
    return out.receipt.pinHandleId;
  }

  bool initialized() const { return initialized_; }

  FixedMapSkfCompanion companion;
  ConsumerId consumer = makeId(5, 1);
  std::map<std::string, std::uint64_t> handles;
  std::map<std::string, std::int64_t> stamps;

private:
  static JacobianThetaMatrix endpointTheta(std::int64_t ns)
  {
    JacobianThetaMatrix lBase = JacobianThetaMatrix::Zero(kPoseTangentDim, kThetaCols);
    lBase.col(6) = endpointAt(ns).timeJacobianOdom;
    return lBase;
  }

  bool initialized_ = false;
  int scan_ = 0;
  std::uint64_t nextObservation_ = 1;
  Eigen::MatrixXd fBase_;
  std::vector<std::uint16_t> anchors_;
  std::vector<WritePoseKey> firstAnchorWrites_;
  std::size_t anchorsCreated_ = 0;
};

TEST(PastPin13DTest, RouteAThirteenColumnLayoutWithPreAndPostStepsMatchesOnTimePin)
{
  RouteADrive13D onTime;
  RouteADrive13D late;
  ASSERT_TRUE(onTime.initialized());
  ASSERT_TRUE(late.initialized());
  const std::int64_t pinScanNs = Drive::scanStampNs(kPinScan);

  for (RouteADrive13D * drive : {&onTime, &late}) {
    drive->advanceTo(kEarlyPinScan);
    drive->pin("early", Drive::scanStampNs(kEarlyPinScan), ConsumerRole::kYawTracker);
    drive->advanceTo(kReleasedPinScan);
    drive->pin("released", Drive::scanStampNs(kReleasedPinScan));
    drive->advanceTo(kPinScan);
  }
  ASSERT_FALSE(HasFatalFailure());

  onTime.pin("at scan", pinScanNs);
  onTime.prerecordNextScan();
  onTime.pin("inside sub-step", pinScanNs + kInsideSubstepOffsetNs, ConsumerRole::kYawTracker);
  onTime.pin("on boundary", pinScanNs + kOnBoundaryOffsetNs);

  for (RouteADrive13D * drive : {&onTime, &late}) {
    drive->advanceTo(kReleaseScan);
    ASSERT_EQ(drive->companion.releaseBase(drive->consumer, drive->handles.at("released")), ReleaseStatus::kOk);
    drive->handles.erase("released");
    drive->stamps.erase("released");
    drive->advanceTo(kSecondPinScan);
  }
  onTime.pin("later scan", Drive::scanStampNs(kSecondPinScan));
  onTime.advanceTo(kLatePinScan);
  late.advanceTo(kLatePinScan);
  ASSERT_FALSE(HasFatalFailure());

  late.pin("later scan", Drive::scanStampNs(kSecondPinScan));
  late.pin("on boundary", pinScanNs + kOnBoundaryOffsetNs);
  late.pin("at scan", pinScanNs);
  late.pin("inside sub-step", pinScanNs + kInsideSubstepOffsetNs, ConsumerRole::kYawTracker);
  ASSERT_FALSE(HasFailure());

  const std::vector<std::int64_t> targets = {
    pinScanNs + kOnBoundaryOffsetNs + kSubstepNs,
    Drive::scanStampNs(kPinScan + 1),
    Drive::scanStampNs(kReleaseScan) + kInsideSubstepOffsetNs,
    Drive::scanStampNs(kRetireScan),
    Drive::scanStampNs(kLatePinScan),
  };

  for (const auto & [nameA, stampA] : onTime.stamps) {
    for (const auto & [nameB, stampB] : onTime.stamps) {
      if (stampA > stampB || nameA == nameB) {
        continue;
      }
      const RelativeEvidenceV2 evOnTime =
        onTime.companion.queryRelativeBetweenPins(onTime.handles.at(nameA), onTime.handles.at(nameB));
      const RelativeEvidenceV2 evLate =
        late.companion.queryRelativeBetweenPins(late.handles.at(nameA), late.handles.at(nameB));
      ASSERT_EQ(validateRelativeEvidenceV2(evOnTime), ValidateStatus::kOk);
      ASSERT_EQ(evOnTime.thetaCols, RouteADrive13D::kThetaCols);
      ASSERT_EQ(evOnTime.thetaLayout.size(), 3U);
      EXPECT_GT(evOnTime.jTheta.leftCols<7>().cwiseAbs().maxCoeff(), 0.0);
      EXPECT_GT(evOnTime.jTheta.rightCols<6>().cwiseAbs().maxCoeff(), 0.0);
      expectSameEvidence(evOnTime, evLate, nameA + " -> " + nameB);
    }
    for (const std::int64_t target : targets) {
      if (target <= stampA) {
        continue;
      }
      const RelativeEvidenceV2 evOnTime =
        onTime.companion.queryRelativeToStamp(onTime.handles.at(nameA), Drive::stamp(target));
      const RelativeEvidenceV2 evLate =
        late.companion.queryRelativeToStamp(late.handles.at(nameA), Drive::stamp(target));
      ASSERT_EQ(validateRelativeEvidenceV2(evOnTime), ValidateStatus::kOk);
      ASSERT_EQ(evOnTime.thetaCols, RouteADrive13D::kThetaCols);
      expectSameEvidence(evOnTime, evLate, nameA + " -> stamp " + std::to_string(target));
    }
  }
}

}  // namespace
