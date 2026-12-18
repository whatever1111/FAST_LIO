#include "frontend_export_witness.hpp"

#include <chrono>
#include <cstdlib>
#include <fast_lio_interfaces/fe_export_ros_server.hpp>
#include <fast_lio_interfaces/fe_export_v2/companion_async_worker.hpp>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "frontend_measurement.hpp"
#include "scan_time_policy.hpp"

namespace fast_lio
{
namespace
{
// A stepped replay reproduces its export bit for bit, the boot id included.
constexpr std::uint64_t kOfflineProducerBootId = 1;

// The domain a companion stamps in when the profile names none and it serves the scan update alone.
constexpr std::string_view kUnexportedClockDomain = "local";

void requireScanStamp(const PublishedFilterState & filter)
{
  if (filter.stampNs < 0 || filter.stampNs >= kScanEndExclusive)
    throw std::logic_error("export feed requires a valid committed scan stamp");
}

// Nonzero, and different for every process that is not a stepped replay.
std::uint64_t onlineProducerBootId()
{
  constexpr unsigned kHalfWidth = 32;
  const auto sinceEpoch = std::chrono::system_clock::now().time_since_epoch();
  const auto bootNs =
    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(sinceEpoch).count());
  const std::uint64_t id = (static_cast<std::uint64_t>(std::random_device{}()) << kHalfWidth) ^ bootNs;
  return id > kOfflineProducerBootId ? id : kOfflineProducerBootId + 1;
}

// A transition over the filter's error state as the companion takes it over its live state.
template<typename Derived>
fe::LiveStateMatrix liveTransition(const Eigen::MatrixBase<Derived> & filter)
{
  fe::LiveStateMatrix live = exportLiveBlock(filter);
  live(kExportUnusedLiveState, kExportUnusedLiveState) = 1.0;
  return live;
}
}  // namespace

bool offlineStepRequested()
{
  const char * value = std::getenv("FLIO_OFFLINE_STEP");
  return value != nullptr && std::string(value) != "0";
}

fe::CompanionConfig exportCompanionConfig(const ExportProducerSetup & setup, const fe::B2CappedConfig & keyframes)
{
  fe::CompanionConfig config;
  config.mapInsertionMode = fe::MapInsertionPoseMode::kMainFilterPose;
  config.keyframeConfig = keyframes;
  config.clockDomain = setup.clockDomain;
  config.liveSourcesWitnessed = !setup.extrinsicEstimated;
  config.bodyFrameAttitudeError = true;  // as exportPoseJacobian() reads the filter's attitude error
  fe::Hash256 digest{};
  if (setup.fixedExtrinsicLedger.present && !fe::parseHash256Hex(setup.fixedExtrinsicLedger.refTag, digest))
    throw std::invalid_argument("fe_calibration_ledger.ref_tag must be 64 hex digits");
  if (setup.extrinsicEstimated)
    return config;

  fe::ThetaColumnGroup extrinsic;
  extrinsic.kind = fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic;
  extrinsic.headIndex = kPrimaryHeadIndex;
  extrinsic.colOffset = 0;
  extrinsic.colDim = static_cast<std::uint16_t>(fe::kPoseTangentDim);
  extrinsic.calibrationRef = setup.fixedExtrinsicLedger.present
                               ? fe::makeLedgerCalibrationRef(fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic, digest)
                               : fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic);
  extrinsic.relationship = fe::SourceRelationship::kKnown;
  config.thetaLayout.push_back(extrinsic);

  // The scan's stamp, and every point's, moves with the head's time offset.
  fe::ThetaColumnGroup timeOffset;
  timeOffset.kind = fe::ThetaGroupKind::kHeadTimeOffset;
  timeOffset.headIndex = kPrimaryHeadIndex;
  timeOffset.colOffset = static_cast<std::uint16_t>(kTimeOffsetThetaCol);
  timeOffset.colDim = 1;
  timeOffset.calibrationRef = setup.fixedExtrinsicLedger.present
                                ? fe::makeLedgerCalibrationRef(fe::ThetaGroupKind::kHeadTimeOffset, digest)
                                : fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kHeadTimeOffset);
  timeOffset.relationship = fe::SourceRelationship::kKnown;
  config.thetaLayout.push_back(timeOffset);

  // The wheel odometer's standardized rigid extrinsic (lever arm, then mounting rotation), weighed by unit I_6.
  // Calibrated from leg kinematics independently of the LiDAR-to-IMU optical calibration ledger.
  fe::ThetaColumnGroup wheelRigid;
  wheelRigid.kind = fe::ThetaGroupKind::kWheelRigidExtrinsic;
  wheelRigid.headIndex = 0;
  wheelRigid.colOffset = static_cast<std::uint16_t>(kWheelRigidThetaOffset);
  wheelRigid.colDim = static_cast<std::uint16_t>(kWheelRigidThetaCols);
  wheelRigid.calibrationRef = fe::makeUnitWheelCalibrationRef();
  wheelRigid.relationship = fe::SourceRelationship::kProvenIndependent;
  config.thetaLayout.push_back(wheelRigid);

  config.thetaCols = static_cast<std::uint16_t>(kConsiderThetaCols);
  return config;
}

FrontendExportCompanionHost::FrontendExportCompanionHost() = default;
FrontendExportCompanionHost::~FrontendExportCompanionHost() = default;

void FrontendExportCompanionHost::startProducer(rclcpp::Node & node, const ExportProducerSetup & setup)
{
  fe::CompanionConfig config = exportCompanionConfig(setup, kfMgr_.config());
  fixedExtrinsicLedgerPresent_ = setup.fixedExtrinsicLedger.present && !setup.extrinsicEstimated;
  const std::uint64_t bootId = setup.offlineStep ? kOfflineProducerBootId : onlineProducerBootId();
  worker_ = std::make_unique<CompanionAsyncWorker>();
  if (setup.clockDomain.empty()) {
    // Nothing leaves the process, so the stamps only have to agree with each other.
    config.clockDomain = kUnexportedClockDomain;
    worker_->configure(config, bootId, {});
  } else {
    server_ = std::make_unique<fast_lio_interfaces::FeExportRosServer>(node, *worker_, config, bootId);
  }
  clockDomain_ = config.clockDomain;
  scanBorrow_ = std::make_unique<ScanBorrowLease>();
  if (!setup.pairwiseDiagnosticsFile.empty() &&
      !worker_->writePairwiseDiagnostics(setup.pairwiseDiagnosticsFile, setup.fixedExtrinsicLedger))
    std::cerr << "[KF-WITNESS] cannot write " << setup.pairwiseDiagnosticsFile << '\n';
  if (!setup.offlineStep)
    worker_->start();
}

void FrontendExportCompanionHost::beginScanUpdate(FrontendMeasurement & measurement,
                                                  const fe::ScanImuCompound & imuSteps,
                                                  bool preExact,
                                                  const PublishedCovarianceSteps::Covariance * preTrans,
                                                  const PublishedCovarianceSteps::Sensitivity * preTheta,
                                                  const PublishedCovarianceSteps::XiCross * preXi,
                                                  double preXiDecay)
{
  if (!worker_ || !worker_->config().liveSourcesWitnessed)
    return;
  *scanBorrow_ = worker_->acquireScanBorrow();
  const fe::FixedMapSkfCompanion * companion = scanBorrow_->companion();
  if (!preExact || companion == nullptr || imuSteps.substeps.empty() ||
      imuSteps.tStartNs != companion->liveStateStampNs())
    return;
  fe::LiveStateMatrix transition = imuSteps.substeps.front().phiStep;
  for (std::size_t step = 1; step < imuSteps.substeps.size(); ++step)
    transition = (imuSteps.substeps[step].phiStep * transition).eval();
  if (preTrans != nullptr)
    transition = (liveTransition(*preTrans) * transition).eval();
  std::int64_t totalDtNs = 0;
  for (const auto & sub : imuSteps.substeps) {
    if (sub.dtNs > 0)
      totalDtNs += sub.dtNs;
  }
  const double dtImuSec = 1e-9 * static_cast<double>(totalDtNs);
  const double scanXiDecay = fe::gaitBiasDecay(dtImuSec) * preXiDecay;
  const bool hasPreTheta = preTheta != nullptr;
  const bool hasPreXi = preXi != nullptr && !preXi->isZero(0.0);
  fe::LiveThetaMatrix preLiveTheta;
  fe::LiveXiMatrix preLiveXi;
  if (hasPreTheta)
    preLiveTheta = exportLiveTheta(*preTheta);
  if (hasPreXi)
    preLiveXi = exportLiveXi(*preXi);
  measurement.lendKeyframes(
    companion, transition, hasPreTheta ? &preLiveTheta : nullptr, scanXiDecay, hasPreXi ? &preLiveXi : nullptr);
}

void FrontendExportCompanionHost::endScanUpdate(FrontendMeasurement & measurement)
{
  measurement.lendKeyframes(nullptr, fe::LiveStateMatrix());
  if (scanBorrow_)
    scanBorrow_->release();
}

#ifdef FASTLIO_TEST_HOOKS
bool FrontendExportCompanionHost::inspectCompanion(const PublishedFilterState::Covariance & filter,
                                                   std::uint64_t & exportEpoch,
                                                   double & gap)
{
  if (!worker_)
    return false;
  const ScanBorrowLease lease = worker_->acquireScanBorrow();
  const fe::FixedMapSkfCompanion * companion = lease.companion();
  if (companion == nullptr)
    return false;
  exportEpoch = companion->queryEpochHealth().exportEpoch;
  gap = (companion->liveCovariance() - exportLiveBlock(filter)).cwiseAbs().maxCoeff();
  return true;
}
#endif

int FrontendExportCompanionHost::producerThetaCols() const
{
  return worker_ ? worker_->config().thetaCols : 0;
}

void FrontendExportCompanionHost::announceToProducer(CompanionFeedKind kind, bool incrementCoordinateEpoch)
{
  if (!worker_)
    return;
  auto feed = worker_->acquireFeed(kind);
  feed->incrementCoordinateEpoch = incrementCoordinateEpoch;
  worker_->submit(std::move(feed));
}

namespace
{
// The fixed calibration as a pose error of the published state seen from the attitude given.
CalibrationPoseMatrix publishedCalibrationAsPoseError(const Eigen::Quaterniond & rotationOdom,
                                                      const PublishedFilterState & filter)
{
  return filter.lidarThetaScale * calibrationAsPoseError(rotationOdom.toRotationMatrix(),
                                                         filter.lidarRotationImu.toRotationMatrix(),
                                                         filter.lidarPositionImu,
                                                         filter.velocityOdom,
                                                         filter.angularVelocityBody);
}
}  // namespace

// The filter's state a feed stands at: the endpoint a consumer is given, how the live state moves it, the
// covariance an epoch that starts here begins from, and the pose a map write of this state is booked at. With
// a fixed calibration in the parameter layout the write names its part in the map it leaves: the extrinsic's
// through the pose, the time offset's as it moves the endpoint itself.
void FrontendExportCompanionHost::fillState(CompanionFeed & feed,
                                            double stampSec,
                                            const Eigen::Vector3d & posOdom,
                                            const PublishedFilterState & filter) const
{
  const int thetaCols = worker_->config().thetaCols;
  feed.endpoint.stamp.clockDomain = clockDomain_;
  feed.endpoint.stamp.clockEpoch = worker_->config().clockEpoch;
  feed.endpoint.stamp.ns = filter.stampNs;
  if (thetaCols == kConsiderThetaCols) {
    feed.calibrationUnknown = filter.calibrationHistory == nullptr;
    if (filter.calibrationHistory != nullptr)
      feed.resetJL = exportLiveTheta(*filter.calibrationHistory);
  }
  feed.hasResetML = filter.gaitBiasCross != nullptr;
  if (feed.hasResetML) {
    feed.resetML = exportLiveXi(*filter.gaitBiasCross);
  }
  feed.lidarThetaScale = filter.lidarThetaScale;
  feed.wheelThetaScale = filter.wheelThetaScale;
  feed.xiScale = filter.xiScale;
  feed.liveResetAlreadyDoubled = filter.liveResetAlreadyDoubled;
  feed.endpoint.pOdomBase = posOdom;
  feed.endpoint.qOdomBase = filter.rotationOdom;
  feed.endpoint.timeJacobianOdom << filter.velocityOdom, filter.rotationOdom * filter.angularVelocityBody;
  feed.endpoint.construction = fe::EndpointConstruction::kCommittedFeScan;
  feed.fBase = exportPoseJacobian(filter.rotationOdom);
  feed.livePLl = exportLiveBlock(*filter.covariance);
  fe::MapWriteWitness & write = feed.write;
  write.scanTimeSec = stampSec;
  write.positionOdom = posOdom;
  write.rotationOdom = filter.rotationOdom;
  write.fWriteClone = feed.fBase;
  feed.prepareWriteTheta(thetaCols);
  if (thetaCols == kConsiderThetaCols && fixedExtrinsicLedgerPresent_) {
    write.lWriteTheta.leftCols<fe::kPoseTangentDim>() =
      feed.fBase.leftCols<fe::kPoseTangentDim>() *
      publishedCalibrationAsPoseError(filter.rotationOdom, filter).leftCols<fe::kPoseTangentDim>();
    write.lWriteTheta.col(kTimeOffsetThetaCol) = filter.lidarThetaScale * feed.endpoint.timeJacobianOdom;
  }
  write.useCompanionRelCovForRevisit = false;
}

// The filter's update of the scan and what preceded or followed it, over the companion's live state. The update's
// gain on the pose is also its gain on the equivalent pose errors of the extrinsic and of the time offset.
void FrontendExportCompanionHost::fillFilterSteps(CompanionFeed & feed,
                                                  const FrontendMeasurement & measurement,
                                                  const PublishedFilterState & filter) const
{
  const PublishedCovarianceSteps & steps = filter.steps;
  const int thetaCols = worker_->config().thetaCols;
  feed.hasPreStep = steps.preTransition != nullptr && steps.preNoise != nullptr && !feed.afterSeed;
  feed.preDecoupledLivePrior = feed.hasPreStep && steps.preDecoupledLive;
  if (feed.hasPreStep) {
    feed.preTransition = liveTransition(*steps.preTransition);
    feed.preNoise = exportLiveBlock(*steps.preNoise);
    if (thetaCols == kConsiderThetaCols && steps.preTheta != nullptr)
      feed.preTheta = exportLiveTheta(*steps.preTheta);
    else
      feed.preTheta.setZero(fe::kLiveDimStage2MainPose, thetaCols);
    feed.hasPreXi = steps.preXi != nullptr && !steps.preXi->isZero(0.0);
    if (feed.hasPreXi)
      feed.preXi = exportLiveXi(*steps.preXi);
    feed.preXiDecay = steps.preXiDecay;
  }
  feed.hasPostStep = steps.postTransition != nullptr && steps.postNoise != nullptr;
  feed.postDecoupledLivePrior = feed.hasPostStep && steps.postDecoupledLive;
  if (feed.hasPostStep) {
    feed.postTransition = liveTransition(*steps.postTransition);
    feed.postNoise = exportLiveBlock(*steps.postNoise);
    if (thetaCols == kConsiderThetaCols && steps.postTheta != nullptr)
      feed.postTheta = exportLiveTheta(*steps.postTheta);
    else
      feed.postTheta.setZero(fe::kLiveDimStage2MainPose, thetaCols);
    feed.hasPostXi = steps.postXi != nullptr && !steps.postXi->isZero(0.0);
    if (feed.hasPostXi)
      feed.postXi = exportLiveXi(*steps.postXi);
    feed.postXiDecay = steps.postXiDecay;
  }
  feed.hasLidarUpdate = steps.lidarUpdate != nullptr && !feed.afterSeed;
  if (!feed.hasLidarUpdate)
    return;
  const auto & update = *steps.lidarUpdate;
  fe::LidarUpdateWitness & witness = feed.lidarUpdate;
  witness.aTop18 = liveTransition(update.aTop18);
  witness.qKTop18 = exportLiveBlock(update.qKTop18);
  witness.decoupledLivePrior = update.decoupledLivePrior;
  witness.hitSlots = measurement.poseEquations()->hit_slots;
  feed.prepareWitnessGain(witness.hitSlots.size());
  feed.prepareWitnessTheta(thetaCols);
  for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row) {
    witness.wTop18.row(static_cast<Eigen::Index>(row)) =
      update.wTop18.row(kExportLiveFromFilter[row]).head(witness.wTop18.cols());
  }
  if (thetaCols == kConsiderThetaCols && fixedExtrinsicLedgerPresent_) {
    // The calibration's pose sensitivity the update's gain considered, where it considered one.
    const CalibrationPoseMatrix calibration =
      measurement.calibrationConsidered()
        ? measurement.calibrationPoseSensitivity()
        : publishedCalibrationAsPoseError(measurement.linearizationRotation(), filter);
    const Eigen::Matrix<double, kExportFilterDim, kLidarLedgerThetaCols> onCalibration = update.resetGain * calibration;
    witness.cThetaTop18.leftCols<kLidarLedgerThetaCols>() = exportLiveTheta(onCalibration);
  }
  witness.unanchoredRows = measurement.unanchoredRows();
  witness.degraded = filter.degraded;
}

// The scan as the companion follows it: the filter's steps to the endpoint, the endpoint, and the map write.
// The companion keeps its own anchors; a write the map cannot name is no anchor of its. A scan the map was
// seeded from stands on its seed feed: it has no gap of its own to restart for.
void FrontendExportCompanionHost::feedProducer(const FrontendMeasurement & measurement,
                                               const PublishedWitnessScan & scan,
                                               bool identifiedWrite)
{
  const PublishedFilterState & filter = scan.filter;
  if (!worker_ || filter.imuSteps == nullptr || filter.covariance == nullptr)
    return;
  requireScanStamp(filter);
  const bool witnessed = worker_->config().liveSourcesWitnessed;
  auto feed = worker_->acquireFeed(CompanionFeedKind::kScan);
  std::swap(feed->imu, *filter.imuSteps);
  fillState(*feed, scan.anchor.scanTimeSec, scan.anchor.positionOdom, filter);
  feed->lost = filter.lost;
  feed->degraded = filter.degraded;
  feed->priorMapActive = filter.priorMapActive;
  feed->afterSeed = witnessed && std::exchange(seededScan_, false) && seededScanSeq_ == scan.scanSeq;
  // When witnessed, IMU gap inflation is applied via applyLinearStep(I, Q_gap) and recorded inside preStep
  // (filter.steps.exact == true), so it must NOT trigger a disruptive forceRestart.
  feed->forceRestart = witnessed ? !filter.steps.exact : filter.gapInflated;
  if (witnessed && !feed->forceRestart)
    fillFilterSteps(*feed, measurement, filter);
  feed->unwitnessedSource = filter.unmodelledAnchor;
  feed->dtSec = scan.dtSec;
  feed->mapWrite = scan.mapWrite && identifiedWrite;
  fe::MapWriteWitness & write = feed->write;
  write.writeKey = {
    scan.scanSeq, scan.anchor.currentMapGeneration, static_cast<std::uint8_t>(MapPointOrigin::kScanIncremental)};
  write.parked = scan.anchor.parked;
  write.parkedDurationSec = scan.anchor.parkedDurationSec;
  write.onlinePointSigma3mM = scan.anchor.onlinePointSigma3mM;
  worker_->submit(std::move(feed));
}

void FrontendExportCompanionHost::configure(double filterSizeMapM)
{
  auto cfg = fe::B2CappedConfig::schemeBeta();
  if (filterSizeMapM > 0.0)
    cfg.mapVoxelSizeM = filterSizeMapM;
  if (!kfMgr_.configure(cfg, cfg.mMaxSpatialKeyframes))
    throw std::invalid_argument("invalid witness map resolution");
  const int capacity = cfg.mMaxSpatialKeyframes;
  freeSlots_.reserve(capacity);
  retiredCoreKeys_.reserve(capacity);
  retiredSlots_.reserve(capacity);
  frameBlocks_.hit.reserve(capacity);
  resetSlots();
}

void FrontendExportCompanionHost::resetSlots()
{
  freeSlots_.clear();
  for (int i = kfMgr_.totalSlotCapacity(); i > 0; --i)
    freeSlots_.push_back(static_cast<std::uint16_t>(i - 1));
  overflowLatched_ = false;
}

void FrontendExportCompanionHost::onMapReset(std::uint32_t newMapGen, bool incrementCoordEpoch)
{
  mapGeneration_ = newMapGen;
  mapGenInitialized_ = true;
  ++exportEpoch_;
  if (incrementCoordEpoch)
    ++coordinateEpoch_;
  kfMgr_.clear();
  resetSlots();
  announceToProducer(CompanionFeedKind::kMapReset, incrementCoordEpoch);
}

void FrontendExportCompanionHost::onSameMapRecoveryCommitted(std::uint64_t newCoordinateEpoch)
{
  const std::uint64_t oldEpoch = exportEpoch_++;
  const bool newCoordinates = newCoordinateEpoch != coordinateEpoch_;
  coordinateEpoch_ = newCoordinateEpoch;
  kfMgr_.breakFirstPassChain();
  kfMgr_.retagActiveAnchorsOnGeneration(mapGeneration_, oldEpoch, exportEpoch_);
  announceToProducer(CompanionFeedKind::kRecoveryCommitted, newCoordinates);
}

// The first generation seen is adopted, from a seed or from a published scan: a seed the map admitted no
// point of is never announced, and the scans after it still anchor their writes. Any later change is a
// rebuilt map, whatever the old one still held: its anchors and its overflow latch end with it.
void FrontendExportCompanionHost::followMapGeneration(std::uint32_t mapGen)
{
  if (!mapGenInitialized_) {
    mapGenInitialized_ = true;
    mapGeneration_ = mapGen;
  } else if (mapGen != mapGeneration_) {
    onMapReset(mapGen, false);
  }
}

int FrontendExportCompanionHost::createAnchor(const fe::AnchorScanContext & ctx)
{
  if (freeSlots_.empty()) {
    overflowLatched_ = true;
    return fe::kInvalidSlotIndex;
  }
  const auto slot = freeSlots_.back();
  if (!kfMgr_.registerCreatedAnchor(
        slot, ctx.scanTimeSec, ctx.positionOdom, ctx.rotationOdom, exportEpoch_, ctx.currentMapGeneration))
    return fe::kInvalidSlotIndex;
  freeSlots_.pop_back();
  return slot;
}

bool FrontendExportCompanionHost::onSeedCommitted(std::uint64_t scanSeq,
                                                  std::uint32_t mapGen,
                                                  double stampSec,
                                                  const Eigen::Vector3d & posOdom,
                                                  const Eigen::Quaterniond & rotOdom,
                                                  const PublishedFilterState * filter)
{
  if (!mapFrameSeq(scanSeq))
    return false;
  followMapGeneration(mapGen);
  const fe::WritePoseKey key{scanSeq, mapGen, static_cast<std::uint8_t>(MapPointOrigin::kScanSeed)};
  if (overflowLatched_ || kfMgr_.hasWritePoseBatch(key))
    return false;
  fe::AnchorScanContext ctx;
  ctx.currentMapGeneration = mapGen;
  ctx.scanTimeSec = stampSec;
  ctx.positionOdom = posOdom;
  ctx.rotationOdom = rotOdom;
  const int slot = createAnchor(ctx);
  if (slot >= 0)
    kfMgr_.onWritePoseBatchStaged(key, static_cast<std::uint16_t>(slot), fe::Matrix6d::Zero());
  if (!worker_ || !worker_->config().liveSourcesWitnessed || filter == nullptr || filter->covariance == nullptr)
    return false;
  requireScanStamp(*filter);
  auto feed = worker_->acquireFeed(CompanionFeedKind::kSeed);
  fillState(*feed, stampSec, posOdom, *filter);
  feed->lost = filter->lost;
  feed->priorMapActive = filter->priorMapActive;
  feed->write.writeKey = key;
  worker_->submit(std::move(feed));
  seededScanSeq_ = scanSeq;
  seededScan_ = true;
  return true;
}

void FrontendExportCompanionHost::onRetired(const std::vector<WritePoseKey> & retired)
{
  retiredCoreKeys_.clear();
  for (const auto & key : retired)
    retiredCoreKeys_.push_back({key.frame_seq, key.generation, static_cast<std::uint8_t>(key.origin)});
  kfMgr_.onWritePoseBatchesRetired(retiredCoreKeys_, retiredSlots_);
  freeSlots_.insert(freeSlots_.end(), retiredSlots_.begin(), retiredSlots_.end());
  if (worker_ && !retiredCoreKeys_.empty()) {
    auto feed = worker_->acquireFeed(CompanionFeedKind::kRetired);
    feed->retired = retiredCoreKeys_;
    worker_->submit(std::move(feed));
  }
}

void FrontendExportCompanionHost::registerWrite(fe::AnchorDecision & decision, const PublishedWitnessScan & scan)
{
  if (decision.action == fe::AnchorAction::kCreateNewAnchor)
    decision.anchorSlot = createAnchor(scan.anchor);
  if (decision.anchorSlot >= 0) {
    kfMgr_.onWritePoseBatchStaged(
      {scan.scanSeq, scan.anchor.currentMapGeneration, static_cast<std::uint8_t>(MapPointOrigin::kScanIncremental)},
      static_cast<std::uint16_t>(decision.anchorSlot),
      fe::Matrix6d::Zero());
  } else if (overflowLatched_) {
    decision.action = fe::AnchorAction::kCapacityExceeded;
  }
  kfMgr_.updateExitedBalls(scan.anchor.positionOdom);
}

void FrontendExportCompanionHost::afterPublished(const FrontendMeasurement & measurement,
                                                 PublishedWitnessScan scan,
                                                 bool debug)
{
  followMapGeneration(scan.anchor.currentMapGeneration);
  scan.anchor.currentExportEpoch = exportEpoch_;
  frameBlocks_.scanSeq = scan.scanSeq;
  frameBlocks_.exportEpoch = exportEpoch_;
  frameBlocks_.mapGeneration = scan.anchor.currentMapGeneration;
  // What collectCompanionLidarWitness() reports of a model without identities, and of nothing else.
  const bool enabled = measurement.identityStatus() == MapIdentityStatus::kOk;
  const bool writes = enabled && scan.mapWrite && !overflowLatched_ && mapFrameSeq(scan.scanSeq).has_value();
  std::optional<std::uint16_t> nearest;
  if (writes)
    nearest =
      kfMgr_.findNearestRevisitCandidate(scan.anchor.positionOdom, exportEpoch_, scan.anchor.currentMapGeneration);
  // Reducing the scan's rows by anchor costs more than everything else here, and only a revisit's gate decides
  // by the result: its scan is reduced now, before the anchors change, any other when frameBlocks() is read.
  unreduced_ = nearest ? nullptr : &measurement;
  if (unreduced_ == nullptr)
    measurement.collectCompanionLidarWitness(kfMgr_, frameBlocks_);
  fe::RevisitGateInput gate;
  fe::AnchorDecision decision;
  const int candidate = nearest ? static_cast<int>(*nearest) : fe::kInvalidSlotIndex;
  if (enabled && !scan.mapWrite) {
    kfMgr_.onNonWriteScan(scan.anchor.scanTimeSec, scan.dtSec, scan.anchor.positionOdom, scan.anchor.parked);
  } else if (writes) {
    if (nearest) {
      auto & geom = gate.candidateGeometry;
      geom.geometryValid = frameBlocks_.status == WitnessCollectStatus::kOk;
      geom.totalRefs = frameBlocks_.totalRefs;
      geom.activeHitAnchors = frameBlocks_.hit.size();
      const auto hit = std::lower_bound(frameBlocks_.hit.begin(),
                                        frameBlocks_.hit.end(),
                                        *nearest,
                                        [](const AnchorHitBlock & block, auto slot) { return block.slot < slot; });
      if (hit != frameBlocks_.hit.end() && hit->slot == *nearest) {
        geom.directRefs = hit->directRefs;
        geom.sumAbsResidualM = hit->sumAbsResidualM;
        geom.sumNormalOuter = hit->sumNormalOuter;
      }
    }
    gate.reanchorDegraded = scan.reanchorDegraded;
    gate.odomFlags = scan.odomFlags;
    gate.effectiveFeatureCount = static_cast<int>(measurement.committedEffectiveRows(scan.anchor.currentMapGeneration));
    gate.meanPlaneResidualM = scan.meanResidualM;
    decision = kfMgr_.selectAnchor(scan.anchor, &gate);
    const auto & eval = decision.revisitGate;
    const int rejected = decision.rejectedRevisitCandidateSlot;
    if (rejected >= 0 && eval.ageSec > kfMgr_.config().revisitAgeGateSec && eval.nonDegradedOk && eval.featureCountOk &&
        eval.residualOk && eval.oneHopShareOk &&
        kfMgr_.commitRevisitReuse(static_cast<std::uint16_t>(rejected),
                                  scan.anchor.scanTimeSec,
                                  exportEpoch_,
                                  scan.anchor.currentMapGeneration)) {
      decision.action = fe::AnchorAction::kReuseRevisit;
      decision.anchorSlot = rejected;
    }
    registerWrite(decision, scan);
  }
  feedProducer(measurement, scan, enabled && mapFrameSeq(scan.scanSeq).has_value());
  if (debug)
    logWitness(scan, decision, candidate, gate.candidateGeometry);
}

const FrameAnchorBlocks & FrontendExportCompanionHost::frameBlocks() const
{
  if (unreduced_ != nullptr)
    std::exchange(unreduced_, nullptr)->collectCompanionLidarWitness(kfMgr_, frameBlocks_);
  return frameBlocks_;
}

void FrontendExportCompanionHost::logWitness(const PublishedWitnessScan & scan,
                                             const fe::AnchorDecision & decision,
                                             int candidate,
                                             const fe::RevisitCandidateGeometry & geom) const
{
  const bool hasDecision = decision.anchorSlot >= 0 || decision.action == fe::AnchorAction::kCapacityExceeded;
  const int action = hasDecision ? static_cast<int>(decision.action) : 0;
  if (unreduced_ != nullptr) {
    // The scan's rows are not reduced by anchor and no gate read them: the line names what it has, and none of
    // the counts of an earlier scan's reduction.
    std::cerr << "[KF-WITNESS] scan_seq=" << scan.scanSeq << " epoch=" << exportEpoch_
              << " gen=" << frameBlocks_.mapGeneration << " map_write=" << scan.mapWrite
              << " kflive=" << kfMgr_.activeAnchorCount() << " cand_slot=" << candidate << " action=" << action
              << " overflow=" << overflowLatched_ << '\n';
    return;
  }
  const auto * rec = candidate >= 0 ? kfMgr_.anchorRecord(static_cast<std::uint16_t>(candidate)) : nullptr;
  const auto & eval = decision.revisitGate;
  std::cerr << "[KF-WITNESS] scan_seq=" << scan.scanSeq << " epoch=" << exportEpoch_
            << " gen=" << frameBlocks_.mapGeneration << " status=" << static_cast<int>(frameBlocks_.status)
            << " map_write=" << scan.mapWrite << " kflive=" << kfMgr_.activeAnchorCount()
            << " rread_wp=" << frameBlocks_.distinctWritePoses << " rread_kf=" << frameBlocks_.hit.size()
            << " cand_slot=" << candidate << " cand_seq=" << (rec ? rec->anchorSeq : 0) << " age_s=" << eval.ageSec
            << " H=" << geom.directRefs << " T=" << frameBlocks_.totalRefs << " K=" << frameBlocks_.hit.size()
            << " eta=" << eval.candidateShareEta << " sqrt_l2_m=" << eval.candidateNormalSqrtLambda2
            << " cand_res_mm=" << 1000.0 * eval.candidateMeanAbsResidualM
            << " gate1236=" << (eval.nonDegradedOk && eval.featureCountOk && eval.residualOk && eval.oneHopShareOk)
            << " gate4=na gate5=na action=" << action << " unmapped_refs=" << frameBlocks_.unmappedRefs
            << " overflow=" << overflowLatched_ << '\n';
}
}  // namespace fast_lio
