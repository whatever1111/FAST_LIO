#include "frontend_export_witness.hpp"

#include <chrono>
#include <cstdlib>
#include <fast_lio_interfaces/fe_export_ros_server.hpp>
#include <fast_lio_interfaces/fe_export_v2/companion_async_worker.hpp>
#include <iostream>
#include <random>
#include <stdexcept>

#include "frontend_measurement.hpp"

namespace fast_lio
{
namespace
{
// A stepped replay reproduces its export bit for bit, the boot id included.
constexpr std::uint64_t kOfflineProducerBootId = 1;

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
  config.liveSourcesWitnessed = false;
  config.bodyFrameAttitudeError = true;  // as exportPoseJacobian() reads the filter's attitude error
  if (!setup.fixedExtrinsicLedgerDigest.empty()) {
    fe::Hash256 digest{};
    if (!fe::parseHash256Hex(setup.fixedExtrinsicLedgerDigest, digest))
      throw std::invalid_argument("fe_calibration_ledger.ref_tag must be 64 hex digits");
    config.thetaLayout = fe::makeFixedExtrinsicThetaLayout(digest, false, fe::SourceRelationship::kUnknown);
    config.thetaCols = static_cast<std::uint16_t>(config.thetaLayout.size() * fe::kPoseTangentDim);
  }
  return config;
}

FrontendExportCompanionHost::FrontendExportCompanionHost() = default;
FrontendExportCompanionHost::~FrontendExportCompanionHost() = default;

void FrontendExportCompanionHost::startProducer(rclcpp::Node & node, const ExportProducerSetup & setup)
{
  const fe::CompanionConfig config = exportCompanionConfig(setup, kfMgr_.config());
  clockDomain_ = setup.clockDomain;
  worker_ = std::make_unique<CompanionAsyncWorker>();
  server_ = std::make_unique<fast_lio_interfaces::FeExportRosServer>(
    node, *worker_, config, setup.offlineStep ? kOfflineProducerBootId : onlineProducerBootId());
  if (!setup.offlineStep)
    worker_->start();
}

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

// The scan as the companion follows it: the filter's steps to the endpoint, the endpoint, and the map write.
// The companion keeps its own anchors; a write the map cannot name is no anchor of its.
void FrontendExportCompanionHost::feedProducer(const PublishedWitnessScan & scan, bool identifiedWrite)
{
  const PublishedFilterState & filter = scan.filter;
  if (!worker_ || filter.imuSteps == nullptr || filter.covariance == nullptr)
    return;
  auto feed = worker_->acquireFeed(CompanionFeedKind::kScan);
  std::swap(feed->imu, *filter.imuSteps);
  feed->endpoint.stamp.clockDomain = clockDomain_;
  feed->endpoint.stamp.clockEpoch = worker_->config().clockEpoch;
  feed->endpoint.stamp.ns = exportStampNs(scan.anchor.scanTimeSec);
  feed->endpoint.pOdomBase = scan.anchor.positionOdom;
  feed->endpoint.qOdomBase = filter.rotationOdom;
  feed->endpoint.timeJacobianOdom << filter.velocityOdom, filter.rotationOdom * filter.angularVelocityBody;
  feed->endpoint.construction = fe::EndpointConstruction::kCommittedFeScan;
  feed->fBase = exportPoseJacobian(filter.rotationOdom);
  feed->livePLl = exportLiveBlock(*filter.covariance);
  feed->lost = filter.lost;
  feed->degraded = filter.degraded;
  feed->priorMapActive = filter.priorMapActive;
  feed->forceRestart = filter.gapInflated;
  feed->dtSec = scan.dtSec;
  feed->mapWrite = scan.mapWrite && identifiedWrite;
  fe::MapWriteWitness & write = feed->write;
  write.writeKey = {
    scan.scanSeq, scan.anchor.currentMapGeneration, static_cast<std::uint8_t>(MapPointOrigin::kScanIncremental)};
  write.scanTimeSec = scan.anchor.scanTimeSec;
  write.positionOdom = scan.anchor.positionOdom;
  write.rotationOdom = filter.rotationOdom;
  write.parked = scan.anchor.parked;
  write.parkedDurationSec = scan.anchor.parkedDurationSec;
  write.onlinePointSigma3mM = scan.anchor.onlinePointSigma3mM;
  write.fWriteClone = feed->fBase;
  write.lWriteTheta.setZero(fe::kPoseTangentDim, worker_->config().thetaCols);
  write.useCompanionRelCovForRevisit = false;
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

void FrontendExportCompanionHost::onSeedCommitted(std::uint64_t scanSeq,
                                                  std::uint32_t mapGen,
                                                  double stampSec,
                                                  const Eigen::Vector3d & posOdom,
                                                  const Eigen::Quaterniond & rotOdom)
{
  if (!mapFrameSeq(scanSeq))
    return;
  followMapGeneration(mapGen);
  const fe::WritePoseKey key{scanSeq, mapGen, static_cast<std::uint8_t>(MapPointOrigin::kScanSeed)};
  if (overflowLatched_ || kfMgr_.hasWritePoseBatch(key))
    return;
  fe::AnchorScanContext ctx;
  ctx.currentMapGeneration = mapGen;
  ctx.scanTimeSec = stampSec;
  ctx.positionOdom = posOdom;
  ctx.rotationOdom = rotOdom;
  const int slot = createAnchor(ctx);
  if (slot >= 0)
    kfMgr_.onWritePoseBatchStaged(key, static_cast<std::uint16_t>(slot), fe::Matrix6d::Zero());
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
  measurement.collectCompanionLidarWitness(kfMgr_, frameBlocks_);
  fe::RevisitGateInput gate;
  fe::AnchorDecision decision;
  int candidate = fe::kInvalidSlotIndex;
  const bool enabled = frameBlocks_.status != WitnessCollectStatus::kIdentityDisabled &&
                       frameBlocks_.status != WitnessCollectStatus::kUnsupportedBackend;
  if (enabled && !scan.mapWrite) {
    kfMgr_.onNonWriteScan(scan.anchor.scanTimeSec, scan.dtSec, scan.anchor.positionOdom, scan.anchor.parked);
  } else if (enabled && !overflowLatched_ && mapFrameSeq(scan.scanSeq)) {
    const auto nearest =
      kfMgr_.findNearestRevisitCandidate(scan.anchor.positionOdom, exportEpoch_, scan.anchor.currentMapGeneration);
    if (nearest) {
      candidate = *nearest;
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
    gate.effectiveFeatureCount = static_cast<int>(frameBlocks_.effectiveRows);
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
  feedProducer(scan, enabled && mapFrameSeq(scan.scanSeq).has_value());
  if (debug)
    logWitness(scan, decision, candidate, gate.candidateGeometry);
}

void FrontendExportCompanionHost::logWitness(const PublishedWitnessScan & scan,
                                             const fe::AnchorDecision & decision,
                                             int candidate,
                                             const fe::RevisitCandidateGeometry & geom) const
{
  const auto * rec = candidate >= 0 ? kfMgr_.anchorRecord(static_cast<std::uint16_t>(candidate)) : nullptr;
  const auto & eval = decision.revisitGate;
  const bool hasDecision = decision.anchorSlot >= 0 || decision.action == fe::AnchorAction::kCapacityExceeded;
  std::cerr << "[KF-WITNESS] scan_seq=" << scan.scanSeq << " epoch=" << exportEpoch_
            << " gen=" << frameBlocks_.mapGeneration << " status=" << static_cast<int>(frameBlocks_.status)
            << " map_write=" << scan.mapWrite << " kflive=" << kfMgr_.activeAnchorCount()
            << " rread_wp=" << frameBlocks_.distinctWritePoses << " rread_kf=" << frameBlocks_.hit.size()
            << " cand_slot=" << candidate << " cand_seq=" << (rec ? rec->anchorSeq : 0) << " age_s=" << eval.ageSec
            << " H=" << geom.directRefs << " T=" << frameBlocks_.totalRefs << " K=" << frameBlocks_.hit.size()
            << " eta=" << eval.candidateShareEta << " sqrt_l2_m=" << eval.candidateNormalSqrtLambda2
            << " cand_res_mm=" << 1000.0 * eval.candidateMeanAbsResidualM
            << " gate1236=" << (eval.nonDegradedOk && eval.featureCountOk && eval.residualOk && eval.oneHopShareOk)
            << " gate4=na gate5=na action=" << (hasDecision ? static_cast<int>(decision.action) : 0)
            << " unmapped_refs=" << frameBlocks_.unmappedRefs << " overflow=" << overflowLatched_ << '\n';
}
}  // namespace fast_lio
