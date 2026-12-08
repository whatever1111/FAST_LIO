#include <algorithm>
#include <fast_lio_interfaces/fe_export_v2/companion_async_worker.hpp>
#include <limits>
#include <optional>
#include <utility>

namespace fast_lio
{

const char * sourceRelationshipName(fe::SourceRelationship relationship) noexcept
{
  switch (relationship) {
    case fe::SourceRelationship::kKnown:
      return "kKnown";
    case fe::SourceRelationship::kProvenIndependent:
      return "kProvenIndependent";
    case fe::SourceRelationship::kUnknown:
      return "kUnknown";
    case fe::SourceRelationship::kUnspecified:
      break;
  }
  return "kUnspecified";
}

const char * unavailableReasonName(fe::UnavailableReason reason) noexcept
{
  switch (reason) {
    case fe::UnavailableReason::kDeadlineExceeded:
      return "kDeadlineExceeded";
    case fe::UnavailableReason::kResourceOverflow:
      return "kResourceOverflow";
    case fe::UnavailableReason::kHistoryIncomplete:
      return "kHistoryIncomplete";
    case fe::UnavailableReason::kSelfCheckFailed:
      return "kSelfCheckFailed";
    case fe::UnavailableReason::kPriorMapSourceUnknown:
      return "kPriorMapSourceUnknown";
    case fe::UnavailableReason::kFrontendLost:
      return "kFrontendLost";
    case fe::UnavailableReason::kThetaColCapacityExceeded:
      return "kThetaColCapacityExceeded";
    case fe::UnavailableReason::kNone:
      break;
  }
  return "kNone";
}

void writePairwiseNumbers(std::ostream & out,
                          const fe::PairwiseCheckpointDiagnostic & pair,
                          const Eigen::MatrixXd & sigmaTheta)
{
  const auto upper = [&out](const Eigen::Matrix3d & m) {
    out << ',' << m(0, 0) << ',' << m(0, 1) << ',' << m(0, 2) << ',' << m(1, 1) << ',' << m(1, 2) << ',' << m(2, 2);
  };
  const auto full = [&out](const Eigen::Matrix3d & m) {
    for (int row = 0; row < 3; ++row) {
      out << ',' << m(row, 0) << ',' << m(row, 1) << ',' << m(row, 2);
    }
  };
  const fe::RelativeEvidenceV2 & ev = pair.evidence;
  const fe::PairwiseSlotBlocks & odom = pair.blocksOdom;
  const Eigen::Matrix3d ra = ev.endpointA.qOdomBase.normalized().toRotationMatrix();
  const Eigen::Matrix3d rb = ev.endpointB.qOdomBase.normalized().toRotationMatrix();
  upper(ra.transpose() * odom.pAA.bottomRightCorner<3, 3>() * ra);
  upper(rb.transpose() * odom.pBB.bottomRightCorner<3, 3>() * rb);
  full(ra.transpose() * odom.pAB.bottomRightCorner<3, 3>() * rb);
  const Eigen::MatrixXd la = ra.transpose() * odom.jA.bottomRows<3>();
  const Eigen::MatrixXd lb = rb.transpose() * odom.jB.bottomRows<3>();
  upper(la * sigmaTheta * la.transpose());
  upper(lb * sigmaTheta * lb.transpose());
  full(la * sigmaTheta * lb.transpose());
  upper(ev.sigmaStoch.bottomRightCorner<3, 3>());
  const Eigen::MatrixXd lrel = ev.jTheta.bottomRows<3>();
  upper(lrel * sigmaTheta * lrel.transpose());
}

void CompanionFeed::prepareWitnessGain(std::size_t hits)
{
  auto & gain = lidarUpdate.wTop18;
  const auto old = static_cast<std::size_t>(gain.cols() / fe::kPoseTangentDim);
  if (old != hits) {
    const auto required = std::max(old, hits) + 1;
    if (idleGains.size() < required)
      idleGains.resize(required);
    std::swap(gain, idleGains[old]);
    std::swap(gain, idleGains[hits]);
    if (gain.cols() != static_cast<Eigen::Index>(hits) * fe::kPoseTangentDim)
      gain.resize(fe::kLiveUpdateDim, static_cast<Eigen::Index>(hits) * fe::kPoseTangentDim);
  }
  gain.setZero();
}

void CompanionFeed::prepareWitnessTheta(Eigen::Index thetaCols)
{
  if (lidarUpdate.cThetaTop18.rows() != fe::kLiveUpdateDim || lidarUpdate.cThetaTop18.cols() != thetaCols) {
    lidarUpdate.cThetaTop18.resize(fe::kLiveUpdateDim, thetaCols);
  }
  lidarUpdate.cThetaTop18.setZero();
}

void CompanionFeed::prepareWriteTheta(Eigen::Index thetaCols)
{
  if (write.lWriteTheta.rows() != fe::kPoseTangentDim || write.lWriteTheta.cols() != thetaCols) {
    write.lWriteTheta.resize(fe::kPoseTangentDim, thetaCols);
  }
  write.lWriteTheta.setZero();
}

void CompanionFeed::reuse(CompanionFeedKind newKind)
{
  kind = newKind;
  imu.substeps.clear();
  lidarThetaScale = 1.0;
  wheelThetaScale = 1.0;
  xiScale = 1.0;
  liveResetAlreadyDoubled = false;
  hasPreStep = false;
  preDecoupledLivePrior = false;
  hasPreXi = false;
  preXiDecay = 1.0;
  hasLidarUpdate = false;
  lidarUpdate.unanchoredRows = false;
  lidarUpdate.decoupledLivePrior = false;
  hasPostStep = false;
  postDecoupledLivePrior = false;
  hasPostXi = false;
  postXiDecay = 1.0;
  afterSeed = false;
  lost = false;
  degraded = false;
  priorMapActive = false;
  forceRestart = false;
  resetJL.resize(0, 0);
  hasResetML = false;
  calibrationUnknown = false;
  unwitnessedSource = false;
  mapWrite = false;
  write.gammaAnchorToCurOverride.reset();
  write.revisitGateOverride.reset();
  write.useCompanionRelCovForRevisit = true;
  dtSec = 0.0;
  retired.clear();
  incrementCoordinateEpoch = false;
  afterDroppedFeed = false;
  droppedCoordinateEpochStep = false;
}

fe::ConsumerId companionConsumerId(std::uint64_t wireId) noexcept
{
  fe::ConsumerId id{};
  for (std::size_t i = 0; i < sizeof(wireId); ++i) {
    id[i] = static_cast<std::uint8_t>((wireId >> (i * 8U)) & 0xffU);
  }
  return id;
}

void CompanionAsyncWorker::configure(const fe::CompanionConfig & config,
                                     std::uint64_t producerBootId,
                                     StatusSink onStatus)
{
  config_ = config;
  status_.producerBootId = producerBootId;
  onStatus_ = std::move(onStatus);
  lBase_ = fe::JacobianThetaMatrix::Zero(fe::kPoseTangentDim, config.thetaCols);
  pool_.reserve(kCompanionQueueCapacity + 1);
}

bool CompanionAsyncWorker::writePairwiseDiagnostics(const std::string & path,
                                                    const lio_slam_core::ThetaLedgerConfig & ledger)
{
  pairwiseLedger_ = lio_slam_core::ThetaLedgerProvider(ledger);
  pairwiseCsv_.open(path, std::ios::out | std::ios::trunc);
  pairwiseCsv_.precision(std::numeric_limits<double>::max_digits10);
  pairwiseCsv_ << kPairwiseCsvHeader << '\n';
  return pairwiseCsv_.good();
}

std::unique_ptr<CompanionFeed> CompanionAsyncWorker::acquireFeed(CompanionFeedKind kind)
{
  std::unique_ptr<CompanionFeed> feed;
  {
    const std::lock_guard<std::mutex> lock(queue_mtx_);
    if (!pool_.empty()) {
      feed = std::move(pool_.back());
      pool_.pop_back();
    }
  }
  if (feed == nullptr) {
    feed = std::make_unique<CompanionFeed>();
    feed->prepareWitnessTheta(config_.thetaCols);
    feed->prepareWriteTheta(config_.thetaCols);
    feed->write.fWriteClone.setZero(fe::kPoseTangentDim, liveDim());
  }
  feed->reuse(kind);
  return feed;
}

void CompanionAsyncWorker::submit(std::unique_ptr<CompanionFeed> feed)
{
  std::unique_lock<std::mutex> lock(queue_mtx_);
  if (count_ == kCompanionQueueCapacity || stopping_) {
    feedDropped_ = true;
    droppedCoordinateEpochStep_ = droppedCoordinateEpochStep_ || feed->incrementCoordinateEpoch;
    pool_.push_back(std::move(feed));
    return;
  }
  feed->afterDroppedFeed = std::exchange(feedDropped_, false);
  feed->droppedCoordinateEpochStep = std::exchange(droppedCoordinateEpochStep_, false);
  push(Job{feed.release(), nullptr});
  dispatch(lock);
}

void CompanionAsyncWorker::call(CompanionRequest & request)
{
  std::unique_lock<std::mutex> lock(queue_mtx_);
  if (count_ == kCompanionQueueCapacity || stopping_) {
    request.rejected = true;
    request.stopped = stopping_;
    return;
  }
  request.done = false;
  push(Job{nullptr, &request});
  dispatch(lock);
  if (lock.owns_lock()) {
    idle_cv_.wait(lock, [&request] { return request.done; });
  }
}

void CompanionAsyncWorker::drainPendingBeforeNextScan()
{
  std::unique_lock<std::mutex> lock(queue_mtx_);
  idle_cv_.wait(lock, [this] { return !scanBorrowed_ && (!threaded_ || (count_ == 0 && !busy_)); });
  if (!threaded_) {
    drainInline(lock);
  }
}

ScanBorrowLease CompanionAsyncWorker::acquireScanBorrow()
{
  std::unique_lock<std::mutex> lock(queue_mtx_);
  idle_cv_.wait(lock, [this] { return count_ == 0 && !busy_ && !scanBorrowed_; });
  scanBorrowed_ = true;
  return ScanBorrowLease(this, companion_.isInitialized() && !restartPending_ && !feedDropped_ && !calibrationUnknown_);
}

CompanionStatus CompanionAsyncWorker::status()
{
  const std::lock_guard<std::mutex> lock(queue_mtx_);
  return status_;
}

void CompanionAsyncWorker::endScanBorrow()
{
  std::unique_lock<std::mutex> lock(queue_mtx_);
  scanBorrowed_ = false;
  if (threaded_) {
    lock.unlock();
    work_cv_.notify_one();
  } else {
    drainInline(lock);
  }
  idle_cv_.notify_all();
}

void CompanionAsyncWorker::push(const Job & job)
{
  queue_[(head_ + count_) % kCompanionQueueCapacity] = job;
  ++count_;
}

CompanionAsyncWorker::Job CompanionAsyncWorker::pop()
{
  const Job job = queue_[head_];
  head_ = (head_ + 1) % kCompanionQueueCapacity;
  --count_;
  return job;
}

void CompanionAsyncWorker::dispatch(std::unique_lock<std::mutex> & lock)
{
  if (threaded_) {
    work_cv_.notify_one();
  } else if (!scanBorrowed_) {
    drainInline(lock);
  }
}

void CompanionAsyncWorker::drainInline(std::unique_lock<std::mutex> & lock)
{
  const CompanionStatus before = status_;
  while (count_ > 0) {
    finish(carryOut(pop()));
  }
  const CompanionStatus after = status_;
  lock.unlock();
  if (after.revision != before.revision && onStatus_) {
    onStatus_(after);
  }
}

void CompanionAsyncWorker::run()
{
  std::unique_lock<std::mutex> lock(queue_mtx_);
  for (;;) {
    work_cv_.wait(lock, [this] { return !scanBorrowed_ && (stopping_ || count_ > 0); });
    if (count_ == 0) {
      return;
    }
    const Job job = pop();
    busy_ = true;
    const CompanionStatus before = status_;
    lock.unlock();
    const Job done = carryOut(job);
    const CompanionStatus after = statusAfter(before);
    if (after.revision != before.revision && onStatus_) {
      onStatus_(after);
    }
    lock.lock();
    status_ = after;
    finish(done);
    busy_ = false;
    idle_cv_.notify_all();
  }
}

CompanionStatus CompanionAsyncWorker::statusAfter(const CompanionStatus & before) const
{
  CompanionStatus now = before;
  if (companion_.isInitialized()) {
    const fe::EpochHealthSnapshot health = companion_.queryEpochHealth();
    now.exportEpoch = health.exportEpoch;
    now.health = health.health;
    now.completeThroughNs = companion_.latestCommittedStampNs();
    now.oldestCheckpointNs = companion_.pinHorizonFloorNs();
    now.freePinnedSlots = static_cast<std::uint8_t>(fe::kMaxPinnedBases - health.activePinnedSlots);
  }
  if (!now.sameContent(before)) {
    ++now.revision;
  }
  return now;
}

CompanionAsyncWorker::Job CompanionAsyncWorker::carryOut(const Job & job)
{
  if (job.feed != nullptr) {
    applyFeed(*job.feed);
  } else {
    answer(*job.request);
  }
  if (!threaded_) {
    status_ = statusAfter(status_);
  }
  return job;
}

void CompanionAsyncWorker::finish(const Job & job)
{
  if (job.feed != nullptr) {
    pool_.emplace_back(job.feed);
  } else {
    job.request->done = true;
  }
}

void CompanionAsyncWorker::applyFeed(CompanionFeed & feed)
{
  if (feed.afterDroppedFeed) {
    restartPending_ = true;
    restartIncrementsCoordinateEpoch_ = restartIncrementsCoordinateEpoch_ || feed.droppedCoordinateEpochStep;
  }
  switch (feed.kind) {
    case CompanionFeedKind::kScan:
      applyScan(feed);
      break;
    case CompanionFeedKind::kSeed:
      if (restartFrom(feed)) {
        companion_.onMapWriteCommitted(feed.write);
        followPublishedState(feed);
      }
      break;
    case CompanionFeedKind::kRetired:
      if (companion_.isInitialized()) {
        companion_.onWritePosesRetired(feed.retired);
      }
      break;
    case CompanionFeedKind::kMapReset:
      restartPending_ = true;
      restartIncrementsCoordinateEpoch_ = restartIncrementsCoordinateEpoch_ || feed.incrementCoordinateEpoch;
      transition(fe::EpochTransitionKind::kEnterLost, false);
      break;
    case CompanionFeedKind::kRecoveryCommitted:
      transition(fe::EpochTransitionKind::kCommitRecoveryEpochOnCurrentMap, feed.incrementCoordinateEpoch);
      break;
  }
}

void CompanionAsyncWorker::transition(fe::EpochTransitionKind kind, bool incrementCoordinateEpoch)
{
  if (!companion_.isInitialized()) {
    return;
  }
  fe::EpochTransition change;
  change.kind = kind;
  change.incrementCoordinateEpoch = incrementCoordinateEpoch;
  companion_.onEpochTransition(change);
}

bool CompanionAsyncWorker::followFilter(const CompanionFeed & feed)
{
  if (!feed.afterSeed) {
    const bool zeroImuSubsteps = feed.imu.substeps.empty() && feed.imu.tStartNs == companion_.liveStateStampNs();
    if (!zeroImuSubsteps && !companion_.predictImu(feed.imu)) {
      return false;
    }
    if (feed.hasPreStep && !companion_.onLiveJosephStep(feed.preTransition,
                                                        feed.preNoise,
                                                        feed.preTheta,
                                                        feed.hasPreXi ? &feed.preXi : nullptr,
                                                        feed.preXiDecay,
                                                        feed.preDecoupledLivePrior)) {
      return false;
    }
    if (feed.hasLidarUpdate && !companion_.onLidarClusterUpdate(feed.lidarUpdate)) {
      return false;
    }
  }
  return !feed.hasPostStep || companion_.onLiveJosephStep(feed.postTransition,
                                                          feed.postNoise,
                                                          feed.postTheta,
                                                          feed.hasPostXi ? &feed.postXi : nullptr,
                                                          feed.postXiDecay,
                                                          feed.postDecoupledLivePrior);
}

void CompanionAsyncWorker::applyScan(CompanionFeed & feed)
{
  const bool follows =
    companion_.isInitialized() && !restartPending_ && !feed.forceRestart && followFilter(feed) &&
    companion_.onScanCommitted(feed.endpoint, feed.fBase, endpointSensitivity(feed.endpoint, feed.lidarThetaScale));
  if (!follows && !restartFrom(feed)) {
    return;
  }
  if (feed.unwitnessedSource) {
    companion_.onUnwitnessedSource();
  }
  followPublishedState(feed);
  if (feed.mapWrite) {
    companion_.onMapWriteCommitted(feed.write);
  } else {
    companion_.onNonWriteScan(feed.write.scanTimeSec, feed.dtSec, feed.write.positionOdom, feed.write.parked);
  }
  if (pairwiseCsv_.is_open()) {
    writePairwiseRow();
  }
}

const fe::JacobianThetaMatrix & CompanionAsyncWorker::endpointSensitivity(const fe::EndpointSummary & endpoint,
                                                                          double lidarThetaScale)
{
  const fe::Hash256 unconfiguredTau = fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kHeadTimeOffset);
  for (const fe::ThetaColumnGroup & group : config_.thetaLayout) {
    if (group.kind == fe::ThetaGroupKind::kHeadTimeOffset && group.headIndex == kPrimaryHeadIndex) {
      if (group.calibrationRef == unconfiguredTau) {
        lBase_.col(group.colOffset).setZero();
      } else {
        lBase_.col(group.colOffset) = lidarThetaScale * endpoint.timeJacobianOdom;
      }
    }
  }
  return lBase_;
}

void CompanionAsyncWorker::writePairwiseRow()
{
  const fe::PairwiseCheckpointDiagnostic pair = companion_.queryCheckpointToCurrentDiagnostic();
  if (!pair.paired) {
    return;
  }
  const fe::RelativeEvidenceV2 & ev = pair.evidence;
  const bool available = ev.availability == fe::Availability::kAvailable;
  pairwiseCsv_ << pair.scanA << ',' << pair.scanB << ',' << pair.stampASec << ',' << pair.stampBSec << ','
               << (available ? "OK" : unavailableReasonName(ev.unavailableReason)) << ','
               << sourceRelationshipName(ev.stochasticRelationship) << ',' << ev.exportEpoch << ',' << ev.mapGeneration;
  if (available) {
    const std::optional<Eigen::MatrixXd> prior = pairwiseLedger_.priorFor(ev);
    writePairwiseNumbers(
      pairwiseCsv_,
      pair,
      prior.value_or(Eigen::MatrixXd::Constant(ev.thetaCols, ev.thetaCols, std::numeric_limits<double>::quiet_NaN())));
  } else {
    for (int column = 0; column < kPairwiseCsvNumbers; ++column) {
      pairwiseCsv_ << ",nan";
    }
  }
  pairwiseCsv_ << '\n';
}

void CompanionAsyncWorker::followPublishedState(const CompanionFeed & feed)
{
  if (companion_.isPriorMapActive() != feed.priorMapActive) {
    fe::EpochTransition change;
    change.kind = fe::EpochTransitionKind::kSetPriorMapActive;
    change.priorMapActive = feed.priorMapActive;
    companion_.onEpochTransition(change);
  }
  const bool wasLost = companion_.queryEpochHealth().health == fe::FrontendHealth::kLost;
  if (feed.lost && !wasLost) {
    transition(fe::EpochTransitionKind::kEnterLost, false);
  } else if (!feed.lost && wasLost) {
    transition(fe::EpochTransitionKind::kCommitRecoveryEpochOnCurrentMap, false);
  }
  companion_.reportScanDegraded(feed.degraded || (feed.hasLidarUpdate && feed.lidarUpdate.degraded));
}

bool CompanionAsyncWorker::restartFrom(const CompanionFeed & feed)
{
  restartPending_ = false;
  calibrationUnknown_ = feed.calibrationUnknown;
  fe::LiveThetaMatrix sensitivity = fe::LiveThetaMatrix::Zero(liveDim(), config_.thetaCols);
  if (feed.resetJL.rows() == liveDim() && feed.resetJL.cols() == config_.thetaCols)
    sensitivity = feed.resetJL;
  const fe::LiveXiMatrix * resetMLPtr = (feed.hasResetML && feed.resetML.rows() == liveDim()) ? &feed.resetML : nullptr;
  if (!companion_.isInitialized()) {
    return companion_.initialize(config_,
                                 feed.livePLl,
                                 sensitivity,
                                 feed.endpoint,
                                 feed.fBase,
                                 endpointSensitivity(feed.endpoint, feed.lidarThetaScale),
                                 resetMLPtr);
  }
  fe::EpochTransition change;
  change.kind = feed.kind == CompanionFeedKind::kScan ? fe::EpochTransitionKind::kResetFilterOnly
                                                      : fe::EpochTransitionKind::kResetMapAndFilter;
  change.incrementCoordinateEpoch = std::exchange(restartIncrementsCoordinateEpoch_, false);
  change.resetPLl = feed.livePLl;
  change.resetJL = sensitivity;
  if (resetMLPtr != nullptr) {
    change.resetML = *resetMLPtr;
  }
  change.resetEndpoint = feed.endpoint;
  change.resetFBaseLive = feed.fBase;
  change.resetLBaseTheta = endpointSensitivity(feed.endpoint, feed.lidarThetaScale);
  change.unwitnessedHistory = feed.kind == CompanionFeedKind::kScan;
  change.lidarThetaScale = feed.lidarThetaScale;
  change.wheelThetaScale = feed.wheelThetaScale;
  change.xiScale = feed.xiScale;
  change.liveResetAlreadyDoubled = feed.liveResetAlreadyDoubled;
  return companion_.onEpochTransition(change);
}

void CompanionAsyncWorker::answer(CompanionRequest & request)
{
  const fe::ConsumerId consumer = companionConsumerId(request.consumerId);
  request.exportEpoch = companion_.exportEpoch();
  switch (request.kind) {
    case CompanionRequestKind::kPin: {
      fe::ClockStamp stamp = companion_.latestCommittedStamp();
      if (!request.latestCommitted) {
        stamp.ns = request.targetStampNs;
      }
      if (isSupersededRoleSession(request.role, consumer)) {
        request.pin.error = fe::PinError::kConsumerSuperseded;
        break;
      }
      fe::ObservationId observation{};
      const std::uint64_t serial = ++requestSerial_;
      for (std::size_t i = 0; i < sizeof(serial); ++i) {
        observation[i] = static_cast<std::uint8_t>((serial >> (i * 8U)) & 0xffU);
      }
      request.pin = companion_.pinBase(consumer, request.role, stamp, observation, true);
      if (request.pin.error == fe::PinError::kNone) {
        commitRoleSession(request.role, consumer);
      }
      break;
    }
    case CompanionRequestKind::kRelease:
      request.release = companion_.releaseBase(consumer, request.handleA);
      break;
    case CompanionRequestKind::kQueryBetweenPins:
      request.evidence = companion_.queryRelativeBetweenPins(request.handleA, request.handleB);
      break;
    case CompanionRequestKind::kQueryToStamp: {
      fe::ClockStamp stamp = companion_.latestCommittedStamp();
      stamp.ns = request.targetStampNs;
      request.evidence = companion_.queryRelativeToStamp(request.handleA, stamp);
      break;
    }
    case CompanionRequestKind::kQueryToCurrent:
      request.evidence = companion_.queryRelativeToCurrent(request.handleA);
      break;
  }
}

bool CompanionAsyncWorker::isSupersededRoleSession(fe::ConsumerRole role,
                                                   const fe::ConsumerId & consumer) const noexcept
{
  if (!fe::isSingleInstanceRole(role)) {
    return false;
  }
  return std::any_of(superseded_.begin(), superseded_.end(), [&role, &consumer](const RoleSession & session) {
    return session.role == role && session.consumer == consumer;
  });
}

void CompanionAsyncWorker::commitRoleSession(fe::ConsumerRole role, const fe::ConsumerId & consumer) noexcept
{
  if (!fe::isSingleInstanceRole(role)) {
    return;
  }
  RoleSession & active = roleSessions_[role == fe::ConsumerRole::kYawTracker ? 0 : 1];
  if (active.role == role && active.consumer != consumer) {
    superseded_[supersededCount_++ % superseded_.size()] = active;
  }
  active = RoleSession{role, consumer};
}

}  // namespace fast_lio
