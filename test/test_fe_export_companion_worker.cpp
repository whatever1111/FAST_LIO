// The export companion beside the scan thread: what it answers must not depend on whether a thread of its own
// carries the work out, a full queue must cost an epoch and nothing else, and a consumer that takes over a
// single-instance role must find its predecessor's bases gone.

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fast_lio_interfaces/fe_export_v2/companion_async_worker.hpp>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{

using namespace lio_slam_core::fe_export_v2;
using fast_lio::CompanionAsyncWorker;
using fast_lio::CompanionFeed;
using fast_lio::CompanionFeedKind;
using fast_lio::CompanionRequest;
using fast_lio::CompanionRequestKind;
using fast_lio::CompanionStatus;

constexpr std::int64_t kStartNs = 2000000000LL;
constexpr std::int64_t kSubstepNs = 5000000LL;
constexpr int kSubstepsPerScan = 20;
constexpr std::int64_t kScanNs = kSubstepNs * kSubstepsPerScan;
constexpr double kNsToSec = 1e-9;
constexpr std::uint64_t kSeed = 20261203ULL;
constexpr std::uint64_t kScanSeedStride = 7919U;
constexpr double kSpeedMps = 10.0;
constexpr double kYawRateRadps = 0.2;
constexpr double kAnchorSpacingM = 1.5;
constexpr double kInitialVariance = 1e-3;
constexpr double kTransitionScale = 5e-4;
constexpr double kProcessNoiseScale = 3e-4;
constexpr std::uint64_t kBootId = 77;
constexpr std::uint64_t kTrackerConsumer = 501;
constexpr std::uint64_t kRestartedTrackerConsumer = 502;
constexpr std::uint64_t kBackendConsumer = 601;
constexpr int kDim = kLiveDimStage2MainPose;
constexpr int kScenarioScans = 12;
constexpr int kFirstPinScan = 3;
constexpr int kSecondPinScan = 7;
constexpr std::int64_t kInsideScanOffsetNs = 37500000LL;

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

std::int64_t scanStampNs(int scan)
{
  return kStartNs + static_cast<std::int64_t>(scan) * kScanNs;
}

EndpointSummary endpointAt(std::int64_t ns)
{
  const double t = static_cast<double>(ns - kStartNs) * kNsToSec;
  EndpointSummary ep;
  ep.stamp = ClockStamp{"steady", 1, ns};
  ep.pOdomBase = Eigen::Vector3d(kSpeedMps * t, 0.0, 0.0);
  ep.qOdomBase = Eigen::Quaterniond(Eigen::AngleAxisd(kYawRateRadps * t, Eigen::Vector3d::UnitZ()));
  ep.timeJacobianOdom << kSpeedMps, 0.0, 0.0, 0.0, 0.0, kYawRateRadps;
  ep.construction = EndpointConstruction::kCommittedFeScan;
  return ep;
}

CompanionConfig config(bool liveSourcesWitnessed)
{
  CompanionConfig cfg;
  cfg.mapInsertionMode = MapInsertionPoseMode::kMainFilterPose;
  cfg.keyframeConfig.deltaPosThreshM = kAnchorSpacingM;
  cfg.liveSourcesWitnessed = liveSourcesWitnessed;
  return cfg;
}

// The calibration ledger's seven parameter columns as the front end lays them out (frontend_export_witness.cpp):
// the primary head's extrinsic, then its time offset, both linearized at one ledger.
constexpr int kLedgerCols = 7;
constexpr int kExtrinsicCols = 6;
constexpr std::uint16_t kTimeOffsetCol = 6;
constexpr std::uint64_t kLedgerSeedOffset = 104729U;
constexpr const char * kLedgerRefTag = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0";

lio_slam_core::ThetaLedgerConfig calibrationLedger()
{
  lio_slam_core::ThetaLedgerConfig ledger;
  ledger.present = true;
  ledger.refTag = kLedgerRefTag;
  ledger.transSigmaM = 0.01;
  ledger.rotSigmaDeg = 0.2;
  ledger.tauSigmaS = 0.002;
  return ledger;
}

CompanionConfig ledgerConfig()
{
  CompanionConfig cfg = config(true);
  Hash256 digest{};
  EXPECT_TRUE(parseHash256Hex(kLedgerRefTag, digest));
  cfg.thetaLayout = makeFixedExtrinsicThetaLayout(digest, false, SourceRelationship::kKnown);
  ThetaColumnGroup timeOffset;
  timeOffset.kind = ThetaGroupKind::kHeadTimeOffset;
  timeOffset.headIndex = fast_lio::kPrimaryHeadIndex;
  timeOffset.colOffset = kTimeOffsetCol;
  timeOffset.colDim = 1;
  timeOffset.calibrationRef = makeLedgerCalibrationRef(ThetaGroupKind::kHeadTimeOffset, digest);
  timeOffset.relationship = SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(timeOffset);
  cfg.thetaCols = kLedgerCols;
  return cfg;
}

/// The feed of the scan that ends at scanStampNs(scan); it depends on the scan index only.
void fillScan(CompanionFeed & feed, int scan)
{
  std::mt19937_64 rng(kSeed + static_cast<std::uint64_t>(scan) * kScanSeedStride);
  feed.imu.tStartNs = scanStampNs(scan - 1);
  feed.imu.substeps.resize(kSubstepsPerScan);
  std::int64_t endNs = feed.imu.tStartNs;
  for (ImuSubstepRecord & sub : feed.imu.substeps) {
    endNs += kSubstepNs;
    const Eigen::MatrixXd root = randomMatrix(rng, kDim, kDim, kProcessNoiseScale);
    sub.dtNs = kSubstepNs;
    sub.phiStep = Eigen::MatrixXd::Identity(kDim, kDim) + randomMatrix(rng, kDim, kDim, kTransitionScale);
    sub.qStep = root * root.transpose();
    sub.bThetaStep.setZero(kDim, 0);
    const EndpointSummary end = endpointAt(endNs);
    sub.pEndOdom = end.pOdomBase;
    sub.qEndOdom = end.qOdomBase;
    sub.timeJacobianEndOdom = end.timeJacobianOdom;
  }
  feed.endpoint = endpointAt(scanStampNs(scan));
  feed.fBase.setZero(kPoseTangentDim, kDim);
  feed.fBase.leftCols<kPoseTangentDim>().setIdentity();
  feed.livePLl = kInitialVariance * Eigen::MatrixXd::Identity(kDim, kDim);
  feed.dtSec = static_cast<double>(kScanNs) * kNsToSec;
  feed.mapWrite = true;
  feed.write.writeKey = WritePoseKey{static_cast<std::uint64_t>(scan), 1, 2};
  feed.write.scanTimeSec = static_cast<double>(scanStampNs(scan)) * kNsToSec;
  feed.write.positionOdom = feed.endpoint.pOdomBase;
  feed.write.rotationOdom = feed.endpoint.qOdomBase;
  feed.write.fWriteClone = feed.fBase;
  feed.write.lWriteTheta.setZero(kPoseTangentDim, 0);
  feed.write.useCompanionRelCovForRevisit = false;
}

/// One worker and the statuses it announced. With pairwisePath it writes the pairwise diagnostics there, weighed by
/// calibrationLedger().
struct Producer
{
  explicit Producer(bool threaded, bool liveSourcesWitnessed = true) : Producer(threaded, config(liveSourcesWitnessed))
  {}

  Producer(bool threaded, const CompanionConfig & cfg, const std::string & pairwisePath = {})
  {
    worker.configure(cfg, kBootId, [this](const CompanionStatus & status) {
      const std::lock_guard<std::mutex> lock(mutex);
      statuses.push_back(status);
    });
    if (!pairwisePath.empty()) {
      EXPECT_TRUE(worker.writePairwiseDiagnostics(pairwisePath, calibrationLedger())) << pairwisePath;
    }
    if (threaded) {
      worker.start();
    }
  }

  void scan(int index, bool lost = false)
  {
    auto feed = worker.acquireFeed(CompanionFeedKind::kScan);
    fillScan(*feed, index);
    feed->lost = lost;
    worker.submit(std::move(feed));
  }

  template<typename Fill>
  void scanWith(int index, const Fill & fill)
  {
    auto feed = worker.acquireFeed(CompanionFeedKind::kScan);
    fill(*feed, index);
    worker.submit(std::move(feed));
  }

  void announce(CompanionFeedKind kind) { worker.submit(worker.acquireFeed(kind)); }

  CompanionRequest pin(std::uint64_t consumer, ConsumerRole role, std::int64_t stampNs)
  {
    CompanionRequest request;
    request.kind = CompanionRequestKind::kPin;
    request.consumerId = consumer;
    request.role = role;
    request.targetStampNs = stampNs;
    worker.call(request);
    return request;
  }

  CompanionRequest between(std::uint64_t handleA, std::uint64_t handleB)
  {
    CompanionRequest request;
    request.kind = CompanionRequestKind::kQueryBetweenPins;
    request.handleA = handleA;
    request.handleB = handleB;
    worker.call(request);
    return request;
  }

  CompanionRequest toCurrent(std::uint64_t handle)
  {
    CompanionRequest request;
    request.kind = CompanionRequestKind::kQueryToCurrent;
    request.handleA = handle;
    worker.call(request);
    return request;
  }

  std::vector<CompanionStatus> announced()
  {
    const std::lock_guard<std::mutex> lock(mutex);
    return statuses;
  }

  std::mutex mutex;
  std::vector<CompanionStatus> statuses;
  CompanionAsyncWorker worker;
};

/// A worker whose thread stands still inside its first status announcement, holding scan 0, until open():
/// what is submitted meanwhile stays in the queue.
struct GatedWorker
{
  GatedWorker()
  {
    worker.configure(config(true), kBootId, [this](const CompanionStatus &) {
      std::unique_lock<std::mutex> lock(gate);
      held = true;
      moved.notify_all();
      moved.wait(lock, [this] { return isOpen; });
    });
    worker.start();
    scan(0);
    std::unique_lock<std::mutex> lock(gate);
    moved.wait(lock, [this] { return held; });
  }
  GatedWorker(const GatedWorker &) = delete;
  GatedWorker & operator=(const GatedWorker &) = delete;
  ~GatedWorker() { letGo(); }

  void scan(int index)
  {
    auto feed = worker.acquireFeed(CompanionFeedKind::kScan);
    fillScan(*feed, index);
    worker.submit(std::move(feed));
  }

  /// Scans 1 to the queue's capacity, which fill it. Returns the last of them.
  int fillQueue()
  {
    const int queued = static_cast<int>(fast_lio::kCompanionQueueCapacity);
    for (int index = 1; index <= queued; ++index) {
      scan(index);
    }
    return queued;
  }

  /// Lets the worker go on and returns once it has carried out what was queued.
  void open()
  {
    letGo();
    worker.drainPendingBeforeNextScan();
  }

  void letGo()
  {
    {
      const std::lock_guard<std::mutex> lock(gate);
      isOpen = true;
    }
    moved.notify_all();
  }

  std::mutex gate;
  std::condition_variable moved;
  bool isOpen = false;
  bool held = false;
  CompanionAsyncWorker worker;  // last, so that its thread has ended before the gate goes
};

/// The answers of one run of the scenario: pins on time and after the fact, and the relatives between them.
struct ScenarioAnswers
{
  std::vector<CompanionRequest> pins;
  std::vector<CompanionRequest> relatives;
  CompanionStatus last;
};

ScenarioAnswers runScenario(Producer & producer)
{
  ScenarioAnswers answers;
  for (int scan = 0; scan <= kScenarioScans; ++scan) {
    producer.scan(scan);
    if (scan == kFirstPinScan || scan == kSecondPinScan) {
      answers.pins.push_back(producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(scan)));
    }
  }
  // After the fact: a committed scan and a stamp inside one, both already left behind.
  answers.pins.push_back(producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan + 1)));
  answers.pins.push_back(
    producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kSecondPinScan) + kInsideScanOffsetNs));
  // Every pair, from the earlier base to the later one.
  for (std::size_t a = 0; a < answers.pins.size(); ++a) {
    for (std::size_t b = a + 1; b < answers.pins.size(); ++b) {
      const EndpointSummary & first = answers.pins[a].pin.receipt.endpoint;
      const EndpointSummary & second = answers.pins[b].pin.receipt.endpoint;
      const bool inOrder = first.stamp.ns <= second.stamp.ns;
      answers.relatives.push_back(producer.between(inOrder ? first.pinHandleId : second.pinHandleId,
                                                   inOrder ? second.pinHandleId : first.pinHandleId));
    }
  }
  producer.worker.drainPendingBeforeNextScan();
  answers.last = producer.worker.status();
  return answers;
}

bool sameBits(const Eigen::MatrixXd & a, const Eigen::MatrixXd & b)
{
  return a.rows() == b.rows() && a.cols() == b.cols() &&
         std::memcmp(a.data(), b.data(), static_cast<std::size_t>(a.size()) * sizeof(double)) == 0;
}

TEST(CompanionWorkerTest, AThreadOfItsOwnChangesNoBitOfTheExport)
{
  Producer inlineProducer(false);
  Producer threadedProducer(true);
  const ScenarioAnswers inlined = runScenario(inlineProducer);
  const ScenarioAnswers threaded = runScenario(threadedProducer);

  ASSERT_EQ(inlined.pins.size(), threaded.pins.size());
  for (std::size_t i = 0; i < inlined.pins.size(); ++i) {
    ASSERT_EQ(inlined.pins[i].pin.error, PinError::kNone) << i;
    EXPECT_EQ(threaded.pins[i].pin.error, PinError::kNone) << i;
    EXPECT_EQ(inlined.pins[i].pin.receipt.pinHandleId, threaded.pins[i].pin.receipt.pinHandleId) << i;
    EXPECT_EQ(inlined.pins[i].pin.receipt.endpoint.stamp.ns, threaded.pins[i].pin.receipt.endpoint.stamp.ns) << i;
  }
  ASSERT_EQ(inlined.relatives.size(), threaded.relatives.size());
  ASSERT_FALSE(inlined.relatives.empty());
  for (std::size_t i = 0; i < inlined.relatives.size(); ++i) {
    const RelativeEvidenceV2 & a = inlined.relatives[i].evidence;
    const RelativeEvidenceV2 & b = threaded.relatives[i].evidence;
    ASSERT_EQ(a.availability, Availability::kAvailable) << i;
    EXPECT_EQ(b.availability, Availability::kAvailable) << i;
    EXPECT_EQ(a.stochasticRelationship, SourceRelationship::kKnown) << i;
    EXPECT_TRUE(sameBits(a.sigmaStoch, b.sigmaStoch)) << i;
    EXPECT_TRUE(sameBits(a.dRelBa, b.dRelBa)) << i;
    EXPECT_TRUE(sameBits(a.qRelBaBb.coeffs(), b.qRelBaBb.coeffs())) << i;
  }
  EXPECT_TRUE(inlined.last.sameContent(threaded.last));
  EXPECT_EQ(inlined.last.completeThroughNs, scanStampNs(kScenarioScans));
  EXPECT_EQ(inlined.last.producerBootId, kBootId);
  EXPECT_EQ(inlined.last.exportEpoch, 1U);

  // The thread announces every status the inline run announces, in the same order.
  const std::vector<CompanionStatus> inlineStatuses = inlineProducer.announced();
  const std::vector<CompanionStatus> threadedStatuses = threadedProducer.announced();
  ASSERT_EQ(inlineStatuses.size(), threadedStatuses.size());
  for (std::size_t i = 0; i < inlineStatuses.size(); ++i) {
    EXPECT_TRUE(inlineStatuses[i].sameContent(threadedStatuses[i])) << i;
    EXPECT_EQ(inlineStatuses[i].revision, threadedStatuses[i].revision) << i;
  }
}

TEST(CompanionWorkerTest, TheBarrierReturnsOnceEveryQueuedScanIsCommitted)
{
  for (const bool threaded : {false, true}) {
    Producer producer(threaded);
    producer.worker.drainPendingBeforeNextScan();  // nothing queued: returns at once
    for (int scan = 0; scan <= kScenarioScans; ++scan) {
      producer.scan(scan);
      producer.worker.drainPendingBeforeNextScan();
      EXPECT_EQ(producer.worker.status().completeThroughNs, scanStampNs(scan)) << threaded << ' ' << scan;
    }
    producer.worker.stop();
    producer.worker.drainPendingBeforeNextScan();
    const CompanionRequest late = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(1));
    EXPECT_TRUE(late.rejected) << threaded;  // a stopped producer answers nothing, with a thread or without
  }
}

// The scan thread reads the companion under a lease while a scan and a request arrive. The request pins the
// stamp of that scan, which exists only once the scan is carried out: answered under the lease it would be
// refused.
TEST(CompanionWorkerTest, ALeaseHoldsBackTheScanAndTheRequestThatArriveUnderIt)
{
  for (const bool threaded : {false, true}) {
    Producer producer(threaded);
    for (int scan = 0; scan <= kFirstPinScan; ++scan) {
      producer.scan(scan);
    }
    fast_lio::ScanBorrowLease lease = producer.worker.acquireScanBorrow();
    ASSERT_NE(lease.companion(), nullptr) << threaded;
    EXPECT_EQ(lease.companion()->liveStateStampNs(), scanStampNs(kFirstPinScan)) << threaded;
    const Eigen::MatrixXd lent = lease.companion()->liveCovariance();

    producer.scan(kFirstPinScan + 1);
    CompanionRequest pin;
    std::thread consumer([&producer, &pin] {
      pin = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan + 1));
    });
    EXPECT_EQ(producer.worker.status().completeThroughNs, scanStampNs(kFirstPinScan)) << threaded;
    EXPECT_EQ(lease.companion()->liveStateStampNs(), scanStampNs(kFirstPinScan)) << threaded;
    EXPECT_TRUE(sameBits(lease.companion()->liveCovariance(), lent)) << threaded;

    lease.release();
    EXPECT_EQ(lease.companion(), nullptr) << threaded;
    consumer.join();
    producer.worker.drainPendingBeforeNextScan();
    EXPECT_FALSE(pin.rejected) << threaded;
    EXPECT_EQ(pin.pin.error, PinError::kNone) << threaded;
    EXPECT_EQ(pin.pin.receipt.endpoint.stamp.ns, scanStampNs(kFirstPinScan + 1)) << threaded;
    EXPECT_EQ(producer.worker.status().completeThroughNs, scanStampNs(kFirstPinScan + 1)) << threaded;
  }
}

// Before its first scan the companion has followed nothing, and a lease says so.
TEST(CompanionWorkerTest, ALeaseOnACompanionThatFollowedNothingLendsNothing)
{
  Producer producer(true);
  fast_lio::ScanBorrowLease lease = producer.worker.acquireScanBorrow();
  EXPECT_EQ(lease.companion(), nullptr);
}

TEST(CompanionWorkerTest, ARestartedTrackerFindsItsPredecessorsBasesReleased)
{
  Producer producer(true);
  for (int scan = 0; scan <= kSecondPinScan; ++scan) {
    producer.scan(scan);
  }
  const CompanionRequest first = producer.pin(kTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(kFirstPinScan));
  const CompanionRequest second =
    producer.pin(kTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(kSecondPinScan));
  const CompanionRequest backend =
    producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan + 1));
  ASSERT_EQ(first.pin.error, PinError::kNone);
  ASSERT_EQ(second.pin.error, PinError::kNone);
  ASSERT_EQ(backend.pin.error, PinError::kNone);
  const std::uint8_t freeBefore = producer.worker.status().freePinnedSlots;

  const CompanionRequest takeover =
    producer.pin(kRestartedTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(kSecondPinScan));
  ASSERT_EQ(takeover.pin.error, PinError::kNone);
  // Two bases went, one came; the back end's base is none of the tracker's business.
  EXPECT_EQ(producer.worker.status().freePinnedSlots, freeBefore + 1);
  EXPECT_NE(producer.between(first.pin.receipt.pinHandleId, second.pin.receipt.pinHandleId).evidence.availability,
            Availability::kAvailable);
  EXPECT_EQ(producer.between(backend.pin.receipt.pinHandleId, takeover.pin.receipt.pinHandleId).evidence.availability,
            Availability::kAvailable);

  CompanionRequest release;
  release.kind = CompanionRequestKind::kRelease;
  release.consumerId = kTrackerConsumer;
  release.handleA = first.pin.receipt.pinHandleId;
  producer.worker.call(release);
  EXPECT_NE(release.release, ReleaseStatus::kOk);
}

TEST(CompanionWorkerTest, AFullQueueCostsAnEpochAndTheScanThreadNeverWaits)
{
  GatedWorker gated;
  // The worker holds scan 0; the queue takes its capacity and the scans after that are dropped.
  const int queued = gated.fillQueue();
  constexpr int kDropped = 3;
  for (int scan = queued + 1; scan <= queued + kDropped; ++scan) {
    gated.scan(scan);
  }
  gated.open();
  EXPECT_EQ(gated.worker.status().exportEpoch, 1U);
  EXPECT_EQ(gated.worker.status().completeThroughNs, scanStampNs(queued));
  // The scan after the dropped ones cannot be followed from the last one committed: a new epoch starts at it.
  const int afterDrop = queued + kDropped + 1;
  gated.scan(afterDrop);
  gated.worker.drainPendingBeforeNextScan();
  const CompanionStatus status = gated.worker.status();
  EXPECT_EQ(status.exportEpoch, 2U);
  EXPECT_EQ(status.completeThroughNs, scanStampNs(afterDrop));
  EXPECT_EQ(status.oldestCheckpointNs, scanStampNs(afterDrop));
}

// What the full queue dropped was no scan but the announcement of a rebuilt map, and the scan after it
// follows in time the last one committed: the hole is found all the same, although the first feed to get
// through after it is not a scan either.
TEST(CompanionWorkerTest, ADroppedAnnouncementStillEndsTheEpochAtTheNextScan)
{
  GatedWorker gated;
  const int queued = gated.fillQueue();
  auto rebuilt = gated.worker.acquireFeed(CompanionFeedKind::kMapReset);
  rebuilt->incrementCoordinateEpoch = true;
  gated.worker.submit(std::move(rebuilt));
  gated.open();
  ASSERT_EQ(gated.worker.status().exportEpoch, 1U);
  ASSERT_EQ(gated.worker.status().health, FrontendHealth::kHealthy);
  ASSERT_EQ(gated.worker.status().completeThroughNs, scanStampNs(queued));
  const std::uint64_t coordinateEpochBefore = gated.worker.companion().queryEpochHealth().coordinateEpoch;

  auto retired = gated.worker.acquireFeed(CompanionFeedKind::kRetired);
  retired->retired.push_back(WritePoseKey{1, 1, 2});
  gated.worker.submit(std::move(retired));
  gated.scan(queued + 1);
  gated.worker.drainPendingBeforeNextScan();
  const CompanionStatus status = gated.worker.status();
  EXPECT_EQ(status.exportEpoch, 2U);
  EXPECT_EQ(status.completeThroughNs, scanStampNs(queued + 1));
  EXPECT_EQ(status.oldestCheckpointNs, scanStampNs(queued + 1));
  // The step of the coordinate epoch the dropped announcement carried is taken with the new epoch.
  EXPECT_EQ(gated.worker.companion().queryEpochHealth().coordinateEpoch, coordinateEpochBefore + 1);
}

// The filter's covariance was inflated over a gap in the IMU stream inside this scan: the companion cannot
// follow that from the prediction steps, and starts an epoch from the covariance the scan brings.
TEST(CompanionWorkerTest, AScanTheFilterWasInflatedInStartsAnEpochFromItsCovariance)
{
  constexpr double kInflation = 4.0;
  Producer producer(false);
  for (int scan = 0; scan <= kFirstPinScan; ++scan) {
    producer.scan(scan);
  }
  ASSERT_EQ(producer.worker.status().exportEpoch, 1U);

  const Eigen::MatrixXd inflated = kInflation * kInitialVariance * Eigen::MatrixXd::Identity(kDim, kDim);
  auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
  fillScan(*feed, kFirstPinScan + 1);
  feed->forceRestart = true;
  feed->livePLl = inflated;
  producer.worker.submit(std::move(feed));
  const CompanionStatus status = producer.worker.status();
  EXPECT_EQ(status.exportEpoch, 2U);
  EXPECT_EQ(status.health, FrontendHealth::kHealthy);
  EXPECT_EQ(status.completeThroughNs, scanStampNs(kFirstPinScan + 1));
  EXPECT_EQ(status.oldestCheckpointNs, scanStampNs(kFirstPinScan + 1));
  EXPECT_TRUE(sameBits(producer.worker.companion().storage().pLl(), inflated));
  // The scan after it is followed from there.
  producer.scan(kFirstPinScan + 2);
  EXPECT_EQ(producer.worker.status().exportEpoch, 2U);
}

// A scan the companion could not follow starts an epoch on the filter's own history, which the companion has
// lost: what is exported in that epoch says the relationship is unknown, until a seed starts state and map
// together.
TEST(CompanionWorkerTest, AnEpochStartedInsideTheFiltersHistoryIsOfUnknownRelationshipUntilASeed)
{
  Producer producer(false);
  // From a base at the scan to the scan after it.
  const auto relationshipFrom = [&producer](int scan) {
    const CompanionRequest base = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(scan));
    EXPECT_EQ(base.pin.error, PinError::kNone) << scan;
    producer.scan(scan + 1);
    const RelativeEvidenceV2 moved = producer.toCurrent(base.pin.receipt.pinHandleId).evidence;
    EXPECT_EQ(moved.availability, Availability::kAvailable) << scan;
    return moved.stochasticRelationship;
  };
  for (int scan = 0; scan <= kFirstPinScan; ++scan) {
    producer.scan(scan);
  }
  EXPECT_EQ(relationshipFrom(kFirstPinScan), SourceRelationship::kKnown);

  auto unfollowed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
  fillScan(*unfollowed, kFirstPinScan + 2);
  unfollowed->forceRestart = true;
  producer.worker.submit(std::move(unfollowed));
  ASSERT_EQ(producer.worker.status().exportEpoch, 2U);
  EXPECT_EQ(relationshipFrom(kFirstPinScan + 2), SourceRelationship::kUnknown);

  auto seed = producer.worker.acquireFeed(CompanionFeedKind::kSeed);
  fillScan(*seed, kFirstPinScan + 4);
  producer.worker.submit(std::move(seed));
  ASSERT_EQ(producer.worker.status().exportEpoch, 3U);
  EXPECT_EQ(relationshipFrom(kFirstPinScan + 4), SourceRelationship::kKnown);
}

// The health the front end published with a scan is the health exported for it: a scan that reports LOST
// and rebuilds its map is LOST although the companion starts anew from it, and a degraded scan is degraded.
TEST(CompanionWorkerTest, TheHealthPublishedWithAScanIsTheHealthExported)
{
  Producer producer(false);
  for (int scan = 0; scan <= kFirstPinScan; ++scan) {
    producer.scan(scan);
  }
  // As the front end hands it over: the rebuilt map first, then the scan it was rebuilt in.
  producer.announce(CompanionFeedKind::kMapReset);
  producer.scan(kFirstPinScan + 1, true);
  const CompanionStatus rebuilt = producer.worker.status();
  EXPECT_EQ(rebuilt.health, FrontendHealth::kLost);
  EXPECT_EQ(rebuilt.exportEpoch, 2U);
  EXPECT_EQ(rebuilt.completeThroughNs, scanStampNs(kFirstPinScan + 1));
  EXPECT_EQ(producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan + 1)).pin.error,
            PinError::kFrontendLost);

  // Out of LOST another epoch starts, and a base in it answers whatever the scans report short of LOST.
  producer.scan(kFirstPinScan + 2);
  EXPECT_EQ(producer.worker.status().health, FrontendHealth::kHealthy);
  EXPECT_EQ(producer.worker.status().exportEpoch, 3U);
  const CompanionRequest base =
    producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan + 2));
  ASSERT_EQ(base.pin.error, PinError::kNone);
  auto degraded = producer.worker.acquireFeed(CompanionFeedKind::kScan);
  fillScan(*degraded, kFirstPinScan + 3);
  degraded->degraded = true;
  producer.worker.submit(std::move(degraded));
  EXPECT_EQ(producer.worker.status().health, FrontendHealth::kDegraded);
  const RelativeEvidenceV2 weighed = producer.toCurrent(base.pin.receipt.pinHandleId).evidence;
  EXPECT_EQ(weighed.availability, Availability::kAvailable);
  EXPECT_EQ(weighed.health, FrontendHealth::kDegraded);
  producer.scan(kFirstPinScan + 4);
  EXPECT_EQ(producer.worker.status().health, FrontendHealth::kHealthy);
  EXPECT_EQ(producer.worker.status().exportEpoch, 3U);
}

// While the front end matches against an installed prior map nothing is pinned and no relative pose is
// exported: the map's error is no part of the companion's model. That holds from the scan that says so,
// in the middle of an epoch, to the scan that says otherwise.
TEST(CompanionWorkerTest, WhileAPriorMapIsMatchedAgainstNothingIsPinnedOrExported)
{
  Producer producer(false);
  const auto scanOnMap = [&producer](int index, bool priorMapActive) {
    auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
    fillScan(*feed, index);
    feed->priorMapActive = priorMapActive;
    producer.worker.submit(std::move(feed));
  };
  for (int scan = 0; scan <= kFirstPinScan; ++scan) {
    producer.scan(scan);
  }
  const CompanionRequest base = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(1));
  ASSERT_EQ(base.pin.error, PinError::kNone);
  ASSERT_EQ(producer.toCurrent(base.pin.receipt.pinHandleId).evidence.availability, Availability::kAvailable);

  scanOnMap(kFirstPinScan + 1, true);
  EXPECT_EQ(producer.worker.status().exportEpoch, 1U);
  EXPECT_EQ(producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan + 1)).pin.error,
            PinError::kPriorMapSourceUnknown);
  const RelativeEvidenceV2 refused = producer.toCurrent(base.pin.receipt.pinHandleId).evidence;
  EXPECT_EQ(refused.availability, Availability::kNotAvailable);
  EXPECT_EQ(refused.unavailableReason, UnavailableReason::kPriorMapSourceUnknown);
  EXPECT_EQ(validateRelativeEvidenceV2(refused), ValidateStatus::kOk);

  // A front end that starts on a prior map says so with its first scan.
  Producer onPriorMap(false);
  auto first = onPriorMap.worker.acquireFeed(CompanionFeedKind::kScan);
  fillScan(*first, 0);
  first->priorMapActive = true;
  onPriorMap.worker.submit(std::move(first));
  EXPECT_EQ(onPriorMap.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(0)).pin.error,
            PinError::kPriorMapSourceUnknown);

  scanOnMap(kFirstPinScan + 2, false);
  EXPECT_EQ(producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan + 2)).pin.error,
            PinError::kNone);
}

// What the front end publishes of itself with the seed of its map holds from the seed on, before any scan
// repeats it: no base is pinned to a seed over a prior map, or to one taken while LOST.
TEST(CompanionWorkerTest, ASeedCarriesWhatTheFrontEndPublishedWithIt)
{
  const auto pinErrorAtSeed = [](bool priorMapActive, bool lost) {
    Producer producer(false);
    auto seed = producer.worker.acquireFeed(CompanionFeedKind::kSeed);
    fillScan(*seed, 0);
    seed->priorMapActive = priorMapActive;
    seed->lost = lost;
    producer.worker.submit(std::move(seed));
    return producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(0)).pin.error;
  };
  EXPECT_EQ(pinErrorAtSeed(false, false), PinError::kNone);
  EXPECT_EQ(pinErrorAtSeed(true, false), PinError::kPriorMapSourceUnknown);
  EXPECT_EQ(pinErrorAtSeed(false, true), PinError::kFrontendLost);
}

// A tracker session that was taken over neither pins nor takes the role back when a request of it arrives
// late, and a request the companion could not grant takes nothing over in the first place.
TEST(CompanionWorkerTest, ATrackerSessionTakenOverNeitherPinsNorTakesTheRoleBack)
{
  Producer producer(true);
  for (int scan = 0; scan <= kSecondPinScan; ++scan) {
    producer.scan(scan);
  }
  const CompanionRequest held = producer.pin(kTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(kFirstPinScan));
  ASSERT_EQ(held.pin.error, PinError::kNone);
  const std::uint8_t freeBefore = producer.worker.status().freePinnedSlots;

  // Behind the front end's history: refused, and the session before keeps its base.
  const CompanionRequest outOfReach =
    producer.pin(kRestartedTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(0) - kScanNs);
  EXPECT_EQ(outOfReach.pin.error, PinError::kTargetBeforeCheckpointHorizon);
  EXPECT_EQ(producer.worker.status().freePinnedSlots, freeBefore);
  EXPECT_EQ(producer.toCurrent(held.pin.receipt.pinHandleId).evidence.availability, Availability::kAvailable);

  const CompanionRequest takeover =
    producer.pin(kRestartedTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(kSecondPinScan));
  ASSERT_EQ(takeover.pin.error, PinError::kNone);
  EXPECT_EQ(producer.worker.status().freePinnedSlots, freeBefore);  // one base went, one came
  EXPECT_NE(producer.toCurrent(held.pin.receipt.pinHandleId).evidence.availability, Availability::kAvailable);

  const CompanionRequest late = producer.pin(kTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(kFirstPinScan));
  EXPECT_EQ(late.pin.error, PinError::kConsumerSuperseded);
  EXPECT_EQ(producer.worker.status().freePinnedSlots, freeBefore);
  producer.scan(kSecondPinScan + 1);
  EXPECT_EQ(producer.toCurrent(takeover.pin.receipt.pinHandleId).evidence.availability, Availability::kAvailable);
}

// A past stamp inside the published checkpoint horizon whose fine IMU prefix has already rolled out of the
// segment ring cannot be reconstructed: a new session asking for it neither releases the active session's
// base nor marks the active session superseded.
TEST(CompanionWorkerTest, AFailedPastPinOfANewSessionLeavesTheActiveSessionIntact)
{
  constexpr int kDenseSubstepsPerScan = 40;
  constexpr std::int64_t kDenseSubstepNs = kScanNs / kDenseSubstepsPerScan;
  constexpr int kDenseScans = 20;
  Producer producer(false);
  producer.scan(0);
  for (int scan = 1; scan <= kDenseScans; ++scan) {
    auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
    fillScan(*feed, scan);
    feed->imu.substeps.resize(kDenseSubstepsPerScan);
    std::int64_t endNs = feed->imu.tStartNs;
    for (ImuSubstepRecord & sub : feed->imu.substeps) {
      endNs += kDenseSubstepNs;
      sub.dtNs = kDenseSubstepNs;
      sub.phiStep = Eigen::MatrixXd::Identity(kDim, kDim);
      sub.qStep = Eigen::MatrixXd::Zero(kDim, kDim);
      sub.bThetaStep.setZero(kDim, 0);
      const EndpointSummary end = endpointAt(endNs);
      sub.pEndOdom = end.pOdomBase;
      sub.qEndOdom = end.qOdomBase;
      sub.timeJacobianEndOdom = end.timeJacobianOdom;
    }
    producer.worker.submit(std::move(feed));
  }
  const CompanionRequest held = producer.pin(kTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(kDenseScans));
  ASSERT_EQ(held.pin.error, PinError::kNone);

  const std::int64_t evictedImuStampNs = producer.worker.status().oldestCheckpointNs + kInsideScanOffsetNs;
  const CompanionRequest unbuilt =
    producer.pin(kRestartedTrackerConsumer, ConsumerRole::kYawTracker, evictedImuStampNs);
  EXPECT_EQ(unbuilt.pin.error, PinError::kTargetBeforeCheckpointHorizon);
  EXPECT_EQ(producer.toCurrent(held.pin.receipt.pinHandleId).evidence.availability, Availability::kAvailable);

  producer.scan(kDenseScans + 1);
  const CompanionRequest nextHeld =
    producer.pin(kTrackerConsumer, ConsumerRole::kYawTracker, scanStampNs(kDenseScans + 1));
  EXPECT_EQ(nextHeld.pin.error, PinError::kNone);
}

TEST(CompanionWorkerTest, LostAndARebuiltMapEndTheEpochAndAreAnnouncedAtOnce)
{
  Producer producer(false, false);
  for (int scan = 0; scan <= kFirstPinScan; ++scan) {
    producer.scan(scan);
  }
  const CompanionRequest base = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(1));
  const CompanionRequest tip = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan));
  ASSERT_EQ(base.pin.error, PinError::kNone);
  ASSERT_EQ(tip.pin.error, PinError::kNone);
  // The producer was not handed the filter's measurement updates: what it exports between two states says so.
  const RelativeEvidenceV2 guarded =
    producer.between(base.pin.receipt.pinHandleId, tip.pin.receipt.pinHandleId).evidence;
  ASSERT_EQ(guarded.availability, Availability::kAvailable);
  EXPECT_EQ(guarded.stochasticRelationship, SourceRelationship::kUnknown);

  producer.scan(kFirstPinScan + 1, true);
  EXPECT_EQ(producer.announced().back().health, FrontendHealth::kLost);
  EXPECT_EQ(producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(kFirstPinScan)).pin.error,
            PinError::kFrontendLost);
  EXPECT_NE(producer.between(base.pin.receipt.pinHandleId, tip.pin.receipt.pinHandleId).evidence.availability,
            Availability::kAvailable);

  producer.announce(CompanionFeedKind::kRecoveryCommitted);
  EXPECT_EQ(producer.announced().back().health, FrontendHealth::kHealthy);
  EXPECT_EQ(producer.announced().back().exportEpoch, 2U);
  producer.scan(kFirstPinScan + 2);
  EXPECT_EQ(producer.worker.status().exportEpoch, 2U);

  producer.announce(CompanionFeedKind::kMapReset);
  EXPECT_EQ(producer.announced().back().health, FrontendHealth::kLost);
  producer.scan(kFirstPinScan + 3);
  const CompanionStatus rebuilt = producer.worker.status();
  EXPECT_EQ(rebuilt.health, FrontendHealth::kHealthy);
  EXPECT_EQ(rebuilt.exportEpoch, 3U);
  EXPECT_EQ(rebuilt.oldestCheckpointNs, scanStampNs(kFirstPinScan + 3));
}

/// The scan's feed for the ledger's columns: the extrinsic moves the live state through every step, the time offset
/// through none, as it moves the endpoints alone; a map write carries the endpoint's own sensitivity.
void fillLedgerScan(CompanionFeed & feed, int scan)
{
  fillScan(feed, scan);
  std::mt19937_64 rng(kSeed + kLedgerSeedOffset + static_cast<std::uint64_t>(scan) * kScanSeedStride);
  for (ImuSubstepRecord & sub : feed.imu.substeps) {
    sub.bThetaStep = Eigen::MatrixXd::Zero(kDim, kLedgerCols);
    sub.bThetaStep.leftCols(kExtrinsicCols) = randomMatrix(rng, kDim, kExtrinsicCols, kTransitionScale);
  }
  feed.write.lWriteTheta.setZero(kPoseTangentDim, kLedgerCols);
  feed.write.lWriteTheta.col(kTimeOffsetCol) = feed.endpoint.timeJacobianOdom;
}

/// A scan of the body at rest where it stood at the end of scan `rest`: the steps change the live state's
/// covariance alone, and the time offset moves no endpoint.
void fillRestScan(CompanionFeed & feed, int scan, int rest)
{
  fillLedgerScan(feed, scan);
  const EndpointSummary still = endpointAt(scanStampNs(rest));
  for (ImuSubstepRecord & sub : feed.imu.substeps) {
    sub.phiStep.setIdentity();
    sub.bThetaStep.setZero();
    sub.pEndOdom = still.pOdomBase;
    sub.qEndOdom = still.qOdomBase;
    sub.timeJacobianEndOdom.setZero();
  }
  feed.endpoint.pOdomBase = still.pOdomBase;
  feed.endpoint.qOdomBase = still.qOdomBase;
  feed.endpoint.timeJacobianOdom.setZero();
  feed.write.positionOdom = still.pOdomBase;
  feed.write.rotationOdom = still.qOdomBase;
  feed.write.lWriteTheta.setZero();
}

Eigen::Matrix3d rotationAt(std::int64_t ns)
{
  return endpointAt(ns).qOdomBase.normalized().toRotationMatrix();
}

/// The relative's attitude block in the earlier pose's body frame from the two poses' blocks in their own:
/// aa - ab R^T - R ab^T + R bb R^T, with R = R_a^T R_b.
Eigen::Matrix3d relativeAttitudeBlock(const Eigen::Matrix3d & aa,
                                      const Eigen::Matrix3d & bb,
                                      const Eigen::Matrix3d & ab,
                                      const Eigen::Matrix3d & rel)
{
  return aa - ab * rel.transpose() - rel * ab.transpose() + rel * bb * rel.transpose();
}

double relativeError(const Eigen::MatrixXd & actual, const Eigen::MatrixXd & expected)
{
  return (actual - expected).cwiseAbs().maxCoeff() / expected.cwiseAbs().maxCoeff();
}

/// A file of this process in the tests' scratch directory: LIO_TEST_TMPDIR, else TMPDIR, else gtest's.
std::string scratchFile(const std::string & name)
{
  const std::string own = std::to_string(::getpid()) + "_" + name;
  for (const char * variable : {"LIO_TEST_TMPDIR", "TMPDIR"}) {
    const char * dir = std::getenv(variable);
    if (dir != nullptr && dir[0] != '\0') {
      return std::string(dir) + "/" + own;
    }
  }
  return ::testing::TempDir() + own;
}

std::vector<std::string> csvFields(const std::string & line)
{
  std::vector<std::string> fields;
  std::stringstream text(line);
  std::string field;
  while (std::getline(text, field, ',')) {
    fields.push_back(field);
  }
  return fields;
}

/// One row of pairwise_1s_cov.csv: its two stamps, status and source_state, and the 54 numbers after map_gen.
struct PairwiseRow
{
  std::int64_t stampANs = 0;
  std::int64_t stampBNs = 0;
  std::string status;
  std::string sourceState;
  std::vector<double> numbers;

  /// A symmetric block from its upper triangle at `at`, or a cross block from nine entries row by row.
  Eigen::Matrix3d upper(std::size_t at) const
  {
    Eigen::Matrix3d m;
    m << numbers[at], numbers[at + 1], numbers[at + 2], numbers[at + 1], numbers[at + 3], numbers[at + 4],
      numbers[at + 2], numbers[at + 4], numbers[at + 5];
    return m;
  }
  Eigen::Matrix3d full(std::size_t at) const
  {
    Eigen::Matrix3d m;
    for (std::size_t row = 0; row < 3; ++row) {
      for (std::size_t col = 0; col < 3; ++col) {
        m(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(col)) = numbers[at + 3 * row + col];
      }
    }
    return m;
  }
};

// Where the blocks start among a row's numbers, in the header's order.
constexpr std::size_t kPaa = 0, kPbb = 6, kPab = 12, kCaa = 21, kCbb = 27, kCab = 33, kSrel = 42, kScal = 48;

struct PairwiseCsv
{
  std::vector<std::string> header;
  std::vector<PairwiseRow> rows;
};

PairwiseCsv readPairwiseCsv(const std::string & path)
{
  constexpr double kNsPerSec = 1e9;
  constexpr std::size_t kFirstNumber = 8;
  PairwiseCsv csv;
  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    return csv;
  }
  csv.header = csvFields(line);
  while (std::getline(in, line)) {
    const std::vector<std::string> fields = csvFields(line);
    PairwiseRow row;
    if (fields.size() != csv.header.size()) {
      ADD_FAILURE() << "a row of " << fields.size() << " fields: " << line;
      continue;
    }
    row.stampANs = std::llround(std::stod(fields[2]) * kNsPerSec);
    row.stampBNs = std::llround(std::stod(fields[3]) * kNsPerSec);
    row.status = fields[4];
    row.sourceState = fields[5];
    for (std::size_t i = kFirstNumber; i < fields.size(); ++i) {
      row.numbers.push_back(std::stod(fields[i]));
    }
    csv.rows.push_back(row);
  }
  return csv;
}

// Under the ledger's seven columns, two endpoints of one pose at rest, of one sensitivity, relate through no
// parameter: the time offset moves neither, and the rest cancels. Under way the time offset's column is the
// relative's derivative along the motion of both ends, J_ab [v_a, R_a w_a; v_b, R_b w_b].
TEST(CompanionWorkerTest, TheTimeOffsetColumnIsTheRelativesDerivativeAlongBothEndsMotion)
{
  constexpr int kLastMovingScan = 6;
  constexpr int kFirstBase = 1;
  constexpr int kSecondBase = 5;
  constexpr int kRestBase = 8;
  constexpr int kLastScan = 14;
  Producer producer(false, ledgerConfig());
  CompanionRequest first;
  CompanionRequest second;
  CompanionRequest rest;
  for (int scan = 0; scan <= kLastScan; ++scan) {
    if (scan <= kLastMovingScan) {
      producer.scanWith(scan, fillLedgerScan);
    } else {
      producer.scanWith(scan, [](CompanionFeed & feed, int index) { fillRestScan(feed, index, kLastMovingScan); });
    }
    if (scan == kFirstBase) {
      first = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(scan));
    } else if (scan == kSecondBase) {
      second = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(scan));
    } else if (scan == kRestBase) {
      rest = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(scan));
    }
  }
  ASSERT_EQ(first.pin.error, PinError::kNone);
  ASSERT_EQ(second.pin.error, PinError::kNone);
  ASSERT_EQ(rest.pin.error, PinError::kNone);

  const RelativeEvidenceV2 still = producer.toCurrent(rest.pin.receipt.pinHandleId).evidence;
  ASSERT_EQ(still.availability, Availability::kAvailable);
  ASSERT_EQ(still.jTheta.cols(), kLedgerCols);
  EXPECT_LT(still.jTheta.cwiseAbs().maxCoeff(), 1e-15);

  const RelativeEvidenceV2 walked =
    producer.between(first.pin.receipt.pinHandleId, second.pin.receipt.pinHandleId).evidence;
  ASSERT_EQ(walked.availability, Availability::kAvailable);
  ASSERT_EQ(walked.jTheta.cols(), kLedgerCols);
  const std::int64_t aNs = scanStampNs(kFirstBase);
  const std::int64_t bNs = scanStampNs(kSecondBase);
  const Eigen::Vector3d velocity(kSpeedMps, 0.0, 0.0);
  const Eigen::Vector3d bodyRate(0.0, 0.0, kYawRateRadps);
  Eigen::Matrix<double, 2 * kPoseTangentDim, 1> ends;
  ends << velocity, rotationAt(aNs) * bodyRate, velocity, rotationAt(bNs) * bodyRate;
  const Eigen::Matrix<double, kPoseTangentDim, 1> expected =
    makeRelativePoseJacobian(rotationAt(aNs), endpointAt(aNs).pOdomBase, endpointAt(bNs).pOdomBase) * ends;
  // At one world velocity and one yaw rate a common shift of both ends leaves the relative attitude and turns the
  // chord between them by the yaw rate: the column's norm is |w| |p_b - p_a|.
  const double chord = kSpeedMps * static_cast<double>(bNs - aNs) * kNsToSec;
  ASSERT_NEAR(expected.norm(), kYawRateRadps * chord, 1e-12);
  EXPECT_LT((walked.jTheta.col(kTimeOffsetCol) - expected).cwiseAbs().maxCoeff(), 1e-12);
  // The extrinsic's columns carry what the steps gave the live state: the cancellation at rest is not of zeros.
  EXPECT_GT(walked.jTheta.leftCols(kExtrinsicCols).cwiseAbs().maxCoeff(), 1e-6);
}

// Each scan the companion follows is related to its checkpoint a second before in pairwise_1s_cov.csv, by the
// worker's own thread and without a slot, so every slot stays the export's consumers'. The poses' blocks are in their
// own body frames and the relative's in the earlier one's, so the relative's follow from the poses' through
// R_a^T R_b; and the relative is the one a consumer whose base was pinned at the checkpoint is given.
TEST(CompanionWorkerTest, ThePairwiseDiagnosticsTakeNoSlotAndGiveWhatAPinnedBaseIsGiven)
{
  constexpr int kScans = 25;
  constexpr int kLagScans = 10;
  const std::string path = scratchFile("pairwise_1s_cov.csv");
  {
    Producer producer(true, ledgerConfig(), path);
    for (int scan = 0; scan < kScans; ++scan) {
      producer.scanWith(scan, fillLedgerScan);
    }
    producer.worker.drainPendingBeforeNextScan();
    const EpochHealthSnapshot health = producer.worker.companion().queryEpochHealth();
    EXPECT_EQ(health.activePinnedSlots, 0U);
    EXPECT_EQ(health.activePinHandles, 0U);
  }  // the worker's thread has ended and the file is closed
  const PairwiseCsv csv = readPairwiseCsv(path);
  std::remove(path.c_str());
  ASSERT_EQ(csv.header, csvFields(fast_lio::kPairwiseCsvHeader));
  ASSERT_EQ(csv.header.size(), 62U);
  ASSERT_EQ(csv.rows.size(), static_cast<std::size_t>(kScans - kLagScans));
  for (const PairwiseRow & row : csv.rows) {
    ASSERT_EQ(row.status, "OK");
    ASSERT_EQ(row.sourceState, "kKnown");
    EXPECT_EQ(row.stampBNs - row.stampANs, kLagScans * kScanNs);
    for (const double number : row.numbers) {
      ASSERT_TRUE(std::isfinite(number)) << row.stampBNs;
    }
    const Eigen::Matrix3d rel = rotationAt(row.stampANs).transpose() * rotationAt(row.stampBNs);
    EXPECT_LT(
      relativeError(row.upper(kSrel), relativeAttitudeBlock(row.upper(kPaa), row.upper(kPbb), row.full(kPab), rel)),
      1e-13)
      << row.stampBNs;
    EXPECT_LT(
      relativeError(row.upper(kScal), relativeAttitudeBlock(row.upper(kCaa), row.upper(kCbb), row.full(kCab), rel)),
      1e-13)
      << row.stampBNs;
  }

  constexpr int kBaseScan = 12;
  constexpr int kLatestScan = kBaseScan + kLagScans;
  Producer pinned(false, ledgerConfig());
  CompanionRequest base;
  for (int scan = 0; scan <= kLatestScan; ++scan) {
    pinned.scanWith(scan, fillLedgerScan);
    if (scan == kBaseScan) {
      base = pinned.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(scan));
    }
  }
  ASSERT_EQ(base.pin.error, PinError::kNone);
  const RelativeEvidenceV2 given = pinned.toCurrent(base.pin.receipt.pinHandleId).evidence;
  ASSERT_EQ(given.availability, Availability::kAvailable);
  const PairwiseRow & row = csv.rows[kLatestScan - kLagScans];
  ASSERT_EQ(row.stampANs, scanStampNs(kBaseScan));
  ASSERT_EQ(row.stampBNs, scanStampNs(kLatestScan));
  EXPECT_LT(relativeError(row.upper(kSrel), given.sigmaStoch.bottomRightCorner<3, 3>()), 1e-13);
  const std::optional<Eigen::MatrixXd> prior = lio_slam_core::ThetaLedgerProvider(calibrationLedger()).priorFor(given);
  ASSERT_TRUE(prior.has_value());
  const Eigen::MatrixXd attitude = given.jTheta.bottomRows<3>();
  EXPECT_LT(relativeError(row.upper(kScal), attitude * *prior * attitude.transpose()), 1e-13);
}

}  // namespace
