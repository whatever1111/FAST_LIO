// The export companion beside the scan thread: what it answers must not depend on whether a thread of its own
// carries the work out, a full queue must cost an epoch and nothing else, and a consumer that takes over a
// single-instance role must find its predecessor's bases gone.

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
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

  Producer(bool threaded,
           const CompanionConfig & cfg,
           const std::string & pairwisePath = {},
           std::optional<lio_slam_core::ThetaLedgerConfig> pairwiseLedger = std::nullopt)
  {
    worker.configure(cfg, kBootId, [this](const CompanionStatus & status) {
      const std::lock_guard<std::mutex> lock(mutex);
      statuses.push_back(status);
    });
    if (!pairwisePath.empty()) {
      EXPECT_TRUE(worker.writePairwiseDiagnostics(pairwisePath, pairwiseLedger.value_or(calibrationLedger())))
        << pairwisePath;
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

constexpr double kSensitivityScale = 1e-3;
constexpr int kRouteA13Cols = 13;
constexpr int kWheelThetaOffset = 7;
constexpr int kWheelThetaCols = 6;

Eigen::MatrixXd randomPsd(std::mt19937_64 & rng, int dim, double scale)
{
  const Eigen::MatrixXd root = randomMatrix(rng, dim, dim, scale);
  return root * root.transpose();
}

CompanionConfig routeA13Config(bool ledgerPresent)
{
  CompanionConfig cfg = config(true);
  cfg.bodyFrameAttitudeError = true;
  Hash256 digest{};
  if (ledgerPresent) {
    EXPECT_TRUE(parseHash256Hex(kLedgerRefTag, digest));
  }

  ThetaColumnGroup extrinsic;
  extrinsic.kind = ThetaGroupKind::kPrimaryLidarImuExtrinsic;
  extrinsic.headIndex = fast_lio::kPrimaryHeadIndex;
  extrinsic.colOffset = 0;
  extrinsic.colDim = kExtrinsicCols;
  extrinsic.calibrationRef = ledgerPresent
                               ? makeLedgerCalibrationRef(ThetaGroupKind::kPrimaryLidarImuExtrinsic, digest)
                               : makeUnconfiguredLidarCalibrationRef(ThetaGroupKind::kPrimaryLidarImuExtrinsic);
  extrinsic.relationship = SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(extrinsic);

  ThetaColumnGroup timeOffset;
  timeOffset.kind = ThetaGroupKind::kHeadTimeOffset;
  timeOffset.headIndex = fast_lio::kPrimaryHeadIndex;
  timeOffset.colOffset = kTimeOffsetCol;
  timeOffset.colDim = 1;
  timeOffset.calibrationRef = ledgerPresent ? makeLedgerCalibrationRef(ThetaGroupKind::kHeadTimeOffset, digest)
                                            : makeUnconfiguredLidarCalibrationRef(ThetaGroupKind::kHeadTimeOffset);
  timeOffset.relationship = SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(timeOffset);

  ThetaColumnGroup wheelRigid;
  wheelRigid.kind = ThetaGroupKind::kWheelRigidExtrinsic;
  wheelRigid.headIndex = 0;
  wheelRigid.colOffset = kWheelThetaOffset;
  wheelRigid.colDim = kWheelThetaCols;
  wheelRigid.calibrationRef = makeUnitWheelCalibrationRef();
  wheelRigid.relationship = SourceRelationship::kProvenIndependent;
  cfg.thetaLayout.push_back(wheelRigid);

  cfg.thetaCols = kRouteA13Cols;
  return cfg;
}

Eigen::Matrix<double, kRouteA13Cols, kRouteA13Cols> routeAThetaPrior13(bool ledgerPresent)
{
  Eigen::Matrix<double, kRouteA13Cols, kRouteA13Cols> cov = Eigen::Matrix<double, kRouteA13Cols, kRouteA13Cols>::Zero();
  if (ledgerPresent) {
    const auto ledger = calibrationLedger();
    constexpr double kRadPerDeg = M_PI / 180.0;
    const double rotRad = ledger.rotSigmaDeg * kRadPerDeg;
    cov.diagonal().head<3>().setConstant(ledger.transSigmaM * ledger.transSigmaM);
    cov.diagonal().segment<3>(3).setConstant(rotRad * rotRad);
    cov(kTimeOffsetCol, kTimeOffsetCol) = ledger.tauSigmaS * ledger.tauSigmaS;
  }
  cov.diagonal().segment<kWheelThetaCols>(kWheelThetaOffset).setConstant(1.0);
  return cov;
}

// Oracle 1 (Carbon §1.4 / Route A §1.3 & §7.1): 3-frame self-map anchor-return with wheel rigid parameter w_0
// (column 7). Frame 1 clones spatial keyframe kappa_a with e_1 = w_0; Frame 2 predicts stochastic eta_2 ~ (0,
// sigma_eta^2) and applies a wheel update (same-sign -> e_2^+ = +w_0, opposite-sign -> e_2^+ = -w_0); Frame 3 predicts
// eta_3 ~ (0, sigma_3^2) and tightly registers against kappa_a (R_L = 1e-12). Verifies exact joint/relative bounds at
// Frame 2 (same-sign [[1,1],[1,1]], opposite-sign relative 4.00 == 4.00) and exact cancellation Delta_13(0,7) == 0,
// P_rep == P_true == 1.00 at Frame 3 across all (sigma_eta^2, sigma_3^2).
TEST(CompanionWorkerRouteATest, Oracle1ThreeFrameSelfMapAnchorReturnClosesWheelRigidSensitivity)
{
  constexpr double kTightLidarVar = 1e-12;
  constexpr double kTightInfo = 1.0 / kTightLidarVar;
  const Eigen::Matrix<double, kRouteA13Cols, kRouteA13Cols> thetaCov = routeAThetaPrior13(false);
  const lio_slam_core::ThetaLedgerProvider ledgerProvider{lio_slam_core::ThetaLedgerConfig{}};

  for (const double sigmaEtaSq : {0.25, 1.0, 10.0}) {
    for (const double sigma3Sq : {0.0, 0.5}) {
      for (const bool oppositeSign : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "sigmaEtaSq=" << sigmaEtaSq << " sigma3Sq=" << sigma3Sq << " oppositeSign=" << oppositeSign);
        // Independent disturbance covariance over [w_0, eta_2, eta_3, n_L].
        Eigen::Matrix4d disturbanceCov = Eigen::Matrix4d::Zero();
        disturbanceCov(0, 0) = 1.0;
        disturbanceCov(1, 1) = sigmaEtaSq;
        disturbanceCov(2, 2) = sigma3Sq;
        disturbanceCov(3, 3) = kTightLidarVar;

        Producer producer(false, routeA13Config(false));

        // Frame 1: live x-error e_1(0) = w_0 (P_LL = 0, J_L(0, 7) = 1), seed & clone spatial keyframe kappa_a.
        Eigen::RowVector4d eLiveTrue(1.0, 0.0, 0.0, 0.0);
        const Eigen::RowVector4d eAnchorTrue = eLiveTrue;
        {
          auto seed = producer.worker.acquireFeed(CompanionFeedKind::kSeed);
          fillRestScan(*seed, 1, 0);
          seed->livePLl.setZero(kDim, kDim);
          seed->resetJL.setZero(kDim, kRouteA13Cols);
          seed->resetJL(0, kWheelThetaOffset) = 1.0;
          seed->prepareWriteTheta(kRouteA13Cols);
          producer.worker.submit(std::move(seed));
        }
        const CompanionRequest pin1 = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(1));
        ASSERT_EQ(pin1.pin.error, PinError::kNone);
        const auto * batch = producer.worker.companion().keyframeManager().lookupWriteBatchShortCov({1, 1, 2});
        ASSERT_NE(batch, nullptr);
        const std::uint16_t anchorSlot = batch->anchorSlot;
        ASSERT_DOUBLE_EQ(
          producer.worker.companion().storage().jB()(SkfPackedUpperStorage::poseOffset(anchorSlot), kWheelThetaOffset),
          1.0);

        // Frame 2: prediction injects eta_2 ~ (0, sigmaEtaSq); oppositeSign flips prior sign before wheel update.
        const double phiSign = oppositeSign ? -1.0 : 1.0;
        const double wheelS = oppositeSign ? 1.0 : -1.0;
        const Eigen::RowVector4d e2MinusTrue = phiSign * eLiveTrue + Eigen::RowVector4d(0.0, 1.0, 0.0, 0.0);
        {
          auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
          fillRestScan(*feed, 2, 0);
          feed->mapWrite = false;
          for (std::size_t s = 0; s < feed->imu.substeps.size(); ++s) {
            auto & sub = feed->imu.substeps[s];
            sub.phiStep.setIdentity(kDim, kDim);
            if (s == 0) {
              sub.phiStep(0, 0) = phiSign;
            }
            sub.qStep.setZero(kDim, kDim);
            sub.qStep(0, 0) = sigmaEtaSq / static_cast<double>(feed->imu.substeps.size());
            sub.bThetaStep.setZero(kDim, kRouteA13Cols);
          }
          // Schmidt-Consider wheel update r_w = e_2^-(0) + wheelS * w_0 (D_13 = phiSign + wheelS == 0).
          const double d13 = phiSign + wheelS;
          ASSERT_DOUBLE_EQ(d13, 0.0);
          const double vCross = sigmaEtaSq + phiSign * d13;
          const double sInnov = sigmaEtaSq + d13 * d13;
          const double kWheel = vCross / sInnov;
          ASSERT_DOUBLE_EQ(kWheel, 1.0);

          feed->hasPostStep = true;
          feed->postTransition = LiveStateMatrix::Identity(kDim, kDim);
          feed->postTransition(0, 0) = 1.0 - kWheel;
          feed->postNoise = LiveStateMatrix::Zero(kDim, kDim);
          feed->postTheta = LiveThetaMatrix::Zero(kDim, kRouteA13Cols);
          feed->postTheta(0, kWheelThetaOffset) = -kWheel * wheelS;
          producer.worker.submit(std::move(feed));

          eLiveTrue = (1.0 - kWheel) * e2MinusTrue - kWheel * Eigen::RowVector4d(wheelS, 0.0, 0.0, 0.0);
        }

        // Frame 2 verification: joint (e_L(0), kappa_a(0)) covariance and exported relative covariance.
        {
          const auto & st = producer.worker.companion().storage();
          const Eigen::Index aOff = SkfPackedUpperStorage::poseOffset(anchorSlot);
          Eigen::Matrix2d jointRep;
          jointRep(0, 0) = st.pLl()(0, 0);
          jointRep(0, 1) = st.pLb()(0, aOff);
          jointRep(1, 0) = st.pLb()(0, aOff);
          jointRep(1, 1) = st.getBbBlock(anchorSlot, anchorSlot)(0, 0);
          Eigen::Matrix<double, 2, kRouteA13Cols> jJoint;
          jJoint.row(0) = st.jL().row(0);
          jJoint.row(1) = st.jB().row(aOff);
          jointRep += jJoint * thetaCov * jJoint.transpose();

          Eigen::Matrix<double, 2, 4> eJointTrue;
          eJointTrue.row(0) = eLiveTrue;
          eJointTrue.row(1) = eAnchorTrue;
          const Eigen::Matrix2d jointTrue = eJointTrue * disturbanceCov * eJointTrue.transpose();
          EXPECT_LT((jointRep - jointTrue).cwiseAbs().maxCoeff(), 1e-14);
          if (!oppositeSign) {
            EXPECT_LT((jointRep - Eigen::Matrix2d::Ones()).cwiseAbs().maxCoeff(), 1e-14);
          }

          const RelativeEvidenceV2 rel12 = producer.toCurrent(pin1.pin.receipt.pinHandleId).evidence;
          ASSERT_EQ(rel12.availability, Availability::kAvailable);
          const auto prior12 = ledgerProvider.priorFor(rel12);
          ASSERT_TRUE(prior12.has_value());
          const SynthesizedRelativeCovariance synth12 = synthesizeRelativeCovariance(rel12, *prior12);
          ASSERT_TRUE(synth12.admissible);
          const Eigen::RowVector4d eRelTrue = eLiveTrue - eAnchorTrue;
          const double varRelTrue = (eRelTrue * disturbanceCov * eRelTrue.transpose())(0, 0);
          if (oppositeSign) {
            EXPECT_DOUBLE_EQ(varRelTrue, 4.0);
            EXPECT_NEAR(synth12.sigmaTotalUpper(0, 0), 4.0, 1e-14);
          } else {
            EXPECT_DOUBLE_EQ(varRelTrue, 0.0);
            EXPECT_NEAR(synth12.sigmaTotalUpper(0, 0), 0.0, 1e-14);
          }
        }

        // Frame 3: prediction injects eta_3 ~ (0, sigma3Sq), then tight LiDAR registration against kappa_a.
        const Eigen::RowVector4d e3MinusTrue = eLiveTrue + Eigen::RowVector4d(0.0, 0.0, 1.0, 0.0);
        lio_slam_core::CollectiveSkfUpdate<6, kDim> lidarSolve;
        {
          fast_lio::ScanBorrowLease lease = producer.worker.acquireScanBorrow();
          ASSERT_NE(lease.companion(), nullptr);
          const auto & st = lease.companion()->storage();
          const Eigen::Index aOff = SkfPackedUpperStorage::poseOffset(anchorSlot);
          SkfPackedUpperStorage::Matrix18d p3Minus = st.pLl();
          p3Minus(0, 0) += sigma3Sq;

          lio_slam_core::HitKeyframePrior prior;
          prior.gamma.assign(1, Matrix6d::Identity());
          prior.liveAnchor = st.pLb().middleCols<kPoseTangentDim>(aOff);
          prior.anchor = st.getBbBlock(anchorSlot, anchorSlot);
          prior.thetaCov = thetaCov;
          prior.liveTheta = st.jL();
          prior.poseTheta = Eigen::MatrixXd::Zero(kPoseTangentDim, kRouteA13Cols);
          prior.anchorTheta = st.jB().middleRows<kPoseTangentDim>(aOff);

          lio_slam_core::SaturatedLidarNormalEquations<6> eq;
          eq.G.setZero();
          eq.G(0, 0) = kTightInfo;
          eq.b.setZero();
          eq.hit_slots.assign(1, anchorSlot);
          eq.slot_G.assign(1, eq.G);

          const SkfPackedUpperStorage::Matrix18d identity = SkfPackedUpperStorage::Matrix18d::Identity();
          lio_slam_core::solveCollectiveGain(p3Minus, prior, eq, identity, nullptr, lidarSolve);
          lio_slam_core::closeCollectiveWitness(identity, lidarSolve);
          lease.release();

          const auto whitened = lio_slam_core::whitenLidarStatistic(eq);
          ASSERT_NEAR(
            (whitened.modes * prior.liveTheta.topRows<kPoseTangentDim>()).col(kWheelThetaOffset).cwiseAbs().maxCoeff(),
            std::sqrt(kTightInfo),
            1e-6);
          if (!oppositeSign) {
            EXPECT_DOUBLE_EQ(lidarSolve.deltaTheta(0, kWheelThetaOffset), 0.0);
            EXPECT_DOUBLE_EQ(lidarSolve.deltaTheta.col(kWheelThetaOffset).cwiseAbs().maxCoeff(), 0.0);
          } else {
            EXPECT_NEAR(
              lidarSolve.deltaTheta.col(kWheelThetaOffset).cwiseAbs().maxCoeff(), 2.0 * std::sqrt(kTightInfo), 1e-6);
          }

          auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
          fillRestScan(*feed, 3, 0);
          feed->mapWrite = false;
          for (auto & sub : feed->imu.substeps) {
            sub.phiStep.setIdentity(kDim, kDim);
            sub.qStep.setZero(kDim, kDim);
            sub.qStep(0, 0) = sigma3Sq / static_cast<double>(feed->imu.substeps.size());
            sub.bThetaStep.setZero(kDim, kRouteA13Cols);
          }
          feed->hasLidarUpdate = true;
          feed->lidarUpdate.aTop18 = lidarSolve.aTop18;
          feed->lidarUpdate.qKTop18 = lidarSolve.qKTop18;
          feed->lidarUpdate.hitSlots.assign(1, anchorSlot);
          feed->prepareWitnessGain(1);
          feed->lidarUpdate.wTop18 = lidarSolve.wTop18.leftCols<kPoseTangentDim>();
          feed->prepareWitnessTheta(kRouteA13Cols);
          producer.worker.submit(std::move(feed));

          const double kX = lidarSolve.kActive(0, 0);
          eLiveTrue = (1.0 - kX) * e3MinusTrue + kX * eAnchorTrue - kX * Eigen::RowVector4d(0.0, 0.0, 0.0, 1.0);
        }

        const auto & st3 = producer.worker.companion().storage();
        const double p3RepTotal = st3.pLl()(0, 0) + (st3.jL().row(0) * thetaCov * st3.jL().row(0).transpose())(0, 0);
        const double p3True = (eLiveTrue * disturbanceCov * eLiveTrue.transpose())(0, 0);
        if (!oppositeSign) {
          EXPECT_LT(std::abs(st3.jL()(0, kWheelThetaOffset) - 1.0), 1e-14);
          EXPECT_LT(std::abs(p3RepTotal - 1.0), 1e-11);
          EXPECT_LT(std::abs(p3RepTotal - p3True), 1e-14);
        } else {
          EXPECT_LT(std::abs(p3RepTotal - p3True), 1e-11);
        }
      }
    }
  }
}

// Oracle 3 part 2 (Route A §2.1 & §7.3): pre-LiDAR rank-2 singular scan-hole velocity clamp via
// CompanionFeed::hasPreStep does NOT increment exportEpoch, preserves all spatial keyframes, and maintains < 1e-14
// covariance and sensitivity gap against both the main filter and an independent full-state augmented reference.
TEST(CompanionWorkerRouteATest, Oracle3PreStepRankTwoScanHoleClampPreservesEpochKeyframesAndExactness)
{
  constexpr int kTotalScans = 8;
  constexpr int kClampScan = 5;
  const Eigen::Matrix<double, kRouteA13Cols, kRouteA13Cols> thetaCov = routeAThetaPrior13(true);

  for (const bool threaded : {false, true}) {
    SCOPED_TRACE(threaded);
    Producer producer(threaded, routeA13Config(true));
    std::mt19937_64 rng(kSeed + 303U);

    SkfPackedUpperStorage::Matrix18d filterP =
      kInitialVariance * SkfPackedUpperStorage::Matrix18d::Identity() + randomPsd(rng, kDim, 2e-4);
    Eigen::Matrix<double, kDim, kRouteA13Cols> filterJ = randomMatrix(rng, kDim, kRouteA13Cols, kSensitivityScale);

    // Independent full joint stochastic covariance (18 + 6*M) and 13D sensitivity (18 + 6*M) x 13.
    Eigen::MatrixXd augP = filterP;
    Eigen::MatrixXd augJ = filterJ;
    std::vector<std::uint16_t> activeAnchors;

    // Scan 0 seed.
    {
      auto seed = producer.worker.acquireFeed(CompanionFeedKind::kSeed);
      fillScan(*seed, 0);
      seed->fBase.setZero(kPoseTangentDim, kDim);
      seed->fBase.block<3, 3>(0, 0).setIdentity();
      seed->fBase.block<3, 3>(3, 3) = seed->endpoint.qOdomBase.toRotationMatrix();
      seed->livePLl = filterP;
      seed->resetJL = filterJ;
      seed->write.fWriteClone = seed->fBase;
      seed->prepareWriteTheta(kRouteA13Cols);
      seed->write.lWriteTheta.leftCols<kExtrinsicCols>() =
        randomMatrix(rng, kPoseTangentDim, kExtrinsicCols, kSensitivityScale);
      seed->write.lWriteTheta.col(kTimeOffsetCol) = seed->endpoint.timeJacobianOdom;
      const Eigen::MatrixXd fClone = seed->write.fWriteClone;
      const Eigen::MatrixXd lClone = seed->write.lWriteTheta;
      producer.worker.submit(std::move(seed));
      producer.worker.drainPendingBeforeNextScan();

      const auto * batch = producer.worker.companion().keyframeManager().lookupWriteBatchShortCov({0, 1, 2});
      ASSERT_NE(batch, nullptr);
      activeAnchors.push_back(batch->anchorSlot);

      Eigen::MatrixXd nextP = Eigen::MatrixXd::Zero(kDim + 6, kDim + 6);
      nextP.topLeftCorner(kDim, kDim) = augP;
      nextP.topRightCorner(kDim, 6) = augP * fClone.transpose();
      nextP.bottomLeftCorner(6, kDim) = fClone * augP;
      nextP.bottomRightCorner(6, 6) = fClone * augP * fClone.transpose();
      augP = nextP;
      Eigen::MatrixXd nextJ(kDim + 6, kRouteA13Cols);
      nextJ.topRows(kDim) = augJ;
      nextJ.bottomRows(6) = fClone * augJ + lClone;
      augJ = nextJ;
    }

    std::size_t anchorsBeforeClamp = 0;
    for (int scan = 1; scan < kTotalScans; ++scan) {
      auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
      fillScan(*feed, scan);
      feed->fBase.setZero(kPoseTangentDim, kDim);
      feed->fBase.block<3, 3>(0, 0).setIdentity();
      feed->fBase.block<3, 3>(3, 3) = feed->endpoint.qOdomBase.toRotationMatrix();
      feed->write.fWriteClone = feed->fBase;

      SkfPackedUpperStorage::Matrix18d phiImu = SkfPackedUpperStorage::Matrix18d::Identity();
      for (auto & sub : feed->imu.substeps) {
        sub.bThetaStep.setZero(kDim, kRouteA13Cols);
        filterP = 0.5 * ((sub.phiStep * filterP * sub.phiStep.transpose()) +
                         (sub.phiStep * filterP * sub.phiStep.transpose()).transpose()) +
                  sub.qStep;
        filterJ = (sub.phiStep * filterJ).eval();
        phiImu = (sub.phiStep * phiImu).eval();

        const Eigen::Index mCols = augP.cols() - kDim;
        augP.topLeftCorner(kDim, kDim) = filterP;
        if (mCols > 0) {
          augP.topRightCorner(kDim, mCols) = (sub.phiStep * augP.topRightCorner(kDim, mCols)).eval();
          augP.bottomLeftCorner(mCols, kDim) = augP.topRightCorner(kDim, mCols).transpose();
        }
        augJ.topRows(kDim) = filterJ;
      }

      SkfPackedUpperStorage::Matrix18d preA = SkfPackedUpperStorage::Matrix18d::Identity();
      Eigen::Matrix<double, kDim, kRouteA13Cols> preB = Eigen::Matrix<double, kDim, kRouteA13Cols>::Zero();
      if (scan == kClampScan) {
        anchorsBeforeClamp = activeAnchors.size();
        ASSERT_GE(anchorsBeforeClamp, 3U);
        const Eigen::Vector3d dHat = Eigen::Vector3d(1.0, 1.0, 1.0).normalized();
        constexpr double kDvMax = 0.4;
        constexpr double kSigmaGuard = 0.05;
        preA.block<3, 3>(6, 6) = kDvMax * (Eigen::Matrix3d::Identity() - dHat * dHat.transpose());
        SkfPackedUpperStorage::Matrix18d preQ = SkfPackedUpperStorage::Matrix18d::Zero();
        preQ.block<3, 3>(6, 6) =
          (kDvMax * kDvMax) * (dHat * dHat.transpose()) + (kSigmaGuard * kSigmaGuard) * Eigen::Matrix3d::Identity();
        EXPECT_LE(preA.cwiseAbs().rowwise().sum().maxCoeff(), 2.0);
        const Eigen::SelfAdjointEigenSolver<SkfPackedUpperStorage::Matrix18d> eigQ(preQ);
        EXPECT_GE(eigQ.eigenvalues().minCoeff(), -1e-16);

        feed->hasPreStep = true;
        feed->preTransition = preA;
        feed->preNoise = preQ;
        feed->preTheta = preB;

        filterP = 0.5 * ((preA * filterP * preA.transpose()) + (preA * filterP * preA.transpose()).transpose()) + preQ;
        filterJ = (preA * filterJ + preB).eval();
        const Eigen::Index mCols = augP.cols() - kDim;
        augP.topLeftCorner(kDim, kDim) = filterP;
        if (mCols > 0) {
          augP.topRightCorner(kDim, mCols) = (preA * augP.topRightCorner(kDim, mCols)).eval();
          augP.bottomLeftCorner(mCols, kDim) = augP.topRightCorner(kDim, mCols).transpose();
        }
        augJ.topRows(kDim) = filterJ;
      }

      // Borrow companion keyframes across (preA * phiImu, preB), solve LiDAR update against all active keyframes.
      {
        fast_lio::ScanBorrowLease lease = producer.worker.acquireScanBorrow();
        ASSERT_NE(lease.companion(), nullptr);
        const auto & st = lease.companion()->storage();
        const SkfPackedUpperStorage::Matrix18d scanTransition = preA * phiImu;
        const auto hits = activeAnchors.size();
        lio_slam_core::HitKeyframePrior prior;
        prior.gamma.assign(hits, Matrix6d::Identity());
        prior.prepareAnchorBlocks(kDim, static_cast<Eigen::Index>(6 * hits));
        prior.prepareAnchorSensitivity(static_cast<Eigen::Index>(6 * hits), kRouteA13Cols);
        for (std::size_t r = 0; r < hits; ++r) {
          const std::uint16_t slotR = activeAnchors[r];
          prior.liveAnchor.middleCols<6>(static_cast<Eigen::Index>(6 * r)) =
            scanTransition * st.pLb().middleCols<6>(SkfPackedUpperStorage::poseOffset(slotR));
          prior.anchorTheta.middleRows<6>(static_cast<Eigen::Index>(6 * r)) =
            st.jB().middleRows<6>(SkfPackedUpperStorage::poseOffset(slotR));
          for (std::size_t c = r; c < hits; ++c) {
            prior.anchor.block<6, 6>(static_cast<Eigen::Index>(6 * r), static_cast<Eigen::Index>(6 * c)) =
              st.getBbBlock(slotR, activeAnchors[c]);
          }
        }
        prior.thetaCov = thetaCov;
        prior.liveTheta = scanTransition * st.jL() + preB;
        const Eigen::Matrix<double, 6, 7> poseCal = randomMatrix(rng, 6, 7, kSensitivityScale);
        prior.poseTheta = Eigen::MatrixXd::Zero(6, kRouteA13Cols);
        prior.poseTheta.leftCols<7>() = poseCal;

        lio_slam_core::SaturatedLidarNormalEquations<6> eq;
        eq.G = 25.0 * Matrix6d::Identity() + randomPsd(rng, 6, 5.0);
        eq.b = randomMatrix(rng, 6, 1, 2.0);
        eq.hit_slots = activeAnchors;
        eq.slot_G.assign(hits, (1.0 / static_cast<double>(hits)) * eq.G);

        const SkfPackedUpperStorage::Matrix18d identity = SkfPackedUpperStorage::Matrix18d::Identity();
        lio_slam_core::CollectiveSkfUpdate<6, kDim> update;
        lio_slam_core::solveCollectiveGain(filterP, prior, eq, identity, nullptr, update);
        lio_slam_core::closeCollectiveWitness(identity, update);
        lease.release();

        filterP = lio_slam_core::collectivePosterior(filterP, identity, update);
        filterJ = (prior.liveTheta - update.gain * update.deltaTheta).eval();

        const Eigen::Index mCols = static_cast<Eigen::Index>(6 * hits);
        Eigen::MatrixXd fAug = Eigen::MatrixXd::Identity(kDim + mCols, kDim + mCols);
        fAug.topLeftCorner(kDim, kDim) = update.aTop18;
        fAug.topRightCorner(kDim, mCols) = -update.wTop18.leftCols(mCols);
        Eigen::MatrixXd qAug = Eigen::MatrixXd::Zero(kDim + mCols, kDim + mCols);
        qAug.topLeftCorner(kDim, kDim) = update.qKTop18;
        augP = 0.5 * ((fAug * augP * fAug.transpose()) + (fAug * augP * fAug.transpose()).transpose()) + qAug;
        Eigen::Matrix<double, kDim, kRouteA13Cols> cTheta = Eigen::Matrix<double, kDim, kRouteA13Cols>::Zero();
        cTheta.leftCols<7>() = update.resetGain * poseCal;
        augJ.topRows(kDim) =
          update.aTop18 * augJ.topRows(kDim) - cTheta - update.wTop18.leftCols(mCols) * augJ.bottomRows(mCols);

        feed->hasLidarUpdate = true;
        feed->lidarUpdate.aTop18 = update.aTop18;
        feed->lidarUpdate.qKTop18 = update.qKTop18;
        feed->lidarUpdate.hitSlots = activeAnchors;
        feed->prepareWitnessGain(hits);
        feed->lidarUpdate.wTop18 = update.wTop18.leftCols(mCols);
        feed->prepareWitnessTheta(kRouteA13Cols);
        feed->lidarUpdate.cThetaTop18 = cTheta;
      }

      // Post-LiDAR wheel step injecting cols 7..12.
      {
        const SkfPackedUpperStorage::Matrix18d postA =
          0.98 * SkfPackedUpperStorage::Matrix18d::Identity() + randomMatrix(rng, kDim, kDim, 1e-3);
        const SkfPackedUpperStorage::Matrix18d postQ = randomPsd(rng, kDim, kProcessNoiseScale);
        Eigen::Matrix<double, kDim, kRouteA13Cols> postB = Eigen::Matrix<double, kDim, kRouteA13Cols>::Zero();
        postB.rightCols<kWheelThetaCols>() = randomMatrix(rng, kDim, kWheelThetaCols, kSensitivityScale);

        feed->hasPostStep = true;
        feed->postTransition = postA;
        feed->postNoise = postQ;
        feed->postTheta = postB;

        filterP =
          0.5 * ((postA * filterP * postA.transpose()) + (postA * filterP * postA.transpose()).transpose()) + postQ;
        filterJ = (postA * filterJ + postB).eval();
        const Eigen::Index mCols = augP.cols() - kDim;
        augP.topLeftCorner(kDim, kDim) = filterP;
        if (mCols > 0) {
          augP.topRightCorner(kDim, mCols) = (postA * augP.topRightCorner(kDim, mCols)).eval();
          augP.bottomLeftCorner(mCols, kDim) = augP.topRightCorner(kDim, mCols).transpose();
        }
        augJ.topRows(kDim) = filterJ;
      }

      feed->mapWrite = (scan != kClampScan);
      feed->prepareWriteTheta(kRouteA13Cols);
      if (feed->mapWrite) {
        feed->write.lWriteTheta.leftCols<kExtrinsicCols>() =
          randomMatrix(rng, kPoseTangentDim, kExtrinsicCols, kSensitivityScale);
        feed->write.lWriteTheta.col(kTimeOffsetCol) = feed->endpoint.timeJacobianOdom;
      }
      const Eigen::MatrixXd fClone = feed->write.fWriteClone;
      const Eigen::MatrixXd lClone = feed->write.lWriteTheta;
      const std::size_t prevAnchorCount = producer.worker.companion().keyframeManager().activeAnchorCount();

      producer.worker.submit(std::move(feed));
      producer.worker.drainPendingBeforeNextScan();

      // Hard assertions: exportEpoch stays 1, keyframes preserved, < 1e-14 covariance & sensitivity gap.
      EXPECT_EQ(producer.worker.status().exportEpoch, 1U) << "scan " << scan;
      const auto & comp = producer.worker.companion();
      if (scan == kClampScan) {
        EXPECT_EQ(comp.keyframeManager().activeAnchorCount(), anchorsBeforeClamp);
      } else if (comp.keyframeManager().activeAnchorCount() > prevAnchorCount) {
        const auto * batch = comp.keyframeManager().lookupWriteBatchShortCov({static_cast<std::uint64_t>(scan), 1, 2});
        ASSERT_NE(batch, nullptr);
        activeAnchors.push_back(batch->anchorSlot);
        const Eigen::Index oldDim = augP.cols();
        Eigen::MatrixXd nextP = Eigen::MatrixXd::Zero(oldDim + 6, oldDim + 6);
        nextP.topLeftCorner(oldDim, oldDim) = augP;
        const Eigen::MatrixXd cross = fClone * augP.topRows(kDim);
        nextP.bottomLeftCorner(6, oldDim) = cross;
        nextP.topRightCorner(oldDim, 6) = cross.transpose();
        nextP.bottomRightCorner(6, 6) = fClone * augP.topLeftCorner(kDim, kDim) * fClone.transpose();
        augP = nextP;
        Eigen::MatrixXd nextJ(oldDim + 6, kRouteA13Cols);
        nextJ.topRows(oldDim) = augJ;
        nextJ.bottomRows(6) = fClone * augJ.topRows(kDim) + lClone;
        augJ = nextJ;
      }

      const double covGap = (comp.liveCovariance() - filterP).cwiseAbs().maxCoeff();
      const double jGap = (comp.storage().jL() - filterJ).cwiseAbs().maxCoeff();
      EXPECT_LT(covGap, 1e-14) << "scan " << scan;
      EXPECT_LT(jGap, 1e-14) << "scan " << scan;
      for (std::size_t r = 0; r < activeAnchors.size(); ++r) {
        const Eigen::Index off = SkfPackedUpperStorage::poseOffset(activeAnchors[r]);
        EXPECT_LT(
          (comp.storage().pLb().middleCols<6>(off) - augP.block(0, kDim + static_cast<Eigen::Index>(6 * r), kDim, 6))
            .cwiseAbs()
            .maxCoeff(),
          1e-14)
          << "scan " << scan << " anchor " << r;
        EXPECT_LT((comp.storage().jB().middleRows<6>(off) - augJ.middleRows<6>(kDim + static_cast<Eigen::Index>(6 * r)))
                    .cwiseAbs()
                    .maxCoeff(),
                  1e-14)
          << "scan " << scan << " anchor " << r;
      }
    }
    EXPECT_GT(activeAnchors.size(), anchorsBeforeClamp);
  }
}

void fillRouteA13Scan(CompanionFeed & feed, int scan, bool ledgerPresent)
{
  fillScan(feed, scan);
  std::mt19937_64 rng(kSeed + 77777U + static_cast<std::uint64_t>(scan) * kScanSeedStride);
  feed.fBase.setZero(kPoseTangentDim, kDim);
  feed.fBase.block<3, 3>(0, 0).setIdentity();
  feed.fBase.block<3, 3>(3, 3) = feed.endpoint.qOdomBase.toRotationMatrix();
  feed.write.fWriteClone = feed.fBase;
  for (ImuSubstepRecord & sub : feed.imu.substeps) {
    sub.bThetaStep.setZero(kDim, kRouteA13Cols);
  }
  feed.resetJL.setZero(kDim, kRouteA13Cols);
  feed.prepareWriteTheta(kRouteA13Cols);
  if (ledgerPresent) {
    feed.write.lWriteTheta.leftCols<kExtrinsicCols>() =
      randomMatrix(rng, kPoseTangentDim, kExtrinsicCols, kSensitivityScale);
    feed.write.lWriteTheta.col(kTimeOffsetCol) = feed.endpoint.timeJacobianOdom;
  }

  if (scan > 0) {
    feed.hasLidarUpdate = true;
    feed.lidarUpdate.aTop18 = 0.95 * SkfPackedUpperStorage::Matrix18d::Identity() + randomMatrix(rng, kDim, kDim, 2e-3);
    feed.lidarUpdate.qKTop18 = randomPsd(rng, kDim, kProcessNoiseScale);
    feed.lidarUpdate.hitSlots.clear();
    feed.prepareWitnessGain(0);
    feed.prepareWitnessTheta(kRouteA13Cols);
    if (ledgerPresent) {
      feed.lidarUpdate.cThetaTop18.leftCols<kExtrinsicCols + 1>() =
        randomMatrix(rng, kDim, kExtrinsicCols + 1, kSensitivityScale);
    }

    feed.hasPostStep = true;
    feed.postTransition = 0.97 * SkfPackedUpperStorage::Matrix18d::Identity() + randomMatrix(rng, kDim, kDim, 2e-3);
    feed.postNoise = randomPsd(rng, kDim, kProcessNoiseScale);
    feed.postTheta = LiveThetaMatrix::Zero(kDim, kRouteA13Cols);
    feed.postTheta.rightCols<kWheelThetaCols>() = randomMatrix(rng, kDim, kWheelThetaCols, 5e-3);
  }
}

// Oracle 5 part 2 (Route A §7.5): 25-frame 13D CompanionAsyncWorker with pairwise_1s_cov.csv enabled, verifying OK
// status, zero NaN across all 54 numeric columns, and < 1e-13 match of scal_* against ThetaLedgerProvider +
// synthesizeRelativeCovariance for BOTH ledger.present == true and ledger.present == false.
TEST(CompanionWorkerRouteATest, Oracle5ThirteenColumnPairwiseCsvMatchesSynthesizedPriorWithAndWithoutLedger)
{
  constexpr int kScans = 25;
  constexpr int kLagScans = 10;
  constexpr int kBaseScan = 12;
  constexpr int kLatestScan = kBaseScan + kLagScans;

  for (const bool ledgerPresent : {true, false}) {
    SCOPED_TRACE(ledgerPresent);
    const lio_slam_core::ThetaLedgerConfig ledger =
      ledgerPresent ? calibrationLedger() : lio_slam_core::ThetaLedgerConfig{};
    const CompanionConfig cfg = routeA13Config(ledgerPresent);
    ASSERT_EQ(validateThetaLayout(cfg.thetaCols, cfg.thetaLayout), ValidateStatus::kOk);

    const std::string path = scratchFile(ledgerPresent ? "pairwise_13d_ledger.csv" : "pairwise_13d_no_ledger.csv");
    {
      Producer producer(true, cfg, path, ledger);
      for (int scan = 0; scan < kScans; ++scan) {
        producer.scanWith(
          scan, [ledgerPresent](CompanionFeed & feed, int idx) { fillRouteA13Scan(feed, idx, ledgerPresent); });
      }
      producer.worker.drainPendingBeforeNextScan();
      const EpochHealthSnapshot health = producer.worker.companion().queryEpochHealth();
      EXPECT_EQ(health.activePinnedSlots, 0U);
      EXPECT_EQ(health.activePinHandles, 0U);
    }

    const PairwiseCsv csv = readPairwiseCsv(path);
    std::remove(path.c_str());
    ASSERT_EQ(csv.header, csvFields(fast_lio::kPairwiseCsvHeader));
    ASSERT_EQ(csv.header.size(), 62U);
    ASSERT_EQ(csv.rows.size(), static_cast<std::size_t>(kScans - kLagScans));
    for (const PairwiseRow & row : csv.rows) {
      ASSERT_EQ(row.status, "OK");
      ASSERT_EQ(row.sourceState, "kKnown");
      EXPECT_EQ(row.stampBNs - row.stampANs, kLagScans * kScanNs);
      ASSERT_EQ(row.numbers.size(), static_cast<std::size_t>(fast_lio::kPairwiseCsvNumbers));
      for (const double number : row.numbers) {
        ASSERT_TRUE(std::isfinite(number)) << row.stampBNs;
      }
      EXPECT_GT(row.upper(kScal).cwiseAbs().maxCoeff(), 1e-8) << row.stampBNs;
      const Eigen::Matrix3d rel = rotationAt(row.stampANs).transpose() * rotationAt(row.stampBNs);
      EXPECT_LT(
        relativeError(row.upper(kSrel), relativeAttitudeBlock(row.upper(kPaa), row.upper(kPbb), row.full(kPab), rel)),
        1e-13);
      EXPECT_LT(
        relativeError(row.upper(kScal), relativeAttitudeBlock(row.upper(kCaa), row.upper(kCbb), row.full(kCab), rel)),
        1e-13);
    }

    Producer pinned(false, cfg);
    CompanionRequest base;
    for (int scan = 0; scan <= kLatestScan; ++scan) {
      pinned.scanWith(scan,
                      [ledgerPresent](CompanionFeed & feed, int idx) { fillRouteA13Scan(feed, idx, ledgerPresent); });
      if (scan == kBaseScan) {
        base = pinned.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(scan));
      }
    }
    ASSERT_EQ(base.pin.error, PinError::kNone);
    const RelativeEvidenceV2 given = pinned.toCurrent(base.pin.receipt.pinHandleId).evidence;
    ASSERT_EQ(given.availability, Availability::kAvailable);
    ASSERT_EQ(validateRelativeEvidenceV2(given), ValidateStatus::kOk);
    ASSERT_EQ(given.thetaCols, kRouteA13Cols);
    ASSERT_EQ(given.thetaLayout.size(), 3U);
    if (ledgerPresent) {
      EXPECT_GT(given.jTheta.leftCols<kExtrinsicCols>().cwiseAbs().maxCoeff(), 1e-5);
      EXPECT_GT(given.jTheta.col(kTimeOffsetCol).cwiseAbs().maxCoeff(), 1e-5);
    } else {
      EXPECT_TRUE(given.jTheta.leftCols<kExtrinsicCols + 1>().isZero(0.0));
    }
    EXPECT_GT(given.jTheta.rightCols<kWheelThetaCols>().cwiseAbs().maxCoeff(), 1e-5);

    const std::optional<Eigen::MatrixXd> prior = lio_slam_core::ThetaLedgerProvider(ledger).priorFor(given);
    ASSERT_TRUE(prior.has_value());
    const SynthesizedRelativeCovariance synth = synthesizeRelativeCovariance(given, *prior);
    EXPECT_TRUE(synth.admissible);
    const PairwiseRow & row = csv.rows[kLatestScan - kLagScans];
    ASSERT_EQ(row.stampANs, scanStampNs(kBaseScan));
    ASSERT_EQ(row.stampBNs, scanStampNs(kLatestScan));
    EXPECT_LT(relativeError(row.upper(kSrel), given.sigmaStoch.bottomRightCorner<3, 3>()), 1e-13);
    const Eigen::MatrixXd attitude = given.jTheta.bottomRows<3>();
    EXPECT_LT(relativeError(row.upper(kScal), attitude * (*prior) * attitude.transpose()), 1e-13);
  }
}

// Astra P2-02 regression: same prior e_2^- = w_0 + eta_2 (phiSign = +1) with flipped wheel direct term (wheelS = +1),
// giving D = 2, K = (q + 2)/(q + 4), and Frame 2 relative variance 4 K^2 + q (1 - K)^2 (= 1.60 at q = 1.0), plus
// exact Frame 3 posterior match under finite LiDAR noise R_L = 0.25.
TEST(CompanionWorkerRouteATest, P2_02_Oracle1SamePriorFlippedWheelSignMatchesExactPosterior)
{
  constexpr double kQ = 1.0;
  constexpr double kSigma3Sq = 0.5;
  constexpr double kFiniteLidarVar = 0.25;
  constexpr double kFiniteInfo = 1.0 / kFiniteLidarVar;
  const Eigen::Matrix<double, kRouteA13Cols, kRouteA13Cols> thetaCov = routeAThetaPrior13(false);
  const lio_slam_core::ThetaLedgerProvider ledgerProvider{lio_slam_core::ThetaLedgerConfig{}};

  // Independent disturbances [w_0, eta_2, eta_3, n_L].
  Eigen::Matrix4d disturbanceCov = Eigen::Matrix4d::Zero();
  disturbanceCov(0, 0) = 1.0;
  disturbanceCov(1, 1) = kQ;
  disturbanceCov(2, 2) = kSigma3Sq;
  disturbanceCov(3, 3) = kFiniteLidarVar;

  Producer producer(false, routeA13Config(false));
  Eigen::RowVector4d eLiveTrue(1.0, 0.0, 0.0, 0.0);
  const Eigen::RowVector4d eAnchorTrue = eLiveTrue;
  {
    auto seed = producer.worker.acquireFeed(CompanionFeedKind::kSeed);
    fillRestScan(*seed, 1, 0);
    seed->livePLl.setZero(kDim, kDim);
    seed->resetJL.setZero(kDim, kRouteA13Cols);
    seed->resetJL(0, kWheelThetaOffset) = 1.0;
    seed->prepareWriteTheta(kRouteA13Cols);
    producer.worker.submit(std::move(seed));
  }
  const CompanionRequest pin1 = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(1));
  ASSERT_EQ(pin1.pin.error, PinError::kNone);
  const auto * batch = producer.worker.companion().keyframeManager().lookupWriteBatchShortCov({1, 1, 2});
  ASSERT_NE(batch, nullptr);
  const std::uint16_t anchorSlot = batch->anchorSlot;

  // Frame 2: same prior e_2^- = +w_0 + eta_2 (phiSign = +1), flipped wheel sign S = +1 -> D = 2, K = (q+2)/(q+4) = 0.6.
  const Eigen::RowVector4d e2MinusTrue = eLiveTrue + Eigen::RowVector4d(0.0, 1.0, 0.0, 0.0);
  constexpr double kWheelS = 1.0;
  constexpr double kD = 1.0 + kWheelS;
  constexpr double kWheel = (kQ + 1.0 * kD) / (kQ + kD * kD);
  ASSERT_NEAR(kWheel, 0.6, 1e-15);
  {
    auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
    fillRestScan(*feed, 2, 0);
    feed->mapWrite = false;
    for (auto & sub : feed->imu.substeps) {
      sub.phiStep.setIdentity(kDim, kDim);
      sub.qStep.setZero(kDim, kDim);
      sub.qStep(0, 0) = kQ / static_cast<double>(feed->imu.substeps.size());
      sub.bThetaStep.setZero(kDim, kRouteA13Cols);
    }
    feed->hasPostStep = true;
    feed->postTransition = LiveStateMatrix::Identity(kDim, kDim);
    feed->postTransition(0, 0) = 1.0 - kWheel;
    feed->postNoise = LiveStateMatrix::Zero(kDim, kDim);
    feed->postTheta = LiveThetaMatrix::Zero(kDim, kRouteA13Cols);
    feed->postTheta(0, kWheelThetaOffset) = -kWheel * kWheelS;
    producer.worker.submit(std::move(feed));
    eLiveTrue = (1.0 - kWheel) * e2MinusTrue - kWheel * Eigen::RowVector4d(kWheelS, 0.0, 0.0, 0.0);
  }
  {
    const RelativeEvidenceV2 rel12 = producer.toCurrent(pin1.pin.receipt.pinHandleId).evidence;
    ASSERT_EQ(rel12.availability, Availability::kAvailable);
    const auto prior12 = ledgerProvider.priorFor(rel12);
    ASSERT_TRUE(prior12.has_value());
    const SynthesizedRelativeCovariance synth12 = synthesizeRelativeCovariance(rel12, *prior12);
    ASSERT_TRUE(synth12.admissible);
    const Eigen::RowVector4d eRelTrue = eLiveTrue - eAnchorTrue;
    const double varRelTrue = (eRelTrue * disturbanceCov * eRelTrue.transpose())(0, 0);
    EXPECT_NEAR(varRelTrue, 1.60, 1e-15);
    EXPECT_NEAR(synth12.sigmaTotalUpper(0, 0), 1.60, 1e-14);
  }

  // Frame 3: finite LiDAR noise R_L = 0.25 against kappa_a -> exact match to true posterior.
  const Eigen::RowVector4d e3MinusTrue = eLiveTrue + Eigen::RowVector4d(0.0, 0.0, 1.0, 0.0);
  lio_slam_core::CollectiveSkfUpdate<6, kDim> lidarSolve;
  {
    fast_lio::ScanBorrowLease lease = producer.worker.acquireScanBorrow();
    ASSERT_NE(lease.companion(), nullptr);
    const auto & st = lease.companion()->storage();
    const Eigen::Index aOff = SkfPackedUpperStorage::poseOffset(anchorSlot);
    SkfPackedUpperStorage::Matrix18d p3Minus = st.pLl();
    p3Minus(0, 0) += kSigma3Sq;

    lio_slam_core::HitKeyframePrior prior;
    prior.gamma.assign(1, Matrix6d::Identity());
    prior.liveAnchor = st.pLb().middleCols<kPoseTangentDim>(aOff);
    prior.anchor = st.getBbBlock(anchorSlot, anchorSlot);
    prior.thetaCov = thetaCov;
    prior.liveTheta = st.jL();
    prior.poseTheta = Eigen::MatrixXd::Zero(kPoseTangentDim, kRouteA13Cols);
    prior.anchorTheta = st.jB().middleRows<kPoseTangentDim>(aOff);

    lio_slam_core::SaturatedLidarNormalEquations<6> eq;
    eq.G.setZero();
    eq.G(0, 0) = kFiniteInfo;
    eq.b.setZero();
    eq.hit_slots.assign(1, anchorSlot);
    eq.slot_G.assign(1, eq.G);

    const SkfPackedUpperStorage::Matrix18d identity = SkfPackedUpperStorage::Matrix18d::Identity();
    lio_slam_core::solveCollectiveGain(p3Minus, prior, eq, identity, nullptr, lidarSolve);
    lio_slam_core::closeCollectiveWitness(identity, lidarSolve);
    lease.release();

    auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
    fillRestScan(*feed, 3, 0);
    feed->mapWrite = false;
    for (auto & sub : feed->imu.substeps) {
      sub.phiStep.setIdentity(kDim, kDim);
      sub.qStep.setZero(kDim, kDim);
      sub.qStep(0, 0) = kSigma3Sq / static_cast<double>(feed->imu.substeps.size());
      sub.bThetaStep.setZero(kDim, kRouteA13Cols);
    }
    feed->hasLidarUpdate = true;
    feed->lidarUpdate.aTop18 = lidarSolve.aTop18;
    feed->lidarUpdate.qKTop18 = lidarSolve.qKTop18;
    feed->lidarUpdate.hitSlots.assign(1, anchorSlot);
    feed->prepareWitnessGain(1);
    feed->lidarUpdate.wTop18 = lidarSolve.wTop18.leftCols<kPoseTangentDim>();
    feed->prepareWitnessTheta(kRouteA13Cols);
    producer.worker.submit(std::move(feed));

    const double kX = lidarSolve.kActive(0, 0);
    eLiveTrue = (1.0 - kX) * e3MinusTrue + kX * eAnchorTrue - kX * Eigen::RowVector4d(0.0, 0.0, 0.0, 1.0);
  }
  const auto & st3 = producer.worker.companion().storage();
  const double p3RepTotal = st3.pLl()(0, 0) + (st3.jL().row(0) * thetaCov * st3.jL().row(0).transpose())(0, 0);
  const double p3True = (eLiveTrue * disturbanceCov * eLiveTrue.transpose())(0, 0);
  EXPECT_LT(std::abs(p3RepTotal - p3True), 1e-14);
}

// Astra P0-01 regression: young anchor sharing a 3D Gauss-Markov (OU) gait bias xi with the live state.
// Covers: (1) dt = 0 with suboptimal gain K = 0.5 (Astra's exact counterexample: P_LL=P_LB=P_BB=M_L=M_B=1 ->
// P_LB == 1.00, minEig(P_rep - P_true) >= -1e-14, Frame 3 tight LiDAR == 1.00, M_L carries M_B back);
// (2) dt = 2.0 s OU decay rho = exp(-2/5) with optimal K = 0.5 -> P_LL = P_LB = M_L = (1+rho)/2 exact,
// Frame 3 tight LiDAR has Cov(e_L, e_L - e_B) = P_LL - P_LB = 0 -> K_L = 0 -> P_LL == M_L == (1+rho)/2 exact;
// (3) past-pin PassiveColumnReplay carrying mPin across the wheel step to < 1e-14.
TEST(CompanionWorkerRouteATest, P0_01_YoungAnchorGaitCrossCovarianceAndPastPinReplayExact)
{
  constexpr double kTightLidarVar = 1e-12;
  constexpr double kTightInfo = 1.0 / kTightLidarVar;
  const Eigen::Matrix<double, kRouteA13Cols, kRouteA13Cols> thetaCov = routeAThetaPrior13(false);

  for (const double dtSec : {0.0, 2.0}) {
    SCOPED_TRACE(::testing::Message() << "dtSec=" << dtSec);
    const double rho = gaitBiasDecay(dtSec);
    const double innovStd = std::sqrt(std::max(0.0, 1.0 - rho * rho));

    // Independent unit disturbances [xi_0, zeta_innov, n_L].
    Eigen::Matrix3d distCov = Eigen::Matrix3d::Zero();
    distCov(0, 0) = 1.0;
    distCov(1, 1) = 1.0;
    distCov(2, 2) = kTightLidarVar;

    Producer producer(false, routeA13Config(false));
    Eigen::RowVector3d eLiveTrue(1.0, 0.0, 0.0);
    const Eigen::RowVector3d eAnchorTrue = eLiveTrue;
    {
      auto seed = producer.worker.acquireFeed(CompanionFeedKind::kSeed);
      fillRestScan(*seed, 1, 0);
      seed->livePLl.setZero(kDim, kDim);
      seed->livePLl(0, 0) = 1.0;
      seed->resetJL.setZero(kDim, kRouteA13Cols);
      seed->hasResetML = true;
      seed->resetML = LiveXiMatrix::Zero(kDim, kGaitBiasDim);
      seed->resetML(0, 0) = 1.0;
      seed->prepareWriteTheta(kRouteA13Cols);
      producer.worker.submit(std::move(seed));
    }
    const auto * batch = producer.worker.companion().keyframeManager().lookupWriteBatchShortCov({1, 1, 2});
    ASSERT_NE(batch, nullptr);
    const std::uint16_t anchorSlot = batch->anchorSlot;
    const Eigen::Index aOff = SkfPackedUpperStorage::poseOffset(anchorSlot);
    ASSERT_DOUBLE_EQ(producer.worker.companion().storage().mB()(aOff, 0), 1.0);

    // Frame 2: wheel update r = e_L - xi_2 (H = 1, S_xi = -1) with K = 0.5 -> A = 0.5, B_xi = +0.5.
    const Eigen::RowVector3d xi2(rho, innovStd, 0.0);
    constexpr double kGain = 0.5;
    {
      auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
      fillRestScan(*feed, 2, 0);
      feed->mapWrite = false;
      // Put zero IMU dt so all OU decay enters cleanly via postXiDecay = rho.
      feed->imu.substeps.clear();
      feed->hasPostStep = true;
      feed->postTransition = LiveStateMatrix::Identity(kDim, kDim);
      feed->postTransition(0, 0) = 1.0 - kGain;
      feed->postNoise = LiveStateMatrix::Zero(kDim, kDim);
      feed->postTheta = LiveThetaMatrix::Zero(kDim, kRouteA13Cols);
      feed->hasPostXi = true;
      feed->postXi = LiveXiMatrix::Zero(kDim, kGaitBiasDim);
      feed->postXi(0, 0) = kGain;  // -K * S_xi = -0.5 * (-1) = +0.5
      feed->postXiDecay = rho;
      producer.worker.submit(std::move(feed));
      eLiveTrue = (1.0 - kGain) * eLiveTrue + kGain * xi2;
    }

    // Check Frame 2 exact joint covariance (P_LL, P_LB, P_BB) and gait cross-cov (M_L, M_B).
    {
      const auto & st = producer.worker.companion().storage();
      Eigen::Matrix2d jointRep;
      jointRep(0, 0) = st.pLl()(0, 0);
      jointRep(0, 1) = st.pLb()(0, aOff);
      jointRep(1, 0) = st.pLb()(0, aOff);
      jointRep(1, 1) = st.getBbBlock(anchorSlot, anchorSlot)(0, 0);

      Eigen::Matrix<double, 2, 3> eJoint;
      eJoint.row(0) = eLiveTrue;
      eJoint.row(1) = eAnchorTrue;
      const Eigen::Matrix2d jointTrue = eJoint * distCov * eJoint.transpose();
      const double expectedHalf = 0.5 * (1.0 + rho);
      EXPECT_NEAR(jointRep(0, 0), expectedHalf, 1e-14);
      EXPECT_NEAR(jointRep(0, 1), expectedHalf, 1e-14);
      EXPECT_NEAR(jointRep(1, 1), 1.0, 1e-14);
      EXPECT_NEAR(st.mL()(0, 0), expectedHalf, 1e-14);
      EXPECT_NEAR(st.mB()(aOff, 0), rho, 1e-14);
      const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(jointRep - jointTrue);
      EXPECT_GE(eig.eigenvalues().minCoeff(), -1e-14);
      EXPECT_LT((jointRep - jointTrue).cwiseAbs().maxCoeff(), 1e-14);
    }

    // Past-pin at Frame 1 AFTER Frame 2 must replay mPin across Frame 2's postXi step and match live-pin exactly!
    const CompanionRequest pastPin1 = producer.pin(kBackendConsumer, ConsumerRole::kGraphBackend, scanStampNs(1));
    ASSERT_EQ(pastPin1.pin.error, PinError::kNone);
    const RelativeEvidenceV2 rel12 = producer.toCurrent(pastPin1.pin.receipt.pinHandleId).evidence;
    ASSERT_EQ(rel12.availability, Availability::kAvailable);
    const Eigen::RowVector3d eRel12 = eLiveTrue - eAnchorTrue;
    const double varRel12True = (eRel12 * distCov * eRel12.transpose())(0, 0);
    EXPECT_NEAR(rel12.sigmaStoch(0, 0), varRel12True, 1e-14);

    // Frame 3: tight LiDAR registration against anchorSlot -> Cov(e_L, e_L - e_B) = P_LL - P_LB == 0, so
    // optimal Schmidt-Kalman gain K_L -> 0 and posterior variance stays (1 + rho) / 2 (1.00 at dt = 0, never
    // collapsing to uncorrelated P_LB = 0 variance (1 + rho) / (3 + rho))!
    lio_slam_core::CollectiveSkfUpdate<6, kDim> lidarSolve;
    {
      fast_lio::ScanBorrowLease lease = producer.worker.acquireScanBorrow();
      ASSERT_NE(lease.companion(), nullptr);
      const auto & st = lease.companion()->storage();
      lio_slam_core::HitKeyframePrior prior;
      prior.gamma.assign(1, Matrix6d::Identity());
      prior.liveAnchor = st.pLb().middleCols<kPoseTangentDim>(aOff);
      prior.anchor = st.getBbBlock(anchorSlot, anchorSlot);
      prior.thetaCov = thetaCov;
      prior.liveTheta = st.jL();
      prior.poseTheta = Eigen::MatrixXd::Zero(kPoseTangentDim, kRouteA13Cols);
      prior.anchorTheta = st.jB().middleRows<kPoseTangentDim>(aOff);
      prior.anchorXi = st.mB().middleRows<kPoseTangentDim>(aOff);

      lio_slam_core::SaturatedLidarNormalEquations<6> eq;
      eq.G.setZero();
      eq.G(0, 0) = kTightInfo;
      eq.b.setZero();
      eq.hit_slots.assign(1, anchorSlot);
      eq.slot_G.assign(1, eq.G);

      const SkfPackedUpperStorage::Matrix18d identity = SkfPackedUpperStorage::Matrix18d::Identity();
      lio_slam_core::solveCollectiveGain(st.pLl(), prior, eq, identity, nullptr, lidarSolve);
      lio_slam_core::closeCollectiveWitness(identity, lidarSolve);
      lease.release();

      auto feed = producer.worker.acquireFeed(CompanionFeedKind::kScan);
      fillRestScan(*feed, 3, 0);
      feed->mapWrite = false;
      feed->imu.substeps.clear();
      feed->hasLidarUpdate = true;
      feed->lidarUpdate.aTop18 = lidarSolve.aTop18;
      feed->lidarUpdate.qKTop18 = lidarSolve.qKTop18;
      feed->lidarUpdate.hitSlots.assign(1, anchorSlot);
      feed->prepareWitnessGain(1);
      feed->lidarUpdate.wTop18 = lidarSolve.wTop18.leftCols<kPoseTangentDim>();
      feed->prepareWitnessTheta(kRouteA13Cols);
      producer.worker.submit(std::move(feed));

      const double kX = lidarSolve.kActive(0, 0);
      eLiveTrue = (1.0 - kX) * eLiveTrue + kX * eAnchorTrue - kX * Eigen::RowVector3d(0.0, 0.0, 1.0);
    }
    const auto & st3 = producer.worker.companion().storage();
    const double p3True = (eLiveTrue * distCov * eLiveTrue.transpose())(0, 0);
    EXPECT_NEAR(p3True, 0.5 * (1.0 + rho), 1e-10);
    EXPECT_NEAR(st3.pLl()(0, 0), p3True, 1e-12);
    EXPECT_NEAR(st3.mL()(0, 0), (eLiveTrue * distCov * xi2.transpose())(0, 0), 1e-12);
  }
}

// Astra P1-07 & Carbon P2-2A-1 regression: with all 3 Route A groups active (LiDAR extrinsic + tau as kKnown,
// wheel rigid as kProvenIndependent), ThetaLedgerProvider::priorFor weighs the 2 coupled LiDAR groups at 2x
// and the independent wheel rigid group at exact 1.0x (I_6) — zero variance drift on cols 7..12.
TEST(CompanionWorkerRouteATest, P1_07_ThreeActiveGroupsGiveExact2xLidarAnd1xWheelPrior)
{
  const CompanionConfig cfg = routeA13Config(true);
  const auto ledger = calibrationLedger();
  const lio_slam_core::ThetaLedgerProvider provider(ledger);

  RelativeEvidenceV2 ev{};
  ev.availability = Availability::kAvailable;
  ev.thetaCols = cfg.thetaCols;
  ev.thetaLayout = cfg.thetaLayout;
  ev.jTheta = Eigen::MatrixXd::Constant(kPoseTangentDim, cfg.thetaCols, 0.25);

  const std::optional<Eigen::MatrixXd> prior = provider.priorFor(ev);
  ASSERT_TRUE(prior.has_value());
  ASSERT_EQ(prior->rows(), kRouteA13Cols);
  ASSERT_EQ(prior->cols(), kRouteA13Cols);

  const double transVar = ledger.transSigmaM * ledger.transSigmaM;
  const double rotRad = ledger.rotSigmaDeg * (M_PI / 180.0);
  const double rotVar = rotRad * rotRad;
  const double tauVar = ledger.tauSigmaS * ledger.tauSigmaS;

  Eigen::Matrix<double, kRouteA13Cols, 1> expectedDiag;
  expectedDiag << 2.0 * transVar, 2.0 * transVar, 2.0 * transVar, 2.0 * rotVar, 2.0 * rotVar, 2.0 * rotVar,
    2.0 * tauVar, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0;

  EXPECT_LT((prior->diagonal() - expectedDiag).cwiseAbs().maxCoeff(), 1e-18);
  EXPECT_EQ((*prior - Eigen::MatrixXd(prior->diagonal().asDiagonal())).cwiseAbs().maxCoeff(), 0.0);
}

}  // namespace
