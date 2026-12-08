#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/fe_export_theta_ledger.hpp>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// The export companion runs beside the scan thread. The scan thread hands it one feed per published scan
// and never waits for it; requests of consumers go through the same queue, so the companion is touched by
// one thread at a time and answers a request against the scans committed before it.
//
// Without start() nothing runs beside the caller: every feed and request is carried out before the call
// that brought it returns, in the order the calls were made. That is the mode of a stepped replay, whose
// result must not depend on thread timing.

namespace fast_lio
{

namespace fe = lio_slam_core::fe_export_v2;

inline constexpr std::size_t kCompanionQueueCapacity = 64;
// The yaw tracker and the GNSS alignment (fe::isSingleInstanceRole), and how many of their past sessions
// are remembered as taken over.
inline constexpr std::size_t kSingleInstanceRoles = 2;
inline constexpr std::size_t kRememberedRoleSessions = 16;
// The head whose scans stamp the endpoints: its time offset moves every endpoint along the platform's motion.
inline constexpr std::uint8_t kPrimaryHeadIndex = 1;

// pairwise_1s_cov.csv, one row per scan: the relative of the scan to its checkpoint about a second before.
inline constexpr const char * kPairwiseCsvHeader =
  "scan_a,scan_b,stamp_a,stamp_b,status,source_state,epoch,map_gen,"
  "paa_00,paa_01,paa_02,paa_11,paa_12,paa_22,pbb_00,pbb_01,pbb_02,pbb_11,pbb_12,pbb_22,"
  "pab_00,pab_01,pab_02,pab_10,pab_11,pab_12,pab_20,pab_21,pab_22,"
  "caa_00,caa_01,caa_02,caa_11,caa_12,caa_22,cbb_00,cbb_01,cbb_02,cbb_11,cbb_12,cbb_22,"
  "cab_00,cab_01,cab_02,cab_10,cab_11,cab_12,cab_20,cab_21,cab_22,"
  "srel_00,srel_01,srel_02,srel_11,srel_12,srel_22,scal_00,scal_01,scal_02,scal_11,scal_12,scal_22";
inline constexpr int kPairwiseCsvNumbers = 54;  // the columns after map_gen

const char * sourceRelationshipName(fe::SourceRelationship relationship) noexcept;
const char * unavailableReasonName(fe::UnavailableReason reason) noexcept;

void writePairwiseNumbers(std::ostream & out,
                          const fe::PairwiseCheckpointDiagnostic & pair,
                          const Eigen::MatrixXd & sigmaTheta);

enum class CompanionFeedKind : std::uint8_t
{
  kScan,               // one published scan
  kSeed,               // the map was seeded from the filter's state as the feed has it
  kRetired,            // write poses the map has dropped
  kMapReset,           // the map was rebuilt
  kRecoveryCommitted,  // a LOST recovery committed on the map it already has
};

/// One message of the scan thread. The object is the worker's: acquireFeed() lends it, submit() returns it,
/// and its buffers keep their capacity from scan to scan.
struct CompanionFeed
{
  CompanionFeedKind kind = CompanionFeedKind::kScan;
  // kScan: the scan's prediction steps, which end at the endpoint, and the scan as it was committed.
  fe::ScanImuCompound imu;
  fe::EndpointSummary endpoint;
  // How an error of the live state moves the endpoint's pose (6 x live dimension).
  fe::Row6xLiveMatrix fBase;
  // The main filter's covariance at the endpoint in the companion's layout: what a started or restarted
  // epoch begins from.
  fe::LiveStateMatrix livePLl;
  fe::LiveThetaMatrix resetJL;
  fe::LiveXiMatrix resetML;
  bool hasResetML = false;
  bool calibrationUnknown = false;
  double lidarThetaScale = 1.0;
  double wheelThetaScale = 1.0;
  double xiScale = 1.0;
  bool liveResetAlreadyDoubled = false;
  // Only a producer that witnesses every measurement update of the main filter feeds them.
  bool hasPreStep = false;
  bool preDecoupledLivePrior = false;
  fe::LiveStateMatrix preTransition;
  fe::LiveStateMatrix preNoise;
  fe::LiveThetaMatrix preTheta;
  fe::LiveXiMatrix preXi;
  bool hasPreXi = false;
  double preXiDecay = 1.0;
  bool hasLidarUpdate = false;
  fe::LidarUpdateWitness lidarUpdate;
  // The frozen receiver checks exact column count. Keep already-used shapes
  // per feed and move their Eigen buffers across the producer/worker boundary.
  std::vector<decltype(lidarUpdate.wTop18)> idleGains;
  void prepareWitnessGain(std::size_t hits);
  void prepareWitnessTheta(Eigen::Index thetaCols);
  void prepareWriteTheta(Eigen::Index thetaCols);
  // What the main filter did to its covariance after that update, composed into one step P = A P A^T + Q;
  // postTheta is its part in the live state's sensitivity to the parameters.
  bool hasPostStep = false;
  bool postDecoupledLivePrior = false;
  fe::LiveStateMatrix postTransition;
  fe::LiveStateMatrix postNoise;
  fe::LiveThetaMatrix postTheta;
  fe::LiveXiMatrix postXi;
  bool hasPostXi = false;
  double postXiDecay = 1.0;
  // The scan seeded the map and its kSeed feed came before this one: the companion stands at the seed, and
  // the scan brings only what the filter did after it.
  bool afterSeed = false;
  // The health the front end published for this scan, and whether it matched against an installed prior map.
  bool lost = false;
  bool degraded = false;
  bool priorMapActive = false;
  // The main filter's covariance changed during this scan by something other than its prediction steps
  // and its measurement update: the companion cannot follow that, and starts again from livePLl.
  bool forceRestart = false;
  // The scan stands on a past pose of the filter it was set or pulled to (a parked anchor): no covariance
  // relates that pose's error to the live state.
  bool unwitnessedSource = false;
  bool mapWrite = false;
  fe::MapWriteWitness write;
  double dtSec = 0.0;
  // kRetired
  std::vector<fe::WritePoseKey> retired;
  // kMapReset, kRecoveryCommitted
  bool incrementCoordinateEpoch = false;
  // Set by submit(): feeds before this one were dropped because the queue was full, and one of those
  // announced a new coordinate epoch.
  bool afterDroppedFeed = false;
  bool droppedCoordinateEpochStep = false;

  void reuse(CompanionFeedKind newKind);
};

/// What the producer publishes of itself. revision changes whenever anything else does.
struct CompanionStatus
{
  std::uint64_t producerBootId = 0;
  std::uint64_t exportEpoch = 0;
  fe::FrontendHealth health = fe::FrontendHealth::kUnspecified;
  std::int64_t completeThroughNs = 0;
  std::int64_t oldestCheckpointNs = 0;
  std::uint8_t freePinnedSlots = 0;
  std::uint64_t revision = 0;

  bool sameContent(const CompanionStatus & other) const noexcept
  {
    return producerBootId == other.producerBootId && exportEpoch == other.exportEpoch && health == other.health &&
           completeThroughNs == other.completeThroughNs && oldestCheckpointNs == other.oldestCheckpointNs &&
           freePinnedSlots == other.freePinnedSlots;
  }
};

enum class CompanionRequestKind : std::uint8_t
{
  kPin,
  kRelease,
  kQueryBetweenPins,
  kQueryToStamp,
  kQueryToCurrent,
};

/// One request of a consumer and its answer. rejected: the queue was full or the worker has stopped, and
/// the companion never saw the request; stopped tells the two apart.
struct CompanionRequest
{
  CompanionRequestKind kind = CompanionRequestKind::kPin;
  std::uint64_t consumerId = 0;
  fe::ConsumerRole role = fe::ConsumerRole::kUnspecified;
  bool latestCommitted = false;  // kPin: at the latest committed scan, whatever targetStampNs says
  std::int64_t targetStampNs = 0;
  std::uint64_t handleA = 0;
  std::uint64_t handleB = 0;

  bool rejected = false;
  bool stopped = false;
  bool done = false;
  fe::PinOutcome pin;
  fe::ReleaseStatus release = fe::ReleaseStatus::kAlreadyReleased;
  fe::RelativeEvidenceV2 evidence;
  std::uint64_t exportEpoch = 0;  // of the companion when it answered
};

fe::ConsumerId companionConsumerId(std::uint64_t wireId) noexcept;

class CompanionAsyncWorker;

/// The scan thread's read access to the companion while it solves one scan's update. Until the lease ends
/// no feed is carried out and no request is answered: both wait in the queue.
class ScanBorrowLease
{
public:
  ScanBorrowLease() = default;
  ScanBorrowLease(const ScanBorrowLease &) = delete;
  ScanBorrowLease & operator=(const ScanBorrowLease &) = delete;
  ScanBorrowLease(ScanBorrowLease && other) noexcept
      : worker_(std::exchange(other.worker_, nullptr)), followed_(other.followed_)
  {}
  ScanBorrowLease & operator=(ScanBorrowLease && other) noexcept
  {
    if (this != &other) {
      release();
      worker_ = std::exchange(other.worker_, nullptr);
      followed_ = other.followed_;
    }
    return *this;
  }
  ~ScanBorrowLease() { release(); }

  inline void release() noexcept;
  /// The companion as every feed submitted so far left it. Null without a lease, and when the companion has
  /// not followed the filter to here: before its first scan, or with a restart ahead of it.
  inline const fe::FixedMapSkfCompanion * companion() const noexcept;

private:
  friend class CompanionAsyncWorker;
  ScanBorrowLease(CompanionAsyncWorker * worker, bool followed) : worker_(worker), followed_(followed) {}
  CompanionAsyncWorker * worker_ = nullptr;
  bool followed_ = false;
};

class CompanionAsyncWorker
{
public:
  using StatusSink = std::function<void(const CompanionStatus &)>;

  CompanionAsyncWorker() = default;
  CompanionAsyncWorker(const CompanionAsyncWorker &) = delete;
  CompanionAsyncWorker & operator=(const CompanionAsyncWorker &) = delete;
  ~CompanionAsyncWorker() { stop(); }

  void configure(const fe::CompanionConfig & config, std::uint64_t producerBootId, StatusSink onStatus);

  bool writePairwiseDiagnostics(const std::string & path, const lio_slam_core::ThetaLedgerConfig & ledger);

  int liveDim() const noexcept
  {
    return config_.mapInsertionMode == fe::MapInsertionPoseMode::kImuTiltLevelled ? fe::kLiveDimStage1Levelled
                                                                                  : fe::kLiveDimStage2MainPose;
  }
  const fe::CompanionConfig & config() const noexcept { return config_; }

  /// Feeds and requests are from now on carried out by the worker thread.
  void start()
  {
    const std::lock_guard<std::mutex> lock(queue_mtx_);
    if (!threaded_ && !stopping_) {
      threaded_ = true;
      worker_thread_ = std::thread(&CompanionAsyncWorker::run, this);
    }
  }

  /// Carries out what is queued, then ends the thread. A request made afterwards is rejected.
  void stop()
  {
    {
      const std::lock_guard<std::mutex> lock(queue_mtx_);
      stopping_ = true;
    }
    work_cv_.notify_all();
    if (worker_thread_.joinable()) {
      worker_thread_.join();
    }
  }

  std::unique_ptr<CompanionFeed> acquireFeed(CompanionFeedKind kind);

  void submit(std::unique_ptr<CompanionFeed> feed);

  void call(CompanionRequest & request);

  void drainPendingBeforeNextScan();

  ScanBorrowLease acquireScanBorrow();

  CompanionStatus status();

  const fe::FixedMapSkfCompanion & companion() const noexcept { return companion_; }

private:
  friend class ScanBorrowLease;
  struct Job
  {
    CompanionFeed * feed = nullptr;
    CompanionRequest * request = nullptr;
  };

  void endScanBorrow();
  void push(const Job & job);
  Job pop();
  void dispatch(std::unique_lock<std::mutex> & lock);
  void drainInline(std::unique_lock<std::mutex> & lock);
  void run();
  CompanionStatus statusAfter(const CompanionStatus & before) const;
  Job carryOut(const Job & job);
  void finish(const Job & job);
  void applyFeed(CompanionFeed & feed);
  void transition(fe::EpochTransitionKind kind, bool incrementCoordinateEpoch);
  bool followFilter(const CompanionFeed & feed);
  void applyScan(CompanionFeed & feed);
  const fe::JacobianThetaMatrix & endpointSensitivity(const fe::EndpointSummary & endpoint,
                                                      double lidarThetaScale = 1.0);
  void writePairwiseRow();
  void followPublishedState(const CompanionFeed & feed);
  bool restartFrom(const CompanionFeed & feed);
  void answer(CompanionRequest & request);

  struct RoleSession
  {
    fe::ConsumerRole role = fe::ConsumerRole::kUnspecified;
    fe::ConsumerId consumer{};
  };

  bool isSupersededRoleSession(fe::ConsumerRole role, const fe::ConsumerId & consumer) const noexcept;
  void commitRoleSession(fe::ConsumerRole role, const fe::ConsumerId & consumer) noexcept;

  // Guards the queue, the pool, the status and the flags below; with no worker thread also the companion.
  std::mutex queue_mtx_;
  std::thread worker_thread_;
  std::condition_variable work_cv_;  // the worker thread waits here for a job
  std::condition_variable idle_cv_;  // callers wait here for their request, or for the queue to empty
  std::array<Job, kCompanionQueueCapacity> queue_{};
  std::size_t head_ = 0;
  std::size_t count_ = 0;
  bool threaded_ = false;
  bool stopping_ = false;
  bool busy_ = false;
  bool scanBorrowed_ = false;  // a ScanBorrowLease is out: the companion is the scan thread's to read
  bool feedDropped_ = false;
  bool droppedCoordinateEpochStep_ = false;
  std::vector<std::unique_ptr<CompanionFeed>> pool_;
  CompanionStatus status_;

  // Read-only after configure() and writePairwiseDiagnostics().
  fe::CompanionConfig config_;
  StatusSink onStatus_;
  lio_slam_core::ThetaLedgerProvider pairwiseLedger_;

  // Touched only by whoever carries out jobs.
  fe::JacobianThetaMatrix lBase_;  // the endpoint's own sensitivity to the parameters (endpointSensitivity())
  std::ofstream pairwiseCsv_;      // open while the pairwise diagnostics are written
  fe::FixedMapSkfCompanion companion_;
  bool restartPending_ = false;
  bool calibrationUnknown_ = false;
  bool restartIncrementsCoordinateEpoch_ = false;
  std::uint64_t requestSerial_ = 0;
  std::array<RoleSession, kSingleInstanceRoles> roleSessions_{};
  std::array<RoleSession, kRememberedRoleSessions> superseded_{};
  std::size_t supersededCount_ = 0;
};

inline void ScanBorrowLease::release() noexcept
{
  if (CompanionAsyncWorker * worker = std::exchange(worker_, nullptr)) {
    worker->endScanBorrow();
  }
}

inline const fe::FixedMapSkfCompanion * ScanBorrowLease::companion() const noexcept
{
  return worker_ != nullptr && followed_ ? &worker_->companion_ : nullptr;
}

}  // namespace fast_lio
