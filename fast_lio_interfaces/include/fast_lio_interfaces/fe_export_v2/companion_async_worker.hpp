#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <functional>
#include <memory>
#include <mutex>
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
  // Only a producer that witnesses every measurement update of the main filter feeds them.
  bool hasLidarUpdate = false;
  fe::LidarUpdateWitness lidarUpdate;
  // What the main filter did to its covariance after that update, composed into one step P = A P A^T + Q;
  // postTheta is its part in the live state's sensitivity to the parameters.
  bool hasPostStep = false;
  fe::LiveStateMatrix postTransition;
  fe::LiveStateMatrix postNoise;
  fe::LiveThetaMatrix postTheta;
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

  void reuse(CompanionFeedKind newKind)
  {
    kind = newKind;
    imu.substeps.clear();
    hasLidarUpdate = false;
    lidarUpdate.unanchoredRows = false;
    hasPostStep = false;
    afterSeed = false;
    lost = false;
    degraded = false;
    priorMapActive = false;
    forceRestart = false;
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

inline fe::ConsumerId companionConsumerId(std::uint64_t wireId) noexcept
{
  fe::ConsumerId id{};
  for (std::size_t i = 0; i < sizeof(wireId); ++i) {
    id[i] = static_cast<std::uint8_t>((wireId >> (i * 8U)) & 0xffU);
  }
  return id;
}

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

  /// Before the first feed. onStatus is called with every changed status, from the thread that carried
  /// out the change; producerBootId is nonzero and differs between processes.
  void configure(const fe::CompanionConfig & config, std::uint64_t producerBootId, StatusSink onStatus)
  {
    config_ = config;
    status_.producerBootId = producerBootId;
    onStatus_ = std::move(onStatus);
    lBase_ = fe::JacobianThetaMatrix::Zero(fe::kPoseTangentDim, config.thetaCols);
    pool_.reserve(kCompanionQueueCapacity + 1);
  }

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

  std::unique_ptr<CompanionFeed> acquireFeed(CompanionFeedKind kind)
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
    }
    feed->reuse(kind);
    return feed;
  }

  /// Never waits for the companion. A feed that finds the queue full is dropped. The next feed that gets
  /// through marks the place in the queue where the companion's history has a hole, and the first scan
  /// from there on starts a new export epoch.
  void submit(std::unique_ptr<CompanionFeed> feed)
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

  /// Carries out one request and returns with its answer in it.
  void call(CompanionRequest & request)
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

  /// Returns once everything queued so far has been carried out.
  void drainPendingBeforeNextScan()
  {
    std::unique_lock<std::mutex> lock(queue_mtx_);
    idle_cv_.wait(lock, [this] { return !scanBorrowed_ && (!threaded_ || (count_ == 0 && !busy_)); });
    if (!threaded_) {
      drainInline(lock);
    }
  }

  /// Waits until everything queued so far has been carried out, then lends the companion to the caller.
  /// One lease at a time; the scan thread ends it before it submits the scan.
  ScanBorrowLease acquireScanBorrow()
  {
    std::unique_lock<std::mutex> lock(queue_mtx_);
    idle_cv_.wait(lock, [this] { return count_ == 0 && !busy_ && !scanBorrowed_; });
    scanBorrowed_ = true;
    return ScanBorrowLease(this, companion_.isInitialized() && !restartPending_ && !feedDropped_);
  }

  CompanionStatus status()
  {
    const std::lock_guard<std::mutex> lock(queue_mtx_);
    return status_;
  }

  /// The companion itself, for a caller that knows nothing else is running: tests and diagnostics after
  /// drainPendingBeforeNextScan() or stop().
  const fe::FixedMapSkfCompanion & companion() const noexcept { return companion_; }

private:
  friend class ScanBorrowLease;
  struct Job
  {
    CompanionFeed * feed = nullptr;
    CompanionRequest * request = nullptr;
  };

  // What queued up behind the lease is carried out now: by the worker thread, or with none running here.
  void endScanBorrow()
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

  void push(const Job & job)
  {
    queue_[(head_ + count_) % kCompanionQueueCapacity] = job;
    ++count_;
  }

  Job pop()
  {
    const Job job = queue_[head_];
    head_ = (head_ + 1) % kCompanionQueueCapacity;
    --count_;
    return job;
  }

  // Wakes the worker thread, or with none running carries the queue out here and releases the lock. While the
  // companion is lent the job stays queued; the end of the lease carries it out.
  void dispatch(std::unique_lock<std::mutex> & lock)
  {
    if (threaded_) {
      work_cv_.notify_one();
    } else if (!scanBorrowed_) {
      drainInline(lock);
    }
  }

  // With no worker thread the queue lock is also the companion's: callers on different threads take turns.
  void drainInline(std::unique_lock<std::mutex> & lock)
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

  void run()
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
      // Only this thread touches the companion while it runs, so the scan thread is never held up by it.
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

  // The status of the companion as it now is; the revision moves only when the content did.
  CompanionStatus statusAfter(const CompanionStatus & before) const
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

  // Runs one job on the companion. Inline callers hold the queue lock, so they refresh status_ here.
  Job carryOut(const Job & job)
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

  // Under the queue lock: the feed's buffers go back to the pool, the request's caller may leave.
  void finish(const Job & job)
  {
    if (job.feed != nullptr) {
      pool_.emplace_back(job.feed);
    } else {
      job.request->done = true;
    }
  }

  void applyFeed(CompanionFeed & feed)
  {
    if (feed.afterDroppedFeed) {
      // Whatever this feed is, the companion has missed part of the filter's history before it.
      restartPending_ = true;
      restartIncrementsCoordinateEpoch_ = restartIncrementsCoordinateEpoch_ || feed.droppedCoordinateEpochStep;
    }
    switch (feed.kind) {
      case CompanionFeedKind::kScan:
        applyScan(feed);
        break;
      case CompanionFeedKind::kSeed:
        // The companion starts from the state the map was seeded from, and the seed is its first keyframe:
        // every point of the new map has one from here on. What the front end knows of itself at the seed
        // holds from the seed on: a base is not pinned to it over a prior map, or while LOST.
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
        // Nothing of the old map is exported any more. The next epoch starts with the new map's first scan,
        // which brings the covariance it starts from.
        restartPending_ = true;
        restartIncrementsCoordinateEpoch_ = restartIncrementsCoordinateEpoch_ || feed.incrementCoordinateEpoch;
        transition(fe::EpochTransitionKind::kEnterLost, false);
        break;
      case CompanionFeedKind::kRecoveryCommitted:
        transition(fe::EpochTransitionKind::kCommitRecoveryEpochOnCurrentMap, feed.incrementCoordinateEpoch);
        break;
    }
  }

  void transition(fe::EpochTransitionKind kind, bool incrementCoordinateEpoch)
  {
    if (!companion_.isInitialized()) {
      return;
    }
    fe::EpochTransition change;
    change.kind = kind;
    change.incrementCoordinateEpoch = incrementCoordinateEpoch;
    companion_.onEpochTransition(change);
  }

  // The filter's steps of the scan in the order it took them: the predictions, the measurement update, what
  // followed it. A scan that seeded the map brings only the last: the companion started from the seed.
  bool followFilter(const CompanionFeed & feed)
  {
    if (!feed.afterSeed && !(companion_.predictImu(feed.imu) &&
                             (!feed.hasLidarUpdate || companion_.onLidarClusterUpdate(feed.lidarUpdate)))) {
      return false;
    }
    return !feed.hasPostStep || companion_.onLiveJosephStep(feed.postTransition, feed.postNoise, feed.postTheta);
  }

  void applyScan(CompanionFeed & feed)
  {
    const bool follows = companion_.isInitialized() && !restartPending_ && !feed.forceRestart && followFilter(feed) &&
                         companion_.onScanCommitted(feed.endpoint, feed.fBase, lBase_);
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
  }

  // What the front end published with the scan, also for a scan the companion has just restarted from:
  // a scan that reports LOST and rebuilds its map is still LOST.
  void followPublishedState(const CompanionFeed & feed)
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
      // The front end left LOST without announcing a recovery: the same step for the companion.
      transition(fe::EpochTransitionKind::kCommitRecoveryEpochOnCurrentMap, false);
    }
    companion_.reportScanDegraded(feed.degraded || (feed.hasLidarUpdate && feed.lidarUpdate.degraded));
  }

  // The companion's history ends here and a new one starts from this feed: the map's seed, the first scan,
  // the first after a hole in the feeds, or a scan the companion could not follow from the scan before. A
  // seed starts state and map together. A scan that restarts a running companion goes on from the filter's
  // own history, which the companion has lost: the new epoch does not know what that state carries.
  bool restartFrom(const CompanionFeed & feed)
  {
    restartPending_ = false;
    const fe::LiveThetaMatrix noSensitivity = fe::LiveThetaMatrix::Zero(liveDim(), config_.thetaCols);
    if (!companion_.isInitialized()) {
      return companion_.initialize(config_, feed.livePLl, noSensitivity, feed.endpoint, feed.fBase, lBase_);
    }
    fe::EpochTransition change;
    change.kind = fe::EpochTransitionKind::kResetMapAndFilter;
    change.incrementCoordinateEpoch = std::exchange(restartIncrementsCoordinateEpoch_, false);
    change.resetPLl = feed.livePLl;
    change.resetJL = noSensitivity;
    change.resetEndpoint = feed.endpoint;
    change.resetFBaseLive = feed.fBase;
    change.unwitnessedHistory = feed.kind == CompanionFeedKind::kScan;
    return companion_.onEpochTransition(change);
  }

  void answer(CompanionRequest & request)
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

  struct RoleSession
  {
    fe::ConsumerRole role = fe::ConsumerRole::kUnspecified;
    fe::ConsumerId consumer{};
  };

  // A single-instance role is served for one session at a time. A new session takes over only when its
  // pin is actually granted; a failed request neither releases the active base nor marks the active
  // session superseded. A session once taken over cannot pin or take the role back on a late packet.
  bool isSupersededRoleSession(fe::ConsumerRole role, const fe::ConsumerId & consumer) const noexcept
  {
    if (!fe::isSingleInstanceRole(role)) {
      return false;
    }
    return std::any_of(superseded_.begin(), superseded_.end(), [&role, &consumer](const RoleSession & session) {
      return session.role == role && session.consumer == consumer;
    });
  }

  void commitRoleSession(fe::ConsumerRole role, const fe::ConsumerId & consumer) noexcept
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

  // Read-only after configure().
  fe::CompanionConfig config_;
  StatusSink onStatus_;
  fe::JacobianThetaMatrix lBase_;  // no direct sensitivity of the endpoint to the parameters

  // Touched only by whoever carries out jobs.
  fe::FixedMapSkfCompanion companion_;
  bool restartPending_ = false;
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
