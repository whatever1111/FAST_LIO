#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/fe_export_contract_v2.hpp>
#include <fast_lio_interfaces/fe_export_v2/imu_substep_record.hpp>
#include <fast_lio_interfaces/fe_export_v2/passive_column_replay.hpp>
#include <fast_lio_interfaces/fe_export_v2/skf_packed_upper_storage.hpp>
#include <fast_lio_interfaces/fe_export_v2/spatial_keyframe_manager.hpp>
#include <optional>
#include <string>
#include <vector>

namespace lio_slam_core::fe_export_v2
{

inline constexpr std::size_t kCheckpointRingCapacity = 32;             // 3.0 s @ 10 Hz causal checkpoint horizon
inline constexpr std::size_t kMaxCausalImuSegments = 768;              // 32 scans of 200 Hz sub-steps
inline constexpr std::int64_t kMaxCheckpointHistoryNs = 3000000000LL;  // 3.0 s
inline constexpr std::size_t kReleasedHandleAuditCapacity = 64;

using ConsumerId = Id128;
using ObservationId = Id128;

struct PinReceipt
{
  std::uint64_t pinHandleId = 0;
  std::uint8_t physicalSlotIndex = 0;
  std::uint16_t storageSlot = 0;
  std::uint64_t exportEpoch = 0;
  bool aliased = false;
  std::uint32_t refCount = 0;
  EndpointSummary endpoint;
};

struct PinOutcome
{
  PinError error = PinError::kNone;
  PinReceipt receipt;
};

struct RetiredPinIdentity
{
  std::uint16_t storageSlot = 0;
  std::uint64_t pinInstanceSeq = 0;
};

struct PinnedSlotEntry
{
  bool active = false;
  std::uint16_t storageSlot = 0;
  std::uint64_t pinInstanceSeq = 0;
  std::uint64_t exportEpoch = 0;
  ClockStamp stamp;
  EndpointSummary endpoint;
  std::uint32_t refCount = 0;
  std::uint32_t trackerRefCount = 0;
  // Live revision this slot was cloned at from a committed scan; 0 for a reconstructed (virtual) endpoint.
  std::uint64_t liveRevisionAtClone = 0;
  // Causal IMU reconstruction metadata for virtual endpoints after a committed scan checkpoint.
  bool isVirtualPostCheckpoint = false;
  bool causalSharedNoiseFolded = true;
  std::uint64_t causalBaseScanSeq = 0;
  std::int64_t causalBaseStampNs = 0;
  Row6xLiveMatrix causalFBaseLive;
  LiveStateMatrix causalPhiFromBase;
};

struct PinHandleEntry
{
  bool active = false;
  std::uint64_t handleId = 0;
  std::uint8_t physicalEntryIndex = 0;
  std::uint64_t exportEpoch = 0;
  ConsumerId consumer{};
  ConsumerRole role = ConsumerRole::kUnspecified;
  ObservationId callerObsId{};
  ClockStamp stamp;
};

class PinRegistry
{
public:
  PinRegistry() = default;

  void clear() noexcept;

  // Check if an existing handle or physical slot matches before cloning a new storage slot.
  // Returns true if handled (idempotent hit, conflict error, quota error, or aliased existing slot).
  bool tryResolveExistingOrAlias(const ConsumerId & consumer,
                                 ConsumerRole role,
                                 const ClockStamp & targetStamp,
                                 const ObservationId & callerObsId,
                                 std::uint64_t currentExportEpoch,
                                 SkfPackedUpperStorage & storage,
                                 PinOutcome & out) noexcept;

  // Check capacity before cloning a new physical slot into storage.
  PinError checkNewPhysicalSlotCapacity(ConsumerRole role) const noexcept;
  /// Capacity check accounting for foreign single-instance role handles that a granted pin will reclaim.
  PinError checkCapacityAfterForeignRoleReclaim(const ConsumerId & consumer,
                                                ConsumerRole role,
                                                const ClockStamp & targetStamp,
                                                std::uint64_t currentExportEpoch) const noexcept;
  bool hasActiveSlotAtStamp(const ClockStamp & targetStamp, std::uint64_t currentExportEpoch) const noexcept;

  // Register a newly allocated storage slot and create its first handle.
  PinOutcome registerNewPhysicalPin(const ConsumerId & consumer,
                                    ConsumerRole role,
                                    const ObservationId & callerObsId,
                                    std::uint16_t storageSlot,
                                    std::uint64_t currentExportEpoch,
                                    const EndpointSummary & endpoint) noexcept;

  ReleaseStatus release(const ConsumerId & consumer,
                        std::uint64_t handleId,
                        std::uint64_t currentExportEpoch,
                        SkfPackedUpperStorage & storage,
                        std::optional<RetiredPinIdentity> * outRetiredPhysical = nullptr) noexcept;

  void expireAll(std::uint64_t expiredEpoch, SkfPackedUpperStorage & storage, bool retireStorageSlots) noexcept;

  const PinnedSlotEntry * lookupActiveHandleSlot(std::uint64_t handleId,
                                                 std::uint64_t currentExportEpoch) const noexcept;

  const PinHandleEntry * lookupActiveHandle(std::uint64_t handleId) const noexcept;

  /// An active handle of this role that another consumer holds; null when there is none.
  const PinHandleEntry * findForeignRoleHandle(ConsumerRole role, const ConsumerId & consumer) const noexcept;
  const PinHandleEntry * findForeignRoleHandleExceptStamp(ConsumerRole role,
                                                          const ConsumerId & consumer,
                                                          const ClockStamp & keepStamp) const noexcept;
  /// The instance of the base that occupies a storage slot; 0 when none does.
  std::uint64_t pinInstanceAtSlot(std::uint16_t storageSlot) const noexcept;

  PinnedSlotEntry * mutablePhysicalSlot(std::uint8_t physicalEntryIndex) noexcept
  {
    return (physicalEntryIndex < physicalSlots_.size() && physicalSlots_[physicalEntryIndex].active)
             ? &physicalSlots_[physicalEntryIndex]
             : nullptr;
  }

  std::array<PinnedSlotEntry, kMaxPinnedBases> & mutablePhysicalSlots() noexcept { return physicalSlots_; }
  const std::array<PinnedSlotEntry, kMaxPinnedBases> & physicalSlots() const noexcept { return physicalSlots_; }

  std::size_t activeHandleCount() const noexcept { return activeHandleCount_; }
  std::size_t activePhysicalSlotCount() const noexcept { return activePhysicalSlotCount_; }
  std::size_t activeTrackerPhysicalSlotCount() const noexcept { return activeTrackerPhysicalSlotCount_; }

private:
  struct HandleAuditRecord
  {
    std::uint64_t handleId = 0;
    ConsumerId consumer{};
    std::uint64_t exportEpoch = 0;
    bool expiredByEpoch = false;
  };

  void recordRetiredHandle(const PinHandleEntry & handle, bool expiredByEpoch) noexcept;
  std::optional<std::size_t> findFreeHandleSlot() const noexcept;
  std::optional<std::size_t> findFreePhysicalSlot() const noexcept;

  std::array<PinnedSlotEntry, kMaxPinnedBases> physicalSlots_{};
  std::array<PinHandleEntry, kMaxPinHandles> handles_{};
  std::array<HandleAuditRecord, kReleasedHandleAuditCapacity> auditRing_{};
  std::size_t auditCursor_ = 0;
  std::size_t auditCount_ = 0;
  std::uint64_t nextHandleId_ = 1;
  std::uint64_t nextPinInstanceSeq_ = 1;
  std::size_t activeHandleCount_ = 0;
  std::size_t activePhysicalSlotCount_ = 0;
  std::size_t activeTrackerPhysicalSlotCount_ = 0;
};

struct CausalImuSegment
{
  std::int64_t tStartNs = 0;
  std::int64_t tEndNs = 0;
  LiveStateMatrix fStep;
  LiveStateMatrix qStep;
  LiveThetaMatrix bThetaStep;
  Eigen::Vector3d pEndOdom = Eigen::Vector3d::Zero();
  Eigen::Quaterniond qEndOdom = Eigen::Quaterniond::Identity();
  Vector6d timeJacobianEndOdom = Vector6d::Zero();
};

struct CheckpointPinnedCross
{
  bool active = false;
  std::uint16_t storageSlot = 0;
  std::uint64_t pinInstanceSeq = 0;
  LiveBy6Matrix pLPin;  // dX x 6: Cov(x_L(t_ckpt), e_pin)
};

struct ScanCheckpoint
{
  std::uint64_t exportEpoch = 0;
  std::uint64_t scanSequence = 0;
  EndpointSummary endpoint;
  Row6xLiveMatrix fBaseLive;
  JacobianThetaMatrix lBaseTheta;
  LiveStateMatrix pLl;
  LiveThetaMatrix jL;
  LiveXiMatrix mL;
  bool bodyFrameAttitudeError = false;  // CompanionConfig::bodyFrameAttitudeError when it was taken
  std::array<CheckpointPinnedCross, kMaxPinnedBases> pinnedCross{};

  const LiveBy6Matrix * findPinnedCross(std::uint16_t storageSlot, std::uint64_t pinInstanceSeq) const noexcept
  {
    for (const CheckpointPinnedCross & entry : pinnedCross) {
      if (entry.active && entry.storageSlot == storageSlot && entry.pinInstanceSeq == pinInstanceSeq) {
        return &entry.pLPin;
      }
    }
    return nullptr;
  }

  bool recordPinnedCross(std::uint16_t storageSlot, std::uint64_t pinInstanceSeq, const LiveBy6Matrix & pLPin) noexcept
  {
    for (CheckpointPinnedCross & entry : pinnedCross) {
      if (entry.active && entry.storageSlot == storageSlot && entry.pinInstanceSeq == pinInstanceSeq) {
        entry.pLPin = pLPin;
        return true;
      }
    }
    for (CheckpointPinnedCross & entry : pinnedCross) {
      if (!entry.active) {
        entry.active = true;
        entry.storageSlot = storageSlot;
        entry.pinInstanceSeq = pinInstanceSeq;
        entry.pLPin = pLPin;
        return true;
      }
    }
    return false;
  }
};

struct ReconstructedEndpoint
{
  std::uint64_t checkpointScanSeq = 0;
  std::int64_t checkpointStampNs = 0;
  EndpointSummary endpoint;
  LiveStateMatrix phiFromCheckpoint;  // dX x dX
  LiveStateMatrix qAdded;             // dX x dX
  LiveThetaMatrix deltaBTheta;        // dX x dTheta
  Row6xLiveMatrix fBaseLive;          // 6 x dX
  JacobianThetaMatrix lBaseTheta;     // 6 x dTheta
};

class CausalCheckpointRing
{
public:
  explicit CausalCheckpointRing(std::size_t capacity = kCheckpointRingCapacity);

  void reserveBuffers();
  void clear() noexcept;
  void push(const ScanCheckpoint & ckpt);
  void pushImuSegment(const CausalImuSegment & seg);

  std::optional<ReconstructedEndpoint> reconstructFromLatest(std::int64_t targetNs) const;
  std::optional<ReconstructedEndpoint>
  reconstructAt(std::int64_t targetNs, std::uint64_t exportEpoch, const ScanCheckpoint ** outCkpt = nullptr) const;
  bool integrateImuInterval(std::int64_t tStartNs,
                            std::int64_t tEndNs,
                            int dX,
                            int dTheta,
                            LiveStateMatrix & outPhi,
                            LiveStateMatrix & outQ,
                            LiveThetaMatrix & outDeltaBTheta) const noexcept;
  /// Cov(n(tA), n(tB)) for tOrigin <= tA <= tB, where n(t) is the process noise the recorded segments
  /// have added to the live state since tOrigin. A state inside a segment branches off the segment's
  /// start: it takes the part I + alpha (F - I) of the transition and alpha of the noise, and two states
  /// of one segment share the smaller part of that noise. False when the segments leave a gap.
  bool integrateSharedNoise(
    std::int64_t tOriginNs, std::int64_t tANs, std::int64_t tBNs, int dX, LiveStateMatrix & outCovAB) const noexcept;

  bool empty() const noexcept { return ckptCount_ == 0; }
  std::size_t size() const noexcept { return ckptCount_; }
  const ScanCheckpoint * latest() const noexcept { return (ckptCount_ == 0) ? nullptr : &ckptAt(ckptCount_ - 1); }
  ScanCheckpoint * latestMutable() noexcept { return (ckptCount_ == 0) ? nullptr : &ckptAt(ckptCount_ - 1); }
  /// The checkpoint of this scan sequence and epoch; null once it left the ring.
  ScanCheckpoint * findMutable(std::uint64_t exportEpoch, std::uint64_t scanSequence) noexcept;
  /// The checkpoint of this epoch whose stamp lies nearest targetNs, no further from it than toleranceNs; null
  /// when none does.
  const ScanCheckpoint *
  nearest(std::uint64_t exportEpoch, std::int64_t targetNs, std::int64_t toleranceNs) const noexcept;
  /// A released base leaves every checkpoint, so its entries are free for a base pinned afterwards.
  void dropPinnedCross(const RetiredPinIdentity & retired) noexcept;
  std::int64_t earliestStampNs() const noexcept;
  std::int64_t latestStampNs() const noexcept;

private:
  const ScanCheckpoint & ckptAt(std::size_t logicalIdx) const noexcept
  {
    return checkpoints_[(ckptHead_ + logicalIdx) % capacity_];
  }
  ScanCheckpoint & ckptAt(std::size_t logicalIdx) noexcept
  {
    return checkpoints_[(ckptHead_ + logicalIdx) % capacity_];
  }
  const CausalImuSegment & imuAt(std::size_t logicalIdx) const noexcept
  {
    return imuSegments_[(imuHead_ + logicalIdx) % kMaxCausalImuSegments];
  }
  CausalImuSegment & imuAt(std::size_t logicalIdx) noexcept
  {
    return imuSegments_[(imuHead_ + logicalIdx) % kMaxCausalImuSegments];
  }
  std::optional<ReconstructedEndpoint> reconstructFromCheckpoint(const ScanCheckpoint & ckpt,
                                                                 std::int64_t targetNs) const;

  std::size_t capacity_ = kCheckpointRingCapacity;
  std::vector<ScanCheckpoint> checkpoints_;
  std::size_t ckptHead_ = 0;
  std::size_t ckptCount_ = 0;
  std::vector<CausalImuSegment> imuSegments_;
  std::size_t imuHead_ = 0;
  std::size_t imuCount_ = 0;
};

struct CompanionConfig
{
  MapInsertionPoseMode mapInsertionMode = MapInsertionPoseMode::kImuTiltLevelled;
  B2CappedConfig keyframeConfig = B2CappedConfig::schemeBeta();
  Id128 producerInstance{};
  Hash256 contractHash{};
  Hash256 modelId{};
  std::string clockDomain = "steady";
  std::uint64_t clockEpoch = 1;
  std::uint16_t thetaCols = 0;
  std::vector<ThetaColumnGroup> thetaLayout;
  bool priorMapActive = false;
  bool hasProvenTiltMotionBound = false;
  BoundBlock provenTiltMotionBound;
  Hash256 clockCalibrationRef{};
  Hash256 pointCalibrationRef{};
  // False while the producer feeds the prediction steps but not every measurement update of the main
  // filter: the covariance then misses those updates, and every relative says so with kUnknown.
  bool liveSourcesWitnessed = true;
  // The live state's attitude error is in the body frame, and the endpoint Jacobian turns it into the
  // odometry frame with the endpoint's own rotation: an endpoint reconstructed between two scans takes
  // the rotation reconstructed for it, not its checkpoint's.
  bool bodyFrameAttitudeError = false;
};

struct ImuStepWitness
{
  std::int64_t tStartNs = 0;
  std::int64_t tEndNs = 0;
  Eigen::MatrixXd fStep;
  Eigen::MatrixXd qStep;
  Eigen::MatrixXd bThetaStep;
  Eigen::Vector3d pEndOdom = Eigen::Vector3d::Zero();
  Eigen::Quaterniond qEndOdom = Eigen::Quaterniond::Identity();
  Vector6d timeJacobianEndOdom = Vector6d::Zero();
};

struct TiltWindowCloseWitness
{
  bool closed = false;
  bool windowStatic = true;
  Eigen::MatrixXd psiClose;     // dX x dX
  Eigen::MatrixXd qEdge;        // dX x dX
  Eigen::MatrixXd bThetaClose;  // dX x dTheta
};

struct LidarUpdateWitness
{
  SkfPackedUpperStorage::Matrix18d aTop18 = SkfPackedUpperStorage::Matrix18d::Identity();
  std::vector<std::uint16_t> hitSlots;
  Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic> wTop18;
  Eigen::Matrix<double, kLiveUpdateDim, Eigen::Dynamic> cThetaTop18;
  SkfPackedUpperStorage::Matrix18d qKTop18 = SkfPackedUpperStorage::Matrix18d::Zero();
  bool degraded = false;
  // A row matched a map point that no keyframe accounts for, and the gain took the point as exact: the
  // update brings an error in that the covariance does not hold.
  bool unanchoredRows = false;
  bool decoupledLivePrior = false;
};

struct MapWriteWitness
{
  WritePoseKey writeKey;
  double scanTimeSec = 0.0;
  Eigen::Vector3d positionOdom = Eigen::Vector3d::Zero();
  Eigen::Quaterniond rotationOdom = Eigen::Quaterniond::Identity();
  bool parked = false;
  double parkedDurationSec = 0.0;
  double onlinePointSigma3mM = 0.0;
  Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic> fWriteClone;  // 6 x dX
  Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic> lWriteTheta;  // 6 x dTheta
  std::optional<Matrix6d> gammaAnchorToCurOverride;
  std::optional<RevisitGateInput> revisitGateOverride;
  bool useCompanionRelCovForRevisit = true;
};

struct MapWriteResult
{
  AnchorDecision decision;
  Matrix6d intraAnchorDeltaSigmaOdom = Matrix6d::Zero();
};

enum class EpochTransitionKind : std::uint8_t
{
  kEnterLost = 1,
  kCommitRecoveryEpochOnCurrentMap = 2,
  kResetFilterOnly = 3,
  kResetMapOnly = 4,
  kResetMapAndFilter = 5,
  kSetPriorMapActive = 6,
};

struct EpochTransition
{
  EpochTransitionKind kind = EpochTransitionKind::kEnterLost;
  bool incrementCoordinateEpoch = false;
  bool priorMapActive = false;
  std::optional<Eigen::MatrixXd> resetPLl;
  std::optional<Eigen::MatrixXd> resetJL;
  std::optional<LiveXiMatrix> resetML;
  std::optional<EndpointSummary> resetEndpoint;
  std::optional<Eigen::MatrixXd> resetFBaseLive;
  std::optional<Eigen::MatrixXd> resetLBaseTheta;
  // With resetPLl: the state the reset covariance describes went on from a history this companion did not
  // follow to the end. The covariance is replaced; what the state carries of unmodelled error, and how it
  // depends on the parameters, is not known, and the epoch that starts here says so of both.
  bool unwitnessedHistory = false;
  std::optional<double> lidarThetaScale;
  std::optional<double> wheelThetaScale;
  std::optional<double> xiScale;
  bool liveResetAlreadyDoubled = false;
};

struct EpochHealthSnapshot
{
  Id128 producerInstance{};
  std::uint64_t exportEpoch = 0;
  std::uint64_t coordinateEpoch = 0;
  std::uint32_t mapGeneration = 0;
  FrontendHealth health = FrontendHealth::kUnspecified;
  Availability availability = Availability::kUnspecified;
  UnavailableReason unavailableReason = UnavailableReason::kNone;
  ClockStamp completeThrough;
  std::size_t activePinHandles = 0;
  std::size_t activePinnedSlots = 0;
  std::size_t activeTrackerPinnedSlots = 0;
  std::size_t activeSpatialKeyframes = 0;
  bool overflowLatched = false;
};

/// The relative from a checkpoint about a lag before the latest committed scan to that scan, for the producer's
/// diagnostics: the evidence a consumer whose base was pinned at the checkpoint would be given, and the blocks it
/// was made of, in the tangent the companion holds them in (exportPoseJacobian()).
struct PairwiseCheckpointDiagnostic
{
  bool paired = false;      // a checkpoint of the epoch stood within the tolerance of the lag
  std::uint64_t scanA = 0;  // the companion's committed-scan sequence of the checkpoint
  std::uint64_t scanB = 0;  // and of the latest committed scan
  double stampASec = 0.0;
  double stampBSec = 0.0;
  RelativeEvidenceV2 evidence;
  PairwiseSlotBlocks blocksOdom;  // set when the evidence is available
};

class FixedMapSkfCompanion
{
public:
  FixedMapSkfCompanion() = default;

  bool initialize(const CompanionConfig & cfg,
                  const Eigen::Ref<const Eigen::MatrixXd> & initPLl,
                  const Eigen::Ref<const Eigen::MatrixXd> & initJL,
                  const EndpointSummary & initEndpoint,
                  const Eigen::Ref<const Eigen::MatrixXd> & initFBaseLive,
                  const Eigen::Ref<const Eigen::MatrixXd> & initLBaseTheta,
                  const LiveXiMatrix * initML = nullptr);

  bool onImuStep(const ImuStepWitness & witness);
  /// One scan's prediction: every sub-step enters the causal ring as it is, and the live state takes
  /// their exact product in one step.
  bool predictImu(const ScanImuCompound & compound);
  // Record an IMU segment after the latest committed scan for read-only causal reconstruction
  // without mutating live storage_ (used for virtual GNSS endpoint reconstruction).
  bool recordCausalImuSegment(const CausalImuSegment & segment);
  bool onTiltWindowClose(const TiltWindowCloseWitness & witness);
  bool onLidarClusterUpdate(const LidarUpdateWitness & witness);
  /// What the main filter did to its covariance after its measurement update, at the live state's stamp, as
  /// one linear step: P = A P A^T + Q. The keyframes' covariance with the live state follows A, and
  /// bThetaPost is what the step adds to the live state's sensitivity to the parameters.
  bool onLiveJosephStep(const LiveStateMatrix & aPost,
                        const LiveStateMatrix & qPost,
                        const LiveThetaMatrix & bThetaPost,
                        const LiveXiMatrix * bXiPost = nullptr,
                        double xiDecay = 1.0,
                        bool decoupledLivePrior = false);
  /// The live state took in something whose error no covariance here relates to it: a past pose of the filter
  /// it was set or pulled to. Every relative of the epoch says from here on that its stochastic part is not
  /// known, and so does every keyframe cloned meanwhile.
  void onUnwitnessedSource() noexcept;
  bool onScanCommitted(const EndpointSummary & committedEndpoint,
                       const Eigen::Ref<const Eigen::MatrixXd> & fBaseLive,
                       const Eigen::Ref<const Eigen::MatrixXd> & lBaseTheta);
  MapWriteResult onMapWriteCommitted(const MapWriteWitness & witness);
  void onNonWriteScan(double scanTimeSec, double dtSec, const Eigen::Vector3d & positionOdom, bool parked) noexcept;
  std::size_t onWritePosesRetired(const std::vector<WritePoseKey> & retiredKeys);

  SlotAllocResult allocateInternalAnchor(
    const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & fClone,
    const Eigen::Ref<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic>> & lTheta) noexcept;
  bool applyStaticHold(std::uint16_t internalAnchorSlot, double velSigma) noexcept;
  bool retireInternalAnchor(std::uint16_t internalAnchorSlot) noexcept;

  bool onEpochTransition(const EpochTransition & transition);
  /// The scan's own verdict on itself. LOST stays until a recovery epoch commits.
  void reportScanDegraded(bool degraded) noexcept;

  /// Why no base can be pinned at this stamp, whatever slots are free; kNone when one can.
  PinError checkPinPreconditions(const ClockStamp & targetStamp) const noexcept;
  PinOutcome pinBase(const ConsumerId & consumer,
                     ConsumerRole role,
                     const ClockStamp & targetStamp,
                     const ObservationId & callerObsId,
                     bool reclaimSingleInstanceRole = false);

  ReleaseStatus releaseBase(const ConsumerId & consumer, std::uint64_t handleId) noexcept;
  /// Releases every base another consumer still holds under a single-instance role; the count released.
  std::size_t reclaimSingleInstanceRoleSlots(ConsumerRole role, const ConsumerId & activeConsumer) noexcept;

  RelativeEvidenceV2 queryRelativeBetweenPins(std::uint64_t baseHandleId, std::uint64_t targetHandleId) const;
  RelativeEvidenceV2 queryRelativeToStamp(std::uint64_t baseHandleId, const ClockStamp & targetStamp) const;
  RelativeEvidenceV2 queryRelativeToCurrent(std::uint64_t baseHandleId) const;
  /// The relative from the checkpoint whose stamp lies nearest targetLagSec before the latest committed scan,
  /// within toleranceSec, to that scan: what queryRelativeToCurrent() gives a base pinned at the checkpoint.
  /// The checkpoint's column runs through the journal here, on the stack: no slot is taken and nothing of the
  /// companion changes. Not paired while the live state has moved past the latest committed scan.
  PairwiseCheckpointDiagnostic queryCheckpointToCurrentDiagnostic(double targetLagSec = 1.0,
                                                                  double toleranceSec = 0.05) const;

  EpochHealthSnapshot queryEpochHealth() const;

  const CompanionConfig & config() const noexcept { return cfg_; }
  const SkfPackedUpperStorage & storage() const noexcept { return storage_; }
  const SpatialKeyframeManager & keyframeManager() const noexcept { return kfMgr_; }
  const PinRegistry & pinRegistry() const noexcept { return pins_; }
  const CausalCheckpointRing & checkpointRing() const noexcept { return ckptRing_; }

  std::uint64_t exportEpoch() const noexcept { return exportEpoch_; }
  std::uint64_t coordinateEpoch() const noexcept { return coordinateEpoch_; }
  std::uint32_t mapGeneration() const noexcept { return mapGeneration_; }
  bool isInitialized() const noexcept { return initialized_; }
  bool isPriorMapActive() const noexcept { return priorMapActive_; }
  bool isPreEpochAnchorsDecoupled() const noexcept { return preEpochAnchorsDecoupled_; }
  bool isLiveResetAlreadyDoubled() const noexcept { return liveResetAlreadyDoubled_; }
  // Whether the live state currently carries an error source its covariance does not model.
  SourceRelationship stochasticRelationship() const noexcept { return stochasticRelationship_; }
  /// The oldest stamp a base can still be pinned at.
  std::int64_t pinHorizonFloorNs() const noexcept;
  const ClockStamp & latestCommittedStamp() const noexcept { return latestEndpoint_.stamp; }
  std::int64_t latestCommittedStampNs() const noexcept { return latestEndpoint_.stamp.ns; }
  /// The stamp the live covariance stands at: the next scan's prediction steps start there.
  std::int64_t liveStateStampNs() const noexcept { return liveStateStampNs_; }
  const LiveStateMatrix & liveCovariance() const noexcept { return storage_.pLl(); }
  std::size_t replayHeapBytes() const noexcept { return replayLog_.heapBytes() + replay_.heapBytes(); }

private:
  struct PastPinPlan
  {
    const ScanCheckpoint * checkpoint = nullptr;
    ReconstructedEndpoint recon;
    Row6xLiveMatrix fClone;
    JacobianThetaMatrix lClone;
    Matrix6d qExtra = Matrix6d::Zero();
    Matrix6d pSelf = Matrix6d::Zero();
    JacobianThetaMatrix jSelf;
    SlotXiMatrix mSelf = SlotXiMatrix::Zero();
    LiveBy6Matrix column;
  };

  bool preparePastPin(const ClockStamp & targetStamp, PastPinPlan & plan);
  bool replayPastPin(const ClockStamp & targetStamp, PastPinPlan & plan);
  PinOutcome commitPastPin(const ConsumerId & consumer,
                           ConsumerRole role,
                           const ClockStamp & targetStamp,
                           const ObservationId & callerObsId,
                           const PastPinPlan & plan);
  bool sharedPinNoise(const PassivePredictOp & step,
                      std::int64_t pinStampNs,
                      const Row6xLiveMatrix & fBaseLive,
                      LiveBy6Matrix & outDelta) const;
  void foldSharedNoiseIntoVirtualPins(const PassivePredictOp & step);
  bool prepareRevisitGate(const MapWriteWitness & witness,
                          const AnchorScanContext & scanCtx,
                          RevisitGateInput & outGate) const;
  PinOutcome pinFromLiveState(const ConsumerId & consumer,
                              ConsumerRole role,
                              const ClockStamp & targetStamp,
                              const ObservationId & callerObsId,
                              bool reclaimSingleInstanceRole = false);
  std::size_t reclaimForeignRoleSlotsExceptStamp(ConsumerRole role,
                                                 const ConsumerId & activeConsumer,
                                                 const ClockStamp & keepStamp) noexcept;
  bool validateTransitionResets(const EpochTransition & transition) const noexcept;
  void finishEpochTransition(const EpochTransition & transition);
  void applyResetPartitionScales(const EpochTransition & transition) noexcept;
  bool applyRecoveryEpochTransition(const EpochTransition & transition);
  bool applyResetFilterOnlyTransition(const EpochTransition & transition);
  bool applyResetMapAndFilterTransition(const EpochTransition & transition);
  bool preparePinCloneMatrices(const ClockStamp & targetStamp,
                               EndpointSummary & pinEndpoint,
                               Row6xLiveMatrix & fClone,
                               JacobianThetaMatrix & lClone,
                               Matrix6d & qExtra,
                               std::optional<ReconstructedEndpoint> & reconOpt) const;
  void accumulateVirtualPinSharedNoise(std::uint16_t storageSlot,
                                       const ClockStamp & targetStamp,
                                       const Matrix6d & qExtra,
                                       const ReconstructedEndpoint & recon);
  void pushCurrentCheckpoint();
  RelativeEvidenceV2 makeUnavailableEvidence(FrontendHealth health, UnavailableReason reason) const;
  RelativeEvidenceV2 buildPairwiseEvidence(const EndpointSummary & epA,
                                           const EndpointSummary & epB,
                                           const PairwiseSlotBlocks & blocks,
                                           bool sameLiveClone) const;
  bool replayCheckpointColumn(const ScanCheckpoint & ckpt, LiveBy6Matrix & column) const;
  bool hitsUnknownStochasticAnchor(const LidarUpdateWitness & witness) const noexcept;
  void clearUnknownStochasticAnchors() noexcept;
  void computeAvailability(Availability & outAvail, UnavailableReason & outReason) const noexcept;

  CompanionConfig cfg_{};
  SkfPackedUpperStorage storage_;
  SpatialKeyframeManager kfMgr_;
  PinRegistry pins_;
  CausalCheckpointRing ckptRing_;
  // What happened to the live state after each checkpoint of the ring, and the run of a base pinned
  // afterwards through it.
  PassiveReplayLog replayLog_;
  PassiveColumnReplay replay_;

  bool initialized_ = false;
  bool thetaCapacityExceeded_ = false;
  bool priorMapActive_ = false;
  bool touchedPreEpochAnchor_ = false;
  bool preEpochAnchorsDecoupled_ = true;
  bool liveResetAlreadyDoubled_ = true;
  // The Stage 1 walking tilt window puts an error into the live state that P_LL does not model. It stays
  // there until the live covariance is reset, and every spatial keyframe cloned meanwhile carries it too.
  bool liveHasUnknownStochastic_ = false;
  // The epoch started from a state whose dependence on the parameters was not carried over
  // (EpochTransition::unwitnessedHistory): its relatives name every parameter group as unknown.
  bool thetaHistoryUnknown_ = false;
  std::vector<std::uint8_t> slotHasUnknownStochastic_;
  // Bumped whenever the live covariance or its mapping to the current endpoint changes. A committed-scan
  // pin cloned at the current revision is the same random variable as the current endpoint.
  std::uint64_t liveRevision_ = 1;

  std::uint64_t exportEpoch_ = 1;
  std::uint64_t coordinateEpoch_ = 1;
  std::uint32_t mapGeneration_ = 1;
  std::uint64_t scanSequence_ = 0;

  FrontendHealth health_ = FrontendHealth::kUnspecified;
  SourceRelationship stochasticRelationship_ = SourceRelationship::kKnown;
  BoundBlock stochasticBound_{};

  ClockStamp completeThrough_{};
  std::int64_t epochStartStampNs_ = 0;
  std::int64_t liveStateStampNs_ = 0;
  EndpointSummary latestEndpoint_{};
  Row6xLiveMatrix latestFBaseLive_;
  JacobianThetaMatrix latestLBaseTheta_;
  std::vector<std::uint16_t> retiredSlotsScratch_;
};

}  // namespace lio_slam_core::fe_export_v2

// The inline definitions. That file includes this one back so that it also compiles when a consumer reaches it
// first: the one intended include cycle, reported on this line in that case.
// NOLINTNEXTLINE(misc-header-include-cycle)
#include <fast_lio_interfaces/fe_export_v2/detail/fixed_map_skf_companion_impl.hpp>
