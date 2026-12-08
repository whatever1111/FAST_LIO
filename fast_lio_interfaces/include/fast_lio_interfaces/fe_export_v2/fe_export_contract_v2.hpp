#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace lio_slam_core::fe_export_v2
{

inline constexpr std::uint32_t kContractVersionV2 = 2;
inline constexpr std::size_t kMaxPinnedBases = 8;
inline constexpr std::size_t kMaxTrackerPinnedSlots = 4;  // 557e v2 ruling Q4
inline constexpr std::size_t kMaxPinHandles = 16;
inline constexpr std::size_t kMaxInternalAnchors = 2;  // Stationary hold + runaway rollback
inline constexpr int kPoseTangentDim = 6;
inline constexpr int kPositionDim = 3;
inline constexpr int kRotationDim = 3;
inline constexpr int kLiveUpdateDim = 18;           // K_tilt == 0 => d_update == 18 always
inline constexpr int kTiltStateDim = 12;            // ImuTiltReference Markov state dimension
inline constexpr int kLiveDimStage1Levelled = 30;   // 18 main + 12 ImuTiltReference
inline constexpr int kLiveDimStage2MainPose = 18;   // 18 main only
inline constexpr int kMaxThetaCols = 32;            // Hard capacity; >32 is rejected, never truncated
inline constexpr int kGaitBiasDim = 3;              // 3D Gauss-Markov gait velocity bias consider state
inline constexpr double kGaitBiasTauSec = 5.0;      // 5 s gait bias correlation time constant
inline constexpr double kGaitBiasCutoffSec = 25.0;  // 5 * tau exact decorrelation cutoff

inline double gaitBiasDecay(double dtSec) noexcept
{
  if (!std::isfinite(dtSec) || dtSec <= 0.0) {
    return 1.0;
  }
  if (dtSec >= kGaitBiasCutoffSec) {
    return 0.0;
  }
  return std::exp(-dtSec / kGaitBiasTauSec);
}

inline constexpr double kQuaternionUnitNormTolerance = 1e-6;
inline constexpr double kCovarianceSymmetryTolerance = 1e-10;
inline constexpr double kCovariancePsdMinEigenTolerance = -1e-10;

inline constexpr std::size_t kId128Bytes = 16;
inline constexpr std::size_t kHash256Bytes = 32;

using Id128 = std::array<std::uint8_t, kId128Bytes>;
using Hash256 = std::array<std::uint8_t, kHash256Bytes>;
using Matrix6d = Eigen::Matrix<double, kPoseTangentDim, kPoseTangentDim>;
using Vector6d = Eigen::Matrix<double, kPoseTangentDim, 1>;
using Matrix6x12d = Eigen::Matrix<double, kPoseTangentDim, 2 * kPoseTangentDim>;
using JacobianThetaMatrix =
  Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic, Eigen::RowMajor, kPoseTangentDim, kMaxThetaCols>;
using LiveStateMatrix = Eigen::
  Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, kLiveDimStage1Levelled, kLiveDimStage1Levelled>;
using LiveThetaMatrix =
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, kLiveDimStage1Levelled, kMaxThetaCols>;
using LiveXiMatrix =
  Eigen::Matrix<double, Eigen::Dynamic, kGaitBiasDim, Eigen::ColMajor, kLiveDimStage1Levelled, kGaitBiasDim>;
using SlotXiMatrix = Eigen::Matrix<double, kPoseTangentDim, kGaitBiasDim>;
using Row6xLiveMatrix =
  Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic, Eigen::RowMajor, kPoseTangentDim, kLiveDimStage1Levelled>;
using LiveBy6Matrix =
  Eigen::Matrix<double, Eigen::Dynamic, kPoseTangentDim, Eigen::ColMajor, kLiveDimStage1Levelled, kPoseTangentDim>;

enum class MapInsertionPoseMode : std::uint8_t
{
  kImuTiltLevelled = 1,  // Stage 1: ImuTiltReference supplies roll/pitch (d_x = 30, d_update = 18)
  kMainFilterPose = 2,   // Stage 2: state_point.rot writes map directly (d_x = 18, d_update = 18)
};

enum class ConsumerRole : std::uint8_t
{
  kUnspecified = 0,
  kYawTracker = 1,  // Enforces <= kMaxTrackerPinnedSlots (4) physical slots
  kGraphBackend = 2,
  kLoopAudit = 3,
  kDiagnostics = 4,
  kGnssAlignment = 5,
};

/// A role one consumer process holds at a time: a new consumer of it takes over the old one's bases.
constexpr bool isSingleInstanceRole(ConsumerRole role) noexcept
{
  return role == ConsumerRole::kYawTracker || role == ConsumerRole::kGnssAlignment;
}

enum class Availability : std::uint8_t
{
  kUnspecified = 0,
  kAvailable = 1,
  kNotAvailable = 2,
};

enum class FrontendHealth : std::uint8_t
{
  kUnspecified = 0,
  kHealthy = 1,
  kDegraded = 2,
  kLost = 3,
};

// Append-only per 557e ruling #2 & v2 Q1: 1 (kStaticBlockCut) is permanently reserved.
enum class BoundMethod : std::uint8_t
{
  kUnspecified = 0,
  kStaticBlockCut = 1,
  kExactSpatialKeyframe = 2,
};

enum class UnavailableReason : std::uint8_t
{
  kNone = 0,
  kDeadlineExceeded = 1,
  kResourceOverflow = 2,  // M_max spatial keyframe pool exhausted (main map untouched)
  kHistoryIncomplete = 3,
  kSelfCheckFailed = 4,
  kPriorMapSourceUnknown = 5,     // 557e ruling #3
  kFrontendLost = 6,              // 557e ruling #4 (Q8)
  kThetaColCapacityExceeded = 7,  // 557e v2 ruling Q3: d_Theta > kMaxThetaCols (never truncate)
};

// Strictly 4 values (0..3) per 557e v2 ruling Q2: describes correlation ONLY, never magnitude bound.
enum class SourceRelationship : std::uint8_t
{
  kUnspecified = 0,
  kKnown = 1,
  kProvenIndependent = 2,
  kUnknown = 3,
};

// Orthogonal magnitude-envelope kind per export-contract.md & 557e v2 ruling Q2.
enum class BoundKind : std::uint8_t
{
  kUnspecified = 0,
  kFiniteComponentBound = 1,  // lower.size() == upper.size() == dim, finite, lower <= upper, non-zero sourceRef
  kUnknown = 2,               // lower and upper MUST be empty
};

struct BoundBlock
{
  Id128 blockId{};
  BoundKind kind = BoundKind::kUnknown;
  std::vector<double> lower;
  std::vector<double> upper;
  Id128 unitFrameRef{};
  Hash256 sourceRef{};
};

enum class EndpointConstruction : std::uint8_t
{
  kUnspecified = 0,
  kCommittedFeScan = 1,
  kCausalImuReconstruction = 2,
};

enum class PinError : std::uint8_t
{
  kNone = 0,
  kFrontendLost = 1,
  kPriorMapSourceUnknown = 2,
  kTargetBeforeCheckpointHorizon = 3,
  kTargetInFuture = 4,
  kClockDomainMismatch = 5,
  kObservationIdConflict = 6,
  kPinCapacityExceeded = 7,        // 8 physical slots or 16 handles exhausted
  kTrackerSlotQuotaExceeded = 8,   // ConsumerRole::kYawTracker already holds 4 physical slots
  kCompanionResourceOverflow = 9,  // Spatial keyframe M_max overflow latched in current epoch
  kThetaColCapacityExceeded = 10,  // Companion latched due to d_Theta > kMaxThetaCols
  kConsumerSuperseded = 11,        // A newer session holds this consumer's single-instance role
};

enum class ReleaseStatus : std::uint8_t
{
  kOk = 0,
  kAlreadyReleased = 1,
  kEpochExpired = 2,
  kConsumerMismatch = 3,
};

enum class ThetaGroupKind : std::uint8_t
{
  kUnspecified = 0,
  kPrimaryLidarImuExtrinsic = 1,  // 6 cols: [dt_LI(3, m); dtheta_LI(3, rad)] -> ADP-014 + ADP-002
  kSecondaryHeadExtrinsic = 2,    // 6 cols: [dt_L1_Lh(3, m); dtheta_L1_Lh(3, rad)] -> ADP-047 + ADP-048
  kHeadTimeOffset = 3,            // 1 col:  [dtau_h(1, s)] -> ADP-001 + ADP-015
  kTiltStaticAccelBias = 4,       // 3 cols: [dba_tilt(3, m/s^2)] -> ADP-003 + ADP-018 (Stage 1 only)
  kWheelRigidExtrinsic = 5,       // 6 cols: [dr/sigma_r(3); -dtheta_m/sigma_m(3)], standardized -> unit prior I_6
};

enum class ValidateStatus : std::uint8_t
{
  kOk = 0,
  kUnsupportedContractVersion = 1,
  kInvalidAvailabilityOrHealth = 2,
  kNumericPayloadForbiddenWhenUnavailable = 3,
  kInvalidRelationship = 4,
  kInvalidBoundBlock = 5,
  kThetaColCapacityExceeded = 6,  // Explicit non-truncation error when thetaCols > 32
  kThetaLayoutMismatch = 7,
  kNonFiniteOrAsymmetricMatrix = 8,
  kInvalidEndpointOrderOrQuaternion = 9,
};

struct ClockStamp
{
  std::string clockDomain;
  std::uint64_t clockEpoch = 0;
  std::int64_t ns = 0;

  bool operator==(const ClockStamp & other) const noexcept
  {
    return clockEpoch == other.clockEpoch && ns == other.ns && clockDomain == other.clockDomain;
  }

  bool operator!=(const ClockStamp & other) const noexcept { return !(*this == other); }
};

struct ThetaColumnGroup
{
  ThetaGroupKind kind = ThetaGroupKind::kUnspecified;
  std::uint8_t headIndex = 0;   // 1-based for head-specific groups; 0 for rig-wide groups
  std::uint16_t colOffset = 0;  // Contiguous starting column in jTheta
  std::uint16_t colDim = 0;     // expectedThetaGroupDim(kind)
  Hash256 calibrationRef{};     // Domain-separated SHA-256 binding to the calibration the columns are taken at
  SourceRelationship relationship = SourceRelationship::kUnspecified;
  BoundBlock bound;  // Orthogonal magnitude bound (kind = kUnknown when unbounded)
};

struct EndpointSummary
{
  Id128 endpointId{};
  std::uint64_t pinHandleId = 0;
  ClockStamp stamp;
  Eigen::Vector3d pOdomBase = Eigen::Vector3d::Zero();
  Eigen::Quaterniond qOdomBase = Eigen::Quaterniond::Identity();
  Vector6d timeJacobianOdom = Vector6d::Zero();
  EndpointConstruction construction = EndpointConstruction::kUnspecified;
  Hash256 inputCutId{};
  Hash256 clockCalibrationRef{};
  Hash256 pointCalibrationRef{};
};

struct RelativeEvidenceV2
{
  std::uint32_t contractVersion = kContractVersionV2;
  Hash256 contractHash{};
  Id128 producerInstance{};
  std::uint64_t exportEpoch = 0;
  std::uint64_t coordinateEpoch = 0;
  std::uint32_t mapGeneration = 0;
  Hash256 modelId{};

  Availability availability = Availability::kUnspecified;
  FrontendHealth health = FrontendHealth::kUnspecified;
  UnavailableReason unavailableReason = UnavailableReason::kNone;
  BoundMethod boundMethod = BoundMethod::kUnspecified;

  // Orthogonal stochastic relationship (0..3) and magnitude BoundBlock (557e v2 Q2).
  SourceRelationship stochasticRelationship = SourceRelationship::kUnspecified;
  BoundBlock stochasticBound;
  std::vector<BoundBlock> linearizationRemainder;

  EndpointSummary endpointA;
  EndpointSummary endpointB;

  Eigen::Vector3d dRelBa = Eigen::Vector3d::Zero();
  Eigen::Quaterniond qRelBaBb = Eigen::Quaterniond::Identity();

  bool hasNumericPayload = false;
  Matrix6d sigmaStoch = Matrix6d::Zero();
  std::uint16_t thetaCols = 0;
  std::vector<ThetaColumnGroup> thetaLayout;
  JacobianThetaMatrix jTheta = JacobianThetaMatrix::Zero(kPoseTangentDim, 0);
};

struct SynthesizedRelativeCovariance
{
  ValidateStatus validation = ValidateStatus::kOk;
  bool admissible = false;
  bool usedBoundedEnvelope = false;
  Matrix6d sigmaGaussian = Matrix6d::Zero();    // Known/independent second-moment contribution
  Matrix6d sigmaTotalUpper = Matrix6d::Zero();  // Includes worst-case envelope of FINITE_COMPONENT_BOUND groups
};

template<std::size_t N>
inline bool isNonZeroBytes(const std::array<std::uint8_t, N> & bytes) noexcept
{
  return std::any_of(bytes.begin(), bytes.end(), [](std::uint8_t b) noexcept { return b != 0; });
}

inline bool isValidSourceRelationship(SourceRelationship rel) noexcept
{
  return rel == SourceRelationship::kKnown || rel == SourceRelationship::kProvenIndependent ||
         rel == SourceRelationship::kUnknown;
}

inline bool isValidBoundKind(BoundKind kind) noexcept
{
  return kind == BoundKind::kFiniteComponentBound || kind == BoundKind::kUnknown;
}

inline std::uint16_t expectedThetaGroupDim(ThetaGroupKind kind) noexcept
{
  constexpr std::uint16_t kExtrinsicDim = 6;
  constexpr std::uint16_t kTimeOffsetDim = 1;
  constexpr std::uint16_t kTiltAccelBiasDim = 3;
  switch (kind) {
    case ThetaGroupKind::kPrimaryLidarImuExtrinsic:
    case ThetaGroupKind::kSecondaryHeadExtrinsic:
    case ThetaGroupKind::kWheelRigidExtrinsic:
      return kExtrinsicDim;
    case ThetaGroupKind::kHeadTimeOffset:
      return kTimeOffsetDim;
    case ThetaGroupKind::kTiltStaticAccelBias:
      return kTiltAccelBiasDim;
    case ThetaGroupKind::kUnspecified:
      return 0;
  }
  return 0;
}

inline bool isValidUnitQuaternion(const Eigen::Quaterniond & q) noexcept
{
  if (!std::isfinite(q.w()) || !std::isfinite(q.x()) || !std::isfinite(q.y()) || !std::isfinite(q.z())) {
    return false;
  }
  return std::abs(q.squaredNorm() - 1.0) <= kQuaternionUnitNormTolerance;
}

inline Eigen::Matrix3d skewSymmetric(const Eigen::Vector3d & v) noexcept
{
  Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
  m(0, 1) = -v.z();
  m(0, 2) = v.y();
  m(1, 0) = v.z();
  m(1, 2) = -v.x();
  m(2, 0) = -v.y();
  m(2, 1) = v.x();
  return m;
}

bool validateBoundBlock(const BoundBlock & bound, std::size_t expectedDim) noexcept;

ValidateStatus validateThetaLayout(std::uint16_t thetaCols, const std::vector<ThetaColumnGroup> & thetaLayout) noexcept;

ValidateStatus validateRelativeEvidenceV2(const RelativeEvidenceV2 & ev) noexcept;

// Validate flat row-major wire Jacobian buffer before constructing an Eigen::Map (Q3 non-truncation).
ValidateStatus mapWireJacobianTheta(std::uint16_t thetaCols,
                                    const std::vector<double> & flatRowMajor,
                                    JacobianThetaMatrix & out) noexcept;

// Domain-separated deterministic SHA-256 calibration ledger binding (zero external dependencies).
Hash256 makeAdpCalibrationRef(const std::string & adpLedgerId,
                              const std::string & parentFrame,
                              const std::string & childFrame,
                              const double * nominalMean,
                              std::size_t nominalCount,
                              const Hash256 & provenanceArtifactHash) noexcept;

// 64 lowercase hex digits as a hash, the form a calibration ledger's digest is configured in; false, and
// `out` unchanged, for anything else.
bool parseHash256Hex(const std::string & hex, Hash256 & out) noexcept;

// The calibration ledger's items (ADP numbers) a parameter group of this kind is the calibration of;
// nullptr for a kind the ledger has no entry for.
const char * ledgerItemsOf(ThetaGroupKind kind) noexcept;

// The reference a parameter group carries when it was linearized at the calibration ledger with this
// digest. Producer and consumer both make it here, so a group is weighed by a ledger exactly when both run
// with that ledger. The zero hash for a kind the ledger has no entry for.
Hash256 makeLedgerCalibrationRef(ThetaGroupKind kind, const Hash256 & ledgerDigest) noexcept;

// The reference a wheel rigid-extrinsic group carries. Its columns are in units of their own standard deviation,
// so its prior is the unit matrix, whatever calibration ledger producer and consumer run with or without.
Hash256 makeUnitWheelCalibrationRef() noexcept;

// The reference a group of the primary lidar's extrinsic or of its time offset carries when the producer runs
// without a calibration ledger. No ledger makes it, so no consumer gives the group a prior: the producer keeps
// its columns at zero.
Hash256 makeUnconfiguredLidarCalibrationRef(ThetaGroupKind kind) noexcept;

// The parameter groups of a lidar extrinsic that is held fixed at the ledger's calibration: the primary
// lidar's and, on a rig with a second head, that head's. `relationship` is what the producer can say of
// their part in the covariance it exports.
std::vector<ThetaColumnGroup>
makeFixedExtrinsicThetaLayout(const Hash256 & ledgerDigest, bool secondHead, SourceRelationship relationship);

// Consumer-side orthogonal admissibility gate and worst-case second-moment synthesizer.
SynthesizedRelativeCovariance
synthesizeRelativeCovariance(const RelativeEvidenceV2 & ev,
                             const Eigen::Ref<const Eigen::MatrixXd> & sigmaThetaPrior) noexcept;

inline SynthesizedRelativeCovariance
evaluateConsumerCovariance(const RelativeEvidenceV2 & ev,
                           const Eigen::Ref<const Eigen::MatrixXd> & sigmaThetaPrior) noexcept
{
  return synthesizeRelativeCovariance(ev, sigmaThetaPrior);
}

// Relative-pose Jacobian J_ab mapping [e_a; e_b] (O-left, pos-first) to xi_ab (B_a-left, pos-first).
Matrix6x12d makeRelativePoseJacobian(const Eigen::Matrix3d & rOdomA,
                                     const Eigen::Vector3d & pOdomA,
                                     const Eigen::Vector3d & pOdomB) noexcept;

// Exact orthogonal map T_{v2->gtsam}(D_ab) from B_a [xi_p; xi_theta] to GTSAM Pose3 [omega_Bb; rho_Bb].
Matrix6d makeOrthogonalMapV2ToGtsamRight(const Eigen::Matrix3d & rBaBb) noexcept;

}  // namespace lio_slam_core::fe_export_v2

// The inline definitions. That file includes this one back so that it also compiles when a consumer reaches it
// first: the one intended include cycle, reported on this line in that case.
// NOLINTNEXTLINE(misc-header-include-cycle)
#include <fast_lio_interfaces/fe_export_v2/detail/fe_export_contract_v2_impl.hpp>
