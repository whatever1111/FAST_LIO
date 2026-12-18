#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/fe_export_theta_ledger.hpp>
#include <memory>
#include <string>
#include <vector>

#include "export_imu_substep.hpp"
#include "map_point_identity.hpp"
#include "spatial_keyframe_witness.hpp"

// The companion, its worker and its ROS server are named here and defined where the host is: the node's
// translation unit carries none of them.
namespace rclcpp
{
class Node;
}
namespace fast_lio_interfaces
{
class FeExportRosServer;
}
namespace lio_slam_core::fe_export_v2
{
struct CompanionConfig;
}

namespace lio_slam_core
{
template<int ActiveDim, int LiveDim>
struct CollectiveSkfUpdate;
}

namespace fast_lio
{
class FrontendMeasurement;
class CompanionAsyncWorker;
class ScanBorrowLease;
struct CompanionFeed;
enum class CompanionFeedKind : std::uint8_t;

/// How the main filter's covariance moved over a published scan after its prediction steps, by the filter's
/// own record (esekf::takeLinearSteps): the producer's companion takes the same steps.
struct PublishedCovarianceSteps
{
  using Covariance = Eigen::Matrix<double, kExportFilterDim, kExportFilterDim>;
  using Sensitivity = Eigen::Matrix<double, kExportFilterDim, kConsiderThetaCols>;
  using XiCross = Eigen::Matrix<double, kExportFilterDim, fe::kGaitBiasDim>;
  // The record holds everything that changed the covariance. False: the companion starts again from the scan.
  bool exact = false;
  // What preceded the scan's clustered pose update, composed into one step P = A P A^T + Q; null when nothing did.
  const Covariance * preTransition = nullptr;
  const Covariance * preNoise = nullptr;
  const Sensitivity * preTheta = nullptr;
  const XiCross * preXi = nullptr;
  double preXiDecay = 1.0;
  bool preDecoupledLive = false;
  // The scan's clustered pose update, when one closed; the filter's own, read before its next update.
  const lio_slam_core::CollectiveSkfUpdate<6, kExportFilterDim> * lidarUpdate = nullptr;
  // What followed it composed into one step P = A P A^T + Q; null when nothing did.
  const Covariance * postTransition = nullptr;
  const Covariance * postNoise = nullptr;
  const Sensitivity * postTheta = nullptr;
  const XiCross * postXi = nullptr;
  double postXiDecay = 1.0;
  bool postDecoupledLive = false;
};

/// The main filter at a published scan's end, for the export producer.
struct PublishedFilterState
{
  using Covariance = Eigen::Matrix<double, kExportFilterDim, kExportFilterDim>;
  std::int64_t stampNs = -1;
  fe::ScanImuCompound * imuSteps = nullptr;  // the scan's prediction steps; the producer takes them over
  const Covariance * covariance = nullptr;
  const PublishedCovarianceSteps::Sensitivity * calibrationHistory = nullptr;
  const PublishedCovarianceSteps::XiCross * gaitBiasCross = nullptr;
  PublishedCovarianceSteps steps;
  Eigen::Quaterniond rotationOdom = Eigen::Quaterniond::Identity();
  Eigen::Vector3d velocityOdom = Eigen::Vector3d::Zero();
  Eigen::Vector3d angularVelocityBody = Eigen::Vector3d::Zero();
  // The lidar in the IMU frame, as the filter holds it.
  Eigen::Vector3d lidarPositionImu = Eigen::Vector3d::Zero();
  Eigen::Quaterniond lidarRotationImu = Eigen::Quaterniond::Identity();
  // The health the scan was published with, frozen before anything the scan itself reset.
  bool lost = false;
  bool degraded = false;
  bool priorMapActive = false;  // the scan matched against an installed prior map
  // The scan bridged an IMU gap and inflated the covariance for it, which no prediction step records.
  bool gapInflated = false;
  // The scan was pinned to, or pulled toward, the pose of its parked anchor: a past state of the filter whose
  // error the covariance does not relate to the present one.
  bool unmodelledAnchor = false;
  double lidarThetaScale = 1.0;
  double wheelThetaScale = 1.0;
  double xiScale = 1.0;
  bool liveResetAlreadyDoubled = false;
};

struct PublishedWitnessScan
{
  fe::AnchorScanContext anchor;
  std::uint64_t scanSeq = 0;
  double dtSec = 0.0;
  double meanResidualM = 0.0;
  bool mapWrite = false;
  bool reanchorDegraded = false;
  std::uint32_t odomFlags = 0;
  PublishedFilterState filter;
};

/// What the Export Contract v2 producer is started with.
struct ExportProducerSetup
{
  std::string clockDomain;  // empty: the profile names none, and nothing is exported
  // Nothing runs beside the scan thread: a stepped replay, whose export must not depend on thread timing.
  bool offlineStep = false;
  // The lidar extrinsic and the head's time offset are held fixed at the profile's calibration ledger (present):
  // the export names its sensitivity to that calibration, whose digest refTag is (64 hex digits). Not present
  // without a ledger or while the extrinsic is estimated.
  lio_slam_core::ThetaLedgerConfig fixedExtrinsicLedger;
  // The filter estimates the lidar extrinsic: its updates move states the companion does not hold.
  bool extrinsicEstimated = false;
  // Where the companion writes every scan's relative to its checkpoint about a second before
  // (pairwise_1s_cov.csv); empty: nowhere.
  std::string pairwiseDiagnosticsFile;
};

/// Whether the process runs as a stepped replay (FLIO_OFFLINE_STEP set and not "0").
bool offlineStepRequested();

/// The export companion's configuration for a setup. With the lidar extrinsic held fixed the front end hands
/// the companion every step of the main filter's covariance, and the companion's is the filter's. While the
/// extrinsic is estimated it hands over the prediction steps only, and every relative exported between two
/// different states is marked as one whose covariance is not known. Throws std::invalid_argument for a ledger
/// digest that is not 64 hex digits.
fe::CompanionConfig exportCompanionConfig(const ExportProducerSetup & setup, const fe::B2CappedConfig & keyframes);

class FrontendExportCompanionHost
{
public:
  FrontendExportCompanionHost();
  ~FrontendExportCompanionHost();
  void configure(double filterSizeMapM);
  /// Starts the producer on the node: the companion, the status topic and the three services. A setup without
  /// a clock domain has nothing to stamp an export in: its companion serves the scan update alone, and the node
  /// gets no topic and no service. After configure(), once.
  void startProducer(rclcpp::Node & node, const ExportProducerSetup & setup);
  /// Columns of the producer's parameter layout; 0 without a producer.
  int producerThetaCols() const;
  void onMapReset(std::uint32_t newMapGen, bool incrementCoordEpoch);
  /// The front end committed a LOST recovery on the map it already has: a new export epoch over the same
  /// anchors, which continue into it. The map is not cleared, so a latched overflow stays latched.
  void onSameMapRecoveryCommitted(std::uint64_t newCoordinateEpoch);
  /// The map was seeded from the pose given. With the filter's state as it is at that moment, a producer's
  /// companion starts from it with the seed as its first keyframe; true then, and the filter's record of its
  /// covariance steps restarts there.
  bool onSeedCommitted(std::uint64_t scanSeq,
                       std::uint32_t mapGen,
                       double stampSec,
                       const Eigen::Vector3d & posOdom,
                       const Eigen::Quaterniond & rotOdom,
                       const PublishedFilterState * filter = nullptr);
  void onRetired(const std::vector<WritePoseKey> & retired);
  /// Lends the companion's keyframes to the measurement model for one scan's update, when the companion's
  /// covariance is the filter's prior: it stands where imuSteps start and the filter's record up to the update
  /// is exact (preExact), including any optional linear step composed before the update. Until endScanUpdate()
  /// the companion carries out nothing.
  void beginScanUpdate(FrontendMeasurement & measurement,
                       const fe::ScanImuCompound & imuSteps,
                       bool preExact,
                       const PublishedCovarianceSteps::Covariance * preTrans = nullptr,
                       const PublishedCovarianceSteps::Sensitivity * preTheta = nullptr,
                       const PublishedCovarianceSteps::XiCross * preXi = nullptr,
                       double preXiDecay = 1.0);
  void endScanUpdate(FrontendMeasurement & measurement);
  void afterPublished(const FrontendMeasurement & measurement, PublishedWitnessScan scan, bool debug);
#ifdef FASTLIO_TEST_HOOKS
  /// Waits until the producer's companion has carried out everything fed to it. True when it holds the
  /// filter's history up to there: its export epoch then, and the largest entry by which its live covariance
  /// differs from the filter's.
  bool inspectCompanion(const PublishedFilterState::Covariance & filter, std::uint64_t & exportEpoch, double & gap);
#endif
  const fe::SpatialKeyframeManager & manager() const { return kfMgr_; }
  bool overflowLatched() const { return overflowLatched_; }
  std::uint64_t exportEpoch() const { return exportEpoch_; }
  std::uint64_t coordinateEpoch() const { return coordinateEpoch_; }
  /// The last published scan's rows by anchor. afterPublished() reduces them for a scan that judges a revisit,
  /// against the keyframes its gate decides on. Any other scan's are reduced here, at the first read, from the
  /// measurement model the scan was published with and against the keyframes as they are then: read them before
  /// that model's next scan begins. The trace of such a scan names no count of them.
  const FrameAnchorBlocks & frameBlocks() const;

private:
  void resetSlots();
  void followMapGeneration(std::uint32_t mapGen);
  int createAnchor(const fe::AnchorScanContext & ctx);
  void registerWrite(fe::AnchorDecision & decision, const PublishedWitnessScan & scan);
  void feedProducer(const FrontendMeasurement & measurement, const PublishedWitnessScan & scan, bool identifiedWrite);
  void fillState(CompanionFeed & feed,
                 double stampSec,
                 const Eigen::Vector3d & posOdom,
                 const PublishedFilterState & filter) const;
  void fillFilterSteps(CompanionFeed & feed,
                       const FrontendMeasurement & measurement,
                       const PublishedFilterState & filter) const;
  void announceToProducer(CompanionFeedKind kind, bool incrementCoordinateEpoch);
  void logWitness(const PublishedWitnessScan & scan,
                  const fe::AnchorDecision & decision,
                  int candidate,
                  const fe::RevisitCandidateGeometry & geometry) const;
  fe::SpatialKeyframeManager kfMgr_;
  std::vector<std::uint16_t> freeSlots_;
  std::uint64_t exportEpoch_ = 1;
  std::uint64_t coordinateEpoch_ = 1;
  std::uint32_t mapGeneration_ = 0;
  bool mapGenInitialized_ = false;  // mapGeneration_ names a map the host has seen
  bool overflowLatched_ = false;
  std::vector<fe::WritePoseKey> retiredCoreKeys_;
  std::vector<std::uint16_t> retiredSlots_;
  mutable FrameAnchorBlocks frameBlocks_;
  // The measurement model of a published scan whose rows frameBlocks_ does not hold yet; null once it does.
  mutable const FrontendMeasurement * unreduced_ = nullptr;
  // The producer. The services reach the worker, so they go first; the lease ends before the worker does.
  std::string clockDomain_;
  std::unique_ptr<CompanionAsyncWorker> worker_;
  std::unique_ptr<fast_lio_interfaces::FeExportRosServer> server_;
  std::unique_ptr<ScanBorrowLease> scanBorrow_;
  // The scan whose seed the companion started from: its published feed brings only what followed the seed.
  std::uint64_t seededScanSeq_ = 0;
  bool seededScan_ = false;
  bool fixedExtrinsicLedgerPresent_ = false;
};
}  // namespace fast_lio
