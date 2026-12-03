#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdint>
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

namespace fast_lio
{
class FrontendMeasurement;
class CompanionAsyncWorker;
enum class CompanionFeedKind : std::uint8_t;

/// The main filter at a published scan's end, for the export producer.
struct PublishedFilterState
{
  using Covariance = Eigen::Matrix<double, kExportFilterDim, kExportFilterDim>;
  fe::ScanImuCompound * imuSteps = nullptr;  // the scan's prediction steps; the producer takes them over
  const Covariance * covariance = nullptr;
  Eigen::Quaterniond rotationOdom = Eigen::Quaterniond::Identity();
  Eigen::Vector3d velocityOdom = Eigen::Vector3d::Zero();
  Eigen::Vector3d angularVelocityBody = Eigen::Vector3d::Zero();
  // The health the scan was published with, frozen before anything the scan itself reset.
  bool lost = false;
  bool degraded = false;
  bool priorMapActive = false;  // the scan matched against an installed prior map
  // The scan bridged an IMU gap and inflated the covariance for it, which no prediction step records.
  bool gapInflated = false;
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
  std::string clockDomain;
  // Nothing runs beside the scan thread: a stepped replay, whose export must not depend on thread timing.
  bool offlineStep = false;
  // The lidar extrinsic is held fixed at the profile's calibration ledger, whose digest this is (64 hex
  // digits): the export names its sensitivity to that calibration. Empty without a ledger or while the
  // extrinsic is estimated.
  std::string fixedExtrinsicLedgerDigest;
};

/// Whether the process runs as a stepped replay (FLIO_OFFLINE_STEP set and not "0").
bool offlineStepRequested();

/// The export companion's configuration for a setup. The front end does not hand the companion the main
/// filter's measurement updates, so every relative it exports between two different states is marked as
/// one whose covariance is not known. Throws std::invalid_argument for a digest that is not 64 hex digits.
fe::CompanionConfig exportCompanionConfig(const ExportProducerSetup & setup, const fe::B2CappedConfig & keyframes);

class FrontendExportCompanionHost
{
public:
  FrontendExportCompanionHost();
  ~FrontendExportCompanionHost();
  void configure(double filterSizeMapM);
  /// Starts the producer on the node: the companion, the status topic and the three services. After
  /// configure(), once.
  void startProducer(rclcpp::Node & node, const ExportProducerSetup & setup);
  /// Columns of the producer's parameter layout; 0 without a producer.
  int producerThetaCols() const;
  void onMapReset(std::uint32_t newMapGen, bool incrementCoordEpoch);
  /// The front end committed a LOST recovery on the map it already has: a new export epoch over the same
  /// anchors, which continue into it. The map is not cleared, so a latched overflow stays latched.
  void onSameMapRecoveryCommitted(std::uint64_t newCoordinateEpoch);
  void onSeedCommitted(std::uint64_t scanSeq,
                       std::uint32_t mapGen,
                       double stampSec,
                       const Eigen::Vector3d & posOdom,
                       const Eigen::Quaterniond & rotOdom);
  void onRetired(const std::vector<WritePoseKey> & retired);
  void afterPublished(const FrontendMeasurement & measurement, PublishedWitnessScan scan, bool debug);
  const fe::SpatialKeyframeManager & manager() const { return kfMgr_; }
  bool overflowLatched() const { return overflowLatched_; }
  std::uint64_t exportEpoch() const { return exportEpoch_; }
  std::uint64_t coordinateEpoch() const { return coordinateEpoch_; }
  const FrameAnchorBlocks & frameBlocks() const { return frameBlocks_; }

private:
  void resetSlots();
  void followMapGeneration(std::uint32_t mapGen);
  int createAnchor(const fe::AnchorScanContext & ctx);
  void registerWrite(fe::AnchorDecision & decision, const PublishedWitnessScan & scan);
  void feedProducer(const PublishedWitnessScan & scan, bool identifiedWrite);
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
  FrameAnchorBlocks frameBlocks_;
  // The producer. The services reach the worker, so they go first.
  std::string clockDomain_;
  std::unique_ptr<CompanionAsyncWorker> worker_;
  std::unique_ptr<fast_lio_interfaces::FeExportRosServer> server_;
};
}  // namespace fast_lio
