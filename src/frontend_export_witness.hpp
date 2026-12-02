#pragma once

#include "map_point_identity.hpp"
#include "spatial_keyframe_witness.hpp"

namespace fast_lio
{
class FrontendMeasurement;

struct PublishedWitnessScan
{
  fe::AnchorScanContext anchor;
  std::uint64_t scanSeq = 0;
  double dtSec = 0.0;
  double meanResidualM = 0.0;
  bool mapWrite = false;
  bool reanchorDegraded = false;
  std::uint32_t odomFlags = 0;
};

class FrontendExportCompanionHost
{
public:
  void configure(double filterSizeMapM);
  void onMapReset(std::uint32_t newMapGen, bool incrementCoordEpoch);
  void onSeedCommitted(std::uint64_t scanSeq,
                       std::uint32_t mapGen,
                       double stampSec,
                       const Eigen::Vector3d & posOdom,
                       const Eigen::Quaterniond & rotOdom);
  void onRetired(const std::vector<WritePoseKey> & retired);
  void afterPublished(const FrontendMeasurement & measurement, PublishedWitnessScan scan, bool debug);
  const fe::SpatialKeyframeManager & manager() const { return kfMgr_; }
  bool overflowLatched() const { return overflowLatched_; }

private:
  void resetSlots();
  int createAnchor(const fe::AnchorScanContext & ctx);
  void registerWrite(fe::AnchorDecision & decision, const PublishedWitnessScan & scan);
  void logWitness(const PublishedWitnessScan & scan,
                  const fe::AnchorDecision & decision,
                  int candidate,
                  const fe::RevisitCandidateGeometry & geometry) const;
  fe::SpatialKeyframeManager kfMgr_;
  std::vector<std::uint16_t> freeSlots_;
  std::uint64_t exportEpoch_ = 1;
  std::uint64_t coordinateEpoch_ = 1;
  std::uint32_t mapGeneration_ = 0;
  bool overflowLatched_ = false;
  std::vector<fe::WritePoseKey> retiredCoreKeys_;
  std::vector<std::uint16_t> retiredSlots_;
  FrameAnchorBlocks frameBlocks_;
};
}  // namespace fast_lio
