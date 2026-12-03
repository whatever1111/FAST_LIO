#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/fe_export_contract_v2.hpp>
#include <vector>

// The main filter's prediction steps as the export companion takes them. The filter's side fills these and
// needs nothing else of the companion, so they stand apart from it.

namespace lio_slam_core::fe_export_v2
{

/// One filter prediction step inside a scan, as the main filter applied it.
struct ImuSubstepRecord
{
  std::int64_t dtNs = 0;
  LiveStateMatrix phiStep;
  LiveStateMatrix qStep;
  LiveThetaMatrix bThetaStep;
  Eigen::Vector3d pEndOdom = Eigen::Vector3d::Zero();
  Eigen::Quaterniond qEndOdom = Eigen::Quaterniond::Identity();
  Vector6d timeJacobianEndOdom = Vector6d::Zero();
};

/// Every prediction step of one scan, in order and without a gap between them.
struct ScanImuCompound
{
  std::int64_t tStartNs = 0;
  std::vector<ImuSubstepRecord> substeps;
};

}  // namespace lio_slam_core::fe_export_v2
