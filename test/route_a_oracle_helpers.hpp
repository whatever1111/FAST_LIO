#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "engulf_release.hpp"
#include "export_imu_substep.hpp"
#include "gravity_align_kinematics.hpp"
#include "ikfom_esekf_extern.hpp"
#include "imu_exact_discretization.hpp"
#include "imu_gap_prior.hpp"
#include "imu_specific_force_window.hpp"
#include "scan_coherent_pose_noise.hpp"
#include "stationary_gravity_rows.hpp"
#include "use-ikfom.hpp"
#include "wheel_measurement.hpp"

namespace route_a_oracle_test
{
using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
using Cov = Filter::cov;
using Delta = Filter::vectorized_state;
using Observation = Eigen::Matrix<double, Eigen::Dynamic, state_ikfom::DOF>;

struct TimedLidar
{
  lio_slam_core::LidarDeskewUpdate scan;
  lio_slam_core::HitKeyframePrior prior;
  lio_slam_core::SaturatedLidarNormalEquations<6> equations;
  Filter filter;

  // The iterated update solves at most maximumIteration + 1 times; 0 is a single solve at the prior state.
  explicit TimedLidar(int maximumIteration = 1)
  {
    prior.deskew = &scan;
    std::array<double, 23> limit{};
    filter.init_dyn_share_context(
      nullptr,
      nullptr,
      nullptr,
      [](void * ptr, state_ikfom &, esekfom::dyn_share_datastruct<double> & data) {
        auto & model = *static_cast<TimedLidar *>(ptr);
        data.pose_equations = &model.equations;
        data.keyframes = &model.prior;
      },
      this,
      maximumIteration,
      limit.data());
  }
  void update(Cov p)
  {
    filter.change_P(p);
    filter.restartLinearSteps();
    filter.restartUpdateTransition();
    close();
  }
  void close()
  {
    double solve_time = 0;
    filter.update_iterated_dyn_share_modified(1.0, solve_time);
    ASSERT_TRUE(scan.closed);
  }
};

#if defined(__GNUC__) || defined(__clang__)
#define ROUTE_A_TEST_NOINLINE __attribute__((noinline))
#else
#define ROUTE_A_TEST_NOINLINE
#endif

constexpr double kRefGravityMps2 = 9.81;

inline Eigen::MatrixXd matMul(const Eigen::Ref<const Eigen::MatrixXd> & a, const Eigen::Ref<const Eigen::MatrixXd> & b)
{
  return a * b;
}

inline Cov outerGram23(const Eigen::Ref<const Eigen::MatrixXd> & e)
{
  return (e * e.transpose()).topLeftCorner<23, 23>();
}

inline double minEigenvalue23(const Cov & m)
{
  return Eigen::SelfAdjointEigenSolver<Cov>(m).eigenvalues().minCoeff();
}

inline bool hasTinyPositiveEigenvalue23(const Cov & m)
{
  const Eigen::SelfAdjointEigenSolver<Cov> eig(m);
  if (eig.info() != Eigen::Success) {
    return false;
  }
  for (int i = 0; i < eig.eigenvalues().size(); ++i) {
    const double val = eig.eigenvalues()(i);
    if (val > 0.0 && val < 1e-14) {
      return true;
    }
  }
  return false;
}

inline Eigen::Matrix3d lowerChol3(const Eigen::Matrix3d & m)
{
  return m.llt().matrixL();
}

inline fast_lio::fe::CompanionConfig make13DCompanionConfig()
{
  namespace fe = fast_lio::fe;
  fe::CompanionConfig cfg;
  cfg.mapInsertionMode = fe::MapInsertionPoseMode::kMainFilterPose;
  cfg.thetaCols = static_cast<std::uint16_t>(fast_lio::kConsiderThetaCols);

  fe::ThetaColumnGroup lidar_ext;
  lidar_ext.kind = fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic;
  lidar_ext.headIndex = 1;
  lidar_ext.colOffset = 0;
  lidar_ext.colDim = 6;
  lidar_ext.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic);
  lidar_ext.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(lidar_ext);

  fe::ThetaColumnGroup lidar_tau;
  lidar_tau.kind = fe::ThetaGroupKind::kHeadTimeOffset;
  lidar_tau.headIndex = 1;
  lidar_tau.colOffset = 6;
  lidar_tau.colDim = 1;
  lidar_tau.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kHeadTimeOffset);
  lidar_tau.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(lidar_tau);

  fe::ThetaColumnGroup wheel_rigid;
  wheel_rigid.kind = fe::ThetaGroupKind::kWheelRigidExtrinsic;
  wheel_rigid.headIndex = 0;
  wheel_rigid.colOffset = 7;
  wheel_rigid.colDim = 6;
  wheel_rigid.calibrationRef = fe::makeUnitWheelCalibrationRef();
  wheel_rigid.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(wheel_rigid);
  return cfg;
}

inline Eigen::Matrix3d makeSkew3(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

inline Eigen::Matrix3d expSO3(const Eigen::Vector3d & phi)
{
  const double angle = phi.norm();
  if (angle <= 0.0) {
    return Eigen::Matrix3d::Identity();
  }
  return Eigen::AngleAxisd(angle, phi / angle).toRotationMatrix();
}

inline Eigen::Matrix3d rightJacobianSO3(const Eigen::Vector3d & phi)
{
  return MTK::A_matrix(MTK::vect<3, double>(phi)).transpose();
}

inline Eigen::Matrix<double, 2, 23> makeGravityClosureRows(const fast_lio::SpecificForceClosure & closure,
                                                           const state_ikfom & state)
{
  const fast_lio::StationaryGravityRows dir = fast_lio::specificForceRows(state, closure.bias_map);
  Eigen::Matrix<double, 2, 23> rows = closure.basis.transpose() * dir.jacobian;
  rows.middleCols<3>(15) += closure.gyro_bias_rows;
  return rows;
}

}  // namespace route_a_oracle_test
