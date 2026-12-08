#pragma once

// The main filter's prediction steps in the form the export companion takes them.
//
// The companion's live state is the filter's error state without the lidar extrinsic, which no prediction step
// couples to the rest: position, rotation, velocity, both biases and the two tangent directions of gravity. That
// is 17 of the companion's 18 live states; the last one is unused and stays at zero.
//
// The filter keeps a rotation error in the body frame, the contract in the odometry frame. The live state stays in
// the filter's convention; exportPoseJacobian() is the step from it to the pose a consumer is given.

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/imu_substep_record.hpp>

namespace fast_lio
{

namespace fe = lio_slam_core::fe_export_v2;

inline constexpr int kExportFilterDim = 23;
inline constexpr std::array<int, 17> kExportLiveFromFilter = {
  0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
inline constexpr int kExportUnusedLiveState = fe::kLiveDimStage2MainPose - 1;

/// The stamp every part of the export uses for a time of the front end's clock.
inline std::int64_t exportStampNs(double seconds)
{
  constexpr double kNsPerSecond = 1e9;
  return std::llround(seconds * kNsPerSecond);
}

/// The companion's block of a matrix over the filter's error state. An expression is evaluated once, here: read
/// entry by entry it would be evaluated again for each entry. A matrix is read in place.
template<typename Derived>
fe::LiveStateMatrix exportLiveBlock(const Eigen::MatrixBase<Derived> & filter)
{
  const auto & evaluated = filter.eval();
  fe::LiveStateMatrix live = fe::LiveStateMatrix::Zero(fe::kLiveDimStage2MainPose, fe::kLiveDimStage2MainPose);
  for (std::size_t column = 0; column < kExportLiveFromFilter.size(); ++column) {
    for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row) {
      live(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
        evaluated(kExportLiveFromFilter[row], kExportLiveFromFilter[column]);
    }
  }
  return live;
}

/// How an error of the live state moves the pose a consumer is given: the position as it is, the rotation turned
/// from the body into the odometry frame.
inline fe::Row6xLiveMatrix exportPoseJacobian(const Eigen::Quaterniond & rotationOdom)
{
  fe::Row6xLiveMatrix jacobian = fe::Row6xLiveMatrix::Zero(fe::kPoseTangentDim, fe::kLiveDimStage2MainPose);
  jacobian.block<fe::kPositionDim, fe::kPositionDim>(0, 0).setIdentity();
  jacobian.block<fe::kRotationDim, fe::kRotationDim>(fe::kPositionDim, fe::kPositionDim) =
    rotationOdom.toRotationMatrix();
  return jacobian;
}

/// The parameter layout with a fixed calibration: the lidar extrinsic's six columns (translation, then rotation),
/// then the head's time offset, which the calibration ledger weighs; then the wheel odometer's rigid extrinsic, its
/// lever arm and then its mounting rotation, each column in units of its own standard deviation.
inline constexpr int kTimeOffsetThetaCol = 6;
inline constexpr int kLidarLedgerThetaCols = kTimeOffsetThetaCol + 1;
inline constexpr int kLedgerThetaCols = kLidarLedgerThetaCols;
inline constexpr int kWheelRigidThetaOffset = kLidarLedgerThetaCols;
inline constexpr int kWheelRigidThetaCols = 6;
inline constexpr int kConsiderThetaCols = kLidarLedgerThetaCols + kWheelRigidThetaCols;
static_assert(kConsiderThetaCols <= fe::kMaxThetaCols);
using CalibrationPoseMatrix = Eigen::Matrix<double, fe::kPoseTangentDim, kLidarLedgerThetaCols>;

/// The companion's rows of a sensitivity of the filter's error state to the parameters. An expression is evaluated
/// once, here; a matrix is read in place.
template<typename Derived>
fe::LiveThetaMatrix exportLiveTheta(const Eigen::MatrixBase<Derived> & filterTheta)
{
  static_assert((Derived::RowsAtCompileTime == Eigen::Dynamic || Derived::RowsAtCompileTime == kExportFilterDim) &&
                  (Derived::ColsAtCompileTime == Eigen::Dynamic || Derived::ColsAtCompileTime <= fe::kMaxThetaCols),
                "a sensitivity over the filter's error state, of at most kMaxThetaCols parameters");
  const auto & evaluated = filterTheta.eval();
  fe::LiveThetaMatrix live = fe::LiveThetaMatrix::Zero(fe::kLiveDimStage2MainPose, evaluated.cols());
  for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row) {
    live.row(static_cast<Eigen::Index>(row)) = evaluated.row(kExportLiveFromFilter[row]);
  }
  return live;
}

/// The companion's rows of the filter's 3D gait-bias cross-covariance M_L = Cov(e_L, xi).
template<typename Derived>
fe::LiveXiMatrix exportLiveXi(const Eigen::MatrixBase<Derived> & filterXi)
{
  static_assert((Derived::RowsAtCompileTime == Eigen::Dynamic || Derived::RowsAtCompileTime == kExportFilterDim) &&
                  (Derived::ColsAtCompileTime == Eigen::Dynamic || Derived::ColsAtCompileTime == fe::kGaitBiasDim),
                "a gait cross-covariance over the filter's error state, of kGaitBiasDim columns");
  const auto & evaluated = filterXi.eval();
  fe::LiveXiMatrix live = fe::LiveXiMatrix::Zero(fe::kLiveDimStage2MainPose, fe::kGaitBiasDim);
  for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row) {
    live.row(static_cast<Eigen::Index>(row)) = evaluated.row(kExportLiveFromFilter[row]);
  }
  return live;
}

/// The pose error, in the filter's coordinates (position, then the body-frame attitude), that an error of the fixed
/// calibration brings into every lidar point of a scan seen from `rotation`. An extrinsic error moves each point as
/// the pose error [R, R [t_IL]x R_IL; 0, R_IL] does; a time offset, per second of it, sees the scan from where the
/// body is that much later, [v_odom; omega_body].
inline CalibrationPoseMatrix calibrationAsPoseError(const Eigen::Matrix3d & rotation,
                                                    const Eigen::Matrix3d & lidarRotationImu,
                                                    const Eigen::Vector3d & lidarPositionImu,
                                                    const Eigen::Vector3d & velocityOdom,
                                                    const Eigen::Vector3d & angularVelocityBody)
{
  Eigen::Matrix3d lever;
  lever << 0.0, -lidarPositionImu.z(), lidarPositionImu.y(), lidarPositionImu.z(), 0.0, -lidarPositionImu.x(),
    -lidarPositionImu.y(), lidarPositionImu.x(), 0.0;
  CalibrationPoseMatrix equivalent = CalibrationPoseMatrix::Zero();
  equivalent.block<3, 3>(0, 0) = rotation;
  equivalent.block<3, 3>(0, 3) = rotation * lever * lidarRotationImu;
  equivalent.block<3, 3>(3, 3) = lidarRotationImu;
  equivalent.col(kTimeOffsetThetaCol) << velocityOdom, angularVelocityBody;
  return equivalent;
}

/// The filter's state after a prediction step.
struct ExportStepEnd
{
  Eigen::Vector3d positionOdom = Eigen::Vector3d::Zero();
  Eigen::Quaterniond rotationOdom = Eigen::Quaterniond::Identity();
  Eigen::Vector3d velocityOdom = Eigen::Vector3d::Zero();
  Eigen::Vector3d angularVelocityBody = Eigen::Vector3d::Zero();
};

/// Appends the prediction step that carried the filter from cursorNs to endNs: its transition and the noise it
/// added, both over the filter's error state. A step that does not move the nanosecond clock has no record of its
/// own; it is composed with its neighbour, so the records still multiply to the scan's step.
template<typename Transition, typename Noise>
void stageExportSubstep(fe::ScanImuCompound & scan,
                        std::int64_t & cursorNs,
                        std::int64_t endNs,
                        const Eigen::MatrixBase<Transition> & transition,
                        const Eigen::MatrixBase<Noise> & noise,
                        const ExportStepEnd & end,
                        int thetaCols)
{
  const std::int64_t dtNs = endNs - cursorNs;
  cursorNs = endNs;
  fe::LiveStateMatrix phi = exportLiveBlock(transition);
  phi(kExportUnusedLiveState, kExportUnusedLiveState) = 1.0;
  const bool compose = !scan.substeps.empty() && (dtNs <= 0 || scan.substeps.back().dtNs <= 0);
  if (!compose) {
    scan.substeps.emplace_back();
  }
  fe::ImuSubstepRecord & record = scan.substeps.back();
  if (compose) {
    record.dtNs += dtNs;
    record.qStep = phi * record.qStep * phi.transpose() + exportLiveBlock(noise);
    record.phiStep = phi * record.phiStep;
  } else {
    record.dtNs = dtNs;
    record.phiStep = phi;
    record.qStep = exportLiveBlock(noise);
    record.bThetaStep = fe::LiveThetaMatrix::Zero(fe::kLiveDimStage2MainPose, thetaCols);
  }
  record.pEndOdom = end.positionOdom;
  record.qEndOdom = end.rotationOdom;
  record.timeJacobianEndOdom << end.velocityOdom, end.rotationOdom * end.angularVelocityBody;
}

}  // namespace fast_lio
