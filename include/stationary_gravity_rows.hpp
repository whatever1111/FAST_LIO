// stationary_gravity_rows.hpp — the stationary gravity alignment's measurement in the filter's own tangent.
//
// At rest the accelerometer reads a = b_a - R^T g, and the window's mean gives its direction h = a / |a|. The
// attitude, the accelerometer bias and the gravity's direction all enter that one reading
// (lio_slam_core::evaluateStationaryGravityAlignModel), so the update holds the three against it together: one
// window in one attitude cannot tell a tilt from a bias across the vertical or from a tilt of the gravity
// state, and the covariance, not the measurement model, says which of them moves.
#pragma once

#include <Eigen/Core>

#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>

#include "export_imu_substep.hpp"
#include "ikfom_types.hpp"
#include "imu_specific_force_window.hpp"

namespace fast_lio
{
struct StationaryGravityRows
{
  Eigen::Vector3d predicted = Eigen::Vector3d::Zero();  ///< h at the state
  Eigen::Matrix<double, 3, state_ikfom::DOF> jacobian = Eigen::Matrix<double, 3, state_ikfom::DOF>::Zero();
};

/// The reading's direction at the state and its Jacobian for the filter's boxplus.
inline StationaryGravityRows stationaryGravityRows(const state_ikfom & state)
{
  using Model = lio_slam_core::GravityAlignModel;
  constexpr int kRotation = kExportLiveFromFilter[Model::kLiveRotation];
  constexpr int kAccelBias = kExportLiveFromFilter[Model::kLiveAccelBias];
  constexpr int kGravity = kExportLiveFromFilter[Model::kLiveGravity];
  static_assert(kRotation == decltype(state_ikfom::rot)::IDX && kAccelBias == decltype(state_ikfom::ba)::IDX &&
                  kGravity == decltype(state_ikfom::grav)::IDX,
                "the model's live blocks are the filter's rotation, accelerometer bias and gravity");
  state_ikfom at = state;
  const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
  Eigen::Matrix<double, 3, 2> gravity_tangent;
  at.S2_Mx(gravity_tangent, no_step, kGravity);
  const Model model = lio_slam_core::evaluateStationaryGravityAlignModel(
    state.rot.toRotationMatrix(), state.grav.get_vect(), state.ba, gravity_tangent);
  StationaryGravityRows rows;
  rows.predicted = model.hBody;
  rows.jacobian.block<3, 3>(0, kRotation) = model.attitude;
  rows.jacobian.block<3, 3>(0, kAccelBias) = model.accelBias;
  rows.jacobian.block<3, 2>(0, kGravity) = model.gravity;
  return rows;
}

/// The same reading over a window the body turned in (imu_specific_force_window.hpp): the bias stands in the
/// window's mean through bias_map, f = bias_map b_a - R^T g. With the identity this is stationaryGravityRows().
inline StationaryGravityRows specificForceRows(const state_ikfom & state, const Eigen::Matrix3d & bias_map)
{
  S2 gravity = state.grav;
  const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
  Eigen::Matrix<double, 3, 2> gravity_tangent;
  gravity.S2_Mx(gravity_tangent, no_step);
  const SpecificForceDirectionModel model = specificForceDirectionModel(
    state.rot.toRotationMatrix(), state.grav.get_vect(), state.ba, gravity_tangent, bias_map);
  StationaryGravityRows rows;
  rows.predicted = model.predicted;
  rows.jacobian.block<3, 3>(0, decltype(state_ikfom::rot)::IDX) = model.attitude;
  rows.jacobian.block<3, 3>(0, decltype(state_ikfom::ba)::IDX) = model.accel_bias;
  rows.jacobian.block<3, 2>(0, decltype(state_ikfom::grav)::IDX) = model.gravity;
  return rows;
}
}  // namespace fast_lio
