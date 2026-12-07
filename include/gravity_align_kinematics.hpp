// gravity_align_kinematics.hpp — the kinematic term the levelling prior has to
// subtract before a window-mean specific force can be read as a gravity direction.
//
// A rigid body's accelerometer measures f = dv_b/dt + ω×v_b − Rᵀg + b_a. The
// levelling prior in laserMapping.cpp subtracted only the centripetal ω×v_b and
// took the 1 s window mean of the rest as the body-frame vertical. The window
// mean of dv_b/dt is not zero: it is (v_b(end) − v_b(start))/span, and on the m20
// a doorway stop or start moves that by 4–7° of lean inside a window the prior
// then trusts at 0.46° (docs/PGO_LOOP_TUNING.md §7.3). Only the body velocity at
// the two window edges enters, and the legs measure it there (legSpecificForceEdge),
// at the edge's own instant. An edge without a leg velocity has no derivative; the
// term is undefined there, and no window closes on it.
//
// The same edges carry the leg velocity's covariance, which bounds the error of the
// compensation: σ = scale · sqrt(var_start + var_end) / (g · span), in the
// unit-vector units the prior's residual uses. Where the velocity is
// uncertain the sigma grows and the prior fades on its own — no threshold.
//
// Pure C++ + Eigen. No ROS, no estimator types.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <optional>

#include "imu_specific_force_window.hpp"
#include "wheel_measurement.hpp"

namespace fast_lio
{

/// One scan's entry in the levelling window: the body-frame velocity at both ends
/// of the span its IMU samples cover.
struct LevellingWindowScan
{
  double t_start = 0.0;  ///< s; lidar_end_time of the previous scan (this scan's IMU samples begin here)
  double t_end = 0.0;    ///< s; lidar_end_time of this scan
  Eigen::Vector3d v_start = Eigen::Vector3d::Zero();  ///< body-frame velocity at t_start (m/s)
  Eigen::Vector3d v_end = Eigen::Vector3d::Zero();    ///< body-frame velocity at t_end (m/s)
  double var_start = 0.0;                             ///< trace of the velocity covariance block at t_start ((m/s)²)
  double var_end = 0.0;                               ///< trace of the velocity covariance block at t_end ((m/s)²)
  bool velocity_overwritten = false;  ///< an edge without a velocity measurement (no fresh leg sample at either end)
};

struct LinearAccelerationTerm
{
  bool valid = false;
  Eigen::Vector3d accel = Eigen::Vector3d::Zero();  ///< window-mean body-frame linear acceleration (m/s²)
  double span = 0.0;                                ///< s, from the oldest scan's start to the newest scan's end
  double sigma = 0.0;                               ///< 1-σ lean of the compensation on the unit vector (rad)
};

/// The window-mean linear acceleration between the oldest scan's start edge and
/// the newest scan's end edge. Invalid when the span is not positive, any input is
/// non-finite, or either edge has no velocity (its `velocity_overwritten` flag).
/// The edges are independent velocity measurements (legEdgeVelocity), so what the
/// filter's own velocity did between them does not enter.
inline LinearAccelerationTerm linearAccelerationTerm(const LevellingWindowScan & oldest,
                                                     const LevellingWindowScan & newest,
                                                     double gravity,
                                                     double sigma_scale)
{
  LinearAccelerationTerm term;
  const double span = newest.t_end - oldest.t_start;
  const bool finite = std::isfinite(span) && std::isfinite(gravity) && std::isfinite(sigma_scale) &&
                      oldest.v_start.allFinite() && newest.v_end.allFinite() && std::isfinite(oldest.var_start) &&
                      std::isfinite(newest.var_end);
  if (!finite || oldest.velocity_overwritten || newest.velocity_overwritten || span <= 0.0 || gravity <= 0.0 ||
      sigma_scale < 0.0) {
    return term;
  }
  term.valid = true;
  term.span = span;
  term.accel = (newest.v_end - oldest.v_start) / span;
  const double var = std::max(oldest.var_start, 0.0) + std::max(newest.var_end, 0.0);
  term.sigma = sigma_scale * std::sqrt(var) / (gravity * span);
  return term;
}

/// Leg-odometry edge: the velocity of the IMU point from the legs' base-link forward
/// speed. The legs measure the dog centre; the IMU rides on a lever arm r from it,
/// so v_imu = R_robot_to_imu · (vx, 0, 0) + ω × r with ω the bias-corrected body rate
/// at the same instant as the speed. The filter's own velocity is
/// deliberately NOT used here: where the LiDAR does not observe velocity it drifts
/// with the attitude error, and subtracting that drift cancels the very gravity
/// leakage the prior exists to correct (m20 0831, corridor: +3° frame tilt).
inline Eigen::Vector3d legEdgeVelocity(double vx_mean,
                                       const Eigen::Matrix3d & R_robot_to_imu,
                                       const Eigen::Vector3d & omega_mean,
                                       const Eigen::Vector3d & lever_arm)
{
  return R_robot_to_imu * Eigen::Vector3d(vx_mean, 0.0, 0.0) + omega_mean.cross(lever_arm);
}

/// samples; fewer than this inside the edge window is no edge (50 Hz → 10 per 0.2 s).
constexpr int kLegEdgeMinSamples = 3;

/// Whether a leg edge is usable: enough samples and a finite speed. A speed of zero is a measurement like any other.
inline bool legEdgeValid(int samples, double vx)
{
  return samples >= kLegEdgeMinSamples && std::isfinite(vx);
}

/// What a leg edge's velocity is made of besides the speed and the rate, and the sizes of its errors.
struct LegEdgeModel
{
  Eigen::Matrix3d robot_to_imu = Eigen::Matrix3d::Identity();  ///< the legs' frame into the IMU's
  Eigen::Vector3d lever_arm = Eigen::Vector3d::Zero();         ///< m, IMU frame: the IMU point minus the legs' point
  double lever_sigma = 0.0;                                    ///< m, per axis of the lever
  double mount_sigma = 0.0;                                    ///< rad, per axis of robot_to_imu
  bool variances_from_topic = false;                           ///< the fit's sample variances are the bridge's own
};

/// (m/s)^2, the fitted forward speed's variance at the endpoint (gain the speed's scale and slip correction). With
/// the bridge's variances it is the fit's endpoint bound. Without, the samples carry configured sigmas that say
/// nothing of this stretch: the scatter about the fitted line, unbiased over the fit's free samples, through the
/// endpoint's coefficients (their l1 norm bounds any correlation between the samples).
inline double legEdgeForwardVariance(const WheelFit & fit, double gain, bool variances_from_topic)
{
  if (variances_from_topic) {
    return gain * gain * fit.endpoint_bound_vx;
  }
  const int unknowns = fit.fit_order + 1;
  const double free_samples = static_cast<double>(std::max(fit.samples - unknowns, 1));
  const double scatter = static_cast<double>(fit.samples) / free_samples * fit.residual_rms * fit.residual_rms;
  return gain * gain * std::max(fit.c_l1 * fit.c_l1, 1.0) * scatter;
}

/// The IMU point's velocity at a scan's end from the legs, v = R_robot_to_imu (g vx, 0, 0) + (omega - b_g) x r, with
/// vx the speed fitted at the end (wheel_measurement.hpp), g its scale and slip correction (forward_gain) and omega
/// the gyro's endpoint at the same instant. Its covariance takes every error to first order, each independent of
/// the others: the fitted speed's (and the lateral one where the bridge observes it), the body's velocity
/// oscillation within the scan (oscillation, IMU frame), the gyro endpoint's and the bias estimate's through the
/// lever, the lever's own, and the mounting rotation's, which turns the forward velocity. Invalid without a fit,
/// an endpoint or a gain.
inline SpecificForceEdge legSpecificForceEdge(const std::optional<WheelFit> & fit,
                                              const WheelAngularEndpoint & angular,
                                              std::optional<double> forward_gain,
                                              const Eigen::Vector3d & gyro_bias,
                                              const Eigen::Matrix3d & gyro_bias_cov,
                                              const Eigen::Matrix3d & oscillation,
                                              const LegEdgeModel & model)
{
  if (!fit || !legEdgeValid(fit->samples, fit->v) || angular.status != WheelAngularStatus::kValid || !forward_gain) {
    return {};
  }
  const double gain = *forward_gain;
  const Eigen::Vector3d rate = angular.raw - gyro_bias;
  const Eigen::Vector3d forward = model.robot_to_imu * Eigen::Vector3d(gain * fit->v, 0.0, 0.0);
  const double lateral_var = model.variances_from_topic && fit->lateral_observed ? fit->endpoint_bound_lat : 0.0;
  const Eigen::Vector3d speed_var(legEdgeForwardVariance(*fit, gain, model.variances_from_topic), lateral_var, 0.0);
  const Eigen::Matrix3d lever = wheel_detail::skew(model.lever_arm);
  const Eigen::Matrix3d turn = wheel_detail::skew(rate);
  const Eigen::Matrix3d mount = wheel_detail::skew(forward);
  Eigen::Matrix3d cov = model.robot_to_imu * speed_var.asDiagonal() * model.robot_to_imu.transpose() + oscillation;
  cov.noalias() += lever * (angular.covariance + gyro_bias_cov) * lever.transpose();
  cov.noalias() += (model.lever_sigma * model.lever_sigma) * turn * turn.transpose();
  cov.noalias() += (model.mount_sigma * model.mount_sigma) * mount * mount.transpose();
  SpecificForceEdge edge(legEdgeVelocity(gain * fit->v, model.robot_to_imu, rate, model.lever_arm),
                         Eigen::Matrix3d(0.5 * (cov + cov.transpose())),
                         true);
  edge.valid = edge.velocity.allFinite() && edge.covariance.allFinite();
  return edge;
}

/// The lean, in radians, that a horizontal acceleration error of this size puts on
/// the measured vertical — for logs and tests, not for the update.
inline double leanOfAcceleration(const Eigen::Vector3d & accel, double gravity)
{
  if (!(gravity > 0.0) || !accel.allFinite()) {
    return 0.0;
  }
  return std::atan2(std::hypot(accel.x(), accel.y()), gravity);
}

// ── What a levelling leaves in the attitude it set ───────────────────────────
// At rest the accelerometer reads b_a − Rᵀg (FAST-LIO's IMU model, g the gravity state), a specific force of
// magnitude G — the IMU scaling makes the accelerometer mean exactly G_m_s2, and b_a is in the same units. An
// attitude turned until the vertical it predicts is that mean's direction keeps what tilted the mean:
// δθ = [up_body]× (b_a / G + e), with e the mean's own error in unit-vector units and δθ the right perturbation
// R·Exp(δθ). Rotation about the vertical is not in it. (The update that levels a running filter models the
// reading itself: stationary_gravity_rows.hpp.)

/// The covariance of that tilt and its covariance with b_a.
struct LevelledTilt
{
  Eigen::Matrix3d tilt;
  Eigen::Matrix3d tilt_bias;
};

/// bias_variance is that of each axis of b_a, mean_variance that of each axis of e.
inline LevelledTilt levelledTilt(const Eigen::Vector3d & up_body,
                                 double bias_variance,
                                 const Eigen::Vector3d & mean_variance,
                                 double gravity)
{
  Eigen::Matrix3d cross;
  cross << 0.0, -up_body.z(), up_body.y(), up_body.z(), 0.0, -up_body.x(), -up_body.y(), up_body.x(), 0.0;
  Eigen::Matrix3d lean = Eigen::Matrix3d::Identity() * (bias_variance / (gravity * gravity));
  lean.diagonal() += mean_variance;
  return {cross * lean * cross.transpose(), cross * (bias_variance / gravity)};
}

}  // namespace fast_lio
