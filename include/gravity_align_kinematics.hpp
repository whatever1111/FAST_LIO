// gravity_align_kinematics.hpp — the kinematic term the levelling prior has to
// subtract before a window-mean specific force can be read as a gravity direction.
//
// A rigid body's accelerometer measures f = dv_b/dt + ω×v_b − Rᵀg + b_a. The
// levelling prior in laserMapping.cpp subtracted only the centripetal ω×v_b and
// took the 1 s window mean of the rest as the body-frame vertical. The window
// mean of dv_b/dt is not zero: it is (v_b(end) − v_b(start))/span, and on the m20
// a doorway stop or start moves that by 4–7° of lean inside a window the prior
// then trusts at 0.46° (docs/PGO_LOOP_TUNING.md §7.3). Only the body velocity at
// the two window edges enters, and the legs measure it there (legEdgeVelocity).
// An edge without a leg velocity has no derivative; the term is undefined there,
// and the honest answer is to withhold the prior for that window rather than
// level onto a number that is neither gravity nor acceleration.
//
// The same edges carry the leg velocity's variance, which bounds the error
// of the compensation: σ = scale · sqrt(var_start + var_end) / (g · span), in the
// unit-vector units the prior's residual uses. Where the velocity is
// uncertain the sigma grows and the prior fades on its own — no threshold.
//
// Pure C++ + Eigen. No ROS, no estimator types.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>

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
/// averaged over the same edge window as the speed. The filter's own velocity is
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

/// m/s; a leg speed below this on a body the IMU says is moving is the bridge's
/// "cannot measure" (threshold crossing, slip), not a measurement.
constexpr double kLegEdgeStandstillSpeed = 0.05;
/// samples; fewer than this inside the edge window is no edge (50 Hz → 10 per 0.2 s).
constexpr int kLegEdgeMinSamples = 3;

/// Whether a leg edge is usable: enough samples, finite, and not "zero while moving".
inline bool legEdgeValid(int samples, double vx_mean, bool body_static)
{
  if (samples < kLegEdgeMinSamples || !std::isfinite(vx_mean)) {
    return false;
  }
  return !(std::abs(vx_mean) < kLegEdgeStandstillSpeed && !body_static);
}

/// (m/s)²; the edge's velocity variance: the gait residual of the edge mean while
/// moving, exact zero when the legs and the IMU agree the body is parked.
inline double legEdgeVariance(double vx_mean, bool body_static, double leg_vel_sigma)
{
  if (std::abs(vx_mean) < kLegEdgeStandstillSpeed && body_static) {
    return 0.0;
  }
  return leg_vel_sigma * leg_vel_sigma;
}

/// The levelling measurement's sigma, unit-vector units (rad). It describes the 1 s specific-force
/// mean itself — exact at rest, a gait floor while moving — and the Kalman gain, through the attitude
/// covariance, decides how much of it to use where the LiDAR is weak. Who else constrains roll/pitch
/// does not enter: a sigma keyed on the scene was 6-15x off the residual while moving on the m20.
inline double levellingSigma(bool body_static, double noise_static, double noise_moving)
{
  return body_static ? noise_static : noise_moving;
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

// ── The accelerometer bias in the levelling measurement ──────────────────────
// At rest the accelerometer reads b_a − Rᵀg (FAST-LIO's IMU model, g the gravity state), a specific force of
// magnitude G — the IMU scaling makes the accelerometer mean exactly G_m_s2, and b_a is in the same units. Its
// direction is, to first order in b_a/G, up_body + P⊥·b_a/G with P⊥ = I − up_body·up_bodyᵀ: the bias across the
// vertical tilts the measured vertical, the bias along it only changes the length the normalisation drops. A
// levelling measurement therefore carries both the bias term and its column.

/// I − u·uᵀ for a unit vector u: the projection across it.
inline Eigen::Matrix3d projectionAcross(const Eigen::Vector3d & unit)
{
  return Eigen::Matrix3d::Identity() - unit * unit.transpose();
}

/// The body-frame vertical with the first-order horizontal bias contribution P⊥·b_a/G.
inline Eigen::Vector3d
levellingPrediction(const Eigen::Vector3d & up_body, const Eigen::Vector3d & bias, double gravity)
{
  return up_body + projectionAcross(up_body) * bias / gravity;
}

/// ∂ levellingPrediction / ∂b_a: P⊥/G.
inline Eigen::Matrix3d levellingBiasJacobian(const Eigen::Vector3d & up_body, double gravity)
{
  return projectionAcross(up_body) / gravity;
}

/// ∂ levellingPrediction / ∂up_body: (1 − uᵀb/G)I − u·bᵀ/G.
inline Eigen::Matrix3d
levellingUpJacobian(const Eigen::Vector3d & up_body, const Eigen::Vector3d & bias, double gravity)
{
  return (1.0 - up_body.dot(bias) / gravity) * Eigen::Matrix3d::Identity() - (up_body * bias.transpose()) / gravity;
}

/// ∂ levellingPrediction / ∂δθ for right-perturbation R_new = R · Exp(δθ), where up_body = Rᵀ u_world: A · [up_body]×.
inline Eigen::Matrix3d
levellingAttitudeJacobian(const Eigen::Vector3d & up_body, const Eigen::Vector3d & bias, double gravity)
{
  Eigen::Matrix3d cross;
  cross << 0.0, -up_body.z(), up_body.y(), up_body.z(), 0.0, -up_body.x(), -up_body.y(), up_body.x(), 0.0;
  return levellingUpJacobian(up_body, bias, gravity) * cross;
}

/// ∂ levellingPrediction / ∂δγ for S² gravity perturbation δg = M(g) · δγ, g_norm = ‖g‖: −(1/g_norm) · A · Rᵀ · M(g).
inline Eigen::Matrix<double, 3, 2> levellingGravityJacobian(const Eigen::Vector3d & up_body,
                                                            const Eigen::Vector3d & bias,
                                                            double gravity,
                                                            const Eigen::Matrix3d & R_world_body,
                                                            const Eigen::Matrix<double, 3, 2> & s2_mx,
                                                            double grav_norm)
{
  if (!(grav_norm > 1e-6))
    return Eigen::Matrix<double, 3, 2>::Zero();
  return -(1.0 / grav_norm) * levellingUpJacobian(up_body, bias, gravity) * R_world_body.transpose() * s2_mx;
}

// ── What a levelling leaves in the attitude it set ───────────────────────────
// An attitude turned until the vertical it predicts is the accelerometer mean's direction keeps what tilted that
// mean: δθ = [up_body]× (b_a / G + e), with e the mean's own error in unit-vector units and δθ the right
// perturbation of levellingAttitudeJacobian. Rotation about the vertical is not in it.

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
