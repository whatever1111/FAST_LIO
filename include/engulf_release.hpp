// engulf_release.hpp — what the state and its covariance become when an engulfment stretch is released.
//
// The guard freezes the map while the scan is engulfed (far field collapsed) and releases it once the far
// field has been back for a few scans. Two things about that release moment were measured on the m20
// doorways (docs/PGO_LOOP_TUNING.md §7.8): the velocity was discarded to zero while the platform was
// walking out of the door at 0.4-0.9 m/s, and the covariance still claimed centimetre / 0.06° certainty
// although the pose had drifted 0.3-0.5 m and up to 2° against the frozen map. The next scans then
// explained the resulting along-track innovation partly through roll/pitch (2-5 m wall points above the
// sensor) and the map was rebuilt around the wrong pose.
//
// This header decides the released velocity (legs, kept estimate, or the legacy zero) with the 1-σ that
// assignment deserves, and states every velocity written outside an update (a release, the scan-hole clamp) as the
// linear step of the filter's error it is (VelocityAssignment): e+ = F e + e_ext + c + S w, F the identity with the
// velocity's rows replaced by what the new value takes of the state, e_ext its own error, independent of everything
// the filter holds, c the part of it the filter's prediction took too (the legs' lever term reads the gyro), and S
// what it takes of the errors that persist across measurements. The legs' velocity is the IMU point's, from the
// same edge a gravity window would take at the scan's end (legSpecificForceEdge()). A velocity that is kept is no
// step at all: the covariance, its cross terms and whatever follows them stay exactly as they are. Pure C++ + Eigen,
// no ROS, no estimator types (applyVelocityAssignment() takes the filter and the window as templates).

#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>

#include "imu_exact_discretization.hpp"
#include "imu_specific_force_window.hpp"

namespace fast_lio
{

enum class ReleaseVelocitySource
{
  kZero,  ///< legacy: discard the blind stretch's velocity
  kLeg,   ///< the newest leg-odometry sample, rotated into the world; falls back to kKeep when stale
  kKeep   ///< the estimate carried through the blind stretch; falls back to kZero when it is a runaway
};

struct ReleaseVelocityParams
{
  ReleaseVelocitySource source = ReleaseVelocitySource::kZero;
  double leg_max_age_s = 0.5;  ///< s; an older leg sample is not evidence of the current speed
  double leg_sigma = 0.3;      ///< m/s; 1-σ of a leg-derived velocity (scale and slip on this platform)
  double keep_sigma = 0.5;     ///< m/s; 1-σ of the estimate carried through the blind stretch
  double zero_sigma = 0.0;     ///< m/s; 1-σ written for a discarded velocity (0 = leave P alone, legacy)
  double max_speed = 3.0;      ///< m/s; an estimate above this is a runaway and is discarded
};

struct ReleaseVelocityDecision
{
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();  ///< world-frame velocity to write into the state
  double sigma = 0.0;                                  ///< 1-σ for the velocity block (0 = leave P alone)
  ReleaseVelocitySource used = ReleaseVelocitySource::kZero;
};

/// The velocity to carry out of an engulfment stretch, from the legs' velocity in the frame R_world_body takes into
/// the world. `leg_age_s` < 0 means there is no leg sample at all.
inline ReleaseVelocityDecision releaseVelocity(const Eigen::Vector3d & vel_estimate,
                                               const Eigen::Matrix3d & R_world_body,
                                               const Eigen::Vector3d & leg_velocity_body,
                                               double leg_age_s,
                                               const ReleaseVelocityParams & p)
{
  ReleaseVelocityDecision d;
  const bool estimate_ok = vel_estimate.allFinite() && std::isfinite(p.max_speed) && vel_estimate.norm() <= p.max_speed;
  const bool leg_ok = leg_velocity_body.allFinite() && R_world_body.allFinite() && std::isfinite(leg_age_s) &&
                      leg_age_s >= 0.0 && leg_age_s <= p.leg_max_age_s;
  if (p.source == ReleaseVelocitySource::kLeg && leg_ok) {
    d.velocity = R_world_body * leg_velocity_body;
    d.sigma = p.leg_sigma;
    d.used = ReleaseVelocitySource::kLeg;
    return d;
  }
  if (p.source != ReleaseVelocitySource::kZero && estimate_ok) {
    d.velocity = vel_estimate;
    d.sigma = p.keep_sigma;
    d.used = ReleaseVelocitySource::kKeep;
    return d;
  }
  d.velocity.setZero();
  d.sigma = p.zero_sigma;
  d.used = ReleaseVelocitySource::kZero;
  return d;
}

/// m/s, the 1-sigma a release from the legs' edge takes for the legs' own error: the edge's along the direction it
/// knows least, and no less than leg_sigma, the release's statement of the legs after a blind stretch.
inline double releaseLegSigma(const SpecificForceEdge & leg, double leg_sigma)
{
  const double floor = std::isfinite(leg_sigma) ? std::max(leg_sigma, 0.0) : 0.0;
  return std::sqrt(std::max(floor * floor, leg.maxVariance()));
}

/// The velocity to carry out of an engulfment stretch, with the legs' edge at the release (legSpecificForceEdge()):
/// the IMU point's velocity in the IMU frame, v_I = R_robot_to_imu v_legs + (omega - b_g) x r, from leg and gyro
/// samples no earlier measurement took, R_world_imu the attitude. `leg_age_s` is the age of its newest leg sample (< 0:
/// none) and `shared_bounded` whether the filter's IMU-driven part G holds the noise of the gyro samples its lever term
/// reads (ImuSpecificForceWindow::holdsNoiseOfSamplesFrom()): without that the legs' velocity is not used. From the
/// legs, v = R_world_imu v_I with releaseLegSigma().
inline ReleaseVelocityDecision releaseVelocity(const Eigen::Vector3d & vel_estimate,
                                               const Eigen::Matrix3d & R_world_imu,
                                               const SpecificForceEdge & leg,
                                               double leg_age_s,
                                               bool shared_bounded,
                                               const ReleaseVelocityParams & p)
{
  const bool usable = leg.valid && leg.has_leg_kinematics && shared_bounded;
  ReleaseVelocityDecision d = releaseVelocity(vel_estimate, R_world_imu, leg.velocity, usable ? leg_age_s : -1.0, p);
  if (d.used == ReleaseVelocitySource::kLeg) {
    d.sigma = releaseLegSigma(leg, p.leg_sigma);
  }
  return d;
}

/// A velocity written outside an update. kKeep: nothing changes. kLinear: the new velocity's error is
/// rows e + n + c + persistent w: e the filter's error before; n independent of it, of covariance `noise`; c of
/// covariance `shared`, the part the filter's prediction took too (it reads IMU samples the prediction read),
/// correlated with e only through the filter's IMU-driven part G; w the nine errors that persist across measurements,
/// at unit covariance (SpecificForceEdge::structure()). kOverwrite: the value is written over and the covariance left
/// as it was, a step no transition states (the legacy zero with no sigma).
struct VelocityAssignment
{
  enum class Kind
  {
    kKeep,
    kLinear,
    kOverwrite,
  };
  Kind kind = Kind::kKeep;
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  Eigen::Matrix<double, 3, 23> rows = Eigen::Matrix<double, 3, 23>::Zero();
  Eigen::Matrix3d noise = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d shared = Eigen::Matrix3d::Zero();
  Eigen::Matrix<double, 3, 9> persistent = Eigen::Matrix<double, 3, 9>::Zero();
  // Reference-velocity sensitivity (I - D) J_ref_v (3 x 13) and stochastic covariance (I - D) P_ref_vv (I - D)^T
  // carried through a scan-hole velocity clamp v+ = r + f(v - r).
  Eigen::Matrix<double, 3, 13> ref_theta = Eigen::Matrix<double, 3, 13>::Zero();
  Eigen::Matrix3d ref_vel_cov = Eigen::Matrix3d::Zero();
};

/// The assignment as a transform of the whole error: F the identity but for the velocity's rows, Q_ext the noise on
/// the velocity's block, S the persistent rows on the velocity's.
inline void velocityStateTransform(const VelocityAssignment & a,
                                   ExactImuStep23::Matrix & transition,
                                   ExactImuStep23::Matrix & noise,
                                   Eigen::Matrix<double, 23, 9> & persistent)
{
  constexpr int kVel = imu_step_detail::kVel;
  transition.setIdentity();
  noise.setZero();
  persistent.setZero();
  transition.middleRows<3>(kVel) = a.rows;
  noise.block<3, 3>(kVel, kVel) = 0.5 * (a.noise + a.noise.transpose());
  persistent.middleRows<3>(kVel) = a.persistent;
}

/// The released velocity (releaseVelocity()) as the step it is. Kept: none. From the legs' edge, v = R v_I with R the
/// attitude: the truth is R Exp(theta) v_I_true and the edge's error v_I - v_I_true = n - [r]x (eps + db_g) + s w
/// (SpecificForceEdge), so the new error v_true - v is -R [v_I]x theta + R [r]x db_g - R n + R [r]x eps - R s w: rows
/// -R [v_I]x on the attitude and R [r]x on the gyro bias, noise sigma^2 I (sigma the decision's, which bounds
/// R Cov(n) R^T), shared R [r]x Cov(eps) [r]x^T R^T (the gyro endpoint's samples the prediction read) and persistent
/// -R s. Zero: nothing of the state, rows none and noise zero_sigma^2 I; with no zero_sigma the legacy overwrite.
inline VelocityAssignment releaseVelocityAssignment(const ReleaseVelocityDecision & d,
                                                    const Eigen::Matrix3d & R_world_imu,
                                                    const SpecificForceEdge & leg)
{
  using imu_step_detail::skew;
  VelocityAssignment a;
  a.velocity = d.velocity;
  if (d.used == ReleaseVelocitySource::kKeep) {
    return a;
  }
  const bool sigma_ok = std::isfinite(d.sigma) && d.sigma > 0.0;
  if (d.used == ReleaseVelocitySource::kLeg) {
    const Eigen::Matrix3d lever = R_world_imu * skew(leg.lever_arm);
    a.kind = VelocityAssignment::Kind::kLinear;
    a.rows.middleCols<3>(imu_step_detail::kRot) = -R_world_imu * skew(leg.velocity);
    a.rows.middleCols<3>(imu_step_detail::kGyroBias) = lever;
    if (sigma_ok) {
      a.noise = d.sigma * d.sigma * Eigen::Matrix3d::Identity();
    }
    a.shared = lever * leg.gyro_end_cov * lever.transpose();
    a.shared = (0.5 * (a.shared + a.shared.transpose())).eval();
    a.persistent = -R_world_imu * leg.structure();
    return a;
  }
  a.kind = sigma_ok ? VelocityAssignment::Kind::kLinear : VelocityAssignment::Kind::kOverwrite;
  a.noise = sigma_ok ? Eigen::Matrix3d(d.sigma * d.sigma * Eigen::Matrix3d::Identity()) : Eigen::Matrix3d::Zero();
  return a;
}

/// The scan-hole guard's clamp of the velocity change across a hole, v+ = v_ref + (dv_max / |d|) d, d = v - v_ref,
/// v_ref the velocity before the hole: no clamp (kKeep) unless |d| > dv_max. The clamp's derivative takes the
/// current velocity's error by D = (dv_max / |d|)(I - d^ d^T) and the reference velocity's error by (I - D), so
/// delta v+ = D delta v + (I - D) delta v_ref + e_cap. When ref_j_vel / ref_p_vel are supplied, (I - D) J_ref_v
/// and (I - D) P_ref_vv (I - D)^T are carried into the filter and export witness.
inline VelocityAssignment clampedVelocityAssignment(const Eigen::Vector3d & velocity,
                                                    const Eigen::Vector3d & reference,
                                                    double dv_max,
                                                    double sigma,
                                                    const Eigen::Matrix<double, 3, 13> * ref_j_vel = nullptr,
                                                    const Eigen::Matrix3d * ref_p_vel = nullptr)
{
  VelocityAssignment a;
  a.velocity = velocity;
  const Eigen::Vector3d d = velocity - reference;
  const double norm = d.norm();
  if (!std::isfinite(norm) || !std::isfinite(dv_max) || !(dv_max >= 0.0) || !(norm > dv_max)) {
    return a;
  }
  const double ratio = dv_max / norm;
  const Eigen::Vector3d along = d / norm;
  const Eigen::Matrix3d radial = along * along.transpose();
  const Eigen::Matrix3d D = ratio * (Eigen::Matrix3d::Identity() - radial);
  const Eigen::Matrix3d keep_ref = Eigen::Matrix3d::Identity() - D;
  a.kind = VelocityAssignment::Kind::kLinear;
  a.velocity = reference + ratio * d;
  a.rows.middleCols<3>(imu_step_detail::kVel) = D;
  a.noise = dv_max * dv_max * radial;
  if (std::isfinite(sigma) && sigma > 0.0) {
    a.noise.diagonal().array() += sigma * sigma;
  }
  if (ref_j_vel != nullptr && ref_j_vel->allFinite()) {
    a.ref_theta.noalias() = keep_ref * (*ref_j_vel);
  }
  if (ref_p_vel != nullptr && ref_p_vel->allFinite()) {
    const Eigen::Matrix3d cov_ref = keep_ref * (*ref_p_vel) * keep_ref.transpose();
    a.ref_vel_cov = 0.5 * (cov_ref + cov_ref.transpose());
  }
  return a;
}

/// Applies an assignment to the filter (esekf), with the window (ImuSpecificForceWindow) whose part G of the
/// covariance bounds what the IMU noise the prediction took drives in the filter's error; the window has followed the
/// filter's earlier updates. Kept: nothing. Overwritten: the legacy write with the covariance as it was. Linear: the
/// velocity mean (set_velocity) and its pure-congruence error transform (apply_linear_state_transform), which updates
/// the stochastic covariance P_, the 13D persistent calibration sensitivity J (columns 7..12 for the six rigid leg
/// parameters), the 5 s rolling gait-bias envelope xi_source_, and the pre/post linear-step witness record. With a
/// shared gyro part c, G takes the Split-CI bound 2 F G F^T + 2 E Cov(c) E^T (onDependentUpdate()).
template<typename Filter, typename Window>
void applyVelocityAssignment(Filter & kf, Window & window, const VelocityAssignment & a, double now_sec = 0.0)
{
  if (a.kind == VelocityAssignment::Kind::kKeep) {
    return;
  }
  if (a.kind == VelocityAssignment::Kind::kOverwrite) {
    kf.assign_velocity_with_covariance(a.velocity, 0.0);
    return;
  }
  ExactImuStep23::Matrix transition;
  ExactImuStep23::Matrix noise;
  Eigen::Matrix<double, 23, 9> persistent;
  velocityStateTransform(a, transition, noise, persistent);
  const bool has_shared = !a.shared.isZero(0.0);
  const bool has_ref_theta = !a.ref_theta.isZero(0.0);
  const bool has_ref_cov = !a.ref_vel_cov.isZero(0.0);
  typename Filter::CalibrationHistory b_theta_ref = Filter::CalibrationHistory::Zero();
  if (has_ref_theta) {
    b_theta_ref.template middleRows<3>(imu_step_detail::kVel) = a.ref_theta;
  }
  ExactImuStep23::Matrix q_ref = ExactImuStep23::Matrix::Zero();
  if (has_ref_cov) {
    q_ref.template block<3, 3>(imu_step_detail::kVel, imu_step_detail::kVel) = a.ref_vel_cov;
  }
  const auto & g_imu = window.enabled() ? window.dependentCovariance() : kf.currentWheelImuPrior();
  kf.set_velocity(a.velocity);
  kf.apply_linear_state_transform(transition,
                                  noise,
                                  &persistent,
                                  has_shared ? &a.shared : nullptr,
                                  has_shared ? &g_imu : nullptr,
                                  now_sec,
                                  has_ref_theta ? &b_theta_ref : nullptr,
                                  has_ref_cov ? &q_ref : nullptr);
  if (has_shared) {
    ExactImuStep23::Matrix taken;
    kf.takeUpdateTransition(taken);
    Eigen::Matrix<double, 23, 3> velocity_columns = Eigen::Matrix<double, 23, 3>::Zero();
    velocity_columns.middleRows<3>(imu_step_detail::kVel).setIdentity();
    window.onDependentUpdate(transition, velocity_columns, a.shared);
  }
}

}  // namespace fast_lio
