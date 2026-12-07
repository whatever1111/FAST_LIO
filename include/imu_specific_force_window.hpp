// imu_specific_force_window.hpp — the vertical a window of specific force measures, at rest and under way.
//
// An accelerometer on a rigid body reads a_m = R^T (dv/dt - g) + b_a, with R the body's attitude, v the IMU
// point's velocity and g the gravity vector, all in the odometry frame. Summing the readings of a window in the
// body frame of each instant, as a levelling window of a parked platform may, is wrong once the body turns: the
// frames differ, and a walking platform that yaws at 20 deg/s leaves a tilt of several degrees in such a mean.
// Carried into one frame by the gyro's own rotation the readings integrate exactly:
//
//   (1/T) int R_{b1<-b(t)} a_m dt  =  J b_a  -  R_1^T g  +  (v_b(t1) - R_{b1<-b0} v_b(t0)) / T
//
// with b0 and b1 the body frames at the window's ends, v_b the IMU point's velocity in the body frame there and
// J = (1/T) int R_{b1<-b(t)} dt the mean of the rotation the bias rides through. The last term is the window's
// mean linear acceleration, and only the body velocity at the two edges enters it: the legs measure it there
// (gravity_align_kinematics.hpp), and a constant scale error of their speed cancels in the difference of a
// straight stretch. What is left, J b_a - R_1^T g, is the reading the filter's state predicts; its direction is
// the measurement (specificForceDirectionModel).
//
// The window keeps the bias in the reading, so that the model can say how much of a tilt is bias; it removes the
// gyro bias the filter held at each step from the rotation only.
//
// The window's error is the filter's IMU noise over the window, the same noise the filter's prediction took: the
// window carries its own error z = (phi, eta), the turn of its rotation and the error of its force integral
// (computeExactWindowStep), its covariance and its covariance with the filter's state. The bias's walk inside the
// window, which the model's end-of-window b_a does not hold, is part of eta. A filter update between two steps moves
// the state's error and the correlation with it (onFilterLinearStep). At the close, the measurement's noise R and
// its covariance C with the state follow from z, so the update can take the correlation (esekf
// update_correlated_consider).
//
// Two windows in a row share no edge: with an edge window, the next one starts once the samples of the last edge
// are behind it (edge_gap_s), and an edge that cannot be measured leaves the window running to the next one.
//
// Pure C++ + Eigen. No ROS, no estimator types. Not synchronized: the scan thread owns it.

#pragma once

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "frontend_gravity.hpp"
#include "imu_exact_discretization.hpp"

namespace fast_lio
{

/// The IMU point's velocity in the body frame at a window edge, and its covariance.
struct SpecificForceEdge
{
  SpecificForceEdge() = default;
  SpecificForceEdge(const Eigen::Vector3d & v, double variance, bool ok)
      : velocity(v), covariance(variance * Eigen::Matrix3d::Identity()), valid(ok)
  {}
  SpecificForceEdge(const Eigen::Vector3d & v, const Eigen::Matrix3d & cov, bool ok)
      : velocity(v), covariance(cov), valid(ok)
  {}

  /// (m/s)^2, the variance along the direction the edge knows least.
  double maxVariance() const
  {
    return Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(covariance, Eigen::EigenvaluesOnly).eigenvalues().maxCoeff();
  }

  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();    ///< m/s
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();  ///< (m/s)^2
  bool valid = false;                                    ///< measured there; a body at rest is zero, exactly
};

/// The edge of a body the IMU says is at rest.
inline SpecificForceEdge restingEdge()
{
  return {Eigen::Vector3d::Zero(), 0.0, true};
}

struct SpecificForceWindowParams
{
  double accel_tol = 0.05;       ///< fraction of `reference` the net force may differ from it by, at rest
  double noise_static = 0.0008;  ///< rad, the direction's own sigma over a window at rest
  double vel_sigma_scale = 1.0;  ///< multiplies the edges' velocity sigma; values under 1 count as 1
  bool lin_accel_comp = false;   ///< windows under way are measured, with the legs' edges
  double reference = G_m_s2;     ///< m/s^2, the magnitude of the net force of a body that does not accelerate
  double acc_psd = 0.0;          ///< m^2/s^3, the accelerometer's white noise, largest axis
  double gyr_psd = 0.0;          ///< rad^2/s, the gyroscope's white noise, largest axis
  double b_acc_psd = 0.0;        ///< m^2/s^5, the accelerometer bias's walk, largest axis
  double edge_gap_s = 0.0;       ///< s, the span an edge's samples cover: the gap between two windows
};

/// What a window measured when it closed.
struct SpecificForceClosure
{
  bool valid = false;                                             ///< the window gives a vertical
  bool all_static = false;                                        ///< every scan of it rested
  double duration = 0.0;                                          ///< s
  Eigen::Vector3d up = Eigen::Vector3d::UnitZ();                  ///< the measured direction, body frame at the end
  double variance = 0.0;                                          ///< rad^2, mean over the axes across `up`
  Eigen::Vector3d net_force = Eigen::Vector3d::Zero();            ///< m/s^2, mean reading less the linear acceleration
  Eigen::Vector3d linear_acceleration = Eigen::Vector3d::Zero();  ///< m/s^2, the term taken off; zero at rest
  Eigen::Matrix3d bias_map = Eigen::Matrix3d::Identity();         ///< J above
  Eigen::Vector3d mean_rate = Eigen::Vector3d::Zero();            ///< rad/s, time-weighted mean of the raw gyro
  /// rad^2, the noise of `up`: across it the window's own, along it a variance no update can use (the update
  /// takes `up` across itself only).
  Eigen::Matrix3d measurement_cov = Eigen::Matrix3d::Zero();
  /// Cov(the filter's error state, the noise of `up`) at the close.
  Eigen::Matrix<double, 23, 3> cross_cov = Eigen::Matrix<double, 23, 3>::Zero();
};

class ImuSpecificForceWindow
{
public:
  using StateMatrix = ExactImuStep23::Matrix;
  /// Edge velocity uncertainty adds this many standard deviations to the scalar magnitude gate (in units of g), so
  /// the gate widens continuously with edge_var rather than jumping discontinuously across rest/motion transitions.
  static constexpr double kEdgeMagnitudeGateSigma = 3.0;

  /// Starts a window at an edge, with nothing accumulated.
  void restart(const SpecificForceEdge & start)
  {
    *this = ImuSpecificForceWindow{};
    start_ = start;
  }
  /// Ends the window without a measurement. The steps from here on count toward the gap before the next one
  /// (closeIfComplete()).
  void reset()
  {
    *this = ImuSpecificForceWindow{};
    armed_ = false;
  }

  /// One prediction step of the filter, the window's error with it: `in` the step as the filter takes it, psd the
  /// IMU's noise, prior and phi the filter's covariance before the step and its transition.
  void accumulateSubstep(const ImuStepInput & in,
                         const Eigen::Vector3d & raw_rate,
                         const Eigen::Vector3d & force,
                         const ImuContinuousPsd & psd,
                         const StateMatrix & prior,
                         const StateMatrix & phi)
  {
    if (armed_) {
      propagateError(computeExactWindowStep(in, psd, start_from_now_, bias_integral_), prior, phi);
    }
    accumulateSubstep(in.rate, raw_rate, force, in.h);
  }

  /// One prediction step of the filter: `rate` the gyro with the filter's bias removed, `raw_rate` as measured,
  /// `force` the accelerometer reading in the filter's gravity units with its bias still in it.
  void accumulateSubstep(const Eigen::Vector3d & rate,
                         const Eigen::Vector3d & raw_rate,
                         const Eigen::Vector3d & force,
                         double h)
  {
    if (!armed_) {
      gap_elapsed_s_ += h;
      return;
    }
    const Eigen::Vector3d half_turn = 0.5 * h * rate;
    const double half_angle = half_turn.norm();
    Eigen::Matrix3d half = Eigen::Matrix3d::Identity();
    if (half_angle > 0.0) {
      half = Eigen::AngleAxisd(half_angle, half_turn / half_angle).toRotationMatrix();
    }
    const Eigen::Matrix3d start_from_mid = start_from_now_ * half;
    force_integral_ += h * (start_from_mid * force);
    bias_integral_ += h * start_from_mid;
    rate_integral_ += h * raw_rate;
    start_from_now_ = start_from_mid * half;
    duration_ += h;
    unnoted_steps_ = true;
  }

  /// A filter update moved the state's error by `transition` (esekf takeUpdateTransition()): its correlation with
  /// the window's error moves along. The update's own noise is independent of the window.
  void onFilterLinearStep(const StateMatrix & transition) { cov_xw_ = (transition * cov_xw_).eval(); }

  /// A scan starts. Steps of an earlier scan that ended without noteScan() are of a body nobody said rested.
  void openScan()
  {
    if (unnoted_steps_) {
      all_static_ = false;
    }
    dropWithoutStart();
  }
  /// A scan of the window ended; whether the body rested over it.
  void noteScan(bool body_static)
  {
    all_static_ = all_static_ && body_static;
    unnoted_steps_ = false;
    dropWithoutStart();
  }

  /// Whether the window spans window_s.
  bool complete(double window_s) const { return armed_ && duration_ > 0.0 && reaches(duration_, window_s); }
  bool armed() const { return armed_; }
  double duration() const { return duration_; }
  bool allStatic() const { return all_static_; }
  /// Cov(z), z = (phi, eta), and Cov(the filter's error state, z).
  const Eigen::Matrix<double, 6, 6> & errorCovariance() const { return cov_ww_; }
  const Eigen::Matrix<double, 23, 6> & stateCovariance() const { return cov_xw_; }

  /// The window's measurement, with the edge at its end and the filter's accelerometer bias now. Invalid when the
  /// window is empty, when it moved and an edge has no velocity (or motion is not compensated), or when the net
  /// force is not gravity's magnitude.
  SpecificForceClosure evaluateClosure(const SpecificForceEdge & end,
                                       const SpecificForceWindowParams & params,
                                       const Eigen::Vector3d & accel_bias = Eigen::Vector3d::Zero()) const
  {
    SpecificForceClosure out;
    out.all_static = all_static_;
    out.duration = duration_;
    if (!(duration_ > 0.0)) {
      return out;
    }
    const Eigen::Matrix3d now_from_start = start_from_now_.transpose();
    const Eigen::Vector3d mean_force = now_from_start * force_integral_ / duration_;
    out.bias_map = now_from_start * bias_integral_ / duration_;
    out.mean_rate = rate_integral_ / duration_;
    const SpecificForceEdge start = startEdge();
    if ((!all_static_ && !params.lin_accel_comp) || !start.valid || !end.valid) {
      return out;
    }
    out.linear_acceleration = (end.velocity - now_from_start * start.velocity) / duration_;
    out.net_force = mean_force - out.linear_acceleration;
    const double scale = std::max(1.0, params.vel_sigma_scale);
    const double span = G_m_s2 * duration_;
    const double edge_var = (start.maxVariance() + end.maxVariance()) * scale * scale / (span * span);
    const double gyro_var = std::max(0.0, params.gyr_psd) * duration_ / 3.0;
    const double tolerance = params.accel_tol + kEdgeMagnitudeGateSigma * std::sqrt(edge_var + gyro_var);
    const double magnitude = out.net_force.norm();
    if (!(magnitude > 0.0) || !std::isfinite(magnitude) ||
        !(std::abs(magnitude - params.reference) <= tolerance * params.reference)) {
      return out;
    }
    out.up = out.net_force / magnitude;
    // The error of the measured net force is E z + (R_{b1<-b0} e_v0 - e_v1) / T, E = [-[q]x, R_{b1<-b0}] / T with q
    // the window's velocity change and start velocity in the end frame; its direction takes the part across `up`,
    // over the magnitude.
    const Eigen::Vector3d q = duration_ * (mean_force - out.bias_map * accel_bias) + now_from_start * start.velocity;
    Eigen::Matrix<double, 3, 6> error_map;
    error_map.leftCols<3>() = -imu_step_detail::skew(q) / duration_;
    error_map.rightCols<3>() = now_from_start / duration_;
    const Eigen::Matrix3d across = Eigen::Matrix3d::Identity() - out.up * out.up.transpose();
    const Eigen::Matrix<double, 3, 6> direction_map = across * error_map / magnitude;
    const Eigen::Matrix3d edges = now_from_start * start.covariance * now_from_start.transpose() + end.covariance;
    const double edge_scale = scale / (duration_ * magnitude);
    Eigen::Matrix3d tangent = direction_map * cov_ww_ * direction_map.transpose();
    tangent.noalias() += (edge_scale * edge_scale) * across * edges * across;
    tangent += params.noise_static * params.noise_static * across;
    tangent = (0.5 * (tangent + tangent.transpose())).eval();
    out.variance = 0.5 * tangent.trace();
    // Along `up` the update has no row (H and C have none there): any positive variance leaves it unchanged. The
    // window's own white noise along it, or the mean across, keeps R on the scale of the rest.
    double radial = std::max(out.variance, params.acc_psd / (G_m_s2 * G_m_s2 * duration_));
    if (!(radial > 0.0)) {
      radial = 1.0;
    }
    out.measurement_cov = tangent + radial * out.up * out.up.transpose();
    out.cross_cov = cov_xw_ * direction_map.transpose();
    out.valid = true;
    return out;
  }

  /// Arms a window at the first measured edge once the gap since the last one has passed. An armed window closes
  /// at a measured edge once it spans window_s and a longer one would no longer measure more per second
  /// (deferred()), and returns its measurement; a window that cannot close yet keeps running.
  std::optional<SpecificForceClosure> closeIfComplete(double window_s,
                                                      const SpecificForceEdge & end,
                                                      const SpecificForceWindowParams & params,
                                                      const Eigen::Vector3d & accel_bias = Eigen::Vector3d::Zero())
  {
    if (!armed_) {
      if (end.valid && reaches(gap_elapsed_s_, params.edge_gap_s)) {
        restart(end);
      }
      return std::nullopt;
    }
    if (!end.valid || !complete(window_s) || deferred(end, params)) {
      return std::nullopt;
    }
    const SpecificForceClosure closure = evaluateClosure(end, params, accel_bias);
    if (params.edge_gap_s > 0.0) {
      reset();
    } else {
      restart(end);
    }
    return closure;
  }

private:
  // The window spans `target` once its sum of steps does, give or take the rounding of that sum.
  static bool reaches(double elapsed, double target)
  {
    constexpr double kSumRoundingUlps = 64.0;
    const double tolerance =
      kSumRoundingUlps * std::numeric_limits<double>::epsilon() * std::max({elapsed, target, 1.0});
    return elapsed + tolerance >= target;
  }

  // An all-static window without a measured start started at rest.
  SpecificForceEdge startEdge() const { return (!start_.valid && all_static_) ? restingEdge() : start_; }

  // A window without a start edge stands on its rest alone: once the body moved it can give nothing.
  void dropWithoutStart()
  {
    if (armed_ && !start_.valid && !all_static_) {
      reset();
    }
  }

  // Whether a longer window still measures more per second of the cycle (T + gap): with the direction's variance
  // over one window sigma^2(T) = F0 + A / T + B / T^2 + D T / 3 (the static floor, the accelerometer's white noise,
  // the edges' velocities and the walks of the gyro and of the accelerometer bias), the cycle's variance-time
  // (T + gap) sigma^2(T) is still falling.
  bool deferred(const SpecificForceEdge & end, const SpecificForceWindowParams & params) const
  {
    const SpecificForceEdge start = startEdge();
    if (!start.valid || !(all_static_ || params.lin_accel_comp)) {
      return false;
    }
    const double scale = std::max(1.0, params.vel_sigma_scale);
    const double g_sq = G_m_s2 * G_m_s2;
    const double edges = scale * scale * (start.maxVariance() + end.maxVariance()) / g_sq;
    const double white = std::max(0.0, params.acc_psd) / g_sq;
    const double floor = params.noise_static * params.noise_static;
    const double walk = std::max(0.0, params.gyr_psd) + std::max(0.0, params.b_acc_psd) / g_sq;
    const double gap = std::max(0.0, params.edge_gap_s);
    const double t = duration_;
    const double falling = edges * (t + 2.0 * gap) / (t * t * t) + white * gap / (t * t);
    const double rising = floor + (2.0 / 3.0) * walk * t + (1.0 / 3.0) * walk * gap;
    return rising > 0.0 && falling > rising;
  }

  // One step of z = (phi, eta): z+ = F_ww z + F_wbg db_g + w, with db_g the filter's gyro bias error before the
  // step and w the step's share of the noise the filter's step takes too (q_xw).
  void propagateError(const ExactWindowStep & step, const StateMatrix & prior, const StateMatrix & phi)
  {
    constexpr int kGyroBias = imu_step_detail::kGyroBias;
    const Eigen::Matrix<double, 6, 6> mixed = step.f_wbg * cov_xw_.middleRows<3>(kGyroBias) * step.f_ww.transpose();
    Eigen::Matrix<double, 6, 6> ww = step.f_ww * cov_ww_ * step.f_ww.transpose() + mixed + mixed.transpose();
    ww.noalias() += step.f_wbg * prior.block<3, 3>(kGyroBias, kGyroBias) * step.f_wbg.transpose();
    cov_ww_ = 0.5 * (ww + ww.transpose()) + step.q_ww;
    Eigen::Matrix<double, 23, 6> xw = cov_xw_ * step.f_ww.transpose();
    xw.noalias() += prior.middleCols<3>(kGyroBias) * step.f_wbg.transpose();
    cov_xw_ = phi * xw + step.q_xw;
  }

  Eigen::Matrix3d start_from_now_ = Eigen::Matrix3d::Identity();  // body now -> body at the window's start
  Eigen::Vector3d force_integral_ = Eigen::Vector3d::Zero();      // m/s, in the start frame
  Eigen::Matrix3d bias_integral_ = Eigen::Matrix3d::Zero();       // s, the rotation the bias rode through
  Eigen::Vector3d rate_integral_ = Eigen::Vector3d::Zero();       // rad, raw
  Eigen::Matrix<double, 6, 6> cov_ww_ = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 23, 6> cov_xw_ = Eigen::Matrix<double, 23, 6>::Zero();
  double duration_ = 0.0;
  double gap_elapsed_s_ = 0.0;  // s, steps since the window ended without a successor
  bool armed_ = true;
  bool all_static_ = true;
  bool unnoted_steps_ = false;  // steps since the last noteScan()
  SpecificForceEdge start_;
};

/// The window's net force as a state predicts it, f = J b_a - R^T g, its direction h = f / |f| and the
/// derivatives of h: over the attitude's right perturbation, the accelerometer bias and the gravity's tangent.
struct SpecificForceDirectionModel
{
  Eigen::Vector3d predicted = Eigen::Vector3d::UnitZ();
  Eigen::Matrix3d attitude = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d accel_bias = Eigen::Matrix3d::Zero();
  Eigen::Matrix<double, 3, 2> gravity = Eigen::Matrix<double, 3, 2>::Zero();
};

/// A state that predicts no net force has no direction: the model is left at its defaults.
inline SpecificForceDirectionModel specificForceDirectionModel(const Eigen::Matrix3d & body_to_world,
                                                               const Eigen::Vector3d & gravity_world,
                                                               const Eigen::Vector3d & accel_bias,
                                                               const Eigen::Matrix<double, 3, 2> & gravity_tangent,
                                                               const Eigen::Matrix3d & bias_map)
{
  SpecificForceDirectionModel model;
  const Eigen::Vector3d s = -(body_to_world.transpose() * gravity_world);
  const Eigen::Vector3d f = bias_map * accel_bias + s;
  const double norm = f.norm();
  if (!(norm > 0.0) || !std::isfinite(norm)) {
    return model;
  }
  model.predicted = f / norm;
  // d h / d f: the part of a change across h, over the length the normalisation drops.
  const Eigen::Matrix3d across = (Eigen::Matrix3d::Identity() - model.predicted * model.predicted.transpose()) / norm;
  Eigen::Matrix3d s_cross;
  s_cross << 0.0, -s.z(), s.y(), s.z(), 0.0, -s.x(), -s.y(), s.x(), 0.0;
  model.attitude.noalias() = across * s_cross;
  model.accel_bias.noalias() = across * bias_map;
  model.gravity.noalias() = -across * body_to_world.transpose() * gravity_tangent;
  return model;
}

}  // namespace fast_lio
