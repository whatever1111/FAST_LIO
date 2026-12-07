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
// Pure C++ + Eigen. No ROS, no estimator types. Not synchronized: the scan thread owns it.

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <optional>

#include "frontend_gravity.hpp"

namespace fast_lio
{

/// The IMU point's velocity in the body frame at a window edge.
struct SpecificForceEdge
{
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();  ///< m/s
  double variance = 0.0;                               ///< (m/s)^2
  bool valid = false;                                  ///< measured there; a body at rest is zero, exactly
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
  double gyr_psd = 0.0;          ///< rad^2/s, the gyroscope's white noise, largest axis (0 disables Fisher deferral)
};

/// What a window measured when it closed.
struct SpecificForceClosure
{
  bool valid = false;                                             ///< the window gives a vertical
  bool all_static = false;                                        ///< every scan of it rested
  double duration = 0.0;                                          ///< s
  Eigen::Vector3d up = Eigen::Vector3d::UnitZ();                  ///< the measured direction, body frame at the end
  double variance = 0.0;                                          ///< rad^2, of each axis of `up`
  Eigen::Vector3d net_force = Eigen::Vector3d::Zero();            ///< m/s^2, mean reading less the linear acceleration
  Eigen::Vector3d linear_acceleration = Eigen::Vector3d::Zero();  ///< m/s^2, the term taken off; zero at rest
  Eigen::Matrix3d bias_map = Eigen::Matrix3d::Identity();         ///< J above
  Eigen::Vector3d mean_rate = Eigen::Vector3d::Zero();            ///< rad/s, time-weighted mean of the raw gyro
};

class ImuSpecificForceWindow
{
public:
  /// Edge velocity uncertainty adds this many standard deviations to the scalar magnitude gate (in units of g), so
  /// the gate widens continuously with edge_var rather than jumping discontinuously across rest/motion transitions.
  static constexpr double kEdgeMagnitudeGateSigma = 3.0;

  /// Starts a window at an edge, with nothing accumulated.
  void restart(const SpecificForceEdge & start)
  {
    *this = ImuSpecificForceWindow{};
    start_ = start;
  }

  /// One prediction step of the filter: `rate` the gyro with the filter's bias removed, `raw_rate` as measured,
  /// `force` the accelerometer reading in the filter's gravity units with its bias still in it.
  void accumulateSubstep(const Eigen::Vector3d & rate,
                         const Eigen::Vector3d & raw_rate,
                         const Eigen::Vector3d & force,
                         double h)
  {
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
    longest_step_ = std::max(longest_step_, h);
    unnoted_steps_ = true;
  }

  /// A scan starts. Steps of an earlier scan that ended without noteScan() are of a body nobody said rested.
  void openScan()
  {
    if (unnoted_steps_) {
      all_static_ = false;
    }
  }
  /// A scan of the window ended; whether the body rested over it.
  void noteScan(bool body_static)
  {
    all_static_ = all_static_ && body_static;
    unnoted_steps_ = false;
  }

  /// Whether the window spans window_s: less than one of its own steps is missing.
  bool complete(double window_s) const { return duration_ > 0.0 && duration_ + longest_step_ >= window_s; }
  double duration() const { return duration_; }
  bool allStatic() const { return all_static_; }

  /// The window's measurement, with the edge at its end. Invalid when the window is empty, when it moved and an
  /// edge has no velocity (or motion is not compensated), or when the net force is not gravity's magnitude.
  SpecificForceClosure evaluateClosure(const SpecificForceEdge & end, const SpecificForceWindowParams & params) const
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
    // Unified kinematics, variance and magnitude gate across rest and motion: when no starting edge has been
    // recorded yet (startup or right after an IMU gap) an all-static window starts at rest; otherwise both boundary
    // edges carry their continuous body velocity and variance into the exact same Fundamental-Theorem-of-Calculus
    // closure, including the exact (1/3) * gyr_psd * T gyro random-walk variance over the integration span.
    const SpecificForceEdge start = (!start_.valid && all_static_) ? restingEdge() : start_;
    if ((!all_static_ && !params.lin_accel_comp) || !start.valid || !end.valid) {
      return out;
    }
    const double static_var = params.noise_static * params.noise_static;
    const double white = params.acc_psd / (G_m_s2 * G_m_s2 * duration_);
    const double gyro_var = params.gyr_psd > 0.0 ? (params.gyr_psd * duration_ / 3.0) : 0.0;
    out.linear_acceleration = (end.velocity - now_from_start * start.velocity) / duration_;
    out.net_force = mean_force - out.linear_acceleration;
    const double scale = std::max(1.0, params.vel_sigma_scale);
    const double span = G_m_s2 * duration_;
    const double edge_var = (start.variance + end.variance) * scale * scale / (span * span);
    out.variance = static_var + white + edge_var + gyro_var;
    const double tolerance = params.accel_tol + kEdgeMagnitudeGateSigma * std::sqrt(edge_var + gyro_var);
    const double magnitude = out.net_force.norm();
    if (!(std::abs(magnitude - params.reference) <= tolerance * params.reference)) {
      return out;
    }
    out.up = out.net_force / magnitude;
    out.valid = true;
    return out;
  }

  /// Once the window spans at least window_s AND (when gyr_psd > 0) reaches the continuous Fisher-information-rate
  /// optimum d/dT [T * sigma_win^2(T)] >= 0 (edge_var <= noise_static^2 + (2/3) * gyr_psd * T), closes and returns
  /// its measurement; the next window starts at `end` so no sample is used twice. At rest (edge_var ~ 0) this closes
  /// immediately at window_s; under motion it extends smoothly until interior FTC velocity cancellation balances
  /// gyro random walk, with zero binary static/moving switch.
  std::optional<SpecificForceClosure>
  closeIfComplete(double window_s, const SpecificForceEdge & end, const SpecificForceWindowParams & params)
  {
    if (!complete(window_s)) {
      return std::nullopt;
    }
    const SpecificForceEdge start = (!start_.valid && all_static_) ? restingEdge() : start_;
    if (params.gyr_psd > 0.0 && start.valid && end.valid && (all_static_ || params.lin_accel_comp)) {
      const double scale = std::max(1.0, params.vel_sigma_scale);
      const double span = G_m_s2 * duration_;
      const double edge_var = (start.variance + end.variance) * scale * scale / (span * span);
      const double rate_floor = params.noise_static * params.noise_static + (2.0 / 3.0) * params.gyr_psd * duration_;
      if (edge_var > rate_floor) {
        return std::nullopt;
      }
    }
    const SpecificForceClosure closure = evaluateClosure(end, params);
    restart(end);
    return closure;
  }

private:
  Eigen::Matrix3d start_from_now_ = Eigen::Matrix3d::Identity();  // body now -> body at the window's start
  Eigen::Vector3d force_integral_ = Eigen::Vector3d::Zero();      // m/s, in the start frame
  Eigen::Matrix3d bias_integral_ = Eigen::Matrix3d::Zero();       // s, the rotation the bias rode through
  Eigen::Vector3d rate_integral_ = Eigen::Vector3d::Zero();       // rad, raw
  double duration_ = 0.0;
  double longest_step_ = 0.0;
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
