// imu_exact_discretization.hpp — one prediction step of the filter's IMU error state in closed form.
//
// The noise parameters are continuous power spectral densities: gyr [rad^2/s], acc [m^2/s^3], b_gyr [rad^2/s^3]
// and b_acc [m^2/s^5], per axis of the IMU frame. Over a step of length h, with the attitude, the specific force
// and the gravity tangent held at the step's start, the error dynamics
//
//   d(theta)/dt = -[omega]x theta - b_g - n_g          d(b_g)/dt = n_bg
//   d(v)/dt     = -R [a]x theta - R b_a + B_g xi - R n_a     d(b_a)/dt = n_ba
//   d(p)/dt     = v
//
// integrate exactly: the transition phi and the step noise qd below are that integral, every cross block included.
// A step split in two composes to the same pair, which the per-sample form (h f_w) Q (h f_w)^T does not: its noise
// shrinks with the number of pieces. The filter and the export companion take the one pair computed here.
//
// The inputs of a step are the mean of the two raw samples around it. When the rate changed between them, the
// trapezoid leaves an error the white noise does not account for: of a rate that moved by `change` across the
// step, the Brownian-bridge variance of the integral is h^2/12 change change^T. The part of the change the
// samples' own white noise explains (2 psd / h along the change) is taken off first, so a platform at rest adds
// nothing and a footfall adds what it left unmodelled.
//
// Pure C++ + Eigen. No ROS, no estimator types.

#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>

namespace fast_lio
{

/// Continuous power spectral densities of the IMU's noise, per axis of the IMU frame.
struct ImuContinuousPsd
{
  Eigen::Vector3d gyr = Eigen::Vector3d::Zero();    ///< rad^2/s, angular random walk squared
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();    ///< m^2/s^3, velocity random walk squared
  Eigen::Vector3d b_gyr = Eigen::Vector3d::Zero();  ///< rad^2/s^3, gyro bias random walk
  Eigen::Vector3d b_acc = Eigen::Vector3d::Zero();  ///< m^2/s^5, accelerometer bias random walk
};

/// One step as the filter takes it, frozen at the step's start.
struct ImuStepInput
{
  double h = 0.0;                                                                     ///< s
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();                             ///< body to world
  Eigen::Vector3d rate = Eigen::Vector3d::Zero();                                     ///< rad/s, bias removed
  Eigen::Vector3d specific_force = Eigen::Vector3d::Zero();                           ///< m/s^2, bias removed
  Eigen::Matrix<double, 3, 2> gravity_tangent = Eigen::Matrix<double, 3, 2>::Zero();  ///< the gravity state's basis
  Eigen::Vector3d rate_change = Eigen::Vector3d::Zero();   ///< rad/s, the raw rate's change across the step
  Eigen::Vector3d force_change = Eigen::Vector3d::Zero();  ///< m/s^2, the raw specific force's change across it
};

/// The transition and the step noise over the filter's 23 error states (use-ikfom.hpp).
struct ExactImuStep23
{
  using Matrix = Eigen::Matrix<double, 23, 23>;
  Matrix phi = Matrix::Identity();
  Matrix qd = Matrix::Zero();
};

namespace imu_step_detail
{
constexpr int kPos = 0;
constexpr int kRot = 3;
constexpr int kVel = 12;
constexpr int kGyroBias = 15;
constexpr int kAccelBias = 18;
constexpr int kGravity = 21;

inline Eigen::Matrix3d skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

/// exp(-[phi]x), the error's own turn over the step, and the right Jacobian J_r(phi) that integrates it.
struct RotationStep
{
  Eigen::Matrix3d transport = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d right_jacobian = Eigen::Matrix3d::Identity();
};

inline RotationStep rotationStep(const Eigen::Vector3d & phi)
{
  // Below this angle the series' first dropped term, angle^4 / 120, is under the last bit of a double.
  constexpr double kSeriesAngle = 1e-4;
  const double angle_sq = phi.squaredNorm();
  const double angle = std::sqrt(angle_sq);
  double sinc = 1.0 - angle_sq / 6.0;           // sin(t) / t
  double half_versine = 0.5 - angle_sq / 24.0;  // (1 - cos(t)) / t^2
  double cubic = 1.0 / 6.0 - angle_sq / 120.0;  // (t - sin(t)) / t^3
  if (angle > kSeriesAngle) {
    sinc = std::sin(angle) / angle;
    half_versine = (1.0 - std::cos(angle)) / angle_sq;
    cubic = (angle - std::sin(angle)) / (angle_sq * angle);
  }
  const Eigen::Matrix3d k = skew(phi);
  const Eigen::Matrix3d k_sq = k * k;
  RotationStep step;
  step.transport = Eigen::Matrix3d::Identity() - sinc * k + half_versine * k_sq;
  step.right_jacobian = Eigen::Matrix3d::Identity() - half_versine * k + cubic * k_sq;
  return step;
}
}  // namespace imu_step_detail

/// What the trapezoid leaves of an input that changed by `change` across a step of length h, the samples' white
/// noise of density `psd` taken off: h^2/12 max(0, 1 - 2 psd_along / (h |change|^2)) change change^T.
inline Eigen::Matrix3d quadratureRemainder3d(double h, const Eigen::Vector3d & change, const Eigen::Vector3d & psd)
{
  const double change_sq = change.squaredNorm();
  if (!(change_sq > 0.0)) {
    return Eigen::Matrix3d::Zero();
  }
  const double psd_along = change.dot(psd.cwiseProduct(change)) / change_sq;
  const double unexplained = std::max(0.0, 1.0 - 2.0 * psd_along / (h * change_sq));
  return (h * h / 12.0 * unexplained) * change * change.transpose();
}

inline void fillExactImuTransition23(const ImuStepInput & in, ExactImuStep23::Matrix & phi)
{
  using namespace imu_step_detail;
  const double h = in.h;
  const double h_sq = h * h;
  const RotationStep turn = rotationStep(in.rate * h);
  const Eigen::Matrix3d lever = in.rotation * skew(in.specific_force);  // A = R [a]x
  phi.setIdentity();
  phi.block<3, 3>(kRot, kRot) = turn.transport;
  phi.block<3, 3>(kRot, kGyroBias) = -h * turn.right_jacobian;
  phi.block<3, 3>(kVel, kRot) = -h * lever;
  phi.block<3, 3>(kVel, kGyroBias) = 0.5 * h_sq * lever;
  phi.block<3, 3>(kVel, kAccelBias) = -h * in.rotation;
  phi.block<3, 2>(kVel, kGravity) = h * in.gravity_tangent;
  phi.block<3, 3>(kPos, kVel) = h * Eigen::Matrix3d::Identity();
  phi.block<3, 3>(kPos, kRot) = -0.5 * h_sq * lever;
  phi.block<3, 3>(kPos, kGyroBias) = h_sq * h / 6.0 * lever;
  phi.block<3, 3>(kPos, kAccelBias) = -0.5 * h_sq * in.rotation;
  phi.block<3, 2>(kPos, kGravity) = 0.5 * h_sq * in.gravity_tangent;
}

inline void fillExactImuNoise23(const ImuStepInput & in, const ImuContinuousPsd & psd, ExactImuStep23::Matrix & qd)
{
  using namespace imu_step_detail;
  const double h = in.h;
  const double h2 = h * h, h3 = h2 * h, h4 = h3 * h, h5 = h4 * h, h6 = h5 * h, h7 = h6 * h;
  const Eigen::Matrix3d & rot = in.rotation;
  const Eigen::Matrix3d lever = rot * skew(in.specific_force);  // A = R [a]x
  const auto turned = [&rot](const Eigen::Vector3d & density) -> Eigen::Matrix3d {
    return rot * density.asDiagonal() * rot.transpose();
  };
  const auto levered = [&lever](const Eigen::Vector3d & density) -> Eigen::Matrix3d {
    return lever * density.asDiagonal() * lever.transpose();
  };
  // Pure continuous-to-discrete Van Loan noise integral of (gyr, acc, b_gyr, b_acc).
  // High-frequency footfall oscillations sampled at 200 Hz are bandlimited and telescope under
  // Euler-Maclaurin; modelling raw step differences as independent Brownian bridges overestimates
  // 0.1 s quadrature variance by ~40x at 100 Hz (~115-123x at 200 Hz) and destabilizes P_vel.
  qd.setZero();
  // The attitude and the gyro bias.
  qd.block<3, 3>(kRot, kRot).diagonal() = h * psd.gyr + h3 / 3.0 * psd.b_gyr;
  qd.block<3, 3>(kRot, kGyroBias).diagonal() = -0.5 * h2 * psd.b_gyr;
  qd.block<3, 3>(kGyroBias, kGyroBias).diagonal() = h * psd.b_gyr;
  // The velocity and the position against them, through the specific force the attitude error turns.
  qd.block<3, 3>(kVel, kRot) = -lever * (0.5 * h2 * psd.gyr + h4 / 8.0 * psd.b_gyr).asDiagonal();
  qd.block<3, 3>(kVel, kGyroBias) = lever * (h3 / 6.0 * psd.b_gyr).asDiagonal();
  qd.block<3, 3>(kPos, kRot) = -lever * (h3 / 6.0 * psd.gyr + h5 / 30.0 * psd.b_gyr).asDiagonal();
  qd.block<3, 3>(kPos, kGyroBias) = lever * (h4 / 24.0 * psd.b_gyr).asDiagonal();
  // The velocity and the position themselves.
  qd.block<3, 3>(kVel, kVel) =
    turned(h * psd.acc + h3 / 3.0 * psd.b_acc) + levered(h3 / 3.0 * psd.gyr + h5 / 20.0 * psd.b_gyr);
  qd.block<3, 3>(kPos, kVel) =
    turned(0.5 * h2 * psd.acc + h4 / 8.0 * psd.b_acc) + levered(h4 / 8.0 * psd.gyr + h6 / 72.0 * psd.b_gyr);
  qd.block<3, 3>(kPos, kPos) =
    turned(h3 / 3.0 * psd.acc + h5 / 20.0 * psd.b_acc) + levered(h5 / 20.0 * psd.gyr + h7 / 252.0 * psd.b_gyr);
  // The accelerometer bias.
  qd.block<3, 3>(kVel, kAccelBias) = -0.5 * h2 * rot * psd.b_acc.asDiagonal();
  qd.block<3, 3>(kPos, kAccelBias) = -h3 / 6.0 * rot * psd.b_acc.asDiagonal();
  qd.block<3, 3>(kAccelBias, kAccelBias).diagonal() = h * psd.b_acc;
  // The mirror of every cross block written above.
  qd.block<3, 3>(kRot, kVel) = qd.block<3, 3>(kVel, kRot).transpose();
  qd.block<3, 3>(kGyroBias, kVel) = qd.block<3, 3>(kVel, kGyroBias).transpose();
  qd.block<3, 3>(kGyroBias, kRot) = qd.block<3, 3>(kRot, kGyroBias).transpose();
  qd.block<3, 3>(kRot, kPos) = qd.block<3, 3>(kPos, kRot).transpose();
  qd.block<3, 3>(kGyroBias, kPos) = qd.block<3, 3>(kPos, kGyroBias).transpose();
  qd.block<3, 3>(kVel, kPos) = qd.block<3, 3>(kPos, kVel).transpose();
  qd.block<3, 3>(kAccelBias, kVel) = qd.block<3, 3>(kVel, kAccelBias).transpose();
  qd.block<3, 3>(kAccelBias, kPos) = qd.block<3, 3>(kPos, kAccelBias).transpose();
}

/// The step's transition and noise. h must be positive.
inline ExactImuStep23 computeExactImuDiscretization(const ImuStepInput & in, const ImuContinuousPsd & psd)
{
  ExactImuStep23 step;
  fillExactImuTransition23(in, step.phi);
  fillExactImuNoise23(in, psd, step.qd);
  return step;
}

}  // namespace fast_lio
