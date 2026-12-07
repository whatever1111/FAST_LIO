// scan_coherent_pose_noise.hpp — the pose error every point of one scan shares, and the lidar update that holds it.
//
// The clustered update (cluster_woodbury_solver.hpp) treats the plane clusters of a scan as independent: their
// errors average down with their number. Some errors do not, because every point of the scan carries them alike:
//
//   - the sensor's stated angular noise, a turn of the whole frame: alpha_bin^2 I;
//   - the gyro's white noise over the scan, which the deskew carries into every point by the time between the point
//     and the scan's end: on average a third of the attitude noise the scan's steps add, Q_theta,scan / 3;
//   - the head's time offset, which turns the deskew by the rate's change across the scan: sigma_tau^2 dw dw^T;
//   - the prior's vertical velocity and within-scan vertical oscillation, which the deskew carries in with opposite
//     signs into the two halves of a spinning head's sweep (they lie T_scan / pi apart in time): over the lever r_eff
//     of the scan's own roll/pitch geometry that is a tilt, (T_scan / (pi r_eff))^2 (P_vz + var_vz_vib), about the
//     body's horizontal axes only;
//   - within-scan non-steady / oscillatory attitude excursion delta_theta_tilde(t) = int_t^T (omega(u) - omega_bar) du
//     from high-frequency gait vibration or angular acceleration: its second moment (1/T) int delta_theta_tilde
//     delta_theta_tilde^T dt (rad^2) vanishes identically at rest and during steady-rate rotation, and bounds the
//     uncompensated scan-frame oscillatory attitude uncertainty from IMU anti-aliasing group delay and non-rigid
//     bracket compliance without inflating unbounded white process noise Q.
//
// Their sum is a covariance of the scan's pose, Sigma_scan = diag(0, Sigma_rot,scan) in the rows' order (position,
// then the attitude's right perturbation). The rows' total noise is then R + H Sigma_scan H^T, and by the matrix
// inversion lemma its normal equations are the clustered ones turned by one small inverse, W = (I + G0 Sigma)^-1:
//
//   G = W G0,   b = W b0,   G_s = W G0_s,
//
// exact whatever Sigma's rank, and symmetric (W G0 = G0 W^T). The filter and the export companion read the
// equations, so both take the scan's shared error from this one place.
//
// Pure C++ + Eigen. No ROS, no estimator types.

#pragma once

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <fast_lio_interfaces/fe_export_v2/cluster_plane_uncertainty.hpp>

namespace fast_lio
{

/// What a scan's IMU propagation leaves for its deskew: the attitude's step noise, rate moments, and within-scan
/// oscillatory attitude and vertical-velocity moments over the scan.
struct ScanDeskewSummary
{
  Eigen::Matrix3d rot_noise = Eigen::Matrix3d::Zero();             ///< rad^2, attitude step noise summed over the scan
  Eigen::Vector3d rate_integral = Eigen::Vector3d::Zero();         ///< rad, bias-removed rate integrated over the scan
  Eigen::Vector3d end_rate = Eigen::Vector3d::Zero();              ///< rad/s, bias-removed rate of the last step
  Eigen::Matrix3d angle_outer_integral = Eigen::Matrix3d::Zero();  ///< rad^2*s, int_0^T Theta(t) Theta(t)^T dt
  Eigen::Vector3d time_angle_integral = Eigen::Vector3d::Zero();   ///< rad*s^2, int_0^T t Theta(t) dt
  Eigen::Vector3d vel_integral = Eigen::Vector3d::Zero();          ///< m/s, int_0^T f(t) dt
  Eigen::Vector3d vel_sq_integral = Eigen::Vector3d::Zero();       ///< m^2/s, componentwise int_0^T V(t)^2 dt
  Eigen::Vector3d time_vel_integral = Eigen::Vector3d::Zero();     ///< m*s, int_0^T t V(t) dt
  double duration = 0.0;                                           ///< s

  void addStep(const Eigen::Matrix3d & step_rot_noise,
               const Eigen::Vector3d & rate,
               double h,
               const Eigen::Vector3d & specific_force = Eigen::Vector3d::Zero())
  {
    rot_noise += step_rot_noise;
    end_rate = rate;
    if (!(h > 0.0)) {
      return;
    }
    // Over [t0, t0 + h] with constant substep rate and specific force, Theta(t) and V(t) are linear in t, so
    // Simpson's rule evaluates the quadratic integrals of Theta Theta^T, t Theta, V^2 and t V exactly.
    const double t0 = duration;
    const double tm = t0 + 0.5 * h;
    const double t1 = t0 + h;
    const Eigen::Vector3d th0 = rate_integral;
    const Eigen::Vector3d thm = th0 + (0.5 * h) * rate;
    const Eigen::Vector3d th1 = th0 + h * rate;
    const double w = h / 6.0;
    angle_outer_integral.noalias() += w * (th0 * th0.transpose() + 4.0 * thm * thm.transpose() + th1 * th1.transpose());
    time_angle_integral.noalias() += w * (t0 * th0 + 4.0 * tm * thm + t1 * th1);

    const Eigen::Vector3d v0 = vel_integral;
    const Eigen::Vector3d vm = v0 + (0.5 * h) * specific_force;
    const Eigen::Vector3d v1 = v0 + h * specific_force;
    vel_sq_integral.array() += w * (v0.array().square() + 4.0 * vm.array().square() + v1.array().square());
    time_vel_integral.noalias() += w * (t0 * v0 + 4.0 * tm * vm + t1 * v1);

    rate_integral = th1;
    vel_integral = v1;
    duration = t1;
  }

  /// The rate at the scan's end less its mean over the scan; zero for a scan no step propagated.
  Eigen::Vector3d rateChange() const
  {
    if (!(duration > 0.0)) {
      return Eigen::Vector3d::Zero();
    }
    return end_rate - rate_integral / duration;
  }

  /// Exact second moment (1/T) int_0^T delta_theta_tilde(t) delta_theta_tilde(t)^T dt (rad^2) of the detrended
  /// oscillatory attitude excursion delta_theta_tilde(t) = Theta(t) - (t/T) Theta(T). Identically zero at rest and
  /// under any constant rotation rate; symmetric positive semidefinite.
  Eigen::Matrix3d oscillatoryRotCov() const
  {
    if (!(duration > 0.0)) {
      return Eigen::Matrix3d::Zero();
    }
    const double inv_t = 1.0 / duration;
    const double inv_t2 = inv_t * inv_t;
    const Eigen::Matrix3d cross = time_angle_integral * rate_integral.transpose();
    Eigen::Matrix3d cov = inv_t * angle_outer_integral - inv_t2 * (cross + cross.transpose()) +
                          (1.0 / 3.0) * rate_integral * rate_integral.transpose();
    cov = 0.5 * (cov + cov.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
    if (eig.info() != Eigen::Success) {
      return Eigen::Matrix3d::Zero();
    }
    const Eigen::Vector3d clamped = eig.eigenvalues().cwiseMax(0.0);
    return eig.eigenvectors() * clamped.asDiagonal() * eig.eigenvectors().transpose();
  }

  /// Exact componentwise second moment (1/T) int_0^T (V(t) - (t/T) V(T))^2 dt ((m/s)^2) of the detrended within-scan
  /// body-velocity oscillation in the IMU frame. Identically zero at rest and under any constant acceleration.
  Eigen::Vector3d oscillatoryVelVar() const
  {
    if (!(duration > 0.0)) {
      return Eigen::Vector3d::Zero();
    }
    const double inv_t = 1.0 / duration;
    const double inv_t2 = inv_t * inv_t;
    const Eigen::Vector3d var = inv_t * vel_sq_integral -
                                (2.0 * inv_t2) * vel_integral.cwiseProduct(time_vel_integral) +
                                (1.0 / 3.0) * vel_integral.cwiseProduct(vel_integral);
    return var.cwiseMax(0.0);
  }

  /// Exact second moment (1/T) int_0^T (V_z(t) - (t/T) V_z(T))^2 dt ((m/s)^2) of the detrended within-scan vertical
  /// velocity oscillation. Identically zero at rest and under any constant vertical acceleration; non-negative.
  double verticalVelocityVibrationVariance() const { return oscillatoryVelVar().z(); }
};

/// The tilt the deskew of a spinning head leaves of the prior's vertical velocity (body frame, variance in
/// (m/s)^2), over the scan's roll/pitch lever: rp_information is the weakest roll/pitch eigenvalue of the rows'
/// unweighted sum of A A^T (m^2), rows their number. No roll/pitch information: no rows a tilt moves, nothing.
inline double
deskewShearVariance(double scan_duration, double rp_information, int rows, double vertical_velocity_variance)
{
  const double lever_sq = rp_information / static_cast<double>(rows > 1 ? rows : 1);
  if (!(lever_sq > 0.0)) {
    return 0.0;
  }
  const double half_sweep = scan_duration / M_PI;
  return half_sweep * half_sweep / lever_sq * vertical_velocity_variance;
}

/// Sigma_rot,scan in the body frame: alpha_bin^2 I + Q_theta,scan / 3 + sigma_tau^2 dw dw^T + Sigma_rot,vib, and the
/// deskew shear on roll and pitch only (a vertical velocity error tilts the sweep; it does not turn it about the
/// vertical).
inline Eigen::Matrix3d computeScanCoherentRotCov(double alpha_bin,
                                                 const Eigen::Matrix3d & scan_rot_noise,
                                                 double sigma_tau,
                                                 const Eigen::Vector3d & rate_change,
                                                 double shear_variance,
                                                 const Eigen::Matrix3d & oscillatory_rot_cov = Eigen::Matrix3d::Zero())
{
  // A point's share of a random walk over the scan grows with its time to the scan's end; points spread evenly over
  // the scan carry the walk's variance over three on average.
  constexpr double kWalkShareDivisor = 3.0;
  Eigen::Matrix3d cov = scan_rot_noise / kWalkShareDivisor + oscillatory_rot_cov;
  cov.diagonal().array() += alpha_bin * alpha_bin;
  cov.noalias() += (sigma_tau * sigma_tau) * rate_change * rate_change.transpose();
  cov.diagonal() += Eigen::Vector3d(shear_variance, shear_variance, 0.0);
  return cov;
}

/// Turns the clustered normal equations to those of rows that also share the pose error sigma_scan (6x6, position
/// then attitude). With the lidar extrinsic in the equations the shared error is the pose's alone: its columns of
/// the extrinsic are zero.
template<int ActiveDim>
void applyScanCoherentWoodbury6x6(const Eigen::Matrix<double, 6, 6> & sigma_scan,
                                  lio_slam_core::SaturatedLidarNormalEquations<ActiveDim> & eq)
{
  using Matrix = Eigen::Matrix<double, ActiveDim, ActiveDim>;
  Matrix inflated = Matrix::Identity();
  inflated.template leftCols<6>().noalias() += eq.G.template leftCols<6>() * sigma_scan;
  const Eigen::PartialPivLU<Matrix> turn(inflated);
  const Matrix turned = turn.solve(eq.G);
  eq.G = 0.5 * (turned + turned.transpose());
  eq.b = turn.solve(eq.b);
  for (auto & block : eq.slot_G) {
    block = turn.solve(block);
  }
}

}  // namespace fast_lio
