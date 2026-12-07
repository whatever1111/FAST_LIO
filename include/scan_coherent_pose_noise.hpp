// scan_coherent_pose_noise.hpp — the pose error every point of one scan shares, and the lidar update that holds it.
//
// The clustered update (cluster_woodbury_solver.hpp) treats the plane clusters of a scan as independent: their
// errors average down with their number. Some errors do not, because every point of the scan carries them alike:
//
//   - the sensor's stated angular noise, a turn of the whole frame: alpha_bin^2 I (the rows' own variances leave
//     it out, so it is counted once);
//   - the gyro's white noise over the scan, which the deskew carries into every point by the time between the point
//     and the scan's end: on average a third of the attitude noise the scan's steps add, Q_theta,scan / 3;
//   - the head's time offset, which turns the deskew of a point at t by (w(T) - w(t)) d_tau: over the scan's points
//     sigma_tau^2 (1/T) int (w(T) - w(t)) (w(T) - w(t))^T dt, the rate's change and its oscillation within the scan;
//   - the body's velocity along the vertical, the prior's error and its oscillation within the scan, which the deskew
//     carries in with opposite signs into the two halves of a spinning head's sweep (they lie T_scan / pi apart in
//     time): over the roll/pitch lever of the scan's rows that is a tilt about the horizontal axes;
//   - with the lidar extrinsic held fixed, its calibration error (the ledger's): fixed in the body, it moves the map
//     the scan is matched to only where the scan sees new ground, the share 1 - rho^2 of a first-order Gauss-Markov
//     process over the scan's path and turn.
//
// Their sum is a covariance of the scan's pose, Sigma_scan in the rows' order (position, then the attitude's right
// perturbation). The rows' total noise is then R + H Sigma_scan H^T, and by the matrix inversion lemma its normal
// equations are the clustered ones turned by one small inverse, W = (I + G0 Sigma)^-1:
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
#include <Eigen/Geometry>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <fast_lio_interfaces/fe_export_v2/cluster_plane_uncertainty.hpp>

namespace fast_lio
{

/// A symmetric matrix's positive semi-definite part: rounding leaves a difference of second moments slightly
/// indefinite.
inline Eigen::Matrix3d positivePart(const Eigen::Matrix3d & m)
{
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(0.5 * (m + m.transpose()));
  if (eig.info() != Eigen::Success) {
    return Eigen::Matrix3d::Zero();
  }
  return eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.0).asDiagonal() * eig.eigenvectors().transpose();
}

/// What a scan's IMU propagation leaves for its deskew: the attitude's step noise, the rate's moments, and the
/// velocity the specific force integrates to, in the body frame of the scan's start.
struct ScanDeskewSummary
{
  Eigen::Matrix3d rot_noise = Eigen::Matrix3d::Zero();            ///< rad^2, attitude step noise summed over the scan
  Eigen::Vector3d rate_integral = Eigen::Vector3d::Zero();        ///< rad, bias-removed rate integrated over the scan
  Eigen::Vector3d end_rate = Eigen::Vector3d::Zero();             ///< rad/s, bias-removed rate of the last step
  Eigen::Matrix3d rate_outer_integral = Eigen::Matrix3d::Zero();  ///< rad^2/s, int_0^T w w^T dt
  Eigen::Matrix3d start_from_now = Eigen::Matrix3d::Identity();   ///< the body now into the body at the start
  Eigen::Vector3d vel_integral = Eigen::Vector3d::Zero();         ///< m/s, V(T), V(t) = int_0^t R_{b0<-b} f dt
  Eigen::Matrix3d vel_outer_integral = Eigen::Matrix3d::Zero();   ///< m^2/s, int_0^T V(t) V(t)^T dt
  Eigen::Vector3d time_vel_integral = Eigen::Vector3d::Zero();    ///< m*s, int_0^T t V(t) dt
  double duration = 0.0;                                          ///< s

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
    // The force of the step in the start frame at its midpoint rotation, as the window integrates it
    // (imu_specific_force_window.hpp). Over the step V(t) is linear in t, so Simpson's rule is exact for the
    // quadratic integrals of V V^T and t V.
    const Eigen::Vector3d half_turn = 0.5 * h * rate;
    const double half_angle = half_turn.norm();
    Eigen::Matrix3d half = Eigen::Matrix3d::Identity();
    if (half_angle > 0.0) {
      half = Eigen::AngleAxisd(half_angle, half_turn / half_angle).toRotationMatrix();
    }
    const Eigen::Matrix3d start_from_mid = start_from_now * half;
    const Eigen::Vector3d force = start_from_mid * specific_force;
    const double t0 = duration;
    const double tm = t0 + 0.5 * h;
    const double t1 = t0 + h;
    const Eigen::Vector3d v0 = vel_integral;
    const Eigen::Vector3d vm = v0 + (0.5 * h) * force;
    const Eigen::Vector3d v1 = v0 + h * force;
    const double w = h / 6.0;
    vel_outer_integral.noalias() += w * (v0 * v0.transpose() + 4.0 * vm * vm.transpose() + v1 * v1.transpose());
    time_vel_integral.noalias() += w * (t0 * v0 + 4.0 * tm * vm + t1 * v1);
    rate_outer_integral.noalias() += h * rate * rate.transpose();
    start_from_now = start_from_mid * half;
    rate_integral += h * rate;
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

  /// (m/s)^2, the body's velocity oscillation within the scan, in the body frame at its end: the velocity the
  /// specific force integrates to in one frame, less its straight line from the start to the end, in second moment
  /// over the scan, (1/T) int (V(t) - (t/T) V(T)) (...)^T dt. Zero at rest, under a constant acceleration and while
  /// the body only turns in place (the specific force is then gravity's, constant in the start frame).
  Eigen::Matrix3d oscillatoryVelCov() const
  {
    if (!(duration > 0.0)) {
      return Eigen::Matrix3d::Zero();
    }
    const double inv_t = 1.0 / duration;
    const Eigen::Matrix3d cross = time_vel_integral * vel_integral.transpose();
    const Eigen::Matrix3d moment = inv_t * vel_outer_integral - (inv_t * inv_t) * (cross + cross.transpose()) +
                                   (1.0 / 3.0) * vel_integral * vel_integral.transpose();
    return start_from_now.transpose() * positivePart(moment) * start_from_now;
  }

  /// rad^2, what the head's time offset of sigma sigma_tau turns the deskew by, over the scan's points:
  /// sigma_tau^2 (1/T) int (w(T) - w(t)) (w(T) - w(t))^T dt.
  Eigen::Matrix3d timeOffsetRotCov(double sigma_tau) const
  {
    if (!(duration > 0.0)) {
      return Eigen::Matrix3d::Zero();
    }
    const Eigen::Vector3d mean = rate_integral / duration;
    const Eigen::Matrix3d moment = end_rate * end_rate.transpose() - end_rate * mean.transpose() -
                                   mean * end_rate.transpose() + rate_outer_integral / duration;
    return (sigma_tau * sigma_tau) * positivePart(moment);
  }
};

/// The roll/pitch lever of the scan's rows, squared (m^2): the weakest roll/pitch eigenvalue of the rows' unweighted
/// sum of A A^T over their number.
inline double rollPitchLeverSquared(double rp_information, int rows)
{
  return std::max(rp_information, 0.0) / static_cast<double>(std::max(rows, 1));
}

/// 1 / m^2: how a vertical parting of the rows turns the scan about the horizontal, over a lever seen through the
/// range noise: the minimum-variance fit l^2 / (l^2 + sigma_r^2)^2. It is 1 / l^2 for a lever long against the range
/// noise, at most 1 / (4 sigma_r^2), and vanishes with the lever.
inline double tiltPerVerticalParting(double lever_sq, double sigma_r)
{
  const double seen = lever_sq + sigma_r * sigma_r;
  return lever_sq > 0.0 ? lever_sq / (seen * seen) : 0.0;
}

/// rad^2, the tilt the deskew of a spinning head leaves of the body's velocity along the vertical `up` (body frame,
/// variance vertical_velocity_var in (m/s)^2): the halves of the sweep part by (T / pi) dv, about the axes across up.
inline Eigen::Matrix3d computeDeskewShearCov(double scan_duration,
                                             double rp_information,
                                             int rows,
                                             const Eigen::Vector3d & up,
                                             double vertical_velocity_var,
                                             double sigma_r)
{
  const double half_sweep = scan_duration / M_PI;
  const double tilt = tiltPerVerticalParting(rollPitchLeverSquared(rp_information, rows), sigma_r);
  return (tilt * half_sweep * half_sweep * std::max(vertical_velocity_var, 0.0)) *
         (Eigen::Matrix3d::Identity() - up * up.transpose());
}

/// The fixed lidar calibration's error as a scan meets it anew, position then attitude: a calibration error of
/// sigma_t per axis of translation and sigma_theta per axis of rotation moves the scan by sigma_t and turns it by
/// sigma_theta, and over the roll/pitch lever the translation tilts it too. The map the scan is matched to carries
/// the same error where the scan sees what earlier scans saw: a scan that moved by speed * T over a footprint of
/// radius sqrt(l^2 + sigma_r^2) and turned by |turn| sees the share 1 - rho^2 of it independent of the last scan,
/// rho = exp(-speed T / sqrt(l^2 + sigma_r^2) - |turn|) (a first-order Gauss-Markov process along the path; Gelb,
/// Applied Optimal Estimation, 4.5). At rest the share is zero.
inline Eigen::Matrix<double, 6, 6> computeCalibrationAdvectionPoseCov(double sigma_t,
                                                                      double sigma_theta,
                                                                      double speed,
                                                                      double scan_duration,
                                                                      const Eigen::Vector3d & turn,
                                                                      double rp_information,
                                                                      int rows,
                                                                      const Eigen::Vector3d & up,
                                                                      double sigma_r)
{
  Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
  const double lever_sq = rollPitchLeverSquared(rp_information, rows);
  const double footprint = std::sqrt(lever_sq + sigma_r * sigma_r);
  if (!(footprint > 0.0)) {
    return cov;
  }
  const double rho = std::exp(-speed * scan_duration / footprint - turn.norm());
  const double fresh = 1.0 - rho * rho;
  const Eigen::Matrix3d across = Eigen::Matrix3d::Identity() - up * up.transpose();
  cov.topLeftCorner<3, 3>().diagonal().setConstant(fresh * sigma_t * sigma_t);
  cov.bottomRightCorner<3, 3>() = (fresh * tiltPerVerticalParting(lever_sq, sigma_r) * sigma_t * sigma_t) * across;
  cov.bottomRightCorner<3, 3>().diagonal().array() += fresh * sigma_theta * sigma_theta;
  return cov;
}

/// Sigma_rot,scan in the body frame: alpha_bin^2 I + Q_theta,scan / 3, the time offset's turn and the deskew shear.
inline Eigen::Matrix3d computeScanCoherentRotCov(double alpha_bin,
                                                 const Eigen::Matrix3d & scan_rot_noise,
                                                 const Eigen::Matrix3d & time_offset_cov,
                                                 const Eigen::Matrix3d & shear_cov)
{
  // A point's share of a random walk over the scan grows with its time to the scan's end; points spread evenly over
  // the scan carry the walk's variance over three on average.
  constexpr double kWalkShareDivisor = 3.0;
  Eigen::Matrix3d cov = scan_rot_noise / kWalkShareDivisor + time_offset_cov + shear_cov;
  cov.diagonal().array() += alpha_bin * alpha_bin;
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
