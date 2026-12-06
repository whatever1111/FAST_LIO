// scan_coherent_pose_noise.hpp — the pose error every point of one scan shares, and the lidar update that holds it.
//
// The clustered update (cluster_woodbury_solver.hpp) treats the plane clusters of a scan as independent: their
// errors average down with their number. Some errors do not, because every point of the scan carries them alike:
//
//   - the sensor's stated angular noise, a turn of the whole frame: alpha_bin^2 I;
//   - the gyro's white noise over the scan, which the deskew carries into every point by the time between the point
//     and the scan's end: on average a third of the attitude noise the scan's steps add, Q_theta,scan / 3;
//   - the head's time offset, which turns the deskew by the rate's change across the scan: sigma_tau^2 dw dw^T;
//   - the prior's vertical velocity, which the deskew carries in with opposite signs into the two halves of a
//     spinning head's sweep (they lie T_scan / pi apart in time): over the lever r_eff of the scan's own roll/pitch
//     geometry that is a tilt, (T_scan / (pi r_eff))^2 P_vz, about the body's horizontal axes only.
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
#include <Eigen/LU>

#include <cmath>
#include <fast_lio_interfaces/fe_export_v2/cluster_plane_uncertainty.hpp>

namespace fast_lio
{

/// What a scan's IMU propagation leaves for its deskew: the attitude's step noise and the rate, over the scan.
struct ScanDeskewSummary
{
  Eigen::Matrix3d rot_noise = Eigen::Matrix3d::Zero();      ///< rad^2, the attitude's step noise summed over the scan
  Eigen::Vector3d rate_integral = Eigen::Vector3d::Zero();  ///< rad, the bias-removed rate integrated over it
  Eigen::Vector3d end_rate = Eigen::Vector3d::Zero();       ///< rad/s, the bias-removed rate of its last step
  double duration = 0.0;                                    ///< s

  void addStep(const Eigen::Matrix3d & step_rot_noise, const Eigen::Vector3d & rate, double h)
  {
    rot_noise += step_rot_noise;
    rate_integral += h * rate;
    end_rate = rate;
    duration += h;
  }

  /// The rate at the scan's end less its mean over the scan; zero for a scan no step propagated.
  Eigen::Vector3d rateChange() const
  {
    if (!(duration > 0.0)) {
      return Eigen::Vector3d::Zero();
    }
    return end_rate - rate_integral / duration;
  }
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

/// Sigma_rot,scan in the body frame: alpha_bin^2 I + Q_theta,scan / 3 + sigma_tau^2 dw dw^T, and the deskew shear
/// on roll and pitch only (a vertical velocity error tilts the sweep; it does not turn it about the vertical).
inline Eigen::Matrix3d computeScanCoherentRotCov(double alpha_bin,
                                                 const Eigen::Matrix3d & scan_rot_noise,
                                                 double sigma_tau,
                                                 const Eigen::Vector3d & rate_change,
                                                 double shear_variance)
{
  // A point's share of a random walk over the scan grows with its time to the scan's end; points spread evenly over
  // the scan carry the walk's variance over three on average.
  constexpr double kWalkShareDivisor = 3.0;
  Eigen::Matrix3d cov = scan_rot_noise / kWalkShareDivisor;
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
