// scan_coherent_pose_noise.hpp — the pose error every point of one scan shares, and the lidar update that holds it.
//
// The clustered update (cluster_woodbury_solver.hpp) treats the plane clusters of a scan as independent: their
// errors average down with their number. Some errors do not, because every point of the scan carries them alike:
//
//   - the sensor's stated angular noise, a turn of the whole frame about the lidar's optical centre: psi = R_IL
//     dtheta_L of variance alpha_bin^2 I moves a point by -[R_IL p_L]x psi, which is the pose error J psi with
//     J = [R [t_IL]x; I] (lidarOriginAnglePoseCov); the rows' own variances leave it out, so it is counted once, and
//     a ray along its plane's normal carries none of it whatever the lever arm t_IL;
//   - the gyro's white noise between a point and the end of the scan. rotWalkCov() is the analytic uniform-time
//     case. The live solver integrates the signed score of its actual timed rows, including acceleration;
//   - residual oscillation within the scan. The live solver carries the propagated velocity itself in the signed
//     point-to-plane Jacobian. Its covariance and all its live-state cross terms then enter the same Joseph step.
//
// The fixed lidar calibration is not among them: an error fixed in the body is the same in every scan and in the
// map those scans wrote, and the update takes it as one latent parameter of both (cluster_woodbury_solver.hpp,
// considerCalibration()), the head's time offset included.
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
#include <array>
#include <cmath>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/cluster_plane_uncertainty.hpp>
#include <limits>

#include "export_imu_substep.hpp"
#include "imu_exact_discretization.hpp"

namespace fast_lio
{

// The IMU step has no extrinsic driving noise or coupling from the extrinsics.
// The 17 physical export coordinates contain every nonzero entry of Q_scan.
inline ExactImuStep23::Matrix scanProcessNoise(const fe::ScanImuCompound & scan,
                                               const ExactImuStep23::Matrix * rewritten_marginal = nullptr,
                                               std::int64_t first = std::numeric_limits<std::int64_t>::min(),
                                               std::int64_t last = std::numeric_limits<std::int64_t>::max())
{
  // An unrecorded rewrite inside this scan destroys the source decomposition.
  // Its credible marginal bounds the projection on the shared raw noise.
  if (rewritten_marginal)
    return *rewritten_marginal;
  fe::LiveStateMatrix accumulated = fe::LiveStateMatrix::Zero(fe::kLiveUpdateDim, fe::kLiveUpdateDim);
  auto start = scan.tStartNs;
  for (const auto & step : scan.substeps) {
    const auto end = start + step.dtNs;
    const fe::LiveStateMatrix carried = step.phiStep * accumulated * step.phiStep.transpose();
    accumulated = 0.5 * (carried + carried.transpose());
    if (end > first && start < last)
      accumulated += step.qStep;
    start = end;
  }
  ExactImuStep23::Matrix out = ExactImuStep23::Matrix::Zero();
  for (std::size_t i = 0; i < kExportLiveFromFilter.size(); ++i)
    for (std::size_t j = 0; j < kExportLiveFromFilter.size(); ++j)
      out(kExportLiveFromFilter[i], kExportLiveFromFilter[j]) = accumulated(i, j);
  return out;
}

// A retained raw endpoint first drives the interval that ends at its stamp.
// A bracketed tail keeps the last acquired sample and its queued successor;
// a held tail can keep both members of the last acquired pair.
struct ScanImuBoundary
{
  using Stamp = std::int64_t;
  static constexpr Stamp none = std::numeric_limits<Stamp>::min();
  std::array<Stamp, 3> latest{none, none, none};
  Stamp previous_end = none, previous_raw = none, first_new = none;
  void reset() noexcept
  {
    latest = {none, none, none};
    previous_end = none;
    previous_raw = none;
    first_new = none;
  }
  void seed(Stamp end_ns, Stamp last_raw_ns) noexcept
  {
    latest = {none, none, last_raw_ns};
    previous_end = end_ns;
    previous_raw = last_raw_ns;
    first_new = none;
  }
  void observe(Stamp stamp)
  {
    if (stamp <= latest[2])
      return;
    if (first_new == none && stamp > previous_raw)
      first_new = stamp;
    latest = {latest[1], latest[2], stamp};
  }
  struct Support
  {
    Stamp head_end, tail_start;
    bool fresh_tail, continuous;
  };
  Support finish(Stamp scan_begin, Stamp scan_end, Stamp newest)
  {
    const bool bracket = newest > scan_end && latest[2] < scan_end;
    const Stamp oldest = latest[bracket ? 2 : 1], tail = latest[bracket ? 1 : 0];
    const Support out{first_new == none ? scan_end : first_new,
                      tail,
                      oldest > previous_raw && tail >= scan_begin,
                      previous_end == scan_begin};
    previous_end = scan_end;
    previous_raw = std::max(newest, latest[2]);
    first_new = none;
    return out;
  }
};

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

/// What a scan's IMU propagation leaves for its deskew: the rotation it turned through, the rate at its end, the gyro
/// walk the deskew carries in the body frame of its end, and the velocity the specific force integrates to in the
/// body frame of its start.
struct ScanDeskewSummary
{
  Eigen::Matrix3d start_from_now = Eigen::Matrix3d::Identity();  ///< D(t): the body now into the body at the start
  Eigen::Vector3d end_rate = Eigen::Vector3d::Zero();            ///< rad/s, the last step's rate, end frame
  Eigen::Matrix3d walk_moment = Eigen::Matrix3d::Zero();         ///< rad^2 s^2, int_0^T u^2 S Q_g S^T du, end frame
  Eigen::Vector3d vel_integral = Eigen::Vector3d::Zero();        ///< m/s, V(T), V(t) = int_0^t R_{b0<-b} f dt
  Eigen::Matrix3d vel_outer_integral = Eigen::Matrix3d::Zero();  ///< m^2/s, int_0^T V(t) V(t)^T dt
  Eigen::Vector3d time_vel_integral = Eigen::Vector3d::Zero();   ///< m*s, int_0^T t V(t) dt
  double duration = 0.0;                                         ///< s

  /// A step of length h at the bias-removed rate `rate` and specific force `specific_force`, both in the body frame,
  /// gyro_psd the gyro's white-noise density (rad^2/s per axis).
  void addStep(const Eigen::Vector3d & gyro_psd,
               const Eigen::Vector3d & rate,
               double h,
               const Eigen::Vector3d & specific_force = Eigen::Vector3d::Zero())
  {
    end_rate = rate;
    if (!(h > 0.0)) {
      return;
    }
    // The force of the step in the start frame at its midpoint rotation, as the window integrates it
    // (imu_specific_force_window.hpp).
    const imu_step_detail::Turn half(0.5 * h * rate);
    addMotion(gyro_psd, rate, h, start_from_now * half.expPos() * specific_force);
  }

  /// A step across an IMU gap: the body keeps its world velocity, so the force it reads is gravity's reaction,
  /// -R^T g, the same vector in the start frame at every instant of the gap. gravity_body is R^T g at the step's
  /// start.
  void addGapStep(const Eigen::Vector3d & gyro_psd,
                  const Eigen::Vector3d & rate,
                  double h,
                  const Eigen::Vector3d & gravity_body)
  {
    end_rate = rate;
    if (!(h > 0.0)) {
      return;
    }
    addMotion(gyro_psd, rate, h, -(start_from_now * gravity_body));
  }

  /// rad^2, the gyro walk the deskew carries into the scan's points on average, in the end frame: the rotation
  /// error of a point at t is int_t^T S(u) n_g(u) du, whose mean over the points is int_0^T (u/T) S(u) n_g(u) du.
  Eigen::Matrix3d rotWalkCov() const
  {
    if (!(duration > 0.0)) {
      return Eigen::Matrix3d::Zero();
    }
    return walk_moment / (duration * duration);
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

private:
  // One step of length h at `rate`, with the force `force_start` in the start frame held over it. Over the step V(t)
  // is linear in t, so Simpson's rule is exact for the quadratic integrals of V V^T and t V; the walk's integrand is
  // smooth over a step, and the four-point Gauss-Legendre rule takes it as the filter's step noise does.
  void addMotion(const Eigen::Vector3d & gyro_psd,
                 const Eigen::Vector3d & rate,
                 double h,
                 const Eigen::Vector3d & force_start)
  {
    const double t0 = duration;
    const double tm = t0 + 0.5 * h;
    const double t1 = t0 + h;
    const Eigen::Vector3d v0 = vel_integral;
    const Eigen::Vector3d vm = v0 + (0.5 * h) * force_start;
    const Eigen::Vector3d v1 = v0 + h * force_start;
    const double w = h / 6.0;
    vel_outer_integral.noalias() += w * (v0 * v0.transpose() + 4.0 * vm * vm.transpose() + v1 * v1.transpose());
    time_vel_integral.noalias() += w * (t0 * v0 + 4.0 * tm * vm + t1 * v1);
    const imu_step_detail::Turn turn(h * rate);
    const Eigen::Matrix3d back = turn.expNeg();
    walk_moment = (back * walk_moment * back.transpose()).eval();
    for (const auto & rule : imu_step_detail::gaussLegendre4()) {
      const double tau = 0.5 * h * (1.0 + rule[0]);
      const double weight = 0.5 * h * rule[1];
      const double u = t0 + tau;
      const Eigen::Matrix3d to_end = imu_step_detail::Turn((h - tau) * rate).expNeg();
      walk_moment.noalias() += (weight * u * u) * (to_end * gyro_psd.asDiagonal() * to_end.transpose());
    }
    walk_moment = (0.5 * (walk_moment + walk_moment.transpose())).eval();
    start_from_now = (start_from_now * turn.expPos()).eval();
    vel_integral = v1;
    duration = t1;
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

/// The sensor's angular noise about the lidar's optical centre as a pose error, position then the body-frame
/// attitude: alpha_bin^2 J J^T with J = [R [t_IL]x; I], R the body's attitude and t_IL the lidar's position in the
/// body frame. A row h = [n_W; (R_IL p_L + t_IL) x n_I] reads h^T J = ((R_IL p_L) x n_I)^T, the turn of the ray
/// about the lidar alone.
inline Eigen::Matrix<double, 6, 6>
lidarOriginAnglePoseCov(const Eigen::Matrix3d & rotation, const Eigen::Vector3d & lidar_position_imu, double alpha_bin)
{
  if (!(alpha_bin > 0.0) || !std::isfinite(alpha_bin)) {
    return Eigen::Matrix<double, 6, 6>::Zero();
  }
  Eigen::Matrix<double, 6, 3> jacobian;
  jacobian.topRows<3>().noalias() = rotation * imu_step_detail::skew(lidar_position_imu);
  jacobian.bottomRows<3>().setIdentity();
  return (alpha_bin * alpha_bin) * (jacobian * jacobian.transpose());
}

/// Sigma_scan in the rows' order: the sensor's angular noise about the lidar (lidarOriginAnglePoseCov()), and on the
/// attitude the gyro walk the deskew carries and the deskew shear.
inline Eigen::Matrix<double, 6, 6> computeScanSharedPoseCov(const Eigen::Matrix3d & rotation,
                                                            const Eigen::Vector3d & lidar_position_imu,
                                                            double alpha_bin,
                                                            const Eigen::Matrix3d & rot_walk_cov,
                                                            const Eigen::Matrix3d & shear_cov)
{
  Eigen::Matrix<double, 6, 6> cov = lidarOriginAnglePoseCov(rotation, lidar_position_imu, alpha_bin);
  cov.bottomRightCorner<3, 3>() += rot_walk_cov + shear_cov;
  return 0.5 * (cov + cov.transpose());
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
