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
// the measurement (specificForceDirectionModel), across itself: two rows in the plane the direction does not span
// (tangentBasisOfUnit).
//
// The window's error is z = (phi, eta), the turn of its rotation (D_true = D Exp(phi)) and the error of its force
// integral (measured less true), stated against the filter's biases at the window's end: a gyro bias error held over
// the window moves z by S delta_b_g, S the window's gyro bias map, which the closure's rows take on the filter's gyro
// bias, and the walk of both biases before the end is noise of z (computeExactWindowStep). The window integrates
// with the gyro bias the filter held at each step; the closure takes the difference to the end bias off its residual.
//
// The white part of z is the raw samples' own reading errors. A step's input is the mean of two samples, so a sample
// two steps read (the head of one, the tail of the last) enters both, and a pair a scan's end splits enters the steps
// on either side of it: z carries each sample's error by its identity (its stamp), the weights it actually got
// (accumulateSubstep()), with the covariance the sample itself states or the sensor's nominal one
// (imuReadingCovariance()); never a density over the time to the next sample, which a dropped sample would stretch.
// Over T of dense samples at the nominal period that is the density's q T less half a period's worth; of samples
// 50 ms apart that the nominal period's variance belongs to, ten times as much.
//
// z is driven by the IMU noise the filter's prediction took too, so the closure's noise is correlated with the
// filter's error in a way the filter does not hold. The window keeps instead the part G of the filter's covariance
// that comes from the IMU noise since the last window ended (dependentCovariance()): the steps add their noise to it,
// updates move it as they move the error. The closure's update is then the split covariance intersection's (Julier
// and Uhlmann, esekf update_split): with half weights it takes the prior P + G and the noise R_own + 2 R_shared, R_own
// the edges' own noise, independent of everything the filter took, and R_shared a bound on the noise of the part
// shared with the filter. Whatever the correlation, the covariance it claims is no smaller than the error's
// (Cov(a - b) <= 2 Cov(a) + 2 Cov(b)); a second update of the same window takes the bound G+ = 2 T G T^T +
// 2 K R_shared K^T (onDependentUpdate()). G starts again when a window that measured ends, so the next window must
// read none of the samples the last one read: a window reads only samples stamped after the last one's latest
// (sampleWatermark()), and one at rest starts past the steps that read earlier ones. The edges' own wheel samples are
// the window's alone: the caller keeps the wheel update off a scan whose fit is an edge. The leg edge's errors that
// stay the same over a window, the lever arm's, the mounting rotation's and a common bias of the legs' velocity, are
// not the window's own noise: every window and every wheel update that reads the same legs reads the same errors.
// The closing measurement holds them as persistent_structure w, w the nine of them at unit covariance, for the update
// to carry as a state it considers (esekf: the persistent sensitivity J); on a straight stretch they cancel.
//
// G follows the filter's updates by their transitions alone, so it holds the IMU noise as it stays in the live
// state. A lidar update over the map's keyframes also moves the live error by the keyframes' own pose errors
// (cluster_woodbury_solver.hpp); a keyframe written while the window ran carries part of the window's IMU noise in
// its pose, and what of it the update brings back into the live state is outside G and outside the closure's bound.
// By contrast, the six time-invariant rigid wheel extrinsic errors (lever arm and mounting rotation, columns 7..12 of
// the 13-column Schmidt-Consider parameter vector) are tracked in both live sensitivity J_L and cloned keyframe
// sensitivities J_B, so self-map anchor return closes their correlation exactly; the remaining 3D gait bias uses a
// 5 s rolling envelope G_xi that decorrelates before the 10 s spatial-keyframe revisit age gate.
//
// Two windows in a row share no edge: with an edge window, the next one starts once the samples of the last edge
// are behind it (edge_gap_s), and an edge that cannot be measured leaves the window running to the next one, up to
// the span past which its start is worth less than a fresh window (staleStartDominated()).
//
// Pure C++ + Eigen. No ROS, no estimator types. No heap memory. Not synchronized: the scan thread owns it.

#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "frontend_gravity.hpp"
#include "imu_exact_discretization.hpp"

namespace fast_lio
{

/// The covariance of one raw IMU reading's own error, in the units of `fallback`. A sensor_msgs/Imu covariance (3x3,
/// row major, in the message's units; scale_sq takes them into the caller's) states it where it is a symmetric
/// positive semidefinite matrix, off-diagonal terms and all; a first entry of -1, zeros or anything else say it is not
/// known, and the nominal one stands (nominalReadingCovariance()). Where a stationary initialisation measured the
/// sensor's actual reading scatter (`measured_init_var`, in `fallback`'s units), each axis diagonal is floored by it.
template<typename Array = std::array<double, 9>>
Eigen::Matrix3d imuReadingCovariance(const Array & declared,
                                     Eigen::Matrix3d fallback,
                                     double scale_sq = 1.0,
                                     const Eigen::Vector3d & measured_init_var = Eigen::Vector3d::Zero())
{
  if (measured_init_var.allFinite()) {
    fallback.diagonal() = fallback.diagonal().cwiseMax(measured_init_var);
  }
  const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> c(declared.data());
  if (!(c(0, 0) >= 0.0) || !c.allFinite() || c.isZero(0.0) || !c.isApprox(c.transpose()) || !std::isfinite(scale_sq) ||
      !(scale_sq > 0.0)) {
    return fallback;
  }
  const Eigen::Matrix3d symmetric = 0.5 * (c + c.transpose());
  const Eigen::LDLT<Eigen::Matrix3d> ldlt(symmetric);
  if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
    return fallback;
  }
  Eigen::Matrix3d result = scale_sq * symmetric;
  if (measured_init_var.allFinite()) {
    result.diagonal() = result.diagonal().cwiseMax(measured_init_var);
  }
  return result;
}

/// The covariance of one reading of an IMU of white-noise density psd that samples every `period` seconds by its
/// configuration, psd / period per axis, or what a measurement of its samples' scatter found (`measured`), whichever
/// is larger. The period is the sensor's: a dropped sample leaves the next one no noisier.
inline Eigen::Matrix3d nominalReadingCovariance(const Eigen::Vector3d & psd,
                                                double period,
                                                const Eigen::Vector3d & measured = Eigen::Vector3d::Zero())
{
  return (psd / period).cwiseMax(measured).asDiagonal();
}

/// The largest eigenvalue of a covariance: the variance along the direction it knows least.
inline double largestVariance(const Eigen::Matrix3d & covariance)
{
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance, Eigen::EigenvaluesOnly);
  return eigen.eigenvalues().maxCoeff();
}

/// A raw IMU sample a step reads: its stamp, by which the window tells one sample from another, and the covariances
/// of its own reading error, the gyro's (rad/s)^2 and the specific force's (m/s^2)^2 in the filter's units.
struct ImuSampleNoise
{
  std::int64_t stamp_ns = 0;
  Eigen::Matrix3d gyro_cov = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d force_cov = Eigen::Matrix3d::Zero();
};

/// The two samples whose mean a step's input is (the trapezoid), head no later than tail.
struct ImuSamplePair
{
  ImuSampleNoise head;
  ImuSampleNoise tail;
};

/// An orthonormal basis of the plane across a unit vector u, continuous everywhere but at the sign change of u.z
/// (Duff et al., Building an Orthonormal Basis, Revisited, JCGT 2017): basis^T u = 0, basis^T basis = I.
inline Eigen::Matrix<double, 3, 2> tangentBasisOfUnit(const Eigen::Vector3d & u)
{
  const double s = std::copysign(1.0, u.z());
  const double a = -1.0 / (s + u.z());
  const double b = u.x() * u.y() * a;
  Eigen::Matrix<double, 3, 2> basis;
  basis.col(0) = Eigen::Vector3d(1.0 + s * u.x() * u.x() * a, s * b, -s * u.x());
  basis.col(1) = Eigen::Vector3d(b, s + u.y() * u.y() * a, -u.y());
  return basis;
}

/// A bound on the covariance of a sum of two noises whose correlation is not known: Cov(a + b) <= (1 + k) Cov(a) +
/// (1 + 1 / k) Cov(b) for every k > 0, here k = sqrt(tr Cov(b) / tr Cov(a)), the one whose bound has the least trace.
/// Either one zero: the other, exactly.
template<int Rows>
Eigen::Matrix<double, Rows, Rows> correlatedSumBound(const Eigen::Matrix<double, Rows, Rows> & a,
                                                     const Eigen::Matrix<double, Rows, Rows> & b)
{
  const double trace_a = a.trace();
  const double trace_b = b.trace();
  if (!(trace_a > 0.0)) {
    return b;
  }
  if (!(trace_b > 0.0)) {
    return a;
  }
  const double k = std::sqrt(trace_b / trace_a);
  return (1.0 + k) * a + (1.0 + 1.0 / k) * b;
}

/// The IMU point's velocity in the body frame at a window edge, and its error.
///
/// The error of a leg edge (has_leg_kinematics) is e = n - [r]x (eps + db_g) + s: n its own, independent of every
/// update the filter took (the edge's wheel samples are the window's alone), eps the gyro endpoint's error (whose
/// samples the filter's prediction took too), db_g the error of the gyro bias its rate was taken with (gyro_bias) and
/// s = structure() (dr, dth, xi) the part that stays over a window. covariance is Cov(n). Any other edge's error is
/// its own, of covariance `covariance`.
struct SpecificForceEdge
{
  SpecificForceEdge() = default;
  SpecificForceEdge(const Eigen::Vector3d & v, double variance, bool ok)
      : velocity(v), covariance(variance * Eigen::Matrix3d::Identity()), valid(ok)
  {}
  SpecificForceEdge(const Eigen::Vector3d & v, const Eigen::Matrix3d & cov, bool ok)
      : velocity(v), covariance(cov), valid(ok)
  {}

  /// (m/s)^2, the variance of the edge's own error along the direction it knows least.
  double maxVariance() const
  {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance, Eigen::EigenvaluesOnly);
    return eigen.eigenvalues().maxCoeff();
  }

  /// s = structure() w for the unit-covariance w = (dr / lever_sigma, dth / mount_sigma, xi): the lever arm's error
  /// turns with the rate, the mounting rotation's turns the legs' forward velocity, and B xi is a bias of the legs'
  /// velocity common to the window. Zero for an edge without the legs.
  Eigen::Matrix<double, 3, 9> structure() const
  {
    Eigen::Matrix<double, 3, 9> s = Eigen::Matrix<double, 3, 9>::Zero();
    if (!has_leg_kinematics) {
      return s;
    }
    s.leftCols<3>() = lever_sigma * imu_step_detail::skew(rate_body);
    s.middleCols<3>(3) = -mount_sigma * imu_step_detail::skew(forward_vel_body);
    s.rightCols<3>() = coherent_bias_root_imu;
    return s;
  }

  /// The edge as its rate reads with the gyro bias `bias` instead of the one it was taken with: rate - b moves by
  /// the bias change, and the velocity's lever term (rate - b) x r with it. A window's start edge waits for its
  /// closure and is read with the bias the closure's rows are taken at (evaluateClosure()), so the rows' gyro bias
  /// error is the edge's too.
  SpecificForceEdge atGyroBias(const Eigen::Vector3d & bias) const
  {
    SpecificForceEdge edge = *this;
    if (!has_leg_kinematics) {
      return edge;
    }
    const Eigen::Vector3d change = gyro_bias - bias;
    edge.rate_body += change;
    edge.velocity += change.cross(lever_arm);
    edge.gyro_bias = bias;
    return edge;
  }

  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();                ///< m/s
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();              ///< (m/s)^2, Cov(n)
  Eigen::Vector3d lever_arm = Eigen::Vector3d::Zero();               ///< m, r: the IMU point minus the legs' point
  Eigen::Matrix3d gyro_end_cov = Eigen::Matrix3d::Zero();            ///< (rad/s)^2, Cov(eps)
  Eigen::Vector3d rate_body = Eigen::Vector3d::Zero();               ///< rad/s, bias removed
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();               ///< rad/s, the bias rate_body was taken with
  Eigen::Vector3d forward_vel_body = Eigen::Vector3d::Zero();        ///< m/s, the legs' velocity in the IMU frame
  Eigen::Matrix3d coherent_bias_root_imu = Eigen::Matrix3d::Zero();  ///< m/s, B
  double lever_sigma = 0.0;                                          ///< m, per axis of the lever arm
  double mount_sigma = 0.0;                                          ///< rad, per axis of the mounting rotation
  std::int64_t first_wheel_stamp_ns = 0;                             ///< the legs' samples the edge read
  std::int64_t last_wheel_stamp_ns = 0;
  std::int64_t first_imu_stamp_ns = 0;  ///< the earlier IMU sample of the gyro endpoint
  std::int64_t last_imu_stamp_ns = 0;   ///< the later IMU sample of the gyro endpoint
  bool valid = false;                   ///< measured there
  bool rest_only = false;               ///< zero because the IMU said the body rested, not measured
  bool has_leg_kinematics = false;
};

/// The edge of a body the IMU says is at rest: zero, exactly, and only as good as that statement.
inline SpecificForceEdge restingEdge()
{
  SpecificForceEdge edge(Eigen::Vector3d::Zero(), 0.0, true);
  edge.rest_only = true;
  return edge;
}

struct SpecificForceWindowParams
{
  double accel_tol = 0.05;       ///< fraction of `reference` the net force may differ from it by, at rest
  double noise_static = 0.0008;  ///< rad, the direction's own sigma over a window at rest
  double vel_sigma_scale = 1.0;  ///< multiplies the edges' own velocity sigma; values under 1 count as 1
  bool lin_accel_comp = false;   ///< windows under way are measured, with the legs' edges
  double reference = G_m_s2;     ///< m/s^2, the magnitude of the net force of a body that does not accelerate
  double acc_psd = 0.0;          ///< m^2/s^3, the accelerometer's white noise, largest axis
  double gyr_psd = 0.0;          ///< rad^2/s, the gyroscope's white noise, largest axis
  double b_acc_psd = 0.0;        ///< m^2/s^5, the accelerometer bias's walk, largest axis
  double edge_gap_s = 0.0;       ///< s, the span an edge's samples cover: the gap between two windows
};

/// Where a closure's measurement comes from.
enum class GravityClosureSource : std::uint8_t
{
  kNone = 0,
  kWindowed,      ///< a window's: rows and noise below
  kSingleSample,  ///< one reading at rest: `variance` across `up`, no correlation
};

/// Why a closure attempt did not update.
enum class GravityClosureReject : std::uint8_t
{
  kNone = 0,
  kMissingEdge,
  kMagnitudeGate,
  kChordGate,
  kUnobservable,
};

inline const char * gravityClosureRejectName(GravityClosureReject reject)
{
  switch (reject) {
    case GravityClosureReject::kNone:
      return "ok";
    case GravityClosureReject::kMissingEdge:
      return "missing_edge";
    case GravityClosureReject::kMagnitudeGate:
      return "mag_gate";
    case GravityClosureReject::kChordGate:
      return "chord_gate";
    case GravityClosureReject::kUnobservable:
      return "unobservable";
  }
  return "unknown";
}

/// What a window measured when it closed.
///
/// The direction's update takes two rows across `up`: residual basis^T (up - h(x)) + residual_offset, rows
/// basis^T dh/dx plus gyro_bias_rows on the gyro bias, the edges' own noise `own_noise`, the bound `shared_noise` on
/// the noise of the part the filter's prediction took too, and the legs' errors that persist across windows: the
/// residual is r = H e + persistent_structure w + v, w = (dr / lever_sigma, dth / mount_sigma, xi) at unit covariance
/// in the order of SpecificForceEdge::structure(), none of it in own_noise. A window the body rested through also
/// measures the gyro bias: residual mean_rate - b_g, rows I on the gyro bias, all of its noise (`rate_noise`) shared.
struct SpecificForceClosure
{
  bool valid = false;       ///< the window gives a vertical
  bool all_static = false;  ///< every scan of it rested
  GravityClosureSource source = GravityClosureSource::kNone;
  GravityClosureReject reject = GravityClosureReject::kNone;
  double duration = 0.0;                                          ///< s
  Eigen::Vector3d up = Eigen::Vector3d::UnitZ();                  ///< the measured direction, body frame at the end
  double variance = 0.0;                                          ///< rad^2, mean over the axes across `up`
  Eigen::Vector3d net_force = Eigen::Vector3d::Zero();            ///< m/s^2, mean reading less the linear acceleration
  Eigen::Vector3d linear_acceleration = Eigen::Vector3d::Zero();  ///< m/s^2, the term taken off; zero at rest
  Eigen::Matrix3d bias_map = Eigen::Matrix3d::Identity();         ///< J above
  Eigen::Vector3d mean_rate = Eigen::Vector3d::Zero();            ///< rad/s, time-weighted mean of the raw gyro
  Eigen::Matrix<double, 3, 2> basis = Eigen::Matrix<double, 3, 2>::Zero();
  Eigen::Matrix<double, 2, 3> gyro_bias_rows = Eigen::Matrix<double, 2, 3>::Zero();
  Eigen::Vector2d residual_offset = Eigen::Vector2d::Zero();
  Eigen::Matrix2d own_noise = Eigen::Matrix2d::Zero();
  Eigen::Matrix2d shared_noise = Eigen::Matrix2d::Zero();
  Eigen::Matrix2d tail_shared_noise = Eigen::Matrix2d::Zero();
  Eigen::Matrix<double, 2, 9> persistent_structure = Eigen::Matrix<double, 2, 9>::Zero();
  Eigen::Matrix3d rate_noise = Eigen::Matrix3d::Zero();  ///< (rad/s)^2, of mean_rate - b_g(end)
  Eigen::Matrix3d tail_rate_noise = Eigen::Matrix3d::Zero();
  Eigen::Matrix<double, 5, 5> static_shared5 = Eigen::Matrix<double, 5, 5>::Zero();
  Eigen::Matrix<double, 5, 5> static_tail_shared5 = Eigen::Matrix<double, 5, 5>::Zero();
};

class ImuSpecificForceWindow
{
public:
  using StateMatrix = ExactImuStep23::Matrix;
  /// Edge velocity uncertainty adds this many standard deviations to the scalar magnitude gate (in units of g), so
  /// the gate widens continuously with edge_var rather than jumping discontinuously across rest/motion transitions.
  static constexpr double kEdgeMagnitudeGateSigma = 3.0;

  /// A disabled window never starts and keeps no part of the filter's covariance.
  void setEnabled(bool enabled)
  {
    enabled_ = enabled;
    if (!enabled_) {
      reset();
    }
  }
  bool enabled() const { return enabled_; }

  /// Starts a window at an edge, with nothing accumulated. G stays: the edge's own samples came before.
  void restart(const SpecificForceEdge & start)
  {
    clearWindow();
    if (!enabled_) {
      return;
    }
    armed_ = true;
    start_ = start;
  }
  /// Ends the window without a measurement. The steps from here on count toward the gap before the next one
  /// (closeIfComplete()), and the IMU noise so far is no later window's: G starts again.
  void reset()
  {
    clearWindow();
    restartDependent();
  }

  /// Whether G holds all the noise of the samples stamped at or after first_stamp_ns that the filter's prediction
  /// took: every step that read one of them came after G last started (a measurement whose own error reads them,
  /// as a leg velocity's lever term reads the gyro, is correlated with the filter's error only through G).
  bool holdsNoiseOfSamplesFrom(std::int64_t first_stamp_ns) const
  {
    return enabled_ && first_stamp_ns > dependent_after_ns_;
  }

  /// One prediction step of the filter, the window's error with it: `in` the step as the filter takes it, `pair` the
  /// two raw samples whose mean its input is, raw_rate the gyro as measured, force the accelerometer reading with its
  /// bias still in it, psd the biases' walks, phi and qd the filter's transition and noise over the step.
  ///
  /// The input's error is (n_head + n_tail) / 2 over the step, so z+ = F z + f_wn (n_head + n_tail) / 2 + w
  /// (computeExactWindowStep()). A sample the last step read too is still open: its error is in z already, as
  /// C = Cov(z, n), and Cov(z+) = F Cov(z) F^T + F C K^T + K C^T F^T + K Sigma_n K^T over each sample (K its share of
  /// f_wn), while Cov(z+, n) = F C + K Sigma_n stays for the step after. A sample no step reads again is closed: its
  /// share of the gyro mean, weight^2 Sigma_g, is the rate's noise for good. A step that reads a sample at or before
  /// the watermark (a window that measured read it) is the last window's: a window at rest starts past it, any other
  /// ends.
  void accumulateSubstep(const ImuStepInput & in,
                         const ImuSamplePair & pair,
                         const Eigen::Vector3d & raw_rate,
                         const Eigen::Vector3d & force,
                         const ImuContinuousPsd & psd,
                         const StateMatrix & phi,
                         const StateMatrix & qd)
  {
    if (!enabled_) {
      return;
    }
    const StateMatrix carried = phi * dependent_pred_ * phi.transpose();
    dependent_pred_ = 0.5 * (carried + carried.transpose()) + qd;
    carryFeedbackBuckets(phi);
    if (scan_has_fb_) {
      const StateMatrix carried_fb = phi * scan_fb_ * phi.transpose();
      scan_fb_ = 0.5 * (carried_fb + carried_fb.transpose());
    }
    const std::int64_t pair_first_ns = std::min(pair.head.stamp_ns, pair.tail.stamp_ns);
    const std::int64_t pair_last_ns = std::max(pair.head.stamp_ns, pair.tail.stamp_ns);
    scan_first_ns_ = scan_has_stamps_ ? std::min(scan_first_ns_, pair_first_ns) : pair_first_ns;
    scan_last_ns_ = scan_has_stamps_ ? std::max(scan_last_ns_, pair_last_ns) : pair_last_ns;
    scan_has_stamps_ = true;
    steps_read_ns_ = std::max(steps_read_ns_, pair.tail.stamp_ns);
    if (armed_ && pair.head.stamp_ns <= watermark_ns_) {
      if (duration_ > 0.0 || (start_.valid && !start_.rest_only)) {
        clearWindow();
      } else {
        return;
      }
    }
    if (armed_) {
      const ExactWindowStep step =
        computeExactWindowStep(in, psd, start_from_now_, bias_integral_, gyro_bias_map_, duration_);
      const int count = pair.head.stamp_ns == pair.tail.stamp_ns ? 1 : 2;
      const ImuSampleNoise * reads[2] = {&pair.head, &pair.tail};
      Eigen::Matrix<double, 6, 6> next = step.f_ww * cov_ww_ * step.f_ww.transpose() + step.q_ww;
      Eigen::Matrix<double, 6, 3> next_wr = step.f_ww * cov_wr_ + step.q_wr;
      Eigen::Matrix<double, 6, 6> next_cross[2];
      Eigen::Matrix<double, 6, 6> next_sens[2];
      double next_weight[2] = {0.0, 0.0};
      for (int i = 0; i < count; ++i) {
        const ImuSampleNoise & sample = *reads[i];
        const double share = count == 1 ? 1.0 : 0.5;
        const Eigen::Matrix<double, 6, 6> gain = share * step.f_wn;
        const double rate_inc = share * in.h;
        Eigen::Matrix<double, 6, 6> reading = Eigen::Matrix<double, 6, 6>::Zero();
        reading.topLeftCorner<3, 3>() = sample.gyro_cov;
        reading.bottomRightCorner<3, 3>() = sample.force_cov;
        const OpenSample * open = findOpen(sample.stamp_ns);
        const Eigen::Matrix<double, 6, 6> cross =
          open != nullptr ? open->cross : Eigen::Matrix<double, 6, 6>::Zero().eval();
        const Eigen::Matrix<double, 6, 6> prev_sens =
          open != nullptr ? open->sensitivity : Eigen::Matrix<double, 6, 6>::Zero().eval();
        const double prev_rw = open != nullptr ? open->rate_weight : 0.0;
        const Eigen::Matrix<double, 6, 6> mixed = step.f_ww * cross * gain.transpose();
        next += mixed + mixed.transpose();
        next.noalias() += gain * reading * gain.transpose();
        next_wr.noalias() += (step.f_ww * cross.leftCols<3>()) * rate_inc;
        next_wr.noalias() += (gain.leftCols<3>() * sample.gyro_cov) * (prev_rw + rate_inc);
        next_cross[i] = step.f_ww * cross;
        next_cross[i].noalias() += gain * reading;
        next_sens[i] = step.f_ww * prev_sens + gain;
        next_weight[i] = prev_rw + rate_inc;
      }
      cov_ww_ = 0.5 * (next + next.transpose());
      cov_wr_ = next_wr;
      for (OpenSample & open : open_) {
        if (open.open && open.stamp_ns != pair.head.stamp_ns && open.stamp_ns != pair.tail.stamp_ns) {
          rate_white_ += open.rate_weight * open.rate_weight * open.gyro_cov;
        }
        open.open = false;
      }
      for (int i = 0; i < count; ++i) {
        open_[i] =
          OpenSample{true, reads[i]->stamp_ns, next_cross[i], next_sens[i], next_weight[i], reads[i]->gyro_cov};
      }
      latest_read_ns_ = std::max(latest_read_ns_, pair.tail.stamp_ns);
      gyro_bias_map_ = (step.f_ww * gyro_bias_map_).eval() + step.f_wbg;
      bias_used_ = (step.f_ww * bias_used_).eval() + step.f_wbg * (raw_rate - in.rate);
      psd_b_gyr_ = psd.b_gyr;
    }
    accumulateSubstep(in.rate, raw_rate, force, in.h);
  }

  /// No window reads a sample stamped at or before stamp_ns: the samples the filter's initialisation read, or the
  /// last window that measured.
  void setSampleWatermark(std::int64_t stamp_ns) { watermark_ns_ = std::max(watermark_ns_, stamp_ns); }
  std::int64_t sampleWatermark() const { return watermark_ns_; }

  /// A step of the filter's error across an IMU gap, holding the pair `pair` read: no window spans a gap, and the IMU
  /// noise before it, the gap step's with it, is no later window's.
  void onGapStep(const ImuSamplePair & pair)
  {
    steps_read_ns_ = std::max(steps_read_ns_, pair.tail.stamp_ns);
    reset();
  }
  void onGapStep() { reset(); }

  /// One prediction step of the filter, the nominal only: `rate` the gyro with the filter's bias removed, `raw_rate`
  /// as measured, `force` the accelerometer reading in the filter's gravity units with its bias still in it.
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

  /// A filter update moved the state's error by `transition` (esekf takeUpdateTransition()), its own noise
  /// independent of the IMU's: the part G moves along.
  void onFilterLinearStep(const StateMatrix & transition)
  {
    const StateMatrix carried = transition * dependent_pred_ * transition.transpose();
    dependent_pred_ = 0.5 * (carried + carried.transpose());
    carryFeedbackBuckets(transition);
    if (scan_has_fb_) {
      const StateMatrix carried_fb = transition * scan_fb_ * transition.transpose();
      scan_fb_ = 0.5 * (carried_fb + carried_fb.transpose());
    }
  }

  /// The filter's covariance moved in a way no transition states (esekf takeUpdateTransition() false): its part G is
  /// not known any more, and the window ends.
  void onFilterStepUnknown() { reset(); }

  /// Accumulates a shared-IMU feedback covariance `gain_shared_cov = K R_shared K^T` into the active scan's feedback
  /// accumulator after carrying the existing prediction and feedback terms through `transition`.
  void onSharedFeedbackCov(const StateMatrix & transition, const StateMatrix & gain_shared_cov)
  {
    if (!enabled_) {
      return;
    }
    onFilterLinearStep(transition);
    const StateMatrix sym = 0.5 * (gain_shared_cov + gain_shared_cov.transpose());
    if (!sym.isZero(0.0)) {
      scan_fb_ = scan_has_fb_ ? combineCorrelated(scan_fb_, sym) : sym;
      scan_has_fb_ = true;
    }
  }

  template<typename Gain, typename Shared>
  void onSharedFeedback(const StateMatrix & transition,
                        const Eigen::MatrixBase<Gain> & gain,
                        const Eigen::MatrixBase<Shared> & shared)
  {
    if (!enabled_) {
      return;
    }
    const StateMatrix delta = gain * shared * gain.transpose();
    onSharedFeedbackCov(transition, delta);
  }

  /// A split covariance intersection update (esekf update_split) took the prior P + gamma G and the shared noise bound
  /// `(1 + 1 / gamma) shared`: e+ = transition e - gain v. The part of the error the IMU noise since the window's
  /// start and the shared noise drive is bounded by G+ = (1 + gamma) T G T^T + (1 + 1 / gamma) gain shared gain^T.
  template<typename Gain, typename Shared>
  void onDependentUpdate(const StateMatrix & transition,
                         const Eigen::MatrixBase<Gain> & gain,
                         const Eigen::MatrixBase<Shared> & shared,
                         double gamma = 1.0)
  {
    const double g = (std::isfinite(gamma) && gamma > 0.0) ? gamma : 1.0;
    const StateMatrix current = dependentCovariance();
    StateMatrix bound = (1.0 + g) * (transition * current * transition.transpose());
    const StateMatrix gain_cov = gain * shared * gain.transpose();
    bound += (1.0 + 1.0 / g) * gain_cov;
    dependent_pred_ = 0.5 * (bound + bound.transpose());
    for (int p = 0; p < 2; ++p) {
      fb_bucket_cov_[p].setZero();
      fb_bucket_last_ns_[p] = kMinStampNs;
      fb_bucket_has_stamps_[p] = false;
    }
    clearScanFeedback();
  }

  /// A scan starts. Steps of an earlier scan that ended without noteScan() are of a body nobody said rested.
  void openScan()
  {
    flushScanFeedback();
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
  /// Cov(z), z = (phi, eta) against the end biases.
  const Eigen::Matrix<double, 6, 6> & errorCovariance() const { return cov_ww_; }
  /// S: z per gyro bias error held over the window.
  const Eigen::Matrix<double, 6, 3> & gyroBiasMap() const { return gyro_bias_map_; }
  /// G: the part of the filter's covariance the IMU noise since the last window ended drives.
  const StateMatrix & dependentCovariance() const
  {
    if (!scan_has_fb_ && fb_bucket_cov_[0].isZero(0.0) && fb_bucket_cov_[1].isZero(0.0)) {
      dependent_cached_ = dependent_pred_;
      return dependent_cached_;
    }
    std::array<StateMatrix, 2> b_cov = fb_bucket_cov_;
    std::array<std::int64_t, 2> b_last = fb_bucket_last_ns_;
    std::array<bool, 2> b_stamps = fb_bucket_has_stamps_;
    mergeActiveScanFeedbackIntoBuckets(b_cov, b_last, b_stamps);
    const StateMatrix fb_total = combineCorrelated(b_cov[0], b_cov[1]);
    dependent_cached_ = combineCorrelated(dependent_pred_, fb_total);
    return dependent_cached_;
  }

  /// The window's measurement, with the edge at its end and the filter's biases now. Invalid when the window is
  /// empty, when it moved and an edge has no velocity (or motion is not compensated), or when the net force is not
  /// gravity's magnitude.
  SpecificForceClosure evaluateClosure(const SpecificForceEdge & end,
                                       const SpecificForceWindowParams & params,
                                       const Eigen::Vector3d & accel_bias = Eigen::Vector3d::Zero(),
                                       const Eigen::Vector3d & gyro_bias = Eigen::Vector3d::Zero()) const
  {
    using imu_step_detail::skew;
    SpecificForceClosure out;
    out.all_static = all_static_;
    out.duration = duration_;
    if (!(duration_ > 0.0)) {
      out.reject = GravityClosureReject::kMissingEdge;
      return out;
    }
    const Eigen::Matrix3d now_from_start = start_from_now_.transpose();
    const Eigen::Vector3d mean_force = now_from_start * force_integral_ / duration_;
    out.bias_map = now_from_start * bias_integral_ / duration_;
    out.mean_rate = rate_integral_ / duration_;
    // The samples' own errors by the weights the mean gave them, sum_k a_k^2 Sigma_k, and the mean of the bias's
    // walk before the end: b(t) = b(T) - int_t^T n_bg.
    Eigen::Matrix3d white = rate_white_;
    Eigen::Matrix3d white_tail = Eigen::Matrix3d::Zero();
    Eigen::Matrix<double, 6, 6> cov_ww_tail = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 3> cov_wr_tail = Eigen::Matrix<double, 6, 3>::Zero();
    for (const OpenSample & open : open_) {
      if (open.open) {
        const Eigen::Matrix3d term = open.rate_weight * open.rate_weight * open.gyro_cov;
        white += term;
        white_tail += term;
        cov_ww_tail.noalias() += open.sensitivity * open.cross.transpose();
        cov_wr_tail.noalias() += (open.sensitivity.leftCols<3>() * open.gyro_cov) * open.rate_weight;
      }
    }
    cov_ww_tail = (0.5 * (cov_ww_tail + cov_ww_tail.transpose())).eval();
    out.rate_noise = white / (duration_ * duration_);
    out.rate_noise.diagonal() += psd_b_gyr_ * (duration_ / 3.0);
    out.tail_rate_noise = white_tail / (duration_ * duration_);
    // Both edges at the bias the rows are taken at (SpecificForceEdge::atGyroBias()).
    const SpecificForceEdge start = startEdge().atGyroBias(gyro_bias);
    const SpecificForceEdge end_edge = end.atGyroBias(gyro_bias);
    if ((!all_static_ && !params.lin_accel_comp) || !start.valid || !end_edge.valid) {
      out.reject = GravityClosureReject::kMissingEdge;
      return out;
    }
    out.source = GravityClosureSource::kWindowed;
    out.linear_acceleration = (end_edge.velocity - now_from_start * start.velocity) / duration_;
    out.net_force = mean_force - out.linear_acceleration;
    const double scale = std::max(1.0, params.vel_sigma_scale);
    const double span = G_m_s2 * duration_;
    const double edge_var = (start.maxVariance() + end_edge.maxVariance()) * scale * scale / (span * span);
    const double gyro_var = std::max(0.0, params.gyr_psd) * duration_ / 3.0;
    const double tolerance = params.accel_tol + kEdgeMagnitudeGateSigma * std::sqrt(edge_var + gyro_var);
    const double magnitude = out.net_force.norm();
    if (!(magnitude > 0.0) || !std::isfinite(magnitude) ||
        !(std::abs(magnitude - params.reference) <= tolerance * params.reference)) {
      out.reject = GravityClosureReject::kMagnitudeGate;
      return out;
    }
    out.up = out.net_force / magnitude;
    out.basis = tangentBasisOfUnit(out.up);
    // The error of the measured net force is (-[q]x phi + D^T eta + D^T e_start - e_end + D^T s0 - s1) / T,
    // D^T = now_from_start, q the window's velocity change and start velocity in the end frame; its direction takes
    // the part across `up`, over the magnitude.
    const Eigen::Vector3d q = duration_ * (mean_force - out.bias_map * accel_bias) + now_from_start * start.velocity;
    const Eigen::Matrix<double, 2, 3> across = out.basis.transpose() / (duration_ * magnitude);
    Eigen::Matrix<double, 2, 6> rows_z;
    rows_z.leftCols<3>() = -across * skew(q);
    rows_z.rightCols<3>() = across * now_from_start;
    out.gyro_bias_rows = rows_z * gyro_bias_map_;
    // The window integrated the gyro bias the filter held at each step; against the bias now z holds
    // S b_g - beta more, which the measurement knows.
    out.residual_offset = -rows_z * (gyro_bias_map_ * gyro_bias - bias_used_);
    // A leg edge's lever arm reads the gyro: its bias error, the same at both ends but for its walk in between, and
    // the endpoint's own error, both shared with the filter's prediction.
    Eigen::Matrix3d shared_edges = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d tail_shared_edge = Eigen::Matrix3d::Zero();
    if (end_edge.has_leg_kinematics) {
      const Eigen::Matrix3d lever = skew(end_edge.lever_arm);
      out.gyro_bias_rows += across * lever;
      tail_shared_edge.noalias() = lever * end_edge.gyro_end_cov * lever.transpose();
      shared_edges += tail_shared_edge;
    }
    if (start.has_leg_kinematics) {
      const Eigen::Matrix3d lever = now_from_start * skew(start.lever_arm);
      out.gyro_bias_rows -= across * lever;
      const Eigen::Matrix3d walk = duration_ * psd_b_gyr_.asDiagonal();
      shared_edges.noalias() += lever * (start.gyro_end_cov + walk) * lever.transpose();
    }
    Eigen::Matrix3d own = now_from_start * start.covariance * now_from_start.transpose() + end_edge.covariance;
    own *= scale * scale;
    out.own_noise = across * own * across.transpose();
    // The edges' persistent errors move the net force by (D^T s0 - s1) / T, s = structure() w (the error of the
    // edge's velocity, measured less true), and the residual by across times that.
    out.persistent_structure = across * (now_from_start * start.structure() - end_edge.structure());
    out.own_noise.diagonal().array() += params.noise_static * params.noise_static;
    out.own_noise = (0.5 * (out.own_noise + out.own_noise.transpose())).eval();
    const Eigen::Matrix2d window_part = rows_z * cov_ww_ * rows_z.transpose();
    const Eigen::Matrix2d edge_part = across * shared_edges * across.transpose();
    const Eigen::Matrix2d shared = correlatedSumBound<2>(window_part, edge_part);
    out.shared_noise = 0.5 * (shared + shared.transpose());
    const Eigen::Matrix2d tail_win_part = rows_z * cov_ww_tail * rows_z.transpose();
    const Eigen::Matrix2d tail_edge_part = across * tail_shared_edge * across.transpose();
    const Eigen::Matrix2d tail_sh = correlatedSumBound<2>(tail_win_part, tail_edge_part);
    out.tail_shared_noise = 0.5 * (tail_sh + tail_sh.transpose());
    const Eigen::Matrix<double, 2, 3> cross_gr = (rows_z * cov_wr_) / duration_;
    out.static_shared5.topLeftCorner<2, 2>() = out.shared_noise;
    out.static_shared5.topRightCorner<2, 3>() = cross_gr;
    out.static_shared5.bottomLeftCorner<3, 2>() = cross_gr.transpose();
    out.static_shared5.bottomRightCorner<3, 3>() = out.rate_noise;
    out.static_shared5 = (0.5 * (out.static_shared5 + out.static_shared5.transpose())).eval();
    const Eigen::Matrix<double, 2, 3> tail_cross_gr = (rows_z * cov_wr_tail) / duration_;
    out.static_tail_shared5.topLeftCorner<2, 2>() = out.tail_shared_noise;
    out.static_tail_shared5.topRightCorner<2, 3>() = tail_cross_gr;
    out.static_tail_shared5.bottomLeftCorner<3, 2>() = tail_cross_gr.transpose();
    out.static_tail_shared5.bottomRightCorner<3, 3>() = out.tail_rate_noise;
    out.static_tail_shared5 = (0.5 * (out.static_tail_shared5 + out.static_tail_shared5.transpose())).eval();
    out.variance =
      0.5 *
      (out.own_noise + out.shared_noise + out.persistent_structure * out.persistent_structure.transpose()).trace();
    out.valid = true;
    return out;
  }

  /// Arms a window at the first measured edge once the gap since the last one has passed. An armed window closes
  /// at a measured edge once it spans window_s and a longer one would no longer measure more per second
  /// (deferred()), and returns its measurement; a window that cannot close yet keeps running until its start is
  /// worth less than a fresh window's (staleStartDominated(), gyro_bias_cov the filter's gyro bias covariance now).
  std::optional<SpecificForceClosure> closeIfComplete(double window_s,
                                                      const SpecificForceEdge & end,
                                                      const SpecificForceWindowParams & params,
                                                      const Eigen::Vector3d & accel_bias = Eigen::Vector3d::Zero(),
                                                      const Eigen::Vector3d & gyro_bias = Eigen::Vector3d::Zero(),
                                                      const Eigen::Matrix3d & gyro_bias_cov = Eigen::Matrix3d::Zero())
  {
    if (!enabled_) {
      return std::nullopt;
    }
    if (!armed_) {
      if (end.valid && reaches(gap_elapsed_s_, params.edge_gap_s)) {
        restart(end);
      }
      return std::nullopt;
    }
    if (!end.valid) {
      if (complete(window_s) && staleStartDominated(params, window_s, gyro_bias_cov)) {
        reset();
      }
      return std::nullopt;
    }
    if (!complete(window_s) || deferred(end, params, gyro_bias_cov)) {
      return std::nullopt;
    }
    const SpecificForceClosure closure = evaluateClosure(end, params, accel_bias, gyro_bias);
    pending_close_ = true;
    pending_restart_ = !(params.edge_gap_s > 0.0 || !end.rest_only);
    pending_end_ = end;
    return closure;
  }

  /// Ends the window the last closure measured, after the updates that took it or without one: until then the
  /// window stays as the closure read it, G with it. A window at rest whose edges need no gap starts again at the
  /// closing edge.
  void finishClosure()
  {
    if (!pending_close_) {
      return;
    }
    pending_close_ = false;
    setSampleWatermark(latest_read_ns_);
    if (pending_restart_) {
      restartDependent();
      restart(pending_end_);
    } else {
      reset();
    }
  }

  /// Whether a window that is still waiting for an edge has run past the span where its start helps: with the
  /// direction's variance over one window sigma^2(T) = F0 + A / T + B / T^2 + D T / 3 (deferred()), a window of
  /// T > T_max measures worse than a fresh one of window_s, T_max the positive root of
  /// D T0^2 T^2 / 3 - (A T0 + B) T - B T0, T0 = window_s; or its rotation's error, its own and that of the gyro bias
  /// held over it (gyro_bias_cov), has left the small angles the measurement is linear in,
  /// sqrt(tr(P_phi) / 2) > accel_tol.
  bool staleStartDominated(const SpecificForceWindowParams & params,
                           double window_s,
                           const Eigen::Matrix3d & gyro_bias_cov = Eigen::Matrix3d::Zero()) const
  {
    if (!armed_) {
      return false;
    }
    const Eigen::Matrix3d turn_map = gyro_bias_map_.topRows<3>();
    const double rotation_sq =
      0.5 * (cov_ww_.topLeftCorner<3, 3>() + turn_map * gyro_bias_cov * turn_map.transpose()).trace();
    if (rotation_sq > params.accel_tol * params.accel_tol) {
      return true;
    }
    const double t0 = window_s;
    if (!(t0 > 0.0)) {
      return false;
    }
    const double scale = std::max(1.0, params.vel_sigma_scale);
    const double g_sq = G_m_s2 * G_m_s2;
    const SpecificForceEdge start = startEdge();
    const double a = std::max(0.0, params.acc_psd) / g_sq;
    const double b = start.valid ? 2.0 * scale * scale * start.maxVariance() / g_sq : 0.0;
    const double d = std::max(0.0, params.gyr_psd) + std::max(0.0, params.b_acc_psd) / g_sq;
    if (!(d > 0.0)) {
      return false;
    }
    const double linear = a * t0 + b;
    const double t_max =
      (linear + std::sqrt(linear * linear + 4.0 / 3.0 * d * b * t0 * t0 * t0)) / (2.0 / 3.0 * d * t0 * t0);
    return duration_ > t_max;
  }

private:
  // A sample the last step read, which the next one may read again: Cov(z, n) of the window's error with its reading
  // error (n_g, n_a), and the time its gyro reading weighs in the window's rate integral.
  struct OpenSample
  {
    bool open = false;
    std::int64_t stamp_ns = 0;
    Eigen::Matrix<double, 6, 6> cross = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> sensitivity = Eigen::Matrix<double, 6, 6>::Zero();
    double rate_weight = 0.0;
    Eigen::Matrix3d gyro_cov = Eigen::Matrix3d::Zero();
  };
  static constexpr std::int64_t kMinStampNs = std::numeric_limits<std::int64_t>::min();
  static constexpr std::int64_t kMaxStampNs = std::numeric_limits<std::int64_t>::max();

  static constexpr double metricWeight(int idx) noexcept
  {
    if ((idx >= 15 && idx < 18) || idx >= 21) {
      return 10000.0;
    }
    if (idx >= 18 && idx < 21) {
      return 1000.0;
    }
    if (idx >= 3 && idx < 12) {
      return 100.0;
    }
    return 1.0;
  }
  static double metricNorm(const StateMatrix & m) noexcept
  {
    double sum = 0.0;
    for (int i = 0; i < StateMatrix::RowsAtCompileTime; ++i) {
      if (m(i, i) > 0.0) {
        sum += metricWeight(i) * m(i, i);
      }
    }
    return std::sqrt(sum);
  }
  static StateMatrix combineCorrelated(const StateMatrix & g, const StateMatrix & introduced) noexcept
  {
    const double a = metricNorm(g);
    const double b = metricNorm(introduced);
    if (!(b > 0.0)) {
      return 0.5 * (g + g.transpose());
    }
    if (!(a > 0.0)) {
      return 0.5 * (introduced + introduced.transpose());
    }
    const StateMatrix combined = (1.0 + b / a) * g + (1.0 + a / b) * introduced;
    return 0.5 * (combined + combined.transpose());
  }
  void carryFeedbackBuckets(const StateMatrix & transition)
  {
    for (int p = 0; p < 2; ++p) {
      if (!fb_bucket_cov_[p].isZero(0.0)) {
        const StateMatrix carried = transition * fb_bucket_cov_[p] * transition.transpose();
        fb_bucket_cov_[p] = 0.5 * (carried + carried.transpose());
      }
    }
  }
  void clearScanFeedback() noexcept
  {
    scan_fb_.setZero();
    scan_first_ns_ = kMaxStampNs;
    scan_last_ns_ = kMinStampNs;
    scan_has_stamps_ = false;
    scan_has_fb_ = false;
  }
  void mergeActiveScanFeedbackIntoBuckets(std::array<StateMatrix, 2> & b_cov,
                                          std::array<std::int64_t, 2> & b_last,
                                          std::array<bool, 2> & b_stamps) const
  {
    if (!scan_has_fb_ || scan_fb_.isZero(0.0)) {
      return;
    }
    auto is_disjoint = [&](int p) {
      return b_cov[p].isZero(0.0) || (scan_has_stamps_ && b_stamps[p] && scan_first_ns_ > b_last[p]);
    };
    const bool d0 = is_disjoint(0);
    const bool d1 = is_disjoint(1);
    if (d0 || d1) {
      int p = d0 ? 0 : 1;
      if (d0 && d1 && !b_cov[0].isZero(0.0)) {
        if (b_cov[1].isZero(0.0) || (b_stamps[0] && b_stamps[1] && b_last[1] < b_last[0])) {
          p = 1;
        }
      }
      const StateMatrix sum = b_cov[p] + scan_fb_;
      b_cov[p] = 0.5 * (sum + sum.transpose());
      if (scan_has_stamps_) {
        b_last[p] = b_stamps[p] ? std::max(b_last[p], scan_last_ns_) : scan_last_ns_;
        b_stamps[p] = true;
      } else {
        b_stamps[p] = false;
      }
      return;
    }
    const int p = (!b_stamps[1] || (b_stamps[0] && b_last[0] <= b_last[1])) ? 0 : 1;
    b_cov[p] = combineCorrelated(b_cov[p], scan_fb_);
    if (scan_has_stamps_) {
      b_last[p] = b_stamps[p] ? std::max(b_last[p], scan_last_ns_) : scan_last_ns_;
      b_stamps[p] = true;
    } else {
      b_stamps[p] = false;
    }
  }
  void flushScanFeedback()
  {
    mergeActiveScanFeedbackIntoBuckets(fb_bucket_cov_, fb_bucket_last_ns_, fb_bucket_has_stamps_);
    clearScanFeedback();
  }
  // G starts again: it holds the noise of no sample read so far.
  void restartDependent()
  {
    dependent_pred_.setZero();
    for (int p = 0; p < 2; ++p) {
      fb_bucket_cov_[p].setZero();
      fb_bucket_last_ns_[p] = kMinStampNs;
      fb_bucket_has_stamps_[p] = false;
    }
    clearScanFeedback();
    dependent_cached_.setZero();
    dependent_after_ns_ = steps_read_ns_;
  }
  const OpenSample * findOpen(std::int64_t stamp_ns) const
  {
    for (const OpenSample & open : open_) {
      if (open.open && open.stamp_ns == stamp_ns) {
        return &open;
      }
    }
    return nullptr;
  }

  // The window spans `target` once its sum of steps does, give or take the rounding of that sum.
  static bool reaches(double elapsed, double target)
  {
    constexpr double kSumRoundingUlps = 64.0;
    const double tolerance =
      kSumRoundingUlps * std::numeric_limits<double>::epsilon() * std::max({elapsed, target, 1.0});
    return elapsed + tolerance >= target;
  }

  // The window's start: a measured edge, a resting one while the body rests, or the rest of a window the body
  // rested through from its start.
  SpecificForceEdge startEdge() const
  {
    if (start_.valid && (!start_.rest_only || all_static_)) {
      return start_;
    }
    if (!start_.valid && all_static_) {
      return restingEdge();
    }
    return {};
  }

  // A window that stands on rest alone can give nothing once the body moved.
  void dropWithoutStart()
  {
    if (armed_ && !all_static_ && (!start_.valid || start_.rest_only)) {
      reset();
    }
  }

  // Whether a longer window still measures more per second of the cycle (T + gap): with the direction's variance
  // over one window sigma^2(T) = F0 + A / T + B / T^2 + D T / 3 (the static floor, the accelerometer's white noise,
  // the edges' velocities and the walks of the gyro and of the accelerometer bias), the cycle's variance-time
  // (T + gap) sigma^2(T) is still falling.
  bool deferred(const SpecificForceEdge & end,
                const SpecificForceWindowParams & params,
                const Eigen::Matrix3d & gyro_bias_cov = Eigen::Matrix3d::Zero()) const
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
    const double c_bg = 0.5 * std::max(0.0, gyro_bias_cov.trace());
    const double gap = std::max(0.0, params.edge_gap_s);
    const double t = duration_;
    const double falling = edges * (t + 2.0 * gap) / (t * t * t) + white * gap / (t * t);
    const double rising =
      floor + (2.0 / 3.0) * walk * t + (1.0 / 3.0) * walk * gap + c_bg * (3.0 * t * t + 2.0 * t * gap);
    return rising > 0.0 && falling > rising;
  }

  // The window's accumulation and its error back to none.
  void clearWindow()
  {
    start_from_now_.setIdentity();
    force_integral_.setZero();
    bias_integral_.setZero();
    rate_integral_.setZero();
    cov_ww_.setZero();
    cov_wr_.setZero();
    gyro_bias_map_.setZero();
    bias_used_.setZero();
    rate_white_.setZero();
    for (OpenSample & open : open_) {
      open.open = false;
    }
    latest_read_ns_ = std::numeric_limits<std::int64_t>::min();
    duration_ = 0.0;
    gap_elapsed_s_ = 0.0;
    armed_ = false;
    all_static_ = true;
    unnoted_steps_ = false;
    pending_close_ = false;
    start_ = SpecificForceEdge{};
  }

  Eigen::Matrix3d start_from_now_ = Eigen::Matrix3d::Identity();  // body now -> body at the window's start
  Eigen::Vector3d force_integral_ = Eigen::Vector3d::Zero();      // m/s, in the start frame
  Eigen::Matrix3d bias_integral_ = Eigen::Matrix3d::Zero();       // s, the rotation the bias rode through
  Eigen::Vector3d rate_integral_ = Eigen::Vector3d::Zero();       // rad, raw
  Eigen::Matrix<double, 6, 6> cov_ww_ = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 3> cov_wr_ = Eigen::Matrix<double, 6, 3>::Zero();
  Eigen::Matrix<double, 6, 3> gyro_bias_map_ = Eigen::Matrix<double, 6, 3>::Zero();  // S
  Eigen::Matrix<double, 6, 1> bias_used_ = Eigen::Matrix<double, 6, 1>::Zero();      // beta = sum of S's steps b_g(t)
  StateMatrix dependent_pred_ = StateMatrix::Zero();
  std::array<StateMatrix, 2> fb_bucket_cov_{StateMatrix::Zero(), StateMatrix::Zero()};
  std::array<std::int64_t, 2> fb_bucket_last_ns_{kMinStampNs, kMinStampNs};
  std::array<bool, 2> fb_bucket_has_stamps_{false, false};
  StateMatrix scan_fb_ = StateMatrix::Zero();
  std::int64_t scan_first_ns_ = kMaxStampNs;
  std::int64_t scan_last_ns_ = kMinStampNs;
  bool scan_has_stamps_ = false;
  bool scan_has_fb_ = false;
  mutable StateMatrix dependent_cached_ = StateMatrix::Zero();  // G
  Eigen::Vector3d psd_b_gyr_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d rate_white_ = Eigen::Matrix3d::Zero();  // (rad/s)^2 s^2, sum of a_k^2 Sigma_k of closed samples
  OpenSample open_[2];                                    // the samples the last step read
  std::int64_t latest_read_ns_ = std::numeric_limits<std::int64_t>::min();
  std::int64_t watermark_ns_ = std::numeric_limits<std::int64_t>::min();
  std::int64_t steps_read_ns_ = std::numeric_limits<std::int64_t>::min();       // the latest sample a step read
  std::int64_t dependent_after_ns_ = std::numeric_limits<std::int64_t>::min();  // G holds samples stamped after
  double duration_ = 0.0;
  double gap_elapsed_s_ = 0.0;  // s, steps since the window ended without a successor
  bool enabled_ = true;
  bool armed_ = true;
  bool all_static_ = true;
  bool unnoted_steps_ = false;    // steps since the last noteScan()
  bool pending_close_ = false;    // a closure was read and its window not yet ended (finishClosure())
  bool pending_restart_ = false;  // that window starts again at its closing edge
  SpecificForceEdge start_;
  SpecificForceEdge pending_end_;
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
