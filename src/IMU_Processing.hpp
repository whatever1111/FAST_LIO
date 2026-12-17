#include <geometry_msgs/msg/vector3.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <pcl_conversions/pcl_conversions.h>

#include <Eigen/Eigen>
#include <pcl/common/io.h>
#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <algorithm>
#include <cmath>
#include <common_lib.h>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <fstream>
#include <math.h>
#include <mutex>
#include <omp.h>
#include <so3_math.h>
#include <thread>
#include <utility>

#include "engulf_release.hpp"
#include "export_imu_substep.hpp"
#include "gravity_align_kinematics.hpp"
#include "ikfom_esekf_extern.hpp"
#include "imu_consumption_policy.hpp"
#include "imu_coverage_policy.hpp"
#include "imu_exact_discretization.hpp"
#include "imu_gap_prior.hpp"
#include "imu_initialization_validity.hpp"
#include "imu_process_outcome.hpp"
#include "imu_specific_force_window.hpp"
#include "imu_static_init_gate.hpp"
#include "population_moments.hpp"
#include "scan_coherent_pose_noise.hpp"
#include "scan_history_policy.hpp"
#include "scan_time_policy.hpp"
#include "time_admission_accounting.hpp"
#include "use-ikfom.hpp"

/// *************Preconfiguration

#define MAX_INI_COUNT (10)

const bool time_list(PointType & x, PointType & y)
{
  return (x.curvature < y.curvature);
};

inline bool validImuForConsumption(const sensor_msgs::msg::Imu::ConstSharedPtr & imu)
{
  return imu && imu->header.stamp.sec >= 0 && imu->header.stamp.nanosec < 1000000000u &&
         std::isfinite(imu->linear_acceleration.x) && std::isfinite(imu->linear_acceleration.y) &&
         std::isfinite(imu->linear_acceleration.z) && std::isfinite(imu->angular_velocity.x) &&
         std::isfinite(imu->angular_velocity.y) && std::isfinite(imu->angular_velocity.z);
}

/// *************IMU Process and undistortion
class ImuProcess
{
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  ImuProcess();
  ~ImuProcess();

  void Reset();
  // void Reset(double start_timestamp, const sensor_msgs::ImuConstPtr &lastimu);
  void Reset(double start_timestamp, const sensor_msgs::msg::Imu::ConstSharedPtr & lastimu);
  void set_extrinsic(const V3D & transl, const M3D & rot);
  void set_extrinsic(const V3D & transl);
  void set_extrinsic(const MD(4, 4) & T);
  void set_gyr_cov(const V3D & scaler);
  void set_acc_cov(const V3D & scaler);
  void set_gyr_bias_cov(const V3D & b_g);
  void set_acc_bias_cov(const V3D & b_a);
  void set_init_ba_cov(double variance);
  bool Process(const MeasureGroup & meas,
               esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
               PointCloudXYZI::Ptr pcl_un_,
               fast_lio::ProcessAudit * audit = nullptr);

  enum class ProcessStatus
  {
    kRejected,
    kInitializing,
    kProcessed,
    kCoverageGap
  };
  ProcessStatus lastStatus() const { return last_status_; }
  const fast_lio::ImuProcessOutcome & lastOutcome() const { return last_outcome_; }
  const fast_lio::ImuIntegrationLedger & integrationLedger() const { return integration_ledger_; }
  std::uint64_t staleOutputReuseCount() const { return stale_output_reuse_count_; }
  /// How the propagated scans' tails were integrated (imu_gap_prior.hpp: imuFrameTail).
  const fast_lio::ImuFrameTailCounts & frameTailCounts() const { return frame_tail_counts_; }
  void setFrameTailImu(sensor_msgs::msg::Imu::ConstSharedPtr sample) { imu_after_end_ = std::move(sample); }
  const V3D & lastDeskewAcceleration() const { return acc_s_last; }
  const V3D & lastDeskewAngularVelocity() const { return angvel_last; }
  /// The prediction steps of the scan the last Process() propagated, in order and without a gap, for the export
  /// companion (export_imu_substep.hpp); none when it propagated nothing. The producer swaps them out for a
  /// buffer of its own, so nothing is copied.
  const fast_lio::fe::ScanImuCompound & exportSubsteps() const { return export_substeps_; }
  fast_lio::fe::ScanImuCompound & exportSubsteps() { return export_substeps_; }
  Eigen::Matrix<double, 23, 23>
  scanReadingProcessNoise(std::int64_t first_after = fast_lio::ScanImuBoundary::none,
                          std::int64_t last_at = std::numeric_limits<std::int64_t>::max()) const noexcept
  {
    Eigen::Matrix<double, 23, 23> q = Eigen::Matrix<double, 23, 23>::Zero();
    for (const auto & s : reading_substeps_) {
      q = (s.phi * q * s.phi.transpose()).eval();
      if (s.tEndNs > first_after && s.tEndNs <= last_at)
        q += s.qReading;
    }
    return 0.5 * (q + q.transpose());
  }
  int export_theta_cols = 0;  // columns of the companion's parameter layout
  fast_lio::ImuCoverageParams coverage_params;
  fast_lio::ImuCoverageResult coverage_result;
  // IMU-gap prior (imu_gap_prior.hpp): intervals longer than gap_params.min_gap_s inside the coverage limit are
  // bridged with the gyro average, a held velocity and an inflated P. gap_summary says what the last Process() call
  // bridged (empty unless it returned true).
  fast_lio::ImuGapPriorParams gap_params;
  fast_lio::ImuGapSummary gap_summary;

  double lastProcessedEnd() const { return scan_consumption_.lastEnd(); }
  std::int64_t initLastImuNs() const noexcept { return init_last_imu_ns_; }
  /// Whether the IMU-gap prior carries a scan with no IMU sample at all (gap_params.empty_scans): the filter is
  /// initialised, and the IMU silence up to the scan end is inside the coverage limit.
  bool bridgesEmptyScan(double lidar_end_time) const
  {
    if (!gap_params.enabled || !gap_params.empty_scans || imu_need_init_ || !last_imu_)
      return false;
    const double last_stamp = rclcpp::Time(last_imu_->header.stamp).seconds();
    const double silence = lidar_end_time - last_stamp;
    return last_stamp > 0.0 && std::isfinite(silence) && silence > 0.0 &&
           (!(coverage_params.max_gap_s > 0.0) || silence <= coverage_params.max_gap_s);
  }

  ofstream fout_imu;
  // When true, dump per-sample IMU (bias-corrected, as fed to the filter) to
  // Log/imu.txt: "t angvel(xyz) acc(xyz)". Mirrors laserMapping runtime_pos_log
  // so the raw IMU stream is available for offline drift/gravity analysis. Set by
  // laserMapping from the runtime_pos_log_enable param before the first Process().
  bool runtime_log_en = false;
  // Quasi-static init gate (2026-08-31, m20_0831): initializing gravity from a
  // WALKING accel mean tilted the world frame 6.5-7 deg for the entire run —
  // every later observation is frame-relative, nothing can re-level the map
  // post hoc (measured: plane-fit tilt 6.5 deg, residual Z RMS 4 cm). So the
  // init accumulator restarts until the sustained still window
  // (imu_static_init_gate.hpp) says the platform is still; after
  // init_still_timeout_s it initialises from the window it has, latches
  // initializationDegraded() and warns.
  double init_still_tol = 0.03;        // sqrt(tr(cov_acc))/|mean_acc| threshold
  double init_still_timeout_s = 20.0;  // initialise degraded after this
  fast_lio::ImuStaticInitParams init_static_params;
  bool initializationDegraded() const { return initialization_degraded_; }
  // While initialising, cov_acc and cov_gyr are the window's sample variances; from its end on they are the
  // white-noise densities cov_acc_scale and cov_gyr_scale, m^2/s^3 and rad^2/s, beside the bias walks cov_bias_acc
  // and cov_bias_gyr, m^2/s^5 and rad^2/s^3. The prediction integrates the walks as the continuous noises they are
  // (imu_exact_discretization.hpp); its white noise is the samples' own reading errors (the sampling model,
  // fast_lio::addSampledReadingNoise23()), each sample's covariance its message's or, where that states none, the
  // density over the sensor's nominal sample period (gyroSampleVariance(), accelSampleVariance()).
  V3D cov_acc;
  V3D cov_gyr;
  V3D cov_acc_scale;
  V3D cov_gyr_scale;
  V3D cov_bias_gyr;
  V3D cov_bias_acc;
  double init_ba_cov = 1.0e-3;  // (m/s^2)^2, initial accel bias prior variance P_ba(0)
  double first_lidar_time;

  // Magnitude of gravity in the raw IMU-message accel units (||mean_acc|| frozen after init). The filter's input
  // is the raw reading scaled by G_m_s2 / gravity_norm(), whatever unit the IMU reports in.
  double gravity_norm() const { return mean_acc.norm(); }
  /// The variance of one reading of the gyro, (rad/s)^2, and of the specific force, (m/s^2)^2 in the filter's
  /// units, per axis, where the sample states none (fast_lio::imuReadingCovariance()): the white-noise density over
  /// the nominal sample period, or the initialisation window's measured scatter where that is larger. The period is
  /// the sensor's, never the time to the next sample: a dropped sample does not make the next one noisier.
  V3D measuredGyroSampleVariance() const { return sample_variance_measured_ ? gyro_sample_variance_ : V3D::Zero(); }
  V3D measuredAccelSampleVariance() const { return sample_variance_measured_ ? accel_sample_variance_ : V3D::Zero(); }
  V3D gyroSampleVariance() const
  {
    return fast_lio::nominalReadingCovariance(cov_gyr_scale, kNominalImuPeriodS, measuredGyroSampleVariance())
      .diagonal();
  }
  V3D accelSampleVariance() const
  {
    return fast_lio::nominalReadingCovariance(cov_acc_scale, kNominalImuPeriodS, measuredAccelSampleVariance())
      .diagonal();
  }
  /// One sample as the prediction and the specific-force window read it: its stamp and its readings' covariances,
  /// the message's own where it states one (its accelerometer's in the IMU's raw units, scaled into the filter's,
  /// floored by the stationary initialisation window's measured scatter), the nominal ones otherwise.
  fast_lio::ImuSampleNoise sampleNoise(const sensor_msgs::msg::Imu & imu) const
  {
    const double scale = fast_lio::G_m_s2 / mean_acc.norm();
    const V3D measured_gyr = measuredGyroSampleVariance();
    const V3D measured_acc = measuredAccelSampleVariance();
    fast_lio::ImuSampleNoise sample;
    sample.stamp_ns = static_cast<std::int64_t>(imu.header.stamp.sec) * 1000000000LL + imu.header.stamp.nanosec;
    sample.gyro_cov = fast_lio::imuReadingCovariance(
      imu.angular_velocity_covariance,
      fast_lio::nominalReadingCovariance(cov_gyr_scale, kNominalImuPeriodS, measured_gyr),
      1.0,
      measured_gyr);
    sample.force_cov = fast_lio::imuReadingCovariance(
      imu.linear_acceleration_covariance,
      fast_lio::nominalReadingCovariance(cov_acc_scale, kNominalImuPeriodS, measured_acc),
      scale * scale,
      measured_acc);
    return sample;
  }
  /// The specific force since the gravity alignment's window started (imu_specific_force_window.hpp): every
  /// prediction step adds to it, an IMU gap restarts it, the end of initialisation starts it, and the scan thread
  /// closes it.
  fast_lio::ImuSpecificForceWindow & specificForceWindow() { return specific_force_window_; }
  const fast_lio::ImuSpecificForceWindow & specificForceWindow() const { return specific_force_window_; }
  /// The filter's updates since the last call move the window's part G of the covariance along. One the filter
  /// cannot express as a transition (esekf::takeUpdateTransition()) ends the window without a measurement.
  void followFilterUpdates(esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state)
  {
    if (!kf_state.updateTransitionPending())
      return;
    fast_lio::ImuSpecificForceWindow::StateMatrix transition;
    if (kf_state.takeUpdateTransition(transition))
      specific_force_window_.onFilterLinearStep(transition);
    else
      specific_force_window_.onFilterStepUnknown();
  }
  /// The window runs only where a closure can come of it (laserMapping: gravity_align_en with a window span).
  void set_specific_force_window_enabled(bool enabled) { specific_force_window_.setEnabled(enabled); }

  /// An update whose noise holds IMU noise the filter's prediction took too (the window's closure, the rate at
  /// rest): the split covariance intersection's with half weights (esekf::update_split()), from the prior P + G and
  /// the noise own + 2 shared (imu_specific_force_window.hpp). The window follows the filter's earlier updates
  /// first and bounds G after this one itself, so the filter's update transition is not the window's to follow.
  /// `persistent` is the residual's sensitivity S to the errors that persist across measurements (r = H e + S w + v,
  /// Cov(w) = I; SpecificForceClosure::persistent_structure), none of it in `own`.
  template<int MaxRows>
  bool dependentUpdate(esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                       int rows,
                       const Eigen::Matrix<double, MaxRows, 23> & H_x,
                       const Eigen::Matrix<double, MaxRows, 1> & residual,
                       const Eigen::Matrix<double, MaxRows, MaxRows> & own,
                       const Eigen::Matrix<double, MaxRows, MaxRows> & shared,
                       esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics * diagnostics = nullptr,
                       const Eigen::Matrix<double, MaxRows, 9> * persistent = nullptr,
                       double now_sec = -1.0,
                       const Eigen::Matrix<double, MaxRows, MaxRows> * tail_shared = nullptr,
                       double fixed_gamma = -1.0)
  {
    followFilterUpdates(kf_state);
    const double latest_time_sec =
      (std::isfinite(now_sec) && now_sec >= 0.0) ? now_sec : (last_lidar_end_time_ >= 0.0 ? last_lidar_end_time_ : 0.0);
    if (rows >= 1 && rows <= MaxRows && !shared.topLeftCorner(rows, rows).isZero(0.0) && step_pair_.tail.stamp_ns > 0)
      kf_state.noteMeasurementImuStamp(step_pair_.tail.stamp_ns);
    const auto & G = specific_force_window_.dependentCovariance();
    const double gamma =
      (std::isfinite(fixed_gamma) && fixed_gamma > 0.0 && fixed_gamma <= 1.0)
        ? fixed_gamma
        : kf_state.template optimalSplitGamma<MaxRows>(rows, H_x, own, shared, G, persistent, latest_time_sec);
    const Eigen::Matrix<double, MaxRows, MaxRows> noise = own + (1.0 + 1.0 / gamma) * shared;
    const fast_lio::ImuSpecificForceWindow::StateMatrix scaled_dependent = gamma * G;
    esekfom::esekf<state_ikfom, 12, input_ikfom>::LinearUpdateStep<MaxRows> step;
    if (!kf_state.template update_split<MaxRows>(rows,
                                                 H_x,
                                                 residual,
                                                 noise,
                                                 scaled_dependent,
                                                 step,
                                                 diagnostics,
                                                 persistent,
                                                 &shared,
                                                 latest_time_sec,
                                                 tail_shared))
      return false;
    fast_lio::ImuSpecificForceWindow::StateMatrix taken;
    kf_state.takeUpdateTransition(taken);
    specific_force_window_.onDependentUpdate(
      step.transition, step.gain.leftCols(rows), shared.topLeftCorner(rows, rows), gamma);
    return true;
  }
  /// A velocity written outside an update (engulf_release.hpp: the scan-hole clamp, a release), after the window has
  /// followed the filter's earlier updates: one whose error holds IMU noise the prediction took too is bounded with
  /// the window's G (fast_lio::applyVelocityAssignment()).
  void applyVelocityAssignment(esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                               const fast_lio::VelocityAssignment & assignment,
                               double now_sec = -1.0)
  {
    followFilterUpdates(kf_state);
    const double latest_time_sec =
      (std::isfinite(now_sec) && now_sec >= 0.0) ? now_sec : (last_lidar_end_time_ >= 0.0 ? last_lidar_end_time_ : 0.0);
    if (!assignment.shared.isZero(0.0) && step_pair_.tail.stamp_ns > 0)
      kf_state.noteMeasurementImuStamp(step_pair_.tail.stamp_ns);
    fast_lio::applyVelocityAssignment(kf_state, specific_force_window_, assignment, latest_time_sec);
  }
  /// World-frame IMU translation displacement p_world(t_i) - p_world(T) from the last propagated scan's exact deskew
  /// knots and constant-rate segment polynomials, where `offset_from_beg_s = t_i - t_scan_beg` (same coordinate as
  /// Pose6D::offset_time and PointType::curvature * 1e-3). Thread-safe read-only query, zero heap allocation.
  bool sampleWorldDisplacementFromScanStartOffset(double offset_from_beg_s, Eigen::Vector3d & delta_p) const
  {
    if (!has_scan_end_pose_ || !std::isfinite(offset_from_beg_s) || IMUpose.size() < 2 ||
        knot_segments_.size() != IMUpose.size()) {
      return false;
    }
    if (offset_from_beg_s < IMUpose.front().offset_time) {
      return false;
    }
    const std::size_t n_seg = IMUpose.size() - 1;
    const auto it =
      std::lower_bound(IMUpose.begin() + 1, IMUpose.end(), offset_from_beg_s, [](const Pose6D & knot, double t) {
        return knot.offset_time < t;
      });
    const std::size_t tail_idx = it == IMUpose.end() ? n_seg : static_cast<std::size_t>(it - IMUpose.begin());
    const std::size_t seg_idx = tail_idx - 1;
    const Pose6D & head = IMUpose[seg_idx];
    const Eigen::Vector3d seg_pos(head.pos[0], head.pos[1], head.pos[2]);
    const Eigen::Vector3d seg_vel(head.vel[0], head.vel[1], head.vel[2]);
    const double dt_i = offset_from_beg_s - head.offset_time;
    delta_p = (seg_pos + knot_segments_[seg_idx + 1].displacement(dt_i, seg_vel)) - scan_end_pos_world_;
    return delta_p.allFinite();
  }
  /// World-frame IMU translation displacement p_world(t_i) - p_world(T) parameterized by `offset_from_end_s = t_i - T`
  /// (typically <= 0), allowing Stage 3 to recover the pure optical lever S(t_i) q_{I,i} = p'_{I,i} - R_T^T delta_p.
  bool sampleWorldDisplacementToEnd(double offset_from_end_s, Eigen::Vector3d & delta_p) const
  {
    if (!has_scan_end_pose_ || !std::isfinite(offset_from_end_s)) {
      return false;
    }
    return sampleWorldDisplacementFromScanStartOffset(scan_end_offset_s_ + offset_from_end_s, delta_p);
  }
  double lastScanDurationSec() const { return has_scan_end_pose_ ? scan_end_offset_s_ : 0.0; }
  /// What the last Process() propagated, for the scan's shared pose error (scan_coherent_pose_noise.hpp).
  const fast_lio::ScanDeskewSummary & scanDeskew() const { return scan_deskew_; }
  /// The white-noise density the last Process()'s samples amount to, per axis: over the scan's steps a sample weighs
  /// its support m_i (half of each step that reads it, within the scan), and its reading's variance Sigma_i stands for
  /// a density m_i Sigma_i; the largest of those, by the largest eigenvalue of each Sigma_i. Samples at the nominal
  /// period give the configured density, samples 50 ms apart ten times it.
  V3D scanEffectiveGyrPsd() const { return V3D::Constant(scan_support_.effective(&SampleSupport::gyro)); }
  V3D scanEffectiveAccPsd() const { return V3D::Constant(scan_support_.effective(&SampleSupport::accel)); }
#ifdef FASTLIO_TEST_HOOKS
  const M3D & lidarRotationForTest() const { return Lidar_R_wrt_IMU; }
  const V3D & lidarTranslationForTest() const { return Lidar_T_wrt_IMU; }
#endif

private:
  // The IMU period the configurations are written for, s: it turns a density into a single sample's variance.
  static constexpr double kNominalImuPeriodS = 0.005;
  // The gyro bias variance of a start in motion, (rad/s)^2, unless the window's own scatter is larger.
  static constexpr double kDegradedGyroBiasVariance = 0.0001;
  /// P_bg0: the error of the window's gyro mean as the bias at the window's end. The rate noise averages over
  /// the window, the bias walks across it (a third of its walk over the span is left at the end), and the
  /// samples scatter about their mean.
  V3D initialGyroBiasVariance(std::size_t samples) const
  {
    const auto count = static_cast<double>(samples);
    const double span = std::max(init_last_imu_stamp_ - init_first_imu_stamp_, count * kNominalImuPeriodS);
    return cov_gyr_scale / span + span / 3.0 * cov_bias_gyr + cov_gyr / count;
  }
  // The initialisation window is done: from here on the noise is the configured densities, and the specific-force
  // window starts at rest. A start in motion knows the gyro bias no better than kDegradedGyroBiasVariance or its
  // window's scatter, and the velocity the window would start with not at all.
  // The window reads no sample the initialisation read: the gyro bias and the levelling came from those.
  void finishInitialization(esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state, bool degraded)
  {
    if (degraded) {
      auto P = kf_state.get_P();
      P.block<3, 3>(15, 15).diagonal() = cov_gyr.cwiseMax(kDegradedGyroBiasVariance);
      kf_state.change_P(P);
    }
    const double scale = fast_lio::G_m_s2 / mean_acc.norm();
    gyro_sample_variance_ = cov_gyr;
    accel_sample_variance_ = cov_acc * (scale * scale);
    sample_variance_measured_ = true;
    imu_need_init_ = false;
    cov_acc = cov_acc_scale;
    cov_gyr = cov_gyr_scale;
    kf_state.restartUpdateTransition();
    specific_force_window_.reset();
    specific_force_window_.setSampleWatermark(init_last_imu_ns_);
    specific_force_window_.restart(degraded ? fast_lio::SpecificForceEdge{} : fast_lio::restingEdge());
  }
  // The pair the next steps integrate: which samples they read, for the specific-force window, and their change per
  // second, for the quadrature remainder (imu_exact_discretization.hpp); over no span (a bridged input) the input
  // does not change.
  void noteSamplePair(const sensor_msgs::msg::Imu & head, const sensor_msgs::msg::Imu & tail, double span)
  {
    step_pair_.head = sampleNoise(head);
    step_pair_.tail = sampleNoise(tail);
    pair_hold_s_ = 1e-9 * static_cast<double>(step_pair_.tail.stamp_ns - step_pair_.head.stamp_ns);
    pair_prior_hold_s_ = 0.0;
    step_rate_slope_.setZero();
    step_force_slope_.setZero();
    if (!(span > 0.0))
      return;
    const auto & w0 = head.angular_velocity;
    const auto & w1 = tail.angular_velocity;
    const auto & a0 = head.linear_acceleration;
    const auto & a1 = tail.linear_acceleration;
    step_rate_slope_ = V3D(w1.x - w0.x, w1.y - w0.y, w1.z - w0.z) / span;
    step_force_slope_ = V3D(a1.x - a0.x, a1.y - a0.y, a1.z - a0.z) * (fast_lio::G_m_s2 / mean_acc.norm() / span);
  }
  // A held input: the same pair, the input not changing over the steps it is held for.
  void holdSampleInput()
  {
    step_rate_slope_.setZero();
    step_force_slope_.setZero();
  }
  // The covariance a step over dt charges for the held gyro input's own error, the mean of its pair's readings:
  // what the steps of the pair's hold add up to, bounded per step (fast_lio::addSampledReadingNoise23()).
  M3D heldGyroReadingCovariance(double dt) const
  {
    return 0.5 * sampleHold(dt) * (step_pair_.head.gyro_cov + step_pair_.tail.gyro_cov);
  }
  // T_g / h: the time the pair's input is held over all its steps, per the step's own.
  double sampleHold(double dt) const { return dt > 0.0 ? std::max(pair_hold_s_, dt) / dt : 1.0; }
  fast_lio::ImuSpecificForceWindow specific_force_window_;
  fast_lio::ScanDeskewSummary scan_deskew_;
  // A sample's support within the scan, m_i, and its reading's largest variances.
  struct SampleSupport
  {
    std::int64_t stamp_ns = 0;
    double support = 0.0;  // s
    double gyro = 0.0;     // (rad/s)^2
    double accel = 0.0;    // (m/s^2)^2
  };
  // The scan's samples by their support: the two the last step read, still open, and the largest m_i Sigma_i of
  // those no later step reads.
  struct ScanSampleSupport
  {
    SampleSupport open[2];
    int open_count = 0;
    double gyro_closed = 0.0;
    double accel_closed = 0.0;

    // A step of length h reads each of its pair's samples for h / 2 (the whole step for a pair of one sample); a
    // gap step reads no specific force.
    void step(const fast_lio::ImuSamplePair & pair, double h, bool reads_force)
    {
      if (!(h > 0.0))
        return;
      const fast_lio::ImuSampleNoise * reads[2] = {&pair.head, &pair.tail};
      const int count = pair.head.stamp_ns == pair.tail.stamp_ns ? 1 : 2;
      SampleSupport next[2];
      for (int i = 0; i < count; ++i) {
        next[i].stamp_ns = reads[i]->stamp_ns;
        next[i].support = (count == 1 ? 1.0 : 0.5) * h;
        next[i].gyro = fast_lio::largestVariance(reads[i]->gyro_cov);
        next[i].accel = reads_force ? fast_lio::largestVariance(reads[i]->force_cov) : 0.0;
        for (int j = 0; j < open_count; ++j) {
          if (open[j].stamp_ns == next[i].stamp_ns) {
            next[i].support += open[j].support;
            next[i].accel = std::max(next[i].accel, open[j].accel);
          }
        }
      }
      for (int j = 0; j < open_count; ++j) {
        if (open[j].stamp_ns != pair.head.stamp_ns && open[j].stamp_ns != pair.tail.stamp_ns)
          close(open[j]);
      }
      for (int i = 0; i < count; ++i)
        open[i] = next[i];
      open_count = count;
    }
    void close(const SampleSupport & sample)
    {
      gyro_closed = std::max(gyro_closed, sample.support * sample.gyro);
      accel_closed = std::max(accel_closed, sample.support * sample.accel);
    }
    double effective(double SampleSupport::* variance) const
    {
      double largest = variance == &SampleSupport::gyro ? gyro_closed : accel_closed;
      for (int j = 0; j < open_count; ++j)
        largest = std::max(largest, open[j].support * (open[j].*variance));
      return largest;
    }
  };
  ScanSampleSupport scan_support_;
  fast_lio::ImuSamplePair step_pair_;   // the samples the step's input is the mean of
  double pair_hold_s_ = 0.0;            // s, the time their mean is held over all the steps that read it
  double pair_prior_hold_s_ = 0.0;      // s, hold time of step_pair_ already charged across previous scans
  V3D step_rate_slope_ = V3D::Zero();   // rad/s^2
  V3D step_force_slope_ = V3D::Zero();  // m/s^3
  V3D gyro_sample_variance_ = V3D::Zero();
  V3D accel_sample_variance_ = V3D::Zero();  // (m/s^2)^2, the filter's units
  bool sample_variance_measured_ = false;
  double init_first_imu_stamp_ = 0.0;
  double init_last_imu_stamp_ = 0.0;
  std::int64_t init_last_imu_ns_ = std::numeric_limits<std::int64_t>::min();
  fast_lio::ScanHistoryAction
  prepareHistoryCloud(const MeasureGroup & meas, PointCloudXYZI::Ptr & history_cloud, fast_lio::ProcessAudit * audit);
  bool hasValidFrameTailImu(double & stamp) const
  {
    if (!validImuForConsumption(imu_after_end_))
      return false;
    stamp = rclcpp::Time(imu_after_end_->header.stamp).seconds();
    return true;
  }
  // Discard only the invalid initialization window. In particular, keep the
  // consumed-scan guard and the initialization attempt clock.
  void discardInitializationWindow()
  {
    init_static_gate_.reset();
    b_first_frame_ = true;
    init_iter_num = 0;
    mean_acc.setZero();
    mean_gyr.setZero();
    cov_acc.setZero();
    cov_gyr.setZero();
  }
  fast_lio::ImuProcessOutcome
  IMU_init(const MeasureGroup & meas, esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state, std::size_t & N);
  void UndistortPcl(const MeasureGroup & meas,
                    esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                    PointCloudXYZI & pcl_in_out,
                    const PointCloudXYZI & working_cloud);
  template<typename GapInput, typename CloseGap>
  void integrateFrameTail(const MeasureGroup & meas,
                          const sensor_msgs::msg::Imu::ConstSharedPtr & head,
                          double imu_end_time,
                          double prop_time,
                          esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                          input_ikfom & in,
                          bool held_gap,
                          bool saw_new_pair,
                          const GapInput & gap_input,
                          const CloseGap & close_gap,
                          double & gap_run,
                          double & gap_interval);
  // Appends a deskew knot at the filter's state, ended by the last step's motion.
  void pushKnot(double offset, const V3D & acc, const V3D & gyr, const state_ikfom & state)
  {
    IMUpose.push_back(set_pose6d(offset, acc, gyr, state.vel, state.pos, state.rot.toRotationMatrix()));
    knot_segments_.push_back(last_step_segment_);
  }
  // What Process() reports of one scan starts empty, whichever way the scan ends.
  void beginScanReport()
  {
    gap_summary = fast_lio::ImuGapSummary{};
    scan_deskew_ = fast_lio::ScanDeskewSummary{};
    scan_support_ = ScanSampleSupport{};
    has_scan_end_pose_ = false;
    specific_force_window_.openScan();
    export_substeps_.substeps.clear();
    reading_substeps_.clear();
    export_substeps_.tStartNs = export_cursor_ns_ = fast_lio::exportStampNs(last_lidar_end_time_);
  }
  // The scan's per-step records, sized for its step bound so that steady-state scans do not reallocate.
  void reserveScanScratch(std::size_t step_bound)
  {
    IMUpose.reserve(step_bound);
    knot_segments_.reserve(step_bound);
    export_substeps_.substeps.reserve(step_bound);
    reading_substeps_.reserve(step_bound);
  }
  // One prediction step of the filter, from `begin` to `end`, in closed form (imu_exact_discretization.hpp). Every
  // propagation of a scan goes through here, so the filter, the export companion's records, the specific-force
  // window and the scan's deskew summary all take the one step. A gap step (imu_gap_prior.hpp) holds the world
  // velocity and turns the attitude at the input's rate; it reads no specific force. A projected gap step's rate is
  // the held reading's part about gravity (fast_lio::projectedGapRate(), at this state): its transition takes the
  // rate's derivatives over the attitude, the gyro bias and the gravity, and its noise the held reading's own error
  // and the bias's walk. The state is read in place and written in place: the step allocates nothing.
  void predictStep(esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                   double begin,
                   double end,
                   double dt,
                   const input_ikfom & in,
                   bool gap = false,
                   const fast_lio::ProjectedGapRate * projected = nullptr)
  {
    integration_ledger_.observe(begin, end);
    followFilterUpdates(kf_state);
    const state_ikfom & before = kf_state.get_x();
    fast_lio::ImuStepInput step_in;
    step_in.h = dt;
    step_in.rotation = before.rot.toRotationMatrix();
    step_in.rate = V3D(in.gyro) - before.bg;
    S2 gravity_direction = before.grav;
    const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
    gravity_direction.S2_Mx(step_in.gravity_tangent, no_step);
    const V3D gravity = gravity_direction.get_vect();
    const fast_lio::ImuContinuousPsd psd{cov_gyr, cov_acc, cov_bias_gyr, cov_bias_acc};
    // The white noise is the samples' own, by the sampling model; the biases' walks are continuous.
    const fast_lio::ImuContinuousPsd walks{V3D::Zero(), V3D::Zero(), cov_bias_gyr, cov_bias_acc};
    fast_lio::ImuNominalStep nominal;
    if (gap) {
      const fast_lio::GapRateDerivatives held;
      const fast_lio::GapRateDerivatives & rate = projected != nullptr ? projected->derivatives : held;
      if (projected != nullptr)
        step_in.rate = projected->rate;
      const M3D reading_map = projected != nullptr ? projected->reading_map : M3D(M3D::Identity());
      const M3D reading_cov = heldGyroReadingCovariance(dt);
      fast_lio::fillExactGapTransition23(step_in, rate, step_.phi);
      fast_lio::fillExactHeldGapNoise23(
        step_in, fast_lio::ImuContinuousPsd{}, rate, reading_map, reading_cov, step_qd_reading_);
      fast_lio::fillExactHeldGapNoise23(step_in, walks, rate, reading_map, reading_cov, step_.qd);
      nominal = fast_lio::propagateExactGapNominal(step_in, before.pos, before.vel);
    } else {
      step_in.specific_force = V3D(in.acc) - before.ba;
      step_in.rate_change = step_rate_slope_ * dt;
      step_in.force_change = step_force_slope_ * dt;
      fast_lio::fillExactImuTransition23(step_in, step_.phi);
      fast_lio::fillExactImuNoise23(step_in, walks, step_.qd);
      step_qd_reading_.setZero();
      fast_lio::addSampledReadingNoise23(step_.phi,
                                         step_pair_.head.gyro_cov + step_pair_.tail.gyro_cov,
                                         step_pair_.head.force_cov + step_pair_.tail.force_cov,
                                         sampleHold(dt),
                                         step_qd_reading_);
      step_.qd += step_qd_reading_;
      nominal = fast_lio::propagateExactImuNominal(step_in, before.pos, before.vel, gravity);
    }
    // One qd for the covariance, the window's G and the export companion's record. The earliest raw sample the step
    // reads is its pair's head (earliest_raw_sample_ns = step_pair_.head.stamp_ns). Continuous Brownian bias random
    // walk on (t_0, t_0 + dt] is independent of the raw endpoint reading at t_0, so cross-budget only step_qd_reading_.
    const std::int64_t earliest_raw_sample_ns = step_pair_.head.stamp_ns;
    const auto q_cb = kf_state.consumeSampleFeedbackCrossBudget(earliest_raw_sample_ns, step_qd_reading_, step_.phi);
    step_.qd += q_cb;
    reading_substeps_.push_back(ReadingSubstepRecord{fast_lio::exportStampNs(end), step_.phi, step_qd_reading_ + q_cb});
    scan_support_.step(step_pair_, dt, !gap);
    if (gap) {
      specific_force_window_.onGapStep(step_pair_);
      scan_deskew_.addGapStep(psd.gyr, step_in.rate, dt, step_in.rotation.transpose() * gravity);
      last_step_segment_ = fast_lio::DeskewSegment{};
    } else {
      specific_force_window_.accumulateSubstep(
        step_in, step_pair_, V3D(in.gyro), V3D(in.acc), psd, step_.phi, step_.qd);
      scan_deskew_.addStep(psd.gyr, step_in.rate, dt, step_in.specific_force);
      last_step_segment_ = fast_lio::DeskewSegment(step_in.rotation, step_in.rate, step_in.specific_force, gravity);
    }
    SO3 next_rot = before.rot;
    next_rot.boxplus(nominal.turn);
    kf_state.predict_exact_imu_step(nominal.position, next_rot, nominal.velocity, step_.phi, step_.qd, dt);
    const state_ikfom & state = kf_state.get_x();
    const fast_lio::ExportStepEnd step_end{state.pos, state.rot, state.vel, V3D(in.gyro) - state.bg};
    fast_lio::stageExportSubstep(export_substeps_,
                                 export_cursor_ns_,
                                 fast_lio::exportStampNs(end),
                                 kf_state.predict_transition(),
                                 kf_state.predict_step_noise(),
                                 step_end,
                                 export_theta_cols);
  }
  // The step being taken, kept as a member so the step allocates nothing on the stack's behalf either.
  fast_lio::ExactImuStep23 step_;
  fast_lio::ExactImuStep23::Matrix step_qd_reading_ = fast_lio::ExactImuStep23::Matrix::Zero();
  // A deskew segment's motion folded into the scan-end frame (UndistortPcl): the point at dt after the segment's
  // head knot is (A0 + sin A1 + vers A2) P + d0 + sin d1 + vers d2 + U + V dt + dt^2 (acc + dt (c2 jerk + dt c3 snap)).
  struct SegmentFold
  {
    M3D A0, A1, A2;
    V3D d0, d1, d2, U, V, acc, jerk, snap;
    double head_t = 0.0;   // s after the scan's start, the head knot's
    double w = 0.0;        // rad/s, the segment's turn rate
    double rate_sq = 0.0;  // (rad/s)^2, of the step that ended its tail knot
  };
  // The scan scratch: kept from scan to scan, so that a scan no larger than an earlier one allocates nothing.
  std::vector<sensor_msgs::msg::Imu::ConstSharedPtr> scan_imu_;
  std::vector<double> imu_stamps_;
  std::vector<SegmentFold, Eigen::aligned_allocator<SegmentFold>> deskew_fold_;
  std::vector<int> seg_of_;
  // The motion the last step ended a deskew knot with.
  fast_lio::DeskewSegment last_step_segment_;
  std::vector<fast_lio::DeskewSegment> knot_segments_;
  V3D scan_end_pos_world_ = V3D::Zero();
  double scan_end_offset_s_ = 0.0;
  bool has_scan_end_pose_ = false;
  struct ReadingSubstepRecord
  {
    std::int64_t tEndNs = 0;
    Eigen::Matrix<double, 23, 23> phi = Eigen::Matrix<double, 23, 23>::Identity();
    Eigen::Matrix<double, 23, 23> qReading = Eigen::Matrix<double, 23, 23>::Zero();
  };
  std::vector<ReadingSubstepRecord> reading_substeps_;
  fast_lio::fe::ScanImuCompound export_substeps_;
  std::int64_t export_cursor_ns_ = 0;  // the stamp export_substeps_ reaches

  PointCloudXYZI::Ptr cur_pcl_un_;
  // sensor_msgs::ImuConstPtr last_imu_;
  sensor_msgs::msg::Imu::ConstSharedPtr last_imu_;
  sensor_msgs::msg::Imu::ConstSharedPtr imu_after_end_;
  deque<sensor_msgs::msg::Imu::ConstSharedPtr> v_imu_;
  vector<Pose6D> IMUpose;
  vector<M3D> v_rot_pcl_;
  M3D Lidar_R_wrt_IMU;
  V3D Lidar_T_wrt_IMU;
  V3D mean_acc;
  V3D mean_gyr;
  V3D angvel_last;
  V3D acc_s_last;
  double start_timestamp_;
  double initialization_attempt_start_ = 0.0;
  bool has_initialization_attempt_start_ = false;
  fast_lio::ImuStaticInitGate init_static_gate_;
  // Process-lifetime latch: Reset() starts another attempt but never clears this report.
  bool initialization_degraded_ = false;
  double last_lidar_end_time_ = -1.0;
  fast_lio::ScanConsumption scan_consumption_;
  ProcessStatus last_status_ = ProcessStatus::kRejected;
  fast_lio::ImuProcessOutcome last_outcome_;
  fast_lio::ImuIntegrationLedger integration_ledger_;
  std::uint64_t stale_output_reuse_count_ = 0;
  fast_lio::ImuFrameTailCounts frame_tail_counts_;
  std::size_t init_iter_num = 0;
  bool b_first_frame_ = true;
  bool imu_need_init_ = true;
};

ImuProcess::ImuProcess() : b_first_frame_(true), imu_need_init_(true), start_timestamp_(-1)
{
  init_iter_num = 0;
  // Densities until the node configures them: 0.1 (m/s^2)^2, (rad/s)^2 and 1e-4 for the biases per 5 ms sample.
  cov_acc = cov_acc_scale = V3D(5.0e-4, 5.0e-4, 5.0e-4);
  cov_gyr = cov_gyr_scale = V3D(5.0e-4, 5.0e-4, 5.0e-4);
  cov_bias_gyr = V3D(5.0e-7, 5.0e-7, 5.0e-7);
  cov_bias_acc = V3D(5.0e-7, 5.0e-7, 5.0e-7);
  mean_acc = V3D(0, 0, -1.0);
  mean_gyr = V3D(0, 0, 0);
  angvel_last = Zero3d;
  acc_s_last = Zero3d;
  Lidar_T_wrt_IMU = Zero3d;
  Lidar_R_wrt_IMU = Eye3d;
  reading_substeps_.reserve(64);
  last_imu_ = std::make_shared<sensor_msgs::msg::Imu>();
}

ImuProcess::~ImuProcess() {}

void ImuProcess::Reset()
{
  // ROS_WARN("Reset ImuProcess");
  mean_acc = V3D(0, 0, -1.0);
  mean_gyr = V3D(0, 0, 0);
  angvel_last = Zero3d;
  imu_need_init_ = true;
  start_timestamp_ = -1;
  initialization_attempt_start_ = 0.0;
  has_initialization_attempt_start_ = false;
  init_iter_num = 0;
  v_imu_.clear();
  IMUpose.clear();
  knot_segments_.clear();
  reading_substeps_.clear();
  scan_end_pos_world_.setZero();
  scan_end_offset_s_ = 0.0;
  has_scan_end_pose_ = false;
  last_imu_ = std::make_shared<sensor_msgs::msg::Imu>();
  cur_pcl_un_ = PointCloudXYZI{}.makeShared();
  last_lidar_end_time_ = -1.0;
  scan_consumption_.reset();
  last_status_ = ProcessStatus::kRejected;
  last_outcome_ = {};
  integration_ledger_ = {};
  stale_output_reuse_count_ = 0;
  frame_tail_counts_ = {};
  b_first_frame_ = true;
  init_first_imu_stamp_ = 0.0;
  init_last_imu_stamp_ = 0.0;
  init_last_imu_ns_ = std::numeric_limits<std::int64_t>::min();
  init_static_gate_.reset();
  acc_s_last = Zero3d;
}

void ImuProcess::set_extrinsic(const MD(4, 4) & T)
{
  Lidar_T_wrt_IMU = T.block<3, 1>(0, 3);
  Lidar_R_wrt_IMU = T.block<3, 3>(0, 0);
}

void ImuProcess::set_extrinsic(const V3D & transl)
{
  Lidar_T_wrt_IMU = transl;
  Lidar_R_wrt_IMU.setIdentity();
}

void ImuProcess::set_extrinsic(const V3D & transl, const M3D & rot)
{
  Lidar_T_wrt_IMU = transl;
  Lidar_R_wrt_IMU = rot;
}

void ImuProcess::set_gyr_cov(const V3D & scaler)
{
  cov_gyr_scale = scaler;
}

void ImuProcess::set_acc_cov(const V3D & scaler)
{
  cov_acc_scale = scaler;
}

void ImuProcess::set_gyr_bias_cov(const V3D & b_g)
{
  cov_bias_gyr = b_g;
}

void ImuProcess::set_acc_bias_cov(const V3D & b_a)
{
  cov_bias_acc = b_a;
}

void ImuProcess::set_init_ba_cov(double variance)
{
  if (std::isfinite(variance) && variance >= 0.0)
    init_ba_cov = variance;
}

fast_lio::ImuProcessOutcome ImuProcess::IMU_init(const MeasureGroup & meas,
                                                 esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                                                 std::size_t & N)
{
  /** 1. initializing the gravity, gyro bias, acc and gyro covariance
   ** 2. normalize the acceleration measurenments to unit gravity **/

  V3D cur_acc, cur_gyr;

  if (b_first_frame_) {
    // A new statistics window is not a new startup attempt. In particular,
    // retain the timeout origin and the consumed-scan cursor across retries.
    discardInitializationWindow();
    N = 0;
    b_first_frame_ = false;
    first_lidar_time = meas.lidar_beg_time;
    init_first_imu_stamp_ = get_time_sec(meas.imu.front()->header.stamp);
  }
  init_last_imu_stamp_ = get_time_sec(meas.imu.back()->header.stamp);
  init_last_imu_ns_ =
    static_cast<std::int64_t>(meas.imu.back()->header.stamp.sec) * 1000000000LL + meas.imu.back()->header.stamp.nanosec;

  for (const auto & imu : meas.imu) {
    const auto & imu_acc = imu->linear_acceleration;
    const auto & gyr_acc = imu->angular_velocity;
    cur_acc << imu_acc.x, imu_acc.y, imu_acc.z;
    cur_gyr << gyr_acc.x, gyr_acc.y, gyr_acc.z;

    ++N;  // inclusive sample count for both independent vector statistics
    fast_lio::updatePopulationMoments(cur_acc, N, mean_acc, cov_acc);
    fast_lio::updatePopulationMoments(cur_gyr, N, mean_gyr, cov_gyr);
  }
  // Finite components alone do not make a usable gravity direction. Reject
  // zero/cancelling/tiny means before quaternion construction or normalization.
  if (!fast_lio::validInitializationMean(mean_acc, mean_gyr) || !cov_acc.allFinite() || !cov_gyr.allFinite() ||
      !std::isfinite(cov_acc.sum()) || !std::isfinite(cov_gyr.sum()))
    return {fast_lio::ImuDisposition::kCommitted, fast_lio::ImuProcessReason::kInitializationInvalidMean};
  state_ikfom init_state = kf_state.get_x();

  // Gravity alignment: rotate world frame so Z-axis aligns with gravity.
  // This prevents gravity-accelerometer bias coupling instability when
  // IMU is mounted at a tilt angle relative to the horizon.
  Eigen::Quaterniond gravity_align = Eigen::Quaterniond::FromTwoVectors(mean_acc, Eigen::Vector3d::UnitZ());
  V3D aligned_acc = gravity_align * mean_acc;

  init_state.rot = SO3(gravity_align);
  init_state.grav = S2(-aligned_acc / aligned_acc.norm() * fast_lio::G_m_s2);
  // get_f subtracts bg directly from the incoming IMU/body-frame gyro.
  // Gravity alignment changes the world orientation, not the gyro input frame.
  init_state.bg = mean_gyr;
  init_state.offset_T_L_I = Lidar_T_wrt_IMU;
  init_state.offset_R_L_I = Lidar_R_wrt_IMU;

  esekfom::esekf<state_ikfom, 12, input_ikfom>::cov init_P = kf_state.get_P();
  init_P.setIdentity();
  init_P(6, 6) = init_P(7, 7) = init_P(8, 8) = 0.00001;
  init_P(9, 9) = init_P(10, 10) = init_P(11, 11) = 0.00001;
  init_P.block<3, 3>(15, 15).diagonal() = initialGyroBiasVariance(N);
  init_P(18, 18) = init_P(19, 19) = init_P(20, 20) = init_ba_cov;
  // Until a scan seeds the local map the frame is the one this state lays down: its vertical is the gravity
  // itself, which so carries no uncertainty of its own, and what the accelerometer mean left in the levelling
  // shows as roll and pitch. The seeding scan then defines the odometry frame by its own pose, and that
  // uncertainty becomes the gravity's (seed_frame_covariance.hpp).
  init_P(21, 21) = init_P(22, 22) = 0.0;
  // The frame's origin is where the platform starts and its heading the one it starts with. Those four
  // coordinates are the frame's definition and carry no error; nothing can observe them, and a variance given to
  // them would be a statement about nothing.
  init_P.block<3, 3>(0, 0).setZero();
  // Roll and pitch are what the accelerometer mean above levelled them to: its bias across the vertical stays in
  // them, tied to the bias, and so does the mean's own error. The samples of a window in motion do not average
  // out, so the mean is taken to be known no better than they spread. The tilt has no component about the
  // vertical: the heading's variance is zero.
  const V3D up = mean_acc.normalized();
  const fast_lio::LevelledTilt levelled =
    fast_lio::levelledTilt(up, init_P(18, 18), cov_acc / mean_acc.squaredNorm(), fast_lio::G_m_s2);
  init_P.block<3, 3>(3, 3) = levelled.tilt;
  init_P.block<3, 3>(3, 18) = levelled.tilt_bias;
  init_P.block<3, 3>(18, 3) = levelled.tilt_bias.transpose();
  if (!fast_lio::finiteInitializationState(init_state) || !init_P.allFinite())
    return {fast_lio::ImuDisposition::kCommitted, fast_lio::ImuProcessReason::kInitializationInvalidState};
  kf_state.change_x(init_state);
  kf_state.change_P(init_P);
  last_imu_ = meas.imu.back();
  return {fast_lio::ImuDisposition::kCommitted, fast_lio::ImuProcessReason::kInitializationAccumulated};
}

template<typename GapInput, typename CloseGap>
void ImuProcess::integrateFrameTail(const MeasureGroup & meas,
                                    const sensor_msgs::msg::Imu::ConstSharedPtr & head,
                                    double imu_end_time,
                                    double prop_time,
                                    esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                                    input_ikfom & in,
                                    bool held_gap,
                                    bool saw_new_pair,
                                    const GapInput & gap_input,
                                    const CloseGap & close_gap,
                                    double & gap_run,
                                    double & gap_interval)
{
  const double pcl_beg_time = meas.lidar_beg_time;
  const double pcl_end_time = meas.lidar_end_time;
  // A short advancing scan can contain only duplicate old IMU samples.
  // They were already integrated up to last_lidar_end_time_; never integrate
  // that old interval a second time while extrapolating to this scan's end.
  const auto & after_end = imu_after_end_;
  const fast_lio::ImuFrameTail frame_tail =
    fast_lio::imuFrameTail(prop_time,
                           imu_end_time,
                           pcl_end_time,
                           static_cast<bool>(after_end),
                           after_end ? rclcpp::Time(after_end->header.stamp).seconds() : 0.0,
                           gap_params);
  fast_lio::countImuFrameTail(&frame_tail_counts_, frame_tail);
  double dt = frame_tail.dt;
  // The filter's state as each step leaves it: read in place, never copied (a copy allocates).
  const state_ikfom & imu_state = kf_state.get_x();
  holdSampleInput();
  if (frame_tail.bracketed) {
    // The scan end lies inside the interval from the last sample to the next one: integrate the tail with that pair
    // exactly as the loop above integrates a pair. The next scan integrates the rest of the interval from its head
    // with the same pair, so the rotation up to the next sample does not depend on where the scan ended.
    V3D angvel_avr, acc_avr;
    angvel_avr << 0.5 * (head->angular_velocity.x + after_end->angular_velocity.x),
      0.5 * (head->angular_velocity.y + after_end->angular_velocity.y),
      0.5 * (head->angular_velocity.z + after_end->angular_velocity.z);
    acc_avr << 0.5 * (head->linear_acceleration.x + after_end->linear_acceleration.x),
      0.5 * (head->linear_acceleration.y + after_end->linear_acceleration.y),
      0.5 * (head->linear_acceleration.z + after_end->linear_acceleration.z);
    acc_avr = acc_avr * fast_lio::G_m_s2 / mean_acc.norm();
    noteSamplePair(*head, *after_end, frame_tail.gap ? 0.0 : frame_tail.interval);
    if (frame_tail.gap) {
      in = gap_input(angvel_avr);
      predictStep(kf_state, frame_tail.begin, pcl_end_time, dt, in, true);
      gap_run += dt;
      gap_interval = std::max(gap_interval, frame_tail.interval);
      close_gap();
      acc_s_last = Zero3d;
    } else {
      close_gap();
      in.acc = acc_avr;
      in.gyro = angvel_avr;
      predictStep(kf_state, frame_tail.begin, pcl_end_time, dt, in);
      acc_s_last = imu_state.rot * (acc_avr - imu_state.ba) + imu_state.grav.get_vect();
    }
    angvel_last = angvel_avr - imu_state.bg;
    // A knot at the scan end: the points after the last sample are deskewed with this pair's motion, and a point
    // stamped at the scan end lands on the frame-end pose.
    pushKnot(pcl_end_time - pcl_beg_time, acc_s_last, angvel_last, imu_state);
    pair_prior_hold_s_ = std::max(0.0, dt);
  } else if (frame_tail.gap) {
    // No usable sample after the scan end: the last pair's input is held to it (imuFrameTail).
    // When consecutive empty scans reuse the same pair without new samples, charge the exact quadratic
    // increment (2 * T_prev + dt) * dt so cumulative held-pair variance covers (T_prev + dt)^2.
    if (!saw_new_pair && dt > 0.0)
      pair_hold_s_ = 2.0 * pair_prior_hold_s_ + dt;
    // The IMU stops before the scan ends: hold the velocity to the end as well, carry on only the rotation about
    // gravity (imu_gap_prior.hpp: projectedGapRate), and give the points past the last sample a deskew pose that
    // moves the way the state did. The rate is a function of the state, and the step differentiates it as one.
    S2 gravity_direction = imu_state.grav;
    Eigen::Matrix<double, 3, 2> gravity_tangent;
    const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
    gravity_direction.S2_Mx(gravity_tangent, no_step);
    const fast_lio::ProjectedGapRate projected = fast_lio::projectedGapRate(
      V3D(in.gyro), imu_state.bg, imu_state.rot.toRotationMatrix(), imu_state.grav.get_vect(), gravity_tangent);
    const V3D gyro_last = projected.valid ? V3D(projected.rate + imu_state.bg) : V3D(in.gyro);
    in = gap_input(gyro_last);
    predictStep(kf_state, prop_time, pcl_end_time, dt, in, true, projected.valid ? &projected : nullptr);
    gap_run += dt;
    gap_interval = std::max(gap_interval, pcl_end_time - imu_end_time);
    close_gap();
    angvel_last = gyro_last - imu_state.bg;
    acc_s_last = Zero3d;
    pushKnot(pcl_end_time - pcl_beg_time, acc_s_last, angvel_last, imu_state);
    pair_prior_hold_s_ = saw_new_pair ? std::max(pair_hold_s_, dt) : (pair_prior_hold_s_ + std::max(0.0, dt));
  } else {
    // No usable sample after the scan end (or a sample on it, leaving no tail): the last pair's input is held to it,
    // a gap's as a gap.
    if (!saw_new_pair && dt > 0.0)
      pair_hold_s_ = 2.0 * pair_prior_hold_s_ + dt;
    if (!held_gap)
      close_gap();
    predictStep(kf_state, prop_time, pcl_end_time, dt, in, held_gap);
    if (held_gap) {
      gap_run += dt;
      close_gap();
    }
    if (IMUpose.size() == 1) {
      // No new IMU knot: the actual tail prediction still defines one deskew segment.
      const state_ikfom & tail_state = kf_state.get_x();
      angvel_last = in.gyro - tail_state.bg;
      acc_s_last = held_gap ? V3D(Zero3d) : V3D(tail_state.rot * (in.acc - tail_state.ba) + tail_state.grav.get_vect());
      pushKnot(pcl_end_time - pcl_beg_time, acc_s_last, angvel_last, tail_state);
    }
    pair_prior_hold_s_ = saw_new_pair ? std::max(pair_hold_s_, dt) : (pair_prior_hold_s_ + std::max(0.0, dt));
  }
}

void ImuProcess::UndistortPcl(const MeasureGroup & meas,
                              esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                              PointCloudXYZI & pcl_out,
                              const PointCloudXYZI & working_cloud)
{
  /*** add the imu of the last frame-tail to the of current frame-head ***/
  // Into the scan scratch: a scan no larger than the ones before allocates nothing (scan_imu_, the knots, the export
  // records and the deskew fold all keep their capacity from scan to scan). Each sample makes one step at most, and
  // the scan's start and tail one more each.
  std::vector<sensor_msgs::msg::Imu::ConstSharedPtr> & v_imu = scan_imu_;
  v_imu.clear();
  v_imu.reserve(meas.imu.size() + 1);
  v_imu.push_back(last_imu_);
  v_imu.insert(v_imu.end(), meas.imu.begin(), meas.imu.end());
  const std::size_t step_bound = v_imu.size() * 2 + 4;
  reserveScanScratch(step_bound);
  const double & imu_beg_time = rclcpp::Time(v_imu.front()->header.stamp).seconds();
  const double & imu_end_time = rclcpp::Time(v_imu.back()->header.stamp).seconds();
  const double & pcl_beg_time = meas.lidar_beg_time;
  const double & pcl_end_time = meas.lidar_end_time;

  /*** sort point clouds by offset time ***/
  pcl_out = working_cloud;
  sort(pcl_out.points.begin(), pcl_out.points.end(), time_list);
  // cout<<"[ IMU Process ]: Process lidar from "<<pcl_beg_time<<" to "<<pcl_end_time<<", " \
  //          <<meas.imu.size()<<" imu msgs from "<<imu_beg_time<<" to "<<imu_end_time<<endl;

  /*** Initialize IMU pose ***/
  // The filter's state as each step leaves it: read in place, never copied (a copy allocates).
  const state_ikfom & imu_state = kf_state.get_x();
  IMUpose.clear();
  knot_segments_.clear();

  /*** forward propagation at each imu point ***/
  V3D angvel_avr, acc_avr, acc_imu, vel_imu, pos_imu;
  M3D R_imu;

  double dt = 0;

  input_ikfom in;
  in.gyro = angvel_last + imu_state.bg;
  in.acc = imu_state.rot.inverse() * (acc_s_last - imu_state.grav.get_vect()) + imu_state.ba;

  // IMU-gap prior (imu_gap_prior.hpp). Across an interval longer than gap_params.min_gap_s the state is rotated with
  // the bracketing gyro average, its world-frame velocity is held, and P is inflated for the whole gap once it ends.
  // With the prior off (the default) no branch below differs from the upstream integration.
  double prop_time = last_lidar_end_time_;  // the state is propagated up to here
  double gap_run = 0.0;                     // length of the gap being bridged; inflated when it ends
  double gap_interval = 0.0;                // the IMU interval that gap belongs to (it may start in an earlier scan)
  // A gap step reads the gyro only (predictStep()); whether the input held last came from one says how a held
  // input is taken.
  bool held_gap = false;
  bool saw_new_pair = false;
  const auto gap_input = [](const V3D & gyro) {
    input_ikfom gin;
    gin.gyro = gyro;
    gin.acc = V3D::Zero();
    return gin;
  };
  const auto close_gap = [&]() {
    if (gap_run <= 0.0)
      return;
    const state_ikfom & s = kf_state.get_x();
    const V3D up = -s.grav.get_vect();
    const fast_lio::ImuGapInflation inflation =
      fast_lio::imuGapInflation(gap_run, up, s.rot.toRotationMatrix(), gap_params);
    if (inflation.gap_s > 0.0) {
      using FilterCov = esekfom::esekf<state_ikfom, 12, input_ikfom>::cov;
      FilterCov Q_gap = FilterCov::Zero();
      Q_gap.block<3, 3>(0, 0) = inflation.pos;
      Q_gap.block<3, 3>(3, 3) = inflation.rot;
      Q_gap.block<3, 3>(12, 12) = inflation.vel;
      kf_state.predict_exact_step(s, FilterCov::Identity(), Q_gap, 0.0);
      const state_ikfom & after = kf_state.get_x();
      const fast_lio::ExportStepEnd step_end{after.pos, after.rot, after.vel, V3D(in.gyro) - after.bg};
      fast_lio::stageExportSubstep(export_substeps_,
                                   export_cursor_ns_,
                                   export_cursor_ns_,
                                   kf_state.predict_transition(),
                                   kf_state.predict_step_noise(),
                                   step_end,
                                   export_theta_cols);
    }
    fast_lio::recordImuGap(&gap_summary, inflation, gap_interval);
    specific_force_window_.reset();  // no window spans a gap
    gap_run = 0.0;
    gap_interval = 0.0;
  };
  // A gap that covers the start of this scan (the scans in between had an empty IMU window and were dropped): carry
  // the state to the scan start first, so that the first deskew pose is where the platform was at pcl_beg_time and
  // not where it was when the last processed scan ended (0826: 0.9 s and 1.1 m earlier).
  if (gap_params.enabled && prop_time > 0.0 && prop_time < pcl_beg_time) {
    for (size_t i = 1; i < v_imu.size(); ++i) {
      const double first_stamp = rclcpp::Time(v_imu[i]->header.stamp).seconds();
      if (first_stamp < prop_time)
        continue;
      const double before_stamp = rclcpp::Time(v_imu[i - 1]->header.stamp).seconds();
      if (first_stamp > pcl_beg_time && fast_lio::isImuGap(first_stamp - before_stamp, gap_params)) {
        const auto & w0 = v_imu[i - 1]->angular_velocity;
        const auto & w1 = v_imu[i]->angular_velocity;
        const V3D gyro_avr(0.5 * (w0.x + w1.x), 0.5 * (w0.y + w1.y), 0.5 * (w0.z + w1.z));
        noteSamplePair(*v_imu[i - 1], *v_imu[i], 0.0);
        saw_new_pair = true;
        in = gap_input(gyro_avr);
        double dt_start = pcl_beg_time - prop_time;
        predictStep(kf_state, prop_time, pcl_beg_time, dt_start, in, true);
        held_gap = true;
        gap_run += dt_start;
        gap_interval = std::max(gap_interval, first_stamp - before_stamp);
        prop_time = pcl_beg_time;
        angvel_last = gyro_avr - imu_state.bg;
        acc_s_last = Zero3d;
      }
      break;
    }
  }
  pushKnot(prop_time - pcl_beg_time, acc_s_last, angvel_last, imu_state);
  // A tail with no sample after the scan's end holds the last pair's input past its later sample: that pair's input
  // is held to the scan's end over all its steps (sampleHold()).
  double next_stamp = 0.0;
  const bool has_next = hasValidFrameTailImu(next_stamp);
  const fast_lio::ImuFrameTail planned_tail = fast_lio::imuFrameTail(
    std::max(prop_time, imu_end_time), imu_end_time, pcl_end_time, has_next, next_stamp, gap_params);
  const bool last_pair_held = !planned_tail.bracketed && planned_tail.dt > 0.0;
  for (auto it_imu = v_imu.begin(); it_imu < (v_imu.end() - 1); it_imu++) {
    auto && head = *(it_imu);
    auto && tail = *(it_imu + 1);

    double tail_stamp = rclcpp::Time(tail->header.stamp).seconds();
    double head_stamp = rclcpp::Time(head->header.stamp).seconds();

    if (tail_stamp <= prop_time)
      continue;

    angvel_avr << 0.5 * (head->angular_velocity.x + tail->angular_velocity.x),
      0.5 * (head->angular_velocity.y + tail->angular_velocity.y),
      0.5 * (head->angular_velocity.z + tail->angular_velocity.z);
    acc_avr << 0.5 * (head->linear_acceleration.x + tail->linear_acceleration.x),
      0.5 * (head->linear_acceleration.y + tail->linear_acceleration.y),
      0.5 * (head->linear_acceleration.z + tail->linear_acceleration.z);

    if (runtime_log_en && fout_imu.is_open()) {
      fout_imu << setw(10) << rclcpp::Time(head->header.stamp).seconds() - first_lidar_time << " "
               << angvel_avr.transpose() << " " << acc_avr.transpose() << endl;
    }

    acc_avr = acc_avr * fast_lio::G_m_s2 / mean_acc.norm();  // - state_inout.ba;

    if (head_stamp < prop_time) {
      dt = tail_stamp - prop_time;
      // dt = tail->header.stamp.toSec() - pcl_beg_time;
    } else {
      dt = tail_stamp - head_stamp;
    }

    const bool gap = fast_lio::isImuGap(tail_stamp - head_stamp, gap_params);
    noteSamplePair(*head, *tail, gap ? 0.0 : tail_stamp - head_stamp);
    saw_new_pair = true;
    if (last_pair_held && it_imu + 2 == v_imu.end())
      pair_hold_s_ = std::max(pair_hold_s_, pcl_end_time - head_stamp);
    if (gap) {
      // Gyro average as upstream; the bracketing accelerometer mean is NOT integrated over the gap.
      in = gap_input(angvel_avr);
      predictStep(kf_state, std::max(prop_time, head_stamp), tail_stamp, dt, in, true);
      gap_run += std::max(dt, 0.0);
      gap_interval = std::max(gap_interval, tail_stamp - head_stamp);
    } else {
      close_gap();
      in.acc = acc_avr;
      in.gyro = angvel_avr;
      predictStep(kf_state, std::max(prop_time, head_stamp), tail_stamp, dt, in);
    }
    held_gap = gap;

    prop_time = tail_stamp;
    /* save the poses at each IMU measurements */
    angvel_last = angvel_avr - imu_state.bg;
    if (gap) {
      acc_s_last = Zero3d;  // the held velocity: no world acceleration inside the gap, for the deskew as well
    } else {
      acc_s_last = imu_state.rot * (acc_avr - imu_state.ba);
      for (int i = 0; i < 3; i++) {
        acc_s_last[i] += imu_state.grav[i];
      }
    }
    pushKnot(tail_stamp - pcl_beg_time, acc_s_last, angvel_last, imu_state);
  }

  integrateFrameTail(meas,
                     v_imu.back(),
                     imu_end_time,
                     prop_time,
                     kf_state,
                     in,
                     held_gap,
                     saw_new_pair,
                     gap_input,
                     close_gap,
                     gap_run,
                     gap_interval);

  scan_end_offset_s_ = pcl_end_time - pcl_beg_time;
  scan_end_pos_world_ = imu_state.pos;
  has_scan_end_pose_ = IMUpose.size() >= 2 && knot_segments_.size() == IMUpose.size();

  if (!meas.imu.empty())
    last_imu_ = meas.imu.back();
  last_lidar_end_time_ = pcl_end_time;

  // Deskew every retained point into the frame-end pose. Internal knots belong
  // to the preceding segment (head < t <= tail); only the earliest head is
  // included. The final segment retains unbounded extrapolation past its tail.
  const int n_pts = static_cast<int>(pcl_out.points.size());
  if (n_pts == 0)
    return;
  const int n_seg = static_cast<int>(IMUpose.size()) - 1;
  if (n_seg < 1)
    return;
  // Knots carry their actual propagation times, including negative offsets
  // before scan begin. The backward sweep preserves internal boundary ownership.
  // Per-segment affine folding. The compensation below is affine in the point and every
  // factor except the intra-segment rotation is constant over a scan, and Rodrigues on a
  // fixed axis is exact as R(dt) = R0 + sin(w dt) R1 + (1-cos(w dt)) R2. Precomputing the
  // three matrices per segment turns the per-point work from an Exp() plus four rotations
  // into three mat-vecs, which is what the scan-rate budget is actually spent on.
  const M3D R_li = imu_state.offset_R_L_I.toRotationMatrix();
  const V3D t_li = imu_state.offset_T_L_I;
  const M3D M_fold = R_li.transpose() * imu_state.rot.conjugate().toRotationMatrix();
  const V3D c_li = R_li.transpose() * t_li;
  // A point's position along its segment is the closed form of the step that ended the segment's tail knot
  // (DeskewSegment), so a point stamped at a knot lands on it.
  deskew_fold_.resize(static_cast<std::size_t>(n_seg));
  for (int j = 0; j < n_seg; j++) {
    const auto & head = IMUpose[j];
    const auto & tail = IMUpose[j + 1];
    SegmentFold & fold = deskew_fold_[static_cast<std::size_t>(j)];
    M3D seg_R;
    V3D seg_vel, seg_pos, seg_gyr;
    seg_R << MAT_FROM_ARRAY(head.rot);
    seg_vel << VEC_FROM_ARRAY(head.vel);
    seg_pos << VEC_FROM_ARRAY(head.pos);
    seg_gyr << VEC_FROM_ARRAY(tail.gyr);
    fold.head_t = head.offset_time;
    const double w = seg_gyr.norm();
    fold.w = w;
    M3D K = M3D::Zero();
    if (w > 1e-7) {
      const V3D axis = seg_gyr / w;
      K << SKEW_SYM_MATRX(axis);
    }
    const M3D MR0 = M_fold * seg_R;
    const M3D MR1 = MR0 * K;
    const M3D MR2 = MR1 * K;
    fold.A0 = MR0 * R_li;
    fold.A1 = MR1 * R_li;
    fold.A2 = MR2 * R_li;
    fold.d0 = MR0 * t_li - c_li;
    fold.d1 = MR1 * t_li;
    fold.d2 = MR2 * t_li;
    fold.U = M_fold * (seg_pos - imu_state.pos);
    fold.V = M_fold * seg_vel;
    const fast_lio::DeskewSegment & motion = knot_segments_[static_cast<std::size_t>(j) + 1];
    fold.acc = M_fold * motion.half_acceleration;
    fold.jerk = M_fold * motion.jerk;
    fold.snap = M_fold * motion.snap;
    fold.rate_sq = motion.rate_sq;
  }

  seg_of_.resize(static_cast<std::size_t>(n_pts));
  {
    int p = n_pts - 1;
    for (int j = n_seg; j >= 1 && p >= 0; j--) {
      const double head_t = deskew_fold_[static_cast<std::size_t>(j) - 1].head_t;
      while (p >= 0 && (pcl_out.points[p].curvature / double(1000) > head_t ||
                        (j == 1 && pcl_out.points[p].curvature / double(1000) == head_t))) {
        seg_of_[p] = j - 1;
        --p;
      }
    }
    for (; p >= 0; --p)
      seg_of_[p] = -1;  // earlier than available history (rejected by Process)
  }
#ifdef MP_EN
#pragma omp parallel for
#endif
  for (int i = 0; i < n_pts; i++) {
    auto & pt = pcl_out.points[i];
    const int s = seg_of_[i];
    if (s < 0)
      continue;
    const SegmentFold & fold = deskew_fold_[static_cast<std::size_t>(s)];
    const double t = pt.curvature / double(1000);
    const double dt_i = t - fold.head_t;

    /* Compensate to the 'end' frame (direction is INVERSE of the frame's motion), as the
     * per-segment affine folded above: P' = (A0 + sin*A1 + vers*A2) P + d0 + sin*d1 + vers*d2
     * + U + V dt + Acc dt^2. Intra-segment angles are milliradians, where the series is exact
     * to double precision and far cheaper than sin/cos; the branch keeps a pathological
     * gyro/dt honest. */
    const double th = fold.w * dt_i;
    double sn, vers;
    if (std::fabs(th) < 0.1) {
      const double th2 = th * th;
      sn = th * (1.0 - th2 * (1.0 / 6.0 - th2 * (1.0 / 120.0)));
      vers = th2 * (0.5 - th2 * (1.0 / 24.0 - th2 * (1.0 / 720.0)));
    } else {
      sn = std::sin(th);
      vers = 1.0 - std::cos(th);
    }

    const std::array<double, 2> turn = fast_lio::turnSecondCoefficients(fold.rate_sq * dt_i * dt_i);
    const V3D P_i(pt.x, pt.y, pt.z);
    const V3D P_compensate = fold.A0 * P_i + sn * (fold.A1 * P_i) + vers * (fold.A2 * P_i) + fold.d0 + sn * fold.d1 +
                             vers * fold.d2 + fold.U + dt_i * fold.V +
                             (dt_i * dt_i) * (fold.acc + dt_i * (turn[0] * fold.jerk + dt_i * turn[1] * fold.snap));

    pt.x = P_compensate(0);
    pt.y = P_compensate(1);
    pt.z = P_compensate(2);
  }
}

fast_lio::ScanHistoryAction ImuProcess::prepareHistoryCloud(const MeasureGroup & meas,
                                                            PointCloudXYZI::Ptr & history_cloud,
                                                            fast_lio::ProcessAudit * audit)
{
  const double history_offset = last_lidar_end_time_ - meas.lidar_beg_time;
  const auto point_offset = [](const auto & point) {
    return point.curvature;
  };
  const auto history = fast_lio::scanHistoryAction(meas.lidar->points, history_offset, point_offset);
  if (audit) {
    audit->history_evaluated = true;
    audit->history_action = history;
    if (history != fast_lio::ScanHistoryAction::kDiscardEarly) {
      audit->history_erase_completed = true;
      audit->history_retained_points = history == fast_lio::ScanHistoryAction::kKeepAll ? meas.lidar->size() : 0;
    }
  }
  if (history == fast_lio::ScanHistoryAction::kDiscardEarly) {
    history_cloud.reset(new PointCloudXYZI(*meas.lidar));
    const auto erased = fast_lio::discardPointsBeforeHistory(history_cloud->points, history_offset, point_offset);
    if (audit) {
      audit->history_erase_completed = true;
      audit->history_erased_points = erased;
      audit->history_retained_points = history_cloud->size();
    }
    history_cloud->width = static_cast<std::uint32_t>(history_cloud->size());
    history_cloud->height = 1;
  }
  return history;
}

bool ImuProcess::Process(const MeasureGroup & meas,
                         esekfom::esekf<state_ikfom, 12, input_ikfom> & kf_state,
                         PointCloudXYZI::Ptr cur_pcl_un_,
                         fast_lio::ProcessAudit * audit)
{
  if (audit)
    fast_lio::beginProcessAudit(*audit, meas.lidar ? meas.lidar->size() : 0, lastProcessedEnd());
  double t1, t2, t3;
  t1 = omp_get_wtime();

  last_status_ = ProcessStatus::kRejected;
  last_outcome_ = {};
  const auto finish = [this, &meas, &cur_pcl_un_, audit](
                        fast_lio::ImuDisposition disposition, fast_lio::ImuProcessReason reason, bool output = false) {
    if (disposition == fast_lio::ImuDisposition::kUncommitted &&
        !fast_lio::canRetainImuBatch(
          meas.imu,
          [](const auto & imu) { return rclcpp::Time(imu->header.stamp).seconds(); },
          validImuForConsumption)) {
      disposition = fast_lio::ImuDisposition::kInvalid;
      reason = fast_lio::ImuProcessReason::kInvalidImu;
    }
    if (!output && cur_pcl_un_ && !cur_pcl_un_->empty())
      ++stale_output_reuse_count_;
    last_outcome_ = {disposition, reason, output};
    if (audit)
      fast_lio::finishProcessAudit(*audit, last_outcome_, lastProcessedEnd());
    return output;
  };
  beginScanReport();
  // Always invalidate the caller's previous cloud before any early return.
  if (!cur_pcl_un_)
    return finish(fast_lio::ImuDisposition::kUncommitted, fast_lio::ImuProcessReason::kNoOutput);
  cur_pcl_un_->clear();
  const bool bridged_empty = meas.imu.empty() && bridgesEmptyScan(meas.lidar_end_time);
  if (!meas.lidar || meas.lidar->empty())
    return finish(fast_lio::ImuDisposition::kUncommitted, fast_lio::ImuProcessReason::kNoLidar);
  if (meas.imu.empty() && !bridged_empty)
    return finish(fast_lio::ImuDisposition::kUncommitted, fast_lio::ImuProcessReason::kNoImu);
  if (!scan_consumption_.canProcess(meas.lidar_end_time))
    return finish(fast_lio::ImuDisposition::kUncommitted, fast_lio::ImuProcessReason::kNonadvancing);
  const auto timing =
    fast_lio::scanTime(meas.lidar_beg_time, meas.lidar->points, [](const auto & point) { return point.curvature; });
  if (!timing.valid() || timing.end > meas.lidar_end_time)
    return finish(fast_lio::ImuDisposition::kUncommitted, fast_lio::ImuProcessReason::kInvalidScanTime);

  for (const auto & imu : meas.imu) {
    if (!validImuForConsumption(imu)) {
      if (imu_need_init_)
        discardInitializationWindow();
      return finish(fast_lio::ImuDisposition::kInvalid, fast_lio::ImuProcessReason::kInvalidImu);
    }
  }

  if (imu_need_init_) {
    if (!has_initialization_attempt_start_) {
      initialization_attempt_start_ = meas.lidar_beg_time;
      has_initialization_attempt_start_ = true;
    }
    const auto initialization = IMU_init(meas, kf_state, init_iter_num);
    const bool valid_init = initialization.reason == fast_lio::ImuProcessReason::kInitializationAccumulated;

    imu_need_init_ = true;

    last_imu_ = meas.imu.back();
    last_lidar_end_time_ = meas.lidar_end_time;
    scan_consumption_.commit(meas.lidar_end_time);
    integration_ledger_.anchor(meas.lidar_end_time);
    last_status_ = ProcessStatus::kInitializing;
    if (!valid_init) {
      discardInitializationWindow();
      return finish(initialization.disposition, initialization.reason);
    }

    const fast_lio::ImuStaticInitDecision sustained = init_static_gate_.observe(
      meas.imu,
      [](const auto & imu) {
        return fast_lio::ImuStaticInitSample{
          rclcpp::Time(imu->header.stamp).seconds(),
          V3D(imu->linear_acceleration.x, imu->linear_acceleration.y, imu->linear_acceleration.z),
          V3D(imu->angular_velocity.x, imu->angular_velocity.y, imu->angular_velocity.z)};
      },
      init_static_params,
      init_still_tol,
      meas.lidar_beg_time - initialization_attempt_start_,
      init_still_timeout_s);
    if (sustained == fast_lio::ImuStaticInitDecision::kRestart) {
      std::cerr << "[IMU-INIT] motion detected during init (sustained still-window gate) — restarting init window"
                << std::endl;
      b_first_frame_ = true;
      init_iter_num = 0;
      return finish(fast_lio::ImuDisposition::kCommitted, fast_lio::ImuProcessReason::kInitializationMotion);
    }
    if (sustained == fast_lio::ImuStaticInitDecision::kAccumulating)
      return finish(fast_lio::ImuDisposition::kCommitted, fast_lio::ImuProcessReason::kInitializationAccumulated);

    state_ikfom imu_state = kf_state.get_x();
    if (init_iter_num >= MAX_INI_COUNT || sustained == fast_lio::ImuStaticInitDecision::kReady) {
      const double still_ratio = mean_acc.norm() > 1e-6 ? std::sqrt(cov_acc.sum()) / mean_acc.norm() : 1e9;
      const bool timed_out = (meas.lidar_beg_time - initialization_attempt_start_) > init_still_timeout_s;
      if (sustained == fast_lio::ImuStaticInitDecision::kDegraded)
        initialization_degraded_ = true;
      if ((timed_out && still_ratio > init_still_tol) || sustained == fast_lio::ImuStaticInitDecision::kDegraded)
        std::cerr << "[IMU-INIT] WARN still-gate timeout after " << init_still_timeout_s
                  << " s — initializing from a MOVING mean (gravity may be tilted; scatter " << still_ratio << ")"
                  << std::endl;
      finishInitialization(kf_state, sustained == fast_lio::ImuStaticInitDecision::kDegraded);
      std::cout << "IMU Initial Done" << std::endl;
      // ROS_INFO("IMU Initial Done: Gravity: %.4f %.4f %.4f %.4f; state.bias_g: %.4f %.4f %.4f; acc covarience: %.8f %.8f %.8f; gry covarience: %.8f %.8f %.8f",\
      //          imu_state.grav[0], imu_state.grav[1], imu_state.grav[2], mean_acc.norm(), cov_bias_gyr[0], cov_bias_gyr[1], cov_bias_gyr[2], cov_acc[0], cov_acc[1], cov_acc[2], cov_gyr[0], cov_gyr[1], cov_gyr[2]);
      if (runtime_log_en)
        fout_imu.open(DEBUG_FILE_DIR("imu.txt"), ios::out);
    }

    return finish(fast_lio::ImuDisposition::kCommitted,
                  imu_need_init_ ? fast_lio::ImuProcessReason::kInitializationAccumulated
                                 : fast_lio::ImuProcessReason::kInitializationComplete);
  }

  // Original scanTime validation above must precede any removal. Only the
  // overlapping branch copies points; all timestamps and the IMU window stay
  // unchanged. Points without history never enter deskew or the caller's map.
  PointCloudXYZI::Ptr history_cloud;
  if (prepareHistoryCloud(meas, history_cloud, audit) == fast_lio::ScanHistoryAction::kReject)
    return finish(fast_lio::ImuDisposition::kUncommitted, fast_lio::ImuProcessReason::kHistory);

  std::vector<double> & imu_stamps = imu_stamps_;
  imu_stamps.clear();
  imu_stamps.reserve(meas.imu.size() + 1);
  imu_stamps.push_back(rclcpp::Time(last_imu_->header.stamp).seconds());
  for (const auto & imu : meas.imu)
    imu_stamps.push_back(rclcpp::Time(imu->header.stamp).seconds());
  // With empty scans carried by the prior, the stretch past the last sample is a gap like any other: bounded by
  // max_gap_s, not by the one-scan extrapolation limit.
  fast_lio::ImuCoverageParams limits = coverage_params;
  if (gap_params.enabled && gap_params.empty_scans && limits.max_gap_s > 0.0 && limits.max_extrapolation_s > 0.0)
    limits.max_extrapolation_s = std::max(limits.max_extrapolation_s, limits.max_gap_s);
  double after_stamp = 0.0;
  const bool has_after = hasValidFrameTailImu(after_stamp);
  coverage_result =
    fast_lio::imuCoverage(last_lidar_end_time_, meas.lidar_end_time, imu_stamps, limits, has_after, after_stamp);
  if (!coverage_result.covered()) {
    // Missing motion cannot be recovered by integrating across the gap. Hold
    // the state, rebase ONLY the input cursor and require caller-side map
    // re-anchoring before claiming healthy output again. Do not relearn gravity.
    // Malformed / unordered samples cannot establish a new temporal anchor.
    if (coverage_result.status == fast_lio::ImuCoverageStatus::kGap ||
        coverage_result.status == fast_lio::ImuCoverageStatus::kStart ||
        coverage_result.status == fast_lio::ImuCoverageStatus::kEnd) {
      if (!meas.imu.empty())
        last_imu_ = meas.imu.back();
      last_lidar_end_time_ = meas.lidar_end_time;
      scan_consumption_.commit(meas.lidar_end_time);
      integration_ledger_.anchor(meas.lidar_end_time);
      IMUpose.clear();
      knot_segments_.clear();
      has_scan_end_pose_ = false;
    }
    last_status_ = ProcessStatus::kCoverageGap;
    const auto outcome = fast_lio::imuCoverageOutcome(coverage_result.status);
    return finish(outcome.disposition, outcome.reason);
  }

  last_outcome_ = {fast_lio::ImuDisposition::kFatal, fast_lio::ImuProcessReason::kPartialPropagation};
  UndistortPcl(meas, kf_state, *cur_pcl_un_, history_cloud ? *history_cloud : *meas.lidar);
  if (audit) {
    audit->deskew_completed = true;
    audit->deskew_points = cur_pcl_un_->size();
  }
  scan_consumption_.commit(meas.lidar_end_time);
  integration_ledger_.anchor(meas.lidar_end_time);

  t2 = omp_get_wtime();
  t3 = omp_get_wtime();

  // cout<<"[ IMU Process ]: Time: "<<t3 - t1<<endl;
  last_status_ = ProcessStatus::kProcessed;
  const bool output = !cur_pcl_un_->empty();
  return finish(fast_lio::ImuDisposition::kCommitted,
                output ? fast_lio::ImuProcessReason::kProcessed : fast_lio::ImuProcessReason::kProcessedNoCloud,
                output);
}
