#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/skf_packed_upper_storage.hpp>
#include <optional>
#include <vector>

#include "cluster_plane_uncertainty.hpp"

namespace lio_slam_core
{
template<int Dim>
struct ClusterLidarRow
{
  Eigen::Matrix<double, Dim, 1> h = Eigen::Matrix<double, Dim, 1>::Zero();
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  // Optional gyro deskew lever (S(t_i) q_{I,i}) x (R_T^T n_i) in the scan-end body frame, without the
  // folded body translation R_T^T (p(t_i) - p(T)). Falls back to h.segment<3>(3) when absent.
  std::optional<Eigen::Vector3d> opticalLever;
  double residual = 0;
  double diagonalVariance = 0;
  std::size_t cluster = 0;
  // Storage slot of the keyframe that wrote the matched map point.
  std::uint16_t slot = kNoAnchorSlot;
  double time = 0.0;  // seconds from scan start
};

// Responses in the unwhitened score b = H^T R^-1 r. The velocity columns come
// from the signed displacement (t_i - T) dv of each point, in world coordinates.
template<int Dim>
struct DeskewScore
{
  using Square = Eigen::Matrix<double, Dim, Dim>;
  Square noise = Square::Zero();
  Square tail_noise = Square::Zero();
  Eigen::Matrix<double, Dim, 3> velocity = Eigen::Matrix<double, Dim, 3>::Zero();
};

template<int ActiveDim, int LiveDim = fe_export_v2::kLiveUpdateDim>
using ClusterLiveActiveBlock = Eigen::Matrix<double, LiveDim, ActiveDim>;
using ClusterLiveBlock = fe_export_v2::SkfPackedUpperStorage::Matrix18d;

struct LidarDeskewUpdate
{
  using Cov = Eigen::Matrix<double, 23, 23>;
  using ScoreCov = Eigen::Matrix<double, 12, 12>;
  Cov process = Cov::Zero();              // current scan, in the propagated tangent
  Cov window_increment = Cov::Zero();     // final reset tangent, populated only at closure
  Cov shared_feedback_cov = Cov::Zero();  // gain * sharedNoise * gain^T in the final reset tangent
  ScoreCov independent = ScoreCov::Zero(), shared = ScoreCov::Zero();
  ScoreCov tail_shared = ScoreCov::Zero();
  double tail_start = 0;
  Eigen::Matrix<double, 12, 3> velocity = Eigen::Matrix<double, 12, 3>::Zero();
  double duration = 0, gyro_psd = 0, accel_psd = 0;
  // Split-CI weight gamma in (0, 1] (0 selects nominal 1x sharedNoise during optimal-gamma evaluation).
  double deskew_gamma = 1.0;
  bool auto_deskew_gamma = false;
  bool closed = false, has_shared = false;
  const Eigen::Matrix<double, 23, 13> * live_calibration = nullptr;
  double lidar_theta_scale = 1.0;
  bool lidar_theta_reacquire_pending = false;
  bool reset_live_decouple_pending = false;
  bool pre_step_decoupled_live = false;
  // Optional per-point world displacement p_world(t_i) - p_world(T) indexed by downsampled point index,
  // and the predicted scan-end rotation R_0 under which the cloud was deskewed (p' = q + R_0^T delta_p).
  const std::vector<Eigen::Vector3d> * point_world_displacement = nullptr;
  Eigen::Matrix3d deskew_rot_end = Eigen::Matrix3d::Identity();
  bool has_deskew_rot_end = false;
  bool calibration_unavailable = false;

  // Sample i occupies weight b_i(t) in the held input, m_i = integral b_i.
  // Matrix Cauchy-Schwarz bounds its row Gram by
  // m_i lambda_max(Sigma_i) integral b_i(t) F(t)F(t)' dt. Since the weights
  // sum to one, their largest such density bounds every signed score kernel.
  void raiseEffectiveSamplePsd(const Eigen::Vector3d & gyr_psd_floor, const Eigen::Vector3d & acc_psd_floor)
  {
    gyro_psd = std::max(gyro_psd, gyr_psd_floor.maxCoeff());
    accel_psd = std::max(accel_psd, acc_psd_floor.maxCoeff());
  }
};

// The keyframes one frame hits, in the order of its equations' hit_slots, for a caller that holds
// their blocks itself: gamma[r] carries the error of keyframe r to the frame's pose, liveAnchor is
// the covariance of the live state with the keyframes (live x 6 k) and anchor that of the keyframes
// among themselves (6 k x 6 k). Of anchor the 6 x 6 blocks on and above the diagonal are read; a caller
// need not fill the others.
struct HitKeyframePrior
{
  std::vector<fe_export_v2::Matrix6d> gamma;
  Eigen::MatrixXd liveAnchor;
  Eigen::MatrixXd anchor;
  // A calibration Theta that moves the frame's rows and the keyframes' map alike, considered and not estimated
  // (Schmidt): its covariance thetaCov (dTheta x dTheta; empty: none), the live state's sensitivity to it
  // liveTheta (live x dTheta, in the prior's tangent), the frame's own pose-equivalent sensitivity poseTheta
  // (6 x dTheta, on the observed pose) and the hit keyframes' anchorTheta (6 k x dTheta, in gamma's order).
  Eigen::MatrixXd thetaCov;
  Eigen::MatrixXd liveTheta;
  Eigen::MatrixXd poseTheta;
  Eigen::MatrixXd anchorTheta;
  // What a gauge-separated gain solves its gauge rows with in place of the three above: only the tilt of Theta
  // that the frame and the hit keyframes can disagree on. gaugeLiveTheta is zero, gaugePoseTheta is S (liveTheta's
  // pose rows + poseTheta) with S = diag(0, I - u u^T) and u the frame's up, and keyframe r's gaugeAnchorTheta rows
  // satisfy gamma[r] g_r = S gamma[r] a_r for its anchorTheta rows a_r. The filter swaps them in and back.
  Eigen::MatrixXd gaugeLiveTheta;
  Eigen::MatrixXd gaugePoseTheta;
  Eigen::MatrixXd gaugeAnchorTheta;
  // Cross-covariance Cov(e_anchor, xi) of each hit keyframe with the 3D Gauss-Markov gait bias (6 k x 3),
  // carried through the LiDAR gain back into the live state's gait cross-covariance.
  Eigen::Matrix<double, Eigen::Dynamic, fe_export_v2::kGaitBiasDim> anchorXi;
  // True when at least one hit anchor predates the current export epoch.
  bool hasPreEpochAnchor = false;
  // True only on the single scan in an export epoch that decouples the live state's post-reset covariance
  // from pre-epoch anchors (or LiDAR calibration reacquire) when not already doubled earlier in the epoch.
  bool needsLivePreEpochDecoupling = false;
  LidarDeskewUpdate * deskew = nullptr;

  void prepareAnchorBlocks(Eigen::Index live_rows, Eigen::Index cols)
  {
    if (liveAnchor.rows() != live_rows || liveAnchor.cols() < cols)
      liveAnchor.resize(live_rows, cols);
    liveAnchor.leftCols(cols).setZero();
    if (anchor.cols() < cols)
      anchor.resize(cols, cols);
  }
  void prepareAnchorSensitivity(Eigen::Index rows, Eigen::Index parameters)
  {
    if (anchorTheta.cols() != parameters || anchorTheta.rows() < rows)
      anchorTheta.resize(rows, parameters);
    if (gaugeAnchorTheta.cols() != parameters || gaugeAnchorTheta.rows() < rows)
      gaugeAnchorTheta.resize(rows, parameters);
  }
  void prepareAnchorXi(Eigen::Index rows)
  {
    if (anchorXi.rows() < rows)
      anchorXi.resize(rows, fe_export_v2::kGaitBiasDim);
    anchorXi.topRows(rows).setZero();
  }

  // No companion loan. Only independently surveyed rows have known zero
  // map sensitivity. The locally transported 7D live response survives a
  // missing loan, but an arbitrary covariance reset can make it unknown.
  bool useUnborrowedCalibration(bool external_map)
  {
    if (!deskew)
      return false;
    if (!external_map || !deskew->live_calibration) {
      deskew->calibration_unavailable = true;
      return false;
    }
    liveTheta = *deskew->live_calibration;
    return true;
  }
};

// A frame's rows as one statistic of unit noise. The rows observe y = H x - sum_r E_r H_pose gamma_r kappa_r + v
// with Cov(v) = R, x the first ActiveDim live coordinates and kappa_r the error of keyframe r. Their normal
// equations hold b = H^T R^-1 y and G = H^T R^-1 H, and z = G^-1/2 b = C x - T kappa + n with C = G^1/2,
// T_r = G^-1/2 slot_G[r] gamma_r and Cov(n) = I. modes holds C and whiten G^-1/2, one row for each direction
// the rows inform; the row of a direction they do not inform is zero, in both and in z.
template<int ActiveDim>
struct WhitenedLidarStatistic
{
  using Active = Eigen::Matrix<double, ActiveDim, ActiveDim>;
  Active modes = Active::Zero();
  Active whiten = Active::Zero();
  Eigen::Matrix<double, ActiveDim, 1> z = Eigen::Matrix<double, ActiveDim, 1>::Zero();
};

// G is a sum over thousands of rows, each cluster's share formed to the relative accuracy the solver's dense
// references hold it to; an eigenvalue below that share of the largest, for each of the ActiveDim it can gather
// from, is the rounding of that sum and no information.
inline constexpr double kInformationRelativeAccuracy = 1e-12;

// Workspace of a frame's update: T, the hit keyframes' transforms to the whitened statistic side by side
// (ActiveDim x 6 k), over cols columns. It keeps its widest size, so a caller that keeps it allocates only for
// a frame that hits more keyframes than any before it.
template<int ActiveDim>
struct CollectiveAnchorScratch
{
  Eigen::Matrix<double, ActiveDim, Eigen::Dynamic> transform;
  Eigen::Index cols = 0;
};

// The names keep the companion's 18 live coordinates; a filter with more uses the same blocks at
// its own LiveDim. gain is K, one column for each component of the whitened statistic; kActive is K C,
// what the update takes of the observed coordinates, and resetGain is reset * kActive. liveEta and etaEta
// are the covariance of the live state with eta = T kappa and that of eta, from the prior the gain was
// solved against.
template<int ActiveDim, int LiveDim = fe_export_v2::kLiveUpdateDim>
struct CollectiveSkfUpdate
{
  ClusterLiveActiveBlock<ActiveDim, LiveDim> gain, kActive, resetGain, liveEta;
  Eigen::Matrix<double, ActiveDim, ActiveDim> etaEta;
  Eigen::Matrix<double, LiveDim, 1> kh;
  Eigen::Matrix<double, LiveDim, LiveDim> aTop18, qKTop18;
  Eigen::Matrix<double, LiveDim, Eigen::Dynamic> wTop18;
  CollectiveAnchorScratch<ActiveDim> anchor;
  // The considered calibration's whitened sensitivity Delta = C (J_x + E) - sum_r T_r J_r (ActiveDim x dTheta;
  // no columns without one), and what it adds to Cov(x_L, z) and to Cov(z).
  Eigen::Matrix<double, ActiveDim, Eigen::Dynamic, Eigen::ColMajor, ActiveDim, fe_export_v2::kMaxThetaCols> deltaTheta;
  ClusterLiveActiveBlock<ActiveDim, LiveDim> thetaCross;
  Eigen::Matrix<double, ActiveDim, ActiveDim> thetaInnovation;
  Eigen::Matrix<double, ActiveDim, 3> velocityRows = Eigen::Matrix<double, ActiveDim, 3>::Zero();
  Eigen::Matrix<double, ActiveDim, ActiveDim> rowNoise = Eigen::Matrix<double, ActiveDim, ActiveDim>::Identity();
  Eigen::Matrix<double, ActiveDim, ActiveDim> sharedNoise = Eigen::Matrix<double, ActiveDim, ActiveDim>::Zero();
  Eigen::Matrix<double, ActiveDim, ActiveDim> tailNoise = Eigen::Matrix<double, ActiveDim, ActiveDim>::Zero();
  bool decoupledLivePrior = false;
};

// The direction of the specific force an accelerometer at rest reads, its bias still in it: with g the gravity
// in the world and b_a the bias, a = -R^T g + b_a and h = a / |a|. The Jacobians are of h for the right
// perturbation R Exp(theta), for b_a, and for the gravity's own tangent, g + gravityTangent xi.
struct GravityAlignModel
{
  // Where the three blocks stand among the companion's live coordinates.
  static constexpr int kLiveRotation = 3;
  static constexpr int kLiveAccelBias = 12;
  static constexpr int kLiveGravity = 15;
  using Jacobian = Eigen::Matrix<double, 3, fe_export_v2::kLiveUpdateDim>;
  Eigen::Vector3d hBody = Eigen::Vector3d::Zero();
  Eigen::Matrix3d attitude = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d accelBias = Eigen::Matrix3d::Zero();
  Eigen::Matrix<double, 3, 2> gravity = Eigen::Matrix<double, 3, 2>::Zero();

  Jacobian liveJacobian() const
  {
    Jacobian h = Jacobian::Zero();
    h.block<3, 3>(0, kLiveRotation) = attitude;
    h.block<3, 3>(0, kLiveAccelBias) = accelBias;
    h.block<3, 2>(0, kLiveGravity) = gravity;
    return h;
  }
};

inline GravityAlignModel evaluateStationaryGravityAlignModel(const Eigen::Matrix3d & bodyToWorld,
                                                             const Eigen::Vector3d & gravityWorld,
                                                             const Eigen::Vector3d & accelBias,
                                                             const Eigen::Matrix<double, 3, 2> & gravityTangent)
{
  GravityAlignModel model;
  const Eigen::Vector3d s = -(bodyToWorld.transpose() * gravityWorld);
  const Eigen::Vector3d a = s + accelBias;
  const double norm = a.norm();
  model.hBody = a / norm;
  // d h / d a: the part of a change across h, over the length the normalisation drops.
  const Eigen::Matrix3d across = (Eigen::Matrix3d::Identity() - model.hBody * model.hBody.transpose()) / norm;
  Eigen::Matrix3d sCross;
  sCross << 0, -s.z(), s.y(), s.z(), 0, -s.x(), -s.y(), s.x(), 0;
  model.attitude.noalias() = across * sCross;
  model.accelBias = across;
  model.gravity.noalias() = -across * bodyToWorld.transpose() * gravityTangent;
  return model;
}
}  // namespace lio_slam_core
