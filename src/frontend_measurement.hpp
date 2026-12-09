// frontend_measurement.hpp — the front end's lidar measurement model, as the object the filter calls through its
// context entry, with the state it keeps between evaluations and the telemetry it leaves for the node.
#pragma once

#include <rclcpp/clock.hpp>

#include <Eigen/Core>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_types.hpp>
#include <fstream>
#include <memory>
#include <robin_hood/robin_hood.h>
#include <vector>

#include "cached_plane.hpp"
#include "export_imu_substep.hpp"
#include "frontend_params.hpp"
#include "frontend_point_types.hpp"
#include "ikfom_esekf_extern.hpp"
#include "ikfom_types.hpp"
#include "map_backend_reference.hpp"
#include "scan_coherent_pose_noise.hpp"

namespace lio_slam_core
{
template<int Dim>
class ClusterWoodburySolver;
}  // namespace lio_slam_core
namespace lio_slam_core::fe_export_v2
{
class SpatialKeyframeManager;
class FixedMapSkfCompanion;
}  // namespace lio_slam_core::fe_export_v2
namespace fast_lio
{
struct FrameAnchorBlocks;
/// The filter's prior covariance, as esekf::get_P() returns it.
using PriorCovariance = Eigen::Matrix<double, state_ikfom::DOF, state_ikfom::DOF>;

/// What one evaluation reads of the node's scan. The caller binds it for that call only; nothing stores it.
struct MeasurementInputs
{
  const PriorCovariance & prior_covariance;  // the filter's covariance, read at each call
  MapBackend & map;                          // the local map the correspondences are searched in
  PointCloudXYZI & body;                     // the downsampled scan, body frame
  PointCloudXYZI & world;                    // the same points in the world frame, written at each call
  int point_count;                           // the downsampled scan's point count
  double scan_end_time;                      // the scan's end time; it keys the ground-plane cache
  double far_fraction;                       // fraction of the raw points beyond far_range, for the spectrum trace
  bool degeneracy_debug;                     // fill the residual range bins
  const ScanDeskewSummary & scan_deskew;     // the scan's IMU propagation, for the error its points share
};

/// Where one evaluation writes the node's per-scan values. The references write through at the statements that wrote
/// these values before, so an evaluation that stops early leaves them as it always did.
struct MeasurementOutputs
{
  int & effective_rows;             // the rows of this evaluation
  int & iterations;                 // evaluations so far on this scan
  double & mean_residual;           // the effective rows' mean residual
  bool dump_scan_active;            // this scan lies inside a correspondence dump window
  int & dump_iteration;             // dumped evaluations so far on this scan
  std::ofstream & dump_rows;        // the per-point correspondence dump
  std::ofstream & dump_iterations;  // the per-evaluation correspondence dump
};

/// What the evaluations leave for the node's decisions and traces, read through FrontendMeasurement::telemetry().
struct MeasurementTelemetry
{
  /// Body-range bins of the [RES] trace: 0-2, 2-5, 5-10, 10-20, 20-40 and 40+ m.
  static constexpr int kResBins = 6;

  // The scan's time in matching and in building the rows, summed over its evaluations. A correspondence search only
  // runs on the evaluations the filter declares converged, so the matching time of the two kinds is also kept apart:
  // that split says whether the cost is the search or the residual and plane work around it.
  double match_time = 0.0;
  double match_search_time = 0.0;
  double match_nosearch_time = 0.0;
  double solve_time = 0.0;
  int ekf_search_iters = 0;  // the scan's evaluations that searched
  // Position-observability metric of the last evaluation: eigenvalues of the normal information matrix
  // M = sum(n n^T) over the matched plane normals. pos_obs_z_weak = |Z component| of the weakest eigenvector; →1
  // means Z is the least-constrained direction (degenerate Z).
  double pos_obs_eig_min = 0.0;
  double pos_obs_eig_max = 0.0;
  double pos_obs_z_weak = 0.0;
  Eigen::Matrix3d pos_obs_M = Eigen::Matrix3d::Zero();  // M itself (world frame), for the [SCAN] trace
  // The correspondence gate (FrontendParams::corr_gate is the policy) on the last evaluation: the matches it refused,
  // and the scan's robust residual scale (1.4826 MAD).
  std::atomic<int> corr_gate_rejected{0};
  double corr_gate_scan_sigma = 0.0;
  // The roll/pitch information of the last evaluation that built rows, which the roll/pitch consider rule reads.
  double lidar_rot_obs_rp_min = 0.0;
  // The last reduction's rotation information, the attitude block of its normal equations once the scan's shared
  // error is in them (scan_coherent_pose_noise.hpp): its eigenvalues ascending, rad^-2. And its plane clusters.
  std::array<double, 3> g_rot_eig{0.0, 0.0, 0.0};
  std::size_t cluster_count = 0;
  // [RES] trace: the converged point-to-plane residual by body-range bin, count and sum of squares, from the last
  // evaluation (only while the node's degeneracy_debug is on).
  int res_bin_n[kResBins] = {0};
  double res_bin_ss[kResBins] = {0.0};
  // Neighbour refresh (FrontendParams::nn_refresh_gate_en is the policy) over the scan: the largest would-be refresh
  // shift (m) and the searches the gate skipped.
  double nn_max_shift = 0.0;
  int nn_skips = 0;
};

/// What the evaluations keep for each other: the per-point correspondence storage and the neighbour cache. Only the
/// measurement model reads it.
struct MeasurementScratch
{
  using PlaneCache = std::vector<fast_lio::CachedPlane, Eigen::aligned_allocator<fast_lio::CachedPlane>>;
  std::vector<std::uint32_t> selected_raw_indices;
  // The scan's last valid evaluation, as its witness reads it (collectCompanionLidarWitness): the pose and the
  // map generation its rows were matched at. Its rows are the compacted ones (selected_raw_indices,
  // laserCloudOri, corr_normvect) and its supports the searched ones (Nearest_Points, Nearest_Identities,
  // plane_cache). An evaluation that compacts takes the held_ storage below for its rows and leaves the valid
  // one's there, and one that searches does the same with the supports: an evaluation that selects no row
  // overwrites neither, and nothing is copied.
  bool committed = false;
  bool committed_rows_held = false;      // its rows are in the held_ storage
  bool committed_supports_held = false;  // its supports are in the held_ storage
  Eigen::Vector3d linearPos, linearExtrinsicPos;
  Eigen::Matrix3d linearRot, linearExtrinsicRot;
  std::uint32_t linearMapGeneration = 0;
  std::vector<std::uint32_t> held_raw_indices;
  PointCloudXYZI held_cloud_ori, held_normvect;
  std::vector<PointVector> held_points;
  std::vector<std::vector<fast_lio::MapPointIdentity>> held_identities;
  PlaneCache held_planes;
  // Per point of the downsampled scan, sized before the parallel loops, which only index them.
  std::vector<float> res_last;
  std::vector<std::uint8_t> point_selected_surf;
  std::vector<double> gate_var, gate_nn0;   // the gate's inputs
  std::vector<double> gate_res_scratch;     // reusable scratch for MAD residual scale (zero steady-state alloc)
  double total_residual = 0.0;              // the effective rows' residual sum on this evaluation
  std::vector<PointVector> Nearest_Points;  // each point's neighbours from its last search
  std::vector<std::vector<fast_lio::MapPointIdentity>> Nearest_Identities;
  // The squared distances a point's search fills and reads at once: kept per point, a search allocates nothing.
  std::vector<std::vector<float>> nearest_sq_dist;
  fast_lio::MapIdentityStatus identity_status = fast_lio::MapIdentityStatus::kDisabled;
  // The neighbour set only moves on the iterations that search, so the 5x3 plane fit and the body-range scale in the
  // residual gate are invariant in between and are kept per point.
  PlaneCache plane_cache;
  // Neighbour refresh: the pose of the last search.
  V3D nn_last_search_pos = V3D::Zero();
  M3D nn_last_search_rot = M3D::Identity();
  bool nn_have_last_search = false;
  // Per point, the plane normal with the residual in intensity; per effective row, the point and its normal.
  PointCloudXYZI normvec{100000, 1};
  PointCloudXYZI laserCloudOri{100000, 1};
  PointCloudXYZI corr_normvect{100000, 1};
};

/// Columns of a lidar row as the measurement model writes it: the pose and the lidar extrinsic. A configuration
/// that holds the extrinsic fixed reduces the pose's columns alone.
inline constexpr int kPoseAndExtrinsicDim = 12;

/// What a point's row takes from the point's neighbours alone: the voxel of their fit's centre, by its key and
/// by its number among the voxels of the same search, the keyframe the row is attached to and whether a
/// neighbour is of this session's map and of no keyframe. It holds from the search that found the neighbours to
/// the next one, within one loan of the companion. read_under names the search the key and the voxel's number
/// were read under, keyframe_under the one slot and unanchored were: the keyframe is read first, when the
/// evaluation drops the rows no keyframe holds, and the voxel only for the rows that remain.
struct RowAttachment
{
  lio_slam_core::VoxelClusterKey key;
  std::uint32_t voxel = 0;
  std::uint64_t read_under = 0;
  std::uint64_t keyframe_under = 0;
  std::uint16_t slot = lio_slam_core::kNoAnchorSlot;
  bool unanchored = false;
};

/// The rows of one evaluation as the clustered update takes them (cluster_woodbury_solver.hpp): each row with the
/// plane cluster of its fit, 0.30 m voxels of the fits' centres, and the keyframe that wrote its nearest map
/// point. Only the solver of the configured width exists, from the first scan on (prepareScan). The buffers keep
/// their storage between evaluations.
struct MeasurementClusters
{
  using PoseSolver = lio_slam_core::ClusterWoodburySolver<6>;
  using ExtrinsicSolver = lio_slam_core::ClusterWoodburySolver<kPoseAndExtrinsicDim>;
  // A voxel's cluster among the rows of the evaluation named: the clusters are numbered as their first rows come.
  struct VoxelCluster
  {
    std::uint64_t evaluation = 0;
    std::size_t cluster = 0;
  };
  std::vector<lio_slam_core::ClusterLidarRow<6>> pose_rows;
  std::vector<lio_slam_core::ClusterLidarRow<kPoseAndExtrinsicDim>> extrinsic_rows;
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes;
  // The voxels of the fits found under voxel_epoch, numbered as rows first name them, and each one's cluster.
  robin_hood::unordered_flat_map<lio_slam_core::VoxelClusterKey, std::uint32_t, lio_slam_core::VoxelClusterKeyHash>
    voxel_of;
  std::vector<VoxelCluster> voxel_cluster;
  std::uint64_t voxel_epoch = 0;
  std::uint64_t evaluation = 0;
  std::unique_ptr<PoseSolver> pose_solver;
  std::unique_ptr<ExtrinsicSolver> extrinsic_solver;
  std::size_t capacity = 0;
  const lio_slam_core::SaturatedLidarNormalEquations<6> * pose_equations = nullptr;
  lio_slam_core::HitKeyframePrior keyframes;
  // Whether keyframes was read under this loan, and for which hit keyframes. None of its blocks moves with the
  // filter's iterate, so they stand while one scan's evaluations hit the same keyframes.
  bool keyframes_read = false;
  std::vector<std::uint16_t> covariance_slots;
  // The last pose update considered the fixed calibration the loan's companion carries (HitKeyframePrior::thetaCov),
  // with its pose sensitivity at that evaluation's iterate. Both stand after the loan, for the update's witness.
  bool calibration_considered = false;
  CalibrationPoseMatrix calibration_pose = CalibrationPoseMatrix::Zero();
  // The pose the scan's update starts from, read at its first evaluation: a keyframe's error is carried to the
  // scan's pose there, whichever iterate the rows are linearised at, and the filter takes it on to the iterate's
  // tangent.
  Eigen::Vector3d prior_pos = Eigen::Vector3d::Zero();
  Eigen::Vector3d prior_vel = Eigen::Vector3d::Zero();
  Eigen::Matrix3d prior_to_body = Eigen::Matrix3d::Identity();
  bool prior_pose_read = false;
  bool gauge_separated_ledger_gain = false;
  // Per point of the scan. An entry stands while attachment_epoch is the one it was read under: a search, a new
  // scan and a new loan each start another.
  std::vector<RowAttachment> attachments;
  std::uint64_t attachment_epoch = 1;
  // A row matched a point of this session's map that no keyframe of the companion holds: the update treats that
  // point as exact.
  bool unanchored_rows = false;
  // The export companion while a scan's update borrows it (lendKeyframes), holding the keyframes as of the last
  // scan, and the scan's prediction over its live state: that carries the keyframes' covariance with the last
  // scan's state to this scan's prior. Null: no row has a keyframe.
  const lio_slam_core::fe_export_v2::FixedMapSkfCompanion * companion = nullptr;
  lio_slam_core::fe_export_v2::LiveStateMatrix scan_transition;
  lio_slam_core::fe_export_v2::LiveThetaMatrix pre_theta;
  bool has_pre_theta = false;
  lio_slam_core::fe_export_v2::LiveXiMatrix pre_xi;
  bool has_pre_xi = false;
  double scan_xi_decay = 1.0;
  // The attitude the last evaluation's rows were linearised at.
  Eigen::Quaterniond linearization_rot = Eigen::Quaterniond::Identity();
};

/// The keyframe the row of scan point `point` is attached to, as the borrowed companion numbers its keyframes: the
/// one that wrote the nearest of the map points its plane is fitted to that a keyframe holds; kNoAnchorSlot when
/// every one of them is of the prior map. Every point of the fit moves the plane, so one that is neither of the
/// prior map nor held by a keyframe sets unanchored, whichever keyframe the row is attached to; without map point
/// identities every row is unanchored. Neighbours of one write share a verdict and are looked up once. Reads
/// scratch's identity status and, with identities, the point's neighbour identities.
std::uint16_t rowKeyframe(const MeasurementScratch & scratch,
                          std::uint32_t point,
                          const lio_slam_core::fe_export_v2::FixedMapSkfCompanion * companion,
                          bool & unanchored);

/// The hit keyframes' share of HitKeyframePrior::gaugeAnchorTheta, read once per frame: with up the gravity state's
/// up in the odometry frame and a_r the anchorTheta rows of keyframe r (attitude in the odometry frame),
/// out_r = [-B_r w_r; w_r] with w_r = (I - up up^T) a_r,rot and B_r the lever block of gamma[r]. out holds rows for
/// every hit keyframe and anchorTheta's columns (HitKeyframePrior::prepareAnchorSensitivity()).
void fillGaugeAnchorTheta(const std::vector<lio_slam_core::fe_export_v2::Matrix6d> & gamma,
                          const Eigen::MatrixXd & anchorTheta,
                          const Eigen::Vector3d & up,
                          Eigen::MatrixXd & out);

/// HitKeyframePrior::gaugeLiveTheta and gaugePoseTheta at one evaluation, from its liveTheta and poseTheta: the
/// frame's up is u = rotation^T up.
void fillGaugePoseTheta(const Eigen::Matrix3d & rotation,
                        const Eigen::Vector3d & up,
                        lio_slam_core::HitKeyframePrior & prior);

/// The lidar measurement model of the iterated update. The node holds one by value and binds it with
/// init_dyn_share_context; the filter keeps its address until the node clears that binding, so it is neither copied
/// nor moved.
class FrontendMeasurement
{
public:
  /// params is the node's configuration, read from the first evaluation on: the node passes it before reading its
  /// parameters, and it must outlive this object.
  explicit FrontendMeasurement(const FrontendParams & params);
  ~FrontendMeasurement();
  FrontendMeasurement(const FrontendMeasurement &) = delete;
  FrontendMeasurement & operator=(const FrontendMeasurement &) = delete;
  FrontendMeasurement(FrontendMeasurement &&) = delete;
  FrontendMeasurement & operator=(FrontendMeasurement &&) = delete;

  /// A new scan: clears the scan's timings, search count and neighbour-refresh telemetry, and drops every cached
  /// neighbour plane and the pose of the last search.
  void beginScan();
  /// Sizes the per-point storage for a downsampled scan of count points and sets point_count to count. A count the
  /// evaluation's int-indexed loops cannot hold returns false and changes neither.
  bool prepareScan(std::size_t count, int & point_count);
  void resizeNormals(std::size_t count) { scratch_.normvec.resize(count); }
  void resizeNeighbours(std::size_t count)
  {
    scratch_.Nearest_Points.resize(count);
    scratch_.held_points.resize(count);
    scratch_.nearest_sq_dist.resize(count);
  }

  /// One evaluation at the filter's current iterate: fills data's rows, or sets data.valid to false when no point
  /// is usable.
  void evaluate(state_ikfom & state,
                esekfom::dyn_share_datastruct<double> & data,
                const MeasurementInputs & inputs,
                const MeasurementOutputs & outputs);

  /// The evaluations from here on name each row's keyframe in this companion, whose covariance scanTransition
  /// (and optional pre-update parameter increment preTheta) carries to the filter's prior; null ends the loan,
  /// and no row has a keyframe. Nothing read from an earlier loan is kept.
  void lendKeyframes(const lio_slam_core::fe_export_v2::FixedMapSkfCompanion * companion,
                     const lio_slam_core::fe_export_v2::LiveStateMatrix & scanTransition,
                     const lio_slam_core::fe_export_v2::LiveThetaMatrix * preTheta = nullptr,
                     double scanXiDecay = 1.0,
                     const lio_slam_core::fe_export_v2::LiveXiMatrix * preXi = nullptr)
  {
    clusters_.companion = companion;
    clusters_.scan_transition = scanTransition;
    clusters_.has_pre_theta = preTheta != nullptr && preTheta->size() > 0;
    if (clusters_.has_pre_theta)
      clusters_.pre_theta = *preTheta;
    clusters_.scan_xi_decay = scanXiDecay;
    clusters_.has_pre_xi = preXi != nullptr && preXi->rows() > 0 && !preXi->isZero(0.0);
    if (clusters_.has_pre_xi)
      clusters_.pre_xi = *preXi;
    forgetKeyframeReads();
  }

  const MeasurementTelemetry & telemetry() const { return telemetry_; }
  void setDeskewUpdate(lio_slam_core::LidarDeskewUpdate * scan) { clusters_.keyframes.deskew = scan; }
  void setGaugeSeparatedLedgerGain(bool enable) noexcept { clusters_.gauge_separated_ledger_gain = enable; }
  /// Each point's neighbours from its last search, for the map update.
  const std::vector<PointVector> & nearestPoints() const { return scratch_.Nearest_Points; }
  fast_lio::MapIdentityStatus identityStatus() const { return scratch_.identity_status; }
  /// kOk: [i][j] identifies nearestPoints()[i][j], in the same search order. Cached searches
  /// reuse both arrays. Disabled/unsupported: empty, without allocating identity storage.
  /// Value copies, readable on the scan thread even during worker additions, valid until
  /// the next scan's first evaluate(). Ground-recovery neighbours are not fitted supports.
  /// Any unlabelled fitted support makes the entire update unavailable to ancestry consumers.
  const std::vector<std::vector<fast_lio::MapPointIdentity>> & nearestIdentities() const
  {
    return scratch_.Nearest_Identities;
  }
  /// The last evaluation's effective points, body frame.
  const PointCloudXYZI & effectCloud() const { return scratch_.laserCloudOri; }
  /// kOk: the distinct write poses (WritePoseKey) among the neighbours of the last evaluation's effective points;
  /// 0 otherwise. For the [SCAN] trace, on the scan thread after the scan's update.
  std::size_t effectiveWritePoses() const;
  /// Whether the last evaluation had a row whose map point no keyframe accounts for (MeasurementClusters).
  bool unanchoredRows() const { return clusters_.unanchored_rows; }
  /// The last evaluation's pose equations, whose hit_slots are the keyframes of the filter's update; null before
  /// the first one and where the lidar extrinsic is estimated.
  const lio_slam_core::SaturatedLidarNormalEquations<6> * poseEquations() const { return clusters_.pose_equations; }
  /// The attitude the last evaluation's rows, and so the update's gain, were linearised at: a row's sensitivity
  /// to the lidar extrinsic is its pose Jacobian turned by this attitude, not by the one the scan publishes.
  const Eigen::Quaterniond & linearizationRotation() const { return clusters_.linearization_rot; }
  /// Whether the last pose update considered the fixed calibration, and the calibration's pose sensitivity its
  /// gain took (calibrationAsPoseError() at the last evaluation's iterate).
  bool calibrationConsidered() const { return clusters_.calibration_considered; }
  const CalibrationPoseMatrix & calibrationPoseSensitivity() const { return clusters_.calibration_pose; }
  /// Reduces the last valid evaluation's rows to per-anchor blocks. out.mapGeneration is read: rows matched
  /// against another generation are not attributed to it (kMapGenerationChanged, no rows, no blocks).
  void collectCompanionLidarWitness(const lio_slam_core::fe_export_v2::SpatialKeyframeManager & manager,
                                    FrameAnchorBlocks & out) const;
  /// The effectiveRows collectCompanionLidarWitness() reports for a map of that generation, without reducing a
  /// row: the last valid evaluation's rows, and none of them where it would find them matched against another
  /// generation.
  std::size_t committedEffectiveRows(std::uint32_t mapGeneration) const;

private:
  // Reduces the rows to the normal equations of their clusters, with the pose error they all share in them
  // (scan_coherent_pose_noise.hpp; 6x6, position then the attitude in the body frame). end_rate is the body's
  // rate at the scan's end, which a time offset of the head moves the scan by.
  void reduceToClusters(const state_ikfom & state,
                        esekfom::dyn_share_datastruct<double> & data,
                        int rows,
                        const Eigen::Matrix<double, 6, 6> & shared_pose_error,
                        const Eigen::Vector3d & end_rate,
                        double scan_duration);
  // Drops what the evaluations kept of the companion's keyframes, of the points' neighbours and of the pose the
  // update started from.
  void forgetKeyframeReads()
  {
    clusters_.keyframes_read = false;
    clusters_.covariance_slots.clear();
    clusters_.prior_pose_read = false;
    ++clusters_.attachment_epoch;
  }

  const FrontendParams & params_;
  MeasurementScratch scratch_;
  MeasurementClusters clusters_;
  MeasurementTelemetry telemetry_;
  rclcpp::Clock spectrum_clock_{RCL_STEADY_TIME};  // throttles the [DEGEN-SPECTRUM] trace
};
}  // namespace fast_lio
