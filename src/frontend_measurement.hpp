// frontend_measurement.hpp — the front end's lidar measurement model, as the object the filter calls through its
// context entry, with the state it keeps between evaluations and the telemetry it leaves for the node.
#pragma once

#include <rclcpp/clock.hpp>

#include <Eigen/Core>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <fstream>
#include <robin_hood/robin_hood.h>
#include <variant>
#include <vector>

#include "cached_plane.hpp"
#include "frontend_params.hpp"
#include "frontend_point_types.hpp"
#include "ikfom_types.hpp"
#include "map_backend_reference.hpp"

namespace lio_slam_core::fe_export_v2
{
class SpatialKeyframeManager;
class FixedMapSkfCompanion;
}  // namespace lio_slam_core::fe_export_v2
namespace fast_lio
{
struct FrameAnchorBlocks;
struct CommittedWitnessRow
{
  Eigen::Vector3d body;
  double residual = 0.0;
  Eigen::Vector3d actualNormal;  // the row's normal as the filter read it: the float coefficients, not renormalized
  PlaneFitEigen fit;
  std::array<Eigen::Vector3d, NUM_MATCH_POINTS> points;
  std::array<MapPointIdentity, NUM_MATCH_POINTS> ids;
};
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
  std::vector<std::uint32_t> selected_raw_indices;
  std::vector<CommittedWitnessRow> committedRows;
  Eigen::Vector3d linearPos, linearExtrinsicPos;
  Eigen::Matrix3d linearRot, linearExtrinsicRot;
  std::uint32_t linearMapGeneration = 0;  // the map generation committedRows were matched against
  bool witnessBoundsValid = false;
  // Per point of the downsampled scan, sized before the parallel loops, which only index them.
  std::vector<float> res_last;
  std::vector<std::uint8_t> point_selected_surf;
  std::vector<double> gate_var, gate_nn0;   // the gate's inputs
  double total_residual = 0.0;              // the effective rows' residual sum on this evaluation
  std::vector<PointVector> Nearest_Points;  // each point's neighbours from its last search
  std::vector<std::vector<fast_lio::MapPointIdentity>> Nearest_Identities;
  fast_lio::MapIdentityStatus identity_status = fast_lio::MapIdentityStatus::kDisabled;
  // The neighbour set only moves on the iterations that search, so the 5x3 plane fit and the body-range scale in the
  // residual gate are invariant in between and are kept per point.
  std::vector<fast_lio::CachedPlane, Eigen::aligned_allocator<fast_lio::CachedPlane>> plane_cache;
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

/// What a point's row takes from the point's neighbours alone: the voxel of their fit's centre, the keyframe the
/// row is attached to and whether a neighbour is of this session's map and of no keyframe. It holds from the
/// search that found the neighbours to the next one, within one loan of the companion: read_under names both.
struct RowAttachment
{
  lio_slam_core::VoxelClusterKey voxel;
  std::uint64_t read_under = 0;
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
  std::vector<lio_slam_core::ClusterLidarRow<6>> pose_rows;
  std::vector<lio_slam_core::ClusterLidarRow<kPoseAndExtrinsicDim>> extrinsic_rows;
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes;
  robin_hood::unordered_flat_map<lio_slam_core::VoxelClusterKey, std::size_t, lio_slam_core::VoxelClusterKeyHash>
    cluster_of;
  std::variant<std::monostate, PoseSolver, ExtrinsicSolver> solver;
  std::size_t capacity = 0;
  const lio_slam_core::SaturatedLidarNormalEquations<6> * pose_equations = nullptr;
  lio_slam_core::HitKeyframePrior keyframes;
  // The hit keyframes that keyframes.liveAnchor and keyframes.anchor were read for. Neither block moves with the
  // filter's iterate, so both stand while one scan's evaluations hit the same keyframes in the same order;
  // empty: none are read.
  std::vector<std::uint16_t> covariance_slots;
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
  // The attitude the last evaluation's rows were linearised at.
  Eigen::Quaterniond linearization_rot = Eigen::Quaterniond::Identity();
};

/// The lidar measurement model of the iterated update. The node holds one by value and binds it with
/// init_dyn_share_context; the filter keeps its address until the node clears that binding, so it is neither copied
/// nor moved.
class FrontendMeasurement
{
public:
  /// params is the node's configuration, read from the first evaluation on: the node passes it before reading its
  /// parameters, and it must outlive this object.
  explicit FrontendMeasurement(const FrontendParams & params) : params_(params) {}
  ~FrontendMeasurement() = default;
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
  void resizeNeighbours(std::size_t count) { scratch_.Nearest_Points.resize(count); }

  /// One evaluation at the filter's current iterate: fills data's rows, or sets data.valid to false when no point
  /// is usable.
  void evaluate(state_ikfom & state,
                esekfom::dyn_share_datastruct<double> & data,
                const MeasurementInputs & inputs,
                const MeasurementOutputs & outputs);

  /// The evaluations from here on name each row's keyframe in this companion, whose covariance scanTransition
  /// carries to the filter's prior; null ends the loan, and no row has a keyframe. Nothing read from an earlier
  /// loan is kept.
  void lendKeyframes(const lio_slam_core::fe_export_v2::FixedMapSkfCompanion * companion,
                     const lio_slam_core::fe_export_v2::LiveStateMatrix & scanTransition)
  {
    clusters_.companion = companion;
    clusters_.scan_transition = scanTransition;
    forgetKeyframeReads();
  }

  const MeasurementTelemetry & telemetry() const { return telemetry_; }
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
  /// Reduces the last valid evaluation's rows to per-anchor blocks. out.mapGeneration is read: rows matched
  /// against another generation are not attributed to it (kMapGenerationChanged, no rows, no blocks).
  void collectCompanionLidarWitness(const lio_slam_core::fe_export_v2::SpatialKeyframeManager & manager,
                                    FrameAnchorBlocks & out) const;
  /// The effectiveRows collectCompanionLidarWitness() reports for a map of that generation, without reducing a
  /// row: the last valid evaluation's rows, and none of them where it would find them matched against another
  /// generation.
  std::size_t committedEffectiveRows(std::uint32_t mapGeneration) const;

private:
  void reduceToClusters(const state_ikfom & state, esekfom::dyn_share_datastruct<double> & data, int rows);
  // Drops what the evaluations kept of the companion's keyframes and of the points' neighbours.
  void forgetKeyframeReads()
  {
    clusters_.covariance_slots.clear();
    ++clusters_.attachment_epoch;
  }

  const FrontendParams & params_;
  MeasurementScratch scratch_;
  MeasurementClusters clusters_;
  MeasurementTelemetry telemetry_;
  rclcpp::Clock spectrum_clock_{RCL_STEADY_TIME};  // throttles the [DEGEN-SPECTRUM] trace
};
}  // namespace fast_lio
