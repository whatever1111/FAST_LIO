// frontend_measurement.cpp — the front end's lidar measurement model: the phases of one evaluation, and the object
// that keeps their state between evaluations.
#include "frontend_measurement.hpp"

#include <rclcpp/logging.hpp>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <omp.h>
#include <robin_hood/robin_hood.h>
#include <so3_math.h>
#include <string>
#include <vector>

#include "cached_plane.hpp"
#include "correspondence_compaction.hpp"
#include "correspondence_gate.hpp"
#include "degeneracy_policy.hpp"
#include "export_imu_substep.hpp"
#include "map_point_identity.hpp"
#include "rp_consider.hpp"
#include "spatial_keyframe_witness.hpp"

#ifdef FASTLIO_TEST_HOOKS
#include "laser_mapping_test_hooks.hpp"

// The node's roll/pitch consider verdict for its scan, which the H-model exit record carries.
extern bool rp_consider_active;
extern std::uint64_t lifecycle_scan_seq;

namespace fast_lio_test
{
// Map point identity is always on. Its trace is not: only a run that asks with FLIO_MAP_POINT_IDENTITY=1 records
// each call's identities.
static bool identityTraceRequested()
{
  const char * value = std::getenv("FLIO_MAP_POINT_IDENTITY");
  return value != nullptr && std::string(value) == "1";
}

// The H-model call in progress, right after compaction.
static void reportHModelSelection(const fast_lio::MeasurementScratch & scratch,
                                  const fast_lio::MeasurementTelemetry & telemetry,
                                  const fast_lio::MeasurementInputs & inputs,
                                  const fast_lio::MeasurementOutputs & outputs,
                                  bool search_requested,
                                  bool searched)
{
  HModelSelection selection;
  selection.scan_end = inputs.scan_end_time;
  selection.call = outputs.iterations;
  selection.search_requested = search_requested;
  selection.searched = searched;
  selection.refresh_skips = telemetry.nn_skips;
  selection.refresh_max_shift = telemetry.nn_max_shift;
  selection.points = inputs.point_count;
  selection.selected = scratch.point_selected_surf.data();
  selection.residuals = scratch.res_last.data();
  selection.gate_rejected = telemetry.corr_gate_rejected.load(std::memory_order_relaxed);
  selection.gate_scan_sigma = telemetry.corr_gate_scan_sigma;
  selection.rows.resize(static_cast<std::size_t>(std::max(outputs.effective_rows, 0)));
  for (std::size_t i = 0; i < selection.rows.size(); ++i) {
    const PointType & point = scratch.laserCloudOri.points[i];
    const PointType & normal = scratch.corr_normvect.points[i];
    HModelRow & row = selection.rows[i];
    row.point[0] = point.x;
    row.point[1] = point.y;
    row.point[2] = point.z;
    row.normal[0] = normal.x;
    row.normal[1] = normal.y;
    row.normal[2] = normal.z;
    row.residual = normal.intensity;
    row.weight = 1.0;
  }
  afterHModelSelection(selection);
}

// The H-model call's exit.
static HModelExit hModelExit(const fast_lio::MeasurementTelemetry & telemetry,
                             const fast_lio::MeasurementInputs & inputs,
                             const fast_lio::MeasurementOutputs & outputs,
                             bool valid)
{
  HModelExit out;
  out.scan_end = inputs.scan_end_time;
  out.call = outputs.iterations;
  out.valid = valid;
  out.effective = outputs.effective_rows;
  out.mean_residual = outputs.mean_residual;
  out.pos_eig_min = telemetry.pos_obs_eig_min;
  out.pos_eig_max = telemetry.pos_obs_eig_max;
  out.pos_z_weak = telemetry.pos_obs_z_weak;
  out.rp_info_min = telemetry.lidar_rot_obs_rp_min;
  out.rp_consider = rp_consider_active;
  out.dump_written = valid && outputs.dump_scan_active && outputs.dump_rows.is_open();
  return out;
}
}  // namespace fast_lio_test
#endif

namespace
{
// Upper body-range edges of the [RES] residual bins (m).
constexpr int kResBins = fast_lio::MeasurementTelemetry::kResBins;
constexpr double kResBinEdges[kResBins] = {2.0, 5.0, 10.0, 20.0, 40.0, 1e9};

bool decideSearch(fast_lio::MeasurementScratch & scratch,
                  fast_lio::MeasurementTelemetry & telemetry,
                  const fast_lio::FrontendParams & params,
                  const fast_lio::MeasurementOutputs & outputs,
                  state_ikfom & s,
                  const esekfom::dyn_share_datastruct<double> & ekfom_data)
{
  bool searching = ekfom_data.converge;
  if (searching && scratch.nn_have_last_search) {
    // A point at range r moves by at most |dt| + r*|dtheta| between two states, so that
    // bound against the map resolution decides whether a refresh can change anything.
    const V3D dt = s.pos - scratch.nn_last_search_pos;
    const M3D dR = scratch.nn_last_search_rot.transpose() * s.rot.toRotationMatrix();
    const V3D dr = Log(dR);
    const double shift = dt.norm() + params.nn_refresh_ref_range * dr.norm();
    telemetry.nn_max_shift = std::max(telemetry.nn_max_shift, shift);
    if (params.nn_refresh_gate_en && shift < params.nn_refresh_min_shift) {
      searching = false;
      ++telemetry.nn_skips;
    }
  }
  if (searching) {
    scratch.nn_last_search_pos = s.pos;
    scratch.nn_last_search_rot = s.rot.toRotationMatrix();
    scratch.nn_have_last_search = true;
  }
  ++outputs.iterations;
  telemetry.ekf_search_iters += searching ? 1 : 0;
  scratch.total_residual = 0.0;
  return searching;
}

// [v11] the gate judges every residual against the prior's [pos, rot] covariance, which IKFoM keeps
// unchanged through the iterations; read it once per call.
bool gatePrior(fast_lio::MeasurementTelemetry & telemetry,
               const fast_lio::FrontendParams & params,
               const fast_lio::MeasurementInputs & inputs,
               Eigen::Matrix<double, 6, 6> & gate_P6)
{
  const bool gate_on = params.corr_gate.innovation_k > 0.0 || params.corr_gate.nn0_max > 0.0;
  if (params.corr_gate.innovation_k > 0.0) {
    gate_P6 = fast_lio::flooredPriorBlock(inputs.prior_covariance.block<6, 6>(0, 0),
                                          params.corr_gate.rot_sigma_floor_deg * M_PI / 180.0);
  }
  telemetry.corr_gate_rejected.store(0, std::memory_order_relaxed);
  return gate_on;
}

void prepareIdentities(fast_lio::MeasurementScratch & scratch, const fast_lio::MeasurementInputs & inputs)
{
  scratch.identity_status = fast_lio::mapPointIdentityStatus(inputs.map);
  if (scratch.identity_status != fast_lio::MapIdentityStatus::kOk)
    return;
  const std::size_t count = scratch.Nearest_Points.size();
  if (scratch.Nearest_Identities.size() != count)
    scratch.Nearest_Identities.resize(count);
  for (auto & identities : scratch.Nearest_Identities)
    identities.reserve(NUM_MATCH_POINTS);
}

/** closest surface search and residual computation **/
void matchPoints(fast_lio::MeasurementScratch & scratch,
                 const fast_lio::FrontendParams & params,
                 const fast_lio::MeasurementInputs & inputs,
                 state_ikfom & s,
                 bool searching,
                 bool gate_on,
                 const Eigen::Matrix<double, 6, 6> & gate_P6,
                 const Eigen::Vector3d & prior_vel,
                 double scan_duration,
                 bool redeskew_velocity)
{
  const V3D delta_vel = redeskew_velocity ? V3D(V3D(s.vel) - prior_vel) : V3D(V3D::Zero());
#ifdef MP_EN
  // Respect OMP_NUM_THREADS when set so the runtime CPU budget (cgroup
  // --cpus) can be honoured; the compile-time MP_PROC_NUM (8 on x86) would
  // otherwise spawn 8 OMP threads and oversubscribe a 4-CPU container,
  // starving the PGO node it shares cores with.
  {
    static const int omp_threads = []() {
      const char * e = std::getenv("OMP_NUM_THREADS");
      const int n = (e != nullptr) ? static_cast<int>(std::strtol(e, nullptr, 10)) : 0;
      return n > 0 ? n : MP_PROC_NUM;
    }();
    omp_set_num_threads(omp_threads);
  }
#pragma omp parallel for
#endif
  for (int i = 0; i < inputs.point_count; i++) {
    PointType & point_body = inputs.body.points[i];
    PointType & point_world = inputs.world.points[i];

    /* transform to world frame, including exact first-order velocity re-deskew across iEKF iterates */
    V3D p_body(point_body.x, point_body.y, point_body.z);
    V3D p_global(s.rot * (s.offset_R_L_I * p_body + s.offset_T_L_I) + s.pos);
    if (redeskew_velocity && scan_duration > 0.0) {
      const double t_pt = std::clamp(static_cast<double>(point_body.curvature) * 1e-3, 0.0, scan_duration);
      p_global += (t_pt - scan_duration) * delta_vel;
    }
    point_world.x = p_global(0);
    point_world.y = p_global(1);
    point_world.z = p_global(2);
    point_world.intensity = point_body.intensity;

    auto & points_near = scratch.Nearest_Points[i];

    auto & cached_plane = scratch.plane_cache[i];
    if (searching) {
      std::vector<float> & pointSearchSqDis = scratch.nearest_sq_dist[i];
      // A failed search/fit must not leave the previous neighbourhood usable.
      cached_plane.invalidate();
      if (scratch.identity_status == fast_lio::MapIdentityStatus::kOk)
        fast_lio::nearestSearchIdentified(
          inputs.map, point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis, scratch.Nearest_Identities[i]);
      else
        inputs.map.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
      if (points_near.size() >= NUM_MATCH_POINTS &&
          pointSearchSqDis[NUM_MATCH_POINTS - 1] <= fast_lio::kMaxNeighbourSquaredDistance) {
        cached_plane.fit<NUM_MATCH_POINTS>(points_near, fast_lio::kPlaneFitThreshold, std::sqrt(p_body.norm()));
      }
    }

    // Per-iteration selection is independent of the cached neighbours. A row
    // rejected by the residual or innovation gate can recover at the new pose.
    scratch.point_selected_surf[i] = false;
    if (!cached_plane.valid())
      continue;

    const Eigen::Matrix<float, 4, 1> & pabcd = cached_plane.coefficients();
    {
      const auto residual = cached_plane.evaluate(point_world.x, point_world.y, point_world.z);
      const float pd2 = residual.distance;
      // [v11] the gate's inputs, computed while `s` still names the state; the decision waits for the
      // whole scan's residual scale (below the loop)
      if (gate_on) {
        const V3D n_w(pabcd(0), pabcd(1), pabcd(2));
        const V3D point_this = s.offset_R_L_I * p_body + s.offset_T_L_I;
        const V3D A = point_this.cross(V3D(s.rot.conjugate() * n_w));
        scratch.gate_var[i] =
          params.corr_gate.innovation_k > 0.0 ? fast_lio::residualVariance(n_w, A, gate_P6, LASER_POINT_COV) : 0.0;
        scratch.gate_nn0[i] = 0.0;
        if (params.corr_gate.nn0_max > 0.0 && !points_near.empty()) {
          scratch.gate_nn0[i] = (V3D(points_near[0].x, points_near[0].y, points_near[0].z) - p_global).norm();
        }
      }
      if (residual.accepted) {
        scratch.point_selected_surf[i] = true;
        scratch.normvec.points[i].x = pabcd(0);
        scratch.normvec.points[i].y = pabcd(1);
        scratch.normvec.points[i].z = pabcd(2);
        scratch.normvec.points[i].intensity = pd2;
        scratch.res_last[i] = std::abs(pd2);
      }
    }
  }
}

// [v11] gate decision: the scan's robust residual scale is known only now.
void applyGate(fast_lio::MeasurementScratch & scratch,
               fast_lio::MeasurementTelemetry & telemetry,
               const fast_lio::FrontendParams & params,
               const fast_lio::MeasurementInputs & inputs,
               bool gate_on)
{
  telemetry.corr_gate_scan_sigma = 0.0;
  if (!gate_on) {
    return;
  }
  if (params.corr_gate.mad_scale > 0.0) {
    std::vector<double> & res = scratch.gate_res_scratch;
    res.clear();
    if (res.capacity() < static_cast<std::size_t>(inputs.point_count))
      res.reserve(static_cast<std::size_t>(inputs.point_count));
    for (int i = 0; i < inputs.point_count; i++) {
      if (scratch.point_selected_surf[i]) {
        res.push_back(scratch.normvec.points[i].intensity);
      }
    }
    telemetry.corr_gate_scan_sigma = fast_lio::robustResidualScale(res);
  }
  const double scan_floor = params.corr_gate.mad_scale * telemetry.corr_gate_scan_sigma;
#ifdef MP_EN
#pragma omp parallel for
#endif
  for (int i = 0; i < inputs.point_count; i++) {
    if (!scratch.point_selected_surf[i]) {
      continue;
    }
    const double pd2 = scratch.normvec.points[i].intensity;
    if (!fast_lio::correspondenceAdmitted(
          params.corr_gate, pd2, scratch.gate_var[i], scratch.gate_nn0[i], scan_floor)) {
      scratch.point_selected_surf[i] = false;
      telemetry.corr_gate_rejected.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

void compactRows(fast_lio::MeasurementScratch & scratch,
                 fast_lio::MeasurementTelemetry & telemetry,
                 const fast_lio::MeasurementInputs & inputs,
                 const fast_lio::MeasurementOutputs & outputs)
{
  outputs.effective_rows = 0;
  scratch.selected_raw_indices.clear();
  scratch.selected_raw_indices.reserve(static_cast<std::size_t>(inputs.point_count));
  if (inputs.degeneracy_debug) {
    std::fill(std::begin(telemetry.res_bin_n), std::end(telemetry.res_bin_n), 0);
    std::fill(std::begin(telemetry.res_bin_ss), std::end(telemetry.res_bin_ss), 0.0);
  }
  // res_last and point_selected_surf have the same extent; the compactor checks that extent and the point/normal
  // bounds before invoking this observer.
  outputs.effective_rows = static_cast<int>(fast_lio::compactSelectedCorrespondences(
    static_cast<std::size_t>(inputs.point_count),
    inputs.body,
    scratch.normvec,
    scratch.point_selected_surf,
    scratch.laserCloudOri,
    scratch.corr_normvect,
    [&](std::size_t i) {
      scratch.selected_raw_indices.push_back(static_cast<std::uint32_t>(i));
      scratch.total_residual += scratch.res_last[i];
      if (inputs.degeneracy_debug) {
        const PointType & pb = inputs.body.points[i];
        const double rng = std::sqrt(double(pb.x) * pb.x + double(pb.y) * pb.y + double(pb.z) * pb.z);
        int b = 0;
        while (b < kResBins - 1 && rng >= kResBinEdges[b])
          ++b;
        ++telemetry.res_bin_n[b];
        telemetry.res_bin_ss[b] += double(scratch.res_last[i]) * scratch.res_last[i];
      }
    }));
}

// Position-observability metric (degeneracy detector): eigenvalues of the
// normal information matrix M = sum(n n^T) over effective points. The min
// eigenvalue is the weakest-constrained position direction; if its
// eigenvector points along Z, the Z update is ill-conditioned.
void observePosition(const fast_lio::MeasurementScratch & scratch,
                     fast_lio::MeasurementTelemetry & telemetry,
                     const fast_lio::MeasurementOutputs & outputs)
{
  Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
  for (int i = 0; i < outputs.effective_rows; i++) {
    const PointType & np = scratch.corr_normvect.points[i];
    Eigen::Vector3d n(np.x, np.y, np.z);
    M.noalias() += n * n.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(M);
  telemetry.pos_obs_M = M;
  telemetry.pos_obs_eig_min = es.eigenvalues()(0);
  telemetry.pos_obs_eig_max = es.eigenvalues()(2);
  telemetry.pos_obs_z_weak = std::abs(es.eigenvectors()(2, 0));  // |Z| of weakest eigenvector
}

// The vertical in the body frame (the gravity state's own up), recomputed per iteration, and the roll/pitch
// information of this iteration's own rows: Σ AAᵀ restricted to the roll/pitch plane, its weakest eigenvalue. The
// roll/pitch consider rule reads that information (rp_consider.hpp).
void observeRollPitch(const fast_lio::MeasurementScratch & scratch,
                      fast_lio::MeasurementTelemetry & telemetry,
                      const fast_lio::MeasurementOutputs & outputs,
                      state_ikfom & s,
                      V3D & up_body)
{
  {
    V3D grav_w(s.grav[0], s.grav[1], s.grav[2]);
    const V3D up_w = grav_w.norm() > 1e-6 ? V3D(-grav_w.normalized()) : V3D(0.0, 0.0, 1.0);
    up_body = (s.rot.conjugate() * up_w).normalized();
  }
  M3D rot_info = M3D::Zero();
  for (int i = 0; i < outputs.effective_rows; i++) {
    const PointType & laser_p = scratch.laserCloudOri.points[i];
    const V3D point_this = s.offset_R_L_I * V3D(laser_p.x, laser_p.y, laser_p.z) + s.offset_T_L_I;
    const PointType & norm_p = scratch.corr_normvect.points[i];
    const V3D C(s.rot.conjugate() * V3D(norm_p.x, norm_p.y, norm_p.z));
    const V3D A(point_this.cross(C));
    rot_info += A * A.transpose();
  }
  telemetry.lidar_rot_obs_rp_min = fast_lio::rollPitchInformation(rot_info, up_body);
}

void buildRows(const fast_lio::MeasurementScratch & scratch,
               const fast_lio::FrontendParams & params,
               const fast_lio::MeasurementOutputs & outputs,
               state_ikfom & s,
               esekfom::dyn_share_datastruct<double> & ekfom_data)
{
  for (int i = 0; i < outputs.effective_rows; i++) {
    const PointType & laser_p = scratch.laserCloudOri.points[i];
    V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
    M3D point_be_crossmat;
    point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
    V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
    M3D point_crossmat;
    point_crossmat << SKEW_SYM_MATRX(point_this);

    /*** get the normal vector of closest surface/corner ***/
    const PointType & norm_p = scratch.corr_normvect.points[i];
    V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

    /*** calculate the Measuremnt Jacobian matrix H ***/
    V3D C(s.rot.conjugate() * norm_vec);
    V3D A(point_crossmat * C);
    if (params.extrinsic_est_en) {
      V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() * C);  // s.rot.conjugate()*norm_vec);
      ekfom_data.h_x.block<1, 12>(i, 0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B),
        VEC_FROM_ARRAY(C);
    } else {
      ekfom_data.h_x.block<1, 12>(i, 0) << norm_p.x, norm_p.y, norm_p.z, VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0;
    }

    /*** Measuremnt: distance to the closest surface/corner ***/
    ekfom_data.h(i) = -norm_p.intensity;
  }
}

// [DEGEN-SPECTRUM]: the position information of the rows as built. The Schur complement over the rotation columns
// (raw and as shares of the rows) beside the raw translation block: the gap between them is what rotation explains
// away.
void traceSpectrum(const fast_lio::FrontendParams & params,
                   rclcpp::Clock & spectrum_clock,
                   const fast_lio::MeasurementInputs & inputs,
                   const fast_lio::MeasurementOutputs & outputs,
                   const esekfom::dyn_share_datastruct<double> & ekfom_data)
{
  const auto H_t = ekfom_data.h_x.leftCols(3);
  const auto H_r = ekfom_data.h_x.middleCols(3, 3);
  const Eigen::Matrix3d H_tt = H_t.transpose() * H_t;
  const Eigen::Matrix3d H_tr = H_t.transpose() * H_r;
  const Eigen::Matrix3d H_rr = H_r.transpose() * H_r;
  const Eigen::Vector3d tt = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(H_tt).eigenvalues();
  const Eigen::Vector3d ab =
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(
      fast_lio::schurPositionInformation(H_tt, H_tr, H_rr, params.degeneracy_params.schur_ridge))
      .eigenvalues();
  const Eigen::Vector3d sh = ab / static_cast<double>(outputs.effective_rows);
  RCLCPP_INFO_THROTTLE(rclcpp::get_logger("laser_mapping"),
                       spectrum_clock,
                       2000,
                       "[DEGEN-SPECTRUM] shares [%.3f %.3f %.3f] sum=%.3f | judged raw [%.1f %.1f %.1f] | "
                       "H_tt raw [%.1f %.1f %.1f] | effct=%d far_frac=%.2f",
                       sh(0),
                       sh(1),
                       sh(2),
                       sh.sum(),
                       ab(0),
                       ab(1),
                       ab(2),
                       tt(0),
                       tt(1),
                       tt(2),
                       outputs.effective_rows,
                       inputs.far_fraction);
}

void writeDump(const fast_lio::MeasurementScratch & scratch,
               const fast_lio::MeasurementTelemetry & telemetry,
               const fast_lio::MeasurementInputs & inputs,
               const fast_lio::MeasurementOutputs & outputs,
               state_ikfom & s,
               bool searching,
               const V3D & up_body)
{
  const int iter = outputs.dump_iteration++;
  const V3D sensor_w = s.rot * s.offset_T_L_I + s.pos;
  // The held and the projected columns stay in the layout and read 0: nothing holds the attitude or projects the
  // rows.
  outputs.dump_iterations << std::setprecision(15) << inputs.scan_end_time << ',' << iter << ','
                          << outputs.effective_rows << ",0," << std::setprecision(6) << telemetry.lidar_rot_obs_rp_min
                          << ',' << up_body(0) << ',' << up_body(1) << ',' << up_body(2) << ',' << int(searching)
                          << ",0\n";
  for (int i = 0; i < inputs.point_count; i++) {
    const bool eff = scratch.point_selected_surf[i];
    if (!eff && iter > 0) {
      continue;
    }
    const auto & pb = inputs.body.points[i];
    const V3D p_body(pb.x, pb.y, pb.z);
    const V3D point_this = s.offset_R_L_I * p_body + s.offset_T_L_I;
    const auto & pwp = inputs.world.points[i];
    const V3D pw(pwp.x, pwp.y, pwp.z);
    const auto & near = scratch.Nearest_Points[i];
    const int n_near = static_cast<int>(near.size());
    double nn0 = -1.0, nn4 = -1.0, lam0 = -1.0, lam1 = -1.0, lam2 = -1.0, d_in = -1.0, plane_rms = -1.0;
    if (n_near > 0) {
      nn0 = (V3D(near[0].x, near[0].y, near[0].z) - pw).norm();
      if (n_near >= NUM_MATCH_POINTS) {
        const auto & q = near[NUM_MATCH_POINTS - 1];
        nn4 = (V3D(q.x, q.y, q.z) - pw).norm();
      }
      V3D c = V3D::Zero();
      for (const auto & q : near) {
        c += V3D(q.x, q.y, q.z);
      }
      c /= double(n_near);
      M3D S = M3D::Zero();
      for (const auto & q : near) {
        const V3D d = V3D(q.x, q.y, q.z) - c;
        S += d * d.transpose();
      }
      S /= double(n_near);
      Eigen::SelfAdjointEigenSolver<M3D> es(S);
      lam0 = es.eigenvalues()(0);
      lam1 = es.eigenvalues()(1);
      lam2 = es.eigenvalues()(2);
      const V3D nrm = es.eigenvectors().col(0);
      const V3D d = pw - c;
      d_in = (d - nrm * nrm.dot(d)).norm();
      if (scratch.plane_cache[i].valid()) {
        const Eigen::Matrix<float, 4, 1> & pl = scratch.plane_cache[i].coefficients();
        double ss = 0.0;
        for (const auto & q : near) {
          const double dd = pl(0) * q.x + pl(1) * q.y + pl(2) * q.z + pl(3);
          ss += dd * dd;
        }
        plane_rms = std::sqrt(ss / double(n_near));
      }
    }
    double pd2 = 0.0, nx = 0.0, ny = 0.0, nz = 0.0, ax = 0.0, ay = 0.0, az = 0.0, cosv = 0.0;
    if (eff) {
      const auto & np = scratch.normvec.points[i];
      nx = np.x;
      ny = np.y;
      nz = np.z;
      pd2 = np.intensity;
      const V3D n(nx, ny, nz);
      const V3D C = s.rot.conjugate() * n;
      const V3D A = point_this.cross(C);
      ax = A(0);
      ay = A(1);
      az = A(2);
      const V3D dv = pw - sensor_w;
      cosv = dv.norm() > 1e-6 ? std::abs(n.dot(dv)) / dv.norm() : 0.0;
    }
    // The w column stays in the layout and reads 1: every row keeps its whole weight.
    outputs.dump_rows << std::setprecision(15) << inputs.scan_end_time << ',' << iter << ',' << i << ',' << int(eff)
                      << std::setprecision(5) << ',' << p_body.norm() << ',' << point_this(0) << ',' << point_this(1)
                      << ',' << point_this(2) << ',' << nx << ',' << ny << ',' << nz << ',' << pd2 << ',' << ax << ','
                      << ay << ',' << az << ',' << nn0 << ',' << nn4 << ',' << n_near << ','
                      << int(scratch.plane_cache[i].valid()) << ',' << plane_rms << ',' << lam0 << ',' << lam1 << ','
                      << lam2 << ',' << d_in << ',' << cosv << ",1," << pw(2) << ',' << pw(0) << ',' << pw(1) << '\n';
  }
}
}  // namespace

namespace fast_lio
{
namespace
{
// An evaluation that searches writes every point's neighbours, identities and plane anew. Where the live ones
// are the last valid evaluation's, they move to the held storage first and the search fills what was held.
void holdCommittedSupports(MeasurementScratch & scratch)
{
  if (!scratch.committed || scratch.committed_supports_held)
    return;
  scratch.Nearest_Points.swap(scratch.held_points);
  scratch.Nearest_Identities.swap(scratch.held_identities);
  scratch.plane_cache.swap(scratch.held_planes);
  scratch.committed_supports_held = true;
}

// Two clouds exchange their points; none is copied.
void exchangePoints(PointCloudXYZI & a, PointCloudXYZI & b)
{
  a.points.swap(b.points);
  std::swap(a.width, b.width);
  std::swap(a.height, b.height);
}

// Every evaluation compacts its rows anew, and one that selects none leaves them empty: the last valid
// evaluation's move to the held storage first.
void holdCommittedRows(MeasurementScratch & scratch)
{
  if (!scratch.committed || scratch.committed_rows_held)
    return;
  scratch.selected_raw_indices.swap(scratch.held_raw_indices);
  exchangePoints(scratch.laserCloudOri, scratch.held_cloud_ori);
  exchangePoints(scratch.corr_normvect, scratch.held_normvect);
  scratch.committed_rows_held = true;
}

// The pose the scan's update starts from is the one its first evaluation is at (MeasurementClusters::prior_pos).
void readPriorPose(MeasurementClusters & clusters, const state_ikfom & state)
{
  if (clusters.prior_pose_read)
    return;
  clusters.prior_pos = state.pos;
  clusters.prior_vel = state.vel;
  clusters.prior_to_body = state.rot.toRotationMatrix().transpose();
  clusters.prior_pose_read = true;
}

// This evaluation is the scan's last valid one so far: its rows and supports are the live ones, with the pose
// and the map generation they were matched at.
void commitWitness(MeasurementScratch & scratch, const MeasurementInputs & inputs, const state_ikfom & state)
{
  scratch.linearPos = state.pos;
  scratch.linearRot = state.rot.toRotationMatrix();
  scratch.linearExtrinsicPos = state.offset_T_L_I;
  scratch.linearExtrinsicRot = state.offset_R_L_I.toRotationMatrix();
  scratch.linearMapGeneration = mapGeneration(inputs.map).value_or(0);
  scratch.committed = true;
  scratch.committed_rows_held = false;
  scratch.committed_supports_held = false;
}

// The last valid evaluation's rows and supports, wherever they stand: row r is the compacted row r, the one
// buildRows turned into the filter's row r, of the scan point raw[r], whose supports are those of that point.
struct CommittedWitness
{
  const std::vector<std::uint32_t> & raw;
  const PointCloudXYZI & body;     // the rows' points, body frame
  const PointCloudXYZI & normals;  // the rows' normals as the filter read them, the residual in intensity
  const std::vector<PointVector> & points;
  const std::vector<std::vector<MapPointIdentity>> & identities;
  const MeasurementScratch::PlaneCache & planes;

  explicit CommittedWitness(const MeasurementScratch & scratch)
      : raw(scratch.committed_rows_held ? scratch.held_raw_indices : scratch.selected_raw_indices),
        body(scratch.committed_rows_held ? scratch.held_cloud_ori : scratch.laserCloudOri),
        normals(scratch.committed_rows_held ? scratch.held_normvect : scratch.corr_normvect),
        points(scratch.committed_supports_held ? scratch.held_points : scratch.Nearest_Points),
        identities(scratch.committed_supports_held ? scratch.held_identities : scratch.Nearest_Identities),
        planes(scratch.committed_supports_held ? scratch.held_planes : scratch.plane_cache)
  {}

  // Every row has the supports its plane was fitted to, each with its identity.
  bool supported() const
  {
    for (const std::uint32_t point : raw) {
      if (points[point].size() < NUM_MATCH_POINTS || identities[point].size() < NUM_MATCH_POINTS)
        return false;
    }
    return true;
  }
};

std::size_t committedRowCount(const MeasurementScratch & scratch)
{
  if (!scratch.committed)
    return 0;
  return (scratch.committed_rows_held ? scratch.held_raw_indices : scratch.selected_raw_indices).size();
}

struct WitnessPartition
{
  std::vector<int> index;
  std::vector<AnchorHitBlock> hits;
  robin_hood::unordered_flat_set<WritePoseKey, WritePoseKeyHash> poses;
  std::uint64_t prior = 0;
  std::uint64_t unmapped = 0;
  bool singular = false;

  AnchorHitBlock & block(const fe::SpatialAnchorRecord & anchor)
  {
    int & local = index[anchor.slot];
    if (local < 0) {
      local = static_cast<int>(hits.size());
      hits.emplace_back();
      hits.back().slot = anchor.slot;
      hits.back().anchorSeq = anchor.anchorSeq;
    }
    return hits[local];
  }
};

// Row r against its five supports, which are read where they stand. The row's normal is the filter's own: the
// float coefficients, not renormalised.
void reduceWitnessRow(const MeasurementScratch & scratch,
                      const CommittedWitness & witness,
                      std::size_t r,
                      const fe::SpatialKeyframeManager & manager,
                      WitnessPartition & part)
{
  const std::uint32_t point = witness.raw[r];
  const PointType & normal = witness.normals.points[r];
  const double residual = std::abs(normal.intensity);
  const auto & ids = witness.identities[point];
  TlsSupport5 points;
  for (std::size_t j = 0; j < points.size(); ++j)
    points[j] = witness.points[point][j].getVector3fMap().cast<double>();
  const Eigen::Vector3d arm =
    scratch.linearExtrinsicRot * witness.body.points[r].getVector3fMap().cast<double>() + scratch.linearExtrinsicPos;
  const WitnessRowTerms terms = witnessRowTerms(points,
                                                *witness.planes[point].eigen(),
                                                normal.getVector3fMap().cast<double>(),
                                                arm,
                                                scratch.linearRot,
                                                scratch.linearPos);
  const auto & gradients = terms.gradients;
  const bool valid = terms.differentiable;
  part.singular |= !valid;
  std::array<int, NUM_MATCH_POINTS> indices{};
  std::array<fe::Vector6d, NUM_MATCH_POINTS> support;
  std::size_t groups = 0;
  const Eigen::Matrix3d outer = terms.tlsNormal * terms.tlsNormal.transpose();
  for (std::size_t j = 0; j < points.size(); ++j) {
    if (ids[j].origin == MapPointOrigin::kPrior) {
      ++part.prior;
      continue;
    }
    const auto key = writePoseOf(ids[j]);
    if (key)
      part.poses.insert(*key);
    const auto * batch =
      key ? manager.lookupWriteBatchShortCov({key->frame_seq, key->generation, static_cast<std::uint8_t>(key->origin)})
          : nullptr;
    const auto * anchor = batch ? manager.anchorRecord(batch->anchorSlot) : nullptr;
    if (!anchor) {
      ++part.unmapped;
      continue;
    }
    auto & block = part.block(*anchor);
    ++block.directRefs;
    block.sumAbsResidualM += residual;
    block.sumNormalOuter += outer;
    if (valid) {
      const int idx = part.index[anchor->slot];
      std::size_t k = 0;
      while (k < groups && indices[k] != idx)
        ++k;
      if (k == groups) {
        indices[groups++] = idx;
        support[k].setZero();
      }
      support[k].head<3>() += gradients[j];
      support[k].tail<3>() += (points[j] - anchor->positionOdom).cross(gradients[j]);
    }
  }
  for (std::size_t k = 0; k < groups; ++k)
    part.hits[indices[k]].crossNormal.noalias() += terms.h * support[k].transpose();
}

void mergeWitnessPartitions(std::vector<WitnessPartition> & parts, FrameAnchorBlocks & out)
{
  auto & poses = parts.front().poses;
  bool singular = false;
  for (auto & part : parts) {
    if (&part != &parts.front())
      poses.insert(part.poses.begin(), part.poses.end());
    out.priorRefs += part.prior;
    out.unmappedRefs += part.unmapped;
    singular |= part.singular;
  }
  out.distinctWritePoses = poses.size();
  for (std::size_t slot = 0; slot < parts.front().index.size(); ++slot) {
    for (const auto & part : parts) {
      const int idx = part.index[slot];
      if (idx < 0)
        continue;
      const auto & block = part.hits[idx];
      if (out.hit.empty() || out.hit.back().slot != slot) {
        out.hit.push_back(block);
      } else {
        auto & merged = out.hit.back();
        merged.directRefs += block.directRefs;
        merged.sumAbsResidualM += block.sumAbsResidualM;
        merged.sumNormalOuter += block.sumNormalOuter;
        merged.crossNormal += block.crossNormal;
      }
    }
  }
  out.status = out.unmappedRefs ? WitnessCollectStatus::kUnmappedSupportReference
               : singular       ? WitnessCollectStatus::kDegeneratePlaneEigenGap
                                : WitnessCollectStatus::kOk;
}

// The plane a voxel's rows share, the fit of its first row: its uncertainty from that fit's own scatter and the
// lidar's stated noise.
lio_slam_core::ClusterPlaneUncertainty clusterPlane(const PlaneFitEigen & fit,
                                                    const lio_slam_core::PhysicalPointNoiseParams & noise)
{
  Eigen::Matrix3d axes;
  axes << fit.e1.cross(fit.e2), fit.e1, fit.e2;
  return lio_slam_core::computeClusterPlaneUncertaintyFromScatter(
    fit.center, static_cast<std::size_t>(fit.count), {fit.lambda0, fit.lambda1, fit.lambda2}, axes, noise);
}

}  // namespace

std::uint16_t rowKeyframe(const MeasurementScratch & scratch,
                          std::uint32_t point,
                          const fe::FixedMapSkfCompanion * companion,
                          bool & unanchored)
{
  if (scratch.identity_status != MapIdentityStatus::kOk) {
    unanchored = true;
    return lio_slam_core::kNoAnchorSlot;
  }
  std::uint16_t slot = lio_slam_core::kNoAnchorSlot;
  const MapPointIdentity * looked_up = nullptr;
  const auto & support = scratch.Nearest_Identities[point];
  for (std::size_t j = 0; j < NUM_MATCH_POINTS; ++j) {
    const MapPointIdentity & id = support[j];
    if (id.origin == MapPointOrigin::kPrior)
      continue;
    if (looked_up != nullptr && looked_up->frame_seq == id.frame_seq && looked_up->generation == id.generation &&
        looked_up->origin == id.origin)
      continue;
    looked_up = &id;
    const auto key = writePoseOf(id);
    const auto * batch = companion != nullptr && key
                           ? companion->keyframeManager().lookupWriteBatchShortCov(
                               {key->frame_seq, key->generation, static_cast<std::uint8_t>(key->origin)})
                           : nullptr;
    if (batch == nullptr || !companion->storage().isSlotActive(batch->anchorSlot))
      unanchored = true;
    else if (slot == lio_slam_core::kNoAnchorSlot)
      slot = batch->anchorSlot;
  }
  return slot;
}

namespace
{
// rowKeyframe's verdict for a point, read once per search. It depends on the point's neighbours, the identity
// status and the borrowed companion; the neighbours are found anew only by a search, and the companion is not
// replaced, while epoch stands (a search, a new scan and a new loan each start another). Without identities the
// verdict is rowKeyframe's "unanchored" and no stamp is kept, so the next evaluation with identities reads afresh.
void readRowKeyframe(const MeasurementScratch & scratch,
                     std::uint32_t point,
                     const fe::FixedMapSkfCompanion * companion,
                     std::uint64_t epoch,
                     RowAttachment & attachment)
{
  const bool identified = scratch.identity_status == MapIdentityStatus::kOk;
  if (identified && attachment.keyframe_under == epoch)
    return;
  attachment.unanchored = false;
  attachment.slot = rowKeyframe(scratch, point, companion, attachment.unanchored);
  attachment.keyframe_under = identified ? epoch : 0;  // epochs start at 1: 0 is never the current one
}

// With a companion borrowed, a selected point whose fit has a point of this session's map that no keyframe holds
// cannot enter the clustered solver. It is dropped before the rows are held and compacted, so the effective rows,
// the observability metrics and the committed witness never count it. Each point reads and writes only its own
// entries and the verdict is an integer, so the threads share nothing and the result is the serial one; only a
// search, where every selected point is read anew, is worth a team.
void dropUnanchoredRows(MeasurementScratch & scratch, MeasurementClusters & clusters, int point_count, bool searching)
{
#ifdef MP_EN
#pragma omp parallel for schedule(static) if (searching)
#else
  (void)searching;
#endif
  for (int i = 0; i < point_count; ++i) {
    if (!scratch.point_selected_surf[i])
      continue;
    RowAttachment & attachment = clusters.attachments[static_cast<std::size_t>(i)];
    readRowKeyframe(scratch, static_cast<std::uint32_t>(i), clusters.companion, clusters.attachment_epoch, attachment);
    if (attachment.unanchored)
      scratch.point_selected_surf[i] = 0;
  }
}

// The filter's rows as the clustered solver takes them. A row's variance is its ray's: the stated range and
// angle noise at the row's range and incidence, the extrinsic's translation sigma and the roughness of its
// cluster's plane. The ray starts at the lidar; the incidence is against the row's own plane.
template<int Dim>
void fillClusterRows(const MeasurementScratch & scratch,
                     const lio_slam_core::PhysicalPointNoiseParams & noise,
                     const fe::FixedMapSkfCompanion * companion,
                     const state_ikfom & s,
                     const esekfom::dyn_share_datastruct<double> & data,
                     double scan_duration,
                     MeasurementClusters & clusters,
                     std::vector<lio_slam_core::ClusterLidarRow<Dim>> & rows)
{
  const auto count = static_cast<std::int64_t>(rows.size());
  // What a row takes from its point's neighbours, for the points whose neighbours were found since they were
  // last read. Each point is read on its own, so the threads share nothing and the result is the serial one.
#ifdef MP_EN
#pragma omp parallel for schedule(static)
#endif
  for (std::int64_t r = 0; r < count; ++r) {
    const std::uint32_t point = scratch.selected_raw_indices[static_cast<std::size_t>(r)];
    RowAttachment & attachment = clusters.attachments[point];
    if (attachment.read_under == clusters.attachment_epoch)
      continue;
    attachment.key = lio_slam_core::voxelClusterKeyFromPoint(scratch.plane_cache[point].eigen()->center);
    readRowKeyframe(scratch, point, companion, clusters.attachment_epoch, attachment);
  }
  // The clusters, numbered as their first rows come; each one's plane is the fit of its first row. A voxel is
  // looked up by its key once in a search and by its number from then on.
  if (clusters.voxel_epoch != clusters.attachment_epoch) {
    clusters.voxel_of.clear();
    clusters.voxel_epoch = clusters.attachment_epoch;
  }
  ++clusters.evaluation;
  clusters.planes.clear();
  clusters.unanchored_rows = false;
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const std::uint32_t point = scratch.selected_raw_indices[r];
    RowAttachment & attachment = clusters.attachments[point];
    if (attachment.read_under != clusters.attachment_epoch) {
      const auto numbered =
        clusters.voxel_of.try_emplace(attachment.key, static_cast<std::uint32_t>(clusters.voxel_of.size())).first;
      attachment.voxel = numbered->second;
      attachment.read_under = clusters.attachment_epoch;
      if (clusters.voxel_cluster.size() < clusters.voxel_of.size())
        clusters.voxel_cluster.resize(clusters.voxel_of.size());
    }
    MeasurementClusters::VoxelCluster & voxel = clusters.voxel_cluster[attachment.voxel];
    if (voxel.evaluation != clusters.evaluation) {
      voxel.evaluation = clusters.evaluation;
      voxel.cluster = clusters.planes.size();
      clusters.planes.push_back(clusterPlane(*scratch.plane_cache[point].eigen(), noise));
    }
    rows[r].cluster = voxel.cluster;
    clusters.unanchored_rows |= attachment.unanchored;
  }
  const M3D rot = s.rot.toRotationMatrix();
  const M3D rot_T = rot.transpose();
  const M3D lidar_rot = s.offset_R_L_I.toRotationMatrix();
  const V3D lidar_pos = s.offset_T_L_I;
  const V3D pos = s.pos;
  const V3D vel = s.vel;
  const auto * deskew = clusters.keyframes.deskew;
  const double duration = (deskew != nullptr && deskew->duration > 0.0) ? deskew->duration : scan_duration;
  const auto * world_disp = deskew != nullptr ? deskew->point_world_displacement : nullptr;
  const M3D disp_rot_T = (deskew != nullptr && deskew->has_deskew_rot_end) ? deskew->deskew_rot_end.transpose() : rot_T;
  // The sensor's angular noise turns the whole frame: the scan's shared pose error carries it once
  // (scanSharedPoseError), so a row's own variance leaves it out. The planes keep it.
  lio_slam_core::PhysicalPointNoiseParams ray_noise = noise;
  ray_noise.alpha_bin_rad = 0.0;
  // Each row from its own point, plane and Jacobian: the threads share nothing here either.
#ifdef MP_EN
#pragma omp parallel for schedule(static)
#endif
  for (std::int64_t r = 0; r < count; ++r) {
    const std::uint32_t raw_point = scratch.selected_raw_indices[static_cast<std::size_t>(r)];
    const PointType & lidar_point = scratch.laserCloudOri.points[static_cast<std::size_t>(r)];
    const V3D ray = lidar_rot * V3D(lidar_point.x, lidar_point.y, lidar_point.z);
    const double range = ray.norm();
    auto & row = rows[static_cast<std::size_t>(r)];
    row.time = static_cast<double>(lidar_point.curvature) * 1e-3;
    const lio_slam_core::ClusterPlaneUncertainty & plane = clusters.planes[row.cluster];
    row.h = data.h_x.template block<1, Dim>(static_cast<Eigen::Index>(r), 0).transpose();
    row.residual = data.h(static_cast<Eigen::Index>(r));
    const double clamped_time = duration > 0.0 ? std::clamp(row.time, 0.0, duration) : 0.0;
    const V3D vel_inc = (deskew != nullptr && duration > 0.0)
                          ? V3D((clamped_time - duration) * (vel - clusters.prior_vel))
                          : V3D(V3D::Zero());
    row.point = rot * (ray + lidar_pos) + pos + vel_inc;
    // A fit is oriented by its own intercept, so two fits of one surface can face opposite ways. The cluster's
    // plane error enters every row of the cluster along the cluster's normal: a row facing the other way is
    // turned to it, residual and Jacobian together.
    if (row.h.template head<3>().dot(plane.normal) < 0.0) {
      row.h = -row.h;
      row.residual = -row.residual;
    }
    const V3D normal = row.h.template head<3>();
    const V3D delta_p_world = (world_disp != nullptr && raw_point < world_disp->size())
                                ? V3D((*world_disp)[raw_point] + vel_inc)
                                : V3D((clamped_time - duration) * vel);
    if (delta_p_world.isZero(0.0)) {
      row.opticalLever = Eigen::Vector3d(row.h.template segment<3>(3));
    } else {
      row.opticalLever =
        Eigen::Vector3d(row.h.template segment<3>(3)) - (disp_rot_T * delta_p_world).cross(rot_T * normal);
    }
    const double sin_incidence = range > 0.0 ? (rot * ray).cross(normal).norm() / range : 0.0;
    row.diagonalVariance = lio_slam_core::computePhysicalRayDiagonalVariance(range, sin_incidence, plane, ray_noise);
    row.slot = clusters.attachments[raw_point].slot;
  }
}

// A keyframe's slot holds the pose error of its write in the odometry frame; gamma carries it rigidly to the
// scan's pose in the filter's own coordinates, the rotation error in the body frame, at the pose the scan's
// update starts from: every evaluation of the update names the same error by it, and the filter carries it on to
// the tangent of its iterate.
void readKeyframeTransforms(const fe::FixedMapSkfCompanion & companion,
                            const V3D & prior_pos,
                            const M3D & prior_to_body,
                            const std::vector<std::uint16_t> & slots,
                            std::vector<fe::Matrix6d> & gammas)
{
  gammas.resize(slots.size());
  for (std::size_t r = 0; r < slots.size(); ++r) {
    const V3D arm = prior_pos - companion.keyframeManager().anchorRecord(slots[r])->positionOdom;
    fe::Matrix6d & gamma = gammas[r];
    gamma.setIdentity();
    gamma.block<3, 3>(0, 3) << 0.0, arm.z(), -arm.y(), -arm.z(), 0.0, arm.x(), arm.y(), -arm.x(), 0.0;
    gamma.block<3, 3>(3, 3) = prior_to_body;
  }
}

// The hit keyframes' covariance with the filter's prior and among themselves, as the filter's update takes
// them: of two keyframes' blocks, the one of the earlier in the order with the later. The companion's live rows
// are the filter's without the lidar extrinsic.
void readKeyframeCovariance(const fe::FixedMapSkfCompanion & companion,
                            const fe::LiveStateMatrix & scan_transition,
                            double scan_xi_decay,
                            const fe::LiveXiMatrix * pre_xi,
                            const std::vector<std::uint16_t> & slots,
                            lio_slam_core::HitKeyframePrior & prior)
{
  const auto & storage = companion.storage();
  const auto hits = static_cast<Eigen::Index>(slots.size());
  prior.prepareAnchorBlocks(state_ikfom::DOF, fe::kPoseTangentDim * hits);
  prior.prepareAnchorXi(fe::kPoseTangentDim * hits);
  prior.hasPreEpochAnchor = false;
  Eigen::Matrix<double, fe::kLiveUpdateDim, fe::kPoseTangentDim> live;
  for (Eigen::Index r = 0; r < hits; ++r) {
    const std::uint16_t slot = slots[static_cast<std::size_t>(r)];
    const fe::SlotXiMatrix slot_xi =
      scan_xi_decay * storage.mB().middleRows<fe::kPoseTangentDim>(fe::SkfPackedUpperStorage::poseOffset(slot));
    prior.anchorXi.middleRows<fe::kPoseTangentDim>(fe::kPoseTangentDim * r) = slot_xi;
    live.noalias() = scan_transition * storage.pLb().block<fe::kLiveUpdateDim, fe::kPoseTangentDim>(
                                         0, fe::SkfPackedUpperStorage::poseOffset(slot));
    if (pre_xi != nullptr) {
      live.noalias() += pre_xi->topRows<fe::kLiveUpdateDim>() * slot_xi.transpose();
    }
    for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row)
      prior.liveAnchor.block<1, fe::kPoseTangentDim>(kExportLiveFromFilter[row], fe::kPoseTangentDim * r) =
        live.row(static_cast<Eigen::Index>(row));
    for (Eigen::Index c = r; c < hits; ++c)
      prior.anchor.block<fe::kPoseTangentDim, fe::kPoseTangentDim>(fe::kPoseTangentDim * r, fe::kPoseTangentDim * c) =
        storage.getBbBlock(slot, slots[static_cast<std::size_t>(c)]);
  }
}

// One-shot Split-CI decoupling after a filter-only reset (kResetFilterOnly / change_x):
// decouples current-epoch (L, B_cur) from pre-epoch anchors E once per partition per export epoch,
// preserving rigid 13D anchorTheta and 3D anchorXi sensitivities scaled idempotently at epoch boundary
// so cross-reset revisit still cancels shared rigid calibration errors without folding or doubling thetaCov.
void prepareOneShotPreEpochDecoupling(const fe::FixedMapSkfCompanion * companion,
                                      const std::vector<std::uint16_t> & slots,
                                      bool will_have_lidar_pose_theta,
                                      lio_slam_core::HitKeyframePrior & prior)
{
  prior.hasPreEpochAnchor = false;
  prior.needsLivePreEpochDecoupling = false;
  const auto * deskew = prior.deskew;
  const bool lidar_reacq_will_fire = deskew != nullptr && deskew->lidar_theta_reacquire_pending &&
                                     deskew->reset_live_decouple_pending && will_have_lidar_pose_theta;
  if (companion == nullptr) {
    prior.needsLivePreEpochDecoupling = lidar_reacq_will_fire;
    return;
  }
  const std::uint64_t cur_epoch = companion->exportEpoch();
  const auto hits = static_cast<Eigen::Index>(slots.size());
  bool any_pre_epoch = false;
  for (Eigen::Index r = 0; r < hits; ++r) {
    const auto * rec = companion->keyframeManager().anchorRecord(slots[static_cast<std::size_t>(r)]);
    if (rec != nullptr && rec->bornExportEpoch < cur_epoch) {
      any_pre_epoch = true;
    }
  }
  prior.hasPreEpochAnchor = any_pre_epoch;
  const bool decouple_pre_epoch = any_pre_epoch && !companion->isPreEpochAnchorsDecoupled();
  const bool live_pending =
    deskew != nullptr ? deskew->reset_live_decouple_pending : !companion->isLiveResetAlreadyDoubled();
  const bool decouple_live_in_lidar = (decouple_pre_epoch || lidar_reacq_will_fire) && live_pending;
  const bool scale_current_anchors = decouple_live_in_lidar || (deskew != nullptr && deskew->pre_step_decoupled_live);
  prior.needsLivePreEpochDecoupling = decouple_live_in_lidar;
  if (!decouple_pre_epoch && !scale_current_anchors) {
    return;
  }
  for (Eigen::Index r = 0; r < hits; ++r) {
    const auto * rec_r = companion->keyframeManager().anchorRecord(slots[static_cast<std::size_t>(r)]);
    const bool pre_r = rec_r != nullptr && rec_r->bornExportEpoch < cur_epoch;
    if (pre_r) {
      if (decouple_pre_epoch) {
        prior.liveAnchor.middleCols<fe::kPoseTangentDim>(fe::kPoseTangentDim * r).setZero();
      }
    } else if (scale_current_anchors) {
      prior.liveAnchor.middleCols<fe::kPoseTangentDim>(fe::kPoseTangentDim * r) *= 2.0;
    }
    for (Eigen::Index c = r; c < hits; ++c) {
      const auto * rec_c = companion->keyframeManager().anchorRecord(slots[static_cast<std::size_t>(c)]);
      const bool pre_c = rec_c != nullptr && rec_c->bornExportEpoch < cur_epoch;
      auto blk =
        prior.anchor.block<fe::kPoseTangentDim, fe::kPoseTangentDim>(fe::kPoseTangentDim * r, fe::kPoseTangentDim * c);
      if (pre_r != pre_c) {
        if (decouple_pre_epoch) {
          blk.setZero();
        }
      } else if ((pre_r && decouple_pre_epoch) || (!pre_r && scale_current_anchors)) {
        blk *= 2.0;
      }
    }
  }
}

// The 13-column rigid parameter set as the update considers it (cluster_woodbury_solver.hpp, considerCalibration()):
// the ledger's variances on columns 0..6 when a ledger is present (zero otherwise), the unit prior I_6 on columns
// 7..12 for the standardized wheel rigid extrinsic, and the sensitivities to all 13 columns the companion carries,
// of the filter's prior (carried by scan_transition plus any pre-update increment) and of each hit keyframe.
void readCalibrationSensitivity(const fe::FixedMapSkfCompanion * companion,
                                const fe::LiveStateMatrix & scan_transition,
                                const fe::LiveThetaMatrix * pre_theta,
                                const std::vector<std::uint16_t> & slots,
                                const FrontendParams::CalibrationLedger & ledger,
                                lio_slam_core::HitKeyframePrior & prior)
{
  if (prior.thetaCov.rows() != kConsiderThetaCols || prior.thetaCov.cols() != kConsiderThetaCols)
    prior.thetaCov.resize(kConsiderThetaCols, kConsiderThetaCols);
  prior.thetaCov.setZero();
  if (ledger.present) {
    constexpr double kRadPerDeg = M_PI / 180.0;
    const double trans_var = ledger.trans_m * ledger.trans_m;
    const double rot_rad = ledger.rot_deg * kRadPerDeg;
    const double rot_var = rot_rad * rot_rad;
    prior.thetaCov.diagonal().head<3>().setConstant(trans_var);
    prior.thetaCov.diagonal().segment<3>(3).setConstant(rot_var);
    prior.thetaCov(kTimeOffsetThetaCol, kTimeOffsetThetaCol) = ledger.tau_s * ledger.tau_s;
  }
  prior.thetaCov.diagonal().segment<kWheelRigidThetaCols>(kWheelRigidThetaOffset).setConstant(1.0);
  if (!companion) {
    return;
  }
  const auto & storage = companion->storage();
  fe::LiveThetaMatrix live = scan_transition * storage.jL();
  if (pre_theta != nullptr && pre_theta->rows() == live.rows() && pre_theta->cols() == live.cols())
    live += *pre_theta;
  if (prior.liveTheta.rows() != state_ikfom::DOF || prior.liveTheta.cols() != kConsiderThetaCols)
    prior.liveTheta.resize(state_ikfom::DOF, kConsiderThetaCols);
  prior.liveTheta.setZero();
  for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row)
    prior.liveTheta.row(kExportLiveFromFilter[row]) = live.row(static_cast<Eigen::Index>(row));
  const auto hits = static_cast<Eigen::Index>(slots.size());
  prior.prepareAnchorSensitivity(fe::kPoseTangentDim * hits, kConsiderThetaCols);
  for (Eigen::Index r = 0; r < hits; ++r)
    prior.anchorTheta.middleRows<fe::kPoseTangentDim>(fe::kPoseTangentDim * r) =
      storage.jB().middleRows<fe::kPoseTangentDim>(
        fe::SkfPackedUpperStorage::poseOffset(slots[static_cast<std::size_t>(r)]));
}

// The residual roll/pitch shear due to within-scan oscillation. The propagated
// velocity error is an explicit state column of each timed row below.
Eigen::Matrix<double, 6, 6> scanSharedPoseError(const FrontendParams & params,
                                                const MeasurementInputs & inputs,
                                                const MeasurementTelemetry & telemetry,
                                                const state_ikfom &,
                                                const V3D & up,
                                                int rows)
{
  const ScanDeskewSummary & deskew = inputs.scan_deskew;
  Eigen::Matrix<double, 6, 6> shear = Eigen::Matrix<double, 6, 6>::Zero();
  shear.bottomRightCorner<3, 3>() = computeDeskewShearCov(deskew.duration,
                                                          telemetry.lidar_rot_obs_rp_min,
                                                          rows,
                                                          up,
                                                          up.dot(deskew.oscillatoryVelCov() * up),
                                                          params.lidar_noise.sigma_r_m);
  return shear;
}

// The last reduction's rotation information and clusters, for the node's channel trace.
template<int Dim>
void noteRotationInformation(const lio_slam_core::SaturatedLidarNormalEquations<Dim> & equations,
                             const lio_slam_core::LidarDeskewUpdate * scan,
                             std::size_t clusters,
                             MeasurementTelemetry & telemetry)
{
  Eigen::Matrix3d rotation = equations.G.template block<3, 3>(3, 3);
  if (scan) {
    const auto statistic = lio_slam_core::whitenLidarStatistic(equations);
    using Square = Eigen::Matrix<double, Dim, Dim>;
    const Square score_noise =
      scan->independent.template topLeftCorner<Dim, Dim>() + 2 * scan->shared.template topLeftCorner<Dim, Dim>();
    const Square noise = Square::Identity() + statistic.whiten * score_noise * statistic.whiten.transpose();
    const auto rows = statistic.modes.template middleCols<3>(3);
    rotation.noalias() = rows.transpose() * noise.llt().solve(rows);
  }
  const Eigen::Vector3d eig =
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(rotation, Eigen::EigenvaluesOnly).eigenvalues();
  telemetry.g_rot_eig = {eig(0), eig(1), eig(2)};
  telemetry.cluster_count = clusters;
}

bool retainAnchoredPoseRows(const MeasurementScratch & scratch,
                            bool calibration,
                            bool borrowed_calibration,
                            MeasurementClusters & clusters)
{
  if (!((clusters.companion != nullptr || calibration) && clusters.unanchored_rows))
    return true;
  std::size_t kept = 0;
  for (std::size_t r = 0; r < clusters.pose_rows.size(); ++r) {
    const std::uint32_t raw_point = scratch.selected_raw_indices[r];
    if (!clusters.attachments[raw_point].unanchored) {
      if (kept != r)
        clusters.pose_rows[kept] = clusters.pose_rows[r];
      ++kept;
    }
  }
  clusters.pose_rows.resize(kept);
  if (kept == 0) {
    if (calibration && !borrowed_calibration)
      clusters.keyframes.useUnborrowedCalibration(false);
    return false;
  }
  clusters.unanchored_rows = false;
  return true;
}

void populatePoseKeyframesAndCalibration(const FrontendParams & params,
                                         const state_ikfom & state,
                                         const Eigen::Vector3d & end_rate,
                                         bool calibration,
                                         bool borrowed_calibration,
                                         const std::vector<std::uint16_t> & slots,
                                         MeasurementClusters & clusters)
{
  const V3D up = -state.grav.get_vect().normalized();
  if (!clusters.keyframes_read || clusters.covariance_slots != slots) {
    if (slots.empty()) {
      clusters.keyframes.gamma.clear();
      clusters.keyframes.anchorXi.resize(0, fe::kGaitBiasDim);
      clusters.keyframes.hasPreEpochAnchor = false;
      clusters.keyframes.needsLivePreEpochDecoupling = false;
    } else {
      readKeyframeTransforms(
        *clusters.companion, clusters.prior_pos, clusters.prior_to_body, slots, clusters.keyframes.gamma);
      readKeyframeCovariance(*clusters.companion,
                             clusters.scan_transition,
                             clusters.scan_xi_decay,
                             clusters.has_pre_xi ? &clusters.pre_xi : nullptr,
                             slots,
                             clusters.keyframes);
    }
    if (calibration) {
      readCalibrationSensitivity(borrowed_calibration ? clusters.companion : nullptr,
                                 clusters.scan_transition,
                                 clusters.has_pre_theta ? &clusters.pre_theta : nullptr,
                                 slots,
                                 params.fe_calibration_ledger,
                                 clusters.keyframes);
      // A gauge-separated gain takes the ledger zeroed; the filter lends its own for both of its solves.
      if (clusters.gauge_separated_ledger_gain && clusters.keyframes.thetaCov.rows() == kConsiderThetaCols &&
          clusters.keyframes.thetaCov.cols() == kConsiderThetaCols) {
        clusters.keyframes.thetaCov.setZero();
        fillGaugeAnchorTheta(
          clusters.keyframes.gamma, clusters.keyframes.anchorTheta, up, clusters.keyframes.gaugeAnchorTheta);
      }
    } else {
      clusters.keyframes.thetaCov.resize(0, 0);
    }
    prepareOneShotPreEpochDecoupling(
      clusters.companion, slots, calibration && params.fe_calibration_ledger.present, clusters.keyframes);
    clusters.covariance_slots = slots;
    clusters.keyframes_read = true;
  }
  if (calibration) {
    if (clusters.keyframes.poseTheta.rows() != fe::kPoseTangentDim ||
        clusters.keyframes.poseTheta.cols() != kConsiderThetaCols)
      clusters.keyframes.poseTheta.resize(fe::kPoseTangentDim, kConsiderThetaCols);
    clusters.keyframes.poseTheta.setZero();
    if (params.fe_calibration_ledger.present) {
      const auto * deskew = clusters.keyframes.deskew;
      const double theta_scale = deskew != nullptr ? deskew->lidar_theta_scale : 1.0;
      clusters.calibration_pose = theta_scale * calibrationAsPoseError(state.rot.toRotationMatrix(),
                                                                       state.offset_R_L_I.toRotationMatrix(),
                                                                       V3D(state.offset_T_L_I),
                                                                       V3D(state.vel),
                                                                       end_rate);
      clusters.keyframes.poseTheta.leftCols<kLidarLedgerThetaCols>() = clusters.calibration_pose;
      clusters.calibration_considered = true;
    }
    if (clusters.gauge_separated_ledger_gain)
      fillGaugePoseTheta(state.rot.toRotationMatrix(), up, clusters.keyframes);
  }
}
}  // namespace

void fillGaugeAnchorTheta(const std::vector<fe::Matrix6d> & gamma,
                          const Eigen::MatrixXd & anchorTheta,
                          const V3D & up,
                          Eigen::MatrixXd & out)
{
  assert(out.cols() == anchorTheta.cols() &&
         out.rows() >= fe::kPoseTangentDim * static_cast<Eigen::Index>(gamma.size()));
  const Eigen::Matrix3d tilt = Eigen::Matrix3d::Identity() - up * up.transpose();
  for (std::size_t r = 0; r < gamma.size(); ++r) {
    const Eigen::Index row = fe::kPoseTangentDim * static_cast<Eigen::Index>(r);
    out.middleRows<3>(row + 3).noalias() = tilt * anchorTheta.middleRows<3>(row + 3);
    out.middleRows<3>(row).noalias() = -gamma[r].topRightCorner<3, 3>() * out.middleRows<3>(row + 3);
  }
}

void fillGaugePoseTheta(const Eigen::Matrix3d & rotation, const V3D & up, lio_slam_core::HitKeyframePrior & prior)
{
  using AttitudeRows = Eigen::Matrix<double, 3, Eigen::Dynamic, Eigen::ColMajor, 3, fe::kMaxThetaCols>;
  prior.gaugeLiveTheta.setZero(prior.liveTheta.rows(), prior.liveTheta.cols());
  prior.gaugePoseTheta.resize(prior.poseTheta.rows(), prior.poseTheta.cols());
  const V3D u = rotation.transpose() * up;
  const Eigen::Matrix3d tilt = Eigen::Matrix3d::Identity() - u * u.transpose();
  // A bounded temporary: Eigen would otherwise evaluate the sum to a heap matrix to nest it in the product.
  const AttitudeRows attitude = prior.liveTheta.middleRows<3>(3) + prior.poseTheta.bottomRows<3>();
  prior.gaugePoseTheta.topRows<3>().setZero();
  prior.gaugePoseTheta.bottomRows<3>().noalias() = tilt * attitude;
}

// One of the two solvers reduces the rows, as the configuration estimates the lidar extrinsic or not. Only the
// pose equations name keyframes and the fixed calibration: the companion holds no extrinsic for them to correlate
// with, and carries the calibration's sensitivities only while the extrinsic is fixed.
void FrontendMeasurement::reduceToClusters(const state_ikfom & state,
                                           esekfom::dyn_share_datastruct<double> & data,
                                           int rows,
                                           const Eigen::Matrix<double, 6, 6> & shared_pose_error,
                                           const Eigen::Vector3d & end_rate,
                                           double scan_duration)
{
  const auto count = static_cast<std::size_t>(rows);
  if (clusters_.keyframes.deskew && clusters_.keyframes.deskew->calibration_unavailable) {
    data.valid = false;
    return;
  }
  clusters_.linearization_rot = Eigen::Quaterniond(state.rot.coeffs());
  clusters_.calibration_considered = false;
  auto reduce = [&](auto & solver, auto & lidar_rows) -> auto & {
    auto & eq = solver.solve(lidar_rows, clusters_.planes);
    const auto sensor =
      lidarOriginAnglePoseCov(state.rot.toRotationMatrix(), state.offset_T_L_I, params_.lidar_noise.alpha_bin_rad);
    if (auto * scan = clusters_.keyframes.deskew) {
      const auto score =
        solver.deskewScore(lidar_rows, scan->duration, scan->gyro_psd, scan->accel_psd, scan->tail_start);
      constexpr int dim = std::decay_t<decltype(eq.G)>::RowsAtCompileTime;
      const auto pose = eq.G.template leftCols<6>();
      scan->independent.template topLeftCorner<dim, dim>().noalias() =
        pose * (sensor + shared_pose_error) * pose.transpose();
      scan->velocity.template topRows<dim>() = score.velocity;
      scan->shared.template topLeftCorner<dim, dim>() = score.noise;
      scan->tail_shared.template topLeftCorner<dim, dim>() = score.tail_noise;
      scan->has_shared = !score.noise.isZero(0.0);
    } else {
      applyScanCoherentWoodbury6x6(sensor + shared_pose_error, eq);
    }
    return eq;
  };
  if (params_.extrinsic_est_en) {
    clusters_.extrinsic_rows.resize(count);
    fillClusterRows(
      scratch_, params_.lidar_noise, nullptr, state, data, scan_duration, clusters_, clusters_.extrinsic_rows);
    auto & equations = reduce(*clusters_.extrinsic_solver, clusters_.extrinsic_rows);
    clusters_.keyframes.gamma.clear();
    clusters_.keyframes.thetaCov.resize(0, 0);
    data.keyframes = &clusters_.keyframes;
    noteRotationInformation(equations, clusters_.keyframes.deskew, clusters_.planes.size(), telemetry_);
    data.extrinsic_equations = &equations;
    return;
  }
  clusters_.pose_rows.resize(count);
  fillClusterRows(
    scratch_, params_.lidar_noise, clusters_.companion, state, data, scan_duration, clusters_, clusters_.pose_rows);
  const auto * deskew = clusters_.keyframes.deskew;
  const bool borrowed_calibration =
    clusters_.companion != nullptr && clusters_.companion->storage().thetaDim() == kConsiderThetaCols;
  const bool unborrowed_sensitivity =
    deskew != nullptr && (deskew->live_calibration == nullptr || !deskew->live_calibration->isZero(0.0));
  const bool calibration = params_.fe_calibration_ledger.present || borrowed_calibration || unborrowed_sensitivity;
  if (!retainAnchoredPoseRows(scratch_, calibration, borrowed_calibration, clusters_)) {
    data.valid = false;
    return;
  }
  auto & equations = reduce(*clusters_.pose_solver, clusters_.pose_rows);
  noteRotationInformation(equations, clusters_.keyframes.deskew, clusters_.planes.size(), telemetry_);
  clusters_.pose_equations = &equations;
  data.pose_equations = clusters_.pose_equations;
  data.keyframes = &clusters_.keyframes;
  const std::vector<std::uint16_t> & slots = clusters_.pose_equations->hit_slots;
  if (calibration && !borrowed_calibration &&
      !clusters_.keyframes.useUnborrowedCalibration(!clusters_.unanchored_rows && slots.empty())) {
    data.valid = false;
    return;
  }
  if (slots.empty() && !calibration) {
    clusters_.keyframes.gamma.clear();
    clusters_.keyframes.thetaCov.resize(0, 0);
    clusters_.keyframes.anchorXi.resize(0, fe::kGaitBiasDim);
    clusters_.keyframes.hasPreEpochAnchor = false;
    clusters_.keyframes.needsLivePreEpochDecoupling = false;
    return;
  }
  populatePoseKeyframesAndCalibration(params_, state, end_rate, calibration, borrowed_calibration, slots, clusters_);
  data.keyframes = &clusters_.keyframes;
}

std::size_t FrontendMeasurement::committedEffectiveRows(std::uint32_t mapGeneration) const
{
  const std::size_t rows = committedRowCount(scratch_);
  const bool reducible =
    rows > 0 && scratch_.identity_status == MapIdentityStatus::kOk && CommittedWitness(scratch_).supported();
  return reducible && scratch_.linearMapGeneration != mapGeneration ? 0 : rows;
}

void FrontendMeasurement::collectCompanionLidarWitness(const fe::SpatialKeyframeManager & manager,
                                                       FrameAnchorBlocks & out) const
{
  out.hit.clear();
  out.totalRefs = out.priorRefs = out.unmappedRefs = out.distinctWritePoses = 0;
  out.effectiveRows = 0;
  if (scratch_.identity_status != MapIdentityStatus::kOk) {
    out.status = scratch_.identity_status == MapIdentityStatus::kDisabled ? WitnessCollectStatus::kIdentityDisabled
                                                                          : WitnessCollectStatus::kUnsupportedBackend;
    return;
  }
  if (!scratch_.committed) {
    out.status = WitnessCollectStatus::kNoCommittedEvaluation;
    return;
  }
  const CommittedWitness witness(scratch_);
  if (!witness.supported()) {
    out.effectiveRows = witness.raw.size();
    out.status = WitnessCollectStatus::kInvalidRowBounds;
    return;
  }
  if (scratch_.linearMapGeneration != out.mapGeneration) {
    // The map was rebuilt after this scan matched: its rows describe the previous map, not this one, and none
    // of them counts, as committedEffectiveRows() has it.
    out.status = WitnessCollectStatus::kMapGenerationChanged;
    return;
  }
  out.effectiveRows = witness.raw.size();
  out.totalRefs = NUM_MATCH_POINTS * out.effectiveRows;
  int threads = 1;
#ifdef MP_EN
  if (out.effectiveRows >= 1024)
    threads = omp_get_max_threads();
#endif
  std::vector<WitnessPartition> parts(threads);
  for (auto & part : parts)
    part.index.assign(manager.totalSlotCapacity(), -1);
#ifdef MP_EN
#pragma omp parallel for num_threads(threads) if (threads > 1) schedule(static)
#endif
  for (std::size_t i = 0; i < out.effectiveRows; ++i) {
    int thread = 0;
#ifdef MP_EN
    thread = omp_get_thread_num();
#endif
    reduceWitnessRow(scratch_, witness, i, manager, parts[thread]);
  }
  mergeWitnessPartitions(parts, out);
}
}  // namespace fast_lio

fast_lio::FrontendMeasurement::FrontendMeasurement(const FrontendParams & params) : params_(params) {}

fast_lio::FrontendMeasurement::~FrontendMeasurement() = default;

void fast_lio::FrontendMeasurement::beginScan()
{
  scratch_.selected_raw_indices.clear();
  scratch_.committed = false;
  scratch_.committed_rows_held = false;
  scratch_.committed_supports_held = false;
  scratch_.linearMapGeneration = 0;
  telemetry_.match_time = 0;
  telemetry_.match_search_time = 0;
  telemetry_.match_nosearch_time = 0;
  telemetry_.ekf_search_iters = 0;
  scratch_.nn_have_last_search = false;
  for (auto & cached_plane : scratch_.plane_cache)
    cached_plane.invalidate();
  forgetKeyframeReads();
  telemetry_.nn_max_shift = 0.0;
  telemetry_.nn_skips = 0;
  telemetry_.solve_time = 0;
  telemetry_.g_rot_eig.fill(std::numeric_limits<double>::quiet_NaN());  // until a solve of this scan
  telemetry_.cluster_count = 0;
}

// Called once at the real downsampled-scan boundary, before any int-indexed
// scan loop. No scratch allocation occurs in the parallel measurement loop.
bool fast_lio::FrontendMeasurement::prepareScan(std::size_t count, int & point_count)
{
  if (!fast_lio::prepareCorrespondenceScratch(count, scratch_.point_selected_surf, scratch_.res_last, point_count))
    return false;
  if (scratch_.plane_cache.size() < count) {
    scratch_.plane_cache.resize(count);
    scratch_.gate_var.resize(count);
    scratch_.gate_nn0.resize(count);
  }
  if (scratch_.held_planes.size() < count)
    scratch_.held_planes.resize(count);
  if (clusters_.attachments.size() < count)
    clusters_.attachments.resize(count);
  if (clusters_.capacity < count) {
    // The solver's workspace is sized at construction; doubling keeps a growing scan from rebuilding it often.
    clusters_.capacity = std::max(count, 2 * clusters_.capacity);
    if (params_.extrinsic_est_en) {
      clusters_.pose_solver.reset();
      clusters_.extrinsic_solver =
        std::make_unique<MeasurementClusters::ExtrinsicSolver>(clusters_.capacity, clusters_.capacity);
    } else {
      clusters_.extrinsic_solver.reset();
      clusters_.pose_solver = std::make_unique<MeasurementClusters::PoseSolver>(clusters_.capacity, clusters_.capacity);
    }
    clusters_.pose_equations = nullptr;
  }
  return true;
}

void fast_lio::FrontendMeasurement::evaluate(state_ikfom & state,
                                             esekfom::dyn_share_datastruct<double> & data,
                                             const MeasurementInputs & inputs,
                                             const MeasurementOutputs & outputs)
{
  double match_start = omp_get_wtime();
  readPriorPose(clusters_, state);
  const bool searching = decideSearch(scratch_, telemetry_, params_, outputs, state, data);
  if (searching) {
    ++clusters_.attachment_epoch;  // the points' neighbours are found anew
    holdCommittedSupports(scratch_);
  }
  Eigen::Matrix<double, 6, 6> gate_P6 = Eigen::Matrix<double, 6, 6>::Zero();
  const bool gate_on = gatePrior(telemetry_, params_, inputs, gate_P6);
  prepareIdentities(scratch_, inputs);
  matchPoints(scratch_,
              params_,
              inputs,
              state,
              searching,
              gate_on,
              gate_P6,
              clusters_.prior_vel,
              inputs.scan_deskew.duration,
              clusters_.keyframes.deskew != nullptr);
  applyGate(scratch_, telemetry_, params_, inputs, gate_on);
  if (!params_.extrinsic_est_en && clusters_.companion != nullptr)
    dropUnanchoredRows(scratch_, clusters_, inputs.point_count, searching);
  holdCommittedRows(scratch_);
  compactRows(scratch_, telemetry_, inputs, outputs);

#ifdef FASTLIO_TEST_HOOKS
  if (fast_lio_test::afterHModelRows)
    fast_lio_test::afterHModelRows(
      static_cast<std::size_t>(inputs.point_count), inputs.scan_end_time, outputs.effective_rows);
  if (fast_lio_test::afterHModelSelection)
    fast_lio_test::reportHModelSelection(scratch_, telemetry_, inputs, outputs, data.converge, searching);
  if (scratch_.identity_status == fast_lio::MapIdentityStatus::kOk && fast_lio_test::afterHModelIdentities &&
      fast_lio_test::identityTraceRequested()) {
    for (std::size_t i = 0; i < scratch_.Nearest_Points.size(); ++i)
      assert(scratch_.Nearest_Identities[i].size() == scratch_.Nearest_Points[i].size());
    fast_lio_test::afterHModelIdentities(inputs.scan_end_time,
                                         outputs.iterations,
                                         lifecycle_scan_seq,
                                         *fast_lio::mapGeneration(inputs.map),
                                         scratch_.Nearest_Identities);
  }
#endif

  observePosition(scratch_, telemetry_, outputs);

  if (outputs.effective_rows < 1) {
    data.valid = false;
    std::cerr << "No Effective Points!" << '\n';
#ifdef FASTLIO_TEST_HOOKS
    if (fast_lio_test::afterHModelMatrices)
      fast_lio_test::afterHModelMatrices(inputs.scan_end_time, data.valid, Eigen::MatrixXd(), Eigen::VectorXd());
    if (fast_lio_test::afterHModelExit)
      fast_lio_test::afterHModelExit(fast_lio_test::hModelExit(telemetry_, inputs, outputs, data.valid));
#endif
    return;
  }

  outputs.mean_residual = scratch_.total_residual / outputs.effective_rows;
  if (data.valid && scratch_.identity_status == MapIdentityStatus::kOk)
    commitWitness(scratch_, inputs, state);
  const double match_dt = omp_get_wtime() - match_start;
  telemetry_.match_time += match_dt;
  (searching ? telemetry_.match_search_time : telemetry_.match_nosearch_time) += match_dt;
  double solve_start_ = omp_get_wtime();

  /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
  data.h_x.resize(outputs.effective_rows, kPoseAndExtrinsicDim);
  data.h.resize(outputs.effective_rows);
  V3D up_body = V3D::Zero();
  observeRollPitch(scratch_, telemetry_, outputs, state, up_body);
  buildRows(scratch_, params_, outputs, state, data);
  reduceToClusters(state,
                   data,
                   outputs.effective_rows,
                   scanSharedPoseError(params_, inputs, telemetry_, state, up_body, outputs.effective_rows),
                   inputs.scan_deskew.end_rate,
                   inputs.scan_deskew.duration);
  if (params_.degeneracy_spectrum_trace) {
    traceSpectrum(params_, spectrum_clock_, inputs, outputs, data);
  }
  if (outputs.dump_scan_active && outputs.dump_rows.is_open()) {
    writeDump(scratch_, telemetry_, inputs, outputs, state, searching, up_body);
  }

#ifdef FASTLIO_TEST_HOOKS
  if (fast_lio_test::afterHModelMatrices)
    fast_lio_test::afterHModelMatrices(inputs.scan_end_time, data.valid, data.h_x, data.h);
  if (fast_lio_test::afterHModelExit)
    fast_lio_test::afterHModelExit(fast_lio_test::hModelExit(telemetry_, inputs, outputs, data.valid));
#endif
  telemetry_.solve_time += omp_get_wtime() - solve_start_;
}

std::size_t fast_lio::FrontendMeasurement::effectiveWritePoses() const
{
  if (scratch_.identity_status != fast_lio::MapIdentityStatus::kOk)
    return 0;
  robin_hood::unordered_flat_set<fast_lio::WritePoseKey, fast_lio::WritePoseKeyHash> poses;
  const std::size_t count = std::min(scratch_.point_selected_surf.size(), scratch_.Nearest_Identities.size());
  for (std::size_t i = 0; i < count; ++i) {
    if (!scratch_.point_selected_surf[i])
      continue;
    for (const auto & id : scratch_.Nearest_Identities[i]) {
      if (const auto pose = fast_lio::writePoseOf(id))
        poses.insert(*pose);
    }
  }
  return poses.size();
}
