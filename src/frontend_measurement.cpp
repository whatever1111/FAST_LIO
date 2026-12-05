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
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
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
                 const Eigen::Matrix<double, 6, 6> & gate_P6)
{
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

    /* transform to world frame */
    V3D p_body(point_body.x, point_body.y, point_body.z);
    V3D p_global(s.rot * (s.offset_R_L_I * p_body + s.offset_T_L_I) + s.pos);
    point_world.x = p_global(0);
    point_world.y = p_global(1);
    point_world.z = p_global(2);
    point_world.intensity = point_body.intensity;

    std::vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

    auto & points_near = scratch.Nearest_Points[i];

    auto & cached_plane = scratch.plane_cache[i];
    if (searching) {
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
    std::vector<double> res;
    res.reserve(inputs.point_count);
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
  bool firstSelected = true;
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
      if (firstSelected) {
        scratch.selected_raw_indices.clear();
        firstSelected = false;
      }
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
// Later invalid iEKF iterations can replace the live neighbour cache. Keep only the five fitted
// supports of each selected row, with the pose that generated that row.
void saveCommittedWitness(MeasurementScratch & scratch, const MeasurementInputs & inputs, const state_ikfom & state)
{
  scratch.linearPos = state.pos;
  scratch.linearRot = state.rot.toRotationMatrix();
  scratch.linearExtrinsicPos = state.offset_T_L_I;
  scratch.linearExtrinsicRot = state.offset_R_L_I.toRotationMatrix();
  scratch.linearMapGeneration = mapGeneration(inputs.map).value_or(0);
  scratch.committedRows.resize(scratch.selected_raw_indices.size());
  scratch.witnessBoundsValid = true;
  for (std::size_t r = 0; r < scratch.committedRows.size(); ++r) {
    const auto i = scratch.selected_raw_indices[r];
    auto & row = scratch.committedRows[r];
    if (scratch.Nearest_Points[i].size() < row.points.size() || scratch.Nearest_Identities[i].size() < row.ids.size()) {
      scratch.witnessBoundsValid = false;
      return;
    }
    row.body = inputs.body.points[i].getVector3fMap().cast<double>();
    // The compacted row r, the one buildRows turns into the filter's row r.
    row.actualNormal = scratch.corr_normvect.points[r].getVector3fMap().cast<double>();
    row.residual = scratch.res_last[i];
    row.fit = *scratch.plane_cache[i].eigen();
    for (std::size_t j = 0; j < row.points.size(); ++j) {
      row.points[j] = scratch.Nearest_Points[i][j].getVector3fMap().cast<double>();
      row.ids[j] = scratch.Nearest_Identities[i][j];
    }
  }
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

void reduceWitnessRow(const MeasurementScratch & scratch,
                      const CommittedWitnessRow & row,
                      const fe::SpatialKeyframeManager & manager,
                      WitnessPartition & part)
{
  const Eigen::Vector3d arm = scratch.linearExtrinsicRot * row.body + scratch.linearExtrinsicPos;
  const WitnessRowTerms terms =
    witnessRowTerms(row.points, row.fit, row.actualNormal, arm, scratch.linearRot, scratch.linearPos);
  const auto & gradients = terms.gradients;
  const bool valid = terms.differentiable;
  part.singular |= !valid;
  std::array<int, NUM_MATCH_POINTS> indices{};
  std::array<fe::Vector6d, NUM_MATCH_POINTS> support;
  std::size_t groups = 0;
  const Eigen::Matrix3d outer = terms.tlsNormal * terms.tlsNormal.transpose();
  for (std::size_t j = 0; j < row.ids.size(); ++j) {
    if (row.ids[j].origin == MapPointOrigin::kPrior) {
      ++part.prior;
      continue;
    }
    const auto key = writePoseOf(row.ids[j]);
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
    block.sumAbsResidualM += row.residual;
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
      support[k].tail<3>() += (row.points[j] - anchor->positionOdom).cross(gradients[j]);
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

// The keyframe a row is attached to, as the borrowed companion numbers its keyframes: the one that wrote the
// nearest of the map points its plane is fitted to that a keyframe holds; kNoAnchorSlot when every one of them
// is of the prior map. Every point of the fit moves the plane, so one that is neither of the prior map nor held
// by a keyframe sets unanchored, whichever keyframe the row is attached to. Neighbours of one write share a
// verdict and are looked up once.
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

// The filter's rows as the clustered solver takes them. A row's variance is its ray's: the stated range and
// angle noise at the row's range and incidence, the extrinsic's translation sigma and the roughness of its
// cluster's plane. The ray starts at the lidar; the incidence is against the row's own plane.
template<int Dim>
void fillClusterRows(const MeasurementScratch & scratch,
                     const lio_slam_core::PhysicalPointNoiseParams & noise,
                     const fe::FixedMapSkfCompanion * companion,
                     const state_ikfom & s,
                     const esekfom::dyn_share_datastruct<double> & data,
                     MeasurementClusters & clusters,
                     std::vector<lio_slam_core::ClusterLidarRow<Dim>> & rows)
{
  const M3D rot = s.rot.toRotationMatrix();
  const M3D lidar_rot = s.offset_R_L_I.toRotationMatrix();
  clusters.cluster_of.clear();
  clusters.planes.clear();
  clusters.unanchored_rows = false;
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const std::uint32_t point = scratch.selected_raw_indices[r];
    const PlaneFitEigen & fit = *scratch.plane_cache[point].eigen();
    const PointType & lidar_point = scratch.laserCloudOri.points[r];
    const V3D ray = lidar_rot * V3D(lidar_point.x, lidar_point.y, lidar_point.z);
    const double range = ray.norm();
    auto & row = rows[r];
    row.h = data.h_x.template block<1, Dim>(static_cast<Eigen::Index>(r), 0).transpose();
    row.residual = data.h(static_cast<Eigen::Index>(r));
    row.point = rot * (ray + s.offset_T_L_I) + s.pos;
    RowAttachment & attachment = clusters.attachments[point];
    if (attachment.read_under != clusters.attachment_epoch) {
      attachment.voxel = lio_slam_core::voxelClusterKeyFromPoint(fit.center);
      attachment.unanchored = false;
      attachment.slot = rowKeyframe(scratch, point, companion, attachment.unanchored);
      attachment.read_under = clusters.attachment_epoch;
    }
    const auto [cluster, first] = clusters.cluster_of.try_emplace(attachment.voxel, clusters.planes.size());
    if (first)
      clusters.planes.push_back(clusterPlane(fit, noise));
    row.cluster = cluster->second;
    // A fit is oriented by its own intercept, so two fits of one surface can face opposite ways. The cluster's
    // plane error enters every row of the cluster along the cluster's normal: a row facing the other way is
    // turned to it, residual and Jacobian together.
    if (row.h.template head<3>().dot(clusters.planes[row.cluster].normal) < 0.0) {
      row.h = -row.h;
      row.residual = -row.residual;
    }
    const V3D normal = row.h.template head<3>();
    const double sin_incidence = range > 0.0 ? (rot * ray).cross(normal).norm() / range : 0.0;
    row.diagonalVariance =
      lio_slam_core::computePhysicalRayDiagonalVariance(range, sin_incidence, clusters.planes[row.cluster], noise);
    row.slot = attachment.slot;
    clusters.unanchored_rows |= attachment.unanchored;
  }
}

// A keyframe's slot holds the pose error of its write in the odometry frame; gamma carries it rigidly to the
// scan's pose in the filter's own coordinates, the rotation error in the body frame. It moves with the iterate.
void readKeyframeTransforms(const fe::FixedMapSkfCompanion & companion,
                            const state_ikfom & s,
                            const std::vector<std::uint16_t> & slots,
                            std::vector<fe::Matrix6d> & gammas)
{
  const M3D to_body = s.rot.toRotationMatrix().transpose();
  gammas.resize(slots.size());
  for (std::size_t r = 0; r < slots.size(); ++r) {
    const V3D arm = s.pos - companion.keyframeManager().anchorRecord(slots[r])->positionOdom;
    fe::Matrix6d & gamma = gammas[r];
    gamma.setIdentity();
    gamma.block<3, 3>(0, 3) << 0.0, arm.z(), -arm.y(), -arm.z(), 0.0, arm.x(), arm.y(), -arm.x(), 0.0;
    gamma.block<3, 3>(3, 3) = to_body;
  }
}

// The hit keyframes' covariance with the filter's prior and among themselves, as the filter's update takes
// them. The companion's live rows are the filter's without the lidar extrinsic. Neither block depends on the
// iterate.
void readKeyframeCovariance(const fe::FixedMapSkfCompanion & companion,
                            const fe::LiveStateMatrix & scan_transition,
                            const std::vector<std::uint16_t> & slots,
                            lio_slam_core::HitKeyframePrior & prior)
{
  const auto & storage = companion.storage();
  const auto hits = static_cast<Eigen::Index>(slots.size());
  prior.liveAnchor.setZero(state_ikfom::DOF, fe::kPoseTangentDim * hits);
  prior.anchor.resize(fe::kPoseTangentDim * hits, fe::kPoseTangentDim * hits);
  Eigen::Matrix<double, fe::kLiveUpdateDim, fe::kPoseTangentDim> live;
  for (Eigen::Index r = 0; r < hits; ++r) {
    const std::uint16_t slot = slots[static_cast<std::size_t>(r)];
    live.noalias() = scan_transition * storage.pLb().block<fe::kLiveUpdateDim, fe::kPoseTangentDim>(
                                         0, fe::SkfPackedUpperStorage::poseOffset(slot));
    for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row)
      prior.liveAnchor.block<1, fe::kPoseTangentDim>(kExportLiveFromFilter[row], fe::kPoseTangentDim * r) =
        live.row(static_cast<Eigen::Index>(row));
    for (Eigen::Index c = 0; c < hits; ++c)
      prior.anchor.block<fe::kPoseTangentDim, fe::kPoseTangentDim>(fe::kPoseTangentDim * r, fe::kPoseTangentDim * c) =
        storage.getBbBlock(slot, slots[static_cast<std::size_t>(c)]);
  }
}
}  // namespace

// One of the two solvers reduces the rows, as the configuration estimates the lidar extrinsic or not. Only the
// pose equations name keyframes: the companion holds no extrinsic for them to correlate with.
void FrontendMeasurement::reduceToClusters(const state_ikfom & state,
                                           esekfom::dyn_share_datastruct<double> & data,
                                           int rows)
{
  const auto count = static_cast<std::size_t>(rows);
  clusters_.linearization_rot = Eigen::Quaterniond(state.rot.coeffs());
  if (params_.extrinsic_est_en) {
    clusters_.extrinsic_rows.resize(count);
    fillClusterRows(scratch_, params_.lidar_noise, nullptr, state, data, clusters_, clusters_.extrinsic_rows);
    data.extrinsic_equations = &std::get<MeasurementClusters::ExtrinsicSolver>(clusters_.solver)
                                  .solve(clusters_.extrinsic_rows, clusters_.planes);
    return;
  }
  clusters_.pose_rows.resize(count);
  fillClusterRows(scratch_, params_.lidar_noise, clusters_.companion, state, data, clusters_, clusters_.pose_rows);
  clusters_.pose_equations =
    &std::get<MeasurementClusters::PoseSolver>(clusters_.solver).solve(clusters_.pose_rows, clusters_.planes);
  data.pose_equations = clusters_.pose_equations;
  data.keyframes = nullptr;
  const std::vector<std::uint16_t> & slots = clusters_.pose_equations->hit_slots;
  if (slots.empty())
    return;
  readKeyframeTransforms(*clusters_.companion, state, slots, clusters_.keyframes.gamma);
  if (clusters_.covariance_slots != slots) {
    readKeyframeCovariance(*clusters_.companion, clusters_.scan_transition, slots, clusters_.keyframes);
    clusters_.covariance_slots = slots;
  }
  data.keyframes = &clusters_.keyframes;
}

std::size_t FrontendMeasurement::committedEffectiveRows(std::uint32_t mapGeneration) const
{
  const bool reducible = scratch_.identity_status == MapIdentityStatus::kOk && scratch_.witnessBoundsValid;
  return reducible && scratch_.linearMapGeneration != mapGeneration ? 0 : scratch_.committedRows.size();
}

void FrontendMeasurement::collectCompanionLidarWitness(const fe::SpatialKeyframeManager & manager,
                                                       FrameAnchorBlocks & out) const
{
  out.hit.clear();
  out.totalRefs = out.priorRefs = out.unmappedRefs = out.distinctWritePoses = 0;
  out.effectiveRows = committedEffectiveRows(out.mapGeneration);
  if (scratch_.identity_status != MapIdentityStatus::kOk) {
    out.status = scratch_.identity_status == MapIdentityStatus::kDisabled ? WitnessCollectStatus::kIdentityDisabled
                                                                          : WitnessCollectStatus::kUnsupportedBackend;
    return;
  }
  if (scratch_.committedRows.empty() || !scratch_.witnessBoundsValid) {
    out.status = scratch_.committedRows.empty() ? WitnessCollectStatus::kNoCommittedEvaluation
                                                : WitnessCollectStatus::kInvalidRowBounds;
    return;
  }
  if (scratch_.linearMapGeneration != out.mapGeneration) {
    // The map was rebuilt after this scan matched: its rows describe the previous map, not this one, and
    // committedEffectiveRows() counted none of them.
    out.status = WitnessCollectStatus::kMapGenerationChanged;
    return;
  }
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
    reduceWitnessRow(scratch_, scratch_.committedRows[i], manager, parts[thread]);
  }
  mergeWitnessPartitions(parts, out);
}
}  // namespace fast_lio

void fast_lio::FrontendMeasurement::beginScan()
{
  scratch_.selected_raw_indices.clear();
  scratch_.committedRows.clear();
  scratch_.linearMapGeneration = 0;
  scratch_.witnessBoundsValid = false;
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
  if (clusters_.attachments.size() < count)
    clusters_.attachments.resize(count);
  if (clusters_.capacity < count) {
    // The solver's workspace is sized at construction; doubling keeps a growing scan from rebuilding it often.
    clusters_.capacity = std::max(count, 2 * clusters_.capacity);
    if (params_.extrinsic_est_en)
      clusters_.solver.emplace<MeasurementClusters::ExtrinsicSolver>(clusters_.capacity, clusters_.capacity);
    else
      clusters_.solver.emplace<MeasurementClusters::PoseSolver>(clusters_.capacity, clusters_.capacity);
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
  const bool searching = decideSearch(scratch_, telemetry_, params_, outputs, state, data);
  if (searching)
    ++clusters_.attachment_epoch;  // the points' neighbours are found anew
  Eigen::Matrix<double, 6, 6> gate_P6 = Eigen::Matrix<double, 6, 6>::Zero();
  const bool gate_on = gatePrior(telemetry_, params_, inputs, gate_P6);
  prepareIdentities(scratch_, inputs);
  scratch_.selected_raw_indices.reserve(static_cast<std::size_t>(inputs.point_count));
  matchPoints(scratch_, params_, inputs, state, searching, gate_on, gate_P6);
  applyGate(scratch_, telemetry_, params_, inputs, gate_on);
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
    saveCommittedWitness(scratch_, inputs, state);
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
  reduceToClusters(state, data, outputs.effective_rows);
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
