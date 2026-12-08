#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>

#include "route_a_oracle_helpers.hpp"

using namespace route_a_oracle_test;

namespace
{
ROUTE_A_TEST_NOINLINE void runOracle6DualHorizon30Frames()
{
  namespace fe = fast_lio::fe;
  constexpr double kGyroPsd = 2.5e-5;   // rad^2/s
  constexpr double kAccelPsd = 4.0e-4;  // m^2/s^3
  constexpr double kNominalImuDt = 0.005;
  constexpr double kSparseImuDt = 0.025;  // 40 Hz sparse IMU (5x nominal period)
  constexpr double kScanDt = 0.100;       // 10 Hz scans
  constexpr int kImuPerScan = 4;          // +10, +35, +60, +85 ms -> 15 ms non-bracketed extrapolated tail
  constexpr int kRunFrames = 30;
  constexpr double kForwardVel = 0.80;  // m/s along +x
  constexpr double kRunStart = 11.500;

  const double sigma_gyr = std::sqrt(kGyroPsd / kNominalImuDt);
  const double sigma_acc = std::sqrt(kAccelPsd / kNominalImuDt);
  const Eigen::Matrix3d gyro_sample_cov = (sigma_gyr * sigma_gyr) * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d force_sample_cov = (sigma_acc * sigma_acc) * Eigen::Matrix3d::Identity();

  auto model_ptr = std::make_unique<TimedLidar>();
  TimedLidar & model = *model_ptr;

  state_ikfom x0 = model.filter.get_x();
  x0.pos = Eigen::Vector3d::Zero();
  x0.rot = SO3(Eigen::Matrix3d::Identity());
  x0.vel = Eigen::Vector3d(kForwardVel, 0.0, 0.0);
  x0.bg = Eigen::Vector3d::Zero();
  x0.ba = Eigen::Vector3d::Zero();
  x0.grav = S2(Eigen::Vector3d(0.0, 0.0, -kRefGravityMps2));
  model.filter.change_x(x0);

  Cov P0 = Cov::Zero();
  P0.block<3, 3>(0, 0) = 1e-2 * Eigen::Matrix3d::Identity();
  P0.block<3, 3>(3, 3) = 2e-3 * Eigen::Matrix3d::Identity();
  P0.block<3, 3>(12, 12) = 4e-2 * Eigen::Matrix3d::Identity();
  model.filter.change_P(P0);
  model.filter.resetCalibration();
  model.filter.restartLinearSteps();
  model.filter.restartUpdateTransition();

  fast_lio::ImuSpecificForceWindow force_window;
  force_window.reset();
  const fast_lio::ImuContinuousPsd psd_ref{Eigen::Vector3d::Constant(kGyroPsd),
                                           Eigen::Vector3d::Constant(kAccelPsd),
                                           Eigen::Vector3d::Zero(),
                                           Eigen::Vector3d::Zero()};

  constexpr int kTotalRawSamples = 1 + kRunFrames * kImuPerScan;
  std::vector<double> raw_stamps(kTotalRawSamples, 0.0);
  raw_stamps[0] = kRunStart - 0.015;
  for (int k = 0; k < kRunFrames; ++k) {
    for (int i = 0; i < kImuPerScan; ++i) {
      raw_stamps[1 + k * kImuPerScan + i] = kRunStart + k * kScanDt + 0.010 + i * kSparseImuDt;
    }
  }

  const Eigen::Matrix3d R_robot_to_imu = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d lever_arm(0.20, -0.06, 0.12);
  fast_lio::WheelModelParams wheel_params;
  wheel_params.lever_arm = lever_arm;
  wheel_params.sigma_lever = 0.04;
  wheel_params.sigma_mount = 0.03;
  wheel_params.variances_from_topic = false;
  wheel_params.edge_sigma = 0.03;
  wheel_params.sigma_vx_floor = 0.08;
  wheel_params.sigma_vy = 0.06;
  wheel_params.sigma_vz = 0.09;
  wheel_params.speed_scale = 1.0;
  wheel_params.slip_k = 0.25;  // active 1.0 s longitudinal slip regressor
  wheel_params.slip_window_s = 1.0;
  wheel_params.forward_imu = Eigen::Vector3d::UnitX();

  fast_lio::LegEdgeModel leg_model;
  leg_model.robot_to_imu = R_robot_to_imu;
  leg_model.lever_arm = lever_arm;
  leg_model.lever_sigma = wheel_params.sigma_lever;
  leg_model.mount_sigma = wheel_params.sigma_mount;
  leg_model.variances_from_topic = false;
  leg_model.edge_vel_sigma = wheel_params.edge_sigma;
  leg_model.wheel_vel_sigma =
    Eigen::Vector3d(wheel_params.sigma_vx_floor, wheel_params.sigma_vy, wheel_params.sigma_vz);

  fast_lio::SpecificForceWindowParams win_params;
  win_params.lin_accel_comp = true;
  win_params.noise_static = 0.02;
  win_params.vel_sigma_scale = 1.0;
  win_params.accel_tol = 0.20;
  win_params.reference = kRefGravityMps2;
  win_params.edge_gap_s = 0.0;

  constexpr int kColRigid = 23;
  constexpr int kColXi = 29;
  constexpr int kColImuBase = 32;
  const int max_cols = kColImuBase + 6 * kTotalRawSamples + 500 + 3 * 5 * kRunFrames;
  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(23, max_cols);
  for (int i = 0; i < 23; ++i) {
    E(i, i) = std::sqrt(P0(i, i));
  }
  int next_col = kColImuBase + 6 * kTotalRawSamples;
  const auto col_gyr = [](int idx) {
    return kColImuBase + 6 * idx;
  };
  const auto col_acc = [](int idx) {
    return kColImuBase + 6 * idx + 3;
  };

  Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(6, max_cols);
  int win_start_s0 = -1;
  int win_start_s1 = -1;
  Eigen::Vector2d win_start_w = Eigen::Vector2d::Zero();
  int win_start_own_col = -1;
  Eigen::Matrix3d win_start_own_sqrt = Eigen::Matrix3d::Zero();

  fast_lio::ScanImuBoundary lidar_boundary;
  lidar_boundary.observe(fast_lio::exportStampNs(kRunStart - 0.040));
  lidar_boundary.observe(fast_lio::exportStampNs(raw_stamps[0]));
  (void)lidar_boundary.finish(fast_lio::exportStampNs(kRunStart - kScanDt),
                              fast_lio::exportStampNs(kRunStart),
                              fast_lio::exportStampNs(raw_stamps[0]));

  using Row = lio_slam_core::ClusterLidarRow<6>;
  auto solver_ptr = std::make_unique<lio_slam_core::ClusterWoodburySolver<6>>(2, 2, 1);
  lio_slam_core::ClusterWoodburySolver<6> & solver = *solver_ptr;
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(2);
  const Eigen::Vector2d zero_s2 = Eigen::Vector2d::Zero();
  const Eigen::Vector3d f_level(0.0, 0.0, kRefGravityMps2);
  const Eigen::Vector3d world_g(0.0, 0.0, -kRefGravityMps2);

  const auto assert_frame_bounds = [&](int frame_idx, const char * stage) {
    const Cov P_true = outerGram23(E.leftCols(next_col));
    const Cov P_rep = model.filter.totalCovariance();
    const double min_eig = minEigenvalue23(P_rep - P_true);
    EXPECT_GE(min_eig, -1e-12) << "frame=" << frame_idx << " stage=" << stage;
    for (int unobs : {0, 5}) {
      ASSERT_GT(P_true(unobs, unobs), 0.0);
      EXPECT_LT(P_rep(unobs, unobs), 10.0 * P_true(unobs, unobs))
        << "frame=" << frame_idx << " stage=" << stage << " idx=" << unobs;
    }
  };

  for (int k = 0; k < kRunFrames; ++k) {
    const double t_beg = kRunStart + k * kScanDt;
    const double t_end = t_beg + kScanDt;
    model.filter.restartLinearSteps();
    model.filter.restartUpdateTransition();

    const int base_sample = 1 + k * kImuPerScan;
    for (int i = 0; i < kImuPerScan; ++i) {
      lidar_boundary.observe(fast_lio::exportStampNs(raw_stamps[base_sample + i]));
    }

    struct SubstepSpec
    {
      double t0;
      double t1;
      int s_head;
      int s_tail;
      double pair_hold_s;
    };
    const std::array<SubstepSpec, 5> substeps = {{
      {t_beg, t_beg + 0.010, base_sample - 1, base_sample, 0.025},
      {t_beg + 0.010, t_beg + 0.035, base_sample, base_sample + 1, 0.025},
      {t_beg + 0.035, t_beg + 0.060, base_sample + 1, base_sample + 2, 0.025},
      {t_beg + 0.060, t_beg + 0.085, base_sample + 2, base_sample + 3, 0.040},
      {t_beg + 0.085, t_end, base_sample + 2, base_sample + 3, 0.040},
    }};

    fe::ScanImuCompound export_steps;
    std::int64_t export_cursor_ns = fast_lio::exportStampNs(t_beg);
    export_steps.tStartNs = export_cursor_ns;
    const bool win_armed_during_scan = force_window.armed();
    force_window.openScan();

    Eigen::MatrixXd E_at_035;
    Eigen::MatrixXd E_at_085;
    {
      // Exact 1st-order Gauss-Markov (OU) gait shift for this scan (commutes with linear IMU Phi).
      // Applying once before the substeps keeps next_col constant across E_at_035, E_at_085, and E_end.
      const double xi_rho = Filter::gaitBiasDecay(kScanDt);
      E.middleCols<3>(next_col) = std::sqrt(std::max(0.0, 1.0 - xi_rho * xi_rho)) * E.middleCols<3>(kColXi);
      E.middleCols<3>(kColXi) *= xi_rho;
      next_col += 3;
    }
    for (std::size_t s_idx = 0; s_idx < substeps.size(); ++s_idx) {
      const SubstepSpec & sp = substeps[s_idx];
      const double h = sp.t1 - sp.t0;
      const double hold = std::max(sp.pair_hold_s, h) / h;

      const state_ikfom before = model.filter.get_x();
      fast_lio::ImuStepInput in;
      in.h = h;
      in.rotation = before.rot.toRotationMatrix();
      in.rate = Eigen::Vector3d::Zero();
      in.specific_force = f_level;
      S2 g_s2 = before.grav;
      g_s2.S2_Mx(in.gravity_tangent, zero_s2);

      const std::int64_t head_ns = fast_lio::exportStampNs(raw_stamps[sp.s_head]);
      const std::int64_t tail_ns = fast_lio::exportStampNs(raw_stamps[sp.s_tail]);
      fast_lio::ImuSamplePair pair;
      pair.head = fast_lio::ImuSampleNoise{head_ns, gyro_sample_cov, force_sample_cov};
      pair.tail = fast_lio::ImuSampleNoise{tail_ns, gyro_sample_cov, force_sample_cov};

      fast_lio::ExactImuStep23 step;
      fast_lio::fillExactImuTransition23(in, step.phi);
      step.qd.setZero();
      fast_lio::addSampledReadingNoise23(step.phi, 2.0 * gyro_sample_cov, 2.0 * force_sample_cov, hold, step.qd);
      step.qd += model.filter.consumeSampleFeedbackCrossBudget(head_ns, step.qd, step.phi);

      force_window.accumulateSubstep(in, pair, Eigen::Vector3d::Zero(), f_level, psd_ref, step.phi, step.qd);
      const fast_lio::ImuNominalStep nom =
        fast_lio::propagateExactImuNominal(in, Eigen::Vector3d(before.pos), Eigen::Vector3d(before.vel), world_g);
      model.filter.predict_exact_imu_step(
        nom.position, before.rot * SO3::exp(nom.turn), nom.velocity, step.phi, step.qd, h);
      const state_ikfom & after = model.filter.get_x();
      fast_lio::stageExportSubstep(export_steps,
                                   export_cursor_ns,
                                   fast_lio::exportStampNs(sp.t1),
                                   model.filter.predict_transition(),
                                   model.filter.predict_step_noise(),
                                   fast_lio::ExportStepEnd{after.pos, after.rot, after.vel, Eigen::Vector3d::Zero()},
                                   fast_lio::kConsiderThetaCols);

      E.leftCols(next_col) = matMul(step.phi, E.leftCols(next_col));
      Eigen::MatrixXd B_g = step.phi.middleCols<3>(15);
      B_g.middleRows<3>(15).setZero();
      Eigen::MatrixXd B_a = step.phi.middleCols<3>(18);
      B_a.middleRows<3>(18).setZero();
      E.middleCols<3>(col_gyr(sp.s_head)) += 0.5 * sigma_gyr * B_g;
      E.middleCols<3>(col_gyr(sp.s_tail)) += 0.5 * sigma_gyr * B_g;
      E.middleCols<3>(col_acc(sp.s_head)) += 0.5 * sigma_acc * B_a;
      E.middleCols<3>(col_acc(sp.s_tail)) += 0.5 * sigma_acc * B_a;

      if (win_armed_during_scan) {
        Eigen::MatrixXd F_z = Eigen::MatrixXd::Identity(6, 6);
        F_z.bottomLeftCorner<3, 3>() = h * makeSkew3(f_level);
        Eigen::MatrixXd G_zg = Eigen::MatrixXd::Zero(6, 3);
        G_zg.topRows<3>() = -h * Eigen::Matrix3d::Identity();
        G_zg.bottomRows<3>() = -0.5 * h * h * makeSkew3(f_level);
        Eigen::MatrixXd G_za = Eigen::MatrixXd::Zero(6, 3);
        G_za.bottomRows<3>() = h * Eigen::Matrix3d::Identity();
        Z.leftCols(next_col) = matMul(F_z, Z.leftCols(next_col));
        Z.middleCols<3>(col_gyr(sp.s_head)) += 0.5 * sigma_gyr * G_zg;
        Z.middleCols<3>(col_gyr(sp.s_tail)) += 0.5 * sigma_gyr * G_zg;
        Z.middleCols<3>(col_acc(sp.s_head)) += 0.5 * sigma_acc * G_za;
        Z.middleCols<3>(col_acc(sp.s_tail)) += 0.5 * sigma_acc * G_za;
      }
      if (s_idx == 1) {
        E_at_035 = E.leftCols(next_col);
      } else if (s_idx == 3) {
        E_at_085 = E.leftCols(next_col);
      }
    }
    force_window.noteScan(false);
    assert_frame_bounds(k, "after_predict");

    const std::int64_t latest_raw_ns = fast_lio::exportStampNs(raw_stamps[base_sample + 3]);
    model.filter.noteMeasurementImuStamp(latest_raw_ns);
    const auto support = lidar_boundary.finish(export_steps.tStartNs, fast_lio::exportStampNs(t_end), latest_raw_ns);
    EXPECT_TRUE(support.continuous) << "frame=" << k;
    EXPECT_TRUE(support.fresh_tail) << "frame=" << k;
    const bool credible = model.filter.linearStepsUntouched() && support.continuous;
    const Cov proc_q = fast_lio::scanProcessNoise(export_steps);
    const Cov head_q =
      fast_lio::scanProcessNoise(export_steps, nullptr, fast_lio::ScanImuBoundary::none, support.head_end);
    const Cov tail_q =
      support.fresh_tail ? fast_lio::scanProcessNoise(export_steps, nullptr, support.tail_start) : proc_q;

    model.scan = lio_slam_core::LidarDeskewUpdate{};
    model.prior.deskew = &model.scan;
    model.scan.process = model.filter.beginLidarImuSources(proc_q, head_q, tail_q, support.fresh_tail, credible);
    if (credible && support.fresh_tail) {
      model.scan.tail_start =
        std::max(0.0, static_cast<double>(support.tail_start - fast_lio::exportStampNs(t_beg)) / 1e9);
    }
    model.scan.duration = kScanDt;
    model.scan.gyro_psd = kGyroPsd;
    model.scan.accel_psd = kAccelPsd;
    constexpr double kMaxSampleSupportSec = 0.0325;
    model.scan.raiseEffectiveSamplePsd(Eigen::Vector3d::Constant(kMaxSampleSupportSec * sigma_gyr * sigma_gyr),
                                       Eigen::Vector3d::Constant(kMaxSampleSupportSec * sigma_acc * sigma_acc));
    EXPECT_GT(model.scan.gyro_psd, 4.0 * kGyroPsd);

    std::vector<Row> lidar_rows(2);
    lidar_rows[0].cluster = 0;
    lidar_rows[0].time = 0.035;
    lidar_rows[0].diagonalVariance = 4e-3;
    lidar_rows[0].h << 0.0, 0.0, 1.0, 0.6, -0.4, 0.0;
    lidar_rows[1].cluster = 1;
    lidar_rows[1].time = 0.085;
    lidar_rows[1].diagonalVariance = 4e-3;
    lidar_rows[1].h << 0.0, 0.0, 0.8, -0.3, 0.7, 0.0;

    model.equations = solver.solve(lidar_rows, planes);
    const auto score =
      solver.deskewScore(lidar_rows, kScanDt, model.scan.gyro_psd, model.scan.accel_psd, model.scan.tail_start);
    model.scan.shared.topLeftCorner<6, 6>() = score.noise;
    model.scan.tail_shared.topLeftCorner<6, 6>() = score.tail_noise;
    model.scan.velocity.topRows<6>() = score.velocity;
    model.scan.has_shared = !score.noise.isZero(0.0);
    model.prior.thetaCov = model.filter.thetaCovariance();
    ASSERT_NE(model.filter.calibrationHistory(), nullptr);
    model.prior.liveTheta = *model.filter.calibrationHistory();
    model.prior.poseTheta = Eigen::MatrixXd::Zero(6, Filter::kConsiderThetaCols);
    model.close();

    if (model.scan.has_shared) {
      Cov lidar_trans;
      ASSERT_TRUE(model.filter.takeUpdateTransition(lidar_trans));
      force_window.onSharedFeedbackCov(lidar_trans, model.scan.shared_feedback_cov);
    }

    const auto & lu = model.filter.clusteredPoseUpdate();
    const auto lidar_stat = lio_slam_core::whitenLidarStatistic(model.equations);
    const Eigen::MatrixXd K_score = matMul(lu.gain, lidar_stat.whiten);
    const int cols_before_lidar = next_col;
    Eigen::MatrixXd G_noise = Eigen::MatrixXd::Zero(6, max_cols);
    const std::array<const Eigen::MatrixXd *, 2> row_snapshots = {&E_at_035, &E_at_085};
    Eigen::MatrixXd vel_lift = Eigen::MatrixXd::Zero(6, 3);
    vel_lift.topRows<3>().setIdentity();
    Eigen::MatrixXd diff_map = Eigen::MatrixXd::Zero(6, 23);
    diff_map.topLeftCorner<6, 6>().setIdentity();
    for (int i = 0; i < 2; ++i) {
      const double dt_to_end = kScanDt - lidar_rows[i].time;
      const double inv_var = 1.0 / lidar_rows[i].diagonalVariance;
      const Eigen::MatrixXd delta_e = matMul(diff_map, *row_snapshots[i] - E.leftCols(cols_before_lidar)) +
                                      dt_to_end * matMul(vel_lift, E.block(12, 0, 3, cols_before_lidar));
      const Eigen::MatrixXd row_deskew = matMul(lidar_rows[i].h.transpose(), delta_e);
      G_noise.leftCols(cols_before_lidar) += inv_var * matMul(lidar_rows[i].h, row_deskew);
      G_noise.col(cols_before_lidar + i) = inv_var * std::sqrt(lidar_rows[i].diagonalVariance) * lidar_rows[i].h;
    }
    next_col = cols_before_lidar + 2;
    E.leftCols(next_col) = matMul(lu.aTop18, E.leftCols(next_col)) - matMul(K_score, G_noise.leftCols(next_col));
    assert_frame_bounds(k, "after_lidar");

    std::vector<fast_lio::WheelAngularSample> scan_ang_samples = {
      {raw_stamps[base_sample + 2], Eigen::Vector3d::Zero(), fast_lio::exportStampNs(raw_stamps[base_sample + 2])},
      {raw_stamps[base_sample + 3], Eigen::Vector3d::Zero(), fast_lio::exportStampNs(raw_stamps[base_sample + 3])},
    };
    const fast_lio::WheelAngularEndpoint ang_ep =
      fast_lio::angularRateAtEnd(scan_ang_samples, t_end, Eigen::Vector3d::Constant(sigma_gyr * sigma_gyr));
    ASSERT_EQ(ang_ep.status, fast_lio::WheelAngularStatus::kValid);
    EXPECT_LT(ang_ep.weights(0), 0.0);
    EXPECT_GT(ang_ep.weights(1), 1.0);

    std::vector<int> slip_samples;
    for (int m = 0; m <= base_sample + 3; ++m) {
      if (raw_stamps[m] >= t_end - wheel_params.slip_window_s - 1e-9 && raw_stamps[m] <= t_end + 1e-9) {
        slip_samples.push_back(m);
      }
    }
    ASSERT_FALSE(slip_samples.empty());
    const double inv_n_slip = 1.0 / static_cast<double>(slip_samples.size());
    const double phi_nominal = 0.0;
    const double phi_variance =
      inv_n_slip * (sigma_acc * sigma_acc) / (fast_lio::kSlipGravity * fast_lio::kSlipGravity);

    const state_ikfom st_w = model.filter.get_x();
    fast_lio::WheelFit fit;
    fit.samples = 6;
    fit.v = kForwardVel;
    fit.c_l1 = 1.0;
    fit.residual_rms = 0.01;
    fit.sample_max_vx = wheel_params.edge_sigma * wheel_params.edge_sigma;
    fit.endpoint_bound_vx = fit.sample_max_vx;
    fit.first_stamp_ns = fast_lio::exportStampNs(t_beg);
    fit.last_stamp_ns = latest_raw_ns;

    const auto wm = fast_lio::wheelMeasurement(fit,
                                               phi_nominal,
                                               st_w.rot.toRotationMatrix(),
                                               Eigen::Vector3d(st_w.vel),
                                               Eigen::Vector3d(st_w.bg),
                                               ang_ep,
                                               R_robot_to_imu,
                                               wheel_params);
    ASSERT_TRUE(wm.has_value());
    const fast_lio::WheelSplitRows w_rows = fast_lio::wheelSplitRows(*wm, fit, wheel_params, phi_nominal, phi_variance);

    Cov carried_before_wheel;
    if (model.filter.takeUpdateTransition(carried_before_wheel)) {
      force_window.onFilterLinearStep(carried_before_wheel);
    }
    model.filter.noteMeasurementImuStamp(latest_raw_ns);
    const double earliest_wheel = std::min(ang_ep.t0, t_end - wheel_params.slip_window_s);
    const Cov d_wheel = model.filter.wheelImuPrior(earliest_wheel, raw_stamps[base_sample + 3]);
    if (k >= 3) {
      EXPECT_GT(d_wheel.trace(), 2.0 * proc_q.trace());
    }
    Filter::LinearUpdateStep<3> w_step;
    ASSERT_TRUE(model.filter.update_split<3>(w_rows.rows,
                                             w_rows.h,
                                             Eigen::Vector3d::Zero(),
                                             w_rows.own + 2.0 * w_rows.shared,
                                             d_wheel,
                                             w_step,
                                             nullptr,
                                             &w_rows.persistent,
                                             &w_rows.shared,
                                             t_end));
    Cov discard;
    model.filter.takeUpdateTransition(discard);
    force_window.onSharedFeedback(
      w_step.transition, w_step.gain.leftCols(w_rows.rows), w_rows.shared.topLeftCorner(w_rows.rows, w_rows.rows));

    const Eigen::MatrixXd L_w = w_step.gain.leftCols(w_rows.rows);
    Eigen::MatrixXd V_wheel = Eigen::MatrixXd::Zero(w_rows.rows, max_cols);
    V_wheel.middleCols<6>(kColRigid) = w_rows.persistent.topLeftCorner(w_rows.rows, 6);
    V_wheel.middleCols<3>(kColXi) = w_rows.persistent.topRows(w_rows.rows).rightCols<3>();
    V_wheel.middleCols<3>(col_gyr(base_sample + 2)) +=
      ang_ep.weights(0) * sigma_gyr * w_rows.h.block(0, 15, w_rows.rows, 3);
    V_wheel.middleCols<3>(col_gyr(base_sample + 3)) +=
      ang_ep.weights(1) * sigma_gyr * w_rows.h.block(0, 15, w_rows.rows, 3);
    for (int m_slip : slip_samples) {
      V_wheel.middleCols<3>(col_acc(m_slip)) += inv_n_slip * sigma_acc * w_rows.h.block(0, 18, w_rows.rows, 3);
    }
    for (int r = 0; r < w_rows.rows; ++r) {
      V_wheel(r, next_col + r) = std::sqrt(w_rows.own(r, r));
    }
    next_col += w_rows.rows;
    E.leftCols(next_col) = matMul(w_step.transition, E.leftCols(next_col)) - matMul(L_w, V_wheel.leftCols(next_col));
    assert_frame_bounds(k, "after_wheel");

    const state_ikfom st_g = model.filter.get_x();
    const fast_lio::SpecificForceEdge end_edge =
      fast_lio::legSpecificForceEdge(fit, ang_ep, 1.0, Eigen::Vector3d(st_g.bg), Eigen::Matrix3d::Zero(), leg_model);
    ASSERT_TRUE(end_edge.valid);
    const bool was_armed_before_close = force_window.armed();
    const std::optional<fast_lio::SpecificForceClosure> closed =
      force_window.closeIfComplete(0.9, end_edge, win_params, Eigen::Vector3d(st_g.ba), Eigen::Vector3d(st_g.bg));
    if (!was_armed_before_close && force_window.armed()) {
      EXPECT_EQ(k % 10, 0);
      Z.setZero();
      win_start_s0 = base_sample + 2;
      win_start_s1 = base_sample + 3;
      win_start_w = ang_ep.weights;
      win_start_own_col = next_col;
      win_start_own_sqrt = lowerChol3(end_edge.covariance);
      next_col += 3;
    }
    if ((k + 1) % 10 == 0) {
      ASSERT_TRUE(closed.has_value()) << "frame=" << k;
      ASSERT_TRUE(closed->valid) << "frame=" << k;
      const Eigen::Matrix<double, 2, 23> H_grav = makeGravityClosureRows(*closed, st_g);

      Filter::LinearUpdateStep<2> g_step;
      ASSERT_TRUE(model.filter.update_split<2>(2,
                                               H_grav,
                                               Eigen::Vector2d::Zero(),
                                               closed->own_noise + 2.0 * closed->shared_noise,
                                               force_window.dependentCovariance(),
                                               g_step,
                                               nullptr,
                                               &closed->persistent_structure,
                                               &closed->shared_noise,
                                               t_end));
      Cov g_discard;
      model.filter.takeUpdateTransition(g_discard);
      force_window.onDependentUpdate(g_step.transition, g_step.gain, closed->shared_noise);
      force_window.finishClosure();

      const double mag = closed->net_force.norm();
      const Eigen::Vector3d q_vec = closed->duration * f_level + end_edge.velocity;
      const Eigen::MatrixXd across = closed->basis.transpose() / (closed->duration * mag);
      Eigen::MatrixXd rows_z = Eigen::MatrixXd::Zero(2, 6);
      rows_z.leftCols<3>() = -matMul(across, makeSkew3(q_vec));
      rows_z.rightCols<3>() = across;

      const Eigen::MatrixXd across_lever = matMul(across, makeSkew3(lever_arm));
      Eigen::MatrixXd V_grav = Eigen::MatrixXd::Zero(2, max_cols);
      V_grav.leftCols(next_col) = matMul(rows_z, Z.leftCols(next_col));
      V_grav.middleCols<6>(kColRigid) += closed->persistent_structure.leftCols<6>();
      V_grav.middleCols<3>(kColXi) += closed->persistent_structure.rightCols<3>();
      V_grav.middleCols<3>(col_gyr(base_sample + 2)) += ang_ep.weights(0) * sigma_gyr * across_lever;
      V_grav.middleCols<3>(col_gyr(base_sample + 3)) += ang_ep.weights(1) * sigma_gyr * across_lever;
      V_grav.middleCols<3>(col_gyr(win_start_s0)) -= win_start_w(0) * sigma_gyr * across_lever;
      V_grav.middleCols<3>(col_gyr(win_start_s1)) -= win_start_w(1) * sigma_gyr * across_lever;
      V_grav.middleCols<3>(win_start_own_col) += matMul(across, win_start_own_sqrt);
      V_grav.middleCols<3>(next_col) -= matMul(across, lowerChol3(end_edge.covariance));
      next_col += 3;
      V_grav.middleCols<2>(next_col) = win_params.noise_static * Eigen::Matrix2d::Identity();
      next_col += 2;

      E.leftCols(next_col) =
        matMul(g_step.transition, E.leftCols(next_col)) - matMul(g_step.gain, V_grav.leftCols(next_col));
      assert_frame_bounds(k, "after_gravity");
    } else {
      EXPECT_FALSE(closed.has_value());
    }
  }
}
}  // namespace

// Oracle 6: 30-frame cross-scan shared boundary sample (2 * shared_noise) + dual horizon isolation
// (0.1 s LiDAR deskew vs 1.0 s wheel slip) + non-bracketed extrapolated tail + 10-frame gravity closures.
TEST(RouteAOracles, Oracle6CrossScanSharedSampleDualHorizonAndExtrapolatedTail30Frames)
{
  runOracle6DualHorizon30Frames();
}
