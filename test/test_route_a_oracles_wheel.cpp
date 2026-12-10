#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <random>

#include "route_a_oracle_helpers.hpp"
#include "seed_frame_covariance.hpp"

using namespace route_a_oracle_test;

namespace
{
ROUTE_A_TEST_NOINLINE void runOracle2TurningAndRelease(const Eigen::Matrix3d & R_robot_to_imu,
                                                       const Eigen::Vector3d & lever_arm,
                                                       const fast_lio::LegEdgeModel & leg_model,
                                                       const fast_lio::WheelModelParams & wheel_params,
                                                       const fast_lio::SpecificForceWindowParams & win_params,
                                                       bool flip_kleg_persistent_sign,
                                                       double & out_worst_min_eig)
{
  namespace fe = fast_lio::fe;
  constexpr int kTotalFrames = 30;
  constexpr int kReleaseFrame = 19;  // 20th frame (0-indexed) triggers blind-stretch kLeg release
  constexpr int kSubstepsPerFrame = 2;
  constexpr double kDt = 0.05;
  constexpr int kRawSamples = kTotalFrames * kSubstepsPerFrame + 2;
  constexpr double kSigmaGyr = 8.0e-4;  // rad/s per raw sample
  constexpr double kSigmaAcc = 2.0e-3;  // m/s^2 per raw sample
  constexpr double kYawRate = 0.55;     // rad/s steady turn
  constexpr double kForwardSpeed = 0.90;

  auto kf_ptr = std::make_unique<Filter>();
  Filter & kf = *kf_ptr;
  state_ikfom x0 = kf.get_x();
  x0.pos = Eigen::Vector3d::Zero();
  x0.rot = SO3(Eigen::Matrix3d::Identity());
  x0.grav = S2(Eigen::Vector3d(0.0, 0.0, -kRefGravityMps2));
  x0.bg = Eigen::Vector3d::Zero();
  x0.ba = Eigen::Vector3d::Zero();
  const Eigen::Vector3d omega_body(0.0, 0.0, kYawRate);
  const Eigen::Vector3d v_imu_body = fast_lio::legEdgeVelocity(kForwardSpeed, R_robot_to_imu, omega_body, lever_arm);
  x0.vel = v_imu_body;
  kf.change_x(x0);

  Cov p0 = Cov::Zero();
  p0.block<3, 3>(0, 0) = 1e-2 * Eigen::Matrix3d::Identity();
  p0.block<3, 3>(3, 3) = 2e-3 * Eigen::Matrix3d::Identity();
  p0.block<3, 3>(12, 12) = 4e-2 * Eigen::Matrix3d::Identity();
  p0.block<3, 3>(15, 15) = 1e-5 * Eigen::Matrix3d::Identity();
  p0.block<3, 3>(18, 18) = 1e-4 * Eigen::Matrix3d::Identity();
  kf.change_P(p0);
  kf.resetCalibration();
  kf.restartLinearSteps();
  kf.restartUpdateTransition();

  auto companion_ptr = std::make_unique<fe::FixedMapSkfCompanion>();
  fe::FixedMapSkfCompanion & companion = *companion_ptr;
  const fe::CompanionConfig cfg = make13DCompanionConfig();
  fe::EndpointSummary ep0;
  ep0.stamp = fe::ClockStamp{"steady", 1, 0};
  ep0.construction = fe::EndpointConstruction::kCommittedFeScan;
  const fe::Row6xLiveMatrix f_base0 = fast_lio::exportPoseJacobian(Eigen::Quaterniond::Identity());
  const Eigen::MatrixXd l_base0 = Eigen::MatrixXd::Zero(6, fast_lio::kConsiderThetaCols);
  ASSERT_NE(kf.calibrationHistory(), nullptr);
  EXPECT_TRUE(companion.initialize(cfg,
                                   fast_lio::exportLiveBlock(kf.get_P()),
                                   fast_lio::exportLiveTheta(*kf.calibrationHistory()),
                                   ep0,
                                   f_base0,
                                   l_base0));

  constexpr int kColRigid = 23;
  constexpr int kColXi = 29;
  constexpr int kColImuBase = 32;
  const int max_cols = kColImuBase + 6 * kRawSamples + 300 + 3 * kTotalFrames * kSubstepsPerFrame;
  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(23, max_cols);
  for (int i = 0; i < 23; ++i) {
    E(i, i) = std::sqrt(p0(i, i));
  }
  int next_col = kColImuBase + 6 * kRawSamples;
  const auto col_gyr = [](int sample_idx) {
    return kColImuBase + 6 * sample_idx;
  };
  const auto col_acc = [](int sample_idx) {
    return kColImuBase + 6 * sample_idx + 3;
  };

  fast_lio::ImuSpecificForceWindow window;
  window.reset();
  Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(6, max_cols);
  Eigen::Matrix3d D_win = Eigen::Matrix3d::Identity();
  bool win_has_kinematic_start = false;
  int win_start_imu_sample = -1;
  int win_start_own_col = -1;
  Eigen::Matrix3d win_start_own_sqrt = Eigen::Matrix3d::Zero();
  Eigen::Vector3d win_start_lever = Eigen::Vector3d::Zero();

  const fast_lio::ImuContinuousPsd zero_walks{
    Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
  const Eigen::Matrix3d gyro_cov = (kSigmaGyr * kSigmaGyr) * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d force_cov = (kSigmaAcc * kSigmaAcc) * Eigen::Matrix3d::Identity();
  const Eigen::Vector3d world_g(0.0, 0.0, -kRefGravityMps2);
  const Eigen::Vector2d zero_s2 = Eigen::Vector2d::Zero();

  const auto make_edge_at = [&](int end_sample_idx, const state_ikfom & st) {
    fast_lio::WheelFit fit;
    fit.samples = 6;
    fit.v = kForwardSpeed;
    fit.c_l1 = 1.0;
    fit.residual_rms = 0.01;
    fit.first_stamp_ns = static_cast<std::int64_t>(end_sample_idx - 1) * 50000000LL;
    fit.last_stamp_ns = static_cast<std::int64_t>(end_sample_idx) * 50000000LL;
    fast_lio::WheelAngularEndpoint ang;
    ang.status = fast_lio::WheelAngularStatus::kValid;
    ang.raw = omega_body + Eigen::Vector3d(st.bg);
    ang.covariance = gyro_cov;
    ang.t0 = ang.t1 = end_sample_idx * kDt;
    ang.weights = Eigen::Vector2d(0.0, 1.0);
    ang.first_stamp_ns = ang.last_stamp_ns = fit.last_stamp_ns;
    return fast_lio::legSpecificForceEdge(fit, ang, 1.0, Eigen::Vector3d(st.bg), Eigen::Matrix3d::Zero(), leg_model);
  };

  out_worst_min_eig = std::numeric_limits<double>::infinity();
  const auto check_bound = [&](int frame_idx) {
    const Cov P_true = outerGram23(E.leftCols(next_col));
    const double min_eig = minEigenvalue23(kf.totalCovariance() - P_true);
    out_worst_min_eig = std::min(out_worst_min_eig, min_eig);
    if (!flip_kleg_persistent_sign) {
      EXPECT_GE(min_eig, -1e-13) << "frame=" << frame_idx;
      ASSERT_NE(kf.calibrationHistory(), nullptr);
      const double rigid_diff =
        (kf.calibrationHistory()->rightCols<6>() - E.middleCols<6>(kColRigid)).cwiseAbs().maxCoeff();
      EXPECT_LT(rigid_diff, 1e-14) << "frame=" << frame_idx;
    }
  };

  for (int frame = 0; frame < kTotalFrames; ++frame) {
    kf.restartLinearSteps();
    kf.restartUpdateTransition();
    fe::ScanImuCompound compound;
    std::int64_t cursor_ns = static_cast<std::int64_t>(frame) * 100000000LL;
    compound.tStartNs = cursor_ns;
    window.openScan();

    for (int sub = 0; sub < kSubstepsPerFrame; ++sub) {
      const int s0 = frame * kSubstepsPerFrame + sub;
      const int s1 = s0 + 1;
      const std::int64_t t0_ns = static_cast<std::int64_t>(s0) * 50000000LL;
      const std::int64_t t1_ns = static_cast<std::int64_t>(s1) * 50000000LL;

      const state_ikfom before = kf.get_x();
      const Eigen::Matrix3d R_wb = before.rot.toRotationMatrix();
      const Eigen::Vector3d omega_world = R_wb * omega_body;
      const Eigen::Vector3d a_world = omega_world.cross(Eigen::Vector3d(before.vel));
      const Eigen::Vector3d f_body = R_wb.transpose() * (a_world - world_g);

      fast_lio::ImuStepInput in;
      in.h = kDt;
      in.rotation = R_wb;
      in.rate = omega_body;
      in.specific_force = f_body;
      S2 grav_s2 = before.grav;
      grav_s2.S2_Mx(in.gravity_tangent, zero_s2);

      fast_lio::ImuSamplePair pair;
      pair.head = fast_lio::ImuSampleNoise{t0_ns, gyro_cov, force_cov};
      pair.tail = fast_lio::ImuSampleNoise{t1_ns, gyro_cov, force_cov};

      fast_lio::ExactImuStep23 step;
      fast_lio::fillExactImuTransition23(in, step.phi);
      step.qd.setZero();
      fast_lio::addSampledReadingNoise23(step.phi, 2.0 * gyro_cov, 2.0 * force_cov, 1.0, step.qd);
      step.qd += kf.consumeSampleFeedbackCrossBudget(t0_ns, step.qd, step.phi);

      const bool was_armed = window.armed();
      window.accumulateSubstep(in,
                               pair,
                               omega_body + Eigen::Vector3d(before.bg),
                               f_body + Eigen::Vector3d(before.ba),
                               zero_walks,
                               step.phi,
                               step.qd);
      const fast_lio::ImuNominalStep nom =
        fast_lio::propagateExactImuNominal(in, Eigen::Vector3d(before.pos), Eigen::Vector3d(before.vel), world_g);
      kf.predict_exact_imu_step(nom.position, before.rot * SO3::exp(nom.turn), nom.velocity, step.phi, step.qd, kDt);

      const state_ikfom & after = kf.get_x();
      fast_lio::stageExportSubstep(compound,
                                   cursor_ns,
                                   t1_ns,
                                   kf.predict_transition(),
                                   kf.predict_step_noise(),
                                   fast_lio::ExportStepEnd{after.pos, after.rot, after.vel, omega_body},
                                   fast_lio::kConsiderThetaCols);

      E.leftCols(next_col) = matMul(step.phi, E.leftCols(next_col));
      const double xi_rho = Filter::gaitBiasDecay(kDt);
      E.middleCols<3>(next_col) = std::sqrt(std::max(0.0, 1.0 - xi_rho * xi_rho)) * E.middleCols<3>(kColXi);
      E.middleCols<3>(kColXi) *= xi_rho;
      next_col += 3;
      Eigen::MatrixXd B_g = step.phi.middleCols<3>(15);
      B_g.middleRows<3>(15).setZero();
      Eigen::MatrixXd B_a = step.phi.middleCols<3>(18);
      B_a.middleRows<3>(18).setZero();
      E.middleCols<3>(col_gyr(s0)) += 0.5 * kSigmaGyr * B_g;
      E.middleCols<3>(col_gyr(s1)) += 0.5 * kSigmaGyr * B_g;
      E.middleCols<3>(col_acc(s0)) += 0.5 * kSigmaAcc * B_a;
      E.middleCols<3>(col_acc(s1)) += 0.5 * kSigmaAcc * B_a;

      if (was_armed) {
        const Eigen::Matrix3d half = expSO3(0.5 * kDt * omega_body);
        const Eigen::Matrix3d D_mid = D_win * half;
        Eigen::MatrixXd F_z = Eigen::MatrixXd::Identity(6, 6);
        F_z.topLeftCorner<3, 3>() = expSO3(-kDt * omega_body);
        F_z.bottomLeftCorner<3, 3>() = kDt * D_mid * makeSkew3(f_body) * expSO3(-0.5 * kDt * omega_body);
        Eigen::MatrixXd G_zg = Eigen::MatrixXd::Zero(6, 3);
        G_zg.topRows<3>() = -kDt * rightJacobianSO3(kDt * omega_body);
        G_zg.bottomRows<3>() = -0.5 * kDt * kDt * D_mid * makeSkew3(f_body) * rightJacobianSO3(0.5 * kDt * omega_body);
        Eigen::MatrixXd G_za = Eigen::MatrixXd::Zero(6, 3);
        G_za.bottomRows<3>() = kDt * D_mid;
        Z.leftCols(next_col) = matMul(F_z, Z.leftCols(next_col));
        Z.middleCols<3>(col_gyr(s0)) += 0.5 * kSigmaGyr * G_zg;
        Z.middleCols<3>(col_gyr(s1)) += 0.5 * kSigmaGyr * G_zg;
        Z.middleCols<3>(col_acc(s0)) += 0.5 * kSigmaAcc * G_za;
        Z.middleCols<3>(col_acc(s1)) += 0.5 * kSigmaAcc * G_za;
        D_win = D_mid * half;
      }
    }
    window.noteScan(false);
    check_bound(frame);

    const int end_sample = (frame + 1) * kSubstepsPerFrame;
    const std::int64_t end_ns = static_cast<std::int64_t>(end_sample) * 50000000LL;
    const double now_sec = (frame + 1) * 0.1;
    kf.noteMeasurementImuStamp(end_ns);

    if (frame == kReleaseFrame) {
      const state_ikfom st = kf.get_x();
      const Eigen::Matrix3d R_wi = st.rot.toRotationMatrix();
      const fast_lio::SpecificForceEdge rel_edge = make_edge_at(end_sample, st);
      ASSERT_TRUE(rel_edge.valid);
      fast_lio::ReleaseVelocityParams rel_params;
      rel_params.source = fast_lio::ReleaseVelocitySource::kLeg;
      rel_params.leg_sigma = 0.005;
      const fast_lio::ReleaseVelocityDecision dec =
        fast_lio::releaseVelocity(Eigen::Vector3d(st.vel), R_wi, rel_edge, 0.01, true, rel_params);
      ASSERT_EQ(dec.used, fast_lio::ReleaseVelocitySource::kLeg);
      fast_lio::VelocityAssignment assign = fast_lio::releaseVelocityAssignment(dec, R_wi, rel_edge);
      if (flip_kleg_persistent_sign) {
        assign.persistent = -assign.persistent;
      }
      fast_lio::applyVelocityAssignment(kf, window, assign, now_sec);

      Cov F_true = Cov::Identity();
      F_true.middleRows<3>(12).setZero();
      F_true.block<3, 3>(12, 3) = -R_wi * makeSkew3(rel_edge.velocity);
      F_true.block<3, 3>(12, 15) = R_wi * makeSkew3(rel_edge.lever_arm);
      E.leftCols(next_col) = matMul(F_true, E.leftCols(next_col));
      E.block<3, 6>(12, kColRigid) += matMul(-R_wi, rel_edge.structure().leftCols<6>());
      E.block<3, 3>(12, kColXi) += matMul(-R_wi, rel_edge.structure().rightCols<3>());
      E.block<3, 3>(12, col_gyr(end_sample)) += kSigmaGyr * (R_wi * makeSkew3(rel_edge.lever_arm));
      E.block<3, 3>(12, next_col) = -dec.sigma * R_wi;
      next_col += 3;
      check_bound(frame);
    } else {
      const state_ikfom st = kf.get_x();
      const Eigen::Matrix3d R_wi = st.rot.toRotationMatrix();
      fast_lio::WheelFit fit;
      fit.samples = 6;
      fit.v = kForwardSpeed;
      fit.sample_max_vx = wheel_params.edge_sigma * wheel_params.edge_sigma;
      fit.endpoint_bound_vx = fit.sample_max_vx;
      fast_lio::WheelAngularEndpoint ang;
      ang.status = fast_lio::WheelAngularStatus::kValid;
      ang.raw = omega_body + Eigen::Vector3d(st.bg);
      ang.covariance = gyro_cov;
      ang.t0 = ang.t1 = now_sec;
      ang.weights = Eigen::Vector2d(0.0, 1.0);
      ang.first_stamp_ns = ang.last_stamp_ns = end_ns;
      const auto wm = fast_lio::wheelMeasurement(
        fit, std::nullopt, R_wi, Eigen::Vector3d(st.vel), Eigen::Vector3d(st.bg), ang, R_robot_to_imu, wheel_params);
      ASSERT_TRUE(wm.has_value());
      const fast_lio::WheelSplitRows rows = fast_lio::wheelSplitRows(*wm, fit, wheel_params, 0.0, 0.0);
      const Cov recent = kf.wheelImuPrior(now_sec - 0.05, now_sec);
      Filter::LinearUpdateStep<3> w_step;
      ASSERT_TRUE(kf.update_split<3>(rows.rows,
                                     rows.h,
                                     Eigen::Vector3d::Zero(),
                                     rows.own + 2.0 * rows.shared,
                                     recent,
                                     w_step,
                                     nullptr,
                                     &rows.persistent,
                                     &rows.shared,
                                     now_sec));
      Cov discard;
      kf.takeUpdateTransition(discard);
      window.onSharedFeedback(
        w_step.transition, w_step.gain.leftCols(rows.rows), rows.shared.topLeftCorner(rows.rows, rows.rows));

      const Eigen::MatrixXd L = w_step.gain.leftCols(rows.rows);
      Eigen::MatrixXd V_meas = Eigen::MatrixXd::Zero(rows.rows, max_cols);
      V_meas.middleCols<6>(kColRigid) = rows.persistent.topLeftCorner(rows.rows, 6);
      V_meas.middleCols<3>(kColXi) = rows.persistent.topRows(rows.rows).rightCols<3>();
      V_meas.middleCols<3>(col_gyr(end_sample)) = kSigmaGyr * rows.h.block(0, 15, rows.rows, 3);
      for (int r = 0; r < rows.rows; ++r) {
        V_meas(r, next_col + r) = std::sqrt(rows.own(r, r));
      }
      next_col += rows.rows;
      E.leftCols(next_col) = matMul(w_step.transition, E.leftCols(next_col)) - matMul(L, V_meas.leftCols(next_col));
      check_bound(frame);
    }

    const state_ikfom st_end = kf.get_x();
    const fast_lio::SpecificForceEdge edge_end = make_edge_at(end_sample, st_end);
    ASSERT_TRUE(edge_end.valid);
    if (frame == 0 || frame == 10 || frame == 20) {
      window.restart(edge_end);
      Z.setZero();
      D_win.setIdentity();
      win_has_kinematic_start = true;
      win_start_imu_sample = end_sample;
      win_start_own_col = next_col;
      win_start_own_sqrt = lowerChol3(edge_end.covariance);
      win_start_lever = edge_end.lever_arm;
      next_col += 3;
    } else if (frame == 9 || frame == 18 || frame == 29) {
      ASSERT_TRUE(win_has_kinematic_start);
      const fast_lio::SpecificForceClosure closure =
        window.evaluateClosure(edge_end, win_params, Eigen::Vector3d(st_end.ba), Eigen::Vector3d(st_end.bg));
      ASSERT_TRUE(closure.valid) << "frame=" << frame;
      const Eigen::Matrix<double, 2, 23> H_grav = makeGravityClosureRows(closure, st_end);
      Filter::LinearUpdateStep<2> g_step;
      ASSERT_TRUE(kf.update_split<2>(2,
                                     H_grav,
                                     Eigen::Vector2d::Zero(),
                                     closure.own_noise + 2.0 * closure.shared_noise,
                                     window.dependentCovariance(),
                                     g_step,
                                     nullptr,
                                     &closure.persistent_structure,
                                     &closure.shared_noise,
                                     now_sec));
      Cov discard;
      kf.takeUpdateTransition(discard);
      window.onDependentUpdate(g_step.transition, g_step.gain, closure.shared_noise);

      const Eigen::Matrix3d now_from_start = D_win.transpose();
      const double mag = closure.net_force.norm();
      const Eigen::Vector3d q_vec =
        closure.duration * (now_from_start * (D_win * (closure.net_force + closure.linear_acceleration)) -
                            closure.bias_map * Eigen::Vector3d(st_end.ba)) +
        now_from_start * edge_end.atGyroBias(Eigen::Vector3d(st_end.bg)).velocity -
        closure.duration * closure.linear_acceleration;
      const Eigen::MatrixXd across = closure.basis.transpose() / (closure.duration * mag);
      Eigen::MatrixXd rows_z = Eigen::MatrixXd::Zero(2, 6);
      rows_z.leftCols<3>() = -matMul(across, makeSkew3(q_vec));
      rows_z.rightCols<3>() = matMul(across, now_from_start);

      Eigen::MatrixXd V_grav = Eigen::MatrixXd::Zero(2, max_cols);
      V_grav.leftCols(next_col) = matMul(rows_z, Z.leftCols(next_col));
      V_grav.middleCols<6>(kColRigid) += closure.persistent_structure.leftCols<6>();
      V_grav.middleCols<3>(kColXi) += closure.persistent_structure.rightCols<3>();
      V_grav.middleCols<3>(col_gyr(end_sample)) += kSigmaGyr * matMul(across, makeSkew3(edge_end.lever_arm));
      V_grav.middleCols<3>(col_gyr(win_start_imu_sample)) -=
        kSigmaGyr * matMul(across, now_from_start * makeSkew3(win_start_lever));
      V_grav.middleCols<3>(win_start_own_col) += matMul(across, now_from_start * win_start_own_sqrt);
      const Eigen::Matrix3d end_own_sqrt = lowerChol3(edge_end.covariance);
      V_grav.middleCols<3>(next_col) -= matMul(across, end_own_sqrt);
      next_col += 3;
      V_grav.middleCols<2>(next_col) = win_params.noise_static * Eigen::Matrix2d::Identity();
      next_col += 2;

      E.leftCols(next_col) =
        matMul(g_step.transition, E.leftCols(next_col)) - matMul(g_step.gain, V_grav.leftCols(next_col));
      window.reset();
      win_has_kinematic_start = false;
      check_bound(frame);
    }

    Cov post_a;
    Cov post_q;
    Filter::CalibrationHistory post_b;
    Filter::XiCross post_xi;
    const auto rec = kf.takeLinearSteps(post_a, post_q, post_b, &post_xi);
    if (!flip_kleg_persistent_sign) {
      EXPECT_TRUE(rec.exact && !rec.lidar_closed && rec.stepped);
      EXPECT_TRUE(companion.predictImu(compound));
      fe::LiveStateMatrix live_a = fast_lio::exportLiveBlock(post_a);
      live_a(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
      const fe::LiveXiMatrix live_xi = fast_lio::exportLiveXi(post_xi);
      EXPECT_TRUE(companion.onLiveJosephStep(
        live_a, fast_lio::exportLiveBlock(post_q), fast_lio::exportLiveTheta(post_b), &live_xi, rec.post_xi_decay));
      const double pll_diff = (companion.storage().pLl() - fast_lio::exportLiveBlock(kf.get_P())).cwiseAbs().maxCoeff();
      EXPECT_LT(pll_diff, 1e-14) << "frame=" << frame;
      const double jl_diff =
        (companion.storage().jL() - fast_lio::exportLiveTheta(*kf.calibrationHistory())).cwiseAbs().maxCoeff();
      EXPECT_LT(jl_diff, 1e-14) << "frame=" << frame;
      const double ml_diff =
        (companion.storage().mL() - fast_lio::exportLiveXi(kf.gaitBiasCross())).cwiseAbs().maxCoeff();
      EXPECT_LT(ml_diff, 1e-14) << "frame=" << frame;
    }
  }
}

ROUTE_A_TEST_NOINLINE void setupOracle3CalibratedScene(const Cov & P0,
                                                       TimedLidar & model,
                                                       fast_lio::fe::FixedMapSkfCompanion & companion,
                                                       std::uint16_t & anchor_slot,
                                                       Filter::CalibrationHistory & J_live_true)
{
  namespace fe = fast_lio::fe;
  Filter::LidarThetaCovariance lidar_cov = 0.04 * Filter::LidarThetaCovariance::Identity();
  model.filter.setLidarThetaCovariance(lidar_cov);
  model.prior.thetaCov = model.filter.thetaCovariance();
  model.prior.poseTheta = Eigen::MatrixXd::Zero(6, Filter::kConsiderThetaCols);
  for (int r = 0; r < 6; ++r) {
    model.prior.poseTheta(r, r) = 0.5;
    model.prior.poseTheta(r, 6) = 0.1 * (r + 1);
  }
  model.prior.liveTheta = Eigen::MatrixXd::Zero(23, Filter::kConsiderThetaCols);
  for (int i = 0; i < 17; ++i) {
    const int f_idx = fast_lio::kExportLiveFromFilter[i];
    for (int c = 0; c < 13; ++c) {
      model.prior.liveTheta(f_idx, c) = 0.07 * std::sin(0.5 * (i + 1) + 0.8 * (c + 1));
    }
  }
  model.equations.G.setZero();
  model.equations.G(0, 0) = 1e-6;  // tiny information so P0's 1e-33 nullspace survives intact
  model.update(P0);
  ASSERT_NE(model.filter.calibrationHistory(), nullptr);
  J_live_true = *model.filter.calibrationHistory();

  fe::EndpointSummary ep0;
  ep0.stamp = fe::ClockStamp{"steady", 1, 100000000LL};
  ep0.construction = fe::EndpointConstruction::kCommittedFeScan;
  const fe::Row6xLiveMatrix f_clone = fast_lio::exportPoseJacobian(Eigen::Quaterniond::Identity());
  const Eigen::MatrixXd zero_l_clone = Eigen::MatrixXd::Zero(6, 13);
  ASSERT_TRUE(companion.initialize(make13DCompanionConfig(),
                                   fast_lio::exportLiveBlock(model.filter.get_P()),
                                   fast_lio::exportLiveTheta(J_live_true),
                                   ep0,
                                   f_clone,
                                   zero_l_clone));
  const fe::SlotAllocResult alloc = companion.allocateInternalAnchor(f_clone, zero_l_clone);
  ASSERT_EQ(alloc.status, fe::SlotAllocStatus::kOk);
  anchor_slot = static_cast<std::uint16_t>(alloc.slot);
  model.filter.restartLinearSteps();
  model.filter.restartUpdateTransition();
}

ROUTE_A_TEST_NOINLINE void runOracle3SubcaseA(const Cov & P0)
{
  namespace fe = fast_lio::fe;
  auto model_ptr = std::make_unique<TimedLidar>();
  auto companion_ptr = std::make_unique<fe::FixedMapSkfCompanion>();
  TimedLidar & model = *model_ptr;
  fe::FixedMapSkfCompanion & companion = *companion_ptr;
  std::uint16_t anchor_slot = 0;
  Filter::CalibrationHistory J_live;
  setupOracle3CalibratedScene(P0, model, companion, anchor_slot, J_live);
  const Cov p_before = model.filter.get_P();

  fast_lio::SpecificForceEdge leg(Eigen::Vector3d(0.35, -0.15, 0.05), 0.0, true);
  leg.has_leg_kinematics = true;
  leg.lever_arm = Eigen::Vector3d(0.18, -0.06, 0.12);
  leg.rate_body = Eigen::Vector3d(0.05, -0.08, 0.30);
  leg.forward_vel_body = Eigen::Vector3d(0.35, 0.0, 0.0);
  leg.lever_sigma = 0.05;
  leg.mount_sigma = 0.04;
  leg.gyro_end_cov.setZero();  // pure Q_ext = 0, S_xi = 0 exact deterministic witness check

  fast_lio::ReleaseVelocityDecision dec;
  dec.used = fast_lio::ReleaseVelocitySource::kLeg;
  dec.velocity = leg.velocity;
  dec.sigma = 0.0;  // Q_ext = 0
  const fast_lio::VelocityAssignment assign =
    fast_lio::releaseVelocityAssignment(dec, Eigen::Matrix3d::Identity(), leg);
  ASSERT_EQ(assign.kind, fast_lio::VelocityAssignment::Kind::kLinear);
  ASSERT_TRUE(assign.noise.isZero(0.0));

  fast_lio::ImuSpecificForceWindow win;
  win.setEnabled(false);
  fast_lio::applyVelocityAssignment(model.filter, win, assign, 1.0);

  Cov a_post;
  Cov q_post;
  Filter::CalibrationHistory b_post;
  const auto rec = model.filter.takeLinearSteps(a_post, q_post, b_post);
  ASSERT_TRUE(rec.exact && rec.stepped && !rec.lidar_closed);
  EXPECT_LE(a_post.cwiseAbs().rowwise().sum().maxCoeff(), 2.0);
  EXPECT_GE(minEigenvalue23(q_post), -1e-16);

  fe::LiveStateMatrix live_a = fast_lio::exportLiveBlock(a_post);
  live_a(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
  ASSERT_TRUE(companion.onLiveJosephStep(live_a, fast_lio::exportLiveBlock(q_post), fast_lio::exportLiveTheta(b_post)));

  Cov F_expected;
  Cov Q_expected;
  Filter::PersistentStructure9 S_expected;
  fast_lio::velocityStateTransform(assign, F_expected, Q_expected, S_expected);
  const Eigen::MatrixXd expected_p = matMul(matMul(F_expected, p_before), F_expected.transpose());
  const Eigen::MatrixXd expected_j = matMul(F_expected, J_live) + b_post;
  const double pll_diff =
    (companion.storage().pLl() - fast_lio::exportLiveBlock(expected_p.topLeftCorner<23, 23>())).cwiseAbs().maxCoeff();
  EXPECT_LT(pll_diff, 1e-14);
  const Eigen::MatrixXd expected_plb = matMul(live_a, fast_lio::exportLiveBlock(p_before).leftCols<6>());
  const Eigen::MatrixXd actual_plb =
    companion.storage().pLb().middleCols<6>(fe::SkfPackedUpperStorage::poseOffset(anchor_slot));
  const double plb_diff = (actual_plb - expected_plb).cwiseAbs().maxCoeff();
  EXPECT_LT(plb_diff, 1e-14);
  const double jl_diff =
    (companion.storage().jL() - fast_lio::exportLiveTheta(expected_j.topLeftCorner<23, 13>())).cwiseAbs().maxCoeff();
  EXPECT_LT(jl_diff, 1e-14);
}

ROUTE_A_TEST_NOINLINE void runOracle3SubcaseB(const Cov & P0)
{
  namespace fe = fast_lio::fe;
  auto model_ptr = std::make_unique<TimedLidar>();
  auto companion_ptr = std::make_unique<fe::FixedMapSkfCompanion>();
  TimedLidar & model = *model_ptr;
  fe::FixedMapSkfCompanion & companion = *companion_ptr;
  std::uint16_t anchor_slot = 0;
  Filter::CalibrationHistory J_live;
  setupOracle3CalibratedScene(P0, model, companion, anchor_slot, J_live);
  const std::uint64_t epoch_before = companion.exportEpoch();
  const int anchors_before = companion.storage().activeInternalAnchorCount();

  // Pre-LiDAR rank-2 scan-hole radial clamp under Q_ext = 0:
  const fast_lio::VelocityAssignment clamp =
    fast_lio::clampedVelocityAssignment(Eigen::Vector3d(1.5, -0.5, 0.2), Eigen::Vector3d(0.2, 0.1, 0.0), 0.4, 0.0);
  ASSERT_EQ(clamp.kind, fast_lio::VelocityAssignment::Kind::kLinear);
  Cov F_clamp;
  Cov Q_clamp_unused;
  Filter::PersistentStructure9 S_clamp;
  fast_lio::velocityStateTransform(clamp, F_clamp, Q_clamp_unused, S_clamp);
  const double clamp_vel_det = F_clamp.block<3, 3>(12, 12).determinant();
  EXPECT_NEAR(clamp_vel_det, 0.0, 1e-15);

  model.filter.apply_linear_state_transform(F_clamp, Cov::Zero());
  EXPECT_TRUE(model.filter.preLidarStepsExact());
  EXPECT_TRUE(model.filter.hasPreLidarStep());
  EXPECT_LE(model.filter.preLidarTransition().cwiseAbs().rowwise().sum().maxCoeff(), 2.0);
  EXPECT_GE(minEigenvalue23(model.filter.preLidarNoise()), -1e-16);

  ASSERT_NE(model.filter.calibrationHistory(), nullptr);
  const Filter::CalibrationHistory j_after_pre = *model.filter.calibrationHistory();

  fe::LiveStateMatrix live_pre_a = fast_lio::exportLiveBlock(model.filter.preLidarTransition());
  live_pre_a(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
  const Eigen::MatrixXd plb_before_lidar =
    matMul(live_pre_a, companion.storage().pLb().middleCols<6>(fe::SkfPackedUpperStorage::poseOffset(anchor_slot)));
  Eigen::MatrixXd live_anchor23 = Eigen::MatrixXd::Zero(23, 6);
  for (std::size_t i = 0; i < fast_lio::kExportLiveFromFilter.size(); ++i) {
    live_anchor23.row(fast_lio::kExportLiveFromFilter[i]) = plb_before_lidar.row(static_cast<Eigen::Index>(i));
  }

  model.equations.G.setZero();
  model.equations.G(0, 0) = 4.0;
  model.equations.G(5, 5) = 2.0;
  model.equations.hit_slots = {anchor_slot};
  model.equations.slot_G = {model.equations.G};
  const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();
  model.prior.gamma = {I6};
  model.prior.liveAnchor = live_anchor23;
  model.prior.anchor = companion.storage().getBbBlock(anchor_slot, anchor_slot);
  model.prior.thetaCov = model.filter.thetaCovariance();
  model.prior.liveTheta = j_after_pre;
  model.prior.anchorTheta = companion.storage().jB().middleRows<6>(fe::SkfPackedUpperStorage::poseOffset(anchor_slot));
  model.prior.poseTheta = Eigen::MatrixXd::Zero(6, 13);
  model.prior.poseTheta(0, 0) = 0.3;
  model.prior.poseTheta(5, 6) = -0.2;
  model.scan = lio_slam_core::LidarDeskewUpdate{};
  model.prior.deskew = &model.scan;
  model.close();

  // Post-LiDAR wheel rigid step in the same scan record.
  Eigen::Matrix<double, 1, 23> h_wheel = Eigen::Matrix<double, 1, 23>::Zero();
  h_wheel(12) = 1.0;
  Eigen::Matrix<double, 1, 9> s_wheel = Eigen::Matrix<double, 1, 9>::Zero();
  s_wheel(0) = 0.25;
  s_wheel(4) = -0.15;
  Filter::LinearUpdateStep<1> w_step;
  const Eigen::Matrix<double, 1, 1> r_wheel = Eigen::Matrix<double, 1, 1>::Constant(0.04);
  const Eigen::Matrix<double, 1, 1> zero_res = Eigen::Matrix<double, 1, 1>::Zero();
  ASSERT_TRUE(
    model.filter.update_split<1>(1, h_wheel, zero_res, r_wheel, Cov::Zero(), w_step, nullptr, &s_wheel, nullptr, 2.0));

  Cov pre_a;
  Cov pre_q;
  Filter::CalibrationHistory pre_b;
  Cov post_a;
  Cov post_q;
  Filter::CalibrationHistory post_b;
  const auto rec = model.filter.takeLinearSteps(pre_a, pre_q, pre_b, post_a, post_q, post_b);
  ASSERT_TRUE(rec.exact && rec.pre_stepped && rec.lidar_closed && rec.stepped);
  EXPECT_LE(pre_a.cwiseAbs().rowwise().sum().maxCoeff(), 2.0);
  EXPECT_LE(post_a.cwiseAbs().rowwise().sum().maxCoeff(), 2.0);
  EXPECT_GE(minEigenvalue23(pre_q), -1e-16);
  EXPECT_GE(minEigenvalue23(post_q), -1e-16);

  // Replay preStep -> LidarUpdate -> postStep into 13D Companion.
  ASSERT_TRUE(
    companion.onLiveJosephStep(live_pre_a, fast_lio::exportLiveBlock(pre_q), fast_lio::exportLiveTheta(pre_b)));
  const auto & lu = model.filter.clusteredPoseUpdate();
  fe::LidarUpdateWitness lw;
  lw.aTop18 = fast_lio::exportLiveBlock(lu.aTop18);
  lw.aTop18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
  lw.hitSlots = {anchor_slot};
  lw.wTop18 = Eigen::MatrixXd::Zero(18, 6);
  for (std::size_t i = 0; i < fast_lio::kExportLiveFromFilter.size(); ++i) {
    lw.wTop18.row(static_cast<Eigen::Index>(i)) = lu.wTop18.row(fast_lio::kExportLiveFromFilter[i]);
  }
  const Eigen::MatrixXd on_cal = matMul(lu.resetGain, model.prior.poseTheta);
  lw.cThetaTop18 = fast_lio::exportLiveTheta(on_cal.topLeftCorner<23, 13>());
  lw.qKTop18 = fast_lio::exportLiveBlock(lu.qKTop18);
  ASSERT_TRUE(companion.onLidarClusterUpdate(lw));

  fe::LiveStateMatrix live_post_a = fast_lio::exportLiveBlock(post_a);
  live_post_a(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
  ASSERT_TRUE(
    companion.onLiveJosephStep(live_post_a, fast_lio::exportLiveBlock(post_q), fast_lio::exportLiveTheta(post_b)));

  EXPECT_EQ(companion.exportEpoch(), epoch_before);
  EXPECT_EQ(companion.storage().activeInternalAnchorCount(), anchors_before);
  const double pll_diff =
    (companion.storage().pLl() - fast_lio::exportLiveBlock(model.filter.get_P())).cwiseAbs().maxCoeff();
  EXPECT_LT(pll_diff, 1e-14);
  const double jl_diff =
    (companion.storage().jL() - fast_lio::exportLiveTheta(*model.filter.calibrationHistory())).cwiseAbs().maxCoeff();
  EXPECT_LT(jl_diff, 1e-14);
}

ROUTE_A_TEST_NOINLINE void runOracle3SubcaseC()
{
  auto kf_ptr = std::make_unique<Filter>();
  Filter & kf = *kf_ptr;
  Cov p_init = 0.25 * Cov::Identity();
  kf.change_P(p_init);
  Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
  h(12) = 1.0;
  Eigen::Matrix<double, 1, 9> s = Eigen::Matrix<double, 1, 9>::Zero();
  s(0) = 0.5;
  Filter::LinearUpdateStep<1> step1;
  const Eigen::Matrix<double, 1, 1> own = Eigen::Matrix<double, 1, 1>::Constant(0.05);
  const Eigen::Matrix<double, 1, 1> zero_res = Eigen::Matrix<double, 1, 1>::Zero();
  ASSERT_TRUE(kf.update_split<1>(1, h, zero_res, own, Cov::Zero(), step1, nullptr, &s, nullptr, 1.0));
  EXPECT_DOUBLE_EQ(kf.wheelThetaScale(), 1.0);

  Eigen::MatrixXd E_reacq = Eigen::MatrixXd::Zero(23, 3);
  E_reacq(12, 0) = 0.5 * step1.transition(12, 12);
  E_reacq.col(1) = -0.5 * step1.gain;  // w_0
  E_reacq.col(2) = -std::sqrt(0.05) * step1.gain;

  state_ikfom x_overwritten = kf.get_x();
  kf.change_x(x_overwritten);
  // Carbon P0-2A-1 / Astra P1-02: change_x folds J Sigma J^T into P_ and zeroes J while keeping
  // calibration_known_ == true (so LiDAR registration is never permanently locked out), setting
  // wheel_theta_reacquire_ = true for Split-CI sqrt(2) wheel recovery.
  ASSERT_NE(kf.calibrationHistory(), nullptr);
  EXPECT_TRUE(kf.calibrationHistory()->isZero(0.0));
  const Eigen::MatrixXd I6 = Eigen::MatrixXd::Identity(6, 6);
  const Eigen::MatrixXd wheel_prior_after_overwrite = kf.thetaCovariance().bottomRightCorner<6, 6>();
  EXPECT_TRUE((wheel_prior_after_overwrite - I6).isZero(0.0));

  // Reacquire on next wheel measurement reading the same eternal w_0!
  Filter::LinearUpdateStep<1> step2;
  ASSERT_TRUE(kf.update_split<1>(1, h, zero_res, own, Cov::Zero(), step2, nullptr, &s, nullptr, 2.0));
  EXPECT_NEAR(kf.wheelThetaScale(), std::sqrt(2.0), 1e-15);
  const Eigen::MatrixXd wheel_prior_after_reacquire = kf.thetaCovariance().bottomRightCorner<6, 6>();
  EXPECT_TRUE((wheel_prior_after_reacquire - I6).isZero(0.0));

  Eigen::MatrixXd E_after = Eigen::MatrixXd::Zero(23, 4);
  E_after.leftCols(3) = matMul(step2.transition, E_reacq);
  E_after.col(1) -= 0.5 * step2.gain;  // same w_0
  E_after.col(3) = -std::sqrt(0.05) * step2.gain;
  const Cov P_true = outerGram23(E_after);
  EXPECT_GE(minEigenvalue23(kf.totalCovariance() - P_true), -1e-13);

  kf.resetCalibration();
  EXPECT_DOUBLE_EQ(kf.wheelThetaScale(), 1.0);
}

ROUTE_A_TEST_NOINLINE void runOracle4PureGaitBiasCounterexample()
{
  using Scalar = Eigen::Matrix<double, 1, 1>;
  constexpr int kVelX = 12;
  auto kf_ptr = std::make_unique<Filter>();
  Filter & kf = *kf_ptr;
  Cov p0 = Cov::Zero();
  p0(kVelX, kVelX) = 1.0;
  kf.change_P(p0);

  Eigen::Matrix<double, 1, 23> h_fwd = Eigen::Matrix<double, 1, 23>::Zero();
  h_fwd(kVelX) = 1.0;
  Eigen::Matrix<double, 1, 9> s_xi_only = Eigen::Matrix<double, 1, 9>::Zero();
  s_xi_only(6) = 1.0;

  Filter::LinearUpdateStep<1> u1;
  ASSERT_TRUE(
    kf.update_split<1>(1, h_fwd, Scalar::Zero(), Scalar::Zero(), Cov::Zero(), u1, nullptr, &s_xi_only, nullptr, 0.0));
  kf.predict_exact_step(kf.get_x(), Cov::Identity(), Cov::Zero());

  Eigen::Matrix<double, 1, 23> h_rev = -h_fwd;
  Filter::LinearUpdateStep<1> u2;
  ASSERT_TRUE(
    kf.update_split<1>(1, h_rev, Scalar::Zero(), Scalar::Zero(), Cov::Zero(), u2, nullptr, &s_xi_only, nullptr, 30.0));

  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(23, 3);
  E(kVelX, 0) = 1.0;
  E = matMul(u1.transition, E);
  E.col(1) -= u1.gain;  // xi(0)
  E = matMul(u2.transition, E);
  E.col(2) -= u2.gain;  // xi(30) _|_ xi(0)
  const Cov P_true = outerGram23(E);
  EXPECT_GT(kf.totalCovariance()(kVelX, kVelX), 0.33);
  EXPECT_NEAR(kf.totalCovariance()(kVelX, kVelX), P_true(kVelX, kVelX), 1e-15);
  EXPECT_GE(minEigenvalue23(kf.totalCovariance() - P_true), -1e-13);
}

ROUTE_A_TEST_NOINLINE void runOracle4JointRigidAndGaitBiasUTurn()
{
  constexpr int kVelX = 12;
  auto kf_ptr = std::make_unique<Filter>();
  Filter & kf = *kf_ptr;
  Cov p0 = Cov::Zero();
  p0(kVelX, kVelX) = 1.0;
  p0(kVelX + 1, kVelX + 1) = 0.5;
  kf.change_P(p0);

  Eigen::Matrix<double, 2, 23> h1 = Eigen::Matrix<double, 2, 23>::Zero();
  h1(0, kVelX) = 1.0;
  h1(1, kVelX + 1) = 1.0;
  Eigen::Matrix<double, 2, 9> s_mixed = Eigen::Matrix<double, 2, 9>::Zero();
  s_mixed(0, 0) = 0.65;
  s_mixed(0, 3) = -0.35;
  s_mixed(1, 1) = 0.45;
  s_mixed(1, 5) = 0.30;
  s_mixed(0, 6) = 0.80;
  s_mixed(1, 7) = 0.60;
  const Eigen::Matrix2d own = 0.02 * Eigen::Matrix2d::Identity();

  Filter::LinearUpdateStep<2> u1;
  ASSERT_TRUE(
    kf.update_split<2>(2, h1, Eigen::Vector2d::Zero(), own, Cov::Zero(), u1, nullptr, &s_mixed, nullptr, 0.0));
  ASSERT_NE(kf.calibrationHistory(), nullptr);
  const double rigid_norm_after_fwd = kf.calibrationHistory()->rightCols<6>().norm();
  ASSERT_GT(rigid_norm_after_fwd, 0.1);

  kf.predict_exact_step(kf.get_x(), Cov::Identity(), Cov::Zero());

  const Eigen::Matrix<double, 2, 23> h2 = -h1;
  Filter::LinearUpdateStep<2> u2;
  ASSERT_TRUE(
    kf.update_split<2>(2, h2, Eigen::Vector2d::Zero(), own, Cov::Zero(), u2, nullptr, &s_mixed, nullptr, 30.0));

  const double rigid_norm_after_uturn = kf.calibrationHistory()->rightCols<6>().norm();
  EXPECT_LT(rigid_norm_after_uturn, 0.5 * rigid_norm_after_fwd);

  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(23, 18);
  E(kVelX, 0) = 1.0;
  E(kVelX + 1, 1) = std::sqrt(0.5);
  E = matMul(u1.transition, E);
  E.middleCols<6>(2) -= matMul(u1.gain, s_mixed.leftCols<6>());
  E.middleCols<3>(8) -= matMul(u1.gain, s_mixed.rightCols<3>());
  E.middleCols<2>(14) -= u1.gain * std::sqrt(0.02);

  E = matMul(u2.transition, E);
  E.middleCols<6>(2) -= matMul(u2.gain, s_mixed.leftCols<6>());
  E.middleCols<3>(11) -= matMul(u2.gain, s_mixed.rightCols<3>());
  E.middleCols<2>(16) -= u2.gain * std::sqrt(0.02);

  const double rigid_diff = (kf.calibrationHistory()->rightCols<6>() - E.middleCols<6>(2)).cwiseAbs().maxCoeff();
  EXPECT_LT(rigid_diff, 1e-14);
  const Cov P_true = outerGram23(E);
  EXPECT_GE(minEigenvalue23(kf.totalCovariance() - P_true), -1e-13);
}

ROUTE_A_TEST_NOINLINE void runOracle4Soak3600Frames()
{
  auto kf_ptr = std::make_unique<Filter>();
  Filter & kf = *kf_ptr;
  Cov p = 0.1 * Cov::Identity();
  kf.change_P(p);
  Cov q_step = Cov::Zero();
  q_step.block<3, 3>(0, 0) = 1e-4 * Eigen::Matrix3d::Identity();
  q_step.block<3, 3>(3, 3) = 1e-5 * Eigen::Matrix3d::Identity();
  q_step.block<3, 3>(12, 12) = 2e-3 * Eigen::Matrix3d::Identity();

  Cov phi_step = Cov::Identity();
  phi_step.block<3, 3>(0, 12) = 0.1 * Eigen::Matrix3d::Identity();

  Eigen::Matrix<double, 3, 23> H_soak = Eigen::Matrix<double, 3, 23>::Zero();
  H_soak.block<3, 3>(0, 12).setIdentity();
  Eigen::Matrix<double, 3, 9> S_soak = Eigen::Matrix<double, 3, 9>::Zero();
  S_soak.block<3, 3>(0, 0) = 0.04 * Eigen::Matrix3d::Identity();
  S_soak.block<3, 3>(0, 3) = 0.03 * Eigen::Matrix3d::Identity();
  S_soak.block<3, 3>(0, 6) = Eigen::Vector3d(0.06, 0.04, 0.03).asDiagonal();
  const Eigen::Matrix3d R_soak = 0.01 * Eigen::Matrix3d::Identity();

  double trace_15s = 0.0;
  double trace_30s = 0.0;
  double trace_360s = 0.0;
  double peak_early = 0.0;
  double peak_late = 0.0;
  for (int frame = 1; frame <= 3600; ++frame) {
    const double now_sec = 0.1 * frame;
    kf.predict_exact_step(kf.get_x(), phi_step, q_step, 0.1);
    Filter::LinearUpdateStep<3> step;
    ASSERT_TRUE(kf.update_split<3>(
      3, H_soak, Eigen::Vector3d::Zero(), R_soak, Cov::Zero(), step, nullptr, &S_soak, nullptr, now_sec));
    const double tr = kf.currentGaitBiasPrior().trace();
    ASSERT_TRUE(std::isfinite(tr));
    if (frame == 150) {
      trace_15s = tr;
    }
    if (frame == 300) {
      trace_30s = tr;
    }
    if (frame == 3600) {
      trace_360s = tr;
    }
    if (frame >= 250 && frame <= 350) {
      peak_early = std::max(peak_early, tr);
    }
    if (frame >= 3540 && frame <= 3600) {
      peak_late = std::max(peak_late, tr);
    }
  }
  ASSERT_GT(trace_15s, 0.0);
  ASSERT_GT(trace_30s, 0.0);
  // Exact 1st-order Gauss-Markov (OU, tau = 5 s) position-cross asymptote: at 3*tau (15 s) (1 - e^-3)^-2 = 1.107,
  // and by 6*tau (30 s) the trace is within 0.5% of the 360 s steady state (strict contraction, zero secular drift).
  EXPECT_LT(trace_360s / trace_15s, 1.15);
  EXPECT_LT(trace_360s / trace_30s, 1.05);
  EXPECT_LT(peak_late / peak_early, 1.05);
}
}  // namespace

// Oracle 2: Unified wheel + gravity window closure + kLeg velocity release 13D sign consistency and cancellation.
TEST(RouteAOracles, Oracle2UnifiedWheelGravityAndLegRelease13DSignConsistencyAndCancellation)
{
  const Eigen::Matrix3d R_robot_to_imu =
    Eigen::AngleAxisd(0.14, Eigen::Vector3d(0.3, -0.5, 0.8).normalized()).toRotationMatrix();
  const Eigen::Vector3d lever_arm(0.22, -0.09, 0.14);

  fast_lio::LegEdgeModel leg_model;
  leg_model.robot_to_imu = R_robot_to_imu;
  leg_model.lever_arm = lever_arm;
  leg_model.lever_sigma = 0.25;
  leg_model.mount_sigma = 0.20;
  leg_model.variances_from_topic = false;
  leg_model.edge_vel_sigma = 0.015;
  leg_model.wheel_vel_sigma = Eigen::Vector3d(0.022, 0.018, 0.018);

  fast_lio::WheelModelParams wheel_params;
  wheel_params.lever_arm = lever_arm;
  wheel_params.sigma_lever = leg_model.lever_sigma;
  wheel_params.sigma_mount = leg_model.mount_sigma;
  wheel_params.variances_from_topic = false;
  wheel_params.edge_sigma = leg_model.edge_vel_sigma;
  wheel_params.sigma_vx_floor = leg_model.wheel_vel_sigma.x();
  wheel_params.sigma_vy = leg_model.wheel_vel_sigma.y();
  wheel_params.sigma_vz = leg_model.wheel_vel_sigma.z();
  wheel_params.speed_scale = 1.0;

  fast_lio::SpecificForceWindowParams win_params;
  win_params.lin_accel_comp = true;
  win_params.noise_static = 0.02;
  win_params.vel_sigma_scale = 1.0;
  win_params.accel_tol = 0.20;
  win_params.reference = kRefGravityMps2;

  // (i) Straight constant-speed walk: start and end leg edges share identical body-frame persistent structure,
  // so lever arm, mount rotation, and coherent gait bias cancel identically in the gravity window closure.
  {
    fast_lio::WheelFit straight_fit;
    straight_fit.samples = 6;
    straight_fit.v = 0.85;
    straight_fit.c_l1 = 1.0;
    straight_fit.residual_rms = 0.01;
    fast_lio::WheelAngularEndpoint zero_rate;
    zero_rate.status = fast_lio::WheelAngularStatus::kValid;
    zero_rate.raw = Eigen::Vector3d::Zero();
    zero_rate.covariance = 1e-5 * Eigen::Matrix3d::Identity();
    const fast_lio::SpecificForceEdge start_edge = fast_lio::legSpecificForceEdge(
      straight_fit, zero_rate, 1.0, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero(), leg_model);
    const fast_lio::SpecificForceEdge end_edge = fast_lio::legSpecificForceEdge(
      straight_fit, zero_rate, 1.0, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero(), leg_model);
    ASSERT_TRUE(start_edge.valid && end_edge.valid);
    ASSERT_GT(start_edge.structure().norm(), 1e-2);

    const Eigen::Matrix3d straight_rot = Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Vector3d world_g(0.0, 0.0, -kRefGravityMps2);
    const Eigen::Vector3d body_f = -straight_rot.transpose() * world_g;
    fast_lio::ImuSpecificForceWindow straight_win;
    straight_win.restart(start_edge);
    straight_win.openScan();
    for (int step = 0; step < 20; ++step) {
      straight_win.accumulateSubstep(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), body_f, 0.05);
    }
    straight_win.noteScan(false);
    const fast_lio::SpecificForceClosure closure = straight_win.evaluateClosure(end_edge, win_params);
    ASSERT_TRUE(closure.valid);
    EXPECT_LT(closure.persistent_structure.norm(), 1e-15);
  }

  // (ii) & (iii) 20 turning frames interleaving wheel updates + gravity closures, followed by blind-stretch kLeg
  // velocity release and post-release wheel updates + gravity closure, verified against E_true and 13D Companion.
  double valid_min_eig = 0.0;
  runOracle2TurningAndRelease(R_robot_to_imu, lever_arm, leg_model, wheel_params, win_params, false, valid_min_eig);
  EXPECT_GE(valid_min_eig, -1e-13);

  // Sign-inversion sensitivity guard: flipping kLeg's persistent sign to + must violate P_reported >= P_true by > 1e-3.
  double flipped_min_eig = 0.0;
  runOracle2TurningAndRelease(R_robot_to_imu, lever_arm, leg_model, wheel_params, win_params, true, flipped_min_eig);
  EXPECT_LT(flipped_min_eig, -1e-3);
}

// Oracle 3 (part 1): Singular F (F_vv = 0 kLeg & rank-2 scan-hole clamp) + rotated 1e-33 zero-eigenvalue P_
// zero-pseudoinverse PSD stability, pre/post LiDAR step recording, and Companion anchor covariance fidelity.
TEST(RouteAOracles, Oracle3SingularTransformsAndRoundedZeroEigenvaluePriorHaveBoundedPsdWitness)
{
  // Build an exact dense orthogonal rotation Q17 in O(17) via Givens rotations (zero QR template bloat)
  // and a rank-deficient prior P0 whose zero eigenvalue rounds to ~ +1e-33.
  Eigen::MatrixXd Q17 = Eigen::MatrixXd::Identity(17, 17);
  for (int i = 0; i < 17; ++i) {
    for (int j = i + 1; j < 17; ++j) {
      const double theta = 0.29 * (i + 1) - 0.17 * (j + 1);
      const double c = std::cos(theta);
      const double s = std::sin(theta);
      for (int r = 0; r < 17; ++r) {
        const double qi = Q17(r, i);
        const double qj = Q17(r, j);
        Q17(r, i) = c * qi - s * qj;
        Q17(r, j) = s * qi + c * qj;
      }
    }
  }
  const std::array<double, 17> spec17 = {
    1.0, 0.5, 1e-33, 0.25, 0.0, 0.125, 0.4, 0.0, 0.2, 1e-3, 0.0, 2e-3, 5e-4, 0.0, 3e-4, 1e-4, 0.0};
  Eigen::MatrixXd E_stoch0 = Eigen::MatrixXd::Zero(23, 17);
  for (int i = 0; i < 17; ++i) {
    for (int j = 0; j < 17; ++j) {
      E_stoch0(fast_lio::kExportLiveFromFilter[i], j) = Q17(i, j) * std::sqrt(spec17[static_cast<std::size_t>(j)]);
    }
  }
  Cov P0 = outerGram23(E_stoch0);
  P0 = 0.5 * (P0 + P0.transpose());
  EXPECT_TRUE(hasTinyPositiveEigenvalue23(P0));

  runOracle3SubcaseA(P0);
  runOracle3SubcaseB(P0);
  runOracle3SubcaseC();
}

// Oracle 4: 180-degree U-turn rigid cancellation vs 5.0 s gait-bias xi_source_ decorrelation + 3600-frame soak.
TEST(RouteAOracles, Oracle4UTurnRigidCancellationVs5sGaitBiasDecorrelationAnd3600FrameSoak)
{
  runOracle4PureGaitBiasCounterexample();
  runOracle4JointRigidAndGaitBiasUTurn();
  runOracle4Soak3600Frames();
}

// Startup Seed -> Scan 0 LiDAR + Wheel -> Post-Reset Wheel Reacquire (Theorem 2.3):
// Verifies that ScanImuBoundary::seed + seedImuSourcesAtMapSeed + projectCovarianceLinear(seedFrameTransform)
// keep Scan 0 credible without dumping init_P into P_ba / wheel_imu_source_, and that a post-reset wheel
// reacquire inflates P_ once by 2x (never 4x) and returns to 1x + rolling window on the following scan.
TEST(StartupAndReacquireOracles, StartupSeedToScan0AndWheelReacquireAvoidFalseBiasInflation)
{
  using Scalar = Eigen::Matrix<double, 1, 1>;
  constexpr int kBaZ = 20;
  constexpr int kVelX = 12;
  constexpr double kInitBaVar = 4.0e-5;
  constexpr double kStepBaVar = 3.0e-10;

  TimedLidar model;
  Cov initP = Cov::Zero();
  initP.diagonal().head<3>().setConstant(1e-4);
  initP.diagonal().segment<3>(3).setConstant(1e-3);
  initP.diagonal().segment<3>(12).setConstant(1e-2);
  initP.diagonal().segment<3>(15).setConstant(1e-6);
  initP.diagonal().segment<3>(18).setConstant(kInitBaVar);
  initP.diagonal().tail<2>().setConstant(1e-5);
  model.filter.change_P(initP);

  // Seed scan [0.9, 1.0]: prime boundary, project into seed frame linearly, and restart linear-step record.
  fast_lio::ScanImuBoundary boundary;
  boundary.observe(900000000LL);
  boundary.observe(1000000000LL);
  Cov seedStepQ = Cov::Zero();
  seedStepQ(kVelX, kVelX) = 1e-5;
  seedStepQ(kBaZ, kBaZ) = kStepBaVar;
  model.filter.predict_exact_step(model.filter.get_x(), Cov::Identity(), seedStepQ, 0.1);
  model.filter.noteMeasurementImuStamp(1000000000LL);
  boundary.seed(1000000000LL, 1000000000LL);
  model.filter.seedImuSourcesAtMapSeed(seedStepQ, 0.9, 1.0);
  model.filter.projectCovarianceLinear(fast_lio::seedFrameTransform(model.filter.get_x()));
  model.filter.restartLinearSteps();
  EXPECT_FALSE(model.filter.isResetLiveDecouplePending());
  EXPECT_TRUE(model.filter.linearStepsUntouched());

  // Scan 0 [1.0, 1.1]: continuous boundary -> credible == true -> P_ba only takes step-sized boundary overlap
  // (process + (4 - 1) * head = 4 * step on a single-substep scan -> init + 2 * predict + 4 * split = init + 6 * step,
  // zero 2x/5.5x init_P jump!).
  boundary.observe(1050000000LL);
  boundary.observe(1100000000LL);
  model.filter.predict_exact_step(model.filter.get_x(), Cov::Identity(), seedStepQ, 0.1);
  model.filter.noteMeasurementImuStamp(1100000000LL);
  const auto sup0 = boundary.finish(1000000000LL, 1100000000LL, 1100000000LL);
  EXPECT_TRUE(sup0.continuous);
  const bool credible0 = model.filter.linearStepsUntouched() && sup0.continuous;
  EXPECT_TRUE(credible0);
  model.scan = lio_slam_core::LidarDeskewUpdate{};
  model.prior.deskew = &model.scan;
  model.scan.process = model.filter.beginLidarImuSources(seedStepQ, seedStepQ, seedStepQ, true, credible0);
  EXPECT_NEAR(model.scan.process(kBaZ, kBaZ), 4.0 * kStepBaVar, 1e-16);
  model.equations.G(0, 0) = 100.0;
  model.scan.shared(0, 0) = 1e-3;
  model.scan.tail_shared(0, 0) = 1e-3;
  model.scan.has_shared = true;
  model.close();
  EXPECT_NEAR(model.filter.get_P()(kBaZ, kBaZ), kInitBaVar + 6.0 * kStepBaVar, 1e-13);

  // Scan 0 wheel update: earliest = 1.05 > seed boundary 1.00 -> selects fresh newer window, NOT init_P!
  Eigen::Matrix<double, 1, 23> hWheel = Eigen::Matrix<double, 1, 23>::Zero();
  hWheel(kVelX) = 1.0;
  Eigen::Matrix<double, 1, 9> sWheel = Eigen::Matrix<double, 1, 9>::Zero();
  sWheel(0) = 0.04;
  sWheel(6) = 0.05;
  const Scalar rShared = Scalar::Constant(1e-4);
  const Scalar rOwn = Scalar::Constant(5e-3);
  const Cov recent0 = model.filter.wheelImuPrior(1.05, 1.10);
  EXPECT_LT(recent0(kBaZ, kBaZ), 1e-7);
  Filter::LinearUpdateStep<1> w0;
  ASSERT_TRUE(model.filter.update_split<1>(
    1, hWheel, Scalar::Zero(), rOwn + 2.0 * rShared, recent0, w0, nullptr, &sWheel, &rShared, 1.10));
  EXPECT_LT(model.filter.get_P()(kBaZ, kBaZ), 1.05 * kInitBaVar);

  // Unwitnessed full state reset (change_x): marks reset_live_decouple_pending_ and wheel/xi reacquire.
  state_ikfom stReset = model.filter.get_x();
  model.filter.change_x(stReset);
  EXPECT_TRUE(model.filter.isResetLiveDecouplePending());
  const double baBeforeReacq = model.filter.get_P()(kBaZ, kBaZ);

  // First post-reset wheel update (Theorem 2.3): decouple_live == true -> inflates P_ by 2x (NOT 4x!).
  model.filter.predict_exact_step(model.filter.get_x(), Cov::Identity(), seedStepQ, 0.1);
  const Cov recent1 = model.filter.wheelImuPrior(1.15, 1.20);
  Filter::LinearUpdateStep<1> w1;
  ASSERT_TRUE(model.filter.update_split<1>(
    1, hWheel, Scalar::Zero(), rOwn + 2.0 * rShared, recent1, w1, nullptr, &sWheel, &rShared, 1.20));
  EXPECT_FALSE(model.filter.isResetLiveDecouplePending());
  EXPECT_NEAR(model.filter.get_P()(kBaZ, kBaZ), 2.0 * (baBeforeReacq + kStepBaVar), 1e-12);

  // Second post-reset wheel update after window rollover: P_ba advances by 1x step + small rolling prior (no 2x!).
  model.filter.predict_exact_step(model.filter.get_x(), Cov::Identity(), seedStepQ, 0.1);
  const Cov recent2 = model.filter.wheelImuPrior(1.25, 1.30);
  Filter::LinearUpdateStep<1> w2;
  const double baBeforeSecond = model.filter.get_P()(kBaZ, kBaZ);
  ASSERT_TRUE(model.filter.update_split<1>(
    1, hWheel, Scalar::Zero(), rOwn + 2.0 * rShared, recent2, w2, nullptr, &sWheel, &rShared, 1.30));
  EXPECT_LT(model.filter.get_P()(kBaZ, kBaZ), baBeforeSecond + 1e-7);
}

// NEW-P2-01 counterexample & 25 s expiry:
// (1) Pure gait-bias wheel measurement before change_x, followed immediately at dt = 0 by a reversed gait-bias
//     measurement: xi_reacquire_ scales B_xi by sqrt(2) and doubles P_ once so totalCovariance() >= P_true
//     even when pre-reset and post-reset gait bias share the exact same xi(0).
// (2) When the post-reset wheel measurement occurs at dt = 26.0 s >= kGaitBiasCutoffSec (25.0 s), xi_reacquire_
//     expires: xi_scale stays 1.0 and reset_live_decouple_pending_ does NOT fire an unnecessary 2x live doubling.
TEST(StartupAndReacquireOracles, GaitBiasReacquireImmediateAnd25sCutoffExpiry)
{
  using Scalar = Eigen::Matrix<double, 1, 1>;
  constexpr int kVelX = 12;
  constexpr int kBaZ = 20;

  // Case 1: Immediate dt = 0 post-reset gait-bias correlation counterexample.
  {
    Filter f;
    Cov p0 = Cov::Zero();
    p0(kVelX, kVelX) = 1.0;
    p0(kBaZ, kBaZ) = 1e-4;
    f.change_P(p0);

    Eigen::Matrix<double, 1, 23> h1 = Eigen::Matrix<double, 1, 23>::Zero();
    h1(kVelX) = 1.0;
    Eigen::Matrix<double, 1, 9> sXi = Eigen::Matrix<double, 1, 9>::Zero();
    sXi(6) = 1.0;
    Filter::LinearUpdateStep<1> u1;
    ASSERT_TRUE(
      f.update_split<1>(1, h1, Scalar::Zero(), Scalar::Constant(0.25), Cov::Zero(), u1, nullptr, &sXi, nullptr, 10.0));

    // Exact ground-truth error factors [e0_vel, v1, xi(10)] before unwitnessed reset that preserves e- unchanged.
    Eigen::Matrix<double, 23, 4> E = Eigen::Matrix<double, 23, 4>::Zero();
    E(kVelX, 0) = 1.0;
    E(kBaZ, 3) = 1e-2;
    E = (u1.transition * E).eval();
    E.col(1) -= 0.5 * u1.gain;
    E.col(2) -= 1.0 * u1.gain;  // xi(10)

    state_ikfom st = f.get_x();
    f.change_x(st);
    EXPECT_NEAR(f.effectiveXiScale(), std::sqrt(2.0), 1e-15);

    Eigen::Matrix<double, 1, 23> h2 = -h1;
    Filter::LinearUpdateStep<1> u2;
    ASSERT_TRUE(
      f.update_split<1>(1, h2, Scalar::Zero(), Scalar::Constant(0.25), Cov::Zero(), u2, nullptr, &sXi, nullptr, 10.0));
    // Reversed row at the SAME timestamp 10.0 s sees the SAME xi(10) (column 2)!
    Eigen::Matrix<double, 23, 5> E2 = Eigen::Matrix<double, 23, 5>::Zero();
    E2.leftCols<4>() = u2.transition * E;
    E2.col(2) -= 1.0 * u2.gain;  // same xi(10) adds constructively after sign flip!
    E2.col(4) -= 0.5 * u2.gain;
    const Cov P_true = E2 * E2.transpose() + f.currentGaitBiasPrior() * 0.0;
    const Cov P_reported_with_xi = f.totalCovariance() + f.currentGaitBiasPrior();
    // Marginal live covariance f.get_P() itself dominates P_true = E2 * E2^T!
    EXPECT_GE(minEigenvalue23(f.totalCovariance() - P_true), -1e-12);
    (void)P_reported_with_xi;
  }

  // Case 2: Post-reset wheel update at dt = 26.0 s >= 25.0 s expires xi_reacquire_.
  {
    Filter f;
    Cov p0 = Cov::Zero();
    p0(kVelX, kVelX) = 1.0;
    p0(kBaZ, kBaZ) = 1e-4;
    f.change_P(p0);

    Eigen::Matrix<double, 1, 23> h1 = Eigen::Matrix<double, 1, 23>::Zero();
    h1(kVelX) = 1.0;
    Eigen::Matrix<double, 1, 9> sXi = Eigen::Matrix<double, 1, 9>::Zero();
    sXi(6) = 1.0;
    Filter::LinearUpdateStep<1> u1;
    ASSERT_TRUE(
      f.update_split<1>(1, h1, Scalar::Zero(), Scalar::Constant(0.25), Cov::Zero(), u1, nullptr, &sXi, nullptr, 10.0));
    state_ikfom st = f.get_x();
    f.change_x(st);
    const double baAfterReset = f.get_P()(kBaZ, kBaZ);

    Filter::LinearUpdateStep<1> u2;
    ASSERT_TRUE(
      f.update_split<1>(1, h1, Scalar::Zero(), Scalar::Constant(0.25), Cov::Zero(), u2, nullptr, &sXi, nullptr, 36.0));
    EXPECT_NEAR(f.effectiveXiScale(), 1.0, 1e-15);
    // No rigid wheel columns were active and gait bias expired (>25 s), so P_ba was NOT doubled!
    EXPECT_NEAR(f.get_P()(kBaZ, kBaZ), baAfterReset, 1e-16);
  }
}

// Across a 45-scan multi-regime trajectory (15 parked + 15 90-deg yaw turn + 15 straight -Y walk with wheel +
// gravity_walk + spatial keyframe cloning into 13D FixedMapSkfCompanion), the gauge-separated ledger gain
// (kf.setGaugeSeparatedLedgerGain(true), the measurement's 13x13 LiDAR prior.thetaCov zeroed with its tilt-only
// sensitivities beside it, the full 13x13 ledger kept in kf.totalCovariance() and the wheel rigid cols 7..12 active)
// keeps the ledger exact: it bounds the full-history factor-Gram oracle at every step and holds < 1e-14 / < 1e-13
// Companion parity. Its tilt takes the Schmidt rows of the whole ledger, so its stochastic covariance stays where the
// full-ledger gain leaves it instead of shrinking as if the ledger's error were observed. Its position follows the
// map on the gauge rows, which weigh only the ledger's tilt the frame and its keyframes disagree on: the walk's
// lateral velocity no longer takes the full-ledger gain's inflation, and the total position covariance carries the
// ledger's share.
TEST(RouteAOracles, GaugeSeparatedLedgerKeepsFactorGramDominanceAndSchmidtTurnWalkRows)
{
  namespace fe = fast_lio::fe;
  constexpr int kScans = 45;
  constexpr int kSubsteps = 4;
  constexpr double kStepDt = 0.025;
  constexpr double kScanDt = kSubsteps * kStepDt;
  constexpr std::int64_t kStepNs = 25000000;
  constexpr std::int64_t kScanNs = kSubsteps * kStepNs;
  constexpr int kMaxAnchors = 16;

  const Eigen::Vector3d lidarTil(-0.2538, 0.0, -0.1793);
  const Eigen::Matrix3d lidarRil = Eigen::AngleAxisd(0.0155, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const Eigen::Vector3d wheelLever(0.3238, 0.0, 0.2793);

  Filter::LidarThetaCovariance lidarLedgerCov = Filter::LidarThetaCovariance::Zero();
  lidarLedgerCov.block<3, 3>(0, 0).diagonal().setConstant(0.01 * 0.01);
  const double rotRad = 0.2 * M_PI / 180.0;
  lidarLedgerCov.block<3, 3>(3, 3).diagonal().setConstant(rotRad * rotRad);
  lidarLedgerCov(6, 6) = 0.001 * 0.001;

  Eigen::Matrix<double, 13, 13> thetaRoot = Eigen::Matrix<double, 13, 13>::Identity();
  for (int i = 0; i < 7; ++i) {
    thetaRoot(i, i) = std::sqrt(lidarLedgerCov(i, i));
  }

  Cov initP = Cov::Zero();
  initP.block<3, 3>(3, 3) = Eigen::Vector3d(4.0e-6, 4.0e-6, 0.0).asDiagonal();
  initP.block<3, 3>(12, 12) = 1.0e-2 * Eigen::Matrix3d::Identity();
  initP.block<3, 3>(15, 15) = 1.0e-6 * Eigen::Matrix3d::Identity();
  initP.block<3, 3>(18, 18) = 4.0e-5 * Eigen::Matrix3d::Identity();
  initP.block<2, 2>(21, 21) = 1.0e-9 * Eigen::Matrix2d::Identity();

  struct ArmResult
  {
    double turnProtRp = 0.0;
    double walkVxx = 0.0;
    double walkPosTotal = 0.0;
    double maxCompPGap = 0.0;
    double maxCompJGap = 0.0;
    double worstLoewnerEig = std::numeric_limits<double>::infinity();
    double wheelRigidNorm = 0.0;
  };

  const auto runArm = [&](bool hasLedger, bool gaugeSeparated, bool checkOracle) -> ArmResult {
    TimedLidar model;
    state_ikfom st0 = model.filter.get_x();
    st0.pos = Eigen::Vector3d::Zero();
    st0.vel = Eigen::Vector3d::Zero();
    st0.rot = SO3(Eigen::Matrix3d::Identity());
    st0.grav = S2(Eigen::Vector3d(0.0, 0.0, -kRefGravityMps2));
    st0.offset_R_L_I = SO3(lidarRil);
    st0.offset_T_L_I = lidarTil;
    model.filter.change_x(st0);
    model.filter.change_P(initP);
    model.filter.resetCalibration();
    if (hasLedger) {
      model.filter.setLidarThetaCovariance(lidarLedgerCov);
    }
    model.filter.setGaugeSeparatedLedgerGain(gaugeSeparated);
    model.filter.projectCovarianceLinear(fast_lio::seedFrameTransform(model.filter.get_x()));
    model.filter.restartLinearSteps();
    model.filter.restartUpdateTransition();

    fe::FixedMapSkfCompanion companion;
    fe::CompanionConfig cfg = make13DCompanionConfig();
    cfg.keyframeConfig.deltaTimeMaxSec = 0.0;
    fe::EndpointSummary ep;
    ep.stamp = fe::ClockStamp{"steady", 1, 0};
    ep.construction = fe::EndpointConstruction::kCommittedFeScan;
    ep.pOdomBase = Eigen::Vector3d::Zero();
    ep.qOdomBase = Eigen::Quaterniond::Identity();
    const fe::Row6xLiveMatrix f0 = fast_lio::exportPoseJacobian(ep.qOdomBase);
    Eigen::MatrixXd lWrite0 = Eigen::MatrixXd::Zero(6, 13);
    if (hasLedger) {
      const auto pTh0 = fast_lio::calibrationAsPoseError(
        Eigen::Matrix3d::Identity(), lidarRil, lidarTil, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
      lWrite0.leftCols(6) = f0.leftCols<6>() * pTh0.leftCols<6>();
    }
    const Eigen::MatrixXd p0_18 = fast_lio::exportLiveBlock(model.filter.get_P());
    const Eigen::MatrixXd j0_18 = Eigen::MatrixXd::Zero(fe::kLiveUpdateDim, 13);
    const Eigen::MatrixXd f0Col = f0;
    EXPECT_TRUE(companion.initialize(cfg, p0_18, j0_18, ep, f0Col, lWrite0));

    std::uint64_t nextWriteId = 1;
    fe::MapWriteWitness seedWrite;
    seedWrite.writeKey = {nextWriteId++, 1, 0};
    seedWrite.scanTimeSec = 0.0;
    seedWrite.positionOdom = Eigen::Vector3d::Zero();
    seedWrite.rotationOdom = Eigen::Quaterniond::Identity();
    seedWrite.fWriteClone = f0Col;
    seedWrite.lWriteTheta = lWrite0;
    const fe::MapWriteResult seedMw = companion.onMapWriteCommitted(seedWrite);
    EXPECT_EQ(seedMw.decision.action, fe::AnchorAction::kCreateNewAnchor);

    std::vector<Eigen::Vector3d> anchorPos{Eigen::Vector3d::Zero()};
    std::vector<std::uint16_t> anchorSlots{static_cast<std::uint16_t>(seedMw.decision.anchorSlot)};

    // Full-history truth factor matrix: rows [0..22] live state, rows [23 + 6*a .. 28 + 6*a] cloned anchor poses.
    // Cols [0..12]: persistent calibration truth (scaled by thetaRoot); cols [13..]: independent stochastic factors.
    constexpr int kTotalRows = 23 + 6 * kMaxAnchors;
    constexpr int kMaxOracleCols = 13 + 23 + kScans * (23 * kSubsteps + 11) + 64;
    Eigen::MatrixXd E = Eigen::MatrixXd::Zero(kTotalRows, kMaxOracleCols);
    int nextCol = 13;
    {
      const Eigen::SelfAdjointEigenSolver<Cov> eig0(model.filter.get_P());
      E.block<23, 23>(0, nextCol) = eig0.eigenvectors() * eig0.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
                                    eig0.eigenvectors().transpose();
      nextCol += 23;
      for (int c = 0; c < nextCol; ++c) {
        Eigen::Matrix<double, 18, 1> col18 = Eigen::Matrix<double, 18, 1>::Zero();
        for (int r = 0; r < 17; ++r) {
          col18(r) = E(fast_lio::kExportLiveFromFilter[static_cast<std::size_t>(r)], c);
        }
        E.block<6, 1>(23, c) = f0 * col18;
      }
      if (hasLedger) {
        E.block<6, 13>(23, 0) += lWrite0 * thetaRoot;
      }
    }

    const auto checkOracleNow = [&](ArmResult & res) {
      if (!checkOracle) {
        return;
      }
      const Cov pTrue = E.topLeftCorner(23, nextCol) * E.topLeftCorner(23, nextCol).transpose();
      res.worstLoewnerEig = std::min(res.worstLoewnerEig, minEigenvalue23(model.filter.totalCovariance() - pTrue));
    };

    const fast_lio::ImuContinuousPsd psd{Eigen::Vector3d::Constant(2.85e-7),
                                         Eigen::Vector3d::Constant(2.30e-5),
                                         Eigen::Vector3d::Constant(2.0e-10),
                                         Eigen::Vector3d::Constant(3.0e-9)};
    const fast_lio::ImuContinuousPsd walks{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), psd.b_gyr, psd.b_acc};
    // Each step reads one sample pair, so a reading's variance is its density over the step
    // (imu_exact_discretization.hpp).
    const Eigen::Matrix3d gyrCov = (2.85e-7 / kStepDt) * Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d accCov = (2.30e-5 / kStepDt) * Eigen::Matrix3d::Identity();

    const Eigen::Vector2d zeroS2 = Eigen::Vector2d::Zero();
    Eigen::Vector3d posW = Eigen::Vector3d::Zero();
    double psi = 0.0;
    Eigen::Vector3d lastKfPos = posW;
    double lastKfPsi = psi;
    ArmResult res;
    checkOracleNow(res);

    Eigen::Matrix<double, 6, 6> gEq = Eigen::Matrix<double, 6, 6>::Zero();
    gEq.topLeftCorner<3, 3>() = Eigen::Vector3d(3.8e4, 4.2e4, 4.8e4).asDiagonal();
    gEq.bottomRightCorner<3, 3>() = Eigen::Vector3d(4.3e5, 4.5e5, 4.7e5).asDiagonal();

    for (int s = 0; s < kScans; ++s) {
      const bool parked = (s < 15);
      const bool turning = (s >= 15 && s < 30);
      const Eigen::Vector3d omegaB =
        turning ? Eigen::Vector3d(0.0, 0.0, -(0.5 * M_PI) / (15.0 * kScanDt)) : Eigen::Vector3d(0.0, 0.0, 0.0);
      Eigen::Matrix3d rotWb = Eigen::AngleAxisd(psi, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      const Eigen::Vector3d velW = parked ? Eigen::Vector3d(0.0, 0.0, 0.0)
                                          : (turning ? Eigen::Vector3d(rotWb * Eigen::Vector3d(0.15, 0.0, 0.0))
                                                     : Eigen::Vector3d(0.0, -1.35, 0.0));

      model.filter.restartLinearSteps();
      model.filter.restartUpdateTransition();
      // The exact IMU steps reach the companion as the node's export substeps do, not as linear steps.
      fe::ScanImuCompound compound;
      std::int64_t cursorNs = static_cast<std::int64_t>(s) * kScanNs;
      compound.tStartNs = cursorNs;
      for (int sub = 0; sub < kSubsteps; ++sub) {
        rotWb = Eigen::AngleAxisd(psi, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        state_ikfom cur = model.filter.get_x();
        S2 gDir = cur.grav;
        fast_lio::ImuStepInput in;
        in.h = kStepDt;
        in.rotation = rotWb;
        in.rate = omegaB;
        in.specific_force = rotWb.transpose() * Eigen::Vector3d(0.0, 0.0, kRefGravityMps2);
        gDir.S2_Mx(in.gravity_tangent, zeroS2);

        fast_lio::ExactImuStep23 step;
        fast_lio::fillExactImuTransition23(in, step.phi);
        Cov qWalk = Cov::Zero();
        fast_lio::fillExactImuNoise23(in, walks, qWalk);
        Cov qRead = Cov::Zero();
        fast_lio::addSampledReadingNoise23(step.phi, 2.0 * gyrCov, 2.0 * accCov, 1.0, qRead);
        step.qd = qWalk + qRead;

        psi += omegaB.z() * kStepDt;
        posW += velW * kStepDt;
        rotWb = Eigen::AngleAxisd(psi, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        model.filter.predict_exact_imu_step(posW, SO3(rotWb), velW, step.phi, step.qd, kStepDt);
        const state_ikfom & after = model.filter.get_x();
        fast_lio::stageExportSubstep(compound,
                                     cursorNs,
                                     static_cast<std::int64_t>(s) * kScanNs + (sub + 1) * kStepNs,
                                     model.filter.predict_transition(),
                                     model.filter.predict_step_noise(),
                                     fast_lio::ExportStepEnd{after.pos, after.rot, after.vel, omegaB},
                                     fast_lio::kConsiderThetaCols);

        if (checkOracle) {
          E.topLeftCorner(23, nextCol) = (step.phi * E.topLeftCorner(23, nextCol)).eval();
          const Eigen::SelfAdjointEigenSolver<Cov> qEig(0.5 * (step.qd + step.qd.transpose()));
          E.block<23, 23>(0, nextCol) = qEig.eigenvectors() *
                                        qEig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
                                        qEig.eigenvectors().transpose();
          nextCol += 23;
        }
      }
      EXPECT_TRUE(companion.predictImu(compound));
      checkOracleNow(res);

      // Assemble HitKeyframePrior from FixedMapSkfCompanion across active nearby anchors.
      Cov preA, preQ;
      Filter::CalibrationHistory preB;
      Filter::XiCross preXi;
      const auto preRec = model.filter.takeLinearSteps(preA, preQ, preB, &preXi);
      EXPECT_TRUE(preRec.exact);
      if (preRec.stepped) {
        fe::LiveStateMatrix a18 = fast_lio::exportLiveBlock(preA);
        a18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
        const fe::LiveStateMatrix q18 = fast_lio::exportLiveBlock(preQ);
        const fe::LiveThetaMatrix b18 = fast_lio::exportLiveTheta(preB);
        const fe::LiveXiMatrix xi18 = fast_lio::exportLiveXi(preXi);
        EXPECT_TRUE(companion.onLiveJosephStep(a18, q18, b18, &xi18, preRec.pre_xi_decay));
      }
      model.filter.restartLinearSteps();
      model.filter.restartUpdateTransition();

      std::vector<std::size_t> hitIdx;
      std::vector<double> hitShare;
      for (std::size_t a = 0; a < anchorSlots.size(); ++a) {
        const double dist = (posW - anchorPos[a]).norm();
        if ((a == 0 && dist < 12.0) || (a > 0 && dist < 7.0)) {
          hitIdx.push_back(a);
          hitShare.push_back(std::exp(-0.25 * dist));
        }
      }
      if (hitIdx.empty()) {
        hitIdx.push_back(anchorSlots.size() - 1);
        hitShare.push_back(1.0);
      }
      double sumSh = 0.0;
      for (double v : hitShare) {
        sumSh += v;
      }
      for (double & v : hitShare) {
        v /= sumSh;
      }

      model.equations = lio_slam_core::SaturatedLidarNormalEquations<6>{};
      model.equations.G = gEq;
      model.equations.b.setZero();
      model.prior.prepareAnchorBlocks(23, static_cast<Eigen::Index>(6 * hitIdx.size()));
      model.prior.gamma.resize(hitIdx.size());
      model.prior.liveAnchor.setZero();
      model.prior.anchor.setZero();
      model.prior.anchorTheta.resize(static_cast<Eigen::Index>(6 * hitIdx.size()), 13);
      model.prior.anchorTheta.setZero();

      const auto & stor = companion.storage();
      for (std::size_t r = 0; r < hitIdx.size(); ++r) {
        const std::uint16_t slot = anchorSlots[hitIdx[r]];
        model.equations.hit_slots.push_back(slot);
        model.equations.slot_G.push_back(hitShare[r] * gEq);
        fe::Matrix6d gammaR = fe::Matrix6d::Identity();
        gammaR.block<3, 3>(0, 3) = -makeSkew3(posW - anchorPos[hitIdx[r]]);
        gammaR.block<3, 3>(3, 3) = rotWb.transpose();
        model.prior.gamma[r] = gammaR;
        const auto colOff = fe::SkfPackedUpperStorage::poseOffset(slot);
        for (std::size_t k = 0; k < fast_lio::kExportLiveFromFilter.size(); ++k) {
          model.prior.liveAnchor.block<1, 6>(fast_lio::kExportLiveFromFilter[k], static_cast<Eigen::Index>(6 * r)) =
            stor.pLb().block<1, 6>(static_cast<Eigen::Index>(k), colOff);
        }
        model.prior.anchorTheta.middleRows<6>(static_cast<Eigen::Index>(6 * r)) = stor.jB().middleRows<6>(colOff);
        for (std::size_t c = 0; c < hitIdx.size(); ++c) {
          model.prior.anchor.block<6, 6>(static_cast<Eigen::Index>(6 * r), static_cast<Eigen::Index>(6 * c)) =
            stor.getBbBlock(slot, anchorSlots[hitIdx[c]]);
        }
      }

      model.prior.liveTheta = model.filter.calibrationHistory() != nullptr
                                ? Filter::CalibrationHistory(*model.filter.calibrationHistory())
                                : Filter::CalibrationHistory(Filter::CalibrationHistory::Zero());
      model.prior.poseTheta.setZero(6, 13);
      if (hasLedger) {
        model.prior.poseTheta.leftCols<7>() = fast_lio::calibrationAsPoseError(rotWb, lidarRil, lidarTil, velW, omegaB);
        model.prior.thetaCov = gaugeSeparated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(13, 13))
                                              : Eigen::MatrixXd(model.filter.thetaCovariance());
        if (gaugeSeparated) {
          loadGaugeNuisance(model.filter.get_x(), model.prior);
        }
      } else {
        model.prior.thetaCov.resize(0, 0);
      }
      model.scan = lio_slam_core::LidarDeskewUpdate{};
      model.scan.has_shared = false;
      model.prior.deskew = &model.scan;
      model.close();

      const auto & lu = model.filter.clusteredPoseUpdate();
      fe::LidarUpdateWitness wit;
      wit.aTop18 = fast_lio::exportLiveBlock(lu.aTop18);
      wit.aTop18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
      wit.hitSlots = model.equations.hit_slots;
      wit.wTop18 = Eigen::MatrixXd::Zero(fe::kLiveUpdateDim, static_cast<Eigen::Index>(6 * hitIdx.size()));
      for (std::size_t k = 0; k < fast_lio::kExportLiveFromFilter.size(); ++k) {
        wit.wTop18.row(static_cast<Eigen::Index>(k)) =
          lu.wTop18.block(fast_lio::kExportLiveFromFilter[k], 0, 1, static_cast<Eigen::Index>(6 * hitIdx.size()));
      }
      wit.cThetaTop18 = hasLedger ? Eigen::MatrixXd(fast_lio::exportLiveTheta(lu.resetGain * model.prior.poseTheta))
                                  : Eigen::MatrixXd(Eigen::MatrixXd::Zero(fe::kLiveUpdateDim, 13));
      wit.qKTop18 = fast_lio::exportLiveBlock(lu.qKTop18);
      EXPECT_TRUE(companion.onLidarClusterUpdate(wit));

      if (checkOracle) {
        Eigen::MatrixXd newEL = lu.aTop18 * E.topLeftCorner(23, nextCol);
        for (std::size_t r = 0; r < hitIdx.size(); ++r) {
          const int ancRow = 23 + 6 * static_cast<int>(hitIdx[r]);
          newEL.noalias() -= lu.wTop18.middleCols<6>(static_cast<Eigen::Index>(6 * r)) * E.block(ancRow, 0, 6, nextCol);
        }
        if (hasLedger) {
          newEL.leftCols<13>().noalias() -= (lu.resetGain * model.prior.poseTheta) * thetaRoot;
        }
        E.topLeftCorner(23, nextCol) = newEL;
        E.block<23, 6>(0, nextCol) = -lu.gain;
        nextCol += 6;
      }
      checkOracleNow(res);

      // Wheel update_split<3> with active 6D rigid lever+mount columns 7..12.
      Eigen::Matrix<double, 3, 23> hW = Eigen::Matrix<double, 3, 23>::Zero();
      hW.block<3, 3>(0, 3) = makeSkew3(rotWb.transpose() * velW);
      hW.block<3, 3>(0, 12) = rotWb.transpose();
      hW.block<3, 3>(0, 15) = -makeSkew3(wheelLever);
      Eigen::Matrix<double, 3, 9> sW = Eigen::Matrix<double, 3, 9>::Zero();
      sW.leftCols<3>() = 0.04 * makeSkew3(omegaB);
      sW.middleCols<3>(3) = -0.005 * makeSkew3(rotWb.transpose() * velW);
      const Eigen::Matrix3d ownW =
        parked ? Eigen::Matrix3d(4.0e-4 * Eigen::Matrix3d::Identity())
               : Eigen::Matrix3d(Eigen::Vector3d(0.075 * 0.075, 0.15 * 0.15, 0.12 * 0.12).asDiagonal());
      Filter::LinearUpdateStep<3> wStep;
      EXPECT_TRUE(model.filter.update_split<3>(
        3, hW, Eigen::Vector3d::Zero(), ownW, Cov::Zero(), wStep, nullptr, &sW, nullptr, (s + 1) * kScanDt));
      if (checkOracle) {
        E.topLeftCorner(23, nextCol) = (wStep.transition * E.topLeftCorner(23, nextCol)).eval();
        E.block<23, 6>(0, 7).noalias() -= wStep.gain * sW.leftCols<6>();
        E.block<23, 3>(0, nextCol) = -wStep.gain * lowerChol3(ownW);
        nextCol += 3;
      }
      checkOracleNow(res);

      // Walking 2-row gravity update at end of turn (s == 29) and end of walk (s == 44).
      if (s == 29 || s == 44) {
        Eigen::Matrix<double, 2, 23> hG = Eigen::Matrix<double, 2, 23>::Zero();
        Eigen::Matrix<double, 3, 2> basis2 = Eigen::Matrix<double, 3, 2>::Zero();
        basis2(0, 0) = 1.0;
        basis2(1, 1) = 1.0;
        hG.block<2, 3>(0, 3) = basis2.transpose() * makeSkew3(Eigen::Vector3d::UnitZ());
        hG.block<2, 3>(0, 18) = (1.0 / kRefGravityMps2) * basis2.transpose();
        Eigen::Matrix<double, 3, 2> gTan = Eigen::Matrix<double, 3, 2>::Zero();
        S2 gCur = model.filter.get_x().grav;
        gCur.S2_Mx(gTan, zeroS2);
        hG.block<2, 2>(0, 21) = -(1.0 / kRefGravityMps2) * (basis2.transpose() * rotWb.transpose() * gTan);
        const Eigen::Matrix2d ownG = 2.5e-5 * Eigen::Matrix2d::Identity();
        Filter::LinearUpdateStep<2> gStep;
        EXPECT_TRUE(model.filter.update_split<2>(
          2, hG, Eigen::Vector2d::Zero(), ownG, Cov::Zero(), gStep, nullptr, nullptr, nullptr, (s + 1) * kScanDt));
        if (checkOracle) {
          E.topLeftCorner(23, nextCol) = (gStep.transition * E.topLeftCorner(23, nextCol)).eval();
          E.block<23, 2>(0, nextCol) = -gStep.gain * std::sqrt(2.5e-5);
          nextCol += 2;
        }
        checkOracleNow(res);
      }

      // Sync post-LiDAR linear steps (wheel + gravity_walk) into FixedMapSkfCompanion and clone spatial keyframes.
      Cov postA, postQ;
      Filter::CalibrationHistory postB;
      Filter::XiCross postXi;
      const auto postRec = model.filter.takeLinearSteps(postA, postQ, postB, &postXi);
      EXPECT_TRUE(postRec.exact);
      if (postRec.stepped) {
        fe::LiveStateMatrix a18 = fast_lio::exportLiveBlock(postA);
        a18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
        const fe::LiveStateMatrix q18 = fast_lio::exportLiveBlock(postQ);
        const fe::LiveThetaMatrix b18 = fast_lio::exportLiveTheta(postB);
        const fe::LiveXiMatrix xi18 = fast_lio::exportLiveXi(postXi);
        EXPECT_TRUE(companion.onLiveJosephStep(a18, q18, b18, &xi18, postRec.post_xi_decay));
      }

      res.maxCompPGap =
        std::max(res.maxCompPGap,
                 (companion.storage().pLl() - fast_lio::exportLiveBlock(model.filter.get_P())).cwiseAbs().maxCoeff());
      if (model.filter.calibrationHistory() != nullptr) {
        res.maxCompJGap =
          std::max(res.maxCompJGap,
                   (companion.storage().jL() - fast_lio::exportLiveTheta(*model.filter.calibrationHistory()))
                     .cwiseAbs()
                     .maxCoeff());
      }

      if ((posW - lastKfPos).norm() >= 3.0 || std::abs(psi - lastKfPsi) >= 25.0 * M_PI / 180.0) {
        const fe::Row6xLiveMatrix fKf = fast_lio::exportPoseJacobian(Eigen::Quaterniond(rotWb));
        Eigen::MatrixXd lWrite = Eigen::MatrixXd::Zero(6, 13);
        if (hasLedger) {
          const auto pTh = fast_lio::calibrationAsPoseError(rotWb, lidarRil, lidarTil, velW, omegaB);
          lWrite.leftCols(6) = fKf.leftCols<6>() * pTh.leftCols<6>();
          lWrite.col(6) << velW, rotWb * omegaB;
        }
        const Eigen::MatrixXd fKfCol = fKf;
        fe::MapWriteWitness kfWrite;
        kfWrite.writeKey = {nextWriteId++, 1, 1};
        kfWrite.scanTimeSec = (s + 1) * kScanDt;
        kfWrite.positionOdom = posW;
        kfWrite.rotationOdom = Eigen::Quaterniond(rotWb);
        kfWrite.fWriteClone = fKfCol;
        kfWrite.lWriteTheta = lWrite;
        const fe::MapWriteResult kfMw = companion.onMapWriteCommitted(kfWrite);
        EXPECT_EQ(kfMw.decision.action, fe::AnchorAction::kCreateNewAnchor);
        const int newIdx = static_cast<int>(anchorSlots.size());
        anchorSlots.push_back(static_cast<std::uint16_t>(kfMw.decision.anchorSlot));
        anchorPos.push_back(posW);
        lastKfPos = posW;
        lastKfPsi = psi;
        if (checkOracle) {
          const int ancRow = 23 + 6 * newIdx;
          for (int c = 0; c < nextCol; ++c) {
            Eigen::Matrix<double, 18, 1> col18 = Eigen::Matrix<double, 18, 1>::Zero();
            for (int r = 0; r < 17; ++r) {
              col18(r) = E(fast_lio::kExportLiveFromFilter[static_cast<std::size_t>(r)], c);
            }
            E.block<6, 1>(ancRow, c) = fKf * col18;
          }
          if (hasLedger) {
            E.block<6, 13>(ancRow, 0) += lWrite * thetaRoot;
          }
        }
      }

      if (s == 29) {
        const Eigen::Matrix3d pRotOdom = rotWb * model.filter.get_P().block<3, 3>(3, 3) * rotWb.transpose();
        res.turnProtRp = 0.5 * (pRotOdom(0, 0) + pRotOdom(1, 1));
        if (model.filter.calibrationHistory() != nullptr) {
          res.wheelRigidNorm = model.filter.calibrationHistory()->rightCols<6>().norm();
          if (checkOracle) {
            EXPECT_LT((model.filter.calibrationHistory()->rightCols<6>() - E.block<23, 6>(0, 7)).cwiseAbs().maxCoeff(),
                      1e-13);
          }
        }
      }
      if (s == 44) {
        res.walkVxx = model.filter.get_P()(12, 12);
        res.walkPosTotal = model.filter.totalCovariance().block<3, 3>(0, 0).trace();
      }
    }
    return res;
  };

  const ArmResult gaugeSeparated = runArm(true, true, true);
  const ArmResult fullActive = runArm(true, false, false);
  const ArmResult calFree = runArm(false, false, false);

  EXPECT_GE(gaugeSeparated.worstLoewnerEig, -1e-13);
  EXPECT_LT(gaugeSeparated.maxCompPGap, 1e-14);
  EXPECT_LT(gaugeSeparated.maxCompJGap, 1e-13);
  EXPECT_GT(gaugeSeparated.wheelRigidNorm, 1e-4);

  // Tilt takes the Schmidt rows: through the turn it stays where the full-ledger gain leaves it, about twice the
  // ledger-free filter's, instead of shrinking as if the extrinsic's tilt error were observed.
  EXPECT_GT(fullActive.turnProtRp / calFree.turnProtRp, 1.45);
  EXPECT_GT(gaugeSeparated.turnProtRp / calFree.turnProtRp, 1.45);
  EXPECT_NEAR(gaugeSeparated.turnProtRp / fullActive.turnProtRp, 1.0, 0.05);
  // Position follows the map on the gauge rows, so the full-ledger gain's position discount, which ends this walk's
  // lateral velocity at about 2.2 times the ledger-free one, no longer reaches the velocity; its own Schmidt rows
  // keep it above the ledger-free filter's.
  EXPECT_GT(fullActive.walkVxx / calFree.walkVxx, 2.0);
  EXPECT_LT(gaugeSeparated.walkVxx, 0.75 * fullActive.walkVxx);
  EXPECT_GT(gaugeSeparated.walkVxx, calFree.walkVxx);
  // The gauge position rows leave the ledger's share in J: the total position covariance exceeds the one the
  // Schmidt-optimal rows reach.
  EXPECT_GT(gaugeSeparated.walkPosTotal, fullActive.walkPosTotal);
}

namespace
{
// Single-update scenes for the gauge-separated ledger gain (Theorem 5.2): a LiDAR frame, on its own or registered
// against one keyframe, and a stationary gravity closure, each run under the three gains it can take.
namespace gauge
{
using Gain6 = Eigen::Matrix<double, 23, 6>;
using PoseTheta = Eigen::Matrix<double, 6, 13>;
using Theta = Eigen::Matrix<double, 13, 1>;

const Eigen::Matrix3d kLidarRotationImu = Eigen::AngleAxisd(0.0155, Eigen::Vector3d::UnitY()).toRotationMatrix();
const Eigen::Vector3d kLidarPositionImu(-0.2538, 0.0, -0.1793);
const double kExtrinsicAngleSigma = 0.2 * M_PI / 180.0;
constexpr int kExtrinsicRollCol = 3;

enum class LedgerGain
{
  kPassive,         // the measurement passes the ledger zeroed and the filter lends none: K_p on every row
  kSchmidt,         // the measurement passes the whole ledger: K* on every row
  kGaugeSeparated,  // the measurement passes the ledger zeroed, the tilt-only sensitivities beside it, and the
                    // filter lends its own: K_GS
};

Filter::LidarThetaCovariance lidarLedger()
{
  Filter::LidarThetaCovariance ledger = Filter::LidarThetaCovariance::Zero();
  ledger.diagonal().head<3>().setConstant(0.01 * 0.01);
  ledger.diagonal().segment<3>(3).setConstant(kExtrinsicAngleSigma * kExtrinsicAngleSigma);
  ledger(6, 6) = 0.001 * 0.001;
  return ledger;
}

// Position at 1 cm, the attitude at 2 mrad and the frame's information of a scan at 1 cm and 1.8 mrad: H K stays
// near one half, below the contraction guard.
Cov diagonalPrior(double attitudeVariance)
{
  Cov p = Cov::Zero();
  p.diagonal().head<3>().setConstant(1e-4);
  p.diagonal().segment<3>(3).setConstant(attitudeVariance);
  p.diagonal().segment<6>(6).setConstant(1e-5);
  p.diagonal().segment<3>(12).setConstant(1e-4);
  return p;
}

Eigen::Matrix<double, 6, 6> lidarInformation(double attitudeInformation)
{
  Eigen::Matrix<double, 6, 6> g = Eigen::Matrix<double, 6, 6>::Zero();
  g.diagonal().head<3>().setConstant(1e4);
  g.diagonal().tail<3>().setConstant(attitudeInformation);
  return g;
}

template<int Rows, int Cols>
Eigen::Matrix<double, Rows, Cols> gaussian(std::mt19937 & rng)
{
  std::normal_distribution<double> unit(0.0, 1.0);
  Eigen::Matrix<double, Rows, Cols> m;
  for (int c = 0; c < Cols; ++c) {
    for (int r = 0; r < Rows; ++r) {
      m(r, c) = unit(rng);
    }
  }
  return m;
}

// A covariance with every pair correlated and the given standard deviations.
template<int Dim>
Eigen::Matrix<double, Dim, Dim> correlatedCovariance(std::mt19937 & rng, const Eigen::Matrix<double, Dim, 1> & sigma)
{
  const Eigen::Matrix<double, Dim, Dim> l = gaussian<Dim, Dim>(rng);
  Eigen::Matrix<double, Dim, Dim> c = l * l.transpose() + Dim * Eigen::Matrix<double, Dim, Dim>::Identity();
  const Eigen::Matrix<double, Dim, 1> scale = c.diagonal().cwiseSqrt().cwiseInverse().cwiseProduct(sigma);
  c = scale.asDiagonal() * c * scale.asDiagonal();
  return 0.5 * (c + c.transpose());
}

Eigen::Matrix<double, 23, 1> priorSigmas()
{
  Eigen::Matrix<double, 23, 1> s;
  s << 1e-2, 1e-2, 1e-2, 2e-3, 2e-3, 2e-3, 3e-3, 3e-3, 3e-3, 3e-3, 3e-3, 3e-3, 1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4, 6e-3,
    6e-3, 6e-3, 1e-3, 1e-3;
  return s;
}

struct LidarScene
{
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Cov P = Cov::Zero();
  Filter::CalibrationHistory J = Filter::CalibrationHistory::Zero();
  Filter::LidarThetaCovariance ledger = lidarLedger();
  Eigen::Matrix<double, 6, 6> G = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
  PoseTheta poseTheta = PoseTheta::Zero();
  // One keyframe when set: gamma carries its pose error to the frame's, keyframeTheta is its own ledger sensitivity.
  bool keyframe = false;
  Eigen::Matrix<double, 6, 6> gamma = Eigen::Matrix<double, 6, 6>::Identity();
  Eigen::Matrix<double, 6, 6> keyframeCov = Eigen::Matrix<double, 6, 6>::Zero();
  PoseTheta keyframeTheta = PoseTheta::Zero();
};

// Keyframes a frame hits in place of LidarScene's one: gamma carries each one's pose error to the frame's, slotG is
// the information of the rows each one wrote (together the frame's G), liveAnchor (23 x 6k) and anchor (6k x 6k) are
// their pose errors' covariance with the live state and among themselves, anchorTheta (6k x 13) their ledger
// sensitivity.
struct HitKeyframes
{
  std::vector<Eigen::Matrix<double, 6, 6>> gamma;
  std::vector<Eigen::Matrix<double, 6, 6>> slotG;
  Eigen::MatrixXd liveAnchor;
  Eigen::MatrixXd anchor;
  Eigen::MatrixXd anchorTheta;
};

// The filter at `rotation` under gravity along -z, carrying the ledger, P and the live sensitivity J.
void prepareFilter(Filter & filter,
                   const Eigen::Matrix3d & rotation,
                   const Filter::LidarThetaCovariance & ledger,
                   const Cov & P,
                   const Filter::CalibrationHistory & J,
                   bool gaugeSeparated)
{
  state_ikfom st = filter.get_x();
  st.pos.setZero();
  st.vel.setZero();
  st.rot = SO3(rotation);
  st.grav = S2(Eigen::Vector3d(0.0, 0.0, -kRefGravityMps2));
  filter.change_x(st);
  filter.resetCalibration();
  filter.setLidarThetaCovariance(ledger);
  filter.setGaugeSeparatedLedgerGain(gaugeSeparated);
  filter.change_P(P);
  if (!J.isZero(0.0)) {
    filter.apply_linear_state_transform(Cov::Identity(), Cov::Zero(), nullptr, nullptr, nullptr, 0.0, &J);
  }
  filter.restartLinearSteps();
  filter.restartUpdateTransition();
}

// The frame as the measurement hands it over: the whole ledger for the Schmidt gain, the ledger zeroed otherwise,
// and for the gauge-separated gain the tilt-only sensitivities at the filter's state.
void loadLidarFrame(TimedLidar & model,
                    const LidarScene & scene,
                    const Filter::CalibrationHistory & liveTheta,
                    LedgerGain gain)
{
  model.filter.setGaugeSeparatedLedgerGain(gain == LedgerGain::kGaugeSeparated);
  model.equations = lio_slam_core::SaturatedLidarNormalEquations<6>{};
  model.equations.G = scene.G;
  model.equations.b = scene.b;
  model.prior.gamma.clear();
  const Eigen::Index cols = scene.keyframe ? 6 : 0;
  model.prior.prepareAnchorBlocks(23, cols);
  model.prior.anchorTheta.setZero(cols, 13);
  if (scene.keyframe) {
    model.equations.hit_slots.push_back(0);
    model.equations.slot_G.push_back(scene.G);
    model.prior.gamma.push_back(scene.gamma);
    model.prior.anchor.topLeftCorner<6, 6>() = scene.keyframeCov;
    model.prior.anchorTheta = scene.keyframeTheta;
  }
  model.prior.liveTheta = liveTheta;
  model.prior.poseTheta = scene.poseTheta;
  model.prior.thetaCov = gain == LedgerGain::kSchmidt ? Eigen::MatrixXd(model.filter.thetaCovariance())
                                                      : Eigen::MatrixXd(Eigen::MatrixXd::Zero(13, 13));
  if (gain == LedgerGain::kGaugeSeparated) {
    loadGaugeNuisance(model.filter.get_x(), model.prior);
  }
  model.scan = lio_slam_core::LidarDeskewUpdate{};
  model.prior.deskew = &model.scan;
}

// The frame of a scene without its own keyframe, registered against `hits`.
void loadLidarFrame(TimedLidar & model, const LidarScene & scene, const HitKeyframes & hits, LedgerGain gain)
{
  loadLidarFrame(model, scene, scene.J, gain);
  const auto cols = static_cast<Eigen::Index>(6 * hits.gamma.size());
  model.prior.prepareAnchorBlocks(23, cols);
  model.prior.liveAnchor.leftCols(cols) = hits.liveAnchor;
  model.prior.anchor.topLeftCorner(cols, cols) = hits.anchor;
  model.prior.anchorTheta = hits.anchorTheta;
  for (std::size_t r = 0; r < hits.gamma.size(); ++r) {
    model.equations.hit_slots.push_back(static_cast<std::uint16_t>(r));
    model.equations.slot_G.push_back(hits.slotG[r]);
    model.prior.gamma.push_back(hits.gamma[r]);
  }
  if (gain == LedgerGain::kGaugeSeparated) {
    loadGaugeNuisance(model.filter.get_x(), model.prior);
  }
}

// One solve at the prepared state, so the three gains share the linearization point and the up direction u.
std::unique_ptr<TimedLidar> runLidarScene(const LidarScene & scene, LedgerGain gain)
{
  auto model = std::make_unique<TimedLidar>(0);
  prepareFilter(model->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
  loadLidarFrame(*model, scene, scene.J, gain);
  model->close();
  return model;
}

std::unique_ptr<TimedLidar> runLidarScene(const LidarScene & scene, const HitKeyframes & hits, LedgerGain gain)
{
  auto model = std::make_unique<TimedLidar>(0);
  prepareFilter(model->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
  loadLidarFrame(*model, scene, hits, gain);
  model->close();
  return model;
}

// The pose directions a frame's registration can report: a shift along x, y and z and a turn about u, the gauge
// (Theorem 5.3), and a tilt about the two axes across u.
Eigen::Matrix<double, 6, 4> shiftAndTurn(const Eigen::Vector3d & u)
{
  Eigen::Matrix<double, 6, 4> d = Eigen::Matrix<double, 6, 4>::Zero();
  d.topLeftCorner<3, 3>().setIdentity();
  d.block<3, 1>(3, 3) = u;
  return d;
}

Eigen::Matrix<double, 6, 2> tiltAcross(const Eigen::Vector3d & u)
{
  Eigen::Matrix<double, 6, 2> d = Eigen::Matrix<double, 6, 2>::Zero();
  d.block<3, 1>(3, 0) = u.unitOrthogonal();
  d.block<3, 1>(3, 1) = u.cross(u.unitOrthogonal());
  return d;
}

// K_GS = Pi_G K_N + Pi_N K*: the extrinsic state rows and the attitude along u from the gauge rows' gain K_N, the rest
// of the attitude and every row from velocity on from K*. Position takes what K_N takes of the shift and the turn about
// u in the frame's own registration M^-1 z, and nothing of its tilt (Theorem 5.3); M = modes has full rank.
Gain6 gaugeSeparatedGain(const Gain6 & gauge,
                         const Gain6 & schmidt,
                         const Eigen::Vector3d & u,
                         const Eigen::Matrix<double, 6, 6> & modes)
{
  Gain6 k = schmidt;
  Eigen::Matrix<double, 6, 6> gaugePart = Eigen::Matrix<double, 6, 6>::Identity();
  gaugePart.bottomRightCorner<3, 3>() = u * u.transpose();
  k.topRows<3>() = gauge.topRows<3>() * modes * gaugePart * modes.inverse();
  k.middleRows<6>(6) = gauge.middleRows<6>(6);
  k.middleRows<3>(3) += u * (u.transpose() * (gauge.middleRows<3>(3) - schmidt.middleRows<3>(3)));
  return k;
}

// The gauge rows' gain K_N and the Schmidt gain K* of a gauge-separated frame, solved as the filter solves them: with
// the filter's ledger lent, first on the tilt-only sensitivities with the pose rows relative to the hit keyframes
// (Theorem 4), then on the whole ones. mapRelative false gives the gauge rows the Schmidt numerator Cov(e_pose, nu).
void solveGaugeAndSchmidtRows(
  const TimedLidar & model, const Cov & P, Gain6 & gaugeRows, Gain6 & schmidtRows, bool mapRelative = true)
{
  lio_slam_core::HitKeyframePrior prior = model.prior;
  prior.thetaCov = model.filter.thetaCovariance();
  lio_slam_core::CollectiveSkfUpdate<6, 23> schmidt;
  lio_slam_core::solveCollectiveGain<6, 23>(P, prior, model.equations, Cov::Identity(), nullptr, schmidt);
  prior.liveTheta = prior.gaugeLiveTheta;
  prior.poseTheta = prior.gaugePoseTheta;
  prior.anchorTheta = prior.gaugeAnchorTheta;
  lio_slam_core::CollectiveSkfUpdate<6, 23> tiltOnly;
  const auto statistic =
    lio_slam_core::reduceCollectiveAnchor<6, 23>(prior, model.equations, Cov::Identity(), tiltOnly);
  lio_slam_core::solveReducedCollectiveGain<6, 23>(
    P, prior, statistic, Cov::Identity(), nullptr, tiltOnly, mapRelative);
  gaugeRows = tiltOnly.gain;
  schmidtRows = schmidt.gain;
}

// The gauge rows' correction c (S_p + D_N Sigma D_N^T)^-1 z in unwhitened form: the rows' own covariance G^-1, the
// frame's prior pose covariance, the keyframe's carried to the frame, and the ledger's tilt across u that the frame
// and the keyframe disagree on, d_N = S (J's pose rows + D - gamma a). The keyframe is uncorrelated with the state, so
// the pose rows' numerator c, Cov(e_pose - gamma e_k, nu) (Theorem 4), carries its covariance too.
Delta gaugeRowsCorrection(const LidarScene & scene, const Filter::ThetaCovariance & sigma, const Eigen::Vector3d & u)
{
  PoseTheta disagreement = scene.J.topRows<6>() + scene.poseTheta;
  Eigen::Matrix<double, 6, 6> innovation = scene.P.topLeftCorner<6, 6>() + scene.G.inverse();
  Eigen::Matrix<double, 23, 6> numerator = scene.P.leftCols<6>();
  if (scene.keyframe) {
    disagreement -= scene.gamma * scene.keyframeTheta;
    const Eigen::Matrix<double, 6, 6> carried = scene.gamma * scene.keyframeCov * scene.gamma.transpose();
    innovation += carried;
    numerator.topRows<6>() += carried;
  }
  const PoseTheta tilt = poseTiltProjection(u) * disagreement;
  innovation += tilt * sigma * tilt.transpose();
  return numerator * innovation.ldlt().solve(scene.G.ldlt().solve(scene.b));
}

// Lemma A after a frame without keyframes and a zero residual, so the reset is the identity: with the update's own
// gain K, the whitened rows H = [modes 0] and their unit noise, the total covariance is
// (I - K H) P (I - K H)^T + K K^T + J+ Sigma J+^T with J+ = (I - K H) J - K modes D.
void expectLedgerIdentity(const TimedLidar & model, const LidarScene & scene)
{
  const Gain6 & k = model.filter.clusteredPoseUpdate().gain;
  const auto statistic = lio_slam_core::whitenLidarStatistic(model.equations);
  Eigen::Matrix<double, 6, 23> h = Eigen::Matrix<double, 6, 23>::Zero();
  h.leftCols<6>() = statistic.modes;
  const Cov a = Cov::Identity() - k * h;
  const Cov p = a * scene.P * a.transpose() + k * k.transpose();
  const Filter::CalibrationHistory j = a * scene.J - k * (statistic.modes * scene.poseTheta);
  const Cov expected = p + j * model.filter.thetaCovariance() * j.transpose();
  EXPECT_LT((model.filter.totalCovariance() - expected).cwiseAbs().maxCoeff(), 1e-10 * expected.cwiseAbs().maxCoeff());
  const Cov & posterior = model.filter.get_P();
  EXPECT_LE((posterior - posterior.transpose()).cwiseAbs().maxCoeff(), 1e-15 * posterior.cwiseAbs().maxCoeff());
  EXPECT_GE(minEigenvalue23(posterior), -1e-12 * posterior.cwiseAbs().maxCoeff());
}

// ||M^256||_inf^(1/256), an upper bound on the spectral radius of M.
double gelfandBound256(const Eigen::Matrix<double, 6, 6> & m)
{
  const double norm = m.cwiseAbs().rowwise().sum().maxCoeff();
  if (!(norm > 0.0)) {
    return 0.0;
  }
  Eigen::Matrix<double, 6, 6> power = m / norm;
  double logBound = std::log(norm);
  double weight = 1.0;
  for (int k = 0; k < 8; ++k) {
    power = (power * power).eval();
    weight *= 0.5;
    const double powerNorm = power.cwiseAbs().rowwise().sum().maxCoeff();
    if (!(powerNorm > 0.0)) {
      return 0.0;
    }
    logBound += weight * std::log(powerNorm);
    power /= powerNorm;
  }
  return std::exp(logBound);
}

double spectralRadius(const Eigen::Matrix<double, 6, 6> & m)
{
  return Eigen::EigenSolver<Eigen::Matrix<double, 6, 6>>(m, false).eigenvalues().cwiseAbs().maxCoeff();
}

// The bound the contraction guard holds the update's gain to, at most 0.95; below it the guard left the gain alone.
double guardedBound(const TimedLidar & model)
{
  const Eigen::Matrix<double, 6, 6> modes = lio_slam_core::whitenLidarStatistic(model.equations).modes;
  return gelfandBound256(modes * model.filter.clusteredPoseUpdate().gain.topRows<6>());
}

// A frame turned 90 degrees from the keyframe it registers against, at the origin with the same extrinsic: the
// extrinsic's attitude error tilts the two apart, (I - R_s^T R_a) R_IL phi, and the frame reads that tilt for the
// extrinsic's roll at one sigma. The attitude's error correlates with the accelerometer bias and the gravity's
// tangent across it.
LidarScene turnScene()
{
  LidarScene scene;
  scene.rotation = Eigen::AngleAxisd(0.5 * M_PI, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  scene.P = diagonalPrior(4e-6);
  const double tiltSigma = 2e-3;
  const double biasSigma = 6e-3;
  const double gravitySigma = 1e-3;
  scene.P.diagonal().segment<3>(15).setConstant(1e-8);
  scene.P.diagonal().segment<3>(18).setConstant(biasSigma * biasSigma);
  scene.P.diagonal().segment<2>(21).setConstant(gravitySigma * gravitySigma);
  scene.P(3, 19) = scene.P(19, 3) = 0.6 * tiltSigma * biasSigma;
  scene.P(4, 18) = scene.P(18, 4) = -0.6 * tiltSigma * biasSigma;
  scene.P(3, 22) = scene.P(22, 3) = 0.3 * tiltSigma * gravitySigma;
  scene.P(4, 21) = scene.P(21, 4) = 0.3 * tiltSigma * gravitySigma;
  scene.G = lidarInformation(3e5);
  const Eigen::Vector3d still = Eigen::Vector3d::Zero();
  scene.poseTheta.leftCols<7>() =
    fast_lio::calibrationAsPoseError(scene.rotation, kLidarRotationImu, kLidarPositionImu, still, still);
  scene.keyframe = true;
  scene.gamma.block<3, 3>(3, 3) = scene.rotation.transpose();
  scene.keyframeCov.diagonal().setConstant(1e-10);
  scene.keyframeTheta.leftCols<7>() =
    fast_lio::calibrationAsPoseError(Eigen::Matrix3d::Identity(), kLidarRotationImu, kLidarPositionImu, still, still);
  Theta theta = Theta::Zero();
  theta(kExtrinsicRollCol) = kExtrinsicAngleSigma;
  scene.b = scene.G * (scene.poseTheta - scene.gamma * scene.keyframeTheta) * theta;
  return scene;
}

constexpr double kLever = 30.0;

// A frame registered against a keyframe written 2.3 m off at the opposite heading, whose sensitivity carries its
// attitude in the odometry frame: the frame reads only the tilt the two disagree on, the extrinsic's roll at one sigma,
// returned as tiltDifference. Its ground rows lie on one side over x in [-10, 10] m, so the information-weighted lever
// is kLever, either over y in [28, 32] m or on the line y = kLever, where a height and a roll of 1 / kLever of it move
// the ground alike. Two walls at the sensor's height hold the horizontal position and the heading.
LidarScene leverScene(bool groundOnOneLine, double & tiltDifference)
{
  constexpr double kRowSigma = 0.03;
  LidarScene scene;
  scene.P = diagonalPrior(1e-9);
  const auto addRow = [&scene](const Eigen::Vector3d & point, const Eigen::Vector3d & normal) {
    Eigen::Matrix<double, 6, 1> h;
    h << normal, point.cross(normal);
    scene.G += h * h.transpose() / (kRowSigma * kRowSigma);
  };
  for (int i = 0; i < 9; ++i) {
    for (int j = 0; j < 9; ++j) {
      const double y = groundOnOneLine ? kLever : kLever - 2.0 + 0.5 * j;
      addRow(Eigen::Vector3d(-10.0 + 2.5 * i, y, 0.0), Eigen::Vector3d::UnitZ());
    }
  }
  for (int k = 0; k < 6; ++k) {
    addRow(Eigen::Vector3d(15.0, -5.0 + 2.0 * k, 0.0), Eigen::Vector3d::UnitX());
    addRow(Eigen::Vector3d(-5.0 + 2.0 * k, -15.0, 0.0), Eigen::Vector3d::UnitY());
  }
  const Eigen::Vector3d still = Eigen::Vector3d::Zero();
  scene.poseTheta.leftCols<7>() =
    fast_lio::calibrationAsPoseError(Eigen::Matrix3d::Identity(), kLidarRotationImu, kLidarPositionImu, still, still);
  const Eigen::Matrix3d turned = Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  scene.keyframe = true;
  scene.gamma.block<3, 3>(0, 3) = -makeSkew3(Eigen::Vector3d(2.0, -1.0, 0.3));
  scene.keyframeCov.diagonal().setConstant(1e-10);
  scene.keyframeTheta.leftCols<7>() =
    fast_lio::calibrationAsPoseError(turned, kLidarRotationImu, kLidarPositionImu, still, still);
  scene.keyframeTheta.bottomRows<3>() = (turned * scene.keyframeTheta.bottomRows<3>()).eval();
  const PoseTheta tilt =
    poseTiltProjection(Eigen::Vector3d::UnitZ()) * (scene.poseTheta - scene.gamma * scene.keyframeTheta);
  Theta theta = Theta::Zero();
  theta(kExtrinsicRollCol) = kExtrinsicAngleSigma;
  scene.b = scene.G * tilt * theta;
  tiltDifference = (tilt * theta)(3);
  return scene;
}

constexpr double kPivotDistance = 90.0;
constexpr double kFarWallReach = 30.0;

// Two keyframe generations: an old keyframe 4 m behind the robot and a new one the robot has just cloned. Between them
// the recent path turned as a whole by 2 mrad about a pivot kPivotDistance to the left, which at the robot is the
// pose direction m = (u x (p - c), u) = (kPivotDistance, 0, 0, 0, 0, 1): the robot and the new keyframe carry it, the
// old keyframe does not, and the old generation's own error is 1 mm and 0.1 mrad. The frame registers the ground and
// a wall across the track 10 m ahead against the new keyframe's map and a far wall along the track, 6 m to the left
// from 20 to kFarWallReach m ahead, against both: its sections alternate between the two. Frame and keyframes read
// the ledger alike, so the Schmidt gain is the passive one and the gauge rows take Theorem 4's numerator alone. The
// frame reads the robot `offset` across the track.
LidarScene twoGenerationScene(double offset, HitKeyframes & hits)
{
  constexpr double kRowSigma = 0.05;
  constexpr double kTurnSigma = 2e-3;
  constexpr std::size_t kOld = 0;
  constexpr std::size_t kNew = 1;
  LidarScene scene;
  Eigen::Matrix<double, 6, 1> turn;
  turn << kPivotDistance, 0.0, 0.0, 0.0, 0.0, 1.0;
  Eigen::Matrix<double, 6, 6> generation = Eigen::Matrix<double, 6, 6>::Zero();
  generation.diagonal() << 1e-6, 1e-6, 1e-6, 1e-8, 1e-8, 1e-8;
  const Eigen::Matrix<double, 6, 6> fresh = generation + kTurnSigma * kTurnSigma * turn * turn.transpose();
  scene.P.topLeftCorner<6, 6>() = fresh;
  scene.P.diagonal().segment<6>(6).setConstant(1e-5);
  scene.P.diagonal().segment<3>(12).setConstant(1e-4);
  scene.P.diagonal().tail<8>().setConstant(1e-6);

  Eigen::Matrix<double, 6, 6> behind = Eigen::Matrix<double, 6, 6>::Identity();
  behind.block<3, 3>(0, 3) = -makeSkew3(Eigen::Vector3d(4.0, 0.0, 0.0));
  const Eigen::Matrix<double, 6, 6> behindInverse = behind.inverse();
  hits.gamma = {behind, Eigen::Matrix<double, 6, 6>::Identity()};
  hits.liveAnchor = Eigen::MatrixXd::Zero(23, 12);
  hits.liveAnchor.block<6, 6>(0, 0) = generation * behindInverse.transpose();
  hits.liveAnchor.block<6, 6>(0, 6) = fresh;
  hits.anchor = Eigen::MatrixXd::Zero(12, 12);
  hits.anchor.block<6, 6>(0, 0) = behindInverse * generation * behindInverse.transpose();
  hits.anchor.block<6, 6>(0, 6) = behindInverse * generation;
  hits.anchor.block<6, 6>(6, 0) = hits.anchor.block<6, 6>(0, 6).transpose();
  hits.anchor.block<6, 6>(6, 6) = fresh;

  hits.slotG.assign(2, Eigen::Matrix<double, 6, 6>::Zero());
  const auto addRow = [&hits](std::size_t owner, const Eigen::Vector3d & point, const Eigen::Vector3d & normal) {
    Eigen::Matrix<double, 6, 1> h;
    h << normal, point.cross(normal);
    hits.slotG[owner] += h * h.transpose() / (kRowSigma * kRowSigma);
  };
  for (int i = 0; i < 6; ++i) {
    for (const double z : {0.5, 1.5}) {
      addRow(i % 2 == 0 ? kOld : kNew, Eigen::Vector3d(20.0 + 2.0 * i, 6.0, z), -Eigen::Vector3d::UnitY());
    }
  }
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      addRow(kNew, Eigen::Vector3d(-6.0 + 4.0 * i, -4.0 + 8.0 / 3.0 * j, -0.5), Eigen::Vector3d::UnitZ());
    }
  }
  for (int j = 0; j < 6; ++j) {
    for (const double z : {0.0, 1.0}) {
      addRow(kNew, Eigen::Vector3d(10.0, -8.0 + 3.2 * j, z), -Eigen::Vector3d::UnitX());
    }
  }
  scene.G = hits.slotG[kOld] + hits.slotG[kNew];
  Eigen::Matrix<double, 6, 1> across = Eigen::Matrix<double, 6, 1>::Zero();
  across(1) = offset;
  scene.b = scene.G * across;

  const Eigen::Vector3d still = Eigen::Vector3d::Zero();
  scene.poseTheta.leftCols<7>() =
    fast_lio::calibrationAsPoseError(Eigen::Matrix3d::Identity(), kLidarRotationImu, kLidarPositionImu, still, still);
  hits.anchorTheta = Eigen::MatrixXd::Zero(12, 13);
  hits.anchorTheta.topRows<6>() = behindInverse * scene.poseTheta;
  hits.anchorTheta.bottomRows<6>() = scene.poseTheta;
  return scene;
}

// The stationary closure's two rows at `rotation`: the specific force's direction, a = R^T g_up, read in a basis
// across it, through the attitude, the accelerometer bias and the gravity's own tangent.
Eigen::Matrix<double, 2, 23> gravityClosureRows(const Eigen::Matrix3d & rotation)
{
  const Eigen::Vector3d up = rotation.transpose() * Eigen::Vector3d::UnitZ();
  Eigen::Matrix<double, 3, 2> across;
  across.col(0) = up.unitOrthogonal();
  across.col(1) = up.cross(across.col(0));
  Eigen::Matrix<double, 3, 2> tangent = Eigen::Matrix<double, 3, 2>::Zero();
  S2 gravity(Eigen::Vector3d(0.0, 0.0, -kRefGravityMps2));
  const Eigen::Vector2d noStep = Eigen::Vector2d::Zero();
  gravity.S2_Mx(tangent, noStep);
  Eigen::Matrix<double, 2, 23> h = Eigen::Matrix<double, 2, 23>::Zero();
  h.middleCols<3>(3) = across.transpose() * makeSkew3(up);
  h.middleCols<3>(18) = (1.0 / kRefGravityMps2) * across.transpose();
  h.middleCols<2>(21) = -(1.0 / kRefGravityMps2) * (across.transpose() * rotation.transpose() * tangent);
  return h;
}
}  // namespace gauge
}  // namespace

// Lemma C(i): where the state already agrees with the frame about the ledger, Delta = H J + D = 0, the Schmidt gain
// is the passive one, so the gauge-separated gain leaves every row of it, and the whole update, as it was.
TEST(GaugeSeparatedLedgerGain, ManifoldFixedPointKeepsThePassiveGain)
{
  gauge::LidarScene scene;
  scene.rotation = Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.2, -0.3, 0.93).normalized()).toRotationMatrix();
  scene.P = gauge::diagonalPrior(4e-6);
  scene.G = gauge::lidarInformation(3e5);
  scene.b << 30.0, -20.0, 10.0, 200.0, -150.0, 80.0;
  scene.poseTheta.leftCols<7>() = fast_lio::calibrationAsPoseError(scene.rotation,
                                                                   gauge::kLidarRotationImu,
                                                                   gauge::kLidarPositionImu,
                                                                   Eigen::Vector3d(0.4, -0.1, 0.0),
                                                                   Eigen::Vector3d(0.0, 0.0, 0.3));
  scene.J.topRows<6>() = -scene.poseTheta;
  scene.J.middleRows<3>(12).leftCols<7>().setConstant(0.05);
  scene.J.middleRows<3>(18).rightCols<6>().setConstant(0.01);

  const auto passive = gauge::runLidarScene(scene, gauge::LedgerGain::kPassive);
  const auto schmidt = gauge::runLidarScene(scene, gauge::LedgerGain::kSchmidt);
  const auto separated = gauge::runLidarScene(scene, gauge::LedgerGain::kGaugeSeparated);
  ASSERT_TRUE(separated->prior.thetaCov.isZero(0.0));

  const gauge::Gain6 & kp = passive->filter.clusteredPoseUpdate().gain;
  const double gainScale = kp.cwiseAbs().maxCoeff();
  ASSERT_GT(gainScale, 1e-3);
  EXPECT_LT((schmidt->filter.clusteredPoseUpdate().gain - kp).cwiseAbs().maxCoeff(), 1e-12 * gainScale);
  EXPECT_LT((separated->filter.clusteredPoseUpdate().gain - kp).cwiseAbs().maxCoeff(), 1e-12 * gainScale);

  const Cov & pp = passive->filter.get_P();
  EXPECT_LT((separated->filter.get_P() - pp).cwiseAbs().maxCoeff(), 1e-12 * pp.cwiseAbs().maxCoeff());
  const Filter::CalibrationHistory & jp = *passive->filter.calibrationHistory();
  EXPECT_LT((*separated->filter.calibrationHistory() - jp).cwiseAbs().maxCoeff(), 1e-12 * jp.cwiseAbs().maxCoeff());
  const state_ikfom & xp = passive->filter.get_x();
  const state_ikfom & xs = separated->filter.get_x();
  EXPECT_LT((xs.pos - xp.pos).norm(), 1e-15);
  EXPECT_LT((xs.rot.toRotationMatrix() - xp.rot.toRotationMatrix()).norm(), 1e-15);
  EXPECT_LT((xs.ba - xp.ba).norm(), 1e-15);
}

// Theorem 5.2: where the frame and the keyframe tilt the map alike, D_N = 0, the gauge rows' gain is the passive
// one however far apart the ledger puts their positions and headings, its pose rows taken relative to the keyframe
// (Theorem 4). The extrinsic rows and the turn about gravity take it, position takes what it takes of a shift or a
// turn about gravity, without the discount the Schmidt rows would give it, and every other row is the Schmidt one.
// Theorem 5.3: a frame registered as tilted across its up, which the passive rows take partly for a displacement,
// moves position not at all.
TEST(GaugeSeparatedLedgerGain, SameTiltPlacementKeepsThePassiveGaugeRows)
{
  std::mt19937 rng(20261211U);
  gauge::LidarScene scene;
  scene.rotation = expSO3(Eigen::Vector3d(0.1, -0.05, 0.6));
  Eigen::Matrix<double, 23, 1> sigmas = gauge::priorSigmas();
  sigmas.head<3>().setConstant(5e-3);
  scene.P = gauge::correlatedCovariance<23>(rng, sigmas);
  // A wide ledger: 5 cm and 0.5 degrees.
  const double wideTranslation = 0.05;
  const double wideAngle = 0.5 * M_PI / 180.0;
  scene.ledger.diagonal().head<3>().setConstant(wideTranslation * wideTranslation);
  scene.ledger.diagonal().segment<3>(3).setConstant(wideAngle * wideAngle);
  scene.G = gauge::lidarInformation(3e5);
  scene.poseTheta.leftCols<7>() = fast_lio::calibrationAsPoseError(scene.rotation,
                                                                   gauge::kLidarRotationImu,
                                                                   gauge::kLidarPositionImu,
                                                                   Eigen::Vector3d(0.4, -0.1, 0.0),
                                                                   Eigen::Vector3d(0.0, 0.0, 0.3));
  // Only velocity, the biases and gravity carry a live sensitivity.
  scene.J.bottomRows<11>().leftCols<7>() = 0.3 * gauge::gaussian<11, 7>(rng);
  // The keyframe 3.6 m away agrees with the frame's attitude rows across the frame's up and differs along it; its
  // position rows differ by twice the frame's sensitivity to the extrinsic translation and more.
  const Eigen::Vector3d u = scene.rotation.transpose() * Eigen::Vector3d::UnitZ();
  scene.keyframe = true;
  scene.gamma.block<3, 3>(0, 3) = -makeSkew3(Eigen::Vector3d(3.0, -2.0, 0.5));
  scene.gamma.block<3, 3>(3, 3) = scene.rotation.transpose();
  scene.keyframeCov.diagonal().setConstant(1e-10);
  Eigen::Matrix<double, 1, 13> heading = Eigen::Matrix<double, 1, 13>::Zero();
  heading.leftCols<7>() = gauge::gaussian<1, 7>(rng);
  Eigen::Matrix<double, 3, 13> offset = Eigen::Matrix<double, 3, 13>::Zero();
  offset.leftCols<3>() = 2.0 * Eigen::Matrix3d::Identity();
  offset.middleCols<4>(3) = 0.2 * gauge::gaussian<3, 4>(rng);
  scene.keyframeTheta.bottomRows<3>() = scene.rotation * (scene.poseTheta.bottomRows<3>() + u * heading);
  scene.keyframeTheta.topRows<3>() =
    scene.poseTheta.topRows<3>() - scene.gamma.block<3, 3>(0, 3) * scene.keyframeTheta.bottomRows<3>() + offset;
  const gauge::PoseTheta disagreement = scene.poseTheta - scene.gamma * scene.keyframeTheta;
  ASSERT_LT((poseTiltProjection(u) * disagreement).cwiseAbs().maxCoeff(), 1e-12);
  gauge::Theta theta = gauge::Theta::Zero();
  theta(0) = wideTranslation;
  scene.b = scene.G * disagreement * theta;

  const auto passive = gauge::runLidarScene(scene, gauge::LedgerGain::kPassive);
  const auto schmidt = gauge::runLidarScene(scene, gauge::LedgerGain::kSchmidt);
  const auto separated = gauge::runLidarScene(scene, gauge::LedgerGain::kGaugeSeparated);
  ASSERT_LT(gauge::guardedBound(*passive), 0.9);
  ASSERT_LT(gauge::guardedBound(*schmidt), 0.9);
  ASSERT_LT(gauge::guardedBound(*separated), 0.9);
  const gauge::Gain6 & kp = passive->filter.clusteredPoseUpdate().gain;
  const gauge::Gain6 & ks = schmidt->filter.clusteredPoseUpdate().gain;
  const gauge::Gain6 & kg = separated->filter.clusteredPoseUpdate().gain;
  const double passiveScale = kp.cwiseAbs().maxCoeff();
  const double schmidtScale = ks.cwiseAbs().maxCoeff();
  // The keyframe is uncorrelated with the state, so the pose rows relative to it carry its covariance as well.
  lio_slam_core::CollectiveSkfUpdate<6, 23> relative;
  const auto passiveStatistic =
    lio_slam_core::reduceCollectiveAnchor<6, 23>(passive->prior, passive->equations, Cov::Identity(), relative);
  lio_slam_core::solveReducedCollectiveGain<6, 23>(
    scene.P, passive->prior, passiveStatistic, Cov::Identity(), nullptr, relative, true);
  const gauge::Gain6 & kr = relative.gain;
  ASSERT_GT((kr.topRows<6>() - kp.topRows<6>()).cwiseAbs().maxCoeff(), 1e-8 * passiveScale);
  const Eigen::Matrix<double, 6, 6> modes = lio_slam_core::whitenLidarStatistic(separated->equations).modes;
  const Eigen::Matrix<double, 3, 4> passiveTakes = kr.topRows<3>() * modes * gauge::shiftAndTurn(u);
  EXPECT_LT((kg.topRows<3>() * modes * gauge::shiftAndTurn(u) - passiveTakes).cwiseAbs().maxCoeff(),
            1e-12 * passiveTakes.cwiseAbs().maxCoeff());
  EXPECT_LT((kg.middleRows<6>(6) - kp.middleRows<6>(6)).cwiseAbs().maxCoeff(), 1e-12 * passiveScale);
  EXPECT_LT((u.transpose() * (kg.middleRows<3>(3) - kr.middleRows<3>(3))).cwiseAbs().maxCoeff(), 1e-12 * passiveScale);
  const Eigen::Matrix3d across = Eigen::Matrix3d::Identity() - u * u.transpose();
  EXPECT_LT((across * (kg.middleRows<3>(3) - ks.middleRows<3>(3))).cwiseAbs().maxCoeff(), 1e-12 * schmidtScale);
  EXPECT_LT((kg.bottomRows<11>() - ks.bottomRows<11>()).cwiseAbs().maxCoeff(), 1e-12 * schmidtScale);
  EXPECT_LT(ks.topRows<3>().norm(), 0.75 * kp.topRows<3>().norm());

  // The same placement registered as tilted by 1 mrad about each axis across u.
  const Eigen::Matrix<double, 6, 2> tilts = gauge::tiltAcross(u);
  for (int i = 0; i < 2; ++i) {
    gauge::LidarScene tilted = scene;
    tilted.b = scene.G * (1e-3 * tilts.col(i));
    const Eigen::Vector3d passiveShift =
      gauge::runLidarScene(tilted, gauge::LedgerGain::kPassive)->filter.clusteredPoseUpdate().kh.head<3>();
    const Eigen::Vector3d separatedShift =
      gauge::runLidarScene(tilted, gauge::LedgerGain::kGaugeSeparated)->filter.clusteredPoseUpdate().kh.head<3>();
    ASSERT_GT(passiveShift.norm(), 1e-5);
    EXPECT_LT(separatedShift.norm(), 1e-12 * passiveShift.norm());
  }
}

// Theorem 5.3: position reads the frame's registration through its gauge part alone. Where the frame and its
// keyframe tilt the map differently, D_N != 0, the gauge rows' gain K_N is neither the passive nor the Schmidt one.
// Position answers a shift along x, y or z and a turn about u exactly as K_N does, and a tilt across u, which K_N
// would turn into a displacement, not at all; every other row is Theorem 5.2's and the ledger stays exact.
TEST(GaugeSeparatedLedgerGain, PositionAnswersOnlyTheGaugePartOfTheRegistration)
{
  std::mt19937 rng(20261215U);
  gauge::LidarScene scene;
  scene.rotation = expSO3(Eigen::Vector3d(0.25, -0.4, 0.9));
  Eigen::Matrix<double, 23, 1> sigmas = gauge::priorSigmas();
  sigmas.head<3>().setConstant(5e-3);
  scene.P = gauge::correlatedCovariance<23>(rng, sigmas);
  Eigen::Matrix<double, 7, 1> ledgerSigma;
  ledgerSigma << 0.01, 0.01, 0.01, gauge::kExtrinsicAngleSigma, gauge::kExtrinsicAngleSigma,
    gauge::kExtrinsicAngleSigma, 0.001;
  scene.ledger = gauge::correlatedCovariance<7>(rng, ledgerSigma);
  scene.J.leftCols<7>() = 0.3 * gauge::gaussian<23, 7>(rng);
  scene.J.topRows<6>() /= 3.0;
  scene.J.rightCols<6>() = 1e-3 * gauge::gaussian<23, 6>(rng);
  scene.poseTheta.leftCols<7>() = 0.5 * gauge::gaussian<6, 7>(rng);
  const Eigen::HouseholderQR<Eigen::Matrix<double, 6, 6>> qr(gauge::gaussian<6, 6>(rng));
  const Eigen::Matrix<double, 6, 6> q = qr.householderQ();
  Eigen::Matrix<double, 6, 1> information;
  information << 2e3, 5e3, 1e4, 3e4, 5e4, 1e5;
  scene.G = q * information.asDiagonal() * q.transpose();
  scene.G = 0.5 * (scene.G + scene.G.transpose()).eval();

  auto separated = std::make_unique<TimedLidar>(0);
  gauge::prepareFilter(
    separated->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
  gauge::loadLidarFrame(*separated, scene, scene.J, gauge::LedgerGain::kGaugeSeparated);
  gauge::Gain6 kn, ks;
  gauge::solveGaugeAndSchmidtRows(*separated, scene.P, kn, ks);
  separated->close();
  ASSERT_LT(gauge::guardedBound(*separated), 0.9);
  const auto passive = gauge::runLidarScene(scene, gauge::LedgerGain::kPassive);

  const gauge::Gain6 & kg = separated->filter.clusteredPoseUpdate().gain;
  const gauge::Gain6 & kp = passive->filter.clusteredPoseUpdate().gain;
  const Eigen::Matrix<double, 6, 6> modes = lio_slam_core::whitenLidarStatistic(separated->equations).modes;
  const Eigen::Vector3d u = scene.rotation.transpose() * Eigen::Vector3d::UnitZ();
  const Eigen::Matrix<double, 3, 4> gaugeTakes = kn.topRows<3>() * modes * gauge::shiftAndTurn(u);
  const Eigen::Matrix<double, 3, 2> gaugeTilts = kn.topRows<3>() * modes * gauge::tiltAcross(u);
  const double scale = gaugeTakes.cwiseAbs().maxCoeff();
  ASSERT_GT((gaugeTakes - kp.topRows<3>() * modes * gauge::shiftAndTurn(u)).cwiseAbs().maxCoeff(), 1e-3 * scale);
  ASSERT_GT(gaugeTilts.cwiseAbs().maxCoeff(), 1e-2 * scale);
  EXPECT_LT((kg.topRows<3>() * modes * gauge::shiftAndTurn(u) - gaugeTakes).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_LT((kg.topRows<3>() * modes * gauge::tiltAcross(u)).cwiseAbs().maxCoeff(), 1e-12 * scale);
  const gauge::Gain6 mixed = gauge::gaugeSeparatedGain(kn, ks, u, modes);
  EXPECT_LT((kg - mixed).cwiseAbs().maxCoeff(), 1e-12 * mixed.cwiseAbs().maxCoeff());
  gauge::expectLedgerIdentity(*separated, scene);
}

// Lemma A: whichever gain the update takes, the ledger it keeps is exact. Random P, J, Sigma, H and D; the mixed
// gain is neither the passive nor the Schmidt one, and the total covariance is still the propagated one.
TEST(GaugeSeparatedLedgerGain, LedgerIdentityHoldsUnderTheMixedGain)
{
  std::mt19937 rng(20261209U);
  gauge::LidarScene scene;
  scene.rotation = expSO3(Eigen::Vector3d(0.3, -0.45, 1.1));
  scene.P = gauge::correlatedCovariance<23>(rng, gauge::priorSigmas());
  Eigen::Matrix<double, 7, 1> ledgerSigma;
  ledgerSigma << 0.01, 0.01, 0.01, gauge::kExtrinsicAngleSigma, gauge::kExtrinsicAngleSigma,
    gauge::kExtrinsicAngleSigma, 0.001;
  scene.ledger = gauge::correlatedCovariance<7>(rng, ledgerSigma);
  scene.J.leftCols<7>() = 0.3 * gauge::gaussian<23, 7>(rng);
  scene.J.rightCols<6>() = 1e-3 * gauge::gaussian<23, 6>(rng);
  scene.poseTheta.leftCols<7>() = 0.5 * gauge::gaussian<6, 7>(rng);
  const Eigen::HouseholderQR<Eigen::Matrix<double, 6, 6>> qr(gauge::gaussian<6, 6>(rng));
  const Eigen::Matrix<double, 6, 6> q = qr.householderQ();
  Eigen::Matrix<double, 6, 1> information;
  information << 2e3, 5e3, 1e4, 3e4, 1e5, 3e5;
  scene.G = q * information.asDiagonal() * q.transpose();
  scene.G = 0.5 * (scene.G + scene.G.transpose()).eval();

  const auto passive = gauge::runLidarScene(scene, gauge::LedgerGain::kPassive);
  const auto schmidt = gauge::runLidarScene(scene, gauge::LedgerGain::kSchmidt);
  const auto separated = gauge::runLidarScene(scene, gauge::LedgerGain::kGaugeSeparated);
  const gauge::Gain6 & k = separated->filter.clusteredPoseUpdate().gain;
  const double gainScale = k.cwiseAbs().maxCoeff();
  EXPECT_GT((k - passive->filter.clusteredPoseUpdate().gain).cwiseAbs().maxCoeff(), 1e-3 * gainScale);
  EXPECT_GT((k - schmidt->filter.clusteredPoseUpdate().gain).cwiseAbs().maxCoeff(), 1e-3 * gainScale);
  gauge::expectLedgerIdentity(*separated, scene);
}

// Theorem 5.2, property (e): the Joseph posterior's block of the rows outside the gauge depends on their own gain
// rows alone. Those rows, velocity, both biases, gravity and the attitude across u, are the Schmidt ones, so their
// posterior block is the one the Schmidt gain on every row leaves, and the ledger stays exact.
TEST(GaugeSeparatedLedgerGain, NonGaugeRowsAndTheirCovarianceAreTheSchmidtOnes)
{
  std::mt19937 rng(20261212U);
  gauge::LidarScene scene;
  scene.rotation = expSO3(Eigen::Vector3d(-0.4, 0.25, 2.3));
  Eigen::Matrix<double, 23, 1> sigmas = gauge::priorSigmas();
  sigmas.head<3>().setConstant(5e-3);
  scene.P = gauge::correlatedCovariance<23>(rng, sigmas);
  Eigen::Matrix<double, 7, 1> ledgerSigma;
  ledgerSigma << 0.01, 0.01, 0.01, gauge::kExtrinsicAngleSigma, gauge::kExtrinsicAngleSigma,
    gauge::kExtrinsicAngleSigma, 0.001;
  scene.ledger = gauge::correlatedCovariance<7>(rng, ledgerSigma);
  scene.J.leftCols<7>() = 0.3 * gauge::gaussian<23, 7>(rng);
  scene.J.topRows<6>() /= 3.0;
  scene.J.rightCols<6>() = 1e-3 * gauge::gaussian<23, 6>(rng);
  scene.poseTheta.leftCols<7>() = 0.5 * gauge::gaussian<6, 7>(rng);
  const Eigen::HouseholderQR<Eigen::Matrix<double, 6, 6>> qr(gauge::gaussian<6, 6>(rng));
  const Eigen::Matrix<double, 6, 6> q = qr.householderQ();
  Eigen::Matrix<double, 6, 1> information;
  information << 2e3, 5e3, 1e4, 3e4, 5e4, 1e5;
  scene.G = q * information.asDiagonal() * q.transpose();
  scene.G = 0.5 * (scene.G + scene.G.transpose()).eval();

  const auto schmidt = gauge::runLidarScene(scene, gauge::LedgerGain::kSchmidt);
  const auto separated = gauge::runLidarScene(scene, gauge::LedgerGain::kGaugeSeparated);
  ASSERT_LT(gauge::guardedBound(*schmidt), 0.9);
  ASSERT_LT(gauge::guardedBound(*separated), 0.9);
  const gauge::Gain6 & ks = schmidt->filter.clusteredPoseUpdate().gain;
  const gauge::Gain6 & kg = separated->filter.clusteredPoseUpdate().gain;
  const double gainScale = ks.cwiseAbs().maxCoeff();
  EXPECT_GT((kg.topRows<3>() - ks.topRows<3>()).cwiseAbs().maxCoeff(), 1e-3 * gainScale);
  EXPECT_TRUE(kg.bottomRows<11>() == ks.bottomRows<11>());
  const Eigen::Vector3d u = scene.rotation.transpose() * Eigen::Vector3d::UnitZ();
  const Eigen::Matrix3d across = Eigen::Matrix3d::Identity() - u * u.transpose();
  EXPECT_LT((across * (kg.middleRows<3>(3) - ks.middleRows<3>(3))).cwiseAbs().maxCoeff(), 1e-14 * gainScale);

  Cov outside = Cov::Zero();
  outside.block<3, 3>(3, 3) = across;
  outside.bottomRightCorner<11, 11>().setIdentity();
  const Cov schmidtBlock = outside * schmidt->filter.get_P() * outside.transpose();
  const Cov separatedBlock = outside * separated->filter.get_P() * outside.transpose();
  EXPECT_LT((separatedBlock - schmidtBlock).cwiseAbs().maxCoeff(), 1e-12 * schmidtBlock.cwiseAbs().maxCoeff());
  gauge::expectLedgerIdentity(*separated, scene);
}

// Lemma C(ii): a frame turned 90 degrees from the keyframe it registers against sees the extrinsic attitude error
// tilt the two apart, (I - R_s^T R_a) R_IL phi. With no attitude error of its own the frame reads that tilt; the
// passive rows spend it on the gravity and the accelerometer bias through their correlation with the attitude,
// the Schmidt rows charge it to the ledger. Position and the turn about gravity take the gauge rows' closed form.
TEST(GaugeSeparatedLedgerGain, TurnWithoutPseudoObservabilityLeavesGravityAndBiasToTheSchmidtRows)
{
  const gauge::LidarScene scene = gauge::turnScene();
  ASSERT_GT(minEigenvalue23(scene.P), 0.0);

  const auto passive = gauge::runLidarScene(scene, gauge::LedgerGain::kPassive);
  const auto schmidt = gauge::runLidarScene(scene, gauge::LedgerGain::kSchmidt);
  const auto separated = gauge::runLidarScene(scene, gauge::LedgerGain::kGaugeSeparated);
  const Delta & dp = passive->filter.clusteredPoseUpdate().kh;
  const Delta & ds = schmidt->filter.clusteredPoseUpdate().kh;
  const Delta & dg = separated->filter.clusteredPoseUpdate().kh;

  const auto biasAndGravity = [](const Delta & dx) {
    Eigen::Matrix<double, 5, 1> v;
    v << dx.segment<3>(18), dx.segment<2>(21);
    return v;
  };
  const double passiveBias = biasAndGravity(dp).norm();
  ASSERT_GT(passiveBias, 1e-4);
  EXPECT_LT((biasAndGravity(dg) - biasAndGravity(ds)).norm(), 1e-12 * passiveBias);
  EXPECT_LT(biasAndGravity(dg).norm(), passiveBias);

  const Eigen::Vector3d u = scene.rotation.transpose() * Eigen::Vector3d::UnitZ();
  const Eigen::Matrix3d across = Eigen::Matrix3d::Identity() - u * u.transpose();
  const Delta closed = gauge::gaugeRowsCorrection(scene, separated->filter.thetaCovariance(), u);
  ASSERT_GT(closed.head<3>().norm(), 1e-4);
  EXPECT_LT((dg.head<3>() - closed.head<3>()).norm(), 1e-10 * closed.head<3>().norm());
  EXPECT_NEAR(u.dot(dg.segment<3>(3)), u.dot(closed.segment<3>(3)), 1e-10 * dp.segment<3>(3).norm());
  EXPECT_LT((across * (dg.segment<3>(3) - ds.segment<3>(3))).norm(), 1e-12 * ds.segment<3>(3).norm());
}

// Theorems 5.2 and 5.3: a frame registered against a keyframe written at the opposite heading reads the extrinsic's
// roll twice over as a tilt of the map. Its ground rows lie on one side, 30 m out, where that tilt moves the ground
// like a height. The passive rows take it for height, about the lever times the tilt difference. The gauge rows'
// gain, which weighs the tilt difference in its innovation, would still move the height by a part of that; position
// reads only the gauge part of the registration and moves not at all.
TEST(GaugeSeparatedLedgerGain, TiltDifferenceIsNotTurnedIntoHeightThroughTheLever)
{
  double tiltDifference = 0.0;
  const gauge::LidarScene scene = gauge::leverScene(false, tiltDifference);
  const auto passive = gauge::runLidarScene(scene, gauge::LedgerGain::kPassive);
  const auto separated = gauge::runLidarScene(scene, gauge::LedgerGain::kGaugeSeparated);
  ASSERT_LT(gauge::guardedBound(*passive), 0.94);
  ASSERT_LT(gauge::guardedBound(*separated), 0.94);
  const Delta & dp = passive->filter.clusteredPoseUpdate().kh;
  const Delta & dg = separated->filter.clusteredPoseUpdate().kh;
  const Delta closed = gauge::gaugeRowsCorrection(scene, separated->filter.thetaCovariance(), Eigen::Vector3d::UnitZ());
  EXPECT_GT(std::abs(closed(2)), 1e-3 * std::abs(dp(2)));
  EXPECT_LT(std::abs(closed(2)), 0.1 * std::abs(dp(2)));
  EXPECT_LT(dg.head<3>().norm(), 1e-12 * std::abs(dp(2)));
  EXPECT_GT(dp(2) / (gauge::kLever * tiltDifference), 0.8);
  EXPECT_LT(dp(2) / (gauge::kLever * tiltDifference), 1.0);
}

// Theorem 5.3 where the statistic drops a mode: ground rows on the one line y = 30 m move alike under a height and a
// roll of 1/30 of it, so the frame cannot tell the two apart. The gain stays finite and position takes no more of the
// registration than the gauge rows' gain K_N does. It answers the shifts along x and y and the turn about u, which
// the frame still separates, as K_N does, and the pitch, a tilt it separates too, not at all. Of a height and roll
// the frame cannot separate, its registration reports the shortest pose, mostly roll, and position takes the height
// share of it: 1 / (1 + 30^2) of what K_N takes of a height.
TEST(GaugeSeparatedLedgerGain, DroppedModeKeepsThePositionGainFiniteAndNoLarger)
{
  double tiltDifference = 0.0;
  const gauge::LidarScene scene = gauge::leverScene(true, tiltDifference);
  auto separated = std::make_unique<TimedLidar>(0);
  gauge::prepareFilter(
    separated->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
  gauge::loadLidarFrame(*separated, scene, scene.J, gauge::LedgerGain::kGaugeSeparated);
  gauge::Gain6 kn, ks;
  gauge::solveGaugeAndSchmidtRows(*separated, scene.P, kn, ks);
  separated->close();
  ASSERT_LT(gauge::guardedBound(*separated), 0.94);

  const auto statistic = lio_slam_core::whitenLidarStatistic(separated->equations);
  ASSERT_EQ((statistic.modes.rowwise().norm().array() == 0.0).count(), 1);
  const gauge::Gain6 & kg = separated->filter.clusteredPoseUpdate().gain;
  EXPECT_TRUE(kg.allFinite());
  EXPECT_TRUE(separated->filter.clusteredPoseUpdate().kh.allFinite());
  const Eigen::Matrix<double, 3, 6> gaugeAdopts = kn.topRows<3>() * statistic.modes;
  const Eigen::Matrix<double, 3, 6> positionAdopts = kg.topRows<3>() * statistic.modes;
  EXPECT_LE(positionAdopts.norm(), gaugeAdopts.norm());

  const double scale = gaugeAdopts.cwiseAbs().maxCoeff();
  for (const int separable : {0, 1, 5}) {
    EXPECT_LT((positionAdopts.col(separable) - gaugeAdopts.col(separable)).norm(), 1e-12 * scale);
  }
  EXPECT_LT(positionAdopts.col(4).norm(), 1e-12 * scale);
  const double heightShare = 1.0 / (1.0 + gauge::kLever * gauge::kLever);
  ASSERT_GT(gaugeAdopts.col(2).norm(), 1e-6);
  EXPECT_LT((positionAdopts.col(2) - heightShare * gaugeAdopts.col(2)).norm(),
            1e-8 * heightShare * gaugeAdopts.col(2).norm());
}

// The gauge rows' solve borrows the measurement's sensitivities and hands them back: after the update the frame's
// liveTheta, poseTheta and anchorTheta, and the tilt-only ones beside them, are as the measurement wrote them, its
// ledger is zero again, and the update's deltaTheta is the whole ledger's, modes (J + D - gamma a), as the Schmidt
// update's is.
TEST(GaugeSeparatedLedgerGain, GaugeSolveLeavesTheLedgerInputsAsTheyWere)
{
  std::mt19937 rng(20261213U);
  gauge::LidarScene scene = gauge::turnScene();
  scene.J.leftCols<7>() = 0.3 * gauge::gaussian<23, 7>(rng);
  auto separated = std::make_unique<TimedLidar>(0);
  gauge::prepareFilter(
    separated->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
  gauge::loadLidarFrame(*separated, scene, scene.J, gauge::LedgerGain::kGaugeSeparated);
  const lio_slam_core::HitKeyframePrior lent = separated->prior;
  ASSERT_FALSE(lent.liveTheta.isZero(0.0));
  ASSERT_TRUE(lent.gaugeLiveTheta.isZero(0.0));
  separated->close();

  const lio_slam_core::HitKeyframePrior & returned = separated->prior;
  EXPECT_TRUE(returned.liveTheta == lent.liveTheta);
  EXPECT_TRUE(returned.poseTheta == lent.poseTheta);
  EXPECT_TRUE(returned.anchorTheta == lent.anchorTheta);
  EXPECT_TRUE(returned.gaugeLiveTheta == lent.gaugeLiveTheta);
  EXPECT_TRUE(returned.gaugePoseTheta == lent.gaugePoseTheta);
  EXPECT_TRUE(returned.gaugeAnchorTheta == lent.gaugeAnchorTheta);
  ASSERT_EQ(returned.thetaCov.rows(), 13);
  ASSERT_EQ(returned.thetaCov.cols(), 13);
  EXPECT_TRUE(returned.thetaCov.isZero(0.0));

  const auto schmidt = gauge::runLidarScene(scene, gauge::LedgerGain::kSchmidt);
  const auto & delta = separated->filter.clusteredPoseUpdate().deltaTheta;
  EXPECT_TRUE(delta == schmidt->filter.clusteredPoseUpdate().deltaTheta);
  const Eigen::Matrix<double, 6, 6> modes = lio_slam_core::whitenLidarStatistic(separated->equations).modes;
  const Eigen::Matrix<double, 6, 13> whole =
    modes * (scene.J.topRows<6>() + scene.poseTheta - scene.gamma * scene.keyframeTheta);
  ASSERT_EQ(delta.cols(), 13);
  EXPECT_LT((delta - whole).cwiseAbs().maxCoeff(), 1e-12 * whole.cwiseAbs().maxCoeff());
}

// Lemma C(iv): the ledger tilts the state together with the map; a stationary gravity closure takes the tilt out,
// and a frame registered at the same heading must not put it back. With p the attitude's own variance, C the
// ledger's share and r_g the closure's noise, the closure's Schmidt row takes K_g = (p + C) / (p + C + r_g) of the
// residual, where the numerator without the ledger gave p / (p + r_g). The frame then reads the closure as a
// departure from the map, Delta = K_g; its Schmidt row returns c* / S* of the correction, c* = (1 - K_g) p and
// S* = p+ + r_L + K_g^2 C, where the passive row returns p+ / (p+ + r_L). Residuals stay zero in the updates so all
// of them linearize at one point; the corrections are their gains times the residuals the ledger's error makes.
TEST(GaugeSeparatedLedgerGain, GravityClosureIsNotPulledBackByTheLidar)
{
  const double p = 1e-7;
  const double c = gauge::kExtrinsicAngleSigma * gauge::kExtrinsicAngleSigma;
  const double rG = 2.5e-5;
  const double attitudeInformation = 3e5;
  const double rL = 1.0 / attitudeInformation;

  Cov P = gauge::diagonalPrior(p);
  // An identity extrinsic keeps every axis to itself; the state sits where the frame agrees with it, H J + D = 0.
  gauge::PoseTheta D = gauge::PoseTheta::Zero();
  D.block<3, 3>(0, 0).setIdentity();
  D.block<3, 3>(3, 3).setIdentity();
  Filter::CalibrationHistory J = Filter::CalibrationHistory::Zero();
  J.topRows<6>() = -D;
  gauge::Theta theta = gauge::Theta::Zero();
  theta(gauge::kExtrinsicRollCol) = gauge::kExtrinsicAngleSigma;
  const Eigen::Matrix<double, 2, 23> hG = gauge::gravityClosureRows(Eigen::Matrix3d::Identity());
  const Eigen::Vector2d closureResidual = hG * J * theta;
  const double tiltError = (J * theta)(3);
  ASSERT_NEAR(closureResidual.norm(), gauge::kExtrinsicAngleSigma, 1e-18);

  const auto run = [&](gauge::LedgerGain lidarGain, double & closureTilt, double & lidarTilt) {
    auto model = std::make_unique<TimedLidar>(0);
    gauge::prepareFilter(model->filter, Eigen::Matrix3d::Identity(), gauge::lidarLedger(), P, J, true);
    Filter::LinearUpdateStep<2> step;
    ASSERT_TRUE(model->filter.update_split<2>(2,
                                              hG,
                                              Eigen::Vector2d::Zero(),
                                              rG * Eigen::Matrix2d::Identity(),
                                              Cov::Zero(),
                                              step,
                                              nullptr,
                                              nullptr,
                                              nullptr,
                                              0.0));
    closureTilt = (step.gain.leftCols<2>() * closureResidual)(3);
    const Filter::CalibrationHistory closed = *model->filter.calibrationHistory();
    gauge::LidarScene scene;
    scene.G = gauge::lidarInformation(attitudeInformation);
    scene.poseTheta = D;
    scene.b = scene.G * (closed.topRows<6>() + D) * theta;
    model->filter.restartLinearSteps();
    model->filter.restartUpdateTransition();
    gauge::loadLidarFrame(*model, scene, closed, lidarGain);
    model->close();
    lidarTilt = model->filter.clusteredPoseUpdate().kh(3);
  };
  double closureSeparated = 0.0, lidarSeparated = 0.0, closurePassive = 0.0, lidarPassive = 0.0;
  run(gauge::LedgerGain::kGaugeSeparated, closureSeparated, lidarSeparated);
  run(gauge::LedgerGain::kPassive, closurePassive, lidarPassive);

  const double kG = (p + c) / (p + c + rG);
  EXPECT_NEAR(closureSeparated, kG * tiltError, 1e-9 * std::abs(kG * tiltError));
  EXPECT_NEAR(closurePassive, closureSeparated, 1e-15);
  EXPECT_GT(std::abs(closureSeparated), 10.0 * p / (p + rG) * std::abs(tiltError));

  const double pPost = (1.0 - kG) * (1.0 - kG) * p + kG * kG * rG;
  const double cStar = (1.0 - kG) * p;
  const double sStar = pPost + rL + kG * kG * c;
  const double returnedSeparated = -lidarSeparated / closureSeparated;
  const double returnedPassive = -lidarPassive / closurePassive;
  EXPECT_NEAR(returnedSeparated, cStar / sStar, 1e-9 * cStar / sStar);
  EXPECT_LT(returnedSeparated, 0.02);
  EXPECT_NEAR(returnedPassive, pPost / (pPost + rL), 1e-9);
  EXPECT_GT(returnedPassive, 0.4);
}

// Theorem 5.1 on the split channels: at a non-level attitude the gravity closure's position rows and its attitude
// along the turn about gravity, u = R^T g_up, take the wheel block's ledger cross term alone over the whole ledger's
// innovation covariance; the rest of the attitude and every other row take the whole ledger's cross term.
TEST(GaugeSeparatedLedgerGain, NonLevelGravityClosureKeepsTheWheelCrossTermOnTheGaugeRows)
{
  std::mt19937 rng(20261210U);
  const Eigen::Matrix3d rotation = Eigen::AngleAxisd(0.52, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
                                   Eigen::AngleAxisd(-0.26, Eigen::Vector3d::UnitY()).toRotationMatrix() *
                                   Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitX()).toRotationMatrix();
  const Cov P = gauge::correlatedCovariance<23>(rng, gauge::priorSigmas());
  Filter::CalibrationHistory J;
  J.leftCols<7>() = 0.3 * gauge::gaussian<23, 7>(rng);
  J.rightCols<6>() = 0.02 * gauge::gaussian<23, 6>(rng);
  const Filter::LidarThetaCovariance ledger = gauge::lidarLedger();
  const Eigen::Matrix<double, 2, 23> h = gauge::gravityClosureRows(rotation);
  const Eigen::Matrix2d noise = 2.5e-5 * Eigen::Matrix2d::Identity();

  Filter filter;
  gauge::prepareFilter(filter, rotation, ledger, P, J, true);
  Filter::LinearUpdateStep<2> step;
  ASSERT_TRUE(
    filter.update_split<2>(2, h, Eigen::Vector2d::Zero(), noise, Cov::Zero(), step, nullptr, nullptr, nullptr, 0.0));
  const Eigen::Matrix<double, 23, 2> gain = step.gain.leftCols<2>();

  const Filter::ThetaCovariance & sigma = filter.thetaCovariance();
  Filter::ThetaCovariance wheel = sigma;
  wheel.topLeftCorner<7, 7>().setZero();
  const Eigen::Matrix<double, 2, 13> d = h * J;
  const Eigen::Matrix2d s = h * P * h.transpose() + noise + d * sigma * d.transpose();
  const Eigen::Matrix<double, 23, 2> whole = (P * h.transpose() + J * sigma * d.transpose()) * s.inverse();
  const Eigen::Matrix<double, 23, 2> wheelOnly = (P * h.transpose() + J * wheel * d.transpose()) * s.inverse();
  const auto separate = [&](const Eigen::Vector3d & u) {
    Eigen::Matrix<double, 23, 2> k = whole;
    k.topRows<3>() = wheelOnly.topRows<3>();
    k.middleRows<3>(3) += u * (u.transpose() * (wheelOnly.middleRows<3>(3) - whole.middleRows<3>(3)));
    return k;
  };
  const Eigen::Vector3d u = rotation.transpose() * Eigen::Vector3d::UnitZ();
  const double scale = whole.cwiseAbs().maxCoeff();
  EXPECT_LT((gain - separate(u)).cwiseAbs().maxCoeff(), 1e-10 * scale);
  EXPECT_LT((gain.topRows<3>() - wheelOnly.topRows<3>()).cwiseAbs().maxCoeff(), 1e-10 * scale);
  EXPECT_LT((u.transpose() * (gain.middleRows<3>(3) - wheelOnly.middleRows<3>(3))).cwiseAbs().maxCoeff(),
            1e-10 * scale);
  EXPECT_GT((gain.topRows<3>() - whole.topRows<3>()).cwiseAbs().maxCoeff(), 1e-4 * scale);
  // The turn about gravity is not the body's z axis here.
  EXPECT_GT((gain - separate(Eigen::Vector3d::UnitZ())).cwiseAbs().maxCoeff(), 1e-4 * scale);
}

// Theorem 6(a): mixing rows can leave the frame's H K with a spectral radius past one, which the iterated update
// would amplify. The contraction guard that covers anchored and calibrated frames scales the mixed gain to a
// Gelfand bound of 0.95, and the ledger stays exact under the scaled gain.
TEST(GaugeSeparatedLedgerGain, ContractionGuardCoversTheMixedGain)
{
  gauge::LidarScene scene;
  scene.P = gauge::diagonalPrior(1e-6);
  scene.G = gauge::lidarInformation(1e6);
  // The attitude's sensitivity to the extrinsic, three times what the frame reads directly against it, pulls the
  // Schmidt rows of the tilt to about twice the frame's own reading.
  scene.J.block<3, 3>(3, 3) = 3.0 * Eigen::Matrix3d::Identity();
  scene.poseTheta.block<3, 3>(3, 3) = -1.5 * Eigen::Matrix3d::Identity();
  scene.poseTheta.block<3, 3>(0, 0).setIdentity();

  auto model = std::make_unique<TimedLidar>(0);
  gauge::prepareFilter(model->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
  gauge::loadLidarFrame(*model, scene, scene.J, gauge::LedgerGain::kGaugeSeparated);
  gauge::Gain6 gaugeRows, schmidt;
  gauge::solveGaugeAndSchmidtRows(*model, scene.P, gaugeRows, schmidt);
  const Eigen::Matrix<double, 6, 6> modes = lio_slam_core::whitenLidarStatistic(model->equations).modes;
  const gauge::Gain6 mixed = gauge::gaugeSeparatedGain(gaugeRows, schmidt, Eigen::Vector3d::UnitZ(), modes);
  ASSERT_GT(gauge::spectralRadius(modes * mixed.topRows<6>()), 1.5);

  model->close();
  const gauge::Gain6 & guarded = model->filter.clusteredPoseUpdate().gain;
  Eigen::Index row = 0, col = 0;
  mixed.cwiseAbs().maxCoeff(&row, &col);
  const double shrink = guarded(row, col) / mixed(row, col);
  EXPECT_GT(shrink, 0.0);
  EXPECT_LT(shrink, 0.6);
  EXPECT_LT((guarded - shrink * mixed).cwiseAbs().maxCoeff(), 1e-12 * mixed.cwiseAbs().maxCoeff());
  EXPECT_LE(gauge::gelfandBound256(modes * guarded.topRows<6>()), 0.95 * (1.0 + 1e-12));
  EXPECT_LE(gauge::spectralRadius(modes * guarded.topRows<6>()), 0.95);
  gauge::expectLedgerIdentity(*model, scene);
}

// Theorem 4 with two keyframe generations: the robot and the new keyframe carry a turn of the recent path about a
// distant pivot that the old keyframe does not, and the far wall the frame reads belongs to both. The gauge rows
// answer the pose relative to the keyframes, so H K_N has real eigenvalues in [0, 1): a cross-track offset moves the
// robot across by less than itself and not along the track, turns it by less than would move the far wall by the
// offset, and moves the registration by less than the offset. With the Schmidt numerator Cov(e_pose, nu) the gauge
// rows read the offset through the old keyframe's share of the far wall and answer it along the whole turn: H K_N
// has an eigenvalue above one, and the Schmidt rows, held back by the contraction guard, still move the robot along
// the track by more than twice the offset.
TEST(GaugeSeparatedLedgerGain, TwoKeyframeGenerationsLeaveTheGaugeRowsAContraction)
{
  using Square6 = Eigen::Matrix<double, 6, 6>;
  constexpr double kOffset = 0.05;
  gauge::HitKeyframes hits;
  const gauge::LidarScene scene = gauge::twoGenerationScene(kOffset, hits);
  auto separated = std::make_unique<TimedLidar>(0);
  gauge::prepareFilter(
    separated->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
  gauge::loadLidarFrame(*separated, scene, hits, gauge::LedgerGain::kGaugeSeparated);
  gauge::Gain6 kn, ks, schmidtNumerator, unused;
  gauge::solveGaugeAndSchmidtRows(*separated, scene.P, kn, ks);
  gauge::solveGaugeAndSchmidtRows(*separated, scene.P, schmidtNumerator, unused, false);
  separated->close();
  ASSERT_LT(gauge::guardedBound(*separated), 0.95);

  const auto statistic = lio_slam_core::whitenLidarStatistic(separated->equations);
  const auto spectrum = Eigen::EigenSolver<Square6>(statistic.modes * kn.topRows<6>(), false).eigenvalues();
  EXPECT_LT(spectrum.imag().cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_GT(spectrum.real().minCoeff(), -1e-12);
  EXPECT_LT(spectrum.real().maxCoeff(), 1.0);
  const gauge::Gain6 & kg = separated->filter.clusteredPoseUpdate().gain;
  const gauge::Gain6 mixed = gauge::gaugeSeparatedGain(kn, ks, Eigen::Vector3d::UnitZ(), statistic.modes);
  EXPECT_LT((kg - mixed).cwiseAbs().maxCoeff(), 1e-12 * mixed.cwiseAbs().maxCoeff());

  const Delta & dg = separated->filter.clusteredPoseUpdate().kh;
  ASSERT_GT(dg(1), 0.5 * kOffset);
  EXPECT_LT(dg(1), kOffset);
  EXPECT_LT(std::abs(dg(0)), 0.01 * kOffset);
  EXPECT_LT(std::abs(dg(5)) * gauge::kFarWallReach, kOffset);
  EXPECT_LT((statistic.modes * dg.head<6>()).norm(), statistic.z.norm());

  const auto schmidtSpectrum =
    Eigen::EigenSolver<Square6>(statistic.modes * schmidtNumerator.topRows<6>(), false).eigenvalues();
  EXPECT_GT(schmidtSpectrum.real().maxCoeff(), 1.2);
  const auto schmidt = gauge::runLidarScene(scene, hits, gauge::LedgerGain::kSchmidt);
  const Delta & ds = schmidt->filter.clusteredPoseUpdate().kh;
  EXPECT_GT(std::abs(ds(0)), 2.0 * kOffset);
  EXPECT_GT(std::abs(ds(5)) * gauge::kFarWallReach, kOffset);
  EXPECT_GT((statistic.modes * ds.head<6>()).norm(), statistic.z.norm());
}

// Theorem 4(e): a keyframe the robot cloned and has since left by its own process noise, e_pose = gamma e_k + w with
// w independent of e_k, is uncorrelated with the robot's error relative to it, so Xi = 0: the gauge rows relative to
// it are the rows the Schmidt numerator gives, and the filter's gain is the mixed gain built from them. The same
// keyframe written by a state the live one is not correlated with has Xi != 0.
TEST(GaugeSeparatedLedgerGain, FreshKeyframeKeepsTheGaugeRows)
{
  std::mt19937 rng(20261216U);
  gauge::LidarScene scene;
  scene.rotation = expSO3(Eigen::Vector3d(0.2, -0.35, 0.8));
  Eigen::Matrix<double, 6, 1> keyframeSigma;
  keyframeSigma << 0.02, 0.02, 0.02, 3e-3, 3e-3, 3e-3;
  const Eigen::Matrix<double, 6, 6> keyframeCov = gauge::correlatedCovariance<6>(rng, keyframeSigma);
  Eigen::Matrix<double, 6, 6> gamma = Eigen::Matrix<double, 6, 6>::Identity();
  gamma.block<3, 3>(0, 3) = -makeSkew3(Eigen::Vector3d(1.5, -0.8, 0.2));
  gamma.block<3, 3>(3, 3) = expSO3(Eigen::Vector3d(0.0, 0.0, 0.3)).transpose();
  scene.P = gauge::correlatedCovariance<23>(rng, gauge::priorSigmas());
  scene.P.topLeftCorner<6, 6>() += gamma * keyframeCov * gamma.transpose();
  Eigen::Matrix<double, 7, 1> ledgerSigma;
  ledgerSigma << 0.01, 0.01, 0.01, gauge::kExtrinsicAngleSigma, gauge::kExtrinsicAngleSigma,
    gauge::kExtrinsicAngleSigma, 0.001;
  scene.ledger = gauge::correlatedCovariance<7>(rng, ledgerSigma);
  scene.J.leftCols<7>() = 0.3 * gauge::gaussian<23, 7>(rng);
  scene.J.topRows<6>() /= 3.0;
  scene.poseTheta.leftCols<7>() = 0.5 * gauge::gaussian<6, 7>(rng);
  const Eigen::HouseholderQR<Eigen::Matrix<double, 6, 6>> qr(gauge::gaussian<6, 6>(rng));
  const Eigen::Matrix<double, 6, 6> q = qr.householderQ();
  Eigen::Matrix<double, 6, 1> information;
  information << 2e3, 5e3, 1e4, 3e4, 5e4, 1e5;
  scene.G = q * information.asDiagonal() * q.transpose();
  scene.G = 0.5 * (scene.G + scene.G.transpose()).eval();
  scene.b = scene.G * (0.01 * gauge::gaussian<6, 1>(rng));
  gauge::HitKeyframes hits;
  hits.gamma = {gamma};
  hits.slotG = {scene.G};
  hits.liveAnchor = Eigen::MatrixXd::Zero(23, 6);
  hits.liveAnchor.topRows<6>() = gamma * keyframeCov;
  hits.anchor = keyframeCov;
  hits.anchorTheta = Eigen::MatrixXd::Zero(6, 13);
  hits.anchorTheta.leftCols<7>() = 0.5 * gauge::gaussian<6, 7>(rng);

  const auto solveRows = [&scene](const gauge::HitKeyframes & keyframes,
                                  gauge::Gain6 & relative,
                                  gauge::Gain6 & schmidtNumerator,
                                  gauge::Gain6 & schmidt) {
    auto model = std::make_unique<TimedLidar>(0);
    gauge::prepareFilter(
      model->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
    gauge::loadLidarFrame(*model, scene, keyframes, gauge::LedgerGain::kGaugeSeparated);
    gauge::Gain6 unused;
    gauge::solveGaugeAndSchmidtRows(*model, scene.P, relative, schmidt);
    gauge::solveGaugeAndSchmidtRows(*model, scene.P, schmidtNumerator, unused, false);
    model->close();
    return model;
  };
  gauge::Gain6 relative, schmidtNumerator, ks;
  const auto fresh = solveRows(hits, relative, schmidtNumerator, ks);
  const double scale = schmidtNumerator.cwiseAbs().maxCoeff();
  ASSERT_GT(scale, 1e-3);
  EXPECT_LT((relative - schmidtNumerator).cwiseAbs().maxCoeff(), 1e-12 * scale);
  const Eigen::Matrix<double, 6, 6> modes = lio_slam_core::whitenLidarStatistic(fresh->equations).modes;
  const Eigen::Vector3d u = scene.rotation.transpose() * Eigen::Vector3d::UnitZ();
  const gauge::Gain6 mixed = gauge::gaugeSeparatedGain(schmidtNumerator, ks, u, modes);
  const gauge::Gain6 & kg = fresh->filter.clusteredPoseUpdate().gain;
  // The contraction guard scales the whole gain when it fires.
  Eigen::Index row = 0, col = 0;
  mixed.cwiseAbs().maxCoeff(&row, &col);
  const double shrink = kg(row, col) / mixed(row, col);
  EXPECT_GT(shrink, 0.0);
  EXPECT_LE(shrink, 1.0);
  EXPECT_LT((kg - shrink * mixed).cwiseAbs().maxCoeff(), 1e-12 * mixed.cwiseAbs().maxCoeff());

  gauge::HitKeyframes written = hits;
  written.liveAnchor.setZero();
  gauge::Gain6 writtenRelative, writtenSchmidtNumerator, writtenSchmidt;
  solveRows(written, writtenRelative, writtenSchmidtNumerator, writtenSchmidt);
  EXPECT_GT((writtenRelative - writtenSchmidtNumerator).cwiseAbs().maxCoeff(),
            1e-3 * writtenSchmidtNumerator.cwiseAbs().maxCoeff());
}

// Lemma A with two keyframes and the gauge rows relative to them: whichever gain the update takes, the ledger it
// keeps is exact. Random joint covariance of the live state and both keyframes, J, Sigma, the frame's information
// split between the keyframes, gamma, D and the keyframes' sensitivities; the mixed gain is neither the passive nor
// the Schmidt one, and its gauge rows are not the Schmidt numerator's. A zero residual keeps the reset the identity,
// and the total covariance is the brute-force covariance of e+ = e_L - K nu, nu = H e + n + H_theta theta, over the
// live state, both keyframes, the rows' unit noise and the ledger.
TEST(GaugeSeparatedLedgerGain, LedgerIdentityHoldsUnderTheMixedGainWithTwoKeyframes)
{
  constexpr int kJoint = 23 + 12;
  std::mt19937 rng(20261217U);
  gauge::LidarScene scene;
  scene.rotation = expSO3(Eigen::Vector3d(-0.3, 0.2, 1.4));
  Eigen::Matrix<double, kJoint, 1> sigmas;
  sigmas.head<23>() = gauge::priorSigmas();
  sigmas.segment<6>(23) << 0.02, 0.02, 0.02, 3e-3, 3e-3, 3e-3;
  sigmas.tail<6>() << 0.015, 0.015, 0.015, 2e-3, 2e-3, 2e-3;
  const Eigen::Matrix<double, kJoint, kJoint> joint = gauge::correlatedCovariance<kJoint>(rng, sigmas);
  scene.P = joint.topLeftCorner<23, 23>();
  Eigen::Matrix<double, 7, 1> ledgerSigma;
  ledgerSigma << 0.01, 0.01, 0.01, gauge::kExtrinsicAngleSigma, gauge::kExtrinsicAngleSigma,
    gauge::kExtrinsicAngleSigma, 0.001;
  scene.ledger = gauge::correlatedCovariance<7>(rng, ledgerSigma);
  scene.J.leftCols<7>() = 0.3 * gauge::gaussian<23, 7>(rng);
  scene.J.rightCols<6>() = 1e-3 * gauge::gaussian<23, 6>(rng);
  scene.poseTheta.leftCols<7>() = 0.5 * gauge::gaussian<6, 7>(rng);
  gauge::HitKeyframes hits;
  Eigen::Matrix<double, 6, 1> information;
  information << 1e3, 3e3, 5e3, 1e4, 3e4, 5e4;
  for (int r = 0; r < 2; ++r) {
    const Eigen::HouseholderQR<Eigen::Matrix<double, 6, 6>> qr(gauge::gaussian<6, 6>(rng));
    const Eigen::Matrix<double, 6, 6> q = qr.householderQ();
    const Eigen::Matrix<double, 6, 6> g = q * information.asDiagonal() * q.transpose();
    hits.slotG.push_back(0.5 * (g + g.transpose()));
  }
  scene.G = hits.slotG[0] + hits.slotG[1];
  Eigen::Matrix<double, 6, 6> gamma = Eigen::Matrix<double, 6, 6>::Identity();
  gamma.block<3, 3>(0, 3) = -makeSkew3(Eigen::Vector3d(3.0, -1.0, 0.2));
  gamma.block<3, 3>(3, 3) = expSO3(Eigen::Vector3d(0.0, 0.0, 0.4)).transpose();
  hits.gamma.push_back(gamma);
  gamma.block<3, 3>(0, 3) = -makeSkew3(Eigen::Vector3d(-1.5, 2.0, 0.0));
  gamma.block<3, 3>(3, 3) = expSO3(Eigen::Vector3d(0.05, 0.0, -0.3)).transpose();
  hits.gamma.push_back(gamma);
  hits.liveAnchor = joint.topRightCorner<23, 12>();
  hits.anchor = joint.bottomRightCorner<12, 12>();
  hits.anchorTheta = Eigen::MatrixXd::Zero(12, 13);
  hits.anchorTheta.leftCols<7>() = 0.5 * gauge::gaussian<12, 7>(rng);

  auto separated = std::make_unique<TimedLidar>(0);
  gauge::prepareFilter(
    separated->filter, scene.rotation, scene.ledger, scene.P, Filter::CalibrationHistory::Zero(), false);
  gauge::loadLidarFrame(*separated, scene, hits, gauge::LedgerGain::kGaugeSeparated);
  gauge::Gain6 relative, schmidtNumerator, unused;
  gauge::solveGaugeAndSchmidtRows(*separated, scene.P, relative, unused);
  gauge::solveGaugeAndSchmidtRows(*separated, scene.P, schmidtNumerator, unused, false);
  separated->close();
  const auto passive = gauge::runLidarScene(scene, hits, gauge::LedgerGain::kPassive);
  const auto schmidt = gauge::runLidarScene(scene, hits, gauge::LedgerGain::kSchmidt);
  const gauge::Gain6 & k = separated->filter.clusteredPoseUpdate().gain;
  const double gainScale = k.cwiseAbs().maxCoeff();
  EXPECT_GT((k - passive->filter.clusteredPoseUpdate().gain).cwiseAbs().maxCoeff(), 1e-3 * gainScale);
  EXPECT_GT((k - schmidt->filter.clusteredPoseUpdate().gain).cwiseAbs().maxCoeff(), 1e-3 * gainScale);
  EXPECT_GT((relative - schmidtNumerator).topRows<6>().cwiseAbs().maxCoeff(),
            1e-3 * relative.topRows<6>().cwiseAbs().maxCoeff());

  const auto statistic = lio_slam_core::whitenLidarStatistic(separated->equations);
  Eigen::Matrix<double, 6, kJoint> rows = Eigen::Matrix<double, 6, kJoint>::Zero();
  rows.leftCols<6>() = statistic.modes;
  Eigen::Matrix<double, 6, 13> ledgerRows = statistic.modes * (scene.J.topRows<6>() + scene.poseTheta);
  for (std::size_t r = 0; r < hits.gamma.size(); ++r) {
    const auto offset = static_cast<Eigen::Index>(6 * r);
    const Eigen::Matrix<double, 6, 6> transform = statistic.whiten * hits.slotG[r] * hits.gamma[r];
    rows.middleCols<6>(23 + offset) = -transform;
    ledgerRows -= transform * hits.anchorTheta.middleRows<6>(offset);
  }
  Eigen::Matrix<double, 23, kJoint> carried = Eigen::Matrix<double, 23, kJoint>::Zero();
  carried.leftCols<23>().setIdentity();
  carried -= k * rows;
  const Filter::CalibrationHistory ledgerPosterior = scene.J - k * ledgerRows;
  const Cov stochastic = carried * joint * carried.transpose() + k * k.transpose();
  const Cov expected = stochastic + ledgerPosterior * separated->filter.thetaCovariance() * ledgerPosterior.transpose();
  EXPECT_LT((separated->filter.totalCovariance() - expected).cwiseAbs().maxCoeff(),
            1e-10 * expected.cwiseAbs().maxCoeff());
  EXPECT_LT((separated->filter.get_P() - stochastic).cwiseAbs().maxCoeff(), 1e-10 * stochastic.cwiseAbs().maxCoeff());
  EXPECT_LT((*separated->filter.calibrationHistory() - ledgerPosterior).cwiseAbs().maxCoeff(),
            1e-10 * ledgerPosterior.cwiseAbs().maxCoeff());
}
