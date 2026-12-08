#include <Eigen/Eigenvalues>

#include <array>
#include <cmath>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <omp.h>
#include <type_traits>
#include <vector>

#include "engulf_release.hpp"
#include "export_imu_substep.hpp"
#include "gravity_align_kinematics.hpp"
#include "imu_exact_discretization.hpp"
#include "imu_gap_prior.hpp"
#include "imu_specific_force_window.hpp"
#include "scan_coherent_pose_noise.hpp"
#include "seed_frame_covariance.hpp"
#include "stationary_gravity_rows.hpp"
#include "use-ikfom.hpp"
#include "wheel_measurement.hpp"

namespace
{
using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
using Cov = Filter::cov;
using Delta = Filter::vectorized_state;
using Observation = Eigen::Matrix<double, Eigen::Dynamic, state_ikfom::DOF>;

template<typename Deskew, typename CalPtr>
void bindUnborrowedCalibration(Deskew & scan, lio_slam_core::HitKeyframePrior & prior, CalPtr cal)
{
  ASSERT_NE(cal, nullptr);
  if constexpr (std::is_assignable_v<decltype(scan.live_calibration), CalPtr>) {
    scan.live_calibration = cal;
    ASSERT_NE(scan.live_calibration, nullptr);
    ASSERT_TRUE(prior.useUnborrowedCalibration(true));
  } else {
    prior.liveTheta = *cal;
    prior.anchorTheta.resize(0, cal->cols());
  }
}

TEST(SplitInnovation, RankAndInertiaAreInvariantUnderPositiveRescaling)
{
  Filter filter;
  const Eigen::Matrix<double, 2, 23> h = Eigen::Matrix<double, 2, 23>::Zero();
  Filter::LinearUpdateStep<2> step;
  for (double scale : {1e-18, 1.0, 1e18}) {
    Eigen::Matrix2d noise = scale * Eigen::Matrix2d::Identity();
    noise(1, 1) = -scale;
    EXPECT_FALSE(filter.update_split<2>(2, h, Eigen::Vector2d::Zero(), noise, Cov::Zero(), step));
    noise(1, 1) = scale;
    EXPECT_TRUE(filter.update_split<2>(2, h, Eigen::Vector2d::Zero(), noise, Cov::Zero(), step));
  }
}

struct TimedLidar
{
  lio_slam_core::LidarDeskewUpdate scan;
  lio_slam_core::HitKeyframePrior prior;
  lio_slam_core::SaturatedLidarNormalEquations<6> equations;
  Filter filter;

  TimedLidar()
  {
    prior.deskew = &scan;
    std::array<double, 23> limit{};
    filter.init_dyn_share_context(
      nullptr,
      nullptr,
      nullptr,
      [](void * ptr, state_ikfom &, esekfom::dyn_share_datastruct<double> & data) {
        auto & model = *static_cast<TimedLidar *>(ptr);
        data.pose_equations = &model.equations;
        data.keyframes = &model.prior;
      },
      this,
      1,
      limit.data());
  }
  void update(Cov p)
  {
    filter.change_P(p);
    filter.restartLinearSteps();
    filter.restartUpdateTransition();
    close();
  }
  void close()
  {
    double solve_time = 0;
    filter.update_iterated_dyn_share_modified(1.0, solve_time);
    ASSERT_TRUE(scan.closed);
  }
};

TEST(ScanDeskewSplit, ExportedPhysicalCoordinatesReproduceThe23StateProcessSinceTheScanStart)
{
  constexpr std::array<int, 17> physical{0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
  EXPECT_EQ(fast_lio::kExportLiveFromFilter, physical);
  fast_lio::fe::ScanImuCompound record;
  std::int64_t stamp = 0;
  for (int scan = 0; scan < 2; ++scan) {
    record.substeps.clear();
    Cov exact = Cov::Zero();
    EXPECT_TRUE(fast_lio::scanProcessNoise(record).isZero(0));
    for (int step = 0; step < 3; ++step) {
      fast_lio::ImuStepInput in;
      in.h = 0.025;
      in.rate << 0.2, -0.5, 0.7;
      in.specific_force << 2, 3, 9;
      fast_lio::ImuContinuousPsd psd;
      psd.gyr.setConstant(0.2);
      psd.acc.setConstant(0.3);
      psd.b_gyr.setConstant(0.1);
      psd.b_acc.setConstant(0.4);
      fast_lio::ExactImuStep23 data;
      if (step == 1) {
        fast_lio::fillExactGapTransition23(in, data.phi);
        fast_lio::fillExactGapNoise23(in, psd, data.qd);
      } else {
        data = fast_lio::computeExactImuDiscretization(in, psd);
      }
      const Cov carried = data.phi * exact * data.phi.transpose();
      exact = 0.5 * (carried + carried.transpose()) + data.qd;
      fast_lio::stageExportSubstep(record, stamp, stamp + 25000000, data.phi, data.qd, fast_lio::ExportStepEnd{}, 0);
    }
    const Cov exported = fast_lio::scanProcessNoise(record);
    EXPECT_LT((exact - exported).cwiseAbs().maxCoeff(), 1e-15);
    EXPECT_TRUE(exported.middleRows<6>(6).isZero(0));
    Cov rewritten = exact + Cov::Identity();
    EXPECT_TRUE((fast_lio::scanProcessNoise(record, &rewritten).array() == rewritten.array()).all());
  }
}

TEST(WheelSharedSource, RawEndpointAndPredictionShareOneGyroEvenWithAnUnarmedWindow)
{
  constexpr int angle = 5, velocity = 12;
  using Scalar = Eigen::Matrix<double, 1, 1>;
  Filter filter;
  Cov p = Cov::Zero(), drive = Cov::Zero();
  p(velocity, velocity) = 1;
  filter.change_P(p);
  filter.wheelImuPrior(0, 0);
  filter.wheelImuPrior(1, 1);  // the independent velocity predates every eligible raw sample
  drive(angle, angle) = 1;
  filter.predict_exact_step(filter.get_x(), Cov::Identity(), drive);
  const Cov recent = filter.wheelImuPrior(1.5, 2);
  EXPECT_TRUE((recent - drive).isZero(0));
  fast_lio::WheelFit fit;
  fit.samples = 1;
  fast_lio::WheelModelParams params;
  params.lever_arm = Eigen::Vector3d::UnitY();
  params.sigma_vx_floor = 0;
  fast_lio::WheelAngularEndpoint angular;
  angular.status = fast_lio::WheelAngularStatus::kValid;
  angular.raw.setZero();
  angular.covariance = Eigen::Vector3d::UnitZ().asDiagonal();
  const auto m = fast_lio::wheelMeasurement(fit,
                                            {},
                                            Eigen::Matrix3d::Identity(),
                                            Eigen::Vector3d::Zero(),
                                            Eigen::Vector3d::Zero(),
                                            angular,
                                            Eigen::Matrix3d::Identity(),
                                            params);
  ASSERT_TRUE(m);
  const auto rows = fast_lio::wheelSplitRows(*m, fit, params, 0, 0);
  // The independent vertical constraint has zero gain in this fixture.
  Eigen::Matrix<double, 1, 23> h = rows.h.row(0);
  Filter::LinearUpdateStep<1> wheel;
  const Scalar endpoint = rows.shared.topLeftCorner<1, 1>();
  ASSERT_DOUBLE_EQ(endpoint(0), 1);
  ASSERT_DOUBLE_EQ(rows.own(0, 0), 0);
  ASSERT_TRUE(filter.update_split<1>(1, h, Scalar::Zero(), 2 * endpoint, recent, wheel, nullptr, nullptr, &endpoint));
  Eigen::Matrix<double, 23, 2> sources = Eigen::Matrix<double, 23, 2>::Zero();
  sources(angle, 0) = sources(velocity, 1) = 1;
  sources = (wheel.transition * sources).eval();
  sources.col(0) -= wheel.gain;
  const Cov truth = sources * sources.transpose();
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(filter.get_P() - truth).eigenvalues().minCoeff(), -1e-14);
  fast_lio::ImuSpecificForceWindow window;
  fast_lio::ImuStepInput in;
  fast_lio::ImuContinuousPsd psd;
  in.h = 1;
  psd.gyr.z() = 1;
  window.accumulateSubstep(in, fast_lio::ImuSamplePair{}, in.rate, in.specific_force, psd, Cov::Identity(), drive);
  window.onDependentUpdate(wheel.transition, wheel.gain, endpoint);
  h.setZero();
  h(4) = 1;
  Filter::LinearUpdateStep<1> gravity;
  ASSERT_TRUE(filter.update_split<1>(1, h, Scalar::Zero(), endpoint, window.dependentCovariance(), gravity));
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(filter.get_P() - truth).eigenvalues().minCoeff(), -1e-14);
}

TEST(WheelSharedSource, HundredWheelAndGravityMeasurementsShareOnePhysicalCalibrationAcrossVelocityReplacement)
{
  using Scalar = Eigen::Matrix<double, 1, 1>;
  Filter filter;
  Cov prior = Cov::Identity(), independent = prior;
  filter.change_P(prior);
  Filter::PersistentStructure9 j = Filter::PersistentStructure9::Zero();
  Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
  h(12) = 1;
  Eigen::Matrix<double, 1, 9> s = Eigen::Matrix<double, 1, 9>::Zero();
  s(0) = 1;
  s(3) = -0.25;
  s(6) = 0.5;
  for (int i = 0; i < 100; ++i) {
    if (i == 25) {
      filter.markCovariance();
      const Cov saved = filter.get_P();
      ASSERT_NE(filter.calibrationHistory(), nullptr);
      const Filter::CalibrationHistory sensitivity = *filter.calibrationHistory();
      const Filter::PersistentStructure9 extra = Filter::PersistentStructure9::Ones();
      filter.apply_linear_state_transform(Cov::Identity(), Cov::Identity(), &extra);
      Cov consumed;
      filter.takeUpdateTransition(consumed);
      filter.restoreCovariance();
      EXPECT_TRUE((filter.get_P().array() == saved.array()).all());
      ASSERT_NE(filter.calibrationHistory(), nullptr);
      EXPECT_TRUE((filter.calibrationHistory()->array() == sensitivity.array()).all());
      EXPECT_FALSE(filter.takeUpdateTransition(consumed));
    }
    if (i == 50) {
      Cov replace = Cov::Identity();
      replace.row(12).setZero();
      replace(12, 4) = 0.4;
      Filter::PersistentStructure9 external = Filter::PersistentStructure9::Zero();
      external.row(12) = s;
      filter.apply_linear_state_transform(replace, Cov::Zero(), &external);
      independent = (replace * independent * replace.transpose()).eval();
      j = (replace * j + external).eval();
    }
    const Eigen::Matrix<double, 1, 9> observed = (i % 2 == 0 ? 1.0 : -0.75) * s;
    Filter::LinearUpdateStep<1> step;
    const Scalar own = Scalar::Constant(0.25);
    ASSERT_TRUE(filter.update_split<1>(1, h, Scalar::Zero(), own, Cov::Zero(), step, nullptr, &observed));
    independent =
      (step.transition * independent * step.transition.transpose() + step.gain * own * step.gain.transpose()).eval();
    j = (step.transition * j - step.gain * observed).eval();
    const Cov truth = independent + j * j.transpose();
    ASSERT_GE(Eigen::SelfAdjointEigenSolver<Cov>(filter.totalCovariance() - truth).eigenvalues().minCoeff(), -1e-12)
      << i;
    ASSERT_NE(filter.calibrationHistory(), nullptr);
    EXPECT_TRUE(filter.calibrationHistory()->leftCols<7>().isZero(0));
    ASSERT_LT((filter.calibrationHistory()->rightCols<6>() - j.leftCols<6>()).cwiseAbs().maxCoeff(), 1e-14);
    EXPECT_DOUBLE_EQ(filter.get_P()(5, 5), 1);
    EXPECT_DOUBLE_EQ(filter.totalCovariance()(5, 5), 1);
  }
}

TEST(WheelSharedSource, OverlappingImuReadsForAHundredScansPreserveTheUnrelatedHeading)
{
  using Scalar = Eigen::Matrix<double, 1, 1>;
  Filter filter;
  Cov p = Cov::Zero(), qd = Cov::Zero();
  p(5, 5) = p(12, 12) = 1;
  qd(4, 4) = 1;
  filter.change_P(p);
  Eigen::MatrixXd truth = Eigen::MatrixXd::Zero(23, 102);
  truth(5, 0) = truth(12, 1) = 1;
  Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
  h(12) = 1;
  Filter::LinearUpdateStep<1> correction;
  for (int i = 0; i < 100; ++i) {
    filter.predict_exact_step(filter.get_x(), Cov::Identity(), qd);
    truth(4, i + 2) = 1;
    const Cov recent = filter.wheelImuPrior(i - 1, i + 0.5);
    const Scalar shared = Scalar::Constant(i == 0 ? 1.0 : 0.5);
    ASSERT_TRUE(
      filter.update_split<1>(1, h, Scalar::Zero(), 2 * shared, recent, correction, nullptr, nullptr, &shared));
    truth = (correction.transition * truth).eval();
    if (i == 0)
      truth.col(i + 2) -= correction.gain;
    else {
      truth.col(i + 1) -= 0.5 * correction.gain;
      truth.col(i + 2) -= 0.5 * correction.gain;
    }
    const Cov surplus = filter.get_P() - truth * truth.transpose();
    ASSERT_GE(Eigen::SelfAdjointEigenSolver<Cov>(surplus).eigenvalues().minCoeff(), -1e-12) << i;
    EXPECT_DOUBLE_EQ(filter.get_P()(5, 5), 1);
  }
}

TEST(ScanDeskewSplit, UniformWhiteGyroAndYawBlindClosureBoundTheExactAugmentedTruth)
{
  TimedLidar model;
  constexpr int yaw = 5;
  constexpr double information = 0x1p54;  // unit qT and negligible independent range noise
  model.equations.G(yaw, yaw) = information;
  fast_lio::ImuStepInput in;
  in.h = 1;
  fast_lio::ImuContinuousPsd psd;
  psd.gyr.z() = 1;
  const auto prediction = fast_lio::computeExactImuDiscretization(in, psd);
  Cov zero = Cov::Zero();
  model.filter.change_P(zero);
  model.filter.restartLinearSteps();
  model.filter.restartUpdateTransition();
  model.filter.predict_exact_step(model.filter.get_x(), prediction.phi, prediction.qd);
  model.scan.process = prediction.qd;
  fast_lio::ScanDeskewSummary uniform;
  uniform.addStep(psd.gyr, in.rate, in.h);
  model.scan.shared(yaw, yaw) = information * information * uniform.rotWalkCov()(2, 2);
  model.scan.has_shared = true;
  model.close();
  const auto & witness = model.filter.clusteredPoseUpdate();
  const double k = witness.resetGain(yaw, yaw);
  ASSERT_NEAR(k, 0.75, 1e-14);
  Eigen::Matrix2d joint;
  joint << 1, -0.5, -0.5, 1.0 / 3.0 + 1.0 / information;
  Eigen::Matrix<double, 23, 2> physical;
  physical.col(0) = witness.aTop18.col(yaw);
  physical.col(1) = -witness.resetGain.col(yaw);
  const Cov truth = physical * joint * physical.transpose();
  EXPECT_NEAR(truth(yaw, yaw), 7.0 / 16, 1e-14);
  EXPECT_NEAR(model.filter.get_P()(yaw, yaw), 8.0 / 16, 1e-14);
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(model.filter.get_P() - truth).eigenvalues().minCoeff(), -1e-14);
  const Cov replay = witness.aTop18 * model.scan.process * witness.aTop18.transpose() + witness.qKTop18;
  EXPECT_TRUE((replay.array() == model.filter.get_P().array()).all());
  // A fixed external map gives no path from the common source through a
  // stochastic map anchor. The live-only witness has exactly this contract.
  namespace fe = fast_lio::fe;
  fe::CompanionConfig config;
  config.mapInsertionMode = fe::MapInsertionPoseMode::kMainFilterPose;
  fe::EndpointSummary endpoint;
  endpoint.stamp = fe::ClockStamp{"steady", 1, 0};
  endpoint.construction = fe::EndpointConstruction::kCommittedFeScan;
  fe::FixedMapSkfCompanion companion;
  const fe::LiveThetaMatrix empty(fe::kLiveDimStage2MainPose, 0);
  Eigen::MatrixXd base = Eigen::MatrixXd::Zero(6, fe::kLiveDimStage2MainPose);
  base.leftCols<6>().setIdentity();
  ASSERT_TRUE(companion.initialize(
    config, fast_lio::exportLiveBlock(model.scan.process), empty, endpoint, base, Eigen::MatrixXd(6, 0)));
  const auto check_companion = [&](const Cov & a, const Cov & q) {
    auto live = fast_lio::exportLiveBlock(a);
    live(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1;
    ASSERT_TRUE(companion.onLiveJosephStep(live, fast_lio::exportLiveBlock(q), empty));
    EXPECT_TRUE((companion.storage().pLl().array() == fast_lio::exportLiveBlock(model.filter.get_P()).array()).all());
  };
  check_companion(witness.aTop18, witness.qKTop18);

  fast_lio::ImuSpecificForceWindow window;
  window.accumulateSubstep(
    in, fast_lio::ImuSamplePair{}, in.rate, in.specific_force, psd, prediction.phi, prediction.qd);
  window.onDependentUpdate(witness.aTop18 / std::sqrt(2.0), Cov::Identity(), 0.5 * model.scan.window_increment);
  EXPECT_NEAR(window.dependentCovariance()(yaw, yaw), 0.5, 1e-14);
  Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
  h(3) = 1;
  using Scalar = Eigen::Matrix<double, 1, 1>;
  Filter::LinearUpdateStep<1> gravity;
  ASSERT_TRUE(
    model.filter.update_split<1>(1, h, Scalar::Zero(), Scalar::Identity(), window.dependentCovariance(), gravity));
  ASSERT_EQ(gravity.gain(yaw), 0);
  EXPECT_NEAR(model.filter.get_P()(yaw, yaw), 1, 1e-14);
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(model.filter.get_P() - truth).eigenvalues().minCoeff(), -1e-14);
  Cov post_a, post_q;
  const auto record = model.filter.takeLinearSteps(post_a, post_q);
  ASSERT_TRUE(record.exact && record.lidar_closed && record.stepped);
  check_companion(post_a, post_q);
}

TEST(ScanDeskewSplit, BracketedAndHeldEndpointsCarryAcrossScanBoundaries)
{
  fast_lio::ScanImuBoundary stamps;
  for (int i = 2; i <= 20; i += 2)
    stamps.observe(i);
  auto support = stamps.finish(0, 21, 22);
  EXPECT_FALSE(support.continuous);
  EXPECT_TRUE(support.fresh_tail);
  EXPECT_EQ(support.tail_start, 18);
  for (int i = 22; i <= 40; i += 2)
    stamps.observe(i);
  support = stamps.finish(21, 41, 42);
  EXPECT_TRUE(support.continuous);
  EXPECT_TRUE(support.fresh_tail);
  EXPECT_EQ(support.head_end, 24);
  EXPECT_EQ(support.tail_start, 38);
  support = stamps.finish(41, 45, 45);
  EXPECT_FALSE(support.fresh_tail);
  EXPECT_EQ(support.head_end, 45);
  stamps.observe(46);
  stamps.observe(48);
  stamps.observe(50);
  support = stamps.finish(45, 52, 52);
  EXPECT_TRUE(support.fresh_tail);
  EXPECT_EQ(support.tail_start, 46);
  EXPECT_EQ(support.head_end, 46);
}

TEST(ScanDeskewSplit, TwoPredictionsAndOneDeskewReadTheSameBoundaryGyro)
{
  constexpr int yaw = 5;
  constexpr double info = 0x1p54;
  TimedLidar model;
  Cov q = Cov::Zero();
  q(yaw, yaw) = 2;  // two midpoint allocations for the held unit-variance raw source
  Cov initial = Cov::Zero();
  model.filter.change_P(initial);
  model.filter.restartLinearSteps();
  model.filter.restartUpdateTransition();
  model.filter.predict_exact_step(model.filter.get_x(), Cov::Identity(), q);
  model.filter.beginLidarImuSources(q, Cov::Zero(), q, true, true);
  model.filter.predict_exact_step(model.filter.get_x(), Cov::Identity(), q);
  const Cov prior = model.filter.get_P();
  ASSERT_DOUBLE_EQ(prior(yaw, yaw), 4);
  model.scan.process = model.filter.beginLidarImuSources(q, q, q, false, true);
  ASSERT_DOUBLE_EQ(model.scan.process(yaw, yaw), 4);
  model.equations.G(yaw, yaw) = info;
  model.scan.shared(yaw, yaw) = info * info;
  model.scan.tail_shared = model.scan.shared;
  model.scan.has_shared = true;
  model.close();
  const auto & witness = model.filter.clusteredPoseUpdate();
  const double gain = witness.resetGain(yaw, yaw);
  EXPECT_NEAR(gain, 0.8, 1e-14);
  // e^-=-2w, c=w. The score also contains the independent range variance 1/info.
  const auto response = (-2 * witness.aTop18.col(yaw) - witness.resetGain.col(yaw)).eval();
  const Cov truth =
    response * response.transpose() + witness.resetGain.col(yaw) * witness.resetGain.col(yaw).transpose() / info;
  EXPECT_NEAR(truth(yaw, yaw), 1.44, 1e-14);
  EXPECT_NEAR(model.filter.get_P()(yaw, yaw), 1.60, 1e-14);
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(model.filter.get_P() - truth).eigenvalues().minCoeff(), -1e-14);
  EXPECT_LT(1.5, std::pow(2 * (1 - 0.75) + 0.75, 2));  // current-scan-only split fails
  const Cov replay = witness.aTop18 * prior * witness.aTop18.transpose() + witness.qKTop18;
  EXPECT_TRUE((replay.array() == model.filter.get_P().array()).all());
}

TEST(WheelSharedSource, FeedbackIntoTheNextPredictionUsesTheSameRawGyro)
{
  using Scalar = Eigen::Matrix<double, 1, 1>;
  constexpr int yaw = 5, v = 12;
  Filter f;
  Cov initial = Cov::Zero(), q = Cov::Zero();
  initial(v, v) = 1;
  q(yaw, yaw) = 2;
  f.change_P(initial);
  f.predict_exact_step(f.get_x(), Cov::Identity(), q);
  f.noteMeasurementImuStamp(100);
  Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
  h(v) = 1;
  const Scalar rc = Scalar::Ones();
  Filter::LinearUpdateStep<1> step;
  ASSERT_TRUE(f.update_split<1>(1, h, Scalar::Zero(), 2 * rc, q, step, nullptr, nullptr, &rc));
  EXPECT_NEAR(step.gain(v), 1. / 3, 1e-14);
  Eigen::Matrix<double, 23, 2> x = Eigen::Matrix<double, 23, 2>::Zero();
  x(yaw, 0) = -1;
  x(v, 1) = 1;
  x = (step.transition * x).eval();
  x.col(0) -= step.gain;
  x(yaw, 0) -= 1;
  const Cov truth = x * x.transpose(), unbudgeted = f.get_P() + q - truth;
  EXPECT_NEAR(unbudgeted(yaw, yaw) * unbudgeted(v, v) - std::pow(unbudgeted(yaw, v), 2), -2. / 9, 1e-14);
  const Cov feedback = f.consumeSampleFeedbackCrossBudget(100, q);
  f.predict_exact_step(f.get_x(), Cov::Identity(), q + feedback);
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(f.get_P() - truth).eigenvalues().minCoeff(), -1e-13);
  EXPECT_TRUE(f.consumeSampleFeedbackCrossBudget(101, q).isZero(0));
  // This predictor has now consumed all samples on the older side. A fully
  // independent measurement contributes nothing to the next sample budget.
  ASSERT_TRUE(f.update_split<1>(1, h, Scalar::Zero(), rc, Cov::Zero(), step));
  EXPECT_TRUE(f.consumeSampleFeedbackCrossBudget(101, q).isZero(0));
}

TEST(WheelSharedSource, IndependentStrideBiasAtTurnaroundAndConstantRigidLever)
{
  Filter f;
  Cov initial = Cov::Zero();
  f.change_P(initial);
  Filter::PersistentStructure9 s = Filter::PersistentStructure9::Zero();
  s(12, 0) = 1;
  s(13, 6) = 1;
  f.apply_linear_state_transform(Cov::Zero(), Cov::Zero(), &s, nullptr, nullptr, 0.0);
  f.predict_exact_step(f.get_x(), Cov::Identity(), Cov::Zero());
  const Filter::PersistentStructure9 reverse = -s;
  f.apply_linear_state_transform(Cov::Identity(), Cov::Zero(), &reverse, nullptr, nullptr, 1.0);
  EXPECT_DOUBLE_EQ(f.get_P()(12, 12), 0);
  EXPECT_DOUBLE_EQ(f.totalCovariance()(12, 12), 0);
  // At dt = 1.0 s under the 5.0 s Gauss-Markov OU horizon, rho = exp(-1 / 5) and Var(xi(1) - xi(0)) = 2 (1 - rho).
  {
    const double rho_ou = Filter::gaitBiasDecay(1.0);
    Cov truth_ou = Cov::Zero();
    truth_ou(13, 13) = 2 * (1 - rho_ou);
    EXPECT_NEAR(f.totalCovariance()(13, 13), truth_ou(13, 13), 1e-14);
    EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(f.totalCovariance() - truth_ou).eigenvalues().minCoeff(), -1e-13);
  }
  // Beyond the 25.0 s decorrelation cutoff (t = 30.0 s), turnaround stride bias is independent (rho = 0 -> var = 2).
  Filter f_indep;
  f_indep.change_P(initial);
  f_indep.apply_linear_state_transform(Cov::Zero(), Cov::Zero(), &s, nullptr, nullptr, 0.0);
  f_indep.predict_exact_step(f_indep.get_x(), Cov::Identity(), Cov::Zero());
  f_indep.apply_linear_state_transform(Cov::Identity(), Cov::Zero(), &reverse, nullptr, nullptr, 30.0);
  EXPECT_DOUBLE_EQ(f_indep.totalCovariance()(12, 12), 0);
  EXPECT_NEAR(f_indep.totalCovariance()(13, 13), 2.0, 1e-14);

  // The same estimator sees a forward row at t = 0 s then a reversed forward row after turnaround (t = 30 s).
  // Propagate both independent stride errors and the one rigid calibration through its actual gains.
  using Scalar = Eigen::Matrix<double, 1, 1>;
  Filter wheel;
  initial(12, 12) = 1;
  wheel.change_P(initial);
  Eigen::Matrix<double, 23, 4> aug = Eigen::Matrix<double, 23, 4>::Zero();
  aug(12, 0) = 1;
  Eigen::Matrix<double, 1, 9> row = Eigen::Matrix<double, 1, 9>::Zero();
  row(0) = 0.2;
  row(6) = 1;
  for (int scan = 0; scan < 2; ++scan) {
    Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
    h(12) = scan == 0 ? 1 : -1;
    Filter::LinearUpdateStep<1> update;
    const double t_scan = scan == 0 ? 0.0 : 30.0;
    ASSERT_TRUE(
      wheel.update_split<1>(1, h, Scalar::Zero(), Scalar::Zero(), Cov::Zero(), update, nullptr, &row, nullptr, t_scan));
    aug = (update.transition * aug).eval();
    aug.col(1) -= row(0) * update.gain;
    aug.col(2 + scan) -= update.gain;
    const Cov truth = aug * aug.transpose();
    EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(wheel.totalCovariance() - truth).eigenvalues().minCoeff(), -1e-13);
    ASSERT_NE(wheel.calibrationHistory(), nullptr);
    EXPECT_TRUE(wheel.calibrationHistory()->col(7).isApprox(aug.col(1), 1e-13));
  }
}

TEST(WheelSharedSource, TwoMeasurementsAndAnInterveningHalfEndpointReadOneUnitSample)
{
  using Scalar = Eigen::Matrix<double, 1, 1>;
  Filter f;
  Cov p = Cov::Zero();
  p(5, 5) = 0x1p60;
  f.change_P(p);
  f.wheelImuPrior(0, 1);
  f.noteMeasurementImuStamp(1);
  Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
  h(5) = -1;
  const Scalar rc = Scalar::Ones();
  Filter::LinearUpdateStep<1> update;
  ASSERT_TRUE(f.update_split<1>(1, h, Scalar::Zero(), 2 * rc, Cov::Zero(), update, nullptr, nullptr, &rc));
  ASSERT_DOUBLE_EQ(update.gain(5), -1);
  ASSERT_DOUBLE_EQ(f.wheelImuPrior(0, 1)(5, 5), 2);
  Cov q = Cov::Zero();
  q(5, 5) = 0.5;
  const Cov cross = f.consumeSampleFeedbackCrossBudget(1, q);
  f.predict_exact_step(f.get_x(), Cov::Identity(), q + cross);
  h(5) = 1;
  const Scalar second = Scalar::Constant(2.25);
  const Cov d = f.wheelImuPrior(0, 2);
  ASSERT_TRUE(f.update_split<1>(1, h, Scalar::Zero(), 2 * second, d, update, nullptr, nullptr, &second));
  // e=1.5w and c=-1.5w make the second innovation identically zero.
  Cov truth = Cov::Zero();
  truth(5, 5) = 2.25;
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(f.get_P() - truth).eigenvalues().minCoeff(), -1e-13);
  EXPECT_LT(612. / 289, truth(5, 5));
}

TEST(WheelSharedSource, SingularPhysicalReplacementHasBoundedJosephWitness)
{
  Filter f;
  Cov prior = Cov::Identity(), project = Cov::Zero();
  f.change_P(prior);
  Eigen::Vector2d direction(1., std::sqrt(2.));
  direction.normalize();
  project.topLeftCorner<2, 2>() = direction * direction.transpose();
  Filter::PersistentStructure9 s = Filter::PersistentStructure9::Zero();
  s.col(0).head<2>() = direction;
  f.apply_linear_state_transform(project, Cov::Zero(), &s);
  const Cov before_p = f.get_P();
  ASSERT_NE(f.calibrationHistory(), nullptr);
  const Filter::CalibrationHistory before_j = *f.calibrationHistory();
  f.restartLinearSteps();
  f.apply_linear_state_transform(project, Cov::Zero(), &s);
  Cov w, q;
  Filter::CalibrationHistory b_theta;
  const auto record = f.takeLinearSteps(w, q, b_theta);
  ASSERT_TRUE(record.exact && record.stepped && !record.lidar_closed);
  EXPECT_LE(w.cwiseAbs().rowwise().sum().maxCoeff(), 2.0);
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(q).eigenvalues().minCoeff(), -1e-16);
  EXPECT_LT((w * before_p * w.transpose() + q - f.get_P()).cwiseAbs().maxCoeff(), 1e-15);
  EXPECT_LT((w * before_j + b_theta - *f.calibrationHistory()).cwiseAbs().maxCoeff(), 1e-15);
  const Eigen::VectorXd anchor = before_p.col(0);  // a clone of the preceding first coordinate
  EXPECT_LT((w * anchor).cwiseAbs().maxCoeff(), 2.0);
}

TEST(ScanDeskewSplit, AlternatingRollingLidarAndOneSecondWheelWindows)
{
  TimedLidar m;
  using Scalar = Eigen::Matrix<double, 1, 1>;
  constexpr int frames = 30, v = 12, yaw = 5;
  Cov p = Cov::Zero(), q = Cov::Zero();
  p(0, 0) = p(yaw, yaw) = p(v, v) = 1;
  q(0, 0) = q(yaw, yaw) = q(v, v) = 0.001;
  m.filter.change_P(p);
  Eigen::MatrixXd x = Eigen::MatrixXd::Zero(23, 3 + 4 * frames);
  x(0, 0) = x(yaw, 1) = x(v, 2) = 1;
  Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
  h(v) = 1;
  Filter::LinearUpdateStep<1> step;
  for (int i = 0; i < frames; ++i) {
    m.filter.restartLinearSteps();
    m.filter.restartUpdateTransition();
    m.filter.predict_exact_step(m.filter.get_x(), Cov::Identity(), q);
    const int k = 3 + i * 4;
    x(0, k) = x(yaw, k + 1) = x(v, k + 2) = std::sqrt(0.001);
    m.scan.process = m.filter.beginLidarImuSources(q, Cov::Zero(), Cov::Zero(), true, true);
    m.equations.G(2, 2) = 1;
    m.scan.velocity(2, 0) = 1;
    m.scan.shared(2, 2) = 0.001;
    m.scan.has_shared = true;
    m.close();
    const auto & l = m.filter.clusteredPoseUpdate();
    x = (l.aTop18 * x).eval();
    x.col(k + 2) -= l.resetGain.col(2) * std::sqrt(0.001);
    x.col(k + 3) -= l.resetGain.col(2);
    const int count = std::min(10, i + 1);
    const Scalar rc = Scalar::Constant(0.001 / count);
    const Cov d = m.filter.wheelImuPrior((i - 9) * 0.1, i * 0.1);
    ASSERT_TRUE(m.filter.update_split<1>(1, h, Scalar::Zero(), 2 * rc, d, step, nullptr, nullptr, &rc));
    x = (step.transition * x).eval();
    for (int j = 0; j < count; ++j)
      x.col(k + 2 - 4 * j) -= step.gain * (std::sqrt(0.001) / count);
    if ((i + 1) % 10 == 0) {
      auto g = h;
      g.setZero();
      g(4) = 1;
      ASSERT_TRUE(m.filter.update_split<1>(1, g, Scalar::Zero(), Scalar::Identity(), q, step));
      x = (step.transition * x).eval();
    }
    const Cov truth = x * x.transpose();
    EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(m.filter.get_P() - truth).eigenvalues().minCoeff(), -1e-12) << i;
    for (int index : {0, yaw})
      EXPECT_LT(m.filter.get_P()(index, index), 10 * truth(index, index)) << i;
  }
}

TEST(ScanDeskewSplit, ExternalMapUsesCalibratedPriorAfterGapInflation)
{
  TimedLidar m;
  m.filter.setLidarThetaCovariance(Filter::LidarThetaCovariance::Identity());
  m.prior.thetaCov = Eigen::MatrixXd::Identity(Filter::kConsiderThetaCols, Filter::kConsiderThetaCols);
  m.prior.poseTheta = Eigen::MatrixXd::Zero(6, Filter::kConsiderThetaCols);
  m.prior.poseTheta(1, 1) = 1;
  m.prior.liveTheta = Eigen::MatrixXd::Zero(23, Filter::kConsiderThetaCols);
  m.equations.G(1, 1) = 1;
  m.update(Cov::Identity());
  ASSERT_NE(m.filter.calibrationHistory(), nullptr);
  const auto history = *m.filter.calibrationHistory();
  ASSERT_NE(history(1, 1), 0);
  Cov p = m.filter.get_P();
  fast_lio::ImuGapInflation inflation;
  inflation.valid = true;
  inflation.gap_s = 0.25;
  inflation.rot.diagonal().setConstant(0.1);
  ASSERT_TRUE(fast_lio::applyImuGapInflation(p, inflation));
  m.filter.change_P(p);
  bindUnborrowedCalibration(m.scan, m.prior, m.filter.calibrationHistory());
  EXPECT_DOUBLE_EQ(m.prior.liveTheta(1, 1), history(1, 1));
  m.equations.G.setZero();
  m.equations.G(0, 0) = 1;
  m.prior.poseTheta(0, 0) = 1;
  m.close();
  EXPECT_DOUBLE_EQ(m.filter.clusteredPoseUpdate().resetGain(0, 0), 1. / 3);
  EXPECT_DOUBLE_EQ((*m.filter.calibrationHistory())(1, 1), history(1, 1));
}

TEST(ScanDeskewSplit, InformativeRowTimesSetTheGyroKernel)
{
  constexpr int n = 12, yaw = 5;
  using Row = lio_slam_core::ClusterLidarRow<6>;
  std::vector<Row> rows(n);
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(n);
  lio_slam_core::ClusterWoodburySolver<6> solver(n, n, 1);
  for (int scenario = 0; scenario < 3; ++scenario) {
    for (int i = 0; i < n; ++i) {
      rows[i].cluster = i;
      rows[i].diagonalVariance = 0x1p-30;
      rows[i].h.setZero();
      rows[i].h(i % 2 == 0 ? yaw : 0) = 1;
      rows[i].time = i % 2 ? 0.5 : scenario == 0 ? 0 : scenario == 1 ? (i + 1.0) / n : 1;
    }
    TimedLidar model;
    model.equations = solver.solve(rows, planes);
    const auto score = solver.deskewScore(rows, 1, 1, 0);
    model.scan.shared.topLeftCorner<6, 6>() = score.noise;
    model.scan.has_shared = !score.noise.isZero(0);
    model.scan.process(yaw, yaw) = 1;
    model.update(model.scan.process);
    // Direct covariance of the row errors: intersect [t_i,1] with [t_j,1].
    constexpr int informative = n / 2;
    double walk = 0, cross = 0;
    for (int i = 0; i < n; i += 2) {
      cross -= (1.0 - rows[i].time) / informative;
      for (int j = 0; j < n; j += 2)
        walk += (1.0 - std::max(rows[i].time, rows[j].time)) / (informative * informative);
    }
    const double gain = model.filter.clusteredPoseUpdate().resetGain(yaw, yaw);
    const double truth = (1 - gain) * (1 - gain) + gain * gain * (walk + rows[0].diagonalVariance / informative) -
                         2 * (1 - gain) * gain * cross;
    EXPECT_NEAR(score.noise(yaw, yaw) / std::pow(model.equations.G(yaw, yaw), 2), walk, 1e-13);
    EXPECT_GE(model.filter.get_P()(yaw, yaw) + 1e-13, truth);
    if (scenario == 0)
      EXPECT_NEAR(truth, 1, 1e-9);
    if (scenario == 2)
      EXPECT_LT(model.filter.get_P()(yaw, yaw), 1e-9);
  }
}

TEST(ScanDeskewSplit, SignedPointTimeVelocityColumnConditionsHistoricalVelocity)
{
  using Row = lio_slam_core::ClusterLidarRow<6>;
  Row row;
  row.diagonalVariance = 1;
  row.h(2) = 1;
  row.time = 0.25;
  std::vector<Row> rows{row};
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(1);
  lio_slam_core::ClusterWoodburySolver<6> solver(1, 1, 1);
  TimedLidar model;
  model.equations = solver.solve(rows, planes);
  model.scan.velocity.topRows<6>() = solver.deskewScore(rows, 1, 0, 0).velocity;
  Cov prior = Cov::Identity();
  prior(14, 14) = 2;
  prior(14, 17) = prior(17, 14) = 0.4;
  model.update(prior);
  Delta h = Delta::Zero();
  h(2) = 1;
  h(14) = -0.75;
  const Delta cross = prior * h;
  const Cov exact = prior - cross * cross.transpose() / (1 + h.dot(cross));
  EXPECT_LT((model.filter.get_P() - exact).cwiseAbs().maxCoeff(), 1e-13);
}

TEST(ScanDeskewSplit, DroppedSamplesRaiseEarlyRowNoiseAtTheRawSensorAperture)
{
  constexpr double q = 1, aperture = 0.005;
  constexpr int n = 20, yaw = 5;
  std::vector<lio_slam_core::ClusterLidarRow<6>> rows(1);
  rows[0].time = 0;
  rows[0].h(yaw) = 1;
  rows[0].diagonalVariance = 1e-8;
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(1);
  lio_slam_core::ClusterWoodburySolver<6> solver(1, 1, 1);
  for (double dt : {aperture, 0.05}) {
    TimedLidar model;
    const double span = n * dt, sample_var = q / aperture;
    model.scan.gyro_psd = q;
    model.scan.raiseEffectiveSamplePsd(Eigen::Vector3d::Constant(dt * sample_var), Eigen::Vector3d::Zero());
    ASSERT_DOUBLE_EQ(model.scan.gyro_psd, dt == aperture ? q : 10 * q);
    model.equations = solver.solve(rows, planes);
    const auto score = solver.deskewScore(rows, span, model.scan.gyro_psd, 0);
    model.scan.shared.topLeftCorner<6, 6>() = score.noise;
    model.scan.has_shared = true;
    model.scan.process(yaw, yaw) = span * model.scan.gyro_psd;
    model.update(model.scan.process);
    // n midpoint-held intervals have n-1 full raw weights and two half weights.
    // Early row error and prediction error use these same noises with opposite signs.
    const double truth = (n - 0.5) * dt * dt * sample_var;
    const double gain = model.filter.clusteredPoseUpdate().resetGain(yaw, yaw);
    EXPECT_GE(model.filter.get_P()(yaw, yaw), truth + gain * gain * rows[0].diagonalVariance);
    if (dt > aperture)
      EXPECT_NEAR(truth, 9.75, 1e-13);
  }
}

TEST(ScanDeskewSplit, SignedClusterScoresIntegrateBothWhiteNoiseKernels)
{
  using Row = lio_slam_core::ClusterLidarRow<6>;
  std::vector<Row> rows(4);
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(1);
  Eigen::Matrix<double, 4, 6> h;
  h << 1, 0, 1, 2, -1, 0, 0, 1, 1, 0, 1, -2, 1, 1, 0, -1, 0, 1, 0, -1, 1, 1, 2, -1;
  const double times[] = {0.6, 0.2, 1.0, 0.0};
  for (int i = 0; i < 4; ++i) {
    rows[i].h = h.row(i).transpose();
    rows[i].time = times[i];
    rows[i].diagonalVariance = 1;
  }
  lio_slam_core::ClusterWoodburySolver<6> solver(4, 1, 1);
  for (double plane_var : {0.25, 16.0}) {
    planes[0].sigma_plane_sq = plane_var;
    solver.solve(rows, planes);
    constexpr double tail_start = 0.54;
    const auto score = solver.deskewScore(rows, 1, 2, 3, tail_start);
    const Eigen::Matrix4d r = Eigen::Matrix4d::Identity() + plane_var * Eigen::Matrix4d::Ones();
    const Eigen::Matrix<double, 4, 6> weights = r.llt().solve(h);
    Eigen::Matrix4d raw, tail;
    Eigen::Matrix<double, 4, 3> shear;
    for (int i = 0; i < 4; ++i) {
      shear.row(i) = (times[i] - 1) * h.row(i).head<3>();
      for (int j = 0; j < 4; ++j) {
        const auto integral = [&](double start) {
          const double t = std::max({start, times[i], times[j]}), dt = 1 - t;
          const double a = t - times[i], b = t - times[j];
          return 2 * dt * h.row(i).tail<3>().dot(h.row(j).tail<3>()) +
                 3 * dt * (a * b + dt * (a + b) / 2 + dt * dt / 3) * h.row(i).head<3>().dot(h.row(j).head<3>());
        };
        raw(i, j) = integral(0);
        tail(i, j) = integral(tail_start);
      }
    }
    EXPECT_TRUE(score.noise.isApprox(weights.transpose() * raw * weights, 1e-12));
    EXPECT_TRUE(score.tail_noise.isApprox(weights.transpose() * tail * weights, 1e-12));
    EXPECT_TRUE(score.velocity.isApprox(weights.transpose() * shear, 1e-12));
  }
}

// Reference source: wheel-reset-precision-20261110-f62c/output/numerics/test-references.inc.
// Regenerate: /usr/bin/python3 -I -B output/reset_precision_numerics.py refs --out output/numerics
// from /var/tmp/lio-workspaces/wheel-reset-precision-20261110-f62c.
// Reference values of MTK::A_matrix(v) = I + a*hat(v) + b*hat(v)^2, a = (1 - cos t)/t^2,
// b = (t - sin t)/t^3: 60-digit Taylor sums rounded to the nearest double.
// Generated by reset_precision_numerics.py refs; rows are {name, v, A row-major}.
struct JacobianReference
{
  const char * name;
  double v[3];
  double A[9];
};
constexpr JacobianReference kJacobianReferences[] = {
  {"zero", {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}},
  {"t1e-170_sq_underflow",
   {2.672612419124244e-171, -5.345224838248488e-171, 8.017837257372732e-171},
   {1.0,
    -4.008918628686366e-171,
    -2.672612419124244e-171,
    4.008918628686366e-171,
    1.0,
    -1.336306209562122e-171,
    2.672612419124244e-171,
    1.336306209562122e-171,
    1.0}},
  {"t1e-160_sq_subnormal",
   {2.672612419124244e-161, -5.345224838248488e-161, 8.017837257372732e-161},
   {1.0,
    -4.008918628686366e-161,
    -2.672612419124244e-161,
    4.008918628686366e-161,
    1.0,
    -1.336306209562122e-161,
    2.672612419124244e-161,
    1.336306209562122e-161,
    1.0}},
  {"t1e-12",
   {2.672612419124244e-13, -5.345224838248488e-13, 8.017837257372732e-13},
   {1.0,
    -4.008918628686604e-13,
    -2.672612419123887e-13,
    4.0089186286861275e-13,
    1.0,
    -1.3363062095628364e-13,
    2.672612419124601e-13,
    1.3363062095614076e-13,
    1.0}},
  {"t9.9e-12_below_old_cutoff",
   {2.6458862949330014e-12, -5.291772589866003e-12, 7.937658884799003e-12},
   {1.0,
    -3.968829442401835e-12,
    -2.6458862949295012e-12,
    3.968829442397168e-12,
    1.0,
    -1.3229431474735014e-12,
    2.6458862949365016e-12,
    1.3229431474595e-12,
    1.0}},
  {"t1.01e-11_above_old_cutoff",
   {2.699338543315486e-12, -5.398677086630972e-12, 8.098015629946458e-12},
   {1.0,
    -4.049007814975658e-12,
    -2.699338543311843e-12,
    4.0490078149708e-12,
    1.0,
    -1.3496692716650295e-12,
    2.6993385433191292e-12,
    1.3496692716504565e-12,
    1.0}},
  {"t1e-9",
   {2.672612419124244e-10, -5.345224838248488e-10, 8.017837257372733e-10},
   {1.0,
    -4.0089186289244615e-10,
    -2.672612418767101e-10,
    4.008918628448271e-10,
    1.0,
    -1.3363062102764078e-10,
    2.672612419481387e-10,
    1.3363062088478364e-10,
    1.0}},
  {"t1e-8",
   {2.672612419124244e-09, -5.345224838248488e-09, 8.017837257372732e-09},
   {1.0,
    -4.008918631067318e-09,
    -2.6726124155528156e-09,
    4.008918626305413e-09,
    1.0,
    -1.3363062167049792e-09,
    2.6726124226956724e-09,
    1.3363062024192648e-09,
    1.0}},
  {"t1.5e-8",
   {4.008918628686366e-09, -8.017837257372732e-09, 1.2026755886059097e-08},
   {1.0,
    -6.013377948386691e-09,
    -4.008918620650651e-09,
    6.013377937672406e-09,
    1.0,
    -2.0044593304146115e-09,
    4.00891863672208e-09,
    2.0044592982717543e-09,
    1.0}},
  {"t1e-6",
   {2.672612419124244e-07, -5.345224838248488e-07, 8.017837257372732e-07},
   {0.9999999999998452,
    -4.00891886678127e-07,
    -2.672612061981164e-07,
    4.0089183905907937e-07,
    0.999999999999881,
    -1.3363069238477248e-07,
    2.6726127762668786e-07,
    1.3363054952762963e-07,
    0.9999999999999405}},
  {"t9.9e-5",
   {2.6458862949330015e-05, -5.291772589866003e-05, 7.937658884799004e-05},
   {0.9999999984831786,
    -3.968852774872235e-05,
    -2.6458512892005623e-05,
    3.968806103443687e-05,
    0.9999999988332143,
    -1.3230131535288097e-05,
    2.6459212963433853e-05,
    1.322873139243164e-05,
    0.9999999994166071}},
  {"t1.01e-4",
   {2.6993385433154865e-05, -5.398677086630973e-05, 8.09801562994646e-05},
   {0.9999999984212739,
    -4.049032099626462e-05,
    -2.6993021088779852e-05,
    4.04898352343601e-05,
    0.9999999987855952,
    -1.349742134796089e-05,
    2.6993749731636624e-05,
    1.3495964062247348e-05,
    0.9999999993927976}},
  {"t1e-2",
   {0.002672612419124244, -0.005345224838248488, 0.008017837257372732},
   {0.9999845238869046,
    -0.004011266161618705,
    -0.0026690187367139954,
    0.004006504280666267,
    0.9999880952976189,
    -0.0013434378951428182,
    0.002676161558142652,
    0.0013291522522855053,
    0.9999940476488095}},
  {"t1",
   {0.2672612419124244, -0.5345224838248488, 0.8017837257372732},
   {0.8527944858930467,
    -0.39122513208417686,
    -0.21174825002046682,
    0.3459311277435759,
    0.8867649891484974,
    -0.1908003831488603,
    0.27968925653136834,
    0.05491837012705728,
    0.9433824945742487}},
  {"t3",
   {0.8017837257372732, -1.6035674514745464, 2.4053511772118195},
   {0.11510857392329223,
    -0.6679850085111807,
    -0.15035953031521787,
    0.3957107235645013,
    0.3193142876333017,
    -0.5856940494326327,
    0.5587709577352369,
    -0.2311288054074053,
    0.6596571438166509}},
  {"t_pi_minus_1e-6",
   {0.8396256869201151, -1.6792513738402302, 2.518877060760345},
   {0.07142886700213132,
    -0.653288632826458,
    -0.1260020442183491,
    0.367574438057883,
    0.28571451307856255,
    -0.5987151373002526,
    0.5545733363712115,
    -0.2584274470054723,
    0.6428572565392813}},
  {"wc_worst_g2A_epoch1_scan570",
   {1.8691619332039756e-09, -3.276702355545186e-10, -7.63982646569337e-09},
   {1.0,
    3.819913232744606e-09,
    -1.6383512015727144e-10,
    -3.819913232948763e-09,
    1.0,
    -9.34580966184764e-10,
    1.6383511539724716e-10,
    9.345809670192117e-10,
    1.0}},
  {"axis_x_t1e-8", {1e-08, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0, 1.0, -5e-09, 0.0, 5e-09, 1.0}},
  {"axis_z_t2",
   {0.0, 0.0, 2.0},
   {0.45464871341284085, -0.7080734182735712, 0.0, 0.7080734182735712, 0.45464871341284085, 0.0, 0.0, 0.0, 1.0}},
};

Cov correlatedPrior()
{
  // Deterministic dense SPD: manifold/Euclidean and manifold/manifold cross-blocks are nonzero.
  Cov lower = Cov::Identity();
  for (int row = 0; row < lower.rows(); ++row) {
    lower(row, row) = 0.3 + 0.01 * row;
    for (int col = 0; col < row; ++col) {
      lower(row, col) = 0.035 * std::sin(1.0 + row + 2.0 * col);
    }
  }
  return lower * lower.transpose();
}

state_ikfom initialState()
{
  state_ikfom state;
  state.rot = SO3(Eigen::AngleAxisd(0.4, Eigen::Vector3d(1.0, -2.0, 3.0).normalized()).toRotationMatrix());
  state.offset_R_L_I = SO3(Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitY()).toRotationMatrix());
  state.grav = S2(Eigen::Vector3d(2.0, -1.0, -9.0));
  return state;
}

Cov numericalReset(const state_ikfom & before, const Delta & correction)
{
  // G = d [ (before boxplus (correction + error)) boxminus (before boxplus correction) ] / d error.
  // This oracle uses only the manifold operations, not the production analytic Jacobians.
  constexpr double kStep = 1e-6;
  state_ikfom after = before;
  after.boxplus(correction);
  Cov reset;
  for (int col = 0; col < reset.cols(); ++col) {
    Delta plus = correction;
    Delta minus = correction;
    plus(col) += kStep;
    minus(col) -= kStep;
    state_ikfom plus_state = before;
    state_ikfom minus_state = before;
    plus_state.boxplus(plus);
    minus_state.boxplus(minus);
    Delta plus_error;
    Delta minus_error;
    plus_state.boxminus(plus_error, after);
    minus_state.boxminus(minus_error, after);
    reset.col(col) = (plus_error - minus_error) / (2.0 * kStep);
  }
  return reset;
}

void checkUpdate(const Observation & H, const Eigen::VectorXd & residual, bool expect_reset)
{
  Filter filter;
  state_ikfom before = initialState();
  filter.change_x(before);
  Cov prior = correlatedPrior();
  filter.change_P(prior);
  const Eigen::VectorXd noise = Eigen::VectorXd::Constant(H.rows(), 0.05);
  const Eigen::MatrixXd innovation = H * prior * H.transpose() + noise.asDiagonal().toDenseMatrix();
  const Eigen::MatrixXd gain = innovation.ldlt().solve(H * prior).transpose();
  const Delta correction = gain * residual;
  const Cov conditioned = prior - gain * H * prior;
  const Cov reset = numericalReset(before, correction);
  const Cov expected = reset * conditioned * reset.transpose();
  if (expect_reset) {
    ASSERT_GT((expected - conditioned).norm(), 1e-4);  // fails the former no-reset implementation
  }

  Filter::UpdateDiagnostics diagnostics;
  filter.update_simple(H, residual, noise, &diagnostics);
  state_ikfom expected_state = before;
  expected_state.boxplus(correction);
  Delta state_error;
  filter.get_x().boxminus(state_error, expected_state);
  EXPECT_LT(state_error.norm(), 1e-12);  // the fix must not change the mean update
  EXPECT_LT((filter.get_P() - expected).norm(), 2e-9);
  EXPECT_LT((filter.get_P() - filter.get_P().transpose()).norm(), 1e-12);
  EXPECT_LT((diagnostics.covariance_diag_after - expected.diagonal()).norm(), 2e-9);
  EXPECT_LT((diagnostics.last_dx - correction).norm(), 1e-12);
  Eigen::SelfAdjointEigenSolver<Cov> eigen(filter.get_P());
  ASSERT_EQ(eigen.info(), Eigen::Success);
  EXPECT_GT(eigen.eigenvalues().minCoeff(), 0.0);
}

constexpr int kGravity = 21;

// Planes seen from a body, as the lidar model hands them to the iterated update: row k is the distance of the
// body's point k, carried by the pose, from plane k, and is zero at the pose the planes were measured from. The
// rows turn with the attitude, so the update takes more than one step to that pose, and what the prior ties to
// the pose, the gravity direction with it, moves at every step. Reduced, the rows come as the normal equations
// of the pose instead.
struct PlaneScene
{
  static constexpr double kRowVariance = 0.01;  // m^2
  Filter filter;
  std::vector<Eigen::Vector3d> normals, points;
  std::vector<double> offsets;
  bool reduced = false;
  lio_slam_core::SaturatedLidarNormalEquations<6> equations;
  // The state of every evaluation, and the last one's rows over the filter's coordinates.
  std::vector<state_ikfom> evaluatedAt;
  Observation rows;

  PlaneScene(const state_ikfom & measuredFrom, bool reduce) : reduced(reduce)
  {
    const Eigen::Matrix3d rot = measuredFrom.rot.toRotationMatrix();
    for (int axis = 0; axis < 3; ++axis) {
      for (int k = 0; k < 3; ++k) {
        normals.push_back(Eigen::Vector3d::Unit(axis));
        points.emplace_back(
          std::cos(1.0 + 2.0 * axis + k), std::sin(0.5 + axis + 3.0 * k), std::cos(2.0 + 3.0 * axis - k));
        offsets.push_back(-normals.back().dot(rot * points.back() + measuredFrom.pos));
      }
    }
    // Two evaluations, and the update closes at the second whatever its step.
    std::array<double, state_ikfom::DOF> limit;
    limit.fill(0.0);
    filter.init_dyn_share_context(
      nullptr,
      nullptr,
      nullptr,
      [](void * self, state_ikfom & state, esekfom::dyn_share_datastruct<double> & data) {
        static_cast<PlaneScene *>(self)->evaluate(state, data);
      },
      this,
      1,
      limit.data());
  }
  PlaneScene(const PlaneScene &) = delete;
  PlaneScene & operator=(const PlaneScene &) = delete;

  void evaluate(const state_ikfom & state, esekfom::dyn_share_datastruct<double> & data)
  {
    const Eigen::Matrix3d rot = state.rot.toRotationMatrix();
    const auto count = static_cast<Eigen::Index>(points.size());
    data.h_x = Eigen::MatrixXd::Zero(count, 12);
    data.h.resize(count);
    for (Eigen::Index k = 0; k < count; ++k) {
      const auto i = static_cast<std::size_t>(k);
      data.h_x.block<1, 3>(k, 0) = normals[i].transpose();
      data.h_x.block<1, 3>(k, 3) = points[i].cross(rot.transpose() * normals[i]).transpose();
      data.h(k) = -(normals[i].dot(rot * points[i] + state.pos) + offsets[i]);
    }
    if (reduced) {
      const Eigen::Matrix<double, Eigen::Dynamic, 6> pose = data.h_x.leftCols<6>();
      equations.G = pose.transpose() * pose / kRowVariance;
      equations.b = pose.transpose() * data.h / kRowVariance;
      data.pose_equations = &equations;
    }
    evaluatedAt.push_back(state);
    rows = Observation::Zero(count, state_ikfom::DOF);
    rows.leftCols<12>() = data.h_x;
  }
};

// The iterated update's covariance against the Kalman update written out where its last step was taken: the
// prior carried to the tangent of the state that step corrects, conditioned on the rows of that state, and
// reset over the step from that state. The carry and the reset are the derivatives of the manifold's own
// operations, taken numerically.
void checkIteratedUpdate(bool reduced)
{
  state_ikfom start = initialState();
  Delta apart = Delta::Zero();
  apart.segment<3>(0) << 0.4, -0.3, 0.2;
  apart.segment<3>(3) << 0.3, -0.2, 0.35;
  state_ikfom measuredFrom = start;
  measuredFrom.boxplus(apart);
  PlaneScene scene(measuredFrom, reduced);
  scene.filter.change_x(start);
  Cov prior = correlatedPrior();
  scene.filter.change_P(prior);

  double solveTime = 0.0;
  Filter::UpdateDiagnostics diagnostics;
  scene.filter.update_iterated_dyn_share_modified(PlaneScene::kRowVariance, solveTime, &diagnostics);
  ASSERT_EQ(scene.evaluatedAt.size(), 2U);
  const state_ikfom & corrected = scene.evaluatedAt.back();
  Delta moved;
  corrected.boxminus(moved, start);
  const Delta step = diagnostics.last_dx;

  const Cov carry = numericalReset(start, moved);
  const Cov atStep = carry * prior * carry.transpose();
  const Observation & H = scene.rows;
  const Eigen::MatrixXd innovation =
    H * atStep * H.transpose() + PlaneScene::kRowVariance * Eigen::MatrixXd::Identity(H.rows(), H.rows());
  const Eigen::MatrixXd gain = innovation.ldlt().solve(H * atStep).transpose();
  const Cov conditioned = atStep - gain * H * atStep;
  const Cov reset = numericalReset(corrected, step);
  const Cov expected = reset * conditioned * reset.transpose();

  // The first step moved the gravity direction and the second moves it again. A reset whose direction block
  // starts from the propagated state, as the update once took it, gives another covariance.
  Cov fromPropagated = reset;
  Eigen::Matrix<double, 2, 3> Nx;
  Eigen::Matrix<double, 3, 2> Mx;
  state_ikfom after = scene.filter.get_x();
  const MTK::vect<2, double> turned = step.segment<2>(kGravity);
  after.S2_Nx_yy(Nx, kGravity);
  start.S2_Mx(Mx, turned, kGravity);
  fromPropagated.block<2, 2>(kGravity, kGravity) = Nx * Mx;
  ASSERT_GT(turned.norm(), 1e-4);
  ASSERT_GT((fromPropagated * conditioned * fromPropagated.transpose() - expected).norm(), 1e-4);

  EXPECT_LT((scene.filter.get_P() - expected).norm(), 2e-9);
  EXPECT_LT((scene.filter.get_P() - scene.filter.get_P().transpose()).norm(), 1e-12);
  EXPECT_LT((diagnostics.covariance_diag_after - expected.diagonal()).norm(), 2e-9);
}
}  // namespace

TEST(SimpleUpdateTangent, RotationJacobianMatchesTheHighPrecisionReference)
{
  constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
  for (const auto & reference : kJacobianReferences) {
    SCOPED_TRACE(reference.name);
    const MTK::vect<3, double> v(reference.v);
    const Eigen::Matrix3d actual = MTK::A_matrix(v);
    const bool zero = reference.v[0] == 0.0 && reference.v[1] == 0.0 && reference.v[2] == 0.0;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        const double expected = reference.A[3 * row + col];
        if (zero) {
          EXPECT_EQ(actual(row, col), expected) << "row=" << row << " col=" << col;
        } else {
          EXPECT_NEAR(actual(row, col), expected, 4 * kEpsilon + 16 * kEpsilon * std::abs(expected))
            << "row=" << row << " col=" << col;
        }
      }
    }
  }
}

TEST(SimpleUpdateTangent, RotationJacobianKeepsItsFirstOrderTermAtSmallAngles)
{
  const Eigen::Vector3d direction = Eigen::Vector3d(1.0, -2.0, 3.0).normalized();
  const std::array<Eigen::Vector3d, 6> corrections = {
    1e-12 * direction,
    1e-9 * direction,
    1e-8 * direction,
    1e-6 * direction,
    1e-4 * direction,
    Eigen::Vector3d(1.8691619332039756e-09, -3.276702355545186e-10, -7.63982646569337e-09)};
  constexpr double kTolerance = 8 * std::numeric_limits<double>::epsilon();
  constexpr std::array<int, 3> kRows = {2, 0, 1};
  constexpr std::array<int, 3> kCols = {1, 2, 0};
  for (const auto & correction : corrections) {
    const MTK::vect<3, double> v(correction);
    const Eigen::Matrix3d actual = MTK::A_matrix(v);
    const double lower = 0.5 - correction.squaredNorm() / 24 - kTolerance;
    for (int component = 0; component < 3; ++component) {
      const int row = kRows[component];
      const int col = kCols[component];
      const double coefficient = (actual(row, col) - actual(col, row)) / (2 * v[component]);
      EXPECT_GE(coefficient, lower) << "v=" << correction.transpose() << " component=" << component;
      EXPECT_LE(coefficient, 0.5 + kTolerance) << "v=" << correction.transpose() << " component=" << component;
    }
  }
}

TEST(SimpleUpdateTangent, GravityInjectionDerivativeMatchesRetractionAtFiniteCorrections)
{
  const std::array<Eigen::Vector3d, 3> directions = {
    Eigen::Vector3d(2.0, -1.0, -9.0), Eigen::Vector3d(0.0, 0.0, -9.81), Eigen::Vector3d(0.0, 0.0, 9.81)};
  const std::array<Eigen::Vector2d, 4> corrections = {
    Eigen::Vector2d::Zero(), Eigen::Vector2d(1e-9, -2e-9), Eigen::Vector2d(0.2, -0.3), Eigen::Vector2d(-0.15, 0.24)};
  constexpr double kStep = 1e-6;
  for (const auto & direction : directions) {
    for (const auto & correction : corrections) {
      S2 gravity(direction);
      Eigen::Matrix<double, 3, 2> analytic;
      gravity.S2_Mx(analytic, correction);
      Eigen::Matrix<double, 3, 2> numerical;
      for (int col = 0; col < numerical.cols(); ++col) {
        Eigen::Vector2d plus_delta = correction;
        Eigen::Vector2d minus_delta = correction;
        plus_delta(col) += kStep;
        minus_delta(col) -= kStep;
        S2 plus = gravity;
        S2 minus = gravity;
        plus.boxplus(plus_delta);
        minus.boxplus(minus_delta);
        numerical.col(col) = (plus.get_vect() - minus.get_vect()) / (2.0 * kStep);
      }
      EXPECT_LT((analytic - numerical).norm(), 2e-8)
        << "direction=" << direction.transpose() << " correction=" << correction.transpose();
    }
  }
}

TEST(SimpleUpdateTangent, BothRotationsGravityAndCrossCovariancesFollowTheNewTangent)
{
  Observation H = Observation::Zero(8, state_ikfom::DOF);
  H.block<3, 3>(0, 3).setIdentity();
  H.block<3, 3>(3, 6).setIdentity();
  H.block<2, 2>(6, 21).setIdentity();
  Eigen::VectorXd residual(8);
  residual << 0.25, -0.18, 0.12, -0.2, 0.15, 0.3, 0.18, -0.22;
  checkUpdate(H, residual, true);
}

TEST(SimpleUpdateTangent, EuclideanObservationStillTransportsCorrelatedRotationAndGravity)
{
  Observation H = Observation::Zero(3, state_ikfom::DOF);
  H.block<3, 3>(0, 12).setIdentity();
  const Eigen::Vector3d residual(1.2, -0.8, 0.6);
  checkUpdate(H, residual, true);
}

TEST(SimpleUpdateTangent, ZeroCorrectionPreservesTheOrdinaryConditionalCovariance)
{
  Observation H = Observation::Identity(state_ikfom::DOF, state_ikfom::DOF);
  checkUpdate(H, Eigen::VectorXd::Zero(state_ikfom::DOF), false);
}

TEST(SimpleUpdateTangent, RepeatedUpdatesRemainFiniteSymmetricAndPositive)
{
  Filter filter;
  state_ikfom state = initialState();
  filter.change_x(state);
  Cov prior = correlatedPrior();
  filter.change_P(prior);
  const Observation H = Observation::Identity(state_ikfom::DOF, state_ikfom::DOF);
  const Eigen::VectorXd noise = Eigen::VectorXd::Constant(state_ikfom::DOF, 0.05);
  for (int cycle = 0; cycle < 80; ++cycle) {
    Eigen::VectorXd residual = Eigen::VectorXd::Zero(state_ikfom::DOF);
    residual.segment<3>(3) << 0.1, 0.08 * std::sin(cycle), -0.07;
    residual.segment<3>(6) << -0.04, 0.06, 0.05 * std::cos(cycle);
    residual.tail<2>() << 0.07, -0.09;
    filter.update_simple(H, residual, noise);
    const Cov covariance = filter.get_P();
    ASSERT_TRUE(covariance.allFinite()) << cycle;
    EXPECT_LT((covariance - covariance.transpose()).norm(), 1e-12) << cycle;
    Eigen::SelfAdjointEigenSolver<Cov> eigen(covariance);
    ASSERT_EQ(eigen.info(), Eigen::Success);
    ASSERT_GT(eigen.eigenvalues().minCoeff(), 0.0) << cycle;
  }
}

// The update's last step leaves the state the step before it reached, not the propagated one: the covariance is
// reset over that step from there. Both forms of the lidar's rows close the same way.
TEST(IteratedUpdateTangent, RowsCloseInTheTangentTheLastStepLeavesTheIterateFor)
{
  checkIteratedUpdate(false);
}

TEST(IteratedUpdateTangent, ReducedEquationsCloseInTheTangentTheLastStepLeavesTheIterateFor)
{
  checkIteratedUpdate(true);
}

namespace
{
#if defined(__GNUC__) || defined(__clang__)
#define ROUTE_A_TEST_NOINLINE __attribute__((noinline))
#else
#define ROUTE_A_TEST_NOINLINE
#endif

constexpr double kRefGravityMps2 = 9.81;

ROUTE_A_TEST_NOINLINE Eigen::MatrixXd matMul(const Eigen::Ref<const Eigen::MatrixXd> & a,
                                             const Eigen::Ref<const Eigen::MatrixXd> & b)
{
  return a * b;
}

ROUTE_A_TEST_NOINLINE Cov outerGram23(const Eigen::Ref<const Eigen::MatrixXd> & e)
{
  return (e * e.transpose()).topLeftCorner<23, 23>();
}

ROUTE_A_TEST_NOINLINE double minEigenvalue23(const Cov & m)
{
  return Eigen::SelfAdjointEigenSolver<Cov>(m).eigenvalues().minCoeff();
}

ROUTE_A_TEST_NOINLINE bool hasTinyPositiveEigenvalue23(const Cov & m)
{
  const Eigen::SelfAdjointEigenSolver<Cov> eig(m);
  if (eig.info() != Eigen::Success) {
    return false;
  }
  for (int i = 0; i < eig.eigenvalues().size(); ++i) {
    const double val = eig.eigenvalues()(i);
    if (val > 0.0 && val < 1e-14) {
      return true;
    }
  }
  return false;
}

ROUTE_A_TEST_NOINLINE Eigen::Matrix3d lowerChol3(const Eigen::Matrix3d & m)
{
  return m.llt().matrixL();
}

ROUTE_A_TEST_NOINLINE fast_lio::fe::CompanionConfig make13DCompanionConfig()
{
  namespace fe = fast_lio::fe;
  fe::CompanionConfig cfg;
  cfg.mapInsertionMode = fe::MapInsertionPoseMode::kMainFilterPose;
  cfg.thetaCols = static_cast<std::uint16_t>(fast_lio::kConsiderThetaCols);

  fe::ThetaColumnGroup lidar_ext;
  lidar_ext.kind = fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic;
  lidar_ext.headIndex = 1;
  lidar_ext.colOffset = 0;
  lidar_ext.colDim = 6;
  lidar_ext.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic);
  lidar_ext.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(lidar_ext);

  fe::ThetaColumnGroup lidar_tau;
  lidar_tau.kind = fe::ThetaGroupKind::kHeadTimeOffset;
  lidar_tau.headIndex = 1;
  lidar_tau.colOffset = 6;
  lidar_tau.colDim = 1;
  lidar_tau.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kHeadTimeOffset);
  lidar_tau.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(lidar_tau);

  fe::ThetaColumnGroup wheel_rigid;
  wheel_rigid.kind = fe::ThetaGroupKind::kWheelRigidExtrinsic;
  wheel_rigid.headIndex = 0;
  wheel_rigid.colOffset = 7;
  wheel_rigid.colDim = 6;
  wheel_rigid.calibrationRef = fe::makeUnitWheelCalibrationRef();
  wheel_rigid.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(wheel_rigid);
  return cfg;
}

ROUTE_A_TEST_NOINLINE Eigen::Matrix3d makeSkew3(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

ROUTE_A_TEST_NOINLINE Eigen::Matrix3d expSO3(const Eigen::Vector3d & phi)
{
  const double angle = phi.norm();
  if (angle <= 0.0) {
    return Eigen::Matrix3d::Identity();
  }
  return Eigen::AngleAxisd(angle, phi / angle).toRotationMatrix();
}

ROUTE_A_TEST_NOINLINE Eigen::Matrix3d rightJacobianSO3(const Eigen::Vector3d & phi)
{
  return MTK::A_matrix(MTK::vect<3, double>(phi)).transpose();
}

ROUTE_A_TEST_NOINLINE Eigen::Matrix<double, 2, 23>
makeGravityClosureRows(const fast_lio::SpecificForceClosure & closure, const state_ikfom & state)
{
  const fast_lio::StationaryGravityRows dir = fast_lio::specificForceRows(state, closure.bias_map);
  Eigen::Matrix<double, 2, 23> rows = closure.basis.transpose() * dir.jacobian;
  rows.middleCols<3>(15) += closure.gyro_bias_rows;
  return rows;
}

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

// Oracle 6: 30-frame cross-scan shared boundary sample (2 * shared_noise) + dual horizon isolation
// (0.1 s LiDAR deskew vs 1.0 s wheel slip) + non-bracketed extrapolated tail + 10-frame gravity closures.
TEST(RouteAOracles, Oracle6CrossScanSharedSampleDualHorizonAndExtrapolatedTail30Frames)
{
  runOracle6DualHorizon30Frames();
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
