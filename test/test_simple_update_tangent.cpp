#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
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
#include "ikfom_esekf_extern.hpp"
#include "imu_exact_discretization.hpp"
#include "imu_gap_prior.hpp"
#include "imu_specific_force_window.hpp"
#include "scan_coherent_pose_noise.hpp"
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

TEST(WheelMeasurement, StandstillSmoothlyContractsVarianceAndGaitBiasWithoutGainCancellation)
{
  fast_lio::WheelModelParams params;
  params.variances_from_topic = false;
  params.speed_scale = 1.0;
  params.sigma_vx_floor = 0.075;
  params.sigma_vy = 0.15;
  params.sigma_vz = 0.12;
  params.edge_sigma = 0.045;
  params.sigma_lever = 0.04;
  params.sigma_mount = 0.005;
  params.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  params.motion_speed_thresh = 0.05;
  params.sigma_still = 0.05 / 3.0;

  fast_lio::WheelAngularEndpoint endpoint;
  endpoint.status = fast_lio::WheelAngularStatus::kValid;
  endpoint.raw = Eigen::Vector3d::Zero();
  endpoint.covariance = 1.0e-6 * Eigen::Matrix3d::Identity();
  endpoint.t0 = 0.095;
  endpoint.t1 = 0.100;
  endpoint.weights = Eigen::Vector2d(0.0, 1.0);

  const auto makeFit = [&](double speed) {
    fast_lio::WheelFit fit;
    fit.samples = 5;
    fit.v = speed;
    fit.residual_rms = 0.0;
    fit.sample_max_vx = params.sigma_vx_floor * params.sigma_vx_floor;
    fit.endpoint_bound_vx = fit.sample_max_vx;
    fit.sample_max_lat = params.sigma_vy * params.sigma_vy;
    fit.endpoint_bound_lat = fit.sample_max_lat;
    fit.lateral_observed = true;
    fit.fit_order = 1;
    fit.c_l1 = 1.0;
    fit.c_l2_sq = 0.2;
    return fit;
  };

  const std::array<double, 4> speeds = {0.0, 0.01, 0.05, 0.5};
  double prevVarVy = -1.0;
  double prevXiNorm = -1.0;
  for (std::size_t idx = 0; idx < speeds.size(); ++idx) {
    const double v = speeds[idx];
    const fast_lio::WheelFit fit = makeFit(v);
    const auto m = fast_lio::wheelMeasurement(fit,
                                              std::nullopt,
                                              Eigen::Matrix3d::Identity(),
                                              Eigen::Vector3d(v, 0.0, 0.0),
                                              Eigen::Vector3d::Zero(),
                                              endpoint,
                                              Eigen::Matrix3d::Identity(),
                                              params);
    ASSERT_TRUE(m.has_value()) << "v=" << v;
    const double xiNorm = m->structure.rightCols<3>().norm();
    if (idx == 0) {
      EXPECT_LT(m->noise.var_vy, 5.0e-4);
      EXPECT_DOUBLE_EQ(xiNorm, 0.0);
    } else {
      EXPECT_GT(m->noise.var_vy, prevVarVy) << "v=" << v;
      EXPECT_GT(xiNorm, prevXiNorm) << "v=" << v;
    }
    prevVarVy = m->noise.var_vy;
    prevXiNorm = xiNorm;
  }

  // Verify continuity across the 0.05 m/s excitation knee.
  const auto mMinus = fast_lio::wheelMeasurement(makeFit(0.0499),
                                                 std::nullopt,
                                                 Eigen::Matrix3d::Identity(),
                                                 Eigen::Vector3d(0.0499, 0.0, 0.0),
                                                 Eigen::Vector3d::Zero(),
                                                 endpoint,
                                                 Eigen::Matrix3d::Identity(),
                                                 params);
  const auto mPlus = fast_lio::wheelMeasurement(makeFit(0.0501),
                                                std::nullopt,
                                                Eigen::Matrix3d::Identity(),
                                                Eigen::Vector3d(0.0501, 0.0, 0.0),
                                                Eigen::Vector3d::Zero(),
                                                endpoint,
                                                Eigen::Matrix3d::Identity(),
                                                params);
  ASSERT_TRUE(mMinus.has_value() && mPlus.has_value());
  EXPECT_LT(std::abs(mPlus->noise.var_vy - mMinus->noise.var_vy), 5.0e-4);
  EXPECT_LT((mPlus->structure.rightCols<3>() - mMinus->structure.rightCols<3>()).norm(), 2.0e-3);

  // Run 20 walking scans (pre-charging xi_cross_) followed by 200 parked scans with a persistent far-point
  // LiDAR deskew perturbation trying to pull body velocity away from zero.
  constexpr int kPosIdx = decltype(state_ikfom::pos)::IDX;
  constexpr int kRotIdx = decltype(state_ikfom::rot)::IDX;
  constexpr int kVelIdx = decltype(state_ikfom::vel)::IDX;
  Filter kf;
  state_ikfom st;
  kf.change_x(st);
  Cov P0 = Cov::Zero();
  P0.diagonal().segment<3>(kPosIdx).setConstant(1.0e-4);
  P0.diagonal().segment<3>(kRotIdx).setConstant(2.5e-5);
  P0.diagonal().segment<6>(6).setConstant(1.0e-6);
  P0.diagonal().segment<3>(kVelIdx).setConstant(1.0e-2);
  P0.diagonal().segment<3>(15).setConstant(1.0e-6);
  P0.diagonal().segment<3>(18).setConstant(4.0e-5);
  P0.diagonal().tail<2>().setConstant(5.0e-7);
  kf.change_P(P0);

  fast_lio::ImuContinuousPsd psd;
  psd.gyr = Eigen::Vector3d::Constant(2.85e-7);
  psd.acc = Eigen::Vector3d::Constant(2.3e-5);
  psd.b_gyr = Eigen::Vector3d::Constant(2.0e-10);
  psd.b_acc = Eigen::Vector3d::Constant(3.0e-9);

  double nowSec = 0.0;
  for (int walk = 0; walk < 20; ++walk) {
    nowSec += 0.1;
    const fast_lio::WheelFit fit = makeFit(0.8);
    const auto m = fast_lio::wheelMeasurement(fit,
                                              std::nullopt,
                                              kf.get_x().rot.toRotationMatrix(),
                                              kf.get_x().vel,
                                              kf.get_x().bg,
                                              endpoint,
                                              Eigen::Matrix3d::Identity(),
                                              params);
    ASSERT_TRUE(m.has_value());
    const auto rows = fast_lio::wheelSplitRows(*m, fit, params, 0.0, 0.0);
    Filter::LinearUpdateStep<3> corr;
    const double gamma =
      kf.optimalSplitGamma<3>(rows.rows, rows.h, rows.own, rows.shared, Cov::Zero(), &rows.persistent, nowSec);
    ASSERT_TRUE(kf.update_split<3>(rows.rows,
                                   rows.h,
                                   rows.residual,
                                   rows.own + (1.0 + 1.0 / gamma) * rows.shared,
                                   Cov::Zero(),
                                   corr,
                                   nullptr,
                                   &rows.persistent,
                                   &rows.shared,
                                   nowSec));
  }
  ASSERT_GT(kf.gaitBiasCross().middleRows<3>(kVelIdx).norm(), 1.0e-2);

  state_ikfom parkedStart = kf.get_x();
  parkedStart.vel.setZero();
  kf.set_velocity(Eigen::Vector3d::Zero());

  for (int scan = 0; scan < 200; ++scan) {
    const double tBeg = nowSec;
    nowSec += 0.1;
    fast_lio::ImuStepInput in;
    in.h = 0.1;
    in.rotation = kf.get_x().rot.toRotationMatrix();
    in.specific_force = Eigen::Vector3d(0.0, 0.0, fast_lio::G_m_s2);
    S2 gDir = kf.get_x().grav;
    const Eigen::Vector2d zero2 = Eigen::Vector2d::Zero();
    gDir.S2_Mx(in.gravity_tangent, zero2);
    const fast_lio::ExactImuStep23 disc = fast_lio::computeExactImuDiscretization(in, psd);
    kf.predict_exact_imu_step(kf.get_x().pos, kf.get_x().rot, kf.get_x().vel, disc.phi, disc.qd, 0.1);

    // Far-point LiDAR deskew measurement coupling pose + 0.05 s intra-scan velocity shear with a persistent bias.
    Eigen::Matrix<double, 3, state_ikfom::DOF> hDeskew = Eigen::Matrix<double, 3, state_ikfom::DOF>::Zero();
    hDeskew.block<3, 3>(0, kPosIdx).setIdentity();
    hDeskew.block<3, 3>(0, kVelIdx) = 0.05 * Eigen::Matrix3d::Identity();
    const Eigen::Vector3d rDeskew = Eigen::Vector3d(0.008, -0.012, 0.004) - (kf.get_x().pos + 0.05 * kf.get_x().vel);
    kf.update_simple(hDeskew, rDeskew, Eigen::Vector3d::Constant(4.0e-4));

    const fast_lio::WheelFit stillFit = makeFit(0.0);
    const auto m = fast_lio::wheelMeasurement(stillFit,
                                              std::nullopt,
                                              kf.get_x().rot.toRotationMatrix(),
                                              kf.get_x().vel,
                                              kf.get_x().bg,
                                              endpoint,
                                              Eigen::Matrix3d::Identity(),
                                              params);
    ASSERT_TRUE(m.has_value());
    const auto rows = fast_lio::wheelSplitRows(*m, stillFit, params, 0.0, 0.0);
    const Cov & recent = kf.wheelImuPrior(tBeg + 0.095, nowSec);
    const double gamma =
      kf.optimalSplitGamma<3>(rows.rows, rows.h, rows.own, rows.shared, recent, &rows.persistent, nowSec);
    Filter::LinearUpdateStep<3> corr;
    ASSERT_TRUE(kf.update_split<3>(rows.rows,
                                   rows.h,
                                   rows.residual,
                                   rows.own + (1.0 + 1.0 / gamma) * rows.shared,
                                   gamma * recent,
                                   corr,
                                   nullptr,
                                   &rows.persistent,
                                   &rows.shared,
                                   nowSec));

    const double maxVelVar = kf.get_P().block<3, 3>(kVelIdx, kVelIdx).diagonal().maxCoeff();
    EXPECT_LT(maxVelVar, 5.0e-4) << "parked scan=" << scan;
    EXPECT_LT(kf.get_x().vel.norm(), 0.05) << "parked scan=" << scan;
  }
}

TEST(ScanDeskewSplit, OptimalClusteredGammaDominatesAdversarialWalkingFactorGramAndMatchesCompanion)
{
  namespace fe = fast_lio::fe;
  constexpr int kScans = 120;
  constexpr int kSubsteps = 5;
  constexpr double kDt = 0.02;
  constexpr double kScanDt = kSubsteps * kDt;
  constexpr int kPosIdx = decltype(state_ikfom::pos)::IDX;
  constexpr int kRotIdx = decltype(state_ikfom::rot)::IDX;
  constexpr int kVelIdx = decltype(state_ikfom::vel)::IDX;
  constexpr int kBgIdx = decltype(state_ikfom::bg)::IDX;
  constexpr int kBaIdx = decltype(state_ikfom::ba)::IDX;
  constexpr int kGravIdx = decltype(state_ikfom::grav)::IDX;

  fast_lio::ImuContinuousPsd psd;
  psd.gyr = Eigen::Vector3d::Constant(2.85e-7);
  psd.acc = Eigen::Vector3d::Constant(2.30e-5);
  psd.b_gyr = Eigen::Vector3d::Constant(2.0e-10);
  psd.b_acc = Eigen::Vector3d::Constant(3.0e-9);
  const fast_lio::ImuContinuousPsd walks{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), psd.b_gyr, psd.b_acc};
  const Eigen::Matrix3d gyroSampleCov = fast_lio::nominalReadingCovariance(psd.gyr, kDt);
  const Eigen::Matrix3d forceSampleCov = fast_lio::nominalReadingCovariance(psd.acc, kDt);
  const double sigmaGyr = std::sqrt(gyroSampleCov(0, 0));
  const double sigmaAcc = std::sqrt(forceSampleCov(0, 0));
  const Eigen::Vector3d worldG(0.0, 0.0, -fast_lio::G_m_s2);

  const auto polarFactor = [](const Eigen::MatrixXd & m) -> Eigen::MatrixXd {
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(m, Eigen::ComputeThinU | Eigen::ComputeThinV);
    return svd.matrixU() * svd.matrixV().transpose();
  };
  const auto psdSquareRoot = [](const Eigen::MatrixXd & m) -> Eigen::MatrixXd {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(0.5 * (m + m.transpose()));
    return eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
           eig.eigenvectors().transpose();
  };
  const auto leastEig = [](const Cov & m) -> double {
    return Eigen::SelfAdjointEigenSolver<Cov>(0.5 * (m + m.transpose()), Eigen::EigenvaluesOnly)
      .eigenvalues()
      .minCoeff();
  };
  const auto velWorldAt = [](double t) -> Eigen::Vector3d {
    return Eigen::Vector3d(0.85 + 0.35 * std::sin(1.25 * t), 0.25 * std::cos(1.05 * t), 0.16 * std::sin(1.45 * t));
  };

  Cov p0 = Cov::Zero();
  p0.diagonal().segment<3>(kPosIdx).setConstant(1.0e-3);
  p0.diagonal().segment<3>(kRotIdx).setConstant(2.0e-4);
  p0.diagonal().segment<6>(6).setConstant(1.0e-6);
  p0.diagonal().segment<3>(kVelIdx).setConstant(2.0e-3);
  p0.diagonal().segment<3>(kBgIdx).setConstant(1.0e-6);
  p0.diagonal().segment<3>(kBaIdx).setConstant(4.0e-5);
  p0.diagonal().segment<2>(kGravIdx).setConstant(5.0e-7);

  Eigen::Matrix3d rot = SO3::exp(Eigen::Vector3d(-0.30, 0.36, 0.0)).toRotationMatrix();
  Eigen::Vector3d pos = Eigen::Vector3d::Zero();
  state_ikfom initState;
  initState.pos = pos;
  initState.rot = SO3(Eigen::Quaterniond(rot));
  initState.vel = velWorldAt(0.0);
  initState.grav = S2(worldG);

  TimedLidar live;
  TimedLidar unsplit;
  TimedLidar legacy;
  for (TimedLidar * m : {&live, &unsplit, &legacy}) {
    m->filter.change_x(initState);
    m->filter.change_P(p0);
    m->filter.resetCalibration();
    m->filter.restartLinearSteps();
    m->filter.restartUpdateTransition();
  }

  // 13D FixedMapSkfCompanion mirroring `live`.
  fe::CompanionConfig cfg;
  cfg.mapInsertionMode = fe::MapInsertionPoseMode::kMainFilterPose;
  cfg.keyframeConfig = fe::B2CappedConfig::schemeBeta();
  cfg.clockDomain = "steady";
  cfg.clockEpoch = 1;
  cfg.thetaCols = Filter::kConsiderThetaCols;
  cfg.bodyFrameAttitudeError = true;
  cfg.liveSourcesWitnessed = true;
  fe::ThetaColumnGroup extGrp;
  extGrp.kind = fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic;
  extGrp.headIndex = 1;
  extGrp.colOffset = 0;
  extGrp.colDim = 6;
  extGrp.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(extGrp.kind);
  extGrp.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(extGrp);
  fe::ThetaColumnGroup tauGrp;
  tauGrp.kind = fe::ThetaGroupKind::kHeadTimeOffset;
  tauGrp.headIndex = 1;
  tauGrp.colOffset = 6;
  tauGrp.colDim = 1;
  tauGrp.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(tauGrp.kind);
  tauGrp.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(tauGrp);
  fe::ThetaColumnGroup wheelGrp;
  wheelGrp.kind = fe::ThetaGroupKind::kWheelRigidExtrinsic;
  wheelGrp.headIndex = 0;
  wheelGrp.colOffset = 7;
  wheelGrp.colDim = 6;
  wheelGrp.calibrationRef = fe::makeUnitWheelCalibrationRef();
  wheelGrp.relationship = fe::SourceRelationship::kProvenIndependent;
  cfg.thetaLayout.push_back(wheelGrp);

  fe::FixedMapSkfCompanion companion;
  fe::EndpointSummary ep{};
  ep.stamp = fe::ClockStamp{"steady", 1, 0};
  ep.pOdomBase = pos;
  ep.qOdomBase = Eigen::Quaterniond(rot);
  ep.construction = fe::EndpointConstruction::kCommittedFeScan;
  const fe::Row6xLiveMatrix fBase = fast_lio::exportPoseJacobian(Eigen::Quaterniond(rot));
  const Eigen::MatrixXd fBaseCol = fBase;
  const Eigen::MatrixXd lBase = Eigen::MatrixXd::Zero(fe::kPoseTangentDim, Filter::kConsiderThetaCols);
  ASSERT_TRUE(companion.initialize(cfg,
                                   fast_lio::exportLiveBlock(live.filter.get_P()),
                                   fast_lio::exportLiveTheta(*live.filter.calibrationHistory()),
                                   ep,
                                   fBase,
                                   lBase));

  // ClusterWoodburySolver<6> fixture: 12 timed rows across 6 plane clusters spanning [0.015, 0.092] s.
  lio_slam_core::ClusterWoodburySolver<6> solver(16, 8, 1);
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(6);
  const std::array<Eigen::Vector3d, 6> normals = {Eigen::Vector3d::UnitZ(),
                                                  Eigen::Vector3d::UnitX(),
                                                  Eigen::Vector3d::UnitY(),
                                                  Eigen::Vector3d(-0.8, 0.2, 0.565685424949238).normalized(),
                                                  Eigen::Vector3d(0.3, -0.85, 0.4330127018922193).normalized(),
                                                  Eigen::Vector3d(0.5, 0.5, 0.7071067811865476).normalized()};
  const std::array<Eigen::Vector3d, 6> centers = {Eigen::Vector3d(4.0, 2.0, -0.7),
                                                  Eigen::Vector3d(9.0, 0.5, 1.0),
                                                  Eigen::Vector3d(1.5, 8.0, 0.6),
                                                  Eigen::Vector3d(-7.0, 1.5, 1.2),
                                                  Eigen::Vector3d(1.2, -6.5, 0.9),
                                                  Eigen::Vector3d(5.5, 4.5, 4.0)};
  for (std::size_t c = 0; c < 6; ++c) {
    planes[c].normal = normals[c];
    planes[c].center = centers[c];
    planes[c].e1 = normals[c].cross(Eigen::Vector3d(0.31, -0.57, 0.76)).normalized();
    planes[c].e2 = normals[c].cross(planes[c].e1);
    planes[c].sigma_plane_sq = 1.0e-4;
    planes[c].c_e1 = 2.0e-5;
    planes[c].c_e2 = 2.0e-5;
  }

  const auto makeWalkEdge = [](const Eigen::Vector3d & vImu, std::int64_t stampNs) {
    fast_lio::SpecificForceEdge edge(vImu, 0.045 * 0.045, true);
    edge.has_leg_kinematics = true;
    edge.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
    edge.gyro_end_cov = 2.0e-6 * Eigen::Matrix3d::Identity();
    edge.first_wheel_stamp_ns = stampNs - 100000000LL;
    edge.last_wheel_stamp_ns = stampNs;
    edge.first_imu_stamp_ns = stampNs - 20000000LL;
    edge.last_imu_stamp_ns = stampNs;
    return edge;
  };

  fast_lio::SpecificForceWindowParams winParams;
  winParams.accel_tol = 0.25;
  winParams.noise_static = 0.0;
  winParams.vel_sigma_scale = 1.0;
  winParams.lin_accel_comp = true;
  winParams.reference = fast_lio::G_m_s2;
  winParams.acc_psd = psd.acc.maxCoeff();
  winParams.gyr_psd = psd.gyr.maxCoeff();
  winParams.b_acc_psd = psd.b_acc.maxCoeff();
  winParams.edge_gap_s = 0.0;

  fast_lio::ImuSpecificForceWindow winLive;
  fast_lio::ImuSpecificForceWindow winLegacy;
  winLive.setEnabled(true);
  winLegacy.setEnabled(true);
  winLive.restart(makeWalkEdge(rot.transpose() * velWorldAt(0.0), 0));
  winLegacy.restart(makeWalkEdge(rot.transpose() * velWorldAt(0.0), 0));

  fast_lio::ScanImuBoundary boundaryLive;
  fast_lio::ScanImuBoundary boundaryLegacy;
  boundaryLive.seed(0, 0);
  boundaryLegacy.seed(0, 0);
  const Cov seedTail = 1.0e-7 * Cov::Identity();
  live.filter.seedImuSourcesAtMapSeed(seedTail, 0.0, 0.0);
  legacy.filter.seedImuSourcesAtMapSeed(seedTail, 0.0, 0.0);

  // Rolling active factor-Gram truth: columns older than both the active gravity window and the 1.0 s wheel
  // horizon are retired losslessly into P_indep so the matrix stays compact (< 1100 cols) even at -O0.
  constexpr int kColsPerScan = kSubsteps * 6 + 23;
  constexpr int kMaxActiveCols = 6 + 20 * kColsPerScan;
  Eigen::MatrixXd E_imu = Eigen::MatrixXd::Zero(23, kMaxActiveCols);
  Cov P_indep = p0;
  std::vector<int> sampleCol(kScans * kSubsteps + 1, 0);
  sampleCol[0] = 0;
  int usedCols = 6;  // initial boundary sample 0
  int windowStartScan = 0;

  std::vector<double> lidarGammas;
  lidarGammas.reserve(kScans);
  double maxCompDiff = 0.0;

  for (int s = 0; s < kScans; ++s) {
    const double t0 = s * kScanDt;
    const double t1 = (s + 1) * kScanDt;
    winLive.openScan();
    winLegacy.openScan();
    live.filter.restartLinearSteps();
    live.filter.restartUpdateTransition();

    fe::ScanImuCompound exportLive;
    fe::ScanImuCompound exportLegacy;
    exportLive.tStartNs = fast_lio::exportStampNs(t0);
    exportLegacy.tStartNs = exportLive.tStartNs;
    std::int64_t lastStampNs = 0;

    Cov phiWalkScan = Cov::Identity();
    Cov qdWalkScan = Cov::Zero();
    const int scanColStart = sampleCol[s * kSubsteps];

    for (int sub = 0; sub < kSubsteps; ++sub) {
      const std::int64_t stepIdx = static_cast<std::int64_t>(s) * kSubsteps + sub;
      const double ts0 = stepIdx * kDt;
      const double ts1 = (stepIdx + 1) * kDt;
      const double tsMid = ts0 + 0.5 * kDt;
      const Eigen::Vector3d rate =
        rot.transpose() * Eigen::Vector3d(0.14 * std::cos(3.1 * tsMid), 0.14 * std::sin(3.6 * tsMid), 1.05);
      const Eigen::Matrix3d rotMid = rot * SO3::exp(0.5 * kDt * rate).toRotationMatrix();
      const Eigen::Matrix3d rotNext = rot * SO3::exp(kDt * rate).toRotationMatrix();
      const Eigen::Vector3d v0 = velWorldAt(ts0);
      const Eigen::Vector3d v1 = velWorldAt(ts1);
      const Eigen::Vector3d fBody = rotMid.transpose() * ((v1 - v0) / kDt - worldG);

      fast_lio::ImuStepInput in;
      in.h = kDt;
      in.rotation = rot;
      in.rate = rate;
      in.specific_force = fBody;
      S2 gDir(worldG);
      const Eigen::Vector2d zero2 = Eigen::Vector2d::Zero();
      gDir.S2_Mx(in.gravity_tangent, zero2);

      const std::int64_t headNs = stepIdx * 20000000LL;
      const std::int64_t tailNs = (stepIdx + 1) * 20000000LL;
      lastStampNs = tailNs;
      boundaryLive.observe(headNs);
      boundaryLive.observe(tailNs);
      boundaryLegacy.observe(headNs);
      boundaryLegacy.observe(tailNs);

      fast_lio::ImuSamplePair pair;
      pair.head = {headNs, gyroSampleCov, forceSampleCov};
      pair.tail = {tailNs, gyroSampleCov, forceSampleCov};

      fast_lio::ExactImuStep23 step;
      fast_lio::fillExactImuTransition23(in, step.phi);
      Cov qdWalks = Cov::Zero();
      fast_lio::fillExactImuNoise23(in, walks, qdWalks);
      Cov qdRead = Cov::Zero();
      fast_lio::addSampledReadingNoise23(step.phi, 2.0 * gyroSampleCov, 2.0 * forceSampleCov, 1.0, qdRead);
      step.qd = qdWalks + qdRead;

      const Cov crossLive = live.filter.consumeSampleFeedbackCrossBudget(headNs, qdRead, step.phi);
      const Cov qdLive = step.qd + crossLive;
      const Cov crossLegacy = legacy.filter.consumeSampleFeedbackCrossBudget(headNs, qdRead, step.phi);
      const Cov qdLegacy = step.qd + crossLegacy;

      pos += 0.5 * (v0 + v1) * kDt;
      rot = rotNext;
      const SO3 so3Next{Eigen::Quaterniond(rot)};

      live.filter.predict_exact_imu_step(pos, so3Next, v1, step.phi, qdLive, kDt);
      unsplit.filter.predict_exact_imu_step(pos, so3Next, v1, step.phi, step.qd, kDt);
      legacy.filter.predict_exact_imu_step(pos, so3Next, v1, step.phi, qdLegacy, kDt);

      winLive.accumulateSubstep(in, pair, rate, fBody, psd, step.phi, qdLive);
      winLegacy.accumulateSubstep(in, pair, rate, fBody, psd, step.phi, qdLegacy);

      std::int64_t cursorLive = headNs;
      std::int64_t cursorLeg = headNs;
      fast_lio::stageExportSubstep(exportLive,
                                   cursorLive,
                                   tailNs,
                                   live.filter.predict_transition(),
                                   live.filter.predict_step_noise(),
                                   fast_lio::ExportStepEnd{pos, so3Next, v1, Eigen::Vector3d::Zero()},
                                   Filter::kConsiderThetaCols);
      fast_lio::stageExportSubstep(exportLegacy,
                                   cursorLeg,
                                   tailNs,
                                   legacy.filter.predict_transition(),
                                   legacy.filter.predict_step_noise(),
                                   fast_lio::ExportStepEnd{pos, so3Next, v1, Eigen::Vector3d::Zero()},
                                   Filter::kConsiderThetaCols);

      fe::LiveStateMatrix liveA = fast_lio::exportLiveBlock(live.filter.predict_transition());
      liveA(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
      const fe::LiveStateMatrix liveQ = fast_lio::exportLiveBlock(live.filter.predict_step_noise());
      const fe::LiveThetaMatrix zeroB = fe::LiveThetaMatrix::Zero(fe::kLiveUpdateDim, Filter::kConsiderThetaCols);
      ASSERT_TRUE(companion.onLiveJosephStep(liveA, liveQ, zeroB, nullptr, Filter::gaitBiasDecay(kDt)));

      // Exact truth update on raw sample columns + accumulated walk noise.
      const int colHead = sampleCol[static_cast<std::size_t>(stepIdx)];
      const int colTail = usedCols;
      sampleCol[static_cast<std::size_t>(stepIdx + 1)] = colTail;
      E_imu.middleCols<6>(colTail).setZero();
      usedCols += 6;
      P_indep =
        0.5 * (step.phi * P_indep * step.phi.transpose() + (step.phi * P_indep * step.phi.transpose()).transpose());
      E_imu.leftCols(usedCols) = (step.phi * E_imu.leftCols(usedCols)).eval();
      Eigen::Matrix<double, 23, 3> bG = step.phi.middleCols<3>(kBgIdx);
      bG.middleRows<3>(kBgIdx).setZero();
      Eigen::Matrix<double, 23, 3> bA = step.phi.middleCols<3>(kBaIdx);
      bA.middleRows<3>(kBaIdx).setZero();
      E_imu.middleCols<3>(colHead) += 0.5 * sigmaGyr * bG;
      E_imu.middleCols<3>(colTail) += 0.5 * sigmaGyr * bG;
      E_imu.middleCols<3>(colHead + 3) += 0.5 * sigmaAcc * bA;
      E_imu.middleCols<3>(colTail + 3) += 0.5 * sigmaAcc * bA;
      phiWalkScan = (step.phi * phiWalkScan).eval();
      qdWalkScan = 0.5 * (step.phi * qdWalkScan * step.phi.transpose() +
                          (step.phi * qdWalkScan * step.phi.transpose()).transpose()) +
                   qdWalks;
    }
    const int walkCol = usedCols;
    E_imu.middleCols<23>(walkCol) = psdSquareRoot(qdWalkScan);
    usedCols += 23;

    const auto checkDominance = [&](const char * stage) {
      const Cov pExact = P_indep + E_imu.leftCols(usedCols) * E_imu.leftCols(usedCols).transpose();
      const double scale = std::max(1e-12, pExact.cwiseAbs().maxCoeff());
      EXPECT_GE(leastEig(live.filter.get_P() - pExact), -1e-12 * scale) << stage << " scan=" << s;
    };
    checkDominance("predict");

    // Build 12 timed ClusterLidarRow<6> rows in the current world/body frame.
    std::vector<lio_slam_core::ClusterLidarRow<6>> rows(12);
    for (int i = 0; i < 12; ++i) {
      const std::size_t c = static_cast<std::size_t>(i / 2);
      const double sign = (i % 2 == 0) ? -1.2 : 1.2;
      const Eigen::Vector3d ptWorld = planes[c].center + sign * planes[c].e1 + 0.5 * sign * planes[c].e2;
      const Eigen::Vector3d leverBody = rot.transpose() * (ptWorld - pos);
      rows[i].cluster = c;
      rows[i].time = 0.015 + 0.007 * i;
      rows[i].diagonalVariance = 2.5e-3;
      rows[i].point = ptWorld;
      rows[i].h.head<3>() = planes[c].normal;
      rows[i].h.tail<3>() = leverBody.cross(rot.transpose() * planes[c].normal);
      rows[i].residual = 0.0;
    }
    const auto eq = solver.solve(rows, planes);
    const auto pose6 = eq.G.leftCols<6>();
    const Eigen::Matrix<double, 6, 6> sensorCov =
      fast_lio::lidarOriginAnglePoseCov(rot, Eigen::Vector3d(0.3, 0.0, 0.2), 0.05003 * M_PI / 180.0);
    Eigen::Matrix<double, 6, 6> shearPose = Eigen::Matrix<double, 6, 6>::Zero();
    shearPose(3, 3) = 8.0e-6;
    shearPose(4, 4) = 8.0e-6;

    // 1. Live Theorem 4 clustered LiDAR update (auto_deskew_gamma = true, shear in independent).
    live.filter.noteMeasurementImuStamp(lastStampNs);
    const auto supLive = boundaryLive.finish(exportLive.tStartNs, lastStampNs, lastStampNs);
    const Cov procLive = fast_lio::scanProcessNoise(exportLive);
    const Cov headLive =
      fast_lio::scanProcessNoise(exportLive, nullptr, fast_lio::ScanImuBoundary::none, supLive.head_end);
    const Cov tailLive =
      supLive.fresh_tail ? fast_lio::scanProcessNoise(exportLive, nullptr, supLive.tail_start) : procLive;
    live.equations = eq;
    live.scan = lio_slam_core::LidarDeskewUpdate{};
    live.prior.deskew = &live.scan;
    live.scan.process =
      live.filter.beginLidarImuSources(procLive, headLive, tailLive, supLive.fresh_tail, supLive.continuous);
    if (supLive.continuous && supLive.fresh_tail) {
      live.scan.tail_start = std::max(0.0, static_cast<double>(supLive.tail_start - exportLive.tStartNs) / 1e9);
    }
    live.scan.duration = kScanDt;
    live.scan.auto_deskew_gamma = true;
    live.scan.gyro_psd = psd.gyr.maxCoeff();
    live.scan.accel_psd = psd.acc.maxCoeff();
    const auto scoreLive =
      solver.deskewScore(rows, kScanDt, live.scan.gyro_psd, live.scan.accel_psd, live.scan.tail_start);
    live.scan.independent.topLeftCorner<6, 6>().noalias() = pose6 * (sensorCov + shearPose) * pose6.transpose();
    live.scan.shared.topLeftCorner<6, 6>() = scoreLive.noise;
    live.scan.tail_shared.topLeftCorner<6, 6>() = scoreLive.tail_noise;
    live.scan.velocity.topRows<6>() = scoreLive.velocity;
    live.scan.has_shared = !scoreLive.noise.isZero(0.0);
    live.close();
    lidarGammas.push_back(live.scan.deskew_gamma);
    EXPECT_LT(live.scan.deskew_gamma, 0.20) << "scan=" << s;

    Cov lidarTrans;
    ASSERT_TRUE(live.filter.takeUpdateTransition(lidarTrans));
    winLive.onSharedFeedbackCov(lidarTrans, live.scan.shared_feedback_cov);

    // 2. Unsplit Joseph reference (R4Z2 equivalent).
    unsplit.equations = eq;
    unsplit.scan = lio_slam_core::LidarDeskewUpdate{};
    unsplit.prior.deskew = &unsplit.scan;
    unsplit.scan.independent.topLeftCorner<6, 6>() = live.scan.independent.topLeftCorner<6, 6>() + scoreLive.noise;
    unsplit.scan.velocity.topRows<6>() = scoreLive.velocity;
    unsplit.scan.has_shared = false;
    unsplit.close();

    // 3. Pre-Theorem-4 baseline (auto_deskew_gamma = false, shear inside shared & tail_shared).
    legacy.filter.noteMeasurementImuStamp(lastStampNs);
    const auto supLeg = boundaryLegacy.finish(exportLegacy.tStartNs, lastStampNs, lastStampNs);
    const Cov procLeg = fast_lio::scanProcessNoise(exportLegacy);
    const Cov headLeg =
      fast_lio::scanProcessNoise(exportLegacy, nullptr, fast_lio::ScanImuBoundary::none, supLeg.head_end);
    const Cov tailLeg =
      supLeg.fresh_tail ? fast_lio::scanProcessNoise(exportLegacy, nullptr, supLeg.tail_start) : procLeg;
    legacy.equations = eq;
    legacy.scan = lio_slam_core::LidarDeskewUpdate{};
    legacy.prior.deskew = &legacy.scan;
    legacy.scan.process =
      legacy.filter.beginLidarImuSources(procLeg, headLeg, tailLeg, supLeg.fresh_tail, supLeg.continuous);
    if (supLeg.continuous && supLeg.fresh_tail) {
      legacy.scan.tail_start = std::max(0.0, static_cast<double>(supLeg.tail_start - exportLegacy.tStartNs) / 1e9);
    }
    legacy.scan.duration = kScanDt;
    legacy.scan.auto_deskew_gamma = false;
    legacy.scan.gyro_psd = psd.gyr.maxCoeff();
    legacy.scan.accel_psd = psd.acc.maxCoeff();
    const auto scoreLeg =
      solver.deskewScore(rows, kScanDt, legacy.scan.gyro_psd, legacy.scan.accel_psd, legacy.scan.tail_start);
    legacy.scan.independent.topLeftCorner<6, 6>().noalias() = pose6 * sensorCov * pose6.transpose();
    const Eigen::Matrix<double, 6, 6> shearScore = pose6 * shearPose * pose6.transpose();
    const double aSh = std::sqrt(std::max(0.0, scoreLeg.noise.trace()));
    const double bSh = std::sqrt(std::max(0.0, shearScore.trace()));
    legacy.scan.shared.topLeftCorner<6, 6>() =
      (aSh > 0.0 && bSh > 0.0)
        ? Eigen::Matrix<double, 6, 6>((1.0 + bSh / aSh) * scoreLeg.noise + (1.0 + aSh / bSh) * shearScore)
        : Eigen::Matrix<double, 6, 6>(scoreLeg.noise + shearScore);
    legacy.scan.tail_shared.topLeftCorner<6, 6>() =
      (aSh > 0.0 && bSh > 0.0)
        ? Eigen::Matrix<double, 6, 6>((1.0 + bSh / aSh) * scoreLeg.tail_noise + (1.0 + aSh / bSh) * shearScore)
        : Eigen::Matrix<double, 6, 6>(scoreLeg.tail_noise + shearScore);
    legacy.scan.velocity.topRows<6>() = scoreLeg.velocity;
    legacy.scan.has_shared = true;
    legacy.close();
    Cov lidarTransLeg;
    ASSERT_TRUE(legacy.filter.takeUpdateTransition(lidarTransLeg));
    winLegacy.onSharedFeedbackCov(lidarTransLeg, legacy.scan.shared_feedback_cov);

    // Adversarial SVD polar update of factor-Gram truth for LiDAR: U_adv = polar(R_sh^{1/2} K^T A E_shared).
    const auto & lu = live.filter.clusteredPoseUpdate();
    const auto stat = lio_slam_core::whitenLidarStatistic(eq);
    const Eigen::Matrix<double, 6, 6> rLidarInd =
      Eigen::Matrix<double, 6, 6>::Identity() +
      stat.whiten * live.scan.independent.topLeftCorner<6, 6>() * stat.whiten.transpose();
    const Eigen::Matrix<double, 6, 6> rLidarShRoot = psdSquareRoot(lu.sharedNoise);
    P_indep =
      0.5 * ((lu.aTop18 * P_indep * lu.aTop18.transpose() + lu.gain * rLidarInd * lu.gain.transpose()) +
             (lu.aTop18 * P_indep * lu.aTop18.transpose() + lu.gain * rLidarInd * lu.gain.transpose()).transpose());
    E_imu.leftCols(usedCols) = (lu.aTop18 * E_imu.leftCols(usedCols)).eval();
    const int lidarSpan = usedCols - scanColStart;
    const Eigen::MatrixXd uL =
      polarFactor(rLidarShRoot * lu.gain.transpose() * E_imu.middleCols(scanColStart, lidarSpan));
    E_imu.middleCols(scanColStart, lidarSpan).noalias() += lu.gain * rLidarShRoot * uL;
    checkDominance("lidar");

    // 3-row wheel velocity update.
    const Eigen::Vector3d velWorld = velWorldAt(t1);
    Filter::SplitJac<3> hWheel = Filter::SplitJac<3>::Zero();
    hWheel.block<3, 3>(0, kRotIdx) = fast_lio::imu_step_detail::skew(rot.transpose() * velWorld);
    hWheel.block<3, 3>(0, kVelIdx) = rot.transpose();
    hWheel.block<3, 3>(0, kBgIdx) = -fast_lio::imu_step_detail::skew(Eigen::Vector3d(0.3238, 0.0, 0.2793));
    const Filter::SplitNoise<3> rWheelOwn = 2.0e-2 * Eigen::Matrix3d::Identity();
    const Filter::SplitNoise<3> rWheelSh = 1.0e-4 * rWheelOwn;

    live.filter.noteMeasurementImuStamp(lastStampNs);
    const Cov & recentLive = live.filter.wheelImuPrior(std::max(0.0, t1 - 1.0), t1);
    const double gammaW = live.filter.optimalSplitGamma<3>(3, hWheel, rWheelOwn, rWheelSh, recentLive, nullptr, t1);
    Filter::LinearUpdateStep<3> stepW;
    ASSERT_TRUE(live.filter.update_split<3>(3,
                                            hWheel,
                                            Eigen::Vector3d::Zero(),
                                            rWheelOwn + (1.0 + 1.0 / gammaW) * rWheelSh,
                                            gammaW * recentLive,
                                            stepW,
                                            nullptr,
                                            nullptr,
                                            &rWheelSh,
                                            t1));
    Cov takenW;
    ASSERT_TRUE(live.filter.takeUpdateTransition(takenW));
    winLive.onSharedFeedback(stepW.transition, stepW.gain, rWheelSh);

    Filter::LinearUpdateStep<3> stepWUnsplit;
    ASSERT_TRUE(unsplit.filter.update_split<3>(3,
                                               hWheel,
                                               Eigen::Vector3d::Zero(),
                                               rWheelOwn + rWheelSh,
                                               Cov::Zero(),
                                               stepWUnsplit,
                                               nullptr,
                                               nullptr,
                                               nullptr,
                                               t1));

    legacy.filter.noteMeasurementImuStamp(lastStampNs);
    const Cov & recentLeg = legacy.filter.wheelImuPrior(std::max(0.0, t1 - 1.0), t1);
    const double gammaWLeg = legacy.filter.optimalSplitGamma<3>(3, hWheel, rWheelOwn, rWheelSh, recentLeg, nullptr, t1);
    Filter::LinearUpdateStep<3> stepWLeg;
    ASSERT_TRUE(legacy.filter.update_split<3>(3,
                                              hWheel,
                                              Eigen::Vector3d::Zero(),
                                              rWheelOwn + (1.0 + 1.0 / gammaWLeg) * rWheelSh,
                                              gammaWLeg * recentLeg,
                                              stepWLeg,
                                              nullptr,
                                              nullptr,
                                              &rWheelSh,
                                              t1));
    Cov takenWLeg;
    ASSERT_TRUE(legacy.filter.takeUpdateTransition(takenWLeg));
    winLegacy.onSharedFeedback(stepWLeg.transition, stepWLeg.gain, rWheelSh);

    const int wheelStartScan = std::max(0, s - 9);
    const int wheelColStart = sampleCol[static_cast<std::size_t>(wheelStartScan * kSubsteps)];
    const int wheelSpan = usedCols - wheelColStart;
    const Eigen::Matrix3d rWheelShRoot = psdSquareRoot(rWheelSh);
    P_indep =
      0.5 *
      ((stepW.transition * P_indep * stepW.transition.transpose() + stepW.gain * rWheelOwn * stepW.gain.transpose()) +
       (stepW.transition * P_indep * stepW.transition.transpose() + stepW.gain * rWheelOwn * stepW.gain.transpose())
         .transpose());
    E_imu.leftCols(usedCols) = (stepW.transition * E_imu.leftCols(usedCols)).eval();
    const Eigen::MatrixXd uW =
      polarFactor(rWheelShRoot * stepW.gain.transpose() * E_imu.middleCols(wheelColStart, wheelSpan));
    E_imu.middleCols(wheelColStart, wheelSpan).noalias() += stepW.gain * rWheelShRoot * uW;
    checkDominance("wheel");

    // Windowed 2-row walking gravity closure every 15 scans (1.5 s first window, 1.4 s after 1-scan edge gap).
    winLive.noteScan(false);
    winLegacy.noteScan(false);
    if ((s + 1) % 15 == 0) {
      const auto endEdge = makeWalkEdge(rot.transpose() * velWorld, lastStampNs);
      const auto clLive = winLive.evaluateClosure(endEdge, winParams);
      const auto clLeg = winLegacy.evaluateClosure(endEdge, winParams);
      ASSERT_TRUE(clLive.valid) << "scan=" << s;
      ASSERT_TRUE(clLeg.valid) << "scan=" << s;

      const auto modelRows = fast_lio::specificForceRows(live.filter.get_x(), clLive.bias_map);
      Filter::SplitJac<2> hGrav = clLive.basis.transpose() * modelRows.jacobian;
      hGrav.middleCols<3>(kBgIdx) += clLive.gyro_bias_rows;

      live.filter.noteMeasurementImuStamp(lastStampNs);
      const Cov & gWin = winLive.dependentCovariance();
      const double gammaG =
        live.filter.optimalSplitGamma<2>(2, hGrav, clLive.own_noise, clLive.shared_noise, gWin, nullptr, t1);
      Filter::LinearUpdateStep<2> stepG;
      ASSERT_TRUE(live.filter.update_split<2>(2,
                                              hGrav,
                                              Eigen::Vector2d::Zero(),
                                              clLive.own_noise + (1.0 + 1.0 / gammaG) * clLive.shared_noise,
                                              gammaG * gWin,
                                              stepG,
                                              nullptr,
                                              nullptr,
                                              &clLive.shared_noise,
                                              t1,
                                              &clLive.tail_shared_noise));
      Cov takenG;
      ASSERT_TRUE(live.filter.takeUpdateTransition(takenG));
      winLive.setSampleWatermark(lastStampNs);
      winLive.reset();

      Filter::LinearUpdateStep<2> stepGUnsplit;
      ASSERT_TRUE(unsplit.filter.update_split<2>(2,
                                                 hGrav,
                                                 Eigen::Vector2d::Zero(),
                                                 clLive.own_noise + clLive.shared_noise,
                                                 Cov::Zero(),
                                                 stepGUnsplit,
                                                 nullptr,
                                                 nullptr,
                                                 nullptr,
                                                 t1));

      legacy.filter.noteMeasurementImuStamp(lastStampNs);
      const Cov & gWinLeg = winLegacy.dependentCovariance();
      const double gammaGLeg =
        legacy.filter.optimalSplitGamma<2>(2, hGrav, clLeg.own_noise, clLeg.shared_noise, gWinLeg, nullptr, t1);
      Filter::LinearUpdateStep<2> stepGLeg;
      ASSERT_TRUE(legacy.filter.update_split<2>(2,
                                                hGrav,
                                                Eigen::Vector2d::Zero(),
                                                clLeg.own_noise + (1.0 + 1.0 / gammaGLeg) * clLeg.shared_noise,
                                                gammaGLeg * gWinLeg,
                                                stepGLeg,
                                                nullptr,
                                                nullptr,
                                                &clLeg.shared_noise,
                                                t1,
                                                nullptr));
      Cov takenGLeg;
      ASSERT_TRUE(legacy.filter.takeUpdateTransition(takenGLeg));
      winLegacy.setSampleWatermark(lastStampNs);
      winLegacy.reset();

      const int winColStart = sampleCol[static_cast<std::size_t>(windowStartScan * kSubsteps)];
      const int winSpan = usedCols - winColStart;
      const Eigen::Matrix2d rGravShRoot = psdSquareRoot(clLive.shared_noise);
      P_indep = 0.5 * ((stepG.transition * P_indep * stepG.transition.transpose() +
                        stepG.gain * clLive.own_noise * stepG.gain.transpose()) +
                       (stepG.transition * P_indep * stepG.transition.transpose() +
                        stepG.gain * clLive.own_noise * stepG.gain.transpose())
                         .transpose());
      E_imu.leftCols(usedCols) = (stepG.transition * E_imu.leftCols(usedCols)).eval();
      const Eigen::MatrixXd uG =
        polarFactor(rGravShRoot * stepG.gain.transpose() * E_imu.middleCols(winColStart, winSpan));
      E_imu.middleCols(winColStart, winSpan).noalias() += stepG.gain * rGravShRoot * uG;
      checkDominance("gravity_walk");
      windowStartScan = s + 1;
    } else if (s > 0 && s % 15 == 0) {
      const auto startEdge = makeWalkEdge(rot.transpose() * velWorld, lastStampNs);
      winLive.restart(startEdge);
      winLegacy.restart(startEdge);
    }

    // Replay live steps into 13D FixedMapSkfCompanion and verify bit-exact 18D parity.
    Cov preA, preQ, postA, postQ;
    Filter::CalibrationHistory preB, postB;
    Filter::XiCross preXi, postXi;
    const auto rec = live.filter.takeLinearSteps(preA, preQ, preB, postA, postQ, postB, &preXi, &postXi);
    ASSERT_TRUE(rec.exact && rec.lidar_closed && rec.stepped);
    if (rec.pre_stepped) {
      fe::LiveStateMatrix a18 = fast_lio::exportLiveBlock(preA);
      a18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
      const fe::LiveStateMatrix q18 = fast_lio::exportLiveBlock(preQ);
      const fe::LiveThetaMatrix b18 = fast_lio::exportLiveTheta(preB);
      const fe::LiveXiMatrix xi18 = fast_lio::exportLiveXi(preXi);
      ASSERT_TRUE(companion.onLiveJosephStep(a18, q18, b18, &xi18, rec.pre_xi_decay));
    }
    fe::LidarUpdateWitness lidarWit;
    lidarWit.aTop18 = fast_lio::exportLiveBlock(lu.aTop18);
    lidarWit.aTop18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
    lidarWit.wTop18.resize(fe::kLiveUpdateDim, 0);
    lidarWit.cThetaTop18 = fe::LiveThetaMatrix::Zero(fe::kLiveUpdateDim, Filter::kConsiderThetaCols);
    lidarWit.qKTop18 = fast_lio::exportLiveBlock(lu.qKTop18);
    ASSERT_TRUE(companion.onLidarClusterUpdate(lidarWit));
    {
      fe::LiveStateMatrix a18 = fast_lio::exportLiveBlock(postA);
      a18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
      const fe::LiveStateMatrix q18 = fast_lio::exportLiveBlock(postQ);
      const fe::LiveThetaMatrix b18 = fast_lio::exportLiveTheta(postB);
      const fe::LiveXiMatrix xi18 = fast_lio::exportLiveXi(postXi);
      ASSERT_TRUE(companion.onLiveJosephStep(a18, q18, b18, &xi18, rec.post_xi_decay));
    }
    ep.stamp.ns = lastStampNs;
    ep.pOdomBase = pos;
    ep.qOdomBase = Eigen::Quaterniond(rot);
    const fe::Row6xLiveMatrix fNow = fast_lio::exportPoseJacobian(Eigen::Quaterniond(rot));
    const Eigen::MatrixXd fNowCol = fNow;
    ASSERT_TRUE(companion.onScanCommitted(ep, fNowCol, lBase));

    const double compDiff =
      (companion.storage().pLl() - fast_lio::exportLiveBlock(live.filter.get_P())).cwiseAbs().maxCoeff();
    maxCompDiff = std::max(maxCompDiff, compDiff);
    EXPECT_LT(compDiff, 1e-14) << "scan=" << s;

    // Retire columns older than both windowStartScan and the 1.0 s wheel slip horizon into P_indep.
    const int keepScan = std::min(windowStartScan, std::max(0, s - 8));
    const int retireCols = sampleCol[static_cast<std::size_t>(keepScan * kSubsteps)];
    if (retireCols > 0) {
      P_indep = 0.5 * ((P_indep + E_imu.leftCols(retireCols) * E_imu.leftCols(retireCols).transpose()) +
                       (P_indep + E_imu.leftCols(retireCols) * E_imu.leftCols(retireCols).transpose()).transpose());
      const int rem = usedCols - retireCols;
      E_imu.leftCols(rem) = E_imu.middleCols(retireCols, rem).eval();
      E_imu.middleCols(rem, retireCols).setZero();
      usedCols = rem;
      for (int m = keepScan * kSubsteps; m <= (s + 1) * kSubsteps; ++m) {
        sampleCol[static_cast<std::size_t>(m)] -= retireCols;
      }
    }
  }

  EXPECT_LT(maxCompDiff, 1e-14);
  std::sort(lidarGammas.begin(), lidarGammas.end());
  EXPECT_LT(lidarGammas[lidarGammas.size() / 2], 0.20);

  const Cov pLive = live.filter.get_P();
  const Cov pUnsplit = unsplit.filter.get_P();
  const Cov pLegacy = legacy.filter.get_P();

  const double rotRatio = pLive.block<3, 3>(kRotIdx, kRotIdx).trace() / pUnsplit.block<3, 3>(kRotIdx, kRotIdx).trace();
  const double velRatio = pLive.block<3, 3>(kVelIdx, kVelIdx).trace() / pUnsplit.block<3, 3>(kVelIdx, kVelIdx).trace();
  const double baRatio = pLive.block<3, 3>(kBaIdx, kBaIdx).trace() / pUnsplit.block<3, 3>(kBaIdx, kBaIdx).trace();
  const double gravRatio =
    pLive.block<2, 2>(kGravIdx, kGravIdx).trace() / pUnsplit.block<2, 2>(kGravIdx, kGravIdx).trace();

  EXPECT_LE(rotRatio, 1.25);
  EXPECT_LE(velRatio, 1.25);
  EXPECT_LE(baRatio, 1.25);
  EXPECT_LE(gravRatio, 1.25);

  const double legacyMaxRatio =
    std::max({pLegacy.block<3, 3>(kRotIdx, kRotIdx).trace() / pUnsplit.block<3, 3>(kRotIdx, kRotIdx).trace(),
              pLegacy.block<3, 3>(kVelIdx, kVelIdx).trace() / pUnsplit.block<3, 3>(kVelIdx, kVelIdx).trace(),
              pLegacy.block<3, 3>(kBaIdx, kBaIdx).trace() / pUnsplit.block<3, 3>(kBaIdx, kBaIdx).trace(),
              pLegacy.block<2, 2>(kGravIdx, kGravIdx).trace() / pUnsplit.block<2, 2>(kGravIdx, kGravIdx).trace()});
  EXPECT_GT(legacyMaxRatio, 4.0);
}

// Pillar 5.A mandatory behavioral regression test:
// Mixed old+new anchor cancellation (25% anchor 0 with P_B0 = 0 + 75% anchor 1 with P_B1 = 4e-3 I_3) combined with
// propagation-coupled velocity-position covariance (P_vv = 0.08 I_3, P_pv = T P_vv, P_pp_inc = T^2 P_vv + 5e-7 I_3)
// pushes the unguarded SKF projection spectral radius above 2.5 (> 1.0). Under correspondence gating shift beta = 0.68
// after iterate 1 moves > 5 cm, pre-5.A (frozen velocity residual, truncated K_x[:,12:15] = 0, unguarded K_SKF)
// diverges oscillatorily (> 0.7 m). Theorem 5.A (complete K_x[:,12:15], incremental velocity re-deskew, and stack-only
// Gelfand-2^8 under-relaxed SKF guard) enforces rho(K_x) <= 0.95 < 1.0, monotone iterate contraction, P^+ <= P_gain,
// and zero global-anchor drift leakage into P_ba.
TEST(ClusteredUpdate, ClusteredIekfVelocityRedeskewAndUnderRelaxedSkfPreventOscillatoryDivergence)
{
  constexpr double kScanDt = 0.10;
  constexpr double kShiftThresh = 0.05;
  constexpr double kBetaShift = 0.68;

  const Eigen::Matrix3d pLoop = 4.0e-3 * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d pVv = 0.08 * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d pPv = kScanDt * pVv;
  const Eigen::Matrix3d pPp = pLoop + (kScanDt * kScanDt) * pVv + 5.0e-7 * Eigen::Matrix3d::Identity();

  Cov pPrior = Cov::Zero();
  pPrior.block<3, 3>(0, 0) = pPp;
  pPrior.block<3, 3>(0, 12) = pPv;
  pPrior.block<3, 3>(12, 0) = pPv.transpose();
  pPrior.block<3, 3>(3, 3) = 2.0e-6 * Eigen::Matrix3d::Identity();
  pPrior.block<3, 3>(6, 6) = 1.0e-5 * Eigen::Matrix3d::Identity();
  pPrior.block<3, 3>(9, 9) = 1.0e-5 * Eigen::Matrix3d::Identity();
  pPrior.block<3, 3>(12, 12) = pVv;
  pPrior.block<3, 3>(15, 15) = 1.0e-6 * Eigen::Matrix3d::Identity();
  pPrior.block<3, 3>(18, 18) = 1.0e-5 * Eigen::Matrix3d::Identity();
  pPrior.block<2, 2>(21, 21) = 1.0e-7 * Eigen::Matrix2d::Identity();

  // Verify the full 35x35 joint prior [live(23), anchor0(6), anchor1(6)] is PSD before running.
  Eigen::Matrix<double, 35, 35> pJoint = Eigen::Matrix<double, 35, 35>::Zero();
  pJoint.topLeftCorner<23, 23>() = pPrior;
  pJoint.block<3, 3>(29, 29) = pLoop;
  pJoint.block<3, 3>(0, 29) = pLoop;
  pJoint.block<3, 3>(29, 0) = pLoop;
  const double minJointEig =
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 35, 35>>(pJoint).eigenvalues().minCoeff();
  ASSERT_GE(minJointEig, -1e-18);

  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(6);
  const std::array<Eigen::Vector3d, 6> normals = {Eigen::Vector3d::UnitX(),
                                                  -Eigen::Vector3d::UnitX(),
                                                  Eigen::Vector3d::UnitY(),
                                                  -Eigen::Vector3d::UnitY(),
                                                  Eigen::Vector3d::UnitZ(),
                                                  -Eigen::Vector3d::UnitZ()};
  for (std::size_t c = 0; c < 6; ++c) {
    planes[c].normal = normals[c];
    planes[c].center = 3.0 * normals[c];
    Eigen::Vector3d axis =
      std::abs(normals[c].z()) < 0.9 ? Eigen::Vector3d(0.0, 0.0, 1.0) : Eigen::Vector3d(1.0, 0.0, 0.0);
    planes[c].e1 = (axis - axis.dot(normals[c]) * normals[c]).normalized();
    planes[c].e2 = normals[c].cross(planes[c].e1);
  }

  // True state is at p* = 0, v* = 0, R* = I; propagated prior starts offset so iterate 0 steps > 5 cm.
  const Eigen::Vector3d priorPos(-0.085, 0.048, -0.032);
  const Eigen::Vector3d priorVel(-0.85, 0.48, -0.32);

  struct RawSample
  {
    std::size_t cluster = 0;
    std::uint16_t slot = 0;
    double time = 0.0;
    Eigen::Vector3d bodyPoint = Eigen::Vector3d::Zero();
  };
  std::vector<RawSample> samples(24);
  for (int i = 0; i < 24; ++i) {
    const std::size_t c = static_cast<std::size_t>(i % 6);
    const int grp = i / 6;  // grp == 0 -> anchor 0 (25%), grp in {1,2,3} -> anchor 1 (75%)
    const double s1 = (grp % 2 == 0) ? -0.8 : 0.8;
    const double s2 = (grp < 2) ? -0.6 : 0.6;
    const Eigen::Vector3d trueWorld = planes[c].center + s1 * planes[c].e1 + s2 * planes[c].e2;
    const double tPt = 0.005 + (0.090 * i) / 23.0;
    // UndistortPcl deskews once before the iEKF loop using propagated prior (priorPos, priorVel):
    // p_body(prior) = trueWorld - priorPos - (tPt - T) * priorVel.
    samples[static_cast<std::size_t>(i)] = RawSample{
      c, static_cast<std::uint16_t>(grp == 0 ? 0 : 1), tPt, trueWorld - priorPos - (tPt - kScanDt) * priorVel};
  }

  struct IekfContext
  {
    lio_slam_core::ClusterWoodburySolver<6> solver{32, 8, 1};
    const std::vector<lio_slam_core::ClusterPlaneUncertainty> * planes = nullptr;
    const std::vector<RawSample> * samples = nullptr;
    Eigen::Vector3d priorPos = Eigen::Vector3d::Zero();
    Eigen::Vector3d priorVel = Eigen::Vector3d::Zero();
    Eigen::Matrix3d pLoop = Eigen::Matrix3d::Zero();
    lio_slam_core::LidarDeskewUpdate scan;
    lio_slam_core::HitKeyframePrior prior;
    std::vector<lio_slam_core::ClusterLidarRow<6>> rows;
    std::vector<Eigen::Vector3d> iterPos;
  } ctx;
  ctx.planes = &planes;
  ctx.samples = &samples;
  ctx.priorPos = priorPos;
  ctx.priorVel = priorVel;
  ctx.pLoop = pLoop;
  ctx.scan.duration = kScanDt;
  ctx.scan.auto_deskew_gamma = true;
  ctx.scan.gyro_psd = 2.85e-7;
  ctx.scan.accel_psd = 2.30e-5;
  ctx.scan.process.setZero();
  ctx.prior.deskew = &ctx.scan;
  ctx.prior.prepareAnchorBlocks(23, 12);
  ctx.prior.gamma.assign(2, fast_lio::fe::Matrix6d::Identity());
  ctx.prior.liveAnchor.setZero();
  ctx.prior.anchor.setZero();
  ctx.prior.liveAnchor.block<3, 3>(0, 6) = pLoop;
  ctx.prior.anchor.block<3, 3>(6, 6) = pLoop;

  Filter kf;
  state_ikfom xInit = kf.get_x();
  xInit.pos = priorPos;
  xInit.vel = priorVel;
  xInit.rot = SO3(Eigen::Matrix3d::Identity());
  xInit.offset_R_L_I = SO3(Eigen::Matrix3d::Identity());
  xInit.offset_T_L_I = Eigen::Vector3d::Zero();
  kf.change_x(xInit);
  kf.change_P(pPrior);
  kf.restartLinearSteps();
  kf.restartUpdateTransition();

  // Zero convergence threshold forces all 4 iEKF iterations to execute so iterate decay is measured directly.
  std::array<double, 23> zeroEps{};
  zeroEps.fill(0.0);
  kf.init_dyn_share_context(
    get_f,
    df_dx,
    df_dw,
    [](void * ptr, state_ikfom & s, esekfom::dyn_share_datastruct<double> & data) {
      auto & c = *static_cast<IekfContext *>(ptr);
      c.iterPos.push_back(Eigen::Vector3d(s.pos));
      const Eigen::Matrix3d rot = s.rot.toRotationMatrix();
      const Eigen::Vector3d pos(s.pos);
      const Eigen::Vector3d vel(s.vel);
      const bool shifted = (pos - c.priorPos).norm() > kShiftThresh;
      const double gateKeep = shifted ? (1.0 - kBetaShift) : 1.0;

      c.rows.resize(c.samples->size());
      for (std::size_t i = 0; i < c.samples->size(); ++i) {
        const RawSample & smp = (*c.samples)[i];
        const auto & pl = (*c.planes)[smp.cluster];
        const Eigen::Vector3d velInc = (smp.time - kScanDt) * (vel - c.priorVel);
        const Eigen::Vector3d pWorld = rot * smp.bodyPoint + pos + velInc;
        auto & r = c.rows[i];
        r.cluster = smp.cluster;
        r.slot = smp.slot;
        r.time = smp.time;
        r.point = pWorld;
        r.h.head<3>() = pl.normal;
        r.h.tail<3>() = smp.bodyPoint.cross(rot.transpose() * pl.normal);
        r.opticalLever = r.h.tail<3>();
        // MAD/innovation gate shift after > 5 cm move attenuates residual slope by (1 - beta).
        r.residual = -gateKeep * pl.normal.dot(pWorld - pl.center);
        r.diagonalVariance = 2.5e-4;
      }
      auto & eq = c.solver.solve(c.rows, *c.planes);
      const auto score = c.solver.deskewScore(c.rows, kScanDt, c.scan.gyro_psd, c.scan.accel_psd);
      c.scan.velocity.topRows<6>() = score.velocity;
      c.scan.shared.topLeftCorner<6, 6>() = score.noise;
      c.scan.tail_shared.topLeftCorner<6, 6>() = score.tail_noise;
      c.scan.independent.setZero();
      c.scan.has_shared = !score.noise.isZero(0.0);
      data.pose_equations = &eq;
      data.keyframes = &c.prior;
      data.valid = true;
    },
    &ctx,
    3,
    zeroEps.data());

  // Verify pre-5.A control (frozen velocity residual, truncated K_x[:,12:15]=0, unguarded K_SKF) diverges > 0.7 m.
  double unguardedDisplacement = 0.0;
  {
    state_ikfom s0 = xInit;
    esekfom::dyn_share_datastruct<double> d0;
    ctx.iterPos.clear();
    // Evaluate once at prior to obtain baseline normal equations & unguarded SKF gain.
    const Eigen::Matrix3d rot0 = Eigen::Matrix3d::Identity();
    ctx.rows.resize(samples.size());
    for (std::size_t i = 0; i < samples.size(); ++i) {
      const auto & smp = samples[i];
      const auto & pl = planes[smp.cluster];
      const Eigen::Vector3d pWorld = rot0 * smp.bodyPoint + priorPos;
      auto & r = ctx.rows[i];
      r.cluster = smp.cluster;
      r.slot = smp.slot;
      r.time = smp.time;
      r.point = pWorld;
      r.h.head<3>() = pl.normal;
      r.h.tail<3>() = smp.bodyPoint.cross(pl.normal);
      r.opticalLever = r.h.tail<3>();
      r.residual = -pl.normal.dot(pWorld - pl.center);
      r.diagonalVariance = 2.5e-4;
    }
    const auto & eq0 = ctx.solver.solve(ctx.rows, planes);
    const auto score0 = ctx.solver.deskewScore(ctx.rows, kScanDt, ctx.scan.gyro_psd, ctx.scan.accel_psd);
    ctx.scan.velocity.topRows<6>() = score0.velocity;
    ctx.scan.shared.topLeftCorner<6, 6>() = score0.noise;
    ctx.scan.deskew_gamma = 1.0;
    lio_slam_core::CollectiveSkfUpdate<6, 23> rawUpd;
    const Cov ident23 = Cov::Identity();
    lio_slam_core::solveCollectiveGain(pPrior, ctx.prior, eq0, ident23, nullptr, rawUpd);
    const auto stat0 = lio_slam_core::whitenLidarStatistic(eq0);
    const Eigen::Matrix<double, 6, 6> m6Raw =
      stat0.modes * rawUpd.gain.topRows<6>() + rawUpd.velocityRows * rawUpd.gain.middleRows<3>(12);
    const double rhoRaw = Eigen::EigenSolver<Eigen::Matrix<double, 6, 6>>(m6Raw).eigenvalues().cwiseAbs().maxCoeff();
    ASSERT_GT(rhoRaw, 2.0);
    Cov kxTrunc = Cov::Zero();
    kxTrunc.leftCols<6>() = rawUpd.kActive;  // missing velocity cols 12..14!
    Eigen::Matrix<double, 23, 1> dx = Eigen::Matrix<double, 23, 1>::Zero();
    for (int it = 0; it < 4; ++it) {
      const bool sh = dx.head<3>().norm() > kShiftThresh;
      const double gk = sh ? (1.0 - kBetaShift) : 1.0;
      const Eigen::Matrix<double, 6, 1> zFrozen = gk * (stat0.z - stat0.modes * dx.head<6>());
      dx = rawUpd.gain * zFrozen + kxTrunc * dx;
    }
    unguardedDisplacement = dx.head<3>().norm();
    EXPECT_GT(unguardedDisplacement, 0.70);
    (void)s0;
    (void)d0;
  }

  ctx.iterPos.clear();
  double solveTime = 0.0;
  Filter::UpdateDiagnostics diag;
  kf.updateLidarScan(1.0, solveTime, &diag, ctx.scan, xInit);
  ASSERT_EQ(ctx.iterPos.size(), 4u);
  ctx.iterPos.push_back(Eigen::Vector3d(kf.get_x().pos));

  // 1. Reconstruct K_x from final clusteredPoseUpdate() and verify take_clustered_gain populated cols 12..14
  //    (via exact match with diagnostics.correction_projection_row_norm) and rho(K_x) <= 0.950001 < 1.0.
  const auto & lu = kf.clusteredPoseUpdate();
  EXPECT_GT(lu.velocityRows.norm(), 1.0);
  Cov kxActual = Cov::Zero();
  kxActual.leftCols<6>() = lu.kActive;
  kxActual.middleCols<3>(12).noalias() = lu.gain * lu.velocityRows;
  for (int row = 0; row < 23; ++row) {
    EXPECT_NEAR(diag.correction_projection_row_norm(row), kxActual.row(row).norm(), 1e-13) << "row=" << row;
  }
  const double rhoKx = Eigen::EigenSolver<Cov>(kxActual).eigenvalues().cwiseAbs().maxCoeff();
  EXPECT_LE(rhoKx, 0.950001);
  EXPECT_GT(rhoKx, 0.85);

  // 2. Iterate step norms decrease monotonically with ||dpos_3|| < 0.25 * ||dpos_0|| (zero runaway).
  const double step0 = (ctx.iterPos[1] - ctx.iterPos[0]).norm();
  const double step1 = (ctx.iterPos[2] - ctx.iterPos[1]).norm();
  const double step2 = (ctx.iterPos[3] - ctx.iterPos[2]).norm();
  const double step3 = (ctx.iterPos[4] - ctx.iterPos[3]).norm();
  EXPECT_GT(step0, kShiftThresh);
  EXPECT_LT(step1, step0);
  EXPECT_LT(step2, step1);
  EXPECT_LT(step3, step2);
  EXPECT_LT(step3, 0.25 * step0);
  EXPECT_LT((Eigen::Vector3d(kf.get_x().pos) - priorPos).norm(), 0.20);

  // 3. Posterior covariance satisfies P^+ <= P_gain and P_ba^+ <= P_ba^- (zero global-anchor drift leakage).
  const double gamma =
    (std::isfinite(ctx.scan.deskew_gamma) && ctx.scan.deskew_gamma > 0.0) ? ctx.scan.deskew_gamma : 1.0;
  const Cov pGain = pPrior + gamma * ctx.scan.process;
  const Cov pPost = kf.get_P();
  const double minDiffEig =
    Eigen::SelfAdjointEigenSolver<Cov>(0.5 * ((pGain - pPost) + (pGain - pPost).transpose())).eigenvalues().minCoeff();
  EXPECT_GE(minDiffEig, -1e-14);
  for (int ax = 0; ax < 3; ++ax) {
    EXPECT_LE(pPost(18 + ax, 18 + ax), pPrior(18 + ax, 18 + ax) + 1e-18) << "ba axis=" << ax;
  }
}
