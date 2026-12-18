#include <rclcpp/context.hpp>
#include <rclcpp/node.hpp>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <memory>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "IMU_Processing.hpp"
#include "frontend_export_witness.hpp"
#include "frontend_measurement.hpp"
#include "frontend_parameters_ros.hpp"
#include "imu_initialization_validity.hpp"
#include "reanchor_gate.hpp"
#include "rp_consider.hpp"
#include "scan_time_policy.hpp"
#include "seed_frame_covariance.hpp"
#include "stationary_gravity_rows.hpp"

namespace
{
// The one rclcpp::Context of this binary. rclcpp (Humble) leaves every context but the most recent in an
// unreachable reference cycle once it has hosted a node and been shut down, so a context per case leaks all but
// the last one. A process has one context anyway; its own destructor shuts it down at exit.
std::shared_ptr<rclcpp::Context> sharedContext()
{
  static const std::shared_ptr<rclcpp::Context> context = [] {
    auto value = std::make_shared<rclcpp::Context>();
    value->init(0, nullptr);
    return value;
  }();
  return context;
}

MeasureGroup scan(double begin)
{
  MeasureGroup result;
  result.lidar_beg_time = begin;
  result.lidar_end_time = begin + 0.1;
  result.lidar = std::make_shared<PointCloudXYZI>();
  PointType point{};
  point.x = 1.0f;
  point.curvature = 100.0f;
  result.lidar->push_back(point);
  return result;
}
void addImu(MeasureGroup & scan, double stamp)
{
  auto imu = std::make_shared<sensor_msgs::msg::Imu>();
  imu->header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(stamp * 1e9)));
  imu->linear_acceleration.z = 9.81;
  scan.imu.push_back(imu);
}
void addImu(MeasureGroup & scan, double stamp, const V3D & acc, const V3D & gyro)
{
  auto imu = std::make_shared<sensor_msgs::msg::Imu>();
  imu->header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(stamp * 1e9)));
  imu->linear_acceleration.x = acc.x();
  imu->linear_acceleration.y = acc.y();
  imu->linear_acceleration.z = acc.z();
  imu->angular_velocity.x = gyro.x();
  imu->angular_velocity.y = gyro.y();
  imu->angular_velocity.z = gyro.z();
  scan.imu.push_back(imu);
}

// Cases that need an initialised filter rather than the still window take the window's shortest form: ten still
// samples.
void initializeOnTenStillSamples(ImuProcess & process)
{
  process.init_static_params.minSamples = MAX_INI_COUNT;
  process.init_static_params.minDurationS = 1e-3;
}

// What the IMU processing writes to std::cerr while this lives.
class CerrCapture
{
public:
  CerrCapture() : original_(std::cerr.rdbuf(text_.rdbuf())) {}
  ~CerrCapture() { std::cerr.rdbuf(original_); }
  CerrCapture(const CerrCapture &) = delete;
  CerrCapture & operator=(const CerrCapture &) = delete;
  std::string text() const { return text_.str(); }

private:
  std::ostringstream text_;
  std::streambuf * original_;
};

// An initialised filter at rest (world frame = IMU frame), then moving at 1 m/s along x with a small covariance:
// the state an IMU gap interrupts.
struct GapFixture
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  ImuProcess process;
  Filter filter;
  PointCloudXYZI::Ptr output = std::make_shared<PointCloudXYZI>();

  explicit GapFixture(bool prior, double initializationBegin = 10.0)
  {
    process.coverage_params = {2.0, 0.1};
    process.gap_params.enabled = prior;
    process.gap_params.min_gap_s = 0.05;  // the 80 ms stretches below are gaps
    process.set_acc_cov(V3D::Constant(0.1));
    process.set_gyr_cov(V3D::Constant(0.1));
    double epsilon[23];
    std::fill(std::begin(epsilon), std::end(epsilon), 0.001);
    filter.init_dyn_share(
      get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon);
    initializeOnTenStillSamples(process);
    auto init = scan(initializationBegin);
    for (int i = 0; i < 20; ++i)
      addImu(init, initializationBegin + i * 0.005);
    EXPECT_FALSE(process.Process(init, filter, output));
    auto state = filter.get_x();
    state.vel = V3D(1.0, 0.0, 0.0);
    filter.change_x(state);
    Filter::cov P = Filter::cov::Identity() * 1e-4;
    filter.change_P(P);
  }
};

// The scan (10.6, 10.7] after an IMU gap from the last initialisation sample (10.095) to 10.6: the sample that ends
// the gap carries a 5 m/s^2 gait impulse along x and a 1 rad/s yaw rate, the rest of the scan is at rest.
MeasureGroup scanAfterGap()
{
  auto after = scan(10.6);
  addImu(after, 10.6, V3D(5.0, 0.0, 9.81), V3D(0.0, 0.0, 1.0));
  for (int i = 1; i <= 20; ++i)
    addImu(after, 10.6 + i * 0.005);
  return after;
}

double yawOf(const state_ikfom & s)
{
  const M3D R = s.rot.toRotationMatrix();
  return std::atan2(R(1, 0), R(0, 0));
}

struct StaticInitFixture
{
  ImuProcess process;
  GapFixture::Filter filter;
  PointCloudXYZI::Ptr output = std::make_shared<PointCloudXYZI>();
  double rawAccelZ = 9.81;

  StaticInitFixture()
  {
    process.init_still_timeout_s = 0.5;
    process.set_acc_cov(V3D::Constant(0.1));
    process.set_gyr_cov(V3D::Constant(0.1));
    double epsilon[23];
    std::fill(std::begin(epsilon), std::end(epsilon), 0.001);
    filter.init_dyn_share(
      get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon);
  }

  MeasureGroup input(int frame, bool moving = false, double origin = 10.0)
  {
    auto result = scan(origin + frame * 0.1);
    for (int i = frame == 0 ? 0 : 1; i <= 20; ++i) {
      const double x = moving ? (i % 2 == 0 ? 1.0 : -1.0) : 0.0;
      addImu(result, origin + (frame * 20 + i) * 0.005, V3D(x, 0.0, rawAccelZ), V3D(0.0, 0.0, moving ? 0.2 : 0.0));
    }
    // Include both the point-derived end and the actual nanosecond-quantized IMU tail.
    result.lidar_end_time = std::max(result.lidar_end_time, rclcpp::Time(result.imu.back()->header.stamp).seconds());
    return result;
  }
};
}  // namespace

TEST(ImuProcessValidity, T13SustainedStillInitializesAtFirstOneSecondFrameEnd)
{
  StaticInitFixture f;
  f.process.init_still_timeout_s = 90.0;
  int completeFrame = -1;
  for (int frame = 0; frame < 15; ++frame) {
    const bool processed = f.process.Process(f.input(frame), f.filter, f.output);
    if (frame < 9) {
      EXPECT_FALSE(processed);
      EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationAccumulated);
    } else if (frame == 9) {
      EXPECT_FALSE(processed);
      EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
      completeFrame = frame;
    } else {
      EXPECT_TRUE(processed) << "frame=" << frame
                             << " reason=" << fast_lio::imuProcessReasonName(f.process.lastOutcome().reason);
    }
    EXPECT_FALSE(f.process.initializationDegraded());
  }
  EXPECT_EQ(completeFrame, 9);
}

TEST(ImuProcessValidity, RawLivoxProfilesInitializeAtOneSecondWithoutDegradation)
{
  const auto context = sharedContext();
  for (const char * profile : {"avia.yaml", "horizon.yaml", "mid360.yaml", "mower.yaml", "mower_flat.yaml"}) {
    SCOPED_TRACE(profile);
    rclcpp::NodeOptions options;
    options.context(context);
    options.arguments({"--ros-args", "--params-file", std::string(ROOT_DIR) + "config/" + profile});
    rclcpp::Node node("laser_mapping", options);
    fast_lio::FrontendParameters parameters;
    fast_lio::FrontendStartup startup;
    parameters.declareFront(node);
    parameters.readImuInit(node, startup);

    StaticInitFixture f;
    f.process.init_static_params = startup.imu_init_static_params;
    f.process.init_still_tol = startup.imu_init_still_tol;
    f.process.init_still_timeout_s = startup.imu_init_still_timeout_s;
    f.rawAccelZ = 1.0;  // Stationary Livox measurement in g, independent of the profile's expected magnitude.
    for (int frame = 0; frame < 10; ++frame)
      f.process.Process(f.input(frame), f.filter, f.output);
    EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
    EXPECT_FALSE(f.process.initializationDegraded());
  }
}

TEST(ImuProcessValidity, T14MovingTimeoutCompletesWarnsAndDegradationSurvivesReset)
{
  StaticInitFixture f;
  std::ostringstream frameReasons;
  const auto recordReason = [&f, &frameReasons](const char * phase, int frame) {
    const auto reason = f.process.lastOutcome().reason;
    frameReasons << phase << " frame=" << frame << " reason=" << static_cast<int>(reason) << " ("
                 << fast_lio::imuProcessReasonName(reason) << ")\n";
  };
  for (int frame = 0; frame <= 6; ++frame) {
    bool processed = false;
    std::string warnings;
    {
      const CerrCapture capture;
      processed = f.process.Process(f.input(frame, true), f.filter, f.output);
      warnings = capture.text();
    }
    recordReason("moving", frame);
    SCOPED_TRACE(frameReasons.str());
    EXPECT_FALSE(processed);
    EXPECT_EQ(f.process.lastOutcome().reason,
              frame <= 5 ? fast_lio::ImuProcessReason::kInitializationMotion
                         : fast_lio::ImuProcessReason::kInitializationComplete);
    EXPECT_EQ(f.process.initializationDegraded(), frame == 6);
    // Only the scan past the timeout initialises, and it warns.
    EXPECT_EQ(warnings.find("[IMU-INIT] WARN still-gate timeout") != std::string::npos, frame == 6) << warnings;
  }
  // Timeout retains the current batch's legacy mean/bias and covariance calculation.
  EXPECT_DOUBLE_EQ(f.filter.get_x().bg.z(), 0.2) << frameReasons.str();
  const S2 expectedGravity(V3D(0.0, 0.0, -fast_lio::G_m_s2));
  EXPECT_DOUBLE_EQ(f.filter.get_x().grav.get_vect().z(), expectedGravity.get_vect().z()) << frameReasons.str();
  EXPECT_EQ(f.process.cov_acc, V3D::Constant(0.1)) << frameReasons.str();
  f.process.Reset();
  EXPECT_TRUE(f.process.initializationDegraded()) << frameReasons.str();
  f.process.init_still_timeout_s = 90.0;
  for (int frame = 0; frame < 10; ++frame) {
    const bool processed = f.process.Process(f.input(frame, false, 20.0), f.filter, f.output);
    recordReason("after_reset", frame);
    SCOPED_TRACE(frameReasons.str());
    EXPECT_FALSE(processed);
  }
  SCOPED_TRACE(frameReasons.str());
  EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
  EXPECT_TRUE(f.process.initializationDegraded());
}

TEST(ImuProcessValidity, T20FirstLateStillFrameDegradesOnlyBeforeWindowIsReady)
{
  for (const bool degraded : {false, true}) {
    StaticInitFixture f;
    f.process.init_still_timeout_s = degraded ? 0.75 : 0.85;
    const int completeFrame = degraded ? 8 : 9;
    const auto first = f.input(0);
    const double firstStamp = rclcpp::Time(first.imu.front()->header.stamp).seconds();
    for (int frame = 0; frame < 15; ++frame) {
      SCOPED_TRACE(::testing::Message() << "timeout=" << f.process.init_still_timeout_s << " frame=" << frame);
      const auto input = f.input(frame);
      const double elapsed = input.lidar_beg_time - first.lidar_beg_time;
      const double duration = rclcpp::Time(input.imu.back()->header.stamp).seconds() - firstStamp;
      const bool processed = f.process.Process(input, f.filter, f.output);
      if (frame < completeFrame) {
        EXPECT_LE(elapsed, f.process.init_still_timeout_s);
        EXPECT_LT(duration, 1.0);
        EXPECT_FALSE(processed);
        EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationAccumulated);
        EXPECT_FALSE(f.process.initializationDegraded());
      } else if (frame == completeFrame) {
        EXPECT_GT(elapsed, f.process.init_still_timeout_s);
        if (degraded)
          EXPECT_LT(duration, 1.0);
        else
          EXPECT_GE(duration, 1.0);
        EXPECT_FALSE(processed);
        EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
        EXPECT_EQ(f.process.initializationDegraded(), degraded);
      } else {
        EXPECT_TRUE(processed) << fast_lio::imuProcessReasonName(f.process.lastOutcome().reason);
        EXPECT_EQ(f.process.initializationDegraded(), degraded);
      }
    }
  }
}

TEST(ImuProcessValidity, SustainedInvalidBatchDiscardsTheSameGravityWindow)
{
  StaticInitFixture f;
  f.process.init_still_timeout_s = 90.0;
  EXPECT_FALSE(f.process.Process(f.input(0), f.filter, f.output));
  auto bad = f.input(1);
  auto corrupt = std::make_shared<sensor_msgs::msg::Imu>(*bad.imu.front());
  corrupt->linear_acceleration.x = std::numeric_limits<double>::quiet_NaN();
  bad.imu.front() = corrupt;
  EXPECT_FALSE(f.process.Process(bad, f.filter, f.output));
  EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInvalidImu);
  for (int frame = 2; frame <= 11; ++frame) {
    EXPECT_FALSE(f.process.Process(f.input(frame), f.filter, f.output));
    EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationAccumulated);
  }
  EXPECT_FALSE(f.process.Process(f.input(12), f.filter, f.output));
  EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
}

TEST(ImuProcessValidity, EmptyInputClearsPreviouslyPopulatedOutputWithoutChangingState)
{
  ImuProcess process;
  esekfom::esekf<state_ikfom, 12, input_ikfom> filter;
  auto output = std::make_shared<PointCloudXYZI>();
  output->push_back(PointType{});
  const auto before = filter.get_x().pos;
  EXPECT_FALSE(process.Process(scan(10.0), filter, output));
  EXPECT_EQ(process.lastOutcome().disposition, fast_lio::ImuDisposition::kUncommitted);
  EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kNoImu);
  EXPECT_TRUE(output->empty());
  EXPECT_EQ(filter.get_x().pos, before);
}

TEST(ImuProcessValidity, InitializationCommitsTimeAndEqualEndNeverReusesOutput)
{
  ImuProcess process;
  initializeOnTenStillSamples(process);
  process.set_acc_cov(V3D::Constant(0.1));
  process.set_gyr_cov(V3D::Constant(0.1));
  esekfom::esekf<state_ikfom, 12, input_ikfom> filter;
  auto input = scan(10.0);
  for (int i = 0; i <= 20; ++i)
    addImu(input, 10.0 + i * 0.005);
  auto output = std::make_shared<PointCloudXYZI>();
  EXPECT_FALSE(process.Process(input, filter, output));
  EXPECT_DOUBLE_EQ(process.lastProcessedEnd(), input.lidar_end_time);
  EXPECT_EQ(process.lastOutcome().disposition, fast_lio::ImuDisposition::kCommitted);
  EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
  output->push_back(PointType{});
  EXPECT_FALSE(process.Process(input, filter, output));
  EXPECT_TRUE(output->empty());
  EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kNonadvancing);
  process.Reset();
  EXPECT_LT(process.lastProcessedEnd(), 0.0);
}

TEST(ImuProcessValidity, SuccessfulScanThenDuplicateAndGapCannotReuseOrPropagateOldOutput)
{
  ImuProcess process;
  initializeOnTenStillSamples(process);
  process.coverage_params = {0.1, 0.01};
  process.set_acc_cov(V3D::Constant(0.1));
  process.set_gyr_cov(V3D::Constant(0.1));
  esekfom::esekf<state_ikfom, 12, input_ikfom> filter;
  double epsilon[23];
  std::fill(std::begin(epsilon), std::end(epsilon), 0.001);
  filter.init_dyn_share(get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon);
  auto output = std::make_shared<PointCloudXYZI>();
  auto init = scan(10.0);
  for (int i = 0; i < 20; ++i)
    addImu(init, 10.0 + i * 0.005);
  EXPECT_FALSE(process.Process(init, filter, output));
  auto good = scan(10.1);
  for (int i = 0; i < 20; ++i)
    addImu(good, 10.1 + i * 0.005);
  ASSERT_TRUE(process.Process(good, filter, output));
  EXPECT_EQ(process.lastOutcome().disposition, fast_lio::ImuDisposition::kCommitted);
  EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kProcessed);
  EXPECT_TRUE(process.lastOutcome().producedOutput);
  ASSERT_FALSE(output->empty());
  const auto state_before = filter.get_x();
  good.imu.clear();
  EXPECT_FALSE(process.Process(good, filter, output));
  EXPECT_TRUE(output->empty());
  EXPECT_EQ(filter.get_x().pos, state_before.pos);

  auto gap = scan(14.1);
  for (int i = 0; i < 20; ++i)
    addImu(gap, 14.1 + i * 0.005);
  fast_lio::ProcessAudit audit{};
  EXPECT_FALSE(process.Process(gap, filter, output, &audit));
  EXPECT_TRUE(audit.completed && audit.history_evaluated && audit.history_erase_completed);
  EXPECT_FALSE(audit.deskew_completed);
  EXPECT_EQ(audit.history_retained_points, gap.lidar->size());
  EXPECT_EQ(audit.reason, fast_lio::ImuProcessReason::kCoverageGap);
  EXPECT_EQ(audit.fc_after_bits, fast_lio::admissionDoubleBits(gap.lidar_end_time));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kCoverageGap);
  EXPECT_EQ(process.lastOutcome().disposition, fast_lio::ImuDisposition::kCommitted);
  EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kCoverageGap);
  EXPECT_TRUE(output->empty());
  EXPECT_EQ(filter.get_x().pos, state_before.pos);
  EXPECT_EQ(filter.get_x().vel, state_before.vel);
  EXPECT_DOUBLE_EQ(process.lastProcessedEnd(), gap.lidar_end_time);

  auto recovery = scan(14.2);
  for (int i = 0; i < 20; ++i)
    addImu(recovery, 14.2 + i * 0.005);
  EXPECT_TRUE(process.Process(recovery, filter, output));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kProcessed);
  EXPECT_TRUE(filter.get_x().pos.allFinite());
  EXPECT_NEAR(filter.get_x().pos.norm(), 0.0, 0.0001);
}

TEST(ImuProcessValidity, CoverageRecoveryRequiresThreeMatchesAgainstFrozenMap)
{
  fast_lio::ReanchorGate gate;
  fast_lio::ReanchorParams params;
  const auto dropped = fast_lio::updateReanchorGate(&gate, true, 0, 0.0, 14.2, params);
  EXPECT_TRUE(dropped.map_frozen);
  EXPECT_TRUE(dropped.degraded);
  for (int i = 0; i < 2; ++i) {
    const auto confirming = fast_lio::updateReanchorGate(&gate, false, 300, 0.01, 14.3 + i * 0.1, params);
    EXPECT_TRUE(confirming.map_frozen);
    EXPECT_TRUE(confirming.degraded);
  }
  const auto recovered = fast_lio::updateReanchorGate(&gate, false, 300, 0.01, 14.5, params);
  EXPECT_TRUE(recovered.just_reanchored);
  EXPECT_FALSE(recovered.degraded);
}

TEST(ImuProcessValidity, ShortScanWithOnlyOldImuDoesNotIntegrateCommittedTimeTwice)
{
  ImuProcess process;
  initializeOnTenStillSamples(process);
  process.coverage_params = {0.1, 0.01};
  process.set_acc_cov(V3D::Constant(0.1));
  process.set_gyr_cov(V3D::Constant(0.1));
  esekfom::esekf<state_ikfom, 12, input_ikfom> filter;
  double epsilon[23];
  std::fill(std::begin(epsilon), std::end(epsilon), 0.001);
  filter.init_dyn_share(get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon);
  auto output = std::make_shared<PointCloudXYZI>();
  auto init = scan(10.0);
  for (int i = 0; i < 20; ++i)
    addImu(init, 10.0 + i * 0.005);
  EXPECT_FALSE(process.Process(init, filter, output));
  auto state = filter.get_x();
  state.vel = V3D(1.0, 0.0, 0.0);
  filter.change_x(state);
  auto short_scan = scan(10.1);
  short_scan.lidar->points[0].curvature = 2.0f;
  short_scan.lidar_end_time = short_scan.lidar_beg_time + 0.002;
  addImu(short_scan, 10.095);  // repeated retained sample, older than committed end
  ASSERT_TRUE(process.Process(short_scan, filter, output));
  EXPECT_NEAR(filter.get_x().pos.x(), state.pos.x() + 0.002, 1e-12);
}

TEST(ImuProcessValidity, GapPriorHoldsTheVelocityRotatesWithTheGyroAndInflatesTheCovariance)
{
  GapFixture f(true);
  ASSERT_TRUE(f.process.Process(scanAfterGap(), f.filter, f.output));
  const auto x = f.filter.get_x();
  // The gait impulse is not integrated over the 0.5 s gap: only its own 5 ms segment adds 2.5 * 0.005 m/s.
  EXPECT_NEAR((x.vel - V3D(1.0, 0.0, 0.0)).norm(), 0.0, 0.02);
  // ...while the gyro average (0.5 rad/s over 0.5 s, then 5 ms more) still turns the state.
  EXPECT_NEAR(yawOf(x), 0.5 * 0.5 + 0.5 * 0.005, 1e-3);
  // Constant velocity from 10.1 to 10.7.
  EXPECT_NEAR(x.pos.x(), 0.6, 0.01);
  EXPECT_NEAR(x.pos.z(), 0.0, 1e-4);  // Static specific force balances the normalized S2 gravity.
  const auto & summary = f.process.gap_summary;
  EXPECT_EQ(summary.gaps, 1);
  EXPECT_NEAR(summary.longest_s, 0.5, 1e-6);
  // P carries the gap: (a T)^2 = 0.25 horizontally, (0.2 T)^2 = 0.01 vertically, (0.5 a T^2)^2 on position and the
  // yaw rate's (10 deg/s T)^2 = 0.0076, on top of the 1e-4 start. The noise is each sample's reading error, its
  // density over the 5 ms sample period (0.1 / 0.005 = 20 at this test's densities), charged once over the span of
  // the pair that drives a step (imu_exact_discretization.hpp): 0.5 (span / h) (20 + 20) per unit h^2. Across the gap
  // the velocity is held, so no force reading enters it, while the one gyro pair (0.505 s apart) is held over the
  // 0.5 s: 0.5 (0.505 / 0.5) 40 0.5^2 = 5.05 rad^2 on the attitude. The 0.1 s after the gap tilts gravity through
  // that attitude error, g^2 5.05 0.1^2 = 4.86 horizontally, and adds its own force readings, 20 steps of
  // 0.5 40 0.005^2 = 0.01 on every axis, with the gait impulse's 2.5 m/s^2 turned by the attitude error over its
  // 5 ms step (0.0008 vertically): about 5.1 horizontally and 0.021 vertically.
  const auto P = f.filter.get_P();
  EXPECT_GT(P(12, 12), 5.0);
  EXPECT_LT(P(12, 12), 5.2);
  EXPECT_GT(P(14, 14), 0.020);
  EXPECT_LT(P(14, 14), 0.022);
  EXPECT_GT(P(0, 0), 0.0156);
  EXPECT_GT(P(5, 5), 0.03);
  EXPECT_TRUE(P.allFinite());
}

TEST(ImuProcessValidity, WithoutTheGapPriorTheBracketingImpulseBecomesVelocity)
{
  // The upstream single-step integration this prior replaces: the mean of the two bracketing samples (2.5 m/s^2)
  // is integrated for the whole 0.5 s, the 0826 failure in miniature.
  GapFixture f(false);
  ASSERT_TRUE(f.process.Process(scanAfterGap(), f.filter, f.output));
  EXPECT_NEAR(f.filter.get_x().vel.x(), 1.0 + 1.25, 0.05);
  EXPECT_EQ(f.process.gap_summary.gaps, 0);
}

TEST(ImuProcessValidity, GapPriorDeskewsFromWhereThePlatformWasAtTheScanStart)
{
  // The IMU resumes 50 ms into the scan (10.65), so nothing covers 10.1..10.65: the first deskew pose must be the
  // state carried to the scan start (x = 0.5), not the one left at the previous scan's end (x = 0).
  const auto make_scan = []() {
    auto late = scan(10.6);
    late.lidar->points[0].curvature = 20.0f;  // one point at 20 ms, 1 m ahead
    for (int i = 0; i <= 10; ++i)
      addImu(late, 10.65 + i * 0.005);
    return late;
  };
  GapFixture with(true);
  ASSERT_TRUE(with.process.Process(make_scan(), with.filter, with.output));
  ASSERT_EQ(with.output->size(), 1u);
  EXPECT_NEAR(with.filter.get_x().pos.x(), 0.6, 1e-3);
  // observed at x = 0.52 + 1, expressed in the scan-end frame at x = 0.6
  EXPECT_NEAR(with.output->points[0].x, 0.92, 2e-3);
  EXPECT_NEAR(with.process.gap_summary.longest_s, 0.55, 1e-6);

  GapFixture without(false);
  ASSERT_TRUE(without.process.Process(make_scan(), without.filter, without.output));
  ASSERT_EQ(without.output->size(), 1u);
  // The ordinary integrator now timestamps its seed at the real previous
  // state epoch too. Constant velocity is deskewed correctly in either mode.
  EXPECT_NEAR(without.output->points[0].x, 0.92, 2e-3);
}

TEST(ImuProcessValidity, GapPriorHoldsTheVelocityPastTheLastSampleOfAScan)
{
  GapFixture f(true);
  auto early = scan(10.1);
  for (int i = 0; i < 4; ++i)
    addImu(early, 10.1 + i * 0.005);
  addImu(early, 10.12, V3D(3.0, 0.0, 9.81), V3D::Zero());  // then nothing until after the scan end (80 ms)
  ASSERT_TRUE(f.process.Process(early, f.filter, f.output));
  // Only the 5 ms segment ending at the impulse sees it (1.5 m/s^2 mean); upstream would extrapolate it 80 ms more.
  EXPECT_NEAR(f.filter.get_x().vel.x(), 1.0 + 1.5 * 0.005, 1e-3);
  EXPECT_EQ(f.process.gap_summary.gaps, 1);
  EXPECT_NEAR(f.process.gap_summary.longest_s, 0.08, 1e-6);
}

TEST(ImuProcessValidity, GapBeyondTheCoverageLimitIsStillSkippedWithThePriorOn)
{
  GapFixture f(true);
  const auto before = f.filter.get_x();
  auto late = scan(13.2);
  for (int i = 0; i < 20; ++i)
    addImu(late, 13.2 + i * 0.005);  // 3.1 s after the last sample, beyond imu_coverage.max_gap_s = 2
  EXPECT_FALSE(f.process.Process(late, f.filter, f.output));
  EXPECT_EQ(f.process.lastStatus(), ImuProcess::ProcessStatus::kCoverageGap);
  EXPECT_EQ(f.filter.get_x().pos, before.pos);
  EXPECT_EQ(f.filter.get_x().vel, before.vel);
  EXPECT_EQ(f.process.gap_summary.gaps, 0);
}

TEST(ImuProcessValidity, GapPriorCarriesAScanWithoutImuSamplesWhenAsked)
{
  // The lidar keeps recording through an IMU dropout (m20 0826: nine scans between 352.1 and 353.0 s had no IMU
  // sample). With imu_gap_empty_scans such a scan is propagated at the held velocity and the last angular rate
  // instead of being dropped unregistered.
  for (const bool carry : {true, false}) {
    GapFixture f(true);
    f.process.gap_params.empty_scans = carry;
    auto turning = scan(10.1);
    for (int i = 0; i < 20; ++i)
      addImu(turning, 10.1 + i * 0.005, V3D(0.0, 0.0, 9.81), V3D(0.0, 0.0, 0.5));
    ASSERT_TRUE(f.process.Process(turning, f.filter, f.output));
    EXPECT_NEAR(yawOf(f.filter.get_x()), 0.05, 1e-3);
    const auto before = f.filter.get_x();
    EXPECT_EQ(f.process.bridgesEmptyScan(10.3), carry);
    const bool processed = f.process.Process(scan(10.2), f.filter, f.output);
    ASSERT_EQ(processed, carry);
    if (!carry) {
      EXPECT_EQ(f.filter.get_x().pos, before.pos);  // dropped as before
      EXPECT_EQ(f.process.gap_summary.gaps, 0);
      continue;
    }
    const auto x = f.filter.get_x();
    EXPECT_FALSE(f.output->empty());
    EXPECT_NEAR((x.vel - V3D(1.0, 0.0, 0.0)).norm(), 0.0, 1e-3);  // held
    EXPECT_NEAR(x.pos.x(), 0.2, 2e-3);                            // 10.1 -> 10.3 at 1 m/s
    EXPECT_NEAR(yawOf(x), 0.10, 1e-3);                            // the last rate, held for 0.1 s
    EXPECT_EQ(f.process.gap_summary.gaps, 1);
    EXPECT_NEAR(f.process.gap_summary.longest_s, 0.1, 1e-6);
    EXPECT_NEAR(f.process.gap_summary.longest_interval_s, 0.105, 1e-6);  // since the last sample at 10.195
  }
}

TEST(ImuProcessValidity, EmptyScansAreCarriedOnlyInsideTheCoverageLimit)
{
  GapFixture f(true);
  f.process.gap_params.empty_scans = true;
  EXPECT_TRUE(f.process.bridgesEmptyScan(10.095 + 1.9));
  EXPECT_FALSE(f.process.bridgesEmptyScan(10.095 + 2.1));  // imu_coverage.max_gap_s = 2
  EXPECT_FALSE(f.process.bridgesEmptyScan(10.0));          // not after the last sample
  const auto before = f.filter.get_x();
  EXPECT_FALSE(f.process.Process(scan(12.2), f.filter, f.output));
  EXPECT_EQ(f.filter.get_x().pos, before.pos);
  ImuProcess uninitialised;
  uninitialised.gap_params.enabled = true;
  uninitialised.gap_params.empty_scans = true;
  EXPECT_FALSE(uninitialised.bridgesEmptyScan(1.0));
}

TEST(ImuProcessValidity, GapPriorExtrapolatesOnlyTheRotationAboutGravity)
{
  // The last samples roll at 0.5 rad/s and turn at 0.5 rad/s, then the IMU stops 80 ms before the scan end: the turn
  // is carried on, the gait's roll rate is not.
  GapFixture f(true);
  auto rocking = scan(10.1);
  for (int i = 0; i <= 4; ++i)
    addImu(rocking, 10.1 + i * 0.005, V3D(0.0, 0.0, 9.81), V3D(0.5, 0.0, 0.5));
  ASSERT_TRUE(f.process.Process(rocking, f.filter, f.output));
  const M3D R = f.filter.get_x().rot.toRotationMatrix();
  EXPECT_NEAR(std::atan2(R(2, 1), R(2, 2)), 0.5 * 0.02, 1e-3);  // rolled only while samples were there
  EXPECT_NEAR(yawOf(f.filter.get_x()), 0.5 * 0.1, 2e-3);        // turned for the whole scan
  EXPECT_NEAR(f.process.gap_summary.longest_s, 0.08, 1e-6);
}

namespace
{
using InitFilter = esekfom::esekf<state_ikfom, 12, input_ikfom>;

void expectUnchangedInitialization(const InitFilter & filter,
                                   const state_ikfom & before,
                                   const InitFilter::cov & covariance)
{
  const auto after = filter.get_x();
  EXPECT_TRUE(fast_lio::finiteInitializationState(after));
  EXPECT_EQ(after.pos, before.pos);
  EXPECT_EQ(after.vel, before.vel);
  EXPECT_EQ(after.bg, before.bg);
  EXPECT_EQ(after.ba, before.ba);
  EXPECT_EQ(after.offset_T_L_I, before.offset_T_L_I);
  EXPECT_EQ(after.rot.toRotationMatrix(), before.rot.toRotationMatrix());
  EXPECT_EQ(after.offset_R_L_I.toRotationMatrix(), before.offset_R_L_I.toRotationMatrix());
  EXPECT_EQ(after.grav.get_vect(), before.grav.get_vect());
  EXPECT_TRUE(filter.get_P().allFinite());
  EXPECT_EQ(filter.get_P(), covariance);
}

void configureInitialization(ImuProcess & process, InitFilter & filter)
{
  initializeOnTenStillSamples(process);
  process.set_acc_cov(V3D::Constant(0.1));
  process.set_gyr_cov(V3D::Constant(0.1));
  process.coverage_params = {0.2, 0.01};
  double epsilon[23];
  std::fill(std::begin(epsilon), std::end(epsilon), 0.001);
  filter.init_dyn_share(get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon);
  // A nondefault covariance detects an otherwise silent partial init commit.
  InitFilter::cov covariance = InitFilter::cov::Identity() * 0.123;
  filter.change_P(covariance);
}
}  // namespace

TEST(ImuProcessValidity, InvalidGravityWindowCannotCommitOrCompleteRegardlessOfTimeout)
{
  for (const double timeout : {20.0, -1.0}) {
    for (const double acceleration : {0.0, 1e-9, 1e-6, 1e308}) {
      SCOPED_TRACE(::testing::Message() << timeout << "/" << acceleration);
      ImuProcess process;
      InitFilter filter;
      configureInitialization(process, filter);
      process.init_still_timeout_s = timeout;
      const auto before = filter.get_x();
      const auto covariance = filter.get_P();
      auto output = std::make_shared<PointCloudXYZI>();
      auto bad = scan(10.0);
      for (int i = 0; i < 20; ++i)
        addImu(bad, 10.0 + i * 0.005, V3D(0, 0, acceleration), V3D::Zero());
      EXPECT_FALSE(process.Process(bad, filter, output));
      EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
      EXPECT_EQ(process.lastOutcome().disposition, fast_lio::ImuDisposition::kCommitted);
      EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationInvalidMean);
      EXPECT_DOUBLE_EQ(process.lastProcessedEnd(), bad.lidar_end_time);
      EXPECT_TRUE(output->empty());
      expectUnchangedInitialization(filter, before, covariance);
      // Invalid windows are consumed, and neither replay nor an older scan may
      // be counted towards a replacement window.
      EXPECT_FALSE(process.Process(bad, filter, output));
      EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kRejected);
      EXPECT_DOUBLE_EQ(process.lastProcessedEnd(), bad.lidar_end_time);
      auto older = scan(9.0);
      addImu(older, 9.0);
      EXPECT_FALSE(process.Process(older, filter, output));
      expectUnchangedInitialization(filter, before, covariance);

      auto one = scan(10.1);
      addImu(one, 10.195);
      EXPECT_FALSE(process.Process(one, filter, output));
      EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
      EXPECT_DOUBLE_EQ(process.lastProcessedEnd(), one.lidar_end_time);
      // A second single sample must still initialize. If the 20 rejected
      // samples survived in N, the first good sample would finish init and
      // this call would propagate instead.
      auto second = scan(10.2);
      addImu(second, 10.295);
      EXPECT_FALSE(process.Process(second, filter, output));
      EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
      auto fresh = scan(10.3);
      for (int i = 0; i < 20; ++i)
        addImu(fresh, 10.3 + i * 0.005);
      EXPECT_FALSE(process.Process(fresh, filter, output));
      EXPECT_TRUE(fast_lio::finiteInitializationState(filter.get_x()));
      EXPECT_TRUE(filter.get_P().allFinite());
      auto propagation = scan(10.4);
      for (int i = 0; i < 20; ++i)
        addImu(propagation, 10.4 + i * 0.005);
      EXPECT_TRUE(process.Process(propagation, filter, output));
      EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kProcessed);
      EXPECT_FALSE(output->empty());
      EXPECT_TRUE(fast_lio::finiteInitializationState(filter.get_x()));
      EXPECT_TRUE(filter.get_P().allFinite());
    }
  }
}

TEST(ImuProcessValidity, OppositeFiniteAccelerationsCannotSupplyAGravityDirection)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  const auto before = filter.get_x();
  const auto covariance = filter.get_P();
  auto input = scan(10.0);
  addImu(input, 10.0, V3D(0, 0, 9.81), V3D::Zero());
  addImu(input, 10.05, V3D(0, 0, -9.81), V3D::Zero());
  auto output = std::make_shared<PointCloudXYZI>();
  fast_lio::ProcessAudit audit{};
  EXPECT_FALSE(process.Process(input, filter, output, &audit));
  EXPECT_TRUE(audit.completed && audit.fc_before_known && audit.fc_after_known);
  EXPECT_NE(audit.fc_before_bits, audit.fc_after_bits);
  EXPECT_EQ(audit.fc_after_bits, fast_lio::admissionDoubleBits(process.lastProcessedEnd()));
  EXPECT_FALSE(audit.history_evaluated || audit.deskew_completed);
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  expectUnchangedInitialization(filter, before, covariance);
}

TEST(ImuProcessValidity, NonFiniteMessagesRemainRejectedWithoutChangingFilter)
{
  for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    for (const bool gyro : {false, true}) {
      ImuProcess process;
      InitFilter filter;
      configureInitialization(process, filter);
      const auto before = filter.get_x();
      const auto covariance = filter.get_P();
      auto input = scan(10.0);
      addImu(input, 10.0, gyro ? V3D(0, 0, 9.81) : V3D(0, 0, bad), gyro ? V3D(bad, 0, 0) : V3D::Zero());
      auto output = std::make_shared<PointCloudXYZI>();
      EXPECT_FALSE(process.Process(input, filter, output));
      EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kRejected);
      expectUnchangedInitialization(filter, before, covariance);
    }
  }
}

TEST(ImuProcessValidity, NonFiniteConstructedCandidateDoesNotPartiallyCommit)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  const auto before = filter.get_x();
  const auto covariance = filter.get_P();
  process.set_extrinsic(V3D(std::numeric_limits<double>::quiet_NaN(), 0, 0));
  auto input = scan(10.0);
  for (int i = 0; i < 20; ++i)
    addImu(input, 10.0 + i * 0.005);
  auto output = std::make_shared<PointCloudXYZI>();
  fast_lio::ProcessAudit audit{};
  EXPECT_FALSE(process.Process(input, filter, output, &audit));
  EXPECT_TRUE(audit.completed && audit.fc_before_known && audit.fc_after_known);
  EXPECT_EQ(audit.reason, fast_lio::ImuProcessReason::kInitializationInvalidState);
  EXPECT_NE(audit.fc_before_bits, audit.fc_after_bits);
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  EXPECT_EQ(process.lastOutcome().disposition, fast_lio::ImuDisposition::kCommitted);
  EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationInvalidState);
  expectUnchangedInitialization(filter, before, covariance);
}

TEST(ImuProcessValidity, FiniteGyroSamplesWithOverflowingAccumulationCannotCommit)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  const auto before = filter.get_x();
  const auto covariance = filter.get_P();
  auto input = scan(10.0);
  addImu(input, 10.0, V3D(0, 0, 9.81), V3D(1e308, 0, 0));
  addImu(input, 10.05, V3D(0, 0, 9.81), V3D(-1e308, 0, 0));
  auto output = std::make_shared<PointCloudXYZI>();
  EXPECT_FALSE(process.Process(input, filter, output));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  expectUnchangedInitialization(filter, before, covariance);
}

TEST(ImuInitializationValidity, NumericalNormBoundaryAndNonFiniteMeans)
{
  const V3D gyro = V3D::Zero();
  EXPECT_FALSE(fast_lio::validInitializationMean(V3D::Zero().eval(), gyro));
  EXPECT_FALSE(fast_lio::validInitializationMean(V3D(0, 0, 1e-6), gyro));
  EXPECT_TRUE(fast_lio::validInitializationMean(V3D(0, 0, 2e-6), gyro));
  EXPECT_FALSE(fast_lio::validInitializationMean(V3D(0, 0, 1e308), gyro));
  EXPECT_FALSE(fast_lio::validInitializationMean(V3D(0, 0, 9.81), V3D(std::numeric_limits<double>::quiet_NaN(), 0, 0)));
}

TEST(ImuProcessValidity, TiltedStationaryInitializationKeepsGyroBiasInTheImuFrame)
{
  for (const V3D tilt : {V3D(0.2, -0.3, 0.0), V3D(-0.4, 0.1, 0.0), V3D(0.0, 0.0, 0.0)}) {
    ImuProcess process;
    InitFilter filter;
    configureInitialization(process, filter);
    const M3D mounting =
      (Eigen::AngleAxisd(tilt.x(), V3D::UnitX()) * Eigen::AngleAxisd(tilt.y(), V3D::UnitY())).toRotationMatrix();
    const V3D acceleration = mounting.transpose() * V3D(0.0, 0.0, 9.81);
    const V3D gyroBias(0.03, -0.02, 0.01);
    const auto samples = [&](double begin, const V3D & gyro) {
      auto input = scan(begin);
      input.lidar->points[0].curvature = 50.0f;
      for (int i = 0; i < 20; ++i)
        addImu(input, begin + i * 0.005, acceleration, gyro);
      return input;
    };
    auto output = std::make_shared<PointCloudXYZI>();
    EXPECT_FALSE(process.Process(samples(10.0, gyroBias), filter, output));
    const M3D rotation = filter.get_x().rot.toRotationMatrix();
    EXPECT_LT((filter.get_x().bg - gyroBias).norm(), 1e-12);
    ASSERT_TRUE(process.Process(samples(10.1, gyroBias), filter, output));
    EXPECT_LT((filter.get_x().rot.toRotationMatrix() - rotation).norm(), 1e-12);
    ASSERT_EQ(output->size(), 1u);
    EXPECT_NEAR(output->points[0].x, 1.0, 1e-4);
    EXPECT_NEAR(output->points[0].y, 0.0, 1e-4);
    EXPECT_NEAR(output->points[0].z, 0.0, 1e-4);
    // Subsequent estimator bias corrections use that same body-frame contract.
    const V3D updatedBias(-0.02, 0.04, 0.015);
    auto updated = filter.get_x();
    updated.bg = updatedBias;
    filter.change_x(updated);
    auto next = scan(10.2);
    addImu(next, 10.195, acceleration, updatedBias);  // refreshed boundary sample
    for (int i = 0; i < 20; ++i)
      addImu(next, 10.2 + i * 0.005, acceleration, updatedBias);
    ASSERT_TRUE(process.Process(next, filter, output));
    EXPECT_LT((filter.get_x().rot.toRotationMatrix() - rotation).norm(), 1e-12);
    EXPECT_LT((filter.get_x().bg - updatedBias).norm(), 1e-12);
    EXPECT_TRUE(filter.get_P().allFinite());
  }
}

TEST(ImuProcessValidity, PopulationScatterRejectsAMovingWindowThenAcceptsFreshStillSamples)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  process.init_still_tol = 0.03;
  process.init_still_timeout_s = 90.0;
  auto output = std::make_shared<PointCloudXYZI>();
  auto moving = scan(10.0);
  for (int i = 0; i < 20; ++i)
    addImu(moving, 10.0 + i * 0.005, V3D(i % 2 ? 0.32 : -0.32, 0, 9.81), V3D::Zero());
  EXPECT_FALSE(process.Process(moving, filter, output));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  EXPECT_NEAR(process.cov_acc.x(), 0.1024, 1e-12);
  auto one = scan(10.1);
  addImu(one, 10.195);
  EXPECT_FALSE(process.Process(one, filter, output));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  auto still = scan(10.2);
  for (int i = 0; i < 20; ++i)
    addImu(still, 10.2 + i * 0.005);
  EXPECT_FALSE(process.Process(still, filter, output));
  auto next = scan(10.3);
  for (int i = 0; i < 20; ++i)
    addImu(next, 10.3 + i * 0.005);
  EXPECT_TRUE(process.Process(next, filter, output));
  EXPECT_TRUE(fast_lio::finiteInitializationState(filter.get_x()));
}

TEST(ImuProcessValidity, OverflowingPopulationScatterCannotBypassInitializationValidity)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  process.init_still_timeout_s = -1.0;
  const auto before = filter.get_x();
  const auto covariance = filter.get_P();
  auto output = std::make_shared<PointCloudXYZI>();
  auto input = scan(10.0);
  for (int i = 0; i < 20; ++i)
    addImu(input, 10.0 + i * 0.005, V3D(0, 0, 9.81), V3D(i % 2 ? 1e200 : -1e200, 0, 0));
  EXPECT_FALSE(process.Process(input, filter, output));
  expectUnchangedInitialization(filter, before, covariance);
  auto one = scan(10.1);
  addImu(one, 10.195);
  EXPECT_FALSE(process.Process(one, filter, output));
  auto second = scan(10.2);
  addImu(second, 10.295);
  EXPECT_FALSE(process.Process(second, filter, output));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  EXPECT_TRUE(process.cov_acc.allFinite());
  EXPECT_TRUE(process.cov_gyr.allFinite());
}

namespace
{
MeasureGroup initializationWindow(double begin, bool moving, bool zeroMean = false)
{
  auto input = scan(begin);
  input.lidar->points[0].curvature = 50.0f;
  for (int i = 0; i < 20; ++i) {
    const V3D acceleration = zeroMean ? V3D::Zero().eval() : V3D(moving ? (i % 2 ? 0.32 : -0.32) : 0, 0, 9.81);
    addImu(input, begin + i * 0.005, acceleration, V3D::Zero());
  }
  return input;
}
}  // namespace

TEST(ImuProcessValidity, StillnessTimeoutSpansRetriesFromZeroAndIsStrict)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  process.init_still_timeout_s = 90.0;
  auto output = std::make_shared<PointCloudXYZI>();
  for (double begin : {0.0, 30.0, 60.0, 90.0}) {
    auto moving = initializationWindow(begin, true);
    EXPECT_FALSE(process.Process(moving, filter, output));
    EXPECT_NEAR(process.cov_acc.x(), 0.1024, 1e-12);  // not completed (configured noise is 0.1)
    EXPECT_DOUBLE_EQ(process.lastProcessedEnd(), moving.lidar_end_time);
    EXPECT_FALSE(process.Process(moving, filter, output));
    EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kRejected);
  }
  auto one = scan(90.1);
  addImu(one, 90.195);
  EXPECT_FALSE(process.Process(one, filter, output));  // exactly 90 did not complete
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  EXPECT_FALSE(process.initializationDegraded());
  EXPECT_FALSE(process.Process(initializationWindow(90.25, true), filter, output));
  EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
  EXPECT_TRUE(process.initializationDegraded());
  EXPECT_TRUE(process.Process(initializationWindow(90.35, false), filter, output));
}

TEST(ImuProcessValidity, ExplicitResetStartsANewAttemptAndStillnessCanRecoverEarly)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  process.init_still_timeout_s = 90.0;
  auto output = std::make_shared<PointCloudXYZI>();
  EXPECT_FALSE(process.Process(initializationWindow(0.0, true), filter, output));
  process.Reset();
  EXPECT_FALSE(process.Process(initializationWindow(100.0, true), filter, output));
  EXPECT_NEAR(process.cov_acc.x(), 0.1024, 1e-12);  // old attempt would already have expired
  auto one = scan(100.1);
  addImu(one, 100.195);
  EXPECT_FALSE(process.Process(one, filter, output));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  EXPECT_FALSE(process.Process(initializationWindow(100.2, false), filter, output));
  EXPECT_FALSE(process.initializationDegraded());
  EXPECT_TRUE(process.Process(initializationWindow(100.3, false), filter, output));
  process.Reset();
  EXPECT_FALSE(process.Process(initializationWindow(0.0, false), filter, output));  // Reset also clears scan cursor
  EXPECT_TRUE(process.Process(initializationWindow(0.1, false), filter, output));
}

TEST(ImuProcessValidity, ExpiredAttemptNeverAcceptsAnInvalidMeanAndRetainsConsumedScan)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  process.init_still_timeout_s = 90.0;
  auto output = std::make_shared<PointCloudXYZI>();
  EXPECT_FALSE(process.Process(initializationWindow(0.0, true), filter, output));
  const auto before = filter.get_x();
  const auto covariance = filter.get_P();
  auto invalid = initializationWindow(100.0, false, true);
  EXPECT_FALSE(process.Process(invalid, filter, output));
  expectUnchangedInitialization(filter, before, covariance);
  EXPECT_DOUBLE_EQ(process.lastProcessedEnd(), invalid.lidar_end_time);
  auto one = scan(100.1);
  addImu(one, 100.195);
  EXPECT_FALSE(process.Process(one, filter, output));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  EXPECT_FALSE(process.Process(invalid, filter, output));  // reseeding must not erase consumption
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kRejected);
  EXPECT_FALSE(process.Process(initializationWindow(100.2, true), filter, output));
  EXPECT_EQ(process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
  EXPECT_TRUE(process.initializationDegraded());
  EXPECT_TRUE(process.Process(initializationWindow(100.3, false), filter, output));
}

namespace
{
void deskewPoints(MeasureGroup & input, const std::vector<float> & offsets)
{
  input.lidar->clear();
  for (float offset : offsets) {
    PointType p{};
    p.x = 8.0f;
    p.curvature = offset;
    input.lidar->push_back(p);
  }
}
}  // namespace

TEST(ImuProcessValidity, DeskewIncludesEarliestPointAndInternalBoundaryNeighbors)
{
  GapFixture fixture(false);
  auto input = scan(10.1);
  deskewPoints(input, {0.0f, 49.999f, 50.0f, 50.001f, 100.0f});
  for (int i = 0; i <= 20; ++i)
    addImu(input, 10.1 + i * 0.005);
  ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output));
  for (const auto & p : *fixture.output)
    EXPECT_NEAR(p.x, 7.9 + p.curvature / 1000.0, 2e-6);
}

TEST(ImuProcessValidity, DeskewRetainsLegalOverlapPointsAndExcludesPointsWithoutHistory)
{
  GapFixture fixture(false), reference(false);
  const double begin = fixture.process.lastProcessedEnd() - 0.0625;
  auto input = scan(begin);
  deskewPoints(input, {0.0f, 62.5f, 51.0f, 100.0f, 75.0f});
  input.lidar->header.stamp = 123456;
  for (std::size_t i = 0; i < input.lidar->size(); ++i)
    input.lidar->points[i].intensity = static_cast<float>(i + 1);
  for (int i = 0; i < 9; ++i)
    addImu(input, 10.095 + i * 0.005);
  const auto original = *input.lidar;
  auto selected = input;
  selected.lidar = std::make_shared<PointCloudXYZI>(original);
  selected.lidar->erase(selected.lidar->begin());
  selected.lidar->erase(selected.lidar->begin() + 1);
  fast_lio::ProcessAudit audit{};
  ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output, &audit));
  EXPECT_TRUE(audit.entered && audit.completed && audit.history_evaluated && audit.history_erase_completed);
  EXPECT_EQ(audit.input_points, 5u);
  EXPECT_EQ(audit.history_action, fast_lio::ScanHistoryAction::kDiscardEarly);
  EXPECT_EQ(audit.history_erased_points, 2u);
  EXPECT_EQ(audit.history_retained_points, 3u);  // <, = and > the real history boundary
  EXPECT_TRUE(audit.deskew_completed && audit.produced_output);
  EXPECT_EQ(audit.deskew_points, 3u);
  EXPECT_EQ(audit.fc_before_bits, fast_lio::admissionDoubleBits(begin + 0.0625));
  EXPECT_EQ(audit.fc_after_bits, fast_lio::admissionDoubleBits(input.lidar_end_time));
  ASSERT_TRUE(reference.process.Process(selected, reference.filter, reference.output));
  EXPECT_EQ(fixture.process.lastStatus(), ImuProcess::ProcessStatus::kProcessed);
  EXPECT_EQ(fixture.process.lastOutcome().disposition, fast_lio::ImuDisposition::kCommitted);
  EXPECT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), input.lidar_end_time);
  ASSERT_EQ(fixture.output->size(), 3u);
  EXPECT_EQ(fixture.output->width, 3u);
  EXPECT_EQ(fixture.output->height, 1u);
  EXPECT_EQ(fixture.output->header.stamp, original.header.stamp);
  for (std::size_t i = 0; i < fixture.output->size(); ++i) {
    const auto & point = fixture.output->points[i];
    EXPECT_GE(double(point.curvature) / 1000.0, 0.0625);
    EXPECT_NEAR(point.x, 8.0 - (input.lidar_end_time - begin - double(point.curvature) / 1000.0), 2e-6);
    EXPECT_EQ(point.x, reference.output->points[i].x);
    EXPECT_EQ(point.curvature, reference.output->points[i].curvature);
    EXPECT_EQ(point.intensity, reference.output->points[i].intensity);
  }
  EXPECT_FLOAT_EQ(fixture.output->front().curvature, 62.5f);
  EXPECT_TRUE(fixture.filter.get_x().pos.isApprox(reference.filter.get_x().pos, 0.0));
  EXPECT_TRUE(fixture.filter.get_x().vel.isApprox(reference.filter.get_x().vel, 0.0));
  EXPECT_EQ(fixture.filter.get_P(), reference.filter.get_P());
  ASSERT_EQ(input.lidar->size(), original.size());
  for (std::size_t i = 0; i < original.size(); ++i) {
    EXPECT_FLOAT_EQ(input.lidar->points[i].x, original.points[i].x);
    EXPECT_FLOAT_EQ(input.lidar->points[i].curvature, original.points[i].curvature);
    EXPECT_FLOAT_EQ(input.lidar->points[i].intensity, original.points[i].intensity);
  }
  EXPECT_DOUBLE_EQ(input.lidar_beg_time, begin);
  EXPECT_DOUBLE_EQ(input.lidar_end_time, begin + 0.1);
  EXPECT_EQ(fixture.process.integrationLedger().duplicateIntegrations(), 0u);
  EXPECT_EQ(fixture.process.integrationLedger().watermarkRegressions(), 0u);
}

TEST(ImuProcessValidity, AllOldHistoryPointsStillRejectWithoutAdvancingOrReusingOutput)
{
  GapFixture fixture(false);
  auto rejected = scan(10.05);
  deskewPoints(rejected, {0.0f, 49.0f});
  for (int i = 0; i < 11; ++i)
    addImu(rejected, 10.095 + i * 0.005);
  const auto state = fixture.filter.get_x();
  const auto covariance = fixture.filter.get_P();
  const double watermark = fixture.process.lastProcessedEnd();
  fixture.output->push_back(rejected.lidar->front());
  fast_lio::ProcessAudit audit{};
  EXPECT_FALSE(fixture.process.Process(rejected, fixture.filter, fixture.output, &audit));
  EXPECT_TRUE(audit.completed && audit.history_erase_completed);
  EXPECT_EQ(audit.history_action, fast_lio::ScanHistoryAction::kReject);
  EXPECT_EQ(audit.input_points, 2u);
  EXPECT_EQ(audit.history_retained_points, 0u);
  EXPECT_FALSE(audit.deskew_completed);
  EXPECT_EQ(audit.fc_before_bits, audit.fc_after_bits);
  EXPECT_EQ(fixture.process.lastStatus(), ImuProcess::ProcessStatus::kRejected);
  EXPECT_EQ(fixture.process.lastOutcome().disposition, fast_lio::ImuDisposition::kUncommitted);
  EXPECT_EQ(fixture.process.lastOutcome().reason, fast_lio::ImuProcessReason::kHistory);
  EXPECT_TRUE(fixture.output->empty());
  expectUnchangedInitialization(fixture.filter, state, covariance);
  EXPECT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), watermark);
  EXPECT_EQ(fixture.process.integrationLedger().duplicateIntegrations(), 0u);
  EXPECT_EQ(fixture.process.integrationLedger().watermarkRegressions(), 0u);
  EXPECT_EQ(fixture.process.staleOutputReuseCount(), 0u);
  auto accepted = scan(10.05);
  deskewPoints(accepted, {51.0f, 100.0f});
  // Retained IMU is 10.095; a valid successor must not prepend older samples.
  for (int i = 9; i <= 20; ++i)
    addImu(accepted, 10.05 + i * 0.005);
  ASSERT_TRUE(fixture.process.Process(accepted, fixture.filter, fixture.output));
  EXPECT_NEAR(fixture.filter.get_x().pos.x(), 0.05, 1e-10);
  EXPECT_NEAR(fixture.output->front().x, 8.0 - 0.049, 2e-6);
}

TEST(ImuProcessValidity, NanosecondAndObservedOverlapsDeskewOnlyLegalPoints)
{
  for (double overlap : {1e-9, 0.000511, 0.000511169433594}) {
    SCOPED_TRACE(overlap);
    GapFixture fixture(false);
    const double history = fixture.process.lastProcessedEnd();
    auto input = scan(history - overlap);
    deskewPoints(input, {0.0f, 0.510f, 0.512f, 100.0f});
    for (int i = 0; i < 20; ++i)
      addImu(input, 10.095 + i * 0.005);
    const double begin = input.lidar_beg_time;
    const double end = input.lidar_end_time;
    ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output));
    EXPECT_EQ(fixture.output->size(), overlap == 1e-9 ? 3u : 2u);
    for (const auto & point : *fixture.output) {
      EXPECT_GE(double(point.curvature) / 1000.0, history - begin);
      EXPECT_NEAR(point.x, 8.0 - (end - begin - double(point.curvature) / 1000.0), 2e-6);
    }
    EXPECT_DOUBLE_EQ(input.lidar_beg_time, begin);
    EXPECT_DOUBLE_EQ(input.lidar_end_time, end);
    EXPECT_EQ(input.lidar->size(), 4u);
    EXPECT_TRUE(fixture.filter.get_x().pos.allFinite());
    EXPECT_TRUE(fixture.filter.get_P().allFinite());
    EXPECT_EQ(fixture.process.integrationLedger().duplicateIntegrations(), 0u);
    EXPECT_EQ(fixture.process.integrationLedger().watermarkRegressions(), 0u);
  }
}

TEST(ImuProcessValidity, HistoryCompactionCannotHideInvalidOriginalScanTimes)
{
  GapFixture fixture(false);
  for (float invalid :
       {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -1.0f, 101.0f}) {
    auto input = scan(10.1 - 0.000511169433594);
    deskewPoints(input, {invalid, 100.0f});
    addImu(input, 10.095);
    const auto state = fixture.filter.get_x();
    const auto covariance = fixture.filter.get_P();
    const double watermark = fixture.process.lastProcessedEnd();
    fixture.output->push_back(input.lidar->back());
    fast_lio::ProcessAudit audit{};
    EXPECT_FALSE(fixture.process.Process(input, fixture.filter, fixture.output, &audit));
    EXPECT_TRUE(audit.completed);
    EXPECT_FALSE(audit.history_evaluated);
    EXPECT_FALSE(audit.history_erase_completed);
    EXPECT_EQ(audit.input_points, 2u);
    EXPECT_EQ(fixture.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInvalidScanTime);
    EXPECT_EQ(fixture.process.lastOutcome().disposition, fast_lio::ImuDisposition::kUncommitted);
    EXPECT_TRUE(fixture.output->empty());
    EXPECT_EQ(input.lidar->size(), 2u);
    expectUnchangedInitialization(fixture.filter, state, covariance);
    EXPECT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), watermark);
  }
}

TEST(ImuProcessValidity, RetainedHistoryPointsMatchAnalyticUniformTranslationAndRotation)
{
  GapFixture fixture(false);
  const double history = fixture.process.lastProcessedEnd();
  auto input = scan(history - 0.0625);
  deskewPoints(input, {0.0f, 62.5f, 70.0f, 90.0f, 100.0f});
  constexpr double rate = 0.2;
  for (int i = 0; i < 9; ++i)
    addImu(input, 10.095 + i * 0.005, V3D(0, 0, 9.81), V3D(0, 0, rate));
  ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output));
  ASSERT_EQ(fixture.output->size(), 4u);
  const M3D endRotation = Eigen::AngleAxisd(rate * (input.lidar_end_time - history), V3D::UnitZ()).toRotationMatrix();
  for (const auto & point : *fixture.output) {
    const double offset = double(point.curvature) / 1000.0;
    const double sinceHistory = input.lidar_beg_time - history + offset;
    ASSERT_GE(sinceHistory, 0.0);
    const M3D pointRotation = Eigen::AngleAxisd(rate * sinceHistory, V3D::UnitZ()).toRotationMatrix();
    const V3D expected = endRotation.transpose() * (pointRotation * V3D(8, 0, 0) -
                                                    V3D(input.lidar_end_time - input.lidar_beg_time - offset, 0, 0));
    EXPECT_NEAR(point.x, expected.x(), 2e-6);
    EXPECT_NEAR(point.y, expected.y(), 2e-6);
    EXPECT_NEAR(point.z, expected.z(), 2e-6);
  }
  EXPECT_TRUE(fixture.filter.get_x().rot.toRotationMatrix().isApprox(endRotation, 1e-10));
  EXPECT_TRUE(fixture.filter.get_P().allFinite());
  EXPECT_EQ(fixture.process.integrationLedger().duplicateIntegrations(), 0u);
  EXPECT_EQ(fixture.process.integrationLedger().watermarkRegressions(), 0u);
}

TEST(ImuProcessValidity, RecoveredScanCommitMakesSuccessorUseItsNewHistoryBoundary)
{
  GapFixture fixture(false);
  const double initialHistory = fixture.process.lastProcessedEnd();
  auto first = scan(initialHistory - 0.000511169433594);
  deskewPoints(first, {0.0f, 0.512f, 100.0f});
  for (int i = 0; i < 20; ++i)
    addImu(first, 10.095 + i * 0.005);
  ASSERT_TRUE(fixture.process.Process(first, fixture.filter, fixture.output));
  ASSERT_EQ(fixture.output->size(), 2u);
  EXPECT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), first.lidar_end_time);

  auto successor = scan(10.15);  // Its earliest point was legal against the pre-B watermark.
  deskewPoints(successor, {0.0f, 25.0f, 50.0f, 100.0f});
  ASSERT_GT(successor.lidar_beg_time, initialHistory);
  ASSERT_LT(successor.lidar_beg_time, first.lidar_end_time);
  for (int i = 0; i < 11; ++i)
    addImu(successor, 10.19 + i * 0.005);
  ASSERT_TRUE(fixture.process.Process(successor, fixture.filter, fixture.output));
  ASSERT_EQ(fixture.output->size(), 2u);
  EXPECT_FLOAT_EQ(fixture.output->front().curvature, 50.0f);
  EXPECT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), successor.lidar_end_time);

  auto ordinary = scan(successor.lidar_end_time);
  deskewPoints(ordinary, {0.0f, 100.0f});
  for (int i = 0; i < 22; ++i)
    addImu(ordinary, 10.24 + i * 0.005);
  ASSERT_TRUE(fixture.process.Process(ordinary, fixture.filter, fixture.output));
  ASSERT_EQ(fixture.output->size(), 2u);
  EXPECT_FLOAT_EQ(fixture.output->front().curvature, 0.0f);
  EXPECT_EQ(fixture.process.integrationLedger().duplicateIntegrations(), 0u);
  EXPECT_EQ(fixture.process.integrationLedger().watermarkRegressions(), 0u);
  EXPECT_EQ(fixture.process.staleOutputReuseCount(), 0u);
}

TEST(ImuProcessValidity, DeskewUsesNegativeSeedOffsetAcrossScanGap)
{
  GapFixture fixture(false);
  // Exact binary endpoints avoid making the final nanosecond IMU stamp a
  // few ulps later than a separately added decimal scan end. This case tests
  // the negative seed offset, not a change to the existing coverage clock.
  auto input = scan(10.125);
  input.lidar_end_time = 10.25;
  deskewPoints(input, {0.0f, 125.0f});
  for (int i = 0; i <= 30; ++i)
    addImu(input, 10.1 + i * 0.005);
  ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output));
  EXPECT_NEAR(fixture.output->front().x, 7.875, 2e-6);
  EXPECT_NEAR(fixture.output->back().x, 8.0, 2e-6);
}

TEST(ImuProcessValidity, DeskewSynthesizesOrdinaryTailForTwoMillisecondScan)
{
  GapFixture fixture(false);
  auto input = scan(10.1);
  input.lidar_end_time = 10.102;
  deskewPoints(input, {0.0f, 2.0f});
  addImu(input, 10.095);  // no newer IMU knot than retained filter state
  ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output));
  EXPECT_NEAR(fixture.output->front().x, 7.998, 2e-6);
  EXPECT_NEAR(fixture.output->back().x, 8.0, 2e-6);
}

TEST(ImuProcessValidity, InitializationCompletesAtExactlyTenSamples)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  auto output = std::make_shared<PointCloudXYZI>();
  auto nine = scan(10.0);
  for (int i = 0; i < 9; ++i)
    addImu(nine, 10.0 + i * 0.01);
  fast_lio::ProcessAudit audit{};
  EXPECT_FALSE(process.Process(nine, filter, output, &audit));
  fast_lio::TimeAdmissionAccounting accounting{};
  accounting.process(audit);
  EXPECT_EQ(accounting.history_unknown.messages, 0u);
  EXPECT_EQ(accounting.history_not_reached.messages, 1u);
  EXPECT_EQ(audit.reason, fast_lio::ImuProcessReason::kInitializationAccumulated);
  EXPECT_TRUE(audit.completed);
  EXPECT_FALSE(audit.history_evaluated);
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  auto tenth = scan(10.1);
  addImu(tenth, 10.15);  // within imu_init_still_max_gap_s of the ninth: a longer gap restarts the still window
  EXPECT_FALSE(process.Process(tenth, filter, output, &audit));
  accounting.process(audit);
  EXPECT_EQ(accounting.history_unknown.messages, 0u);
  EXPECT_EQ(accounting.history_not_reached.messages, 2u);
  EXPECT_EQ(audit.reason, fast_lio::ImuProcessReason::kInitializationComplete);
  EXPECT_EQ(audit.fc_after_bits, fast_lio::admissionDoubleBits(tenth.lidar_end_time));
  EXPECT_FALSE(audit.deskew_completed);
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kInitializing);
  EXPECT_TRUE(process.Process(initializationWindow(10.2, false), filter, output));
  EXPECT_EQ(process.lastStatus(), ImuProcess::ProcessStatus::kProcessed);
}

TEST(ImuProcessValidity, AccountingObservesStartCoverageWithoutCallingItDeskewOrValidObservation)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  auto output = std::make_shared<PointCloudXYZI>();
  auto init = scan(10.0);
  // A direct Process caller can supply a future init tail. This exercises its existing start-coverage guard;
  // it is not a claim that sync_packages borrows samples past the scan end.
  for (int i = 0; i < 20; ++i)
    addImu(init, 10.1 + i * 0.005);
  ASSERT_FALSE(process.Process(init, filter, output));
  process.coverage_params = {2.0, 0.02};
  auto input = scan(10.25);
  input.lidar_end_time = 10.375;
  deskewPoints(input, {0.0f, 125.0f});
  addImu(input, 10.25);
  addImu(input, 10.3125);
  addImu(input, 10.375);
  fast_lio::ProcessAudit audit{};
  EXPECT_FALSE(process.Process(input, filter, output, &audit));
  EXPECT_EQ(audit.reason, fast_lio::ImuProcessReason::kCoverageStart);
  EXPECT_TRUE(audit.history_erase_completed && audit.completed);
  EXPECT_EQ(audit.history_retained_points, input.lidar->size());
  EXPECT_FALSE(audit.deskew_completed || audit.produced_output);
  EXPECT_EQ(audit.fc_after_bits, fast_lio::admissionDoubleBits(process.lastProcessedEnd()));
}

TEST(ImuProcessValidity, AccountingOnAndOffKeepTheOriginalInputAndFilterIdentical)
{
  GapFixture observed(false), original(false);
  auto input = scan(observed.process.lastProcessedEnd() - 0.0625);
  deskewPoints(input, {0.0f, 62.5f, 51.0f, 100.0f, 75.0f});
  for (int i = 0; i < 9; ++i)
    addImu(input, 10.095 + i * 0.005);
  fast_lio::ProcessAudit audit{};
  ASSERT_TRUE(observed.process.Process(input, observed.filter, observed.output, &audit));
  ASSERT_TRUE(original.process.Process(input, original.filter, original.output));
  expectUnchangedInitialization(observed.filter, original.filter.get_x(), original.filter.get_P());
  EXPECT_DOUBLE_EQ(observed.process.lastProcessedEnd(), original.process.lastProcessedEnd());
  ASSERT_EQ(observed.output->size(), original.output->size());
  for (std::size_t i = 0; i < observed.output->size(); ++i) {
    const auto & a = observed.output->points[i];
    const auto & b = original.output->points[i];
    EXPECT_EQ(a.x, b.x);
    EXPECT_EQ(a.y, b.y);
    EXPECT_EQ(a.z, b.z);
    EXPECT_EQ(a.intensity, b.intensity);
    EXPECT_EQ(a.curvature, b.curvature);
  }
  EXPECT_EQ(input.lidar->size(), 5u);
  EXPECT_EQ(audit.history_erased_points, 2u);
  EXPECT_EQ(audit.history_retained_points, 3u);
}

TEST(ImuProcessValidity, DeskewConstantYawIncludesStartWithNonzeroExtrinsics)
{
  GapFixture fixture(false);
  auto state = fixture.filter.get_x();
  const M3D extrinsic = Eigen::AngleAxisd(0.3, V3D::UnitY()).toRotationMatrix();
  const V3D translation(0.2, -0.1, 0.4);
  state.offset_R_L_I = SO3(extrinsic);
  state.offset_T_L_I = translation;
  fixture.filter.change_x(state);
  // Match the actual S2 gravity magnitude, so this is truly constant velocity.
  const V3D restAcceleration = -state.grav.get_vect() * fixture.process.gravity_norm() / fast_lio::G_m_s2;
  auto input = scan(10.1);
  deskewPoints(input, {0.0f, 49.999f, 50.0f, 50.001f, 100.0f});
  addImu(input, 10.095, restAcceleration, V3D(0, 0, 1));
  for (int i = 0; i <= 20; ++i)
    addImu(input, 10.1 + i * 0.005, restAcceleration, V3D(0, 0, 1));
  ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output));
  const M3D end = Eigen::AngleAxisd(0.1, V3D::UnitZ()).toRotationMatrix();
  for (const auto & point : *fixture.output) {
    const double t = point.curvature / 1000.0;
    const M3D rotation = Eigen::AngleAxisd(t, V3D::UnitZ()).toRotationMatrix();
    const V3D expected =
      extrinsic.transpose() *
      (end.transpose() * (rotation * (extrinsic * V3D(8, 0, 0) + translation) + V3D(t - 0.1, 0, 0)) - translation);
    EXPECT_NEAR(point.x, expected.x(), 2e-6);
    EXPECT_NEAR(point.y, expected.y(), 2e-6);
    EXPECT_NEAR(point.z, expected.z(), 2e-6);
  }
}

TEST(ImuProcessValidity, SyntheticTailUsesActualInputAfterAttitudeCorrection)
{
  GapFixture fixture(false);
  auto warmup = initializationWindow(10.1, false);
  ASSERT_TRUE(fixture.process.Process(warmup, fixture.filter, fixture.output));
  auto state = fixture.filter.get_x();
  state.rot = SO3(Eigen::AngleAxisd(0.2, V3D::UnitY()).toRotationMatrix());
  state.ba = V3D(0.4, 0.0, 0.0);
  fixture.filter.change_x(state);
  auto input = scan(10.2);
  input.lidar_end_time = 10.202;
  deskewPoints(input, {0.0f, 2.0f});
  addImu(input, 10.195);
  ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output));
  const auto tail = fixture.filter.get_x();
  // Reconstructed input holds the previous world acceleration (zero), even
  // after a state correction; the synthetic segment must use that actual input.
  const V3D expected = tail.rot.inverse() * (state.rot * V3D(8, 0, 0) + state.pos - tail.pos);
  EXPECT_NEAR(fixture.output->front().x, expected.x(), 2e-6);
  EXPECT_NEAR(fixture.output->front().z, expected.z(), 2e-6);
  EXPECT_NEAR(fixture.output->back().x, 8.0, 2e-6);
  EXPECT_NEAR(fixture.output->back().z, 0.0, 2e-6);
}

TEST(ImuProcessValidity, DeskewBoundaryAtLargeEpoch)
{
  ImuProcess process;
  InitFilter filter;
  configureInitialization(process, filter);
  auto output = std::make_shared<PointCloudXYZI>();
  constexpr double epoch = 1700000000.0;
  EXPECT_FALSE(process.Process(initializationWindow(epoch, false), filter, output));
  auto state = filter.get_x();
  state.vel = V3D(1, 0, 0);
  filter.change_x(state);
  auto input = initializationWindow(epoch + 0.1, false);
  deskewPoints(input, {0.0f, 50.0f, 100.0f});
  ASSERT_TRUE(process.Process(input, filter, output));
  EXPECT_NEAR(output->front().x, 7.9, 2e-6);
  EXPECT_NEAR(output->back().x, 8.0, 2e-6);
}

TEST(ImuProcessValidity, DeskewInternalKnotBelongsToPrecedingMotionSegment)
{
  GapFixture fixture(false, 10.025);
  ASSERT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), 10.125);
  auto input = scan(10.125);
  // Binary-exact 62.5 ms knot avoids conflating segment ownership with stamp rounding.
  input.lidar_end_time = 10.25;
  deskewPoints(input, {0.0f, 62.499f, 62.5f, 62.501f, 125.0f});
  addImu(input, 10.125, V3D(0, 0, 9.81), V3D::Zero());
  addImu(input, 10.1875, V3D(2, 0, 9.81), V3D(0, 0, 2));
  addImu(input, 10.25, V3D(6, 0, 9.81), V3D(0, 0, 6));
  const double knot = rclcpp::Time(input.imu[1]->header.stamp).seconds() - input.lidar_beg_time;
  ASSERT_DOUBLE_EQ(knot, 0.0625);
  const auto start = fixture.filter.get_x();
  ASSERT_TRUE(fixture.process.Process(input, fixture.filter, fixture.output));
  // Each segment holds its pair's mean rate w about z and mean force a along the body's x, the readings' 9.81
  // balancing gravity: w = a = 1 up to the knot and 4 after it. The closed-form step (imu_exact_discretization.hpp)
  // moves the body along that constant-rate spiral: s seconds after a knot (R, p, v) it has turned by w s, and is at
  // p + s v + a R (1 - cos ws, ws - sin ws, 0) / w^2 with velocity v + a R (sin ws, 1 - cos ws, 0) / w.
  struct Knot
  {
    M3D R;
    V3D p, v;
  };
  const auto along = [](const Knot & k, double w, double a, double s) -> Knot {
    const double ws = w * s;
    return {k.R * Eigen::AngleAxisd(ws, V3D::UnitZ()).toRotationMatrix(),
            k.p + s * k.v + a / (w * w) * (k.R * V3D(1.0 - std::cos(ws), ws - std::sin(ws), 0.0)),
            k.v + a / w * (k.R * V3D(std::sin(ws), 1.0 - std::cos(ws), 0.0))};
  };
  const Knot head{start.rot.toRotationMatrix(), start.pos, start.vel};
  const Knot atKnot = along(head, 1.0, 1.0, knot);
  const Knot end = along(atKnot, 4.0, 4.0, input.lidar_end_time - input.lidar_beg_time - knot);
  const auto filterEnd = fixture.filter.get_x();
  EXPECT_TRUE(filterEnd.rot.toRotationMatrix().isApprox(end.R, 1e-12));
  EXPECT_LT((filterEnd.pos - end.p).norm(), 1e-12);
  EXPECT_LT((filterEnd.vel - end.v).norm(), 1e-12);
  for (const auto & point : *fixture.output) {
    const double t = point.curvature / 1000.0;
    const Knot at = t <= knot ? along(head, 1.0, 1.0, t) : along(atKnot, 4.0, 4.0, t - knot);
    const V3D expected = end.R.transpose() * (at.R * V3D(8, 0, 0) + at.p - end.p);
    EXPECT_NEAR(point.x, expected.x(), 2e-6);
    EXPECT_NEAR(point.y, expected.y(), 2e-6);
  }
}

TEST(ImuProcessValidity, RetainedRejectionsThenSuccessMatchOneCombinedBatchIncludingAuxiliaryState)
{
  GapFixture retained(false), combined(false);
  std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> queue;
  fast_lio::ImuFifoTransaction<sensor_msgs::msg::Imu::ConstSharedPtr> transaction;
  auto final = scan(10.2);
  for (int i = 0; i < 40; ++i)
    addImu(final, 10.1 + i * 0.005, V3D(0.3, 0.2, 9.81), V3D(0, 0, 0.2));
  for (int attempt = 0; attempt < 3; ++attempt) {
    const auto count = static_cast<std::size_t>(10 + attempt * 5);
    while (queue.size() < count)
      queue.push_back(final.imu[queue.size()]);
    const auto token = transaction.borrow(queue, count);
    auto rejected = scan(10.1 - 0.000511169433594);
    deskewPoints(rejected, {0.0f, 0.5f});  // All points lack history; retain A's negative control.
    rejected.imu.assign(token.prefix.begin(), token.prefix.end());
    EXPECT_FALSE(retained.process.Process(rejected, retained.filter, retained.output));
    EXPECT_EQ(retained.process.lastOutcome().reason, fast_lio::ImuProcessReason::kHistory);
    EXPECT_EQ(transaction.settle(queue, token, retained.process.lastOutcome().disposition),
              fast_lio::ImuConfirmation::kRetained);
    EXPECT_EQ(queue.size(), count);
  }
  queue.assign(final.imu.begin(), final.imu.end());
  const auto token = transaction.borrow(queue, queue.size());
  ASSERT_TRUE(retained.process.Process(final, retained.filter, retained.output));
  ASSERT_TRUE(combined.process.Process(final, combined.filter, combined.output));
  EXPECT_EQ(transaction.settle(queue, token, retained.process.lastOutcome().disposition),
            fast_lio::ImuConfirmation::kReleased);
  EXPECT_TRUE(queue.empty());
  EXPECT_TRUE(retained.filter.get_x().pos.isApprox(combined.filter.get_x().pos, 0.0));
  EXPECT_TRUE(retained.filter.get_x().vel.isApprox(combined.filter.get_x().vel, 0.0));
  EXPECT_TRUE(
    retained.filter.get_x().rot.toRotationMatrix().isApprox(combined.filter.get_x().rot.toRotationMatrix(), 0.0));
  EXPECT_TRUE(retained.filter.get_P().isApprox(combined.filter.get_P(), 0.0));
  EXPECT_TRUE(retained.process.lastDeskewAcceleration().isApprox(combined.process.lastDeskewAcceleration(), 0.0));
  EXPECT_TRUE(retained.process.lastDeskewAngularVelocity().isApprox(combined.process.lastDeskewAngularVelocity(), 0.0));
  EXPECT_DOUBLE_EQ(retained.process.lastProcessedEnd(), combined.process.lastProcessedEnd());
  EXPECT_EQ(retained.process.integrationLedger().duplicateIntegrations(), 0u);
  EXPECT_EQ(retained.process.integrationLedger().watermarkRegressions(), 0u);
}

TEST(ImuProcessValidity, PrevalidationRejectionsRetainOnlyFiniteOrderedSamples)
{
  GapFixture fixture(false);
  auto input = scan(10.1);
  addImu(input, 10.1);
  EXPECT_FALSE(fixture.process.Process(input, fixture.filter, nullptr));
  EXPECT_EQ(fixture.process.lastOutcome().disposition, fast_lio::ImuDisposition::kUncommitted);
  EXPECT_EQ(fixture.process.lastOutcome().reason, fast_lio::ImuProcessReason::kNoOutput);
  input.lidar.reset();
  EXPECT_FALSE(fixture.process.Process(input, fixture.filter, fixture.output));
  EXPECT_EQ(fixture.process.lastOutcome().disposition, fast_lio::ImuDisposition::kUncommitted);
  input.imu.push_back(nullptr);
  EXPECT_FALSE(fixture.process.Process(input, fixture.filter, fixture.output));
  EXPECT_EQ(fixture.process.lastOutcome().disposition, fast_lio::ImuDisposition::kInvalid);
  EXPECT_EQ(fixture.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInvalidImu);
  EXPECT_TRUE(fixture.output->empty());
}

TEST(ImuProcessValidity, InvalidMessageStampsAndNonFiniteComponentsAreExplicitlyInvalid)
{
  for (int malformed = 0; malformed < 5; ++malformed) {
    GapFixture fixture(false);
    auto input = scan(10.1);
    auto imu = std::make_shared<sensor_msgs::msg::Imu>();
    imu->header.stamp = rclcpp::Time(static_cast<std::int64_t>(10100000000LL));
    imu->linear_acceleration.z = 9.81;
    switch (malformed) {
      case 0:
        imu->header.stamp.sec = -1;
        break;
      case 1:
        imu->header.stamp.nanosec = 1000000000u;
        break;
      case 2:
        imu->linear_acceleration.x = std::numeric_limits<double>::quiet_NaN();
        break;
      case 3:
        imu->angular_velocity.z = std::numeric_limits<double>::infinity();
        break;
      case 4:
        imu.reset();
        break;
    }
    input.imu.push_back(imu);
    fast_lio::ProcessAudit audit{};
    EXPECT_FALSE(fixture.process.Process(input, fixture.filter, fixture.output, &audit));
    EXPECT_TRUE(audit.completed);
    EXPECT_FALSE(audit.history_evaluated);
    EXPECT_FALSE(audit.deskew_completed);
    EXPECT_EQ(audit.fc_after_bits, fast_lio::admissionDoubleBits(fixture.process.lastProcessedEnd()));
    EXPECT_EQ(fixture.process.lastOutcome().disposition, fast_lio::ImuDisposition::kInvalid);
    EXPECT_EQ(fixture.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInvalidImu);
    EXPECT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), 10.1);
  }
}

TEST(ImuProcessValidity, EndCoverageReanchorsButUnorderedOrInvalidCoverageDoesNot)
{
  for (int path = 0; path < 3; ++path) {
    GapFixture fixture(false);
    auto input = scan(10.1);
    addImu(input, 10.1);
    addImu(input, 10.11);
    if (path == 0)
      fixture.process.coverage_params.max_extrapolation_s = 0.01;
    else if (path == 1)
      addImu(input, 10.105);
    else
      fixture.process.coverage_params.max_gap_s = -1.0;
    fast_lio::ProcessAudit audit{};
    EXPECT_FALSE(fixture.process.Process(input, fixture.filter, fixture.output, &audit));
    EXPECT_TRUE(audit.completed && audit.history_evaluated && audit.history_erase_completed);
    EXPECT_EQ(audit.history_action, fast_lio::ScanHistoryAction::kKeepAll);
    EXPECT_EQ(audit.history_retained_points, input.lidar->size());
    EXPECT_FALSE(audit.deskew_completed);
    EXPECT_EQ(audit.fc_after_bits, fast_lio::admissionDoubleBits(fixture.process.lastProcessedEnd()));
    EXPECT_EQ(fixture.process.lastOutcome().disposition,
              path == 0 ? fast_lio::ImuDisposition::kCommitted : fast_lio::ImuDisposition::kInvalid);
    EXPECT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), path == 0 ? input.lidar_end_time : 10.1);
    EXPECT_TRUE(fixture.output->empty());
  }
}

namespace
{
// A log that takes every line but fails to flush the second: written to with badbit exceptions on, the second line
// throws.
class SecondLineFails : public std::streambuf
{
public:
  int lines = 0;

protected:
  int overflow(int c) override { return traits_type::not_eof(c); }
  std::streamsize xsputn(const char *, std::streamsize n) override { return n; }
  int sync() override { return ++lines == 2 ? -1 : 0; }
};
}  // namespace

TEST(ImuProcessValidity, PartiallyPropagatedExceptionIsFatalInsteadOfAnUncommittedRetry)
{
  // The prediction steps the filter in closed form, with no callback of its own to fail inside a step; the IMU log
  // line written for each sample pair before its step is the failure injected here: the second pair's line throws
  // after the first pair has moved the filter.
  SecondLineFails log;
  GapFixture fixture(false);
  fixture.process.fout_imu.open("/dev/null");
  ASSERT_TRUE(fixture.process.fout_imu.is_open());
  static_cast<std::ostream &>(fixture.process.fout_imu).rdbuf(&log);
  fixture.process.fout_imu.exceptions(std::ios::badbit);
  fixture.process.runtime_log_en = true;
  auto input = scan(10.1);
  for (int i = 0; i < 20; ++i)
    addImu(input, 10.1 + i * 0.005);
  const auto before = fixture.filter.get_x().pos;
  fast_lio::ProcessAudit audit{};
  EXPECT_THROW(fixture.process.Process(input, fixture.filter, fixture.output, &audit), std::ios_base::failure);
  EXPECT_TRUE(audit.entered && audit.history_evaluated && audit.history_erase_completed);
  EXPECT_FALSE(audit.completed || audit.deskew_completed || audit.fc_after_known);
  EXPECT_EQ(log.lines, 2);
  EXPECT_FALSE(fixture.filter.get_x().pos.isApprox(before, 0.0));
  EXPECT_EQ(fixture.process.lastOutcome().disposition, fast_lio::ImuDisposition::kFatal);
  EXPECT_EQ(fixture.process.lastOutcome().reason, fast_lio::ImuProcessReason::kPartialPropagation);
}

TEST(ImuProcessValidity, RepeatedUnavailableHistoryRejectionsDoNotConsumeOrMoveTheWatermark)
{
  GapFixture fixture(false);
  auto rejected = scan(10.1 - 0.000511169433594);
  deskewPoints(rejected, {0.0f, 0.5f});  // Repeated all-old rejection must still retain IMU.
  for (int i = 0; i < 20; ++i)
    addImu(rejected, 10.1 + i * 0.005);
  auto queue = rejected.imu;
  fast_lio::ImuFifoTransaction<sensor_msgs::msg::Imu::ConstSharedPtr> transaction;
  int rejectedScans = 0;
  for (int i = 0; i < 161; ++i) {
    const auto token = transaction.borrow(queue, queue.size());
    EXPECT_FALSE(fixture.process.Process(rejected, fixture.filter, fixture.output));
    ASSERT_EQ(fixture.process.lastOutcome().reason, fast_lio::ImuProcessReason::kHistory);
    EXPECT_EQ(transaction.settle(queue, token, fixture.process.lastOutcome().disposition),
              fast_lio::ImuConfirmation::kRetained);
    EXPECT_DOUBLE_EQ(fixture.process.lastProcessedEnd(), 10.1);
    EXPECT_TRUE(fixture.output->empty());
    ++rejectedScans;
  }
  EXPECT_EQ(rejectedScans, 161);
  auto successor = scan(10.1);
  deskewPoints(successor, {0.0f, 100.0f});
  successor.imu = queue;
  const auto token = transaction.borrow(queue, queue.size());
  ASSERT_TRUE(fixture.process.Process(successor, fixture.filter, fixture.output));
  EXPECT_EQ(transaction.settle(queue, token, fixture.process.lastOutcome().disposition),
            fast_lio::ImuConfirmation::kReleased);
  EXPECT_TRUE(queue.empty());
  EXPECT_EQ(fixture.process.integrationLedger().duplicateIntegrations(), 0u);
  EXPECT_EQ(fixture.process.staleOutputReuseCount(), 0u);
}

namespace
{
sensor_msgs::msg::Imu::ConstSharedPtr imuSample(double stamp, const V3D & acc, const V3D & gyro)
{
  MeasureGroup holder;
  addImu(holder, stamp, acc, gyro);
  return holder.imu.back();
}

// The scan (10.1, 10.2] turns about gravity with a constant angular acceleration of 10 rad/s^2 from 10.1: samples
// every 5 ms up to 10.185, then the next one only at 10.21, a 25 ms interval across the scan end.
constexpr double kTurnStart = 10.1;
constexpr double kTurnAcceleration = 10.0;
V3D turnRate(double t)
{
  return V3D(0.0, 0.0, kTurnAcceleration * (t - kTurnStart));
}
MeasureGroup acceleratingTurn()
{
  auto input = scan(kTurnStart);
  for (int i = 0; i <= 17; ++i)
    addImu(input, kTurnStart + i * 0.005, V3D(0.0, 0.0, 9.81), turnRate(kTurnStart + i * 0.005));
  return input;
}
sensor_msgs::msg::Imu::ConstSharedPtr acceleratingTurnNextSample()
{
  return imuSample(10.21, V3D(0.0, 0.0, 9.81), turnRate(10.21));
}
}  // namespace

TEST(ImuProcessValidity, FrameTailIntegratesTheIntervalAcrossTheScanEnd)
{
  constexpr double last = 10.185, next = 10.21, end = 10.2;
  // Pair means integrate a linear rate exactly: up to the last sample, then the 25 ms interval's mean over the 15 ms
  // tail. Holding the last 5 ms interval's mean to the scan end instead gives 0.0485 rad.
  const double through_last = 0.5 * kTurnAcceleration * (last - kTurnStart) * (last - kTurnStart);
  const double expected = through_last + kTurnAcceleration * (0.5 * (last + next) - kTurnStart) * (end - last);
  const double held = through_last + kTurnAcceleration * (last - 0.0025 - kTurnStart) * (end - last);
  ASSERT_GT(std::abs(expected - held), 2e-3);

  GapFixture f(true);
  f.process.gap_params.min_gap_s = 0.1;  // m20: the 25 ms interval is not a gap
  f.process.setFrameTailImu(acceleratingTurnNextSample());
  ASSERT_TRUE(f.process.Process(acceleratingTurn(), f.filter, f.output));
  EXPECT_NEAR(yawOf(f.filter.get_x()), expected, 1e-9);
  EXPECT_EQ(f.process.frameTailCounts().bracketed, 1u);
  EXPECT_EQ(f.process.frameTailCounts().extrapolated, 0u);
  EXPECT_EQ(f.process.gap_summary.gaps, 0);

  // Without the sample after the scan end the last interval's input is held to the end.
  GapFixture without(true);
  without.process.gap_params.min_gap_s = 0.1;
  ASSERT_TRUE(without.process.Process(acceleratingTurn(), without.filter, without.output));
  EXPECT_NEAR(yawOf(without.filter.get_x()), held, 1e-9);
  EXPECT_EQ(without.process.frameTailCounts().bracketed, 0u);
  EXPECT_EQ(without.process.frameTailCounts().extrapolated, 1u);
}

TEST(ImuProcessValidity, ScanEndInsideAnIntervalDoesNotChangeTheRotationAtItsNextSample)
{
  const auto next = acceleratingTurnNextSample();
  const double next_stamp = rclcpp::Time(next->header.stamp).seconds();

  // One scan that ends on the sample at 10.21...
  GapFixture whole(true);
  whole.process.gap_params.min_gap_s = 0.1;
  auto one = acceleratingTurn();
  one.lidar_end_time = next_stamp;
  one.imu.push_back(next);
  ASSERT_TRUE(whole.process.Process(one, whole.filter, whole.output));

  // ...or two, the first ending at 10.2 inside the interval (10.185, 10.21].
  GapFixture cut(true);
  cut.process.gap_params.min_gap_s = 0.1;
  auto first = acceleratingTurn();
  cut.process.setFrameTailImu(next);
  ASSERT_TRUE(cut.process.Process(first, cut.filter, cut.output));
  auto second = scan(first.lidar_end_time);
  second.lidar_end_time = next_stamp;
  second.lidar->points[0].curvature = 5.0f;
  second.imu.push_back(next);
  cut.process.setFrameTailImu(nullptr);
  ASSERT_TRUE(cut.process.Process(second, cut.filter, cut.output));

  const M3D whole_rotation = whole.filter.get_x().rot.toRotationMatrix();
  const M3D cut_rotation = cut.filter.get_x().rot.toRotationMatrix();
  EXPECT_LT(Eigen::AngleAxisd(whole_rotation.transpose() * cut_rotation).angle(), 1e-12);
  // Both are the exact integral of the linear rate up to 10.21.
  const double through_next = 0.5 * kTurnAcceleration * (0.085 * 0.085) + kTurnAcceleration * 0.0975 * 0.025;
  EXPECT_NEAR(yawOf(cut.filter.get_x()), through_next, 1e-9);
  EXPECT_EQ(cut.process.integrationLedger().duplicateIntegrations(), 0u);
}

TEST(ImuProcessValidity, PointsAfterTheLastSampleAreDeskewedWithTheIntervalAcrossTheScanEnd)
{
  // 1 rad/s up to the last sample at 10.185 and 3 rad/s at the next one (10.21): the points between the last sample
  // and the scan end at 10.2 turn with that interval's 2 rad/s, as the state does.
  GapFixture f(true);
  f.process.gap_params.min_gap_s = 0.1;
  // Match the actual S2 gravity magnitude, so this is truly constant velocity.
  const V3D rest = -f.filter.get_x().grav.get_vect() * f.process.gravity_norm() / fast_lio::G_m_s2;
  auto input = scan(10.1);
  deskewPoints(input, {0.0f, 50.0f, 90.0f, 95.0f, 100.0f});
  for (int i = 0; i <= 17; ++i)
    addImu(input, 10.1 + i * 0.005, rest, V3D(0, 0, 1));
  f.process.setFrameTailImu(imuSample(10.21, rest, V3D(0, 0, 3)));
  ASSERT_TRUE(f.process.Process(input, f.filter, f.output));
  const auto yaw = [](double t) {  // t from the scan start
    return t <= 0.085 ? t : 0.085 + 2.0 * (t - 0.085);
  };
  EXPECT_NEAR(yawOf(f.filter.get_x()), yaw(0.1), 1e-9);
  const M3D end = Eigen::AngleAxisd(yaw(0.1), V3D::UnitZ()).toRotationMatrix();
  ASSERT_EQ(f.output->size(), 5u);
  for (const auto & point : *f.output) {
    const double t = point.curvature / 1000.0;
    const V3D expected =
      end.transpose() * (Eigen::AngleAxisd(yaw(t), V3D::UnitZ()) * V3D(8, 0, 0) + V3D(t - 0.1, 0, 0));
    EXPECT_NEAR(point.x, expected.x(), 2e-6);
    EXPECT_NEAR(point.y, expected.y(), 2e-6);
    EXPECT_NEAR(point.z, expected.z(), 2e-6);
  }
  // The point at the scan end is where the frame-end pose sees it.
  EXPECT_FLOAT_EQ(f.output->back().curvature, 100.0f);
  EXPECT_NEAR(f.output->back().x, 8.0, 2e-6);
  EXPECT_NEAR(f.output->back().y, 0.0, 2e-6);
}

TEST(ImuProcessValidity, EmptyScanBridgeUsesTheIntervalAcrossTheScanEnd)
{
  // The IMU stops after 10.195 and resumes at 10.33 at 1.5 rad/s: the scan (10.2, 10.3] has no sample, and the
  // 135 ms interval across it, a gap, turns at the mean of its two samples, 1 rad/s.
  GapFixture f(true);
  f.process.gap_params.min_gap_s = 0.1;
  f.process.gap_params.empty_scans = true;
  const auto resumed = imuSample(10.33, V3D(0.0, 0.0, 9.81), V3D(0.0, 0.0, 1.5));
  auto turning = scan(10.1);
  for (int i = 0; i < 20; ++i)
    addImu(turning, 10.1 + i * 0.005, V3D(0.0, 0.0, 9.81), V3D(0.0, 0.0, 0.5));
  f.process.setFrameTailImu(resumed);
  ASSERT_TRUE(f.process.Process(turning, f.filter, f.output));
  EXPECT_NEAR(yawOf(f.filter.get_x()), 0.5 * 0.095 + 1.0 * 0.005, 1e-9);
  ASSERT_TRUE(f.process.bridgesEmptyScan(10.3));
  f.process.setFrameTailImu(resumed);
  ASSERT_TRUE(f.process.Process(scan(10.2), f.filter, f.output));
  const auto x = f.filter.get_x();
  EXPECT_FALSE(f.output->empty());
  EXPECT_NEAR(yawOf(x), 0.5 * 0.095 + 1.0 * 0.105, 1e-9);
  EXPECT_NEAR((x.vel - V3D(1.0, 0.0, 0.0)).norm(), 0.0, 1e-3);  // held
  EXPECT_EQ(f.process.gap_summary.gaps, 1);
  EXPECT_NEAR(f.process.gap_summary.longest_s, 0.1, 1e-6);
  EXPECT_NEAR(f.process.gap_summary.longest_interval_s, 0.135, 1e-6);  // from 10.195 to 10.33
  EXPECT_EQ(f.process.frameTailCounts().bracketed, 2u);
}

TEST(ImuProcessValidity, FrameTailBracketBeyondCoverageLimitSkipsWithoutPropagatingState)
{
  // F1 (#465): the last initialisation sample at 10.095 and the scan's own at 10.19375 cover the prefix of
  // [10.1, 10.225], while the lookahead right-endpoint sample at 12.69375 forms a 2.5 s > max_gap_s (2.0 s) bracket
  // and must reject as kCoverageGap without mutating state, covariance, or deskewed output.
  GapFixture f(true);
  f.process.coverage_params = {2.0, 0.1};
  f.process.gap_params.min_gap_s = 0.1;
  f.process.gap_params.empty_scans = true;
  const V3D rest = -f.filter.get_x().grav.get_vect() * f.process.gravity_norm() / fast_lio::G_m_s2;

  // GapFixture already committed initialization up to last_lidar_end_time_ = 10.1 (last_imu_ = 10.095).
  // Test [10.1, 10.225] with prefix sample a = 10.19375 and frame-tail right endpoint b = 12.69375 (2.5 s bracket).
  const auto state_before = f.filter.get_x();
  const auto cov_before = f.filter.get_P();
  auto over_limit = scan(10.1);
  over_limit.lidar_end_time = 10.225;
  deskewPoints(over_limit, {0.0f, 125.0f});
  addImu(over_limit, 10.19375, rest, V3D::Zero());
  const auto far_after = imuSample(12.69375, rest, V3D(0.0, 0.0, 2.0));
  f.process.setFrameTailImu(far_after);
  EXPECT_FALSE(f.process.Process(over_limit, f.filter, f.output));
  EXPECT_EQ(f.process.lastStatus(), ImuProcess::ProcessStatus::kCoverageGap);
  EXPECT_EQ(f.process.coverage_result.status, fast_lio::ImuCoverageStatus::kGap);
  EXPECT_NEAR(f.process.coverage_result.max_gap_s, 2.5, 1e-9);
  EXPECT_EQ(f.process.lastOutcome().disposition, fast_lio::ImuDisposition::kCommitted);
  EXPECT_EQ(f.process.lastOutcome().reason, fast_lio::ImuProcessReason::kCoverageGap);
  EXPECT_DOUBLE_EQ(f.process.lastProcessedEnd(), 10.225);
  EXPECT_TRUE(f.output->empty());
  expectUnchangedInitialization(f.filter, state_before, cov_before);

  // Exact boundary (2.0 s == max_gap_s) and disabled limit (max_gap_s = 0) remain accepted.
  for (const double limit_s : {2.0, 0.0}) {
    GapFixture ok(true);
    ok.process.coverage_params = {limit_s, 0.1};
    ok.process.gap_params.min_gap_s = 0.1;
    auto target = scan(10.1);
    target.lidar_end_time = 10.225;
    deskewPoints(target, {0.0f, 125.0f});
    addImu(target, 10.19375, rest, V3D::Zero());
    const double next_t = limit_s == 0.0 ? 12.69375 : (10.19375 + 2.0);
    ok.process.setFrameTailImu(imuSample(next_t, rest, V3D(0.0, 0.0, 0.5)));
    EXPECT_TRUE(ok.process.Process(target, ok.filter, ok.output)) << "limit_s=" << limit_s;
    EXPECT_EQ(ok.process.lastStatus(), ImuProcess::ProcessStatus::kProcessed);
    EXPECT_FALSE(ok.output->empty());
  }
}

// The records Process() leaves for the export companion multiply to the step the filter took over the scan: they
// carry the covariance of the states the companion keeps from the scan's start to the filter's own result.
TEST(ImuProcessValidity, ExportSubstepsCarryTheCovarianceThroughTheScanAsTheFilterDid)
{
  constexpr double kComposedTolerance = 1e-13;
  constexpr double kCorrelationScale = 1e-3;
  GapFixture f(false);
  // A correlated start, so that every block of the transition matters.
  GapFixture::Filter::cov root;
  for (int row = 0; row < root.rows(); ++row)
    for (int column = 0; column < root.cols(); ++column)
      root(row, column) = kCorrelationScale * std::sin(1.0 + 23.0 * row + column);
  GapFixture::Filter::cov start = f.filter.get_P() + root * root.transpose();
  f.filter.change_P(start);
  auto turning = scan(10.1);
  for (int i = 0; i < 20; ++i)
    addImu(turning, 10.1 + i * 0.005, V3D(0.3, -0.2, 9.81), V3D(0.1, -0.05, 0.5));
  ASSERT_TRUE(f.process.Process(turning, f.filter, f.output));

  const fast_lio::fe::ScanImuCompound & steps = f.process.exportSubsteps();
  ASSERT_FALSE(steps.substeps.empty());
  EXPECT_EQ(steps.tStartNs, fast_lio::exportStampNs(10.1));
  Eigen::MatrixXd covariance = fast_lio::exportLiveBlock(start);
  std::int64_t reached = steps.tStartNs;
  for (const auto & step : steps.substeps) {
    EXPECT_GT(step.dtNs, 0);
    reached += step.dtNs;
    covariance = step.phiStep * covariance * step.phiStep.transpose() + step.qStep;
  }
  EXPECT_EQ(reached, fast_lio::exportStampNs(turning.lidar_end_time));
  const Eigen::MatrixXd filtered = fast_lio::exportLiveBlock(f.filter.get_P());
  EXPECT_LT((covariance - filtered).cwiseAbs().maxCoeff(), kComposedTolerance);
  EXPECT_GT((filtered - fast_lio::exportLiveBlock(start)).cwiseAbs().maxCoeff(), kCorrelationScale * kCorrelationScale);
  const auto x = f.filter.get_x();
  EXPECT_EQ(steps.substeps.back().pEndOdom, Eigen::Vector3d(x.pos));
  EXPECT_EQ(steps.substeps.back().qEndOdom.coeffs(), Eigen::Quaterniond(x.rot).coeffs());
}

TEST(ImuProcessValidity, AScanThatPropagatesNothingLeavesNoExportSubstep)
{
  GapFixture f(false);
  auto first = scan(10.1);
  for (int i = 0; i < 20; ++i)
    addImu(first, 10.1 + i * 0.005);
  ASSERT_TRUE(f.process.Process(first, f.filter, f.output));
  ASSERT_FALSE(f.process.exportSubsteps().substeps.empty());

  auto late = scan(13.2);
  for (int i = 0; i < 20; ++i)
    addImu(late, 13.2 + i * 0.005);  // beyond imu_coverage.max_gap_s: the state is held, nothing is propagated
  EXPECT_FALSE(f.process.Process(late, f.filter, f.output));
  ASSERT_EQ(f.process.lastStatus(), ImuProcess::ProcessStatus::kCoverageGap);
  EXPECT_TRUE(f.process.exportSubsteps().substeps.empty());

  // The scan after it starts where the input cursor was rebased to, not where the filter last propagated.
  auto next = scan(13.3);
  for (int i = 0; i < 20; ++i)
    addImu(next, 13.3 + i * 0.005);
  ASSERT_TRUE(f.process.Process(next, f.filter, f.output));
  EXPECT_EQ(f.process.exportSubsteps().tStartNs, fast_lio::exportStampNs(late.lidar_end_time));
  EXPECT_FALSE(f.process.exportSubsteps().substeps.empty());
}

namespace
{
// The filter's error coordinates the cases below read: the rotation about the body's z, which is the heading of a
// level platform, and the gyro bias about it.
constexpr int kHeading = 5;
constexpr int kHeadingGyroBias = 17;
constexpr int kImuPerScan = 20;
constexpr double kImuPeriodS = 0.005;

// The heading's variance with no update at all, from a heading without error: the heading error and the gyro bias
// about the vertical through each prediction step in the closed form the filter takes (imu_exact_discretization.hpp).
// Over a step of length h the error loses h times the bias and gains the reading noise of the sample pair the step
// reads: each reading's variance is the density over the sample period, q_g / h here, and a pair is charged once over
// the time T it is held, 0.5 (T / h) (q_g / h + q_g / h) h^2 = (T / h) q_g h per step. A pair is held over its own
// step, T = h, except a scan's last one: no sample follows it within the scan, so it is held over the scan's tail as
// well, and its two steps each charge 2 q_g h. The bias walks q_b h, which within the step adds q_b h^3 / 3 to the
// error and -q_b h^2 / 2 to its covariance with the bias. While the platform is level and turns about the vertical
// alone at a rate that holds, no other state enters, and no update leaves the filter less sure of the heading than
// this.
struct OpenLoopHeading
{
  double gyroNoise = 0.0, biasNoise = 0.0;  // densities, rad^2/s and rad^2/s^3
  double bias = 0.0, cross = 0.0, heading = 0.0;
  void scan()
  {
    constexpr double h = kImuPeriodS;
    for (int i = 0; i < kImuPerScan; ++i) {
      const double hold = i + 2 < kImuPerScan ? 1.0 : 2.0;
      heading += h * (h * bias - 2.0 * cross + hold * gyroNoise + h * h * biasNoise / 3.0);
      cross -= h * (bias + 0.5 * h * biasNoise);
      bias += h * biasNoise;
    }
  }
};

// No update moves a state by more than its prior standard deviation times the innovation's size in units of the
// innovation's own standard deviation (Cauchy-Schwarz on the gain). A row's variance is at least the lidar's stated
// range and calibration variances, and its residual at the prior is at most the distance between its point there
// and where the scan saw it. So this bounds the heading step of rows whose points lie within displacement.
double headingStepBound(double headingVariance,
                        int rows,
                        double displacement,
                        const lio_slam_core::PhysicalPointNoiseParams & noise)
{
  const double rowVariance = noise.sigma_r_m * noise.sigma_r_m + noise.sigma_trans_cal_m * noise.sigma_trans_cal_m;
  return std::sqrt(headingVariance * rows / rowVariance) * displacement;
}

// The front end from its still window on, as the node runs it: the IMU initialisation and prediction, the lidar
// model on a map seeded from the first scan after the window, and the export companion that holds the map's
// keyframes for the update. The scene is a floor and two walls, seen whole by every scan.
struct StartFixture
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  std::shared_ptr<rclcpp::Context> context = sharedContext();
  std::unique_ptr<rclcpp::Node> node;
  fast_lio::FrontendParams params;
  fast_lio::FrontendMeasurement measurement{params};
  fast_lio::FrontendExportCompanionHost host;
  fast_lio::OdometryFrameDefinition frame;
  MapBackend map;
  ImuProcess process;
  Filter filter;
  Filter::UpdateDiagnostics lidar;
  PointVector scene;
  PointCloudXYZI body, world;
  PointCloudXYZI::Ptr deskewed = std::make_shared<PointCloudXYZI>();
  std::ofstream dump;
  int count = 0, effective = 0, iterations = 0, dumpIteration = 0;
  double residual = 0.0;
  double scanBegin = 10.0;
  std::uint64_t scanSeq = 0;
  // The last update: the farthest any point lay at the prior from where the scan saw it, and the heading step.
  double displacement = 0.0, headingStep = 0.0;
  // Each of its evaluations that gave rows: the iterate it was at, the keyframes its rows named and what carries
  // each keyframe's error to the scan's pose.
  struct Evaluation
  {
    V3D pos;
    M3D rot;
    std::vector<std::uint16_t> slots;
    std::vector<lio_slam_core::fe_export_v2::Matrix6d> gamma;
  };
  std::vector<Evaluation> evaluations;

  StartFixture(double gyroNoise, double gyroBiasNoise)
  {
    rclcpp::NodeOptions options;
    options.context(context);
    node = std::make_unique<rclcpp::Node>("laser_mapping", options);
    initializeOnTenStillSamples(process);
    process.set_acc_cov(V3D::Constant(0.1));
    process.set_gyr_cov(V3D::Constant(gyroNoise));
    process.set_gyr_bias_cov(V3D::Constant(gyroBiasNoise));
    process.coverage_params = {2.0, 0.1};
    std::array<double, 23> epsilon;
    epsilon.fill(0.001);
    filter.init_dyn_share_context(
      get_f,
      df_dx,
      df_dw,
      [](void * self, state_ikfom & state, esekfom::dyn_share_datastruct<double> & data) {
        auto & f = *static_cast<StartFixture *>(self);
        f.measurement.evaluate(
          state,
          data,
          {f.filter.get_P(), f.map, f.body, f.world, f.count, f.scanBegin, 0.0, false, f.process.scanDeskew()},
          {f.effective, f.iterations, f.residual, false, f.dumpIteration, f.dump, f.dump});
        if (data.valid && data.keyframes != nullptr)
          f.evaluations.push_back(
            {state.pos, state.rot.toRotationMatrix(), data.pose_equations->hit_slots, data.keyframes->gamma});
      },
      this,
      4,
      epsilon.data());
    host.configure(0.5);
    fast_lio::ExportProducerSetup setup;
    setup.offlineStep = true;  // the companion carries out its feeds on this thread
    host.startProducer(*node, setup);
    process.export_theta_cols = host.producerThetaCols();
    // A floor 0.5 m under the platform, a wall 2 m ahead and one 2 m to its left, on a 0.1 m grid.
    const auto add = [this](float x, float y, float z) {
      PointType point{};
      point.x = x, point.y = y, point.z = z;
      scene.push_back(point);
    };
    for (int i = -10; i <= 10; ++i) {
      for (int j = -10; j <= 10; ++j)
        add(0.1f * i, 0.1f * j, -0.5f);
      for (int k = -5; k <= 5; ++k) {
        add(2.0f, 0.1f * i, 0.1f * k);
        add(0.1f * i, 2.0f, 0.1f * k);
      }
    }
  }
  StartFixture(const StartFixture &) = delete;
  StartFixture & operator=(const StartFixture &) = delete;

  // The filter's state as the node exports it, its calibration history included: without that history the
  // companion cannot follow the calibration's columns and lends no keyframes.
  fast_lio::PublishedFilterState filterState(const state_ikfom & state) const
  {
    fast_lio::PublishedFilterState published;
    published.stampNs = fast_lio::exportStampNs(scanBegin);
    published.covariance = &filter.get_P();
    published.calibrationHistory = filter.calibrationHistory();
    published.gaitBiasCross = &filter.gaitBiasCross();
    published.rotationOdom = Eigen::Quaterniond(state.rot.coeffs());
    published.velocityOdom = state.vel;
    published.angularVelocityBody = process.lastDeskewAngularVelocity();
    published.lidarPositionImu = state.offset_T_L_I;
    published.lidarRotationImu = Eigen::Quaterniond(state.offset_R_L_I.coeffs());
    published.lidarThetaScale = filter.effectiveLidarThetaScale();
    published.wheelThetaScale = filter.effectiveWheelThetaScale();
    published.xiScale = filter.effectiveXiScale();
    published.liveResetAlreadyDoubled = !filter.isResetLiveDecouplePending();
    return published;
  }

  // One scan's IMU, the specific force and the angular rate given at each sample's time, through the prediction.
  template<typename Imu>
  void predict(const Imu & imuAt)
  {
    auto next = scan(scanBegin);
    for (int i = 0; i < kImuPerScan; ++i) {
      V3D force = V3D(0.0, 0.0, 9.81), rate = V3D::Zero();
      imuAt(scanBegin + i * kImuPeriodS, force, rate);
      addImu(next, scanBegin + i * kImuPeriodS, force, rate);
    }
    ASSERT_TRUE(process.Process(next, filter, deskewed));
    scanBegin = next.lidar_end_time;
    ++scanSeq;
  }
  void predictStill()
  {
    predict([](double, V3D &, V3D &) {});
  }

  // The still window initialises the filter.
  void initialise()
  {
    auto still = scan(scanBegin);
    for (int i = 0; i < kImuPerScan; ++i)
      addImu(still, scanBegin + i * kImuPeriodS);
    ASSERT_FALSE(process.Process(still, filter, deskewed));
    scanBegin = still.lidar_end_time;
  }

  void checkEndpoint(const fast_lio::PublishedFilterState & published)
  {
    const auto & steps = process.exportSubsteps();
    ASSERT_FALSE(steps.substeps.empty());
    std::int64_t end = steps.tStartNs;
    for (const auto & step : steps.substeps)
      end += step.dtNs;
    EXPECT_EQ(end, published.stampNs);
  }

  // The first scan after the window only predicts: the scene is written to the map as that scan's seed, at the
  // pose the filter has there. The seed defines the odometry frame, the filter's covariance is carried into it,
  // and the companion starts from the filter's state there.
  void seed()
  {
    predictStill();
    map.set_downsample_param(0.05f);
    ASSERT_EQ(fast_lio::enableMapPointIdentity(map, true), fast_lio::MapIdentityStatus::kOk);
    fast_lio::buildScanMap(map, scene, scanSeq);
    ASSERT_TRUE(frame.seedDefines(fast_lio::mapBackendHoldsPoints(map), false));
    Filter::cov inSeedFrame = fast_lio::seedFrameCovariance(filter.get_x(), filter.get_P());
    filter.change_P(inSeedFrame);
    const state_ikfom state = filter.get_x();
    const fast_lio::PublishedFilterState seeded = filterState(state);
    checkEndpoint(seeded);
    ASSERT_TRUE(host.onSeedCommitted(
      scanSeq, *fast_lio::mapGeneration(map), scanBegin, state.pos, Eigen::Quaterniond(state.rot.coeffs()), &seeded));
    filter.restartLinearSteps();
  }

  // From the filter's position to the keyframe the last update's rows named.
  double leverArm() const
  {
    const std::uint16_t slot = measurement.poseEquations()->hit_slots.front();
    return (filter.get_x().pos - host.manager().anchorRecord(slot)->positionOdom).norm();
  }

  // The scene as the lidar sees it from a level platform at that position and heading, through the iterated
  // update. considerRollPitch leaves roll and pitch to the gyro, as the node does on a scan it does not trust
  // the lidar's roll and pitch of. Every point gives a row, and every row names a keyframe the companion holds.
  void solve(const V3D & position, double heading, bool considerRollPitch)
  {
    const state_ikfom prior = filter.get_x();
    const M3D toBody = Eigen::AngleAxisd(-heading, V3D::UnitZ()).toRotationMatrix();
    measurement.beginScan();
    ASSERT_TRUE(measurement.prepareScan(scene.size(), count));
    measurement.resizeNormals(count);
    measurement.resizeNeighbours(count);
    body.resize(count);
    world.resize(count);
    displacement = 0.0;
    for (int i = 0; i < count; ++i) {
      const V3D mapped = scene[i].getVector3fMap().cast<double>();
      body[i].getVector3fMap() = (toBody * (mapped - position)).cast<float>();
      const V3D seen = body[i].getVector3fMap().cast<double>();
      displacement = std::max(displacement, (prior.rot * seen + prior.pos - mapped).norm());
    }
    if (considerRollPitch)
      filter.setConsiderRotation(
        3, fast_lio::yawOnlyProjector(prior.rot.toRotationMatrix().transpose() * V3D::UnitZ()).keep);
    host.beginScanUpdate(measurement, process.exportSubsteps(), filter.linearStepsUntouched());
    evaluations.clear();
    double solveTime = 0.0;
    filter.update_iterated_dyn_share_modified(0.001, solveTime, &lidar);
    host.endScanUpdate(measurement);
    filter.clearConsiderRotation();
    headingStep = yawOf(filter.get_x()) - yawOf(prior);
    ASSERT_EQ(effective, count);
    // The update read its keyframes from the companion: without them no row would name one.
    ASSERT_NE(measurement.poseEquations(), nullptr);
    ASSERT_FALSE(measurement.unanchoredRows());
  }

  // The same, of a scan whose rows all name the seed's keyframe.
  void update(const V3D & position, double heading, bool considerRollPitch)
  {
    ASSERT_NO_FATAL_FAILURE(solve(position, heading, considerRollPitch));
    ASSERT_EQ(measurement.poseEquations()->hit_slots.size(), 1U);
  }

  // The scan is published as the node publishes it: the companion takes the filter's steps over the scan.
  void publish(bool mapWrite)
  {
    const state_ikfom state = filter.get_x();
    fast_lio::PublishedWitnessScan sample;
    sample.scanSeq = scanSeq;
    sample.anchor.scanTimeSec = scanBegin;
    sample.anchor.positionOdom = state.pos;
    sample.anchor.rotationOdom = Eigen::Quaterniond(state.rot.coeffs());
    sample.anchor.parked = !mapWrite;
    sample.anchor.currentMapGeneration = *fast_lio::mapGeneration(map);
    sample.dtSec = kImuPerScan * kImuPeriodS;
    sample.meanResidualM = residual;
    sample.mapWrite = mapWrite;
    Filter::cov postTransition, postNoise;
    const auto record = filter.takeLinearSteps(postTransition, postNoise);
    sample.filter = filterState(state);
    checkEndpoint(sample.filter);
    sample.filter.imuSteps = &process.exportSubsteps();
    sample.filter.steps.exact = record.exact;
    if (record.lidar_closed)
      sample.filter.steps.lidarUpdate = &filter.clusteredPoseUpdate();
    if (record.stepped) {
      sample.filter.steps.postTransition = &postTransition;
      sample.filter.steps.postNoise = &postNoise;
    }
    host.afterPublished(measurement, sample, false);
  }

  double headingVariance() const { return filter.get_P()(kHeading, kHeading); }
};

TEST(ImuProcessValidity, ExportRejectsAnUnsetOrOutOfRangeStampBeforeTakingImuSteps)
{
  StartFixture f(1e-4, 1e-6);
  f.initialise();
  ASSERT_NO_FATAL_FAILURE(f.predictStill());
  fast_lio::PublishedWitnessScan sample;
  sample.scanSeq = f.scanSeq;
  sample.anchor.scanTimeSec = f.scanBegin;
  sample.anchor.currentMapGeneration = 1;
  sample.filter.covariance = &f.filter.get_P();
  sample.filter.imuSteps = &f.process.exportSubsteps();
  const auto count = sample.filter.imuSteps->substeps.size();
  ASSERT_GT(count, 0u);
  EXPECT_THROW(f.host.onSeedCommitted(1, 1, f.scanBegin, V3D::Zero(), Eigen::Quaterniond::Identity(), &sample.filter),
               std::logic_error);
  sample.filter.stampNs = fast_lio::kScanEndExclusive;
  EXPECT_THROW(f.host.afterPublished(f.measurement, sample, false), std::logic_error);
  EXPECT_EQ(sample.filter.imuSteps->substeps.size(), count);
}

// Symmetric and positive semidefinite, to the rounding of a matrix of its size and scale.
void expectCovariance(const StartFixture::Filter::cov & P)
{
  const Eigen::SelfAdjointEigenSolver<StartFixture::Filter::cov> eigen(P, Eigen::EigenvaluesOnly);
  ASSERT_EQ(eigen.info(), Eigen::Success);
  const double rounding =
    static_cast<double>(P.rows()) * std::numeric_limits<double>::epsilon() * eigen.eigenvalues().cwiseAbs().maxCoeff();
  EXPECT_LE((P - P.transpose()).cwiseAbs().maxCoeff(), rounding);
  EXPECT_GE(eigen.eigenvalues().minCoeff(), -rounding);
}

// A drive on level ground from rest: it speeds up straight ahead, turns left at the speed it reached, brakes
// straight and stands. The specific force and the angular rate are the body's, as an IMU at its origin reads them.
struct Drive
{
  static constexpr double kAccel = 2.0, kTurnRate = 0.5;                 // m/s^2, rad/s
  static constexpr double kSpeedUpS = 0.3, kTurnS = 0.4, kBrakeS = 0.3;  // whole scans
  static constexpr double kSpeed = kAccel * kSpeedUpS;
  double begin = 0.0;

  bool parkedAt(double stamp) const { return stamp - begin >= kSpeedUpS + kTurnS + kBrakeS; }
  void imuAt(double stamp, V3D & force, V3D & rate) const
  {
    const double t = stamp - begin;
    if (t < kSpeedUpS) {
      force.x() = kAccel;
    } else if (t < kSpeedUpS + kTurnS) {
      force.y() = kSpeed * kTurnRate;
      rate.z() = kTurnRate;
    } else if (!parkedAt(stamp)) {
      force.x() = -kAccel;
    }
  }
  void poseAt(double stamp, V3D & position, double & heading) const
  {
    const double t = std::min(stamp - begin, kSpeedUpS + kTurnS + kBrakeS);
    const double speedUp = std::min(t, kSpeedUpS);
    const double turn = std::min(std::max(t - kSpeedUpS, 0.0), kTurnS);
    const double brake = std::max(t - kSpeedUpS - kTurnS, 0.0);
    heading = kTurnRate * turn;
    const double braked = kSpeed * brake - 0.5 * kAccel * brake * brake;
    position = V3D(0.5 * kAccel * speedUp * speedUp, 0.0, 0.0) +
               kSpeed / kTurnRate * V3D(std::sin(heading), 1.0 - std::cos(heading), 0.0) +
               braked * V3D(std::cos(heading), std::sin(heading), 0.0);
  }
};
}  // namespace

// The seed frame's transform is the state's error as the frame the seed defines sees it. A truth off the
// estimate by an error has its pose at the seed where the estimate has it once the world is turned and moved to
// bring it there; its velocity and its gravity turn with the world, and nothing in the body's own frame does.
// The transform is the derivative of that over the filter's own boxplus and boxminus.
TEST(SeedFrame, TheTransformIsTheStatesErrorSeenFromTheFrameTheSeedDefines)
{
  state_ikfom seed;
  seed.pos = V3D(1.0, -2.0, 0.5);
  seed.rot = SO3(Eigen::Quaterniond(Eigen::AngleAxisd(0.35, V3D::UnitZ()) * Eigen::AngleAxisd(-0.18, V3D::UnitX()) *
                                    Eigen::AngleAxisd(0.12, V3D::UnitY())));
  seed.offset_R_L_I = SO3(Eigen::Quaterniond(Eigen::AngleAxisd(0.2, V3D(1.0, 1.0, 0.0).normalized())));
  seed.offset_T_L_I = V3D(0.1, -0.05, 0.3);
  seed.vel = V3D(0.7, -0.3, 0.2);
  seed.bg = V3D(0.01, -0.02, 0.005);
  seed.ba = V3D(0.04, -0.02, 0.05);
  seed.grav = S2(Eigen::AngleAxisd(0.07, V3D(1.0, -2.0, 0.0).normalized()) * V3D(0.0, 0.0, -fast_lio::G_m_s2));
  const auto seenFromTheSeed = [&seed](const Eigen::Matrix<double, state_ikfom::DOF, 1> & error) {
    state_ikfom truth = seed;
    truth.boxplus(error);
    const M3D turn = seed.rot.toRotationMatrix() * truth.rot.toRotationMatrix().transpose();
    state_ikfom seen = truth;
    seen.pos = seed.pos;
    seen.rot = seed.rot;
    seen.vel = turn * V3D(truth.vel);
    seen.grav = S2(V3D(turn * truth.grav.get_vect()));
    Eigen::Matrix<double, state_ikfom::DOF, 1> inFrame;
    seen.boxminus(inFrame, seed);
    return inFrame;
  };
  const fast_lio::SeedFrameMatrix transform = fast_lio::seedFrameTransform(seed);
  // Central differences: the step's square bounds what they leave out, the state's rounding over the step what
  // they add.
  constexpr double step = 1e-5;
  for (int column = 0; column < state_ikfom::DOF; ++column) {
    Eigen::Matrix<double, state_ikfom::DOF, 1> error = Eigen::Matrix<double, state_ikfom::DOF, 1>::Zero();
    error(column) = step;
    const Eigen::Matrix<double, state_ikfom::DOF, 1> numeric =
      (seenFromTheSeed(error) - seenFromTheSeed(-error)) / (2.0 * step);
    EXPECT_LE((transform.col(column) - numeric).lpNorm<Eigen::Infinity>(), 10.0 * step * step) << "column " << column;
  }
}

// In the frame its seed defines the state has no pose error left, and its covariance is one still. What the
// body itself can measure is as uncertain as before: the reading of its accelerometer at rest and its velocity
// in its own frame do not know which frame the world's vectors are written in.
TEST(SeedFrame, TheSeedTakesThePoseErrorAndLeavesWhatTheBodyMeasures)
{
  state_ikfom seed;
  seed.pos = V3D(1.0, -2.0, 0.5);
  seed.rot = SO3(Eigen::Quaterniond(Eigen::AngleAxisd(0.35, V3D::UnitZ()) * Eigen::AngleAxisd(-0.18, V3D::UnitX())));
  seed.vel = V3D(0.7, -0.3, 0.2);
  seed.ba = V3D(0.04, -0.02, 0.05);
  seed.grav = S2(Eigen::AngleAxisd(0.07, V3D(1.0, -2.0, 0.0).normalized()) * V3D(0.0, 0.0, -fast_lio::G_m_s2));
  // A covariance of every state with every other, the gravity's own aside: before the seed the frame's vertical
  // is the gravity.
  constexpr int kRotation = 3, kVelocity = 12, kGravity = 21;
  fast_lio::SeedFrameMatrix root = fast_lio::SeedFrameMatrix::Zero();
  for (int row = 0; row < kGravity; ++row) {
    for (int column = 0; column < state_ikfom::DOF; ++column)
      root(row, column) = 0.01 * std::sin(1.0 + 3.0 * row + 7.0 * column);
  }
  const fast_lio::SeedFrameMatrix before = root * root.transpose();
  const Eigen::Matrix2d ofGravityBefore = before.bottomRightCorner<2, 2>();
  ASSERT_TRUE(ofGravityBefore.isZero(0.0));

  const fast_lio::SeedFrameMatrix seeded = fast_lio::seedFrameCovariance(seed, before);
  EXPECT_TRUE(seeded.topRows<6>().isZero(0.0));
  EXPECT_TRUE(seeded.leftCols<6>().isZero(0.0));
  expectCovariance(seeded);
  // What the attitude was unsure of is now the gravity's.
  const Eigen::Matrix2d ofGravity = seeded.bottomRightCorner<2, 2>();
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(ofGravity).eigenvalues().minCoeff(), 0.0);

  // The body's velocity R^T v moves by itself crossed with theta when R becomes R Exp(theta).
  const M3D toBody = seed.rot.toRotationMatrix().transpose();
  const V3D bodyVelocity = toBody * V3D(seed.vel);
  M3D acrossBodyVelocity;
  acrossBodyVelocity << 0.0, -bodyVelocity.z(), bodyVelocity.y(), bodyVelocity.z(), 0.0, -bodyVelocity.x(),
    -bodyVelocity.y(), bodyVelocity.x(), 0.0;
  Eigen::Matrix<double, 6, state_ikfom::DOF> measured = Eigen::Matrix<double, 6, state_ikfom::DOF>::Zero();
  measured.topRows<3>() = fast_lio::stationaryGravityRows(seed).jacobian;
  measured.block<3, 3>(3, kRotation) = acrossBodyVelocity;
  measured.block<3, 3>(3, kVelocity) = toBody;
  const Eigen::Matrix<double, 6, 6> known = measured * before * measured.transpose();
  const Eigen::Matrix<double, 6, 6> kept = measured * seeded * measured.transpose();
  // Each entry sums the products of a covariance entry with two rows, through the seed's transform or not.
  const Eigen::Matrix<double, 6, state_ikfom::DOF> direct = measured.cwiseAbs();
  const Eigen::Matrix<double, 6, state_ikfom::DOF> carried = direct * fast_lio::seedFrameTransform(seed).cwiseAbs();
  const double terms = (direct * before.cwiseAbs() * direct.transpose()).maxCoeff() +
                       (carried * before.cwiseAbs() * carried.transpose()).maxCoeff();
  const double rounding =
    static_cast<double>(state_ikfom::DOF * state_ikfom::DOF) * std::numeric_limits<double>::epsilon() * terms;
  EXPECT_LE((kept - known).cwiseAbs().maxCoeff(), rounding);
  EXPECT_GT(known.diagonal().minCoeff(), 0.0);
}

// The first seed that takes points into a map nothing else has placed defines the frame, and only it.
TEST(SeedFrame, IsDefinedByTheFirstSeedOfAMapNothingElsePlaced)
{
  fast_lio::OdometryFrameDefinition cold;
  EXPECT_FALSE(cold.seedDefines(false, false)) << "a build that took no point defines nothing";
  EXPECT_TRUE(cold.seedDefines(true, false)) << "and leaves the next build to";
  EXPECT_FALSE(cold.seedDefines(true, false));

  fast_lio::OdometryFrameDefinition awaitingPrior;
  EXPECT_TRUE(awaitingPrior.seedDefines(true, false)) << "the prior map is not installed yet";
  EXPECT_FALSE(awaitingPrior.seedDefines(true, true)) << "installed later, it keeps the frame it finds";

  fast_lio::OdometryFrameDefinition deliveredPrior;
  EXPECT_FALSE(deliveredPrior.seedDefines(true, true)) << "the prior map's frame is the frame";
  EXPECT_FALSE(deliveredPrior.seedDefines(true, false));

  fast_lio::OdometryFrameDefinition placedStart;
  placedStart.placedOtherwise();
  EXPECT_FALSE(placedStart.seedDefines(true, false)) << "a start pose given from outside";

  fast_lio::OdometryFrameDefinition rebuilt;
  EXPECT_TRUE(rebuilt.seedDefines(true, false));
  rebuilt.placedOtherwise();
  EXPECT_FALSE(rebuilt.seedDefines(false, false)) << "a rebuild that took no point";
  EXPECT_FALSE(rebuilt.seedDefines(true, false)) << "the build after it continues the mission's frame";
}

// The odometry frame is the pose of the scan that seeds the map: its six coordinates carry no error there, and
// the first keyframe is written with none. With a variance given to them, a scan a few centimetres from that
// keyframe read the lever arm times that variance as a correlation of its position with its heading, and a
// sideways innovation of a centimetre turned the heading by tens of degrees.
TEST(ImuProcessValidity, AStillStartKeepsTheHeadingWithinItsGyroDriftThroughTheFirstScans)
{
  constexpr double kGyroNoise = 1e-4, kGyroBiasNoise = 1e-6;
  StartFixture f(kGyroNoise, kGyroBiasNoise);
  const auto noise = f.params.lidar_noise;
  f.initialise();
  ASSERT_FALSE(HasFatalFailure());
  // Until the seed the frame is the start's. Its origin and its heading carry no variance, and no covariance
  // with anything; roll and pitch are as uncertain as the levelling left them, and the gravity not at all.
  EXPECT_TRUE(f.filter.get_P().topRows<3>().isZero(0.0));
  EXPECT_TRUE(f.filter.get_P().row(kHeading).isZero(0.0));
  EXPECT_GT(f.filter.get_P()(3, 3), 0.0);
  EXPECT_TRUE(f.filter.get_P().bottomRows<2>().isZero(0.0));
  // The seed is written one scan of prediction later and takes the frame over: what the pose drifted by until
  // then is no error in it, and the levelling's uncertainty is the gravity's from there on.
  f.seed();
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_TRUE(f.filter.get_P().topRows<6>().isZero(0.0));
  EXPECT_GT(f.filter.get_P()(21, 21), 0.0);
  EXPECT_GT(f.filter.get_P()(22, 22), 0.0);
  expectCovariance(f.filter.get_P());
  OpenLoopHeading open{kGyroNoise, kGyroBiasNoise, f.filter.get_P()(kHeadingGyroBias, kHeadingGyroBias)};
  // The first update comes one scan after the seed. Until then the heading has the gyro's drift since the seed
  // alone, to the rounding of the IMU stamps each step lies between.
  const double stampRounding = 4.0 * std::numeric_limits<double>::epsilon() * f.scanBegin / kImuPeriodS;
  f.predictStill();
  open.scan();
  EXPECT_NEAR(f.headingVariance(), open.heading, stampRounding * open.heading);

  // That scan sees the platform 15 mm ahead of the prediction, and leaves roll and pitch to the gyro.
  constexpr double kSeenAheadM = 0.015;
  double prior = f.headingVariance();
  f.update(f.filter.get_x().pos + V3D(kSeenAheadM, 0.0, 0.0), 0.0, true);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_LE(std::abs(f.headingStep), headingStepBound(open.heading, f.count, f.displacement, noise));
  EXPECT_GT(f.headingVariance(), 0.0);
  EXPECT_LE(f.headingVariance(), prior);
  // The keyframe was written at the seed, where the frame is, and this scan ends one scan after it. All the
  // error the filter's position has is what an error of its velocity has carried it since the seed, so it
  // reads the 15 mm from the keyframe as its own and moves by them, no further. The keyframe is not revised:
  // it is now more than a centimetre and at most the 15 mm away.
  EXPECT_GT(f.leverArm(), 0.010);
  EXPECT_LE(f.leverArm(), kSeenAheadM);
  f.publish(false);

  // The next scan sees the platform 10 mm to the left of the prediction, across that lever arm.
  f.predictStill();
  open.scan();
  prior = f.headingVariance();
  EXPECT_LE(prior, open.heading);
  f.update(f.filter.get_x().pos + V3D(0.0, 0.010, 0.0), 0.0, false);
  ASSERT_FALSE(HasFatalFailure());
  EXPECT_LE(std::abs(f.headingStep), headingStepBound(open.heading, f.count, f.displacement, noise));
  // K R K^T <= P: the heading's gain row, in units of the rows' standard deviation, is within the prior's.
  EXPECT_LE(f.lidar.gain_row_norm(kHeading), std::sqrt(open.heading));
  EXPECT_GT(f.headingVariance(), 0.0);
  EXPECT_LE(f.headingVariance(), prior);
  expectCovariance(f.filter.get_P());
}

// The same bounds hold scan after scan while the platform drives away from the first keyframe, turns, brakes and
// stands with its velocity held at zero: the covariance stays a covariance, and the heading is never less sure
// than the gyro alone would leave it, nor moved by more than that allows.
TEST(ImuProcessValidity, DrivingTurningAndStandingKeepTheCovarianceAndTheHeadingStepBounded)
{
  constexpr double kGyroNoise = 1e-4, kGyroBiasNoise = 1e-6;
  constexpr double kHeldSpeedSigma = 0.01;  // m/s, of the zero velocity a standing scan is given
  constexpr int kScans = 13;
  StartFixture f(kGyroNoise, kGyroBiasNoise);
  const auto noise = f.params.lidar_noise;
  f.initialise();
  ASSERT_FALSE(HasFatalFailure());
  f.seed();
  ASSERT_FALSE(HasFatalFailure());
  OpenLoopHeading open{kGyroNoise, kGyroBiasNoise, f.filter.get_P()(kHeadingGyroBias, kHeadingGyroBias)};
  const Drive drive{f.scanBegin};
  for (int scan = 0; scan < kScans; ++scan) {
    SCOPED_TRACE(scan);
    const bool parked = drive.parkedAt(f.scanBegin);
    f.predict([&drive](double stamp, V3D & force, V3D & rate) { drive.imuAt(stamp, force, rate); });
    ASSERT_FALSE(HasFatalFailure());
    open.scan();
    expectCovariance(f.filter.get_P());
    const double prior = f.headingVariance();
    // Until the first update the two are equal, to the rounding of the IMU stamps each step lies between.
    const double stampRounding = 4.0 * std::numeric_limits<double>::epsilon() * f.scanBegin / kImuPeriodS;
    EXPECT_LE(prior, open.heading * (1.0 + stampRounding));
    V3D position;
    double heading = 0.0;
    drive.poseAt(f.scanBegin, position, heading);
    f.update(position, heading, parked);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_LE(std::abs(f.headingStep), headingStepBound(open.heading, f.count, f.displacement, noise));
    EXPECT_LE(f.lidar.gain_row_norm(kHeading), std::sqrt(open.heading));
    EXPECT_GT(f.headingVariance(), 0.0);
    EXPECT_LE(f.headingVariance(), prior);
    if (parked) {
      Eigen::Matrix<double, Eigen::Dynamic, 23> H = Eigen::Matrix<double, 3, 23>::Zero();
      H.block<3, 3>(0, 12).setIdentity();
      const Eigen::VectorXd held = -V3D(f.filter.get_x().vel);
      f.filter.update_simple(H, held, Eigen::VectorXd::Constant(3, kHeldSpeedSigma * kHeldSpeedSigma));
    }
    expectCovariance(f.filter.get_P());
    f.publish(!parked);
  }
  // The drive left the first keyframe behind: by the end its lever arm is the distance driven, less the chord
  // the turn cut off, which is more than the straight stretches alone.
  EXPECT_GT(f.leverArm(), Drive::kAccel * Drive::kSpeedUpS * Drive::kSpeedUpS);
}

namespace
{
using FrameMotion = Eigen::Matrix<double, 6, 1>;  // a shift of the odometry frame, then a turn of it about its origin

// What that motion is at a pose: the pose's position goes with the turn and the shift, and its attitude turns,
// seen through toOwn in the coordinates the pose's rotation error is kept in.
FrameMotion motionAt(const V3D & position, const M3D & toOwn, const FrameMotion & frame)
{
  FrameMotion motion;
  motion << frame.tail<3>().cross(position) + frame.head<3>(), toOwn * frame.tail<3>();
  return motion;
}

V3D keyframePosition(const StartFixture & f, std::uint16_t slot)
{
  return f.host.manager().anchorRecord(slot)->positionOdom;
}

// Scans at rest, each written to the map, until a write starts a second keyframe: a write joins the seed's
// keyframe while that is young enough, and the first one past that age starts another. That scan's write is then
// a patch of a wall 0.3 m behind the platform, 0.4 m square: the second keyframe's points.
void writeASecondKeyframesPatch(StartFixture & f)
{
  const auto keyframes = [&f] {
    return f.host.manager().activeAnchorCount();
  };
  const int youngScans = static_cast<int>(lio_slam_core::fe_export_v2::B2CappedConfig::schemeBeta().deltaTimeMaxSec /
                                          (kImuPerScan * kImuPeriodS));
  for (int scan = 0; scan <= youngScans + 1 && keyframes() == 1U; ++scan) {
    f.predictStill();
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const V3D predicted = f.filter.get_x().pos;
    f.update(predicted, 0.0, false);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    f.publish(true);
  }
  ASSERT_EQ(keyframes(), 2U);
  PointVector patch;
  for (int i = -2; i <= 2; ++i) {
    for (int k = -2; k <= 2; ++k) {
      PointType point{};
      point.x = -0.3f, point.y = 0.1f * i, point.z = 0.1f * k;
      patch.push_back(point);
    }
  }
  const int patchPoints = static_cast<int>(patch.size());
  auto written = fast_lio::beginScanProvenance(true, f.scanSeq, patch.size());
  for (int i = 0; i < patchPoints; ++i)
    written.noteDownsampled(i);
  fast_lio::stageMapProvenance(f.map, std::move(written));
  PointVector direct;
  ASSERT_EQ(fast_lio::addStagedPoints(f.map, patch, direct), patchPoints);
  f.scene.insert(f.scene.end(), patch.begin(), patch.end());
}

// What carries a keyframe's error takes the frame's motion at the keyframe to that motion at the pose the
// update started from, in the filter's coordinates there, whichever evaluation read it: to the rounding of
// the two positions.
void expectKeyframesCarriedFromWhereTheUpdateStarted(const StartFixture & f)
{
  const StartFixture::Evaluation & started = f.evaluations.front();
  for (std::size_t at = 0; at < f.evaluations.size(); ++at) {
    SCOPED_TRACE(at);
    const StartFixture::Evaluation & evaluation = f.evaluations[at];
    ASSERT_EQ(evaluation.gamma.size(), evaluation.slots.size());
    for (std::size_t r = 0; r < evaluation.slots.size(); ++r) {
      const V3D keyframe = keyframePosition(f, evaluation.slots[r]);
      const double rounding =
        4.0 * std::numeric_limits<double>::epsilon() * (started.pos.norm() + keyframe.norm() + 1.0);
      for (int axis = 0; axis < 6; ++axis) {
        const FrameMotion frame = FrameMotion::Unit(axis);
        const FrameMotion carried = evaluation.gamma[r] * motionAt(keyframe, M3D::Identity(), frame);
        const FrameMotion own = motionAt(started.pos, started.rot.transpose(), frame);
        EXPECT_LE((carried - own).cwiseAbs().maxCoeff(), rounding) << "keyframe " << r << " axis " << axis;
      }
    }
  }
}

// The update's own step says so of the state it corrected: under a motion of the whole frame the corrected
// position has that motion at the pose the update started from, the corrected attitude has it carried over the
// update's two changes of tangent, and no other state has any. The update gets there by cancelling the rows'
// information on the pose against the same information on the keyframes, so it holds to the rounding of that
// information, a sum over the scan's rows, relative to the direction they tell least of.
void expectTheStepTakesNothingFromAMotionOfTheFrame(StartFixture & f)
{
  const StartFixture::Evaluation & started = f.evaluations.front();
  const StartFixture::Evaluation & last = f.evaluations.back();
  ASSERT_TRUE(f.lidar.valid);
  const auto & step = f.filter.clusteredPoseUpdate();
  ASSERT_EQ(step.wTop18.cols(), 12);
  const Eigen::SelfAdjointEigenSolver<lio_slam_core::fe_export_v2::Matrix6d> information(
    f.measurement.poseEquations()->G);
  ASSERT_EQ(information.info(), Eigen::Success);
  ASSERT_GT(information.eigenvalues()(0), 0.0);
  const double informationRounding = static_cast<double>(f.count) * std::numeric_limits<double>::epsilon() *
                                     information.eigenvalues()(5) / information.eigenvalues()(0);
  const M3D corrected = f.filter.get_x().rot.toRotationMatrix();
  const MTK::vect<3, double> toIterate = Log(M3D(started.rot.transpose() * last.rot));
  const MTK::vect<3, double> toCorrected = Log(M3D(last.rot.transpose() * corrected));
  const M3D tangents = MTK::A_matrix(toCorrected).transpose() * MTK::A_matrix(toIterate).transpose();
  for (int axis = 0; axis < 6; ++axis) {
    SCOPED_TRACE(axis);
    const FrameMotion frame = FrameMotion::Unit(axis);
    StartFixture::Filter::vectorized_state live = StartFixture::Filter::vectorized_state::Zero();
    live.head<6>() = motionAt(started.pos, started.rot.transpose(), frame);
    Eigen::Matrix<double, 12, 1> held;
    for (int r = 0; r < 2; ++r)
      held.segment<6>(6 * r) =
        motionAt(keyframePosition(f, last.slots[static_cast<std::size_t>(r)]), M3D::Identity(), frame);
    StartFixture::Filter::vectorized_state expected = live;
    expected.segment<3>(3) = tangents * live.segment<3>(3);
    const StartFixture::Filter::vectorized_state after = step.aTop18 * live - step.wTop18 * held;
    const double rounding = informationRounding * (live.norm() + held.norm());
    EXPECT_LE((after - expected).cwiseAbs().maxCoeff(), rounding) << (after - expected).transpose();
  }
}
}  // namespace

// A keyframe's error reaches a scan's rows through the pose the scan's update starts from. The prior's
// covariance of the scan's pose with a keyframe is over the errors there, and the filter carries both to the
// tangent of each iterate together, so a motion of the whole frame, the scan's pose and its keyframes alike,
// cancels in every row at every iterate and the update corrects nothing by it. Carried from the iterate's pose,
// the keyframe's error would no longer be the pose's own under such a motion, and the update would take the
// difference for a measurement. A keyframe whose rows the residual gate admits only after the first step is
// the case: it is first read at an iterate centimetres from where the update started.
TEST(KeyframeGauge, AKeyframeFirstNamedByALaterIterateIsCarriedFromThePoseTheUpdateStartedFrom)
{
  constexpr double kGyroNoise = 1e-4, kGyroBiasNoise = 1e-6;
  StartFixture f(kGyroNoise, kGyroBiasNoise);
  f.initialise();
  ASSERT_FALSE(HasFatalFailure());
  f.seed();
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_NO_FATAL_FAILURE(writeASecondKeyframesPatch(f));

  // The next scan's prediction leaves its pose to the lidar: its accelerometer and gyro noise put centimetres
  // and hundredths of a radian on the pose, against the millimetre the rows resolve. The scan sees the platform
  // 8 cm behind the prediction and turned by 0.01 rad. A row is admitted while its residual is under a ninth
  // of the root of its range. The floor's and the walls' rows, two metres away, are in at the prediction and
  // name the seed's keyframe; the patch's, a quarter of a metre away, are not until the first step has taken
  // the pose most of the way.
  constexpr double kLooseAccel = 100.0, kLooseGyro = 1.0;  // (m/s^2)^2, (rad/s)^2
  constexpr double kSeenBehindM = 0.08, kSeenTurnedRad = 0.01;
  f.process.set_acc_cov(V3D::Constant(kLooseAccel));
  f.process.set_gyr_cov(V3D::Constant(kLooseGyro));
  f.predictStill();
  ASSERT_FALSE(HasFatalFailure());
  const state_ikfom prior = f.filter.get_x();
  f.solve(prior.pos - V3D(kSeenBehindM, 0.0, 0.0), yawOf(prior) + kSeenTurnedRad, false);
  ASSERT_FALSE(HasFatalFailure());
  const std::vector<StartFixture::Evaluation> & evaluations = f.evaluations;
  ASSERT_GE(evaluations.size(), 2U);
  const StartFixture::Evaluation & started = evaluations.front();
  ASSERT_EQ(started.slots.size(), 1U);
  const auto joined = std::find_if(
    evaluations.begin(), evaluations.end(), [](const StartFixture::Evaluation & at) { return at.slots.size() == 2U; });
  ASSERT_NE(joined, evaluations.end());
  // The first step took the pose most of the way.
  ASSERT_GT((joined->pos - started.pos).norm(), 0.5 * kSeenBehindM);
  ASSERT_EQ(evaluations.back().slots.size(), 2U);

  ASSERT_NO_FATAL_FAILURE(expectKeyframesCarriedFromWhereTheUpdateStarted(f));
  ASSERT_NO_FATAL_FAILURE(expectTheStepTakesNothingFromAMotionOfTheFrame(f));
}
