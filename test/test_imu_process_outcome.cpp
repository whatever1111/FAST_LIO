#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <iterator>
#include <memory>
#include <optional>
#include <vector>

#include "IMU_Processing.hpp"
#include "imu_process_outcome.hpp"

TEST(ImuProcessOutcome, CoverageReanchorsCommitButMalformedCoverageDoesNot)
{
  using fast_lio::ImuCoverageStatus;
  using fast_lio::ImuDisposition;
  for (const auto status : {ImuCoverageStatus::kGap, ImuCoverageStatus::kStart, ImuCoverageStatus::kEnd})
    EXPECT_EQ(fast_lio::imuCoverageOutcome(status).disposition, ImuDisposition::kCommitted);
  for (const auto status : {ImuCoverageStatus::kInvalid, ImuCoverageStatus::kUnordered})
    EXPECT_EQ(fast_lio::imuCoverageOutcome(status).disposition, ImuDisposition::kInvalid);
  EXPECT_EQ(fast_lio::imuCoverageOutcome(ImuCoverageStatus::kEmpty).disposition, ImuDisposition::kUncommitted);
}

TEST(ImuProcessOutcome, EveryReasonHasAStableName)
{
  for (std::size_t i = 0; i < static_cast<std::size_t>(fast_lio::ImuProcessReason::kCount); ++i)
    EXPECT_STRNE(fast_lio::imuProcessReasonName(static_cast<fast_lio::ImuProcessReason>(i)), "unknown");
}

namespace
{
using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
constexpr int kRotation = decltype(state_ikfom::rot)::IDX;
constexpr int kGyroBias = decltype(state_ikfom::bg)::IDX;

// The M20's IMU (config/profiles/m20/fast_lio.yaml): 200 Hz, and its densities in rad^2/s, m^2/s^3, rad^2/s^3 and
// m^2/s^5.
constexpr double kPeriod = 0.005;
constexpr double kGyroDensity = 2.5e-7;
constexpr double kAccelDensity = 2.3e-5;
constexpr double kGyroBiasWalk = 2.0e-10;
constexpr double kAccelBiasWalk = 1.0e-7;
constexpr int kSamplesPerScan = 20;  // 10 Hz scans
constexpr double kScanPeriod = kSamplesPerScan * kPeriod;
constexpr int kStillScans = 15;  // the still start: 1.5 s of 300 samples
constexpr int kStillSamples = kStillScans * kSamplesPerScan;
constexpr double kStart = 10.0;
constexpr double kScatter = 1e-3;  // rad/s, of the gyro samples about the bias
const V3D kGyroBiasTruth(0.002, -0.001, 0.0015);

// What the gyro of the body at rest reads at sample k: its bias, and a scatter about it.
V3D gyroReading(int k, double scatter)
{
  return kGyroBiasTruth + scatter * V3D(std::sin(1.3 * k), std::cos(0.7 * k + 0.4), std::sin(2.1 * k + 1.1));
}

// Scan `index` from kStart with its samples of a body at rest, and one point at its end to deskew.
MeasureGroup stillScan(int index, double scatter)
{
  MeasureGroup scan;
  scan.lidar_beg_time = kStart + index * kScanPeriod;
  scan.lidar_end_time = scan.lidar_beg_time + kScanPeriod;
  scan.lidar = std::make_shared<PointCloudXYZI>();
  PointType point{};
  point.x = 1.0f;
  point.curvature = 100.0f;  // ms after the scan's start
  scan.lidar->push_back(point);
  for (int i = 0; i < kSamplesPerScan; ++i) {
    const int k = index * kSamplesPerScan + i;
    const V3D gyro = gyroReading(k, scatter);
    auto imu = std::make_shared<sensor_msgs::msg::Imu>();
    imu->header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround((kStart + k * kPeriod) * 1e9)));
    imu->angular_velocity.x = gyro.x();
    imu->angular_velocity.y = gyro.y();
    imu->angular_velocity.z = gyro.z();
    imu->linear_acceleration.z = 9.81;
    scan.imu.push_back(imu);
  }
  return scan;
}

// A filter the IMU processing initialised on kStillScans scans at rest, with the M20's noise.
struct StillStart
{
  ImuProcess process;
  Filter filter;
  PointCloudXYZI::Ptr output = std::make_shared<PointCloudXYZI>();
  std::vector<V3D> window;  // the initialisation's gyro samples
  int next_scan = kStillScans;

  explicit StillStart(double scatter)
  {
    process.coverage_params = {2.0, 0.1};
    process.set_gyr_cov(V3D::Constant(kGyroDensity));
    process.set_acc_cov(V3D::Constant(kAccelDensity));
    process.set_gyr_bias_cov(V3D::Constant(kGyroBiasWalk));
    process.set_acc_bias_cov(V3D::Constant(kAccelBiasWalk));
    process.init_static_params.minSamples = kStillSamples;
    process.init_static_params.minDurationS = (kStillSamples - 1) * kPeriod - 1e-6;
    double epsilon[23];
    std::fill(std::begin(epsilon), std::end(epsilon), 0.001);
    filter.init_dyn_share(
      get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon);
    for (int index = 0; index < kStillScans; ++index) {
      process.Process(stillScan(index, scatter), filter, output);
      for (int i = 0; i < kSamplesPerScan; ++i)
        window.push_back(gyroReading(index * kSamplesPerScan + i, scatter));
    }
  }

  // The next scan at rest, predicted.
  bool propagate(double scatter) { return process.Process(stillScan(next_scan++, scatter), filter, output); }
};

M3D skew(const V3D & v)
{
  M3D s;
  s << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return s;
}

// The first scan's point-to-plane rows: a floor 0.5 m below the body and walls 2 m ahead and 2 m to its left, seen
// with the true attitude rolled 2 mrad from the estimate, so the residuals are millimetres. h = n.(R p + t) + d over
// the body points p; the filter's attitude is perturbed on the right, and the extrinsic is not estimated.
struct PlaneRows
{
  Eigen::Matrix<double, Eigen::Dynamic, state_ikfom::DOF> jacobian;
  Eigen::VectorXd residual;
};

PlaneRows firstScanRows(const state_ikfom & estimate)
{
  const M3D attitude = estimate.rot.toRotationMatrix();
  const M3D truth = attitude * Eigen::AngleAxisd(0.002, V3D::UnitX()).toRotationMatrix();
  const V3D position = estimate.pos;
  std::vector<V3D> normals;
  std::vector<double> offsets;
  std::vector<V3D> world;
  const auto add = [&](const V3D & normal, double offset, const V3D & point) {
    normals.push_back(normal);
    offsets.push_back(offset);
    world.push_back(point);
  };
  for (int i = -7; i <= 7; ++i)
    for (int j = -7; j <= 7; ++j)
      add(V3D::UnitZ(), 0.5, V3D(0.2 * i, 0.2 * j, -0.5));
  for (int i = -4; i <= 4; ++i) {
    for (int j = -2; j <= 2; ++j) {
      add(V3D::UnitX(), -2.0, V3D(2.0, 0.25 * i, 0.25 * j));
      add(V3D::UnitY(), -2.0, V3D(0.25 * i, 2.0, 0.25 * j));
    }
  }
  const auto rows = static_cast<Eigen::Index>(world.size());
  PlaneRows out;
  out.jacobian = Eigen::Matrix<double, Eigen::Dynamic, state_ikfom::DOF>::Zero(rows, state_ikfom::DOF);
  out.residual.resize(rows);
  for (Eigen::Index row = 0; row < rows; ++row) {
    const V3D & normal = normals[row];
    const V3D body = truth.transpose() * (world[row] - position);
    out.residual(row) = -(normal.dot(attitude * body + position) + offsets[row]);
    out.jacobian.block<1, 3>(row, 0) = normal.transpose();
    out.jacobian.block<1, 3>(row, kRotation) = -normal.transpose() * attitude * skew(body);
  }
  return out;
}

struct FirstUpdate
{
  V3D gyro_bias_step = V3D::Zero();  // rad/s
  double roll_step = 0.0;            // rad
};

// The first lidar update of a still start, one scan of prediction after it: the update levels the attitude, and the
// gyro bias follows by what the prediction tied the two with, its variance times the scan's span. With
// start_bias_variance the start gives the bias that variance instead of its window's.
FirstUpdate firstLidarUpdate(std::optional<double> start_bias_variance)
{
  StillStart start(kScatter);
  if (start_bias_variance) {
    Filter::cov P = start.filter.get_P();
    P.block<3, 3>(kGyroBias, kGyroBias).diagonal().setConstant(*start_bias_variance);
    start.filter.change_P(P);
  }
  EXPECT_TRUE(start.propagate(kScatter));
  const state_ikfom before = start.filter.get_x();
  const PlaneRows rows = firstScanRows(before);
  start.filter.update_simple(
    rows.jacobian, rows.residual, Eigen::VectorXd::Constant(rows.residual.size(), 0.015 * 0.015));
  const state_ikfom after = start.filter.get_x();
  const Eigen::AngleAxisd turn(before.rot.toRotationMatrix().transpose() * after.rot.toRotationMatrix());
  return {V3D(after.bg) - V3D(before.bg), turn.angle() * turn.axis().x()};
}
}  // namespace

// Before any window the gyro's single-sample variance is its density over the nominal period; a still start
// measures it, as the scatter of its samples.
TEST(ImuStillStart, TheGyroSampleVarianceIsTheStartsScatter)
{
  ImuProcess fresh;
  fresh.set_gyr_cov(V3D::Constant(kGyroDensity));
  EXPECT_EQ(fresh.gyroSampleVariance(), V3D::Constant(kGyroDensity / kPeriod));

  StillStart start(kScatter);
  V3D mean = V3D::Zero();
  for (const V3D & sample : start.window)
    mean += sample / kStillSamples;
  V3D scatter = V3D::Zero();
  for (const V3D & sample : start.window)
    scatter += (sample - mean).cwiseAbs2() / kStillSamples;
  EXPECT_LT((start.process.gyroSampleVariance() - scatter).cwiseAbs().maxCoeff(), 1e-18);
}

// A still start knows the gyro bias as well as its window's mean does: the rate noise averaged over the span T, the
// bias's walk across it (a third of the walk over T is left at the window's end) and the samples' scatter over
// their count. 1e-4 (rad/s)^2 is what a start in motion is given.
TEST(ImuStillStart, TheGyroBiasVarianceIsThatOfTheWindowsMean)
{
  StillStart start(kScatter);
  ASSERT_EQ(start.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete);
  V3D mean = V3D::Zero();
  for (const V3D & sample : start.window)
    mean += sample / kStillSamples;
  V3D scatter = V3D::Zero();
  for (const V3D & sample : start.window)
    scatter += (sample - mean).cwiseAbs2() / kStillSamples;
  // The samples span a period less than their count does; the window counts one for each.
  const double span = kStillSamples * kPeriod;
  const Filter::cov & P = start.filter.get_P();
  for (int axis = 0; axis < 3; ++axis) {
    const double expected = kGyroDensity / span + span / 3.0 * kGyroBiasWalk + scatter(axis) / kStillSamples;
    EXPECT_NEAR(P(kGyroBias + axis, kGyroBias + axis), expected, 1e-15) << "axis " << axis;
    EXPECT_LT(P(kGyroBias + axis, kGyroBias + axis), 5e-7) << "axis " << axis;
  }
}

// The first scan's millimetre residuals level the attitude by about 2 mrad. The gyro bias of a still start barely
// follows; one the start gave 1e-4 (rad/s)^2 takes most of the 2 mrad over the 0.1 s the prediction tied them over.
TEST(ImuStillStart, TheFirstLidarUpdateLeavesTheGyroBiasAlone)
{
  constexpr double kBound = 0.002 * M_PI / 180.0;  // rad/s
  const FirstUpdate still = firstLidarUpdate(std::nullopt);
  EXPECT_GT(still.roll_step, 1e-3);
  EXPECT_LT(still.gyro_bias_step.norm(), kBound);
  const FirstUpdate loose = firstLidarUpdate(1e-4);
  EXPECT_GT(loose.roll_step, 1e-3);
  EXPECT_GT(loose.gyro_bias_step.norm(), kBound);
}

// The specific-force window the prediction carries closes once per span of rest and starts again at its end: the
// gyro bias the node measures from it is the mean of that window's samples alone, and the scans before the next
// full window give none.
TEST(ImuStillStart, AWindowAtRestClosesOncePerSpan)
{
  StillStart start(0.0);
  const fast_lio::SpecificForceWindowParams params;
  std::vector<int> closed_after;
  for (int scan = 1; scan <= 25; ++scan) {
    ASSERT_TRUE(start.propagate(0.0)) << "scan " << scan;
    fast_lio::ImuSpecificForceWindow & window = start.process.specificForceWindow();
    window.noteScan(true);
    const std::optional<fast_lio::SpecificForceClosure> closure =
      window.closeIfComplete(1.0, fast_lio::restingEdge(), params);
    if (!closure)
      continue;
    closed_after.push_back(scan);
    EXPECT_TRUE(closure->all_static) << "scan " << scan;
    EXPECT_NEAR(closure->duration, 1.0, 1e-12) << "scan " << scan;
    EXPECT_LT((closure->mean_rate - kGyroBiasTruth).norm(), 1e-15) << "scan " << scan;
    window.finishClosure();  // the node's updates of the closure took it
  }
  EXPECT_EQ(closed_after, (std::vector<int>{10, 20}));
}
