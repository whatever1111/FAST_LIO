#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <vector>

#include "IMU_Processing.hpp"
#include "imu_process_outcome.hpp"
#include "wheel_measurement.hpp"

namespace
{
// Allocations of this thread while observed: around Process() alone, never around the scans' construction or gtest.
thread_local bool observe_allocations = false;
thread_local std::size_t allocations = 0;
}  // namespace
void * operator new(std::size_t size)
{
  if (observe_allocations)
    ++allocations;
  if (void * result = std::malloc(size ? size : 1))
    return result;
  throw std::bad_alloc();
}
void * operator new[](std::size_t size)
{
  return ::operator new(size);
}
void operator delete(void * ptr) noexcept
{
  std::free(ptr);
}
void operator delete[](void * ptr) noexcept
{
  std::free(ptr);
}
void operator delete(void * ptr, std::size_t) noexcept
{
  std::free(ptr);
}
void operator delete[](void * ptr, std::size_t) noexcept
{
  std::free(ptr);
}
void * operator new(std::size_t size, std::align_val_t alignment)
{
  if (observe_allocations)
    ++allocations;
  void * result = nullptr;
  if (posix_memalign(&result, static_cast<std::size_t>(alignment), size ? size : 1) != 0)
    throw std::bad_alloc();
  return result;
}
void * operator new[](std::size_t size, std::align_val_t alignment)
{
  return ::operator new(size, alignment);
}
void operator delete(void * ptr, std::align_val_t) noexcept
{
  std::free(ptr);
}
void operator delete[](void * ptr, std::align_val_t) noexcept
{
  std::free(ptr);
}
void operator delete(void * ptr, std::size_t, std::align_val_t) noexcept
{
  std::free(ptr);
}
void operator delete[](void * ptr, std::size_t, std::align_val_t) noexcept
{
  std::free(ptr);
}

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

// Before any window the gyro's single-sample variance is its density over the nominal period; a still start measures
// the scatter of its samples, and a sample's variance is the larger of the two on each axis: the density's under a
// scatter of 1 mrad/s, the scatter's under one of 20 mrad/s.
TEST(ImuStillStart, TheGyroSampleVarianceIsTheDensitysOrTheStartsScatterWhicheverIsLarger)
{
  ImuProcess fresh;
  fresh.set_gyr_cov(V3D::Constant(kGyroDensity));
  const V3D nominal = V3D::Constant(kGyroDensity / kPeriod);
  EXPECT_EQ(fresh.gyroSampleVariance(), nominal);

  for (const double amplitude : {kScatter, 0.02}) {
    StillStart start(amplitude);
    ASSERT_EQ(start.process.lastOutcome().reason, fast_lio::ImuProcessReason::kInitializationComplete) << amplitude;
    V3D mean = V3D::Zero();
    for (const V3D & sample : start.window)
      mean += sample / kStillSamples;
    V3D scatter = V3D::Zero();
    for (const V3D & sample : start.window)
      scatter += (sample - mean).cwiseAbs2() / kStillSamples;
    if (amplitude == kScatter) {
      EXPECT_LT(scatter.maxCoeff(), nominal.minCoeff());
    } else {
      EXPECT_GT(scatter.minCoeff(), nominal.maxCoeff());
    }
    EXPECT_LT((start.process.gyroSampleVariance() - scatter.cwiseMax(nominal)).cwiseAbs().maxCoeff(), 1e-18)
      << amplitude;
  }
}

// A scan's tail past its last sample holds the last pair's input over two steps, the pair's own and the stretch to
// the scan's end: the filter charges both for the pair's hold over them (fast_lio::addSampledReadingNoise23(), hold 2).
// Over a scan of twenty samples 5 ms apart at rest, from no covariance and with no bias walk, the attitude's charge is
// 22 h q against an error of 20.5 h q (the pair's earlier sample is read over 1.5 h); charged one step's hold apiece it
// would be 20 h q, under the error. With a sample 2.5 ms after the scan's end the tail reads that sample's pair, held
// 7.5 ms over its 5 ms in the scan: 20.5 h q against 19.5 h q. The scan's effective gyro density, the largest support
// of a sample times its variance, is 1.5 q and q.
TEST(ImuStillStart, AScansTailIsChargedForThePairItHolds)
{
  for (const bool after_end : {false, true}) {
    StillStart start(0.0);
    start.process.set_gyr_bias_cov(V3D::Zero());
    Filter::cov none = Filter::cov::Zero();
    start.filter.change_P(none);
    if (after_end) {
      auto next = std::make_shared<sensor_msgs::msg::Imu>(*stillScan(start.next_scan, 0.0).imu.back());
      const double stamp = kStart + (start.next_scan + 1) * kScanPeriod + 0.5 * kPeriod;
      next->header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(stamp * 1e9)));
      start.process.setFrameTailImu(next);
    }
    ASSERT_TRUE(start.propagate(0.0)) << after_end;
    const double h_q = kPeriod * kGyroDensity;
    const double charged = (after_end ? 20.5 : 22.0) * h_q;
    const double error = (after_end ? 19.5 : 20.5) * h_q;
    const M3D attitude = start.filter.get_P().block<3, 3>(kRotation, kRotation);
    EXPECT_LT((attitude - charged * M3D::Identity()).cwiseAbs().maxCoeff(), 1e-9 * charged) << after_end;
    EXPECT_GT(charged, error);
    if (!after_end) {
      EXPECT_LT(20.0 * h_q, error);
    }
    const double effective = (after_end ? 1.0 : 1.5) * kGyroDensity;
    EXPECT_LT((start.process.scanEffectiveGyrPsd() - V3D::Constant(effective)).cwiseAbs().maxCoeff(), 1e-9 * effective)
      << after_end;
  }
}

// The production entry allocates nothing once its scratch has grown to the scans it sees: Process() over scans no
// larger than the ones before (a hundred points, twenty IMU samples) takes the prediction, the specific-force window,
// the deskew and the export's records through their kept capacity. A larger scan grows the scratch once, and the scans
// after it allocate nothing again.
TEST(ImuHotPath, ProcessAllocatesNothingOnceItsScratchHasGrown)
{
  StillStart start(0.0);
  const auto scanOf = [](int index, int points) {
    MeasureGroup scan = stillScan(index, 0.0);
    for (int i = 1; i < points; ++i) {
      PointType point{};
      point.x = 1.0f + 0.01f * static_cast<float>(i);
      point.y = 0.5f;
      point.curvature = static_cast<float>(100.0 * i / points);  // ms after the scan's start
      scan.lidar->push_back(point);
    }
    return scan;
  };
  const auto observe = [&start](const std::vector<MeasureGroup> & scans) {
    std::size_t counted = 0;
    for (const MeasureGroup & scan : scans) {
      allocations = 0;
      observe_allocations = true;
      const bool processed = start.process.Process(scan, start.filter, start.output);
      observe_allocations = false;
      EXPECT_TRUE(processed);
      counted += allocations;
    }
    return counted;
  };
  std::vector<MeasureGroup> warm;
  for (int k = 0; k < 2; ++k)
    warm.push_back(scanOf(start.next_scan++, 100));
  observe(warm);
  std::vector<MeasureGroup> steady;
  for (int k = 0; k < 10; ++k)
    steady.push_back(scanOf(start.next_scan++, 100));
  EXPECT_EQ(observe(steady), 0u);

  std::vector<MeasureGroup> larger{scanOf(start.next_scan++, 400)};
  EXPECT_GT(observe(larger), 0u);
  std::vector<MeasureGroup> after;
  for (int k = 0; k < 5; ++k)
    after.push_back(scanOf(start.next_scan++, 400));
  EXPECT_EQ(observe(after), 0u);
  EXPECT_EQ(start.output->size(), 400u);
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

// Astra P1-05 regression: consecutive empty-IMU scans reusing the same last raw IMU pair must grow the
// held-pair variance quadratically across scans ((3h)^2 * sigma^2 / 2 = 4.5 h^2 sigma^2, not 3 h^2 sigma^2).
TEST(ImuGapPolicy, ConsecutiveEmptyImuScansAccumulateQuadraticPairHoldVariance)
{
  StillStart held_run(0.0);
  StillStart fresh_run(0.0);

  constexpr double kStepH = 0.01;
  // Isolate gyro reading noise alone (zero bias walk, allow bridging empty scans, gap threshold > kStepH).
  for (StillStart * run : {&held_run, &fresh_run}) {
    run->process.set_gyr_cov(V3D::Constant(kGyroDensity));
    run->process.set_acc_cov(V3D::Constant(kAccelDensity));
    run->process.set_gyr_bias_cov(V3D::Zero());
    run->process.set_acc_bias_cov(V3D::Zero());
    run->process.coverage_params = {2.0, 1.0};
    run->process.gap_params.enabled = true;
    run->process.gap_params.empty_scans = true;
    run->process.gap_params.min_gap_s = 0.5;
    run->filter.change_P(Filter::cov::Zero());
  }

  const double t0 = kStart + kStillScans * kScanPeriod;
  const auto makeImuMsg = [](double t_sec) {
    auto imu = std::make_shared<sensor_msgs::msg::Imu>();
    imu->header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround(t_sec * 1e9)));
    imu->angular_velocity.x = kGyroBiasTruth.x();
    imu->angular_velocity.y = kGyroBiasTruth.y();
    imu->angular_velocity.z = kGyroBiasTruth.z();
    imu->linear_acceleration.z = 9.81;
    return imu;
  };
  const auto makeScan = [](double beg, double end) {
    MeasureGroup scan;
    scan.lidar_beg_time = beg;
    scan.lidar_end_time = end;
    scan.lidar = std::make_shared<PointCloudXYZI>();
    PointType pt{};
    pt.x = 1.0f;
    pt.curvature = static_cast<float>((end - beg) * 1e3);
    scan.lidar->push_back(pt);
    return scan;
  };

  // Scan 1: [t0, t0 + h] bracketed by one raw pair separated by h.
  {
    MeasureGroup s1_held = makeScan(t0, t0 + kStepH);
    s1_held.imu.push_back(makeImuMsg(t0));
    s1_held.imu.push_back(makeImuMsg(t0 + kStepH));
    ASSERT_TRUE(held_run.process.Process(s1_held, held_run.filter, held_run.output));

    MeasureGroup s1_fresh = makeScan(t0, t0 + kStepH);
    s1_fresh.imu.push_back(makeImuMsg(t0));
    s1_fresh.imu.push_back(makeImuMsg(t0 + kStepH));
    ASSERT_TRUE(fresh_run.process.Process(s1_fresh, fresh_run.filter, fresh_run.output));
  }
  // Scans 2 and 3: held_run gets zero new IMU samples (reusing the pair from Scan 1); fresh_run gets new samples.
  for (int seg = 1; seg <= 2; ++seg) {
    const double beg = t0 + seg * kStepH;
    const double end = beg + kStepH;
    MeasureGroup s_held = makeScan(beg, end);
    ASSERT_TRUE(held_run.process.Process(s_held, held_run.filter, held_run.output)) << "seg=" << seg;

    MeasureGroup s_fresh = makeScan(beg, end);
    s_fresh.imu.push_back(makeImuMsg(end));
    ASSERT_TRUE(fresh_run.process.Process(s_fresh, fresh_run.filter, fresh_run.output)) << "seg=" << seg;
  }

  // Exact gyro reading variance per sample is sigma_g^2 = kGyroDensity / kPeriod (initialized from 200 Hz still start).
  // Over 3h reading the same pair mean (w0 + w1)/2, true angle variance is (3h)^2 * (sigma_g^2 / 2) = 4.5 h^2
  // sigma_g^2.
  const double sigma_g_sq = kGyroDensity / kPeriod;
  const double true_held_var = 4.5 * kStepH * kStepH * sigma_g_sq;
  for (int axis = 0; axis < 3; ++axis) {
    const double var_held = held_run.filter.get_P()(kRotation + axis, kRotation + axis);
    const double var_fresh = fresh_run.filter.get_P()(kRotation + axis, kRotation + axis);
    EXPECT_GE(var_held, true_held_var - 1e-12) << "axis=" << axis;
    EXPECT_GT(var_held, 1.4 * var_fresh) << "axis=" << axis;
  }
}

// Carbon P0-2A-3 regression: a bridged IMU gap must inflate covariance via an exact PSD linear step
// (applyLinearStep) instead of calling change_P(), preserving preLidarStepsExact() and calibrationHistory().
TEST(ImuGapPolicy, BridgedImuGapPreservesExactPreLidarStepsAndCalibration)
{
  StillStart start(0.0);
  start.process.coverage_params = {2.0, 1.0};
  start.process.gap_params.enabled = true;
  start.process.gap_params.min_gap_s = 0.05;

  // Seed non-zero 13D wheel sensitivity before the gap scan.
  Filter::CalibrationHistory b_seed = Filter::CalibrationHistory::Zero();
  b_seed(kRotation, 7) = 0.25;
  start.filter.applyLinearStep(Filter::cov::Identity(), Filter::cov::Zero(), &b_seed);
  ASSERT_NE(start.filter.calibrationHistory(), nullptr);

  // Build a scan with a 0.08 s internal IMU gap (> gap_s = 0.05 s).
  start.filter.restartLinearSteps();
  const double t_beg = kStart + start.next_scan * kScanPeriod;
  const double t_end = t_beg + kScanPeriod;
  MeasureGroup gap_scan;
  gap_scan.lidar_beg_time = t_beg;
  gap_scan.lidar_end_time = t_end;
  gap_scan.lidar = std::make_shared<PointCloudXYZI>();
  PointType pt{};
  pt.x = 1.0f;
  pt.curvature = 100.0f;
  gap_scan.lidar->push_back(pt);
  for (const double offset : {0.0, 0.01, 0.09, 0.10}) {
    auto imu = std::make_shared<sensor_msgs::msg::Imu>();
    imu->header.stamp = rclcpp::Time(static_cast<int64_t>(std::llround((t_beg + offset) * 1e9)));
    imu->angular_velocity.x = kGyroBiasTruth.x();
    imu->angular_velocity.y = kGyroBiasTruth.y();
    imu->angular_velocity.z = kGyroBiasTruth.z();
    imu->linear_acceleration.z = 9.81;
    gap_scan.imu.push_back(imu);
  }

  const auto p_before = fast_lio::exportLiveBlock(start.filter.get_P());
  ASSERT_TRUE(start.process.Process(gap_scan, start.filter, start.output));
  EXPECT_GT(start.process.gap_summary.gaps, 0);
  EXPECT_TRUE(start.filter.preLidarStepsExact());
  // NEW-P1-02: mid-scan gap inflation is folded into the preceding positive-dt substep by stageExportSubstep()
  // so every exported substep keeps dtNs > 0 while replaying (phiStep, qStep) reproduces esekf's post-gap P_LL
  // exactly (including Phi_2 * Q_gap * Phi_2^T transport across post-gap substeps).
  ASSERT_FALSE(start.process.exportSubsteps().substeps.empty());
  auto p_replayed = p_before;
  for (const auto & sub : start.process.exportSubsteps().substeps) {
    EXPECT_GT(sub.dtNs, 0);
    p_replayed = sub.phiStep * p_replayed * sub.phiStep.transpose() + sub.qStep;
  }
  const auto p_after = fast_lio::exportLiveBlock(start.filter.get_P());
  EXPECT_LT((p_replayed - p_after).cwiseAbs().maxCoeff(), 1e-12);
  ASSERT_NE(start.filter.calibrationHistory(), nullptr);
  EXPECT_NEAR((*start.filter.calibrationHistory())(kRotation, 7), 0.25, 1e-3);
}

// Pillar 5.C behavioral regression test:
// Separating L2-orthogonal sampled-reading noise (`ImuProcess::scanReadingProcessNoise`) from continuous Brownian bias
// walk (`walk_only = total_process - read_process`) inside `beginLidarImuSources`, together with boundary-only wheel
// `rows.tail_shared`, keeps `deskew_update.process.block<3, 3>(18, 18)` equal to `walk_only.block<3, 3>(18, 18)`
// (`1.000x`, < 1e-16) with zero Cauchy-Schwarz cross-inflation from wheel gyro feedback.
TEST(ImuProcessOutcome, OrthogonalReadingDeskewProcessEliminatesBiasWalkCrossInflation)
{
  StillStart thm5(0.0);
  StillStart thm14(0.0);

  const auto makeImuAt = [](double tSec) {
    auto imu = std::make_shared<sensor_msgs::msg::Imu>();
    imu->header.stamp = rclcpp::Time(static_cast<std::int64_t>(std::llround(tSec * 1e9)));
    imu->angular_velocity.x = kGyroBiasTruth.x();
    imu->angular_velocity.y = kGyroBiasTruth.y();
    imu->angular_velocity.z = kGyroBiasTruth.z();
    imu->linear_acceleration.z = 9.81;
    return imu;
  };

  fast_lio::WheelModelParams wheelParams;
  wheelParams.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  wheelParams.sigma_lever = 0.04;
  wheelParams.sigma_mount = 0.005;
  wheelParams.sigma_still = 0.02 / 3.0;
  wheelParams.sigma_vx_floor = 0.075;
  wheelParams.sigma_vy = 0.15;
  wheelParams.sigma_vz = 0.12;
  wheelParams.slip_k = 0.0;
  fast_lio::WheelFit fit;
  fit.v = 1.2;
  fit.sample_max_vx = 0.075 * 0.075;
  fit.endpoint_bound_vx = 0.075 * 0.075;
  fit.endpoint_bound_lat = 0.15 * 0.15;
  fit.lateral_observed = true;

  // Verify WheelAngularEndpoint & WheelSplitRows tail_shared contract for both <= end_ns and > end_ns.
  {
    const Eigen::Vector3d gyrVar = thm5.process.gyroSampleVariance();
    const double tEnd = 20.0;
    std::vector<sensor_msgs::msg::Imu::ConstSharedPtr> exactImu{makeImuAt(19.995), makeImuAt(20.000)};
    const auto epExact = fast_lio::angularEndpointFromImu(exactImu, tEnd, gyrVar);
    ASSERT_EQ(epExact.status, fast_lio::WheelAngularStatus::kValid);
    EXPECT_LE(epExact.last_stamp_ns, static_cast<std::int64_t>(std::llround(tEnd * 1e9)));
    const auto mExact = fast_lio::wheelMeasurement(fit,
                                                   0.0,
                                                   Eigen::Matrix3d::Identity(),
                                                   Eigen::Vector3d(1.2, 0.0, 0.0),
                                                   kGyroBiasTruth,
                                                   epExact,
                                                   Eigen::Matrix3d::Identity(),
                                                   wheelParams);
    ASSERT_TRUE(mExact.has_value());
    const auto rowsExact = fast_lio::wheelSplitRows(*mExact, fit, wheelParams, 0.0, 0.0);
    EXPECT_TRUE(rowsExact.tail_shared.isZero(0.0));
    EXPECT_FALSE(rowsExact.shared.isZero(0.0));

    std::vector<sensor_msgs::msg::Imu::ConstSharedPtr> straddleImu{makeImuAt(19.9975), makeImuAt(20.0025)};
    const auto epStraddle = fast_lio::angularEndpointFromImu(straddleImu, tEnd, gyrVar);
    ASSERT_EQ(epStraddle.status, fast_lio::WheelAngularStatus::kValid);
    EXPECT_GT(epStraddle.last_stamp_ns, static_cast<std::int64_t>(std::llround(tEnd * 1e9)));
    EXPECT_NEAR(epStraddle.weights(0), 0.5, 1e-12);
    EXPECT_NEAR(epStraddle.weights(1), 0.5, 1e-12);
    const auto mStraddle = fast_lio::wheelMeasurement(fit,
                                                      0.0,
                                                      Eigen::Matrix3d::Identity(),
                                                      Eigen::Vector3d(1.2, 0.0, 0.0),
                                                      kGyroBiasTruth,
                                                      epStraddle,
                                                      Eigen::Matrix3d::Identity(),
                                                      wheelParams);
    ASSERT_TRUE(mStraddle.has_value());
    const auto rowsStraddle = fast_lio::wheelSplitRows(*mStraddle, fit, wheelParams, 0.0, 0.0);
    // Only w1^2 * last_cov enters tail_shared (0.25 vs w0^2 + w1^2 = 0.50 in shared -> exact 0.5x!).
    EXPECT_LT((rowsStraddle.tail_shared - 0.5 * rowsStraddle.shared).cwiseAbs().maxCoeff(), 1e-18);
  }

  // Seed Scan 0 boundary on both arms, then run 10 scans with wheel boundary feedback + prepareLidarDeskewUpdate.
  fast_lio::ScanImuBoundary bnd5;
  fast_lio::ScanImuBoundary bnd14;
  {
    const MeasureGroup seedScan = stillScan(thm5.next_scan, 0.0);
    ++thm5.next_scan;
    ++thm14.next_scan;
    ASSERT_TRUE(thm5.process.Process(seedScan, thm5.filter, thm5.output));
    ASSERT_TRUE(thm14.process.Process(seedScan, thm14.filter, thm14.output));
    for (const auto & imu : seedScan.imu) {
      const std::int64_t ns = rclcpp::Time(imu->header.stamp).nanoseconds();
      bnd5.observe(ns);
      bnd14.observe(ns);
    }
    const std::int64_t endNs = fast_lio::exportStampNs(seedScan.lidar_end_time);
    const std::int64_t latestNs = rclcpp::Time(seedScan.imu.back()->header.stamp).nanoseconds();
    thm5.filter.noteMeasurementImuStamp(latestNs);
    thm14.filter.noteMeasurementImuStamp(latestNs);
    bnd5.seed(endNs, latestNs);
    bnd14.seed(endNs, latestNs);
    thm5.filter.seedImuSourcesAtMapSeed(
      thm5.process.scanReadingProcessNoise(), seedScan.lidar_beg_time, 1e-9 * static_cast<double>(latestNs));
    thm14.filter.seedImuSourcesAtMapSeed(fast_lio::scanProcessNoise(thm14.process.exportSubsteps()),
                                         seedScan.lidar_beg_time,
                                         1e-9 * static_cast<double>(latestNs));
  }

  double maxThm14BaRatio = 0.0;
  for (int sc = 0; sc < 10; ++sc) {
    const MeasureGroup scan = stillScan(thm5.next_scan++, 0.0);
    ++thm14.next_scan;
    thm5.process.setFrameTailImu(nullptr);
    thm14.process.setFrameTailImu(nullptr);

    thm5.filter.restartLinearSteps();
    thm14.filter.restartLinearSteps();
    ASSERT_TRUE(thm5.process.Process(scan, thm5.filter, thm5.output));
    ASSERT_TRUE(thm14.process.Process(scan, thm14.filter, thm14.output));

    const std::vector<sensor_msgs::msg::Imu::ConstSharedPtr> wheelImu(scan.imu.begin(), scan.imu.end());
    for (const auto & imu : wheelImu) {
      const std::int64_t ns = rclcpp::Time(imu->header.stamp).nanoseconds();
      bnd5.observe(ns);
      bnd14.observe(ns);
    }
    const std::int64_t latestRaw = rclcpp::Time(wheelImu.back()->header.stamp).nanoseconds();
    const std::int64_t endNs = fast_lio::exportStampNs(scan.lidar_end_time);
    thm5.filter.noteMeasurementImuStamp(latestRaw);
    thm14.filter.noteMeasurementImuStamp(latestRaw);

    // Theorem 5 orthogonal reading + walk decomposition.
    const auto & steps5 = thm5.process.exportSubsteps();
    const auto sup5 = bnd5.finish(steps5.tStartNs, endNs, latestRaw);
    const bool credible5 = thm5.filter.linearStepsUntouched() && sup5.continuous;
    ASSERT_TRUE(credible5);
    const Filter::cov total5 = fast_lio::scanProcessNoise(steps5);
    const Filter::cov read5 = thm5.process.scanReadingProcessNoise();
    const Filter::cov head5 = thm5.process.scanReadingProcessNoise(fast_lio::ScanImuBoundary::none, sup5.head_end);
    const Filter::cov tail5 = sup5.fresh_tail ? thm5.process.scanReadingProcessNoise(sup5.tail_start) : read5;
    EXPECT_TRUE((read5.block<3, 3>(18, 18).isZero(0.0)));
    const Filter::cov readDeskew5 = thm5.filter.beginLidarImuSources(read5, head5, tail5, sup5.fresh_tail, credible5);
    const Filter::cov walkDiff5 = total5 - read5;
    const Filter::cov walkOnly5 = 0.5 * (walkDiff5 + walkDiff5.transpose());
    const Filter::cov deskewProc5 = readDeskew5 + walkOnly5;

    const Eigen::Matrix3d expectedBaWalk = (kAccelBiasWalk * kScanPeriod) * Eigen::Matrix3d::Identity();
    EXPECT_LT((walkOnly5.block<3, 3>(18, 18) - expectedBaWalk).cwiseAbs().maxCoeff(), 1e-16) << "sc=" << sc;
    if (sc == 0) {
      EXPECT_LT((deskewProc5.block<3, 3>(18, 18) - walkOnly5.block<3, 3>(18, 18)).cwiseAbs().maxCoeff(), 1e-16);
    }
    EXPECT_NEAR(deskewProc5(18, 18) / walkOnly5(18, 18), 1.0, 1e-5) << "sc=" << sc;

    // Thm14 control (mixed total_process inside beginLidarImuSources without boundary-only tail_shared).
    const auto & steps14 = thm14.process.exportSubsteps();
    const auto sup14 = bnd14.finish(steps14.tStartNs, endNs, latestRaw);
    const Filter::cov total14 = fast_lio::scanProcessNoise(steps14);
    const Filter::cov head14 =
      fast_lio::scanProcessNoise(steps14, nullptr, fast_lio::ScanImuBoundary::none, sup14.head_end);
    const Filter::cov tail14 =
      sup14.fresh_tail ? fast_lio::scanProcessNoise(steps14, nullptr, sup14.tail_start) : total14;
    const Filter::cov deskewProc14 =
      thm14.filter.beginLidarImuSources(total14, head14, tail14, sup14.fresh_tail, sup14.continuous);
    maxThm14BaRatio = std::max(maxThm14BaRatio, deskewProc14(18, 18) / expectedBaWalk(0, 0));

    // Wheel update: last_stamp_ns <= end_ns -> rows.tail_shared is identically zero.
    const auto ep = fast_lio::angularEndpointFromImu(wheelImu, scan.lidar_end_time, thm5.process.gyroSampleVariance());
    ASSERT_EQ(ep.status, fast_lio::WheelAngularStatus::kValid);
    const auto wm = fast_lio::wheelMeasurement(fit,
                                               0.0,
                                               Eigen::Matrix3d::Identity(),
                                               Eigen::Vector3d::Zero(),
                                               kGyroBiasTruth,
                                               ep,
                                               Eigen::Matrix3d::Identity(),
                                               wheelParams);
    ASSERT_TRUE(wm.has_value());
    const auto rows = fast_lio::wheelSplitRows(*wm, fit, wheelParams, 0.0, 0.0);
    EXPECT_TRUE(rows.tail_shared.isZero(0.0));

    const auto & recent5 = thm5.filter.wheelImuPrior(ep.t0, 1e-9 * static_cast<double>(latestRaw));
    const double gamma5 = thm5.filter.optimalSplitGamma<3>(
      rows.rows, rows.h, rows.own, rows.shared, recent5, &rows.persistent, scan.lidar_end_time);
    Filter::LinearUpdateStep<3> corr5;
    ASSERT_TRUE(thm5.filter.update_split<3>(rows.rows,
                                            rows.h,
                                            rows.residual,
                                            rows.own + (1.0 + 1.0 / gamma5) * rows.shared,
                                            gamma5 * recent5,
                                            corr5,
                                            nullptr,
                                            &rows.persistent,
                                            &rows.shared,
                                            scan.lidar_end_time,
                                            &rows.tail_shared));

    const auto & recent14 = thm14.filter.wheelImuPrior(ep.t0, 1e-9 * static_cast<double>(latestRaw));
    const double gamma14 = thm14.filter.optimalSplitGamma<3>(
      rows.rows, rows.h, rows.own, rows.shared, recent14, &rows.persistent, scan.lidar_end_time);
    Filter::LinearUpdateStep<3> corr14;
    ASSERT_TRUE(thm14.filter.update_split<3>(rows.rows,
                                             rows.h,
                                             rows.residual,
                                             rows.own + (1.0 + 1.0 / gamma14) * rows.shared,
                                             gamma14 * recent14,
                                             corr14,
                                             nullptr,
                                             &rows.persistent,
                                             &rows.shared,
                                             scan.lidar_end_time));
  }
  EXPECT_GT(maxThm14BaRatio, 1.5);
}
