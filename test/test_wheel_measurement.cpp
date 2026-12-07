// test_wheel_measurement.cpp — the bridge-sample ring, the per-scan speed fit, the slip
// correction and the measurement model of the wheel update (wheel_measurement.hpp), and the
// front end's holder of the wheel samples with its per-scan step (wheel_speed_input.hpp).

#include <Eigen/Geometry>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engulf_release.hpp"
#include "gravity_align_kinematics.hpp"
#include "runaway_watchdog.hpp"
#include "wheel_measurement.hpp"
#include "wheel_speed_input.hpp"

using fast_lio::angularRateAtEnd;
using fast_lio::composeR;
using fast_lio::slipCorrect;
using fast_lio::slipPhi;
using fast_lio::WheelAngularEndpoint;
using fast_lio::WheelAngularSample;
using fast_lio::WheelAngularStatus;
using fast_lio::WheelFit;
using fast_lio::wheelForward;
using fast_lio::WheelMeasurement;
using fast_lio::wheelMeasurement;
using fast_lio::WheelModelParams;
using fast_lio::WheelNoise;
using fast_lio::WheelSampleRing;

namespace
{
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kUnobserved = 1e6;  // the bridge's cov[7] for an axis it does not observe
// A 2025 header stamp: large enough that double seconds resolve only ~240 ns.
constexpr std::int64_t kEpochNs = 1762590000LL * 1000000000LL;

double seconds(std::int64_t stamp_ns)
{
  return static_cast<double>(stamp_ns) / 1e9;  // rclcpp::Time::seconds()
}

std::uint64_t bits(double value)
{
  std::uint64_t out = 0;
  std::memcpy(&out, &value, sizeof(out));
  return out;
}

Eigen::Matrix3d rotation(double angle, const Eigen::Vector3d & axis)
{
  return Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
}

Eigen::Matrix3d expSO3(const Eigen::Vector3d & w)
{
  const double angle = w.norm();
  return angle > 0.0 ? rotation(angle, w) : Eigen::Matrix3d(Eigen::Matrix3d::Identity());
}

struct ModelState
{
  Eigen::Matrix3d R_world_imu = rotation(0.7, Eigen::Vector3d::UnitZ()) * rotation(0.1, Eigen::Vector3d::UnitY());
  Eigen::Matrix3d R_robot_to_imu = rotation(0.05, Eigen::Vector3d::UnitX()) * rotation(-0.02, Eigen::Vector3d::UnitY());
  Eigen::Vector3d velocity_world = Eigen::Vector3d(0.6, -0.4, 0.05);
  Eigen::Vector3d gyro_bias = Eigen::Vector3d(0.01, -0.02, 0.005);
  Eigen::Vector3d omega_raw = Eigen::Vector3d(0.11, -0.22, 0.805);  // raw endpoint rate, bias included
};

WheelAngularEndpoint
endpointAt(const Eigen::Vector3d & raw, const Eigen::Vector3d & variance = Eigen::Vector3d::Zero(), double t = 0.1)
{
  return angularRateAtEnd({{t, raw}}, t, variance);
}

WheelFit singleFit(double v, double var_vx, double var_lat)
{
  WheelFit fit;
  fit.v = v;
  fit.samples = 1;
  fit.sample_max_vx = fit.endpoint_bound_vx = var_vx;
  fit.sample_max_lat = fit.endpoint_bound_lat = var_lat;
  fit.lateral_observed = var_lat < kUnobserved;
  fit.c_l1 = fit.c_l2_sq = 1.0;
  return fit;
}

WheelNoise sampleNoise(double var_vx, double var_lat, double omega_norm, const WheelModelParams & params)
{
  return composeR(singleFit(0.0, var_vx, var_lat), omega_norm, params);
}

std::optional<WheelMeasurement> modelAt(const ModelState & s, const WheelModelParams & params, double v = 0.9)
{
  const WheelFit fit = singleFit(v, 0.002, kUnobserved);
  return wheelMeasurement(
    fit, std::nullopt, s.R_world_imu, s.velocity_world, s.gyro_bias, endpointAt(s.omega_raw), s.R_robot_to_imu, params);
}
}  // namespace

TEST(WheelSampleRing, FitIsExactOnALinearRampAtTheScanEnd)
{
  // 50 Hz samples on v(t) = 0.8 + 0.25 (t - t_end) with uneven variances; the scan ends 5 ms after the last
  // sample. Speeds are written in the ring's own time coordinates, so the samples lie exactly on the line.
  WheelSampleRing ring(128);
  const std::int64_t end_ns = kEpochNs + 60 * 20000000LL + 5000000LL;
  const double t_end = seconds(end_ns);
  for (int k = 0; k <= 60; ++k) {
    const std::int64_t stamp = kEpochNs + k * 20000000LL;
    ASSERT_TRUE(ring.pushSample(stamp, 0.8 + 0.25 * (seconds(stamp) - t_end), true));
    ASSERT_TRUE(ring.attachSigma(stamp, 0.002 + 0.001 * (k % 3), kUnobserved));
  }
  const auto fit = ring.fitAt(t_end, 1.0);
  ASSERT_TRUE(fit.has_value());
  EXPECT_NEAR(fit->v, 0.8, 1e-12);  // the line's value at t_end, not the newest sample's 0.79875
  EXPECT_EQ(fit->samples, 50);      // k = 11 ... 60 lie in [t_end - 1 s, t_end]
  EXPECT_LT(fit->residual_rms, 1e-12);
  EXPECT_EQ(fit->sample_max_vx, 0.002 + 0.001 * 2);
  EXPECT_EQ(fit->sample_max_lat, kUnobserved);
  // numerical-design.txt:L39, the same double-epoch ramp fixture.
  EXPECT_NEAR(fit->endpoint_bound_vx, 0.007297929312071825, 1e-10);
  EXPECT_NEAR(composeR(*fit, 0.0, WheelModelParams{}).var_vx, 0.008922929312071825, 1e-10);

  // numerical-design.txt:L35: an early single time cannot identify the endpoint.
  WheelSampleRing single(4);
  ASSERT_TRUE(single.pushSample(kEpochNs, 0.42, true));
  ASSERT_TRUE(single.attachSigma(kEpochNs, 0.003, 0.004));
  fast_lio::WheelFitStatus status;
  EXPECT_FALSE(single.fitAt(seconds(kEpochNs) + 0.05, 1.0, &status));
  EXPECT_EQ(status, fast_lio::WheelFitStatus::kUnidentifiableEndpoint);
  const auto one = single.fitAt(seconds(kEpochNs), 1.0);
  ASSERT_TRUE(one.has_value());
  EXPECT_EQ(one->v, 0.42);
  EXPECT_EQ(one->samples, 1);
  EXPECT_EQ(one->residual_rms, 0.0);
}

TEST(WheelSampleRing, OnlyTheWindowCountsAndAnEmptyWindowHasNoSpeed)
{
  // Stamps of a few seconds, where double seconds are exact to the nanosecond.
  WheelSampleRing ring(16);
  const auto pair = [&](std::int64_t stamp, double v) {
    ASSERT_TRUE(ring.pushSample(stamp, v, true));
    ASSERT_TRUE(ring.attachSigma(stamp, 0.002, kUnobserved));
  };
  pair(1000000000LL, 5.0);  // 1.000 s: stale
  pair(1499000000LL, 5.0);  // 1.499 s: 1 ms before the window
  pair(1500000000LL, 1.0);  // 1.500 s: the window's first instant, included
  pair(1750000000LL, 1.0);
  pair(2000000000LL, 1.0);  // t_end itself, included
  pair(2001000000LL, 9.0);  // after the scan end
  const auto fit = ring.fitAt(2.0, 0.5);
  ASSERT_TRUE(fit.has_value());
  EXPECT_EQ(fit->samples, 3);
  EXPECT_NEAR(fit->v, 1.0, 1e-15);
  EXPECT_FALSE(ring.fitAt(0.9, 0.5).has_value());  // nothing that old
  EXPECT_FALSE(ring.fitAt(1.2, 0.1).has_value());  // a gap between samples
  EXPECT_FALSE(ring.fitAt(kNaN, 0.5).has_value());
  EXPECT_FALSE(ring.fitAt(2.0, kInf).has_value());
  EXPECT_FALSE(ring.fitAt(2.0, -0.5).has_value());
  EXPECT_FALSE(WheelSampleRing(4).fitAt(2.0, 0.5).has_value());  // no samples at all
}

// A fit names the oldest and newest sample it took. A later fit that reads only the samples stamped after the newest
// one shares none with it; without that mark it reads the whole window as before.
TEST(WheelSampleRing, AFitAfterAnotherFitsNewestSampleSharesNoneOfItsSamples)
{
  // Stamps of a few seconds, where double seconds are exact to the nanosecond: 1.5 s ... 2.0 s on v = 1 + (t - 1.5).
  WheelSampleRing ring(16);
  for (int k = 0; k <= 5; ++k) {
    const std::int64_t stamp = 1500000000LL + k * 100000000LL;
    ASSERT_TRUE(ring.pushSample(stamp, 1.0 + 0.1 * k, true));
    ASSERT_TRUE(ring.attachSigma(stamp, 0.002, kUnobserved));
  }
  const auto edge = ring.fitAt(1.8, 0.35);
  ASSERT_TRUE(edge.has_value());
  EXPECT_EQ(edge->samples, 4);
  EXPECT_EQ(edge->first_stamp_ns, 1500000000LL);
  EXPECT_EQ(edge->last_stamp_ns, 1800000000LL);
  const auto later = ring.fitAt(2.0, 0.55, nullptr, edge->last_stamp_ns);
  ASSERT_TRUE(later.has_value());
  EXPECT_EQ(later->samples, 2);
  EXPECT_EQ(later->first_stamp_ns, 1900000000LL);
  EXPECT_EQ(later->last_stamp_ns, 2000000000LL);
  EXPECT_NEAR(later->v, 1.5, 1e-12);
  const auto unmarked = ring.fitAt(2.0, 0.55);
  ASSERT_TRUE(unmarked.has_value());
  EXPECT_EQ(unmarked->samples, 6);
  fast_lio::WheelFitStatus status;
  EXPECT_FALSE(ring.fitAt(1.8, 0.35, &status, edge->last_stamp_ns).has_value());
  EXPECT_EQ(status, fast_lio::WheelFitStatus::kNoSample);
}

TEST(WheelSampleRing, PairsByExactStampInEitherArrivalOrder)
{
  // The gated speed first, or its variances first: the same entry.
  WheelSampleRing speed_first(8);
  WheelSampleRing sigma_first(8);
  ASSERT_TRUE(speed_first.pushSample(kEpochNs, 0.7, true));
  ASSERT_TRUE(speed_first.attachSigma(kEpochNs, 0.003, 0.004));
  ASSERT_TRUE(sigma_first.attachSigma(kEpochNs, 0.003, 0.004));
  ASSERT_TRUE(sigma_first.pushSample(kEpochNs, 0.7, true));
  ASSERT_EQ(speed_first.size(), 1u);
  ASSERT_EQ(sigma_first.size(), 1u);
  const auto & a = speed_first.entries().front();
  const auto & b = sigma_first.entries().front();
  EXPECT_EQ(a.stamp_ns, b.stamp_ns);
  EXPECT_TRUE(a.has_sample && a.valid && a.has_sigma);
  EXPECT_TRUE(b.has_sample && b.valid && b.has_sigma);
  EXPECT_EQ(a.v, b.v);
  EXPECT_EQ(a.var_vx, b.var_vx);
  EXPECT_EQ(a.var_lat, b.var_lat);

  // The key is the integer stamp: 1 ns apart is another sample, although double seconds cannot tell them
  // apart at this epoch. Out-of-order halves still find their partners.
  WheelSampleRing ring(8);
  ASSERT_TRUE(ring.pushSample(kEpochNs + 2, 3.0, true));
  ASSERT_TRUE(ring.attachSigma(kEpochNs + 1, 0.002, kUnobserved));
  ASSERT_TRUE(ring.pushSample(kEpochNs, 1.0, true));
  ASSERT_TRUE(ring.attachSigma(kEpochNs + 2, 0.002, kUnobserved));
  ASSERT_TRUE(ring.pushSample(kEpochNs + 1, 2.0, true));
  ASSERT_TRUE(ring.attachSigma(kEpochNs, 0.002, kUnobserved));
  ASSERT_EQ(ring.size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(ring.entries()[i].stamp_ns, kEpochNs + static_cast<std::int64_t>(i));  // kept in stamp order
  }
  fast_lio::WheelFitStatus status;
  EXPECT_FALSE(ring.fitAt(seconds(kEpochNs) + 0.01, 0.1, &status));
  EXPECT_EQ(status, fast_lio::WheelFitStatus::kUnidentifiableEndpoint);
  const auto fit = ring.fitAt(seconds(kEpochNs), 0.1);
  ASSERT_TRUE(fit.has_value());
  EXPECT_EQ(fit->samples, 3);
  EXPECT_DOUBLE_EQ(fit->v, 2.0);  // equal times: no slope, the weighted mean
}

TEST(WheelSampleRing, SamplesAtOneDoubleTimeIdentifyOnlyThatEndpoint)
{
  // Stamps 1 ns apart are one double time at this epoch: zero time spread, so no slope. Centred on the
  // weighted mean time instead, the mean's rounding leaves a spread of an ulp, and the speeds' rounding
  // divided by it is an arbitrary slope: these three samples then gave 0.33 m/s, the lone 0.1 one an ulp off.
  WheelSampleRing ring(8);
  const double speeds[] = {0.5, 0.7, 0.9};
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(ring.pushSample(kEpochNs + i, speeds[i], true));
    ASSERT_TRUE(ring.attachSigma(kEpochNs + i, 0.003, kUnobserved));
  }
  EXPECT_FALSE(ring.fitAt(seconds(kEpochNs) + 0.015, 0.1));
  const auto fit = ring.fitAt(seconds(kEpochNs), 0.1);
  ASSERT_TRUE(fit.has_value());
  EXPECT_EQ(fit->samples, 3);
  EXPECT_NEAR(fit->v, 0.7, 1e-15);

  WheelSampleRing single(4);
  ASSERT_TRUE(single.pushSample(kEpochNs, 0.1, true));
  ASSERT_TRUE(single.attachSigma(kEpochNs, 0.003, kUnobserved));
  for (int ms = 1; ms <= 20; ++ms) {
    EXPECT_FALSE(single.fitAt(seconds(kEpochNs) + ms / 1000.0, 0.1)) << ms;
  }
  const auto one = single.fitAt(seconds(kEpochNs), 0.1);
  ASSERT_TRUE(one);
  EXPECT_EQ(bits(one->v), bits(0.1));
}

TEST(WheelSampleRing, UnpairedSamplesStayOutOfTheUpdateAndAreCountedWhenDropped)
{
  WheelSampleRing ring(5);
  ASSERT_TRUE(ring.pushSample(1000000000LL, 7.0, true));            // never gets its variances
  ASSERT_TRUE(ring.attachSigma(1010000000LL, 0.002, kUnobserved));  // never gets its speed
  ASSERT_TRUE(ring.pushSample(1020000000LL, kNaN, true));           // gated invalid: NaN
  ASSERT_TRUE(ring.attachSigma(1020000000LL, 0.002, kUnobserved));
  ASSERT_TRUE(ring.pushSample(1030000000LL, 1.0, false));  // gated invalid by the caller
  ASSERT_TRUE(ring.attachSigma(1030000000LL, 0.002, kUnobserved));
  EXPECT_FALSE(ring.fitAt(1.05, 0.1).has_value());  // nothing usable yet
  EXPECT_EQ(ring.unpairedIn(1.05, 0.1), 1);         // only the valid speed waiting for variances

  ASSERT_TRUE(ring.pushSample(1040000000LL, 1.0, true));
  ASSERT_TRUE(ring.attachSigma(1040000000LL, 0.002, kUnobserved));
  ASSERT_EQ(ring.size(), 5u);  // the unpaired 7.0 is still held, inside the window
  EXPECT_FALSE(ring.fitAt(1.05, 0.1));
  const auto fit = ring.fitAt(1.04, 0.1);
  ASSERT_TRUE(fit.has_value());
  EXPECT_EQ(fit->samples, 1);
  EXPECT_EQ(fit->v, 1.0);  // ... and not in the fit
  EXPECT_EQ(ring.unmatchedSamples(), 0u);
  EXPECT_EQ(ring.unmatchedSigmas(), 0u);

  // Capacity 5: two more samples push out the speed and the variances that never met.
  ASSERT_TRUE(ring.pushSample(1050000000LL, 1.0, true));
  ASSERT_TRUE(ring.pushSample(1060000000LL, 1.0, true));
  EXPECT_EQ(ring.size(), 5u);
  EXPECT_EQ(ring.unmatchedSamples(), 1u);
  EXPECT_EQ(ring.unmatchedSigmas(), 1u);
  EXPECT_EQ(ring.rejected(), 0u);
}

TEST(WheelSampleRing, RefusesDuplicatesAndUnusableVariances)
{
  WheelSampleRing ring(8);
  ASSERT_TRUE(ring.pushSample(kEpochNs, 1.0, true));
  EXPECT_FALSE(ring.pushSample(kEpochNs, 2.0, true));
  ASSERT_TRUE(ring.attachSigma(kEpochNs, 0.002, kUnobserved));
  EXPECT_FALSE(ring.attachSigma(kEpochNs, 0.004, kUnobserved));
  EXPECT_EQ(ring.entries().front().v, 1.0);  // the first half stands
  EXPECT_EQ(ring.entries().front().var_vx, 0.002);
  for (const auto & bad : std::vector<std::pair<double, double>>{
         {0.0, 0.01}, {-0.002, 0.01}, {kNaN, 0.01}, {kInf, 0.01}, {0.002, 0.0}, {0.002, kNaN}, {0.002, kInf}}) {
    EXPECT_FALSE(ring.attachSigma(kEpochNs + 1, bad.first, bad.second)) << bad.first << " " << bad.second;
  }
  EXPECT_EQ(ring.rejected(), 9u);
  EXPECT_EQ(ring.size(), 1u);  // a refused half leaves no entry behind
  EXPECT_THROW(WheelSampleRing(0), std::invalid_argument);
}

TEST(WheelFit, TwoEarlySamplesAmplifyVariance)
{
  // numerical-design.txt:L26-L29. c=(-3,4), U=.0025*(3+4)^2.
  WheelSampleRing ring(8);
  ASSERT_TRUE(ring.pushSample(20000000, 0.775, true));
  ASSERT_TRUE(ring.attachSigma(20000000, 0.0025, kUnobserved));
  ASSERT_TRUE(ring.pushSample(40000000, 0.825, true));
  ASSERT_TRUE(ring.attachSigma(40000000, 0.0025, kUnobserved));
  const auto fit = ring.fitAt(0.1, 0.1);
  ASSERT_TRUE(fit);
  EXPECT_NEAR(fit->v, 0.975, 1e-12);
  EXPECT_LT(fit->residual_rms, 1e-12);
  EXPECT_NEAR(fit->c_l1, 7.0, 1e-12);
  EXPECT_NEAR(fit->c_l2_sq, 25.0, 1e-12);
  EXPECT_EQ(fit->fit_order, 1);
  EXPECT_NEAR(fit->endpoint_bound_vx, 0.1225, 1e-12);
  EXPECT_NEAR(composeR(*fit, 0.0, WheelModelParams{}).var_vx, 0.125625, 1e-12);
}

TEST(WheelFit, CommonAndWhitePartsHaveDifferentGains)
{
  // numerical-design.txt:L26-L29. Explicit covariance oracles, with no runtime rho input.
  const Eigen::Vector2d c(-3.0, 4.0);
  const double rho[] = {0.0, 0.5, 0.58, 1.0};
  const double expected[] = {0.0625, 0.0325, 0.0277, 0.0025};
  for (int i = 0; i < 4; ++i) {
    const Eigen::Matrix2d covariance =
      0.0025 * ((1.0 - rho[i]) * Eigen::Matrix2d::Identity() + rho[i] * Eigen::Matrix2d::Ones());
    EXPECT_NEAR(c.dot(covariance * c), expected[i], 1e-12);
    EXPECT_NEAR(c.dot(covariance * c), 0.0025 * ((1.0 - rho[i]) * 25.0 + rho[i]), 1e-12);
  }
}

TEST(WheelFit, UnknownCorrelationBound)
{
  // numerical-design.txt:L38,L40. All PSD correlations lie below U, and the signed rank-one case attains it.
  WheelSampleRing ring(8);
  ring.pushSample(20000000, 0.7, true);
  ring.attachSigma(20000000, 0.003, kUnobserved);
  ring.pushSample(40000000, 0.74, true);
  ring.attachSigma(40000000, 0.004, kUnobserved);
  const auto fit = ring.fitAt(0.1, 0.1);
  ASSERT_TRUE(fit);
  const Eigen::Vector2d c(-3.0, 4.0);
  const Eigen::Vector2d sigma(std::sqrt(0.003), std::sqrt(0.004));
  for (double rho : {-1.0, -0.58, 0.0, 0.5, 1.0}) {
    Eigen::Matrix2d covariance;
    covariance << 0.003, rho * sigma.prod(), rho * sigma.prod(), 0.004;
    EXPECT_LE(c.dot(covariance * c), fit->endpoint_bound_vx + 1e-12);
  }
  const Eigen::Vector2d signed_sigma(-sigma(0), sigma(1));
  EXPECT_NEAR(c.dot(signed_sigma * signed_sigma.transpose() * c), fit->endpoint_bound_vx, 1e-12);
  EXPECT_NEAR(composeR(*fit, 0.0, WheelModelParams{}).var_vx, 0.17576343876330622, 1e-12);
}

TEST(WheelFit, LateralCovarianceAndMarkerAreSeparate)
{
  // numerical-design.txt:L34 and D3.2's input-marker contract.
  const auto fitWith = [](double first_lat, double second_lat) {
    WheelSampleRing ring(8);
    ring.pushSample(20000000, 0.8, true);
    ring.attachSigma(20000000, 0.0025, first_lat);
    ring.pushSample(40000000, 0.8, true);
    ring.attachSigma(40000000, 0.0025, second_lat);
    return ring.fitAt(0.1, 0.1);
  };
  const auto observed = fitWith(0.046 * 0.046, 0.046 * 0.046);
  ASSERT_TRUE(observed);
  EXPECT_TRUE(observed->lateral_observed);
  EXPECT_NEAR(composeR(*observed, 0.0, WheelModelParams{}).var_vy, 0.103684, 1e-12);
  const auto large = fitWith(999999.0, 999999.0);
  ASSERT_TRUE(large);
  EXPECT_TRUE(large->lateral_observed);
  EXPECT_GT(composeR(*large, 0.0, WheelModelParams{}).var_vy, kUnobserved);
  for (const auto & pair : {std::pair<double, double>{kUnobserved, 0.002}, {0.002, kUnobserved}}) {
    const auto marker = fitWith(pair.first, pair.second);
    ASSERT_TRUE(marker);
    EXPECT_FALSE(marker->lateral_observed);
    EXPECT_FALSE(composeR(*marker, 0.0, WheelModelParams{}).lateral);
  }
}

TEST(WheelFit, LateralWeightsAreIndependentOfForwardWeights)
{
  // D3.1-D3.2 hand oracle. cy=(-19/18,1/9,35/18), U_y=.001*(29/9)^2.
  WheelSampleRing ring(8);
  const double lateral[] = {0.001, 0.004, 0.001};
  for (int i = 0; i < 3; ++i) {
    const std::int64_t stamp = (i + 1) * 20000000;
    ring.pushSample(stamp, 0.8, true);
    ring.attachSigma(stamp, 0.0025, lateral[i]);
  }
  const auto fit = ring.fitAt(0.1, 0.1);
  ASSERT_TRUE(fit);
  EXPECT_NEAR(fit->endpoint_bound_lat, 0.001 * 841.0 / 81.0, 1e-12);
}

TEST(WheelFit, RankOneEndpointIsNotExtrapolation)
{
  // numerical-design.txt:L35-L36. One double time identifies a constant only at that time.
  for (int count : {1, 3}) {
    WheelSampleRing ring(8);
    for (int i = 0; i < count; ++i) {
      ring.pushSample(kEpochNs + i, 0.7, true);
      ring.attachSigma(kEpochNs + i, 0.003, kUnobserved);
    }
    fast_lio::WheelFitStatus status;
    EXPECT_FALSE(ring.fitAt(seconds(kEpochNs) + 0.06, 0.1, &status));
    EXPECT_EQ(status, fast_lio::WheelFitStatus::kUnidentifiableEndpoint);
    const auto fit = ring.fitAt(seconds(kEpochNs), 0.1, &status);
    ASSERT_TRUE(fit);
    EXPECT_EQ(status, fast_lio::WheelFitStatus::kValid);
    EXPECT_EQ(fit->fit_order, 0);
    EXPECT_NEAR(fit->c_l1, 1.0, 1e-12);
    EXPECT_NEAR(fit->c_l2_sq, 1.0 / count, 1e-12);
    EXPECT_DOUBLE_EQ(composeR(*fit, 0.0, WheelModelParams{}).var_vx, 0.075 * 0.075);
  }
}

TEST(WheelFit, FullWindowKeepsTheApprovedFloorCombination)
{
  // numerical-design.txt:L37. The ordinary five-sample endpoint still has negative coefficients.
  WheelSampleRing ring(8);
  for (int i = 1; i <= 5; ++i) {
    ring.pushSample(i * 20000000, 0.8, true);
    ring.attachSigma(i * 20000000, 0.0025, 0.046 * 0.046);
  }
  const auto fit = ring.fitAt(0.1, 0.1);
  ASSERT_TRUE(fit);
  EXPECT_NEAR(fit->c_l1, 1.4, 1e-12);
  EXPECT_NEAR(composeR(*fit, 0.0, WheelModelParams{}).var_vx, 0.008025, 1e-12);
}

TEST(WheelFit, NormalizedWeightsAvoidReciprocalOverflow)
{
  // D3.3: scaling every variance must leave the line and endpoint coefficients unchanged.
  WheelSampleRing ring(8);
  ring.pushSample(20000000, 0.775, true);
  ring.attachSigma(20000000, 1e-320, 1e-320);
  ring.pushSample(40000000, 0.825, true);
  ring.attachSigma(40000000, 1e-320, 1e-320);
  const auto fit = ring.fitAt(0.1, 0.1);
  ASSERT_TRUE(fit);
  EXPECT_NEAR(fit->v, 0.975, 1e-12);
  EXPECT_NEAR(fit->c_l1, 7.0, 1e-12);
  EXPECT_TRUE(std::isfinite(fit->endpoint_bound_vx));
}

TEST(AngularEndpoint, AcceleratingYawHasNoArtificialInnovation)
{
  // numerical-design.txt:L41,L45,L49. Twenty raw samples, with a sample exactly at t_end.
  const double alpha[] = {2.0, 5.0, 10.0};
  const double old_lateral[] = {-0.030761, -0.0769025, -0.153805};
  WheelModelParams params;
  params.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  const auto fit = singleFit(0.8, 0.0025, 0.046 * 0.046);
  for (int k = 0; k < 3; ++k) {
    std::vector<WheelAngularSample> samples;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (int i = 1; i <= 20; ++i) {
      const double t = i / 200.0;
      samples.push_back({t, Eigen::Vector3d(0.0, 0.0, alpha[k] * t)});
      mean += samples.back().raw / 20.0;
    }
    const auto endpoint = angularRateAtEnd(samples, 0.1, Eigen::Vector3d::Constant(1e-4));
    ASSERT_EQ(endpoint.status, WheelAngularStatus::kValid);
    EXPECT_EQ(endpoint.weights, Eigen::Vector2d(0.0, 1.0));
    const Eigen::Vector3d truth(0.0, 0.0, alpha[k] * 0.1);
    const Eigen::Vector3d velocity = Eigen::Vector3d(0.8, 0.0, 0.0) + truth.cross(params.lever_arm);
    const auto m = wheelMeasurement(fit,
                                    std::nullopt,
                                    Eigen::Matrix3d::Identity(),
                                    velocity,
                                    Eigen::Vector3d::Zero(),
                                    endpoint,
                                    Eigen::Matrix3d::Identity(),
                                    params);
    ASSERT_TRUE(m);
    EXPECT_LT((m->z - m->h).norm(), 1e-12);
    const auto old = wheelMeasurement(fit,
                                      std::nullopt,
                                      Eigen::Matrix3d::Identity(),
                                      velocity,
                                      Eigen::Vector3d::Zero(),
                                      endpointAt(mean),
                                      Eigen::Matrix3d::Identity(),
                                      params);
    ASSERT_TRUE(old);
    EXPECT_NEAR((old->z - old->h)(1), old_lateral[k], 1e-12);
  }
}

TEST(AngularEndpoint, MissingTailPropagatesTrendAndCovariance)
{
  // numerical-design.txt:L42-L44,L46-L48,L50-L52, including the shared-sample extrapolation cross term.
  const double tail[] = {0.0975, 0.095, 0.04};
  const double first_weight[] = {-0.5, -1.0, -12.0};
  const double factor[] = {2.5, 5.0, 313.0};
  WheelModelParams params;
  params.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  for (double alpha : {2.0, 5.0, 10.0}) {
    for (int k = 0; k < 3; ++k) {
      const double t0 = tail[k] - 0.005;
      const auto endpoint = angularRateAtEnd(
        {{t0, Eigen::Vector3d(0.0, 0.0, alpha * t0)}, {tail[k], Eigen::Vector3d(0.0, 0.0, alpha * tail[k])}},
        0.1,
        Eigen::Vector3d::Constant(1e-4));
      ASSERT_EQ(endpoint.status, WheelAngularStatus::kValid);
      EXPECT_NEAR(endpoint.weights(0), first_weight[k], 1e-12);
      EXPECT_NEAR(endpoint.weights(1), 1.0 - first_weight[k], 1e-12);
      EXPECT_LT((endpoint.covariance - factor[k] * 1e-4 * Eigen::Matrix3d::Identity()).norm(), 1e-12);
      const Eigen::Vector3d velocity =
        Eigen::Vector3d(0.8, 0.0, 0.0) + Eigen::Vector3d(0.0, 0.0, alpha * 0.1).cross(params.lever_arm);
      const auto m = wheelMeasurement(singleFit(0.8, 0.0025, 0.046 * 0.046),
                                      std::nullopt,
                                      Eigen::Matrix3d::Identity(),
                                      velocity,
                                      Eigen::Vector3d::Zero(),
                                      endpoint,
                                      Eigen::Matrix3d::Identity(),
                                      params);
      ASSERT_TRUE(m);
      EXPECT_LT((m->z - m->h).norm(), 1e-12);
    }
  }
}

TEST(AngularEndpoint, EmptySingleAndCoincidentTimes)
{
  // D2.1 rank/input contract. Exact endpoint uses the raw sample, including with duplicate timestamps.
  const Eigen::Vector3d covariance(1e-4, 2e-4, 3e-4);
  const Eigen::Vector3d raw(0.01, -0.02, 0.2);
  EXPECT_EQ(angularRateAtEnd({}, 0.1, covariance).status, WheelAngularStatus::kNoImu);
  const auto single = angularRateAtEnd({{0.1, raw}}, 0.1, covariance);
  ASSERT_EQ(single.status, WheelAngularStatus::kValid);
  EXPECT_EQ(single.raw, raw);
  EXPECT_EQ(single.covariance, Eigen::Matrix3d(covariance.asDiagonal()));
  const auto exact_duplicate = angularRateAtEnd({{0.1, Eigen::Vector3d::Zero()}, {0.1, raw}}, 0.1, covariance);
  ASSERT_EQ(exact_duplicate.status, WheelAngularStatus::kValid);
  EXPECT_EQ(exact_duplicate.raw, raw);
  EXPECT_EQ(exact_duplicate.covariance, single.covariance);
  EXPECT_EQ(angularRateAtEnd({{0.04, raw}}, 0.1, covariance).status, WheelAngularStatus::kEndpointUnavailable);
  EXPECT_EQ(angularRateAtEnd({{0.04, raw}, {0.04, raw}}, 0.1, covariance).status,
            WheelAngularStatus::kEndpointUnavailable);
  EXPECT_EQ(angularRateAtEnd({{0.12, raw}}, 0.1, covariance).status, WheelAngularStatus::kEndpointUnavailable);
  const auto duplicate = angularRateAtEnd(
    {{0.02, Eigen::Vector3d(0.0, 0.0, 0.04)}, {0.04, Eigen::Vector3d::Zero()}, {0.04, Eigen::Vector3d(0.0, 0.0, 0.08)}},
    0.1,
    covariance);
  ASSERT_EQ(duplicate.status, WheelAngularStatus::kValid);
  EXPECT_NEAR(duplicate.raw(2), 0.2, 1e-12);
  EXPECT_NEAR(duplicate.weights(0), -3.0, 1e-12);
  const auto bracket = angularRateAtEnd({{0.02, Eigen::Vector3d(0.0, 0.0, 0.04)},
                                         {0.08, Eigen::Vector3d(0.0, 0.0, 0.16)},
                                         {0.12, Eigen::Vector3d(0.0, 0.0, 0.24)},
                                         {0.14, Eigen::Vector3d(0.0, 0.0, 0.28)}},
                                        0.1,
                                        covariance);
  ASSERT_EQ(bracket.status, WheelAngularStatus::kValid);
  EXPECT_NEAR(bracket.raw(2), 0.2, 1e-12);
  EXPECT_DOUBLE_EQ(bracket.t0, 0.08);
  EXPECT_DOUBLE_EQ(bracket.t1, 0.12);
  EXPECT_LT((bracket.covariance - 0.5 * Eigen::Matrix3d(covariance.asDiagonal())).norm(), 1e-12);
}

TEST(AngularEndpoint, InvalidInputsAreRefusedWithTheirReason)
{
  const Eigen::Vector3d raw = Eigen::Vector3d::Ones();
  const Eigen::Vector3d covariance = Eigen::Vector3d::Constant(1e-4);
  EXPECT_EQ(angularRateAtEnd({{0.04, raw}, {0.03, raw}}, 0.1, covariance).status, WheelAngularStatus::kInvalidTime);
  EXPECT_EQ(angularRateAtEnd({{kNaN, raw}}, 0.1, covariance).status, WheelAngularStatus::kInvalidTime);
  EXPECT_EQ(angularRateAtEnd({{0.1, raw}}, kInf, covariance).status, WheelAngularStatus::kInvalidTime);
  EXPECT_EQ(angularRateAtEnd({{0.1, Eigen::Vector3d(kNaN, 0.0, 0.0)}}, 0.1, covariance).status,
            WheelAngularStatus::kInvalidRate);
  EXPECT_EQ(angularRateAtEnd({{0.1, raw}}, 0.1, Eigen::Vector3d(-1.0, 0.0, 0.0)).status,
            WheelAngularStatus::kInvalidCovariance);
  EXPECT_EQ(angularRateAtEnd({{0.1, raw}}, 0.1, Eigen::Vector3d(kInf, 0.0, 0.0)).status,
            WheelAngularStatus::kInvalidCovariance);
  EXPECT_EQ(angularRateAtEnd({{0.02, 1e308 * raw}, {0.04, -1e308 * raw}}, 0.1, covariance).status,
            WheelAngularStatus::kNonFiniteEndpoint);
}

namespace
{
// The fields of an IMU message the endpoint reads.
struct ImuReading
{
  struct
  {
    struct
    {
      std::int32_t sec = 0;
      std::uint32_t nanosec = 0;
    } stamp;
  } header;
  struct
  {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
  } angular_velocity;
  std::array<double, 9> angular_velocity_covariance{};
};
}  // namespace

// The endpoint names the samples it reads. Past a mark, the stamp of the newest sample another measurement took, an
// endpoint that would read a sample at or before the mark is unavailable; one that reads only later samples is the
// endpoint it is without a mark.
TEST(AngularEndpoint, AnEndpointPastAMarkReadsNoSampleAtOrBeforeIt)
{
  std::vector<ImuReading> readings(20);
  std::vector<const ImuReading *> imu;
  for (int i = 1; i <= 20; ++i) {
    ImuReading & reading = readings[static_cast<std::size_t>(i - 1)];
    reading.header.stamp.nanosec = static_cast<std::uint32_t>(i * 5000000);
    reading.angular_velocity.z = 2.0 * (i / 200.0);
    imu.push_back(&reading);
  }
  const Eigen::Vector3d variance = Eigen::Vector3d::Constant(1e-4);
  // At a sample: that sample alone.
  const WheelAngularEndpoint at = fast_lio::angularEndpointFromImu(imu, 0.1, variance);
  ASSERT_EQ(at.status, WheelAngularStatus::kValid);
  EXPECT_EQ(at.first_stamp_ns, 100000000);
  EXPECT_EQ(at.last_stamp_ns, 100000000);
  const WheelAngularEndpoint before_mark = fast_lio::angularEndpointFromImu(imu, 0.1, variance, 99999999);
  ASSERT_EQ(before_mark.status, WheelAngularStatus::kValid);
  EXPECT_TRUE(before_mark.raw == at.raw);
  EXPECT_EQ(fast_lio::angularEndpointFromImu(imu, 0.1, variance, 100000000).status,
            WheelAngularStatus::kEndpointUnavailable);
  // Past the last sample: the trend of the last two.
  const WheelAngularEndpoint past = fast_lio::angularEndpointFromImu(imu, 0.1025, variance);
  ASSERT_EQ(past.status, WheelAngularStatus::kValid);
  EXPECT_EQ(past.first_stamp_ns, 95000000);
  EXPECT_EQ(past.last_stamp_ns, 100000000);
  EXPECT_EQ(fast_lio::angularEndpointFromImu(imu, 0.1025, variance, 94999999).status, WheelAngularStatus::kValid);
  EXPECT_EQ(fast_lio::angularEndpointFromImu(imu, 0.1025, variance, 95000000).status,
            WheelAngularStatus::kEndpointUnavailable);
}

TEST(WheelNoise, GyroCovarianceUsesParameterAndNotBiasP)
{
  // numerical-design.txt:L41. These coefficients are A_r A_r^T for the frozen lever.
  WheelModelParams params;
  params.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  const auto measure = [&](double qg, const Eigen::Matrix3d & rotation_robot) {
    return wheelMeasurement(singleFit(0.8, 0.0025, 0.046 * 0.046),
                            std::nullopt,
                            Eigen::Matrix3d::Identity(),
                            Eigen::Vector3d::Zero(),
                            Eigen::Vector3d::Zero(),
                            endpointAt(Eigen::Vector3d(0.0, 0.0, 0.2), Eigen::Vector3d::Constant(qg)),
                            rotation_robot,
                            params);
  };
  const auto m = measure(1e-4, Eigen::Matrix3d::Identity());
  const auto scaled = measure(4e-4, Eigen::Matrix3d::Identity());
  ASSERT_TRUE(m && scaled);
  Eigen::Matrix3d oracle;
  oracle << 0.07800849, 0.0, -0.09043734, 0.0, 0.18285493, 0.0, -0.09043734, 0.0, 0.10484644;
  EXPECT_LT((m->noise.gyro - 1e-4 * oracle).norm(), 1e-12);
  EXPECT_LT((scaled->noise.gyro - 4.0 * m->noise.gyro).norm(), 1e-12);
  const auto R_before = m->noise.R;
  Eigen::Matrix<double, 23, 23> prior = Eigen::Matrix<double, 23, 23>::Identity();
  const auto first_nis = m->nis(prior);
  prior.block<3, 3>(15, 15) *= 100.0;
  const auto second_nis = m->nis(prior);
  ASSERT_TRUE(first_nis && second_nis);
  EXPECT_NE(*first_nis, *second_nis);
  EXPECT_EQ(m->noise.R, R_before);  // P_bg participates only in S, never in native R.
  EXPECT_EQ((m->H.block<3, 3>(0, 15)), -fast_lio::wheel_detail::skew(params.lever_arm));
  const Eigen::Matrix3d R = rotation(0.3, Eigen::Vector3d(1.0, 2.0, 3.0));
  const auto rotated = measure(1e-4, R);
  ASSERT_TRUE(rotated);
  EXPECT_LT((rotated->noise.gyro - R.transpose() * m->noise.gyro * R).norm(), 1e-12);
  params.lever_arm = Eigen::Vector3d(-0.2, 0.1, 0.4);
  const auto moved = measure(1e-4, R);
  ASSERT_TRUE(moved);
  const Eigen::Matrix3d A = R.transpose() * fast_lio::wheel_detail::skew(params.lever_arm);
  EXPECT_LT((moved->noise.gyro - 1e-4 * A * A.transpose()).norm(), 1e-12);
}

TEST(WheelNoise, RawSensorApertureAndDeclaredCorrelatedAxesSurviveTransportDrops)
{
  std::array<ImuReading, 2> samples;
  samples[1].header.stamp.nanosec = 50000000;
  const std::vector<const ImuReading *> view{&samples[0], &samples[1]};
  const Eigen::Vector3d psd(0.2, 0.3, 0.4);
  const Eigen::Vector3d fallback = fast_lio::nominalImuSampleVariance(psd);
  EXPECT_TRUE(fallback.isApprox(200 * psd));
  EXPECT_TRUE(fast_lio::nominalImuSampleVariance(psd, 2.0).isApprox(800 * psd));
  samples[0].angular_velocity_covariance[0] = -1;
  samples[1].angular_velocity_covariance = {2, 1, 0, 1, 3, 0, 0, 0, 4};
  Eigen::Matrix3d stated;
  stated << 2, 1, 0, 1, 3, 0, 0, 0, 4;
  // Extrapolation half a sample beyond the end uses weights -1/2 and 3/2.
  const auto end = fast_lio::angularEndpointFromImu(view, 0.075, fallback);
  ASSERT_EQ(end.status, WheelAngularStatus::kValid);
  const Eigen::Matrix3d expected = 0.25 * Eigen::Matrix3d(fallback.asDiagonal()) + 2.25 * stated;
  EXPECT_TRUE(end.covariance.isApprox(expected, 1e-14));
}

TEST(WheelNoise, ImplicitSlipSeparatesTheSignedNineStructureColumnsAndWhiteSources)
{
  const ModelState st;
  WheelModelParams params;
  params.variances_from_topic = false;
  params.sigma_lever = 0.04;
  params.sigma_mount = 0.02;
  params.edge_sigma = 0.05;
  params.sigma_vx_floor = 0.08;
  params.sigma_vy = 0.09;
  params.sigma_vz = 0.1;
  params.lever_arm << 0.2, 0, 0.1;
  params.slip_k = 0.4;
  params.forward_imu = st.R_robot_to_imu.col(0);
  const double phi = -0.625, d = 1 + params.slip_k * phi;  // d=0.75 on the downhill fixture
  const auto fit = singleFit(1.2, 0.02, 0.03);
  const auto end = endpointAt(st.omega_raw, Eigen::Vector3d::Constant(0.04));
  const auto measured =
    wheelMeasurement(fit, phi, st.R_world_imu, st.velocity_world, st.gyro_bias, end, st.R_robot_to_imu, params);
  ASSERT_TRUE(measured);
  const auto rows = fast_lio::wheelSplitRows(*measured, fit, params, phi, 0.3);
  ASSERT_EQ(rows.rows, 3);
  Eigen::Matrix<double, 3, 9> expected;
  const auto scale = Eigen::Vector3d(d, 1, 1).asDiagonal().toDenseMatrix();
  const Eigen::Vector3d rate = st.omega_raw - st.gyro_bias, forward = st.R_robot_to_imu.col(0) * measured->h.x();
  for (int j = 0; j < 3; ++j) {
    expected.col(j) =
      scale * st.R_robot_to_imu.transpose() * (params.sigma_lever * rate.cross(Eigen::Vector3d::Unit(j)));
    expected.col(j + 3) =
      scale * st.R_robot_to_imu.transpose() * (-params.sigma_mount * forward.cross(Eigen::Vector3d::Unit(j)));
  }
  expected.rightCols<3>() = Eigen::Vector3d(d * std::sqrt(0.08 * 0.08 - 0.05 * 0.05),
                                            std::sqrt(0.09 * 0.09 - 0.05 * 0.05),
                                            std::sqrt(0.1 * 0.1 - 0.05 * 0.05))
                              .asDiagonal();
  EXPECT_TRUE(rows.persistent.isApprox(expected, 1e-12));
  EXPECT_NEAR(rows.residual.x(), fit.v - d * measured->h.x(), 1e-14);
  auto expected_h = (scale * measured->H).eval();
  expected_h.block<1, 3>(0, 18) -=
    params.slip_k * measured->h.x() / fast_lio::kSlipGravity * params.forward_imu.transpose();
  EXPECT_TRUE(rows.h.isApprox(expected_h));
  EXPECT_GE(rows.own(0, 0), d * d * params.edge_sigma * params.edge_sigma - 1e-14);
  Eigen::Matrix3d imu = scale * measured->noise.gyro * scale;
  imu(0, 0) += 0.3 * params.slip_k * params.slip_k *
               (std::pow(measured->h.x(), 2) + measured->noise.gyro(0, 0) + measured->structure.row(0).squaredNorm());
  EXPECT_TRUE(rows.shared.isApprox(imu));
}

TEST(WheelNoise, DenseCovarianceWhiteningIsEquivalent)
{
  // numerical-design.txt:L53, with qg=1e-4 and extrapolation weights (-1,2).
  WheelModelParams params;
  params.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  params.sigma_vz = 0.2;
  const auto endpoint =
    angularRateAtEnd({{0.09, Eigen::Vector3d(0.0, 0.0, 0.18)}, {0.095, Eigen::Vector3d(0.0, 0.0, 0.19)}},
                     0.1,
                     Eigen::Vector3d::Constant(1e-4));
  auto m = wheelMeasurement(singleFit(0.8, 0.0025, 0.046 * 0.046),
                            std::nullopt,
                            Eigen::Matrix3d::Identity(),
                            Eigen::Vector3d(0.6, -0.4, 0.05),
                            Eigen::Vector3d::Zero(),
                            endpoint,
                            Eigen::Matrix3d::Identity(),
                            params);
  ASSERT_TRUE(m);
  Eigen::Matrix3d oracle;
  oracle << 0.005664004245, 0.0, -4.521867e-05, 0.0, 0.002207427465, 0.0, -4.521867e-05, 0.0, 0.04005242322000001;
  EXPECT_LT((m->noise.R - oracle).norm(), 1e-12);
  for (bool lateral : {true, false}) {
    m->noise.lateral = lateral;
    Eigen::Matrix<double, Eigen::Dynamic, 23> H, H_native;
    Eigen::VectorXd residual, residual_native, variance;
    Eigen::MatrixXd R_native;
    m->nativeRows(H_native, residual_native, R_native);
    ASSERT_TRUE(m->pack(H, residual, variance));
    EXPECT_EQ(H.rows(), lateral ? 3 : 2);
    EXPECT_EQ(variance, Eigen::VectorXd::Ones(H.rows()));
    const Eigen::MatrixXd information = H_native.transpose() * R_native.ldlt().solve(H_native);
    const Eigen::VectorXd vector = H_native.transpose() * R_native.ldlt().solve(residual_native);
    EXPECT_LE((H.transpose() * H - information).norm(), 1e-10 * std::max(1.0, information.norm()));
    EXPECT_LE((H.transpose() * residual - vector).norm(), 1e-10 * std::max(1.0, vector.norm()));
  }
}

TEST(SlipCorrection, ZeroCoefficientReturnsTheSpeedBitForBit)
{
  for (double v : {0.7351, -0.0, 5e-324, 1e300, std::nextafter(1.0, 2.0), -2.5}) {
    for (const std::optional<double> phi : {std::optional<double>(), std::optional<double>(0.37)}) {
      const auto corrected = slipCorrect(v, phi, 0.0);
      ASSERT_TRUE(corrected.has_value());
      EXPECT_EQ(bits(*corrected), bits(v)) << v;
    }
  }
  // Through the whole model: k = 0 and scale 1 put the fitted speed into z untouched, with no phi at all.
  const ModelState state;
  const auto m = modelAt(state, WheelModelParams{}, 0.7351);
  ASSERT_TRUE(m.has_value());
  EXPECT_EQ(bits(m->z(0)), bits(0.7351));
}

TEST(SlipCorrection, DividesByOnePlusKPhiAndNeedsPhiOtherwise)
{
  const auto corrected = slipCorrect(1.0, 0.1, 0.13);
  ASSERT_TRUE(corrected.has_value());
  EXPECT_DOUBLE_EQ(*corrected, 1.0 / 1.013);
  EXPECT_FALSE(slipCorrect(1.0, std::nullopt, 0.13).has_value());  // no IMU window: skip, do not guess
  EXPECT_FALSE(slipCorrect(1.0, -1.0, 1.0).has_value());           // 1 + k phi = 0
  EXPECT_FALSE(slipCorrect(1.0, -2.0, 1.0).has_value());           // negative
  EXPECT_FALSE(slipCorrect(1.0, kInf, 0.13).has_value());
  EXPECT_FALSE(slipCorrect(1.0, 0.1, kNaN).has_value());

  WheelModelParams params;
  params.speed_scale = 0.973;
  params.slip_k = 0.13;
  const ModelState s;
  const WheelFit fit = singleFit(1.0, 0.002, kUnobserved);
  const auto m = wheelMeasurement(
    fit, 0.2, s.R_world_imu, s.velocity_world, s.gyro_bias, endpointAt(s.omega_raw), s.R_robot_to_imu, params);
  ASSERT_TRUE(m.has_value());
  EXPECT_DOUBLE_EQ(m->z(0), 0.973 / (1.0 + 0.13 * 0.2));  // the scale first, then the slip
  EXPECT_EQ(m->z(1), 0.0);
  EXPECT_EQ(m->z(2), 0.0);
  EXPECT_FALSE(wheelMeasurement(fit,
                                std::nullopt,
                                s.R_world_imu,
                                s.velocity_world,
                                s.gyro_bias,
                                endpointAt(s.omega_raw),
                                s.R_robot_to_imu,
                                params)
                 .has_value());
}

TEST(SlipPhi, WindowMeanOfTheRawForwardSpecificForceInGMinusTheIntercept)
{
  // 100 Hz from t = 10 s to 12 s, a_x = 9.81 (0.05 + 0.001 i): over [11 s, 12 s] (i = 100 ... 200) the mean is
  // 0.2 g. Times are built from integers so both window edges fall exactly on samples.
  std::vector<std::pair<double, double>> samples;
  for (int i = 0; i <= 200; ++i) {
    samples.emplace_back((1000 + i) / 100.0, fast_lio::kSlipGravity * (0.05 + 0.001 * i));
  }
  samples[50].second = kNaN;  // outside the window: ignored
  const auto phi = slipPhi(samples, 12.0, 1.0, 0.03);
  ASSERT_TRUE(phi.has_value());
  EXPECT_NEAR(*phi, 0.2 - 0.03, 1e-12);
  const auto level = slipPhi(samples, 12.0, 1.0, 0.0);
  ASSERT_TRUE(level.has_value());
  EXPECT_NEAR(*phi - *level, -0.03, 1e-15);

  samples[150].second = kNaN;  // inside: the window has no defined mean
  EXPECT_FALSE(slipPhi(samples, 12.0, 1.0, 0.03).has_value());
  EXPECT_FALSE(slipPhi(samples, 5.0, 1.0, 0.03).has_value());  // no IMU sample in the window
  EXPECT_FALSE(slipPhi(std::vector<std::pair<double, double>>{}, 12.0, 1.0, 0.0).has_value());
  EXPECT_FALSE(slipPhi(samples, kNaN, 1.0, 0.0).has_value());
  EXPECT_FALSE(slipPhi(samples, 12.0, -1.0, 0.0).has_value());
  EXPECT_FALSE(slipPhi(samples, 12.0, 1.0, kNaN).has_value());

  // The forward component in the wheel frame of an IMU-frame specific force.
  const Eigen::Matrix3d R_robot_to_imu =
    rotation(0.3, Eigen::Vector3d::UnitZ()) * rotation(-0.1, Eigen::Vector3d::UnitY());
  const Eigen::Vector3d a_robot(1.2, -0.4, 9.7);
  EXPECT_NEAR(wheelForward(R_robot_to_imu, R_robot_to_imu * a_robot), 1.2, 1e-14);
}

// Past a mark the regressor reads only the samples after it: another measurement used those at or before it.
TEST(SlipPhi, PastAMarkOnlyTheLaterSamplesCount)
{
  // The samples of the test above: after 11.5 s the window holds i = 151 ... 200, whose mean is 0.05 + 0.001 * 175.5.
  std::vector<std::pair<double, double>> samples;
  fast_lio::WheelSpeedInput input;
  for (int i = 0; i <= 200; ++i) {
    samples.emplace_back((1000 + i) / 100.0, fast_lio::kSlipGravity * (0.05 + 0.001 * i));
    input.recordImu(samples.back().first, samples.back().second);
  }
  const auto later = slipPhi(samples, 12.0, 1.0, 0.0, 11.5);
  ASSERT_TRUE(later.has_value());
  EXPECT_NEAR(*later, 0.05 + 0.001 * 175.5, 1e-12);
  EXPECT_FALSE(slipPhi(samples, 12.0, 1.0, 0.0, 12.0).has_value());  // the mark is the window's newest sample

  // The input's mark is an IMU stamp, read as rclcpp::Time::seconds() reads it.
  const auto marked = input.slipFractionAt(12.0, 1.0, 0.0, std::int64_t{11500000000});
  ASSERT_TRUE(marked.has_value());
  EXPECT_EQ(*marked, *later);
  const auto unmarked = input.slipFractionAt(12.0, 1.0, 0.0);
  ASSERT_TRUE(unmarked.has_value());
  EXPECT_NEAR(*unmarked, 0.2, 1e-12);
}

TEST(WheelMeasurementModel, LeverArmSignMatchesLegEdgeVelocity)
{
  // gravity_align_kinematics: the IMU point moves at R (vx, 0, 0) + omega x r. A state moving exactly so must
  // predict the legs' measured speed (vx, 0, 0) with zero residual.
  ModelState s;
  WheelModelParams params;
  params.lever_arm = Eigen::Vector3d(-0.25, 0.05, 0.12);
  const double vx = 0.9;
  const Eigen::Vector3d omega = s.omega_raw - s.gyro_bias;
  const Eigen::Vector3d v_imu = fast_lio::legEdgeVelocity(vx, s.R_robot_to_imu, omega, params.lever_arm);
  s.velocity_world = s.R_world_imu * v_imu;
  const auto m = modelAt(s, params, vx);
  ASSERT_TRUE(m.has_value());
  EXPECT_LT((m->h - Eigen::Vector3d(vx, 0.0, 0.0)).norm(), 1e-14);
  EXPECT_LT((m->z - m->h).norm(), 1e-14);
  // The lever term is not negligible here, so the opposite sign could not pass.
  EXPECT_GT((s.R_robot_to_imu.transpose() * omega.cross(params.lever_arm)).norm(), 0.1);
}

TEST(WheelMeasurementModel, JacobianMatchesCentralDifferences)
{
  // Rotation perturbed on the right (MTK SO3 boxplus), velocity and gyro bias additively; every other column
  // of the 23-dimensional error state is zero. Central differences with step 1e-6: truncation O(1e-12),
  // rounding O(1e-10).
  const ModelState base;
  WheelModelParams params;
  params.lever_arm = Eigen::Vector3d(-0.25, 0.05, 0.12);
  const auto m = modelAt(base, params);
  ASSERT_TRUE(m.has_value());
  const double step = 1e-6;
  const auto column = [&](int index) {
    ModelState plus = base;
    ModelState minus = base;
    Eigen::Vector3d delta = Eigen::Vector3d::Zero();
    delta(index % 3) = step;
    if (index < fast_lio::kWheelVelIndex) {
      plus.R_world_imu = base.R_world_imu * expSO3(delta);
      minus.R_world_imu = base.R_world_imu * expSO3(-delta);
    } else if (index < fast_lio::kWheelGyroBiasIndex) {
      plus.velocity_world += delta;
      minus.velocity_world -= delta;
    } else {
      plus.gyro_bias += delta;
      minus.gyro_bias -= delta;
    }
    return Eigen::Vector3d((modelAt(plus, params)->h - modelAt(minus, params)->h) / (2.0 * step));
  };
  for (int block : {fast_lio::kWheelRotIndex, fast_lio::kWheelVelIndex, fast_lio::kWheelGyroBiasIndex}) {
    for (int k = 0; k < 3; ++k) {
      EXPECT_LT((m->H.col(block + k) - column(block + k)).norm(), 1e-8) << "column " << block + k;
    }
  }
  Eigen::Matrix<double, 3, fast_lio::kWheelStateDim> others = m->H;
  others.middleCols<3>(fast_lio::kWheelRotIndex).setZero();
  others.middleCols<3>(fast_lio::kWheelVelIndex).setZero();
  others.middleCols<3>(fast_lio::kWheelGyroBiasIndex).setZero();
  EXPECT_EQ(others, (Eigen::Matrix<double, 3, fast_lio::kWheelStateDim>::Zero()));
  // Without a lever arm the gyro-bias columns vanish: the model is laserMapping's plain one.
  const auto plain = modelAt(base, WheelModelParams{});
  ASSERT_TRUE(plain.has_value());
  EXPECT_EQ(plain->H.middleCols<3>(fast_lio::kWheelGyroBiasIndex), Eigen::Matrix3d::Zero());
  EXPECT_LT((plain->h - base.R_robot_to_imu.transpose() * base.R_world_imu.transpose() * base.velocity_world).norm(),
            1e-14);  // the same product in another order
}

TEST(WheelMeasurementModel, NoiseHasTheFloorTheLeverTermAndTheLateralMarker)
{
  WheelModelParams params;
  params.sigma_lever = 0.02;
  const double lever2 = (0.5 * 0.02) * (0.5 * 0.02);  // |omega| = 0.5 rad/s
  const WheelNoise below = sampleNoise(0.002, kUnobserved, 0.5, params);
  EXPECT_DOUBLE_EQ(below.var_vx, 0.075 * 0.075 + lever2);  // the per-frame floor of design C.1
  EXPECT_FALSE(below.lateral);                             // cov[7] at the bridge's marker
  EXPECT_EQ(below.var_vy, 0.0);
  EXPECT_DOUBLE_EQ(below.var_vz, 0.10 * 0.10 + lever2);
  EXPECT_DOUBLE_EQ(sampleNoise(0.002, kUnobserved, 0.0, params).var_vz, 0.10 * 0.10);
  const WheelNoise above = sampleNoise(0.01, 4e-4, 0.5, params);
  EXPECT_DOUBLE_EQ(above.var_vx, 0.01 + lever2);
  EXPECT_TRUE(above.lateral);
  EXPECT_DOUBLE_EQ(above.var_vy, 4e-4 + lever2);
  EXPECT_FALSE(sampleNoise(0.01, 2e6, 0.5, params).lateral);
  EXPECT_TRUE(sampleNoise(0.01, 999999.0, 0.5, params).lateral);
  EXPECT_DOUBLE_EQ(sampleNoise(0.002, kUnobserved, 0.0, params).var_vx, 0.075 * 0.075);

  // pack(): select (vx,vz) or (vx,vy,vz), then whiten the residual and Jacobian.
  const ModelState s;
  auto m = modelAt(s, params);
  ASSERT_TRUE(m.has_value());
  Eigen::Matrix<double, Eigen::Dynamic, fast_lio::kWheelStateDim> H;
  Eigen::VectorXd residual;
  Eigen::VectorXd variances;
  ASSERT_TRUE(m->pack(H, residual, variances));
  ASSERT_EQ(H.rows(), 2);
  EXPECT_TRUE(H.row(0).isApprox(m->H.row(0) / std::sqrt(m->noise.var_vx), 1e-14));
  EXPECT_TRUE(H.row(1).isApprox(m->H.row(2) / std::sqrt(m->noise.var_vz), 1e-14));
  EXPECT_DOUBLE_EQ(residual(0), (m->z(0) - m->h(0)) / std::sqrt(m->noise.var_vx));
  EXPECT_DOUBLE_EQ(residual(1), -m->h(2) / std::sqrt(m->noise.var_vz));
  EXPECT_EQ(variances, Eigen::VectorXd::Ones(2));
  m->noise = sampleNoise(0.01, 4e-4, 0.5, params);
  ASSERT_TRUE(m->pack(H, residual, variances));
  ASSERT_EQ(H.rows(), 3);
  EXPECT_TRUE(H.row(1).isApprox(m->H.row(1) / std::sqrt(m->noise.var_vy), 1e-14));
  EXPECT_DOUBLE_EQ(residual(1), -m->h(1) / std::sqrt(m->noise.var_vy));
  EXPECT_EQ(variances, Eigen::VectorXd::Ones(3));
}

TEST(WheelMeasurementModel, NonFiniteInputsGiveNoMeasurement)
{
  ModelState s;
  s.velocity_world(1) = kNaN;
  EXPECT_FALSE(modelAt(s, WheelModelParams{}).has_value());
  const ModelState fine;
  WheelModelParams params;
  params.lever_arm(0) = kInf;
  EXPECT_FALSE(modelAt(fine, params).has_value());
  EXPECT_FALSE(modelAt(fine, WheelModelParams{}, kNaN).has_value());
  EXPECT_TRUE(modelAt(fine, WheelModelParams{}).has_value());
  const auto fit = singleFit(0.8, 0.0025, kUnobserved);
  for (const auto & endpoint : {WheelAngularEndpoint{},
                                endpointAt(Eigen::Vector3d::Constant(kNaN)),
                                endpointAt(Eigen::Vector3d::Zero(), Eigen::Vector3d::Constant(kInf))}) {
    EXPECT_FALSE(wheelMeasurement(fit,
                                  std::nullopt,
                                  fine.R_world_imu,
                                  fine.velocity_world,
                                  fine.gyro_bias,
                                  endpoint,
                                  fine.R_robot_to_imu,
                                  WheelModelParams{}));
  }
  params = WheelModelParams{};
  params.sigma_vz = 0.0;
  auto singular = modelAt(fine, params);
  ASSERT_TRUE(singular);
  Eigen::Matrix<double, Eigen::Dynamic, 23> H;
  Eigen::VectorXd residual, variance;
  EXPECT_FALSE(singular->pack(H, residual, variance));
  singular->noise.R(0, 0) = kNaN;
  EXPECT_FALSE(singular->pack(H, residual, variance));
  singular->noise.R(0, 0) = -1.0;
  EXPECT_FALSE(singular->pack(H, residual, variance));
}

TEST(WheelSpeedInput, StaticEvidenceDoesNotRequireAWheelUpdateOrVariancePair)
{
  fast_lio::WheelSpeedInput input;
  input.observeEvidence(1, 0, Eigen::Vector3d::UnitX());
  input.observeEvidence(3, 0, Eigen::Vector3d::Zero());
  EXPECT_DOUBLE_EQ(input.evidenceAt(1.1).speed, 1.0);
  EXPECT_FALSE(fast_lio::wheelEvidenceUsable(input.evidenceAt(2.0), {}));
  EXPECT_FALSE(input.evidenceAt(0.9).valid);
}

TEST(WheelSpeedInput, EngulfReleaseUsesTheBodyVelocityAndAgeOfTheSameCausalSample)
{
  constexpr double end = 1793353363.5;
  fast_lio::WheelSpeedInput input;
  input.observeEvidence(1793353363, 500'000'120, Eigen::Vector3d(2.0, 0.0, 0.0));
  EXPECT_FALSE(input.evidenceAt(end).valid);
  input.observeEvidence(1793353363, 375'000'000, Eigen::Vector3d(0.0, 0.75, 0.0));
  const auto wheel = input.evidenceAt(end);
  ASSERT_TRUE(wheel.valid);
  EXPECT_DOUBLE_EQ(wheel.age, 0.125);
  const Eigen::Vector3d leg(wheel.body_velocity[0], wheel.body_velocity[1], wheel.body_velocity[2]);
  fast_lio::ReleaseVelocityParams params;
  params.source = fast_lio::ReleaseVelocitySource::kLeg;
  params.leg_max_age_s = 0.5;
  const auto decision =
    fast_lio::releaseVelocity(Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(), leg, wheel.age, params);
  EXPECT_EQ(decision.used, fast_lio::ReleaseVelocitySource::kLeg);
  EXPECT_EQ(decision.velocity, Eigen::Vector3d(0.0, 0.75, 0.0));
}

TEST(WheelSpeedInput, ACloseFutureSampleCannotTestifyToTheRunawayWatchdogAtScanEnd)
{
  constexpr double end = 1793353363.5;
  fast_lio::WheelSpeedInput input;
  input.observeEvidence(1793353363, 500'000'001, Eigen::Vector3d(0.5, 0.0, 0.0));
  const auto futureOnly = input.evidenceAt(end);
  ASSERT_FALSE(futureOnly.valid);
  fast_lio::RunawayState state;
  EXPECT_EQ(fast_lio::updateRunawayWatchdog(&state, end, 3.0, false, futureOnly.age, futureOnly.speed, {}).reason,
            fast_lio::RunawayReason::kNone);

  input.observeEvidence(1793353363, 500'000'000, Eigen::Vector3d::UnitX());
  const auto atEnd = input.evidenceAt(end);
  ASSERT_TRUE(atEnd.valid);
  EXPECT_DOUBLE_EQ(atEnd.age, 0.0);
  EXPECT_DOUBLE_EQ(atEnd.speed, 1.0);
  EXPECT_EQ(fast_lio::updateRunawayWatchdog(&state, end, 3.0, false, atEnd.age, atEnd.speed, {}).reason,
            fast_lio::RunawayReason::kWheel);
}

TEST(WheelSpeedInput, BothGuardsUseTheExactCausalRosStamp)
{
  constexpr std::int32_t sec = 1793353363;
  constexpr std::uint32_t end_ns = 500'000'000;
  constexpr double end = 1793353363.5;
  const Eigen::Vector3d before(0.0, 0.75, 0.0);
  const Eigen::Vector3d at(0.0, 0.0, 1.0);
  const Eigen::Vector3d after(2.25, 0.0, 0.0);
  fast_lio::WheelSpeedInput input;
  fast_lio::ReleaseVelocityParams release;
  release.source = fast_lio::ReleaseVelocitySource::kLeg;

  const auto check_guards = [&](bool valid, double age, const Eigen::Vector3d & velocity) {
    const auto wheel = input.evidenceAt(end);
    ASSERT_EQ(wheel.valid, valid);
    EXPECT_DOUBLE_EQ(wheel.age, age);
    const Eigen::Vector3d leg(wheel.body_velocity[0], wheel.body_velocity[1], wheel.body_velocity[2]);
    const double used_age = wheel.valid ? wheel.age : -1.0;
    const auto decision =
      fast_lio::releaseVelocity(Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(), leg, used_age, release);
    EXPECT_EQ(decision.used, valid ? fast_lio::ReleaseVelocitySource::kLeg : fast_lio::ReleaseVelocitySource::kKeep);
    EXPECT_EQ(decision.velocity, velocity);

    if (valid) {
      EXPECT_DOUBLE_EQ(wheel.speed, velocity.norm());
    }
    fast_lio::RunawayState watchdog;
    const auto verdict = fast_lio::updateRunawayWatchdog(&watchdog, end, 3.0, false, used_age, wheel.speed, {});
    EXPECT_EQ(verdict.reason, valid ? fast_lio::RunawayReason::kWheel : fast_lio::RunawayReason::kNone);
  };

  check_guards(false, -1.0, Eigen::Vector3d::Zero());
  input.observeEvidence(sec, end_ns + 1, after);
  check_guards(false, -1.0, Eigen::Vector3d::Zero());
  input.observeEvidence(sec, end_ns - 1, before);  // Older measurement arrives late.
  check_guards(true, 1e-9, before);
  input.observeEvidence(sec, end_ns, at);
  check_guards(true, 0.0, at);
  // E and E + 1 ns coexist despite rounding to the same epoch double.
  const auto later = input.evidenceAt(std::nextafter(end, kInf));
  ASSERT_TRUE(later.valid);
  EXPECT_DOUBLE_EQ(later.speed, after.norm());
  input.observeEvidence(sec, end_ns + 120, Eigen::Vector3d(2.5, 0.0, 0.0));
  check_guards(true, 0.0, at);
}

TEST(WheelSpeedInput, RoundedFractionCannotAdmitAFutureRosStamp)
{
  fast_lio::WheelSpeedInput input;
  // The literal is below 300 ms although multiplying it by 1e9 rounds to 300000000.
  constexpr double end = 0.3;
  input.observeEvidence(0, 300'000'000, Eigen::Vector3d(2.0, 0.0, 0.0));
  input.observeEvidence(0, 299'999'999, Eigen::Vector3d::UnitX());
  EXPECT_DOUBLE_EQ(input.evidenceAt(end).speed, 1.0);
  const auto next = input.evidenceAt(std::nextafter(end, kInf));
  EXPECT_DOUBLE_EQ(next.speed, 2.0);
  EXPECT_GT(next.age, 0.0);
}

TEST(WheelSpeedInput, NanosecondAgeSurvivesASecondBoundary)
{
  fast_lio::WheelSpeedInput input;
  input.observeEvidence(1793353362, 999'999'999, Eigen::Vector3d::UnitX());
  const auto wheel = input.evidenceAt(1793353363.0);
  ASSERT_TRUE(wheel.valid);
  EXPECT_DOUBLE_EQ(wheel.age, 1e-9);
}

// The front end's holder of the wheel samples (wheel_speed_input.hpp): the two callbacks' halves paired by the
// integer header stamp, the scan's own span fitted at its end, the slip regressor from the raw IMU, and why a scan
// makes no update.
namespace
{
using fast_lio::WheelOutcome;
using fast_lio::WheelSpeedInput;

constexpr std::int64_t kNsPerSecond = 1000000000;

std::int32_t stampSec(std::int64_t stamp_ns)
{
  return static_cast<std::int32_t>(stamp_ns / kNsPerSecond);
}

std::uint32_t stampNanosec(std::int64_t stamp_ns)
{
  return static_cast<std::uint32_t>(stamp_ns % kNsPerSecond);
}

void addTwistAt(WheelSpeedInput & input, std::int64_t stamp_ns, double v)
{
  input.addTwist(stampSec(stamp_ns), stampNanosec(stamp_ns), v);
}

void addVariancesAt(WheelSpeedInput & input, std::int64_t stamp_ns, double var_vx, double var_lat)
{
  input.addVariances(stampSec(stamp_ns), stampNanosec(stamp_ns), var_vx, var_lat);
}

// One 10 Hz scan starting at the epoch: [kEpochNs, kEpochNs + 100 ms].
const double kScanBegin = seconds(kEpochNs);
const double kScanEnd = seconds(kEpochNs + 100000000);

fast_lio::WheelStep stepOf(WheelSpeedInput & input,
                           const WheelModelParams & params,
                           const WheelAngularEndpoint & angular = endpointAt(ModelState().omega_raw))
{
  const ModelState s;
  return input.step(input.read(kScanBegin, kScanEnd),
                    kScanEnd,
                    angular,
                    s.R_world_imu,
                    s.velocity_world,
                    s.gyro_bias,
                    s.R_robot_to_imu,
                    params,
                    Eigen::Matrix<double, 23, 23>::Identity());
}

Eigen::Matrix3d skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d m;
  m << 0.0, -v(2), v(1), v(2), 0.0, -v(0), -v(1), v(0), 0.0;
  return m;
}
}  // namespace

TEST(WheelSpeedInput, PairsTheTwoTopicsByStampInEitherArrivalOrder)
{
  WheelSpeedInput input;
  input.configure(true, 0.075, 0.05);
  const std::int64_t first = kEpochNs + 20000000;
  const std::int64_t second = kEpochNs + 40000000;
  const std::int64_t third = kEpochNs + 60000000;
  addTwistAt(input, first, 0.70);  // the gated speed first
  addVariancesAt(input, first, 0.003, kUnobserved);
  addVariancesAt(input, second, 0.004, kUnobserved);  // the variances first
  addTwistAt(input, second, 0.74);
  addTwistAt(input, third, 0.78);  // its variances have not arrived

  const fast_lio::WheelRingRead ring = input.read(kScanBegin, kScanEnd);
  ASSERT_TRUE(ring.fit.has_value());
  EXPECT_EQ(ring.fit->samples, 2);  // only the paired samples enter the update
  EXPECT_EQ(ring.unpaired, 1);
  EXPECT_EQ(ring.fit->sample_max_vx, 0.004);
  // numerical-design.txt:L38; epoch rounding changes the two double time differences.
  EXPECT_NEAR(composeR(*ring.fit, 0.0, WheelModelParams{}).var_vx, 0.17576343876330622, 1e-6 * 0.17576343876330622);
  EXPECT_EQ(ring.unmatched_samples, 0u);
  EXPECT_EQ(ring.rejected, 0u);

  addVariancesAt(input, third, 0.003, kUnobserved);  // late, but in time for the next read
  const fast_lio::WheelRingRead later = input.read(kScanBegin, kScanEnd);
  ASSERT_TRUE(later.fit.has_value());
  EXPECT_EQ(later.fit->samples, 3);
  EXPECT_EQ(later.unpaired, 0);
}

TEST(WheelSpeedInput, HalvesPushedOutUnpairedAreCountedAndGone)
{
  WheelSpeedInput input;
  input.configure(true, 0.075, 0.05);
  const std::int64_t period = kNsPerSecond / static_cast<std::int64_t>(fast_lio::kWheelBridgeRateHz);
  const std::size_t extra = 3;
  for (std::size_t i = 0; i < fast_lio::kWheelSampleCapacity + extra; ++i) {
    addTwistAt(input, kEpochNs + static_cast<std::int64_t>(i) * period, 0.5);  // no variance ever arrives
  }
  fast_lio::WheelRingRead ring = input.read(kScanBegin, kScanEnd);
  EXPECT_EQ(ring.unmatched_samples, extra);
  EXPECT_FALSE(ring.fit.has_value());  // nothing of the scan's span is paired

  // Variances arriving after their samples were pushed out are older than everything held: counted and gone.
  for (std::size_t i = 0; i < extra; ++i) {
    addVariancesAt(input, kEpochNs + static_cast<std::int64_t>(i) * period, 0.003, kUnobserved);
  }
  ring = input.read(kScanBegin, kScanEnd);
  EXPECT_EQ(ring.unmatched_variances, extra);
  EXPECT_EQ(ring.unmatched_samples, extra);
  EXPECT_EQ(ring.rejected, 0u);
}

TEST(WheelSpeedInput, MalformedStampsAndDuplicateHalvesAreRefusedAndCounted)
{
  WheelSpeedInput input;
  input.configure(true, 0.075, 0.05);
  input.addTwist(stampSec(kEpochNs), 1000000000u, 0.5);  // a nanosecond field of a whole second
  input.addVariances(stampSec(kEpochNs), 1000000000u, 0.003, kUnobserved);
  addTwistAt(input, kEpochNs + 50000000, 0.5);
  addTwistAt(input, kEpochNs + 50000000, 0.6);  // the same stamp twice
  const fast_lio::WheelRingRead ring = input.read(kScanBegin, kScanEnd);
  EXPECT_EQ(ring.rejected, 3u);
  EXPECT_EQ(ring.unpaired, 1);
}

TEST(WheelSpeedInput, WithoutAVarianceTopicAnEndpointSamplePreservesTodaysUnits)
{
  // Today's update: the gated sample with R = diag(vx^2, vy^2, vz^2) of the parameter sigmas, z = v * scale,
  // h = R_robot<-imu R_world<-imu^T v and H on the rotation and velocity columns. Without a variance topic, a zero
  // lever arm and no lever uncertainty, one sample in the scan gives the same R, bit for bit, and the same model.
  const double sigma_vx = 0.10;
  const double sigma_vy = 0.05;
  const double sigma_vz = 0.20;
  const double scale = 1.02;
  const double v = 0.83;
  WheelSpeedInput input;
  input.configure(false, sigma_vx, sigma_vy);
  addTwistAt(input, kEpochNs + 40000000, v);
  WheelModelParams params;
  params.speed_scale = scale;
  params.sigma_vx_floor = sigma_vx;
  params.sigma_vz = sigma_vz;
  const auto early = stepOf(input, params);
  EXPECT_EQ(early.outcome, WheelOutcome::kUnidentifiableEndpoint);
  EXPECT_FALSE(early.measurement);
  addTwistAt(input, kEpochNs + 100000000, v);
  // Exclude the earlier sample to exercise the exact single-endpoint R14 contract.
  const ModelState endpoint_state;
  const fast_lio::WheelStep step = input.step(input.read(kScanEnd, kScanEnd),
                                              kScanEnd,
                                              endpointAt(endpoint_state.omega_raw),
                                              endpoint_state.R_world_imu,
                                              endpoint_state.velocity_world,
                                              endpoint_state.gyro_bias,
                                              endpoint_state.R_robot_to_imu,
                                              params,
                                              Eigen::Matrix<double, 23, 23>::Identity());
  ASSERT_EQ(step.outcome, WheelOutcome::kUpdate);
  ASSERT_TRUE(step.measurement.has_value());
  EXPECT_EQ(step.ring.fit->samples, 1);
  EXPECT_EQ(step.ring.unpaired, 0);

  Eigen::Matrix<double, Eigen::Dynamic, fast_lio::kWheelStateDim> H;
  Eigen::VectorXd residual;
  Eigen::VectorXd variances;
  ASSERT_TRUE(step.measurement->pack(H, residual, variances));
  ASSERT_EQ(variances.size(), 3);
  EXPECT_EQ(variances, Eigen::VectorXd::Ones(3));
  EXPECT_EQ(bits(step.measurement->noise.R(0, 0)), bits(sigma_vx * sigma_vx));
  EXPECT_EQ(bits(step.measurement->noise.R(1, 1)), bits(sigma_vy * sigma_vy));
  EXPECT_EQ(bits(step.measurement->noise.R(2, 2)), bits(sigma_vz * sigma_vz));
  EXPECT_EQ(bits(step.measurement->z(0)), bits(v * scale));

  const ModelState s;
  const Eigen::Matrix3d Re_T = s.R_robot_to_imu.transpose();
  const Eigen::Vector3d v_imu = s.R_world_imu.transpose() * s.velocity_world;
  EXPECT_TRUE(step.measurement->h.isApprox(Re_T * v_imu, 1e-14));
  Eigen::Matrix<double, 3, fast_lio::kWheelStateDim> today = Eigen::Matrix<double, 3, fast_lio::kWheelStateDim>::Zero();
  today.block<3, 3>(0, fast_lio::kWheelRotIndex) = Re_T * skew(v_imu);
  today.block<3, 3>(0, fast_lio::kWheelVelIndex) = Re_T * s.R_world_imu.transpose();
  EXPECT_TRUE(step.measurement->H.isApprox(today, 1e-14));
  const Eigen::Matrix3d inverse_sigma = Eigen::Vector3d(1.0 / sigma_vx, 1.0 / sigma_vy, 1.0 / sigma_vz).asDiagonal();
  EXPECT_TRUE(H.isApprox(inverse_sigma * today, 1e-14));
  EXPECT_TRUE(H.middleCols(fast_lio::kWheelGyroBiasIndex, 3).isZero(0.0));
}

// The legs' speed as the M20 profile measures it: no variance topic, so every gated sample carries the parameter
// sigmas in the output's units; the lever arm with its uncertainty; and the endpoint rate between two raw gyro samples,
// each with one sample's variance in (rad/s)^2. A speed scale other than one multiplies the speed and not those
// variances, whichever source the model's flag names: the input's configuration decides. The rate's covariance reaches
// the speed through the lever, A C_omega A^T with C_omega = (w0^2 + w1^2) times the sample variance.
TEST(WheelSpeedInput, ParameterSigmasAndOneGyroSamplesVarianceMakeTheNoise)
{
  const double sigma_vx = 0.075;
  const double sigma_vy = 0.15;
  const double sigma_vz = 0.20;
  const double sigma_lever = 0.04;
  const double scale = 1.25;
  const double v = 0.83;
  WheelSpeedInput input;
  input.configure(false, sigma_vx, sigma_vy);
  addTwistAt(input, kEpochNs + 100000000, v);  // one sample, at the scan's end
  const fast_lio::WheelRingRead ring = input.read(kScanEnd, kScanEnd);
  ASSERT_TRUE(ring.fit.has_value());

  // Raw samples 2/1024 s before and 3/1024 s after the end, exact at the epoch: the end takes 0.6 and 0.4 of them.
  const ModelState s;
  const double tick = 1.0 / 1024.0;
  const Eigen::Vector3d sample_variance(4.1e-5, 5.3e-5, 3.7e-5);
  const Eigen::Vector3d trend(0.03, -0.01, 0.02);
  const WheelAngularEndpoint angular =
    angularRateAtEnd({{kScanEnd - 2.0 * tick, Eigen::Vector3d(s.omega_raw - 0.4 * trend)},
                      {kScanEnd + 3.0 * tick, Eigen::Vector3d(s.omega_raw + 0.6 * trend)}},
                     kScanEnd,
                     sample_variance);
  ASSERT_EQ(angular.status, WheelAngularStatus::kValid);
  ASSERT_EQ(angular.weights, Eigen::Vector2d(0.6, 0.4));

  const Eigen::Vector3d lever_arm(0.3238, 0.0, 0.2793);
  const Eigen::Matrix3d A = s.R_robot_to_imu.transpose() * skew(lever_arm);
  const Eigen::Matrix3d gyro = A * (0.52 * sample_variance).asDiagonal() * A.transpose();
  const double lever = (angular.raw - s.gyro_bias).norm() * sigma_lever;
  Eigen::Matrix3d R = gyro;
  R.diagonal() += Eigen::Vector3d(sigma_vx * sigma_vx, sigma_vy * sigma_vy, sigma_vz * sigma_vz);
  R.diagonal().array() += lever * lever;
  for (const bool variances_from_topic : {true, false}) {
    WheelModelParams params;
    params.variances_from_topic = variances_from_topic;
    params.speed_scale = scale;
    params.sigma_vx_floor = sigma_vx;
    params.sigma_vz = sigma_vz;
    params.sigma_lever = sigma_lever;
    params.lever_arm = lever_arm;
    const fast_lio::WheelStep wheel = input.step(ring,
                                                 kScanEnd,
                                                 angular,
                                                 s.R_world_imu,
                                                 s.velocity_world,
                                                 s.gyro_bias,
                                                 s.R_robot_to_imu,
                                                 params,
                                                 Eigen::Matrix<double, 23, 23>::Identity());
    ASSERT_EQ(wheel.outcome, WheelOutcome::kUpdate) << variances_from_topic;
    const fast_lio::WheelNoise & noise = wheel.measurement->noise;
    EXPECT_EQ(bits(wheel.measurement->z(0)), bits(v * scale));
    EXPECT_EQ(bits(noise.fit_vx), bits(sigma_vx * sigma_vx)) << variances_from_topic;
    EXPECT_EQ(bits(noise.fit_vy), bits(sigma_vy * sigma_vy)) << variances_from_topic;
    EXPECT_TRUE(noise.lateral);
    EXPECT_LT((noise.gyro - gyro).norm(), 1e-14 * gyro.norm()) << variances_from_topic;
    EXPECT_LT((noise.R - R).norm(), 1e-14 * R.norm()) << variances_from_topic;
  }
}

TEST(WheelSpeedInput, EdgeWheelEdgeUseDisjointRawAccelerometerSamples)
{
  WheelSpeedInput input;
  input.configure(false, 0.1, 0.05);
  addTwistAt(input, kEpochNs + 100000000, 1.0);
  const auto edge_end = kEpochNs + 50000000;
  input.recordImuNs(edge_end, fast_lio::kSlipGravity);
  std::optional<std::int64_t> edge_mark;
  ASSERT_TRUE(input.slipFractionAt(seconds(edge_end), 1.0, 0.0, {}, &edge_mark));
  ASSERT_EQ(edge_mark, edge_end);
  // One nanosecond apart at a real epoch: their double-precision seconds can be identical.
  input.recordImuNs(edge_end + 1, 2.0 * fast_lio::kSlipGravity);
  WheelModelParams params;
  params.slip_k = 0.1;
  const ModelState s;
  const auto wheel = input.step(input.read(kScanBegin, kScanEnd),
                                kScanEnd,
                                endpointAt(s.omega_raw),
                                s.R_world_imu,
                                s.velocity_world,
                                s.gyro_bias,
                                s.R_robot_to_imu,
                                params,
                                Eigen::Matrix<double, 23, 23>::Identity(),
                                edge_mark,
                                true);
  ASSERT_TRUE(wheel.measurement) << wheel.reason;
  ASSERT_EQ(wheel.phi, 2.0);
  ASSERT_EQ(wheel.last_slip_ns, edge_end + 1);
  input.recordImuNs(edge_end + 2, 3.0 * fast_lio::kSlipGravity);
  const auto next = input.slipFractionAt(kScanEnd, 1.0, 0.0, wheel.last_slip_ns, &edge_mark);
  ASSERT_EQ(next, 3.0);
  ASSERT_EQ(edge_mark, edge_end + 2);
}

TEST(WheelSpeedInput, AScanWithoutAPairedSampleInItsSpanMakesNoUpdate)
{
  WheelSpeedInput input;
  input.configure(true, 0.075, 0.05);
  addTwistAt(input, kEpochNs - 20000000, 0.5);  // before the scan
  addVariancesAt(input, kEpochNs - 20000000, 0.003, kUnobserved);
  addTwistAt(input, kEpochNs + 50000000, 0.5);  // in the scan, never paired
  const fast_lio::WheelStep step = stepOf(input, WheelModelParams{});
  EXPECT_EQ(step.outcome, WheelOutcome::kNoSample);
  EXPECT_FALSE(step.measurement.has_value());
  EXPECT_EQ(step.ring.unpaired, 1);
  EXPECT_EQ(input.counts().no_sample, 1u);
  EXPECT_EQ(input.counts().updates, 0u);
}

// The scan's own read of the ring fits a speed exactly when the wheel update after the lidar update has one, and for
// no way of having none.
TEST(WheelSpeedInput, TheScansReadFitsASpeedExactlyWhenItsWheelUpdateHasOne)
{
  struct Half
  {
    std::int64_t offset_ns;  // from the scan's begin
    double value;            // the speed, or the forward variance
  };
  struct Case
  {
    const char * name;
    std::vector<Half> twists;
    std::vector<Half> variances;
    bool fit;
    WheelOutcome outcome;
  };
  const std::vector<Case> cases = {
    {"paired samples in the span",
     {{40000000, 0.70}, {100000000, 0.72}},
     {{40000000, 0.003}, {100000000, 0.003}},
     true,
     WheelOutcome::kUpdate},
    {"the newest sample is older than the scan",
     {{-20000000, 0.70}},
     {{-20000000, 0.003}},
     false,
     WheelOutcome::kNoSample},
    {"the only sample is after the scan's end",
     {{120000000, 0.70}},
     {{120000000, 0.003}},
     false,
     WheelOutcome::kNoSample},
    {"a non-finite speed", {{100000000, kNaN}}, {{100000000, 0.003}}, false, WheelOutcome::kNoSample},
    {"a sample still without its variances", {{100000000, 0.70}}, {}, false, WheelOutcome::kNoSample},
    {"a refused variance", {{100000000, 0.70}}, {{100000000, 0.0}}, false, WheelOutcome::kNoSample},
    {"one sample time before the end",
     {{40000000, 0.70}},
     {{40000000, 0.003}},
     false,
     WheelOutcome::kUnidentifiableEndpoint},
  };
  for (const Case & c : cases) {
    SCOPED_TRACE(c.name);
    WheelSpeedInput input;
    input.configure(true, 0.075, 0.05);
    for (const Half & twist : c.twists)
      addTwistAt(input, kEpochNs + twist.offset_ns, twist.value);
    for (const Half & variance : c.variances)
      addVariancesAt(input, kEpochNs + variance.offset_ns, variance.value, kUnobserved);
    EXPECT_EQ(input.read(kScanBegin, kScanEnd).fit.has_value(), c.fit);
    const fast_lio::WheelStep step = stepOf(input, WheelModelParams{});
    EXPECT_EQ(step.ring.fit.has_value(), c.fit);
    EXPECT_EQ(step.outcome, c.outcome);
  }

  // The variances arrive before the next scan reads: the same span now fits.
  WheelSpeedInput input;
  input.configure(true, 0.075, 0.05);
  addTwistAt(input, kEpochNs + 100000000, 0.70);
  EXPECT_FALSE(input.read(kScanBegin, kScanEnd).fit.has_value());
  addVariancesAt(input, kEpochNs + 100000000, 0.003, kUnobserved);
  EXPECT_TRUE(input.read(kScanBegin, kScanEnd).fit.has_value());
  EXPECT_EQ(stepOf(input, WheelModelParams{}).outcome, WheelOutcome::kUpdate);
}

TEST(WheelSpeedInput, AScanWithoutImuSamplesMakesNoUpdate)
{
  WheelSpeedInput input;
  input.configure(false, 0.10, 0.05);
  addTwistAt(input, kEpochNs + 50000000, 0.5);
  EXPECT_EQ(stepOf(input, WheelModelParams{}).outcome, WheelOutcome::kUnidentifiableEndpoint);
  addTwistAt(input, kEpochNs + 100000000, 0.5);
  const fast_lio::WheelStep step = stepOf(input, WheelModelParams{}, WheelAngularEndpoint{});
  EXPECT_EQ(step.outcome, WheelOutcome::kNoImu);
  EXPECT_FALSE(step.measurement.has_value());
  EXPECT_EQ(input.counts().no_imu, 1u);
}

TEST(WheelSpeedInput, TheSlipNeedsPhiOnlyWhenKIsNotZero)
{
  const double v = 0.9;
  WheelModelParams slip;
  slip.slip_k = 0.128;
  slip.slip_phi0 = -0.011;
  slip.slip_window_s = 1.0;

  // No IMU sample in the slip window: k != 0 makes no update and counts it, k = 0 updates without phi.
  WheelSpeedInput without_imu;
  without_imu.configure(false, 0.10, 0.05);
  addTwistAt(without_imu, kEpochNs + 50000000, v);
  EXPECT_EQ(stepOf(without_imu, slip).outcome, WheelOutcome::kUnidentifiableEndpoint);
  addTwistAt(without_imu, kEpochNs + 100000000, v);
  const fast_lio::WheelStep refused = stepOf(without_imu, slip);
  EXPECT_EQ(refused.outcome, WheelOutcome::kPhiUnavailable);
  EXPECT_FALSE(refused.phi.has_value());
  EXPECT_FALSE(refused.measurement.has_value());
  EXPECT_EQ(without_imu.counts().phi_unavailable, 1u);
  const fast_lio::WheelStep plain = stepOf(without_imu, WheelModelParams{});
  EXPECT_EQ(plain.outcome, WheelOutcome::kUpdate);
  EXPECT_FALSE(plain.phi.has_value());
  ASSERT_TRUE(plain.measurement.has_value());
  EXPECT_EQ(bits(plain.measurement->z(0)), bits(v));

  // 200 Hz over the 1.5 s before the scan end, a_x = 0.5 m/s^2: phi is the window mean in g minus phi0, and the
  // samples older than the window are forgotten.
  WheelSpeedInput with_imu;
  with_imu.configure(false, 0.10, 0.05);
  addTwistAt(with_imu, kEpochNs + 50000000, v);
  EXPECT_EQ(stepOf(with_imu, slip).outcome, WheelOutcome::kUnidentifiableEndpoint);
  addTwistAt(with_imu, kEpochNs + 100000000, v);
  const std::int64_t imu_period = 5000000;
  for (std::int64_t i = 300; i >= 0; --i) {
    with_imu.recordImu(seconds(kEpochNs + 100000000 - i * imu_period), 0.5);
  }
  const fast_lio::WheelStep corrected = stepOf(with_imu, slip);
  ASSERT_EQ(corrected.outcome, WheelOutcome::kUpdate);
  ASSERT_TRUE(corrected.phi.has_value());
  const double phi = 0.5 / fast_lio::kSlipGravity + 0.011;
  EXPECT_NEAR(*corrected.phi, phi, 1e-12);
  EXPECT_NEAR(corrected.measurement->z(0), v / (1.0 + 0.128 * phi), 1e-12);
  EXPECT_LE(with_imu.imuHistorySize(), 201u);
  EXPECT_GE(with_imu.imuHistorySize(), 200u);

  // k = 0 with phi at hand: the speed itself, bit for bit, and phi still reported.
  const fast_lio::WheelStep level = stepOf(with_imu, WheelModelParams{});
  ASSERT_TRUE(level.measurement.has_value());
  EXPECT_EQ(bits(level.measurement->z(0)), bits(v));
  EXPECT_TRUE(level.phi.has_value());
}

TEST(WheelSpeedInput, ImuHistoryStartsAgainWhenTimeGoesBack)
{
  WheelSpeedInput input;
  input.recordImu(10.0, 0.1);
  input.recordImu(10.0, 0.2);  // a repeated stamp is kept
  input.recordImu(10.005, 0.3);
  EXPECT_EQ(input.imuHistorySize(), 3u);
  input.recordImu(5.0, 0.4);  // the input started again
  EXPECT_EQ(input.imuHistorySize(), 1u);
}

TEST(WheelSpeedInput, WheelLineCarriesTheOutcomeAndEveryCounter)
{
  WheelSpeedInput input;
  input.configure(true, 0.075, 0.05);
  addTwistAt(input, kEpochNs + 50000000, 0.5);
  addVariancesAt(input, kEpochNs + 50000000, 0.003, 0.004);
  const auto early = stepOf(input, WheelModelParams{});
  EXPECT_EQ(early.outcome, WheelOutcome::kUnidentifiableEndpoint);
  EXPECT_NE(fast_lio::wheelLine(kScanEnd, early, input.counts()).find("outcome=unidentifiable_endpoint"),
            std::string::npos);
  const ModelState state;
  const auto endpoint_ring = input.read(seconds(kEpochNs + 50000000), seconds(kEpochNs + 50000000));
  const fast_lio::WheelStep updated = input.step(endpoint_ring,
                                                 seconds(kEpochNs + 50000000),
                                                 endpointAt(state.omega_raw),
                                                 state.R_world_imu,
                                                 state.velocity_world,
                                                 state.gyro_bias,
                                                 state.R_robot_to_imu,
                                                 WheelModelParams{},
                                                 Eigen::Matrix<double, 23, 23>::Identity());
  ASSERT_EQ(updated.outcome, WheelOutcome::kUpdate);
  const std::string line = fast_lio::wheelLine(kScanEnd, updated, input.counts());
  EXPECT_EQ(line.rfind("[WHEEL] t=", 0), 0u) << line;
  for (const char * field : {" outcome=update ",
                             " samples=1 ",
                             " unpaired=0 ",
                             " phi=nan ",
                             " updates=1 ",
                             " no_sample=0 ",
                             " no_imu=0 ",
                             " phi_unavailable=0 ",
                             " invalid=1 ",
                             " unmatched_samples=0 ",
                             " unmatched_variances=0 "}) {
    EXPECT_NE(line.find(field), std::string::npos) << field << " in " << line;
  }
  EXPECT_NE(line.find(" rejected=0"), std::string::npos) << line;
  EXPECT_EQ(line.find("r_vy=nan"), std::string::npos) << line;  // the lateral axis was observed
  for (const char * field : {" schema=2 ",
                             " omega_end=[",
                             " omega_t0=",
                             " omega_t1=",
                             " omega_weights=[",
                             " Rgyro=[",
                             " fit_order=0 ",
                             " c_l1=1 ",
                             " c_l2_sq=1 ",
                             " Rfit_x=",
                             " Rfit_y=",
                             " nis=",
                             " nis_dof=3 ",
                             " reason=valid"}) {
    EXPECT_NE(line.find(field), std::string::npos) << field << " in " << line;
  }

  WheelSpeedInput empty;
  empty.configure(true, 0.075, 0.05);
  const fast_lio::WheelStep none = stepOf(empty, WheelModelParams{});
  const std::string skipped = fast_lio::wheelLine(kScanEnd, none, empty.counts());
  EXPECT_NE(skipped.find(" outcome=no_sample samples=0 unpaired=0 raw_vx=nan fit_rms=nan "), std::string::npos)
    << skipped;
  EXPECT_NE(skipped.find(" z=nan r_vx=nan r_vy=nan r_vz=nan "), std::string::npos) << skipped;
  EXPECT_NE(skipped.find("omega_end=[nan nan nan]"), std::string::npos);
  EXPECT_NE(skipped.find("Rfit_x=nan Rfit_y=nan nis=nan nis_dof=0 reason=no_sample"), std::string::npos);
}

TEST(WheelSpeedInput, EndpointFailuresHaveSpecificOutcomesAndKeepTheInvalidCounter)
{
  WheelSpeedInput input;
  input.configure(false, 0.1, 0.05);
  addTwistAt(input, kEpochNs + 100000000, 0.8);
  const auto unavailable =
    angularRateAtEnd({{kScanEnd - 0.01, Eigen::Vector3d::Zero()}}, kScanEnd, Eigen::Vector3d::Constant(1e-4));
  const auto missing = stepOf(input, WheelModelParams{}, unavailable);
  EXPECT_EQ(missing.outcome, WheelOutcome::kEndpointUnavailable);
  EXPECT_STREQ(missing.reason, "endpoint_unavailable");
  EXPECT_FALSE(missing.measurement);
  auto invalid = unavailable;
  invalid.status = WheelAngularStatus::kInvalidTime;
  const auto malformed = stepOf(input, WheelModelParams{}, invalid);
  EXPECT_EQ(malformed.outcome, WheelOutcome::kInvalid);
  EXPECT_STREQ(malformed.reason, "invalid_imu_time");
  WheelModelParams params;
  params.sigma_vz = 0.0;
  const auto singular = stepOf(input, params);
  EXPECT_EQ(singular.outcome, WheelOutcome::kInvalid);
  EXPECT_STREQ(singular.reason, "invalid_active_covariance");
  EXPECT_FALSE(singular.measurement);
  EXPECT_EQ(input.counts().invalid, 3u);
  EXPECT_EQ(input.counts().updates, 0u);
}

TEST(WheelSpeedInput, NisUsesTheNativeActiveRowsAndTheWheelPrior)
{
  // numerical-design.txt:L26: P=0 gives .175^2/.125625, then a nonzero P changes only NIS.
  WheelSpeedInput input;
  input.configure(true, 0.075, 0.05);
  input.addTwist(0, 20000000, 0.775);
  input.addVariances(0, 20000000, 0.0025, kUnobserved);
  input.addTwist(0, 40000000, 0.825);
  input.addVariances(0, 40000000, 0.0025, kUnobserved);
  Eigen::Matrix<double, 23, 23> prior = Eigen::Matrix<double, 23, 23>::Zero();
  const auto run = [&](const Eigen::Matrix<double, 23, 23> & P) {
    return input.step(input.read(0.0, 0.1),
                      0.1,
                      endpointAt(Eigen::Vector3d::Zero()),
                      Eigen::Matrix3d::Identity(),
                      Eigen::Vector3d(0.8, 0.0, 0.0),
                      Eigen::Vector3d::Zero(),
                      Eigen::Matrix3d::Identity(),
                      WheelModelParams{},
                      P);
  };
  const auto zero = run(prior);
  ASSERT_EQ(zero.outcome, WheelOutcome::kUpdate);
  EXPECT_EQ(zero.nis_dof, 2);
  EXPECT_NEAR(zero.nis, 0.2437810945273608, 1e-12);
  prior(12, 12) = 0.01;
  const auto with_prior = run(prior);
  ASSERT_EQ(with_prior.outcome, WheelOutcome::kUpdate);
  EXPECT_NEAR(with_prior.nis, 0.175 * 0.175 / (0.125625 + 0.01), 1e-12);
  EXPECT_EQ(with_prior.measurement->noise.R, zero.measurement->noise.R);
}

TEST(WheelSpeedInput, VarianceTopicScalesForwardInputNoiseBySpeedScaleAndSlipGainSquared)
{
  // W419-1: message forward variances scale by a^2 = (speed_scale / (1 + k * phi))^2 while floor, lever, and gyro
  // terms stay in output units.
  WheelSpeedInput input;
  input.configure(true, 0.075, 0.05);
  addTwistAt(input, kEpochNs + 100000000, 1.0);
  addVariancesAt(input, kEpochNs + 100000000, 0.01, kUnobserved);

  WheelModelParams scaled;
  scaled.speed_scale = 1.09;
  scaled.sigma_vx_floor = 0.075;
  scaled.sigma_vz = 0.20;
  Eigen::Matrix<double, 23, 23> prior = Eigen::Matrix<double, 23, 23>::Zero();
  prior(fast_lio::kWheelVelIndex, fast_lio::kWheelVelIndex) = 0.01;
  const auto step_scaled = input.step(input.read(kScanEnd, kScanEnd),
                                      kScanEnd,
                                      endpointAt(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()),
                                      Eigen::Matrix3d::Identity(),
                                      Eigen::Vector3d::Zero(),
                                      Eigen::Vector3d::Zero(),
                                      Eigen::Matrix3d::Identity(),
                                      scaled,
                                      prior);
  ASSERT_EQ(step_scaled.outcome, WheelOutcome::kUpdate);
  ASSERT_TRUE(step_scaled.measurement.has_value());
  EXPECT_DOUBLE_EQ(step_scaled.measurement->z(0), 1.09);
  EXPECT_NEAR(step_scaled.measurement->noise.R(0, 0), 1.09 * 1.09 * 0.01, 1e-15);
  const double expected_gain = 0.01 / (0.01 + 1.09 * 1.09 * 0.01);
  EXPECT_NEAR(expected_gain, 0.4570175037703943, 1e-15);
  const double expected_posterior = (1.0 - expected_gain) * 0.01;
  EXPECT_NEAR(expected_posterior, 0.005429824962296056, 1e-15);

  // Bounded non-zero k * phi scales message variance and endpoint excess by a^2 without scaling gyro/lever terms.
  WheelSpeedInput multi;
  multi.configure(true, 0.075, 0.05);
  addTwistAt(multi, kEpochNs + 20000000, 0.8);
  addVariancesAt(multi, kEpochNs + 20000000, 0.01, kUnobserved);
  addTwistAt(multi, kEpochNs + 60000000, 1.0);
  addVariancesAt(multi, kEpochNs + 60000000, 0.01, kUnobserved);
  multi.recordImu(kScanEnd, 0.2 * fast_lio::kSlipGravity);
  WheelModelParams with_slip = scaled;
  with_slip.slip_k = 0.5;
  with_slip.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  with_slip.sigma_lever = 0.04;
  const auto ep = endpointAt(Eigen::Vector3d(0.0, 1.0, 0.0), Eigen::Vector3d::Constant(1e-4));
  const auto step_slip = multi.step(multi.read(kScanBegin, kScanEnd),
                                    kScanEnd,
                                    ep,
                                    Eigen::Matrix3d::Identity(),
                                    Eigen::Vector3d::Zero(),
                                    Eigen::Vector3d::Zero(),
                                    Eigen::Matrix3d::Identity(),
                                    with_slip,
                                    prior);
  ASSERT_EQ(step_slip.outcome, WheelOutcome::kUpdate);
  ASSERT_TRUE(step_slip.measurement.has_value());
  const double a = 1.09 / (1.0 + 0.5 * 0.2);
  const auto & fit = *step_slip.ring.fit;
  const double expected_fit_vx =
    std::max(a * a * fit.sample_max_vx, 0.075 * 0.075) + a * a * (fit.endpoint_bound_vx - fit.sample_max_vx);
  EXPECT_NEAR(step_slip.measurement->noise.fit_vx, expected_fit_vx, 1e-15);
  EXPECT_NEAR(step_slip.measurement->noise.R(0, 0),
              expected_fit_vx + 0.04 * 0.04 + step_slip.measurement->noise.gyro(0, 0),
              1e-15);
}

TEST(WheelMeasurementModel, LeverUncertaintyCoversActiveVerticalRowUnderPitchAndRoll)
{
  // W419-2: +/-delta_r lever error under pitch rate omega=(0,1,0) produces +/-0.04 m/s vertical velocity error
  // (second moment 0.0016 (m/s)^2), which active R_zz must cover regardless of lateral marker or wheel-to-IMU rotation.
  WheelModelParams params;
  params.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  params.sigma_lever = 0.04;
  params.sigma_vz = 0.20;
  const WheelFit unobserved = singleFit(0.8, 0.01, kUnobserved);
  const WheelFit observed = singleFit(0.8, 0.01, 0.0025);
  for (const double angle : {0.0, 0.35}) {
    const Eigen::Matrix3d R_robot_to_imu =
      Eigen::AngleAxisd(angle, Eigen::Vector3d(1.0, 2.0, -1.0).normalized()).toRotationMatrix();
    for (const Eigen::Vector3d & omega_wheel : {Eigen::Vector3d(0.0, 1.0, 0.0), Eigen::Vector3d(1.5, -0.5, 0.25)}) {
      const Eigen::Vector3d omega_imu = R_robot_to_imu * omega_wheel;
      const Eigen::Matrix3d C_lever_exact = params.sigma_lever * params.sigma_lever * R_robot_to_imu.transpose() *
                                            skew(omega_imu) * skew(omega_imu).transpose() * R_robot_to_imu;
      for (const WheelFit * fit : {&unobserved, &observed}) {
        const auto m = wheelMeasurement(*fit,
                                        std::nullopt,
                                        Eigen::Matrix3d::Identity(),
                                        Eigen::Vector3d(0.8, 0.0, 0.0),
                                        Eigen::Vector3d::Zero(),
                                        endpointAt(omega_imu, Eigen::Vector3d::Zero()),
                                        R_robot_to_imu,
                                        params);
        ASSERT_TRUE(m.has_value());
        const double z_budget = m->noise.R(2, 2) - params.sigma_vz * params.sigma_vz;
        EXPECT_NEAR(z_budget, omega_imu.squaredNorm() * params.sigma_lever * params.sigma_lever, 1e-15);
        EXPECT_GE(z_budget + 1e-15, C_lever_exact(2, 2));
      }
    }
  }
}
