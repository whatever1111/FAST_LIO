#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gravity_align_kinematics.hpp"
#include "imu_tilt_reference.hpp"
#include "stationary_gravity_rows.hpp"

using fast_lio::ImuTiltLegEdge;
using fast_lio::ImuTiltReference;
using fast_lio::ImuTiltReferenceParams;
using fast_lio::ImuTiltWindowRejection;
using fast_lio::kLegEdgeMinSamples;
using fast_lio::leanOfAcceleration;
using fast_lio::legEdgeForwardVariance;
using fast_lio::LegEdgeModel;
using fast_lio::legEdgeValid;
using fast_lio::legEdgeVelocity;
using fast_lio::legSpecificForceEdge;
using fast_lio::LevellingWindowScan;
using fast_lio::LinearAccelerationTerm;
using fast_lio::linearAccelerationTerm;

namespace
{
constexpr double kG = 9.81;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int kImuHz = 200;
constexpr double kDt = 1.0 / kImuHz;
const Eigen::Vector3d kDown(0.0, 0.0, -1.0);
const Eigen::Vector3d kAccel(0.0, 0.0, kG);
const Eigen::Vector3d kZero = Eigen::Vector3d::Zero();

ImuTiltReferenceParams tiltParams()
{
  ImuTiltReferenceParams params;
  params.window_s = 1.0;
  params.gyr_cov = 0.0015636343949698187;
  params.b_gyr_cov = 3.564031869636761e-05;
  params.noise_static = 0.008;
  params.noise_moving = 0.045;
  params.motion_init_sigma = 8.0 * M_PI / 180.0;
  params.gravity_raw = kG;
  params.mag_ref = kG;
  params.vel_sigma_scale = 1.0;
  return params;
}

ImuTiltLegEdge legEdge(double speed, bool valid = true)
{
  return {Eigen::Vector3d(speed, 0.0, 0.0), 0.15 * 0.15, valid, true};
}

double angle(const Eigen::Vector3d & lhs, const Eigen::Vector3d & rhs)
{
  return std::atan2(lhs.cross(rhs).norm(), lhs.dot(rhs));
}

// Where the stationary alignment's unknowns stand in the filter's tangent.
constexpr int kRotation = decltype(state_ikfom::rot)::IDX;
constexpr int kAccelBias = decltype(state_ikfom::ba)::IDX;
constexpr int kGravity = decltype(state_ikfom::grav)::IDX;

state_ikfom
restState(const Eigen::Matrix3d & body_to_world, const Eigen::Vector3d & gravity, const Eigen::Vector3d & bias)
{
  state_ikfom state;
  state.rot = SO3(Eigen::Quaterniond(body_to_world));
  state.grav = S2(gravity);
  state.ba = bias;
  return state;
}

// What the accelerometer of a body at rest reads, as a direction: that of b_a − Rᵀg.
Eigen::Vector3d restReading(const state_ikfom & state)
{
  const Eigen::Vector3d bias = state.ba;
  return (bias - state.rot.toRotationMatrix().transpose() * state.grav.get_vect()).normalized();
}

// A gravity no axis of the world is along, so that the basis of its tangent plane is a general one.
Eigen::Vector3d leaningGravity()
{
  return Eigen::AngleAxisd(0.07, Eigen::Vector3d(1.0, -2.0, 0.0).normalized()) *
         Eigen::Vector3d(0.0, 0.0, -fast_lio::G_m_s2);
}

Eigen::Matrix3d leaningAttitude()
{
  return (Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(-0.18, Eigen::Vector3d::UnitX()) *
          Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitY()))
    .toRotationMatrix();
}

LevellingWindowScan scan(double t_start, double t_end, const Eigen::Vector3d & v_start, const Eigen::Vector3d & v_end)
{
  LevellingWindowScan s;
  s.t_start = t_start;
  s.t_end = t_end;
  s.v_start = v_start;
  s.v_end = v_end;
  return s;
}
}  // namespace

TEST(ImuTiltReference, LevelStationaryFor100SecondsPreservesQuaternionBytes)
{
  ImuTiltReference tilt;
  tilt.initialise(kAccel, kZero, true, tiltParams());
  ASSERT_TRUE(tilt.initialised());
  tilt.closeWindow({}, true, 0.0);
  for (int i = 1; i <= 100 * kImuHz; ++i) {
    tilt.propagate(kZero, kZero, kAccel, kDt);
    if (i % kImuHz == 0)
      tilt.closeWindow({}, true, i * kDt);
  }
  EXPECT_LE(angle(tilt.downBodyAt(100.0), kDown), 1e-12);
}

TEST(ImuTiltReference, PurePitchRotatesTheEntireForceSumIntoTheEndFrame)
{
  ImuTiltReference tilt;
  tilt.initialise(kAccel, kZero, true, tiltParams());
  tilt.closeWindow(legEdge(0.0), true, 0.0);
  const double rate = 10.0 * M_PI / 180.0;
  const Eigen::Vector3d gyro = rate * Eigen::Vector3d::UnitY();
  for (int i = 1; i <= kImuHz; ++i) {
    const double t = i * kDt;
    const Eigen::AngleAxisd world_to_body(-rate * t, Eigen::Vector3d::UnitY());
    tilt.propagate(gyro, gyro, world_to_body * kAccel, kDt);
    EXPECT_LE(angle(tilt.downBodyAt(t), world_to_body * kDown), 1e-6) << "sample " << i;
  }
  tilt.closeWindow(legEdge(0.0), false, 1.0);
  ASSERT_TRUE(tilt.diagnostics().updated);
  EXPECT_LE(tilt.diagnostics().residual_angle, 1e-6);
  const Eigen::AngleAxisd one_period_ahead(-rate * (1.0 + kDt), Eigen::Vector3d::UnitY());
  EXPECT_LE(angle(tilt.downBodyAt(1.0 + 5.0 * kDt), one_period_ahead * kDown), 1e-6);
}

TEST(ImuTiltReference, SustainedAccelerationUsesBothLegEdgesOrWithholdsWindow)
{
  const Eigen::Vector3d accel = kAccel + Eigen::Vector3d(0.5, 0.0, 0.0);
  for (int invalid_edge : {-1, 0, 1}) {
    SCOPED_TRACE(invalid_edge);
    auto params = tiltParams();
    params.window_s = 2.0;
    ImuTiltReference tilt;
    tilt.initialise(kAccel, kZero, true, params);
    tilt.closeWindow(legEdge(0.4, invalid_edge != 0), false, 0.0);
    for (int i = 0; i < 2 * kImuHz; ++i)
      tilt.propagate(kZero, kZero, accel, kDt);
    tilt.closeWindow(legEdge(1.4, invalid_edge != 1), false, 2.0);
    const auto & diag = tilt.diagnostics();
    if (invalid_edge == -1) {
      ASSERT_TRUE(diag.updated);
      EXPECT_LE(diag.residual_angle, 1e-6);
    } else {
      EXPECT_FALSE(diag.updated);
      EXPECT_EQ(diag.rejection, ImuTiltWindowRejection::kLegEdge);
    }
    EXPECT_LE(angle(tilt.downBodyAt(2.0), kDown), 1e-6);
  }
}

TEST(ImuTiltReference, StraightTurnStraightUsesTheWholeForceWindow)
{
  constexpr double turnStart = 0.25;
  constexpr double turnDuration = 0.5;
  constexpr double peakRate = 1.2;
  constexpr double speed = 1.0;
  const double frequency = 2.0 * M_PI / turnDuration;
  const Eigen::Vector3d lever(0.3238, 0.0, 0.2793);
  const Eigen::Vector3d forward = speed * Eigen::Vector3d::UnitX();
  const auto params = tiltParams();

  const auto edge = [&](const Eigen::Vector3d & rate) {
    auto value = legEdge(speed);
    value.velocity = legEdgeVelocity(speed, Eigen::Matrix3d::Identity(), rate, lever);
    return value;
  };
  ImuTiltReference tilt;
  tilt.initialise(kAccel, kZero, true, params);
  tilt.closeWindow(edge(kZero), false, 0.0);
  Eigen::Vector3d ratePrev = kZero;
  for (int i = 1; i <= kImuHz; ++i) {
    const double phase = frequency * std::clamp(i * kDt - turnStart, 0.0, turnDuration);
    const Eigen::Vector3d rate = (0.5 * peakRate * (1.0 - std::cos(phase))) * Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d rateDot = (0.5 * peakRate * frequency * std::sin(phase)) * Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d imuVelocity = forward + rate.cross(lever);
    const Eigen::Vector3d accel = kAccel + rateDot.cross(lever) + rate.cross(imuVelocity);
    tilt.propagate(ratePrev, rate, accel, kDt);
    ratePrev = rate;
  }
  tilt.closeWindow(edge(ratePrev), false, params.window_s);
  const auto & diag = tilt.diagnostics();
  RecordProperty("residual_deg", std::to_string(diag.residual_angle * 180.0 / M_PI));
  RecordProperty("window_samples", diag.samples);
  ASSERT_TRUE(diag.updated);

  // d(R v_imu)/dt is the world acceleration. Translation is constant on the
  // straight segments. During the turn, differentiate R*(omega x v_imu + omega_dot x lever)
  // to bound the jerk and thus the right-endpoint rule error in the mean force.
  const double radius = lever.head<2>().norm();
  const double rateSlope = 0.5 * peakRate * frequency;
  const double rateCurvature = rateSlope * frequency;
  const double maxSpeed = speed + peakRate * radius;
  const double maxAcceleration = peakRate * maxSpeed + rateSlope * radius;
  const double maxJerk =
    peakRate * maxAcceleration + rateSlope * (maxSpeed + peakRate * radius) + rateCurvature * radius;
  const double quadratureError = 0.5 * kDt * maxJerk * turnDuration / params.window_s;
  // Trapezoidal yaw integration bounds the rotation error of both the
  // acceleration samples and the starting leg edge. Yaw leaves gravity unchanged.
  const double yawError = params.window_s * kDt * kDt * rateCurvature / 12.0;
  const double forceError = quadratureError + yawError * (maxAcceleration + speed / params.window_s);
  const double angleBound = std::atan2(forceError, kG);
  RecordProperty("angle_bound_deg", std::to_string(angleBound * 180.0 / M_PI));
  EXPECT_LE(diag.residual_angle, angleBound);
}

TEST(ImuTiltReference, EstimatesPostInitialisationHorizontalGyroBias)
{
  const auto params = tiltParams();
  const double bias = 100.0 * M_PI / (180.0 * 3600.0);
  const double rc = params.noise_static * params.noise_static * params.window_s;
  const double k1 = std::sqrt(params.gyr_cov * kDt / rc + 2.0 * std::sqrt(params.b_gyr_cov * kDt / rc));
  const Eigen::Vector3d rate(bias, 0.0, 0.0);
  ImuTiltReference tilt;
  tilt.initialise(kAccel, kZero, true, params);
  tilt.closeWindow({}, true, 0.0);
  double peak = 0.0;
  for (int i = 1; i <= 50 * kImuHz; ++i) {
    tilt.propagate(i == 1 ? kZero : rate, rate, kAccel, kDt);
    const double t = i * kDt;
    peak = std::max(peak, angle(tilt.downBodyAt(t), kDown));
    if (i % kImuHz == 0) {
      tilt.closeWindow({}, true, t);
      ASSERT_TRUE(tilt.diagnostics().updated);
      peak = std::max(peak, angle(tilt.downBodyAt(t), kDown));
    }
  }
  EXPECT_LE(peak, bias / k1);
  EXPECT_LE(std::abs(tilt.bias().x() - bias), 3.0 * std::sqrt(tilt.covarianceDiagonal()(3)));
}

TEST(ImuTiltReference, NonOverlappingWindowsCountEachSampleOnce)
{
  constexpr double duration = 3.5;
  const auto params = tiltParams();
  ImuTiltReference tilt;
  tilt.initialise(kAccel, kZero, true, params);
  tilt.closeWindow({}, true, 0.0);
  int windows = 0;
  int samples = 0;
  for (int i = 1; i <= duration * kImuHz; ++i) {
    tilt.propagate(kZero, kZero, kAccel, kDt);
    if (i % (kImuHz / 10) != 0)
      continue;
    tilt.closeWindow({}, true, i * kDt);
    const auto & diag = tilt.diagnostics();
    if (diag.windows > windows) {
      ASSERT_TRUE(diag.updated);
      EXPECT_EQ(diag.samples, kImuHz);
      samples += diag.samples;
      ++windows;
    }
  }
  EXPECT_EQ(windows, static_cast<int>(std::floor(duration / params.window_s)));
  EXPECT_EQ(samples, windows * kImuHz);
}

TEST(ImuTiltReference, HorizontalAccelerometerBiasKeepsItsPhysicalTiltFloor)
{
  const Eigen::Vector3d accel = kAccel + Eigen::Vector3d(kG * 1e-3, 0.0, 0.0);
  ImuTiltReference tilt;
  tilt.initialise(kAccel, kZero, true, tiltParams());
  tilt.closeWindow({}, true, 0.0);
  for (int i = 1; i <= 60 * kImuHz; ++i) {
    tilt.propagate(kZero, kZero, accel, kDt);
    if (i % kImuHz == 0)
      tilt.closeWindow({}, true, i * kDt);
  }
  ASSERT_TRUE(tilt.diagnostics().updated);
  const double error = angle(tilt.downBodyAt(60.0), kDown);
  EXPECT_GE(error, 0.9e-3);
  EXPECT_LE(error, 1.1e-3);
}

// The stationary alignment predicts the reading itself, whatever the bias in it, and its rows are that reading's
// derivative over the filter's own boxplus: a right perturbation of the attitude, a step of the bias, a step
// along the gravity's tangent basis where the gravity stands. Nothing else in the state moves the reading.
TEST(StationaryGravityRows, AreTheReadingsDerivativeOverTheFiltersTangent)
{
  for (const Eigen::Vector3d & bias :
       {kZero, Eigen::Vector3d(0.04, -0.02, 0.0), Eigen::Vector3d(0.0, 0.0, 0.05), Eigen::Vector3d(0.3, -0.2, 0.5)}) {
    const state_ikfom state = restState(leaningAttitude(), leaningGravity(), bias);
    const fast_lio::StationaryGravityRows rows = fast_lio::stationaryGravityRows(state);
    EXPECT_LE((rows.predicted - restReading(state)).norm(), 1e-15);
    // Central differences: the step's square bounds what they leave out, the reading's rounding over the step
    // what they add.
    constexpr double step = 1e-5;
    for (int column = 0; column < state_ikfom::DOF; ++column) {
      Eigen::Matrix<double, state_ikfom::DOF, 1> delta = Eigen::Matrix<double, state_ikfom::DOF, 1>::Zero();
      delta(column) = step;
      state_ikfom ahead = state;
      state_ikfom behind = state;
      ahead.boxplus(delta);
      behind.boxplus(delta, -1.0);
      const Eigen::Vector3d numeric = (restReading(ahead) - restReading(behind)) / (2.0 * step);
      EXPECT_LE((rows.jacobian.col(column) - numeric).lpNorm<Eigen::Infinity>(), 10.0 * step * step)
        << "column " << column << " with the bias " << bias.transpose();
    }
  }
}

// Heading is not in the reading and neither is the bias along it: the attitude's block annihilates the vertical
// as the body sees it, the bias's block the reading's own direction, and two directions are left of each.
TEST(StationaryGravityRows, HeadingAndTheBiasAlongTheReadingAreNotMeasured)
{
  const state_ikfom state = restState(leaningAttitude(), leaningGravity(), Eigen::Vector3d(0.3, -0.2, 0.5));
  const fast_lio::StationaryGravityRows rows = fast_lio::stationaryGravityRows(state);
  const Eigen::Matrix3d attitude = rows.jacobian.block<3, 3>(0, kRotation);
  const Eigen::Matrix3d of_bias = rows.jacobian.block<3, 3>(0, kAccelBias);
  const Eigen::Vector3d vertical_body = -(leaningAttitude().transpose() * leaningGravity()).normalized();
  EXPECT_LE((attitude * vertical_body).norm(), 1e-14);
  EXPECT_LE((of_bias * rows.predicted).norm(), 1e-14);
  EXPECT_GT(angle(vertical_body, rows.predicted), 1e-2) << "the bias turned the reading off the vertical";
  for (const Eigen::Matrix3d & block : {attitude, of_bias}) {
    Eigen::FullPivLU<Eigen::Matrix3d> rank(block);
    rank.setThreshold(1e-12);
    EXPECT_EQ(rank.rank(), 2);
  }
}

// One window in one attitude gives two numbers: the tilt, the bias across the vertical and the gravity's
// direction are one unknown there. A turn about the vertical tells the bias from the tilt, a quarter turn or a
// half. The attitude and the gravity turned together change no reading in any attitude: what tilts the frame
// is not measured, and the odometry frame's definition settles it instead (seed_frame_covariance.hpp).
TEST(StationaryGravityRows, ATurnSeparatesTheBiasButNothingSeparatesTheFramesTilt)
{
  const Eigen::Vector3d gravity = leaningGravity();
  const Eigen::Vector3d bias(0.03, -0.02, 0.05);
  // The unknowns as the world sees them: a rotation of the attitude about world axes, the bias, the gravity.
  const auto unknowns = [&](double yaw) {
    const Eigen::Matrix3d body_to_world = Eigen::AngleAxisd(yaw, -gravity.normalized()) * leaningAttitude();
    const fast_lio::StationaryGravityRows rows =
      fast_lio::stationaryGravityRows(restState(body_to_world, gravity, bias));
    Eigen::Matrix<double, 3, 8> h;
    h.leftCols<3>() = rows.jacobian.block<3, 3>(0, kRotation) * body_to_world.transpose();
    h.middleCols<3>(3) = rows.jacobian.block<3, 3>(0, kAccelBias);
    h.rightCols<2>() = rows.jacobian.block<3, 2>(0, kGravity);
    return h;
  };
  const Eigen::Matrix<double, 3, 8> parked = unknowns(0.0);
  Eigen::FullPivLU<Eigen::Matrix<double, 3, 8>> parked_rank(parked);
  parked_rank.setThreshold(1e-12);
  EXPECT_EQ(parked_rank.rank(), 2);

  S2 at(gravity);
  Eigen::Matrix<double, 3, 2> basis;
  at.S2_Bx(basis);
  for (const double turn : {M_PI / 2.0, M_PI}) {
    Eigen::Matrix<double, 6, 8> both;
    both.topRows<3>() = parked;
    both.bottomRows<3>() = unknowns(turn);
    Eigen::FullPivLU<Eigen::Matrix<double, 6, 8>> turned_rank(both);
    turned_rank.setThreshold(1e-12);
    EXPECT_EQ(turned_rank.rank(), 4) << "turn " << turn;
    for (int axis = 0; axis < 3; ++axis) {
      Eigen::Matrix<double, 8, 1> together = Eigen::Matrix<double, 8, 1>::Zero();
      together.head<3>() = Eigen::Vector3d::Unit(axis);
      together.tail<2>() = basis.transpose() * Eigen::Vector3d::Unit(axis);
      EXPECT_LE((both * together).norm(), 1e-13) << "turn " << turn << ", axis " << axis;
    }
  }
}

// A levelling turns the attitude until the vertical it predicts is the measured one, so the attitude keeps what
// tilted the measurement. The tilt a biased mean leaves is the one levelledTilt() describes, and over that
// covariance the same levelling measures nothing but the mean's own error: at rest in one attitude, tilt and
// accelerometer bias are one unknown.
TEST(GravityAlignKinematics, ALevelledAttitudeKeepsTheTiltOfItsBiasAndALevellingSeesNoneOfIt)
{
  const Eigen::Vector3d up = Eigen::Vector3d(0.25, -0.11, 0.96).normalized();
  const Eigen::Vector3d bias(0.03, -0.02, 0.05);
  // The levelled attitude's vertical is the measured one; Exp(tilt) carries it to the true attitude's.
  const Eigen::Vector3d levelled_up = (kG * up + bias).normalized();
  const Eigen::AngleAxisd turn(Eigen::Quaterniond::FromTwoVectors(up, levelled_up));
  const Eigen::Vector3d tilt = turn.angle() * turn.axis();
  EXPECT_GT(tilt.norm(), 1e-3);
  EXPECT_LT((tilt - up.cross(bias) / kG).norm(), 2.0 * bias.squaredNorm() / (kG * kG));

  constexpr double kBiasVariance = 1e-3;
  // The alignment's rows at the levelled attitude, the one whose vertical the body sees along `up`.
  const Eigen::Matrix3d levelled = Eigen::Quaterniond::FromTwoVectors(up, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const fast_lio::StationaryGravityRows rows =
    fast_lio::stationaryGravityRows(restState(levelled, Eigen::Vector3d(0.0, 0.0, -kG), kZero));
  const Eigen::Matrix3d attitude = rows.jacobian.block<3, 3>(0, kRotation);
  const Eigen::Matrix3d of_bias = rows.jacobian.block<3, 3>(0, kAccelBias);
  const auto innovation = [&](const fast_lio::LevelledTilt & left) {
    const Eigen::Matrix3d cross = attitude * left.tilt_bias * of_bias.transpose();
    return Eigen::Matrix3d(attitude * left.tilt * attitude.transpose() + cross + cross.transpose() +
                           kBiasVariance * of_bias * of_bias.transpose());
  };
  const fast_lio::LevelledTilt of_the_bias = fast_lio::levelledTilt(up, kBiasVariance, Eigen::Vector3d::Zero(), kG);
  EXPECT_NEAR(of_the_bias.tilt.trace(), 2.0 * kBiasVariance / (kG * kG), 1e-18);
  EXPECT_LT((of_the_bias.tilt * up).norm(), 1e-18) << "rotation about the vertical is not in it";
  EXPECT_LT(innovation(of_the_bias).cwiseAbs().maxCoeff(), 1e-18);

  const Eigen::Vector3d mean_variance(4e-6, 9e-6, 1e-6);
  const Eigen::Matrix3d across = Eigen::Matrix3d::Identity() - up * up.transpose();
  const Eigen::Matrix3d of_the_mean = across * mean_variance.asDiagonal() * across;
  const fast_lio::LevelledTilt with_the_mean = fast_lio::levelledTilt(up, kBiasVariance, mean_variance, kG);
  EXPECT_LT((innovation(with_the_mean) - of_the_mean).cwiseAbs().maxCoeff(), 1e-18);
}

// ── The case this header exists for ──────────────────────────────────────────
// m20 0826 131 s: the dog walks into a doorway at 0.86 m/s and stops inside the
// 1 s window. The window mean of the specific force then leans 5° forward, which
// the prior took as roll/pitch. The term recovers the −0.86 m/s² that explains it.
TEST(GravityAlignKinematics, DoorwayStopIsRecoveredFromTheVelocityEdges)
{
  const auto oldest = scan(100.0, 100.1, {0.86, 0.0, 0.0}, {0.80, 0.0, 0.0});
  const auto newest = scan(100.9, 101.0, {0.05, 0.0, 0.0}, {0.0, 0.0, 0.0});
  const LinearAccelerationTerm t = linearAccelerationTerm(oldest, newest, kG, 0.0);
  ASSERT_TRUE(t.valid);
  EXPECT_NEAR(t.span, 1.0, 1e-12);
  EXPECT_NEAR(t.accel.x(), -0.86, 1e-12);
  EXPECT_NEAR(t.accel.y(), 0.0, 1e-12);
  EXPECT_NEAR(t.accel.z(), 0.0, 1e-12);
  EXPECT_NEAR(leanOfAcceleration(t.accel, kG) * 180.0 / M_PI, 5.01, 0.01);
  EXPECT_DOUBLE_EQ(t.sigma, 0.0);  // scale 0: the sigma term is off
}

// Only the two edges matter: the middle scans' velocities are irrelevant to the
// window mean of dv/dt (fundamental theorem of calculus), and a constant body
// velocity through a turn contributes nothing — that part is the ω×v term.
TEST(GravityAlignKinematics, ConstantBodyVelocityThroughATurnIsZero)
{
  const Eigen::Vector3d v(1.2, 0.0, 0.0);
  const auto oldest = scan(0.0, 0.1, v, v);
  const auto newest = scan(0.9, 1.0, v, v);
  const LinearAccelerationTerm t = linearAccelerationTerm(oldest, newest, kG, 1.0);
  ASSERT_TRUE(t.valid);
  EXPECT_NEAR(t.accel.norm(), 0.0, 1e-15);
}

// An edge without a velocity measurement has no derivative. Either edge's flag
// withholds the term.
TEST(GravityAlignKinematics, AnEdgeWithoutAVelocityWithholdsTheTerm)
{
  const auto oldest = scan(0.0, 0.1, {0.5, 0.0, 0.0}, {0.5, 0.0, 0.0});
  const auto newest = scan(0.9, 1.0, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
  EXPECT_TRUE(linearAccelerationTerm(oldest, newest, kG, 1.0).valid);
  auto o = oldest;
  o.velocity_overwritten = true;
  EXPECT_FALSE(linearAccelerationTerm(o, newest, kG, 1.0).valid);
  auto n = newest;
  n.velocity_overwritten = true;
  EXPECT_FALSE(linearAccelerationTerm(oldest, n, kG, 1.0).valid);
}

TEST(GravityAlignKinematics, SigmaComesFromTheEdgeCovariancesOverTheSpan)
{
  auto oldest = scan(0.0, 0.1, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
  auto newest = scan(0.9, 1.0, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
  oldest.var_start = 0.01;  // (0.1 m/s)² per edge
  newest.var_end = 0.01;
  const LinearAccelerationTerm t = linearAccelerationTerm(oldest, newest, kG, 1.0);
  ASSERT_TRUE(t.valid);
  EXPECT_NEAR(t.sigma, std::sqrt(0.02) / kG, 1e-12);  // 0.0144 rad ≈ 0.83°
  // the scale multiplies, a longer span divides
  EXPECT_NEAR(linearAccelerationTerm(oldest, newest, kG, 2.0).sigma, 2.0 * std::sqrt(0.02) / kG, 1e-12);
  auto longer = newest;
  longer.t_end = 2.0;
  EXPECT_NEAR(linearAccelerationTerm(oldest, longer, kG, 1.0).sigma, std::sqrt(0.02) / (2.0 * kG), 1e-12);
  // a negative covariance trace (numerical) counts as zero, never as imaginary
  oldest.var_start = -1e-9;
  EXPECT_NEAR(linearAccelerationTerm(oldest, newest, kG, 1.0).sigma, std::sqrt(0.01) / kG, 1e-12);
}

TEST(GravityAlignKinematics, DegenerateInputsAreInvalidNotWild)
{
  const auto ok_old = scan(0.0, 0.1, {0.3, 0.0, 0.0}, {0.3, 0.0, 0.0});
  const auto ok_new = scan(0.9, 1.0, {0.4, 0.0, 0.0}, {0.4, 0.0, 0.0});
  EXPECT_TRUE(linearAccelerationTerm(ok_old, ok_new, kG, 1.0).valid);
  // zero or negative span (clock went backwards, or the same scan passed twice)
  EXPECT_FALSE(linearAccelerationTerm(ok_new, ok_old, kG, 1.0).valid);
  auto same = ok_old;
  same.t_end = same.t_start;
  EXPECT_FALSE(linearAccelerationTerm(same, same, kG, 1.0).valid);
  // non-finite velocity, gravity, covariance or scale
  auto nan_v = ok_new;
  nan_v.v_end = Eigen::Vector3d(kNaN, 0.0, 0.0);
  EXPECT_FALSE(linearAccelerationTerm(ok_old, nan_v, kG, 1.0).valid);
  EXPECT_FALSE(linearAccelerationTerm(ok_old, ok_new, kNaN, 1.0).valid);
  EXPECT_FALSE(linearAccelerationTerm(ok_old, ok_new, 0.0, 1.0).valid);
  EXPECT_FALSE(linearAccelerationTerm(ok_old, ok_new, kG, kNaN).valid);
  EXPECT_FALSE(linearAccelerationTerm(ok_old, ok_new, kG, -1.0).valid);
  auto nan_var = ok_old;
  nan_var.var_start = kNaN;
  EXPECT_FALSE(linearAccelerationTerm(nan_var, ok_new, kG, 1.0).valid);
  // an invalid term carries no acceleration at all
  const LinearAccelerationTerm t = linearAccelerationTerm(ok_new, ok_old, kG, 1.0);
  EXPECT_DOUBLE_EQ(t.accel.norm(), 0.0);
  EXPECT_DOUBLE_EQ(t.sigma, 0.0);
}

TEST(GravityAlignKinematics, LeanOfAccelerationUsesTheHorizontalPartOnly)
{
  EXPECT_NEAR(leanOfAcceleration({kG, 0.0, 0.0}, kG), M_PI / 4.0, 1e-12);
  EXPECT_NEAR(leanOfAcceleration({0.0, 0.0, 3.0}, kG), 0.0, 1e-12);
  EXPECT_DOUBLE_EQ(leanOfAcceleration({1.0, 0.0, 0.0}, 0.0), 0.0);
  EXPECT_DOUBLE_EQ(leanOfAcceleration({kNaN, 0.0, 0.0}, kG), 0.0);
}

// ── Leg-odometry edges ───────────────────────────────────────────────────────
// m20: the legs measure the dog centre, the IMU sits 0.254 m ahead and 0.279 m
// above it (FP_POI→FP_VRTK). A body pitching at ω_y moves the IMU point along x
// and z relative to the centre; the edge velocity must carry that.
TEST(GravityAlignKinematics, LegEdgeVelocityCarriesTheLeverArm)
{
  const Eigen::Vector3d r(0.2538, 0.0, 0.2793);
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d v0 = legEdgeVelocity(1.0, I, Eigen::Vector3d::Zero(), r);
  EXPECT_NEAR((v0 - Eigen::Vector3d(1.0, 0.0, 0.0)).norm(), 0.0, 1e-15);
  const Eigen::Vector3d v1 = legEdgeVelocity(1.0, I, Eigen::Vector3d(0.0, 0.5, 0.0), r);
  // ω×r with ω = 0.5 about y: (0.5·0.2793, 0, −0.5·0.2538)
  EXPECT_NEAR(v1.x(), 1.0 + 0.5 * 0.2793, 1e-12);
  EXPECT_NEAR(v1.y(), 0.0, 1e-12);
  EXPECT_NEAR(v1.z(), -0.5 * 0.2538, 1e-12);
  // a yawed robot→IMU mounting rotates the forward speed into the IMU axes
  Eigen::Matrix3d Rz;
  Rz << 0, -1, 0, 1, 0, 0, 0, 0, 1;
  const Eigen::Vector3d v2 = legEdgeVelocity(0.8, Rz, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  EXPECT_NEAR(v2.x(), 0.0, 1e-12);
  EXPECT_NEAR(v2.y(), 0.8, 1e-12);
}

// A leg edge is usable on enough samples and a finite speed. A speed of zero is a measurement like any other.
TEST(GravityAlignKinematics, ALegEdgeNeedsSamplesAndAFiniteSpeedOnly)
{
  EXPECT_TRUE(legEdgeValid(10, 0.86));
  EXPECT_TRUE(legEdgeValid(10, 0.0));
  EXPECT_TRUE(legEdgeValid(kLegEdgeMinSamples, -0.3));
  EXPECT_FALSE(legEdgeValid(kLegEdgeMinSamples - 1, 0.86));
  EXPECT_FALSE(legEdgeValid(10, kNaN));
  EXPECT_FALSE(legEdgeValid(10, std::numeric_limits<double>::infinity()));
}

// The fitted forward speed's variance at the edge: with the bridge's own variances, the fit's endpoint bound; without
// them, the scatter about the fitted line, unbiased over the fit's free samples, through the endpoint's coefficients.
// The speed's scale and slip correction scales both.
TEST(GravityAlignKinematics, ALegEdgesForwardVarianceIsTheBridgesBoundOrTheFitsOwnScatter)
{
  fast_lio::WheelFit fit;
  fit.samples = 10;
  fit.fit_order = 1;
  fit.residual_rms = 0.02;
  fit.c_l1 = 1.6;
  fit.endpoint_bound_vx = 3e-4;
  constexpr double kGain = 1.04;
  EXPECT_DOUBLE_EQ(legEdgeForwardVariance(fit, kGain, true), kGain * kGain * 3e-4);
  // Ten samples and two unknowns leave eight free samples; a constant fit leaves nine.
  const double line = kGain * kGain * 1.6 * 1.6 * 0.02 * 0.02;
  EXPECT_NEAR(legEdgeForwardVariance(fit, kGain, false), line * 10.0 / 8.0, 1e-18);
  fit.fit_order = 0;
  EXPECT_NEAR(legEdgeForwardVariance(fit, kGain, false), line * 10.0 / 9.0, 1e-18);
}

// The edge's velocity is the legs' speed and the rate about the lever at the scan's end. Every error of it to first
// order has one place: the legs' own error at this edge and the body's oscillation within the scan in `covariance`,
// the gyro endpoint's error (through the lever) in `gyro_end_cov`, and the lever's, the mounting rotation's and the
// part of the legs' declared sigma beyond the edge's own (a bias common to a window) in structure(). Together they
// are the covariance central differences of the velocity give over each input, with each axis of the legs' velocity
// at its declared sigma; the gyro bias estimate's error is the filter's and stays out.
TEST(GravityAlignKinematics, ALegEdgeCarriesEveryErrorOfItsVelocityToFirstOrderEachInOnePlace)
{
  // the legs' velocity error (forward, lateral, vertical), the rate's, the lever's, the mounting turn
  using Inputs = Eigen::Matrix<double, 12, 1>;
  fast_lio::WheelFit fit;
  fit.v = 0.9;
  fit.samples = 10;
  fit.fit_order = 1;
  fit.residual_rms = 0.02;
  fit.c_l1 = 1.6;
  fit.endpoint_bound_vx = 3e-4;
  fit.endpoint_bound_lat = 5e-4;
  fit.lateral_observed = true;
  fast_lio::WheelAngularEndpoint angular;
  angular.status = fast_lio::WheelAngularStatus::kValid;
  angular.raw = Eigen::Vector3d(0.05, 0.3, -0.4);
  angular.covariance = Eigen::Vector3d(2e-5, 3e-5, 1e-5).asDiagonal();
  const Eigen::Vector3d gyro_bias(0.002, -0.001, 0.003);
  Eigen::Matrix3d oscillation;
  oscillation << 4e-4, 1e-5, 0.0, 1e-5, 1e-4, 2e-5, 0.0, 2e-5, 9e-4;
  LegEdgeModel model;
  model.robot_to_imu = Eigen::AngleAxisd(-0.6955 * M_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
  model.lever_arm = Eigen::Vector3d(0.2538, 0.01, 0.2793);
  model.lever_sigma = 0.01;
  model.mount_sigma = 0.5 * M_PI / 180.0;
  model.edge_vel_sigma = 0.15;
  model.wheel_vel_sigma = Eigen::Vector3d(0.2, 0.1, 0.25);
  model.allow_zero_noise_model = false;
  constexpr double kGain = 1.04;
  const Eigen::Vector3d rate = angular.raw - gyro_bias;

  const auto velocity = [&](const Inputs & error) -> Eigen::Vector3d {
    const Eigen::Vector3d turn = error.tail<3>();
    const Eigen::Matrix3d mount = turn.norm() > 0.0
                                    ? Eigen::AngleAxisd(turn.norm(), turn.normalized()).toRotationMatrix()
                                    : Eigen::Matrix3d::Identity();
    return mount * model.robot_to_imu * (Eigen::Vector3d(kGain * fit.v, 0.0, 0.0) + error.head<3>()) +
           (rate + error.segment<3>(3)).cross(model.lever_arm + error.segment<3>(6));
  };
  constexpr double kStep = 1e-6;
  Eigen::Matrix<double, 3, 12> jacobian;
  for (int input = 0; input < 12; ++input) {
    const Inputs step = kStep * Inputs::Unit(input);
    jacobian.col(input) = (velocity(step) - velocity(-step)) / (2.0 * kStep);
  }
  const Eigen::Matrix3d lever = fast_lio::imu_step_detail::skew(model.lever_arm);
  // The differences' rounding, about 1e-10 of each derivative, bounds the agreement.
  constexpr double kDifferenceTolerance = 1e-8;
  EXPECT_LT((jacobian.middleCols<3>(3) + lever).cwiseAbs().maxCoeff(), kDifferenceTolerance);

  const double g_sq = kGain * kGain;
  for (const bool from_topic : {true, false}) {
    model.variances_from_topic = from_topic;
    // The edge's own error per axis of the legs' frame: the bridge's variance where it states one, else the edge's
    // sigma (no more than the axis's); the rest of the axis's declared sigma is common to a window.
    const Eigen::Vector3d own = from_topic
                                  ? Eigen::Vector3d(g_sq * fit.endpoint_bound_vx, fit.endpoint_bound_lat, 0.0225)
                                  : Eigen::Vector3d(g_sq * 0.0225, 0.01, 0.0225);
    const Eigen::Vector3d common =
      from_topic ? Eigen::Vector3d(0.0, 0.0, 0.2) : Eigen::Vector3d(kGain * std::sqrt(0.04 - 0.0225), 0.0, 0.2);
    Eigen::Matrix<double, 12, 12> errors = Eigen::Matrix<double, 12, 12>::Zero();
    errors.topLeftCorner<3, 3>() = (own + common.cwiseAbs2()).asDiagonal();
    errors.block<3, 3>(3, 3) = angular.covariance;
    errors.block<3, 3>(6, 6) = model.lever_sigma * model.lever_sigma * Eigen::Matrix3d::Identity();
    errors.block<3, 3>(9, 9) = model.mount_sigma * model.mount_sigma * Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d expected = jacobian * errors * jacobian.transpose() + oscillation;

    const fast_lio::SpecificForceEdge edge = legSpecificForceEdge(fit, angular, kGain, gyro_bias, oscillation, model);
    ASSERT_TRUE(edge.valid) << from_topic;
    EXPECT_LT((edge.velocity - velocity(Inputs::Zero())).norm(), 1e-15) << from_topic;
    const Eigen::Matrix3d own_imu = model.robot_to_imu * own.asDiagonal() * model.robot_to_imu.transpose();
    EXPECT_LT((edge.covariance - own_imu - oscillation).cwiseAbs().maxCoeff(), 1e-15) << from_topic;
    EXPECT_TRUE(edge.gyro_end_cov == angular.covariance) << from_topic;
    const Eigen::Matrix<double, 3, 9> structure = edge.structure();
    EXPECT_LT((structure.leftCols<3>() - model.lever_sigma * jacobian.middleCols<3>(6)).cwiseAbs().maxCoeff(),
              kDifferenceTolerance)
      << from_topic;
    EXPECT_LT((structure.middleCols<3>(3) - model.mount_sigma * jacobian.middleCols<3>(9)).cwiseAbs().maxCoeff(),
              kDifferenceTolerance)
      << from_topic;
    EXPECT_LT((structure.rightCols<3>() - model.robot_to_imu * common.asDiagonal()).cwiseAbs().maxCoeff(), 1e-15)
      << from_topic;
    const Eigen::Matrix3d total =
      edge.covariance + lever * edge.gyro_end_cov * lever.transpose() + structure * structure.transpose();
    EXPECT_LT((total - expected).cwiseAbs().maxCoeff(), kDifferenceTolerance * expected.cwiseAbs().maxCoeff())
      << from_topic;
  }

  EXPECT_FALSE(legSpecificForceEdge(std::nullopt, angular, kGain, gyro_bias, oscillation, model).valid);
  fast_lio::WheelFit sparse = fit;
  sparse.samples = kLegEdgeMinSamples - 1;
  EXPECT_FALSE(legSpecificForceEdge(sparse, angular, kGain, gyro_bias, oscillation, model).valid);
  fast_lio::WheelAngularEndpoint no_rate = angular;
  no_rate.status = fast_lio::WheelAngularStatus::kNoImu;
  EXPECT_FALSE(legSpecificForceEdge(fit, no_rate, kGain, gyro_bias, oscillation, model).valid);
  EXPECT_FALSE(legSpecificForceEdge(fit, angular, std::nullopt, gyro_bias, oscillation, model).valid);
}

// A run of identical speeds has no scatter, a body standing on its legs as much as one walking at a constant biased
// speed: without the bridge's variances the edge keeps its own sigma on every axis, and a model that declares no
// noise at all gives no edge.
TEST(GravityAlignKinematics, AFlatRunOfSpeedsKeepsTheEdgesSigmaAndNoDeclaredNoiseIsNoEdge)
{
  fast_lio::WheelAngularEndpoint angular;
  angular.status = fast_lio::WheelAngularStatus::kValid;
  angular.raw = Eigen::Vector3d::Zero();
  angular.covariance = Eigen::Matrix3d::Zero();
  LegEdgeModel model;
  model.edge_vel_sigma = 0.15;
  model.wheel_vel_sigma = Eigen::Vector3d(0.2, 0.2, 0.2);
  model.allow_zero_noise_model = false;
  for (const double speed : {0.8, 0.0}) {
    fast_lio::WheelFit fit;
    fit.v = speed;
    fit.samples = 10;
    fit.fit_order = 1;
    fit.c_l1 = 1.6;
    const fast_lio::SpecificForceEdge edge =
      legSpecificForceEdge(fit, angular, 1.0, kZero, Eigen::Matrix3d::Zero(), model);
    ASSERT_TRUE(edge.valid) << speed;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(edge.covariance, Eigen::EigenvaluesOnly);
    EXPECT_GE(eigen.eigenvalues().minCoeff(), 0.15 * 0.15 * (1.0 - 1e-15)) << speed;
  }
  fast_lio::WheelFit fit;
  fit.v = 0.8;
  fit.samples = 10;
  model.edge_vel_sigma = 0.0;
  model.wheel_vel_sigma.setZero();
  EXPECT_FALSE(legSpecificForceEdge(fit, angular, 1.0, kZero, Eigen::Matrix3d::Zero(), model).valid);
  model.allow_zero_noise_model = true;
  EXPECT_TRUE(legSpecificForceEdge(fit, angular, 1.0, kZero, Eigen::Matrix3d::Zero(), model).valid);
}

TEST(ImuTiltReference, UnevenSampleIntervalsPreserveZeroNetAccelerationVertical)
{
  // F2 (#461): (0,0.2] 0 @ 5ms, (0.2,0.5] +1 @ 5ms (60 samples), (0.5,0.8] -1 @ 10ms (30 samples),
  // (0.8,1.0] 0 @ 5ms. True integral of dv/dt is zero and both 0.2 s leg edges equal 1 m/s; sample-count
  // averaging falsely tilted by atan2(30/170, 9.81) = 1.030574 deg.
  ImuTiltReference tilt;
  tilt.initialise(kAccel, kZero, true, tiltParams());
  tilt.closeWindow(legEdge(1.0), false, 0.0);
  const auto feed = [&](int n, double dt, double ax) {
    const Eigen::Vector3d f(ax, 0.0, kG);
    for (int i = 0; i < n; ++i)
      tilt.propagate(kZero, kZero, f, dt);
  };
  feed(40, 0.005, 0.0);
  feed(60, 0.005, 1.0);
  feed(30, 0.010, -1.0);
  feed(40, 0.005, 0.0);
  tilt.closeWindow(legEdge(1.0), false, 1.0);
  ASSERT_TRUE(tilt.diagnostics().updated);
  EXPECT_LE(tilt.diagnostics().residual_angle, 1e-12);
  EXPECT_LE(angle(tilt.downBodyAt(1.0), kDown), 1e-12);
}

TEST(ImuTiltReference, InvalidationReanchorsBeyondOutlierThreshold)
{
  // F1 (#461): after an unobserved IMU gap invalidates the reference, the next valid stationary window re-anchors
  // even if the body turned > 30 deg (> 0.5 chord outlier gate) across the gap.
  ImuTiltReference tilt;
  tilt.initialise(kAccel, kZero, true, tiltParams(), 10.0);
  ASSERT_TRUE(tilt.initialised());
  tilt.invalidate();
  EXPECT_FALSE(tilt.initialised());
  EXPECT_TRUE(tilt.active());

  // Platform pitched 35 deg (2*sin(17.5 deg) = 0.601 > 0.5) while unobserved, then rests at the tilted attitude.
  const Eigen::Matrix3d world_to_tilted =
    Eigen::AngleAxisd(-35.0 * M_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const Eigen::Vector3d tilted_accel = world_to_tilted * kAccel;
  const Eigen::Vector3d expected_down = world_to_tilted * kDown;
  tilt.setLastSampleTime(12.1);
  tilt.closeWindow({}, true, 12.1);
  EXPECT_FALSE(tilt.initialised());
  for (int i = 1; i <= kImuHz; ++i)
    tilt.propagate(kZero, kZero, tilted_accel, kDt);
  tilt.closeWindow({}, true, 13.1);
  ASSERT_TRUE(tilt.initialised());
  ASSERT_TRUE(tilt.diagnostics().updated);
  EXPECT_EQ(tilt.diagnostics().rejection, ImuTiltWindowRejection::kNone);
  EXPECT_LE(angle(tilt.downBodyAt(13.1), expected_down), 1e-12);
}

TEST(ImuTiltReference, ScanBoundaryIntegrationAlignsForceAndLegVelocityHorizons)
{
  // B03 (#461 B2): scan window [10, 11] s with IMU every 1/32 s omitting t=11 (right lookahead at 11 + 1/32 s) and a
  // 1 m/s^2 horizontal pulse over [10.25, 10.75] (leg velocity 0.5 -> 1.0 m/s). Specific-force integration clipped to
  // [10, 11] s cancels the 0.5 / 1.0 m/s^2 leg difference instead of leaving a 1/62 m/s^2 pseudo tilt.
  ImuTiltReference tilt;
  const auto params = tiltParams();
  tilt.initialise(kAccel, kZero, true, params, 10.0);
  tilt.seedBoundarySample(10.0, {10.0, kZero, Eigen::Vector3d(0.0, 0.0, kG)});
  tilt.closeWindow(legEdge(0.5), false, 10.0);

  std::vector<fast_lio::ImuTiltSample> samples;
  constexpr double dt = 1.0 / 32.0;
  for (int k = 1; k <= 31; ++k) {
    const double t = 10.0 + k * dt;
    const double ax = (t > 10.25 + 1e-9 && t <= 10.75 + 1e-9) ? 1.0 : 0.0;
    // Piecewise-constant 1 m/s^2 over [10.25, 10.75] with exact step endpoints at 10.25 (0.5) and 10.75 (0.5) under
    // trapezoidal quadrature gives exact integral 0.5 m/s over [10.25, 10.75].
    const double sample_ax = (std::abs(t - 10.25) < 1e-9 || std::abs(t - 10.75) < 1e-9) ? 0.5 : ax;
    samples.push_back({t, kZero, Eigen::Vector3d(sample_ax, 0.0, kG)});
  }
  const fast_lio::ImuTiltSample after_end{11.0 + dt, kZero, Eigen::Vector3d(0.0, 0.0, kG)};
  tilt.propagateScan(11.0, samples, &after_end);
  tilt.closeWindow(legEdge(1.0), false, 11.0);
  ASSERT_TRUE(tilt.diagnostics().updated);
  EXPECT_EQ(tilt.diagnostics().samples, 31);
  EXPECT_LE(tilt.diagnostics().residual_angle, 1e-12);
  EXPECT_LE(angle(tilt.downBodyAt(11.0), kDown), 1e-12);

  // First moving window after invalidate() without seedBoundarySample still integrates [10, 10 + 1/32] s so the
  // specific-force horizon matches the [10, 11] s leg-velocity difference instead of leaving a 1/62 m/s^2 pseudo tilt.
  tilt.invalidate();
  tilt.closeWindow(legEdge(0.5), false, 10.0);
  tilt.propagateScan(11.0, samples, &after_end);
  tilt.closeWindow(legEdge(1.0), false, 11.0);
  ASSERT_TRUE(tilt.initialised());
  ASSERT_TRUE(tilt.diagnostics().updated);
  EXPECT_EQ(tilt.diagnostics().rejection, ImuTiltWindowRejection::kNone);
  EXPECT_LE(angle(tilt.downBodyAt(11.0), kDown), 1e-12);

  // Splitting one stationary IMU bracket [0, h] across a scan boundary preserves the same process-noise covariance as
  // propagating the unsplit bracket once.
  auto cov_params = params;
  cov_params.gyr_cov = 0.04;
  cov_params.b_gyr_cov = 0.0;
  constexpr double h = 0.02;
  const fast_lio::ImuTiltSample s0{0.0, kZero, Eigen::Vector3d(0.0, 0.0, kG)};
  const fast_lio::ImuTiltSample s1{h, kZero, Eigen::Vector3d(0.0, 0.0, kG)};
  ImuTiltReference unsplit, split;
  unsplit.initialise(kAccel, kZero, true, cov_params, 0.0);
  unsplit.seedBoundarySample(0.0, s0);
  unsplit.propagateScan(h, std::vector<fast_lio::ImuTiltSample>{s1});
  split.initialise(kAccel, kZero, true, cov_params, 0.0);
  split.seedBoundarySample(0.0, s0);
  split.propagateScan(0.5 * h, std::vector<fast_lio::ImuTiltSample>{}, &s1);
  split.propagateScan(h, std::vector<fast_lio::ImuTiltSample>{s1});
  EXPECT_LE((unsplit.covariance() - split.covariance()).lpNorm<Eigen::Infinity>(), 1e-15);
}

namespace
{
using fast_lio::ImuSpecificForceWindow;
using fast_lio::SpecificForceClosure;
using fast_lio::SpecificForceEdge;
using fast_lio::SpecificForceWindowParams;

// The gravity of the walks below, world frame.
const Eigen::Vector3d kWorldGravity(0.0, 0.0, -fast_lio::G_m_s2);
// The leg edges' velocity variance, (m/s)^2: the M20's lateral sigma of 0.15 m/s.
constexpr double kEdgeVariance = 0.15 * 0.15;
constexpr int kWindowSteps = kImuHz;  // one second

// A walk as the filter's steps take it: the attitude turns by the gyro's rate over each step, and the world velocity
// changes by the specific force turned by the step's midpoint attitude, gravity added. The readings are the ones
// that make that exact, so the trapezoid's error is in none of them: whatever the window leaves of the vertical is
// its own.
struct WindowWalk
{
  std::vector<Eigen::Vector3d> forces;                       // m/s^2, body frame, without bias
  Eigen::Vector3d rate = Eigen::Vector3d::Zero();            // rad/s, body frame
  Eigen::Matrix3d start_attitude;                            // body to world at the window's start
  Eigen::Matrix3d end_attitude;                              // body to world at the window's end
  Eigen::Vector3d start_velocity = Eigen::Vector3d::Zero();  // the IMU point's, body frame
  Eigen::Vector3d end_velocity = Eigen::Vector3d::Zero();

  Eigen::Vector3d endVertical() const { return -(end_attitude.transpose() * kWorldGravity).normalized(); }
};

template<typename BodyVelocity>
WindowWalk walk(const Eigen::Matrix3d & start, const Eigen::Vector3d & rate, const BodyVelocity & velocity)
{
  const double turn_rate = rate.norm();
  const Eigen::Vector3d axis = turn_rate > 0.0 ? Eigen::Vector3d(rate / turn_rate) : Eigen::Vector3d::UnitZ();
  const auto attitude = [&](double t) -> Eigen::Matrix3d {
    return start * Eigen::AngleAxisd(turn_rate * t, axis);
  };
  WindowWalk w;
  w.rate = rate;
  w.start_attitude = start;
  for (int k = 0; k < kWindowSteps; ++k) {
    const double t0 = k * kDt;
    const double t1 = (k + 1) * kDt;
    const Eigen::Vector3d change = attitude(t1) * velocity(t1) - attitude(t0) * velocity(t0);
    w.forces.push_back(attitude(t0 + 0.5 * kDt).transpose() * (change / kDt - kWorldGravity));
  }
  w.end_attitude = attitude(kWindowSteps * kDt);
  w.start_velocity = velocity(0.0);
  w.end_velocity = velocity(kWindowSteps * kDt);
  return w;
}

// The window over the walk, its edges the legs' velocity times leg_scale, the readings with the biases in them.
SpecificForceClosure closeWindow(const WindowWalk & w,
                                 double leg_scale,
                                 const Eigen::Vector3d & accel_bias = kZero,
                                 const Eigen::Vector3d & gyro_bias = kZero)
{
  ImuSpecificForceWindow window;
  window.restart({leg_scale * w.start_velocity, kEdgeVariance, true});
  window.openScan();
  for (const Eigen::Vector3d & force : w.forces)
    window.accumulateSubstep(w.rate, w.rate + gyro_bias, force + accel_bias, kDt);
  window.noteScan(false);
  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  return window.evaluateClosure({leg_scale * w.end_velocity, kEdgeVariance, true}, params);
}

// Walking up a 10 degree slope at 1 m/s and turning about the slope's normal at 25 deg/s: a centripetal 0.436 m/s^2,
// and a gravity that turns in the body frame as the heading on the slope changes.
WindowWalk turnOnASlope()
{
  const Eigen::Matrix3d on_slope(Eigen::AngleAxisd(-10.0 * M_PI / 180.0, Eigen::Vector3d::UnitY()));
  return walk(
    on_slope, Eigen::Vector3d(0.0, 0.0, 25.0 * M_PI / 180.0), [](double) { return Eigen::Vector3d(1.0, 0.0, 0.0); });
}

// The same slope walked straight, the gait surging 0.2 m/s about 1 m/s at 2 Hz: the window spans two strides.
WindowWalk straightUpASlope()
{
  const Eigen::Matrix3d on_slope(Eigen::AngleAxisd(-10.0 * M_PI / 180.0, Eigen::Vector3d::UnitY()));
  return walk(
    on_slope, kZero, [](double t) { return Eigen::Vector3d(1.0 + 0.2 * std::sin(4.0 * M_PI * t), 0.0, 0.0); });
}

// Dense, correlated and positive definite, with variances near `scale`.
Eigen::Matrix<double, state_ikfom::DOF, state_ikfom::DOF> correlatedCovariance(double scale)
{
  Eigen::Matrix<double, state_ikfom::DOF, state_ikfom::DOF> lower =
    Eigen::Matrix<double, state_ikfom::DOF, state_ikfom::DOF>::Zero();
  for (int row = 0; row < state_ikfom::DOF; ++row) {
    lower(row, row) = 0.3 + 0.01 * row;
    for (int col = 0; col < row; ++col)
      lower(row, col) = 0.035 * std::sin(1.0 + row + 2.0 * col);
  }
  return scale * lower * lower.transpose();
}

using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
using StateCov = Filter::cov;
using StateDelta = Filter::vectorized_state;
constexpr int kStateDim = state_ikfom::DOF;
constexpr int kGyroBias = decltype(state_ikfom::bg)::IDX;
constexpr int kExtrinsicRotation = decltype(state_ikfom::offset_R_L_I)::IDX;
const Eigen::Vector3d kLevelForce(0.0, 0.0, fast_lio::G_m_s2);

// The gravity state's tangent basis at kWorldGravity.
Eigen::Matrix<double, 3, 2> gravityTangent()
{
  S2 gravity(kWorldGravity);
  Eigen::Matrix<double, 3, 2> tangent;
  const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
  gravity.S2_Mx(tangent, no_step);
  return tangent;
}

// The IMU's noise densities of the window tests, each large enough to show in the window's variance.
fast_lio::ImuContinuousPsd windowPsd()
{
  fast_lio::ImuContinuousPsd psd;
  psd.gyr = Eigen::Vector3d::Constant(2.9e-7);
  psd.acc = Eigen::Vector3d::Constant(2.3e-5);
  psd.b_gyr = Eigen::Vector3d::Constant(1e-7);
  psd.b_acc = Eigen::Vector3d::Constant(1e-5);
  return psd;
}

// The samples the k-th filter step reads at the period h: stamps k and k + 1 periods, each reading's covariance the
// density over the period (fast_lio::nominalReadingCovariance()).
fast_lio::ImuSamplePair densePair(std::int64_t k, const fast_lio::ImuContinuousPsd & psd, double h = kDt)
{
  const std::int64_t period_ns = std::llround(h * 1e9);
  fast_lio::ImuSamplePair pair;
  pair.head.stamp_ns = k * period_ns;
  pair.tail.stamp_ns = (k + 1) * period_ns;
  pair.head.gyro_cov = pair.tail.gyro_cov = fast_lio::nominalReadingCovariance(psd.gyr, h);
  pair.head.force_cov = pair.tail.force_cov = fast_lio::nominalReadingCovariance(psd.acc, h);
  return pair;
}

// The next pair of one stream of dense samples, for the tests that do not number their own steps: later than every
// pair before it, as a sensor's are.
fast_lio::ImuSamplePair nextDensePair(const fast_lio::ImuContinuousPsd & psd)
{
  static std::int64_t step = 0;
  return densePair(step++, psd);
}

// A filter step as ImuProcess takes it: the biases' walks continuous, the readings' own errors by the sampling model
// (fast_lio::addSampledReadingNoise23()), the pair's input held over `hold` times the step.
fast_lio::ExactImuStep23 sampledStep(const fast_lio::ImuStepInput & in,
                                     const fast_lio::ImuContinuousPsd & psd,
                                     const fast_lio::ImuSamplePair & pair,
                                     double hold = 1.0)
{
  fast_lio::ExactImuStep23 step;
  fast_lio::fillExactImuTransition23(in, step.phi);
  const fast_lio::ImuContinuousPsd walks{kZero, kZero, psd.b_gyr, psd.b_acc};
  fast_lio::fillExactImuNoise23(in, walks, step.qd);
  fast_lio::addSampledReadingNoise23(
    step.phi, pair.head.gyro_cov + pair.tail.gyro_cov, pair.head.force_cov + pair.tail.force_cov, hold, step.qd);
  return step;
}

// A level body at rest over `scans` scans of `steps` filter steps each, the filter's covariance and the window
// stepped together as ImuProcess steps them.
struct RestingWindow
{
  ImuSpecificForceWindow window;
  StateCov covariance;
};

RestingWindow restingWindow(const StateCov & prior, const SpecificForceEdge & start, int scans, int steps)
{
  const fast_lio::ImuContinuousPsd psd = windowPsd();
  RestingWindow out{ImuSpecificForceWindow{}, prior};
  out.window.restart(start);
  fast_lio::ImuStepInput in;
  in.h = kDt;
  in.specific_force = kLevelForce;
  in.gravity_tangent = gravityTangent();
  for (int scan = 0; scan < scans; ++scan) {
    out.window.openScan();
    for (int k = 0; k < steps; ++k) {
      const fast_lio::ImuSamplePair pair = densePair(scan * steps + k, psd);
      const fast_lio::ExactImuStep23 step = sampledStep(in, psd, pair);
      out.window.accumulateSubstep(in, pair, kZero, kLevelForce, psd, step.phi, step.qd);
      out.covariance = (step.phi * out.covariance * step.phi.transpose() + step.qd).eval();
    }
    out.window.noteScan(true);
  }
  return out;
}

// One scan of `steps` nominal steps of a level body that does not accelerate.
void levelScan(ImuSpecificForceWindow & window, bool body_static, int steps = 20, double h = kDt)
{
  window.openScan();
  for (int k = 0; k < steps; ++k)
    window.accumulateSubstep(kZero, kZero, kLevelForce, h);
  window.noteScan(body_static);
}

// The same scan as the filter steps it: the window's error and its part of the filter's covariance step with it.
void levelScanWithNoise(ImuSpecificForceWindow & window, bool body_static, int steps = 20)
{
  const fast_lio::ImuContinuousPsd psd = windowPsd();
  fast_lio::ImuStepInput in;
  in.h = kDt;
  in.specific_force = kLevelForce;
  in.gravity_tangent = gravityTangent();
  window.openScan();
  for (int k = 0; k < steps; ++k) {
    const fast_lio::ImuSamplePair pair = nextDensePair(psd);
    const fast_lio::ExactImuStep23 step = sampledStep(in, psd, pair);
    window.accumulateSubstep(in, pair, kZero, kLevelForce, psd, step.phi, step.qd);
  }
  window.noteScan(body_static);
}

// The reset of an update's correction into the tangent at the corrected state, A(dx)^T on each rotation's block, over
// a covariance of `dim` rows that holds the state first.
Eigen::MatrixXd rotationReset(const StateDelta & correction, int dim)
{
  Eigen::MatrixXd reset = Eigen::MatrixXd::Identity(dim, dim);
  for (const int rotation : {kRotation, kExtrinsicRotation}) {
    const MTK::vect<3, double> turn = correction.segment<3>(rotation);
    reset.block<3, 3>(rotation, rotation) = MTK::A_matrix(turn).transpose();
  }
  return reset;
}

// Rows of a dense measurement over the whole state, three of them.
Eigen::Matrix<double, 3, kStateDim> denseRows(double phase)
{
  Eigen::Matrix<double, 3, kStateDim> rows;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < kStateDim; ++col)
      rows(row, col) = 0.5 * std::sin(phase + 1.3 * row + 0.7 * col);
  }
  return rows;
}

// The gain rows of the update tests: the gravity is considered, so that its correction, and its reset, are zero.
StateDelta gravityConsidered()
{
  StateDelta rows = StateDelta::Ones();
  rows.segment<2>(kGravity).setZero();
  return rows;
}

// A leg edge of the walks below: the M20's lever arm from the legs' point to the IMU, a gyro endpoint's error, the
// lever's and the mounting rotation's sigmas.
SpecificForceEdge walkingLegEdge(const Eigen::Vector3d & velocity, const Eigen::Vector3d & rate)
{
  SpecificForceEdge edge(velocity, kEdgeVariance, true);
  edge.has_leg_kinematics = true;
  edge.lever_arm = Eigen::Vector3d(0.2538, 0.0, 0.2793);
  edge.gyro_end_cov = 2e-5 * Eigen::Matrix3d::Identity();
  edge.rate_body = Eigen::Vector3d(rate);
  edge.forward_vel_body = velocity;
  edge.lever_sigma = 0.01;
  edge.mount_sigma = 0.5 * M_PI / 180.0;
  return edge;
}

// The walk's window and the filter's covariance from `prior` stepped along it as ImuProcess steps them, and the
// window's closure at the walk's end, leg edges at both ends.
struct WalkingWindow
{
  ImuSpecificForceWindow window;
  StateCov covariance;
  SpecificForceClosure closure;
};

WalkingWindow walkingWindow(const WindowWalk & w, const StateCov & prior)
{
  const fast_lio::ImuContinuousPsd psd = windowPsd();
  WalkingWindow out{ImuSpecificForceWindow{}, prior, SpecificForceClosure{}};
  out.window.restart(walkingLegEdge(w.start_velocity, w.rate));
  out.window.openScan();
  const double turn_rate = w.rate.norm();
  const Eigen::Vector3d axis = turn_rate > 0.0 ? Eigen::Vector3d(w.rate / turn_rate) : Eigen::Vector3d::UnitZ();
  fast_lio::ImuStepInput in;
  in.h = kDt;
  in.rate = w.rate;
  in.gravity_tangent = gravityTangent();
  for (int k = 0; k < kWindowSteps; ++k) {
    in.rotation = w.start_attitude * Eigen::AngleAxisd(turn_rate * k * kDt, axis).toRotationMatrix();
    in.specific_force = w.forces[static_cast<std::size_t>(k)];
    const fast_lio::ImuSamplePair pair = densePair(k, psd);
    const fast_lio::ExactImuStep23 step = sampledStep(in, psd, pair);
    out.window.accumulateSubstep(in, pair, w.rate, in.specific_force, psd, step.phi, step.qd);
    out.covariance = (step.phi * out.covariance * step.phi.transpose() + step.qd).eval();
  }
  out.window.noteScan(false);
  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  params.noise_static = 0.0008;
  out.closure = out.window.evaluateClosure(walkingLegEdge(w.end_velocity, w.rate), params);
  return out;
}

// The closure's rows over the filter's error at `at`, and its residual there: the direction across `up`, and the gyro
// bias through the window.
Eigen::Matrix<double, 2, kStateDim> closureRows(const SpecificForceClosure & closure, const state_ikfom & at)
{
  Eigen::Matrix<double, 2, kStateDim> rows =
    closure.basis.transpose() * fast_lio::specificForceRows(at, closure.bias_map).jacobian;
  rows.middleCols<3>(kGyroBias) += closure.gyro_bias_rows;
  return rows;
}

Eigen::Vector2d closureResidual(const SpecificForceClosure & closure, const state_ikfom & at)
{
  const Eigen::Vector3d predicted = fast_lio::specificForceRows(at, closure.bias_map).predicted;
  return closure.basis.transpose() * (closure.up - predicted) + closure.residual_offset;
}

// The augmented truths below draw the error's part G and the shared noises from kTruthNoises unit noises w: G's part
// on the first kStateDim of them, the rest free of the filter's error.
constexpr int kTruthNoises = kStateDim + 5;

// L with L L^T = m, over kTruthNoises columns: m's eigenvectors scaled first, the rest zero.
Eigen::MatrixXd squareRoot(const Eigen::MatrixXd & m)
{
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(0.5 * (m + m.transpose()));
  Eigen::MatrixXd root = Eigen::MatrixXd::Zero(m.rows(), kTruthNoises);
  root.leftCols(m.rows()) = eigen.eigenvectors() * eigen.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
  return root;
}

// How a shared noise is correlated with the error `met` it meets in the residual (H L_d w): not at all, as much as
// it can be, as much against it, or obliquely.
enum class Correlation
{
  kNone,
  kAlong,
  kAgainst,
  kOblique,
};

// Orthonormal rows over w: the shared noise is sqrt(R_shared) U w.
Eigen::MatrixXd sharedDirections(const Eigen::MatrixXd & met, Correlation correlation)
{
  const Eigen::Index rows = met.rows();
  Eigen::MatrixXd directions = Eigen::MatrixXd::Zero(rows, kTruthNoises);
  const auto polar = [](const Eigen::MatrixXd & m) -> Eigen::MatrixXd {
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(m, Eigen::ComputeThinU | Eigen::ComputeThinV);
    return svd.matrixU() * svd.matrixV().transpose();
  };
  switch (correlation) {
    case Correlation::kNone:
      directions.rightCols(rows).setIdentity();
      return directions;
    case Correlation::kAlong:
      return polar(met);
    case Correlation::kAgainst:
      return -polar(met);
    case Correlation::kOblique:
      for (Eigen::Index row = 0; row < rows; ++row) {
        for (int col = 0; col < kTruthNoises; ++col)
          directions(row, col) = std::sin(0.3 + 1.7 * static_cast<double>(row) + 0.9 * col);
      }
      return polar(directions);
  }
  return directions;
}

double leastEigenvalue(const StateCov & m)
{
  return Eigen::SelfAdjointEigenSolver<StateCov>(0.5 * (m + m.transpose()), Eigen::EigenvaluesOnly)
    .eigenvalues()
    .minCoeff();
}
}  // namespace

// The window carries every reading into the body frame at its end by the gyro's own rotation and takes off the
// linear acceleration of the legs' two edges: what is left is gravity and the bias, J b_a - R^T g, exactly. A mean of
// the readings in the body frame of each instant is degrees off on the same walk.
TEST(ImuSpecificForceWindow, ATurnOnASlopeLeavesTheVerticalAndTheBiasExactly)
{
  const WindowWalk w = turnOnASlope();
  const Eigen::Vector3d vertical = w.endVertical();
  Eigen::Vector3d body_mean = kZero;
  for (const Eigen::Vector3d & force : w.forces)
    body_mean += force / static_cast<double>(w.forces.size());
  ASSERT_GT(angle(body_mean, vertical), 0.3 * M_PI / 180.0);

  const SpecificForceClosure plain = closeWindow(w, 1.0);
  ASSERT_TRUE(plain.valid);
  EXPECT_FALSE(plain.all_static);
  EXPECT_LT(angle(plain.up, vertical), 1e-12);
  EXPECT_GT(plain.linear_acceleration.norm(), 0.4);  // the centripetal part, 0.436 m/s^2

  // With biases in the readings: the gyro's leaves the rotation alone, and the accelerometer's stands in the net
  // force through the window's mean of the rotation it rode through.
  const Eigen::Vector3d accel_bias(0.03, -0.02, 0.05);
  const SpecificForceClosure biased = closeWindow(w, 1.0, accel_bias, Eigen::Vector3d(0.004, -0.003, 0.002));
  ASSERT_TRUE(biased.valid);
  const Eigen::Vector3d net = biased.bias_map * accel_bias - w.end_attitude.transpose() * kWorldGravity;
  EXPECT_LT(angle(biased.up, net), 1e-12);
  S2 gravity(kWorldGravity);
  Eigen::Matrix<double, 3, 2> tangent;
  const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
  gravity.S2_Mx(tangent, no_step);
  const fast_lio::SpecificForceDirectionModel model =
    fast_lio::specificForceDirectionModel(w.end_attitude, kWorldGravity, accel_bias, tangent, biased.bias_map);
  EXPECT_LT(angle(biased.up, model.predicted), 1e-12);
  EXPECT_GT((biased.bias_map - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 0.1);  // the turn is in J
}

// On a straight stretch whose edges walk at one speed, any constant scale of the legs' speed cancels in the difference
// of the edges: legs that read half or twice the speed leave the vertical where true ones do.
TEST(ImuSpecificForceWindow, AConstantLegScaleCancelsOnAStraightStretch)
{
  const WindowWalk w = straightUpASlope();
  for (const double leg_scale : {1.0, 0.5, 2.0}) {
    const SpecificForceClosure closure = closeWindow(w, leg_scale);
    ASSERT_TRUE(closure.valid) << leg_scale;
    EXPECT_LT(angle(closure.up, w.endVertical()), 1e-12) << leg_scale;
  }
}

// The walking update's rows are the derivative of the window's predicted direction, (J b_a - R^T g) / |...|, over
// the filter's own boxplus: a right perturbation of the attitude, a step of the bias, a step along the gravity's
// tangent basis. Nothing else moves it.
TEST(ImuSpecificForceWindow, TheRowsAreThePredictedDirectionsDerivativeOverTheFiltersTangent)
{
  const Eigen::Matrix3d bias_map = closeWindow(turnOnASlope(), 1.0).bias_map;
  const state_ikfom state = restState(leaningAttitude(), leaningGravity(), Eigen::Vector3d(0.3, -0.2, 0.5));
  const auto predicted = [&bias_map](const state_ikfom & at) -> Eigen::Vector3d {
    const Eigen::Vector3d bias = at.ba;
    return (bias_map * bias - at.rot.toRotationMatrix().transpose() * at.grav.get_vect()).normalized();
  };
  const fast_lio::StationaryGravityRows rows = fast_lio::specificForceRows(state, bias_map);
  EXPECT_LE((rows.predicted - predicted(state)).norm(), 1e-15);
  // Central differences: the step's square bounds what they leave out, the rounding over the step what they add.
  constexpr double step = 1e-5;
  for (int column = 0; column < state_ikfom::DOF; ++column) {
    Eigen::Matrix<double, state_ikfom::DOF, 1> delta = Eigen::Matrix<double, state_ikfom::DOF, 1>::Zero();
    delta(column) = step;
    state_ikfom ahead = state;
    state_ikfom behind = state;
    ahead.boxplus(delta);
    behind.boxplus(delta, -1.0);
    const Eigen::Vector3d numeric = (predicted(ahead) - predicted(behind)) / (2.0 * step);
    EXPECT_LE((rows.jacobian.col(column) - numeric).lpNorm<Eigen::Infinity>(), 10.0 * step * step)
      << "column " << column;
  }
}

// Under way the window corrects the attitude and what is tied to it, and only considers the accelerometer bias and
// the gravity's direction: their rows of the gain are zero, so they keep their estimate and their variance, while
// the innovation still counts their uncertainty. The covariance is the Joseph step of the gain applied, carried
// into the tangent at the corrected state.
TEST(ImuSpecificForceWindow, AWalkingWindowConsidersTheBiasAndTheGravity)
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  using Cov = Filter::cov;
  using Delta = Filter::vectorized_state;
  constexpr int kExtrinsicRotation = decltype(state_ikfom::offset_R_L_I)::IDX;
  const Eigen::Matrix3d bias_map = closeWindow(turnOnASlope(), 1.0).bias_map;
  state_ikfom before = restState(leaningAttitude(), leaningGravity(), Eigen::Vector3d(0.03, -0.02, 0.05));
  Cov prior = correlatedCovariance(0.01);
  const fast_lio::StationaryGravityRows rows = fast_lio::specificForceRows(before, bias_map);
  const Eigen::Matrix<double, Eigen::Dynamic, state_ikfom::DOF> H = rows.jacobian;
  const Eigen::VectorXd residual = Eigen::Vector3d(1.5e-3, -2.0e-3, 0.5e-3);
  const Eigen::VectorXd noise = Eigen::Vector3d::Constant(4e-6);
  Delta gain_rows = Delta::Ones();
  gain_rows.segment<3>(kAccelBias).setZero();
  gain_rows.segment<2>(kGravity).setZero();

  Filter filter;
  filter.change_x(before);
  filter.change_P(prior);
  filter.update_simple_consider(H, residual, noise, gain_rows);
  const state_ikfom after = filter.get_x();
  EXPECT_LT((Eigen::Vector3d(after.ba) - Eigen::Vector3d(before.ba)).norm(), 1e-16);
  Eigen::Matrix<double, 2, 1> gravity_step;
  after.grav.boxminus(gravity_step, before.grav);
  EXPECT_LT(gravity_step.norm(), 1e-16);

  // The dense Schmidt-Kalman step: the gain with the considered rows zeroed, the Joseph form, and the reset into the
  // tangent at the corrected state, A(dx)^T on each rotation (the gravity's correction is zero, so is its reset).
  const Eigen::MatrixXd innovation = H * prior * H.transpose() + noise.asDiagonal().toDenseMatrix();
  const Eigen::Matrix<double, state_ikfom::DOF, Eigen::Dynamic> gain =
    gain_rows.asDiagonal() * innovation.ldlt().solve(H * prior).transpose();
  const Delta correction = gain * residual;
  ASSERT_GT(correction.segment<3>(kRotation).norm(), 1e-4);  // the attitude is corrected
  const Cov keep = Cov::Identity() - gain * H;
  const Cov joseph = keep * prior * keep.transpose() + gain * noise.asDiagonal() * gain.transpose();
  Cov reset = Cov::Identity();
  for (const int rotation : {kRotation, kExtrinsicRotation}) {
    const MTK::vect<3, double> turn = correction.segment<3>(rotation);
    reset.block<3, 3>(rotation, rotation) = MTK::A_matrix(turn).transpose();
  }
  const Cov expected = reset * joseph * reset.transpose();
  EXPECT_LT((filter.get_P() - expected).cwiseAbs().maxCoeff(), 1e-14);
  // A considered state keeps its variance: exactly for the bias, whose reset is the identity, and for the gravity
  // to the rounding of its direction's tangent transport Nx Mx.
  const Eigen::Matrix3d bias_after = filter.get_P().block<3, 3>(kAccelBias, kAccelBias);
  EXPECT_TRUE((bias_after.array() == prior.block<3, 3>(kAccelBias, kAccelBias).array()).all());
  const Eigen::Matrix2d gravity_after = filter.get_P().block<2, 2>(kGravity, kGravity);
  EXPECT_LT((gravity_after - prior.block<2, 2>(kGravity, kGravity)).cwiseAbs().maxCoeff(), 1e-16);
}

// At rest the window's direction errs, per axis across the vertical, by
//
//   noise_static^2 + 2 sigma_v^2 / (g T)^2   +   W_g + q_bg T^3 / 20 + q_a (T - h / 2) / (g T)^2 + q_ba T / (3 g^2)
//
// with T = N h its span of N steps over N + 1 samples, g the net force. The first two are the edges' own (the static
// floor, the edges' velocities over the span). The rest is the IMU's noise, which the filter's prediction took too.
// Each sample's own error has the variance q / h and enters by the weight the trapezoid gives it, half at the two ends
// and one in between: the window turns by h^2 (q_g / h) (N - 1/2) = q_g (T - h / 2), plus its gyro bias's walk against
// the bias at its end, q_bg T^3 / 3; the mean of the gyro measures that bias to q_g (T - h / 2) / T^2 + q_bg T / 3,
// and the mean force errs by q_a (T - h / 2) / T^2, plus its bias's walk. The direction sees the turn of the end frame
// against the window's mean frame, in which sample m weighs w_0 = h / (4 N), w_m = h m / N, w_N = h (N - 1/2) / (2 N):
// W_g = (q_g / h) sum_m w_m^2 = q_g h (1/16 + (N - 1) N (2 N - 1) / 6 + (N - 1/2)^2 / 4) / N^2, 0.33208 q_g over a
// second at 200 Hz where a white density would give q_g T / 3; and the gyro bias's walk, q_bg T^3 / 20. From no prior
// at all, the filter's covariance is the IMU noise since the window started, all of it the window's part G.
TEST(ImuSpecificForceWindow, AtRestTheWindowErrsByTheImuNoiseOverItsSpan)
{
  constexpr double kEdgeSigma = 0.002;
  const SpecificForceEdge edge{kZero, kEdgeSigma * kEdgeSigma, true};
  const RestingWindow rest = restingWindow(StateCov::Zero(), edge, 10, 20);
  SpecificForceWindowParams params;
  params.noise_static = 0.0008;
  const SpecificForceClosure closure = rest.window.evaluateClosure(edge, params);
  ASSERT_TRUE(closure.valid);
  ASSERT_TRUE(closure.all_static);
  const fast_lio::ImuContinuousPsd psd = windowPsd();
  const double t = closure.duration;
  const double g_sq = closure.net_force.squaredNorm();
  const double q_g = psd.gyr.x();
  const double q_bg = psd.b_gyr.x();
  const double q_ba = psd.b_acc.x();
  const double h = kDt;
  const double n = std::round(t / h);
  ASSERT_EQ(n, 200.0);
  const double own = params.noise_static * params.noise_static + 2.0 * kEdgeSigma * kEdgeSigma / (g_sq * t * t);
  const double mean_frame =
    q_g * h * (1.0 / 16.0 + (n - 1.0) * n * (2.0 * n - 1.0) / 6.0 + (n - 0.5) * (n - 0.5) / 4.0) / (n * n);
  EXPECT_NEAR(mean_frame / q_g, 0.33208127, 1e-8);
  const double shared =
    mean_frame + q_bg * t * t * t / 20.0 + psd.acc.x() * (t - 0.5 * h) / (g_sq * t * t) + q_ba * t / (3.0 * g_sq);
  EXPECT_LT((closure.own_noise - own * Eigen::Matrix2d::Identity()).cwiseAbs().maxCoeff(), 1e-12 * own);
  EXPECT_LT((closure.shared_noise - shared * Eigen::Matrix2d::Identity()).cwiseAbs().maxCoeff(), 1e-12 * shared);
  EXPECT_NEAR(closure.variance, own + shared, 1e-12 * (own + shared));

  const Eigen::Matrix3d turn = (q_g * (t - 0.5 * h) + q_bg * t * t * t / 3.0) * Eigen::Matrix3d::Identity();
  EXPECT_LT((rest.window.errorCovariance().topLeftCorner<3, 3>() - turn).cwiseAbs().maxCoeff(), 1e-12 * turn(0, 0));
  const double rate = q_g * (t - 0.5 * h) / (t * t) + q_bg * t / 3.0;
  EXPECT_LT((closure.rate_noise - rate * Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 1e-12 * rate);
  const double scale = rest.covariance.cwiseAbs().maxCoeff();
  EXPECT_LT((rest.window.dependentCovariance() - rest.covariance).cwiseAbs().maxCoeff(), 1e-12 * scale);
}

// The net force must be gravity's magnitude to accel_tol, widened by three sigmas of what the edges' velocities and
// the gyro's noise over the window leave of it: one rule at rest and under way.
TEST(ImuSpecificForceWindow, TheMagnitudeGateWidensWithTheEdgesAndTheGyroOverTheWindow)
{
  SpecificForceWindowParams params;
  params.accel_tol = 0.05;
  params.gyr_psd = 2.9e-7;
  params.lin_accel_comp = true;
  const auto close = [&params](double edge_variance, double force_scale) {
    ImuSpecificForceWindow window;
    window.restart({kZero, edge_variance, true});
    window.openScan();
    for (int k = 0; k < kWindowSteps; ++k)
      window.accumulateSubstep(kZero, kZero, force_scale * kLevelForce, kDt);
    window.noteScan(false);
    return window.evaluateClosure({kZero, edge_variance, true}, params);
  };
  const double span = fast_lio::G_m_s2 * kWindowSteps * kDt;
  for (const double edge_variance : {0.0, kEdgeVariance}) {
    const double spread = 2.0 * edge_variance / (span * span) + params.gyr_psd * kWindowSteps * kDt / 3.0;
    const double tolerance = params.accel_tol + ImuSpecificForceWindow::kEdgeMagnitudeGateSigma * std::sqrt(spread);
    EXPECT_TRUE(close(edge_variance, 1.0 + tolerance - 1e-3).valid) << edge_variance;
    EXPECT_FALSE(close(edge_variance, 1.0 + tolerance + 1e-3).valid) << edge_variance;
  }
}

// Unified Bayesian update on walking windows observes and separates accelerometer bias from world gravity across a
// heading change, preventing the one-way b_a / g ratchet that a moving consider-mask induces.
TEST(ImuSpecificForceWindow, UnifiedWalkingUpdateSeparatesBiasAndGravityAcrossHeadingChange)
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  using Cov = Filter::cov;

  // True world has zero tilt, zero accelerometer bias, vertical gravity (0, 0, -g).
  // Initialize the filter with a 1-sigma yaw=0 nullspace corruption: ba_x = g_x = +0.05 m/s^2 (cancels at yaw=0!).
  const Eigen::Vector3d corrupted_ba(0.05, 0.0, 0.0);
  const Eigen::Vector3d corrupted_g = Eigen::Vector3d(0.05, 0.0, -fast_lio::G_m_s2).normalized() * fast_lio::G_m_s2;
  state_ikfom st = restState(Eigen::Matrix3d::Identity(), corrupted_g, corrupted_ba);
  Cov P = Cov::Identity() * 1e-6;
  P.block<3, 3>(kAccelBias, kAccelBias) = Eigen::Matrix3d::Identity() * (0.05 * 0.05);
  P.block<2, 2>(kGravity, kGravity) =
    Eigen::Matrix2d::Identity() * (0.05 * 0.05 / (fast_lio::G_m_s2 * fast_lio::G_m_s2));

  Filter filter;
  filter.change_x(st);
  filter.change_P(P);

  // Robot walks with heading rotating 0 -> 180 deg across 10 windows, observing true vertical up = (0, 0, 1).
  constexpr double kWalkNoiseVar = 2.0 * (0.045 * 0.045) / (fast_lio::G_m_s2 * fast_lio::G_m_s2);
  const Eigen::Vector3d R_diag = Eigen::Vector3d::Constant(kWalkNoiseVar);
  for (int k = 0; k < 10; ++k) {
    state_ikfom cur = filter.get_x();
    const double yaw = M_PI * static_cast<double>(k) / 9.0;
    cur.rot = MTK::SO3<double>(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix());
    filter.change_x(cur);
    const fast_lio::StationaryGravityRows model = fast_lio::specificForceRows(cur, Eigen::Matrix3d::Identity());
    filter.update_simple(model.jacobian, Eigen::Vector3d::UnitZ() - model.predicted, R_diag);
  }

  const state_ikfom after = filter.get_x();
  EXPECT_LT(std::abs(after.ba[0]), 0.5 * std::abs(corrupted_ba.x()));
  EXPECT_LT(std::abs(after.grav[0]), 0.5 * std::abs(corrupted_g.x()));
  EXPECT_LT(filter.get_P()(kAccelBias, kAccelBias), 0.5 * P(kAccelBias, kAccelBias));
  EXPECT_LT(filter.get_P()(kGravity, kGravity), 0.5 * P(kGravity, kGravity));
}

// With an edge window, the next window starts once the samples of the last edge are behind it: a closing disarms the
// window, its steps from there on count toward the gap, and the first measured edge past the gap arms the next one.
TEST(ImuSpecificForceWindow, TheNextWindowStartsPastTheLastEdgesSamples)
{
  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  params.edge_gap_s = 0.2;
  const SpecificForceEdge edge{Eigen::Vector3d(0.8, 0.0, 0.0), 1e-6, true};
  ImuSpecificForceWindow window;
  window.restart(edge);
  std::optional<SpecificForceClosure> closed;
  for (int scan = 0; scan < 10; ++scan) {
    EXPECT_FALSE(closed.has_value());
    levelScan(window, false);
    closed = window.closeIfComplete(1.0, edge, params);
  }
  ASSERT_TRUE(closed.has_value());
  EXPECT_TRUE(closed->valid);
  EXPECT_TRUE(window.armed());  // until the updates that take the closure are done
  window.finishClosure();
  EXPECT_FALSE(window.armed());

  levelScan(window, false);  // 0.1 s of the gap
  EXPECT_FALSE(window.closeIfComplete(1.0, edge, params).has_value());
  EXPECT_FALSE(window.armed());
  levelScan(window, false);  // the gap has passed, but this edge has no measurement
  EXPECT_FALSE(window.closeIfComplete(1.0, SpecificForceEdge{}, params).has_value());
  EXPECT_FALSE(window.armed());
  EXPECT_FALSE(window.closeIfComplete(1.0, edge, params).has_value());
  EXPECT_TRUE(window.armed());
  EXPECT_EQ(window.duration(), 0.0);
}

// A window spans window_s once the sum of its steps does, to that sum's rounding: not a step before, and ten steps of
// 0.1 s, whose sum is 0.9999999999999999, span one second.
TEST(ImuSpecificForceWindow, AWindowClosesWhenItsStepsSpanItNotAStepBefore)
{
  const SpecificForceWindowParams params{};
  for (const double h : {0.05, 0.1}) {
    ImuSpecificForceWindow window;
    window.restart(fast_lio::restingEdge());
    const int steps = static_cast<int>(std::lround(1.0 / h));
    for (int k = 1; k <= steps; ++k) {
      levelScan(window, true, 1, h);
      const std::optional<SpecificForceClosure> closed = window.closeIfComplete(1.0, fast_lio::restingEdge(), params);
      EXPECT_EQ(closed.has_value(), k == steps) << h << " " << k;
    }
  }
}

// A window runs past window_s while a longer one still measures more per second. Without a walk, the variance of its
// direction is F0 + B / T^2 (the static floor, the edges' velocities), and it closes at the first edge from
// T* = sqrt(B / F0) on.
TEST(ImuSpecificForceWindow, WithoutAWalkAWindowClosesWhereItsEdgesFallUnderTheFloor)
{
  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  params.noise_static = 0.0008;
  params.acc_psd = 2.3e-5;
  constexpr double kEdgeSigma = 0.02;
  const SpecificForceEdge edge{Eigen::Vector3d(0.8, 0.0, 0.0), kEdgeSigma * kEdgeSigma, true};
  const double edges = 2.0 * kEdgeSigma * kEdgeSigma / (fast_lio::G_m_s2 * fast_lio::G_m_s2);
  const double optimum = std::sqrt(edges) / params.noise_static;
  ASSERT_GT(optimum, 3.0);
  ImuSpecificForceWindow window;
  window.restart(edge);
  std::optional<SpecificForceClosure> closed;
  for (int scan = 0; scan < 100 && !closed.has_value(); ++scan) {
    levelScan(window, false);
    closed = window.closeIfComplete(1.0, edge, params);
  }
  ASSERT_TRUE(closed.has_value());
  EXPECT_TRUE(closed->valid);
  EXPECT_GE(closed->duration, optimum);
  EXPECT_LT(closed->duration, optimum + 20 * kDt);
}

// An edge that cannot be measured leaves the window running: it closes at the next measured edge, over the whole span.
TEST(ImuSpecificForceWindow, AnEdgeWithoutAMeasurementLeavesTheWindowRunning)
{
  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  const SpecificForceEdge edge{Eigen::Vector3d(0.8, 0.0, 0.0), 1e-6, true};
  ImuSpecificForceWindow window;
  window.restart(edge);
  for (int scan = 0; scan < 10; ++scan)
    levelScan(window, false);
  EXPECT_FALSE(window.closeIfComplete(1.0, SpecificForceEdge{}, params).has_value());
  EXPECT_TRUE(window.armed());
  levelScan(window, false);
  const std::optional<SpecificForceClosure> closed = window.closeIfComplete(1.0, edge, params);
  ASSERT_TRUE(closed.has_value());
  EXPECT_TRUE(closed->valid);
  EXPECT_NEAR(closed->duration, 1.1, 1e-12);
}

// Readings that sum to no net force (a body in free fall) give no direction, even through a gate as wide as twice
// gravity, and leave nothing that is not finite.
TEST(ImuSpecificForceWindow, NoNetForceGivesNoDirection)
{
  SpecificForceWindowParams params;
  params.accel_tol = 2.0;
  ImuSpecificForceWindow window;
  window.restart(fast_lio::restingEdge());
  window.openScan();
  for (int k = 0; k < kWindowSteps; ++k)
    window.accumulateSubstep(kZero, kZero, kZero, kDt);
  window.noteScan(true);
  const SpecificForceClosure closure = window.evaluateClosure(fast_lio::restingEdge(), params);
  EXPECT_FALSE(closure.valid);
  EXPECT_TRUE(closure.up.allFinite());
  EXPECT_TRUE(std::isfinite(closure.variance));
  EXPECT_TRUE(closure.net_force.allFinite());
  EXPECT_TRUE(closure.own_noise.allFinite());
  EXPECT_TRUE(closure.shared_noise.allFinite());
  EXPECT_TRUE(closure.rate_noise.allFinite());
}

// The window keeps the part G of the filter's covariance that the IMU noise since its start drives: from any prior,
// the covariance the same steps give from none. An update whose noise the window never saw moves the error,
// e+ = A e - K v, and G with it to A G A^T, A the filter's record of its updates since the window last followed them.
// A covariance set from outside, a state written over or a prediction between two updates leaves no transition to
// follow, and a window that meets that ends, G with it. G stays symmetric to the bit.
TEST(ImuSpecificForceWindow, TheWindowsPartOfTheCovarianceFollowsTheFiltersUpdates)
{
  RestingWindow rest = restingWindow(correlatedCovariance(1e-4), fast_lio::restingEdge(), 2, 20);
  const RestingWindow noise_only = restingWindow(StateCov::Zero(), fast_lio::restingEdge(), 2, 20);
  const StateCov dependent = rest.window.dependentCovariance();
  const double scale = noise_only.covariance.cwiseAbs().maxCoeff();
  ASSERT_GT(scale, 0.0);
  EXPECT_LT((dependent - noise_only.covariance).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_TRUE(dependent == dependent.transpose());

  state_ikfom state = restState(Eigen::Matrix3d::Identity(), kWorldGravity, kZero);
  Filter filter;
  filter.change_x(state);
  filter.change_P(rest.covariance);
  StateCov transition;
  EXPECT_FALSE(filter.takeUpdateTransition(transition));  // the covariance was set from outside

  const StateDelta gain_rows = gravityConsidered();
  const Eigen::Vector3d noise(4e-6, 9e-6, 2.5e-5);
  StateCov composed = StateCov::Identity();
  for (const double phase : {0.0, 2.0}) {
    const Eigen::Matrix<double, 3, kStateDim> H = denseRows(phase);
    const Eigen::Vector3d residual = Eigen::Vector3d(1e-3, -2e-3, 5e-4) * (1.0 + phase);
    // The update's transition: I - K H with the state's gain, then the reset of its rotations.
    const StateCov prior = filter.get_P();
    const Eigen::Matrix3d innovation = H * prior * H.transpose() + Eigen::Matrix3d(noise.asDiagonal());
    const Eigen::Matrix<double, kStateDim, 3> gain =
      gain_rows.asDiagonal() * (prior * H.transpose() * innovation.inverse());
    const StateCov reset = rotationReset(StateDelta(gain * residual), kStateDim);
    composed = (reset * (StateCov::Identity() - gain * H) * composed).eval();
    filter.update_simple_consider(H, residual, noise, gain_rows);
  }
  ASSERT_TRUE(filter.takeUpdateTransition(transition));
  EXPECT_LT((transition - composed).cwiseAbs().maxCoeff(), 1e-12);
  rest.window.onFilterLinearStep(transition);
  const StateCov followed = rest.window.dependentCovariance();
  EXPECT_LT((followed - composed * dependent * composed.transpose()).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_TRUE(followed == followed.transpose());
  EXPECT_TRUE(rest.window.armed());

  const Eigen::Matrix<double, 3, kStateDim> H = denseRows(4.0);
  const Eigen::Vector3d residual(1e-3, 1e-3, -1e-3);
  filter.update_simple_consider(H, residual, noise, gain_rows);
  const state_ikfom unmoved = filter.get_x();
  filter.predict_exact_step(unmoved, StateCov::Identity(), StateCov::Zero());
  filter.update_simple_consider(H, residual, noise, gain_rows);
  EXPECT_FALSE(filter.takeUpdateTransition(transition));  // a prediction came between the two
  filter.update_simple_consider(H, residual, noise, gain_rows);
  EXPECT_TRUE(filter.takeUpdateTransition(transition));  // the record restarted at the take

  state_ikfom overwritten = filter.get_x();
  filter.change_x(overwritten);
  EXPECT_FALSE(filter.takeUpdateTransition(transition));  // a state written over
  rest.window.onFilterStepUnknown();
  EXPECT_FALSE(rest.window.armed());
  EXPECT_EQ(rest.window.dependentCovariance().cwiseAbs().maxCoeff(), 0.0);
}

// G is the IMU noise since the window's start. A window that ends without a measurement (reset(), a step across an IMU
// gap) or that a closure ended (finishClosure()) starts G again from zero, and the steps after it add to G even before
// the next window starts: the samples of its first edge come in that gap.
TEST(ImuSpecificForceWindow, TheWindowsPartStartsAgainWhereItsWindowEnds)
{
  const auto scan = [](ImuSpecificForceWindow & window, bool body_static) {
    levelScanWithNoise(window, body_static);
  };
  const auto empty = [](const ImuSpecificForceWindow & window) {
    return window.dependentCovariance().cwiseAbs().maxCoeff() == 0.0;
  };

  ImuSpecificForceWindow window;
  window.restart(fast_lio::restingEdge());
  scan(window, true);
  ASSERT_FALSE(empty(window));
  window.reset();
  EXPECT_TRUE(empty(window));
  EXPECT_FALSE(window.armed());

  SpecificForceWindowParams walking;
  walking.lin_accel_comp = true;
  walking.edge_gap_s = 0.2;
  const SpecificForceEdge edge{Eigen::Vector3d(0.8, 0.0, 0.0), 1e-6, true};
  window.restart(edge);
  scan(window, false);
  window.onGapStep();
  EXPECT_TRUE(empty(window));
  EXPECT_FALSE(window.armed());
  scan(window, false);
  scan(window, false);  // the gap since has passed
  const StateCov gap = window.dependentCovariance();
  EXPECT_FALSE(empty(window));
  EXPECT_FALSE(window.closeIfComplete(1.0, edge, walking).has_value());
  EXPECT_TRUE(window.armed());
  EXPECT_TRUE(window.dependentCovariance() == gap);

  // Under way a closure ends the window, which waits for the gap; at rest it starts again at the closing edge.
  for (int k = 0; k < 10; ++k)
    scan(window, false);
  ASSERT_TRUE(window.closeIfComplete(1.0, edge, walking).has_value());
  EXPECT_FALSE(empty(window));  // until the updates that take the closure are done
  window.finishClosure();
  EXPECT_TRUE(empty(window));
  EXPECT_FALSE(window.armed());

  ImuSpecificForceWindow resting;
  resting.restart(fast_lio::restingEdge());
  for (int k = 0; k < 10; ++k)
    scan(resting, true);
  ASSERT_TRUE(resting.closeIfComplete(1.0, fast_lio::restingEdge(), SpecificForceWindowParams{}).has_value());
  resting.finishClosure();
  EXPECT_TRUE(empty(resting));
  EXPECT_TRUE(resting.armed());
  EXPECT_EQ(resting.duration(), 0.0);
}

// A disabled window never starts: its steps leave it unarmed and empty and keep no part of the filter's covariance,
// and no edge arms it. Enabled again, the next edge does.
TEST(ImuSpecificForceWindow, ADisabledWindowNeverStarts)
{
  ImuSpecificForceWindow window;
  window.setEnabled(false);
  window.restart(fast_lio::restingEdge());
  levelScanWithNoise(window, true, kWindowSteps);
  EXPECT_FALSE(window.armed());
  EXPECT_EQ(window.duration(), 0.0);
  EXPECT_EQ(window.dependentCovariance().cwiseAbs().maxCoeff(), 0.0);
  const SpecificForceWindowParams params{};
  EXPECT_FALSE(window.closeIfComplete(1.0, fast_lio::restingEdge(), params).has_value());
  EXPECT_FALSE(window.armed());
  window.setEnabled(true);
  EXPECT_FALSE(window.closeIfComplete(1.0, fast_lio::restingEdge(), params).has_value());
  EXPECT_TRUE(window.armed());
}

// A window that waits for an edge keeps running while its start is still worth more than a fresh window's: with the
// direction's variance over a window of span T, sigma^2(T) = F0 + A / T + B / T^2 + D T / 3 (the accelerometer's
// white noise, the edges' velocities over the span, the walks of the gyro and of the accelerometer bias), it ends
// once sigma^2(T) is above that of a fresh window of window_s. It ends at once when its rotation's error, here the
// gyro bias's held over it, leaves the small angles.
TEST(ImuSpecificForceWindow, AWindowWaitingForAnEdgeEndsWhereAFreshOneMeasuresBetter)
{
  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  params.acc_psd = 2.3e-5;
  params.b_acc_psd = 1e-3;
  constexpr double kEdgeSigma = 0.02;
  constexpr double kWindow = 1.0;
  const SpecificForceEdge edge{Eigen::Vector3d(0.8, 0.0, 0.0), kEdgeSigma * kEdgeSigma, true};
  const double g_sq = fast_lio::G_m_s2 * fast_lio::G_m_s2;
  const auto variance = [&](double t) {
    return params.acc_psd / g_sq / t + 2.0 * kEdgeSigma * kEdgeSigma / g_sq / (t * t) +
           params.b_acc_psd / g_sq * t / 3.0;
  };
  ImuSpecificForceWindow window;
  window.restart(edge);
  double ended_at = 0.0;
  for (int scan = 0; scan < 1000 && window.armed(); ++scan) {
    levelScan(window, false);
    const double span = window.duration();
    EXPECT_FALSE(window.closeIfComplete(kWindow, SpecificForceEdge{}, params).has_value());
    if (!window.armed())
      ended_at = span;
  }
  ASSERT_GT(ended_at, kWindow);
  EXPECT_GT(variance(ended_at), variance(kWindow));
  EXPECT_LE(variance(ended_at - 20 * kDt), variance(kWindow));

  // At rest the window turns by -T delta_b_g: sqrt(tr(P_phi) / 2) = sqrt(3 / 2) T sigma_bg, its own turn's error
  // under a thousandth of that here.
  for (const double over : {0.99, 1.01}) {
    ImuSpecificForceWindow turned;
    turned.restart(edge);
    for (int scan = 0; scan < 10; ++scan)
      levelScanWithNoise(turned, false);
    const double bias_sigma = over * params.accel_tol / (std::sqrt(1.5) * turned.duration());
    const Eigen::Matrix3d bias_cov = bias_sigma * bias_sigma * Eigen::Matrix3d::Identity();
    turned.closeIfComplete(kWindow, SpecificForceEdge{}, params, kZero, kZero, bias_cov);
    EXPECT_EQ(turned.armed(), over < 1.0) << over;
  }
}

// A velocity set with its sigma is known to that sigma, independently of every other error: a linear step that forgets
// the velocity's error and puts sigma^2 I in its place, which the window follows like any update. Without a sigma the
// covariance stays as it was and the velocity is written over: nothing to follow.
TEST(ImuSpecificForceWindow, AVelocitySetWithItsSigmaIsAStepTheWindowFollows)
{
  constexpr int kVelocity = decltype(state_ikfom::vel)::IDX;
  StateCov prior = correlatedCovariance(1e-4);
  state_ikfom state = restState(leaningAttitude(), leaningGravity(), kZero);
  state.vel = Eigen::Vector3d(0.4, -0.1, 0.05);
  Filter filter;
  filter.change_x(state);
  filter.change_P(prior);
  filter.restartUpdateTransition();

  const Eigen::Vector3d assigned(0.8, 0.2, -0.1);
  constexpr double kSigma = 0.05;
  filter.assign_velocity_with_covariance(assigned, kSigma);
  StateCov keep = StateCov::Identity();
  keep.block<3, 3>(kVelocity, kVelocity).setZero();
  StateCov expected = keep * prior * keep.transpose();
  expected.block<3, 3>(kVelocity, kVelocity) = kSigma * kSigma * Eigen::Matrix3d::Identity();
  EXPECT_TRUE(Eigen::Vector3d(filter.get_x().vel) == assigned);
  EXPECT_LT((filter.get_P() - expected).cwiseAbs().maxCoeff(), 1e-18);
  StateCov transition;
  ASSERT_TRUE(filter.takeUpdateTransition(transition));
  EXPECT_TRUE(transition == keep);

  for (const double no_sigma : {0.0, -1.0, kNaN}) {
    const StateCov before = filter.get_P();
    filter.assign_velocity_with_covariance(Eigen::Vector3d::Zero(), no_sigma);
    EXPECT_TRUE(Eigen::Vector3d(filter.get_x().vel).isZero(0.0)) << no_sigma;
    EXPECT_TRUE(filter.get_P() == before) << no_sigma;
    EXPECT_FALSE(filter.takeUpdateTransition(transition)) << no_sigma;
  }
}

// The split update from the prior P + D with the noise N: the gain K = (P + D) H^T S^-1, S = H (P + D) H^T + N, the
// state corrected by K r, and the covariance one Joseph step A (P + D) A^T + K N K^T, A = I - K H, each rotation reset
// into the tangent at the corrected state; its record is (reset A, reset K). Without D it is the plain update. A row
// that measures nothing gets no gain and leaves the others' update as it is, and S is solved in its own directions
// however small they are: a variance of 1e-18 across a tilted vertical is corrected in full, and none along a
// direction without one. Inputs it cannot take change nothing.
TEST(ImuSpecificForceWindow, ASplitUpdateIsTheJosephStepFromThePriorWithTheDependentPart)
{
  using Rows = Eigen::Matrix<double, 2, kStateDim>;
  // The gravity apart from the rest and not measured, so that its correction and its reset are zero.
  const auto apart = [](StateCov m) {
    const Eigen::Matrix2d own = m.block<2, 2>(kGravity, kGravity);
    m.middleRows<2>(kGravity).setZero();
    m.middleCols<2>(kGravity).setZero();
    m.block<2, 2>(kGravity, kGravity) = own;
    return m;
  };
  Rows H = denseRows(1.0).topRows<2>();
  H.middleCols<2>(kGravity).setZero();
  const Eigen::Vector2d residual(1.5e-3, -2e-3);
  const Eigen::Matrix2d noise = Eigen::Vector2d(4e-6, 9e-6).asDiagonal();
  const StateCov P = apart(correlatedCovariance(1e-4));
  const Eigen::Matrix<double, 3, kStateDim> spread = denseRows(2.5);
  const StateCov D = apart(1e-5 * spread.transpose() * spread);
  const state_ikfom before = restState(leaningAttitude(), leaningGravity(), Eigen::Vector3d(0.03, -0.02, 0.05));
  const auto start = [&before](Filter & filter, StateCov covariance) {
    state_ikfom state = before;
    filter.change_x(state);
    filter.change_P(covariance);
    filter.restartUpdateTransition();
  };

  Filter filter;
  start(filter, P);
  Filter::LinearUpdateStep<2> step;
  ASSERT_TRUE(filter.update_split<2>(2, H, residual, noise, D, step));
  const StateCov prior = P + D;
  const Eigen::Matrix2d innovation = H * prior * H.transpose() + noise;
  const Eigen::Matrix<double, kStateDim, 2> gain = prior * H.transpose() * innovation.inverse();
  const StateDelta correction = gain * residual;
  const StateCov reset = rotationReset(correction, kStateDim);
  const StateCov keep = StateCov::Identity() - gain * H;
  const StateCov expected =
    reset * (keep * prior * keep.transpose() + gain * noise * gain.transpose()) * reset.transpose();
  const double scale = expected.cwiseAbs().maxCoeff();
  EXPECT_LT((filter.get_P() - expected).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_LT((step.transition - reset * keep).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((step.gain - reset * gain).cwiseAbs().maxCoeff(), 1e-12 * gain.cwiseAbs().maxCoeff());
  const state_ikfom after = filter.get_x();
  EXPECT_LT((Eigen::Vector3d(after.pos) - Eigen::Vector3d(before.pos) - correction.segment<3>(0)).norm(), 1e-15);
  EXPECT_LT((Eigen::Vector3d(after.bg) - Eigen::Vector3d(before.bg) - correction.segment<3>(kGyroBias)).norm(), 1e-15);
  StateCov transition;
  ASSERT_TRUE(filter.takeUpdateTransition(transition));
  EXPECT_TRUE(transition == step.transition);

  Filter plain;
  start(plain, P);
  plain.update_simple(H, residual, noise.diagonal());
  Filter split;
  start(split, P);
  ASSERT_TRUE(split.update_split<2>(2, H, residual, noise, StateCov::Zero(), step));
  EXPECT_LT((split.get_P() - plain.get_P()).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_LT((Eigen::Vector3d(split.get_x().pos) - Eigen::Vector3d(plain.get_x().pos)).norm(), 1e-15);

  // A second row that measures nothing.
  Rows blind = H;
  blind.row(1).setZero();
  Eigen::Matrix2d blind_noise = noise;
  blind_noise(1, 1) = 0.0;
  Filter one_row;
  start(one_row, P);
  Filter::LinearUpdateStep<1> single;
  ASSERT_TRUE(one_row.update_split<1>(1, H.topRows<1>(), residual.head<1>(), noise.topLeftCorner<1, 1>(), D, single));
  Filter two_rows;
  start(two_rows, P);
  ASSERT_TRUE(two_rows.update_split<2>(2, blind, residual, blind_noise, D, step));
  EXPECT_LT((two_rows.get_P() - one_row.get_P()).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_LT(step.gain.col(1).cwiseAbs().maxCoeff(), 1e-12);

  // A variance of 1e-18 along one direction across a tilted vertical, none along the other, no noise.
  const Eigen::Matrix<double, 3, 2> basis = fast_lio::tangentBasisOfUnit(Eigen::Vector3d(1.0, 1.0, 0.0).normalized());
  StateCov tiny = StateCov::Zero();
  tiny.block<3, 3>(kRotation, kRotation) = 1e-18 * basis.col(0) * basis.col(0).transpose();
  Rows across = Rows::Zero();
  across.middleCols<3>(kRotation) = basis.transpose();
  Filter faint;
  start(faint, tiny);
  ASSERT_TRUE(
    faint.update_split<2>(2, across, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Zero(), StateCov::Zero(), step));
  EXPECT_LT((step.gain.col(0).segment<3>(kRotation) - basis.col(0)).norm(), 1e-12);
  EXPECT_LT(step.gain.col(1).norm(), 1e-12);
  EXPECT_LT(faint.get_P().cwiseAbs().maxCoeff(), 1e-30);

  // Nothing it cannot take changes anything.
  Filter refused;
  start(refused, P);
  const StateCov unchanged = refused.get_P();
  Eigen::Vector2d not_finite = residual;
  not_finite(1) = kNaN;
  EXPECT_FALSE(refused.update_split<2>(0, H, residual, noise, D, step));
  EXPECT_FALSE(refused.update_split<2>(3, H, residual, noise, D, step));
  EXPECT_FALSE(refused.update_split<2>(2, H, not_finite, noise, D, step));
  EXPECT_FALSE(refused.update_split<2>(2, H, residual, Eigen::Matrix2d(-1e3 * Eigen::Matrix2d::Identity()), D, step));
  EXPECT_TRUE(refused.get_P() == unchanged);
  EXPECT_TRUE(Eigen::Vector3d(refused.get_x().pos) == Eigen::Vector3d(before.pos));
  ASSERT_TRUE(refused.takeUpdateTransition(transition));
  EXPECT_TRUE(transition == StateCov::Identity());
}

// The closure's noise holds IMU noise the filter's prediction took too, correlated with the filter's error in a way
// the filter does not hold: what is known is G, the part of the filter's covariance that noise drives, and a bound on
// the shared noise's covariance. Drawn as the truth may have it, the error from an independent part of covariance
// P - G and a unit noise w that drives both G's part (L_d w, L_d L_d^T = G) and the shared noise (L_s w,
// L_s L_s^T = R_shared), and the edges' own noise, the error after the update is T e - K v. Whatever the correlation,
// the split covariance intersection's update claims no less than that error's covariance, and the part it keeps
// apart from G stays the independent part exactly.
TEST(ImuSpecificForceWindow, AWalkingClosureClaimsNoLessThanItsErrorWhateverTheCorrelation)
{
  const WindowWalk w = turnOnASlope();
  const WalkingWindow walking = walkingWindow(w, correlatedCovariance(1e-6));
  const SpecificForceClosure & closure = walking.closure;
  ASSERT_TRUE(closure.valid);
  ASSERT_GT(closure.shared_noise.trace(), 0.0);
  const StateCov G = walking.window.dependentCovariance();
  const StateCov P = walking.covariance;
  const state_ikfom at = restState(w.end_attitude, kWorldGravity, kZero);
  const Eigen::Matrix<double, 2, kStateDim> H = closureRows(closure, at);
  const Eigen::Vector2d residual = closureResidual(closure, at);
  const Eigen::MatrixXd dependent_root = squareRoot(G);
  const Eigen::MatrixXd shared_root = squareRoot(closure.shared_noise).leftCols<2>();
  const Eigen::Matrix2d noise = closure.own_noise + 2.0 * closure.shared_noise;

  for (const Correlation correlation :
       {Correlation::kNone, Correlation::kAlong, Correlation::kAgainst, Correlation::kOblique}) {
    const Eigen::MatrixXd shared = shared_root * sharedDirections(H * dependent_root, correlation);
    Filter filter;
    state_ikfom state = at;
    filter.change_x(state);
    StateCov prior = P;
    filter.change_P(prior);
    ImuSpecificForceWindow window = walking.window;
    Filter::LinearUpdateStep<2> step;
    ASSERT_TRUE(filter.update_split<2>(2, H, residual, noise, G, step));
    window.onDependentUpdate(step.transition, step.gain, closure.shared_noise);

    const StateCov independent =
      step.transition * (P - G) * step.transition.transpose() + step.gain * closure.own_noise * step.gain.transpose();
    const Eigen::MatrixXd driven = step.transition * dependent_root - step.gain * shared;
    const StateCov truth = independent + driven * driven.transpose();
    const double scale = truth.cwiseAbs().maxCoeff();
    EXPECT_GE(leastEigenvalue(filter.get_P() - truth), -1e-12 * scale) << static_cast<int>(correlation);
    EXPECT_GE(leastEigenvalue(window.dependentCovariance() - driven * driven.transpose()), -1e-12 * scale)
      << static_cast<int>(correlation);
    EXPECT_LT((filter.get_P() - window.dependentCovariance() - independent).cwiseAbs().maxCoeff(), 1e-12 * scale)
      << static_cast<int>(correlation);
  }
}

// At rest one window gives two updates whose noises the IMU noise the filter took drives: the vertical, and the gyro
// bias through the gyro's mean. The second starts from the bound G+ the first left. Whatever the two shared noises'
// correlations with the filter's error and with each other, the claim after both is no less than the error's
// covariance. Inflating the noise alone, without G, claims less: against shared noises that cancel what G's part puts
// into the residuals, the update believes it learnt what the residuals never showed it.
TEST(ImuSpecificForceWindow, AGravityAndAZeroRateUpdateOfOneWindowClaimNoLessThanTheirError)
{
  const RestingWindow rest = restingWindow(correlatedCovariance(1e-6), fast_lio::restingEdge(), 10, 20);
  SpecificForceWindowParams params;
  params.noise_static = 0.0008;
  const SpecificForceClosure closure = rest.window.evaluateClosure(fast_lio::restingEdge(), params);
  ASSERT_TRUE(closure.valid);
  ASSERT_TRUE(closure.all_static);
  const StateCov G = rest.window.dependentCovariance();
  const StateCov P = rest.covariance;
  const state_ikfom at = restState(Eigen::Matrix3d::Identity(), kWorldGravity, kZero);
  const Eigen::Matrix<double, 2, kStateDim> gravity_rows = closureRows(closure, at);
  const Eigen::Vector2d gravity_residual = closureResidual(closure, at);
  Eigen::Matrix<double, 3, kStateDim> rate_rows = Eigen::Matrix<double, 3, kStateDim>::Zero();
  rate_rows.middleCols<3>(kGyroBias).setIdentity();
  const Eigen::Vector3d rate_residual = closure.mean_rate;
  const Eigen::MatrixXd dependent_root = squareRoot(G);
  const Eigen::MatrixXd gravity_root = squareRoot(closure.shared_noise).leftCols<2>();
  const Eigen::MatrixXd rate_root = squareRoot(closure.rate_noise).leftCols<3>();

  // The two updates from G (split) or from none (the noise inflated alone): the truth after both, the claim, and the
  // bound the window keeps.
  struct Outcome
  {
    StateCov claimed;
    StateCov truth;
    StateCov independent;
    StateCov dependent;
    StateCov driven;
  };
  const auto both = [&](Correlation gravity_correlation, Correlation rate_correlation, bool split) {
    Filter filter;
    state_ikfom state = at;
    filter.change_x(state);
    StateCov prior = P;
    filter.change_P(prior);
    ImuSpecificForceWindow window = rest.window;
    const StateCov none = StateCov::Zero();
    Filter::LinearUpdateStep<2> first;
    EXPECT_TRUE(filter.update_split<2>(2,
                                       gravity_rows,
                                       gravity_residual,
                                       closure.own_noise + 2.0 * closure.shared_noise,
                                       split ? window.dependentCovariance() : none,
                                       first));
    window.onDependentUpdate(first.transition, first.gain, closure.shared_noise);
    Filter::LinearUpdateStep<3> second;
    EXPECT_TRUE(filter.update_split<3>(
      3, rate_rows, rate_residual, 2.0 * closure.rate_noise, split ? window.dependentCovariance() : none, second));
    window.onDependentUpdate(second.transition, second.gain, closure.rate_noise);

    const Eigen::MatrixXd gravity_shared =
      gravity_root * sharedDirections(gravity_rows * dependent_root, gravity_correlation);
    const Eigen::MatrixXd met = rate_rows * (first.transition * dependent_root - first.gain * gravity_shared);
    const Eigen::MatrixXd rate_shared = rate_root * sharedDirections(met, rate_correlation);
    const StateCov through = second.transition * first.transition;
    const Eigen::Matrix<double, kStateDim, 2> first_gain = second.transition * first.gain;
    Outcome out;
    out.independent = through * (P - G) * through.transpose() + first_gain * closure.own_noise * first_gain.transpose();
    const Eigen::MatrixXd driven = through * dependent_root - first_gain * gravity_shared - second.gain * rate_shared;
    out.driven = driven * driven.transpose();
    out.truth = out.independent + out.driven;
    out.claimed = filter.get_P();
    out.dependent = window.dependentCovariance();
    return out;
  };

  const std::array<Correlation, 4> correlations{
    Correlation::kNone, Correlation::kAlong, Correlation::kAgainst, Correlation::kOblique};
  for (const Correlation gravity_correlation : correlations) {
    for (const Correlation rate_correlation : correlations) {
      const Outcome split = both(gravity_correlation, rate_correlation, true);
      const double scale = split.truth.cwiseAbs().maxCoeff();
      const int label = 10 * static_cast<int>(gravity_correlation) + static_cast<int>(rate_correlation);
      EXPECT_GE(leastEigenvalue(split.claimed - split.truth), -1e-12 * scale) << label;
      EXPECT_GE(leastEigenvalue(split.dependent - split.driven), -1e-12 * scale) << label;
      EXPECT_LT((split.claimed - split.dependent - split.independent).cwiseAbs().maxCoeff(), 1e-12 * scale) << label;
    }
  }
  // Along some direction the error's variance is past the claim by more than a twentieth.
  const Outcome inflated = both(Correlation::kAgainst, Correlation::kAgainst, false);
  const Eigen::GeneralizedSelfAdjointEigenSolver<StateCov> past(
    inflated.truth, inflated.claimed, Eigen::EigenvaluesOnly | Eigen::Ax_lBx);
  EXPECT_GT(past.eigenvalues().maxCoeff(), 1.05);
}

// Samples 50 ms apart whose readings have the variance of the nominal 5 ms period (q / h0): the window errs by its
// samples, h^2 (q / h0) (N - 1/2) over N steps of h, 9.75 q over one second where a density would say q. A pair a
// scan's end splits into two steps is the same pair, read once: the window over the forty half steps is the window over
// the twenty.
TEST(ImuSpecificForceWindow, AtTwentyHertzTheWindowErrsByItsSamplesWhereverAScanSplitsThem)
{
  constexpr double kSparse = 0.05;
  constexpr int kPairs = 20;
  const fast_lio::ImuContinuousPsd psd = windowPsd();
  const auto rest = [&psd](int parts) {
    ImuSpecificForceWindow window;
    window.restart(fast_lio::restingEdge());
    fast_lio::ImuStepInput in;
    in.h = kSparse / parts;
    in.specific_force = kLevelForce;
    in.gravity_tangent = gravityTangent();
    for (int k = 0; k < kPairs; ++k) {
      fast_lio::ImuSamplePair pair;
      pair.head.stamp_ns = k * 50000000LL;
      pair.tail.stamp_ns = (k + 1) * 50000000LL;
      pair.head.gyro_cov = pair.tail.gyro_cov = fast_lio::nominalReadingCovariance(psd.gyr, kDt);
      pair.head.force_cov = pair.tail.force_cov = fast_lio::nominalReadingCovariance(psd.acc, kDt);
      for (int part = 0; part < parts; ++part) {
        window.openScan();
        const fast_lio::ExactImuStep23 step = sampledStep(in, psd, pair, parts);
        window.accumulateSubstep(in, pair, kZero, kLevelForce, psd, step.phi, step.qd);
        window.noteScan(true);
      }
    }
    return window;
  };
  const ImuSpecificForceWindow whole = rest(1);
  const ImuSpecificForceWindow split = rest(2);
  const double t = whole.duration();
  ASSERT_NEAR(t, 1.0, 1e-12);
  ASSERT_NEAR(split.duration(), t, 1e-12);
  const double q_g = psd.gyr.x();
  const double q_bg = psd.b_gyr.x();
  const double samples = kSparse * kSparse * (q_g / kDt) * (kPairs - 0.5);
  EXPECT_NEAR(samples / q_g, 9.75, 1e-12);
  const Eigen::Matrix3d turn = (samples + q_bg * t * t * t / 3.0) * Eigen::Matrix3d::Identity();
  EXPECT_LT((whole.errorCovariance().topLeftCorner<3, 3>() - turn).cwiseAbs().maxCoeff(), 1e-12 * turn(0, 0));
  const double scale = whole.errorCovariance().cwiseAbs().maxCoeff();
  EXPECT_LT((split.errorCovariance() - whole.errorCovariance()).cwiseAbs().maxCoeff(), 1e-12 * scale);

  const SpecificForceWindowParams params;
  const SpecificForceClosure once = whole.evaluateClosure(fast_lio::restingEdge(), params);
  const SpecificForceClosure twice = split.evaluateClosure(fast_lio::restingEdge(), params);
  ASSERT_TRUE(once.valid);
  ASSERT_TRUE(twice.valid);
  const double rate = samples / (t * t) + q_bg * t / 3.0;
  EXPECT_LT((once.rate_noise - rate * Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 1e-12 * rate);
  EXPECT_LT((twice.rate_noise - once.rate_noise).cwiseAbs().maxCoeff(), 1e-12 * rate);
  const double shared = once.shared_noise.cwiseAbs().maxCoeff();
  EXPECT_LT((twice.shared_noise - once.shared_noise).cwiseAbs().maxCoeff(), 1e-12 * shared);
}

// Two windows at rest in a row read no sample twice: the first measures and ends at its last sample (the watermark),
// the next starts at the closing edge and skips the step that reads that sample again, so it is the window of the
// samples after it alone, q_g (T - h / 2) over its own span T of 199 steps.
TEST(ImuSpecificForceWindow, TwoWindowsAtRestInARowReadNoSampleTwice)
{
  const fast_lio::ImuContinuousPsd psd = windowPsd();
  const std::int64_t period_ns = std::llround(kDt * 1e9);
  fast_lio::ImuStepInput in;
  in.h = kDt;
  in.specific_force = kLevelForce;
  in.gravity_tangent = gravityTangent();
  ImuSpecificForceWindow window;
  window.restart(fast_lio::restingEdge());
  const SpecificForceWindowParams params;
  std::vector<int> closed_after;
  for (int scan = 0; scan < 20; ++scan) {
    window.openScan();
    for (int k = 0; k < 20; ++k) {
      const fast_lio::ImuSamplePair pair = densePair(scan * 20 + k, psd);
      const fast_lio::ExactImuStep23 step = sampledStep(in, psd, pair);
      window.accumulateSubstep(in, pair, kZero, kLevelForce, psd, step.phi, step.qd);
    }
    window.noteScan(true);
    const std::optional<SpecificForceClosure> closed = window.closeIfComplete(1.0, fast_lio::restingEdge(), params);
    if (!closed)
      continue;
    closed_after.push_back(scan);
    EXPECT_NEAR(closed->duration, 1.0, 1e-12);
    window.finishClosure();
  }
  ASSERT_EQ(closed_after, std::vector<int>{9});
  EXPECT_EQ(window.sampleWatermark(), 200 * period_ns);
  const double t = window.duration();
  EXPECT_NEAR(t, 199 * kDt, 1e-12);
  const Eigen::Matrix3d turn =
    (psd.gyr.x() * (t - 0.5 * kDt) + psd.b_gyr.x() * t * t * t / 3.0) * Eigen::Matrix3d::Identity();
  EXPECT_LT((window.errorCovariance().topLeftCorner<3, 3>() - turn).cwiseAbs().maxCoeff(), 1e-12 * turn(0, 0));
}

// A leg edge reads the gyro for its lever term, (omega - b_g) x r, with the bias the filter held when it was taken. A
// window's start edge waits for its closure while the filter's gyro bias moves: read with the bias the closure's rows
// are taken at, the start and the end edge of a body that does not accelerate state the same velocity, and the vertical
// comes out exact. Left at its own bias, a change of 0.1 rad/s about x on a lever arm of (0.3238, 0, 0.2793) m moves
// the start's velocity by 0.02793 m/s, a linear acceleration of 0.02793 m/s^2 over one second: a tilt of 2.847 mrad.
TEST(ImuSpecificForceWindow, TheStartEdgeIsReadWithTheGyroBiasTheClosureIsTakenAt)
{
  const Eigen::Vector3d lever(0.3238, 0.0, 0.2793);
  const Eigen::Vector3d bias_end(0.002, -0.001, 0.0015);
  const Eigen::Vector3d bias_start = bias_end - Eigen::Vector3d(0.1, 0.0, 0.0);
  const Eigen::Vector3d legs(0.8, 0.0, 0.0);  // the legs' velocity in the IMU frame, straight and steady
  // The edge as taken with the gyro bias `bias`: the gyro reads its bias alone, the body does not turn.
  const auto edge = [&](const Eigen::Vector3d & bias, bool kinematics) {
    SpecificForceEdge e(legs + (bias_end - bias).cross(lever), kEdgeVariance, true);
    e.has_leg_kinematics = kinematics;
    e.lever_arm = lever;
    e.gyro_bias = bias;
    e.rate_body = bias_end - bias;
    e.forward_vel_body = legs;
    return e;
  };
  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  const auto tilt = [&](bool kinematics) {
    ImuSpecificForceWindow window;
    window.restart(edge(bias_start, kinematics));
    window.openScan();
    for (int k = 0; k < kWindowSteps; ++k)
      window.accumulateSubstep(kZero, bias_end, kLevelForce, kDt);
    window.noteScan(false);
    const SpecificForceClosure closure = window.evaluateClosure(edge(bias_end, true), params, kZero, bias_end);
    EXPECT_TRUE(closure.valid);
    return angle(closure.up, Eigen::Vector3d::UnitZ());
  };
  EXPECT_LT(tilt(true), 1e-12);
  EXPECT_NEAR(tilt(false), std::atan(0.1 * 0.2793 / fast_lio::G_m_s2), 1e-12);
  EXPECT_NEAR(tilt(false), 0.002847, 1e-6);
}

// The legs' errors that stay over a window, the lever arm's, the mounting rotation's and a bias of their velocity
// common to the window, are no window's own: every window and wheel update that reads the same legs reads them again.
// The closure holds them apart, r = H e + S w + v with S = across (D^T S_start - S_end) and w at unit covariance, and
// its own noise is the edges' independent part alone, which no sigma of the lever or the mounting moves. Folded into
// each window's own noise, two windows of the same legs would claim what two independent measurements do: on a unit
// prior x measured twice as x + w, w the same unit error, 1/3, where the estimate errs by 5/9. Held as the persistent
// error it is (a considered state, the update's persistent sensitivity), the claim is 1/2, its error.
TEST(ImuSpecificForceWindow, TheLegsPersistentErrorsAreTheClosuresStructureNotItsOwnNoise)
{
  const WindowWalk w = turnOnASlope();
  const WalkingWindow walking = walkingWindow(w, correlatedCovariance(1e-6));
  const SpecificForceClosure & closure = walking.closure;
  ASSERT_TRUE(closure.valid);
  const Eigen::Matrix3d now_from_start = w.end_attitude.transpose() * w.start_attitude;
  const Eigen::Matrix<double, 2, 3> across = closure.basis.transpose() / (closure.duration * closure.net_force.norm());
  const SpecificForceEdge start = walkingLegEdge(w.start_velocity, w.rate);
  SpecificForceEdge end = walkingLegEdge(w.end_velocity, w.rate);
  const Eigen::Matrix<double, 2, 9> structure = across * (now_from_start * start.structure() - end.structure());
  ASSERT_GT(structure.cwiseAbs().maxCoeff(), 0.0);
  EXPECT_LT((closure.persistent_structure - structure).cwiseAbs().maxCoeff(), 1e-9 * structure.cwiseAbs().maxCoeff());
  const Eigen::Matrix2d own =
    2.0 * kEdgeVariance * across * across.transpose() + 0.0008 * 0.0008 * Eigen::Matrix2d::Identity();
  EXPECT_LT((closure.own_noise - own).cwiseAbs().maxCoeff(), 1e-12 * own.cwiseAbs().maxCoeff());

  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  params.noise_static = 0.0008;
  end.lever_sigma *= 3.0;
  end.mount_sigma *= 3.0;
  const SpecificForceClosure looser = walking.window.evaluateClosure(end, params);
  ASSERT_TRUE(looser.valid);
  EXPECT_TRUE(looser.own_noise == closure.own_noise);
  EXPECT_GT((looser.persistent_structure - closure.persistent_structure).cwiseAbs().maxCoeff(),
            0.1 * structure.cwiseAbs().maxCoeff());

  // x measured twice as x + w: folded, each update takes w as its own unit noise.
  const double first_gain = 1.0 / 2.0;
  const double second_gain = (1.0 - first_gain) / ((1.0 - first_gain) + 1.0);
  const double folded_claim = (1.0 - first_gain) * (1.0 - second_gain);
  const double on_x = (1.0 - second_gain) * (1.0 - first_gain);
  const double on_w = -(1.0 - second_gain) * first_gain - second_gain;
  EXPECT_NEAR(folded_claim, 1.0 / 3.0, 1e-15);
  EXPECT_NEAR(on_x * on_x + on_w * on_w, 5.0 / 9.0, 1e-15);
  // Considered: after the first update the error x / 2 - w / 2 is correlated with w by -1/2; the second innovation,
  // that error plus the same w, has the variance P + 2 C + 1 = 1/2 and no correlation with the error (P + C = 0): the
  // second update takes nothing.
  const double after_first = 0.5;
  const double with_w = -0.5;
  const double innovation = after_first + 2.0 * with_w + 1.0;
  const double considered_gain = (after_first + with_w) / innovation;
  EXPECT_EQ(considered_gain, 0.0);
  EXPECT_EQ(after_first - considered_gain * innovation * considered_gain, 0.5);
}

// Ten windows in a row up a slope, each closure taken by the split update (its persistent rows as noise of its own
// until the update carries them as a considered state, ImuProcess::dependentUpdate()) and G started again at each:
// every update succeeds and claims no more than its prior P + G, the covariance stays one, and nothing compounds from
// window to window: the variance of what the closure measures falls with each window.
TEST(ImuSpecificForceWindow, TenWindowsInARowStayBounded)
{
  const WindowWalk w = straightUpASlope();
  const state_ikfom at = restState(w.end_attitude, kWorldGravity, kZero);
  StateCov P = correlatedCovariance(1e-2);
  std::vector<double> measured;
  for (int window = 0; window < 10; ++window) {
    const WalkingWindow walking = walkingWindow(w, P);
    const SpecificForceClosure & closure = walking.closure;
    ASSERT_TRUE(closure.valid) << window;
    const StateCov & G = walking.window.dependentCovariance();
    const Eigen::Matrix<double, 2, kStateDim> rows = closureRows(closure, at);
    Filter filter;
    state_ikfom state = at;
    filter.change_x(state);
    StateCov prior = walking.covariance;
    filter.change_P(prior);
    const Eigen::Matrix2d noise = closure.own_noise + 2.0 * closure.shared_noise +
                                  closure.persistent_structure * closure.persistent_structure.transpose();
    Filter::LinearUpdateStep<2> step;
    ASSERT_TRUE(filter.update_split<2>(2, rows, closureResidual(closure, at), noise, G, step)) << window;
    P = filter.get_P();
    const double scale = (walking.covariance + G).cwiseAbs().maxCoeff();
    EXPECT_GE(leastEigenvalue(walking.covariance + G - P), -1e-9 * scale) << window;
    EXPECT_GE(leastEigenvalue(P), -1e-12 * scale) << window;
    measured.push_back((rows * P * rows.transpose()).trace());
    if (window > 0) {
      EXPECT_LT(measured[window], measured[window - 1]) << window;
    }
  }
  EXPECT_GT(measured.back(), 0.0);
}

TEST(ImuSpecificForceWindow, ImuReadingCovariancePreservesOffDiagonalPsdAndStationaryScatterFloor)
{
  const Eigen::Matrix3d fallback = Eigen::Vector3d(1e-4, 2e-4, 3e-4).asDiagonal();
  const Eigen::Vector3d measured_floor(5e-4, 1e-4, 8e-4);

  // Unknown (-1 or all-zero) falls back to nominal floored by measured stationary scatter.
  const std::array<double, 9> unknown = {-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const Eigen::Matrix3d expected_fallback = Eigen::Vector3d(5e-4, 2e-4, 8e-4).asDiagonal();
  EXPECT_LT(
    (fast_lio::imuReadingCovariance(unknown, fallback, 1.0, measured_floor) - expected_fallback).cwiseAbs().maxCoeff(),
    1e-18);

  // Full off-diagonal SPD covariance is scaled and floored on the diagonal without dropping off-diagonal couplings.
  const std::array<double, 9> spd = {2e-4, 0.5e-4, -0.2e-4, 0.5e-4, 4e-4, 0.1e-4, -0.2e-4, 0.1e-4, 3e-4};
  const Eigen::Matrix3d got_spd = fast_lio::imuReadingCovariance(spd, fallback, 2.0, measured_floor);
  EXPECT_DOUBLE_EQ(got_spd(0, 0), 5e-4);  // 2 * 2e-4 = 4e-4 raised to 5e-4 floor
  EXPECT_DOUBLE_EQ(got_spd(1, 1), 8e-4);  // 2 * 4e-4 = 8e-4 > 1e-4 floor
  EXPECT_DOUBLE_EQ(got_spd(2, 2), 8e-4);  // 2 * 3e-4 = 6e-4 raised to 8e-4 floor
  EXPECT_DOUBLE_EQ(got_spd(0, 1), 1e-4);  // off-diagonal preserved and scaled
  EXPECT_DOUBLE_EQ(got_spd(0, 2), -0.4e-4);

  // Rank-deficient symmetric PSD covariance is accepted; indefinite covariance is rejected to floored fallback.
  const std::array<double, 9> rank1_psd = {4e-4, 2e-4, 0.0, 2e-4, 1e-4, 0.0, 0.0, 0.0, 0.0};
  const Eigen::Matrix3d got_psd = fast_lio::imuReadingCovariance(rank1_psd, fallback, 1.0, Eigen::Vector3d::Zero());
  EXPECT_DOUBLE_EQ(got_psd(0, 1), 2e-4);
  EXPECT_DOUBLE_EQ(got_psd(2, 2), 0.0);

  const std::array<double, 9> indefinite = {1e-4, 3e-4, 0.0, 3e-4, 1e-4, 0.0, 0.0, 0.0, 1e-4};
  EXPECT_LT((fast_lio::imuReadingCovariance(indefinite, fallback, 1.0, measured_floor) - expected_fallback)
              .cwiseAbs()
              .maxCoeff(),
            1e-18);
}

TEST(ImuSpecificForceWindow, DependentClosureCarriesSixRigidLegColumnsIn13DAndBoundsTotalCovariance)
{
  const WindowWalk w = turnOnASlope();
  SpecificForceEdge start_edge = walkingLegEdge(w.start_velocity, w.rate);
  SpecificForceEdge end_edge = walkingLegEdge(w.end_velocity, w.rate);
  start_edge.coherent_bias_root_imu = Eigen::Vector3d(0.03, 0.015, 0.01).asDiagonal();
  end_edge.coherent_bias_root_imu = start_edge.coherent_bias_root_imu;

  const fast_lio::ImuContinuousPsd psd = windowPsd();
  const StateCov base_prior = correlatedCovariance(1e-5);
  ImuSpecificForceWindow prototype;
  prototype.restart(start_edge);
  prototype.openScan();
  StateCov propagated = base_prior;
  const double turn_rate = w.rate.norm();
  const Eigen::Vector3d axis = w.rate / turn_rate;
  fast_lio::ImuStepInput in;
  in.h = kDt;
  in.rate = w.rate;
  in.gravity_tangent = gravityTangent();
  for (int k = 0; k < kWindowSteps; ++k) {
    in.rotation = w.start_attitude * Eigen::AngleAxisd(turn_rate * k * kDt, axis).toRotationMatrix();
    in.specific_force = w.forces[static_cast<std::size_t>(k)];
    const fast_lio::ImuSamplePair pair = densePair(k, psd);
    const fast_lio::ExactImuStep23 step = sampledStep(in, psd, pair);
    prototype.accumulateSubstep(in, pair, w.rate, in.specific_force, psd, step.phi, step.qd);
    propagated = (step.phi * propagated * step.phi.transpose() + step.qd).eval();
  }
  prototype.noteScan(false);
  SpecificForceWindowParams params;
  params.lin_accel_comp = true;
  params.noise_static = 0.0008;
  const SpecificForceClosure closure = prototype.evaluateClosure(end_edge, params);
  ASSERT_TRUE(closure.valid);
  ASSERT_GT(closure.persistent_structure.leftCols<6>().norm(), 0.0);
  ASSERT_GT(closure.persistent_structure.rightCols<3>().norm(), 0.0);

  const StateCov G = prototype.dependentCovariance();
  const state_ikfom at = restState(w.end_attitude, kWorldGravity, kZero);
  const Eigen::Matrix<double, 2, kStateDim> H = closureRows(closure, at);
  const Eigen::Vector2d residual = closureResidual(closure, at);
  const Eigen::MatrixXd dependent_root = squareRoot(G);
  const Eigen::MatrixXd shared_root = squareRoot(closure.shared_noise).leftCols<2>();
  const Eigen::Matrix2d noise = closure.own_noise + 2.0 * closure.shared_noise;

  for (const Correlation correlation :
       {Correlation::kNone, Correlation::kAlong, Correlation::kAgainst, Correlation::kOblique}) {
    const Eigen::MatrixXd shared = shared_root * sharedDirections(H * dependent_root, correlation);
    Filter filter;
    state_ikfom state = at;
    filter.change_x(state);
    StateCov prior = propagated;
    filter.change_P(prior);

    // Window 1 closure at t = 1.0 s via 13D update_split (same arguments ImuProcess::dependentUpdate passes).
    Filter::LinearUpdateStep<2> step1;
    ASSERT_TRUE(filter.update_split<2>(
      2, H, residual, noise, G, step1, nullptr, &closure.persistent_structure, &closure.shared_noise, 1.0));
    ASSERT_NE(filter.calibrationHistory(), nullptr);
    EXPECT_TRUE(filter.calibrationHistory()->leftCols<7>().isZero(0.0));
    const Eigen::Matrix<double, kStateDim, 6> expected_j1 = -step1.gain * closure.persistent_structure.leftCols<6>();
    EXPECT_LT((filter.calibrationHistory()->rightCols<6>() - expected_j1).cwiseAbs().maxCoeff(), 1e-14);

    const StateCov indep1 = step1.transition * (propagated - G) * step1.transition.transpose() +
                            step1.gain * closure.own_noise * step1.gain.transpose();
    const Eigen::MatrixXd driven1 = step1.transition * dependent_root - step1.gain * shared;
    const Eigen::Matrix<double, kStateDim, 3> xi1 = -step1.gain * closure.persistent_structure.rightCols<3>();
    const StateCov truth_stoch1 = indep1 + driven1 * driven1.transpose() + xi1 * xi1.transpose();
    const StateCov truth_total1 = truth_stoch1 + expected_j1 * expected_j1.transpose();
    const double scale1 = truth_total1.cwiseAbs().maxCoeff();
    EXPECT_GE(leastEigenvalue(filter.get_P() - truth_stoch1), -1e-12 * scale1) << static_cast<int>(correlation);
    EXPECT_GE(leastEigenvalue(filter.totalCovariance() - truth_total1), -1e-12 * scale1)
      << static_cast<int>(correlation);

    // Window 2 closure at t = 2.2 s (within the 5 s gait horizon, independent IMU window G = 0 for clarity).
    Filter::LinearUpdateStep<2> step2;
    ASSERT_TRUE(filter.update_split<2>(2,
                                       H,
                                       Eigen::Vector2d::Zero(),
                                       closure.own_noise,
                                       StateCov::Zero(),
                                       step2,
                                       nullptr,
                                       &closure.persistent_structure,
                                       nullptr,
                                       2.2));
    const Eigen::Matrix<double, kStateDim, 6> expected_j2 =
      step2.transition * expected_j1 - step2.gain * closure.persistent_structure.leftCols<6>();
    EXPECT_LT((filter.calibrationHistory()->rightCols<6>() - expected_j2).cwiseAbs().maxCoeff(), 1e-14);

    const StateCov indep2 = step2.transition * (indep1 + driven1 * driven1.transpose()) * step2.transition.transpose() +
                            step2.gain * closure.own_noise * step2.gain.transpose();
    // Exact 1st-order Gauss-Markov (OU, tau = 5 s) gait correlation between t = 1.0 s and t = 2.2 s (dt = 1.2 s).
    const double rho = Filter::gaitBiasDecay(1.2);
    const double innov = std::sqrt(std::max(0.0, 1.0 - rho * rho));
    const Eigen::Matrix<double, kStateDim, 3> xi2_carried =
      step2.transition * xi1 - rho * step2.gain * closure.persistent_structure.rightCols<3>();
    const Eigen::Matrix<double, kStateDim, 3> xi2_fresh =
      -innov * step2.gain * closure.persistent_structure.rightCols<3>();
    const StateCov truth_total2 = indep2 + xi2_carried * xi2_carried.transpose() + xi2_fresh * xi2_fresh.transpose() +
                                  expected_j2 * expected_j2.transpose();
    EXPECT_GE(leastEigenvalue(filter.totalCovariance() - truth_total2), -1e-12 * scale1)
      << static_cast<int>(correlation);
  }
}

// Live M20 forensic regression (60-scan shared feedback + fused 5-row static gravity + zero_rate closure):
// (1) Across 60 scans (6.0 s) with per-scan IMU prediction, LiDAR onSharedFeedbackCov, and wheel onSharedFeedback,
//     window.dependentCovariance() dominates the exact 23D IMU-driven error Gram while keeping P_dep(ba, ba)
//     at O(1) random walk (< 2x of 60 * q_ba, zero 2^60 blowup and zero wheelImuPrior double-addition).
// (2) On a closed resting window, the fused 5-row static update (2-row gravity + 3-row zero_rate with block
//     Cauchy-Schwarz joint shared noise) dominates the exact post-closure ground-truth error covariance across all
//     16 adversarial correlation combinations while avoiding the 3.5x sequential double-split P_ba inflation.
TEST(ImuSpecificForceWindow, SixtyScanSharedFeedbackAndFusedStaticClosureStayTightAndDominateTruth)
{
  constexpr int kScans = 60;
  constexpr double kStep = 0.1;
  constexpr int kVelIdx = decltype(state_ikfom::vel)::IDX;
  fast_lio::ImuContinuousPsd psd;
  psd.gyr = Eigen::Vector3d::Constant(2.85e-7);
  psd.acc = Eigen::Vector3d::Constant(2.3e-5);
  psd.b_gyr = Eigen::Vector3d::Constant(2.0e-10);
  psd.b_acc = Eigen::Vector3d::Constant(3.0e-9);

  ImuSpecificForceWindow window;
  window.restart(fast_lio::restingEdge());
  Eigen::MatrixXd E_dep = Eigen::MatrixXd::Zero(kStateDim, kScans * (kStateDim + 5));
  int cols = 0;

  for (int s = 0; s < kScans; ++s) {
    fast_lio::ImuStepInput in;
    in.h = kStep;
    in.gravity_tangent = gravityTangent();
    in.specific_force = Eigen::Vector3d(0.0, 0.0, fast_lio::G_m_s2);
    const fast_lio::ImuSamplePair pair = densePair(s, psd, kStep);
    const fast_lio::ExactImuStep23 disc = sampledStep(in, psd, pair);
    window.openScan();
    window.accumulateSubstep(in, pair, Eigen::Vector3d::Zero(), in.specific_force, psd, disc.phi, disc.qd);
    window.noteScan(true);

    E_dep.leftCols(cols) = disc.phi * E_dep.leftCols(cols);
    const Eigen::MatrixXd qRoot = squareRoot(disc.qd);
    E_dep.middleCols<kStateDim>(cols) = qRoot.leftCols<kStateDim>();
    cols += kStateDim;

    // LiDAR deskew shared feedback on pose/rot (no direct ba feedback) + contracting pose transition.
    StateCov tLidar = StateCov::Identity();
    tLidar.topLeftCorner<6, 6>() *= 0.65;
    Eigen::Matrix<double, kStateDim, 2> kLidar = Eigen::Matrix<double, kStateDim, 2>::Zero();
    kLidar(2, 0) = 0.08;
    kLidar(4, 1) = 0.03;
    const Eigen::Matrix2d rLidarShared = 1e-6 * Eigen::Matrix2d::Identity();
    window.onSharedFeedbackCov(tLidar, kLidar * rLidarShared * kLidar.transpose());
    E_dep.leftCols(cols) = tLidar * E_dep.leftCols(cols);
    E_dep.middleCols<2>(cols) = -1e-3 * kLidar;
    cols += 2;

    // Wheel shared feedback on velocity/attitude (no direct ba feedback) + contracting vel transition.
    StateCov tWheel = StateCov::Identity();
    tWheel.block<3, 3>(kVelIdx, kVelIdx) *= 0.55;
    Eigen::Matrix<double, kStateDim, 3> kWheel = Eigen::Matrix<double, kStateDim, 3>::Zero();
    kWheel.middleRows<3>(kVelIdx) = 0.35 * Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d rWheelShared = 4e-6 * Eigen::Matrix3d::Identity();
    window.onSharedFeedback(tWheel, kWheel, rWheelShared);
    E_dep.leftCols(cols) = tWheel * E_dep.leftCols(cols);
    E_dep.middleCols<3>(cols) = -2e-3 * kWheel;
    cols += 3;
  }

  const StateCov G_true = E_dep.leftCols(cols) * E_dep.leftCols(cols).transpose();
  const StateCov G_rep = window.dependentCovariance();
  const double gScale = std::max(1e-12, G_true.cwiseAbs().maxCoeff());
  EXPECT_GE(leastEigenvalue(G_rep - G_true), -1e-12 * gScale);
  const double exactBaWalk = kScans * kStep * psd.b_acc(0);
  EXPECT_LT(G_rep(kAccelBias, kAccelBias), 25.0 * exactBaWalk);
  EXPECT_LT(G_rep(kAccelBias, kAccelBias), 1e-6);  // < 2.5% of M20 init_ba_cov = 4.0e-5!

  // Now evaluate the 6.0 s static closure and run the fused 5-row (gravity + zero_rate) dependent update.
  SpecificForceWindowParams params;
  params.noise_static = 0.0008;
  const SpecificForceClosure closure = window.evaluateClosure(fast_lio::restingEdge(), params);
  ASSERT_TRUE(closure.valid);
  ASSERT_TRUE(closure.all_static);

  StateCov P0 = StateCov::Zero();
  P0.diagonal().head<3>().setConstant(1e-4);
  P0.diagonal().segment<3>(3).setConstant(1e-4);
  P0.diagonal().segment<3>(kVelIdx).setConstant(1e-3);
  P0.diagonal().segment<3>(kGyroBias).setConstant(1e-6);
  P0.diagonal().segment<3>(kAccelBias).setConstant(4.0e-5);
  P0.diagonal().tail<2>().setConstant(1e-5);
  const StateCov P = P0 + G_rep;

  const state_ikfom at = restState(Eigen::Matrix3d::Identity(), kWorldGravity, kZero);
  Eigen::Matrix<double, 5, kStateDim> H5 = Eigen::Matrix<double, 5, kStateDim>::Zero();
  H5.topRows<2>() = closureRows(closure, at);
  H5.block<3, 3>(2, kGyroBias).setIdentity();
  Eigen::Matrix<double, 5, 1> r5 = Eigen::Matrix<double, 5, 1>::Zero();
  r5.head<2>() = closureResidual(closure, at);
  r5.tail<3>() = closure.mean_rate;
  Eigen::Matrix<double, 5, 5> own5 = Eigen::Matrix<double, 5, 5>::Zero();
  own5.topLeftCorner<2, 2>() = closure.own_noise;
  Eigen::Matrix<double, 5, 5> shared5 = Eigen::Matrix<double, 5, 5>::Zero();
  const double a = std::sqrt(std::max(0.0, closure.shared_noise.trace()));
  const double b = closure.duration * std::sqrt(std::max(0.0, closure.rate_noise.trace()));
  const double alpha = (a > 0.0 && b > 0.0) ? (b / a) : 0.0;
  shared5.topLeftCorner<2, 2>() = (1.0 + alpha) * closure.shared_noise;
  shared5.bottomRightCorner<3, 3>() = (alpha > 0.0 ? (1.0 + 1.0 / alpha) : 1.0) * closure.rate_noise;

  Filter fused;
  state_ikfom stFused = at;
  fused.change_x(stFused);
  fused.change_P(P);
  Filter::LinearUpdateStep<5> step5;
  ASSERT_TRUE(fused.update_split<5>(5, H5, r5, own5 + 2.0 * shared5, G_rep, step5, nullptr, nullptr, &shared5));

  // Fused 5-row closure keeps P_ba tight (< 4.2e-5 vs sequential double-split > 1.5e-4!).
  EXPECT_LT(fused.get_P()(kAccelBias, kAccelBias), 4.2e-5);

  const auto psdRoot2 = [](const Eigen::Matrix2d & m) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(0.5 * (m + m.transpose()));
    return (eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
            eig.eigenvectors().transpose())
      .eval();
  };
  const auto psdRoot3 = [](const Eigen::Matrix3d & m) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(0.5 * (m + m.transpose()));
    return (eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
            eig.eigenvectors().transpose())
      .eval();
  };
  const Eigen::MatrixXd depRoot = squareRoot(G_true);
  const Eigen::Matrix2d gravRoot = psdRoot2(closure.shared_noise);
  const Eigen::Matrix3d rateRoot = psdRoot3(closure.rate_noise);
  const std::array<Correlation, 4> correlations{
    Correlation::kNone, Correlation::kAlong, Correlation::kAgainst, Correlation::kOblique};
  for (const Correlation gc : correlations) {
    for (const Correlation rc : correlations) {
      const Eigen::MatrixXd gShared = gravRoot * sharedDirections(H5.topRows<2>() * depRoot, gc);
      const Eigen::MatrixXd rShared = rateRoot * sharedDirections(H5.bottomRows<3>() * depRoot, rc);
      Eigen::MatrixXd jointShared = Eigen::MatrixXd::Zero(5, depRoot.cols());
      jointShared.topRows<2>() = gShared;
      jointShared.bottomRows<3>() = rShared;
      const StateCov indep =
        step5.transition * P0 * step5.transition.transpose() + step5.gain * own5 * step5.gain.transpose();
      const Eigen::MatrixXd driven = step5.transition * depRoot - step5.gain * jointShared;
      const StateCov truth = indep + driven * driven.transpose();
      const double sc = truth.cwiseAbs().maxCoeff();
      EXPECT_GE(leastEigenvalue(fused.get_P() - truth), -1e-12 * sc);
    }
  }
}
