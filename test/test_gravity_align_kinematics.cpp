#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <string>

#include "gravity_align_kinematics.hpp"
#include "imu_tilt_reference.hpp"
#include "stationary_gravity_rows.hpp"

using fast_lio::ImuTiltLegEdge;
using fast_lio::ImuTiltReference;
using fast_lio::ImuTiltReferenceParams;
using fast_lio::ImuTiltWindowRejection;
using fast_lio::kLegEdgeMinSamples;
using fast_lio::kLegEdgeStandstillSpeed;
using fast_lio::leanOfAcceleration;
using fast_lio::legEdgeValid;
using fast_lio::legEdgeVariance;
using fast_lio::legEdgeVelocity;
using fast_lio::levellingSigma;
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

// The doorway case: the legs read ~0 while the IMU says the body moves — that is
// the bridge's "cannot measure", not a measurement. Parked and reading 0 is fine.
TEST(GravityAlignKinematics, LegEdgeIsInvalidWhenZeroOnAMovingBody)
{
  EXPECT_TRUE(legEdgeValid(10, 0.86, false));
  EXPECT_TRUE(legEdgeValid(10, 0.0, true));
  EXPECT_FALSE(legEdgeValid(10, 0.0, false));
  EXPECT_FALSE(legEdgeValid(10, 0.5 * kLegEdgeStandstillSpeed, false));
  EXPECT_FALSE(legEdgeValid(kLegEdgeMinSamples - 1, 0.86, false));
  EXPECT_TRUE(legEdgeValid(kLegEdgeMinSamples, 0.86, false));
  EXPECT_FALSE(legEdgeValid(10, kNaN, false));
  EXPECT_FALSE(legEdgeValid(10, kNaN, true));
}

TEST(GravityAlignKinematics, LegEdgeVarianceIsExactZeroOnlyWhenParked)
{
  EXPECT_DOUBLE_EQ(legEdgeVariance(0.0, true, 0.15), 0.0);
  EXPECT_DOUBLE_EQ(legEdgeVariance(0.0, false, 0.15), 0.15 * 0.15);
  EXPECT_DOUBLE_EQ(legEdgeVariance(1.0, true, 0.15), 0.15 * 0.15);
  EXPECT_DOUBLE_EQ(legEdgeVariance(1.0, false, 0.15), 0.15 * 0.15);
}

// ── Sigma ────────────────────────────────────────────────────────────────────
// The sigma answers only "is the body static?".
TEST(GravityAlignKinematics, LevellingSigmaFollowsTheBody)
{
  EXPECT_DOUBLE_EQ(levellingSigma(true, 0.01, 0.045), 0.01);
  EXPECT_DOUBLE_EQ(levellingSigma(false, 0.01, 0.045), 0.045);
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
