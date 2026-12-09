#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "export_imu_substep.hpp"
#include "gravity_align_kinematics.hpp"
#include "ikfom_esekf_extern.hpp"
#include "imu_tilt_reference.hpp"
#include "scan_coherent_pose_noise.hpp"
#include "stationary_gravity_rows.hpp"

namespace
{
constexpr double kG = 9.81;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int kImuHz = 200;
constexpr double kDt = 1.0 / kImuHz;
const Eigen::Vector3d kDown(0.0, 0.0, -1.0);
const Eigen::Vector3d kAccel(0.0, 0.0, kG);
const Eigen::Vector3d kZero = Eigen::Vector3d::Zero();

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

TEST(ImuSpecificForceWindow, WalkingNonZeroBiasGainContractsAndDominatesFactorGram)
{
  constexpr int kScans = 180;
  constexpr int kSubsteps = 20;
  constexpr double kScanDt = kSubsteps * kDt;
  constexpr int kPosIdx = decltype(state_ikfom::pos)::IDX;
  constexpr int kVelIdx = decltype(state_ikfom::vel)::IDX;
  fast_lio::ImuContinuousPsd psd;
  psd.gyr = Eigen::Vector3d::Constant(2.85e-7);
  psd.acc = Eigen::Vector3d::Constant(2.3e-5);
  psd.b_gyr = Eigen::Vector3d::Constant(2.0e-7);
  psd.b_acc = Eigen::Vector3d::Constant(3.0e-9);
  const fast_lio::ImuContinuousPsd walks{kZero, kZero, psd.b_gyr, psd.b_acc};

  const auto polarFactor = [](const Eigen::MatrixXd & m) -> Eigen::MatrixXd {
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(m, Eigen::ComputeThinU | Eigen::ComputeThinV);
    return svd.matrixU() * svd.matrixV().transpose();
  };
  const auto psdSquareRoot = [](const Eigen::MatrixXd & m) -> Eigen::MatrixXd {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(0.5 * (m + m.transpose()));
    return eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
           eig.eigenvectors().transpose();
  };
  const auto velWorldAt = [](double t) -> Eigen::Vector3d {
    return Eigen::Vector3d(0.90 + 0.35 * std::sin(1.10 * t), 0.25 * std::cos(0.90 * t), 0.18 * std::sin(1.35 * t));
  };

  StateCov P_indep = StateCov::Zero();
  P_indep.diagonal().segment<3>(kPosIdx).setConstant(1.0e-3);
  P_indep.diagonal().segment<3>(kRotation).setConstant(2.0e-4);
  P_indep.diagonal().segment<6>(6).setConstant(1.0e-6);
  P_indep.diagonal().segment<3>(kVelIdx).setConstant(2.0e-3);
  P_indep.diagonal().segment<3>(kGyroBias).setConstant(1.5e-5);
  P_indep.diagonal().segment<3>(kAccelBias).setConstant(4.0e-5);
  P_indep.diagonal().segment<2>(kGravity).setConstant(5.0e-7);

  Eigen::Matrix3d rot = SO3::exp(Eigen::Vector3d(-0.48, 0.52, 0.0)).toRotationMatrix();
  Eigen::Vector3d pos = Eigen::Vector3d::Zero();
  Filter live;
  state_ikfom st = restState(rot, kWorldGravity, kZero);
  st.vel = velWorldAt(0.0);
  live.change_x(st);
  live.change_P(P_indep);
  live.restartUpdateTransition();

  SpecificForceWindowParams winParams;
  winParams.accel_tol = 0.25;
  winParams.noise_static = 0.0;
  winParams.vel_sigma_scale = 1.0;
  winParams.lin_accel_comp = true;
  winParams.reference = fast_lio::G_m_s2;
  winParams.acc_psd = psd.acc.maxCoeff();
  winParams.gyr_psd = psd.gyr.maxCoeff();
  winParams.b_acc_psd = psd.b_acc.maxCoeff();
  winParams.edge_gap_s = 0.2;

  const auto makeWalkEdge = [](const Eigen::Vector3d & v_imu, std::int64_t stamp_ns) {
    SpecificForceEdge edge(v_imu, 0.045 * 0.045, true);
    edge.has_leg_kinematics = true;
    edge.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
    edge.gyro_end_cov = 2.0e-5 * Eigen::Matrix3d::Identity();
    edge.first_wheel_stamp_ns = stamp_ns - 100000000LL;
    edge.last_wheel_stamp_ns = stamp_ns;
    edge.first_imu_stamp_ns = stamp_ns - 5000000LL;
    edge.last_imu_stamp_ns = stamp_ns;
    return edge;
  };

  ImuSpecificForceWindow window;
  window.restart(makeWalkEdge(rot.transpose() * velWorldAt(0.0), 0));

  // Each scan allocates 23 columns in E_imu for that scan's IMU-driven error sources.
  Eigen::MatrixXd E_imu = Eigen::MatrixXd::Zero(kStateDim, (kScans + 2) * kStateDim);
  int usedCols = 0;
  int windowStartCol = 0;
  int gravityClosures = 0;
  bool sawNonZeroWheelBiasGain = false;

  for (int s = 0; s < kScans; ++s) {
    const double t0 = s * kScanDt;
    const double t1 = (s + 1) * kScanDt;
    window.openScan();
    StateCov phiScan = StateCov::Identity();
    StateCov qdScanTrue = StateCov::Zero();
    std::int64_t lastImuStampNs = 0;

    for (int sub = 0; sub < kSubsteps; ++sub) {
      const std::int64_t stepIdx = static_cast<std::int64_t>(s) * kSubsteps + sub;
      const double ts0 = stepIdx * kDt;
      const double ts1 = (stepIdx + 1) * kDt;
      const double tsMid = ts0 + 0.5 * kDt;
      const Eigen::Vector3d rate =
        rot.transpose() * Eigen::Vector3d(0.12 * std::cos(3.2 * tsMid), 0.12 * std::sin(3.7 * tsMid), 1.25);
      const Eigen::Matrix3d rotMid = rot * SO3::exp(0.5 * kDt * rate).toRotationMatrix();
      const Eigen::Matrix3d rotNext = rot * SO3::exp(kDt * rate).toRotationMatrix();
      const Eigen::Vector3d v0 = velWorldAt(ts0);
      const Eigen::Vector3d v1 = velWorldAt(ts1);
      const Eigen::Vector3d specificForce = rotMid.transpose() * ((v1 - v0) / kDt - kWorldGravity);

      fast_lio::ImuStepInput in;
      in.h = kDt;
      in.rotation = rot;
      in.rate = rate;
      in.specific_force = specificForce;
      in.gravity_tangent = gravityTangent();

      const fast_lio::ImuSamplePair pair = densePair(stepIdx, psd, kDt);
      lastImuStampNs = pair.tail.stamp_ns;
      fast_lio::ExactImuStep23 step;
      fast_lio::fillExactImuTransition23(in, step.phi);
      StateCov qdWalks = StateCov::Zero();
      fast_lio::fillExactImuNoise23(in, walks, qdWalks);
      StateCov qdReading = StateCov::Zero();
      fast_lio::addSampledReadingNoise23(
        step.phi, pair.head.gyro_cov + pair.tail.gyro_cov, pair.head.force_cov + pair.tail.force_cov, 1.0, qdReading);
      step.qd = qdWalks + qdReading;
      const StateCov cross = live.consumeSampleFeedbackCrossBudget(pair.head.stamp_ns, qdReading, step.phi);
      const StateCov qdTotal = step.qd + cross;

      pos += 0.5 * (v0 + v1) * kDt;
      rot = rotNext;
      live.predict_exact_imu_step(pos, SO3(Eigen::Quaterniond(rot)), v1, step.phi, qdTotal, kDt);
      window.accumulateSubstep(in, pair, in.rate, in.specific_force, psd, step.phi, qdTotal);

      phiScan = (step.phi * phiScan).eval();
      qdScanTrue = 0.5 * (step.phi * qdScanTrue * step.phi.transpose() +
                          (step.phi * qdScanTrue * step.phi.transpose()).transpose()) +
                   step.qd;
    }

    const Eigen::Vector3d velWorld = velWorldAt(t1);
    P_indep = 0.5 * (phiScan * P_indep * phiScan.transpose() + (phiScan * P_indep * phiScan.transpose()).transpose());
    if (usedCols > 0) {
      E_imu.leftCols(usedCols) = (phiScan * E_imu.leftCols(usedCols)).eval();
    }
    const int scanCol = usedCols;
    E_imu.middleCols<kStateDim>(scanCol) = psdSquareRoot(qdScanTrue);
    usedCols += kStateDim;

    const auto checkDominance = [&](const char * tag) {
      const StateCov pTrue = P_indep + E_imu.leftCols(usedCols) * E_imu.leftCols(usedCols).transpose();
      const double scale = std::max(1e-12, pTrue.cwiseAbs().maxCoeff());
      EXPECT_GE(leastEigenvalue(live.get_P() - pTrue), -1e-12 * scale) << tag << " scan=" << s;
    };
    checkDominance("predict");

    // 5-row LiDAR pose observation (cycling attitude axes so all 6 pose DoFs are persistently observed).
    Filter::SplitJac<5> hLidar = Filter::SplitJac<5>::Zero();
    hLidar.block<3, 3>(0, kPosIdx).setIdentity();
    hLidar(3, kRotation + (s % 3)) = 1.0;
    hLidar(4, kRotation + ((s + 1) % 3)) = 1.0;
    Filter::SplitNoise<5> rLidarOwn = Filter::SplitNoise<5>::Zero();
    rLidarOwn.diagonal() << 2.5e-3, 2.5e-3, 4.0e-3, 3.0e-4, 3.0e-4;
    const Filter::SplitNoise<5> rLidarShared = 2.0e-8 * Filter::SplitNoise<5>::Identity();
    const StateCov gLidar = E_imu.middleCols<kStateDim>(scanCol) * E_imu.middleCols<kStateDim>(scanCol).transpose();
    live.noteMeasurementImuStamp(lastImuStampNs);
    const double gammaL = live.optimalSplitGamma<5>(5, hLidar, rLidarOwn, rLidarShared, gLidar, nullptr, t1);
    Filter::LinearUpdateStep<5> stepL;
    ASSERT_TRUE(live.update_split<5>(5,
                                     hLidar,
                                     Filter::SplitVec<5>::Zero(),
                                     rLidarOwn + (1.0 + 1.0 / gammaL) * rLidarShared,
                                     gammaL * gLidar,
                                     stepL,
                                     nullptr,
                                     nullptr,
                                     &rLidarShared,
                                     t1));
    StateCov takenL;
    ASSERT_TRUE(live.takeUpdateTransition(takenL));
    window.onSharedFeedbackCov(stepL.transition, stepL.gain * rLidarShared * stepL.gain.transpose());

    P_indep =
      stepL.transition * P_indep * stepL.transition.transpose() + stepL.gain * rLidarOwn * stepL.gain.transpose();
    const Eigen::MatrixXd uL = polarFactor(hLidar * E_imu.middleCols<kStateDim>(scanCol));
    E_imu.leftCols(usedCols) = (stepL.transition * E_imu.leftCols(usedCols)).eval();
    E_imu.middleCols<kStateDim>(scanCol).noalias() += stepL.gain * psdSquareRoot(rLidarShared) * uL;
    checkDominance("lidar");

    // 3-row wheel velocity update with R_wheel_shared / R_wheel_own = 1e-4.
    const Eigen::Matrix3d rWorld = live.get_x().rot.toRotationMatrix();
    Filter::SplitJac<3> hWheel = Filter::SplitJac<3>::Zero();
    hWheel.block<3, 3>(0, kRotation) = fast_lio::imu_step_detail::skew(rWorld.transpose() * velWorld);
    hWheel.block<3, 3>(0, kVelIdx) = rWorld.transpose();
    hWheel.block<3, 3>(0, kGyroBias) = -fast_lio::imu_step_detail::skew(Eigen::Vector3d(0.3238, 0.0, 0.2793));
    const Filter::SplitNoise<3> rWheelOwn = 2.5e-2 * Eigen::Matrix3d::Identity();
    const Filter::SplitNoise<3> rWheelShared = 1.0e-4 * rWheelOwn;
    const StateCov pBeforeWheel = live.get_P();
    live.noteMeasurementImuStamp(lastImuStampNs);
    const StateCov & recent = live.wheelImuPrior(t0 + 0.02, t1);
    const double gammaW = live.optimalSplitGamma<3>(3, hWheel, rWheelOwn, rWheelShared, recent, nullptr, t1);
    Filter::LinearUpdateStep<3> stepW;
    ASSERT_TRUE(live.update_split<3>(3,
                                     hWheel,
                                     Eigen::Vector3d::Zero(),
                                     rWheelOwn + (1.0 + 1.0 / gammaW) * rWheelShared,
                                     gammaW * recent,
                                     stepW,
                                     nullptr,
                                     nullptr,
                                     &rWheelShared,
                                     t1));
    StateCov takenW;
    ASSERT_TRUE(live.takeUpdateTransition(takenW));
    window.onSharedFeedback(stepW.transition, stepW.gain, rWheelShared);

    if (stepW.gain.middleRows<3>(kAccelBias).norm() > 1e-6 && stepW.gain.middleRows<2>(kGravity).norm() > 1e-7) {
      sawNonZeroWheelBiasGain = true;
    }
    const StateCov pAfterWheel = live.get_P();
    for (int i = 0; i < 3; ++i) {
      EXPECT_LE(pAfterWheel(kAccelBias + i, kAccelBias + i), pBeforeWheel(kAccelBias + i, kAccelBias + i) + 1e-18)
        << "wheel ba inflation at scan=" << s << " axis=" << i;
    }
    for (int i = 0; i < 2; ++i) {
      EXPECT_LE(pAfterWheel(kGravity + i, kGravity + i), pBeforeWheel(kGravity + i, kGravity + i) + 1e-18)
        << "wheel grav inflation at scan=" << s << " axis=" << i;
    }

    P_indep =
      stepW.transition * P_indep * stepW.transition.transpose() + stepW.gain * rWheelOwn * stepW.gain.transpose();
    const Eigen::MatrixXd uW = polarFactor(hWheel * E_imu.middleCols<kStateDim>(scanCol));
    E_imu.leftCols(usedCols) = (stepW.transition * E_imu.leftCols(usedCols)).eval();
    E_imu.middleCols<kStateDim>(scanCol).noalias() += stepW.gain * psdSquareRoot(rWheelShared) * uW;
    checkDominance("wheel");

    // Windowed walking gravity alignment with R_grav_shared / R_grav_own = 5e-3.
    window.noteScan(false);
    const SpecificForceEdge endEdge = makeWalkEdge(rWorld.transpose() * velWorld, lastImuStampNs);
    const auto found = window.closeIfComplete(
      1.0, endEdge, winParams, live.get_x().ba, live.get_x().bg, live.get_P().block<3, 3>(kGyroBias, kGyroBias));
    if (found && found->valid) {
      ++gravityClosures;
      Filter::SplitJac<2> hGrav = closureRows(*found, live.get_x());
      const Eigen::Matrix2d rGravOwn = found->own_noise;
      const Eigen::Matrix2d rGravShared = 5.0e-3 * rGravOwn;
      const StateCov pBeforeGrav = live.get_P();
      const StateCov & gWin = window.dependentCovariance();
      const double gammaG = live.optimalSplitGamma<2>(2, hGrav, rGravOwn, rGravShared, gWin, nullptr, t1);
      Filter::LinearUpdateStep<2> stepG;
      ASSERT_TRUE(live.update_split<2>(2,
                                       hGrav,
                                       Eigen::Vector2d::Zero(),
                                       rGravOwn + (1.0 + 1.0 / gammaG) * rGravShared,
                                       gammaG * gWin,
                                       stepG,
                                       nullptr,
                                       nullptr,
                                       &rGravShared,
                                       t1));
      StateCov takenG;
      ASSERT_TRUE(live.takeUpdateTransition(takenG));
      window.onDependentUpdate(stepG.transition, stepG.gain, rGravShared, gammaG);
      window.finishClosure();

      const StateCov pAfterGrav = live.get_P();
      for (int i = 0; i < 3; ++i) {
        EXPECT_LE(pAfterGrav(kAccelBias + i, kAccelBias + i), pBeforeGrav(kAccelBias + i, kAccelBias + i) + 1e-18)
          << "gravity_walk ba inflation at scan=" << s << " axis=" << i;
        EXPECT_LE(pAfterGrav(kVelIdx + i, kVelIdx + i), 1.05 * pBeforeGrav(kVelIdx + i, kVelIdx + i))
          << "gravity_walk vel inflation at scan=" << s << " axis=" << i;
      }
      for (int i = 0; i < 2; ++i) {
        EXPECT_LE(pAfterGrav(kGravity + i, kGravity + i), pBeforeGrav(kGravity + i, kGravity + i) + 1e-18)
          << "gravity_walk grav inflation at scan=" << s << " axis=" << i;
      }

      const int winCols = usedCols - windowStartCol;
      P_indep =
        stepG.transition * P_indep * stepG.transition.transpose() + stepG.gain * rGravOwn * stepG.gain.transpose();
      const Eigen::MatrixXd uG = polarFactor(hGrav * E_imu.middleCols(windowStartCol, winCols));
      E_imu.leftCols(usedCols) = (stepG.transition * E_imu.leftCols(usedCols)).eval();
      E_imu.middleCols(windowStartCol, winCols).noalias() += stepG.gain * psdSquareRoot(rGravShared) * uG;
      checkDominance("gravity_walk");
      windowStartCol = usedCols;
    }
  }

  ASSERT_TRUE(sawNonZeroWheelBiasGain);
  EXPECT_GE(gravityClosures, 8);
  const StateCov pTrueFinal = P_indep + E_imu.leftCols(usedCols) * E_imu.leftCols(usedCols).transpose();
  for (int i = 0; i < 3; ++i) {
    EXPECT_LT(live.get_P()(kAccelBias + i, kAccelBias + i) / pTrueFinal(kAccelBias + i, kAccelBias + i), 1.25)
      << "final ba tightness axis=" << i;
  }
  for (int i = 0; i < 2; ++i) {
    EXPECT_LT(live.get_P()(kGravity + i, kGravity + i) / pTrueFinal(kGravity + i, kGravity + i), 1.25)
      << "final grav tightness axis=" << i;
  }
}

TEST(ScanDeskewSplit, PostGravityClosureBoundaryTailPreventsNextScanLidarCovarianceDoubling)
{
  namespace fe = fast_lio::fe;
  constexpr int kScans =
    14;  // Scans 0..12 (13 scans = 1.30 s) close static gravity+rate; Scan 13 is post-closure Scan 14
  constexpr int kSubsteps = 5;
  constexpr double kStepDt = 0.02;
  constexpr double kScanDt = kSubsteps * kStepDt;
  constexpr int kPosIdx = decltype(state_ikfom::pos)::IDX;
  constexpr int kVelIdx = decltype(state_ikfom::vel)::IDX;

  fast_lio::ImuContinuousPsd psd;
  psd.gyr = Eigen::Vector3d::Constant(2.85e-7);
  psd.acc = Eigen::Vector3d::Constant(2.30e-5);
  psd.b_gyr = Eigen::Vector3d::Constant(2.0e-10);
  psd.b_acc = Eigen::Vector3d::Constant(3.0e-9);
  const fast_lio::ImuContinuousPsd walks{kZero, kZero, psd.b_gyr, psd.b_acc};
  const Eigen::Matrix3d gyroCov = fast_lio::nominalReadingCovariance(psd.gyr, kStepDt);
  const Eigen::Matrix3d forceCov = fast_lio::nominalReadingCovariance(psd.acc, kStepDt);
  const double sigmaGyr = std::sqrt(gyroCov(0, 0));
  const double sigmaAcc = std::sqrt(forceCov(0, 0));

  const auto metricTrace23 = [](const StateCov & m) -> double {
    double sum = 0.0;
    for (int idx = 0; idx < kStateDim; ++idx) {
      double w = 1.0;
      if ((idx >= 15 && idx < 18) || idx >= 21) {
        w = 10000.0;
      } else if (idx >= 18 && idx < 21) {
        w = 1000.0;
      } else if (idx >= 3 && idx < 12) {
        w = 100.0;
      }
      sum += w * std::max(0.0, m(idx, idx));
    }
    return sum;
  };

  struct StationaryClusteredLidar
  {
    lio_slam_core::LidarDeskewUpdate scan;
    lio_slam_core::HitKeyframePrior prior;
    lio_slam_core::SaturatedLidarNormalEquations<6> equations;
    Filter filter;

    StationaryClusteredLidar()
    {
      prior.deskew = &scan;
      std::array<double, kStateDim> limit{};
      filter.init_dyn_share_context(
        nullptr,
        nullptr,
        nullptr,
        [](void * ptr, state_ikfom &, esekfom::dyn_share_datastruct<double> & data) {
          auto & self = *static_cast<StationaryClusteredLidar *>(ptr);
          data.pose_equations = &self.equations;
          data.keyframes = &self.prior;
        },
        this,
        1,
        limit.data());
    }
    void close()
    {
      double solveTime = 0.0;
      filter.update_iterated_dyn_share_modified(1.0, solveTime);
      ASSERT_TRUE(scan.closed);
    }
  };

  StateCov p0 = StateCov::Zero();
  p0.diagonal().segment<3>(kPosIdx).setConstant(1.0e-6);
  p0.diagonal().segment<3>(kRotation).setConstant(2.0e-5);
  p0.diagonal().segment<6>(6).setConstant(1.0e-8);
  p0.diagonal().segment<3>(kVelIdx).setConstant(1.0e-3);
  p0.diagonal().segment<3>(kGyroBias).setConstant(1.0e-2);
  p0.diagonal().segment<3>(kAccelBias).setConstant(1.0e-8);
  p0.diagonal().segment<2>(kGravity).setConstant(1.0e-2);

  state_ikfom initState = restState(Eigen::Matrix3d::Identity(), kWorldGravity, kZero);
  StationaryClusteredLidar live;
  StationaryClusteredLidar noTail;
  for (StationaryClusteredLidar * m : {&live, &noTail}) {
    m->filter.change_x(initState);
    m->filter.change_P(p0);
    m->filter.resetCalibration();
    m->filter.restartLinearSteps();
    m->filter.restartUpdateTransition();
  }

  fast_lio::ScanImuBoundary boundaryLive;
  fast_lio::ScanImuBoundary boundaryNoTail;
  boundaryLive.seed(0, 0);
  boundaryNoTail.seed(0, 0);
  StateCov seedTail = StateCov::Zero();
  {
    fast_lio::ImuStepInput seedIn;
    seedIn.h = kStepDt;
    seedIn.specific_force = kLevelForce;
    seedIn.gravity_tangent = gravityTangent();
    fast_lio::fillExactImuNoise23(seedIn, psd, seedTail);
  }
  live.filter.seedImuSourcesAtMapSeed(seedTail, 0.0, 0.0);
  noTail.filter.seedImuSourcesAtMapSeed(seedTail, 0.0, 0.0);

  ImuSpecificForceWindow winLive;
  ImuSpecificForceWindow winNoTail;
  winLive.setEnabled(true);
  winNoTail.setEnabled(true);
  winLive.restart(fast_lio::restingEdge());
  winNoTail.restart(fast_lio::restingEdge());

  lio_slam_core::ClusterWoodburySolver<6> solver(8, 4, 1);
  std::vector<lio_slam_core::ClusterPlaneUncertainty> planes(3);
  const std::array<Eigen::Vector3d, 3> normals = {
    Eigen::Vector3d::UnitZ(), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY()};
  const std::array<Eigen::Vector3d, 3> centers = {
    Eigen::Vector3d(3.0, 1.5, -1.0), Eigen::Vector3d(6.0, 0.5, 0.8), Eigen::Vector3d(1.2, 5.5, 0.7)};
  for (std::size_t c = 0; c < 3; ++c) {
    planes[c].normal = normals[c];
    planes[c].center = centers[c];
    planes[c].e1 = normals[c].cross(Eigen::Vector3d(0.37, -0.51, 0.78)).normalized();
    planes[c].e2 = normals[c].cross(planes[c].e1);
    planes[c].sigma_plane_sq = 0.0;
    planes[c].c_e1 = 0.0;
    planes[c].c_e2 = 0.0;
  }
  std::vector<lio_slam_core::ClusterLidarRow<6>> lidarRows(6);
  for (int i = 0; i < 6; ++i) {
    const std::size_t c = static_cast<std::size_t>(i / 2);
    const double sign = (i % 2 == 0) ? -1.0 : 1.0;
    const Eigen::Vector3d pt = planes[c].center + sign * planes[c].e1 + 0.5 * sign * planes[c].e2;
    lidarRows[i].cluster = c;
    lidarRows[i].time = (i < 2) ? 0.010 : ((i < 4) ? 0.050 : 0.085);
    lidarRows[i].diagonalVariance = 1.0e-6;
    lidarRows[i].point = pt;
    lidarRows[i].h.head<3>() = planes[c].normal;
    lidarRows[i].h.tail<3>() = pt.cross(planes[c].normal);
    lidarRows[i].residual = 0.0;
  }

  // Exact factor-Gram truth tracking every raw IMU sample (including shared boundary sample 65 at T_13 = 1.30 s),
  // 4-point Gauss-Legendre continuous bias-walk nodes, and independent sensor noises.
  constexpr int kTotalSubsteps = kScans * kSubsteps;
  constexpr int kMaxCols = kStateDim + (kTotalSubsteps + 2) * 6 + kTotalSubsteps * 24 + kScans * 16 + 16;
  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(kStateDim, kMaxCols);
  E.leftCols(kStateDim) = squareRoot(p0).leftCols<kStateDim>();
  int nextCol = kStateDim;
  std::vector<int> sampleCol(kTotalSubsteps + 1, -1);
  sampleCol[0] = nextCol;
  nextCol += 6;

  Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(6, kMaxCols);
  Eigen::MatrixXd rateInt = Eigen::MatrixXd::Zero(3, kMaxCols);

  const auto checkExactDominance = [&](const char * stage, int s) {
    const StateCov pTrue = E.leftCols(nextCol) * E.leftCols(nextCol).transpose();
    const double scale = std::max(1e-12, pTrue.cwiseAbs().maxCoeff());
    EXPECT_GE(leastEigenvalue(live.filter.get_P() - pTrue), -1e-12 * scale) << stage << " scan=" << s;
  };

  for (int s = 0; s < kScans; ++s) {
    const double t0 = s * kScanDt;
    const double t1 = (s + 1) * kScanDt;
    const bool winArmed = (s <= 12);
    if (winArmed) {
      winLive.openScan();
      winNoTail.openScan();
    }
    live.filter.restartLinearSteps();
    live.filter.restartUpdateTransition();
    noTail.filter.restartLinearSteps();
    noTail.filter.restartUpdateTransition();

    fe::ScanImuCompound exportLive;
    fe::ScanImuCompound exportNoTail;
    exportLive.tStartNs = fast_lio::exportStampNs(t0);
    exportNoTail.tStartNs = exportLive.tStartNs;
    std::int64_t lastStampNs = 0;
    int colsAfterHeadSubstep = nextCol;
    int colsBeforeTailSubstep = nextCol;

    for (int sub = 0; sub < kSubsteps; ++sub) {
      if (sub == 1) {
        colsAfterHeadSubstep = nextCol;
      }
      if (sub == kSubsteps - 1) {
        colsBeforeTailSubstep = nextCol;
      }
      const int stepIdx = s * kSubsteps + sub;
      const std::int64_t headNs = static_cast<std::int64_t>(stepIdx) * 20000000LL;
      const std::int64_t tailNs = static_cast<std::int64_t>(stepIdx + 1) * 20000000LL;
      lastStampNs = tailNs;
      boundaryLive.observe(headNs);
      boundaryLive.observe(tailNs);
      boundaryNoTail.observe(headNs);
      boundaryNoTail.observe(tailNs);

      fast_lio::ImuStepInput in;
      in.h = kStepDt;
      in.specific_force = kLevelForce;
      in.gravity_tangent = gravityTangent();
      fast_lio::ImuSamplePair pair;
      pair.head = {headNs, gyroCov, forceCov};
      pair.tail = {tailNs, gyroCov, forceCov};

      fast_lio::ExactImuStep23 step;
      fast_lio::fillExactImuTransition23(in, step.phi);
      StateCov qdWalks = StateCov::Zero();
      fast_lio::fillExactImuNoise23(in, walks, qdWalks);
      StateCov qdRead = StateCov::Zero();
      fast_lio::addSampledReadingNoise23(step.phi, 2.0 * gyroCov, 2.0 * forceCov, 1.0, qdRead);
      step.qd = qdWalks + qdRead;

      const StateCov qdLive = step.qd + live.filter.consumeSampleFeedbackCrossBudget(headNs, qdRead, step.phi);
      const StateCov qdNoTail = step.qd + noTail.filter.consumeSampleFeedbackCrossBudget(headNs, qdRead, step.phi);

      const Eigen::Matrix<double, 6, 3> mapBefore = winLive.gyroBiasMap();
      const double winDurBefore = winLive.duration();

      live.filter.predict_exact_imu_step(kZero, SO3(), kZero, step.phi, qdLive, kStepDt);
      noTail.filter.predict_exact_imu_step(kZero, SO3(), kZero, step.phi, qdNoTail, kStepDt);
      if (winArmed) {
        winLive.accumulateSubstep(in, pair, kZero, kLevelForce, psd, step.phi, qdLive);
        winNoTail.accumulateSubstep(in, pair, kZero, kLevelForce, psd, step.phi, qdNoTail);
      }

      std::int64_t cursorLive = headNs;
      std::int64_t cursorNoTail = headNs;
      fast_lio::stageExportSubstep(exportLive,
                                   cursorLive,
                                   tailNs,
                                   live.filter.predict_transition(),
                                   live.filter.predict_step_noise(),
                                   fast_lio::ExportStepEnd{},
                                   Filter::kConsiderThetaCols);
      fast_lio::stageExportSubstep(exportNoTail,
                                   cursorNoTail,
                                   tailNs,
                                   noTail.filter.predict_transition(),
                                   noTail.filter.predict_step_noise(),
                                   fast_lio::ExportStepEnd{},
                                   Filter::kConsiderThetaCols);

      // Exact physical factor-Gram propagation (including shared boundary sample 65 between Scan 13 and Scan 14!).
      const int colHead = sampleCol[static_cast<std::size_t>(stepIdx)];
      ASSERT_GE(colHead, 0);
      const int colTail = nextCol;
      sampleCol[static_cast<std::size_t>(stepIdx + 1)] = colTail;
      nextCol += 6;
      const int colsBeforeWalks = nextCol;

      E.leftCols(colsBeforeWalks) = (step.phi * E.leftCols(colsBeforeWalks)).eval();
      Eigen::Matrix<double, kStateDim, 3> bG = step.phi.middleCols<3>(kGyroBias);
      bG.middleRows<3>(kGyroBias).setZero();
      Eigen::Matrix<double, kStateDim, 3> bA = step.phi.middleCols<3>(kAccelBias);
      bA.middleRows<3>(kAccelBias).setZero();
      E.middleCols<3>(colHead) += 0.5 * sigmaGyr * bG;
      E.middleCols<3>(colTail) += 0.5 * sigmaGyr * bG;
      E.middleCols<3>(colHead + 3) += 0.5 * sigmaAcc * bA;
      E.middleCols<3>(colTail + 3) += 0.5 * sigmaAcc * bA;

      fast_lio::ExactWindowStep winStep;
      if (winArmed) {
        winStep = fast_lio::computeExactWindowStep(
          in, psd, Eigen::Matrix3d::Identity(), winDurBefore * Eigen::Matrix3d::Identity(), mapBefore);
        Z.leftCols(colsBeforeWalks) = (winStep.f_ww * Z.leftCols(colsBeforeWalks)).eval();
        Z.middleCols<3>(colHead) += 0.5 * sigmaGyr * winStep.f_wn.leftCols<3>();
        Z.middleCols<3>(colTail) += 0.5 * sigmaGyr * winStep.f_wn.leftCols<3>();
        Z.middleCols<3>(colHead + 3) += 0.5 * sigmaAcc * winStep.f_wn.rightCols<3>();
        Z.middleCols<3>(colTail + 3) += 0.5 * sigmaAcc * winStep.f_wn.rightCols<3>();
        rateInt.middleCols<3>(colHead) += 0.5 * kStepDt * sigmaGyr * Eigen::Matrix3d::Identity();
        rateInt.middleCols<3>(colTail) += 0.5 * kStepDt * sigmaGyr * Eigen::Matrix3d::Identity();
      }

      const Eigen::Matrix<double, 6, 3> mapAfter = winStep.f_ww * mapBefore + winStep.f_wbg;
      for (const auto & rule : fast_lio::imu_step_detail::gaussLegendre4()) {
        const auto node = fast_lio::imu_step_detail::noiseNode(in, rule);
        const double tau = 0.5 * kStepDt * (1.0 + rule[0]);
        const double rest = kStepDt - tau;
        const double weight = 0.5 * kStepDt * rule[1];
        const double rootBg = std::sqrt(weight * psd.b_gyr(0));
        const double rootBa = std::sqrt(weight * psd.b_acc(0));
        const int cBg = nextCol;
        const int cBa = nextCol + 3;
        nextCol += 6;
        for (std::size_t a = 0; a < fast_lio::imu_step_detail::kNoisedBlocks.size(); ++a) {
          const int rowBlk = fast_lio::imu_step_detail::kNoisedBlocks[a];
          E.block<3, 3>(rowBlk, cBg) = rootBg * node.gain.block<3, 3>(3 * a, 6);
          E.block<3, 3>(rowBlk, cBa) = rootBa * node.gain.block<3, 3>(3 * a, 9);
        }
        if (winArmed) {
          Eigen::Matrix<double, 6, 3> wbgRest = Eigen::Matrix<double, 6, 3>::Zero();
          wbgRest.topRows<3>() = -rest * Eigen::Matrix3d::Identity();
          wbgRest.bottomRows<3>() = -0.5 * rest * rest * fast_lio::imu_step_detail::skew(kLevelForce);
          Z.middleCols<3>(cBg) = rootBg * (wbgRest - mapAfter);
          Z.middleCols<3>(cBa).bottomRows<3>() = -rootBa * (winDurBefore + tau) * Eigen::Matrix3d::Identity();
          rateInt.middleCols<3>(cBg) = -rootBg * (winDurBefore + tau) * Eigen::Matrix3d::Identity();
        }
      }
    }
    checkExactDominance("after_predict", s);

    // Clustered LiDAR update on Scan s.
    const auto eq = solver.solve(lidarRows, planes);
    live.filter.noteMeasurementImuStamp(lastStampNs);
    const auto supLive = boundaryLive.finish(exportLive.tStartNs, lastStampNs, lastStampNs);
    const StateCov procLive = fast_lio::scanProcessNoise(exportLive);
    const StateCov headLive =
      fast_lio::scanProcessNoise(exportLive, nullptr, fast_lio::ScanImuBoundary::none, supLive.head_end);
    const StateCov tailLive =
      supLive.fresh_tail ? fast_lio::scanProcessNoise(exportLive, nullptr, supLive.tail_start) : procLive;
    const StateCov pBeforeLidarLive = live.filter.get_P();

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
      solver.deskewScore(lidarRows, kScanDt, live.scan.gyro_psd, live.scan.accel_psd, live.scan.tail_start);
    live.scan.shared.topLeftCorner<6, 6>() = scoreLive.noise;
    live.scan.tail_shared.topLeftCorner<6, 6>() = scoreLive.tail_noise;
    live.scan.velocity.topRows<6>() = scoreLive.velocity;
    live.scan.has_shared = !scoreLive.noise.isZero(0.0);

    // Run parallel noTail filter (`tail_shared_noise = nullptr`, `auto_deskew_gamma = false`).
    noTail.filter.noteMeasurementImuStamp(lastStampNs);
    const auto supNoTail = boundaryNoTail.finish(exportNoTail.tStartNs, lastStampNs, lastStampNs);
    const StateCov procNoTail = fast_lio::scanProcessNoise(exportNoTail);
    const StateCov headNoTail =
      fast_lio::scanProcessNoise(exportNoTail, nullptr, fast_lio::ScanImuBoundary::none, supNoTail.head_end);
    const StateCov tailNoTail =
      supNoTail.fresh_tail ? fast_lio::scanProcessNoise(exportNoTail, nullptr, supNoTail.tail_start) : procNoTail;
    const StateCov pBeforeLidarNoTail = noTail.filter.get_P();
    noTail.equations = eq;
    noTail.scan = lio_slam_core::LidarDeskewUpdate{};
    noTail.prior.deskew = &noTail.scan;
    noTail.scan.process = noTail.filter.beginLidarImuSources(
      procNoTail, headNoTail, tailNoTail, supNoTail.fresh_tail, supNoTail.continuous);
    if (supNoTail.continuous && supNoTail.fresh_tail) {
      noTail.scan.tail_start = std::max(0.0, static_cast<double>(supNoTail.tail_start - exportNoTail.tStartNs) / 1e9);
    }
    noTail.scan.duration = kScanDt;
    noTail.scan.auto_deskew_gamma = false;
    noTail.scan.gyro_psd = psd.gyr.maxCoeff();
    noTail.scan.accel_psd = psd.acc.maxCoeff();
    const auto scoreNoTail =
      solver.deskewScore(lidarRows, kScanDt, noTail.scan.gyro_psd, noTail.scan.accel_psd, noTail.scan.tail_start);
    noTail.scan.shared.topLeftCorner<6, 6>() = scoreNoTail.noise;
    noTail.scan.tail_shared.topLeftCorner<6, 6>() = scoreNoTail.tail_noise;
    noTail.scan.velocity.topRows<6>() = scoreNoTail.velocity;
    noTail.scan.has_shared = !scoreNoTail.noise.isZero(0.0);

    if (s == 13) {
      // (a) Scan 14 (`s == 13`) immediately after Scan 13's gravity closure:
      // With boundary `tail_shared_noise`, `deskew.process` does NOT clamp to `P_`.
      EXPECT_LT(metricTrace23(live.scan.process), 0.1 * metricTrace23(pBeforeLidarLive));
      // Without `tail_shared_noise`, full-window feedback overflows `metricTrace(P_)` and clamps to `P_`!
      EXPECT_NEAR(metricTrace23(noTail.scan.process), metricTrace23(pBeforeLidarNoTail), 1e-12);
    }

    live.close();
    noTail.close();

    if (s == 13) {
      // (b) Scan 14 LiDAR posterior does NOT jump `P_vel` or `P_grav` (whereas `noTail` jumps both!).
      const StateCov pAfterLidarLive = live.filter.get_P();
      const StateCov pAfterLidarNoTail = noTail.filter.get_P();
      for (int axis = 0; axis < 3; ++axis) {
        EXPECT_LE(pAfterLidarLive(kVelIdx + axis, kVelIdx + axis), pBeforeLidarLive(kVelIdx + axis, kVelIdx + axis))
          << "vel axis=" << axis;
      }
      for (int axis = 0; axis < 2; ++axis) {
        EXPECT_LE(pAfterLidarLive(kGravity + axis, kGravity + axis), pBeforeLidarLive(kGravity + axis, kGravity + axis))
          << "grav axis=" << axis;
      }
      EXPECT_GT(pAfterLidarNoTail(kGravity, kGravity), 1.5 * pBeforeLidarNoTail(kGravity, kGravity));
    }

    // Exact physical factor-Gram update for timed LiDAR rows: split shared deskew noise causally into the three
    // disjoint substep supports Head `[0, 0.020]` (which reads start boundary sample `s*5`, including shared boundary
    // sample 65 on Scan 14), Mid `[0.020, 0.080]` (strictly interior to Scan s), and Tail `[0.080, 0.100]` (which reads
    // scan-end boundary sample `(s+1)*5`), each under worst-case SVD polar adversarial cross-correlation.
    const auto psdRoot6 = [](const Eigen::Matrix<double, 6, 6> & m) {
      const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(0.5 * (m + m.transpose()));
      return (eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
              eig.eigenvectors().transpose())
        .eval();
    };
    const auto & lu = live.filter.clusteredPoseUpdate();
    const auto stat = lio_slam_core::whitenLidarStatistic(eq);
    const Eigen::Matrix<double, 6, 6> rLidarInd =
      Eigen::Matrix<double, 6, 6>::Identity() +
      stat.whiten * live.scan.independent.topLeftCorner<6, 6>() * stat.whiten.transpose();
    const Eigen::Matrix<double, 6, 6> rLidarIndRoot = psdRoot6(rLidarInd);
    const auto scoreAt020 = solver.deskewScore(lidarRows, kScanDt, live.scan.gyro_psd, live.scan.accel_psd, 0.020);
    const auto scoreAt080 = solver.deskewScore(lidarRows, kScanDt, live.scan.gyro_psd, live.scan.accel_psd, 0.080);
    const Eigen::Matrix<double, 6, 6> rAfter020 = stat.whiten * scoreAt020.tail_noise * stat.whiten.transpose();
    const Eigen::Matrix<double, 6, 6> rAfter080 = stat.whiten * scoreAt080.tail_noise * stat.whiten.transpose();
    const Eigen::Matrix<double, 6, 6> rHeadRoot = psdRoot6(lu.sharedNoise - rAfter020);
    const Eigen::Matrix<double, 6, 6> rMidRoot = psdRoot6(rAfter020 - rAfter080);
    const Eigen::Matrix<double, 6, 6> rTailRoot = psdRoot6(rAfter080);
    const int scanFirstCol = sampleCol[static_cast<std::size_t>(s * kSubsteps)];
    const int headSpan = colsAfterHeadSubstep - scanFirstCol;
    const int midSpan = colsBeforeTailSubstep - colsAfterHeadSubstep;
    const int tailSpan = nextCol - colsBeforeTailSubstep;
    ASSERT_GE(headSpan, 6);
    ASSERT_GE(midSpan, 6);
    ASSERT_GE(tailSpan, 6);
    E.leftCols(nextCol) = (lu.aTop18 * E.leftCols(nextCol)).eval();
    const auto applyPolar = [&](const Eigen::Matrix<double, 6, 6> & root, int colStart, int colSpan) {
      const Eigen::MatrixXd crossM = root * lu.gain.transpose() * E.middleCols(colStart, colSpan);
      const Eigen::JacobiSVD<Eigen::MatrixXd> svd(crossM, Eigen::ComputeFullU | Eigen::ComputeThinV);
      const Eigen::MatrixXd uMat = svd.matrixU() * svd.matrixV().transpose();
      E.middleCols(colStart, colSpan).noalias() += lu.gain * root * uMat;
    };
    applyPolar(rHeadRoot, scanFirstCol, headSpan);
    applyPolar(rMidRoot, colsAfterHeadSubstep, midSpan);
    applyPolar(rTailRoot, colsBeforeTailSubstep, tailSpan);
    E.middleCols<6>(nextCol) = -lu.gain * rLidarIndRoot;
    nextCol += 6;
    checkExactDominance("after_lidar", s);

    if (winArmed) {
      StateCov transLive;
      ASSERT_TRUE(live.filter.takeUpdateTransition(transLive));
      winLive.onSharedFeedbackCov(transLive, live.scan.shared_feedback_cov);
      winLive.noteScan(true);

      StateCov transNoTail;
      ASSERT_TRUE(noTail.filter.takeUpdateTransition(transNoTail));
      winNoTail.onSharedFeedbackCov(transNoTail, noTail.scan.shared_feedback_cov);
      winNoTail.noteScan(true);
    }

    // At Scan 13 (`s == 12`, `T = 1.30 s`), close fused 5-row static `gravity + zero_rate` window.
    if (s == 12) {
      SpecificForceWindowParams winParams;
      winParams.noise_static = 0.0;
      const SpecificForceClosure clLive = winLive.evaluateClosure(fast_lio::restingEdge(), winParams);
      const SpecificForceClosure clNoTail = winNoTail.evaluateClosure(fast_lio::restingEdge(), winParams);
      ASSERT_TRUE(clLive.valid && clLive.all_static);
      ASSERT_TRUE(clNoTail.valid && clNoTail.all_static);
      EXPECT_GT(clLive.tail_shared_noise.trace(), 0.0);
      EXPECT_GT(clLive.tail_rate_noise.trace(), 0.0);
      EXPECT_LT(clLive.tail_shared_noise.trace(), 0.05 * clLive.shared_noise.trace());
      EXPECT_LT(clLive.tail_rate_noise.trace(), 0.05 * clLive.rate_noise.trace());

      // Verify exact window factor-Gram parity before the 5-row update.
      EXPECT_LT(
        (Z.leftCols(nextCol) * Z.leftCols(nextCol).transpose() - winLive.errorCovariance()).cwiseAbs().maxCoeff(),
        1e-16);
      const Eigen::MatrixXd vRate = rateInt.leftCols(nextCol) / clLive.duration;
      EXPECT_LT((vRate * vRate.transpose() - clLive.rate_noise).cwiseAbs().maxCoeff(), 1e-16);

      Eigen::Matrix<double, 5, kStateDim> h5 = Eigen::Matrix<double, 5, kStateDim>::Zero();
      h5.topRows<2>() = closureRows(clLive, live.filter.get_x());
      h5.block<3, 3>(2, kGyroBias).setIdentity();
      const Eigen::Matrix<double, 5, 1> r5 = Eigen::Matrix<double, 5, 1>::Zero();
      Eigen::Matrix<double, 5, 5> own5 = Eigen::Matrix<double, 5, 5>::Zero();
      own5.topLeftCorner<2, 2>() = clLive.own_noise;

      const auto buildShared5 = [](const Eigen::Matrix2d & gSh, const Eigen::Matrix3d & rSh, double dur) {
        Eigen::Matrix<double, 5, 5> out = Eigen::Matrix<double, 5, 5>::Zero();
        const double a = std::sqrt(std::max(0.0, gSh.trace()));
        const double b = std::max(0.0, dur) * std::sqrt(std::max(0.0, rSh.trace()));
        if (a > 0.0 && b > 0.0) {
          const double alpha = b / a;
          out.topLeftCorner<2, 2>() = (1.0 + alpha) * gSh;
          out.bottomRightCorner<3, 3>() = (1.0 + 1.0 / alpha) * rSh;
        } else {
          out.topLeftCorner<2, 2>() = gSh;
          out.bottomRightCorner<3, 3>() = rSh;
        }
        return out;
      };
      const Eigen::Matrix<double, 5, 5> shared5 = buildShared5(clLive.shared_noise, clLive.rate_noise, clLive.duration);
      const Eigen::Matrix<double, 5, 5> tailShared5 =
        buildShared5(clLive.tail_shared_noise, clLive.tail_rate_noise, clLive.duration);

      live.filter.noteMeasurementImuStamp(lastStampNs);
      const StateCov & gWinLive = winLive.dependentCovariance();
      const double gamma5 = live.filter.optimalSplitGamma<5>(5, h5, own5, shared5, gWinLive, nullptr, t1);
      Filter::LinearUpdateStep<5> step5;
      ASSERT_TRUE(live.filter.update_split<5>(5,
                                              h5,
                                              r5,
                                              own5 + (1.0 + 1.0 / gamma5) * shared5,
                                              gamma5 * gWinLive,
                                              step5,
                                              nullptr,
                                              nullptr,
                                              &shared5,
                                              t1,
                                              &tailShared5));
      StateCov taken5;
      ASSERT_TRUE(live.filter.takeUpdateTransition(taken5));
      winLive.onDependentUpdate(step5.transition, step5.gain, shared5, gamma5);

      noTail.filter.noteMeasurementImuStamp(lastStampNs);
      const StateCov & gWinNoTail = winNoTail.dependentCovariance();
      const double gamma5NoTail = noTail.filter.optimalSplitGamma<5>(5, h5, own5, shared5, gWinNoTail, nullptr, t1);
      Filter::LinearUpdateStep<5> step5NoTail;
      ASSERT_TRUE(noTail.filter.update_split<5>(5,
                                                h5,
                                                r5,
                                                own5 + (1.0 + 1.0 / gamma5NoTail) * shared5,
                                                gamma5NoTail * gWinNoTail,
                                                step5NoTail,
                                                nullptr,
                                                nullptr,
                                                &shared5,
                                                t1,
                                                nullptr));
      StateCov taken5NoTail;
      ASSERT_TRUE(noTail.filter.takeUpdateTransition(taken5NoTail));
      winNoTail.onDependentUpdate(step5NoTail.transition, step5NoTail.gain, shared5, gamma5NoTail);

      // Update exact physical factor-Gram truth `E` through the 5-row closure (conditioning boundary sample 65!).
      const Eigen::Vector3d qVec = clLive.duration * kLevelForce;
      const Eigen::Matrix<double, 2, 3> across = clLive.basis.transpose() / (clLive.duration * fast_lio::G_m_s2);
      Eigen::Matrix<double, 2, 6> rowsZ;
      rowsZ.leftCols<3>() = -across * fast_lio::imu_step_detail::skew(qVec);
      rowsZ.rightCols<3>() = across;
      const int colsBefore5 = nextCol;
      Eigen::MatrixXd v5 = Eigen::MatrixXd::Zero(5, colsBefore5 + 2);
      v5.block(0, 0, 2, colsBefore5) = rowsZ * Z.leftCols(colsBefore5);
      v5.block(2, 0, 3, colsBefore5) = rateInt.leftCols(colsBefore5) / clLive.duration;
      const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> ownEig(clLive.own_noise);
      v5.block<2, 2>(0, colsBefore5) = ownEig.eigenvectors() *
                                       ownEig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
                                       ownEig.eigenvectors().transpose();
      nextCol = colsBefore5 + 2;
      E.leftCols(nextCol) = (step5.transition * E.leftCols(nextCol) - step5.gain * v5).eval();
      checkExactDominance("after_gravity_closure", s);
    }
  }
}

// Pillar 5.D behavioral regression test:
// Over a 260-substep (1.30 s, 200 Hz) resting window with 13 intermediate LiDAR updates attenuating G_rot via
// followFilterUpdates / onSharedFeedbackCov (matching sc=4618 post_ramp), ImuSpecificForceWindow's 6x3 cov_wr_
// and open-sample cov_wr_tail produce an exact Gram-PSD 5x5 static_shared5 & static_tail_shared5 matching the
// explicit truth-factor Gram covariance to < 1e-13 with 1.000x shared_noise (zero scalar Cauchy-Schwarz inflation),
// and evaluating the resting 5-row closure at fixed_gamma = 1.0 restores single-step tilt correction on a 0.063 deg
// pitch residual to > 0.025 deg (> 0.020 deg gate) while strictly dominating the truth factor-Gram posterior.
TEST(SpecificForceWindowEsekf, ExactStaticShared5GramMatchesFactorOracleAndRestoresPostRampTiltGain)
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  using StateCov = Filter::cov;
  constexpr int kStateDim = 23;
  constexpr int kGyroBias = decltype(state_ikfom::bg)::IDX;
  constexpr int kScans = 13;
  constexpr int kSubsteps = 20;
  constexpr double kStepDt = 0.005;
  constexpr double kScanDt = kSubsteps * kStepDt;

  const Eigen::Vector3d kLevelForce(0.0, 0.0, fast_lio::G_m_s2);
  const fast_lio::ImuContinuousPsd psd{Eigen::Vector3d::Constant(2.85e-7),
                                       Eigen::Vector3d::Constant(2.30e-5),
                                       Eigen::Vector3d::Constant(2.0e-10),
                                       Eigen::Vector3d::Constant(3.0e-9)};
  const fast_lio::ImuContinuousPsd walks{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), psd.b_gyr, psd.b_acc};
  const double sigmaGyr = std::sqrt(psd.gyr(0) / kStepDt);
  const double sigmaAcc = std::sqrt(psd.acc(0) / kStepDt);
  const Eigen::Matrix3d gyroCov = (sigmaGyr * sigmaGyr) * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d forceCov = (sigmaAcc * sigmaAcc) * Eigen::Matrix3d::Identity();

  Eigen::Matrix<double, 3, 2> gTan = Eigen::Matrix<double, 3, 2>::Zero();
  {
    const Eigen::Vector2d zero2 = Eigen::Vector2d::Zero();
    S2 gRef(Eigen::Vector3d(0.0, 0.0, -fast_lio::G_m_s2));
    gRef.S2_Mx(gTan, zero2);
  }

  // Post-ramp prior covariance before the 1.30 s static window (matching sc=4605..4618 scale).
  StateCov p0 = StateCov::Zero();
  p0.block<3, 3>(0, 0) = 1.0e-4 * Eigen::Matrix3d::Identity();
  p0.block<3, 3>(3, 3) = Eigen::Vector3d(8.4e-7, 6.8e-7, 3.6e-6).asDiagonal();
  p0.block<3, 3>(12, 12) = 6.0e-5 * Eigen::Matrix3d::Identity();
  p0.block<3, 3>(15, 15) = 2.0e-7 * Eigen::Matrix3d::Identity();
  p0.block<3, 3>(18, 18) = 7.1e-6 * Eigen::Matrix3d::Identity();
  p0.block<2, 2>(21, 21) = 1.04e-7 * Eigen::Matrix2d::Identity();

  Filter kf;
  state_ikfom st0 = restState(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.0, 0.0, -fast_lio::G_m_s2), kZero);
  kf.change_x(st0);
  kf.change_P(p0);
  kf.restartLinearSteps();
  kf.restartUpdateTransition();

  fast_lio::ImuSpecificForceWindow win;
  win.setEnabled(true);
  win.restart(fast_lio::restingEdge());

  // Explicit truth factor columns: initial state (23) + 261 raw IMU samples (6 each) + 260 * 4 GL4 walk nodes (6 each)
  // + 13 intermediate 6D LiDAR updates (6 each) + 5-row own noise (2).
  constexpr int kTotalSubsteps = kScans * kSubsteps;
  constexpr int kMaxCols = 23 + 6 * (kTotalSubsteps + 2) + 24 * kTotalSubsteps + 6 * kScans + 8;
  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(kStateDim, kMaxCols);
  Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(6, kMaxCols);
  Eigen::MatrixXd rateInt = Eigen::MatrixXd::Zero(3, kMaxCols);
  int nextCol = 0;

  {
    const Eigen::SelfAdjointEigenSolver<StateCov> eig0(p0);
    E.leftCols<kStateDim>() =
      eig0.eigenvectors() * eig0.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() * eig0.eigenvectors().transpose();
    nextCol = kStateDim;
  }

  std::vector<int> sampleCol(static_cast<std::size_t>(kTotalSubsteps + 1), -1);
  sampleCol[0] = nextCol;
  nextCol += 6;

  // Mild 6D LiDAR pose measurement rows during parked post-ramp scans (clamps P_rot while leaving win_G[ba, bg]).
  Eigen::Matrix<double, 3, kStateDim> hLidarPos = Eigen::Matrix<double, 3, kStateDim>::Zero();
  hLidarPos.leftCols<3>().setIdentity();
  Eigen::Matrix<double, 3, kStateDim> hLidarRot = Eigen::Matrix<double, 3, kStateDim>::Zero();
  hLidarRot.block<3, 3>(0, 3).setIdentity();
  const Eigen::Matrix3d rLidarPos = 2.5e-5 * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d rLidarRot = 3.0e-6 * Eigen::Matrix3d::Identity();

  for (int s = 0; s < kScans; ++s) {
    win.openScan();
    for (int sub = 0; sub < kSubsteps; ++sub) {
      const int stepIdx = s * kSubsteps + sub;
      const std::int64_t headNs = static_cast<std::int64_t>(stepIdx) * 5000000LL;
      const std::int64_t tailNs = static_cast<std::int64_t>(stepIdx + 1) * 5000000LL;

      fast_lio::ImuStepInput in;
      in.h = kStepDt;
      in.specific_force = kLevelForce;
      in.gravity_tangent = gTan;
      fast_lio::ImuSamplePair pair;
      pair.head = {headNs, gyroCov, forceCov};
      pair.tail = {tailNs, gyroCov, forceCov};

      fast_lio::ExactImuStep23 step;
      fast_lio::fillExactImuTransition23(in, step.phi);
      StateCov qdWalks = StateCov::Zero();
      fast_lio::fillExactImuNoise23(in, walks, qdWalks);
      StateCov qdRead = StateCov::Zero();
      fast_lio::addSampledReadingNoise23(step.phi, 2.0 * gyroCov, 2.0 * forceCov, 1.0, qdRead);
      step.qd = qdWalks + qdRead;

      const Eigen::Matrix<double, 6, 3> mapBefore = win.gyroBiasMap();
      const double durBefore = win.duration();

      kf.predict_exact_imu_step(kZero, SO3(), kZero, step.phi, step.qd, kStepDt);
      win.accumulateSubstep(in, pair, kZero, kLevelForce, psd, step.phi, step.qd);

      const int colHead = sampleCol[static_cast<std::size_t>(stepIdx)];
      const int colTail = nextCol;
      sampleCol[static_cast<std::size_t>(stepIdx + 1)] = colTail;
      nextCol += 6;
      const int colsBeforeWalk = nextCol;

      E.leftCols(colsBeforeWalk) = (step.phi * E.leftCols(colsBeforeWalk)).eval();
      Eigen::Matrix<double, kStateDim, 3> bG = step.phi.middleCols<3>(kGyroBias);
      bG.middleRows<3>(kGyroBias).setZero();
      Eigen::Matrix<double, kStateDim, 3> bA = step.phi.middleCols<3>(kAccelBias);
      bA.middleRows<3>(kAccelBias).setZero();
      E.middleCols<3>(colHead) += 0.5 * sigmaGyr * bG;
      E.middleCols<3>(colTail) += 0.5 * sigmaGyr * bG;
      E.middleCols<3>(colHead + 3) += 0.5 * sigmaAcc * bA;
      E.middleCols<3>(colTail + 3) += 0.5 * sigmaAcc * bA;

      const fast_lio::ExactWindowStep winStep = fast_lio::computeExactWindowStep(
        in, psd, Eigen::Matrix3d::Identity(), durBefore * Eigen::Matrix3d::Identity(), mapBefore, durBefore);
      Z.leftCols(colsBeforeWalk) = (winStep.f_ww * Z.leftCols(colsBeforeWalk)).eval();
      Z.middleCols<3>(colHead) += 0.5 * sigmaGyr * winStep.f_wn.leftCols<3>();
      Z.middleCols<3>(colTail) += 0.5 * sigmaGyr * winStep.f_wn.leftCols<3>();
      Z.middleCols<3>(colHead + 3) += 0.5 * sigmaAcc * winStep.f_wn.rightCols<3>();
      Z.middleCols<3>(colTail + 3) += 0.5 * sigmaAcc * winStep.f_wn.rightCols<3>();
      rateInt.middleCols<3>(colHead) += 0.5 * kStepDt * sigmaGyr * Eigen::Matrix3d::Identity();
      rateInt.middleCols<3>(colTail) += 0.5 * kStepDt * sigmaGyr * Eigen::Matrix3d::Identity();

      const Eigen::Matrix<double, 6, 3> mapAfter = winStep.f_ww * mapBefore + winStep.f_wbg;
      for (const auto & rule : fast_lio::imu_step_detail::gaussLegendre4()) {
        const auto node = fast_lio::imu_step_detail::noiseNode(in, rule);
        const double tau = 0.5 * kStepDt * (1.0 + rule[0]);
        const double rest = kStepDt - tau;
        const double weight = 0.5 * kStepDt * rule[1];
        const double rootBg = std::sqrt(weight * psd.b_gyr(0));
        const double rootBa = std::sqrt(weight * psd.b_acc(0));
        const int cBg = nextCol;
        const int cBa = nextCol + 3;
        nextCol += 6;
        for (std::size_t a = 0; a < fast_lio::imu_step_detail::kNoisedBlocks.size(); ++a) {
          const int rowBlk = fast_lio::imu_step_detail::kNoisedBlocks[a];
          E.block<3, 3>(rowBlk, cBg) = rootBg * node.gain.block<3, 3>(3 * a, 6);
          E.block<3, 3>(rowBlk, cBa) = rootBa * node.gain.block<3, 3>(3 * a, 9);
        }
        Eigen::Matrix<double, 6, 3> wbgRest = Eigen::Matrix<double, 6, 3>::Zero();
        wbgRest.topRows<3>() = -rest * Eigen::Matrix3d::Identity();
        wbgRest.bottomRows<3>() = -0.5 * rest * rest * fast_lio::imu_step_detail::skew(kLevelForce);
        Z.middleCols<3>(cBg) = rootBg * (wbgRest - mapAfter);
        Z.middleCols<3>(cBa).bottomRows<3>() = -rootBa * (durBefore + tau) * Eigen::Matrix3d::Identity();
        rateInt.middleCols<3>(cBg) = -rootBg * (durBefore + tau) * Eigen::Matrix3d::Identity();
      }
    }

    // Intermediate parked LiDAR update (exact 3+3 linear steps) attenuates P_rot & win_G_rot while leaving
    // win_G[ba,bg].
    Filter::LinearUpdateStep<3> lStepPos;
    ASSERT_TRUE(kf.update_split<3>(3,
                                   hLidarPos,
                                   Eigen::Vector3d::Zero(),
                                   rLidarPos,
                                   StateCov::Zero(),
                                   lStepPos,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   (s + 1) * kScanDt));
    E.leftCols(nextCol) = (lStepPos.transition * E.leftCols(nextCol)).eval();
    E.middleCols<3>(nextCol) = -lStepPos.gain * std::sqrt(2.5e-5);
    nextCol += 3;

    Filter::LinearUpdateStep<3> lStepRot;
    ASSERT_TRUE(kf.update_split<3>(3,
                                   hLidarRot,
                                   Eigen::Vector3d::Zero(),
                                   rLidarRot,
                                   StateCov::Zero(),
                                   lStepRot,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   (s + 1) * kScanDt));
    E.leftCols(nextCol) = (lStepRot.transition * E.leftCols(nextCol)).eval();
    E.middleCols<3>(nextCol) = -lStepRot.gain * std::sqrt(3.0e-6);
    nextCol += 3;

    StateCov transL;
    ASSERT_TRUE(kf.takeUpdateTransition(transL));
    StateCov sharedFb = StateCov::Zero();
    sharedFb.block<3, 3>(kAccelBias, kAccelBias) = 3.0e-7 * Eigen::Matrix3d::Identity();
    win.onSharedFeedbackCov(transL, sharedFb);
    win.noteScan(true);
  }

  fast_lio::SpecificForceWindowParams winParams;
  winParams.noise_static = 0.0;
  const fast_lio::SpecificForceClosure cl = win.evaluateClosure(fast_lio::restingEdge(), winParams);
  ASSERT_TRUE(cl.valid && cl.all_static);
  ASSERT_NEAR(cl.duration, 1.30, 1e-12);

  // 1. Exact 5x5 factor-Gram parity on static_shared5 & static_tail_shared5, strict PD, and 1.000x shared_noise.
  const Eigen::Vector3d qVec = cl.duration * kLevelForce;
  const Eigen::Matrix<double, 2, 3> across = cl.basis.transpose() / (cl.duration * fast_lio::G_m_s2);
  Eigen::Matrix<double, 2, 6> rowsZ;
  rowsZ.leftCols<3>() = -across * fast_lio::imu_step_detail::skew(qVec);
  rowsZ.rightCols<3>() = across;

  Eigen::MatrixXd v5Shared(5, nextCol);
  v5Shared.topRows<2>() = rowsZ * Z.leftCols(nextCol);
  v5Shared.bottomRows<3>() = rateInt.leftCols(nextCol) / cl.duration;
  const Eigen::Matrix<double, 5, 5> exactGram5 = v5Shared * v5Shared.transpose();
  EXPECT_LT((cl.static_shared5 - exactGram5).cwiseAbs().maxCoeff(), 1e-13);

  // Open boundary samples at window close are head (259) and tail (260) of the final substep.
  const int openCol0 = sampleCol[static_cast<std::size_t>(kTotalSubsteps - 1)];
  const int openCol1 = sampleCol[static_cast<std::size_t>(kTotalSubsteps)];
  Eigen::Matrix<double, 5, 12> v5Open;
  v5Open.leftCols<6>() = v5Shared.middleCols<6>(openCol0);
  v5Open.rightCols<6>() = v5Shared.middleCols<6>(openCol1);
  const Eigen::Matrix<double, 5, 5> exactTailGram5 = v5Open * v5Open.transpose();
  EXPECT_LT((cl.static_tail_shared5 - exactTailGram5).cwiseAbs().maxCoeff(), 1e-13);

  const double minStaticShared5Eig =
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 5, 5>>(cl.static_shared5).eigenvalues().minCoeff();
  EXPECT_GT(minStaticShared5Eig, 0.0);
  EXPECT_DOUBLE_EQ((cl.static_shared5.topLeftCorner<2, 2>() - cl.shared_noise).cwiseAbs().maxCoeff(), 0.0);

  // Compare against old scalar Cauchy-Schwarz + optimalSplitGamma<5> control on a 0.063 deg pitch residual.
  Eigen::Matrix<double, 5, kStateDim> h5 = Eigen::Matrix<double, 5, kStateDim>::Zero();
  const fast_lio::StationaryGravityRows model = fast_lio::specificForceRows(kf.get_x(), cl.bias_map);
  h5.topRows<2>() = cl.basis.transpose() * model.jacobian;
  h5.block<2, 3>(0, kGyroBias) += cl.gyro_bias_rows;
  h5.block<3, 3>(2, kGyroBias).setIdentity();
  Eigen::Matrix<double, 5, 5> own5 = Eigen::Matrix<double, 5, 5>::Zero();
  own5.topLeftCorner<2, 2>() = cl.own_noise;

  const double tiltRad = 0.063 * M_PI / 180.0;
  const Eigen::Vector3d tiltedUp(std::sin(tiltRad), 0.0, std::cos(tiltRad));
  Eigen::Matrix<double, 5, 1> r5 = Eigen::Matrix<double, 5, 1>::Zero();
  r5.head<2>() = cl.basis.transpose() * (tiltedUp - model.predicted) + cl.residual_offset;

  const StateCov & gWin = win.dependentCovariance();
  {
    Filter kfOld = kf;
    const double a = std::sqrt(cl.shared_noise.trace());
    const double b = cl.duration * std::sqrt(cl.rate_noise.trace());
    const double alpha = b / a;
    EXPECT_GT(1.0 + alpha, 2.0);
    Eigen::Matrix<double, 5, 5> csShared5 = Eigen::Matrix<double, 5, 5>::Zero();
    csShared5.topLeftCorner<2, 2>() = (1.0 + alpha) * cl.shared_noise;
    csShared5.bottomRightCorner<3, 3>() = (1.0 + 1.0 / alpha) * cl.rate_noise;
    const double gammaOld = kfOld.optimalSplitGamma<5>(5, h5, own5, csShared5, gWin, nullptr, 1.30);
    EXPECT_LT(gammaOld, 0.60);
    Filter::LinearUpdateStep<5> stepOld;
    ASSERT_TRUE(kfOld.update_split<5>(5,
                                      h5,
                                      r5,
                                      own5 + (1.0 + 1.0 / gammaOld) * csShared5,
                                      gammaOld * gWin,
                                      stepOld,
                                      nullptr,
                                      nullptr,
                                      &csShared5,
                                      1.30));
    const Eigen::Vector3d dRotOld = Eigen::AngleAxisd(Eigen::Quaterniond(kfOld.get_x().rot.coeffs())).axis() *
                                    Eigen::AngleAxisd(Eigen::Quaterniond(kfOld.get_x().rot.coeffs())).angle();
    EXPECT_LT(dRotOld.cwiseAbs().maxCoeff() * 180.0 / M_PI, 0.015);
  }

  // 2. Theorem 5.D: exact static_shared5 + fixed_gamma = 1.0 restores max|dRPY| > 0.025 deg > 0.020 deg
  //    and strictly dominates the post-closure truth factor-Gram covariance.
  {
    Filter kfTilt = kf;
    Filter::LinearUpdateStep<5> stepTilt;
    ASSERT_TRUE(kfTilt.update_split<5>(5,
                                       h5,
                                       r5,
                                       own5 + 2.0 * cl.static_shared5,
                                       1.0 * gWin,
                                       stepTilt,
                                       nullptr,
                                       nullptr,
                                       &cl.static_shared5,
                                       1.30,
                                       &cl.static_tail_shared5));
    const Eigen::AngleAxisd aa(Eigen::Quaterniond(kfTilt.get_x().rot.coeffs()));
    const Eigen::Vector3d dRpyDeg = (aa.angle() * aa.axis()).cwiseAbs() * (180.0 / M_PI);
    EXPECT_GT(dRpyDeg.maxCoeff(), 0.025);
  }

  Filter::LinearUpdateStep<5> step5;
  ASSERT_TRUE(kf.update_split<5>(5,
                                 h5,
                                 Eigen::Matrix<double, 5, 1>::Zero(),
                                 own5 + 2.0 * cl.static_shared5,
                                 1.0 * gWin,
                                 step5,
                                 nullptr,
                                 nullptr,
                                 &cl.static_shared5,
                                 1.30,
                                 &cl.static_tail_shared5));
  const int colsBefore5 = nextCol;
  Eigen::MatrixXd v5Total = Eigen::MatrixXd::Zero(5, colsBefore5 + 2);
  v5Total.leftCols(colsBefore5) = v5Shared;
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> ownEig(cl.own_noise);
  v5Total.block<2, 2>(0, colsBefore5) = ownEig.eigenvectors() *
                                        ownEig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() *
                                        ownEig.eigenvectors().transpose();
  nextCol = colsBefore5 + 2;
  E.leftCols(nextCol) = (step5.transition * E.leftCols(nextCol) - step5.gain * v5Total).eval();

  const StateCov pExactPlus = E.leftCols(nextCol) * E.leftCols(nextCol).transpose();
  const StateCov diffPlus = 0.5 * ((kf.get_P() - pExactPlus) + (kf.get_P() - pExactPlus).transpose());
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<StateCov>(diffPlus).eigenvalues().minCoeff(), -1e-14);
}
