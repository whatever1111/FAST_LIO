// Covariance transport of esekf::predict on the front end's state manifold.
//
// With Q = 0 the predicted covariance is J P J^T, where J is the error-state transition of the nominal step
// x+ = x oplus f(x, u) dt:
//   J = d[((x boxplus e) oplus f(x boxplus e, u) dt) boxminus (x oplus f(x, u) dt)] / de  at e = 0.
// The oracle differentiates that map by central differences through the manifold's own boxplus, oplus and
// boxminus, so it shares no expression with the filter's analytic transition. The prior is dense, anisotropic and
// correlated across components: a covariance that is not carried through the step's rotation differs from J P J^T.
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <new>
#include <optional>
#include <vector>

#include "export_imu_substep.hpp"
#include "ikfom_esekf_extern.hpp"
#include "imu_exact_discretization.hpp"
#include "imu_gap_prior.hpp"
#include "imu_specific_force_window.hpp"
#include "scan_coherent_pose_noise.hpp"
#include "stationary_gravity_rows.hpp"
#include "use-ikfom.hpp"

// Observe allocations only around the steps, never around gtest reporting.
namespace
{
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

namespace
{
using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
using Cov = Filter::cov;
using Delta = Filter::vectorized_state;
using Rate = Filter::flatted_state;
using RateJacobian = Eigen::Matrix<double, state_ikfom::DIM, state_ikfom::DOF>;
using NoiseJacobian = Eigen::Matrix<double, state_ikfom::DIM, 12>;

// Offsets in the rate (DIM) layout of state_ikfom.
constexpr int kRotRate = 3;
constexpr int kExtrinsicRotRate = 6;
constexpr int kGravityRate = 21;
// Offsets of the body rotation, the velocity and the gravity direction in the error-state (DOF) layout.
constexpr int kRotError = 3;
constexpr int kVelError = 12;
constexpr int kGravityError = 21;

// Central-difference step of the oracle and the bound on its error in P (truncation and rounding stay far below).
constexpr double kStep = 1e-6;
constexpr double kTolerance = 1e-8;

// Fixture process models whose rates come from the input and not from the state, so f_x = 0 and J is the transport
// of oplus alone. rotationRates turns the body (rot) by u.gyro and the lidar extrinsic (offset_R_L_I) by u.acc;
// directionRate turns the gravity direction (S2) by u.acc. FAST-LIO's own model never moves the S2 component, so
// only a fixture like this one reaches the S2 transport.
Rate rotationRates(state_ikfom &, const input_ikfom & input)
{
  Rate rate = Rate::Zero();
  rate.segment<3>(kRotRate) = input.gyro;
  rate.segment<3>(kExtrinsicRotRate) = input.acc;
  return rate;
}

Rate directionRate(state_ikfom &, const input_ikfom & input)
{
  Rate rate = Rate::Zero();
  rate.segment<3>(kGravityRate) = input.acc;
  return rate;
}

RateJacobian noStateDependence(state_ikfom &, const input_ikfom &)
{
  return RateJacobian::Zero();
}

NoiseJacobian noNoiseInput(state_ikfom &, const input_ikfom &)
{
  return NoiseJacobian::Zero();
}

// Dense SPD prior with unequal variances and nonzero covariances between every pair of components.
Cov correlatedPrior()
{
  Cov lower = Cov::Zero();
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
  state.pos = Eigen::Vector3d(1.5, -0.7, 0.4);
  state.rot = SO3(Eigen::AngleAxisd(0.4, Eigen::Vector3d(1.0, -2.0, 3.0).normalized()).toRotationMatrix());
  state.offset_R_L_I = SO3(Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitY()).toRotationMatrix());
  state.offset_T_L_I = Eigen::Vector3d(0.05, -0.02, 0.1);
  state.vel = Eigen::Vector3d(1.0, 0.2, -0.1);
  state.bg = Eigen::Vector3d(0.01, -0.02, 0.015);
  state.ba = Eigen::Vector3d(0.02, 0.01, -0.03);
  state.grav = S2(Eigen::Vector3d(2.0, -1.0, -9.0));
  return state;
}

// The nominal step from the perturbed state before boxplus error.
state_ikfom propagate(
  const state_ikfom & before, const Delta & error, const input_ikfom & input, double dt, Filter::processModel * rate)
{
  state_ikfom state = before;
  state.boxplus(error);
  const Rate increment = rate(state, input);
  state.oplus(increment, dt);
  return state;
}

Cov numericalTransition(const state_ikfom & before, const input_ikfom & input, double dt, Filter::processModel * rate)
{
  const state_ikfom after = propagate(before, Delta::Zero(), input, dt, rate);
  Cov transition;
  for (int col = 0; col < transition.cols(); ++col) {
    const Delta plus_error = kStep * Delta::Unit(col);
    const Delta minus_error = -plus_error;
    Delta plus;
    Delta minus;
    propagate(before, plus_error, input, dt, rate).boxminus(plus, after);
    propagate(before, minus_error, input, dt, rate).boxminus(minus, after);
    transition.col(col) = (plus - minus) / (2.0 * kStep);
  }
  return transition;
}

struct Prediction
{
  state_ikfom state;
  Cov covariance;
};

// One esekf::predict with Q = 0 from the given state and covariance.
Prediction predictOnce(const state_ikfom & before,
                       const Cov & prior,
                       const input_ikfom & input,
                       double dt,
                       Filter::processModel * rate,
                       Filter::processMatrix1 * rate_jacobian,
                       Filter::processMatrix2 * noise_jacobian)
{
  Filter filter;
  double epsilon[state_ikfom::DOF];
  std::fill(std::begin(epsilon), std::end(epsilon), 0.001);
  filter.init_dyn_share(
    rate, rate_jacobian, noise_jacobian, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon);
  state_ikfom state = before;
  filter.change_x(state);
  Cov covariance = prior;
  filter.change_P(covariance);
  Filter::processnoisecovariance no_noise = Filter::processnoisecovariance::Zero();
  double step = dt;
  filter.predict(step, no_noise, input);
  return {filter.get_x(), filter.get_P()};
}

// predict still integrates the nominal state as x oplus f(x, u) dt and carries P by the oracle's J.
void expectTransported(const Prediction & actual,
                       const state_ikfom & before,
                       const input_ikfom & input,
                       double dt,
                       Filter::processModel * rate,
                       const Cov & expected)
{
  Delta state_error;
  actual.state.boxminus(state_error, propagate(before, Delta::Zero(), input, dt, rate));
  EXPECT_LT(state_error.cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT((actual.covariance - expected).cwiseAbs().maxCoeff(), kTolerance);
}
}  // namespace

TEST(PredictManifoldTransport, RotationRatesCarryTheCovarianceIntoBothTurnedFrames)
{
  const state_ikfom before = initialState();
  const Cov prior = correlatedPrior();
  input_ikfom input;
  input.gyro = Eigen::Vector3d(0.9, -0.6, 1.2);  // the body's rate, about all three axes
  input.acc = Eigen::Vector3d(-0.4, 0.7, 0.3);   // the extrinsic rotation's rate in this fixture
  constexpr double kDt = 0.05;

  const Cov transition = numericalTransition(before, input, kDt, rotationRates);
  const Cov expected = transition * prior * transition.transpose();
  // Leaving both rotation blocks unturned would return the prior itself.
  ASSERT_GT((expected - prior).cwiseAbs().maxCoeff(), 1e-4);

  const Prediction actual = predictOnce(before, prior, input, kDt, rotationRates, noStateDependence, noNoiseInput);
  expectTransported(actual, before, input, kDt, rotationRates, expected);
}

TEST(PredictManifoldTransport, DirectionRateCarriesTheCovarianceIntoTheTurnedTangentPlane)
{
  const state_ikfom before = initialState();
  const Cov prior = correlatedPrior();
  const Eigen::Vector3d direction = before.grav.get_vect().normalized();
  struct Case
  {
    const char * name;
    Eigen::Vector3d rate;
    bool direction_stays;
  };
  // About the direction itself the direction stays and only its tangent plane turns, so a covariance left unturned
  // would be the prior. Across it the direction moves along a great circle: on a circle through the pole of this S2
  // type's tangent basis (+x) the basis turns with the direction and J is the identity, so a step that only projects
  // the old tangent plane onto the new one shrinks the covariance; off the pole J also turns the tangent coordinates.
  // The general rate does both.
  const std::array<Case, 4> cases = {{
    {"about the direction", 0.8 * direction, true},
    {"great circle through the basis pole", 1.1 * direction.cross(Eigen::Vector3d::UnitX()).normalized(), false},
    {"great circle off the basis pole", 1.1 * direction.cross(Eigen::Vector3d::UnitZ()).normalized(), false},
    {"general", Eigen::Vector3d(0.5, -0.9, 0.35), false},
  }};
  constexpr double kDt = 0.1;
  for (const auto & test_case : cases) {
    SCOPED_TRACE(test_case.name);
    input_ikfom input;
    input.acc = test_case.rate;  // the gravity direction's rate in this fixture
    const Cov transition = numericalTransition(before, input, kDt, directionRate);
    const Cov expected = transition * prior * transition.transpose();
    if (test_case.direction_stays) {
      ASSERT_GT((expected - prior).cwiseAbs().maxCoeff(), 1e-4);
    }

    const Prediction actual = predictOnce(before, prior, input, kDt, directionRate, noStateDependence, noNoiseInput);
    expectTransported(actual, before, input, kDt, directionRate, expected);
  }
}

TEST(PredictManifoldTransport, ImuModelTurnsTheCovarianceOfARotatingBody)
{
  const state_ikfom before = initialState();
  const Cov prior = correlatedPrior();
  input_ikfom input;
  input.gyro = Eigen::Vector3d(0.9, -0.6, 1.2);
  input.acc = Eigen::Vector3d(0.3, -0.2, 9.9);
  constexpr double kDt = 0.005;  // one 200 Hz IMU interval

  const Cov transition = numericalTransition(before, input, kDt, get_f);
  // The step integrates the gravity state into the velocity, so an error of the gravity's direction reaches the
  // velocity as the gravity's own tangent moves it (df_dx); keep that far above the tolerance.
  ASSERT_GT((transition.block<3, 2>(kVelError, kGravityError).cwiseAbs().maxCoeff()), 1e-3);
  // The rotation error turns by (gyro - bg) dt within one step; keep that turn far above the tolerance as well.
  ASSERT_GT((transition.block<3, 3>(kRotError, kRotError) - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 1e-3);
  const Cov expected = transition * prior * transition.transpose();

  const Prediction actual = predictOnce(before, prior, input, kDt, get_f, df_dx, df_dw);
  expectTransported(actual, before, input, kDt, get_f, expected);
}

namespace
{
// The error states an IMU step drives, in the filter's order: position, attitude, velocity, gyro bias,
// accelerometer bias and the gravity's tangent. The lidar extrinsic (6..11) neither moves nor takes noise.
constexpr int kDrivenDim = 17;
constexpr std::array<int, kDrivenDim> kDriven = {0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
// Where each driven block starts in that order.
constexpr int kDrivenPos = 0;
constexpr int kDrivenRot = 3;
constexpr int kDrivenVel = 6;
constexpr int kDrivenGyroBias = 9;
constexpr int kDrivenAccelBias = 12;
constexpr int kDrivenGravity = 15;
using Driven = Eigen::Matrix<double, kDrivenDim, kDrivenDim>;
using VanLoan = Eigen::Matrix<double, 2 * kDrivenDim, 2 * kDrivenDim>;

// Below this the closed form and the exponential agree: what is left is the rounding of the series' sums of products
// of numbers under one.
constexpr double kExactTolerance = 1e-13;

// The continuous error dynamics of a step the body does not turn in, the attitude, the specific force and the
// gravity's tangent held: dp = v, dtheta = -b_g - n_g, dv = -R [a]x theta - R b_a + B_g xi - R n_a, db_g = n_bg and
// db_a = n_ba. F and G Qc G^T over the driven states.
struct ContinuousDynamics
{
  Driven f = Driven::Zero();
  Driven noise = Driven::Zero();
};

ContinuousDynamics continuousDynamics(const fast_lio::ImuStepInput & in, const fast_lio::ImuContinuousPsd & psd)
{
  const Eigen::Vector3d & a = in.specific_force;
  Eigen::Matrix3d force_cross;
  force_cross << 0.0, -a.z(), a.y(), a.z(), 0.0, -a.x(), -a.y(), a.x(), 0.0;
  ContinuousDynamics dynamics;
  dynamics.f.block<3, 3>(kDrivenPos, kDrivenVel).setIdentity();
  dynamics.f.block<3, 3>(kDrivenRot, kDrivenGyroBias) = -Eigen::Matrix3d::Identity();
  dynamics.f.block<3, 3>(kDrivenVel, kDrivenRot) = -in.rotation * force_cross;
  dynamics.f.block<3, 3>(kDrivenVel, kDrivenAccelBias) = -in.rotation;
  dynamics.f.block<3, 2>(kDrivenVel, kDrivenGravity) = in.gravity_tangent;
  dynamics.noise.block<3, 3>(kDrivenRot, kDrivenRot) = psd.gyr.asDiagonal();
  dynamics.noise.block<3, 3>(kDrivenVel, kDrivenVel) = in.rotation * psd.acc.asDiagonal() * in.rotation.transpose();
  dynamics.noise.block<3, 3>(kDrivenGyroBias, kDrivenGyroBias) = psd.b_gyr.asDiagonal();
  dynamics.noise.block<3, 3>(kDrivenAccelBias, kDrivenAccelBias) = psd.b_acc.asDiagonal();
  return dynamics;
}

// exp(M) of Van Loan's matrix M = [[-F, G Qc G^T], [0, F^T]] h: its blocks give the step's transition, the transpose
// of the lower right one, and its noise, the transition times the upper right one. A body that does not turn makes
// F nilpotent (the gyro bias drives the attitude, the attitude the velocity, the velocity the position: F^4 = 0), so
// M^8 vanishes and the exponential is the series' first eight terms, exact but for rounding.
VanLoan vanLoanExponential(const ContinuousDynamics & dynamics, double h)
{
  VanLoan m = VanLoan::Zero();
  m.topLeftCorner<kDrivenDim, kDrivenDim>() = -h * dynamics.f;
  m.topRightCorner<kDrivenDim, kDrivenDim>() = h * dynamics.noise;
  m.bottomRightCorner<kDrivenDim, kDrivenDim>() = h * dynamics.f.transpose();
  VanLoan term = VanLoan::Identity();
  VanLoan sum = VanLoan::Identity();
  constexpr int kTerms = 8;
  for (int k = 1; k < kTerms; ++k) {
    term = (term * m / static_cast<double>(k)).eval();
    sum += term;
  }
  EXPECT_EQ((term * m).cwiseAbs().maxCoeff(), 0.0) << "the series has more terms";
  return sum;
}

Driven drivenBlock(const fast_lio::ExactImuStep23::Matrix & full)
{
  Driven block;
  for (int row = 0; row < kDrivenDim; ++row)
    for (int col = 0; col < kDrivenDim; ++col)
      block(row, col) = full(kDriven[row], kDriven[col]);
  return block;
}

// A step at a tilted attitude, with a specific force off every axis and the gravity tangent of a leaning gravity,
// the body not turning. A long step, so that every power of h up to the seventh weighs above the tolerance.
fast_lio::ImuStepInput steadyStep(double h)
{
  fast_lio::ImuStepInput in;
  in.h = h;
  in.rotation = Eigen::AngleAxisd(0.4, Eigen::Vector3d(1.0, -2.0, 3.0).normalized()).toRotationMatrix();
  in.specific_force = Eigen::Vector3d(0.7, -1.3, 9.6);
  S2 gravity(Eigen::Vector3d(2.0, -1.0, -9.0));
  const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
  gravity.S2_Mx(in.gravity_tangent, no_step);
  return in;
}

// Densities that differ per axis, so that each block shows which axis of which noise it carries.
fast_lio::ImuContinuousPsd anisotropicDensities()
{
  fast_lio::ImuContinuousPsd psd;
  psd.gyr = Eigen::Vector3d(0.02, 0.03, 0.05);
  psd.acc = Eigen::Vector3d(0.4, 0.25, 0.6);
  psd.b_gyr = Eigen::Vector3d(0.07, 0.04, 0.09);
  psd.b_acc = Eigen::Vector3d(0.3, 0.5, 0.2);
  return psd;
}
}  // namespace

// Over a step the body does not turn in, the closed form is the exponential of the error dynamics, every cross
// block included, and the extrinsic neither moves nor takes noise.
TEST(ExactImuDiscretization, IsTheVanLoanExponentialOfTheErrorDynamics)
{
  constexpr double kH = 0.1;
  const fast_lio::ImuStepInput in = steadyStep(kH);
  const fast_lio::ImuContinuousPsd psd = anisotropicDensities();
  const VanLoan e = vanLoanExponential(continuousDynamics(in, psd), kH);
  const Driven phi = e.bottomRightCorner<kDrivenDim, kDrivenDim>().transpose();
  const Driven qd = phi * e.topRightCorner<kDrivenDim, kDrivenDim>();
  // The seventh power of h, through the gyro bias's walk into the position's variance, weighs far above the bound.
  const double position_variance = qd.block<3, 3>(kDrivenPos, kDrivenPos).cwiseAbs().maxCoeff();
  ASSERT_GT(position_variance, 1e3 * kExactTolerance);

  const fast_lio::ExactImuStep23 step = fast_lio::computeExactImuDiscretization(in, psd);
  EXPECT_LT((drivenBlock(step.phi) - phi).cwiseAbs().maxCoeff(), kExactTolerance);
  EXPECT_LT((drivenBlock(step.qd) - qd).cwiseAbs().maxCoeff(), kExactTolerance);
  const fast_lio::ExactImuStep23::Matrix identity = fast_lio::ExactImuStep23::Matrix::Identity();
  EXPECT_TRUE((step.phi.middleRows<6>(6).array() == identity.middleRows<6>(6).array()).all());
  EXPECT_TRUE((step.phi.middleCols<6>(6).array() == identity.middleCols<6>(6).array()).all());
  EXPECT_TRUE(step.qd.middleRows<6>(6).isZero(0.0));
  EXPECT_TRUE(step.qd.middleCols<6>(6).isZero(0.0));
}

// A step split anywhere composes to the whole: the parts' transitions multiply to the whole's, and the first part's
// noise carried through the second adds to the second's to give the whole's. Noise taken per sample,
// (h f_w) Q (h f_w)^T, shrinks to alpha^2 + (1 - alpha)^2 of itself under such a split.
TEST(ExactImuDiscretization, AStepSplitAnywhereComposesToTheWholeStep)
{
  constexpr double kH = 0.1;
  constexpr double kAlpha = 0.37;
  const fast_lio::ImuContinuousPsd psd = anisotropicDensities();
  const fast_lio::ExactImuStep23 whole = fast_lio::computeExactImuDiscretization(steadyStep(kH), psd);
  const fast_lio::ExactImuStep23 first = fast_lio::computeExactImuDiscretization(steadyStep(kAlpha * kH), psd);
  const fast_lio::ExactImuStep23 second = fast_lio::computeExactImuDiscretization(steadyStep((1.0 - kAlpha) * kH), psd);
  EXPECT_LT((second.phi * first.phi - whole.phi).cwiseAbs().maxCoeff(), kExactTolerance);
  EXPECT_LT((second.phi * first.qd * second.phi.transpose() + second.qd - whole.qd).cwiseAbs().maxCoeff(),
            kExactTolerance);
}

namespace
{
// The step as ImuProcess::predictStep takes it: the inputs less the state's biases, at its attitude and gravity.
fast_lio::ImuStepInput stepInput(const state_ikfom & state, const input_ikfom & input, double h)
{
  fast_lio::ImuStepInput in;
  in.h = h;
  in.rotation = state.rot.toRotationMatrix();
  in.rate = Eigen::Vector3d(input.gyro) - state.bg;
  in.specific_force = Eigen::Vector3d(input.acc) - state.ba;
  S2 gravity = state.grav;
  const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
  gravity.S2_Mx(in.gravity_tangent, no_step);
  return in;
}

// The state after the step, in closed form, as ImuProcess::predictStep hands it to the filter.
state_ikfom exactStep(const state_ikfom & state, const input_ikfom & input, double h)
{
  const fast_lio::ImuStepInput in = stepInput(state, input, h);
  const fast_lio::ImuNominalStep nominal =
    fast_lio::propagateExactImuNominal(in, state.pos, state.vel, state.grav.get_vect());
  state_ikfom next = state;
  next.rot = state.rot * SO3::exp(nominal.turn);
  next.vel = nominal.velocity;
  next.pos = nominal.position;
  return next;
}

// A body turning at about 3 rad/s about an oblique axis while its specific force is off every axis.
input_ikfom turningInput()
{
  input_ikfom input;
  input.gyro = Eigen::Vector3d(1.1, -1.7, 2.3);
  input.acc = Eigen::Vector3d(1.3, -2.1, 9.4);
  return input;
}

Eigen::Matrix3d turnBy(const Eigen::Vector3d & rotation_vector)
{
  const double angle = rotation_vector.norm();
  return angle > 0.0 ? Eigen::AngleAxisd(angle, rotation_vector / angle).toRotationMatrix()
                     : Eigen::Matrix3d::Identity();
}
}  // namespace

// The step's end state is the motion at its constant inputs: the attitude turns at the rate, the velocity integrates
// the specific force along that turning attitude plus gravity, the position the velocity. A fourth-order integration
// over 2000 pieces of the step agrees to its rounding.
TEST(ExactImuDiscretization, TheNominalStepIsTheMotionAtTheStepsConstantInputs)
{
  constexpr double kH = 0.05;
  constexpr int kPieces = 2000;
  const state_ikfom before = initialState();
  const input_ikfom input = turningInput();
  const state_ikfom exact = exactStep(before, input, kH);

  const Eigen::Vector3d rate = Eigen::Vector3d(input.gyro) - before.bg;
  const Eigen::Vector3d force = Eigen::Vector3d(input.acc) - before.ba;
  const Eigen::Vector3d gravity = before.grav.get_vect();
  const Eigen::Matrix3d start = before.rot.toRotationMatrix();
  const auto acceleration = [&](double t) -> Eigen::Vector3d {
    return start * turnBy(rate * t) * force + gravity;
  };
  Eigen::Vector3d velocity = before.vel;
  Eigen::Vector3d position = before.pos;
  const double piece = kH / kPieces;
  for (int k = 0; k < kPieces; ++k) {
    const double t = k * piece;
    const Eigen::Vector3d a0 = acceleration(t);
    const Eigen::Vector3d a_mid = acceleration(t + 0.5 * piece);
    const Eigen::Vector3d a1 = acceleration(t + piece);
    position += piece * velocity + piece * piece / 6.0 * (a0 + 2.0 * a_mid);
    velocity += piece / 6.0 * (a0 + 4.0 * a_mid + a1);
  }
  ASSERT_GT((Eigen::Vector3d(exact.vel) - Eigen::Vector3d(before.vel)).norm(), 0.1);
  EXPECT_LT((Eigen::Vector3d(exact.vel) - velocity).norm(), 1e-12);
  EXPECT_LT((Eigen::Vector3d(exact.pos) - position).norm(), 1e-12);
  EXPECT_LT((exact.rot.toRotationMatrix() - start * turnBy(rate * kH)).cwiseAbs().maxCoeff(), 1e-15);
}

// The transition is the derivative of that step over the filter's error state, every column of it: the attitude's
// right perturbation, the extrinsic, the velocity, both biases and the gravity's tangent, while the body turns.
TEST(ExactImuDiscretization, TheTransitionIsTheExactStepsDerivativeOverTheFiltersTangent)
{
  constexpr double kH = 0.05;
  const state_ikfom before = initialState();
  const input_ikfom input = turningInput();
  const state_ikfom after = exactStep(before, input, kH);
  Cov numerical;
  for (int col = 0; col < numerical.cols(); ++col) {
    state_ikfom plus_state = before;
    state_ikfom minus_state = before;
    plus_state.boxplus(Delta(kStep * Delta::Unit(col)));
    minus_state.boxplus(Delta(-kStep * Delta::Unit(col)));
    Delta plus;
    Delta minus;
    exactStep(plus_state, input, kH).boxminus(plus, after);
    exactStep(minus_state, input, kH).boxminus(minus, after);
    numerical.col(col) = (plus - minus) / (2.0 * kStep);
  }
  fast_lio::ExactImuStep23::Matrix phi;
  fast_lio::fillExactImuTransition23(stepInput(before, input, kH), phi);
  // The turn within the step is in the velocity's and the position's rows over the gyro bias: a transition that held
  // the attitude over the step is off by more than the bound there.
  fast_lio::ImuStepInput held = stepInput(before, input, kH);
  held.rate.setZero();
  fast_lio::ExactImuStep23::Matrix held_phi;
  fast_lio::fillExactImuTransition23(held, held_phi);
  ASSERT_GT((held_phi.block<3, 3>(12, 15) - numerical.block<3, 3>(12, 15)).cwiseAbs().maxCoeff(), 1e3 * 1e-9);
  EXPECT_LT((phi - numerical).cwiseAbs().maxCoeff(), 1e-9);
}

// A step split anywhere while the body turns composes to the whole: the end state and the transition exactly, and
// the noise to the error of its four-node quadrature over a turning integrand.
TEST(ExactImuDiscretization, AStepSplitWhileTurningComposesToTheWholeStep)
{
  constexpr double kH = 0.05;
  constexpr double kAlpha = 0.37;
  const state_ikfom before = initialState();
  const input_ikfom input = turningInput();
  const fast_lio::ImuContinuousPsd psd = anisotropicDensities();
  const state_ikfom middle = exactStep(before, input, kAlpha * kH);
  Delta state_error;
  exactStep(middle, input, (1.0 - kAlpha) * kH).boxminus(state_error, exactStep(before, input, kH));
  EXPECT_LT(state_error.cwiseAbs().maxCoeff(), 1e-14);

  const fast_lio::ExactImuStep23 whole = fast_lio::computeExactImuDiscretization(stepInput(before, input, kH), psd);
  const fast_lio::ExactImuStep23 first =
    fast_lio::computeExactImuDiscretization(stepInput(before, input, kAlpha * kH), psd);
  const fast_lio::ExactImuStep23 second =
    fast_lio::computeExactImuDiscretization(stepInput(middle, input, (1.0 - kAlpha) * kH), psd);
  EXPECT_LT((second.phi * first.phi - whole.phi).cwiseAbs().maxCoeff(), 1e-14);
  const fast_lio::ExactImuStep23::Matrix composed = second.phi * first.qd * second.phi.transpose() + second.qd;
  EXPECT_LT((composed - whole.qd).cwiseAbs().maxCoeff(), 1e-12 * whole.qd.cwiseAbs().maxCoeff());
}

// The filter takes a step's state, transition and noise as they are given and keeps the pair: the export
// companion's records of the step (ImuProcess::predictStep stages predict_transition() and predict_step_noise()) are
// the step the filter took.
TEST(ExactImuDiscretization, TheFilterTakesThePairItKeepsForTheExport)
{
  Filter filter;
  std::array<double, state_ikfom::DOF> epsilon;
  epsilon.fill(0.001);
  filter.init_dyn_share(
    get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon.data());
  const state_ikfom before = initialState();
  state_ikfom start = before;
  filter.change_x(start);
  Cov prior = correlatedPrior();
  filter.change_P(prior);
  const input_ikfom input = turningInput();
  constexpr double kDt = 0.005;
  fast_lio::ImuContinuousPsd psd;
  psd.gyr.setConstant(2.5e-7);
  psd.acc.setConstant(2.3e-5);
  psd.b_gyr.setConstant(2.0e-10);
  psd.b_acc.setConstant(1.0e-7);
  const fast_lio::ExactImuStep23 step = fast_lio::computeExactImuDiscretization(stepInput(before, input, kDt), psd);
  const state_ikfom next = exactStep(before, input, kDt);

  filter.predict_exact_step(next, step.phi, step.qd);
  EXPECT_TRUE((filter.predict_transition().array() == step.phi.array()).all());
  EXPECT_TRUE((filter.predict_step_noise().array() == step.qd.array()).all());
  const Cov expected = (step.phi * prior * step.phi.transpose() + step.qd).eval();
  EXPECT_LT((filter.get_P() - expected).cwiseAbs().maxCoeff(), 1e-15);
  Delta state_error;
  filter.get_x().boxminus(state_error, next);
  EXPECT_EQ(state_error.cwiseAbs().maxCoeff(), 0.0);
}

namespace
{
// A step whose input is the mean of samples `head` and `tail` held over it, `hold` the time that pair's input is held
// over all its steps per this step's length.
struct SampledStep
{
  fast_lio::ImuStepInput in;
  int head = 0;
  int tail = 0;
  double hold = 1.0;
};

// A run of such steps from no covariance, each sample's readings of the covariances given: what the sampling model
// charges (fast_lio::addSampledReadingNoise23(), the biases' walks left out), and the error's own covariance, each
// sample's reading error carried by every step that reads it: x+ = Phi x + B (n_head + n_tail) / 2, B the
// transition's bias columns but for the biases' own rows.
struct SampledRun
{
  Cov reported = Cov::Zero();
  Cov truth = Cov::Zero();
};

SampledRun sampledRun(const std::vector<SampledStep> & steps,
                      int samples,
                      const Eigen::Matrix3d & gyro_cov,
                      const Eigen::Matrix3d & force_cov)
{
  using Carried = Eigen::Matrix<double, state_ikfom::DOF, 6>;
  constexpr int kGyroBias = 15;
  constexpr int kAccelBias = 18;
  SampledRun run;
  std::vector<Carried, Eigen::aligned_allocator<Carried>> carried(static_cast<std::size_t>(samples), Carried::Zero());
  for (const SampledStep & s : steps) {
    fast_lio::ExactImuStep23 step;
    fast_lio::fillExactImuTransition23(s.in, step.phi);
    step.qd.setZero();
    fast_lio::addSampledReadingNoise23(step.phi, 2.0 * gyro_cov, 2.0 * force_cov, s.hold, step.qd);
    run.reported = (step.phi * run.reported * step.phi.transpose() + step.qd).eval();
    Carried input;
    input.leftCols<3>() = step.phi.middleCols<3>(kGyroBias);
    input.rightCols<3>() = step.phi.middleCols<3>(kAccelBias);
    input.middleRows<3>(kGyroBias).setZero();
    input.middleRows<3>(kAccelBias).setZero();
    for (Carried & sample : carried)
      sample = (step.phi * sample).eval();
    carried[static_cast<std::size_t>(s.head)] += 0.5 * input;
    carried[static_cast<std::size_t>(s.tail)] += 0.5 * input;
  }
  Eigen::Matrix<double, 6, 6> reading = Eigen::Matrix<double, 6, 6>::Zero();
  reading.topLeftCorner<3, 3>() = gyro_cov;
  reading.bottomRightCorner<3, 3>() = force_cov;
  for (const Carried & sample : carried)
    run.truth += sample * reading * sample.transpose();
  return run;
}

double leastEigenvalue(const Cov & m)
{
  return Eigen::SelfAdjointEigenSolver<Cov>(0.5 * (m + m.transpose()), Eigen::EigenvaluesOnly).eigenvalues().minCoeff();
}
}  // namespace

// The readings' own errors under the sampling model: a step's input is the mean of two samples held over it, every
// sample is read by two pairs, and the filter charges each step for both its samples as if each were held over all the
// pair's steps twice (Cauchy-Schwarz): a bound on whatever the steps make of them together.
//  - At the nominal period the attitude's and the velocity's charge is the density's, h q: no doubling.
//  - 20 Hz, each sample with the nominal 5 ms period's variance: one step errs by 0.25 q and is charged 0.5 q; twenty
//    steps err by 9.75 q and are charged 10 q.
//  - A pair a scan's end splits into two steps (hold 2) is charged as the whole step.
//  - A tail held past its last sample: samples 2.5 ms apart (q / h each), the last pair held one step past its later
//    sample. Charged one step's hold apiece, the steps would claim 0.0075 q against the 0.00875 q they err by; charged
//    the pair's hold over both its steps (2), 0.0125 q.
// Whatever the motion, the charge bounds the error: what the steps report less the error's covariance is positive
// semidefinite.
TEST(ExactImuDiscretization, TheSampledReadingNoiseBoundsTheSamplesErrorsWhateverTheirSpacing)
{
  constexpr double kNominal = 0.005;
  constexpr double kSparse = 0.05;
  constexpr double kDense = 0.0025;
  const double q = 2.5e-7;
  const double q_a = 2.3e-5;
  const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
  const auto still = [](double h) {
    fast_lio::ImuStepInput in;
    in.h = h;
    return in;
  };
  const auto turning = [](double h) {
    fast_lio::ImuStepInput in;
    in.h = h;
    in.rotation = Eigen::AngleAxisd(0.4, Eigen::Vector3d(1.0, -2.0, 3.0).normalized()).toRotationMatrix();
    in.rate = Eigen::Vector3d(0.3, -0.2, 0.5);
    in.specific_force = Eigen::Vector3d(0.5, -0.3, 9.6);
    return in;
  };

  fast_lio::ExactImuStep23 nominal;
  fast_lio::fillExactImuTransition23(still(kNominal), nominal.phi);
  fast_lio::addSampledReadingNoise23(
    nominal.phi, 2.0 * (q / kNominal) * identity, 2.0 * (q_a / kNominal) * identity, 1.0, nominal.qd);
  fast_lio::ImuContinuousPsd density;
  density.gyr.setConstant(q);
  density.acc.setConstant(q_a);
  fast_lio::ExactImuStep23 white;
  fast_lio::fillExactImuNoise23(still(kNominal), density, white.qd);
  for (const int block : {kRotError, kVelError}) {
    const double expected = (block == kRotError ? q : q_a) * kNominal;
    EXPECT_LT((nominal.qd.block<3, 3>(block, block) - expected * identity).cwiseAbs().maxCoeff(), 1e-12 * expected);
    EXPECT_LT((white.qd.block<3, 3>(block, block) - expected * identity).cwiseAbs().maxCoeff(), 1e-12 * expected);
  }

  const Eigen::Matrix3d gyro_cov = (q / kNominal) * identity;
  const Eigen::Matrix3d force_cov = (q_a / kNominal) * identity;
  for (const bool turns : {false, true}) {
    const auto input = [&](double h) {
      return turns ? turning(h) : still(h);
    };
    std::vector<SampledStep> sparse;
    std::vector<SampledStep> split;
    for (int k = 0; k < 20; ++k) {
      sparse.push_back({input(kSparse), k, k + 1, 1.0});
      split.push_back({input(0.5 * kSparse), k, k + 1, 2.0});
      split.push_back({input(0.5 * kSparse), k, k + 1, 2.0});
    }
    const SampledRun one = sampledRun({sparse.front()}, 2, gyro_cov, force_cov);
    const SampledRun twenty = sampledRun(sparse, 21, gyro_cov, force_cov);
    const SampledRun halves = sampledRun(split, 21, gyro_cov, force_cov);
    const Eigen::Matrix3d dense_gyro = (q / kDense) * identity;
    const Eigen::Matrix3d dense_force = (q_a / kDense) * identity;
    const auto tail = [&](double hold) {
      return sampledRun({{input(kDense), 0, 1, 1.0}, {input(kDense), 1, 2, hold}, {input(kDense), 1, 2, hold}},
                        3,
                        dense_gyro,
                        dense_force);
    };
    const SampledRun naive = tail(1.0);
    const SampledRun held = tail(2.0);
    for (const SampledRun * run : {&one, &twenty, &halves, &held}) {
      const double scale = run->truth.cwiseAbs().maxCoeff();
      EXPECT_GE(leastEigenvalue(run->reported - run->truth), -1e-12 * scale) << turns;
    }
    if (turns)
      continue;
    // At rest the halves are the whole step: the same error, and the same charge on the attitude and the velocity.
    EXPECT_LT((halves.truth - twenty.truth).cwiseAbs().maxCoeff(), 1e-12 * twenty.truth.cwiseAbs().maxCoeff());
    for (const int block : {kRotError, kVelError}) {
      const double difference = (halves.reported - twenty.reported).block<3, 3>(block, block).cwiseAbs().maxCoeff();
      const double charge = twenty.reported.block<3, 3>(block, block).cwiseAbs().maxCoeff();
      EXPECT_LT(difference, 1e-12 * charge);
    }
    EXPECT_NEAR(one.truth(kRotError, kRotError), 0.25 * q, 1e-12 * q);
    EXPECT_NEAR(one.reported(kRotError, kRotError), 0.5 * q, 1e-12 * q);
    EXPECT_NEAR(twenty.truth(kRotError, kRotError), 9.75 * q, 1e-12 * q);
    EXPECT_NEAR(twenty.reported(kRotError, kRotError), 10.0 * q, 1e-12 * q);
    EXPECT_NEAR(halves.truth(kRotError, kRotError), 9.75 * q, 1e-12 * q);
    EXPECT_NEAR(held.truth(kRotError, kRotError), 0.00875 * q, 1e-12 * q);
    EXPECT_NEAR(naive.reported(kRotError, kRotError), 0.0075 * q, 1e-12 * q);
    EXPECT_NEAR(held.reported(kRotError, kRotError), 0.0125 * q, 1e-12 * q);
    EXPECT_LT(naive.reported(kRotError, kRotError), naive.truth(kRotError, kRotError));
  }
}

namespace
{
// The state after a gap step, in closed form, as ImuProcess::predictStep hands it to the filter.
state_ikfom gapStep(const state_ikfom & state, const input_ikfom & input, double h)
{
  const fast_lio::ImuStepInput in = stepInput(state, input, h);
  const fast_lio::ImuNominalStep nominal = fast_lio::propagateExactGapNominal(in, state.pos, state.vel);
  state_ikfom next = state;
  next.rot = state.rot * SO3::exp(nominal.turn);
  next.vel = nominal.velocity;
  next.pos = nominal.position;
  return next;
}
}  // namespace

// Across an IMU gap the body keeps its world velocity and turns at the gap's rate. The transition is that step's
// derivative over the filter's error state, every column of it: nothing reaches the velocity or the position from
// the attitude, the biases or the gravity.
TEST(ExactGapDiscretization, TheTransitionIsTheGapStepsDerivativeOverTheFiltersTangent)
{
  constexpr double kH = 0.05;
  const state_ikfom before = initialState();
  const input_ikfom input = turningInput();
  const state_ikfom after = gapStep(before, input, kH);
  ASSERT_TRUE(Eigen::Vector3d(after.vel) == Eigen::Vector3d(before.vel));
  Cov numerical;
  for (int col = 0; col < numerical.cols(); ++col) {
    state_ikfom plus_state = before;
    state_ikfom minus_state = before;
    plus_state.boxplus(Delta(kStep * Delta::Unit(col)));
    minus_state.boxplus(Delta(-kStep * Delta::Unit(col)));
    Delta plus;
    Delta minus;
    gapStep(plus_state, input, kH).boxminus(plus, after);
    gapStep(minus_state, input, kH).boxminus(minus, after);
    numerical.col(col) = (plus - minus) / (2.0 * kStep);
  }
  fast_lio::ExactImuStep23::Matrix phi;
  fast_lio::fillExactGapTransition23(stepInput(before, input, kH), phi);
  EXPECT_LT((phi - numerical).cwiseAbs().maxCoeff(), 1e-9);
}

namespace
{
// A stretch past the last sample, its rate the held reading's part about the body's up at this state
// (fast_lio::projectedGapRate()), with the rate's derivatives over the state.
fast_lio::ProjectedGapRate projectedRate(const state_ikfom & state, const Eigen::Vector3d & gyro, double h)
{
  const fast_lio::ImuStepInput in = stepInput(state, turningInput(), h);
  return fast_lio::projectedGapRate(gyro, state.bg, in.rotation, state.grav.get_vect(), in.gravity_tangent);
}

state_ikfom projectedGapStep(const state_ikfom & state, const Eigen::Vector3d & gyro, double h)
{
  fast_lio::ImuStepInput in = stepInput(state, turningInput(), h);
  in.rate = projectedRate(state, gyro, h).rate;
  const fast_lio::ImuNominalStep nominal = fast_lio::propagateExactGapNominal(in, state.pos, state.vel);
  state_ikfom next = state;
  next.rot = state.rot * SO3::exp(nominal.turn);
  next.vel = nominal.velocity;
  next.pos = nominal.position;
  return next;
}
}  // namespace

// Past the last sample only the held reading's rate about the body's up carries on, w_p = u u^T (gyro - b_g) with
// u = -R^T g / |g|: a rate that moves with the attitude, the gyro bias and the gravity. Its step's transition takes
// those derivatives (fast_lio::projectedGapRate()), and every column of it is the step's derivative over the filter's
// tangent. Without them, as for a rate that does not depend on the state, the attitude's and the gravity's columns
// are off by what the projection turns.
TEST(ExactGapDiscretization, AProjectedRatesTransitionIsTheStepsDerivativeOverTheFiltersTangent)
{
  constexpr double kH = 0.05;
  const state_ikfom before = initialState();
  const Eigen::Vector3d gyro = Eigen::Vector3d(turningInput().gyro);
  const state_ikfom after = projectedGapStep(before, gyro, kH);
  Cov numerical;
  for (int col = 0; col < numerical.cols(); ++col) {
    state_ikfom plus_state = before;
    state_ikfom minus_state = before;
    plus_state.boxplus(Delta(kStep * Delta::Unit(col)));
    minus_state.boxplus(Delta(-kStep * Delta::Unit(col)));
    Delta plus;
    Delta minus;
    projectedGapStep(plus_state, gyro, kH).boxminus(plus, after);
    projectedGapStep(minus_state, gyro, kH).boxminus(minus, after);
    numerical.col(col) = (plus - minus) / (2.0 * kStep);
  }
  const fast_lio::ProjectedGapRate projected = projectedRate(before, gyro, kH);
  ASSERT_TRUE(projected.valid);
  fast_lio::ImuStepInput in = stepInput(before, turningInput(), kH);
  in.rate = projected.rate;
  fast_lio::ExactImuStep23::Matrix phi;
  fast_lio::fillExactGapTransition23(in, projected.derivatives, phi);
  EXPECT_LT((phi - numerical).cwiseAbs().maxCoeff(), 1e-9);

  fast_lio::GapRateDerivatives bias_only;
  bias_only.bias = projected.derivatives.bias;
  fast_lio::ExactImuStep23::Matrix held;
  fast_lio::fillExactGapTransition23(in, bias_only, held);
  const fast_lio::ExactImuStep23::Matrix missed = held - numerical;
  const double missed_turn = missed.block<3, 3>(kRotError, kRotError).cwiseAbs().maxCoeff();
  const double missed_gravity = missed.block<3, 2>(kRotError, kGravityError).cwiseAbs().maxCoeff();
  EXPECT_GT(missed_turn, 1e-3);
  EXPECT_GT(missed_gravity, 1e-3);
}

// The gap step's noise is the gyro's white noise and the two biases' walks alone: no accelerometer reading exists to
// carry white noise into the velocity or the position, whatever its density. On the attitude and the biases it is a
// step with readings' noise, which does not depend on the readings' force there.
TEST(ExactGapDiscretization, TheNoiseIsTheGyrosAndTheBiasesWalksAlone)
{
  constexpr double kH = 0.05;
  const fast_lio::ImuStepInput in = stepInput(initialState(), turningInput(), kH);
  fast_lio::ImuContinuousPsd psd = anisotropicDensities();
  const fast_lio::ExactImuStep23 gap = fast_lio::computeExactGapDiscretization(in, psd);
  const fast_lio::ExactImuStep23 read = fast_lio::computeExactImuDiscretization(in, psd);
  EXPECT_TRUE(gap.qd.middleRows<3>(0).isZero(0.0));
  EXPECT_TRUE(gap.qd.middleRows<6>(6).isZero(0.0));
  EXPECT_TRUE(gap.qd.middleRows<3>(12).isZero(0.0));
  EXPECT_TRUE(gap.qd.bottomRows<2>().isZero(0.0));
  EXPECT_TRUE(gap.qd == gap.qd.transpose());
  const double scale = gap.qd.cwiseAbs().maxCoeff();
  for (const int row : {3, 15, 18}) {
    for (const int col : {3, 15, 18}) {
      EXPECT_LT((gap.qd.block<3, 3>(row, col) - read.qd.block<3, 3>(row, col)).cwiseAbs().maxCoeff(), 1e-14 * scale)
        << row << "," << col;
    }
  }
  psd.acc *= 100.0;
  EXPECT_TRUE(fast_lio::computeExactGapDiscretization(in, psd).qd == gap.qd);
}

// A gap step split anywhere composes to the whole: the end state and the transition exactly, and the noise to the
// error of its four-node quadrature over a turning integrand.
TEST(ExactGapDiscretization, AGapStepSplitAnywhereComposesToTheWholeStep)
{
  constexpr double kH = 0.05;
  constexpr double kAlpha = 0.37;
  const state_ikfom before = initialState();
  const input_ikfom input = turningInput();
  const fast_lio::ImuContinuousPsd psd = anisotropicDensities();
  const state_ikfom middle = gapStep(before, input, kAlpha * kH);
  Delta state_error;
  gapStep(middle, input, (1.0 - kAlpha) * kH).boxminus(state_error, gapStep(before, input, kH));
  EXPECT_LT(state_error.cwiseAbs().maxCoeff(), 1e-14);

  const fast_lio::ExactImuStep23 whole = fast_lio::computeExactGapDiscretization(stepInput(before, input, kH), psd);
  const fast_lio::ExactImuStep23 first =
    fast_lio::computeExactGapDiscretization(stepInput(before, input, kAlpha * kH), psd);
  const fast_lio::ExactImuStep23 second =
    fast_lio::computeExactGapDiscretization(stepInput(middle, input, (1.0 - kAlpha) * kH), psd);
  EXPECT_LT((second.phi * first.phi - whole.phi).cwiseAbs().maxCoeff(), 1e-14);
  const fast_lio::ExactImuStep23::Matrix composed = second.phi * first.qd * second.phi.transpose() + second.qd;
  EXPECT_LT((composed - whole.qd).cwiseAbs().maxCoeff(), 1e-12 * whole.qd.cwiseAbs().maxCoeff());
}

// Between two knots of a step a point lies on the step's own curve: the segment's displacement at the step's end is
// the closed form's position, and part way along it the closed form of the shorter step. A constant acceleration over
// the step misses the turn of the force by more than a tenth of a millimetre. A gap's segment moves with the knot's
// velocity alone.
TEST(DeskewSegment, APointBetweenTwoKnotsLiesOnTheStepsCurve)
{
  constexpr double kH = 0.05;
  fast_lio::ImuStepInput in;
  in.h = kH;
  in.rotation = turnBy(Eigen::Vector3d(0.4, -0.2, 0.9));
  in.rate = Eigen::Vector3d(0.7, -0.5, 1.1);
  in.specific_force = Eigen::Vector3d(1.5, -0.8, 9.81);
  const Eigen::Vector3d gravity(0.0, 0.0, -9.81);
  const Eigen::Vector3d velocity(0.9, -0.3, 0.1);
  const fast_lio::DeskewSegment segment(in.rotation, in.rate, in.specific_force, gravity);
  for (const double fraction : {1.0, 0.37}) {
    fast_lio::ImuStepInput part = in;
    part.h = fraction * kH;
    const Eigen::Vector3d closed_form =
      fast_lio::propagateExactImuNominal(part, Eigen::Vector3d::Zero(), velocity, gravity).position;
    EXPECT_LT((segment.displacement(part.h, velocity) - closed_form).cwiseAbs().maxCoeff(), 1e-15) << fraction;
  }
  const Eigen::Vector3d constant_acceleration =
    kH * velocity + 0.5 * kH * kH * (in.rotation * in.specific_force + gravity);
  EXPECT_GT((segment.displacement(kH, velocity) - constant_acceleration).norm(), 1e-4);
  const fast_lio::DeskewSegment gap;
  const double s = 0.37 * kH;
  EXPECT_TRUE(gap.displacement(s, velocity) == s * velocity);
}

namespace
{
constexpr double kScanStep = 0.005;
constexpr int kScanSteps = 20;  // a 0.1 s scan

// A gait's rates: each axis oscillating at its own frequency.
Eigen::Vector3d gaitRate(double t)
{
  return Eigen::Vector3d(0.12 * std::sin(2.0 * M_PI * 25.0 * t),
                         0.09 * std::cos(2.0 * M_PI * 35.0 * t),
                         0.04 * std::sin(2.0 * M_PI * 15.0 * t));
}
}  // namespace

// A body that only turns reads gravity's force, constant in the frame of the scan's start: its velocity there grows
// along a straight line and does not oscillate, however the body sways. A body whose force surges does.
TEST(ScanDeskewSummary, ABodyThatOnlyTurnsInGravityHasNoVelocityOscillation)
{
  const Eigen::Vector3d gravity_force(0.3, -0.4, 9.8);  // the start frame's
  fast_lio::ScanDeskewSummary sway;
  fast_lio::ScanDeskewSummary surge;
  Eigen::Matrix3d start_from_now = Eigen::Matrix3d::Identity();
  for (int k = 0; k < kScanSteps; ++k) {
    const double t = (k + 0.5) * kScanStep;
    const Eigen::Vector3d rate = gaitRate(t) + Eigen::Vector3d(0.15, -0.25, 0.8);
    const Eigen::Matrix3d half = turnBy(0.5 * kScanStep * rate);
    const Eigen::Matrix3d start_from_mid = start_from_now * half;
    const Eigen::Vector3d force = start_from_mid.transpose() * gravity_force;
    sway.addStep(Eigen::Vector3d::Zero(), rate, kScanStep, force);
    surge.addStep(Eigen::Vector3d::Zero(), rate, kScanStep, (1.0 + 0.25 * std::sin(2.0 * M_PI * 20.0 * t)) * force);
    start_from_now = start_from_mid * half;
  }
  ASSERT_GT(sway.vel_integral.norm(), 0.9);
  EXPECT_LT(sway.oscillatoryVelCov().cwiseAbs().maxCoeff(), 1e-13);
  EXPECT_GT(surge.oscillatoryVelCov().trace(), 1e-5);
}

// The oscillation is the second moment over the scan of the velocity's departure from the straight line between its
// ends, as a direct integration of the piecewise-linear velocity gives it, in the body frame at the scan's end.
TEST(ScanDeskewSummary, TheVelocityOscillationIsTheDetrendedSecondMoment)
{
  fast_lio::ScanDeskewSummary surge;
  std::vector<double> forces;
  for (int k = 0; k < kScanSteps; ++k) {
    forces.push_back(9.81 + 2.5 * std::sin(2.0 * M_PI * 20.0 * (k + 0.5) * kScanStep));
    surge.addStep(
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), kScanStep, Eigen::Vector3d(0.0, 0.0, forces.back()));
  }
  const double span = kScanSteps * kScanStep;
  double end_velocity = 0.0;
  for (const double force : forces)
    end_velocity += kScanStep * force;
  // Over each step the departure is linear in t, so Simpson's rule integrates its square exactly.
  double oracle = 0.0;
  double velocity = 0.0;
  for (int k = 0; k < kScanSteps; ++k) {
    const double t0 = k * kScanStep;
    const auto departure = [&](double t, double v) {
      return v - t / span * end_velocity;
    };
    const double d0 = departure(t0, velocity);
    const double dm = departure(t0 + 0.5 * kScanStep, velocity + 0.5 * kScanStep * forces[k]);
    const double d1 = departure(t0 + kScanStep, velocity + kScanStep * forces[k]);
    oracle += kScanStep / 6.0 * (d0 * d0 + 4.0 * dm * dm + d1 * d1);
    velocity += kScanStep * forces[k];
  }
  oracle /= span;
  ASSERT_GT(oracle, 1e-6);
  const Eigen::Matrix3d cov = surge.oscillatoryVelCov();
  EXPECT_NEAR(cov(2, 2), oracle, 1e-12 * oracle);
  const double off_surge = cov.topLeftCorner<2, 3>().cwiseAbs().maxCoeff();
  EXPECT_LT(off_surge, 1e-18);
}

// The gyro's walk the deskew carries into a scan's points is, on average over them, (1/T^2) int_0^T u^2 S(u) Q_g
// S(u)^T du in the body frame at the scan's end, S(u) = R(T)^T R(u). A body that turns a quarter about x and then a
// quarter about z carries its anisotropic noise through both turns: composite Simpson over the closed-form attitude
// agrees to the rounding of the steps' sums, and the walk taken in a frame that does not turn, Q_g T / 3, does not.
TEST(ScanDeskewSummary, TheGyroWalkIsCarriedToTheScansEndAlongItsTurn)
{
  constexpr int kStepsPerQuarter = 200;
  constexpr double kQuarterSpan = 0.05;
  const double rate = 0.5 * M_PI / kQuarterSpan;
  const Eigen::Vector3d psd(1e-4, 4e-4, 9e-4);
  const double h = kQuarterSpan / kStepsPerQuarter;
  fast_lio::ScanDeskewSummary summary;
  for (int k = 0; k < kStepsPerQuarter; ++k)
    summary.addStep(psd, rate * Eigen::Vector3d::UnitX(), h);
  for (int k = 0; k < kStepsPerQuarter; ++k)
    summary.addStep(psd, rate * Eigen::Vector3d::UnitZ(), h);
  const double span = 2.0 * kQuarterSpan;

  const Eigen::Matrix3d quarter_x = turnBy(0.5 * M_PI * Eigen::Vector3d::UnitX());
  const Eigen::Matrix3d end = quarter_x * turnBy(0.5 * M_PI * Eigen::Vector3d::UnitZ());
  const auto weighted = [&](double u) -> Eigen::Matrix3d {
    const Eigen::Matrix3d attitude =
      u <= kQuarterSpan ? turnBy(rate * u * Eigen::Vector3d::UnitX())
                        : Eigen::Matrix3d(quarter_x * turnBy(rate * (u - kQuarterSpan) * Eigen::Vector3d::UnitZ()));
    const Eigen::Matrix3d to_end = end.transpose() * attitude;
    return u * u * to_end * psd.asDiagonal() * to_end.transpose();
  };
  // Simpson's rule on each of a quarter's pieces, where the attitude is smooth.
  constexpr int kPieces = 2000;
  const double piece = kQuarterSpan / kPieces;
  Eigen::Matrix3d oracle = Eigen::Matrix3d::Zero();
  for (int quarter = 0; quarter < 2; ++quarter) {
    for (int i = 0; i < kPieces; ++i) {
      const double u = quarter * kQuarterSpan + i * piece;
      oracle += piece / 6.0 * (weighted(u) + 4.0 * weighted(u + 0.5 * piece) + weighted(u + piece));
    }
  }
  oracle /= span * span;

  const double scale = oracle.cwiseAbs().maxCoeff();
  const Eigen::Matrix3d unturned = Eigen::Matrix3d(psd.asDiagonal()) * (span / 3.0);
  ASSERT_GT((unturned - oracle).cwiseAbs().maxCoeff(), 0.1 * scale);
  EXPECT_LT((summary.rotWalkCov() - oracle).cwiseAbs().maxCoeff(), 1e-12 * scale);
}

// Across a gap the body keeps its world velocity, so the force the deskew integrates is gravity's reaction, the same
// vector in the frame of the scan's start however the body turns: the velocity there grows along a straight line and
// does not oscillate.
TEST(ScanDeskewSummary, AGapTurnsTheBodyWithoutAVelocityOscillation)
{
  const Eigen::Vector3d gravity(0.0, 0.0, -9.81);
  const Eigen::Matrix3d start = turnBy(Eigen::Vector3d(0.1, -0.2, 0.7));
  fast_lio::ScanDeskewSummary gap;
  Eigen::Matrix3d attitude = start;
  for (int k = 0; k < kScanSteps; ++k) {
    const Eigen::Vector3d rate = gaitRate((k + 0.5) * kScanStep) + Eigen::Vector3d(0.15, -0.25, 0.8);
    gap.addGapStep(Eigen::Vector3d::Zero(), rate, kScanStep, attitude.transpose() * gravity);
    attitude = (attitude * turnBy(kScanStep * rate)).eval();
  }
  const double span = kScanSteps * kScanStep;
  EXPECT_LT((gap.vel_integral + span * start.transpose() * gravity).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT(gap.oscillatoryVelCov().cwiseAbs().maxCoeff(), 1e-13);
}

// The deskew shear tilts the scan about the axes across the vertical alone, by l^2 / (l^2 + sigma_r^2)^2 (T / pi)^2
// of the vertical velocity's variance: never more than (T / pi)^2 var / (4 sigma_r^2), and nothing without a lever.
TEST(ScanCoherentPoseNoise, TheDeskewShearTiltsAcrossTheVerticalAlone)
{
  constexpr double kSpan = 0.1;
  constexpr double kSigmaR = 0.015;
  constexpr double kVerticalVar = 0.04;
  constexpr int kRows = 400;
  const Eigen::Vector3d up = Eigen::Vector3d(0.2, -0.3, 0.93).normalized();
  const Eigen::Vector3d across = up.cross(Eigen::Vector3d::UnitX()).normalized();
  const double sweep_sq = (kSpan / M_PI) * (kSpan / M_PI) * kVerticalVar;
  for (const double information : {1e-6, 1e-3, 0.09, 1.0, 1600.0, 1e6}) {
    const Eigen::Matrix3d shear = fast_lio::computeDeskewShearCov(kSpan, information, kRows, up, kVerticalVar, kSigmaR);
    const double lever_sq = information / kRows;
    const double seen = lever_sq + kSigmaR * kSigmaR;
    const double expected = lever_sq / (seen * seen) * sweep_sq;
    EXPECT_LT(std::abs(up.dot(shear * up)), 1e-15 * expected) << information;
    EXPECT_NEAR(across.dot(shear * across), expected, 1e-12 * expected) << information;
    EXPECT_LE(expected, sweep_sq / (4.0 * kSigmaR * kSigmaR) * (1.0 + 1e-12)) << information;
  }
  EXPECT_EQ(fast_lio::computeDeskewShearCov(kSpan, 0.0, kRows, up, kVerticalVar, kSigmaR).cwiseAbs().maxCoeff(), 0.0);
}

namespace
{
// A body attitude, its lidar's mounting rotation and the lidar's lever arm in the body frame, none of them trivial.
const Eigen::Matrix3d kBodyAttitude = turnBy(Eigen::Vector3d(0.3, -0.5, 1.2));
const Eigen::Vector3d kBodyPosition(4.0, -2.0, 0.7);
const Eigen::Matrix3d kLidarRotation = turnBy(Eigen::Vector3d(0.02, -1.6, 0.05));
const Eigen::Vector3d kLidarPosition(-0.2538, 0.0, -0.1793);

// The pose part of a point-to-plane row as the front end builds it: the world normal, then the point in the body
// frame crossed with the normal in the body frame (the attitude's right perturbation).
Eigen::Matrix<double, 6, 1> planeRow(const Eigen::Vector3d & point, const Eigen::Vector3d & normal)
{
  Eigen::Matrix<double, 6, 1> row;
  row << normal, (kLidarRotation * point + kLidarPosition).cross(kBodyAttitude.transpose() * normal);
  return row;
}
}  // namespace

// A calibration error moves every point of a scan as one pose error does: the lidar's translation and rotation as
// [R, R [t_IL]x R_IL; 0, R_IL], the head's time offset as the body's motion over it, [v; omega]. Through the
// manifold's own maps, a point seen with the calibration perturbed lands where the point seen from the pose perturbed
// by that column does, whatever the point.
TEST(CalibrationPoseError, EachCalibrationErrorMovesEveryPointAsOnePoseErrorDoes)
{
  const Eigen::Vector3d velocity(0.8, -0.3, 0.05);
  const Eigen::Vector3d rate(0.2, -0.1, 0.9);
  const fast_lio::CalibrationPoseMatrix equivalent =
    fast_lio::calibrationAsPoseError(kBodyAttitude, kLidarRotation, kLidarPosition, velocity, rate);
  using Calibration = Eigen::Matrix<double, fast_lio::kLedgerThetaCols, 1>;
  using Pose = Eigen::Matrix<double, 6, 1>;
  // The world point of p_L with the calibration (translation, rotation, time offset) perturbed by c.
  const auto seen = [&](const Eigen::Vector3d & point, const Calibration & c) -> Eigen::Vector3d {
    const double offset = c(fast_lio::kTimeOffsetThetaCol);
    const Eigen::Vector3d body = kLidarRotation * turnBy(c.segment<3>(3)) * point + kLidarPosition + c.head<3>();
    return kBodyPosition + offset * velocity + kBodyAttitude * turnBy(offset * rate) * body;
  };
  // The world point of p_L with the calibration as it is, seen from the pose perturbed by e (position, then the
  // body-frame attitude).
  const auto posed = [&](const Eigen::Vector3d & point, const Pose & e) -> Eigen::Vector3d {
    return kBodyPosition + e.head<3>() +
           kBodyAttitude * turnBy(e.tail<3>()) * (kLidarRotation * point + kLidarPosition);
  };
  for (const Eigen::Vector3d & point :
       {Eigen::Vector3d(8.0, -6.0, 1.5), Eigen::Vector3d(-0.5, 0.3, -12.0), Eigen::Vector3d(0.0, 25.0, 0.2)}) {
    for (int col = 0; col < fast_lio::kLedgerThetaCols; ++col) {
      const Calibration c = kStep * Calibration::Unit(col);
      const Pose e = kStep * equivalent.col(col);
      const Eigen::Vector3d by_calibration = (seen(point, c) - seen(point, -c)) / (2.0 * kStep);
      const Eigen::Vector3d by_pose = (posed(point, e) - posed(point, -e)) / (2.0 * kStep);
      ASSERT_GT(by_calibration.norm(), 0.1) << col;
      EXPECT_LT((by_calibration - by_pose).cwiseAbs().maxCoeff(), 1e-8) << col;
    }
  }
}

// The sensor's angular noise turns the whole frame about the lidar's optical centre. Through the rows it is what a
// turn of the lidar frame does to each residual, by the manifold's own maps: a row reads the turn of its ray about
// the lidar alone, and two rays read the one turn together. A ray along its plane's normal reads none of it whatever
// the lever arm; the same noise taken about the IMU would read the lever's turn there.
TEST(ScanCoherentPoseNoise, TheSensorsAngularNoiseTurnsTheFrameAboutTheLidar)
{
  const double alpha = lio_slam_core::PhysicalPointNoiseParams::kAngularBinRad;
  const Eigen::Matrix<double, 6, 6> angular = fast_lio::lidarOriginAnglePoseCov(kBodyAttitude, kLidarPosition, alpha);
  // The residual of p_L against a plane of world normal n with the lidar frame turned by theta, and its derivative
  // over theta by central differences.
  const auto residual =
    [&](const Eigen::Vector3d & point, const Eigen::Vector3d & normal, const Eigen::Vector3d & theta) {
      return normal.dot(kBodyPosition + kBodyAttitude * (kLidarRotation * turnBy(theta) * point + kLidarPosition));
    };
  const auto turned = [&](const Eigen::Vector3d & point, const Eigen::Vector3d & normal) {
    Eigen::Vector3d gradient;
    for (int axis = 0; axis < 3; ++axis) {
      const Eigen::Vector3d step = kStep * Eigen::Vector3d::Unit(axis);
      gradient(axis) = (residual(point, normal, step) - residual(point, normal, -step)) / (2.0 * kStep);
    }
    return gradient;
  };
  const std::array<Eigen::Vector3d, 2> points = {Eigen::Vector3d(8.0, -6.0, 1.5), Eigen::Vector3d(-3.0, 11.0, -0.4)};
  const std::array<Eigen::Vector3d, 2> normals = {Eigen::Vector3d(0.3, 0.2, 0.9).normalized(),
                                                  Eigen::Vector3d(-0.7, 0.1, 0.4).normalized()};
  Eigen::Matrix<double, 2, 6> rows;
  Eigen::Matrix<double, 2, 3> turns;
  for (int i = 0; i < 2; ++i) {
    rows.row(i) = planeRow(points[i], normals[i]).transpose();
    turns.row(i) = turned(points[i], normals[i]).transpose();
  }
  const Eigen::Matrix2d read = rows * angular * rows.transpose();
  const Eigen::Matrix2d expected = alpha * alpha * turns * turns.transpose();
  ASSERT_GT(std::abs(expected(0, 1)), 0.1 * expected.diagonal().minCoeff());
  EXPECT_LT((read - expected).cwiseAbs().maxCoeff(), 1e-8 * expected.cwiseAbs().maxCoeff());

  const Eigen::Vector3d normal = normals[0];
  const Eigen::Vector3d along = 7.0 * kLidarRotation.transpose() * kBodyAttitude.transpose() * normal;
  const Eigen::Matrix<double, 6, 1> normal_row = planeRow(along, normal);
  const double about_imu = alpha * alpha * normal_row.tail<3>().squaredNorm();
  ASSERT_GT(about_imu, 1e-3 * alpha * alpha * kLidarPosition.squaredNorm());
  EXPECT_LT(normal_row.dot(angular * normal_row), 1e-12 * about_imu);
}

// The scan's shared pose error is the sum of its parts: the sensor's angular noise about the lidar, and on the
// attitude the gyro's walk and the deskew shear. A row's own variance leaves the angular noise out, and through the
// row the shared part gives it back, the sensor's per-ray variance (r alpha sin(incidence))^2, lever arm and all.
TEST(ScanCoherentPoseNoise, TheSensorsAngularNoiseIsCountedOnce)
{
  const double alpha = lio_slam_core::PhysicalPointNoiseParams::kAngularBinRad;
  const Eigen::Matrix3d walk = Eigen::Vector3d(2.5e-8, 3.0e-8, 2.0e-8).asDiagonal();
  const Eigen::Matrix3d shear = Eigen::Vector3d(4e-9, 4e-9, 0.0).asDiagonal();
  const Eigen::Matrix<double, 6, 6> angular = fast_lio::lidarOriginAnglePoseCov(kBodyAttitude, kLidarPosition, alpha);
  Eigen::Matrix<double, 6, 6> parts = angular;
  parts.bottomRightCorner<3, 3>() += walk + shear;
  const Eigen::Matrix<double, 6, 6> shared =
    fast_lio::computeScanSharedPoseCov(kBodyAttitude, kLidarPosition, alpha, walk, shear);
  EXPECT_LT((shared - parts).cwiseAbs().maxCoeff(), 1e-15 * parts.cwiseAbs().maxCoeff());

  const lio_slam_core::PhysicalPointNoiseParams noise;
  lio_slam_core::PhysicalPointNoiseParams ray_noise = noise;
  ray_noise.alpha_bin_rad = 0.0;
  lio_slam_core::ClusterPlaneUncertainty plane;
  plane.s_rough_sq = 1e-5;
  const Eigen::Vector3d point(8.0, -6.0, 1.5);
  const Eigen::Vector3d normal = Eigen::Vector3d(0.3, 0.2, 0.9).normalized();
  const Eigen::Vector3d ray = kLidarRotation * point;
  const double range = ray.norm();
  const double sin_incidence = ray.cross(kBodyAttitude.transpose() * normal).norm() / range;
  const Eigen::Matrix<double, 6, 1> row = planeRow(point, normal);
  const double total =
    lio_slam_core::computePhysicalRayDiagonalVariance(range, sin_incidence, plane, ray_noise) + row.dot(angular * row);
  const double per_ray = lio_slam_core::computePhysicalRayDiagonalVariance(range, sin_incidence, plane, noise);
  EXPECT_NEAR(total, per_ray, 1e-12 * per_ray);
}

namespace
{
using Window = fast_lio::ImuSpecificForceWindow;

// ImuProcess::followFilterUpdates: the window's part of the covariance follows the filter's updates since the last
// call.
void followFilterUpdates(Filter & filter, Window & window)
{
  if (!filter.updateTransitionPending())
    return;
  Window::StateMatrix transition;
  if (filter.takeUpdateTransition(transition))
    window.onFilterLinearStep(transition);
  else
    window.onFilterStepUnknown();
}

// ImuProcess::dependentUpdate: the split covariance intersection's update from P + G, the window bounding G after it.
template<int MaxRows>
bool dependentUpdate(Filter & filter,
                     Window & window,
                     const Eigen::Matrix<double, MaxRows, 23> & rows,
                     const Eigen::Matrix<double, MaxRows, 1> & residual,
                     const Eigen::Matrix<double, MaxRows, MaxRows> & own,
                     const Eigen::Matrix<double, MaxRows, MaxRows> & shared)
{
  followFilterUpdates(filter, window);
  const Eigen::Matrix<double, MaxRows, MaxRows> noise = own + 2.0 * shared;
  Filter::LinearUpdateStep<MaxRows> step;
  if (!filter.update_split<MaxRows>(MaxRows, rows, residual, noise, window.dependentCovariance(), step))
    return false;
  Window::StateMatrix taken;
  filter.takeUpdateTransition(taken);
  window.onDependentUpdate(step.transition, step.gain, shared);
  return true;
}
}  // namespace

// The IMU's hot path allocates nothing: the prediction steps as ImuProcess::predictStep takes them, gap steps among
// them, with the gravity window, the scan's deskew summary and knots and the export's records following each step,
// and the window's closures with their levelling and zero-rate updates. Ten scans of twenty 5 ms steps of a body
// turning slowly in place; the export's records and the knots keep their capacity from scan to scan. A window at rest
// starts again past the last sample its predecessor read, a step after the closure: 59 steps of the next three scans
// span the window.
TEST(ImuHotPath, PredictionStepsAndTheWindowsClosuresAllocateNothing)
{
  constexpr int kScans = 10;
  constexpr int kStepsPerScan = 20;
  constexpr int kGapSteps = 5;
  constexpr double kH = 0.005;
  constexpr double kWindowSpan = 0.29;
  constexpr std::int64_t kPeriodNs = 5000000;
  Filter filter;
  std::array<double, state_ikfom::DOF> epsilon;
  epsilon.fill(0.001);
  filter.init_dyn_share(
    get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, 5, epsilon.data());
  state_ikfom start = initialState();
  start.vel.setZero();
  filter.change_x(start);
  Cov prior = 1e-4 * correlatedPrior();
  filter.change_P(prior);
  filter.restartUpdateTransition();
  fast_lio::ImuContinuousPsd psd;
  psd.gyr.setConstant(2.5e-7);
  psd.acc.setConstant(2.3e-5);
  psd.b_gyr.setConstant(2.0e-10);
  psd.b_acc.setConstant(1.0e-7);
  fast_lio::SpecificForceWindowParams params;
  params.acc_psd = psd.acc.maxCoeff();
  params.gyr_psd = psd.gyr.maxCoeff();
  params.b_acc_psd = psd.b_acc.maxCoeff();
  Window window;
  fast_lio::ScanDeskewSummary deskew;
  std::vector<fast_lio::DeskewSegment> knots;
  knots.reserve(kStepsPerScan);
  fast_lio::fe::ScanImuCompound records;
  records.substeps.reserve(kStepsPerScan);
  fast_lio::ExactImuStep23 step;
  const Eigen::Vector3d turning(0.01, -0.02, 0.05);
  std::int64_t cursor = 0;
  int closures = 0;
  int levelled = 0;
  int zeroed = 0;

  allocations = 0;
  observe_allocations = true;
  for (int scan = 0; scan < kScans; ++scan) {
    window.openScan();
    deskew = fast_lio::ScanDeskewSummary{};
    knots.clear();
    records.substeps.clear();
    records.tStartNs = cursor;
    for (int k = 0; k < kStepsPerScan; ++k) {
      followFilterUpdates(filter, window);
      const state_ikfom & before = filter.get_x();
      const Eigen::Vector3d gyro = turning + Eigen::Vector3d(before.bg);
      fast_lio::ImuStepInput in;
      in.h = kH;
      in.rotation = before.rot.toRotationMatrix();
      in.rate = gyro - before.bg;
      S2 gravity_direction = before.grav;
      const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
      gravity_direction.S2_Mx(in.gravity_tangent, no_step);
      const Eigen::Vector3d gravity = gravity_direction.get_vect();
      const std::int64_t sample = scan * kStepsPerScan + k;
      fast_lio::ImuSamplePair pair;
      pair.head.stamp_ns = sample * kPeriodNs;
      pair.tail.stamp_ns = (sample + 1) * kPeriodNs;
      pair.head.gyro_cov = pair.tail.gyro_cov = fast_lio::nominalReadingCovariance(psd.gyr, kH);
      pair.head.force_cov = pair.tail.force_cov = fast_lio::nominalReadingCovariance(psd.acc, kH);
      const fast_lio::ImuContinuousPsd walks{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), psd.b_gyr, psd.b_acc};
      fast_lio::ImuNominalStep nominal;
      if (scan == 0 && k < kGapSteps) {
        fast_lio::fillExactGapTransition23(in, step.phi);
        fast_lio::fillExactHeldGapNoise23(
          in, walks, fast_lio::GapRateDerivatives{}, Eigen::Matrix3d::Identity(), pair.head.gyro_cov, step.qd);
        nominal = fast_lio::propagateExactGapNominal(in, before.pos, before.vel);
        window.onGapStep(pair);
        deskew.addGapStep(psd.gyr, in.rate, kH, in.rotation.transpose() * gravity);
        knots.push_back(fast_lio::DeskewSegment{});
      } else {
        const Eigen::Vector3d acc = -(in.rotation.transpose() * gravity) + Eigen::Vector3d(before.ba);
        in.specific_force = acc - before.ba;
        fast_lio::fillExactImuTransition23(in, step.phi);
        fast_lio::fillExactImuNoise23(in, walks, step.qd);
        fast_lio::addSampledReadingNoise23(
          step.phi, pair.head.gyro_cov + pair.tail.gyro_cov, pair.head.force_cov + pair.tail.force_cov, 1.0, step.qd);
        nominal = fast_lio::propagateExactImuNominal(in, before.pos, before.vel, gravity);
        window.accumulateSubstep(in, pair, gyro, acc, psd, step.phi, step.qd);
        deskew.addStep(psd.gyr, in.rate, kH, in.specific_force);
        knots.push_back(fast_lio::DeskewSegment(in.rotation, in.rate, in.specific_force, gravity));
      }
      filter.predict_exact_imu_step(
        nominal.position, before.rot * SO3::exp(nominal.turn), nominal.velocity, step.phi, step.qd);
      const state_ikfom & after = filter.get_x();
      const fast_lio::ExportStepEnd step_end{after.pos, after.rot, after.vel, gyro - after.bg};
      fast_lio::stageExportSubstep(records,
                                   cursor,
                                   cursor + fast_lio::exportStampNs(kH),
                                   filter.predict_transition(),
                                   filter.predict_step_noise(),
                                   step_end,
                                   fast_lio::kLedgerThetaCols);
    }
    window.noteScan(true);
    followFilterUpdates(filter, window);
    const std::optional<fast_lio::SpecificForceClosure> found =
      window.closeIfComplete(kWindowSpan,
                             fast_lio::restingEdge(),
                             params,
                             filter.get_x().ba,
                             filter.get_x().bg,
                             filter.get_P().block<3, 3>(15, 15));
    if (!found)
      continue;
    ++closures;
    const fast_lio::SpecificForceClosure & closure = *found;
    if (closure.valid) {
      const fast_lio::StationaryGravityRows model = fast_lio::specificForceRows(filter.get_x(), closure.bias_map);
      Eigen::Matrix<double, 2, 23> rows = closure.basis.transpose() * model.jacobian;
      rows.middleCols<3>(15) += closure.gyro_bias_rows;
      const Eigen::Vector2d residual =
        closure.basis.transpose() * (closure.up - model.predicted) + closure.residual_offset;
      levelled += dependentUpdate<2>(filter, window, rows, residual, closure.own_noise, closure.shared_noise) ? 1 : 0;
    }
    Eigen::Matrix<double, 3, 23> rate_rows = Eigen::Matrix<double, 3, 23>::Zero();
    rate_rows.middleCols<3>(15).setIdentity();
    const Eigen::Vector3d rate_residual = closure.mean_rate - Eigen::Vector3d(filter.get_x().bg);
    zeroed +=
      dependentUpdate<3>(filter, window, rate_rows, rate_residual, Eigen::Matrix3d::Zero(), closure.rate_noise) ? 1 : 0;
    window.finishClosure();
  }
  observe_allocations = false;

  EXPECT_EQ(allocations, 0u);
  EXPECT_EQ(closures, 3);
  EXPECT_EQ(levelled, 3);
  EXPECT_EQ(zeroed, 3);
  EXPECT_EQ(records.substeps.size(), static_cast<std::size_t>(kStepsPerScan));
}

TEST(PredictManifoldTransport, LongHorizonSO3ManifoldUpdatesPreserveUnitQuaternionNorm)
{
  constexpr int kSteps = 100000;
  constexpr double kDt = 0.005;
  constexpr double kUnitNormBound = 8.0 * std::numeric_limits<double>::epsilon();

  MTK::SO3<double> q_boxplus;
  MTK::SO3<double> q_oplus;
  esekfom::esekf<state_ikfom, 12, input_ikfom> filter;
  state_ikfom init_state = filter.get_x();
  init_state.rot = MTK::SO3<double>(Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitZ()).toRotationMatrix());
  filter.change_x(init_state);
  const Eigen::Matrix<double, 23, 23> eye = Eigen::Matrix<double, 23, 23>::Identity();
  const Eigen::Matrix<double, 23, 23> zero = Eigen::Matrix<double, 23, 23>::Zero();

  for (int i = 0; i < kSteps; ++i) {
    const double phase = 0.001 * static_cast<double>(i);
    const Eigen::Vector3d turn(
      0.005 * std::sin(phase) * kDt, 0.005 * std::cos(phase) * kDt, 0.005 * std::sin(2.0 * phase) * kDt);
    q_boxplus.boxplus(MTK::vectview<const double, 3>(turn.data()));
    q_oplus.oplus(MTK::vectview<const double, 3>(turn.data()));
    const state_ikfom & before = filter.get_x();
    filter.predict_exact_imu_step(before.pos, before.rot * MTK::SO3<double>::exp(turn), before.vel, eye, zero, kDt);
  }

  const MTK::SO3<double> q_filter = filter.get_x().rot;
  for (const MTK::SO3<double> & q : {q_boxplus, q_oplus, q_filter}) {
    EXPECT_LE(std::abs(q.norm() - 1.0), kUnitNormBound);
    const Eigen::Matrix3d R = q.toRotationMatrix();
    EXPECT_TRUE(R.isUnitary());
    EXPECT_GT(R.determinant(), 0.0);
  }
}
