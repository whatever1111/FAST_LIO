// Covariance transport of esekf::predict on the front end's state manifold.
//
// With Q = 0 the predicted covariance is J P J^T, where J is the error-state transition of the nominal step
// x+ = x oplus f(x, u) dt:
//   J = d[((x boxplus e) oplus f(x boxplus e, u) dt) boxminus (x oplus f(x, u) dt)] / de  at e = 0.
// The oracle differentiates that map by central differences through the manifold's own boxplus, oplus and
// boxminus, so it shares no expression with the filter's analytic transition. The prior is dense, anisotropic and
// correlated across components: a covariance that is not carried through the step's rotation differs from J P J^T.
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <iterator>

#include "imu_exact_discretization.hpp"
#include "scan_coherent_pose_noise.hpp"
#include "use-ikfom.hpp"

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

// The filter takes a step's pair as it is given and keeps it: the export companion's records of the step
// (ImuProcess::predictStep stages predict_transition() and predict_step_noise()) are the step the filter took.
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
  input_ikfom input;
  input.gyro = Eigen::Vector3d(0.9, -0.6, 1.2);
  input.acc = Eigen::Vector3d(0.3, -0.2, 9.9);
  constexpr double kDt = 0.005;
  fast_lio::ImuStepInput in;
  in.h = kDt;
  in.rotation = before.rot.toRotationMatrix();
  in.rate = Eigen::Vector3d(input.gyro) - before.bg;
  in.specific_force = Eigen::Vector3d(input.acc) - before.ba;
  S2 gravity = before.grav;
  const Eigen::Vector2d no_step = Eigen::Vector2d::Zero();
  gravity.S2_Mx(in.gravity_tangent, no_step);
  in.rate_change = Eigen::Vector3d(0.4, -0.1, 0.2);  // a footfall between the step's samples
  in.force_change = Eigen::Vector3d(-2.0, 1.5, 3.0);
  fast_lio::ImuContinuousPsd psd;
  psd.gyr.setConstant(2.5e-7);
  psd.acc.setConstant(2.3e-5);
  psd.b_gyr.setConstant(2.0e-10);
  psd.b_acc.setConstant(1.0e-7);
  const fast_lio::ExactImuStep23 step = fast_lio::computeExactImuDiscretization(in, psd);

  filter.predict_exact_step(kDt, input, step.phi, step.qd);
  EXPECT_TRUE((filter.predict_transition().array() == step.phi.array()).all());
  EXPECT_TRUE((filter.predict_step_noise().array() == step.qd.array()).all());
  const Cov expected = (step.phi * prior * step.phi.transpose() + step.qd).eval();
  EXPECT_LT((filter.get_P() - expected).cwiseAbs().maxCoeff(), 1e-15);
  Delta state_error;
  filter.get_x().boxminus(state_error, propagate(before, Delta::Zero(), input, kDt, get_f));
  EXPECT_LT(state_error.cwiseAbs().maxCoeff(), 1e-12);
}

// Strategy D oscillatory moments vanish identically at rest and under any constant angular velocity or constant
// vertical acceleration, match exact piecewise-linear integration under gait oscillation, and remain strictly PSD.
TEST(ScanDeskewSummaryStrategyD, OscillatoryMomentsVanishAtRestAndSteadyTurnAndMatchExactIntegral)
{
  constexpr double kDt = 0.005;
  constexpr int kSteps = 20;  // 0.1 s scan

  // 1. Rest: identically zero.
  fast_lio::ScanDeskewSummary rest;
  for (int k = 0; k < kSteps; ++k) {
    rest.addStep(Eigen::Matrix3d::Zero(), Eigen::Vector3d::Zero(), kDt, Eigen::Vector3d(0.0, 0.0, 9.81));
  }
  EXPECT_LT(rest.oscillatoryRotCov().cwiseAbs().maxCoeff(), 1e-15);
  EXPECT_EQ(rest.verticalVelocityVibrationVariance(), 0.0);

  // 2. Arbitrary constant turn rate + constant specific force: invariant (exact zero to roundoff, PSD).
  fast_lio::ScanDeskewSummary steady;
  const Eigen::Vector3d steady_rate(10.0, -20.0, 30.0);
  const Eigen::Vector3d steady_force(1.2, -0.7, 9.81);
  for (int k = 0; k < kSteps; ++k) {
    steady.addStep(Eigen::Matrix3d::Zero(), steady_rate, kDt, steady_force);
  }
  const Eigen::Matrix3d steady_cov = steady.oscillatoryRotCov();
  EXPECT_LT(steady_cov.cwiseAbs().maxCoeff(), 1e-13);
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> steady_eig(steady_cov, Eigen::EigenvaluesOnly);
  EXPECT_GE(steady_eig.eigenvalues()(0), 0.0);
  EXPECT_LT(steady.verticalVelocityVibrationVariance(), 1e-13);

  // 3. Gait oscillation superposed on a constant turn rate: must match direct numerical Simpson integral of the
  // detrended piecewise-linear trajectories delta_theta_tilde(t) and delta_vz_tilde(t) to machine precision, and be
  // invariant to adding a constant rate offset.
  fast_lio::ScanDeskewSummary osc_only;
  fast_lio::ScanDeskewSummary osc_plus_turn;
  const Eigen::Vector3d turn_offset(0.15, -0.25, 0.8);
  std::vector<Eigen::Vector3d> rates;
  std::vector<double> fzs;
  for (int k = 0; k < kSteps; ++k) {
    const double t_mid = (static_cast<double>(k) + 0.5) * kDt;
    const Eigen::Vector3d w_osc(0.12 * std::sin(2.0 * M_PI * 25.0 * t_mid),
                                0.09 * std::cos(2.0 * M_PI * 35.0 * t_mid),
                                0.04 * std::sin(2.0 * M_PI * 15.0 * t_mid));
    const double fz = 9.81 + 2.5 * std::sin(2.0 * M_PI * 20.0 * t_mid);
    rates.push_back(w_osc);
    fzs.push_back(fz);
    osc_only.addStep(Eigen::Matrix3d::Zero(), w_osc, kDt, Eigen::Vector3d(0.0, 0.0, fz));
    osc_plus_turn.addStep(Eigen::Matrix3d::Zero(), w_osc + turn_offset, kDt, Eigen::Vector3d(0.0, 0.0, fz));
  }

  // Direct oracle: integrate piecewise-linear Theta(t) - (t/T)*Theta(T) with fine quadrature on each step.
  const double T = kSteps * kDt;
  Eigen::Vector3d theta_total = Eigen::Vector3d::Zero();
  double vz_total = 0.0;
  for (int k = 0; k < kSteps; ++k) {
    theta_total += kDt * rates[static_cast<std::size_t>(k)];
    vz_total += kDt * fzs[static_cast<std::size_t>(k)];
  }
  const Eigen::Vector3d w_mean = theta_total / T;
  const double fz_mean = vz_total / T;
  Eigen::Matrix3d oracle_rot = Eigen::Matrix3d::Zero();
  double oracle_vz = 0.0;
  Eigen::Vector3d th = Eigen::Vector3d::Zero();
  double vz = 0.0;
  for (int k = 0; k < kSteps; ++k) {
    const Eigen::Vector3d dw = rates[static_cast<std::size_t>(k)] - w_mean;
    const double dfz = fzs[static_cast<std::size_t>(k)] - fz_mean;
    const Eigen::Vector3d th_m = th + 0.5 * kDt * dw;
    const Eigen::Vector3d th_1 = th + kDt * dw;
    oracle_rot += (kDt / 6.0) * (th * th.transpose() + 4.0 * th_m * th_m.transpose() + th_1 * th_1.transpose());
    const double vz_m = vz + 0.5 * kDt * dfz;
    const double vz_1 = vz + kDt * dfz;
    oracle_vz += (kDt / 6.0) * (vz * vz + 4.0 * vz_m * vz_m + vz_1 * vz_1);
    th = th_1;
    vz = vz_1;
  }
  oracle_rot /= T;
  oracle_vz /= T;

  const Eigen::Matrix3d actual_rot = osc_only.oscillatoryRotCov();
  const Eigen::Matrix3d shifted_rot = osc_plus_turn.oscillatoryRotCov();
  ASSERT_GT(oracle_rot.trace(), 1e-8);
  ASSERT_GT(oracle_vz, 1e-5);
  EXPECT_LT((actual_rot - oracle_rot).cwiseAbs().maxCoeff(), 1e-15);
  EXPECT_LT((shifted_rot - oracle_rot).cwiseAbs().maxCoeff(), 1e-14);
  EXPECT_NEAR(osc_only.verticalVelocityVibrationVariance(), oracle_vz, 1e-15);

  // Adding oscillatory_rot_cov into computeScanCoherentRotCov adds it directly with zero scaling factor.
  const Eigen::Matrix3d base =
    fast_lio::computeScanCoherentRotCov(1e-3, Eigen::Matrix3d::Zero(), 1e-3, Eigen::Vector3d::Zero(), 0.0);
  const Eigen::Matrix3d with_vib =
    fast_lio::computeScanCoherentRotCov(1e-3, Eigen::Matrix3d::Zero(), 1e-3, Eigen::Vector3d::Zero(), 0.0, actual_rot);
  EXPECT_LT(((with_vib - base) - actual_rot).cwiseAbs().maxCoeff(), 1e-16);
}
