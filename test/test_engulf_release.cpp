// Tests for engulf_release.hpp: the released velocity decision, and every velocity written outside an update as the
// step of the filter's error it is.
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <cmath>
#include <gtest/gtest.h>
#include <limits>

#include "engulf_release.hpp"
#include "ikfom_esekf_extern.hpp"
#include "use-ikfom.hpp"

namespace
{
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kDeg = M_PI / 180.0;

Eigen::Matrix3d yawRotation(double yaw_rad)
{
  return Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

fast_lio::ReleaseVelocityParams legParams()
{
  fast_lio::ReleaseVelocityParams p;
  p.source = fast_lio::ReleaseVelocitySource::kLeg;
  p.leg_max_age_s = 0.5;
  p.leg_sigma = 0.3;
  p.keep_sigma = 0.5;
  p.zero_sigma = 0.0;
  p.max_speed = 3.0;
  return p;
}
}  // namespace

TEST(ReleaseVelocity, ZeroSourceReproducesTheLegacyDiscard)
{
  fast_lio::ReleaseVelocityParams p;  // defaults: kZero, zero_sigma 0
  const auto d = fast_lio::releaseVelocity(
    Eigen::Vector3d(0.7, 0.1, 0.0), Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.8, 0.0, 0.0), 0.05, p);
  EXPECT_EQ(d.used, fast_lio::ReleaseVelocitySource::kZero);
  EXPECT_DOUBLE_EQ(d.velocity.norm(), 0.0);
  EXPECT_DOUBLE_EQ(d.sigma, 0.0);
}

TEST(ReleaseVelocity, ZeroSourceCanStillWriteAnHonestSigma)
{
  fast_lio::ReleaseVelocityParams p;
  p.zero_sigma = 0.5;
  const auto d = fast_lio::releaseVelocity(
    Eigen::Vector3d(0.7, 0.1, 0.0), Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.8, 0.0, 0.0), 0.05, p);
  EXPECT_EQ(d.used, fast_lio::ReleaseVelocitySource::kZero);
  EXPECT_DOUBLE_EQ(d.sigma, 0.5);
}

TEST(ReleaseVelocity, FreshLegSampleIsRotatedIntoTheWorld)
{
  const Eigen::Matrix3d R = yawRotation(90.0 * kDeg);  // body x -> world y
  const auto d =
    fast_lio::releaseVelocity(Eigen::Vector3d(0.7, 0.1, 0.0), R, Eigen::Vector3d(0.8, 0.0, 0.0), 0.1, legParams());
  EXPECT_EQ(d.used, fast_lio::ReleaseVelocitySource::kLeg);
  EXPECT_NEAR(d.velocity.x(), 0.0, 1e-12);
  EXPECT_NEAR(d.velocity.y(), 0.8, 1e-12);
  EXPECT_NEAR(d.velocity.z(), 0.0, 1e-12);
  EXPECT_DOUBLE_EQ(d.sigma, 0.3);
}

TEST(ReleaseVelocity, StaleOrMissingOrNaNLegFallsBackToTheEstimate)
{
  const Eigen::Vector3d est(0.7, 0.1, 0.0);
  const auto stale =
    fast_lio::releaseVelocity(est, Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.8, 0.0, 0.0), 0.9, legParams());
  EXPECT_EQ(stale.used, fast_lio::ReleaseVelocitySource::kKeep);
  EXPECT_TRUE(stale.velocity.isApprox(est));
  EXPECT_DOUBLE_EQ(stale.sigma, 0.5);
  const auto none =
    fast_lio::releaseVelocity(est, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), -1.0, legParams());
  EXPECT_EQ(none.used, fast_lio::ReleaseVelocitySource::kKeep);
  const auto nan =
    fast_lio::releaseVelocity(est, Eigen::Matrix3d::Identity(), Eigen::Vector3d(kNaN, 0.0, 0.0), 0.1, legParams());
  EXPECT_EQ(nan.used, fast_lio::ReleaseVelocitySource::kKeep);
  const auto nan_age =
    fast_lio::releaseVelocity(est, Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.8, 0.0, 0.0), kNaN, legParams());
  EXPECT_EQ(nan_age.used, fast_lio::ReleaseVelocitySource::kKeep);
}

TEST(ReleaseVelocity, RunawayOrNonFiniteEstimateIsDiscarded)
{
  fast_lio::ReleaseVelocityParams p = legParams();
  p.source = fast_lio::ReleaseVelocitySource::kKeep;
  const auto runaway = fast_lio::releaseVelocity(
    Eigen::Vector3d(4.0, 0.0, 0.0), Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), -1.0, p);
  EXPECT_EQ(runaway.used, fast_lio::ReleaseVelocitySource::kZero);
  EXPECT_DOUBLE_EQ(runaway.velocity.norm(), 0.0);
  const auto inf = fast_lio::releaseVelocity(
    Eigen::Vector3d(kInf, 0.0, 0.0), Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), -1.0, p);
  EXPECT_EQ(inf.used, fast_lio::ReleaseVelocitySource::kZero);
  // a leg sample still wins over a runaway estimate
  const auto leg = fast_lio::releaseVelocity(
    Eigen::Vector3d(4.0, 0.0, 0.0), Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.6, 0.0, 0.0), 0.1, legParams());
  EXPECT_EQ(leg.used, fast_lio::ReleaseVelocitySource::kLeg);
}

namespace
{
using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
using Cov = Filter::cov;
using fast_lio::ImuSpecificForceWindow;
using fast_lio::SpecificForceEdge;
using fast_lio::VelocityAssignment;
constexpr int kRot = fast_lio::imu_step_detail::kRot;
constexpr int kVel = fast_lio::imu_step_detail::kVel;
constexpr int kGyroBias = fast_lio::imu_step_detail::kGyroBias;

// Dense, correlated and positive definite, with variances near `scale`.
Cov correlatedCovariance(double scale)
{
  Cov lower = Cov::Zero();
  for (int row = 0; row < lower.rows(); ++row) {
    lower(row, row) = 0.3 + 0.01 * row;
    for (int col = 0; col < row; ++col)
      lower(row, col) = 0.035 * std::sin(1.0 + row + 2.0 * col);
  }
  return scale * lower * lower.transpose();
}

double leastEigenvalue(const Cov & m)
{
  return Eigen::SelfAdjointEigenSolver<Cov>(0.5 * (m + m.transpose()), Eigen::EigenvaluesOnly).eigenvalues().minCoeff();
}

// L with L L^T = m, for m positive semidefinite (rank deficient too).
template<typename Matrix>
Matrix squareRoot(const Matrix & m)
{
  const Eigen::SelfAdjointEigenSolver<Matrix> eigen(0.5 * (m + m.transpose()));
  return eigen.eigenvectors() * eigen.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
}

// A window at rest whose part G is the IMU noise of forty steps of a turning body.
ImuSpecificForceWindow windowWithNoise()
{
  ImuSpecificForceWindow window;
  window.restart(fast_lio::restingEdge());
  fast_lio::ImuContinuousPsd psd;
  psd.gyr.setConstant(2.5e-7);
  psd.acc.setConstant(2.3e-5);
  psd.b_gyr.setConstant(2.0e-10);
  psd.b_acc.setConstant(1.0e-7);
  fast_lio::ImuStepInput in;
  in.h = 0.005;
  in.rotation = Eigen::AngleAxisd(0.3, Eigen::Vector3d(1.0, 2.0, -1.0).normalized()).toRotationMatrix();
  in.rate = Eigen::Vector3d(0.1, -0.2, 0.4);
  in.specific_force = Eigen::Vector3d(0.3, -0.2, 9.8);
  for (int k = 0; k < 40; ++k) {
    fast_lio::ImuSamplePair pair;
    pair.head.stamp_ns = k * 5000000LL;
    pair.tail.stamp_ns = (k + 1) * 5000000LL;
    pair.head.gyro_cov = pair.tail.gyro_cov = fast_lio::nominalReadingCovariance(psd.gyr, in.h);
    pair.head.force_cov = pair.tail.force_cov = fast_lio::nominalReadingCovariance(psd.acc, in.h);
    const fast_lio::ExactImuStep23 step = fast_lio::computeExactImuDiscretization(in, psd);
    window.accumulateSubstep(in, pair, in.rate, in.specific_force, psd, step.phi, step.qd);
  }
  return window;
}

// A filter at `velocity` with the covariance `prior` and its update record started.
Filter filterAt(const Eigen::Vector3d & velocity, const Cov & prior)
{
  Filter filter;
  state_ikfom state;
  state.rot = SO3(Eigen::AngleAxisd(0.5, Eigen::Vector3d(-1.0, 0.5, 2.0).normalized()).toRotationMatrix());
  state.vel = velocity;
  filter.change_x(state);
  Cov P = prior;
  filter.change_P(P);
  filter.restartUpdateTransition();
  return filter;
}

// The legs' edge at a release: the IMU point's velocity in the IMU frame, v_I = v_legs + (omega - b_g) x r, the
// gyro reading omega taken with the bias b_g, and the legs' errors that persist.
SpecificForceEdge legEdge()
{
  const Eigen::Vector3d legs(0.7, 0.05, -0.02);
  const Eigen::Vector3d omega(0.05, -0.02, 0.4);
  SpecificForceEdge leg(Eigen::Vector3d::Zero(), Eigen::Vector3d(0.04, 0.02, 0.03).asDiagonal().toDenseMatrix(), true);
  leg.has_leg_kinematics = true;
  leg.lever_arm = Eigen::Vector3d(0.3238, 0.0, 0.2793);
  leg.gyro_bias = Eigen::Vector3d(0.002, -0.001, 0.0015);
  leg.rate_body = omega - leg.gyro_bias;
  leg.velocity = legs + leg.rate_body.cross(leg.lever_arm);
  leg.forward_vel_body = legs;
  leg.gyro_end_cov = 2e-5 * Eigen::Matrix3d::Identity();
  leg.lever_sigma = 0.01;
  leg.mount_sigma = 0.5 * kDeg;
  leg.coherent_bias_root_imu = Eigen::Vector3d(0.02, 0.01, 0.005).asDiagonal();
  leg.first_imu_stamp_ns = 100;
  leg.last_imu_stamp_ns = 105;
  return leg;
}
}  // namespace

// A velocity that is kept is no step: the covariance, its cross terms, the window's part G and the filter's update
// record stay exactly as they were. A change across a hole under the guard's cap is kept the same way.
TEST(VelocityAssignment, AKeptVelocityIsNoStep)
{
  const Eigen::Vector3d velocity(0.4, -0.1, 0.05);
  const Cov prior = correlatedCovariance(1e-3);
  Filter filter = filterAt(velocity, prior);
  ImuSpecificForceWindow window = windowWithNoise();
  const Cov dependent = window.dependentCovariance();
  ASSERT_GT(dependent.cwiseAbs().maxCoeff(), 0.0);
  fast_lio::ReleaseVelocityParams p = legParams();
  p.source = fast_lio::ReleaseVelocitySource::kKeep;
  const auto kept = fast_lio::releaseVelocity(velocity, Eigen::Matrix3d::Identity(), legEdge(), 0.05, false, p);
  ASSERT_EQ(kept.used, fast_lio::ReleaseVelocitySource::kKeep);
  const VelocityAssignment a = fast_lio::releaseVelocityAssignment(kept, Eigen::Matrix3d::Identity(), legEdge());
  EXPECT_EQ(a.kind, VelocityAssignment::Kind::kKeep);
  fast_lio::applyVelocityAssignment(filter, window, a);
  EXPECT_TRUE(filter.get_P() == prior);
  EXPECT_TRUE(window.dependentCovariance() == dependent);
  EXPECT_FALSE(filter.updateTransitionPending());
  EXPECT_TRUE(Eigen::Vector3d(filter.get_x().vel) == velocity);

  const VelocityAssignment under =
    fast_lio::clampedVelocityAssignment(velocity, velocity + Eigen::Vector3d(0.1, 0.0, 0.0), 0.5, 0.2);
  EXPECT_EQ(under.kind, VelocityAssignment::Kind::kKeep);
  fast_lio::applyVelocityAssignment(filter, window, under);
  EXPECT_TRUE(filter.get_P() == prior);
  EXPECT_FALSE(filter.updateTransitionPending());
}

// The hole clamp v+ = v_ref + (dv_max / |d|) d, d = v - v_ref, takes the velocity's error by its derivative
// (dv_max / |d|)(I - d^ d^T), every cross term with it, and puts its own noise dv_max^2 d^ d^T + sigma^2 I on the
// velocity: the covariance is that one step, P+ = F P F^T + Q, and the window's G follows it as an update's transition.
TEST(VelocityAssignment, TheHoleClampIsItsDerivativeAsAStepOfTheError)
{
  const Eigen::Vector3d reference(0.2, 0.1, 0.0);
  const Eigen::Vector3d velocity(1.4, -0.6, 0.3);
  constexpr double kCap = 0.5;
  constexpr double kSigma = 0.2;
  const VelocityAssignment a = fast_lio::clampedVelocityAssignment(velocity, reference, kCap, kSigma);
  ASSERT_EQ(a.kind, VelocityAssignment::Kind::kLinear);
  const auto clamp = [&](const Eigen::Vector3d & v) -> Eigen::Vector3d {
    const Eigen::Vector3d d = v - reference;
    return reference + (kCap / d.norm()) * d;
  };
  EXPECT_LT((a.velocity - clamp(velocity)).norm(), 1e-15);
  constexpr double kStep = 1e-6;
  Eigen::Matrix3d numerical;
  for (int axis = 0; axis < 3; ++axis) {
    const Eigen::Vector3d step = kStep * Eigen::Vector3d::Unit(axis);
    numerical.col(axis) = (clamp(velocity + step) - clamp(velocity - step)) / (2.0 * kStep);
  }
  EXPECT_LT((a.rows.middleCols<3>(kVel) - numerical).cwiseAbs().maxCoeff(), 1e-9);
  Eigen::Matrix<double, 3, 23> others = a.rows;
  others.middleCols<3>(kVel).setZero();
  EXPECT_TRUE(others.isZero(0.0));
  const Eigen::Vector3d along = (velocity - reference).normalized();
  const Eigen::Matrix3d noise = kCap * kCap * along * along.transpose() + kSigma * kSigma * Eigen::Matrix3d::Identity();
  EXPECT_LT((a.noise - noise).cwiseAbs().maxCoeff(), 1e-15);
  EXPECT_TRUE(a.shared.isZero(0.0));

  const Cov prior = correlatedCovariance(1e-3);
  Filter filter = filterAt(velocity, prior);
  ImuSpecificForceWindow window = windowWithNoise();
  const Cov dependent = window.dependentCovariance();
  fast_lio::applyVelocityAssignment(filter, window, a);
  Cov F;
  Cov Q;
  Eigen::Matrix<double, 23, 9> S;
  fast_lio::velocityStateTransform(a, F, Q, S);
  EXPECT_TRUE(S.isZero(0.0));
  const Cov expected = F * prior * F.transpose() + Q;
  EXPECT_LT((filter.get_P() - expected).cwiseAbs().maxCoeff(), 1e-15);
  EXPECT_TRUE(Eigen::Vector3d(filter.get_x().vel) == a.velocity);
  Cov transition;
  ASSERT_TRUE(filter.takeUpdateTransition(transition));
  EXPECT_LT((transition - F).cwiseAbs().maxCoeff(), 1e-15);
  window.onFilterLinearStep(transition);
  EXPECT_LT((window.dependentCovariance() - F * dependent * F.transpose()).cwiseAbs().maxCoeff(),
            1e-12 * dependent.cwiseAbs().maxCoeff());
}

// A release from the legs writes v = R v_I. The truth is R Exp(theta) v_I(b_g + db_g) with the legs' persistent errors
// taken off, so the new velocity's error is -R [v_I]x theta + R [r]x db_g - R s w (+ the edge's own and the gyro
// endpoint's): the rows are the derivatives of that truth over the attitude and the gyro bias, and the persistent rows
// are its derivative over w, -R s, the sign of the edge's v_I - v_I_true = s w turned around. The lever arm's error dr
// moves the truth's lever term, the mounting's dth turns the legs' velocity into the IMU frame, and xi is a bias of the
// legs' velocity common to the window: a truth with r - dr, Exp(-dth) v_legs and v_legs - B xi.
TEST(VelocityAssignment, ALegReleaseIsTheLegsVelocityAsAStepOfTheError)
{
  const SpecificForceEdge leg = legEdge();
  const Eigen::Matrix3d R = Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.3, -1.0, 0.4).normalized()).toRotationMatrix();
  const fast_lio::ReleaseVelocityParams p = legParams();
  const auto d = fast_lio::releaseVelocity(Eigen::Vector3d(0.1, 0.0, 0.0), R, leg, 0.05, true, p);
  ASSERT_EQ(d.used, fast_lio::ReleaseVelocitySource::kLeg);
  EXPECT_LT((d.velocity - R * leg.velocity).norm(), 1e-15);
  EXPECT_DOUBLE_EQ(d.sigma, std::max(p.leg_sigma, std::sqrt(leg.maxVariance())));
  const auto unbounded = fast_lio::releaseVelocity(Eigen::Vector3d(0.1, 0.0, 0.0), R, leg, 0.05, false, p);
  EXPECT_EQ(unbounded.used, fast_lio::ReleaseVelocitySource::kKeep);

  const VelocityAssignment a = fast_lio::releaseVelocityAssignment(d, R, leg);
  ASSERT_EQ(a.kind, VelocityAssignment::Kind::kLinear);
  EXPECT_LT((a.persistent + R * leg.structure()).cwiseAbs().maxCoeff(), 1e-15);

  // The truth's velocity less the written one, for an attitude error theta, a gyro bias error db and the persistent
  // errors w = (dr / lever_sigma, dth / mount_sigma, xi).
  const Eigen::Vector3d omega = leg.rate_body + leg.gyro_bias;
  const auto error =
    [&](const Eigen::Vector3d & theta, const Eigen::Vector3d & db, const Eigen::Matrix<double, 9, 1> & w) {
      const Eigen::Vector3d lever = leg.lever_arm - leg.lever_sigma * w.head<3>();
      const Eigen::Vector3d turn = -leg.mount_sigma * w.segment<3>(3);
      const Eigen::Matrix3d mount = turn.norm() > 0.0
                                      ? Eigen::Matrix3d(Eigen::AngleAxisd(turn.norm(), turn.normalized()))
                                      : Eigen::Matrix3d::Identity();
      const Eigen::Vector3d legs = mount * leg.forward_vel_body - leg.coherent_bias_root_imu * w.tail<3>();
      const Eigen::Vector3d truth_imu = legs + (omega - (leg.gyro_bias + db)).cross(lever);
      const Eigen::Matrix3d attitude =
        theta.norm() > 0.0 ? Eigen::Matrix3d(R * Eigen::AngleAxisd(theta.norm(), theta.normalized())) : R;
      return Eigen::Vector3d(attitude * truth_imu - a.velocity);
    };
  constexpr double kStep = 1e-6;
  const Eigen::Vector3d none = Eigen::Vector3d::Zero();
  const Eigen::Matrix<double, 9, 1> no_w = Eigen::Matrix<double, 9, 1>::Zero();
  EXPECT_LT(error(none, none, no_w).norm(), 1e-15);
  Eigen::Matrix3d attitude_rows;
  Eigen::Matrix3d bias_rows;
  Eigen::Matrix<double, 3, 9> persistent_rows;
  for (int axis = 0; axis < 3; ++axis) {
    const Eigen::Vector3d step = kStep * Eigen::Vector3d::Unit(axis);
    attitude_rows.col(axis) = (error(step, none, no_w) - error(-step, none, no_w)) / (2.0 * kStep);
    bias_rows.col(axis) = (error(none, step, no_w) - error(none, -step, no_w)) / (2.0 * kStep);
  }
  for (int col = 0; col < 9; ++col) {
    const Eigen::Matrix<double, 9, 1> step = kStep * Eigen::Matrix<double, 9, 1>::Unit(col);
    persistent_rows.col(col) = (error(none, none, step) - error(none, none, -step)) / (2.0 * kStep);
  }
  EXPECT_LT((a.rows.middleCols<3>(kRot) - attitude_rows).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_LT((a.rows.middleCols<3>(kGyroBias) - bias_rows).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_LT((a.persistent - persistent_rows).cwiseAbs().maxCoeff(), 1e-9);
  Eigen::Matrix<double, 3, 23> others = a.rows;
  others.middleCols<3>(kRot).setZero();
  others.middleCols<3>(kGyroBias).setZero();
  EXPECT_TRUE(others.isZero(0.0));
  EXPECT_LT((a.noise - d.sigma * d.sigma * Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 1e-15);
  const Eigen::Matrix3d lever = R * fast_lio::imu_step_detail::skew(leg.lever_arm);
  EXPECT_LT((a.shared - lever * leg.gyro_end_cov * lever.transpose()).cwiseAbs().maxCoeff(), 1e-18);
}

// The legs' lever term reads gyro samples the filter's prediction took too: the new velocity's error F e + E c, c of
// covariance C_c, is correlated with the filter's error e through its IMU-driven part d, Cov(d) <= G, alone. The
// assignment takes the split covariance intersection's step, P+ = F (P + G) F^T + Q + S S^T + 2 E C_c E^T, and G the
// Hilbert Cauchy-Schwarz bound (1 + b/a) F G F^T + (1 + a/b) E C_c E^T under the physical unit metric W_unit: whatever
// the correlation of c with d, as much along it as it can be, against it or none, the claim and the bound are no
// smaller than the error's covariance and its driven part's.
TEST(VelocityAssignment, ALegReleaseWhoseGyroTheFilterTookIsBoundedThroughG)
{
  const SpecificForceEdge leg = legEdge();
  const Eigen::Matrix3d R = Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.3, -1.0, 0.4).normalized()).toRotationMatrix();
  const auto d = fast_lio::releaseVelocity(Eigen::Vector3d(0.1, 0.0, 0.0), R, leg, 0.05, true, legParams());
  const VelocityAssignment a = fast_lio::releaseVelocityAssignment(d, R, leg);
  ASSERT_FALSE(a.shared.isZero(0.0));
  ImuSpecificForceWindow window = windowWithNoise();
  const Cov G = window.dependentCovariance();
  const Cov independent = correlatedCovariance(1e-4);
  const Cov prior = independent + G;
  Filter filter = filterAt(Eigen::Vector3d(0.3, 0.0, 0.0), prior);
  fast_lio::applyVelocityAssignment(filter, window, a);
  EXPECT_FALSE(filter.updateTransitionPending());

  Cov F;
  Cov Q;
  Eigen::Matrix<double, 23, 9> S;
  fast_lio::velocityStateTransform(a, F, Q, S);
  Eigen::Matrix<double, 23, 3> E = Eigen::Matrix<double, 23, 3>::Zero();
  E.middleRows<3>(kVel).setIdentity();
  const Cov claimed_stochastic = F * (prior + G) * F.transpose() + Q + S.rightCols<3>() * S.rightCols<3>().transpose() +
                                 2.0 * E * a.shared * E.transpose();
  const Cov claimed_total = claimed_stochastic + S.leftCols<6>() * S.leftCols<6>().transpose();
  const auto unitMetricNorm = [](const Cov & m) {
    double sum = 0.0;
    for (int i = 0; i < 23; ++i) {
      if (m(i, i) > 0.0) {
        const double w = ((i >= 15 && i < 18) || i >= 21) ? 10000.0
                         : (i >= 18 && i < 21)            ? 1000.0
                         : (i >= 3 && i < 12)             ? 100.0
                                                          : 1.0;
        sum += w * m(i, i);
      }
    }
    return std::sqrt(sum);
  };
  const Cov carried_pred = 0.5 * (F * G * F.transpose() + (F * G * F.transpose()).transpose());
  const Cov shared_meas = 0.5 * (E * a.shared * E.transpose() + (E * a.shared * E.transpose()).transpose());
  const double norm_pred = unitMetricNorm(carried_pred);
  const double norm_meas = unitMetricNorm(shared_meas);
  const Cov bound =
    0.5 * (((1.0 + norm_meas / norm_pred) * carried_pred + (1.0 + norm_pred / norm_meas) * shared_meas) +
           ((1.0 + norm_meas / norm_pred) * carried_pred + (1.0 + norm_pred / norm_meas) * shared_meas).transpose());
  const double scale = claimed_total.cwiseAbs().maxCoeff();
  ASSERT_NE(filter.calibrationHistory(), nullptr);
  EXPECT_TRUE(filter.calibrationHistory()->leftCols<7>().isZero(0.0));
  EXPECT_LT((filter.calibrationHistory()->rightCols<6>() - S.leftCols<6>()).cwiseAbs().maxCoeff(), 1e-15);
  EXPECT_LT((filter.get_P() - claimed_stochastic).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_LT((filter.totalCovariance() - claimed_total).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_LT((window.dependentCovariance() - bound).cwiseAbs().maxCoeff(), 1e-12 * scale);
  EXPECT_TRUE(Eigen::Vector3d(filter.get_x().vel) == a.velocity);

  // d = L u, c = sqrt(C_c) U u with U's rows orthonormal: along F's velocity rows of L, against them, or apart.
  const Cov L = squareRoot(G);
  const Eigen::Matrix3d shared_root = squareRoot(a.shared);
  const Eigen::Matrix<double, 3, 23> met = E.transpose() * F * L;
  const Eigen::JacobiSVD<Eigen::Matrix<double, 3, 23>> svd(met, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Matrix<double, 3, 23> polar = svd.matrixU() * svd.matrixV().leftCols<3>().transpose();
  for (const double sign : {1.0, -1.0, 0.0}) {
    Eigen::Matrix<double, 23, 26> driven = Eigen::Matrix<double, 23, 26>::Zero();
    driven.leftCols<23>() = F * L;
    if (sign != 0.0)
      driven.leftCols<23>() += E * shared_root * (sign * polar);
    else
      driven.rightCols<3>() = E * shared_root;
    const Cov driven_cov = driven * driven.transpose();
    const Cov truth_stochastic =
      F * independent * F.transpose() + Q + S.rightCols<3>() * S.rightCols<3>().transpose() + driven_cov;
    const Cov truth_total = truth_stochastic + S.leftCols<6>() * S.leftCols<6>().transpose();
    EXPECT_GE(leastEigenvalue(filter.get_P() - truth_stochastic), -1e-12 * scale) << sign;
    EXPECT_GE(leastEigenvalue(filter.totalCovariance() - truth_total), -1e-12 * scale) << sign;
    EXPECT_GE(leastEigenvalue(window.dependentCovariance() - driven_cov), -1e-12 * scale) << sign;
  }
}

TEST(VelocityAssignment, PreLidarClampAndLegReleaseRecordExact13DWitnessAndComposeRigidSensitivity)
{
  const Cov prior = correlatedCovariance(1e-3);
  Filter filter = filterAt(Eigen::Vector3d(1.2, -0.4, 0.2), prior);
  filter.restartLinearSteps();
  ImuSpecificForceWindow window = windowWithNoise();

  // Pre-LiDAR scan-hole clamp is recorded in the pre-LiDAR witness segment without breaking exactness.
  const VelocityAssignment clamp =
    fast_lio::clampedVelocityAssignment(Eigen::Vector3d(1.2, -0.4, 0.2), Eigen::Vector3d(0.1, 0.0, 0.0), 0.4, 0.15);
  ASSERT_EQ(clamp.kind, VelocityAssignment::Kind::kLinear);
  fast_lio::applyVelocityAssignment(filter, window, clamp, 1.0);
  EXPECT_TRUE(filter.preLidarStepsExact());
  EXPECT_TRUE(filter.hasPreLidarStep());
  EXPECT_TRUE(filter.preLidarTheta().isZero(0.0));

  // Follow with a kLeg velocity release and verify 13D calibration_history_ and totalCovariance() composition.
  const SpecificForceEdge leg = legEdge();
  const Eigen::Matrix3d R1 = yawRotation(25.0 * kDeg);
  const auto dec1 = fast_lio::releaseVelocity(Eigen::Vector3d::Zero(), R1, leg, 0.05, true, legParams());
  const VelocityAssignment rel1 = fast_lio::releaseVelocityAssignment(dec1, R1, leg);
  fast_lio::applyVelocityAssignment(filter, window, rel1, 1.1);
  ASSERT_NE(filter.calibrationHistory(), nullptr);
  EXPECT_TRUE(filter.calibrationHistory()->leftCols<7>().isZero(0.0));
  EXPECT_LT((filter.calibrationHistory()->block<3, 6>(kVel, 7) - rel1.persistent.leftCols<6>()).cwiseAbs().maxCoeff(),
            1e-15);

  // Carry velocity sensitivity into position via an exact prediction step, then release again after a 180 deg turn.
  Cov phi = Cov::Identity();
  phi.block<3, 3>(0, kVel) = 0.5 * Eigen::Matrix3d::Identity();
  filter.predict_exact_step(filter.get_x(), phi, Cov::Zero());
  const Eigen::Matrix<double, 3, 6> expected_pos_j = 0.5 * rel1.persistent.leftCols<6>();
  EXPECT_LT((filter.calibrationHistory()->block<3, 6>(0, 7) - expected_pos_j).cwiseAbs().maxCoeff(), 1e-15);

  const Eigen::Matrix3d R2 = R1 * yawRotation(M_PI);
  const auto dec2 = fast_lio::releaseVelocity(Eigen::Vector3d::Zero(), R2, leg, 0.05, true, legParams());
  const VelocityAssignment rel2 = fast_lio::releaseVelocityAssignment(dec2, R2, leg);
  fast_lio::applyVelocityAssignment(filter, window, rel2, 10.0);
  EXPECT_LT((filter.calibrationHistory()->block<3, 6>(0, 7) - expected_pos_j).cwiseAbs().maxCoeff(), 1e-15);
  EXPECT_LT((filter.calibrationHistory()->block<3, 6>(kVel, 7) - rel2.persistent.leftCols<6>()).cwiseAbs().maxCoeff(),
            1e-15);
  const Cov expected_total = filter.get_P() + (*filter.calibrationHistory()) * filter.thetaCovariance() *
                                                filter.calibrationHistory()->transpose();
  EXPECT_LT((filter.totalCovariance() - expected_total).cwiseAbs().maxCoeff(), 1e-15);
}

// Astra P1-01 regression: when both current velocity v and previous-scan reference velocity r carry a common
// unit wheel rigid error along the radial clamp direction (where D = dv+/dv has radial eigenvalue 0),
// dv+ = D dv + (I - D) dr still carries (I - D) J_ref = 1.0 along the radial axis, plus reference stochastic cov.
TEST(VelocityAssignment, ScanHoleClampPropagatesReferenceVelocityRigidErrorAndStochasticCov)
{
  const Eigen::Vector3d vel(1.0, 0.0, 0.0);
  const Eigen::Vector3d ref(0.0, 0.0, 0.0);
  constexpr double kDvMax = 0.2;
  constexpr double kSigma = 0.1;

  Filter filter = filterAt(vel, Cov::Zero());
  filter.restartLinearSteps();
  ImuSpecificForceWindow window;
  window.reset();

  // Seed a unit rigid wheel error on v_x (col 7) via an exact linear step so calibrationHistory()(kVel, 7) == 1.0.
  Filter::CalibrationHistory b_seed = Filter::CalibrationHistory::Zero();
  b_seed(kVel, 7) = 1.0;
  filter.applyLinearStep(Cov::Identity(), Cov::Zero(), &b_seed);
  ASSERT_NE(filter.calibrationHistory(), nullptr);
  ASSERT_NEAR((*filter.calibrationHistory())(kVel, 7), 1.0, 1e-15);

  // Reference velocity from the previous scan also carries the same unit rigid wheel error and stochastic cov.
  Eigen::Matrix<double, 3, 13> ref_j = Eigen::Matrix<double, 3, 13>::Zero();
  ref_j(0, 7) = 1.0;
  const Eigen::Matrix3d ref_cov = 0.04 * Eigen::Matrix3d::Identity();

  const VelocityAssignment clamp = fast_lio::clampedVelocityAssignment(vel, ref, kDvMax, kSigma, &ref_j, &ref_cov);
  ASSERT_EQ(clamp.kind, VelocityAssignment::Kind::kLinear);
  EXPECT_NEAR(clamp.rows(0, kVel), 0.0, 1e-15);    // radial direction is saturated (D_xx == 0)
  EXPECT_NEAR(clamp.ref_theta(0, 7), 1.0, 1e-15);  // (I - D) * ref_j carries full radial rigid sensitivity

  // Numerical directional derivative when both v and r shift by common perturbation eps * e_x.
  constexpr double kEps = 1e-6;
  const Eigen::Vector3d d_common(kEps, 0.0, 0.0);
  const Eigen::Vector3d v_plus =
    fast_lio::clampedVelocityAssignment(vel + d_common, ref + d_common, kDvMax, kSigma).velocity;
  const Eigen::Vector3d v_minus =
    fast_lio::clampedVelocityAssignment(vel - d_common, ref - d_common, kDvMax, kSigma).velocity;
  const double num_deriv_x = (v_plus.x() - v_minus.x()) / (2.0 * kEps);
  EXPECT_NEAR(num_deriv_x, 1.0, 1e-10);

  fast_lio::applyVelocityAssignment(filter, window, clamp, 1.0);
  ASSERT_NE(filter.calibrationHistory(), nullptr);
  EXPECT_NEAR((*filter.calibrationHistory())(kVel, 7), 1.0, 1e-14);
  const double total_var_x = filter.totalCovariance()(kVel, kVel);
  // Radial total variance must dominate unit wheel error (1.0) + reference stochastic (0.04) + clamp protection.
  EXPECT_GE(total_var_x, 1.04 + kSigma * kSigma * 0.5);
  EXPECT_TRUE(filter.preLidarStepsExact());
  EXPECT_NEAR(filter.preLidarTheta()(kVel, 7), 1.0, 1e-14);
}
