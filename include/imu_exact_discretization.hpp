// imu_exact_discretization.hpp — one prediction step of the filter's IMU state and error state in closed form.
//
// The noise parameters are continuous power spectral densities: gyr [rad^2/s], acc [m^2/s^3], b_gyr [rad^2/s^3]
// and b_acc [m^2/s^5], per axis of the IMU frame. Over a step of length h the bias-removed rate w and specific force
// f are held at the step's inputs, and the motion integrates exactly (propagateExactImuNominal):
//
//   R+ = R Exp(phi),   v+ = v + h (R J_l f + g),   p+ = p + h v + h^2 (R N_2 f + g / 2),   phi = h w
//
// with J_l = (1/h) int_0^h Exp(w t) dt, SO(3)'s left Jacobian, and N_2 = (1/h^2) int_0^h (h - t) Exp(w t) dt. The
// transition phi below is that step's derivative over the filter's error state (use-ikfom.hpp), and the step noise qd
// the integral of the error dynamics
//
//   d(theta)/dt = -[w]x theta - b_g - n_g          d(b_g)/dt = n_bg
//   d(v)/dt     = -R(t) [f]x theta - R(t) b_a + B_g xi - R(t) n_a     d(b_a)/dt = n_ba
//   d(p)/dt     = v
//
// along the attitude R(t) = R Exp(w t) the step turns through, by four-point Gauss-Legendre quadrature: what the
// noise of an instant becomes by the step's end is the step's own transition over the rest of it. Two steps compose
// to the one over both, nominal, transition and noise; the filter and the export companion take the one pair
// computed here, and the gravity window (imu_specific_force_window.hpp) its share of the same noise
// (computeExactWindowStep).
//
// Across an IMU gap there is no specific force at all: the body keeps its world velocity, p+ = p + h v, v+ = v, and
// turns at the gap's rate (propagateExactGapNominal). Its error moves by that motion's derivative and takes the
// gyro's and the biases' noise only (fillExactGapTransition23, fillExactGapNoise23); what the gap leaves unknown of
// the motion is the gap prior's (imu_gap_prior.hpp).
//
// The inputs of a step are the mean of the two raw samples around it. When the rate changed between them, the
// trapezoid leaves an error the white noise does not account for: of a rate that moved by `change` across the
// step, the Brownian-bridge variance of the integral is h^2/12 change change^T. The part of the change the
// samples' own white noise explains (2 psd / h along the change) is taken off first, so a platform at rest adds
// nothing and a footfall adds what it left unmodelled (quadratureRemainder3d). The step noise leaves it out: the
// footfall oscillation the IMU samples is band-limited, and the trapezoid errors of its steps cancel along the
// oscillation instead of adding up as independent bridges.
//
// Pure C++ + Eigen. No ROS, no estimator types.

#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace fast_lio
{

/// Continuous power spectral densities of the IMU's noise, per axis of the IMU frame.
struct ImuContinuousPsd
{
  Eigen::Vector3d gyr = Eigen::Vector3d::Zero();    ///< rad^2/s, angular random walk squared
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();    ///< m^2/s^3, velocity random walk squared
  Eigen::Vector3d b_gyr = Eigen::Vector3d::Zero();  ///< rad^2/s^3, gyro bias random walk
  Eigen::Vector3d b_acc = Eigen::Vector3d::Zero();  ///< m^2/s^5, accelerometer bias random walk
};

/// One step as the filter takes it: the state's attitude at the step's start and the inputs held over it.
struct ImuStepInput
{
  double h = 0.0;                                                                     ///< s
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();                             ///< body to world
  Eigen::Vector3d rate = Eigen::Vector3d::Zero();                                     ///< rad/s, bias removed
  Eigen::Vector3d specific_force = Eigen::Vector3d::Zero();                           ///< m/s^2, bias removed
  Eigen::Matrix<double, 3, 2> gravity_tangent = Eigen::Matrix<double, 3, 2>::Zero();  ///< the gravity state's basis
  Eigen::Vector3d rate_change = Eigen::Vector3d::Zero();   ///< rad/s, the raw rate's change across the step
  Eigen::Vector3d force_change = Eigen::Vector3d::Zero();  ///< m/s^2, the raw specific force's change across it
};

/// The transition and the step noise over the filter's 23 error states (use-ikfom.hpp).
struct ExactImuStep23
{
  using Matrix = Eigen::Matrix<double, 23, 23>;
  Matrix phi = Matrix::Identity();
  Matrix qd = Matrix::Zero();
};

/// The position and velocity a step ends at, and the turn of its attitude, R+ = R Exp(turn).
struct ImuNominalStep
{
  Eigen::Vector3d turn = Eigen::Vector3d::Zero();
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
};

/// The gravity window's error (imu_specific_force_window.hpp) over the same step: z = (phi_w, eta_w), its attitude
/// error and its force integral's, moves as z+ = f_ww z + f_wbg delta_b_g + f_wn epsilon + w, delta_b_g a gyro bias
/// error the step held, epsilon = (epsilon_g, epsilon_a) the error of the step's input, held over it as the input is,
/// and q_ww = Cov(w). The window states its error against the biases at its end, so w is the walk of both biases
/// before the end. The input is the mean of two raw samples, so epsilon is their reading errors' mean: the window
/// carries it sample by sample, a sample two steps read once (ImuSpecificForceWindow::accumulateSubstep).
struct ExactWindowStep
{
  Eigen::Matrix<double, 6, 6> f_ww = Eigen::Matrix<double, 6, 6>::Identity();
  Eigen::Matrix<double, 6, 3> f_wbg = Eigen::Matrix<double, 6, 3>::Zero();
  Eigen::Matrix<double, 6, 6> f_wn = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 6> q_ww = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 3> q_wr = Eigen::Matrix<double, 6, 3>::Zero();
};

/// How a gap step's rate w(x) depends on the error state, over which its transition differentiates it: the attitude's
/// right perturbation, the gyro bias and the gravity's tangent. A gap that holds the bracketing samples' mean less
/// the bias has d w / d b_g = -I and nothing else; one that carries on only the rate about gravity
/// (imu_gap_prior.hpp: projectedGapRate) has all three.
struct GapRateDerivatives
{
  Eigen::Matrix3d attitude = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d bias = -Eigen::Matrix3d::Identity();
  Eigen::Matrix<double, 3, 2> gravity = Eigen::Matrix<double, 3, 2>::Zero();
};

namespace imu_step_detail
{
constexpr int kPos = 0;
constexpr int kRot = 3;
constexpr int kVel = 12;
constexpr int kGyroBias = 15;
constexpr int kAccelBias = 18;
constexpr int kGravity = 21;
/// The error states the IMU's noise reaches, three each, in the order of a NoiseGain's rows.
constexpr std::array<int, 5> kNoisedBlocks{kPos, kRot, kVel, kGyroBias, kAccelBias};
/// Phi(h - tau) G(tau) on those states, against the noise (n_g, n_a, n_bg, n_ba).
using NoiseGain = Eigen::Matrix<double, 15, 12>;

inline Eigen::Matrix3d skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

/// c_j(t) = sum_k (-1)^k t^(2k) / (2k + j + 1)!, j = 0..5, of the angle t = |phi|: c0 = sin t / t,
/// c1 = (1 - cos t) / t^2, c2 = (t - sin t) / t^3, c3 = (t^2 + 2 cos t - 2) / (2 t^4), and on by
/// c_{j+2} = (1 / (j + 1)! - c_j) / t^2. Below one radian the series is summed to a double's precision, where the
/// closed forms of the higher coefficients cancel to nothing; from one radian on the recursion no longer amplifies
/// rounding.
inline std::array<double, 6> turnSeries(double angle_sq)
{
  std::array<double, 6> c{};
  if (angle_sq < 1.0) {
    double factorial = 1.0;
    for (int j = 0; j < 6; ++j) {
      factorial *= j + 1;
      double term = 1.0 / factorial;
      double sum = term;
      for (int k = 1; std::abs(term) > std::numeric_limits<double>::epsilon() * std::abs(sum); ++k) {
        term *= -angle_sq / static_cast<double>((2 * k + j) * (2 * k + j + 1));
        sum += term;
      }
      c[j] = sum;
    }
    return c;
  }
  const double angle = std::sqrt(angle_sq);
  c[0] = std::sin(angle) / angle;
  c[1] = (1.0 - std::cos(angle)) / angle_sq;
  double factorial = 1.0;
  for (int j = 0; j < 4; ++j) {
    factorial *= j + 1;
    c[j + 2] = (1.0 / factorial - c[j]) / angle_sq;
  }
  return c;
}

/// A turn phi = w h and the operators of the motion over it: Exp(-phi) and Exp(phi), the right and left Jacobians
/// J_r and J_l, N_2, and the derivatives over phi of J_l f and N_2 f (with K = [phi]x, d(K f) = -[f]x dphi,
/// d(K^2 f) = -(K [f]x + [K f]x) dphi, and d(c_j) = (c_j' / t) phi^T dphi, c_j' / t = (j + 1) c_{j+2} - c_{j+1}).
struct Turn
{
  explicit Turn(const Eigen::Vector3d & turn) : phi(turn), k(skew(turn)), k_sq(k * k), c(turnSeries(turn.squaredNorm()))
  {}

  Eigen::Matrix3d expNeg() const { return Eigen::Matrix3d::Identity() - c[0] * k + c[1] * k_sq; }
  Eigen::Matrix3d expPos() const { return Eigen::Matrix3d::Identity() + c[0] * k + c[1] * k_sq; }
  Eigen::Matrix3d right() const { return Eigen::Matrix3d::Identity() - c[1] * k + c[2] * k_sq; }
  Eigen::Matrix3d left() const { return Eigen::Matrix3d::Identity() + c[1] * k + c[2] * k_sq; }
  Eigen::Matrix3d second() const { return 0.5 * Eigen::Matrix3d::Identity() + c[2] * k + c[3] * k_sq; }
  /// d(J_l f) / d(phi).
  Eigen::Matrix3d leftOfForce(const Eigen::Vector3d & f) const
  {
    return forceDerivative(f, c[1], c[2], 2.0 * c[3] - c[2], 3.0 * c[4] - c[3]);
  }
  /// d(N_2 f) / d(phi).
  Eigen::Matrix3d secondOfForce(const Eigen::Vector3d & f) const
  {
    return forceDerivative(f, c[2], c[3], 3.0 * c[4] - c[3], 4.0 * c[5] - c[4]);
  }

  Eigen::Vector3d phi;
  Eigen::Matrix3d k;
  Eigen::Matrix3d k_sq;
  std::array<double, 6> c;

private:
  // d(a K f + b K^2 f) / d(phi) with da, db the radial derivatives of a and b over the angle.
  Eigen::Matrix3d forceDerivative(const Eigen::Vector3d & f, double a, double b, double da, double db) const
  {
    const Eigen::Vector3d kf = k * f;
    const Eigen::Matrix3d f_cross = skew(f);
    return -a * f_cross - b * (k * f_cross + skew(kf)) + (da * kf + db * (k * kf)) * phi.transpose();
  }
};

/// One node of the four-point Gauss-Legendre rule on [0, h] (exact for polynomials of degree seven).
struct NoiseNode
{
  double weight = 0.0;                                     ///< the rule's weight on [0, h]
  double tau = 0.0;                                        ///< s, the node's time into the step
  double rest = 0.0;                                       ///< s, h - tau
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();  ///< R(tau), body to world
  Eigen::Matrix3d turn = Eigen::Matrix3d::Identity();      ///< Exp(w tau)
  NoiseGain gain = NoiseGain::Zero();
};

/// The nodes xi on [-1, 1] and their weights: +-sqrt(3/7 -+ 2/7 sqrt(6/5)), (18 +- sqrt(30)) / 36.
inline std::array<std::array<double, 2>, 4> gaussLegendre4()
{
  const double inner = std::sqrt(3.0 / 7.0 - 2.0 / 7.0 * std::sqrt(6.0 / 5.0));
  const double outer = std::sqrt(3.0 / 7.0 + 2.0 / 7.0 * std::sqrt(6.0 / 5.0));
  const double inner_weight = (18.0 + std::sqrt(30.0)) / 36.0;
  const double outer_weight = (18.0 - std::sqrt(30.0)) / 36.0;
  return {{{-outer, outer_weight}, {-inner, inner_weight}, {inner, inner_weight}, {outer, outer_weight}}};
}

/// What the noise of the node's instant becomes by the step's end, Phi(h - tau) G(tau), on the noised states:
/// G takes n_g to -theta, n_a to -R(tau) v, n_bg and n_ba to their biases.
inline NoiseNode noiseNode(const ImuStepInput & in, const std::array<double, 2> & rule)
{
  NoiseNode node;
  node.tau = 0.5 * in.h * (1.0 + rule[0]);
  node.rest = in.h - node.tau;
  node.weight = 0.5 * in.h * rule[1];
  node.turn = Turn(in.rate * node.tau).expPos();
  node.rotation = in.rotation * node.turn;
  const Turn rest(in.rate * node.rest);
  const Eigen::Vector3d & f = in.specific_force;
  const Eigen::Matrix3d & rot = node.rotation;
  const double r = node.rest;
  NoiseGain & m = node.gain;
  // Rows: position 0, attitude 3, velocity 6, gyro bias 9, accelerometer bias 12. Columns: n_g 0, n_a 3, n_bg 6,
  // n_ba 9.
  m.block<3, 3>(3, 0) = -rest.expNeg();
  m.block<3, 3>(6, 0) = r * rot * skew(rest.left() * f);
  m.block<3, 3>(0, 0) = r * r * rot * skew(rest.second() * f);
  m.block<3, 3>(6, 3) = -rot;
  m.block<3, 3>(0, 3) = -r * rot;
  m.block<3, 3>(3, 6) = -r * rest.right();
  m.block<3, 3>(6, 6) = -r * r * rot * rest.leftOfForce(f);
  m.block<3, 3>(0, 6) = -r * r * r * rot * rest.secondOfForce(f);
  m.block<3, 3>(9, 6).setIdentity();
  m.block<3, 3>(6, 9) = -r * rot * rest.left();
  m.block<3, 3>(0, 9) = -r * r * rot * rest.second();
  m.block<3, 3>(12, 9).setIdentity();
  return node;
}

inline Eigen::Matrix<double, 12, 1> noiseDensity(const ImuContinuousPsd & psd)
{
  Eigen::Matrix<double, 12, 1> density;
  density << psd.gyr, psd.acc, psd.b_gyr, psd.b_acc;
  return density;
}
}  // namespace imu_step_detail

/// The step's end state, in closed form at the step's inputs (in.rotation the attitude at its start).
inline ImuNominalStep propagateExactImuNominal(const ImuStepInput & in,
                                               const Eigen::Vector3d & position,
                                               const Eigen::Vector3d & velocity,
                                               const Eigen::Vector3d & gravity)
{
  const imu_step_detail::Turn turn(in.rate * in.h);
  const double h = in.h;
  ImuNominalStep out;
  out.turn = turn.phi;
  out.velocity = velocity + h * (in.rotation * (turn.left() * in.specific_force) + gravity);
  out.position = position + h * velocity + h * h * (in.rotation * (turn.second() * in.specific_force) + 0.5 * gravity);
  return out;
}

/// The step's error transition: the derivative of propagateExactImuNominal over the filter's error state.
inline void fillExactImuTransition23(const ImuStepInput & in, ExactImuStep23::Matrix & phi)
{
  using namespace imu_step_detail;
  const double h = in.h;
  const Turn turn(in.rate * h);
  const Eigen::Matrix3d & rot = in.rotation;
  const Eigen::Vector3d & f = in.specific_force;
  phi.setIdentity();
  phi.block<3, 3>(kRot, kRot) = turn.expNeg();
  phi.block<3, 3>(kRot, kGyroBias) = -h * turn.right();
  phi.block<3, 3>(kVel, kRot) = -h * rot * skew(turn.left() * f);
  phi.block<3, 3>(kVel, kGyroBias) = -h * h * rot * turn.leftOfForce(f);
  phi.block<3, 3>(kVel, kAccelBias) = -h * rot * turn.left();
  phi.block<3, 2>(kVel, kGravity) = h * in.gravity_tangent;
  phi.block<3, 3>(kPos, kVel) = h * Eigen::Matrix3d::Identity();
  phi.block<3, 3>(kPos, kRot) = -h * h * rot * skew(turn.second() * f);
  phi.block<3, 3>(kPos, kGyroBias) = -h * h * h * rot * turn.secondOfForce(f);
  phi.block<3, 3>(kPos, kAccelBias) = -h * h * rot * turn.second();
  phi.block<3, 2>(kPos, kGravity) = 0.5 * h * h * in.gravity_tangent;
}

/// The step noise: sum over the nodes of w Phi(h - tau) G Q_c G^T Phi(h - tau)^T, a congruence sum, so positive
/// semi-definite.
inline void fillExactImuNoise23(const ImuStepInput & in, const ImuContinuousPsd & psd, ExactImuStep23::Matrix & qd)
{
  using namespace imu_step_detail;
  const Eigen::Matrix<double, 12, 1> density = noiseDensity(psd);
  Eigen::Matrix<double, 15, 15> noised = Eigen::Matrix<double, 15, 15>::Zero();
  for (const auto & rule : gaussLegendre4()) {
    const NoiseNode node = noiseNode(in, rule);
    noised.noalias() += node.weight * (node.gain * density.asDiagonal() * node.gain.transpose());
  }
  qd.setZero();
  for (std::size_t a = 0; a < kNoisedBlocks.size(); ++a) {
    for (std::size_t b = 0; b < kNoisedBlocks.size(); ++b) {
      qd.block<3, 3>(kNoisedBlocks[a], kNoisedBlocks[b]) =
        0.5 * (noised.block<3, 3>(3 * a, 3 * b) + noised.block<3, 3>(3 * b, 3 * a).transpose());
    }
  }
}

/// The step noise of the input's own reading errors, under the sampling model. The input is the mean of two samples
/// held over the step, so its error (n_0 + n_1) / 2 moves the state as bias errors held over the step do: by the
/// transition's bias columns B (but for the biases' own rows, which no reading moves). A sample is read by every step
/// of the two pairs it belongs to, and a pair's input is held over several steps where a scan's end splits its span or
/// a scan's tail holds it past its later sample: the sample's contributions add before they square. With T_g >= h the
/// time a pair's input is held over all its steps, Cauchy-Schwarz bounds each sample's share by 2 (T_g / h) B Sigma
/// B^T / 4 per step (two pairs, then the steps of each): `hold` = T_g / h, `*_cov_sum` the two samples' covariances
/// summed. A pair held over one step at the nominal period gives B Sigma B^T = h q per step, the continuous density's
/// to first order in the step's turn; samples 50 ms apart with the nominal period's variance give ten times that.
inline void addSampledReadingNoise23(const ExactImuStep23::Matrix & phi,
                                     const Eigen::Matrix3d & gyro_cov_sum,
                                     const Eigen::Matrix3d & force_cov_sum,
                                     double hold,
                                     ExactImuStep23::Matrix & qd)
{
  using namespace imu_step_detail;
  Eigen::Matrix<double, 23, 3> gyro = phi.middleCols<3>(kGyroBias);
  gyro.middleRows<3>(kGyroBias).setZero();
  Eigen::Matrix<double, 23, 3> force = phi.middleCols<3>(kAccelBias);
  force.middleRows<3>(kAccelBias).setZero();
  const double weight = 0.5 * hold;
  qd.noalias() += gyro * (weight * gyro_cov_sum) * gyro.transpose();
  qd.noalias() += force * (weight * force_cov_sum) * force.transpose();
}

/// The step's transition and noise. h must be positive.
inline ExactImuStep23 computeExactImuDiscretization(const ImuStepInput & in, const ImuContinuousPsd & psd)
{
  ExactImuStep23 step;
  fillExactImuTransition23(in, step.phi);
  fillExactImuNoise23(in, psd, step.qd);
  return step;
}

/// The gravity window's share of the step, its rotation D and bias integral B at the step's start in the window's
/// start frame. The window integrates its readings at the step's midpoint rotation, D_mid = D Exp(phi / 2), so its
/// error moves by that rule: over a stretch r from rotation D_s,
///
///   phi_w += -[w]x phi_w - b_g:   Exp(-w r) phi_w - r J_r(w r) delta_b_g
///   eta_w += D [f]x phi_w:        r D_s Exp(w r / 2) [f]x Exp(-w r / 2) phi_w
///                                   - (r^2 / 2) D_s Exp(w r / 2) [f]x J_r(w r / 2) delta_b_g
///
/// An error of the step's input held over it moves z by f_wn epsilon, the derivative of the window's own integration
/// rule: the gyro's like a gyro bias error held over the step (f_wbg), the force's h D_mid. The accelerometer bias's
/// walk at tau adds -B(tau) n_ba to eta_w (the walk after tau is in the filter's end bias, not in
/// the window's readings), with B(tau) = B + tau D Exp(w tau / 2). The gyro bias's walk is read the same way, against
/// the bias at the window's end: the window's error from a gyro bias error held since its start is S delta_b_g
/// (gyro_bias_map S, S+ = f_ww S + f_wbg), so a walk at tau, which the readings before it did not see, adds
/// f_wbg(rest) - S+ to z, f_wbg(rest) the stretch's over the rest of the step. psd's white densities are not read:
/// what the samples' own errors are is the window's to say, sample by sample.
inline ExactWindowStep computeExactWindowStep(const ImuStepInput & in,
                                              const ImuContinuousPsd & psd,
                                              const Eigen::Matrix3d & window_rotation,
                                              const Eigen::Matrix3d & window_bias_integral,
                                              const Eigen::Matrix<double, 6, 3> & gyro_bias_map,
                                              double window_duration = 0.0)
{
  using namespace imu_step_detail;
  const Eigen::Vector3d & f = in.specific_force;
  // The window's error transition over r from rotation d, attitude rows then force rows.
  const auto stretch =
    [&](double r, const Eigen::Matrix3d & d, Eigen::Matrix<double, 6, 6> & ww, Eigen::Matrix<double, 6, 3> & wbg) {
      const Turn turn(in.rate * r);
      const Turn half(in.rate * (0.5 * r));
      const Eigen::Matrix3d d_mid = d * half.expPos();
      ww.setIdentity();
      ww.block<3, 3>(0, 0) = turn.expNeg();
      ww.block<3, 3>(3, 0) = r * d_mid * skew(f) * half.expNeg();
      wbg.topRows<3>() = -r * turn.right();
      wbg.bottomRows<3>() = -0.5 * r * r * d_mid * skew(f) * half.right();
    };
  ExactWindowStep out;
  stretch(in.h, window_rotation, out.f_ww, out.f_wbg);
  out.f_wn.leftCols<3>() = out.f_wbg;
  out.f_wn.block<3, 3>(3, 3) = in.h * window_rotation * Turn(in.rate * (0.5 * in.h)).expPos();
  const Eigen::Matrix<double, 6, 3> map_after = out.f_ww * gyro_bias_map + out.f_wbg;
  // The nodes' instants alone: the filter's gain at a node (noiseNode()) is not the window's.
  for (const auto & rule : gaussLegendre4()) {
    const double tau = 0.5 * in.h * (1.0 + rule[0]);
    const double weight = 0.5 * in.h * rule[1];
    const Eigen::Matrix3d d_tau = window_rotation * Turn(in.rate * tau).expPos();
    Eigen::Matrix<double, 6, 6> ww;
    Eigen::Matrix<double, 6, 3> wbg;
    stretch(in.h - tau, d_tau, ww, wbg);
    Eigen::Matrix<double, 6, 6> walk = Eigen::Matrix<double, 6, 6>::Zero();
    walk.leftCols<3>() = wbg - map_after;
    walk.block<3, 3>(3, 3) = -(window_bias_integral + tau * window_rotation * Turn(in.rate * (0.5 * tau)).expPos());
    Eigen::Matrix<double, 6, 1> density;
    density << psd.b_gyr, psd.b_acc;
    out.q_ww.noalias() += walk * (weight * (density.asDiagonal() * walk.transpose()));
    out.q_wr.noalias() += walk.leftCols<3>() * ((-weight * (window_duration + tau)) * psd.b_gyr.asDiagonal());
  }
  out.q_ww = (0.5 * (out.q_ww + out.q_ww.transpose())).eval();
  return out;
}

/// A step across an IMU gap: the world velocity held, the attitude turned at the gap's rate (in.rate; the specific
/// force and the gravity are not read).
inline ImuNominalStep
propagateExactGapNominal(const ImuStepInput & in, const Eigen::Vector3d & position, const Eigen::Vector3d & velocity)
{
  ImuNominalStep out;
  out.turn = in.rate * in.h;
  out.velocity = velocity;
  out.position = position + in.h * velocity;
  return out;
}

/// The gap step's error transition: the attitude turns, R+ = R Exp(h w(x)), the position takes the velocity; nothing
/// reaches the velocity or the position from the attitude, the biases or the gravity. Of a rate that depends on the
/// state the attitude takes its derivatives through the turn's right Jacobian: R Exp(theta) Exp(h w + h A e) =
/// R Exp(h w) Exp(Exp(-h w) theta + h J_r(h w) A e).
inline void
fillExactGapTransition23(const ImuStepInput & in, const GapRateDerivatives & rate, ExactImuStep23::Matrix & phi)
{
  using namespace imu_step_detail;
  const Turn turn(in.rate * in.h);
  const Eigen::Matrix3d carry = in.h * turn.right();
  phi.setIdentity();
  phi.block<3, 3>(kRot, kRot) = turn.expNeg() + carry * rate.attitude;
  phi.block<3, 3>(kRot, kGyroBias) = carry * rate.bias;
  phi.block<3, 2>(kRot, kGravity) = carry * rate.gravity;
  phi.block<3, 3>(kPos, kVel) = in.h * Eigen::Matrix3d::Identity();
}

/// The transition of a gap step that holds the bracketing samples' mean less the bias.
inline void fillExactGapTransition23(const ImuStepInput & in, ExactImuStep23::Matrix & phi)
{
  fillExactGapTransition23(in, GapRateDerivatives{}, phi);
}

/// The gap step's noise: the gyro's white noise and the two biases' walks, by the same quadrature as a step with
/// readings. No accelerometer reading exists to carry white noise into the velocity or the position.
inline void fillExactGapNoise23(const ImuStepInput & in, const ImuContinuousPsd & psd, ExactImuStep23::Matrix & qd)
{
  using namespace imu_step_detail;
  Eigen::Matrix3d att = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d att_bg = Eigen::Matrix3d::Zero();
  for (const auto & rule : gaussLegendre4()) {
    const double tau = 0.5 * in.h * (1.0 + rule[0]);
    const double rest = in.h - tau;
    const double weight = 0.5 * in.h * rule[1];
    const Turn turn(in.rate * rest);
    const Eigen::Matrix3d gyro = turn.expNeg();
    const Eigen::Matrix3d walk = rest * turn.right();
    att.noalias() += weight * (gyro * psd.gyr.asDiagonal() * gyro.transpose());
    att.noalias() += weight * (walk * psd.b_gyr.asDiagonal() * walk.transpose());
    att_bg.noalias() -= weight * (walk * psd.b_gyr.asDiagonal());
  }
  qd.setZero();
  qd.block<3, 3>(kRot, kRot) = 0.5 * (att + att.transpose());
  qd.block<3, 3>(kRot, kGyroBias) = att_bg;
  qd.block<3, 3>(kGyroBias, kRot) = att_bg.transpose();
  qd.block<3, 3>(kGyroBias, kGyroBias) = in.h * psd.b_gyr.asDiagonal();
  qd.block<3, 3>(kAccelBias, kAccelBias) = in.h * psd.b_acc.asDiagonal();
}

/// The noise of a gap step whose rate holds one gyro reading, w = A (reading - b_g) with A = reading_map (the identity
/// for the reading itself, u u^T for its part about gravity, GapRateDerivatives): the reading's own error n, of
/// covariance reading_cov (what its hold over all the steps that read it is charged per step,
/// addSampledReadingNoise23()), is the same over the whole step and turns the attitude by h J_r(h w) A n, not as a
/// white noise would; the gyro bias walks within the step and reaches the rate through rate.bias (the walk at tau,
/// h - tau before the end); the biases walk.
inline void fillExactHeldGapNoise23(const ImuStepInput & in,
                                    const ImuContinuousPsd & psd,
                                    const GapRateDerivatives & rate,
                                    const Eigen::Matrix3d & reading_map,
                                    const Eigen::Matrix3d & reading_cov,
                                    ExactImuStep23::Matrix & qd)
{
  using namespace imu_step_detail;
  const Eigen::Matrix3d carry = in.h * Turn(in.rate * in.h).right() * reading_map;
  Eigen::Matrix3d att = carry * reading_cov * carry.transpose();
  Eigen::Matrix3d att_bg = Eigen::Matrix3d::Zero();
  for (const auto & rule : gaussLegendre4()) {
    const double tau = 0.5 * in.h * (1.0 + rule[0]);
    const double rest = in.h - tau;
    const double weight = 0.5 * in.h * rule[1];
    const Eigen::Matrix3d walk = rest * Turn(in.rate * rest).right() * rate.bias;
    att.noalias() += weight * (walk * psd.b_gyr.asDiagonal() * walk.transpose());
    att_bg.noalias() += weight * (walk * psd.b_gyr.asDiagonal());
  }
  qd.setZero();
  qd.block<3, 3>(kRot, kRot) = 0.5 * (att + att.transpose());
  qd.block<3, 3>(kRot, kGyroBias) = att_bg;
  qd.block<3, 3>(kGyroBias, kRot) = att_bg.transpose();
  qd.block<3, 3>(kGyroBias, kGyroBias) = in.h * psd.b_gyr.asDiagonal();
  qd.block<3, 3>(kAccelBias, kAccelBias) = in.h * psd.b_acc.asDiagonal();
}

/// The gap step's transition and noise. h must be positive.
inline ExactImuStep23 computeExactGapDiscretization(const ImuStepInput & in, const ImuContinuousPsd & psd)
{
  ExactImuStep23 step;
  fillExactGapTransition23(in, step.phi);
  fillExactGapNoise23(in, psd, step.qd);
  return step;
}

/// The coefficients c2 and c3 of N_2 = I / 2 + c2 K + c3 K^2 (Turn::second()) at an angle, as turnSeries() sums
/// them: a point between two knots of a step lies on the same curve the knots are on.
inline std::array<double, 2> turnSecondCoefficients(double angle_sq)
{
  if (angle_sq < 1.0) {
    std::array<double, 2> c{};
    double factorial = 2.0;
    for (int j = 2; j < 4; ++j) {
      factorial *= j + 1;
      double term = 1.0 / factorial;
      double sum = term;
      for (int k = 1; std::abs(term) > std::numeric_limits<double>::epsilon() * std::abs(sum); ++k) {
        term *= -angle_sq / static_cast<double>((2 * k + j) * (2 * k + j + 1));
        sum += term;
      }
      c[static_cast<std::size_t>(j - 2)] = sum;
    }
    return c;
  }
  const std::array<double, 6> c = imu_step_detail::turnSeries(angle_sq);
  return {c[2], c[3]};
}

/// The position along one constant-rate step, s seconds after its start knot: of the step's closed form,
/// p(s) = p + s v + s^2 (R N_2(w s) f + g / 2) = p + s v + s^2 c0 + s^3 c2(|w| s) c1 + s^4 c3(|w| s) c2v, with the
/// step's world vectors c0 = (R f + g) / 2, c1 = R (w x f) and c2v = R (w x (w x f)). At s = h it is the end knot.
/// A gap step has no force and no gravity: its vectors are zero and the point moves with the knot's velocity.
struct DeskewSegment
{
  DeskewSegment() = default;
  DeskewSegment(const Eigen::Matrix3d & rotation,
                const Eigen::Vector3d & rate,
                const Eigen::Vector3d & force,
                const Eigen::Vector3d & gravity)
      : rate_sq(rate.squaredNorm())
  {
    const Eigen::Vector3d rate_force = rate.cross(force);
    half_acceleration = 0.5 * (rotation * force + gravity);
    jerk = rotation * rate_force;
    snap = rotation * rate.cross(rate_force);
  }

  /// The displacement from the start knot's position at s, its velocity v0.
  Eigen::Vector3d displacement(double s, const Eigen::Vector3d & v0) const
  {
    const std::array<double, 2> c = turnSecondCoefficients(rate_sq * s * s);
    const double s_sq = s * s;
    return s * v0 + s_sq * (half_acceleration + s * (c[0] * jerk + s * c[1] * snap));
  }

  double rate_sq = 0.0;
  Eigen::Vector3d half_acceleration = Eigen::Vector3d::Zero();
  Eigen::Vector3d jerk = Eigen::Vector3d::Zero();
  Eigen::Vector3d snap = Eigen::Vector3d::Zero();
};

/// What the trapezoid leaves of an input that changed by `change` across a step of length h, the samples' white
/// noise of density `psd` taken off: h^2/12 max(0, 1 - 2 psd_along / (h |change|^2)) change change^T.
inline Eigen::Matrix3d quadratureRemainder3d(double h, const Eigen::Vector3d & change, const Eigen::Vector3d & psd)
{
  const double change_sq = change.squaredNorm();
  if (!(change_sq > 0.0)) {
    return Eigen::Matrix3d::Zero();
  }
  const double psd_along = change.dot(psd.cwiseProduct(change)) / change_sq;
  const double unexplained = std::max(0.0, 1.0 - 2.0 * psd_along / (h * change_sq));
  return (h * h / 12.0 * unexplained) * change * change.transpose();
}

}  // namespace fast_lio
