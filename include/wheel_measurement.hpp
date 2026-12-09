// wheel_measurement.hpp — the legs' forward speed as an iEKF measurement.
//
// The wheelspeed bridge publishes two messages per sample with the same header
// stamp: the gated speed on /wheel_odom/twist, NaN where it cannot measure, and the
// speed with its variances on /wheel_odom/twist_cov (cov[0] the forward variance,
// cov[7] the lateral one, 1e6 for an axis it does not observe). Which arrives first is
// not defined. A sample enters the update only when both halves met: the gated speed
// is finite and its variances were attached by the exact stamp.
//
// Per scan, every such sample in [t_end - window, t_end] is used: a line weighted by
// 1/sigma^2 is evaluated at the scan end, which removes the lag of taking the newest
// sample (up to one bridge period) without the half-window lag of a mean. The fit's
// scatter is for logging only. Endpoint coefficients propagate a worst-correlation
// variance bound, with the effective per-frame noise budget added once. The speed
// error is correlated over seconds, so averaging does not shrink that budget.
//
// On a slope a fraction of the stride slips. With phi the window mean of the raw
// forward specific force in g, minus the platform's level intercept phi0, the speed is
// corrected as v / (1 + k phi); k = 0 returns v itself, bit for bit, and then needs no
// phi at all.
//
// The legs measure their reference point O, the state is the IMU point I, and
// v_O = v_I - omega x r with r = p_I - p_O in the IMU frame (the inverse of
// legEdgeVelocity in gravity_align_kinematics.hpp). The term enters h and, through
// omega = omega_m - b_g, the gyro-bias columns of H.
//
// Pure C++ + Eigen. No ROS. Not synchronized: the owner guards a ring shared between
// the callback and the update.

#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>  // cross()

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "frontend_gravity.hpp"

namespace fast_lio
{

/// (m/s)^2; the bridge's "this axis is not observed" variance (fslam
/// joints_to_wheelspeed kUnobservedVariance). A contract marker, not a threshold.
constexpr double kBridgeUnobservedVariance = 1e6;
/// Fixed g units of the calibrated longitudinal slip feature.
constexpr double kSlipGravity = G_m_s2;

/// Error-state layout of state_ikfom (use-ikfom.hpp) that the Jacobian is written for.
constexpr int kWheelStateDim = 23;
constexpr int kWheelRotIndex = 3;
constexpr int kWheelVelIndex = 12;
constexpr int kWheelGyroBiasIndex = 15;

enum class WheelAngularStatus
{
  kValid,
  kNoImu,
  kEndpointUnavailable,
  kInvalidTime,
  kInvalidRate,
  kInvalidCovariance,
  kNonFiniteEndpoint
};

inline const char * wheelAngularStatusName(WheelAngularStatus status)
{
  switch (status) {
    case WheelAngularStatus::kValid:
      return "valid";
    case WheelAngularStatus::kNoImu:
      return "no_imu";
    case WheelAngularStatus::kEndpointUnavailable:
      return "endpoint_unavailable";
    case WheelAngularStatus::kInvalidTime:
      return "invalid_imu_time";
    case WheelAngularStatus::kInvalidRate:
      return "invalid_gyro";
    case WheelAngularStatus::kInvalidCovariance:
      return "invalid_gyro_covariance";
    case WheelAngularStatus::kNonFiniteEndpoint:
      return "nonfinite_angular_endpoint";
  }
  return "invalid";
}

struct WheelAngularSample
{
  double t = 0.0;                                 ///< seconds
  Eigen::Vector3d raw = Eigen::Vector3d::Zero();  ///< rad/s, bias included
  std::int64_t stamp_ns = 0;                      ///< the header stamp t was read from
};

// The white PSD is in physical units per Hz. The acquisition aperture is
// fixed even if the transport drops messages. raw_per_si converts the result
// to the units of the original message before any axis projection.
inline Eigen::Vector3d nominalImuSampleVariance(const Eigen::Vector3d & psd, double raw_per_si = 1.0)
{
  constexpr double nominal_period = 0.005;
  return (raw_per_si * raw_per_si / nominal_period) * psd;
}

template<class Array>
Eigen::Matrix3d imuSampleCovariance(const Array & entries,
                                    Eigen::Matrix3d fallback,
                                    const Eigen::Vector3d & measured_init_var = Eigen::Vector3d::Zero())
{
  fallback.diagonal() = fallback.diagonal().cwiseMax(measured_init_var);
  // ROS uses a negative first entry or a zero matrix for an unknown covariance.
  const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> c(entries.data());
  if (c(0, 0) < 0 || !c.allFinite() || c.isZero(0.0) || !c.isApprox(c.transpose()))
    return fallback;
  const Eigen::Matrix3d symmetric = 0.5 * (c + c.transpose());
  const Eigen::LDLT<Eigen::Matrix3d> ldlt(symmetric);
  return ldlt.info() == Eigen::Success && ldlt.isPositive() ? symmetric : fallback;
}

template<class Imu>
auto angularSampleCovariance(const Imu & imu, const Eigen::Matrix3d & fallback, int)
  -> decltype((void)imu.angular_velocity_covariance, Eigen::Matrix3d())
{
  return imuSampleCovariance(imu.angular_velocity_covariance, fallback);
}
template<class Imu>
Eigen::Matrix3d angularSampleCovariance(const Imu &, const Eigen::Matrix3d & fallback, long)
{
  return fallback;
}

struct WheelAngularEndpoint
{
  WheelAngularStatus status = WheelAngularStatus::kNoImu;
  Eigen::Vector3d raw = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Constant(std::numeric_limits<double>::quiet_NaN());
  Eigen::Matrix3d tail_covariance = Eigen::Matrix3d::Zero();
  double t0 = std::numeric_limits<double>::quiet_NaN();
  double t1 = std::numeric_limits<double>::quiet_NaN();
  Eigen::Vector2d weights = Eigen::Vector2d::Constant(std::numeric_limits<double>::quiet_NaN());
  std::int64_t first_stamp_ns = 0;  ///< the samples at t0 and t1
  std::int64_t last_stamp_ns = 0;
};

/// Endpoint of a locally affine raw rate, using only this scan's samples. gyro_variance is one raw sample's
/// variance in (rad/s)^2 (ImuProcess::gyroSampleVariance), shared by the independent samples. Equal timestamps use
/// the last raw sample.
template<class Samples>
WheelAngularEndpoint angularRateAtEndOf(const Samples & samples, double t_end, const Eigen::Vector3d & gyro_variance)
{
  WheelAngularEndpoint out;
  if (samples.empty()) {
    return out;
  }
  out.status = WheelAngularStatus::kInvalidTime;
  if (!std::isfinite(t_end)) {
    return out;
  }
  for (std::size_t i = 0; i < samples.size(); ++i) {
    if (!std::isfinite(samples[i].t) || (i > 0 && samples[i].t < samples[i - 1].t)) {
      return out;
    }
    if (!samples[i].raw.allFinite()) {
      out.status = WheelAngularStatus::kInvalidRate;
      return out;
    }
  }
  if (!gyro_variance.allFinite() || (gyro_variance.array() < 0.0).any()) {
    out.status = WheelAngularStatus::kInvalidCovariance;
    return out;
  }
  std::size_t tail = samples.size();
  for (std::size_t i = 0; i < samples.size(); ++i) {
    if (samples[i].t <= t_end) {
      tail = i;
    }
  }
  out.status = WheelAngularStatus::kEndpointUnavailable;
  if (tail == samples.size()) {
    return out;  // no sample on the earlier side, so no backward extrapolation
  }
  if (samples[tail].t == t_end) {
    out.raw = samples[tail].raw;
    out.t0 = out.t1 = t_end;
    out.first_stamp_ns = out.last_stamp_ns = samples[tail].stamp_ns;
    out.weights = Eigen::Vector2d(0.0, 1.0);
    out.covariance = gyro_variance.asDiagonal();
    out.tail_covariance.setZero();
  } else {
    std::size_t first = tail;
    std::size_t second = tail + 1;
    if (second == samples.size()) {
      while (first > 0 && samples[first - 1].t == samples[tail].t) {
        --first;
      }
      if (first == 0) {
        return out;
      }
      --first;
      second = tail;
    }
    out.t0 = samples[first].t;
    out.t1 = samples[second].t;
    out.first_stamp_ns = samples[first].stamp_ns;
    out.last_stamp_ns = samples[second].stamp_ns;
    const double span = out.t1 - out.t0;
    if (!std::isfinite(span) || !(span > 0.0)) {
      out.status = WheelAngularStatus::kNonFiniteEndpoint;
      return out;
    }
    const double beta = (t_end - out.t0) / span;
    out.weights = Eigen::Vector2d(1.0 - beta, beta);
    out.raw = out.weights(0) * samples[first].raw + out.weights(1) * samples[second].raw;
    out.covariance = (out.weights.squaredNorm() * gyro_variance).asDiagonal();
    const std::int64_t end_ns = static_cast<std::int64_t>(std::llround(t_end * 1e9));
    const bool has_stamps = out.first_stamp_ns != 0 || out.last_stamp_ns != 0;
    const bool first_after = has_stamps ? (out.first_stamp_ns > end_ns) : (out.t0 > t_end);
    const bool last_after =
      has_stamps ? (out.last_stamp_ns > end_ns && out.last_stamp_ns != out.first_stamp_ns) : (out.t1 > t_end);
    const double tail_w2 =
      (first_after ? out.weights(0) * out.weights(0) : 0.0) + (last_after ? out.weights(1) * out.weights(1) : 0.0);
    out.tail_covariance = (tail_w2 * gyro_variance).asDiagonal();
  }
  if (!out.raw.allFinite() || !out.weights.allFinite() || !out.covariance.allFinite()) {
    out.status = WheelAngularStatus::kNonFiniteEndpoint;
    return out;
  }
  out.status = WheelAngularStatus::kValid;
  return out;
}

inline WheelAngularEndpoint
angularRateAtEnd(const std::vector<WheelAngularSample> & samples, double t_end, const Eigen::Vector3d & gyro_variance)
{
  return angularRateAtEndOf(samples, t_end, gyro_variance);
}

/// Pure structural conversion of the current MeasureGroup's IMU messages, without a ROS dependency.
/// The node and its timestamped-input contract test use this same conversion. With after_stamp_ns, an endpoint
/// that would read a sample stamped at or before it is unavailable: a sample another measurement already used.
template<typename ImuSamples>
WheelAngularEndpoint angularEndpointFromImu(const ImuSamples & imu_samples,
                                            double t_end,
                                            const Eigen::Vector3d & gyro_variance,
                                            std::optional<std::int64_t> after_stamp_ns = std::nullopt)
{
  struct View
  {
    const ImuSamples & input;
    bool empty() const { return input.empty(); }
    std::size_t size() const { return input.size(); }
    WheelAngularSample operator[](std::size_t i) const
    {
      const auto & imu = input[i];
      const auto & stamp = imu->header.stamp;
      const auto & rate = imu->angular_velocity;
      const std::int64_t ns = static_cast<std::int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;
      return {static_cast<double>(ns) / 1e9, Eigen::Vector3d(rate.x, rate.y, rate.z), ns};
    }
  } samples{imu_samples};
  WheelAngularEndpoint out = angularRateAtEndOf(samples, t_end, gyro_variance);
  if (out.status == WheelAngularStatus::kValid) {
    Eigen::Matrix3d first, last;
    const Eigen::Matrix3d fallback = gyro_variance.asDiagonal();
    first = last = fallback;
    for (std::size_t i = 0; i < samples.size(); ++i) {
      const auto ns = samples[i].stamp_ns;
      if (ns == out.first_stamp_ns)
        first = angularSampleCovariance(*imu_samples[i], fallback, 0);
      if (ns == out.last_stamp_ns)
        last = angularSampleCovariance(*imu_samples[i], fallback, 0);
    }
    out.covariance = out.weights(0) * out.weights(0) * first + out.weights(1) * out.weights(1) * last;
    const std::int64_t end_ns = static_cast<std::int64_t>(std::llround(t_end * 1e9));
    out.tail_covariance.setZero();
    if (out.first_stamp_ns > end_ns)
      out.tail_covariance += out.weights(0) * out.weights(0) * first;
    if (out.last_stamp_ns > end_ns && out.last_stamp_ns != out.first_stamp_ns)
      out.tail_covariance += out.weights(1) * out.weights(1) * last;
  }
  if (out.status == WheelAngularStatus::kValid && after_stamp_ns && !(out.first_stamp_ns > *after_stamp_ns)) {
    out.status = WheelAngularStatus::kEndpointUnavailable;
  }
  return out;
}

/// One bridge sample as the ring holds it. Either half may still be missing.
struct WheelSample
{
  std::int64_t stamp_ns = 0;  ///< header stamp, the pairing key
  double t = 0.0;             ///< s, the stamp as rclcpp::Time::seconds() reads it
  double v = 0.0;             ///< m/s, gated forward speed (linear.x)
  bool has_sample = false;    ///< the gated speed arrived
  bool valid = false;         ///< ... and is a measurement: finite and gated valid
  bool has_sigma = false;     ///< the variances arrived
  double var_vx = 0.0;        ///< (m/s)^2, twist_cov cov[0]
  double var_lat = 0.0;       ///< (m/s)^2, twist_cov cov[7]
};

/// A scan's speed: the weighted line through the window's paired samples at t_end.
struct WheelFit
{
  double v = 0.0;                   ///< m/s at t_end
  int samples = 0;                  ///< paired samples used
  double residual_rms = 0.0;        ///< m/s about the line (0 for a single sample); logging only
  double sample_max_vx = 0.0;       ///< (m/s)^2, largest forward input variance
  double sample_max_lat = 0.0;      ///< (m/s)^2, largest lateral input variance
  double endpoint_bound_vx = 0.0;   ///< (m/s)^2, max(sample_max_vx, U_x)
  double endpoint_bound_lat = 0.0;  ///< (m/s)^2, max(sample_max_lat, U_y), when observed
  bool lateral_observed = false;    ///< all input lateral variances are below the bridge marker
  int fit_order = 0;                ///< 0 = identifiable constant at t_end, 1 = affine endpoint
  double c_l1 = 0.0;                ///< sum |c_i| of the forward fit, dimensionless
  double c_l2_sq = 0.0;             ///< sum c_i^2 of the forward fit, dimensionless
  std::int64_t first_stamp_ns = 0;  ///< the oldest and newest sample the fit used
  std::int64_t last_stamp_ns = 0;
};

enum class WheelFitStatus
{
  kValid,
  kNoSample,
  kUnidentifiableEndpoint,
  kInvalid
};

namespace wheel_detail
{
struct EndpointFit
{
  double value = 0.0;
  double residual_rms = 0.0;
  double bound = 0.0;
  double c_l1 = 0.0;
  double c_l2_sq = 0.0;
  int order = 0;
};

// The caller supplies paired samples in time order, with positive finite variances.
// min(variance)/variance is (1/variance)/max(1/variance) without overflowing the reciprocal.
inline std::optional<EndpointFit>
fitEndpoint(const std::vector<const WheelSample *> & samples, double t_end, bool lateral)
{
  const auto variance = [lateral](const WheelSample & sample) {
    return lateral ? sample.var_lat : sample.var_vx;
  };
  const WheelSample & reference = *samples.back();
  double min_variance = variance(reference);
  double max_variance = min_variance;
  for (const auto * sample : samples) {
    min_variance = std::min(min_variance, variance(*sample));
    max_variance = std::max(max_variance, variance(*sample));
  }
  double sw = 0.0;
  double swt = 0.0;
  double swv = 0.0;
  for (const auto * sample : samples) {
    const double w = min_variance / variance(*sample);
    sw += w;
    swt += w * (sample->t - reference.t);
    swv += w * (lateral ? 0.0 : sample->v - reference.v);
  }
  const double mean_t = swt / sw;
  const double mean_v = swv / sw;
  double spread = 0.0;
  double cross = 0.0;
  for (const auto * sample : samples) {
    const double w = min_variance / variance(*sample);
    const double dt = (sample->t - reference.t) - mean_t;
    spread += w * dt * dt;
    cross += w * dt * ((lateral ? 0.0 : sample->v - reference.v) - mean_v);
  }
  if (spread == 0.0 && (samples.front()->t != reference.t || t_end != reference.t)) {
    return std::nullopt;  // distinguish numerical loss of time spread from an identified constant
  }
  const double slope = spread > 0.0 ? cross / spread : 0.0;
  const double endpoint_dt = (t_end - reference.t) - mean_t;
  EndpointFit out;
  out.order = spread > 0.0 ? 1 : 0;
  out.value = (lateral ? 0.0 : reference.v) + mean_v + slope * endpoint_dt;
  double std_bound = 0.0;
  double squares = 0.0;
  for (const auto * sample : samples) {
    const double w = min_variance / variance(*sample);
    const double dt = (sample->t - reference.t) - mean_t;
    const double coefficient = w / sw + (spread > 0.0 ? endpoint_dt * w * dt / spread : 0.0);
    out.c_l1 += std::abs(coefficient);
    out.c_l2_sq += coefficient * coefficient;
    std_bound += std::abs(coefficient) * std::sqrt(variance(*sample));
    const double residual = (lateral ? 0.0 : sample->v - reference.v) - (mean_v + slope * dt);
    squares += residual * residual;
  }
  out.bound = spread > 0.0 ? std::max(max_variance, std_bound * std_bound) : max_variance;
  out.residual_rms = std::sqrt(squares / samples.size());
  if (!std::isfinite(sw) || !std::isfinite(spread) || !std::isfinite(cross) || !std::isfinite(out.value) ||
      !std::isfinite(out.bound) || !std::isfinite(out.residual_rms) || !std::isfinite(out.c_l1) ||
      !std::isfinite(out.c_l2_sq)) {
    return std::nullopt;
  }
  return out;
}
}  // namespace wheel_detail

/// Bridge samples by exact stamp, oldest first. Capacity is the window times the
/// sample rate; whatever is pushed out unpaired is counted and gone.
class WheelSampleRing
{
public:
  explicit WheelSampleRing(std::size_t capacity) : capacity_(capacity)
  {
    if (capacity == 0) {
      throw std::invalid_argument("WheelSampleRing capacity must be positive");
    }
    entries_.reserve(capacity + 1);
  }

  /// The gated half. `valid` is the caller's gate; a non-finite speed is never valid.
  /// A second gated sample for a stamp is refused and counted.
  bool pushSample(std::int64_t stamp_ns, double v, bool valid)
  {
    WheelSample & entry = entryFor(stamp_ns);
    if (entry.has_sample) {
      ++rejected_;
      return false;
    }
    entry.has_sample = true;
    entry.v = v;
    entry.valid = valid && std::isfinite(v);
    trim();
    return true;
  }

  /// The variance half: cov[0] and cov[7] of the same stamp. A forward variance that is
  /// not finite and positive, a lateral one that is not, or a second variance message
  /// for a stamp is refused and counted.
  bool attachSigma(std::int64_t stamp_ns, double var_vx, double var_lat)
  {
    if (!std::isfinite(var_vx) || !(var_vx > 0.0) || !std::isfinite(var_lat) || !(var_lat > 0.0)) {
      ++rejected_;
      return false;
    }
    WheelSample & entry = entryFor(stamp_ns);
    if (entry.has_sigma) {
      ++rejected_;
      return false;
    }
    entry.has_sigma = true;
    entry.var_vx = var_vx;
    entry.var_lat = var_lat;
    trim();
    return true;
  }

  /// The speed at t_end from the paired, valid samples in [t_end - window_s, t_end]:
  /// a 1/var_vx-weighted line. One distinct time identifies only that time's endpoint.
  /// status distinguishes an empty window, an unidentifiable endpoint and invalid arithmetic.
  /// With after_stamp_ns only samples stamped after it count: those at or before it another measurement used.
  std::optional<WheelFit> fitAt(double t_end,
                                double window_s,
                                WheelFitStatus * status = nullptr,
                                std::optional<std::int64_t> after_stamp_ns = std::nullopt) const
  {
    const auto set_status = [status](WheelFitStatus value) {
      if (status != nullptr) {
        *status = value;
      }
    };
    set_status(WheelFitStatus::kInvalid);
    if (!std::isfinite(t_end) || !std::isfinite(window_s) || window_s < 0.0) {
      return std::nullopt;
    }
    const double t_begin = t_end - window_s;
    std::vector<const WheelSample *> samples;
    WheelFit fit;
    fit.lateral_observed = true;
    for (const WheelSample & e : entries_) {
      if (usable(e, t_begin, t_end) && (!after_stamp_ns || e.stamp_ns > *after_stamp_ns)) {
        samples.push_back(&e);
        fit.sample_max_vx = std::max(fit.sample_max_vx, e.var_vx);
        fit.sample_max_lat = std::max(fit.sample_max_lat, e.var_lat);
        fit.lateral_observed = fit.lateral_observed && e.var_lat < kBridgeUnobservedVariance;
      }
    }
    if (samples.empty()) {
      set_status(WheelFitStatus::kNoSample);
      return std::nullopt;
    }
    if (samples.front()->t == samples.back()->t && samples.back()->t != t_end) {
      set_status(WheelFitStatus::kUnidentifiableEndpoint);
      return std::nullopt;
    }
    const auto forward = wheel_detail::fitEndpoint(samples, t_end, false);
    if (!forward) {
      return std::nullopt;
    }
    fit.samples = static_cast<int>(samples.size());
    fit.first_stamp_ns = samples.front()->stamp_ns;
    fit.last_stamp_ns = samples.back()->stamp_ns;
    fit.v = forward->value;
    fit.residual_rms = forward->residual_rms;
    fit.endpoint_bound_vx = forward->bound;
    fit.fit_order = forward->order;
    fit.c_l1 = forward->c_l1;
    fit.c_l2_sq = forward->c_l2_sq;
    if (fit.lateral_observed) {
      const auto lateral = wheel_detail::fitEndpoint(samples, t_end, true);
      if (!lateral) {
        return std::nullopt;
      }
      fit.endpoint_bound_lat = lateral->bound;
    }
    set_status(WheelFitStatus::kValid);
    return fit;
  }

  /// Valid gated samples in [t_end - window_s, t_end] that have no variances yet: they
  /// do not enter this scan's update.
  int unpairedIn(double t_end, double window_s) const
  {
    int count = 0;
    const double t_begin = t_end - window_s;
    for (const WheelSample & e : entries_) {
      if (e.has_sample && e.valid && !e.has_sigma && e.t >= t_begin && e.t <= t_end) {
        ++count;
      }
    }
    return count;
  }

  std::size_t size() const { return entries_.size(); }
  std::size_t capacity() const { return capacity_; }
  const std::vector<WheelSample> & entries() const { return entries_; }
  /// Gated samples pushed out without their variances.
  std::uint64_t unmatchedSamples() const { return unmatched_samples_; }
  /// Variances pushed out without their gated sample.
  std::uint64_t unmatchedSigmas() const { return unmatched_sigmas_; }
  /// Inputs refused at entry: duplicate halves, unusable variances.
  std::uint64_t rejected() const { return rejected_; }

private:
  static bool usable(const WheelSample & e, double t_begin, double t_end)
  {
    // Written so that a NaN time fails the window test.
    return e.has_sample && e.valid && e.has_sigma && e.t >= t_begin && e.t <= t_end;
  }

  WheelSample & entryFor(std::int64_t stamp_ns)
  {
    // Arrivals are nearly in stamp order: search from the newest end.
    auto it = entries_.end();
    while (it != entries_.begin() && std::prev(it)->stamp_ns > stamp_ns) {
      --it;
    }
    if (it != entries_.begin() && std::prev(it)->stamp_ns == stamp_ns) {
      return *std::prev(it);
    }
    WheelSample fresh;
    fresh.stamp_ns = stamp_ns;
    // rclcpp::Time::seconds(): the nanosecond count divided as a double.
    fresh.t = static_cast<double>(stamp_ns) / 1e9;
    return *entries_.insert(it, fresh);
  }

  void trim()
  {
    while (entries_.size() > capacity_) {
      const WheelSample & oldest = entries_.front();
      if (oldest.has_sample && !oldest.has_sigma) {
        ++unmatched_samples_;
      } else if (oldest.has_sigma && !oldest.has_sample) {
        ++unmatched_sigmas_;
      }
      entries_.erase(entries_.begin());
    }
  }

  std::size_t capacity_;
  std::vector<WheelSample> entries_;
  std::uint64_t unmatched_samples_ = 0;
  std::uint64_t unmatched_sigmas_ = 0;
  std::uint64_t rejected_ = 0;
};

/// The forward component, in the wheel (robot) frame, of an IMU-frame vector:
/// (R_robot_to_imu^T a)_x, the rotation the wheel update uses.
inline double wheelForward(const Eigen::Matrix3d & R_robot_to_imu, const Eigen::Vector3d & imu_vector)
{
  return R_robot_to_imu.col(0).dot(imu_vector);
}

/// phi = mean over t in [t_m - window_s, t_m] of a_x(t) / g - phi0, with a_x the raw
/// (bias not removed) forward specific force in the wheel frame: `samples` is a range of
/// (t [s], a_x [m/s^2]) pairs, equally weighted. nullopt when the window holds no
/// sample, when a sample in it is not finite, or for non-finite arguments.
/// With after_t only samples after it count (another measurement used those at or before it).
template<typename Samples>
std::optional<double>
slipPhi(const Samples & samples, double t_m, double window_s, double phi0, std::optional<double> after_t = std::nullopt)
{
  if (!std::isfinite(t_m) || !std::isfinite(window_s) || window_s < 0.0 || !std::isfinite(phi0)) {
    return std::nullopt;
  }
  const double t_begin = t_m - window_s;
  double sum = 0.0;
  int count = 0;
  for (const auto & sample : samples) {
    if (!(sample.first >= t_begin && sample.first <= t_m) || (after_t && !(sample.first > *after_t))) {
      continue;
    }
    if (!std::isfinite(sample.second)) {
      return std::nullopt;
    }
    sum += sample.second;
    ++count;
  }
  if (count == 0) {
    return std::nullopt;
  }
  return sum / count / kSlipGravity - phi0;
}

/// v / (1 + k phi). k == 0 returns v itself and needs no phi; otherwise nullopt when phi
/// is missing or 1 + k phi is not a finite positive number.
inline std::optional<double> slipCorrect(double v, std::optional<double> phi, double k)
{
  if (k == 0.0) {
    return v;
  }
  if (!phi) {
    return std::nullopt;
  }
  const double denominator = 1.0 + k * *phi;
  if (!std::isfinite(denominator) || !(denominator > 0.0)) {
    return std::nullopt;
  }
  return v / denominator;
}

/// Dimensionless kinetic motion excitation fraction s = v_kin^2 / (v_kin^2 + thresh^2) in [0, 1].
/// Returns 1.0 identically when motion_speed_thresh <= 0 so threshold-free callers stay unchanged.
inline double motionExcitationFraction(
  double v_fwd, double osc_vel_trace, double omega_norm, double lever_norm, double motion_speed_thresh)
{
  if (!std::isfinite(motion_speed_thresh) || !(motion_speed_thresh > 0.0)) {
    return 1.0;
  }
  const double osc = std::isfinite(osc_vel_trace) ? std::max(0.0, osc_vel_trace) : 0.0;
  const double lever_vel = omega_norm * lever_norm;
  const double v_kin_sq = v_fwd * v_fwd + osc + lever_vel * lever_vel;
  const double thresh_sq = motion_speed_thresh * motion_speed_thresh;
  return v_kin_sq / (v_kin_sq + thresh_sq);
}

/// The measurement model's parameters.
struct WheelModelParams
{
  double speed_scale = 1.0;                                ///< wheel_speed_scale, applied before the slip correction
  double slip_k = 0.0;                                     ///< slip coefficient k; 0 = no correction
  double slip_phi0 = 0.0;                                  ///< the platform's level intercept of phi
  double slip_window_s = 1.0;                              ///< s, window of the phi mean
  double sigma_vx_floor = 0.075;                           ///< m/s, per-frame sigma of the 5 s averaging horizon
  double sigma_vz = 0.10;                                  ///< m/s, vertical non-holonomic pseudo-measurement
  double sigma_lever = 0.0;                                ///< m, geometric uncertainty of the lever arm
  double sigma_mount = 0.0;                                ///< rad, per-axis uncertainty of robot_to_imu
  Eigen::Vector3d forward_imu = Eigen::Vector3d::UnitX();  // forward axis for the slip bias Jacobian
  double forward_bias_psd = 0.0;                           // (m/s^2)^2/s
  double edge_sigma = 0.0;                                 ///< m/s, independent part of the leg velocity
  double sigma_vy = 0.0;
  /// true when sample_max_vx and endpoint_bound_vx carry raw bridge speed variances (scaled by forward_gain^2);
  /// false when parameter sigmas were attached directly in output units without a variance topic.
  bool variances_from_topic = true;
  /// m, IMU frame: the IMU point minus the legs' reference point (as
  /// gravity_align_leg_lever_arm).
  Eigen::Vector3d lever_arm = Eigen::Vector3d::Zero();
  double motion_speed_thresh = 0.0;  ///< m/s, smooth standstill excitation threshold (0 = disabled, s = 1)
  double sigma_still = 0.0;          ///< m/s, standstill baseline per-axis velocity sigma
  double osc_vel_trace = 0.0;        ///< (m/s)^2, scan intra-frame oscillatory velocity covariance trace
};

/// Diagonal measurement variances. The lateral row exists only where the bridge
/// observes the lateral axis.
struct WheelNoise
{
  double var_vx = 0.0;
  double var_vy = 0.0;
  double var_vz = 0.0;
  bool lateral = false;
  double fit_vx = 0.0;  ///< (m/s)^2, Rfit_x before the lever and gyro terms
  double fit_vy = 0.0;  ///< (m/s)^2, Rfit_y when observed
  double fit_vz = 0.0;  ///< (m/s)^2, Rfit_z before the lever and gyro terms
  double lever_variance = 0.0;
  double excitation = 1.0;                              ///< dimensionless kinetic excitation s in [0, 1]
  Eigen::Matrix3d gyro = Eigen::Matrix3d::Zero();       ///< A_r C_omega A_r^T, (m/s)^2
  Eigen::Matrix3d tail_gyro = Eigen::Matrix3d::Zero();  ///< post-T_k boundary share of A_r C_omega A_r^T, (m/s)^2
  Eigen::Matrix3d R = Eigen::Matrix3d::Zero();          ///< native covariance in the robot frame, (m/s)^2
};

/// Add the effective common noise budget once, then the lever's geometric uncertainty.
/// Lateral validity comes from the input marker, independently of the propagated bound.
inline WheelNoise composeR(const WheelFit & fit,
                           double omega_norm,
                           const WheelModelParams & params,
                           std::optional<double> forward_gain = std::nullopt)
{
  const double lever = omega_norm * params.sigma_lever;
  const double gain = forward_gain.value_or(params.speed_scale);
  const double gain_sq = params.variances_from_topic ? (gain * gain) : 1.0;
  const double scaled_sample_max_vx = gain_sq * fit.sample_max_vx;
  const double scaled_excess_vx = gain_sq * std::max(fit.endpoint_bound_vx - fit.sample_max_vx, 0.0);
  const double s = motionExcitationFraction(
    gain * fit.v, params.osc_vel_trace, omega_norm, params.lever_arm.norm(), params.motion_speed_thresh);
  const bool excite_blend = std::isfinite(params.motion_speed_thresh) && (params.motion_speed_thresh > 0.0);
  const double still_sigma = std::max(0.0, params.sigma_still);
  const double still_var = still_sigma * still_sigma;
  const auto blend = [excite_blend, s, still_var](double walk_var) {
    return excite_blend ? (still_var + s * std::max(0.0, walk_var - still_var)) : walk_var;
  };
  WheelNoise noise;
  noise.lever_variance = lever * lever;
  noise.excitation = s;
  const double walk_vx_base = std::max(scaled_sample_max_vx, params.sigma_vx_floor * params.sigma_vx_floor);
  noise.fit_vx = blend(walk_vx_base) + scaled_excess_vx;
  noise.fit_vy = blend(fit.endpoint_bound_lat);
  noise.fit_vz = blend(params.sigma_vz * params.sigma_vz);
  noise.var_vx = noise.fit_vx + lever * lever;
  noise.lateral = fit.lateral_observed;
  noise.var_vy = noise.lateral ? noise.fit_vy + lever * lever : 0.0;
  noise.var_vz = noise.fit_vz + lever * lever;
  noise.R.diagonal() << noise.var_vx, noise.var_vy, noise.var_vz;
  return noise;
}

/// z, h(x), H and R of one wheel update, in the robot frame, rows (vx, vy, vz).
struct WheelMeasurement
{
  // Robot-frame response to the very same unit (dr,dtheta,xi) used by a
  // SpecificForceEdge. Positive columns add to the measured IMU velocity.
  Eigen::Matrix<double, 3, 9> structure = Eigen::Matrix<double, 3, 9>::Zero();
  Eigen::Vector3d z = Eigen::Vector3d::Zero();  ///< (corrected forward speed, 0, 0)
  Eigen::Vector3d h = Eigen::Vector3d::Zero();  ///< predicted velocity of the legs' reference point
  Eigen::Matrix<double, 3, kWheelStateDim> H = Eigen::Matrix<double, 3, kWheelStateDim>::Zero();
  WheelNoise noise;

  /// Select native rows before any factorization. Inactive y never conditions x/z.
  void nativeRows(Eigen::Matrix<double, Eigen::Dynamic, kWheelStateDim> & jacobian,
                  Eigen::VectorXd & residual,
                  Eigen::MatrixXd & covariance) const
  {
    const int rows = noise.lateral ? 3 : 2;
    const int axes[] = {0, noise.lateral ? 1 : 2, 2};
    jacobian.resize(rows, kWheelStateDim);
    residual.resize(rows);
    covariance.resize(rows, rows);
    for (int i = 0; i < rows; ++i) {
      jacobian.row(i) = H.row(axes[i]);
      residual(i) = z(axes[i]) - h(axes[i]);
      for (int j = 0; j < rows; ++j) {
        covariance(i, j) = noise.R(axes[i], axes[j]);
      }
    }
  }

  /// update_simple receives L^-1 H and L^-1(z-h), with unit R_diag. Residuals are dimensionless.
  /// A singular or non-finite active R is refused, with no jitter or additional floor.
  bool pack(Eigen::Matrix<double, Eigen::Dynamic, kWheelStateDim> & jacobian,
            Eigen::VectorXd & residual,
            Eigen::VectorXd & variances) const
  {
    Eigen::MatrixXd covariance;
    nativeRows(jacobian, residual, covariance);
    if (!covariance.allFinite()) {
      return false;
    }
    const Eigen::LLT<Eigen::MatrixXd> llt(covariance);
    if (llt.info() != Eigen::Success) {
      return false;
    }
    jacobian = llt.matrixL().solve(jacobian).eval();
    residual = llt.matrixL().solve(residual).eval();
    variances = Eigen::VectorXd::Ones(residual.size());
    return jacobian.allFinite() && residual.allFinite();
  }

  /// Native active-row NIS at the wheel update's prior, diagnostic only.
  std::optional<double> nis(const Eigen::Matrix<double, kWheelStateDim, kWheelStateDim> & prior) const
  {
    Eigen::Matrix<double, Eigen::Dynamic, kWheelStateDim> jacobian;
    Eigen::VectorXd residual;
    Eigen::MatrixXd covariance;
    nativeRows(jacobian, residual, covariance);
    const Eigen::MatrixXd innovation = jacobian * prior * jacobian.transpose() + covariance;
    if (!innovation.allFinite() || !residual.allFinite()) {
      return std::nullopt;
    }
    const Eigen::LLT<Eigen::MatrixXd> llt(innovation);
    if (llt.info() != Eigen::Success) {
      return std::nullopt;
    }
    const double value = residual.dot(llt.solve(residual));
    return std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
  }
};

struct WheelSplitRows
{
  int rows = 0;
  Eigen::Matrix<double, 3, kWheelStateDim> h = Eigen::Matrix<double, 3, kWheelStateDim>::Zero();
  Eigen::Vector3d residual = Eigen::Vector3d::Zero();
  Eigen::Matrix3d own = Eigen::Matrix3d::Zero(), shared = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d tail_shared = Eigen::Matrix3d::Zero();
  Eigen::Matrix<double, 3, 9> persistent = Eigen::Matrix<double, 3, 9>::Zero();
};

// The forward equation in raw speed units: z_raw - d h_x, d = 1+k phi.
// At a fixed linearization point its slip derivative is k h_x. This tangent
// model uses the finite positive nominal d accepted by wheelMeasurement().
// Conditional on that linearization, the raw slip regressor is affine; gyro
// and accelerometer white noise are independent physical inputs. Select the
// actually observed axes on both covariance factors.
inline WheelSplitRows wheelSplitRows(
  const WheelMeasurement & m, const WheelFit & fit, const WheelModelParams & params, double phi, double phi_variance)
{
  WheelSplitRows out;
  const double d = 1.0 + params.slip_k * phi;
  const Eigen::Vector3d scale(d, 1.0, 1.0);
  const double fit_scale = params.variances_from_topic ? params.speed_scale : d;
  const bool excite_blend = std::isfinite(params.motion_speed_thresh) && (params.motion_speed_thresh > 0.0);
  const double still_sigma = std::max(0.0, params.sigma_still);
  const double still_var = still_sigma * still_sigma;
  const double s = m.noise.excitation;
  const double walk_raw_base =
    std::max(fit_scale * fit_scale * fit.sample_max_vx, d * d * params.sigma_vx_floor * params.sigma_vx_floor);
  const double raw_still = d * d * still_var;
  const double raw_base = excite_blend ? (raw_still + s * std::max(0.0, walk_raw_base - raw_still)) : walk_raw_base;
  const double raw_var = raw_base + fit_scale * fit_scale * std::max(0.0, fit.endpoint_bound_vx - fit.sample_max_vx);
  const Eigen::Vector3d bias_variance = m.structure.rightCols<3>().rowwise().squaredNorm();
  const Eigen::Vector3d fit_variance(raw_var, m.noise.fit_vy, m.noise.fit_vz);
  Eigen::Matrix3d own =
    (fit_variance - scale.cwiseProduct(scale).cwiseProduct(bias_variance)).cwiseMax(0.0).asDiagonal();
  if (!params.variances_from_topic) {
    const double independent_sigma = std::min(params.sigma_vx_floor, params.edge_sigma);
    const double indep_walk_var = independent_sigma * independent_sigma;
    const double indep_var =
      excite_blend ? (still_var + s * std::max(0.0, indep_walk_var - still_var)) : indep_walk_var;
    own(0, 0) = std::max(own(0, 0), d * d * indep_var);
  }
  Eigen::Matrix3d shared = scale.asDiagonal() * m.noise.gyro * scale.asDiagonal();
  Eigen::Matrix3d tail_shared = scale.asDiagonal() * m.noise.tail_gyro * scale.asDiagonal();
  const double variance_d = params.slip_k * params.slip_k * phi_variance;
  shared(0, 0) += variance_d * (m.h.x() * m.h.x() + m.noise.gyro(0, 0) + m.structure.row(0).squaredNorm());
  const Eigen::Vector3d raw(fit.v * params.speed_scale, 0, 0);
  out.rows = m.noise.lateral ? 3 : 2;
  for (int i = 0; i < out.rows; ++i) {
    const int axis = i == 1 && !m.noise.lateral ? 2 : i;
    out.h.row(i) = scale(axis) * m.H.row(axis);
    if (axis == 0)
      out.h.template block<1, 3>(i, 18) -= params.slip_k * m.h.x() / kSlipGravity * params.forward_imu.transpose();
    out.persistent.row(i) = scale(axis) * m.structure.row(axis);
    out.residual(i) = raw(axis) - scale(axis) * m.h(axis);
    for (int j = 0; j < out.rows; ++j) {
      const int col = j == 1 && !m.noise.lateral ? 2 : j;
      out.own(i, j) = own(axis, col);
      out.shared(i, j) = shared(axis, col);
      out.tail_shared(i, j) = tail_shared(axis, col);
    }
  }
  return out;
}

namespace wheel_detail
{
inline Eigen::Matrix3d skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d m;
  m << 0.0, -v(2), v(1), v(2), 0.0, -v(0), -v(1), v(0), 0.0;
  return m;
}
}  // namespace wheel_detail

/// One wheel update. h(x) = R_robot<-imu (R_world<-imu^T v - (omega_m - b_g) x r);
/// H has the rotation and velocity columns of the plain model and the gyro-bias columns
/// of the lever term. The forward speed is fit.v * speed_scale, slip-corrected with phi
/// (which k = 0 does not need). nullopt when the slip correction is not available or
/// anything in the result is not finite.
inline std::optional<WheelMeasurement> wheelMeasurement(const WheelFit & fit,
                                                        std::optional<double> phi,
                                                        const Eigen::Matrix3d & R_world_imu,
                                                        const Eigen::Vector3d & velocity_world,
                                                        const Eigen::Vector3d & gyro_bias,
                                                        const WheelAngularEndpoint & endpoint,
                                                        const Eigen::Matrix3d & R_robot_to_imu,
                                                        const WheelModelParams & params)
{
  if (endpoint.status != WheelAngularStatus::kValid || !endpoint.raw.allFinite() || !endpoint.covariance.allFinite()) {
    return std::nullopt;
  }
  const std::optional<double> forward_gain = slipCorrect(params.speed_scale, phi, params.slip_k);
  const std::optional<double> forward = slipCorrect(fit.v * params.speed_scale, phi, params.slip_k);
  if (!forward || !forward_gain) {
    return std::nullopt;
  }
  const Eigen::Matrix3d R_wheel_imu = R_robot_to_imu.transpose();
  const Eigen::Vector3d v_imu = R_world_imu.transpose() * velocity_world;
  const Eigen::Vector3d omega = endpoint.raw - gyro_bias;

  WheelMeasurement m;
  m.z = Eigen::Vector3d(*forward, 0.0, 0.0);
  m.h = R_wheel_imu * (v_imu - omega.cross(params.lever_arm));
  m.H.block<3, 3>(0, kWheelRotIndex) = R_wheel_imu * wheel_detail::skew(v_imu);
  m.H.block<3, 3>(0, kWheelVelIndex) = R_wheel_imu * R_world_imu.transpose();
  m.H.block<3, 3>(0, kWheelGyroBiasIndex) = -R_wheel_imu * wheel_detail::skew(params.lever_arm);
  m.noise = composeR(fit, omega.norm(), params, *forward_gain);
  m.structure.leftCols<3>() = params.sigma_lever * R_wheel_imu * wheel_detail::skew(omega);
  m.structure.middleCols<3>(3) =
    -params.sigma_mount * R_wheel_imu * wheel_detail::skew(R_robot_to_imu.col(0) * m.h.x());
  const double edge2 = params.edge_sigma * params.edge_sigma;
  const auto common = [edge2](double sigma) {
    return std::sqrt(std::max(0.0, sigma * sigma - edge2));
  };
  m.structure(0, 6) = params.variances_from_topic ? 0.0 : params.speed_scale * common(params.sigma_vx_floor);
  m.structure(1, 7) = params.variances_from_topic && fit.lateral_observed ? 0.0 : common(params.sigma_vy);
  m.structure(2, 8) = common(params.sigma_vz);
  m.structure.rightCols<3>() *= std::sqrt(m.noise.excitation);
  const Eigen::Matrix3d A = R_wheel_imu * wheel_detail::skew(params.lever_arm);
  m.noise.gyro = A * endpoint.covariance * A.transpose();
  m.noise.tail_gyro = A * endpoint.tail_covariance * A.transpose();
  m.noise.R += m.noise.gyro;
  m.noise.var_vx = m.noise.R(0, 0);
  m.noise.var_vy = m.noise.R(1, 1);
  m.noise.var_vz = m.noise.R(2, 2);
  if (!m.z.allFinite() || !m.h.allFinite() || !m.H.allFinite() || !std::isfinite(m.noise.var_vx) ||
      !std::isfinite(m.noise.var_vy) || !std::isfinite(m.noise.var_vz) || !m.noise.R.allFinite()) {
    return std::nullopt;
  }
  return m;
}

/// Strong-weight stationary limit of the body-velocity observation: h(x) = R_world<-imu^T v_world,
/// z = 0, isotropic variance sigma_still^2 I_3 in the IMU frame (at rest omega = 0 and v = 0, so
/// mounting rotation and lever arm vanish identically). Tracked through kf.update_simple as an
/// exact Joseph step with no unmodelled anchor overwrite.
inline std::optional<WheelMeasurement>
zeroVelocityMeasurement(const Eigen::Matrix3d & R_world_imu, const Eigen::Vector3d & velocity_world, double sigma_still)
{
  if (!R_world_imu.allFinite() || !velocity_world.allFinite() || !std::isfinite(sigma_still) || !(sigma_still > 0.0)) {
    return std::nullopt;
  }
  const Eigen::Vector3d v_imu = R_world_imu.transpose() * velocity_world;
  const double var = sigma_still * sigma_still;
  WheelMeasurement m;
  m.z.setZero();
  m.h = v_imu;
  m.H.block<3, 3>(0, kWheelRotIndex) = wheel_detail::skew(v_imu);
  m.H.block<3, 3>(0, kWheelVelIndex) = R_world_imu.transpose();
  m.noise.lateral = true;
  m.noise.var_vx = var;
  m.noise.var_vy = var;
  m.noise.var_vz = var;
  m.noise.R = var * Eigen::Matrix3d::Identity();
  if (!m.h.allFinite() || !m.H.allFinite() || !m.noise.R.allFinite()) {
    return std::nullopt;
  }
  return m;
}

}  // namespace fast_lio
