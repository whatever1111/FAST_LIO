#pragma once

// The source contract of one complete-sequence stream and the history depth it implies,
//   D = B + ceil(f_max * T_ret),   T_ret = L_src + consumer service bound,
// with f_max the source's highest rate, B its largest same-instant burst, L_src the largest
// lateness of a sample at the first controlled ingress and the consumer service bound the
// longest time the consumer's executor can leave the subscription unserviced. A missing source
// term refuses the stream; a missing consumer bound leaves D = B + ceil(f_max * L_src), reported
// as not proven. Pure standard C++.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fast_lio_interfaces
{
struct StreamContractTerms
{
  std::optional<double> rateMaxHz;
  std::optional<std::int64_t> burst;
  std::optional<double> latenessMs;
  std::optional<double> consumerServiceBoundMs;
};

struct StreamDepth
{
  std::size_t depth = 0;
  double rateMaxHz = 0.0;
  std::int64_t burst = 0;
  double latenessMs = 0.0;
  bool consumerBoundProven = false;
  double consumerServiceBoundMs = 0.0;
  std::int64_t latenessNs() const { return static_cast<std::int64_t>(std::ceil(latenessMs * 1e6)); }
  // T_ret, the horizon the depth covers: L_src plus the consumer service bound, L_src alone while
  // that bound is not proven (the depth's description says so).
  double retentionMs() const { return latenessMs + (consumerBoundProven ? consumerServiceBoundMs : 0.0); }
  std::int64_t retentionNs() const { return static_cast<std::int64_t>(std::ceil(retentionMs() * 1e6)); }
};

inline std::string streamContractKey(const std::string & stream, const char * term)
{
  return "stream_contract." + stream + "." + term;
}
inline constexpr const char * kConsumerServiceBoundKey = "consumer_service_bound_ms";
// A writer sizes its history for its slowest reader: the largest proven service bound among the
// stream's readers. Absent, the writer depth is B + ceil(f_max * L_src), reported as not proven.
inline constexpr const char * kReaderServiceBoundKey = "reader_service_bound_ms";

// Throws std::invalid_argument naming the parameter that is missing or invalid.
inline StreamDepth deriveStreamDepth(const std::string & stream, const StreamContractTerms & terms)
{
  const auto missing = [&](const char * term) {
    return std::invalid_argument("stream '" + stream + "' has no source contract term " +
                                 streamContractKey(stream, term) +
                                 ": this profile does not declare it, so the stream cannot be sized");
  };
  const auto invalid = [&](const std::string & key, const std::string & why) {
    return std::invalid_argument("stream '" + stream + "': " + key + " " + why);
  };
  if (!terms.rateMaxHz)
    throw missing("rate_max_hz");
  if (!terms.burst)
    throw missing("burst");
  if (!terms.latenessMs)
    throw missing("lateness_ms");
  if (!std::isfinite(*terms.rateMaxHz) || *terms.rateMaxHz <= 0.0)
    throw invalid(streamContractKey(stream, "rate_max_hz"), "must be finite and positive");
  if (*terms.burst < 1)
    throw invalid(streamContractKey(stream, "burst"), "must be at least 1");
  if (!std::isfinite(*terms.latenessMs) || *terms.latenessMs < 0.0)
    throw invalid(streamContractKey(stream, "lateness_ms"), "must be finite and not negative");
  StreamDepth out;
  out.rateMaxHz = *terms.rateMaxHz;
  out.burst = *terms.burst;
  out.latenessMs = *terms.latenessMs;
  if (terms.consumerServiceBoundMs) {
    if (!std::isfinite(*terms.consumerServiceBoundMs) || *terms.consumerServiceBoundMs < 0.0)
      throw invalid(kConsumerServiceBoundKey, "must be finite and not negative");
    out.consumerBoundProven = true;
    out.consumerServiceBoundMs = *terms.consumerServiceBoundMs;
  }
  double samples = out.rateMaxHz * out.retentionMs() / 1000.0;
  // Decimal inputs whose product is a whole number must not gain a sample from binary rounding.
  const double nearest = std::nearbyint(samples);
  if (std::fabs(samples - nearest) <= 4.0 * std::numeric_limits<double>::epsilon() * std::fmax(1.0, nearest))
    samples = nearest;
  const double depth = static_cast<double>(out.burst) + std::ceil(samples);
  // Fast DDS keeps the history depth in an int32_t.
  if (depth > static_cast<double>(std::numeric_limits<std::int32_t>::max()))
    throw invalid("depth", "exceeds what the middleware can keep");
  out.depth = static_cast<std::size_t>(depth);
  return out;
}

inline std::string describeStreamDepth(const std::string & stream, const StreamDepth & d)
{
  std::ostringstream out;
  out << "stream " << stream << ": KeepLast(" << d.depth << ") = B " << d.burst << " + ceil(f_max " << d.rateMaxHz
      << " Hz x (L_src " << d.latenessMs << " ms + consumer service bound ";
  if (d.consumerBoundProven)
    out << d.consumerServiceBoundMs << " ms))";
  else
    out << "NOT_PROVEN, counted as 0))";
  return out.str();
}
}  // namespace fast_lio_interfaces
