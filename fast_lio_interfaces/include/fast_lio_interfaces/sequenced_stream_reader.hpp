#pragma once

// The consumer end of a complete-sequence stream: the source contract read from parameters, the
// reader that keeps one consumer's own ledger and reports its gaps, and the subscription that owns
// that reader. The reader's lock is a template parameter. sequenced_stream.hpp adds the producer
// and the std::mutex reader for nodes whose calls into a reader may overlap; a node whose stream
// callbacks all run in one mutually exclusive callback group reads through
// GroupSerializedSubscription, which holds no lock.

#include <rclcpp/rclcpp.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fast_lio_interfaces/msg/stream_progress.hpp>
#include <fast_lio_interfaces/msg/stream_sequence.hpp>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fast_lio_interfaces/sequence_ledger.hpp"
#include "fast_lio_interfaces/stream_contract.hpp"
#include "fast_lio_interfaces/stream_qos.hpp"

namespace fast_lio_interfaces
{
namespace detail
{
inline std::optional<rclcpp::ParameterValue> readOnlyOverride(rclcpp::node_interfaces::NodeParametersInterface & params,
                                                              const std::string & name)
{
  const auto & overrides = params.get_parameter_overrides();
  const auto found = overrides.find(name);
  if (found == overrides.end())
    return std::nullopt;
  if (!params.has_parameter(name)) {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.read_only = true;
    params.declare_parameter(name, found->second, descriptor);
  }
  return found->second;
}

inline std::optional<double> numberOverride(rclcpp::node_interfaces::NodeParametersInterface & params,
                                            const std::string & name)
{
  const auto value = readOnlyOverride(params, name);
  if (!value)
    return std::nullopt;
  if (value->get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE)
    return value->get<double>();
  if (value->get_type() == rclcpp::ParameterType::PARAMETER_INTEGER)
    return static_cast<double>(value->get<std::int64_t>());
  throw std::invalid_argument(name + " must be a number");
}

inline std::optional<std::int64_t> integerOverride(rclcpp::node_interfaces::NodeParametersInterface & params,
                                                   const std::string & name)
{
  const auto value = readOnlyOverride(params, name);
  if (!value)
    return std::nullopt;
  if (value->get_type() != rclcpp::ParameterType::PARAMETER_INTEGER)
    throw std::invalid_argument(name + " must be an integer");
  return value->get<std::int64_t>();
}

inline std::int64_t steadyNowNs()
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
    .count();
}

inline StreamSourceInstance instanceOf(const msg::StreamSequence & sequence)
{
  StreamSourceInstance id;
  std::copy(sequence.source_instance.begin(), sequence.source_instance.end(), id.begin());
  return id;
}

// Creates an endpoint with its QoS-mismatch callback. A middleware without QoS-mismatch events
// refuses the callback (rclcpp::UnsupportedEventTypeException); the endpoint is then created
// without it and says so once: a mismatched peer then shows only as samples the ledger misses.
template<typename Options, typename Create>
auto withQosEvents(const rclcpp::Logger & logger, const std::string & endpoint, Options options, Create create)
  -> decltype(create(options))
{
  try {
    return create(options);
  } catch (const rclcpp::UnsupportedEventTypeException &) {
    options.event_callbacks.incompatible_qos_callback = nullptr;
    RCLCPP_ERROR(logger,
                 "stream_qos_events_unsupported endpoint=%s: this middleware reports no QoS mismatch, so a "
                 "mismatched peer shows only as missing samples",
                 endpoint.c_str());
    return create(options);
  }
}
}  // namespace detail

// The stream's source contract from this node's parameter overrides, and the service bound named
// by boundKey: the node's own as a consumer, or kReaderServiceBoundKey for a writer's history.
// Throws std::invalid_argument naming a missing or invalid term: a profile that does not declare
// the stream's contract refuses to start the node.
inline StreamDepth streamDepthFromParameters(rclcpp::node_interfaces::NodeParametersInterface & params,
                                             const std::string & stream,
                                             const std::string & boundKey = kConsumerServiceBoundKey)
{
  StreamContractTerms terms;
  terms.rateMaxHz = detail::numberOverride(params, streamContractKey(stream, "rate_max_hz"));
  terms.burst = detail::integerOverride(params, streamContractKey(stream, "burst"));
  terms.latenessMs = detail::numberOverride(params, streamContractKey(stream, "lateness_ms"));
  terms.consumerServiceBoundMs = detail::numberOverride(params, boundKey);
  return deriveStreamDepth(stream, terms);
}

// The same for a node that refuses to start without it: a missing or invalid term is logged as
// FATAL before the exception leaves, an accepted contract as INFO with its derivation.
inline StreamDepth loggedStreamDepth(rclcpp::node_interfaces::NodeParametersInterface & params,
                                     const rclcpp::Logger & logger,
                                     const std::string & stream,
                                     const std::string & boundKey = kConsumerServiceBoundKey)
{
  StreamDepth depth;
  try {
    depth = streamDepthFromParameters(params, stream, boundKey);
  } catch (const std::invalid_argument & error) {
    RCLCPP_FATAL(logger, "%s", error.what());
    throw;
  }
  RCLCPP_INFO(logger, "%s", describeStreamDepth(stream, depth).c_str());
  return depth;
}

// The lock of a reader that one mutually exclusive callback group already serializes. It takes
// nothing; a debug build asserts that no two calls into the reader overlap.
class CallbackGroupSerialized
{
public:
  void lock() noexcept
  {
#ifndef NDEBUG
    const bool overlapping = entered_.exchange(true, std::memory_order_acquire);
    assert(!overlapping && "a group-serialized stream reader was called from outside its callback group");
#endif
  }
  void unlock() noexcept { entered_.store(false, std::memory_order_release); }

private:
  std::atomic<bool> entered_{false};
};

// One consumer's ledger of a complete-sequence stream, fed by the envelopes the consumer
// receives and by the producer's progress snapshot. It logs each join and each closed gap and
// hands every gap to an optional sink for the node's health output. BasicSequencedSubscription
// owns one together with the envelope subscription, and the progress subscription joins that
// subscription's callback group. Lock guards ledger_ only and is never held across a log or the
// sink: std::mutex where calls may overlap, CallbackGroupSerialized where they cannot.
template<typename Lock>
class BasicSequencedStreamReader
{
public:
  using Now = std::function<std::int64_t()>;
  using GapSink = std::function<void(const StreamGap &, const StreamLedgerCounts &)>;

  // group: the envelope subscription's callback group, nullptr for the node's default group.
  template<typename NodeT>
  BasicSequencedStreamReader(NodeT & node,
                             std::string consumer,
                             std::string topic,
                             const StreamDepth & depth,
                             GapSink sink = {},
                             Now now = detail::steadyNowNs,
                             rclcpp::CallbackGroup::SharedPtr group = nullptr)
      : logger_(node.get_logger()),
        consumer_(std::move(consumer)),
        topic_(std::move(topic)),
        depth_(depth),
        sink_(std::move(sink)),
        now_(std::move(now)),
        // One call closes at most every interval the window holds, the announced tail, one
        // overflow and one retired tail, so nothing is dropped between two reports.
        ledger_(depth.depth, depth.latenessNs(), depth.depth + 3)
  {
    if constexpr (std::is_same_v<Lock, CallbackGroupSerialized>) {
      const auto serializing = group ? group : node.get_node_base_interface()->get_default_callback_group();
      if (serializing->type() != rclcpp::CallbackGroupType::MutuallyExclusive)
        throw std::invalid_argument("stream reader " + consumer_ + " of " + sequencedTopic(topic_) +
                                    " holds no lock and needs a mutually exclusive callback group");
    }
    rclcpp::SubscriptionOptions snapshot;
    snapshot.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
    snapshot.callback_group = std::move(group);
    snapshot.event_callbacks.incompatible_qos_callback = incompatibleCallback(progressTopic(topic_));
    progress_ =
      detail::withQosEvents(logger_, progressTopic(topic_), snapshot, [&](const rclcpp::SubscriptionOptions & o) {
        return node.template create_subscription<msg::StreamProgress>(
          progressTopic(topic_),
          snapshotQos(),
          [this](msg::StreamProgress::ConstSharedPtr progress) { onProgress(*progress); },
          o);
      });
  }
  BasicSequencedStreamReader(const BasicSequencedStreamReader &) = delete;
  BasicSequencedStreamReader & operator=(const BasicSequencedStreamReader &) = delete;

  const StreamDepth & depth() const { return depth_; }
  const std::string & topic() const { return topic_; }
  std::string envelopeTopic() const { return sequencedTopic(topic_); }
  const rclcpp::Logger & logger() const { return logger_; }

  // The options of this consumer's envelope subscription: a QoS mismatch with the writer is
  // counted and logged instead of leaving the stream silently empty.
  rclcpp::SubscriptionOptions subscriptionOptions(rclcpp::SubscriptionOptions options = {})
  {
    options.event_callbacks.incompatible_qos_callback = incompatibleCallback(sequencedTopic(topic_));
    return options;
  }

  // Whether the consumer processes this sample: not a duplicate, not of a retired producer.
  bool admit(const msg::StreamSequence & sequence)
  {
    const auto source = detail::instanceOf(sequence);
    Report report;
    StreamAdmission admission;
    {
      std::lock_guard<Lock> lock(lock_);
      const bool known = ledger_.hasSource() && ledger_.source() == source;
      admission = ledger_.observe(source, sequence.clock_epoch, sequence.sequence, now_());
      if (!known && ledger_.hasSource() && ledger_.source() == source)
        report.joined = JoinReport{source, sequence.sequence};
      collect(report);
    }
    publish(report);
    return admission == StreamAdmission::Process;
  }

  // A sample admit() passed that the consumer's own bounded queue then discarded.
  void consumerOverflow(const msg::StreamSequence & sequence)
  {
    Report report;
    {
      std::lock_guard<Lock> lock(lock_);
      ledger_.consumerOverflow(detail::instanceOf(sequence), sequence.clock_epoch, sequence.sequence);
      collect(report);
    }
    publish(report);
  }

  // Closes what outlived its lateness bound at the consumer's own pace, also while no sample
  // arrives.
  void expire()
  {
    Report report;
    {
      std::lock_guard<Lock> lock(lock_);
      collect(report);
    }
    publish(report);
  }

  StreamLedgerCounts counts() const
  {
    std::lock_guard<Lock> lock(lock_);
    return ledger_.counts();
  }
  std::uint64_t highestContiguous() const
  {
    std::lock_guard<Lock> lock(lock_);
    return ledger_.highestContiguous();
  }
  std::uint64_t pendingCount() const
  {
    std::lock_guard<Lock> lock(lock_);
    return ledger_.pendingCount();
  }
  bool endOfStream() const
  {
    std::lock_guard<Lock> lock(lock_);
    return ledger_.endOfStream();
  }
  std::uint64_t incompatibleWriters() const { return incompatible_.load(); }

  void onProgress(const msg::StreamProgress & progress)
  {
    Report report;
    {
      std::lock_guard<Lock> lock(lock_);
      ledger_.progress(detail::instanceOf(progress.last),
                       progress.last.clock_epoch,
                       progress.last.sequence,
                       progress.publish_failures,
                       progress.end_of_stream,
                       now_());
      collect(report);
    }
    publish(report);
  }

private:
  struct JoinReport
  {
    StreamSourceInstance source;
    std::uint64_t first;
  };
  struct Report
  {
    std::optional<JoinReport> joined;
    std::vector<StreamGap> gaps;
    StreamLedgerCounts counts;
  };

  void collect(Report & report)
  {
    ledger_.expire(now_());
    report.gaps = ledger_.takeGaps();
    report.counts = ledger_.counts();
  }

  // Outside the ledger lock: the log and the node's sink never run under it.
  void publish(const Report & report)
  {
    if (report.joined)
      RCLCPP_INFO(logger_,
                  "stream_join consumer=%s stream=%s source=%s first_seq=%llu unmatched_prefix=%llu",
                  consumer_.c_str(),
                  sequencedTopic(topic_).c_str(),
                  sourceInstanceText(report.joined->source).c_str(),
                  static_cast<unsigned long long>(report.joined->first),
                  static_cast<unsigned long long>(report.joined->first - 1));
    for (const auto & gap : report.gaps) {
      const auto & c = report.counts;
      const std::string last = gap.countKnown ? std::to_string(gap.lastSequence) : "unknown";
      const std::string count = gap.countKnown ? std::to_string(gap.count) : "unknown";
      RCLCPP_WARN(logger_,
                  "stream_gap consumer=%s stream=%s source=%s epoch=%u first_seq=%llu last_seq=%s reason=%s "
                  "count=%s gaps=%llu missing=%llu consumer_overflow=%llu unknown_tails=%llu records_dropped=%llu",
                  consumer_.c_str(),
                  sequencedTopic(topic_).c_str(),
                  sourceInstanceText(gap.source).c_str(),
                  gap.epoch,
                  static_cast<unsigned long long>(gap.firstSequence),
                  last.c_str(),
                  streamGapReasonName(gap.reason),
                  count.c_str(),
                  static_cast<unsigned long long>(c.gaps),
                  static_cast<unsigned long long>(c.missing),
                  static_cast<unsigned long long>(c.consumerOverflow),
                  static_cast<unsigned long long>(c.unknownTails),
                  static_cast<unsigned long long>(c.recordsDropped));
      if (sink_)
        sink_(gap, report.counts);
    }
  }

  std::function<void(rclcpp::QOSRequestedIncompatibleQoSInfo &)> incompatibleCallback(std::string endpoint)
  {
    return [this, endpoint = std::move(endpoint)](rclcpp::QOSRequestedIncompatibleQoSInfo & info) {
      incompatible_.fetch_add(1);
      RCLCPP_ERROR(logger_,
                   "stream_qos_mismatch consumer=%s reader=%s policy=%d total=%d: the writer does not offer what "
                   "this complete-sequence reader requests, so nothing is delivered",
                   consumer_.c_str(),
                   endpoint.c_str(),
                   static_cast<int>(info.last_policy_kind),
                   info.total_count);
    };
  }

  rclcpp::Logger logger_;
  const std::string consumer_;
  const std::string topic_;
  const StreamDepth depth_;
  const GapSink sink_;
  const Now now_;
  mutable Lock lock_;  // leaf lock: guards ledger_ only
  SequenceLedger ledger_;
  std::atomic<std::uint64_t> incompatible_{0};
  rclcpp::Subscription<msg::StreamProgress>::SharedPtr progress_;
};

// A consumer's subscription to a complete-sequence stream: the envelope subscription with the
// stream's derived depth, owned together with this consumer's reader. The callback receives an
// envelope only when the reader admits its sequence, so a duplicate or a sample of a retired
// producer is never processed.
template<typename Envelope, typename Reader>
class BasicSequencedSubscription
{
public:
  using Callback = std::function<void(std::unique_ptr<Envelope>, const rclcpp::MessageInfo &)>;

  // callback takes the envelope, and optionally the rclcpp::MessageInfo of its delivery.
  template<typename NodeT, typename CallbackT>
  BasicSequencedSubscription(NodeT & node,
                             std::string consumer,
                             std::string topic,
                             const StreamDepth & depth,
                             CallbackT callback,
                             typename Reader::GapSink sink = {},
                             rclcpp::SubscriptionOptions options = {},
                             typename Reader::Now now = detail::steadyNowNs)
      : reader_(
          node, std::move(consumer), std::move(topic), depth, std::move(sink), std::move(now), options.callback_group),
        callback_(withInfo(std::move(callback)))
  {
    subscription_ =
      detail::withQosEvents(reader_.logger(),
                            reader_.envelopeTopic(),
                            reader_.subscriptionOptions(std::move(options)),
                            [&](const rclcpp::SubscriptionOptions & o) {
                              return node.template create_subscription<Envelope>(
                                reader_.envelopeTopic(),
                                completeSequenceQos(depth.depth),
                                [this](std::unique_ptr<Envelope> envelope, const rclcpp::MessageInfo & info) {
                                  if (reader_.admit(envelope->sequence))
                                    callback_(std::move(envelope), info);
                                },
                                o);
                            });
  }
  BasicSequencedSubscription(const BasicSequencedSubscription &) = delete;
  BasicSequencedSubscription & operator=(const BasicSequencedSubscription &) = delete;

  Reader & reader() { return reader_; }
  const Reader & reader() const { return reader_; }
  const typename rclcpp::Subscription<Envelope>::SharedPtr & subscription() const { return subscription_; }
  // The fully qualified canonical topic whose envelope this subscription reads.
  std::string canonicalTopic() const
  {
    const std::string name = subscription_->get_topic_name();
    return name.substr(0, name.size() - sequencedTopic("").size());
  }

private:
  template<typename CallbackT>
  static Callback withInfo(CallbackT callback)
  {
    if constexpr (std::is_invocable_v<CallbackT &, std::unique_ptr<Envelope>, const rclcpp::MessageInfo &>) {
      return callback;
    } else {
      return [callback = std::move(callback)](std::unique_ptr<Envelope> envelope, const rclcpp::MessageInfo &) mutable {
        callback(std::move(envelope));
      };
    }
  }

  Reader reader_;
  const Callback callback_;
  typename rclcpp::Subscription<Envelope>::SharedPtr subscription_;
};

// Invariant: every call into a GroupSerializedStreamReader (its envelope and progress callbacks,
// and any read of its counts) runs in the callbacks of the one mutually exclusive callback group
// its subscription was created in. Nothing outside that group reads the reader's state.
using GroupSerializedStreamReader = BasicSequencedStreamReader<CallbackGroupSerialized>;
template<typename Envelope>
using GroupSerializedSubscription = BasicSequencedSubscription<Envelope, GroupSerializedStreamReader>;
}  // namespace fast_lio_interfaces
