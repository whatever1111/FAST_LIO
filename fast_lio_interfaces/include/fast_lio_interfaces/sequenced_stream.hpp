#pragma once

// The ROS ends of a complete-sequence stream for nodes whose calls into a reader may overlap, such
// as a reentrant callback group or reads of a reader's counts from another group. The producer
// binds each sample to (source_instance, clock_epoch, sequence) at this stack's first controlled
// admission. The consumer side is sequenced_stream_reader.hpp's, here with a std::mutex.

#include <rclcpp/rclcpp.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <fast_lio_interfaces/msg/stream_progress.hpp>
#include <memory>
#include <mutex>
#include <string>

#include "fast_lio_interfaces/sequence_ledger.hpp"
#include "fast_lio_interfaces/sequenced_stream_reader.hpp"
#include "fast_lio_interfaces/stream_qos.hpp"

namespace fast_lio_interfaces
{
// The producer re-announces its progress at the stage-health heartbeat cadence (LIO-SLAM
// stage_telemetry.hpp, periodSec 1 s). It bounds how long an unreceived tail stays unnoticed
// beyond the stream's lateness bound.
inline constexpr std::chrono::seconds kStreamProgressPeriod{1};

// Binds every sample to its stream position before the first publish and announces the
// cumulative progress as a snapshot. publish() never waits for a reader: the KeepLast history
// drops its oldest unacknowledged sample instead, and a call that throws is counted and
// announced, its sequence staying consumed so every consumer sees the hole.
template<typename Envelope>
class SequencedStreamWriter
{
public:
  SequencedStreamWriter(rclcpp::Node & node, const std::string & topic, std::size_t depth)
      : logger_(node.get_logger()),
        context_(node.get_node_base_interface()->get_context()),
        topic_(topic),
        source_(newSourceInstance())
  {
    rclcpp::PublisherOptions options;
    options.event_callbacks.incompatible_qos_callback = [this](rclcpp::QOSOfferedIncompatibleQoSInfo & info) {
      incompatible_.fetch_add(1);
      RCLCPP_ERROR(logger_,
                   "stream_qos_mismatch writer=%s policy=%d total=%d: a reader requests what this "
                   "complete-sequence writer does not offer and receives nothing",
                   sequencedTopic(topic_).c_str(),
                   static_cast<int>(info.last_policy_kind),
                   info.total_count);
    };
    publisher_ =
      detail::withQosEvents(logger_, sequencedTopic(topic), options, [&](const rclcpp::PublisherOptions & o) {
        return node.create_publisher<Envelope>(sequencedTopic(topic), completeSequenceQos(depth), o);
      });
    rclcpp::PublisherOptions snapshot;
    snapshot.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
    progress_ = node.create_publisher<msg::StreamProgress>(progressTopic(topic), snapshotQos(), snapshot);
    timer_ = node.create_wall_timer(kStreamProgressPeriod, [this] { publishProgress(false); });
  }
  SequencedStreamWriter(const SequencedStreamWriter &) = delete;
  SequencedStreamWriter & operator=(const SequencedStreamWriter &) = delete;
  ~SequencedStreamWriter()
  {
    if (context_ && context_->is_valid())
      publishProgress(true);
  }

  // stampNs is the sample's own stamp; a stamp below the previous one starts a new clock epoch.
  bool publish(std::unique_ptr<Envelope> envelope, std::int64_t stampNs)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (hasStamp_ && stampNs < lastStampNs_)
        ++epoch_;
      hasStamp_ = true;
      lastStampNs_ = stampNs;
      std::copy(source_.begin(), source_.end(), envelope->sequence.source_instance.begin());
      envelope->sequence.clock_epoch = epoch_;
      envelope->sequence.sequence = ++sequence_;
    }
    try {
      publisher_->publish(std::move(envelope));
      return true;
    } catch (const std::exception & error) {
      std::uint64_t failures = 0;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        failures = ++failures_;
      }
      RCLCPP_ERROR(logger_,
                   "stream_publish_failed writer=%s failures=%llu: %s",
                   sequencedTopic(topic_).c_str(),
                   static_cast<unsigned long long>(failures),
                   error.what());
      return false;
    }
  }

  void publishProgress(bool endOfStream)
  {
    msg::StreamProgress progress;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      std::copy(source_.begin(), source_.end(), progress.last.source_instance.begin());
      progress.last.clock_epoch = epoch_;
      progress.last.sequence = sequence_;
      progress.publish_failures = failures_;
    }
    progress.end_of_stream = endOfStream;
    try {
      progress_->publish(progress);
    } catch (const std::exception & error) {
      RCLCPP_ERROR(logger_, "stream_progress_failed writer=%s: %s", progressTopic(topic_).c_str(), error.what());
    }
  }

  const StreamSourceInstance & source() const { return source_; }
  std::uint64_t lastSequence() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return sequence_;
  }
  std::uint64_t publishFailures() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return failures_;
  }
  std::uint64_t incompatibleReaders() const { return incompatible_.load(); }
  const typename rclcpp::Publisher<Envelope>::SharedPtr & publisher() const { return publisher_; }

private:
  rclcpp::Logger logger_;
  rclcpp::Context::SharedPtr context_;
  std::string topic_;
  const StreamSourceInstance source_;
  mutable std::mutex mutex_;  // leaf lock: never held across a publish
  bool hasStamp_ = false;
  std::int64_t lastStampNs_ = 0;
  std::uint32_t epoch_ = 0;
  std::uint64_t sequence_ = 0;
  std::uint64_t failures_ = 0;
  std::atomic<std::uint64_t> incompatible_{0};
  typename rclcpp::Publisher<Envelope>::SharedPtr publisher_;
  rclcpp::Publisher<msg::StreamProgress>::SharedPtr progress_;
  rclcpp::TimerBase::SharedPtr timer_;
};

// The reader and subscription of a node whose calls into a reader may overlap.
using SequencedStreamReader = BasicSequencedStreamReader<std::mutex>;
template<typename Envelope>
using SequencedSubscription = BasicSequencedSubscription<Envelope, SequencedStreamReader>;
}  // namespace fast_lio_interfaces
