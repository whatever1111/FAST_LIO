#pragma once

// One consumer's account of one complete-sequence stream: which sequences it processed, which
// are still missing and which it has closed as gaps. Pure standard C++ with no clock and no
// lock: the caller passes its own monotonic time and serializes the calls (one ledger per
// consumer subscription). The rules are those of the complete-sequence QoS contract in
// LIO-SLAM's docs/CXX_ROS_CONVENTIONS.md.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace fast_lio_interfaces
{
using StreamSourceInstance = std::array<std::uint8_t, 16>;

// A random producer identity with UUIDv4 bits, so it is never the all-zero "none".
inline StreamSourceInstance newSourceInstance()
{
  std::random_device random;
  StreamSourceInstance id;
  for (auto & byte : id)
    byte = static_cast<std::uint8_t>(random());
  id[6] = static_cast<std::uint8_t>((id[6] & 0x0fU) | 0x40U);
  id[8] = static_cast<std::uint8_t>((id[8] & 0x3fU) | 0x80U);
  return id;
}

inline std::string sourceInstanceText(const StreamSourceInstance & id)
{
  constexpr char kHex[] = "0123456789abcdef";
  std::string value;
  value.reserve(id.size() * 2);
  for (const auto byte : id) {
    value.push_back(kHex[byte >> 4U]);
    value.push_back(kHex[byte & 0x0fU]);
  }
  return value;
}

enum class StreamAdmission : std::uint8_t
{
  Process,    // first receipt of this sequence: hand the payload to the consumer
  Duplicate,  // already processed, or already closed as a gap: skip it
  Stale,      // from a producer instance this consumer has retired, or unsequenced: skip it
};

enum class StreamGapReason : std::uint8_t
{
  Missing,           // never received within the lateness bound or the reorder window
  ConsumerOverflow,  // received, then discarded by the consumer's own bounded queue
  TailUnconfirmed,   // the producer instance was replaced before it announced its last sequence
};

inline const char * streamGapReasonName(StreamGapReason reason)
{
  switch (reason) {
    case StreamGapReason::Missing:
      return "missing";
    case StreamGapReason::ConsumerOverflow:
      return "consumer_overflow";
    case StreamGapReason::TailUnconfirmed:
      return "tail_unconfirmed";
  }
  return "unknown";
}

struct StreamGap
{
  StreamSourceInstance source{};
  std::uint32_t epoch = 0;
  std::uint64_t firstSequence = 0;
  std::uint64_t lastSequence = 0;  // meaningful only when countKnown
  StreamGapReason reason = StreamGapReason::Missing;
  bool countKnown = true;
  std::uint64_t count = 0;
};

struct StreamLedgerCounts
{
  std::uint64_t processed = 0;  // payloads handed to the consumer, late fills included
  std::uint64_t lateFills = 0;  // processed after a newer sequence had arrived
  std::uint64_t duplicates = 0;
  std::uint64_t stale = 0;
  std::uint64_t gaps = 0;              // closed gap records of every reason
  std::uint64_t missing = 0;           // sequences in closed Missing gaps
  std::uint64_t consumerOverflow = 0;  // sequences in closed ConsumerOverflow gaps
  std::uint64_t unknownTails = 0;      // TailUnconfirmed records; their size is unknown
  std::uint64_t unmatchedPrefix = 0;   // sequences a source sent before this consumer's first receipt
  std::uint64_t sources = 0;           // producer instances followed
  std::uint64_t epochChanges = 0;
  std::uint64_t producerPublishFailures = 0;  // as the current source last announced
  std::uint64_t recordsDropped = 0;           // gap records not retained for takeGaps(); counts stay exact
};

class SequenceLedger
{
public:
  // reorderWindow: newer sequences that may arrive past a missing one before it closes.
  // latenessNs: how long a missing sequence may still arrive after it became known missing.
  // recordCapacity: closed gap records retained until takeGaps().
  SequenceLedger(std::size_t reorderWindow, std::int64_t latenessNs, std::size_t recordCapacity)
      : reorderWindow_(reorderWindow), latenessNs_(latenessNs), recordCapacity_(recordCapacity)
  {}

  StreamAdmission
  observe(const StreamSourceInstance & source, std::uint32_t epoch, std::uint64_t sequence, std::int64_t nowNs)
  {
    if (sequence == 0 || isZero(source)) {
      ++counts_.stale;
      return StreamAdmission::Stale;
    }
    if (!active_ || source != source_) {
      if (isRetired(source)) {
        ++counts_.stale;
        return StreamAdmission::Stale;
      }
      start(source, epoch, sequence, nowNs);
      process();
      return StreamAdmission::Process;
    }
    if (epoch != epoch_) {
      ++counts_.epochChanges;
      epoch_ = epoch;
    }
    const std::uint64_t known = std::max(received_, announced_);
    if (sequence > known) {
      if (sequence > known + 1)
        holes_.push_back({known + 1, sequence - 1, nowNs, epoch});
      received_ = sequence;
      process();
    } else if (fill(sequence)) {
      if (sequence < received_)
        ++counts_.lateFills;
      received_ = std::max(received_, sequence);
      process();
    } else {
      ++counts_.duplicates;
      return StreamAdmission::Duplicate;
    }
    closeOutsideWindow();
    expire(nowNs);
    return StreamAdmission::Process;
  }

  // The producer's cumulative snapshot. It may overtake samples still in flight, so an announced
  // but unreceived sequence becomes missing only after the lateness bound.
  void progress(const StreamSourceInstance & source,
                std::uint32_t epoch,
                std::uint64_t last,
                std::uint64_t publishFailures,
                bool endOfStream,
                std::int64_t nowNs)
  {
    if (isZero(source) || isRetired(source))
      return;
    if (!active_ || source != source_) {
      // Applied when this source's first sample arrives; announcing never retires the current one.
      pending_ = Announcement{source, last, publishFailures, endOfStream};
      return;
    }
    announce(epoch, last, publishFailures, endOfStream, nowNs);
    expire(nowNs);
  }

  // The consumer processed `sequence` and then had to discard it from its own bounded queue.
  void consumerOverflow(const StreamSourceInstance & source, std::uint32_t epoch, std::uint64_t sequence)
  {
    ++counts_.consumerOverflow;
    record({source, epoch, sequence, sequence, StreamGapReason::ConsumerOverflow, true, 1});
  }

  void expire(std::int64_t nowNs)
  {
    while (!holes_.empty() && nowNs - holes_.front().knownSinceNs >= latenessNs_)
      closeFront();
  }

  std::vector<StreamGap> takeGaps()
  {
    std::vector<StreamGap> out(records_.begin(), records_.end());
    records_.clear();
    return out;
  }

  const StreamLedgerCounts & counts() const { return counts_; }
  bool hasSource() const { return active_; }
  const StreamSourceInstance & source() const { return source_; }
  std::uint32_t epoch() const { return epoch_; }
  bool endOfStream() const { return endOfStream_; }
  // Every sequence at or below this one is processed or closed as a gap.
  std::uint64_t highestContiguous() const
  {
    return holes_.empty() ? std::max(received_, accounted_) : holes_.front().first - 1;
  }
  std::uint64_t highestReceived() const { return received_; }
  std::uint64_t announced() const { return announced_; }
  std::size_t pendingIntervals() const { return holes_.size(); }
  std::uint64_t pendingCount() const
  {
    std::uint64_t n = 0;
    for (const auto & hole : holes_)
      n += hole.last - hole.first + 1;
    return n;
  }

private:
  // A restarted producer's in-flight samples may still arrive after its successor's first one;
  // remembering the instance before it as well covers a restart during a restart.
  static constexpr std::size_t kRetiredSources = 2;

  struct Hole
  {
    std::uint64_t first, last;
    std::int64_t knownSinceNs;
    std::uint32_t epoch;
  };
  struct Announcement
  {
    StreamSourceInstance source;
    std::uint64_t last, publishFailures;
    bool endOfStream;
  };

  static bool isZero(const StreamSourceInstance & source)
  {
    return std::all_of(source.begin(), source.end(), [](std::uint8_t byte) { return byte == 0; });
  }
  bool isRetired(const StreamSourceInstance & source) const
  {
    return std::find(retired_.begin(), retired_.end(), source) != retired_.end();
  }

  void start(const StreamSourceInstance & source, std::uint32_t epoch, std::uint64_t sequence, std::int64_t nowNs)
  {
    if (active_)
      retire();
    active_ = true;
    source_ = source;
    epoch_ = epoch;
    ++counts_.sources;
    counts_.producerPublishFailures = 0;
    counts_.unmatchedPrefix += sequence - 1;
    accounted_ = sequence - 1;
    received_ = sequence;
    announced_ = 0;
    endOfStream_ = false;
    if (pending_ && pending_->source == source)
      announce(epoch, pending_->last, pending_->publishFailures, pending_->endOfStream, nowNs);
    pending_.reset();
  }

  // Everything still missing from the replaced instance closes now: nothing more can come.
  void retire()
  {
    while (!holes_.empty())
      closeFront();
    if (!endOfStream_) {
      ++counts_.unknownTails;
      record({source_, epoch_, std::max(received_, announced_) + 1, 0, StreamGapReason::TailUnconfirmed, false, 0});
    }
    retired_.push_back(source_);
    if (retired_.size() > kRetiredSources)
      retired_.pop_front();
  }

  void
  announce(std::uint32_t epoch, std::uint64_t last, std::uint64_t publishFailures, bool endOfStream, std::int64_t nowNs)
  {
    const std::uint64_t known = std::max(received_, announced_);
    if (last > known)
      holes_.push_back({known + 1, last, nowNs, epoch});
    announced_ = std::max(announced_, last);
    counts_.producerPublishFailures = publishFailures;
    endOfStream_ = endOfStream_ || endOfStream;
  }

  // Removes `sequence` from the missing intervals; false when it is not missing.
  bool fill(std::uint64_t sequence)
  {
    for (auto it = holes_.begin(); it != holes_.end(); ++it) {
      if (sequence < it->first || sequence > it->last)
        continue;
      if (it->first == it->last) {
        holes_.erase(it);
      } else if (sequence == it->first) {
        ++it->first;
      } else if (sequence == it->last) {
        --it->last;
      } else {
        Hole upper{sequence + 1, it->last, it->knownSinceNs, it->epoch};
        it->last = sequence - 1;
        holes_.insert(it + 1, upper);
      }
      return true;
    }
    return false;
  }

  void process()
  {
    ++counts_.processed;
    accounted_ = highestContiguous();
  }

  // An announced tail lies above received_ and waits only for its lateness bound.
  void closeOutsideWindow()
  {
    while (!holes_.empty() && holes_.front().last < received_ && received_ - holes_.front().last > reorderWindow_)
      closeFront();
  }

  void closeFront()
  {
    const Hole hole = holes_.front();
    holes_.pop_front();
    const std::uint64_t n = hole.last - hole.first + 1;
    counts_.missing += n;
    record({source_, hole.epoch, hole.first, hole.last, StreamGapReason::Missing, true, n});
    accounted_ = std::max(accounted_, hole.last);
    accounted_ = highestContiguous();
  }

  void record(const StreamGap & gap)
  {
    ++counts_.gaps;
    if (records_.size() >= recordCapacity_) {
      ++counts_.recordsDropped;
      return;
    }
    records_.push_back(gap);
  }

  const std::size_t reorderWindow_;
  const std::int64_t latenessNs_;
  const std::size_t recordCapacity_;
  bool active_ = false;
  StreamSourceInstance source_{};
  std::uint32_t epoch_ = 0;
  std::uint64_t accounted_ = 0;  // every sequence at or below is processed or closed
  std::uint64_t received_ = 0;   // highest sequence received from the current source
  std::uint64_t announced_ = 0;  // highest sequence the current source announced
  bool endOfStream_ = false;
  std::deque<Hole> holes_;  // disjoint and ascending, all above accounted_
  std::deque<StreamSourceInstance> retired_;
  std::optional<Announcement> pending_;
  std::deque<StreamGap> records_;
  StreamLedgerCounts counts_;
};
}  // namespace fast_lio_interfaces
