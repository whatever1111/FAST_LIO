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
#include <iterator>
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
  Process,       // first receipt of this sequence: hand the payload to the consumer
  Duplicate,     // already processed, or closed as missing further below the newest than the reorder window: skip it
  LateAfterGap,  // arrived after its gap had closed as missing: counted on its own, skip it
  Stale,         // from a producer instance this consumer has retired, or unsequenced: skip it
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
  std::uint64_t lateAfterGap = 0;  // arrived after their gap had closed: still counted in missing, never processed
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
  // Each gap's closing time is fixed when the gap opens:
  // reorderWindow: newer sequences that may arrive past a missing one before it closes, whichever
  //   way it opened.
  // latenessNs: how long a sequence that a newer sample showed missing may still arrive: L_src.
  //   One writer's samples reach a mutually exclusive callback group in order, but a reentrant
  //   group's threads, or a relay, may hand them over reordered.
  // retentionNs: how long a sequence that only the producer's progress announced may still arrive.
  //   The announcement travels on its own topic and may overtake samples still in flight or queued
  //   at this consumer, so it is T_ret = L_src + the consumer's service bound, the horizon its
  //   history depth covers (L_src alone where that bound is not proven). A newer sample arriving
  //   later does not shorten it.
  // recordCapacity: closed gap records retained until takeGaps().
  SequenceLedger(std::size_t reorderWindow,
                 std::int64_t latenessNs,
                 std::int64_t retentionNs,
                 std::size_t recordCapacity)
      : reorderWindow_(reorderWindow),
        latenessNs_(latenessNs),
        retentionNs_(retentionNs),
        recordCapacity_(recordCapacity)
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
      ++counts_.processed;
      return StreamAdmission::Process;
    }
    if (epoch != epoch_) {
      ++counts_.epochChanges;
      epoch_ = epoch;
    }
    expire(nowNs);
    const std::uint64_t known = std::max(received_, announced_);
    if (sequence > known) {
      if (sequence > known + 1)
        holes_.push_back({known + 1, sequence - 1, nowNs + latenessNs_, epoch});
      received_ = sequence;
      ++counts_.processed;
    } else if (fill(sequence)) {
      if (sequence < received_)
        ++counts_.lateFills;
      received_ = std::max(received_, sequence);
      ++counts_.processed;
    } else if (closedAsMissing(sequence)) {
      ++counts_.lateAfterGap;
      return StreamAdmission::LateAfterGap;
    } else {
      ++counts_.duplicates;
      return StreamAdmission::Duplicate;
    }
    closeOutsideWindow();
    if (latenessNs_ == 0)
      expire(nowNs);  // A gap opened by this sample is already due.
    return StreamAdmission::Process;
  }

  // The producer's cumulative snapshot. It may overtake samples still in flight or queued here, so
  // an announced but unreceived sequence becomes missing only after the retention horizon.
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
      if (pending_ && pending_->source == source) {
        pending_->last = std::max(pending_->last, last);
        pending_->publishFailures = std::max(pending_->publishFailures, publishFailures);
        pending_->endOfStream = pending_->endOfStream || endOfStream;
      } else {
        pending_ = Announcement{source, last, publishFailures, endOfStream};
      }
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

  void expire(std::int64_t nowNs) { expireAndGetNextDeadline(nowNs); }

  // Closes due gaps in any order and returns the earliest deadline still outstanding.
  std::optional<std::int64_t> expireAndGetNextDeadline(std::int64_t nowNs)
  {
    std::optional<std::int64_t> next;
    for (auto it = holes_.begin(); it != holes_.end();) {
      if (nowNs >= it->closeAtNs) {
        it = close(it);
      } else {
        if (!next || it->closeAtNs < *next)
          next = it->closeAtNs;
        ++it;
      }
    }
    return next;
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
  // Every sequence at or below this one is processed or closed as a gap. With no gap open, every
  // sequence above received_ up to the highest closed one was announced and has closed.
  std::uint64_t highestContiguous() const
  {
    return holes_.empty() ? std::max(received_, closedThrough_) : holes_.front().first - 1;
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
    std::int64_t closeAtNs;  // fixed when the gap opens
    std::uint32_t epoch;
  };
  struct Range
  {
    std::uint64_t first, last;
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
    received_ = sequence;
    announced_ = 0;
    closedThrough_ = 0;
    closed_.clear();
    endOfStream_ = false;
    if (pending_ && pending_->source == source) {
      announce(epoch, pending_->last, pending_->publishFailures, pending_->endOfStream, nowNs);
      expire(nowNs);
    }
    pending_.reset();
  }

  // Everything still missing from the replaced instance closes now: nothing more can come.
  void retire()
  {
    while (!holes_.empty())
      close(holes_.begin());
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
      holes_.push_back({known + 1, last, nowNs + retentionNs_, epoch});
    announced_ = std::max(announced_, last);
    counts_.producerPublishFailures = std::max(counts_.producerPublishFailures, publishFailures);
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
        Hole upper{sequence + 1, it->last, it->closeAtNs, it->epoch};
        it->last = sequence - 1;
        holes_.insert(it + 1, upper);
      }
      return true;
    }
    return false;
  }

  // More than the reorder window below the newest received sequence.
  bool outsideWindow(std::uint64_t last) const { return last < received_ && received_ - last > reorderWindow_; }

  // A gap that newer samples passed by more than the reorder window closes now, however it opened,
  // and a closed range that far below is no longer remembered. An announced tail lies above
  // received_ and waits for its closing time.
  void closeOutsideWindow()
  {
    while (!holes_.empty() && outsideWindow(holes_.front().last))
      close(holes_.begin());
    while (!closed_.empty() && outsideWindow(closed_.front().last))
      closed_.pop_front();
  }

  // Closes one gap as missing; returns the gap after it.
  std::deque<Hole>::iterator close(std::deque<Hole>::iterator it)
  {
    const Hole hole = *it;
    const auto next = holes_.erase(it);
    const std::uint64_t n = hole.last - hole.first + 1;
    counts_.missing += n;
    record({source_, hole.epoch, hole.first, hole.last, StreamGapReason::Missing, true, n});
    closedThrough_ = std::max(closedThrough_, hole.last);
    if (!outsideWindow(hole.last))
      remember({hole.first, hole.last});
    return next;
  }

  // Keeps a closed range, so that a sample arriving in it later is told apart from a duplicate.
  void remember(const Range & range)
  {
    const auto after =
      std::find_if(closed_.begin(), closed_.end(), [&](const Range & r) { return r.first > range.first; });
    const bool joinsBefore = after != closed_.begin() && std::prev(after)->last + 1 == range.first;
    const bool joinsAfter = after != closed_.end() && range.last + 1 == after->first;
    if (joinsBefore && joinsAfter) {
      std::prev(after)->last = after->last;
      closed_.erase(after);
    } else if (joinsBefore) {
      std::prev(after)->last = range.last;
    } else if (joinsAfter) {
      after->first = range.first;
    } else {
      closed_.insert(after, range);
    }
  }

  // Whether a sequence that was neither received nor is still missing closed as missing. Above
  // received_ every sequence was only announced, so it did; below, the remembered ranges tell.
  bool closedAsMissing(std::uint64_t sequence) const
  {
    return sequence > received_ || std::any_of(closed_.begin(), closed_.end(), [&](const Range & r) {
             return sequence >= r.first && sequence <= r.last;
           });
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
  const std::int64_t retentionNs_;
  const std::size_t recordCapacity_;
  bool active_ = false;
  StreamSourceInstance source_{};
  std::uint32_t epoch_ = 0;
  std::uint64_t received_ = 0;       // highest sequence received from the current source
  std::uint64_t announced_ = 0;      // highest sequence the current source announced
  std::uint64_t closedThrough_ = 0;  // highest sequence of the current source closed as missing
  bool endOfStream_ = false;
  std::deque<Hole> holes_;  // disjoint and ascending
  // The current source's Missing ranges above received_, or no further below it than the reorder
  // window: disjoint, ascending, adjacent ones merged. A late sample of one writer can arrive only
  // there; further below only a relay delivers, and a sample there that is no longer missing counts
  // as a duplicate.
  std::deque<Range> closed_;
  std::deque<StreamSourceInstance> retired_;
  std::optional<Announcement> pending_;
  std::deque<StreamGap> records_;
  StreamLedgerCounts counts_;
};
}  // namespace fast_lio_interfaces
