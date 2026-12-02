// Behaviour of one consumer's complete-sequence ledger and of the depth a source contract implies
// (fast_lio_interfaces/sequence_ledger.hpp, stream_contract.hpp). Time is the caller's: every
// call passes it, so no case depends on how fast the machine runs.

#include <cstdint>
#include <fast_lio_interfaces/sequence_ledger.hpp>
#include <fast_lio_interfaces/stream_contract.hpp>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using fast_lio_interfaces::SequenceLedger;
using fast_lio_interfaces::StreamAdmission;
using fast_lio_interfaces::StreamGap;
using fast_lio_interfaces::StreamGapReason;
using fast_lio_interfaces::StreamSourceInstance;

constexpr std::size_t kWindow = 4;
constexpr std::int64_t kLatenessNs = 1000;
constexpr std::int64_t kRetentionNs = 3000;
constexpr std::size_t kRecords = 16;

StreamSourceInstance source(std::uint8_t tag)
{
  StreamSourceInstance id{};
  id[0] = tag;
  id[15] = 0x5a;
  return id;
}

SequenceLedger ledger()
{
  return SequenceLedger(kWindow, kLatenessNs, kRetentionNs, kRecords);
}

void feed(SequenceLedger & l, const StreamSourceInstance & s, std::uint64_t first, std::uint64_t last, std::int64_t now)
{
  for (std::uint64_t q = first; q <= last; ++q)
    ASSERT_EQ(l.observe(s, 0, q, now), StreamAdmission::Process) << q;
}

TEST(SequenceLedger, ContiguousSequenceHasNoGap)
{
  auto l = ledger();
  feed(l, source(1), 1, 50, 0);
  EXPECT_EQ(l.highestContiguous(), 50U);
  EXPECT_EQ(l.counts().processed, 50U);
  EXPECT_EQ(l.counts().gaps, 0U);
  EXPECT_TRUE(l.takeGaps().empty());
}

TEST(SequenceLedger, MissingSequenceClosesAtItsLatenessBound)
{
  auto l = ledger();
  feed(l, source(1), 1, 3, 0);
  ASSERT_EQ(l.observe(source(1), 0, 6, 10), StreamAdmission::Process);
  // Not reported while 4 and 5 may still arrive.
  EXPECT_TRUE(l.takeGaps().empty());
  EXPECT_EQ(l.pendingCount(), 2U);
  EXPECT_EQ(l.highestContiguous(), 3U);
  l.expire(10 + kLatenessNs - 1);
  EXPECT_TRUE(l.takeGaps().empty());
  l.expire(10 + kLatenessNs);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].firstSequence, 4U);
  EXPECT_EQ(gaps[0].lastSequence, 5U);
  EXPECT_EQ(gaps[0].reason, StreamGapReason::Missing);
  EXPECT_TRUE(gaps[0].countKnown);
  EXPECT_EQ(gaps[0].count, 2U);
  EXPECT_EQ(l.counts().missing, 2U);
  EXPECT_EQ(l.highestContiguous(), 6U);
}

TEST(SequenceLedger, ReorderedSampleWithinTheBoundIsProcessedOnce)
{
  auto l = ledger();
  feed(l, source(1), 1, 2, 0);
  ASSERT_EQ(l.observe(source(1), 0, 4, 0), StreamAdmission::Process);
  ASSERT_EQ(l.observe(source(1), 0, 3, 5), StreamAdmission::Process);
  EXPECT_EQ(l.counts().lateFills, 1U);
  EXPECT_EQ(l.highestContiguous(), 4U);
  // The same sequence again is not processed twice.
  EXPECT_EQ(l.observe(source(1), 0, 3, 6), StreamAdmission::Duplicate);
  EXPECT_EQ(l.observe(source(1), 0, 4, 6), StreamAdmission::Duplicate);
  EXPECT_EQ(l.counts().duplicates, 2U);
  l.expire(10 * kLatenessNs);
  EXPECT_TRUE(l.takeGaps().empty());
  EXPECT_EQ(l.counts().processed, 4U);
}

TEST(SequenceLedger, FirstSampleAtOrPastTheDeadlineCannotFillAnExpiredGap)
{
  auto l = ledger();
  feed(l, source(1), 1, 1, 0);
  ASSERT_EQ(l.observe(source(1), 0, 3, 10), StreamAdmission::Process);
  EXPECT_EQ(l.observe(source(1), 0, 2, 10 + kLatenessNs), StreamAdmission::LateAfterGap);
  l.progress(source(1), 0, 4, 0, true, 10 + kLatenessNs);
  EXPECT_EQ(l.observe(source(1), 0, 4, 11 + kLatenessNs + kRetentionNs), StreamAdmission::LateAfterGap);
  EXPECT_EQ(l.counts().missing, 2U);
  EXPECT_EQ(l.counts().lateAfterGap, 2U);
  EXPECT_EQ(l.counts().processed, 2U);
}

TEST(SequenceLedger, ZeroLatenessClosesANewGapImmediately)
{
  SequenceLedger l(kWindow, 0, 0, kRecords);
  l.progress(source(1), 0, 3, 0, false, 0);
  feed(l, source(1), 1, 1, 0);
  EXPECT_EQ(l.counts().missing, 2U);
  EXPECT_EQ(l.observe(source(1), 0, 2, 0), StreamAdmission::LateAfterGap);
  ASSERT_EQ(l.observe(source(1), 0, 5, 0), StreamAdmission::Process);
  EXPECT_EQ(l.counts().missing, 3U);
  EXPECT_EQ(l.observe(source(1), 0, 4, 0), StreamAdmission::LateAfterGap);
}

TEST(SequenceLedger, MissingSequenceClosesOnceTheReorderWindowHasPassed)
{
  auto l = ledger();
  feed(l, source(1), 1, 1, 0);
  ASSERT_EQ(l.observe(source(1), 0, 3, 0), StreamAdmission::Process);
  feed(l, source(1), 4, 2 + kWindow, 0);
  EXPECT_TRUE(l.takeGaps().empty());
  feed(l, source(1), 3 + kWindow, 3 + kWindow, 0);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].firstSequence, 2U);
  EXPECT_EQ(gaps[0].lastSequence, 2U);
  // Closed this far below the newest, the range is not remembered: a sample there counts as a duplicate.
  EXPECT_EQ(l.observe(source(1), 0, 2, 1), StreamAdmission::Duplicate);
}

TEST(SequenceLedger, LateSampleIsToldApartWithinTheWindowAndCountsAsDuplicateBeyondIt)
{
  auto l = ledger();
  feed(l, source(1), 1, 1, 0);
  ASSERT_EQ(l.observe(source(1), 0, 3, 0), StreamAdmission::Process);
  l.expire(kLatenessNs);
  ASSERT_EQ(l.takeGaps().size(), 1U);
  EXPECT_EQ(l.observe(source(1), 0, 2, kLatenessNs), StreamAdmission::LateAfterGap);
  feed(l, source(1), 4, 2 + kWindow, kLatenessNs);
  EXPECT_EQ(l.observe(source(1), 0, 2, kLatenessNs), StreamAdmission::LateAfterGap);
  feed(l, source(1), 3 + kWindow, 3 + kWindow, kLatenessNs);
  EXPECT_EQ(l.observe(source(1), 0, 2, kLatenessNs), StreamAdmission::Duplicate);
  EXPECT_EQ(l.counts().lateAfterGap, 2U);
  EXPECT_EQ(l.counts().duplicates, 1U);
  EXPECT_EQ(l.counts().missing, 1U);
  EXPECT_EQ(l.counts().processed, 3U + kWindow - 1U);
}

TEST(SequenceLedger, ProducerRestartRetiresTheOldInstance)
{
  auto l = ledger();
  feed(l, source(1), 1, 5, 0);
  ASSERT_EQ(l.observe(source(1), 0, 8, 0), StreamAdmission::Process);
  // A new instance counts from 1 again; nothing of the old count carries over.
  ASSERT_EQ(l.observe(source(2), 0, 1, 1), StreamAdmission::Process);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 2U);
  EXPECT_EQ(gaps[0].source, source(1));
  EXPECT_EQ(gaps[0].firstSequence, 6U);
  EXPECT_EQ(gaps[0].lastSequence, 7U);
  // The old instance never said where it ended, so its tail size is unknown.
  EXPECT_EQ(gaps[1].reason, StreamGapReason::TailUnconfirmed);
  EXPECT_FALSE(gaps[1].countKnown);
  EXPECT_EQ(gaps[1].firstSequence, 9U);
  EXPECT_EQ(l.counts().unknownTails, 1U);
  EXPECT_EQ(l.counts().sources, 2U);
  EXPECT_EQ(l.highestContiguous(), 1U);
  // An in-flight sample of the retired instance is not processed.
  EXPECT_EQ(l.observe(source(1), 0, 9, 2), StreamAdmission::Stale);
  EXPECT_EQ(l.source(), source(2));
}

TEST(SequenceLedger, AnnouncedEndOfStreamLeavesNoUnknownTail)
{
  auto l = ledger();
  feed(l, source(1), 1, 5, 0);
  l.progress(source(1), 0, 5, 0, true, 1);
  ASSERT_EQ(l.observe(source(2), 0, 1, 2), StreamAdmission::Process);
  EXPECT_TRUE(l.takeGaps().empty());
  EXPECT_EQ(l.counts().unknownTails, 0U);
}

TEST(SequenceLedger, LostTailIsFoundFromTheProducerProgress)
{
  auto l = ledger();
  feed(l, source(1), 1, 5, 0);
  // The last three samples never arrive; only the cumulative progress says they existed.
  l.progress(source(1), 0, 8, 0, true, 100);
  // An announcement may overtake its samples, so its gap waits for the retention, not the lateness bound.
  l.expire(100 + kRetentionNs - 1);
  EXPECT_TRUE(l.takeGaps().empty());
  l.expire(100 + kRetentionNs);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].firstSequence, 6U);
  EXPECT_EQ(gaps[0].lastSequence, 8U);
  EXPECT_EQ(gaps[0].count, 3U);
  EXPECT_TRUE(l.endOfStream());
  EXPECT_EQ(l.highestContiguous(), 8U);
}

TEST(SequenceLedger, AnnouncedSequenceArrivingWithinTheRetentionIsProcessed)
{
  auto l = ledger();
  feed(l, source(1), 1, 5, 0);
  l.progress(source(1), 0, 8, 0, true, 100);
  feed(l, source(1), 6, 8, 100 + kRetentionNs - 1);
  l.expire(10 * kRetentionNs);
  EXPECT_TRUE(l.takeGaps().empty());
  EXPECT_EQ(l.counts().processed, 8U);
  EXPECT_EQ(l.counts().lateAfterGap, 0U);
  EXPECT_EQ(l.highestContiguous(), 8U);
}

TEST(SequenceLedger, AnnouncedSequenceArrivingAfterTheRetentionIsLateAfterItsGap)
{
  auto l = ledger();
  feed(l, source(1), 1, 5, 0);
  l.progress(source(1), 0, 8, 0, false, 100);
  l.expire(100 + kRetentionNs);
  ASSERT_EQ(l.takeGaps().size(), 1U);
  EXPECT_EQ(l.observe(source(1), 0, 7, 100 + kRetentionNs), StreamAdmission::LateAfterGap);
  EXPECT_EQ(l.counts().lateAfterGap, 1U);
  EXPECT_EQ(l.counts().missing, 3U);
  EXPECT_EQ(l.counts().processed, 5U);
  EXPECT_EQ(l.counts().duplicates, 0U);
  EXPECT_EQ(l.highestContiguous(), 8U);
  EXPECT_EQ(l.observe(source(1), 0, 9, 100 + kRetentionNs), StreamAdmission::Process);
  EXPECT_EQ(l.observe(source(1), 0, 6, 100 + kRetentionNs), StreamAdmission::LateAfterGap);
}

TEST(SequenceLedger, ReorderedArrivalKeepsEachGapsOwnClosingTime)
{
  auto l = ledger();
  feed(l, source(1), 1, 3, 0);
  ASSERT_EQ(l.observe(source(1), 0, 5, 10), StreamAdmission::Process);
  l.progress(source(1), 0, 9, 0, false, 20);
  // A reentrant group hands 8 over first; the announced gap it splits keeps its closing time.
  ASSERT_EQ(l.observe(source(1), 0, 8, 30), StreamAdmission::Process);
  l.expire(10 + kLatenessNs);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].firstSequence, 4U);
  EXPECT_EQ(gaps[0].lastSequence, 4U);
  feed(l, source(1), 6, 7, 20 + kRetentionNs - 1);
  feed(l, source(1), 9, 9, 20 + kRetentionNs - 1);
  l.expire(10 * kRetentionNs);
  EXPECT_TRUE(l.takeGaps().empty());
  EXPECT_EQ(l.counts().lateFills, 2U);
  EXPECT_EQ(l.counts().missing, 1U);
  EXPECT_EQ(l.counts().processed, 8U);
  EXPECT_EQ(l.highestContiguous(), 9U);
}

TEST(SequenceLedger, NewerSamplesBeyondTheWindowCloseAnAnnouncedGapBeforeItsRetention)
{
  auto l = ledger();
  feed(l, source(1), 1, 5, 0);
  l.progress(source(1), 0, 8, 0, false, 0);
  feed(l, source(1), 9, 8 + kWindow, 1);
  EXPECT_TRUE(l.takeGaps().empty());
  feed(l, source(1), 9 + kWindow, 9 + kWindow, 1);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].firstSequence, 6U);
  EXPECT_EQ(gaps[0].lastSequence, 8U);
}

TEST(SequenceLedger, AHigherGapMayCloseBeforeALowerOne)
{
  auto l = ledger();
  feed(l, source(1), 1, 2, 0);
  l.progress(source(1), 0, 4, 0, false, 0);
  ASSERT_EQ(l.observe(source(1), 0, 7, 0), StreamAdmission::Process);
  l.expire(kLatenessNs);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].firstSequence, 5U);
  EXPECT_EQ(gaps[0].lastSequence, 6U);
  // The announced gap below is still open, so nothing above it is contiguous yet.
  EXPECT_EQ(l.highestContiguous(), 2U);
  feed(l, source(1), 3, 4, kLatenessNs);
  EXPECT_EQ(l.highestContiguous(), 7U);
  EXPECT_EQ(l.observe(source(1), 0, 5, kLatenessNs), StreamAdmission::LateAfterGap);
}

TEST(SequenceLedger, ProgressOvertakingItsSamplesIsNotAGap)
{
  auto l = ledger();
  feed(l, source(1), 1, 5, 0);
  l.progress(source(1), 0, 8, 2, false, 10);
  feed(l, source(1), 6, 8, 20);
  l.expire(10 * kLatenessNs);
  EXPECT_TRUE(l.takeGaps().empty());
  EXPECT_EQ(l.counts().lateFills, 0U);
  EXPECT_EQ(l.counts().producerPublishFailures, 2U);
  EXPECT_EQ(l.highestContiguous(), 8U);
}

TEST(SequenceLedger, LateJoinerCountsTheUnmatchedPrefixApartFromGaps)
{
  auto l = ledger();
  // A snapshot announced before any sample establishes nothing that could hide a sample.
  l.progress(source(1), 0, 40, 0, false, 0);
  EXPECT_FALSE(l.hasSource());
  feed(l, source(1), 37, 40, 1);
  EXPECT_EQ(l.counts().unmatchedPrefix, 36U);
  l.expire(10 * kLatenessNs);
  EXPECT_TRUE(l.takeGaps().empty());
  EXPECT_EQ(l.highestContiguous(), 40U);
}

TEST(SequenceLedger, ReorderedProgressPreservesTheCumulativeSnapshotBeforeAndAfterJoining)
{
  auto l = ledger();
  feed(l, source(1), 1, 1, 0);
  l.progress(source(1), 0, 1, 0, true, 0);
  l.progress(source(2), 0, 10, 2, true, 1);
  l.progress(source(2), 0, 8, 0, false, 2);
  EXPECT_EQ(l.source(), source(1));
  feed(l, source(2), 1, 8, 3);
  EXPECT_EQ(l.announced(), 10U);
  EXPECT_EQ(l.counts().producerPublishFailures, 2U);
  EXPECT_TRUE(l.endOfStream());
  l.progress(source(2), 0, 7, 1, false, 4);
  EXPECT_EQ(l.counts().producerPublishFailures, 2U);
  EXPECT_TRUE(l.endOfStream());
  l.expire(3 + kRetentionNs);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].source, source(2));
  EXPECT_EQ(gaps[0].firstSequence, 9U);
  EXPECT_EQ(gaps[0].lastSequence, 10U);
}

TEST(SequenceLedger, NewEpochKeepsCountingTheSameInstance)
{
  auto l = ledger();
  feed(l, source(1), 1, 3, 0);
  ASSERT_EQ(l.observe(source(1), 1, 5, 0), StreamAdmission::Process);
  EXPECT_EQ(l.counts().epochChanges, 1U);
  EXPECT_EQ(l.epoch(), 1U);
  l.expire(kLatenessNs);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].firstSequence, 4U);
  EXPECT_EQ(gaps[0].epoch, 1U);
}

TEST(SequenceLedger, ConsumerOverflowIsAGapOfItsOwnReason)
{
  auto l = ledger();
  feed(l, source(1), 1, 3, 0);
  l.consumerOverflow(source(1), 0, 2);
  const auto gaps = l.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].reason, StreamGapReason::ConsumerOverflow);
  EXPECT_EQ(gaps[0].firstSequence, 2U);
  EXPECT_EQ(l.counts().consumerOverflow, 1U);
  EXPECT_EQ(l.counts().missing, 0U);
}

TEST(SequenceLedger, UnsequencedSampleIsNeverProcessed)
{
  auto l = ledger();
  EXPECT_EQ(l.observe(source(1), 0, 0, 0), StreamAdmission::Stale);
  EXPECT_EQ(l.observe(StreamSourceInstance{}, 0, 1, 0), StreamAdmission::Stale);
  EXPECT_FALSE(l.hasSource());
}

TEST(SequenceLedger, CountsStayExactBeyondTheRetainedRecords)
{
  SequenceLedger l(0, kLatenessNs, kRetentionNs, 2);
  std::uint64_t q = 1;
  for (int i = 0; i < 5; ++i, q += 2)
    ASSERT_EQ(l.observe(source(1), 0, q, 0), StreamAdmission::Process);
  // Four single-sequence holes, each closed by the next sample at window 0; two records kept.
  EXPECT_EQ(l.takeGaps().size(), 2U);
  EXPECT_EQ(l.counts().gaps, 4U);
  EXPECT_EQ(l.counts().missing, 4U);
  EXPECT_EQ(l.counts().recordsDropped, 2U);
}

TEST(SequenceLedger, TwoConsumersAccountIndependently)
{
  auto fast = ledger();
  auto slow = ledger();
  feed(fast, source(1), 1, 10, 0);
  feed(slow, source(1), 1, 3, 0);
  ASSERT_EQ(slow.observe(source(1), 0, 10, 0), StreamAdmission::Process);
  slow.expire(kLatenessNs);
  EXPECT_TRUE(fast.takeGaps().empty());
  const auto gaps = slow.takeGaps();
  ASSERT_EQ(gaps.size(), 1U);
  EXPECT_EQ(gaps[0].count, 6U);
  EXPECT_EQ(fast.highestContiguous(), 10U);
}

using fast_lio_interfaces::deriveStreamDepth;
using fast_lio_interfaces::StreamContractTerms;

StreamContractTerms terms(double rate, std::int64_t burst, double latenessMs)
{
  StreamContractTerms t;
  t.rateMaxHz = rate;
  t.burst = burst;
  t.latenessMs = latenessMs;
  return t;
}

TEST(StreamContract, DepthCoversTheBurstAndEverySampleOfTheRetention)
{
  auto t = terms(200.0, 1, 7151.0);
  const auto withoutBound = deriveStreamDepth("imu", t);
  EXPECT_FALSE(withoutBound.consumerBoundProven);
  EXPECT_EQ(withoutBound.depth, 1U + 1431U);  // ceil(200 * 7.151) = ceil(1430.2)
  t.consumerServiceBoundMs = 2141.94;
  const auto withBound = deriveStreamDepth("imu", t);
  EXPECT_TRUE(withBound.consumerBoundProven);
  EXPECT_EQ(withBound.depth, 1U + 1859U);  // ceil(200 * 9.29294) = ceil(1858.588)
  EXPECT_EQ(withBound.latenessNs(), 7151000000LL);
  EXPECT_EQ(withBound.retentionNs(), 9292940000LL);
  EXPECT_EQ(withoutBound.retentionNs(), 7151000000LL);
}

TEST(StreamContract, ProgressHistoryCoversOneExitingProducerWithinTheServiceBound)
{
  auto t = terms(200.0, 1, 7151.0);
  // One period slot, the record delivered late and the end record.
  EXPECT_EQ(deriveStreamDepth("imu", t).progressUnreadOnExit(), 3U);
  t.consumerServiceBoundMs = 2141.94;
  EXPECT_EQ(deriveStreamDepth("imu", t).progressUnreadOnExit(), 6U);
  t.consumerServiceBoundMs = 2000.0;
  EXPECT_EQ(deriveStreamDepth("imu", t).progressUnreadOnExit(), 5U);
}

TEST(StreamContract, WholeSampleCountsGainNothingFromRounding)
{
  EXPECT_EQ(deriveStreamDepth("gnss", terms(10.0, 1, 100.0)).depth, 2U);
  EXPECT_EQ(deriveStreamDepth("gnss", terms(10.0, 1, 700.0)).depth, 8U);
  EXPECT_EQ(deriveStreamDepth("lidar", terms(10.0, 2, 0.0)).depth, 2U);
}

TEST(StreamContract, MissingSourceTermRefusesAndNamesIt)
{
  StreamContractTerms t = terms(50.0, 1, 1.0);
  t.latenessMs.reset();
  try {
    deriveStreamDepth("wheel_twist_cov", t);
    FAIL() << "a stream without lateness was sized";
  } catch (const std::invalid_argument & error) {
    EXPECT_NE(std::string(error.what()).find("stream_contract.wheel_twist_cov.lateness_ms"), std::string::npos)
      << error.what();
  }
  t = terms(50.0, 1, 1.0);
  t.rateMaxHz.reset();
  EXPECT_THROW(deriveStreamDepth("wheel_twist", t), std::invalid_argument);
  t = terms(50.0, 1, 1.0);
  t.burst.reset();
  EXPECT_THROW(deriveStreamDepth("wheel_twist", t), std::invalid_argument);
}

TEST(StreamContract, InvalidTermsRefuse)
{
  EXPECT_THROW(deriveStreamDepth("imu", terms(0.0, 1, 1.0)), std::invalid_argument);
  EXPECT_THROW(deriveStreamDepth("imu", terms(200.0, 0, 1.0)), std::invalid_argument);
  EXPECT_THROW(deriveStreamDepth("imu", terms(200.0, 1, -1.0)), std::invalid_argument);
  auto t = terms(200.0, 1, 1.0);
  t.consumerServiceBoundMs = -5.0;
  EXPECT_THROW(deriveStreamDepth("imu", t), std::invalid_argument);
  EXPECT_THROW(deriveStreamDepth("imu", terms(1e12, 1, 1e12)), std::invalid_argument);
  // A rate this low keeps the data depth small, but the service bound still sizes the progress history.
  t = terms(1e-9, 1, 0.0);
  t.consumerServiceBoundMs = 1e13;
  try {
    deriveStreamDepth("imu", t);
    FAIL() << "a progress history beyond the middleware's limit was sized";
  } catch (const std::invalid_argument & error) {
    EXPECT_NE(std::string(error.what()).find(fast_lio_interfaces::kConsumerServiceBoundKey), std::string::npos)
      << error.what();
  }
}
}  // namespace
