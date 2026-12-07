#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <future>
#include <gtest/gtest.h>
#include <mutex>
#include <utility>
#include <vector>

#include "delayed_map_insertion.hpp"
#include "ivox/ivox.hpp"
#include "laser_mapping_test_hooks.hpp"
#include "laser_mapping_test_types.hpp"

extern lio_ivox::IVox<PointType> ikdtree;
extern PointCloudXYZI::Ptr feats_down_body;
extern fast_lio::DelayedMapInsertion<PointVector, fast_lio::MapInsertProvenance> map_insert_pending;
extern bool async_map_en;
extern int feats_down_size;
extern void startMapWorker();
extern void stopMapWorker();
extern void dispatchMapAdd(PointVector &, PointVector &);
extern bool rebuildLocalMapStorage(int &, std::uint64_t, bool * = nullptr);

namespace
{
PointVector pointAt(float x)
{
  PointType point{};
  point.x = x;
  return PointVector{point};
}

// The map as every case starts it: one original point at x = 1, a one-point scan at
// x = 50 to rebuild from, and no delayed batch left over from an earlier case.
void prepareMap(bool asyncMap)
{
  async_map_en = asyncMap;
  map_insert_pending.reset();
  ikdtree.Init(0.5f, 26, 50, 100);
  auto original = pointAt(1.0f);
  ikdtree.Build(original);
  feats_down_body->points = pointAt(50.0f);
}

// Stages `delayScans` scans' batches at x = firstX, firstX + 1, ...; each waits for
// its turn, so none comes out.
void stageHeldBatches(float firstX, int delayScans)
{
  for (int scan = 0; scan < delayScans; ++scan) {
    EXPECT_FALSE(map_insert_pending.stage(pointAt(firstX + static_cast<float>(scan)), {}, delayScans).has_value())
      << "scan " << scan;
  }
}

// After a reset: only the scan at x = 50 is in the map, nothing is pending, and the
// first batch staged afterwards is the first to come out (at once when there is no
// delay), so neither the discarded delayed batches nor an in-flight one resurfaces.
void expectRebuiltWithoutOldHistory(int delayScans)
{
  EXPECT_EQ(ikdtree.size(), 1);
  EXPECT_EQ(map_insert_pending.pendingSize(), 0u);
  PointVector nearest;
  std::vector<float> distances;
  const auto rebuilt = pointAt(50.0f);
  ikdtree.Nearest_Search(rebuilt.front(), 1, nearest, distances);
  ASSERT_EQ(nearest.size(), 1u);
  EXPECT_EQ(nearest.front().x, 50.0f);
  stageHeldBatches(60.0f, delayScans);
  const auto next = map_insert_pending.stage(pointAt(70.0f), {}, delayScans);
  ASSERT_TRUE(next.has_value());
  ASSERT_EQ(next->first.size(), 1u);
  EXPECT_EQ(next->first.front().x, delayScans > 0 ? 60.0f : 70.0f);
}

// A reset while the real worker is inserting a batch blocks until that batch is in the
// map, and only then discards the delayed batches and rebuilds.
void expectResetWaitsForTheWorker(int delayScans)
{
  using namespace std::chrono_literals;
  std::mutex mutex;
  std::condition_variable cv;
  bool entered = false;
  bool release = false;
  std::promise<void> resetEntered;
  std::atomic<bool> discarded{false};
  prepareMap(true);
  feats_down_size = 1;
  stageHeldBatches(20.0f, delayScans);
  ASSERT_EQ(map_insert_pending.pendingSize(), static_cast<std::size_t>(delayScans));

  fast_lio_test::beforeMapAdd = [&] {
    std::unique_lock<std::mutex> lock(mutex);
    entered = true;
    cv.notify_all();
    cv.wait(lock, [&] { return release; });
  };
  fast_lio_test::beforeResetJoin = [&] {
    resetEntered.set_value();
  };
  fast_lio_test::afterPendingReset = [&] {
    discarded.store(true);
  };
  startMapWorker();
  auto inFlight = pointAt(30.0f);
  PointVector direct;
  dispatchMapAdd(inFlight, direct);
  bool workerEntered;
  {
    std::unique_lock<std::mutex> lock(mutex);
    workerEntered = cv.wait_for(lock, 5s, [&] { return entered; });
  }
  auto reset = std::async(std::launch::async, [&] {
    int before = 0;
    const bool kept = rebuildLocalMapStorage(before, 0);  // fixture cloud: no staging scan
    return std::make_pair(before, kept);
  });
  const auto resetArrived = resetEntered.get_future().wait_for(5s);
  const auto resetWhileBlocked = reset.wait_for(0ms);
  const bool discardedWhileBlocked = discarded.load();
  // Always release and join before assertions can abort the fixture.
  {
    std::lock_guard<std::mutex> lock(mutex);
    release = true;
  }
  cv.notify_all();
  const auto result = reset.get();
  stopMapWorker();
  fast_lio_test::beforeMapAdd = {};
  fast_lio_test::beforeResetJoin = {};
  fast_lio_test::afterPendingReset = {};

  ASSERT_TRUE(workerEntered);
  EXPECT_EQ(resetArrived, std::future_status::ready);
  EXPECT_EQ(resetWhileBlocked, std::future_status::timeout);
  EXPECT_FALSE(discardedWhileBlocked);
  EXPECT_TRUE(discarded.load());
  EXPECT_EQ(result.first, 2);  // original + completed real worker batch, before reset
  EXPECT_FALSE(result.second);
  expectRebuiltWithoutOldHistory(delayScans);
}

TEST(AsyncMapReset, RealWorkerMustFinishBeforeDiscardingDelayedHistory)
{
  expectResetWaitsForTheWorker(1);
}

TEST(AsyncMapReset, WithNoDelayTheResetStillWaitsForTheInFlightBatch)
{
  expectResetWaitsForTheWorker(0);
}

TEST(AsyncMapReset, EveryBatchOfAMultiScanDelayIsDiscarded)
{
  expectResetWaitsForTheWorker(3);
}

// The reach deletion staged with the batch the worker is inserting runs with that batch, before the reset that waits
// for it, and the reset forgets the centre it was staged from: the first request after it looks at the whole map.
TEST(AsyncMapReset, TheDeletionStagedWithAnInFlightBatchRunsBeforeTheResetForgetsItsCentre)
{
  using namespace std::chrono_literals;
  std::mutex mutex;
  std::condition_variable cv;
  bool entered = false;
  bool release = false;
  prepareMap(true);
  feats_down_size = 1;
  fast_lio_test::beforeMapAdd = [&] {
    std::unique_lock<std::mutex> lock(mutex);
    entered = true;
    cv.notify_all();
    cv.wait(lock, [&] { return release; });
  };
  startMapWorker();
  // The scan at x = 30 writes with its request from there: the original point at x = 1 is out of a 10 m reach.
  ikdtree.stageReach(Eigen::Vector3d(30.0, 0.0, 0.0), 10.0);
  auto inFlight = pointAt(30.0f);
  PointVector direct;
  dispatchMapAdd(inFlight, direct);
  bool workerEntered;
  {
    std::unique_lock<std::mutex> lock(mutex);
    workerEntered = cv.wait_for(lock, 5s, [&] { return entered; });
  }
  std::promise<void> resetEntered;
  fast_lio_test::beforeResetJoin = [&] {
    resetEntered.set_value();
  };
  auto reset = std::async(std::launch::async, [&] {
    int before = 0;
    rebuildLocalMapStorage(before, 0);  // fixture cloud: no staging scan
    return before;
  });
  const auto resetArrived = resetEntered.get_future().wait_for(5s);
  const auto resetWhileBlocked = reset.wait_for(0ms);
  // Always release and join before assertions can abort the fixture.
  {
    std::lock_guard<std::mutex> lock(mutex);
    release = true;
  }
  cv.notify_all();
  const int before = reset.get();
  stopMapWorker();
  fast_lio_test::beforeMapAdd = {};
  fast_lio_test::beforeResetJoin = {};

  ASSERT_TRUE(workerEntered);
  EXPECT_EQ(resetArrived, std::future_status::ready);
  EXPECT_EQ(resetWhileBlocked, std::future_status::timeout);
  EXPECT_EQ(before, 1) << "the in-flight point alone: its deletion took the original point before the reset";
  EXPECT_EQ(ikdtree.size(), 1);  // the rebuild scan at x = 50
  EXPECT_EQ(ikdtree.applyStagedReach(), 0u) << "the reset leaves no request behind";
  // From the centre staged before the reset, with no travel since: the request looks at the whole map.
  ikdtree.stageReach(Eigen::Vector3d(30.0, 0.0, 0.0), 5.0);
  EXPECT_EQ(ikdtree.applyStagedReach(), 1u);
  EXPECT_EQ(ikdtree.size(), 0);
}

// FLIO_ASYNC_MAP=0: map_incremental inserts on the scan thread, so there is no worker to
// wait for; the reset still discards the delayed batches before it rebuilds.
void expectResetWithoutTheWorker(int delayScans)
{
  prepareMap(false);
  feats_down_size = 1;
  stageHeldBatches(20.0f, delayScans);
  ASSERT_EQ(map_insert_pending.pendingSize(), static_cast<std::size_t>(delayScans));

  bool resetEntered = false;
  std::size_t pendingAtDiscard = 1;
  fast_lio_test::beforeResetJoin = [&] {
    resetEntered = true;
  };
  fast_lio_test::afterPendingReset = [&] {
    pendingAtDiscard = map_insert_pending.pendingSize();
  };
  int before = 0;
  const bool kept = rebuildLocalMapStorage(before, 0);  // fixture cloud: no staging scan
  fast_lio_test::beforeResetJoin = {};
  fast_lio_test::afterPendingReset = {};

  EXPECT_TRUE(resetEntered);
  EXPECT_EQ(pendingAtDiscard, 0u);
  EXPECT_EQ(before, 1);  // the original point only: nothing was in flight
  EXPECT_FALSE(kept);
  expectRebuiltWithoutOldHistory(delayScans);
}

TEST(AsyncMapReset, WithoutTheWorkerTheResetDiscardsDelayedHistoryAndRebuilds)
{
  expectResetWithoutTheWorker(1);
}

TEST(AsyncMapReset, WithoutTheWorkerOrADelayTheResetStillRebuilds)
{
  expectResetWithoutTheWorker(0);
}

TEST(AsyncMapReset, WithoutTheWorkerEveryBatchOfAMultiScanDelayIsDiscarded)
{
  expectResetWithoutTheWorker(3);
}

TEST(AsyncMapReset, RetainedPinnedPriorReportsZeroAndNonzeroSeedAdmission)
{
  async_map_en = false;
  map_insert_pending.reset();
  ikdtree.clear();
  ikdtree = lio_ivox::IVox<PointType>();
  ikdtree.Init(0.5f, 26, 50, 100);
  ikdtree.set_downsample_param(0.1f);
  ASSERT_TRUE(ikdtree.enablePointIdentity());

  auto prior = pointAt(1.0f);
  ASSERT_EQ(ikdtree.AddPinnedPoints(prior), 1);
  ASSERT_EQ(ikdtree.pinnedVoxels(), 1u);

  // Recovery seed landing entirely in an occupied pinned fine cell: 0 admitted, key immediately retired.
  feats_down_body->points = pointAt(1.0f);
  feats_down_size = 1;
  int before = 0;
  bool admitted = true;
  EXPECT_TRUE(rebuildLocalMapStorage(before, 5, &admitted));
  EXPECT_FALSE(admitted);
  std::vector<fast_lio::WritePoseKey> retired;
  ikdtree.takeRetiredWritePoses(retired);
  ASSERT_EQ(retired.size(), 1u);
  EXPECT_EQ(retired.front().frame_seq, 5u);
  EXPECT_EQ(retired.front().generation, ikdtree.mapGeneration());
  EXPECT_EQ(retired.front().origin, fast_lio::MapPointOrigin::kScanSeed);

  // Recovery seed over the same pinned prior with at least one unoccupied fine cell: admitted == true.
  feats_down_body->points = pointAt(50.0f);
  feats_down_size = 1;
  admitted = false;
  EXPECT_TRUE(rebuildLocalMapStorage(before, 6, &admitted));
  EXPECT_TRUE(admitted);
  retired.clear();
  ikdtree.takeRetiredWritePoses(retired);
  EXPECT_TRUE(retired.empty());
}
}  // namespace
