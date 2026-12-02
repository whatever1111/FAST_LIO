// Whether a scan taken while the platform is parked writes to the map.

#include <Eigen/Geometry>

#include <cmath>
#include <gtest/gtest.h>
#include <limits>

#include "parked_map_write.hpp"

namespace
{
const double kCell = 0.3;       // the M20 filter_size_map
const double kRmsRange = 10.0;  // m

fast_lio::ParkedMapWriteInput scanAt(double x, bool anchor_usable, double yaw = 0.0, std::uint32_t generation = 0)
{
  fast_lio::ParkedMapWriteInput in;
  in.pos = Eigen::Vector3d(x, 2.0, 0.5);
  in.rot = Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
  in.scan_rms_range = kRmsRange;
  in.anchor_usable = anchor_usable;
  in.map_cell = kCell;
  in.map_generation = generation;
  return in;
}

// One scan through the gate as the node runs it: decide, and note the write when the scan wrote.
bool scan(fast_lio::ParkedMapWriteState * state, const fast_lio::ParkedMapWriteInput & in)
{
  const bool write = fast_lio::decideParkedMapWrite(state, in).write;
  if (write)
    fast_lio::noteMapWritten(state, in);
  return write;
}
}  // namespace

TEST(ParkedMapWrite, AtStartWithNoWrittenPlaceTheScanWrites)
{
  fast_lio::ParkedMapWriteState state;
  const auto decision = fast_lio::decideParkedMapWrite(&state, scanAt(0.0, true));
  EXPECT_TRUE(decision.write);
  EXPECT_EQ(decision.moved, std::numeric_limits<double>::infinity());
}

TEST(ParkedMapWrite, WithoutAProvenRestEveryScanWrites)
{
  fast_lio::ParkedMapWriteState state;
  for (int k = 0; k < 20; ++k)
    EXPECT_TRUE(scan(&state, scanAt(0.0, false))) << "scan " << k;
}

TEST(ParkedMapWrite, OnceRestIsProvenAStillScanDoesNotWriteEvenAfterTheAnchorDrops)
{
  fast_lio::ParkedMapWriteState state;
  EXPECT_TRUE(scan(&state, scanAt(0.0, false)));
  EXPECT_FALSE(scan(&state, scanAt(0.0, true)));
  EXPECT_FALSE(scan(&state, scanAt(0.001, true)));
  // The anchor drops while the platform stays put: it is still parked where the map last saw it.
  for (int k = 0; k < 5; ++k)
    EXPECT_FALSE(scan(&state, scanAt(0.002, false))) << "scan " << k;
}

TEST(ParkedMapWrite, ScanZeroCanProveRestAndALaterUnanchoredWriteEndsIt)
{
  fast_lio::ParkedMapWriteState state;
  ASSERT_TRUE(scan(&state, scanAt(0.0, true)));
  auto next = scanAt(0.0, false);
  next.scan_seq = 1;
  EXPECT_FALSE(scan(&state, next));
  next.pos.x() = kCell;
  EXPECT_TRUE(scan(&state, next));
  next.scan_seq = 2;
  EXPECT_TRUE(scan(&state, next));
}

TEST(ParkedMapWrite, ATravelOfHalfACellIsTheEdge)
{
  fast_lio::ParkedMapWriteState state;
  ASSERT_TRUE(scan(&state, scanAt(0.0, true)));
  EXPECT_FALSE(scan(&state, scanAt(0.149, true)));
  const auto over = fast_lio::decideParkedMapWrite(&state, scanAt(0.151, true));
  EXPECT_TRUE(over.write);
  EXPECT_NEAR(over.moved, 0.151, 1e-12);
}

TEST(ParkedMapWrite, ATurnInPlaceCountsItsAngleTimesTheRmsRange)
{
  fast_lio::ParkedMapWriteState state;
  ASSERT_TRUE(scan(&state, scanAt(0.0, true)));
  // 0.0149 rad at an RMS range of 10 m moves the points by at most 0.149 m: under half a cell.
  const auto under = fast_lio::decideParkedMapWrite(&state, scanAt(0.0, true, 0.0149));
  EXPECT_FALSE(under.write);
  EXPECT_NEAR(under.moved, 0.149, 1e-9);
  EXPECT_TRUE(fast_lio::decideParkedMapWrite(&state, scanAt(0.0, true, 0.0151)).write);
  // The two parts add: neither alone reaches half a cell, together they do.
  EXPECT_TRUE(fast_lio::decideParkedMapWrite(&state, scanAt(0.08, true, 0.008)).write);
}

TEST(ParkedMapWrite, MovingOffWritesTheFirstScanPastHalfACellAndEveryScanAfterWithoutAnAnchor)
{
  fast_lio::ParkedMapWriteState state;
  ASSERT_TRUE(scan(&state, scanAt(0.0, false)));
  ASSERT_FALSE(scan(&state, scanAt(0.0, true)));
  EXPECT_FALSE(scan(&state, scanAt(0.10, false)));
  EXPECT_TRUE(scan(&state, scanAt(0.20, false)));
  // Written without an anchor: rest is no longer proven, so even a short step writes.
  EXPECT_TRUE(scan(&state, scanAt(0.21, false)));
  EXPECT_TRUE(scan(&state, scanAt(0.22, false)));
}

TEST(ParkedMapWrite, ACreepWithTheAnchorHeldWritesOnceEveryHalfCell)
{
  fast_lio::ParkedMapWriteState state;
  ASSERT_TRUE(scan(&state, scanAt(0.0, true)));
  // 7 mm per scan: 21 scans travel 0.147 m, under half a cell, and the 22nd passes it.
  int last_write = 0;
  int writes = 0;
  for (int k = 1; k <= 440; ++k) {
    if (!scan(&state, scanAt(0.007 * k, true)))
      continue;
    EXPECT_EQ(k - last_write, 22) << "scan " << k;
    last_write = k;
    ++writes;
  }
  EXPECT_EQ(writes, 20);
}

TEST(ParkedMapWrite, ADelayedWriteOnlyEndsRestProvenBeforeItsScan)
{
  fast_lio::ParkedMapWriteState state;
  auto moving = scanAt(1.0, false);
  moving.scan_seq = 10;
  ASSERT_TRUE(fast_lio::decideParkedMapWrite(&state, moving).write);
  auto parked = scanAt(1.0, true);
  parked.scan_seq = 11;
  ASSERT_TRUE(fast_lio::decideParkedMapWrite(&state, parked).write);  // nothing submitted yet
  fast_lio::noteMapWritten(&state, moving);
  auto lost_anchor = scanAt(1.0, false);
  lost_anchor.scan_seq = 12;
  EXPECT_FALSE(fast_lio::decideParkedMapWrite(&state, lost_anchor).write);
  lost_anchor.pos.x() += kCell;
  EXPECT_TRUE(fast_lio::decideParkedMapWrite(&state, lost_anchor).write);
  fast_lio::noteMapWritten(&state, lost_anchor);
  EXPECT_TRUE(fast_lio::decideParkedMapWrite(&state, lost_anchor).write);
}

TEST(ParkedMapWrite, ANewMapStartsOverAndWritesUntilTheAnchorIsUsableAgain)
{
  fast_lio::ParkedMapWriteState state;
  ASSERT_TRUE(scan(&state, scanAt(0.0, true, 0.0, 4)));
  ASSERT_FALSE(scan(&state, scanAt(0.0, true, 0.0, 4)));
  // The map was rebuilt: nothing proves this scan's view is in it.
  EXPECT_TRUE(scan(&state, scanAt(0.0, false, 0.0, 5)));
  EXPECT_TRUE(scan(&state, scanAt(0.0, false, 0.0, 5)));
  EXPECT_TRUE(scan(&state, scanAt(0.0, false, 0.0, 5)));
  EXPECT_FALSE(scan(&state, scanAt(0.0, true, 0.0, 5)));
}

TEST(ParkedMapWrite, AResetForgetsThePlace)
{
  fast_lio::ParkedMapWriteState state;
  ASSERT_TRUE(scan(&state, scanAt(0.0, true)));
  ASSERT_FALSE(scan(&state, scanAt(0.0, true)));
  fast_lio::resetParkedMapWrite(&state);
  EXPECT_TRUE(scan(&state, scanAt(0.0, true)));
  EXPECT_FALSE(scan(&state, scanAt(0.0, true)));
}

TEST(ParkedMapWrite, AnUnusableInputWritesAndStartsOver)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  auto bad_pos = scanAt(0.0, true);
  bad_pos.pos.x() = nan;
  auto bad_rot = scanAt(0.0, true);
  bad_rot.rot.w() = nan;
  auto bad_range = scanAt(0.0, true);
  bad_range.scan_rms_range = inf;
  auto bad_cell = scanAt(0.0, true);
  bad_cell.map_cell = nan;
  auto zero_cell = scanAt(0.0, true);
  zero_cell.map_cell = 0.0;
  for (const auto & bad : {bad_pos, bad_rot, bad_range, bad_cell, zero_cell}) {
    fast_lio::ParkedMapWriteState state;
    ASSERT_TRUE(scan(&state, scanAt(0.0, true)));
    ASSERT_FALSE(scan(&state, scanAt(0.0, true)));
    EXPECT_TRUE(scan(&state, bad));
    EXPECT_FALSE(state.has_place);
    EXPECT_FALSE(state.last_anchored_scan);
    // Back to good input at the same place: there is no place to compare with, so the first scan writes.
    EXPECT_TRUE(scan(&state, scanAt(0.0, true)));
    EXPECT_FALSE(scan(&state, scanAt(0.0, true)));
  }
}
