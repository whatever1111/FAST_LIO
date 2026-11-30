// The reach radius beyond which the map deletes a voxel, and the share of the map each scan checks.

#include <cmath>
#include <gtest/gtest.h>
#include <limits>

#include "map_reach.hpp"

namespace
{
const double kInf = std::numeric_limits<double>::infinity();
const double kNan = std::numeric_limits<double>::quiet_NaN();
const double kMargin = 2.5 * std::sqrt(3.0) * 0.3;  // the M20 voxel edge
}  // namespace

TEST(MapReach, TheRadiusIsTheRangeAndTwoAndAHalfVoxelDiagonals)
{
  EXPECT_DOUBLE_EQ(fast_lio::mapReachRadius(60.0, 30.0, 0.3), 60.0 + kMargin);
  EXPECT_NEAR(fast_lio::mapReachRadius(60.0, 30.0, 0.3), 61.299, 5e-4);
  // A scan that reaches past det_range takes the radius with it; a shorter one leaves det_range as the floor.
  EXPECT_DOUBLE_EQ(fast_lio::mapReachRadius(60.0, 80.0, 0.3), 80.0 + kMargin);
  EXPECT_DOUBLE_EQ(fast_lio::mapReachRadius(20.0, 0.0, 0.5), 20.0 + 2.5 * std::sqrt(3.0) * 0.5);
}

TEST(MapReach, AnUnusableInputReachesEverything)
{
  for (double bad : {kInf, -kInf, kNan}) {
    EXPECT_EQ(fast_lio::mapReachRadius(bad, 30.0, 0.3), kInf);
    EXPECT_EQ(fast_lio::mapReachRadius(60.0, bad, 0.3), kInf);
    EXPECT_EQ(fast_lio::mapReachRadius(60.0, 30.0, bad), kInf);
  }
  EXPECT_EQ(fast_lio::mapReachRadius(60.0, 30.0, 0.0), kInf);
  EXPECT_EQ(fast_lio::mapReachRadius(60.0, 30.0, -0.3), kInf);
  EXPECT_EQ(fast_lio::mapReachRadius(0.0, 30.0, 0.3), kInf);
  EXPECT_EQ(fast_lio::mapReachRadius(-60.0, 30.0, 0.3), kInf);
}

TEST(MapReach, OneSearchArmOfTravelSweepsTheWholeMap)
{
  EXPECT_DOUBLE_EQ(fast_lio::mapReachSweepCycle(0.3), 2.0 * std::sqrt(3.0) * 0.3);
  const double cycle = 1.0;
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 0.01, cycle), 1u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 0.015, cycle), 2u);  // rounds up
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 0.5, cycle), 50u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 1.0, cycle), 100u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 7.0, cycle), 100u);  // never more than the map
  EXPECT_EQ(fast_lio::mapReachSweepQuota(0, 0.5, cycle), 0u);
}

TEST(MapReach, NoTravelChecksNothingAndAnUnknownOneChecksEverything)
{
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 0.0, 1.0), 0u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, -1.0, 1.0), 0u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, kInf, 1.0), 100u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, kNan, 1.0), 100u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 0.5, 0.0), 100u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 0.5, -1.0), 100u);
  EXPECT_EQ(fast_lio::mapReachSweepQuota(100, 0.5, kNan), 100u);
}

// The radius follows the farthest range written so far: a scan that sees less does not shrink it.
TEST(MapReach, AShorterScanAfterAFartherOneKeepsTheRadius)
{
  fast_lio::MapReach reach;
  EXPECT_DOUBLE_EQ(reach.radius(60.0, 0.3), 60.0 + kMargin);  // before any written scan: det_range
  reach.measureScan(80.0);
  reach.noteWritten();
  const double after_far = reach.radius(60.0, 0.3);
  EXPECT_DOUBLE_EQ(after_far, 80.0 + kMargin);
  reach.measureScan(30.0);
  reach.noteWritten();
  EXPECT_DOUBLE_EQ(reach.radius(60.0, 0.3), after_far);
  EXPECT_DOUBLE_EQ(reach.farthest(), 80.0);
}

// Only a scan that wrote counts: one that saw farther but did not write leaves the radius where it was.
TEST(MapReach, AScanThatDidNotWriteLeavesTheRadius)
{
  fast_lio::MapReach reach;
  reach.measureScan(70.0);
  reach.noteWritten();
  reach.measureScan(90.0);  // not written
  reach.measureScan(50.0);
  reach.noteWritten();
  EXPECT_DOUBLE_EQ(reach.farthest(), 70.0);
  EXPECT_DOUBLE_EQ(reach.radius(60.0, 0.3), 70.0 + kMargin);
}

TEST(MapReach, AnUnusableRangeIsNotWrittenDown)
{
  fast_lio::MapReach reach;
  reach.measureScan(40.0);
  reach.noteWritten();
  for (double bad : {kInf, -kInf, kNan, -5.0}) {
    reach.measureScan(bad);
    reach.noteWritten();
  }
  EXPECT_DOUBLE_EQ(reach.farthest(), 40.0);
  EXPECT_DOUBLE_EQ(reach.radius(60.0, 0.3), 60.0 + kMargin);
}
