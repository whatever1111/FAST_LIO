// How many points a voxel ends up holding — the relation the per-voxel reserve is sized from —
// which of them the entry view shows, and which voxels the reach deletion takes.

#include <pcl/point_types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "ivox/ivox.hpp"
#include "map_reach.hpp"

namespace
{
using Ivox = lio_ivox::IVox<pcl::PointXYZ>;
using Cloud = Ivox::PointVector;

Cloud cloudOf(const std::vector<std::array<float, 3>> & xyz)
{
  Cloud pts;
  pts.reserve(xyz.size());
  for (const auto & c : xyz) {
    pcl::PointXYZ p;
    p.x = c[0];
    p.y = c[1];
    p.z = c[2];
    pts.push_back(p);
  }
  return pts;
}

// The deployed m20 geometry: the NN voxel is the dedup box.
Ivox alignedGrid(int per_voxel_cap = 50)
{
  Ivox v;
  v.Init(0.3f, 26, per_voxel_cap, 1000);
  v.set_downsample_param(0.3f);
  return v;
}

// 1 m voxels over a 0.1 m dedup grid: a voxel holds several points, so a view can cut one short.
Ivox fineGrid(std::size_t max_voxels = 1000)
{
  Ivox v;
  v.Init(1.0f, 26, 50, max_voxels);
  v.set_downsample_param(0.1f);
  return v;
}

pcl::PointXYZ pointAt(float x, float y, float z)
{
  return cloudOf({{x, y, z}}).front();
}

// The x of every point a search finds near `query` (up to 20 of them), sorted.
std::vector<float> nearestXs(const Ivox & v, const pcl::PointXYZ & query, bool in_view)
{
  Cloud near;
  std::vector<float> sqdist;
  if (in_view)
    v.Nearest_Search_View(query, 20, near, sqdist);
  else
    v.Nearest_Search(query, 20, near, sqdist);
  std::vector<float> xs;
  for (const auto & p : near)
    xs.push_back(p.x);
  std::sort(xs.begin(), xs.end());
  return xs;
}
}  // namespace

TEST(IvoxVoxelOccupancy, PointsPastTheCapLeaveNoIdentity)
{
  Ivox v = alignedGrid(2);
  ASSERT_TRUE(v.enablePointIdentity());
  auto points = cloudOf({{0.01f, 0, 0}, {0.05f, 0, 0}, {0.1f, 0, 0}, {0.15f, 0, 0}});
  EXPECT_EQ(v.Add_Points(points, false, fast_lio::seedLabel(7)), 2);
  Cloud near;
  std::vector<float> distances;
  std::vector<fast_lio::MapPointIdentity> ids;
  EXPECT_EQ(v.Nearest_Search_Identified(points[0], 10, near, distances, ids), fast_lio::MapIdentityStatus::kOk);
  ASSERT_EQ(ids.size(), 2u);
  EXPECT_EQ(ids[0].point_index, 0u);
  EXPECT_EQ(ids[1].point_index, 1u);
  EXPECT_EQ(v.unlabelledPoints(), 0u);
}

TEST(IvoxEntryView, TheViewSearchIsUnchangedByIdentity)
{
  auto off = fineGrid(), on = fineGrid();
  ASSERT_TRUE(on.enablePointIdentity());
  auto entry = cloudOf({{0.05f, 0.05f, 0.05f}, {0.55f, 0.05f, 0.05f}});
  off.Add_Points(entry, true);
  on.Add_Points(entry, true, fast_lio::seedLabel(1));
  ASSERT_TRUE(off.BeginEntryView());
  ASSERT_TRUE(on.BeginEntryView());
  auto later = cloudOf({{0.25f, 0.05f, 0.05f}, {1.25f, 0.05f, 0.05f}});
  auto direct = cloudOf({{0.35f, 0.05f, 0.05f}});
  off.Add_Points(later, true);
  on.Add_Points(later, true, fast_lio::seedLabel(2));
  off.Add_Points(direct, false);
  on.Add_Points(direct, false, fast_lio::seedLabel(3));
  const auto query = pointAt(0.6f, 0.05f, 0.05f);
  EXPECT_EQ(nearestXs(on, query, true), nearestXs(off, query, true));
  EXPECT_EQ(nearestXs(on, query, true), (std::vector<float>{0.05f, 0.55f}));
  EXPECT_EQ(nearestXs(on, query, false), nearestXs(off, query, false));
}

TEST(IvoxVoxelOccupancy, AlignedGridKeepsOnePointPerVoxel)
{
  Ivox v = alignedGrid();
  // Four points inside one 0.3 m voxel, which is also one dedup box.
  Cloud pts = cloudOf({{0.01f, 0.01f, 0.01f}, {0.11f, 0.05f, 0.02f}, {0.29f, 0.29f, 0.29f}, {0.15f, 0.15f, 0.15f}});
  v.Add_Points(pts, true);

  EXPECT_EQ(v.numVoxels(), 1u);
  EXPECT_EQ(v.size(), 1) << "the dedup grid is the voxel grid — a voxel cannot hold two points here";
}

TEST(IvoxVoxelOccupancy, ACoarserVoxelHoldsOnePointPerFineBox)
{
  Ivox v;
  v.Init(0.5f, 26, 50, 1000);
  v.set_downsample_param(0.25f);  // 2x2x2 fine boxes per voxel

  std::vector<std::array<float, 3>> xyz;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 2; ++k)
        xyz.push_back({0.05f + 0.25f * static_cast<float>(i),
                       0.05f + 0.25f * static_cast<float>(j),
                       0.05f + 0.25f * static_cast<float>(k)});
  Cloud pts = cloudOf(xyz);
  v.Add_Points(pts, true);

  EXPECT_EQ(v.numVoxels(), 1u);
  EXPECT_EQ(v.size(), 8) << "all eight fine boxes of the voxel are distinct and all should be kept";
}

TEST(IvoxVoxelOccupancy, TheReserveIsNotACapOnPointsThatSkipTheDedup)
{
  Ivox v = alignedGrid();
  // downsample_on = false is the map_incremental path for points the dedup must not thin.
  Cloud pts = cloudOf({{0.01f, 0.01f, 0.01f}, {0.11f, 0.05f, 0.02f}, {0.29f, 0.29f, 0.29f}});
  v.Add_Points(pts, false);

  EXPECT_EQ(v.numVoxels(), 1u);
  ASSERT_EQ(v.size(), 3) << "a voxel must still grow past its initial buffer";

  // The last one is retrievable, so growing the buffer did not lose or alias anything.
  Cloud near;
  std::vector<float> sqdist;
  v.Nearest_Search(pts.back(), 1, near, sqdist);
  ASSERT_EQ(near.size(), 1u);
  EXPECT_NEAR(sqdist[0], 0.0f, 1e-6f);
}

TEST(IvoxVoxelOccupancy, PerVoxelCapStillBoundsAVoxel)
{
  Ivox v = alignedGrid(3);
  std::vector<std::array<float, 3>> xyz;
  for (int i = 0; i < 10; ++i)
    xyz.push_back({0.01f + 0.02f * static_cast<float>(i), 0.01f, 0.01f});
  Cloud pts = cloudOf(xyz);
  v.Add_Points(pts, false);

  EXPECT_EQ(v.numVoxels(), 1u);
  EXPECT_EQ(v.size(), 3) << "per_voxel_cap is what bounds a voxel, not the reserve";
}

TEST(IvoxVoxelOccupancy, SignedCoordinatesRemainRetrievableBeyondHashOverflowBoundary)
{
  Ivox v = alignedGrid();
  // x keys 30/-31 and z keys 26/-27 already overflow the old signed products.
  // Exercise both coarse-grid lookup and fine-grid dedup through the public API.
  Cloud pts = cloudOf({{0.01f, 0.01f, 0.01f},
                       {9.01f, 0.01f, 0.01f},
                       {-9.01f, 0.01f, 0.01f},
                       {0.01f, 1400.01f, 0.01f},
                       {0.01f, -1400.01f, 0.01f},
                       {0.01f, 0.01f, 7.81f},
                       {0.01f, 0.01f, -7.81f},
                       {300000.0f, -300000.0f, 300000.0f}});
  EXPECT_EQ(v.Add_Points(pts, true), static_cast<int>(pts.size()));
  EXPECT_EQ(v.Add_Points(pts, true), 0);
  ASSERT_EQ(v.size(), static_cast<int>(pts.size()));
  for (const auto & p : pts) {
    Cloud near;
    std::vector<float> sqdist;
    v.Nearest_Search(p, 1, near, sqdist);
    ASSERT_EQ(near.size(), 1u);
    ASSERT_EQ(sqdist.size(), 1u);
    EXPECT_FLOAT_EQ(sqdist[0], 0.0f);
    EXPECT_FLOAT_EQ(near[0].x, p.x);
    EXPECT_FLOAT_EQ(near[0].y, p.y);
    EXPECT_FLOAT_EQ(near[0].z, p.z);
  }
}

TEST(IvoxVoxelOccupancy, HashSupportsKeysNearBothEndsOfTheIntegerRange)
{
  Ivox v;
  v.Init(1.0f, 26, 50, 1000);
  v.set_downsample_param(1.0f);
  // Largest float below INT32_MAX; its negative and neighbor +/-1 remain
  // representable as int. This test does not exercise out-of-range float casts.
  constexpr float kEdge = 2147483520.0f;
  Cloud pts = cloudOf({{kEdge, 0.0f, 0.0f},
                       {-kEdge, 0.0f, 0.0f},
                       {0.0f, kEdge, 0.0f},
                       {0.0f, -kEdge, 0.0f},
                       {0.0f, 0.0f, kEdge},
                       {0.0f, 0.0f, -kEdge}});
  ASSERT_EQ(v.Add_Points(pts, true), static_cast<int>(pts.size()));
  for (const auto & p : pts) {
    Cloud near;
    std::vector<float> sqdist;
    v.Nearest_Search(p, 1, near, sqdist);
    ASSERT_EQ(near.size(), 1u);
    ASSERT_EQ(sqdist.size(), 1u);
    EXPECT_FLOAT_EQ(sqdist[0], 0.0f);
  }
  EXPECT_EQ(v.Add_Points(pts, true), 0);
  v.clearLive();
  EXPECT_TRUE(v.empty());
  EXPECT_EQ(v.Add_Points(pts, true), static_cast<int>(pts.size()));
}

TEST(IvoxVoxelOccupancy, FalsePointsCannotEraseAnotherCoarseVoxelsFineOwnership)
{
  for (int removal = 0; removal < 3; ++removal) {
    Ivox v;
    v.Init(0.5f, 26, 50, removal == 2 ? 2 : 100);
    v.set_downsample_param(0.3f);
    auto owner = cloudOf({{0.49f, 0, 0}});   // coarse 0, fine 1
    auto direct = cloudOf({{0.51f, 0, 0}});  // coarse 1, same fine cell, no ownership
    if (removal == 0) {
      v.AddPinnedPoints(owner);
      v.Add_Points(direct, false);
      v.clearLive();
    } else if (removal == 1) {
      v.Add_Points(owner, true);
      v.Add_Points(direct, false);
      auto promote = cloudOf({{0.8f, 0, 0}});  // different fine cell promotes coarse 1
      v.AddPinnedPoints(promote);
      v.clearPinned();
    } else {
      v.Add_Points(direct, false);  // oldest live coarse voxel
      v.Add_Points(owner, true);
      auto newVoxel = cloudOf({{1.2f, 0, 0}});
      v.Add_Points(newVoxel, true);
    }
    auto duplicate = cloudOf({{0.52f, 0, 0}});
    EXPECT_EQ(v.Add_Points(duplicate, true), 0) << removal;
    Cloud near;
    std::vector<float> distance;
    v.Nearest_Search(owner.front(), 1, near, distance);
    ASSERT_FALSE(near.empty());
    EXPECT_FLOAT_EQ(distance[0], 0.0f);
  }
}

TEST(IvoxVoxelOccupancy, InvalidQueriesClearOutputsAndIntegerEdgeNeighborsDoNotOverflow)
{
  Ivox v;
  v.Init(1.0f, 26, 50, 10);
  v.set_downsample_param(1.0f);
  auto edges = cloudOf({{-2147483648.0f, 0, 0}, {2147483520.0f, 0, 0}});
  ASSERT_EQ(v.Add_Points(edges, true), 2);
  for (const auto & p : edges) {
    Cloud near;
    std::vector<float> distances;
    v.Nearest_Search(p, 1, near, distances);
    ASSERT_EQ(near.size(), 1u);
    EXPECT_FLOAT_EQ(distances[0], 0.0f);
  }
  for (float invalid : {2147483648.0f,
                        std::numeric_limits<float>::max(),
                        std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity()}) {
    auto query = cloudOf({{invalid, 0, 0}});
    Cloud near = edges;
    std::vector<float> distances{1.0f};
    v.Nearest_Search(query.front(), 1, near, distances);
    EXPECT_TRUE(near.empty());
    EXPECT_TRUE(distances.empty());
    EXPECT_EQ(v.Add_Points(query, true), 0);
  }
}

TEST(IvoxEntryView, ShowsOnlyThePointsTheMapHeldWhenItOpened)
{
  Ivox v = fineGrid();
  Cloud entry = cloudOf({{0.05f, 0.05f, 0.05f}, {0.55f, 0.05f, 0.05f}});  // one voxel
  ASSERT_EQ(v.Add_Points(entry, true), 2);
  ASSERT_TRUE(v.BeginEntryView());
  EXPECT_TRUE(v.entryViewActive());
  // After the opening, both of map_incremental's paths: into the voxel the view holds, and into a new one.
  Cloud later = cloudOf({{0.25f, 0.05f, 0.05f}, {1.25f, 0.05f, 0.05f}});
  ASSERT_EQ(v.Add_Points(later, true), 2);
  Cloud later_raw = cloudOf({{0.35f, 0.05f, 0.05f}});
  ASSERT_EQ(v.Add_Points(later_raw, false), 1);

  const pcl::PointXYZ query = pointAt(0.6f, 0.05f, 0.05f);
  EXPECT_EQ(nearestXs(v, query, true), (std::vector<float>{0.05f, 0.55f}));
  EXPECT_EQ(nearestXs(v, query, false), (std::vector<float>{0.05f, 0.25f, 0.35f, 0.55f, 1.25f}));

  v.EndEntryView();
  EXPECT_FALSE(v.entryViewActive());
  EXPECT_EQ(nearestXs(v, query, true), nearestXs(v, query, false));
}

TEST(IvoxEntryView, WithNothingAddedSinceTheOpeningTheViewSearchIsTheMapSearch)
{
  Ivox v = fineGrid();
  std::vector<std::array<float, 3>> xyz;
  for (int i = 0; i < 30; ++i)
    for (int j = 0; j < 30; ++j)
      xyz.push_back({0.1f * static_cast<float>(i) + 0.03f,
                     0.1f * static_cast<float>(j) + 0.04f,
                     0.02f * static_cast<float>((i * j) % 5)});
  Cloud map = cloudOf(xyz);
  ASSERT_GT(v.Add_Points(map, true), 0);
  ASSERT_TRUE(v.BeginEntryView());
  // A point the dedup refuses changes no voxel, so it opens no entry either.
  Cloud refused = cloudOf({xyz.front()});
  ASSERT_EQ(v.Add_Points(refused, true), 0);

  for (int q = 0; q < 40; ++q) {
    const pcl::PointXYZ query = pointAt(0.07f * static_cast<float>(q), 0.05f * static_cast<float>(q), 0.03f);
    Cloud near_map, near_view;
    std::vector<float> d_map, d_view;
    v.Nearest_Search(query, 5, near_map, d_map);
    v.Nearest_Search_View(query, 5, near_view, d_view);
    ASSERT_EQ(near_view.size(), near_map.size()) << q;
    for (std::size_t i = 0; i < near_map.size(); ++i) {
      EXPECT_EQ(d_view[i], d_map[i]) << q;
      EXPECT_EQ(near_view[i].x, near_map[i].x) << q;
      EXPECT_EQ(near_view[i].y, near_map[i].y) << q;
      EXPECT_EQ(near_view[i].z, near_map[i].z) << q;
    }
  }
}

TEST(IvoxEntryView, AnEvictedVoxelLeavesTheViewAndComesBackOutsideIt)
{
  Ivox v = fineGrid(2);
  Cloud first = cloudOf({{0.5f, 0.5f, 0.5f}});  // the oldest voxel
  Cloud second = cloudOf({{5.5f, 0.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(first, true), 1);
  ASSERT_EQ(v.Add_Points(second, true), 1);
  ASSERT_TRUE(v.BeginEntryView());

  Cloud third = cloudOf({{10.5f, 0.5f, 0.5f}});  // a new voxel at capacity: the oldest goes
  ASSERT_EQ(v.Add_Points(third, true), 1);
  ASSERT_EQ(v.evictedVoxels(), 1u);
  EXPECT_TRUE(nearestXs(v, first.front(), true).empty()) << "evicted: gone from the view with the map";
  EXPECT_EQ(nearestXs(v, second.front(), true), (std::vector<float>{5.5f}));
  EXPECT_TRUE(nearestXs(v, third.front(), true).empty()) << "added after the opening";
  EXPECT_EQ(nearestXs(v, third.front(), false), (std::vector<float>{10.5f}));

  // The evicted voxel comes back with the very point it held at the opening: a voxel created after the opening.
  ASSERT_EQ(v.Add_Points(first, true), 1);
  EXPECT_TRUE(nearestXs(v, first.front(), true).empty());
  EXPECT_EQ(nearestXs(v, first.front(), false), (std::vector<float>{0.5f}));
}

TEST(IvoxEntryView, APerVoxelCapKeepsWhatEachVoxelHeldAtTheOpening)
{
  Ivox v;
  v.Init(1.0f, 26, 3, 1000);
  v.set_downsample_param(0.1f);
  // One voxel with room for one more point, and one already full.
  Cloud entry = cloudOf({{0.05f, 0.05f, 0.05f},
                         {0.25f, 0.05f, 0.05f},
                         {5.05f, 0.05f, 0.05f},
                         {5.25f, 0.05f, 0.05f},
                         {5.45f, 0.05f, 0.05f}});
  ASSERT_EQ(v.Add_Points(entry, true), 5);
  ASSERT_TRUE(v.BeginEntryView());

  // The last point of the first voxel, one over its cap, and one over the cap of the full voxel.
  Cloud later = cloudOf({{0.45f, 0.05f, 0.05f}, {0.65f, 0.05f, 0.05f}, {5.65f, 0.05f, 0.05f}});
  ASSERT_EQ(v.Add_Points(later, true), 1);

  const pcl::PointXYZ query = pointAt(0.3f, 0.05f, 0.05f);
  EXPECT_EQ(nearestXs(v, query, true), (std::vector<float>{0.05f, 0.25f}));
  EXPECT_EQ(nearestXs(v, query, false), (std::vector<float>{0.05f, 0.25f, 0.45f}));
  const pcl::PointXYZ query_full = pointAt(5.3f, 0.05f, 0.05f);
  EXPECT_EQ(nearestXs(v, query_full, true), (std::vector<float>{5.05f, 5.25f, 5.45f}));
  EXPECT_EQ(nearestXs(v, query_full, false), (std::vector<float>{5.05f, 5.25f, 5.45f}));
}

TEST(IvoxEntryView, ClearAndBuildReopenAnOpenViewOnTheNewMap)
{
  Ivox v = fineGrid();
  Cloud entry = cloudOf({{0.5f, 0.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(entry, true), 1);
  ASSERT_TRUE(v.BeginEntryView());

  v.clear();
  EXPECT_TRUE(v.entryViewActive());
  Cloud after_clear = cloudOf({{0.55f, 0.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(after_clear, true), 1);
  EXPECT_TRUE(nearestXs(v, entry.front(), true).empty()) << "reopened on the empty map";
  EXPECT_EQ(nearestXs(v, entry.front(), false), (std::vector<float>{0.55f}));

  Cloud built = cloudOf({{0.15f, 0.5f, 0.5f}, {1.15f, 0.5f, 0.5f}});
  v.Build(built);
  EXPECT_TRUE(v.entryViewActive());
  // After the build: into a built voxel, and into a new one.
  Cloud after_build = cloudOf({{0.35f, 0.5f, 0.5f}, {0.45f, 1.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(after_build, true), 2);
  const pcl::PointXYZ query = pointAt(0.3f, 0.5f, 0.5f);
  EXPECT_EQ(nearestXs(v, query, true), (std::vector<float>{0.15f, 1.15f})) << "the built points are the view";
  EXPECT_EQ(nearestXs(v, query, false), (std::vector<float>{0.15f, 0.35f, 0.45f, 1.15f}));
}

TEST(IvoxEntryView, DoesNotOpenOverAPinnedTier)
{
  Ivox v = fineGrid();
  Cloud prior = cloudOf({{0.5f, 0.5f, 0.5f}});
  ASSERT_EQ(v.AddPinnedPoints(prior), 1);
  Cloud live = cloudOf({{0.15f, 0.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(live, true), 1);

  EXPECT_FALSE(v.BeginEntryView());
  EXPECT_FALSE(v.entryViewActive());
  Cloud later = cloudOf({{0.25f, 0.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(later, true), 1);
  const pcl::PointXYZ query = pointAt(0.3f, 0.5f, 0.5f);
  EXPECT_EQ(nearestXs(v, query, false), (std::vector<float>{0.15f, 0.25f, 0.5f}));
  EXPECT_EQ(nearestXs(v, query, true), nearestXs(v, query, false)) << "no view: the view search is the map search";
}

TEST(IvoxEntryView, APinnedAdditionWhileOpenStaysOutOfTheViewAndIsReported)
{
  Ivox v = fineGrid();
  Cloud live = cloudOf({{0.15f, 0.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(live, true), 1);
  ASSERT_TRUE(v.BeginEntryView());
  EXPECT_FALSE(v.entryViewPinned());

  // Into the live voxel, which it pins, and into a new voxel.
  Cloud prior = cloudOf({{0.55f, 0.5f, 0.5f}, {0.5f, 1.5f, 0.5f}});
  ASSERT_EQ(v.AddPinnedPoints(prior), 2);
  EXPECT_TRUE(v.entryViewPinned());
  EXPECT_TRUE(v.entryViewActive());
  const pcl::PointXYZ query = pointAt(0.3f, 0.5f, 0.5f);
  EXPECT_EQ(nearestXs(v, query, true), (std::vector<float>{0.15f}));
  EXPECT_EQ(nearestXs(v, query, false), (std::vector<float>{0.15f, 0.5f, 0.55f}));

  v.EndEntryView();
  EXPECT_FALSE(v.entryViewPinned());
}

TEST(IvoxEntryView, CountsTheCallersFramesOnlyWhileOpen)
{
  Ivox v = fineGrid();
  v.countEntryViewFrame();
  EXPECT_EQ(v.entryViewFrames(), 0u);
  ASSERT_TRUE(v.BeginEntryView());
  v.countEntryViewFrame();
  v.countEntryViewFrame();
  EXPECT_EQ(v.entryViewFrames(), 2u);
  ASSERT_TRUE(v.BeginEntryView());  // reopening starts over
  EXPECT_EQ(v.entryViewFrames(), 0u);
  v.countEntryViewFrame();
  v.EndEntryView();
  EXPECT_EQ(v.entryViewFrames(), 0u);
}

// --- Reach deletion (removeBeyond(), map_reach.hpp) ----------------------------------------

namespace
{
constexpr std::size_t kWholeRing = std::numeric_limits<std::size_t>::max();

// One point per 1 m voxel (fineGrid) at x = x0, x0 + 1, ..., in that order: with x0 = 0.5 each point is its voxel's
// centre, so the distances the deletion goes by are the points' own.
Cloud row(int n, float x0 = 0.5f)
{
  std::vector<std::array<float, 3>> xyz;
  for (int i = 0; i < n; ++i)
    xyz.push_back({x0 + static_cast<float>(i), 0.5f, 0.5f});
  return cloudOf(xyz);
}

bool holds(const Ivox & v, float x)
{
  Cloud near;
  std::vector<float> sqdist;
  v.Nearest_Search(pointAt(x, 0.5f, 0.5f), 1, near, sqdist);
  return !near.empty() && sqdist.front() < 1e-6f;
}
}  // namespace

TEST(IvoxReach, DeletesTheVoxelsBeyondTheRadiusAndFreesTheirCells)
{
  Ivox v = fineGrid();
  Cloud points = row(10);
  ASSERT_EQ(v.Add_Points(points, true), 10);
  // From x = 0.5 a radius of 4.5 reaches the centres up to x = 5: 0.5 ... 4.5 stay, 5.5 ... 9.5 go.
  EXPECT_EQ(v.removeBeyond(Eigen::Vector3d(0.5, 0.5, 0.5), 4.5, kWholeRing), 5u);
  EXPECT_EQ(v.liveVoxels(), 5u);
  EXPECT_EQ(v.size(), 5);
  for (int i = 0; i < 10; ++i)
    EXPECT_EQ(holds(v, i + 0.5f), i < 5) << i;
  EXPECT_EQ(v.reachRemovedVoxels(), 5u);
  EXPECT_EQ(v.takeReachRemovedVoxels(), 5u);
  EXPECT_EQ(v.takeReachRemovedVoxels(), 0u);
  EXPECT_EQ(v.reachRemovedVoxels(), 5u) << "cumulative";
  // The deleted voxels' fine cells are free: the same points go back in, the kept ones are still deduplicated.
  Cloud again = row(10);
  EXPECT_EQ(v.Add_Points(again, true), 5);
  for (int i = 0; i < 10; ++i)
    EXPECT_TRUE(holds(v, i + 0.5f)) << i;
}

TEST(IvoxReach, ARequestLooksAtItsQuotaAndTheNextGoesOnFromThere)
{
  Ivox v = fineGrid();
  Cloud points = row(10);
  ASSERT_EQ(v.Add_Points(points, true), 10);
  const Eigen::Vector3d centre(0.5, 0.5, 0.5);
  // The first five entries are within a radius of 4.5, the last five beyond it.
  EXPECT_EQ(v.removeBeyond(centre, 4.5, 5), 0u) << "five looks: the first five entries only";
  EXPECT_EQ(v.removeBeyond(centre, 4.5, 3), 3u) << "the next request goes on from the sixth";
  for (int i = 5; i < 8; ++i)
    EXPECT_FALSE(holds(v, i + 0.5f)) << i;
  EXPECT_TRUE(holds(v, 8.5f));
  EXPECT_TRUE(holds(v, 9.5f));
  EXPECT_EQ(v.removeBeyond(centre, 4.5, 0), 0u) << "a quota of 0 looks at nothing";
  EXPECT_EQ(v.removeBeyond(centre, 4.5, 2), 2u);
  EXPECT_EQ(v.liveVoxels(), 5u);
}

TEST(IvoxReach, AsManyLooksAsTheRingHasEntriesLookAtEveryEntryWhereverTheCursorStood)
{
  Ivox v = fineGrid();
  Cloud points = row(10);
  ASSERT_EQ(v.Add_Points(points, true), 10);
  // Leave the cursor mid-ring: four entries looked at, all within reach.
  ASSERT_EQ(v.removeBeyond(Eigen::Vector3d(0.5, 0.5, 0.5), 100.0, 4), 0u);
  // From x = 6 a radius of 3 leaves out x = 0.5, 1.5, 2.5 (passed by the cursor) and 9.5 (not yet): ten looks in three
  // requests reach all four, the ones that leave on the way before the cursor comes round and after.
  const Eigen::Vector3d centre(6.0, 0.5, 0.5);
  std::size_t removed = 0;
  for (std::size_t quota : {3u, 3u, 4u})
    removed += v.removeBeyond(centre, 3.0, quota);
  EXPECT_EQ(removed, 4u);
  for (int i = 0; i < 10; ++i)
    EXPECT_EQ(holds(v, i + 0.5f), i >= 3 && i <= 8) << i;
  // One request looks at an entry once: a quota beyond the ring does not go round twice.
  EXPECT_EQ(v.removeBeyond(Eigen::Vector3d(100.5, 0.5, 0.5), 1.0, kWholeRing), 6u);
  EXPECT_EQ(v.liveVoxels(), 0u);
}

TEST(IvoxReach, TheQuotaIsTheTravelsShareOfASweepCycle)
{
  Ivox v = fineGrid();
  Cloud points = row(12);
  ASSERT_EQ(v.Add_Points(points, true), 12);
  const double cycle = fast_lio::mapReachSweepCycle(v.voxelEdge());
  EXPECT_DOUBLE_EQ(cycle, 2.0 * std::sqrt(3.0));
  // The first request has no travel to go by and looks at the whole ring (all within reach here).
  Eigen::Vector3d centre(0.5, 0.5, 0.5);
  v.stageReach(centre, 100.0);
  EXPECT_EQ(v.applyStagedReach(), 0u);
  EXPECT_EQ(v.applyStagedReach(), 0u) << "a staged request runs once";
  // With a radius of 0.01 from points between the voxel centres, whatever a request looks at goes.
  centre.x() += 0.2 * cycle;  // ceil(12 * 0.2) = 3
  v.stageReach(centre, 0.01);
  EXPECT_EQ(v.applyStagedReach(), 3u);
  v.stageReach(centre, 0.01);  // standing still
  EXPECT_EQ(v.applyStagedReach(), 0u);
  centre.y() += 0.4 * cycle;  // ceil(9 * 0.4) = 4
  v.stageReach(centre, 0.01);
  EXPECT_EQ(v.applyStagedReach(), 4u);
  centre.z() += cycle;  // a whole cycle: the rest
  v.stageReach(centre, 0.01);
  EXPECT_EQ(v.applyStagedReach(), 5u);
  EXPECT_EQ(v.liveVoxels(), 0u);
}

TEST(IvoxReach, AfterAResetTheFirstRequestLooksAtTheWholeRing)
{
  for (int reset = 0; reset < 3; ++reset) {
    Ivox v = fineGrid();
    Cloud points = row(8);
    ASSERT_EQ(v.Add_Points(points, true), 8);
    v.stageReach(Eigen::Vector3d(0.5, 0.5, 0.5), 100.0);
    ASSERT_EQ(v.applyStagedReach(), 0u);
    v.stageReach(Eigen::Vector3d(0.6, 0.5, 0.5), 0.01);  // staged before the reset: dropped with it
    Cloud fresh = row(8);
    if (reset == 0) {
      v.clear();
      v.Add_Points(fresh, true);
    } else if (reset == 1) {
      v.clearLive();
      v.Add_Points(fresh, true);
    } else {
      v.Build(fresh);
    }
    EXPECT_EQ(v.applyStagedReach(), 0u) << reset;
    // 0.1 m from the last centre would look at one entry; after the reset there is no last centre.
    v.stageReach(Eigen::Vector3d(0.6, 0.5, 0.5), 0.01);
    EXPECT_EQ(v.applyStagedReach(), 8u) << reset;
  }
}

TEST(IvoxReach, AnEvictedVoxelsEntryIsDroppedAndItsReturnIsDeletedOnce)
{
  Ivox v = fineGrid(3);
  Cloud first = row(3);  // x = 0.5, 1.5, 2.5: the ring's first entries
  ASSERT_EQ(v.Add_Points(first, true), 3);
  Cloud fourth = row(1, 3.5f);  // at capacity: x = 0.5 is evicted
  ASSERT_EQ(v.Add_Points(fourth, true), 1);
  Cloud back = row(1);  // x = 0.5 comes back and x = 1.5 is evicted
  ASSERT_EQ(v.Add_Points(back, true), 1);
  ASSERT_EQ(v.evictedVoxels(), 2u);
  ASSERT_EQ(v.liveVoxels(), 3u);
  // All out of reach: each live voxel goes once.
  EXPECT_EQ(v.removeBeyond(Eigen::Vector3d(100.5, 0.5, 0.5), 1.0, kWholeRing), 3u);
  EXPECT_EQ(v.reachRemovedVoxels(), 3u);
  EXPECT_EQ(v.liveVoxels(), 0u);
  EXPECT_EQ(v.size(), 0);
  EXPECT_EQ(v.evictedVoxels(), 2u);
  // The ring is empty now, and the map takes the points again.
  EXPECT_EQ(v.removeBeyond(Eigen::Vector3d(100.5, 0.5, 0.5), 1.0, kWholeRing), 0u);
  Cloud refill = row(3);
  EXPECT_EQ(v.Add_Points(refill, true), 3);
}

TEST(IvoxReach, InRangeRecreationNeedsOnlyOneLookAtCapacityOne)
{
  Ivox v = fineGrid(1);
  Cloud a = row(1), b = row(1, 1.5f);
  const Eigen::Vector3d centre(1.0, 0.5, 0.5);
  for (int pair = 0; pair < 32; ++pair) {
    ASSERT_EQ(v.Add_Points(a, true), 1);
    ASSERT_EQ(v.Add_Points(b, true), 1);
    ASSERT_EQ(v.liveVoxels(), v.numVoxels());
    ASSERT_EQ(v.removeBeyond(centre, 2.0, kWholeRing), 0u);
  }
  ASSERT_EQ(v.liveVoxels(), 1u);
  ASSERT_TRUE(holds(v, 1.5f));
  EXPECT_EQ(v.removeBeyond(Eigen::Vector3d::Zero(), 0.1, v.liveVoxels()), 1u);
  EXPECT_TRUE(v.empty());
}

TEST(IvoxReach, NewWritesCannotOvertakeVoxelsWaitingForTheNextCheck)
{
  Ivox v = fineGrid();
  Cloud first = row(2);
  ASSERT_EQ(v.Add_Points(first, true), 2);
  const Eigen::Vector3d centre(1.5, 0.5, 0.5);
  ASSERT_EQ(v.removeBeyond(centre, 10.0, 1), 0u);  // checked x = 0.5
  Cloud third = row(1, 2.5f);
  ASSERT_EQ(v.Add_Points(third, true), 1);
  ASSERT_EQ(v.removeBeyond(centre, 0.1, 1), 0u);  // x = 1.5 stays
  Cloud fourth = row(1, 3.5f);
  ASSERT_EQ(v.Add_Points(fourth, true), 1);
  EXPECT_EQ(v.removeBeyond(centre, 0.1, 1), 1u);
  EXPECT_FALSE(holds(v, 0.5f));
  EXPECT_TRUE(holds(v, 2.5f));
  EXPECT_EQ(v.removeBeyond(centre, 0.1, v.liveVoxels()), 2u);  // the new voxels get their turns too
  EXPECT_TRUE(holds(v, 1.5f));
}

TEST(MapWritePoses, EvictionBetweenTheTwoListsKeepsTheCurrentPoseLive)
{
  Ivox v = fineGrid(1);
  ASSERT_TRUE(v.enablePointIdentity());
  auto provenance = fast_lio::beginScanProvenance(true, 7, 2);
  provenance.noteDownsampled(0);
  provenance.noteDirect(1);
  v.stagePointProvenance(std::move(provenance));
  Cloud downsampled = row(1), direct = row(1, 1.5f);
  ASSERT_EQ(v.addStagedPoints(downsampled, direct), 1);
  ASSERT_TRUE(holds(v, 1.5f));
  EXPECT_EQ(v.evictedVoxels(), 1u);
  EXPECT_EQ(v.liveWritePoses(), 1u);
  std::vector<fast_lio::WritePoseKey> retired;
  v.takeRetiredWritePoses(retired);
  EXPECT_TRUE(retired.empty());
  EXPECT_EQ(v.retiredWritePoses(), 0u);

  ASSERT_EQ(v.removeBeyond(Eigen::Vector3d::Zero(), 0.1, v.liveVoxels()), 1u);
  v.takeRetiredWritePoses(retired);
  const fast_lio::WritePoseKey pose{7, v.mapGeneration(), fast_lio::MapPointOrigin::kScanIncremental};
  EXPECT_EQ(retired, (std::vector<fast_lio::WritePoseKey>{pose}));
  EXPECT_EQ(v.retiredWritePoses(), 1u);
  EXPECT_EQ(v.liveWritePoses(), 0u);
}

TEST(MapWritePoses, EvictionWithinASeedAndTheNextWritesReachRetireEachPoseOnce)
{
  Ivox v = fineGrid(1);
  ASSERT_TRUE(v.enablePointIdentity());
  Cloud seed = row(2);
  v.Build(seed, fast_lio::seedLabel(4));
  ASSERT_TRUE(holds(v, 1.5f));
  ASSERT_EQ(v.retiredWritePoses(), 0u);

  auto provenance = fast_lio::beginScanProvenance(true, 5, 2);
  provenance.noteDownsampled(0);
  provenance.noteDirect(1);
  v.stagePointProvenance(std::move(provenance));
  v.stageReach(Eigen::Vector3d::Zero(), 0.1);
  Cloud downsampled = row(1, 2.5f), direct = row(1, 3.5f);
  ASSERT_EQ(v.addStagedPoints(downsampled, direct), 1);
  EXPECT_TRUE(v.empty());
  EXPECT_EQ(v.reachRemovedVoxels(), 1u);
  std::vector<fast_lio::WritePoseKey> retired;
  v.takeRetiredWritePoses(retired);
  const auto generation = v.mapGeneration();
  const std::vector<fast_lio::WritePoseKey> expected{{4, generation, fast_lio::MapPointOrigin::kScanSeed},
                                                     {5, generation, fast_lio::MapPointOrigin::kScanIncremental}};
  EXPECT_EQ(retired, expected);
  EXPECT_EQ(v.retiredWritePoses(), 2u);
  EXPECT_EQ(v.liveWritePoses(), 0u);
}

TEST(IvoxReach, AnUnusableRequestOrAnEmptyMapDeletesNothing)
{
  Ivox empty = fineGrid();
  EXPECT_EQ(empty.removeBeyond(Eigen::Vector3d::Zero(), 1.0, kWholeRing), 0u);
  empty.stageReach(Eigen::Vector3d::Zero(), 1.0);
  EXPECT_EQ(empty.applyStagedReach(), 0u);
  EXPECT_EQ(empty.liveVoxels(), 0u);

  Ivox v = fineGrid();
  Cloud points = row(4);
  ASSERT_EQ(v.Add_Points(points, true), 4);
  const Eigen::Vector3d far(100.5, 0.5, 0.5);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (double radius : {inf, -inf, nan, 0.0, -1.0})
    EXPECT_EQ(v.removeBeyond(far, radius, kWholeRing), 0u) << radius;
  EXPECT_EQ(v.removeBeyond(Eigen::Vector3d(nan, 0.5, 0.5), 1.0, kWholeRing), 0u);
  EXPECT_EQ(v.removeBeyond(Eigen::Vector3d(inf, 0.5, 0.5), 1.0, kWholeRing), 0u);
  EXPECT_EQ(v.removeBeyond(far, 1.0, 0), 0u);
  // The radius map_reach.hpp gives for an unusable input (here an edge of 0, as for ikd-Tree) deletes nothing either.
  EXPECT_EQ(v.removeBeyond(far, fast_lio::mapReachRadius(60.0, 30.0, 0.0), kWholeRing), 0u);
  EXPECT_EQ(v.liveVoxels(), 4u);
  EXPECT_EQ(v.reachRemovedVoxels(), 0u);
  EXPECT_EQ(v.removeBeyond(far, 1.0, kWholeRing), 4u) << "the same map does delete for a usable request";
}

// The deletion cannot change the current scan's registration: every query within range R of the lidar origin finds
// exactly the neighbours it found before, at the deployed geometry, in a random map that reaches well past the radius.
TEST(IvoxReach, NoQueryWithinRangeLosesOrGainsANeighbour)
{
  std::mt19937 rng(20261130u);
  std::uniform_real_distribution<double> unit(-1.0, 1.0);
  for (int trial = 0; trial < 3; ++trial) {
    Ivox v;
    v.Init(0.3f, 26, 50, 2000000);
    v.set_downsample_param(0.3f);
    const double range = 6.0;
    const Eigen::Vector3d origin(unit(rng), unit(rng), unit(rng));
    Cloud points;
    for (int i = 0; i < 80000; ++i) {
      const Eigen::Vector3d p = origin + 10.0 * Eigen::Vector3d(unit(rng), unit(rng), unit(rng));
      points.push_back(pointAt(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z())));
    }
    v.Add_Points(points, true);
    // Queries inside the range, half of them on its boundary where the margin is thinnest.
    std::vector<pcl::PointXYZ> queries;
    while (queries.size() < 4000) {
      Eigen::Vector3d d(unit(rng), unit(rng), unit(rng));
      if (d.norm() > 1.0 || d.norm() < 1e-3)
        continue;
      if (queries.size() % 2 == 0)
        d.normalize();
      const Eigen::Vector3d q = origin + range * d * (1.0 - 1e-6);
      queries.push_back(pointAt(static_cast<float>(q.x()), static_cast<float>(q.y()), static_cast<float>(q.z())));
    }
    std::vector<Cloud> before(queries.size());
    std::vector<std::vector<float>> before_d(queries.size());
    for (std::size_t i = 0; i < queries.size(); ++i)
      v.Nearest_Search(queries[i], 5, before[i], before_d[i]);
    const std::size_t voxels = v.liveVoxels();
    const double radius = fast_lio::mapReachRadius(range, range, v.voxelEdge());
    const std::size_t removed = v.removeBeyond(origin, radius, kWholeRing);
    ASSERT_GT(removed, voxels / 4) << "the map must reach well past the radius for this to test anything";
    for (std::size_t i = 0; i < queries.size(); ++i) {
      Cloud after;
      std::vector<float> after_d;
      v.Nearest_Search(queries[i], 5, after, after_d);
      ASSERT_EQ(after.size(), before[i].size()) << trial << " " << i;
      for (std::size_t j = 0; j < after.size(); ++j)
        EXPECT_EQ(std::memcmp(&after[j], &before[i][j], sizeof(after[j])), 0) << trial << " " << i << " " << j;
      EXPECT_EQ(after_d, before_d[i]) << trial << " " << i;
    }
  }
}

TEST(IvoxEntryView, AVoxelOutOfReachLeavesTheViewAndTheOthersKeepTheirs)
{
  Ivox v = fineGrid();
  Cloud base = cloudOf({{0.15f, 0.5f, 0.5f}, {5.15f, 0.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(base, true), 2);
  ASSERT_TRUE(v.BeginEntryView());
  Cloud later = cloudOf({{0.35f, 0.5f, 0.5f}, {5.35f, 0.5f, 0.5f}});  // both voxels grow after the opening
  ASSERT_EQ(v.Add_Points(later, true), 2);
  const auto kept = pointAt(0.2f, 0.5f, 0.5f), gone = pointAt(5.2f, 0.5f, 0.5f);
  ASSERT_EQ(nearestXs(v, kept, true), (std::vector<float>{0.15f}));
  ASSERT_EQ(nearestXs(v, gone, true), (std::vector<float>{5.15f}));
  // From x = 0.5 a radius of 3 leaves the voxel centred at x = 5.5 out of reach.
  ASSERT_EQ(v.removeBeyond(Eigen::Vector3d(0.5, 0.5, 0.5), 3.0, kWholeRing), 1u);
  EXPECT_EQ(nearestXs(v, kept, true), (std::vector<float>{0.15f})) << "what the view held of the kept voxel";
  EXPECT_EQ(nearestXs(v, kept, false), (std::vector<float>{0.15f, 0.35f}));
  EXPECT_TRUE(nearestXs(v, gone, true).empty()) << "deleted: gone from the view with the map";
  // It comes back as a voxel created after the opening.
  Cloud back = cloudOf({{5.15f, 0.5f, 0.5f}});
  ASSERT_EQ(v.Add_Points(back, true), 1);
  EXPECT_TRUE(nearestXs(v, gone, true).empty());
  EXPECT_EQ(nearestXs(v, gone, false), (std::vector<float>{5.15f}));
}
