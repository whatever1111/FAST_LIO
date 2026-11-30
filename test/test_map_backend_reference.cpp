// The front end's first local reference: the normal initial map build has to leave the map backend holding points.
// Both backends are checked in every build, whichever one the node is compiled with.

#include <pcl/point_types.h>

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

#include "map_backend_reference.hpp"
#include "map_reach.hpp"

namespace
{
using PointType = pcl::PointXYZINormal;
using Ivox = lio_ivox::IVox<PointType>;
using KdTree = KD_TREE<PointType>;
using Points = std::vector<PointType, Eigen::aligned_allocator<PointType>>;

PointType at(float x, float y, float z)
{
  PointType p;
  p.x = x;
  p.y = y;
  p.z = z;
  return p;
}

// A scan's downsampled points on a 2 m x 2 m patch of ground, 0.1 m apart.
Points ground()
{
  Points points;
  for (int i = 0; i < 20; ++i) {
    for (int j = 0; j < 20; ++j)
      points.push_back(at(0.1f * static_cast<float>(i), 0.1f * static_cast<float>(j), 0.0f));
  }
  return points;
}

// Points iVox skips: non-finite coordinates, and positions whose voxel index leaves the int range at the node's
// map grid (0.5 m voxels, 0.05 m dedup grid).
Points unplaceable()
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  return Points{at(nan, 0.0f, 0.0f),
                at(0.0f, nan, 0.0f),
                at(0.0f, 0.0f, nan),
                at(inf, 0.0f, 0.0f),
                at(0.0f, -inf, 1.0f),
                at(2.0e8f, 0.0f, 0.0f),
                at(0.0f, -3.0e9f, 0.0f)};
}

void configure(Ivox * map)
{
  map->Init(0.5f, 26, 50, 5000000u);
  map->set_downsample_param(0.05f);
}
}  // namespace

TEST(MapBackendReference, IvoxHoldsPointsOnlyWhenTheBuildPlacedOne)
{
  Ivox map;
  configure(&map);
  EXPECT_FALSE(fast_lio::mapBackendHoldsPoints(map)) << "never built";
  Points none;
  map.Build(none);
  EXPECT_FALSE(fast_lio::mapBackendHoldsPoints(map)) << "built from nothing";
  Points rejected = unplaceable();
  map.Build(rejected);
  EXPECT_FALSE(fast_lio::mapBackendHoldsPoints(map)) << "built from points it skipped, every one";
  EXPECT_EQ(map.size(), 0);

  Points scan = ground();
  map.Build(scan);
  EXPECT_TRUE(fast_lio::mapBackendHoldsPoints(map));
  EXPECT_GT(map.size(), 0);

  // One point it can place among those it cannot is a map.
  Points mixed = unplaceable();
  mixed.push_back(at(1.0f, 2.0f, 0.5f));
  map.Build(mixed);
  EXPECT_TRUE(fast_lio::mapBackendHoldsPoints(map));
  EXPECT_EQ(map.size(), 1);

  // A build clears first: rebuilt from rejected points, the map that was there is gone.
  rejected = unplaceable();
  map.Build(rejected);
  EXPECT_FALSE(fast_lio::mapBackendHoldsPoints(map));
}

TEST(MapBackendReference, IkdTreeHoldsPointsOnlyWhenTheBuildHadOne)
{
  auto map = std::make_unique<KdTree>();
  EXPECT_FALSE(fast_lio::mapBackendHoldsPoints(*map)) << "never built";
  map->Build(Points());
  EXPECT_FALSE(fast_lio::mapBackendHoldsPoints(*map)) << "built from nothing";
  map->Build(ground());
  EXPECT_TRUE(fast_lio::mapBackendHoldsPoints(*map));
  EXPECT_GT(map->size(), 0);
  // A build deletes the tree first: rebuilt from nothing, nothing is left.
  map->Build(Points());
  EXPECT_FALSE(fast_lio::mapBackendHoldsPoints(*map));
}

TEST(MapBackendReference, IkdTreeReportsPointIdentityUnsupported)
{
  auto map = std::make_unique<KdTree>();
  auto directMap = std::make_unique<KdTree>();
  auto points = ground();
  EXPECT_EQ(fast_lio::enableMapPointIdentity(*map, true), fast_lio::MapIdentityStatus::kUnsupportedBackend);
  EXPECT_EQ(fast_lio::mapPointIdentityStatus(*map), fast_lio::MapIdentityStatus::kUnsupportedBackend);
  EXPECT_FALSE(fast_lio::mapGeneration(*map));
  EXPECT_FALSE(fast_lio::priorBatchSeq(*map));
  fast_lio::buildScanMap(*map, points, 12, 2);
  directMap->Build(points);
  EXPECT_EQ(map->size(), directMap->size());
  Points seed{at(10, 0, 0)}, downsampled{at(20, 0, 0)}, direct{at(30, 0, 0)};
  fast_lio::addScanSeed(*map, seed, 13);
  directMap->Add_Points(seed, true);
  EXPECT_EQ(map->size(), directMap->size());
  fast_lio::stageMapProvenance(*map, fast_lio::beginScanProvenance(true, 14, 1));
  fast_lio::addStagedPoints(*map, downsampled, direct);
  directMap->Add_Points(downsampled, true);
  directMap->Add_Points(direct, false);
  EXPECT_EQ(map->size(), directMap->size());
  Points near, expected;
  std::vector<float> distances, expectedDistances;
  std::vector<fast_lio::MapPointIdentity> ids(1);
  EXPECT_EQ(fast_lio::nearestSearchIdentified(*map, points[0], 5, near, distances, ids),
            fast_lio::MapIdentityStatus::kUnsupportedBackend);
  map->Nearest_Search(points[0], 5, expected, expectedDistances);
  EXPECT_TRUE(ids.empty());
  ASSERT_EQ(near.size(), expected.size());
  for (std::size_t i = 0; i < near.size(); ++i) {
    EXPECT_FLOAT_EQ(near[i].x, expected[i].x);
    EXPECT_FLOAT_EQ(near[i].y, expected[i].y);
    EXPECT_FLOAT_EQ(near[i].z, expected[i].z);
  }
  EXPECT_EQ(distances, expectedDistances);
}

TEST(MapBackendReference, IvoxSeedsCarryTheScanThatBuiltThem)
{
  Ivox map;
  configure(&map);
  EXPECT_EQ(fast_lio::enableMapPointIdentity(map, false), fast_lio::MapIdentityStatus::kDisabled);
  EXPECT_EQ(fast_lio::enableMapPointIdentity(map, true), fast_lio::MapIdentityStatus::kOk);
  EXPECT_EQ(fast_lio::mapPointIdentityStatus(map), fast_lio::MapIdentityStatus::kOk);
  Points points{at(0, 0, 0), at(10, 0, 0)};
  fast_lio::buildScanMap(map, points, 12);
  EXPECT_EQ(fast_lio::mapGeneration(map), 1u);
  EXPECT_EQ(fast_lio::priorBatchSeq(map), 0u);
  Points extra{at(20, 0, 0)};
  fast_lio::addScanSeed(map, extra, 13);
  for (std::uint32_t i = 0; i < points.size(); ++i) {
    Points near;
    std::vector<float> distances;
    std::vector<fast_lio::MapPointIdentity> ids;
    EXPECT_EQ(fast_lio::nearestSearchIdentified(map, points[i], 1, near, distances, ids),
              fast_lio::MapIdentityStatus::kOk);
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(ids[0].origin, fast_lio::MapPointOrigin::kScanSeed);
    EXPECT_EQ(ids[0].frame_seq, 12u);
    EXPECT_EQ(ids[0].point_index, i);
  }
}

// The reach deletion is iVox's: ikd-Tree bounds its map with its own box deletion, so there its voxel edge of 0 gives
// an infinite reach radius and every reach call leaves the map and the trace as they were.
TEST(MapBackendReference, OnlyIvoxDeletesWhatIsOutOfReach)
{
  const Eigen::Vector3d far(1000.0, 0.0, 0.0);
  std::vector<fast_lio::WritePoseKey> retired;

  auto tree = std::make_unique<KdTree>();
  tree->Build(ground());
  const int held = tree->size();
  EXPECT_TRUE(std::isinf(fast_lio::MapReach().radius(60.0, fast_lio::mapVoxelEdge(*tree))));
  fast_lio::stageMapReach(*tree, far, 1.0);
  EXPECT_EQ(fast_lio::applyStagedMapReach(*tree), 0u);
  EXPECT_EQ(tree->size(), held);
  const auto tree_trace = fast_lio::takeMapTrace(*tree);
  EXPECT_EQ(tree_trace.removed_voxels, 0u);
  EXPECT_EQ(tree_trace.live_voxels, 0u);
  EXPECT_EQ(tree_trace.live_write_poses, 0u);
  fast_lio::takeRetiredWritePoses(*tree, retired);
  EXPECT_TRUE(retired.empty());

  Ivox map;
  configure(&map);
  ASSERT_EQ(fast_lio::enableMapPointIdentity(map, true), fast_lio::MapIdentityStatus::kOk);
  auto points = ground();
  fast_lio::buildScanMap(map, points, 12);
  EXPECT_DOUBLE_EQ(fast_lio::mapVoxelEdge(map), 0.5);
  const std::size_t voxels = map.liveVoxels();
  ASSERT_GT(voxels, 0u);
  EXPECT_EQ(fast_lio::takeMapTrace(map).live_write_poses, 1u);
  fast_lio::stageMapReach(map, far, 1.0);
  EXPECT_EQ(fast_lio::applyStagedMapReach(map), voxels);
  EXPECT_FALSE(fast_lio::mapBackendHoldsPoints(map));
  const auto trace = fast_lio::takeMapTrace(map);
  EXPECT_EQ(trace.removed_voxels, voxels);
  EXPECT_EQ(trace.live_voxels, 0u);
  EXPECT_EQ(trace.live_write_poses, 0u);
  EXPECT_EQ(fast_lio::takeMapTrace(map).removed_voxels, 0u) << "the trace takes what it reports";
  fast_lio::takeRetiredWritePoses(map, retired);
  ASSERT_EQ(retired.size(), 1u);
  EXPECT_EQ(retired[0], (fast_lio::WritePoseKey{12, 1, fast_lio::MapPointOrigin::kScanSeed}));
}
