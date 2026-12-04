#include <cstddef>
#include <fstream>
#include <gtest/gtest.h>

#include "frontend_measurement.hpp"

#ifndef INSTANTIATE_TEST_SUITE_P
#define INSTANTIATE_TEST_SUITE_P INSTANTIATE_TEST_CASE_P
#endif

// The component's measurement model on a map, a scan and per-scan values this fixture owns. A scan's first
// evaluation searches the map, as the filter's first iteration does; a repeated one reuses the planes it cached.
namespace
{
class HModelScanBounds : public ::testing::TestWithParam<std::size_t>
{
protected:
  HModelScanBounds()
  {
    // A flat patch at z = 1 around (10, 0), 0.1 m apart: the neighbours of (10, 0, 1) fit a plane through it.
    PointVector patch;
    for (int i = -10; i <= 10; ++i) {
      for (int j = -10; j <= 10; ++j) {
        PointType point{};
        point.x = 10.0f + 0.1f * static_cast<float>(i);
        point.y = 0.1f * static_cast<float>(j);
        point.z = 1.0f;
        patch.push_back(point);
      }
    }
    map_.set_downsample_param(0.05f);
    map_.Build(patch);
    prior_.setIdentity();
  }

  // The node's order for a new scan: the scan reset, then the storage sized from the downsampled count. The scan's
  // points lie on the patch, or (rows = false) far from every map point. The floor is off: no wheel fit is asked.
  void prepare(std::size_t count, bool rows)
  {
    measurement_.beginScan();
    ASSERT_TRUE(measurement_.prepareScan(count, point_count_));
    ASSERT_EQ(point_count_, static_cast<int>(count));
    body_.resize(count);
    world_.resize(count);
    measurement_.resizeNormals(count);
    measurement_.resizeNeighbours(count);
    ASSERT_EQ(measurement_.nearestPoints().size(), count);
    for (std::size_t i = 0; i < count; ++i) {
      PointType point{};
      point.x = rows ? 10.0f : 1000.0f;
      point.z = 1.0f;
      point.intensity = static_cast<float>(i);
      body_[i] = point;
    }
    iterations_ = 0;
  }

  void evaluate(std::size_t count, bool rows, bool search)
  {
    esekfom::dyn_share_datastruct<double> data;
    data.converge = search;
    data.valid = true;
    const fast_lio::MeasurementInputs inputs{prior_, map_, body_, world_, point_count_, scan_end_time_, 0.0, false};
    const fast_lio::MeasurementOutputs outputs{
      effective_rows_, iterations_, mean_residual_, false, dump_iteration_, dump_rows_, dump_iterations_};
    measurement_.evaluate(state_, data, inputs, outputs);
    EXPECT_EQ(effective_rows_, rows ? static_cast<int>(count) : 0);
    ASSERT_EQ(measurement_.effectCloud().size(), rows ? count : 0u);
    if (rows) {
      EXPECT_EQ(measurement_.effectCloud().back().intensity, static_cast<float>(count - 1));
      EXPECT_NEAR(mean_residual_, 0.0, 1e-5);
      EXPECT_EQ(data.h_x.rows(), static_cast<int>(count));
      EXPECT_TRUE(data.h_x.allFinite());
      EXPECT_TRUE(data.h.allFinite());
    } else {
      EXPECT_FALSE(data.valid);
    }
  }

  const fast_lio::FrontendParams params_{};  // the defaults, as a node that read no parameter holds them
  fast_lio::FrontendMeasurement measurement_{params_};
  MapBackend map_;
  fast_lio::PriorCovariance prior_;
  PointCloudXYZI body_, world_;
  state_ikfom state_;
  int point_count_ = 0, effective_rows_ = 0, iterations_ = 0, dump_iteration_ = 0;
  double mean_residual_ = 0.0, scan_end_time_ = 1.0;
  std::ofstream dump_rows_, dump_iterations_;
};

TEST_P(HModelScanBounds, RowsAndSecondIteration)
{
  const auto count = GetParam();
  prepare(count, true);
  evaluate(count, true, true);
  evaluate(count, true, false);
  EXPECT_EQ(iterations_, 2);
}

TEST_P(HModelScanBounds, NoRowsAfterPreviousPositiveScan)
{
  const auto count = GetParam();
  prepare(count, true);
  evaluate(count, true, true);
  prepare(count, false);
  evaluate(count, false, true);
  evaluate(count, false, false);
}

TEST_F(HModelScanBounds, LargeSmallLargeUsesProductionPreparation)
{
  for (const std::size_t count : {100001u, 99999u, 100000u, 100001u}) {
    prepare(count, true);
    evaluate(count, true, true);
  }
}

INSTANTIATE_TEST_SUITE_P(FormerFixedArrayBoundary, HModelScanBounds, ::testing::Values(99999u, 100000u, 100001u));

constexpr double kSheetX = 10.0;
constexpr double kSheetHeight = 0.15;
constexpr double kSheetCurvature = 0.05;
constexpr double kScanAboveSheet = 0.01;
constexpr double kLift = 3.0;
constexpr double kFacingTolerance = 1e-3;

// The height of a gently curved sheet over (x, y). Its tangent plane at x = 10 passes through the point right
// below the viewpoint at the sheet's zero height; the tangent planes on either side of x = 10 pass above and
// below that point.
double sheetHeight(double x)
{
  const double u = x - kSheetX;
  return kSheetHeight + (kSheetHeight / kSheetX) * u + kSheetCurvature * u * u;
}

// Points 0.1 m apart over the sheet, columns first..last along x and -reach..reach along y around (10.05, 0.15).
PointVector sheetPoints(int first, int last, int reach, double above)
{
  PointVector points;
  for (int i = first; i <= last; ++i) {
    for (int j = -reach; j <= reach; ++j) {
      PointType point{};
      point.x = 10.05f + 0.1f * static_cast<float>(i);
      point.y = 0.15f + 0.1f * static_cast<float>(j);
      point.z = static_cast<float>(sheetHeight(point.x) + above);
      points.push_back(point);
    }
  }
  return points;
}

// The voxel the plane fitted to a point's neighbours belongs to: the one of their centre.
lio_slam_core::VoxelClusterKey fitVoxel(const PointVector & support)
{
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  for (int j = 0; j < NUM_MATCH_POINTS; ++j)
    center += Eigen::Vector3d(support[j].x, support[j].y, support[j].z) / NUM_MATCH_POINTS;
  return lio_slam_core::voxelClusterKeyFromPoint(center);
}

struct SheetEquations
{
  Eigen::Matrix<double, 6, 6> G = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
  bool faces_up = false, faces_down = false, one_voxel = true;
};

// The pose equations of nine points 1 cm above the sheet, three by three inside one voxel, matched against a map
// of the sheet alone. Sheet and viewpoint are raised by lift together: the scan and what it sees stay the same,
// and only the world origin moves against them.
SheetEquations sheetEquations(double lift)
{
  const fast_lio::FrontendParams params{};
  fast_lio::FrontendMeasurement measurement{params};
  MapBackend map;
  PointVector sheet = sheetPoints(-5, 7, 5, lift);
  map.set_downsample_param(0.05f);
  map.Build(sheet);
  PointCloudXYZI body, world;
  for (const PointType & point : sheetPoints(-1, 1, 1, kScanAboveSheet))
    body.push_back(point);
  const std::size_t count = body.size();
  world.resize(count);
  fast_lio::PriorCovariance prior;
  prior.setIdentity();
  state_ikfom state;
  state.pos[2] = lift;
  int point_count = 0, effective_rows = 0, iterations = 0, dump_iteration = 0;
  double mean_residual = 0.0;
  std::ofstream dump_rows, dump_iterations;
  measurement.beginScan();
  EXPECT_TRUE(measurement.prepareScan(count, point_count));
  measurement.resizeNormals(count);
  measurement.resizeNeighbours(count);
  esekfom::dyn_share_datastruct<double> data;
  data.converge = true;
  data.valid = true;
  const fast_lio::MeasurementInputs inputs{prior, map, body, world, point_count, 1.0, 0.0, false};
  const fast_lio::MeasurementOutputs outputs{
    effective_rows, iterations, mean_residual, false, dump_iteration, dump_rows, dump_iterations};
  measurement.evaluate(state, data, inputs, outputs);
  SheetEquations out;
  if (effective_rows != static_cast<int>(count) || measurement.poseEquations() == nullptr) {
    ADD_FAILURE() << effective_rows << " rows of " << count << " at lift " << lift;
    return out;
  }
  out.G = measurement.poseEquations()->G;
  out.b = measurement.poseEquations()->b;
  for (std::size_t i = 0; i < count; ++i) {
    (data.h_x(static_cast<Eigen::Index>(i), 2) > 0.0 ? out.faces_up : out.faces_down) = true;
    out.one_voxel =
      out.one_voxel && fitVoxel(measurement.nearestPoints()[i]) == fitVoxel(measurement.nearestPoints()[0]);
  }
  return out;
}

// A plane fit faces the world origin, so the fits of a surface whose tangent planes pass on both sides of the
// origin face both ways, though they share a voxel and with it one error of their plane. The update weighs
// such a scan as it weighs the same scan where the origin lies far to one side and every fit faces one way.
TEST(ClusterRowFacing, RowsOfOneVoxelFacingBothWaysWeighAsRowsFacingOneWay)
{
  const SheetEquations mixed = sheetEquations(0.0);
  const SheetEquations uniform = sheetEquations(kLift);
  ASSERT_TRUE(mixed.one_voxel && uniform.one_voxel) << "the rows are not of one voxel";
  ASSERT_TRUE(mixed.faces_up && mixed.faces_down) << "every fit at the origin's height faces one way";
  ASSERT_NE(uniform.faces_up, uniform.faces_down) << "the fits far above the origin face both ways";
  ASSERT_GT(uniform.b.norm(), 0.0);
  EXPECT_LT((mixed.G - uniform.G).norm(), kFacingTolerance * uniform.G.norm());
  EXPECT_LT((mixed.b - uniform.b).norm(), kFacingTolerance * uniform.b.norm());
}
}  // namespace
