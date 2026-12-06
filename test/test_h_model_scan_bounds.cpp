#include <cstddef>
#include <fstream>
#include <gtest/gtest.h>
#include <vector>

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
    const fast_lio::MeasurementInputs inputs{
      prior_, map_, body_, world_, point_count_, scan_end_time_, 0.0, false, deskew_};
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
  const fast_lio::ScanDeskewSummary deskew_{};  // no IMU step: no deskew noise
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
  const fast_lio::ScanDeskewSummary deskew{};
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
  const fast_lio::MeasurementInputs inputs{prior, map, body, world, point_count, 1.0, 0.0, false, deskew};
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

constexpr double kFloorBelow = 1.0;
constexpr double kRaised = 0.155;

struct PoseEquations
{
  Eigen::Matrix<double, 6, 6> G = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
  std::vector<int> points;  // the scan's points the rows are of, in the rows' order
};

void expectSameBits(const PoseEquations & actual, const PoseEquations & expected)
{
  EXPECT_TRUE(actual.G == expected.G) << actual.G << "\nagainst\n" << expected.G;
  EXPECT_TRUE(actual.b == expected.b) << actual.b.transpose() << "\nagainst\n" << expected.b.transpose();
}

// The measurement model over a floor 1 m below the origin, 0.1 m apart, and a scan of points on it along x. A
// point's plane is fitted to its five nearest floor points, the same five from the origin's height and from
// kRaised above it, where the point lies that far off its plane: the row gate, which widens with the point's
// range, then drops the points nearer than about 1.67 m along x and keeps the others.
struct FloorScan
{
  explicit FloorScan(const std::vector<float> & along)
  {
    PointVector floor;
    for (int i = 0; i <= 18; ++i) {
      for (int j = -5; j <= 5; ++j) {
        PointType point{};
        point.x = 0.9f + 0.1f * static_cast<float>(i);
        point.y = 0.1f * static_cast<float>(j);
        point.z = -static_cast<float>(kFloorBelow);
        floor.push_back(point);
      }
    }
    map.set_downsample_param(0.05f);
    map.Build(floor);
    prior.setIdentity();
    for (std::size_t i = 0; i < along.size(); ++i) {
      PointType point{};
      point.x = along[i];
      point.y = 0.03f;
      point.z = -static_cast<float>(kFloorBelow);
      point.intensity = static_cast<float>(i);
      body.push_back(point);
    }
    world.resize(body.size());
    measurement.beginScan();
    EXPECT_TRUE(measurement.prepareScan(body.size(), point_count));
    measurement.resizeNormals(body.size());
    measurement.resizeNeighbours(body.size());
  }

  // One evaluation from raised above the origin, searching the floor or on the planes of the last search.
  PoseEquations evaluate(double raised, bool search)
  {
    state_ikfom state;
    state.pos[2] = raised;
    esekfom::dyn_share_datastruct<double> data;
    data.converge = search;
    data.valid = true;
    const fast_lio::MeasurementInputs inputs{prior, map, body, world, point_count, 1.0, 0.0, false, deskew};
    const fast_lio::MeasurementOutputs outputs{
      effective_rows, iterations, mean_residual, false, dump_iteration, dump_rows, dump_iterations};
    measurement.evaluate(state, data, inputs, outputs);
    PoseEquations out;
    if (!data.valid || measurement.poseEquations() == nullptr) {
      ADD_FAILURE() << "no rows from " << raised << " m above the origin";
      return out;
    }
    out.G = measurement.poseEquations()->G;
    out.b = measurement.poseEquations()->b;
    for (const PointType & point : measurement.effectCloud())
      out.points.push_back(static_cast<int>(point.intensity));
    return out;
  }

  const fast_lio::FrontendParams params{};
  fast_lio::FrontendMeasurement measurement{params};
  MapBackend map;
  fast_lio::PriorCovariance prior;
  const fast_lio::ScanDeskewSummary deskew{};
  PointCloudXYZI body, world;
  int point_count = 0, effective_rows = 0, iterations = 0, dump_iteration = 0;
  double mean_residual = 0.0;
  std::ofstream dump_rows, dump_iterations;
};

// Between two searches the evaluations keep each point's plane and the voxel it belongs to, and the rows change
// with the pose: a voxel loses its first row and takes its plane from the next, another loses every row and the
// voxels after it move up. What an evaluation leaves in the equations is its own rows alone: those of a scan
// that never held the dropped points, and those of a search at the same pose, bit for bit, whichever rows the
// evaluations before it had and whichever of them read a point's neighbours first.
TEST(EvaluationReuse, AnEvaluationsEquationsAreOfItsOwnRowsWhateverRowsTheOnesBeforeItHad)
{
  // Two points of one voxel, three of the next and three of the one after; the row gate drops the first four.
  const std::vector<float> along = {1.32f, 1.42f, 1.52f, 1.62f, 1.72f, 1.82f, 1.92f, 2.02f};
  const std::vector<int> every = {0, 1, 2, 3, 4, 5, 6, 7};
  const std::vector<int> far = {4, 5, 6, 7};

  FloorScan searched(along);
  const PoseEquations whole = searched.evaluate(0.0, true);
  ASSERT_EQ(whole.points, every);
  const auto voxel = [&](std::size_t point) {
    return fitVoxel(searched.measurement.nearestPoints()[point]);
  };
  ASSERT_TRUE(voxel(0) == voxel(1) && voxel(2) == voxel(3) && voxel(3) == voxel(4) && voxel(5) == voxel(6) &&
              voxel(6) == voxel(7));
  ASSERT_FALSE(voxel(1) == voxel(2) || voxel(4) == voxel(5) || voxel(0) == voxel(7));

  // The scan of the kept points alone: the dropped ones were never in it.
  FloorScan kept_alone({along[4], along[5], along[6], along[7]});
  ASSERT_EQ(kept_alone.evaluate(0.0, true).points, std::vector<int>({0, 1, 2, 3}));
  const PoseEquations kept = kept_alone.evaluate(kRaised, false);
  ASSERT_EQ(kept.points, std::vector<int>({0, 1, 2, 3}));
  ASSERT_FALSE(kept.G == whole.G) << "the dropped rows carry nothing";

  // The first search finds the far rows alone; the near ones are first read by an evaluation that searches
  // nothing, after the voxels of the far ones.
  FloorScan scan(along);
  const PoseEquations first = scan.evaluate(kRaised, true);
  ASSERT_EQ(first.points, far);
  expectSameBits(first, kept);
  const PoseEquations back = scan.evaluate(0.0, false);
  ASSERT_EQ(back.points, every);
  expectSameBits(back, whole);
  const PoseEquations dropped = scan.evaluate(kRaised, false);
  ASSERT_EQ(dropped.points, far);
  expectSameBits(dropped, kept);
  const PoseEquations again = scan.evaluate(0.0, true);
  ASSERT_EQ(again.points, every);
  expectSameBits(again, whole);
}
}  // namespace
