#include <Eigen/Cholesky>

#include <cstring>
#include <gtest/gtest.h>

#include "frontend_export_witness.hpp"
#include "frontend_measurement.hpp"

namespace
{
using namespace fast_lio;
using fe::Matrix6d;

fe::RevisitGateEvaluation revisit(std::uint64_t refs,
                                  const Eigen::Matrix3d & moment,
                                  double residual,
                                  const Eigen::Vector3d & position = Eigen::Vector3d::Zero())
{
  fe::RevisitGateInput gate;
  gate.relCovAnchorToScan = Matrix6d::Zero();
  gate.effectiveFeatureCount = 250;
  gate.meanPlaneResidualM = 0.01;
  gate.candidateGeometry = {true, refs, 100, 2, residual * refs, moment * refs};
  fe::SpatialAnchorRecord anchor;
  anchor.positionOdom = position;
  return fe::evaluateRevisitGate(anchor, 11.0, gate, fe::B2CappedConfig::schemeBeta());
}

TEST(SpatialKeyframeWitness, LongRevisitRequiresAllThreeConditions)
{
  const Eigen::Matrix3d corridor = Eigen::Vector3d(0.5, 0.5, 0).asDiagonal();
  const Eigen::Matrix3d curb = Eigen::Vector3d(0.1, 0, 0.9).asDiagonal();
  EXPECT_TRUE(revisit(50, corridor, 0.045).passed);
  EXPECT_TRUE(revisit(70, curb, 0.0096).passed);
  for (double noise : {0.0, 0.015, 0.030}) {
    // Opposing wall normals contribute the same outer product. Noise tilts each fit
    // by atan(2 noise / 0.5 m); opposite tilts cancel their off-diagonal moments.
    const double sin2 = std::pow(std::sin(std::atan(2.0 * noise / 0.5)), 2);
    const auto gate = revisit(80, Eigen::Vector3d(1 - sin2, sin2, 0).asDiagonal(), 0.01);
    EXPECT_TRUE(gate.concentrationOk && gate.candidateResidualOk);
    EXPECT_FALSE(gate.normalObservabilityOk);
  }
  EXPECT_FALSE(revisit(49, corridor, 0.01).concentrationOk);
  EXPECT_FALSE(revisit(60, corridor, 0.046).candidateResidualOk);
  const double boundary = 2.0 * 0.045 * 0.045 / 0.25;
  EXPECT_FALSE(revisit(64, Eigen::Vector3d(1 - boundary, boundary, 0).asDiagonal(), 0.01).normalObservabilityOk);
  const Eigen::Matrix3d rotation = Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 3, -2).normalized()).toRotationMatrix();
  EXPECT_TRUE(revisit(50, rotation * curb * rotation.transpose(), 0.045, Eigen::Vector3d(19, 3, -18)).passed);
  fe::RevisitGateInput missing;
  missing.effectiveFeatureCount = 250;
  missing.candidateGeometry = {true, 64, 100, 2, 0.0, 64 * corridor};
  const auto noCov = fe::evaluateRevisitGate({}, 11.0, missing, fe::B2CappedConfig::schemeBeta());
  EXPECT_TRUE(noCov.oneHopShareOk);
  EXPECT_FALSE(noCov.chi2Ok || noCov.sigma10mOk);
}

struct Point
{
  double x, y, z;
};
Eigen::Vector4d fit(const TlsSupport5 & support, PlaneFitEigen * eigen = nullptr)
{
  std::array<Point, 5> points;
  for (std::size_t j = 0; j < points.size(); ++j)
    points[j] = {support[j].x(), support[j].y(), support[j].z()};
  Eigen::Vector4d plane = Eigen::Vector4d::Zero();
  EXPECT_TRUE(fitPlane<5>(points, 0.1, plane, eigen));
  return plane;
}

TEST(SpatialKeyframeWitness, TlsSupportAndRigidCrossBlockMatchRefittedResidual)
{
  TlsSupport5 p{{{0, 0, 1.02}, {0.4, 0, 1.04}, {0, 0.6, 1.08}, {-0.5, 0, 0.97}, {0, -0.3, 0.99}}};
  const Eigen::Vector3d q(0.14, 0.12, 1.13), anchor(-1, 0.4, 0.8);
  PlaneFitEigen eigen;
  const Eigen::Vector3d n = fit(p, &eigen).head<3>();
  TlsSupport5 gradient;
  ASSERT_TRUE(computeTls5SupportGradients(p, q, n, eigen, gradient));
  fe::Vector6d b = fe::Vector6d::Zero(), h;
  h << n, q.cross(n);
  constexpr double step = 1e-6;
  for (std::size_t j = 0; j < p.size(); ++j) {
    for (int axis = 0; axis < 3; ++axis) {
      auto plus = p, minus = p;
      plus[j][axis] += step;
      minus[j][axis] -= step;
      const double diff = (fit(plus) - fit(minus)).dot(q.homogeneous()) / (2 * step);
      EXPECT_NEAR(gradient[j][axis], diff, 1e-8);
    }
    b.head<3>() += gradient[j];
    b.tail<3>() += (p[j] - anchor).cross(gradient[j]);
  }
  Eigen::Vector3d t(0.3, -0.5, 0.17), omega(-0.2, 0.4, 0.8);
  fe::Vector6d dx, da;
  dx << t, omega;
  da << t + omega.cross(anchor), omega;
  EXPECT_NEAR(h.dot(dx) + b.dot(da), 0.0, 1e-13);
  const Matrix6d block = h * b.transpose();
  for (int axis = 0; axis < 6; ++axis) {
    auto plus = p, minus = p;
    for (std::size_t j = 0; j < p.size(); ++j) {
      Eigen::Vector3d delta = Eigen::Vector3d::Unit(axis % 3);
      if (axis >= 3)
        delta = delta.cross(p[j] - anchor).eval();
      plus[j] += step * delta;
      minus[j] -= step * delta;
    }
    const double diff = (fit(plus) - fit(minus)).dot(q.homogeneous()) / (2 * step);
    EXPECT_LT((block.col(axis) - h * diff).cwiseAbs().maxCoeff(), 1e-8);
  }
  eigen.lambda1 = eigen.lambda0;
  EXPECT_FALSE(computeTls5SupportGradients(p, q, n, eigen, gradient));
}

void compareGain(int rows, bool extrinsic, bool consider)
{
  const Eigen::Matrix3d rot = Eigen::AngleAxisd(0.52, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const auto lift = lidarPoseLift(rot, rot.transpose(), Eigen::Vector3d(-0.3, 0.15, 0.2), extrinsic);
  const Eigen::MatrixXd h = Eigen::MatrixXd::Random(rows, 6);
  Eigen::MatrixXd model = Eigen::MatrixXd::Zero(rows, 23);
  model.leftCols(12) = h * lift.transpose();
  const Eigen::MatrixXd support = Eigen::MatrixXd::Random(rows, 6);
  Eigen::Matrix<double, 23, 23> p = Eigen::Matrix<double, 23, 23>::Random();
  p = (0.02 * p * p.transpose()).eval();
  if (rows >= 23)
    p.diagonal().array() += 0.1;
  else {
    p.bottomRows<2>().setZero();
    p.rightCols<2>().setZero();
  }
  GainProjection projection = GainProjection::Random();
  if (consider)
    projection.middleCols<2>(3).setZero();
  constexpr double variance = 0.21;
  const Eigen::MatrixXd innovation = model * p * model.transpose() + variance * Eigen::MatrixXd::Identity(rows, rows);
  const Eigen::MatrixXd oracle = projection * p * model.transpose() * innovation.ldlt().solve(support);
  GainLeft18x6 gain;
  if (rows < 23) {
    gain = smallRowGainLeft(projection, p, lift, h.transpose() * h, variance);
  } else {
    const Eigen::MatrixXd information = variance * p.inverse() + model.transpose() * model;
    gain = largeRowGainLeft(projection, information.inverse().leftCols(12), lift);
  }
  EXPECT_LT((gain * (h.transpose() * support) - oracle).cwiseAbs().maxCoeff(), 1e-11);
}

TEST(SpatialKeyframeWitness, GainMatchesAppliedDenseRows)
{
  compareGain(7, true, false);
  compareGain(204, true, true);
  compareGain(204, true, false);
  compareGain(1000, false, false);
}

TEST(SpatialKeyframeWitness, RetiredSeedSlotReturnsAndMapResetClearsOverflow)
{
  FrontendExportCompanionHost host;
  host.configure(0.5);
  const auto seed = [&](std::uint64_t seq, std::uint32_t generation) {
    host.onSeedCommitted(seq, generation, 0.1 * seq, Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
  };
  seed(1, 1);
  const auto * batch = host.manager().lookupWriteBatchShortCov({1, 1, 1});
  ASSERT_NE(batch, nullptr);
  const auto slot = batch->anchorSlot;
  EXPECT_TRUE(batch->deltaSigmaOdom.isZero(0.0));
  host.onRetired({{1, 1, MapPointOrigin::kScanSeed}});
  seed(2, 1);
  ASSERT_EQ(host.manager().lookupWriteBatchShortCov({2, 1, 1})->anchorSlot, slot);
  const auto cap = fe::kSchemeBetaMaxSpatialKeyframes;
  for (int seq = 3; seq <= cap + 2; ++seq)
    seed(seq, 1);
  EXPECT_TRUE(host.overflowLatched());
  EXPECT_EQ(host.manager().activeAnchorCount(), static_cast<std::size_t>(cap));
  host.onMapReset(2, true);
  EXPECT_FALSE(host.overflowLatched());
  seed(1, 2);
  EXPECT_EQ(host.manager().activeAnchorCount(), 1U);
}

struct WitnessScanFixture
{
  FrontendParams params;
  FrontendMeasurement measurement{params};
  FrontendExportCompanionHost host;
  MapBackend map;
  esekfom::esekf<state_ikfom, 12, input_ikfom> filter;
  PointCloudXYZI body, world;
  int count = 0, effective = 0, iterations = 0, dumpIteration = 0;
  double residual = 0.0;
  std::ofstream dump;

  void evaluate(state_ikfom & state, esekfom::dyn_share_datastruct<double> & data)
  {
    measurement.evaluate(state,
                         data,
                         {filter.get_P(), map, body, world, count, 1.0, 0.0, false},
                         {effective, iterations, residual, false, dumpIteration, dump, dump});
  }

  void run(bool identified)
  {
    host.configure(0.5);
    map.set_downsample_param(0.05f);
    enableMapPointIdentity(map, identified);
    PointVector patch;
    for (int x = -3; x <= 3; ++x) {
      for (int y = -3; y <= 3; ++y) {
        PointType p{};
        p.x = 10.0f + 0.1f * x;
        p.y = 0.1f * y;
        p.z = 1.0f;
        patch.push_back(p);
      }
    }
    buildScanMap(map, patch, 1);
    if (identified)
      host.onSeedCommitted(1, *mapGeneration(map), 0.0, Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
    std::array<double, 23> epsilon;
    epsilon.fill(0.001);
    filter.init_dyn_share_context(
      nullptr,
      nullptr,
      nullptr,
      [](void * context, state_ikfom & state, esekfom::dyn_share_datastruct<double> & data) {
        static_cast<WitnessScanFixture *>(context)->evaluate(state, data);
      },
      this,
      3,
      epsilon.data());
    for (int scan = 2; scan <= 3; ++scan) {
      measurement.beginScan();
      ASSERT_TRUE(measurement.prepareScan(1024, count));
      measurement.resizeNormals(count);
      measurement.resizeNeighbours(count);
      body.resize(count);
      world.resize(count);
      for (int i = 0; i < count; ++i) {
        body[i] = patch[static_cast<std::size_t>(i) % patch.size()];
        body[i].z += 0.01f;
      }
      double solveTime = 0;
      filter.update_iterated_dyn_share_modified(0.001, solveTime);
      ASSERT_EQ(effective, count);
      if (identified) {
        // A later empty evaluation replaces the nearest-search scratch but cannot erase the last accepted rows.
        state_ikfom bad = filter.get_x();
        bad.pos.x() += 100;
        esekfom::dyn_share_datastruct<double> empty;
        empty.valid = true;
        empty.converge = true;
        evaluate(bad, empty);
        ASSERT_FALSE(empty.valid);
        FrameAnchorBlocks blocks;
        measurement.collectCompanionLidarWitness(host.manager(), blocks);
        ASSERT_EQ(blocks.status, WitnessCollectStatus::kOk);
        ASSERT_EQ(blocks.hit.size(), 1U);
        EXPECT_EQ(blocks.totalRefs, 5120U);
        EXPECT_EQ(blocks.hit.front().directRefs, blocks.totalRefs);
        const auto & block = blocks.hit.front();
        EXPECT_NEAR(block.sumNormalOuter(2, 2), 5120.0, 1e-9);
        EXPECT_NEAR(block.crossNormal(2, 2), -1024.0, 1e-9);
      }
      PublishedWitnessScan sample;
      sample.scanSeq = scan;
      sample.anchor.currentMapGeneration = *mapGeneration(map);
      sample.anchor.scanTimeSec = scan * 0.1;
      sample.mapWrite = true;
      host.afterPublished(measurement, sample, false);
    }
  }
};

TEST(SpatialKeyframeWitness, IdentityAndParallelCollectionPreserveFilterStateAndCovarianceBits)
{
  auto off = std::make_unique<WitnessScanFixture>();
  auto on = std::make_unique<WitnessScanFixture>();
  off->run(false);
  on->run(true);
  EXPECT_EQ(off->host.manager().activeAnchorCount(), 0U);
  const auto values = [](const state_ikfom & x) {
    Eigen::Matrix<double, 26, 1> packed;
    packed << x.pos, x.rot.coeffs(), x.offset_R_L_I.coeffs(), x.offset_T_L_I, x.vel, x.bg, x.ba, x.grav[0], x.grav[1],
      x.grav[2];
    return packed;
  };
  const auto offState = values(off->filter.get_x()), onState = values(on->filter.get_x());
  EXPECT_EQ(std::memcmp(offState.data(), onState.data(), sizeof(double) * offState.size()), 0);
  const auto & p = off->filter.get_P();
  EXPECT_EQ(std::memcmp(p.data(), on->filter.get_P().data(), sizeof(double) * p.size()), 0);
}
}  // namespace
