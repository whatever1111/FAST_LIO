#include <Eigen/Cholesky>

#include <cstring>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <gtest/gtest.h>
#include <sstream>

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

// The dense gain of the rows h applied to the anchor-side rows `support`, against the 18x6 left factor applied to
// the reduced block `cross`: the largest difference. The reduction is exact when cross is h^T support.
double gainProductError(
  const Eigen::MatrixXd & h, const Eigen::MatrixXd & support, const Matrix6d & cross, bool extrinsic, bool consider)
{
  const int rows = static_cast<int>(h.rows());
  const Eigen::Matrix3d rot = Eigen::AngleAxisd(0.52, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const auto lift = lidarPoseLift(rot, rot.transpose(), Eigen::Vector3d(-0.3, 0.15, 0.2), extrinsic);
  Eigen::MatrixXd model = Eigen::MatrixXd::Zero(rows, 23);
  model.leftCols(12) = h * lift.transpose();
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
  return (gain * cross - oracle).cwiseAbs().maxCoeff();
}

void compareGain(int rows, bool extrinsic, bool consider)
{
  const Eigen::MatrixXd h = Eigen::MatrixXd::Random(rows, 6);
  const Eigen::MatrixXd support = Eigen::MatrixXd::Random(rows, 6);
  EXPECT_LT(gainProductError(h, support, h.transpose() * support, extrinsic, consider), 1e-11);
}

std::string scientific(double value)
{
  std::ostringstream out;
  out << std::scientific << value;
  return out.str();
}

// The filter reads a plane as float coefficients; the fit behind them is double.
Eigen::Vector3d appliedNormal(const TlsSupport5 & support, PlaneFitEigen & eigen)
{
  std::array<Point, 5> points;
  for (std::size_t j = 0; j < points.size(); ++j)
    points[j] = {support[j].x(), support[j].y(), support[j].z()};
  Eigen::Vector4f plane = Eigen::Vector4f::Zero();
  EXPECT_TRUE(fitPlane<5>(points, 0.1, plane, &eigen));
  return plane.head<3>().cast<double>();
}

using SupportSlots = std::array<int, kTlsSupportCount>;

// The anchor-side row of one matched point: the gradients of its supports in `slot`, carried to that anchor's
// rigid motion. The default takes every support.
fe::Vector6d anchorRow(const TlsSupport5 & points,
                       const TlsSupport5 & gradients,
                       const Eigen::Vector3d & anchor,
                       const SupportSlots & slots = {},
                       int slot = 0)
{
  fe::Vector6d row = fe::Vector6d::Zero();
  for (std::size_t j = 0; j < points.size(); ++j) {
    if (slots[j] != slot)
      continue;
    row.head<3>() += gradients[j];
    row.tail<3>() += (points[j] - anchor).cross(gradients[j]);
  }
  return row;
}

// The same row from a refit of the supports in double, without the witness code.
fe::Vector6d refitAnchorRow(const TlsSupport5 & points,
                            const Eigen::Vector3d & query,
                            const Eigen::Vector3d & anchor,
                            const SupportSlots & slots = {},
                            int slot = 0)
{
  PlaneFitEigen eigen;
  const Eigen::Vector3d normal = fit(points, &eigen).head<3>();
  TlsSupport5 gradients;
  EXPECT_TRUE(computeTls5SupportGradients(points, query, normal, eigen, gradients));
  return anchorRow(points, gradients, anchor, slots, slot);
}

TEST(SpatialKeyframeWitness, ObliquePlaneRowKeepsTheAppliedNormalAndTheDoubleFit)
{
  // A row on an oblique plane, where the float normal cannot equal the double one. Identity pose and extrinsics.
  const auto f = [](float x, float y, float z) {
    return Eigen::Vector3f(x, y, z).cast<double>().eval();
  };
  const TlsSupport5 p{{f(0.1f, 0.1f, 1.12f),
                       f(0.4f, -0.05f, 1.15f),
                       f(0.0f, 0.5f, 1.22f),
                       f(-0.44f, 0.05f, 0.83f),
                       f(0.07f, -0.34f, 0.91f)}};
  const Eigen::Vector3d q = f(0.11f, 0.13f, 1.14f);
  PlaneFitEigen eigen;
  const Eigen::Vector3d applied = appliedNormal(p, eigen);
  const auto terms = witnessRowTerms(p, eigen, applied, q, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
  ASSERT_TRUE(terms.differentiable);
  // The case discriminates: the applied direction is off the fit's by float rounding.
  EXPECT_GT((applied.normalized() - terms.tlsNormal).norm(), 1e-9);
  EXPECT_LT((applied.normalized() - terms.tlsNormal).norm(), 1e-6);

  // The plane model in double is invariant to moving the scan and its anchors together, along each of six axes.
  const std::array<Eigen::Vector3d, 2> anchor{Eigen::Vector3d(-1.0, 0.4, 0.8), Eigen::Vector3d(0.7, -0.6, 0.3)};
  const SupportSlots slots{0, 1, 0, 1, 1};
  fe::Vector6d hTls;
  hTls << terms.tlsNormal, q.cross(terms.tlsNormal);
  double gauge = 0.0;
  for (int axis = 0; axis < 6; ++axis) {
    const fe::Vector6d dx = fe::Vector6d::Unit(axis);
    double moved = hTls.dot(dx);
    for (int a = 0; a < 2; ++a) {
      fe::Vector6d da = dx;
      da.head<3>() += dx.tail<3>().cross(anchor[a]);
      moved += anchorRow(p, terms.gradients, anchor[a], slots, a).dot(da);
    }
    gauge = std::max(gauge, std::abs(moved));
  }
  EXPECT_LT(gauge, 1e-13);

  // The reduced blocks reproduce the gain of the row as applied, against supports refitted in double.
  fe::Vector6d hApplied;
  hApplied << applied, q.cross(applied);
  const Eigen::MatrixXd rowApplied = hApplied.transpose();
  double gainProduct = 0.0;
  for (int a = 0; a < 2; ++a) {
    const Matrix6d cross = terms.h * anchorRow(p, terms.gradients, anchor[a], slots, a).transpose();
    const Eigen::MatrixXd refit = refitAnchorRow(p, q, anchor[a], slots, a).transpose();
    gainProduct = std::max(gainProduct, gainProductError(rowApplied, refit, cross, false, false));
  }
  EXPECT_LT(gainProduct, 1e-11);
  RecordProperty("gauge_max_abs", scientific(gauge));
  RecordProperty("gain_product_max_abs", scientific(gainProduct));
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
  const fast_lio::ScanDeskewSummary deskew{};  // no IMU step: no deskew noise
  int count = 0, effective = 0, iterations = 0, dumpIteration = 0;
  double residual = 0.0;
  std::ofstream dump;

  // The patch the scans look at, z = 1 + slope . (x - centerX, y), and how many points a scan takes of it.
  float centerX = 10.0f, slopeX = 0.0f, slopeY = 0.0f;
  std::size_t scanPoints = 1024;
  PointVector patch;
  // The last evaluation the filter took rows from: those rows, their pose, and each point's fitted supports.
  Eigen::MatrixXd appliedRows;
  Eigen::Matrix3d rot, extrinsicRot;
  Eigen::Vector3d pos, extrinsicPos;
  std::vector<TlsSupport5> supports;

  void evaluate(state_ikfom & state, esekfom::dyn_share_datastruct<double> & data)
  {
    measurement.evaluate(state,
                         data,
                         {filter.get_P(), map, body, world, count, 1.0, 0.0, false, deskew},
                         {effective, iterations, residual, false, dumpIteration, dump, dump});
    if (!data.valid)
      return;
    appliedRows = data.h_x;
    pos = state.pos;
    rot = state.rot.toRotationMatrix();
    extrinsicPos = state.offset_T_L_I;
    extrinsicRot = state.offset_R_L_I.toRotationMatrix();
    supports.assign(static_cast<std::size_t>(count), TlsSupport5{});
    for (std::size_t i = 0; i < supports.size(); ++i) {
      const auto & neighbours = measurement.nearestPoints()[i];
      for (std::size_t j = 0; j < kTlsSupportCount && j < neighbours.size(); ++j)
        supports[i][j] = neighbours[j].getVector3fMap().cast<double>();
    }
  }

  // The map holds the patch as the seed of scan 1, which the host anchors at the origin when it is told of it.
  void start(bool identified, bool seedAnnounced = true)
  {
    host.configure(0.5);
    map.set_downsample_param(0.05f);
    enableMapPointIdentity(map, identified);
    for (int x = -3; x <= 3; ++x) {
      for (int y = -3; y <= 3; ++y) {
        PointType p{};
        p.x = centerX + 0.1f * x;
        p.y = 0.1f * y;
        p.z = 1.0f + 0.1f * (slopeX * x + slopeY * y);
        patch.push_back(p);
      }
    }
    buildScanMap(map, patch, 1);
    if (identified && seedAnnounced)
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
  }

  // One scan of the patch from 1 cm above it, through the iterated update.
  void update()
  {
    measurement.beginScan();
    ASSERT_TRUE(measurement.prepareScan(scanPoints, count));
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
  }

  // The scan's rows as the witness reduces them for the map the scan now faces.
  FrameAnchorBlocks collect() const
  {
    FrameAnchorBlocks blocks;
    blocks.mapGeneration = *mapGeneration(map);
    measurement.collectCompanionLidarWitness(host.manager(), blocks);
    return blocks;
  }

  // The scan is published as a map write at the origin; with trace, the host writes its line of the scan.
  void publish(std::uint64_t scanSeq, bool trace = false)
  {
    PublishedWitnessScan sample;
    sample.scanSeq = scanSeq;
    sample.anchor.currentMapGeneration = *mapGeneration(map);
    sample.anchor.scanTimeSec = static_cast<double>(scanSeq) * 0.1;
    sample.mapWrite = true;
    host.afterPublished(measurement, sample, trace);
  }

  void expectFlatPatchBlocks(const FrameAnchorBlocks & blocks) const
  {
    ASSERT_EQ(blocks.status, WitnessCollectStatus::kOk);
    ASSERT_EQ(blocks.hit.size(), 1U);
    EXPECT_EQ(blocks.totalRefs, 5120U);
    EXPECT_EQ(blocks.hit.front().directRefs, blocks.totalRefs);
    const auto & block = blocks.hit.front();
    EXPECT_NEAR(block.sumNormalOuter(2, 2), 5120.0, 1e-9);
    EXPECT_NEAR(block.crossNormal(2, 2), -1024.0, 1e-9);
  }

  // A later evaluation that takes no row replaces the model's scratch but cannot erase the last accepted rows:
  // first one on the supports the scan has, which drops the rows alone, then one that searches anew and finds
  // nothing, which drops the supports as well.
  void expectFlatPatchBlocksAfterEmptyEvaluations()
  {
    state_ikfom bad = filter.get_x();
    bad.pos += Eigen::Vector3d(100.0, 0.0, 100.0);
    for (const bool search : {false, true}) {
      SCOPED_TRACE(search);
      esekfom::dyn_share_datastruct<double> empty;
      empty.valid = true;
      empty.converge = search;
      evaluate(bad, empty);
      ASSERT_FALSE(empty.valid);
      expectFlatPatchBlocks(collect());
    }
  }

  void run(bool identified)
  {
    start(identified);
    for (int scan = 2; scan <= 3; ++scan) {
      update();
      if (identified)
        expectFlatPatchBlocksAfterEmptyEvaluations();
      publish(scan);
    }
  }
};

fe::WritePoseKey incrementalWrite(std::uint64_t scanSeq, std::uint32_t generation)
{
  return {scanSeq, generation, static_cast<std::uint8_t>(MapPointOrigin::kScanIncremental)};
}

TEST(SpatialKeyframeWitness, ObliquePatchBlocksReproduceTheAppliedGain)
{
  // The whole chain on an oblique patch: the rows the filter applied, against the block the witness reduced.
  auto scan = std::make_unique<WitnessScanFixture>();
  scan->centerX = 1.0f;
  scan->slopeX = 0.3f;
  scan->slopeY = -0.2f;
  scan->scanPoints = 49;
  scan->start(true);
  scan->update();
  const FrameAnchorBlocks blocks = scan->collect();
  ASSERT_EQ(blocks.status, WitnessCollectStatus::kOk);
  ASSERT_EQ(blocks.hit.size(), 1U);
  ASSERT_EQ(scan->appliedRows.rows(), scan->count);
  // Each match's anchor-side row, from its supports refitted in double about the seed anchor at the origin.
  Eigen::MatrixXd anchorRows(scan->count, 6);
  for (int i = 0; i < scan->count; ++i) {
    const Eigen::Vector3d point = scan->body[i].getVector3fMap().cast<double>();
    const Eigen::Vector3d query = scan->rot * (scan->extrinsicRot * point + scan->extrinsicPos) + scan->pos;
    anchorRows.row(i) = refitAnchorRow(scan->supports[i], query, Eigen::Vector3d::Zero()).transpose();
  }
  const Eigen::MatrixXd poseRows = scan->appliedRows.leftCols(6);
  const double gainProduct = gainProductError(poseRows, anchorRows, blocks.hit.front().crossNormal, false, false);
  EXPECT_LT(gainProduct, 1e-11);
  RecordProperty("gain_product_max_abs", scientific(gainProduct));
}

// A scan that judges no revisit is published without its rows reduced by anchor. The first read reduces them,
// from the model the scan was published with, and gives what a reduction at the scan's update gives. The trace
// of such a scan names what the host has of it, the overflow latch among it, and no count of rows by anchor:
// none was made, and those of an earlier scan are not this one's.
TEST(SpatialKeyframeWitness, BlocksAreReducedAtTheirFirstReadAndTheTraceNamesNoCountBefore)
{
  auto scan = std::make_unique<WitnessScanFixture>();
  scan->centerX = 1.0f;
  scan->slopeX = 0.3f;
  scan->slopeY = -0.2f;
  scan->scanPoints = 49;
  scan->start(true);
  scan->update();
  const FrameAnchorBlocks reduced = scan->collect();
  ASSERT_EQ(reduced.status, WitnessCollectStatus::kOk);
  ASSERT_EQ(reduced.hit.size(), 1U);

  testing::internal::CaptureStderr();
  scan->publish(2, true);
  const std::string trace = testing::internal::GetCapturedStderr();
  EXPECT_NE(trace.find("[KF-WITNESS] scan_seq=2 "), std::string::npos) << trace;
  EXPECT_NE(trace.find(" overflow=0\n"), std::string::npos) << trace;
  for (const char * count : {" status=", " rread_wp=", " rread_kf=", " H=", " T=", " K=", " unmapped_refs="})
    EXPECT_EQ(trace.find(count), std::string::npos) << count << " in " << trace;

  const FrameAnchorBlocks & read = scan->host.frameBlocks();
  EXPECT_EQ(read.scanSeq, 2U);
  ASSERT_EQ(read.status, WitnessCollectStatus::kOk);
  EXPECT_EQ(read.effectiveRows, reduced.effectiveRows);
  EXPECT_EQ(read.distinctWritePoses, reduced.distinctWritePoses);
  EXPECT_EQ(read.totalRefs, reduced.totalRefs);
  EXPECT_EQ(read.unmappedRefs, reduced.unmappedRefs);
  ASSERT_EQ(read.hit.size(), 1U);
  EXPECT_EQ(read.hit.front().slot, reduced.hit.front().slot);
  EXPECT_EQ(read.hit.front().directRefs, reduced.hit.front().directRefs);
  EXPECT_EQ(read.hit.front().sumAbsResidualM, reduced.hit.front().sumAbsResidualM);
  EXPECT_EQ(read.hit.front().sumNormalOuter, reduced.hit.front().sumNormalOuter);
  EXPECT_EQ(read.hit.front().crossNormal, reduced.hit.front().crossNormal);
  // The read is the reduction: a second one finds it done.
  EXPECT_EQ(&scan->host.frameBlocks(), &read);
  EXPECT_EQ(scan->host.frameBlocks().totalRefs, reduced.totalRefs);
}

TEST(SpatialKeyframeWitness, SameMapRecoveryOpensAnEpochOverTheSameAnchors)
{
  auto scan = std::make_unique<WitnessScanFixture>();
  scan->start(true);
  const auto & manager = scan->host.manager();
  const std::uint32_t generation = *mapGeneration(scan->map);
  scan->update();
  scan->publish(2);
  // Before the recovery the scan's write chains onto the seed's anchor.
  const auto * chained = manager.lookupWriteBatchShortCov(incrementalWrite(2, generation));
  ASSERT_NE(chained, nullptr);
  const std::uint16_t seedSlot = chained->anchorSlot;
  ASSERT_EQ(manager.currentFirstPassSlot(), seedSlot);

  scan->host.onSameMapRecoveryCommitted(7);
  EXPECT_EQ(scan->host.exportEpoch(), 2U);
  EXPECT_EQ(scan->host.coordinateEpoch(), 7U);
  EXPECT_EQ(manager.currentFirstPassSlot(), fe::kInvalidSlotIndex);
  ASSERT_NE(manager.anchorRecord(seedSlot), nullptr);
  EXPECT_EQ(manager.anchorRecord(seedSlot)->bornExportEpoch, 2U);

  // The map is the same, so the next scan still reads the old anchor, in the new epoch; its write starts a new one.
  scan->update();
  scan->publish(3);
  const auto & blocks = scan->host.frameBlocks();
  EXPECT_EQ(blocks.exportEpoch, 2U);
  ASSERT_EQ(blocks.status, WitnessCollectStatus::kOk);
  ASSERT_EQ(blocks.hit.size(), 1U);
  EXPECT_EQ(blocks.hit.front().slot, seedSlot);
  const auto * written = manager.lookupWriteBatchShortCov(incrementalWrite(3, generation));
  ASSERT_NE(written, nullptr);
  EXPECT_NE(written->anchorSlot, seedSlot);
  ASSERT_NE(manager.anchorRecord(written->anchorSlot), nullptr);
  EXPECT_EQ(manager.anchorRecord(written->anchorSlot)->bornExportEpoch, 2U);
  EXPECT_EQ(manager.activeAnchorCount(), 2U);
}

TEST(SpatialKeyframeWitness, SameMapRecoveryKeepsTheOverflowLatch)
{
  FrontendExportCompanionHost host;
  host.configure(0.5);
  const auto cap = static_cast<std::uint32_t>(fe::kSchemeBetaMaxSpatialKeyframes);
  for (std::uint32_t seq = 1; seq <= cap + 1; ++seq)
    host.onSeedCommitted(seq, 1, 0.1 * seq, Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
  ASSERT_TRUE(host.overflowLatched());
  host.onSameMapRecoveryCommitted(2);
  EXPECT_TRUE(host.overflowLatched());
  EXPECT_EQ(host.manager().activeAnchorCount(), cap);
  ASSERT_NE(host.manager().anchorRecord(0), nullptr);
  EXPECT_EQ(host.manager().anchorRecord(0)->bornExportEpoch, 2U);
}

TEST(SpatialKeyframeWitness, RowsMatchedBeforeAMapRebuildStayWithTheOldMap)
{
  auto scan = std::make_unique<WitnessScanFixture>();
  scan->start(true);
  scan->update();
  ASSERT_EQ(scan->collect().status, WitnessCollectStatus::kOk);
  const std::uint32_t matched = *mapGeneration(scan->map);
  // The node rebuilds the map between this scan's update and its publication.
  buildScanMap(scan->map, scan->patch, 2);
  const std::uint32_t rebuilt = *mapGeneration(scan->map);
  ASSERT_NE(rebuilt, matched);
  scan->publish(2);

  const auto & blocks = scan->host.frameBlocks();
  EXPECT_EQ(blocks.status, WitnessCollectStatus::kMapGenerationChanged);
  EXPECT_EQ(blocks.mapGeneration, rebuilt);
  EXPECT_EQ(blocks.effectiveRows, 0U);
  EXPECT_EQ(blocks.totalRefs, 0U);
  EXPECT_TRUE(blocks.hit.empty());
  // The host followed the map: the old anchors are gone, and the scan's write is anchored in the new map.
  const auto & manager = scan->host.manager();
  EXPECT_EQ(scan->host.exportEpoch(), 2U);
  EXPECT_EQ(manager.activeAnchorCount(), 1U);
  const auto * written = manager.lookupWriteBatchShortCov(incrementalWrite(2, rebuilt));
  ASSERT_NE(written, nullptr);
  const auto * anchor = manager.anchorRecord(written->anchorSlot);
  ASSERT_NE(anchor, nullptr);
  EXPECT_EQ(anchor->mapGeneration, rebuilt);
  EXPECT_EQ(anchor->bornExportEpoch, 2U);
}

TEST(SpatialKeyframeWitness, MapFirstSeenAtAPublishedScanIsFollowedToItsRebuild)
{
  // No seed was announced for this map, as when an installed prior admits none of the seed's points.
  auto scan = std::make_unique<WitnessScanFixture>();
  scan->start(true, false);
  scan->update();
  scan->publish(2);
  const auto & manager = scan->host.manager();
  const std::uint32_t first = *mapGeneration(scan->map);
  ASSERT_NE(manager.lookupWriteBatchShortCov(incrementalWrite(2, first)), nullptr);
  ASSERT_EQ(manager.activeAnchorCount(), 1U);

  buildScanMap(scan->map, scan->patch, 3);
  const std::uint32_t rebuilt = *mapGeneration(scan->map);
  scan->host.onSeedCommitted(3, rebuilt, 0.3, Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
  EXPECT_EQ(scan->host.exportEpoch(), 2U);
  EXPECT_EQ(manager.lookupWriteBatchShortCov(incrementalWrite(2, first)), nullptr);
  ASSERT_EQ(manager.activeAnchorCount(), 1U);
  EXPECT_EQ(manager.anchorRecord(manager.activeAnchorSlots().front())->mapGeneration, rebuilt);
}

TEST(SpatialKeyframeWitness, NewMapGenerationReleasesAnOverflowLatchLeftWithoutAnchors)
{
  FrontendExportCompanionHost host;
  host.configure(0.5);
  const auto seed = [&](std::uint32_t seq, std::uint32_t generation) {
    host.onSeedCommitted(seq, generation, 0.1 * seq, Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
  };
  const auto cap = static_cast<std::uint32_t>(fe::kSchemeBetaMaxSpatialKeyframes);
  std::vector<WritePoseKey> seeds;
  for (std::uint32_t seq = 1; seq <= cap + 1; ++seq) {
    seed(seq, 1);
    seeds.push_back({seq, 1, MapPointOrigin::kScanSeed});
  }
  ASSERT_TRUE(host.overflowLatched());
  // Every anchor retires. The latch is the map's, so the same map still takes no seed.
  host.onRetired(seeds);
  ASSERT_EQ(host.manager().activeAnchorCount(), 0U);
  seed(cap + 2, 1);
  EXPECT_TRUE(host.overflowLatched());
  EXPECT_EQ(host.manager().activeAnchorCount(), 0U);
  // A rebuilt map starts over, although the old one had no anchor left to count.
  seed(1, 2);
  EXPECT_FALSE(host.overflowLatched());
  EXPECT_EQ(host.exportEpoch(), 2U);
  EXPECT_EQ(host.manager().activeAnchorCount(), 1U);
  EXPECT_NE(host.manager().lookupWriteBatchShortCov({1, 2, 1}), nullptr);
}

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

TEST(SpatialKeyframeWitness, RecoveryOverRetainedPriorSkipsZeroAdmittedSeedAndStagesNonzeroSeed)
{
  const auto pt = [](float x) {
    PointType p{};
    p.x = x;
    return p;
  };
  MapBackend map;
  map.Init(0.5F, 26, 50, 1000);
  map.set_downsample_param(0.1F);
  ASSERT_TRUE(map.enablePointIdentity());
  PointVector prior{pt(1.0F)};
  ASSERT_EQ(map.AddPinnedPoints(prior), 1);

  FrontendExportCompanionHost host;
  host.configure(0.1);

  const auto runRecovery = [&](std::uint64_t seq, float seedX) {
    map.clearLive();
    const auto sizeAfterClear = static_cast<std::size_t>(map.size());
    PointVector seedPts{pt(seedX)};
    addScanSeed(map, seedPts, seq);
    const bool admitted = static_cast<std::size_t>(map.size()) > sizeAfterClear;
    const std::uint32_t gen = *mapGeneration(map);
    host.onMapReset(gen, false);
    if (admitted) {
      host.onSeedCommitted(
        seq, gen, 0.1 * static_cast<double>(seq), Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
    } else {
      std::vector<WritePoseKey> retired;
      takeRetiredWritePoses(map, retired);
      host.onRetired(retired);
    }
    return std::make_pair(admitted, gen);
  };

  // Seed landing inside the pinned prior's fine cell admits 0 points: no spatial anchor or write batch is staged.
  const auto [admittedDup, genDup] = runRecovery(5, 1.0F);
  EXPECT_FALSE(admittedDup);
  EXPECT_EQ(host.manager().activeAnchorCount(), 0U);
  EXPECT_EQ(host.manager().lookupWriteBatchShortCov({static_cast<std::uint32_t>(5), genDup, 1}), nullptr);

  // Seed over the same pinned prior entering a fresh fine cell admits >=1 point: stages 1 anchor and 1 write batch.
  const auto [admittedNew, genNew] = runRecovery(6, 5.0F);
  EXPECT_TRUE(admittedNew);
  EXPECT_EQ(host.manager().activeAnchorCount(), 1U);
  EXPECT_NE(host.manager().lookupWriteBatchShortCov({static_cast<std::uint32_t>(6), genNew, 1}), nullptr);
}

TEST(ExportProducerSetup, AFixedExtrinsicIsExportedAgainstTheLedgerItIsHeldAt)
{
  const fe::B2CappedConfig keyframes = fe::B2CappedConfig::schemeBeta();
  ExportProducerSetup setup;
  setup.clockDomain = "m20_fe_sensor";

  // Without a ledger the export names no parameter. While the filter estimates the lidar extrinsic the
  // companion is not handed its measurement updates, and its configuration says so.
  setup.extrinsicEstimated = true;
  EXPECT_FALSE(exportCompanionConfig(setup, keyframes).liveSourcesWitnessed);
  setup.extrinsicEstimated = false;
  const fe::CompanionConfig bare = exportCompanionConfig(setup, keyframes);
  EXPECT_EQ(bare.clockDomain, setup.clockDomain);
  EXPECT_EQ(bare.thetaCols, 0U);
  EXPECT_TRUE(bare.thetaLayout.empty());
  EXPECT_TRUE(bare.liveSourcesWitnessed);
  EXPECT_EQ(bare.mapInsertionMode, fe::MapInsertionPoseMode::kMainFilterPose);
  // The pose Jacobian the scan thread hands over turns the filter's body-frame attitude error with the
  // scan's own rotation.
  EXPECT_TRUE(bare.bodyFrameAttitudeError);

  // With the ledger: the extrinsic's six columns, then the head's time offset, both known at that calibration.
  constexpr std::size_t kDigestHexDigits = 64;
  setup.fixedExtrinsicLedger.present = true;
  setup.fixedExtrinsicLedger.refTag = std::string(kDigestHexDigits, 'a');
  fe::Hash256 digest{};
  ASSERT_TRUE(fe::parseHash256Hex(setup.fixedExtrinsicLedger.refTag, digest));
  const fe::CompanionConfig fixed = exportCompanionConfig(setup, keyframes);
  ASSERT_EQ(fixed.thetaLayout.size(), 2U);
  EXPECT_EQ(fixed.thetaCols, fe::kPoseTangentDim + 1);
  EXPECT_EQ(fe::validateThetaLayout(fixed.thetaCols, fixed.thetaLayout), fe::ValidateStatus::kOk);
  const fe::ThetaColumnGroup & extrinsic = fixed.thetaLayout.front();
  EXPECT_EQ(extrinsic.kind, fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic);
  EXPECT_EQ(extrinsic.headIndex, 1U);
  EXPECT_EQ(extrinsic.colOffset, 0U);
  EXPECT_EQ(extrinsic.colDim, fe::kPoseTangentDim);
  EXPECT_EQ(extrinsic.relationship, fe::SourceRelationship::kKnown);
  EXPECT_EQ(extrinsic.calibrationRef,
            fe::makeLedgerCalibrationRef(fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic, digest));
  const fe::ThetaColumnGroup & timeOffset = fixed.thetaLayout.back();
  EXPECT_EQ(timeOffset.kind, fe::ThetaGroupKind::kHeadTimeOffset);
  EXPECT_EQ(timeOffset.headIndex, 1U);
  EXPECT_EQ(timeOffset.colOffset, fe::kPoseTangentDim);
  EXPECT_EQ(timeOffset.colDim, 1U);
  EXPECT_EQ(timeOffset.relationship, fe::SourceRelationship::kKnown);
  EXPECT_EQ(timeOffset.calibrationRef, fe::makeLedgerCalibrationRef(fe::ThetaGroupKind::kHeadTimeOffset, digest));

  setup.fixedExtrinsicLedger.refTag = "not a digest";
  EXPECT_THROW(exportCompanionConfig(setup, keyframes), std::invalid_argument);
}
}  // namespace
