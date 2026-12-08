#include <Eigen/Cholesky>

#include <cstring>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <fast_lio_interfaces/fe_export_v2/fixed_map_skf_companion.hpp>
#include <gtest/gtest.h>
#include <random>
#include <sstream>

#include "frontend_export_witness.hpp"
#include "frontend_measurement.hpp"
#include "ikfom_esekf_extern.hpp"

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

  // While the filter estimates the lidar extrinsic the companion is not handed its measurement updates.
  setup.extrinsicEstimated = true;
  EXPECT_FALSE(exportCompanionConfig(setup, keyframes).liveSourcesWitnessed);
  setup.extrinsicEstimated = false;

  // Route A (dTheta = 13): fixed extrinsic always exposes 3 groups (6 extrinsic + 1 tau + 6 unit wheel rigid).
  // Without a ledger, columns 0..6 carry unconfigured sentinel refs while columns 7..12 carry the unit wheel ref
  // marked kProvenIndependent (independent of the lidar housing calibration ledger).
  const fe::CompanionConfig bare = exportCompanionConfig(setup, keyframes);
  EXPECT_EQ(bare.clockDomain, setup.clockDomain);
  EXPECT_EQ(bare.thetaCols, 13U);
  ASSERT_EQ(bare.thetaLayout.size(), 3U);
  EXPECT_EQ(fe::validateThetaLayout(bare.thetaCols, bare.thetaLayout), fe::ValidateStatus::kOk);
  EXPECT_EQ(bare.thetaLayout[0].kind, fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic);
  EXPECT_EQ(bare.thetaLayout[0].colOffset, 0U);
  EXPECT_EQ(bare.thetaLayout[0].colDim, fe::kPoseTangentDim);
  EXPECT_EQ(bare.thetaLayout[0].calibrationRef,
            fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic));
  EXPECT_EQ(bare.thetaLayout[1].kind, fe::ThetaGroupKind::kHeadTimeOffset);
  EXPECT_EQ(bare.thetaLayout[1].colOffset, fe::kPoseTangentDim);
  EXPECT_EQ(bare.thetaLayout[1].colDim, 1U);
  EXPECT_EQ(bare.thetaLayout[1].calibrationRef,
            fe::makeUnconfiguredLidarCalibrationRef(fe::ThetaGroupKind::kHeadTimeOffset));
  EXPECT_EQ(bare.thetaLayout[2].kind, fe::ThetaGroupKind::kWheelRigidExtrinsic);
  EXPECT_EQ(bare.thetaLayout[2].headIndex, 0U);
  EXPECT_EQ(bare.thetaLayout[2].colOffset, fe::kPoseTangentDim + 1);
  EXPECT_EQ(bare.thetaLayout[2].colDim, fe::kPoseTangentDim);
  EXPECT_EQ(bare.thetaLayout[2].relationship, fe::SourceRelationship::kProvenIndependent);
  EXPECT_EQ(bare.thetaLayout[2].calibrationRef, fe::makeUnitWheelCalibrationRef());
  EXPECT_TRUE(bare.liveSourcesWitnessed);
  EXPECT_EQ(bare.mapInsertionMode, fe::MapInsertionPoseMode::kMainFilterPose);
  EXPECT_TRUE(bare.bodyFrameAttitudeError);

  // With the ledger: extrinsic (0..5) and time offset (6) reference the ledger digest as kKnown,
  // and wheel rigid (7..12) references the unit prior as kProvenIndependent.
  constexpr std::size_t kDigestHexDigits = 64;
  setup.fixedExtrinsicLedger.present = true;
  setup.fixedExtrinsicLedger.refTag = std::string(kDigestHexDigits, 'a');
  fe::Hash256 digest{};
  ASSERT_TRUE(fe::parseHash256Hex(setup.fixedExtrinsicLedger.refTag, digest));
  const fe::CompanionConfig fixed = exportCompanionConfig(setup, keyframes);
  ASSERT_EQ(fixed.thetaLayout.size(), 3U);
  EXPECT_EQ(fixed.thetaCols, 13U);
  EXPECT_EQ(fe::validateThetaLayout(fixed.thetaCols, fixed.thetaLayout), fe::ValidateStatus::kOk);
  const fe::ThetaColumnGroup & extrinsic = fixed.thetaLayout[0];
  EXPECT_EQ(extrinsic.kind, fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic);
  EXPECT_EQ(extrinsic.headIndex, 1U);
  EXPECT_EQ(extrinsic.colOffset, 0U);
  EXPECT_EQ(extrinsic.colDim, fe::kPoseTangentDim);
  EXPECT_EQ(extrinsic.relationship, fe::SourceRelationship::kKnown);
  EXPECT_EQ(extrinsic.calibrationRef,
            fe::makeLedgerCalibrationRef(fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic, digest));
  const fe::ThetaColumnGroup & timeOffset = fixed.thetaLayout[1];
  EXPECT_EQ(timeOffset.kind, fe::ThetaGroupKind::kHeadTimeOffset);
  EXPECT_EQ(timeOffset.headIndex, 1U);
  EXPECT_EQ(timeOffset.colOffset, fe::kPoseTangentDim);
  EXPECT_EQ(timeOffset.colDim, 1U);
  EXPECT_EQ(timeOffset.relationship, fe::SourceRelationship::kKnown);
  EXPECT_EQ(timeOffset.calibrationRef, fe::makeLedgerCalibrationRef(fe::ThetaGroupKind::kHeadTimeOffset, digest));
  const fe::ThetaColumnGroup & wheelRigid = fixed.thetaLayout[2];
  EXPECT_EQ(wheelRigid.kind, fe::ThetaGroupKind::kWheelRigidExtrinsic);
  EXPECT_EQ(wheelRigid.headIndex, 0U);
  EXPECT_EQ(wheelRigid.colOffset, fe::kPoseTangentDim + 1);
  EXPECT_EQ(wheelRigid.colDim, fe::kPoseTangentDim);
  EXPECT_EQ(wheelRigid.relationship, fe::SourceRelationship::kProvenIndependent);
  EXPECT_EQ(wheelRigid.calibrationRef, fe::makeUnitWheelCalibrationRef());

  setup.fixedExtrinsicLedger.refTag = "not a digest";
  EXPECT_THROW(exportCompanionConfig(setup, keyframes), std::invalid_argument);
}

// Astra P0-02 regression: when a 13D Companion is borrowed, non-prior self-map rows whose write batch is missing
// from the companion's keyframe manager must be dropped BEFORE the solver runs (never treated as exact zero-anchor
// geometry that crushes J_L and variance to 0). Anchored rows in the same scan survive and preserve J_L = 1.00.
TEST(SpatialKeyframeWitness, BorrowedCompanionDropsUnanchoredSelfMapRowsBeforeSolver)
{
  auto scan = std::make_unique<WitnessScanFixture>();
  scan->params.extrinsic_est_en = false;
  scan->start(true, false);
  const std::uint32_t gen = *mapGeneration(scan->map);

  // Add a second self-map patch at z = 5.0 written under scan seq 99 that is NOT registered in companion's kfMgr_.
  PointVector orphanPatch;
  for (int x = -3; x <= 3; ++x) {
    for (int y = -3; y <= 3; ++y) {
      PointType p{};
      p.x = 0.1f * x;
      p.y = 0.1f * y;
      p.z = 5.0f;
      orphanPatch.push_back(p);
    }
  }
  addScanSeed(scan->map, orphanPatch, 99);

  // Initialize a 13D FixedMapSkfCompanion with P_stoch = 0 and J_L(2, 7) = 1.0, and clone anchor for scan 1 (patch A).
  ExportProducerSetup setup;
  setup.clockDomain = "test_p0_02";
  setup.extrinsicEstimated = false;
  fe::FixedMapSkfCompanion companion;
  const fe::LiveStateMatrix pZero = fe::LiveStateMatrix::Zero(fe::kLiveUpdateDim, fe::kLiveUpdateDim);
  fe::LiveThetaMatrix jSeed = fe::LiveThetaMatrix::Zero(fe::kLiveUpdateDim, 13);
  jSeed(2, 7) = 1.0;
  fe::EndpointSummary ep{};
  ep.stamp = fe::ClockStamp{setup.clockDomain, 1, 100000000LL};
  ep.pOdomBase = Eigen::Vector3d::Zero();
  ep.qOdomBase = Eigen::Quaterniond::Identity();
  ep.construction = fe::EndpointConstruction::kCommittedFeScan;
  const fe::Row6xLiveMatrix fBase = exportPoseJacobian(Eigen::Quaterniond::Identity());
  const Eigen::MatrixXd lBase = Eigen::MatrixXd::Zero(fe::kPoseTangentDim, 13);
  ASSERT_TRUE(companion.initialize(
    exportCompanionConfig(setup, fe::B2CappedConfig::schemeBeta()), pZero, jSeed, ep, fBase, lBase));
  fe::MapWriteWitness commit;
  commit.writeKey = {1, gen, static_cast<std::uint8_t>(MapPointOrigin::kScanSeed)};
  commit.scanTimeSec = 0.1;
  commit.positionOdom = Eigen::Vector3d::Zero();
  commit.rotationOdom = Eigen::Quaterniond::Identity();
  commit.fWriteClone = fBase;
  commit.lWriteTheta = lBase;
  const fe::MapWriteResult res = companion.onMapWriteCommitted(commit);
  ASSERT_EQ(res.decision.action, fe::AnchorAction::kCreateNewAnchor);
  ASSERT_NE(companion.keyframeManager().lookupWriteBatchShortCov(commit.writeKey), nullptr);
  ASSERT_EQ(companion.keyframeManager().lookupWriteBatchShortCov({99, gen, 2}), nullptr);

  // Put the exact same state into esekf: P_stoch = 0, J_L(2, 7) = 1.0.
  scan->filter.change_P(esekfom::esekf<state_ikfom, 12, input_ikfom>::cov::Zero());
  scan->filter.resetCalibration();
  esekfom::esekf<state_ikfom, 12, input_ikfom>::CalibrationHistory bSeed =
    esekfom::esekf<state_ikfom, 12, input_ikfom>::CalibrationHistory::Zero();
  bSeed(2, 7) = 1.0;
  scan->filter.applyLinearStep(esekfom::esekf<state_ikfom, 12, input_ikfom>::cov::Identity(),
                               esekfom::esekf<state_ikfom, 12, input_ikfom>::cov::Zero(),
                               &bSeed);
  ASSERT_NEAR((*scan->filter.calibrationHistory())(2, 7), 1.0, 1e-15);

  const fe::LiveStateMatrix id18 = fe::LiveStateMatrix::Identity(fe::kLiveUpdateDim, fe::kLiveUpdateDim);
  scan->measurement.lendKeyframes(&companion, id18);

  // Case 1: Mixed scan hitting both anchored patch A (z=1) and unanchored orphan patch B (z=5).
  scan->measurement.beginScan();
  const std::size_t mixedCount = 32;
  ASSERT_TRUE(scan->measurement.prepareScan(mixedCount, scan->count));
  scan->measurement.resizeNormals(mixedCount);
  scan->measurement.resizeNeighbours(mixedCount);
  scan->body.resize(mixedCount);
  scan->world.resize(mixedCount);
  for (std::size_t i = 0; i < 16; ++i) {
    scan->body[i] = scan->patch[i];
    scan->body[i].z += 0.005f;
  }
  for (std::size_t i = 0; i < 16; ++i) {
    scan->body[16 + i] = orphanPatch[i];
    scan->body[16 + i].z += 0.005f;
  }
  lio_slam_core::LidarDeskewUpdate deskew;
  deskew.lidar_theta_scale = scan->filter.effectiveLidarThetaScale();
  deskew.lidar_theta_reacquire_pending = scan->filter.isLidarThetaReacquirePending();
  deskew.reset_live_decouple_pending = scan->filter.isResetLiveDecouplePending();
  deskew.pre_step_decoupled_live = scan->filter.isPreLidarDecoupledLive();
  scan->measurement.setDeskewUpdate(&deskew);
  double solveTime = 0.0;
  scan->filter.update_iterated_dyn_share_modified(0.001, solveTime);
  scan->measurement.setDeskewUpdate(nullptr);
  ASSERT_NE(scan->filter.calibrationHistory(), nullptr);
  EXPECT_NEAR((*scan->filter.calibrationHistory())(2, 7), 1.0, 1e-12);
  EXPECT_GE(scan->filter.totalCovariance()(2, 2), 1.0 - 1e-11);
  EXPECT_FALSE(scan->measurement.unanchoredRows());

  // Case 2: Scan hitting ONLY unanchored orphan patch B (z=5) -> deferred cleanly, J_L & variance preserved at 1.00.
  scan->measurement.beginScan();
  const std::size_t orphanOnlyCount = 16;
  ASSERT_TRUE(scan->measurement.prepareScan(orphanOnlyCount, scan->count));
  scan->measurement.resizeNormals(orphanOnlyCount);
  scan->measurement.resizeNeighbours(orphanOnlyCount);
  scan->body.resize(orphanOnlyCount);
  scan->world.resize(orphanOnlyCount);
  for (std::size_t i = 0; i < orphanOnlyCount; ++i) {
    scan->body[i] = orphanPatch[i];
    scan->body[i].z += 0.005f;
  }
  scan->filter.update_iterated_dyn_share_modified(0.001, solveTime);
  ASSERT_NE(scan->filter.calibrationHistory(), nullptr);
  EXPECT_NEAR((*scan->filter.calibrationHistory())(2, 7), 1.0, 1e-12);
  EXPECT_GE(scan->filter.totalCovariance()(2, 2), 1.0 - 1e-11);
  scan->measurement.lendKeyframes(nullptr, id18);
}

// Carbon P0-2A-1 & Astra P1-02 regression:
// (1) Standstill zero-sigma assign_velocity_with_covariance(0, 0.0) after calibration_started_ == true uses an
//     exact linear velocity projection (zeroing velocity rows of P and J, preserving preLidarStepsExact() and
//     calibrationHistory() != nullptr — never locking out future LiDAR registration).
// (2) Unwitnessed change_x -> wheel update (sqrt(2) reacquire) -> Companion kResetFilterOnly (Epoch 2 retaining
//     Epoch 1 anchors) -> next-scan borrow & real LiDAR update hitting pre-epoch Anchor 1:
//     update succeeds (data.valid == true), totalCovariance() >= P_true (Split-CI protects against unknown
//     correlation with pre-epoch anchor), Companion (P_LL, J_L, M_L) matches esekf to < 1e-13, AND
//     Companion::touchedPreEpochAnchor() latches true.
TEST(SpatialKeyframeWitness, StandstillZeroSigmaAndChangeXRecoverWithPreEpochSplitCi)
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  using Cov = Filter::cov;

  auto scan = std::make_unique<WitnessScanFixture>();
  scan->params.extrinsic_est_en = false;
  scan->start(true, false);
  const std::uint32_t gen = *mapGeneration(scan->map);

  ExportProducerSetup setup;
  setup.clockDomain = "test_p0_2a_1";
  setup.extrinsicEstimated = false;
  const fe::CompanionConfig cfg = exportCompanionConfig(setup, fe::B2CappedConfig::schemeBeta());
  fe::FixedMapSkfCompanion companion;

  // Seed Epoch 1: live state and cloned Anchor 1 both carry unit wheel error e_z = w_0 (P_stoch = 0, J(2, 7) = 1).
  Cov pSeed = Cov::Zero();
  pSeed(12, 12) = 0.25;  // non-zero velocity variance to exercise standstill projection
  scan->filter.change_P(pSeed);
  scan->filter.resetCalibration();
  Filter::CalibrationHistory bSeed = Filter::CalibrationHistory::Zero();
  bSeed(2, 7) = 1.0;
  bSeed(12, 7) = 0.5;
  scan->filter.applyLinearStep(Cov::Identity(), Cov::Zero(), &bSeed);
  ASSERT_NE(scan->filter.calibrationHistory(), nullptr);

  fe::EndpointSummary ep1{};
  ep1.stamp = fe::ClockStamp{setup.clockDomain, 1, 100000000LL};
  ep1.pOdomBase = Eigen::Vector3d::Zero();
  ep1.qOdomBase = Eigen::Quaterniond::Identity();
  ep1.construction = fe::EndpointConstruction::kCommittedFeScan;
  const fe::Row6xLiveMatrix fBase = exportPoseJacobian(Eigen::Quaterniond::Identity());
  const Eigen::MatrixXd lBase = Eigen::MatrixXd::Zero(fe::kPoseTangentDim, 13);
  ASSERT_TRUE(companion.initialize(cfg,
                                   exportLiveBlock(scan->filter.get_P()),
                                   exportLiveTheta(*scan->filter.calibrationHistory()),
                                   ep1,
                                   fBase,
                                   lBase));
  fe::MapWriteWitness commit;
  commit.writeKey = {1, gen, static_cast<std::uint8_t>(MapPointOrigin::kScanSeed)};
  commit.scanTimeSec = 0.1;
  commit.positionOdom = Eigen::Vector3d::Zero();
  commit.rotationOdom = Eigen::Quaterniond::Identity();
  commit.fWriteClone = fBase;
  commit.lWriteTheta = lBase;
  ASSERT_EQ(companion.onMapWriteCommitted(commit).decision.action, fe::AnchorAction::kCreateNewAnchor);
  const auto * batch1 = companion.keyframeManager().lookupWriteBatchShortCov(commit.writeKey);
  ASSERT_NE(batch1, nullptr);
  const std::uint16_t preEpochSlot = batch1->anchorSlot;
  ASSERT_EQ(companion.keyframeManager().anchorRecord(preEpochSlot)->bornExportEpoch, 1U);

  // Part 1 (P0-2A-1 / NEW-P0-02): positive standstill sigma performs exact linear velocity projection preserving
  // preLidarStepsExact() and calibrationHistory() != nullptr without collapsing P_vv -> 0.
  scan->filter.restartLinearSteps();
  scan->filter.assign_velocity_with_covariance(V3D::Zero(), 0.02);
  EXPECT_TRUE(scan->filter.preLidarStepsExact());
  ASSERT_NE(scan->filter.calibrationHistory(), nullptr);
  EXPECT_NEAR((*scan->filter.calibrationHistory())(12, 7), 0.0, 1e-15);
  EXPECT_NEAR(scan->filter.get_P()(12, 12), 0.02 * 0.02, 1e-15);
  EXPECT_NEAR((*scan->filter.calibrationHistory())(2, 7), 1.0, 1e-15);

  // Part 2 (P0-2A-1 + P1-02): change_x folds J Sigma J^T into P_ (so P_(2,2) == 1.0, J == 0), sets
  // wheel_theta_reacquire_ = true while keeping calibration_known_ == true.
  state_ikfom st = scan->filter.get_x();
  scan->filter.change_x(st);
  ASSERT_NE(scan->filter.calibrationHistory(), nullptr);
  EXPECT_TRUE(scan->filter.calibrationHistory()->isZero(0.0));
  EXPECT_NEAR(scan->filter.get_P()(2, 2), 1.0, 1e-14);

  // Wheel update after change_x reacquires rigid wheel column with sqrt(2) scale.
  Eigen::Matrix<double, 1, 23> hWheel = Eigen::Matrix<double, 1, 23>::Zero();
  hWheel(12) = 1.0;
  Eigen::Matrix<double, 1, 9> sWheel = Eigen::Matrix<double, 1, 9>::Zero();
  sWheel(0) = 0.5;
  Filter::LinearUpdateStep<1> wStep;
  const Eigen::Matrix<double, 1, 1> rWheel = Eigen::Matrix<double, 1, 1>::Constant(0.05);
  ASSERT_TRUE(scan->filter.update_split<1>(
    1, hWheel, Eigen::Matrix<double, 1, 1>::Zero(), rWheel, Cov::Zero(), wStep, nullptr, &sWheel, nullptr, 0.2));
  EXPECT_NEAR(scan->filter.wheelThetaScale(), std::sqrt(2.0), 1e-15);
  ASSERT_NE(scan->filter.calibrationHistory(), nullptr);

  // Companion restarts with kResetFilterOnly -> Epoch 2, retaining Epoch 1 anchor in storage_ and kfMgr_.
  fe::EndpointSummary ep2 = ep1;
  ep2.stamp.ns = 200000000LL;
  fe::EpochTransition tr;
  tr.kind = fe::EpochTransitionKind::kResetFilterOnly;
  tr.resetPLl = exportLiveBlock(scan->filter.get_P());
  tr.resetJL = exportLiveTheta(*scan->filter.calibrationHistory());
  tr.resetML = exportLiveXi(scan->filter.gaitBiasCross());
  tr.lidarThetaScale = scan->filter.effectiveLidarThetaScale();
  tr.wheelThetaScale = scan->filter.effectiveWheelThetaScale();
  tr.xiScale = scan->filter.effectiveXiScale();
  tr.liveResetAlreadyDoubled = !scan->filter.isResetLiveDecouplePending();
  tr.resetEndpoint = ep2;
  tr.resetFBaseLive = fBase;
  tr.resetLBaseTheta = lBase;
  ASSERT_TRUE(companion.onEpochTransition(tr));
  ASSERT_EQ(companion.exportEpoch(), 2U);
  ASSERT_NE(companion.keyframeManager().anchorRecord(preEpochSlot), nullptr);
  ASSERT_EQ(companion.keyframeManager().anchorRecord(preEpochSlot)->bornExportEpoch, 1U);
  ASSERT_EQ(companion.checkPinPreconditions(ep2.stamp), fe::PinError::kNone);

  // Next scan borrows Companion and runs real LiDAR update against pre-epoch Anchor 1.
  const fe::LiveStateMatrix id18 = fe::LiveStateMatrix::Identity(fe::kLiveUpdateDim, fe::kLiveUpdateDim);
  scan->measurement.lendKeyframes(&companion, id18);
  scan->filter.restartLinearSteps();
  scan->measurement.beginScan();
  ASSERT_TRUE(scan->measurement.prepareScan(32, scan->count));
  scan->measurement.resizeNormals(32);
  scan->measurement.resizeNeighbours(32);
  scan->body.resize(32);
  scan->world.resize(32);
  for (int i = 0; i < 32; ++i) {
    scan->body[i] = scan->patch[static_cast<std::size_t>(i) % scan->patch.size()];
    scan->body[i].z += 0.005f;
  }
  lio_slam_core::LidarDeskewUpdate deskew;
  deskew.lidar_theta_scale = scan->filter.effectiveLidarThetaScale();
  deskew.lidar_theta_reacquire_pending = scan->filter.isLidarThetaReacquirePending();
  deskew.reset_live_decouple_pending = scan->filter.isResetLiveDecouplePending();
  deskew.pre_step_decoupled_live = scan->filter.isPreLidarDecoupledLive();
  scan->measurement.setDeskewUpdate(&deskew);
  double solveTime = 0.0;
  scan->filter.update_iterated_dyn_share_modified(0.001, solveTime);
  scan->measurement.setDeskewUpdate(nullptr);
  EXPECT_EQ(scan->effective, 32);
  ASSERT_NE(scan->filter.calibrationHistory(), nullptr);
  // True z error is still e_z = w_0 (variance 1.0) because both live state and pre-epoch Anchor 1 share w_0.
  EXPECT_GE(scan->filter.totalCovariance()(2, 2), 1.0 - 1e-11);

  // Replay the closed LiDAR witness into Companion and verify bit-exact match + pre-epoch contamination latch!
  const auto & lu = scan->filter.clusteredPoseUpdate();
  const auto * eq = scan->measurement.poseEquations();
  ASSERT_NE(eq, nullptr);
  ASSERT_EQ(eq->hit_slots.size(), 1U);
  ASSERT_EQ(eq->hit_slots.front(), preEpochSlot);
  fe::LidarUpdateWitness lw;
  lw.aTop18 = exportLiveBlock(lu.aTop18);
  lw.aTop18(kExportUnusedLiveState, kExportUnusedLiveState) = 1.0;
  lw.hitSlots = eq->hit_slots;
  lw.wTop18 = Eigen::MatrixXd::Zero(fe::kLiveUpdateDim, fe::kPoseTangentDim);
  for (std::size_t r = 0; r < kExportLiveFromFilter.size(); ++r) {
    lw.wTop18.row(static_cast<Eigen::Index>(r)) =
      lu.wTop18.row(kExportLiveFromFilter[r]).leftCols<fe::kPoseTangentDim>();
  }
  lw.cThetaTop18 = fe::LiveThetaMatrix::Zero(fe::kLiveUpdateDim, 13);
  lw.qKTop18 = exportLiveBlock(lu.qKTop18);
  lw.decoupledLivePrior = lu.decoupledLivePrior;
  ASSERT_TRUE(companion.onLidarClusterUpdate(lw));
  EXPECT_EQ(companion.checkPinPreconditions(ep2.stamp), fe::PinError::kTargetBeforeCheckpointHorizon);
  EXPECT_LT((companion.storage().pLl() - exportLiveBlock(scan->filter.get_P())).cwiseAbs().maxCoeff(), 1e-13);
  EXPECT_LT((companion.storage().jL() - exportLiveTheta(*scan->filter.calibrationHistory())).cwiseAbs().maxCoeff(),
            1e-13);
  EXPECT_LT((companion.storage().mL() - exportLiveXi(scan->filter.gaitBiasCross())).cwiseAbs().maxCoeff(), 1e-13);
  scan->measurement.lendKeyframes(nullptr, id18);
}

// Astra P1-03 regression: opticalLever must subtract R_0^T * Delta_p using the fixed deskew-end rotation R_0
// (not the current IEKF iterate R_i) and index point_world_displacement via compressed selected_raw_indices.
// Astra's exact counterexample: R_0 = I, R_i = Rz(90 deg), Delta_p = e_x, n = e_z, q = (-1, -1, 1) ->
// opticalLever = q x e_z = (-1, 1, 0) (non-zero, NOT zero!).
TEST(SpatialKeyframeWitness, OpticalLeverUsesFixedDeskewRotationNotIterateRotation)
{
  auto scan = std::make_unique<WitnessScanFixture>();
  scan->params.extrinsic_est_en = false;
  scan->start(true, false);

  // Put iterate state at R_i = Rz(90 deg), pos = (10, 0, 0) (patch centerX = 10.0), while deskew_rot_end is fixed R_0 =
  // I.
  const Eigen::Matrix3d R_i = Eigen::AngleAxisd(0.5 * M_PI, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  state_ikfom st = scan->filter.get_x();
  st.pos = Eigen::Vector3d(10.0, 0.0, 0.0);
  st.rot = SO3(R_i);
  st.offset_R_L_I = SO3(Eigen::Matrix3d::Identity());
  st.offset_T_L_I = Eigen::Vector3d::Zero();

  // Build 16 points where raw index 0 is far away (rejected so selected_raw_indices is non-contiguous!),
  // and raw indices 1..15 hit the z = 1.0 flat patch with body point p' = q + R_0^T Delta_p where
  // q = (-1, -1, 1), Delta_p = (1, 0, 0) -> p' = (0, -1, 1), world = R_i * p' = (1, 0, 1) (right on the patch!).
  scan->measurement.beginScan();
  constexpr int kTotal = 16;
  ASSERT_TRUE(scan->measurement.prepareScan(kTotal, scan->count));
  scan->measurement.resizeNormals(kTotal);
  scan->measurement.resizeNeighbours(kTotal);
  scan->body.resize(kTotal);
  scan->world.resize(kTotal);
  std::vector<Eigen::Vector3d> worldDisp(kTotal, Eigen::Vector3d::Zero());
  // Index 0: outlier far from patch so it gets rejected, shifting selected_raw_indices[0] == 1.
  scan->body[0].x = 50.0f;
  scan->body[0].y = 50.0f;
  scan->body[0].z = 50.0f;
  scan->body[0].curvature = 0.0f;
  // Indices 1..15: p' = (0, -0.2, 1.0), world = R_i * p' + pos = (10.2, 0, 1.0) on the flat z = 1.0 patch,
  // with Delta_p = (0.2, 0, 0) and fixed R_0 = I:
  // - True fixed-R_0 lever: q = p' - R_0^T Delta_p = (-0.2, -0.2, 1.0) -> opticalLever = q x e_z = (-0.2, +0.2, 0)
  //   (||opticalLever||^2 = 0.08 > 0 -> non-zero gyro deskew score noise!).
  // - Buggy iterate-R_i lever: q_bug = p' - R_i^T Delta_p = (0, -0.2, 1.0) - (0, -0.2, 0) = (0, 0, 1.0) ->
  //   opticalLever_bug = (0, 0, 1) x e_z = (0, 0, 0) (collapses gyro deskew score noise to zero!).
  for (int i = 1; i < kTotal; ++i) {
    scan->body[i].x = 0.0f;
    scan->body[i].y = -0.2f;
    scan->body[i].z = 1.0f;
    scan->body[i].curvature = 50.0f;  // t = 0.5 of 0.1 s scan -> non-zero gyro deskew weight!
    worldDisp[i] = Eigen::Vector3d(0.2, 0.0, 0.0);
  }

  const esekfom::esekf<state_ikfom, 12, input_ikfom>::CalibrationHistory zeroCal =
    esekfom::esekf<state_ikfom, 12, input_ikfom>::CalibrationHistory::Zero();
  lio_slam_core::LidarDeskewUpdate deskewUpdate;
  deskewUpdate.duration = 0.1;
  deskewUpdate.gyro_psd = 1.0;
  deskewUpdate.accel_psd = 0.0;
  deskewUpdate.live_calibration = &zeroCal;
  deskewUpdate.point_world_displacement = &worldDisp;
  deskewUpdate.deskew_rot_end = Eigen::Matrix3d::Identity();
  deskewUpdate.has_deskew_rot_end = true;
  scan->measurement.setDeskewUpdate(&deskewUpdate);

  esekfom::dyn_share_datastruct<double> data;
  data.valid = true;
  data.converge = true;
  scan->evaluate(st, data);
  ASSERT_TRUE(data.valid);
  ASSERT_EQ(scan->effective, kTotal - 1);
  const Eigen::Matrix3d gyroNoiseFixedR0 = deskewUpdate.shared.block<3, 3>(3, 3);
  EXPECT_GT(gyroNoiseFixedR0(0, 0), 1000.0);

  // Control check: passing iterate rotation R_i in place of fixed R_0 collapses opticalLever to zero.
  lio_slam_core::LidarDeskewUpdate iterateRotDeskew = deskewUpdate;
  iterateRotDeskew.deskew_rot_end = R_i;
  scan->measurement.setDeskewUpdate(&iterateRotDeskew);
  scan->evaluate(st, data);
  ASSERT_TRUE(data.valid);
  const Eigen::Matrix3d gyroNoiseIterateRi = iterateRotDeskew.shared.block<3, 3>(3, 3);
  EXPECT_LT(gyroNoiseIterateRi.cwiseAbs().maxCoeff(), 1e-12);
  scan->measurement.setDeskewUpdate(nullptr);
}

// Astra P1-04 regression: wheel update_split must measure gait elapsed time against its explicit now_sec
// rather than a later queued IMU sample stamp stored in noteMeasurementImuStamp().
TEST(SpatialKeyframeWitness, WheelUpdateUsesExplicitNowSecNotFutureImuWatermark)
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  using Cov = Filter::cov;
  using Scalar = Eigen::Matrix<double, 1, 1>;

  Filter kf;
  Cov p0 = Cov::Zero();
  p0(12, 12) = 1.0;
  kf.change_P(p0);

  Eigen::Matrix<double, 1, 23> h = Eigen::Matrix<double, 1, 23>::Zero();
  h(12) = 1.0;
  Eigen::Matrix<double, 1, 9> s = Eigen::Matrix<double, 1, 9>::Zero();
  s(6) = -1.0;
  Filter::LinearUpdateStep<1> u1;
  ASSERT_TRUE(
    kf.update_split<1>(1, h, Scalar::Zero(), Scalar::Constant(0.01), Cov::Zero(), u1, nullptr, &s, nullptr, 100.000));
  const double m1 = kf.gaitBiasCross()(12, 0);
  ASSERT_GT(std::abs(m1), 0.1);

  // Set future IMU watermark past the 25 s cutoff (125.010 s), while actual wheel measurement is at 124.995 s
  // (still inside the cutoff, rho = exp(-24.995 / 5.0) > 0).
  kf.noteMeasurementImuStamp(125010000000LL);
  Filter::LinearUpdateStep<1> u2;
  ASSERT_TRUE(
    kf.update_split<1>(1, h, Scalar::Zero(), Scalar::Constant(0.01), Cov::Zero(), u2, nullptr, &s, nullptr, 124.995));
  const double expectedRho = Filter::gaitBiasDecay(24.995);
  ASSERT_GT(expectedRho, 0.0);
  const double expectedM2 = u2.transition(12, 12) * (expectedRho * m1) - u2.gain(12, 0) * (-1.0);
  EXPECT_NEAR(kf.gaitBiasCross()(12, 0), expectedM2, 1e-14);
}

// Astra P2-01 regression: reconfiguring the file-scope filter from a ledger-backed profile to a bare profile
// clears columns 0..6 of thetaCovariance() to exact 0 while keeping wheel columns 7..12 at I_6.
TEST(SpatialKeyframeWitness, ReconfiguringToNoLedgerZeroesStaleLidarThetaPrior)
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  Filter kf;
  Filter::LidarThetaCovariance lidarCov = 0.05 * Filter::LidarThetaCovariance::Identity();
  kf.setLidarThetaCovariance(lidarCov);
  EXPECT_NEAR(kf.thetaCovariance()(0, 0), 0.05, 1e-15);
  EXPECT_NEAR(kf.thetaCovariance()(6, 6), 0.05, 1e-15);

  kf.setLidarThetaCovariance(Filter::LidarThetaCovariance::Zero());
  EXPECT_TRUE((kf.thetaCovariance().topLeftCorner<7, 7>().isZero(0.0)));
  EXPECT_TRUE((kf.thetaCovariance().bottomRightCorner<6, 6>() - Eigen::Matrix<double, 6, 6>::Identity()).isZero(0.0));
}

#if defined(__GNUC__) || defined(__clang__)
#define WITNESS_ORACLE_NOINLINE __attribute__((noinline))
#else
#define WITNESS_ORACLE_NOINLINE
#endif

WITNESS_ORACLE_NOINLINE void runPostReset200ScanOracleRegime(bool wheelBeforeFirstLidar)
{
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  using Cov = Filter::cov;
  using Scalar = Eigen::Matrix<double, 1, 1>;
  constexpr int kScans = 200;
  constexpr int kBaZ = 20;
  constexpr int kVelX = 12;
  constexpr double kDt = 0.1;
  constexpr double kInitBa = 4.0e-5;
  constexpr double kStepBa = 3.0e-10;

  FrontendParams::CalibrationLedger ledgerCfg;
  ledgerCfg.present = true;
  ledgerCfg.ref_tag = "e965c12151b24a37bdbb7802db1bb9f67d003cd1d9e5f8a36b0d1ce8f6b9a3e7";
  ledgerCfg.trans_m = 0.01;
  ledgerCfg.rot_deg = 0.2;
  ledgerCfg.tau_s = 0.001;

  ExportProducerSetup setup;
  setup.clockDomain = "test_t2_3_200scan";
  setup.extrinsicEstimated = false;
  setup.fixedExtrinsicLedger = {true, ledgerCfg.ref_tag, ledgerCfg.trans_m, ledgerCfg.rot_deg, ledgerCfg.tau_s};
  const fe::CompanionConfig cfg = exportCompanionConfig(setup, fe::B2CappedConfig::schemeBeta());
  fe::FixedMapSkfCompanion companion;

  Filter kf;
  struct EvalCtx
  {
    lio_slam_core::SaturatedLidarNormalEquations<6> * eq = nullptr;
    lio_slam_core::HitKeyframePrior * prior = nullptr;
  } ctx;
  std::array<double, 23> eps{};
  kf.init_dyn_share_context(
    nullptr,
    nullptr,
    nullptr,
    [](void * raw, state_ikfom &, esekfom::dyn_share_datastruct<double> & d) {
      auto * c = static_cast<EvalCtx *>(raw);
      d.valid = true;
      d.pose_equations = c->eq;
      d.keyframes = c->prior;
    },
    &ctx,
    1,
    eps.data());
  Filter::LidarThetaCovariance lidarCov = Filter::LidarThetaCovariance::Zero();
  constexpr double kDegToRad = M_PI / 180.0;
  lidarCov.diagonal().head<3>().setConstant(ledgerCfg.trans_m * ledgerCfg.trans_m);
  lidarCov.diagonal().segment<3>(3).setConstant(std::pow(ledgerCfg.rot_deg * kDegToRad, 2));
  lidarCov(6, 6) = ledgerCfg.tau_s * ledgerCfg.tau_s;
  kf.setLidarThetaCovariance(lidarCov);

  Cov p0 = Cov::Zero();
  p0.diagonal().head<3>().setConstant(4e-4);
  p0.diagonal().segment<3>(3).setConstant(4e-4);
  p0.diagonal().segment<3>(12).setConstant(1e-2);
  p0.diagonal().segment<3>(15).setConstant(1e-6);
  p0.diagonal().segment<3>(18).setConstant(kInitBa);
  p0.diagonal().tail<2>().setConstant(1e-5);
  kf.change_P(p0);
  kf.resetCalibration();

  // Exact ground-truth factor matrix: columns 0..12 = Theta_13, columns 13..15 = current OU xi(t),
  // columns 16.. = independent unit-normal stochastic factors.
  const int maxCols = 16 + 23 + 23 + kScans * (23 + 6 + 1 + 3) + 64;
  Eigen::MatrixXd E_live = Eigen::MatrixXd::Zero(23, maxCols);
  Eigen::MatrixXd E_anchor1 = Eigen::MatrixXd::Zero(6, maxCols);
  Eigen::MatrixXd E_anchor2 = Eigen::MatrixXd::Zero(6, maxCols);
  Eigen::MatrixXd E_anchor3 = Eigen::MatrixXd::Zero(6, maxCols);
  for (int c = 0; c < 13; ++c) {
    // Standardized Theta columns in E carry sqrt(thetaCov(c, c)).
  }
  Eigen::VectorXd thetaSqrt(13);
  for (int c = 0; c < 13; ++c)
    thetaSqrt(c) = std::sqrt(kf.thetaCovariance()(c, c));

  int nextCol = 16;
  for (int i = 0; i < 23; ++i) {
    if (p0(i, i) > 0.0)
      E_live(i, nextCol++) = std::sqrt(p0(i, i));
  }

  // Pre-reset Epoch 1 updates: activate all 3 groups (7D LiDAR ledger, 6D wheel rigid, 3D gait bias xi)
  // before cloning pre-epoch Anchor 1 and triggering kResetFilterOnly.
  Filter::CalibrationHistory bPre = Filter::CalibrationHistory::Zero();
  bPre(0, 0) = 0.8;
  bPre(2, 2) = -0.6;
  bPre(5, 5) = 0.4;
  bPre(0, 6) = 1.2;
  kf.applyLinearStep(Cov::Identity(), Cov::Zero(), &bPre);
  for (int c = 0; c < 7; ++c)
    E_live.col(c) += bPre.col(c) * thetaSqrt(c);

  const fe::Row6xLiveMatrix fBase = exportPoseJacobian(Eigen::Quaterniond::Identity());
  Eigen::MatrixXd lBase = Eigen::MatrixXd::Zero(fe::kPoseTangentDim, 13);
  lBase(0, 0) = 1.0;
  lBase(2, 2) = 1.0;
  lBase(5, 5) = 1.0;
  lBase(0, 6) = 0.5;
  fe::EndpointSummary ep1{};
  ep1.stamp = fe::ClockStamp{setup.clockDomain, 1, 1000000000LL};
  ep1.pOdomBase = Eigen::Vector3d::Zero();
  ep1.qOdomBase = Eigen::Quaterniond::Identity();
  ep1.construction = fe::EndpointConstruction::kCommittedFeScan;
  ASSERT_NE(kf.calibrationHistory(), nullptr);
  ASSERT_TRUE(companion.initialize(
    cfg, exportLiveBlock(kf.get_P()), exportLiveTheta(*kf.calibrationHistory()), ep1, fBase, lBase));

  kf.restartLinearSteps();
  Eigen::Matrix<double, 1, 23> hWheel = Eigen::Matrix<double, 1, 23>::Zero();
  hWheel(kVelX) = 1.0;
  Eigen::Matrix<double, 1, 9> sWheel = Eigen::Matrix<double, 1, 9>::Zero();
  sWheel(0) = 0.04;
  sWheel(3) = -0.02;
  sWheel(6) = 0.08;
  const Scalar rWheel = Scalar::Constant(0.01);
  Filter::LinearUpdateStep<1> wPre;
  ASSERT_TRUE(kf.update_split<1>(1, hWheel, Scalar::Zero(), rWheel, Cov::Zero(), wPre, nullptr, &sWheel, nullptr, 1.0));
  E_live.leftCols(nextCol) = wPre.transition * E_live.leftCols(nextCol);
  E_live.col(7) -= wPre.gain * sWheel(0) * thetaSqrt(7);
  E_live.col(10) -= wPre.gain * sWheel(3) * thetaSqrt(10);
  E_live.col(13) -= wPre.gain * sWheel(6);  // xi_x(1.0)
  E_live.col(nextCol++) = -wPre.gain * std::sqrt(rWheel(0, 0));
  {
    Cov preT, preQ, postT, postQ;
    Filter::CalibrationHistory preTh, postTh;
    Filter::XiCross preXi, postXi;
    const auto rec = kf.takeLinearSteps(preT, preQ, preTh, postT, postQ, postTh, &preXi, &postXi);
    ASSERT_TRUE(rec.stepped);
    fe::LiveStateMatrix postA18 = exportLiveBlock(postT);
    postA18(kExportUnusedLiveState, kExportUnusedLiveState) = 1.0;
    const fe::LiveXiMatrix postXi18 = exportLiveXi(postXi);
    ASSERT_TRUE(companion.onLiveJosephStep(
      postA18, exportLiveBlock(postQ), exportLiveTheta(postTh), &postXi18, rec.post_xi_decay));
  }

  fe::MapWriteWitness write1;
  write1.writeKey = {1, 1, static_cast<std::uint8_t>(MapPointOrigin::kScanSeed)};
  write1.scanTimeSec = 1.0;
  write1.positionOdom = Eigen::Vector3d::Zero();
  write1.rotationOdom = Eigen::Quaterniond::Identity();
  write1.fWriteClone = fBase;
  write1.lWriteTheta = lBase;
  ASSERT_EQ(companion.onMapWriteCommitted(write1).decision.action, fe::AnchorAction::kCreateNewAnchor);
  const std::uint16_t slot1 = companion.keyframeManager().lookupWriteBatchShortCov(write1.writeKey)->anchorSlot;
  // Exact factor representation of Anchor 1's pose error: kappa_1 = E_live.topRows<6>() + lBase * Theta.
  E_anchor1.leftCols(nextCol) = E_live.topRows<6>().leftCols(nextCol);
  for (int c = 0; c < 7; ++c)
    E_anchor1.col(c) += lBase.col(c) * thetaSqrt(c);

  // Trigger unwitnessed filter-only reset (change_x): live error preserves pre-reset E_live (worst-case
  // adversarial correlation rho = +1 with Anchor 1!) plus an independent reset perturbation within the folded P_.
  state_ikfom stReset = kf.get_x();
  kf.change_x(stReset);
  const double pBaAfterReset = kf.get_P()(kBaZ, kBaZ);

  if (wheelBeforeFirstLidar) {
    // Regime B: wheel update runs BEFORE kResetFilterOnly / first pre-epoch LiDAR hit!
    Filter::LinearUpdateStep<1> wReacq;
    ASSERT_TRUE(
      kf.update_split<1>(1, hWheel, Scalar::Zero(), rWheel, Cov::Zero(), wReacq, nullptr, &sWheel, nullptr, 1.05));
    const double rho0 = Filter::gaitBiasDecay(0.05);
    const double inn0 = std::sqrt(std::max(0.0, 1.0 - rho0 * rho0));
    E_live.col(nextCol) = inn0 * E_live.col(13);
    E_anchor1.col(nextCol) = inn0 * E_anchor1.col(13);
    nextCol++;
    E_live.col(13) *= rho0;
    E_anchor1.col(13) *= rho0;
    ASSERT_TRUE(companion.onLiveJosephStep(fe::LiveStateMatrix::Identity(18, 18),
                                           fe::LiveStateMatrix::Zero(18, 18),
                                           fe::LiveThetaMatrix::Zero(18, 13),
                                           nullptr,
                                           rho0));
    E_live.leftCols(nextCol) = wReacq.transition * E_live.leftCols(nextCol);
    E_live.col(7) -= wReacq.gain * sWheel(0) * thetaSqrt(7);
    E_live.col(10) -= wReacq.gain * sWheel(3) * thetaSqrt(10);
    E_live.col(13) -= wReacq.gain * sWheel(6);
    E_live.col(nextCol++) = -wReacq.gain * std::sqrt(rWheel(0, 0));
  }

  fe::EndpointSummary epReset = ep1;
  epReset.stamp.ns = 1050000000LL;
  fe::EpochTransition tr;
  tr.kind = fe::EpochTransitionKind::kResetFilterOnly;
  tr.resetPLl = exportLiveBlock(kf.get_P());
  tr.resetJL = exportLiveTheta(*kf.calibrationHistory());
  tr.resetML = exportLiveXi(kf.gaitBiasCross());
  tr.lidarThetaScale = kf.effectiveLidarThetaScale();
  tr.wheelThetaScale = kf.effectiveWheelThetaScale();
  tr.xiScale = kf.effectiveXiScale();
  tr.liveResetAlreadyDoubled = !kf.isResetLiveDecouplePending();
  tr.resetEndpoint = epReset;
  tr.resetFBaseLive = fBase;
  tr.resetLBaseTheta = kf.effectiveLidarThetaScale() * lBase;
  ASSERT_TRUE(companion.onEpochTransition(tr));
  ASSERT_EQ(companion.exportEpoch(), 2U);

  std::uint16_t slot2 = lio_slam_core::kNoAnchorSlot;
  std::uint16_t slot3 = lio_slam_core::kNoAnchorSlot;
  bool hasAnchor2 = false;
  bool hasAnchor3 = false;

  Cov qStep = Cov::Zero();
  qStep.diagonal().head<3>().setConstant(2e-5);
  qStep.diagonal().segment<3>(3).setConstant(1e-5);
  qStep.diagonal().segment<3>(12).setConstant(1e-4);
  qStep.diagonal().segment<3>(15).setConstant(2e-9);
  qStep.diagonal().segment<3>(18).setConstant(kStepBa);
  qStep.diagonal().tail<2>().setConstant(1e-8);

  Cov phiStep = Cov::Identity();
  phiStep(0, 12) = kDt;
  phiStep(1, 13) = kDt;
  phiStep(2, 14) = kDt;
  phiStep(3, 15) = -kDt;
  phiStep(4, 16) = -kDt;
  phiStep(5, 17) = -kDt;
  phiStep(12, 18) = -kDt;
  phiStep(13, 19) = -kDt;
  phiStep(14, 20) = -kDt;

  for (int k = 0; k < kScans; ++k) {
    const double tNow = 1.15 + k * kDt;
    kf.restartLinearSteps();

    // 1. IMU prediction + OU gait shift.
    const double rhoStep = Filter::gaitBiasDecay(kDt);
    const double innStep = std::sqrt(std::max(0.0, 1.0 - rhoStep * rhoStep));
    E_live.col(nextCol) = innStep * E_live.col(13);
    E_anchor1.col(nextCol) = innStep * E_anchor1.col(13);
    if (hasAnchor2)
      E_anchor2.col(nextCol) = innStep * E_anchor2.col(13);
    if (hasAnchor3)
      E_anchor3.col(nextCol) = innStep * E_anchor3.col(13);
    nextCol++;
    E_live.col(13) *= rhoStep;
    E_anchor1.col(13) *= rhoStep;
    if (hasAnchor2)
      E_anchor2.col(13) *= rhoStep;
    if (hasAnchor3)
      E_anchor3.col(13) *= rhoStep;

    kf.predict_exact_step(kf.get_x(), phiStep, qStep, kDt);
    E_live.leftCols(nextCol) = phiStep * E_live.leftCols(nextCol);
    for (int i = 0; i < 23; ++i) {
      if (qStep(i, i) > 0.0)
        E_live(i, nextCol++) = std::sqrt(qStep(i, i));
    }
    fe::LiveStateMatrix livePhi = exportLiveBlock(phiStep);
    livePhi(kExportUnusedLiveState, kExportUnusedLiveState) = 1.0;
    ASSERT_TRUE(
      companion.onLiveJosephStep(livePhi, exportLiveBlock(qStep), fe::LiveThetaMatrix::Zero(18, 13), nullptr, rhoStep));

    // 2. Clustered LiDAR update: scans 0..99 hit pre-epoch Anchor 1 (+ current-epoch Anchor 2 once created);
    //    scans 100..199 hit current-epoch Anchor 2 (+ Anchor 3 once created).
    std::vector<std::uint16_t> hitSlots;
    if (k < 100) {
      hitSlots.push_back(slot1);
      if (hasAnchor2)
        hitSlots.push_back(slot2);
    } else {
      ASSERT_TRUE(hasAnchor2);
      hitSlots.push_back(slot2);
      if (hasAnchor3)
        hitSlots.push_back(slot3);
    }
    std::sort(hitSlots.begin(), hitSlots.end());

    lio_slam_core::SaturatedLidarNormalEquations<6> eq;
    eq.G.setZero();
    eq.b.setZero();
    eq.hit_slots = hitSlots;
    eq.slot_G.clear();
    for (std::size_t h = 0; h < hitSlots.size(); ++h) {
      fe::Matrix6d gBlk = fe::Matrix6d::Zero();
      gBlk.diagonal() << 40.0, 35.0, 50.0, 30.0, 30.0, 45.0;
      if (h == 1)
        gBlk *= 0.6;
      eq.slot_G.push_back(gBlk);
      eq.G += gBlk;
    }

    lio_slam_core::LidarDeskewUpdate deskew;
    deskew.lidar_theta_scale = kf.effectiveLidarThetaScale();
    deskew.lidar_theta_reacquire_pending = kf.isLidarThetaReacquirePending();
    deskew.reset_live_decouple_pending = kf.isResetLiveDecouplePending();
    deskew.pre_step_decoupled_live = kf.isPreLidarDecoupledLive();

    lio_slam_core::HitKeyframePrior prior;
    prior.deskew = &deskew;
    const auto & st = companion.storage();
    const auto hits = static_cast<Eigen::Index>(hitSlots.size());
    prior.gamma.assign(hitSlots.size(), fe::Matrix6d::Identity());
    prior.prepareAnchorBlocks(23, 6 * hits);
    prior.prepareAnchorSensitivity(6 * hits, 13);
    prior.prepareAnchorXi(6 * hits);
    prior.thetaCov = kf.thetaCovariance();
    prior.liveTheta = *kf.calibrationHistory();
    prior.poseTheta = Eigen::MatrixXd::Zero(6, 13);
    prior.poseTheta.leftCols<7>() = deskew.lidar_theta_scale * lBase.leftCols<7>();

    bool anyPreEpoch = false;
    for (Eigen::Index r = 0; r < hits; ++r) {
      const std::uint16_t s = hitSlots[static_cast<std::size_t>(r)];
      const auto * rec = companion.keyframeManager().anchorRecord(s);
      if (rec != nullptr && rec->bornExportEpoch < companion.exportEpoch())
        anyPreEpoch = true;
      const Eigen::Index sOff = fe::SkfPackedUpperStorage::poseOffset(s);
      prior.anchorXi.middleRows<6>(6 * r) = st.mB().middleRows<6>(sOff);
      prior.anchorTheta.middleRows<6>(6 * r) = st.jB().middleRows<6>(sOff);
      const auto liveBlk = st.pLb().block<fe::kLiveUpdateDim, 6>(0, sOff);
      for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row)
        prior.liveAnchor.block<1, 6>(kExportLiveFromFilter[row], 6 * r) = liveBlk.row(static_cast<Eigen::Index>(row));
      for (Eigen::Index c = r; c < hits; ++c) {
        prior.anchor.block<6, 6>(6 * r, 6 * c) = st.getBbBlock(s, hitSlots[static_cast<std::size_t>(c)]);
      }
    }
    const bool decouplePre = anyPreEpoch && !companion.isPreEpochAnchorsDecoupled();
    const bool lidarReacq = deskew.lidar_theta_reacquire_pending && deskew.reset_live_decouple_pending;
    const bool decoupleLive = (decouplePre || lidarReacq) && deskew.reset_live_decouple_pending;
    prior.hasPreEpochAnchor = anyPreEpoch;
    prior.needsLivePreEpochDecoupling = decoupleLive;
    if (decouplePre || decoupleLive) {
      for (Eigen::Index r = 0; r < hits; ++r) {
        const bool preR =
          companion.keyframeManager().anchorRecord(hitSlots[static_cast<std::size_t>(r)])->bornExportEpoch <
          companion.exportEpoch();
        if (preR) {
          if (decouplePre)
            prior.liveAnchor.middleCols<6>(6 * r).setZero();
        } else if (decoupleLive)
          prior.liveAnchor.middleCols<6>(6 * r) *= 2.0;
        for (Eigen::Index c = r; c < hits; ++c) {
          const bool preC =
            companion.keyframeManager().anchorRecord(hitSlots[static_cast<std::size_t>(c)])->bornExportEpoch <
            companion.exportEpoch();
          auto blk = prior.anchor.block<6, 6>(6 * r, 6 * c);
          if (preR != preC) {
            if (decouplePre)
              blk.setZero();
          } else if ((preR && decouplePre) || (!preR && decoupleLive))
            blk *= 2.0;
        }
      }
    }

    ctx.eq = &eq;
    ctx.prior = &prior;
    double solveTime = 0.0;
    kf.update_iterated_dyn_share_modified(0.001, solveTime);

    const auto & lu = kf.clusteredPoseUpdate();
    const auto stat = lio_slam_core::whitenLidarStatistic(eq);
    // Exact ground-truth update of E_live: e+ = A e - sum_r W_r kappa_r - K_z (C * lBase * Theta_7 + n_z)
    Eigen::MatrixXd nextE = lu.aTop18 * E_live.leftCols(nextCol);
    for (std::size_t h = 0; h < hitSlots.size(); ++h) {
      const Eigen::MatrixXd & anchorF = (hitSlots[h] == slot1)   ? E_anchor1
                                        : (hitSlots[h] == slot2) ? E_anchor2
                                                                 : E_anchor3;
      nextE -= lu.wTop18.middleCols<6>(static_cast<Eigen::Index>(6 * h)) * anchorF.leftCols(nextCol);
    }
    E_live.leftCols(nextCol) = nextE;
    const Eigen::Matrix<double, 23, 6> kModes = lu.gain * stat.modes;
    for (int c = 0; c < 7; ++c)
      E_live.col(c) -= kModes * lBase.col(c) * thetaSqrt(c);
    for (int m = 0; m < 6; ++m)
      E_live.col(nextCol++) = -lu.gain.col(m);

    // Mirror LiDAR witness into Companion.
    fe::LidarUpdateWitness lw;
    lw.aTop18 = exportLiveBlock(lu.aTop18);
    lw.aTop18(kExportUnusedLiveState, kExportUnusedLiveState) = 1.0;
    lw.hitSlots = hitSlots;
    lw.wTop18 = Eigen::MatrixXd::Zero(fe::kLiveUpdateDim, 6 * hits);
    for (std::size_t row = 0; row < kExportLiveFromFilter.size(); ++row)
      lw.wTop18.row(static_cast<Eigen::Index>(row)) = lu.wTop18.row(kExportLiveFromFilter[row]).leftCols(6 * hits);
    lw.cThetaTop18 = fe::LiveThetaMatrix::Zero(fe::kLiveUpdateDim, 13);
    const Eigen::Matrix<double, 23, 7> onCal = lu.resetGain * (kf.effectiveLidarThetaScale() * lBase.leftCols<7>());
    lw.cThetaTop18.leftCols<7>() = exportLiveTheta(onCal);
    lw.qKTop18 = exportLiveBlock(lu.qKTop18);
    lw.decoupledLivePrior = lu.decoupledLivePrior;
    ASSERT_TRUE(companion.onLidarClusterUpdate(lw)) << "scan=" << k;

    // 3. Post-LiDAR wheel update on every even scan.
    if (k % 2 == 0) {
      Filter::LinearUpdateStep<1> wStep;
      ASSERT_TRUE(
        kf.update_split<1>(1, hWheel, Scalar::Zero(), rWheel, Cov::Zero(), wStep, nullptr, &sWheel, nullptr, tNow));
      E_live.leftCols(nextCol) = wStep.transition * E_live.leftCols(nextCol);
      E_live.col(7) -= wStep.gain * sWheel(0) * thetaSqrt(7);
      E_live.col(10) -= wStep.gain * sWheel(3) * thetaSqrt(10);
      E_live.col(13) -= wStep.gain * sWheel(6);
      E_live.col(nextCol++) = -wStep.gain * std::sqrt(rWheel(0, 0));

      Cov preT, preQ, postT, postQ;
      Filter::CalibrationHistory preTh, postTh;
      Filter::XiCross preXi, postXi;
      const auto rec = kf.takeLinearSteps(preT, preQ, preTh, postT, postQ, postTh, &preXi, &postXi);
      ASSERT_TRUE(rec.stepped);
      fe::LiveStateMatrix postA18 = exportLiveBlock(postT);
      postA18(kExportUnusedLiveState, kExportUnusedLiveState) = 1.0;
      const fe::LiveXiMatrix postXi18 = exportLiveXi(postXi);
      ASSERT_TRUE(companion.onLiveJosephStep(postA18,
                                             exportLiveBlock(postQ),
                                             exportLiveTheta(postTh),
                                             rec.post_has_xi ? &postXi18 : nullptr,
                                             rec.post_xi_decay,
                                             rec.post_decoupled_live));
    }

    // Create current-epoch Anchor 2 at k == 1 and Anchor 3 at k == 100.
    if (k == 1 || k == 100) {
      fe::MapWriteWitness wr;
      wr.writeKey = {
        static_cast<std::uint64_t>(10 + k), 1, static_cast<std::uint8_t>(MapPointOrigin::kScanIncremental)};
      wr.scanTimeSec = tNow;
      wr.positionOdom = Eigen::Vector3d((k == 1) ? 3.5 : 8.0, 0.0, 0.0);
      wr.rotationOdom = Eigen::Quaterniond::Identity();
      wr.fWriteClone = fBase;
      wr.lWriteTheta = kf.effectiveLidarThetaScale() * lBase;
      ASSERT_EQ(companion.onMapWriteCommitted(wr).decision.action, fe::AnchorAction::kCreateNewAnchor);
      const std::uint16_t created = companion.keyframeManager().lookupWriteBatchShortCov(wr.writeKey)->anchorSlot;
      Eigen::MatrixXd & dst = (k == 1) ? E_anchor2 : E_anchor3;
      dst.leftCols(nextCol) = E_live.topRows<6>().leftCols(nextCol);
      for (int c = 0; c < 7; ++c)
        dst.col(c) += lBase.col(c) * thetaSqrt(c);
      if (k == 1) {
        slot2 = created;
        hasAnchor2 = true;
      } else {
        slot3 = created;
        hasAnchor3 = true;
      }
    }

    // Verify exact Companion <-> esekf parity, analytical Loewner dominance, and linear O(k) P_ba walk on EVERY scan!
    ASSERT_NE(kf.calibrationHistory(), nullptr);
    EXPECT_LT((companion.storage().pLl() - exportLiveBlock(kf.get_P())).cwiseAbs().maxCoeff(), 1e-11)
      << "regime=" << wheelBeforeFirstLidar << " scan=" << k;
    EXPECT_LT((companion.storage().jL() - exportLiveTheta(*kf.calibrationHistory())).cwiseAbs().maxCoeff(), 1e-11)
      << "regime=" << wheelBeforeFirstLidar << " scan=" << k;
    EXPECT_LT((companion.storage().mL() - exportLiveXi(kf.gaitBiasCross())).cwiseAbs().maxCoeff(), 1e-11)
      << "regime=" << wheelBeforeFirstLidar << " scan=" << k;

    const Cov pTrue = E_live.leftCols(nextCol) * E_live.leftCols(nextCol).transpose();
    const double minEig = Eigen::SelfAdjointEigenSolver<Cov>(kf.totalCovariance() - pTrue).eigenvalues().minCoeff();
    EXPECT_GE(minEig, -1e-11) << "regime=" << wheelBeforeFirstLidar << " scan=" << k;
    EXPECT_LE(kf.get_P()(kBaZ, kBaZ), 2.0 * pBaAfterReset + (k + 5.0) * 2.0 * kStepBa + 1e-12)
      << "regime=" << wheelBeforeFirstLidar << " scan=" << k;
  }

  // 4096-trial Monte-Carlo check at scan 199 against reported totalCovariance().
  constexpr int kTrials = 4096;
  std::mt19937_64 rng(wheelBeforeFirstLidar ? 20261209ULL : 20261208ULL);
  std::normal_distribution<double> stdNorm(0.0, 1.0);
  Eigen::MatrixXd zMat(nextCol, kTrials);
  for (int j = 0; j < kTrials; ++j) {
    for (int i = 0; i < nextCol; ++i)
      zMat(i, j) = stdNorm(rng);
  }
  const Eigen::MatrixXd samples = E_live.leftCols(nextCol) * zMat;
  const Cov pMc = (samples * samples.transpose()) / static_cast<double>(kTrials);
  const Cov pTrueFinal = E_live.leftCols(nextCol) * E_live.leftCols(nextCol).transpose();
  const double maxTrueDiag = pTrueFinal.diagonal().maxCoeff();
  EXPECT_LT((pMc - pTrueFinal).cwiseAbs().maxCoeff(), 0.12 * maxTrueDiag);
  EXPECT_GE(Eigen::SelfAdjointEigenSolver<Cov>(kf.totalCovariance() - pMc).eigenvalues().minCoeff(),
            -0.08 * maxTrueDiag);
  kf.clear_dyn_share_context();
}

// T2-3 / NEW-P1-01 / FOLLOWUP-P2-01: 200-scan post-kResetFilterOnly multi-step matrix + 4096-trial MC oracle
// covering both Regime A (LiDAR hits pre-epoch anchor before wheel) and Regime B (wheel decouples live first).
TEST(SpatialKeyframeWitness, PostReset200ScanMultiStepOracleLoewnerDominanceAndBoundedness)
{
  runPostReset200ScanOracleRegime(false);
  runPostReset200ScanOracleRegime(true);
}
}  // namespace
