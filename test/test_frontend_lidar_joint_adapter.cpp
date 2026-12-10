#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <fast_lio_interfaces/fe_export_v2/companion_async_worker.hpp>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <sys/resource.h>
#include <vector>

#include "IMU_Processing.hpp"
#include "frontend_lidar_joint_adapter.hpp"
#include "frontend_measurement.hpp"
#include "plane_fit.hpp"
#include "scan_coherent_pose_noise.hpp"

namespace
{
// A companion that carries the 13 calibration columns the filter considers: the lidar extrinsic, the head's time
// offset and the wheel extrinsic.
lio_slam_core::fe_export_v2::CompanionConfig considerCompanionConfig()
{
  namespace fe = lio_slam_core::fe_export_v2;
  fe::CompanionConfig cfg;
  cfg.mapInsertionMode = fe::MapInsertionPoseMode::kMainFilterPose;
  cfg.keyframeConfig = fe::B2CappedConfig::schemeBeta();
  cfg.clockDomain = "steady";
  cfg.clockEpoch = 1;
  cfg.thetaCols = esekfom::esekf<state_ikfom, 12, input_ikfom>::kConsiderThetaCols;
  cfg.bodyFrameAttitudeError = true;
  cfg.liveSourcesWitnessed = true;
  fe::ThetaColumnGroup extGrp;
  extGrp.kind = fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic;
  extGrp.headIndex = 1;
  extGrp.colOffset = 0;
  extGrp.colDim = 6;
  extGrp.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(extGrp.kind);
  extGrp.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(extGrp);
  fe::ThetaColumnGroup tauGrp;
  tauGrp.kind = fe::ThetaGroupKind::kHeadTimeOffset;
  tauGrp.headIndex = 1;
  tauGrp.colOffset = 6;
  tauGrp.colDim = 1;
  tauGrp.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(tauGrp.kind);
  tauGrp.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(tauGrp);
  fe::ThetaColumnGroup wheelGrp;
  wheelGrp.kind = fe::ThetaGroupKind::kWheelRigidExtrinsic;
  wheelGrp.headIndex = 0;
  wheelGrp.colOffset = 7;
  wheelGrp.colDim = 6;
  wheelGrp.calibrationRef = fe::makeUnitWheelCalibrationRef();
  wheelGrp.relationship = fe::SourceRelationship::kProvenIndependent;
  cfg.thetaLayout.push_back(wheelGrp);
  return cfg;
}
}  // namespace

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define FASTLIO_TEST_HAS_SANITIZER_ALLOC_HOOK 1
#endif
#endif
#if !defined(FASTLIO_TEST_HAS_SANITIZER_ALLOC_HOOK) && (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__))
#define FASTLIO_TEST_HAS_SANITIZER_ALLOC_HOOK 1
#endif

#if defined(FASTLIO_TEST_HAS_SANITIZER_ALLOC_HOOK) || defined(__GLIBC__)
// Eigen 3.3 may call malloc directly. Count actual heap acquisitions, including C++ allocation,
// only inside the warmed operations. Under ASan/TSan, use the sanitizer runtime's malloc hook
// instead of overriding glibc's allocator symbols (which would bypass libasan initialization).
namespace
{
std::atomic<bool> gAnchorAllocOpen{false};
std::atomic<std::size_t> gAnchorAllocCount{0};

void noteAnchorAlloc() noexcept
{
  if (gAnchorAllocOpen.load(std::memory_order_relaxed))
    gAnchorAllocCount.fetch_add(1, std::memory_order_relaxed);
}

struct ScopedAnchorAllocCounter
{
  ScopedAnchorAllocCounter() noexcept
  {
    gAnchorAllocCount.store(0, std::memory_order_relaxed);
    gAnchorAllocOpen.store(true, std::memory_order_release);
  }
  ~ScopedAnchorAllocCounter() noexcept { gAnchorAllocOpen.store(false, std::memory_order_release); }
  std::size_t close() noexcept
  {
    gAnchorAllocOpen.store(false, std::memory_order_release);
    return gAnchorAllocCount.load(std::memory_order_acquire);
  }
};
}  // namespace

#if defined(FASTLIO_TEST_HAS_SANITIZER_ALLOC_HOOK)
extern "C" void __sanitizer_malloc_hook(const volatile void *, std::size_t)
{
  noteAnchorAlloc();
}
#else
extern "C" void * __libc_malloc(std::size_t) noexcept;
extern "C" void * __libc_calloc(std::size_t, std::size_t) noexcept;
extern "C" void * __libc_realloc(void *, std::size_t) noexcept;
extern "C" void * malloc(std::size_t n) noexcept
{
  noteAnchorAlloc();
  return __libc_malloc(n);
}
extern "C" void * calloc(std::size_t n, std::size_t size) noexcept
{
  noteAnchorAlloc();
  return __libc_calloc(n, size);
}
extern "C" void * realloc(void * p, std::size_t n) noexcept
{
  if (n)
    noteAnchorAlloc();
  return __libc_realloc(p, n);
}
#endif

TEST(FrontendMeasurementAnchorScratch, FourAndTwelveHitsReuseLiveAndFrozenWitnessBuffers)
{
  fast_lio::MeasurementClusters clusters;
  fast_lio::CompanionFeed feed;
  lio_slam_core::CollectiveSkfUpdate<6, 23> out;
  out.gain.setZero();
  out.kActive.setZero();
  out.anchor.transform.setZero(6, 72);
  const Eigen::Matrix<double, 23, 23> reset = Eigen::Matrix<double, 23, 23>::Identity();
  auto pack = [&](int hits) {
    const int cols = 6 * hits;
    clusters.keyframes.prepareAnchorBlocks(23, cols);
    clusters.keyframes.prepareAnchorSensitivity(cols, 7);
    out.anchor.cols = cols;
    lio_slam_core::closeCollectiveWitness(reset, out);
    feed.prepareWitnessGain(hits);
    return feed.lidarUpdate.wTop18.cols() == cols && clusters.keyframes.anchor.cols() >= cols;
  };
  ASSERT_TRUE(pack(12));
  ASSERT_TRUE(pack(4));
  bool shapes = true;
  std::size_t allocations = 0;
  {
    ScopedAnchorAllocCounter counter;
    for (int i = 0; i < 20; ++i)
      shapes &= pack(i % 2 ? 4 : 12);
    allocations = counter.close();
  }
  EXPECT_TRUE(shapes);
  EXPECT_EQ(allocations, 0U);
}

// Astra P1-08 & Route A Oracle 7: full 13D steady-state loop (esekf predict + 13D clustered LiDAR update alternating
// 4 <-> 16 hit keyframes + update_simple_consider + update_split + apply_linear_state_transform + Companion replay)
// performs strictly 0 heap allocations (malloc/calloc/realloc) after warmup and keeps Companion (P_LL, J_L, M_L)
// synchronized with esekf to < 1e-14.
namespace
{
// The clustered LiDAR update's wall time, one update at a time in microseconds: after the allocation check and
// `warmup` more frames, `repetitions` runs of `updates` frames, hitting 16 and 4 keyframes in turn as the check does.
struct UpdateTimes
{
  int warmup = 0;
  int updates = 0;
  int repetitions = 0;
  std::vector<std::vector<double>> sixteenHits, fourHits;  // one sample per repetition
};

// With the gauge-separated ledger gain the frame carries the LiDAR ledger's direct sensitivity and passes the ledger
// zeroed with its tilt-only sensitivities beside it, filled as the measurement fills them: the keyframes' once per
// frame, the frame's at each evaluation. Each iteration solves twice and the filter lends its own ledger to both.
void runFull13DSteadyStateLoop(bool gaugeSeparated, UpdateTimes * times = nullptr)
{
  namespace fe = lio_slam_core::fe_export_v2;
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  using Cov = Filter::cov;

  auto kf = std::make_unique<Filter>();
  double eps[23];
  std::fill(std::begin(eps), std::end(eps), 1e-3);

  const fe::CompanionConfig cfg = considerCompanionConfig();
  fe::FixedMapSkfCompanion companion;

  Cov p0 = 0.05 * Cov::Identity();
  kf->change_P(p0);
  kf->resetCalibration();
  if (gaugeSeparated) {
    Filter::LidarThetaCovariance ledger = Filter::LidarThetaCovariance::Zero();
    ledger.diagonal() << 1e-4, 1e-4, 1e-4, 1.2e-5, 1.2e-5, 1.2e-5, 1e-6;
    kf->setLidarThetaCovariance(ledger);
    kf->setGaugeSeparatedLedgerGain(true);
  }
  fe::EndpointSummary ep{};
  ep.stamp = fe::ClockStamp{"steady", 1, 100000000LL};
  ep.pOdomBase = Eigen::Vector3d::Zero();
  ep.qOdomBase = Eigen::Quaterniond::Identity();
  ep.construction = fe::EndpointConstruction::kCommittedFeScan;
  const fe::Row6xLiveMatrix fBase = fast_lio::exportPoseJacobian(Eigen::Quaterniond::Identity());
  const Eigen::MatrixXd fBaseCol = fBase;
  const Eigen::MatrixXd lBase = Eigen::MatrixXd::Zero(fe::kPoseTangentDim, 13);
  ASSERT_TRUE(companion.initialize(cfg,
                                   fast_lio::exportLiveBlock(kf->get_P()),
                                   fast_lio::exportLiveTheta(*kf->calibrationHistory()),
                                   ep,
                                   fBase,
                                   lBase));

  // Pre-seed 16 active spatial keyframes so 4 <-> 16 hits exercise full scratch reuse.
  std::vector<std::uint16_t> allSlots;
  allSlots.reserve(16);
  for (int k = 0; k < 16; ++k) {
    fe::MapWriteWitness commit;
    commit.writeKey = {static_cast<std::uint64_t>(k + 1), 1, 2};
    commit.scanTimeSec = 0.1 * (k + 1);
    commit.positionOdom = Eigen::Vector3d(4.0 * k, 0.0, 0.0);
    commit.rotationOdom = Eigen::Quaterniond::Identity();
    commit.fWriteClone = fBase;
    commit.lWriteTheta = lBase;
    const fe::MapWriteResult res = companion.onMapWriteCommitted(commit);
    ASSERT_EQ(res.decision.action, fe::AnchorAction::kCreateNewAnchor);
    allSlots.push_back(res.decision.anchorSlot);
  }

  // Reusable per-scan workspaces (zero allocation once warmed to max 16 hits).
  lio_slam_core::SaturatedLidarNormalEquations<6> eq;
  eq.hit_slots.reserve(16);
  eq.slot_G.reserve(16);
  lio_slam_core::HitKeyframePrior prior;
  prior.gamma.reserve(16);
  prior.prepareAnchorBlocks(23, 6 * 16);
  prior.prepareAnchorSensitivity(6 * 16, 13);
  prior.prepareAnchorXi(6 * 16);
  prior.thetaCov =
    gaugeSeparated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(13, 13)) : Eigen::MatrixXd(kf->thetaCovariance());
  prior.liveTheta.setZero(23, 13);
  prior.poseTheta.setZero(6, 13);
  if (gaugeSeparated) {
    const Eigen::Vector3d still = Eigen::Vector3d::Zero();
    prior.poseTheta.leftCols<7>() = fast_lio::calibrationAsPoseError(
      Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity(), Eigen::Vector3d(-0.25, 0.0, -0.18), still, still);
  }
  Filter::CalibrationHistory cTheta = Filter::CalibrationHistory::Zero();
  fast_lio::CompanionFeed feed;
  feed.prepareWitnessGain(16);
  feed.prepareWitnessTheta(13);
  feed.lidarUpdate.hitSlots.reserve(16);

  struct EvalCtx
  {
    lio_slam_core::SaturatedLidarNormalEquations<6> * eq;
    lio_slam_core::HitKeyframePrior * prior;
    bool gaugeSeparated;
  } evalCtx{&eq, &prior, gaugeSeparated};

  kf->init_dyn_share_context(
    nullptr,
    nullptr,
    nullptr,
    [](void * ctx, state_ikfom & s, esekfom::dyn_share_datastruct<double> & data) {
      auto * c = static_cast<EvalCtx *>(ctx);
      if (c->gaugeSeparated)
        fast_lio::fillGaugePoseTheta(s.rot.toRotationMatrix(), -s.grav.get_vect().normalized(), *c->prior);
      data.valid = true;
      data.pose_equations = c->eq;
      data.keyframes = c->prior;
    },
    &evalCtx,
    2,
    eps);

  const Cov phi = Cov::Identity();
  const Cov qStep = 1e-4 * Cov::Identity();
  Eigen::Matrix<double, 3, 23> hSimple = Eigen::Matrix<double, 3, 23>::Zero();
  hSimple.block<3, 3>(0, 12).setIdentity();
  const Eigen::Vector3d rSimple = Eigen::Vector3d::Zero();
  const Eigen::Vector3d rDiag = Eigen::Vector3d::Constant(0.05);
  const Eigen::Matrix<double, 23, 1> gainRows = Eigen::Matrix<double, 23, 1>::Ones();

  Eigen::Matrix<double, 3, 9> sWheel = Eigen::Matrix<double, 3, 9>::Zero();
  sWheel(0, 0) = 0.05;
  sWheel(0, 6) = 0.04;
  const Eigen::Matrix3d rWheel = 0.02 * Eigen::Matrix3d::Identity();

  Cov clampF = Cov::Identity();
  clampF(12, 12) = 0.0;
  Cov clampQ = Cov::Zero();
  clampQ(12, 12) = 0.01;

  fe::LiveStateMatrix liveA(fe::kLiveUpdateDim, fe::kLiveUpdateDim);
  fe::LiveStateMatrix liveQ(fe::kLiveUpdateDim, fe::kLiveUpdateDim);
  fe::LiveThetaMatrix liveB(fe::kLiveUpdateDim, 13);
  fe::LiveXiMatrix liveXi(fe::kLiveUpdateDim, fe::kGaitBiasDim);
  fe::LiveThetaMatrix zeroCTheta = fe::LiveThetaMatrix::Zero(fe::kLiveUpdateDim, 13);
  std::vector<double> * updateMicros = nullptr;

  auto runFrame = [&](int frameIdx, int hits) {
    kf->restartLinearSteps();
    // 1. Predict
    kf->predict_exact_step(kf->get_x(), phi, qStep, 0.1);
    liveA = fast_lio::exportLiveBlock(phi);
    liveA(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
    liveQ = fast_lio::exportLiveBlock(qStep);
    liveB.setZero();
    ASSERT_TRUE(companion.onLiveJosephStep(liveA, liveQ, liveB, nullptr, Filter::gaitBiasDecay(0.1)));

    // 2. Pre-LiDAR linear transform (clamp)
    kf->apply_linear_state_transform(clampF, clampQ);

    // 3. Clustered LiDAR update with `hits` active keyframes
    const auto & st = companion.storage();
    const fe::LiveStateMatrix preA18 = fast_lio::exportLiveBlock(kf->preLidarTransition());
    eq.hit_slots.clear();
    eq.slot_G.clear();
    eq.G.setZero();
    eq.b.setZero();
    prior.gamma.clear();
    prior.prepareAnchorBlocks(23, 6 * hits);
    prior.prepareAnchorSensitivity(6 * hits, 13);
    prior.prepareAnchorXi(6 * hits);
    prior.hasPreEpochAnchor = false;
    prior.needsLivePreEpochDecoupling = false;
    for (int r = 0; r < hits; ++r) {
      const std::uint16_t slot = allSlots[static_cast<std::size_t>(r)];
      eq.hit_slots.push_back(slot);
      fe::Matrix6d gSlot = fe::Matrix6d::Zero();
      gSlot.diagonal().setConstant(5.0);
      eq.slot_G.push_back(gSlot);
      eq.G += gSlot;
      prior.gamma.push_back(fe::Matrix6d::Identity());
      const Eigen::Index sOff = fe::SkfPackedUpperStorage::poseOffset(slot);
      const Eigen::Matrix<double, fe::kLiveUpdateDim, fe::kPoseTangentDim> liveBlk =
        preA18 * st.pLb().block<fe::kLiveUpdateDim, fe::kPoseTangentDim>(0, sOff);
      for (std::size_t row = 0; row < fast_lio::kExportLiveFromFilter.size(); ++row) {
        prior.liveAnchor.block<1, 6>(fast_lio::kExportLiveFromFilter[row], 6 * r) =
          liveBlk.row(static_cast<Eigen::Index>(row));
      }
      for (int c = r; c < hits; ++c) {
        prior.anchor.block<6, 6>(6 * r, 6 * c) = st.getBbBlock(slot, allSlots[static_cast<std::size_t>(c)]);
      }
      prior.anchorTheta.middleRows<6>(6 * r) = st.jB().middleRows<6>(sOff);
      prior.anchorXi.middleRows<6>(6 * r) = st.mB().middleRows<6>(sOff);
    }
    prior.liveTheta = *kf->calibrationHistory();
    if (gaugeSeparated)
      fast_lio::fillGaugeAnchorTheta(
        prior.gamma, prior.anchorTheta, -kf->get_x().grav.get_vect().normalized(), prior.gaugeAnchorTheta);
    double solveTime = 0.0;
    const auto updateStart = std::chrono::steady_clock::now();
    kf->update_iterated_dyn_share_modified(1e-3, solveTime);
    if (updateMicros != nullptr)
      updateMicros->push_back(
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - updateStart).count());

    // 4. Post-LiDAR update_simple_consider + wheel update_split
    kf->update_simple_consider(hSimple, rSimple, rDiag, gainRows);
    Filter::LinearUpdateStep<3> wStep;
    ASSERT_TRUE(kf->update_split<3>(
      3, hSimple, rSimple, rWheel, Cov::Zero(), wStep, nullptr, &sWheel, nullptr, 0.1 * (frameIdx + 1)));

    // 5. Take pre/post steps & replay into Companion
    Cov preA, preQ, postA, postQ;
    Filter::CalibrationHistory preB, postB;
    Filter::XiCross preXi, postXi;
    const auto rec = kf->takeLinearSteps(preA, preQ, preB, postA, postQ, postB, &preXi, &postXi);
    ASSERT_TRUE(rec.exact && rec.pre_stepped && rec.lidar_closed && rec.stepped);

    liveA = fast_lio::exportLiveBlock(preA);
    liveA(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
    liveQ = fast_lio::exportLiveBlock(preQ);
    liveB = fast_lio::exportLiveTheta(preB);
    liveXi = fast_lio::exportLiveXi(preXi);
    ASSERT_TRUE(companion.onLiveJosephStep(liveA, liveQ, liveB, &liveXi, rec.pre_xi_decay));

    const auto & lu = kf->clusteredPoseUpdate();
    feed.lidarUpdate.aTop18 = fast_lio::exportLiveBlock(lu.aTop18);
    feed.lidarUpdate.aTop18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
    feed.lidarUpdate.hitSlots.assign(eq.hit_slots.begin(), eq.hit_slots.end());
    feed.prepareWitnessGain(hits);
    for (std::size_t row = 0; row < fast_lio::kExportLiveFromFilter.size(); ++row) {
      feed.lidarUpdate.wTop18.row(static_cast<Eigen::Index>(row)) =
        lu.wTop18.row(fast_lio::kExportLiveFromFilter[row]).leftCols(6 * hits);
    }
    if (gaugeSeparated) {
      cTheta.noalias() = lu.resetGain * prior.poseTheta;
      feed.lidarUpdate.cThetaTop18 = fast_lio::exportLiveTheta(cTheta);
    } else {
      feed.lidarUpdate.cThetaTop18 = zeroCTheta;
    }
    feed.lidarUpdate.qKTop18 = fast_lio::exportLiveBlock(lu.qKTop18);
    ASSERT_TRUE(companion.onLidarClusterUpdate(feed.lidarUpdate));

    liveA = fast_lio::exportLiveBlock(postA);
    liveA(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
    liveQ = fast_lio::exportLiveBlock(postQ);
    liveB = fast_lio::exportLiveTheta(postB);
    liveXi = fast_lio::exportLiveXi(postXi);
    ASSERT_TRUE(companion.onLiveJosephStep(liveA, liveQ, liveB, &liveXi, rec.post_xi_decay));
    ep.stamp.ns = 100000000LL + 100000000LL * static_cast<std::int64_t>(frameIdx + 1);
    ASSERT_TRUE(companion.onScanCommitted(ep, fBaseCol, lBase));
  };

  // Warmup every checkpoint/replay ring slot at the 16-hit high-water mark plus one 4-hit frame so all
  // ring and witness scratch buffers reach steady-state capacity.
  for (int w = 0; w < static_cast<int>(fe::kCheckpointRingCapacity); ++w) {
    runFrame(w, 16);
  }
  runFrame(static_cast<int>(fe::kCheckpointRingCapacity), 4);
  // The lent ledger is handed back zeroed, as the measurement passed it.
  ASSERT_EQ(prior.thetaCov.isZero(0.0), gaugeSeparated);

  std::size_t allocations = 0;
  const int baseFrame = static_cast<int>(fe::kCheckpointRingCapacity) + 1;
  {
    ScopedAnchorAllocCounter counter;
    for (int i = 0; i < 20; ++i) {
      runFrame(baseFrame + i, (i % 2 == 0) ? 16 : 4);
    }
    allocations = counter.close();
  }

  EXPECT_EQ(allocations, 0U);
  EXPECT_LT((companion.storage().pLl() - fast_lio::exportLiveBlock(kf->get_P())).cwiseAbs().maxCoeff(), 1e-14);
  EXPECT_LT((companion.storage().jL() - fast_lio::exportLiveTheta(*kf->calibrationHistory())).cwiseAbs().maxCoeff(),
            1e-14);
  EXPECT_LT((companion.storage().mL() - fast_lio::exportLiveXi(kf->gaitBiasCross())).cwiseAbs().maxCoeff(), 1e-14);

  if (times == nullptr)
    return;
  int frame = baseFrame + 20;
  for (int i = 0; i < times->warmup; ++i, ++frame)
    runFrame(frame, (i % 2 == 0) ? 16 : 4);
  for (int rep = 0; rep < times->repetitions; ++rep) {
    auto & sixteen = times->sixteenHits.emplace_back();
    auto & four = times->fourHits.emplace_back();
    sixteen.reserve(static_cast<std::size_t>(times->updates));
    four.reserve(static_cast<std::size_t>(times->updates));
    for (int i = 0; i < times->updates; ++i, ++frame) {
      updateMicros = (i % 2 == 0) ? &sixteen : &four;
      runFrame(frame, (i % 2 == 0) ? 16 : 4);
    }
  }
  updateMicros = nullptr;
}
}  // namespace

TEST(FrontendMeasurementAnchorScratch, Full13DSteadyStateLoopAllocatesZeroBytesAndMatchesCompanion)
{
  runFull13DSteadyStateLoop(false);
}

TEST(FrontendMeasurementAnchorScratch, GaugeSeparatedSteadyStateLoopAllocatesZeroBytesAndMatchesCompanion)
{
  runFull13DSteadyStateLoop(true);
}

// The clustered LiDAR update of the two loops above, timed one update at a time: their difference is what the gauge
// separation costs. For each loop and number of keyframes hit, prints the median over the repetitions of each
// repetition's median and 99th percentile, with their range over the repetitions, in microseconds per update.
TEST(FrontendMeasurementAnchorScratch, DISABLED_BenchmarkStage2AGaugeSeparationHotpath)
{
  constexpr int kWarmup = 200, kUpdates = 2000, kRepetitions = 30;
  const auto percentile = [](std::vector<double> sample, double p) {
    std::sort(sample.begin(), sample.end());
    const auto rank = static_cast<std::size_t>(std::ceil(p * static_cast<double>(sample.size())));
    return sample[std::max<std::size_t>(rank, 1) - 1];
  };
  for (const bool gaugeSeparated : {false, true}) {
    UpdateTimes times;
    times.warmup = kWarmup;
    times.updates = kUpdates;
    times.repetitions = kRepetitions;
    runFull13DSteadyStateLoop(gaugeSeparated, &times);
    for (const auto & [hits, runs] : {std::pair{16, &times.sixteenHits}, std::pair{4, &times.fourHits}}) {
      ASSERT_EQ(runs->size(), static_cast<std::size_t>(kRepetitions));
      std::vector<double> medians, p99s;
      for (const auto & run : *runs) {
        ASSERT_EQ(run.size(), static_cast<std::size_t>(kUpdates / 2));
        medians.push_back(percentile(run, 0.5));
        p99s.push_back(percentile(run, 0.99));
      }
      const auto [medianLow, medianHigh] = std::minmax_element(medians.begin(), medians.end());
      const auto [p99Low, p99High] = std::minmax_element(p99s.begin(), p99s.end());
      std::cout << std::fixed << std::setprecision(2) << "[BENCH] "
                << (gaugeSeparated ? "GaugeSeparatedSteadyStateLoop" : "Full13DSteadyStateLoop") << " hits=" << hits
                << " samples/rep=" << runs->front().size() << " reps=" << runs->size()
                << " median_us=" << percentile(medians, 0.5) << " [" << *medianLow << ", " << *medianHigh << "]"
                << " p99_us=" << percentile(p99s, 0.5) << " [" << *p99Low << ", " << *p99High << "]\n";
    }
  }
}
#endif

// The tilt-only sensitivities as the measurement fills them for the gauge rows (Theorem 5.2): carried to the frame,
// each hit keyframe's rows are the tilt across the frame's up of its own carried rows, gamma g = S gamma a with
// S = diag(0, I - u u^T) and u the frame's up, and the frame's own are S (liveTheta's pose rows + poseTheta) beside a
// zero live sensitivity.
TEST(FrontendMeasurementAnchorScratch, GaugeNuisanceKeepsOnlyTheTiltAcrossTheFramesUp)
{
  std::mt19937 rng(20261214U);
  std::normal_distribution<double> unit(0.0, 1.0);
  const auto gaussian = [&](Eigen::Index rows, Eigen::Index cols) {
    Eigen::MatrixXd m(rows, cols);
    for (Eigen::Index c = 0; c < cols; ++c) {
      for (Eigen::Index r = 0; r < rows; ++r) {
        m(r, c) = unit(rng);
      }
    }
    return m;
  };
  const Eigen::Matrix3d rotation =
    Eigen::AngleAxisd(0.8, Eigen::Vector3d(0.3, -0.2, 0.93).normalized()).toRotationMatrix();
  const Eigen::Vector3d up = Eigen::Vector3d(0.05, -0.03, 1.0).normalized();
  const Eigen::Vector3d u = rotation.transpose() * up;
  Eigen::Matrix<double, 6, 6> tilt = Eigen::Matrix<double, 6, 6>::Zero();
  tilt.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() - u * u.transpose();

  // Two hits in room for three, as after a wider frame.
  lio_slam_core::HitKeyframePrior prior;
  prior.prepareAnchorSensitivity(6 * 3, 13);
  prior.anchorTheta = gaussian(6 * 3, 13);
  for (int r = 0; r < 2; ++r) {
    const Eigen::Vector3d arm = 3.0 * gaussian(3, 1);
    fast_lio::fe::Matrix6d gamma = fast_lio::fe::Matrix6d::Identity();
    gamma.block<3, 3>(0, 3) << 0.0, arm.z(), -arm.y(), -arm.z(), 0.0, arm.x(), arm.y(), -arm.x(), 0.0;
    gamma.block<3, 3>(3, 3) = rotation.transpose();
    prior.gamma.push_back(gamma);
  }
  prior.liveTheta = gaussian(23, 13);
  prior.poseTheta = gaussian(6, 13);
  fast_lio::fillGaugeAnchorTheta(prior.gamma, prior.anchorTheta, up, prior.gaugeAnchorTheta);
  fast_lio::fillGaugePoseTheta(rotation, up, prior);

  for (std::size_t r = 0; r < prior.gamma.size(); ++r) {
    const auto row = static_cast<Eigen::Index>(6 * r);
    const Eigen::Matrix<double, 6, 13> carried = prior.gamma[r] * prior.anchorTheta.middleRows<6>(row);
    const Eigen::Matrix<double, 6, 13> gauge = prior.gamma[r] * prior.gaugeAnchorTheta.middleRows<6>(row);
    EXPECT_LT((gauge - tilt * carried).cwiseAbs().maxCoeff(), 1e-12 * carried.cwiseAbs().maxCoeff());
  }
  ASSERT_EQ(prior.gaugeLiveTheta.rows(), 23);
  ASSERT_EQ(prior.gaugeLiveTheta.cols(), 13);
  EXPECT_TRUE(prior.gaugeLiveTheta.isZero(0.0));
  const Eigen::Matrix<double, 6, 13> frame = tilt * (prior.liveTheta.topRows<6>() + prior.poseTheta);
  ASSERT_EQ(prior.gaugePoseTheta.rows(), 6);
  ASSERT_EQ(prior.gaugePoseTheta.cols(), 13);
  EXPECT_LT((prior.gaugePoseTheta - frame).cwiseAbs().maxCoeff(), 1e-14 * frame.cwiseAbs().maxCoeff());
}

TEST(FrontendMeasurementDeskew, FootfallShearEntersIndependentNoiseWithoutPollutingTailFeedback)
{
  fast_lio::FrontendParams params{};
  fast_lio::FrontendMeasurement measurement{params};

  ::MapBackend localMap;
  localMap.set_downsample_param(0.05F);
  PointVector mapPts;
  for (int i = -12; i <= 12; ++i) {
    for (int j = -12; j <= 12; ++j) {
      PointType pFloor;
      pFloor.x = 2.0F + 0.15F * static_cast<float>(i);
      pFloor.y = 0.15F * static_cast<float>(j);
      pFloor.z = -1.0F;
      mapPts.push_back(pFloor);

      PointType pWallX;
      pWallX.x = 4.0F;
      pWallX.y = 0.15F * static_cast<float>(i);
      pWallX.z = 0.5F + 0.15F * static_cast<float>(j);
      mapPts.push_back(pWallX);

      PointType pWallY;
      pWallY.x = 1.5F + 0.15F * static_cast<float>(i);
      pWallY.y = 4.0F;
      pWallY.z = 0.5F + 0.15F * static_cast<float>(j);
      mapPts.push_back(pWallY);
    }
  }
  localMap.Build(mapPts);

  PointCloudXYZI body;
  PointCloudXYZI world;
  int idx = 0;
  for (int a = -2; a <= 2; ++a) {
    for (int b = -2; b <= 2; ++b) {
      // All points stamped in [10, 90] ms (t <= 0.090 s).
      const float tMs = 10.0F + 80.0F * (static_cast<float>(idx % 17) / 16.0F);
      ++idx;
      PointType q0;
      q0.x = 2.0F + 0.30F * static_cast<float>(a);
      q0.y = 0.30F * static_cast<float>(b);
      q0.z = -1.0F;
      q0.curvature = tMs;
      body.push_back(q0);

      PointType q1;
      q1.x = 4.0F;
      q1.y = 0.30F * static_cast<float>(a);
      q1.z = 0.5F + 0.30F * static_cast<float>(b);
      q1.curvature = tMs;
      body.push_back(q1);

      PointType q2;
      q2.x = 1.5F + 0.30F * static_cast<float>(a);
      q2.y = 4.0F;
      q2.z = 0.5F + 0.30F * static_cast<float>(b);
      q2.curvature = tMs;
      body.push_back(q2);
    }
  }
  const std::size_t count = body.size();
  world.resize(count);

  const Eigen::Vector3d gyroPsd = Eigen::Vector3d::Constant(2.85e-7);
  fast_lio::ScanDeskewSummary quietDeskew;
  quietDeskew.addStep(gyroPsd, Eigen::Vector3d::Zero(), 0.05, Eigen::Vector3d::Zero());
  quietDeskew.addStep(gyroPsd, Eigen::Vector3d::Zero(), 0.05, Eigen::Vector3d::Zero());
  ASSERT_NEAR(quietDeskew.oscillatoryVelCov().norm(), 0.0, 1e-18);

  // Active vertical footfall oscillatory velocity variance = 1.5e-2 m^2/s^2 over 0.10 s scan.
  const double fOscZ = std::sqrt(3.0 * 1.5e-2) / 0.05;
  fast_lio::ScanDeskewSummary shearDeskew;
  shearDeskew.addStep(gyroPsd, Eigen::Vector3d::Zero(), 0.05, Eigen::Vector3d(0.0, 0.0, fOscZ));
  shearDeskew.addStep(gyroPsd, Eigen::Vector3d::Zero(), 0.05, Eigen::Vector3d(0.0, 0.0, -fOscZ));
  ASSERT_NEAR(shearDeskew.oscillatoryVelCov()(2, 2), 1.5e-2, 1e-15);

  const esekfom::esekf<state_ikfom, 12, input_ikfom>::CalibrationHistory zeroCal =
    esekfom::esekf<state_ikfom, 12, input_ikfom>::CalibrationHistory::Zero();
  const auto evalScan = [&](const fast_lio::ScanDeskewSummary & summary, double tailStart) {
    lio_slam_core::LidarDeskewUpdate upd;
    upd.duration = 0.10;
    upd.tail_start = tailStart;
    upd.gyro_psd = 2.85e-7;
    upd.accel_psd = 2.30e-5;
    upd.auto_deskew_gamma = true;
    upd.live_calibration = &zeroCal;
    fast_lio::PriorCovariance priorCov = 1.0e-3 * fast_lio::PriorCovariance::Identity();
    state_ikfom state;
    state.grav = S2(V3D(0.0, 0.0, -fast_lio::G_m_s2));
    int pointCount = 0;
    int effectiveRows = 0;
    int iterations = 0;
    int dumpIter = 0;
    double meanRes = 0.0;
    std::ofstream dumpRows;
    std::ofstream dumpIters;
    measurement.beginScan();
    EXPECT_TRUE(measurement.prepareScan(count, pointCount));
    measurement.resizeNormals(count);
    measurement.resizeNeighbours(count);
    measurement.setDeskewUpdate(&upd);
    esekfom::dyn_share_datastruct<double> data;
    data.converge = true;
    data.valid = true;
    const fast_lio::MeasurementInputs inputs{priorCov, localMap, body, world, pointCount, 1.0, 0.0, false, summary};
    const fast_lio::MeasurementOutputs outputs{
      effectiveRows, iterations, meanRes, false, dumpIter, dumpRows, dumpIters};
    measurement.evaluate(state, data, inputs, outputs);
    measurement.setDeskewUpdate(nullptr);
    EXPECT_EQ(effectiveRows, static_cast<int>(count));
    return upd;
  };

  // 1. When tail_start = 0.100 s (score.tail_noise == 0, all points at t <= 0.090 s), deskew.tail_shared is exact zero!
  const auto quietAtEnd = evalScan(quietDeskew, 0.100);
  const auto shearAtEnd = evalScan(shearDeskew, 0.100);
  EXPECT_TRUE(quietAtEnd.tail_shared.topLeftCorner(6, 6).isZero(0.0));
  EXPECT_TRUE(shearAtEnd.tail_shared.topLeftCorner(6, 6).isZero(0.0));
  EXPECT_GT(shearAtEnd.shared.topLeftCorner(6, 6).norm(), 0.0);
  EXPECT_TRUE((shearAtEnd.shared.topLeftCorner(6, 6).array() == quietAtEnd.shared.topLeftCorner(6, 6).array()).all());

  // 2. When tail_start = 0.095 s (all points at t <= 0.090 s), deskew.shared == score.noise and
  // deskew.tail_shared == score.tail_noise bit-for-bit without shear leakage, while deskew.independent
  // carries pose * (sensor + shared_pose_error) * pose^T!
  const auto quiet095 = evalScan(quietDeskew, 0.095);
  const auto shear095 = evalScan(shearDeskew, 0.095);
  EXPECT_TRUE((shear095.shared.topLeftCorner(6, 6).array() == quiet095.shared.topLeftCorner(6, 6).array()).all());
  EXPECT_TRUE(
    (shear095.tail_shared.topLeftCorner(6, 6).array() == quiet095.tail_shared.topLeftCorner(6, 6).array()).all());

  ASSERT_NE(measurement.poseEquations(), nullptr);
  const Eigen::Matrix<double, 6, 6> pose = measurement.poseEquations()->G.leftCols<6>();
  state_ikfom refState;
  const Eigen::Matrix<double, 6, 6> sensor = fast_lio::lidarOriginAnglePoseCov(
    refState.rot.toRotationMatrix(), refState.offset_T_L_I, params.lidar_noise.alpha_bin_rad);
  Eigen::Matrix<double, 6, 6> sharedPoseError = Eigen::Matrix<double, 6, 6>::Zero();
  sharedPoseError.bottomRightCorner<3, 3>() =
    fast_lio::computeDeskewShearCov(shearDeskew.duration,
                                    measurement.telemetry().lidar_rot_obs_rp_min,
                                    static_cast<int>(count),
                                    Eigen::Vector3d::UnitZ(),
                                    1.5e-2,
                                    params.lidar_noise.sigma_r_m);
  const Eigen::Matrix<double, 6, 6> expectedShearScore = pose * sharedPoseError * pose.transpose();
  ASSERT_GT(expectedShearScore.norm(), 1.0e-3 * quiet095.independent.topLeftCorner(6, 6).norm());
  const Eigen::Matrix<double, 6, 6> expectedIndep = pose * (sensor + sharedPoseError) * pose.transpose();
  EXPECT_LT((shear095.independent.topLeftCorner(6, 6) - expectedIndep).cwiseAbs().maxCoeff(),
            1e-12 * expectedIndep.cwiseAbs().maxCoeff());

#if defined(FASTLIO_TEST_HAS_SANITIZER_ALLOC_HOOK) || defined(__GLIBC__)
  // 3. Verify steady-state zero heap allocations (`0U`) with `auto_deskew_gamma = true` + 13D Companion sync.
  namespace fe = lio_slam_core::fe_export_v2;
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;
  using Cov = Filter::cov;

  auto kf = std::make_unique<Filter>();
  double eps[23];
  std::fill(std::begin(eps), std::end(eps), 1e-3);

  fe::CompanionConfig cfg;
  cfg.mapInsertionMode = fe::MapInsertionPoseMode::kMainFilterPose;
  cfg.keyframeConfig = fe::B2CappedConfig::schemeBeta();
  cfg.clockDomain = "steady";
  cfg.clockEpoch = 1;
  cfg.thetaCols = Filter::kConsiderThetaCols;
  cfg.bodyFrameAttitudeError = true;
  cfg.liveSourcesWitnessed = true;
  fe::ThetaColumnGroup extGrp;
  extGrp.kind = fe::ThetaGroupKind::kPrimaryLidarImuExtrinsic;
  extGrp.headIndex = 1;
  extGrp.colOffset = 0;
  extGrp.colDim = 6;
  extGrp.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(extGrp.kind);
  extGrp.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(extGrp);
  fe::ThetaColumnGroup tauGrp;
  tauGrp.kind = fe::ThetaGroupKind::kHeadTimeOffset;
  tauGrp.headIndex = 1;
  tauGrp.colOffset = 6;
  tauGrp.colDim = 1;
  tauGrp.calibrationRef = fe::makeUnconfiguredLidarCalibrationRef(tauGrp.kind);
  tauGrp.relationship = fe::SourceRelationship::kKnown;
  cfg.thetaLayout.push_back(tauGrp);
  fe::ThetaColumnGroup wheelGrp;
  wheelGrp.kind = fe::ThetaGroupKind::kWheelRigidExtrinsic;
  wheelGrp.headIndex = 0;
  wheelGrp.colOffset = 7;
  wheelGrp.colDim = 6;
  wheelGrp.calibrationRef = fe::makeUnitWheelCalibrationRef();
  wheelGrp.relationship = fe::SourceRelationship::kProvenIndependent;
  cfg.thetaLayout.push_back(wheelGrp);

  fe::FixedMapSkfCompanion companion;
  kf->change_P(0.05 * Cov::Identity());
  kf->resetCalibration();
  fe::EndpointSummary ep{};
  ep.stamp = fe::ClockStamp{"steady", 1, 100000000LL};
  ep.construction = fe::EndpointConstruction::kCommittedFeScan;
  const fe::Row6xLiveMatrix fBase = fast_lio::exportPoseJacobian(Eigen::Quaterniond::Identity());
  const Eigen::MatrixXd fBaseCol = fBase;
  const Eigen::MatrixXd lBase = Eigen::MatrixXd::Zero(fe::kPoseTangentDim, 13);
  ASSERT_TRUE(companion.initialize(cfg,
                                   fast_lio::exportLiveBlock(kf->get_P()),
                                   fast_lio::exportLiveTheta(*kf->calibrationHistory()),
                                   ep,
                                   fBase,
                                   lBase));

  std::vector<std::uint16_t> slots;
  slots.reserve(8);
  for (int k = 0; k < 8; ++k) {
    fe::MapWriteWitness commit;
    commit.writeKey = {static_cast<std::uint64_t>(k + 1), 1, 2};
    commit.scanTimeSec = 0.1 * (k + 1);
    commit.positionOdom = Eigen::Vector3d(4.0 * k, 0.0, 0.0);
    commit.rotationOdom = Eigen::Quaterniond::Identity();
    commit.fWriteClone = fBase;
    commit.lWriteTheta = lBase;
    const fe::MapWriteResult res = companion.onMapWriteCommitted(commit);
    ASSERT_EQ(res.decision.action, fe::AnchorAction::kCreateNewAnchor);
    slots.push_back(res.decision.anchorSlot);
  }

  lio_slam_core::SaturatedLidarNormalEquations<6> eq = *measurement.poseEquations();
  eq.hit_slots.reserve(8);
  eq.slot_G.reserve(8);
  lio_slam_core::LidarDeskewUpdate deskew = shear095;
  deskew.process = 1.0e-5 * Cov::Identity();
  deskew.has_shared = true;
  deskew.auto_deskew_gamma = true;
  lio_slam_core::HitKeyframePrior prior;
  prior.deskew = &deskew;
  prior.gamma.reserve(8);
  prior.prepareAnchorBlocks(23, 6 * 8);
  prior.prepareAnchorSensitivity(6 * 8, 13);
  prior.prepareAnchorXi(6 * 8);
  prior.thetaCov = kf->thetaCovariance();
  prior.liveTheta.setZero(23, 13);
  prior.poseTheta.setZero(6, 13);
  fast_lio::CompanionFeed feed;
  feed.prepareWitnessGain(8);
  feed.prepareWitnessTheta(13);
  feed.lidarUpdate.hitSlots.reserve(8);

  struct EvalCtx
  {
    lio_slam_core::SaturatedLidarNormalEquations<6> * eq;
    lio_slam_core::HitKeyframePrior * prior;
  } evalCtx{&eq, &prior};

  kf->init_dyn_share_context(
    nullptr,
    nullptr,
    nullptr,
    [](void * ctx, state_ikfom &, esekfom::dyn_share_datastruct<double> & data) {
      auto * c = static_cast<EvalCtx *>(ctx);
      data.valid = true;
      data.pose_equations = c->eq;
      data.keyframes = c->prior;
    },
    &evalCtx,
    2,
    eps);

  const Cov phi = Cov::Identity();
  const Cov qStep = 1.0e-5 * Cov::Identity();
  fe::LiveStateMatrix liveA(fe::kLiveUpdateDim, fe::kLiveUpdateDim);
  fe::LiveStateMatrix liveQ(fe::kLiveUpdateDim, fe::kLiveUpdateDim);
  fe::LiveThetaMatrix liveB(fe::kLiveUpdateDim, 13);
  fe::LiveXiMatrix liveXi(fe::kLiveUpdateDim, fe::kGaitBiasDim);
  const fe::LiveThetaMatrix zeroCTheta = fe::LiveThetaMatrix::Zero(fe::kLiveUpdateDim, 13);

  auto stepOnce = [&](int frameIdx, int hits) {
    kf->restartLinearSteps();
    kf->predict_exact_step(kf->get_x(), phi, qStep, 0.1);
    liveA = fast_lio::exportLiveBlock(phi);
    liveA(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
    liveQ = fast_lio::exportLiveBlock(qStep);
    liveB.setZero();
    ASSERT_TRUE(companion.onLiveJosephStep(liveA, liveQ, liveB, nullptr, Filter::gaitBiasDecay(0.1)));

    const auto & st = companion.storage();
    eq.hit_slots.clear();
    eq.slot_G.clear();
    prior.gamma.clear();
    prior.prepareAnchorBlocks(23, 6 * hits);
    prior.prepareAnchorSensitivity(6 * hits, 13);
    prior.prepareAnchorXi(6 * hits);
    for (int r = 0; r < hits; ++r) {
      const std::uint16_t slot = slots[static_cast<std::size_t>(r)];
      eq.hit_slots.push_back(slot);
      fe::Matrix6d gSlot = fe::Matrix6d::Zero();
      gSlot.diagonal().setConstant(5.0);
      eq.slot_G.push_back(gSlot);
      prior.gamma.push_back(fe::Matrix6d::Identity());
      const Eigen::Index sOff = fe::SkfPackedUpperStorage::poseOffset(slot);
      const auto liveBlk = st.pLb().block<fe::kLiveUpdateDim, fe::kPoseTangentDim>(0, sOff);
      for (std::size_t row = 0; row < fast_lio::kExportLiveFromFilter.size(); ++row) {
        prior.liveAnchor.block<1, 6>(fast_lio::kExportLiveFromFilter[row], 6 * r) =
          liveBlk.row(static_cast<Eigen::Index>(row));
      }
      for (int c = r; c < hits; ++c) {
        prior.anchor.block<6, 6>(6 * r, 6 * c) = st.getBbBlock(slot, slots[static_cast<std::size_t>(c)]);
      }
      prior.anchorTheta.middleRows<6>(6 * r) = st.jB().middleRows<6>(sOff);
      prior.anchorXi.middleRows<6>(6 * r) = st.mB().middleRows<6>(sOff);
    }
    prior.liveTheta = *kf->calibrationHistory();
    deskew.closed = false;
    deskew.auto_deskew_gamma = true;
    double solveTime = 0.0;
    kf->update_iterated_dyn_share_modified(1e-3, solveTime);
    ASSERT_TRUE(deskew.closed);

    Cov preA, preQ, postA, postQ;
    Filter::CalibrationHistory preB, postB;
    Filter::XiCross preXi, postXi;
    const auto rec = kf->takeLinearSteps(preA, preQ, preB, postA, postQ, postB, &preXi, &postXi);
    ASSERT_TRUE(rec.exact && rec.lidar_closed);

    const auto & lu = kf->clusteredPoseUpdate();
    feed.lidarUpdate.aTop18 = fast_lio::exportLiveBlock(lu.aTop18);
    feed.lidarUpdate.aTop18(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
    feed.lidarUpdate.hitSlots.assign(eq.hit_slots.begin(), eq.hit_slots.end());
    feed.prepareWitnessGain(hits);
    for (std::size_t row = 0; row < fast_lio::kExportLiveFromFilter.size(); ++row) {
      feed.lidarUpdate.wTop18.row(static_cast<Eigen::Index>(row)) =
        lu.wTop18.row(fast_lio::kExportLiveFromFilter[row]).leftCols(6 * hits);
    }
    feed.lidarUpdate.cThetaTop18 = zeroCTheta;
    feed.lidarUpdate.qKTop18 = fast_lio::exportLiveBlock(lu.qKTop18);
    ASSERT_TRUE(companion.onLidarClusterUpdate(feed.lidarUpdate));

    if (rec.stepped) {
      liveA = fast_lio::exportLiveBlock(postA);
      liveA(fast_lio::kExportUnusedLiveState, fast_lio::kExportUnusedLiveState) = 1.0;
      liveQ = fast_lio::exportLiveBlock(postQ);
      liveB = fast_lio::exportLiveTheta(postB);
      liveXi = fast_lio::exportLiveXi(postXi);
      ASSERT_TRUE(companion.onLiveJosephStep(liveA, liveQ, liveB, &liveXi, rec.post_xi_decay));
    }
    ep.stamp.ns = 100000000LL + 100000000LL * static_cast<std::int64_t>(frameIdx + 1);
    ASSERT_TRUE(companion.onScanCommitted(ep, fBaseCol, lBase));
  };

  for (int w = 0; w < static_cast<int>(fe::kCheckpointRingCapacity); ++w) {
    stepOnce(w, 8);
  }
  stepOnce(static_cast<int>(fe::kCheckpointRingCapacity), 4);

  std::size_t allocations = 0;
  const int baseFrame = static_cast<int>(fe::kCheckpointRingCapacity) + 1;
  {
    ScopedAnchorAllocCounter counter;
    for (int i = 0; i < 20; ++i) {
      stepOnce(baseFrame + i, (i % 2 == 0) ? 8 : 4);
    }
    allocations = counter.close();
  }

  EXPECT_EQ(allocations, 0U);
  EXPECT_GT(deskew.deskew_gamma, 0.0);
  EXPECT_LT(deskew.deskew_gamma, 1.0);
  EXPECT_LT((companion.storage().pLl() - fast_lio::exportLiveBlock(kf->get_P())).cwiseAbs().maxCoeff(), 1e-14);
#endif
}

namespace
{
namespace fe = lio_slam_core::fe_export_v2;

PointType scanPoint(float x, float y, float z)
{
  PointType point{};
  point.x = x;
  point.y = y;
  point.z = z;
  return point;
}

// A flat patch 1 m below the sensor over x in [from, to] m and |y| <= 0.3 m, on a 0.1 m grid.
PointVector flatPatch(int from_dm, int to_dm)
{
  PointVector patch;
  for (int i = from_dm; i <= to_dm; ++i) {
    for (int j = -3; j <= 3; ++j)
      patch.push_back(scanPoint(0.1F * static_cast<float>(i), 0.1F * static_cast<float>(j), -1.0F));
  }
  return patch;
}

// The rows of one evaluation: whether it was valid, and the scan points of its rows in row order.
struct EvaluatedRows
{
  bool valid = false;
  std::vector<std::uint32_t> rows;
};

bool hasRow(const EvaluatedRows & evaluated, std::uint32_t point)
{
  return std::find(evaluated.rows.begin(), evaluated.rows.end(), point) != evaluated.rows.end();
}

// Each point's keyframe is read once per neighbour search (RowAttachment::keyframe_under), and an evaluation with a
// companion borrowed drops the selected points that no keyframe of it holds. Whatever is kept between evaluations, an
// evaluation's rows must be the ones rowKeyframe gives on the neighbours as they stand. A measurement that borrows
// runs beside a twin that borrows nothing, on the same map, scan and states: the twin's rows are the selection before
// the drop, and rowKeyframe called directly on the neighbours says which of them the borrowing one keeps and which
// keyframes they hit.
//
// The map holds two flat patches 1 m below the sensor, each written by its own scan: A (scan 1) over x in [0, 2.6] m
// and B (scan 2) over x in [3.6, 4.4] m. Twelve scan points lie 5 mm above A; moved 1.6 m ahead, the near six stay
// over A and the far six are carried over B. Two more lie 0.3 m above A and B, too far from the planes to be selected
// until the sensor is lowered by as much. holdsA has a keyframe for A's write alone, holdsAB one for each write.
struct KeyframeReads
{
  static constexpr std::uint32_t kFar = 6;  // the first of the far six
  static constexpr std::uint32_t kRaisedOverA = 12;
  static constexpr std::uint32_t kRaisedOverB = 13;
  using Filter = esekfom::esekf<state_ikfom, 12, input_ikfom>;

  explicit KeyframeReads(bool identified)
  {
    map.set_downsample_param(0.05F);
    status = fast_lio::enableMapPointIdentity(map, identified);
    PointVector a = flatPatch(0, 26);
    PointVector b = flatPatch(36, 44);
    fast_lio::buildScanMap(map, a, 1);
    fast_lio::addScanSeed(map, b, 2);
    generation = *fast_lio::mapGeneration(map);
    for (const float x : {0.25F, 0.45F, 2.05F, 2.25F}) {
      for (const float y : {-0.15F, 0.05F, 0.25F})
        body.push_back(scanPoint(x, y, -0.995F));
    }
    body.push_back(scanPoint(1.05F, 0.15F, -0.7F));
    body.push_back(scanPoint(4.05F, -0.15F, -0.7F));
    world.resize(body.size());
    still.grav = S2(V3D(0.0, 0.0, -fast_lio::G_m_s2));
    ahead = still;
    ahead.pos.x() = 1.6;
    lowered = still;
    lowered.pos.z() = -0.3;
    initialize(holdsA);
    slotA = hold(holdsA, 1, Eigen::Vector3d::Zero());
    initialize(holdsAB);
    slotsAB = {hold(holdsAB, 1, Eigen::Vector3d::Zero()), hold(holdsAB, 2, Eigen::Vector3d(4.0, 0.0, 0.0))};
  }

  // Both companions took their keyframes, each write its own.
  bool ready() const { return initialized && slotsAB[0] != slotsAB[1]; }

  void lend(const fe::FixedMapSkfCompanion * companion)
  {
    lent = companion;
    borrowing.lendKeyframes(companion, fe::LiveStateMatrix::Identity(fe::kLiveUpdateDim, fe::kLiveUpdateDim));
  }

  void beginScan()
  {
    for (fast_lio::FrontendMeasurement * measurement : {&borrowing, &twin}) {
      measurement->beginScan();
      EXPECT_TRUE(measurement->prepareScan(body.size(), count));
      measurement->resizeNormals(body.size());
      measurement->resizeNeighbours(body.size());
    }
  }

  // Both measurements evaluate at `at`, searching or on the last search's neighbours. The borrowing one keeps the
  // twin's rows rowKeyframe leaves anchored, and its update hits their keyframes. Returns {borrowing, twin}.
  std::pair<EvaluatedRows, EvaluatedRows> step(const state_ikfom & at, bool search)
  {
    const EvaluatedRows borrowed = evaluate(borrowing, at, search);
    const EvaluatedRows selected = evaluate(twin, at, search);
    direct.identity_status = borrowing.identityStatus();
    direct.Nearest_Identities = borrowing.nearestIdentities();
    EvaluatedRows kept;
    std::vector<std::uint16_t> slots;
    for (const std::uint32_t point : selected.rows) {
      bool unanchored = false;
      const std::uint16_t slot = fast_lio::rowKeyframe(direct, point, lent, unanchored);
      if (unanchored)
        continue;
      kept.rows.push_back(point);
      if (slot != lio_slam_core::kNoAnchorSlot)
        slots.push_back(slot);
    }
    std::sort(slots.begin(), slots.end());
    slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
    EXPECT_EQ(borrowed.rows, kept.rows);
    EXPECT_EQ(borrowed.valid, !kept.rows.empty());
    if (borrowed.valid) {
      const auto * equations = borrowing.poseEquations();
      if (equations != nullptr)
        EXPECT_EQ(equations->hit_slots, slots);
      else
        ADD_FAILURE() << "a valid evaluation left no pose equations";
    }
    return {borrowed, selected};
  }

  fast_lio::FrontendParams params{};
  fast_lio::FrontendMeasurement borrowing{params};
  fast_lio::FrontendMeasurement twin{params};
  fast_lio::MeasurementScratch direct;
  ::MapBackend map;
  fast_lio::MapIdentityStatus status = fast_lio::MapIdentityStatus::kDisabled;
  std::uint32_t generation = 0;
  PointCloudXYZI body, world;
  int count = 0;
  state_ikfom still, ahead, lowered;
  fe::FixedMapSkfCompanion holdsA, holdsAB;
  std::uint16_t slotA = 0;
  std::array<std::uint16_t, 2> slotsAB{};
  const fe::FixedMapSkfCompanion * lent = nullptr;

private:
  void initialize(fe::FixedMapSkfCompanion & companion)
  {
    fe::EndpointSummary endpoint{};
    endpoint.stamp = fe::ClockStamp{"steady", 1, 100000000LL};
    endpoint.pOdomBase = Eigen::Vector3d::Zero();
    endpoint.qOdomBase = Eigen::Quaterniond::Identity();
    endpoint.construction = fe::EndpointConstruction::kCommittedFeScan;
    const bool done = companion.initialize(considerCompanionConfig(),
                                           0.05 * fe::LiveStateMatrix::Identity(fe::kLiveUpdateDim, fe::kLiveUpdateDim),
                                           fe::LiveThetaMatrix::Zero(fe::kLiveUpdateDim, Filter::kConsiderThetaCols),
                                           endpoint,
                                           poseJacobian,
                                           Eigen::MatrixXd::Zero(fe::kPoseTangentDim, Filter::kConsiderThetaCols));
    initialized = initialized && done;
  }

  // A keyframe for the seed write of `scan`, written at `position`: its slot.
  std::uint16_t hold(fe::FixedMapSkfCompanion & companion, std::uint64_t scan, const Eigen::Vector3d & position)
  {
    fe::MapWriteWitness commit;
    commit.writeKey = {scan, generation, static_cast<std::uint8_t>(fast_lio::MapPointOrigin::kScanSeed)};
    commit.scanTimeSec = 0.1 * static_cast<double>(scan);
    commit.positionOdom = position;
    commit.rotationOdom = Eigen::Quaterniond::Identity();
    commit.fWriteClone = poseJacobian;
    commit.lWriteTheta = Eigen::MatrixXd::Zero(fe::kPoseTangentDim, Filter::kConsiderThetaCols);
    const fe::MapWriteResult result = companion.onMapWriteCommitted(commit);
    initialized = initialized && result.decision.action == fe::AnchorAction::kCreateNewAnchor;
    return result.decision.anchorSlot;
  }

  EvaluatedRows evaluate(fast_lio::FrontendMeasurement & measurement, const state_ikfom & at, bool search)
  {
    state_ikfom state = at;
    int effective = 0;
    int iterations = 0;
    int dumpIteration = 0;
    double meanResidual = 0.0;
    esekfom::dyn_share_datastruct<double> data;
    data.valid = true;
    data.converge = search;
    measurement.evaluate(state,
                         data,
                         {prior, map, body, world, count, 0.0, 0.0, false, deskew},
                         {effective, iterations, meanResidual, false, dumpIteration, dump, dump});
    EvaluatedRows out;
    out.valid = data.valid;
    const PointCloudXYZI & rows = measurement.effectCloud();
    EXPECT_EQ(rows.size(), static_cast<std::size_t>(std::max(effective, 0)));
    for (const PointType & row : rows.points) {
      std::uint32_t point = 0;
      while (point < body.size() && !(body[point].x == row.x && body[point].y == row.y && body[point].z == row.z))
        ++point;
      out.rows.push_back(point);
    }
    return out;
  }

  const fe::Row6xLiveMatrix poseJacobian = fast_lio::exportPoseJacobian(Eigen::Quaterniond::Identity());
  const fast_lio::PriorCovariance prior = 1e-3 * fast_lio::PriorCovariance::Identity();
  const fast_lio::ScanDeskewSummary deskew{};
  std::ofstream dump;
  bool initialized = true;
};
}  // namespace

// (i) A row read at a search stands on the evaluations without one, and a search that carries its point over a write
// the companion does not hold drops it.
TEST(FrontendMeasurementKeyframeReads, ARowIsKeptUntilASearchMovesItsNeighboursOffTheHeldWrite)
{
  KeyframeReads reads(true);
  ASSERT_EQ(reads.status, fast_lio::MapIdentityStatus::kOk);
  ASSERT_TRUE(reads.ready());
  reads.lend(&reads.holdsA);
  reads.beginScan();
  const auto searched = reads.step(reads.still, true);
  state_ikfom nudged = reads.still;
  nudged.pos.z() = 0.002;
  const auto iterated = reads.step(nudged, false);
  const auto moved = reads.step(reads.ahead, true);
  EXPECT_EQ(searched.first.rows.size(), 12U);
  EXPECT_TRUE(hasRow(searched.first, KeyframeReads::kFar));
  EXPECT_EQ(iterated.first.rows, searched.first.rows);
  EXPECT_TRUE(hasRow(moved.second, KeyframeReads::kFar));
  EXPECT_FALSE(hasRow(moved.first, KeyframeReads::kFar));
  EXPECT_EQ(moved.first.rows.size(), 6U);
}

// (ii) A point the search did not select, selected on a later evaluation without one, is read then, on the search's
// neighbours, and a search at that pose finds the same.
TEST(FrontendMeasurementKeyframeReads, APointFirstSelectedWithoutASearchGetsTheSearchsVerdict)
{
  KeyframeReads reads(true);
  ASSERT_EQ(reads.status, fast_lio::MapIdentityStatus::kOk);
  ASSERT_TRUE(reads.ready());
  reads.lend(&reads.holdsA);
  reads.beginScan();
  const auto searched = reads.step(reads.still, true);
  EXPECT_FALSE(hasRow(searched.second, KeyframeReads::kRaisedOverA));
  EXPECT_FALSE(hasRow(searched.second, KeyframeReads::kRaisedOverB));
  const auto lowered = reads.step(reads.lowered, false);
  EXPECT_EQ(lowered.second.rows,
            (std::vector<std::uint32_t>{KeyframeReads::kRaisedOverA, KeyframeReads::kRaisedOverB}));
  EXPECT_EQ(lowered.first.rows, std::vector<std::uint32_t>{KeyframeReads::kRaisedOverA});
  ASSERT_NE(reads.borrowing.poseEquations(), nullptr);
  EXPECT_EQ(reads.borrowing.poseEquations()->hit_slots, std::vector<std::uint16_t>{reads.slotA});
  const auto fresh = reads.step(reads.lowered, true);
  EXPECT_EQ(fresh.first.rows, lowered.first.rows);
}

// (iii) A new loan and a new scan each read the keyframes of the companion lent, whether or not the evaluation
// searches.
TEST(FrontendMeasurementKeyframeReads, TheVerdictFollowsANewLoanAndANewScan)
{
  KeyframeReads reads(true);
  ASSERT_EQ(reads.status, fast_lio::MapIdentityStatus::kOk);
  ASSERT_TRUE(reads.ready());
  reads.lend(&reads.holdsA);
  reads.beginScan();
  const auto withA = reads.step(reads.ahead, true);
  EXPECT_EQ(withA.first.rows.size(), 6U);
  reads.lend(&reads.holdsAB);
  const auto withAB = reads.step(reads.ahead, false);
  EXPECT_EQ(withAB.first.rows, withAB.second.rows);
  EXPECT_EQ(withAB.first.rows.size(), 12U);
  ASSERT_NE(reads.borrowing.poseEquations(), nullptr);
  std::vector<std::uint16_t> both(reads.slotsAB.begin(), reads.slotsAB.end());
  std::sort(both.begin(), both.end());
  EXPECT_EQ(reads.borrowing.poseEquations()->hit_slots, both);
  reads.lend(&reads.holdsA);
  reads.beginScan();
  const auto nextScan = reads.step(reads.ahead, true);
  EXPECT_EQ(nextScan.first.rows, withA.first.rows);
}

// (iv) Without map point identities no row has a keyframe: a borrowing measurement keeps none, on every evaluation,
// and one that borrows nothing keeps its rows as unanchored.
TEST(FrontendMeasurementKeyframeReads, WithoutIdentitiesEveryRowIsUnanchoredOnEveryEvaluation)
{
  KeyframeReads reads(false);
  ASSERT_EQ(reads.status, fast_lio::MapIdentityStatus::kDisabled);
  ASSERT_TRUE(reads.ready());
  reads.lend(&reads.holdsA);
  reads.beginScan();
  for (const bool search : {true, false, true}) {
    SCOPED_TRACE(search);
    const auto evaluated = reads.step(reads.still, search);
    EXPECT_EQ(evaluated.second.rows.size(), 12U);
    EXPECT_TRUE(evaluated.first.rows.empty());
    EXPECT_TRUE(reads.twin.unanchoredRows());
  }
}

namespace fastlio::lidar_joint
{
namespace
{
namespace js = joint_source;

// Frozen before execution: seeded dense fixtures have <=200 rows, well-scaled
// SPD remainders/prior. 2^22 eps covers their independent dense factorizations
// and sufficient-statistic eigendecomposition, without data-dependent fitting.
constexpr double kOracleTolerance = 4194304.0 * std::numeric_limits<double>::epsilon();
constexpr double kHalf = 0.5, kQuarter = 0.25;
constexpr Eigen::Index kVelocityIndex = 12, kGyroIndex = 15, kAccelIndex = 18, kGravityIndex = 21;

std::string numericValues(const Eigen::MatrixXd & value)
{
  std::ostringstream text;
  text << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (Eigen::Index i = 0; i < value.size(); ++i)
    text << (i == 0 ? "" : ",") << value.data()[i];
  return text.str();
}

void recordNumeric(const Eigen::MatrixXd & actual,
                   const Eigen::MatrixXd & expected,
                   double tolerance,
                   const std::string & metric)
{
  const auto * result = ::testing::UnitTest::GetInstance()->current_test_info()->result();
  const std::string key = "sample_" + std::to_string(result->test_property_count());
  ::testing::Test::RecordProperty(key + "_actual", numericValues(actual));
  ::testing::Test::RecordProperty(key + "_expected", numericValues(expected));
  ::testing::Test::RecordProperty(key + "_tolerance", numericValues(Eigen::MatrixXd::Constant(1, 1, tolerance)));
  ::testing::Test::RecordProperty(key + "_metric", metric);
}

::testing::AssertionResult recordedNear(const char * actualText,
                                        const char * expectedText,
                                        const char * toleranceText,
                                        double actual,
                                        double expected,
                                        double tolerance)
{
  recordNumeric(Eigen::MatrixXd::Constant(1, 1, actual), Eigen::MatrixXd::Constant(1, 1, expected), tolerance, "abs");
  return ::testing::internal::DoubleNearPredFormat(
    actualText, expectedText, toleranceText, actual, expected, tolerance);
}

void expectMatrix(const Eigen::MatrixXd & actual, const Eigen::MatrixXd & expected)
{
  ASSERT_EQ(actual.rows(), expected.rows());
  ASSERT_EQ(actual.cols(), expected.cols());
  ASSERT_TRUE(actual.allFinite());
  recordNumeric(actual, expected, kOracleTolerance * std::max(1.0, expected.norm()), "norm");
  EXPECT_LE((actual - expected).norm(), kOracleTolerance * std::max(1.0, expected.norm()));
}

Eigen::MatrixXd dense(std::mt19937 & generator, Eigen::Index rows, Eigen::Index columns)
{
  std::uniform_real_distribution<double> distribution(-kHalf, kHalf);
  Eigen::MatrixXd result(rows, columns);
  for (Eigen::Index column = 0; column < columns; ++column)
    for (Eigen::Index row = 0; row < rows; ++row)
      result(row, column) = distribution(generator);
  return result;
}

Eigen::MatrixXd mirror(const Eigen::MatrixXd & matrix)
{
  return matrix.selfadjointView<Eigen::Lower>();
}

js::JointMoments moments(Eigen::Index active)
{
  js::JointMoments result;
  result.active = {{}, {}, "synthetic", "Euclidean", "single-frame"};
  for (Eigen::Index axis = 0; axis < active; ++axis) {
    result.active.components.push_back("x/" + std::to_string(axis));
    result.active.units.push_back("m");
  }
  result.knowledge = js::MomentKnowledge::kKnown;
  result.evidence = "independent analytic oracle prior";
  result.mean = Eigen::VectorXd::Zero(active);
  result.covariance = Eigen::MatrixXd::Identity(active, active);
  return result;
}

js::LinearFactor factor(const js::JointMoments & prior, const CompressedFrame & compressed)
{
  js::LinearFactor result;
  result.domain = js::ModelDomain::kLinearFixedModel;
  result.identity = {"test-frame", "compressed fixed model", {"test-raw"}, {}, "test-eps", "independent unit noise"};
  result.model = "analytic-test";
  result.linearization = "fixed-test";
  result.active = prior.active;
  result.rowUnits = std::vector<std::string>(static_cast<std::size_t>(compressed.h.rows()), "dimensionless");
  result.remainderKnowledge = js::MomentKnowledge::kKnown;
  result.independentRemainder = true;
  result.h = compressed.h;
  result.a.resize(compressed.h.rows(), 0);
  result.observation = compressed.observation;
  result.remainderMean = Eigen::VectorXd::Zero(compressed.h.rows());
  result.remainderVariance = Eigen::VectorXd::Ones(compressed.h.rows());
  return result;
}

void checkK2(const js::JointMoments & prior,
             const CompressedFrame & compressed,
             const Eigen::MatrixXd & expectedOptimal,
             const Eigen::MatrixXd & expectedGain,
             const Eigen::VectorXd & expectedMean,
             const Eigen::VectorXd & expectedGainMean)
{
  js::JointSourceFilter filter;
  ASSERT_EQ(filter.initialize(prior), js::Status::kOk);
  const auto measurement = factor(prior, compressed);
  const auto proposal = filter.propose({measurement});
  ASSERT_EQ(proposal.status(), js::Status::kOk);
  ASSERT_NE(proposal.posterior(), nullptr);
  expectMatrix(proposal.posterior()->covariance, expectedOptimal);
  expectMatrix(proposal.posterior()->mean, expectedMean);
  const auto applied = filter.appliedGain({measurement}, compressed.gain);
  ASSERT_EQ(applied.status, js::Status::kOk);
  expectMatrix(applied.covariance, expectedGain);
  expectMatrix(applied.mean, expectedGainMean);
  EXPECT_TRUE((filter.moments()->covariance.array() == prior.covariance.array()).all());
  EXPECT_TRUE(filter.ledger()->entries().empty());
}

Row crossRow()
{
  Row row;
  row.support = {{{-1.0F, 0.0F, 1.0F, 0.0F},
                  {1.0F, 0.0F, 1.0F, 0.0F},
                  {0.0F, -1.0F, 1.0F, 0.0F},
                  {0.0F, 1.0F, 1.0F, 0.0F},
                  {0.0F, 0.0F, 1.0F, 0.0F}}};
  row.plane = Plane{Eigen::Vector3d::UnitZ(),
                    -1.0,
                    Eigen::Vector3d(0.0, 2.0, 2.0),
                    Eigen::Vector3d::UnitX(),
                    Eigen::Vector3d::UnitY(),
                    kSupportCount};
  row.point = Eigen::Vector3d(0.0, 0.0, 1.0);
  return row;
}

Eigen::Vector4d fitted(const std::array<SupportPoint, kSupportCount> & support,
                       fast_lio::PlaneFitEigen * eigen = nullptr)
{
  Eigen::Vector4d result = Eigen::Vector4d::Zero();
  EXPECT_TRUE(fast_lio::fitPlane<5>(support, 1.0, result, eigen));
  return result;
}

Eigen::Matrix<double, 1, kProductionColumns> productionRow(const Row & row, const State & state, bool extrinsics)
{
  const Eigen::Matrix3d r = state.rotation.toRotationMatrix(), e = state.extrinsicRotation.toRotationMatrix();
  const Eigen::Vector3d n = r.transpose() * row.plane->normal;
  Eigen::Matrix<double, 1, kProductionColumns> result = Eigen::Matrix<double, 1, kProductionColumns>::Zero();
  result.head<3>() = row.plane->normal.transpose();
  result.segment<3>(3) = (e * row.point + state.extrinsicTranslation).cross(n).transpose();
  if (extrinsics) {
    result.segment<3>(6) = row.point.cross(e.transpose() * n).transpose();
    result.tail<3>() = n.transpose();
  }
  return result;
}

void closeFixture(FrameSnapshot & snapshot)
{
  const auto count = static_cast<Eigen::Index>(snapshot.rows.size());
  snapshot.preFloorH.resize(count, kProductionColumns);
  for (Eigen::Index i = 0; i < count; ++i) {
    const auto & row = snapshot.rows[static_cast<std::size_t>(i)];
    snapshot.preFloorH.row(i) = row.weight * productionRow(row, *snapshot.linearization, snapshot.extrinsicEstimated);
    if (snapshot.holdActive)
      snapshot.preFloorH.block<1, 2>(i, 3).setZero();
  }
  snapshot.productionH = snapshot.preFloorH;
  snapshot.preFloorObservation = snapshot.productionObservation = Eigen::VectorXd::Zero(count);
  Eigen::MatrixXd h = Eigen::MatrixXd::Zero(count, kStateDof);
  h.leftCols(kProductionColumns) = snapshot.productionH;
  const Matrix23 prior = *snapshot.priorCovariance;
  const Matrix23 information = h.transpose() * h + kProductionVariance * prior.inverse();
  Eigen::MatrixXd gain = information.ldlt().solve(h.transpose());
  if (snapshot.considerKeep) {
    Matrix23 keep = Matrix23::Identity();
    keep.block<3, 3>(3, 3) = *snapshot.considerKeep;
    gain = (keep * gain).eval();
    const Matrix23 error = Matrix23::Identity() - gain * h;
    snapshot.posteriorCovariance =
      mirror(error * prior * error.transpose() + kProductionVariance * gain * gain.transpose());
  } else {
    snapshot.posteriorCovariance = prior - gain * h * prior;
  }
  snapshot.posterior = snapshot.linearization;
  snapshot.diagnostics = {true, true, 2, snapshot.rows.size(), Vector23::Zero()};
}

FrameSnapshot frame(std::size_t count = 36, std::size_t reuse = 1)
{
  constexpr int kScanEndNs = 1000000000;
  constexpr double kFrameDuration = 0.1, kPointTimeStep = 0.001;
  constexpr double kQueryOffset = 0.1, kQueryStride = 0.01, kQueryLateral = 0.2;
  FrameSnapshot result;
  result.identity = FrameIdentity{1, kScanEndNs, 2, "odom"};
  result.prior = result.linearization = result.posterior = State{};
  result.priorCovariance = Matrix23::Identity() * kHalf;
  result.scanDuration = kFrameDuration;
  result.angularVelocity = Eigen::Vector3d::Zero();
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t group = i / reuse;
    const double angle = static_cast<double>(group % 19) * 0.1;
    const Eigen::Vector3d normal = Eigen::Vector3d(std::cos(angle), std::sin(angle), kHalf).normalized();
    const Eigen::Vector3d u = normal.unitOrthogonal(), v = normal.cross(u);
    const Eigen::Vector3d center(
      1.0 + static_cast<double>(group % 11) * 0.1, kQuarter + static_cast<double>(group % 7) * 0.1, 2.0);
    Row row;
    row.queryOrdinal = i;
    row.relativeTime = -static_cast<double>(i % 100) * kPointTimeStep;
    row.point = center + u * (kQueryOffset + static_cast<double>(i % reuse) * kQueryStride) + v * kQueryLateral;
    row.beamDirection = row.point.normalized();  // Static query fixture, no deskew translation.
    const std::array<Eigen::Vector2d, kSupportCount> grid{Eigen::Vector2d(-1.0, 0.0),
                                                          Eigen::Vector2d(1.0, 0.0),
                                                          Eigen::Vector2d(0.0, -1.0),
                                                          Eigen::Vector2d(0.0, 1.0),
                                                          Eigen::Vector2d::Zero()};
    for (std::size_t a = 0; a < kSupportCount; ++a) {
      const double scatter = a + 1 == kSupportCount ? 0.016 : -0.004;
      const Eigen::Vector3d point = center + u * grid[a][0] + v * grid[a][1] + normal * scatter;
      row.support[a] = {static_cast<float>(point.x()),
                        static_cast<float>(point.y()),
                        static_cast<float>(point.z()),
                        static_cast<float>(group)};
    }
    fast_lio::PlaneFitEigen spectrum;
    const Eigen::Vector4d fit = fitted(row.support, &spectrum);
    row.plane = Plane{fit.head<3>(),
                      fit[3],
                      Eigen::Vector3d(spectrum.lambda0, spectrum.lambda1, spectrum.lambda2),
                      spectrum.e1,
                      spectrum.e2,
                      kSupportCount};
    result.rows.push_back(row);
  }
  closeFixture(result);
  return result;
}

FrameSnapshot connectedFrame(std::size_t count, double reuse)
{
  constexpr double kSpacing = 0.3, kSurfaceX = 0.0005, kSurfaceY = 0.0015;
  constexpr double kOrigin = 5.0, kNormalOffset = 0.02, kRepeatOffset = 0.01;
  constexpr double kHalfGridArea = 2.0;
  auto result = frame(1);
  result.rows.clear();
  result.rows.reserve(count);
  const auto centers = static_cast<std::size_t>(std::ceil(static_cast<double>(count) / reuse));
  const auto halfWidth = static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(centers) / kHalfGridArea)));
  const Eigen::Vector3d normal = Eigen::Vector3d(1.0, 2.0, 3.0).normalized();
  const Eigen::Vector3d u = normal.unitOrthogonal(), v = normal.cross(u);
  const auto point = [&](int x, int y) {
    const double height = kSurfaceX * static_cast<double>(x * x) + kSurfaceY * static_cast<double>(y * y);
    return (u * (kSpacing * static_cast<double>(x)) + v * (kSpacing * static_cast<double>(y)) +
            normal * (kOrigin + height))
      .eval();
  };
  const std::array<std::array<int, 2>, kSupportCount> offsets{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {0, 0}}};
  for (std::size_t i = 0; i < count; ++i) {
    const auto center = static_cast<std::size_t>(static_cast<double>(i) / reuse);
    const std::size_t line = center / halfWidth, column = center % halfWidth;
    // Checkerboard centers, visited in a serpentine order. Adjacent rows have
    // at least one identical support point; vertical neighbors also share,
    // creating a connected two-dimensional graph rather than disjoint cliques.
    const int x = 1 + static_cast<int>(line % 2 == 0 ? 2 * column : 2 * (halfWidth - 1 - column) + 1);
    const int y = 1 + static_cast<int>(line);
    Row row;
    row.queryOrdinal = i;
    row.relativeTime = 0.0;
    row.point = point(x, y) + normal * kNormalOffset + u * (kRepeatOffset * std::fmod(static_cast<double>(i), reuse));
    row.beamDirection = row.point.normalized();
    for (std::size_t a = 0; a < kSupportCount; ++a) {
      const Eigen::Vector3d value = point(x + offsets[a][0], y + offsets[a][1]);
      row.support[a] = {
        static_cast<float>(value.x()), static_cast<float>(value.y()), static_cast<float>(value.z()), 0.0F};
    }
    fast_lio::PlaneFitEigen spectrum;
    const Eigen::Vector4d fit = fitted(row.support, &spectrum);
    row.plane = Plane{fit.head<3>(),
                      fit[3],
                      Eigen::Vector3d(spectrum.lambda0, spectrum.lambda1, spectrum.lambda2),
                      spectrum.e1,
                      spectrum.e2,
                      kSupportCount};
    result.rows.push_back(row);
  }
  closeFixture(result);
  return result;
}

TEST(FrontendLidarJointAdapter, ReviewResourceFixtureHasConnectedSupportGraph)
{
  constexpr std::size_t kFixtureRows = 80;
  const auto snapshot = connectedFrame(kFixtureRows, 1);
  std::vector<std::size_t> parent(kFixtureRows);
  for (std::size_t i = 0; i < parent.size(); ++i)
    parent[i] = i;
  const auto root = [&](std::size_t node) {
    while (parent[node] != node)
      node = parent[node];
    return node;
  };
  std::map<std::array<float, 4>, std::size_t> firstOwner;
  for (std::size_t i = 0; i < snapshot.rows.size(); ++i)
    for (const auto & support : snapshot.rows[i].support) {
      const std::array<float, 4> key{support.x, support.y, support.z, support.intensity};
      const auto inserted = firstOwner.emplace(key, i);
      if (!inserted.second)
        parent[root(i)] = root(inserted.first->second);
    }
  for (std::size_t i = 0; i < parent.size(); ++i)
    EXPECT_EQ(root(i), root(0));
  EXPECT_LT(firstOwner.size(), kSupportCount * kFixtureRows);
}

TEST(FrontendLidarJointAdapter, O1HatWeightsMatchAffineAnalyticPlane)
{
  const Row row = crossRow();
  std::array<double, kSupportCount> weights{};
  ASSERT_EQ(hatWeights(row, Eigen::Vector3d(0.0, 0.0, 1.0), weights), FrameStatus::kOkFrameConditional);
  for (const double weight : weights)
    EXPECT_DOUBLE_EQ(weight, 0.2);
  ASSERT_EQ(hatWeights(row, Eigen::Vector3d(kHalf, kQuarter, 1.0), weights), FrameStatus::kOkFrameConditional);
  constexpr std::array<double, kSupportCount> kExpected{-0.05, 0.45, 0.075, 0.325, 0.2};
  Eigen::Vector3d affine = Eigen::Vector3d::Zero();
  for (std::size_t a = 0; a < kSupportCount; ++a) {
    EXPECT_PRED_FORMAT3(recordedNear, weights[a], kExpected[a], kOracleTolerance);
    affine += weights[a] * Eigen::Vector3d(row.support[a].x, row.support[a].y, row.support[a].z);
  }
  expectMatrix(affine, Eigen::Vector3d(kHalf, kQuarter, 1.0));
}

TEST(FrontendLidarJointAdapter, O2TlsDerivativeMatchesProductionPlaneFitFiniteDifference)
{
  const auto row = crossRow();
  const Eigen::Vector4d baseline = fitted(row.support);
  constexpr double kStep = 1.0 / 4096.0;
  constexpr double kDifferenceBound = 8.0 * kStep * kStep + 256.0 * std::numeric_limits<double>::epsilon() / kStep;
  const Eigen::Vector3d query(kHalf, kQuarter, 1.0);
  std::array<double, kSupportCount> weights{};
  ASSERT_EQ(hatWeights(row, query, weights), FrameStatus::kOkFrameConditional);
  for (std::size_t a = 0; a < kSupportCount; ++a) {
    auto positive = row.support, negative = row.support;
    positive[a].z += static_cast<float>(kStep);
    negative[a].z -= static_cast<float>(kStep);
    auto high = fitted(positive), low = fitted(negative);
    if (high.head<3>().dot(baseline.head<3>()) < 0.0)
      high = -high;
    if (low.head<3>().dot(baseline.head<3>()) < 0.0)
      low = -low;
    const Eigen::Vector3d derivative = (high.head<3>() - low.head<3>()) / (2.0 * kStep);
    const Eigen::Vector3d expected(row.support[a].x * kHalf, row.support[a].y * kHalf, 0.0);
    EXPECT_LE((derivative - expected).norm(), kDifferenceBound);
    const double residualDerivative =
      ((high.head<3>().dot(query) + high[3]) - (low.head<3>().dot(query) + low[3])) / (2.0 * kStep);
    EXPECT_PRED_FORMAT3(recordedNear, residualDerivative, weights[a], kDifferenceBound);
  }
}

TEST(FrontendLidarJointAdapter, O3SharedTwoRowsMatchRationalOracle)
{
  constexpr double kThree = 3.0, kFour = 4.0;
  Eigen::MatrixXd b(2, 3);
  b << 1.0, 1.0, 0.0, 1.0, 0.0, 1.0;
  const Eigen::MatrixXd h = Eigen::MatrixXd::Ones(2, 1), gain = Eigen::MatrixXd::Constant(1, 2, kQuarter);
  CompressedFrame compressed;
  Counts counts;
  ASSERT_EQ(compressRows(
              h, Eigen::VectorXd::Ones(2), gain, b.sparseView(), Eigen::VectorXd::Ones(2), 1.0, {}, compressed, counts),
            FrameStatus::kOkFrameConditional);
  EXPECT_PRED_FORMAT3(recordedNear, compressed.h.squaredNorm(), kHalf, kOracleTolerance);
  EXPECT_PRED_FORMAT3(recordedNear, compressed.gain.squaredNorm(), kHalf, kOracleTolerance);
  checkK2(moments(1),
          compressed,
          Eigen::MatrixXd::Constant(1, 1, 2.0 / kThree),
          Eigen::MatrixXd::Constant(1, 1, kThree / kFour),
          Eigen::VectorXd::Constant(1, 1.0 / kThree),
          Eigen::VectorXd::Constant(1, kHalf));
}

TEST(FrontendLidarJointAdapter, O4RepeatedRowsSaturateWithoutInformationCeiling)
{
  for (const Eigen::Index count : {1, 10, 1000}) {
    const Eigen::MatrixXd h = Eigen::MatrixXd::Ones(count, 1);
    const Eigen::MatrixXd gain = Eigen::MatrixXd::Constant(1, count, 1.0 / static_cast<double>(count + 1));
    const SparseMatrix b = h.sparseView();
    CompressedFrame compressed;
    Counts counts;
    ASSERT_EQ(compressRows(h,
                           Eigen::VectorXd::Ones(count),
                           gain,
                           b,
                           Eigen::VectorXd::Constant(count, kHalf),
                           kQuarter,
                           {},
                           compressed,
                           counts),
              FrameStatus::kOkFrameConditional);
    const double information = static_cast<double>(count) / (kHalf + static_cast<double>(count) * kQuarter);
    EXPECT_PRED_FORMAT3(recordedNear, compressed.h.squaredNorm(), information, kOracleTolerance);
    EXPECT_LT(information, 4.0);
    const double sumGain = static_cast<double>(count) / static_cast<double>(count + 1);
    const double pg =
      (1.0 - sumGain) * (1.0 - sumGain) + sumGain * sumGain * (kQuarter + kHalf / static_cast<double>(count));
    checkK2(moments(1),
            compressed,
            Eigen::MatrixXd::Constant(1, 1, 1.0 / (1.0 + information)),
            Eigen::MatrixXd::Constant(1, 1, pg),
            Eigen::VectorXd::Constant(1, information / (1.0 + information)),
            Eigen::VectorXd::Constant(1, sumGain));
  }
}

TEST(FrontendLidarJointAdapter, O5SparseEliminationMatchesIndependentFullJointPosterior)
{
  constexpr unsigned kSeed = 20261110U;
  constexpr Eigen::Index kLoads = 15, kRowStride = 7, kLoadStride = 11;
  constexpr double kLoadDenominator = 32.0;
  std::mt19937 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): frozen reproducible oracle.
  constexpr Eigen::Index kRows = 200, kActive = 4, kSources = 180;
  auto prior = moments(kActive);
  prior.mean = dense(generator, kActive, 1);
  const Eigen::MatrixXd h = dense(generator, kRows, kActive), observation = dense(generator, kRows, 1);
  const Eigen::MatrixXd gain = dense(generator, kActive, kRows) / static_cast<double>(kRows);
  Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kRows, kSources);
  for (Eigen::Index row = 0; row < kRows; ++row)
    for (Eigen::Index load = 0; load < kLoads; ++load)
      b(row, (row * kRowStride + load * kLoadStride) % kSources) = static_cast<double>(load + 1) / kLoadDenominator;
  const Eigen::VectorXd diagonal = Eigen::VectorXd::Constant(kRows, kHalf);
  Eigen::MatrixXd jointH(kRows, kActive + kSources);
  jointH << h, b;
  Eigen::MatrixXd jointPrior = Eigen::MatrixXd::Identity(kActive + kSources, kActive + kSources);
  jointPrior.bottomRightCorner(kSources, kSources) *= kQuarter;
  const Eigen::MatrixXd jointPrecision =
    jointPrior.inverse() + jointH.transpose() * diagonal.cwiseInverse().asDiagonal() * jointH;
  const Eigen::MatrixXd jointPosterior =
    jointPrecision.ldlt().solve(Eigen::MatrixXd::Identity(kActive + kSources, kActive + kSources));
  Eigen::VectorXd jointMean = Eigen::VectorXd::Zero(kActive + kSources);
  jointMean.head(kActive) = prior.mean;
  const Eigen::VectorXd updated =
    jointPosterior *
    (jointPrior.inverse() * jointMean + jointH.transpose() * diagonal.cwiseInverse().asDiagonal() * observation);
  const Eigen::MatrixXd r = kQuarter * b * b.transpose() + diagonal.asDiagonal().toDenseMatrix();
  const Eigen::MatrixXd error = Eigen::MatrixXd::Identity(kActive, kActive) - gain * h;
  const Eigen::MatrixXd pg = error * prior.covariance * error.transpose() + gain * r * gain.transpose();
  CompressedFrame compressed;
  Counts counts;
  ASSERT_EQ(compressRows(h, observation, gain, b.sparseView(), diagonal, kQuarter, {}, compressed, counts),
            FrameStatus::kOkFrameConditional);
  checkK2(prior,
          compressed,
          mirror(jointPosterior.topLeftCorner(kActive, kActive)),
          mirror(pg),
          updated.head(kActive),
          prior.mean + gain * (observation - h * prior.mean));
  EXPECT_LE(*counts.compressedRows, 2 * kActive);
  EXPECT_LT(*counts.accountedPeakBytes, Budgets{}.bytes);
}

TEST(FrontendLidarJointAdapter, O7CompressionPreservesRankSixAndTwelveArbitraryGains)
{
  constexpr unsigned kSeed = 71U;
  constexpr Eigen::Index kSources = 90, kLoadStride = 7;
  constexpr double kLoad = 0.1;
  std::mt19937 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): frozen reproducible oracle.
  constexpr Eigen::Index kRows = 200;
  Eigen::MatrixXd h = dense(generator, kRows, kStateDof);
  h.col(4) = h.col(3);  // Hold-like rank deficiency is kept, never jittered.
  const Eigen::VectorXd observation = dense(generator, kRows, 1);
  Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kRows, kSources);
  for (Eigen::Index row = 0; row < kRows; ++row)
    for (Eigen::Index load = 0; load < 9; ++load)
      b(row, (row + load * kLoadStride) % b.cols()) = kLoad;
  const Eigen::VectorXd diagonal = Eigen::VectorXd::Constant(kRows, 0.75);
  const Eigen::MatrixXd r = kQuarter * b * b.transpose() + diagonal.asDiagonal().toDenseMatrix();
  const Eigen::MatrixXd information = h.transpose() * r.ldlt().solve(h);
  const Matrix23 p = mirror((Matrix23::Identity() + information).ldlt().solve(Matrix23::Identity()));
  for (const Eigen::Index rank : {6, 12}) {
    // Sequence shared-generator consumption identically on both architectures.
    const Eigen::MatrixXd gainLeft = dense(generator, kStateDof, rank);
    const Eigen::MatrixXd gainRight = dense(generator, rank, kRows);
    const Eigen::MatrixXd gain = gainLeft * gainRight / static_cast<double>(kRows);
    CompressedFrame compressed;
    Counts counts;
    ASSERT_EQ(compressRows(h, observation, gain, b.sparseView(), diagonal, kQuarter, {}, compressed, counts),
              FrameStatus::kOkFrameConditional);
    EXPECT_EQ(*counts.rankGain, rank);
    EXPECT_LE(*counts.compressedRows, kStateDof + rank);
    expectMatrix(compressed.gain * compressed.h, gain * h);
    expectMatrix(compressed.gain * compressed.observation, gain * observation);
    expectMatrix(compressed.gain * compressed.gain.transpose(), gain * r * gain.transpose());
    const Matrix23 error = Matrix23::Identity() - gain * h;
    checkK2(moments(kStateDof),
            compressed,
            p,
            mirror(error * error.transpose() + gain * r * gain.transpose()),
            p * h.transpose() * r.ldlt().solve(observation),
            gain * observation);
    const double expectedChi = observation.dot(r.ldlt().solve(observation)) - compressed.observation.squaredNorm();
    EXPECT_PRED_FORMAT3(
      recordedNear, compressed.chi2Perpendicular, expectedChi, kOracleTolerance * std::max(1.0, expectedChi));
  }
}

TEST(FrontendLidarJointAdapter, O9ContractiveRowTransformMatchesCovarianceDifference)
{
  Eigen::Matrix<double, 3, 2> h;
  h << 1.0, 0.0, 0.0, 1.0, 1.0, 1.0;
  Eigen::Matrix3d l = Eigen::Vector3d(1.0, kHalf, kQuarter).asDiagonal();
  const Eigen::Matrix<double, 3, 2> transformed = l * h;
  const Eigen::Matrix<double, 2, 3> k =
    (Eigen::Matrix2d::Identity() + transformed.transpose() * transformed).ldlt().solve(transformed.transpose());
  const Eigen::Matrix<double, 2, 3> actual = k * l;
  const Eigen::Matrix2d produced = Eigen::Matrix2d::Identity() - k * transformed;
  const Eigen::Matrix2d error = Eigen::Matrix2d::Identity() - actual * h;
  const Eigen::Matrix2d honest = error * error.transpose() + actual * actual.transpose();
  expectMatrix(produced - honest, k * (Eigen::Matrix3d::Identity() - l * l.transpose()) * k.transpose());
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(produced - honest).eigenvalues()[0], 0.0);
  auto snapshot = frame();
  snapshot.floorMode = FloorMode::kApply;
  const auto result = observeFrame(snapshot);
  EXPECT_EQ(result.status, FrameStatus::kUnsupportedFloorApply);
  EXPECT_FALSE(result.readings);
}

TEST(FrontendLidarJointAdapter, O11SeededInformationBoundsAndOptimalCovarianceOrdering)
{
  constexpr unsigned kSeed = 11011U;
  constexpr int kTrials = 20;
  std::mt19937 generator(kSeed);  // NOLINT(bugprone-random-generator-seed): frozen reproducible oracle.
  for (int trial = 0; trial < kTrials; ++trial) {
    constexpr Eigen::Index kRows = 12, kActive = 4;
    const Eigen::MatrixXd h = dense(generator, kRows, kActive), b = dense(generator, kRows, 6);
    const Eigen::MatrixXd gain = dense(generator, kActive, kRows) / static_cast<double>(kRows);
    for (const double rho : {kQuarter, 1.0, 4.0}) {
      const Eigen::MatrixXd r = b * b.transpose() + rho * Eigen::MatrixXd::Identity(kRows, kRows);
      const Eigen::MatrixXd information = h.transpose() * r.ldlt().solve(h);
      CompressedFrame compressed;
      Counts counts;
      ASSERT_EQ(compressRows(h,
                             Eigen::VectorXd::Zero(kRows),
                             gain,
                             b.sparseView(),
                             Eigen::VectorXd::Constant(kRows, rho),
                             1.0,
                             {},
                             compressed,
                             counts),
                FrameStatus::kOkFrameConditional);
      expectMatrix(compressed.h.transpose() * compressed.h, information);
      for (Eigen::Index axis = 0; axis < kActive; ++axis) {
        const double gamma = rho * information(axis, axis) / h.col(axis).squaredNorm();
        EXPECT_GT(gamma, 0.0);
        EXPECT_LE(gamma, 1.0 + kOracleTolerance);
      }
      const Eigen::MatrixXd p = (Eigen::MatrixXd::Identity(kActive, kActive) + information).inverse();
      const Eigen::MatrixXd error = Eigen::MatrixXd::Identity(kActive, kActive) - gain * h;
      const Eigen::MatrixXd pg = error * error.transpose() + gain * r * gain.transpose();
      EXPECT_GE(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(mirror(pg - p)).eigenvalues()[0], -kOracleTolerance);
      checkK2(moments(kActive),
              compressed,
              mirror(p),
              mirror(pg),
              Eigen::VectorXd::Zero(kActive),
              Eigen::VectorXd::Zero(kActive));
    }
  }
}

State adapterState(const state_ikfom & state)
{
  State result;
  result.position = state.pos;
  result.rotation = state.rot;
  result.extrinsicRotation = state.offset_R_L_I;
  result.extrinsicTranslation = state.offset_T_L_I;
  result.velocity = state.vel;
  result.gyroBias = state.bg;
  result.accelBias = state.ba;
  result.gravity = state.grav.get_vect();
  return result;
}

struct DeskewResult
{
  state_ikfom state;
  Eigen::Vector3d point, worldPoint;
};

MeasureGroup imuScan(double begin, bool initialization)
{
  constexpr double kFrameDuration = 0.1, kSamplePeriod = 0.005, kNanosecondsPerSecond = 1e9;
  constexpr float kPointX = 1.25F, kPointY = 2.5F, kPointZ = 3.75F;
  constexpr int kInitializationSamples = 19, kMotionSamples = 20;
  MeasureGroup result;
  result.lidar_beg_time = begin;
  result.lidar_end_time = begin + kFrameDuration;
  result.lidar = std::make_shared<PointCloudXYZI>();
  for (const float time : {50.0F, 100.0F}) {
    PointType point{};
    point.x = kPointX;
    point.y = kPointY;
    point.z = kPointZ;
    point.curvature = time;
    result.lidar->push_back(point);
  }
  for (int i = 0; i <= (initialization ? kInitializationSamples : kMotionSamples); ++i) {
    auto sample = std::make_shared<sensor_msgs::msg::Imu>();
    sample->header.stamp = rclcpp::Time(static_cast<std::int64_t>(
      std::llround((begin + static_cast<double>(i) * kSamplePeriod) * kNanosecondsPerSecond)));
    sample->linear_acceleration.z = initialization ? 9.81 : 0.0;
    result.imu.push_back(sample);
  }
  return result;
}

DeskewResult actualDeskew(const Vector23 & perturbation)
{
  constexpr int kProcessNoiseDof = 12, kIterations = 5;
  constexpr double kInputVariance = 0.1, kEpsilon = 0.001;
  using Filter = esekfom::esekf<state_ikfom, kProcessNoiseDof, input_ikfom>;
  ImuProcess process;
  Filter filter;
  // The still window's shortest form: the first scan's still samples initialise.
  process.init_static_params.minSamples = MAX_INI_COUNT;
  process.init_static_params.minDurationS = 1e-3;
  process.coverage_params = {2.0, kInputVariance};
  process.set_acc_cov(V3D::Constant(kInputVariance));
  process.set_gyr_cov(V3D::Constant(kInputVariance));
  std::array<double, kStateDof> epsilon{};
  epsilon.fill(kEpsilon);
  filter.init_dyn_share(
    get_f, df_dx, df_dw, [](state_ikfom &, esekfom::dyn_share_datastruct<double> &) {}, kIterations, epsilon.data());
  PointCloudXYZI::Ptr output = std::make_shared<PointCloudXYZI>();
  EXPECT_FALSE(process.Process(imuScan(10.0, true), filter, output));
  state_ikfom state;
  state.grav = S2(Eigen::Vector3d(0.0, 0.0, -kGravityMagnitude));
  state.boxplus(perturbation);
  filter.change_x(state);
  Filter::cov covariance = Filter::cov::Identity() * kEpsilon;
  filter.change_P(covariance);
  EXPECT_TRUE(process.Process(imuScan(10.1, false), filter, output));
  EXPECT_EQ(output->size(), 2U);
  const auto end = filter.get_x();
  const auto & point = output->front();
  const Eigen::Vector3d body(point.x, point.y, point.z);
  const Eigen::Vector3d world = end.rot * (end.offset_R_L_I * body + end.offset_T_L_I) + end.pos;
  return {end, body, world};
}

TEST(FrontendLidarJointAdapter, O6aRigidDeskewColumnsMatchIndependentMotionFiniteDifference)
{
  constexpr double kThirdCoordinate = 3.0, kPointX = 1.25, kPointY = 2.5, kPointZ = 3.75, kRelativeTime = 0.075;
  State state;
  state.rotation = Eigen::AngleAxisd(kQuarter, Eigen::Vector3d(1.0, 2.0, kThirdCoordinate).normalized());
  auto row = crossRow();
  row.point = Eigen::Vector3d(kPointX, kPointY, kPointZ);
  row.relativeTime = -kRelativeTime;
  row.plane->normal = Eigen::Vector3d(2.0, -1.0, kThirdCoordinate).normalized();
  const Eigen::Vector3d omega(kQuarter, -kHalf, 0.75);
  StateRowJacobian analytic;
  ASSERT_EQ(geometricRow(row, state, true, omega, analytic), FrameStatus::kOkFrameConditional);
  constexpr double kStep = 1e-5;
  constexpr double kCentralBound = 128.0 * std::numeric_limits<double>::epsilon() / kStep + 64.0 * kStep * kStep;
  const auto motion = [&](Eigen::Index index, double delta) {
    const double time = *row.relativeTime;
    Eigen::Vector3d point = row.point;
    Eigen::Vector3d displacement = Eigen::Vector3d::Zero();
    if (index >= kVelocityIndex && index < kGyroIndex)
      displacement[index - kVelocityIndex] = time * delta;
    if (index >= kGyroIndex && index < kAccelIndex) {
      Eigen::Vector3d bias = Eigen::Vector3d::Zero();
      bias[index - kGyroIndex] = delta;
      const Eigen::Vector3d high = (omega - bias) * time, low = -omega * time;
      point =
        Eigen::AngleAxisd(high.norm(), high.normalized()) * (Eigen::AngleAxisd(low.norm(), low.normalized()) * point);
    }
    if (index >= kAccelIndex && index < kGravityIndex)
      point[index - kAccelIndex] -= kHalf * time * time * delta;
    if (index >= kGravityIndex) {
      S2 gravity(state.gravity);
      MTK::vect<2, double> tangent = Eigen::Vector2d::Zero();
      tangent[index - kGravityIndex] = delta;
      gravity.boxplus(tangent);
      displacement += kHalf * time * time * (gravity.get_vect() - state.gravity);
    }
    return row.plane->normal.dot(state.rotation * point + displacement);
  };
  for (Eigen::Index index = kVelocityIndex; index < kStateDof; ++index)
    EXPECT_PRED_FORMAT3(
      recordedNear, analytic[index], (motion(index, kStep) - motion(index, -kStep)) / (2.0 * kStep), kCentralBound);
  const auto expected = productionRow(row, state, true);
  expectMatrix(analytic.head<kProductionColumns>(), expected);
}

TEST(FrontendLidarJointAdapter, O6bColumnsPredictActualImuProcessDeskewDifferentials)
{
  constexpr double kRelativeTime = 0.05;
  const auto nominal = actualDeskew(Vector23::Zero());
  Row row = crossRow();
  row.point = nominal.point;
  row.relativeTime = -kRelativeTime;
  for (Eigen::Index index = kVelocityIndex; index < kStateDof; ++index) {
    const bool gyro = index >= kGyroIndex && index < kAccelIndex;
    const double step = gyro || index >= kGravityIndex ? 0.01 : 0.1;
    Vector23 perturbation = Vector23::Zero();
    perturbation[index] = step;
    const auto positive = actualDeskew(perturbation), negative = actualDeskew(-perturbation);
    Vector23 high, low;
    positive.state.boxminus(high, nominal.state);
    negative.state.boxminus(low, nominal.state);
    const Vector23 endDerivative = (high - low) / (2.0 * step);
    const Eigen::Vector3d pointDerivative = (positive.worldPoint - negative.worldPoint) / (2.0 * step);
    // The z-normal gyro case cancels the free-fall translation lever. Other
    // directions validate v/ba/S2 gravity. General segmented motion is K3-2.
    const std::vector<Eigen::Index> axes = gyro ? std::vector<Eigen::Index>{2} : std::vector<Eigen::Index>{0, 1, 2};
    // Binary32 point output plus the declared central-trig truncation bound.
    const double truncation = gyro ? 4.0 * step * step : (index >= kGravityIndex ? 0.1 * step * step : 0.0);
    const double tolerance = 16.0 * std::numeric_limits<float>::epsilon() * 16.0 / step + truncation;
    for (const auto axis : axes) {
      row.plane->normal = Eigen::Vector3d::Unit(axis);
      StateRowJacobian h;
      ASSERT_EQ(geometricRow(row, adapterState(nominal.state), false, Eigen::Vector3d::Zero(), h),
                FrameStatus::kOkFrameConditional);
      EXPECT_PRED_FORMAT3(recordedNear, h.dot(endDerivative), pointDerivative[axis], tolerance)
        << "state " << index << " normal " << axis;
    }
  }
}

TEST(FrontendLidarJointAdapter, ClosureReadingsAndConditionalFlags)
{
  constexpr std::size_t kRows = 40;
  auto snapshot = frame(kRows);
  snapshot.holdActive = true;
  snapshot.considerKeep = Eigen::Vector3d(kHalf, kQuarter, 1.0).asDiagonal();
  snapshot.floorMode = FloorMode::kObserve;
  snapshot.nearestNeighborsRefreshed = false;
  closeFixture(snapshot);
  snapshot.diagnostics.converged = false;
  const auto result = observeFrame(snapshot);
  ASSERT_EQ(result.status, FrameStatus::kOkFrameConditional) << result.rejectReason;
  ASSERT_TRUE(result.readings);
  ASSERT_TRUE(result.readings->amplitude);
  EXPECT_EQ(result.k2Status, js::Status::kOk);
  EXPECT_EQ(result.readings->poolDof, 80U);
  EXPECT_GT(*result.readings->pooledMapVariance, 0.0);
  EXPECT_GE(result.readings->amplitude->gainMinusOptimalMinimum, -kOracleTolerance);
  for (const auto value : {FrameFlag::kHoldActive,
                           FrameFlag::kConsiderActive,
                           FrameFlag::kFloorObserve,
                           FrameFlag::kNnNotRefreshed,
                           FrameFlag::kLinearizationNotConverged,
                           FrameFlag::kQuerySideOnly,
                           FrameFlag::kAmplitudeAssumed,
                           FrameFlag::kDeskewColumnsRigidApprox})
    EXPECT_NE(result.flags & static_cast<std::uint32_t>(value), 0U);
  EXPECT_TRUE((snapshot.priorCovariance->array() == (Matrix23::Identity() * kHalf).array()).all());
  EXPECT_TRUE(result.timings.closureNs);
  EXPECT_TRUE(result.timings.k2Ns);
}

TEST(FrontendLidarJointAdapter, LowPoolDofAndUnavailableColumnsRemainExplicit)
{
  auto snapshot = frame(10);
  snapshot.rows[0].relativeTime.reset();
  snapshot.angularVelocity.reset();
  const auto result = observeFrame(snapshot);
  ASSERT_EQ(result.status, FrameStatus::kOkFrameConditional);
  ASSERT_TRUE(result.readings);
  EXPECT_FALSE(result.readings->amplitude);
  EXPECT_FALSE(result.readings->pooledMapVariance);
  EXPECT_FALSE(result.readings->clockSensitivity);
  EXPECT_FALSE(result.readings->gyroWhiteSensitivity);
  EXPECT_FALSE(result.readings->accelWhiteSensitivity);
  EXPECT_FALSE(result.timings.k2Ns);
  EXPECT_NE(result.flags & static_cast<std::uint32_t>(FrameFlag::kSigmaPoolDofLow), 0U);
  EXPECT_NE(result.flags & static_cast<std::uint32_t>(FrameFlag::kDeskewColumnsUnavailable), 0U);
}

TEST(FrontendLidarJointAdapter, ManufacturerRangeAmplitudeUsesBeamProjectionAndProvenance)
{
  constexpr std::size_t kRows = 36;
  constexpr double kThirdCoordinate = 3.0, kRotationAngle = 0.2, kExtrinsicAngle = 0.1;
  constexpr Eigen::Index kAnalyticSupportCount = 5, kAnalyticLoadsPerRow = 15;
  constexpr double kSupportDivisor = 5.0, kWebsiteSigma = 0.01;
  auto snapshot = frame(kRows);
  snapshot.rows[0].point = Eigen::Vector3d(1.0, 2.0, kThirdCoordinate);
  snapshot.rows[0].beamDirection = Eigen::Vector3d(-1.0, 2.0, kThirdCoordinate).normalized();
  snapshot.linearization->rotation = Eigen::AngleAxisd(kRotationAngle, Eigen::Vector3d::UnitY());
  snapshot.linearization->extrinsicRotation = Eigen::AngleAxisd(-kExtrinsicAngle, Eigen::Vector3d::UnitZ());
  snapshot.prior = snapshot.linearization;
  snapshot.queryAmplitude.source = QueryAmplitudeSource::kVendorRange;
  closeFixture(snapshot);
  const auto typical = observeFrame(snapshot);
  ASSERT_EQ(typical.status, FrameStatus::kOkFrameConditional);
  ASSERT_TRUE(typical.readings->amplitude);
  EXPECT_DOUBLE_EQ(*typical.readings->vendorRangeSigma, 0.015);
  EXPECT_NE(typical.flags & static_cast<std::uint32_t>(FrameFlag::kAmplitudeRangeOnly), 0U);
  EXPECT_NE(typical.flags & static_cast<std::uint32_t>(FrameFlag::kAmplitudeAssumed), 0U);
  snapshot.queryAmplitude.specification = VendorRangeSpecification::kWebsite10mm;
  const auto website = observeFrame(snapshot);
  ASSERT_EQ(website.status, FrameStatus::kOkFrameConditional);
  EXPECT_DOUBLE_EQ(*website.readings->vendorRangeSigma, 0.01);
  EXPECT_DOUBLE_EQ(*website.readings->pooledMapVariance, *typical.readings->pooledMapVariance);
  EXPECT_LT(website.readings->amplitude->optimalCovariance.trace(),
            typical.readings->amplitude->optimalCovariance.trace());
  // Independent dense construction of the query-only diagonal plus TLS map
  // loads tests world-frame beam projection, not just the exposed sigma tag.
  const auto count = static_cast<Eigen::Index>(snapshot.rows.size());
  Eigen::MatrixXd h(count, kStateDof),
    b = Eigen::MatrixXd::Zero(count, Eigen::Index{3} * static_cast<Eigen::Index>(kSupportCount) * count);
  Eigen::VectorXd d(count);
  const auto & state = *snapshot.linearization;
  for (Eigen::Index i = 0; i < count; ++i) {
    const auto & row = snapshot.rows[static_cast<std::size_t>(i)];
    h.row(i).setZero();
    h.block<1, kProductionColumns>(i, 0) = productionRow(row, state, false);
    const double time = *row.relativeTime;
    const Eigen::Vector3d normalBody = state.rotation.inverse() * row.plane->normal;
    h.block<1, 3>(i, kVelocityIndex) = time * row.plane->normal.transpose();
    h.block<1, 3>(i, kGyroIndex) = -time * h.block<1, 3>(i, 3);  // Fixture omega is exactly zero.
    h.block<1, 3>(i, kAccelIndex) = -kHalf * time * time * normalBody.transpose();
    S2 direction(state.gravity);
    Eigen::Matrix<double, 3, 2> gravityDerivative;
    MTK::vect<2, double> zero = Eigen::Vector2d::Zero();
    direction.S2_Mx(gravityDerivative, zero);
    h.block<1, 2>(i, kGravityIndex) = kHalf * time * time * row.plane->normal.transpose() * gravityDerivative;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (const auto & point : row.support)
      center += Eigen::Vector3d(point.x, point.y, point.z) / kSupportDivisor;
    const Eigen::Vector3d world =
      state.rotation * (state.extrinsicRotation * row.point + state.extrinsicTranslation) + state.position;
    for (Eigen::Index a = 0; a < kAnalyticSupportCount; ++a) {
      const auto & point = row.support[static_cast<std::size_t>(a)];
      const Eigen::Vector3d local = Eigen::Vector3d(point.x, point.y, point.z) - center;
      const double gap1 = row.plane->eigenvalues[1] - row.plane->eigenvalues[0];
      const double gap2 = row.plane->eigenvalues[2] - row.plane->eigenvalues[0];
      const double c1 = (world - center).dot(row.plane->axis1) / gap1;
      const double c2 = (world - center).dot(row.plane->axis2) / gap2;
      const Eigen::Vector3d load =
        (0.2 + c1 * local.dot(row.plane->axis1) + c2 * local.dot(row.plane->axis2)) * row.plane->normal +
        local.dot(row.plane->normal) * (c1 * row.plane->axis1 + c2 * row.plane->axis2);
      b.block<1, 3>(i, kAnalyticLoadsPerRow * i + 3 * a) = load.transpose();
    }
    const Eigen::Vector3d beam = state.rotation * (state.extrinsicRotation * row.beamDirection->normalized());
    d[i] = kWebsiteSigma * kWebsiteSigma * std::pow(row.plane->normal.dot(beam), 2);
  }
  const Eigen::MatrixXd r = *website.readings->pooledMapVariance * b * b.transpose() + d.asDiagonal().toDenseMatrix();
  const Matrix23 expected = (snapshot.priorCovariance->inverse() + h.transpose() * r.ldlt().solve(h)).inverse();
  expectMatrix(website.readings->amplitude->optimalCovariance, expected);
}

TEST(FrontendLidarJointAdapter, ReviewClosureRejectsSmallScaleRelativeMismatch)
{
  constexpr double kPoseVariance = 1.0e-6, kPositionIncrement = 1.0e-3, kRelativePerturbation = 1.0e-3;
  constexpr Eigen::Index kPositionDof = 3;
  auto snapshot = frame();
  snapshot.priorCovariance->topLeftCorner<kPoseDof, kPoseDof>() =
    Eigen::Matrix<double, kPoseDof, kPoseDof>::Identity() * kPoseVariance;
  snapshot.considerKeep = Eigen::Matrix3d::Zero();
  closeFixture(snapshot);
  Eigen::MatrixXd h = Eigen::MatrixXd::Zero(snapshot.productionH.rows(), kStateDof);
  h.leftCols(kProductionColumns) = snapshot.productionH;
  const Matrix23 prior = *snapshot.priorCovariance;
  const Matrix23 information = h.transpose() * h + kProductionVariance * prior.inverse();
  const Eigen::MatrixXd gain = information.ldlt().solve(h.transpose());
  const Eigen::MatrixXd positionGain = gain.topRows(kPositionDof);
  const Eigen::Vector3d target(kPositionIncrement, 0.0, 0.0);
  snapshot.productionObservation =
    positionGain.transpose() * (positionGain * positionGain.transpose()).ldlt().solve(target);
  snapshot.preFloorObservation = snapshot.productionObservation;
  const Eigen::Vector3d increment = positionGain * snapshot.productionObservation;
  snapshot.posterior->position = increment;
  snapshot.diagnostics.lastDx.head<kPositionDof>() = increment;
  const auto baseline = observeFrame(snapshot);
  ASSERT_EQ(baseline.status, FrameStatus::kOkFrameConditional) << baseline.rejectReason;
  EXPECT_PRED_FORMAT3(recordedNear, increment[0], kPositionIncrement, kOracleTolerance * kPositionIncrement);
  auto covarianceMismatch = snapshot;
  (*covarianceMismatch.posteriorCovariance)(0, 0) *= 1.0 + kRelativePerturbation;
  const auto covarianceResult = observeFrame(covarianceMismatch);
  EXPECT_EQ(covarianceResult.status, FrameStatus::kIdentityMismatch) << covarianceResult.rejectReason;
  EXPECT_FALSE(covarianceResult.readings);
  auto incrementMismatch = snapshot;
  incrementMismatch.diagnostics.lastDx[0] *= 1.0 + kRelativePerturbation;
  const auto incrementResult = observeFrame(incrementMismatch);
  EXPECT_EQ(incrementResult.status, FrameStatus::kIdentityMismatch) << incrementResult.rejectReason;
  EXPECT_FALSE(incrementResult.readings);
}

TEST(FrontendLidarJointAdapter, O10RejectionsAreAtomicAndNumericalReadingsAreAbsent)
{
  constexpr double kDifferentPointTime = 0.01, kIdentityPerturbation = 0.1;
  const auto original = frame();
  const auto check = [&](FrameSnapshot snapshot, FrameStatus expected, Budgets budgets = {}) {
    const auto prior = snapshot.priorCovariance;
    const auto result = observeFrame(snapshot, budgets);
    EXPECT_EQ(result.status, expected) << result.rejectReason;
    EXPECT_FALSE(result.readings);
    if (prior)
      EXPECT_TRUE((snapshot.priorCovariance->array() == prior->array()).all());
  };
  auto changed = original;
  changed.selected = false;
  check(changed, FrameStatus::kSkippedDecimated);
  changed = original;
  changed.diagnostics.valid = false;
  check(changed, FrameStatus::kNoUpdate);
  changed = original;
  changed.posterior.reset();
  check(changed, FrameStatus::kNoUpdate);
  changed = original;
  changed.rows[0].point.x() = std::numeric_limits<double>::quiet_NaN();
  check(changed, FrameStatus::kNonfiniteInput);
  changed = original;
  changed.kernel = Kernel::kRobust;
  check(changed, FrameStatus::kUnsupportedKernel);
  changed = original;
  changed.rows[0].kind = RowKind::kGroundRecovery;
  check(changed, FrameStatus::kUnsupportedRowKind);
  changed = original;
  changed.rows[0].plane.reset();
  check(changed, FrameStatus::kUnsupportedRowKind);
  changed = original;
  changed.rows[0].weight = 0.0;
  check(changed, FrameStatus::kIdentityMismatch);
  changed = original;
  changed.rows[0].relativeTime = kDifferentPointTime;
  check(changed, FrameStatus::kIdentityMismatch);
  changed = original;
  changed.rows[1].queryOrdinal = changed.rows[0].queryOrdinal;
  check(changed, FrameStatus::kIdentityMismatch);
  changed = original;
  changed.diagnostics.lastDx[0] = kIdentityPerturbation;
  check(changed, FrameStatus::kIdentityMismatch);
  changed = original;
  (*changed.posteriorCovariance)(0, 0) += kIdentityPerturbation;
  check(changed, FrameStatus::kIdentityMismatch);
  changed = original;
  changed.rows[0].plane->eigenvalues[1] = 0.0;
  check(changed, FrameStatus::kRowLeverageUnbounded);
  Budgets small;
  small.rows = 1;
  check(original, FrameStatus::kFrameRowsOverBudget, small);
  small = {};
  small.bytes = 1;
  check(original, FrameStatus::kMemoryBudget, small);
  small = {};
  small.compressedRows = 0;
  check(original, FrameStatus::kRowCapacity, small);
  changed = original;
  changed.queryAmplitude.source = QueryAmplitudeSource::kVendorRange;
  changed.rows[0].beamDirection = Eigen::Vector3d::Zero();
  closeFixture(changed);
  check(changed, FrameStatus::kNumericalFailure);
  changed = original;
  changed.queryAmplitude.source = QueryAmplitudeSource::kVendorRange;
  changed.rows[0].beamDirection.reset();
  check(changed, FrameStatus::kIdentityMismatch);
  changed = original;
  changed.queryAmplitude.source = QueryAmplitudeSource::kVendorRange;
  changed.rows[0] = crossRow();
  changed.rows[0].beamDirection = Eigen::Vector3d::UnitX();
  closeFixture(changed);
  check(changed, FrameStatus::kNumericalFailure);  // Grazing range-only D=0 is never jittered.
  // A finite, invertible but indefinite unused nuisance prior passes the
  // production identity calculation and is then rejected by K2, not repaired.
  changed = original;
  (*changed.priorCovariance)(kStateDof - 1, kStateDof - 1) = -kHalf;
  closeFixture(changed);
  const auto rejected = observeFrame(changed);
  EXPECT_EQ(rejected.status, FrameStatus::kK2Rejected);
  EXPECT_EQ(rejected.k2Status, js::Status::kInvalidCovariance);
  EXPECT_FALSE(rejected.readings);
}

TEST(FrontendLidarJointAdapter, CompressionFailureLeavesCallerOutputUnchanged)
{
  constexpr double kSentinel = 123.0;
  CompressedFrame output;
  output.h = Eigen::MatrixXd::Constant(1, 1, kSentinel);
  Counts counts;
  const SparseMatrix b(2, 0);
  EXPECT_EQ(compressRows(Eigen::MatrixXd::Ones(2, 1),
                         Eigen::VectorXd::Zero(2),
                         Eigen::MatrixXd::Ones(1, 2),
                         b,
                         Eigen::VectorXd::Zero(2),
                         0.0,
                         {},
                         output,
                         counts),
            FrameStatus::kNumericalFailure);
  EXPECT_DOUBLE_EQ(output.h(0, 0), kSentinel);
}

TEST(FrontendLidarJointAdapter, ReviewInnerFactorUsesFillReducingEliminationOrder)
{
  // One scalar map source per node of a 24x24 grid and one row per grid edge,
  // so the Woodbury inner matrix has the connected grid pattern. Source columns
  // are scrambled: neither the natural order nor the inverse of a fill-reducing
  // order is then fill-reducing. The reference is Eigen's own AMD factorization
  // of the same inner matrix. Equality is expected; the factor 2 only absorbs
  // ordering tie-breaks, while an inverted permutation fills several times more.
  constexpr Eigen::Index kGrid = 24, kSources = kGrid * kGrid, kScramble = 77;
  const auto source = [&](Eigen::Index row, Eigen::Index column) {
    return ((row * kGrid + column) * kScramble) % kSources;
  };
  std::vector<Eigen::Triplet<double>> loads;
  Eigen::Index rows = 0;
  const auto edge = [&](Eigen::Index first, Eigen::Index second) {
    loads.emplace_back(rows, first, 1.0);
    loads.emplace_back(rows, second, 1.0);
    ++rows;
  };
  for (Eigen::Index row = 0; row < kGrid; ++row)
    for (Eigen::Index column = 0; column < kGrid; ++column) {
      if (column + 1 < kGrid)
        edge(source(row, column), source(row, column + 1));
      if (row + 1 < kGrid)
        edge(source(row, column), source(row + 1, column));
    }
  SparseMatrix b(rows, kSources);
  b.setFromTriplets(loads.begin(), loads.end());
  SparseMatrix inner = b.transpose() * b;
  for (Eigen::Index i = 0; i < kSources; ++i)
    inner.coeffRef(i, i) += 1.0;
  inner.makeCompressed();
  const Eigen::SimplicialLDLT<SparseMatrix, Eigen::Lower, Eigen::AMDOrdering<int>> reference(inner);
  ASSERT_EQ(reference.info(), Eigen::Success);
  const auto referenceFill = static_cast<std::size_t>(reference.matrixL().nestedExpression().nonZeros());
  ASSERT_GT(referenceFill, static_cast<std::size_t>(kSources));
  CompressedFrame compressed;
  Counts counts;
  ASSERT_EQ(compressRows(Eigen::MatrixXd::Ones(rows, 1),
                         Eigen::VectorXd::Zero(rows),
                         Eigen::MatrixXd::Constant(1, rows, 1.0 / static_cast<double>(rows)),
                         b,
                         Eigen::VectorXd::Ones(rows),
                         1.0,
                         {},
                         compressed,
                         counts),
            FrameStatus::kOkFrameConditional);
  ASSERT_TRUE(counts.nnzFactor);
  EXPECT_LE(*counts.nnzFactor, 2 * referenceFill);
}

TEST(FrontendLidarJointAdapter, DuplicateSupportIdentityUsesAllFloatBits)
{
  constexpr std::size_t kRows = 40;
  auto snapshot = frame(kRows, 4);
  auto result = observeFrame(snapshot);
  ASSERT_EQ(result.status, FrameStatus::kOkFrameConditional);
  EXPECT_EQ(*result.counts.supportPoints, 50U);
  EXPECT_EQ(*result.counts.duplicateSupportReferences, 150U);
  EXPECT_EQ(result.readings->poolDof, 20U);
  snapshot.rows[1].support[0].intensity += 1.0F;
  result = observeFrame(snapshot);
  ASSERT_EQ(result.status, FrameStatus::kOkFrameConditional);
  EXPECT_EQ(*result.counts.supportPoints, 51U);
}

TEST(FrontendLidarJointAdapter, RowIdentityDigestIsOrderedCanonicalSha256)
{
  constexpr int kSecondOrdinal = 7, kThirdOrdinal = 42;
  std::vector<Row> rows(3);
  rows[0].queryOrdinal = 0;
  rows[1].queryOrdinal = kSecondOrdinal;
  rows[2].queryOrdinal = kThirdOrdinal;
  // SHA256 of little-endian uint64 [3,0,7,42], independently generated.
  EXPECT_EQ(rowSetDigest(rows), "d04da9bd6e532de288ee63d5d8adc4358fdf2a1e7d3d3fbc614a83465048c2f0");
  std::swap(rows[0], rows[1]);
  EXPECT_NE(rowSetDigest(rows), rowSetDigest(std::vector<Row>(3)));
}

TEST(FrontendLidarJointAdapter, DISABLED_ConnectedSupportGraphResourceDistribution)
{
  constexpr int kSamples = 3;
  constexpr double kRealisticMinimumSharing = 4.0, kRealisticMaximumSharing = 20.0;
  for (const std::size_t rows : {1118U, 1599U, 2374U})
    for (const double reuse : {1.0, 2.0, 4.0, 6.0, 6.5}) {
      const auto snapshot = connectedFrame(rows, reuse);
      for (int sample = 0; sample < kSamples; ++sample) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = observeFrame(snapshot);
        const auto elapsed =
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
        ASSERT_TRUE(result.counts.supportPoints);
        const double sharing =
          static_cast<double>(kSupportCount * rows) / static_cast<double>(*result.counts.supportPoints);
        std::cout << "K3_CONNECTED rows=" << rows << " reuse=" << reuse << " sample=" << sample
                  << " status=" << statusName(result.status) << " sharing=" << sharing
                  << " total_ns=" << result.timings.totalNs.value_or(0) << " wall_ns=" << elapsed.count()
                  << " accounted_bytes=" << result.counts.accountedPeakBytes.value_or(0)
                  << " support=" << *result.counts.supportPoints
                  << " factor_nnz_available=" << result.counts.nnzFactor.has_value()
                  << " factor_nnz=" << result.counts.nnzFactor.value_or(0) << '\n';
        if (sharing >= kRealisticMinimumSharing && sharing <= kRealisticMaximumSharing)
          EXPECT_EQ(result.status, FrameStatus::kOkFrameConditional) << result.rejectReason;
        else
          EXPECT_TRUE(result.status == FrameStatus::kOkFrameConditional || result.status == FrameStatus::kMemoryBudget)
            << result.rejectReason;
      }
    }
}

TEST(FrontendLidarJointAdapter, O2bNonCoplanarTlsSupportLoadsMatchRationalOracleAnd3dFiniteDifference)
{
  // R440-1 rational counterexample: exact binary32 scatter a = 1/16, S = diag(2, 2, 1/64), gap = 127/64.
  constexpr float kScatter = 1.0F / 16.0F;
  Row row;
  row.support = {{{-1.0F, 0.0F, 1.0F + kScatter, 0.0F},
                  {1.0F, 0.0F, 1.0F + kScatter, 0.0F},
                  {0.0F, -1.0F, 1.0F - kScatter, 0.0F},
                  {0.0F, 1.0F, 1.0F - kScatter, 0.0F},
                  {0.0F, 0.0F, 1.0F, 0.0F}}};
  fast_lio::PlaneFitEigen spectrum;
  const Eigen::Vector4d baseline = fitted(row.support, &spectrum);
  row.plane = Plane{baseline.head<3>(),
                    baseline[3],
                    Eigen::Vector3d(spectrum.lambda0, spectrum.lambda1, spectrum.lambda2),
                    spectrum.e1,
                    spectrum.e2,
                    kSupportCount};
  const Eigen::Vector3d query(kHalf, kQuarter, 1.0);

  std::array<double, kSupportCount> scalarWeights{};
  EXPECT_EQ(hatWeights(row, query, scalarWeights), FrameStatus::kUnsupportedRowKind);

  std::array<Eigen::Vector3d, kSupportCount> loads{};
  ASSERT_EQ(tlsSupportLoads(row, query, loads), FrameStatus::kOkFrameConditional);
  const double sign = baseline.head<3>().z() < 0.0 ? 1.0 : -1.0;
  EXPECT_PRED_FORMAT3(recordedNear, sign * loads[1].x(), -2.0 / 127.0, kOracleTolerance);
  EXPECT_PRED_FORMAT3(recordedNear, sign * loads[1].y(), -1.0 / 127.0, kOracleTolerance);
  EXPECT_PRED_FORMAT3(recordedNear, sign * loads[1].z(), -287.0 / 635.0, kOracleTolerance);

  constexpr double kStep = 1.0 / 4096.0;
  constexpr double kDifferenceBound = 8.0 * kStep * kStep + 256.0 * std::numeric_limits<double>::epsilon() / kStep;
  for (std::size_t a = 0; a < kSupportCount; ++a) {
    for (int axis = 0; axis < 3; ++axis) {
      auto positive = row.support, negative = row.support;
      float * posCoord = axis == 0 ? &positive[a].x : (axis == 1 ? &positive[a].y : &positive[a].z);
      float * negCoord = axis == 0 ? &negative[a].x : (axis == 1 ? &negative[a].y : &negative[a].z);
      *posCoord += static_cast<float>(kStep);
      *negCoord -= static_cast<float>(kStep);
      auto high = fitted(positive), low = fitted(negative);
      if (high.head<3>().dot(baseline.head<3>()) < 0.0)
        high = -high;
      if (low.head<3>().dot(baseline.head<3>()) < 0.0)
        low = -low;
      const double minusResidualDerivative =
        -((high.head<3>().dot(query) + high[3]) - (low.head<3>().dot(query) + low[3])) / (2.0 * kStep);
      EXPECT_PRED_FORMAT3(recordedNear, loads[a][axis], minusResidualDerivative, kDifferenceBound);
    }
  }

  Row degenerate = row;
  degenerate.plane->eigenvalues[1] = degenerate.plane->eigenvalues[0];
  std::array<Eigen::Vector3d, kSupportCount> untouched = loads;
  EXPECT_EQ(tlsSupportLoads(degenerate, query, untouched), FrameStatus::kRowLeverageUnbounded);
  EXPECT_EQ(untouched[1], loads[1]);
}

TEST(FrontendLidarJointAdapter, ReviewStatusFallbackHasItsOwnName)
{
  EXPECT_STREQ(statusName(static_cast<FrameStatus>(-1)), "UNRECOGNIZED_FRAME_STATUS");
  EXPECT_STRNE(statusName(static_cast<FrameStatus>(-1)), statusName(FrameStatus::kNumericalFailure));
}

TEST(FrontendLidarJointAdapter, DISABLED_SyntheticFrameResourceDistribution)
{
  constexpr int kSamples = 5;
  for (const std::size_t rows : {1118U, 1599U, 2374U}) {
    const auto snapshot = frame(rows, 8);
    for (int sample = 0; sample < kSamples; ++sample) {
      const auto result = observeFrame(snapshot);
      ASSERT_EQ(result.status, FrameStatus::kOkFrameConditional) << result.rejectReason;
      struct rusage usage{};
      ASSERT_EQ(getrusage(RUSAGE_SELF, &usage), 0);
      std::cout << "K3_RESOURCE rows=" << rows << " sample=" << sample << " total_ns=" << *result.timings.totalNs
                << " accounted_bytes=" << *result.counts.accountedPeakBytes << " process_peak_kib=" << usage.ru_maxrss
                << " support=" << *result.counts.supportPoints << " factor_nnz=" << *result.counts.nnzFactor << '\n';
    }
  }
}

// A frame's 48 point-to-plane rows (scan_coherent_pose_noise.hpp): six planes 3 to 13 m from the body, eight points
// on each, every point with its own noise and the points of a plane sharing its offset's error. Rows [0, 16), [16,
// 32) and [32, 40) hit keyframes 3, 7 and 11, the last eight the prior map. The columns are the position and the
// attitude's right perturbation and, with ActiveDim 12, the lidar extrinsic's rotation and translation; the residuals
// those of a pose error, give or take half a millimetre.
template<int ActiveDim>
struct SharedPoseErrorFrame
{
  static constexpr int kRows = 48;
  Eigen::Matrix<double, Eigen::Dynamic, ActiveDim> H =
    Eigen::Matrix<double, Eigen::Dynamic, ActiveDim>::Zero(kRows, ActiveDim);
  Eigen::VectorXd residual = Eigen::VectorXd::Zero(kRows);
  Eigen::MatrixXd noise = Eigen::MatrixXd::Zero(kRows, kRows);
  std::vector<std::uint16_t> slots{3, 7, 11};
  std::array<Eigen::Index, 4> slot_rows{0, 16, 32, 40};  // slot r's rows are [slot_rows[r], slot_rows[r + 1])
};

template<int ActiveDim>
SharedPoseErrorFrame<ActiveDim> sharedPoseErrorFrame()
{
  const std::array<Eigen::Vector3d, 6> normals{Eigen::Vector3d(0.0, 0.0, 1.0),
                                               Eigen::Vector3d(1.0, 0.0, 0.0),
                                               Eigen::Vector3d(0.0, 1.0, 0.0),
                                               Eigen::Vector3d(-1.0, 0.2, 0.0).normalized(),
                                               Eigen::Vector3d(0.3, -1.0, 0.1).normalized(),
                                               Eigen::Vector3d(0.5, 0.5, 0.7).normalized()};
  const std::array<Eigen::Vector3d, 6> centers{Eigen::Vector3d(4.0, 2.0, -0.6),
                                               Eigen::Vector3d(12.0, 0.0, 1.0),
                                               Eigen::Vector3d(2.0, 9.0, 0.5),
                                               Eigen::Vector3d(-8.0, 1.0, 1.0),
                                               Eigen::Vector3d(1.0, -6.0, 0.8),
                                               Eigen::Vector3d(5.0, 5.0, 6.0)};
  const Eigen::Matrix3d lidar_rotation(Eigen::AngleAxisd(0.1, Eigen::Vector3d(1.0, 1.0, 0.0).normalized()));
  const Eigen::Vector3d lidar_translation(0.3, -0.1, 0.2);
  Eigen::Matrix<double, 6, 1> pose_error;
  pose_error << 0.01, -0.02, 0.015, 0.002, -0.001, 0.003;
  SharedPoseErrorFrame<ActiveDim> frame;
  Eigen::Index row = 0;
  for (std::size_t plane = 0; plane < normals.size(); ++plane) {
    const Eigen::Vector3d & normal = normals[plane];
    const Eigen::Vector3d across = normal.cross(Eigen::Vector3d(0.3, 0.5, 0.8)).normalized();
    const Eigen::Vector3d along = normal.cross(across);
    for (const double a : {-1.5, -0.5, 0.5, 1.5}) {
      for (const double b : {-0.5, 0.5}) {
        const Eigen::Vector3d point = centers[plane] + a * across + b * along;
        frame.H.template block<1, 3>(row, 0) = normal.transpose();
        frame.H.template block<1, 3>(row, 3) = point.cross(normal).transpose();
        if constexpr (ActiveDim == 12) {
          const Eigen::Vector3d in_lidar = lidar_rotation.transpose() * (point - lidar_translation);
          frame.H.template block<1, 3>(row, 6) = in_lidar.cross(lidar_rotation.transpose() * normal).transpose();
          frame.H.template block<1, 3>(row, 9) = normal.transpose();
        }
        const double sigma = 0.0005 + 0.0002 * static_cast<double>(row % 3);
        frame.noise(row, row) = sigma * sigma;
        frame.residual(row) = (frame.H.template block<1, 6>(row, 0) * pose_error).value() +
                              0.0005 * std::sin(1.7 * static_cast<double>(row));
        ++row;
      }
    }
    const double shared = 0.0005 * static_cast<double>(1 + plane % 2);
    const auto first = static_cast<Eigen::Index>(8 * plane);
    frame.noise.block(first, first, 8, 8).array() += shared * shared;
  }
  return frame;
}

// The rows' normal equations under their noise R and a pose error Sigma they all share, from their whole noise
// M = R + H6 Sigma H6^T: G = H^T M^-1 H, b = H^T M^-1 r, and for keyframe r the block H^T M^-1 E_r H6 of the rows
// that hit it. Sigma zero gives the clustered equations alone.
template<int ActiveDim>
lio_slam_core::SaturatedLidarNormalEquations<ActiveDim> normalEquations(const SharedPoseErrorFrame<ActiveDim> & frame,
                                                                        const Eigen::Matrix<double, 6, 6> & shared)
{
  const Eigen::MatrixXd pose = frame.H.template leftCols<6>();
  const Eigen::LDLT<Eigen::MatrixXd> whole(frame.noise + pose * shared * pose.transpose());
  lio_slam_core::SaturatedLidarNormalEquations<ActiveDim> equations;
  equations.G = frame.H.transpose() * whole.solve(frame.H);
  equations.b = frame.H.transpose() * whole.solve(frame.residual);
  equations.hit_slots = frame.slots;
  for (std::size_t r = 0; r < frame.slots.size(); ++r) {
    Eigen::MatrixXd hit = Eigen::MatrixXd::Zero(pose.rows(), 6);
    const Eigen::Index first = frame.slot_rows[r];
    const Eigen::Index count = frame.slot_rows[r + 1] - first;
    hit.middleRows(first, count) = pose.middleRows(first, count);
    equations.slot_G.emplace_back(frame.H.transpose() * whole.solve(hit));
  }
  return equations;
}

// Sigma_scan of the frame: the M20's angular noise (config/profiles/m20/fast_lio.yaml) about the frame's lidar, a
// scan's gyro walk and the deskew shear. The angular noise does not move the body along the lidar's lever, so Sigma is
// singular (rank 5).
Eigen::Matrix<double, 6, 6> scanSharedPoseError(const Eigen::Matrix3d & shear)
{
  Eigen::Matrix3d gyro_walk = Eigen::Vector3d(2.5e-8, 3.0e-8, 2.0e-8).asDiagonal();
  gyro_walk(0, 1) = gyro_walk(1, 0) = 0.4e-8;
  return fast_lio::computeScanSharedPoseCov(
    Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.3, -0.1, 0.2), 0.05003 * M_PI / 180.0, gyro_walk, shear);
}

// The deskew shear of a level body: 0.1 s scans, 400 rows over a 2 m lever, a vertical velocity sigma of 11 mm/s and
// the M20's range sigma. About 3e-8 rad^2 on roll and pitch.
Eigen::Matrix3d levelShear()
{
  return fast_lio::computeDeskewShearCov(0.1, 1600.0, 400, Eigen::Vector3d::UnitZ(), 1.2e-4, 0.015);
}

double relativeError(const Eigen::MatrixXd & actual, const Eigen::MatrixXd & expected)
{
  return (actual - expected).cwiseAbs().maxCoeff() / expected.cwiseAbs().maxCoeff();
}

double smallestEigenvalue(const Eigen::Matrix3d & symmetric)
{
  return Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(symmetric, Eigen::EigenvaluesOnly).eigenvalues()(0);
}

template<int ActiveDim>
void expectTheTurnedEquationsOfTheWholeNoise()
{
  const SharedPoseErrorFrame<ActiveDim> frame = sharedPoseErrorFrame<ActiveDim>();
  const Eigen::Matrix<double, 6, 6> shared = scanSharedPoseError(levelShear());
  const auto clustered = normalEquations(frame, Eigen::Matrix<double, 6, 6>::Zero());
  const auto whole = normalEquations(frame, shared);
  ASSERT_GT(relativeError(clustered.G, whole.G), 0.5);  // the shared error is no rounding of the equations
  auto turned = clustered;
  fast_lio::applyScanCoherentWoodbury6x6(shared, turned);
  EXPECT_LT(relativeError(turned.G, whole.G), 1e-13) << ActiveDim;
  EXPECT_LT(relativeError(turned.b, whole.b), 1e-13) << ActiveDim;
  ASSERT_EQ(turned.slot_G.size(), whole.slot_G.size());
  for (std::size_t r = 0; r < whole.slot_G.size(); ++r)
    EXPECT_LT(relativeError(turned.slot_G[r], whole.slot_G[r]), 1e-13) << ActiveDim << " keyframe " << frame.slots[r];
}

// Turned by (I + G0 Sigma)^-1, the clustered normal equations are those of the rows' whole noise R + H6 Sigma H6^T,
// the keyframes' blocks with them, however singular Sigma or G0 are (the extrinsic's translation is the position's
// within one frame).
TEST(ScanCoherentPoseNoise, TheTurnedEquationsAreThoseOfTheRowsWholeNoise)
{
  expectTheTurnedEquationsOfTheWholeNoise<6>();
  expectTheTurnedEquationsOfTheWholeNoise<12>();
}

// One frame knows its attitude no better than the error all its rows share: the posterior of the turned equations is
// the clustered one plus Sigma, G^-1 = G0^-1 + E Sigma E^T, so its attitude exceeds Sigma_rot. The clusters alone
// claim it more than ten times better.
TEST(ScanCoherentPoseNoise, AFramesAttitudeIsNoBetterKnownThanTheErrorItsRowsShare)
{
  const SharedPoseErrorFrame<6> frame = sharedPoseErrorFrame<6>();
  const Eigen::Matrix<double, 6, 6> shared = scanSharedPoseError(levelShear());
  const Eigen::Matrix3d floor = shared.bottomRightCorner<3, 3>();
  const auto attitudeCovariance = [](const Eigen::Matrix<double, 6, 6> & information) -> Eigen::Matrix3d {
    const Eigen::Matrix<double, 6, 6> covariance = information.inverse();
    return covariance.bottomRightCorner<3, 3>();
  };
  auto equations = normalEquations(frame, Eigen::Matrix<double, 6, 6>::Zero());
  const Eigen::Matrix3d clustered = attitudeCovariance(equations.G);
  ASSERT_GT(smallestEigenvalue(floor - 10.0 * clustered), 0.0);
  fast_lio::applyScanCoherentWoodbury6x6(shared, equations);
  const Eigen::Matrix3d posterior = attitudeCovariance(equations.G);
  EXPECT_GT(smallestEigenvalue(posterior - floor), 0.0);
  EXPECT_LT(relativeError(posterior - floor, clustered), 1e-9);
}

// The deskew shear of a level body tilts the sweep and does not turn it: it adds to roll and pitch alone, and
// Sigma_rot's yaw row and column are those without it, bit for bit.
TEST(ScanCoherentPoseNoise, TheDeskewShearAddsToRollAndPitchAlone)
{
  const Eigen::Matrix3d shear = levelShear();
  ASSERT_GT(shear(0, 0), 1e-9);
  const Eigen::Matrix3d without = scanSharedPoseError(Eigen::Matrix3d::Zero()).bottomRightCorner<3, 3>();
  const Eigen::Matrix3d with = scanSharedPoseError(shear).bottomRightCorner<3, 3>();
  EXPECT_TRUE((with.row(2).array() == without.row(2).array()).all());
  EXPECT_TRUE((with.col(2).array() == without.col(2).array()).all());
  EXPECT_EQ(with(0, 1), without(0, 1));
  EXPECT_EQ(with(1, 0), without(1, 0));
  EXPECT_NEAR(with(0, 0) - without(0, 0), shear(0, 0), 1e-21);
  EXPECT_NEAR(with(1, 1) - without(1, 1), shear(1, 1), 1e-21);
}

}  // namespace
}  // namespace fastlio::lidar_joint
