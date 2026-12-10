#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_types.hpp>
#include <limits>
#include <vector>

namespace lio_slam_core
{
template<typename T>
struct NonDeducedClusterType
{
  using type = T;
};

template<int LiveDim>
using ClusterLiveSquare = Eigen::Matrix<double, LiveDim, LiveDim>;

template<int LiveDim>
using ClusterLiveCovArg = typename NonDeducedClusterType<Eigen::Ref<const ClusterLiveSquare<LiveDim>>>::type;

// One workspace per concurrent frame. The returned reference lives until the next solve, which overwrites
// whatever the caller did to it in place. Stable counting scatter groups rows once per call. A thread reduces every
// cluster that starts in its share of the grouped rows, so the per-thread sums need no cluster merge.
template<int Dim>
class ClusterWoodburySolver
{
  using Row = ClusterLidarRow<Dim>;
  using Equations = SaturatedLidarNormalEquations<Dim>;
  using Matrix = Eigen::Matrix<double, Dim, Dim>;
  using Vector = Eigen::Matrix<double, Dim, 1>;
  using Cross = Eigen::Matrix<double, 3, Dim + 1>;
  using SlotBlock = Eigen::Matrix<double, Dim, 6>;
  using ScalarTriple = std::array<double, 3>;
  using HeadMatrix = Eigen::Matrix<double, 3, Dim>;

  // Information of one cluster. g holds the lower triangle.
  struct Net
  {
    Matrix g = Matrix::Zero();
    Vector b = Vector::Zero();
  };
  struct Moments
  {
    Eigen::Matrix3d s = Eigen::Matrix3d::Zero();
    Cross cross = Cross::Zero();
  };
  // With V = D^-1/2 U C^1/2: l l^T = I + V^T V and y = l^-1 V^T D^-1/2 [H r].
  struct Factor
  {
    Eigen::Matrix3d l = Eigen::Matrix3d::Identity();
    Cross y = Cross::Zero();
  };
  // The deskew score's sort key. For finite times (time, row) is a strict total order, so the rows sort into one
  // order whatever the sort; the time is held next to its row so the comparisons read no row.
  struct TimeKey
  {
    double time;
    std::uint32_t row;
  };
  static constexpr std::size_t kCacheLineBytes = 64;
  struct alignas(kCacheLineBytes) ThreadData
  {
    Matrix g = Matrix::Zero();
    Vector b = Vector::Zero();
    std::vector<SlotBlock> slotG;
    // The reflectors are formed down the columns of qrW and applied along the rows of qrZ: each is stored in
    // the order it is walked. Stored by column, a row would take one cache line for each column, and lines a
    // whole column of maxRows values apart share a cache set.
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::ColMajor> qrW;
    Eigen::Matrix<double, Eigen::Dynamic, Dim + 1, Eigen::RowMajor> qrZ;
  };
  static constexpr std::size_t kSlotValues = fe_export_v2::kMaxTotalSlotCapacity;
  static constexpr std::uint16_t kNoHit = std::numeric_limits<std::uint16_t>::max();
  // Keep Gram subtraction to 1 + trace <= 17 (~50 significand bits); larger traces use
  // rank-revealing subspace Householder + column-scaled one-sided Jacobi in square-root form.
  static constexpr double kGramTraceLimit = 16.0;
  static constexpr double kRankRoundoffFactor = 16.0;
  static constexpr double kJacobiOrthoEps = 1e-16;
  static constexpr double kJacobiBasisMinNorm = 1e-8;
  static constexpr double kFallbackBasisMinNorm = 0.1;
  static constexpr int kJacobiSweeps = 12;

public:
  static int availableThreads() noexcept;
  ClusterWoodburySolver(std::size_t maxRows, std::size_t maxClusters, int threads = availableThreads());

  Equations & solve(const std::vector<Row> & rows, const std::vector<ClusterPlaneUncertainty> & planes);

  int lastTeamSize() const noexcept { return lastTeamSize_; }

  // w_i is column i of H^T R^-1, including plane correlations. At noise time u
  // only rows acquired by u contain its gyro increment. The backward displacement
  // from acceleration has kernel (u-t_i)n_i. The gyro kernel is constant between
  // row times and the acceleration kernel affine, so their Gram integrals are exact.
  // q I dominates every rotation of a sensor PSD with maximum eigenvalue q.
  DeskewScore<Dim> deskewScore(const std::vector<Row> & rows,
                               double duration,
                               double gyro_psd,
                               double accel_psd,
                               double tail_start = std::numeric_limits<double>::infinity());

private:
  void prepare(const std::vector<Row> & rows, std::size_t count);

  void reduceRange(const std::vector<Row> & rows,
                   const std::vector<ClusterPlaneUncertainty> & planes,
                   std::size_t first,
                   std::size_t end,
                   ThreadData & t) const;

  static Eigen::Vector3d lever(const Row & row, const ClusterPlaneUncertainty & plane);

  void reduceCluster(const std::vector<Row> & rows,
                     const ClusterPlaneUncertainty & plane,
                     std::size_t begin,
                     std::size_t end,
                     ThreadData & t) const;

  bool reduceRows(const std::vector<Row> & rows,
                  const ClusterPlaneUncertainty & plane,
                  std::size_t begin,
                  std::size_t end,
                  Net & net,
                  ThreadData & t) const;

  static Factor gramFactor(const Eigen::Vector3d & root, const Moments & m);

  static int householderFactorU(ThreadData & t,
                                const Eigen::Vector3d & root,
                                Eigen::Index m,
                                ScalarTriple & taus,
                                ScalarTriple & rDiag,
                                Eigen::Matrix3d & outB);

  static void
  oneSidedJacobi3x3(const Eigen::Matrix3d & bIn, int rank, Eigen::Matrix3d & outU, Eigen::Vector3d & outSig);

  void reduceSquareRoot(const std::vector<Row> & rows,
                        const ClusterPlaneUncertainty & plane,
                        const Eigen::Vector3d & root,
                        std::size_t begin,
                        std::size_t end,
                        bool oneAnchor,
                        Net & net,
                        ThreadData & t) const;

  void addSquareRootAnchorBlocks(const std::vector<Row> & rows,
                                 std::size_t begin,
                                 Eigen::Index m,
                                 int rank,
                                 const ScalarTriple & taus,
                                 const Eigen::Matrix3d & uMat,
                                 const Eigen::Vector3d & invSqrt,
                                 const HeadMatrix & eTop,
                                 ThreadData & t,
                                 bool oneAnchor) const;

  void addAnchorBlocks(const std::vector<Row> & rows,
                       const ClusterPlaneUncertainty & plane,
                       const Eigen::Vector3d & root,
                       const Factor & factor,
                       std::size_t begin,
                       std::size_t end,
                       ThreadData & t,
                       bool oneAnchor) const;

  std::vector<std::size_t> order_, starts_, cursor_;
  std::vector<TimeKey> timeKeys_;
  mutable std::vector<Vector> weights_;  // one disjoint write per input row in the cluster reduction
  std::vector<ThreadData> threads_;
  std::vector<std::uint16_t> slotIndex_;
  Equations result_;
  int lastTeamSize_ = 0;
};

template<int ActiveDim>
WhitenedLidarStatistic<ActiveDim> whitenLidarStatistic(const SaturatedLidarNormalEquations<ActiveDim> & eq);

template<int ActiveDim>
void whitenAnchorTransforms(const WhitenedLidarStatistic<ActiveDim> & statistic,
                            const SaturatedLidarNormalEquations<ActiveDim> & eq,
                            const std::vector<fe_export_v2::Matrix6d> & gamma,
                            const fe_export_v2::Matrix6d & poseTransport,
                            CollectiveAnchorScratch<ActiveDim> & scratch);

template<int ActiveDim, int LiveDim>
bool considerCalibration(const WhitenedLidarStatistic<ActiveDim> & statistic,
                         const HitKeyframePrior & prior,
                         const ClusterLiveSquare<LiveDim> & transport,
                         CollectiveSkfUpdate<ActiveDim, LiveDim> & out);

// solveCollectiveGain in its two halves, for a caller that solves one frame's gain under several priors.
// reduceCollectiveAnchor whitens eq and reduces the hit keyframes' anchor blocks into out.anchor, out.liveEta and
// out.etaEta, reading eq, prior.gamma, prior.liveAnchor, prior.anchor and transport, and returns the whitened
// statistic. solveReducedCollectiveGain solves the gain for pLl and the rest of the prior (the deskew score, thetaCov
// and the calibration sensitivities) on that reduction, which it reads and does not write. Between the two, and
// between solveReducedCollectiveGain calls on the same reduction, those five inputs must not change, statistic must be
// the one returned, and nothing else may write out.anchor, out.liveEta or out.etaEta: each solve then gives what
// solveCollectiveGain would, to the bit.
//
// mapRelativePose asks for pose rows relative to the hit keyframes. The registration reads the pose only relative to
// the frozen keyframes, nu = M (e_pose - e_c) + V e_vel + n with e_c their weighted error, so those rows take the
// numerator Cov(e_pose - e_c, nu) = Cov(e_pose, nu) - M^+ Xi, Xi = projected^T - etaEta = Cov(M e_c, nu): the part of
// a joint correction that would move the keyframes is not applied to the robot, which the frozen map cannot follow.
// Every other row and the innovation stay as they are. Only the pose statistic (ActiveDim 6) takes it.
template<int ActiveDim, int LiveDim>
WhitenedLidarStatistic<ActiveDim> reduceCollectiveAnchor(const HitKeyframePrior & prior,
                                                         const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                                         const ClusterLiveSquare<LiveDim> & transport,
                                                         CollectiveSkfUpdate<ActiveDim, LiveDim> & out);

template<int ActiveDim, int LiveDim>
void solveReducedCollectiveGain(const ClusterLiveCovArg<LiveDim> & pLl,
                                const HitKeyframePrior & prior,
                                const WhitenedLidarStatistic<ActiveDim> & statistic,
                                const ClusterLiveSquare<LiveDim> & transport,
                                const Eigen::Matrix3d * rotConsiderKeep,
                                CollectiveSkfUpdate<ActiveDim, LiveDim> & out,
                                bool mapRelativePose = false);

// reduceCollectiveAnchor, then solveReducedCollectiveGain.
template<int ActiveDim, int LiveDim>
void solveCollectiveGain(const ClusterLiveCovArg<LiveDim> & pLl,
                         const HitKeyframePrior & prior,
                         const SaturatedLidarNormalEquations<ActiveDim> & eq,
                         const ClusterLiveSquare<LiveDim> & transport,
                         const Eigen::Matrix3d * rotConsiderKeep,
                         CollectiveSkfUpdate<ActiveDim, LiveDim> & out);

template<int ActiveDim, int LiveDim>
void closeCollectiveWitness(const ClusterLiveSquare<LiveDim> & reset, CollectiveSkfUpdate<ActiveDim, LiveDim> & out);

template<int ActiveDim, int LiveDim>
ClusterLiveSquare<LiveDim> collectivePosterior(const ClusterLiveCovArg<LiveDim> & pLl,
                                               const ClusterLiveSquare<LiveDim> & reset,
                                               const CollectiveSkfUpdate<ActiveDim, LiveDim> & update);

template<int ActiveDim>
void solveCollectivePushThroughSkf(const fe_export_v2::SkfPackedUpperStorage & storage,
                                   const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                   const std::vector<fe_export_v2::Matrix6d> & gamma,
                                   CollectiveSkfUpdate<ActiveDim> & out,
                                   const ClusterLiveBlock & reset = ClusterLiveBlock::Identity(),
                                   const Eigen::Matrix3d * rotConsiderKeep = nullptr);

template<int ActiveDim>
CollectiveSkfUpdate<ActiveDim>
solveCollectivePushThroughSkf(const fe_export_v2::SkfPackedUpperStorage & storage,
                              const SaturatedLidarNormalEquations<ActiveDim> & eq,
                              const std::vector<fe_export_v2::Matrix6d> & gamma,
                              const ClusterLiveBlock & reset = ClusterLiveBlock::Identity(),
                              const Eigen::Matrix3d * rotConsiderKeep = nullptr);

#ifndef FE_EXPORT_V2_CLUSTER_WOODBURY_INSTANTIATION_TU
extern template class ClusterWoodburySolver<6>;
extern template class ClusterWoodburySolver<12>;

extern template WhitenedLidarStatistic<6> whitenLidarStatistic<6>(const SaturatedLidarNormalEquations<6> &);
extern template WhitenedLidarStatistic<12> whitenLidarStatistic<12>(const SaturatedLidarNormalEquations<12> &);

extern template void whitenAnchorTransforms<6>(const WhitenedLidarStatistic<6> &,
                                               const SaturatedLidarNormalEquations<6> &,
                                               const std::vector<fe_export_v2::Matrix6d> &,
                                               const fe_export_v2::Matrix6d &,
                                               CollectiveAnchorScratch<6> &);
extern template void whitenAnchorTransforms<12>(const WhitenedLidarStatistic<12> &,
                                                const SaturatedLidarNormalEquations<12> &,
                                                const std::vector<fe_export_v2::Matrix6d> &,
                                                const fe_export_v2::Matrix6d &,
                                                CollectiveAnchorScratch<12> &);

extern template bool considerCalibration<6, 18>(const WhitenedLidarStatistic<6> &,
                                                const HitKeyframePrior &,
                                                const ClusterLiveSquare<18> &,
                                                CollectiveSkfUpdate<6, 18> &);
extern template bool considerCalibration<12, 18>(const WhitenedLidarStatistic<12> &,
                                                 const HitKeyframePrior &,
                                                 const ClusterLiveSquare<18> &,
                                                 CollectiveSkfUpdate<12, 18> &);
extern template bool considerCalibration<6, 23>(const WhitenedLidarStatistic<6> &,
                                                const HitKeyframePrior &,
                                                const ClusterLiveSquare<23> &,
                                                CollectiveSkfUpdate<6, 23> &);
extern template bool considerCalibration<12, 23>(const WhitenedLidarStatistic<12> &,
                                                 const HitKeyframePrior &,
                                                 const ClusterLiveSquare<23> &,
                                                 CollectiveSkfUpdate<12, 23> &);

extern template WhitenedLidarStatistic<6> reduceCollectiveAnchor<6, 18>(const HitKeyframePrior &,
                                                                        const SaturatedLidarNormalEquations<6> &,
                                                                        const ClusterLiveSquare<18> &,
                                                                        CollectiveSkfUpdate<6, 18> &);
extern template WhitenedLidarStatistic<12> reduceCollectiveAnchor<12, 18>(const HitKeyframePrior &,
                                                                          const SaturatedLidarNormalEquations<12> &,
                                                                          const ClusterLiveSquare<18> &,
                                                                          CollectiveSkfUpdate<12, 18> &);
extern template WhitenedLidarStatistic<6> reduceCollectiveAnchor<6, 23>(const HitKeyframePrior &,
                                                                        const SaturatedLidarNormalEquations<6> &,
                                                                        const ClusterLiveSquare<23> &,
                                                                        CollectiveSkfUpdate<6, 23> &);
extern template WhitenedLidarStatistic<12> reduceCollectiveAnchor<12, 23>(const HitKeyframePrior &,
                                                                          const SaturatedLidarNormalEquations<12> &,
                                                                          const ClusterLiveSquare<23> &,
                                                                          CollectiveSkfUpdate<12, 23> &);

extern template void solveReducedCollectiveGain<6, 18>(const ClusterLiveCovArg<18> &,
                                                       const HitKeyframePrior &,
                                                       const WhitenedLidarStatistic<6> &,
                                                       const ClusterLiveSquare<18> &,
                                                       const Eigen::Matrix3d *,
                                                       CollectiveSkfUpdate<6, 18> &,
                                                       bool);
extern template void solveReducedCollectiveGain<12, 18>(const ClusterLiveCovArg<18> &,
                                                        const HitKeyframePrior &,
                                                        const WhitenedLidarStatistic<12> &,
                                                        const ClusterLiveSquare<18> &,
                                                        const Eigen::Matrix3d *,
                                                        CollectiveSkfUpdate<12, 18> &,
                                                        bool);
extern template void solveReducedCollectiveGain<6, 23>(const ClusterLiveCovArg<23> &,
                                                       const HitKeyframePrior &,
                                                       const WhitenedLidarStatistic<6> &,
                                                       const ClusterLiveSquare<23> &,
                                                       const Eigen::Matrix3d *,
                                                       CollectiveSkfUpdate<6, 23> &,
                                                       bool);
extern template void solveReducedCollectiveGain<12, 23>(const ClusterLiveCovArg<23> &,
                                                        const HitKeyframePrior &,
                                                        const WhitenedLidarStatistic<12> &,
                                                        const ClusterLiveSquare<23> &,
                                                        const Eigen::Matrix3d *,
                                                        CollectiveSkfUpdate<12, 23> &,
                                                        bool);

extern template void solveCollectiveGain<6, 18>(const ClusterLiveCovArg<18> &,
                                                const HitKeyframePrior &,
                                                const SaturatedLidarNormalEquations<6> &,
                                                const ClusterLiveSquare<18> &,
                                                const Eigen::Matrix3d *,
                                                CollectiveSkfUpdate<6, 18> &);
extern template void solveCollectiveGain<12, 18>(const ClusterLiveCovArg<18> &,
                                                 const HitKeyframePrior &,
                                                 const SaturatedLidarNormalEquations<12> &,
                                                 const ClusterLiveSquare<18> &,
                                                 const Eigen::Matrix3d *,
                                                 CollectiveSkfUpdate<12, 18> &);
extern template void solveCollectiveGain<6, 23>(const ClusterLiveCovArg<23> &,
                                                const HitKeyframePrior &,
                                                const SaturatedLidarNormalEquations<6> &,
                                                const ClusterLiveSquare<23> &,
                                                const Eigen::Matrix3d *,
                                                CollectiveSkfUpdate<6, 23> &);
extern template void solveCollectiveGain<12, 23>(const ClusterLiveCovArg<23> &,
                                                 const HitKeyframePrior &,
                                                 const SaturatedLidarNormalEquations<12> &,
                                                 const ClusterLiveSquare<23> &,
                                                 const Eigen::Matrix3d *,
                                                 CollectiveSkfUpdate<12, 23> &);

extern template void closeCollectiveWitness<6, 18>(const ClusterLiveSquare<18> &, CollectiveSkfUpdate<6, 18> &);
extern template void closeCollectiveWitness<12, 18>(const ClusterLiveSquare<18> &, CollectiveSkfUpdate<12, 18> &);
extern template void closeCollectiveWitness<6, 23>(const ClusterLiveSquare<23> &, CollectiveSkfUpdate<6, 23> &);
extern template void closeCollectiveWitness<12, 23>(const ClusterLiveSquare<23> &, CollectiveSkfUpdate<12, 23> &);

extern template ClusterLiveSquare<18> collectivePosterior<6, 18>(const ClusterLiveCovArg<18> &,
                                                                 const ClusterLiveSquare<18> &,
                                                                 const CollectiveSkfUpdate<6, 18> &);
extern template ClusterLiveSquare<18> collectivePosterior<12, 18>(const ClusterLiveCovArg<18> &,
                                                                  const ClusterLiveSquare<18> &,
                                                                  const CollectiveSkfUpdate<12, 18> &);
extern template ClusterLiveSquare<23> collectivePosterior<6, 23>(const ClusterLiveCovArg<23> &,
                                                                 const ClusterLiveSquare<23> &,
                                                                 const CollectiveSkfUpdate<6, 23> &);
extern template ClusterLiveSquare<23> collectivePosterior<12, 23>(const ClusterLiveCovArg<23> &,
                                                                  const ClusterLiveSquare<23> &,
                                                                  const CollectiveSkfUpdate<12, 23> &);

extern template void solveCollectivePushThroughSkf<6>(const fe_export_v2::SkfPackedUpperStorage &,
                                                      const SaturatedLidarNormalEquations<6> &,
                                                      const std::vector<fe_export_v2::Matrix6d> &,
                                                      CollectiveSkfUpdate<6> &,
                                                      const ClusterLiveBlock &,
                                                      const Eigen::Matrix3d *);
extern template void solveCollectivePushThroughSkf<12>(const fe_export_v2::SkfPackedUpperStorage &,
                                                       const SaturatedLidarNormalEquations<12> &,
                                                       const std::vector<fe_export_v2::Matrix6d> &,
                                                       CollectiveSkfUpdate<12> &,
                                                       const ClusterLiveBlock &,
                                                       const Eigen::Matrix3d *);

extern template CollectiveSkfUpdate<6> solveCollectivePushThroughSkf<6>(const fe_export_v2::SkfPackedUpperStorage &,
                                                                        const SaturatedLidarNormalEquations<6> &,
                                                                        const std::vector<fe_export_v2::Matrix6d> &,
                                                                        const ClusterLiveBlock &,
                                                                        const Eigen::Matrix3d *);
extern template CollectiveSkfUpdate<12> solveCollectivePushThroughSkf<12>(const fe_export_v2::SkfPackedUpperStorage &,
                                                                          const SaturatedLidarNormalEquations<12> &,
                                                                          const std::vector<fe_export_v2::Matrix6d> &,
                                                                          const ClusterLiveBlock &,
                                                                          const Eigen::Matrix3d *);
#endif
}  // namespace lio_slam_core
