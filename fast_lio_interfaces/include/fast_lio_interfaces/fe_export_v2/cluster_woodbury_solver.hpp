#pragma once

#include <Eigen/LU>

#include <fast_lio_interfaces/fe_export_v2/skf_packed_upper_storage.hpp>

#include "cluster_plane_uncertainty.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace lio_slam_core
{
template<int Dim>
struct ClusterLidarRow
{
  Eigen::Matrix<double, Dim, 1> h = Eigen::Matrix<double, Dim, 1>::Zero();
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  double residual = 0;
  double diagonalVariance = 0;
  std::size_t cluster = 0;
  // Storage slot of the keyframe that wrote the matched map point.
  std::uint16_t slot = kNoAnchorSlot;
};

// One workspace per concurrent frame. The returned reference lives until the next solve.
// Stable counting scatter groups rows once per call. A thread reduces every cluster that
// starts in its share of the grouped rows, so the per-thread sums need no cluster merge.
template<int Dim>
class ClusterWoodburySolver
{
  using Row = ClusterLidarRow<Dim>;
  using Equations = SaturatedLidarNormalEquations<Dim>;
  using Matrix = Eigen::Matrix<double, Dim, Dim>;
  using Vector = Eigen::Matrix<double, Dim, 1>;
  using Cross = Eigen::Matrix<double, 3, Dim + 1>;
  using SlotBlock = Eigen::Matrix<double, Dim, 6>;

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
  static constexpr std::size_t kCacheLineBytes = 64;
  struct alignas(kCacheLineBytes) ThreadData
  {
    Matrix g = Matrix::Zero();
    Vector b = Vector::Zero();
    std::vector<SlotBlock> slotG;
    // The reflectors are formed down the columns of qrW and applied along the rows of qrZ and qrMask: each is
    // stored in the order it is walked. Stored by column, a row would take one cache line for each column, and
    // lines a whole column of maxRows values apart share a cache set.
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::ColMajor> qrW;
    Eigen::Matrix<double, Eigen::Dynamic, Dim + 1, Eigen::RowMajor> qrZ;
    Eigen::Matrix<double, Eigen::Dynamic, 6, Eigen::RowMajor> qrMask;
    std::vector<std::uint16_t> qrSlots;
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
  static int availableThreads() noexcept
  {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
  }
  ClusterWoodburySolver(std::size_t maxRows, std::size_t maxClusters, int threads = availableThreads())
      : order_(maxRows),
        starts_(maxClusters + 1),
        cursor_(maxClusters),
        threads_(static_cast<std::size_t>(std::max(1, threads))),
        slotIndex_(kSlotValues, kNoHit)
  {
    const auto capacity = std::min(maxRows, kSlotValues);
    result_.hit_slots.reserve(capacity);
    result_.hit_weights.reserve(capacity);
    result_.slot_G.reserve(capacity);
    for (auto & t : threads_) {
      t.slotG.resize(capacity);
      t.qrW.resize(static_cast<Eigen::Index>(maxRows), 3);
      t.qrZ.resize(static_cast<Eigen::Index>(maxRows), Dim + 1);
      t.qrMask.resize(static_cast<Eigen::Index>(maxRows), 6);
      t.qrSlots.reserve(capacity);
    }
  }

  const Equations & solve(const std::vector<Row> & rows, const std::vector<ClusterPlaneUncertainty> & planes)
  {
    prepare(rows, planes.size());
    const int requested = rows.size() >= 256 ? std::min(availableThreads(), static_cast<int>(threads_.size())) : 1;
    int used = 1;
    if (requested <= 1) {
      // No parallel region for one thread: the OpenMP runtime allocates a team even for that.
      reduceRange(rows, planes, 0, rows.size(), threads_[0]);
    } else {
#ifdef _OPENMP
#pragma omp parallel num_threads(requested) shared(used)
#endif
      {
        int tid = 0;
        int team = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        team = omp_get_num_threads();
#endif
        if (tid == 0)
          used = team;
        reduceRange(rows, planes, rows.size() * tid / team, rows.size() * (tid + 1) / team, threads_[tid]);
      }
    }
    lastTeamSize_ = used;
    const auto hits = result_.hit_slots.size();
    result_.G.setZero();
    result_.b.setZero();
    result_.slot_G.assign(hits, SlotBlock::Zero());
    for (int i = 0; i < used; ++i) {
      result_.G += threads_[i].g;
      result_.b += threads_[i].b;
      for (std::size_t hit = 0; hit < hits; ++hit)
        result_.slot_G[hit] += threads_[i].slotG[hit];
    }
    result_.G.template triangularView<Eigen::StrictlyUpper>() = result_.G.transpose();
    return result_;
  }

  int lastTeamSize() const noexcept { return lastTeamSize_; }

private:
  void prepare(const std::vector<Row> & rows, std::size_t count)
  {
    if (count > cursor_.size() || rows.size() > order_.size())
      throw std::length_error("cluster workspace capacity");
    for (auto slot : result_.hit_slots)
      slotIndex_[slot] = kNoHit;
    result_.hit_slots.clear();
    result_.hit_weights.clear();
    std::fill_n(starts_.begin(), count + 1, 0);
    for (const auto & row : rows) {
      if (row.cluster >= count || !(row.diagonalVariance > 0 && std::isfinite(row.diagonalVariance)) ||
          (row.slot != kNoAnchorSlot && row.slot >= kSlotValues))
        throw std::invalid_argument("invalid cluster association, keyframe slot or ray variance");
      ++starts_[row.cluster + 1];
      if (row.slot == kNoAnchorSlot)
        continue;
      auto & hit = slotIndex_[row.slot];
      if (hit == kNoHit) {
        hit = static_cast<std::uint16_t>(result_.hit_slots.size());
        result_.hit_slots.push_back(row.slot);
        result_.hit_weights.push_back(0);
      }
      const double weight = 1.0 / row.diagonalVariance;
      result_.hit_weights[hit] += weight;
    }
    const double total = std::accumulate(result_.hit_weights.begin(), result_.hit_weights.end(), 0.0);
    for (auto & weight : result_.hit_weights)
      weight /= total;
    std::partial_sum(starts_.begin(), starts_.begin() + count + 1, starts_.begin());
    std::copy_n(starts_.begin(), count, cursor_.begin());
    for (std::size_t i = 0; i < rows.size(); ++i)
      order_[cursor_[rows[i].cluster]++] = i;
  }

  void reduceRange(const std::vector<Row> & rows,
                   const std::vector<ClusterPlaneUncertainty> & planes,
                   std::size_t first,
                   std::size_t end,
                   ThreadData & t) const
  {
    t.g.setZero();
    t.b.setZero();
    for (std::size_t hit = 0; hit < result_.hit_slots.size(); ++hit)
      t.slotG[hit].setZero();
    // A cluster that starts before this share belongs to the previous thread.
    if (first < end && first != starts_[rows[order_[first]].cluster])
      first = starts_[rows[order_[first]].cluster + 1];
    while (first < end) {
      const auto cluster = rows[order_[first]].cluster;
      reduceCluster(rows, planes[cluster], first, starts_[cluster + 1], t);
      first = starts_[cluster + 1];
    }
  }

  // u = [1, e1.(p - centre), e2.(p - centre)]: the row's levers on the intercept and two tilts.
  static Eigen::Vector3d lever(const Row & row, const ClusterPlaneUncertainty & plane)
  {
    const Eigen::Vector3d d = row.point - plane.center;
    return {1, d.dot(plane.e1), d.dot(plane.e2)};
  }

  void reduceCluster(const std::vector<Row> & rows,
                     const ClusterPlaneUncertainty & plane,
                     std::size_t begin,
                     std::size_t end,
                     ThreadData & t) const
  {
    const Row & head = rows[order_[begin]];
    Net net;
    bool oneAnchor = true;
    if (end - begin == 1) {
      // The total variance of a single row is a scalar: nothing is added and taken away again.
      const Eigen::Vector3d u = lever(head, plane);
      const double total =
        head.diagonalVariance + plane.sigma_plane_sq + plane.c_e1 * u(1) * u(1) + plane.c_e2 * u(2) * u(2);
      net.g.template selfadjointView<Eigen::Lower>().rankUpdate(head.h, 1.0 / total);
      net.b = (head.residual / total) * head.h;
    } else {
      oneAnchor = reduceRows(rows, plane, begin, end, net, t);
    }
    t.g += net.g;
    t.b += net.b;
    if (oneAnchor && head.slot != kNoAnchorSlot) {
      SlotBlock block = net.g.template leftCols<6>();
      block.template topRows<6>().template triangularView<Eigen::StrictlyUpper>() =
        block.template topRows<6>().transpose();
      t.slotG[slotIndex_[head.slot]] += block;
    }
  }

  // Returns false if the rows hit different anchors; their blocks are then already added.
  bool reduceRows(const std::vector<Row> & rows,
                  const ClusterPlaneUncertainty & plane,
                  std::size_t begin,
                  std::size_t end,
                  Net & net,
                  ThreadData & t) const
  {
    const Eigen::Vector3d root{std::sqrt(plane.sigma_plane_sq), std::sqrt(plane.c_e1), std::sqrt(plane.c_e2)};
    Moments m;
    bool oneAnchor = true;
    for (std::size_t j = begin; j < end; ++j) {
      const Row & row = rows[order_[j]];
      const Eigen::Vector3d u = lever(row, plane);
      const double w = 1.0 / row.diagonalVariance;
      const Eigen::Vector3d wu = w * u;
      net.g.template selfadjointView<Eigen::Lower>().rankUpdate(row.h, w);
      net.b.noalias() += (w * row.residual) * row.h;
      m.s.template selfadjointView<Eigen::Lower>().rankUpdate(u, w);
      m.cross.template leftCols<Dim>().noalias() += wu * row.h.transpose();
      m.cross.col(Dim) += wu * row.residual;
      oneAnchor = oneAnchor && row.slot == rows[order_[begin]].slot;
    }
    if (plane.sigma_plane_sq * m.s(0, 0) + plane.c_e1 * m.s(1, 1) + plane.c_e2 * m.s(2, 2) <= kGramTraceLimit) {
      const Factor factor = gramFactor(root, m);
      const auto yh = factor.y.template leftCols<Dim>();
      net.g.template selfadjointView<Eigen::Lower>().rankUpdate(yh.transpose(), -1.0);
      net.b.noalias() -= yh.transpose() * factor.y.col(Dim);
      if (!oneAnchor)
        addAnchorBlocks(rows, plane, root, factor, begin, end, t);
    } else {
      net = Net{};
      reduceSquareRoot(rows, plane, root, begin, end, oneAnchor, net, t);
    }
    return oneAnchor;
  }

  static Factor gramFactor(const Eigen::Vector3d & root, const Moments & m)
  {
    Eigen::Matrix3d a = root.asDiagonal() * m.s * root.asDiagonal();
    a.diagonal().array() += 1;
    Factor f;
    f.l(0, 0) = std::sqrt(a(0, 0));
    f.l(1, 0) = a(1, 0) / f.l(0, 0);
    f.l(2, 0) = a(2, 0) / f.l(0, 0);
    f.l(1, 1) = std::sqrt(a(1, 1) - f.l(1, 0) * f.l(1, 0));
    f.l(2, 1) = (a(2, 1) - f.l(2, 0) * f.l(1, 0)) / f.l(1, 1);
    f.l(2, 2) = std::sqrt(a(2, 2) - f.l(2, 0) * f.l(2, 0) - f.l(2, 1) * f.l(2, 1));
    f.y = root.asDiagonal() * m.cross;
    f.y.row(0) /= f.l(0, 0);
    f.y.row(1) = (f.y.row(1) - f.l(1, 0) * f.y.row(0)) / f.l(1, 1);
    f.y.row(2) = (f.y.row(2) - f.l(2, 0) * f.y.row(0) - f.l(2, 1) * f.y.row(1)) / f.l(2, 2);
    return f;
  }

  // Rank-revealing Householder QR on well-scaled geometry D^-1/2 U ordered by whitened column norm,
  // keeping reflectors in qrW's lower trapezoid and returning unpermuted R * diag(root) (rank x 3).
  static int householderFactorU(ThreadData & t,
                                const Eigen::Vector3d & root,
                                Eigen::Index m,
                                std::array<double, 3> & taus,
                                std::array<double, 3> & rDiag,
                                Eigen::Matrix3d & outB)
  {
    auto w = t.qrW.topRows(m);
    const double tol = kRankRoundoffFactor * std::numeric_limits<double>::epsilon() * w.norm();
    std::array<int, 3> perm{0, 1, 2};
    taus.fill(0.0);
    rDiag.fill(0.0);
    int rank = 0;
    const int limit = static_cast<int>(std::min<Eigen::Index>(m, 3));
    for (int k = 0; k < limit; ++k) {
      int best = k;
      double bestWhitened = -1.0, bestUnscaled = -1.0;
      for (int j = k; j < 3; ++j) {
        const double unscaled = w.col(j).tail(m - k).norm();
        const double whitened = unscaled > tol ? unscaled * root(perm[j]) : 0.0;
        if (whitened > bestWhitened || (whitened == bestWhitened && unscaled > bestUnscaled)) {
          bestWhitened = whitened;
          bestUnscaled = unscaled;
          best = j;
        }
      }
      if (bestUnscaled <= tol)
        break;
      if (best != k) {
        w.col(k).swap(w.col(best));
        std::swap(perm[k], perm[best]);
      }
      auto v = w.col(k).tail(m - k);
      const double nrm = v.norm();
      if (nrm <= tol)
        break;
      const double alpha = (v(0) >= 0.0 ? -1.0 : 1.0) * nrm;
      v(0) -= alpha;
      const double vSq = v.squaredNorm();
      taus[rank] = vSq > 0.0 ? 2.0 / vSq : 0.0;
      if (taus[rank] > 0.0) {
        for (int j = k + 1; j < 3; ++j) {
          const double projW = v.dot(w.col(j).tail(m - k));
          w.col(j).tail(m - k).noalias() -= (taus[rank] * projW) * v;
        }
        Eigen::Matrix<double, 1, Dim + 1> projZ = Eigen::Matrix<double, 1, Dim + 1>::Zero();
        for (Eigen::Index r = k; r < m; ++r)
          projZ.noalias() += t.qrW(r, k) * t.qrZ.row(r);
        for (Eigen::Index r = k; r < m; ++r)
          t.qrZ.row(r).noalias() -= (taus[rank] * t.qrW(r, k)) * projZ;
      }
      rDiag[rank] = alpha;
      ++rank;
    }
    outB.setZero();
    for (int j = 0; j < 3; ++j) {
      for (int r = 0; r < std::min(rank, j + 1); ++r)
        outB(r, perm[j]) = (r == j ? rDiag[r] : w(r, j)) * root(perm[j]);
    }
    return rank;
  }

  // Column-scaled one-sided Jacobi SVD on B (rows >= rank are zero, so fixed 3D ops allocate nothing).
  static void oneSidedJacobi3x3(const Eigen::Matrix3d & bIn, int rank, Eigen::Matrix3d & outU, Eigen::Vector3d & outSig)
  {
    Eigen::Matrix3d m = bIn;
    for (int sweep = 0; sweep < kJacobiSweeps; ++sweep) {
      for (int p = 0; p < 3; ++p) {
        for (int q = p + 1; q < 3; ++q) {
          double np = m.col(p).norm(), nq = m.col(q).norm();
          if (np == 0.0 || nq == 0.0)
            continue;
          if (np < nq) {
            m.col(p).swap(m.col(q));
            std::swap(np, nq);
          }
          const double dot = m.col(p).dot(m.col(q));
          if (std::abs(dot) <= kJacobiOrthoEps * np * nq)
            continue;
          const double rho = np / nq;
          const double gamma = (m.col(p) / np).dot(m.col(q) / nq);
          const double zeta = (1.0 / rho - rho) / (2.0 * gamma);
          const double tRot = std::copysign(1.0 / (std::abs(zeta) + std::hypot(1.0, zeta)), zeta);
          const double cs = 1.0 / std::hypot(1.0, tRot), sn = cs * tRot;
          const Eigen::Vector3d cp = m.col(p), cq = m.col(q);
          m.col(p) = cs * cp - sn * cq;
          m.col(q) = sn * cp + cs * cq;
        }
      }
    }
    std::array<int, 3> order{0, 1, 2};
    std::sort(order.begin(), order.end(), [&](int a, int b) { return m.col(a).norm() > m.col(b).norm(); });
    outU.setZero();
    outSig.setZero();
    int filled = 0;
    for (int idx : order) {
      const double colNorm = m.col(idx).norm();
      if (filled >= rank || colNorm == 0.0)
        continue;
      Eigen::Vector3d u = m.col(idx) / colNorm;
      for (int k = 0; k < filled; ++k)
        u -= outU.col(k).dot(u) * outU.col(k);
      const double nrm = u.norm();
      if (nrm > kJacobiBasisMinNorm) {
        outU.col(filled) = u / nrm;
        outSig(filled) = colNorm * nrm;
        ++filled;
      }
    }
    for (int e = 0; e < rank && filled < rank; ++e) {
      Eigen::Vector3d u = Eigen::Vector3d::Unit(e);
      for (int k = 0; k < filled; ++k)
        u -= outU.col(k).dot(u) * outU.col(k);
      const double nrm = u.norm();
      if (nrm > kFallbackBasisMinNorm)
        outU.col(filled++) = u / nrm;
    }
  }

  void reduceSquareRoot(const std::vector<Row> & rows,
                        const ClusterPlaneUncertainty & plane,
                        const Eigen::Vector3d & root,
                        std::size_t begin,
                        std::size_t end,
                        bool oneAnchor,
                        Net & net,
                        ThreadData & t) const
  {
    const auto m = static_cast<Eigen::Index>(end - begin);
    t.qrSlots.clear();
    for (Eigen::Index i = 0; i < m; ++i) {
      const Row & row = rows[order_[begin + static_cast<std::size_t>(i)]];
      const double scale = 1.0 / std::sqrt(row.diagonalVariance);
      t.qrW.row(i) = scale * lever(row, plane).transpose();
      t.qrZ.row(i).template head<Dim>() = scale * row.h.transpose();
      t.qrZ(i, Dim) = scale * row.residual;
      if (!oneAnchor && row.slot != kNoAnchorSlot &&
          std::find(t.qrSlots.begin(), t.qrSlots.end(), row.slot) == t.qrSlots.end())
        t.qrSlots.push_back(row.slot);
    }
    std::array<double, 3> taus{}, rDiag{};
    Eigen::Matrix3d bMat = Eigen::Matrix3d::Zero(), uMat = Eigen::Matrix3d::Zero();
    Eigen::Vector3d sig = Eigen::Vector3d::Zero(), invSqrt = Eigen::Vector3d::Zero();
    const int rank = householderFactorU(t, root, m, taus, rDiag, bMat);
    oneSidedJacobi3x3(bMat, rank, uMat, sig);
    Eigen::Matrix<double, 3, Dim + 1> zTop = Eigen::Matrix<double, 3, Dim + 1>::Zero();
    for (int r = 0; r < rank; ++r) {
      invSqrt(r) = 1.0 / std::hypot(1.0, sig(r));
      zTop.row(r) = t.qrZ.row(r);
    }
    const Eigen::Matrix<double, 3, Dim + 1> eTop = invSqrt.asDiagonal() * (uMat.transpose() * zTop);
    for (int r = 0; r < rank; ++r) {
      const Vector er = eTop.row(r).template head<Dim>().transpose();
      net.g.template selfadjointView<Eigen::Lower>().rankUpdate(er, 1.0);
      net.b.noalias() += eTop(r, Dim) * er;
    }
    for (Eigen::Index r = rank; r < m; ++r) {
      const Vector zr = t.qrZ.row(r).template head<Dim>().transpose();
      net.g.template selfadjointView<Eigen::Lower>().rankUpdate(zr, 1.0);
      net.b.noalias() += t.qrZ(r, Dim) * zr;
    }
    for (const auto slot : t.qrSlots)
      addSquareRootSlotBlock(rows, begin, m, rank, slot, taus, uMat, invSqrt, eTop.template leftCols<Dim>(), t);
  }

  void addSquareRootSlotBlock(const std::vector<Row> & rows,
                              std::size_t begin,
                              Eigen::Index m,
                              int rank,
                              std::uint16_t slot,
                              const std::array<double, 3> & taus,
                              const Eigen::Matrix3d & uMat,
                              const Eigen::Vector3d & invSqrt,
                              const Eigen::Matrix<double, 3, Dim> & eTopAll,
                              ThreadData & t) const
  {
    for (Eigen::Index i = 0; i < m; ++i) {
      const Row & row = rows[order_[begin + static_cast<std::size_t>(i)]];
      if (row.slot == slot)
        t.qrMask.row(i) = (1.0 / std::sqrt(row.diagonalVariance)) * row.h.template head<6>().transpose();
      else
        t.qrMask.row(i).setZero();
    }
    for (int k = 0; k < rank; ++k) {
      if (taus[k] > 0.0) {
        Eigen::Matrix<double, 1, 6> proj = Eigen::Matrix<double, 1, 6>::Zero();
        for (Eigen::Index r = k; r < m; ++r)
          proj.noalias() += t.qrW(r, k) * t.qrMask.row(r);
        for (Eigen::Index r = k; r < m; ++r)
          t.qrMask.row(r).noalias() -= (taus[k] * t.qrW(r, k)) * proj;
      }
    }
    Eigen::Matrix<double, 3, 6> maskTop = Eigen::Matrix<double, 3, 6>::Zero();
    for (int r = 0; r < rank; ++r)
      maskTop.row(r) = t.qrMask.row(r);
    const Eigen::Matrix<double, 3, 6> mTop = invSqrt.asDiagonal() * (uMat.transpose() * maskTop);
    auto & slotBlock = t.slotG[slotIndex_[slot]];
    slotBlock.noalias() += eTopAll.transpose() * mTop;
    for (Eigen::Index r = rank; r < m; ++r)
      slotBlock.noalias() += t.qrZ.row(r).template head<Dim>().transpose() * t.qrMask.row(r);
  }

  // Row i of R^-1 H is (h_i - y_h^T l^-1 C^1/2 u_i)^T / d_i; with the pose part of h_i it is
  // the row's share of H^T R^-1 E_r H_pose for its own anchor r.
  void addAnchorBlocks(const std::vector<Row> & rows,
                       const ClusterPlaneUncertainty & plane,
                       const Eigen::Vector3d & root,
                       const Factor & factor,
                       std::size_t begin,
                       std::size_t end,
                       ThreadData & t) const
  {
    for (std::size_t j = begin; j < end; ++j) {
      const Row & row = rows[order_[j]];
      if (row.slot == kNoAnchorSlot)
        continue;
      const Eigen::Vector3d q =
        factor.l.template triangularView<Eigen::Lower>().solve(root.cwiseProduct(lever(row, plane)));
      const Vector weighted = (row.h - factor.y.template leftCols<Dim>().transpose() * q) / row.diagonalVariance;
      t.slotG[slotIndex_[row.slot]].noalias() += weighted * row.h.template head<6>().transpose();
    }
  }

  std::vector<std::size_t> order_, starts_, cursor_;
  std::vector<ThreadData> threads_;
  std::vector<std::uint16_t> slotIndex_;
  Equations result_;
  int lastTeamSize_ = 0;
};

template<int ActiveDim, int LiveDim = fe_export_v2::kLiveUpdateDim>
using ClusterLiveActiveBlock = Eigen::Matrix<double, LiveDim, ActiveDim>;
using ClusterLivePoseBlock = ClusterLiveActiveBlock<6>;
using ClusterLiveBlock = fe_export_v2::SkfPackedUpperStorage::Matrix18d;
// The collective anchor of one frame, the weighted mean of the keyframes it hits carried to the
// frame's pose: its covariance with a live state of LiveDim coordinates, and its own.
template<int LiveDim = fe_export_v2::kLiveUpdateDim>
struct CollectiveAnchorBlocks
{
  ClusterLiveActiveBlock<6, LiveDim> liveAnchor = ClusterLiveActiveBlock<6, LiveDim>::Zero();
  fe_export_v2::Matrix6d anchor = fe_export_v2::Matrix6d::Zero();
};

// The keyframes one frame hits, in the order of its equations' hit_slots, for a caller that holds
// their blocks itself: gamma[r] carries the error of keyframe r to the frame's pose, liveAnchor is
// the covariance of the live state with the keyframes (live x 6 k) and anchor that of the keyframes
// among themselves (6 k x 6 k).
struct HitKeyframePrior
{
  std::vector<fe_export_v2::Matrix6d> gamma;
  Eigen::MatrixXd liveAnchor;
  Eigen::MatrixXd anchor;
};

// crossOf(r) is the covariance of the live state with hit keyframe r (LiveDim x 6), pairOf(r, s)
// that of hit keyframes r and s.
template<int LiveDim, int ActiveDim, typename CrossOf, typename PairOf>
CollectiveAnchorBlocks<LiveDim> reduceCollectiveAnchor(const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                                       const std::vector<fe_export_v2::Matrix6d> & gamma,
                                                       const CrossOf & crossOf,
                                                       const PairOf & pairOf)
{
  CollectiveAnchorBlocks<LiveDim> blocks;
  for (std::size_t r = 0; r < gamma.size(); ++r) {
    const fe_export_v2::Matrix6d transform = eq.hit_weights[r] * gamma[r];
    blocks.liveAnchor.noalias() += crossOf(r) * transform.transpose();
    blocks.anchor.noalias() += transform * pairOf(r, r) * transform.transpose();
    for (std::size_t s = 0; s < r; ++s) {
      const fe_export_v2::Matrix6d pair = transform * pairOf(r, s) * gamma[s].transpose() * eq.hit_weights[s];
      blocks.anchor += pair + pair.transpose();
    }
  }
  blocks.anchor = (0.5 * (blocks.anchor + blocks.anchor.transpose())).eval();
  return blocks;
}

// Both blocks are zero for a frame matched to the fixed prior map only.
template<int ActiveDim>
CollectiveAnchorBlocks<> computeCollectiveAnchorBlocks(const fe_export_v2::SkfPackedUpperStorage & storage,
                                                       const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                                       const std::vector<fe_export_v2::Matrix6d> & gamma)
{
  if (eq.hit_weights.size() != eq.hit_slots.size() || gamma.size() != eq.hit_slots.size() ||
      storage.pLl().rows() < fe_export_v2::kLiveUpdateDim)
    throw std::invalid_argument("collective anchor dimensions");
  double sum = 0;
  for (std::size_t r = 0; r < gamma.size(); ++r) {
    const double w = eq.hit_weights[r];
    if (!storage.isSlotActive(eq.hit_slots[r]) || !(w >= 0) || !gamma[r].allFinite())
      throw std::invalid_argument("invalid anchor");
    sum += w;
  }
  constexpr double kWeightSumTolerance = 1e-9;
  if (!gamma.empty() && std::abs(sum - 1.0) > kWeightSumTolerance)
    throw std::invalid_argument("anchor weights must sum to one");
  return reduceCollectiveAnchor<fe_export_v2::kLiveUpdateDim>(
    eq,
    gamma,
    [&](std::size_t r) {
      const auto col = fe_export_v2::SkfPackedUpperStorage::poseOffset(eq.hit_slots[r]);
      return storage.pLb().block<fe_export_v2::kLiveUpdateDim, 6>(0, col);
    },
    [&](std::size_t r, std::size_t s) { return storage.getBbBlock(eq.hit_slots[r], eq.hit_slots[s]); });
}

// Workspace of the anchor below: the hit keyframes' weighted transforms side by side (6 x 6 k) and their product
// with the keyframes' covariance. It keeps its widest size, so a caller that keeps it allocates only for a frame
// that hits more keyframes than any before it.
struct CollectiveAnchorScratch
{
  Eigen::Matrix<double, 6, Eigen::Dynamic> transform, product;
};

// The same anchor from blocks the caller holds, which lie side by side: with T = [w_0 gamma_0 ... w_k-1 gamma_k-1]
// it is liveAnchor T^T and T anchor T^T, two matrix products in place of a product for each pair of keyframes.
// prior.anchor is read whole and is symmetric. transport is applied to the live rows first: the caller's live
// tangent may have moved since the blocks were read.
template<int ActiveDim, int LiveDim>
CollectiveAnchorBlocks<LiveDim> computeCollectiveAnchorBlocks(const HitKeyframePrior & prior,
                                                              const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                                              const Eigen::Matrix<double, LiveDim, LiveDim> & transport,
                                                              CollectiveAnchorScratch & scratch)
{
  const auto cols = 6 * static_cast<Eigen::Index>(prior.gamma.size());
  CollectiveAnchorBlocks<LiveDim> blocks;
  if (prior.gamma.size() == 1) {
    // One keyframe: the blocks have a fixed size and need no workspace.
    const fe_export_v2::Matrix6d transform = eq.hit_weights[0] * prior.gamma[0];
    blocks.liveAnchor.noalias() = prior.liveAnchor.block<LiveDim, 6>(0, 0) * transform.transpose();
    blocks.anchor.noalias() = transform * prior.anchor.block<6, 6>(0, 0) * transform.transpose();
  } else if (cols > 0) {
    if (scratch.transform.cols() < cols) {
      scratch.transform.resize(6, cols);
      scratch.product.resize(6, cols);
    }
    auto transform = scratch.transform.leftCols(cols);
    auto product = scratch.product.leftCols(cols);
    for (std::size_t r = 0; r < prior.gamma.size(); ++r)
      transform.middleCols<6>(6 * static_cast<Eigen::Index>(r)) = eq.hit_weights[r] * prior.gamma[r];
    product.noalias() = transform * prior.anchor;
    blocks.anchor.noalias() = product * transform.transpose();
    blocks.liveAnchor.noalias() = prior.liveAnchor * transform.transpose();
  }
  blocks.anchor = (0.5 * (blocks.anchor + blocks.anchor.transpose())).eval();
  blocks.liveAnchor = (transport * blocks.liveAnchor).eval();
  return blocks;
}

// The names keep the companion's 18 live coordinates; a filter with more uses the same blocks at
// its own LiveDim. resetGain is reset * kActive; wAnchor is scratch of the posterior.
template<int ActiveDim, int LiveDim = fe_export_v2::kLiveUpdateDim>
struct CollectiveSkfUpdate
{
  ClusterLiveActiveBlock<ActiveDim, LiveDim> L, kActive, resetGain;
  Eigen::Matrix<double, LiveDim, 1> kh;
  Eigen::Matrix<double, LiveDim, LiveDim> aTop18, qKTop18;
  Eigen::Matrix<double, LiveDim, Eigen::Dynamic> wTop18, wAnchor;
};

// The rows observe the first ActiveDim live coordinates: the pose, and with ActiveDim == 12 the
// six coordinates after it (the online extrinsics of a filter that estimates them). Only the pose
// has anchors. The gain K = L H^T R^-1 comes from the collective anchor, the weighted mean of the
// hit keyframes. rotConsiderKeep, when given, is what a parked frame keeps of the rotation
// correction (the heading projector of the roll and pitch consider step). It multiplies the
// rotation rows of L, so the gain and everything closed from it describe the projected update.
template<int ActiveDim, int LiveDim, typename Derived>
void solveCollectiveGain(const Eigen::MatrixBase<Derived> & pLl,
                         const CollectiveAnchorBlocks<LiveDim> & blocks,
                         const SaturatedLidarNormalEquations<ActiveDim> & eq,
                         const Eigen::Matrix3d * rotConsiderKeep,
                         CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
{
  using Active = Eigen::Matrix<double, ActiveDim, ActiveDim>;
  // Covariance of the live state with the observed coordinates relative to the collective anchor.
  ClusterLiveActiveBlock<ActiveDim, LiveDim> cross = pLl.template block<LiveDim, ActiveDim>(0, 0);
  cross.template leftCols<6>() -= blocks.liveAnchor;
  Active rel = cross.template topRows<ActiveDim>();
  rel.template topRows<6>() -= blocks.liveAnchor.template topRows<ActiveDim>().transpose();
  rel.template topLeftCorner<6, 6>() += blocks.anchor;
  const Active system = Active::Identity() + rel * eq.G;
  out.L = system.partialPivLu().solve(cross.transpose()).transpose();
  if (rotConsiderKeep != nullptr)
    out.L.template middleRows<3>(3) = (*rotConsiderKeep * out.L.template middleRows<3>(3)).eval();
  out.kh.noalias() = out.L * eq.b;
  out.kActive.noalias() = out.L * eq.G;
}

// The witness of that gain once the live tangent is reset: exact for the gain and for the anchor
// of each row. Row i of keyframe r observes its error through -h_pose_i^T gamma_r, hence
// K H_r = -L slot_G[r] gamma_r. wTop18 keeps its allocation while the number of hit keyframes
// stays the same.
template<int ActiveDim, int LiveDim>
void closeCollectiveWitness(const SaturatedLidarNormalEquations<ActiveDim> & eq,
                            const std::vector<fe_export_v2::Matrix6d> & gamma,
                            const Eigen::Matrix<double, LiveDim, LiveDim> & reset,
                            CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
{
  if (eq.slot_G.size() != gamma.size())
    throw std::invalid_argument("collective anchor dimensions");
  out.resetGain.noalias() = reset * out.kActive;
  const ClusterLiveActiveBlock<ActiveDim, LiveDim> resetL = reset * out.L;
  out.aTop18 = reset;
  out.aTop18.template leftCols<ActiveDim>() -= out.resetGain;
  out.wTop18.resize(LiveDim, fe_export_v2::SkfPackedUpperStorage::poseOffset(gamma.size()));
  for (std::size_t r = 0; r < gamma.size(); ++r)
    out.wTop18.template middleCols<6>(fe_export_v2::SkfPackedUpperStorage::poseOffset(r)).noalias() =
      -resetL * eq.slot_G[r] * gamma[r];
  out.qKTop18.noalias() = out.resetGain * resetL.transpose();
}

// The live covariance after the update, in Joseph form, from the prior the gain was solved
// against: A P A^T - M - M^T + W P_HH W^T + Q_K with M = A P_LH W^T. liveAnchor (LiveDim x 6 k)
// and anchor (6 k x 6 k) are the hit keyframes' blocks in the order of the update's columns.
template<int ActiveDim, int LiveDim, typename Derived, typename Cross>
Eigen::Matrix<double, LiveDim, LiveDim> collectivePosterior(const Eigen::MatrixBase<Derived> & pLl,
                                                            const Eigen::MatrixBase<Cross> & liveAnchor,
                                                            const Eigen::MatrixXd & anchor,
                                                            CollectiveSkfUpdate<ActiveDim, LiveDim> & update)
{
  Eigen::Matrix<double, LiveDim, LiveDim> post = update.aTop18 * pLl * update.aTop18.transpose() + update.qKTop18;
  if (update.wTop18.cols() > 0) {
    update.wAnchor.noalias() = update.wTop18 * anchor;
    const Eigen::Matrix<double, LiveDim, LiveDim> cross = update.aTop18 * liveAnchor * update.wTop18.transpose();
    post.noalias() += update.wAnchor * update.wTop18.transpose();
    post -= cross + cross.transpose();
  }
  return 0.5 * (post + post.transpose());
}

template<int ActiveDim>
void solveCollectivePushThroughSkf(const fe_export_v2::SkfPackedUpperStorage & storage,
                                   const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                   const std::vector<fe_export_v2::Matrix6d> & gamma,
                                   CollectiveSkfUpdate<ActiveDim> & out,
                                   const ClusterLiveBlock & reset = ClusterLiveBlock::Identity(),
                                   const Eigen::Matrix3d * rotConsiderKeep = nullptr)
{
  if (eq.slot_G.size() != gamma.size())
    throw std::invalid_argument("collective anchor dimensions");
  solveCollectiveGain(storage.pLl(), computeCollectiveAnchorBlocks(storage, eq, gamma), eq, rotConsiderKeep, out);
  closeCollectiveWitness(eq, gamma, reset, out);
}

template<int ActiveDim>
CollectiveSkfUpdate<ActiveDim>
solveCollectivePushThroughSkf(const fe_export_v2::SkfPackedUpperStorage & storage,
                              const SaturatedLidarNormalEquations<ActiveDim> & eq,
                              const std::vector<fe_export_v2::Matrix6d> & gamma,
                              const ClusterLiveBlock & reset = ClusterLiveBlock::Identity(),
                              const Eigen::Matrix3d * rotConsiderKeep = nullptr)
{
  CollectiveSkfUpdate<ActiveDim> out;
  solveCollectivePushThroughSkf(storage, eq, gamma, out, reset, rotConsiderKeep);
  return out;
}

struct GravityAlignModel
{
  Eigen::Vector3d hBody;
  using Jacobian = Eigen::Matrix<double, 3, fe_export_v2::kLiveUpdateDim>;
  Jacobian H = Jacobian::Zero();
};

inline GravityAlignModel evaluateStationaryGravityAlignModel(const Eigen::Matrix3d & bodyToWorld,
                                                             const Eigen::Vector3d & worldUp)
{
  GravityAlignModel model;
  model.hBody.noalias() = bodyToWorld.transpose() * worldUp;
  const auto & u = model.hBody;
  model.H.block<3, 3>(0, 3) << 0, -u.z(), u.y(), u.z(), 0, -u.x(), -u.y(), u.x(), 0;
  return model;
}
}  // namespace lio_slam_core
