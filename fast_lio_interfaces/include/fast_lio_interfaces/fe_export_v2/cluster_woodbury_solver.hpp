#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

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
#include <optional>
#include <stdexcept>
#include <vector>

namespace lio_slam_core
{
template<int Dim>
struct ClusterLidarRow
{
  Eigen::Matrix<double, Dim, 1> h = Eigen::Matrix<double, Dim, 1>::Zero();
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  // Optional gyro deskew lever (S(t_i) q_{I,i}) x (R_T^T n_i) in the scan-end body frame, without the
  // folded body translation R_T^T (p(t_i) - p(T)). Falls back to h.segment<3>(3) when absent.
  std::optional<Eigen::Vector3d> opticalLever;
  double residual = 0;
  double diagonalVariance = 0;
  std::size_t cluster = 0;
  // Storage slot of the keyframe that wrote the matched map point.
  std::uint16_t slot = kNoAnchorSlot;
  double time = 0.0;  // seconds from scan start
};

// Responses in the unwhitened score b = H^T R^-1 r. The velocity columns come
// from the signed displacement (t_i - T) dv of each point, in world coordinates.
template<int Dim>
struct DeskewScore
{
  using Square = Eigen::Matrix<double, Dim, Dim>;
  Square noise = Square::Zero();
  Square tail_noise = Square::Zero();
  Eigen::Matrix<double, Dim, 3> velocity = Eigen::Matrix<double, Dim, 3>::Zero();
};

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
        weights_(maxRows),
        threads_(static_cast<std::size_t>(std::max(1, threads))),
        slotIndex_(kSlotValues, kNoHit)
  {
    const auto capacity = std::min(maxRows, kSlotValues);
    result_.hit_slots.reserve(capacity);
    result_.slot_G.reserve(capacity);
    for (auto & t : threads_) {
      t.slotG.resize(capacity);
      t.qrW.resize(static_cast<Eigen::Index>(maxRows), 3);
      t.qrZ.resize(static_cast<Eigen::Index>(maxRows), Dim + 1);
    }
  }

  Equations & solve(const std::vector<Row> & rows, const std::vector<ClusterPlaneUncertainty> & planes)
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

  // w_i is column i of H^T R^-1, including plane correlations. At noise time u
  // only rows acquired by u contain its gyro increment. The backward displacement
  // from acceleration has kernel (u-t_i)n_i. The gyro kernel is constant between
  // row times and the acceleration kernel affine, so their Gram integrals are exact.
  // q I dominates every rotation of a sensor PSD with maximum eigenvalue q.
  DeskewScore<Dim> deskewScore(const std::vector<Row> & rows,
                               double duration,
                               double gyro_psd,
                               double accel_psd,
                               double tail_start = std::numeric_limits<double>::infinity())
  {
    using Response = Eigen::Matrix<double, Dim, 3>;
    const auto end = order_.begin() + rows.size();
    std::sort(order_.begin(), end, [&](std::size_t a, std::size_t b) {
      return rows[a].time != rows[b].time ? rows[a].time < rows[b].time : a < b;
    });
    DeskewScore<Dim> out;
    Response gyro = Response::Zero(), normals = Response::Zero(), acceleration = Response::Zero();
    double elapsed = 0.0;
    const auto integrate = [&](double time) {
      const double dt = time - elapsed;
      if (dt > 0.0) {
        const Response midpoint = acceleration + 0.5 * dt * normals;
        typename DeskewScore<Dim>::Square gram = (dt * gyro_psd) * gyro * gyro.transpose();
        gram.noalias() += (dt * accel_psd) * midpoint * midpoint.transpose();
        gram.noalias() += (dt * dt * dt * accel_psd / 12.0) * normals * normals.transpose();
        out.noise += gram;
        if (elapsed >= tail_start)
          out.tail_noise += gram;
        acceleration.noalias() += dt * normals;
        elapsed = time;
      }
    };
    for (auto it = order_.begin(); it != end; ++it) {
      const auto i = *it;
      const auto time = std::clamp(rows[i].time, 0.0, duration);
      if (elapsed < tail_start && tail_start < time)
        integrate(tail_start);
      integrate(time);
      // Prefer the acquisition optical lever (S(t_i) q_{I,i}) x (R_T^T n_i) when supplied, so a point
      // scanned near the end-of-scan body position during translation never collapses the gyro lever arm.
      const Eigen::Vector3d gyroLever =
        rows[i].opticalLever.has_value() ? *rows[i].opticalLever : Eigen::Vector3d(rows[i].h.template segment<3>(3));
      gyro.noalias() += weights_[i] * gyroLever.transpose();
      normals.noalias() += weights_[i] * rows[i].h.template head<3>().transpose();
    }
    if (elapsed < tail_start && tail_start < duration)
      integrate(tail_start);
    integrate(duration);
    out.velocity = -acceleration;
    return out;
  }

private:
  void prepare(const std::vector<Row> & rows, std::size_t count)
  {
    if (count > cursor_.size() || rows.size() > order_.size())
      throw std::length_error("cluster workspace capacity");
    for (auto slot : result_.hit_slots)
      slotIndex_[slot] = kNoHit;
    result_.hit_slots.clear();
    std::fill_n(starts_.begin(), count + 1, 0);
    for (const auto & row : rows) {
      if (row.cluster >= count || !(row.diagonalVariance > 0 && std::isfinite(row.diagonalVariance)) ||
          (row.slot != kNoAnchorSlot && row.slot >= kSlotValues))
        throw std::invalid_argument("invalid cluster association, keyframe slot or ray variance");
      ++starts_[row.cluster + 1];
      if (row.slot == kNoAnchorSlot || slotIndex_[row.slot] != kNoHit)
        continue;
      slotIndex_[row.slot] = 0;
      result_.hit_slots.push_back(row.slot);
    }
    // The hit keyframes in slot order, whichever row met each first: the blocks of two solves over one set of
    // keyframes then line up, and a caller can keep what it read for that set.
    std::sort(result_.hit_slots.begin(), result_.hit_slots.end());
    for (std::size_t hit = 0; hit < result_.hit_slots.size(); ++hit)
      slotIndex_[result_.hit_slots[hit]] = static_cast<std::uint16_t>(hit);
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
      weights_[order_[begin]] = head.h / total;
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
      addAnchorBlocks(rows, plane, root, factor, begin, end, t, oneAnchor);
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
    // A sweep that neither swaps nor rotates leaves the columns as it found them, and every later sweep would
    // repeat it: the sweeps end there, with the columns all of them would end with.
    bool changed = true;
    for (int sweep = 0; sweep < kJacobiSweeps && changed; ++sweep) {
      changed = false;
      for (int p = 0; p < 3; ++p) {
        for (int q = p + 1; q < 3; ++q) {
          double np = m.col(p).norm(), nq = m.col(q).norm();
          if (np == 0.0 || nq == 0.0)
            continue;
          if (np < nq) {
            m.col(p).swap(m.col(q));
            std::swap(np, nq);
            changed = true;
          }
          const double dot = m.col(p).dot(m.col(q));
          if (std::abs(dot) <= kJacobiOrthoEps * np * nq)
            continue;
          changed = true;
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

  // With O the reflectors' product, Z = O^T D^-1/2 [H r] and B = U_s S V^T: R^-1 = D^-1/2 O L O^T D^-1/2 with
  // L = diag(U_s (I + S^2)^-1 U_s^T, I) on the factor's head rows and the rows after them.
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
    for (Eigen::Index i = 0; i < m; ++i) {
      const Row & row = rows[order_[begin + static_cast<std::size_t>(i)]];
      const double scale = 1.0 / std::sqrt(row.diagonalVariance);
      t.qrW.row(i) = scale * lever(row, plane).transpose();
      t.qrZ.row(i).template head<Dim>() = scale * row.h.transpose();
      t.qrZ(i, Dim) = scale * row.residual;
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
    addSquareRootAnchorBlocks(rows, begin, m, rank, taus, uMat, invSqrt, eTop.template leftCols<Dim>(), t, oneAnchor);
  }

  // The rows of R^-1 H = D^-1/2 O L Z for a cluster whose rows hit different anchors: L Z in place of Z's H
  // columns, the reflectors applied back once in the reverse of their order, and each row's share
  // (R^-1 H)_i^T h_pose_i added to its own anchor. One pass over the cluster, however many anchors it mixes.
  void addSquareRootAnchorBlocks(const std::vector<Row> & rows,
                                 std::size_t begin,
                                 Eigen::Index m,
                                 int rank,
                                 const std::array<double, 3> & taus,
                                 const Eigen::Matrix3d & uMat,
                                 const Eigen::Vector3d & invSqrt,
                                 const Eigen::Matrix<double, 3, Dim> & eTop,
                                 ThreadData & t,
                                 bool oneAnchor) const
  {
    const Eigen::Matrix<double, 3, Dim> head = uMat * (invSqrt.asDiagonal() * eTop);
    for (int r = 0; r < rank; ++r)
      t.qrZ.row(r).template head<Dim>() = head.row(r);
    for (int k = rank - 1; k >= 0; --k) {
      if (taus[k] > 0.0) {
        Eigen::Matrix<double, 1, Dim> proj = Eigen::Matrix<double, 1, Dim>::Zero();
        for (Eigen::Index r = k; r < m; ++r)
          proj.noalias() += t.qrW(r, k) * t.qrZ.row(r).template head<Dim>();
        for (Eigen::Index r = k; r < m; ++r)
          t.qrZ.row(r).template head<Dim>().noalias() -= (taus[k] * t.qrW(r, k)) * proj;
      }
    }
    for (Eigen::Index i = 0; i < m; ++i) {
      const Row & row = rows[order_[begin + static_cast<std::size_t>(i)]];
      const Vector weighted = t.qrZ.row(i).template head<Dim>().transpose() / std::sqrt(row.diagonalVariance);
      weights_[order_[begin + static_cast<std::size_t>(i)]] = weighted;
      if (!oneAnchor && row.slot != kNoAnchorSlot)
        t.slotG[slotIndex_[row.slot]].noalias() += weighted * row.h.template head<6>().transpose();
    }
  }

  // Row i of R^-1 H is (h_i - y_h^T l^-1 C^1/2 u_i)^T / d_i; with the pose part of h_i it is
  // the row's share of H^T R^-1 E_r H_pose for its own anchor r.
  void addAnchorBlocks(const std::vector<Row> & rows,
                       const ClusterPlaneUncertainty & plane,
                       const Eigen::Vector3d & root,
                       const Factor & factor,
                       std::size_t begin,
                       std::size_t end,
                       ThreadData & t,
                       bool oneAnchor) const
  {
    for (std::size_t j = begin; j < end; ++j) {
      const Row & row = rows[order_[j]];
      const Eigen::Vector3d q =
        factor.l.template triangularView<Eigen::Lower>().solve(root.cwiseProduct(lever(row, plane)));
      const Vector weighted = (row.h - factor.y.template leftCols<Dim>().transpose() * q) / row.diagonalVariance;
      weights_[order_[j]] = weighted;
      if (!oneAnchor && row.slot != kNoAnchorSlot)
        t.slotG[slotIndex_[row.slot]].noalias() += weighted * row.h.template head<6>().transpose();
    }
  }

  std::vector<std::size_t> order_, starts_, cursor_;
  mutable std::vector<Vector> weights_;  // one disjoint write per input row in the cluster reduction
  std::vector<ThreadData> threads_;
  std::vector<std::uint16_t> slotIndex_;
  Equations result_;
  int lastTeamSize_ = 0;
};

template<int ActiveDim, int LiveDim = fe_export_v2::kLiveUpdateDim>
using ClusterLiveActiveBlock = Eigen::Matrix<double, LiveDim, ActiveDim>;
using ClusterLiveBlock = fe_export_v2::SkfPackedUpperStorage::Matrix18d;

struct LidarDeskewUpdate
{
  using Cov = Eigen::Matrix<double, 23, 23>;
  using ScoreCov = Eigen::Matrix<double, 12, 12>;
  Cov process = Cov::Zero();              // current scan, in the propagated tangent
  Cov window_increment = Cov::Zero();     // final reset tangent, populated only at closure
  Cov shared_feedback_cov = Cov::Zero();  // gain * sharedNoise * gain^T in the final reset tangent
  ScoreCov independent = ScoreCov::Zero(), shared = ScoreCov::Zero();
  ScoreCov tail_shared = ScoreCov::Zero();
  double tail_start = 0;
  Eigen::Matrix<double, 12, 3> velocity = Eigen::Matrix<double, 12, 3>::Zero();
  double duration = 0, gyro_psd = 0, accel_psd = 0;
  bool closed = false, has_shared = false;
  const Eigen::Matrix<double, 23, 13> * live_calibration = nullptr;
  double lidar_theta_scale = 1.0;
  bool lidar_theta_reacquire_pending = false;
  bool reset_live_decouple_pending = false;
  bool pre_step_decoupled_live = false;
  // Optional per-point world displacement p_world(t_i) - p_world(T) indexed by downsampled point index,
  // and the predicted scan-end rotation R_0 under which the cloud was deskewed (p' = q + R_0^T delta_p).
  const std::vector<Eigen::Vector3d> * point_world_displacement = nullptr;
  Eigen::Matrix3d deskew_rot_end = Eigen::Matrix3d::Identity();
  bool has_deskew_rot_end = false;
  bool calibration_unavailable = false;

  // Sample i occupies weight b_i(t) in the held input, m_i = integral b_i.
  // Matrix Cauchy-Schwarz bounds its row Gram by
  // m_i lambda_max(Sigma_i) integral b_i(t) F(t)F(t)' dt. Since the weights
  // sum to one, their largest such density bounds every signed score kernel.
  void raiseEffectiveSamplePsd(const Eigen::Vector3d & gyr_psd_floor, const Eigen::Vector3d & acc_psd_floor)
  {
    gyro_psd = std::max(gyro_psd, gyr_psd_floor.maxCoeff());
    accel_psd = std::max(accel_psd, acc_psd_floor.maxCoeff());
  }
};

// The keyframes one frame hits, in the order of its equations' hit_slots, for a caller that holds
// their blocks itself: gamma[r] carries the error of keyframe r to the frame's pose, liveAnchor is
// the covariance of the live state with the keyframes (live x 6 k) and anchor that of the keyframes
// among themselves (6 k x 6 k). Of anchor the 6 x 6 blocks on and above the diagonal are read; a caller
// need not fill the others.
struct HitKeyframePrior
{
  std::vector<fe_export_v2::Matrix6d> gamma;
  Eigen::MatrixXd liveAnchor;
  Eigen::MatrixXd anchor;
  // A calibration Theta that moves the frame's rows and the keyframes' map alike, considered and not estimated
  // (Schmidt): its covariance thetaCov (dTheta x dTheta; empty: none), the live state's sensitivity to it
  // liveTheta (live x dTheta, in the prior's tangent), the frame's own pose-equivalent sensitivity poseTheta
  // (6 x dTheta, on the observed pose) and the hit keyframes' anchorTheta (6 k x dTheta, in gamma's order).
  Eigen::MatrixXd thetaCov;
  Eigen::MatrixXd liveTheta;
  Eigen::MatrixXd poseTheta;
  Eigen::MatrixXd anchorTheta;
  // Cross-covariance Cov(e_anchor, xi) of each hit keyframe with the 3D Gauss-Markov gait bias (6 k x 3),
  // carried through the LiDAR gain back into the live state's gait cross-covariance.
  Eigen::Matrix<double, Eigen::Dynamic, fe_export_v2::kGaitBiasDim> anchorXi;
  // True when at least one hit anchor predates the current export epoch.
  bool hasPreEpochAnchor = false;
  // True only on the single scan in an export epoch that decouples the live state's post-reset covariance
  // from pre-epoch anchors (or LiDAR calibration reacquire) when not already doubled earlier in the epoch.
  bool needsLivePreEpochDecoupling = false;
  LidarDeskewUpdate * deskew = nullptr;

  void prepareAnchorBlocks(Eigen::Index live_rows, Eigen::Index cols)
  {
    if (liveAnchor.rows() != live_rows || liveAnchor.cols() < cols)
      liveAnchor.resize(live_rows, cols);
    liveAnchor.leftCols(cols).setZero();
    if (anchor.cols() < cols)
      anchor.resize(cols, cols);
  }
  void prepareAnchorSensitivity(Eigen::Index rows, Eigen::Index parameters)
  {
    if (anchorTheta.cols() != parameters || anchorTheta.rows() < rows)
      anchorTheta.resize(rows, parameters);
  }
  void prepareAnchorXi(Eigen::Index rows)
  {
    if (anchorXi.rows() < rows)
      anchorXi.resize(rows, fe_export_v2::kGaitBiasDim);
    anchorXi.topRows(rows).setZero();
  }

  // No companion loan. Only independently surveyed rows have known zero
  // map sensitivity. The locally transported 7D live response survives a
  // missing loan, but an arbitrary covariance reset can make it unknown.
  bool useUnborrowedCalibration(bool external_map)
  {
    if (!deskew)
      return false;
    if (!external_map || !deskew->live_calibration) {
      deskew->calibration_unavailable = true;
      return false;
    }
    liveTheta = *deskew->live_calibration;
    return true;
  }
};

// A frame's rows as one statistic of unit noise. The rows observe y = H x - sum_r E_r H_pose gamma_r kappa_r + v
// with Cov(v) = R, x the first ActiveDim live coordinates and kappa_r the error of keyframe r. Their normal
// equations hold b = H^T R^-1 y and G = H^T R^-1 H, and z = G^-1/2 b = C x - T kappa + n with C = G^1/2,
// T_r = G^-1/2 slot_G[r] gamma_r and Cov(n) = I. modes holds C and whiten G^-1/2, one row for each direction
// the rows inform; the row of a direction they do not inform is zero, in both and in z.
template<int ActiveDim>
struct WhitenedLidarStatistic
{
  using Active = Eigen::Matrix<double, ActiveDim, ActiveDim>;
  Active modes = Active::Zero();
  Active whiten = Active::Zero();
  Eigen::Matrix<double, ActiveDim, 1> z = Eigen::Matrix<double, ActiveDim, 1>::Zero();
};

// G is a sum over thousands of rows, each cluster's share formed to the relative accuracy the solver's dense
// references hold it to; an eigenvalue below that share of the largest, for each of the ActiveDim it can gather
// from, is the rounding of that sum and no information.
inline constexpr double kInformationRelativeAccuracy = 1e-12;

template<int ActiveDim>
WhitenedLidarStatistic<ActiveDim> whitenLidarStatistic(const SaturatedLidarNormalEquations<ActiveDim> & eq)
{
  WhitenedLidarStatistic<ActiveDim> out;
  const Eigen::SelfAdjointEigenSolver<typename WhitenedLidarStatistic<ActiveDim>::Active> eigen(eq.G);
  const auto & lambda = eigen.eigenvalues();
  const double floor = ActiveDim * kInformationRelativeAccuracy * lambda(ActiveDim - 1);
  for (int j = 0; j < ActiveDim; ++j) {
    if (!(lambda(j) > floor))
      continue;
    const double root = std::sqrt(lambda(j));
    out.modes.row(j) = root * eigen.eigenvectors().col(j).transpose();
    out.whiten.row(j) = eigen.eigenvectors().col(j).transpose() / root;
  }
  out.z.noalias() = out.whiten * eq.b;
  return out;
}

// Workspace of a frame's update: T, the hit keyframes' transforms to the whitened statistic side by side
// (ActiveDim x 6 k), over cols columns. It keeps its widest size, so a caller that keeps it allocates only for
// a frame that hits more keyframes than any before it.
template<int ActiveDim>
struct CollectiveAnchorScratch
{
  Eigen::Matrix<double, ActiveDim, Eigen::Dynamic> transform;
  Eigen::Index cols = 0;
};

// The names keep the companion's 18 live coordinates; a filter with more uses the same blocks at
// its own LiveDim. gain is K, one column for each component of the whitened statistic; kActive is K C,
// what the update takes of the observed coordinates, and resetGain is reset * kActive. liveEta and etaEta
// are the covariance of the live state with eta = T kappa and that of eta, from the prior the gain was
// solved against.
template<int ActiveDim, int LiveDim = fe_export_v2::kLiveUpdateDim>
struct CollectiveSkfUpdate
{
  ClusterLiveActiveBlock<ActiveDim, LiveDim> gain, kActive, resetGain, liveEta;
  Eigen::Matrix<double, ActiveDim, ActiveDim> etaEta;
  Eigen::Matrix<double, LiveDim, 1> kh;
  Eigen::Matrix<double, LiveDim, LiveDim> aTop18, qKTop18;
  Eigen::Matrix<double, LiveDim, Eigen::Dynamic> wTop18;
  CollectiveAnchorScratch<ActiveDim> anchor;
  // The considered calibration's whitened sensitivity Delta = C (J_x + E) - sum_r T_r J_r (ActiveDim x dTheta;
  // no columns without one), and what it adds to Cov(x_L, z) and to Cov(z).
  Eigen::Matrix<double, ActiveDim, Eigen::Dynamic, Eigen::ColMajor, ActiveDim, fe_export_v2::kMaxThetaCols> deltaTheta;
  ClusterLiveActiveBlock<ActiveDim, LiveDim> thetaCross;
  Eigen::Matrix<double, ActiveDim, ActiveDim> thetaInnovation;
  Eigen::Matrix<double, ActiveDim, 3> velocityRows = Eigen::Matrix<double, ActiveDim, 3>::Zero();
  Eigen::Matrix<double, ActiveDim, ActiveDim> rowNoise = Eigen::Matrix<double, ActiveDim, ActiveDim>::Identity();
  Eigen::Matrix<double, ActiveDim, ActiveDim> sharedNoise = Eigen::Matrix<double, ActiveDim, ActiveDim>::Zero();
  Eigen::Matrix<double, ActiveDim, ActiveDim> tailNoise = Eigen::Matrix<double, ActiveDim, ActiveDim>::Zero();
  bool decoupledLivePrior = false;
};

// T for the keyframes of eq, in their order. poseTransport is applied to every gamma first: the caller's
// pose tangent may have moved since the gammas were formed.
template<int ActiveDim>
void whitenAnchorTransforms(const WhitenedLidarStatistic<ActiveDim> & statistic,
                            const SaturatedLidarNormalEquations<ActiveDim> & eq,
                            const std::vector<fe_export_v2::Matrix6d> & gamma,
                            const fe_export_v2::Matrix6d & poseTransport,
                            CollectiveAnchorScratch<ActiveDim> & scratch)
{
  if (eq.slot_G.size() != gamma.size())
    throw std::invalid_argument("collective anchor dimensions");
  scratch.cols = fe_export_v2::SkfPackedUpperStorage::poseOffset(gamma.size());
  if (scratch.transform.cols() < scratch.cols)
    scratch.transform.resize(ActiveDim, scratch.cols);
  for (std::size_t r = 0; r < gamma.size(); ++r)
    scratch.transform.template middleCols<6>(fe_export_v2::SkfPackedUpperStorage::poseOffset(r)).noalias() =
      statistic.whiten * eq.slot_G[r] * (poseTransport * gamma[r]);
}

// The covariance of the live state with eta = T kappa and that of eta, block by block: crossOf(r) is the
// covariance of the live state with hit keyframe r (LiveDim x 6), pairOf(r, s) that of hit keyframes r and s
// for r <= s. A pair is read once and enters with its transpose.
template<int ActiveDim, int LiveDim, typename CrossOf, typename PairOf>
void reduceWhitenedAnchor(const CrossOf & crossOf, const PairOf & pairOf, CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
{
  using Slice = Eigen::Matrix<double, ActiveDim, 6>;
  out.liveEta.setZero();
  out.etaEta.setZero();
  const auto hits = static_cast<std::size_t>(out.anchor.cols / 6);
  for (std::size_t s = 0; s < hits; ++s) {
    const Slice ts = out.anchor.transform.template middleCols<6>(fe_export_v2::SkfPackedUpperStorage::poseOffset(s));
    out.liveEta.noalias() += crossOf(s) * ts.transpose();
    Slice earlier = Slice::Zero();
    for (std::size_t r = 0; r < s; ++r)
      earlier.noalias() +=
        out.anchor.transform.template middleCols<6>(fe_export_v2::SkfPackedUpperStorage::poseOffset(r)) * pairOf(r, s);
    const Eigen::Matrix<double, ActiveDim, ActiveDim> cross = earlier * ts.transpose();
    out.etaEta.noalias() += ts * pairOf(s, s) * ts.transpose();
    out.etaEta += cross + cross.transpose();
  }
  out.etaEta = (0.5 * (out.etaEta + out.etaEta.transpose())).eval();
}

// The Schmidt gain of the whitened statistic for the live state, the keyframes considered and not updated:
// with V = Cov(x_L, z) = P_L,act C^T - P_L,eta and S = Cov(z) = I + C P_act,act C^T - C P_act,eta -
// P_eta,act C^T + P_eta,eta, K = V S^-1. The rows observe the first ActiveDim live coordinates: the pose, and
// with ActiveDim == 12 the six coordinates after it (the online extrinsics of a filter that estimates them).
// Only the pose has anchors. rotConsiderKeep, when given, is what a parked frame keeps of the rotation
// correction (the heading projector of the roll and pitch consider step). It multiplies the rotation rows of
// K, so the update and everything closed from it describe the projected update.
// With a considered calibration (considerCalibration()) V and S also take its share: V + J_x Sigma Delta^T and
// S + Delta Sigma Delta^T. The live covariance the gain is closed against stays the stochastic one.
template<int ActiveDim, int LiveDim, typename Derived>
void solveWhitenedGain(const Eigen::MatrixBase<Derived> & pLl,
                       const WhitenedLidarStatistic<ActiveDim> & statistic,
                       const Eigen::Matrix3d * rotConsiderKeep,
                       CollectiveSkfUpdate<ActiveDim, LiveDim> & out,
                       bool considersCalibration = false)
{
  using Active = Eigen::Matrix<double, ActiveDim, ActiveDim>;
  ClusterLiveActiveBlock<ActiveDim, LiveDim> cross =
    pLl.template block<LiveDim, ActiveDim>(0, 0) * statistic.modes.transpose() - out.liveEta;
  Active projected = statistic.modes * out.liveEta.template topRows<ActiveDim>();
  constexpr int kVelCol = LiveDim == 23 ? 12 : 6;
  if constexpr (LiveDim >= kVelCol + 3) {
    cross.noalias() += pLl.template middleCols<3>(kVelCol) * out.velocityRows.transpose();
    projected.noalias() += out.velocityRows * out.liveEta.template middleRows<3>(kVelCol);
  }
  Active innovation = statistic.modes * cross.template topRows<ActiveDim>() - projected.transpose() + out.etaEta;
  if constexpr (LiveDim >= kVelCol + 3)
    innovation.noalias() += out.velocityRows * cross.template middleRows<3>(kVelCol);
  innovation = (0.5 * (innovation + innovation.transpose())).eval();
  if (considersCalibration) {
    cross += out.thetaCross;
    innovation += out.thetaInnovation;
  }
  innovation += out.rowNoise;
  // S is the identity plus a covariance. A prior far enough from one can still leave it without a Cholesky
  // factor; the pivoted factorisation solves the same system.
  const Eigen::LLT<Active> factor(innovation);
  if (factor.info() == Eigen::Success)
    out.gain = factor.solve(cross.transpose()).transpose();
  else
    out.gain = innovation.ldlt().solve(cross.transpose()).transpose();
  if (rotConsiderKeep != nullptr)
    out.gain.template middleRows<3>(3) = (*rotConsiderKeep * out.gain.template middleRows<3>(3)).eval();
  out.kh.noalias() = out.gain * statistic.z;
  out.kActive.noalias() = out.gain * statistic.modes;
}

// The share of a considered calibration Theta (HitKeyframePrior::thetaCov) in the whitened statistic: the frame's
// rows see it through the live pose's sensitivity and the frame's own, the keyframes' map through theirs, so
// z = C e - sum_r T_r kappa_r + Delta Theta + n with Delta = C (J_x + E) - sum_r T_r J_r. A keyframe written at the
// attitude the frame sees it from cancels the frame's own share; one the frame does not hit (a prior map's
// point) leaves C (J_x + E) whole. transport carries liveTheta as it does liveAnchor. Returns whether there is one;
// a Theta of more than kMaxThetaCols columns is refused. Its blocks live on the stack.
template<int ActiveDim, int LiveDim>
bool considerCalibration(const WhitenedLidarStatistic<ActiveDim> & statistic,
                         const HitKeyframePrior & prior,
                         const Eigen::Matrix<double, LiveDim, LiveDim> & transport,
                         CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
{
  constexpr int kMaxTheta = fe_export_v2::kMaxThetaCols;
  const Eigen::Index dTheta = prior.thetaCov.cols();
  if (dTheta == 0) {
    out.deltaTheta.resize(ActiveDim, 0);
    return false;
  }
  if (dTheta > kMaxTheta || prior.thetaCov.rows() != dTheta || prior.liveTheta.rows() != LiveDim ||
      prior.liveTheta.cols() != dTheta || prior.poseTheta.rows() != 6 || prior.poseTheta.cols() != dTheta ||
      prior.anchorTheta.rows() < out.anchor.cols || (out.anchor.cols > 0 && prior.anchorTheta.cols() != dTheta))
    throw std::invalid_argument("considered calibration dimensions");
  const bool zeroSensitivities = prior.liveTheta.isZero(0.0) && prior.poseTheta.isZero(0.0) &&
                                 (out.anchor.cols == 0 || prior.anchorTheta.topRows(out.anchor.cols).isZero(0.0));
  if (zeroSensitivities) {
    out.deltaTheta.setZero(ActiveDim, dTheta);
    out.thetaCross.setZero();
    out.thetaInnovation.setZero();
    return false;
  }
  Eigen::Matrix<double, LiveDim, Eigen::Dynamic, Eigen::ColMajor, LiveDim, kMaxTheta> live(LiveDim, dTheta);
  live.noalias() = transport * prior.liveTheta;
  Eigen::Matrix<double, ActiveDim, Eigen::Dynamic, Eigen::ColMajor, ActiveDim, kMaxTheta> observed =
    live.template topRows<ActiveDim>();
  observed.template topRows<6>() += prior.poseTheta;
  out.deltaTheta.resize(ActiveDim, dTheta);
  out.deltaTheta.noalias() = statistic.modes * observed;
  constexpr int kVelCol = LiveDim == 23 ? 12 : 6;
  if constexpr (LiveDim >= kVelCol + 3)
    out.deltaTheta.noalias() += out.velocityRows * live.template middleRows<3>(kVelCol);
  if (out.anchor.cols > 0)
    out.deltaTheta.noalias() -=
      out.anchor.transform.leftCols(out.anchor.cols) * prior.anchorTheta.topRows(out.anchor.cols);
  if (prior.thetaCov.isZero(0.0)) {
    out.thetaCross.setZero();
    out.thetaInnovation.setZero();
    return false;
  }
  Eigen::Matrix<double, Eigen::Dynamic, ActiveDim, Eigen::ColMajor, kMaxTheta, ActiveDim> spread(dTheta, ActiveDim);
  spread.noalias() = prior.thetaCov * out.deltaTheta.transpose();
  out.thetaCross.noalias() = live * spread;
  out.thetaInnovation.noalias() = out.deltaTheta * spread;
  out.thetaInnovation = (0.5 * (out.thetaInnovation + out.thetaInnovation.transpose())).eval();
  return true;
}

// The gain from blocks the caller holds, which lie side by side. transport is that of the caller's live
// tangent since the prior's blocks and gammas were read: it carries the live rows of liveAnchor, and its pose
// block every gamma.
template<int ActiveDim, int LiveDim, typename Derived>
void solveCollectiveGain(const Eigen::MatrixBase<Derived> & pLl,
                         const HitKeyframePrior & prior,
                         const SaturatedLidarNormalEquations<ActiveDim> & eq,
                         const Eigen::Matrix<double, LiveDim, LiveDim> & transport,
                         const Eigen::Matrix3d * rotConsiderKeep,
                         CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
{
  const auto statistic = whitenLidarStatistic(eq);
  out.rowNoise.setIdentity();
  out.velocityRows.setZero();
  out.sharedNoise.setZero();
  if (prior.deskew) {
    const auto & scan = *prior.deskew;
    out.velocityRows.noalias() = statistic.whiten * scan.velocity.template topRows<ActiveDim>();
    out.sharedNoise.noalias() =
      statistic.whiten * scan.shared.template topLeftCorner<ActiveDim, ActiveDim>() * statistic.whiten.transpose();
    out.tailNoise.noalias() =
      statistic.whiten * scan.tail_shared.template topLeftCorner<ActiveDim, ActiveDim>() * statistic.whiten.transpose();
    out.rowNoise.noalias() +=
      statistic.whiten * scan.independent.template topLeftCorner<ActiveDim, ActiveDim>() * statistic.whiten.transpose();
    out.rowNoise += 2.0 * out.sharedNoise;
  }
  whitenAnchorTransforms(statistic, eq, prior.gamma, transport.template topLeftCorner<6, 6>(), out.anchor);
  reduceWhitenedAnchor(
    [&](std::size_t r) {
      return prior.liveAnchor.template block<LiveDim, 6>(0, fe_export_v2::SkfPackedUpperStorage::poseOffset(r));
    },
    [&](std::size_t r, std::size_t s) {
      return prior.anchor.template block<6, 6>(fe_export_v2::SkfPackedUpperStorage::poseOffset(r),
                                               fe_export_v2::SkfPackedUpperStorage::poseOffset(s));
    },
    out);
  out.liveEta = (transport * out.liveEta).eval();
  const bool considers = considerCalibration(statistic, prior, transport, out);
  solveWhitenedGain(pLl, statistic, rotConsiderKeep, out, considers);
}

// The witness of that gain once the live tangent is reset, from the T of the solve: the posterior error is
// A e - W kappa - reset K n with A = reset (I - K C) on the observed coordinates and W_r = -reset K T_r.
// wTop18 keeps its allocation while the number of hit keyframes stays the same.
template<int ActiveDim, int LiveDim>
void closeCollectiveWitness(const Eigen::Matrix<double, LiveDim, LiveDim> & reset,
                            CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
{
  out.resetGain.noalias() = reset * out.kActive;
  const ClusterLiveActiveBlock<ActiveDim, LiveDim> resetK = reset * out.gain;
  out.aTop18 = reset;
  out.aTop18.template leftCols<ActiveDim>() -= out.resetGain;
  constexpr int kVelCol = LiveDim == 23 ? 12 : 6;
  if constexpr (LiveDim >= kVelCol + 3)
    out.aTop18.template middleCols<3>(kVelCol).noalias() -= resetK * out.velocityRows;
  if (out.wTop18.cols() < out.anchor.cols)
    out.wTop18.resize(LiveDim, out.anchor.cols);
  out.wTop18.rightCols(out.wTop18.cols() - out.anchor.cols).setZero();
  for (Eigen::Index col = 0; col < out.anchor.cols; col += 6)
    out.wTop18.template middleCols<6>(col).noalias() = -resetK * out.anchor.transform.template middleCols<6>(col);
  out.qKTop18.noalias() = resetK * out.rowNoise * resetK.transpose();
  out.decoupledLivePrior = false;
}

// The live covariance after the closed update, in Joseph form, from the prior the gain was solved against:
// A P A^T - M - M^T + W P_HH W^T + Q_K with M = A P_LH W^T. With W = -reset K T these are
// W P_HH W^T = reset K P_eta,eta K^T reset^T and M = -A P_L,eta K^T reset^T, of the solve's own blocks.
template<int ActiveDim, int LiveDim, typename Derived>
Eigen::Matrix<double, LiveDim, LiveDim> collectivePosterior(const Eigen::MatrixBase<Derived> & pLl,
                                                            const Eigen::Matrix<double, LiveDim, LiveDim> & reset,
                                                            const CollectiveSkfUpdate<ActiveDim, LiveDim> & update)
{
  const ClusterLiveActiveBlock<ActiveDim, LiveDim> resetK = reset * update.gain;
  const Eigen::Matrix<double, LiveDim, LiveDim> cross = update.aTop18 * update.liveEta * resetK.transpose();
  Eigen::Matrix<double, LiveDim, LiveDim> post = update.aTop18 * pLl * update.aTop18.transpose() + update.qKTop18;
  post.noalias() += resetK * update.etaEta * resetK.transpose();
  post += cross + cross.transpose();
  return 0.5 * (post + post.transpose());
}

// The same update against a packed storage: the storage's live block is the prior, gamma is in its tangent.
template<int ActiveDim>
void solveCollectivePushThroughSkf(const fe_export_v2::SkfPackedUpperStorage & storage,
                                   const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                   const std::vector<fe_export_v2::Matrix6d> & gamma,
                                   CollectiveSkfUpdate<ActiveDim> & out,
                                   const ClusterLiveBlock & reset = ClusterLiveBlock::Identity(),
                                   const Eigen::Matrix3d * rotConsiderKeep = nullptr)
{
  if (gamma.size() != eq.hit_slots.size() || storage.pLl().rows() < fe_export_v2::kLiveUpdateDim)
    throw std::invalid_argument("collective anchor dimensions");
  for (std::size_t r = 0; r < gamma.size(); ++r) {
    if (!storage.isSlotActive(eq.hit_slots[r]) || !gamma[r].allFinite())
      throw std::invalid_argument("invalid anchor");
  }
  const auto statistic = whitenLidarStatistic(eq);
  out.velocityRows.setZero();
  out.rowNoise.setIdentity();
  out.sharedNoise.setZero();
  whitenAnchorTransforms(statistic, eq, gamma, fe_export_v2::Matrix6d::Identity(), out.anchor);
  reduceWhitenedAnchor(
    [&](std::size_t r) {
      const auto col = fe_export_v2::SkfPackedUpperStorage::poseOffset(eq.hit_slots[r]);
      return storage.pLb().block<fe_export_v2::kLiveUpdateDim, 6>(0, col);
    },
    [&](std::size_t r, std::size_t s) { return storage.getBbBlock(eq.hit_slots[r], eq.hit_slots[s]); },
    out);
  solveWhitenedGain(storage.pLl(), statistic, rotConsiderKeep, out);
  closeCollectiveWitness(reset, out);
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

// The direction of the specific force an accelerometer at rest reads, its bias still in it: with g the gravity
// in the world and b_a the bias, a = -R^T g + b_a and h = a / |a|. The Jacobians are of h for the right
// perturbation R Exp(theta), for b_a, and for the gravity's own tangent, g + gravityTangent xi.
struct GravityAlignModel
{
  // Where the three blocks stand among the companion's live coordinates.
  static constexpr int kLiveRotation = 3;
  static constexpr int kLiveAccelBias = 12;
  static constexpr int kLiveGravity = 15;
  using Jacobian = Eigen::Matrix<double, 3, fe_export_v2::kLiveUpdateDim>;
  Eigen::Vector3d hBody = Eigen::Vector3d::Zero();
  Eigen::Matrix3d attitude = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d accelBias = Eigen::Matrix3d::Zero();
  Eigen::Matrix<double, 3, 2> gravity = Eigen::Matrix<double, 3, 2>::Zero();

  Jacobian liveJacobian() const
  {
    Jacobian h = Jacobian::Zero();
    h.block<3, 3>(0, kLiveRotation) = attitude;
    h.block<3, 3>(0, kLiveAccelBias) = accelBias;
    h.block<3, 2>(0, kLiveGravity) = gravity;
    return h;
  }
};

inline GravityAlignModel evaluateStationaryGravityAlignModel(const Eigen::Matrix3d & bodyToWorld,
                                                             const Eigen::Vector3d & gravityWorld,
                                                             const Eigen::Vector3d & accelBias,
                                                             const Eigen::Matrix<double, 3, 2> & gravityTangent)
{
  GravityAlignModel model;
  const Eigen::Vector3d s = -(bodyToWorld.transpose() * gravityWorld);
  const Eigen::Vector3d a = s + accelBias;
  const double norm = a.norm();
  model.hBody = a / norm;
  // d h / d a: the part of a change across h, over the length the normalisation drops.
  const Eigen::Matrix3d across = (Eigen::Matrix3d::Identity() - model.hBody * model.hBody.transpose()) / norm;
  Eigen::Matrix3d sCross;
  sCross << 0, -s.z(), s.y(), s.z(), 0, -s.x(), -s.y(), s.x(), 0;
  model.attitude.noalias() = across * sCross;
  model.accelBias = across;
  model.gravity.noalias() = -across * bodyToWorld.transpose() * gravityTangent;
  return model;
}
}  // namespace lio_slam_core
