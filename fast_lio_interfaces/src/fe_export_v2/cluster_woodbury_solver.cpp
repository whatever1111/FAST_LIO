#define FE_EXPORT_V2_CLUSTER_WOODBURY_INSTANTIATION_TU
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace lio_slam_core
{
namespace
{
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

template<int ActiveDim, int LiveDim, typename Derived>
void solveWhitenedGain(const Eigen::MatrixBase<Derived> & pLl,
                       const WhitenedLidarStatistic<ActiveDim> & statistic,
                       const Eigen::Matrix3d * rotConsiderKeep,
                       CollectiveSkfUpdate<ActiveDim, LiveDim> & out,
                       bool considersCalibration = false,
                       bool mapRelativePose = false)
{
  using Active = Eigen::Matrix<double, ActiveDim, ActiveDim>;
  ClusterLiveActiveBlock<ActiveDim, LiveDim> cross =
    pLl.template block<LiveDim, ActiveDim>(0, 0) * statistic.modes.transpose() - out.liveEta;
  Active projected = statistic.modes * out.liveEta.template topRows<ActiveDim>();
  constexpr int kVelCol = LiveDim == 23 ? 12 : 6;
  if constexpr (LiveDim >= kVelCol + 3) {
    cross.noalias() += pLl.template block<LiveDim, 3>(0, kVelCol) * out.velocityRows.transpose();
    projected.noalias() += out.velocityRows * out.liveEta.template middleRows<3>(kVelCol);
  }
  Active innovation = statistic.modes * cross.template topRows<ActiveDim>() - projected.transpose() + out.etaEta;
  if constexpr (LiveDim >= kVelCol + 3)
    innovation.noalias() += out.velocityRows * cross.template middleRows<3>(kVelCol);
  innovation = (0.5 * (innovation + innovation.transpose())).eval();
  // Map-relative pose rows: Cov(e_pose - e_c, nu) = Cov(e_pose, nu) - M^+ Cov(M e_c, nu). The registration places the
  // pose only relative to the frozen keyframes, and the share of a joint correction that belongs to them is not the
  // robot's. A mode the statistic drops is a zero row of whiten and a zero row and column of projected and etaEta, so
  // the correction neither reads nor answers it.
  if constexpr (ActiveDim == fe_export_v2::kPoseTangentDim) {
    if (mapRelativePose)
      cross.template topRows<ActiveDim>().noalias() -=
        statistic.whiten.transpose() * (projected.transpose() - out.etaEta);
  }
  if (considersCalibration) {
    cross += out.thetaCross;
    innovation += out.thetaInnovation;
  }
  innovation += out.rowNoise;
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
}  // namespace

template<int Dim>
int ClusterWoodburySolver<Dim>::availableThreads() noexcept
{
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

template<int Dim>
ClusterWoodburySolver<Dim>::ClusterWoodburySolver(std::size_t maxRows, std::size_t maxClusters, int threads)
    : order_(maxRows),
      starts_(maxClusters + 1),
      cursor_(maxClusters),
      timeKeys_(maxRows),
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

template<int Dim>
typename ClusterWoodburySolver<Dim>::Equations &
ClusterWoodburySolver<Dim>::solve(const std::vector<Row> & rows, const std::vector<ClusterPlaneUncertainty> & planes)
{
  prepare(rows, planes.size());
  const int requested = rows.size() >= 256 ? std::min(availableThreads(), static_cast<int>(threads_.size())) : 1;
  int used = 1;
  if (requested <= 1) {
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

template<int Dim>
DeskewScore<Dim> ClusterWoodburySolver<Dim>::deskewScore(
  const std::vector<Row> & rows, double duration, double gyro_psd, double accel_psd, double tail_start)
{
  using Response = Eigen::Matrix<double, Dim, 3>;
  const auto end = timeKeys_.begin() + rows.size();
  for (std::size_t r = 0; r < rows.size(); ++r)
    timeKeys_[r] = {rows[r].time, static_cast<std::uint32_t>(r)};
  std::sort(timeKeys_.begin(), end, [](const TimeKey & a, const TimeKey & b) {
    return a.time != b.time ? a.time < b.time : a.row < b.row;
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
  for (auto it = timeKeys_.begin(); it != end; ++it) {
    const auto i = it->row;
    const auto time = std::clamp(rows[i].time, 0.0, duration);
    if (elapsed < tail_start && tail_start < time)
      integrate(tail_start);
    integrate(time);
    const auto & opticalLever = rows[i].opticalLever;
    const Eigen::Vector3d gyroLever =
      opticalLever.has_value() ? *opticalLever : Eigen::Vector3d(rows[i].h.template segment<3>(3));
    gyro.noalias() += weights_[i] * gyroLever.transpose();
    normals.noalias() += weights_[i] * rows[i].h.template head<3>().transpose();
  }
  if (elapsed < tail_start && tail_start < duration)
    integrate(tail_start);
  integrate(duration);
  out.velocity = -acceleration;
  return out;
}

template<int Dim>
void ClusterWoodburySolver<Dim>::prepare(const std::vector<Row> & rows, std::size_t count)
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
  std::sort(result_.hit_slots.begin(), result_.hit_slots.end());
  for (std::size_t hit = 0; hit < result_.hit_slots.size(); ++hit)
    slotIndex_[result_.hit_slots[hit]] = static_cast<std::uint16_t>(hit);
  std::partial_sum(starts_.begin(), starts_.begin() + count + 1, starts_.begin());
  std::copy_n(starts_.begin(), count, cursor_.begin());
  for (std::size_t i = 0; i < rows.size(); ++i)
    order_[cursor_[rows[i].cluster]++] = i;
}

template<int Dim>
void ClusterWoodburySolver<Dim>::reduceRange(const std::vector<Row> & rows,
                                             const std::vector<ClusterPlaneUncertainty> & planes,
                                             std::size_t first,
                                             std::size_t end,
                                             ThreadData & t) const
{
  t.g.setZero();
  t.b.setZero();
  for (std::size_t hit = 0; hit < result_.hit_slots.size(); ++hit)
    t.slotG[hit].setZero();
  if (first < end && first != starts_[rows[order_[first]].cluster])
    first = starts_[rows[order_[first]].cluster + 1];
  while (first < end) {
    const auto cluster = rows[order_[first]].cluster;
    reduceCluster(rows, planes[cluster], first, starts_[cluster + 1], t);
    first = starts_[cluster + 1];
  }
}

template<int Dim>
Eigen::Vector3d ClusterWoodburySolver<Dim>::lever(const Row & row, const ClusterPlaneUncertainty & plane)
{
  const Eigen::Vector3d d = row.point - plane.center;
  return {1, d.dot(plane.e1), d.dot(plane.e2)};
}

template<int Dim>
void ClusterWoodburySolver<Dim>::reduceCluster(const std::vector<Row> & rows,
                                               const ClusterPlaneUncertainty & plane,
                                               std::size_t begin,
                                               std::size_t end,
                                               ThreadData & t) const
{
  const Row & head = rows[order_[begin]];
  Net net;
  bool oneAnchor = true;
  if (end - begin == 1) {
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

template<int Dim>
bool ClusterWoodburySolver<Dim>::reduceRows(const std::vector<Row> & rows,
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

template<int Dim>
typename ClusterWoodburySolver<Dim>::Factor ClusterWoodburySolver<Dim>::gramFactor(const Eigen::Vector3d & root,
                                                                                   const Moments & m)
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

template<int Dim>
int ClusterWoodburySolver<Dim>::householderFactorU(ThreadData & t,
                                                   const Eigen::Vector3d & root,
                                                   Eigen::Index m,
                                                   ScalarTriple & taus,
                                                   ScalarTriple & rDiag,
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

template<int Dim>
void ClusterWoodburySolver<Dim>::oneSidedJacobi3x3(const Eigen::Matrix3d & bIn,
                                                   int rank,
                                                   Eigen::Matrix3d & outU,
                                                   Eigen::Vector3d & outSig)
{
  Eigen::Matrix3d m = bIn;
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

template<int Dim>
void ClusterWoodburySolver<Dim>::reduceSquareRoot(const std::vector<Row> & rows,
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
  ScalarTriple taus{}, rDiag{};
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

template<int Dim>
void ClusterWoodburySolver<Dim>::addSquareRootAnchorBlocks(const std::vector<Row> & rows,
                                                           std::size_t begin,
                                                           Eigen::Index m,
                                                           int rank,
                                                           const ScalarTriple & taus,
                                                           const Eigen::Matrix3d & uMat,
                                                           const Eigen::Vector3d & invSqrt,
                                                           const HeadMatrix & eTop,
                                                           ThreadData & t,
                                                           bool oneAnchor) const
{
  const HeadMatrix head = uMat * (invSqrt.asDiagonal() * eTop);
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

template<int Dim>
void ClusterWoodburySolver<Dim>::addAnchorBlocks(const std::vector<Row> & rows,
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

template<int ActiveDim, int LiveDim>
bool considerCalibration(const WhitenedLidarStatistic<ActiveDim> & statistic,
                         const HitKeyframePrior & prior,
                         const ClusterLiveSquare<LiveDim> & transport,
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

template<int ActiveDim, int LiveDim>
WhitenedLidarStatistic<ActiveDim> reduceCollectiveAnchor(const HitKeyframePrior & prior,
                                                         const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                                         const ClusterLiveSquare<LiveDim> & transport,
                                                         CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
{
  auto statistic = whitenLidarStatistic(eq);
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
  return statistic;
}

template<int ActiveDim, int LiveDim>
void solveReducedCollectiveGain(const ClusterLiveCovArg<LiveDim> & pLl,
                                const HitKeyframePrior & prior,
                                const WhitenedLidarStatistic<ActiveDim> & statistic,
                                const ClusterLiveSquare<LiveDim> & transport,
                                const Eigen::Matrix3d * rotConsiderKeep,
                                CollectiveSkfUpdate<ActiveDim, LiveDim> & out,
                                bool mapRelativePose)
{
  if (mapRelativePose && ActiveDim != fe_export_v2::kPoseTangentDim)
    throw std::invalid_argument("map-relative pose rows need the pose statistic");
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
    const double shared_scale =
      (std::isfinite(scan.deskew_gamma) && scan.deskew_gamma == 0.0)
        ? 1.0
        : ((std::isfinite(scan.deskew_gamma) && scan.deskew_gamma > 0.0) ? (1.0 + 1.0 / scan.deskew_gamma) : 2.0);
    out.rowNoise.noalias() += shared_scale * out.sharedNoise;
  }
  const bool considers = considerCalibration(statistic, prior, transport, out);
  solveWhitenedGain(pLl, statistic, rotConsiderKeep, out, considers, mapRelativePose);
}

template<int ActiveDim, int LiveDim>
void solveCollectiveGain(const ClusterLiveCovArg<LiveDim> & pLl,
                         const HitKeyframePrior & prior,
                         const SaturatedLidarNormalEquations<ActiveDim> & eq,
                         const ClusterLiveSquare<LiveDim> & transport,
                         const Eigen::Matrix3d * rotConsiderKeep,
                         CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
{
  const auto statistic = reduceCollectiveAnchor(prior, eq, transport, out);
  solveReducedCollectiveGain(pLl, prior, statistic, transport, rotConsiderKeep, out);
}

template<int ActiveDim, int LiveDim>
void closeCollectiveWitness(const ClusterLiveSquare<LiveDim> & reset, CollectiveSkfUpdate<ActiveDim, LiveDim> & out)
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

template<int ActiveDim, int LiveDim>
ClusterLiveSquare<LiveDim> collectivePosterior(const ClusterLiveCovArg<LiveDim> & pLl,
                                               const ClusterLiveSquare<LiveDim> & reset,
                                               const CollectiveSkfUpdate<ActiveDim, LiveDim> & update)
{
  const ClusterLiveActiveBlock<ActiveDim, LiveDim> resetK = reset * update.gain;
  const ClusterLiveSquare<LiveDim> cross = update.aTop18 * update.liveEta * resetK.transpose();
  ClusterLiveSquare<LiveDim> post = update.aTop18 * pLl * update.aTop18.transpose() + update.qKTop18;
  post.noalias() += resetK * update.etaEta * resetK.transpose();
  post += cross + cross.transpose();
  return 0.5 * (post + post.transpose());
}

template<int ActiveDim>
void solveCollectivePushThroughSkf(const fe_export_v2::SkfPackedUpperStorage & storage,
                                   const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                   const std::vector<fe_export_v2::Matrix6d> & gamma,
                                   CollectiveSkfUpdate<ActiveDim> & out,
                                   const ClusterLiveBlock & reset,
                                   const Eigen::Matrix3d * rotConsiderKeep)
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
CollectiveSkfUpdate<ActiveDim> solveCollectivePushThroughSkf(const fe_export_v2::SkfPackedUpperStorage & storage,
                                                             const SaturatedLidarNormalEquations<ActiveDim> & eq,
                                                             const std::vector<fe_export_v2::Matrix6d> & gamma,
                                                             const ClusterLiveBlock & reset,
                                                             const Eigen::Matrix3d * rotConsiderKeep)
{
  CollectiveSkfUpdate<ActiveDim> out;
  solveCollectivePushThroughSkf(storage, eq, gamma, out, reset, rotConsiderKeep);
  return out;
}

template class ClusterWoodburySolver<6>;
template class ClusterWoodburySolver<12>;

template WhitenedLidarStatistic<6> whitenLidarStatistic<6>(const SaturatedLidarNormalEquations<6> &);
template WhitenedLidarStatistic<12> whitenLidarStatistic<12>(const SaturatedLidarNormalEquations<12> &);

template void whitenAnchorTransforms<6>(const WhitenedLidarStatistic<6> &,
                                        const SaturatedLidarNormalEquations<6> &,
                                        const std::vector<fe_export_v2::Matrix6d> &,
                                        const fe_export_v2::Matrix6d &,
                                        CollectiveAnchorScratch<6> &);
template void whitenAnchorTransforms<12>(const WhitenedLidarStatistic<12> &,
                                         const SaturatedLidarNormalEquations<12> &,
                                         const std::vector<fe_export_v2::Matrix6d> &,
                                         const fe_export_v2::Matrix6d &,
                                         CollectiveAnchorScratch<12> &);

template bool considerCalibration<6, 18>(const WhitenedLidarStatistic<6> &,
                                         const HitKeyframePrior &,
                                         const ClusterLiveSquare<18> &,
                                         CollectiveSkfUpdate<6, 18> &);
template bool considerCalibration<12, 18>(const WhitenedLidarStatistic<12> &,
                                          const HitKeyframePrior &,
                                          const ClusterLiveSquare<18> &,
                                          CollectiveSkfUpdate<12, 18> &);
template bool considerCalibration<6, 23>(const WhitenedLidarStatistic<6> &,
                                         const HitKeyframePrior &,
                                         const ClusterLiveSquare<23> &,
                                         CollectiveSkfUpdate<6, 23> &);
template bool considerCalibration<12, 23>(const WhitenedLidarStatistic<12> &,
                                          const HitKeyframePrior &,
                                          const ClusterLiveSquare<23> &,
                                          CollectiveSkfUpdate<12, 23> &);

template WhitenedLidarStatistic<6> reduceCollectiveAnchor<6, 18>(const HitKeyframePrior &,
                                                                 const SaturatedLidarNormalEquations<6> &,
                                                                 const ClusterLiveSquare<18> &,
                                                                 CollectiveSkfUpdate<6, 18> &);
template WhitenedLidarStatistic<12> reduceCollectiveAnchor<12, 18>(const HitKeyframePrior &,
                                                                   const SaturatedLidarNormalEquations<12> &,
                                                                   const ClusterLiveSquare<18> &,
                                                                   CollectiveSkfUpdate<12, 18> &);
template WhitenedLidarStatistic<6> reduceCollectiveAnchor<6, 23>(const HitKeyframePrior &,
                                                                 const SaturatedLidarNormalEquations<6> &,
                                                                 const ClusterLiveSquare<23> &,
                                                                 CollectiveSkfUpdate<6, 23> &);
template WhitenedLidarStatistic<12> reduceCollectiveAnchor<12, 23>(const HitKeyframePrior &,
                                                                   const SaturatedLidarNormalEquations<12> &,
                                                                   const ClusterLiveSquare<23> &,
                                                                   CollectiveSkfUpdate<12, 23> &);

template void solveReducedCollectiveGain<6, 18>(const ClusterLiveCovArg<18> &,
                                                const HitKeyframePrior &,
                                                const WhitenedLidarStatistic<6> &,
                                                const ClusterLiveSquare<18> &,
                                                const Eigen::Matrix3d *,
                                                CollectiveSkfUpdate<6, 18> &,
                                                bool);
template void solveReducedCollectiveGain<12, 18>(const ClusterLiveCovArg<18> &,
                                                 const HitKeyframePrior &,
                                                 const WhitenedLidarStatistic<12> &,
                                                 const ClusterLiveSquare<18> &,
                                                 const Eigen::Matrix3d *,
                                                 CollectiveSkfUpdate<12, 18> &,
                                                 bool);
template void solveReducedCollectiveGain<6, 23>(const ClusterLiveCovArg<23> &,
                                                const HitKeyframePrior &,
                                                const WhitenedLidarStatistic<6> &,
                                                const ClusterLiveSquare<23> &,
                                                const Eigen::Matrix3d *,
                                                CollectiveSkfUpdate<6, 23> &,
                                                bool);
template void solveReducedCollectiveGain<12, 23>(const ClusterLiveCovArg<23> &,
                                                 const HitKeyframePrior &,
                                                 const WhitenedLidarStatistic<12> &,
                                                 const ClusterLiveSquare<23> &,
                                                 const Eigen::Matrix3d *,
                                                 CollectiveSkfUpdate<12, 23> &,
                                                 bool);

template void solveCollectiveGain<6, 18>(const ClusterLiveCovArg<18> &,
                                         const HitKeyframePrior &,
                                         const SaturatedLidarNormalEquations<6> &,
                                         const ClusterLiveSquare<18> &,
                                         const Eigen::Matrix3d *,
                                         CollectiveSkfUpdate<6, 18> &);
template void solveCollectiveGain<12, 18>(const ClusterLiveCovArg<18> &,
                                          const HitKeyframePrior &,
                                          const SaturatedLidarNormalEquations<12> &,
                                          const ClusterLiveSquare<18> &,
                                          const Eigen::Matrix3d *,
                                          CollectiveSkfUpdate<12, 18> &);
template void solveCollectiveGain<6, 23>(const ClusterLiveCovArg<23> &,
                                         const HitKeyframePrior &,
                                         const SaturatedLidarNormalEquations<6> &,
                                         const ClusterLiveSquare<23> &,
                                         const Eigen::Matrix3d *,
                                         CollectiveSkfUpdate<6, 23> &);
template void solveCollectiveGain<12, 23>(const ClusterLiveCovArg<23> &,
                                          const HitKeyframePrior &,
                                          const SaturatedLidarNormalEquations<12> &,
                                          const ClusterLiveSquare<23> &,
                                          const Eigen::Matrix3d *,
                                          CollectiveSkfUpdate<12, 23> &);

template void closeCollectiveWitness<6, 18>(const ClusterLiveSquare<18> &, CollectiveSkfUpdate<6, 18> &);
template void closeCollectiveWitness<12, 18>(const ClusterLiveSquare<18> &, CollectiveSkfUpdate<12, 18> &);
template void closeCollectiveWitness<6, 23>(const ClusterLiveSquare<23> &, CollectiveSkfUpdate<6, 23> &);
template void closeCollectiveWitness<12, 23>(const ClusterLiveSquare<23> &, CollectiveSkfUpdate<12, 23> &);

template ClusterLiveSquare<18> collectivePosterior<6, 18>(const ClusterLiveCovArg<18> &,
                                                          const ClusterLiveSquare<18> &,
                                                          const CollectiveSkfUpdate<6, 18> &);
template ClusterLiveSquare<18> collectivePosterior<12, 18>(const ClusterLiveCovArg<18> &,
                                                           const ClusterLiveSquare<18> &,
                                                           const CollectiveSkfUpdate<12, 18> &);
template ClusterLiveSquare<23> collectivePosterior<6, 23>(const ClusterLiveCovArg<23> &,
                                                          const ClusterLiveSquare<23> &,
                                                          const CollectiveSkfUpdate<6, 23> &);
template ClusterLiveSquare<23> collectivePosterior<12, 23>(const ClusterLiveCovArg<23> &,
                                                           const ClusterLiveSquare<23> &,
                                                           const CollectiveSkfUpdate<12, 23> &);

template void solveCollectivePushThroughSkf<6>(const fe_export_v2::SkfPackedUpperStorage &,
                                               const SaturatedLidarNormalEquations<6> &,
                                               const std::vector<fe_export_v2::Matrix6d> &,
                                               CollectiveSkfUpdate<6> &,
                                               const ClusterLiveBlock &,
                                               const Eigen::Matrix3d *);
template void solveCollectivePushThroughSkf<12>(const fe_export_v2::SkfPackedUpperStorage &,
                                                const SaturatedLidarNormalEquations<12> &,
                                                const std::vector<fe_export_v2::Matrix6d> &,
                                                CollectiveSkfUpdate<12> &,
                                                const ClusterLiveBlock &,
                                                const Eigen::Matrix3d *);

template CollectiveSkfUpdate<6> solveCollectivePushThroughSkf<6>(const fe_export_v2::SkfPackedUpperStorage &,
                                                                 const SaturatedLidarNormalEquations<6> &,
                                                                 const std::vector<fe_export_v2::Matrix6d> &,
                                                                 const ClusterLiveBlock &,
                                                                 const Eigen::Matrix3d *);
template CollectiveSkfUpdate<12> solveCollectivePushThroughSkf<12>(const fe_export_v2::SkfPackedUpperStorage &,
                                                                   const SaturatedLidarNormalEquations<12> &,
                                                                   const std::vector<fe_export_v2::Matrix6d> &,
                                                                   const ClusterLiveBlock &,
                                                                   const Eigen::Matrix3d *);
}  // namespace lio_slam_core
