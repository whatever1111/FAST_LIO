#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lio_slam_core
{
inline constexpr double kClusterVoxelSizeM = 0.30;
// The slot of a row or voxel that belongs to the fixed prior map and to no keyframe.
inline constexpr std::uint16_t kNoAnchorSlot = std::numeric_limits<std::uint16_t>::max();
struct PhysicalPointNoiseParams
{
  static constexpr double kRangeSigmaM = 0.015;
  static constexpr double kTranslationCalibrationSigmaM = 0.010;
  static constexpr double kAngularBinRad = 0.05003 * 0.01745329251994329577;
  double sigma_r_m = kRangeSigmaM;
  double sigma_trans_cal_m = kTranslationCalibrationSigmaM;
  double alpha_bin_rad = kAngularBinRad;
};

struct ClusterPlaneUncertainty
{
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
  Eigen::Vector3d e1 = Eigen::Vector3d::UnitX();
  Eigen::Vector3d e2 = Eigen::Vector3d::UnitY();
  double sigma_plane_sq = 0;
  double c_e1 = 0;
  double c_e2 = 0;
  double s_rough_sq = 0;
};

struct VoxelClusterKey
{
  std::int32_t ix = 0, iy = 0, iz = 0;
  bool operator==(const VoxelClusterKey & other) const noexcept
  {
    return ix == other.ix && iy == other.iy && iz == other.iz;
  }
};

struct VoxelClusterKeyHash
{
  static std::uint64_t mix(std::uint64_t x) noexcept
  {
    constexpr std::uint64_t kIncrement = 0x9e3779b97f4a7c15ULL;
    constexpr std::uint64_t kFirstMix = 0xbf58476d1ce4e5b9ULL, kSecondMix = 0x94d049bb133111ebULL;
    constexpr unsigned kFirstShift = 30, kSecondShift = 27, kFinalShift = 31;
    x += kIncrement;
    x = (x ^ (x >> kFirstShift)) * kFirstMix;
    x = (x ^ (x >> kSecondShift)) * kSecondMix;
    return x ^ (x >> kFinalShift);
  }
  std::size_t operator()(const VoxelClusterKey & k) const noexcept
  {
    return static_cast<std::size_t>(mix(mix(mix(static_cast<std::uint32_t>(k.ix)) ^ static_cast<std::uint32_t>(k.iy)) ^
                                        static_cast<std::uint32_t>(k.iz)));
  }
};

// Exact floor(x / step) for finite x and step > 0, correcting 1-ULP quotient rounding via FMA.
inline double exactFloorQuotientDouble(double x, double step) noexcept
{
  double q = std::floor(x / step);
  if (std::fma(-q, step, x) < 0.0)
    q -= 1.0;
  else if (std::fma(-(q + 1.0), step, x) >= 0.0)
    q += 1.0;
  return q;
}

inline VoxelClusterKey voxelClusterKeyFromPoint(const Eigen::Vector3d & p, double voxelSizeM = kClusterVoxelSizeM)
{
  if (voxelSizeM <= 0 || !std::isfinite(voxelSizeM))
    throw std::invalid_argument("invalid voxel edge");
  const Eigen::Array3d index(exactFloorQuotientDouble(p.x(), voxelSizeM),
                             exactFloorQuotientDouble(p.y(), voxelSizeM),
                             exactFloorQuotientDouble(p.z(), voxelSizeM));
  // Reserve one index on each boundary for the 26-neighbour stencil.
  if (!(index > std::numeric_limits<std::int32_t>::min()).all() ||
      !(index < std::numeric_limits<std::int32_t>::max()).all())
    throw std::out_of_range("voxel coordinate");
  return {
    static_cast<std::int32_t>(index.x()), static_cast<std::int32_t>(index.y()), static_cast<std::int32_t>(index.z())};
}

template<int ActiveDim>
struct SaturatedLidarNormalEquations
{
  static constexpr int kPoseAndExtrinsicsDim = 12;
  static_assert(ActiveDim == 6 || ActiveDim == kPoseAndExtrinsicsDim);
  Eigen::Matrix<double, ActiveDim, ActiveDim> G = Eigen::Matrix<double, ActiveDim, ActiveDim>::Zero();
  Eigen::Matrix<double, ActiveDim, 1> b = Eigen::Matrix<double, ActiveDim, 1>::Zero();
  // Keyframes hit by at least one row. The weights sum to one over the rows that have a
  // keyframe. slot_G[r] = H^T R^-1 E_r H_pose, where E_r selects the rows of hit_slots[r]:
  // the blocks and the part of the prior-map rows add up to the left six columns of G.
  std::vector<std::uint16_t> hit_slots;
  std::vector<double> hit_weights;
  std::vector<Eigen::Matrix<double, ActiveDim, 6>> slot_G;
};

// sinIncidence is the magnitude of the cross product of the unit ray and plane normal.
inline double computePhysicalRayDiagonalVariance(double rangeM,
                                                 double sinIncidence,
                                                 const ClusterPlaneUncertainty & plane,
                                                 const PhysicalPointNoiseParams & params)
{
  const double transverse = rangeM * params.alpha_bin_rad * sinIncidence;
  return params.sigma_r_m * params.sigma_r_m + params.sigma_trans_cal_m * params.sigma_trans_cal_m +
         transverse * transverse + plane.s_rough_sq;
}

// Scatter is the unnormalised centred sum. Columns of axes correspond to ascending eigenvalues.
inline ClusterPlaneUncertainty computeClusterPlaneUncertaintyFromScatter(const Eigen::Vector3d & center,
                                                                         std::size_t count,
                                                                         const Eigen::Vector3d & lambda,
                                                                         const Eigen::Matrix3d & axes,
                                                                         const PhysicalPointNoiseParams & params)
{
  if (count < 4 || !(lambda.z() > 0))
    throw std::invalid_argument("plane needs four samples and positive extent");
  const double measured = std::max(0.0, lambda.x()) / static_cast<double>(count - 3);
  const double floor = params.sigma_r_m * params.sigma_r_m;
  const double effective = std::max(measured, floor);
  const double eps = std::numeric_limits<double>::epsilon() * lambda.z();
  return {center,
          axes.col(0),
          axes.col(1),
          axes.col(2),
          effective / static_cast<double>(count) + params.sigma_trans_cal_m * params.sigma_trans_cal_m,
          effective / std::max(lambda.y() - lambda.x(), eps),
          effective / std::max(lambda.z() - lambda.x(), eps),
          std::max(0.0, measured - floor)};
}

// The variance floor of a profile's clustered update is the physical point noise of its own lidar.
using ClusterVarianceFloorParams = PhysicalPointNoiseParams;

// The floor from what the profile states: the lidar's 1-sigma range and angle noise
// (lidar_noise.range_sigma_m, lidar_noise.angle_sigma_deg) and the translation sigma of its extrinsic
// calibration (lidar_noise.extrinsic_trans_sigma_m; 0 where the extrinsic has no calibration ledger).
// Nothing is fitted and nothing has a fallback: a profile that does not state its sensor's noise has
// no floor, and must not run on another sensor's.
inline ClusterVarianceFloorParams
deriveClusterVarianceFloorParams(double rangeSigmaM, double angleSigmaDeg, double extrinsicTransSigmaM)
{
  constexpr double kRadPerDeg = 0.01745329251994329577;
  if (!std::isfinite(rangeSigmaM) || rangeSigmaM <= 0)
    throw std::invalid_argument("missing physical provenance: lidar_noise.range_sigma_m");
  if (!std::isfinite(angleSigmaDeg) || angleSigmaDeg <= 0)
    throw std::invalid_argument("missing physical provenance: lidar_noise.angle_sigma_deg");
  if (!std::isfinite(extrinsicTransSigmaM) || extrinsicTransSigmaM < 0)
    throw std::invalid_argument("lidar_noise.extrinsic_trans_sigma_m must be finite and not negative");
  ClusterVarianceFloorParams params;
  params.sigma_r_m = rangeSigmaM;
  params.sigma_trans_cal_m = extrinsicTransSigmaM;
  params.alpha_bin_rad = angleSigmaDeg * kRadPerDeg;
  return params;
}
}  // namespace lio_slam_core
