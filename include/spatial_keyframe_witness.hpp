#pragma once

#include <Eigen/LU>

#include <fast_lio_interfaces/fe_export_v2/spatial_keyframe_manager.hpp>

#include "plane_fit.hpp"

namespace fast_lio
{
namespace fe = lio_slam_core::fe_export_v2;

enum class WitnessCollectStatus : std::uint8_t
{
  kOk,
  kIdentityDisabled,
  kUnsupportedBackend,
  kNoCommittedEvaluation,
  kInvalidRowBounds,
  kUnmappedSupportReference,
  kDegeneratePlaneEigenGap,
  kMapGenerationChanged
};

struct AnchorHitBlock
{
  std::uint16_t slot = 0;
  std::uint64_t anchorSeq = 0;
  std::uint64_t directRefs = 0;
  double sumAbsResidualM = 0.0;
  Eigen::Matrix3d sumNormalOuter = Eigen::Matrix3d::Zero();
  fe::Matrix6d crossNormal = fe::Matrix6d::Zero();
};

struct FrameAnchorBlocks
{
  std::uint64_t scanSeq = 0;
  std::uint64_t exportEpoch = 0;
  std::uint32_t mapGeneration = 0;
  WitnessCollectStatus status = WitnessCollectStatus::kNoCommittedEvaluation;
  std::size_t effectiveRows = 0;
  std::size_t distinctWritePoses = 0;
  std::uint64_t totalRefs = 0;
  std::uint64_t priorRefs = 0;
  std::uint64_t unmappedRefs = 0;
  std::vector<AnchorHitBlock> hit;
};

inline constexpr std::size_t kTlsSupportCount = 5;
using TlsSupport5 = std::array<Eigen::Vector3d, kTlsSupportCount>;
inline bool computeTls5SupportGradients(const TlsSupport5 & points,
                                        const Eigen::Vector3d & query,
                                        const Eigen::Vector3d & normal,
                                        const PlaneFitEigen & fit,
                                        TlsSupport5 & gradients)
{
  const double gap1 = fit.lambda1 - fit.lambda0;
  const double gap2 = fit.lambda2 - fit.lambda0;
  const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() * fit.lambda2;
  const bool separated = gap1 > tolerance && gap2 > tolerance;
  if (!separated)
    return false;
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  for (const auto & point : points)
    center += point - points.front();
  center = points.front() + center / static_cast<double>(points.size());
  const Eigen::Vector3d offset = query - center;
  const Eigen::Vector3d tilt = (fit.e1.dot(offset) / gap1) * fit.e1 + (fit.e2.dot(offset) / gap2) * fit.e2;
  for (std::size_t j = 0; j < points.size(); ++j) {
    const Eigen::Vector3d arm = points[j] - center;
    gradients[j] = -(1.0 / kTlsSupportCount + tilt.dot(arm)) * normal - normal.dot(arm) * tilt;
  }
  return true;
}

// One committed row against its five supports. The filter's row carries the plane's float coefficients, so
// h is built from that same normal. The plane's own derivatives need the normal the fit's double e1 and e2
// are orthogonal to, which the float coefficients are only to single precision: tlsNormal is their cross
// product, pointing the way the applied normal does.
struct WitnessRowTerms
{
  fe::Vector6d h;             // the pose columns of the row as the filter applied it
  Eigen::Vector3d tlsNormal;  // unit normal of the fitted plane, in double
  TlsSupport5 gradients;      // residual derivative with respect to each support point
  bool differentiable = false;
};

// arm is the scan point in the IMU frame; rot and pos are the pose the row was linearized at.
inline WitnessRowTerms witnessRowTerms(const TlsSupport5 & points,
                                       const PlaneFitEigen & fit,
                                       const Eigen::Vector3d & appliedNormal,
                                       const Eigen::Vector3d & arm,
                                       const Eigen::Matrix3d & rot,
                                       const Eigen::Vector3d & pos)
{
  WitnessRowTerms terms;
  terms.h << appliedNormal, arm.cross(rot.transpose() * appliedNormal);
  terms.tlsNormal = fit.e1.cross(fit.e2).normalized();
  if (terms.tlsNormal.dot(appliedNormal) < 0.0)
    terms.tlsNormal = -terms.tlsNormal;
  terms.differentiable = computeTls5SupportGradients(points, rot * arm + pos, terms.tlsNormal, fit, terms.gradients);
  return terms;
}

using GainLeft18x6 = Eigen::Matrix<double, fe::kLiveUpdateDim, 6>;
inline constexpr int kLidarJacobianCols = 12;
inline constexpr int kFilterTangentDim = 23;
using LidarLift = Eigen::Matrix<double, kLidarJacobianCols, 6>;
using GainProjection = Eigen::Matrix<double, fe::kLiveUpdateDim, kFilterTangentDim>;
inline LidarLift lidarPoseLift(const Eigen::Matrix3d & rot,
                               const Eigen::Matrix3d & extrinsicRot,
                               const Eigen::Vector3d & extrinsicPos,
                               bool estimateExtrinsics)
{
  LidarLift lift = LidarLift::Zero();
  lift.topRows<6>().setIdentity();
  if (estimateExtrinsics) {
    lift.block<3, 3>(6, 0) = -extrinsicRot.transpose() * fe::skewSymmetric(extrinsicPos) * rot.transpose();
    lift.block<3, 3>(6, 3) = extrinsicRot.transpose();
    lift.bottomLeftCorner<3, 3>() = rot.transpose();
  }
  return lift;
}

// projection combines the actually applied consider projection, tangent reset and live-state rows.
inline GainLeft18x6 largeRowGainLeft(const GainProjection & projection,
                                     const Eigen::Matrix<double, kFilterTangentDim, kLidarJacobianCols> & solved,
                                     const LidarLift & lift)
{
  return projection * solved * lift;
}

inline GainLeft18x6 smallRowGainLeft(const GainProjection & projection,
                                     const Eigen::Matrix<double, kFilterTangentDim, kFilterTangentDim> & prior,
                                     const LidarLift & lift,
                                     const fe::Matrix6d & poseGram,
                                     double rowVariance)
{
  const Eigen::Matrix<double, kFilterTangentDim, 6> scaled = prior.leftCols<kLidarJacobianCols>() * lift / rowVariance;
  const fe::Matrix6d right =
    fe::Matrix6d::Identity() + poseGram * (lift.transpose() * scaled.topRows<kLidarJacobianCols>());
  return right.transpose().partialPivLu().solve((projection * scaled).transpose()).transpose();
}
}  // namespace fast_lio
