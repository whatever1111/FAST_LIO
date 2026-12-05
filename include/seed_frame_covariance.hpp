// seed_frame_covariance.hpp — the filter's covariance in the odometry frame its first local seed defines.
//
// Until a map exists the filter's pose is known in a frame its start laid down: the origin where the platform
// started, the vertical the accelerometer mean levelled. The scan that seeds the local map then defines the
// odometry frame by its own pose: the map is written there and never revised. From that scan on an error of the
// seed's pose is no error of the state. It is a displacement of the frame, and the state's world-frame vectors
// take it instead: with alpha = R_s dtheta_s the rotation that brings the frame back onto the seed,
//
//   dp' = 0,   dtheta' = 0,   dv' = dv + [v_s]x alpha,   xi_g' = xi_g - B_g^T alpha,
//
// where xi_g are the gravity's two tangent coordinates and B_g the basis of its tangent plane (the gravity moves
// by M_g xi_g with M_g = -[g]x B_g, and by [g]x alpha under the frame's rotation). Biases and extrinsics are in
// the body's own frame and stay. The covariance follows as P' = L P L^T: what the attitude was uncertain by
// stays in the state as the uncertainty of the vertical and of the velocity's direction, with their
// correlations to everything else.
#pragma once

#include <Eigen/Core>

#include "ikfom_types.hpp"

namespace fast_lio
{
using SeedFrameMatrix = Eigen::Matrix<double, state_ikfom::DOF, state_ikfom::DOF>;

/// L of the header's note, for the filter's state at the seed.
inline SeedFrameMatrix seedFrameTransform(const state_ikfom & seed)
{
  constexpr int kPosition = 0, kRotation = 3, kVelocity = 12, kGravity = 21;
  const Eigen::Matrix3d rot = seed.rot.toRotationMatrix();
  S2 gravity = seed.grav;
  Eigen::Matrix<double, 3, 2> basis;
  gravity.S2_Bx(basis);
  SeedFrameMatrix transform = SeedFrameMatrix::Identity();
  transform.block<3, 3>(kPosition, kPosition).setZero();
  transform.block<3, 3>(kRotation, kRotation).setZero();
  transform.block<3, 3>(kVelocity, kRotation) = MTK::hat(seed.vel) * rot;
  transform.block<2, 3>(kGravity, kRotation) = -basis.transpose() * rot;
  return transform;
}

/// The covariance of the filter's state at the seed, in the frame the seed defines.
inline SeedFrameMatrix seedFrameCovariance(const state_ikfom & seed, const SeedFrameMatrix & covariance)
{
  const SeedFrameMatrix transform = seedFrameTransform(seed);
  const SeedFrameMatrix seeded = transform * covariance * transform.transpose();
  return 0.5 * (seeded + seeded.transpose());
}

/// Which seed defines the odometry frame: the first that takes points into a local map nothing else has placed.
/// A prior map delivered in its own frame, a start pose given from outside and a map rebuilt in a mission place
/// the frame without a seed's doing, and what the filter is unsure of there is no displacement of the frame. A
/// build that took no point defines nothing and leaves the next one to.
class OdometryFrameDefinition
{
public:
  /// The frame is one laid down otherwise: by a start pose given from outside, or by the map a rebuild continues.
  void placedOtherwise() { placed_ = true; }

  /// A seed was written, the map holding points after it or not, over an installed prior map or not. True when
  /// that seed defines the frame: the filter's covariance is then carried into it (seedFrameCovariance), once.
  bool seedDefines(bool mapHoldsPoints, bool priorInstalled)
  {
    if (!mapHoldsPoints)
      return false;
    const bool defines = !placed_ && !priorInstalled;
    placed_ = true;
    return defines;
  }

private:
  bool placed_ = false;
};
}  // namespace fast_lio
