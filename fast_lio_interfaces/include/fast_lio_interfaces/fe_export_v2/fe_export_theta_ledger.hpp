// fe_export_theta_ledger.hpp — the prior covariance of the calibration parameters an exported relative
// pose is sensitive to.
//
// Export Contract v2 evidence carries a Jacobian over parameter groups (extrinsics, head time
// offset) and, for each group, a reference to the calibration it was linearized at. A consumer
// weighs a group the front end reports as known by that calibration's own uncertainty. The only
// source of it is the profile's calibration ledger, calibration/lidar_estimate_params.yaml: the
// launch passes its tangent scales and one digest of the file and of the nominal extrinsics it is
// applied with to the nodes (fe_calibration_ledger.*), and nothing else in the configuration
// repeats them. The producer weighs its own diagnostics with the same prior.
//
// A group is given a prior only when its reference is the one this ledger makes
// (fe_export_v2::makeLedgerCalibrationRef, which the front end stamps its groups with), so evidence
// linearized at another calibration is never weighed with this one's uncertainty. The tilt
// accelerometer-bias group has no ledger entry: evidence that is sensitive to it as a known
// group gets no prior.
//
// The wheel odometer's rigid extrinsic (lever arm and mounting rotation) is the one group the ledger
// does not weigh: the front end exports its columns in units of their own standard deviation, so its
// prior is the unit matrix, with a ledger or without one. It is given that prior only when its
// reference is fe_export_v2::makeUnitWheelCalibrationRef().
//
// Pure C++ and Eigen.
#pragma once

#include <Eigen/Core>

#include <cmath>
#include <fast_lio_interfaces/fe_export_v2/fe_export_contract_v2.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace lio_slam_core
{

/// The ledger as the launch passes it. Without one, present is false and the rest is unread.
struct ThetaLedgerConfig
{
  bool present = false;
  std::string refTag;        ///< sha256 of the ledger file and the nominal extrinsics, 64 hex digits
  double transSigmaM = 0.0;  ///< tangent_scale.trans_m
  double rotSigmaDeg = 0.0;  ///< tangent_scale.rot_deg
  double tauSigmaS = 0.0;    ///< tangent_scale.tau_s
};

class ThetaLedgerProvider
{
public:
  ThetaLedgerProvider() = default;

  /// Throws std::invalid_argument for a present ledger whose digest is not 64 hex digits or whose
  /// scales are not finite and positive.
  explicit ThetaLedgerProvider(const ThetaLedgerConfig & config) : present_(config.present)
  {
    if (!present_) {
      return;
    }
    if (!fe_export_v2::parseHash256Hex(config.refTag, digest_)) {
      throw std::invalid_argument("fe_calibration_ledger.ref_tag must be 64 hex digits");
    }
    requireScale("fe_calibration_ledger.trans_m", config.transSigmaM);
    requireScale("fe_calibration_ledger.rot_deg", config.rotSigmaDeg);
    requireScale("fe_calibration_ledger.tau_s", config.tauSigmaS);
    constexpr double kRadPerDeg = M_PI / 180.0;
    transVariance_ = config.transSigmaM * config.transSigmaM;
    rotVariance_ = config.rotSigmaDeg * kRadPerDeg * config.rotSigmaDeg * kRadPerDeg;
    tauVariance_ = config.tauSigmaS * config.tauSigmaS;
  }

  bool present() const noexcept { return present_; }

  /// Sigma_Theta over the evidence's parameter columns, for synthesizeRelativeCovariance(): the
  /// ledger's variances (the wheel group's unit variances) on the diagonal of every known group the
  /// evidence is sensitive to, zero elsewhere. There are no cross terms between groups. Each group
  /// marked kProvenIndependent is weighed at 1x (statistically independent of every other group);
  /// the C groups marked kKnown (unknown mutual correlation) are each weighed C times so that
  /// C * sum_{g in coupled}(J_g S_g J_g^T) + sum_{g in indep}(J_g S_g J_g^T) Loewner-bounds the
  /// covariance of their sum. Empty when the evidence is sensitive to a group this provider has no
  /// prior for. The evidence has passed validateRelativeEvidenceV2().
  std::optional<Eigen::MatrixXd> priorFor(const fe_export_v2::RelativeEvidenceV2 & evidence) const
  {
    using fe_export_v2::SourceRelationship;
    std::vector<const fe_export_v2::ThetaColumnGroup *> coupled;
    std::vector<const fe_export_v2::ThetaColumnGroup *> independent;
    for (const fe_export_v2::ThetaColumnGroup & group : evidence.thetaLayout) {
      if (group.relationship != SourceRelationship::kKnown &&
          group.relationship != SourceRelationship::kProvenIndependent) {
        continue;  // weighed by its own bound, or refused, by the synthesizer
      }
      if (evidence.jTheta.middleCols(group.colOffset, group.colDim).squaredNorm() == 0.0) {
        continue;
      }
      if (!hasPriorOf(group)) {
        return std::nullopt;
      }
      if (group.relationship == SourceRelationship::kProvenIndependent) {
        independent.push_back(&group);
      } else {
        coupled.push_back(&group);
      }
    }
    const Eigen::Index cols = evidence.thetaCols;
    Eigen::MatrixXd prior = Eigen::MatrixXd::Zero(cols, cols);
    const double coupledInflation = static_cast<double>(coupled.size());
    for (const fe_export_v2::ThetaColumnGroup * group : coupled) {
      fillGroup(*group, coupledInflation, prior);
    }
    for (const fe_export_v2::ThetaColumnGroup * group : independent) {
      fillGroup(*group, 1.0, prior);
    }
    return prior;
  }

private:
  static void requireScale(const char * name, double value)
  {
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument(std::string(name) + " must be finite and positive");
    }
  }

  /// The wheel group refers to its unit prior; any other group to this ledger, when there is one
  /// and it has an entry for the group.
  bool hasPriorOf(const fe_export_v2::ThetaColumnGroup & group) const
  {
    if (group.kind == fe_export_v2::ThetaGroupKind::kWheelRigidExtrinsic) {
      return group.calibrationRef == fe_export_v2::makeUnitWheelCalibrationRef();
    }
    return present_ && fe_export_v2::ledgerItemsOf(group.kind) != nullptr &&
           group.calibrationRef == fe_export_v2::makeLedgerCalibrationRef(group.kind, digest_);
  }

  /// Extrinsic groups are [translation (3, m); rotation (3, rad)]; the time offset is one column (s);
  /// the wheel group's columns are each in units of their own standard deviation.
  void fillGroup(const fe_export_v2::ThetaColumnGroup & group, double inflation, Eigen::MatrixXd & prior) const
  {
    const Eigen::Index offset = group.colOffset;
    if (group.kind == fe_export_v2::ThetaGroupKind::kWheelRigidExtrinsic) {
      prior.diagonal().segment(offset, group.colDim).setConstant(inflation);
      return;
    }
    if (group.kind == fe_export_v2::ThetaGroupKind::kHeadTimeOffset) {
      prior(offset, offset) = inflation * tauVariance_;
      return;
    }
    for (Eigen::Index axis = 0; axis < fe_export_v2::kPositionDim; ++axis) {
      prior(offset + axis, offset + axis) = inflation * transVariance_;
      prior(offset + fe_export_v2::kPositionDim + axis, offset + fe_export_v2::kPositionDim + axis) =
        inflation * rotVariance_;
    }
  }

  bool present_ = false;
  fe_export_v2::Hash256 digest_{};
  double transVariance_ = 0.0;  ///< m^2
  double rotVariance_ = 0.0;    ///< rad^2
  double tauVariance_ = 0.0;    ///< s^2
};

}  // namespace lio_slam_core
