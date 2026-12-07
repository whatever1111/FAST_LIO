#pragma once

// The inline definitions of fe_export_contract_v2.hpp, which includes this file last. This file includes
// that header back so that it also compiles when a consumer reaches it first; #pragma once ends the
// recursion, and that one include cycle is intended.

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fast_lio_interfaces/fe_export_v2/fe_export_contract_v2.hpp>  // NOLINT(misc-header-include-cycle)
#include <limits>

namespace lio_slam_core::fe_export_v2
{
namespace detail::contract
{

inline constexpr std::size_t kSha256BlockBytes = 64;
inline constexpr std::size_t kSha256Rounds = 64;
inline constexpr std::size_t kSha256StateWords = 8;
inline constexpr std::size_t kSha256MessageWords = 16;
inline constexpr std::size_t kSha256PadThreshold = 56;
inline constexpr std::uint32_t kBitsPerByte = 8;
inline constexpr std::uint32_t kByteMask = 0xffU;
inline constexpr std::uint32_t kShiftByte1 = 8;
inline constexpr std::uint32_t kShiftByte2 = 16;
inline constexpr std::uint32_t kShiftByte3 = 24;
inline constexpr std::size_t kStateIdx5 = 5;
inline constexpr std::size_t kStateIdx7 = 7;

// FIPS 180-4 SHA-256 round constants.
inline constexpr std::array<std::uint32_t, kSha256Rounds> kSha256K = {
  0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
  0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
  0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
  0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
  0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
  0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
  0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
  0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

inline constexpr std::array<std::uint32_t, kSha256StateWords> kSha256InitState = {
  0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU, 0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};

inline constexpr std::uint32_t rotr32(std::uint32_t x, std::uint32_t n) noexcept
{
  constexpr std::uint32_t kWordBits = 32;
  return (x >> n) | (x << (kWordBits - n));
}

class Sha256Hasher
{
public:
  Sha256Hasher() noexcept = default;

  void update(const std::uint8_t * data, std::size_t len) noexcept
  {
    if (data == nullptr || len == 0) {
      return;
    }
    totalBytes_ += static_cast<std::uint64_t>(len);
    std::size_t offset = 0;
    if (bufLen_ > 0) {
      const std::size_t take = std::min(len, kSha256BlockBytes - bufLen_);
      std::memcpy(buffer_.data() + bufLen_, data, take);
      bufLen_ += take;
      offset += take;
      if (bufLen_ == kSha256BlockBytes) {
        compress(buffer_.data());
        bufLen_ = 0;
      }
    }
    while (offset + kSha256BlockBytes <= len) {
      compress(data + offset);
      offset += kSha256BlockBytes;
    }
    if (offset < len) {
      const std::size_t rem = len - offset;
      std::memcpy(buffer_.data(), data + offset, rem);
      bufLen_ = rem;
    }
  }

  void updateStringWithNul(const std::string & text) noexcept
  {
    if (!text.empty()) {
      update(reinterpret_cast<const std::uint8_t *>(text.data()), text.size());
    }
    const std::uint8_t nul = 0;
    update(&nul, 1);
  }

  void updateDoubleLe(double value) noexcept
  {
    static_assert(sizeof(double) == sizeof(std::uint64_t) && std::numeric_limits<double>::is_iec559,
                  "IEEE-754 64-bit double required");
    const double canonical = (value == 0.0) ? 0.0 : value;
    std::uint64_t bits = 0;
    std::memcpy(&bits, &canonical, sizeof(bits));
    std::array<std::uint8_t, sizeof(std::uint64_t)> leBytes{};
    for (std::size_t i = 0; i < leBytes.size(); ++i) {
      leBytes[i] = static_cast<std::uint8_t>((bits >> (i * kBitsPerByte)) & kByteMask);
    }
    update(leBytes.data(), leBytes.size());
  }

  Hash256 finalize() noexcept
  {
    constexpr std::uint8_t kPadByte = 0x80U;
    const std::uint64_t totalBits = totalBytes_ * kBitsPerByte;
    buffer_[bufLen_++] = kPadByte;
    if (bufLen_ > kSha256PadThreshold) {
      std::memset(buffer_.data() + bufLen_, 0, kSha256BlockBytes - bufLen_);
      compress(buffer_.data());
      bufLen_ = 0;
    }
    std::memset(buffer_.data() + bufLen_, 0, kSha256PadThreshold - bufLen_);
    for (std::size_t i = 0; i < sizeof(std::uint64_t); ++i) {
      const std::size_t shift = (sizeof(std::uint64_t) - 1 - i) * kBitsPerByte;
      buffer_[kSha256PadThreshold + i] = static_cast<std::uint8_t>((totalBits >> shift) & kByteMask);
    }
    compress(buffer_.data());
    bufLen_ = 0;

    Hash256 digest{};
    constexpr std::size_t kWordBytes = 4;
    for (std::size_t i = 0; i < kSha256StateWords; ++i) {
      const std::uint32_t w = state_[i];
      digest[i * kWordBytes + 0] = static_cast<std::uint8_t>((w >> kShiftByte3) & kByteMask);
      digest[i * kWordBytes + 1] = static_cast<std::uint8_t>((w >> kShiftByte2) & kByteMask);
      digest[i * kWordBytes + 2] = static_cast<std::uint8_t>((w >> kShiftByte1) & kByteMask);
      digest[i * kWordBytes + 3] = static_cast<std::uint8_t>(w & kByteMask);
    }
    return digest;
  }

private:
  void compress(const std::uint8_t * block) noexcept
  {
    constexpr std::uint32_t kRotSigma0A = 7;
    constexpr std::uint32_t kRotSigma0B = 18;
    constexpr std::uint32_t kShiftSigma0 = 3;
    constexpr std::uint32_t kRotSigma1A = 17;
    constexpr std::uint32_t kRotSigma1B = 19;
    constexpr std::uint32_t kShiftSigma1 = 10;
    constexpr std::uint32_t kRotCapSigma0A = 2;
    constexpr std::uint32_t kRotCapSigma0B = 13;
    constexpr std::uint32_t kRotCapSigma0C = 22;
    constexpr std::uint32_t kRotCapSigma1A = 6;
    constexpr std::uint32_t kRotCapSigma1B = 11;
    constexpr std::uint32_t kRotCapSigma1C = 25;
    constexpr std::size_t kWordBytes = 4;
    constexpr std::size_t kLag2 = 2;
    constexpr std::size_t kLag7 = 7;
    constexpr std::size_t kLag15 = 15;
    constexpr std::size_t kLag16 = 16;

    std::array<std::uint32_t, kSha256Rounds> w{};
    for (std::size_t i = 0; i < kSha256MessageWords; ++i) {
      const std::size_t off = i * kWordBytes;
      w[i] = (static_cast<std::uint32_t>(block[off + 0]) << kShiftByte3) |
             (static_cast<std::uint32_t>(block[off + 1]) << kShiftByte2) |
             (static_cast<std::uint32_t>(block[off + 2]) << kShiftByte1) | static_cast<std::uint32_t>(block[off + 3]);
    }
    for (std::size_t i = kSha256MessageWords; i < kSha256Rounds; ++i) {
      const std::uint32_t s0 =
        rotr32(w[i - kLag15], kRotSigma0A) ^ rotr32(w[i - kLag15], kRotSigma0B) ^ (w[i - kLag15] >> kShiftSigma0);
      const std::uint32_t s1 =
        rotr32(w[i - kLag2], kRotSigma1A) ^ rotr32(w[i - kLag2], kRotSigma1B) ^ (w[i - kLag2] >> kShiftSigma1);
      w[i] = w[i - kLag16] + s0 + w[i - kLag7] + s1;
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[kStateIdx5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[kStateIdx7];

    for (std::size_t i = 0; i < kSha256Rounds; ++i) {
      const std::uint32_t s1 = rotr32(e, kRotCapSigma1A) ^ rotr32(e, kRotCapSigma1B) ^ rotr32(e, kRotCapSigma1C);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
      const std::uint32_t s0 = rotr32(a, kRotCapSigma0A) ^ rotr32(a, kRotCapSigma0B) ^ rotr32(a, kRotCapSigma0C);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = s0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[kStateIdx5] += f;
    state_[6] += g;
    state_[kStateIdx7] += h;
  }

  std::array<std::uint32_t, kSha256StateWords> state_ = kSha256InitState;
  std::array<std::uint8_t, kSha256BlockBytes> buffer_{};
  std::size_t bufLen_ = 0;
  std::uint64_t totalBytes_ = 0;
};

inline bool isValidEndpoint(const EndpointSummary & ep) noexcept
{
  if (ep.stamp.clockDomain.empty()) {
    return false;
  }
  if (ep.construction != EndpointConstruction::kCommittedFeScan &&
      ep.construction != EndpointConstruction::kCausalImuReconstruction) {
    return false;
  }
  return ep.pOdomBase.allFinite() && isValidUnitQuaternion(ep.qOdomBase) && ep.timeJacobianOdom.allFinite();
}

inline bool isKnownOrIndependent(SourceRelationship rel) noexcept
{
  return rel == SourceRelationship::kKnown || rel == SourceRelationship::kProvenIndependent;
}

inline bool isSymmetricPsd6(const Matrix6d & mat) noexcept
{
  if (!mat.allFinite()) {
    return false;
  }
  if ((mat - mat.transpose()).cwiseAbs().maxCoeff() > kCovarianceSymmetryTolerance) {
    return false;
  }
  const Matrix6d sym = 0.5 * (mat + mat.transpose());
  const Eigen::SelfAdjointEigenSolver<Matrix6d> solver(sym, Eigen::EigenvaluesOnly);
  if (solver.info() != Eigen::Success) {
    return false;
  }
  return solver.eigenvalues().minCoeff() >= kCovariancePsdMinEigenTolerance;
}

}  // namespace detail::contract

inline bool validateBoundBlock(const BoundBlock & bound, std::size_t expectedDim) noexcept
{
  if (bound.kind == BoundKind::kUnknown) {
    return bound.lower.empty() && bound.upper.empty();
  }
  if (bound.kind != BoundKind::kFiniteComponentBound) {
    return false;
  }
  if (expectedDim == 0 || !isNonZeroBytes(bound.sourceRef)) {
    return false;
  }
  if (bound.lower.size() != expectedDim || bound.upper.size() != expectedDim) {
    return false;
  }
  for (std::size_t i = 0; i < expectedDim; ++i) {
    const double lo = bound.lower[i];
    const double hi = bound.upper[i];
    if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
      return false;
    }
  }
  return true;
}

inline ValidateStatus validateThetaLayout(std::uint16_t thetaCols,
                                          const std::vector<ThetaColumnGroup> & thetaLayout) noexcept
{
  if (thetaCols > static_cast<std::uint16_t>(kMaxThetaCols)) {
    return ValidateStatus::kThetaColCapacityExceeded;
  }

  std::uint32_t cursor = 0;
  for (const ThetaColumnGroup & group : thetaLayout) {
    const std::uint16_t expectedDim = expectedThetaGroupDim(group.kind);
    if (expectedDim == 0 || group.colDim != expectedDim) {
      return ValidateStatus::kThetaLayoutMismatch;
    }
    const std::uint32_t endCol = static_cast<std::uint32_t>(group.colOffset) + static_cast<std::uint32_t>(group.colDim);
    if (endCol > static_cast<std::uint32_t>(kMaxThetaCols)) {
      return ValidateStatus::kThetaColCapacityExceeded;
    }
    if (static_cast<std::uint32_t>(group.colOffset) != cursor) {
      return ValidateStatus::kThetaLayoutMismatch;
    }
    if (!isValidSourceRelationship(group.relationship)) {
      return ValidateStatus::kInvalidRelationship;
    }
    if (!isNonZeroBytes(group.calibrationRef) || !validateBoundBlock(group.bound, group.colDim)) {
      return ValidateStatus::kInvalidBoundBlock;
    }
    cursor = endCol;
  }
  if (cursor != static_cast<std::uint32_t>(thetaCols)) {
    return ValidateStatus::kThetaLayoutMismatch;
  }
  return ValidateStatus::kOk;
}

inline ValidateStatus validateRelativeEvidenceV2(const RelativeEvidenceV2 & ev) noexcept
{
  if (ev.contractVersion != kContractVersionV2) {
    return ValidateStatus::kUnsupportedContractVersion;
  }
  if ((ev.availability != Availability::kAvailable && ev.availability != Availability::kNotAvailable) ||
      (ev.health != FrontendHealth::kHealthy && ev.health != FrontendHealth::kDegraded &&
       ev.health != FrontendHealth::kLost)) {
    return ValidateStatus::kInvalidAvailabilityOrHealth;
  }

  // Q8 LOST invariant: LOST must never carry AVAILABLE or a reason other than kFrontendLost.
  if (ev.health == FrontendHealth::kLost &&
      (ev.availability != Availability::kNotAvailable || ev.unavailableReason != UnavailableReason::kFrontendLost)) {
    return ValidateStatus::kInvalidAvailabilityOrHealth;
  }

  if (ev.availability == Availability::kNotAvailable) {
    if (ev.unavailableReason == UnavailableReason::kNone) {
      return ValidateStatus::kInvalidAvailabilityOrHealth;
    }
    if (ev.hasNumericPayload || ev.thetaCols != 0 || ev.jTheta.cols() != 0 || !ev.sigmaStoch.isZero(0.0)) {
      return ValidateStatus::kNumericPayloadForbiddenWhenUnavailable;
    }
    return ValidateStatus::kOk;
  }

  // Available path.
  if (ev.unavailableReason != UnavailableReason::kNone || !ev.hasNumericPayload ||
      (ev.boundMethod != BoundMethod::kStaticBlockCut && ev.boundMethod != BoundMethod::kExactSpatialKeyframe)) {
    return ValidateStatus::kInvalidAvailabilityOrHealth;
  }

  // Q3: check capacity before any layout or matrix indexing (never truncate).
  if (ev.thetaCols > static_cast<std::uint16_t>(kMaxThetaCols) || ev.jTheta.cols() > kMaxThetaCols) {
    return ValidateStatus::kThetaColCapacityExceeded;
  }

  // Q2: orthogonal stochastic relationship (0..3) and magnitude BoundBlock.
  if (!isValidSourceRelationship(ev.stochasticRelationship)) {
    return ValidateStatus::kInvalidRelationship;
  }
  if (!validateBoundBlock(ev.stochasticBound, static_cast<std::size_t>(kPoseTangentDim))) {
    return ValidateStatus::kInvalidBoundBlock;
  }
  for (const BoundBlock & rem : ev.linearizationRemainder) {
    if (!validateBoundBlock(rem, static_cast<std::size_t>(kPoseTangentDim))) {
      return ValidateStatus::kInvalidBoundBlock;
    }
  }

  const ValidateStatus layoutStatus = validateThetaLayout(ev.thetaCols, ev.thetaLayout);
  if (layoutStatus != ValidateStatus::kOk) {
    return layoutStatus;
  }
  if (ev.jTheta.rows() != kPoseTangentDim || ev.jTheta.cols() != static_cast<Eigen::Index>(ev.thetaCols)) {
    return ValidateStatus::kThetaLayoutMismatch;
  }

  if (!detail::contract::isValidEndpoint(ev.endpointA) || !detail::contract::isValidEndpoint(ev.endpointB) ||
      ev.endpointA.stamp.clockDomain != ev.endpointB.stamp.clockDomain ||
      ev.endpointA.stamp.clockEpoch != ev.endpointB.stamp.clockEpoch || ev.endpointA.stamp.ns > ev.endpointB.stamp.ns ||
      !ev.dRelBa.allFinite() || !isValidUnitQuaternion(ev.qRelBaBb)) {
    return ValidateStatus::kInvalidEndpointOrderOrQuaternion;
  }

  if (!detail::contract::isSymmetricPsd6(ev.sigmaStoch) || !ev.jTheta.allFinite()) {
    return ValidateStatus::kNonFiniteOrAsymmetricMatrix;
  }

  return ValidateStatus::kOk;
}

inline ValidateStatus mapWireJacobianTheta(std::uint16_t thetaCols,
                                           const std::vector<double> & flatRowMajor,
                                           JacobianThetaMatrix & out) noexcept
{
  if (thetaCols > static_cast<std::uint16_t>(kMaxThetaCols)) {
    return ValidateStatus::kThetaColCapacityExceeded;
  }
  const std::size_t expectedSize = static_cast<std::size_t>(kPoseTangentDim) * static_cast<std::size_t>(thetaCols);
  if (flatRowMajor.size() != expectedSize) {
    return ValidateStatus::kThetaLayoutMismatch;
  }
  if (thetaCols == 0) {
    out.resize(kPoseTangentDim, 0);
    return ValidateStatus::kOk;
  }
  const Eigen::Map<const Eigen::Matrix<double, kPoseTangentDim, Eigen::Dynamic, Eigen::RowMajor>> mapped(
    flatRowMajor.data(), kPoseTangentDim, static_cast<Eigen::Index>(thetaCols));
  if (!mapped.allFinite()) {
    return ValidateStatus::kNonFiniteOrAsymmetricMatrix;
  }
  out = mapped;
  return ValidateStatus::kOk;
}

inline Hash256 makeAdpCalibrationRef(const std::string & adpLedgerId,
                                     const std::string & parentFrame,
                                     const std::string & childFrame,
                                     const double * nominalMean,
                                     std::size_t nominalCount,
                                     const Hash256 & provenanceArtifactHash) noexcept
{
  if (nominalMean == nullptr && nominalCount > 0) {
    return Hash256{};
  }
  constexpr const char * kDomainTag = "lio-adp-calibration-ref-v1";
  constexpr std::size_t kDomainTagWithNulLen = 27;  // strlen("lio-adp-calibration-ref-v1") + 1

  detail::contract::Sha256Hasher hasher;
  hasher.update(reinterpret_cast<const std::uint8_t *>(kDomainTag), kDomainTagWithNulLen);
  hasher.updateStringWithNul(adpLedgerId);
  hasher.updateStringWithNul(parentFrame);
  hasher.updateStringWithNul(childFrame);
  for (std::size_t i = 0; i < nominalCount; ++i) {
    hasher.updateDoubleLe(nominalMean[i]);
  }
  hasher.update(provenanceArtifactHash.data(), provenanceArtifactHash.size());
  return hasher.finalize();
}

inline bool parseHash256Hex(const std::string & hex, Hash256 & out) noexcept
{
  constexpr int kHexBase = 16;
  constexpr int kTen = 10;
  const auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') {
      return c - '0';
    }
    return c >= 'a' && c <= 'f' ? c - 'a' + kTen : -1;
  };
  Hash256 parsed{};
  if (hex.size() != 2 * parsed.size()) {
    return false;
  }
  for (std::size_t index = 0; index < parsed.size(); ++index) {
    const int high = nibble(hex[2 * index]);
    const int low = nibble(hex[2 * index + 1]);
    if (high < 0 || low < 0) {
      return false;
    }
    parsed[index] = static_cast<std::uint8_t>(high * kHexBase + low);
  }
  out = parsed;
  return true;
}

inline const char * ledgerItemsOf(ThetaGroupKind kind) noexcept
{
  switch (kind) {
    case ThetaGroupKind::kPrimaryLidarImuExtrinsic:
      return "ADP-014+ADP-002";
    case ThetaGroupKind::kSecondaryHeadExtrinsic:
      return "ADP-047+ADP-048";
    case ThetaGroupKind::kHeadTimeOffset:
      return "ADP-001+ADP-015";
    case ThetaGroupKind::kTiltStaticAccelBias:
    case ThetaGroupKind::kWheelRigidExtrinsic:
    case ThetaGroupKind::kUnspecified:
      break;
  }
  return nullptr;
}

inline Hash256 makeLedgerCalibrationRef(ThetaGroupKind kind, const Hash256 & ledgerDigest) noexcept
{
  const char * const items = ledgerItemsOf(kind);
  if (items == nullptr) {
    return Hash256{};
  }
  return makeAdpCalibrationRef(std::string(items) + "@lidar_estimate_params.yaml", "", "", nullptr, 0, ledgerDigest);
}

inline Hash256 makeUnitWheelCalibrationRef() noexcept
{
  return makeAdpCalibrationRef("UNIT-PRIOR-WHEEL-RIGID-6D-V1", "imu", "wheel_odom", nullptr, 0, Hash256{});
}

inline Hash256 makeUnconfiguredLidarCalibrationRef(ThetaGroupKind kind) noexcept
{
  const char * const tag =
    (kind == ThetaGroupKind::kHeadTimeOffset) ? "UNCONFIGURED-LIDAR-TAU-V1" : "UNCONFIGURED-LIDAR-EXTR-V1";
  return makeAdpCalibrationRef(tag, "imu", "lidar", nullptr, 0, Hash256{});
}

inline std::vector<ThetaColumnGroup>
makeFixedExtrinsicThetaLayout(const Hash256 & ledgerDigest, bool secondHead, SourceRelationship relationship)
{
  std::vector<ThetaColumnGroup> layout;
  const auto add = [&](ThetaGroupKind kind, std::uint8_t headIndex) {
    ThetaColumnGroup group;
    group.kind = kind;
    group.headIndex = headIndex;
    group.colOffset = static_cast<std::uint16_t>(layout.size() * kPoseTangentDim);
    group.colDim = kPoseTangentDim;
    group.calibrationRef = makeLedgerCalibrationRef(kind, ledgerDigest);
    group.relationship = relationship;
    layout.push_back(group);
  };
  add(ThetaGroupKind::kPrimaryLidarImuExtrinsic, 1);
  if (secondHead) {
    constexpr std::uint8_t kSecondHeadIndex = 2;
    add(ThetaGroupKind::kSecondaryHeadExtrinsic, kSecondHeadIndex);
  }
  return layout;
}

inline SynthesizedRelativeCovariance
synthesizeRelativeCovariance(const RelativeEvidenceV2 & ev,
                             const Eigen::Ref<const Eigen::MatrixXd> & sigmaThetaPrior) noexcept
{
  SynthesizedRelativeCovariance out;
  out.validation = validateRelativeEvidenceV2(ev);
  if (out.validation != ValidateStatus::kOk || ev.availability != Availability::kAvailable) {
    return out;
  }

  Matrix6d sigmaKnown = Matrix6d::Zero();
  Vector6d boundedL1Radius = Vector6d::Zero();

  // 1. Stochastic channel gate (Q2 + Q5=A: UNKNOWN + BoundKind::kUnknown => inadmissible).
  if (detail::contract::isKnownOrIndependent(ev.stochasticRelationship)) {
    sigmaKnown = ev.sigmaStoch;
  } else if (ev.stochasticBound.kind == BoundKind::kFiniteComponentBound) {
    out.usedBoundedEnvelope = true;
    for (int i = 0; i < kPoseTangentDim; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      const double worstAbs =
        std::max(std::abs(ev.stochasticBound.lower[idx]), std::abs(ev.stochasticBound.upper[idx]));
      boundedL1Radius[i] += worstAbs;
    }
  } else {
    return out;
  }

  // Linearization remainder bounds (if declared).
  for (const BoundBlock & rem : ev.linearizationRemainder) {
    if (rem.kind == BoundKind::kFiniteComponentBound) {
      out.usedBoundedEnvelope = true;
      for (int i = 0; i < kPoseTangentDim; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        boundedL1Radius[i] += std::max(std::abs(rem.lower[idx]), std::abs(rem.upper[idx]));
      }
    } else {
      return out;
    }
  }

  // 2. Theta groups gate: split KNOWN/PROVEN_INDEPENDENT columns vs FINITE_COMPONENT_BOUND columns.
  std::array<int, static_cast<std::size_t>(kMaxThetaCols)> knownCols{};
  std::array<std::size_t, static_cast<std::size_t>(kMaxThetaCols)> knownGroupIdx{};
  std::array<bool, static_cast<std::size_t>(kMaxThetaCols)> knownGroupIndep{};
  std::size_t knownCount = 0;

  for (std::size_t gIdx = 0; gIdx < ev.thetaLayout.size(); ++gIdx) {
    const ThetaColumnGroup & group = ev.thetaLayout[gIdx];
    const auto jBlock = ev.jTheta.middleCols(group.colOffset, group.colDim);
    if (jBlock.squaredNorm() == 0.0) {
      continue;  // Zero sensitivity on this interval (e.g. stationary net extrinsic cancellation).
    }
    if (detail::contract::isKnownOrIndependent(group.relationship)) {
      if (sigmaThetaPrior.rows() != static_cast<Eigen::Index>(ev.thetaCols) ||
          sigmaThetaPrior.cols() != static_cast<Eigen::Index>(ev.thetaCols)) {
        return out;
      }
      const bool isIndep = (group.relationship == SourceRelationship::kProvenIndependent);
      for (std::uint16_t c = 0; c < group.colDim; ++c) {
        knownCols[knownCount] = static_cast<int>(group.colOffset + c);
        knownGroupIdx[knownCount] = gIdx;
        knownGroupIndep[knownCount] = isIndep;
        ++knownCount;
      }
    } else if (group.bound.kind == BoundKind::kFiniteComponentBound) {
      out.usedBoundedEnvelope = true;
      for (std::uint16_t c = 0; c < group.colDim; ++c) {
        const auto idx = static_cast<std::size_t>(c);
        const double worstAbs = std::max(std::abs(group.bound.lower[idx]), std::abs(group.bound.upper[idx]));
        boundedL1Radius += jBlock.col(c).cwiseAbs() * worstAbs;
      }
    } else {
      return out;  // Active sensitivity on an unbounded UNKNOWN parameter group => inadmissible.
    }
  }

  if (knownCount > 0) {
    using PriorSubMatrix =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, kMaxThetaCols, kMaxThetaCols>;
    const auto nKnown = static_cast<Eigen::Index>(knownCount);
    JacobianThetaMatrix jSub(kPoseTangentDim, nKnown);
    PriorSubMatrix pSub(nKnown, nKnown);
    for (std::size_t a = 0; a < knownCount; ++a) {
      const auto ia = static_cast<Eigen::Index>(a);
      jSub.col(ia) = ev.jTheta.col(knownCols[a]);
      for (std::size_t b = 0; b < knownCount; ++b) {
        const bool crossGroupIndep =
          (knownGroupIdx[a] != knownGroupIdx[b]) && (knownGroupIndep[a] || knownGroupIndep[b]);
        pSub(ia, static_cast<Eigen::Index>(b)) = crossGroupIndep ? 0.0 : sigmaThetaPrior(knownCols[a], knownCols[b]);
      }
    }
    if (!pSub.allFinite() || (pSub - pSub.transpose()).cwiseAbs().maxCoeff() > kCovarianceSymmetryTolerance) {
      return out;
    }
    const PriorSubMatrix pSym = 0.5 * (pSub + pSub.transpose());
    const Eigen::SelfAdjointEigenSolver<PriorSubMatrix> priorSolver(pSym, Eigen::EigenvaluesOnly);
    if (priorSolver.info() != Eigen::Success ||
        priorSolver.eigenvalues().minCoeff() < kCovariancePsdMinEigenTolerance) {
      return out;
    }
    sigmaKnown.noalias() += jSub * pSym * jSub.transpose();
  }

  sigmaKnown = (0.5 * (sigmaKnown + sigmaKnown.transpose())).eval();
  out.sigmaGaussian = sigmaKnown;

  // 3. Combine Gaussian part with SI-homogeneous Cauchy-Schwarz Loewner upper bound of bounded unknown-correlation
  //    terms: for |x_{b,i}| <= r_i with k_act = |{i : r_i > 0}|,
  //      E[x_b x_b^T] <= k_act * diag(r_0^2, ..., r_5^2),
  //      E[(x_g + x_b)(x_g + x_b)^T] <= 2 Sigma_g + 2 k_act diag(r^2) when k_act > 0.
  int kAct = 0;
  for (int i = 0; i < kPoseTangentDim; ++i) {
    if (boundedL1Radius[i] > 0.0) {
      ++kAct;
    }
  }
  if (out.usedBoundedEnvelope && kAct > 0) {
    Matrix6d sigmaBoundedUpper = Matrix6d::Zero();
    sigmaBoundedUpper.diagonal() = static_cast<double>(kAct) * boundedL1Radius.cwiseAbs2();
    const Matrix6d env = 2.0 * sigmaKnown + 2.0 * sigmaBoundedUpper;
    out.sigmaTotalUpper = 0.5 * (env + env.transpose());
  } else {
    out.sigmaTotalUpper = sigmaKnown;
  }
  out.admissible = true;
  return out;
}

inline Matrix6x12d makeRelativePoseJacobian(const Eigen::Matrix3d & rOdomA,
                                            const Eigen::Vector3d & pOdomA,
                                            const Eigen::Vector3d & pOdomB) noexcept
{
  const Eigen::Matrix3d rAT = rOdomA.transpose();
  const Eigen::Vector3d vAb = pOdomB - pOdomA;

  Matrix6x12d jAb = Matrix6x12d::Zero();
  jAb.block<kPositionDim, kPositionDim>(0, 0) = -rAT;
  jAb.block<kPositionDim, kRotationDim>(0, kPositionDim) = rAT * skewSymmetric(vAb);
  jAb.block<kPositionDim, kPositionDim>(0, kPoseTangentDim) = rAT;
  jAb.block<kRotationDim, kRotationDim>(kPositionDim, kPositionDim) = -rAT;
  jAb.block<kRotationDim, kRotationDim>(kPositionDim, kPoseTangentDim + kPositionDim) = rAT;
  return jAb;
}

inline Matrix6d makeOrthogonalMapV2ToGtsamRight(const Eigen::Matrix3d & rBaBb) noexcept
{
  const Eigen::Matrix3d rT = rBaBb.transpose();
  Matrix6d transform = Matrix6d::Zero();
  transform.block<kRotationDim, kRotationDim>(0, kPositionDim) = rT;
  transform.block<kPositionDim, kPositionDim>(kRotationDim, 0) = rT;
  return transform;
}

}  // namespace lio_slam_core::fe_export_v2
