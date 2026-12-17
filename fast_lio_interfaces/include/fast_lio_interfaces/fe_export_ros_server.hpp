#pragma once

// The front end's Export Contract v2 on ROS: one latest-value status topic and three services, served
// from a mutually exclusive callback group of their own. The companion behind them is the worker's; a
// service call returns when the worker has answered it. Request fields are checked here, at the entry;
// the worker and the companion see contract types only.

#include <rclcpp/rclcpp.hpp>
#if __has_include(<rclcpp/version.h>)
#include <rclcpp/version.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "fast_lio_interfaces/fe_export_v2/companion_async_worker.hpp"
#include "fast_lio_interfaces/msg/frontend_export_status.hpp"
#include "fast_lio_interfaces/srv/pin_frontend_base.hpp"
#include "fast_lio_interfaces/srv/query_frontend_relative.hpp"
#include "fast_lio_interfaces/srv/release_frontend_base.hpp"
#include "fast_lio_interfaces/stream_qos.hpp"

namespace fast_lio_interfaces
{

inline constexpr const char * kFeExportStatusTopic = "/lio_slam/fe_export_status";
inline constexpr const char * kFeExportPinService = "/_lio_fe_export/pin_base";
inline constexpr const char * kFeExportReleaseService = "/_lio_fe_export/release_base";
inline constexpr const char * kFeExportQueryService = "/_lio_fe_export/query_relative";

namespace fe_export_wire
{

namespace fe = lio_slam_core::fe_export_v2;

/// The wire counts health from 0 (healthy, degraded, lost); no statement travels as the value after.
inline std::uint8_t health(fe::FrontendHealth value)
{
  constexpr std::uint8_t kNoStatement = 3;
  return value == fe::FrontendHealth::kUnspecified ? kNoStatement
                                                   : static_cast<std::uint8_t>(static_cast<std::uint8_t>(value) - 1U);
}

/// 64 lowercase hex digits, as a calibration reference travels.
inline std::string hexFromHash256(const fe::Hash256 & hash)
{
  constexpr char kDigits[] = "0123456789abcdef";
  constexpr unsigned kNibbleBits = 4;
  constexpr unsigned kNibbleMask = 0xfU;
  std::string hex;
  hex.reserve(2 * hash.size());
  for (const std::uint8_t byte : hash) {
    hex.push_back(kDigits[byte >> kNibbleBits]);
    hex.push_back(kDigits[byte & kNibbleMask]);
  }
  return hex;
}

inline std::uint8_t pinError(fe::PinError error)
{
  using Response = srv::PinFrontendBase::Response;
  switch (error) {
    case fe::PinError::kNone:
      return Response::ERR_NONE;
    case fe::PinError::kFrontendLost:
      return Response::ERR_FRONTEND_LOST;
    case fe::PinError::kTargetBeforeCheckpointHorizon:
      return Response::ERR_BEFORE_CHECKPOINT_HORIZON;
    case fe::PinError::kTargetInFuture:
      return Response::ERR_AFTER_LATEST_COMMITTED;
    case fe::PinError::kClockDomainMismatch:
      return Response::ERR_CLOCK_DOMAIN_MISMATCH;
    case fe::PinError::kPinCapacityExceeded:
    case fe::PinError::kTrackerSlotQuotaExceeded:
    case fe::PinError::kCompanionResourceOverflow:
    case fe::PinError::kThetaColCapacityExceeded:
      return Response::ERR_PIN_CAPACITY_EXCEEDED;
    case fe::PinError::kConsumerSuperseded:
      return Response::ERR_CONSUMER_SUPERSEDED;
    case fe::PinError::kPriorMapSourceUnknown:
    case fe::PinError::kObservationIdConflict:
      break;
  }
  return Response::ERR_INVALID_STAMP;
}

/// Every reason has a value of its own on the wire.
inline std::uint8_t unavailableReason(fe::UnavailableReason reason)
{
  using Response = srv::QueryFrontendRelative::Response;
  switch (reason) {
    case fe::UnavailableReason::kNone:
      return Response::REASON_NONE;
    case fe::UnavailableReason::kDeadlineExceeded:
      return Response::REASON_DEADLINE_EXCEEDED;
    case fe::UnavailableReason::kResourceOverflow:
      return Response::REASON_RESOURCE_OVERFLOW;
    case fe::UnavailableReason::kSelfCheckFailed:
      return Response::REASON_SELF_CHECK_FAILED;
    case fe::UnavailableReason::kPriorMapSourceUnknown:
      return Response::REASON_PRIOR_MAP_SOURCE_UNKNOWN;
    case fe::UnavailableReason::kFrontendLost:
      return Response::REASON_FRONTEND_LOST;
    case fe::UnavailableReason::kThetaColCapacityExceeded:
      return Response::REASON_THETA_CAPACITY_EXCEEDED;
    case fe::UnavailableReason::kHistoryIncomplete:
      break;
  }
  return Response::REASON_EVICTED_FROM_WINDOW;
}

template<typename Array>
void rowMajorRotation(const Eigen::Quaterniond & rotation, Array & out)
{
  const Eigen::Matrix3d matrix = rotation.normalized().toRotationMatrix();
  std::size_t index = 0;
  for (int row = 0; row < fe::kRotationDim; ++row) {
    for (int column = 0; column < fe::kRotationDim; ++column) {
      out[index++] = matrix(row, column);
    }
  }
}

/// The parameter groups of an evidence. A group's finite bound travels as its half widths, by column: the
/// larger magnitude of its two ends, so that the symmetric interval the consumer reads contains it.
inline void thetaLayout(const fe::RelativeEvidenceV2 & evidence, srv::QueryFrontendRelative::Response & response)
{
  response.theta_cols = static_cast<std::uint8_t>(evidence.thetaCols);
  response.j_theta_row_major.assign(evidence.jTheta.data(), evidence.jTheta.data() + evidence.jTheta.size());
  response.theta_half_widths.assign(evidence.thetaCols, 0.0);
  for (const fe::ThetaColumnGroup & group : evidence.thetaLayout) {
    response.group_id.push_back(static_cast<std::uint8_t>(group.kind));
    response.group_col_offset.push_back(static_cast<std::uint8_t>(group.colOffset));
    response.group_dim.push_back(static_cast<std::uint8_t>(group.colDim));
    response.group_relationship.push_back(static_cast<std::uint8_t>(group.relationship));
    response.group_cross_independent.push_back(group.relationship == fe::SourceRelationship::kProvenIndependent);
    response.group_calibration_ref.push_back(hexFromHash256(group.calibrationRef));
    response.group_bound_kind.push_back(static_cast<std::uint8_t>(group.bound.kind));
    if (group.bound.kind == fe::BoundKind::kFiniteComponentBound) {
      const std::size_t columns = std::min(group.bound.lower.size(), group.bound.upper.size());
      for (std::size_t column = 0; column < columns; ++column) {
        response.theta_half_widths[group.colOffset + column] =
          std::max(std::abs(group.bound.lower[column]), std::abs(group.bound.upper[column]));
      }
    }
  }
}

inline void evidence(const fe::RelativeEvidenceV2 & evidence, srv::QueryFrontendRelative::Response & response)
{
  using Response = srv::QueryFrontendRelative::Response;
  response.export_epoch = evidence.exportEpoch;
  response.health = health(evidence.health);
  if (evidence.availability != fe::Availability::kAvailable) {
    response.availability = Response::AVAIL_NOT_AVAILABLE;
    response.unavailable_reason = unavailableReason(evidence.unavailableReason);
    return;
  }
  response.availability = Response::AVAIL_AVAILABLE;
  response.unavailable_reason = Response::REASON_NONE;
  response.bound_method = evidence.boundMethod == fe::BoundMethod::kExactSpatialKeyframe
                            ? Response::BOUND_EXACT_SPATIAL_KEYFRAME
                            : Response::BOUND_NONE;
  response.stamp_a_ns = evidence.endpointA.stamp.ns;
  response.stamp_b_ns = evidence.endpointB.stamp.ns;
  rowMajorRotation(evidence.endpointA.qOdomBase, response.r_odom_a_row_major);
  rowMajorRotation(evidence.qRelBaBb, response.r_ba_bb_row_major);
  std::copy_n(evidence.dRelBa.data(), fe::kPositionDim, response.p_ba_bb_m.begin());
  response.stochastic_relationship = static_cast<std::uint8_t>(evidence.stochasticRelationship);
  std::size_t entry = 0;
  for (int row = 0; row < fe::kPoseTangentDim; ++row) {
    for (int column = 0; column < fe::kPoseTangentDim; ++column) {
      response.sigma_stoch_row_major[entry++] = evidence.sigmaStoch(row, column);
    }
  }
  thetaLayout(evidence, response);
}

}  // namespace fe_export_wire

class FeExportRosServer
{
public:
  using StatusMsg = msg::FrontendExportStatus;
  using PinSrv = srv::PinFrontendBase;
  using ReleaseSrv = srv::ReleaseFrontendBase;
  using QuerySrv = srv::QueryFrontendRelative;

  /// Configures the worker and connects it. The worker outlives the server; it is started, or left to
  /// carry everything out inline, by its owner.
  FeExportRosServer(rclcpp::Node & node,
                    fast_lio::CompanionAsyncWorker & worker,
                    const lio_slam_core::fe_export_v2::CompanionConfig & config,
                    std::uint64_t producerBootId)
      : worker_(worker),
        clockDomain_(config.clockDomain),
        producerBootId_(producerBootId),
        group_(node.create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive))
  {
    const auto status = node.create_publisher<StatusMsg>(kFeExportStatusTopic, latestValueQos());
    worker_.configure(config, producerBootId, [status, domain = clockDomain_](const fast_lio::CompanionStatus & now) {
      StatusMsg message;
      message.schema_version = StatusMsg::SCHEMA_VERSION;
      message.producer_boot_id = now.producerBootId;
      message.export_epoch = now.exportEpoch;
      message.health = fe_export_wire::health(now.health);
      message.complete_through_ns = now.completeThroughNs;
      message.oldest_checkpoint_ns = now.oldestCheckpointNs;
      message.free_pinned_slots = now.freePinnedSlots;
      message.clock_domain = domain;
      message.status_revision = now.revision;
      status->publish(message);
    });
#if defined(RCLCPP_VERSION_MAJOR) && RCLCPP_VERSION_MAJOR >= 28
    const rclcpp::ServicesQoS serviceQos;
#else
    const auto & serviceQos = rmw_qos_profile_services_default;
#endif
    pin_ = node.create_service<PinSrv>(
      kFeExportPinService,
      [this](const std::shared_ptr<PinSrv::Request> request, std::shared_ptr<PinSrv::Response> response) {
        onPin(*request, *response);
      },
      serviceQos,
      group_);
    release_ = node.create_service<ReleaseSrv>(
      kFeExportReleaseService,
      [this](const std::shared_ptr<ReleaseSrv::Request> request, std::shared_ptr<ReleaseSrv::Response> response) {
        onRelease(*request, *response);
      },
      serviceQos,
      group_);
    query_ = node.create_service<QuerySrv>(
      kFeExportQueryService,
      [this](const std::shared_ptr<QuerySrv::Request> request, std::shared_ptr<QuerySrv::Response> response) {
        onQuery(*request, *response);
      },
      serviceQos,
      group_);
  }

private:
  void onPin(const PinSrv::Request & request, PinSrv::Response & response)
  {
    namespace fe = lio_slam_core::fe_export_v2;
    fast_lio::CompanionRequest call;
    call.kind = fast_lio::CompanionRequestKind::kPin;
    call.consumerId = request.consumer_id;
    call.latestCommitted = request.pin_mode == PinSrv::Request::MODE_LATEST_COMMITTED;
    call.targetStampNs = request.target_stamp_ns;
    response.ok = false;
    response.producer_boot_id = producerBootId_;
    response.export_epoch = worker_.status().exportEpoch;
    if (otherProducer(request.expected_producer_boot_id)) {
      response.error_code = PinSrv::Response::ERR_PRODUCER_BOOT_MISMATCH;
      return;
    }
    if (request.consumer_role == PinSrv::Request::ROLE_YAW_TRACKER) {
      call.role = fe::ConsumerRole::kYawTracker;
    } else if (request.consumer_role == PinSrv::Request::ROLE_GNSS_ALIGNMENT) {
      call.role = fe::ConsumerRole::kGnssAlignment;
    } else if (request.consumer_role == PinSrv::Request::ROLE_BACKEND_KEYFRAME) {
      call.role = fe::ConsumerRole::kGraphBackend;
    }
    const bool atStamp = request.pin_mode == PinSrv::Request::MODE_AT_STAMP;
    if (call.role == fe::ConsumerRole::kUnspecified || (!atStamp && !call.latestCommitted) ||
        (atStamp && request.target_stamp_ns <= 0)) {
      response.error_code = PinSrv::Response::ERR_INVALID_STAMP;
      return;
    }
    if (request.clock_domain != clockDomain_) {
      response.error_code = PinSrv::Response::ERR_CLOCK_DOMAIN_MISMATCH;
      return;
    }
    worker_.call(call);
    if (call.rejected) {
      response.error_code = PinSrv::Response::ERR_PIN_CAPACITY_EXCEEDED;
      return;
    }
    response.error_code = fe_export_wire::pinError(call.pin.error);
    response.ok = call.pin.error == fe::PinError::kNone;
    response.export_epoch = call.exportEpoch;
    response.base_handle_id = call.pin.receipt.pinHandleId;
    response.pinned_stamp_ns = call.pin.receipt.endpoint.stamp.ns;
  }

  // A request that names a front-end process names its handles too: this process's handle of the same
  // number is another base.
  bool otherProducer(std::uint64_t requestBootId) const noexcept
  {
    return requestBootId != 0 && requestBootId != producerBootId_;
  }

  void onRelease(const ReleaseSrv::Request & request, ReleaseSrv::Response & response)
  {
    response.producer_boot_id = producerBootId_;
    if (otherProducer(request.producer_boot_id)) {
      // Nothing of that process is held here, and nothing of this one is the caller's to release.
      response.ok = false;
      response.settled = true;
      response.export_epoch = worker_.status().exportEpoch;
      return;
    }
    fast_lio::CompanionRequest call;
    call.kind = fast_lio::CompanionRequestKind::kRelease;
    call.consumerId = request.consumer_id;
    call.handleA = request.base_handle_id;
    worker_.call(call);
    response.ok = !call.rejected && call.release == lio_slam_core::fe_export_v2::ReleaseStatus::kOk;
    // Whatever the companion answered, the handle holds nothing afterwards. A request the full queue
    // turned away never reached it: the slot may still be held, and the caller asks again.
    response.settled = !call.rejected || call.stopped;
    response.export_epoch = call.rejected ? worker_.status().exportEpoch : call.exportEpoch;
  }

  void onQuery(const QuerySrv::Request & request, QuerySrv::Response & response)
  {
    fast_lio::CompanionRequest call;
    call.handleA = request.base_handle_a;
    call.handleB = request.base_handle_b;
    call.targetStampNs = request.target_stamp_ns;
    const fast_lio::CompanionStatus now = worker_.status();
    response.availability = QuerySrv::Response::AVAIL_NOT_AVAILABLE;
    response.producer_boot_id = producerBootId_;
    response.export_epoch = now.exportEpoch;
    response.health = fe_export_wire::health(now.health);
    if (otherProducer(request.producer_boot_id)) {
      response.unavailable_reason = QuerySrv::Response::REASON_EPOCH_MISMATCH;
      return;
    }
    if (request.query_kind == QuerySrv::Request::QUERY_BETWEEN_PINS) {
      call.kind = fast_lio::CompanionRequestKind::kQueryBetweenPins;
    } else if (request.query_kind == QuerySrv::Request::QUERY_TO_STAMP) {
      call.kind = fast_lio::CompanionRequestKind::kQueryToStamp;
    } else if (request.query_kind == QuerySrv::Request::QUERY_TO_CURRENT) {
      call.kind = fast_lio::CompanionRequestKind::kQueryToCurrent;
    } else {
      response.unavailable_reason = QuerySrv::Response::REASON_INVALID_QUERY;
      return;
    }
    if (request.clock_domain != clockDomain_) {
      response.unavailable_reason = QuerySrv::Response::REASON_CLOCK_DOMAIN_MISMATCH;
      return;
    }
    worker_.call(call);
    if (call.rejected) {
      response.unavailable_reason = QuerySrv::Response::REASON_NOT_INITIALIZED;
      return;
    }
    fe_export_wire::evidence(call.evidence, response);
  }

  fast_lio::CompanionAsyncWorker & worker_;
  std::string clockDomain_;
  std::uint64_t producerBootId_;
  rclcpp::CallbackGroup::SharedPtr group_;
  rclcpp::Service<PinSrv>::SharedPtr pin_;
  rclcpp::Service<ReleaseSrv>::SharedPtr release_;
  rclcpp::Service<QuerySrv>::SharedPtr query_;
};

}  // namespace fast_lio_interfaces
