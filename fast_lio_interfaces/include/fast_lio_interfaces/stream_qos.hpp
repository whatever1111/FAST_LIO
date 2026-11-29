#pragma once

// QoS by consumer semantics (LIO-SLAM docs/CXX_ROS_CONVENTIONS.md). Each call site names its class:
//   completeSequenceQos  every sample matters (IMU, GNSS, twist, scans, poses, corrections)
//   latestValueQos       a later value fully replaces an earlier one (health views, displays)
//   snapshotQos          the current self-contained state for late joiners (identity, progress)
//   controlQos           commands, steps and end-of-stream: reliable, never replayed to late joiners
//   externalIngressQos   a reader of a writer outside this stack, where the guarantee starts

#include <rclcpp/qos.hpp>

#include <cstddef>
#include <string>

namespace fast_lio_interfaces
{
// A later value fully replaces an earlier one, so one is all a latest-value reader keeps.
inline constexpr std::size_t kLatestDepth = 1;
// A snapshot is self-contained; a late joiner needs only the current one.
inline constexpr std::size_t kSnapshotDepth = 1;

// Reliable within a bounded, contract-derived history. KeepLast, not KeepAll: a slow reader makes
// the writer drop its oldest unacknowledged sample rather than wait, and the reader's sequence
// ledger counts what it lost.
inline rclcpp::QoS completeSequenceQos(std::size_t depth)
{
  return rclcpp::QoS(rclcpp::KeepLast(depth)).reliable().durability_volatile();
}

inline rclcpp::QoS latestValueQos()
{
  return rclcpp::QoS(rclcpp::KeepLast(kLatestDepth)).best_effort().durability_volatile();
}

// Transient local is not intra-process capable: endpoints of this class disable intra-process.
inline rclcpp::QoS snapshotQos()
{
  return rclcpp::QoS(rclcpp::KeepLast(kSnapshotDepth)).reliable().transient_local();
}

// Volatile, so a late joiner never re-executes an old command.
inline rclcpp::QoS controlQos(std::size_t depth)
{
  return rclcpp::QoS(rclcpp::KeepLast(depth)).reliable().durability_volatile();
}

// A best-effort reader matches every offered reliability of a writer this stack does not own.
// Completeness is accounted from this reader on; what the writer lost before it is not.
inline rclcpp::QoS externalIngressQos(std::size_t depth)
{
  return rclcpp::QoS(rclcpp::KeepLast(depth)).best_effort().durability_volatile();
}

// The envelope endpoint of a canonical stream and its producer's progress snapshot. The plain
// canonical topic stays for external observers; production consumers read only the envelope.
inline std::string sequencedTopic(const std::string & topic)
{
  return topic + "/sequenced";
}
inline std::string progressTopic(const std::string & topic)
{
  return topic + "/progress";
}
}  // namespace fast_lio_interfaces
