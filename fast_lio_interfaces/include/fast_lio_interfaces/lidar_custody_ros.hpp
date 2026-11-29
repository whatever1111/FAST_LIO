#pragma once

#include <rclcpp/qos.hpp>

#include <array>
#include <cstdint>
#include <string>

#include "fast_lio_interfaces/sequence_ledger.hpp"
#include "fast_lio_interfaces/stream_qos.hpp"

namespace fast_lio_interfaces
{
inline constexpr std::size_t kLidarDataDepth = 5;
inline constexpr std::size_t kLidarAckDepth = 1;

inline rclcpp::QoS lidarCustodyQos(std::size_t depth)
{
  return completeSequenceQos(depth);
}
inline rclcpp::QoS lidarCustodyReaderQos(std::size_t depth)
{
  return completeSequenceReaderQos(depth);
}

inline bool isLidarCustodyQos(const rclcpp::QoS & qos, std::size_t depth)
{
  const auto & profile = qos.get_rmw_qos_profile();
  return profile.history == RMW_QOS_POLICY_HISTORY_KEEP_LAST && profile.depth == depth &&
         profile.reliability == RMW_QOS_POLICY_RELIABILITY_RELIABLE &&
         profile.durability == RMW_QOS_POLICY_DURABILITY_VOLATILE;
}
inline bool isLidarCustodyReaderQos(const rclcpp::QoS & qos, std::size_t depth)
{
  return isLidarCustodyQos(qos, depth + kReaderHistoryMargin);
}

inline std::array<std::uint8_t, 16> newLidarInstance()
{
  return newSourceInstance();
}

inline std::string lidarInstanceText(const std::array<std::uint8_t, 16> & id)
{
  return sourceInstanceText(id);
}
}  // namespace fast_lio_interfaces
