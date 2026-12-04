#pragma once

// Front-end node fixtures feed the IMU and wheel inputs through their sequence envelopes and give
// the node a source contract. The contract reproduces the reader depths these fixtures were
// written against, as a burst with no rate and no lateness: nothing in a fixture arrives late.

#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include <rclcpp/rclcpp.hpp>

#include <cstdint>
#include <fast_lio_interfaces/msg/imu_sample.hpp>
#include <fast_lio_interfaces/msg/twist_covariance_sample.hpp>
#include <fast_lio_interfaces/msg/twist_sample.hpp>
#include <fast_lio_interfaces/stream_qos.hpp>
#include <string>
#include <vector>

#include "wheel_speed_input.hpp"

namespace fast_lio_test
{
// The IMU and wheel histories the front end kept before its inputs had a source contract, and the
// lidar reader's default.
inline constexpr std::int64_t kImuFixtureDepth = 1000;
inline constexpr std::int64_t kWheelFixtureDepth = 2000;
inline constexpr std::int64_t kLidarFixtureDepth = 5;

inline std::vector<rclcpp::Parameter> streamContractForTest()
{
  std::vector<rclcpp::Parameter> out;
  const auto add = [&](const std::string & stream, std::int64_t burst) {
    out.emplace_back("stream_contract." + stream + ".rate_max_hz", 1.0);
    out.emplace_back("stream_contract." + stream + ".burst", burst);
    out.emplace_back("stream_contract." + stream + ".lateness_ms", 0.0);
  };
  add("imu", kImuFixtureDepth);
  add("wheel_twist", kWheelFixtureDepth);
  add("wheel_twist_cov", static_cast<std::int64_t>(fast_lio::kWheelSampleCapacity));
  add("lidar", kLidarFixtureDepth);
  return out;
}

// The lidar's range and angle noise, which the node refuses to start without: a profile states its own sensor's,
// and a node fixture gives these (the RS-Airy's, as the m20 profile states them).
inline std::vector<rclcpp::Parameter> fixtureLidarNoiseForTest()
{
  return {rclcpp::Parameter("lidar_noise.range_sigma_m", 0.015),
          rclcpp::Parameter("lidar_noise.angle_sigma_deg", 0.05003)};
}

inline void setPayload(fast_lio_interfaces::msg::ImuSample & envelope, const sensor_msgs::msg::Imu & payload)
{
  envelope.imu = payload;
}
inline void setPayload(fast_lio_interfaces::msg::TwistSample & envelope,
                       const geometry_msgs::msg::TwistStamped & payload)
{
  envelope.twist = payload;
}
inline void setPayload(fast_lio_interfaces::msg::TwistCovarianceSample & envelope,
                       const geometry_msgs::msg::TwistWithCovarianceStamped & payload)
{
  envelope.twist = payload;
}

// One producer instance of a fixture input: every publish takes the next sequence.
template<typename Envelope>
class FixtureStream
{
public:
  FixtureStream(rclcpp::Node & node, const std::string & topic, std::size_t depth)
      : publisher_(node.create_publisher<Envelope>(fast_lio_interfaces::sequencedTopic(topic),
                                                   fast_lio_interfaces::completeSequenceQos(depth)))
  {
    source_.fill(0);
    source_[0] = 0xf1;
    source_[15] = 0x7e;
  }
  template<typename Payload>
  void publish(const Payload & payload)
  {
    Envelope envelope;
    setPayload(envelope, payload);
    envelope.sequence.source_instance = source_;
    envelope.sequence.sequence = ++sequence_;
    publisher_->publish(envelope);
  }
  std::size_t get_subscription_count() const { return publisher_->get_subscription_count(); }

private:
  typename rclcpp::Publisher<Envelope>::SharedPtr publisher_;
  decltype(fast_lio_interfaces::msg::StreamSequence{}.source_instance) source_{};
  std::uint64_t sequence_ = 0;
};
}  // namespace fast_lio_test
