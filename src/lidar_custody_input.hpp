#pragma once

#include <rclcpp/rclcpp.hpp>

#include <exception>
#include <fast_lio_interfaces/lidar_custody_ros.hpp>
#include <fast_lio_interfaces/msg/lidar_window.hpp>
#include <fast_lio_interfaces/msg/lidar_window_ack.hpp>
#include <fast_lio_interfaces/srv/bind_lidar_custody.hpp>
#include <functional>
#include <optional>
#include <sstream>
#include <utility>

#include "lidar_custody_receiver.hpp"

namespace fast_lio
{
// All entry points use LaserMappingNode's default mutually exclusive group.
class LidarCustodyInput
{
public:
  using Cloud = sensor_msgs::msg::PointCloud2;
  using Window = fast_lio_interfaces::msg::LidarWindow;
  using Ack = fast_lio_interfaces::msg::LidarWindowAck;
  using Bind = fast_lio_interfaces::srv::BindLidarCustody;
  using Ingress = std::function<LidarIngress(const LidarWindowHeader &, Cloud::UniquePtr)>;

  LidarCustodyInput(
    rclcpp::Node & node, std::string endpoint, bool compatible, Ingress ingress, std::function<void()> after_ack = {})
      : node_(node),
        endpoint_(std::move(endpoint)),
        state_(fast_lio_interfaces::newLidarInstance()),
        ingress_(std::move(ingress)),
        afterAck_(std::move(after_ack))
  {
    using fast_lio_interfaces::isLidarCustodyQos;
    using fast_lio_interfaces::isLidarCustodyReaderQos;
    using fast_lio_interfaces::kLidarAckDepth;
    using fast_lio_interfaces::kLidarDataDepth;
    using fast_lio_interfaces::lidarCustodyQos;
    using fast_lio_interfaces::lidarCustodyReaderQos;
    static_assert(kLidarDataDepth == kLidarCustodyDepth);
    ack_ = node_.create_publisher<Ack>(endpoint_ + "/ack", lidarCustodyQos(kLidarAckDepth));
    if (compatible) {
      input_ = node_.create_subscription<Window>(endpoint_ + "/window",
                                                 lidarCustodyReaderQos(kLidarDataDepth),
                                                 [this](Window::UniquePtr msg) { receive(std::move(msg)); });
    }
    if (!input_ || !isLidarCustodyReaderQos(input_->get_actual_qos(), kLidarDataDepth) ||
        !isLidarCustodyQos(ack_->get_actual_qos(), kLidarAckDepth)) {
      state_.fail("incompatible_fast_input_qos_or_type");
    }
    binder_ = node_.create_service<Bind>(
      endpoint_ + "/bind",
      [this](const Bind::Request::SharedPtr req, Bind::Response::SharedPtr res) { bind(*req, *res); });
    logFailure();
    if (afterAck_)
      afterAck_();
  }

  ~LidarCustodyInput()
  {
    std::ostringstream partitions;
    for (std::size_t i = 0; i < state_.counts().size(); ++i) {
      partitions << ' ' << kLidarIngressNames[i] << '=' << state_.counts()[i].windows << ' ' << kLidarIngressNames[i]
                 << "_points=" << state_.counts()[i].points;
    }
    RCLCPP_INFO(node_.get_logger(),
                "lidar_custody_fast (final) sender=%s receiver=%s r=%llu r_points=%llu last_id=%lld failure=%s%s",
                fast_lio_interfaces::lidarInstanceText(state_.sender()).c_str(),
                fast_lio_interfaces::lidarInstanceText(state_.receiver()).c_str(),
                static_cast<unsigned long long>(state_.sequence()),
                static_cast<unsigned long long>(state_.points()),
                static_cast<long long>(state_.windowId()),
                state_.failure() ? state_.failure() : "none",
                partitions.str().c_str());
  }

  bool failed() const { return state_.failure() != nullptr; }

private:
  Ack receipt() const
  {
    Ack ack;
    ack.sender = state_.sender();
    ack.receiver = state_.receiver();
    ack.sequence = state_.sequence();
    ack.points = state_.points();
    ack.window_id = state_.windowId();
    if (state_.failure())
      ack.failure = state_.failure();
    return ack;
  }

  // Whether the graph shows exactly this pair, or nullopt once the context is shut down, as SIGINT can
  // do while a callback runs: rcl then refuses the graph counts and reports matched counts as 0, and
  // neither means the peer left.
  std::optional<bool> matched()
  {
    const auto context = node_.get_node_base_interface()->get_context();
    std::size_t writers = 0;
    std::size_t readers = 0;
    bool paired = false;
    try {
      writers = node_.count_publishers(input_->get_topic_name());
      readers = node_.count_subscribers(ack_->get_topic_name());
      paired =
        writers == 1 && readers == 1 && input_->get_publisher_count() == 1 && ack_->get_subscription_count() == 1;
    } catch (const std::exception &) {
      if (context->is_valid())
        throw;
      return std::nullopt;
    }
    if (!context->is_valid())  // Shut down after a count was read: its 0 is no verdict.
      return std::nullopt;
    if (writers > 1 || readers > 1)
      state_.fail("ambiguous_fast_pair");
    return paired;
  }

  void bind(const Bind::Request & request, Bind::Response & response)
  {
    response.challenge = request.challenge;
    // Undecided answers not ready, as an unmatched pair does; neither fails this side.
    if (!failed() && matched().value_or(false)) {
      const bool first = state_.sender() == LidarInstance{};
      response.ready = state_.bind(request.sender, request.receiver);
      if (response.ready && first) {
        RCLCPP_INFO(node_.get_logger(),
                    "lidar_custody_fast BOUND endpoint=%s sender=%s receiver=%s data_depth=5 ack_depth=1",
                    endpoint_.c_str(),
                    fast_lio_interfaces::lidarInstanceText(state_.sender()).c_str(),
                    fast_lio_interfaces::lidarInstanceText(state_.receiver()).c_str());
      }
    }
    response.prefix = receipt();
    logFailure();
    if (afterAck_)
      afterAck_();
  }

  void receive(Window::UniquePtr window)
  {
    const LidarWindowHeader header{window->sender,
                                   window->receiver,
                                   window->sequence,
                                   window->window_id,
                                   std::uint64_t(window->cloud.width) * window->cloud.height};
    if (!failed()) {
      const auto paired = matched();
      if (!paired)
        return;  // Shutting down: no ingress, and no ACK into the closing context.
      if (!*paired)
        state_.fail("fast_pair_disconnected");
    }
    if (state_.validate(header)) {
      try {
        auto cloud = std::make_unique<Cloud>(std::move(window->cloud));
        state_.complete(header, ingress_(header, std::move(cloud)));
      } catch (const std::exception & e) {
        state_.fail("fast_ingress_exception");
        RCLCPP_ERROR(node_.get_logger(), "lidar_custody_fast ingress exception: %s", e.what());
      }
    }
    try {
      ack_->publish(receipt());
    } catch (const std::exception & e) {
      state_.fail("fast_ack_publish_unknown");
      RCLCPP_ERROR(node_.get_logger(), "lidar_custody_fast ACK publication exception: %s", e.what());
    }
    logFailure();
    if (afterAck_)
      afterAck_();
  }

  void logFailure()
  {
    if (failed() && !loggedFailure_) {
      loggedFailure_ = true;
      RCLCPP_ERROR(node_.get_logger(),
                   "lidar_custody_fast FAILED endpoint=%s r=%llu reason=%s",
                   endpoint_.c_str(),
                   static_cast<unsigned long long>(state_.sequence()),
                   state_.failure());
    }
  }

  rclcpp::Node & node_;
  std::string endpoint_;
  LidarCustodyReceiver state_;
  Ingress ingress_;
  std::function<void()> afterAck_;
  bool loggedFailure_{};
  rclcpp::Publisher<Ack>::SharedPtr ack_;
  rclcpp::Subscription<Window>::SharedPtr input_;
  rclcpp::Service<Bind>::SharedPtr binder_;
};
}  // namespace fast_lio
