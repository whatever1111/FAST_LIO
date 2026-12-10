#include <rclcpp/rclcpp.hpp>

#include <gtest/gtest.h>
#include <memory>
#include <string>

#include "lidar_custody_input.hpp"

namespace
{
using fast_lio::LidarCustodyInput;

const std::string kEndpoint = "/_custody_input_shutdown";

// SIGINT shuts the context down while the executor can still be running a callback it took before. The
// graph cannot be read then, which is no sign that the adapter left: the bind service and the window
// subscription, run as the executor runs them, neither throw nor fail the ledger, and take no window in.
TEST(LidarCustodyInput, ShutdownDuringACallbackLeavesThePairUndecided)
{
  auto context = std::make_shared<rclcpp::Context>();
  context->init(0, nullptr);
  rclcpp::NodeOptions options;
  options.context(context);
  const auto node = std::make_shared<rclcpp::Node>("custody_input_shutdown", options);
  int taken = 0;
  LidarCustodyInput input(
    *node, kEndpoint, true, [&taken](const fast_lio::LidarWindowHeader &, LidarCustodyInput::Cloud::UniquePtr) {
      ++taken;
      return fast_lio::LidarIngress::kEnqueued;
    });
  ASSERT_FALSE(input.failed());
  const auto group = node->get_node_base_interface()->get_default_callback_group();
  const auto windows = group->find_subscription_ptrs_if(
    [](const rclcpp::SubscriptionBase::SharedPtr & s) { return s->get_topic_name() == kEndpoint + "/window"; });
  const auto bind = group->find_service_ptrs_if(
    [](const rclcpp::ServiceBase::SharedPtr & s) { return s->get_service_name() == kEndpoint + "/bind"; });
  ASSERT_TRUE(windows && bind);

  ASSERT_TRUE(context->shutdown("SIGINT"));
  std::shared_ptr<void> window = std::make_shared<LidarCustodyInput::Window>();
  EXPECT_NO_THROW(windows->handle_message(window, rclcpp::MessageInfo{}));
  EXPECT_NO_THROW(
    bind->handle_request(std::make_shared<rmw_request_id_t>(), std::make_shared<LidarCustodyInput::Bind::Request>()));
  EXPECT_FALSE(input.failed());
  EXPECT_EQ(taken, 0);
}
}  // namespace
