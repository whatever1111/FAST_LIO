cmake_minimum_required(VERSION 3.5)
project(fast_lio_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/FrontendObservation.msg"
  "msg/ReferenceHealth.msg"
  "msg/LidarWindow.msg"
  "msg/LidarWindowAck.msg"
  "msg/StreamSequence.msg"
  "msg/StreamProgress.msg"
  "msg/ImuSample.msg"
  "msg/TwistSample.msg"
  "msg/TwistCovarianceSample.msg"
  "msg/FrontendExportStatus.msg"
  "srv/BindLidarCustody.srv"
  "srv/LidarCustodyStatus.srv"
  "srv/PinFrontendBase.srv"
  "srv/ReleaseFrontendBase.srv"
  "srv/QueryFrontendRelative.srv"
  DEPENDENCIES geometry_msgs sensor_msgs)
# Header-only ROS helpers shared with LIO-SLAM: LiDAR custody, complete-sequence streams and their
# QoS classes. sequence_ledger.hpp and stream_contract.hpp are pure standard C++.
add_library(lidar_custody_ros INTERFACE)
target_include_directories(lidar_custody_ros INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
install(TARGETS lidar_custody_ros EXPORT export_lidar_custody_ros)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(export_lidar_custody_ros)
add_library(fe_export_v2_headers INTERFACE)
target_compile_features(fe_export_v2_headers INTERFACE cxx_std_17)
target_include_directories(fe_export_v2_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(fe_export_v2_headers INTERFACE Eigen3::Eigen)
install(TARGETS fe_export_v2_headers EXPORT export_fe_export_v2_headers)
ament_export_targets(export_fe_export_v2_headers)
ament_export_dependencies(rosidl_default_runtime Eigen3)
ament_package()
