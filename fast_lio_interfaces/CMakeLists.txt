cmake_minimum_required(VERSION 3.16)
project(fast_lio_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenMP QUIET)
set(FE_EXPORT_SANITIZER "" CACHE STRING
  "Instrument fe_export_v2 static archive: empty, thread, or address,undefined")
set_property(CACHE FE_EXPORT_SANITIZER PROPERTY STRINGS "" "thread" "address,undefined")
set(_fe_export_sanitizer "${FE_EXPORT_SANITIZER}")
if(_fe_export_sanitizer STREQUAL "" AND DEFINED FASTLIO_TEST_SANITIZER)
  set(_fe_export_sanitizer "${FASTLIO_TEST_SANITIZER}")
endif()
if(NOT _fe_export_sanitizer STREQUAL ""
   AND NOT _fe_export_sanitizer STREQUAL "thread"
   AND NOT _fe_export_sanitizer STREQUAL "address,undefined")
  message(FATAL_ERROR
    "FE_EXPORT_SANITIZER must be empty, thread, or address,undefined, not '${_fe_export_sanitizer}'")
endif()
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
# Export dependencies before targets so find_dependency(Eigen3/OpenMP) precedes imported targets.
ament_export_dependencies(rosidl_default_runtime Eigen3)
if(OpenMP_CXX_FOUND AND NOT _fe_export_sanitizer STREQUAL "thread")
  ament_export_dependencies(OpenMP)
endif()
# Header-only ROS helpers shared with LIO-SLAM: LiDAR custody, complete-sequence streams and their
# QoS classes. sequence_ledger.hpp and stream_contract.hpp are pure standard C++.
add_library(lidar_custody_ros INTERFACE)
target_include_directories(lidar_custody_ros INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
install(TARGETS lidar_custody_ros EXPORT export_lidar_custody_ros)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(export_lidar_custody_ros)
# Pure ROS-free (Eigen3::Eigen + optional OpenMP) static PIC archive for Export Contract v2,
# FixedMapSkfCompanion, ClusterWoodburySolver, and CompanionAsyncWorker.
add_library(fe_export_v2 STATIC
  src/fe_export_v2/fe_export_contract_v2.cpp
  src/fe_export_v2/skf_packed_upper_storage.cpp
  src/fe_export_v2/spatial_keyframe_manager.cpp
  src/fe_export_v2/passive_column_replay.cpp
  src/fe_export_v2/fixed_map_skf_companion.cpp
  src/fe_export_v2/cluster_woodbury_solver.cpp
  src/fe_export_v2/companion_async_worker.cpp)
set_target_properties(fe_export_v2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(fe_export_v2 PUBLIC cxx_std_17)
target_include_directories(fe_export_v2 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(fe_export_v2 PUBLIC Eigen3::Eigen)
if(OpenMP_CXX_FOUND AND NOT _fe_export_sanitizer STREQUAL "thread")
  target_link_libraries(fe_export_v2 PRIVATE OpenMP::OpenMP_CXX)
endif()
if(_fe_export_sanitizer)
  message(STATUS "fast_lio_interfaces: fe_export_v2 instrumented with -fsanitize=${_fe_export_sanitizer}")
  target_compile_options(fe_export_v2 PRIVATE -fsanitize=${_fe_export_sanitizer} -fno-omit-frame-pointer)
  target_link_options(fe_export_v2 INTERFACE -fsanitize=${_fe_export_sanitizer})
  if(_fe_export_sanitizer STREQUAL "thread")
    target_compile_definitions(fe_export_v2 PRIVATE EIGEN_DONT_PARALLELIZE)
  elseif(_fe_export_sanitizer STREQUAL "address,undefined")
    target_compile_options(fe_export_v2 PRIVATE -fsanitize=bounds-strict)
    target_compile_definitions(fe_export_v2 PRIVATE EIGEN_MALLOC_ALREADY_ALIGNED=1)
  endif()
endif()
add_library(fe_export_v2_headers INTERFACE)
target_compile_features(fe_export_v2_headers INTERFACE cxx_std_17)
target_include_directories(fe_export_v2_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(fe_export_v2_headers INTERFACE fe_export_v2 Eigen3::Eigen)
install(TARGETS fe_export_v2 EXPORT export_fe_export_v2_headers ARCHIVE DESTINATION lib)
install(TARGETS fe_export_v2_headers EXPORT export_fe_export_v2_headers)
ament_export_targets(export_fe_export_v2_headers HAS_LIBRARY_TARGET)
ament_export_libraries(fe_export_v2)
ament_package()
