cmake_minimum_required(VERSION 3.16)
project(fast_lio)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

ADD_COMPILE_OPTIONS(-std=c++14)
ADD_COMPILE_OPTIONS(-std=c++14)
# The package's own options follow what the command line or the environment put in CMAKE_CXX_FLAGS, so a build
# that passes options there (a sanitizer's -fsanitize=...) compiles with them. Do not inject -O3 into Debug builds.
if(CMAKE_BUILD_TYPE MATCHES "^[Dd][Ee][Bb][Uu][Gg]$")
  string(STRIP "${CMAKE_CXX_FLAGS} -std=c++14" CMAKE_CXX_FLAGS)
else()
  string(STRIP "${CMAKE_CXX_FLAGS} -std=c++14 -O3" CMAKE_CXX_FLAGS)
endif()

option(ENABLE_RELEASE_HARDENING
  "Enable release symbol hiding, section GC, LTO, path remapping and diagnostic log stripping" OFF)
option(ENABLE_RELEASE_LTO
  "Enable link-time optimization when ENABLE_RELEASE_HARDENING is ON" ON)
set(ENABLE_RELEASE_LTO_JOBS "2" CACHE STRING
  "Parallel LTO worker count for GCC -flto=<N> when ENABLE_RELEASE_LTO is ON")

if(ENABLE_RELEASE_HARDENING)
  add_definitions(-DROOT_DIR=\"/tmp/fast_lio/\")
else()
  add_definitions(-DROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/\")
endif()

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fexceptions")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -pthread -std=c++0x -std=c++14 -fexceptions")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(_fastlio_use_gcc_lto OFF)
if(ENABLE_RELEASE_HARDENING AND ENABLE_RELEASE_LTO AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(_fastlio_use_gcc_lto ON)
  find_program(_fastlio_gcc_ar gcc-ar)
  find_program(_fastlio_gcc_ranlib gcc-ranlib)
  if(_fastlio_gcc_ar)
    set(CMAKE_AR "${_fastlio_gcc_ar}")
  endif()
  if(_fastlio_gcc_ranlib)
    set(CMAKE_RANLIB "${_fastlio_gcc_ranlib}")
  endif()
endif()

option(ENABLE_LLD "Use LLVM lld linker when available (faster linking, lower peak RSS)" ON)
if(ENABLE_LLD AND NOT _fastlio_use_gcc_lto AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  find_program(FASTLIO_LLD_EXECUTABLE ld.lld)
  if(FASTLIO_LLD_EXECUTABLE)
    message(STATUS "fast_lio: fast linker enabled: ${FASTLIO_LLD_EXECUTABLE} (-fuse-ld=lld)")
    add_link_options(-fuse-ld=lld -L/usr/local/lib)
  endif()
elseif(_fastlio_use_gcc_lto)
  message(STATUS "fast_lio: using GNU linker instead of lld for GCC LTO compatibility")
endif()

message(STATUS "Current CPU architecture: ${CMAKE_SYSTEM_PROCESSOR}")

include(ProcessorCount)
ProcessorCount(N)
message(STATUS "Processor number: ${N}")

# MP_PROC_NUM is overridable from cache (e.g. -DMP_PROC_NUM_VAL=6 for Jetson Orin)
if(NOT DEFINED MP_PROC_NUM_VAL)
  if(N GREATER 8)
    set(MP_PROC_NUM_VAL 8)
  elseif(N GREATER 4)
    set(MP_PROC_NUM_VAL 4)
  elseif(N GREATER 3)
    set(MP_PROC_NUM_VAL 2)
  else()
    set(MP_PROC_NUM_VAL 1)
  endif()
endif()

if(MP_PROC_NUM_VAL GREATER 1)
  add_definitions(-DMP_EN)
endif()
add_definitions(-DMP_PROC_NUM=${MP_PROC_NUM_VAL})
message(STATUS "core for MP: ${MP_PROC_NUM_VAL}")

find_package(OpenMP QUIET)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}   ${OpenMP_C_FLAGS}")

# ROS dependencies
find_package(ament_cmake REQUIRED)
if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(ament_cmake_gtest REQUIRED)
endif()
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(livox_ros_driver2 REQUIRED)
find_package(fixposition_driver_msgs REQUIRED)
find_package(shm_msgs REQUIRED)
find_package(fast_lio_interfaces REQUIRED)
# The filter and the parameters take the clustered update's kernel from the interface package's headers
# (fe_export_v2/cluster_*.hpp): every target here compiles against this tree's copy, ahead of an installed one.
include_directories(BEFORE "${CMAKE_CURRENT_SOURCE_DIR}/fast_lio_interfaces/include")
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(rosidl_default_generators REQUIRED)

set(dependencies
  rclcpp
  rclcpp_components
  geometry_msgs
  nav_msgs
  sensor_msgs
  std_msgs
  std_srvs
  visualization_msgs
  pcl_conversions
  tf2_ros
  livox_ros_driver2
  fixposition_driver_msgs
  shm_msgs
  fast_lio_interfaces
)

# Thirdparty libraries
find_package(Eigen3 REQUIRED)
find_package(PCL 1.12.1 REQUIRED COMPONENTS common filters io)

message(STATUS "Eigen: ${EIGEN3_INCLUDE_DIR}")
message(STATUS "PCL: ${PCL_INCLUDE_DIRS}")

set(msg_files
  "msg/Pose6D.msg"
)

rosidl_generate_interfaces(${PROJECT_NAME}
  ${msg_files}
)
ament_export_dependencies(rosidl_default_runtime)

# ─────────── Shared production object compilation (single-compile) ────────────
# Compile the 6 heavy mapping translation units once with PIC and link their
# object files directly into both the self-contained standalone executable
# (fastlio_mapping) and the intra-process component library
# (fastlio_mapping_component). Keeping OBJECT (rather than linking fastlio_mapping
# dynamically against libfastlio_mapping_component.so) preserves single-binary
# staging via lio_stage_add and avoids archive dead-stripping of the component's
# CLASS_LOADER_REGISTER_CLASS initializer.
# Out-of-line explicit instantiation of esekfom::esekf<state_ikfom, 12, input_ikfom> and process-model helpers.
add_library(fastlio_esekf_ikfom STATIC src/esekf_ikfom_instantiation.cpp src/use_ikfom.cpp)
set_target_properties(fastlio_esekf_ikfom PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(fastlio_esekf_ikfom BEFORE PRIVATE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/fast_lio_interfaces/include>")
target_include_directories(fastlio_esekf_ikfom PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(fastlio_esekf_ikfom PUBLIC fast_lio_interfaces::fe_export_v2_headers Eigen3::Eigen)
target_compile_features(fastlio_esekf_ikfom PUBLIC cxx_std_17)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(fastlio_esekf_ikfom PRIVATE --param=ggc-min-expand=20 --param=ggc-min-heapsize=65536)
endif()

add_library(fastlio_mapping_objs OBJECT
  src/laserMapping.cpp include/ikd-Tree/ikd_Tree.cpp src/preprocess.cpp
  src/frontend_parameters_ros.cpp src/frontend_measurement.cpp src/frontend_export_witness.cpp)
set_target_properties(fastlio_mapping_objs PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(fastlio_mapping_objs BEFORE PRIVATE "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/fast_lio_interfaces/include>")
target_include_directories(fastlio_mapping_objs PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
)
target_link_libraries(fastlio_mapping_objs fastlio_esekf_ikfom fast_lio_interfaces::fe_export_v2_headers ${PCL_LIBRARIES} Eigen3::Eigen OpenSSL::Crypto)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(fastlio_mapping_objs PRIVATE --param=ggc-min-expand=20 --param=ggc-min-heapsize=65536)
endif()

# Option B: iVox voxel-grid map backend (drop-in for ikd-Tree). Default ON for the GPS
# deployment (iekf -31/34%, drops halved, 2D-better, no divergence). Build -DUSE_IVOX=OFF
# to fall back to ikd-Tree (e.g. GPS-denied, where iVox's raw-Z is weaker — GPS masks it).
option(USE_IVOX "Use the iVox voxel-grid map backend instead of ikd-Tree" ON)
if(USE_IVOX)
  target_compile_definitions(fastlio_mapping_objs PRIVATE USE_IVOX)
  message(STATUS "fast_lio: map backend = iVox (default; -DUSE_IVOX=OFF for ikd-Tree)")
else()
  message(STATUS "fast_lio: map backend = ikd-Tree (USE_IVOX=OFF)")
endif()

list(APPEND EOL_LIST "foxy" "galactic" "eloquent" "dashing" "crystal")

if($ENV{ROS_DISTRO} IN_LIST EOL_LIST)
  # Custommsg to support foxy & galactic
  rosidl_target_interfaces(fastlio_mapping_objs
    ${PROJECT_NAME} "rosidl_typesupport_cpp")
else()
  rosidl_get_typesupport_target(cpp_typesupport_target
    ${PROJECT_NAME} "rosidl_typesupport_cpp")
  target_link_libraries(fastlio_mapping_objs ${cpp_typesupport_target})
endif()

ament_target_dependencies(fastlio_mapping_objs ${dependencies})

add_executable(fastlio_mapping src/fastlio_mapping_main.cpp)
target_include_directories(fastlio_mapping PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
)
target_link_libraries(fastlio_mapping fastlio_mapping_objs fastlio_esekf_ikfom fast_lio_interfaces::fe_export_v2_headers ${PCL_LIBRARIES} Eigen3::Eigen OpenSSL::Crypto)
if(cpp_typesupport_target)
  target_link_libraries(fastlio_mapping ${cpp_typesupport_target})
else()
  rosidl_target_interfaces(fastlio_mapping
    ${PROJECT_NAME} "rosidl_typesupport_cpp")
endif()
ament_target_dependencies(fastlio_mapping ${dependencies})

# ─────────── Composable component (intra-process zero-copy) ───────────────────
add_library(fastlio_mapping_component SHARED src/fastlio_mapping_component_entry.cpp)
target_include_directories(fastlio_mapping_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
)
target_link_libraries(fastlio_mapping_component fastlio_mapping_objs fastlio_esekf_ikfom fast_lio_interfaces::fe_export_v2_headers ${PCL_LIBRARIES} Eigen3::Eigen OpenSSL::Crypto)
if(cpp_typesupport_target)  # set by rosidl_get_typesupport_target above (non-EOL distros)
  target_link_libraries(fastlio_mapping_component ${cpp_typesupport_target})
else()
  # EOL distros (foxy/galactic): same own-msgs wiring as the executable —
  # rosidl_target_interfaces also carries the generated-header include dirs,
  # without which common_lib.h can't find fast_lio/msg/pose6_d.hpp.
  rosidl_target_interfaces(fastlio_mapping_component
    ${PROJECT_NAME} "rosidl_typesupport_cpp")
endif()
ament_target_dependencies(fastlio_mapping_component ${dependencies})
rclcpp_components_register_nodes(fastlio_mapping_component "LaserMappingNode")

if(ENABLE_RELEASE_HARDENING AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(_fastlio_harden_compile_opts
    -fvisibility=hidden
    -fvisibility-inlines-hidden
    -ffunction-sections
    -fdata-sections
    -ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.
    -ffile-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=build
    -g1
  )
  set(_fastlio_harden_link_opts
    -Wl,--gc-sections
    -Wl,--exclude-libs,ALL
    -Wl,--build-id=sha1
  )
  if(ENABLE_RELEASE_LTO)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      list(APPEND _fastlio_harden_compile_opts -flto=thin)
      list(APPEND _fastlio_harden_link_opts -flto=thin)
    else()
      list(APPEND _fastlio_harden_compile_opts -flto=${ENABLE_RELEASE_LTO_JOBS})
      list(APPEND _fastlio_harden_link_opts -flto=${ENABLE_RELEASE_LTO_JOBS})
    endif()
  endif()
  foreach(_t fastlio_esekf_ikfom fastlio_mapping_objs fastlio_mapping fastlio_mapping_component)
    target_compile_options(${_t} PRIVATE ${_fastlio_harden_compile_opts})
    target_compile_definitions(${_t} PRIVATE RCUTILS_LOG_MIN_SEVERITY=RCUTILS_LOG_MIN_SEVERITY_INFO)
  endforeach()
  foreach(_t fastlio_mapping fastlio_mapping_component)
    target_link_options(${_t} PRIVATE ${_fastlio_harden_link_opts})
  endforeach()
  set(_fastlio_component_map "${CMAKE_CURRENT_SOURCE_DIR}/cmake/component_exports.map")
  target_link_options(fastlio_mapping_component PRIVATE "-Wl,--version-script=${_fastlio_component_map}")
  set_target_properties(fastlio_mapping_component PROPERTIES LINK_DEPENDS "${_fastlio_component_map}")
  message(STATUS "fast_lio: release hardening enabled (LTO=${ENABLE_RELEASE_LTO}, jobs=${ENABLE_RELEASE_LTO_JOBS}, ROOT_DIR=/tmp/fast_lio/)")
endif()

# Bounded pure-math library. Runtime adapters can link it after separate acceptance.
add_library(frontend_correlated_update STATIC src/frontend_correlated_update.cpp)
target_include_directories(frontend_correlated_update PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/fast_lio>)
target_link_libraries(frontend_correlated_update PUBLIC Eigen3::Eigen)
target_compile_features(frontend_correlated_update PUBLIC cxx_std_17)

# Given-gain covariance companion, kept outside all production link paths.
add_library(frontend_consider_source_filter STATIC src/frontend_consider_source_filter.cpp)
target_link_libraries(frontend_consider_source_filter PUBLIC frontend_correlated_update Eigen3::Eigen)
target_compile_features(frontend_consider_source_filter PUBLIC cxx_std_17)

# Independent frame-conditional observer; production mapping does not link it.
add_library(frontend_lidar_joint_adapter STATIC src/frontend_lidar_joint_adapter.cpp)
target_link_libraries(frontend_lidar_joint_adapter PUBLIC frontend_correlated_update Eigen3::Eigen)
target_compile_features(frontend_lidar_joint_adapter PUBLIC cxx_std_17)

# ─────────── Test-only sanitizer instrumentation ───────────────────────────────
# FASTLIO_TEST_SANITIZER is empty by default and then changes no target. Supported
# non-empty values are "thread" (TSan) and "address,undefined" (ASan + UBSan + bounds-strict).
# fastlio_test_sanitize() adds sanitizer compile and link options only to the instrumented
# test targets and their non-production helper libraries: the global flags (CMAKE_CXX_FLAGS,
# add_compile_options, link_libraries) and the production targets stay as they are.
# The configuration exists for the front-end phases of the parent repository's
# `tools/ci/run_local.sh sanitize {tsan,asan}`, which build only what that phase runs:
#   colcon build --packages-select fast_lio --cmake-target fastlio_test_sanitizer_suite \
#     --cmake-args -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON -DFASTLIO_TEST_SANITIZER=<mode>
#   ctest -L '^fastlio_test_sanitizer$'    (the tests that suite builds; nothing else is built)
# The suite compiles laserMapping.cpp once, instrumented: under the option the test component
# does not wait for the two production targets, which the suite does not build.
# fastlio_test_sanitizer.txt in the build directory lists the component, the selected test
# executables and the negative control, for the phase's instrumentation check. The negative
# control is a deliberate defect (data race for thread, heap-buffer-overflow for
# address,undefined) and not a CTest test: the phase runs it and requires the sanitizer's
# report, so a build in which instrumentation silently did not happen cannot pass.
set(FASTLIO_TEST_SANITIZER "" CACHE STRING
  "Instrument the node test component and tests: empty, thread, or address,undefined")
set_property(CACHE FASTLIO_TEST_SANITIZER PROPERTY STRINGS "" "thread" "address,undefined")
if(NOT FASTLIO_TEST_SANITIZER STREQUAL "")
  if(NOT FASTLIO_TEST_SANITIZER STREQUAL "thread" AND NOT FASTLIO_TEST_SANITIZER STREQUAL "address,undefined")
    message(FATAL_ERROR
      "FASTLIO_TEST_SANITIZER must be empty, thread, or address,undefined, not '${FASTLIO_TEST_SANITIZER}'")
  endif()
  if(NOT BUILD_TESTING OR NOT USE_IVOX)
    message(FATAL_ERROR "FASTLIO_TEST_SANITIZER instruments the node test component: it needs BUILD_TESTING and USE_IVOX")
  endif()
  message(STATUS "fast_lio: test component and tests instrumented with -fsanitize=${FASTLIO_TEST_SANITIZER}")
endif()
function(fastlio_test_sanitize target)
  if(FASTLIO_TEST_SANITIZER)
    target_compile_options(${target} PRIVATE -fsanitize=${FASTLIO_TEST_SANITIZER} -fno-omit-frame-pointer)
    target_link_options(${target} PRIVATE -fsanitize=${FASTLIO_TEST_SANITIZER})
    if(FASTLIO_TEST_SANITIZER STREQUAL "thread")
      target_compile_definitions(${target} PRIVATE EIGEN_DONT_PARALLELIZE)
    elseif(FASTLIO_TEST_SANITIZER STREQUAL "address,undefined")
      target_compile_options(${target} PRIVATE -fsanitize=bounds-strict)
      # System libpcl_*.so is built with EIGEN_MALLOC_ALREADY_ALIGNED=1; match its plain-malloc
      # Eigen allocator ABI so deallocating a cloud buffer allocated by libpcl does not read an
      # unwritten alignment marker under ASan (see parent repository CMakeLists.txt).
      target_compile_definitions(${target} PRIVATE EIGEN_MALLOC_ALREADY_ALIGNED=1)
    endif()
  endif()
endfunction()
# Selects a registered test for the sanitizer phase: the label ctest selects it by, a timeout that
# only bounds a hang of the instrumented run, and its executable in the suite and the manifest.
function(fastlio_test_sanitizer_select test target)
  if(FASTLIO_TEST_SANITIZER)
    set_property(TEST ${test} APPEND PROPERTY LABELS fastlio_test_sanitizer)
    set_tests_properties(${test} PROPERTIES TIMEOUT 900)
    add_dependencies(fastlio_test_sanitizer_suite ${target})
    set_property(GLOBAL APPEND PROPERTY FASTLIO_TEST_SANITIZER_MANIFEST "test ${test} $<TARGET_FILE:${target}>")
  endif()
endfunction()

if(BUILD_TESTING)
  if(FASTLIO_TEST_SANITIZER)
    add_library(fastlio_esekf_ikfom_sanitized STATIC src/esekf_ikfom_instantiation.cpp src/use_ikfom.cpp)
    set_target_properties(fastlio_esekf_ikfom_sanitized PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(fastlio_esekf_ikfom_sanitized BEFORE PRIVATE
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/fast_lio_interfaces/include>")
    target_include_directories(fastlio_esekf_ikfom_sanitized PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>)
    target_link_libraries(fastlio_esekf_ikfom_sanitized PUBLIC fast_lio_interfaces::fe_export_v2_headers Eigen3::Eigen)
    target_compile_features(fastlio_esekf_ikfom_sanitized PUBLIC cxx_std_17)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(fastlio_esekf_ikfom_sanitized PRIVATE --param=ggc-min-expand=20 --param=ggc-min-heapsize=65536)
    endif()
    fastlio_test_sanitize(fastlio_esekf_ikfom_sanitized)
    set(FASTLIO_TEST_ESEKF_LIB fastlio_esekf_ikfom_sanitized)
  else()
    set(FASTLIO_TEST_ESEKF_LIB fastlio_esekf_ikfom)
  endif()
  set(FASTLIO_TEST_RUNNER "${CMAKE_CURRENT_SOURCE_DIR}/test/run_test_own_domain.py")
  option(FASTLIO_CUSTODY_LIBRARIES_ONLY
    "Allow building the custody test libraries without building the production mapping targets first" OFF)

  # Link the real production model: do not compile a copied h-model into the test.
  ament_add_gtest(test_h_model_scan_bounds test/test_h_model_scan_bounds.cpp TIMEOUT 120)
  target_include_directories(test_h_model_scan_bounds PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${PCL_INCLUDE_DIRS})
  # The fixture's map is the component's MapBackend, so the test names the same backend.
  if(USE_IVOX)
    target_compile_definitions(test_h_model_scan_bounds PRIVATE USE_IVOX)
  endif()
  target_link_libraries(test_h_model_scan_bounds fastlio_mapping_component ${PCL_LIBRARIES} Eigen3::Eigen)
  ament_target_dependencies(test_h_model_scan_bounds ${dependencies})
  add_dependencies(test_h_model_scan_bounds fastlio_mapping)
  if(cpp_typesupport_target)
    target_link_libraries(test_h_model_scan_bounds ${cpp_typesupport_target})
  else()
    rosidl_target_interfaces(test_h_model_scan_bounds ${PROJECT_NAME} "rosidl_typesupport_cpp")
  endif()
  if(USE_IVOX)
    # Non-installed real node TU with test-only worker barriers.
    add_library(fastlio_mapping_test_component SHARED
      src/laserMapping.cpp include/ikd-Tree/ikd_Tree.cpp src/preprocess.cpp
      src/frontend_parameters_ros.cpp src/frontend_measurement.cpp src/frontend_export_witness.cpp)
    target_include_directories(fastlio_mapping_test_component BEFORE PRIVATE "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/fast_lio_interfaces/include>")
    target_compile_definitions(fastlio_mapping_test_component PRIVATE
      FASTLIO_AS_COMPONENT FASTLIO_TEST_HOOKS USE_IVOX)
    target_include_directories(fastlio_mapping_test_component PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/test ${PCL_INCLUDE_DIRS})
    target_link_libraries(fastlio_mapping_test_component ${FASTLIO_TEST_ESEKF_LIB} fast_lio_interfaces::fe_export_v2_headers ${PCL_LIBRARIES} Eigen3::Eigen OpenSSL::Crypto)
    ament_target_dependencies(fastlio_mapping_test_component ${dependencies})
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(fastlio_mapping_test_component PRIVATE --param=ggc-min-expand=20 --param=ggc-min-heapsize=65536)
    endif()
    if(cpp_typesupport_target)
      target_link_libraries(fastlio_mapping_test_component ${cpp_typesupport_target})
    else()
      rosidl_target_interfaces(fastlio_mapping_test_component ${PROJECT_NAME} "rosidl_typesupport_cpp")
    endif()
    fastlio_test_sanitize(fastlio_mapping_test_component)
    if(FASTLIO_TEST_SANITIZER)
      add_custom_target(fastlio_test_sanitizer_suite)
      add_dependencies(fastlio_test_sanitizer_suite fastlio_mapping_test_component)
      if(FASTLIO_TEST_SANITIZER STREQUAL "thread")
        set(FASTLIO_SANITIZER_NEGATIVE_CONTROL fastlio_tsan_negative_control)
        add_executable(${FASTLIO_SANITIZER_NEGATIVE_CONTROL} test/tsan_negative_control.cpp)
      else()
        set(FASTLIO_SANITIZER_NEGATIVE_CONTROL fastlio_asan_negative_control)
        add_executable(${FASTLIO_SANITIZER_NEGATIVE_CONTROL} test/asan_negative_control.cpp)
      endif()
      fastlio_test_sanitize(${FASTLIO_SANITIZER_NEGATIVE_CONTROL})
      add_dependencies(fastlio_test_sanitizer_suite ${FASTLIO_SANITIZER_NEGATIVE_CONTROL})
    elseif(NOT FASTLIO_CUSTODY_LIBRARIES_ONLY)
      # The full FAST build serializes this heavy TU after both production targets.
      add_dependencies(fastlio_mapping_test_component fastlio_mapping fastlio_mapping_component)
    endif()
    # Both factories register with the probe's loader when it opens the mapping dependency.
    add_library(fastlio_lidar_custody_test_probe SHARED test/lidar_custody_test_probe.cpp)
    target_include_directories(fastlio_lidar_custody_test_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(fastlio_lidar_custody_test_probe fastlio_mapping_test_component Eigen3::Eigen)
    ament_target_dependencies(fastlio_lidar_custody_test_probe
      rclcpp rclcpp_components sensor_msgs std_msgs std_srvs fast_lio_interfaces)
    fastlio_test_sanitize(fastlio_lidar_custody_test_probe)

    ament_add_gtest(test_lidar_custody_probe_load test/test_lidar_custody_probe_load.cpp)
    target_compile_definitions(test_lidar_custody_probe_load PRIVATE
      FASTLIO_CUSTODY_PROBE_PATH="$<TARGET_FILE:fastlio_lidar_custody_test_probe>")
    ament_target_dependencies(test_lidar_custody_probe_load class_loader rclcpp_components)
    add_dependencies(test_lidar_custody_probe_load fastlio_lidar_custody_test_probe)
    fastlio_test_sanitize(test_lidar_custody_probe_load)

    # Map worker: the blocking Add, reset join, delayed batches and old-epoch interleavings run
    # under test barriers on the real worker functions.
    ament_add_gtest(test_async_map_reset test/test_async_map_reset.cpp TIMEOUT 30)
    ament_add_gtest(test_spatial_keyframe_witness test/test_spatial_keyframe_witness.cpp TIMEOUT 120)
    target_include_directories(test_spatial_keyframe_witness BEFORE PRIVATE
      fast_lio_interfaces/include include src ${PCL_INCLUDE_DIRS})
    target_compile_definitions(test_spatial_keyframe_witness PRIVATE USE_IVOX)
    target_link_libraries(test_spatial_keyframe_witness fastlio_mapping_test_component ${FASTLIO_TEST_ESEKF_LIB} fast_lio_interfaces::fe_export_v2_headers ${PCL_LIBRARIES} Eigen3::Eigen)
    ament_target_dependencies(test_spatial_keyframe_witness ${dependencies})
    if(cpp_typesupport_target)
      target_link_libraries(test_spatial_keyframe_witness ${cpp_typesupport_target})
    else()
      rosidl_target_interfaces(test_spatial_keyframe_witness ${PROJECT_NAME} "rosidl_typesupport_cpp")
    endif()
    fastlio_test_sanitize(test_spatial_keyframe_witness)
    fastlio_test_sanitizer_select(test_spatial_keyframe_witness test_spatial_keyframe_witness)
    fastlio_test_sanitize(test_async_map_reset)
    fastlio_test_sanitizer_select(test_async_map_reset test_async_map_reset)
    target_include_directories(test_async_map_reset PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/test ${PCL_INCLUDE_DIRS})
    target_link_libraries(test_async_map_reset fastlio_mapping_test_component ${PCL_LIBRARIES} Eigen3::Eigen)
    ament_target_dependencies(test_async_map_reset ${dependencies})
    if(cpp_typesupport_target)
      target_link_libraries(test_async_map_reset ${cpp_typesupport_target})
    else()
      rosidl_target_interfaces(test_async_map_reset ${PROJECT_NAME} "rosidl_typesupport_cpp")
    endif()
    find_package(class_loader REQUIRED)
    # Each executable creates one component; production globals outlive a node.
    foreach(scan_test test_ros_scan_bounds test_ros_imu_fault test_ros_pcd_writer)
      string(REGEX REPLACE "^test_" "" scan_receipt "${scan_test}")
      ament_add_gtest(${scan_test} test/test_ros_scan_bounds.cpp
        RUNNER "${FASTLIO_TEST_RUNNER}" TIMEOUT 240)
      fastlio_test_sanitize(${scan_test})
      target_include_directories(${scan_test} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/test ${PCL_INCLUDE_DIRS})
      file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/test_results/${PROJECT_NAME})
      target_compile_definitions(${scan_test} PRIVATE
        FASTLIO_TEST_COMPONENT_PATH="$<TARGET_FILE:fastlio_mapping_test_component>"
        FASTLIO_SCAN_RECEIPT_PATH="${CMAKE_CURRENT_BINARY_DIR}/test_results/${PROJECT_NAME}/${scan_receipt}_receipt.json")
      target_link_libraries(${scan_test} fastlio_mapping_test_component ${PCL_LIBRARIES} Eigen3::Eigen)
      ament_target_dependencies(${scan_test} ${dependencies} class_loader)
      if(cpp_typesupport_target)
        target_link_libraries(${scan_test} ${cpp_typesupport_target})
      else()
        rosidl_target_interfaces(${scan_test} ${PROJECT_NAME} "rosidl_typesupport_cpp")
      endif()
    endforeach()
    target_compile_definitions(test_ros_imu_fault PRIVATE FASTLIO_INPUT_FAULT_TEST)
    target_compile_definitions(test_ros_pcd_writer PRIVATE FASTLIO_PCD_WRITER_TEST)
    # PCD writer thread: started by the component's construction, stopped and joined by its destruction.
    fastlio_test_sanitizer_select(test_ros_pcd_writer test_ros_pcd_writer)
    if(FASTLIO_TEST_SANITIZER STREQUAL "address,undefined")
      fastlio_test_sanitizer_select(test_ros_scan_bounds test_ros_scan_bounds)
      fastlio_test_sanitizer_select(test_ros_imu_fault test_ros_imu_fault)
    endif()
    # The stationary anchor on the production call chain. Each scenario activates the component in its own
    # forked child; like the scan fixtures it uses the broker's ROS domain and the real /Odometry endpoint.
    # One executable, one CTest entry per gtest suite ("suite:entry suffix:timeout in seconds"), so each entry
    # has a timeout of its own. AnchorNodeEntries runs in every entry and fails when a suite has none. The
    # trace-switch entry leaves the trace of each of its runs among the test results, as samples of the format.
    set(anchor_node_entries
      "AnchorLifecycleNode:core:480"
      "AnchorLifecycleTraceSwitch:trace_switch:600"
      "AnchorLifecycleIdle:idle:180"
      "AnchorLifecycleQueued:queued:240"
      "AnchorLifecycleEvidence:evidence:300"
      "AnchorLifecycleInputs:inputs:240"
      "AnchorLifecycleGate:gate:480"
      "AnchorLifecycleRebuild:rebuild:240"
      "AnchorLifecycleHold:hold:240"
      "AnchorLifecycleExport:export:240"
      "AnchorLifecycleStartup:startup:600"
      "AnchorLifecycleReference:reference:600"
      "AnchorLifecycleLostRecovery:lost_recovery:600"
      "AnchorLifecycleEntryView:entry_view:300"
      "AnchorLifecycleParkedMapWrite:parked_map_write:180")
    ament_add_gtest_executable(test_anchor_lifecycle_node test/test_anchor_lifecycle_node.cpp)
    fastlio_test_sanitize(test_anchor_lifecycle_node)
    set(anchor_node_suites "")
    foreach(anchor_node_entry ${anchor_node_entries})
      string(REPLACE ":" ";" anchor_node_entry "${anchor_node_entry}")
      list(GET anchor_node_entry 0 anchor_node_suite)
      list(GET anchor_node_entry 1 anchor_node_suffix)
      list(GET anchor_node_entry 2 anchor_node_timeout)
      list(APPEND anchor_node_suites "${anchor_node_suite}")
      set(anchor_node_test "test_anchor_lifecycle_node_${anchor_node_suffix}")
      set(anchor_node_result "${AMENT_TEST_RESULTS_DIR}/${PROJECT_NAME}/${anchor_node_test}.gtest.xml")
      ament_add_test(${anchor_node_test}
        COMMAND "$<TARGET_FILE:test_anchor_lifecycle_node>"
          "--gtest_filter=${anchor_node_suite}.*:AnchorNodeEntries.*" "--gtest_output=xml:${anchor_node_result}"
        RUNNER "${FASTLIO_TEST_RUNNER}"
        OUTPUT_FILE "${CMAKE_BINARY_DIR}/ament_cmake_gtest/${anchor_node_test}.txt"
        RESULT_FILE "${anchor_node_result}"
        TIMEOUT ${anchor_node_timeout})
      set_tests_properties(${anchor_node_test} PROPERTIES
        REQUIRED_FILES "$<TARGET_FILE:test_anchor_lifecycle_node>" LABELS "gtest")
    endforeach()
    string(REPLACE ";" ":" anchor_node_suites "${anchor_node_suites}")
    target_include_directories(test_anchor_lifecycle_node PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${CMAKE_CURRENT_SOURCE_DIR}/test ${PCL_INCLUDE_DIRS})
    target_compile_definitions(test_anchor_lifecycle_node PRIVATE
      FASTLIO_TEST_COMPONENT_PATH="$<TARGET_FILE:fastlio_mapping_test_component>"
      FASTLIO_ANCHOR_NODE_SUITES="${anchor_node_suites}"
      FASTLIO_ANCHOR_NODE_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}"
      FASTLIO_ANCHOR_NODE_RESULTS="${AMENT_TEST_RESULTS_DIR}/${PROJECT_NAME}")
    target_link_libraries(test_anchor_lifecycle_node fastlio_mapping_test_component ${PCL_LIBRARIES} Eigen3::Eigen)
    ament_target_dependencies(test_anchor_lifecycle_node ${dependencies} class_loader)
    if(cpp_typesupport_target)
      target_link_libraries(test_anchor_lifecycle_node ${cpp_typesupport_target})
    else()
      rosidl_target_interfaces(test_anchor_lifecycle_node ${PROJECT_NAME} "rosidl_typesupport_cpp")
    endif()
    # One actual component activation per process: production globals are not reset between nodes.
    foreach(capacity_case negative zero small)
      # Direct linking and ClassLoader must resolve the same physical build DSO.
      # APPEND_LIBRARY_DIRS would leave the installed copy ahead of this directory.
      ament_add_gtest(test_ivox_node_capacity_${capacity_case} test/test_ivox_node_capacity.cpp
        RUNNER "${FASTLIO_TEST_RUNNER}" TIMEOUT 30
        ENV "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fastlio_mapping_component>:$ENV{LD_LIBRARY_PATH}")
      target_include_directories(test_ivox_node_capacity_${capacity_case} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${PCL_INCLUDE_DIRS})
      target_compile_definitions(test_ivox_node_capacity_${capacity_case} PRIVATE
        FASTLIO_CAPACITY_${capacity_case} FASTLIO_COMPONENT_PATH="$<TARGET_FILE:fastlio_mapping_component>")
      target_link_libraries(test_ivox_node_capacity_${capacity_case}
        fastlio_mapping_component ${PCL_LIBRARIES} Eigen3::Eigen)
      ament_target_dependencies(test_ivox_node_capacity_${capacity_case} ${dependencies} class_loader)
      add_dependencies(test_ivox_node_capacity_${capacity_case} fastlio_mapping)
      if(cpp_typesupport_target)
        target_link_libraries(test_ivox_node_capacity_${capacity_case} ${cpp_typesupport_target})
      else()
        rosidl_target_interfaces(test_ivox_node_capacity_${capacity_case} ${PROJECT_NAME} "rosidl_typesupport_cpp")
      endif()
    endforeach()
    # The legacy node's front-end contract fixtures (laserMapping S0), each compared with goldens the same
    # executable generates (test/frontend_contract/README.md). The goldens hold x86_64 results; on other
    # architectures the entries are registered skipped and configuration says why. The build string records the
    # compile options a golden was generated with.
    string(TOUPPER "${CMAKE_BUILD_TYPE}" frontend_contract_config)
    set(frontend_contract_build "compiler=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}, \
build_type=${CMAKE_BUILD_TYPE}, flags=${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${frontend_contract_config}}, \
sanitizer=${FASTLIO_TEST_SANITIZER}")
    string(REPLACE ";" " " frontend_contract_build "${frontend_contract_build}")
    string(REGEX REPLACE "[ \t]+" " " frontend_contract_build "${frontend_contract_build}")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
      set(frontend_contract_skip "")
    else()
      set(frontend_contract_skip SKIP_TEST)
      message(STATUS "fast_lio: golden 只适用于 x86_64; the front-end contract entries are skipped on "
                     "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    # Sources are spelled out because the parent repository's structure gates read them without expanding variables.
    ament_add_gtest_executable(test_frontend_parameter_contract_node test/test_frontend_parameter_contract_node.cpp)
    ament_add_gtest_executable(test_frontend_pipeline_contract_node test/test_frontend_pipeline_contract_node.cpp)
    foreach(contract_target test_frontend_parameter_contract_node test_frontend_pipeline_contract_node)
      fastlio_test_sanitize(${contract_target})
      target_include_directories(${contract_target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/test ${PCL_INCLUDE_DIRS})
      target_compile_definitions(${contract_target} PRIVATE
        FASTLIO_TEST_COMPONENT_PATH="$<TARGET_FILE:fastlio_mapping_test_component>"
        FASTLIO_CONTRACT_BUILD="${frontend_contract_build}"
        FASTLIO_CONTRACT_ROS_DISTRO="$ENV{ROS_DISTRO}"
        FASTLIO_CONTRACT_RESULTS="${AMENT_TEST_RESULTS_DIR}/${PROJECT_NAME}")
      target_link_libraries(${contract_target}
        fastlio_mapping_test_component ${PCL_LIBRARIES} Eigen3::Eigen OpenSSL::Crypto)
      ament_target_dependencies(${contract_target} ${dependencies} class_loader)
      if(cpp_typesupport_target)
        target_link_libraries(${contract_target} ${cpp_typesupport_target})
      else()
        rosidl_target_interfaces(${contract_target} ${PROJECT_NAME} "rosidl_typesupport_cpp")
      endif()
    endforeach()
    # Disjoint union shards for FrontendPipelineContract (24 cases) and FrontendPipelineWorker (4 cases).
    # The final shard of each suite uses GTest's '-' exclusion of the preceding shards so any newly added
    # TEST() in that suite automatically lands in the catch-all shard with zero duplicate or dropped cases.
    set(_pipeline_s0
      "FrontendPipelineContract.Match:FrontendPipelineContract.TypedMatch:FrontendPipelineContract.ParkedPriorAndReset:FrontendPipelineContract.PinAndReset:FrontendPipelineContract.ScanDrops:FrontendPipelineContract.ImuCoverageGap:FrontendPipelineContract.ImuInvalidAndScanHole:FrontendPipelineContract.ImuFatal:FrontendPipelineContract.InputEpoch")
    set(_pipeline_s1 "FrontendPipelineContract.Accounting*")
    set(_pipeline_s2
      "FrontendPipelineContract.Measurement*:FrontendPipelineContract.GroundSceneRowsKeepTheirFittedNormals:FrontendPipelineContract.KalmanChannelsLidarRowsEndWithThePosteriorVelocityCovariance")
    set(_pipeline_s3 "FrontendPipelineContract.*-${_pipeline_s0}:${_pipeline_s1}:${_pipeline_s2}")

    set(_worker_s0 "FrontendPipelineWorker.AsyncMapDelayAndReset:FrontendPipelineWorker.Accounting*")
    set(_worker_s1 "FrontendPipelineWorker.EntryViewRecoveryRecordsWhatTheSynchronousPathRecords")
    set(_worker_s2 "FrontendPipelineWorker.*-${_worker_s0}:${_worker_s1}")

    # "CTest entry;executable;gtest filter;timeout in seconds". Every entry runs inside its own
    # domain_coordinator ROS_DOMAIN_ID via FASTLIO_TEST_RUNNER, which forked children inherit.
    foreach(contract_entry
        "test_frontend_parameter_contract_node|test_frontend_parameter_contract_node|FrontendParameterContract.*|600"
        "test_frontend_pipeline_contract_node_shard0|test_frontend_pipeline_contract_node|${_pipeline_s0}|450"
        "test_frontend_pipeline_contract_node_shard1|test_frontend_pipeline_contract_node|${_pipeline_s1}|450"
        "test_frontend_pipeline_contract_node_shard2|test_frontend_pipeline_contract_node|${_pipeline_s2}|450"
        "test_frontend_pipeline_contract_node_shard3|test_frontend_pipeline_contract_node|${_pipeline_s3}|450"
        "test_frontend_pipeline_wheel_endpoint_node|test_frontend_pipeline_contract_node|WheelInput.*|120"
        "test_frontend_pipeline_contract_node_worker_shard0|test_frontend_pipeline_contract_node|${_worker_s0}|600"
        "test_frontend_pipeline_contract_node_worker_shard1|test_frontend_pipeline_contract_node|${_worker_s1}|600"
        "test_frontend_pipeline_contract_node_worker_shard2|test_frontend_pipeline_contract_node|${_worker_s2}|600")
      string(REPLACE "|" ";" contract_entry "${contract_entry}")
      list(GET contract_entry 0 contract_test)
      list(GET contract_entry 1 contract_target)
      list(GET contract_entry 2 contract_filter)
      list(GET contract_entry 3 contract_timeout)
      set(contract_result "${AMENT_TEST_RESULTS_DIR}/${PROJECT_NAME}/${contract_test}.gtest.xml")
      ament_add_test(${contract_test}
        COMMAND "$<TARGET_FILE:${contract_target}>"
          "--gtest_filter=${contract_filter}" "--gtest_output=xml:${contract_result}"
        RUNNER "${FASTLIO_TEST_RUNNER}"
        OUTPUT_FILE "${CMAKE_BINARY_DIR}/ament_cmake_gtest/${contract_test}.txt"
        RESULT_FILE "${contract_result}"
        TIMEOUT ${contract_timeout}
        ${frontend_contract_skip})
      set_tests_properties(${contract_test} PROPERTIES
        REQUIRED_FILES "$<TARGET_FILE:${contract_target}>" LABELS "gtest")
    endforeach()
    # The pipeline scenarios with the map worker on, and the reset that joins it (TSan).
    if(FASTLIO_TEST_SANITIZER STREQUAL "thread")
      foreach(worker_shard 0 1 2)
        fastlio_test_sanitizer_select(
          test_frontend_pipeline_contract_node_worker_shard${worker_shard}
          test_frontend_pipeline_contract_node)
      endforeach()
    endif()
  endif()
  ament_add_gtest(test_cached_plane test/test_cached_plane.cpp)
  target_include_directories(test_cached_plane PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(test_cached_plane Eigen3::Eigen)
  ament_add_gtest(test_correspondence_compaction test/test_correspondence_compaction.cpp)
  target_include_directories(test_correspondence_compaction PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                             ${PCL_INCLUDE_DIRS})
  target_link_libraries(test_correspondence_compaction ${PCL_LIBRARIES})
  ament_add_pytest_test(test_frontend_observation_node test/test_frontend_observation_node.py
    RUNNER "${FASTLIO_TEST_RUNNER}" TIMEOUT 90)
  ament_add_pytest_test(test_frontend_observation_scan_node test/test_frontend_observation_scan_node.py
    RUNNER "${FASTLIO_TEST_RUNNER}"
    TIMEOUT 120
    ENV FASTLIO_SCAN_CONTRACT_OUTPUT=${CMAKE_CURRENT_BINARY_DIR}/test_results/fast_lio/scan_contract)
  ament_add_gtest(test_frontend_observation test/test_frontend_observation.cpp)
  ament_add_gtest(test_frontend_source_contract test/test_frontend_source_contract.cpp)
  target_include_directories(test_frontend_source_contract PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  ament_add_gtest(test_frontend_correlated_update test/test_frontend_correlated_update.cpp)
  target_link_libraries(test_frontend_correlated_update frontend_correlated_update)
  ament_add_gtest(test_frontend_consider_source_filter test/test_frontend_consider_source_filter.cpp)
  target_link_libraries(test_frontend_consider_source_filter frontend_consider_source_filter ${CMAKE_DL_LIBS})
  # Observe the actual audit inputs in tests without changing processCopyAudit.
  target_link_options(test_frontend_consider_source_filter PRIVATE
    "LINKER:--wrap=_ZN7fastlio12joint_source6detail15auditCovarianceERKN5Eigen6MatrixIdLin1ELin1ELi0ELin1ELin1EEE")
  ament_add_gtest(test_frontend_lidar_joint_adapter
    test/test_frontend_lidar_joint_adapter.cpp src/frontend_measurement.cpp include/ikd-Tree/ikd_Tree.cpp
    TIMEOUT 300)
  if(USE_IVOX)
    target_compile_definitions(test_frontend_lidar_joint_adapter PRIVATE USE_IVOX)
  endif()
  target_link_libraries(test_frontend_lidar_joint_adapter frontend_lidar_joint_adapter ${FASTLIO_TEST_ESEKF_LIB} fast_lio_interfaces::fe_export_v2_headers ${PCL_LIBRARIES})
  target_include_directories(test_frontend_lidar_joint_adapter PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${PCL_INCLUDE_DIRS})
  ament_target_dependencies(test_frontend_lidar_joint_adapter ${dependencies})
  if(cpp_typesupport_target)
    target_link_libraries(test_frontend_lidar_joint_adapter ${cpp_typesupport_target})
  else()
    rosidl_target_interfaces(test_frontend_lidar_joint_adapter ${PROJECT_NAME} "rosidl_typesupport_cpp")
  endif()
  ament_add_gtest(test_reference_health_contract test/test_reference_health_contract.cpp)
  target_include_directories(test_reference_health_contract PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_include_directories(test_frontend_observation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(test_frontend_observation OpenSSL::Crypto)
  ament_add_gtest(test_imu_coverage_policy test/test_imu_coverage_policy.cpp)
  target_include_directories(test_imu_coverage_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # A still start through the IMU processing: the dependencies are the timing tests' below.
  ament_add_gtest(test_imu_process_outcome test/test_imu_process_outcome.cpp)
  ament_add_gtest(test_imu_consumption_policy test/test_imu_consumption_policy.cpp)
  target_include_directories(test_imu_consumption_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  ament_add_gtest(test_scan_time_policy test/test_scan_time_policy.cpp)
  target_include_directories(test_scan_time_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  ament_add_gtest(test_scan_history_policy test/test_scan_history_policy.cpp)
  target_include_directories(test_scan_history_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  ament_add_gtest(test_time_admission_accounting test/test_time_admission_accounting.cpp)
  target_include_directories(test_time_admission_accounting PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(test_time_admission_accounting PRIVATE cxx_std_17)
  ament_add_gtest(test_time_admission_policy test/test_time_admission_policy.cpp)
  ament_add_gtest(test_lidar_custody_receiver test/test_lidar_custody_receiver.cpp)
  if(TARGET test_lidar_custody_receiver)
    target_include_directories(test_lidar_custody_receiver PRIVATE include)
  endif()
  # The custody endpoint's callbacks when SIGINT shuts the context down under them.
  ament_add_gtest(test_lidar_custody_input test/test_lidar_custody_input.cpp RUNNER "${FASTLIO_TEST_RUNNER}" TIMEOUT 60)
  if(TARGET test_lidar_custody_input)
    target_include_directories(test_lidar_custody_input PRIVATE include src)
    target_link_libraries(test_lidar_custody_input fast_lio_interfaces::lidar_custody_ros)
    ament_target_dependencies(test_lidar_custody_input rclcpp sensor_msgs fast_lio_interfaces)
  endif()
  # The complete-sequence ledger and source-contract depth: pure C++ headers of fast_lio_interfaces.
  ament_add_gtest(test_sequence_ledger test/test_sequence_ledger.cpp)
  if(TARGET test_sequence_ledger)
    target_link_libraries(test_sequence_ledger fast_lio_interfaces::lidar_custody_ros)
    target_compile_features(test_sequence_ledger PRIVATE cxx_std_17)
  endif()
  target_include_directories(test_time_admission_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(test_time_admission_policy PRIVATE cxx_std_17)
  ament_add_gtest(test_population_moments test/test_population_moments.cpp)
  target_include_directories(test_population_moments PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  ament_add_gtest(test_imu_static_init_gate test/test_imu_static_init_gate.cpp)
  target_include_directories(test_imu_static_init_gate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  ament_add_gtest(test_plane_fit test/test_plane_fit.cpp)
  ament_add_gtest(test_simple_update_tangent test/test_simple_update_tangent.cpp)
  ament_add_gtest(test_route_a_oracles_wheel test/test_route_a_oracles_wheel.cpp TIMEOUT 300)
  ament_add_gtest(test_route_a_oracles_dual_horizon test/test_route_a_oracles_dual_horizon.cpp TIMEOUT 300)
  # The cases from the still window on run the lidar model and the export companion's host on the filter the
  # IMU processing initialised: both are compiled in, on the map backend the node uses.
  ament_add_gtest(test_imu_process_validity test/test_imu_process_validity.cpp src/frontend_parameters_ros.cpp
    src/frontend_measurement.cpp src/frontend_export_witness.cpp
    RUNNER "${FASTLIO_TEST_RUNNER}" TIMEOUT 120)
  target_include_directories(test_imu_process_validity BEFORE PRIVATE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/fast_lio_interfaces/include>")
  if(USE_IVOX)
    target_compile_definitions(test_imu_process_validity PRIVATE USE_IVOX)
  endif()
  ament_add_gtest(test_imu_0906_timing test/test_imu_0906_timing.cpp TIMEOUT 240)
  target_compile_definitions(test_imu_0906_timing PRIVATE
    FASTLIO_0906_FIXTURE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/test/m20_0906_scan_timing.txt")
  ament_add_gtest(test_preprocess_timing test/test_preprocess_timing.cpp src/preprocess.cpp)
  # the consider update on the real estimator (use-ikfom.hpp pulls in the same dependencies);
  # the corridor runs (some 26000 predictions and 1750 lidar updates) need about a minute at -O0
  ament_add_gtest(test_rp_consider_filter test/test_rp_consider_filter.cpp TIMEOUT 300)
  foreach(timing_test test_plane_fit test_simple_update_tangent test_route_a_oracles_wheel test_route_a_oracles_dual_horizon test_imu_process_validity test_imu_0906_timing test_preprocess_timing test_rp_consider_filter test_imu_process_outcome)
    target_include_directories(${timing_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                               ${CMAKE_CURRENT_SOURCE_DIR}/src ${PCL_INCLUDE_DIRS})
    target_link_libraries(${timing_test} ${FASTLIO_TEST_ESEKF_LIB} fast_lio_interfaces::fe_export_v2_headers ${PCL_LIBRARIES} Eigen3::Eigen)
    ament_target_dependencies(${timing_test} ${dependencies})
    if(cpp_typesupport_target)
      target_link_libraries(${timing_test} ${cpp_typesupport_target})
    else()
      rosidl_target_interfaces(${timing_test} ${PROJECT_NAME} "rosidl_typesupport_cpp")
    endif()
  endforeach()
  # Header only, no ROS: esekf::predict carries the covariance through the step's SO3 and S2 transport.
  ament_add_gtest(test_predict_manifold_transport test/test_predict_manifold_transport.cpp)
  target_include_directories(test_predict_manifold_transport PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(test_predict_manifold_transport ${FASTLIO_TEST_ESEKF_LIB} fast_lio_interfaces::fe_export_v2_headers Eigen3::Eigen)
  # Header only, no ROS: the export companion pins a base after the fact as it would have on time, and the
  # thread that runs it beside the scan thread changes no answer.
  ament_add_gtest(test_fe_export_past_pin test/test_fe_export_past_pin.cpp TIMEOUT 120)
  ament_add_gtest(test_fe_export_companion_worker test/test_fe_export_companion_worker.cpp TIMEOUT 120)
  foreach(export_test test_fe_export_past_pin test_fe_export_companion_worker)
    target_include_directories(${export_test} BEFORE PRIVATE
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/fast_lio_interfaces/include>")
    target_link_libraries(${export_test} fast_lio_interfaces::fe_export_v2_headers Eigen3::Eigen)
    fastlio_test_sanitize(${export_test})
    fastlio_test_sanitizer_select(${export_test} ${export_test})
  endforeach()
  ament_add_pytest_test(test_analyze_kalman_channels
    test/test_analyze_kalman_channels.py
  )
  # Pure header, no ROS: the static-hold verdict that decides whether the iEKF
  # may be pinned during a blind stretch.
  ament_add_gtest(test_static_evidence test/test_static_evidence.cpp)
  if(TARGET test_static_evidence)
    target_include_directories(test_static_evidence PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # Pure header, no ROS: which anchor a parked platform may be held to, and when
  # the front end may call its reference trusted again.
  ament_add_gtest(test_lost_recovery_policy test/test_lost_recovery_policy.cpp)
  if(TARGET test_lost_recovery_policy)
    target_include_directories(test_lost_recovery_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  ament_add_gtest(test_stationary_anchor_policy test/test_stationary_anchor_policy.cpp)
  if(TARGET test_stationary_anchor_policy)
    target_include_directories(test_stationary_anchor_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # Pure header, no ROS: the gate that decides when the frozen map may be
  # trusted (and grown) again after a blind stretch.
  ament_add_gtest(test_reanchor_gate test/test_reanchor_gate.cpp)
  if(TARGET test_reanchor_gate)
    target_include_directories(test_reanchor_gate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # Pure header, no ROS: the only check that sees drift the scan keeps hiding.
  ament_add_gtest(test_runaway_watchdog test/test_runaway_watchdog.cpp)
  if(TARGET test_runaway_watchdog)
    target_include_directories(test_runaway_watchdog PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # Pure header, no ROS: the stationary-anchor trace format a checker parses.
  ament_add_gtest(test_anchor_trace test/test_anchor_trace.cpp)
  if(TARGET test_anchor_trace)
    target_include_directories(test_anchor_trace PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # Pure header, Eigen only: which directions of the scan's position information are
  # worth keeping, and by how much to hold back the rest.
  ament_add_gtest(test_degeneracy_policy test/test_degeneracy_policy.cpp)
  if(TARGET test_degeneracy_policy)
    target_include_directories(test_degeneracy_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()
  # Pure header, Eigen only: how much position information the plane normals' noise
  # can fake, and the keep gains and projection that take it out.
  ament_add_gtest(test_normal_noise_floor test/test_normal_noise_floor.cpp)
  if(TARGET test_normal_noise_floor)
    target_include_directories(test_normal_noise_floor PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
    target_link_libraries(test_normal_noise_floor fast_lio_interfaces::fe_export_v2_headers Eigen3::Eigen)
  endif()
  # Pure header, Eigen only: the wheel-speed samples, the per-scan speed fit and the
  # wheel update's measurement model.
  ament_add_gtest(test_wheel_measurement test/test_wheel_measurement.cpp)
  if(TARGET test_wheel_measurement)
    target_include_directories(test_wheel_measurement PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()
  # Pure header, no PCL: one representative per occupied voxel, in one pass.
  ament_add_gtest(test_voxel_downsample test/test_voxel_downsample.cpp)
  if(TARGET test_voxel_downsample)
    target_include_directories(test_voxel_downsample PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # The map backend's prior-map tier: what the live run may take away from it (nothing) and
  # what the guard's recovery drops (only what this run learned).
  ament_add_gtest(test_delayed_map_insertion test/test_delayed_map_insertion.cpp)
  if(TARGET test_delayed_map_insertion)
    target_include_directories(test_delayed_map_insertion PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                               ${PCL_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIR})
    target_link_libraries(test_delayed_map_insertion ${PCL_LIBRARIES})
  endif()
  ament_add_gtest(test_ivox_layering test/test_ivox_layering.cpp)
  if(TARGET test_ivox_layering)
    target_include_directories(test_ivox_layering PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${PCL_INCLUDE_DIRS}
                                                          ${EIGEN3_INCLUDE_DIR})
    target_link_libraries(test_ivox_layering ${PCL_LIBRARIES})
  endif()
  # The map backend's per-voxel occupancy: the dedup-grid relation the per-voxel reserve
  # is sized from, and the two things that are allowed to exceed it.
  ament_add_gtest(test_ivox_voxel_occupancy test/test_ivox_voxel_occupancy.cpp)
  if(TARGET test_ivox_voxel_occupancy)
    target_include_directories(test_ivox_voxel_occupancy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                 ${PCL_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIR})
    target_link_libraries(test_ivox_voxel_occupancy ${PCL_LIBRARIES})
  endif()
  # Pure header, no dependencies: how far from the lidar a map voxel can still be matched, and how much of the map
  # each scan's reach deletion checks.
  ament_add_gtest(test_map_reach test/test_map_reach.cpp)
  if(TARGET test_map_reach)
    target_include_directories(test_map_reach PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # Pure header over the map backend's entry view: the re-anchor gate's evidence by
  # h_share_model's correspondence rules, blind to what the map took in since the view opened.
  ament_add_gtest(test_recovery_view_match test/test_recovery_view_match.cpp)
  if(TARGET test_recovery_view_match)
    target_include_directories(test_recovery_view_match PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                ${PCL_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIR})
    target_link_libraries(test_recovery_view_match ${PCL_LIBRARIES})
  endif()
  # Both map backends, whatever USE_IVOX is: the front end's first local reference needs the initial
  # build to have left the backend holding points, not only to have been called.
  ament_add_gtest(test_map_backend_reference test/test_map_backend_reference.cpp include/ikd-Tree/ikd_Tree.cpp)
  if(TARGET test_map_backend_reference)
    target_include_directories(test_map_backend_reference PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                                  ${PCL_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIR})
    target_link_libraries(test_map_backend_reference ${PCL_LIBRARIES})
  endif()
  # Pure header, Eigen only: what a prior map and its initial pose have to prove before
  # either of them reaches the map backend.
  ament_add_gtest(test_prior_map_load test/test_prior_map_load.cpp)
  if(TARGET test_prior_map_load)
    target_include_directories(test_prior_map_load PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()
  # Pure header, no ROS: the decision table laserMapping.cpp's two scan branches share
  # for "the platform is parked — what may that do to the state?".
  ament_add_gtest(test_zupt_policy test/test_zupt_policy.cpp)
  if(TARGET test_zupt_policy)
    target_include_directories(test_zupt_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  ament_add_gtest(test_parked_hold test/test_parked_hold.cpp)
  if(TARGET test_parked_hold)
    target_include_directories(test_parked_hold PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()
  # Pure header over Eigen: whether a scan taken while the platform is parked writes to the map.
  ament_add_gtest(test_parked_map_write test/test_parked_map_write.cpp)
  if(TARGET test_parked_map_write)
    target_include_directories(test_parked_map_write PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()
  # Pure header, no dependencies: the ring the timing log's ever-growing counters index,
  # written by laserMapping.cpp's callbacks and read back by its shutdown dump.
  ament_add_gtest(test_timing_log_ring test/test_timing_log_ring.cpp)
  if(TARGET test_timing_log_ring)
    target_include_directories(test_timing_log_ring PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # Pure header, no dependencies: how much of the IMU queue a LiDAR outage may leave behind,
  # trimmed by laserMapping.cpp's IMU callback after every push.
  ament_add_gtest(test_imu_backlog_policy test/test_imu_backlog_policy.cpp)
  if(TARGET test_imu_backlog_policy)
    target_include_directories(test_imu_backlog_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  endif()
  # Pure headers, no ROS: the window-mean linear acceleration the levelling prior
  # subtracts from the specific-force mean, and when it must be withheld
  # (docs/PGO_LOOP_TUNING.md section 7.3); the stationary alignment's rows over the
  # filter's state.
  ament_add_gtest(test_gravity_align_kinematics test/test_gravity_align_kinematics.cpp)
  if(TARGET test_gravity_align_kinematics)
    target_include_directories(test_gravity_align_kinematics PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()
  ament_add_gtest(test_gravity_align_esekf_closure test/test_gravity_align_esekf_closure.cpp)
  if(TARGET test_gravity_align_esekf_closure)
    target_include_directories(test_gravity_align_esekf_closure PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
    target_link_libraries(test_gravity_align_esekf_closure ${FASTLIO_TEST_ESEKF_LIB} fast_lio_interfaces::fe_export_v2_headers Eigen3::Eigen)
  endif()
  # Pure header, Eigen only: the covariance side of a state assignment made outside an update (the
  # velocity block after a release, ZUPT or hole clamp) — docs/PGO_LOOP_TUNING.md section 7.7.
  ament_add_gtest(test_covariance_reset test/test_covariance_reset.cpp)
  if(TARGET test_covariance_reset)
    target_include_directories(test_covariance_reset PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()

  # Pure header, Eigen only: the innovation test a point-to-plane correspondence has to pass
  # (docs/PGO_LOOP_TUNING.md section 7.7).
  ament_add_gtest(test_correspondence_gate test/test_correspondence_gate.cpp)
  if(TARGET test_correspondence_gate)
    target_include_directories(test_correspondence_gate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()

  # Pure header, Eigen only: carrying the state across an IMU dropout — gyro average, held velocity and the
  # covariance that says so (the m20 0826 data hole, docs/PGO_LOOP_TUNING.md section 7.8).
  ament_add_gtest(test_imu_gap_prior test/test_imu_gap_prior.cpp)
  if(TARGET test_imu_gap_prior)
    target_include_directories(test_imu_gap_prior PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()

  ament_add_gtest(test_engulf_release test/test_engulf_release.cpp)
  if(TARGET test_engulf_release)
    target_include_directories(test_engulf_release PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
    target_link_libraries(test_engulf_release ${FASTLIO_TEST_ESEKF_LIB} fast_lio_interfaces::fe_export_v2_headers Eigen3::Eigen)
  endif()

  # Pure header, Eigen only: the lidar update as a consider (Schmidt) update for roll/pitch — policy, projector and
  # the Joseph-form covariance checked against the explicit form (docs/PGO_LOOP_TUNING.md section 7.8).
  ament_add_gtest(test_rp_consider test/test_rp_consider.cpp)
  if(TARGET test_rp_consider)
    target_include_directories(test_rp_consider PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${EIGEN3_INCLUDE_DIR})
  endif()

  ament_add_gtest(test_odom_covariance_contract test/test_odom_covariance_contract.cpp)
  if(TARGET test_odom_covariance_contract)
    target_include_directories(test_odom_covariance_contract PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_odom_covariance_contract Eigen3::Eigen)
  endif()

  # Bound GCC's garbage-collected heap growth on heavy Eigen test TUs in 8 GiB containers,
  # not only under FASTLIO_TEST_SANITIZER.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    foreach(heavy_eigen_test
        test_h_model_scan_bounds
        test_spatial_keyframe_witness
        test_frontend_correlated_update
        test_frontend_consider_source_filter
        test_frontend_lidar_joint_adapter
        test_simple_update_tangent
        test_route_a_oracles_wheel
        test_route_a_oracles_dual_horizon
        test_imu_process_validity
        test_imu_0906_timing
        test_rp_consider_filter
        test_imu_process_outcome
        test_predict_manifold_transport
        test_fe_export_past_pin
        test_fe_export_companion_worker
        test_normal_noise_floor
        test_wheel_measurement
        test_gravity_align_kinematics
        test_gravity_align_esekf_closure
        test_engulf_release
        test_rp_consider)
      if(TARGET ${heavy_eigen_test})
        target_compile_options(${heavy_eigen_test} PRIVATE --param=ggc-min-expand=20 --param=ggc-min-heapsize=65536)
      endif()
    endforeach()
  endif()

  if(FASTLIO_TEST_SANITIZER STREQUAL "address,undefined")
    # Under ASan+UBSan+bounds-strict at -g1 -O1 with ggc-min-heapsize=65536, these template-heavy
    # companion and fixture TUs hit GCC 11 SSA/GC blowups while remaining sub-second at runtime
    # under -O0. Keep src/laserMapping.cpp, test/test_rp_consider_filter.cpp and
    # test/test_imu_0906_timing.cpp at -g1 -O1 so the 100k-point scan-bounds and 26k-step
    # consider-filter runtime loops finish in <2 min instead of >8 min.
    set_source_files_properties(
      src/frontend_measurement.cpp
      src/frontend_export_witness.cpp
      src/frontend_correlated_update.cpp
      src/frontend_consider_source_filter.cpp
      src/frontend_lidar_joint_adapter.cpp
      test/test_frontend_correlated_update.cpp
      test/test_frontend_consider_source_filter.cpp
      test/test_frontend_lidar_joint_adapter.cpp
      test/test_spatial_keyframe_witness.cpp
      test/test_normal_noise_floor.cpp
      test/test_imu_process_validity.cpp
      test/test_simple_update_tangent.cpp
      test/test_route_a_oracles_wheel.cpp
      test/test_route_a_oracles_dual_horizon.cpp
      test/test_wheel_measurement.cpp
      test/test_gravity_align_kinematics.cpp
      test/test_gravity_align_esekf_closure.cpp
      test/test_ros_scan_bounds.cpp
      PROPERTIES COMPILE_OPTIONS "-O0" SKIP_PRECOMPILE_HEADERS ON
    )
    # Instrument the non-production math helper libraries and all standalone C++ unit tests
    # so ASan + UBSan + bounds-strict cover iVox, ikd-Tree, preprocess, iEKF/consider math
    # and every front-end policy alongside the node test component.
    foreach(san_lib
        frontend_correlated_update
        frontend_consider_source_filter
        frontend_lidar_joint_adapter)
      fastlio_test_sanitize(${san_lib})
    endforeach()
    foreach(san_unit_test
        test_cached_plane
        test_correspondence_compaction
        test_frontend_observation
        test_frontend_source_contract
        test_frontend_correlated_update
        test_frontend_consider_source_filter
        test_frontend_lidar_joint_adapter
        test_reference_health_contract
        test_imu_coverage_policy
        test_imu_process_outcome
        test_imu_consumption_policy
        test_scan_time_policy
        test_scan_history_policy
        test_time_admission_accounting
        test_time_admission_policy
        test_lidar_custody_receiver
        test_sequence_ledger
        test_population_moments
        test_imu_static_init_gate
        test_plane_fit
        test_simple_update_tangent
        test_route_a_oracles_wheel
        test_route_a_oracles_dual_horizon
        test_imu_process_validity
        test_imu_0906_timing
        test_preprocess_timing
        test_rp_consider_filter
        test_predict_manifold_transport
        test_static_evidence
        test_lost_recovery_policy
        test_stationary_anchor_policy
        test_reanchor_gate
        test_runaway_watchdog
        test_anchor_trace
        test_degeneracy_policy
        test_normal_noise_floor
        test_wheel_measurement
        test_voxel_downsample
        test_delayed_map_insertion
        test_ivox_layering
        test_ivox_voxel_occupancy
        test_map_reach
        test_recovery_view_match
        test_map_backend_reference
        test_prior_map_load
        test_zupt_policy
        test_parked_hold
        test_parked_map_write
        test_timing_log_ring
        test_imu_backlog_policy
        test_gravity_align_kinematics
        test_gravity_align_esekf_closure
        test_covariance_reset
        test_correspondence_gate
        test_imu_gap_prior
        test_engulf_release
        test_rp_consider
        test_odom_covariance_contract)
      if(TARGET ${san_unit_test})
        fastlio_test_sanitize(${san_unit_test})
        fastlio_test_sanitizer_select(${san_unit_test} ${san_unit_test})
      endif()
    endforeach()
  endif()
  if(FASTLIO_TEST_SANITIZER)
    get_property(sanitizer_tests GLOBAL PROPERTY FASTLIO_TEST_SANITIZER_MANIFEST)
    string(REPLACE ";" "\n" sanitizer_tests "${sanitizer_tests}")
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/fastlio_test_sanitizer.txt" CONTENT
      "component fastlio_mapping_test_component $<TARGET_FILE:fastlio_mapping_test_component>
negative_control ${FASTLIO_SANITIZER_NEGATIVE_CONTROL} $<TARGET_FILE:${FASTLIO_SANITIZER_NEGATIVE_CONTROL}>
${sanitizer_tests}
")
  endif()
endif()

# ---------------- Install --------------- #
install(TARGETS fastlio_mapping
  DESTINATION lib/${PROJECT_NAME}
)

install(TARGETS fastlio_mapping_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY config launch rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
