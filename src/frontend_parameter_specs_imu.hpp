#pragma once

#include <string>
#include <vector>

#include "frontend_parameter_spec.hpp"
#include "imu_static_init_gate.hpp"

namespace fast_lio
{
/// IMU initialisation, noise, coverage and gap priors, and the lidar-IMU extrinsics.
/// One spec per parameter, in declaration order, named after the parameter with '.' written '_'. FrontendParameters
/// declares and reads them in the constructor's original order, not domain by domain. The sustained still-window
/// gate, which every product takes, has its parameters default to its own ImuStaticInitParams.
struct ImuParameterSpecs
{
  const ParameterSpec<double> imu_init_still_tol{"imu_init_still_tol", 0.03, 0.03};
  const ParameterSpec<double> imu_init_still_timeout_s{"imu_init_still_timeout_s", 20.0, 20.0};
  const ParameterSpec<double> imu_init_still_min_duration_s{
    "imu_init_still_min_duration_s", ImuStaticInitParams{}.minDurationS, ImuStaticInitParams{}.minDurationS};
  const ParameterSpec<int> imu_init_still_min_samples{
    "imu_init_still_min_samples", ImuStaticInitParams{}.minSamples, ImuStaticInitParams{}.minSamples};
  const ParameterSpec<double> imu_init_still_gyro_rms_max{
    "imu_init_still_gyro_rms_max", ImuStaticInitParams{}.gyroRmsMax, ImuStaticInitParams{}.gyroRmsMax};
  const ParameterSpec<double> imu_init_still_gravity_ref{
    "imu_init_still_gravity_ref", ImuStaticInitParams{}.gravityRef, ImuStaticInitParams{}.gravityRef};
  const ParameterSpec<double> imu_init_still_gravity_tol{
    "imu_init_still_gravity_tol", ImuStaticInitParams{}.gravityTol, ImuStaticInitParams{}.gravityTol};
  const ParameterSpec<double> imu_init_still_max_gap_s{
    "imu_init_still_max_gap_s", ImuStaticInitParams{}.maxGapS, ImuStaticInitParams{}.maxGapS};
  // Continuous noise densities (imu_exact_discretization.hpp): rad^2/s, m^2/s^3, rad^2/s^3 and m^2/s^5.
  const ParameterSpec<double> mapping_gyr_cov{"mapping.gyr_cov", 5.0e-4, 5.0e-4};
  const ParameterSpec<double> mapping_acc_cov{"mapping.acc_cov", 5.0e-4, 5.0e-4};
  const ParameterSpec<double> mapping_b_gyr_cov{"mapping.b_gyr_cov", 5.0e-7, 5.0e-7};
  const ParameterSpec<double> mapping_b_acc_cov{"mapping.b_acc_cov", 5.0e-7, 5.0e-7};
  // Initial accelerometer bias variance P_ba(0), (m/s^2)^2; default matches legacy FAST-LIO1 (0.001).
  const ParameterSpec<double> mapping_init_ba_cov{"mapping.init_ba_cov", 1.0e-3, 1.0e-3};
  const ParameterSpec<double> imu_coverage_max_gap_s{"imu_coverage.max_gap_s", 0.0, 0.0};
  const ParameterSpec<double> imu_coverage_max_extrapolation_s{"imu_coverage.max_extrapolation_s", 0.0, 0.0};
  const ParameterSpec<bool> imu_gap_prior_en{"imu_gap_prior_en", false, false};
  const ParameterSpec<double> imu_gap_min_s{"imu_gap_min_s", 0.1, 0.1};
  const ParameterSpec<double> imu_gap_accel_max{"imu_gap_accel_max", 1.0, 1.0};
  const ParameterSpec<double> imu_gap_accel_max_z{"imu_gap_accel_max_z", 0.2, 0.2};
  const ParameterSpec<double> imu_gap_rate_rp_max{"imu_gap_rate_rp_max", 0.0, 0.0};
  const ParameterSpec<double> imu_gap_rate_yaw_max{"imu_gap_rate_yaw_max", 10.0, 10.0};
  const ParameterSpec<double> imu_gap_verify_s{"imu_gap_verify_s", 0.3, 0.3};
  const ParameterSpec<bool> imu_gap_empty_scans{"imu_gap_empty_scans", false, false};
  const ParameterSpec<bool> mapping_extrinsic_est_en{"mapping.extrinsic_est_en", false, false};
  const ParameterSpec<std::vector<double>> mapping_extrinsic_T{
    "mapping.extrinsic_T", std::vector<double>(), std::vector<double>()};
  const ParameterSpec<std::vector<double>> mapping_extrinsic_R{
    "mapping.extrinsic_R", std::vector<double>(), std::vector<double>()};
};
}  // namespace fast_lio
