/*
 *  Copyright (c) 2019--2023, The University of Hong Kong
 *  All rights reserved.
 *
 *  Author: Dongjiao HE <hdj65822@connect.hku.hk>
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the Universitaet Bremen nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef ESEKFOM_EKF_HPP
#define ESEKFOM_EKF_HPP

#include <Eigen/Core>
#include <Eigen/Geometry>
#ifdef USE_sparse
#include <Eigen/Sparse>
#endif

#include <cstdint>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_types.hpp>
#include <limits>
#include <vector>

#include "../../rp_consider.hpp"
#include "../mtk/build_manifold.hpp"
#include "../mtk/startIdx.hpp"
#include "../mtk/types/S2.hpp"
#include "../mtk/types/SOn.hpp"
#include "../mtk/types/vect.hpp"
#include "util.hpp"

// #define USE_sparse

namespace esekfom
{

using namespace Eigen;

// used for iterated error state EKF update
// for the aim to calculate  measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the
// noise covariance (R) at the same time, by only one function. applied for measurement as a manifold.
template<typename S, typename M, int measurement_noise_dof = M::DOF>
struct share_datastruct
{
  bool valid = false;
  bool converge = false;
  M z;
  Eigen::Matrix<typename S::scalar, M::DOF, measurement_noise_dof> h_v;
  Eigen::Matrix<typename S::scalar, M::DOF, S::DOF> h_x;
  Eigen::Matrix<typename S::scalar, measurement_noise_dof, measurement_noise_dof> R;
};

// used for iterated error state EKF update
// for the aim to calculate  measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the
// noise covariance (R) at the same time, by only one function. applied for measurement as an Eigen matrix whose
// dimension is changing
template<typename T>
struct dyn_share_datastruct
{
  bool valid = false;
  bool converge = false;
  Eigen::Matrix<T, Eigen::Dynamic, 1> z;
  Eigen::Matrix<T, Eigen::Dynamic, 1> h;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> h_v;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> h_x;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> R;
  // A model that has reduced its rows to the normal equations of their plane clusters sets one of the two: over
  // the pose, or over the pose and the lidar extrinsic. The update then solves from them and reads no row of h_x.
  // keyframes are the keyframes the pose equations hit, in the order of their hit_slots; none when no row has one.
  // The filter writes through it: the scan's deskew weight, and the ledger it lends thetaCov for one solve.
  const lio_slam_core::SaturatedLidarNormalEquations<6> * pose_equations = nullptr;
  const lio_slam_core::SaturatedLidarNormalEquations<12> * extrinsic_equations = nullptr;
  lio_slam_core::HitKeyframePrior * keyframes = nullptr;
};

// used for iterated error state EKF update
// for the aim to calculate  measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the
// noise covariance (R) at the same time, by only one function. applied for measurement as a dynamic manifold whose
// dimension or type is changing
template<typename T>
struct dyn_runtime_share_datastruct
{
  bool valid = false;
  bool converge = false;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> h_v;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> h_x;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> R;
};

template<typename state,
         int process_noise_dof,
         typename input = state,
         typename measurement = state,
         int measurement_noise_dof = 0>
class esekf
{
  typedef esekf self;
  enum
  {
    n = state::DOF,
    m = state::DIM,
    l = measurement::DOF
  };

public:
  typedef typename state::scalar scalar_type;
  typedef Matrix<scalar_type, n, n> cov;
  typedef Matrix<scalar_type, m, n> cov_;
#ifdef USE_sparse
  typedef SparseMatrix<scalar_type> spMt;
#endif
  typedef Matrix<scalar_type, n, 1> vectorized_state;
  typedef Matrix<scalar_type, m, 1> flatted_state;
  using vector3 = Eigen::Matrix<scalar_type, 3, 1>;
  using matrix3 = Eigen::Matrix<scalar_type, 3, 3>;
  using rot_type = MTK::SO3<scalar_type>;
  using dyn_vector = Eigen::Matrix<scalar_type, Eigen::Dynamic, 1>;
  using dyn_state_jac = Eigen::Matrix<scalar_type, Eigen::Dynamic, n>;
  using dyn_vector_ref = Eigen::Ref<const dyn_vector>;
  using dyn_state_jac_ref = Eigen::Ref<const dyn_state_jac, 0, Eigen::OuterStride<>>;
  using predict_gain_matrix = Matrix<scalar_type, n, process_noise_dof>;
  using limit_array_ptr = scalar_type *;
  typedef flatted_state processModel(state &, const input &);
  typedef Eigen::Matrix<scalar_type, m, n> processMatrix1(state &, const input &);
  typedef Eigen::Matrix<scalar_type, m, process_noise_dof> processMatrix2(state &, const input &);
  typedef Eigen::Matrix<scalar_type, process_noise_dof, process_noise_dof> processnoisecovariance;
  typedef measurement measurementModel(state &, bool &);
  typedef measurement measurementModel_share(state &, share_datastruct<state, measurement, measurement_noise_dof> &);
  typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, 1> measurementModel_dyn(state &, bool &);
  typedef void measurementModel_dyn_share(state &, dyn_share_datastruct<scalar_type> &);
  // The same model bound to an object: the filter hands back the context it was given at init_dyn_share_context.
  typedef void measurementModelContext_dyn_share(void *, state &, dyn_share_datastruct<scalar_type> &);
  typedef Eigen::Matrix<scalar_type, l, n> measurementMatrix1(state &, bool &);
  typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, n> measurementMatrix1_dyn(state &, bool &);
  typedef Eigen::Matrix<scalar_type, l, measurement_noise_dof> measurementMatrix2(state &, bool &);
  typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> measurementMatrix2_dyn(state &, bool &);
  typedef Eigen::Matrix<scalar_type, measurement_noise_dof, measurement_noise_dof> measurementnoisecovariance;
  typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> measurementnoisecovariance_dyn;

  struct UpdateDiagnostics
  {
    bool valid = false;
    bool converged = false;
    int iterations = 0;
    int measurement_dim = 0;
    scalar_type residual_norm = scalar_type(0);
    scalar_type weighted_residual_squared = scalar_type(0);
    vectorized_state last_dx = vectorized_state::Zero();
    vectorized_state innovation_dx = vectorized_state::Zero();
    vectorized_state gain_row_norm = vectorized_state::Zero();
    vectorized_state correction_projection_row_norm = vectorized_state::Zero();
    vectorized_state covariance_diag_before = vectorized_state::Zero();
    vectorized_state covariance_diag_after = vectorized_state::Zero();
  };

  esekf(const state & x = state(), const cov & P = cov::Identity());

  void init(processModel f_in,
            processMatrix1 f_x_in,
            processMatrix2 f_w_in,
            measurementModel h_in,
            measurementMatrix1 h_x_in,
            measurementMatrix2 h_v_in,
            int maximum_iteration,
            limit_array_ptr limit_vector);

  void init_dyn(processModel f_in,
                processMatrix1 f_x_in,
                processMatrix2 f_w_in,
                measurementModel_dyn h_in,
                measurementMatrix1_dyn h_x_in,
                measurementMatrix2_dyn h_v_in,
                int maximum_iteration,
                limit_array_ptr limit_vector);

  void init_dyn_runtime(processModel f_in,
                        processMatrix1 f_x_in,
                        processMatrix2 f_w_in,
                        measurementMatrix1_dyn h_x_in,
                        measurementMatrix2_dyn h_v_in,
                        int maximum_iteration,
                        limit_array_ptr limit_vector);

  void init_share(processModel f_in,
                  processMatrix1 f_x_in,
                  processMatrix2 f_w_in,
                  measurementModel_share h_share_in,
                  int maximum_iteration,
                  limit_array_ptr limit_vector);

  void init_dyn_share(processModel f_in,
                      processMatrix1 f_x_in,
                      processMatrix2 f_w_in,
                      measurementModel_dyn_share h_dyn_share_in,
                      int maximum_iteration,
                      limit_array_ptr limit_vector);

  void init_dyn_share_context(processModel f_in,
                              processMatrix1 f_x_in,
                              processMatrix2 f_w_in,
                              measurementModelContext_dyn_share h_in,
                              void * context,
                              int maximum_iteration,
                              limit_array_ptr limit_vector);

  void clear_dyn_share_context();

  void init_dyn_runtime_share(processModel f_in,
                              processMatrix1 f_x_in,
                              processMatrix2 f_w_in,
                              int maximum_iteration,
                              limit_array_ptr limit_vector);

  void predict(double & dt, processnoisecovariance & Q, const input & i_in);

  void predict_exact_step(const state & x_next, const cov & transition, const cov & step_noise, double dt_sec = 0.0);

  void predict_exact_imu_step(const vector3 & pos_next,
                              const rot_type & rot_next,
                              const vector3 & vel_next,
                              const cov & transition,
                              const cov & step_noise,
                              double dt_sec = 0.0);

  void update_iterated(measurement & z, measurementnoisecovariance & R);

  void update_iterated_share();

  void update_iterated_dyn(dyn_vector z, measurementnoisecovariance_dyn R);

  void update_iterated_dyn_share();

  template<typename measurement_runtime, typename measurementModel_runtime>
  void update_iterated_dyn_runtime(measurement_runtime z,
                                   measurementnoisecovariance_dyn R,
                                   measurementModel_runtime h_runtime);

  template<typename measurement_runtime, typename measurementModel_dyn_runtime_share>
  void update_iterated_dyn_runtime_share(measurement_runtime z, measurementModel_dyn_runtime_share h);

  void update_iterated_dyn_share_modified(double R, double & solve_time, UpdateDiagnostics * diagnostics = nullptr);

private:
  template<int ActiveDim>
  using ClusteredUpdate = lio_slam_core::CollectiveSkfUpdate<ActiveDim, n>;

  cov tangent_transport(const vectorized_state & dx, state & from);
  void transport_iterated_prior(state & x_propagated, const vectorized_state & dx, vectorized_state & dx_new);
  bool shouldDecoupleLiveInClusteredStep(const lio_slam_core::HitKeyframePrior & prior) const noexcept;

  void solve_clustered_gain(const dyn_share_datastruct<scalar_type> & data,
                            const cov & transport,
                            vectorized_state & K_h,
                            cov & K_x,
                            UpdateDiagnostics * diagnostics);

  template<int ActiveDim>
  void solve_clustered_gain_impl(lio_slam_core::HitKeyframePrior & prior,
                                 const lio_slam_core::SaturatedLidarNormalEquations<ActiveDim> & eq,
                                 const cov & transport,
                                 const Eigen::Matrix<scalar_type, 3, 3> * keep,
                                 ClusteredUpdate<ActiveDim> & update,
                                 vectorized_state & K_h,
                                 cov & K_x,
                                 UpdateDiagnostics * diagnostics);

  template<int ActiveDim>
  void take_clustered_gain(const ClusteredUpdate<ActiveDim> & update,
                           vectorized_state & K_h,
                           cov & K_x,
                           UpdateDiagnostics * diagnostics);

  template<int Dim>
  void close_clustered_step(const dyn_share_datastruct<scalar_type> & data,
                            const cov & reset,
                            ClusteredUpdate<Dim> & update);

  void close_clustered_update(const dyn_share_datastruct<scalar_type> & data, const cov & reset);

  void startPreLinearSteps();
  void startPostLinearSteps();
  void noteActiveCalibrationGroupsUsed() noexcept;
  void composeUpdateTransition(const cov & transition);
  void breakUpdateTransition(bool preserve_calibration = false,
                             bool velocity_only_overwrite = false,
                             bool zero_velocity_constant = false);
  void interruptUpdateTransition();
  void exact_step_covariance(const cov & transition, const cov & step_noise, double dt_sec = 0.0);
  cov apply_correction(const vectorized_state & dx);

public:
  static constexpr int kLidarThetaCols = 7;
  static constexpr int kWheelRigidThetaCols = 6;
  static constexpr int kConsiderThetaCols = kLidarThetaCols + kWheelRigidThetaCols;
  static constexpr int kGaitBiasDim = 3;
  static constexpr double kGaitBiasHorizonSec = 5.0;
  static constexpr double kGaitBiasCutoffSec = 25.0;
  using CalibrationHistory = Eigen::Matrix<scalar_type, n, kConsiderThetaCols>;
  using PersistentStructure9 = Eigen::Matrix<scalar_type, n, 9>;
  using XiCross = Eigen::Matrix<scalar_type, n, kGaitBiasDim>;
  using ThetaCovariance = Eigen::Matrix<scalar_type, kConsiderThetaCols, kConsiderThetaCols>;
  using LidarThetaCovariance = Eigen::Matrix<scalar_type, kLidarThetaCols, kLidarThetaCols>;

  static double gaitBiasDecay(double dt_sec) noexcept;

  void setLidarThetaCovariance(const LidarThetaCovariance & lidar_cov);
  const ThetaCovariance & thetaCovariance() const { return theta_cov_; }
  scalar_type wheelThetaScale() const { return wheel_theta_scale_; }
  scalar_type effectiveLidarThetaScale() const noexcept;
  scalar_type effectiveWheelThetaScale() const noexcept;
  scalar_type effectiveXiScale() const noexcept;
  bool isLidarReacquireDecouplePending() const noexcept;
  bool isLidarThetaReacquirePending() const noexcept { return lidar_theta_reacquire_; }
  bool isResetLiveDecouplePending() const noexcept { return reset_live_decouple_pending_; }
  bool isPreLidarDecoupledLive() const noexcept { return pre_decoupled_live_; }

  void resetCalibration();

  cov totalCovariance() const;

  const cov & wheelImuPrior(double earliest, double now);
  const cov & currentWheelImuPrior() const;
  cov currentGaitBiasPrior() const;
  const XiCross & gaitBiasCross() const { return xi_cross_; }

  void projectCovarianceLinear(const cov & L);
  void seedImuSourcesAtMapSeed(const cov & seed_tail, double seed_beg_sec, double latest_raw_sec);

  cov beginLidarImuSources(
    const cov & process, const cov & head, const cov & next_tail, bool fresh_tail, bool credible_decomposition);

  void noteMeasurementImuStamp(std::int64_t newest);
  cov consumeSampleFeedbackCrossBudget(std::int64_t earliest_raw_sample_ns,
                                       const cov & qd_step,
                                       const cov & transition = cov::Identity());
  const CalibrationHistory * calibrationHistory() const { return calibration_known_ ? &calibration_history_ : nullptr; }
  // Gauge-separated ledger gain. Position and the turn about gravity, which no channel observes absolutely, take the
  // gain that leaves the LiDAR ledger out of its numerator and weighs in its innovation only the tilt the frame and
  // its keyframes disagree on; every other row takes the Schmidt row of the whole ledger. The measurement then
  // passes the ledger zeroed with the tilt-only sensitivities beside it, and the filter lends it its own ledger.
  void setGaugeSeparatedLedgerGain(bool enable) noexcept { gauge_separated_ledger_gain_ = enable; }
  bool gaugeSeparatedLedgerGain() const noexcept { return gauge_separated_ledger_gain_; }

  void apply_linear_state_transform(const cov & F,
                                    const cov & Q_ext,
                                    const PersistentStructure9 * S_add = nullptr,
                                    const matrix3 * shared_vel_cov = nullptr,
                                    const cov * G_imu = nullptr,
                                    double now_sec = 0.0,
                                    const CalibrationHistory * B_theta_extra = nullptr,
                                    const cov * Q_ref_correlated = nullptr);

  void updateLidarScan(double variance,
                       double & solve_time,
                       UpdateDiagnostics * diagnostics,
                       lio_slam_core::LidarDeskewUpdate & scan,
                       const state & propagated);

private:
  static cov sandwich(const cov & a, const cov & m);
  static void sandwichAdd(const cov & a, const cov & m, cov & dst);
  static void symmetrizeInPlace(cov & m);
  static ThetaCovariance defaultThetaCovariance();
  double resolveSourceTimeSec(double now_sec) const;
  vector3 gaugeYawDirection() const;
  bool gaugeSeparatedLedgerApplies(const lio_slam_core::HitKeyframePrior & prior) const noexcept;
  static void swapGaugeNuisance(lio_slam_core::HitKeyframePrior & prior) noexcept;
  template<int ActiveDim>
  void mixGaugeRows(const lio_slam_core::WhitenedLidarStatistic<ActiveDim> & statistic,
                    const Eigen::Matrix<scalar_type, n, ActiveDim> & k_gauge,
                    ClusteredUpdate<ActiveDim> & update) const;

  struct RollingImuSource
  {
    cov older_pred, newer_pred;
    cov older_u, newer_u;
    scalar_type older_s = scalar_type(0), newer_s = scalar_type(0);
    mutable cov older_cached;
    double boundary = -std::numeric_limits<double>::infinity();
    double now = boundary;
    bool reset_without_stamp = false;
    bool active = false;
    void clear();
    static cov materialize(const cov & pred, const cov & u, scalar_type s);
    const cov & currentOlder() const;
    cov newerTotal() const;
    const cov & select(double earliest, double latest);
    cov peekStamped(double earliest) const;
    const cov & selectStamped(double earliest, double latest);
    void carry(const cov & a);
    void predict(const cov & q);
    void add(const cov & addition);
    void addNewer(const cov & addition);
    void setWindowProcess(const cov & older_p, const cov & newer_p);
    void restart(const cov & p);
    void restartVelocityOnly(const cov & p, int vel_idx, bool zero_velocity_constant);
  };
  struct WheelSources
  {
    RollingImuSource lidar_imu_source_, wheel_imu_source_;
    cov feedback_u;
    scalar_type feedback_s = scalar_type(0);
    std::int64_t measurement_stamp = std::numeric_limits<std::int64_t>::min(), feedback_stamp = measurement_stamp;
    bool driven = false;
    static scalar_type metricWeight(int idx) noexcept;
    static scalar_type metricTrace(const cov & m) noexcept;
    static scalar_type metricNorm(const cov & m) noexcept;
    void clearFeedback() noexcept;
    cov feedbackTotal() const;
    void clear();
    void carry(const cov & a);
    void predict(const cov & a, const cov & q);
    void restart(const cov & p);
    void restartVelocityOnly(const cov & p, int vel_idx, bool zero_velocity_constant);
    static cov crossBudget(const cov & g, const cov & introduced);
    void addFeedback(const cov & addition);
    static void addCorrelated(cov & g, const cov & introduced);
    static cov combineCorrelated(const cov & g, const cov & introduced);
  } wheel_sources_, marked_wheel_sources_;
  ThetaCovariance theta_cov_;
  CalibrationHistory calibration_history_;
  CalibrationHistory marked_calibration_history_;
  XiCross xi_cross_;
  XiCross marked_xi_cross_;
  double xi_stamp_sec_ = 0.0, marked_xi_stamp_sec_ = 0.0;
  bool xi_has_stamp_ = false, marked_xi_has_stamp_ = false;
  bool calibration_active_ = false, marked_calibration_active_ = false;
  bool marked_calibration_known_ = true, marked_calibration_started_ = false;
  bool calibration_known_ = true, calibration_started_ = false;
  bool wheel_theta_used_ = false, marked_wheel_theta_used_ = false;
  bool wheel_theta_reacquire_ = false, marked_wheel_theta_reacquire_ = false;
  scalar_type wheel_theta_scale_ = scalar_type(1), marked_wheel_theta_scale_ = scalar_type(1);
  bool lidar_theta_used_ = false, marked_lidar_theta_used_ = false;
  bool lidar_theta_reacquire_ = false, marked_lidar_theta_reacquire_ = false;
  scalar_type lidar_theta_scale_ = scalar_type(1), marked_lidar_theta_scale_ = scalar_type(1);
  bool xi_reacquire_ = false, marked_xi_reacquire_ = false;
  double xi_break_stamp_sec_ = 0.0, marked_xi_break_stamp_sec_ = 0.0;
  bool xi_has_break_stamp_ = false, marked_xi_has_break_stamp_ = false;
  scalar_type xi_scale_ = scalar_type(1), marked_xi_scale_ = scalar_type(1);
  bool reset_live_decouple_pending_ = false, marked_reset_live_decouple_pending_ = false;
  bool reset_live_decoupled_since_take_ = false, marked_reset_live_decoupled_since_take_ = false;
  bool gauge_separated_ledger_gain_ = false, marked_gauge_separated_ledger_gain_ = false;

public:
  void update_simple(const dyn_state_jac_ref & H,
                     const dyn_vector_ref & r,
                     const dyn_vector_ref & R_diag,
                     UpdateDiagnostics * diagnostics = nullptr);

  void update_simple_consider(const dyn_state_jac_ref & H,
                              const dyn_vector_ref & r,
                              const dyn_vector_ref & R_diag,
                              const vectorized_state & gain_rows,
                              UpdateDiagnostics * diagnostics = nullptr);

  template<int MaxRows>
  struct LinearUpdateStep
  {
    cov transition = cov::Identity();
    Eigen::Matrix<scalar_type, n, MaxRows> gain = Eigen::Matrix<scalar_type, n, MaxRows>::Zero();
  };

  template<int MaxRows>
  using SplitJac = Eigen::Matrix<scalar_type, MaxRows, n>;
  template<int MaxRows>
  using SplitVec = Eigen::Matrix<scalar_type, MaxRows, 1>;
  template<int MaxRows>
  using SplitNoise = Eigen::Matrix<scalar_type, MaxRows, MaxRows>;
  template<int MaxRows>
  using SplitPersistent = Eigen::Matrix<scalar_type, MaxRows, 9>;

  template<int MaxRows>
  scalar_type optimalSplitGamma(int rows,
                                const SplitJac<MaxRows> & H_x,
                                const SplitNoise<MaxRows> & R_own,
                                const SplitNoise<MaxRows> & R_shared,
                                const cov & dependent,
                                const SplitPersistent<MaxRows> * persistent = nullptr,
                                double now_sec = 0.0) const;

  template<int MaxRows>
  bool update_split(int rows,
                    const SplitJac<MaxRows> & H_x,
                    const SplitVec<MaxRows> & residual,
                    const SplitNoise<MaxRows> & noise,
                    const cov & dependent,
                    LinearUpdateStep<MaxRows> & step,
                    UpdateDiagnostics * diagnostics = nullptr,
                    const SplitPersistent<MaxRows> * persistent = nullptr,
                    const SplitNoise<MaxRows> * shared_noise = nullptr,
                    double now_sec = 0.0,
                    const SplitNoise<MaxRows> * tail_shared_noise = nullptr);

private:
  template<int MaxRows>
  using SplitSquare = Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, MaxRows, MaxRows>;
  template<int MaxRows>
  using SplitColumn = Eigen::Matrix<scalar_type, Eigen::Dynamic, 1, 0, MaxRows, 1>;
  template<int MaxRows>
  using SplitStateRows = Eigen::Matrix<scalar_type, n, Eigen::Dynamic, 0, n, MaxRows>;
  template<int MaxRows>
  using SplitRigidRows =
    Eigen::Matrix<scalar_type, Eigen::Dynamic, kWheelRigidThetaCols, Eigen::RowMajor, MaxRows, kWheelRigidThetaCols>;
  template<int MaxRows>
  using SplitXiRows = Eigen::Matrix<scalar_type, Eigen::Dynamic, 3, Eigen::RowMajor, MaxRows, 3>;

  template<int MaxRows>
  static bool solve_split_pseudoinverse(const SplitSquare<MaxRows> & S_in, int rows, SplitSquare<MaxRows> & S_plus);

  template<int MaxRows, typename ConsiderRows>
  void keepWheelOnlyCrossOnGaugeRows(const ConsiderRows & D_theta, SplitStateRows<MaxRows> & cal_cross) const;

  template<int MaxRows>
  void record_split_diagnostics(int rows,
                                const SplitColumn<MaxRows> & r,
                                const SplitSquare<MaxRows> & S_plus,
                                const vectorized_state & dx,
                                const SplitStateRows<MaxRows> & K,
                                const cov & correction_projection,
                                UpdateDiagnostics * diagnostics) const;

  template<int MaxRows, typename GainCols, typename NoiseBlock>
  void record_split_shared_feedback(int rows,
                                    const GainCols & L,
                                    const NoiseBlock & R_inflated,
                                    const cov & dependent,
                                    const SplitNoise<MaxRows> * shared_noise,
                                    const SplitNoise<MaxRows> * tail_shared_noise = nullptr);

  template<int MaxRows>
  void finish_split_step(int rows,
                         const SplitNoise<MaxRows> & noise,
                         const cov & dependent,
                         const SplitStateRows<MaxRows> & K,
                         const vectorized_state & dx,
                         const cov & A,
                         const SplitRigidRows<MaxRows> & s6,
                         const SplitXiRows<MaxRows> & s_xi,
                         bool has_rigid,
                         bool has_xi,
                         bool reacquire,
                         scalar_type active_wheel_scale,
                         bool active_xi_reacq,
                         scalar_type active_xi_scale,
                         bool decouple_live,
                         double effective_now,
                         scalar_type xi_decay,
                         const SplitNoise<MaxRows> * shared_noise,
                         LinearUpdateStep<MaxRows> & step,
                         UpdateDiagnostics * diagnostics,
                         const SplitNoise<MaxRows> * tail_shared_noise = nullptr);

public:
  void applyLinearStep(const cov & transition,
                       const cov & Q_post,
                       const CalibrationHistory * B_theta = nullptr,
                       const XiCross * B_xi = nullptr,
                       scalar_type xi_decay = scalar_type(1),
                       bool decouple_live_prior = false);

  bool takeUpdateTransition(cov & transition);
  bool updateTransitionPending() const { return update_pending_; }
  void restartUpdateTransition();

  void markCovariance();
  void restoreCovariance();

  struct LinearStepRecord
  {
    bool exact = false;
    bool lidar_closed = false;
    bool stepped = false;
    bool pre_stepped = false;
    bool pre_has_xi = false;
    bool post_has_xi = false;
    bool pre_decoupled_live = false;
    bool post_decoupled_live = false;
    bool live_reset_decoupled = false;
    scalar_type pre_xi_decay = scalar_type(1);
    scalar_type post_xi_decay = scalar_type(1);
  };

  LinearStepRecord takeLinearSteps(cov & pre_transition,
                                   cov & pre_noise,
                                   CalibrationHistory & pre_theta,
                                   cov & post_transition,
                                   cov & post_noise,
                                   CalibrationHistory & post_theta,
                                   XiCross * pre_xi = nullptr,
                                   XiCross * post_xi = nullptr);
  LinearStepRecord takeLinearSteps(cov & transition, cov & noise);
  LinearStepRecord takeLinearSteps(cov & transition, cov & noise, CalibrationHistory & theta, XiCross * xi = nullptr);
  void restartLinearSteps();
  bool linearStepsUntouched() const { return steps_exact_ && !pre_stepped_ && !steps_pending_ && !lidar_closed_; }
  bool preLidarStepsExact() const { return steps_exact_ && !lidar_closed_; }
  bool hasPreLidarStep() const { return pre_stepped_; }
  const cov & preLidarTransition() const { return pre_transition_; }
  const cov & preLidarNoise() const { return pre_noise_; }
  const CalibrationHistory & preLidarTheta() const { return pre_theta_; }
  const XiCross & preLidarXi() const { return pre_xi_; }
  scalar_type preLidarXiDecay() const { return pre_xi_decay_; }
  bool linearStepsExact() const { return steps_exact_; }
  bool hasPostLidarStep() const { return lidar_closed_ ? steps_pending_ : pre_stepped_; }
  const cov & postLidarTransition() const { return lidar_closed_ ? step_transition_ : pre_transition_; }
  const cov & postLidarNoise() const { return lidar_closed_ ? step_noise_ : pre_noise_; }
  const CalibrationHistory & postLidarTheta() const { return lidar_closed_ ? step_theta_ : pre_theta_; }
  const XiCross & postLidarXi() const { return lidar_closed_ ? step_xi_ : pre_xi_; }
  scalar_type postLidarXiDecay() const { return lidar_closed_ ? step_xi_decay_ : pre_xi_decay_; }
  const lio_slam_core::CollectiveSkfUpdate<6, n> & clusteredPoseUpdate() const { return pose_update_; }

  void change_x(state & input_state);
  void change_P(const cov & input_cov);
  void set_velocity(const vector3 & v);
  void assign_velocity_with_covariance(const vector3 & vel_new, scalar_type sigma_v);

  const state & get_x() const { return x_; }
  const cov & get_P() const { return P_; }
  const cov & predict_transition() const { return F_x1; }
  const predict_gain_matrix & predict_noise_gain() const { return f_w_final; }
  const cov & predict_step_noise() const { return predict_noise_; }

  void setConsiderRotation(int index, const matrix3 & keep);
  void clearConsiderRotation();
  bool considerRotationActive() const { return consider_rot_en_; }
#ifdef FASTLIO_TEST_HOOKS
  template<int = 0>
  int maximumIterationsForTest() const
  {
    return maximum_iter;
  }
#endif

private:
  state x_;
  state x_propagated_;
  measurement m_;
  cov P_;
#ifdef USE_sparse
  spMt l_;
  spMt f_x_1;
  spMt f_x_2;
#endif
  cov F_x1;
  Matrix<scalar_type, n, process_noise_dof> f_w_final;
  cov predict_noise_;
  cov F_x2;
  cov L_;

  processModel * f = nullptr;
  processMatrix1 * f_x = nullptr;
  processMatrix2 * f_w = nullptr;

  measurementModel * h = nullptr;
  measurementMatrix1 * h_x = nullptr;
  measurementMatrix2 * h_v = nullptr;

  measurementModel_dyn * h_dyn = nullptr;
  measurementMatrix1_dyn * h_x_dyn = nullptr;
  measurementMatrix2_dyn * h_v_dyn = nullptr;

  measurementModel_share * h_share = nullptr;
  measurementModel_dyn_share * h_dyn_share = nullptr;

  int maximum_iter = 0;
  scalar_type limit[n];
  bool consider_rot_en_ = false;
  int consider_rot_index_ = -1;
  Eigen::Matrix<scalar_type, 3, 3> consider_rot_keep_;
  lio_slam_core::CollectiveSkfUpdate<6, n> pose_update_;
  lio_slam_core::CollectiveSkfUpdate<12, n> extrinsic_update_;
  lio_slam_core::HitKeyframePrior no_keyframes_;
  cov update_transport_;
  cov pre_transition_;
  cov pre_noise_;
  CalibrationHistory pre_theta_;
  XiCross pre_xi_;
  scalar_type pre_xi_decay_ = scalar_type(1);
  cov step_transition_;
  cov step_noise_;
  CalibrationHistory step_theta_;
  XiCross step_xi_;
  scalar_type step_xi_decay_ = scalar_type(1);
  cov mark_P_;
  cov mark_pre_transition_;
  cov mark_pre_noise_;
  CalibrationHistory mark_pre_theta_;
  XiCross mark_pre_xi_;
  scalar_type mark_pre_xi_decay_ = scalar_type(1);
  cov mark_transition_;
  cov mark_noise_;
  CalibrationHistory mark_theta_;
  XiCross mark_xi_;
  scalar_type mark_xi_decay_ = scalar_type(1);
  bool steps_exact_ = false;
  bool pre_stepped_ = false;
  bool steps_pending_ = false;
  bool pre_decoupled_live_ = false;
  bool post_decoupled_live_ = false;
  bool lidar_closed_ = false;
  bool mark_lidar_closed_ = false;
  bool mark_pre_stepped_ = false;
  bool mark_pending_ = false;
  bool mark_pre_decoupled_live_ = false;
  bool mark_post_decoupled_live_ = false;
  bool mark_exact_ = false;
  cov update_transition_;
  cov mark_update_transition_;
  bool update_pending_ = false;
  bool update_carried_ = true;
  bool update_taken_since_mark_ = false;
  bool mark_update_pending_ = false;
  bool mark_update_carried_ = true;
  measurementModelContext_dyn_share * h_dyn_share_context_ = nullptr;
  void * h_context_ = nullptr;
  dyn_share_datastruct<scalar_type> dyn_share_;

  void initBookkeeping();
  void evaluate_dyn_share(state & x, dyn_share_datastruct<scalar_type> & data);

public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

}  // namespace esekfom

#endif  //  ESEKFOM_EKF_HPP
