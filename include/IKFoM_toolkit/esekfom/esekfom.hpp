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
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <limits>
#include <omp.h>
#include <stdexcept>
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
  bool valid;
  bool converge;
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
  bool valid;
  bool converge;
  Eigen::Matrix<T, Eigen::Dynamic, 1> z;
  Eigen::Matrix<T, Eigen::Dynamic, 1> h;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> h_v;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> h_x;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> R;
  // A model that has reduced its rows to the normal equations of their plane clusters sets one of the two: over
  // the pose, or over the pose and the lidar extrinsic. The update then solves from them and reads no row of h_x.
  // keyframes are the keyframes the pose equations hit, in the order of their hit_slots; none when no row has one.
  const lio_slam_core::SaturatedLidarNormalEquations<6> * pose_equations = nullptr;
  const lio_slam_core::SaturatedLidarNormalEquations<12> * extrinsic_equations = nullptr;
  const lio_slam_core::HitKeyframePrior * keyframes = nullptr;
};

// used for iterated error state EKF update
// for the aim to calculate  measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the
// noise covariance (R) at the same time, by only one function. applied for measurement as a dynamic manifold whose
// dimension or type is changing
template<typename T>
struct dyn_runtime_share_datastruct
{
  bool valid;
  bool converge;
  // Z z;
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
  typedef SparseMatrix<scalar_type> spMt;
  typedef Matrix<scalar_type, n, 1> vectorized_state;
  typedef Matrix<scalar_type, m, 1> flatted_state;
  typedef flatted_state processModel(state &, const input &);
  typedef Eigen::Matrix<scalar_type, m, n> processMatrix1(state &, const input &);
  typedef Eigen::Matrix<scalar_type, m, process_noise_dof> processMatrix2(state &, const input &);
  typedef Eigen::Matrix<scalar_type, process_noise_dof, process_noise_dof> processnoisecovariance;
  typedef measurement measurementModel(state &, bool &);
  typedef measurement measurementModel_share(state &, share_datastruct<state, measurement, measurement_noise_dof> &);
  typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, 1> measurementModel_dyn(state &, bool &);
  // typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, 1> measurementModel_dyn_share(state &,
  // dyn_share_datastruct<scalar_type> &);
  typedef void measurementModel_dyn_share(state &, dyn_share_datastruct<scalar_type> &);
  // The same model bound to an object: the filter hands back the context it was given at init_dyn_share_context.
  typedef void measurementModelContext_dyn_share(void *, state &, dyn_share_datastruct<scalar_type> &);
  typedef Eigen::Matrix<scalar_type, l, n> measurementMatrix1(state &, bool &);
  typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, n> measurementMatrix1_dyn(state &, bool &);
  typedef Eigen::Matrix<scalar_type, l, measurement_noise_dof> measurementMatrix2(state &, bool &);
  typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> measurementMatrix2_dyn(state &, bool &);
  typedef Eigen::Matrix<scalar_type, measurement_noise_dof, measurement_noise_dof> measurementnoisecovariance;
  typedef Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> measurementnoisecovariance_dyn;

  // Optional, fixed-size summaries of one Kalman update. Keeping this generic
  // (state indices only, no FAST-LIO names) lets callers attribute corrections
  // without retaining the potentially huge gain matrix.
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

#if defined(__GNUC__) || defined(__clang__)
#define ESEKFOM_NOINLINE __attribute__((noinline))
#else
#define ESEKFOM_NOINLINE
#endif

  ESEKFOM_NOINLINE esekf(const state & x = state(), const cov & P = cov::Identity()) : x_(x), P_(P)
  {
    initBookkeeping();
#ifdef USE_sparse
    SparseMatrix<scalar_type> ref(n, n);
    ref.setIdentity();
    l_ = ref;
    f_x_2 = ref;
    f_x_1 = ref;
#endif
  };

  // receive system-specific models and their differentions.
  // for measurement as a manifold.
  void init(processModel f_in,
            processMatrix1 f_x_in,
            processMatrix2 f_w_in,
            measurementModel h_in,
            measurementMatrix1 h_x_in,
            measurementMatrix2 h_v_in,
            int maximum_iteration,
            scalar_type limit_vector[n])
  {
    f = f_in;
    f_x = f_x_in;
    f_w = f_w_in;
    h = h_in;
    h_x = h_x_in;
    h_v = h_v_in;

    maximum_iter = maximum_iteration;
    for (int i = 0; i < n; i++) {
      limit[i] = limit_vector[i];
    }

    x_.build_S2_state();
    x_.build_SO3_state();
    x_.build_vect_state();
  }

  // receive system-specific models and their differentions.
  // for measurement as an Eigen matrix whose dimention is chaing.
  void init_dyn(processModel f_in,
                processMatrix1 f_x_in,
                processMatrix2 f_w_in,
                measurementModel_dyn h_in,
                measurementMatrix1_dyn h_x_in,
                measurementMatrix2_dyn h_v_in,
                int maximum_iteration,
                scalar_type limit_vector[n])
  {
    f = f_in;
    f_x = f_x_in;
    f_w = f_w_in;
    h_dyn = h_in;
    h_x_dyn = h_x_in;
    h_v_dyn = h_v_in;

    maximum_iter = maximum_iteration;
    for (int i = 0; i < n; i++) {
      limit[i] = limit_vector[i];
    }

    x_.build_S2_state();
    x_.build_SO3_state();
    x_.build_vect_state();
  }

  // receive system-specific models and their differentions.
  // for measurement as a dynamic manifold whose dimension or type is changing.
  void init_dyn_runtime(processModel f_in,
                        processMatrix1 f_x_in,
                        processMatrix2 f_w_in,
                        measurementMatrix1_dyn h_x_in,
                        measurementMatrix2_dyn h_v_in,
                        int maximum_iteration,
                        scalar_type limit_vector[n])
  {
    f = f_in;
    f_x = f_x_in;
    f_w = f_w_in;
    h_x_dyn = h_x_in;
    h_v_dyn = h_v_in;

    maximum_iter = maximum_iteration;
    for (int i = 0; i < n; i++) {
      limit[i] = limit_vector[i];
    }

    x_.build_S2_state();
    x_.build_SO3_state();
    x_.build_vect_state();
  }

  // receive system-specific models and their differentions
  // for measurement as a manifold.
  // calculate  measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the noise
  // covariance (R) at the same time, by only one function (h_share_in).
  void init_share(processModel f_in,
                  processMatrix1 f_x_in,
                  processMatrix2 f_w_in,
                  measurementModel_share h_share_in,
                  int maximum_iteration,
                  scalar_type limit_vector[n])
  {
    f = f_in;
    f_x = f_x_in;
    f_w = f_w_in;
    h_share = h_share_in;

    maximum_iter = maximum_iteration;
    for (int i = 0; i < n; i++) {
      limit[i] = limit_vector[i];
    }

    x_.build_S2_state();
    x_.build_SO3_state();
    x_.build_vect_state();
  }

  // receive system-specific models and their differentions
  // for measurement as an Eigen matrix whose dimension is changing.
  // calculate  measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the noise
  // covariance (R) at the same time, by only one function (h_dyn_share_in).
  void init_dyn_share(processModel f_in,
                      processMatrix1 f_x_in,
                      processMatrix2 f_w_in,
                      measurementModel_dyn_share h_dyn_share_in,
                      int maximum_iteration,
                      scalar_type limit_vector[n])
  {
    f = f_in;
    f_x = f_x_in;
    f_w = f_w_in;
    h_dyn_share = h_dyn_share_in;
    h_dyn_share_context_ = nullptr;
    h_context_ = nullptr;

    maximum_iter = maximum_iteration;
    for (int i = 0; i < n; i++) {
      limit[i] = limit_vector[i];
    }

    x_.build_S2_state();
    x_.build_SO3_state();
    x_.build_vect_state();
    x_propagated_ = x_;
    resetCalibration();
  }

  // init_dyn_share for a model bound to an object: both dyn_share updates call h_in(context, x, data). The two
  // entries exclude each other, the later one replaces the earlier. The filter does not own the context; whoever
  // binds it clears it with clear_dyn_share_context() before the context goes away.
  void init_dyn_share_context(processModel f_in,
                              processMatrix1 f_x_in,
                              processMatrix2 f_w_in,
                              measurementModelContext_dyn_share h_in,
                              void * context,
                              int maximum_iteration,
                              scalar_type limit_vector[n])
  {
    if (h_in == nullptr || context == nullptr) {
      throw std::invalid_argument("init_dyn_share_context needs a measurement model and its context");
    }
    init_dyn_share(f_in, f_x_in, f_w_in, nullptr, maximum_iteration, limit_vector);
    h_dyn_share_context_ = h_in;
    h_context_ = context;
  }

  // Forgets the bound context. No measurement model is bound afterwards until the next init.
  void clear_dyn_share_context()
  {
    h_dyn_share_context_ = nullptr;
    h_context_ = nullptr;
  }

  // receive system-specific models and their differentions
  // for measurement as a dynamic manifold whose dimension  or type is changing.
  // calculate  measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the noise
  // covariance (R) at the same time, by only one function (h_dyn_share_in). for any scenarios where it is needed
  void init_dyn_runtime_share(
    processModel f_in, processMatrix1 f_x_in, processMatrix2 f_w_in, int maximum_iteration, scalar_type limit_vector[n])
  {
    f = f_in;
    f_x = f_x_in;
    f_w = f_w_in;

    maximum_iter = maximum_iteration;
    for (int i = 0; i < n; i++) {
      limit[i] = limit_vector[i];
    }

    x_.build_S2_state();
    x_.build_SO3_state();
    x_.build_vect_state();
  }

  // iterated error state EKF propogation
  void predict(double & dt, processnoisecovariance & Q, const input & i_in)
  {
    flatted_state f_ = f(x_, i_in);
    cov_ f_x_ = f_x(x_, i_in);
    cov f_x_final;

    Matrix<scalar_type, m, process_noise_dof> f_w_ = f_w(x_, i_in);
    state x_before = x_;
    x_.oplus(f_, dt);

    F_x1 = cov::Identity();
    for (std::vector<std::pair<std::pair<int, int>, int>>::iterator it = x_.vect_state.begin();
         it != x_.vect_state.end();
         it++) {
      int idx = (*it).first.first;
      int dim = (*it).first.second;
      int dof = (*it).second;
      for (int i = 0; i < n; i++) {
        for (int j = 0; j < dof; j++) {
          f_x_final(idx + j, i) = f_x_(dim + j, i);
        }
      }
      for (int i = 0; i < process_noise_dof; i++) {
        for (int j = 0; j < dof; j++) {
          f_w_final(idx + j, i) = f_w_(dim + j, i);
        }
      }
    }
    Matrix<scalar_type, 3, 3> res_temp_SO3;
    MTK::vect<3, scalar_type> seg_SO3;
    for (std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end(); it++) {
      int idx = (*it).first;
      int dim = (*it).second;
      for (int i = 0; i < 3; i++) {
        seg_SO3(i) = -1 * f_(dim + i) * dt;
      }
      MTK::SO3<scalar_type> res;
      res.w() = MTK::exp<scalar_type, 3>(res.vec(), seg_SO3, scalar_type(0.5));
#ifdef USE_sparse
      res_temp_SO3 = res.toRotationMatrix();
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          f_x_1.coeffRef(idx + i, idx + j) = res_temp_SO3(i, j);
        }
      }
#else
      F_x1.template block<3, 3>(idx, idx) = res.toRotationMatrix();
#endif
      res_temp_SO3 = MTK::A_matrix(seg_SO3);
      for (int i = 0; i < n; i++) {
        f_x_final.template block<3, 1>(idx, i) = res_temp_SO3 * (f_x_.template block<3, 1>(dim, i));
      }
      for (int i = 0; i < process_noise_dof; i++) {
        f_w_final.template block<3, 1>(idx, i) = res_temp_SO3 * (f_w_.template block<3, 1>(dim, i));
      }
    }

    Matrix<scalar_type, 2, 3> res_temp_S2;
    Matrix<scalar_type, 2, 2> res_temp_S2_;
    MTK::vect<3, scalar_type> seg_S2;
    for (std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end(); it++) {
      int idx = (*it).first;
      int dim = (*it).second;
      for (int i = 0; i < 3; i++) {
        seg_S2(i) = f_(dim + i) * dt;
      }
      MTK::vect<2, scalar_type> vec = MTK::vect<2, scalar_type>::Zero();
      MTK::SO3<scalar_type> res;
      res.w() = MTK::exp<scalar_type, 3>(res.vec(), seg_S2, scalar_type(0.5));
      Eigen::Matrix<scalar_type, 2, 3> Nx;
      Eigen::Matrix<scalar_type, 3, 2> Mx;
      x_.S2_Nx_yy(Nx, idx);
      x_before.S2_Mx(Mx, vec, idx);
#ifdef USE_sparse
      res_temp_S2_ = Nx * res.toRotationMatrix() * Mx;
      for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
          f_x_1.coeffRef(idx + i, idx + j) = res_temp_S2_(i, j);
        }
      }
#else
      F_x1.template block<2, 2>(idx, idx) = Nx * res.toRotationMatrix() * Mx;
#endif

      Eigen::Matrix<scalar_type, 3, 3> x_before_hat;
      x_before.S2_hat(x_before_hat, idx);
      res_temp_S2 = -Nx * res.toRotationMatrix() * x_before_hat * MTK::A_matrix(seg_S2).transpose();

      for (int i = 0; i < n; i++) {
        f_x_final.template block<2, 1>(idx, i) = res_temp_S2 * (f_x_.template block<3, 1>(dim, i));
      }
      for (int i = 0; i < process_noise_dof; i++) {
        f_w_final.template block<2, 1>(idx, i) = res_temp_S2 * (f_w_.template block<3, 1>(dim, i));
      }
    }

#ifdef USE_sparse
    f_x_1.makeCompressed();
    spMt f_x2 = f_x_final.sparseView();
    spMt f_w1 = f_w_final.sparseView();
    spMt xp = f_x_1 + f_x2 * dt;
    P_ = xp * P_ * xp.transpose() + (f_w1 * dt) * Q * (f_w1 * dt).transpose();
#else
    F_x1 += f_x_final * dt;
    P_ = (F_x1)*P_ * (F_x1).transpose() + (dt * f_w_final) * Q * (dt * f_w_final).transpose();
#endif
    interruptUpdateTransition();
  }

  // One prediction step the caller holds in closed form: the state becomes x_next, the covariance exactly
  // P = transition P transition^T + step_noise. Both are kept for whoever follows this covariance
  // (predict_transition(), predict_step_noise()).
  void predict_exact_step(const state & x_next, const cov & transition, const cov & step_noise, double dt_sec = 0.0)
  {
    x_ = x_next;
    exact_step_covariance(transition, step_noise, dt_sec);
  }

  // predict_exact_step() for the IMU's own step, which moves the position, the attitude and the velocity only: they
  // are written in place, and no state is copied.
  template<typename Position, typename Rotation, typename Velocity>
  void predict_exact_imu_step(const Position & pos_next,
                              const Rotation & rot_next,
                              const Velocity & vel_next,
                              const cov & transition,
                              const cov & step_noise,
                              double dt_sec = 0.0)
  {
    x_.pos = pos_next;
    x_.rot = rot_next;
    x_.vel = vel_next;
    exact_step_covariance(transition, step_noise, dt_sec);
  }

  // iterated error state EKF update for measurement as a manifold.
  void update_iterated(measurement & z, measurementnoisecovariance & R)
  {
    if (!(is_same<typename measurement::scalar, scalar_type>())) {
      std::cerr << "the scalar type of measurment must be the same as the state" << std::endl;
      std::exit(100);
    }
    int t = 0;
    bool converg = true;
    bool valid = true;
    state x_propagated = x_;
    cov P_propagated = P_;

    for (int i = -1; i < maximum_iter; i++) {
      vectorized_state dx, dx_new;
      x_.boxminus(dx, x_propagated);
      dx_new = dx;
#ifdef USE_sparse
      spMt h_x_ = h_x(x_, valid).sparseView();
      spMt h_v_ = h_v(x_, valid).sparseView();
      spMt R_ = R.sparseView();
#else
      Matrix<scalar_type, l, n> h_x_ = h_x(x_, valid);
      Matrix<scalar_type, l, Eigen::Dynamic> h_v_ = h_v(x_, valid);
#endif
      if (!valid) {
        continue;
      }

      P_ = P_propagated;

      Matrix<scalar_type, 3, 3> res_temp_SO3;
      MTK::vect<3, scalar_type> seg_SO3;
      for (std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 3; i++) {
          seg_SO3(i) = dx(idx + i);
        }

        res_temp_SO3 = A_matrix(seg_SO3).transpose();
        dx_new.template block<3, 1>(idx, 0) = res_temp_SO3 * dx.template block<3, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
        }
      }

      Matrix<scalar_type, 2, 2> res_temp_S2;
      MTK::vect<2, scalar_type> seg_S2;
      for (std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 2; i++) {
          seg_S2(i) = dx(idx + i);
        }

        Eigen::Matrix<scalar_type, 2, 3> Nx;
        Eigen::Matrix<scalar_type, 3, 2> Mx;
        x_.S2_Nx_yy(Nx, idx);
        x_propagated.S2_Mx(Mx, seg_S2, idx);
        res_temp_S2 = Nx * Mx;
        dx_new.template block<2, 1>(idx, 0) = res_temp_S2 * dx.template block<2, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
        }
      }

      Matrix<scalar_type, n, l> K_;
      if (n > l) {
#ifdef USE_sparse
        Matrix<scalar_type, l, l> K_temp = h_x_ * P_ * h_x_.transpose();
        spMt R_temp = h_v_ * R_ * h_v_.transpose();
        K_temp += R_temp;
        K_ = P_ * h_x_.transpose() * K_temp.inverse();
#else
        K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * R * h_v_.transpose()).inverse();
#endif
      } else {
#ifdef USE_sparse
        measurementnoisecovariance b = measurementnoisecovariance::Identity();
        Eigen::SparseQR<Eigen::SparseMatrix<scalar_type>, Eigen::COLAMDOrdering<int>> solver;
        solver.compute(R_);
        measurementnoisecovariance R_in_temp = solver.solve(b);
        spMt R_in = R_in_temp.sparseView();
        spMt K_temp = h_x_.transpose() * R_in * h_x_;
        cov P_temp = P_.inverse();
        P_temp += K_temp;
        K_ = P_temp.inverse() * h_x_.transpose() * R_in;
#else
        measurementnoisecovariance R_in = (h_v_ * R * h_v_.transpose()).inverse();
        K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
      }
      Matrix<scalar_type, l, 1> innovation;
      z.boxminus(innovation, h(x_, valid));
      cov K_x = K_ * h_x_;
      Matrix<scalar_type, n, 1> dx_ = K_ * innovation + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
      state x_before = x_;
      x_.boxplus(dx_);

      converg = true;
      for (int i = 0; i < n; i++) {
        if (std::fabs(dx_[i]) > limit[i]) {
          converg = false;
          break;
        }
      }

      if (converg)
        t++;

      if (t > 1 || i == maximum_iter - 1) {
        L_ = P_;

        Matrix<scalar_type, 3, 3> res_temp_SO3;
        MTK::vect<3, scalar_type> seg_SO3;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end();
             it++) {
          int idx = (*it).first;
          for (int i = 0; i < 3; i++) {
            seg_SO3(i) = dx_(i + idx);
          }
          res_temp_SO3 = A_matrix(seg_SO3).transpose();
          for (int i = 0; i < n; i++) {
            L_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
          }
          if (n > l) {
            for (int i = 0; i < l; i++) {
              K_.template block<3, 1>(idx, i) = res_temp_SO3 * (K_.template block<3, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<3, 1>(idx, i) = res_temp_SO3 * (K_x.template block<3, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 3>(i, idx) = (L_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
            P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
          }
        }

        Matrix<scalar_type, 2, 2> res_temp_S2;
        MTK::vect<2, scalar_type> seg_S2;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end();
             it++) {
          int idx = (*it).first;

          for (int i = 0; i < 2; i++) {
            seg_S2(i) = dx_(i + idx);
          }

          Eigen::Matrix<scalar_type, 2, 3> Nx;
          Eigen::Matrix<scalar_type, 3, 2> Mx;
          x_.S2_Nx_yy(Nx, idx);
          x_propagated.S2_Mx(Mx, seg_S2, idx);
          res_temp_S2 = Nx * Mx;

          for (int i = 0; i < n; i++) {
            L_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
          }
          if (n > l) {
            for (int i = 0; i < l; i++) {
              K_.template block<2, 1>(idx, i) = res_temp_S2 * (K_.template block<2, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<2, 1>(idx, i) = res_temp_S2 * (K_x.template block<2, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 2>(i, idx) = (L_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
            P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
          }
        }
        if (n > l) {
          P_ = L_ - K_ * h_x_ * P_;
        } else {
          P_ = L_ - K_x * P_;
        }
        return;
      }
    }
  }

  // iterated error state EKF update for measurement as a manifold.
  // calculate measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the noise
  // covariance (R) at the same time, by only one function.
  void update_iterated_share()
  {
    if (!(is_same<typename measurement::scalar, scalar_type>())) {
      std::cerr << "the scalar type of measurment must be the same as the state" << std::endl;
      std::exit(100);
    }

    int t = 0;
    share_datastruct<state, measurement, measurement_noise_dof> _share;
    _share.valid = true;
    _share.converge = true;
    state x_propagated = x_;
    cov P_propagated = P_;

    for (int i = -1; i < maximum_iter; i++) {
      vectorized_state dx, dx_new;
      x_.boxminus(dx, x_propagated);
      dx_new = dx;
      measurement h = h_share(x_, _share);
      measurement z = _share.z;
      measurementnoisecovariance R = _share.R;
#ifdef USE_sparse
      spMt h_x_ = _share.h_x.sparseView();
      spMt h_v_ = _share.h_v.sparseView();
      spMt R_ = _share.R.sparseView();
#else
      Matrix<scalar_type, l, n> h_x_ = _share.h_x;
      Matrix<scalar_type, l, Eigen::Dynamic> h_v_ = _share.h_v;
#endif
      if (!_share.valid) {
        continue;
      }

      P_ = P_propagated;

      Matrix<scalar_type, 3, 3> res_temp_SO3;
      MTK::vect<3, scalar_type> seg_SO3;
      for (std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 3; i++) {
          seg_SO3(i) = dx(idx + i);
        }

        res_temp_SO3 = A_matrix(seg_SO3).transpose();
        dx_new.template block<3, 1>(idx, 0) = res_temp_SO3 * dx.template block<3, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
        }
      }

      Matrix<scalar_type, 2, 2> res_temp_S2;
      MTK::vect<2, scalar_type> seg_S2;
      for (std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 2; i++) {
          seg_S2(i) = dx(idx + i);
        }

        Eigen::Matrix<scalar_type, 2, 3> Nx;
        Eigen::Matrix<scalar_type, 3, 2> Mx;
        x_.S2_Nx_yy(Nx, idx);
        x_propagated.S2_Mx(Mx, seg_S2, idx);
        res_temp_S2 = Nx * Mx;
        dx_new.template block<2, 1>(idx, 0) = res_temp_S2 * dx.template block<2, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
        }
      }

      Matrix<scalar_type, n, l> K_;
      if (n > l) {
#ifdef USE_sparse
        Matrix<scalar_type, l, l> K_temp = h_x_ * P_ * h_x_.transpose();
        spMt R_temp = h_v_ * R_ * h_v_.transpose();
        K_temp += R_temp;
        K_ = P_ * h_x_.transpose() * K_temp.inverse();
#else
        K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * R * h_v_.transpose()).inverse();
#endif
      } else {
#ifdef USE_sparse
        measurementnoisecovariance b = measurementnoisecovariance::Identity();
        Eigen::SparseQR<Eigen::SparseMatrix<scalar_type>, Eigen::COLAMDOrdering<int>> solver;
        solver.compute(R_);
        measurementnoisecovariance R_in_temp = solver.solve(b);
        spMt R_in = R_in_temp.sparseView();
        spMt K_temp = h_x_.transpose() * R_in * h_x_;
        cov P_temp = P_.inverse();
        P_temp += K_temp;
        K_ = P_temp.inverse() * h_x_.transpose() * R_in;
#else
        measurementnoisecovariance R_in = (h_v_ * R * h_v_.transpose()).inverse();
        K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
      }
      Matrix<scalar_type, l, 1> innovation;
      z.boxminus(innovation, h);
      cov K_x = K_ * h_x_;
      Matrix<scalar_type, n, 1> dx_ = K_ * innovation + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
      state x_before = x_;
      x_.boxplus(dx_);

      _share.converge = true;
      for (int i = 0; i < n; i++) {
        if (std::fabs(dx_[i]) > limit[i]) {
          _share.converge = false;
          break;
        }
      }

      if (_share.converge)
        t++;

      if (t > 1 || i == maximum_iter - 1) {
        L_ = P_;

        Matrix<scalar_type, 3, 3> res_temp_SO3;
        MTK::vect<3, scalar_type> seg_SO3;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end();
             it++) {
          int idx = (*it).first;
          for (int i = 0; i < 3; i++) {
            seg_SO3(i) = dx_(i + idx);
          }
          res_temp_SO3 = A_matrix(seg_SO3).transpose();
          for (int i = 0; i < n; i++) {
            L_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
          }
          if (n > l) {
            for (int i = 0; i < l; i++) {
              K_.template block<3, 1>(idx, i) = res_temp_SO3 * (K_.template block<3, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<3, 1>(idx, i) = res_temp_SO3 * (K_x.template block<3, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 3>(i, idx) = (L_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
            P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
          }
        }

        Matrix<scalar_type, 2, 2> res_temp_S2;
        MTK::vect<2, scalar_type> seg_S2;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end();
             it++) {
          int idx = (*it).first;

          for (int i = 0; i < 2; i++) {
            seg_S2(i) = dx_(i + idx);
          }

          Eigen::Matrix<scalar_type, 2, 3> Nx;
          Eigen::Matrix<scalar_type, 3, 2> Mx;
          x_.S2_Nx_yy(Nx, idx);
          x_propagated.S2_Mx(Mx, seg_S2, idx);
          res_temp_S2 = Nx * Mx;

          for (int i = 0; i < n; i++) {
            L_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
          }
          if (n > l) {
            for (int i = 0; i < l; i++) {
              K_.template block<2, 1>(idx, i) = res_temp_S2 * (K_.template block<2, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<2, 1>(idx, i) = res_temp_S2 * (K_x.template block<2, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 2>(i, idx) = (L_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
            P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
          }
        }
        if (n > l) {
          P_ = L_ - K_ * h_x_ * P_;
        } else {
          P_ = L_ - K_x * P_;
        }
        return;
      }
    }
  }

  // iterated error state EKF update for measurement as an Eigen matrix whose dimension is changing.
  void update_iterated_dyn(Eigen::Matrix<scalar_type, Eigen::Dynamic, 1> z, measurementnoisecovariance_dyn R)
  {
    int t = 0;
    bool valid = true;
    bool converg = true;
    state x_propagated = x_;
    cov P_propagated = P_;
    int dof_Measurement;
    int dof_Measurement_noise = R.rows();
    for (int i = -1; i < maximum_iter; i++) {
      valid = true;
#ifdef USE_sparse
      spMt h_x_ = h_x_dyn(x_, valid).sparseView();
      spMt h_v_ = h_v_dyn(x_, valid).sparseView();
      spMt R_ = R.sparseView();
#else
      Matrix<scalar_type, Eigen::Dynamic, n> h_x_ = h_x_dyn(x_, valid);
      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_v_ = h_v_dyn(x_, valid);
#endif
      Matrix<scalar_type, Eigen::Dynamic, 1> h_ = h_dyn(x_, valid);
      dof_Measurement = h_.rows();
      vectorized_state dx, dx_new;
      x_.boxminus(dx, x_propagated);
      dx_new = dx;
      if (!valid) {
        continue;
      }

      P_ = P_propagated;
      Matrix<scalar_type, 3, 3> res_temp_SO3;
      MTK::vect<3, scalar_type> seg_SO3;
      for (std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 3; i++) {
          seg_SO3(i) = dx(idx + i);
        }

        res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
        dx_new.template block<3, 1>(idx, 0) = res_temp_SO3 * dx_new.template block<3, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
        }
      }

      Matrix<scalar_type, 2, 2> res_temp_S2;
      MTK::vect<2, scalar_type> seg_S2;
      for (std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 2; i++) {
          seg_S2(i) = dx(idx + i);
        }

        Eigen::Matrix<scalar_type, 2, 3> Nx;
        Eigen::Matrix<scalar_type, 3, 2> Mx;
        x_.S2_Nx_yy(Nx, idx);
        x_propagated.S2_Mx(Mx, seg_S2, idx);
        res_temp_S2 = Nx * Mx;
        dx_new.template block<2, 1>(idx, 0) = res_temp_S2 * dx_new.template block<2, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
        }
      }

      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_;
      if (n > dof_Measurement) {
#ifdef USE_sparse
        Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_temp = h_x_ * P_ * h_x_.transpose();
        spMt R_temp = h_v_ * R_ * h_v_.transpose();
        K_temp += R_temp;
        K_ = P_ * h_x_.transpose() * K_temp.inverse();
#else
        K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * R * h_v_.transpose()).inverse();
#endif
      } else {
#ifdef USE_sparse
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> b =
          Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic>::Identity(dof_Measurement_noise,
                                                                               dof_Measurement_noise);
        Eigen::SparseQR<Eigen::SparseMatrix<scalar_type>, Eigen::COLAMDOrdering<int>> solver;
        solver.compute(R_);
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in_temp = solver.solve(b);
        spMt R_in = R_in_temp.sparseView();
        spMt K_temp = h_x_.transpose() * R_in * h_x_;
        cov P_temp = P_.inverse();
        P_temp += K_temp;
        K_ = P_temp.inverse() * h_x_.transpose() * R_in;
#else
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in = (h_v_ * R * h_v_.transpose()).inverse();
        K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
      }
      cov K_x = K_ * h_x_;
      Matrix<scalar_type, n, 1> dx_ = K_ * (z - h_) + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
      state x_before = x_;
      x_.boxplus(dx_);
      converg = true;
      for (int i = 0; i < n; i++) {
        if (std::fabs(dx_[i]) > limit[i]) {
          converg = false;
          break;
        }
      }
      if (converg)
        t++;
      if (t > 1 || i == maximum_iter - 1) {
        L_ = P_;
        std::cout << "iteration time:" << t << "," << i << std::endl;

        Matrix<scalar_type, 3, 3> res_temp_SO3;
        MTK::vect<3, scalar_type> seg_SO3;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end();
             it++) {
          int idx = (*it).first;
          for (int i = 0; i < 3; i++) {
            seg_SO3(i) = dx_(i + idx);
          }
          res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
          for (int i = 0; i < n; i++) {
            L_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
          }
          if (n > dof_Measurement) {
            for (int i = 0; i < dof_Measurement; i++) {
              K_.template block<3, 1>(idx, i) = res_temp_SO3 * (K_.template block<3, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<3, 1>(idx, i) = res_temp_SO3 * (K_x.template block<3, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 3>(i, idx) = (L_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
            P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
          }
        }

        Matrix<scalar_type, 2, 2> res_temp_S2;
        MTK::vect<2, scalar_type> seg_S2;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end();
             it++) {
          int idx = (*it).first;

          for (int i = 0; i < 2; i++) {
            seg_S2(i) = dx_(i + idx);
          }

          Eigen::Matrix<scalar_type, 2, 3> Nx;
          Eigen::Matrix<scalar_type, 3, 2> Mx;
          x_.S2_Nx_yy(Nx, idx);
          x_propagated.S2_Mx(Mx, seg_S2, idx);
          res_temp_S2 = Nx * Mx;

          for (int i = 0; i < n; i++) {
            L_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
          }
          if (n > dof_Measurement) {
            for (int i = 0; i < dof_Measurement; i++) {
              K_.template block<2, 1>(idx, i) = res_temp_S2 * (K_.template block<2, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<2, 1>(idx, i) = res_temp_S2 * (K_x.template block<2, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 2>(i, idx) = (L_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
            P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
          }
        }
        if (n > dof_Measurement) {
          P_ = L_ - K_ * h_x_ * P_;
        } else {
          P_ = L_ - K_x * P_;
        }
        return;
      }
    }
  }
  // iterated error state EKF update for measurement as an Eigen matrix whose dimension is changing.
  // calculate measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the noise
  // covariance (R) at the same time, by only one function.
  void update_iterated_dyn_share()
  {
    int t = 0;
    dyn_share_datastruct<scalar_type> & dyn_share = dyn_share_;
    dyn_share.valid = true;
    dyn_share.converge = true;
    dyn_share.pose_equations = nullptr;
    dyn_share.extrinsic_equations = nullptr;
    dyn_share.keyframes = nullptr;
    state x_propagated = x_;
    cov P_propagated = P_;
    int dof_Measurement;
    int dof_Measurement_noise;
    for (int i = -1; i < maximum_iter; i++) {
      dyn_share.valid = true;
      evaluate_dyn_share(x_, dyn_share);
      // Matrix<scalar_type, Eigen::Dynamic, 1> h = h_dyn_share (x_,  dyn_share);
      Matrix<scalar_type, Eigen::Dynamic, 1> z = dyn_share.z;
      Matrix<scalar_type, Eigen::Dynamic, 1> h = dyn_share.h;
#ifdef USE_sparse
      spMt h_x = dyn_share.h_x.sparseView();
      spMt h_v = dyn_share.h_v.sparseView();
      spMt R_ = dyn_share.R.sparseView();
#else
      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R = dyn_share.R;
      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_x = dyn_share.h_x;
      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_v = dyn_share.h_v;
#endif
      dof_Measurement = h_x.rows();
      dof_Measurement_noise = dyn_share.R.rows();
      vectorized_state dx, dx_new;
      x_.boxminus(dx, x_propagated);
      dx_new = dx;
      if (!(dyn_share.valid)) {
        continue;
      }

      P_ = P_propagated;
      transport_iterated_prior(x_propagated, dx, dx_new);

      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_;
      if (n > dof_Measurement) {
#ifdef USE_sparse
        Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_temp = h_x * P_ * h_x.transpose();
        spMt R_temp = h_v * R_ * h_v.transpose();
        K_temp += R_temp;
        K_ = P_ * h_x.transpose() * K_temp.inverse();
#else
        K_ = P_ * h_x.transpose() * (h_x * P_ * h_x.transpose() + h_v * R * h_v.transpose()).inverse();
#endif
      } else {
#ifdef USE_sparse
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> b =
          Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic>::Identity(dof_Measurement_noise,
                                                                               dof_Measurement_noise);
        Eigen::SparseQR<Eigen::SparseMatrix<scalar_type>, Eigen::COLAMDOrdering<int>> solver;
        solver.compute(R_);
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in_temp = solver.solve(b);
        spMt R_in = R_in_temp.sparseView();
        spMt K_temp = h_x.transpose() * R_in * h_x;
        cov P_temp = P_.inverse();
        P_temp += K_temp;
        K_ = P_temp.inverse() * h_x.transpose() * R_in;
#else
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in = (h_v * R * h_v.transpose()).inverse();
        K_ = (h_x.transpose() * R_in * h_x + P_.inverse()).inverse() * h_x.transpose() * R_in;
#endif
      }

      cov K_x = K_ * h_x;
      Matrix<scalar_type, n, 1> dx_ = K_ * (z - h) + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
      state x_before = x_;
      x_.boxplus(dx_);
      dyn_share.converge = true;
      for (int i = 0; i < n; i++) {
        if (std::fabs(dx_[i]) > limit[i]) {
          dyn_share.converge = false;
          break;
        }
      }
      if (dyn_share.converge)
        t++;
      if (t > 1 || i == maximum_iter - 1) {
        L_ = P_;
        std::cout << "iteration time:" << t << "," << i << std::endl;

        Matrix<scalar_type, 3, 3> res_temp_SO3;
        MTK::vect<3, scalar_type> seg_SO3;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end();
             it++) {
          int idx = (*it).first;
          for (int i = 0; i < 3; i++) {
            seg_SO3(i) = dx_(i + idx);
          }
          res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
          for (int i = 0; i < int(n); i++) {
            L_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
          }
          if (n > dof_Measurement) {
            for (int i = 0; i < dof_Measurement; i++) {
              K_.template block<3, 1>(idx, i) = res_temp_SO3 * (K_.template block<3, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<3, 1>(idx, i) = res_temp_SO3 * (K_x.template block<3, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 3>(i, idx) = (L_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
            P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
          }
        }

        Matrix<scalar_type, 2, 2> res_temp_S2;
        MTK::vect<2, scalar_type> seg_S2;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end();
             it++) {
          int idx = (*it).first;

          for (int i = 0; i < 2; i++) {
            seg_S2(i) = dx_(i + idx);
          }

          Eigen::Matrix<scalar_type, 2, 3> Nx;
          Eigen::Matrix<scalar_type, 3, 2> Mx;
          x_.S2_Nx_yy(Nx, idx);
          x_propagated.S2_Mx(Mx, seg_S2, idx);
          res_temp_S2 = Nx * Mx;

          for (int i = 0; i < n; i++) {
            L_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
          }
          if (n > dof_Measurement) {
            for (int i = 0; i < dof_Measurement; i++) {
              K_.template block<2, 1>(idx, i) = res_temp_S2 * (K_.template block<2, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<2, 1>(idx, i) = res_temp_S2 * (K_x.template block<2, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 2>(i, idx) = (L_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
            P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
          }
        }
        if (n > dof_Measurement) {
          P_ = L_ - K_ * h_x * P_;
        } else {
          P_ = L_ - K_x * P_;
        }
        return;
      }
    }
  }

  // iterated error state EKF update for measurement as a dynamic manifold, whose dimension or type is changing.
  // the measurement and the measurement model are received in a dynamic manner.
  template<typename measurement_runtime, typename measurementModel_runtime>
  void update_iterated_dyn_runtime(measurement_runtime z,
                                   measurementnoisecovariance_dyn R,
                                   measurementModel_runtime h_runtime)
  {
    int t = 0;
    bool valid = true;
    bool converg = true;
    state x_propagated = x_;
    cov P_propagated = P_;
    int dof_Measurement;
    int dof_Measurement_noise;
    for (int i = -1; i < maximum_iter; i++) {
      valid = true;
#ifdef USE_sparse
      spMt h_x_ = h_x_dyn(x_, valid).sparseView();
      spMt h_v_ = h_v_dyn(x_, valid).sparseView();
      spMt R_ = R.sparseView();
#else
      Matrix<scalar_type, Eigen::Dynamic, n> h_x_ = h_x_dyn(x_, valid);
      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_v_ = h_v_dyn(x_, valid);
#endif
      measurement_runtime h_ = h_runtime(x_, valid);
      dof_Measurement = measurement_runtime::DOF;
      dof_Measurement_noise = R.rows();
      vectorized_state dx, dx_new;
      x_.boxminus(dx, x_propagated);
      dx_new = dx;
      if (!valid) {
        continue;
      }

      P_ = P_propagated;
      Matrix<scalar_type, 3, 3> res_temp_SO3;
      MTK::vect<3, scalar_type> seg_SO3;
      for (std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 3; i++) {
          seg_SO3(i) = dx(idx + i);
        }

        res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
        dx_new.template block<3, 1>(idx, 0) = res_temp_SO3 * dx_new.template block<3, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
        }
      }

      Matrix<scalar_type, 2, 2> res_temp_S2;
      MTK::vect<2, scalar_type> seg_S2;
      for (std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 2; i++) {
          seg_S2(i) = dx(idx + i);
        }

        Eigen::Matrix<scalar_type, 2, 3> Nx;
        Eigen::Matrix<scalar_type, 3, 2> Mx;
        x_.S2_Nx_yy(Nx, idx);
        x_propagated.S2_Mx(Mx, seg_S2, idx);
        res_temp_S2 = Nx * Mx;
        dx_new.template block<2, 1>(idx, 0) = res_temp_S2 * dx_new.template block<2, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
        }
      }

      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_;
      if (n > dof_Measurement) {
#ifdef USE_sparse
        Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_temp = h_x_ * P_ * h_x_.transpose();
        spMt R_temp = h_v_ * R_ * h_v_.transpose();
        K_temp += R_temp;
        K_ = P_ * h_x_.transpose() * K_temp.inverse();
#else
        K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * R * h_v_.transpose()).inverse();
#endif
      } else {
#ifdef USE_sparse
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> b =
          Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic>::Identity(dof_Measurement_noise,
                                                                               dof_Measurement_noise);
        Eigen::SparseQR<Eigen::SparseMatrix<scalar_type>, Eigen::COLAMDOrdering<int>> solver;
        solver.compute(R_);
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in_temp = solver.solve(b);
        spMt R_in = R_in_temp.sparseView();
        spMt K_temp = h_x_.transpose() * R_in * h_x_;
        cov P_temp = P_.inverse();
        P_temp += K_temp;
        K_ = P_temp.inverse() * h_x_.transpose() * R_in;
#else
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in = (h_v_ * R * h_v_.transpose()).inverse();
        K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
      }
      cov K_x = K_ * h_x_;
      Eigen::Matrix<scalar_type, measurement_runtime::DOF, 1> innovation;
      z.boxminus(innovation, h_);
      Matrix<scalar_type, n, 1> dx_ = K_ * innovation + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
      state x_before = x_;
      x_.boxplus(dx_);
      converg = true;
      for (int i = 0; i < n; i++) {
        if (std::fabs(dx_[i]) > limit[i]) {
          converg = false;
          break;
        }
      }
      if (converg)
        t++;
      if (t > 1 || i == maximum_iter - 1) {
        L_ = P_;
        std::cout << "iteration time:" << t << "," << i << std::endl;

        Matrix<scalar_type, 3, 3> res_temp_SO3;
        MTK::vect<3, scalar_type> seg_SO3;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end();
             it++) {
          int idx = (*it).first;
          for (int i = 0; i < 3; i++) {
            seg_SO3(i) = dx_(i + idx);
          }
          res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
          for (int i = 0; i < n; i++) {
            L_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
          }
          if (n > dof_Measurement) {
            for (int i = 0; i < dof_Measurement; i++) {
              K_.template block<3, 1>(idx, i) = res_temp_SO3 * (K_.template block<3, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<3, 1>(idx, i) = res_temp_SO3 * (K_x.template block<3, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 3>(i, idx) = (L_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
            P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
          }
        }

        Matrix<scalar_type, 2, 2> res_temp_S2;
        MTK::vect<2, scalar_type> seg_S2;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end();
             it++) {
          int idx = (*it).first;

          for (int i = 0; i < 2; i++) {
            seg_S2(i) = dx_(i + idx);
          }

          Eigen::Matrix<scalar_type, 2, 3> Nx;
          Eigen::Matrix<scalar_type, 3, 2> Mx;
          x_.S2_Nx_yy(Nx, idx);
          x_propagated.S2_Mx(Mx, seg_S2, idx);
          res_temp_S2 = Nx * Mx;

          for (int i = 0; i < n; i++) {
            L_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
          }
          if (n > dof_Measurement) {
            for (int i = 0; i < dof_Measurement; i++) {
              K_.template block<2, 1>(idx, i) = res_temp_S2 * (K_.template block<2, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<2, 1>(idx, i) = res_temp_S2 * (K_x.template block<2, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 2>(i, idx) = (L_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
            P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
          }
        }
        if (n > dof_Measurement) {
          P_ = L_ - K_ * h_x_ * P_;
        } else {
          P_ = L_ - K_x * P_;
        }
        return;
      }
    }
  }

  // iterated error state EKF update for measurement as a dynamic manifold, whose dimension or type is changing.
  // the measurement and the measurement model are received in a dynamic manner.
  // calculate measurement (z), estimate measurement (h), partial differention matrices (h_x, h_v) and the noise
  // covariance (R) at the same time, by only one function.
  template<typename measurement_runtime, typename measurementModel_dyn_runtime_share>
  void update_iterated_dyn_runtime_share(measurement_runtime z, measurementModel_dyn_runtime_share h)
  {
    int t = 0;
    dyn_runtime_share_datastruct<scalar_type> dyn_share;
    dyn_share.valid = true;
    dyn_share.converge = true;
    state x_propagated = x_;
    cov P_propagated = P_;
    int dof_Measurement;
    int dof_Measurement_noise;
    for (int i = -1; i < maximum_iter; i++) {
      dyn_share.valid = true;
      measurement_runtime h_ = h(x_, dyn_share);
      // measurement_runtime z = dyn_share.z;
#ifdef USE_sparse
      spMt h_x = dyn_share.h_x.sparseView();
      spMt h_v = dyn_share.h_v.sparseView();
      spMt R_ = dyn_share.R.sparseView();
#else
      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R = dyn_share.R;
      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_x = dyn_share.h_x;
      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_v = dyn_share.h_v;
#endif
      dof_Measurement = measurement_runtime::DOF;
      dof_Measurement_noise = dyn_share.R.rows();
      vectorized_state dx, dx_new;
      x_.boxminus(dx, x_propagated);
      dx_new = dx;
      if (!(dyn_share.valid)) {
        continue;
      }

      P_ = P_propagated;
      Matrix<scalar_type, 3, 3> res_temp_SO3;
      MTK::vect<3, scalar_type> seg_SO3;
      for (std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 3; i++) {
          seg_SO3(i) = dx(idx + i);
        }

        res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
        dx_new.template block<3, 1>(idx, 0) = res_temp_SO3 * dx_new.template block<3, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
        }
      }

      Matrix<scalar_type, 2, 2> res_temp_S2;
      MTK::vect<2, scalar_type> seg_S2;
      for (std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 2; i++) {
          seg_S2(i) = dx(idx + i);
        }

        Eigen::Matrix<scalar_type, 2, 3> Nx;
        Eigen::Matrix<scalar_type, 3, 2> Mx;
        x_.S2_Nx_yy(Nx, idx);
        x_propagated.S2_Mx(Mx, seg_S2, idx);
        res_temp_S2 = Nx * Mx;
        dx_new.template block<2, 1>(idx, 0) = res_temp_S2 * dx_new.template block<2, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
        }
      }

      Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_;
      if (n > dof_Measurement) {
#ifdef USE_sparse
        Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_temp = h_x * P_ * h_x.transpose();
        spMt R_temp = h_v * R_ * h_v.transpose();
        K_temp += R_temp;
        K_ = P_ * h_x.transpose() * K_temp.inverse();
#else
        K_ = P_ * h_x.transpose() * (h_x * P_ * h_x.transpose() + h_v * R * h_v.transpose()).inverse();
#endif
      } else {
#ifdef USE_sparse
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> b =
          Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic>::Identity(dof_Measurement_noise,
                                                                               dof_Measurement_noise);
        Eigen::SparseQR<Eigen::SparseMatrix<scalar_type>, Eigen::COLAMDOrdering<int>> solver;
        solver.compute(R_);
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in_temp = solver.solve(b);
        spMt R_in = R_in_temp.sparseView();
        spMt K_temp = h_x.transpose() * R_in * h_x;
        cov P_temp = P_.inverse();
        P_temp += K_temp;
        K_ = P_temp.inverse() * h_x.transpose() * R_in;
#else
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in = (h_v * R * h_v.transpose()).inverse();
        K_ = (h_x.transpose() * R_in * h_x + P_.inverse()).inverse() * h_x.transpose() * R_in;
#endif
      }
      cov K_x = K_ * h_x;
      Eigen::Matrix<scalar_type, measurement_runtime::DOF, 1> innovation;
      z.boxminus(innovation, h_);
      Matrix<scalar_type, n, 1> dx_ = K_ * innovation + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
      state x_before = x_;
      x_.boxplus(dx_);
      dyn_share.converge = true;
      for (int i = 0; i < n; i++) {
        if (std::fabs(dx_[i]) > limit[i]) {
          dyn_share.converge = false;
          break;
        }
      }
      if (dyn_share.converge)
        t++;
      if (t > 1 || i == maximum_iter - 1) {
        L_ = P_;
        std::cout << "iteration time:" << t << "," << i << std::endl;

        Matrix<scalar_type, 3, 3> res_temp_SO3;
        MTK::vect<3, scalar_type> seg_SO3;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end();
             it++) {
          int idx = (*it).first;
          for (int i = 0; i < 3; i++) {
            seg_SO3(i) = dx_(i + idx);
          }
          res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
          for (int i = 0; i < int(n); i++) {
            L_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
          }
          if (n > dof_Measurement) {
            for (int i = 0; i < dof_Measurement; i++) {
              K_.template block<3, 1>(idx, i) = res_temp_SO3 * (K_.template block<3, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<3, 1>(idx, i) = res_temp_SO3 * (K_x.template block<3, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 3>(i, idx) = (L_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
            P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
          }
        }

        Matrix<scalar_type, 2, 2> res_temp_S2;
        MTK::vect<2, scalar_type> seg_S2;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end();
             it++) {
          int idx = (*it).first;

          for (int i = 0; i < 2; i++) {
            seg_S2(i) = dx_(i + idx);
          }

          Eigen::Matrix<scalar_type, 2, 3> Nx;
          Eigen::Matrix<scalar_type, 3, 2> Mx;
          x_.S2_Nx_yy(Nx, idx);
          x_propagated.S2_Mx(Mx, seg_S2, idx);
          res_temp_S2 = Nx * Mx;

          for (int i = 0; i < n; i++) {
            L_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
          }
          if (n > dof_Measurement) {
            for (int i = 0; i < dof_Measurement; i++) {
              K_.template block<2, 1>(idx, i) = res_temp_S2 * (K_.template block<2, 1>(idx, i));
            }
          } else {
            for (int i = 0; i < n; i++) {
              K_x.template block<2, 1>(idx, i) = res_temp_S2 * (K_x.template block<2, 1>(idx, i));
            }
          }
          for (int i = 0; i < n; i++) {
            L_.template block<1, 2>(i, idx) = (L_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
            P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
          }
        }
        if (n > dof_Measurement) {
          P_ = L_ - K_ * h_x * P_;
        } else {
          P_ = L_ - K_x * P_;
        }
        return;
      }
    }
  }

  // iterated error state EKF update modified for one specific system.
  void update_iterated_dyn_share_modified(double R, double & solve_time, UpdateDiagnostics * diagnostics = nullptr)
  {
    dyn_share_datastruct<scalar_type> & dyn_share = dyn_share_;
    dyn_share.valid = true;
    dyn_share.converge = true;
    dyn_share.pose_equations = nullptr;
    dyn_share.extrinsic_equations = nullptr;
    dyn_share.keyframes = nullptr;
    int t = 0;
    // Reuse pre-allocated member state so vect_state/SO3_state/S2_state vectors never reallocate on hotpath.
    x_propagated_ = x_;
    state & x_propagated = x_propagated_;
    cov P_propagated = P_;
    int dof_Measurement;
    if (diagnostics != nullptr) {
      *diagnostics = UpdateDiagnostics();
      diagnostics->covariance_diag_before = P_propagated.diagonal();
    }

    Matrix<scalar_type, n, 1> K_h;
    Matrix<scalar_type, n, n> K_x;
    // For the consider update's Joseph form: K R Kᵀ = R G HᵀH Gᵀ with K = G h_xᵀ (large-measurement branch) or
    // R K_ K_ᵀ (small one); the gain factors are kept from the branch that computed K_x.
    Matrix<scalar_type, n, 12> consider_G = Matrix<scalar_type, n, 12>::Zero();
    Matrix<scalar_type, 12, 12> consider_HTH = Matrix<scalar_type, 12, 12>::Zero();
    Matrix<scalar_type, n, n> consider_KKt = Matrix<scalar_type, n, n>::Zero();
    bool consider_small_branch = false;

    vectorized_state dx_new = vectorized_state::Zero();
    bool opened = false;
    for (int i = -1; i < maximum_iter; i++) {
      dyn_share.valid = true;
      evaluate_dyn_share(x_, dyn_share);

      if (!dyn_share.valid) {
        continue;
      }
      opened = true;
      if (diagnostics != nullptr) {
        diagnostics->valid = true;
        diagnostics->iterations = i + 2;
      }

      const bool clustered = dyn_share.pose_equations != nullptr || dyn_share.extrinsic_equations != nullptr;
#ifdef USE_sparse
      spMt h_x_ = dyn_share.h_x.sparseView();
#else
      Eigen::Matrix<scalar_type, Eigen::Dynamic, 12> h_x_;
      if (!clustered)
        h_x_ = dyn_share.h_x;
#endif
      double solve_start = omp_get_wtime();
      dof_Measurement = dyn_share.h_x.rows();
      if (diagnostics != nullptr) {
        diagnostics->measurement_dim = dof_Measurement;
        diagnostics->residual_norm = dyn_share.h.norm();
        // A reference figure by the configured scalar R: a clustered update weighs its rows by their clusters.
        diagnostics->weighted_residual_squared = dyn_share.h.squaredNorm() / R;
      }
      vectorized_state dx;
      x_.boxminus(dx, x_propagated);
      dx_new = dx;

      P_ = P_propagated;

      Matrix<scalar_type, 3, 3> res_temp_SO3;
      MTK::vect<3, scalar_type> seg_SO3;
      for (std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 3; i++) {
          seg_SO3(i) = dx(idx + i);
        }

        res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
        dx_new.template block<3, 1>(idx, 0) = res_temp_SO3 * dx_new.template block<3, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
        }
      }

      Matrix<scalar_type, 2, 2> res_temp_S2;
      MTK::vect<2, scalar_type> seg_S2;
      for (std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end(); it++) {
        int idx = (*it).first;
        int dim = (*it).second;
        for (int i = 0; i < 2; i++) {
          seg_S2(i) = dx(idx + i);
        }

        Eigen::Matrix<scalar_type, 2, 3> Nx;
        Eigen::Matrix<scalar_type, 3, 2> Mx;
        x_.S2_Nx_yy(Nx, idx);
        x_propagated.S2_Mx(Mx, seg_S2, idx);
        res_temp_S2 = Nx * Mx;
        dx_new.template block<2, 1>(idx, 0) = res_temp_S2 * dx_new.template block<2, 1>(idx, 0);
        for (int i = 0; i < n; i++) {
          P_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
        }
        for (int i = 0; i < n; i++) {
          P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
        }
      }
      if (clustered) {
        solve_clustered_gain(dyn_share, tangent_transport(dx, x_propagated), K_h, K_x, diagnostics);
      } else if (n > dof_Measurement) {
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_x_cur =
          Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic>::Zero(dof_Measurement, n);
        h_x_cur.topLeftCorner(dof_Measurement, 12) = h_x_;

        Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> K_ =
          P_ * h_x_cur.transpose() *
          (h_x_cur * P_ * h_x_cur.transpose() / R +
           Eigen::Matrix<double, Dynamic, Dynamic>::Identity(dof_Measurement, dof_Measurement))
            .inverse() /
          R;
        K_h = K_ * dyn_share.h;
        K_x = K_ * h_x_cur;
        if (consider_rot_en_) {
          consider_KKt = K_ * K_.transpose();
          consider_small_branch = true;
        }
      } else {
#ifdef USE_sparse
        // Eigen::Matrix<scalar_type, n, n> b = Eigen::Matrix<scalar_type, n, n>::Identity();
        // Eigen::SparseQR<Eigen::SparseMatrix<scalar_type>, Eigen::COLAMDOrdering<int>> solver;
        spMt A = h_x_.transpose() * h_x_;
        cov P_temp = (P_ / R).inverse();
        P_temp.template block<12, 12>(0, 0) += A;
        P_temp = P_temp.inverse();
        /*
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_x_cur = Eigen::Matrix<scalar_type, Eigen::Dynamic,
        Eigen::Dynamic>::Zero(dof_Measurement, n); h_x_cur.col(0) = h_x_.col(0); h_x_cur.col(1) = h_x_.col(1);
        h_x_cur.col(2) = h_x_.col(2);
        h_x_cur.col(3) = h_x_.col(3);
        h_x_cur.col(4) = h_x_.col(4);
        h_x_cur.col(5) = h_x_.col(5);
        h_x_cur.col(6) = h_x_.col(6);
        h_x_cur.col(7) = h_x_.col(7);
        h_x_cur.col(8) = h_x_.col(8);
        h_x_cur.col(9) = h_x_.col(9);
        h_x_cur.col(10) = h_x_.col(10);
        h_x_cur.col(11) = h_x_.col(11);
        */
        K_ = P_temp.template block<n, 12>(0, 0) * h_x_.transpose();
        K_x = cov::Zero();
        K_x.template block<n, 12>(0, 0) = P_inv.template block<n, 12>(0, 0) * HTH;
        /*
        solver.compute(R_);
        Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in_temp = solver.solve(b);
        spMt R_in =R_in_temp.sparseView();
        spMt K_temp = h_x.transpose() * R_in * h_x;
        cov P_temp = P_.inverse();
        P_temp += K_temp;
        K_ = P_temp.inverse() * h_x.transpose() * R_in;
        */
#else
        cov P_temp = (P_ / R).inverse();
        Eigen::Matrix<scalar_type, 12, 12> HTH = h_x_.transpose() * h_x_;
        P_temp.template block<12, 12>(0, 0) += HTH;
        cov P_inv = P_temp.inverse();
        K_h = P_inv.template block<n, 12>(0, 0) * h_x_.transpose() * dyn_share.h;
        if (diagnostics != nullptr) {
          const Eigen::Matrix<scalar_type, n, 12> gain_left = P_inv.template block<n, 12>(0, 0);
          for (int row = 0; row < n; ++row) {
            const scalar_type gain_norm_squared = (gain_left.row(row) * HTH * gain_left.row(row).transpose())(0, 0);
            diagnostics->gain_row_norm(row) = std::sqrt(std::max(scalar_type(0), gain_norm_squared));
          }
        }
        K_x.setZero();
        K_x.template block<n, 12>(0, 0) = P_inv.template block<n, 12>(0, 0) * HTH;
        if (consider_rot_en_) {
          consider_G = P_inv.template block<n, 12>(0, 0);
          consider_HTH = HTH;
          consider_small_branch = false;
        }
#endif
      }

      // Consider update (rp_consider.hpp): the gain rows of the considered rotation directions are projected out
      // of the increment; K_x itself stays the full gain, the covariance below needs it that way. The clustered
      // gain comes projected.
      Matrix<scalar_type, n, 1> dx_;
      if (consider_rot_en_ && !clustered) {
        Matrix<scalar_type, n, 1> K_h_c = K_h;
        Matrix<scalar_type, n, n> K_x_c = K_x;
        K_h_c.template block<3, 1>(consider_rot_index_, 0) =
          consider_rot_keep_ * K_h.template block<3, 1>(consider_rot_index_, 0);
        K_x_c.template block<3, n>(consider_rot_index_, 0) =
          consider_rot_keep_ * K_x.template block<3, n>(consider_rot_index_, 0);
        dx_ = K_h_c + (K_x_c - Matrix<scalar_type, n, n>::Identity()) * dx_new;
      } else {
        dx_ = K_h + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
      }
      if (diagnostics != nullptr) {
        diagnostics->last_dx = dx_;
        diagnostics->innovation_dx = K_h;
        for (int row = 0; row < n; ++row) {
          // The modified LiDAR solve eliminates measurement dimension;
          // K_x is the resulting state-space correction projection.
          diagnostics->correction_projection_row_norm(row) = K_x.row(row).norm();
        }
      }
      const cov reset_step = apply_correction(dx_);
      dyn_share.converge = true;
      for (int i = 0; i < n; i++) {
        if (std::fabs(dx_[i]) > limit[i]) {
          dyn_share.converge = false;
          break;
        }
      }
      if (dyn_share.converge)
        t++;

      if (!t && i == maximum_iter - 2) {
        dyn_share.converge = true;
      }
      if (diagnostics != nullptr) {
        diagnostics->converged = dyn_share.converge;
      }

      if (t > 1 || i == maximum_iter - 1) {
        if (clustered) {
          close_clustered_update(dyn_share, reset_step);
          if (diagnostics != nullptr)
            diagnostics->covariance_diag_after = P_.diagonal();
          solve_time += omp_get_wtime() - solve_start;
          return;
        }
        steps_exact_ = false;
        breakUpdateTransition();
        L_ = P_;
        // Consider update (rp_consider.hpp): the Joseph form of the projected gain, (I − M K H) P (I − M K H)ᵀ +
        // M K R Kᵀ M, evaluated on the covariance of this linearisation point before the tangent-space
        // transformation below, which then carries it exactly as it carries L_. Two positive semi-definite terms:
        // the update cannot leave P indefinite however many considered scans follow each other.
        cov P_consider = cov::Zero();
        if (consider_rot_en_) {
          cov IMKH = cov::Identity() - K_x;
          // rows of the considered block: I − keep · (K H)
          IMKH.template block<3, n>(consider_rot_index_, 0) =
            cov::Identity().template block<3, n>(consider_rot_index_, 0) -
            consider_rot_keep_ * K_x.template block<3, n>(consider_rot_index_, 0);
          cov KRKt =
            consider_small_branch ? cov(R * consider_KKt) : cov(R * consider_G * consider_HTH * consider_G.transpose());
          cov M = cov::Identity();
          M.template block<3, 3>(consider_rot_index_, consider_rot_index_) = consider_rot_keep_;
          P_consider = IMKH * P_ * IMKH.transpose() + M * KRKt * M;
          P_consider = cov(0.5 * (P_consider + P_consider.transpose()));
        }
        // std::cout << "iteration time" << t << "," << i << std::endl;
        Matrix<scalar_type, 3, 3> res_temp_SO3;
        MTK::vect<3, scalar_type> seg_SO3;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.SO3_state.begin(); it != x_.SO3_state.end();
             it++) {
          int idx = (*it).first;
          for (int i = 0; i < 3; i++) {
            seg_SO3(i) = dx_(i + idx);
          }
          res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
          for (int i = 0; i < n; i++) {
            L_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
          }
          if (consider_rot_en_) {
            for (int i = 0; i < n; i++) {
              P_consider.template block<3, 1>(idx, i) = res_temp_SO3 * (P_consider.template block<3, 1>(idx, i));
            }
            for (int i = 0; i < n; i++) {
              P_consider.template block<1, 3>(i, idx) =
                (P_consider.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
            }
          }
          // if(n > dof_Measurement)
          // {
          // 	for(int i = 0; i < dof_Measurement; i++){
          // 		K_.template block<3, 1>(idx, i) = res_temp_SO3 * (K_. template block<3, 1>(idx, i));
          // 	}
          // }
          // else
          // {
          for (int i = 0; i < 12; i++) {
            K_x.template block<3, 1>(idx, i) = res_temp_SO3 * (K_x.template block<3, 1>(idx, i));
          }
          //}
          for (int i = 0; i < n; i++) {
            L_.template block<1, 3>(i, idx) = (L_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
            P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
          }
        }

        Matrix<scalar_type, 2, 2> res_temp_S2;
        for (typename std::vector<std::pair<int, int>>::iterator it = x_.S2_state.begin(); it != x_.S2_state.end();
             it++) {
          int idx = (*it).first;
          res_temp_S2 = reset_step.template block<2, 2>(idx, idx);
          for (int i = 0; i < n; i++) {
            L_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
          }
          if (consider_rot_en_) {
            for (int i = 0; i < n; i++) {
              P_consider.template block<2, 1>(idx, i) = res_temp_S2 * (P_consider.template block<2, 1>(idx, i));
            }
            for (int i = 0; i < n; i++) {
              P_consider.template block<1, 2>(i, idx) =
                (P_consider.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
            }
          }
          // if(n > dof_Measurement)
          // {
          // 	for(int i = 0; i < dof_Measurement; i++){
          // 		K_. template block<2, 1>(idx, i) = res_temp_S2 * (K_. template block<2, 1>(idx, i));
          // 	}
          // }
          // else
          // {
          for (int i = 0; i < 12; i++) {
            K_x.template block<2, 1>(idx, i) = res_temp_S2 * (K_x.template block<2, 1>(idx, i));
          }
          //}
          for (int i = 0; i < n; i++) {
            L_.template block<1, 2>(i, idx) = (L_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
            P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
          }
        }

        if (consider_rot_en_) {
          P_ = P_consider;
        } else {
          P_ = L_ - K_x.template block<n, 12>(0, 0) * P_.template block<12, n>(0, 0);
        }
        if (diagnostics != nullptr) {
          diagnostics->covariance_diag_after = P_.diagonal();
        }
        solve_time += omp_get_wtime() - solve_start;
        return;
      }
      solve_time += omp_get_wtime() - solve_start;
    }
    // Iterations that moved the covariance to their tangent and never closed leave it there.
    if (opened) {
      steps_exact_ = false;
      breakUpdateTransition();
    }
  }

private:
  // How the tangent at `from` boxplus dx differs from the tangent the correction dx was taken in: block diagonal,
  // A(dx)^T on each rotation and Nx Mx on each direction, identity elsewhere. x_ is the state the correction led to.
  cov tangent_transport(const vectorized_state & dx, state & from)
  {
    cov transport = cov::Identity();
    for (const auto & entry : x_.SO3_state) {
      const MTK::vect<3, scalar_type> rotation_delta = dx.template segment<3>(entry.first);
      transport.template block<3, 3>(entry.first, entry.first) = MTK::A_matrix(rotation_delta).transpose();
    }
    for (const auto & entry : x_.S2_state) {
      const MTK::vect<2, scalar_type> direction_delta = dx.template segment<2>(entry.first);
      Eigen::Matrix<scalar_type, 2, 3> Nx;
      Eigen::Matrix<scalar_type, 3, 2> Mx;
      x_.S2_Nx_yy(Nx, entry.first);
      from.S2_Mx(Mx, direction_delta, entry.first);
      transport.template block<2, 2>(entry.first, entry.first) = Nx * Mx;
    }
    return transport;
  }

  void transport_iterated_prior(const state & x_propagated, const vectorized_state & dx, vectorized_state & dx_new)
  {
    for (auto it = x_.SO3_state.begin(); it != x_.SO3_state.end(); ++it) {
      const int idx = it->first;
      MTK::vect<3, scalar_type> seg_SO3;
      for (int i = 0; i < 3; ++i)
        seg_SO3(i) = dx(idx + i);
      const Matrix<scalar_type, 3, 3> res_temp_SO3 = MTK::A_matrix(seg_SO3).transpose();
      dx_new.template block<3, 1>(idx, 0) = res_temp_SO3 * dx_new.template block<3, 1>(idx, 0);
      for (int i = 0; i < n; ++i)
        P_.template block<3, 1>(idx, i) = res_temp_SO3 * (P_.template block<3, 1>(idx, i));
      for (int i = 0; i < n; ++i)
        P_.template block<1, 3>(i, idx) = (P_.template block<1, 3>(i, idx)) * res_temp_SO3.transpose();
    }
    for (auto it = x_.S2_state.begin(); it != x_.S2_state.end(); ++it) {
      const int idx = it->first;
      MTK::vect<2, scalar_type> seg_S2;
      for (int i = 0; i < 2; ++i)
        seg_S2(i) = dx(idx + i);
      Eigen::Matrix<scalar_type, 2, 3> Nx;
      Eigen::Matrix<scalar_type, 3, 2> Mx;
      x_.S2_Nx_yy(Nx, idx);
      x_propagated.S2_Mx(Mx, seg_S2, idx);
      const Matrix<scalar_type, 2, 2> res_temp_S2 = Nx * Mx;
      dx_new.template block<2, 1>(idx, 0) = res_temp_S2 * dx_new.template block<2, 1>(idx, 0);
      for (int i = 0; i < n; ++i)
        P_.template block<2, 1>(idx, i) = res_temp_S2 * (P_.template block<2, 1>(idx, i));
      for (int i = 0; i < n; ++i)
        P_.template block<1, 2>(i, idx) = (P_.template block<1, 2>(i, idx)) * res_temp_S2.transpose();
    }
  }

  bool shouldDecoupleLiveInClusteredStep(const lio_slam_core::HitKeyframePrior & prior) const noexcept
  {
    const bool lidar_reacq_hit = lidar_theta_reacquire_ && reset_live_decouple_pending_ &&
                                 prior.poseTheta.rows() == 6 && prior.poseTheta.cols() >= kLidarThetaCols &&
                                 !prior.poseTheta.leftCols<kLidarThetaCols>().isZero(scalar_type(0));
    return prior.needsLivePreEpochDecoupling || lidar_reacq_hit;
  }

  // One iteration's gain from the model's clustered normal equations (cluster_woodbury_solver.hpp). transport
  // carries the propagated tangent to this iteration's, as P_ already is; the keyframes' blocks, read in the
  // propagated tangent, follow it in the solve.
  void solve_clustered_gain(const dyn_share_datastruct<scalar_type> & data,
                            const cov & transport,
                            vectorized_state & K_h,
                            cov & K_x,
                            UpdateDiagnostics * diagnostics)
  {
    assert(!consider_rot_en_ || consider_rot_index_ == 3);
    update_transport_ = transport;
    const Eigen::Matrix<scalar_type, 3, 3> * keep = consider_rot_en_ ? &consider_rot_keep_ : nullptr;
    const auto & prior = data.keyframes != nullptr ? *data.keyframes : no_keyframes_;
    cov gain_prior = P_;
    if (prior.deskew && prior.deskew->has_shared)
      gain_prior.noalias() += transport * prior.deskew->process * transport.transpose();
    if (shouldDecoupleLiveInClusteredStep(prior))
      gain_prior += P_;
    if (data.pose_equations != nullptr) {
      lio_slam_core::solveCollectiveGain(gain_prior, prior, *data.pose_equations, transport, keep, pose_update_);
      take_clustered_gain(pose_update_, K_h, K_x, diagnostics);
    } else {
      lio_slam_core::solveCollectiveGain(
        gain_prior, prior, *data.extrinsic_equations, transport, keep, extrinsic_update_);
      take_clustered_gain(extrinsic_update_, K_h, K_x, diagnostics);
    }
  }

  template<int ActiveDim>
  void take_clustered_gain(const lio_slam_core::CollectiveSkfUpdate<ActiveDim, n> & update,
                           vectorized_state & K_h,
                           cov & K_x,
                           UpdateDiagnostics * diagnostics)
  {
    K_h = update.kh;
    K_x.setZero();
    // The cloud was deskewed at the propagated velocity. The virtual
    // residual at the iterate includes -Hv*(v_iter-v_propagated), which
    // cancels the +K Hv term of the iterated correction. The Joseph
    // transition still differentiates the physical rows with full Hv.
    K_x.template leftCols<ActiveDim>() = update.kActive;
    // The gain is over a statistic of unit noise: a row's norm is in units of the measurement's standard
    // deviation.
    if (diagnostics != nullptr)
      diagnostics->gain_row_norm = update.gain.rowwise().norm();
  }

  // Closes the clustered update at the correction it converged on. reset carries the last iteration's tangent
  // to the corrected state's. P_ becomes the Joseph-form posterior of the gain. The pose update keeps the step
  // as a witness over the propagated tangent: a covariance that held the same prior and the same keyframe
  // blocks takes the same step with it.
  template<int Dim>
  void close_clustered_step(const dyn_share_datastruct<scalar_type> & data,
                            const cov & reset,
                            lio_slam_core::CollectiveSkfUpdate<Dim, n> & update)
  {
    lio_slam_core::closeCollectiveWitness(reset, update);
    const cov transition = update.aTop18 * update_transport_;
    if (data.keyframes && data.keyframes->deskew) {
      auto & scan = *data.keyframes->deskew;
      if (scan.has_shared) {
        const cov extra = transition * scan.process * transition.transpose();
        update.qKTop18 += extra;
        const Eigen::Matrix<scalar_type, n, Dim> gain = reset * update.gain;
        scan.shared_feedback_cov = gain * update.sharedNoise * gain.transpose();
        scan.window_increment = extra + 2.0 * scan.shared_feedback_cov;
      } else {
        scan.shared_feedback_cov.setZero();
      }
      scan.closed = true;
    }
    const bool decouple_live = data.keyframes != nullptr && shouldDecoupleLiveInClusteredStep(*data.keyframes);
    const cov P_prior = decouple_live ? cov(scalar_type(2) * P_) : P_;
    update.decoupledLivePrior = decouple_live;
    if (decouple_live) {
      reset_live_decouple_pending_ = false;
      reset_live_decoupled_since_take_ = true;
    }
    if (data.keyframes != nullptr && lidar_theta_reacquire_ && data.keyframes->poseTheta.rows() == 6 &&
        data.keyframes->poseTheta.cols() >= kLidarThetaCols &&
        !data.keyframes->poseTheta.leftCols(kLidarThetaCols).isZero(scalar_type(0))) {
      lidar_theta_scale_ = std::sqrt(scalar_type(2));
      lidar_theta_reacquire_ = false;
    }
    P_ = lio_slam_core::collectivePosterior(P_prior, reset, update);
    update.aTop18 = transition;
    composeUpdateTransition(transition);
    if (data.keyframes && update.anchor.cols > 0 && data.keyframes->anchorXi.rows() >= update.anchor.cols) {
      xi_cross_.noalias() -=
        update.wTop18.leftCols(update.anchor.cols) * data.keyframes->anchorXi.topRows(update.anchor.cols);
    }
    if (data.keyframes && data.keyframes->deskew && data.keyframes->deskew->has_shared) {
      const Eigen::Matrix<scalar_type, n, Dim> gain = reset * update.gain;
      const cov introduced = 2 * gain * update.sharedNoise * gain.transpose();
      const cov tail = 2 * gain * update.tailNoise * gain.transpose();
      wheel_sources_.wheel_imu_source_.add(introduced);
      wheel_sources_.lidar_imu_source_.addNewer(tail);
      wheel_sources_.addFeedback(tail);
      wheel_sources_.driven = true;
    }
    if (data.keyframes && data.keyframes->thetaCov.cols() == kConsiderThetaCols) {
      // J+ = reset (J_iter - K Delta). Delta includes the hit anchors' signed
      // responses as well as the direct extrinsic, time-offset, and wheel columns.
      CalibrationHistory carried_cal;
      carried_cal.noalias() = update_transport_ * data.keyframes->liveTheta;
      carried_cal.noalias() -= update.gain * update.deltaTheta;
      calibration_history_.noalias() = reset * carried_cal;
      calibration_active_ = !calibration_history_.isZero(scalar_type(0));
      calibration_known_ = true;
      calibration_started_ = true;
      noteActiveCalibrationGroupsUsed();
    }
  }
  void close_clustered_update(const dyn_share_datastruct<scalar_type> & data, const cov & reset)
  {
    if (data.pose_equations != nullptr) {
      close_clustered_step(data, reset, pose_update_);
    } else {
      close_clustered_step(data, reset, extrinsic_update_);
    }
    // The witness holds one optional pre-LiDAR composed step, at most one clustered pose update, and one optional
    // post-LiDAR composed step; a second clustered update or an extrinsic update breaks the witness.
    steps_exact_ = steps_exact_ && !lidar_closed_ && data.pose_equations != nullptr;
    lidar_closed_ = true;
    startPostLinearSteps();
  }

  void startPreLinearSteps()
  {
    pre_transition_.setIdentity();
    pre_noise_.setZero();
    pre_theta_.setZero();
    pre_xi_.setZero();
    pre_xi_decay_ = scalar_type(1);
    pre_stepped_ = false;
    pre_decoupled_live_ = false;
  }

  void startPostLinearSteps()
  {
    step_transition_.setIdentity();
    step_noise_.setZero();
    step_theta_.setZero();
    step_xi_.setZero();
    step_xi_decay_ = scalar_type(1);
    steps_pending_ = false;
    post_decoupled_live_ = false;
  }

  void noteActiveCalibrationGroupsUsed() noexcept
  {
    if (!calibration_history_.template rightCols<kWheelRigidThetaCols>().isZero(scalar_type(0)))
      wheel_theta_used_ = true;
    if (!theta_cov_.template topLeftCorner<kLidarThetaCols, kLidarThetaCols>().isZero(scalar_type(0)) &&
        !calibration_history_.template leftCols<kLidarThetaCols>().isZero(scalar_type(0)))
      lidar_theta_used_ = true;
  }

  // The update transition (takeUpdateTransition()) takes every update's error transition; anything else that moves
  // the covariance breaks it, and so does a prediction between two updates.
  ESEKFOM_NOINLINE void composeUpdateTransition(const cov & transition)
  {
    wheel_sources_.carry(transition);
    if (calibration_active_)
      calibration_history_ = (transition * calibration_history_).eval();
    if (!xi_cross_.isZero(scalar_type(0)))
      xi_cross_ = (transition * xi_cross_).eval();
    update_transition_ = (transition * update_transition_).eval();
    update_pending_ = true;
  }
  ESEKFOM_NOINLINE void breakUpdateTransition(bool preserve_calibration = false,
                                              bool velocity_only_overwrite = false,
                                              bool zero_velocity_constant = false)
  {
    noteActiveCalibrationGroupsUsed();
    if (!preserve_calibration) {
      if (calibration_active_) {
        Eigen::Matrix<scalar_type, n, kConsiderThetaCols> jt;
        jt.noalias() = calibration_history_ * theta_cov_;
        P_.noalias() += jt * calibration_history_.transpose();
        symmetrizeInPlace(P_);
        calibration_history_.setZero();
        calibration_active_ = false;
      }
      reset_live_decouple_pending_ = true;
      reset_live_decoupled_since_take_ = false;
      if (wheel_theta_used_) {
        wheel_theta_reacquire_ = true;
        wheel_theta_scale_ = std::sqrt(scalar_type(2));
      }
      if (lidar_theta_used_) {
        lidar_theta_reacquire_ = true;
        lidar_theta_scale_ = std::sqrt(scalar_type(2));
      }
      if (!xi_cross_.isZero(scalar_type(0))) {
        xi_reacquire_ = true;
        xi_break_stamp_sec_ = xi_stamp_sec_;
        xi_has_break_stamp_ = xi_has_stamp_;
      }
    }
    xi_cross_.setZero();
    xi_has_stamp_ = false;
    if (velocity_only_overwrite)
      wheel_sources_.restartVelocityOnly(P_, x_.vel.IDX, zero_velocity_constant);
    else
      wheel_sources_.restart(P_);
    update_pending_ = true;
    update_carried_ = false;
  }
  void interruptUpdateTransition()
  {
    if (update_pending_)
      update_carried_ = false;
  }

  ESEKFOM_NOINLINE void exact_step_covariance(const cov & transition, const cov & step_noise, double dt_sec = 0.0)
  {
    wheel_sources_.predict(transition, step_noise);
    if (calibration_active_)
      calibration_history_ = (transition * calibration_history_).eval();
    if (!xi_cross_.isZero(scalar_type(0))) {
      const scalar_type decay = static_cast<scalar_type>(gaitBiasDecay(dt_sec));
      xi_cross_ = (decay * (transition * xi_cross_)).eval();
    }
    if (xi_has_stamp_ && std::isfinite(dt_sec) && dt_sec > 0.0)
      xi_stamp_sec_ += dt_sec;
    F_x1 = transition;
    predict_noise_ = step_noise;
    cov carried = sandwich(transition, P_);
    symmetrizeInPlace(carried);
    carried += step_noise;
    P_ = carried;
    interruptUpdateTransition();
  }

  // Applies the correction dx to the state and returns tangent_transport() for it, taking each direction's Mx
  // before the correction instead of from a copy of the state.
  cov apply_correction(const vectorized_state & dx)
  {
    constexpr int kMaxDirections = n / 2 + 1;
    std::array<Eigen::Matrix<scalar_type, 3, 2>, kMaxDirections> before;
    int direction = 0;
    for (const auto & entry : x_.S2_state) {
      const MTK::vect<2, scalar_type> direction_delta = dx.template segment<2>(entry.first);
      x_.S2_Mx(before[direction++], direction_delta, entry.first);
    }
    x_.boxplus(dx);
    cov transport = cov::Identity();
    for (const auto & entry : x_.SO3_state) {
      const MTK::vect<3, scalar_type> rotation_delta = dx.template segment<3>(entry.first);
      transport.template block<3, 3>(entry.first, entry.first) = MTK::A_matrix(rotation_delta).transpose();
    }
    direction = 0;
    for (const auto & entry : x_.S2_state) {
      Eigen::Matrix<scalar_type, 2, 3> Nx;
      x_.S2_Nx_yy(Nx, entry.first);
      transport.template block<2, 2>(entry.first, entry.first) = Nx * before[direction++];
    }
    return transport;
  }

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

  static double gaitBiasDecay(double dt_sec) noexcept
  {
    if (!std::isfinite(dt_sec) || dt_sec <= 0.0)
      return 1.0;
    if (dt_sec >= kGaitBiasCutoffSec)
      return 0.0;
    return std::exp(-dt_sec / kGaitBiasHorizonSec);
  }

  void setLidarThetaCovariance(const LidarThetaCovariance & lidar_cov)
  {
    theta_cov_.setZero();
    theta_cov_.template bottomRightCorner<kWheelRigidThetaCols, kWheelRigidThetaCols>().setIdentity();
    if (lidar_cov.allFinite()) {
      theta_cov_.template topLeftCorner<kLidarThetaCols, kLidarThetaCols>() =
        scalar_type(0.5) * (lidar_cov + lidar_cov.transpose());
    }
  }
  const ThetaCovariance & thetaCovariance() const { return theta_cov_; }
  scalar_type wheelThetaScale() const { return wheel_theta_scale_; }
  scalar_type effectiveLidarThetaScale() const noexcept
  {
    return lidar_theta_reacquire_ ? std::sqrt(scalar_type(2)) : lidar_theta_scale_;
  }
  scalar_type effectiveWheelThetaScale() const noexcept
  {
    return wheel_theta_reacquire_ ? std::sqrt(scalar_type(2)) : wheel_theta_scale_;
  }
  scalar_type effectiveXiScale() const noexcept { return xi_reacquire_ ? std::sqrt(scalar_type(2)) : xi_scale_; }
  bool isLidarReacquireDecouplePending() const noexcept
  {
    return lidar_theta_reacquire_ && reset_live_decouple_pending_;
  }
  bool isLidarThetaReacquirePending() const noexcept { return lidar_theta_reacquire_; }
  bool isResetLiveDecouplePending() const noexcept { return reset_live_decouple_pending_; }
  bool isPreLidarDecoupledLive() const noexcept { return pre_decoupled_live_; }

  ESEKFOM_NOINLINE void resetCalibration()
  {
    wheel_sources_.clear();
    calibration_history_.setZero();
    xi_cross_.setZero();
    xi_stamp_sec_ = 0.0;
    xi_has_stamp_ = false;
    calibration_active_ = false;
    calibration_known_ = true;
    calibration_started_ = false;
    wheel_theta_used_ = false;
    wheel_theta_reacquire_ = false;
    wheel_theta_scale_ = scalar_type(1);
    lidar_theta_used_ = false;
    lidar_theta_reacquire_ = false;
    lidar_theta_scale_ = scalar_type(1);
    xi_reacquire_ = false;
    xi_break_stamp_sec_ = 0.0;
    xi_has_break_stamp_ = false;
    xi_scale_ = scalar_type(1);
    reset_live_decouple_pending_ = false;
    reset_live_decoupled_since_take_ = false;
  }

  /// Total marginal error covariance P_stoch + J_23 Sigma_13 J_23^T; zero heap allocation.
  ESEKFOM_NOINLINE cov totalCovariance() const
  {
    if (!calibration_active_)
      return P_;
    cov total = P_;
    Eigen::Matrix<scalar_type, n, kConsiderThetaCols> jt;
    jt.noalias() = calibration_history_ * theta_cov_;
    total.noalias() += jt * calibration_history_.transpose();
    symmetrizeInPlace(total);
    return total;
  }

  // Two overlapping IMU intervals. A new interval starts only when no wheel
  // sample still eligible for this update predates its predecessor.
  const cov & wheelImuPrior(double earliest, double now)
  {
    return wheel_sources_.wheel_imu_source_.select(earliest, now);
  }
  const cov & currentWheelImuPrior() const { return wheel_sources_.wheel_imu_source_.currentOlder(); }
  cov currentGaitBiasPrior() const { return xi_cross_ * xi_cross_.transpose(); }
  const XiCross & gaitBiasCross() const { return xi_cross_; }

  void projectCovarianceLinear(const cov & L)
  {
    P_ = sandwich(L, P_);
    symmetrizeInPlace(P_);
    if (calibration_active_) {
      calibration_history_ = (L * calibration_history_).eval();
      calibration_active_ = !calibration_history_.isZero(scalar_type(0));
    }
    if (!xi_cross_.isZero(scalar_type(0)))
      xi_cross_ = (L * xi_cross_).eval();
    wheel_sources_.carry(L);
    steps_exact_ = false;
    update_pending_ = true;
    update_carried_ = false;
  }

  void seedImuSourcesAtMapSeed(const cov & seed_tail, double seed_beg_sec, double latest_raw_sec)
  {
    wheel_sources_.lidar_imu_source_.setWindowProcess(seed_tail, seed_tail);
    wheel_sources_.wheel_imu_source_.select(seed_beg_sec, latest_raw_sec);
    wheel_sources_.driven = true;
  }

  // The previous scan may have used the very first raw sample of this scan.
  // Its carried response and the correlated head of this scan get a joint
  // Cauchy bound. The remaining intervals contribute their process budget once.
  cov beginLidarImuSources(
    const cov & process, const cov & head, const cov & next_tail, bool fresh_tail, bool credible_decomposition)
  {
    cov total = process;
    if (credible_decomposition) {
      cov overlap = wheel_sources_.lidar_imu_source_.newerTotal();
      WheelSources::addCorrelated(overlap, head);
      total += overlap - head;
      // Both the marginal and this source bound dominate the projection. Either
      // may be tighter after a covariance reset or a long hold of the same raw input.
      if (WheelSources::metricTrace(P_) < WheelSources::metricTrace(total))
        total = P_;
    } else
      total = P_;
    wheel_sources_.lidar_imu_source_.setWindowProcess(total, fresh_tail && credible_decomposition ? next_tail : total);
    return total;
  }
  void noteMeasurementImuStamp(std::int64_t newest) { wheel_sources_.measurement_stamp = newest; }
  // The correction response is in the preceding tangent. Qd is in the
  // propagated tangent. A split interval may read the same sample repeatedly.
  ESEKFOM_NOINLINE cov consumeSampleFeedbackCrossBudget(std::int64_t earliest_raw_sample_ns,
                                                        const cov & qd_step,
                                                        const cov & transition = cov::Identity())
  {
    const cov fb = wheel_sources_.feedbackTotal();
    if (earliest_raw_sample_ns > wheel_sources_.feedback_stamp || fb.isZero(scalar_type(0))) {
      wheel_sources_.clearFeedback();
      return cov::Zero();
    }
    const cov carried = sandwich(transition, fb);
    return WheelSources::crossBudget(carried, qd_step);
  }
  const CalibrationHistory * calibrationHistory() const { return calibration_known_ ? &calibration_history_ : nullptr; }

  /// Linear state transform e+ = F e- + e_ext + E_v c_shared + [S_6, S_xi] w_9 + B_theta_extra theta + e_ref.
  /// Pure congruence PSD Q_post with zero pseudoinverse; supports arbitrary singular F.
  ESEKFOM_NOINLINE void apply_linear_state_transform(const cov & F,
                                                     const cov & Q_ext,
                                                     const PersistentStructure9 * S_add = nullptr,
                                                     const Eigen::Matrix<scalar_type, 3, 3> * shared_vel_cov = nullptr,
                                                     const cov * G_imu = nullptr,
                                                     double now_sec = 0.0,
                                                     const CalibrationHistory * B_theta_extra = nullptr,
                                                     const cov * Q_ref_correlated = nullptr)
  {
    const bool has_shared = shared_vel_cov != nullptr && !shared_vel_cov->isZero(scalar_type(0));
    const bool has_s_add = S_add != nullptr && !S_add->isZero(scalar_type(0));
    const bool has_b_extra = B_theta_extra != nullptr && !B_theta_extra->isZero(scalar_type(0));
    const bool has_q_ref = Q_ref_correlated != nullptr && !Q_ref_correlated->isZero(scalar_type(0));
    if (!has_s_add && !has_shared && !has_b_extra && !has_q_ref) {
      applyLinearStep(F, Q_ext, nullptr);
      return;
    }
    const cov dependent_imu = (has_shared && G_imu != nullptr) ? *G_imu : cov::Zero();
    const bool has_rigid = has_s_add && !S_add->template leftCols<kWheelRigidThetaCols>().isZero(scalar_type(0));
    const bool has_xi = has_s_add && !S_add->template rightCols<3>().isZero(scalar_type(0));
    const double effective_now = resolveSourceTimeSec(now_sec);

    scalar_type xi_decay = scalar_type(1);
    bool active_xi_reacq = false;
    scalar_type active_xi_scale = xi_scale_;
    if (has_xi) {
      if (xi_has_stamp_ && effective_now > xi_stamp_sec_ + 1e-9)
        xi_decay = static_cast<scalar_type>(gaitBiasDecay(effective_now - xi_stamp_sec_));
      if (xi_reacquire_ && xi_has_break_stamp_ && effective_now - xi_break_stamp_sec_ >= kGaitBiasCutoffSec)
        xi_reacquire_ = false;
      if (!xi_reacquire_ && xi_decay == scalar_type(0))
        xi_scale_ = scalar_type(1);
      active_xi_reacq = xi_reacquire_;
      active_xi_scale = active_xi_reacq ? std::sqrt(scalar_type(2)) : xi_scale_;
      if (active_xi_reacq) {
        xi_scale_ = active_xi_scale;
        xi_reacquire_ = false;
      }
      xi_stamp_sec_ = xi_has_stamp_ ? std::max(xi_stamp_sec_, effective_now) : effective_now;
      xi_has_stamp_ = true;
    }
    const bool rigid_reacq = has_rigid && wheel_theta_reacquire_;
    if (has_rigid) {
      if (rigid_reacq) {
        wheel_theta_scale_ = std::sqrt(scalar_type(2));
        wheel_theta_reacquire_ = false;
      }
      wheel_theta_used_ = true;
    }
    const bool decouple_live = (rigid_reacq || active_xi_reacq) && reset_live_decouple_pending_;
    if (decouple_live) {
      reset_live_decouple_pending_ = false;
      reset_live_decoupled_since_take_ = true;
    }

    cov Q_post = Q_ext;
    if (!decouple_live && !dependent_imu.isZero(scalar_type(0))) {
      sandwichAdd(F, dependent_imu, Q_post);
    }
    if (has_q_ref) {
      const cov base_P = decouple_live ? cov(scalar_type(2) * P_) : P_;
      Q_post += *Q_ref_correlated;
      Q_post += WheelSources::crossBudget(sandwich(F, base_P), *Q_ref_correlated);
    }
    cov shared_addition;
    shared_addition.setZero();
    if (has_shared) {
      const int vel = x_.vel.IDX;
      const Eigen::Matrix<scalar_type, 3, 3> sym_shared =
        scalar_type(0.5) * (*shared_vel_cov + shared_vel_cov->transpose());
      shared_addition.template block<3, 3>(vel, vel) = scalar_type(2) * sym_shared;
      Q_post += shared_addition;
    }
    symmetrizeInPlace(Q_post);

    XiCross B_xi;
    const XiCross * B_xi_ptr = nullptr;
    if (has_xi) {
      B_xi = active_xi_scale * S_add->template rightCols<3>();
      B_xi_ptr = &B_xi;
    }
    if (has_rigid || has_b_extra) {
      CalibrationHistory B_theta;
      B_theta.setZero();
      if (has_rigid) {
        B_theta.template rightCols<kWheelRigidThetaCols>() =
          wheel_theta_scale_ * S_add->template leftCols<kWheelRigidThetaCols>();
      }
      if (has_b_extra) {
        B_theta += *B_theta_extra;
      }
      applyLinearStep(F, Q_post, &B_theta, B_xi_ptr, xi_decay, decouple_live);
    } else {
      applyLinearStep(F, Q_post, nullptr, B_xi_ptr, xi_decay, decouple_live);
    }

    if (has_shared) {
      wheel_sources_.wheel_imu_source_.add(shared_addition);
      wheel_sources_.lidar_imu_source_.addNewer(shared_addition);
      wheel_sources_.addFeedback(shared_addition);
      wheel_sources_.driven = true;
    }
  }

  // An unavailable calibration can be discovered on a later correspondence search.
  // Discard the tentative iterate and restore the pre-scan covariance and record.
  void updateLidarScan(double variance,
                       double & solve_time,
                       UpdateDiagnostics * diagnostics,
                       lio_slam_core::LidarDeskewUpdate & scan,
                       const state & propagated)
  {
    const cov prior = P_;
    const CalibrationHistory prior_cal = calibration_history_;
    const XiCross prior_xi = xi_cross_;
    const double prior_xi_stamp = xi_stamp_sec_;
    const bool prior_xi_has_stamp = xi_has_stamp_;
    const bool exact = steps_exact_, lidar_was_closed = lidar_closed_;
    const bool pre_stepped = pre_stepped_, post_pending = steps_pending_;
    const cov pre_trans = pre_transition_, pre_q = pre_noise_;
    const CalibrationHistory pre_th = pre_theta_;
    const XiCross pre_x = pre_xi_;
    const scalar_type pre_xd = pre_xi_decay_;
    const cov post_trans = step_transition_, post_q = step_noise_;
    const CalibrationHistory post_th = step_theta_;
    const XiCross post_x = step_xi_;
    const scalar_type post_xd = step_xi_decay_;
    const cov upd_trans = update_transition_;
    const bool pending = update_pending_, carried = update_carried_;
    const bool cal_active = calibration_active_, known = calibration_known_, started = calibration_started_;
    const bool wheel_used = wheel_theta_used_, wheel_reacq = wheel_theta_reacquire_;
    const scalar_type wheel_scale = wheel_theta_scale_;
    const bool lidar_used = lidar_theta_used_, lidar_reacq = lidar_theta_reacquire_;
    const scalar_type lidar_scale = lidar_theta_scale_;
    const bool xi_reacq = xi_reacquire_, xi_has_brk = xi_has_break_stamp_;
    const double xi_brk_stamp = xi_break_stamp_sec_;
    const scalar_type xi_sc = xi_scale_;
    const bool decouple_pend = reset_live_decouple_pending_, decoupled_since = reset_live_decoupled_since_take_;
    const bool pre_decoupled = pre_decoupled_live_, post_decoupled = post_decoupled_live_;
    const WheelSources sources = wheel_sources_;
    update_iterated_dyn_share_modified(variance, solve_time, diagnostics);
    if (scan.calibration_unavailable && !scan.closed) {
      x_ = propagated;
      P_ = prior;
      calibration_history_ = prior_cal;
      xi_cross_ = prior_xi;
      xi_stamp_sec_ = prior_xi_stamp;
      xi_has_stamp_ = prior_xi_has_stamp;
      steps_exact_ = exact;
      lidar_closed_ = lidar_was_closed;
      pre_stepped_ = pre_stepped;
      steps_pending_ = post_pending;
      pre_transition_ = pre_trans;
      pre_noise_ = pre_q;
      pre_theta_ = pre_th;
      pre_xi_ = pre_x;
      pre_xi_decay_ = pre_xd;
      step_transition_ = post_trans;
      step_noise_ = post_q;
      step_theta_ = post_th;
      step_xi_ = post_x;
      step_xi_decay_ = post_xd;
      update_transition_ = upd_trans;
      update_pending_ = pending;
      update_carried_ = carried;
      calibration_active_ = cal_active;
      calibration_known_ = known;
      calibration_started_ = started;
      wheel_theta_used_ = wheel_used;
      wheel_theta_reacquire_ = wheel_reacq;
      wheel_theta_scale_ = wheel_scale;
      lidar_theta_used_ = lidar_used;
      lidar_theta_reacquire_ = lidar_reacq;
      lidar_theta_scale_ = lidar_scale;
      xi_reacquire_ = xi_reacq;
      xi_has_break_stamp_ = xi_has_brk;
      xi_break_stamp_sec_ = xi_brk_stamp;
      xi_scale_ = xi_sc;
      reset_live_decouple_pending_ = decouple_pend;
      reset_live_decoupled_since_take_ = decoupled_since;
      pre_decoupled_live_ = pre_decoupled;
      post_decoupled_live_ = post_decoupled;
      wheel_sources_ = sources;
      if (diagnostics)
        *diagnostics = UpdateDiagnostics{};
    }
  }

private:
  ESEKFOM_NOINLINE static cov sandwich(const cov & a, const cov & m)
  {
    cov ab;
    ab.noalias() = a * m;
    cov out;
    out.noalias() = ab * a.transpose();
    return out;
  }

  ESEKFOM_NOINLINE static void sandwichAdd(const cov & a, const cov & m, cov & dst)
  {
    cov ab;
    ab.noalias() = a * m;
    dst.noalias() += ab * a.transpose();
  }

  static void symmetrizeInPlace(cov & m)
  {
    for (int j = 0; j < n; ++j) {
      m(j, j) = scalar_type(0.5) * (m(j, j) + m(j, j));
      for (int i = j + 1; i < n; ++i) {
        const scalar_type avg = scalar_type(0.5) * (m(i, j) + m(j, i));
        m(i, j) = avg;
        m(j, i) = avg;
      }
    }
  }

  static ThetaCovariance defaultThetaCovariance()
  {
    ThetaCovariance cov13;
    cov13.setZero();
    cov13.template bottomRightCorner<kWheelRigidThetaCols, kWheelRigidThetaCols>().setIdentity();
    return cov13;
  }

  double resolveSourceTimeSec(double now_sec) const
  {
    if (std::isfinite(now_sec) && (now_sec != 0.0 || wheel_sources_.measurement_stamp <= 0))
      return now_sec;
    return wheel_sources_.measurement_stamp > 0 ? 1e-9 * static_cast<double>(wheel_sources_.measurement_stamp) : 0.0;
  }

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
    void clear()
    {
      older_pred.setZero();
      newer_pred.setZero();
      older_u.setZero();
      newer_u.setZero();
      older_s = scalar_type(0);
      newer_s = scalar_type(0);
      older_cached.setZero();
      boundary = -std::numeric_limits<double>::infinity();
      now = boundary;
      reset_without_stamp = false;
      active = false;
    }
    static cov materialize(const cov & pred, const cov & u, scalar_type s)
    {
      if (s <= scalar_type(0))
        return pred;
      const cov meas = s * u;
      return WheelSources::combineCorrelated(pred, meas);
    }
    const cov & currentOlder() const
    {
      older_cached = materialize(older_pred, older_u, older_s);
      return older_cached;
    }
    cov newerTotal() const { return materialize(newer_pred, newer_u, newer_s); }
    const cov & select(double earliest, double latest)
    {
      if (reset_without_stamp) {
        boundary = latest;
        reset_without_stamp = false;
      } else if (boundary < earliest) {
        older_pred = newer_pred;
        older_u = newer_u;
        older_s = newer_s;
        newer_pred.setZero();
        newer_u.setZero();
        newer_s = scalar_type(0);
        boundary = latest;
      }
      now = latest;
      return currentOlder();
    }
    cov peekStamped(double earliest) const
    {
      if (!active)
        return cov::Zero();
      if (reset_without_stamp)
        return materialize(older_pred, older_u, older_s);
      if (now < earliest)
        return cov::Zero();
      if (boundary < earliest)
        return materialize(newer_pred, newer_u, newer_s);
      return materialize(older_pred, older_u, older_s);
    }
    const cov & selectStamped(double earliest, double latest)
    {
      if (reset_without_stamp) {
        boundary = latest;
        reset_without_stamp = false;
      } else if (now < earliest) {
        older_pred.setZero();
        newer_pred.setZero();
        older_u.setZero();
        newer_u.setZero();
        older_s = scalar_type(0);
        newer_s = scalar_type(0);
        boundary = latest;
        active = false;
      } else if (boundary < earliest) {
        older_pred = newer_pred;
        older_u = newer_u;
        older_s = newer_s;
        newer_pred.setZero();
        newer_u.setZero();
        newer_s = scalar_type(0);
        boundary = latest;
      }
      now = latest;
      return currentOlder();
    }
    void carry(const cov & a)
    {
      if (!active)
        return;
      older_pred = sandwich(a, older_pred);
      newer_pred = sandwich(a, newer_pred);
      if (older_s > scalar_type(0))
        older_u = sandwich(a, older_u);
      if (newer_s > scalar_type(0))
        newer_u = sandwich(a, newer_u);
    }
    void predict(const cov & q)
    {
      older_pred += q;
      newer_pred += q;
      active = true;
    }
    void add(const cov & addition)
    {
      const scalar_type w = WheelSources::metricNorm(addition);
      if (w <= scalar_type(0))
        return;
      const cov scaled = addition / w;
      older_u += scaled;
      older_s += w;
      newer_u += scaled;
      newer_s += w;
      active = true;
    }
    void addNewer(const cov & addition)
    {
      const scalar_type w = WheelSources::metricNorm(addition);
      if (w <= scalar_type(0))
        return;
      newer_u += addition / w;
      newer_s += w;
      active = true;
    }
    void setWindowProcess(const cov & older_p, const cov & newer_p)
    {
      older_pred = older_p;
      older_u.setZero();
      older_s = scalar_type(0);
      newer_pred = newer_p;
      newer_u.setZero();
      newer_s = scalar_type(0);
      reset_without_stamp = false;
      active = true;
    }
    void restart(const cov & p)
    {
      older_pred = p;
      older_u.setZero();
      older_s = scalar_type(0);
      newer_pred.setZero();
      newer_u.setZero();
      newer_s = scalar_type(0);
      reset_without_stamp = true;
      active = true;
    }
    void restartVelocityOnly(const cov & p, int vel_idx, bool zero_velocity_constant)
    {
      if (!active)
        return;
      auto clear_vel = [vel_idx](cov & m) {
        if (vel_idx >= 0 && vel_idx + 3 <= n) {
          m.template middleRows<3>(vel_idx).setZero();
          m.template middleCols<3>(vel_idx).setZero();
        }
      };
      clear_vel(older_pred);
      clear_vel(older_u);
      clear_vel(newer_pred);
      clear_vel(newer_u);
      if (older_u.isZero(scalar_type(0)))
        older_s = scalar_type(0);
      if (newer_u.isZero(scalar_type(0)))
        newer_s = scalar_type(0);
      if (!zero_velocity_constant && vel_idx >= 0 && vel_idx + 3 <= n) {
        cov vel_cov = cov::Zero();
        vel_cov.template block<3, 3>(vel_idx, vel_idx) = p.template block<3, 3>(vel_idx, vel_idx);
        add(vel_cov);
      }
    }
  };
  struct WheelSources
  {
    RollingImuSource lidar_imu_source_, wheel_imu_source_;
    cov feedback_u;
    scalar_type feedback_s = scalar_type(0);
    std::int64_t measurement_stamp = std::numeric_limits<std::int64_t>::min(), feedback_stamp = measurement_stamp;
    bool driven = false;
    static constexpr scalar_type metricWeight(int idx) noexcept
    {
      if constexpr (n == 23) {
        return ((idx >= 3 && idx < 9) || (idx >= 15 && idx < 18) || idx >= 21) ? scalar_type(100) : scalar_type(1);
      }
      return scalar_type(1);
    }
    static scalar_type metricTrace(const cov & m) noexcept
    {
      scalar_type sum = scalar_type(0);
      for (int i = 0; i < n; ++i) {
        if (m(i, i) > scalar_type(0))
          sum += metricWeight(i) * m(i, i);
      }
      return sum;
    }
    static scalar_type metricNorm(const cov & m) noexcept { return std::sqrt(metricTrace(m)); }
    void clearFeedback() noexcept
    {
      feedback_u.setZero();
      feedback_s = scalar_type(0);
    }
    cov feedbackTotal() const { return feedback_s > scalar_type(0) ? cov(feedback_s * feedback_u) : cov::Zero(); }
    ESEKFOM_NOINLINE void clear()
    {
      lidar_imu_source_.clear();
      wheel_imu_source_.clear();
      clearFeedback();
      measurement_stamp = std::numeric_limits<std::int64_t>::min();
      feedback_stamp = measurement_stamp;
      driven = false;
    }
    void carry(const cov & a)
    {
      if (driven) {
        if (feedback_s > scalar_type(0))
          feedback_u = sandwich(a, feedback_u);
        lidar_imu_source_.carry(a);
        wheel_imu_source_.carry(a);
      }
    }
    void predict(const cov & a, const cov & q)
    {
      carry(a);
      driven = true;
      wheel_imu_source_.predict(q);
      // LiDAR receives timestamp-selected process substeps once at scan end.
    }
    void restart(const cov & p)
    {
      if (driven) {
        lidar_imu_source_.restart(p);
        wheel_imu_source_.restart(p);
        clearFeedback();
        const scalar_type w = metricNorm(p);
        if (w > scalar_type(0)) {
          feedback_u = p / w;
          feedback_s = w;
        }
        feedback_stamp = measurement_stamp;
      }
    }
    void restartVelocityOnly(const cov & p, int vel_idx, bool zero_velocity_constant)
    {
      if (!driven)
        return;
      lidar_imu_source_.restartVelocityOnly(p, vel_idx, zero_velocity_constant);
      wheel_imu_source_.restartVelocityOnly(p, vel_idx, zero_velocity_constant);
      if (vel_idx >= 0 && vel_idx + 3 <= n) {
        feedback_u.template middleRows<3>(vel_idx).setZero();
        feedback_u.template middleCols<3>(vel_idx).setZero();
        if (feedback_u.isZero(scalar_type(0)))
          feedback_s = scalar_type(0);
        if (!zero_velocity_constant) {
          cov vel_cov = cov::Zero();
          vel_cov.template block<3, 3>(vel_idx, vel_idx) = p.template block<3, 3>(vel_idx, vel_idx);
          addFeedback(vel_cov);
        }
      }
    }
    ESEKFOM_NOINLINE static cov crossBudget(const cov & g, const cov & introduced)
    {
      const scalar_type a = metricNorm(g);
      const scalar_type b = metricNorm(introduced);
      if (a == 0 || b == 0)
        return cov::Zero();
      return (b / a) * g + (a / b) * introduced;
    }
    void addFeedback(const cov & addition)
    {
      const scalar_type w = metricNorm(addition);
      if (w > scalar_type(0)) {
        feedback_u += addition / w;
        feedback_s += w;
      }
      feedback_stamp = std::max(feedback_stamp, measurement_stamp);
    }
    // Cauchy-Schwarz in every projected direction with a common positive scalar
    // weight chosen under the dimensionless physical state metric W_unit.
    ESEKFOM_NOINLINE static void addCorrelated(cov & g, const cov & introduced)
    {
      const scalar_type a = metricNorm(g);
      const scalar_type b = metricNorm(introduced);
      if (b == 0)
        return;
      if (a == 0)
        g = introduced;
      else
        g = (scalar_type(1) + b / a) * g + (scalar_type(1) + a / b) * introduced;
    }
    static cov combineCorrelated(const cov & g, const cov & introduced)
    {
      cov out = g;
      addCorrelated(out, introduced);
      return out;
    }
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

public:
  // Non-iterated EKF update with full-width H matrix (for velocity/external observations).
  // H: (m x n) Jacobian over full state, r: (m x 1) residual, R_diag: (m x 1) diagonal noise variances.
  template<typename DerivedH, typename DerivedR, typename DerivedDiag>
  void update_simple(const Eigen::MatrixBase<DerivedH> & H,
                     const Eigen::MatrixBase<DerivedR> & r,
                     const Eigen::MatrixBase<DerivedDiag> & R_diag,
                     UpdateDiagnostics * diagnostics = nullptr)
  {
    update_simple_consider(H, r, R_diag, vectorized_state::Ones(), diagnostics);
  }

  // update_simple() as a consider (Schmidt-Kalman) update. gain_rows scales each state's row of the gain: 1 for
  // a state the measurement corrects, 0 for one whose uncertainty it only takes into account. The innovation
  // covariance is the full H P H^T + R either way, and the covariance takes the Joseph step of the gain that was
  // applied, so a considered state keeps its estimate and its variance while its correlations follow the others.
  template<typename DerivedH, typename DerivedR, typename DerivedDiag>
  void update_simple_consider(const Eigen::MatrixBase<DerivedH> & H,
                              const Eigen::MatrixBase<DerivedR> & r,
                              const Eigen::MatrixBase<DerivedDiag> & R_diag,
                              const vectorized_state & gain_rows,
                              UpdateDiagnostics * diagnostics = nullptr)
  {
    const int m = static_cast<int>(H.rows());
    if (diagnostics != nullptr) {
      *diagnostics = UpdateDiagnostics();
      diagnostics->valid = true;
      diagnostics->converged = true;
      diagnostics->iterations = 1;
      diagnostics->measurement_dim = m;
      diagnostics->residual_norm = r.norm();
      diagnostics->weighted_residual_squared = (r.derived().array().square() / R_diag.derived().array()).sum();
      diagnostics->covariance_diag_before = P_.diagonal();
    }
    const cov prior_total = totalCovariance();
    vectorized_state dx;
    cov reset;
    cov step_transition;
    cov step_q;
    if (m <= n) {
      using StackRows = Eigen::Matrix<scalar_type, Eigen::Dynamic, n, 0, n, n>;
      using StackSquare = Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, n, n>;
      using StackGain = Eigen::Matrix<scalar_type, n, Eigen::Dynamic, 0, n, n>;
      StackRows hp(m, n);
      hp.noalias() = H * prior_total;
      StackSquare S(m, m);
      S.noalias() = hp * H.transpose();
      for (int i = 0; i < m; i++)
        S(i, i) += R_diag(i);
      const StackSquare S_inv = S.inverse();
      StackGain K_raw(n, m);
      K_raw.noalias() = hp.transpose() * S_inv;
      StackGain K(n, m);
      for (int col = 0; col < m; ++col)
        K.col(col) = gain_rows.cwiseProduct(K_raw.col(col));
      dx.noalias() = K * r;
      if (diagnostics != nullptr) {
        diagnostics->last_dx = dx;
        diagnostics->innovation_dx = dx;
        const cov correction_projection = K * H;
        for (int row = 0; row < n; ++row) {
          diagnostics->gain_row_norm(row) = K.row(row).norm();
          diagnostics->correction_projection_row_norm(row) = correction_projection.row(row).norm();
        }
      }
      reset = apply_correction(dx);
      StackGain reset_gain(n, m);
      reset_gain.noalias() = reset * K;
      step_transition = reset;
      step_transition.noalias() -= reset_gain * H;
      StackGain weighted_gain(n, m);
      for (int col = 0; col < m; ++col)
        weighted_gain.col(col) = reset_gain.col(col) * R_diag(col);
      step_q.noalias() = weighted_gain * reset_gain.transpose();
    } else {
      Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> S = H * prior_total * H.transpose();
      for (int i = 0; i < m; i++)
        S(i, i) += R_diag(i);
      Eigen::Matrix<scalar_type, n, Eigen::Dynamic> K =
        gain_rows.asDiagonal() * (prior_total * H.transpose() * S.inverse());
      dx = K * r;
      if (diagnostics != nullptr) {
        diagnostics->last_dx = dx;
        diagnostics->innovation_dx = dx;
        const cov correction_projection = K * H;
        for (int row = 0; row < n; ++row) {
          diagnostics->gain_row_norm(row) = K.row(row).norm();
          diagnostics->correction_projection_row_norm(row) = correction_projection.row(row).norm();
        }
      }
      reset = apply_correction(dx);
      const Eigen::Matrix<scalar_type, n, Eigen::Dynamic> reset_gain = reset * K;
      step_transition = reset - reset_gain * H;
      step_q = reset_gain * R_diag.asDiagonal() * reset_gain.transpose();
    }
    applyLinearStep(step_transition, step_q);
    if (diagnostics != nullptr) {
      diagnostics->covariance_diag_after = P_.diagonal();
    }
  }

  /// What a linear update did to the state's error: e+ = transition e - gain v, v the measurement's noise, both in
  /// the tangent at the corrected state.
  template<int MaxRows>
  struct LinearUpdateStep
  {
    cov transition = cov::Identity();
    Eigen::Matrix<scalar_type, n, MaxRows> gain = Eigen::Matrix<scalar_type, n, MaxRows>::Zero();
  };

  /// A linear update over the first `rows` rows of r = H e + v, Cov(v) = noise, taken from the prior P + dependent.
  /// A measurement whose noise is correlated, in a way the filter does not hold, with a part G of the error the
  /// covariance holds takes the split covariance intersection's update (Julier and Uhlmann): `dependent` the inflation
  /// of that part and `noise` the inflated noise; an independent measurement passes zero. The gain is
  /// K = (P + dependent) H^T S^+, S = H (P + dependent) H^T + noise, and the covariance takes one Joseph step,
  /// P+ = A (P + dependent) A^T + K noise K^T with A = I - K H, which the record keeps as the step
  /// (A, A dependent A^T + K noise K^T). S^+ is taken over its eigen-directions above the rounding of its largest one,
  /// so a direction the measurement holds no information along (a zero row, a gauge) gets no gain. Returns false, with
  /// nothing changed, for a row count outside 1..MaxRows, a non-finite input, an S that is not positive semi-definite
  /// to within that rounding, or an S with no direction left. Fixed-size: no allocation.
  template<int MaxRows>
  ESEKFOM_NOINLINE bool update_split(int rows,
                                     const Eigen::Matrix<scalar_type, MaxRows, n> & H_x,
                                     const Eigen::Matrix<scalar_type, MaxRows, 1> & residual,
                                     const Eigen::Matrix<scalar_type, MaxRows, MaxRows> & noise,
                                     const cov & dependent,
                                     LinearUpdateStep<MaxRows> & step,
                                     UpdateDiagnostics * diagnostics = nullptr,
                                     const Eigen::Matrix<scalar_type, MaxRows, 9> * persistent = nullptr,
                                     const Eigen::Matrix<scalar_type, MaxRows, MaxRows> * shared_noise = nullptr,
                                     double now_sec = 0.0)
  {
    using Square = Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, MaxRows, MaxRows>;
    using StateRows = Eigen::Matrix<scalar_type, n, Eigen::Dynamic, 0, n, MaxRows>;
    using Column = Eigen::Matrix<scalar_type, Eigen::Dynamic, 1, 0, MaxRows, 1>;
    using RigidRows =
      Eigen::Matrix<scalar_type, Eigen::Dynamic, kWheelRigidThetaCols, Eigen::RowMajor, MaxRows, kWheelRigidThetaCols>;
    using XiRows = Eigen::Matrix<scalar_type, Eigen::Dynamic, 3, Eigen::RowMajor, MaxRows, 3>;
    using ConsiderRows =
      Eigen::Matrix<scalar_type, Eigen::Dynamic, kConsiderThetaCols, Eigen::RowMajor, MaxRows, kConsiderThetaCols>;
    using ConsiderCols =
      Eigen::Matrix<scalar_type, kConsiderThetaCols, Eigen::Dynamic, Eigen::ColMajor, kConsiderThetaCols, MaxRows>;
    if (rows < 1 || rows > MaxRows || !std::isfinite(now_sec))
      return false;
    const auto Hx = H_x.topRows(rows);
    const auto r = residual.head(rows);
    const auto R_inflated = noise.topLeftCorner(rows, rows);
    if (!Hx.allFinite() || !r.allFinite() || !R_inflated.allFinite() || !dependent.allFinite())
      return false;
    if (shared_noise && !shared_noise->topLeftCorner(rows, rows).allFinite())
      return false;

    const bool has_source = persistent && !persistent->topRows(rows).isZero(scalar_type(0));
    if (has_source && !persistent->topRows(rows).allFinite())
      return false;
    RigidRows s6 = RigidRows::Zero(rows, kWheelRigidThetaCols);
    XiRows s_xi = XiRows::Zero(rows, 3);
    if (has_source) {
      s6 = persistent->topLeftCorner(rows, kWheelRigidThetaCols);
      s_xi = persistent->topRows(rows).template rightCols<3>();
    }
    const bool has_rigid = !s6.isZero(scalar_type(0));
    const bool has_xi = !s_xi.isZero(scalar_type(0));

    // If an unwitnessed state overwrite destroyed the 13D sensitivity, split the prior marginal and the
    // continuing rigid wheel / gait parameters once at their first subsequent joint use (Theorem 2.3).
    const bool reacquire = has_rigid && wheel_theta_reacquire_;
    const scalar_type active_wheel_scale = reacquire ? std::sqrt(scalar_type(2)) : wheel_theta_scale_;
    if (has_rigid)
      s6 *= active_wheel_scale;
    const double effective_now = resolveSourceTimeSec(now_sec);
    scalar_type xi_decay = scalar_type(1);
    XiCross xi_prior = xi_cross_;
    if (has_xi && xi_has_stamp_ && effective_now > xi_stamp_sec_ + 1e-9) {
      xi_decay = static_cast<scalar_type>(gaitBiasDecay(effective_now - xi_stamp_sec_));
      xi_prior *= xi_decay;
    }
    if (has_xi && xi_reacquire_ && xi_has_break_stamp_ && effective_now - xi_break_stamp_sec_ >= kGaitBiasCutoffSec) {
      xi_reacquire_ = false;
    }
    if (has_xi && !xi_reacquire_ && xi_decay == scalar_type(0)) {
      xi_scale_ = scalar_type(1);
    }
    const bool active_xi_reacq = has_xi && xi_reacquire_;
    const scalar_type active_xi_scale = active_xi_reacq ? std::sqrt(scalar_type(2)) : xi_scale_;
    if (has_xi)
      s_xi *= active_xi_scale;
    const bool decouple_live = (reacquire || active_xi_reacq) && reset_live_decouple_pending_;
    const cov inflation_imu = decouple_live ? P_ : dependent;
    const cov P_eff = P_ + inflation_imu;

    StateRows V = P_eff * Hx.transpose();
    Square S = Hx * V;
    S += R_inflated;
    if (has_xi) {
      const XiRows H_xi = Hx * xi_prior;
      V.noalias() += xi_prior * s_xi.transpose();
      S.noalias() += H_xi * s_xi.transpose();
      S.noalias() += s_xi * H_xi.transpose();
      S.noalias() += s_xi * s_xi.transpose();
    }
    if (has_rigid || calibration_active_) {
      ConsiderRows D_theta = ConsiderRows::Zero(rows, kConsiderThetaCols);
      if (calibration_active_)
        D_theta.noalias() = Hx * calibration_history_;
      if (has_rigid)
        D_theta.template rightCols<kWheelRigidThetaCols>() += s6;
      const ConsiderCols theta_spread = theta_cov_ * D_theta.transpose();
      if (calibration_active_)
        V.noalias() += calibration_history_ * theta_spread;
      S.noalias() += D_theta * theta_spread;
    }
    Square S_plus = Square::Zero(rows, rows);
    if (!solve_split_pseudoinverse<MaxRows>(S, rows, S_plus))
      return false;
    const StateRows K = V * S_plus;
    const vectorized_state dx = K * r;

    cov A = cov::Identity();
    A.noalias() -= K * Hx;
    if (diagnostics != nullptr)
      record_split_diagnostics<MaxRows>(rows, r, S_plus, dx, K, K * Hx, diagnostics);
    if (has_xi) {
      if (active_xi_reacq) {
        xi_scale_ = active_xi_scale;
        xi_reacquire_ = false;
      }
      xi_stamp_sec_ = xi_has_stamp_ ? std::max(xi_stamp_sec_, effective_now) : effective_now;
      xi_has_stamp_ = true;
    }
    if (reacquire) {
      wheel_theta_scale_ = active_wheel_scale;
      wheel_theta_reacquire_ = false;
    }
    if (decouple_live) {
      reset_live_decouple_pending_ = false;
      reset_live_decoupled_since_take_ = true;
    }
    if (has_rigid)
      wheel_theta_used_ = true;

    const cov reset = apply_correction(dx);
    step.transition = reset * A;
    step.gain.setZero();
    step.gain.leftCols(rows) = reset * K;
    const auto L = step.gain.leftCols(rows);

    cov Q_post = decouple_live ? cov::Zero() : sandwich(step.transition, dependent);
    Q_post.noalias() += L * R_inflated * L.transpose();
    symmetrizeInPlace(Q_post);

    XiCross B_xi;
    const XiCross * B_xi_ptr = nullptr;
    if (has_xi) {
      B_xi.noalias() = -L * s_xi;
      B_xi_ptr = &B_xi;
    }

    if (has_rigid) {
      CalibrationHistory B_theta;
      B_theta.setZero();
      B_theta.template rightCols<kWheelRigidThetaCols>().noalias() = -L * s6;
      applyLinearStep(step.transition, Q_post, &B_theta, B_xi_ptr, xi_decay, decouple_live);
    } else {
      applyLinearStep(step.transition, Q_post, nullptr, B_xi_ptr, xi_decay, decouple_live);
    }
    record_split_shared_feedback<MaxRows>(rows, L, R_inflated, dependent, shared_noise);
    if (diagnostics != nullptr)
      diagnostics->covariance_diag_after = P_.diagonal();
    return true;
  }

  template<int MaxRows, typename GainCols, typename NoiseBlock>
  void record_split_shared_feedback(int rows,
                                    const GainCols & L,
                                    const NoiseBlock & R_inflated,
                                    const cov & dependent,
                                    const Eigen::Matrix<scalar_type, MaxRows, MaxRows> * shared_noise)
  {
    using Square = Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, MaxRows, MaxRows>;
    if ((shared_noise && !shared_noise->topLeftCorner(rows, rows).isZero(scalar_type(0))) ||
        (!shared_noise && !dependent.isZero(scalar_type(0)))) {
      const Square shared =
        shared_noise ? Square(scalar_type(2) * shared_noise->topLeftCorner(rows, rows)) : Square(R_inflated);
      const cov addition = L * shared * L.transpose();
      wheel_sources_.wheel_imu_source_.add(addition);
      wheel_sources_.lidar_imu_source_.addNewer(addition);
      wheel_sources_.addFeedback(addition);
      wheel_sources_.driven = true;
    }
  }

  template<int MaxRows>
  static bool solve_split_pseudoinverse(
    const Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, MaxRows, MaxRows> & S_in,
    int rows,
    Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, MaxRows, MaxRows> & S_plus)
  {
    using Square = Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, MaxRows, MaxRows>;
    using Column = Eigen::Matrix<scalar_type, Eigen::Dynamic, 1, 0, MaxRows, 1>;
    const Square S = (scalar_type(0.5) * (S_in + S_in.transpose())).eval();
    const Eigen::SelfAdjointEigenSolver<Square> eigen(S);
    if (eigen.info() != Eigen::Success)
      return false;
    const auto & values = eigen.eigenvalues();
    const scalar_type largest = values.maxCoeff();
    const scalar_type rounding = 64 * std::numeric_limits<scalar_type>::epsilon();
    if (!values.allFinite() || values.minCoeff() < -rounding * values.cwiseAbs().maxCoeff())
      return false;
    Column inverse_values = Column::Zero(rows);
    int retained = 0;
    for (int k = 0; k < rows; ++k) {
      if (values(k) > rounding * largest) {
        inverse_values(k) = scalar_type(1) / values(k);
        ++retained;
      }
    }
    if (!retained)
      return false;
    S_plus = eigen.eigenvectors() * inverse_values.asDiagonal() * eigen.eigenvectors().transpose();
    return true;
  }

  template<int MaxRows>
  void record_split_diagnostics(
    int rows,
    const Eigen::Matrix<scalar_type, Eigen::Dynamic, 1, 0, MaxRows, 1> & r,
    const Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, MaxRows, MaxRows> & S_plus,
    const vectorized_state & dx,
    const Eigen::Matrix<scalar_type, n, Eigen::Dynamic, 0, n, MaxRows> & K,
    const cov & correction_projection,
    UpdateDiagnostics * diagnostics) const
  {
    *diagnostics = UpdateDiagnostics();
    diagnostics->valid = true;
    diagnostics->converged = true;
    diagnostics->iterations = 1;
    diagnostics->measurement_dim = rows;
    diagnostics->residual_norm = r.norm();
    diagnostics->weighted_residual_squared = r.dot(S_plus * r);
    diagnostics->covariance_diag_before = P_.diagonal();
    diagnostics->last_dx = dx;
    diagnostics->innovation_dx = dx;
    for (int row = 0; row < n; ++row) {
      diagnostics->gain_row_norm(row) = K.row(row).norm();
      diagnostics->correction_projection_row_norm(row) = correction_projection.row(row).norm();
    }
  }

  /// A covariance step that is linear in the error state:
  ///   e+ = A e + B_theta theta + B_xi xi + w,   xi ~ N(0, I_3), Cov(e, xi) = xi_cross_ (after xi_decay).
  /// Exact joint PSD update on (e, xi):
  ///   P+ = A P A^T + A (d M) B_xi^T + B_xi (d M)^T A^T + B_xi B_xi^T + Q_post,
  ///   M+ = A (d M) + B_xi,   J+ = A J + B_theta.
  /// Steps taken before close_clustered_update() compose into the pre-LiDAR segment; steps after compose into the
  /// post-LiDAR segment.
  ESEKFOM_NOINLINE void applyLinearStep(const cov & transition,
                                        const cov & Q_post,
                                        const CalibrationHistory * B_theta = nullptr,
                                        const XiCross * B_xi = nullptr,
                                        scalar_type xi_decay = scalar_type(1),
                                        bool decouple_live_prior = false)
  {
    const bool has_b_xi = B_xi != nullptr && !B_xi->isZero(scalar_type(0));
    if (decouple_live_prior) {
      P_ *= scalar_type(2);
      if (!lidar_closed_) {
        pre_noise_ *= scalar_type(2);
        pre_decoupled_live_ = true;
      } else {
        step_noise_ *= scalar_type(2);
        post_decoupled_live_ = true;
      }
    }
    if (xi_decay != scalar_type(1)) {
      xi_cross_ *= xi_decay;
    }
    cov next_P = sandwich(transition, P_);
    next_P += Q_post;
    XiCross carried_xi = transition * xi_cross_;
    if (has_b_xi) {
      next_P.noalias() += carried_xi * B_xi->transpose();
      next_P.noalias() += (*B_xi) * carried_xi.transpose();
      next_P.noalias() += (*B_xi) * B_xi->transpose();
    }
    symmetrizeInPlace(next_P);
    P_ = next_P;
    if (!lidar_closed_) {
      if (xi_decay != scalar_type(1)) {
        if (!pre_xi_.isZero(scalar_type(0)))
          steps_exact_ = false;
        else
          pre_xi_decay_ *= xi_decay;
      }
      cov next_pre_noise = sandwich(transition, pre_noise_);
      next_pre_noise += Q_post;
      symmetrizeInPlace(next_pre_noise);
      pre_noise_ = next_pre_noise;
      pre_transition_ = (transition * pre_transition_).eval();
      pre_theta_ = (transition * pre_theta_).eval();
      if (B_theta != nullptr)
        pre_theta_ += *B_theta;
      pre_xi_ = (transition * pre_xi_).eval();
      if (has_b_xi)
        pre_xi_ += *B_xi;
      pre_stepped_ = true;
    } else {
      if (xi_decay != scalar_type(1)) {
        if (!step_xi_.isZero(scalar_type(0)))
          steps_exact_ = false;
        else
          step_xi_decay_ *= xi_decay;
      }
      cov next_step_noise = sandwich(transition, step_noise_);
      next_step_noise += Q_post;
      symmetrizeInPlace(next_step_noise);
      step_noise_ = next_step_noise;
      step_transition_ = (transition * step_transition_).eval();
      step_theta_ = (transition * step_theta_).eval();
      if (B_theta != nullptr)
        step_theta_ += *B_theta;
      step_xi_ = (transition * step_xi_).eval();
      if (has_b_xi)
        step_xi_ += *B_xi;
      steps_pending_ = true;
    }
    composeUpdateTransition(transition);
    if (has_b_xi) {
      xi_cross_ = carried_xi + (*B_xi);
    }
    if (B_theta != nullptr && !B_theta->isZero(scalar_type(0))) {
      calibration_history_ += *B_theta;
      calibration_active_ = !calibration_history_.isZero(scalar_type(0));
      calibration_started_ = true;
      noteActiveCalibrationGroupsUsed();
    }
  }

  /// The error transition of the updates since the record was last taken or restarted, composed. Returns whether
  /// it is all that happened to the covariance in between: false when something else moved it (change_P(), an
  /// update over h_x, a mark restored after its steps were taken) or a prediction came between two updates. The
  /// next record starts either way.
  bool takeUpdateTransition(cov & transition)
  {
    transition = update_transition_;
    const bool carried = update_carried_;
    restartUpdateTransition();
    update_taken_since_mark_ = true;
    return carried;
  }
  /// Whether anything happened to the covariance since the update transition was last taken or restarted.
  bool updateTransitionPending() const { return update_pending_; }
  /// The next update transition starts from the covariance as it is now.
  void restartUpdateTransition()
  {
    update_transition_.setIdentity();
    update_pending_ = false;
    update_carried_ = true;
  }

  /// Remembers the covariance and the steps composed so far; restoreCovariance() returns to both.
  ESEKFOM_NOINLINE void markCovariance()
  {
    marked_wheel_sources_ = wheel_sources_;
    marked_calibration_history_ = calibration_history_;
    marked_xi_cross_ = xi_cross_;
    marked_xi_stamp_sec_ = xi_stamp_sec_;
    marked_xi_has_stamp_ = xi_has_stamp_;
    marked_calibration_active_ = calibration_active_;
    marked_calibration_known_ = calibration_known_;
    marked_calibration_started_ = calibration_started_;
    marked_wheel_theta_used_ = wheel_theta_used_;
    marked_wheel_theta_reacquire_ = wheel_theta_reacquire_;
    marked_wheel_theta_scale_ = wheel_theta_scale_;
    marked_lidar_theta_used_ = lidar_theta_used_;
    marked_lidar_theta_reacquire_ = lidar_theta_reacquire_;
    marked_lidar_theta_scale_ = lidar_theta_scale_;
    marked_xi_reacquire_ = xi_reacquire_;
    marked_xi_break_stamp_sec_ = xi_break_stamp_sec_;
    marked_xi_has_break_stamp_ = xi_has_break_stamp_;
    marked_xi_scale_ = xi_scale_;
    marked_reset_live_decouple_pending_ = reset_live_decouple_pending_;
    marked_reset_live_decoupled_since_take_ = reset_live_decoupled_since_take_;
    mark_pre_decoupled_live_ = pre_decoupled_live_;
    mark_post_decoupled_live_ = post_decoupled_live_;
    mark_P_ = P_;
    mark_lidar_closed_ = lidar_closed_;
    mark_pre_transition_ = pre_transition_;
    mark_pre_noise_ = pre_noise_;
    mark_pre_theta_ = pre_theta_;
    mark_pre_xi_ = pre_xi_;
    mark_pre_xi_decay_ = pre_xi_decay_;
    mark_pre_stepped_ = pre_stepped_;
    mark_transition_ = step_transition_;
    mark_noise_ = step_noise_;
    mark_theta_ = step_theta_;
    mark_xi_ = step_xi_;
    mark_xi_decay_ = step_xi_decay_;
    mark_pending_ = steps_pending_;
    mark_exact_ = steps_exact_;
    mark_update_transition_ = update_transition_;
    mark_update_pending_ = update_pending_;
    mark_update_carried_ = update_carried_;
    update_taken_since_mark_ = false;
  }
  ESEKFOM_NOINLINE void restoreCovariance()
  {
    wheel_sources_ = marked_wheel_sources_;
    calibration_history_ = marked_calibration_history_;
    xi_cross_ = marked_xi_cross_;
    xi_stamp_sec_ = marked_xi_stamp_sec_;
    xi_has_stamp_ = marked_xi_has_stamp_;
    calibration_active_ = marked_calibration_active_;
    calibration_started_ = marked_calibration_started_;
    calibration_known_ = marked_calibration_known_;
    wheel_theta_used_ = marked_wheel_theta_used_;
    wheel_theta_reacquire_ = marked_wheel_theta_reacquire_;
    wheel_theta_scale_ = marked_wheel_theta_scale_;
    lidar_theta_used_ = marked_lidar_theta_used_;
    lidar_theta_reacquire_ = marked_lidar_theta_reacquire_;
    lidar_theta_scale_ = marked_lidar_theta_scale_;
    xi_reacquire_ = marked_xi_reacquire_;
    xi_break_stamp_sec_ = marked_xi_break_stamp_sec_;
    xi_has_break_stamp_ = marked_xi_has_break_stamp_;
    xi_scale_ = marked_xi_scale_;
    reset_live_decouple_pending_ = marked_reset_live_decouple_pending_;
    reset_live_decoupled_since_take_ = marked_reset_live_decoupled_since_take_;
    pre_decoupled_live_ = mark_pre_decoupled_live_;
    post_decoupled_live_ = mark_post_decoupled_live_;
    P_ = mark_P_;
    lidar_closed_ = mark_lidar_closed_;
    pre_transition_ = mark_pre_transition_;
    pre_noise_ = mark_pre_noise_;
    pre_theta_ = mark_pre_theta_;
    pre_xi_ = mark_pre_xi_;
    pre_xi_decay_ = mark_pre_xi_decay_;
    pre_stepped_ = mark_pre_stepped_;
    step_transition_ = mark_transition_;
    step_noise_ = mark_noise_;
    step_theta_ = mark_theta_;
    step_xi_ = mark_xi_;
    step_xi_decay_ = mark_xi_decay_;
    steps_pending_ = mark_pending_;
    steps_exact_ = mark_exact_;
    if (update_taken_since_mark_) {
      restartUpdateTransition();
      // An observer has consumed the tentative transition. Its next read
      // must fail, while the restored local source histories remain exact.
      update_pending_ = true;
      update_carried_ = false;
      return;
    }
    update_transition_ = mark_update_transition_;
    update_pending_ = mark_update_pending_;
    update_carried_ = mark_update_carried_;
  }

  /// What the covariance went through since the record was last taken or restarted. exact: nothing but the
  /// predictions, optional pre-LiDAR linear steps (pre_stepped), the clustered pose update if one closed
  /// (lidar_closed, clusteredPoseUpdate()), and optional post-LiDAR linear steps (stepped).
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
  /// Hands out both pre-LiDAR and post-LiDAR composed segments (including optional 3D gait cross-covariance
  /// injections) and starts the next record.
  /// When no clustered LiDAR update closed in this record, any linear steps taken belong to the post segment so
  /// seed/skipped-LiDAR feeds and single-segment callers receive them uniformly.
  ESEKFOM_NOINLINE LinearStepRecord takeLinearSteps(cov & pre_transition,
                                                    cov & pre_noise,
                                                    CalibrationHistory & pre_theta,
                                                    cov & post_transition,
                                                    cov & post_noise,
                                                    CalibrationHistory & post_theta,
                                                    XiCross * pre_xi = nullptr,
                                                    XiCross * post_xi = nullptr)
  {
    LinearStepRecord record;
    record.exact = steps_exact_;
    record.lidar_closed = lidar_closed_;
    record.live_reset_decoupled = reset_live_decoupled_since_take_ && !reset_live_decouple_pending_;
    if (lidar_closed_) {
      pre_transition = pre_transition_;
      pre_noise = pre_noise_;
      pre_theta = pre_theta_;
      record.pre_stepped = pre_stepped_;
      record.pre_has_xi = !pre_xi_.isZero(scalar_type(0));
      record.pre_decoupled_live = pre_decoupled_live_;
      record.pre_xi_decay = pre_xi_decay_;
      if (pre_xi != nullptr)
        *pre_xi = pre_xi_;
      post_transition = step_transition_;
      post_noise = step_noise_;
      post_theta = step_theta_;
      record.stepped = steps_pending_;
      record.post_has_xi = !step_xi_.isZero(scalar_type(0));
      record.post_decoupled_live = post_decoupled_live_;
      record.post_xi_decay = step_xi_decay_;
      if (post_xi != nullptr)
        *post_xi = step_xi_;
    } else {
      pre_transition.setIdentity();
      pre_noise.setZero();
      pre_theta.setZero();
      record.pre_stepped = false;
      record.pre_has_xi = false;
      record.pre_decoupled_live = false;
      record.pre_xi_decay = scalar_type(1);
      if (pre_xi != nullptr)
        pre_xi->setZero();
      post_transition = pre_transition_;
      post_noise = pre_noise_;
      post_theta = pre_theta_;
      record.stepped = pre_stepped_;
      record.post_has_xi = !pre_xi_.isZero(scalar_type(0));
      record.post_decoupled_live = pre_decoupled_live_;
      record.post_xi_decay = pre_xi_decay_;
      if (post_xi != nullptr)
        *post_xi = pre_xi_;
    }
    restartLinearSteps();
    return record;
  }
  /// Legacy two-argument overload returning the post-LiDAR (or non-LiDAR) composed transition and noise.
  LinearStepRecord takeLinearSteps(cov & transition, cov & noise)
  {
    cov unused_pre_t;
    cov unused_pre_q;
    CalibrationHistory unused_pre_th;
    CalibrationHistory unused_post_th;
    return takeLinearSteps(unused_pre_t, unused_pre_q, unused_pre_th, transition, noise, unused_post_th);
  }
  LinearStepRecord takeLinearSteps(cov & transition, cov & noise, CalibrationHistory & theta, XiCross * xi = nullptr)
  {
    cov unused_pre_t;
    cov unused_pre_q;
    CalibrationHistory unused_pre_th;
    return takeLinearSteps(unused_pre_t, unused_pre_q, unused_pre_th, transition, noise, theta, nullptr, xi);
  }
  /// The next record starts from the covariance as it is now.
  void restartLinearSteps()
  {
    steps_exact_ = true;
    lidar_closed_ = false;
    reset_live_decoupled_since_take_ = false;
    startPreLinearSteps();
    startPostLinearSteps();
  }
  /// Whether the covariance is still what the last record left, carried by predictions only.
  bool linearStepsUntouched() const { return steps_exact_ && !pre_stepped_ && !steps_pending_ && !lidar_closed_; }
  /// Pre-LiDAR and post-LiDAR segment inspection accessors for Stage 3 / Companion witness borrowing.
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
  /// The last clustered pose update over the propagated tangent: transition aTop18, the hit keyframes' columns
  /// wTop18, the gain's noise qKTop18 and its gain after the reset, resetGain.
  const lio_slam_core::CollectiveSkfUpdate<6, n> & clusteredPoseUpdate() const { return pose_update_; }

  // A state written over is no linear step of the error the covariance describes: whoever follows the covariance
  // (the update transition, the linear-step record) is told so.
  void change_x(state & input_state)
  {
    x_ = input_state;
    if ((!x_.vect_state.size()) && (!x_.SO3_state.size()) && (!x_.S2_state.size())) {
      x_.build_S2_state();
      x_.build_SO3_state();
      x_.build_vect_state();
    }
    steps_exact_ = false;
    breakUpdateTransition(false);
  }

  void change_P(const cov & input_cov)
  {
    P_ = input_cov;
    steps_exact_ = false;
    breakUpdateTransition(true);
  }

  /// Sets the velocity mean directly (paired with apply_linear_state_transform for covariance and 13D sensitivity).
  template<typename Velocity>
  void set_velocity(const Velocity & v)
  {
    x_.vel = v;
  }

  /// Sets the velocity, and nothing else of the state. With sigma_v positive the value is known to sigma_v per axis
  /// independently of every other error: a linear step that forgets the velocity's error and puts sigma_v^2 I in its
  /// place, which whoever follows the covariance can follow. Without one the covariance stays as it was, as a reset
  /// sigma of zero means: the value is written over like change_x(), and whoever follows the covariance is told so.
  template<typename Velocity>
  void assign_velocity_with_covariance(const Velocity & vel_new, scalar_type sigma_v)
  {
    x_.vel = vel_new;
    if (std::isfinite(sigma_v) && sigma_v > scalar_type(0)) {
      const int vel = x_.vel.IDX;
      cov keep = cov::Identity();
      keep.template block<3, 3>(vel, vel).setZero();
      cov noise = cov::Zero();
      noise.template block<3, 3>(vel, vel).diagonal().setConstant(sigma_v * sigma_v);
      applyLinearStep(keep, noise);
      return;
    }
    steps_exact_ = false;
    breakUpdateTransition(false, true, vel_new.isZero(scalar_type(0)));
  }

  const state & get_x() const { return x_; }
  const cov & get_P() const { return P_; }
  /// The last predict() over dt: P = F P F^T + (dt G) Q (dt G)^T with this F and this G. After
  /// predict_exact_step() the transition is the one it was given.
  const cov & predict_transition() const { return F_x1; }
  const Matrix<scalar_type, n, process_noise_dof> & predict_noise_gain() const { return f_w_final; }
  /// The step noise of the last predict_exact_step().
  const cov & predict_step_noise() const { return predict_noise_; }

  /// Consider (Schmidt-Kalman) update for the rotation block at `index`: the next
  /// update_iterated_dyn_share_modified() applies `keep` to the rotation rows of its gain (u uᵀ keeps yaw only),
  /// leaves the other rows as computed with the full P, and updates P in Joseph form (rp_consider.hpp). Stays in
  /// force until cleared.
  void setConsiderRotation(int index, const Eigen::Matrix<scalar_type, 3, 3> & keep)
  {
    consider_rot_en_ = index >= 0 && index + 3 <= n && keep.allFinite();
    consider_rot_index_ = index;
    consider_rot_keep_ = keep;
  }
  void clearConsiderRotation() { consider_rot_en_ = false; }
  bool considerRotationActive() const { return consider_rot_en_; }
#ifdef FASTLIO_TEST_HOOKS
  int maximumIterationsForTest() const { return maximum_iter; }
#endif

private:
  state x_;
  state x_propagated_;
  measurement m_;
  cov P_;
  spMt l_;
  spMt f_x_1;
  spMt f_x_2;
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
  // The clustered update: its workspace and witness, the transport of the iteration that solved the gain and the
  // hit keyframes' covariance with the state carried by it.
  lio_slam_core::CollectiveSkfUpdate<6, n> pose_update_;
  lio_slam_core::CollectiveSkfUpdate<12, n> extrinsic_update_;
  lio_slam_core::HitKeyframePrior no_keyframes_;
  cov update_transport_;
  // The linear steps composed before and since the lidar update, or since the last takeLinearSteps(), and the mark.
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
  // The update transition since the last takeUpdateTransition(), and its mark.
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

  ESEKFOM_NOINLINE void initBookkeeping()
  {
    F_x1.setIdentity();
    f_w_final.setZero();
    predict_noise_.setZero();
    F_x2.setIdentity();
    L_.setIdentity();
    for (int i = 0; i < n; ++i)
      limit[i] = scalar_type(0);
    consider_rot_keep_.setIdentity();
    update_transport_.setIdentity();
    theta_cov_ = defaultThetaCovariance();
    marked_calibration_history_.setZero();
    marked_xi_cross_.setZero();
    marked_wheel_sources_.clear();
    resetCalibration();
    startPreLinearSteps();
    startPostLinearSteps();
    steps_exact_ = false;
    lidar_closed_ = false;
    mark_P_.setIdentity();
    mark_pre_transition_.setIdentity();
    mark_pre_noise_.setZero();
    mark_pre_theta_.setZero();
    mark_pre_xi_.setZero();
    mark_pre_xi_decay_ = scalar_type(1);
    mark_transition_.setIdentity();
    mark_noise_.setZero();
    mark_theta_.setZero();
    mark_xi_.setZero();
    mark_xi_decay_ = scalar_type(1);
    restartUpdateTransition();
    mark_update_transition_.setIdentity();
  }

  // The bound dyn_share model, through whichever init entry bound it.
  void evaluate_dyn_share(state & x, dyn_share_datastruct<scalar_type> & data)
  {
    if (h_dyn_share_context_ != nullptr) {
      h_dyn_share_context_(h_context_, x, data);
      return;
    }
    h_dyn_share(x, data);
  }

public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

#undef ESEKFOM_NOINLINE

}  // namespace esekfom

#endif  //  ESEKFOM_EKF_HPP
