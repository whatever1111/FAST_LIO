/*
 *  Out-of-class non-inline member definitions of esekfom::esekf.
 *  Included ONLY by src/esekf_ikfom_instantiation.cpp so caller TUs do not
 *  implicitly instantiate esekf member bodies under ISO C++17 [temp.explicit]/11.
 */

#ifndef ESEKFOM_DETAIL_ESEKFOM_IMPL_HPP
#define ESEKFOM_DETAIL_ESEKFOM_IMPL_HPP

#include <Eigen/Dense>

#include <IKFoM_toolkit/esekfom/esekfom.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fast_lio_interfaces/fe_export_v2/cluster_woodbury_solver.hpp>
#include <iostream>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace esekfom
{

#if defined(__GNUC__) || defined(__clang__)
#define ESEKFOM_NOINLINE __attribute__((noinline))
#else
#define ESEKFOM_NOINLINE
#endif

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::esekf(const state & x,
                                                                                                   const cov & P)
    : x_(x), P_(P)
{
  initBookkeeping();
#ifdef USE_sparse
  SparseMatrix<scalar_type> ref(n, n);
  ref.setIdentity();
  l_ = ref;
  f_x_2 = ref;
  f_x_1 = ref;
#endif
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::init(processModel f_in,
                                                                                      processMatrix1 f_x_in,
                                                                                      processMatrix2 f_w_in,
                                                                                      measurementModel h_in,
                                                                                      measurementMatrix1 h_x_in,
                                                                                      measurementMatrix2 h_v_in,
                                                                                      int maximum_iteration,
                                                                                      limit_array_ptr limit_vector)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::init_dyn(processModel f_in,
                                                                                          processMatrix1 f_x_in,
                                                                                          processMatrix2 f_w_in,
                                                                                          measurementModel_dyn h_in,
                                                                                          measurementMatrix1_dyn h_x_in,
                                                                                          measurementMatrix2_dyn h_v_in,
                                                                                          int maximum_iteration,
                                                                                          limit_array_ptr limit_vector)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::init_dyn_runtime(
  processModel f_in,
  processMatrix1 f_x_in,
  processMatrix2 f_w_in,
  measurementMatrix1_dyn h_x_in,
  measurementMatrix2_dyn h_v_in,
  int maximum_iteration,
  limit_array_ptr limit_vector)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::init_share(
  processModel f_in,
  processMatrix1 f_x_in,
  processMatrix2 f_w_in,
  measurementModel_share h_share_in,
  int maximum_iteration,
  limit_array_ptr limit_vector)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::init_dyn_share(
  processModel f_in,
  processMatrix1 f_x_in,
  processMatrix2 f_w_in,
  measurementModel_dyn_share h_dyn_share_in,
  int maximum_iteration,
  limit_array_ptr limit_vector)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::init_dyn_share_context(
  processModel f_in,
  processMatrix1 f_x_in,
  processMatrix2 f_w_in,
  measurementModelContext_dyn_share h_in,
  void * context,
  int maximum_iteration,
  limit_array_ptr limit_vector)
{
  if (h_in == nullptr || context == nullptr) {
    throw std::invalid_argument("init_dyn_share_context needs a measurement model and its context");
  }
  init_dyn_share(f_in, f_x_in, f_w_in, nullptr, maximum_iteration, limit_vector);
  h_dyn_share_context_ = h_in;
  h_context_ = context;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::clear_dyn_share_context()
{
  h_dyn_share_context_ = nullptr;
  h_context_ = nullptr;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::init_dyn_runtime_share(
  processModel f_in, processMatrix1 f_x_in, processMatrix2 f_w_in, int maximum_iteration, limit_array_ptr limit_vector)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::predict(
  double & dt, processnoisecovariance & Q, const input & i_in)
{
  flatted_state f_ = f(x_, i_in);
  cov_ f_x_ = f_x(x_, i_in);
  cov f_x_final;

  Matrix<scalar_type, m, process_noise_dof> f_w_ = f_w(x_, i_in);
  state x_before = x_;
  x_.oplus(f_, dt);

  F_x1 = cov::Identity();
  for (std::vector<std::pair<std::pair<int, int>, int>>::iterator it = x_.vect_state.begin(); it != x_.vect_state.end();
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
#ifdef USE_sparse
  Matrix<scalar_type, 2, 2> res_temp_S2_;
#endif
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::predict_exact_step(
  const state & x_next, const cov & transition, const cov & step_noise, double dt_sec)
{
  x_ = x_next;
  exact_step_covariance(transition, step_noise, dt_sec);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::predict_exact_imu_step(
  const vector3 & pos_next,
  const rot_type & rot_next,
  const vector3 & vel_next,
  const cov & transition,
  const cov & step_noise,
  double dt_sec)
{
  x_.pos = pos_next;
  x_.rot = rot_next;
  x_.rot.normalize();
  x_.vel = vel_next;
  exact_step_covariance(transition, step_noise, dt_sec);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_iterated(
  measurement & z, measurementnoisecovariance & R)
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
      K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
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
      Matrix<scalar_type, l, l> R_in = (h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
      K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
    }
    Matrix<scalar_type, l, 1> innovation;
    z.boxminus(innovation, h(x_, valid));
    cov K_x = K_ * h_x_;
    Matrix<scalar_type, n, 1> dx_ = K_ * innovation + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_iterated_share()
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
    measurement h_val = h_share(x_, _share);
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
      K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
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
      Matrix<scalar_type, l, l> R_in = (h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
      K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
    }
    Matrix<scalar_type, l, 1> innovation;
    z.boxminus(innovation, h_val);
    cov K_x = K_ * h_x_;
    Matrix<scalar_type, n, 1> dx_ = K_ * innovation + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_iterated_dyn(
  dyn_vector z, measurementnoisecovariance_dyn R)
{
  int t = 0;
  bool valid = true;
  bool converg = true;
  state x_propagated = x_;
  cov P_propagated = P_;
  int dof_Measurement;
  int dof_Measurement_noise = R.rows();
  (void)dof_Measurement_noise;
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
      K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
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
      Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in = (h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
      K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
    }
    cov K_x = K_ * h_x_;
    Matrix<scalar_type, n, 1> dx_ = K_ * (z - h_) + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_iterated_dyn_share()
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
    Matrix<scalar_type, Eigen::Dynamic, 1> z = dyn_share.z;
    Matrix<scalar_type, Eigen::Dynamic, 1> h_val = dyn_share.h;
#ifdef USE_sparse
    spMt h_x_ = dyn_share.h_x.sparseView();
    spMt h_v_ = dyn_share.h_v.sparseView();
    spMt R_ = dyn_share.R.sparseView();
#else
    Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R = dyn_share.R;
    Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_x_ = dyn_share.h_x;
    Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_v_ = dyn_share.h_v;
#endif
    dof_Measurement = h_x_.rows();
    dof_Measurement_noise = dyn_share.R.rows();
    (void)dof_Measurement_noise;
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
      K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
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
      Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in = (h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
      K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
    }

    cov K_x = K_ * h_x_;
    Matrix<scalar_type, n, 1> dx_ = K_ * (z - h_val) + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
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
        P_ = L_ - K_ * h_x_ * P_;
      } else {
        P_ = L_ - K_x * P_;
      }
      return;
    }
  }
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<typename measurement_runtime, typename measurementModel_runtime>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_iterated_dyn_runtime(
  measurement_runtime z, measurementnoisecovariance_dyn R, measurementModel_runtime h_runtime)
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
    (void)dof_Measurement_noise;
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
      K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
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
      Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in = (h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
      K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
    }
    cov K_x = K_ * h_x_;
    Eigen::Matrix<scalar_type, measurement_runtime::DOF, 1> innovation;
    z.boxminus(innovation, h_);
    Matrix<scalar_type, n, 1> dx_ = K_ * innovation + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<typename measurement_runtime, typename measurementModel_dyn_runtime_share>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_iterated_dyn_runtime_share(
  measurement_runtime z, measurementModel_dyn_runtime_share h_runtime_share)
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
    measurement_runtime h_ = h_runtime_share(x_, dyn_share);
#ifdef USE_sparse
    spMt h_x_ = dyn_share.h_x.sparseView();
    spMt h_v_ = dyn_share.h_v.sparseView();
    spMt R_ = dyn_share.R.sparseView();
#else
    Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R = dyn_share.R;
    Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_x_ = dyn_share.h_x;
    Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> h_v_ = dyn_share.h_v;
#endif
    dof_Measurement = measurement_runtime::DOF;
    dof_Measurement_noise = dyn_share.R.rows();
    (void)dof_Measurement_noise;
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
      K_ = P_ * h_x_.transpose() * (h_x_ * P_ * h_x_.transpose() + h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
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
      Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> R_in = (h_v_ * Matrix<scalar_type, -1, -1>(R) * h_v_.transpose()).inverse();
      K_ = (h_x_.transpose() * R_in * h_x_ + P_.inverse()).inverse() * h_x_.transpose() * R_in;
#endif
    }
    cov K_x = K_ * h_x_;
    Eigen::Matrix<scalar_type, measurement_runtime::DOF, 1> innovation;
    z.boxminus(innovation, h_);
    Matrix<scalar_type, n, 1> dx_ = K_ * innovation + (K_x - Matrix<scalar_type, n, n>::Identity()) * dx_new;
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
        P_ = L_ - K_ * h_x_ * P_;
      } else {
        P_ = L_ - K_x * P_;
      }
      return;
    }
  }
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_iterated_dyn_share_modified(
  double R, double & solve_time, UpdateDiagnostics * diagnostics)
{
  dyn_share_datastruct<scalar_type> & dyn_share = dyn_share_;
  dyn_share.valid = true;
  dyn_share.converge = true;
  dyn_share.pose_equations = nullptr;
  dyn_share.extrinsic_equations = nullptr;
  dyn_share.keyframes = nullptr;
  int t = 0;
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
      diagnostics->weighted_residual_squared = dyn_share.h.squaredNorm() / R;
    }
    vectorized_state dx;
    x_.boxminus(dx, x_propagated);
    dx_new = dx;

    P_ = P_propagated;
    transport_iterated_prior(x_propagated, dx, dx_new);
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
      spMt A = h_x_.transpose() * h_x_;
      cov P_temp = (P_ / R).inverse();
      P_temp.template block<12, 12>(0, 0) += A;
      P_temp = P_temp.inverse();
      K_ = P_temp.template block<n, 12>(0, 0) * h_x_.transpose();
      K_x = cov::Zero();
      K_x.template block<n, 12>(0, 0) = P_inv.template block<n, 12>(0, 0) * HTH;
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
      cov P_consider = cov::Zero();
      if (consider_rot_en_) {
        cov IMKH = cov::Identity() - K_x;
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
        for (int i = 0; i < 12; i++) {
          K_x.template block<3, 1>(idx, i) = res_temp_SO3 * (K_x.template block<3, 1>(idx, i));
        }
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
        for (int i = 0; i < 12; i++) {
          K_x.template block<2, 1>(idx, i) = res_temp_S2 * (K_x.template block<2, 1>(idx, i));
        }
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
  if (opened) {
    steps_exact_ = false;
    breakUpdateTransition();
  }
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::tangent_transport(
  const vectorized_state & dx, state & from)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::transport_iterated_prior(
  state & x_propagated, const vectorized_state & dx, vectorized_state & dx_new)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
bool esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::shouldDecoupleLiveInClusteredStep(
  const lio_slam_core::HitKeyframePrior & prior) const noexcept
{
  const bool lidar_reacq_hit = lidar_theta_reacquire_ && reset_live_decouple_pending_ && prior.poseTheta.rows() == 6 &&
                               prior.poseTheta.cols() >= kLidarThetaCols &&
                               !prior.poseTheta.leftCols<kLidarThetaCols>().isZero(scalar_type(0));
  return prior.needsLivePreEpochDecoupling || lidar_reacq_hit;
}

// The turn about gravity in the right-perturbed attitude's tangent: u = R^T g_up with g_up = -g / |g|. Zero when
// the state carries no gravity direction; the attitude rows then have no gauge component.
template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::vector3
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::gaugeYawDirection() const
{
  const vector3 gravity = x_.grav.get_vect();
  const scalar_type norm = gravity.norm();
  if (!(norm > scalar_type(0)) || !std::isfinite(norm))
    return vector3::Zero();
  return x_.rot.toRotationMatrix().transpose() * (-gravity / norm);
}

// The LiDAR rows are gauge-separated when the flag is on, the measurement passed the 13-column ledger zeroed, the
// filter's own ledger weighs the LiDAR extrinsic and the frame is sensitive to it. Without sensitivity the
// Schmidt gain is the passive one (Delta = 0).
template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
bool esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::gaugeSeparatedLedgerApplies(
  const lio_slam_core::HitKeyframePrior & prior) const noexcept
{
  if (!gauge_separated_ledger_gain_ || prior.thetaCov.rows() != kConsiderThetaCols ||
      prior.thetaCov.cols() != kConsiderThetaCols || !prior.thetaCov.isZero(scalar_type(0)) ||
      theta_cov_.template topLeftCorner<kLidarThetaCols, kLidarThetaCols>().isZero(scalar_type(0)))
    return false;
  const Eigen::Index anchor_rows =
    std::min<Eigen::Index>(prior.anchorTheta.rows(), static_cast<Eigen::Index>(6 * prior.gamma.size()));
  return !prior.liveTheta.isZero(scalar_type(0)) || !prior.poseTheta.isZero(scalar_type(0)) ||
         !prior.anchorTheta.topRows(anchor_rows).isZero(scalar_type(0));
}

// The measurement's tilt-only sensitivities in place of liveTheta, poseTheta and anchorTheta, and back: the gauge
// rows' solve reads them where the Schmidt solve reads the whole ones. Swapping moves no coefficients.
template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::swapGaugeNuisance(
  lio_slam_core::HitKeyframePrior & prior) noexcept
{
  prior.liveTheta.swap(prior.gaugeLiveTheta);
  prior.poseTheta.swap(prior.gaugePoseTheta);
  prior.anchorTheta.swap(prior.gaugeAnchorTheta);
}

// K_GS = Pi_G K_N + Pi_N K*: update holds the Schmidt gain K*. The extrinsic state rows, which a fixed-extrinsic
// ledger leaves unobserved, and the attitude along the turn about gravity take the gauge rows' gain K_N; the rest of
// the attitude, velocity, both biases and gravity keep the Schmidt rows. Position reads the frame's registration
// x = M^+ z, M = modes and M^+ = whiten^T, through its gauge part alone (Theorem 5.3): K_pos = (K_N,pos M) Pi M^+,
// Pi the identity but u u^T on the attitude. A tilt across u is the Schmidt rows' to estimate, and through the lever
// of distant rows K_N would turn it into a displacement whatever its source, so position answers it not at all and
// answers a shift or a turn about gravity as K_N does. A mode the frame does not inform is a zero column of M^+.
template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int ActiveDim>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::mixGaugeRows(
  const lio_slam_core::WhitenedLidarStatistic<ActiveDim> & statistic,
  const Eigen::Matrix<scalar_type, n, ActiveDim> & k_gauge,
  ClusteredUpdate<ActiveDim> & update) const
{
  constexpr int kRot = decltype(x_.rot)::IDX;
  constexpr int kVel = decltype(x_.vel)::IDX;
  const vector3 u = gaugeYawDirection();
  const Eigen::Matrix<scalar_type, 3, ActiveDim> schmidt_rot = update.gain.template middleRows<3>(kRot);
  const Eigen::Matrix<scalar_type, 1, ActiveDim> yaw =
    u.transpose() * (k_gauge.template middleRows<3>(kRot) - schmidt_rot);
  Eigen::Matrix<scalar_type, ActiveDim, ActiveDim> gauge = Eigen::Matrix<scalar_type, ActiveDim, ActiveDim>::Identity();
  gauge.template block<3, 3>(kRot, kRot) = u * u.transpose();
  const Eigen::Matrix<scalar_type, 3, ActiveDim> position =
    (k_gauge.template topRows<3>() * statistic.modes) * gauge * statistic.whiten.transpose();
  update.gain.template topRows<kVel>() = k_gauge.template topRows<kVel>();
  update.gain.template topRows<3>() = position;
  update.gain.template middleRows<3>(kRot) = schmidt_rot + u * yaw;
  update.kActive.noalias() = update.gain * statistic.modes;
  update.kh.noalias() = update.gain * statistic.z;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int ActiveDim>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::solve_clustered_gain_impl(
  lio_slam_core::HitKeyframePrior & prior,
  const lio_slam_core::SaturatedLidarNormalEquations<ActiveDim> & eq,
  const cov & transport,
  const Eigen::Matrix<scalar_type, 3, 3> * keep,
  ClusteredUpdate<ActiveDim> & update,
  vectorized_state & K_h,
  cov & K_x,
  UpdateDiagnostics * diagnostics)
{
  cov gain_prior = P_;
  if (shouldDecoupleLiveInClusteredStep(prior))
    gain_prior += P_;
  // The solves below change the deskew weight, the lent ledger and the sensitivities, none of which the anchor
  // reduction reads: one reduction serves them all.
  const auto statistic = lio_slam_core::reduceCollectiveAnchor(prior, eq, transport, update);
  if (prior.deskew && prior.deskew->has_shared) {
    auto & scan = *prior.deskew;
    const cov G_iter = sandwich(transport, scan.process);
    if (scan.auto_deskew_gamma) {
      scan.deskew_gamma = 0.0;
      lio_slam_core::solveReducedCollectiveGain(gain_prior, prior, statistic, transport, keep, update);
      cov A0 = cov::Identity();
      A0.template leftCols<ActiveDim>() -= update.kActive;
      if constexpr (n >= 15)
        A0.template middleCols<3>(12).noalias() -= update.gain * update.velocityRows;
      const cov shared_post = update.gain * update.sharedNoise * update.gain.transpose();
      const cov dep_post = sandwich(A0, G_iter);
      const scalar_type num = WheelSources::metricNorm(shared_post);
      const scalar_type den = WheelSources::metricNorm(dep_post);
      scan.deskew_gamma = (den > scalar_type(0) && std::isfinite(num) && std::isfinite(den))
                            ? static_cast<double>(std::clamp(num / den, scalar_type(1e-6), scalar_type(1)))
                            : 1.0;
    }
    const scalar_type gamma = (std::isfinite(scan.deskew_gamma) && scan.deskew_gamma > 0.0)
                                ? static_cast<scalar_type>(scan.deskew_gamma)
                                : scalar_type(1);
    gain_prior += gamma * G_iter;
  }
  // Gauge separation (Theorem 5.2): the turn about gravity takes c_p (S_p + D_N Sigma D_N^T)^-1, and position that
  // gain's answer to the gauge part of the frame's registration (Theorem 5.3). The gain is solved first with the
  // measurement's tilt-only sensitivities swapped in, so D_N is the tilt the frame and its keyframes disagree on and no
  // live cross term enters; every other row takes the Schmidt row of the filter's ledger. The Schmidt solve runs last,
  // so the update's deltaTheta is the whole ledger's. The ledger bookkeeping is exact for any gain, and the
  // measurement gets its ledger back zeroed.
  // Theorem 4: the gauge rows take the map-relative numerator Cov(e_pose - e_c, nu). The registration reads position
  // and the turn about gravity only relative to keyframes this filter never corrects, so of a joint correction the
  // keyframes' share is not applied to the robot; H K_N is then (S_N - R - Theta_N) S_N^-1, a contraction for any hit
  // set. The online-extrinsic statistic, whose modes mix the pose with the extrinsic, keeps its rows.
  const bool separated = gaugeSeparatedLedgerApplies(prior);
  Eigen::Matrix<scalar_type, n, ActiveDim> k_gauge;
  if (separated) {
    prior.thetaCov = theta_cov_;
    swapGaugeNuisance(prior);
    lio_slam_core::solveReducedCollectiveGain(
      gain_prior, prior, statistic, transport, keep, update, ActiveDim == lio_slam_core::fe_export_v2::kPoseTangentDim);
    swapGaugeNuisance(prior);
    k_gauge = update.gain;
  }
  lio_slam_core::solveReducedCollectiveGain(gain_prior, prior, statistic, transport, keep, update);
  if (separated)
    prior.thetaCov.setZero();
  // Pillar 5.A.3: Guaranteed stack-only Gelfand-2^8 upper bound rho(H_L K) <= ||(H_L K)^256||_inf^(1/256).
  // When SKF anchor cross-terms, active calibration cross-terms or the gauge-separated rows are present and push
  // rho(H_L K) > 0.95, under-relaxing K -> (0.95 / rho_ub) * K preserves 100% of -P_LB * T_anc^T drift
  // cancellation, satisfies P^+(c K) = P^- - c(2 - c) K S K^T <= P^-, and enforces rho(K_x) <= 0.95 < 1.0 across
  // all iEKF iterations while leaving unanchored symmetric Kalman conditioning (spectrum strictly in [0, 1))
  // bit-identical.
  const bool has_active_theta = prior.thetaCov.cols() > 0 && !prior.thetaCov.isZero(scalar_type(0)) &&
                                (!prior.liveTheta.isZero(scalar_type(0)) || !prior.poseTheta.isZero(scalar_type(0)));
  if (update.anchor.cols > 0 || has_active_theta || separated) {
    using ActiveSquare = Eigen::Matrix<scalar_type, ActiveDim, ActiveDim>;
    ActiveSquare m_proj = eq.G;
    if (separated)
      mixGaugeRows(statistic, k_gauge, update);
    m_proj.noalias() = statistic.modes * update.gain.template topRows<ActiveDim>();
    if constexpr (n >= 15) {
      m_proj.noalias() += update.velocityRows * update.gain.template middleRows<3>(12);
    }
    const scalar_type norm_inf = m_proj.cwiseAbs().rowwise().sum().maxCoeff();
    if (std::isfinite(norm_inf) && norm_inf > scalar_type(0.95)) {
      ActiveSquare power = m_proj / norm_inf;
      scalar_type log_rho = std::log(norm_inf);
      scalar_type inv_exp = scalar_type(1);
      bool zeroed = false;
      for (int sq = 0; sq < 8; ++sq) {
        const ActiveSquare next_p = power * power;
        inv_exp *= scalar_type(0.5);
        const scalar_type p_norm = next_p.cwiseAbs().rowwise().sum().maxCoeff();
        if (!(p_norm > scalar_type(0)) || !std::isfinite(p_norm)) {
          zeroed = true;
          break;
        }
        log_rho += inv_exp * std::log(p_norm);
        power = next_p / p_norm;
      }
      const scalar_type rho_ub = zeroed ? scalar_type(0) : std::exp(log_rho);
      constexpr scalar_type kMaxContractionRho = scalar_type(0.95);
      if (rho_ub > kMaxContractionRho) {
        const scalar_type scale = kMaxContractionRho / rho_ub;
        update.gain *= scale;
        update.kActive *= scale;
        update.kh *= scale;
      }
    }
  }
  take_clustered_gain(update, K_h, K_x, diagnostics);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::solve_clustered_gain(
  const dyn_share_datastruct<scalar_type> & data,
  const cov & transport,
  vectorized_state & K_h,
  cov & K_x,
  UpdateDiagnostics * diagnostics)
{
  assert(!consider_rot_en_ || consider_rot_index_ == 3);
  update_transport_ = transport;
  const Eigen::Matrix<scalar_type, 3, 3> * keep = consider_rot_en_ ? &consider_rot_keep_ : nullptr;
  auto & prior = data.keyframes != nullptr ? *data.keyframes : no_keyframes_;
  if (data.pose_equations != nullptr) {
    solve_clustered_gain_impl(prior, *data.pose_equations, transport, keep, pose_update_, K_h, K_x, diagnostics);
  } else {
    solve_clustered_gain_impl(
      prior, *data.extrinsic_equations, transport, keep, extrinsic_update_, K_h, K_x, diagnostics);
  }
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int ActiveDim>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::take_clustered_gain(
  const ClusteredUpdate<ActiveDim> & update, vectorized_state & K_h, cov & K_x, UpdateDiagnostics * diagnostics)
{
  K_h = update.kh;
  K_x.setZero();
  K_x.template leftCols<ActiveDim>() = update.kActive;
  if constexpr (n >= 15) {
    K_x.template middleCols<3>(12).noalias() = update.gain * update.velocityRows;
  }
  if (diagnostics != nullptr)
    diagnostics->gain_row_norm = update.gain.rowwise().norm();
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int Dim>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::close_clustered_step(
  const dyn_share_datastruct<scalar_type> & data, const cov & reset, ClusteredUpdate<Dim> & update)
{
  lio_slam_core::closeCollectiveWitness(reset, update);
  const cov transition = update.aTop18 * update_transport_;
  if (data.keyframes && data.keyframes->deskew) {
    auto & scan = *data.keyframes->deskew;
    if (scan.has_shared) {
      const scalar_type gamma = (std::isfinite(scan.deskew_gamma) && scan.deskew_gamma > 0.0)
                                  ? static_cast<scalar_type>(scan.deskew_gamma)
                                  : scalar_type(1);
      const cov extra = gamma * (transition * scan.process * transition.transpose());
      update.qKTop18 += extra;
      const Eigen::Matrix<scalar_type, n, Dim> gain = reset * update.gain;
      scan.shared_feedback_cov = gain * update.sharedNoise * gain.transpose();
      scan.window_increment = extra + (scalar_type(1) + scalar_type(1) / gamma) * scan.shared_feedback_cov;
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::close_clustered_update(
  const dyn_share_datastruct<scalar_type> & data, const cov & reset)
{
  if (data.pose_equations != nullptr) {
    close_clustered_step(data, reset, pose_update_);
  } else {
    close_clustered_step(data, reset, extrinsic_update_);
  }
  steps_exact_ = steps_exact_ && !lidar_closed_ && data.pose_equations != nullptr;
  lidar_closed_ = true;
  startPostLinearSteps();
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::startPreLinearSteps()
{
  pre_transition_.setIdentity();
  pre_noise_.setZero();
  pre_theta_.setZero();
  pre_xi_.setZero();
  pre_xi_decay_ = scalar_type(1);
  pre_stepped_ = false;
  pre_decoupled_live_ = false;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::startPostLinearSteps()
{
  step_transition_.setIdentity();
  step_noise_.setZero();
  step_theta_.setZero();
  step_xi_.setZero();
  step_xi_decay_ = scalar_type(1);
  steps_pending_ = false;
  post_decoupled_live_ = false;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::
  noteActiveCalibrationGroupsUsed() noexcept
{
  if (!calibration_history_.template rightCols<kWheelRigidThetaCols>().isZero(scalar_type(0)))
    wheel_theta_used_ = true;
  if (!theta_cov_.template topLeftCorner<kLidarThetaCols, kLidarThetaCols>().isZero(scalar_type(0)) &&
      !calibration_history_.template leftCols<kLidarThetaCols>().isZero(scalar_type(0)))
    lidar_theta_used_ = true;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::composeUpdateTransition(
  const cov & transition)
{
  wheel_sources_.carry(transition);
  if (calibration_active_)
    calibration_history_ = (transition * calibration_history_).eval();
  if (!xi_cross_.isZero(scalar_type(0)))
    xi_cross_ = (transition * xi_cross_).eval();
  update_transition_ = (transition * update_transition_).eval();
  update_pending_ = true;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::breakUpdateTransition(
  bool preserve_calibration, bool velocity_only_overwrite, bool zero_velocity_constant)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::interruptUpdateTransition()
{
  if (update_pending_)
    update_carried_ = false;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::exact_step_covariance(
  const cov & transition, const cov & step_noise, double dt_sec)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::apply_correction(
  const vectorized_state & dx)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
double esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::gaitBiasDecay(double dt_sec) noexcept
{
  if (!std::isfinite(dt_sec) || dt_sec <= 0.0)
    return 1.0;
  if (dt_sec >= kGaitBiasCutoffSec)
    return 0.0;
  return std::exp(-dt_sec / kGaitBiasHorizonSec);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::setLidarThetaCovariance(
  const LidarThetaCovariance & lidar_cov)
{
  theta_cov_.setZero();
  theta_cov_.template bottomRightCorner<kWheelRigidThetaCols, kWheelRigidThetaCols>().setIdentity();
  if (lidar_cov.allFinite()) {
    theta_cov_.template topLeftCorner<kLidarThetaCols, kLidarThetaCols>() =
      scalar_type(0.5) * (lidar_cov + lidar_cov.transpose());
  }
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::scalar_type
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::effectiveLidarThetaScale() const noexcept
{
  return lidar_theta_reacquire_ ? std::sqrt(scalar_type(2)) : lidar_theta_scale_;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::scalar_type
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::effectiveWheelThetaScale() const noexcept
{
  return wheel_theta_reacquire_ ? std::sqrt(scalar_type(2)) : wheel_theta_scale_;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::scalar_type
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::effectiveXiScale() const noexcept
{
  return xi_reacquire_ ? std::sqrt(scalar_type(2)) : xi_scale_;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
bool esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::isLidarReacquireDecouplePending()
  const noexcept
{
  return lidar_theta_reacquire_ && reset_live_decouple_pending_;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::resetCalibration()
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::totalCovariance() const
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
const typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov &
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::wheelImuPrior(double earliest, double now)
{
  return wheel_sources_.wheel_imu_source_.select(earliest, now);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
const typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov &
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::currentWheelImuPrior() const
{
  return wheel_sources_.wheel_imu_source_.currentOlder();
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::currentGaitBiasPrior() const
{
  return xi_cross_ * xi_cross_.transpose();
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::projectCovarianceLinear(const cov & L)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::seedImuSourcesAtMapSeed(
  const cov & seed_tail, double seed_beg_sec, double latest_raw_sec)
{
  wheel_sources_.lidar_imu_source_.setWindowProcess(seed_tail, seed_tail);
  wheel_sources_.wheel_imu_source_.select(seed_beg_sec, latest_raw_sec);
  wheel_sources_.driven = true;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::beginLidarImuSources(
  const cov & process, const cov & head, const cov & next_tail, bool fresh_tail, bool credible_decomposition)
{
  cov total = process;
  if (credible_decomposition) {
    cov overlap = wheel_sources_.lidar_imu_source_.newerTotal();
    WheelSources::addCorrelated(overlap, head);
    total += overlap - head;
    if (WheelSources::metricTrace(P_) < WheelSources::metricTrace(total))
      total = P_;
  } else
    total = P_;
  wheel_sources_.lidar_imu_source_.setWindowProcess(total, fresh_tail && credible_decomposition ? next_tail : total);
  return total;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::noteMeasurementImuStamp(
  std::int64_t newest)
{
  wheel_sources_.measurement_stamp = newest;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::consumeSampleFeedbackCrossBudget(
  std::int64_t earliest_raw_sample_ns, const cov & qd_step, const cov & transition)
{
  const cov fb = wheel_sources_.feedbackTotal();
  if (earliest_raw_sample_ns > wheel_sources_.feedback_stamp || fb.isZero(scalar_type(0))) {
    wheel_sources_.clearFeedback();
    return cov::Zero();
  }
  const cov carried = sandwich(transition, fb);
  return WheelSources::crossBudget(carried, qd_step);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::apply_linear_state_transform(
  const cov & F,
  const cov & Q_ext,
  const PersistentStructure9 * S_add,
  const matrix3 * shared_vel_cov,
  const cov * G_imu,
  double now_sec,
  const CalibrationHistory * B_theta_extra,
  const cov * Q_ref_correlated)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::updateLidarScan(
  double variance,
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::sandwich(const cov & a, const cov & m)
{
  cov ab;
  ab.noalias() = a * m;
  cov out;
  out.noalias() = ab * a.transpose();
  return out;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::sandwichAdd(
  const cov & a, const cov & m, cov & dst)
{
  cov ab;
  ab.noalias() = a * m;
  dst.noalias() += ab * a.transpose();
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::symmetrizeInPlace(cov & m)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::ThetaCovariance
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::defaultThetaCovariance()
{
  ThetaCovariance cov13;
  cov13.setZero();
  cov13.template bottomRightCorner<kWheelRigidThetaCols, kWheelRigidThetaCols>().setIdentity();
  return cov13;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
double
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::resolveSourceTimeSec(double now_sec) const
{
  if (std::isfinite(now_sec) && (now_sec != 0.0 || wheel_sources_.measurement_stamp <= 0))
    return now_sec;
  return wheel_sources_.measurement_stamp > 0 ? 1e-9 * static_cast<double>(wheel_sources_.measurement_stamp) : 0.0;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::clear()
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::materialize(
  const cov & pred, const cov & u, scalar_type s)
{
  if (s <= scalar_type(0))
    return pred;
  const cov meas = s * u;
  return WheelSources::combineCorrelated(pred, meas);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
const typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov &
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::currentOlder() const
{
  older_cached = materialize(older_pred, older_u, older_s);
  return older_cached;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::newerTotal() const
{
  return materialize(newer_pred, newer_u, newer_s);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
const typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov &
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::select(double earliest,
                                                                                                     double latest)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::peekStamped(
  double earliest) const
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
const typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov &
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::selectStamped(
  double earliest, double latest)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::carry(const cov & a)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::predict(
  const cov & q)
{
  older_pred += q;
  newer_pred += q;
  active = true;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::add(
  const cov & addition)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::addNewer(
  const cov & addition)
{
  const scalar_type w = WheelSources::metricNorm(addition);
  if (w <= scalar_type(0))
    return;
  newer_u += addition / w;
  newer_s += w;
  active = true;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::setWindowProcess(
  const cov & older_p, const cov & newer_p)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::restart(
  const cov & p)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::RollingImuSource::restartVelocityOnly(
  const cov & p, int vel_idx, bool zero_velocity_constant)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::scalar_type
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::metricWeight(int idx) noexcept
{
  if constexpr (n == 23) {
    if ((idx >= 15 && idx < 18) || idx >= 21)
      return scalar_type(10000);
    if (idx >= 18 && idx < 21)
      return scalar_type(1000);
    if (idx >= 3 && idx < 12)
      return scalar_type(100);
    return scalar_type(1);
  }
  return scalar_type(1);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::scalar_type
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::metricTrace(
  const cov & m) noexcept
{
  scalar_type sum = scalar_type(0);
  for (int i = 0; i < n; ++i) {
    if (m(i, i) > scalar_type(0))
      sum += metricWeight(i) * m(i, i);
  }
  return sum;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::scalar_type
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::metricNorm(
  const cov & m) noexcept
{
  return std::sqrt(metricTrace(m));
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::clearFeedback() noexcept
{
  feedback_u.setZero();
  feedback_s = scalar_type(0);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::feedbackTotal() const
{
  return feedback_s > scalar_type(0) ? cov(feedback_s * feedback_u) : cov::Zero();
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::clear()
{
  lidar_imu_source_.clear();
  wheel_imu_source_.clear();
  clearFeedback();
  measurement_stamp = std::numeric_limits<std::int64_t>::min();
  feedback_stamp = measurement_stamp;
  driven = false;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::carry(const cov & a)
{
  if (driven) {
    if (feedback_s > scalar_type(0))
      feedback_u = sandwich(a, feedback_u);
    lidar_imu_source_.carry(a);
    wheel_imu_source_.carry(a);
  }
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::predict(const cov & a,
                                                                                                       const cov & q)
{
  carry(a);
  driven = true;
  wheel_imu_source_.predict(q);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::restart(const cov & p)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::restartVelocityOnly(
  const cov & p, int vel_idx, bool zero_velocity_constant)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::crossBudget(
  const cov & g, const cov & introduced)
{
  const scalar_type a = metricNorm(g);
  const scalar_type b = metricNorm(introduced);
  if (a == 0 || b == 0)
    return cov::Zero();
  return (b / a) * g + (a / b) * introduced;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::addFeedback(
  const cov & addition)
{
  const scalar_type w = metricNorm(addition);
  if (w > scalar_type(0)) {
    feedback_u += addition / w;
    feedback_s += w;
  }
  feedback_stamp = std::max(feedback_stamp, measurement_stamp);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::addCorrelated(
  cov & g, const cov & introduced)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::cov
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::WheelSources::combineCorrelated(
  const cov & g, const cov & introduced)
{
  cov out = g;
  addCorrelated(out, introduced);
  return out;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_simple(
  const dyn_state_jac_ref & H, const dyn_vector_ref & r, const dyn_vector_ref & R_diag, UpdateDiagnostics * diagnostics)
{
  update_simple_consider(H, r, R_diag, vectorized_state::Ones(), diagnostics);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_simple_consider(
  const dyn_state_jac_ref & H,
  const dyn_vector_ref & r,
  const dyn_vector_ref & R_diag,
  const vectorized_state & gain_rows,
  UpdateDiagnostics * diagnostics)
{
  const int m_rows = static_cast<int>(H.rows());
  if (diagnostics != nullptr) {
    *diagnostics = UpdateDiagnostics();
    diagnostics->valid = true;
    diagnostics->converged = true;
    diagnostics->iterations = 1;
    diagnostics->measurement_dim = m_rows;
    diagnostics->residual_norm = r.norm();
    diagnostics->weighted_residual_squared = (r.array().square() / R_diag.array()).sum();
    diagnostics->covariance_diag_before = P_.diagonal();
  }
  const cov prior_total = totalCovariance();
  vectorized_state dx;
  cov reset;
  cov step_transition;
  cov step_q;
  if (m_rows <= n) {
    using StackRows = Eigen::Matrix<scalar_type, Eigen::Dynamic, n, 0, n, n>;
    using StackSquare = Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic, 0, n, n>;
    using StackGain = Eigen::Matrix<scalar_type, n, Eigen::Dynamic, 0, n, n>;
    StackRows hp(m_rows, static_cast<int>(n));
    hp.noalias() = H * prior_total;
    StackSquare S(m_rows, m_rows);
    S.noalias() = hp * H.transpose();
    for (int i = 0; i < m_rows; i++)
      S(i, i) += R_diag(i);
    const StackSquare S_inv = S.inverse();
    StackGain K_raw(static_cast<int>(n), m_rows);
    K_raw.noalias() = hp.transpose() * S_inv;
    StackGain K(static_cast<int>(n), m_rows);
    for (int col = 0; col < m_rows; ++col)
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
    StackGain reset_gain(static_cast<int>(n), m_rows);
    reset_gain.noalias() = reset * K;
    step_transition = reset;
    step_transition.noalias() -= reset_gain * H;
    StackGain weighted_gain(static_cast<int>(n), m_rows);
    for (int col = 0; col < m_rows; ++col)
      weighted_gain.col(col) = reset_gain.col(col) * R_diag(col);
    step_q.noalias() = weighted_gain * reset_gain.transpose();
  } else {
    Eigen::Matrix<scalar_type, Eigen::Dynamic, Eigen::Dynamic> S = H * prior_total * H.transpose();
    for (int i = 0; i < m_rows; i++)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int MaxRows>
bool esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::solve_split_pseudoinverse(
  const SplitSquare<MaxRows> & S_in, int rows, SplitSquare<MaxRows> & S_plus)
{
  using Square = SplitSquare<MaxRows>;
  using Column = SplitColumn<MaxRows>;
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int MaxRows>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::record_split_diagnostics(
  int rows,
  const SplitColumn<MaxRows> & r,
  const SplitSquare<MaxRows> & S_plus,
  const vectorized_state & dx,
  const SplitStateRows<MaxRows> & K,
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int MaxRows, typename GainCols, typename NoiseBlock>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::record_split_shared_feedback(
  int rows,
  const GainCols & L,
  const NoiseBlock & R_inflated,
  const cov & dependent,
  const SplitNoise<MaxRows> * shared_noise,
  const SplitNoise<MaxRows> * tail_shared_noise)
{
  using Square = SplitSquare<MaxRows>;
  if ((shared_noise && !shared_noise->topLeftCorner(rows, rows).isZero(scalar_type(0))) ||
      (!shared_noise && !dependent.isZero(scalar_type(0)))) {
    const Square shared =
      shared_noise ? Square(scalar_type(2) * shared_noise->topLeftCorner(rows, rows)) : Square(R_inflated);
    const Square tail_shared =
      tail_shared_noise ? Square(scalar_type(2) * tail_shared_noise->topLeftCorner(rows, rows)) : shared;
    const cov addition = L * shared * L.transpose();
    const cov tail_addition = tail_shared_noise ? cov(L * tail_shared * L.transpose()) : addition;
    wheel_sources_.wheel_imu_source_.add(addition);
    wheel_sources_.lidar_imu_source_.addNewer(tail_addition);
    wheel_sources_.addFeedback(tail_addition);
    wheel_sources_.driven = true;
  }
}

// The split channels' gauge rows (Theorem 5.1): position and the attitude along the turn about gravity take the
// ledger cross term of the wheel's rigid block alone, J Sigma_wheel D^T; every other row keeps the whole ledger's
// Schmidt cross term. The innovation covariance stays the whole ledger's.
template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int MaxRows, typename ConsiderRows>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::keepWheelOnlyCrossOnGaugeRows(
  const ConsiderRows & D_theta, SplitStateRows<MaxRows> & cal_cross) const
{
  using ConsiderCols =
    Eigen::Matrix<scalar_type, kConsiderThetaCols, Eigen::Dynamic, Eigen::ColMajor, kConsiderThetaCols, MaxRows>;
  using GaugeRows = Eigen::Matrix<scalar_type, 3, Eigen::Dynamic, Eigen::ColMajor, 3, MaxRows>;
  constexpr int kPos = decltype(x_.pos)::IDX;
  constexpr int kRot = decltype(x_.rot)::IDX;
  ThetaCovariance wheel_only = theta_cov_;
  wheel_only.template topLeftCorner<kLidarThetaCols, kLidarThetaCols>().setZero();
  const ConsiderCols wheel_spread = wheel_only * D_theta.transpose();
  cal_cross.template middleRows<3>(kPos).noalias() = calibration_history_.template middleRows<3>(kPos) * wheel_spread;
  GaugeRows rot_gap = cal_cross.template middleRows<3>(kRot);
  rot_gap.noalias() -= calibration_history_.template middleRows<3>(kRot) * wheel_spread;
  const vector3 u = gaugeYawDirection();
  const Eigen::Matrix<scalar_type, 1, Eigen::Dynamic, Eigen::RowMajor, 1, MaxRows> yaw_gap = u.transpose() * rot_gap;
  cal_cross.template middleRows<3>(kRot).noalias() -= u * yaw_gap;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int MaxRows>
ESEKFOM_NOINLINE typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::scalar_type
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::optimalSplitGamma(
  int rows,
  const SplitJac<MaxRows> & H_x,
  const SplitNoise<MaxRows> & R_own,
  const SplitNoise<MaxRows> & R_shared,
  const cov & dependent,
  const SplitPersistent<MaxRows> * persistent,
  double now_sec) const
{
  using Square = SplitSquare<MaxRows>;
  using StateRows = SplitStateRows<MaxRows>;
  using RigidRows = SplitRigidRows<MaxRows>;
  using XiRows = SplitXiRows<MaxRows>;
  using ConsiderRows =
    Eigen::Matrix<scalar_type, Eigen::Dynamic, kConsiderThetaCols, Eigen::RowMajor, MaxRows, kConsiderThetaCols>;
  using ConsiderCols =
    Eigen::Matrix<scalar_type, kConsiderThetaCols, Eigen::Dynamic, Eigen::ColMajor, kConsiderThetaCols, MaxRows>;
  if (rows < 1 || rows > MaxRows || !std::isfinite(now_sec))
    return scalar_type(1);
  const auto Hx = H_x.topRows(rows);
  const auto own = R_own.topLeftCorner(rows, rows);
  const auto shared = R_shared.topLeftCorner(rows, rows);
  if (!Hx.allFinite() || !own.allFinite() || !shared.allFinite() || !dependent.allFinite())
    return scalar_type(1);
  if (dependent.isZero(scalar_type(0)) || shared.isZero(scalar_type(0)))
    return scalar_type(1);

  const bool has_source = persistent && !persistent->topRows(rows).isZero(scalar_type(0));
  if (has_source && !persistent->topRows(rows).allFinite())
    return scalar_type(1);
  RigidRows s6 = RigidRows::Zero(rows, kWheelRigidThetaCols);
  XiRows s_xi = XiRows::Zero(rows, 3);
  if (has_source) {
    s6 = persistent->topLeftCorner(rows, kWheelRigidThetaCols);
    s_xi = persistent->topRows(rows).template rightCols<3>();
  }
  const bool has_rigid = !s6.isZero(scalar_type(0));
  const bool has_xi = !s_xi.isZero(scalar_type(0));
  const bool reacquire = has_rigid && wheel_theta_reacquire_;
  const double effective_now = resolveSourceTimeSec(now_sec);
  const bool xi_reacq_expired = xi_has_break_stamp_ && (effective_now - xi_break_stamp_sec_ >= kGaitBiasCutoffSec);
  const bool active_xi_reacq = has_xi && xi_reacquire_ && !xi_reacq_expired;
  if ((reacquire || active_xi_reacq) && reset_live_decouple_pending_)
    return scalar_type(1);

  if (has_rigid)
    s6 *= (reacquire ? std::sqrt(scalar_type(2)) : wheel_theta_scale_);
  XiCross xi_prior = xi_cross_;
  scalar_type xi_decay = scalar_type(1);
  if (has_xi && xi_has_stamp_ && effective_now > xi_stamp_sec_ + 1e-9) {
    xi_decay = static_cast<scalar_type>(gaitBiasDecay(effective_now - xi_stamp_sec_));
    xi_prior *= xi_decay;
  }
  if (has_xi) {
    const scalar_type eff_xi_scale = active_xi_reacq
                                       ? std::sqrt(scalar_type(2))
                                       : ((!xi_reacquire_ && xi_decay == scalar_type(0)) ? scalar_type(1) : xi_scale_);
    s_xi *= eff_xi_scale;
  }

  StateRows V0 = P_ * Hx.transpose();
  Square S0 = Hx * V0;
  S0 += own;
  S0 += shared;
  if (has_xi) {
    const XiRows H_xi = Hx * xi_prior;
    S0.noalias() += H_xi * s_xi.transpose();
    S0.noalias() += s_xi * H_xi.transpose();
    S0.noalias() += s_xi * s_xi.transpose();
  }
  if (has_rigid || calibration_active_) {
    ConsiderRows D_theta = ConsiderRows::Zero(rows, kConsiderThetaCols);
    if (calibration_active_)
      D_theta.noalias() = Hx * calibration_history_;
    if (has_rigid)
      D_theta.template rightCols<kWheelRigidThetaCols>() += s6;
    const ConsiderCols theta_spread = theta_cov_ * D_theta.transpose();
    S0.noalias() += D_theta * theta_spread;
  }
  Square S0_plus = Square::Zero(rows, rows);
  if (!solve_split_pseudoinverse<MaxRows>(S0, rows, S0_plus))
    return scalar_type(1);
  const StateRows K0 = V0 * S0_plus;
  cov T0 = cov::Identity();
  T0.noalias() -= K0 * Hx;
  const cov shared_post = K0 * shared * K0.transpose();
  const cov dep_post = sandwich(T0, dependent);
  const scalar_type num = WheelSources::metricNorm(shared_post);
  const scalar_type den = WheelSources::metricNorm(dep_post);
  if (!(den > scalar_type(0)) || !std::isfinite(num) || !std::isfinite(den))
    return scalar_type(1);
  return std::clamp(num / den, scalar_type(1e-6), scalar_type(1));
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int MaxRows>
ESEKFOM_NOINLINE bool esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::update_split(
  int rows,
  const SplitJac<MaxRows> & H_x,
  const SplitVec<MaxRows> & residual,
  const SplitNoise<MaxRows> & noise,
  const cov & dependent,
  LinearUpdateStep<MaxRows> & step,
  UpdateDiagnostics * diagnostics,
  const SplitPersistent<MaxRows> * persistent,
  const SplitNoise<MaxRows> * shared_noise,
  double now_sec,
  const SplitNoise<MaxRows> * tail_shared_noise)
{
  using Square = SplitSquare<MaxRows>;
  using StateRows = SplitStateRows<MaxRows>;
  using RigidRows = SplitRigidRows<MaxRows>;
  using XiRows = SplitXiRows<MaxRows>;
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
  if (tail_shared_noise && !tail_shared_noise->topLeftCorner(rows, rows).allFinite())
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
    if (calibration_active_) {
      StateRows cal_cross = calibration_history_ * theta_spread;
      if (gauge_separated_ledger_gain_)
        keepWheelOnlyCrossOnGaugeRows<MaxRows>(D_theta, cal_cross);
      V.noalias() += cal_cross;
    }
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
  finish_split_step<MaxRows>(rows,
                             noise,
                             dependent,
                             K,
                             dx,
                             A,
                             s6,
                             s_xi,
                             has_rigid,
                             has_xi,
                             reacquire,
                             active_wheel_scale,
                             active_xi_reacq,
                             active_xi_scale,
                             decouple_live,
                             effective_now,
                             xi_decay,
                             shared_noise,
                             step,
                             diagnostics,
                             tail_shared_noise);
  return true;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
template<int MaxRows>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::finish_split_step(
  int rows,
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
  const SplitNoise<MaxRows> * tail_shared_noise)
{
  const auto R_inflated = noise.topLeftCorner(rows, rows);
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
  record_split_shared_feedback<MaxRows>(rows, L, R_inflated, dependent, shared_noise, tail_shared_noise);
  if (diagnostics != nullptr)
    diagnostics->covariance_diag_after = P_.diagonal();
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::applyLinearStep(
  const cov & transition,
  const cov & Q_post,
  const CalibrationHistory * B_theta,
  const XiCross * B_xi,
  scalar_type xi_decay,
  bool decouple_live_prior)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
bool esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::takeUpdateTransition(cov & transition)
{
  transition = update_transition_;
  const bool carried = update_carried_;
  restartUpdateTransition();
  update_taken_since_mark_ = true;
  return carried;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::restartUpdateTransition()
{
  update_transition_.setIdentity();
  update_pending_ = false;
  update_carried_ = true;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::markCovariance()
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
  marked_gauge_separated_ledger_gain_ = gauge_separated_ledger_gain_;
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::restoreCovariance()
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
  gauge_separated_ledger_gain_ = marked_gauge_separated_ledger_gain_;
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
    update_pending_ = true;
    update_carried_ = false;
    return;
  }
  update_transition_ = mark_update_transition_;
  update_pending_ = mark_update_pending_;
  update_carried_ = mark_update_carried_;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::LinearStepRecord
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::takeLinearSteps(
  cov & pre_transition,
  cov & pre_noise,
  CalibrationHistory & pre_theta,
  cov & post_transition,
  cov & post_noise,
  CalibrationHistory & post_theta,
  XiCross * pre_xi,
  XiCross * post_xi)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::LinearStepRecord
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::takeLinearSteps(cov & transition,
                                                                                            cov & noise)
{
  cov unused_pre_t;
  cov unused_pre_q;
  CalibrationHistory unused_pre_th;
  CalibrationHistory unused_post_th;
  return takeLinearSteps(unused_pre_t, unused_pre_q, unused_pre_th, transition, noise, unused_post_th);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
typename esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::LinearStepRecord
esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::takeLinearSteps(cov & transition,
                                                                                            cov & noise,
                                                                                            CalibrationHistory & theta,
                                                                                            XiCross * xi)
{
  cov unused_pre_t;
  cov unused_pre_q;
  CalibrationHistory unused_pre_th;
  return takeLinearSteps(unused_pre_t, unused_pre_q, unused_pre_th, transition, noise, theta, nullptr, xi);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::restartLinearSteps()
{
  steps_exact_ = true;
  lidar_closed_ = false;
  reset_live_decoupled_since_take_ = false;
  startPreLinearSteps();
  startPostLinearSteps();
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::change_x(state & input_state)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::change_P(const cov & input_cov)
{
  P_ = input_cov;
  steps_exact_ = false;
  breakUpdateTransition(true);
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::set_velocity(const vector3 & v)
{
  x_.vel = v;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::assign_velocity_with_covariance(
  const vector3 & vel_new, scalar_type sigma_v)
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::setConsiderRotation(
  int index, const matrix3 & keep)
{
  consider_rot_en_ = index >= 0 && index + 3 <= n && keep.allFinite();
  consider_rot_index_ = index;
  consider_rot_keep_ = keep;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::clearConsiderRotation()
{
  consider_rot_en_ = false;
}

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
ESEKFOM_NOINLINE void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::initBookkeeping()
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

template<typename state, int process_noise_dof, typename input, typename measurement, int measurement_noise_dof>
void esekf<state, process_noise_dof, input, measurement, measurement_noise_dof>::evaluate_dyn_share(
  state & x, dyn_share_datastruct<scalar_type> & data)
{
  if (h_dyn_share_context_ != nullptr) {
    h_dyn_share_context_(h_context_, x, data);
    return;
  }
  h_dyn_share(x, data);
}

#undef ESEKFOM_NOINLINE

}  // namespace esekfom

#endif  // ESEKFOM_DETAIL_ESEKFOM_IMPL_HPP
