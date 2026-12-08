#ifndef USE_IKFOM_H
#define USE_IKFOM_H

#include <IKFoM_toolkit/esekfom/esekfom.hpp>

#include "ikfom_esekf_extern.hpp"
#include "ikfom_types.hpp"

// The process noise is no per-sample covariance: the prediction integrates the IMU's continuous densities over
// each step (imu_exact_discretization.hpp, ImuProcess::predictStep).

using IkfomFlattedState = Eigen::Matrix<double, 24, 1>;
using IkfomProcessJacX = Eigen::Matrix<double, 24, 23>;
using IkfomProcessJacW = Eigen::Matrix<double, 24, 12>;

IkfomFlattedState get_f(state_ikfom & s, const input_ikfom & in);
IkfomProcessJacX df_dx(state_ikfom & s, const input_ikfom & in);
IkfomProcessJacW df_dw(state_ikfom & s, const input_ikfom & in);
vect3 SO3ToEuler(const SO3 & orient);

#endif
