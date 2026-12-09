#define FASTLIO_ESEKF_IKFOM_INSTANTIATION_TU
#include <IKFoM_toolkit/esekfom/detail/esekfom_impl.hpp>

#include "ikfom_esekf_extern.hpp"

template class esekfom::esekf<state_ikfom, 12, input_ikfom>;

template esekfom::esekf<state_ikfom, 12, input_ikfom>::scalar_type
esekfom::esekf<state_ikfom, 12, input_ikfom>::optimalSplitGamma<1>(
  int,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitJac<1> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<1> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<1> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitPersistent<1> *,
  double) const;

template esekfom::esekf<state_ikfom, 12, input_ikfom>::scalar_type
esekfom::esekf<state_ikfom, 12, input_ikfom>::optimalSplitGamma<2>(
  int,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitJac<2> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<2> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<2> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitPersistent<2> *,
  double) const;

template esekfom::esekf<state_ikfom, 12, input_ikfom>::scalar_type
esekfom::esekf<state_ikfom, 12, input_ikfom>::optimalSplitGamma<3>(
  int,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitJac<3> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<3> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<3> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitPersistent<3> *,
  double) const;

template esekfom::esekf<state_ikfom, 12, input_ikfom>::scalar_type
esekfom::esekf<state_ikfom, 12, input_ikfom>::optimalSplitGamma<5>(
  int,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitJac<5> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<5> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<5> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitPersistent<5> *,
  double) const;

template bool esekfom::esekf<state_ikfom, 12, input_ikfom>::update_split<1>(
  int,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitJac<1> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitVec<1> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<1> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::LinearUpdateStep<1> &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics *,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitPersistent<1> *,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<1> *,
  double,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<1> *);

template bool esekfom::esekf<state_ikfom, 12, input_ikfom>::update_split<2>(
  int,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitJac<2> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitVec<2> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<2> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::LinearUpdateStep<2> &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics *,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitPersistent<2> *,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<2> *,
  double,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<2> *);

template bool esekfom::esekf<state_ikfom, 12, input_ikfom>::update_split<3>(
  int,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitJac<3> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitVec<3> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<3> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::LinearUpdateStep<3> &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics *,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitPersistent<3> *,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<3> *,
  double,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<3> *);

template bool esekfom::esekf<state_ikfom, 12, input_ikfom>::update_split<5>(
  int,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitJac<5> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitVec<5> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<5> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::LinearUpdateStep<5> &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics *,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitPersistent<5> *,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<5> *,
  double,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::SplitNoise<5> *);

template void esekfom::esekf<state_ikfom, 12, input_ikfom>::solve_clustered_gain_impl<6>(
  const lio_slam_core::HitKeyframePrior &,
  const lio_slam_core::SaturatedLidarNormalEquations<6> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  const Eigen::Matrix<state_ikfom::scalar, 3, 3> *,
  lio_slam_core::CollectiveSkfUpdate<6, state_ikfom::DOF> &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::vectorized_state &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics *);

template void esekfom::esekf<state_ikfom, 12, input_ikfom>::solve_clustered_gain_impl<12>(
  const lio_slam_core::HitKeyframePrior &,
  const lio_slam_core::SaturatedLidarNormalEquations<12> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  const Eigen::Matrix<state_ikfom::scalar, 3, 3> *,
  lio_slam_core::CollectiveSkfUpdate<12, state_ikfom::DOF> &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::vectorized_state &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics *);

template void esekfom::esekf<state_ikfom, 12, input_ikfom>::take_clustered_gain<6>(
  const lio_slam_core::CollectiveSkfUpdate<6, state_ikfom::DOF> &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::vectorized_state &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics *);

template void esekfom::esekf<state_ikfom, 12, input_ikfom>::take_clustered_gain<12>(
  const lio_slam_core::CollectiveSkfUpdate<12, state_ikfom::DOF> &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::vectorized_state &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  esekfom::esekf<state_ikfom, 12, input_ikfom>::UpdateDiagnostics *);

template void esekfom::esekf<state_ikfom, 12, input_ikfom>::close_clustered_step<6>(
  const esekfom::dyn_share_datastruct<state_ikfom::scalar> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  lio_slam_core::CollectiveSkfUpdate<6, state_ikfom::DOF> &);

template void esekfom::esekf<state_ikfom, 12, input_ikfom>::close_clustered_step<12>(
  const esekfom::dyn_share_datastruct<state_ikfom::scalar> &,
  const esekfom::esekf<state_ikfom, 12, input_ikfom>::cov &,
  lio_slam_core::CollectiveSkfUpdate<12, state_ikfom::DOF> &);
