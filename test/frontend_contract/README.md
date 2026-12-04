# Front-end contract fixtures

Inputs and goldens of the two contract fixtures of the legacy front-end node (laserMapping S0):

- `test/test_frontend_parameter_contract_node.cpp`: what the node does with its parameters: the declared
  defaults, the platform profiles (this package's own files and the parent repository's merged profiles), type
  errors, vector lengths, NaN and Inf, prior-map settings, the read-only descriptor, typed outputs with their
  configuration ID, two invalid values at once, the entry checks of the wheel measurement model, the keys of the
  normal-noise floor, the IMU initialisation's switches and the ground recovery, which are not parameters, and the
  wheel update with its variance topic. Per case it records the configuration
  (profile path and sha256, every override), whether construction returned or threw (type and text), what
  construction logged at INFO and above with the constructor's stage boundaries between those lines (`event.v1`),
  every declared parameter with type, value and descriptor as the node's parameter services report them, the
  outcome of fixed runtime set requests, and the configuration in effect when the constructor returned
  (`effective.v1`: every parameter's storage and the state derived from it, floating values as bit patterns).
- `test/test_frontend_pipeline_contract_node.cpp`: what the node does with a fixed input stream, through its real
  subscriptions, scan path and `/Odometry` publisher: the stage order the existing `FASTLIO_TEST_HOOKS` report,
  every scan's anchor record (outcome, state around the anchor step, pose covariance, anchor, recovery), the
  published odometry, the anchor and recovery trace and the input transaction, for bootstrap, matching, no match,
  invalid, repeated and empty scans, IMU commit, invalid, fatal and coverage gap, the input epoch, the anchor, the
  parked prior, the pin, scan holes and recovery, map resets, and the map worker with a delayed insertion. Every
  scenario also records the measurement Jacobian and residuals of each iteration (`h_matrix.v1`), the filter state
  and covariance after each lidar update (`filter_update.v1`) and the IMU samples an empty scan leaves queued
  (`imu_retain.v1`); the typed scenario records both typed outputs, field by field, with a fixed instance and a
  fixed repeat clock. The scenarios set `mapping.extrinsic_est_en` to true, which is off by default, so the recorded
  Jacobian keeps its extrinsic columns; `h_extrinsic_off` and `h_m20` set it false.
  The measurement scenarios (`h_*`, laserMapping S2) turn on the H-model branches the default configuration leaves
  off, each on a synthetic scene that reaches it (three tilted walls): the
  correspondence gate's innovation test (`h_gate_innov`) and nearest-neighbour bound (`h_gate_nn0`), the neighbour
  refresh gate's skip and the reuse of the cached planes (`h_nn_refresh`), online extrinsic estimation on and off
  (`h_extrinsic_on`, `h_extrinsic_off`), the correspondence dump (`h_dump`) and the H-model keys of the M20 profile
  with roll/pitch considered (`h_m20`). A scene of near ground with clutter has no golden:
  `GroundSceneRowsKeepTheirFittedNormals` checks on it, with the removed ground recovery's keys set, that no row
  takes the vertical normal that recovery imposed. Every scenario records each H-model call's correspondence
  selection (`h_select.v1`: the search decision, the gate count, a ground-row count that stays 0, and digests of the
  selection, the residuals and the rows, whose weights are all 1) and its exit (`h_exit.v1`: position information, the removed attitude hold's four fields
  (0), roll/pitch information and consideration, and the neutral `degeneracy_*` fields below); the dump scenario
  records its three files (`h_dump.v1`), which the test build writes to the scenario's result directory.

Lines whose first word is a `.v1` name (`event.v1`, `effective.v1`, `h_matrix.v1`, ...) were added to records
that existed before them; removing them gives each earlier record unchanged.

No floor conditions the rows. `h_exit.v1` keeps its `degeneracy_*` fields in their place at neutral values:
`degeneracy_engaged=0`, unit shares and weights, zero lambdas, `degeneracy_weighted_points=0` and
`degeneracy_weight_sum=0`. The correspondence dump keeps its columns: the last column of `corr_iter.csv` reads 0
and the `w` column of `corr_dump.csv` reads 1.

Each case is compared with its golden line for line, character for character. Doubles are written with 17
significant digits and NaN with its bit pattern; nothing is compared with a tolerance. Masked: the package's
source directory in recorded text (`<ROOT_DIR>/`), which differs between build machines; an effective text value
it masks is typed `string-masked` and its raw bytes stay in the case's receipt. The fixtures' headers list what is
not recorded and why. Each case's receipt (`test_results/fast_lio/frontend_contract/`) records the comparison's
result and the identity of the golden it used; a pipeline receipt also lists the branches the scenario reached
with their counts.

## Files

- `golden/parameter/<case>.golden`, `golden/pipeline/<scenario>.golden`: the goldens. The `# ` header lines name
  the fork commit, the architecture, the ROS distribution and the compile options a golden was generated with; the
  comparison reads them and compares the rest. The parameter `defaults` golden holds the whole parameter table
  and effective configuration; every other parameter golden holds only the lines of either that differ from it.
- `m20_laser_mapping.yaml`, `m20_bodyimu_laser_mapping.yaml`, `giant_hesai_fp_laser_mapping.yaml`: the front-end
  parameters of the parent repository's profiles that state their lidar's noise (`lidar_noise.*`), as the parent
  merges them; the fixture cannot read the parent repository. They are test inputs of the parameter fixture, not a
  contract on the parent's configuration. Each file is the `laser_mapping.yaml` of
  `python3 tools/offline_params.py --config-root config --profile <name> --out <dir>`, unchanged, run on the
  parent's tree as of the commit that takes this fork commit (its parent: LIO-SLAM
  `a4b4d3e7bf31ba25714c8d6e6759cccdf0871448`), from `config/fast_lio.base.yaml` (sha256
  `1b074019152315c05b127ec66f0cef3690b1cf878500b8593c6642546ad5804b`) and the profile's files:

  | profile | `fast_lio.yaml` sha256 | `interfaces.yaml` sha256 | merged file sha256 |
  | --- | --- | --- | --- |
  | `m20` | `0c0aa96bcd5885915a2be95a8ef4fcd162e26f356282c73d108beb47e860ab34` | `b2b6f1fa7b5f484979dfadd3aaa6e606503e3937c80f7406fb799c03888ee6a8` | `d86b72c7e9c76857572dd70ffc4d88152c12f43ff53a4a1d4977167708178d59` |
  | `m20_bodyimu` | `eeb30cda020e4c80cb20618b0328676c4823014451ab5ed982fdb73fec3dacec` | `1e8099ae8e137fe83143246eeb30aff1cf18c6b521c3f61ab07c8b07f9964249` | `40eb9a189f0bcbe4cc750eb895b7c35db90d1ddb7ee1581554c5972e86c2ca01` |
  | `giant_hesai_fp` | `8638e434308d8c9b9034b8a8a683575c4478834f68ab469ad932489a2d622dd0` | `76174f993739d5a34d9bcdeca4acebdb365b8b1204142a12ca6c942061750dc6` | `b169785be7dbce160818e77163b28d2c40d3d65d5af738d65320248271c7ef70` |

  The M20 file also takes the profile's calibration ledger (`fe_calibration_ledger.*`), which the same command
  reads from the parent's `calibration/` directory.
- `giant_allpoint_laser_mapping.yaml`, `giant_laser_mapping.yaml`: two merged profiles that state no lidar noise,
  kept as they were made by the same command at LIO-SLAM commit `849299d59cddebb94048e1d01bb308557d38d0f5` from
  `config/fast_lio.base.yaml` (sha256 `06304727793dc7e85e32c421a8b9b7fdf3cec9fc6ca0867da3c24af16a7aa644`) and
  `config/profiles/<name>/fast_lio.yaml`. The node refuses to start without the lidar's noise, so their cases, like
  those of this fork's own `config/giant.yaml` and `config/xsw_hesai.yaml`, add the node fixtures' values
  (`fixtureLidarNoiseForTest`).

  | profile | `fast_lio.yaml` sha256 | merged file sha256 |
  | --- | --- | --- |
  | `giant_allpoint` | `2868fa9a1907e198d2d1a8c6c6a145e2b3c2cf3887f5aa383dd6788002448257` | `f461a66ef3fb4c9b1f5d25f290af7cc84c4538171b1d4c462967dc215521d5ad` |
  | `giant` | `c4975a4893f08018a1576c4366cf68f4436616ab3a1cb0b7934093ab131dc0e1` | `3d988bbbf0b91116ccab783c14ea49fe1a0110c5ba8da88f0ecafc8dedd43311` |

## The goldens apply to x86_64 only

They are generated and compared on x86_64. On other architectures CMake registers the contract entries as skipped
and says so at configuration ("golden 只适用于 x86_64"); the executables, run there in comparison mode, fail with the
same statement instead of passing.

## Generating the goldens

The same executables generate them: `FASTLIO_CONTRACT_GOLDEN_OUT=<dir>` switches a run from comparison to
generation, and `FASTLIO_CONTRACT_SOURCE_SHA` names the fork commit it records. A generation run records every
case twice and writes a golden only when both records agree and every branch the scenario claims was reached.
Generate and compare with the same image and compile options. The goldens in this directory are generated with
those of the parent repository's cloud fast_lio job (`tools/cloud_build/inner_fastlio.sh`: Humble, Debug,
`-g1 -O1`, the options CI's FAST_LIO job compares with); from a workspace whose `src/` holds LIO-SLAM:

```sh
colcon build --packages-select fast_lio_interfaces fast_lio --executor sequential \
  --cmake-args -DCMAKE_BUILD_TYPE=Debug "-DCMAKE_CXX_FLAGS_DEBUG=-g1 -O1" "-DCMAKE_C_FLAGS_DEBUG=-g1 -O1" \
  -DBUILD_TESTING=ON
source install/setup.bash
out="$PWD/frontend_contract_out"
(cd build/fast_lio && \
  FASTLIO_CONTRACT_GOLDEN_OUT="$out" \
  FASTLIO_CONTRACT_SOURCE_SHA="$(git -C ../../src/LIO-SLAM/third_party/FAST_LIO rev-parse HEAD)" \
  ctest -R '^test_frontend_(parameter|pipeline)_contract_node' --output-on-failure)
cp "$out"/golden/parameter/*.golden src/LIO-SLAM/third_party/FAST_LIO/test/frontend_contract/golden/parameter/
cp "$out"/golden/pipeline/*.golden src/LIO-SLAM/third_party/FAST_LIO/test/frontend_contract/golden/pipeline/
```

`$out/receipts/` holds every case's receipt. Regenerate whenever the legacy node's behaviour changes on purpose or
a change adds records: generate from a commit that holds the code without the new goldens, the commit their headers
then name, and commit the goldens on their own after it. A commit that only moves code compares against them and
must reproduce every golden unchanged. Only goldens that gain records are replaced: the measurement records replaced
the pipeline goldens, and the parameter goldens keep the commit they were generated from.
