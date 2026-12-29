# TRAJ_Transformer_SocialTransformer

**PAI-SG Phase 11 `Social Transformer (agent-time attention)` - S-verification FAILED - challengers welcome**

> Trained and tested on KITTI labels (CC BY-NC-SA 3.0): **non-commercial use only**; the data are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| Social Transformer (agent-time attention) | `prediction.trajectory_forecast` | supervised | from_scratch, S budget | fail(below_min) | -0.000 | 0 / 5 |

## Method

Alternating attention over time inside an agent and over agents, learned future queries. Reference: constant velocity. The loss in the table is the training ADE in metres.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Attention over time and agents in the spirit of Yu et al., Spatio-temporal graph transformer networks for pedestrian trajectory prediction (STAR), ECCV 2020

## Results

Data: KITTI tracking training labels (label_02 + oxts), world frame, 5 Hz, observe 1.4 s, predict 2.4 s; split by sequence (test 0001 0006 0008 0010 0013 0016 0018); scored agents moved >= 0.5 m while observed.

Value: skill = 1 - ADE / ADE of constant velocity (one prediction per agent; higher is better, 0 = no gain).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `tr_socialtf` | -0.000 | 0.000 | 0.000 | 0.734 -> 0.283 | fail(below_min) |
| 778 | `tr_socialtf_s778` | -0.108 | 0.000 | 0.000 | 0.761 -> 0.260 | fail(below_min) |
| 779 | `tr_socialtf_s779` | -0.048 | 0.000 | 0.000 | 0.775 -> 0.243 | fail(below_min) |
| 780 | `tr_socialtf_s780` | -0.077 | 0.000 | 0.000 | 0.763 -> 0.252 | fail(below_min) |
| 781 | `tr_socialtf_s781` | -0.067 | 0.000 | 0.000 | 0.744 -> 0.262 | fail(below_min) |

All 5 finished seeds: mean -0.060, range -0.108 - -0.000 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| windows_train | 842 |
| windows_test | 331 |
| agents_test | 933 |
| ade_constant_velocity | 0.6354 |
| ade_standing | 7.8572 |
| fde_constant_velocity | 1.4456 |
| params | 186178 |
| ade | 0.6357 |
| fde | 1.431 |
| train_min | 1.2 |
| peak_vram_gb | 0.18 |

</details>

## Known failures - challengers welcome

**This method did not pass the S rule here (seed 777).** The failed runs are published as they are:

- seed 777 (`tr_socialtf`): fail(below_min) - -0.0004574016565332961 < 1e-06
- seed 778 (`tr_socialtf_s778`): fail(below_min) - -0.10811311028905135 < 1e-06
- seed 779 (`tr_socialtf_s779`): fail(below_min) - -0.04772164538895329 < 1e-06
- seed 780 (`tr_socialtf_s780`): fail(below_min) - -0.0774551920388098 < 1e-06
- seed 781 (`tr_socialtf_s781`): fail(below_min) - -0.06655109676493387 < 1e-06

If you can make it pass on the same data and budget, please open an Issue or a Pull Request with your change and the resulting `results/<run>/` files.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `tr_socialtf_model.pth` (0.8 MB), SHA-256 `a71a5ed832b145bd5010560d43344f220f82336d567939e8e2acc13e0c271fe2`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_traj.py --model socialtf --name tr_socialtf
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
