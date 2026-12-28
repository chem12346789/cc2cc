# cc2cc

cc2cc is a PyTorch + PySCF workflow for learning and evaluating DFT-inspired correction models for molecular energetics.

## Repository layout

- `cc2cc/`: core model and training code.
- `data/`: cached DFT and benchmark data.
- `configs/`: dataset and job configuration JSON files.
- `checkpoints/`: saved model checkpoints.
- `validate/`, `validate_hkqai/`, `validate_hkqai_done/`: validation outputs and comparison tables.
- `scripts/test/`: Slurm evaluation and benchmark jobs.
- `scripts/train/`: training launch scripts.
- `scripts/work/`: operational helper scripts.
- `notebooks/`: exploratory analysis notebooks.
- `manuscript/`: manuscript and LaTeX sources.
- `docs/`: architecture notes and project docs, including the [training log summary](docs/training_summary.md) (also referred to as `training.md`).

## Installing PyTorch

Use the Python interpreter of the environment you want to modify:

```bash
python scripts/install_torch.py --dry-run
python scripts/install_torch.py
python -m pip install -r requirements.txt
```

The installer pins torch 2.8.0, torchvision 0.23.0, and torchaudio 2.8.0,
using the official CPU, CUDA 12.6, or CUDA 12.8 index. It installs only this
stack and its dependencies, before the remaining project requirements.
It supports Linux/Windows x86_64 with Python 3.9 through 3.13.
Automatic selection reads `CUDA Version` from the standard `nvidia-smi` output:
>= 12.8 selects cu128, and 12.6 through 12.7 selects cu126. Lower versions
cause an error. This field describes driver CUDA support, not the installed
system CUDA Toolkit. GPU compute capabilities are queried separately.
Automatic GPU support is limited to compute capabilities 7.5 through 12.0;
Blackwell GPUs require cu128. Unsupported hardware, old drivers, and failed
queries cause an error rather than a silent CPU fallback.

Without `nvidia-smi`, CPU is explicitly selected. On GPU-less login nodes,
select for the intended compute node instead:

```bash
python scripts/install_torch.py --backend cu128 --dry-run
python scripts/install_torch.py --backend cu128
```

`--backend cpu`, `cu126`, or `cu128` bypasses GPU detection; the caller must
verify target hardware compatibility. `--dry-run` only prints the selection
and install command: it does not invoke pip, download packages, or initialize
CUDA. Driver probing does not account for GPU visibility masks or validate
CUDA kernels; test the installed stack on the actual compute node.

## Common-first nested training splits

The following configs retain the [mol1_add](configs/mol1_add.json) baseline
and progressively add eligible `molecule2-W4_11` systems:

| Config | Added systems | Unique training systems |
| --- | ---: | ---: |
| [mol2_add_ex1.json](configs/mol2_add_ex1.json) | 0 | 77 |
| [mol2_add_ex2.json](configs/mol2_add_ex2.json) | 8 | 85 |
| [mol2_add_ex3.json](configs/mol2_add_ex3.json) | 16 | 93 |
| [mol2_add_ex4.json](configs/mol2_add_ex4.json) | 32 | 109 |
| [mol2_add_exf.json](configs/mol2_add_exf.json) | 54 | 131 |

The curated order starts with nitrogen, oxygen, carbon monoxide, acetylene,
ethylene, ethane, formaldehyde, and methanol, then broadens to other molecules
and reactive species. "Common-first" denotes chemical familiarity, not measured
abundance or numerical difficulty. Each addition list is a prefix of the full
list in `mol2_add_exf.json`; it controls membership, not training order.
The loader still sorts identifiers and shuffles training samples.
All five configs preserve the validation entries and five training exclusions
from [mol2_ex_add](configs/mol2_ex_add.json). The first and last splits match the
effective training membership of `mol1_add` and `mol2_ex_add`, respectively.
Counts are before single-atom repetition and any missing-data skips.
Select a config with `--split_config mol2_add_ex2.json`, for example.
Use the same three training seeds across all five splits; seed and atomic
weighting settings remain training arguments, not fields in these configs.
This ladder measures common-first augmentation, not random-subset scaling.

### Atom-only to molecule-addition comparison

The [mol1_0](configs/mol1_0.json) control contains the same 55 atomic
systems as the atomic portion of [mol1_add](configs/mol1_add.json), but no
multi-atom training systems. The following nested configs add the same
common-first W4-11 molecules to that `mol1_add` baseline:

| Config | Extra W4-11 systems | Unique training systems |
| --- | ---: | ---: |
| [mol1_0.json](configs/mol1_0.json) | 0; atomic-only | 55 |
| [mol1_add.json](configs/mol1_add.json) | 0; baseline | 77 |
| [mol1_add1.json](configs/mol1_add1.json) | 8 | 85 |
| [mol1_add2.json](configs/mol1_add2.json) | 16 | 93 |
| [mol1_add3.json](configs/mol1_add3.json) | 32 | 109 |
| [mol1_add4.json](configs/mol1_add4.json) | 54 | 131 |

Use paired seed 1 for an initial comparison and set `EPOCH=2400`; compare the
saved epoch-2395 checkpoints. For example:

```bash
SEED=1 EPOCH=2400 SPLIT_CONFIG=mol1_0.json CUDA_VISIBLE_DEVICES=0 bash scripts/train/train_direct.bash
SEED=1 EPOCH=2400 SPLIT_CONFIG=mol1_add.json CUDA_VISIBLE_DEVICES=1 bash scripts/train/train_direct.bash
```

Run the other split configs the same way, using a distinct `CUDA_VISIBLE_DEVICES`
for each concurrent job. The launcher defaults to `EPOCH=10250` when it is not
overridden. Match model, loss, optimizer, atomic weighting, and checkpoint
selection across runs. One seed gives an initial comparison, not a robust
scaling-law estimate; repeat the entire ladder with additional paired seeds.

For [train_direct.bash](scripts/train/train_direct.bash), edit `SEED`,
`SPLIT_CONFIG`, and `CUDA_VISIBLE_DEVICES` in the top-level run-selection
section, or override them when launching:

```bash
SEED=0 SPLIT_CONFIG=mol2_add_ex2.json CUDA_VISIBLE_DEVICES=0 bash scripts/train/train_direct.bash
```

Defaults remain seed 1, `mol1_add.json`, and GPU 7. Select one GPU index (0-7).
The launcher logs all three selections. These overrides do not change epochs,
atomic weighting, or the single-GPU process count.

For direct training and fine-tuning, set `PYTHON_BIN` and `TORCHRUN_PATH` in
`scripts/cluster.local.sh` to the Python and `torchrun` executables from the
same environment. Keep launcher flags out of `TORCHRUN_PATH`. The GPU check
uses `PYTHON_BIN`. Direct training uses `GPU_NUMA_NODE_MAP` for NUMA binding;
leave it empty to disable binding. Configure optional `TMPDIR`, `PYTHONPATH`,
and `LD_LIBRARY_PATH` overrides in the same file.

By default, the direct launcher takes a per-GPU lock and waits for the GPU
to be idle. To skip both waits for one run, use
`bash scripts/train/train_direct.bash --nolock`. Concurrent runs share GPU memory.

The launcher writes standard output to `log/train-<PID>.log` and standard error
to `log/train-<PID>.err`, using the launcher PID printed at startup. It logs
when it acquires the per-GPU lock, before checking GPU activity. The lock file
can remain after the process exits; its presence does not mean the lock is held.

Rank zero logs `[train-profile]` for up to four evenly spaced training steps
at epoch 0 and every `eval_step` epochs. Set `DFT2CC_PROFILE_TRAIN=0` to disable.
Compare matching sample names across runs. Times are in milliseconds: `host_*`
measures wall time (including waits), and `cuda_*` measures elapsed stream time
between events, including any idle gaps, not pure kernel time. These overlap;
do not add them. `fetch` includes data loading and pinning, `transfer` stages
the input batch, `loss` includes forward and force calculations, and `update`
includes gradient clipping, optimizer and scheduler steps, and gradient clearing.
CUDA timings are read at epoch end, not inside the step loop.

For a short single-GPU diagnostic, set `DFT2CC_PROFILE_TRAIN=2` and `EPOCH=0`.
In addition to the normal samples, PyTorch prints `[backward-profile]` operator
tables for the largest grid in each group (single atoms and molecules), once
per group on the first training epoch. Traced steps are excluded from the
ordinary timings because tracing adds overhead. `[backward-flops]` reports
shape-based FLOP estimates for `bmm`, `mm`, and `addmm` and their effective
TFLOP/s using each operator's self CUDA time, not whole-step throughput.
`[backward-bmm]` groups the call count and self CUDA time by operand shapes.
No trace files are written.

Set `MODEL=vv10` to train
[transformer+dense_mix_e3nn_4_vv10.py](cc2cc/utils/model/transformer+dense_mix_e3nn_4_vv10.py)
with the launcher's existing `dft_post_vv10` input and float64 precision:

```bash
CUDA_VISIBLE_DEVICES=6 SEED=1 EPOCH=2400 SPLIT_CONFIG=mol2_add_ex1.json MODEL='vv10' bash scripts/train/train_direct.bash
```

Set `MODEL=gate` to train
[transformer+dense_mix_e3nn_4_gate.py](cc2cc/utils/model/transformer+dense_mix_e3nn_4_gate.py).
All e3nn models project their input tensor products onto a channel basis and
reuse the resulting linear maps across grid points. This avoids per-grid
batched outer products in backward. Checkpoint keys are unchanged, but the
different summation order can change floating-point rounding.
`MODEL` also accepts a full model module name without `.py`; when unset, it
defaults to `transformer+dense_mix_e3nn_4_correct`.

### Live training wish list

Copy `scripts/wishlist/wishlist.md.example` to `scripts/wishlist/wishlist.md`
(gitignored) and append one job per Markdown table row, in FIFO order.
`## Train Jobs` columns are `id`, `rho`, `split` (filename in `configs/`),
`seed`, `epoch`, and optional `test` (default `scf-vv10`: `none`, or
comma-separated modes from `scf`, `scf-vv10`, `post-scf`; always runs
`gmtkn55-diet100`). `## Test Jobs` accepts standalone evaluation rows with
columns `id`, `run`, `epoch` (integer or `latest`), `dataset`
(`gmtkn55-diet100` or `gmtkn55`), and optional `mode` (default `scf-vv10`).
IDs must be unique across both tables. Blank lines, non-table lines, and fenced
code blocks are ignored. For example:

```markdown
## Train Jobs

| id | rho | split | seed | epoch | test |
| --- | --- | --- | --- | --- | --- |
| ex4-zmp-seed2 | zmp | mol2_add_ex4.json | 2 | 2400 | scf-vv10 |

## Test Jobs

| id | run | epoch | dataset | mode |
| --- | --- | --- | --- | --- |
| eval-3012888-full | atom-3012888 | 2395 | gmtkn55 | scf-vv10 |
```

Preview with `bash scripts/wishlist/wishlist.bash`. Add `--run` to keep
the dispatcher running in the foreground, including when the list is empty.
It rereads the list every 60 seconds and starts at most one task per poll
(pending tests before new training), leaving the last idle GPU free only when
taking another would exceed 4 GPUs for the current user
(priority: 0, 6, 2, 3, 4, 7, 5, 1).
Training uses `transformer+dense_mix_e3nn_4_correct` with ZMP response and OV
losses disabled.
When a training run completes (`DONE` in `log/train-<PID>.log` with a saved
checkpoint), each requested DIET100 mode runs at epoch `2395` when saved
(falling back to the latest checkpoint) via `direct_run_per_gpu.py` on
an idle GPU, followed by `collect_info.py` logging to
`log/basis_def2-QZVP(D)/gmtkn-diet100-def2/` (or `gmtkn-def2/` for full
`gmtkn55` test-only jobs). Successful tests are automatically appended to the
matching `scripts/calculator/calculator*.bash` script.
Malformed or duplicate entries pause dispatch until corrected.

Each `log/wishlist/<ID>.run` records the new run ID and GPU before launch;
each `log/wishlist/<ID>.test.<mode>` records the dispatched test run.
Keep these receipts across restarts. Check `log/train-<PID>.log`,
`log/train-<PID>.err`, and `log/wishlist/test-<ID>-<mode>.log` before retrying
a failed job with a new ID.
To cancel a pending task, remove or comment out its row (`<!-- ... -->` or
`#`). Stopping the dispatcher (`log/wishlist/dispatcher.pid`) does not stop
launched training or tests.

#### Localhost multi-host orchestrator (`wishlist.py`)

To dispatch across `dgx1`, `dgx2`, `h200`, `hkqai` (Slurm), and
`data_generation` (CPU) from an Ubuntu localhost over passwordless OpenSSH,
copy `scripts/wishlist/wishlist.hosts.json.example` to
`scripts/wishlist/wishlist.hosts.json` and `scripts/wishlist/wishlist.md.example`
to `scripts/wishlist/wishlist.md` (both gitignored), then preview with
`python3 scripts/wishlist/wishlist.py` or run with `--run`.
`hosts` accepts comma-separated names (`dgx1,dgx2` selects the first eligible
host; `dgx1` pins). Direct-GPU hosts enforce per-host `fair_share_gpus`
(default `4` on `dgx1`/`dgx2`, `3` on `h200`; taking another GPU past
`fair_share_gpus` leaves 1 idle GPU free) and hard cap `max_gpus` (`6`).
Pre-launch runs `git pull --ff-only` (skipping the host on dirty/diverged
trees and retrying next poll); completed remote tests targeted-rsync their
checkpoint, validation CSVs, and logs to `central_host` (`dgx1`) and register
in its matching `scripts/calculator/calculator*.bash`.
Use `python3 scripts/wishlist/wishlist.py --migrate-from dgx1` to import
existing `log/wishlist/` receipts and `wishlist.md` rows before stopping
`dgx1`'s local `wishlist.bash` daemon.

## Typical workflow

1. Generate or load grid data with the Python entry points in the repo root.
2. Train a model with a script in `scripts/train/`.
3. Validate or benchmark with scripts in `scripts/test/`.
4. Inspect outputs in `validate*` and `checkpoints/`.

Direct calls to `cc()` select restricted CCSD(T) by default; pass
`unrestricted=True` for unrestricted CCSD(T), including when `mol.spin == 0`.
Restricted CCSD(T) requires `mol.spin == 0`. `gen_data.py` passes
`unrestricted=False` for zero spin and `True` otherwise.
`gen_data.py` loads cached training data and passes it to `cc(cached_data=...)`;
`cc()` itself does not load archives or handle continuation flags.
Output filenames do not include the method, so restricted and unrestricted
runs share archive names.
Training-data generation computes B3LYP and VV10 before the CC reference,
so a VV10 failure stops the run before the more expensive CC calculation.
After CC succeeds, it atomically caches the non-ZMP CC/DFT/VV10 data in
`data_<name>.npz` with `zmp_complete=false` before starting ZMP.
If ZMP fails, this archive remains usable for B3LYP DFT training
(`--baseline b3lyp --rho_input dft`); it must not be used for ZMP training yet.
Only successful completion of all ZMP labels and response sidecars replaces the
archive with `zmp_complete=true`. If both density metrics worsen beyond their
best values, ZMP warns and returns the previous stage; if the allowed range is
exhausted, it returns the last stage. The final density-error check warns on
failure but does not prevent completion.
`python -m scripts.gen_check --train` repeats the ZMP-to-CC electron-density
check on the saved grid, using the saved B3LYP density and the same tolerances
as generation. It reports outliers without rerunning ZMP or CC.
The checker shows progress on terminal stderr and prints outlier and summary
tables to stdout.
At CLI startup, it keeps the current interpreter when NumPy, PySCF, and PyTorch
are available; otherwise it locates `envs/pyscf/bin/python3` relative to
`CONDA_EXE` or `conda` on `PATH` and restarts automatically. Set `PYTHON_BIN`
to explicitly select another interpreter.
For B3LYP training, `--if_continue true` skips data generation.
`--if_continue true --if_eval 1` loads the existing evaluation archive in
`gen_data.py` and refreshes its SCF-VV10 density, energy, and features starting
from the saved B3LYP density. It preserves the CC and other reference fields.
The archive must match the original molecule, spin treatment, and grid.
With `--if_continue false`, a training run skips completed ZMP archives and reuses
an incomplete CC/DFT archive to finish ZMP. Archives without `zmp_complete` are
treated as incomplete. If no archive exists, it generates the HF, CC, and DFT
references first. To regenerate a completed archive, including with different
optional ZMP outputs, move it and its sidecars to a backup directory first; all
references are then recomputed.

### CC archive fields

HF, CC, and DFT helpers each return their own reference-data dictionary; the
mode-specific generator merges them before saving the archive.

Both evaluation and training archives contain:

- Molecule and grid: `mol`, `charge`, `spin`, `unrestricted`, `coords`, `weights`,
  `grid_atom_indices`.
- Reference data: `e_hf`, `e_cc`, `e_dft`, `e_dft_d3bj`, `dm1_hf`, `dm1_dft`,
  `energy_train`, `rho_cube_dft`.
- VV10: `exc_scf_vv10_grid`, `e_scf_vv10`, `dm1_scf_vv10`,
  `rho_cube_scf_vv10`, `exc_post_vv10_grid`, `e_post_vv10`.

Training archives additionally contain:

- CC density: `dm1_cc` (not calculated in evaluation mode).
- CC grids: `exc_cc_grids`, `hatree_cc_grids`, `kin_cc_grids`, `kinl_cc_grids`,
  `nuc_cc_grids`, `ecp_cc_grids`, `tol_cc_grids`.
- HF grids: `exc_k_hf_grids`, `hatree_hf_grids`, `kin_hf_grids`,
  `kinl_hf_grids`, `nuc_hf_grids`, `ecp_hf_grids`.
- DFT grids: `exc_dft_grids`, `exc_k_dft_grids`, `hatree_dft_grids`,
  `kin_dft_grids`, `kinl_dft_grids`, `nuc_dft_grids`, `ecp_dft_grids`,
  `tol_dft_grids`, `tol_delta_grids`.
- DFT derivatives: `grad2force`, `grid_weight_response`, `grad_hf`, `grad_cc`,
  `grad_dft`, `grad_dft_d3bj`, `grad_cc_train`.
- SCF-VV10: `grad_scf_vv10`, `grad2force_scf_vv10`,
  `grid_weight_response_scf_vv10`, and DFT energy-density components with
  `dft` replaced by `scf_vv10`. `tol_scf_vv10_grids` includes the VV10 term.
- Post-DFT VV10: `grad_post_vv10`, the B3LYP gradient plus the explicit
  fixed-density VV10 gradient; it excludes VV10 orbital response.
- After ZMP completion: `zmp_complete`, `e_zmp`, `dm1_zmp`, `grad_zmp`,
  `exc_zmp_grids`, `exc_k_zmp_grids`, `hatree_zmp_grids`, `kin_zmp_grids`,
  `kinl_zmp_grids`, `nuc_zmp_grids`, `ecp_zmp_grids`, `tol_zmp_grids`,
  `tol_delta_zmp_grids`, `rho_cube_zmp`, `grad2force_zmp`,
  `grid_weight_response_zmp`, `exc_post_vv10_grid_zmp`, `e_post_vv10_zmp`,
  `grad_post_vv10_zmp`.

If ZMP constraint metadata, feature Jacobians, or observable response is
enabled, completed training archives also contain:

- `zmp_constraint_version`, `zmp_constraint_mol`, `zmp_constraint_overlap`,
  `zmp_constraint_dm`, `zmp_constraint_fock`, `zmp_constraint_mo_coeff`,
  `zmp_constraint_mo_occ`, `zmp_constraint_mo_energy`, `zmp_constraint_coords`,
  `zmp_constraint_weights`, `zmp_constraint_grid_level`,
  `zmp_constraint_cube_type`, `zmp_constraint_cube_size`,
  `zmp_constraint_edge_len`, `zmp_constraint_input_level`,
  `zmp_constraint_baseline_xc`, `zmp_constraint_baseline_density_fit`,
  `zmp_constraint_baseline_vv10`, `zmp_constraint_baseline_auxmol`,
  `zmp_constraint_baseline_grid_coords`, `zmp_constraint_baseline_grid_weights`,
  `zmp_constraint_jacobian_convention`, `zmp_fock_ov_s{spin}`, `zmp_gap_s{spin}`.
- With observable response: `zmp_observable_labels`, `zmp_observable_operators`,
  `zmp_observable_nuclear`, `zmp_observable_reference`, `zmp_observable_target`,
  `zmp_response_gap_floor`, `zmp_response_projection_rcond`,
  `zmp_response_model`, `zmp_response_origin_bohr`,
  `zmp_response_gaussian_width_bohr`, `zmp_potential_ov_s{spin}`,
  `zmp_baseline_potential_coeff_s{spin}`, `zmp_observable_response_s{spin}`.
- With an explicit legacy Jacobian export: `zmp_feature_ov_file_s{spin}`.

Here `{spin}` is `0` for restricted data and `0` or `1` for unrestricted data;
legacy file fields name separate sidecars. The incomplete training cache contains
`zmp_complete=false` and may include B3LYP VV10 labels if their calculation
succeeded, but not the ZMP or constraint fields added during completion.
Its `energy_train` uses the DFT reference; completed training data uses the ZMP
reference instead.
Both dataset loaders skip archives marked `zmp_complete=false` when training
with `--rho_input zmp` or `zmp_vv10`, reporting the molecule and reason in verbose
output. DFT training and evaluation are unaffected; legacy archives without this
flag retain their existing loading behavior. If no usable molecules remain,
loading raises an explicit error.

The shared OV and observable-response sidecar is stored in the dataset's
`zmp_sidecars/` subdirectory; archives remain at the dataset root.
`scripts/work/sync.sh` includes `zmp_sidecars/` and any legacy sidecars at the
dataset root in grid pulls, pushes, and backups. H200 syncs validation results,
training logs, and checkpoints, but never sends or receives `data/` through
this script. When run locally outside SSH, the script pulls grids from
`dgx1`, `hkqai`, and `data_generation` into
`~/workspace/2025.1/data/grids_dft/`. It skips newer destination files and
does not delete files. To rebuild missing sidecars locally:

```bash
python -m scripts.gen_zmp_sidecars --compact-feature-ov data/grids_dft/data_<name>.npz
python -m scripts.gen_check --train --check-zmp-response --check-zmp-ov
```

The rebuild command accepts multiple archive paths and uses the saved grid,
molecule, and density without HF/CC/DFT SCF or ZMP inversion.
It preserves NPZ archives and existing sidecars, including files used by running
jobs. On `user-MZ73-LM1-000`, `dgxa100svr01`, `dgxa100svr02`, or `manage`,
`scripts/gen_data/gen_zmp_sidecars_direct.bash` writes only one compact
`data_<name>_ov_chain_v1.npy` per archive, with a small matching `.json`
that records the reference fingerprint. Filenames contain no random IDs or
hashes. Both files must be kept together; a changed reference is rejected
instead of silently reusing stale derivatives. Both `--if_zmp_ov true` and
`--if_zmp_response true` use it and recompute orbital values in bounded
tiles. Observable-response training then projects the same OV correction
onto the potential basis saved in the NPZ. Neither loss needs
`*_feature_ov_s*.npy` or `*_potential_feature_s*.npy` files.
For legacy consumers, omit `--compact-feature-ov` to rebuild filenames
recorded in older archives. New references record observable-response
metadata by default, without saving either legacy file type. Use
`--zmp_constraint_metadata true` when generating OV metadata without
observable response, or `--zmp_feature_ov true` only for an explicit
legacy dense export.
Missing response/OV metadata still requires
`gen_data.py --if_continue true` backfill.
For that backfill, use `--zmp_response_vv10 false` for `rho_input=zmp` and `true`
for `zmp_vv10`; local reconstruction retains the saved baseline unchanged.

Sidecar reconstruction is CPU-only. To launch locally without GPU discovery or
GPU resource checks (one 24-thread task at a time):

```bash
GEN_CONFIG=gen_mol2.json python scripts/direct_run_per_gpu.py \
  --script gen_data/gen_zmp_sidecars_direct.bash \
  --cpu --array-concurrency 1 --cpus-per-task 24
```

If `GEN_CONFIG` is unset or empty, the launcher uses `gen_mol1_error.json`.

On `dgxa100svr01` and `dgxa100svr02`, the sidecar launcher uses
`numactl --cpunodebind` and `--preferred`. Set `NUMA_NODE` to select a node;
the default `+0` means the first allowed NUMA node, shared by concurrent tasks.
Binding failures abort the job. Other supported hosts run without this binding.

Enable the full occupied-virtual loss in the direct training launcher after
building compact chains for every system in the training split. For example,
the six-system `gen_mol1_error.json` split with saved VV10 baselines uses:

```bash
IF_ZMP_OV=1 RHO_INPUT=zmp_vv10 SPLIT_CONFIG=gen_mol1_error.json \
  bash scripts/train/train_direct.bash
```

For chains with a baseline without VV10, use `RHO_INPUT=zmp`. Do not use
`MODEL=vv10` with the full OV loss. The loss is off by default; override
`LOSS_MULTIPLIER_ZMP_OV` (default 1) or `ZMP_OV_BLOCK_SIZE` (default 256 centers)
as needed. Evaluation systems do not require chains.

With CUDA and GPU4PySCF installed, add `ZMP_OV_AO_BACKEND=gpu4pyscf` (or pass
`--zmp_ov_ao_backend gpu4pyscf` directly to `train.py`) to evaluate AO tiles
on the GPU for both ZMP losses, including backward. It calls
`libgdft.GDFTeval_gto` directly and reuses its coordinate and AO buffers; the
sorted orbital coefficients are prepared once per active system evaluation.
The default is CPU PySCF. This option does not change the compact sidecars or
loss definitions.

Match `DFT2CC_EDGE_SIZE` and `DFT2CC_EDGE_LEN` to the source dataset, and select the
matching generation config when checking. Rebuilding can require substantial
disk space and CPU time; run it explicitly on the destination, not alongside
an active writer for the same archive.

The default VV10 path calls `get_scf_vv10_data()` for self-consistent B3LYP+VV10.
It uses exact Coulomb/exchange integrals, tight SCF tolerances, and the supplied
grid for both XC and VV10. Energy densities, input features, and force mappings
are generated from `dm1_scf_vv10`; the VV10 grid integral is checked against
PySCF on that density and grid. Training uses `e_scf_vv10`, the complete
`tol_scf_vv10_grids`, and `grad_scf_vv10` (Hartree/Bohr, with moving-grid response).
Evaluation skips energy-density components and gradient labels.
`--rho_input dft_scf_vv10` uses these SCF-VV10 fields; `zmp_vv10` evaluation
also uses the SCF-VV10 reference. `--rho_input dft_post_vv10` instead uses
`rho_cube_dft` and the post-DFT VV10 energy and gradient. Its energy-density
target subtracts `exc_post_vv10_grid` from the DFT target for standard models.
For models declaring `requires_vv10_input`, VV10 is an input feature only:
energy, grid, and force targets subtract the DFT/ZMP baseline without a VV10
correction. For `dft_scf_vv10`, the baseline is evaluated at the SCF-VV10
density with its VV10 contribution removed. The loader retains VV10 as an
input feature. The two options replace `dft_vv10`. Regenerate existing archives
before using them: completing an incomplete training archive refreshes both
sets of VV10 fields, and evaluation archives must also contain the post-DFT
fields. Evaluation omits post-DFT gradients.
The `"_zmp"` suffix remains a post-DFT correction at the fixed ZMP density,
including `grad_post_vv10_zmp`; it does not run SCF-VV10 or finite differences.
The explicit post-DFT helper remains available for separate comparisons.

VV10-input models cache newly evaluated input values and requested nuclear or
projected-response derivatives in `DATA_PATH/vv10_inputs/*.npy` on first load.
Subsequent loads reuse them without repeating the nonlocal calculation.
Cache filenames fingerprint the molecule/basis, density, grid, derivative
directions, VV10 parameters, and PySCF version; changed inputs get a new cache.
The filename does not depend on PySCF's internal basis table order, so local
workers and training can reuse each other's caches. Older `v1` keys are not
reused.
The source NPZ archives are unchanged. The cache directory must be writable on
a cache miss; the first load can still be expensive.

Precompute the same caches before training with the local CPU array runner.
From the repository root:

```bash
GEN_CONFIG=mol1_add.json python scripts/direct_run_per_gpu.py \
  --script gen_data/gen_vv10_inputs_direct.bash --cpu --array-concurrency 1
```

The runner launches the Bash script in the background by default and links
its per-task logs. Use `--foreground` to stay attached or `--dry-run` to preview
the plan. Array overrides must be contiguous and start at zero (e.g. `--array 0-2`).
To submit to Slurm instead:

```bash
GEN_CONFIG=mol1_add.json sbatch scripts/gen_data/gen_vv10_inputs_direct.bash
```

Match `RHO_INPUT`, `IF_GRAD`, `IF_ZMP_RESPONSE`, and the grid settings to
training. Missing reference archives are reported and skipped, including in
`--check` mode. For ZMP response, build the compact ZMP sidecars first. To
process just one molecule or check the result without writing:

```bash
bash scripts/gen_data/gen_vv10_inputs_direct.bash --molecules ADDON-Ge
bash scripts/gen_data/gen_vv10_inputs_direct.bash --molecules ADDON-Ge --check
```

### PBE baseline supplements

PBE data generation is incomplete. `DataBase` and `DataBaseVV10` currently
raise `NotImplementedError` for `--baseline pbe`; do not use the PBE generation
or training instructions below until that support is completed. The details
below document the intended supplement layout, not a supported workflow.

The planned generator will retain the original dataset, basis, grid level, and
generation configuration. It is intended to write PBE data to a separate
`data_<name>_pbe.npz` archive without modifying the original archive or rerunning
CC or ZMP inversion.
PBE-specific quantities use the same DFT and ZMP field names as the original
archive. Supplements generated with earlier PBE-prefixed fields must be
regenerated.

The planned supplement is intended to contain self-consistent PBE energies,
densities, input features, energy-density labels and gradients. Training-data
generation also evaluates PBE at the **saved ZMP density**, with PBE-specific
energy/grid/gradient targets and optional response data. Shared CC references
and ZMP input features remain in the original archive, identified by
`source_archive`. Evaluation mode writes only the self-consistent PBE energy,
density, features and reference metadata.

ZMP constraint flags retain their normal defaults. Full OV Jacobians are
exported only with `--zmp_feature_ov true`; `--zmp_observable_response false`
disables observable-response metadata. Response gaps and projections are
recomputed from the PBE Fock, not copied from B3LYP. PBE supplements currently
exclude VV10.

PBE baseline training is unavailable until PBE data generation is completed.

PBE checkpoints support `--test_mode post-pbe` (fixed PBE density),
`post-pbe-nl` (fixed PBE density plus post-SCF VV10),
`post-pbe-vv10` (self-consistent PBE-VV10 reference density), and
`post-pbe-d3` (fixed PBE density with default PBE-D3BJ parameters).
Post-SCF modes are energy-only. Mode names select the reference density;
the checkpoint still selects the model energy baseline. PBE reference densities
and energies use separate fields in the test cache, leaving B3LYP fields intact.
Use `--baseline pbe-vv10` for VV10 in the model SCF; the option must match the
checkpoint baseline. Adding VV10 to a plain-PBE-trained model changes the trained
energy definition and can double-count correlation corrections.

### D3 parameter sweep

Run one sequential sweep per model, using the GPU assigned by the direct runner:

```bash
python scripts/direct_run_per_gpu.py --script train/train_d3_para.bash --gpus 0 --foreground
```

Use `--dry-run` to inspect the plan without launching fitting. Select models in
`scripts/train/train_d3_para.bash` via its `MODEL_INDEX` cases. Keep array task 0:
sweep points share the model's validation CSVs and fitted-parameter filename.
Each run prints its directory:
`log/d3-sweep_<model>_epoch-<epoch>_<basis>_bj_<loss>_<YYYYMMDD-HHMMSS>_pid-<pid>/`.
Existing run directories are left unchanged.
After each completed inner-loop point it appends `results.csv` and redraws
`heatmap.png` (best intermol training loss and DIET100 test score); unfinished
points stay blank. The Bash `rs6_values` and `rs18_values` arrays supply both
the loop values and heatmap axes/total count; change their `seq` ranges to adjust
the sweep. Per-point parameter JSONs and training/test logs are retained.
The script also supports direct `bash scripts/train/train_d3_para.bash` execution.

## Important conventions

- Keep site-specific Slurm paths and environment overrides in `scripts/cluster.local.sh`.
- Keep project-wide importable code free of cluster-specific assumptions.
- Use the repo root as the working directory when launching batch jobs.

### Custom model gradients

CPU and GPU RKS/UKS model gradients retain PySCF's default
`grid_response=False`. Install `get_veff_grad_modified` on CPU or
`get_veff_grad_modified_gpu` on GPU, passing `unrestricted=False` for RKS or
`unrestricted=True` for UKS. Set `g.grid_response = True` before `g.kernel()`
to include atom-centered grid motion and Becke-weight derivatives.
AO-overlap Pulay terms remain handled by PySCF in either mode. The validation
runner uses GPU gradients when CUDA is available and `--device cuda` is set;
use `--cpu 1` for CPU SCF and gradients.
GPU `g.get_veff()` returns GPU4PySCF's per-atom half-gradient, not the CPU
AO-matrix derivative.
Potential and gradient derivatives include the chain rule when model inputs
are weighted before inference.

### GPU SCF integration

The GPU RKS/UKS hooks exchange model inputs and outputs with PyTorch through
stream-aware DLPack, without staging model outputs through CPU NumPy arrays.
Use `get_veff_modified_gpu(..., unrestricted=False)` for RKS or
`unrestricted=True` for UKS.
CPU model callers still receive NumPy arrays by default.
The numerical-integration optimizer is reused on each grid object across SCF
iterations and rebuilt when molecular integral data or the CUDA device changes.
This does not cache J/K objects or change the large-system CPU J/K fallback.
The same AO threshold selects CPU J/K derivatives for model gradients.

## Quick start

```bash
python train.py
python test.py
```

For Slurm jobs:

```bash
sbatch scripts/test/test_diet30.bash
```

### VV10 model validation

Data generation with `gen_data.py --if_eval true` retains CCSD(T) total
energies but skips CC densities and gradients. CC density comparisons and
CC-dependent ZMP data are therefore skipped; non-CC VV10 checks remain enabled.

With `test.py --test_mode scf` (the default), choose a baseline that matches
the checkpoint:

- `--baseline b3lyp-vv10` or `--baseline pbe-vv10` includes the VV10 energy
  and potential during model SCF. VV10 can change the density.
- `--baseline b3lyp-nl` runs model SCF without VV10, then adds the VV10
  energy once on the final model density. It requires a B3LYP checkpoint,
  a positive `--max_cycle`, and `--if_grad 0`. In contrast, `--test_mode
  post-b3lyp-nl` uses a fixed B3LYP reference density without running model SCF.

Both variants include VV10 in `scf_ene` and add D3BJ to that energy in
`scf_d3bj_ene`. They use separate validation labels (`${load}-vv10` and
`${load}-nl`) so `--if_continue 1` does not reuse plain model SCF results.
