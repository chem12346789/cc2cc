# Test Scripts

This directory contains reproducible evaluation and benchmark submission scripts.

Slurm opens job output files before running the script. Before submitting a
test or benchmark that writes scheduler output under `log/detail/`, run
`mkdir -p log/detail` from the repository root.

## Queue local GPU validation

To queue the full model evaluation even when the selected local GPUs are busy:

```bash
python scripts/direct_run_per_gpu.py --script test/test.bash --gpus 0,1 \
  --wait-for-gpu --min-free-memory 40 --poll-interval 30
```

The launcher runs in the background by default and logs its path and stop
command. It starts jobs when free memory is at least 40 GiB; add
`--max-gpu-power WATTS` to also filter the average of 11 power readings taken
at one-second intervals over 10 seconds. Free memory uses the latest reading;
neither check reserves a GPU. Use `--array-concurrency 1` for one job per GPU.
The model and epoch still come from `test.bash`; adjust them before launching.
The separate B3LYP baseline below is a CPU job, not a GPU-launcher job.
The launcher's `launcher-status.md` links to each job's actual CSV once its
record path is initialized; the CSV may not exist until results are saved. It
also records the dataset declared by the job script.

## GMTKN55 basis protocol

The full test and calculator scripts use `def2-QZVP-GMTKN55`. The DIET100
scripts retain `def2-QZVP(D)` by default; set
`basis_args=def2-QZVP-GMTKN55` in the environment to opt in to the new protocol.
It selects def2-QZVP for most subsets, adds the aug-cc-pVQZ diffuse s and p
shells on non-hydrogen atoms and the diffuse s shell on hydrogen throughout
G21EA, AHB21, and IL16, and adds the diffuse s and p shells on oxygen
throughout WATER27. This follows the GMTKN55 augmentation protocol, using the
aug-cc-pVQZ functions documented for G21EA and WATER27 in the earlier GMTKN30
publication; the 2017 paper does not specify their exponents for AHB21 and
IL16 separately.

Unmodified atoms use the named def2-QZVP basis; when no augmentation is needed,
the molecule uses that basis name directly. PySCF can then select its default
fitting basis instead of generating even-tempered functions for those atoms.
This changes density-fitted results relative to earlier GMTKN55-label runs;
cached results produced with the old auxiliary basis need recomputation.

The new basis label keeps output and collector caches separate from existing
`def2-QZVP(D)` results. Recompute the benchmark before comparing scores; the
collector does not include old precomputed functional columns for this label.
Existing `def2-QZVP(D)` selection and other scripts are unchanged.
Calculation logs are written to `log/detail/<model>/<epoch>/<basis>/` so
different bases do not overwrite each other's logs.

## B3LYP baseline with the GMTKN55 basis

`scripts/benchmark/benchmark_cpu.bash` evaluates B3LYP and B3LYP-D3(BJ)
for all 55 GMTKN55 subsets with the new basis. Its existing Slurm array uses
CPU resources; submit it only when the full calculation is intended. Completed
per-subset records are resumed and stored under
`validate/def2-QZVP-GMTKN55_/-1/`, separate from the old basis.
The BH76 task also supplies BH76RC; its separate array slot is skipped.
The benchmark raises on SCF non-convergence.

After the jobs finish, copy the per-subset CSVs from that directory to
`validate/`, then run:

```bash
python collect_info.py --model_load '' --epoch -1 \
  --basis def2-QZVP-GMTKN55 --data_set gmtkn-def2 --max_checks 0
```

The collector reports the new B3LYP and B3LYP(BJ) columns, without importing
old-basis reference columns. Numerical grids, fitting, and other settings must
also be matched before treating this as an exact reproduction of the paper.

## Check an intermolecular collection log

Check an existing log without rerunning collection or modifying validation data:

```bash
bash scripts/calculator/calculator_intermol.bash --check-log \
  log/intermol_atom-3259973_2395_scf_d3bj_ene.log
```

The command reports the model, epoch, basis, energy column, processing status,
and convergence counts. It exits unsuccessfully if the log is incomplete,
convergence counts are unavailable, or any tests did not converge.

## Post-B3LYP-D3 evaluation

In `test_diet100.bash`, set `TEST_MODE=post-b3lyp-d3` with `MODEL_INDEX=0`
for `atom-3259973` or `MODEL_INDEX=1` for `atom-1279985` (epoch 2395).
This evaluates the model once on the B3LYP density, without model SCF or VV10,
using standard B3LYP-D3BJ parameters rather than the launcher's custom D3 values.
Use `scf_d3bj_ene` for the total energy:
`E_B3LYP + E_D3BJ + E_model[rho_B3LYP]`.
The `scf_ene` column excludes D3BJ; do not add D3 again to `scf_d3bj_ene`.
For `collect_info.py`, use `--model_load atom-3259973-post-b3lyp-d3` or
`--model_load atom-1279985-post-b3lyp-d3` with the default energy column.
Existing model selections and their default modes are unchanged.

## Comparing density choices without rerunning SCF

From the repository root, compare the same checkpoint evaluated self-consistently
and on fixed B3LYP densities:

```bash
python -m scripts.analyze_density_effect \
  --scf 'validate/def2-QZVP(D)_atom-3259973/2395' \
  --b3lyp 'validate/def2-QZVP(D)_atom-3259973-post-b3lyp/2395'
```

Replace both paths to analyze other checkpoints. Each input accepts a checkpoint
directory containing molecular validation CSVs, or one aggregated molecular CSV.
The default dataset is DIET100; `--dataset PATH` selects another GMTKN/DIET
reaction JSON, `--basis` selects the molecule-name suffix, `--columns` selects
matching energy columns (default: `scf_ene scf_d3bj_ene`), and `--top` controls
the number of ranked reactions. Compare identical functional/dispersion settings;
the script cannot infer checkpoint or numerical-setting equivalence from CSVs.

The read-only report includes unweighted reaction MAE, collector-compatible
WTMAD-2, paired prediction shifts, gains/losses, subset contributions, and
within-reaction cancellation of molecular energy shifts. Positive gains mean
SCF is more accurate. Missing molecules, duplicate names, or non-finite selected
energies fail explicitly rather than silently comparing a partial benchmark.
Convergence metadata are reported; blank post-SCF flags are not SCF failures.
Redirect stdout to save the human-readable report. No density-quality claim can
be made from energy comparisons alone.

## ZMP energy-gradient reference

The module currently rejects CLI execution; the following CPU-only RKS/UKS
reference command and JSON output described below are not available:

```bash
python -m cc2cc.utils.reference.reference_zmp \
  --atom 'H 0 0 0; H 0 0 0.8' --basis sto-3g \
  --steps 0.002 0.001 --max-l 20 --output zmp_reference.json
```

Use `--spin` for open-shell systems (alpha minus beta electron count).
This reruns RHF/UHF, B3LYP, the same CCSD(T) target-density
construction as `generate_cc_data.cc`, and RZMP/UZMP at every displaced
geometry. It does not generate training data or change the existing generation
workflow. Every SCF, CC/lambda, and ZMP stage must converge; failures raise
instead of returning a previous density.
The reference tightens solver tolerances relative to data generation and keeps
the full inversion schedule fixed across geometries.

The JSON records displaced energies (minus, plus), gradients and forces for both
ZMP-density B3LYP and self-consistent B3LYP, and their gradient difference.
Steps/coordinates are in Bohr, energies in Hartree, gradients in Hartree/Bohr;
forces are negative gradients. Output is written only after all calculations
succeed. The cost is `6 * natm * nsteps` full energy pipelines.
Compare gradients at successive step sizes and repeat with increased grid
level and `--max-l` before treating results as converged. A low `--max-l` is
only a smoke check, not the production inversion limit. Comparing with B3LYP
does not eliminate ZMP orbital response. No analytical ZMP response is assumed.

Training-mode `cc()` also uses this full-pipeline numerical method for
`grad_zmp`, with a 0.001 Bohr central-difference step, the supplied grid's
level, and a fixed inversion schedule through `max_l=20`. This costs six full
energy pipelines per atom; isolated-atom gradients are zero by translation
invariance. Evaluation mode still skips gradients. The reference requires at
least two electrons for molecular CCSD(T) calculations.
ZMP DIIS filters linearly dependent error-vector modes using the same
eigenvalue threshold as PySCF DIIS, avoiding singular solves at displaced
geometries without lowering the inversion limit.

The shared inversion loop and informational output live in
`cc2cc/utils/reference/reference_zmp.py:get_zmp`. Both data generation and numerical
references use it, including per-lambda density, I-value, dipole, Hartree-grid,
and nuclear-grid comparisons. Strict numerical references retain tight
tolerances and require every stage to converge; normal generation retains
its divergence-stop behavior.

CCSD solver settings, triples-corrected lambda solving, and target one-particle
density construction are shared by `cc()` and displaced references through
`cc2cc/utils/reference/reference_cc.py`. Change CC iteration/tolerance parameters
and lambda iteration/tolerance parameters there. Generation and displaced
references use identical CC settings: energy tolerance `1e-12`, amplitude and
lambda tolerances `1e-10`, and 200 iterations for both CC and lambda solvers.
Reference-mode convergence failure checks remain enabled.
The helper also supplies the separate full-block triples corrections required
by the CC nuclear gradient, without constructing a two-particle density for
energy-only displaced references.
`ccsd_t_target_gradient()` in the same module evaluates the generation-time CC
nuclear gradient for both spin cases, including intermediate compression,
nuclear contributions, symmetry projection, and isolated-atom/one-electron
branches. The entry points retain construction of the two-particle density
needed for training data.

- `test_*.bash`: Slurm evaluation wrappers. Scheduler directives and experiment
  variables stay here; common setup and execution live in `lib/test_job.sh`.
- `benchmark*.bash`: CPU and GPU benchmark jobs.
- `calculator*.bash`: calculator-based validation jobs.
- `run_task.sh` and `submit_diet100.bash`: local launch helpers for GPU-aware submission.
- `config/`: measured runtime inputs for array-job scheduling.
- `cluster.local.sh`: optional, untracked cluster-specific environment overrides.
  Run `bash scripts/generate_cluster_local.sh` to generate it; existing files
  are preserved unless `--force` is passed. The generator
  leaves the job script's array limit unchanged unless you provide a
  `CC2CC_ARRAY_CONCURRENCY` override and validates that the minimum does not
  exceed that override. It detects the current host's GPU-to-NUMA mapping using
  `nvidia-smi topo -m`; press Enter to accept it, enter GPU:node pairs to
  override it, or enter `none` to disable binding. Generate the configuration
  on a representative GPU node, not a GPU-less login node. If detection fails,
  it warns and leaves the default blank (binding disabled). An unavailable
  mapped node emits a warning and runs without NUMA binding. Use
  `bash scripts/submit_direct_array_per_gpu.bash` to submit with these values.

Run Slurm jobs from the repository root, for example:

```bash
sbatch scripts/test/test_diet30.bash
```

Each Slurm task's output log includes a copyable `scancel` command targeting
only that task. Local runs do not print a Slurm cancellation command.

`test_force.bash` enables grid response by default. Disable it with
`sbatch --export=ALL,GRID_RESPONSE=0 scripts/test/test_force.bash`.
Other evaluation scripts and `test.py` default to disabled grid response.
When invoking `test.py` directly, use
`--if_grad 1 --grid_response 1` (enabled) or `--if_grad 1 --grid_response 0`
(disabled). The grid-response setting has no effect without force calculations.

## Rotation validation

`test_rotate.bash` runs five molecules in twelve orientations each (one reference
and eleven rotations), giving 55 energy comparisons. For a CSV from the original
three-orientation set, use `--completed-only` to report the ten available
comparisons and mark the 45 new orientations pending.

Run independent energy-only SCF baselines on the same rotation dataset:

```bash
ROTATION_METHOD=b3lyp python scripts/direct_run_per_gpu.py --script test/test_rotate_baseline.bash --cpu
ROTATION_METHOD=dm21  python scripts/direct_run_per_gpu.py --script test/test_rotate_baseline.bash --cpu
ROTATION_METHOD=skala python scripts/direct_run_per_gpu.py --script test/test_rotate_baseline.bash --gpus 0
```

The baselines use density fitting, def2-QZVPPD, and the level-4 quadrature
settings used by the E3T-DFT rotation run. No dispersion or VV10 is added.
B3LYP and DM21 use CPU PySCF; Skala 1.1 uses GPU4PySCF and its own grid layout.
DM21 and Skala require separate environments. For both rotation and TMC runs,
set `DM21_PYTHON_BIN` or `SKALA_PYTHON_BIN` in `scripts/cluster.local.sh`,
plus `DM21_LIBRARY_PATH` or `SKALA_LIBRARY_PATH` if needed.
Each run writes a new `validate/rotation-def2/<method>.csv`; use `ROTATION_CSV`
to choose a different output path. For a smoke run, set
`ROTATION_GEOMETRIES="Rotation-ch4-reference Rotation-ch4-y45"` and use
`--completed-only` when analyzing the resulting CSV.

Analyze the rotation CSV without running SCF:

```bash
python -m scripts.rotation_validation \
    --csv path/to/rotation-results.csv \
    --dataset cc2cc/utils/mol_dataset/rotation-def2.json \
    --basis def2-QZVPPD
```

The report compares `scf_ene` to each reference in Hartree and kcal/mol and,
when present, compares rotated `scf_grad` in Hartree/Bohr. The summary also prints
one energy RMSD per molecule in Hartree and kcal/mol under its chemical name.
Each RMSD uses that molecule's converged rotations relative to its reference,
excluding the reference itself. The summary shows how many rotations contribute
and marks molecules with no converged pairs PENDING. Diagnostic energy
and maximum-component gradient tolerances default to 1e-5; adjust them with
`--energy-tol` and `--gradient-tol`. Energy-only comparisons mark gradients
unavailable; partially missing gradient pairs are pending. `--require-gradients`
also marks energy-only comparisons pending. `--completed-only` reports available
comparisons and marks missing or unconverged runs pending. The command exits 1
for any tolerance failure, otherwise 2 for pending results, and 0 when all
available comparisons pass.

The CSV cannot verify model, grid, SCF tolerances, precision, geometry/atom
order, units, or grid-response settings; check these separately. Rotations rebuild
the quadrature grid, so energy differences include numerical integration effects.
Tighten SCF and grid settings before interpreting the diagnostic tolerances.

## Detailed force validation

`force-def2` retains the five original methane geometries in
`molecule_Force_legacy`. Its default `molecule_Force` now includes 388 geometries:
those five plus five centers and 378 displacements. The new cases are methane,
distorted water, OH, HAL59-BrBr_FCCH, and W4_11-sif4; only OH is open shell.
Each Cartesian component has positive and negative steps of 0.004, 0.002, and
0.001 Bohr. `molecule_Force_centers` contains only the five new centers.
The water geometry starts from `W4_11-h2o` with atom 1 shifted by
(0.13, 0.08, 0.04) Angstrom to break equal-bond symmetry.

The force wrapper uses `--conv_tol 1e-11 --conv_tol_grad 1e-7
--require_convergence 1` and up to 250 SCF cycles. Other `test.py` invocations
retain the original tolerances and unconverged-result policy by default.
No validation jobs are launched by generating the dataset or opening the notebook.

When generating both force sets, run these jobs **sequentially**, waiting for
each to finish. They write separate full-set and center-only CSVs:

```bash
sbatch --export=ALL,GRID_RESPONSE=1 scripts/test/test_force.bash
# After completion of the first job:
sbatch --export=ALL,GRID_RESPONSE=0,FORCE_SET=molecule_Force_centers scripts/test/test_force.bash
```

The notebook `notebooks/dgx1_test_force.ipynb` reads a validation CSV and reports
max/RMS Cartesian errors, net gradient, and torque for completed steps. Set
`CSV_PATH` and `BASIS` for the calculation to inspect. The CSV reader uses
`scf_ene` in Hartree and `scf_grad` in Hartree/Bohr (without D3) and ignores
unconverged runs when `completed_only=True`. Missing calculations must be
completed for a full report.

CSVs do not record enough information to verify the model, grid, SCF tolerances,
precision, rotation, geometry/atom order, units, or grid-response setting. Check
these separately before interpreting results; the notebook labels grid response
as `unknown`. Start with an absolute gradient target of 1e-5 Hartree/Bohr and
verify stability against tighter SCF and grid settings, particularly when
decreasing the step. Energy uncertainty is amplified by division by the
displacement.

CSV records from different sources are compared only when the caller explicitly
supplies the same `settings` dictionary, including `basis`, to `read_force_csv`;
the caller must verify that those settings apply to each source.

To print a table directly from CSV:

```bash
python -m scripts.force_validation \
    --csv validate/def2-QZVPPD_atom-35580/2395/ccdft_def2-QZVPPD_atom-35580_force-def2_molecule_Force.csv \
    --dataset cc2cc/utils/mol_dataset/force-def2.json \
    --basis def2-QZVPPD --completed-only
```

The table includes each case and step's grid-response label, max/RMS gradient
error, observed convergence order, and maximum net-gradient/torque components.
Grid response is labeled `unknown` by default. After verifying the setting, use
`--grid-response on` or `--grid-response off` to declare it.

Regenerate the displacement dataset without running SCF:

```bash
python -m scripts.force_validation \
    --source cc2cc/utils/mol_dataset/gmtkn-def2.json \
    --output cc2cc/utils/mol_dataset/force-def2.json
```

Keep model names, epochs, datasets, and Slurm resource requests in the individual
job scripts. Keep site-specific Python paths, scratch directories, and module setup
in `scripts/cluster.local.sh` and shared runtime helpers in `scripts/__lib__/`.