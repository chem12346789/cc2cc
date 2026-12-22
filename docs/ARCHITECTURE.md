# Architecture Reference

Detailed module map and environment reference for the cc2cc DFT codebase.
Codex reads this only when it needs full structural detail — keeping AGENTS.md lean.

## Full Repository Layout

### `cc2cc/` — importable package
- `generate_cc_data.py`: shared restricted/unrestricted CC data generation. `cc()` takes
  an explicit `unrestricted` argument, defaulting to `False`. Restricted CCSD(T)
  requires `mol.spin == 0`; unrestricted CCSD(T) can also use spin-zero systems.
- `train_model.py`: training loop, W&B logging, distributed barriers
- `test_model.py`: shared restricted/unrestricted model-in-SCF validation,
  including post-SCF VV10 energy corrections. `validate_model()` takes an
  explicit `unrestricted` argument.
- `benchmark_rks.py`, `benchmark_uks.py`: benchmark helpers

### `cc2cc/utils/` — shared utilities and domain logic
- `parser.py`: CLI arg definitions; reuse `add_args()` / `gen_name_args()`
- `helper/runtime/env_var.py`: project paths, grid env settings, thread/GPU info
- `mol.py`: dataset loading, molecule rotation, and PySCF molecule construction;
  source of truth for molecule names
- `Grids.py`, `GridsGPU.py`: CPU/GPU grid construction. `Grid` is CPU by
  default; keep GPU classes lazily imported
- `grids/`: `Grids_rotate.py` and `GridsGPU_rotate.py` grid variants; the GPU
  variant is opt-in.
- `modelscf.py`: shared CPU model potential and gradient hooks with an explicit
  `unrestricted` argument.
- `modelscf_gpu.py`: shared GPU model potential and gradient hooks with an
  explicit spin mode.
- `reference/`: shared B3LYP, CCSD(T), HF, VV10, and ZMP reference modules,
  plus cached DFT reference data utilities.
  HF, B3LYP exact exchange, and CC exchange-correlation evaluate and contract
  up to 65,536 grid points at a time; each integral batch targets at most
  12 GiB (one point may exceed that limit). This is not a total-memory cap;
  density blocks and contraction intermediates require additional memory.
  The grid-batch loop encloses the AO-block loop, so AO values and integrals
  are prepared once per grid batch and reused across AO blocks. The integral
  batch is released before allocating the next one.
  Timestamped exchange logs mark integral, density-block, contraction, and
  cleanup starts and batch completion, without elapsed-time summaries.
  HF, DFT, and CC grid-energy completion also release unused PyTorch CUDA
  allocator blocks left by Hartree and kinetic contractions; live allocations
  are not released. PBE skips the exact-exchange batches. Restricted B3LYP
  keeps its factored density contraction; CC retains the full 2-RDM spin
  blocks and the existing Hartree subtraction.
- `helper/units.py`: energy and dipole conversion factors.
- `helper/chemistry/basis.py`: basis/ECP element tables and generation.
- `helper/chemistry/`: basis/ECP generation, grid energy, geometry, tensor, and
  density helpers.
- `helper/chemistry/tensor_helper.py`: public `parallel_einsum` and `w_einsum`
  contractions shared by CCSD(T) modules. They default to NumPy on CPU;
  `set_einsum_device("cuda")` selects the PyTorch CUDA backend process-wide.
  `gen_data.py` configures this from `--device` before generation. NumPy inputs
  and outputs are preserved, including float64 precision, with transfers for
  each GPU contraction; small contractions may be slower. Only contraction
  plans are cached, not array values. CUDA dtype and operation support follow
  PyTorch: integer and Boolean matrix products are unsupported. This
  NumPy-returning interface is not differentiable. PyTorch/CUDA failures
  propagate without CPU fallback; other entry points retain the CPU backend.
- `helper/workflow/`: data records, run support, and schedulers.
- `helper/runtime/`: environment, system information, timing, and opt-in XC
  profiling. Import helper modules from their subpackages.
- `ccsd_t/`: PySCF CCSD(T) density and lambda helper modules, including
  unrestricted 1- and 2-RDM intermediates and public shared fused helpers.
- `zmp/`: inversion, constraint generation, and occupied-virtual training modules.
- The reorganized utility packages expose their public symbols and submodules
  lazily. The root `cc2cc.utils` package has no re-exports or eager imports;
  import symbols from their defining modules, for example
  `from cc2cc.utils.helper.units import AU2KCALMOL` or
  `from cc2cc.utils.Grids import Grid`. Rotated
  `grids.GridGPU` is opt-in and requires CuPy and GPU4PySCF.
- `helper.chemistry.rotate` and `helper.workflow.DataRecord` remain submodules;
  their function and class are also available as `helper.rotate` and
  `helper.DataRecord`.
- `reference/reference_cc.py`: shared CCSD(T) setup, target densities and gradients,
  and restricted/unrestricted CC energy grids; callers pass `unrestricted`.
- `reference/reference_hf.py`: shared restricted/unrestricted HF energy grids; callers
  pass `unrestricted` explicitly.
- `reference/reference_b3lyp.py`: shared restricted/unrestricted DFT energy, grid input,
  and gradient helpers; callers pass `unrestricted` explicitly.
  `helper/chemistry/grid_energy.py` contains shared grid-energy helpers.
  - Restricted and unrestricted energy helpers return `ecp_cc_grids`,
    `ecp_dft_grids`, and `ecp_hf_grids` for scalar pseudopotentials, or zeros
    for all-electron molecules. CC and DFT totals include these terms; the
    DFT-to-ZMP key conversion also produces `ecp_zmp_grids`. Previously
    generated archives do not gain these fields automatically; training
    with `--if_continue` skips existing archives.
    UKS supplies its two spin densities to LibXC with `spin=1`, including
    net-spin-zero unrestricted states.
  - The `nuc_*_grids` use the point-nucleus potential, except that
    contributions within 1e-8 Bohr are omitted. The `exc_kinl` diagnostics use
    these grids with the gradient-based kinetic-energy density. Newly generated
    archives no longer include `nuc_erf_*_grids`; existing archives may retain
    them, and training with `--if_continue` skips existing files.
  - The nonlocal pseudopotential uses the AO-projected gauge
    `phi(r)^T S^-1 V_pp D phi(r)`, with `V_pp = hcore - kinetic - nuclear`.
    Its integral is `Tr(V_pp D)` up to grid quadrature error; it is not a
    pointwise local potential times the electron density.
- `reference/reference_zmp.py`: shared ZMP inversion, cache completion, VV10
  gradient refresh, and diagnostic prints. Before ZMP completion,
  `generate_cc_data.py` obtains B3LYP-based SCF- and post-VV10 labels from
  `reference_b3lyp.py`, reports their CC-density comparisons, and saves them
  to the incomplete CC/DFT archive. Generation
  evaluates `e_zmp` with the non-density-fitted B3LYP reference at the ZMP
  density, matching the exact Coulomb and exchange energy-density grids. It
  stores `grad_zmp` using `zmp_baseline_gradient(mdft, dm1_zmp)`: an analytic
  baseline gradient with moving-grid response and an occupied-Fock-block
  energy-weighted density for the Pulay term. It excludes rebuilt-ZMP orbital
  response; the learned correction must contribute its explicit derivative,
  Pulay term, and grid response separately. Regenerate archives from the old
  density-fitted baseline to update `e_zmp`, `grad_zmp`, `energy_train`, and
  `e_post_vv10_zmp`. For B3LYP training, `--if_continue true` skips data
  generation. Evaluation continuation loads the archive in `gen_data.py` and
  refreshes SCF-VV10 data from the saved B3LYP density after verifying the
  molecule, spin treatment, and grid. `get_scf_vv10_data` returns the new data
  without file I/O; the CC and other reference fields are preserved.
  Shared molecule, spin, and grid checks live in
  `helper/runtime/archive.py::validate_cached_reference`, not the ZMP module.
  Completed training archives are also skipped with `--if_continue false`.
  No dedicated full-pipeline ZMP finite-difference routine is currently implemented.
  Training mode `--rho_input zmp_vv10` uses the ZMP density with the saved
  post-DFT VV10 energy and grid correction; evaluation uses the self-consistent
  SCF-VV10 reference. Its force baseline adds the explicit
  fixed-density VV10 gradient to `grad_zmp`, matching the energy baseline.
  After exponent 12, inversion stops when the integrated density error is at
  most 1% of the DFT error, the I-value is at most 0.01% of the DFT I-value,
  or the I-value is at most 1e-10, provided the integrated absolute Hartree
  and nuclear errors are each below 10 kcal/mol. If both density metrics exceed
  their previous best values, inversion warns and returns the preceding stage;
  otherwise it returns the last stage if no stage meets the criteria. Completion
  rechecks the returned density against the density-error criteria and warns,
  but continues, if they are not met.
  `zmp/zmp.py` implements the inversion SCF equations. RZMP and UZMP use PySCF's
  native `_DFHF` mixin, as its dynamically generated DFRKS/DFUKS classes do.
  Their DIIS extrapolation uses all available Fock/error pairs, up to the
  configured `diis_space`; history starts on the second SCF cycle.
  Both solvers retain the generalized eigensolver path even for singular Fock
  matrices or zero input densities; numerical failures propagate rather than
  replacing orbitals with zeros and allowing false convergence.
  Both Coulomb J and exchange K in the inversion use the standard
  `.density_fit()` auxiliary basis and shared `with_df` object. Dataset
  baseline energies and gradients instead use the non-density-fitted reference.
- `zmp/zmp_constraints.py`: optional full-OV stationarity and compact observable
  constraints for ZMP generation and training.
  `--zmp_observable_response` defaults to `true`; `--zmp_feature_ov`
  defaults to `false`. An explicit `gen_data.py --zmp_feature_ov true`
  legacy export streams float64
  `(center, feature, cube_sample, virtual, occupied)` Jacobians to per-spin
  `.npy` sidecars beside the normal dataset. Load with `np.load(..., mmap_mode="r")`.
  The derivative is `J = dx/dkappa_ai`, with
  `dP = n*(Cv*kappa*Co.T + Co*kappa.T*Cv.T)`, `n=2` (RKS) or `1` (UKS).
  Thus `F_correction_ai = sum_x (dE_correction/dx)*J_xai/(2*n)`;
  use the derivative of the complete quadrature-weighted model energy.
  Accumulate all grid blocks before forming a nonlinear stationarity loss.
  A full AO-pair Jacobian is never constructed.
  `--zmp_observable_response true` also/instead saves three total dipoles,
  six raw electronic second moments (`xx,xy,xz,yy,yz,zz`, not traceless
  quadrupoles), and one electronic Gaussian projection per atom
  (`exp(-|r-R_atom|^2/(1 Bohr)^2)`). Dipoles include the nuclear contribution;
  moments/projections are positive-electron-number observables. The origin is
  zero; dipoles are in e*Bohr and second moments in electrons*Bohr^2.
  Dipole/moment AO operators are analytic; atom projections use the saved grid.
  The compact local potential basis consists of these same electronic operators.
  Its coefficient units are Hartree divided by the corresponding operator unit.
  At fixed ZMP density both baseline Fock diagonal blocks are diagonalized;
  saved energies/gaps are not inversion eigenvalues. The response Hamiltonian
  is this block-diagonal baseline, with independent-particle response only:
  no induced Hartree/XC coupling, SCF reconstruction, or stability guarantee.
  `R_mk = -2*n*sum_ai O_mai*B_kai/max(gap_ai,gap_floor)`.
  Nonpositive gaps are errors; small positive gaps use
  `--zmp_response_gap_floor` (default `1e-3` Hartree). Raw gaps are retained.
  Apply `pinv(B.T)` to the model's OV Fock correction rather than storing
  a separate per-grid potential-feature Jacobian. This is the same
  unweighted OV least-squares projection with pseudoinverse cutoff `1e-10`;
  dependent potential directions use the minimum-norm solution.
  This compact constraint misses density errors outside the selected subspace.
  Metadata includes the determinant, MO basis/occupations, baseline Fock,
  overlap, serialized molecule/basis/ECP and density-fitting auxiliary molecule,
  both quadrature grids and cube layout.
  Sidecar filenames are relative to the dataset directory. Arrays live under
  `zmp_sidecars/`, separately from portable NPZ references.
  `python -m scripts.gen_zmp_sidecars --compact-feature-ov <archive.npz>`
  builds only the shared compact OV sidecar,
  without rebuilding a reference or modifying the archive. The compact sidecar
  includes the float64 feature derivatives with respect to the spin density and
  its Cartesian gradient, in `(center, feature, cube_sample, spin, 4)` order.
  The stable filename is `data_<name>_ov_chain_v1.npy`. A matching
  `data_<name>_ov_chain_v1.json` stores the saved density/grid fingerprint,
  so a changed reference is rejected without putting hashes in filenames.
  Keep both files together. Existing arrays are never replaced; move both
  stale files aside before rebuilding.
  Training does not rebuild sidecars or need legacy potential-feature files.
  The rebuild command without `--compact-feature-ov` remains available for
  older archives and legacy consumers.
  `--zmp_constraint_metadata true --zmp_feature_ov false
  --zmp_observable_response false` includes fixed-reference metadata when
  generating datasets without the other ZMP constraints. An incomplete archive
  can be finished with `--if_continue false`. For a completed B3LYP training
  archive with saved grid-layout metadata, `--if_continue true` backfills the
  requested constraints from its saved densities without rerunning HF, CC, DFT
  SCF, or ZMP inversion. Observable-response metadata is retained; dense OV
  exports are refreshed only when requested. Backfill drops references to
  legacy sidecars it no longer writes, leaving the files intact. The source molecule
  and grid layout must match. Use `scripts.gen_check --check-zmp-response` and/or
  `--check-zmp-ov` to check the resulting fields and sidecars.
  `--zmp_response_block_size` (default 32 centers) bounds transient Jacobian
  blocks, not disk size or model autograd memory. Training with
  `--if_zmp_response true` requires `--rho_input zmp` or `zmp_vv10`,
  the response metadata, and the same compact sidecar as `--if_zmp_ov true`.
  If both losses are enabled, they share a single orbital contraction and its
  adjoint. The response loss adds the saved baseline potential coefficients,
  applies each spin's response matrix, and minimizes the selected loss
  against `zmp_observable_target`; its
  multiplier is `--loss_multiplier_zmp_response` (default 1). The logged
  response error remains in the mixed observable units, not kcal/mol. For
  UKS, the per-spin projections are averaged into one shared model potential
  before summing the spin response contributions. For `zmp_vv10`, generate
  response data with `--zmp_response_vv10 true`; this adds the post-DFT VV10
  potential to the baseline Fock before constructing the response. Backfilling
  with a different VV10 setting regenerates the response metadata.
  Generating constraints alone does not change existing training losses.
- `train.py --if_zmp_ov true` enables the full-OV stationarity loss, with
  `--loss_multiplier_zmp_ov` (default 1) and in-memory orbital evaluation tile size
  `--zmp_ov_block_size` (default 256 centers). It requires ZMP inputs, per-spin
  `zmp_fock_ov` matrices and the compact OV sidecar; the saved
  baseline must include VV10 exactly when `rho_input` is `zmp_vv10`. The loss
  sums over spin blocks after accumulating the complete weighted model
  derivative, with the dataset's ordinary per-system weighting. Training
  memory-maps the derivative chain once per molecule. For noncontiguous
  selections, CUDA training reuses one CPU buffer per process, sized for the
  largest selection seen, and completes the transfer before reuse. Both the forward
  contraction and its adjoint recompute AO values and first derivatives from
  the saved basis and grid without forming or streaming the dense Jacobian.
  `--zmp_ov_ao_backend gpu4pyscf` is an opt-in CUDA backend for both ZMP losses:
  it calls `libgdft.GDFTeval_gto` directly with cached basis/environment data,
  reuses fixed-size coordinate/AO buffers, and shares AO tiles with PyTorch via
  DLPack. Orbital coefficients are sorted once per active system evaluation to
  avoid the wrapper's per-tile AO reordering. The default `pyscf` evaluates
  AOs on the CPU.
  It logs `zmp_ov_abs_error` and `objective_zmp_ov_raw`. VV10-input models are
  not supported because their full-OV input derivatives are not stored.
  The legacy `--zmp_ov_loss` flag remains rejected.
- `reference/reference_cc.py`: shared CCSD solver settings, CCSD(T) lambda solving,
  full-block triples intermediates and orbital-relaxed effective densities.
  `ccsd_t_target_density()` retains its six-result interface; `with_rdm2=True`
  appends the uncompressed two-particle intermediates and relaxed AO 2-RDM.
  Its two one-particle intermediate entries now share the full-block corrections,
  not diagonal-only triples corrections. The occupied-virtual density is replaced
  by the PySCF gradient Z-vector; the returned MO 1-RDM is explicitly symmetrized.
  Frozen CC orbitals are unsupported: generation, density, and gradient entry
  points raise `ValueError` before computation if either spin freezes orbitals.
  This restriction does not disable ECP support.
  The AO 2-RDM includes separable response terms with RHF spin-summed exchange
  factors or UHF same-spin exchange and opposite-spin Coulomb terms.
  `cc_reference()` uses all three densities for grid energies but only returns
  `dm1_cc`; the large MO 1-RDM and AO 2-RDM are not added to saved reference
  data. UHF `dm2_cc` remains an internal `(aa, ab, bb)` tuple.
  Regenerate old CC reference archives to obtain relaxed densities and grids.
  `ccsd_t_target_gradient()` handles restricted/unrestricted two-particle
  intermediate compression, electronic/nuclear gradient assembly, and symmetry
  projection without modifying the density intermediates used for training.
  Its existing PySCF calculation remains unchanged and solves its response
  independently; no global PySCF hooks or locally patched density attributes
  are needed. The expensive triples intermediates are built only once.
  `tests/test_cc_reference_relaxed.py` verifies water/RHF and OH/UHF in cc-pVDZ,
  without frozen orbitals, using exact contractions, three-axis
  finite-field dipoles, electron counts/symmetries, level-3 grids (0.1 mHa
  tolerance), the recorded RHF gradient and a PySCF UHF gradient. Run with
  `python -m unittest discover -s tests -p test_cc_reference_relaxed.py`.
  `test_gradient_regression` also reproduces the NO analytical UCCSD(T) force
  discrepancy: doublet NO/cc-pVDZ at a 2.175 Bohr bond length, without frozen
  orbitals, compares the oxygen z force against independently reconverged
  CCSD(T) energies at central-difference steps of 0.002 and 0.001 Bohr.
  It checks step-size stability and requires force agreement within
  0.0001 Ha/Bohr. Mixed-spin virtual intermediates are compressed with the
  same one-half factor as PySCF; omitting it caused a force discrepancy.
  The requested exact pair-normalization assertions remain explicit failures:
  effective CCSD(T) energy-derivative 2-RDMs are not normalized wavefunction
  2-RDMs. Their pair-trace excess is about 0.00291 for water and 0.00160 for OH;
  no artificial normalization is applied to mask this distinction.
  Both generation entry points and displaced ZMP references use this helper;
  generation/reference CC convergence settings are identical: energy `1e-12`,
  amplitudes/lambda `1e-10`, and CC/lambda iteration limits of 200.
  Unrestricted lambda intermediates reuse repeated contractions without
  reordering the numerical updates, releasing reused results within each block.
  Same-spin lambda and unrestricted 1-/2-RDM outer products and triples
  symmetry/denominator operations
  use fused Numba kernels, avoiding full-size accumulation temporaries and
  denominator arrays. Kernels preserve accumulation order without fast math,
  use the smaller of the active Numba and PySCF thread counts, and restore the
  caller's Numba thread mask. First-use execution includes JIT compilation;
  performance comparisons should use warmed kernels. The 1-RDM combined
  amplitudes use addition/division without the 2-RDM's symmetry operation.
  Mixed-spin outer-product chains also use fused kernels, including in-place
  accumulation through permuted output views. Mixed-spin division computes
  denominators and numerator combinations in parallel without full-size
  denominator or numerator temporaries. It preserves the 1-RDM's plain sum,
  the lambda/2-RDM's doubled-W sum, and left-to-right energy addition.
  Output traversal follows W's strides; downstream reduction layout can cause
  roundoff-level differences. The 1-RDM's pre-/post-W-update divisions remain
  separate. Reduction contractions and block-size selection are unchanged.
  Restricted 1-/2-RDM triples updates fuse the six disconnected outer products,
  W/V division, and their combination in one parallel Numba pass over each
  active block. Both virtual-blocked and occupied-blocked 1-RDM passes retain
  their original coefficients and addition order. W accumulation reuses the
  shared parallel update kernel; BLAS reductions, PySCF's compiled triples
  symmetry routine, and block-size selection remain unchanged. No full-size
  denominator or disconnected outer-product temporaries are allocated.
  `W` updates retain BLAS contractions and use a cached parallel Numba
  kernel for in-place accumulation, fusing scaling when present without a
  scaled temporary. Traversal follows the destination strides without copying
  operands; multiplication precedes addition/subtraction without fast math.
  The caller's Numba thread mask is restored, and the active Numba/PySCF
  minimum limits parallelism. Initial terms without an accumulation destination
  retain out-of-place scaling. Per-term and stage profiling instrumentation is
  removed; standard PySCF solver timing and block-size diagnostics remain.
  The triples debug `max_memory` value is the configured budget minus RSS sampled
  before the passes, not peak usage or system-free RAM. This budget guides block
  sizing rather than reserving memory; orbital dimensions and block-splitting
  heuristics also limit block sizes.
- `DataBase.py`, `ModelClass.py`: data loading, model init, checkpoints, losses.
  - Models declaring `requires_vv10_input` select `DataBaseVV10` for both
    training and evaluation; other models retain `DataBase`. The new loader
    preserves weights, atomic bookkeeping, and addon precedence. It
    flattens four spatial features and appends the center VV10 value.
    VV10 is an input feature, not part of these models' target correction:
    energy, grid, and force targets subtract only the selected DFT or ZMP
    baseline. The loader removes the VV10 contribution from SCF/post-DFT
    baseline labels while retaining the VV10 feature. SCF-VV10 labels use the
    corresponding B3LYP baseline evaluated at the SCF-VV10 density.
    `dft_scf_vv10` and `zmp_vv10` evaluation use `exc_scf_vv10_grid`;
    `zmp`/`zmp_vv10` training uses `exc_post_vv10_grid_zmp`; ordinary B3LYP
    inputs, including `dft_post_vv10`, use `exc_post_vv10_grid`. `dft_post_vv10` and
    `dft_vv10` refer to the same training setup. Missing VV10 densities
    are evaluated from the matching saved density and quadrature grid during
    loading.
    B3LYP supports force and ZMP-response losses. Force mappings include
    the VV10 value's response to AO motion and both inner and outer quadrature
    coordinates and weights. Compact ZMP response sidecars retain their
    original four local features and receive a separate projected VV10
    derivative per spin. Missing local force mappings are reconstructed only
    when the original grid can be reproduced; missing ZMP response metadata or
    sidecars still require regeneration. Missing local cube features are
    reconstructed from the saved density when the grid can be reproduced.
    PBE baseline loading is unavailable until PBE data generation is complete;
    both database classes reject `--baseline pbe`.
    VV10 derivatives couple all grid points and are computed on the CPU only
    on cache misses. `helper/chemistry/vv10_input.py` atomically saves the
    unweighted density, requested nuclear Jacobian, and per-spin projected
    Jacobians together as float64 columns in `DATA_PATH/vv10_inputs/*.npy`.
    Content-addressed filenames include the molecule/basis, density, grid,
    grid response, projection directions, VV10 parameters, PySCF version,
    and cache schema version, so incompatible requests cannot reuse a cache.
    Cache hits memory-map the saved columns; source NPZ archives are untouched.
    The first load still requires the expensive calculation and write access.
    Compilation is disabled for either force or ZMP-response losses, which
    require double backward.
- `reference/test_data_dft.py`: cached DFT reference generation.
- `helper/chemistry/density_metrics.py`: density comparisons.
- `helper/workflow/DataRecord.py`: CSV record keeping
  - Both generators save `coords` in Bohr aligned with their `weights` and
    feature grid (not a separately reconstructed B3LYP SCF grid), as well as
    PySCF `grid_atom_indices` (parent atom per quadrature entry; -1 is fixed
    padding). Point filtering is disabled: zero-feature centers, weights,
    grid targets and cube force Jacobians retain their original order.
  - Dataset tensors remain on CPU; batch device transfers do not evict them.
    Base/addon NPZ arrays are read lazily, with addon keys taking precedence,
    and both archives close after loading each system. Grid targets are retained
    only for absolute loss. Atomic forwards transfer model inputs and weights.
    Model XC evaluation returns energy and feature derivatives, with optional
    weight derivatives for the CPU/GPU RKS/UKS moving-grid gradient hooks.
  - Loaded checkpoint references are released after model/optimizer restoration.
    Checkpoint-size checks stream serialization into a byte counter rather than
    retaining a full serialized checkpoint in RAM.
- `model/`: neural model definitions; `--model NAME` → `model/NAME.py` with `Model`
  - `transformer+dense_mix_e3nn_4_vv10` accepts float64
    `[batch, 4 * EDGE_SIZE**3 + 1]`: the original four spatial channels,
    flattened in channel-major order, followed by the unweighted center VV10
    energy density (energy per volume in atomic units).
    The center network uses all five center values; the mixture gate also
    receives the VV10 center value and combines seven outputs (spatial network,
    center network, and five raw center values). Existing VV10 model parameters
    and checkpoints remain compatible.
    Training and dataset evaluation populate the input through `DataBaseVV10`.
    Model-SCF evaluation raises an error rather than use a non-VV10 channel.
  - `transformer+dense_mix_e3nn_4_scaled` keeps the original
    four-channel input without VV10. Four learnable scales, initialized to one,
    multiply the center-network inputs and raw center experts. Original-model
    checkpoints lack these parameters and are not directly compatible.
  - `transformer+dense_mix_e3nn_4_correct_5` uses the `cube5` input contract:
    four alternating corners and the center in `ModelClass.CUBE_INDEX` order
    `[0, 8, 13, 24, 20]`, with `cube_type="cube5"` and `cube_size=5`.
    Each spacing-normalized e3nn expert uses those five points; the center
    branch and six-way output mixture are unchanged. `EDGE_SIZE=3` is required.
    This variant requires a fresh checkpoint. Its e3nn experts use the same
    point ordering when selecting their geometry through `point_indices`.
- `*.json`: dataset/split definitions (`gmtkn-def2`, `gmtkn-diet30-def2`,
  `gmtkn-diet100-def2`, `dft-fitset-def2`)
- PySCF CCSD(T) intermediate files: vendor-like scientific code — patch minimally

### GPU SCF XC profiling

`setup_gpu_test_job CPU_MEMORY GPU_MEMORY [USE_NUMBA]` exports its second
argument as `MAX_MEMORY_GPU` as well as using it for the free-GPU-memory
selection threshold. `run_test_job` forwards it as `--max_memory_gpu` (MB),
defaulting to 4000 without GPU setup. An explicit `--max_memory_gpu` in
`run_test_job` arguments comes last and overrides this value; GPU selection
still uses its original threshold in MiB.

Set `DFT2CC_PROFILE_XC=1` before the existing test command to log stage totals
at INFO verbosity for every modified GPU RKS/UKS effective-potential evaluation.
The default is `0` (no events, synchronization, or profiling output).
This profiles SCF integration only, not the separate nuclear-gradient hooks.
`scripts/test/test.bash` maps the selected GPU to its NUMA node and launches the
Python test with `numactl --cpunodebind` and `--preferred`, matching training.
Stages cover setup, cube coordinates, AO evaluation, density, component XC
functionals, cube reshaping, model forward/backward plus DLPack exchange,
XC contraction, AO weighting, matrix GEMM, and symmetrization/orbital
unsorting. Counts for per-block stages are block counts; wall and GPU elapsed
seconds are summed per stage.
Each report also lists every block's `base_grids` (integration centers) and
`cube_points` (expanded AO evaluation points), including the final partial block.
Block records are printed after timing, not inside the integration loop.
The former matrix-assembly stage is now split into `AO weighting` and
`matrix GEMM`; UKS totals include both spins. Both hooks use the original
float64 `cp.dot` followed by addition into the potential matrices. The
`matrix GEMM` timer includes both the matrix product and this addition;
direct cuBLAS accumulation has been rolled back.
AO evaluation and weighted-AO scratch storage are reused across blocks, growing
only when needed. The AO buffer is local to one integration call and its host
allocation time is reported separately.
UKS processes alpha then beta through the same scratch buffer; `AO weighting`
and `matrix GEMM` therefore each have two calls per block in UKS (one in RKS).
Their total times still include both spins. All scratch storage is local to one
integration call; no AO cache or additional screening approximation is introduced.
The previous `AO scratch` interval is split into `block handoff`,
`AO scratch allocation`, and `AO scratch check`. Allocation timing is emitted
only when storage is actually allocated or grown, so its call count records the
allocation count. `AO weight preparation` covers density-channel half weighting
and layout bookkeeping; `AO weighting` covers the native `_scale_ao` call.
After matrix assembly, caller AO/weight views are explicitly released and timed
as `caller release`. When the generator resumes, it releases its retained block
arrays under `generator release` before constructing the next block; host
deletion time is reported separately from the boundary's synchronization wait.
Input-buffer allocation host time is also reported separately from AO evaluation.
Deleting references does not guarantee immediate device-memory reclamation;
CuPy's memory pool and stream ordering still apply. First-block AO/weight
shapes, byte strides, dtypes, contiguity flags, and scratch bytes are printed
after timing. No layout copies,
custom weighting kernels, or screening changes are enabled by this diagnostic.

Profiling joins the current CuPy and PyTorch streams and synchronizes at every
existing boundary; the separate timings add no boundaries. Stage wall times
exclude the measured host-only operations and synchronization wait, both of which
are logged separately. GPU elapsed time includes host launch gaps, not just
kernel execution. The final report records free GPU memory and CuPy/PyTorch
allocator usage once per integration call.
This deliberately perturbs overlap and adds overhead: use it to locate expensive
stages, then disable it for throughput comparisons. Compare warmed-up SCF
iterations separately from the first call, which can include model compilation.
Stage wall totals exclude profiler bookkeeping, logging, and the initial stream
drain, so they need not equal the enclosing `vxc` timer exactly.

### Top-level entry points

Validation CSV cleanup: `python scripts/clean_validation_csv.py --dry-run`
recursively previews removal of rows whose `scf_d3bj_ene` is empty or whitespace
under `validate/def2-QZVP(D)_atom-*`. Use `--apply` to rewrite affected files;
without either flag it only previews. Each removed row and a summary are printed.
Missing-column files are reported and skipped; malformed rows raise an error.
Nonempty values (including `0` and literal `NaN`) are retained. Retained CSV
records keep their original formatting. Writes use atomic replacement and preserve
permission bits; run only when validation writers are stopped. No backups are
created, and failures may occur after earlier files have been updated.

- `gen_data.py`: molecule selection → `gen_mole()` → optional MD/rotation →
  `Grid` → `cc(..., unrestricted=unrestricted)` → `.npz` grid data.
  It passes `unrestricted=False` for zero spin and `True` otherwise.
  - `cc()` calls VV10 helpers in `utils/reference/reference_vv10.py` and
    saves SCF-VV10 energy,
    `dm1_scf_vv10`, features, energy densities, and training gradients in the
    main archive. It also saves post-DFT VV10 results based on `dm1_dft`, and
    separate VV10 results based on `dm1_zmp` with `_zmp`-suffixed keys.
    The helper separates `get_post_vv10_data()` and `get_scf_vv10_data()`.
    Shared B3LYP SCF and finite-difference helpers live in
    `utils/reference/reference_b3lyp.py`.
    `get_scf_vv10_data()` skips energy-density components and gradient labels
    in evaluation mode. ZMP completion calls `get_post_vv10_data()` at the ZMP
    density and adds the `_zmp` suffix to its output fields; it computes the
    explicit VV10 gradient without SCF-VV10 or gradient checks for that density.
    Existing cached SCF-VV10 ZMP fields are preserved, not refreshed.
    The existing-cache branch uses the same helper when completing ZMP data.
    Comparisons report B3LYP and SCF-VV10
    integrated absolute density differences against cached `dm1_cc` (electrons).
    SCF-VV10 uses exact Coulomb/exchange integrals and the supplied grid for
    both XC and NLC. Its energy density uses the same coordinates, ordering,
    and weights as the density comparisons. Weights are loaded from the cache
    and must match the rebuilt grid's shape.
  - Default VV10 results use the converged `dm1_scf_vv10` for all grid labels.
    `exc_scf_vv10_grid` is the VV10 energy density; `tol_scf_vv10_grids` includes
    all B3LYP energy-density components at that density plus VV10.
    `rho_cube_scf_vv10`, `grad2force_scf_vv10`, and
    `grid_weight_response_scf_vv10` use the same density.
    `dft_scf_vv10` training uses these fields with `e_scf_vv10` and `grad_scf_vv10`;
    `zmp_vv10` evaluation uses the SCF-VV10 reference as well.
    `dft_post_vv10` uses `rho_cube_dft`, `e_post_vv10`, and
    `grad_post_vv10`; its grid target subtracts `exc_post_vv10_grid` from
    `tol_delta_grids`. Its gradient combines the cached B3LYP gradient with the
    explicit fixed-density VV10 gradient, without VV10 orbital response.
    Evaluation stores the energy and VV10 grid but skips the gradient.
    Existing archives must be regenerated or completed to update these fields.
    The standalone `check_post_vv10_gradient()` compares the relaxed B3LYP+VV10
    and B3LYP gradients against finite differences, reconverging B3LYP at each
    displaced geometry; it does not check the fixed-density label.
    `tests/test_post_dft_vv10_gradient.py` also checks the explicit VV10 gradient
    with a fixed AO density matrix and rebuilt displaced grids.
    ZMP results include `grad_post_vv10_zmp`, the sum of `grad_zmp` and the
    explicit fixed-density VV10 gradient, but omit SCF-VV10, finite-difference
    checks, and density comparisons; energy comparisons remain enabled.
    `grad_scf_vv10` uses PySCF's SCF-VV10 gradient.
    SCF-VV10 uses tight SCF tolerances and moving-grid response; force
    generation requires converged wavefunctions even when optional evaluation
    convergence checks are disabled.
    Gradients have shape `(natm, 3)`, in Hartree/Bohr; forces are their negatives.
    The post-DFT finite-difference helper remains available for comparisons but
    is not called by the default generator.
    The VV10 energy-density weighted integral is checked against PySCF
    `nr_nlc_vxc` on the same
    density and grid (`rtol=1e-10`, `atol=1e-12` Hartree); mismatches are errors.
    `exc_scf_vv10_grid` is energy per volume in atomic units. Cached completion
    preserves fields not recomputed by the selected policy.
- `train.py`: train/eval list setup → `train_model()`
- `test.py`: checkpoint loading and RKS/UKS model validation
  - `--test_mode post-b3lyp` evaluates the model once on cached `dm1_dft`,
    using the B3LYP baseline. `--test_mode post-b3lyp-d3` uses that same
    density and reports `E_B3LYP + E_D3BJ + E_model[rho_B3LYP]` in
    `scf_d3bj_ene`; `scf_ene` remains the energy without D3BJ.
    The D3 mode uses B3LYP D3BJ damping unless all six custom D3 parameters
    are supplied.
    `--test_mode post-b3lyp-nl` also uses the B3LYP density and includes
    the cached post-SCF VV10 correction in `scf_ene`.
    `--test_mode post-b3lyp-vv10` uses cached `dm1_scf_vv10` with the
    B3LYP+VV10 baseline. None of these modes runs model SCF; `--max_cycle` is
    ignored for model evaluation.
  - In the default `--test_mode scf`, `--baseline b3lyp-nl` evaluates VV10
    once on the final model density without updating the reference cache.
    The `${load}-nl` CSV retains model convergence and stores the corrected
    energy in both `scf_ene` and `post_scf_vv10_ene`. The `-vv10` baselines
    instead include the VV10 potential during SCF.
  - All post-SCF modes read and write only `${name}_dft.npz` in `DATA_TEST_PATH`
    (default `data/test/`), never training-data or addon caches.
    If the file or requested density/energy pair is missing, plain B3LYP or
    B3LYP+VV10 reference SCF runs with the requested grid level (RKS or UKS).
    Reference SCF uses GPU when CUDA is available, respecting `--cpu`; otherwise
    it uses CPU. Cached density matrices remain NumPy arrays on disk.
    The directory and file are created as needed. B3LYP saves `dm1_dft-b3lyp`,
    `dm1_dft`, and `e_dft-b3lyp`; VV10 saves `dm1_scf_vv10` and `e_scf_vv10`.
    Updates are atomic, preserve existing fields, and are reused on later runs.
    Unconverged references raise an error without being cached.
    These energy-only modes require the cached molecular orientation and reject
    nuclear gradients and rotation options.
  - Post-SCF CSVs retain the existing energy columns, add `test_mode`, and leave
    `converged` empty (no model SCF was attempted). The output model label is
    `${load}-${test_mode}`, isolating CSVs and continuation from model SCF.
    Use that label as `collect_info.py --model_load`; checkpoint loading still
    uses the original `--load`. For example, `--load atom-393567 --load_epoch 1115
    --test_mode post-b3lyp` writes under
    `validate/${basis}_atom-393567-post-b3lyp/1115/`.
  - `scripts/test/test_diet100.bash` accepts `TEST_MODE=post-b3lyp-d3` for
    either checkpoint; it uses standard B3LYP-D3BJ parameters for that mode.
    Model selections 0 and 1 default to `post-b3lyp`, and selection 2 to `scf`.
    Other `TEST_MODE` values can also override these defaults.
- `benchmark_dft.py`: baseline DFT benchmarking
- `d3_para.py`: D3 parameter fitting/testing
- `collect_info.py`: collect validation CSV summaries using the shared
  `AU2KCALMOL` conversion from `helper/units.py` (previously 627.5094740631).
  Importing it now initializes `cc2cc.utils` and its scientific dependencies.
  Existing completed cache entries and saved summaries are not recalculated
  unless `--refresh` is supplied.
  The density-effects analysis script also uses `Collect_info.subset_alias()`.
  - Select the corrected model energy with
    `--energy_column post_scf_vv10_ene` (Python:
    `Collect_info(..., energy_column="post_scf_vv10_ene")`).
    The default is `scf_d3bj_ene`, preserving automatic D3BJ correction.
    Other columns must already be present and are reported under their own names;
    no D3BJ correction is generated. Non-default selections use separate completion
    cache entries and summary backups, but keep the same input CSV path.
  - `scripts/calculator/calculator_diet100.bash` accepts
    `model:epoch:energy_column[:note]` entries in `model_load_epoch_pairs`, for
    example `atom-dft:1000:post_scf_vv10_ene`; it forwards the energy column to
    the collector and displays an optional note in the results table.
  - All `scripts/calculator/calculator*.bash` scripts accept `--refresh`, for
    example `bash scripts/calculator/calculator.bash --refresh`, to recompute
    results instead of reusing completed cache entries.
- `scripts/submit_direct_array_per_gpu.py`: per-GPU job dispatch helper. GPU probes
  sample roughly once per second for `--probe-timeout-sec` (default 60 seconds)
  after starting, with roughly up to two extra seconds for clock rounding and
  the final sampling interval. Selection uses
  minimum sampled free memory (`--min-free-memory`, GiB) and maximum sampled
  power (`--max-gpu-power`, watts), not averages. Peaks between samples can be
  missed; measurements do not reserve GPU resources. The total wait is bounded
  by twice the sampling duration plus 10 seconds to allow queue/startup time;
  incomplete probes are rejected.

- `scripts/gen_data/gen_data_direct.bash`: submit from the repository root with
  `sbatch scripts/gen_data/gen_data_direct.bash`. Slurm runs one generator per
  array task: `MP_NUMBER=SLURM_ARRAY_TASK_ID` and `MP_TOTAL=SLURM_ARRAY_TASK_COUNT`.
  Use contiguous, zero-based arrays (for example `0-3%1`); there is no Bash
  worker loop or standalone fan-out. Generation and `scripts.gen_check` apply
  `train_exclude` from the generation config before selecting training molecules.

- `scripts/gen_data/gen_data_direct_gpu.bash`: on DGX1, generate the training
  split in `gen_mol2.json` with `CUDA_VISIBLE_DEVICES=0 bash
  scripts/gen_data/gen_data_direct_gpu.bash`. It uses the CUDA-enabled PySCF
  environment and writes to `data/grids_dft_response`. The generator's
  `--device cuda` runs `parallel_einsum` contractions (including those called
  by `w_einsum`) on GPU via PyTorch. PySCF integrals, solver operations outside
  these helpers, and fused W accumulation remain on CPU. Large contractions
  must fit in GPU memory. Select a GPU in coordination with other users.
  Generation uses `numactl --cpunodebind` and `--preferred` with the same
  DGX1 GPU-to-NUMA mapping as training. Both GPU indices and launcher-supplied
  GPU UUIDs are supported; unavailable NUMA binding aborts the launch.
  For multiple partitions, use
  `~/anaconda3/envs/pyscf-cuda12/bin/python scripts/direct_run_per_gpu.py
  --script gen_data/gen_data_direct_gpu.bash --array 0-3%1 --gpus 0,3`;
  arrays must be contiguous and zero-based. Launcher tasks default to 32 CPU
  threads; standalone runs default to eight. `PYSCF_MAX_MEMORY` defaults to
  120000 MB; use `NUMBER_OF_THREADS` for a
  standalone run or the launcher's `--cpus-per-task` to change the thread count.
  `PYSCF_MAX_MEMORY` and `PYSCF_TMPDIR` can be set for either launch method.
  Inspect each task's final `Error molecule` list, since per-molecule errors
  reported by `gen_data.py` do not make its process exit nonzero.

- `scripts/direct_run_per_gpu.py`: background-by-default, single-host alternative without
  Slurm. For example:
  `python scripts/direct_run_per_gpu.py --script test/test_diet100.bash --gpus 0,1`.
  To run the intermolecular validation array, use
  `python scripts/direct_run_per_gpu.py --script test/test_intermol.bash --gpus 0`.
  Uses the script's array and CPU directives (`--array` overrides the array),
  supplies `MODEL_INDEX`, `SLURM_ARRAY_TASK_ID`, `SLURM_ARRAY_TASK_COUNT`, and
  `SLURM_CPUS_PER_TASK` for the existing Bash helpers, and binds each job to a
  GPU UUID. The array's `%limit` sets the maximum concurrent jobs per GPU
  (`--array-concurrency` overrides it; `CC2CC_ARRAY_CONCURRENCY` in
  `scripts/cluster.local.sh` supplies the wrapper's default). Without a limit,
  one job runs per GPU. `CC2CC_MIN_SLOTS` sets the wrapper's minimum-slot
  requirement and must not exceed the effective concurrency limit. The
  cluster-local generator leaves the job script's array limit unchanged unless
  an override is entered.
  Optional `--time-array` prioritizes longer tasks and skips zero runtimes; the
  task count remains the size of the configured array before filtering.
  The memory filter (default 15 GiB) uses the latest reading. The optional
  `--max-gpu-power` filter uses the arithmetic mean of 11 readings taken at
  one-second intervals over 10 seconds, in watts. Each power check therefore
  takes at least 10 seconds. Neither filter reserves a GPU; coordinate GPU
  ownership with other users.
  Add `--wait-for-gpu` to retain selected GPUs even if they initially fail
  the filters; the launcher polls them at `--poll-interval` (default 5 seconds)
  and starts queued jobs as GPUs become eligible. Without the option, initially
  ineligible GPUs are excluded and an empty selection fails immediately.
  Waiting requires `nvidia-smi`; it does not reserve GPUs or detect all external
  jobs, and thresholds should be chosen for the workload.
  With no `--gpus`, respects `CUDA_VISIBLE_DEVICES` or discovers all local GPUs.
  Use `--cpu` for CPU jobs to skip GPU discovery and all GPU resource checks,
  regardless of `CUDA_VISIBLE_DEVICES`. The array limit or `--array-concurrency`
  then limits the total number of simultaneous jobs, not jobs per GPU.
  CUDA visibility is inherited; the job script must itself use CPU computation.
  `--cpu` cannot be combined with `--gpus`, `--wait-for-gpu`, or `--max-gpu-power`.
  If `nvidia-smi` is missing, it warns and skips GPU selection and filters;
  jobs inherit CUDA visibility and must choose their own device. In that mode,
  the array limit or `--array-concurrency` is a global limit (default 1).
  `--dry-run --gpus 0,1` previews without probing `nvidia-smi`, so it may not
  reflect the fallback; it does not access GPUs, write files, or execute jobs.
  Default run log directories use the run's timestamp.
  `[TASK-LOG]` lines show the actual stdout/stderr paths for test jobs and
  `gen_data_direct.bash`; `[LAUNCHER-LOG]` identifies the launcher log itself.
  Per-job PySCF scratch directories use `PYSCF_TMPDIR`, `TMPDIR`, or repository
  `tmp` (retained for inspection).
  `--log-dir` must name a new directory. Job failures are logged and produce a
  nonzero worker exit status, saved in `exit-code`. By default the command returns
  after starting a detached launcher; its stdout/stderr go to `launcher.log`
  and its PID is saved in `launcher.pid` inside the run's log directory.
  Monitor with `tail -f <log-directory>/launcher.log`; stop with
  `kill -TERM <launcher-pid>` (also terminates active job process groups).
  The matching `[STOP] kill -TERM <launcher-pid>` command is recorded in `launcher.log`.
  The initial command's success means the launcher started, not that jobs passed.
  Use `--foreground` to stay attached and receive the final job exit status directly.
  For force testing, use `--script test/test_force.bash --gpus 0`;
  its array runs one job with 20 CPU threads. The `force` molecule profile selects
  `molecule_Force` and redirects calculation output to
  `log/detail/<checkpoint>/<epoch>/<basis>/Force_0.out` and `.err`, like the
  other profiles.
  For rotation checks, use `--script test/test_rotate.bash --gpus 0`.
  The `rotate` profile selects `molecule_Rotation` from `rotation-def2.json`:
  the CH4, H2O, open-shell OH, HAL59-BrBr_FCCH, and W4_11-sif4 center geometries
  from `force-def2.json`, each in its reference orientation and eleven fixed
  rotations. `rotation_validation.orientations` lists the active rotations
  about the origin in application order (angles in degrees, coordinates in
  Angstrom). Charges, spins and atom order are preserved. Distinct molecule
  names keep results for all 60 geometries.
  The script defaults to energy-only evaluation (`IF_GRAD=0`); optionally use
  `IF_GRAD=1 GRID_RESPONSE=1` for moving-grid response, or
  `GRID_RESPONSE=0` for fixed-grid gradient evaluation.
  `ROTATION_SET` overrides the selected molecule/group. No extra runtime
  rotation is applied. Rotations rebuild atom-centered quadrature grids;
  numerical energy differences therefore include grid discretization effects.
  Matching rotation energies/forces are not asserted automatically.
  `scripts/rotation_validation.py` and `notebooks/dgx1_test_rotate.ipynb`
  read the rotation CSV and report energy differences and optional gradient
  covariance (`g_rotated = g_reference @ R.T`).
  `notebooks/dgx1_test_force.ipynb` reads a force CSV, uses `force-def2`, and
  checks Cartesian finite differences only when all required converged runs are available.
  Both are analysis-only: incomplete runs are skipped or reported as PENDING,
  and neither notebook launches SCF. CSVs do not record the numerical settings
  or SCF tolerances; verify these separately.
  Dry runs always stay foreground.

### Script directories (Slurm/HPC)
`scripts/train/`, `scripts/test/`, and `scripts/work/` assume local paths
(`~/anaconda3/envs/pyscf`, `~/backup-hd/tmp`, jemalloc). Keep those assumptions
out of importable Python modules.

## Data & Checkpoint Conventions
| Item | Default | Override |
|---|---|---|
| Main project path | repo root via `env_var.MAIN_PATH` | `DFT2CC_MAIN_PATH` |
| Training/grid data | `data/grids_dft` | `DFT2CC_DATA_DIR` |
| Test data | `data/test` | `DFT2CC_DATA_TEST_DIR` |
| Checkpoints | `checkpoints/checkpoint_<save_dir>` | `--load <save_dir> --load_epoch <epoch>` |

- `scripts/gen_data/gen_data_direct.bash` and
  `scripts/gen_data/gen_data_direct_gpu.bash` generate CCSD(T) response-density
  data in `data/grids_dft_response`, leaving existing `data/grids_dft` archives
  untouched. Set `DFT2CC_DATA_DIR=grids_dft_response` when consuming the data.

- Dataset names: `gmtkn-def2`, `gmtkn-diet30-def2`, `gmtkn-diet100-def2`, `dft-fitset-def2`
- Basis names: `def2-QZVPPD`, `def2-TZVPPD`, `def2-QZVP(D)`

### Training Logs and Loss Snapshots
- The run-by-run log review, settings, loss scales, and observed outcomes are in
  [`docs/training_summary.md`](training_summary.md). This is the training log
  summary (also discoverable as “training.md”); update it when reviewing new
  `log/train-*.log` files.
- `--load <save_dir> --load_epoch N --if_resume 1` restores the model and
  optimizer after completed epoch N and starts training at N + 1. Scheduler
  progress is reconstructed using N + 1 completed epochs and the current
  schedule/data settings; those settings must match for schedule continuity.
- `log/train-<run-id>.log`: startup arguments and dataset sizes, checkpoint path,
  and epoch-level train/eval loss, learning rate, and elapsed-time summaries.
- `checkpoints/checkpoint_<save_dir>/loss/train-<epoch>.csv` and
  `eval-<epoch>.csv`: per-sample loss records for the training and evaluation
  sets. The run identifier in the log often matches the checkpoint directory;
  verify the recorded checkpoint path and arguments when associating artifacts.
- Loss CSVs are written when a best-loss metric improves or the checkpoint
  stride is reached (`eval_step * 32`). For `cosine_warm`,
  the last scheduled evaluation before each LR restart forces a checkpoint
  and loss CSVs, without adding evaluations outside `eval_step`. With
  zero-based epoch labels, `cosine_T=160`, `cosine_T_mult=2`, and `eval_step=5`
  produce pre-restart checkpoints at 155, 475, 1115, etc. If a cycle's final
  low-LR update falls on a scheduled evaluation, that epoch is saved instead;
  its optimizer LR already holds the next cycle's LR.
  Loss CSVs are not necessarily emitted at
  every logged evaluation. The last CSV epoch can therefore precede the last
  epoch in the log and should not be treated as proof that training stopped.
- Interpret zero-valued loss columns with the run configuration and loss
  construction in `cc2cc/utils/ModelClass.py`; a CSV value alone does not show
  whether that component was active for the run.

#### Updating `training_summary.md`
- Retain existing run entries unless a log is confirmed corrupted. Treat logs
  identified as corrupted by the user as excluded: remove their runs from all
  summary tables and related findings, but do not modify or delete the source
  logs.
- If a run's source log is absent, do not update that run's summary entry;
  retain its existing values and mark unavailable evidence as `unavailable`
  rather than inferring it.
- Blacklist these user-designated logs from future scans and summary updates:
  `train-486544.log`, `train-482430.log`, `train-2717080.log`,
  `train-2765168.log`, `train-2760299.log`, `train-481073.log`,
  `train-488161.log`, and `train-3209615.log`. Exclude them even when they
  match the date or epoch criteria.
- For new additions, include a run only after its log records an epoch greater
  than 250. Do not include lower-epoch or no-epoch runs in the summary tables.
- Report `Train / eval samples` as real molecule counts, not counts inflated
  by appended single-atom copies. For logged training counts, subtract
  `append_mol0` times the number of single-atom systems; for example, 572
  entries with `append_mol0=9` and 55 single-atom systems represent 77 real
  molecules. Keep eval counts in real molecules as well.
- For logs not identified by the user, call them corrupted only with objective
  evidence of damage or internal inconsistency that prevents reliable
  interpretation. Failure, interruption, missing data, unusual metrics, or
  matching logs alone are not proof of corruption; report them as diagnostics
  or anomalies.
- Do not change the structure of `training_summary.md` unless asked.
- Sort run tables by Split in ascending order, then Seed in ascending order,
  then Run ID ascending as a tie-breaker. For tables without Split and Seed
  columns, use the same run order as the run-settings table.
- Re-scan every top-level regular `log/train-*.log` modified within the last
  30 days; do not traverse `log/trash/`.
- For eligible runs, include finished and running logs regardless of
  completion status. Report unconfirmed status separately; do not infer
  completion from a missing process.
- For status, report `Running` or `Finished` based on process/termination
  evidence; an exact timestamp is not required. Do not use `Unconfirmed`
  solely because no terminal marker is present when current process status can
  be checked.
- For included runs that logged `DONE`, update matching checkpoint entries in
  [`test_diet100_post_scf.bash`](../scripts/test/test_diet100_post_scf.bash),
  [`test_diet100_scf.bash`](../scripts/test/test_diet100_scf.bash),
  [`calculator_diet100_post_scf.bash`](../scripts/calculator/calculator_diet100_post_scf.bash),
  and [`calculator_diet100_scf.bash`](../scripts/calculator/calculator_diet100_scf.bash).
  Use verified available checkpoints and matching model IDs and epochs across
  each test/calculator pair; preserve existing entries and do not launch jobs.
- After completing and validating updates, report the changes. Stage and
  commit only `training_summary.md` and the four scripts above, and only with
  explicit approval. Do not commit unrelated files or push unless explicitly
  requested.
- Record each run's training-process PID in the outcomes table, linking to its
  `PID:` log line. If the log or PID evidence is unavailable, say `unavailable`;
  do not infer a PID from the run ID or filename.
- Preserve original line numbers. For training logs, filter output with
  `rg -iv 'warning|key|Loading|Adjusted' <log> | sed '/^$/d'` and note that
  excluded lines were not analyzed.
- Keep one row per included log in each focused table (run settings, loss
  settings, effective weighting, and outcomes), with workspace-relative source
  links. Record `loss_type`, `normal_type`, each `loss_multiplier*`, enabled
  loss terms, `if_relative_weight*` switches, `append_mol0`, and
  `mol0_weighting`. Energy loss is always included; derive E/Abs/At/G in that
  order from the loss construction and logged `if_abs`, `if_atomic`, and
  `if_grad` values. Treat `append_mol0` as extra copies beyond the original
  entry and report `1 + append_mol0` total occurrences per single-atom system;
  include `mol0_weighting` separately as its per-sample data weight.
- Do not equate relative-weight flags with effective weighting: inspect the
  logged `Adjusted scale` coefficients for the relevant components, summarize
  nonzero/zero counts and ranges, and note data-dependent disabling. These
  coefficients are printed before multiplication by `data_weight` and match
  the broad `Adjusted` filter, so inspect their numbers separately and report
  only summaries with workspace-relative source line links. Compare against
  configured multipliers: a constant energy scale of 1 with multiplier 1 does
  not demonstrate energy-relative weighting. Document discrepancies between
  flags and scales rather than copying the flags into the effective-weighting
  field.
- Include distinct runtime terminations and numerical diagnostics separately;
  distinguish missing completion markers from explicit failures.
- Use descriptive link labels such as
  `[input](../log/train-1232817.log#L12)` instead of nesting a filename
  reference after the word input; keep standalone evidence labels short (for
  example, `[L1027](../log/train-1232817.log#L1027)`).
- Verify every cited log line exists and the tables cover all included logs.
  Use relative Markdown links such as
  `[L1027](../log/train-4113237.log#L1027)`, not absolute server paths.
  In VS Code, Ctrl+click a link in the Markdown source or click it in the
  preview to open the workspace file at that line.

## Full Environment Variables
| Variable | Purpose |
|---|---|
| `DFT2CC_MAIN_PATH` | override repository root |
| `DFT2CC_DATA_DIR` | data subdirectory under `data/` |
| `DFT2CC_DATA_TEST_DIR` | test-data subdirectory under `data/` |
| `DFT2CC_EDGE_SIZE`, `DFT2CC_EDGE_LEN` | cube/grid stencil settings |
| `CUDA_VISIBLE_DEVICES`, `NUMBER_OF_GPU` | GPU selection and DDP sizing |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `NUMBA_NUM_THREADS` | CPU threading |
| `PYSCF_MAX_MEMORY`, `PYSCF_TMPDIR` | PySCF memory and scratch location |
| `PYTORCH_CUDA_ALLOC_CONF` | CUDA allocator tuning for large training jobs |
