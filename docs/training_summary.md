# Training log summary

## Training run summary

This summary retains earlier reported runs except those on the user blacklist. The five top-level regular logs modified within 30 days were re-scanned on 2026-12-07. Four eligible present logs all recorded an epoch greater than 250 and all recorded `DONE` at the snapshot; `3372608` failed without logging an epoch above 250. These are log snapshots, not final results. Historical entries whose source logs are absent remain unchanged. Filtered scans excluded lines matching `warning|key|Loading|Adjusted`; excluded lines were not analyzed. `Adjusted scale` coefficients were examined separately.

### Run and loss settings

The seven eligible present runs use the `transformer+dense_mix_e3nn_4_correct` model, `b3lyp`, `gmtkn-def2`, `def2-QZVPPD`, target `tol_delta_grids`, CUDA/float64, AdamW (`lr=3e-4`), cosine warm restarts (`T=160`, multiplier 2, minimum LR `1e-8`), a 2400-epoch limit, and evaluation every 5 epochs. They use `MSELoss` / `L1Loss`, with energy, absolute-grid, atomic, and gradient terms enabled and multipliers 1 / 0.01 / 1 / 1; relative-weight flags are true / false / true / false. ZMP response is disabled; its multiplier and `zmp_ov_loss_multiplier` are 1. All use `append_mol0=9` (10 total occurrences per single-atom item) and `mol0_weighting=4` per occurrence. Per-run evidence appears in each table row. Older retained records remain historical; 3037335 used the `scaled` model suffix.

| Run | Model | Input | Split | Seed | Train / eval real molecules | Settings evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [3037335](../log/train-3037335.log#L2) | scaled | `dft_vv10` | `mol2_add_ex1.json` | 0 | 77 / 31 | [shared settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19) |
| [377224](../log/train-377224.log#L2) | correct | `dft_vv10` | `mol2_add_ex1.json` | 0 | 77 / 31 | [arguments](../log/train-377224.log#L15), [loss](../log/train-377224.log#L33) |
| [2770481](../log/train-2770481.log#L3) | correct | `dft_post_vv10` | `mol2_add_ex1.json` | 1 | 77 / 31 | [arguments](../log/train-2770481.log#L19), [loss](../log/train-2770481.log#L38) |
| [518279](../log/train-518279.log#L2) | correct | `dft_vv10` | `mol2_add_ex1.json` | 2 | 77 / 31 | [arguments](../log/train-518279.log#L15), [loss](../log/train-518279.log#L33) |
| [377929](../log/train-377929.log#L2) | correct | `dft_vv10` | `mol2_add_ex2.json` | 0 | 84 / 31 | [arguments](../log/train-377929.log#L15), [loss](../log/train-377929.log#L33) |
| [2771196](../log/train-2771196.log#L3) | correct | `dft_post_vv10` | `mol2_add_ex2.json` | 2 | 84 / 31 | [arguments](../log/train-2771196.log#L19), [loss](../log/train-2771196.log#L38) |
| [378911](../log/train-378911.log#L2) | correct | `dft_vv10` | `mol2_add_ex3.json` | 0 | 91 / 31 | [arguments](../log/train-378911.log#L15), [loss](../log/train-378911.log#L33) |
| [486832](../log/train-486832.log#L2) | correct | `dft_post_vv10` | `mol2_add_ex3.json` | 1 | 91 / 31 | [arguments](../log/train-486832.log#L34), [loss](../log/train-486832.log#L52) |
| [3444212](../log/train-3444212.log#L2) | correct | `dft_post_vv10` | `mol2_add_ex4.json` | 0 | 105 / 31 | [shared settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19) |
| [3449770](../log/train-3449770.log#L2) | correct | `dft_post_vv10` | `mol2_add_ex4.json` | 1 | 105 / 31 | [shared settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19) |
| [3362260](../log/train-3362260.log#L2) | correct | `dft_vv10` | `mol2_add_exf.json` | 0 | 126 / 31 | [shared settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19) |

### Effective weighting

For the four eligible present runs, printed energy scales range from 0.617 to 5398.218 and nonzero atomic scales from 26.589 to 272327.325. Energy and atomic scales are data-dependent; gradient and absolute-grid scales are constant at 1.000 and 0.010. Counts combine train and evaluation initialization records and precede multiplication by `data_weight`; each run has 30 zero atomic scales. For scale definitions and zero behavior, see current [loss-scale construction](../cc2cc/utils/DataBase.py#L461). Range endpoints appear in [energy minimum](../log/train-377224.log#L1104), [energy maximum](../log/train-377224.log#L373), [atomic minimum](../log/train-377224.log#L1181), and [atomic maximum](../log/train-377224.log#L569).

| Run | Energy nonzero / total | Atomic nonzero / total | Example scale |
| --- | --- | --- | --- |
| [3037335](../log/train-3037335.log#L133) | 108 / 108 | 78 / 108 | [scale](../log/train-3037335.log#L133) |
| [377224](../log/train-377224.log#L2) | 108 / 108 | 78 / 108 | [scale](../log/train-377224.log#L133) |
| [2770481](../log/train-2770481.log#L138) | 108 / 108 | 78 / 108 | [scale range](../log/train-2770481.log#L138) |
| [518279](../log/train-518279.log#L2) | 108 / 108 | 78 / 108 | [scale](../log/train-518279.log#L133) |
| [377929](../log/train-377929.log#L2) | 115 / 115 | 85 / 115 | [scale](../log/train-377929.log#L135) |
| [2771196](../log/train-2771196.log#L140) | 115 / 115 | 85 / 115 | [scale range](../log/train-2771196.log#L140) |
| [378911](../log/train-378911.log#L2) | 122 / 122 | 92 / 122 | [scale](../log/train-378911.log#L137) |
| [486832](../log/train-486832.log#L2) | 122 / 122 | 92 / 122 | [scale](../log/train-486832.log#L156) |
| [3444212](../log/train-3444212.log#L141) | 136 / 136 | 106 / 136 | [scale](../log/train-3444212.log#L141) |
| [3449770](../log/train-3449770.log#L141) | 136 / 136 | 106 / 136 | [scale](../log/train-3449770.log#L141) |
| [3362260](../log/train-3362260.log#L143) | 157 / 157 | 127 / 157 | [scale](../log/train-3362260.log#L143) |

### Outcomes

Recent-run losses are as printed, without logged units. For the archived 16:58 runs, the prior analysis identifies `Loss` and `Eval` as mean absolute energy errors in kcal/mol based on current logging code, although the exact source version used by each run was not established. Best evaluation is the best logged value, not necessarily the final checkpoint. The four eligible present runs all reached epoch 2400 and show a learning-rate restart to `3e-4`; their final losses are not the preceding epoch-2395 losses.

| Run | PID | Status at snapshot | Last epoch: train / eval | Best eval |
| --- | --- | --- | --- | --- |
| [3037335](../log/train-3037335.log#L2) | [3037353](../log/train-3037335.log#L68) | Finished ([DONE](../log/train-3037335.log#L1911)) | 2400: 6.69 / 16.6 ([epoch](../log/train-3037335.log#L1906)) | 4.41 ([best](../log/train-3037335.log#L1514)) |
| [377224](../log/train-377224.log#L2) | [377261](../log/train-377224.log#L68) | Finished ([DONE](../log/train-377224.log#L1920)) | 2400: 9.79 / 11.0 ([epoch](../log/train-377224.log#L1915)) | 4.51 ([best](../log/train-377224.log#L1480)) |
| [2770481](../log/train-2770481.log#L2) | [2770540](../log/train-2770481.log#L73) | Finished ([DONE](../log/train-2770481.log#L1933)) | 2400: 15.9 / 23.8 ([epoch](../log/train-2770481.log#L1928)) | 4.85 ([best](../log/train-2770481.log#L1597)) |
| [518279](../log/train-518279.log#L2) | [518367](../log/train-518279.log#L68) | Finished ([DONE](../log/train-518279.log#L1921)) | 2400: 15.0 / 27.2 ([epoch](../log/train-518279.log#L1916)) | 3.73 ([best](../log/train-518279.log#L1712)) |
| [377929](../log/train-377929.log#L2) | [378234](../log/train-377929.log#L68) | Finished ([DONE](../log/train-377929.log#L2000)) | 2400: 10.8 / 17.3 ([epoch](../log/train-377929.log#L1995)) | 4.32 ([best](../log/train-377929.log#L1763)) |
| [2771196](../log/train-2771196.log#L2) | [2771247](../log/train-2771196.log#L73) | Finished ([DONE](../log/train-2771196.log#L2026)) | 2400: 25.8 / 82.9 ([epoch](../log/train-2771196.log#L2021)) | 4.71 ([best](../log/train-2771196.log#L1520)) |
| [378911](../log/train-378911.log#L2) | [378938](../log/train-378911.log#L68) | Finished ([DONE](../log/train-378911.log#L2109)) | 2400: 10.7 / 7.84 ([epoch](../log/train-378911.log#L2104)) | 3.07 ([best](../log/train-378911.log#L1989)) |
| [486832](../log/train-486832.log#L2) | [515207](../log/train-486832.log#L87) | Finished ([DONE](../log/train-486832.log#L2164)) | 2400: 9.92 / 13.3 ([epoch](../log/train-486832.log#L2159)) | 2.36 ([best](../log/train-486832.log#L2084)) |
| [3444212](../log/train-3444212.log#L2) | [3444234](../log/train-3444212.log#L68) | Finished ([DONE](../log/train-3444212.log#L2276)) | 2400: 16.3 / 11.6 ([epoch](../log/train-3444212.log#L2271)) | 2.84 ([best](../log/train-3444212.log#L2122)) |
| [3449770](../log/train-3449770.log#L2) | [3449913](../log/train-3449770.log#L68) | Finished ([DONE](../log/train-3449770.log#L2311)) | 2400: 12.4 / 10.9 ([epoch](../log/train-3449770.log#L2306)) | 2.26 ([best](../log/train-3449770.log#L2195)) |
| [3362260](../log/train-3362260.log#L2) | [3362273](../log/train-3362260.log#L68) | Finished ([DONE](../log/train-3362260.log#L2494)) | 2400: 8.73 / 7.70 ([epoch](../log/train-3362260.log#L2489)) | 3.29 ([best](../log/train-3362260.log#L2407)) |

### Diagnostics

- Dataset initialization reports missing molecule files for [377929](../log/train-377929.log#L127) (`c2h6`), [2771196](../log/train-2771196.log#L132) (`c2h6`), [378911](../log/train-378911.log#L127) and [486832](../log/train-486832.log#L146) (`ch3nh2`, `c2h6`). These logs subsequently record epochs.
- Finished runs logged SwanLab upload errors, for example [377224](../log/train-377224.log#L1420), [377929](../log/train-377929.log#L1412), [378911](../log/train-378911.log#L1485), and [518279](../log/train-518279.log#L1396); all later logged upload completion and `DONE`. Runs [377929](../log/train-377929.log#L1604) and [378911](../log/train-378911.log#L1750) also reported unsupported NVML power collection.
- No NaN or non-initialization infinity diagnostics were found in the filtered scan.
- In the 16:58 snapshot, run 3362260 rose from Loss/Eval 0.728 / 3.67 at epoch 2395 to 8.73 / 7.70 at epoch 2400 while the logged learning rate restarted ([epoch 2395](../log/train-3362260.log#L2488), [epoch 2400](../log/train-3362260.log#L2489)). This coincidence does not establish causation.
- The 16:58 filtered-log scan found no `nan`, `non-finite`, `overflow`, or `underflow` diagnostics. It also found no non-finite values in the inspected checkpoint energy-error CSV snapshots; these checks did not cover excluded log lines or every checkpoint.
- In the 2026-12-02 scan, `Error molecule` lists appear in [377929](../log/train-377929.log#L128), [378911](../log/train-378911.log#L128), [2771196](../log/train-2771196.log#L133), and [486832](../log/train-486832.log#L147); their cause was not established.
- The four recent `DONE` runs show sharp loss increases alongside the epoch-2400 learning-rate restart; [2770481](../log/train-2770481.log#L1372) also shows a similar change around the restart at epoch 160. These coincidences do not establish causation. No non-finite epoch losses were found in the filtered recent-log output; excluded lines were not analyzed.
- Run [2770481](../log/train-2770481.log#L1629) increased sharply from Loss/Eval 0.293 / 6.08 at epoch 1115 to 19.9 / 44.6 at [epoch 1120](../log/train-2770481.log#L1630), alongside the first cycle restart to `3e-4`.
- Run [2771196](../log/train-2771196.log#L1686) reported unsupported NVML power collection, but continued recording epochs.
- Recent SwanLab upload failures followed by recovery appear in [377224](../log/train-377224.log#L1328), [518279](../log/train-518279.log#L1304), and [486832](../log/train-486832.log#L1647). Unsupported NVML power collection was reported by [377929](../log/train-377929.log#L1605) and [378911](../log/train-378911.log#L1751).
- [3372608](../log/train-3372608.log#L68) was modified within the recent 30-day scan but did not log an epoch greater than 250 and is therefore excluded from the run tables. Its process exited with status 1 ([failure](../log/train-3372608.log#L161)); this is a distinct runtime termination, not a retained training run. The archived traceback reports missing archive key `rho_cube_scf_vv10` ([traceback](../log/train-3372608.log#L160)).
- [gen_data-2435145-0](../log/gen_data-2435145-0.log#L1) is a 2026-12-04 `gen_mol2.json` data-generation run, not a training run, and is excluded from the training-run counts above. It uses `b3lyp`, `gmtkn-def2`, `def2-QZVPPD`, grid level 4, and CUDA/float64; it begins processing `W4_11-alcl_def2-QZVPPD` ([arguments](../log/gen_data-2435145-0.log#L1), [molecule](../log/gen_data-2435145-0.log#L53)).
- This log records converged SCF and CCSD calculations, but the CCSD(T) gradient stage warns that its Krylov true residual (`6.845e-09`) exceeds the requested tolerance (`1.0e-09`) and the solution may be inaccurate ([CCSD convergence](../log/gen_data-2435145-0.log#L347), [residual warning](../log/gen_data-2435145-0.log#L446)). The B3LYP force comparison is near numerical zero (`5.03e-16`), and the NLC energy check difference is zero ([force comparison](../log/gen_data-2435145-0.log#L1180), [NLC check](../log/gen_data-2435145-0.log#L1200)).
- ZMP runs for lambda 1, 2, 4, and 8 report final convergence ([1](../log/gen_data-2435145-0.log#L1209), [2](../log/gen_data-2435145-0.log#L1220), [4](../log/gen_data-2435145-0.log#L1231), [8](../log/gen_data-2435145-0.log#L1242)); at lambda 8, the Hartree difference from the CCSD target is `363.3760 kcal/mol`. The captured log ends immediately after lambda 16 starts, so its outcome and overall data-generation completion are unknown ([lambda 16 start](../log/gen_data-2435145-0.log#L1252)).

## How to update this file

- Retain existing run entries unless a log is confirmed corrupted. Treat logs identified as corrupted by the user as excluded: remove their runs from all summary tables and related findings, but do not modify or delete the source logs.
- If a run's source log is absent, do not update that run's summary entry; retain its existing values and mark unavailable evidence as `unavailable` rather than inferring it.
- Blacklist these user-designated logs from future scans and summary updates: `train-486544.log`, `train-482430.log`, `train-2717080.log`, `train-2765168.log`, `train-2760299.log`, `train-481073.log`, `train-488161.log`, and `train-3209615.log`. Exclude them even when they match the date or epoch criteria.
- For new additions, include a run only after its log records an epoch greater than 250. Do not include lower-epoch or no-epoch runs in the summary tables.
- Report `Train / eval samples` as real molecule counts, not counts inflated by appended single-atom copies. For logged training counts, subtract `append_mol0` times the number of single-atom systems; e.g., 572 entries with `append_mol0=9` and 55 single-atom systems represent 77 real molecules. Keep eval counts in real molecules as well.
- For logs not identified by the user, call them corrupted only with objective evidence of damaged or internally inconsistent content that prevents reliable interpretation. Failure, interruption, missing data, unusual metrics, or matching logs alone are not proof of corruption; report them as diagnostics or anomalies.
- Do not change the structure of this file unless asked.
- Sort run tables by Split in ascending order, then Seed in ascending order, then Run ID ascending as a tie-breaker. For tables without Split and Seed columns, use the same run order as the run-settings table.
- Re-scan every top-level regular `log/train-*.log` modified within the last 30 days; do not traverse `log/trash/`.
- For eligible runs, include finished and running logs regardless of completion status. Report unconfirmed status separately; do not infer completion from a missing process.
- For status, report `Running` or `Finished` based on process/termination evidence; an exact timestamp is not required. Do not use `Unconfirmed` solely because no terminal marker is present when current process status can be checked.
- For included runs that logged `DONE`, update the matching checkpoint entries in [test_diet100_post_scf.bash](../scripts/test/test_diet100_post_scf.bash), [test_diet100_scf.bash](../scripts/test/test_diet100_scf.bash), [calculator_diet100_post_scf.bash](../scripts/calculator/calculator_diet100_post_scf.bash), and [calculator_diet100_scf.bash](../scripts/calculator/calculator_diet100_scf.bash). Use verified available checkpoints and matching model IDs and epochs across each test/calculator pair; preserve existing entries and do not launch jobs.
- After completing and validating updates, report the changes. Stage and commit only this file and the four scripts listed above, only with explicit approval for that commit. Do not commit unrelated files or push unless explicitly requested.
- Record each run's training-process PID in the outcomes table, linking to its `PID:` log line. If the log or PID evidence is unavailable, say `unavailable`; do not infer a PID from the run ID or filename.
- Preserve original line numbers. For training logs, filter output with `rg -iv 'warning|key|Loading|Adjusted' <log> | sed '/^$/d'` and note that excluded lines were not analyzed.
- Keep one row per included log in each focused table (run settings, loss settings, effective weighting, and outcomes), with workspace-relative source links. Record `loss_type`, `normal_type`, each `loss_multiplier*`, enabled loss terms, `if_relative_weight*` switches, `append_mol0`, and `mol0_weighting`. Energy loss is always included; derive E/Abs/At/G in that order from the loss construction and logged `if_abs`, `if_atomic`, and `if_grad` values. For single-atom handling, treat `append_mol0` as extra copies beyond the original entry and report `1 + append_mol0` total occurrences per single-atom system; include `mol0_weighting` separately as its per-sample data weight. Do not equate relative-weight flags with effective weighting: inspect the logged `Adjusted scale` coefficients for the relevant components, summarize nonzero/zero counts and ranges, and note data-dependent disabling. These coefficients are printed before multiplication by `data_weight` and match the broad `Adjusted` filter, so inspect their numbers separately and report only summaries with workspace-relative source line links. Compare against the configured multipliers: a constant energy scale of 1 with multiplier 1 does not demonstrate energy-relative weighting. Document discrepancies between flags and scales rather than copying the flags into the effective-weighting field. Include distinct runtime terminations and numerical diagnostics separately; distinguish missing completion markers from explicit failures.
- Use descriptive link labels such as `[input](../log/train-1232817.log#L12)` instead of nesting a filename reference after the word input; keep standalone evidence labels short (for example, `L1027`).
- Verify every cited log line exists and the table covers all included logs. Use relative Markdown links such as `[L1027](../log/train-4113237.log#L1027)`, not absolute server paths. In VS Code, Ctrl+click a link in the Markdown source or click it in the preview to open the workspace file at that line.
