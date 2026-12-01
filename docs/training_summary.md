# Training log summary

## Training run summary

The tables combine seven runs from the current workspace scan at 17:30 HKT with four run records from the incoming-branch scan at 16:58 HKT. The current scan covered nine top-level logs (excluding `log/trash/`); two runs are omitted at the user's request. Four included runs had logged `DONE`, and three had active local training processes at that scan. The earlier scan covered 12 top-level logs; four runs were summarized, while seven with no recorded epoch and one interrupted run were omitted. Those four older run logs are not present in the current workspace, so their retained links may not resolve here. Each scan's statuses and metrics are snapshots, not current process status or final results. Filtered scans excluded lines matching `warning|key|Loading|Adjusted`; excluded lines were not analyzed. `Adjusted scale` coefficients were examined separately.

### Run and loss settings

All 11 runs use the `transformer+dense_mix_e3nn_4` model family, `gmtkn-def2`, `def2-QZVPPD`, target `tol_delta_grids`, CUDA/float64, AdamW (`lr=3e-4`, weight decay `1e-12`), cosine warm restarts (`T=160`, multiplier 2, minimum LR `1e-8`), 2400 epochs, and evaluation every 5 epochs. Model suffixes are `correct` except for 3037335 (`scaled`). All use `MSELoss` / `L1Loss`, with energy, absolute-grid, atomic, and gradient terms enabled and multipliers 1 / 0.01 / 1 / 1; relative-weight flags are true / false / true / false. The ZMP response term is disabled; `loss_multiplier_zmp_response` and `zmp_ov_loss_multiplier` are both 1. All use `append_mol0=9` (10 total occurrences per single-atom item) and `mol0_weighting=4` per occurrence; see the historical explanation below. Shared settings are evidenced by the retained [3037335 arguments](../log/train-3037335.log#L19) and [loss settings](../log/train-3037335.log#L33).

| Run | Model | Input | Split | Seed | Train / eval samples | Settings evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [377224](../log/train-377224.log#L2) | correct | `dft_vv10` | `mol2_add_ex1.json` | 0 | 572 / 31 | [arguments](../log/train-377224.log#L15), [loss](../log/train-377224.log#L33) |
| [3037335](../log/train-3037335.log#L2) | scaled | `dft_vv10` | `mol2_add_ex1.json` | 0 | 572 / 31 | [shared settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19) |
| [518279](../log/train-518279.log#L2) | correct | `dft_vv10` | `mol2_add_ex1.json` | 2 | 572 / 31 | [arguments](../log/train-518279.log#L15), [loss](../log/train-518279.log#L33) |
| [377929](../log/train-377929.log#L2) | correct | `dft_vv10` | `mol2_add_ex2.json` | 0 | 579 / 31 | [arguments](../log/train-377929.log#L15), [loss](../log/train-377929.log#L33) |
| [486544](../log/train-486544.log#L2) | correct | `dft_post_vv10` | `mol2_add_ex2.json` | 1 | 579 / 31 | [arguments](../log/train-486544.log#L102), [loss](../log/train-486544.log#L120) |
| [378911](../log/train-378911.log#L2) | correct | `dft_vv10` | `mol2_add_ex3.json` | 0 | 586 / 31 | [arguments](../log/train-378911.log#L15), [loss](../log/train-378911.log#L33) |
| [486832](../log/train-486832.log#L2) | correct | `dft_post_vv10` | `mol2_add_ex3.json` | 1 | 586 / 31 | [arguments](../log/train-486832.log#L34), [loss](../log/train-486832.log#L52) |
| [3444212](../log/train-3444212.log#L2) | correct | `dft_post_vv10` | `mol2_add_ex4.json` | 0 | 600 / 31 | [shared settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19) |
| [3449770](../log/train-3449770.log#L2) | correct | `dft_post_vv10` | `mol2_add_ex4.json` | 1 | 600 / 31 | [shared settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19) |
| [488161](../log/train-488161.log#L2) | correct | `dft_post_vv10` | `mol2_add_ex4.json` | 1 | 600 / 31 | [arguments](../log/train-488161.log#L35), [loss](../log/train-488161.log#L53) |
| [3362260](../log/train-3362260.log#L2) | correct | `dft_vv10` | `mol2_add_exf.json` | 0 | 621 / 31 | [shared settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19) |

### Effective weighting

For all runs, logged energy scales range from 0.617 to 5398.218 and nonzero atomic scales from 26.589 to 272327.325. Energy and atomic scales are data-dependent; gradient and absolute-grid scales are constant at 1.000 and 0.010. Counts combine train and evaluation initialization records and precede multiplication by `data_weight`; each run has 30 zero atomic scales. For scale definitions and zero behavior, see current [loss-scale construction](../cc2cc/utils/DataBase.py#L461). Current-run range endpoints appear in [energy minimum](../log/train-377224.log#L1104), [energy maximum](../log/train-377224.log#L373), [atomic minimum](../log/train-377224.log#L1181), and [atomic maximum](../log/train-377224.log#L569).

| Run | Energy nonzero / total | Atomic nonzero / total | Example scale |
| --- | --- | --- | --- |
| [377224](../log/train-377224.log#L2) | 108 / 108 | 78 / 108 | [scale](../log/train-377224.log#L133) |
| [3037335](../log/train-3037335.log#L133) | 108 / 108 | 78 / 108 | [scale](../log/train-3037335.log#L133) |
| [518279](../log/train-518279.log#L2) | 108 / 108 | 78 / 108 | [scale](../log/train-518279.log#L133) |
| [377929](../log/train-377929.log#L2) | 115 / 115 | 85 / 115 | [scale](../log/train-377929.log#L135) |
| [486544](../log/train-486544.log#L2) | 115 / 115 | 85 / 115 | [scale](../log/train-486544.log#L222) |
| [378911](../log/train-378911.log#L2) | 122 / 122 | 92 / 122 | [scale](../log/train-378911.log#L137) |
| [486832](../log/train-486832.log#L2) | 122 / 122 | 92 / 122 | [scale](../log/train-486832.log#L156) |
| [3444212](../log/train-3444212.log#L141) | 136 / 136 | 106 / 136 | [scale](../log/train-3444212.log#L141) |
| [3449770](../log/train-3449770.log#L141) | 136 / 136 | 106 / 136 | [scale](../log/train-3449770.log#L141) |
| [488161](../log/train-488161.log#L2) | 136 / 136 | 106 / 136 | [scale](../log/train-488161.log#L161) |
| [3362260](../log/train-3362260.log#L143) | 157 / 157 | 127 / 157 | [scale](../log/train-3362260.log#L143) |

### Outcomes

Current-run losses are as printed, without logged units. For the archived 16:58 runs, the prior analysis identifies `Loss` and `Eval` as mean absolute energy errors in kcal/mol based on current logging code, although the exact source version used by each run was not established. Best evaluation is the best logged value, not necessarily the final checkpoint. At epoch 2400, the current runs show a learning-rate restart to `3e-4`; their final losses are not the preceding epoch-2395 losses.

| Run | PID | Status at snapshot | Last epoch: train / eval | Best eval |
| --- | --- | --- | --- | --- |
| [377224](../log/train-377224.log#L2) | [377261](../log/train-377224.log#L68) | Finished ([DONE](../log/train-377224.log#L1920)) | 2400: 9.79 / 11.0 ([epoch](../log/train-377224.log#L1915)) | 4.51 ([best](../log/train-377224.log#L1480)) |
| [3037335](../log/train-3037335.log#L2) | unavailable | Running at 16:58 | 2035: 0.797 / 9.49 ([epoch](../log/train-3037335.log#L1813)) | 4.41 ([best](../log/train-3037335.log#L1513)) |
| [518279](../log/train-518279.log#L2) | [518367](../log/train-518279.log#L68) | Finished ([DONE](../log/train-518279.log#L1921)) | 2400: 15.0 / 27.2 ([epoch](../log/train-518279.log#L1916)) | 3.73 ([best](../log/train-518279.log#L1712)) |
| [377929](../log/train-377929.log#L2) | [378234](../log/train-377929.log#L68) | Finished ([DONE](../log/train-377929.log#L2000)) | 2400: 10.8 / 17.3 ([epoch](../log/train-377929.log#L1995)) | 4.32 ([best](../log/train-377929.log#L1763)) |
| [486544](../log/train-486544.log#L2) | [618358](../log/train-486544.log#L155) | Running at 17:30 | 460: 1.31 / 23.9 ([epoch](../log/train-486544.log#L1624)) | 10.5 ([best](../log/train-486544.log#L1597)) |
| [378911](../log/train-378911.log#L2) | [378938](../log/train-378911.log#L68) | Finished ([DONE](../log/train-378911.log#L2109)) | 2400: 10.7 / 7.84 ([epoch](../log/train-378911.log#L2104)) | 3.07 ([best](../log/train-378911.log#L1989)) |
| [486832](../log/train-486832.log#L2) | [515207](../log/train-486832.log#L87) | Running at 17:30 | 465: 1.52 / 15.7 ([epoch](../log/train-486832.log#L1637)) | 9.21 ([best](../log/train-486832.log#L1552)) |
| [3444212](../log/train-3444212.log#L2) | unavailable | Running at 16:58 | 325: 6.14 / 33.8 ([epoch](../log/train-3444212.log#L1721)) | 11.9 ([best](../log/train-3444212.log#L1683)) |
| [3449770](../log/train-3449770.log#L2) | unavailable | Running at 16:58 | 350: 4.23 / 13.1 ([epoch](../log/train-3449770.log#L1730)) | 8.09 ([best](../log/train-3449770.log#L1689)) |
| [488161](../log/train-488161.log#L2) | [517495](../log/train-488161.log#L88) | Running at 17:30 | 435: 2.08 / 13.7 ([epoch](../log/train-488161.log#L1785)) | 5.47 ([best](../log/train-488161.log#L1769)) |
| [3362260](../log/train-3362260.log#L2) | unavailable | Finished ([DONE](../log/train-3362260.log#L2494)) | 2400: 8.73 / 7.70 ([epoch](../log/train-3362260.log#L2489)) | 3.29 ([best](../log/train-3362260.log#L2407)) |

### Diagnostics

- Dataset initialization reports missing molecule files for [377929](../log/train-377929.log#L127) and [486544](../log/train-486544.log#L214) (`c2h6`); [378911](../log/train-378911.log#L127) and [486832](../log/train-486832.log#L146) (`ch3nh2`, `c2h6`); and [488161](../log/train-488161.log#L147) (`ch3nh2`, `b2h6`, `c2h6`, `si2h6`). These logs subsequently record epochs.
- Finished runs logged SwanLab upload errors, for example [377224](../log/train-377224.log#L1420), [377929](../log/train-377929.log#L1412), [378911](../log/train-378911.log#L1485), and [518279](../log/train-518279.log#L1396); all later logged upload completion and `DONE`. Runs [377929](../log/train-377929.log#L1604) and [378911](../log/train-378911.log#L1750) also reported unsupported NVML power collection.
- No NaN or non-initialization infinity diagnostics were found in the filtered scan.
- In the 16:58 snapshot, run 3362260 rose from Loss/Eval 0.728 / 3.67 at epoch 2395 to 8.73 / 7.70 at epoch 2400 while the logged learning rate restarted ([epoch 2395](../log/train-3362260.log#L2488), [epoch 2400](../log/train-3362260.log#L2489)). This coincidence does not establish causation.
- The 16:58 filtered-log scan found no `nan`, `non-finite`, `overflow`, or `underflow` diagnostics. It also found no non-finite values in the inspected checkpoint energy-error CSV snapshots; these checks did not cover excluded log lines or every checkpoint.

## How to update this file

- Re-scan every top-level regular `log/train-*.log`; do not traverse `log/trash/`.
- Include finished and running logs regardless of epoch. Report logs with no recorded epoch or unconfirmed status separately unless explicitly excluded, rather than assuming an outcome. Do not infer completion from a missing process.
- Record each run's training-process PID in the outcomes table, linking to its `PID:` log line. If the log or PID evidence is unavailable, say `unavailable`; do not infer a PID from the run ID or filename.
- Preserve original line numbers. For training logs, filter output with `rg -iv 'warning|key|Loading|Adjusted' <log> | sed '/^$/d'` and note that excluded lines were not analyzed.
- Keep one row per included log in each focused table (run settings, loss settings, effective weighting, and outcomes), with workspace-relative source links. Record `loss_type`, `normal_type`, each `loss_multiplier*`, enabled loss terms, `if_relative_weight*` switches, `append_mol0`, and `mol0_weighting`. Energy loss is always included; derive E/Abs/At/G in that order from the loss construction and logged `if_abs`, `if_atomic`, and `if_grad` values. For single-atom handling, treat `append_mol0` as extra copies beyond the original entry and report `1 + append_mol0` total occurrences per single-atom system; include `mol0_weighting` separately as its per-sample data weight. Do not equate relative-weight flags with effective weighting: inspect the logged `Adjusted scale` coefficients for the relevant components, summarize nonzero/zero counts and ranges, and note data-dependent disabling. These coefficients are printed before multiplication by `data_weight` and match the broad `Adjusted` filter, so inspect their numbers separately and report only summaries with workspace-relative source line links. Compare against the configured multipliers: a constant energy scale of 1 with multiplier 1 does not demonstrate energy-relative weighting. Document discrepancies between flags and scales rather than copying the flags into the effective-weighting field. Include distinct runtime terminations and numerical diagnostics separately; distinguish missing completion markers from explicit failures.
- Use descriptive link labels such as `[input](../log/train-1232817.log#L12)` instead of nesting a filename reference after the word input; keep standalone evidence labels short (for example, `L1027`).
- Verify every cited log line exists and the table covers all included logs. Use relative Markdown links such as `[L1027](../log/train-4113237.log#L1027)`, not absolute server paths. In VS Code, Ctrl+click a link in the Markdown source or click it in the preview to open the workspace file at that line.
