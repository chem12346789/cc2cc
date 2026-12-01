# Training log summary

## How to update this file

- Re-scan every top-level regular `log/train-*.log`; do not traverse `log/trash/`.
- Include finished and running logs regardless of epoch. Report logs with no recorded epoch or unconfirmed status separately unless explicitly excluded, rather than assuming an outcome. Do not infer completion from a missing process.
- Preserve original line numbers. For training logs, filter output with `rg -iv 'warning|key|Loading|Adjusted' <log> | sed '/^$/d'` and note that excluded lines were not analyzed.
- Keep one row per included log in each focused table (run settings, loss settings, effective weighting, and outcomes), with workspace-relative source links. Record `loss_type`, `normal_type`, each `loss_multiplier*`, enabled loss terms, `if_relative_weight*` switches, `append_mol0`, and `mol0_weighting`. Energy loss is always included; derive E/Abs/At/G in that order from the loss construction and logged `if_abs`, `if_atomic`, and `if_grad` values. For single-atom handling, treat `append_mol0` as extra copies beyond the original entry and report `1 + append_mol0` total occurrences per single-atom system; include `mol0_weighting` separately as its per-sample data weight. Do not equate relative-weight flags with effective weighting: inspect the logged `Adjusted scale` coefficients for the relevant components, summarize nonzero/zero counts and ranges, and note data-dependent disabling. These coefficients are printed before multiplication by `data_weight` and match the broad `Adjusted` filter, so inspect their numbers separately and report only summaries with workspace-relative source line links. Compare against the configured multipliers: a constant energy scale of 1 with multiplier 1 does not demonstrate energy-relative weighting. Document discrepancies between flags and scales rather than copying the flags into the effective-weighting field. Include distinct runtime terminations and numerical diagnostics separately; distinguish missing completion markers from explicit failures.
- Use descriptive link labels such as `[input](../log/train-1232817.log#L12)` instead of nesting a filename reference after the word input; keep standalone evidence labels short (for example, `L1027`).
- Verify every cited log line exists and the table covers all included logs. Use relative Markdown links such as `[L1027](../log/train-4113237.log#L1027)`, not absolute server paths. In VS Code, Ctrl+click a link in the Markdown source or click it in the preview to open the workspace file at that line.


## Current snapshot: 2026-12-01 17:30 HKT

Scanned all nine top-level `log/train-*.log` files through the workspace `log/` symlink; `log/trash/` was not traversed, and no new run ID appeared. Two runs are omitted at the user's request. Of the seven included runs, four reached epoch 2400 and logged `DONE`, and three had active local `train.py` processes at the scan. The active runs had advanced since the prior snapshot. Running metrics are a snapshot, not final results. The standard filtered scan excluded lines matching `warning|key|Loading|Adjusted`; excluded warning lines were not analyzed. `Adjusted scale` coefficients were examined separately.

### Run and loss settings

The seven included runs use `transformer+dense_mix_e3nn_4_correct`, `gmtkn-def2`, `def2-QZVPPD`, `tol_delta_grids`, float64, AdamW (`lr=3e-4`, weight decay `1e-12`), cosine warm restarts (`T=160`, multiplier 2, minimum LR `1e-8`), 2400 epochs, and evaluation every 5 epochs. They use `MSELoss` / `L1Loss`, with energy, absolute-grid, atomic, and gradient terms enabled and multipliers 1 / 0.01 / 1 / 1. Their corresponding relative-weight flags are true / false / true / false. The ZMP response term is disabled; `loss_multiplier_zmp_response` and `zmp_ov_loss_multiplier` are both 1. Each uses `append_mol0=9` (10 total occurrences per single-atom item) and `mol0_weighting=4` per occurrence; see the historical explanation below.

| Run | Input | Split | Seed | Settings evidence |
| --- | --- | --- | --- | --- |
| [377224](../log/train-377224.log#L2) | `dft_vv10` | `mol2_add_ex1.json` | 0 | [arguments](../log/train-377224.log#L15), [loss](../log/train-377224.log#L33) |
| [518279](../log/train-518279.log#L2) | `dft_vv10` | `mol2_add_ex1.json` | 2 | [arguments](../log/train-518279.log#L15), [loss](../log/train-518279.log#L33) |
| [377929](../log/train-377929.log#L2) | `dft_vv10` | `mol2_add_ex2.json` | 0 | [arguments](../log/train-377929.log#L15), [loss](../log/train-377929.log#L33) |
| [486544](../log/train-486544.log#L2) | `dft_post_vv10` | `mol2_add_ex2.json` | 1 | [arguments](../log/train-486544.log#L102), [loss](../log/train-486544.log#L120) |
| [378911](../log/train-378911.log#L2) | `dft_vv10` | `mol2_add_ex3.json` | 0 | [arguments](../log/train-378911.log#L15), [loss](../log/train-378911.log#L33) |
| [486832](../log/train-486832.log#L2) | `dft_post_vv10` | `mol2_add_ex3.json` | 1 | [arguments](../log/train-486832.log#L34), [loss](../log/train-486832.log#L52) |
| [488161](../log/train-488161.log#L2) | `dft_post_vv10` | `mol2_add_ex4.json` | 1 | [arguments](../log/train-488161.log#L35), [loss](../log/train-488161.log#L53) |

### Effective weighting

For each initialized run, the logged energy scales range from 0.617 to 5398.218 and the nonzero atomic scales from 26.589 to 272327.325. Energy and atomic scales are data-dependent; gradient and absolute-grid scales are constant at 1.000 and 0.010, respectively. Counts combine train and evaluation initialization records and precede multiplication by `data_weight`. Thirty atomic scales per run are zero, so the atomic term is disabled for those records. For example, the range endpoints appear in [energy minimum](../log/train-377224.log#L1104), [energy maximum](../log/train-377224.log#L373), [atomic minimum](../log/train-377224.log#L1181), and [atomic maximum](../log/train-377224.log#L569).

| Run | Energy nonzero / total | Atomic nonzero / total | Example scale |
| --- | --- | --- | --- |
| [377224](../log/train-377224.log#L2) | 108 / 108 | 78 / 108 | [scale](../log/train-377224.log#L133) |
| [518279](../log/train-518279.log#L2) | 108 / 108 | 78 / 108 | [scale](../log/train-518279.log#L133) |
| [377929](../log/train-377929.log#L2) | 115 / 115 | 85 / 115 | [scale](../log/train-377929.log#L135) |
| [486544](../log/train-486544.log#L2) | 115 / 115 | 85 / 115 | [scale](../log/train-486544.log#L222) |
| [378911](../log/train-378911.log#L2) | 122 / 122 | 92 / 122 | [scale](../log/train-378911.log#L137) |
| [486832](../log/train-486832.log#L2) | 122 / 122 | 92 / 122 | [scale](../log/train-486832.log#L156) |
| [488161](../log/train-488161.log#L2) | 136 / 136 | 106 / 136 | [scale](../log/train-488161.log#L161) |

### Outcomes

Losses are as printed, without logged units. Best evaluation loss is the last logged `Best eval_loss improved` value, rounded in the log. At epoch 2400 the finished runs also show a learning-rate restart to `3e-4`; their final losses are not the preceding epoch-2395 losses.

| Run | Status | Last epoch: train / eval | Best logged eval |
| --- | --- | --- | --- |
| [377224](../log/train-377224.log#L2) | Finished ([DONE](../log/train-377224.log#L1920)) | 2400: 9.79 / 11.0 ([epoch](../log/train-377224.log#L1915)) | 4.51 ([best](../log/train-377224.log#L1480)) |
| [518279](../log/train-518279.log#L2) | Finished ([DONE](../log/train-518279.log#L1921)) | 2400: 15.0 / 27.2 ([epoch](../log/train-518279.log#L1916)) | 3.73 ([best](../log/train-518279.log#L1712)) |
| [377929](../log/train-377929.log#L2) | Finished ([DONE](../log/train-377929.log#L2000)) | 2400: 10.8 / 17.3 ([epoch](../log/train-377929.log#L1995)) | 4.32 ([best](../log/train-377929.log#L1763)) |
| [486544](../log/train-486544.log#L2) | Running | 460: 1.31 / 23.9 ([epoch](../log/train-486544.log#L1624)) | 10.5 ([best](../log/train-486544.log#L1597)) |
| [378911](../log/train-378911.log#L2) | Finished ([DONE](../log/train-378911.log#L2109)) | 2400: 10.7 / 7.84 ([epoch](../log/train-378911.log#L2104)) | 3.07 ([best](../log/train-378911.log#L1989)) |
| [486832](../log/train-486832.log#L2) | Running | 465: 1.52 / 15.7 ([epoch](../log/train-486832.log#L1637)) | 9.21 ([best](../log/train-486832.log#L1552)) |
| [488161](../log/train-488161.log#L2) | Running | 435: 2.08 / 13.7 ([epoch](../log/train-488161.log#L1785)) | 5.47 ([best](../log/train-488161.log#L1769)) |

### Diagnostics

- Dataset initialization reports missing molecule files for [377929](../log/train-377929.log#L127) and [486544](../log/train-486544.log#L214) (`c2h6`); [378911](../log/train-378911.log#L127) and [486832](../log/train-486832.log#L146) (`ch3nh2`, `c2h6`); and [488161](../log/train-488161.log#L147) (`ch3nh2`, `b2h6`, `c2h6`, `si2h6`). These logs subsequently record epochs.
- Finished runs logged SwanLab upload errors, for example [377224](../log/train-377224.log#L1420), [377929](../log/train-377929.log#L1412), [378911](../log/train-378911.log#L1485), and [518279](../log/train-518279.log#L1396); all later logged upload completion and `DONE`. Runs [377929](../log/train-377929.log#L1604) and [378911](../log/train-378911.log#L1750) also reported unsupported NVML power collection.
- No NaN or non-initialization infinity diagnostics were found in the filtered scan.

## Historical snapshot: 2026-12-01 16:58 HKT (incoming branch)

The incoming branch recorded a separate 12-log workspace snapshot. Its run logs are not present in the current nine-log inventory, so this is retained as historical context rather than combined into the current results.

Scanned all 12 top-level regular `log/train-*.log` files, without traversing `log/trash/`. Seven had no recorded epoch and one interrupted run is omitted. Of the four summarized runs, three had live training workers and one logged `DONE`. A live worker is a point-in-time observation, not scheduler confirmation. Active runs may have advanced since this snapshot.

The ordinary scan excluded lines matching `warning|key|Loading|Adjusted`; excluded warnings and exception details were not analyzed. The scale coefficients were summarized separately. Original log line numbers are retained.

### Shared settings

All four summarized runs logged `gmtkn-def2`, `def2-QZVPPD`, CUDA/float64, target `tol_delta_grids`, AdamW with initial LR `3e-4` and weight decay `1e-12`, and cosine warm restarts with `T=160`, multiplier 2 and minimum LR `1e-8`. The epoch limit is 2400 and evaluation interval is 5 ([settings](../log/train-3037335.log#L9), [arguments](../log/train-3037335.log#L19)).

All use `MSELoss` with `L1Loss` normalization. Energy / absolute-grid / atomic / gradient terms are all enabled, with multipliers `1 / 0.01 / 1 / 1` and relative-weight flags `true / false / true / false` respectively ([settings](../log/train-3037335.log#L33)); the relative-weight epsilon is `1e-10`. All have `append_mol0=9` (10 occurrences per single-atom item including the original) and `mol0_weighting=4` per occurrence ([settings](../log/train-3037335.log#L17), [dataset construction](../cc2cc/utils/DataBase.py#L28)).

### Run settings and outcomes

Model suffixes abbreviate `transformer+dense_mix_e3nn_4_`. Splits `ex1`, `ex4`, and `exf` abbreviate `mol2_add_ex1.json`, `mol2_add_ex4.json`, and `mol2_add_exf.json`. Dataset sizes include augmentation.

`Loss` and `Eval` are the printed training and evaluation metrics. Current [logging code](../cc2cc/train_model.py#L126) defines them as mean absolute energy errors in kcal/mol, rather than the optimization objective; inspected saved CSVs agree, although the exact source version used by each run cannot be independently established. Best Eval refers to the best logged evaluation value, not necessarily the final checkpoint.

| Run | Model / input / split / seed | Status and latest logged epoch | Best Eval |
| --- | --- | --- | --- |
| [3037335](../log/train-3037335.log#L2) | scaled / `dft_vv10` / ex1 / 0; 572 train, 31 eval | Running; epoch 2035: Loss 0.797, Eval 9.49 ([progress](../log/train-3037335.log#L1813)) | [4.41](../log/train-3037335.log#L1513) |
| [3444212](../log/train-3444212.log#L2) | correct / `dft_post_vv10` / ex4 / 0; 600 train, 31 eval | Running; epoch 325: Loss 6.14, Eval 33.8 ([progress](../log/train-3444212.log#L1721)) | [11.9](../log/train-3444212.log#L1683) |
| [3449770](../log/train-3449770.log#L2) | correct / `dft_post_vv10` / ex4 / 1; 600 train, 31 eval | Running; epoch 350: Loss 4.23, Eval 13.1 ([progress](../log/train-3449770.log#L1730)) | [8.09](../log/train-3449770.log#L1689) |
| [3362260](../log/train-3362260.log#L2) | correct / `dft_vv10` / exf / 0; 621 train, 31 eval | Finished; epoch 2400: Loss 8.73, Eval 7.70 ([progress](../log/train-3362260.log#L2489), [DONE](../log/train-3362260.log#L2494)) | [3.29](../log/train-3362260.log#L2407) |

The finished run's values rose from 0.728 / 3.67 at epoch 2395 to 8.73 / 7.70 at epoch 2400 while the logged LR restarted ([epochs](../log/train-3362260.log#L2488)). This coincidence does not establish causation. Comparisons across different inputs or splits are not controlled.

### Effective weighting

Counts combine recorded train and evaluation initialization scales and may be partial for interrupted runs. Ranges exclude zeros; coefficients precede data-weight multiplication. Energy ranges differing from the configured multiplier 1 demonstrate effective relative weighting; atomic zeros reflect per-sample disabling rather than global disabling. Current [construction code](../cc2cc/utils/DataBase.py#L461) sets the atomic scale to zero for a near-zero target. Every observed gradient scale was 1 and every observed absolute-grid scale was 0.01.

| Run | Energy: nonzero / total; range | Atomic: nonzero / total; zeros; range |
| --- | --- | --- |
| [3037335](../log/train-3037335.log#L133) | 108 / 108; 0.617–5398.218 | 78 / 108; 30 zeros; 26.589–272327.325 |
| [3362260](../log/train-3362260.log#L143) | 157 / 157; 0.617–5398.218 | 127 / 157; 30 zeros; 26.589–272327.325 |
| [3444212](../log/train-3444212.log#L141) | 136 / 136; 0.617–5398.218 | 106 / 136; 30 zeros; 26.589–272327.325 |
| [3449770](../log/train-3449770.log#L141) | 136 / 136; 0.617–5398.218 | 106 / 136; 30 zeros; 26.589–272327.325 |

### Checkpoint and diagnostic notes

Matching checkpoint directories exist for 3037335, 3362260, 3444212 and 3449770. The completed run has [epoch-2400 training](../checkpoints/checkpoint_atom-3362260/loss/train-2400.csv) and [evaluation](../checkpoints/checkpoint_atom-3362260/loss/eval-2400.csv) records. Checkpoints need not exist for every logged evaluation epoch.

No `nan`, `non-finite`, `overflow`, or `underflow` diagnostics matched in the filtered logs. No non-finite values were found in the inspected checkpoint energy-error CSV snapshots; neither observation covers excluded log lines or every checkpoint.

## Historical snapshot (2026-11-26)

The following is retained as historical analysis. Its referenced logs are not present in the current workspace, so these links cannot currently be verified. It is not a description of the current top-level log inventory.

The historical scan covered 10 top-level regular `log/train-*.log` files via the workspace `log/` symlink; `log/trash/` was not traversed. It excluded logs with a final recorded epoch below 2000. [train-823200.log](../log/train-823200.log) had no epoch row, so its final epoch was unknown and was reported separately. The saved `train-2751839.log` and `train-2725898.log` were added separately. Each focused table contains one row per included log. Line references point to original log line numbers.

### Shared settings

Runs generally use `transformer+dense_mix_e3nn_4_correct`, `gmtkn-def2`, `def2-QZVPPD`, AdamW (`lr=3e-4`, weight decay `1e-12`), cosine warm restarts (`T=160`, multiplier 2, minimum LR `1e-8`), float64, and target `tol_delta_grids`; the top-level logs use a configured limit of 12,500 epochs, while the saved `2751839` and `2725898` runs use 2,400 epochs. Evaluation is every 5 epochs. All logs use `MSELoss` with `L1Loss` normalization and multipliers `energy/absolute/atomic/gradient = 1/0.01/1/1`; energy, absolute, and atomic terms are enabled, while gradient is disabled in two top-level runs. Both saved runs enable the gradient term. Effective relative weighting is checked from the logged scale numbers for every run, not inferred from startup flags: eleven runs show E and At weighting, while [train-823200.log](../log/train-823200.log) shows At only (all energy scales remain 1). Some older runs report the atomic flag as false despite nonconstant atomic scales. The effective-weighting table gives measured nonzero scale ranges and counts, combining train and evaluation initialization records; zero atomic scales remain excluded from its nonzero range. See the [model setting](../log/train-1232817.log#L3), [optimizer and schedule](../log/train-1232817.log#L9), and [training arguments](../log/train-1232817.log#L19).

### Single-atom augmentation and weighting

`--append_mol0 N` adds N additional references to each one-atom dataset entry; including its original reference, each such system appears `N + 1` times. The same setting is used when constructing both train and evaluation datasets. `--mol0_weighting W` assigns each one-atom sample data weight W (multi-atom samples use their atom count); this weight is applied to the configured per-sample loss scales. Thus append count controls repetition, while weighting controls the contribution per occurrence. See [`BasicDataset`](../cc2cc/utils/DataBase.py#L28) and [per-sample data weighting](../cc2cc/utils/DataBase.py#L373).

The required filtered scan excludes lines matching `warning|key|Loading|Adjusted` (7,845 line matches across these logs). Thus “no diagnostics” below means no matches in the remaining filtered text; excluded warning lines were not analyzed. `Adjusted scale` numbers were inspected separately for the weighting summaries. No explicit convergence-success or non-convergence messages, nor explicit successful-run completion markers, were observed. Initial `Best ...: inf ->` values are loss-tracker initialization, not non-finite training failures.

### Run settings

Run IDs link to the corresponding `train-<ID>.log`. Single-atom settings are documented above.

| Run | Input / split / seed | Single-atom settings |
| --- | --- | --- |
| [1232817](../log/train-1232817.log#L3) | `dft_vv10` ([input](../log/train-1232817.log#L12)), `mol1_add` ([split](../log/train-1232817.log#L10))<br>Seed 1 | `append_mol0=1` ([setting](../log/train-1232817.log#L14)<br>2 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-1232817.log#L15)). |
| [1303308](../log/train-1303308.log#L3) | `dft_vv10` ([input](../log/train-1303308.log#L12)), `mol1_add` ([split](../log/train-1303308.log#L10))<br>Seed 1 | `append_mol0=1` ([setting](../log/train-1303308.log#L14)<br>2 total occurrences per single-atom item)<br>`mol0_weighting=1` ([setting](../log/train-1303308.log#L15)). |
| [2065162](../log/train-2065162.log#L3) | `dft_vv10` ([input](../log/train-2065162.log#L12)), `mol2_ex_add` ([split](../log/train-2065162.log#L10))<br>Seed 1 | `append_mol0=9` ([setting](../log/train-2065162.log#L14)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-2065162.log#L15)). |
| [3259973](../log/train-3259973.log) | `dft_d3bj_vv10` ([input](../log/train-3259973.log#L12)), `mol1_add` ([split](../log/train-3259973.log#L10))<br>Seed 1 | `append_mol0=9` ([setting](../log/train-3259973.log#L14)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-3259973.log#L15)). |
| [35580](../log/train-35580.log#L3) | `zmp` ([input](../log/train-35580.log#L12)), `mol1_add` ([split](../log/train-35580.log#L10))<br>Seed 1; gradient loss disabled | `append_mol0=9` ([setting](../log/train-35580.log#L14)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-35580.log#L15)). |
| [4113237](../log/train-4113237.log#L3) | `dft` ([input](../log/train-4113237.log#L12)), `mol1_add` ([split](../log/train-4113237.log#L10))<br>Seed 42 | `append_mol0=9` ([setting](../log/train-4113237.log#L14)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-4113237.log#L15)). |
| [4114139](../log/train-4114139.log#L3) | `dft` ([input](../log/train-4114139.log#L12)), `mol2_ex_add` ([split](../log/train-4114139.log#L10))<br>Seed 1 | `append_mol0=9` ([setting](../log/train-4114139.log#L14)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-4114139.log#L15)). |
| [4153332](../log/train-4153332.log#L3) | `dft_vv10` ([input](../log/train-4153332.log#L12)), `mol1_add` ([split](../log/train-4153332.log#L10))<br>Seed 1; first recorded epoch 2405 | `append_mol0=9` ([setting](../log/train-4153332.log#L14)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-4153332.log#L15)). |
| [7297](../log/train-7297.log#L3) | `dft` ([input](../log/train-7297.log#L12)), `mol1_add` ([split](../log/train-7297.log#L10))<br>Seed 1 | `append_mol0=9` ([setting](../log/train-7297.log#L14)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-7297.log#L15)). |
| [823200](../log/train-823200.log#L3) | `transformer+dense_mix_e3nn_4_no_cube_100`, `zmp` ([input](../log/train-823200.log#L12)), `mol1_add` ([split](../log/train-823200.log#L10))<br>Seed 1; gradient loss disabled | `append_mol0=9` ([setting](../log/train-823200.log#L14)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/train-823200.log#L15)). |
| [2751839](../log/saved/train-2751839.log#L2) | `zmp` ([input](../log/saved/train-2751839.log#L15)), `mol2_add_ex_test` ([split](../log/saved/train-2751839.log#L12))<br>Seed 1; 541 train / 2 eval samples ([dataset](../log/saved/train-2751839.log#L1020)) | `append_mol0=9` ([setting](../log/saved/train-2751839.log#L17)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/saved/train-2751839.log#L18)). |
| [2725898](../log/saved/train-2725898.log#L2) | `dft_vv10` ([input](../log/saved/train-2725898.log#L15)), `mol2_add_ex_test` ([split](../log/saved/train-2725898.log#L12))<br>Seed 1; 541 train / 2 eval samples ([dataset](../log/saved/train-2725898.log#L1020)) | `append_mol0=9` ([setting](../log/saved/train-2725898.log#L17)<br>10 total occurrences per single-atom item)<br>`mol0_weighting=4` ([setting](../log/saved/train-2725898.log#L18)). |

### Loss settings

Order: **E / Abs / At / G** = energy / absolute grid / atomization / gradient. Y/N denotes configured enablement, not per-sample availability.

| Run | Loss / normalization | Multipliers (E/Abs/At/G) | Enabled (E/Abs/At/G) |
| --- | --- | --- | --- |
| [1232817](../log/train-1232817.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-1232817.log#L17), [normalization](../log/train-1232817.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-1232817.log#L39)) | Y/Y/Y/Y ([flags](../log/train-1232817.log#L43)) |
| [1303308](../log/train-1303308.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-1303308.log#L17), [normalization](../log/train-1303308.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-1303308.log#L39)) | Y/Y/Y/Y ([flags](../log/train-1303308.log#L43)) |
| [2065162](../log/train-2065162.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-2065162.log#L17), [normalization](../log/train-2065162.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-2065162.log#L39)) | Y/Y/Y/Y ([flags](../log/train-2065162.log#L43)) |
| [3259973](../log/train-3259973.log) | `MSELoss` / `L1Loss` ([type](../log/train-3259973.log#L17), [normalization](../log/train-3259973.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-3259973.log#L39)) | Y/Y/Y/Y ([flags](../log/train-3259973.log#L43)) |
| [35580](../log/train-35580.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-35580.log#L17), [normalization](../log/train-35580.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-35580.log#L39)) | Y/Y/Y/N ([flags](../log/train-35580.log#L43)) |
| [4113237](../log/train-4113237.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-4113237.log#L17), [normalization](../log/train-4113237.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-4113237.log#L39)) | Y/Y/Y/Y ([flags](../log/train-4113237.log#L43)) |
| [4114139](../log/train-4114139.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-4114139.log#L17), [normalization](../log/train-4114139.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-4114139.log#L39)) | Y/Y/Y/Y ([flags](../log/train-4114139.log#L43)) |
| [4153332](../log/train-4153332.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-4153332.log#L17), [normalization](../log/train-4153332.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-4153332.log#L39)) | Y/Y/Y/Y ([flags](../log/train-4153332.log#L43)) |
| [7297](../log/train-7297.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-7297.log#L17), [normalization](../log/train-7297.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-7297.log#L39)) | Y/Y/Y/Y ([flags](../log/train-7297.log#L43)) |
| [823200](../log/train-823200.log#L3) | `MSELoss` / `L1Loss` ([type](../log/train-823200.log#L17), [normalization](../log/train-823200.log#L18)) | 1/0.01/1/1 ([multipliers](../log/train-823200.log#L39)) | Y/Y/Y/N ([flags](../log/train-823200.log#L43)) |
| [2751839](../log/saved/train-2751839.log#L2) | `MSELoss` / `L1Loss` ([type](../log/saved/train-2751839.log#L19), [normalization](../log/saved/train-2751839.log#L20)) | 1/0.01/1/1 ([multipliers](../log/saved/train-2751839.log#L39)) | Y/Y/Y/Y ([flags](../log/saved/train-2751839.log#L45)) |
| [2725898](../log/saved/train-2725898.log#L2) | `MSELoss` / `L1Loss` ([type](../log/saved/train-2725898.log#L19), [normalization](../log/saved/train-2725898.log#L20)) | 1/0.01/1/1 ([multipliers](../log/saved/train-2725898.log#L39)) | Y/Y/Y/Y ([flags](../log/saved/train-2725898.log#L45)) |

### Effective relative weighting

Verified from `Adjusted scale`, not startup flags. Ranges exclude zeros; counts include train and evaluation initialization records. Coefficients are before multiplication by `data_weight`.

| Run | Relative-weighted terms | Energy scale: range; nonzero count | Atomic scale: range; nonzero count |
| --- | --- | --- | --- |
| [1232817](../log/train-1232817.log#L3) | E,At | 0.617..5398.342, 108/108 nonzero ([L1030](../log/train-1232817.log#L1030), [L356](../log/train-1232817.log#L356)) | 26.589..267558.546, 78/108 nonzero ([L1107](../log/train-1232817.log#L1107), [L535](../log/train-1232817.log#L535)). |
| [1303308](../log/train-1303308.log#L3) | E,At | 0.617..5398.342, 108/108 nonzero ([L1030](../log/train-1303308.log#L1030), [L356](../log/train-1303308.log#L356)) | 26.589..267558.546, 78/108 nonzero ([L1107](../log/train-1303308.log#L1107), [L535](../log/train-1303308.log#L535)). |
| [2065162](../log/train-2065162.log#L3) | E,At | 0.617..5398.342, 162/162 nonzero ([L1564](../log/train-2065162.log#L1564), [L356](../log/train-2065162.log#L356)) | 26.589..267558.546, 132/162 nonzero ([L1641](../log/train-2065162.log#L1641), [L535](../log/train-2065162.log#L535)). |
| [3259973](../log/train-3259973.log) | E,At | 0.617..5398.342, 108/108 nonzero ([L1027](../log/train-3259973.log#L1027), [L353](../log/train-3259973.log#L353)) | 26.589..267558.546, 78/108 nonzero ([L1104](../log/train-3259973.log#L1104), [L532](../log/train-3259973.log#L532)). |
| [35580](../log/train-35580.log#L3) | E,At | 0.497..603.418, 108/108 nonzero ([L874](../log/train-35580.log#L874), [L595](../log/train-35580.log#L595)) | 26.831..7712.523, 78/108 nonzero ([L951](../log/train-35580.log#L951), [L723](../log/train-35580.log#L723)). |
| [4113237](../log/train-4113237.log#L3) | E,At | 0.497..773.198, 108/108 nonzero ([L1027](../log/train-4113237.log#L1027), [L702](../log/train-4113237.log#L702)) | 29.094..6648.411, 78/108 nonzero ([L978](../log/train-4113237.log#L978), [L862](../log/train-4113237.log#L862)). |
| [4114139](../log/train-4114139.log#L3) | E,At | 0.497..773.198, 162/162 nonzero ([L1563](../log/train-4114139.log#L1563), [L702](../log/train-4114139.log#L702)) | 29.094..17170.248, 132/162 nonzero ([L1514](../log/train-4114139.log#L1514), [L1342](../log/train-4114139.log#L1342)). |
| [4153332](../log/train-4153332.log#L3) | E,At | 0.617..5398.342, 108/108 nonzero ([L1030](../log/train-4153332.log#L1030), [L356](../log/train-4153332.log#L356)) | 26.589..267558.546, 78/108 nonzero ([L1107](../log/train-4153332.log#L1107), [L535](../log/train-4153332.log#L535)). |
| [7297](../log/train-7297.log#L3) | E,At | 0.497..773.198, 108/108 nonzero ([L1027](../log/train-7297.log#L1027), [L702](../log/train-7297.log#L702)) | 29.094..6648.411, 78/108 nonzero ([L978](../log/train-7297.log#L978), [L862](../log/train-7297.log#L862)). |
| [823200](../log/train-823200.log#L3) | At | 1..1, 108/108 nonzero ([L131](../log/train-823200.log#L131), [L131](../log/train-823200.log#L131)) | 26.831..7712.523, 78/108 nonzero ([L1147](../log/train-823200.log#L1147), [L865](../log/train-823200.log#L865)). |
| [2751839](../log/saved/train-2751839.log#L2) | E,At | 0.951..603.579, 75/75 nonzero ([L130](../log/saved/train-2751839.log#L130)) | 42.951..4476.021, 48/75 nonzero ([L130](../log/saved/train-2751839.log#L130)); 27 atomic zeros. |
| [2725898](../log/saved/train-2725898.log#L2) | E,At | 1.273..5398.218, 75/75 nonzero ([L130](../log/saved/train-2725898.log#L130)) | 51.375..272327.325, 48/75 nonzero ([L130](../log/saved/train-2725898.log#L130)); 27 atomic zeros. |

### Last observed outcomes

For every run: convergence successes / non-convergence events = **0 / 0**; filtered numerical error diagnostics = **none matched**. These observations do not establish successful completion. Loss values have no logged units.

| Run | Termination | Last / best logged metrics |
| --- | --- | --- |
| [1232817](../log/train-1232817.log#L3) | SIGTERM, exit -15 ([L3156](../log/train-1232817.log#L3156)) | Epoch 8310: train 1.35, eval 12.4 ([L3124](../log/train-1232817.log#L3124))<br>best eval 3.13 ([L2059](../log/train-1232817.log#L2059))<br>then SIGTERM. |
| [1303308](../log/train-1303308.log#L3) | SIGTERM, exit -15 ([L3092](../log/train-1303308.log#L3092)) | Epoch 8350: train 1.27, eval 8.78 ([L3060](../log/train-1303308.log#L3060))<br>best eval 2.38 ([L2201](../log/train-1303308.log#L2201))<br>then SIGTERM. |
| [2065162](../log/train-2065162.log#L3) | No explicit terminal event | Epoch 7910: train 1.13, eval 3.98 ([L3516](../log/train-2065162.log#L3516))<br>best eval 2.35 ([L2310](../log/train-2065162.log#L2310))<br>log ends without completion marker. |
| [3259973](../log/train-3259973.log) | No explicit terminal event | Epoch 3015: train 1.97, eval 11.9 ([L1953](../log/train-3259973.log#L1953))<br>best eval 4.57 ([L1902](../log/train-3259973.log#L1902))<br>log ends without completion marker. |
| [35580](../log/train-35580.log#L3) | SIGTERM, exit -15 ([L3573](../log/train-35580.log#L3573)) | Epoch 11280: train 1.14, eval 10.0 ([L3541](../log/train-35580.log#L3541))<br>best eval 4.46 ([L2626](../log/train-35580.log#L2626))<br>then SIGTERM. |
| [4113237](../log/train-4113237.log#L3) | No explicit terminal event | Epoch 4065: train 0.624, eval 6.27 ([L2156](../log/train-4113237.log#L2156))<br>best eval 3.58 ([L1357](../log/train-4113237.log#L1357))<br>log ends without completion marker. |
| [4114139](../log/train-4114139.log#L3) | No explicit terminal event | Epoch 3075: train 2.18, eval 7.19 ([L2510](../log/train-4114139.log#L2510))<br>best eval 2.62 ([L1918](../log/train-4114139.log#L1918))<br>log ends without completion marker. |
| [4153332](../log/train-4153332.log#L3) | SIGTERM, exit -15 ([L2250](../log/train-4153332.log#L2250)) | Epoch 6795: train 1.12, eval 14.1 ([L2218](../log/train-4153332.log#L2218))<br>best eval 3.91 ([L2060](../log/train-4153332.log#L2060))<br>then SIGTERM. |
| [7297](../log/train-7297.log#L3) | No explicit terminal event | Epoch 5575: train 1.81, eval 6.44 ([L2499](../log/train-7297.log#L2499))<br>best eval 3.98 ([L2090](../log/train-7297.log#L2090))<br>log ends without completion marker. |
| [823200](../log/train-823200.log#L3) | SIGTERM before any epoch row, exit -15 ([L1301](../log/train-823200.log#L1301)) | No epoch or best-loss record observed<br>log ends with SIGTERM. |
| [2751839](../log/saved/train-2751839.log#L2) | Reached epoch 2400 and logged DONE ([L1685](../log/saved/train-2751839.log#L1685)) | Epoch 2395: train 0.211, eval 9.25 ([L1678](../log/saved/train-2751839.log#L1678)); best total 0.452 ([L1677](../log/saved/train-2751839.log#L1677)). Epoch 2400 reset spike: train 31.5, eval 124 ([L1680](../log/saved/train-2751839.log#L1680)). |
| [2725898](../log/saved/train-2725898.log#L2) | Reached epoch 2400 and logged DONE ([L1679](../log/saved/train-2725898.log#L1679)) | Epoch 2395: train 0.206, eval 12.3 ([L1672](../log/saved/train-2725898.log#L1672)); best total 0.527 ([L1671](../log/saved/train-2725898.log#L1671)). Epoch 2400 reset spike: train 10.0, eval 12.4 ([L1674](../log/saved/train-2725898.log#L1674)). |


### Distinct runtime termination

Five logs report the same process termination message, `Signal 15 (SIGTERM) received`, with exit code -15: [L3156](../log/train-1232817.log#L3156), [L3092](../log/train-1303308.log#L3092), [L3573](../log/train-35580.log#L3573), [L2250](../log/train-4153332.log#L2250), and [L1301](../log/train-823200.log#L1301). No cause is stated in those terminal messages. The other five logs end at a training progress line without a completion marker; their final state is unknown, not an observed failure.

Loss values above are logged scalars; the logs do not establish units. `Best eval_loss` is the minimum recorded evaluation loss, while “last” values are from the final epoch row present in each file.
