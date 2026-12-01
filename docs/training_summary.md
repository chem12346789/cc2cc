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

| Run | Status at snapshot | Last epoch: train / eval | Best eval |
| --- | --- | --- | --- |
| [377224](../log/train-377224.log#L2) | Finished ([DONE](../log/train-377224.log#L1920)) | 2400: 9.79 / 11.0 ([epoch](../log/train-377224.log#L1915)) | 4.51 ([best](../log/train-377224.log#L1480)) |
| [3037335](../log/train-3037335.log#L2) | Running at 16:58 | 2035: 0.797 / 9.49 ([epoch](../log/train-3037335.log#L1813)) | 4.41 ([best](../log/train-3037335.log#L1513)) |
| [518279](../log/train-518279.log#L2) | Finished ([DONE](../log/train-518279.log#L1921)) | 2400: 15.0 / 27.2 ([epoch](../log/train-518279.log#L1916)) | 3.73 ([best](../log/train-518279.log#L1712)) |
| [377929](../log/train-377929.log#L2) | Finished ([DONE](../log/train-377929.log#L2000)) | 2400: 10.8 / 17.3 ([epoch](../log/train-377929.log#L1995)) | 4.32 ([best](../log/train-377929.log#L1763)) |
| [486544](../log/train-486544.log#L2) | Running at 17:30 | 460: 1.31 / 23.9 ([epoch](../log/train-486544.log#L1624)) | 10.5 ([best](../log/train-486544.log#L1597)) |
| [378911](../log/train-378911.log#L2) | Finished ([DONE](../log/train-378911.log#L2109)) | 2400: 10.7 / 7.84 ([epoch](../log/train-378911.log#L2104)) | 3.07 ([best](../log/train-378911.log#L1989)) |
| [486832](../log/train-486832.log#L2) | Running at 17:30 | 465: 1.52 / 15.7 ([epoch](../log/train-486832.log#L1637)) | 9.21 ([best](../log/train-486832.log#L1552)) |
| [3444212](../log/train-3444212.log#L2) | Running at 16:58 | 325: 6.14 / 33.8 ([epoch](../log/train-3444212.log#L1721)) | 11.9 ([best](../log/train-3444212.log#L1683)) |
| [3449770](../log/train-3449770.log#L2) | Running at 16:58 | 350: 4.23 / 13.1 ([epoch](../log/train-3449770.log#L1730)) | 8.09 ([best](../log/train-3449770.log#L1689)) |
| [488161](../log/train-488161.log#L2) | Running at 17:30 | 435: 2.08 / 13.7 ([epoch](../log/train-488161.log#L1785)) | 5.47 ([best](../log/train-488161.log#L1769)) |
| [3362260](../log/train-3362260.log#L2) | Finished ([DONE](../log/train-3362260.log#L2494)) | 2400: 8.73 / 7.70 ([epoch](../log/train-3362260.log#L2489)) | 3.29 ([best](../log/train-3362260.log#L2407)) |

### Diagnostics

- Dataset initialization reports missing molecule files for [377929](../log/train-377929.log#L127) and [486544](../log/train-486544.log#L214) (`c2h6`); [378911](../log/train-378911.log#L127) and [486832](../log/train-486832.log#L146) (`ch3nh2`, `c2h6`); and [488161](../log/train-488161.log#L147) (`ch3nh2`, `b2h6`, `c2h6`, `si2h6`). These logs subsequently record epochs.
- Finished runs logged SwanLab upload errors, for example [377224](../log/train-377224.log#L1420), [377929](../log/train-377929.log#L1412), [378911](../log/train-378911.log#L1485), and [518279](../log/train-518279.log#L1396); all later logged upload completion and `DONE`. Runs [377929](../log/train-377929.log#L1604) and [378911](../log/train-378911.log#L1750) also reported unsupported NVML power collection.
- No NaN or non-initialization infinity diagnostics were found in the filtered scan.
- In the 16:58 snapshot, run 3362260 rose from Loss/Eval 0.728 / 3.67 at epoch 2395 to 8.73 / 7.70 at epoch 2400 while the logged learning rate restarted ([epoch 2395](../log/train-3362260.log#L2488), [epoch 2400](../log/train-3362260.log#L2489)). This coincidence does not establish causation.
- The 16:58 filtered-log scan found no `nan`, `non-finite`, `overflow`, or `underflow` diagnostics. It also found no non-finite values in the inspected checkpoint energy-error CSV snapshots; these checks did not cover excluded log lines or every checkpoint.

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

## How to update this file

- Re-scan every top-level regular `log/train-*.log`; do not traverse `log/trash/`.
- Include finished and running logs regardless of epoch. Report logs with no recorded epoch or unconfirmed status separately unless explicitly excluded, rather than assuming an outcome. Do not infer completion from a missing process.
- Preserve original line numbers. For training logs, filter output with `rg -iv 'warning|key|Loading|Adjusted' <log> | sed '/^$/d'` and note that excluded lines were not analyzed.
- Keep one row per included log in each focused table (run settings, loss settings, effective weighting, and outcomes), with workspace-relative source links. Record `loss_type`, `normal_type`, each `loss_multiplier*`, enabled loss terms, `if_relative_weight*` switches, `append_mol0`, and `mol0_weighting`. Energy loss is always included; derive E/Abs/At/G in that order from the loss construction and logged `if_abs`, `if_atomic`, and `if_grad` values. For single-atom handling, treat `append_mol0` as extra copies beyond the original entry and report `1 + append_mol0` total occurrences per single-atom system; include `mol0_weighting` separately as its per-sample data weight. Do not equate relative-weight flags with effective weighting: inspect the logged `Adjusted scale` coefficients for the relevant components, summarize nonzero/zero counts and ranges, and note data-dependent disabling. These coefficients are printed before multiplication by `data_weight` and match the broad `Adjusted` filter, so inspect their numbers separately and report only summaries with workspace-relative source line links. Compare against the configured multipliers: a constant energy scale of 1 with multiplier 1 does not demonstrate energy-relative weighting. Document discrepancies between flags and scales rather than copying the flags into the effective-weighting field. Include distinct runtime terminations and numerical diagnostics separately; distinguish missing completion markers from explicit failures.
- Use descriptive link labels such as `[input](../log/train-1232817.log#L12)` instead of nesting a filename reference after the word input; keep standalone evidence labels short (for example, `L1027`).
- Verify every cited log line exists and the table covers all included logs. Use relative Markdown links such as `[L1027](../log/train-4113237.log#L1027)`, not absolute server paths. In VS Code, Ctrl+click a link in the Markdown source or click it in the preview to open the workspace file at that line.
