# Training log summary

## Training run summary

This summary retains earlier reported runs except those on the user blacklist. The 14 top-level regular logs modified within 30 days were re-scanned on 2026-12-03; seven were on the blacklist and excluded. The seven eligible present logs all recorded an epoch greater than 250: four recorded `DONE`, and three had matching running processes at the snapshot. These are log snapshots, not final results. Historical entries whose source logs are absent remain unchanged. Filtered scans excluded lines matching `warning|key|Loading|Adjusted`; excluded lines were not analyzed. `Adjusted scale` coefficients were examined separately.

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

For the seven eligible present runs, printed energy scales range from 0.617 to 5398.218 and nonzero atomic scales from 26.589 to 272327.325. Energy and atomic scales are data-dependent; gradient and absolute-grid scales are constant at 1.000 and 0.010. Counts combine train and evaluation initialization records and precede multiplication by `data_weight`; each run has 30 zero atomic scales. For scale definitions and zero behavior, see current [loss-scale construction](../cc2cc/utils/DataBase.py#L461). Range endpoints appear in [energy minimum](../log/train-377224.log#L1104), [energy maximum](../log/train-377224.log#L373), [atomic minimum](../log/train-377224.log#L1181), and [atomic maximum](../log/train-377224.log#L569).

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

Recent-run losses are as printed, without logged units. For the archived 16:58 runs, the prior analysis identifies `Loss` and `Eval` as mean absolute energy errors in kcal/mol based on current logging code, although the exact source version used by each run was not established. Best evaluation is the best logged value, not necessarily the final checkpoint. The four recent runs reaching epoch 2400 show a learning-rate restart to `3e-4`; their final losses are not the preceding epoch-2395 losses.

| Run | PID | Status at snapshot | Last epoch: train / eval | Best eval |
| --- | --- | --- | --- | --- |
| [3037335](../log/train-3037335.log#L2) | [3037353](../log/train-3037335.log#L68) | Finished ([DONE](../log/train-3037335.log#L1911)) | 2400: 6.69 / 16.6 ([epoch](../log/train-3037335.log#L1906)) | 4.41 ([best](../log/train-3037335.log#L1514)) |
| [377224](../log/train-377224.log#L2) | [377261](../log/train-377224.log#L68) | Finished ([DONE](../log/train-377224.log#L1920)) | 2400: 9.79 / 11.0 ([epoch](../log/train-377224.log#L1915)) | 4.51 ([best](../log/train-377224.log#L1480)) |
| [2770481](../log/train-2770481.log#L2) | [2770540](../log/train-2770481.log#L73) | Running | 1375: 2.72 / 8.29 ([epoch](../log/train-2770481.log#L1681)) | 4.85 ([best](../log/train-2770481.log#L1597)) |
| [518279](../log/train-518279.log#L2) | [518367](../log/train-518279.log#L68) | Finished ([DONE](../log/train-518279.log#L1921)) | 2400: 15.0 / 27.2 ([epoch](../log/train-518279.log#L1916)) | 3.73 ([best](../log/train-518279.log#L1712)) |
| [377929](../log/train-377929.log#L2) | [378234](../log/train-377929.log#L68) | Finished ([DONE](../log/train-377929.log#L2000)) | 2400: 10.8 / 17.3 ([epoch](../log/train-377929.log#L1995)) | 4.32 ([best](../log/train-377929.log#L1763)) |
| [2771196](../log/train-2771196.log#L2) | [2771247](../log/train-2771196.log#L73) | Running | 1305: 4.24 / 15.0 ([epoch](../log/train-2771196.log#L1724)) | 4.71 ([best](../log/train-2771196.log#L1520)) |
| [378911](../log/train-378911.log#L2) | [378938](../log/train-378911.log#L68) | Finished ([DONE](../log/train-378911.log#L2109)) | 2400: 10.7 / 7.84 ([epoch](../log/train-378911.log#L2104)) | 3.07 ([best](../log/train-378911.log#L1989)) |
| [486832](../log/train-486832.log#L2) | [515207](../log/train-486832.log#L87) | Running | 1935: 1.35 / 4.21 ([epoch](../log/train-486832.log#L1994)) | 3.45 ([best](../log/train-486832.log#L1973)) |
| [3444212](../log/train-3444212.log#L2) | [3444234](../log/train-3444212.log#L68) | Running | 1615: 1.88 / 5.00 ([epoch](../log/train-3444212.log#L2037)) | 3.61 ([best](../log/train-3444212.log#L2002)) |
| [3449770](../log/train-3449770.log#L2) | [3449913](../log/train-3449770.log#L68) | Running | 1650: 2.16 / 6.70 ([epoch](../log/train-3449770.log#L2062)) | 3.67 ([best](../log/train-3449770.log#L2058)) |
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
