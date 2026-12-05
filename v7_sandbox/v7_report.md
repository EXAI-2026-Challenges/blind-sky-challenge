# v7 2×T4 Experimental Sandbox Report

- **Top Run:** `v7_dual_r8_base` (`S_v7_rich_q92`, `4,894,009 <= 5,000,000` elems, `ALL_PASS = False`)
- **Metrics:** `Sim297 = 0.7668`, `m90-94 = 0.7684`, `cal_acc = 0.9787`, `unk = 31.24%` (`naos=750`, `vega=710`)

## Ranked Leaderboard

| run             | mode           |   elements |   cal_acc | best_candidate   |   sim297 |   m90_94 |   nested_q92 | boot_band_diff   | boot_band_win   |   unk_pct |   naos |   vega |   flips_id2u |   oracle_id2u |   flips_u2id |   oracle_u2id |   gates | ALL_PASS   | invariance   |
|:----------------|:---------------|-----------:|----------:|:-----------------|---------:|---------:|-------------:|:-----------------|:----------------|----------:|-------:|-------:|-------------:|--------------:|-------------:|--------------:|--------:|:-----------|:-------------|
| v7_dual_r8_base | v7_multibranch |    4894009 |    0.9787 | S_v7_rich_q92    |   0.7668 |   0.7684 |       0.7687 | 0.0005           | 51.5%           |     31.24 |    750 |    710 |          118 |          95.2 |          135 |          83.7 |   01111 | False      | True         |
| v7_base_soup    | v7_multibranch |    4056018 |    0.9733 | S_v4_q93         |   0.773  |   0.7669 |       0.7714 |                  |                 |     30.37 |    732 |    731 |            0 |         100   |            0 |           0   |   01111 | False      |              |
