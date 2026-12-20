# Darcy source-term estimation (truth f = 1)

f* (least-squares f of the true training fields, same stencil) = 0.9939

| method | f_init | n | f_hat mean ± sd | err % vs 1 | val rel L2 | test rel L2 |
|---|---|---|---|---|---|---|
| pet | 0.936 | 1 | 0.4713 ± 0.0000 | 52.87 | 0.1667 | 0.1689 |
| pet | 2.0 | 1 | 0.4714 ± 0.0000 | 52.86 | 0.1667 | 0.1689 |
| rpet | 0.936 | 1 | 0.5999 ± 0.0000 | 40.01 | 0.1663 | 0.1686 |
| rpet | 2.0 | 1 | 0.6111 ± 0.0000 | 38.89 | 0.1663 | 0.1685 |

Per run: `runs.csv`. sd = population standard deviation over seeds.
