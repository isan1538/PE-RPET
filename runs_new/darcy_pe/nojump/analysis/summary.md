# Darcy source-term estimation (truth f = 1)

f* (least-squares f of the true training fields, same stencil) = 0.9939

| method | f_init | n | f_hat mean ± sd | err % vs 1 | val rel L2 | test rel L2 |
|---|---|---|---|---|---|---|
| pet | 0.936 | 1 | 0.8480 ± 0.0000 | 15.20 | 0.0550 | 0.0565 |
| pet | 2.0 | 1 | 0.8482 ± 0.0000 | 15.18 | 0.0550 | 0.0566 |
| rpet | 0.936 | 1 | 0.6742 ± 0.0000 | 32.58 | 0.0571 | 0.0587 |
| rpet | 2.0 | 1 | 0.8478 ± 0.0000 | 15.22 | 0.0570 | 0.0587 |

Per run: `runs.csv`. sd = population standard deviation over seeds.
