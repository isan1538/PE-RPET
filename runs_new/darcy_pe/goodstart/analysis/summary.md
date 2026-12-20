# Darcy source-term estimation (truth f = 1)

f* (least-squares f of the true training fields, same stencil) = 0.9939

| method | f_init | n | f_hat mean ± sd | err % vs 1 | val rel L2 | test rel L2 |
|---|---|---|---|---|---|---|
| pet | 0.936 | 1 | 0.5040 ± 0.0000 | 49.60 | 0.1566 | 0.1582 |
| pet | 1.0 | 1 | 0.5040 ± 0.0000 | 49.60 | 0.1566 | 0.1582 |
| rpet | 0.936 | 1 | 0.0802 ± 0.0000 | 91.98 | 0.1569 | 0.1584 |
| rpet | 1.0 | 1 | 0.0874 ± 0.0000 | 91.26 | 0.1569 | 0.1584 |

Per run: `runs.csv`. sd = population standard deviation over seeds.
