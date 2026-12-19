# Darcy source-term estimation (truth f = 1)

f* (least-squares f of the true training fields, same stencil) = 0.9939

| method | f_init | n | f_hat mean ± sd | err % vs 1 | val rel L2 | test rel L2 |
|---|---|---|---|---|---|---|
| pet | 0.5 | 3 | 0.5058 ± 0.0019 | 49.42 | 0.1570 | 0.1585 |
| pet | 2.0 | 3 | 0.5057 ± 0.0019 | 49.43 | 0.1570 | 0.1585 |
| rpet | 0.5 | 3 | 0.0586 ± 0.0152 | 94.14 | 0.1574 | 0.1588 |
| rpet | 2.0 | 3 | 0.3177 ± 0.0396 | 68.23 | 0.1573 | 0.1588 |

Per run: `runs.csv`. sd = population standard deviation over seeds.
