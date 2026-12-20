# Darcy source-term estimation (truth f = 1)

f* (least-squares f of the true training fields, same stencil) = 0.9939

| method | f_init | n | f_hat mean ± sd | err % vs 1 | val rel L2 | test rel L2 |
|---|---|---|---|---|---|---|
| pet | 0.3 | 1 | 0.9368 ± 0.0000 | 6.32 | 0.0131 | 0.0129 |
| pet | 0.936 | 1 | 0.9368 ± 0.0000 | 6.32 | 0.0131 | 0.0129 |
| pet | 2.0 | 1 | 0.9364 ± 0.0000 | 6.36 | 0.0131 | 0.0129 |
| pet | 4.0 | 1 | 1.0376 ± 0.0000 | 3.76 | 0.0131 | 0.0129 |
| rpet | 0.3 | 1 | 0.9363 ± 0.0000 | 6.37 | 0.0132 | 0.0129 |
| rpet | 0.936 | 1 | 0.9364 ± 0.0000 | 6.36 | 0.0132 | 0.0129 |
| rpet | 2.0 | 1 | 0.9360 ± 0.0000 | 6.40 | 0.0132 | 0.0129 |
| rpet | 4.0 | 1 | 1.0374 ± 0.0000 | 3.74 | 0.0132 | 0.0129 |

Per run: `runs.csv`. sd = population standard deviation over seeds.
