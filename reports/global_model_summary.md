# Global model, reconciliation and intervals

Gothenburg, rolling-origin backtest from 2010Q4 (expanding window, refit every quarter).
lgbm = global LightGBM across all panel ports; lgbm_ets = geometric mean of lgbm and ETS;
lgbm_bu / lgbm_ols / lgbm_mint = lgbm base forecasts reconciled so total = sum of cargo types.

## MASE by horizon (lower is better)

```
      series          model    1    2    3    4
containers_t            ets 0.62 0.75 0.89 0.90
containers_t           lgbm 0.70 0.84 0.96 1.03
containers_t        lgbm_bu 0.70 0.84 0.96 1.03
containers_t       lgbm_ets 0.63 0.77 0.90 0.96
containers_t      lgbm_mint 0.69 0.86 0.96 1.03
containers_t       lgbm_ols 0.74 0.92 1.00 1.08
containers_t  sarima_events 0.62 0.71 0.85 0.87
containers_t seasonal_naive 0.81 0.80 0.79 0.79
    dry_bulk           lgbm 0.65 0.81 0.86 0.93
    dry_bulk        lgbm_bu 0.65 0.81 0.86 0.93
    dry_bulk      lgbm_mint 0.93 1.07 0.97 1.24
    dry_bulk       lgbm_ols 2.13 2.15 2.01 2.12
    dry_bulk seasonal_naive 0.85 0.86 0.86 0.87
 liquid_bulk            ets 0.91 1.01 1.06 1.05
 liquid_bulk           lgbm 0.86 0.95 1.09 1.12
 liquid_bulk        lgbm_bu 0.86 0.95 1.09 1.12
 liquid_bulk       lgbm_ets 0.87 0.96 1.06 1.07
 liquid_bulk      lgbm_mint 0.86 0.99 1.09 1.14
 liquid_bulk       lgbm_ols 0.85 0.96 1.09 1.12
 liquid_bulk  sarima_events 0.90 1.04 1.10 1.11
 liquid_bulk seasonal_naive 1.31 1.32 1.31 1.32
     other_t           lgbm 0.96 1.29 1.42 1.53
     other_t        lgbm_bu 0.96 1.29 1.42 1.53
     other_t      lgbm_mint 1.49 1.81 1.54 2.08
     other_t       lgbm_ols 2.59 2.61 2.26 2.73
     other_t seasonal_naive 1.34 1.39 1.43 1.47
      roro_t            ets 0.49 0.61 0.71 0.75
      roro_t           lgbm 0.54 0.63 0.72 0.81
      roro_t        lgbm_bu 0.54 0.63 0.72 0.81
      roro_t       lgbm_ets 0.49 0.60 0.70 0.76
      roro_t      lgbm_mint 0.51 0.63 0.70 0.76
      roro_t       lgbm_ols 0.52 0.62 0.69 0.74
      roro_t  sarima_events 0.48 0.57 0.73 0.81
      roro_t seasonal_naive 0.74 0.73 0.73 0.72
         teu            ets 0.76 0.87 0.99 0.98
         teu           lgbm 0.79 0.88 1.00 1.07
         teu       lgbm_ets 0.76 0.85 0.97 1.01
         teu  sarima_events 0.75 0.83 0.92 0.96
         teu seasonal_naive 0.93 0.93 0.93 0.94
       total            ets 0.75 0.91 0.96 0.97
       total           lgbm 0.81 0.95 1.07 1.11
       total        lgbm_bu 0.76 0.91 1.05 1.11
       total       lgbm_ets 0.73 0.91 1.01 1.04
       total      lgbm_mint 0.75 0.91 1.04 1.09
       total       lgbm_ols 0.78 0.93 1.06 1.10
       total  sarima_events 0.77 0.93 1.00 1.02
       total seasonal_naive 1.14 1.13 1.13 1.12
```

## Significance for TEU and total

dm_p: Diebold-Mariano vs seasonal naive; dm_p_vs_best vs the best of ETS/SARIMA for that horizon
(negative stat = our model better).

```
series     model  h  mase  dm_p best_baseline  dm_stat_vs_best  dm_p_vs_best
   teu      lgbm  1 0.793 0.261 sarima_events            0.641         0.524
   teu      lgbm  2 0.879 0.666 sarima_events            0.624         0.535
   teu      lgbm  3 1.001 0.551 sarima_events            0.909         0.367
   teu      lgbm  4 1.072 0.428 sarima_events            1.041         0.302
   teu  lgbm_ets  1 0.762 0.159 sarima_events            0.224         0.823
   teu  lgbm_ets  2 0.850 0.470 sarima_events            0.323         0.748
   teu  lgbm_ets  3 0.971 0.572 sarima_events            0.914         0.364
   teu  lgbm_ets  4 1.006 0.465 sarima_events            0.697         0.489
 total      lgbm  1 0.806 0.000        sarima            1.062         0.292
 total      lgbm  2 0.947 0.071           ets            0.618         0.539
 total      lgbm  3 1.072 0.449           ets            2.449         0.017
 total      lgbm  4 1.114 0.942           ets            3.424         0.001
 total  lgbm_ets  1 0.730 0.000        sarima           -0.582         0.562
 total  lgbm_ets  2 0.905 0.016           ets           -0.066         0.947
 total  lgbm_ets  3 1.011 0.053           ets            2.052         0.045
 total  lgbm_ets  4 1.038 0.417           ets            3.059         0.003
 total lgbm_mint  1 0.751 0.000        sarima            0.050         0.960
 total lgbm_mint  2 0.908 0.019           ets            0.006         0.996
 total lgbm_mint  3 1.044 0.302           ets            1.513         0.136
 total lgbm_mint  4 1.087 0.770           ets            2.702         0.009
```

## 80% conformal interval coverage (target 0.80)

```
      series          model    1    2    3    4
containers_t            ets 0.90 0.88 0.89 0.89
containers_t           lgbm 0.88 0.92 0.89 0.93
containers_t       lgbm_ets 0.86 0.88 0.87 0.93
containers_t      lgbm_mint 0.88 0.92 0.89 0.93
containers_t seasonal_naive 0.86 0.83 0.80 0.84
    dry_bulk           lgbm 0.90 0.92 0.93 0.89
    dry_bulk      lgbm_mint 0.98 0.98 1.00 1.00
    dry_bulk seasonal_naive 0.92 0.94 0.93 0.93
 liquid_bulk            ets 0.72 0.79 0.85 0.89
 liquid_bulk           lgbm 0.80 0.81 0.76 0.84
 liquid_bulk       lgbm_ets 0.78 0.81 0.85 0.89
 liquid_bulk      lgbm_mint 0.78 0.81 0.78 0.86
 liquid_bulk seasonal_naive 0.76 0.77 0.76 0.75
     other_t           lgbm 1.00 1.00 1.00 1.00
     other_t      lgbm_mint 1.00 1.00 1.00 1.00
     other_t seasonal_naive 0.98 1.00 1.00 1.00
      roro_t            ets 0.84 0.90 0.91 0.93
      roro_t           lgbm 0.84 0.88 0.96 0.93
      roro_t       lgbm_ets 0.80 0.83 0.93 0.91
      roro_t      lgbm_mint 0.82 0.88 0.96 0.95
      roro_t seasonal_naive 0.90 0.90 0.89 0.93
         teu            ets 0.84 0.88 0.83 0.89
         teu           lgbm 0.86 0.88 0.89 0.91
         teu       lgbm_ets 0.84 0.90 0.80 0.91
         teu seasonal_naive 0.86 0.85 0.87 0.86
       total            ets 0.76 0.81 0.78 0.91
       total           lgbm 0.76 0.83 0.87 0.89
       total       lgbm_ets 0.80 0.83 0.83 0.89
       total      lgbm_mint 0.80 0.85 0.89 0.91
       total seasonal_naive 0.76 0.75 0.76 0.73
```

## LightGBM vs seasonal naive across all ports

MAE ratio per port (below 1 = LightGBM better); median across ports.

```
series  h  ports  median_ratio  ports_lgbm_better
   teu  1     17          0.70                 17
   teu  2     17          0.88                 16
   teu  3     17          1.02                  8
   teu  4     17          1.10                  4
 total  1     18          0.75                 18
 total  2     18          0.86                 17
 total  3     18          0.95                 13
 total  4     18          1.02                  7
```
