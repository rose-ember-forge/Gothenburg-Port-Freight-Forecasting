# Baseline backtest summary

Rolling-origin backtest, expanding window, origins 2010Q4 onwards, Gothenburg quarterly series.
MASE below 1 beats the in-sample seasonal naive; `best_dm_p` is the Diebold-Mariano p-value of the
best model against seasonal naive (below 0.05 = significantly different).

## Bar to beat

```
      series  h  seasonal_naive_mae  seasonal_naive_mase           best_model  best_mase  best_dm_p
containers_t  1             111.468                0.811               sarima      0.613      0.031
containers_t  2             109.115                0.797        sarima_events      0.712      0.394
containers_t  3             107.933                0.788 sarima_events_strike      0.848      0.526
containers_t  4             109.051                0.795                naive      0.795        NaN
 liquid_bulk  1             710.242                1.309                naive      0.836      0.001
 liquid_bulk  2             714.820                1.321                naive      1.007      0.037
 liquid_bulk  3             710.117                1.312                  ets      1.059      0.001
 liquid_bulk  4             711.695                1.317                  ets      1.053      0.026
      roro_t  1             167.274                0.738 sarima_events_strike      0.474      0.001
      roro_t  2             165.262                0.729        sarima_events      0.572      0.111
      roro_t  3             166.433                0.734                  ets      0.712      0.457
      roro_t  4             163.051                0.719                naive      0.719        NaN
         teu  1           12967.871                0.928                naive      0.731      0.111
         teu  2           12997.049                0.935        sarima_events      0.830      0.397
         teu  3           12917.467                0.930        sarima_events      0.917      0.902
         teu  4           13107.017                0.944                naive      0.944        NaN
       total  1             711.274                1.139               sarima      0.747      0.000
       total  2             706.951                1.133                naive      0.890      0.029
       total  3             703.833                1.129                  ets      0.962      0.000
       total  4             698.322                1.121                  ets      0.971      0.133
```

## 2025 strike flag: forecast error with vs without

```
      series                                   window   n  mae_without  mae_with  change_pct
containers_t                        targets 2025Q2-Q3   8         41.4      44.4         7.2
 liquid_bulk                        targets 2025Q2-Q3   8        434.3     420.0        -3.3
      roro_t                        targets 2025Q2-Q3   8         53.7      47.1       -12.2
         teu                        targets 2025Q2-Q3   8       7895.1    7844.4        -0.6
       total                        targets 2025Q2-Q3   8        535.8     511.0        -4.6
containers_t origins from 2025Q2 (strike in training)  10         37.1      36.4        -2.1
 liquid_bulk origins from 2025Q2 (strike in training)  10        400.6     291.2       -27.3
      roro_t origins from 2025Q2 (strike in training)  10         91.1      73.8       -19.0
         teu origins from 2025Q2 (strike in training)  10       7907.9    8145.0         3.0
       total origins from 2025Q2 (strike in training)  10        424.5     261.8       -38.3
containers_t                            all forecasts 242        104.8     104.8        -0.0
 liquid_bulk                            all forecasts 242        558.2     553.7        -0.8
      roro_t                            all forecasts 242        145.5     144.8        -0.5
         teu                            all forecasts 242      12001.8   12011.6         0.1
       total                            all forecasts 242        578.0     571.3        -1.2
```
