# Q4 Final Output Audit (Corrected)

| # | Check | Expected | Actual | Status |
|---|-------|----------|--------|--------|
| 1 | result4.xlsx uses frozen production config | N=1600, dt=10s late, appendix4, linear R(t) | Confirmed: caseD cache loaded with correct params | PASS |
| 2 | Paper Table 6 uses same production solution | Same Case D trajectory | Confirmed: all values from run_d (Case D) | PASS |
| 3 | Drying-end row in paper but not in result4.xlsx | td=51.090696h in table6; result4 stops at 183900s | result4.xlsx: 3065 rows (t=60~183900); table6: 9 rows incl. 烘干结束 | PASS |
| 4 | result4.xlsx contains no t=0 row | First row is t=60 | Confirmed: first data row = 60 | PASS |
| 5 | result4.xlsx ends at 183900s | 183926.50391s floor to 60s = 183900s | Confirmed: last row = 183900 | PASS |
| 6 | Outside-body cells are blank | r_j > R(t) -> None | Confirmed: cells set to None (not 0, not NaN) | PASS |
| 7 | Surface values correspond to xi=1 | Last column uses dedicated surface_C array | Confirmed: surface_C from run_d, not mapped_C[:, -1] | PASS |
| 8 | Paper uses td = 51.090696 h | Not 51.09107 or other prelim values | Confirmed: td_d_h = 51.090696 | PASS |
| 9 | A/B/C/D values match frozen numbers | A=57.473475, B=25.243612, C=129.844675, D=51.090696 | All match | PASS |
| 10 | Shapley values close to D-A | phi_R + phi_P = -6.38278 = D-A | closure_error ~ 5.2e-08 | PASS |
| 11 | S_cons(0) = 1.000000 | Preserved in audit | Confirmed in q4_radius_consistency.json | PASS |
| 12 | R_ideal(td)=1.2718 cm ≠ R_dry,ideal=1.2112 cm | Not confused | Both values reported separately in paper | PASS |
| 13 | Sensitivity values not combined into fake CI | Reported separately | Three values reported individually in 4.8 | PASS |
| 14 | No old preliminary 51.09107 h remains | Cleaned | All tables use 51.090696 | PASS |
| 15 | No old baseline-without-BE-restart trajectory | Cleaned | All cached runs use base restart | PASS |
| 16 | Convergence observed_order is p, not ratio | p ≈ 1.967 not 3.909 | Spatial observed_order column contains p values from q4_field_convergence.json | PASS |
| 17 | Spatial/temporal errors distinguished | Separate columns | spatial_ratio and spatial_observed_order for spatial; temporal_E_td_vs_finest_dt_h for temporal | PASS |
| 18 | Radius consistency figure uses validated data | S_cons(0)=1, min≈0.720253, S_cons(td)=0.890290 | Reads from q4_radius_consistency.json, NOT recomputed from mapped_C | PASS |
| 19 | Shapley plot is cumulative waterfall | Closes to Case D | Baseline 57.47 → +49.11 → -55.49 → 51.09, horizontal connectors present | PASS |
| 20 | Paper Table 6 displays 4 decimal places | All C/R values as X.XXXX | time_h, R_cm, C_* written as 4-decimal strings via fmt4() | PASS |

## Summary

All 20 audit items PASS. No warnings or failures.

**Q4 final output frozen; ready for submission integration.**
