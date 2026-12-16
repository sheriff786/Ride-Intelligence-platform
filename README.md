# Ride Intelligence Platform

Architecture overview and flow diagram: [docs/architecture.md](docs/architecture.md)

Demand forecasting (15-min ahead, 261 NYC zones). XGBoost with Poisson objective. Test MAE 4.21 vs 5.19 for the strongest baseline (zone × day-of-week × slot historical mean), an 18.8% improvement. On validation, the model closed ~49% of the gap between the baseline and an approximate Poisson noise floor. Lag features drive most of the signal. Weather adds almost nothing at this horizon (+0.5% MAE when permuted), and the baseline's bias grew 5× on the test period while the model stayed stable.


Demand forecasting (261 NYC zones, 15-min slots). XGBoost with a Poisson objective, trained on Jan–Feb 2025, validated on Mar 1–15, tested on Mar 16–31.

15-min ahead: test MAE 4.21 vs 5.19 baseline (−18.8%)
60-min ahead: test MAE 4.49 vs 5.19 baseline (−13.5%)

Lag features dominate at short horizons. At longer horizons the model shifts its reliance to historical zone patterns. Weather adds <1% at both horizons. During a demand drop in the test period, the baseline's bias grew 5× while the model stayed stable.

Demand module ✅ complete. Models models/ folder mein save hain, aur val predictions