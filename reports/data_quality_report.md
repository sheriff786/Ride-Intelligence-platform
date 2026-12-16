# Data quality report: NYC HVFHV

Generated 2026-12-16 10:07 UTC from Neon `meta.dq_metrics`.

**Result: all checks passed** (9 dataset partitions).

## Silver `fact_rides`

| Month | Bronze rows | Silver rows | Duplicates removed | Valid rows | Valid % | Pickup zones | Median wait | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2025-01 | 20,405,666 | 20,405,666 | 0 | 20,399,726 | 99.97% | 262 | 3.9 min | pass |
| 2025-02 | 19,339,461 | 19,339,461 | 0 | 19,335,636 | 99.98% | 263 | 4.0 min | pass |
| 2025-03 | 20,536,879 | 20,536,879 | 0 | 20,533,289 | 99.98% | 262 | 4.0 min | pass |

### Rows flagged by each rule

Critical rules make a row invalid; warnings are recorded but the row stays valid.

| Rule | Kind | 2025-01 | 2025-02 | 2025-03 |
|---|---|---:|---:|---:|
| `missing_pickup_ts` | critical | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `missing_dropoff_ts` | critical | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `invalid_pickup_zone` | critical | 773 (0.00%) | 709 (0.00%) | 805 (0.00%) |
| `non_positive_duration` | critical | 4 (0.00%) | 4 (0.00%) | 87 (0.00%) |
| `excessive_duration` | critical | 108 (0.00%) | 113 (0.00%) | 104 (0.00%) |
| `non_positive_distance` | critical | 2,606 (0.01%) | 2,469 (0.01%) | 2,185 (0.01%) |
| `excessive_distance` | critical | 67 (0.00%) | 54 (0.00%) | 70 (0.00%) |
| `excessive_speed` | critical | 2 (0.00%) | 3 (0.00%) | 11 (0.00%) |
| `negative_fare` | critical | 2,427 (0.01%) | 518 (0.00%) | 382 (0.00%) |
| `out_of_period` | critical | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `missing_request_ts` | warning | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| `dropoff_outside_zones` | warning | 815,255 (4.00%) | 804,430 (4.16%) | 907,738 (4.42%) |
| `pickup_before_request` | warning | 199,788 (0.98%) | 193,755 (1.00%) | 217,950 (1.06%) |
| `duration_mismatch` | warning | 0 (0.00%) | 66 (0.00%) | 382 (0.00%) |

## Gold

| Dataset | Month | Rows | Checks | Notes |
|---|---|---:|---|---|
| `gold.od_aggregates` | 2025-01 | 12,140,819 | pass |  |
| `gold.od_aggregates` | 2025-02 | 11,402,712 | pass |  |
| `gold.od_aggregates` | 2025-03 | 12,297,162 | pass |  |
| `gold.zone_demand` | 2025-01 | 782,688 | pass |  |
| `gold.zone_demand` | 2025-02 | 706,944 | pass |  |
| `gold.zone_demand` | 2025-03 | 781,636 | pass | next month not in Silver: late-night requests picked up after month end are missing |

## Check details

**gold.od_aggregates 2025-01**
- pass `trips_reconcile`: OD sum 20,399,726 vs 20,399,726 valid Silver trips
- pass `rows_present`: 12,140,819 rows

**gold.od_aggregates 2025-02**
- pass `trips_reconcile`: OD sum 19,335,636 vs 19,335,636 valid Silver trips
- pass `rows_present`: 11,402,712 rows

**gold.od_aggregates 2025-03**
- pass `trips_reconcile`: OD sum 20,533,289 vs 20,533,289 valid Silver trips
- pass `rows_present`: 12,297,162 rows

**gold.zone_demand 2025-01**
- pass `dense_grid`: 782,688 rows = 263 zones x 2,976 slots
- pass `requests_reconcile`: gold sum 20,407,043 vs 20,407,043 eligible Silver requests
- pass `no_negative_counts`: min requests per slot 0

**gold.zone_demand 2025-02**
- pass `dense_grid`: 706,944 rows = 263 zones x 2,688 slots
- pass `requests_reconcile`: gold sum 19,339,317 vs 19,339,317 eligible Silver requests
- pass `no_negative_counts`: min requests per slot 0

**gold.zone_demand 2025-03**
- pass `dense_grid`: 781,636 rows = 263 zones x 2,972 slots
- pass `requests_reconcile`: gold sum 20,532,177 vs 20,532,177 eligible Silver requests
- pass `no_negative_counts`: min requests per slot 0

**silver.rides 2025-01**
- pass `schema_matches_contract`: column names and types equal canonical.SILVER_RIDES_SCHEMA
- pass `rows_present`: 20,405,666 rows
- pass `ride_id_unique`: 20,405,666 distinct ids for 20,405,666 rows
- pass `duplicate_rate`: 0 exact duplicates removed (0.0000%, limit 0.1%)
- pass `pickup_ts_not_null`: 0 nulls
- pass `valid_rate`: 99.971% of rows pass every critical rule (limit 97%)
- pass `in_period`: 0 pickups outside the file's month

**silver.rides 2025-02**
- pass `schema_matches_contract`: column names and types equal canonical.SILVER_RIDES_SCHEMA
- pass `rows_present`: 19,339,461 rows
- pass `ride_id_unique`: 19,339,461 distinct ids for 19,339,461 rows
- pass `duplicate_rate`: 0 exact duplicates removed (0.0000%, limit 0.1%)
- pass `pickup_ts_not_null`: 0 nulls
- pass `valid_rate`: 99.980% of rows pass every critical rule (limit 97%)
- pass `in_period`: 0 pickups outside the file's month

**silver.rides 2025-03**
- pass `schema_matches_contract`: column names and types equal canonical.SILVER_RIDES_SCHEMA
- pass `rows_present`: 20,536,879 rows
- pass `ride_id_unique`: 20,536,879 distinct ids for 20,536,879 rows
- pass `duplicate_rate`: 0 exact duplicates removed (0.0000%, limit 0.1%)
- pass `pickup_ts_not_null`: 0 nulls
- pass `valid_rate`: 99.983% of rows pass every critical rule (limit 97%)
- pass `in_period`: 0 pickups outside the file's month
