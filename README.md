# Open Food-Crisis Early Warning on Databricks

Forecasts which areas of 23 FEWS NET countries (East, Central, West and Southern Africa, Afghanistan, Yemen, Haiti and Guatemala; 410 admin-1 areas) will move into food crisis (IPC Phase 3+) 3–6 months ahead, using only open data, and checks every forecast against FEWS NET's own past projections. A personal portfolio project built end to end on Databricks Free Edition.

![Outlook now: watchlist map and top-risk areas](docs/dashboard_outlook.png)

## What it does

- **Lakehouse:** open data (CHIRPS rainfall, MODIS NDVI, ACLED conflict, WFP prices, IPC, FEWS NET) lands in a Unity Catalog Volume, flows through Auto Loader (bronze) and a Lakeflow declarative pipeline with data-quality rules (silver, gold), into leakage-tested features and labels.
- **Models:** onset models (will an area *not* in Phase 3+ be in it at the next FEWS NET analysis?) trained with a rolling-origin backtest, 2019–2025, every run in MLflow; the best model per horizon is registered in Unity Catalog.
- **Outputs:** a monthly top-10% **watchlist**, an AI/BI dashboard, a Genie space for plain-English questions, and a scheduled Job that refreshes everything on the 25th of each month.

## Results (out of sample, forecasts issued 2019–2025)

**What is predicted:** for an admin-1 area that is *not* in crisis at issue month *t*, will FEWS NET's next analysis on or after *t* + 3 (or *t* + 6) months put it in Phase 3+ (at least 20% of its units at Phase 3 or worse)? That is an **onset**. Skill is measured as **average precision (AP)**, the area under the precision-recall curve: a random ranking scores the base rate, which is .113 at 3 months and .121 at 6 months.

The headline numbers below use the strictest information rule in [notebook 14](notebooks/14_evaluation_checks.py): every input, including FEWS NET's own last analysis, is delayed by one month.

| Question | Answer |
|---|---|
| Can it rank where onsets will happen? | Onset AP is **0.32** at both 3 and 6 months, about **2.7–2.8× the base rate**. It is .350 and .333 if each FEWS NET analysis counts as public from its first month (see below). Within countries, the median country AP is .32 at 3 months (interquartile range .21–.50), and 18 of the 19 countries with onsets score above their own base rate. |
| How often is the watchlist right? | Of areas on the monthly top-10% watchlist, **35%** moved into Phase 3+ within 3 months (**3.1× chance**) and **36%** within 6 months (**3.0×**). |
| How many onsets does it catch? | **Fewer than half.** The watchlist holds **31%** of onset area-months at 3 months (29% at 6 months). Counted as distinct onsets (one area, one FEWS NET analysis), it flagged **286 of 651 (44%)** at least once in the months before, and 292 of 659 at 6 months. |
| Did extra data help? | **No.** Adding vegetation (NDVI) or the extra conflict and displacement signals below moves AP by less than .01 (.345 to .350 at 3 months). Crisis in bordering areas (`src/admin1_neighbours.py`, .335) and El Niño / La Niña (`src/climate_indices.py`, .310) made it worse: honest null results. ENSO has had only a handful of events since 2015, so the model mostly learns which years were bad. |
| Does it work in a country it has never seen? | **Mostly.** With each country held out of training, AP drops from .35 to .29 and watchlist precision from 38% to 32%, still 2.5× the base rate ([notebook 13](notebooks/13_country_holdout.py)). |

Accuracy on *all* rows is not the target. Simply predicting "no change" is right 86.5% of the time at 3 months, against the model's 83.6%, because most areas stay in the phase they are in.

### Is the backtest honest about what was known? ([notebook 14](notebooks/14_evaluation_checks.py))

The FEWS NET data carries no publication dates: `reporting_date` equals the analysis month on all 15,085 rows, and nothing is revised. So far, each analysis has been used from the first month of its period, although FEWS NET posts analyses some weeks later. Notebook 14 re-runs the best model on the same rows and onsets, with only the information delayed:

| Information rule | AP, 3 months | AP, 6 months | Watchlist precision (3 / 6 months) | Onsets caught (3 months) |
|---|---|---|---|---|
| As published from the first month (used before) | .350 | .333 | .382 / .365 | 305 of 651 |
| FEWS NET state 1 month late | .327 | .336 | .368 / .373 | 302 |
| FEWS NET state 2 months late | .326 | .327 | .358 / .360 | 284 |
| **Every input 1 month late** (headline) | **.317** | **.324** | **.353 / .359** | **286** |

- **The lag costs about .03 AP at 3 months and almost nothing at 6 months.** Short-range skill leans on FEWS NET's latest analysis, so assuming instant publication inflated it a little. The ranking survives: 2.8× the base rate at its strictest.
- **The other sections still use the as-published features.** These are the head-to-head with FEWS NET, the IPC check and the country hold-out, so their model numbers are slightly flattering. The gap behind FEWS NET is, if anything, a little larger than shown.

### Skill by country (3 months, as published; `gold.eval_by_country`)

- **Lift over the base rate is highest where onsets are rare:** Mali 12.8×, Nigeria 8.2×, Cameroon 8.0×, Niger 7.1×. It is lowest where crisis is common: Haiti 1.1×, Somalia 1.3×, Afghanistan 1.3×. Here AP is high (Haiti .78, Somalia .62) but close to the base rate.
- **Recall is uneven:** one global top-10% list catches 91% of Haiti's onset area-months and 77% of Zimbabwe's. It catches only 10% of Ethiopia's, 9% of Madagascar's, 7% of Nigeria's and 3% of Chad's. Countries with many areas and moderate risk rarely make a list that Somalia, Sudan and Afghanistan fill first.
- Burundi and Uganda had no onsets in the test years, and South Sudan only five (all its rows were onsets), so they are not scored.

### One global watchlist or a share per country? ([notebook 15](notebooks/15_watchlist_allocation.py))

Same model and predictions (every input 1 month late) and the same number of flags each month (1,536 over the 3-month test). Only the way the flags are shared between countries changes. The rules are fixed in advance in `src/watchlist.py`; nothing is tuned.

| Rule (3 months ahead) | Precision | Recall | Distinct onsets caught (of 651) | Countries with recall under 10% |
|---|---|---|---|---|
| **Global top 10%** (current) | **.353** | **.307** | 286 | 4 of 19 |
| Half by country size, half global | .337 | .293 | **292** | **1** |
| Shared by expected onsets | .269 | .234 | 238 | 1 |
| Shared by country size | .232 | .201 | 204 | 5 |

- **Sharing strictly by country costs a lot.** Precision falls by .08–.12, and both 95% intervals exclude zero. Inside a low-risk country, the next-ranked area is usually a weak bet.
- **Half and half is close to free, and evens out the list.** Precision and recall each drop by about .015, with intervals −.04 to +.01, so the drop is not detectable. It catches slightly more distinct onsets (292 vs 286). Recall rises in the countries the global list ignored: Nigeria .03 → .33, Madagascar .07 → .29, Chad .02 → .12, Ethiopia .15 → .24, Cameroon .19 → .32. It falls where the global list was strongest: Afghanistan .43 → .27, Somalia .50 → .37, Zimbabwe .68 → .59. The 6-month results are the same pattern (.359 → .350 precision; 292 → 298 onsets).
- **What this means:** the choice is about coverage, not skill. A single global list suits one agency triaging worst cases. A half-and-half list suits users who need a watchlist in every country, at almost no cost in hits. Malawi's onsets are missed under every rule.

### Fair head-to-head with FEWS NET ([notebook 12](notebooks/12_fair_backtest.py))

Same rows, same 3-month horizon, and each month the model may flag only as many areas as FEWS NET flagged (959 flags over 36 issue months, 7,949 onset-eligible rows, 828 onsets). 95% intervals from a block bootstrap over issue months.

| Scored against | Who | Precision | Recall | False alarms per hit |
|---|---|---|---|---|
| FEWS NET's own later analyses | FEWS NET projection | **.589** | **.682** | 0.70 |
| | Model, same budget | .341 | .395 | 1.93 |
| | difference (model − FEWS NET) | −.30 to −.18 | −.35 to −.22 | |
| | Both lists together (2× budget) | .427 | .774 | 1.34 |
| Independent IPC analyses (2021+, 1,233 shared rows, 103 onsets) | FEWS NET projection | .290 | .388 | 2.45 |
| | Model, same budget | .290 | .388 | 2.45 |
| | difference (model − FEWS NET) | −.05 to +.06 | −.06 to +.08 | |

- **On equal terms FEWS NET is clearly better** when graded on its own analyses, and the gap widened as the model went from four countries to 23 (precision .42 → .34). Reading both lists catches 77% of onsets instead of 68%, for twice the flags.
- **Against independent IPC analyses there is no detectable difference:** both catch the same 40 of 103 onsets with the same 138 flags (precision .29), and the 95% interval for the difference runs from −.05 to +.06. That is a small sample, not proof of a tie. It is also uneven: Chad, Nigeria and Kenya make up 700 of the 1,233 rows, and 60 of the 103 onsets are in Kenya, Somalia and Chad (Burkina Faso adds 108 rows with no onsets). The sample covers only the areas and months that HAPI's IPC data shares with FEWS NET, 2021 onward, 3 months ahead. Part of FEWS NET's edge may come from being graded on its own classifications.
- **Six months ahead there is nothing to compare with:** FEWS NET had no projection on file reaching *t + 6* in this benchmark. Earlier "model-only" counts (80 of 247 onsets) compared the model's 3–9-month watchlist with FEWS NET's 4-month projections; that is not a like-for-like test and is no longer quoted.

### Does the model add anything *on top of* FEWS NET? ([notebook 16](notebooks/16_fewsnet_value.py))

Same rows as above, issued 2020–2025: 6,749 onset-eligible area-months with a FEWS NET projection, 676 onsets. FEWS NET is used as published; the model gets every input 1 month late. "Stacked" is a logistic regression on the model's risk plus FEWS NET's projected share and flag, refitted each year on earlier years only. "FEWS NET first" keeps FEWS NET's list on top and lets the model order areas inside and below it. Intervals are 95%, from a block bootstrap over issue months.

| AP (3 months ahead) | Scored on FEWS NET's later analyses | Scored on independent IPC analyses (1,233 rows, 103 onsets) |
|---|---|---|
| Base rate | .100 | .084 |
| FEWS NET flag (0/1) | .473 | .164 |
| **FEWS NET projected share** (a ranking) | **.561** | .226 |
| Model alone | .263 | .221 |
| FEWS NET first, model inside | .517 (−.09 to +.01 vs share) | .249 (−.03 to +.07) |
| Stacked | .494 (−.11 to −.01) | **.291 (+.02 to +.11)** |

- **Graded on FEWS NET's own analyses, the model adds nothing.** FEWS NET's projected share is the best ranking. Adding the model does not help, and the stacked version is slightly worse. The model cannot tell FEWS NET's hits from its false alarms: among the areas FEWS NET flagged, the model's AP is .59 against a base rate of .60.
- **Where it helps is the areas FEWS NET did not flag.** Their base rate is 3%, and the model ranks them at 2.4× that (AP .071). A top-10% list over just those areas (576 extra flags over six years) finds 42 of the 175 onsets FEWS NET missed (24%), at 7% precision.
- **Graded on independent IPC analyses, the combination beats FEWS NET alone:** AP .29 vs .23, and the interval excludes zero. The stacker was fitted on FEWS NET's labels, not IPC's, so this gain was not tuned to IPC. Among areas FEWS NET did not flag, the model's AP is .17 against a base rate of .058 (2.9×), and 100 extra flags catch 13 of the 63 onsets FEWS NET missed. The IPC sample is small and concentrated in Chad, Nigeria and Kenya (see above), so read this as "suggestive".
- **What this means:** the model is not a better forecaster than FEWS NET, and it is not a way to re-rank FEWS NET's list. Its plausible use is as a **second-look list** for the areas FEWS NET has not flagged, at low precision.

### Does it work in a country it has never seen? ([notebook 13](notebooks/13_country_holdout.py))

The 23 countries are split into 5 folds, mixed by region; each fold is left out of training in turn and predicted from the others (same rolling origin, same model). A second test leaves out a whole region at a time. Both are compared with the pooled model on identical rows.

| 3 months ahead (15,658 area-months, 1,768 onsets, base rate .113) | AP | Watchlist precision |
|---|---|---|
| Pooled (every country's past in training) | .350 | .382 |
| Country held out | .285 | .319 |
| Whole region held out | .293 | .321 |

- **Most of the skill transfers.** Not having a country's own history costs about a sixth of the AP; the held-out model is still 2.5× the base rate. The 6-month results are similar (.333 → .269).
- **Some countries need their own history:** Nigeria drops from .34 to .15 (base rate .04), Afghanistan from .22 to .18. Others hold up or improve slightly (Sudan .44 → .49, Ethiopia .31 → .31, Guatemala .42 → .46).
- **Region hold-out scores about the same as country hold-out** (.293 vs .285). Each region fold trains six separate models, so the two are not strictly comparable; read both as "most skill transfers", not as a ranking.

### Does it lean on knowing the country? ([notebook 18](notebooks/18_no_country_identity.py))

Every model above one-hot encodes the country code, so it can learn "Somalia is risky" as a constant. Here the same model was retrained without it, using only rainfall, vegetation, conflict, prices, season and the area's own FEWS NET history. Both versions get every input 1 month late and are scored on identical rows:

| 3 months ahead | AP | Median country AP | Watchlist precision | Distinct onsets caught (of 651) | Countries with recall under 10% |
|---|---|---|---|---|---|
| Pooled, with country | **.317** | .316 | .353 | 286 | 4 of 19 |
| Pooled, no country | .291 (−.04 to −.01) | **.323** | .332 | 283 | 3 |
| Country held out, with country | .264 | .318 | .295 | 260 | 4 |
| Country held out, no country | .257 (−.014 to −.001) | .292 | .284 | 250 | 3 |

- **The country code mostly buys between-country base rates, not within-country skill.** Dropping it lowers pooled AP by .026 (.019 at 6 months), and the interval excludes zero. Yet the median country's own AP goes up slightly (.316 → .323; .276 → .310 at 6 months). The code helps the model decide *which countries* to rank high, not which areas inside a country.
- **It explains part of the hold-out gap.** Without the code, losing a country's history costs .034 AP instead of .053 at 3 months, and .035 instead of .061 at 6 months. At 6 months the no-country model even edges ahead when the country is held out (.270 vs .263, interval −.001 to +.016) and catches more distinct onsets (287 vs 256).
- **Per country it cuts both ways.** Without the code, Nigeria's AP halves (.26 → .13) while its watchlist recall rises from 3% to 19%; Burkina Faso (.51 → .65) and Zimbabwe (.50 → .57) improve; Guatemala drops (.40 → .34).
- **What this means:** keep the country code for the pooled forecast, where it adds detectable skill. For a country with little or no history, a no-country model is the more honest choice: it is .007 worse at 3 months and .007 better at 6.

### Predicting the Phase 3+ share instead of the 0/1 label ([notebook 17](notebooks/17_share_target.py))

The onset label only says whether an area crossed the 20% line, so an area going from 0% to 19% counts the same as one staying at 0% (about 2,000 eligible rows a horizon land in between). A regressor trained on the future share itself (same rows, folds, features and trees; every input 1 month late) was judged on the same onset label:

| AP (interval vs classifier) | 3 months | 6 months |
|---|---|---|
| Onset classifier (current) | .317 | .324 |
| Share regressor | .311 (−.02 to +.01) | .337 (−.01 to +.03) |
| Blend of the two rankings | .320 (−.003 to +.011) | **.339 (+.004 to +.024)** |

- **The share target alone is no better.** It ties with the classifier at both horizons. It does predict the share itself moderately well (Spearman .45, mean absolute error .10).
- **Blending the two helps slightly at 6 months only:** AP rises by .015 and watchlist precision from .359 to .375, with an interval just above zero; 3 months is unchanged. That is one positive result out of four comparisons, so it is not yet a reason to change the registered model.

### What the conflict and displacement features added (four-country stage)

- **Name matching:** FEWS NET names were already fully matched. HDX HAPI files all former-SNNPR zones under one region code; the pipeline now re-assigns them to Central, South, South West Ethiopia and Sidama by zone name. It also revealed that **HAPI's ACLED series has zero events for every former-SNNPR zone, 2015–2026**, a source gap that only ACLED's own API could fill.
- **New signals:** IOM DTM displacement (via HAPI), violence against civilians, fatality escalation. **No gain:** AP .388 → .389 at 3 months and .383 → .365 at 6 months; the Tigray, Afar and Amhara onsets of 2020–22 were still missed (1 of 6 and 2 of 8 watchlisted, unchanged). With 23 countries the expanded features edge ahead at 3 months (.350 vs .345 for base + NDVI), so the registered 3-month model now uses them; the 6-month model stays base + NDVI. Both choices are within noise.

### Case studies

- **Kenya 2021 drought:** with four countries, the arid counties (Turkana, Mandera, Marsabit, Wajir, Garissa) were all on the watchlist 6–9 months ahead. With 23 countries competing for the same top-10% list, **Mandera** was still watchlisted 6–9 months ahead of three of its four 2021–22 onsets, but **Turkana dropped off** the list. A single global watchlist is harsher on countries whose risk is moderate by Sahel or Afghan standards.
- **Ethiopia 2021–22:** the conflict-driven onsets in Tigray, Afar and Amhara were **missed**. Rainfall, vegetation and lagged conflict counts do not see a war's sudden shocks to access and markets.

![Track record: fair head-to-head with FEWS NET (same rows, same alert budget, 3 months ahead), the gap with 95% intervals, who caught each onset, watchlist hit rate](docs/dashboard_track_record.png)

*Dashboard page 2 shows the notebook 12 comparison: FEWS NET is ahead when scored on its own later analyses, and not detectably different from the model when scored on independent IPC analyses (a small sample).*

### Limits

- **Admin-1 only:** one label per region hides district-level crises; Phase 3+ means at least 20% of FEWS NET units in the region.
- **Labels are FEWS NET's own analyses:** the model learns to anticipate FEWS NET, not ground truth.
- **Conflict and access shocks** are poorly captured (see Ethiopia); adding displacement and conflict-escalation features did not change that, and HAPI's ACLED series is empty for the former SNNPR zones.
- **Burkina Faso:** its 2025 reform replaced 13 regions with 17, and FEWS NET still uses the old ones, so old regions are mapped to the new region holding their old capital (approximate). After the HDX and HAPI files were mapped from the old codes, the model watchlisted 3 of Burkina Faso's 17 onsets (it had none before). The four regions carved out in 2025 (Sirba, Soum, Tapoa, Sourou) and Mali's ten 2023 regions have no rainfall or conflict history of their own; they have 8–12 labelled months each.
- **Three old FEWS NET regions are left unmatched** because they were later split (Chad's Mayo-Kebbi and B.E.T. in 2011, Mauritania's Nouakchott to 2018).
- **Snapshots:** the FEWS NET, rainfall and NDVI histories are pulled by `notebooks/02b_snapshot_sources` (`src/*_snapshot.py`), only for files not already in the Volume.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Open data"]
        HAPI["HDX HAPI<br/>IPC, WFP prices, ACLED"]
        HDX["HDX files<br/>CHIRPS rainfall, MODIS NDVI"]
        FN["FEWS NET<br/>Data Warehouse"]
        COD["OCHA COD<br/>admin-1 boundaries"]
    end
    subgraph Lakehouse["Databricks (Unity Catalog: early_warning)"]
        VOL[("Volume<br/>landing/")]
        BR["bronze<br/>Auto Loader"]
        SG["silver to gold<br/>Lakeflow pipeline<br/>+ data-quality rules"]
        CHK{{"leakage tests"}}
        ML["onset models<br/>MLflow + UC registry"]
        OUT["gold.risk_scores<br/>gold.backtest_*"]
        VIEWS["gold.dash_* views"]
    end
    subgraph Use["Outputs"]
        DASH["AI/BI dashboard"]
        GENIE["Genie space"]
    end
    HAPI --> VOL
    HDX --> VOL
    FN --> VOL
    VOL --> BR --> SG --> CHK --> ML --> OUT --> VIEWS
    COD --> VIEWS
    VIEWS --> DASH
    VIEWS --> GENIE
    JOB(["Monthly Job, 25th"]) -.-> BR
```

| Databricks feature | Where |
|---|---|
| Unity Catalog (catalog, schemas, Volume, model registry, column comments) | `00_setup`, `07_onset_models`, `09_dashboard_views` |
| Auto Loader | `03_bronze_autoloader` |
| Lakeflow declarative pipeline with expectations | `pipelines/silver_pipeline.py`, `pipelines/gold_pipeline.py` |
| MLflow tracking, Unity Catalog models | `06_models`, `07_onset_models` |
| Fair head-to-head backtest (matched budget, bootstrap, IPC labels) | `12_fair_backtest` |
| AI/BI dashboard, as code | `src/build_dashboard.py`, `resources/dashboard.yml` |
| Genie space with trusted SQL | `docs/DASHBOARD.md` section 2 |
| Jobs (serverless, scheduled, conditional task), as code | `resources/monthly_job.yml` |
| Asset Bundles: Job, pipeline and dashboard deployed with one command | `databricks.yml`, `resources/`, [docs/DEPLOY.md](docs/DEPLOY.md) |
| CI: unit and leakage tests, bundle validation (GitHub Actions) | `.github/workflows/ci.yml`, `tests/` |

<p>
<img src="docs/genie_answer.png" alt="Genie answering: model-only onsets by country" width="49%">
<img src="docs/job_graph.png" alt="Monthly Job run: five tasks succeeded in 7 minutes" width="49%">
</p>

## Reproduce it

The steps below follow the build order (Day 1 to Day 9).

### Layout

```
src/hapi_client.py            HDX HAPI v2 client (standard library only; shared by laptop and notebooks)
src/ingest_local.py           fallback: pull data on your laptop -> landing/
notebooks/00_setup.py         catalog, bronze/silver/gold schemas, landing + checkpoint Volumes
notebooks/01_connectivity_test.py   can Free Edition reach HAPI? decides the ingestion route
notebooks/02_ingest_hapi.py   in-Databricks ingestion (only if 01 says reachable)
notebooks/03_bronze_autoloader.py   Auto Loader: landing -> bronze Delta tables, coverage check
src/fewsnet_snapshot.py       FEWS NET Data Warehouse snapshot (public API) -> landing/fewsnet/
src/rainfall_snapshot.py      full CHIRPS rainfall history per district from HDX -> landing/rainfall_hdx/
src/ndvi_snapshot.py          MODIS vegetation (NDVI) history per district from HDX -> landing/ndvi_hdx/
src/ew_models.py              shared modelling helpers (rolling-origin onset backtest, thresholds, scores)
src/admin1_boundaries.py      simplified admin-1 polygons from OCHA COD (HDX) -> data/admin1_boundaries.csv
src/build_dashboard.py        AI/BI dashboard as code -> dashboards/early_warning.lvdash.json
pipelines/silver_pipeline.py  Lakeflow Declarative Pipeline: bronze -> silver (admin-1 x period), with data-quality rules
notebooks/04_silver_checks.py unmatched names, table sizes, label coverage
pipelines/gold_pipeline.py    silver -> gold: features + labels (no leakage) and the FEWS NET benchmark
notebooks/05_gold_checks.py   leakage tests, label balance, feature completeness, baselines
notebooks/06_models.py        rolling-origin backtest (2019-2025), logreg + gradient boosting, MLflow, vs FEWS NET
notebooks/07_onset_models.py  onset models, NDVI test, hybrid forecast, Unity Catalog registration, risk scores
notebooks/08_backtest_case_studies.py  watchlist skill, lead time per onset vs FEWS NET, case studies
notebooks/09_dashboard_views.py  documented gold.dash_* views for the AI/BI dashboard and Genie
notebooks/10_deploy_dashboard.py push the dashboard JSON with the SDK (superseded by the bundle)
notebooks/11_create_job.py    monthly Job with the SDK (superseded by the bundle)
notebooks/12_fair_backtest.py  fair head-to-head vs FEWS NET, independent IPC check (with coverage), expansion ablation
notebooks/13_country_holdout.py  country and region hold-out
notebooks/14_evaluation_checks.py  publication-lag test, per-country skill, watchlist recall, onset episodes
notebooks/15_watchlist_allocation.py  global vs per-country watchlist shares at equal budget (src/watchlist.py)
notebooks/16_fewsnet_value.py  FEWS NET alone vs model vs stacked combination, residual skill (src/fewsnet_value.py)
notebooks/17_share_target.py  Phase 3+ share regressor vs onset classifier vs blend (src/share_target.py)
notebooks/18_no_country_identity.py  onset model with vs without the country code, pooled and held out
data/admin1_centroids.csv     admin-1 centroids from OCHA COD boundaries (point-map fallback)
data/admin1_boundaries.csv    admin-1 polygons (WKT, ~1 km simplified) from OCHA COD boundaries (choropleth map)
docs/DASHBOARD.md             dashboard layout, Genie space instructions, monthly Job
databricks.yml, resources/    Asset Bundle: monthly Job, Lakeflow pipeline, dashboard (docs/DEPLOY.md)
tests/                        pytest: src/ modules on synthetic data, leakage tests, dashboard JSON up to date
.github/workflows/ci.yml      CI: tests on every push; bundle validate (and manual deploy) with workspace secrets
landing/                      local raw files (git-ignored)
```

### Day 1 steps

1. Get a HAPI app identifier:
   `python src/ingest_local.py --make-id "early-warning-portfolio" <your email>`
2. In Databricks: create a **Git folder** from this repo (or import the files), then run `00_setup`.
   - If it reports falling back to `workspace`, set the `catalog` widget to `workspace` in the other notebooks.
3. Run `01_connectivity_test` with your app identifier as a notebook parameter named `hapi_app_id` (View > Side panel > Parameters > Add parameter).
   - **REACHABLE:** run `02_ingest_hapi`.
   - **BLOCKED:** on your laptop, run `$env:HAPI_APP_ID="<id>"` then `python src/ingest_local.py`, and upload `landing/*` to `/Volumes/<catalog>/bronze/landing/`.
4. Snapshot FEWS NET (public API, 2011 onward): `python src/fewsnet_snapshot.py`, then upload `landing/fewsnet/*.csv` to `/Volumes/<catalog>/bronze/landing/fewsnet/`.
5. Run `03_bronze_autoloader`. Check the IPC coverage table at the bottom.

### Day 3: silver pipeline

Labels come from FEWS NET's history (2011 onward). HAPI's IPC data only starts in 2021, so it serves as a second check. An admin-1 area counts as **Phase 3+** when at least 20% of its FEWS NET units are classified Phase 3 or worse. Kenya is used from 2016, when FEWS NET switched from old provinces to counties.

1. In the Git folder, pull the latest.
   - Rainfall history: HAPI only serves recent rainfall, so run `python src/rainfall_snapshot.py` (HDX CHIRPS, 2010 onward), upload `landing/rainfall_hdx/*.csv` to `/Volumes/<catalog>/bronze/landing/rainfall_hdx/`, and re-run `03_bronze_autoloader`.
2. **Jobs & Pipelines → Create → ETL pipeline** (Lakeflow Declarative Pipeline):
   - Name: `silver_early_warning`, serverless.
   - Source code: `pipelines/silver_pipeline.py` (add existing file).
   - Default catalog: your catalog; default schema: `silver`.
   - Settings → Configuration: add `catalog` = your catalog name.
3. Click **Start**. The pipeline graph shows each table and its data-quality results.
4. Run `notebooks/04_silver_checks`. If table 1 lists unmatched FEWS NET names, add them to `NAME_OVERRIDES` in the pipeline file, push, pull, and start the pipeline again.

### Day 4–5: gold features and labels

`pipelines/gold_pipeline.py` runs in the same pipeline as silver and writes to the `gold` schema:

- `gold.features_admin1_month`: one row per admin-1 × issue month (2011 onward).
  - Features use only data dated at or before the issue month: the current FEWS NET status and its 12-month history, CHIRPS rainfall anomalies (1, 3, 6 and 12-month windows), ACLED conflict (3-month level and change vs. the prior year), WFP staple-price changes, and season.
  - Labels `y_3m` / `y_6m` come from FEWS NET's next *Current Situation* analysis dated on or after t+3 / t+6. `y_*_onset` keeps only areas not in Phase 3+ at issue time.
- `gold.fewsnet_benchmark`: FEWS NET's own projection for each label month, using only reports published by the issue month.

Steps:
1. Pull. Pipeline **Settings → Source code → add** `pipelines/gold_pipeline.py`, then **Save**, then **Run pipeline**.
2. Run `notebooks/05_gold_checks`. All leakage tests must print PASS. Then note the baselines: persistence (about 83% accuracy at 3 months locally) and FEWS NET's projections.

### Day 6: models (MLflow)

Run `notebooks/06_models` (Run all, about 5–10 minutes on serverless).
- **Rolling origin:** each test year 2019–2025 is predicted by a model trained only on labels known before that year began.
- **Models:** logistic regression, gradient boosting, and gradient boosting trained only on areas not yet in Phase 3+ (the onset case). The decision threshold is picked on the last training year, never on the test year.
- **MLflow:** results are logged to the experiment `/Users/<you>/early-warning-experiments` (open it under **Experiments**).
- **Output:** the notebook shows a head-to-head table against persistence and FEWS NET on the same rows, and saves `gold.backtest_predictions` for Day 8.

### Day 7: onset models, NDVI, registration

1. `python src/ndvi_snapshot.py`, then upload `landing/ndvi_hdx/*.csv` to `/Volumes/<catalog>/bronze/landing/ndvi_hdx/`.
2. Pull, run `03_bronze_autoloader` (creates `bronze.ndvi_hdx`), then run the pipeline (adds `silver.ndvi_admin1_month` and the NDVI features in gold).
3. Run `notebooks/07_onset_models`. It:
   - backtests onset models with and without NDVI (MLflow);
   - compares against FEWS NET at FEWS NET's own onset precision;
   - scores the hybrid forecast (persistence + onset alerts);
   - registers `gold.onset_model_3m` / `_6m` in Unity Catalog;
   - writes `gold.risk_scores` and `gold.backtest_onset`.

### Day 8: backtest vs FEWS NET

Run `notebooks/08_backtest_case_studies`. It covers:
- **Watchlist skill:** top 10% and 20% riskiest areas each month vs. chance and vs. FEWS NET. It also scores the model on FEWS NET's own rows, allowed the same number of flags.
- **Lead time:** for every real onset, how many months ahead the model watchlisted it and FEWS NET projected it.
- **Case studies:** Kenya 2021–22, Ethiopia 2021–22, Somalia 2021–23.

It writes `gold.backtest_events` for the dashboard.

### Day 9: dashboard, Genie, Job

Run `notebooks/09_dashboard_views`, then:
- `databricks bundle deploy` creates or updates the 2-page AI/BI dashboard ("Outlook now" and "Track record"), the pipeline and the monthly `early_warning_monthly` Job; see [docs/DEPLOY.md](docs/DEPLOY.md) (notebooks 10 and 11 do the same with the SDK);
- the Genie space is set up by hand: tables, instructions and six trusted SQL queries are in [docs/DASHBOARD.md](docs/DASHBOARD.md).

## Data and attribution

All via [HDX HAPI](https://hapi.humdata.org):
- IPC food security
- WFP market prices
- WFP CHIRPS rainfall (UCSB Climate Hazards Center); full history from HDX subnational rainfall files
- WFP MODIS vegetation (NDVI), from HDX subnational NDVI files
- ACLED-derived conflict events (attribution required)
- COD administrative boundaries (OCHA; admin-1 centroids and simplified polygons in `data/`)

The benchmark is the FEWS NET Data Warehouse snapshot.

This project complements FEWS NET's field-based analysis; it does not replace it.
