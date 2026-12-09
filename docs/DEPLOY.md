# Deploying with Databricks Asset Bundles, and CI

The monthly Job, the Lakeflow pipeline and the AI/BI dashboard are declared in [`databricks.yml`](../databricks.yml)
and [`resources/`](../resources). One command creates or updates all three, from the files as committed:

```
databricks bundle validate
databricks bundle deploy
databricks bundle run monthly_refresh            # optional: run the refresh now
databricks bundle run monthly_refresh --params hapi_app_id=<your HAPI app identifier>   # include HAPI ingestion
```

| Resource key | What | Defined in |
|---|---|---|
| `monthly_refresh` | Job `early_warning_monthly`: HAPI ingest (only if `hapi_app_id` is given) → bronze → pipeline → gold checks → score → dashboard views, 06:00 UTC on the 25th | `resources/monthly_job.yml` |
| `silver_early_warning` | Lakeflow pipeline (`pipelines/silver_pipeline.py`, `pipelines/gold_pipeline.py`), serverless | `resources/pipeline.yml` |
| `early_warning` | AI/BI dashboard from `dashboards/early_warning.lvdash.json` on the Serverless Starter Warehouse | `resources/dashboard.yml` |

The Job runs the notebooks deployed by the bundle (under `.bundle/food_crisis_early_warning/prod/files`), not the
Git folder, so a scheduled run always uses the last deployed version.

## Where to run the CLI

- **Databricks web terminal** (Git folder → *Web Terminal*): the CLI is already signed in as you. `cd` into the Git
  folder and run the commands above.
- **Your laptop:** install the [Databricks CLI](https://docs.databricks.com/dev-tools/cli/install.html), then
  `databricks auth login --host <workspace URL>` (signs in through the browser).

## First deployment: adopt the resources that already exist

The Job, pipeline and dashboard were first created by notebooks 10 and 11 and in the UI. Bind them to the bundle
once, so `deploy` updates them in place (same IDs, URLs, run history and tables) instead of creating copies:

```
databricks bundle deployment bind silver_early_warning <pipeline id> --auto-approve
databricks bundle deployment bind monthly_refresh <job id> --auto-approve
databricks bundle deployment bind early_warning <dashboard id> --auto-approve
databricks bundle deploy
```

The IDs are in each resource's URL. Skip this in a fresh workspace: `deploy` creates everything.

The Job and pipeline keep their IDs. The dashboard does not: the bundle keeps it in its own folder
(`.bundle/food_crisis_early_warning/prod/resources`), so the first deploy moves the old dashboard to the trash and
publishes a new one with a new ID and URL. Update any bookmarks or links to the dashboard after that first deploy.
Uploads follow `.gitignore`, so local-only files (`landing/`, private notes) are never sent to the workspace.
After binding, notebooks 10 and 11 are no longer needed; running them would overwrite the bundle's settings until
the next deploy.

## CI (GitHub Actions)

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push and pull request:

1. **Tests** (`pytest`, no Databricks needed): the shared modelling code in `src/` on synthetic data, including
   leakage tests (changing labels that resolve after a fold's start must not change that fold's predictions), the
   watchlist budget rules, and a check that `dashboards/early_warning.lvdash.json` matches `src/build_dashboard.py`.
2. **Bundle validation**, when the repository has two secrets: `DATABRICKS_HOST` (the workspace URL) and
   `DATABRICKS_TOKEN` (a personal access token, created under *Settings → Developer → Access tokens*). Without them
   this step is skipped with a notice.
3. **Deployment** only when started by hand: *Actions → CI → Run workflow*, tick *deploy*.

Run the tests locally with `pip install -r requirements-dev.txt` then `pytest`.
