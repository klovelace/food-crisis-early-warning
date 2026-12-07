# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 11 · Create (or update) the monthly refresh Job
# MAGIC Job as code: six tasks on serverless compute, each depending on the one before, scheduled for the 25th of
# MAGIC every month (CHIRPS rainfall and MODIS NDVI for the month are out by then), email on failure.
# MAGIC
# MAGIC | # | Task | Runs |
# MAGIC |---|---|---|
# MAGIC | 1 | `ingest_hapi` | `02_ingest_hapi` (only if a HAPI app identifier is given below) |
# MAGIC | 2 | `bronze` | `03_bronze_autoloader` |
# MAGIC | 3 | `silver_gold` | Lakeflow pipeline `silver_early_warning` |
# MAGIC | 4 | `gold_checks` | `05_gold_checks` (fails the job if a leakage test fails) |
# MAGIC | 5 | `score` | `07_onset_models` (retrain, register, score the latest month) |
# MAGIC | 6 | `views` | `09_dashboard_views` |
# MAGIC
# MAGIC Re-running this notebook updates the existing Job of the same name instead of creating a duplicate.
# MAGIC The HAPI app identifier is stored only in the Job's parameters in your workspace, never in the repo.

# COMMAND ----------

import os

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

dbutils.widgets.text("hapi_app_id", "", "HAPI app identifier (blank = skip task 1)")
dbutils.widgets.text("job_name", "early_warning_monthly", "Job name")
dbutils.widgets.text("catalog", "early_warning", "Catalog name")
dbutils.widgets.text("pipeline_name", "silver_early_warning", "Pipeline name")

w = WorkspaceClient()
me = w.current_user.me().user_name
app_id = dbutils.widgets.get("hapi_app_id").strip()
job_name = dbutils.widgets.get("job_name")
catalog = dbutils.widgets.get("catalog")
nb_dir = os.getcwd().removeprefix("/Workspace")          # this Git folder's notebooks/ directory

dbutils.widgets.text("pipeline_id", "", "Pipeline ID (from its URL; blank = look up by name)")
pipe_name = dbutils.widgets.get("pipeline_name")
pipeline_id = dbutils.widgets.get("pipeline_id").strip()
if not pipeline_id:   # on Free Edition serverless the pipelines list can come back empty: then paste the ID
    pipes = [p for p in w.pipelines.list_pipelines() if (p.name or "").strip() == pipe_name]
    assert len(pipes) == 1, (f"could not find pipeline {pipe_name}; open it under Jobs & Pipelines and paste the "
                             "ID from its URL (/pipelines/<id>) into the pipeline_id widget")
    pipeline_id = pipes[0].pipeline_id
print("pipeline:", pipe_name, pipeline_id)


def nb(key, notebook, after=None, extra=None):
    return jobs.Task(task_key=key,
                     depends_on=[jobs.TaskDependency(task_key=after)] if after else None,
                     notebook_task=jobs.NotebookTask(notebook_path=f"{nb_dir}/{notebook}",
                                                     base_parameters={"catalog": catalog, **(extra or {})}))


tasks = []
if app_id:
    tasks.append(nb("ingest_hapi", "02_ingest_hapi", extra={"hapi_app_id": app_id}))
tasks += [
    nb("bronze", "03_bronze_autoloader", after="ingest_hapi" if app_id else None),
    jobs.Task(task_key="silver_gold", depends_on=[jobs.TaskDependency(task_key="bronze")],
              pipeline_task=jobs.PipelineTask(pipeline_id=pipeline_id)),
    nb("gold_checks", "05_gold_checks", after="silver_gold"),
    nb("score", "07_onset_models", after="gold_checks"),
    nb("views", "09_dashboard_views", after="score"),
]

settings = dict(
    name=job_name,
    tasks=tasks,
    schedule=jobs.CronSchedule(quartz_cron_expression="0 0 6 25 * ?", timezone_id="UTC",
                               pause_status=jobs.PauseStatus.UNPAUSED),
    email_notifications=jobs.JobEmailNotifications(on_failure=[me]),
    max_concurrent_runs=1,
    tags={"project": "food-crisis-early-warning"},
)

existing = [j for j in w.jobs.list(name=job_name)]
if existing:
    job_id = existing[0].job_id
    w.jobs.reset(job_id=job_id, new_settings=jobs.JobSettings(**settings))
    print(f"updated job {job_id}")
else:
    job_id = w.jobs.create(**settings).job_id
    print(f"created job {job_id}")
print("tasks:", " -> ".join(t.task_key for t in tasks))
print("schedule: 06:00 UTC on the 25th of each month; failure emails to the job owner")
print(f"open: {w.config.host}/jobs/{job_id}")