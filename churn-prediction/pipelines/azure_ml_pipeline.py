"""
Azure ML Pipeline — churn prediction end-to-end.

Steps:
  1. preprocess  — clean, feature-engineer, split data
  2. train       — tune & select best model
  3. evaluate    — compute test metrics, write report
  4. register    — push best model to Azure ML Model Registry

Run locally (dry-run, no AML submission):
    python pipelines/azure_ml_pipeline.py --dry-run

Submit to Azure ML:
    python pipelines/azure_ml_pipeline.py
"""

import argparse
import os
import yaml


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Step definitions
# ---------------------------------------------------------------------------

def make_preprocess_step(cfg, inputs, run_config):
    from azureml.pipeline.steps import PythonScriptStep
    from azureml.pipeline.core import PipelineData

    processed_data = PipelineData(
        "processed_data",
        datastore=inputs["datastore"],
        output_path_on_compute="data/processed",
    )
    step = PythonScriptStep(
        name="preprocess",
        script_name="src/preprocess.py",
        arguments=["--config", "config.yaml"],
        outputs=[processed_data],
        compute_target=cfg["azure_ml"]["compute_target"],
        runconfig=run_config,
        allow_reuse=True,
    )
    return step, processed_data


def make_train_step(cfg, processed_data, run_config):
    from azureml.pipeline.steps import PythonScriptStep
    from azureml.pipeline.core import PipelineData

    model_output = PipelineData(
        "model_output",
        datastore=None,
        output_path_on_compute="models",
    )
    step = PythonScriptStep(
        name="train",
        script_name="src/train.py",
        arguments=["--config", "config.yaml"],
        inputs=[processed_data],
        outputs=[model_output],
        compute_target=cfg["azure_ml"]["compute_target"],
        runconfig=run_config,
        allow_reuse=False,
    )
    return step, model_output


def make_evaluate_step(cfg, processed_data, model_output, run_config):
    from azureml.pipeline.steps import PythonScriptStep
    from azureml.pipeline.core import PipelineData

    report_output = PipelineData(
        "report_output",
        datastore=None,
        output_path_on_compute="reports",
    )
    step = PythonScriptStep(
        name="evaluate",
        script_name="src/evaluate.py",
        arguments=["--config", "config.yaml"],
        inputs=[processed_data, model_output],
        outputs=[report_output],
        compute_target=cfg["azure_ml"]["compute_target"],
        runconfig=run_config,
        allow_reuse=False,
    )
    return step, report_output


def make_register_step(cfg, model_output, report_output, run_config):
    from azureml.pipeline.steps import PythonScriptStep

    step = PythonScriptStep(
        name="register",
        script_name="src/register.py",
        arguments=["--config", "config.yaml"],
        inputs=[model_output, report_output],
        compute_target=cfg["azure_ml"]["compute_target"],
        runconfig=run_config,
        allow_reuse=False,
    )
    return step


# ---------------------------------------------------------------------------
# Run config helper
# ---------------------------------------------------------------------------

def build_run_config(ws, cfg):
    from azureml.core import Environment
    from azureml.core.runconfig import RunConfiguration

    env = Environment.from_pip_requirements(
        name="churn-env",
        file_path="requirements.txt",
    )
    run_config = RunConfiguration()
    run_config.environment = env
    return run_config


# ---------------------------------------------------------------------------
# Pipeline assembly & submission
# ---------------------------------------------------------------------------

def build_pipeline(ws, cfg):
    from azureml.core import Datastore
    from azureml.pipeline.core import Pipeline

    datastore = ws.get_default_datastore()
    run_config = build_run_config(ws, cfg)
    inputs = {"datastore": datastore}

    preprocess_step, processed_data = make_preprocess_step(cfg, inputs, run_config)
    train_step, model_output = make_train_step(cfg, processed_data, run_config)
    evaluate_step, report_output = make_evaluate_step(cfg, processed_data, model_output, run_config)
    register_step = make_register_step(cfg, model_output, report_output, run_config)

    pipeline = Pipeline(
        workspace=ws,
        steps=[preprocess_step, train_step, evaluate_step, register_step],
        description="Churn prediction end-to-end pipeline",
    )
    pipeline.validate()
    print("Pipeline validated successfully.")
    return pipeline


def submit_pipeline(pipeline, cfg):
    from azureml.core import Experiment

    experiment = Experiment(
        workspace=pipeline.workspace,
        name=cfg["azure_ml"]["experiment_name"],
    )
    run = experiment.submit(pipeline)
    print(f"Pipeline submitted. Run ID: {run.id}")
    print(f"Monitor at: {run.get_portal_url()}")
    run.wait_for_completion(show_output=True)
    return run


def publish_pipeline(pipeline, cfg):
    published = pipeline.publish(
        name=cfg["azure_ml"]["pipeline_name"],
        description="Churn prediction pipeline — published endpoint",
        continue_on_step_failure=False,
    )
    print(f"Pipeline published. Endpoint: {published.endpoint}")
    return published


# ---------------------------------------------------------------------------
# Dry-run (local sequential execution)
# ---------------------------------------------------------------------------

def dry_run(config_path: str) -> None:
    print("=== DRY RUN (local execution) ===\n")

    print("[1/4] Preprocessing...")
    import sys
    sys.path.insert(0, "src")
    from preprocess import run as run_preprocess
    run_preprocess(config_path)

    print("\n[2/4] Training...")
    from train import run as run_train
    run_train(config_path)

    print("\n[3/4] Evaluating...")
    from evaluate import run as run_evaluate
    run_evaluate(config_path)

    print("\n[4/4] Registering...")
    from register import run as run_register
    run_register(config_path)

    print("\n=== DRY run complete ===")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Submit or dry-run the churn prediction pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Run locally without Azure ML")
    parser.add_argument("--publish", action="store_true", help="Publish pipeline as a REST endpoint after submission")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.dry_run:
        dry_run(args.config)
        return

    try:
        from azureml.core import Workspace
    except ImportError:
        raise SystemExit("azureml-sdk is required for pipeline submission. Run: pip install azureml-sdk")

    ws = Workspace(
        subscription_id=cfg["azure_ml"]["subscription_id"],
        resource_group=cfg["azure_ml"]["resource_group"],
        workspace_name=cfg["azure_ml"]["workspace_name"],
    )
    print(f"Connected to workspace: {ws.name}")

    pipeline = build_pipeline(ws, cfg)
    run = submit_pipeline(pipeline, cfg)

    if args.publish:
        publish_pipeline(pipeline, cfg)


if __name__ == "__main__":
    main()
