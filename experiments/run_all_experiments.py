"""
Run a batch from the D2AR experiment registry.

Defaults to the checkpoint-backed generation tasks and prompting stages.
Tracks progress, handles failures gracefully, and generates comparison reports.

Usage:
    python experiments/run_all_experiments.py --priority-only
    python experiments/run_all_experiments.py --full
    python experiments/run_all_experiments.py --models llada llama --tasks translation summary
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger

from config.base_config import (
    ModelName, TaskName, PipelineStep, ExperimentConfig, ProjectConfig,
)
from config.task_configs import get_task_config
from experiments.run_experiment import (
    ARTIFACT_SCHEMA_VERSION, CHECKPOINT_MODELS, GENERATION_TASKS, PROMPTING_STEPS,
    MODEL_NAME_MAP, TASK_NAME_MAP, PIPELINE_MAP, run_experiment, validate_experiment,
)


def run_all_experiments(
    models: List[ModelName],
    tasks: List[TaskName],
    steps: List[PipelineStep],
    num_samples: int = 200,
    device: str = "cuda",
    resume: bool = True,
) -> Dict[str, Any]:
    """
    Run all experiments in the specified matrix.

    Args:
        models: List of models to evaluate
        tasks: List of tasks to evaluate on
        steps: List of pipeline steps
        num_samples: Number of evaluation samples per experiment
        device: Computing device
        resume: Skip already-completed experiments

    Returns:
        Dictionary of all results
    """
    total = len(models) * len(tasks) * len(steps)
    completed = 0
    failed = 0
    skipped = 0
    all_results = {}

    logger.info(f"\n{'='*70}")
    logger.info(f"STARTING EXPERIMENT MATRIX")
    logger.info(f"  Models: {[m.value for m in models]}")
    logger.info(f"  Tasks: {[t.value for t in tasks]}")
    logger.info(f"  Steps: {[s.value for s in steps]}")
    logger.info(f"  Total experiments: {total}")
    logger.info(f"  Samples per experiment: {num_samples}")
    logger.info(f"{'='*70}\n")

    start_time = time.time()

    for model in models:
        for task in tasks:
            for step in steps:
                experiment_id = f"{model.value}__{task.value}__{step.value}"

                try:
                    config = ExperimentConfig(
                        model_name=model,
                        task_name=task,
                        pipeline_step=step,
                        num_eval_samples=num_samples,
                        device=device,
                        seed=42,
                    )
                    validate_experiment(config)
                    if resume:
                        result = _load_completed_result(config)
                        if result is not None:
                            all_results[experiment_id] = result
                            skipped += 1
                            logger.info(f"[SKIP] {experiment_id} — matching completed artifacts")
                            continue

                    logger.info(f"\n[{completed + failed + skipped + 1}/{total}] Running: {experiment_id}")
                    result = run_experiment(config)
                    all_results[experiment_id] = result
                    completed += 1

                except Exception as e:
                    logger.error(f"[FAILED] {experiment_id}: {e}")
                    all_results[experiment_id] = {
                        "error": str(e),
                        "model_name": model.value,
                        "task_name": task.value,
                        "pipeline_step": step.value,
                    }
                    failed += 1

    elapsed = time.time() - start_time

    # Save aggregated results
    agg_path = Path("results") / "metrics" / "aggregated" / "all_results.json"
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)

    # Generate comparison report
    _generate_comparison_report(all_results, models, tasks, steps)

    # Plotting is optional and cannot invalidate saved metrics.
    try:
        _generate_visualizations(all_results, models, tasks, steps)
    except Exception as exc:
        logger.warning(f"Visualization generation failed: {exc}")

    logger.info(f"\n{'='*70}")
    logger.info(f"EXPERIMENT MATRIX COMPLETE")
    logger.info(f"  Completed: {completed}")
    logger.info(f"  Skipped: {skipped}")
    logger.info(f"  Failed: {failed}")
    logger.info(f"  Total time: {elapsed / 60:.1f} minutes")
    logger.info(f"  Results: {agg_path}")
    logger.info(f"{'='*70}\n")

    return all_results


def _load_completed_result(config: ExperimentConfig) -> Optional[Dict[str, Any]]:
    """Reuse only paired artifacts with the current schema and configuration."""
    metrics_path = config.results_dir / "metrics.json"
    raw_path = config.results_dir / "raw_output.json"
    if not metrics_path.exists() and not raw_path.exists():
        return None

    message = "Existing artifacts are incomplete or incompatible. Archive them before replacing this cell."
    try:
        with metrics_path.open(encoding="utf-8") as file:
            result = json.load(file)
        with raw_path.open(encoding="utf-8") as file:
            raw = json.load(file)
    except (OSError, ValueError) as exc:
        raise ValueError(message) from exc

    metadata = result.get("metadata", {})
    artifact_id = metadata.get("artifact_id")
    if (
        metadata.get("schema_version") != ARTIFACT_SCHEMA_VERSION
        or metadata.get("experiment_config") != config.to_dict()
        or metadata.get("dataset_revision") != get_task_config(config.task_name).hf_dataset_revision
        or not artifact_id
        or raw.get("artifact_id") != artifact_id
        or get_task_config(config.task_name).primary_metric not in result.get("metrics", {})
    ):
        raise ValueError(message)
    return result


def _primary_metric_score(
    all_results: Dict[str, Any], model: ModelName, task: TaskName, step: PipelineStep,
) -> Optional[float]:
    experiment_id = f"{model.value}__{task.value}__{step.value}"
    metric = get_task_config(task).primary_metric
    return all_results.get(experiment_id, {}).get("metrics", {}).get(metric, {}).get("score")


def _generate_comparison_report(
    all_results: Dict[str, Any],
    models: List[ModelName],
    tasks: List[TaskName],
    steps: List[PipelineStep],
) -> None:
    """Summarize each task on its configured primary metric."""
    report_path = Path("results") / "metrics" / "aggregated" / "comparison_report.md"
    lines = [
        "# D2AR experiment summary",
        "",
        f"Generated {datetime.now().isoformat(timespec='seconds')}",
        "",
        "A dash marks a cell without a primary score. See all_results.json for failure details.",
    ]
    for task in tasks:
        lines.extend([
            "",
            f"## {task.value} ({get_task_config(task).primary_metric})",
            "",
            "| Model | " + " | ".join(step.value for step in steps) + " |",
            "| " + " | ".join(["---"] * (len(steps) + 1)) + " |",
        ])
        for model in models:
            scores = [_primary_metric_score(all_results, model, task, step) for step in steps]
            values = [f"{score:.2f}" if score is not None else "—" for score in scores]
            lines.append(f"| {model.value} | " + " | ".join(values) + " |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Comparison report saved to {report_path}")


def _generate_visualizations(
    all_results: Dict[str, Any],
    models: List[ModelName],
    tasks: List[TaskName],
    steps: List[PipelineStep],
) -> None:
    """Plot available scores on separate axes for each task."""
    from src.utils.visualization import plot_pipeline_progression

    for task in tasks:
        data = {}
        for model in models:
            scores = [_primary_metric_score(all_results, model, task, step) for step in steps]
            if any(score is not None for score in scores):
                data[model.value] = {
                    step.value: score if score is not None else float("nan")
                    for step, score in zip(steps, scores)
                }
        if data:
            plot_pipeline_progression(
                data,
                metric_name=get_task_config(task).primary_metric,
                task_name=task.value,
                output_path=f"results/figures/bar_charts/progression_{task.value}.png",
            )


def main():
    parser = argparse.ArgumentParser(description="Run the full experiment matrix")
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument("--priority-only", action="store_true",
                          help="Select the priority model registry")
    coverage.add_argument("--full", action="store_true",
                          help="Include every registered cell, recording unsupported cells as errors")
    parser.add_argument("--models", nargs="+", type=str, default=None,
                        help="Specific models to run")
    parser.add_argument("--tasks", nargs="+", type=str, default=None,
                        help="Specific tasks to run")
    parser.add_argument("--steps", nargs="+", type=str, default=None,
                        help="Specific pipeline steps to run")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-resume", action="store_true",
                        help="Re-run completed experiments")

    args = parser.parse_args()

    project = ProjectConfig()

    # Determine models
    if args.models:
        models = [MODEL_NAME_MAP[m.lower()] for m in args.models]
    elif args.priority_only:
        models = project.priority_models
    else:
        models = list(ModelName) if args.full else list(CHECKPOINT_MODELS)

    # Determine tasks
    if args.tasks:
        tasks = [TASK_NAME_MAP[t.lower()] for t in args.tasks]
    else:
        tasks = list(TaskName) if args.full else list(GENERATION_TASKS)

    # Determine pipeline steps
    if args.steps:
        steps = [PIPELINE_MAP[s.lower()] for s in args.steps]
    else:
        steps = list(PipelineStep) if args.full else list(PROMPTING_STEPS)

    # Ensure directories exist
    project.ensure_dirs()

    # Run
    run_all_experiments(
        models=models,
        tasks=tasks,
        steps=steps,
        num_samples=args.num_samples,
        device=args.device,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
