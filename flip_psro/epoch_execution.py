import subprocess
from multiprocessing import Process, Queue
from typing import List, Tuple
from pathlib import Path
import json
from flip_psro.mlflow_utils import MLflowRunContext
from poolflip.common import log_config_as_yaml


def reformat_run_ids(run_ids: List[str]) -> str:
    return ",".join([run_id if run_id is not None else "None" for run_id in run_ids])


def execute_one_epoch(
    defender: str,
    attacker: str,
    env: str,
    defender_run_id: str,
    attacker_run_ids: List[str],
    attacker_probabilities: List[float],
):
    training_cmd = _build_training_command(
        defender,
        attacker,
        env,
        defender_run_id,
        attacker_probabilities,
        attacker_run_ids,
    )
    training_process = dispatch_process(training_cmd)
    training_run_id = collect_single_process(training_process, "training")

    attackers = attacker.split(",")
    evaluation_cmds = [
        (
            att,
            _build_evaluation_command(
                defender, att, env, training_run_id, attacker_run_ids[ndx]
            ),
        )
        for ndx, att in enumerate(attackers)
    ]

    queue = Queue()
    processes = []

    for attacker_name, cmd in evaluation_cmds:
        print(f"Dispatching evaluation command for {attacker_name}: {' '.join(cmd)}")
        proc = dispatch_process(cmd)
        p = Process(
            target=collect_single_process_with_queue, args=(proc, attacker_name, queue)
        )
        p.start()
        processes.append(p)

    results = {}
    for _ in processes:
        name, run_id, error = queue.get()
        if error:
            print(f"[{name} ERROR]: {error}")
        results[name] = run_id

    for p in processes:
        p.join()

    evaluation_run_ids = [(attacker, results.get(attacker)) for attacker in attackers]
    print(f"Evaluation run IDs: {evaluation_run_ids}")
    return training_run_id, evaluation_run_ids


def _build_training_command(
    defender: str,
    attacker: str,
    env: str,
    defender_run_id: str,
    attacker_probabilities: List[float],
    attacker_run_ids: List[str],
) -> List[str]:
    cmd = [
        "python",
        "train.py",
        "--defender",
        defender,
        "--attacker",
        attacker,
        "--env",
        env,
    ]
    if defender_run_id:
        cmd += ["--defender_run_id", defender_run_id]
    if attacker_probabilities is not None:
        cmd += [
            "--attacker_probabilities",
            ",".join(f"{p:.2f}" for p in attacker_probabilities),
        ]
    if attacker_run_ids:
        cmd += [
            "--attacker_run_id",
            reformat_run_ids(attacker_run_ids),
        ]
    return cmd


def _build_evaluation_command(
    defender: str,
    attacker: str,
    env: str,
    defender_run_id: str,
    attacker_run_id: str,
) -> List[str]:
    cmd = [
        "python",
        "eval.py",
        "--defender",
        defender,
        "--attacker",
        attacker,
        "--env",
        env,
    ]
    if defender_run_id:
        cmd += ["--defender_run_id", reformat_run_ids([defender_run_id])]
    if attacker_run_id:
        cmd += ["--attacker_run_id", reformat_run_ids([attacker_run_id])]
    return cmd


def dispatch_process(cmd: List[str]) -> subprocess.Popen:
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )


def collect_single_process(process: subprocess.Popen, name: str) -> str:
    output_lines = []
    run_id = None

    for line in process.stdout:
        print(line, end="")
        output_lines.append(line)
        if "Run ID:" in line:
            run_id = line.strip().split("Run ID:")[-1].strip()

    process.wait()

    if process.returncode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.returncode}")
    if not run_id:
        raise RuntimeError(f"Could not find run ID in {name} output")

    return run_id


def collect_single_process_with_queue(
    process: subprocess.Popen, name: str, queue: Queue
):
    run_id = None
    try:
        for line in process.stdout:
            print(line, end="")
            if "Run ID:" in line:
                run_id = line.strip().split("Run ID:")[-1].strip()

        process.wait()

        if process.returncode != 0:
            queue.put(
                (name, None, f"{name} failed with exit code {process.returncode}")
            )
            return
        if not run_id:
            queue.put((name, None, f"Could not find run ID in {name} output"))
            return

        queue.put((name, run_id, None))
    except Exception as e:
        queue.put((name, None, str(e)))


def save_training_log(
    iteration: int,
    run_id: str,
    output_path: Path,
) -> None:
    """Save training run ID to a JSON file in matrix format.

    Args:
        iteration: Current iteration number
        run_id: MLflow run ID
        output_file: Name of output file
        tmp_dir: Temporary directory for file storage
    """
    try:
        # Create new data for this iteration
        new_data = {"run_id": run_id}

        # Load existing data if file exists
        if output_path.exists():
            with open(output_path, "r") as f:
                data = json.load(f)
        else:
            data = {"matrix": {}}

        # Update the matrix with new iteration data
        data["matrix"][str(iteration)] = new_data

        # Save updated data
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

        print(f"\nTraining run ID saved to {output_path}")
    except Exception as e:
        print(f"Error saving training log: {e}")
        raise


def save_evaluation_log(
    iteration: int,
    eval_results: List[Tuple[str, str]],
    output_path: Path,
    attacker_run_ids: List[str] = None,
) -> None:
    """Save evaluation run IDs to a JSON file in matrix format.

    Args:
        iteration: Current iteration number
        eval_results: List of (attacker_type, eval_run_id) tuples
        output_file: Name of output file
        tmp_dir: Temporary directory for file storage
        attacker_run_ids: Optional list of run IDs for PPO attackers
    """
    try:
        # Create new data for this iteration
        new_data = {}
        for i, (attacker, eval_run_id) in enumerate(eval_results):
            # For PPO attackers, use the run ID to distinguish between them
            if attacker == "ppo" and attacker_run_ids and i < len(attacker_run_ids):
                # Use a unique key that includes both the attacker type and run ID
                key = f"ppo_{attacker_run_ids[i]}"
            elif attacker == "ppo" and attacker_run_ids and i >= len(attacker_run_ids):
                # This is a self-evaluation case
                key = f"ppo_self_{eval_run_id}"
            else:
                key = attacker
            new_data[key] = eval_run_id

        # Load existing data if file exists
        if output_path.exists():
            with open(output_path, "r") as f:
                data = json.load(f)
        else:
            data = {"matrix": {}}

        # Update the matrix with new iteration data
        data["matrix"][str(iteration)] = new_data

        # Save updated data
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

        print(f"\nEvaluation run IDs saved to {output_path}")
    except Exception as e:
        print(f"Error saving evaluation log: {e}")
        raise


def log_configs_to_mlflow(
    mlflow_ctx: MLflowRunContext,
    base_cfg: dict,
    defender_config: dict,
    attacker_configs: dict,
):
    """Log all configurations to MLflow.

    Args:
        mlflow_ctx: MLflow context
        base_cfg: Base configuration
        defender_config: Defender configuration
        attacker_configs: Attacker configurations
    """
    # Log individual configs
    log_config_as_yaml(base_cfg, "base_config.yaml")
    log_config_as_yaml(defender_config, "defender_config.yaml")

    if isinstance(attacker_configs, dict):
        for attacker, config in attacker_configs.items():
            log_config_as_yaml(config, f"attacker_{attacker}_config.yaml")
    else:
        log_config_as_yaml(attacker_configs, "attacker_config.yaml")

    # Log all configs together
    if isinstance(attacker_configs, dict):
        mlflow_ctx.log_configs(
            base_cfg, {"defender": defender_config, **attacker_configs}
        )
    else:
        mlflow_ctx.log_configs(
            base_cfg,
            {"defender": defender_config, "attacker": attacker_configs},
        )
