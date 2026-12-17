"""Run a standalone smoke test or source pretrain → cross-domain fine-tuning."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Lock, Thread
from time import monotonic, strftime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from config.data_paths import DATA_ROOT
from config.datasets.registry import DATASETS
from config.methods.crosshar_config import CROSSHAR_BACKBONES, DEFAULT_BACKBONES as CROSSHAR_DEFAULT_BACKBONES
from scripts.kaggle._recipes import RECIPES
from utils.checkpoint_paths import cross_k_shot_dir, get_output_root, run_component, ssl_checkpoint_path
from utils.data_io import data_sha256

BACKBONES = ("standard", "tstcc", "cnn_transformer", "cnn_lstm", "vit_1d")
EXTENDED_BACKBONES = (*BACKBONES, "cnn_lstm_il", "tstcc_lstm")
BASELINE_SWEEP = {"tstcc", "swav"}
TRANSFER_PROTOCOLS = {
    "none": ("full_ft", "full_finetuning"),
    "full": ("linear_probe", "linear_probing"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=RECIPES)
    parser.add_argument("--run-id", default="benchmark_v1", type=run_component)
    parser.add_argument("--smoke-only", action="store_true",
                        help="Run only the short smoke test. Omit this flag to run full directly.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--backbones", nargs="+", choices=(*EXTENDED_BACKBONES, CROSSHAR_DEFAULT_BACKBONES[0]))
    parser.add_argument("--domains", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--pretrain-epochs", type=int)
    parser.add_argument("--pretrain-batch", type=int)
    parser.add_argument("--warmup-msm-epochs", type=int, default=15)
    parser.add_argument("--finetune-epochs", type=int, default=40)
    parser.add_argument("--finetune-batch", type=int, default=16)
    parser.add_argument("--pretrain-seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2024, 7, 99])
    parser.add_argument("--shots", nargs="+", type=int, default=[10, 20, 30, 50, 80, 100])
    args = parser.parse_args()
    recipe = RECIPES[args.method]
    if args.pretrain_epochs is None:
        args.pretrain_epochs = recipe.epochs
    if args.pretrain_batch is None:
        args.pretrain_batch = recipe.batch_size
    if args.backbones is None:
        if recipe.method == "crosshar":
            args.backbones = list(CROSSHAR_DEFAULT_BACKBONES)
        elif args.method in BASELINE_SWEEP:
            args.backbones = list(BACKBONES)
        else:
            args.backbones = [recipe.backbone or "standard"]
    if recipe.backbone and args.backbones != [recipe.backbone]:
        parser.error(f"{args.method} requires --backbones {recipe.backbone}")
    supported = {"swav": BACKBONES, "crosshar": CROSSHAR_BACKBONES}.get(recipe.method, EXTENDED_BACKBONES)
    if any(backbone not in supported for backbone in args.backbones):
        parser.error(f"{recipe.method} only supports {', '.join(supported)}")
    if min(args.pretrain_epochs, args.finetune_epochs, args.finetune_batch) < 1 or args.pretrain_batch < 2:
        parser.error("Epochs and fine-tune batch must be positive; pretrain batch must be at least 2.")
    if args.method == "crosshar" and not args.smoke_only:
        if not 1 <= args.warmup_msm_epochs < args.pretrain_epochs:
            parser.error("CrossHAR needs 1 <= --warmup-msm-epochs < --pretrain-epochs.")
    if len(args.domains) < 2:
        parser.error("Select at least two domains.")
    if any(len(set(values)) != len(values) for values in (args.domains, args.backbones, args.shots, args.seeds)):
        parser.error("Domains, backbones, k-shot values and seeds must not contain duplicates.")
    if any(k < 1 or k > 100 for k in args.shots) or min(args.pretrain_seed, *args.seeds) < 0:
        parser.error("Shots must be in [1, 100] and seeds must be nonnegative.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Enable a GPU accelerator or choose --device cpu.")
    return args


def commands(args):
    recipe = RECIPES[args.method]

    def pretrain(source, backbone, tag, *, smoke=False):
        method = recipe.method
        smoke_epochs = 2 if method in {"crosshar", "pcl", "tstcc_pcl", "tstcc_swav"} else 1
        epochs = smoke_epochs if smoke else args.pretrain_epochs
        cmd = [
            f"scripts/02_pretrain_ssl/run_pretrain_{method}.py",
            "--datasets", source, "--backbone", backbone, "--tag", tag,
            "--epochs", str(epochs), "--batch_size", str(8 if smoke else args.pretrain_batch),
            "--seed", str(args.pretrain_seed),
        ]
        if method in {"swav", "pcl"}:
            cmd.extend(["--device", args.device, "--num_workers", "0" if smoke or args.device == "cpu" else "2"])
        elif method == "crosshar":
            cmd.extend(["--warmup_msm_epochs", str(1 if smoke else args.warmup_msm_epochs)])
        elif method in {"tstcc_swav", "tstcc_pcl"}:
            cmd.extend(["--num_workers", "0" if smoke or args.device == "cpu" else "2"])
        if recipe.tc_type:
            cmd.extend(["--tc_type", recipe.tc_type])
        if recipe.augmentation:
            cmd.extend(["--aug", recipe.augmentation])
        if smoke and method in {"pcl", "tstcc_pcl", "tstcc_swav"}:
            cmd.extend(["--warmup_epochs", "1"])
            if method in {"pcl", "tstcc_pcl"}:
                cmd.extend(["--num_clusters", "2", "4"])
        return cmd, epochs

    def transfer(source, target, backbone, tag, *, smoke=False):
        shots, seeds = ([10], [args.seeds[0]]) if smoke else (args.shots, args.seeds)
        cmd = [
            "scripts/03_cross_domain/run_few_shot.py",
            "--method", recipe.method, "--backbone", backbone, "--pairs", f"{source}:{target}",
            "--pretrain_tag", tag, "--eval_run", tag,
            "--epochs", str(1 if smoke else args.finetune_epochs),
            "--batch_size", str(16 if smoke else args.finetune_batch),
            "--freeze_modes", *TRANSFER_PROTOCOLS, "--k_shots", *map(str, shots), "--seeds", *map(str, seeds),
        ]
        if recipe.variant:
            cmd.extend(["--variant", recipe.variant])
        return cmd, shots, seeds

    return pretrain, transfer


def launch(cmd, env, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", *cmd]
    heartbeat_seconds = float(env.get("HAR_HEARTBEAT_SECONDS", "30"))
    if not math.isfinite(heartbeat_seconds) or heartbeat_seconds < 0:
        raise ValueError("HAR_HEARTBEAT_SECONDS must be a finite, nonnegative number")
    with log.open("a", encoding="utf-8", buffering=1) as stream:
        output_lock = Lock()

        def emit(text):
            print(text, end="", flush=True)
            stream.write(text)
            stream.flush()

        emit(f"\n[{strftime('%H:%M:%S')}] START {log.stem}\n"
             f"$ {subprocess.list2cmdline(command)}\nLog: {log}\n")
        with subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
        ) as process:
            started = last_output = monotonic()
            stop = Event()

            def report_silence():
                while not stop.wait(heartbeat_seconds):
                    with output_lock:
                        now = monotonic()
                        if process.poll() is None and now - last_output >= heartbeat_seconds:
                            emit(f"[{strftime('%H:%M:%S')}] RUNNING {log.stem}: PID {process.pid}, "
                                 f"elapsed {now - started:.0f}s; no new output for {now - last_output:.0f}s\n")

            monitor = Thread(target=report_silence) if heartbeat_seconds else None
            if monitor is not None:
                monitor.start()
            try:
                for line in process.stdout:
                    with output_lock:
                        last_output = monotonic()
                        emit(line)
                status = process.wait()
            finally:
                stop.set()
                if monitor is not None:
                    monitor.join()
            result = "EXIT OK" if status == 0 else f"EXIT {status}"
            emit(f"[{strftime('%H:%M:%S')}] {result} {log.stem} ({monotonic() - started:.1f}s)\n")
            if status:
                raise RuntimeError(f"Command exited {status}; see {log}")


def verify_pretrain(checkpoint, epochs):
    if checkpoint.stat().st_size == 0:
        raise ValueError(f"Empty checkpoint: {checkpoint}")
    manifest = json.loads((checkpoint.parent / "manifest.json").read_text(encoding="utf-8"))
    with (checkpoint.parent / "history.csv").open(encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    if manifest["epochs"] != epochs or [int(row["epoch"]) for row in history] != list(range(1, epochs + 1)):
        raise ValueError(f"Incomplete training history: {checkpoint.parent}")
    for row in history:
        for key, value in row.items():
            if key in {"loss_total", "train_loss_total", "val_loss_total"} and not math.isfinite(float(value)):
                raise ValueError(f"Non-finite {key}: {checkpoint.parent}")


def verify_transfer(directory, shots, seeds):
    for folder, protocol in TRANSFER_PROTOCOLS.values():
        verify_transfer_protocol(directory, shots, seeds, folder, protocol)


def verify_transfer_protocol(directory, shots, seeds, folder, protocol):
    for k in shots:
        result = directory / f"k{k:03d}" / folder
        summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
        details = json.loads((result / "detailed_all_seeds.json").read_text(encoding="utf-8"))
        if (
            summary["protocol"] != protocol
            or summary["k_value"] != k
            or summary["num_seeds_tested"] != len(seeds)
            or not math.isfinite(summary["overall_metrics"]["macro_f1_mean"])
            or details.keys() != {f"seed_{seed}" for seed in seeds}
        ):
            raise ValueError(f"Incomplete or inconsistent results: {result}")
        for seed in seeds:
            seed_dir = result / "seeds" / str(seed)
            metrics = json.loads((seed_dir / "metrics.json").read_text(encoding="utf-8"))
            matrix = metrics["confusion_matrix"]
            if (
                metrics["train_samples_used"] != 5 * k
                or len(matrix) != 5 or any(len(row) != 5 for row in matrix)
                or matrix != details[f"seed_{seed}"]["confusion_matrix"]
                or (seed_dir / "model_last.pt").stat().st_size == 0
            ):
                raise ValueError(f"Incomplete seed result: {seed_dir}")


def copy_smoke_split(path, smoke_root, per_class):
    data = torch.load(path, map_location="cpu", weights_only=True)
    labels = data["labels"].reshape(-1)
    indices = torch.cat([torch.where(labels == label)[0][:per_class] for label in range(5)])
    if len(indices) == 0:
        raise ValueError(f"No usable windows for smoke test: {path}")
    output = smoke_root / path.relative_to(DATA_ROOT)
    output.parent.mkdir(parents=True, exist_ok=True)
    subset = {key: data[key][indices] for key in ("samples", "labels", "subjects") if key in data}
    torch.save(subset, output)


def smoke_test(args, env, log_dir):
    recipe = RECIPES[args.method]
    source, target = args.domains[:2]
    backbone = args.backbones[0]
    pretrain, transfer = commands(args)
    # Smoke artifacts never enter the benchmark's checkpoint/report trees.
    with tempfile.TemporaryDirectory(prefix="smoke-", dir=log_dir) as tmp:
        smoke_root = Path(tmp)
        data, output = smoke_root / "data", smoke_root / "output"
        splits = [(source, "train"), (target, "train"), (target, "test")]
        if args.method == "crosshar":
            splits.append((source, "val"))
        for domain, split in splits:
            print(f"SMOKE: preparing {domain}/{split}", flush=True)
            copy_smoke_split(DATASETS[domain][split], data, per_class=16)
        smoke_env = {**env, "HAR_DATA_ROOT": str(data), "HAR_OUTPUT_ROOT": str(output)}
        cmd, epochs = pretrain(source, backbone, "smoke", smoke=True)
        launch(cmd, smoke_env, log_dir / "smoke_pretrain.log")
        checkpoint = ssl_checkpoint_path(output, recipe.method, source, backbone, "smoke", variant=recipe.variant)
        verify_pretrain(checkpoint, epochs)
        cmd, shots, seeds = transfer(source, target, backbone, "smoke", smoke=True)
        launch(cmd, smoke_env, log_dir / "smoke_cross.log")
        directory = cross_k_shot_dir(output, source, target, recipe.method, backbone, "smoke", variant=recipe.variant)
        verify_transfer(directory, shots, seeds)
    print(f"SMOKE PASS: {args.method} / {backbone} / {source} → {target}", flush=True)


def run_job(cmd, env, output_dir, job_dir, log_file, verify):
    relative_output = output_dir.relative_to(env["HAR_OUTPUT_ROOT"])
    key = hashlib.sha256(relative_output.as_posix().encode()).hexdigest()[:20]
    started = job_dir / f"{key}.started"
    complete = job_dir / f"{key}.complete"
    if complete.is_file():
        verify()
        print(f"SKIP completed: {output_dir}", flush=True)
        return
    if output_dir.exists():
        if not started.is_file():
            raise FileExistsError(f"Output was not created by this run: {output_dir}. Choose another --run-id.")
        archive = Path(tempfile.mkdtemp(prefix=f"interrupted-{key}-", dir=job_dir))
        output_dir.rename(archive / output_dir.name)
        print(f"Preserved interrupted output in {archive}", flush=True)
    started.touch()
    launch(cmd, env, log_file)
    verify()
    complete.touch()


def check_data(args):
    domains = args.domains[:2] if args.smoke_only else args.domains
    splits = ("train", "val", "test") if args.method == "crosshar" else ("train", "test")
    files = {
        f"{domain}/{split}": DATASETS[domain][split]
        for domain in domains for split in splits
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Set HAR_DATA_ROOT to the directory containing processed/. Missing:\n" + "\n".join(missing))
    return files


def main():
    args = parse_args()
    recipe = RECIPES[args.method]
    files = check_data(args)
    output = get_output_root().resolve()
    log_dir = output / "benchmark_logs" / args.method / args.run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ, "HAR_OUTPUT_ROOT": str(output), "HAR_DATA_ROOT": str(DATA_ROOT),
        "MPLBACKEND": "Agg", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"),
    }
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"{args.method}: device={args.device}, data={DATA_ROOT}, output={output}, run={args.run_id}", flush=True)
    with (log_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"This method/run is already active: {log_dir}") from exc
        if args.smoke_only:
            smoke_test(args, env, log_dir)
            return
        print("FULL: starting directly without a smoke test", flush=True)
        fingerprints = {}
        for key, path in files.items():
            print(f"CHECK DATA: {key} → {path}", flush=True)
            fingerprints[key] = data_sha256(path)
        manifest = {**vars(args), "data": fingerprints, "transfer_protocols": list(TRANSFER_PROTOCOLS)}
        plan_path = log_dir / "plan.json"
        if plan_path.is_file() and json.loads(plan_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("This run ID has a different configuration or data. Choose another --run-id.")
        temporary_plan = plan_path.with_suffix(".tmp")
        temporary_plan.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary_plan.replace(plan_path)
        jobs = log_dir / "jobs"
        jobs.mkdir(exist_ok=True)
        pretrain, transfer = commands(args)
        for backbone in args.backbones:
            for source in args.domains:
                checkpoint = ssl_checkpoint_path(output, recipe.method, source, backbone, args.run_id,
                                                 variant=recipe.variant)
                cmd, epochs = pretrain(source, backbone, args.run_id)
                run_job(cmd, env, checkpoint.parent, jobs, log_dir / backbone / f"{source}_pretrain.log",
                        lambda: verify_pretrain(checkpoint, epochs))
                for target in args.domains:
                    if target == source:
                        continue
                    directory = cross_k_shot_dir(output, source, target, recipe.method, backbone, args.run_id,
                                                variant=recipe.variant)
                    cmd, shots, seeds = transfer(source, target, backbone, args.run_id)
                    run_job(cmd, env, directory, jobs, log_dir / backbone / f"{source}_to_{target}.log",
                            lambda: verify_transfer(directory, shots, seeds))
    print(f"FULL PASS: {args.method} / {args.run_id}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        sys.exit(f"ERROR: {error}")
