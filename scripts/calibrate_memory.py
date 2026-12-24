"""Find the largest per-GPU batch whose training memory is within [low, high) on every GPU.

Each probe is a separate ``beamformer.train --calibrate-steps`` launch (fresh allocator,
full forward/backward/optimizer step on every rank). Memory grows roughly linearly with
the batch, so after two probes a linear fit proposes the next one; a crashed probe
(normally OOM) bounds the search from above.

    python -m scripts.calibrate_memory --config co_train --num-processes 4 --out calibration/co_train
"""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def probe(args, batch_size, passthrough):
    run_dir = Path(args.out) / f"batch-{batch_size:04d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(args.num_processes),
               "--num_machines", "1", "--mixed_precision", "no", "--dynamo_backend", "no",
               "--main_process_port", str(free_port())]
    if args.num_processes > 1:
        command.append("--multi_gpu")
    command += ["-m", "beamformer.train", "--config", args.config, "--batch-size", str(batch_size),
                "--calibrate-steps", str(args.steps), "--save-path", str(run_dir), *passthrough]
    with (run_dir / "probe.log").open("w") as stream:
        code = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT)
    result = {"batch_size": batch_size, "exit_code": code, "log": str(run_dir / "probe.log")}
    marker = run_dir / "calibration.json"
    if code == 0 and marker.exists():
        record = json.loads(marker.read_text())
        used = [m["device_used_fraction"] for m in record["memory"]]
        result.update(min_used=min(used), max_used=max(used), step_seconds=record["step_seconds"],
                      samples_per_second=record["samples_per_second"], global_batch=record["global_batch"],
                      parameters=record["parameters"])
    print(json.dumps(result), flush=True)
    return result


def next_candidate(results, target, tried):
    good = sorted((r["batch_size"], r["max_used"]) for r in results if "max_used" in r)
    failed = [r["batch_size"] for r in results if "max_used" not in r]
    ceiling = min(failed) - 1 if failed else None
    if len(good) >= 2:
        (x0, y0), (x1, y1) = good[-2], good[-1]
        slope = (y1 - y0) / max(x1 - x0, 1)
        guess = int(x1 + (target - y1) / slope) if slope > 0 else x1 * 2
    elif good:
        x, y = good[0]
        guess = int(x * target / y)
    else:
        guess = max(1, min(tried) // 2)
    if ceiling is not None:
        guess = min(guess, ceiling)
    guess = max(1, guess)
    while guess in tried and guess > 1:
        guess -= 1
    return None if guess in tried else guess


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--start", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--low", type=float, default=0.80)
    parser.add_argument("--high", type=float, default=0.90)
    parser.add_argument("--max-probes", type=int, default=8)
    args, passthrough = parser.parse_known_args()
    passthrough = [value for value in passthrough if value != "--"]
    target = (args.low + args.high) / 2

    def fits():
        return [r for r in results if "max_used" in r and r["min_used"] >= args.low and r["max_used"] < args.high]

    results = [probe(args, batch_size, passthrough) for batch_size in args.start]
    tried = {r["batch_size"] for r in results}
    while len(results) < args.max_probes and not fits():
        candidate = next_candidate(results, target, tried)
        if candidate is None:
            break
        tried.add(candidate)
        results.append(probe(args, candidate, passthrough))
    chosen = max(fits(), key=lambda r: r["batch_size"]) if fits() else None
    summary = {"config": args.config, "window": [args.low, args.high], "steps": args.steps,
               "num_processes": args.num_processes, "passthrough": passthrough, "probes": results, "chosen": chosen}
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("chosen:", json.dumps(chosen))
    return 0 if chosen else 1


if __name__ == "__main__":
    sys.exit(main())
