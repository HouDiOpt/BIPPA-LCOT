"""Rerun the paper's reported benchmark cells from the frozen original inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
GIB = 1024**3
SNAPSHOTS = {
    "pkg_BIPPA": ROOT.parent / "bippa/_frozen",
}
REPORTED_LIMITS = {"accurate", "inaccurate", "TL", "ML", "failed_accuracy", "failed_no_solution"}


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def input_path(inputs, cell):
    digest = cell["input_sha256"]
    return inputs / digest / "lcot"


def verify_input(inputs, digest, index):
    source = inputs / digest / "lcot"
    entry = index[digest]
    hashes = {}
    for name in ("arrays.npz", "manifest.json"):
        hashes[name] = sha256(source / name)
        if hashes[name] != entry[name]["sha256"]:
            raise ValueError(f"Checksum mismatch: {source / name}")
    fingerprint = "".join(f"{name} {value}\n" for name, value in sorted(hashes.items()))
    if hashlib.sha256(fingerprint.encode()).hexdigest() != entry["distribution_sha256"]:
        raise ValueError(f"Composite input checksum mismatch: {source}")
    for name, expected in entry.get("badmm", {}).items():
        sidecar = source.parent / "badmm" / name
        if sha256(sidecar) != expected:
            raise ValueError(f"Checksum mismatch: {sidecar}")


def package_path(package):
    return SNAPSHOTS.get(package, ROOT / "snapshots" / package)


def config_for(cell, inputs, output, index):
    cfg = dict(cell, input=str(input_path(inputs, cell)), output=str(output),
               input_sha256=index[cell["input_sha256"]]["distribution_sha256"],
               delete_point=True, budget_seconds=cell.get("budget_seconds", 3600))
    if "package" in cell:
        driver = package_path(cell.get("driver_package", cell["package"])) / cell["driver"]
        if not driver.is_file():
            raise FileNotFoundError(driver)
        cfg.update(package=str(package_path(cell["package"])), driver=str(driver))
    return cfg


def gpu_memory_reader(device):
    if not device:
        return None
    import pynvml

    pynvml.nvmlInit()
    handle = (pynvml.nvmlDeviceGetHandleByIndex(int(device)) if device.isdecimal()
              else pynvml.nvmlDeviceGetHandleByUUID(device))
    return lambda: pynvml.nvmlDeviceGetMemoryInfo(handle).used


def run_worker(cfg, output, gpu_memory):
    import psutil

    worker = ROOT / "benchmark/worker.py"
    cfg_path = output / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    env = dict(os.environ, BIPPA_AUDIT_SCRIPT=str(ROOT / "benchmark/audit_point.py"),
               BIPPA_HPR_SERVER=str(ROOT / "benchmark/hpr_server.jl"))
    for name in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "JULIA"):
        env[f"{name}_NUM_THREADS"] = "1"
    if cfg["platform"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    peak = 0
    peak_gpu = None
    status = None
    with (output / "console.txt").open("w") as console:
        process = subprocess.Popen([sys.executable, str(worker), str(cfg_path)],
                                   env=env, stdout=console, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        tree = None
        started = time.time()
        try:
            while process.poll() is None:
                try:
                    if tree is None:
                        tree = psutil.Process(process.pid)
                    rss = sum(p.memory_info().rss for p in [tree, *tree.children(recursive=True)])
                    peak = max(peak, rss)
                except psutil.Error:
                    pass
                if cfg["platform"] == "gpu" and gpu_memory is not None:
                    memory = gpu_memory()
                    peak_gpu = memory if peak_gpu is None else max(peak_gpu, memory)
                progress = output / "progress.json"
                phase = read_json(progress) if progress.exists() else {}
                if peak > 64 * GIB:
                    status = "ML"
                elif phase.get("phase") == "solve":
                    elapsed = time.time() - phase["solve_start_epoch"] + phase["used_before"]
                    if elapsed > cfg["budget_seconds"] + 120:
                        status = "TL"
                if time.time() - started > cfg["budget_seconds"] + 1800 and status is None:
                    status = "worker_wall_limit"
                if status:
                    break
                time.sleep(0.25)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    result = output / "result.json"
    result = read_json(result) if result.exists() else {}
    result["peak_rss_bytes"] = peak
    result["peak_gpu_bytes"] = peak_gpu
    if status:
        result["status"] = status
    elif process.returncode or result.get("status") in (None, "starting"):
        result["status"] = "worker_error"
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "out/rerun")
    parser.add_argument("--cell", action="append", help="exact cell ID (repeatable)")
    parser.add_argument("--method", action="append", help="method key (repeatable)")
    parser.add_argument("--platform", choices=("cpu", "gpu"))
    parser.add_argument("--list", action="store_true", help="list selected cells without running")
    parser.add_argument("--verify-inputs", action="store_true", help="verify selected input files without solving")
    parser.add_argument("--strict", action="store_true", help="exit nonzero if a rerun status differs from its archived status")
    parser.add_argument("--gpu", help="CUDA device to use for GPU cells")
    args = parser.parse_args()
    catalog = read_json(ROOT / "benchmark.json")
    selected = [cell for cell in catalog
                if (not args.cell or cell["id"] in args.cell)
                and (not args.method or cell["method"] in args.method)
                and (not args.platform or cell["platform"] == args.platform)]
    if not selected or (args.cell and set(args.cell) - {c["id"] for c in selected}):
        parser.error("No matching benchmark cell or an unknown cell ID")
    if args.list:
        for cell in selected:
            print(f'{cell["id"]}\t{cell["method"]}\t{cell["platform"]}\t{cell["archived_status"]}')
        return 0
    inputs = args.inputs.resolve()
    index = read_json(ROOT / "inputs.json")
    if args.verify_inputs and not (args.cell or args.method or args.platform):
        digests = sorted(index)
    else:
        digests = dict.fromkeys(cell["input_sha256"] for cell in selected if cell.get("input_sha256"))
    for digest in digests:
        verify_input(inputs, digest, index)
    if args.verify_inputs:
        print(f"Verified {len(digests)} original inputs")
        return 0
    if not hasattr(os, "sched_getaffinity"):
        parser.error("Benchmark reruns require Linux")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    use_gpu = any(c["platform"] == "gpu" and c["archived_status"] != "not_run" for c in selected)
    if use_gpu:
        if not gpu or "," in gpu or gpu == "-1":
            parser.error("Select one GPU with --gpu or CUDA_VISIBLE_DEVICES")
    gpu_memory = gpu_memory_reader(gpu) if use_gpu else None
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = output / "summary.jsonl"
    failed = False
    for cell in selected:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+", cell["id"])
        if cell["archived_status"] == "not_run":
            status, metrics = "not_run", {}
        elif cell.get("unavailable"):
            status, metrics = "unavailable", {"reason": cell["unavailable"]}
        else:
            folder = output / cell["id"]
            folder.mkdir()
            try:
                result = run_worker(config_for(cell, inputs, folder, index), folder, gpu_memory)
                status = result["status"]
                metrics = {key: result.get(key) for key in
                           ("solve_seconds", "solve_seconds_summed", "eta_max", "peak_rss_bytes",
                            "peak_gpu_bytes", "error")}
            except (OSError, ImportError) as exc:
                status, metrics = "unavailable", {"reason": str(exc)}
        row = dict(id=cell["id"], archived_status=cell["archived_status"], rerun_status=status, **metrics)
        with summary.open("a") as data:
            data.write(json.dumps(row) + "\n")
        print(f'{cell["id"]}: {status}', flush=True)
        failed |= status not in REPORTED_LIMITS | {"not_run"}
        failed |= args.strict and status != cell["archived_status"]
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
