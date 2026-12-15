import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time


WINDOW_SECONDS = 14
PAIRS = 6
SIZES = (1536, 3072)
T_95 = 2.570582  # Student's t, two-sided, six paired differences
BENCHMARK_FIELDS = (
    "mode", "n", "start_ns", "end_ns", "launches", "mean_kernel_ms",
    "process_cpu_ns", "sampler_cpu_ns", "sampler_samples", "valid_power_samples",
)


def capture_monitor(stream, raw_path, samples):
    columns = None
    with raw_path.open("w", buffering=1) as raw:
        for line in stream:
            now = time.monotonic_ns()
            raw.write(f"{now}\t{line}")
            values = next(csv.reader([line]))
            if "power_usage" in values:
                columns = values
            elif columns and len(values) == len(columns):
                fields = dict(zip(columns, values))
                try:
                    power = float(fields["power_usage"])
                    cap = float(fields["max_power"])
                except ValueError:
                    continue
                if math.isfinite(power) and power >= 0 and cap > 0:
                    samples.append((now, power, cap))


def cpu_package(cpu):
    return int(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id").read_text())


def find_cpu_energy(bdf):
    pci = Path("/sys/bus/pci/devices") / bdf
    allowed_cpus = sorted(os.sched_getaffinity(0))
    allowed_packages = {cpu_package(cpu) for cpu in allowed_cpus}
    numa = int((pci / "numa_node").read_text())
    local_cpus = (pci / "local_cpulist").read_text().strip()
    package = cpu_package(int(local_cpus.split(",")[0].split("-")[0]))
    print(f"GPU NUMA node {numa}, local CPUs {local_cpus}, package {package}; "
          f"job CPU packages {sorted(allowed_packages)}, CPUs {allowed_cpus}", flush=True)
    for zone in sorted(Path("/sys/class/powercap").glob("intel-rapl:*")):
        name = (zone / "name").read_text().strip()
        counter = zone / "energy_uj"
        try:
            counter.read_text()
            readable = True
        except OSError as exc:
            print(f"{counter}: {exc}", flush=True)
            readable = False
        print(f"RAPL zone {zone.name}: {name}, readable={readable}", flush=True)
        if readable and name == "core" and allowed_packages == {package}:
            parent = Path("/sys/class/powercap") / zone.name.rsplit(":", 1)[0]
            if (parent / "name").read_text().strip() == f"package-{package}":
                return counter, int((zone / "max_energy_range_uj").read_text())
    return None, None


def read_energy(bdf, cpu_counter, log):
    cpu_time = time.monotonic_ns()
    cpu_uj = int(cpu_counter.read_text()) if cpu_counter else None
    cpu_time = (cpu_time + time.monotonic_ns()) // 2
    command = ["amd-smi", "metric", "-g", bdf, "--energy", "--json"]
    started = time.monotonic_ns()
    completed = subprocess.run(command, capture_output=True, text=True, timeout=5)
    ended = time.monotonic_ns()
    api_read = None
    try:
        metric = json.loads(completed.stdout)["gpu_data"][0]["energy"]["total_energy_consumption"]
        if completed.returncode == 0 and metric["unit"] == "J":
            api_read = float(metric["value"])
    except (KeyError, ValueError, IndexError, TypeError):
        pass
    log.write(json.dumps({"start_ns": started, "end_ns": ended, "socket_J": api_read,
                          "rapl_ns": cpu_time, "cpu_core_uJ": cpu_uj,
                          "stdout": completed.stdout, "stderr": completed.stderr}) + "\n")
    return {"socket_ns": (started + ended) // 2, "socket_J": api_read,
            "cpu_ns": cpu_time, "cpu_uJ": cpu_uj}


def run_trial(executable, bdf, result_dir, pair, n, mode, samples, cpu_counter, cpu_max):
    stem = result_dir / f"gemm_{n}_pair{pair}_{mode}"
    with stem.with_suffix(".log").open("w") as log, \
            stem.with_suffix(".energy.jsonl").open("w") as energy_log, \
            subprocess.Popen([str(executable), mode, str(n), str(WINDOW_SECONDS)],
                             stdout=subprocess.PIPE, stderr=log, text=True) as bench:
        if bench.stdout.readline().strip() != "measuring":
            raise RuntimeError(f"GEMM failed to start, see {log.name}")
        window_started = time.monotonic()
        time.sleep(2)
        first = read_energy(bdf, cpu_counter, energy_log)
        time.sleep(max(0, window_started + WINDOW_SECONDS - 2 - time.monotonic()))
        last = read_energy(bdf, cpu_counter, energy_log)
        data, _ = bench.communicate(timeout=WINDOW_SECONDS + 15)
        if bench.returncode:
            raise RuntimeError(f"GEMM failed, see {log.name}")

    values = next(csv.reader([data.strip()]))
    if len(values) != len(BENCHMARK_FIELDS):
        raise RuntimeError(f"Unexpected GEMM output in {stem.name}: {data!r}")
    row = dict(zip(BENCHMARK_FIELDS, values))
    started, ended = int(row["start_ns"]), int(row["end_ns"])
    elapsed_ns = ended - started
    trim_ns = 1_200_000_000
    window = [(power, cap) for timestamp, power, cap in samples
              if started + trim_ns <= timestamp <= ended - trim_ns]
    if len(window) < 8:
        raise RuntimeError(f"Only {len(window)} valid external power readings for {stem.name}")
    powers, caps = zip(*window)
    socket_w = None
    if None not in [first["socket_J"], last["socket_J"]]:
        socket_w = (last["socket_J"] - first["socket_J"]) * 1e9 / (last["socket_ns"] - first["socket_ns"])
        if not 0 < socket_w < max(caps) * 1.25:
            socket_w = None
    cpu_w = None
    if cpu_counter:
        cpu_w = ((last["cpu_uJ"] - first["cpu_uJ"]) % cpu_max) * 1000 / (last["cpu_ns"] - first["cpu_ns"])
    row.update(pair=pair, elapsed_s=elapsed_ns / 1e9, launches_per_s=int(row["launches"]) * 1e9 / elapsed_ns,
               process_core_percent=100 * int(row["process_cpu_ns"]) / elapsed_ns,
               sampler_core_percent=100 * int(row["sampler_cpu_ns"]) / elapsed_ns,
               external_samples=len(window), socket_w=statistics.mean(powers), socket_min_w=min(powers),
               socket_max_w=max(powers), cap_w=max(caps),
               samples_at_cap=sum(power >= cap for power, cap in window),
               socket_w_from_energy=socket_w, cpu_core_w_from_energy=cpu_w)
    return row


def write_results(trials, result_dir):
    with (result_dir / "trials.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=trials[0].keys())
        writer.writeheader()
        writer.writerows(trials)

    metrics = ("socket_w", "socket_w_from_energy", "cpu_core_w_from_energy",
               "process_core_percent", "sampler_core_percent", "mean_kernel_ms", "launches_per_s")
    lines = ["n,metric,pairs,off_mean,on_mean,on_minus_off,ci95_half_width"]
    for n in SIZES:
        by_pair = [{row["mode"]: row for row in trials if int(row["n"]) == n and row["pair"] == pair}
                   for pair in range(1, PAIRS + 1)]
        for metric in metrics:
            measures = [(entry["off"][metric], entry["on"][metric]) for entry in by_pair]
            if any(None in pair for pair in measures):
                continue
            off, on = zip(*[(float(a), float(b)) for a, b in measures])
            differences = [b - a for a, b in zip(off, on)]
            half_width = T_95 * statistics.stdev(differences) / math.sqrt(PAIRS)
            lines.append(f"{n},{metric},{PAIRS},{statistics.mean(off):.6f},{statistics.mean(on):.6f},"
                         f"{statistics.mean(differences):.6f},{half_width:.6f}")
    (result_dir / "paired_summary.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    bdf = subprocess.check_output([str(args.executable.resolve()), "--device"], text=True).strip()
    print(f"Node {os.uname().nodename}; AMD SMI BDF {bdf}; {PAIRS} paired trials per size", flush=True)
    try:
        cpu_counter, cpu_max = find_cpu_energy(bdf)
    except (OSError, ValueError) as exc:
        print(f"CPU energy counter discovery failed: {exc}", flush=True)
        cpu_counter, cpu_max = None, None
    print(f"CPU core energy counter: {cpu_counter}", flush=True)
    command = ["amd-smi", "monitor", "-g", bdf, "-p", "-w", "1", "--csv"]
    samples = []
    trials = []
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with (args.result_dir / "amd_smi_monitor.stderr.log").open("w") as monitor_err, \
            subprocess.Popen(command, stdout=subprocess.PIPE, stderr=monitor_err, text=True, env=env) as monitor:
        collector = threading.Thread(target=capture_monitor,
                                     args=(monitor.stdout, args.result_dir / "amd_smi_monitor.raw.txt", samples))
        collector.start()
        try:
            time.sleep(3)
            if len(samples) < 2 or monitor.poll() is not None:
                raise RuntimeError("AMD SMI monitor did not produce live external power readings")
            for n in SIZES:
                for pair in range(1, PAIRS + 1):
                    order = ("off", "on") if pair % 2 else ("on", "off")
                    for mode in order:
                        print(f"GEMM n={n}, pair={pair}, sampler={mode}", flush=True)
                        trials.append(run_trial(args.executable.resolve(), bdf, args.result_dir,
                                                pair, n, mode, samples, cpu_counter, cpu_max))
        finally:
            monitor.terminate()
            collector.join(timeout=8)
            if collector.is_alive():
                monitor.kill()
                collector.join()
    write_results(trials, args.result_dir)


if __name__ == "__main__":
    main()
