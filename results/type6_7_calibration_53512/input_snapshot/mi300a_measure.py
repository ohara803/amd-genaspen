#!/usr/bin/env python3
"""Run HIP kernels, analyze their native power CSV, and cool between runs."""
import csv
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from power_plateau import analyze

BIN, OUT = sys.argv[1:3]
KERNEL = Path(BIN).name
OUT = Path(OUT).resolve()
GPU_INDEX = int(os.getenv('GPU_INDEX', '0'))
HOT_LIMIT = float(os.getenv('HOT_LIMIT_C', '85'))
COOL_TOL = float(os.getenv('COOL_TOL_C', '3'))
COOL_TIMEOUT = float(os.getenv('COOL_MAX_SEC', '900'))
BASELINE_WAIT = float(os.getenv('BASELINE_SETTLE_SEC', '15'))


def hotspot():
    result = subprocess.run(['amd-smi', 'metric', '-g', str(GPU_INDEX), '-t'],
                            capture_output=True, text=True, check=True)
    match = re.search(r'^\s*HOTSPOT:\s*(\d+(?:\.\d+)?)', result.stdout, re.M)
    if not match:
        raise RuntimeError('Cannot read HOTSPOT from amd-smi: ' + result.stdout)
    return float(match.group(1))


def cooling(seconds, baseline):
    if seconds is None:
        return
    time.sleep(max(1., seconds))
    deadline = time.monotonic() + COOL_TIMEOUT
    good = 0
    while True:
        t = hotspot()
        good = good + 1 if t <= baseline + COOL_TOL and t < HOT_LIMIT else 0
        if good >= 2:
            print(f'[COOL] HOTSPOT={t:.1f} C baseline={baseline:.1f} C', flush=True)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Cooling timeout: HOTSPOT={t:.1f} C')
        time.sleep(1)


def kernel_seconds(output):
    """Read the HIP-reported cumulative kernel duration (not host wall time)."""
    records = list(csv.reader(output.splitlines()))
    for i, row in enumerate(records[:-1]):
        if len(row) >= 4 and row[:4] == ['kernel', 'problem size', 'iterations', 'total kernel time [s]']:
            return float(records[i+1][3])
    raise RuntimeError('HIP kernel duration not found in stdout')


def run(phase, n, iterations):
    pattern = f'power_{KERNEL}_*_N{n}_iter{iterations}.csv'
    before = {p.name: p.stat().st_mtime_ns for p in OUT.glob(pattern)}
    print(f'\n[RUN] {KERNEL} {phase} n={n} iterations={iterations}', flush=True)
    t = hotspot()
    if t >= HOT_LIMIT:
        raise RuntimeError(f'HOTSPOT {t:.1f} C >= {HOT_LIMIT:.1f} C before run')
    proc = subprocess.Popen([BIN, str(n), str(iterations)], cwd=OUT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        while proc.poll() is None:
            t = hotspot()
            if t >= HOT_LIMIT:
                raise RuntimeError(f'HOTSPOT {t:.1f} C >= {HOT_LIMIT:.1f} C; terminating kernel')
            if proc.poll() is None:
                time.sleep(1)
    except BaseException:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    output, _ = proc.communicate()
    print(output, end='' if output.endswith('\n') else '\n', flush=True)
    if proc.returncode:
        raise RuntimeError(f'HIP kernel failed: exit={proc.returncode}')

    changed = [p for p in OUT.glob(pattern)
               if p.stat().st_mtime_ns > before.get(p.name, -1)]
    if len(changed) != 1:
        raise RuntimeError(f'Expected exactly 1 new HIP CSV, found {len(changed)} for {pattern}')
    path = changed[0]
    stats = analyze(path)
    if 'mean_W' in stats:
        print(f"[POWER] mean={stats['mean_W']:.3f} W std={stats['std_W']:.3f} W "
              f"CV={stats['cv_pct']:.2f}% selected={stats['selected_samples']}/{stats['samples']} "
              f"quality={stats['quality']}", flush=True)
        print(f"[PLATEAU] CSV_data_rows={stats['row_first']}-{stats['row_last']} "
              f"time_ms={stats['time_first_ms']:.3f}-{stats['time_last_ms']:.3f} "
              f"median={stats['median_W']:.3f} W MAD={stats['mad_W']:.3f} W "
              f"tolerance={stats['tolerance_W']:.3f} W method={stats['method']}", flush=True)
    else:
        print(f"[POWER] quality={stats['quality']} valid_samples={stats['samples']}; no mean", flush=True)
    print(f'[RAW] {path}', flush=True)
    return kernel_seconds(output)


def main():
    plan = []
    for line in sys.stdin:
        line = line.split('#', 1)[0].strip()
        if line:
            phase, n, it = line.split()
            if phase not in {'train', 'target'} or int(n) < 1 or int(it) < 1:
                raise ValueError(f'Bad plan: {line}')
            plan.append((phase, int(n), int(it)))
    if not plan:
        raise ValueError('Empty plan')
    OUT.mkdir(parents=True, exist_ok=True)
    time.sleep(BASELINE_WAIT)
    baseline = hotspot()
    if baseline >= HOT_LIMIT:
        raise RuntimeError(f'HOTSPOT {baseline:.1f} C >= {HOT_LIMIT:.1f} C at baseline')
    print(f'[BASELINE] HOTSPOT={baseline:.1f} C next-run threshold={baseline+COOL_TOL:.1f} C', flush=True)
    prev = None
    for phase, n, iterations in plan:
        cooling(prev, baseline)
        prev = run(phase, n, iterations)
    print(f'\n[DONE] {len(plan)} measurements', flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('Received SIGTERM')))
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        sys.exit(f'[ABORT] {exc}')
