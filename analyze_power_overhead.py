#!/usr/bin/env python3
import csv
import math
import statistics

PHASE_SECONDS = 5.0
TRIM_LOW_MS = 1000.0
TRIM_HIGH_MS = 4000.0
T95_DF5 = 2.571

samples = {}
with open("overhead_power.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        offset = float(row["offset_ms"])
        if TRIM_LOW_MS <= offset <= TRIM_HIGH_MS:
            samples.setdefault((row["scenario"], int(row["phase"])), []).append(float(row["power_W"]))

phase_means = {key: statistics.fmean(values) for key, values in samples.items()}

calls = {}
with open("overhead_calls.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        calls[(row["scenario"], int(row["phase"]))] = row

def summarize(values):
    mean = statistics.fmean(values)
    sd = statistics.stdev(values)
    ci = T95_DF5 * sd / math.sqrt(len(values))
    return mean, sd, ci

print("Socket-power overhead, paired interpolation between adjacent controls")
print("Middle 3 s of each 5 s phase; six repeats; values are W")
print()
print("scenario,condition,repeats,delta_W,sd_W,ci95_half_W,extra_cpu_duty_percent,call_cpu_us,call_wall_us")
for scenario in ("idle", "load"):
    for condition, remainder in (("power_50ms", 1), ("power_temp_50ms", 3)):
        deltas = []
        duty = []
        cpu_us = []
        wall_us = []
        for phase in range(remainder, 25, 4):
            treatment = phase_means[(scenario, phase)]
            baseline = (phase_means[(scenario, phase - 1)] + phase_means[(scenario, phase + 1)]) / 2.0
            deltas.append(treatment - baseline)
            row = calls[(scenario, phase)]
            count = int(row["calls"])
            cpu_ns = int(row["cpu_ns"])
            wall_ns = int(row["wall_ns"])
            duty.append(100.0 * cpu_ns / (PHASE_SECONDS * 1e9))
            cpu_us.append(cpu_ns / count / 1e3)
            wall_us.append(wall_ns / count / 1e3)
        mean, sd, ci = summarize(deltas)
        print(f"{scenario},{condition},{len(deltas)},{mean:.6f},{sd:.6f},{ci:.6f},"
              f"{statistics.fmean(duty):.6f},{statistics.fmean(cpu_us):.3f},{statistics.fmean(wall_us):.3f}")

print()
print("Per-phase means and launch counts")
print("scenario,phase,condition,mean_power_W,samples,gpu_launches")
for scenario in ("idle", "load"):
    for phase in range(25):
        row = calls[(scenario, phase)]
        vals = samples[(scenario, phase)]
        print(f"{scenario},{phase},{row['condition']},{phase_means[(scenario, phase)]:.6f},"
              f"{len(vals)},{row['gpu_launches']}")

print()
print("Load-scenario GPU launch-rate effect, paired interpolation")
print("condition,repeats,delta_percent,sd_percent,ci95_half_percent")
for condition, remainder in (("power_50ms", 1), ("power_temp_50ms", 3)):
    deltas = []
    for phase in range(remainder, 25, 4):
        treatment = int(calls[("load", phase)]["gpu_launches"])
        baseline = (int(calls[("load", phase - 1)]["gpu_launches"]) +
                    int(calls[("load", phase + 1)]["gpu_launches"])) / 2.0
        deltas.append(100.0 * (treatment - baseline) / baseline)
    mean, sd, ci = summarize(deltas)
    print(f"{condition},{len(deltas)},{mean:.9f},{sd:.9f},{ci:.9f}")
