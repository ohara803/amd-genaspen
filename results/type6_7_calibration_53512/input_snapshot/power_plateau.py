"""Analyze the single native HIP power CSV; create no files."""
import csv
import math
import statistics as st


def median_filter(a):
    return [st.median(a[max(0, i - 2):min(len(a), i + 3)]) for i in range(len(a))]


def two_levels(a):
    low, high = min(a), max(a)
    for _ in range(100):
        left = [x for x in a if abs(x - low) <= abs(x - high)]
        right = [x for x in a if abs(x - low) > abs(x - high)]
        if not left or not right:
            break
        x, y = st.mean(left), st.mean(right)
        if abs(x - low) + abs(y - high) < 1e-9:
            break
        low, high = x, y
    return min(low, high), max(low, high)


def longest(mask):
    """Longest True run >=8, joining internal False gaps of up to 2."""
    mask = list(mask)
    i = 0
    while i < len(mask):
        if mask[i]:
            i += 1
            continue
        j = i
        while j < len(mask) and not mask[j]:
            j += 1
        if i and j < len(mask) and j-i <= 2:
            mask[i:j] = [True] * (j-i)
        i = j
    runs = []
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < len(mask) and mask[j]:
            j += 1
        if j-i >= 8:
            runs.append((i, j))
        i = j
    return max(runs, key=lambda s: s[1]-s[0], default=None)


def analyze(path):
    """Return plateau statistics, incl. source CSV 1-based data-row range."""
    rows = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        expected = {'time_ms', 'power_W', 'gpu_temp_C'}
        if not reader.fieldnames or not expected.issubset(reader.fieldnames):
            raise ValueError(f'Native HIP CSV columns missing in {path}: {reader.fieldnames}')
        for row_number, row in enumerate(reader, 1):
            try:
                t, watts = float(row['time_ms']), float(row['power_W'])
            except (ValueError, TypeError):
                continue
            if math.isfinite(t) and math.isfinite(watts) and watts > 0:
                rows.append((row_number, t, watts))
    if len(rows) < 8:
        return dict(quality='CHECK_TOO_FEW_SAMPLES', samples=len(rows))

    values = [r[2] for r in rows]
    smoothed = median_filter(values)
    low, high = two_levels(smoothed)
    if high-low >= max(5., .08*max(abs(high), 1.)):
        segment = longest([v >= (low+high)/2 for v in smoothed])
        if segment is None:
            return dict(quality='CHECK_NO_STABLE_SEGMENT', samples=len(rows))
        method = 'two_level_longest_stable'
        quality = 'CHECK_ACTIVE_ONLY'  # HIP samples have no idle baseline
    else:
        segment = (0, len(values))
        method = 'whole_trace_stable'
        quality = 'CHECK_NO_IDLE_LEVEL'

    start, end = segment
    plateau = st.median(smoothed[start:end])
    mad = st.median(abs(v-plateau) for v in smoothed[start:end])
    tolerance = max(abs(plateau)*.03, 6*mad, 1.)
    trimmed = longest([start <= i < end and abs(v-plateau) <= tolerance
                       for i, v in enumerate(smoothed)])
    if trimmed is not None:
        start, end = trimmed
    while start < end and abs(values[start]-plateau) > tolerance:
        start += 1
    while start < end and abs(values[end-1]-plateau) > tolerance:
        end -= 1
    if end-start < 8:
        return dict(quality='CHECK_NO_STABLE_SEGMENT', samples=len(rows))

    selected = values[start:end]
    mean = st.mean(selected)
    std = st.stdev(selected)
    cv = 100*std/mean
    if cv > 10:
        quality = 'CHECK_HIGH_VARIABILITY'
    return dict(mean_W=mean, std_W=std, cv_pct=cv,
                quality=quality, method=method,
                samples=len(rows), selected_samples=len(selected),
                row_first=rows[start][0], row_last=rows[end-1][0],
                time_first_ms=rows[start][1], time_last_ms=rows[end-1][1],
                median_W=plateau, mad_W=mad, tolerance_W=tolerance)
