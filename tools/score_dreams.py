# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "mne>=1.9,<2", "yasa>=0.6.5"]
# ///
"""Score detections against the DREAMS experts, event by event: spindles, or K-complexes (--database
kcomplexes, for checking slow-wave detection).

Reads the excerpts written by tools/dreams_demo.py. With --match iou (the default) a detection matches a
reference event when their intersection over union (IoU) reaches --iou (default 0.2), best IoU first. With
--match peak it matches when its peak falls inside the reference span (widened by --tolerance seconds on
each side), nearest the span's middle first; this suits slow waves, which run from zero crossing to zero
crossing and so are longer than the K-complexes the experts marked. The peak is a CSV's NegPeak or Peak
column (YASA's sw_detect writes NegPeak), or else the middle of the detection. Each event matches at most
once. Precision, recall and F1 are pooled over the excerpts each reference covers:

  E1            expert 1, every excerpt (8 spindle, 10 K-complex)
  E2            expert 2, spindle excerpts 1-6 (durations fixed at 1 s, which caps IoU with longer
                spindles) or K-complex excerpts 1-5
  union         E1 and E2 merged where they overlap, where both scored
  intersection  the time both experts marked, where both scored

Detections to score (any number; the authors' automatic detections are scored when none is given):
  --markers NAME   span markers in the .vmrk files, such as "Spindle auto" or a detector's own name
  --csv DIR        DIR/excerptN.csv with start and duration (or end) columns in seconds; YASA's
                   Start/End/Duration (and NegPeak) columns work as written
  --yasa           run YASA on the central channel with its default thresholds: spindles_detect, or
                   sw_detect for K-complexes (no hypnogram; use --stages to restrict)

Expert 1 scored spindles only in the first 1,000 s of each 30-minute excerpt (the last mark starts before
996 s), so spindle scoring keeps only events, reference or detected, centred before --until (default 1000 s
for spindles; 0 scores whole excerpts, as for K-complexes, where expert 1 covers the full excerpt).
Otherwise every spindle after 1,000 s would count as a false positive against expert 1.

K-complexes are not slow waves: against them, recall (in N2) is the meaningful number, since every N3 slow
wave a detector finds counts as a false positive.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--database", choices=["spindles", "kcomplexes"], default="spindles")
parser.add_argument("--recordings", type=Path, help="converted excerpts (default recordings/dreams-DATABASE)")
parser.add_argument("--markers", action="append", default=[], metavar="NAME")
parser.add_argument("--csv", action="append", default=[], type=Path, metavar="DIR")
parser.add_argument("--yasa", action="store_true")
parser.add_argument("--match", choices=["iou", "peak"], default="iou")
parser.add_argument("--iou", type=float, default=0.2, help="minimum IoU for a match; 0 means any overlap")
parser.add_argument("--tolerance", type=float, default=0.0, help="--match peak: seconds added to each side")
parser.add_argument("--stages", help="score only spindles centred in these stages, e.g. N2,N3 "
                                     "(R&K S3 and S4 count as N3)")
parser.add_argument("--until", type=float, help="score only events centred before this time, in seconds "
                                                 "(default 1000 for spindles, 0 for K-complexes: no limit)")
parser.add_argument("--per-excerpt", action="store_true", help="also print F1 for every excerpt")
args = parser.parse_args()
kind, count = {"spindles": ("Spindle", 8), "kcomplexes": ("K-complex", 10)}[args.database]
excerpts = range(1, count + 1)
if args.until is None:
    args.until = 1000.0 if args.database == "spindles" else 0.0
args.recordings = args.recordings or root / "recordings" / f"dreams-{args.database}"
if not (args.recordings / "excerpt1.vmrk").exists():
    parser.error(f"No excerpt1.vmrk in {args.recordings}: run tools/dreams_demo.py first.")

stage_alias = {"S1": "N1", "S2": "N2", "S3": "N3", "S4": "N3", "W": "W", "R": "R"}
wanted = None
if args.stages:
    wanted = {stage_alias.get(s.strip().upper(), s.strip().upper()) for s in args.stages.split(",")}
    if not wanted <= {"W", "R", "N1", "N2", "N3"}:
        parser.error(f"--stages takes W, R, N1, N2, N3 (or S1-S4), not {args.stages}")


def read_excerpt(i):
    """Markers by description as [start, end] in seconds, the sampling rate and the central channel."""
    header = (args.recordings / f"excerpt{i}.vhdr").read_text(encoding="utf-8")
    rate = 1e6 / float(re.search(r"^SamplingInterval=([\d.]+)", header, re.M).group(1))
    channel = re.search(r"^Ch1=([^,]+),", header, re.M).group(1)
    markers = {}
    for line in (args.recordings / f"excerpt{i}.vmrk").read_text(encoding="utf-8").splitlines():
        match = re.match(r"Mk\d+=([^,]*),([^,]*),(\d+),(\d+)", line)
        if match:
            start = (int(match.group(3)) - 1) / rate  # positions are 1-based
            markers.setdefault(match.group(2).replace(r"\1", ","), []).append(
                [start, start + int(match.group(4)) / rate])
    return {name: np.array(spans) for name, spans in markers.items()}, rate, channel


def union(a, b):
    spans = sorted(map(list, np.concatenate([a, b])))
    merged = [spans[0]]
    for start, end in spans[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return np.array(merged)


def intersection(a, b):
    both = [[max(s, t), min(e, f)] for s, e in a for t, f in b if min(e, f) > max(s, t)]
    return np.array(both).reshape(-1, 2)


def match(reference, detected, peaks=None):
    """True positives and the onset error (detected minus reference, seconds) of each match."""
    if not len(reference) or not len(detected):
        return 0, []
    if args.match == "peak":
        peaks = detected.mean(axis=1) if peaks is None else peaks
        inside = ((peaks[None, :] >= reference[:, None, 0] - args.tolerance) &
                  (peaks[None, :] <= reference[:, None, 1] + args.tolerance))
        distance = np.abs(peaks[None, :] - reference.mean(axis=1)[:, None])
        candidates = np.argwhere(inside)
        candidates = candidates[np.argsort(distance[tuple(candidates.T)], kind="stable")]
        return pair(candidates, reference, detected)
    start = np.maximum(reference[:, None, 0], detected[None, :, 0])
    end = np.minimum(reference[:, None, 1], detected[None, :, 1])
    overlap = np.clip(end - start, 0, None)
    span = np.maximum(reference[:, None, 1], detected[None, :, 1]) - np.minimum(reference[:, None, 0],
                                                                              detected[None, :, 0])
    iou = overlap / span
    candidates = np.argwhere((overlap > 0) & (iou >= args.iou))
    candidates = candidates[np.argsort(-iou[tuple(candidates.T)], kind="stable")]
    return pair(candidates, reference, detected)


def pair(candidates, reference, detected):
    """One-to-one matches from candidate (reference, detection) pairs in order of preference."""
    used_ref, used_det, errors = set(), set(), []
    for r, d in candidates:
        if r not in used_ref and d not in used_det:
            used_ref.add(r), used_det.add(d)
            errors.append(detected[d, 0] - reference[r, 0])
    return len(errors), errors


def stage_at(stages, t):
    names = [name for name, (s, e) in stages if s <= t < e]
    return names[-1] if names else None


def stage_filter(spans, stages, peaks=None):
    """Spans whose peak (or midpoint) falls in a wanted stage, and their peaks."""
    if wanted is None or not len(spans):
        return spans, peaks
    times = spans.mean(axis=1) if peaks is None else peaks
    keep = np.array([stage_at(stages, t) in wanted for t in times])
    return spans[keep], None if peaks is None else peaks[keep]


def scored_span(spans, peaks=None):
    """Spans (and their peaks) centred before --until, the part of each excerpt expert 1 scored."""
    if not args.until or not len(spans):
        return spans, peaks
    keep = spans.mean(axis=1) < args.until
    return spans[keep], None if peaks is None else peaks[keep]


def yasa_events(i, rate, channel):
    import mne
    import yasa
    raw = mne.io.read_raw_brainvision(args.recordings / f"excerpt{i}.vhdr", verbose="error")
    data = raw.get_data(picks=[channel])[0] * 1e6
    if args.database == "kcomplexes":
        found = yasa.sw_detect(data, sf=rate, verbose="error")
        if found is None:
            return np.empty((0, 2)), np.empty(0)
        table = found.summary()
        return table[["Start", "End"]].to_numpy(), table["NegPeak"].to_numpy()
    # The broadband range must stay below Nyquist (spindle excerpt 3 is sampled at 50 Hz).
    found = yasa.spindles_detect(data, sf=rate, freq_broad=(1, min(30, rate / 2 - 1)), verbose="error")
    if found is None:
        return np.empty((0, 2)), None
    table = found.summary()
    return table[["Start", "End"]].to_numpy(), table["Peak"].to_numpy()


def csv_events(folder, i):
    path = folder / f"excerpt{i}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing")
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    spans, peaks = [], []
    for row in rows:
        row = {key.strip().lower(): value for key, value in row.items()}
        start = float(row["start"])
        end = float(row["end"]) if row.get("end") else start + float(row["duration"])
        spans.append([start, end])
        peak = row.get("negpeak") or row.get("peak")
        peaks.append(float(peak) if peak else (start + end) / 2)
    return np.array(spans).reshape(-1, 2), np.array(peaks)


# Collect every excerpt's references and detections.
detectors = [("Expert 2", None)] + [(name, ("markers", name)) for name in args.markers]
detectors += [(f"CSV {folder.name}", ("csv", folder)) for folder in args.csv]
if args.yasa:
    import yasa
    detectors.append((f"YASA {yasa.__version__}", ("yasa", None)))
if len(detectors) == 1:
    detectors.append((f"{kind} auto", ("markers", f"{kind} auto")))
references = ["E1", "E2", "union", "intersection"]
# totals[detector][reference] = [true positives, detections, references, onset errors]
totals = {name: {ref: [0, 0, 0, []] for ref in references} for name, _ in detectors}
per_excerpt = {name: {} for name, _ in detectors}
summary = []
stage_counts = {}
for i in excerpts:
    markers, rate, channel = read_excerpt(i)
    stages = [(stage_alias.get(name.split()[-1], "?"), span) for name, spans in markers.items()
              if name.startswith("Sleep stage ") for span in spans]
    e1 = markers.get(f"{kind} E1", np.empty((0, 2)))
    e2 = markers.get(f"{kind} E2")
    sets = {"E1": e1}
    if e2 is not None:
        sets.update(E2=e2, union=union(e1, e2), intersection=intersection(e1, e2))
    sets = {name: scored_span(stage_filter(spans, stages)[0])[0] for name, spans in sets.items()}
    for start, end in e1:
        stage = stage_at(stages, (start + end) / 2) or "?"
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
    summary.append(f"excerpt{i}: {channel} {rate:g} Hz, " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))
    for name, source in detectors:
        peaks = None
        if source is None:
            if e2 is None:
                continue
            detected = sets["E2"]
            scored = {"E1": sets["E1"]}  # expert 2 against expert 1 is the agreement baseline
        else:
            how, value = source
            if how == "markers":
                detected = markers.get(value, np.empty((0, 2)))
            elif how == "csv":
                detected, peaks = csv_events(value, i)
            else:
                detected, peaks = yasa_events(i, rate, channel)
            detected, peaks = scored_span(*stage_filter(detected, stages, peaks))
            scored = sets
        for ref, spans in scored.items():
            hits, errors = match(spans, detected, peaks)
            total = totals[name][ref]
            total[0] += hits
            total[1] += len(detected)
            total[2] += len(spans)
            total[3] += errors
            if ref == "E1":
                per_excerpt[name][i] = 2 * hits / (len(spans) + len(detected)) if len(spans) + len(detected) else 1.0


def scores(tp, detected, reference):
    precision = tp / detected if detected else float("nan")
    recall = tp / reference if reference else float("nan")
    f1 = 2 * tp / (detected + reference) if detected + reference else float("nan")
    return precision, recall, f1


rule = (f"IoU >= {args.iou:g}" if args.match == "iou" else
        "peak inside the reference" + (f" ± {args.tolerance:g} s" if args.tolerance else ""))
print(f"Matching: {rule}" + (f", events centred in {args.stages}" if args.stages else ", all stages")
      + (f", first {args.until:g} s of each excerpt" if args.until else ", whole excerpts"))
print("\n".join(summary))
print(f"{kind} E1 by stage (all, before --stages): " + ", ".join(f"{k} {v}" for k, v in sorted(stage_counts.items())))
print()
print("Pooled precision / recall / F1 (n detected, n reference)")
width = max(len(name) for name, _ in detectors) + 2
print(" " * width + "".join(f"{f'vs {ref}':<30}" for ref in references))
for name, _ in detectors:
    cells = []
    for ref in references:
        tp, detected, reference, _ = totals[name][ref]
        if not reference and not detected:
            cells.append(f"{'-':<30}")
            continue
        p, r, f = scores(tp, detected, reference)
        cells.append(f"{f'{p:.2f} / {r:.2f} / {f:.2f} ({detected}, {reference})':<30}")
    print(f"{name:<{width}}" + "".join(cells))
print()
print("Median onset error of matches vs E1 (detection minus expert, s)")
for name, _ in detectors:
    errors = totals[name]["E1"][3]
    print(f"  {name:<{width}}{np.median(errors):+.2f}" if errors else f"  {name:<{width}}-")
if args.per_excerpt:
    print()
    print("F1 vs E1 by excerpt")
    print(" " * width + "".join(f"{i:>6}" for i in excerpts))
    for name, _ in detectors:
        print(f"{name:<{width}}" + "".join(f"{per_excerpt[name][i]:>6.2f}" if i in per_excerpt[name] else f"{'-':>6}"
                                           for i in excerpts))
