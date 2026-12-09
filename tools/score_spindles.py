# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "mne>=1.9,<2", "yasa>=0.6.5"]
# ///
"""Score spindle detections against the DREAMS experts, event by event.

Reads the excerpts written by tools/dreams_spindles_demo.py. A detection matches a reference spindle when
their intersection over union (IoU) reaches --iou (default 0.2); each spindle matches at most once, best
IoU first. Precision, recall and F1 are pooled over the excerpts each reference covers:

  E1            expert 1, excerpts 1-8
  E2            expert 2, excerpts 1-6 (durations fixed at 1 s, which caps IoU with longer spindles)
  union         E1 and E2 merged where they overlap, excerpts 1-6
  intersection  the time both experts marked, excerpts 1-6

Detections to score (any number; the authors' automatic detections are scored when none is given):
  --markers NAME   span markers in the .vmrk files, such as "Spindle auto" or a detector's own name
  --csv DIR        DIR/excerptN.csv with start and duration (or end) columns in seconds; YASA's
                   Start/End/Duration columns work as written
  --yasa           run yasa.spindles_detect on the central channel with its default thresholds
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--recordings", type=Path, default=root / "recordings" / "dreams-spindles")
parser.add_argument("--markers", action="append", default=[], metavar="NAME")
parser.add_argument("--csv", action="append", default=[], type=Path, metavar="DIR")
parser.add_argument("--yasa", action="store_true")
parser.add_argument("--iou", type=float, default=0.2, help="minimum IoU for a match; 0 means any overlap")
parser.add_argument("--stages", help="score only spindles centred in these stages, e.g. N2,N3 "
                                     "(R&K S3 and S4 count as N3)")
parser.add_argument("--per-excerpt", action="store_true", help="also print F1 for every excerpt")
args = parser.parse_args()
excerpts = range(1, 9)
if not (args.recordings / "excerpt1.vmrk").exists():
    parser.error(f"No excerpt1.vmrk in {args.recordings}: run tools/dreams_spindles_demo.py first.")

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


def match(reference, detected):
    """True positives and the onset error (detected minus reference, seconds) of each match."""
    if not len(reference) or not len(detected):
        return 0, []
    start = np.maximum(reference[:, None, 0], detected[None, :, 0])
    end = np.minimum(reference[:, None, 1], detected[None, :, 1])
    overlap = np.clip(end - start, 0, None)
    span = np.maximum(reference[:, None, 1], detected[None, :, 1]) - np.minimum(reference[:, None, 0],
                                                                              detected[None, :, 0])
    iou = overlap / span
    candidates = np.argwhere((overlap > 0) & (iou >= args.iou))
    candidates = candidates[np.argsort(-iou[tuple(candidates.T)], kind="stable")]
    used_ref, used_det, errors = set(), set(), []
    for r, d in candidates:
        if r not in used_ref and d not in used_det:
            used_ref.add(r), used_det.add(d)
            errors.append(detected[d, 0] - reference[r, 0])
    return len(errors), errors


def stage_filter(spans, stages):
    """Spans whose midpoint falls in a wanted stage."""
    if wanted is None or not len(spans):
        return spans
    keep = []
    for start, end in spans:
        mid = (start + end) / 2
        names = [name for name, (s, e) in stages if s <= mid < e]
        keep.append(bool(names) and names[-1] in wanted)
    return spans[np.array(keep)]


def yasa_spindles(i, rate, channel):
    import mne
    import yasa
    raw = mne.io.read_raw_brainvision(args.recordings / f"excerpt{i}.vhdr", verbose="error")
    data = raw.get_data(picks=[channel])[0] * 1e6
    # The broadband range must stay below Nyquist (excerpt 3 is sampled at 50 Hz).
    found = yasa.spindles_detect(data, sf=rate, freq_broad=(1, min(30, rate / 2 - 1)), verbose="error")
    if found is None:
        return np.empty((0, 2))
    table = found.summary()
    return table[["Start", "End"]].to_numpy()


def csv_spindles(folder, i):
    path = folder / f"excerpt{i}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing")
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    spans = []
    for row in rows:
        row = {key.strip().lower(): value for key, value in row.items()}
        start = float(row["start"])
        end = float(row["end"]) if row.get("end") else start + float(row["duration"])
        spans.append([start, end])
    return np.array(spans).reshape(-1, 2)


# Collect every excerpt's references and detections.
detectors = [("Expert 2", None)] + [(name, ("markers", name)) for name in args.markers]
detectors += [(f"CSV {folder.name}", ("csv", folder)) for folder in args.csv]
if args.yasa:
    import yasa
    detectors.append((f"YASA {yasa.__version__}", ("yasa", None)))
if len(detectors) == 1:
    detectors.append(("Spindle auto", ("markers", "Spindle auto")))
references = ["E1", "E2", "union", "intersection"]
# totals[detector][reference] = [true positives, detections, references, onset errors]
totals = {name: {ref: [0, 0, 0, []] for ref in references} for name, _ in detectors}
per_excerpt = {name: {} for name, _ in detectors}
summary = []
for i in excerpts:
    markers, rate, channel = read_excerpt(i)
    stages = [(stage_alias.get(name.split()[-1], "?"), span) for name, spans in markers.items()
              if name.startswith("Sleep stage ") for span in spans]
    e1 = markers.get("Spindle E1", np.empty((0, 2)))
    e2 = markers.get("Spindle E2")
    sets = {"E1": e1}
    if e2 is not None:
        sets.update(E2=e2, union=union(e1, e2), intersection=intersection(e1, e2))
    sets = {name: stage_filter(spans, stages) for name, spans in sets.items()}
    summary.append(f"excerpt{i}: {channel} {rate:g} Hz, " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))
    for name, source in detectors:
        if source is None:
            if e2 is None:
                continue
            detected = sets["E2"]
            scored = {"E1": sets["E1"]}  # expert 2 against expert 1 is the agreement baseline
        else:
            kind, value = source
            if kind == "markers":
                detected = markers.get(value, np.empty((0, 2)))
            elif kind == "csv":
                detected = csv_spindles(value, i)
            else:
                detected = yasa_spindles(i, rate, channel)
            detected = stage_filter(detected, stages)
            scored = sets
        for ref, spans in scored.items():
            hits, errors = match(spans, detected)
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


print(f"Matching: IoU >= {args.iou:g}" + (f", spindles centred in {args.stages}" if args.stages else ", all stages"))
print("\n".join(summary))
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
