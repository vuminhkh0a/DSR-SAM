"""Create fixed train/val/test splits for the six newly added datasets.

Outputs (JSON only -- no image or mask is copied, moved or renamed):

    /mnt/nvme0/home/utbt/KhoaVM/splits/TN3K.json
    /mnt/nvme0/home/utbt/KhoaVM/splits/DDTI.json
    /mnt/nvme0/home/utbt/KhoaVM/splits/TNUI.json
    /mnt/nvme0/home/utbt/KhoaVM/splits/BUSI.json
    /mnt/nvme0/home/utbt/KhoaVM/splits/BrEaST.json
    /mnt/nvme0/home/utbt/KhoaVM/splits/BUS_UCLM.json

Splitting policy (all 70/15/15, default seed 42)
------------------------------------------------
TN3K     : image-level stratified by benign/malignant label over all 3,493
           records (manifest trainval + test); official trainval/test split
           is not used by the loader.
TNUI     : image-level stratified by benign/malignant label over all 1,381
           records; official train/val/test split is not used by the loader.
BUSI     : image-level stratified over lesion images; normal images stay on
           disk but are excluded from the manifest by default.
BrEaST   : case-level (whole `group` = CaseID stays in one split), stratified
           by label; normal cases remain excluded by default.
BUS_UCLM : patient-level (whole `group` = patient prefix stays in one split),
           stratified by label; normal images remain excluded by default.
DDTI     : random segmentation-only split, unstratified (labels are invalid
           per dataset README); no class balancing is implied.

The generated split is stored fixed in the manifest, so changing the training
seed later does not change split membership. `record_order` is stored in the
manifest to make re-running this tool with the same seed reproduce exactly the
same split membership.
"""

import argparse
import json
import os
import random
from collections import Counter, defaultdict

KHOAVM = "/mnt/nvme0/home/utbt/KhoaVM"
OUT_DIR = os.path.join(KHOAVM, "splits")

NEW_DATASETS = (
    "TN3K",
    "DDTI",
    "TNUI",
    "BUSI",
    "BrEaST",
    "BUS_UCLM",
)
SPLIT_NAMES = ("train", "val", "test")

POLICIES = {
    "TN3K": "stratified_image_level_70_15_15_code_fixed",
    "DDTI": "random_segmentation_only_70_15_15_unstratified_code_fixed",
    "TNUI": "stratified_image_level_70_15_15_code_fixed",
    "BUSI": "stratified_image_level_70_15_15_exclude_normal_default_code_fixed",
    "BrEaST": "stratified_case_level_70_15_15_exclude_normal_default_code_fixed",
    "BUS_UCLM": "patient_level_stratified_70_15_15_exclude_normal_default_code_fixed",
}

FIXED_SPLIT_NOTE = (
    " Fixed split generated in code with seed {seed} (70/15/15) and stored "
    "in this manifest; the training loader reads this manifest without "
    "re-splitting, so changing the runtime/training seed does not change "
    "split membership."
)


def _largest_remainder_counts(total, fractions):
    raw = [total * f for f in fractions]
    counts = [int(x) for x in raw]
    remainder = total - sum(counts)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[:remainder]:
        counts[i] += 1
    return counts


def _split_records_random(records, fractions, seed):
    rng = random.Random(seed)
    items = list(records)
    rng.shuffle(items)
    out = {s: [] for s in SPLIT_NAMES}
    counts = _largest_remainder_counts(len(items), fractions)
    start = 0
    for split, n in zip(SPLIT_NAMES, counts):
        out[split].extend(items[start:start + n])
        start += n
    return out


def _split_records_stratified(records, fractions, seed):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for rec in records:
        by_label[rec.get("label")].append(rec)
    out = {s: [] for s in SPLIT_NAMES}
    for label in sorted(by_label, key=lambda x: (x is None, str(x))):
        items = by_label[label]
        rng.shuffle(items)
        counts = _largest_remainder_counts(len(items), fractions)
        start = 0
        for split, n in zip(SPLIT_NAMES, counts):
            out[split].extend(items[start:start + n])
            start += n
    return out


def _split_records_grouped(records, fractions, seed):
    """Split whole groups (cases/patients) 70/15/15 without group leakage."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for rec in records:
        gid = rec.get("group")
        if gid is None:
            gid = rec.get("image")
        groups[gid].append(rec)

    labels = sorted(
        {r.get("label") for r in records},
        key=lambda x: (x is None, str(x)),
    )
    targets = {
        lab: _largest_remainder_counts(
            sum(1 for r in records if r.get("label") == lab), fractions
        )
        for lab in labels
    }
    group_counts = {
        gid: Counter(r.get("label") for r in recs)
        for gid, recs in groups.items()
    }
    gids = list(groups)
    rng.shuffle(gids)
    # Place larger groups first so per-class image targets stay balanced.
    gids.sort(key=lambda gid: -sum(group_counts[gid].values()))

    assignment = {}
    current = {s: Counter() for s in range(3)}
    for gid in gids:
        counts = group_counts[gid]
        best_split, best_delta = None, None
        for split in range(3):
            delta = 0
            for lab in labels:
                cnt = counts.get(lab, 0)
                cur = current[split][lab]
                tgt = targets[lab][split]
                delta += (cur + cnt - tgt) ** 2 - (cur - tgt) ** 2
            if best_delta is None or delta < best_delta:
                best_delta, best_split = delta, split
        assignment[gid] = best_split
        for lab, cnt in counts.items():
            current[best_split][lab] += cnt

    out = {s: [] for s in SPLIT_NAMES}
    for gid, recs in groups.items():
        out[SPLIT_NAMES[assignment[gid]]].extend(recs)
    return out


def _split_records(name, records, fractions, seed):
    if name == "DDTI":
        return _split_records_random(records, fractions, seed)
    if name in ("BrEaST", "BUS_UCLM"):
        return _split_records_grouped(records, fractions, seed)
    return _split_records_stratified(records, fractions, seed)


def _ordered_records(manifest, records):
    """Keep record order stable across re-runs of this tool."""
    by_image = {rec["image"]: rec for rec in records}
    order = manifest.get("record_order")
    if not order:
        return records, [rec["image"] for rec in records]
    ordered, seen = [], set()
    for image in order:
        if image in by_image:
            ordered.append(by_image[image])
            seen.add(image)
    for image in sorted(set(by_image) - seen):
        ordered.append(by_image[image])
    return ordered, [rec["image"] for rec in ordered]


def _split_stats(records_by_split):
    stats = {}
    for split in SPLIT_NAMES:
        recs = records_by_split[split]
        entry = {
            "images": len(recs),
            "labels": dict(Counter(str(r.get("label")) for r in recs)),
        }
        if any("group" in r for r in recs):
            entry["groups"] = len({r.get("group") for r in recs})
        stats[split] = entry
    return stats


def make_one(name, seed, fractions):
    path = os.path.join(OUT_DIR, f"{name}.json")
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    records = []
    for split_rows in manifest["split"].values():
        records.extend(split_rows)
    records, record_order = _ordered_records(manifest, records)
    records_by_split = _split_records(name, records, fractions, seed)

    payload = dict(manifest)
    payload["split_policy"] = POLICIES[name]
    payload["split_ratio"] = list(fractions)
    payload["split_order"] = list(SPLIT_NAMES)
    payload["seed"] = seed
    payload["split_source"] = "tools/make_new_splits.py"
    payload["record_order"] = record_order
    payload["split"] = {s: records_by_split[s] for s in SPLIT_NAMES}
    payload["stats"] = _split_stats(records_by_split)

    note = manifest.get("notes", "")
    if name == "TN3K":
        note = (
            "All 3493 trainval+test images re-split deterministically 70/15/15 "
            "stratified by label (benign/malignant), seed {seed}; official "
            "trainval/test split is no longer used by the loader."
        )
    elif name == "TNUI":
        note = (
            "All 1381 images re-split deterministically 70/15/15 stratified by "
            "label (benign/malignant), seed {seed}; official TNUI-2021 "
            "train/val/test split is no longer used by the loader."
        )
    payload["notes"] = note.format(seed=seed) + FIXED_SPLIT_NOTE.format(seed=seed)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {path}")
    for split in SPLIT_NAMES:
        st = payload["stats"][split]
        print(
            f"  {split:5s}: {st['images']:4d} images, labels={st['labels']}"
            + (f", groups={st['groups']}" if "groups" in st else "")
        )
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fractions",
        type=float,
        nargs=3,
        default=[0.7, 0.15, 0.15],
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=",".join(NEW_DATASETS),
        help="comma-separated subset of: " + ",".join(NEW_DATASETS),
    )
    args = parser.parse_args()
    fractions = list(args.fractions)
    assert abs(sum(fractions) - 1.0) < 1e-9, "fractions must sum to 1"
    selected = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in selected if d not in NEW_DATASETS]
    if unknown:
        raise SystemExit(f"Unknown dataset(s): {unknown}; choose from {NEW_DATASETS}")
    for name in selected:
        make_one(name, args.seed, fractions)


if __name__ == "__main__":
    main()
