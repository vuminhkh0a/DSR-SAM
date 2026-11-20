#!/usr/bin/env python3
"""Flatten BUSI_WHU train/valid/test into a single ``img/`` + ``gt/`` layout.

Before:
    BUSI_WHU/train/img/ori/*.bmp
    BUSI_WHU/train/gt/ori/*_anno.bmp
    BUSI_WHU/valid/img/*.bmp
    BUSI_WHU/valid/gt/*_anno.bmp
    BUSI_WHU/test/img/*.bmp
    BUSI_WHU/test/gt/*_anno.bmp

After:
    BUSI_WHU/img/*.bmp
    BUSI_WHU/gt/*_anno.bmp

The old ``BUSI_WHU.json`` manifest is backed up to
``splits/BUSI_WHU_original.json`` before any files are moved.  The
``BUSI_WHU`` entries in ``box_coords/box_coords.json`` are rewritten to the
new image/mask paths (with a separate backup).

After this script, regenerate the leakage-safe split with:

    python tools/make_breast_splits.py --only BUSI_WHU
"""
import argparse
import json
import os
import shutil

KHOAVM = "/mnt/nvme0/home/utbt/KhoaVM"
Y_DG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUSI_WHU_ROOT = os.path.join(KHOAVM, "BUSI_WHU")
SPLITS_DIR = os.path.join(KHOAVM, "splits")
MANIFEST = os.path.join(SPLITS_DIR, "BUSI_WHU.json")
MANIFEST_BACKUP = os.path.join(SPLITS_DIR, "BUSI_WHU_original.json")
BOX_COORDS = os.path.join(Y_DG, "box_coords", "box_coords.json")
BOX_COORDS_BACKUP = BOX_COORDS + ".pre_busiwhu_flatten.bak"


def _move(src, dst, dry_run):
    if os.path.abspath(src) == os.path.abspath(dst):
        return False
    if not os.path.exists(src):
        if os.path.exists(dst):
            return False
        raise FileNotFoundError(f"missing source file: {src}")
    if os.path.exists(dst):
        raise FileExistsError(f"destination already exists: {dst}")
    if not dry_run:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
    return True


def _prune_empty_dirs(root):
    if not os.path.isdir(root):
        return
    for current, _, _ in os.walk(root, topdown=False):
        try:
            os.rmdir(current)
        except OSError:
            pass


def _update_box_coords(dry_run):
    if not os.path.isfile(BOX_COORDS):
        print(f"box coords not found, skipping: {BOX_COORDS}")
        return 0
    with open(BOX_COORDS, "r", encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("BUSI_WHU")
    if not entries:
        print("no BUSI_WHU section in box coords, skipping")
        return 0
    if not dry_run and not os.path.exists(BOX_COORDS_BACKUP):
        shutil.copy2(BOX_COORDS, BOX_COORDS_BACKUP)
    updated = 0
    for entry in entries:
        image = os.path.join(BUSI_WHU_ROOT, "img",
                             os.path.basename(entry["image"]))
        mask = os.path.join(BUSI_WHU_ROOT, "gt",
                            os.path.basename(entry["mask"]))
        if entry.get("image") != image or entry.get("mask") != mask:
            entry["image"] = image
            entry["mask"] = mask
            updated += 1
    if not dry_run and updated:
        with open(BOX_COORDS, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    return updated


def flatten(dry_run=False):
    with open(MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    pairs = []
    for split in ("train", "val", "test"):
        for record in manifest["split"][split]:
            pairs.append((record["image"], record["mask"]))

    if not dry_run and not os.path.exists(MANIFEST_BACKUP):
        shutil.copy2(MANIFEST, MANIFEST_BACKUP)
        print(f"backed up manifest -> {MANIFEST_BACKUP}")

    img_dir = os.path.join(BUSI_WHU_ROOT, "img")
    gt_dir = os.path.join(BUSI_WHU_ROOT, "gt")
    moved = 0
    for image_rel, mask_rel in pairs:
        image_src = os.path.join(KHOAVM, image_rel)
        mask_src = os.path.join(KHOAVM, mask_rel)
        image_dst = os.path.join(img_dir, os.path.basename(image_rel))
        mask_dst = os.path.join(gt_dir, os.path.basename(mask_rel))
        moved += int(_move(image_src, image_dst, dry_run))
        moved += int(_move(mask_src, mask_dst, dry_run))

    if not dry_run:
        for old in ("train", "valid", "test"):
            _prune_empty_dirs(os.path.join(BUSI_WHU_ROOT, old))

    updated_boxes = _update_box_coords(dry_run)

    print(f"manifest pairs: {len(pairs)} images + {len(pairs)} masks")
    print(f"files moved: {moved}")
    print(f"box_coord entries updated: {updated_boxes}")
    if dry_run:
        print("dry run only; no files changed")
    else:
        print(f"flat image dir: {img_dir}")
        print(f"flat mask dir : {gt_dir}")
        print("next: python tools/make_breast_splits.py --only BUSI_WHU")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    flatten(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
