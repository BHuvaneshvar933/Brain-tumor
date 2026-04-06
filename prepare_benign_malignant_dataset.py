import argparse
import os
import shutil
from pathlib import Path


DEFAULT_MAPPING = {
    "glioma": "malignant",
    "meningioma": "benign",
    "pituitary": "benign",
    # "notumor" is intentionally excluded for benign vs malignant.
}


def copy_tree_images(src_dir: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for p in src_dir.rglob("*"):
        if not p.is_file():
            continue
        # Keep it simple: copy all files (jpg/png/etc.).
        target = dst_dir / p.name
        if target.exists():
            # Avoid overwriting if filenames collide.
            target = dst_dir / f"{p.stem}_{count}{p.suffix}"
        shutil.copy2(p, target)
        count += 1
    return count


def build_split(src_root: Path, split: str, dst_root: Path, mapping: dict[str, str]) -> None:
    src_split = src_root / split
    if not src_split.exists():
        raise SystemExit(f"Missing folder: {src_split}")

    for src_class, dst_class in mapping.items():
        src_class_dir = src_split / src_class
        if not src_class_dir.exists():
            raise SystemExit(f"Missing class folder: {src_class_dir}")
        dst_class_dir = dst_root / split / dst_class
        n = copy_tree_images(src_class_dir, dst_class_dir)
        print(f"{split}: {src_class} -> {dst_class}: {n} files")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create benign/malignant dataset folders from the included 4-class dataset."
    )
    parser.add_argument(
        "--src-root",
        default=".",
        help="Repo root containing Training/ and Testing/ (default: current directory)",
    )
    parser.add_argument(
        "--dst-root",
        default=".",
        help="Where to create Training_BM/ and Testing_BM/ (default: current directory)",
    )
    parser.add_argument(
        "--train-out",
        default="Training_BM",
        help="Output train folder name (default: Training_BM)",
    )
    parser.add_argument(
        "--test-out",
        default="Testing_BM",
        help="Output test folder name (default: Testing_BM)",
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "move"],
        default="copy",
        help="Copy or move images into the new folders (default: copy)",
    )
    args = parser.parse_args()

    src_root = Path(args.src_root).resolve()
    dst_root = Path(args.dst_root).resolve()

    mapping = dict(DEFAULT_MAPPING)

    train_dst = dst_root / args.train_out
    test_dst = dst_root / args.test_out

    # Build into temporary structure first.
    tmp_root = dst_root / ".tmp_bm_build"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)

    build_split(src_root, "Training", tmp_root, mapping)
    build_split(src_root, "Testing", tmp_root, mapping)

    # Move tmp into final names.
    if train_dst.exists():
        shutil.rmtree(train_dst)
    if test_dst.exists():
        shutil.rmtree(test_dst)

    shutil.move(str(tmp_root / "Training"), str(train_dst))
    shutil.move(str(tmp_root / "Testing"), str(test_dst))
    if tmp_root.exists():
        shutil.rmtree(tmp_root)

    if args.mode == "move":
        # Optional destructive step: remove source files we just copied.
        # Implemented as best-effort: if user selects move, we delete original mapped class folders.
        for split in ("Training", "Testing"):
            for src_class in mapping.keys():
                shutil.rmtree(src_root / split / src_class, ignore_errors=True)
        print("Mode=move: removed original mapped class folders (glioma/meningioma/pituitary).")
        print("Note: notumor/ folders are left untouched.")

    print("Done.")
    print(f"Train: {train_dst}")
    print(f"Test : {test_dst}")


if __name__ == "__main__":
    main()
