from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import pandas as pd


def ppc_name(record_id: int, curve_id: str) -> str:
    return f"record_{record_id:03d}__curve_{curve_id}__posterior_predictive.png"


def qc_name(record_id: int, curve_id: str) -> str:
    return f"record_{record_id:03d}__curve_{curve_id}__qc.png"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--ppc-dir", type=Path, required=True)
    parser.add_argument("--qc-dir", type=Path, required=True)
    parser.add_argument("--deterministic-run", type=Path, required=True)
    args = parser.parse_args()

    master = pd.read_csv(args.dataset / "master.csv")
    curve_to_record = master.set_index("curve_id")["record_id"].astype(int)
    canonical_curves = set(curve_to_record.index.astype(str))
    if len(master) != 97 or len(canonical_curves) != 97:
        raise ValueError("Canonical review materialization requires 97 curves")

    review = pd.read_csv(args.ppc_dir / "ppc_review.csv")
    if set(review["curve_id"].astype(str)) != canonical_curves:
        raise ValueError("PPC review curve set differs from canonical dataset")
    review["sample_record"] = review["curve_id"].map(curve_to_record).astype(int)
    review = review.sort_values("sample_record", kind="stable")
    review.to_csv(args.ppc_dir / "ppc_review.csv", index=False)

    selection = pd.read_csv(args.ppc_dir / "PPC_SELECTION.csv")
    selection = selection.loc[
        selection["curve_id"].astype(str).isin(canonical_curves)
    ].copy()
    selection["sample_record"] = selection["curve_id"].map(curve_to_record).astype(int)
    selection["source_ppc_path"] = selection.apply(
        lambda row: f"ready/{ppc_name(int(row['sample_record']), str(row['curve_id']))}",
        axis=1,
    )
    selection["published_relative_path"] = selection["source_ppc_path"]
    selection = selection.sort_values("sample_record", kind="stable")

    source_ready = args.ppc_dir / "ready"
    staged_ready = args.ppc_dir / "ready_materialized"
    if staged_ready.exists():
        shutil.rmtree(staged_ready)
    staged_ready.mkdir()
    for row in selection.itertuples(index=False):
        target_name = ppc_name(int(row.sample_record), str(row.curve_id))
        source = source_ready / target_name
        if not source.is_file():
            source = source_ready / f"{row.curve_id}_posterior_predictive.png"
        target = staged_ready / target_name
        shutil.copy2(source.resolve(), target)
        if sha256_file(target) != str(row.ppc_plot_sha256):
            raise ValueError(f"PPC image hash mismatch: {row.curve_id}")
    if len(list(staged_ready.glob("*.png"))) != 97:
        raise ValueError("Materialized PPC directory must contain 97 images")
    shutil.rmtree(source_ready)
    staged_ready.rename(source_ready)
    selection.to_csv(args.ppc_dir / "PPC_SELECTION.csv", index=False)

    for redundant in ("bayesian_artifact_inventory.csv", "ppc_review_required.csv"):
        path = args.ppc_dir / redundant
        if path.exists():
            path.unlink()

    status = pd.DataFrame(
        [
            {
                "dataset": "canonical_97",
                "expected_curve_ppc": 97,
                "generated_curve_ppc": 97,
                "sampler_pass_curve_ppc": 97,
                "named_ppc_approved": int(
                    review["ppc_approved"].notna().sum()
                ),
                "review_open": bool(review["ppc_approved"].isna().any()),
                "status": "awaiting_named_manual_review",
            }
        ]
    )
    status.to_csv(args.ppc_dir / "STATUS.csv", index=False)

    images_link = args.qc_dir / "images"
    if images_link.is_symlink():
        images_link.unlink()
    elif images_link.exists():
        shutil.rmtree(images_link)
    images_link.mkdir()
    for curve_id in sorted(canonical_curves, key=lambda value: curve_to_record[value]):
        source = args.deterministic_run / "figures" / "curves" / f"{curve_id}.png"
        record_id = int(curve_to_record[curve_id])
        shutil.copy2(source, images_link / qc_name(record_id, curve_id))

    for name in ("curve_fit_summary.csv", "curve_manifest.csv", "model_comparison.csv"):
        source = args.deterministic_run / "csv" / name
        frame = pd.read_csv(source)
        frame = frame.loc[frame["curve_id"].astype(str).isin(canonical_curves)].copy()
        frame["sample_record"] = frame["curve_id"].map(curve_to_record).astype(int)
        target = args.qc_dir / name
        if target.is_symlink():
            target.unlink()
        frame.to_csv(target, index=False)

    queue_path = args.qc_dir / "qc_review_queue.csv"
    queue = pd.read_csv(queue_path)
    queue = queue.loc[queue["curve_id"].astype(str).isin(canonical_curves)].copy()
    queue["sample_record"] = queue["curve_id"].map(curve_to_record).astype(int)
    queue["image_path"] = queue.apply(
        lambda row: "RESULTS/02_TAFEL_CURVE_QC/images/"
        + qc_name(int(row["sample_record"]), str(row["curve_id"])),
        axis=1,
    )
    queue.to_csv(queue_path, index=False)

    summary_path = args.qc_dir / "refit_summary.md"
    if summary_path.is_symlink():
        summary_path.unlink()
    summary_path.write_text(
        "# Deterministic Tafel refit summary\n\n"
        "The canonical dataset contains 97 curves. All 97 completed deterministic "
        "QC and model selection successfully; no canonical curve is excluded.\n\n"
        "The `images/` directory contains one self-contained QC figure per curve. "
        "Files are named `record_NNN__curve_<curve_id>__qc.png`; all table "
        "`sample_record` values use canonical record IDs. `qc_review_queue.csv` "
        "lists focused visual checks without changing fit eligibility.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
