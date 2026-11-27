"""Verify dataset licenses and mirror allowed primary dataset + split_manifest.csv to HF Hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

DATASET_LICENSES = {
    "hemanthsai7/solar-panel-dust-detection": {
        "license": "CC0-1.0 (Public Domain)",
        "redistribution_allowed": True,
        "local_dir": "solar-panel-dust-detection",
    },
    "pythonafroz/solar-panel-images": {
        "license": "Unknown / Unspecified on Kaggle",
        "redistribution_allowed": False,
        "local_dir": "solar-panel-images",
    },
}


def check_licenses() -> None:
    """Print dataset redistribution eligibility report."""
    print("=== Kaggle Dataset License Audit ===")
    for slug, info in DATASET_LICENSES.items():
        status = (
            "ALLOWED (mirror to HF)"
            if info["redistribution_allowed"]
            else "RESTRICTED (use kagglehub fallback)"
        )
        print(f"- {slug}: {info['license']} -> {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, default=Path("models/split_manifest.csv"))
    parser.add_argument("--repo-id", type=str, default="")
    parser.add_argument(
        "--dry-run", action="store_true", help="Audit licenses and paths without uploading."
    )
    args = parser.parse_args()

    check_licenses()

    hf_user = os.environ.get("HF_USER", "").strip()
    repo_id = (
        args.repo_id.strip()
        or os.environ.get("SOLARWASH_HF_DATA_REPO_ID", "").strip()
        or (f"{hf_user}/solarwash-data" if hf_user else "")
    )
    token = os.environ.get("HF_TOKEN_kaggle") or os.environ.get("HF_TOKEN")

    primary_dir = args.data_dir / "solar-panel-dust-detection"
    if not primary_dir.exists():
        print(f"\n[Info] Primary dataset directory not found at {primary_dir}.")
        print(
            "Download hemanthsai7/solar-panel-dust-detection into "
            "data/solar-panel-dust-detection/ first."
        )
        return

    if args.dry_run:
        target_repo = repo_id or "<HF_USER>/solarwash-data"
        print(
            f"\n[Dry Run] Would upload {primary_dir} and {args.manifest} "
            f"to dataset repo '{target_repo}'."
        )
        return

    if not repo_id or not token:
        raise SystemExit(
            "Set HF_USER (or --repo-id) and HF_TOKEN_kaggle (or HF_TOKEN) before uploading."
        )

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(primary_dir),
        path_in_repo="solar-panel-dust-detection",
        repo_id=repo_id,
        repo_type="dataset",
    )
    if args.manifest.exists():
        api.upload_file(
            path_or_fileobj=str(args.manifest),
            path_in_repo="split_manifest.csv",
            repo_id=repo_id,
            repo_type="dataset",
        )
    print(f"\n[Done] Uploaded primary dataset mirror to https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
