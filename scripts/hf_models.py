"""
Upload and download VeriFact AI model artifacts (and optional datasets/caches)
to/from a Hugging Face Hub repository.

Usage:
  Upload models only:
    python scripts/hf_models.py upload --repo <username/repo-name> --private

  Upload models + offline datasets/retriever caches:
    python scripts/hf_models.py upload --repo <username/repo-name> --private --include-data

  Upload and restart a Space:
    python scripts/hf_models.py upload --repo <username/repo-name> --space <username/space-name>

  Download models (used automatically in Docker startup when HF_MODEL_REPO is set):
    python scripts/hf_models.py download
"""

import argparse
import os
from pathlib import Path
import shutil
import sys
from typing import List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_FILES: List[Tuple[str, Path]] = [
    ("models/fake_news_model.joblib", BASE_DIR / "models" / "fake_news_model.joblib"),
    ("models/fake_news_model_bn.joblib", BASE_DIR / "models" / "fake_news_model_bn.joblib"),
    ("models/image_forensics_model.joblib", BASE_DIR / "models" / "image_forensics_model.joblib"),
    ("models/image_cnn.onnx", BASE_DIR / "models" / "image_cnn.onnx"),
]

DATA_FILES: List[Tuple[str, Path]] = [
    ("data/True.csv", BASE_DIR / "data" / "True.csv"),
    ("data/Authentic-48K.csv", BASE_DIR / "data" / "Authentic-48K.csv"),
    ("data/en_retriever_cache.joblib", BASE_DIR / "data" / "en_retriever_cache.joblib"),
    ("data/bn_retriever_cache.joblib", BASE_DIR / "data" / "bn_retriever_cache.joblib"),
]


def _get_hf_hub():
    try:
        from huggingface_hub import HfApi, hf_hub_download
        return HfApi, hf_hub_download
    except ImportError:
        print(
            "❌ huggingface_hub is not installed. Run: pip install huggingface_hub",
            file=sys.stderr,
        )
        sys.exit(1)


def _resolve_token(cli_token: str = "") -> str:
    return (cli_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or "").strip() or None


def cmd_upload(args: argparse.Namespace) -> int:
    HfApi, _ = _get_hf_hub()
    token = _resolve_token(args.token)
    api = HfApi(token=token)

    print(f"📦 Ensuring Hugging Face model repo '{args.repo}' exists (private={args.private})...")
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)

    targets = list(MODEL_FILES)
    if args.include_data:
        targets.extend(DATA_FILES)

    uploaded = 0
    for remote_path, local_path in targets:
        if not local_path.exists():
            print(f"⚠️ Skipping missing file: {local_path}")
            continue
        size_mb = local_path.stat().st_size / (1024 * 1024)
        print(f"⬆️ Uploading {remote_path} ({size_mb:.2f} MB) -> {args.repo} ...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=args.repo,
            repo_type="model",
        )
        uploaded += 1

    print(f"✅ Uploaded {uploaded} file(s) to https://huggingface.co/{args.repo}")

    if args.space:
        print(f"🔄 Restarting Space '{args.space}'...")
        api.restart_space(repo_id=args.space)
        print("✅ Space restart triggered.")

    return 0


def cmd_download(args: argparse.Namespace) -> int:
    repo = (args.repo or os.getenv("HF_MODEL_REPO") or "").strip()
    if not repo:
        print("ℹ️ HF_MODEL_REPO is not set; skipping remote model download.")
        return 0

    _, hf_hub_download = _get_hf_hub()
    token = _resolve_token(args.token)

    include_data = args.include_data or (os.getenv("HF_DOWNLOAD_DATASETS", "false").lower() == "true")
    targets = list(MODEL_FILES)
    if include_data:
        targets.extend(DATA_FILES)

    for remote_path, local_path in targets:
        if local_path.exists() and not args.force:
            print(f"✓ Already present: {local_path.relative_to(BASE_DIR)}")
            continue

        local_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"⬇️ Downloading {remote_path} from '{repo}'...")
        try:
            downloaded_path = hf_hub_download(
                repo_id=repo,
                filename=remote_path,
                repo_type="model",
                token=token,
            )
            shutil.copy2(downloaded_path, local_path)
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(f"✅ Saved {local_path.relative_to(BASE_DIR)} ({size_mb:.2f} MB)")
        except Exception as exc:
            print(f"⚠️ Could not download {remote_path}: {exc}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage VeriFact AI models/datasets on Hugging Face Hub.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    up = subparsers.add_parser("upload", help="Upload local models (and optional datasets) to HF Hub.")
    up.add_argument("--repo", required=True, help="HF Model repo ID, e.g. dweenmd/verifact-models")
    up.add_argument("--private", action="store_true", help="Create the HF model repo as private.")
    up.add_argument("--include-data", action="store_true", help="Also upload CSVs and retriever caches.")
    up.add_argument("--space", default="", help="Optional HF Space ID to restart after upload.")
    up.add_argument("--token", default="", help="Optional HF token (defaults to HF_TOKEN env var).")
    up.set_defaults(func=cmd_upload)

    down = subparsers.add_parser("download", help="Download models (and optional datasets) from HF Hub.")
    down.add_argument("--repo", default="", help="HF Model repo ID (defaults to HF_MODEL_REPO env var).")
    down.add_argument("--include-data", action="store_true", help="Also download CSVs and retriever caches.")
    down.add_argument("--force", action="store_true", help="Overwrite existing local files.")
    down.add_argument("--token", default="", help="Optional HF token (defaults to HF_TOKEN env var).")
    down.set_defaults(func=cmd_download)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
