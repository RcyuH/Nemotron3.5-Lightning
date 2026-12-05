"""Upload ready-to-train JSONL shards to a Hugging Face dataset repo."""

from pathlib import Path

from huggingface_hub import HfApi


REPO_ID = "huyyeuai/nemotron-midtraining-v01"
DATA_DIR = Path(__file__).resolve().parents[2] / "Data/final_data/full-v0.1"


def main() -> int:
    api = HfApi()
    api.create_repo(REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=REPO_ID,
        repo_type="dataset",
        folder_path=DATA_DIR,
        allow_patterns=["**/*.jsonl"],
        ignore_patterns=["**/.DS_Store"],
        commit_message="Upload Nemotron mid-training final data shards",
    )
    print(f"Uploaded {DATA_DIR} to https://huggingface.co/datasets/{REPO_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
