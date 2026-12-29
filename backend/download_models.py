"""One-time download of the optional AI models into ./models (needs internet, about 0.4 GB)."""
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "models"
for folder, repo in dict(sam2="facebook/sam2.1-hiera-small", depth="depth-anything/Depth-Anything-V2-Small-hf",
                         dinov2="facebook/dinov2-small").items():
    print("Downloading", repo)
    snapshot_download(repo, local_dir=ROOT / folder, allow_patterns=["*.json", "*.safetensors"])
print("Done. Restart Partition Forge.")
