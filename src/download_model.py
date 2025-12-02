import shutil
import tempfile
from pathlib import Path
from speechbrain.inference.text import GraphemeToPhoneme

# The HuggingFace/SpeechBrain model ID to download
MODEL_SOURCE = "speechbrain/soundchoice-g2p"

# The final destination folder where the model will be persisted.
# In Docker, this path corresponds to /src/pretrained_models/soundchoice-g2p
MODEL_DIR = Path("pretrained_models/soundchoice-g2p")


def download_model():
    """
    Downloads the model to a temporary location and then copies it to the final
    directory as concrete files (resolving symlinks).

    This two-step process is crucial for Docker multi-stage builds because
    standard downloads often use symlinks pointing to a cache (~/.cache),
    which would break when copying only the 'pretrained_models' folder
    to the Runtime stage.
    """
    print(f"[download_model] Downloading {MODEL_SOURCE}...")

    # 1. Download to a temporary directory first
    # This keeps the download isolated and allows us to control the final copy structure
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_model_dir = Path(tmp_dir) / "model"
        try:
            # Trigger the download. savedir specifies where the model files (and symlinks) land.
            GraphemeToPhoneme.from_hparams(
                source=MODEL_SOURCE,
                savedir=str(tmp_model_dir)
            )
        except Exception as e:
            print(f"[error] Download failed: {e}")
            raise

        # 2. Prepare the final destination
        if MODEL_DIR.exists():
            print(f"[download_model] Removing existing model at {MODEL_DIR}")
            shutil.rmtree(MODEL_DIR)

        # 3. Copy from Temp -> Final with symlinks=False
        # This effectively "bakes" the model. It follows any symlinks in the temp dir
        # and copies the *actual content* to the destination.
        # Result: A standalone folder with no external dependencies on ~/.cache.
        shutil.copytree(tmp_model_dir, MODEL_DIR, symlinks=False)

    print(f"[download_model] Done. Model saved to {MODEL_DIR}")


if __name__ == "__main__":
    download_model()
