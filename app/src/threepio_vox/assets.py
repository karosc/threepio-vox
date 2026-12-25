"""Pinned downloads. Only the setup command or an explicit HA first run uses the network."""

import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

HASHES = json.loads(
    Path(__file__).with_name("checksums.json").read_text(encoding="utf8")
)
REDIM = "c5bbe0b76e37df698c403f8844e41304ceab6307"
FULL = "voxtream3/model.safetensors"
MIMI = "mimi/tokenizer-e351c8d8-checkpoint125.safetensors"
REF = "reference.wav"


def url(name):
    if name.startswith("voxtream3/"):
        return (
            "https://huggingface.co/herimor/voxtream3/resolve/"
            "85b52c66842b2b6547455be1c258a25d306b09b4/" + Path(name).name
        )
    if name == MIMI:
        return (
            "https://huggingface.co/kyutai/moshiko-pytorch-bf16/resolve/"
            "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289/" + Path(name).name
        )
    if name == REF:
        return (
            "https://huggingface.co/Xerror/XTTS-v2_C3PO/resolve/"
            "7eaae949ec00eb138ae9ba62e7e337acfe172072/voice_C3PO/c3po_noisy.wav"
        )
    if name == "redim.zip":
        return "https://codeload.github.com/PalabraAI/redimnet2/zip/" + REDIM
    if name == "redimnet-speaker.pt":
        return (
            "https://github.com/PalabraAI/redimnet2/releases/download/v1.0.0/"
            "b3-vb2%2Bvox2%2Bcnc2_v0-lm.pt"
        )
    raise ValueError(name)


def verify(path, name):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[name]:
            raise ValueError(
                f"Checksum mismatch for {name}. Move the damaged file aside before retrying."
            )


def names(training=False, published=False):
    for name in HASHES:
        if (name == REF and not published) or (name == FULL and not training):
            continue
        yield name


def fetch(home, *, training=False, published=False, source=None, offline=False):
    """Unknown files are never overwritten. Staging takes place on the destination volume."""
    for name in names(training, published):
        path = home / name
        if path.exists():
            verify(path, name)
            continue
        if offline and source is None:
            raise FileNotFoundError(f"Missing {name}. Run threepio setup first.")
        print(f"Preparing {name}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            with NamedTemporaryFile(
                dir=path.parent, suffix=".part", delete=False
            ) as dest:
                temp = Path(dest.name)
            try:
                with (
                    (source / name).open("rb")
                    if source
                    else urllib.request.urlopen(url(name), timeout=90) as src,
                    temp.open("wb") as dest,
                ):
                    shutil.copyfileobj(src, dest, 1024 * 1024)
                verify(temp, name)
                if path.exists():
                    verify(path, name)
                else:
                    temp.replace(path)
                break
            except OSError:
                if source or attempt == 2:
                    raise
                time.sleep(2**attempt)
            finally:
                temp.unlink(missing_ok=True)
