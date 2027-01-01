"""
Download the face models and check them against their pinned SHA-256.

    python scripts/fetch_models.py [target_dir]

Source: the opencv/opencv_zoo GitHub repository at a fixed commit (Git LFS media).
A file that already matches is left alone; one that does not match is never kept.
"""
import os
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from app.core.face_models import MODEL_FILES, sha256_of  # noqa: E402

ZOO_COMMIT = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
BASE_URL = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{ZOO_COMMIT}/"


def fetch(target_dir: str) -> None:
    os.makedirs(target_dir, exist_ok=True)
    for spec in MODEL_FILES.values():
        dest = os.path.join(target_dir, spec["name"])
        if os.path.isfile(dest) and sha256_of(dest) == spec["sha256"]:
            print(f"ok      {spec['name']}")
            continue
        url = BASE_URL + spec["repo_path"]
        print(f"fetch   {spec['name']} ({spec['size']} bytes) from {url}")
        fd, tmp = tempfile.mkstemp(dir=target_dir, suffix=".part")
        os.close(fd)
        try:
            urllib.request.urlretrieve(url, tmp)
            got = sha256_of(tmp)
            if got != spec["sha256"]:
                raise SystemExit(f"checksum mismatch for {spec['name']}: {got}")
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        print(f"ok      {spec['name']}")


if __name__ == "__main__":
    fetch(sys.argv[1] if len(sys.argv) > 1 else "models")
