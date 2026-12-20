"""Download CUAD v1 from The Atticus Project's GitHub repo and unzip it into data/.

CUAD is licensed CC BY 4.0 (The Atticus Project). We download it instead of committing it.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    DATA.mkdir(exist_ok=True)
    if (DATA / "CUADv1.json").exists():
        print("data/CUADv1.json already exists; nothing to do.")
        return
    print(f"Downloading {URL} (about 18 MB)...")
    with urllib.request.urlopen(URL) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(DATA)
    print("Done. Files in data/:", sorted(p.name for p in DATA.iterdir()))


if __name__ == "__main__":
    sys.exit(main())