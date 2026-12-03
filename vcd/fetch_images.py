import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj
from PIL import Image
from benchmarks import VARIANTS, examples
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    names = {r["image"] for r in examples("chair")}
    for v in VARIANTS:
        names.update(r["image"] for r in examples("pope", v))
    a.dest.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(sorted(names), 1):
        path = a.dest / name
        if path.exists():
            with Image.open(path) as image:
                image.verify()
            continue
        with NamedTemporaryFile(dir=a.dest, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urlopen("https://s3.amazonaws.com/images.cocodataset.org/val2014/" + name, timeout=60) as response:
                with tmp.open("wb") as f:
                    copyfileobj(response, f)
            with Image.open(tmp) as image:
                image.verify()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"{i}/{len(names)} {name}", flush=True)
    print(f"{len(names)} images ready in {a.dest}")
if __name__ == "__main__":
    main()
