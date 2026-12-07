"""Stage SWE-bench Verified tasks and their containers on an internet-connected host."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/resolve/main/data/test-00000-of-00001.parquet"
SHA256 = "030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--parquet", type=Path, help="Use a local copy of the Verified test split")
    parser.add_argument("--limit", type=int, default=150,
                        help="Use the first N tasks of the stable cohort order (django-11099 first, then SHA-256 order)")
    parser.add_argument("--jobs", type=int, default=8, help="Concurrent apptainer pulls")
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        parquet = args.parquet
        if parquet is None:
            parquet = Path(tmp) / "test.parquet"
            urllib.request.urlretrieve(URL, parquet)
        if hashlib.sha256(parquet.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Verified dataset revision differs from the experiment revision")
        rows = pq.read_table(parquet, columns=["instance_id", "problem_statement", "image"]).to_pylist()
        # Stable cohort. Include the locally verified Django image.
        def order(row):
            key = row["instance_id"]
            return key != "django__django-11099", hashlib.sha256(key.encode()).digest()
        cohort = sorted(rows, key=order)
        if len(cohort) != 500 or len({row["instance_id"] for row in cohort}) != 500:
            raise ValueError("Expected all 500 distinct SWE-bench Verified tasks")
        if not 1 <= args.limit <= len(cohort):
            raise ValueError("--limit must be between 1 and 500")
        cohort = cohort[:args.limit]
        (root / "images").mkdir(exist_ok=True)
        env = {**os.environ, "APPTAINER_CACHEDIR": str(root / "image-cache")}

        def stage(row):
            key = row["instance_id"]
            existing = Path("/lustre/hybyun0207/pd-pim/images/django-11099.oci")
            if key == "django__django-11099" and (existing / "index.json").is_file():
                row["local_image"] = "oci:" + str(existing)
                return
            image = root / "images" / (key + ".sif")
            if not image.exists():
                scratch = Path(tmp) / (key + ".sif")
                result = subprocess.run(["apptainer", "pull", str(scratch), "docker://" + row["image"]],
                                        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if result.returncode:
                    raise RuntimeError(key + " pull failed:\n" + result.stdout[-2000:])
                scratch.replace(image)
                print("done", key, flush=True)
            row["local_image"] = str(image)

        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(stage, cohort))
        manifest = Path(tmp) / "tasks.json"
        manifest.write_text(json.dumps(cohort, indent=2))
        manifest.replace(root / "tasks.json")


if __name__ == "__main__":
    main()
