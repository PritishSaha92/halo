"""Build a reproducible offline wheelhouse for the Linux CPython 3.12.3 fresh-question client."""

import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from collections import deque
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags, parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

LOCK = Path(__file__).with_name("judge-client-cp312.lock")
ROOTS = (
    "transformers==5.26.0",
    "Jinja2==3.1.6",
    "filelock>=3.12",
    "math-verify[antlr4_13_2]==0.9.0",
    "bm25s==0.3.8",
    "pyarrow==23.0.1",
    "scikit-learn==1.7.2",
    "scipy==1.16.3",
)
TARGET = {
    "implementation_name": "cpython",
    "implementation_version": "3.12.3",
    "os_name": "posix",
    "platform_machine": "x86_64",
    "platform_python_implementation": "CPython",
    "platform_system": "Linux",
    "python_full_version": "3.12.3",
    "python_version": "3.12",
    "sys_platform": "linux",
}
PLATFORMS = [f"manylinux_2_{minor}_x86_64" for minor in range(28, 4, -1)]
PLATFORMS += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64"]
TAGS = set(cpython_tags((3, 12), ["cp312"], PLATFORMS)) | set(compatible_tags((3, 12), "cp312", PLATFORMS))


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(filename, expected, cache):
    name, version, _, tags = parse_wheel_filename(filename)
    if not tags & TAGS or Path(filename).name != filename:
        raise ValueError(f"Incompatible wheel in lock: {filename}")
    path = cache / filename
    if path.exists() and sha256(path) == expected:
        return path
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=40) as response:
        (wheel,) = [item for item in json.load(response)["urls"] if item["filename"] == filename]
    if wheel["digests"]["sha256"] != expected or not wheel["url"].startswith("https://files.pythonhosted.org/"):
        raise ValueError(f"PyPI disagrees with lock: {filename}")
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as partial:
        tmp = Path(partial.name)
    try:
        with urllib.request.urlopen(wheel["url"], timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if tmp.stat().st_size != wheel["size"] or sha256(tmp) != expected:
            raise ValueError(f"Downloaded bytes disagree with lock: {filename}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def metadata(path):
    name, version, _, tags = parse_wheel_filename(path.name)
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        if any(n.lower().endswith((".pyd", ".dll", ".exe", ".cmd", ".bat", ".ps1")) for n in names):
            raise ValueError(f"Windows binary or script in Linux client: {path.name}")
        (meta,) = [n for n in names if n.endswith(".dist-info/METADATA")]
        (description,) = [n for n in names if n.endswith(".dist-info/WHEEL")]
        record = BytesParser().parsebytes(wheel.read(meta))
        wheel_tags = BytesParser().parsebytes(wheel.read(description)).get_all("Tag")
        declared = {tag for value in wheel_tags for tag in parse_tag(value)}
        if (
            not declared & tags & TAGS
            or canonicalize_name(record["Name"]) != name
            or Version(record["Version"]) != version
        ):
            raise ValueError(f"Wheel metadata differs from compatible filename: {path.name}")
        if TARGET["python_full_version"] not in SpecifierSet(record.get("Requires-Python", "")):
            raise ValueError(f"Wheel excludes Python 3.12.3: {path.name}")
    return name, (version, record)


def verify_closure(packages):
    queue = deque(Requirement(req) for req in ROOTS)
    seen = set()
    while queue:
        req = queue.popleft()
        name = canonicalize_name(req.name)
        if name not in packages or packages[name][0] not in req.specifier or req.url:
            raise ValueError(f"Unsatisfied Linux requirement: {req}")
        version, record = packages[name]
        for extra in {"", *req.extras}:
            if (name, extra) in seen:
                continue
            seen.add((name, extra))
            if extra and canonicalize_name(extra) not in {
                canonicalize_name(e) for e in record.get_all("Provides-Extra", [])
            }:
                raise ValueError(f"{name} {version} does not provide {extra}")
            for dep in map(Requirement, record.get_all("Requires-Dist", [])):
                if not dep.marker or dep.marker.evaluate({**TARGET, "extra": extra}):
                    queue.append(dep)
    if {name for name, _ in seen} != set(packages):
        raise ValueError("Lock includes a package outside the active Linux dependency closure")


def build(output, cache):
    cache.mkdir(parents=True, exist_ok=True)
    packages, paths, requirements = {}, [], []
    entries = LOCK.read_text(encoding="ascii").splitlines()
    for line in entries:
        expected, filename = line.split("  ")
        if not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError(f"Invalid digest: {filename}")
        path = fetch(filename, expected, cache)
        name, info = metadata(path)
        if name in packages:
            raise ValueError(f"Multiple wheels for {name}")
        packages[name] = info
        paths.append(path)
        requirements.append(f"{name}=={info[0]} --hash=sha256:{expected}")
    verify_closure(packages)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as partial:
        tmp = Path(partial.name)
    try:
        with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as archive:
            for path in sorted(paths):
                item = tarfile.TarInfo(f"wheelhouse/{path.name}")
                item.size = path.stat().st_size
                with path.open("rb") as f:
                    archive.addfile(item, f)
            files = {"requirements.txt": sorted(requirements), LOCK.name: entries}
            for name, lines in files.items():
                content = ("\n".join(lines) + "\n").encode("ascii")
                item = tarfile.TarInfo(name)
                item.size = len(content)
                archive.addfile(item, io.BytesIO(content))
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    return {"wheels": len(paths), "bytes": output.stat().st_size, "sha256": sha256(output)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path, help="Destination for the uncompressed deterministic tar")
    p.add_argument("--cache", required=True, type=Path, help="Reusable scratch directory for verified wheels")
    args = p.parse_args()
    sys.stdout.write(json.dumps(build(args.output, args.cache), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
