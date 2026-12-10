"""Prepare the Beam Balancing fixture from a release and recipient-supplied vendor files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
UNIVTAC = "0dafa10262e22f486f160a55d6f11aeab12d8e7b"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, checksum):
    if sha(path) != checksum:
        raise ValueError(f"Unexpected bytes in {path}")


def checksums(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            digest, name = line.split(maxsplit=1)
            entries[name] = digest
    return entries


def fetch_robot_assets(vendor, upstream, cache):
    # This revision stores some LFS pointers as plain Git files. Resolve them
    # against the same upstream commit before USD opens the robot references.
    data = vendor / "third_party/TacEx/source/tacex_assets/tacex_assets/data"
    pointers = {}
    for folder in (data / "Robots/Franka", data / "Sensors/GelSight_Mini"):
        for path in folder.rglob("*"):
            if path.is_file() and path.stat().st_size < 180:
                match = re.fullmatch(
                    rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n?",
                    path.read_bytes(),
                )
                if match:
                    digest = match[1].decode("ascii")
                    pointers.setdefault((digest, int(match[2])), []).append(path)
    cache.mkdir(parents=True, exist_ok=True)

    def materialize(item):
        (digest, size), paths = item
        saved = cache / digest
        if not saved.is_file():
            rel = paths[0].relative_to(vendor)
            local = upstream / rel
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                dest = Path(tmp) / "object"
                if local.is_file() and local.stat().st_size == size and sha(local) == digest:
                    shutil.copyfile(local, dest)
                else:
                    url = f"https://media.githubusercontent.com/media/univtac/UniVTAC/{UNIVTAC}/{quote(rel.as_posix())}"
                    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                                    "--connect-timeout", "15", "--max-time", "240", "--output", str(dest), url],
                                   check=True)
                verify(dest, digest)
                dest.replace(saved)
        verify(saved, digest)
        for path in paths:
            # An ordinary copy also works when the cache is on another filesystem.
            shutil.copyfile(saved, path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(materialize, sorted(pointers.items())):
            pass


def prepare(args, root):
    bundle = args.archive.resolve(strict=True)
    verify(bundle, checksums(HERE / "container/downloads.sha256")["physguide-beam-fixture.tar.gz"])
    with tarfile.open(bundle) as archive:
        for member in archive:
            dest = root / member.name
            if not member.isfile() or not dest.resolve().is_relative_to(root):
                raise ValueError(f"Unexpected archive entry: {member.name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
            dest.chmod(member.mode & 0o755)
    for name, digest in checksums(root / "SHA256SUMS").items():
        verify(root / name, digest)

    vendor = root / "UniVTAC"
    subprocess.run(["git", "clone", "--quiet", "--no-checkout",
                    str(args.univtac.resolve(strict=True)), str(vendor)], check=True)
    subprocess.run(["git", "checkout", "--quiet", "--detach", UNIVTAC], cwd=vendor, check=True)
    for name, digest in checksums(HERE / "scenes/univtac.sha256").items():
        verify(vendor / name, digest)
    fetch_robot_assets(vendor, args.univtac.resolve(), args.out.resolve().parent / "univtac-lfs")
    changed = json.loads((root / "vendor-diffs/files.json").read_bytes())
    for item in changed:
        verify(vendor / item["path"], item["upstream_sha256"])
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(root / "vendor-diffs/univtac.patch")],
                   cwd=vendor, check=True, stdout=subprocess.DEVNULL)
    for item in changed:
        verify(vendor / item["path"], item["fixture_sha256"])

    libs = args.native_bin.resolve(strict=True)
    for name, digest in checksums(libs.parent / "SHA256SUMS").items():
        if name.startswith("native-bin/"):
            verify(libs.parent / name, digest)
    verify(libs / "libuipc_backend_cuda.so",
           json.loads((HERE / "cuda/source-lock.json").read_bytes())["original_backend_sha256"])
    libuipc = vendor / "third_party/TacEx/source/tacex_uipc/libuipc"
    # These container-absolute links select the mounted GPU-specific libraries.
    for subdir in ("build/Release/bin", "python/src", "python/src/uipc/modules/Release/bin"):
        dest = libuipc / subdir
        dest.mkdir(parents=True, exist_ok=True)
        for library in libs.glob("*.so"):
            link = dest / library.name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(Path("/phase-native/bin") / library.name)

    fixture = root / "fixtures/com"
    cuda = args.cuda.resolve(strict=True)
    verify(cuda / "targets/x86_64-linux/lib/libcudart.so.12.8.57",
           "218eec4c8385a32e258a0235be4d449986844f2d0de3430052f0924e6fe60f71")
    materials = args.materials.resolve(strict=True)
    for name, digest in checksums(HERE / "container/materials.sha256").items():
        verify(materials / name, digest)
    for name, target in {"asset-root": "../../UniVTAC", "univtac": "../../UniVTAC",
                         "scene-assets": "../../UniVTAC/assets", "third-party": "../../UniVTAC/third_party",
                         "native-bin": libs, "cuda-12.8": cuda, "materials": materials}.items():
        (fixture / name).symlink_to(target, target_is_directory=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name, help_text in {
        "archive": "physguide-beam-fixture.tar.gz from GitHub Releases",
        "univtac": "local clone containing the pinned upstream commit",
        "native-bin": "native-bin directory from the native-libraries release",
        "cuda": "extracted NVIDIA CUDA 12.8 toolkit",
        "materials": "verified NVIDIA MDL directory",
        "out": "new output directory",
    }.items():
        cli.add_argument("--" + name, required=True, type=Path, help=help_text)
    args = cli.parse_args()
    out = args.out.resolve()
    if out.exists():
        cli.error(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".physguide-") as tmp:
        root = Path(tmp) / "beam"
        root.mkdir()
        prepare(args, root)
        root.rename(out)
    print(out / "fixtures/com")


if __name__ == "__main__":
    main()
