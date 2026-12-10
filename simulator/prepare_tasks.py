"""Install the remaining PhysVarBench task fixtures beside a prepared base runtime."""
import argparse
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

from prepare_beam import HERE, checksums, verify

SHARED_ROLES = {"asset-root", "univtac", "scene-assets", "third-party", "native-bin", "cuda-12.8", "materials"}


def unpack(bundle, cache):
    with tarfile.open(bundle) as tar:
        profiles = json.load(tar.extractfile("fixtures.json"))
        expected = {digest for files in profiles.values() for digest in files.values()}
        for digest in expected:
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid fixture object ID")
            item = tar.getmember("objects/" + digest)
            if not item.isfile():
                raise ValueError(f"Invalid fixture object {digest}")
            dest = cache / digest
            with tar.extractfile(item) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
            verify(dest, digest)
    return profiles


def install(args):
    beam = args.beam.resolve(strict=True)
    dest = args.out.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    bundle = args.archive.resolve(strict=True)
    verify(bundle, checksums(HERE / "container/downloads.sha256")["physguide-task-fixtures.tar.gz"])
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        cache = Path(tmp) / "objects"
        cache.mkdir()
        fixtures = Path(tmp) / "fixtures"
        fixtures.mkdir()
        profiles = unpack(bundle, cache)
        if set(profiles) != {p.stem for p in (HERE / "profiles").glob("*.json")} - {"com"}:
            raise ValueError("Task fixture manifest does not cover the released profiles")
        (fixtures / "com").symlink_to(beam, target_is_directory=True)
        for name, files in profiles.items():
            spec = json.loads((HERE / "profiles" / (name + ".json")).read_bytes())
            root = fixtures / name
            for rel, digest in files.items():
                path = root / rel
                if not path.resolve().is_relative_to(root):
                    raise ValueError(f"Invalid fixture path {rel}")
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cache / digest, path)
                path.chmod(0o755 if rel.endswith(".sh") else 0o644)
            for role in set(spec["input_mounts"].values()):
                child = root / role
                if child.exists():
                    continue
                if role not in SHARED_ROLES:
                    raise FileNotFoundError(f"Missing {name} fixture role {role}")
                source = (beam / role).resolve(strict=True)
                if role == "native-bin" and name == "youngs":
                    child.mkdir()
                    override = source.parent / "youngs-native-bin"
                    for lib in source.glob("*.so"):
                        alternate = override / lib.name
                        lib = alternate if alternate.exists() else lib
                        verify(lib, checksums(source.parent / "SHA256SUMS")[lib.relative_to(source.parent).as_posix()])
                        shutil.copyfile(lib, child / lib.name)
                else:
                    child.symlink_to(source, target_is_directory=source.is_dir())
        fixtures.rename(dest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path, help="physguide-task-fixtures.tar.gz")
    cli.add_argument("--beam", required=True, type=Path, help="prepared base fixture, e.g. runtime/beam/fixtures/com")
    cli.add_argument("--out", required=True, type=Path, help="new directory for all nine profiles")
    install(cli.parse_args())


if __name__ == "__main__":
    main()
