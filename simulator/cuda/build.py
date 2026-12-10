"""Build the PhysGuide tactile solver for Hopper inside the recorded Linux image."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
SOURCE = Path("/workspace/UniVTAC/third_party/TacEx/source/tacex_uipc/libuipc")
OUT = Path("/port")
CUDA = Path("/usr/local/cuda-12.8")
IMAGE = "sha256:4e875faa38b8b6dcb22094ea004ab98979b04039804e7baa3f1b4f816d541bff"
LIBRARY = "libuipc_backend_cuda.so"
PLANNER = Path("/opt/curobo")
PLANNER_MODULES = ("geom_cu", "kinematics_fused_cu", "lbfgs_step_cu", "line_search_cu", "tensor_step_cu")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(lock):
    if sha(SOURCE / "build/compile_commands.json") != lock["compilation_database_sha256"]:
        raise ValueError("The libuipc compilation database differs from the reference build")
    tree = OUT / "patches"
    tree.mkdir()
    (tree / "include").mkdir()
    for name, entry in lock["files"].items():
        if "source" in entry:
            src = SOURCE / name
            if sha(src) != entry["source"]:
                raise ValueError(f"Unexpected libuipc source: {name}")
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, tree / name)
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(HERE / "physguide.patch")],
                   cwd=tree, check=True, stdout=subprocess.DEVNULL)
    for name, entry in lock["files"].items():
        if sha(tree / name) != entry["patched"]:
            raise ValueError(f"Reconstructed source differs from the recorded patch: {name}")


def compile_unit(spec):
    source = Path(spec["file"])
    patched = OUT / "patches" / source.relative_to(SOURCE)
    obj = OUT / "objects" / spec["output"]
    obj.parent.mkdir(parents=True, exist_ok=True)
    args = shlex.split(spec["command"])
    args[args.index("-arch=native")] = "-arch=sm_90"
    args.insert(1, "-I" + str(OUT / "patches/include"))
    args[args.index(str(source))] = str(patched if patched.is_file() else source)
    args[args.index("-o") + 1] = str(obj)
    subprocess.run(args, cwd=SOURCE / "build", check=True)
    return spec["output"], str(obj)


def link(target, output, objects):
    cmds = subprocess.check_output(["ninja", "-t", "commands", target], cwd=SOURCE / "build", text=True)
    matches = [part for line in cmds.splitlines() for part in line.split(" && ")
               if " -o " + target + " " in part or part.endswith(" -o " + target)]
    if len(matches) != 1:
        raise ValueError(f"Cannot identify original link command for {target}")
    args = [objects.get(a, "-arch=sm_90" if a == "-arch=native" else a) for a in shlex.split(matches[0])]
    args[args.index("-o") + 1] = str(output)
    subprocess.run(args, cwd=SOURCE / "build", check=True)


def build_planner(jobs):
    # The image's PyTorch was built for CUDA 11.8. Use its matching toolkit.
    env = dict(os.environ, CUDA_HOME="/usr/local/cuda-11.8", TORCH_CUDA_ARCH_LIST="9.0", MAX_JOBS=str(jobs))
    subprocess.run(["/isaac-sim/python.sh", "setup.py", "build_ext", "--force",
                    "--build-lib", str(OUT / "planner"), "--build-temp", str(OUT / "planner-objects")],
                   cwd=PLANNER, env=env, check=True)
    checksums = {}
    for module in PLANNER_MODULES:
        lib, = (OUT / "planner/curobo/curobolib").glob(module + ".*.so")
        elf = subprocess.check_output([CUDA / "bin/cuobjdump", "-lelf", lib], text=True)
        if ".sm_90.cubin" not in elf:
            raise ValueError(f"Missing Hopper kernels in {lib.name}")
        checksums[lib.name] = sha(lib)
    return checksums


def planner_configs():
    # cuRobo supplies both the fused and the PyTorch implementation of L-BFGS.
    # The fused step raises CUDA 715 on this Hopper / CUDA 11.8 combination.
    out = OUT / "planner-configs"
    out.mkdir()
    hashes = {}
    for file in sorted((PLANNER / "src/curobo/content/configs/task").glob("*.yml")):
        text = file.read_text(encoding="utf-8")
        changed, count = re.subn(r"(?im)^([ \t]*use_cuda_kernel:[ \t]*)true([ \t]*)$",
                                 r"\g<1>False\2", text)
        if count:
            dest = out / file.name
            dest.write_text(changed, encoding="utf-8")
            hashes[file.name] = sha(dest)
    if len(hashes) != 6:
        raise ValueError("Unexpected cuRobo optimization configs in the pinned image")
    return hashes


def build(jobs, lock, youngs=None):
    prepare(lock)
    if youngs:
        path = youngs["path"]
        if sha(SOURCE / path) != youngs["upstream_sha256"] or sha(HERE / "soft_position_z_lock.cu") != youngs["constraint_sha256"]:
            raise ValueError("The load-selection constraint differs from the verified source")
        (OUT / "patches" / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "soft_position_z_lock.cu", OUT / "patches" / path)
    specs = json.loads((SOURCE / "build/compile_commands.json").read_bytes())
    units = [s for s in specs if "/src/backends/cuda/" in s["file"] and s["file"].endswith(".cu")]
    if len(units) != 141:
        raise ValueError("Unexpected set of CUDA compilation units")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        objects = dict(pool.map(compile_unit, units))
    device = "CMakeFiles/cuda.dir/cmake_device_link.o"
    obj = OUT / "device-link.o"
    link(device, obj, objects)
    objects[device] = objects["src/backends/cuda/" + device] = str(obj)
    library = OUT / LIBRARY
    link("Release/bin/" + LIBRARY, library, objects)
    elf = subprocess.check_output([CUDA / "bin/cuobjdump", "-lelf", library], text=True)
    if ".sm_90.cubin" not in elf:
        raise ValueError("Built library has no Hopper kernel image")
    receipt = {"architecture": "sm_90", "library_sha256": sha(library),
               "original_backend_sha256": (youngs or lock)["original_backend_sha256"],
               "source_lock_sha256": sha(HERE / ("youngs-lock.json" if youngs else "source-lock.json")),
               "planner_modules": build_planner(jobs), "planner_configs": planner_configs()}
    (OUT / "build.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, help="native fixture directory")
    cli.add_argument("--out", type=Path, help="new build directory")
    cli.add_argument("--image", default=IMAGE, help="Docker image for the build toolchain")
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--youngs", action="store_true", help="build the load-selection Z-axis constraint")
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    lock = json.loads((HERE / "source-lock.json").read_bytes())
    youngs = json.loads((HERE / "youngs-lock.json").read_bytes()) if args.youngs else None
    if youngs and youngs["base_source_lock_sha256"] != sha(HERE / "source-lock.json"):
        cli.error("The load-selection solver requires the pinned base source lock")
    if args.inside:
        build(args.jobs, lock, youngs)
        return
    if not args.assets or not args.out:
        cli.error("supply --assets and --out")
    assets = args.assets.resolve(strict=True)
    if sha(assets / "native-bin" / LIBRARY) != (youngs or lock)["original_backend_sha256"]:
        cli.error("this fixture uses a different solver revision")
    source = (assets / "third-party/TacEx/source/tacex_uipc/libuipc").resolve(strict=True)
    toolkit = (assets / "cuda-12.8").resolve(strict=True)
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.image], text=True
    ).strip()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cmd = ["docker", "run", "--rm", "--network=none", "--cpus", str(args.jobs),
           "-v", f"{source}:{SOURCE}:ro", "-v", f"{toolkit}:{CUDA}:ro",
           "-v", f"{HERE}:/recipe:ro", "-v", f"{out}:{OUT}",
           "--entrypoint", "/isaac-sim/python.sh", image_id, "/recipe/build.py", "--inside", "--jobs", str(args.jobs)]
    if args.youngs:
        cmd.append("--youngs")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
