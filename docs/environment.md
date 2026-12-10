# Get the simulation environment

PhysVarBench uses UniVTAC’s robot and tactile simulation with PhysGuide task scenes, probe routines and a native scoring worker. Use Linux x86-64, Docker with NVIDIA GPU support, and Python 3.11+ for the PhysGuide launcher. UniVTAC runs its own Python 3.10 environment.

| Component | Where to get it |
| --- | --- |
| UniVTAC for Isaac Sim 4.5 | [Pinned source](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b) · [Robot, object, scene and texture assets](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b/assets) · [Bundled TacEx source](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b/third_party/TacEx) |
| NVIDIA base simulator and Isaac Lab | [Isaac Sim 4.5.0 container](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/isaac-sim/4.5.0) · [Isaac Lab 2.1.1 installation](https://isaac-sim.github.io/IsaacLab/v2.1.1/) |
| PhysGuide experiment inputs | [Eight scene configurations](../simulator/scenes/) · [Seeded task profiles](../simulator/profiles/) · [Native workers and scoring code](../simulator/native/) · [Hopper solver patch and build](../simulator/cuda/) |
| PhysGuide predictor and data | [Closed-loop checkpoint](https://huggingface.co/datasets/XiyuZhu/PhysVarBench/tree/d85cce452759a3038f2118872bf3a09bfa504716/weights) · [PhysVarBench dataset](https://huggingface.co/datasets/XiyuZhu/PhysVarBench) |

## Install upstream UniVTAC

From the PhysGuide checkout in a Linux shell with Git and Conda, fetch the 4.5 source tree. The checksum list verifies the 67 upstream files shared with the recorded fixture, including robot descriptions, object geometry and scene textures.

```sh
physguide_root="$PWD"
git clone --branch main https://github.com/univtac/UniVTAC.git ../UniVTAC
cd ../UniVTAC
git checkout --detach 0dafa10262e22f486f160a55d6f11aeab12d8e7b
sha256sum -c "$physguide_root/simulator/scenes/univtac.sha256"
```

On a fresh Conda installation, create the named environment and install its build dependencies before running the upstream installer. Run these commands from that UniVTAC checkout.

```sh
conda create -n UniVTAC python=3.10 -y
conda env update -n UniVTAC -f third_party/TacEx/source/tacex_uipc/libuipc/conda/env.yaml
conda activate UniVTAC
bash scripts/install.sh
```

The installer covers Isaac Sim, Isaac Lab, TacEx and cuRobo. UniVTAC’s demonstration datasets are separate downloads and are optional for PhysGuide evaluation. [Upstream installation guide](https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/docs/Installation.md) · [Upstream 4.5 demonstrations](https://huggingface.co/datasets/byml/UniVTAC/tree/main/isaac45)

## Run the PhysGuide native worker

### Download the simulation files

Get the three archives from [GitHub Releases](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/tag/sim-runtime-v1). During private validation, sign in with a GitHub account that can read this repository. The predictor checkpoint is on Hugging Face. The GPT policy uses the reader’s own account. [Predictor download](https://huggingface.co/datasets/XiyuZhu/PhysVarBench/tree/d85cce452759a3038f2118872bf3a09bfa504716/weights) · [GPT setup](policy-service.md)

| Release asset | Contents |
| --- | --- |
| [Launch inputs](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1/physguide-launch-inputs.tar.gz) | Task and probe source, scene parameters, native workers and per-case startup files for eight tasks across nine launch profiles. |
| [Native libraries](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1/physguide-native-libraries-linux-x86_64.tar.gz) | Original x86-64 libuipc libraries and Python binding. The `youngs` profile uses the alternate CUDA library in `youngs-native-bin/`. |
| [H200 backend](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1/physguide-h200-backend-linux-x86_64.tar.gz) | Hopper tactile solver, five cuRobo extensions, six optimizer configurations, build receipt, source and notices. The H200 Beam Balancing run used these binaries. The cuRobo components carry their own research license. |

From the repository root on Linux, download and verify the archives. If using the website, save the three archives under `downloads/` and start at the checksum command.

```sh
mkdir -p downloads runtime/launch runtime/native runtime/hopper
gh release download sim-runtime-v1 --repo Hahahehehehahahehehe/PhysGuide \
  --pattern '*.tar.gz' --dir downloads
(cd downloads && sha256sum -c ../simulator/container/downloads.sha256)
tar -xzf downloads/physguide-launch-inputs.tar.gz -C runtime/launch
tar -xzf downloads/physguide-native-libraries-linux-x86_64.tar.gz -C runtime/native
tar -xzf downloads/physguide-h200-backend-linux-x86_64.tar.gz -C runtime/hopper
(cd runtime/launch && sha256sum --quiet -c SHA256SUMS)
(cd runtime/native && sha256sum --quiet -c SHA256SUMS)
```

For Beam Balancing the extracted task directory is `runtime/launch/fixtures/com`. Link its base libraries with `ln -sr runtime/native/native-bin runtime/launch/fixtures/com/native-bin`. For Load Selection, copy the base directory to `runtime/launch/fixtures/youngs/native-bin` and replace its CUDA library with `runtime/native/youngs-native-bin/libuipc_backend_cuda.so`.

### Get the simulator image

Build from the NVIDIA-published Linux/amd64 images under NVIDIA’s license. The [Dockerfile](../simulator/container/Dockerfile) pins the Isaac Sim 4.5.0 base and CUDA 11.8 toolkit by digest and uses the Isaac Lab 2.1.1 and cuRobo v0.7.6 source revisions. The release distributes the PhysGuide runtime extensions separately. Section 2.2 of NVIDIA’s license restricts redistribution of the underlying simulator. [NGC image and terms](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/isaac-sim/4.5.0) · [Isaac Sim license](https://www.nvidia.com/content/dam/en-zz/Solutions/license-agreements/enterprise-software/NVIDIA-IsaacSim-Additional-Software-and-Materials-License-9June2025.pdf) · [cuRobo license](https://github.com/NVlabs/curobo/blob/v0.7.6/LICENSE)

```sh
docker build --platform linux/amd64 -t physguide-runtime:4.5 simulator/container
```

The local build gets its own image ID. Pass `--image physguide-runtime:4.5` to `simulator/launch.py`. The launcher resolves the tag and records the immutable image it runs. Omitting `--image` selects the archived experiment image (`sha256:4e875faa38b8b6dcb22094ea004ab98979b04039804e7baa3f1b4f816d541bff`). After accepting NVIDIA’s terms, set `ACCEPT_EULA=Y` and `OMNI_KIT_ACCEPT_EULA=YES` in the shell that launches a locally built image.

### Fetch NVIDIA fixture assets

The fixtures mount a CUDA 12.8 toolkit alongside the image’s CUDA 11.8 toolchain. Obtain the Linux/amd64 CUDA 12.8 donor directly from NVIDIA. Docker can copy its filesystem while the container is stopped.

```sh
mkdir -p runtime/vendor/cuda-12.8 runtime/vendor/materials
cuda_image=nvcr.io/nvidia/cuda:12.8.0-devel-ubuntu22.04@sha256:09d8951b943dee03cf8fc841b6ea1f201ad33f82f76567171394853c0f494054
cuda_container=$(docker create --platform linux/amd64 "$cuda_image")
docker cp "$cuda_container:/usr/local/cuda-12.8/." runtime/vendor/cuda-12.8/
docker rm "$cuda_container"
(cd runtime/vendor/cuda-12.8 && printf '%s  %s\n' \
  218eec4c8385a32e258a0235be4d449986844f2d0de3430052f0924e6fe60f71 \
  lib64/libcudart.so.12.8.57 | sha256sum -c -)
```

For the cached glass material used by Beam Balancing, fetch the original MDL files from NVIDIA’s Omniverse asset server. Their checksums match the recorded fixture.

```sh
material_dir=runtime/vendor/materials
while read -r digest path; do
  mkdir -p "$material_dir/$(dirname "$path")"
  curl --fail --location --retry 3 "https://omniverse-content-production.s3-us-west-2.amazonaws.com/$path" \
    --output "$material_dir/$path" || exit 1
done < simulator/container/materials.sha256
(cd "$material_dir" && sha256sum -c ../../../simulator/container/materials.sha256)
cp "$material_dir/Materials/Base/Glass/Red_Glass.mdl" "$material_dir/Red_Glass.mdl"
ln -sr runtime/vendor/materials runtime/launch/fixtures/com/materials
ln -sr runtime/vendor/cuda-12.8 runtime/launch/fixtures/com/cuda-12.8
```

### Fixture coverage and validation

The release archives can be downloaded, verified and inspected independently. A fresh installation still needs the complete task-specific controller and probe bindings, the recorded predictor metadata, and the mounted vendor assets, TacEx installation, materials and CUDA 12.8 runtime. The upstream checkout provides the [67 shared files with verified checksums](../simulator/scenes/univtac.sha256). The launch archive supplies part of each recorded fixture. A complete cold-start agent episode using only the hosted downloads is still pending.

With a complete fixture at `fixtures/com`, check it, download the pinned checkpoint and start the [worker and GPT policy](simulation.md#run-one-episode). The H200 backend extracted above can be passed directly to `--sm90-backend`.

```sh
python simulator/launch.py check com --assets fixtures/com --out runs/native-com --image physguide-runtime:4.5
python benchmarks/physvarbench/download_reference.py --root datasets/PhysVarBench
```

## Task scene configurations

The [PhysGuide scene source](../simulator/scenes/source/) includes procedural geometry and workcell definitions for all eight tasks. The [robot adapter](../simulator/scenes/source/core/sim/univtac_task.py) extends UniVTAC's lift-can environment with the gripper, camera calibration and physics coupling used by the task scenes. For Beam Balancing you can directly open the [weighted beam](../simulator/scenes/beam-balancing/weighted-beam.usda) and [support](../simulator/scenes/beam-balancing/support.usda) in a USD viewer. These are the two mesh files written by the H200 evaluation worker for the case above. The worker builds the robot scene, sensors and contacts at runtime.

To regenerate the beam's tetrahedral geometry from the PhysGuide checkout with NumPy, run the following. The included case yields 72 vertices, 162 tetrahedra and a center-of-mass offset of 0.032627456 m. This is a geometry check and takes no GPU.

```sh
PYTHONPATH=simulator/scenes/source python - <<'PY'
import json
from pathlib import Path
from balance.geometry import weighted_beam

scene = json.loads(Path("simulator/scenes/com.json").read_bytes())
case = json.loads(Path("simulator/profiles/com.json").read_bytes())
x = case["case_parameters"]["parameters"]["center_of_mass_offset_x"]
vertices, tets, faces, body = weighted_beam(
    scene["beam_size_m"], scene["wall_thickness_m"], scene["ballast_size_m"], x
)
print(len(vertices), len(tets), body["center_m"][0])
PY
```

Each JSON file below contains the exact parameters read by its recorded task. Paths are relative to the fixture directory. Both in-hand launch profiles share the same scene configuration.

| Task configuration | Location in the fixture |
| --- | --- |
| [com](../simulator/scenes/com.json) | `task-source/configs/balance-task.json` |
| [friction](../simulator/scenes/friction.json) | `task-source/configs/task.json` |
| [mass](../simulator/scenes/mass.json) | `task-source/configs/mass-collision-curling-impulse-servo-v5.json` |
| [inertia](../simulator/scenes/inertia.json) | `task-source/configs/inertia-arm-v1.json` |
| [industrial](../simulator/scenes/industrial.json) | `task-source/configs/industrial-transfer-arm-factory-v1.json` |
| [payload](../simulator/scenes/payload.json) | `task-source/configs/payload-balance-arm-v1.json` |
| [inhand](../simulator/scenes/inhand.json) | `task-source/configs/inhand-soft-main-v1.json` |
| [youngs](../simulator/scenes/youngs.json) | `task-source/config.json` |
