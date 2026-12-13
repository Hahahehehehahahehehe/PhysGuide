# Get the simulation environment

PhysVarBench uses UniVTAC’s robot and tactile simulation with PhysGuide task scenes, probe routines and a native scoring worker. Use Linux x86-64, Docker with NVIDIA GPU support, and Python 3.11+ for the PhysGuide launcher. UniVTAC runs its own Python 3.10 environment. [Hardware recommendations](simulation.md#recommended-hardware)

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

Return to the PhysGuide checkout and reactivate your Python 3.11+ environment. The commands below use Linux Bash, an RTX 4090 and a locally built image. For Hopper GPUs, also follow the [optional backend instructions](simulation.md#h200).

```sh
conda deactivate
cd "$physguide_root"
python -m pip install .
```


### Download the simulation files

The simulator archives are public GitHub Release assets. The predictor checkpoint is on Hugging Face. The GPT policy uses the reader’s own account. [Base release](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/tag/sim-runtime-v1.1) · [Predictor download](https://huggingface.co/datasets/XiyuZhu/PhysVarBench/tree/d85cce452759a3038f2118872bf3a09bfa504716/weights) · [GPT setup](policy-service.md)

| Release asset | Contents |
| --- | --- |
| [Launch inputs](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1.1/physguide-launch-inputs.tar.gz) | Task and probe source, scene parameters, native workers and per-case startup files for eight tasks across nine launch profiles. |
| [Native libraries](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1.1/physguide-native-libraries-linux-x86_64.tar.gz) | Original x86-64 libuipc libraries and Python binding. The `youngs` profile uses the alternate CUDA library in `youngs-native-bin/`. |
| [Beam Balancing fixture](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1.1/physguide-beam-fixture.tar.gz) | Controller and probe bindings, checkpoint adapter, and UniVTAC/TacEx source changes used by the [fixture installer](../simulator/prepare_beam.py). |
| [Task fixtures](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1.2/physguide-task-fixtures.tar.gz) | The remaining tasks, including both in-hand variants. |

The base release and the additional task fixtures are complementary. Download the four archives and verify the checksums before extraction.

```sh
mkdir -p downloads runtime/launch runtime/native
release_url=https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download
for asset in physguide-launch-inputs.tar.gz physguide-native-libraries-linux-x86_64.tar.gz physguide-beam-fixture.tar.gz; do
  curl -fL --retry 3 "$release_url/sim-runtime-v1.1/$asset" -o "downloads/$asset" || exit 1
done
curl -fL --retry 3 "$release_url/sim-runtime-v1.2/physguide-task-fixtures.tar.gz" -o downloads/physguide-task-fixtures.tar.gz || exit 1
(cd downloads && grep -v 'backend' ../simulator/container/downloads.sha256 | sha256sum -c -) || exit 1
tar -xzf downloads/physguide-launch-inputs.tar.gz -C runtime/launch
tar -xzf downloads/physguide-native-libraries-linux-x86_64.tar.gz -C runtime/native
(cd runtime/launch && sha256sum --quiet -c SHA256SUMS)
(cd runtime/native && sha256sum --quiet -c SHA256SUMS)
```

For Beam Balancing the extracted task directory is `runtime/launch/fixtures/com`. Link its base libraries with `ln -sr runtime/native/native-bin runtime/launch/fixtures/com/native-bin`. For Load Selection, copy the base directory to `runtime/launch/fixtures/youngs/native-bin` and replace its CUDA library with `runtime/native/youngs-native-bin/libuipc_backend_cuda.so`.

### Get the simulator image

Build from the NVIDIA-published Linux/amd64 images under NVIDIA’s license. The [Dockerfile](../simulator/container/Dockerfile) pins the Isaac Sim 4.5.0 base and CUDA 11.8 toolkit by digest and uses the Isaac Lab 2.1.1 and cuRobo v0.7.6 source revisions. The release distributes the PhysGuide runtime extensions separately. Section 2.2 of NVIDIA’s license restricts redistribution of the underlying simulator. [NGC image and terms](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/isaac-sim/4.5.0) · [Isaac Sim license](https://www.nvidia.com/content/dam/en-zz/Solutions/license-agreements/enterprise-software/NVIDIA-IsaacSim-Additional-Software-and-Materials-License-9June2025.pdf) · [cuRobo license](https://github.com/NVlabs/curobo/blob/v0.7.6/LICENSE)

```sh
docker build --platform linux/amd64 -t physguide-runtime:4.5 simulator/container
```

By default the build fetches the pinned cuRobo Git LFS objects from GitHub. For machines with an existing checkout of that revision, copying its `.git/lfs/objects/` directory to `simulator/container/curobo-lfs/` before building reuses that cache. The build checks the objects with `git lfs fsck`. The local build gets its own image ID. Pass `--image physguide-runtime:4.5` to `simulator/launch.py`. The launcher resolves the tag and records the immutable image it runs. Omitting `--image` selects the archived experiment image (`sha256:4e875faa38b8b6dcb22094ea004ab98979b04039804e7baa3f1b4f816d541bff`). After accepting NVIDIA’s terms, set `ACCEPT_EULA=Y` and `OMNI_KIT_ACCEPT_EULA=YES` in the shell that launches a locally built image.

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

### Prepare and launch Beam Balancing

The [Beam Balancing fixture](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1.1/physguide-beam-fixture.tar.gz) contains the controller and probe code, the case bindings and the changes to the upstream UniVTAC/TacEx source. Its predictor reads the pinned Hugging Face checkpoint through the published PhysGuide estimator. The handoff manifest pins the sensor processing and scoring code. The installer checks the upstream revision, resolves the Franka robot and GelSight Git LFS assets against their SHA-256 IDs, applies the verified patches and places the assembled fixture in a new directory. Allow outbound HTTPS to GitHub on the first installation. Repeated installs reuse the verified asset cache next to the output directory.

From the PhysGuide repository root, after downloading the release archives, UniVTAC, the CUDA toolkit and the MDL files above, run the following on Linux. Set `--univtac` to the path to your pinned checkout. For batch evaluation, prepare the inputs here, then continue to [all tasks](#run-any-physvarbench-task). The manual two-terminal example is optional.

```sh
python simulator/prepare_beam.py \
  --archive downloads/physguide-beam-fixture.tar.gz --univtac ../UniVTAC \
  --native-bin runtime/native/native-bin --cuda runtime/vendor/cuda-12.8 \
  --materials runtime/vendor/materials --out runtime/beam
python benchmarks/physvarbench/download_reference.py --root datasets/PhysVarBench
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
```

Optional single-episode launch for debugging

```sh
python simulator/launch.py check com --assets runtime/beam/fixtures/com \
  --image physguide-runtime:4.5 --out runs/native-com
python simulator/launch.py run com --assets runtime/beam/fixtures/com \
  --image physguide-runtime:4.5 --gpu 0 --offline \
  --checkpoint datasets/PhysVarBench/weights/closed-loop.pt --out runs/native-com
```

Start the [recorded GPT policy](policy-service.md#run-beam-balancing) once the native mailbox is ready.

### Run any PhysVarBench task

Prepare the base fixture above, then install the remaining profiles. All nine use the same UniVTAC assets and released predictor. Load Selection also uses a task-specific Z-axis constraint.

```sh
python simulator/prepare_tasks.py --archive downloads/physguide-task-fixtures.tar.gz \
  --beam runtime/beam/fixtures/com --out runtime/fixtures
```

Verify all task inputs and the local image. This step does not start a simulation or contact a policy service.

```sh
python benchmarks/physvarbench/evaluate_policy.py --task all --check
```

Next, follow the [batch evaluation guide](reproduction.md#closed-loop-evaluation). For manual launches, use the matching profile and pass the same `--case` to both the [worker](simulation.md) and the [policy](policy-service.md). Each of the nine templates can serve multiple conditions. The in-hand templates use distinct native revisions.

| Task | Profile |
| --- | --- |
| Targeted Sliding | `friction` |
| Collision-based Placement | `mass` |
| Beam Balancing | `com` |
| Inertial Reorientation | `inertia` |
| Load Selection | `youngs` |
| Push-or-Lift Transport | `industrial` |
| Platform Balancing | `payload` |
| In-Hand Pivoting | `inhand-angle`, `inhand-free-force` |

## Task scene configurations

The [PhysGuide scene source](../simulator/scenes/source/) includes procedural geometry and workcell definitions for all eight tasks. The [robot adapter](../simulator/scenes/source/core/sim/univtac_task.py) extends UniVTAC's lift-can environment with the gripper, camera calibration and physics coupling used by the task scenes. For Beam Balancing you can directly open the [weighted beam](../simulator/scenes/beam-balancing/weighted-beam.usda) and [support](../simulator/scenes/beam-balancing/support.usda) in a USD viewer. The worker builds the robot scene, sensors and contacts at runtime.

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
