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

The worker used for the paper also needs the matching PhysGuide runtime image and a task fixture. A fixture contains the task source, probe registrations, handoff manifests, scene inputs and runtime libraries for one launch profile. For example, Beam Balancing uses the `com` fixture and case `ale61-com-001-c8aae575`.

**Access to the recorded runtime.** The complete task fixtures and the derived image do not currently have a public download. Contact the corresponding author for access to the project-specific inputs and image setup, giving the task, GPU model, and PhysGuide commit. Obtain NVIDIA components directly from NGC. [Contact Zhibo Pang](mailto:zhibo.pang@pku.edu.cn?subject=PhysGuide%20native%20simulation%20environment)

The recorded image derives from `nvcr.io/nvidia/isaac-sim:4.5.0` and includes PyTorch 2.5.1 with CUDA 11.8, cuRobo v0.7.6, and the PhysGuide solver. The launcher's Docker image ID is `sha256:4e875faa38b8b6dcb22094ea004ab98979b04039804e7baa3f1b4f816d541bff`. Pulling the NVIDIA base or installing upstream UniVTAC alone leaves these project-specific inputs outstanding. [NVIDIA base image](https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/isaac-sim/4.5.0) · [cuRobo v0.7.6](https://github.com/NVlabs/curobo/tree/v0.7.6)

Once the matching image is loaded in Docker and the fixture is available as `fixtures/com`, run the following commands from the **PhysGuide** checkout. The first checks the files and image identity. The second downloads the pinned HF weights and verification samples.

```sh
python simulator/launch.py check com --assets fixtures/com --out runs/native-com
python benchmarks/physvarbench/download_reference.py --root datasets/PhysVarBench
```

Continue with the [GPU-specific worker commands](simulation.md#run-one-episode) and [your own model service](policy-service.md).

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
