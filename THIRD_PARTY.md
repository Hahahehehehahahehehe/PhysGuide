# Third-party components

| Component | Role in PhysGuide | Source |
| --- | --- | --- |
| PyTorch and torchvision | Tensor operations, attention, ResNet-18 architecture and optional ImageNet initialization | [PyTorch](https://github.com/pytorch/pytorch) · [torchvision](https://github.com/pytorch/vision) |
| NumPy, Pillow and OpenCV | Native arrays, synchronized frame resizing and Farnebäck optical flow | [NumPy](https://github.com/numpy/numpy) · [Pillow](https://github.com/python-pillow/Pillow) · [OpenCV](https://github.com/opencv/opencv) |
| UniVTAC, Isaac Lab, TacEx and UIPC | Scene, robot and tactile simulation | [Pinned UniVTAC source and assets](https://github.com/univtac/UniVTAC/tree/0dafa10262e22f486f160a55d6f11aeab12d8e7b) · [Environment acquisition](docs/environment.md) |
| NVIDIA cuRobo | Robot motion planning and L-BFGS optimization. The Hopper build compiles the extensions from the simulator image. | [cuRobo source and license](https://github.com/NVlabs/curobo) |
| NVIDIA Isaac Sim and CUDA | Simulator, driver and native CUDA runtime | [Isaac Sim documentation and terms](https://docs.isaacsim.omniverse.nvidia.com/) · [CUDA terms](https://docs.nvidia.com/cuda/eula/index.html) |

The Python package installs numerical dependencies from their upstream distributions. Training takes the original ResNet-18 weights as a separate input. Native simulation takes externally supplied runtime files and assets. Their upstream licenses and accompanying notices apply to those components. Each provider controls the terms for its hosted policy model.

The original PhysGuide source code is licensed under the Apache License, Version 2.0. The authors release the simulation data and trained predictor weights under CC BY 4.0. Each upstream license governs its respective native scene assets. [PhysGuide code license](LICENSE) · [PhysVarBench data and predictor weights](https://huggingface.co/datasets/XiyuZhu/PhysVarBench)
