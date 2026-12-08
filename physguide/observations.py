"""Synchronized probe decoder for the sensor-only estimator input."""

from pathlib import Path

import numpy as np
from PIL import Image

from .tasks import OBS_KEYS


def rgb_array(array):
    array = np.asarray(array)[..., :3]
    if array.dtype != np.uint8:
        array = np.clip(array * (255 if array.max() <= 1 else 1), 0, 255).astype(np.uint8)
    return array


VISION_KEYS = ("camera_head", "camera_wrist")


TACTILE_KEYS = ("tactile_left_tactile_rgb", "tactile_right_tactile_rgb")


MARKER_KEYS = ("tactile_left_tactile_marker", "tactile_right_tactile_marker")


FARNEBACK = dict(
    pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
)


def dense_flow(rgb):
    """[T,H,W,3] uint8 -> [T,2,H,W], displacement / image width,height."""
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "Optical flow requires opencv-python-headless; install opencv-python-headless"
        ) from error
    t, h, w, _ = rgb.shape
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    flow = np.zeros((t, 2, h, w), dtype=np.float32)
    for index in range(1, t):
        if np.array_equal(gray[index - 1], gray[index]):
            continue  # Identical observations have no measured image motion.
        pixels = cv2.calcOpticalFlowFarneback(gray[index - 1], gray[index], None, **FARNEBACK)
        flow[index] = (pixels / np.asarray([w, h], dtype=np.float32)).transpose(2, 0, 1)
    if not np.isfinite(flow).all():
        raise ValueError("Nonfinite optical flow")
    return flow


def selection(data, spec):
    indices = np.asarray(spec["selected_indices"], dtype=np.int64)
    phase = np.asarray(data["phase"]).astype(str)
    clock = np.asarray(data["time_s"], dtype=np.float64)
    if indices.shape != (24,) or len(set(indices.tolist())) != 24:
        raise ValueError("Sealed selection must have 24 distinct frames")
    if (np.diff(indices) <= 0).any() or indices[0] < 0 or indices[-1] >= len(clock):
        raise ValueError("Invalid sealed frame indices")
    # COM raw export may append phase-boundary events at the same clock tick.
    # They are permitted only in the raw archive, never in the model sequence.
    if clock.shape != phase.shape or not np.isfinite(clock).all() or (np.diff(clock) < 0).any():
        raise ValueError("Invalid native clock")
    actual = clock[indices] - clock[indices[0]]
    if (np.diff(actual) <= 0).any():
        raise ValueError("Selected timestamps must be strictly increasing")
    if not np.allclose(actual, spec["relative_times_s"], atol=2e-6, rtol=0):
        raise ValueError("Sealed timestamps do not match sensor file")
    if phase[indices].tolist() != spec["selected_phases"]:
        raise ValueError("Sealed phases do not match sensor file")
    return indices, actual


def marker_observations(data, spec, atom):
    indices, time = selection(data, spec)
    displacement, reference = [], []
    for key in MARKER_KEYS:
        values = data[key]
        if values.shape != (len(data["time_s"]), 2, 64, 2):
            raise ValueError("Expected native reference/current 64-point markers")
        markers = values[indices].astype(np.float32)
        if not np.isfinite(markers).all():
            raise ValueError("Nonfinite markers")
        # Preserve the friction adapter's native reference contract; other
        # atoms use measured initial current coordinates, including Young's.
        baseline = markers[:, 0] if atom == "friction" else markers[:1, 1]
        displacement.append((markers[:, 1] - baseline) / 5.0)
        reference.append(2 * markers[:, 0] / np.asarray([319.0, 239.0], np.float32) - 1)
    return dict(
        marker_displacement=np.stack(displacement, 1),
        marker_reference=np.stack(reference, 1),
        time_s=time.astype(np.float32),
        frame_mask=np.ones(24, dtype=np.bool_),
    )


def sealed_observations(path, spec, atom):
    with np.load(Path(path), allow_pickle=False) as data:
        output = marker_observations(data, spec, atom)
        indices, _ = selection(data, spec)

        def images(keys):
            sequences = []
            for key in keys:
                source = data[key]
                if (
                    source.ndim != 4
                    or len(source) != len(data["time_s"])
                    or source.shape[-1] not in (3, 4)
                ):
                    raise ValueError("Invalid synchronized RGB source: " + key)
                if not np.isfinite(source[indices]).all():
                    raise ValueError("Nonfinite selected RGB source: " + key)
                sequences.append(
                    np.stack(
                        [
                            np.asarray(
                                Image.fromarray(rgb_array(source[i])).resize(
                                    (128, 128), Image.Resampling.BILINEAR
                                )
                            )
                            for i in indices
                        ]
                    )
                )
            return (
                np.stack(sequences, 1).transpose(0, 1, 4, 2, 3).astype(np.float32) / 255.0,
                np.stack([dense_flow(v) for v in sequences], 1),
            )

        output["vision_rgb"], output["vision_flow"] = images(VISION_KEYS)
        output["tactile_rgb"], output["tactile_flow"] = images(TACTILE_KEYS)
    if set(output) != OBS_KEYS or not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("Invalid model input contract")
    return output
