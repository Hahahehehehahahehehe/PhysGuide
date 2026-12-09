"""Task-specific probes and ordered output properties."""

TASKS = {
    "friction": {"properties": ["track_friction"], "atoms": ["friction"]},
    "com": {"properties": ["center_of_mass_offset_x"], "atoms": ["com"]},
    "mass": {"properties": ["mass_kg"], "atoms": ["mass"]},
    "inertia": {"properties": ["shaft_inertia_kg_m2"], "atoms": ["inertia"]},
    "youngs": {"properties": ["youngs_modulus"], "atoms": ["youngs"]},
    "industrial": {"properties": ["mass_kg", "track_friction"], "atoms": ["mass", "friction"]},
    "payload": {"properties": ["mass_kg", "center_of_mass_offset_x"], "atoms": ["mass", "com"]},
    "inhand": {
        "properties": ["finger_object_friction", "center_of_mass_offset_x"],
        "atoms": ["friction", "com"],
    },
}


OBS_KEYS = {
    "vision_rgb",
    "vision_flow",
    "tactile_rgb",
    "tactile_flow",
    "marker_displacement",
    "marker_reference",
    "time_s",
    "frame_mask",
}


def protocol(task, atom):
    return task + "__" + atom
