"""Use the main hand scene assembly in probe-only runs as well."""
import json
from pathlib import Path


def install():
    contract = json.loads(Path('/live-contract.json').read_text())
    if contract['task'] == 'inhand':
        from .inhand_free_scene import install as install_hand_scene
        install_hand_scene()
