"""Validity of the visible gel footprint, independent of contact area/force."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

POLICY = dict(protocol='unloaded-gel-relative-ROI-v1', warning_retention=.95,
              minimum_retention=.90, denominator='immutable unloaded visible gel pixels',
              metrics=['area_retention', 'reference_overlap'], contact_area_used=False,
              pixels_and_physics_unchanged=True, enforcement='warning_and_continue')
SOURCE_SHA = 'f65bbdbce7c1beafd302bee6958487339ae2b371b935050a71909958cffa5153'


def assess(reference, current):
    reference, current = np.asarray(reference, dtype=bool), np.asarray(current, dtype=bool)
    if reference.ndim != 2 or reference.shape != current.shape or not reference.any():
        raise ValueError('Missing or invalid immutable gel footprint')
    area = float(current.sum() / reference.sum())
    overlap = float((current & reference).sum() / reference.sum())
    retained = min(area, overlap)
    return dict(area_retention=area, reference_overlap=overlap,
                reference_image_fraction=float(reference.mean()), current_image_fraction=float(current.mean()),
                failed=bool(not current.any() or retained < POLICY['minimum_retention']),
                warning=bool(retained < POLICY['warning_retention']))


def check(adapter, frame, inputs, mask):
    if not hasattr(adapter, '_unloaded_projection_mask'):
        from scipy.interpolate import LinearNDInterpolator
        ref = adapter.reference
        k = np.asarray(adapter.marker.camera_intrinsic)
        uv = (ref[:, :2] / ref[:, 2, None]) @ k[:2, :2].T + k[:2, 2]
        reference = np.isfinite(LinearNDInterpolator(uv, ref[:, 2], fill_value=np.nan)(adapter.pixels))
        reference.setflags(write=False)
        adapter._unloaded_projection_mask = reference
    metrics = assess(adapter._unloaded_projection_mask, mask)
    evaluation_action = 'warning_and_continue' if metrics['warning'] else 'accept'
    adapter.projection_validity = dict(policy=POLICY, **metrics, evaluation_action=evaluation_action)
    if adapter.output_dir is not None:
        adapter.output_dir.mkdir(parents=True, exist_ok=True)
        with (adapter.output_dir / 'projection-validity.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(sensor=adapter.sensor_name, sensor_frame=frame,
                **adapter.context_provider(), **metrics, evaluation_action=evaluation_action)) + '\n')
    anomaly = None
    if metrics['warning']:
        anomaly = adapter.save_anomaly('relative_projection_loss', frame,
            dict(inputs, reference_projection_mask=adapter._unloaded_projection_mask),
            action='record_only', coverage=float(mask.mean()))
        adapter.warning_count += 1
    return anomaly


def transform(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Unreviewed optical adapter source')
    tree = ast.parse(raw)
    counts = dict(gate=0, metadata=0)
    class Replace(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test) == 'coverage < 0.5':
                counts['gate'] += 1
                return ast.parse('anomaly = _relative_projection_check(self, frame, inputs, mask)').body
            return self.generic_visit(node)
        def visit_keyword(self, node):
            if node.arg == 'coverage_warning_threshold':
                counts['metadata'] += 1
                return ast.keyword(arg='projection_validity_policy', value=ast.Name(id='_relative_projection_policy', ctx=ast.Load()))
            return self.generic_visit(node)
    tree = ast.fix_missing_locations(Replace().visit(tree))
    if counts != dict(gate=1, metadata=2):
        raise ValueError('Ambiguous optical guard boundaries: ' + str(counts))
    return tree


def install():
    from cylinder_probe import tactile_optics as optics
    raw = Path(optics.__file__).read_bytes()
    tree = transform(raw)
    optics.__dict__.update(_relative_projection_check=check, _relative_projection_policy=POLICY)
    exec(compile(tree, optics.__file__, 'exec'), optics.__dict__)
