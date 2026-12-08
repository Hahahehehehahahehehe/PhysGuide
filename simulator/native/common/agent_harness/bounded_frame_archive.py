"""Lossless disk-backed legacy frames; never reads or changes physical state."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile


class DiskBackedFrames:
    """The original capture list API, retaining only its last frame in RAM."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.schema = {}
        self.streams = {}
        self.phases = []
        self.count = 0
        self.last = None
        self.saved_count = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if index not in (-1, self.count - 1) or not self.count:
            raise IndexError('Only the original capture/snapshot last-frame access is supported')
        return self.last

    def append(self, frame):
        import numpy as np
        keys = list(frame)
        if self.count and keys != list(self.schema):
            raise ValueError('Native frame fields changed')
        prepared = {}
        for key, value in frame.items():
            if key == 'phase':
                if not isinstance(value, str):
                    raise ValueError('Native phase must be text')
                prepared[key] = value
                continue
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise ValueError('Object arrays are not allowed in native recording')
            spec = dict(shape=list(array.shape), dtype=array.dtype.str)
            if self.count and self.schema[key] != spec:
                raise ValueError('Native frame shape/dtype changed: ' + key)
            prepared[key] = np.ascontiguousarray(array)
        # Validate the whole frame before writing any of its channels.
        if not self.count:
            self.schema = {key: None if key == 'phase' else
                dict(shape=list(np.asarray(value).shape), dtype=np.asarray(value).dtype.str)
                for key, value in frame.items()}
            for i, key in enumerate(keys):
                if key != 'phase':
                    self.streams[key] = (self.directory / (str(i) + '.bin')).open('xb')
        for key, value in prepared.items():
            if key == 'phase':
                self.phases.append(value)
            else:
                self.streams[key].write(value.tobytes(order='C'))
        self.count += 1
        self.last = dict(frame)

    def write_archive(self, target):
        import numpy as np
        target = Path(target)
        if self.saved_count == self.count and target.exists():
            return
        for stream in self.streams.values():
            stream.flush()
        temporary = target.with_name(target.name + '.streaming.tmp')
        started = time.monotonic()
        # ZIP_STORED changes compression only. NPY keys, shapes, dtypes and
        # values remain exactly the original np.stack/np.asarray contract.
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED,
                             allowZip64=True) as archive:
            keys = [key for key in self.schema if key != 'phase'] + ['phase']
            for key in keys:
                self.write_member(archive, key, key)
        temporary.replace(target)
        self.saved_count = self.count
        (self.directory / 'archive-proof.json').write_text(json.dumps(dict(
            protocol='lossless-disk-backed-native-frames-v1', frames=self.count,
            channels=list(self.schema), retained_image_frames_in_RAM=1,
            numpy_stack_of_full_episode=False, archive_compression='stored',
            original_array_values_and_clock_unchanged=True,
            save_wall_s=time.monotonic()-started, archive_bytes=target.stat().st_size,
            physical_steps_added=0), indent=2))

    def close(self):
        for stream in self.streams.values():
            stream.close()

    def write_member(self, archive, field, name):
        import numpy as np
        with archive.open(name + '.npy', 'w', force_zip64=True) as member:
            if field == 'phase':
                np.lib.format.write_array(member, np.asarray(self.phases), allow_pickle=False)
                return
            spec = self.schema[field]
            self.streams[field].flush()
            np.lib.format.write_array_header_2_0(member, dict(
                descr=np.lib.format.dtype_to_descr(np.dtype(spec['dtype'])),
                fortran_order=False, shape=(self.count, *spec['shape'])))
            with Path(self.streams[field].name).open('rb') as source:
                shutil.copyfileobj(source, member, length=1024 * 1024)


def install_optical_spools(task, out):
    """Only replace private evidence lists, before the first recorded frame."""
    for name, pad in task._tactile_manager.tactiles.items():
        adapter = pad.fem_optics
        if adapter.evidence:
            raise ValueError('Private optical evidence already exists before recording setup')
        adapter.evidence = DiskBackedFrames(Path(out)/('optical-spool-'+name))


def write_optical_evidence(task, out):
    """Preserve every original private evidence array without full stacking."""
    import numpy as np
    out = Path(out)
    temporary = out/'optical-evidence-private.streaming.tmp'
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, pad in task._tactile_manager.tactiles.items():
            adapter = pad.fem_optics
            prefix = name+'__'
            for field, value in [('reference_surface_camera_xyz_m',adapter.reference),
                ('reference_sha256',np.asarray(adapter.reference_sha256)),
                ('camera_intrinsic',np.asarray(adapter.marker.camera_intrinsic))]:
                with archive.open(prefix+field+'.npy','w',force_zip64=True) as member:
                    np.lib.format.write_array(member,np.asarray(value),allow_pickle=False)
            if not isinstance(adapter.evidence,DiskBackedFrames):
                raise ValueError('Private optical evidence is not disk backed')
            for field in adapter.evidence.schema:
                adapter.evidence.write_member(archive,field,prefix+field)
    temporary.replace(out/'optical-evidence-private.npz')


def spool_inertia_frames(tree):
    """Narrow recording-only AST patch after the original strategy is removed."""
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    before_finally = [ast.dump(ast.Module(
        body=n.finalbody, type_ignores=[])) for n in run.body if isinstance(n, ast.Try) and n.finalbody]
    assignments = [n for n in run.body if isinstance(n, ast.Assign) and
        ast.unparse(n.targets[0]) == '(frames, trace, stages)']
    if len(assignments) != 1 or ast.unparse(assignments[0].value) != '([], [], {})':
        raise ValueError('Frozen inertia frame initialization changed')
    saves = [n for n in run.body if isinstance(n, ast.FunctionDef) and n.name == 'save']
    if len(saves) != 1:
        raise ValueError('Frozen inertia recording save boundary changed')
    save = saves[0]
    block = next(n for n in save.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'frames')
    expected = ast.parse("""payload = {k: np.stack([f[k] for f in frames]) for k in frames[0] if k != 'phase'}
payload['phase'] = np.asarray([f['phase'] for f in frames])
np.savez_compressed(out / 'sensors.npz', **payload)
save_evidence(task, out)
""").body
    if ast.dump(ast.Module(body=block.body, type_ignores=[])) != ast.dump(ast.Module(body=expected, type_ignores=[])):
        raise ValueError('Frozen inertia payload serialization changed')
    recording_before = hashlib.sha256(ast.dump(ast.Module(body=[assignments[0], save], type_ignores=[])).encode()).hexdigest()
    assignments[0].value.elts[0] = ast.parse("DiskBackedFrames(out / 'recording-spool')", mode='eval').body
    run.body.insert(0, ast.parse('from agent_harness.bounded_frame_archive import DiskBackedFrames, install_optical_spools, write_optical_evidence').body[0])
    run.body.insert(run.body.index(assignments[0])+1,ast.parse('install_optical_spools(task,out)').body[0])
    block.body = ast.parse("frames.write_archive(out / 'sensors.npz')\nwrite_optical_evidence(task, out)").body
    after_finally = [ast.dump(ast.Module(body=n.finalbody, type_ignores=[])) for n in run.body if isinstance(n, ast.Try) and n.finalbody]
    if before_finally != after_finally:
        raise ValueError('Recording overlay changed native finally')
    ast.fix_missing_locations(tree)
    return tree, dict(protocol='lossless-disk-backed-native-frames-v1',
        prior_serialization_AST_sha256=recording_before,
        capture_function_and_physical_finally_preserved=True,
        physical_control_or_task_score_changes=False)
