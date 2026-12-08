"""Snapshot the same completed native probe before main; never select frames here."""
import hashlib,json,os,shutil
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def snapshot_raw_probe(directory,compact):
 from .stage_priority_predictor import SENSOR_KEYS,exclusive_json
 import numpy as np
 root=Path(directory).resolve(strict=True);source=root/'sensors.npz';seal_path=root/'live-probes/inertia-seal.json'
 seal=json.loads(seal_path.read_bytes());original=Path(compact['path']).resolve(strict=True)
 if not original.is_relative_to(root) or original.is_symlink() or sha(original)!=compact['sensor_sha256'] or compact['sensor_sha256']!=seal['sensor_sha256']:
  raise ValueError('Original compact probe receipt changed')
 before=source.stat()
 if source.is_symlink() or sha(source)!=seal['original_archive_sha256']:
  raise ValueError('Full same-scene probe differs from its completed seal')
 with np.load(source,allow_pickle=False) as a:
  if not SENSOR_KEYS<=set(a.files) or len(a['time_s'])<=24:
   raise ValueError('The estimator requires the full native probe recording')
  if 'step' not in a or int(a['step'][-1])>seal['trial_command_end_control_step']:
   raise ValueError('Main or unsealed samples entered the probe input')
  values={k:a[k].copy() for k in SENSOR_KEYS}
  with np.load(original,allow_pickle=False) as b:
   if not all(np.array_equal(values[k][seal['original_selected_indices']],b[k]) for k in SENSOR_KEYS):
    raise ValueError('Original compact and raw sensor bytes disagree')
 after=source.stat()
 if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):raise ValueError('Probe archive changed during snapshot')
 path=root/'live-probes/inertia-probe-raw.npz'
 with path.open('xb') as f:np.savez_compressed(f,**values);f.flush();os.fsync(f.fileno())
 result=dict(path=str(path),sensor_sha256=sha(path))
 exclusive_json(path.with_suffix('.json'),dict(**result,source_frames=len(values['time_s']),original_archive_sha256=seal['original_archive_sha256'],raw_sensor_values_unchanged=True,selection='estimator selects frames from the recorded probe',physical_actions_added=0,GT_fields_supplied=False))
 return result
