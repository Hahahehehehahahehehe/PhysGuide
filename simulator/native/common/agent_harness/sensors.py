"""Explicit camera/raw-tactile port; never forwards environment/private state."""
import hashlib
import json
from pathlib import Path


class NativeSensorPort:
    def __init__(self, task, directory,*,preview_max_side=None):
        self.task = task
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index = 0
        if preview_max_side is not None and (type(preview_max_side) is not int or preview_max_side<256):raise ValueError('Invalid Agent preview bound')
        self.preview_max_side=preview_max_side

    def __call__(self):
        import numpy as np
        import torch
        from PIL import Image
        from .camera_calibration import calibrated_image, enable_camera_pose_metadata_updates, refresh_camera_pose_metadata
        task = self.task
        step, native_step = int(task.step_count), int(task.physics_substep_count)
        robot = task._robot_manager.robot
        before = robot.root_physx_view.get_dof_positions().clone()
        enable_camera_pose_metadata_updates(task)
        task.ensure_fresh_observation()
        raw = task._get_observations()
        refresh_camera_pose_metadata(task)
        if int(task.step_count) != step or int(task.physics_substep_count) != native_step:
            raise RuntimeError('Observing sensors advanced physics')
        if not torch.equal(before, robot.root_physx_view.get_dof_positions()):
            raise RuntimeError('Observing sensors changed robot state')
        arrays = {}
        for name, fields in raw['observation'].items():
            if 'rgb' in fields:
                arrays['camera_'+name] = fields['rgb'].detach().cpu().numpy().copy()
        for name, fields in raw.get('tactile', {}).items():
            for kind in ['rgb', 'depth', 'marker']:
                if kind in fields:
                    arrays['tactile_'+name+'_'+kind] = fields[kind].detach().cpu().numpy().copy()
        if not arrays or any(not np.isfinite(x).all() for x in arrays.values()):
            raise RuntimeError('Missing or nonfinite native sensor arrays')
        prefix = f'{self.index:05d}-step-{step:07d}'
        archive = self.directory/(prefix+'.npz')
        if archive.exists():
            raise FileExistsError('Sensor port cannot overwrite an earlier capture')
        np.savez_compressed(archive, control_step=step, native_step=native_step, **arrays)
        images = []
        for name, pixels in arrays.items():
            if not (name.startswith('camera_') or name.endswith('_rgb')):
                continue
            preview = pixels[..., :3]
            if preview.dtype != np.uint8:
                preview = np.clip(preview*(255 if preview.max() <= 1 else 1), 0, 255).astype(np.uint8)
            path = self.directory/(prefix+'-'+name+'.png')
            Image.fromarray(preview).save(path)
            original_sha=hashlib.sha256(path.read_bytes()).hexdigest();original_shape=list(preview.shape)
            if self.preview_max_side and max(preview.shape[:2])>self.preview_max_side:
                picture=Image.fromarray(preview);picture.thumbnail((self.preview_max_side,self.preview_max_side),Image.Resampling.LANCZOS)
                path=self.directory/(prefix+'-'+name+'-agent-preview.png');picture.save(path)
            image = {'name': name, 'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'raw_image_sha256':original_sha,'raw_image_shape':original_shape,
                           'Agent_preview_max_side':self.preview_max_side,'raw_image_retained_on_server':True}
            if name.startswith('camera_'):
                camera = task._camera_manager.cameras[name.removeprefix('camera_')]
                with Image.open(path) as delivered:
                    preview_wh = list(delivered.size)
                image['calibration'] = calibrated_image(camera, name=name,
                    native_wh=[original_shape[1], original_shape[0]], preview_wh=preview_wh,
                    image_sha256=image['sha256'], control_step=step, native_step=native_step)
            images.append(image)
        if (int(task.step_count), int(task.physics_substep_count)) != (step, native_step) or not torch.equal(before, robot.root_physx_view.get_dof_positions()):
            raise RuntimeError('Capturing image calibration changed native clock or robot state')
        result = {'control_step': step, 'native_step': native_step,
                  'archive': str(archive), 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                  'images': images, 'raw_arrays': {n: {'shape': list(a.shape), 'dtype': str(a.dtype)} for n, a in arrays.items()},
                  'physics_advanced': False, 'robot_state_changed': False,
                  'raw_values_preserved_in_archive': True, 'tactile_physical_quality_evaluated': False}
        (self.directory/(prefix+'.json')).write_text(json.dumps(result, indent=2))
        self.index += 1
        return result
