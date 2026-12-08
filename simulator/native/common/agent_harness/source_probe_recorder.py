"""Seal only this scene's original sensor capture, including reset baseline.

The original capture/save callbacks own the camera clock. Baseline samples
already produced during this same reset remain real observations; they are
neither recaptured at a later pose nor relabeled from a training episode.
"""
import hashlib
import json
from pathlib import Path
from .probe_recorder import ARRAY_KEYS


def bind_source_capture_clock(task,hz,*,expected_cadence_sha256):
    """Restore the registered source stream after the N0 recorder wrapper.

    Its separate next_capture/30Hz schedule is neither reset nor disabled.
    No step, force, optical reference or sensor value is changed here.
    """
    import inspect
    from sim.cadence import CaptureClock
    source=Path(inspect.getsourcefile(CaptureClock))
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected_cadence_sha256:
        raise ValueError('Registered native source capture clock changed')
    task.enable_capture_cadence(hz)
    native=getattr(task,'_main8_canonical_recorder',None)
    before=getattr(native,'next_capture',None)
    dt=float(task.physics_dt*task.cfg.decimation)
    task.capture_clock=CaptureClock(dt,hz,task.step_count)
    task.physical_state_step=task.step_count;task.regular_capture_step=None
    assert getattr(native,'next_capture',None)==before,'Source clock changed the independent N0 clock'
    evidence=dict(control_step=int(task.step_count),source_hz=float(task.capture_clock.hz),source_dt_s=dt,
        independent_N0_next_capture=before,native_clock_sha256=expected_cadence_sha256,physical_steps_advanced=0)
    history=getattr(task,'_registered_source_capture_clocks',None)
    if history is None:history=[];task._registered_source_capture_clocks=history
    history.append(evidence)
    return evidence


def registered_grid_selector(spec,*,first_capture_s):
    """Select existing real frames on the checkpoint's registered grid.

    Legacy farthest-point selectors have floating-point tie breaks that
    change under a scene-time offset. This deployment grid is frozen before
    an episode; it never depends on GT, success or measured image content.
    """
    import numpy as np
    required=np.asarray(spec['relative_times_s'],dtype=float)+first_capture_s
    phases=list(spec['selected_phases'])
    if required.shape!=(24,) or len(phases)!=24 or (np.diff(required)<=0).any():
        raise ValueError('A checkpoint fixed grid needs24 ordered native observations')
    def select(actual_phases,actual_times,frames):
        if frames!=24:raise ValueError('Frozen model frame count changed')
        times=np.asarray(actual_times,dtype=float);selected=[]
        for target,phase in zip(required,phases):
            ids=np.flatnonzero(abs(times-target)<2e-6)
            if len(ids)!=1:raise ValueError('Missing actual frame on registered physical trial grid')
            index=int(ids[0])
            if str(actual_phases[index])!=phase:raise ValueError('Actual physical phase differs on registered model grid')
            selected.append(index)
        return selected
    return select


class SourceProbeRecorder:
    def __init__(self,*,task,atom,state,archive,save,selector,directory,source_sha256,strict_trial_start=False,expected_initial_capture_s=None):
        self.task=task;self.required_atoms=(atom,);self.atom=atom;self.state=state
        self.archive=Path(archive);self.save=save;self.selector=selector
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        if not self.archive.resolve().is_relative_to(self.directory.parent.resolve()):
            raise ValueError('Original sensor archive must belong to this new live scene')
        self.active=None;self.source_sha256=source_sha256
        self.strict_trial_start=strict_trial_start
        self.expected_initial_capture_s=expected_initial_capture_s
        self.protocols={atom:dict(protocol=task+'__'+atom,selection='original frozen sensor-only phase/time selector')}

    def begin(self,atom):
        if atom!=self.atom or self.active is not None:raise ValueError('Unregistered or repeated source trial')
        self.active=atom;self.start=self.state()

    def after_native_step(self):pass  # The original source capture owns this clock.

    def seal(self,atom):
        import numpy as np
        if atom!=self.active:raise ValueError('No complete active source trial')
        self.save();after=self.state()
        path=self.directory/(atom+'-sensors.npz')
        if path.exists():raise FileExistsError('An original live sensor window is immutable')
        digest=hashlib.sha256(self.archive.read_bytes()).hexdigest()
        with np.load(self.archive,allow_pickle=False) as source:
            if not set(ARRAY_KEYS)|{'phase','time_s'}<=set(source.files):raise ValueError('Original live sensor modalities missing')
            phases=source['phase'].astype(str);times=source['time_s'].astype(float)
            if len(times)!=len(phases) or not np.isfinite(times).all() or (np.diff(times)<0).any():
                raise ValueError('Original physical sensor clock runs backwards')
            # Original force-save callbacks may append a second observation
            # at the same completed interval. Retain the archive unchanged;
            # admit only the first actual observation for that native step.
            duplicate=np.r_[False,np.diff(times)==0]
            if duplicate.any() and ('step' not in source or (source['step'][1:][duplicate[1:]]!=source['step'][:-1][duplicate[1:]]).any()):
                raise ValueError('Equal sensor timestamps refer to different physical intervals')
            eligible=~duplicate
            if self.strict_trial_start:eligible&=source['step']>self.start.control_step
            candidates=np.flatnonzero(eligible)
            selector_times=times[candidates];selector_origin=0.
            if self.expected_initial_capture_s is not None and (not len(candidates) or abs(selector_times[0]-self.expected_initial_capture_s)>2e-6):
                raise ValueError('First actual source observation differs from the checkpoint acquisition origin')
            if self.strict_trial_start:
                if not len(candidates):raise ValueError('No actual observations after the registered trial origin')
                intervals=after.control_step-self.start.control_step
                if intervals<=0:raise ValueError('A registered trial must advance real physics')
                dt=(after.time_s-self.start.time_s)/intervals
                selector_origin=float(selector_times[0]-(source['step'][candidates[0]]-self.start.control_step)*dt)
                # A physical trial can start long after scene reset. The
                # source selector's baseline deadline is trial relative;
                # retain every original timestamp in the sealed archive.
                selector_times=selector_times-selector_origin
            logical=np.asarray(self.selector(phases[candidates],selector_times,24),dtype=int)
            indices=candidates[logical]
            if indices.shape!=(24,) or (np.diff(indices)<=0).any() or indices[0]<0 or indices[-1]>=len(times):
                raise ValueError('Frozen selector must retain24 distinct original observations')
            values={k:source[k][indices].copy() for k in ARRAY_KEYS}
            if any(not np.isfinite(v).all() for v in values.values()):raise ValueError('Nonfinite original sensor window')
            selected_times=times[indices];selected_phases=phases[indices]
            steps=source['step'][indices].astype(int).tolist() if 'step' in source else None
            if steps is not None and (any(b<=a for a,b in zip(steps,steps[1:])) or steps[-1]>after.control_step):
                raise ValueError('Original observations are not from this completed native prefix')
        np.savez_compressed(path,time_s=selected_times,phase=selected_phases,**values)
        spec=dict(protocol=self.task+'__'+atom,selected_indices=list(range(24)),
            relative_times_s=(selected_times-selected_times[0]).tolist(),selected_phases=selected_phases.tolist())
        result=dict(path=str(path),spec=spec,sensor_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        proof=dict(**result,original_archive_sha256=digest,original_selected_indices=indices.tolist(),
            original_capture_source_sha256=self.source_sha256,selected_control_steps=steps,
            trial_command_start_control_step=self.start.control_step,trial_command_end_control_step=after.control_step,
            selector_clock_origin_s=selector_origin,original_sensor_timestamps_unchanged=True,
            repeated_same_native_interval_events_excluded=int(duplicate.sum()),
            actual_same_reset_baseline_preserved=True,observations_replayed=False,interpolation=False,padding=False,
            GT_selection=False,training_episode_or_teacher_archive_read=False)
        (self.directory/(atom+'-seal.json')).write_text(json.dumps(proof,indent=2))
        self.active=None;return result
