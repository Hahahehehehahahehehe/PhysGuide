"""Read-only live sensor windows on registered native capture clocks.

The Agent executes physical probes through the public atoms. This recorder
only samples sensors. Phase strings describe the actual live probe window;
training phase labels are never copied onto different physical actions.
"""
import hashlib
import json
import math
from pathlib import Path


ARRAY_KEYS=('camera_head','camera_wrist','tactile_left_tactile_rgb',
            'tactile_right_tactile_rgb','tactile_left_tactile_marker',
            'tactile_right_tactile_marker')


def bind_registered_capture_clocks(protocols,grids,dt_s):
    """Bind relative model times to the original physical trial origin.

    In particular, payload mass starts capture at tick6, not trial tick0.
    Neither phase labels nor previously measured teacher states set this clock.
    """
    import copy
    result=copy.deepcopy(protocols)
    if not math.isfinite(dt_s) or dt_s<=0 or abs(grids['control_hz']*dt_s-1)>1e-8:
        raise ValueError('Registered probe control clock differs from the plant')
    for atom,spec in result.items():
        grid=grids['atoms'][atom];steps=grid['capture_control_steps'];offset=grid['first_capture_s']
        if (len(steps)!=24 or len(spec['relative_times_s'])!=24 or any(type(k) is not int or k<0 for k in steps) or
            not math.isfinite(offset) or offset<0 or abs(steps[0]*dt_s-offset)>2e-6 or
            any(abs((k-steps[0])*dt_s-t)>2e-6 for k,t in zip(steps,spec['relative_times_s']))):
            raise ValueError('Registered physical capture origin/grid disagrees with predictor times')
        spec['capture_start_offset_s']=offset
    return result


class SealedProbeRecorder:
    def __init__(self,*,task,protocols,dt_s,state,capture,directory):
        if not math.isfinite(dt_s) or dt_s<=0:raise ValueError('Invalid native control clock')
        self.task=task;self.protocols=protocols;self.dt=dt_s;self.state=state;self.capture=capture
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.required_atoms=tuple(protocols);self.active=None;self.completed=set();self.rows=[]
        self.ticks={}
        for atom,spec in protocols.items():
            times=spec['relative_times_s']
            offset=spec.get('capture_start_offset_s',0.)
            if not math.isfinite(offset) or offset<0 or abs(offset-round(offset/dt_s)*dt_s)>2e-6:
                raise ValueError('Probe capture origin must use the native clock')
            ticks=[round((offset+t)/dt_s) for t in times]
            if (len(ticks)!=24 or abs(times[0])>2e-6 or ticks[0]!=round(offset/dt_s) or len(set(ticks))!=24 or
                    any(b<=a for a,b in zip(ticks,ticks[1:])) or
                    any(not math.isfinite(t) or abs(offset+t-k*dt_s)>2e-6 for t,k in zip(times,ticks))):
                raise ValueError('Probe grid must have 24 distinct actual native-clock samples')
            if spec['protocol']!=task+'__'+atom:raise ValueError('Probe grid belongs to another task')
            self.ticks[atom]=ticks

    def begin(self,atom):
        if atom not in self.required_atoms or self.active is not None or atom in self.completed:
            raise ValueError('Unregistered, active or already sealed probe')
        self.active=atom;self.start=self.state();self.rows=[]
        self.after_native_step()

    def after_native_step(self):
        if self.active is None or len(self.rows)==24:return
        state=self.state();relative=state.control_step-self.start.control_step
        due=self.ticks[self.active][len(self.rows)]
        if relative<due:return
        if relative!=due:raise RuntimeError('Missed a real sensor sample; interpolation is forbidden')
        before=(state.control_step,state.time_s,state.tcp_wxyz,state.gripper_width_m)
        receipt=self.capture();after=self.state()
        if before!=(after.control_step,after.time_s,after.tcp_wxyz,after.gripper_width_m):
            raise RuntimeError('Sensor sampling advanced physics or changed robot state')
        if receipt['control_step']!=state.control_step or receipt.get('physics_advanced') is not False:
            raise RuntimeError('Sensor capture is not bound to the current native observation')
        archive=Path(receipt['archive']).resolve()
        if not archive.is_relative_to(self.directory.resolve()):
            raise ValueError('A live probe cannot substitute another episode sensor archive')
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=receipt['archive_sha256']:
            raise ValueError('Native sensor archive changed')
        self.rows.append(dict(path=archive,sha256=receipt['archive_sha256'],
            control_step=state.control_step,native_step=receipt['native_step'],time_s=state.time_s))

    def seal(self,atom):
        import numpy as np
        if atom!=self.active or len(self.rows)!=24:
            raise ValueError('The complete real 24-frame probe window is required')
        arrays={key:[] for key in ARRAY_KEYS}
        for row in self.rows:
            if hashlib.sha256(row['path'].read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('A captured probe frame changed before sealing')
            with np.load(row['path'],allow_pickle=False) as source:
                for key in ARRAY_KEYS:
                    values=source[key].copy()
                    if not np.isfinite(values).all():raise ValueError('Nonfinite native sensor sample')
                    if key.endswith('_marker') and values.shape!=(2,64,2):
                        raise ValueError('Expected native reference/current 64-point markers')
                    arrays[key].append(values)
        clock=np.asarray([r['time_s'] for r in self.rows],dtype=np.float64)
        relative=clock-clock[0]
        expected=self.protocols[atom]['relative_times_s']
        if (np.diff(clock)<=0).any() or not np.allclose(relative,expected,rtol=0,atol=2e-6):
            raise ValueError('Live input clock differs from registered predictor probe grid')
        if atom not in getattr(self,'phase_recipes',{}) and [r['control_step']-self.start.control_step for r in self.rows]!=self.ticks[atom]:
            raise ValueError('Live captures disagree with the registered trial-start origin')
        phase=np.asarray([r.get('phase','agent_probe_'+atom) for r in self.rows])
        archive=self.directory/(atom+'-sensors.npz')
        if archive.exists():raise FileExistsError('A sealed probe cannot be overwritten')
        np.savez_compressed(archive,time_s=clock,phase=phase,**{k:np.stack(v) for k,v in arrays.items()})
        spec=dict(protocol=self.task+'__'+atom,selected_indices=list(range(24)),
                  relative_times_s=relative.tolist(),selected_phases=phase.tolist())
        result=dict(path=str(archive),spec=spec,sensor_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        (self.directory/(atom+'-seal.json')).write_text(json.dumps(dict(**result,
            sensor_steps=[{k:v for k,v in r.items() if k!='path'} for r in self.rows],
            annotation_source='actual live Agent probe window; training phase labels not substituted',
            physical_probe_equivalence_to_training_not_assumed=True,
            trial_start_control_step=self.start.control_step,
            first_capture_offset_steps=self.rows[0]['control_step']-self.start.control_step,
            input_timing_template=self.protocols[atom]),indent=2))
        self.completed.add(atom);self.active=None;self.rows=[]
        return result


class RecipePhaseProbeRecorder(SealedProbeRecorder):
    """Source-registered20Hz capture + original sensor-only phase selection.

    The recipe owns phase strings. Policy, predictor and object GT cannot
    select them. No fixed exemplar clock, padding or interpolation is used.
    Other atoms retain their registered fixed clocks.
    """
    def __init__(self,*,phase_recipes,**kwargs):
        import copy
        kwargs['protocols']=copy.deepcopy(kwargs['protocols'])
        self.phase_recipes=phase_recipes
        super().__init__(**kwargs)

    def after_native_step(self):
        if self.active not in self.phase_recipes:return super().after_native_step()
        self.capture_recipe()

    def capture_recipe(self,force=False):
        if self.active not in self.phase_recipes:return
        recipe=self.phase_recipes[self.active];state=self.state()
        if not force and not recipe['capture_due']():return
        receipt=self.capture();after=self.state()
        if (state.control_step,state.time_s,state.tcp_wxyz,state.gripper_width_m)!=(after.control_step,after.time_s,after.tcp_wxyz,after.gripper_width_m):
            raise RuntimeError('Source probe observation advanced native physics')
        if receipt['control_step']!=state.control_step or receipt.get('physics_advanced') is not False:
            raise RuntimeError('Source probe capture lacks current native-clock provenance')
        archive=Path(receipt['archive']).resolve()
        if not archive.is_relative_to(self.directory.resolve()) or hashlib.sha256(archive.read_bytes()).hexdigest()!=receipt['archive_sha256']:
            raise ValueError('Source trial cannot substitute another sensor archive')
        row=dict(path=archive,sha256=receipt['archive_sha256'],control_step=state.control_step,
            native_step=receipt['native_step'],time_s=state.time_s,phase=recipe['phase']())
        if self.rows and self.rows[-1]['control_step']==state.control_step:self.rows[-1]=row
        else:self.rows.append(row)

    def seal(self,atom):
        if atom not in self.phase_recipes:return super().seal(atom)
        if self.active!=atom:raise ValueError('No active registered source trial')
        recipe=self.phase_recipes[atom];rows=list(self.rows)
        indices=[int(i) for i in recipe['select']([r['phase'] for r in rows],24)]
        if len(indices)!=24 or len(set(indices))!=24 or any(b<=a for a,b in zip(indices,indices[1:])):
            raise ValueError('Original source selection lacks24 distinct actual samples')
        self.rows=[rows[i] for i in indices];clock=[r['time_s']-self.rows[0]['time_s'] for r in self.rows]
        self.protocols[atom]={**self.protocols[atom],'relative_times_s':clock}
        proof=dict(source_sha256=recipe['source_sha256'],raw_frames=len(rows),selected_raw_indices=indices,
            selected_phases=[r['phase'] for r in self.rows],actual_native_relative_times_s=clock,
            source_registered_selection=True,interpolation=False,padding=False,GT_selection=False,
            original_training_preprocessing_selection=True)
        (self.directory/(atom+'-source-selection.json')).write_text(json.dumps(proof,indent=2))
        return super().seal(atom)
