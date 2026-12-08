"""Environment-only original physical goal monitors, never control policies.

Read completed native rows, preserve numerical scores and original horizons,
and latch terminal success without another physics step or model decision.
No object state or private physical property is returned to the Agent.
"""
import json
from pathlib import Path


class NativeTraceTail:
    def __init__(self,path,flush):
        self.path=Path(path);self.flush=flush;self.offset=0;self.rows=[]

    def read(self):
        self.flush()
        with self.path.open() as stream:
            stream.seek(self.offset)
            for line in stream:
                row=json.loads(line)
                step=row.get('control_step',row.get('physics_substep'))
                prior=self.rows[-1].get('control_step',self.rows[-1].get('physics_substep')) if self.rows else None
                if prior is not None and step!=prior+1:
                    raise RuntimeError('Environment scorer native clock discontinuity')
                self.rows.append(row)
            self.offset=stream.tell()
        return self.rows

    def read_new(self):
        first=len(self.rows)
        self.read()
        return self.rows[first:]


class PayloadSuccess:
    def __init__(self,task,out,*,source,source_sha256,dt):
        from .payload_score import scoring_functions
        self.task=task;self.out=Path(out);self.dt=dt;self.source=source;self.sha=source_sha256
        self.functions=scoring_functions(source,source_sha256)
        self.tail=NativeTraceTail(self.out/'physics-trace-private.jsonl',task.physics_file.flush)
        self.last_check=None;self.valid_windows=0

    def __call__(self,session):
        from .payload_score import evaluate
        rows=self.tail.read();start=session.main_start.control_step
        free=[r for r in rows if r['control_step']>start and not r['latch_enabled']]
        if not free:return None
        ticks=len(free);period=round(.25/self.dt)
        maximum=round(self.task.settings['episode_s']/self.dt)
        if ticks>maximum:
            return dict(success=False,terminated=True,termination_reason='task_window_exhausted',
                protocol='original-payload-free-window-v1',original_horizon_s=self.task.settings['episode_s'])
        # Exact original worker cadence: >=3s, every .25s, three valid windows.
        if ticks<round(3./self.dt) or ticks%period or self.last_check==ticks:return None
        self.last_check=ticks
        score=evaluate(rows,self.task.settings,self.task.origin,source=self.source,source_sha256=self.sha,functions=self.functions)
        self.valid_windows=self.valid_windows+1 if score['success'] else 0
        if self.valid_windows<3:
            if ticks==maximum:
                return dict(success=False,terminated=True,termination_reason='task_window_exhausted',
                    protocol='original-payload-free-window-v1',original_horizon_s=self.task.settings['episode_s'])
            return None
        score.update(original_success_windows=self.valid_windows,original_check_period_s=.25,
            original_minimum_free_window_s=3.5,environment_termination_control_step=free[-1]['control_step'])
        (self.out/'environment-success-private.json').write_text(json.dumps(score,indent=2))
        return dict(success=True,protocol='original-payload-three-valid-windows-v1',
            original_scoring_source_sha256=self.sha,no_additional_physics=True)


class InhandSuccess:
    def __init__(self,task,out,*,source,source_hashes,settings,initial_step,dt):
        from .inhand_score import scoring_functions
        self.task=task;self.out=Path(out);self.dt=dt;self.source=source;self.hashes=source_hashes
        self.settings=settings;self.initial=initial_step;self.functions=scoring_functions(source,source_hashes)
        self.last_checked_step=None
        self.tail=NativeTraceTail(self.out/'physics-trace-private.jsonl',task.physics_file.flush)

    def __call__(self,session):
        from .inhand_score import evaluate
        start=session.main_start.control_step;ticks=self.task.step_count-start
        if self.last_checked_step==self.task.step_count:return None
        self.last_checked_step=self.task.step_count
        minimum=round((self.settings['rotate_start_s']+self.settings['score']['hold_s'])/self.dt)
        if not minimum<=ticks<=round(self.settings['episode_s']/self.dt):return None
        rows=self.tail.read()
        score=evaluate(rows,initial_step=self.initial,main_start_tick=start-self.initial,main_ticks=ticks,
            origin=list(session.main_start.tcp_wxyz[:3]),settings=self.settings,
            ground_height=float(self.task.cfg.uipc_sim.ground_height),source=self.source,
            source_hashes=self.hashes,functions=self.functions)
        if not score['success']:return None
        score['environment_termination_control_step']=self.task.step_count
        (self.out/'environment-success-private.json').write_text(json.dumps(score,indent=2))
        return dict(success=True,protocol='original-inhand-early-horizon-v1',
            original_scoring_source_sha256=self.hashes['inhand_pivot/model.py'],no_additional_physics=True)


class IndustrialSuccess:
    """Exact original numerical scorer with an in-memory read-only IO port."""
    def __init__(self,task,out,*,source,source_sha256):
        import ast
        import hashlib
        import numpy as np
        from types import SimpleNamespace
        raw=(Path(source)/'industrial_transfer/arm_worker.py').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=source_sha256:raise ValueError('Industrial numerical scoring source changed')
        tree=ast.parse(raw);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='analyze_trace']
        if len(nodes)!=1:raise ValueError('Missing original industrial numerical scorer')
        self.rows=[];self.task=task;self.out=Path(out);self.sha=source_sha256;self.phase=None;self.released=False;self.retreated=False
        self.last_step=None;self.action_key=None
        self.tail=NativeTraceTail(self.out/'physics-trace.jsonl',task.physics_file.flush)
        # Original function is compiled unchanged. Only Path.read_text supplies
        # native measurements with evaluator-only public-intent phase labels.
        scope=dict(json=json,np=np,Path=lambda _:SimpleNamespace(read_text=lambda:'\n'.join(json.dumps(r) for r in self.rows)))
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'environment-original-industrial-score.py','exec'),scope)
        self.score=scope['analyze_trace']

    def __call__(self,session):
        rows=self.tail.read();start=session.main_start.control_step
        mode={.625:'push',2.:'lift'}.get(session.main_force_choice_n)
        if mode is None:return None
        context=getattr(session.harness,'active_intent',None)
        key=(context['action_id'],context['action_index']) if context else None
        if key!=self.action_key and context:
            self.action_key=key;atom=context['atom'];kind=atom['action']
            if self.phase is None:self.phase=mode+'_grasp'
            if 'gripper_width_m' in atom:self.released=True;self.phase='intentional_release'
            if kind=='TRACK_TCP':
                target=atom.get('target_tcp_wxyz');delta=atom.get('delta_position_m')
                if delta is None:delta=[a-b for a,b in zip(target[:3],context['start_state'].tcp_wxyz[:3])]
                if self.released:self.phase='retreat';self.retreated=True
                elif mode=='push':self.phase='push_transfer'
                elif delta[2]>1e-8:self.phase='lift_raise'
                elif delta[2]<-1e-8:self.phase='lift_lower'
                else:self.phase='lift_transfer'
            elif self.retreated:self.phase='rest'
        for row in rows:
            step=row.get('control_step',row.get('physics_substep'))
            if step<=start or (self.last_step is not None and step<=self.last_step):continue
            self.rows.append(dict(row,phase=self.phase or mode+'_grasp'));self.last_step=step
        if not self.rows or self.phase not in {'retreat','rest'}:return None
        score=self.score('native-read-only',self.task.settings,float(self.task.cfg.uipc_sim.ground_height))
        if not score['success']:return None
        score['environment_termination_control_step']=self.last_step
        (self.out/'environment-success-private.json').write_text(json.dumps(score,indent=2))
        return dict(success=True,protocol='original-industrial-rest-v1',original_scoring_source_sha256=self.sha,no_additional_physics=True)
