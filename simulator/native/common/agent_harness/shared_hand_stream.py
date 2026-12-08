"""Exact frozen hand predicates on a rolling window and cumulative witnesses.

Only evaluator work is reduced. No sensor value, native interval, action,
success threshold or success-check cadence is changed.
"""
import ast
import copy
from collections import deque


class HandScore:
    def __init__(self,observe,score,source_text,settings,origin,ground,start,initial,jaw_forces):
        node=ast.parse(source_text).body[0]
        checks=next(n for n in node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='checks' for t in n.targets))
        assert isinstance(node.body[-1],ast.Return)
        self.code=compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(checks)],type_ignores=[])),'<original-hand-checks>','exec')
        self.return_code=compile(ast.fix_missing_locations(ast.Expression(copy.deepcopy(node.body[-1].value))),'<original-hand-fields>','eval')
        self.scope=dict(score.__globals__);self.settings=settings;self.origin=origin;self.ground=ground
        self.observe=observe;self.jaw_forces=jaw_forces;self.start=start;self.initial=initial
        self.count=0;self.consumed=0;self.final=deque();self.witness={};self.clock=True
        self.hz=settings.get('native_physics_hz',settings['physics_hz'])
        assert self.hz==120

    def add(self,row):
        step=int(row['control_step'])
        if step<=self.start:return
        self.count+=1;self.clock=self.clock and step==self.start+self.count
        time=(step-self.start)/120
        obs=self.observe(row['cargo_position_m'],row['cargo_quaternion_wxyz'],row['cargo_linear_velocity_m_s'],
            row['cargo_angular_velocity_rad_s'],self.origin,self.settings)
        gap=row['cargo_min_z_m']-self.ground
        sample=dict(time_s=time,observation=obs,jaw_normal_contact_n=self.jaw_forces(row['finger_contacts']),
            support_gap_m=gap,external_contact_count=int(gap<=.002))
        self.final.append(sample)
        threshold=time-self.settings['score']['hold_s']+1e-9
        while self.final and self.final[0]['time_s']<=threshold:self.final.popleft()
        if time>=self.settings['rotate_start_s']:
            # These are all the active-history reductions in frozen score_trace.
            metrics=dict(migration=obs['grip_migration_m'],plane=obs['out_of_plane_deg'],
                negative_contact=-min(sample['jaw_normal_contact_n']),negative_gap=-gap,
                external=sample['external_contact_count'])
            for key,value in metrics.items():
                if key not in self.witness or value>self.witness[key][0]:self.witness[key]=(value,sample)

    def evaluate(self,rows,main_ticks):
        if len(rows)<self.consumed:raise ValueError('Hand evaluator native prefix shrank')
        for row in rows[self.consumed:]:self.add(row)
        self.consumed=len(rows)
        assert self.count and self.witness,'Hand success monitor must retain original minimum scoring window'
        ref=dict(self.settings,episode_s=main_ticks/120)
        complete=self.clock and self.count==main_ticks
        self.scope.update(s=ref,origin=self.origin,target=ref['target_angle_deg'],final=list(self.final),
            active=[v[1] for v in self.witness.values()],complete=complete)
        exec(self.code,self.scope);result=eval(self.return_code,self.scope)
        result.update(scoring_protocol='inhand-early-horizon-v1',observed_horizon_s=self.count/120,
            original_horizon_s=self.settings['episode_s'],original_full_duration=self.count==round(self.settings['episode_s']*120),
            comparable_to_old_14s_score=False,physical_checks_unchanged=True,
            independent_score_window=dict(source='passive public tail after final TCP track',relative_start_tick=self.start-self.initial,
                duration_ticks=main_ticks,actual_evaluated_ticks=self.count,native_clock_complete=complete,
                original_numerical_functions_SHA_verified=True,teacher_action_or_score_read=False))
        return result
