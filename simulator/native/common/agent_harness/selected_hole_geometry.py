"""Explicit privileged benchmark aid: align the Agent-selected hole in XY.

This is not a vision estimate or a task policy. Only current bottom geometry
is read; every movement uses ordinary public Cartesian intents and IK.
"""
from dataclasses import dataclass
import hashlib
import math
import time

PROTOCOL = 'youngs-selected-hole-geometry-v1'


class AlignmentRefused(ValueError):
    """Safe call precondition failure, not a corrupted physical measurement."""


@dataclass(frozen=True)
class BottomGeometry:
    center_xy_m: tuple
    minimum_z_m: float
    sample_control_step: int
    maximum_z_m: float | None = None

    def __post_init__(self):
        if (len(self.center_xy_m)!=2 or not all(math.isfinite(x) for x in (*self.center_xy_m,self.minimum_z_m))
                or type(self.sample_control_step) is not int or self.sample_control_step<0):
            raise ValueError('Invalid bottom geometry sample')
        if self.maximum_z_m is not None and (not math.isfinite(self.maximum_z_m) or self.maximum_z_m<self.minimum_z_m):
            raise ValueError('Invalid whole-bottom geometry extent')


@dataclass(frozen=True)
class AlignmentLimits:
    center_tolerance_m: float = .00005
    minimum_free_clearance_m: float = .002
    maximum_initial_error_m: float = .020
    maximum_increment_m: float = .002
    reference_speed_m_s: float = .004
    minimum_chunk_s: float = .20
    maximum_chunks: int = 12
    maximum_sim_s: float = 6.
    maximum_wall_s: float = 180.

    def __post_init__(self):
        from dataclasses import asdict
        if (type(self.maximum_chunks) is not int or self.maximum_chunks<1
                or any(not math.isfinite(v) or v<=0 for v in asdict(self).values())
                or not self.center_tolerance_m<self.maximum_increment_m<=self.maximum_initial_error_m
                or self.minimum_chunk_s>self.maximum_sim_s):
            raise ValueError('Invalid fixed alignment limits')


class SelectedHoleAlignment:
    def __init__(self, *, holes, mouth_z_m, measure, limits=None, clock=time.monotonic):
        self.holes={h['hole_id']:tuple(h['center_world_xy_m']) for h in holes}
        if not self.holes or any(len(p)!=2 or not all(math.isfinite(x) for x in p) for p in self.holes.values()):
            raise ValueError('Missing registered public hole centres')
        self.mouth_z_m=float(mouth_z_m)
        if not math.isfinite(self.mouth_z_m):raise ValueError('Invalid public mouth height')
        self.measure=measure;self.limits=limits or AlignmentLimits();self.clock=clock

    def catalog(self):
        from dataclasses import asdict
        return dict(protocol=PROTOCOL,condition='privileged_bottom_geometry_XY_assistance',
            privileged_geometry=True,vision_estimate=False,available_hole_ids=list(self.holes),
            Agent_selects_hole=True,automatic_hole_recommendation=False,
            changes_only_TCP_XY=True,changes_force_or_orientation_or_height=False,
            fit_or_insertion_or_task_success_not_guaranteed=True,limits=asdict(self.limits))

    def run(self, *, hole_id, action_id, read, execute, dt, terminal, measure=None):
        if hole_id not in self.holes:raise ValueError('Agent must name a registered public hole')
        target=self.holes[hole_id];cfg=self.limits;started=self.clock();initial=read()
        before=None;last=None;chunks=[];reason='chunk_budget_exhausted'
        tag=hashlib.sha256(action_id.encode()).hexdigest()[:20];measure=measure or self.measure
        for index in range(cfg.maximum_chunks+1):
            if terminal():reason='environment_terminated';break
            state=read()
            try:sample=measure()
            except (ValueError,TypeError) as error:raise RuntimeError('Invalid privileged geometry measurement') from error
            after=read()
            if after!=state:raise RuntimeError('Geometry measurement changed robot state or clock')
            if type(sample) is not BottomGeometry:raise RuntimeError('Registered bottom geometry sample required')
            if not 0<=state.control_step-sample.sample_control_step<=1:
                raise RuntimeError('Stale or future bottom geometry sample')
            error=tuple(t-p for t,p in zip(target,sample.center_xy_m));distance=math.hypot(*error)
            last=dict(control_step=state.control_step,geometry_sample_control_step=sample.sample_control_step,center_error_m=distance)
            if before is None:before=distance
            # No tangential correction at/inside contact. The Agent retracts
            # and chooses force/shape itself; this helper never chooses either.
            if sample.minimum_z_m < self.mouth_z_m+cfg.minimum_free_clearance_m:
                raise AlignmentRefused('Alignment requires the whole bottom at least2mm above the mouth; retract using ordinary atoms')
            if distance>cfg.maximum_initial_error_m:
                raise AlignmentRefused('Coarse-position above the selected hole before requesting fine alignment')
            if distance<=cfg.center_tolerance_m:reason='center_tolerance_reached';break
            if index==cfg.maximum_chunks:break
            if self.clock()-started>=cfg.maximum_wall_s:reason='assistance_wall_budget_exhausted';break
            length=min(distance,cfg.maximum_increment_m)
            delta=[length*e/distance for e in error]+[0.]
            # Even robot ticks preserve the native60/120Hz clock pairing.
            ticks=2*math.ceil(max(cfg.minimum_chunk_s,length/cfg.reference_speed_m_s)/dt/2)
            if (state.control_step-initial.control_step+ticks)*dt>cfg.maximum_sim_s+1e-9:
                reason='assistance_physics_budget_exhausted';break
            atom=dict(action='TRACK_TCP',delta_position_m=delta,delta_rotation_rad=[0.,0.,0.],
                      frame='world',duration_s=ticks*dt)
            # No width/force command, task method, joint reference or state write.
            result=execute('geometry-'+tag+'-'+str(index),atom)
            current=read()
            chunks.append(dict(action_id='geometry-'+tag+'-'+str(index),first_control_step=state.control_step,
                last_control_step=current.control_step,requested_translation_m=length))
            if result.get('failed') or result.get('terminated') or terminal():reason='environment_terminated';break
        return dict(protocol=self.catalog()['protocol'],privileged_geometry=True,hole_id=hole_id,
            aligned=reason=='center_tolerance_reached',stop_reason=reason,
            center_error_before_m=before,measurement=last,center_tolerance_m=cfg.center_tolerance_m,
            control_steps=read().control_step-initial.control_step,internal_chunks=chunks,
            wall_s=self.clock()-started,wall_includes_public_atoms_and_observations=True,
            force_command_changed=False,requested_Z_change_m=0.,requested_rotation_rad=0.,
            actual_future_alignment_not_guaranteed_after_force_or_motion=True,
            alignment_is_not_task_success=True)


def native_bottom_geometry(fixture):
    """The sole privileged port: current original-bottom vertices, read only.

    Height is used only to reject contact corrections. No E, material class,
    design family, fitting contour, selected-hole strategy or policy is read.
    """
    points=fixture.positions('cylinder')[fixture.bottom_ids]
    center=points[:,:2].mean(axis=0)
    task=fixture.task
    return BottomGeometry(tuple(float(x) for x in center),float(points[:,2].min()),
        int(task.step_count)-int(getattr(task,'_multirate_pending',0)),float(points[:,2].max()))
