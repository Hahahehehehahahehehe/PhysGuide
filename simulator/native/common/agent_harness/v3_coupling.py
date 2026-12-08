"""Candidate shared staggered coupling: PhysX, backing refresh, FEM, sensors.

The finite FEM reaction remains delayed until the next PhysX interval. This
changes scheduling, not physical state, material, force conversion or cadence.
Installation is explicit until native component qualification is complete.
"""
import json


def install(task, output):
    import numpy as np
    from uipc import builtin, view
    if getattr(task, '_v3_coupling_installed', False):
        raise RuntimeError('Coupling already installed')
    sim, fem = task.sim, task.uipc_sim
    original_step, original_fem = sim.step, fem.step
    clock = getattr(task, 'phase_clock', None)
    original_clock = clock.after_step if clock is not None else None
    pending = []
    checks = []
    executing = False
    callback = sim.physics_callback_exists('uicp_step')
    explicit = bool(getattr(task, '_softgel_explicit_fem', False))
    if not callback and not explicit:
        raise RuntimeError('No declared native FEM step owner')

    def defer(dt=0):
        if not executing:
            return original_fem(dt)
        pending.append(dt)
        if len(pending)>1:
            raise RuntimeError('Multiple FEM requests in one PhysX interval')

    def defer_clock(*a, **kw):
        if not executing:
            return original_clock(*a, **kw)
        checks.append((a, kw))

    def step(*a, **kw):
        nonlocal executing
        if executing:
            raise RuntimeError('Nested native physics step')
        pending.clear(); checks.clear()
        frame = int(fem.world.frame())
        executing = True
        try:
            result = original_step(*a, **kw)
            if len(pending)!=1:
                raise RuntimeError('Missing native FEM request after PhysX interval')
            # Only prescribed backing targets are refreshed. Never write FEM
            # vertices, robot q/v, rest shape or any task object state.
            pads = {}
            for name, pad in task._tactile_manager.tactiles.items():
                attachment = pad.attachment
                geo = pad.gelpad.geo_slot_list[0].geometry()
                ids = np.asarray(attachment.attachment_points_idx,dtype=int)
                old = np.asarray(geo.vertices().find(builtin.aim_position).view()).reshape(-1,3)[ids].copy()
                aim = np.asarray(attachment._compute_aim_positions()).copy()
                attachment.aim_positions = aim
                view(geo.vertices().find(builtin.aim_position))[ids] = aim.reshape(-1,3,1)
                pads[name] = dict(backing_target_refresh_m=float(np.linalg.norm(aim.reshape(-1,3)-old,axis=1).max()),
                    native_attachment_pose=attachment.obj_pose.detach().cpu().tolist())
            original_fem(pending[0])
            advanced = int(fem.world.frame())-frame
            if advanced not in (0,1):
                raise RuntimeError('Unexpected native FEM clock advance')
            for args, kwargs in checks:
                original_clock(*args, **kwargs)
            with (output/'common-coupling-steps.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(control_step=int(task.step_count),native_frame=int(fem.world.frame()),
                    FEM_frames_advanced=advanced,requested_dt_s=pending[0],pads=pads,
                    order='PhysX -> native backing targets -> FEM -> task sensors',
                    physical_state_overwritten=False))+'\n')
            return result
        finally:
            executing = False

    fem.step = defer
    if callback:
        sim.remove_physics_callback('uicp_step')
        sim.add_physics_callback('uicp_step', defer)
    if clock is not None:
        clock.after_step = defer_clock
    sim.step = step
    task._v3_coupling_installed = True
