"""Hand engineering: exclude gel/ground contact and qualify initial optics.

No task control policy, native state writer, drive tuning or scorer lives here.
The original object/gel and object/table contact models remain byte-for-byte
equivalent. The startup wait precedes Ready and the Agent's original baseline.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

WARM_STEPS = 30  # .25 s at the unchanged native 120 Hz, before Ready.
UNLOADED_LIMIT_N = .05  # Same contact gate as capture_n0_baseline.
QUIET_STEPS = 12
MAX_SURFACE_DELTA_M = 1e-5  # Initialization qualification, not a control gain.


def model_readback(model):
    return dict(friction=float(model.friction_rate()), resistance=float(model.resistance()),
                enabled=bool(model.is_enabled()), config=model.config())


def disable_gel_ground(task, tab, cargo, pad):
    """Change one symmetric contact-table entry; verify every other entry."""
    ground = tab.default_element()
    if cargo.name() != 'pivot_probe_bar' or pad.name() != 'pivot_probe_pad':
        raise RuntimeError('Unexpected hand contact elements')
    if tab.element_count() != 5 or (cargo.id(),pad.id(),ground.id()) != (3,4,0):
        raise RuntimeError('Unreviewed FEM contact-table scope')
    count = tab.element_count()
    before = {(a,b): model_readback(tab.at(a,b)) for a in range(count) for b in range(a,count)}
    key = tuple(sorted((int(pad.id()), int(ground.id()))))
    old = before[key]
    tab.insert(pad, ground, old['friction'], old['resistance'], False, old['config'])
    after = {(a,b): model_readback(tab.at(a,b)) for a in range(count) for b in range(a,count)}
    assert after[key] == dict(old, enabled=False)
    assert all(after[k] == v for k,v in before.items() if k != key)
    assert after[tuple(sorted((cargo.id(),pad.id())))]['enabled']
    assert after[tuple(sorted((cargo.id(),ground.id())))]['enabled']
    proof = dict(disabled_pair=key, pad_element=pad.name(), ground_element=ground.name(),
        models=[dict(pair=k,before=before[k],after=after[k]) for k in before],
        all_other_contact_models_unchanged=True, object_gel_contact_enabled=True,
        object_table_contact_enabled=True, global_contact_disabled=False,
        materials_solver_drives_scoring_changed=False, applied_before_world_initialization=True)
    task._inhand_fem_ground_exclusion = proof
    out = Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    (out/'FEM-gel-table-contact-exclusion.json').write_text(json.dumps(proof,indent=2))


def qualified_contact_ids(cargo_id,pad_ids):
    # The frozen subclass retags the parent scene's elements 1/2 to 3/4.
    # Filtering the earlier, now-unused parent gel element would do nothing.
    if int(cargo_id)!=3 or list(map(int,pad_ids))!=[4,4]:
        raise RuntimeError('Unexpected active hand FEM contact bindings')
    return 3,4


def qualify_window(rows):
    if len(rows)<QUIET_STEPS:
        raise RuntimeError('Incomplete unloaded optical startup window')
    tail=rows[-QUIET_STEPS:]
    if not all(len(r['contact_norm_n'])==2 and np.isfinite(r['contact_norm_n']).all()
               and max(r['contact_norm_n'])<=UNLOADED_LIMIT_N for r in tail):
        raise RuntimeError('Initial tactile reference is loaded; refuse Agent admission')
    if not all(np.isfinite(r['surface_delta_m']) and r['surface_delta_m']<=MAX_SURFACE_DELTA_M for r in tail):
        raise RuntimeError('Initial tactile surface has not settled; refuse Agent admission')


def qualify_initial_baseline(backend):
    task=backend.task
    if getattr(task,'_initial_unloaded_optics_qualified',False):
        return
    if not getattr(task,'_inhand_fem_ground_exclusion',None):
        raise RuntimeError('Missing exact FEM gel/table contact exclusion')
    out=Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    start=backend.read().control_step
    drive=backend.drive_snapshot()
    target_before=backend.robot.data.joint_pos_target.detach().cpu().numpy().copy()
    pads=task._tactile_manager.tactiles
    if len(pads)!=2 or not all(hasattr(p,'fem_optics') for p in pads.values()):
        raise RuntimeError('Missing bilateral original FEM optical adapters')
    samples=[]; previous={}
    for _ in range(WARM_STEPS):
        # Original common backend and fixed existing references only. No
        # opening/closing/search/lift command, force target or state reset.
        backend.step()
        task.ensure_fresh_observation()
        surface={name:pad.sensor.marker_motion_simulator.marker_motion_sim.get_surface_vertices_camera().detach().cpu().numpy().copy()
                 for name,pad in pads.items()}
        delta=max(float(np.linalg.norm(v-previous[name],axis=1).max()) for name,v in surface.items()) if previous else 0.
        samples.append(dict(step=backend.read().control_step,
            contact_norm_n=[float(r['contact_force_norm_N']) for r in task.reaction_bridge.last.values()],
            surface_delta_m=delta))
        previous=surface
    qualify_window(samples)
    references={}
    for name,pad in pads.items():
        adapter=pad.fem_optics; reference=previous[name]
        if reference.ndim!=2 or reference.shape[1]!=3 or not np.isfinite(reference).all() or (reference[:,2]<=0).any():
            raise RuntimeError('Invalid settled native optical reference')
        old=hashlib.sha256(adapter.reference.tobytes()).hexdigest()
        reference.setflags(write=False); adapter.reference=reference
        adapter.frame=None  # Invalidate only the optical cache, not FEM state.
        references[name]=dict(previous_sha256=old,sha256=hashlib.sha256(reference.tobytes()).hexdigest())
    before=(int(task.step_count),int(task.uipc_sim.world.frame()))
    task._capture_sensors()  # Force a new RGB using the qualified reference.
    assert before==(int(task.step_count),int(task.uipc_sim.world.frame()))
    raw=task._get_observations(); arrays={}
    for name,pad in pads.items():
        adapter=pad.fem_optics
        assert adapter.frame==int(pad.sensor._frame[0])
        assert hashlib.sha256(adapter.reference.tobytes()).hexdigest()==references[name]['sha256']
        references[name].update(sensor_frame=int(pad.sensor._frame[0]),projection_fraction=float(adapter.projection_mask.mean()))
        for kind in ['rgb','depth','marker']:
            value=raw['tactile'][name][kind]
            arrays[name+'_'+kind]=value.detach().cpu().numpy().copy()
    assert backend.drive_snapshot()==drive
    # The backend's own normal publication can round references to float32;
    # retain both exact arrays for review instead of hiding any discrepancy.
    target_after=backend.robot.data.joint_pos_target.detach().cpu().numpy().copy()
    np.savez_compressed(out/'initial-tactile-baseline.npz',**arrays)
    proof=dict(passed=True,start_control_step=start,end_control_step=backend.read().control_step,
        native_warm_steps=WARM_STEPS,native_warm_s=WARM_STEPS*backend.dt,pre_Ready_only=True,
        contact_gate_n=UNLOADED_LIMIT_N,quiet_steps=QUIET_STEPS,max_surface_delta_m=MAX_SURFACE_DELTA_M,
        samples=samples,references=references,drive_unchanged=True,
        original_position_targets_before=target_before.tolist(),original_position_targets_after=target_after.tolist(),
        force_target=backend.force_target,grasp_search_or_lift_commanded=False,
        robot_or_FEM_state_overwritten=False,reference_reset_during_Agent_episode=False,
        first_RGB_forced_after_reference_qualification=True,
        baseline_archive_sha256=hashlib.sha256((out/'initial-tactile-baseline.npz').read_bytes()).hexdigest())
    (out/'initial-tactile-baseline.json').write_text(json.dumps(proof,indent=2))
    task._initial_unloaded_optics_qualified=True


def install_contact_setup(module):
    """Called by the executing scene loader, including runpy's __main__ copy."""
    original_setup=module.InhandProbeTask._setup_scene
    def setup(task,*args,**kw):
        value=original_setup(task,*args,**kw)
        from uipc.core import ContactElement
        def contact_id(mesh):
            slot=mesh.meta().find('contact_element_id')
            if slot is None:raise RuntimeError('Missing native FEM contact binding')
            return int(np.asarray(slot.view()).reshape(-1)[0])
        cargo_id,pad_id=qualified_contact_ids(contact_id(task.beam.uipc_meshes[0]),
            [contact_id(p.gelpad.uipc_meshes[0]) for p in task._tactile_manager.tactiles.values()])
        disable_gel_ground(task,task.uipc_sim.scene.contact_tabular(),
            ContactElement(cargo_id,'pivot_probe_bar'),ContactElement(pad_id,'pivot_probe_pad'))
        return value
    module.InhandProbeTask._setup_scene=setup


def install():
    contract=json.loads(Path('/live-contract.json').read_bytes())
    if contract['task']!='inhand' or contract['host_gpu']!=0:
        raise RuntimeError('Hand baseline engineering is restricted to GPU0')
    from . import v3_backend
    original_from_task=v3_backend.from_task
    def from_task(task,**kw):
        backend=original_from_task(task,**kw)
        qualify_initial_baseline(backend)
        return backend
    v3_backend.from_task=from_task
