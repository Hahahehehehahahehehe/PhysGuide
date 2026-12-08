"""Explicit mass engineering ablation: gripper/table pairs only."""
import json
import os
from pathlib import Path

PROTOCOL = 'mass-hand-gel-table-off-v1'
BODIES = ('panda_hand', 'panda_leftfinger', 'panda_rightfinger',
          'gelsight_mini_case_left', 'gelsight_mini_case_right')


def selected_pairs(root, tables):
    root = str(root).rstrip('/')
    tables = sorted(set(map(str, tables)))
    if not root.startswith('/World/') or not tables:
        raise ValueError('Missing original robot/table identity')
    if any(not t.startswith('/World/') or t.startswith(root+'/') or t == root for t in tables):
        raise ValueError('Invalid table collider scope')
    return [(root+'/'+b, t) for b in BODIES for t in tables]


def model_readback(model):
    return dict(friction=float(model.friction_rate()), resistance=float(model.resistance()),
                enabled=bool(model.is_enabled()), config=model.config())


def apply(task):
    import numpy as np
    import omni.usd
    from pxr import UsdPhysics
    from uipc.core import ContactElement
    stage = omni.usd.get_context().get_stage()
    root = task._robot_manager.robot.cfg.prim_path.replace('.*', '0')
    pairs = selected_pairs(root, task.table_surface['finite_colliders'])
    proof = []
    for body, target in pairs:
        p, t = stage.GetPrimAtPath(body), stage.GetPrimAtPath(target)
        if not p or not p.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError('Expected original gripper body '+body)
        if not t or not t.HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError('Expected finite table collider '+target)
        if UsdPhysics.CollisionAPI(t).GetCollisionEnabledAttr().Get() is False:
            raise RuntimeError('Table globally disabled')
        rel = UsdPhysics.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel()
        before = list(map(str, rel.GetTargets()))
        rel.AddTarget(target)
        after = list(map(str, rel.GetTargets()))
        assert set(after) == set(before) | {target}
        proof.append(dict(body=body, table_collider=target, before=before, after=after))
    tab = task.uipc_sim.scene.contact_tabular()
    ids = []
    for pad in task._tactile_manager.tactiles.values():
        attr = pad.gelpad.uipc_meshes[0].meta().find('contact_element_id')
        if attr is None:
            raise RuntimeError('Missing original gel contact identity')
        ids.append(int(np.asarray(attr.view()).reshape(-1)[0]))
    if len(ids) != 2 or len(set(ids)) != 1:
        raise RuntimeError('Unreviewed bilateral contact bindings')
    pad = ContactElement(ids[0], 'mass_fingers')
    elements = task.mass_contact_elements_private
    floors = [tab.default_element(), *elements.get('ice', {}).values()]
    if len({int(e.id()) for e in floors}) != len(floors) or pad.id() in {e.id() for e in floors}:
        raise RuntimeError('Unreviewed floor/gel identities')
    count = tab.element_count()
    before = {(a,b): model_readback(tab.at(a,b)) for a in range(count) for b in range(a,count)}
    changed = {tuple(sorted((int(pad.id()), int(e.id())))) for e in floors}
    for floor in floors:
        old = before[tuple(sorted((int(pad.id()), int(floor.id()))))]
        tab.insert(pad, floor, old['friction'], old['resistance'], False, old['config'])
    after = {(a,b): model_readback(tab.at(a,b)) for a in range(count) for b in range(a,count)}
    assert all(after[k] == dict(v, enabled=False) if k in changed else after[k] == v for k,v in before.items())
    for name in ('striker', 'target'):
        body = elements[name]
        assert after[tuple(sorted((int(body.id()), int(pad.id()))))]['enabled']
    receipt = dict(protocol=PROTOCOL, engineering_only=True, applied_before_world_initialization=True,
        rigid_pairs=proof, FEM_gel_elements=ids,
        floor_elements=[dict(id=int(e.id()),name=e.name()) for e in floors],
        FEM_models=[dict(pair=k,before=v,after=after[k]) for k,v in before.items()],
        only_requested_pairs_changed=True, object_gel_contacts_retained=True,
        object_table_models_unchanged=True, global_colliders_disabled=False,
        materials_solver_drives_scoring_unchanged=True, robot_state_written=False)
    out = Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    (out/'hand-gel-table-filter-v1.json').write_text(json.dumps(receipt,indent=2))
    original = task.uipc_sim.setup_sim
    def setup():
        value = original()
        for row in proof:
            p = stage.GetPrimAtPath(row['body'])
            assert row['table_collider'] in map(str, UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets())
            t = stage.GetPrimAtPath(row['table_collider'])
            assert UsdPhysics.CollisionAPI(t).GetCollisionEnabledAttr().Get() is not False
        assert all(model_readback(tab.at(*k)) == v for k,v in after.items())
        (out/'hand-gel-table-filter-post-setup-v1.json').write_text(json.dumps(dict(
            protocol=PROTOCOL, passed=True, rigid_pairs=len(proof),
            FEM_disabled_pairs=sorted(changed), all_other_FEM_models_unchanged=True,
            native_world_initialized=True, control_parameters_changed=False),indent=2))
        return value
    task.uipc_sim.setup_sim = setup


def install():
    contract = json.loads(Path('/live-contract.json').read_bytes())
    case = json.loads((Path(os.environ['JOINT8_PIPELINE_OUTPUT'])/'case.json').read_bytes())
    if contract['task'] != 'mass' or contract['host_gpu'] != 0 or case.get('hand_table_collision_protocol') != PROTOCOL:
        raise RuntimeError('Explicit GPU0 mass collision-ablation contract required')
    from isaaclab.app import AppLauncher
    original = AppLauncher.__init__
    def after_app(app, *args, **kwargs):
        value = original(app, *args, **kwargs)
        from mass_collision.task import MassCollisionTask
        setup = MassCollisionTask._setup_scene
        def scene(task,*args,**kw):
            result = setup(task,*args,**kw)
            apply(task)
            return result
        MassCollisionTask._setup_scene = scene
        return value
    AppLauncher.__init__ = after_app
