"""Explicit engineering ablation of own rigid fingers versus the native table.

Never disables a collider globally. Object/gel FEM contacts, robot drives,
materials, task scoring and action selection remain untouched.
"""
import json
import os
from pathlib import Path

FINGER_BODIES = ('panda_leftfinger', 'panda_rightfinger',
                 'gelsight_mini_case_left', 'gelsight_mini_case_right')


def selected_pairs(robot_root, table_colliders):
    root = str(robot_root).rstrip('/')
    table = sorted(set(map(str, table_colliders)))
    if not root.startswith('/World/') or not table:
        raise ValueError('Missing admitted robot/table collision identity')
    if any(not t.startswith('/World/') or t == root or t.startswith(root+'/') for t in table):
        raise ValueError('Table pair must remain outside the robot')
    return [(root+'/'+body, t) for body in FINGER_BODIES for t in table]


def apply_pairs(task):
    import omni.usd
    from pxr import UsdPhysics
    stage = omni.usd.get_context().get_stage()
    root = task._robot_manager.robot.cfg.prim_path.replace('.*', '0')
    table = task.table_surface['finite_colliders']
    pairs = selected_pairs(root, table)
    proof = []
    for body, collider in pairs:
        prim = stage.GetPrimAtPath(body)
        target = stage.GetPrimAtPath(collider)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError('Expected own dynamic finger assembly '+body)
        if not target or not target.HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError('Expected original finite table collider '+collider)
        if UsdPhysics.CollisionAPI(target).GetCollisionEnabledAttr().Get() is False:
            raise RuntimeError('Table collider was globally disabled')
        api = UsdPhysics.FilteredPairsAPI.Apply(prim)
        relation = api.CreateFilteredPairsRel()
        before = list(map(str, relation.GetTargets()))
        relation.AddTarget(collider)
        after = list(map(str, relation.GetTargets()))
        if set(after)-set(before) != ({collider}-set(before)):
            raise RuntimeError('Unexpected filter target change')
        if collider not in after or not set(before).issubset(after):
            raise RuntimeError('Exact collision pair was not retained')
        proof.append(dict(body=body, table_collider=collider,
                          before=before, after=after))
    output = Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    (output/'finger-table-contact-ablation.json').write_text(json.dumps(dict(
        engineering_only=True, pairs=proof, applied_before_first_physics=True,
        table_height_m=task.table_surface['top_height_m'],
        colliders_globally_disabled=False, FEM_contacts_changed=False,
        object_table_contact_changed=False, finger_object_contact_changed=False,
        drives_or_materials_or_scoring_changed=False, robot_state_written=False), indent=2))


def install():
    contract = json.loads(Path('/live-contract.json').read_bytes())
    if contract['task'] != 'inhand':
        raise RuntimeError('Explicit hand table-contact ablation scope only')
    from . import v3_integration
    original = v3_integration.configure_after_app
    def after_app():
        result = original()
        from core.sim.univtac_task import PilotTask
        setup = PilotTask._setup_base_scene
        def initialize(task, *a, **kw):
            value = setup(task, *a, **kw)
            apply_pairs(task)
            return value
        PilotTask._setup_base_scene = initialize
        return result
    v3_integration.configure_after_app = after_app
