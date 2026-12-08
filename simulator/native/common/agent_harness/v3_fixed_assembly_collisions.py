"""Collision ownership inside permanent rigid assemblies of the common robot.

Bodies connected only by unbreakable fixed joints cannot contact one another
physically. Keep all collisions across movable joints and with the environment.
"""
import itertools
import json
import os
from pathlib import Path


def internal_pairs(bodies, permanent_fixed_edges):
    parent = {b: b for b in bodies}
    def root(b):
        while parent[b] != b:
            b = parent[b]
        return b
    for a, b in permanent_fixed_edges:
        if a in parent and b in parent:
            parent[root(a)] = root(b)
    groups = {}
    for b in sorted(parent):
        groups.setdefault(root(b), []).append(b)
    return sorted(pair for group in groups.values()
                  for pair in itertools.combinations(group, 2))


def install(stage, robot_root):
    from pxr import Usd, UsdPhysics
    prims = list(Usd.PrimRange(robot_root))
    bodies = {str(p.GetPath()): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    edges, joints = [], []
    for p in prims:
        if not p.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(p)
        a = [str(t) for t in joint.GetBody0Rel().GetTargets()]
        b = [str(t) for t in joint.GetBody1Rel().GetTargets()]
        force, torque = joint.GetBreakForceAttr().Get(), joint.GetBreakTorqueAttr().Get()
        permanent = (p.IsA(UsdPhysics.FixedJoint)
                     and joint.GetJointEnabledAttr().Get() is not False
                     and force >= 1e30 and torque >= 1e30)
        joints.append(dict(path=str(p.GetPath()), type=p.GetTypeName(),
                           body0=a, body1=b, permanent_fixed=permanent))
        if permanent and len(a) == len(b) == 1:
            edges.append((a[0], b[0]))
    pairs = internal_pairs(bodies, edges)
    proof = []
    for a, b in pairs:
        api = UsdPhysics.FilteredPairsAPI.Apply(bodies[a])
        relation = api.CreateFilteredPairsRel()
        before = [str(t) for t in relation.GetTargets()]
        relation.AddTarget(b)
        if b not in [str(t) for t in relation.GetTargets()]:
            raise RuntimeError('Fixed-assembly collision exclusion not authored')
        proof.append(dict(body0=a, body1=b, already_filtered=b in before))
    output = Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    output.mkdir(parents=True, exist_ok=True)
    (output/'fixed-assembly-collision-filter.json').write_text(json.dumps(dict(
        root=str(robot_root.GetPath()), joints=joints, pairs=proof,
        rule='Only transitive permanent fixed-joint assemblies within this robot',
        environment_collisions_unchanged=True, movable_joint_collisions_unchanged=True,
        physical_state_written=False, drive_parameters_changed=False), indent=2))
    return proof
