"""Separate the frozen robot policy from its unchanged softgel physics.

This reviewed in-memory overlay replaces only the kinematic finger command
selector after a public handoff. Original reset, arm synchronization, contact
solve, finite gel attachments, object dynamics and recording remain intact.
It does not itself qualify an actor port or choose robot intentions.
"""
import ast
import hashlib
import math
from dataclasses import dataclass, field


@dataclass
class GripperIntentHistory:
    """This robot's public force/aperture history; no expert phase input."""
    force_established: bool = False
    releasing: bool = False

    def force(self, target_n):
        if not math.isfinite(target_n) or target_n < 0:
            raise ValueError('Invalid physical force intention')
        self.force_established = target_n > 0
        self.releasing = False

    def aperture(self, target_m, measured_m):
        if any(not math.isfinite(x) or x < 0 for x in (target_m, measured_m)):
            raise ValueError('Invalid physical aperture intention')
        if self.force_established and target_m > measured_m + 1e-10:
            self.releasing = True
            self.force_established = False


@dataclass(frozen=True)
class NativeFingerSlew:
    """Frozen prescribed-finger rates; environment-owned, never Agent input."""
    closing_m_s: float
    opening_m_s: float
    commit_bounded_native_target: bool = False
    release_opening_m_s: float | None = None
    own_intents: GripperIntentHistory = field(default_factory=GripperIntentHistory,compare=False,repr=False)
    force_reference_callback: object = field(default=None,compare=False,repr=False)

    def __post_init__(self):
        if type(self.commit_bounded_native_target) is not bool:
            raise ValueError('Invalid native aperture target ownership')
        if any(type(v) not in {int,float} or not math.isfinite(v) or v<=0 for v in [self.closing_m_s,self.opening_m_s]):
            raise ValueError('Invalid native finger rate capability')
        if self.release_opening_m_s is not None and (type(self.release_opening_m_s) not in {int,float} or not math.isfinite(self.release_opening_m_s) or self.release_opening_m_s<=0):
            raise ValueError('Invalid physical release rate capability')
        if type(self.own_intents) is not GripperIntentHistory:
            raise TypeError('Own physical gripper intention history required')
        if self.force_reference_callback is not None and not callable(self.force_reference_callback):
            raise TypeError('Native force reference callback must be callable')

    @property
    def effective_opening_m_s(self):
        return self.release_opening_m_s if self.release_opening_m_s is not None and self.own_intents.releasing else self.opening_m_s


def synchronize_prescribed_fingers(robot,fingers,*,task):
    capability=getattr(task,'_public_native_finger_slew',None)
    if type(capability) is not NativeFingerSlew:raise RuntimeError('Frozen native finger slew capability required')
    import torch
    # IsaacLab can register joint IDs as CUDA tensors while PhysX range
    # metadata is returned on CPU. Python integer IDs index both safely.
    fingers=[int(i) for i in fingers]
    tick=int(task.physics_substep_count);cache=getattr(task,'_public_native_finger_cache',None)
    if (cache is None or cache['step']!=tick) and capability.force_reference_callback is not None:
        # The original explicit-contact plant updates force references here,
        # after retrieving this interval's contact solve. Updating before the
        # solve adds a full feedback delay, despite identical algebra/gains.
        # Only this robot's registered force owner is bound to this callback.
        capability.force_reference_callback()
    target=robot.data.joint_pos_target[:,fingers].clone()
    limits=robot.root_physx_view.get_dof_limits()[0,fingers].to(target.device)
    if not bool(torch.isfinite(target).all()) or bool((target<limits[:,0]-1e-7).any()) or bool((target>limits[:,1]+1e-7).any()):
        raise RuntimeError('Public prescribed-finger reference violates native range')
    if bool((target-target.mean(dim=1,keepdim=True)).abs().gt(1e-7).any()):
        raise RuntimeError('Public gripper requires symmetric physical aperture')
    dt=float(task.physics_dt)
    if dt<=0 or not math.isfinite(dt):raise RuntimeError('Invalid native finger interval')
    if cache is None or cache['step']!=tick:
        start=robot.root_physx_view.get_dof_positions()[:,fingers].clone() if cache is None else cache['q']
        # Preserve the explicitly frozen native per-finger slew. This cache
        # belongs to this live robot, not a saved expert finger reference.
        bounded=start+(target-start).clamp(-capability.closing_m_s*dt,capability.effective_opening_m_s*dt)
        bounded=bounded.mean(dim=1,keepdim=True).expand_as(bounded).clone()
        cache=dict(step=tick,q=bounded);task._public_native_finger_cache=cache
    if capability.commit_bounded_native_target:
        robot.set_joint_position_target(cache['q'],joint_ids=fingers)
    robot.write_joint_position_to_sim(cache['q'],joint_ids=fingers)
    robot.write_joint_velocity_to_sim(torch.zeros_like(target),joint_ids=fingers)


def pure_robot_boundary_overlay(source,*,expected_sha256):
    raw=source if isinstance(source,bytes) else source.encode()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Frozen softgel source hash mismatch')
    tree=ast.parse(raw);install=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install']
    if len(install)!=1:raise ValueError('Unexpected softgel installer')
    native=[n for n in install[0].body if isinstance(n,ast.FunctionDef) and n.name=='native_arm']
    if len(native)!=1:raise ValueError('Unexpected native robot boundary')
    selectors=[n for n in native[0].body if isinstance(n,ast.If) and ast.unparse(n.test)=='kinematic_fingers']
    if len(selectors)!=1 or selectors[0].orelse:raise ValueError('Ambiguous prescribed-finger selector')
    selector=selectors[0];frozen=ast.dump(ast.Module(body=selector.body,type_ignores=[]))
    calls={ast.unparse(n.func) for stmt in selector.body for n in ast.walk(stmt) if isinstance(n,ast.Call)}
    if not {'phase','robot.write_joint_position_to_sim','robot.write_joint_velocity_to_sim'}<=calls:
        raise ValueError('Frozen robot policy selector differs from reviewed boundary')
    pure=ast.parse('''if getattr(task,'_public_intent_robot_boundary',False):
    from agent_harness.softgel_boundary import synchronize_prescribed_fingers
    synchronize_prescribed_fingers(robot,fingers,task=task)
    meta['finger_joint_state_writes']+=1
''').body[0]
    pure.orelse=selector.body;selector.body=[pure]
    ast.fix_missing_locations(tree)
    return tree,dict(source_sha256=expected_sha256,overlay='public prescribed-finger boundary only',
        reviewed_selector_ast_sha256=hashlib.sha256(frozen.encode()).hexdigest(),
        initialization_uses_original_boundary=True,original_contact_and_object_physics_preserved=True,
        actor_force_aperture_selected_only_by_public_intent=True,
        explicit_native_finger_slew_capability_required=True,native_finger_cache_from_own_robot_only=True,
        physical_qualification_passed=False)
