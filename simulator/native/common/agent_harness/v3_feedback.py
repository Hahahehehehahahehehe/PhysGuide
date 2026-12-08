"""Native solve validity is separate from force sample age and magnitude."""
import ctypes
import json
import math


def require_full_contact_newton_step(tree, proof):
    """Retain the native CCD convergence gate when FEM reactions drive a robot.

    The old prescribed-motion fast path allowed convergence after a CCD-limited
    Newton step. A small displacement correction does not certify an accurate
    stiff attachment reaction. Preserve native full-step convergence instead;
    no force clipping, material changes, tolerance relaxation or extra ticks.
    This is installed by the common dynamic-robot integration only.
    """
    import ast
    import copy
    tree = copy.deepcopy(tree)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == 'scene.set_phase_numerics']
    if len(calls) != 1 or len(calls[0].args) != 2:
        raise RuntimeError('Unreviewed native Newton phase-setting boundary')
    original = ast.unparse(calls[0].args[1])
    if not isinstance(calls[0].args[1], ast.IfExp):
        raise RuntimeError('Expected legacy moving/nonmoving CCD convergence gate')
    gate = calls[0].args[1]
    if not (isinstance(gate.body, ast.Constant) and gate.body.value == 0
            and isinstance(gate.orelse, ast.Constant) and gate.orelse.value == 1):
        raise RuntimeError('Unknown native CCD convergence values')
    calls[0].args[1] = ast.Constant(1.)
    ast.fix_missing_locations(tree)
    proof = dict(proof, finite_dynamic_reaction_requires_full_CCD_step=True,
                 previous_CCD_gate=original, native_CCD_convergence_gate=1.,
                 Newton_displacement_tolerance_unchanged=True,
                 robot_force_law_and_limits_unchanged=True,
                 FEM_cadence_and_materials_unchanged=True)
    return tree, proof


class CommonRobotFault(RuntimeError):
    def __init__(self, reason, evidence):
        self.reason=reason;self.evidence=evidence
        super().__init__(reason+': '+json.dumps(evidence,sort_keys=True))


def validate_native_numerics(numerics, frame):
    if numerics.get('frames')!=frame:
        raise CommonRobotFault('native_solver_readback_mismatch',dict(native_frame=frame,numerics=numerics))
    solves=numerics.get('solves',0);not_converged=numerics.get('not_converged',0)
    if (type(solves) is not int or type(not_converged) is not int
            or solves<=0 or not_converged<0 or not_converged>solves):
        raise CommonRobotFault('native_solver_feedback_invalid',dict(native_frame=frame,numerics=numerics))
    if not_converged==solves:
        raise CommonRobotFault('native_solver_nonconvergence',dict(native_frame=frame,numerics=numerics))
    # not_converged counts displacement tests over ALL Newton iterations. It
    # cannot certify the final iteration's CCD and animation convergence.
    # Observed counterexample: 1024 solves, 893 failed displacement tests,
    # but final CCD alpha .008411 with the required gate 1.0.
    gates={k:numerics.get(k) for k in ('ccd_tol','final_ccd_alpha','final_animation_ratio')}
    if any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in gates.values()):
        raise CommonRobotFault('native_solver_feedback_invalid',dict(native_frame=frame,numerics=numerics))
    if gates['final_ccd_alpha']<gates['ccd_tol'] or gates['final_animation_ratio']<1.:
        raise CommonRobotFault('native_solver_nonconvergence',dict(native_frame=frame,numerics=numerics))
    return dict(available=True,valid=True,native_frame=frame,newton_iterations=solves,
                final_convergence_gates=gates)


def native_solve_health(task):
    # This instrumentation is a capability of the existing multi-rate native
    # solver. Absence elsewhere is reported, never represented as validation.
    if not hasattr(task,'_multirate_solved'):
        return dict(available=False,valid=None)
    frame=int(task.uipc_sim.world.frame())
    cached=getattr(task,'_v3_solve_health',None)
    if cached and cached['native_frame']==frame:return cached
    reader=task.phase_clock.lib.joint8_phase_numerics_json
    reader.restype=ctypes.c_char_p
    result=validate_native_numerics(json.loads(reader().decode()),frame)
    task._v3_solve_health=result
    return result
