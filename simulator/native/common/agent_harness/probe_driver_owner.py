"""One native gripper owner while a complete registered trial executes."""
from contextlib import contextmanager
import ast
import hashlib
import json
from pathlib import Path


def native_submit(rm,submit,expected_source_hashes):
    """Keep PilotTask's exact no-state-write guard around the native method."""
    primitive=type(rm).set_gripper.__get__(rm,type(rm))
    if getattr(submit,'__self__',None) is rm and getattr(submit,'__func__',None) is primitive.__func__:
        return submit,False
    code=getattr(submit,'__code__',None);defaults=getattr(submit,'__kwdefaults__',None) or {}
    original=defaults.get('_original')
    if code is None or code.co_name!='dynamic_only' or getattr(original,'__self__',None) is not rm or getattr(original,'__func__',None) is not primitive.__func__:
        raise RuntimeError('Unreviewed native gripper command wrapper; cannot transfer trial ownership')
    path=Path(code.co_filename);raw=path.read_bytes()
    if not path.as_posix().endswith('/core/sim/univtac_task.py') or hashlib.sha256(raw).hexdigest() not in expected_source_hashes:
        raise RuntimeError('Native gripper no-state-write guard source is not frozen')
    nodes=[n for n in ast.walk(ast.parse(raw)) if isinstance(n,ast.FunctionDef) and n.name=='dynamic_only']
    if len(nodes)!=1:raise RuntimeError('Ambiguous native command guard')
    node=nodes[0]
    reviewed=ast.parse("""def dynamic_only(*args, _original=original, **kwargs):
    if kwargs.get('force', False):
        raise RuntimeError('Joint state writes forbidden during episode execution')
    kwargs['force'] = False
    return _original(*args, **kwargs)
""").body[0]
    if ast.dump(node,include_attributes=False)!=ast.dump(reviewed,include_attributes=False):
        raise RuntimeError('Native no-state-write guard behavior changed')
    scope=dict(original=original);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),scope)
    expected=scope['dynamic_only'].__code__
    if expected.co_code!=code.co_code or expected.co_consts!=code.co_consts:
        raise RuntimeError('Native no-state-write callable differs from its frozen source')
    return submit,True


@contextmanager
def native_gripper_port(task,directory):
    """Temporarily bind the frozen robot manager's original command method.

    Main runtime wrappers retain their own controller reference and submit
    measured q as a velocity-drive origin. A position-recipe trial must submit
    its requested q to the primitive before its published damped driver reads
    it. This changes only a Python callable owner, no physical state or gain.
    """
    import torch
    rm=task._robot_manager;robot=rm.robot;owner=rm.set_gripper
    state=getattr(rm,'_implicit_jaw',None)
    submit=state.get('submit') if state is not None else owner
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())
    expected={h for entry in lock['tasks'].values() for name,h in entry['source_sha256'].items() if name.endswith('/core/sim/univtac_task.py')}
    primitive,guard_retained=native_submit(rm,submit,expected)
    q=robot.data.joint_pos.clone();target=robot.data.joint_pos_target.clone()
    had_override='set_gripper' in vars(rm);saved=vars(rm).get('set_gripper')
    rm.set_gripper=primitive
    if not torch.equal(q,robot.data.joint_pos) or not torch.equal(target,robot.data.joint_pos_target):
        raise RuntimeError('Trial driver ownership transfer changed a physical state or reference')
    record=dict(issued_native_step=int(task.step_count),old_wrapper_bypassed=state is not None,
        native_class_method_used=True,native_no_state_write_guard_retained=guard_retained,physical_state_or_reference_written_by_binding=False,
        native_gain_or_limit_changed_by_binding=False)
    try:yield
    finally:
        if had_override:rm.set_gripper=saved
        else:del rm.set_gripper
        record['restored_native_step']=int(task.step_count)
        with (Path(directory)/'native-gripper-owner.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
