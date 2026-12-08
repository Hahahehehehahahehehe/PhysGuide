"""Source-bound hand lifecycle adapter: one native setup, one final cleanup.

The caller supplies the live driver, recorder and predictor. This module does
not call either original probe macros or the original GT main controller.
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path


def source_tree(raw,expected_sha):
    from .v2_inhand_roundtrip import replace_policy_suffix
    tree,proof=replace_policy_suffix(raw,expected_sha)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    region=next(n for n in main.body if isinstance(n,ast.Try) and n.finalbody)
    imported=region.body[-2];call=region.body[-1]
    if not isinstance(imported,ast.ImportFrom) or imported.module!='agent_harness.v2_inhand_roundtrip' or ast.unparse(call)!='replay(task, ctrl, out, ref, save)':
        raise ValueError('Reviewed public hand setup boundary changed')
    region.body=region.body[:-2]+ast.parse('__live_hand_entry__(task,ctrl,out,ref,save)').body
    proof.update(continuous_probe_and_main_entry=True,
        native_scene_constructed_once_in_original_setup=True,
        original_native_reset_boundary_preserved=True,
        original_probe_worker_not_launched=True,
        probe_and_main_task_reconstruction_allowed=False)
    return ast.fix_missing_locations(tree),proof


def run_frozen_worker(entry,*,proof_path):
    """Execute the latest frozen setup/finally around one caller-owned session."""
    lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['inhand']
    spec=importlib.util.find_spec('inhand_pivot.soft_main_worker');path=Path(spec.origin)
    if path.resolve()!= (Path(lock['source'])/'inhand_pivot/soft_main_worker.py').resolve():
        # Inside Docker the exact source can have a different mount prefix;
        # its complete source admission and this exact file SHA remain needed.
        if hashlib.sha256(path.read_bytes()).hexdigest()!=lock['source_sha256']['inhand_pivot/soft_main_worker.py']:
            raise ValueError('Loaded hand worker differs from latest admitted source')
    tree,proof=source_tree(path.read_bytes(),lock['source_sha256']['inhand_pivot/soft_main_worker.py'])
    proof.update(source_id=lock['source_id'],physical_continuity_qualification_passed=False)
    Path(proof_path).write_text(json.dumps(proof,indent=2))
    calls=[]
    def once(task,ctrl,out,ref,save):
        if calls:raise RuntimeError('A continuous hand episode cannot reconstruct or re-enter its task')
        calls.append(id(task));return entry(task,ctrl,out,ref,save)
    scope=dict(__name__='__main__',__file__=str(path),__package__=spec.parent,
               __spec__=spec,__live_hand_entry__=once)
    exec(compile(tree,str(path),'exec'),scope)
    if len(calls)!=1:raise RuntimeError('Continuous hand entry never completed original setup')
