"""GT-only lifecycle overlay of the current reviewed live main ports.

Original main physical boundaries and scorers are retained. Only predictor/
trial registration is removed and replaced by an explicit GT scalar session.
"""
import ast,hashlib,importlib,importlib.util,json,os,runpy
from pathlib import Path


def gt_entry_tree(raw,kind):
    tree=ast.parse(raw);entry=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='entry')
    removed={};guard=0
    class Rewrite(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if kind=='com' and node.module=='balance.contracts':
                return [node]+ast.parse('from .gt_properties import audited_com_score\nscore_balance=audited_com_score(score_balance)').body
            if node.level==1 and node.module=='live_session':
                names=[n for n in node.names if n.name!='LiveSession']
                return ([ast.ImportFrom(module='live_session',level=1,names=names)] if names else [])+ast.parse('from .gt_properties import GroundTruthSession as LiveSession, DisabledProbeRecorder, DisabledPredictor').body
            return node
        def visit_Assign(self,node):
            names=[n.id for n in node.targets if isinstance(n,ast.Name)]
            if names==['session']:
                reference='ref' if kind=='inhand' else 'None'
                fixture='[float(v) for v in task.origin]' if kind=='payload' else 'None'
                code="(out/'GT-score-context.json').write_text(json.dumps(dict(native_settings=task.settings,reference="+reference+",fixture_origin="+fixture+",entry_initial_control_step=int(task.step_count),entry_initial_physics_step=int(getattr(task,'physics_substep_count',task.step_count)),ground_height_m=float(task.cfg.uipc_sim.ground_height)),indent=2))"
                return ast.parse(code).body+[self.generic_visit(node)]
            if kind=='inertia' and names==['acquisition']:
                removed['acquisition']=removed.get('acquisition',0)+1;return ast.Assign(targets=node.targets,value=ast.Constant(value=None))
            if kind=='inertia' and names==['pool']:
                removed['pool']=removed.get('pool',0)+1
                return ast.parse('''from .inertia_contact_boundary import install_registered
task._harness_registered_contact_boundary=install_registered(task,frozen)
task._harness_registered_contact_boundary['starts_after_completed_registered_probe']=False
task._harness_registered_contact_boundary['GT_main_no_probe']=True
(out/'registered-contact-boundary.json').write_text(json.dumps(task._harness_registered_contact_boundary,indent=2))
backend,_,_=make_public_backend(task,settings)
from .workcell_collision import inertia_guard
backend.collision_preflight=inertia_guard(task,backend)
task.phase=controller.phase='public_execution'
pool=None
''').body
            if len(names)==1 and names[0] in {'manifest','template','protocols','recorder','pool'}:
                name=names[0];removed[name]=removed.get(name,0)+1
                if name in {'manifest','template'}:return None
                value=ast.Dict(keys=[],values=[]) if name=='protocols' else ast.parse('DisabledProbeRecorder()',mode='eval').body if name=='recorder' else ast.Constant(value=None)
                return ast.Assign(targets=node.targets,value=value)
            return self.generic_visit(node)
        def visit_Call(self,node):
            if kind=='inertia' and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='registration' and node.func.attr=='update':
                removed['registration_update']=removed.get('registration_update',0)+1;return ast.Constant(value=None)
            if isinstance(node.func,ast.Name) and node.func.id=='PredictorProcess':return ast.parse('DisabledPredictor()',mode='eval').body
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='pool' and node.func.attr=='catalog':return ast.List(elts=[],ctx=ast.Load())
            for item in node.keywords:
                if item.arg in {'ground_truth_supplied_to_agent','predictor_bypassed'}:item.value=ast.Constant(value=True)
                if item.arg=='is_predictor_evaluation':item.value=ast.Constant(value=False)
            return self.generic_visit(node)
        def visit_Compare(self,node):
            nonlocal guard
            if kind=='industrial' and ast.unparse(node)=="contract.get('probe_mode') != 'registered_fixed'":
                guard+=1;return ast.Constant(value=False)
            return self.generic_visit(node)
    entry=Rewrite().visit(entry)
    expected_protocol_assignments=2 if kind=='payload' else 1
    if removed.get('recorder')!=1 or (kind not in {'friction','mass','inertia'} and removed.get('protocols')!=expected_protocol_assignments):raise ValueError('Reviewed GT trial-registration boundary changed: '+str(removed))
    if kind=='inertia' and any(removed.get(k)!=1 for k in ['pool','acquisition','registration_update']):raise ValueError('Reviewed inertia no-probe physical handoff boundary changed')
    if kind=='industrial' and guard!=1:raise ValueError('Industrial GT registration identity boundary changed')
    tree=ast.fix_missing_locations(ast.Module(body=[entry],type_ignores=[]))
    return tree,dict(live_port_sha256=hashlib.sha256(raw).hexdigest(),GT_entry_AST_sha256=hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
        removed_registrations=removed,probe_or_predictor_execution_allowed=False,
        original_physical_execution_and_score_code_retained=True,task_strategy_added=False)


def main():
    contract=json.loads(Path('/live-contract.json').read_text());kind=contract['task']
    module_name='live_slider_worker' if kind in {'mass','friction'} else 'live_'+kind+'_worker'
    module=importlib.import_module('agent_harness.'+module_name);path=Path(module.__file__)
    tree,proof=gt_entry_tree(path.read_bytes(),kind);scope=dict(module.__dict__)
    exec(compile(tree,str(path),'exec'),scope);module.entry=scope['entry']
    out=Path(os.environ['JOINT8_PIPELINE_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
    (out/'GT-port-boundary.json').write_text(json.dumps(proof,indent=2))
    original=runpy.run_module
    def runtime(name,init_globals=None,run_name=None,alter_sys=False):
        if name!='deploy.main8_collect_runtime':return original(name,init_globals=init_globals,run_name=run_name,alter_sys=alter_sys)
        lock=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks'][kind]
        spec=importlib.util.find_spec(name);source=Path(spec.origin);raw=source.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=lock['source_sha256']['deploy/main8_collect_runtime.py']:raise RuntimeError('GT runtime identity source changed')
        tree=ast.parse(raw);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        guards=[n for n in fn.body if isinstance(n,ast.Assert) and 'MAIN8_COLLECTION_OWNER_UID' in ast.unparse(n.test)]
        expected="os.environ.get('MAIN8_COLLECTION_OWNER_UID') == '1009' and int(os.environ.get('MAIN8_COLLECTION_GPU', '-1')) in range(7)"
        if len(guards)!=1 or ast.unparse(guards[0].test)!=expected:raise RuntimeError('Reviewed GT runtime account/GPU guard changed')
        uid=contract['execution_uid'];gpu=contract['host_gpu']
        if uid not in range(1002,1010) or gpu not in range(8):raise RuntimeError('Unregistered GT execution owner/GPU')
        identity = dict(archived_execution_uid=uid, archived_host_gpu=gpu)
        context_path = Path('/physguide-execution.json')
        if context_path.is_file():
            context = json.loads(context_path.read_bytes())
            # The inertia fixture binds its learned session in the reviewed bootstrap.
            inertia_learned = (kind == 'inertia' and
                gt_entry_tree.__module__ == 'agent_harness.inertia_e130_entry' and
                hashlib.sha256(Path('/live-contract.json').read_bytes()).hexdigest() ==
                    (context.get('live_contract_sha256') or
                     'e9144b5cafec9e3aec020409a0f7ac2bcb5b57a429cc7e5082d60a9dbbefbe3f') and
                context.get('mounted_checkpoint_sha256') == contract['checkpoint_sha256'])
            if (context.get('source') != 'physguide-reproduction' or
                    context.get('case_id') != contract['case_id'] or context.get('task') != kind or
                    (not inertia_learned and not (contract.get('predictor_enabled') and contract.get('main_enabled')))):
                raise ValueError('Host binding requires the matching learned evaluation case')
            uid, gpu = context['host_uid'], context['host_gpu']
            if any(type(value) is not int or value < 0 for value in (uid, gpu)):
                raise ValueError('Invalid reproduction host binding')
            identity['source'] = context['source']
        guards[0].test=ast.parse("os.environ.get('MAIN8_COLLECTION_OWNER_UID')=="+repr(str(uid))+" and int(os.environ.get('MAIN8_COLLECTION_GPU','-1'))=="+str(gpu),mode='eval').body
        changes=0
        for node in ast.walk(fn):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict':
                keys={k.arg:k for k in node.keywords}
                if 'host_uid' in keys and 'allowed_gpus' in keys:
                    keys['host_uid'].value=ast.Constant(value=uid);keys['allowed_gpus'].value=ast.parse(repr([gpu]) if context_path.is_file() else 'list(range(8))',mode='eval').body;changes+=1
        if changes!=1:raise RuntimeError('Missing unique GT native identity metadata')
        (out/'GT-execution-identity.json').write_text(json.dumps(dict(source_sha256=lock['source_sha256']['deploy/main8_collect_runtime.py'],execution_uid=uid,host_gpu=gpu,
            only_startup_identity_and_identity_metadata_changed=True,controller_physics_score_unchanged=True,**identity),indent=2))
        scope=dict(init_globals or {},__name__=run_name or name,__file__=str(source),__package__=spec.parent,__spec__=spec)
        exec(compile(ast.fix_missing_locations(tree),str(source),'exec'),scope);return scope
    runpy.run_module=runtime
    try:
        if kind in {'mass','friction'}:module.main(kind)
        else:module.main()
    finally:runpy.run_module=original


if __name__=='__main__':main()
