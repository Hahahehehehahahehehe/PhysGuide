"""Separate native multirate clock bookkeeping from fixture policy stepping.

The frozen native solver and its60/120Hz phase selector stay unchanged. This
overlay exposes initialization and post-physics clock readback only. It does
not invent a phase schedule for an Agent or replay a teacher phase tape.
"""
import ast
import copy
import hashlib


def cadence_overlay(source,*,expected_sha256):
    raw=source if isinstance(source,bytes) else source.encode()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Frozen Youngs native cadence source mismatch')
    tree=ast.parse(raw)
    install=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install')
    step=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    calls=[i for i,n in enumerate(step.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='old_step']
    if len(calls)!=1:raise ValueError('Ambiguous Youngs native clock / policy step boundary')
    cut=calls[0]
    prefix=copy.deepcopy(step.body[:cut]);tail=copy.deepcopy(step.body[cut+1:])
    if len(prefix)!=2 or not isinstance(prefix[1],ast.If):raise ValueError('Unreviewed multirate registration shape')
    for statement in [*prefix,*tail]:
        for node in ast.walk(statement):
            if isinstance(node,ast.Call) and ast.unparse(node.func) in {'old_step','fixture.step','fixture.ctrl.step'}:
                raise ValueError('Policy call in separated native clock hooks')
    register=ast.FunctionDef(name='public_register_native_cadence',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='fixture')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=prefix,decorator_list=[])
    measure=ast.FunctionDef(name='public_measure_native_cadence',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='fixture'),ast.arg(arg='row')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=[copy.deepcopy(prefix[0]),*tail],decorator_list=[])
    expose=ast.parse('''ContinuousFixture._public_register_native_cadence=public_register_native_cadence
ContinuousFixture._public_measure_native_cadence=public_measure_native_cadence
''').body
    install.body.extend([register,measure,*expose]);ast.fix_missing_locations(tree)
    return tree,dict(source_sha256=expected_sha256,
        registration_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=step.body[:cut],type_ignores=[])).encode()).hexdigest(),
        clock_measurement_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=step.body[cut+1:],type_ignores=[])).encode()).hexdigest(),
        native_solver_and_original_phase_selector_unchanged=True,
        controller_step_called_by_hooks=False,private_phase_schedule_injected=False,
        actor_protocol_context_still_requires_review=True,physical_qualification_passed=False)


def pure_cadence_overlay(source,*,expected_sha256):
    """Retain native equations, separate every numerical phase dependency.

    Original teacher routing remains exact. Public routing requires a typed
    physical context and rejects missing context before a solve. No private
    phase tape/provider is constructed here.
    """
    tree,proof=cadence_overlay(source,expected_sha256=expected_sha256)
    install=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install')
    helper=ast.parse('''def numerical_context(task):
    if getattr(task,'_public_intent_robot_boundary',False):
        from agent_harness.native_cadence import require_context
        return require_context(task)
    p=task._softgel_phase
    return dict(fem_hz=moving_FEM_hz if p in ['lift','transport'] else (120 if p=='insertion' else 60),
        free_translation=p in ['lift','transport'],contact_motion=p=='insertion',
        warm_translation=p in warm_phases,label=p)
''').body[0]
    install.body.insert(0,helper)
    def value(key):return ast.parse("numerical_context(task)["+repr(key)+"]",mode='eval').body
    class Separate(ast.NodeTransformer):
        def visit_Compare(self,node):
            text=ast.unparse(node)
            if text=="task._softgel_phase in ['lift', 'transport']":return ast.copy_location(value('free_translation'),node)
            if text=="task._softgel_phase == 'insertion'":return ast.copy_location(value('contact_motion'),node)
            if text=='task._softgel_phase in warm_phases':return ast.copy_location(value('warm_translation'),node)
            return self.generic_visit(node)
        def visit_Attribute(self,node):
            if ast.unparse(node)=='task._softgel_phase':return ast.copy_location(value('label'),node)
            return self.generic_visit(node)
    native=[n for n in install.body if isinstance(n,ast.FunctionDef) and n.name in {'switch','uipc_step'}]
    if len(native)!=2:raise ValueError('Frozen native cadence implementation changed')
    before=hashlib.sha256(ast.dump(ast.Module(body=copy.deepcopy(native),type_ignores=[])).encode()).hexdigest()
    for node in native:
        Separate().visit(node)
        if node.name=='uipc_step':
            clock_asserts=[i for i,n in enumerate(node.body) if isinstance(n,ast.Assert)]
            if not clock_asserts:raise ValueError('Missing native control dt assertion')
            node.body[clock_asserts[0]+1:clock_asserts[0]+1]=ast.parse('_public_context=numerical_context(task)').body
            periods=[n for n in ast.walk(node) if isinstance(n,ast.Assign) and any(ast.unparse(t)=='task._multirate_period' for t in n.targets)]
            if len(periods)!=1:raise ValueError('Ambiguous native period latch')
            periods[0].value=ast.parse("120//_public_context['fem_hz']",mode='eval').body
        if any(isinstance(n,ast.Attribute) and n.attr=='_softgel_phase' for n in ast.walk(node)):
            raise ValueError('Private phase still controls native public numerics')
    ast.fix_missing_locations(tree)
    proof.update(native_numerical_functions_ast_sha256=before,
        public_native_solver_does_not_read_fixture_phase=True,
        public_context_missing_is_fatal=True,teacher_context_routing_preserved=True,
        context_provider_implemented=False,actor_ready=False)
    return tree,proof
