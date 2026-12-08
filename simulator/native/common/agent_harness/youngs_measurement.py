"""Read-only Youngs post-physics measurements from the exact frozen source.

ContinuousFixture.step also selects robot commands. The public executor must
advance the native task directly and call only this measurement tail. FEM
cadence and the independent official scorer still require a reviewed port.
"""
import ast
import hashlib


def measurement_function(source,*,expected_sha256,namespace):
    raw=source if isinstance(source,bytes) else source.encode()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Frozen Youngs measurement source mismatch')
    tree=ast.parse(raw)
    fixture=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ContinuousFixture')
    step=next(n for n in fixture.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    anchors=[i for i,n in enumerate(step.body) if isinstance(n,ast.Assign) and ast.unparse(n)=='points = self.positions(\'cylinder\')']
    if len(anchors)!=1:raise ValueError('Youngs post-physics measurement boundary changed')
    tail=step.body[anchors[0]:]
    for stmt in tail:
        for node in ast.walk(stmt):
            if isinstance(node,ast.Attribute) and (ast.unparse(node).startswith(('self.ctrl.','self.task._robot_manager.')) or node.attr.startswith(('write_joint','set_joint'))):
                raise ValueError('Robot command leaked into Youngs measurement tail')
    prefix=ast.parse('''from stiffness.labels import normal_loads
self.step_count += 1
''').body
    function=ast.FunctionDef(name='measure_after_native_physics',args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg='self'),ast.arg(arg='started')],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=[*prefix,*tail],decorator_list=[])
    module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    scope=dict(namespace);exec(compile(module,'agent_harness/youngs_measurement.py','exec'),scope)
    return scope[function.name],dict(source_sha256=expected_sha256,
        native_measurement_tail_first_line=tail[0].lineno,native_measurement_tail_last_line=tail[-1].end_lineno,
        tail_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=tail,type_ignores=[])).encode()).hexdigest(),
        original_measurement_equations_preserved=True,controller_step_called=False,
        physical_qualification_passed=False)
