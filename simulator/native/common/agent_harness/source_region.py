"""Audited source-region handoff, retaining the frozen scene and cleanup.

Only the reviewed worker's main policy region is wrapped. A teacher calls
that region once; a public actor must never call it. This is not an arbitrary
source patcher or a way to change the environment's physics.
"""
import ast
import hashlib


class _Bindings(ast.NodeVisitor):
    def __init__(self):self.names=set()
    def visit_Name(self,node):
        if isinstance(node.ctx,ast.Store):self.names.add(node.id)
    def visit_Import(self,node):
        self.names.update(a.asname or a.name.split('.')[0] for a in node.names)
    def visit_ImportFrom(self,node):
        self.names.update(a.asname or a.name for a in node.names)
    def visit_FunctionDef(self,node):self.names.add(node.name)
    visit_AsyncFunctionDef=visit_FunctionDef
    def visit_ClassDef(self,node):self.names.add(node.name)
    def visit_Lambda(self,node):pass
    def visit_GeneratorExp(self,node):pass
    visit_ListComp=visit_GeneratorExp
    visit_SetComp=visit_GeneratorExp
    visit_DictComp=visit_GeneratorExp


def wrap_policy_region(source, *, expected_sha256, function, boundary_module,
                       arguments, required_calls):
    """Wrap one top-level try body; retain its original finally verbatim.

    Exact bytes must match the current frozen release. Pre-existing bindings
    stay nonlocal, including a replaced Controller captured by sensor code.
    The caller separately reviews setup, callbacks and scoring; the public
    executor's policy quarantine is still mandatory.
    """
    raw=source if isinstance(source,bytes) else source.encode('utf8')
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError('Frozen worker source hash mismatch')
    tree=ast.parse(raw);functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==function]
    if len(functions)!=1:raise ValueError('Expected one reviewed worker function')
    worker=functions[0];regions=[n for n in worker.body if isinstance(n,ast.Try) and n.finalbody]
    if len(regions)!=1:raise ValueError('Ambiguous main policy/finally boundary')
    region=regions[0]
    if region.handlers or region.orelse:raise ValueError('Unreviewed exception/else boundary')
    calls={ast.unparse(n.func) for stmt in region.body for n in ast.walk(stmt) if isinstance(n,ast.Call)}
    if not set(required_calls)<=calls:raise ValueError('Reviewed source policy markers missing')
    bindings=_Bindings()
    for arg in [*worker.args.posonlyargs,*worker.args.args,*worker.args.kwonlyargs]:bindings.names.add(arg.arg)
    if worker.args.vararg:bindings.names.add(worker.args.vararg.arg)
    if worker.args.kwarg:bindings.names.add(worker.args.kwarg.arg)
    for stmt in worker.body[:worker.body.index(region)]:bindings.visit(stmt)
    if not set(arguments)<=bindings.names:raise ValueError('Handoff argument not bound before policy')
    reserved={'_harness_frozen_policy','_harness_handoff'}
    if bindings.names&reserved:raise ValueError('Reserved handoff name already used')
    original_body=region.body
    nested=ast.FunctionDef(name='_harness_frozen_policy',
        args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=[ast.Nonlocal(names=sorted(bindings.names)),*original_body],decorator_list=[])
    call=ast.Return(value=ast.Call(func=ast.Name(id='_harness_handoff',ctx=ast.Load()),
        args=[ast.Name(id='_harness_frozen_policy',ctx=ast.Load()),
              *[ast.Name(id=n,ctx=ast.Load()) for n in arguments]],keywords=[]))
    region.body=[ast.ImportFrom(module=boundary_module,names=[ast.alias(name='handoff',asname='_harness_handoff')],level=0),nested,call]
    ast.fix_missing_locations(tree)
    proof=dict(source_sha256=expected_sha256,function=function,
        region_first_line=original_body[0].lineno,region_last_line=original_body[-1].end_lineno,
        original_finally_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=region.finalbody,type_ignores=[])).encode()).hexdigest(),
        original_finally_preserved=True,original_setup_preserved=True,
        private_policy_callable_is_not_an_executor_input=True)
    return tree,proof
