"""Bound the optional Youngs warm-start hint before crossing its native ABI.

This supplies no robot command, material value or score. An out-of-domain
initial guess is disabled; the original full Newton/CCD solve still runs.
"""
import ast
import copy


A_MULTIRATE_SHA256='cd155a8ba7c405dfcf2f21cdb848467048a471018c55845453c53965b091faf7'


def install_original_a():
    """Guard A's actual ABI caller; A does not use youngs_cadence's overlay.

    Patch only the in-memory function in a newly versioned entry bundle. The
    frozen collection file and every full physical solve remain unchanged.
    """
    import hashlib
    from pathlib import Path
    from deploy import joint8_softgel_multirate as module
    raw=Path(module.__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=A_MULTIRATE_SHA256:
        raise RuntimeError('Unreviewed original A warm-hint caller')
    if getattr(module.install,'a_native_warm_domain_guard',False):
        return dict(module.install.a_native_guard_proof)
    tree,proof=guarded(ast.parse(raw),dict(original_A_source_sha256=A_MULTIRATE_SHA256,
        caller='deploy.joint8_softgel_multirate.install'))
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install']
    if len(functions)!=1:raise RuntimeError('Original A numerical install owner changed')
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),
                 str(module.__file__),'exec'),module.__dict__)
    module.install.a_native_warm_domain_guard=True
    module.install.a_native_guard_proof=proof
    return dict(proof)


def guarded(tree,proof):
    tree=copy.deepcopy(tree);counts={'setter':0,'readback':0}
    class Guard(ast.NodeTransformer):
        def visit_Expr(self,node):
            if ast.unparse(node.value)!='setter(*shift.tolist(), int(warm_enabled))':
                return self.generic_visit(node)
            counts['setter']+=1
            return [*ast.parse('''
if not np.isfinite(shift).all():
    raise RuntimeError('Nonfinite native warm-start translation')
warm_candidate_norm_m=float(np.linalg.norm(shift))
warm_domain_fallback=float(np.dot(shift,shift))>1e-6
if warm_domain_fallback:
    warm_enabled=False
    shift=np.zeros(3)
''').body,node]
        def visit_Assign(self,node):
            if [ast.unparse(t) for t in node.targets]==['proof'] and ast.unparse(node.value)=='json.loads(warm_read().decode())':
                counts['readback']+=1
                return [node,*ast.parse('proof.update(candidate_translation_norm_m=warm_candidate_norm_m,domain_fallback=warm_domain_fallback)').body]
            return self.generic_visit(node)
    tree=Guard().visit(tree)
    if counts!={'setter':1,'readback':1}:raise RuntimeError('Native warm-hint ABI boundary changed: '+repr(counts))
    ast.fix_missing_locations(tree)
    return tree,dict(proof,numerical_warm_hint_domain_guard=True,
        maximum_hint_translation_m=.001,invalid_hint='Disabled, unchanged full physical solve',
        robot_material_clock_scoring_and_convergence_tolerances_unchanged=True)


def install():
    from . import youngs_cadence
    original=youngs_cadence.pure_cadence_overlay
    if getattr(original,'baseline_warm_domain_guard',False):return
    def safe(*a,**kw):return guarded(*original(*a,**kw))
    safe.baseline_warm_domain_guard=True
    youngs_cadence.pure_cadence_overlay=safe
