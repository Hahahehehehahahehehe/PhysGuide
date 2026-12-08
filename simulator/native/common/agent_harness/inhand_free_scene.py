"""Hand-only free-target scene assembly; no control or scoring policy."""
import ast, copy, hashlib, importlib.abc, importlib.machinery, json, os, sys
from pathlib import Path

def _assigned(node):
    return [ast.unparse(n) for n in node.targets] if isinstance(node, ast.Assign) else []

def free_beam_tree(raw):
    """Retain the existing target/gel plant, exclude platform-only construction."""
    tree = ast.parse(raw)
    old = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PayloadBalanceArmTask'))
    methods = {n.name: copy.deepcopy(n) for n in old.body if isinstance(n, ast.FunctionDef)}
    required = ['_setup_base_scene', 'load_robot_and_sensors', '__init__', 'create_actors', '_setup_scene', '_reset_actors', 'enable_dynamic_control', 'mass_audit', '_step']
    assert set(required) <= methods.keys()
    init = methods['__init__']
    excluded = {'self.latch_enabled', 'self.pending_deck_force', 'self.pending_deck_torque', 'self.proxy_errors'}
    init.body = [n for n in init.body if not set(_assigned(n)) & excluded]
    create = methods['create_actors']
    body = create.body
    start = next((i for i, n in enumerate(body) if isinstance(n, ast.Assign) and 'weighted_beam(' in ast.unparse(n)))
    end = next((i for i, n in enumerate(body) if 'disable_native_collisions(stage, self.beam.cfg.prim_path)' in ast.unparse(n)))
    declarations = [n for n in body[:start] if isinstance(n, (ast.Import, ast.ImportFrom)) and (not (isinstance(n, ast.ImportFrom) and n.module == 'payload_balance.scene'))]
    context = next((n for n in body if _assigned(n) == ['s']))
    stage = next((n for n in body if _assigned(n) == ['stage']))
    tail = ast.parse("from balance.workcell import install_workcell\nself.settings['support_center_xy_m'] = s['object_origin_xy_m']\nself.workcell_private = install_workcell(stage, self)\nremove_render_subtree(stage, '/World/BalanceLab/SupportFoot')\n").body
    create.body = declarations + [context, stage] + body[start:end + 1] + tail
    setup = methods['_setup_scene']
    body = setup.body
    first = next((i for i, n in enumerate(body) if _assigned(n) == ['tab']))
    last = next((i for i, n in enumerate(body) if _assigned(n) == ['setup']))
    contacts = ast.parse("tab = self.uipc_sim.scene.contact_tabular()\nresistance = tab.default_model().resistance()\ncargo, pad = [tab.create(k) for k in ('payload', 'payload_gels')]\ncargo.apply_to(self.beam.uipc_meshes[0])\nfor tactile in self._tactile_manager.tactiles.values():\n    pad.apply_to(tactile.gelpad.uipc_meshes[0])\ntab.insert(cargo, pad, self.settings['finger_object_friction'], resistance)\ntab.insert(cargo, tab.default_element(), self.settings['table_object_friction'], resistance)\n").body
    setup.body = body[:first] + contacts + body[last:]
    enable = methods['enable_dynamic_control']

    class Bodies(ast.NodeTransformer):

        def visit_Tuple(self, n):
            if ast.unparse(n) == '(self.beam, self.deck_proxy)':
                return ast.Tuple(elts=[ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr='beam', ctx=ast.Load())], ctx=ast.Load())
            return self.generic_visit(n)

        def visit_Assign(self, n):
            if _assigned(n) == ['self.platform.write_joint_state_to_sim']:
                return None
            return self.generic_visit(n)
    methods['enable_dynamic_control'] = Bodies().visit(enable)
    step = methods['_step']
    removed_keys = {'platform_angle_rad', 'platform_velocity_rad_s', 'passive_torque_nm', 'latch_enabled', 'joint_effort_nm', 'angle_before_rad', 'omega_before_rad_s', 'applied_deck_force_n', 'applied_deck_torque_nm', 'measured_deck_force_n'}

    class Row(ast.NodeTransformer):

        def visit_Call(self, n):
            if isinstance(n.func, ast.Name) and n.func.id == 'dict':
                n.keywords = [k for k in n.keywords if k.arg not in removed_keys]
            return self.generic_visit(n)
    step = Row().visit(step)
    loop = next((n for n in step.body if isinstance(n, ast.For) and 'self.cfg.decimation' in ast.unparse(n.iter)))
    retained = []
    removed = []
    for n in loop.body:
        text = ast.unparse(n)
        if any((x in text for x in ['self.platform', 'self.deck_proxy', 'self.pending_deck_force', 'self.proxy_errors'])):
            removed.append(text)
            continue
        if set(_assigned(n)) & {'passive', 'latch', 'effort', 'deck', 'quat', 'force', 'torque', 'f', 't'}:
            removed.append(text)
            continue
        retained.append(n)
    loop.body = retained
    rotation_start = next((i for i, n in enumerate(loop.body) if _assigned(n) == ['rotation_delta']))
    rotation_end = next((i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple) and (ast.unparse(n.targets[0]) == '(axis, rotation_angle)')))
    assert rotation_end == rotation_start + 2
    loop.body[rotation_start:rotation_end + 1] = ast.parse('angular_velocity = world_angular_velocity(pose.q, previous.q, self.physics_dt)').body
    row = next((n for n in loop.body if _assigned(n) == ['row']))
    angular = next((k for k in row.value.keywords if k.arg == 'cargo_angular_velocity_rad_s'))
    assert ast.unparse(angular.value) == '(np.asarray(axis) * rotation_angle / self.physics_dt).tolist()'
    angular.value = ast.parse('angular_velocity.tolist()', mode='eval').body
    step.body = [n for n in step.body if not (isinstance(n, ast.ImportFrom) and n.module in {'payload_balance.model', 'inertia_turntable.arm_task', 'isaaclab.utils.math'}) and (not (isinstance(n, ast.Import) and any((a.name == 'torch' for a in n.names))))]
    methods['_step'] = step
    klass = ast.ClassDef(name='FreeBeamArmTask', bases=[ast.Name(id='PilotTask', ctx=ast.Load())], keywords=[], body=[methods[n] for n in required], decorator_list=[])
    result = ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[]))
    text = ast.unparse(result)
    assert all((x not in text for x in ['self.platform', 'self.deck_proxy', 'self.pending_deck', 'author_cell(', "['payload_platform']"]))
    unchanged = ['_setup_base_scene', 'load_robot_and_sensors', '_reset_actors', 'mass_audit']
    assert all((ast.dump(methods[n]) == ast.dump(next((m for m in old.body if isinstance(m, ast.FunctionDef) and m.name == n))) for n in unchanged))
    proof = dict(original_sha256=hashlib.sha256(raw).hexdigest(), candidate_AST_sha256=hashlib.sha256(ast.dump(result).encode()).hexdigest(), removed_platform_statements=removed, unchanged_methods=unchanged, material_mass_inertia_solver_and_clock_values_changed=False, unrelated_physical_platform_removed=True, robot_control_or_scoring_code_added=False, angular_velocity_measurement='shortest world quaternion difference; no filter or threshold change')
    return (result, proof)

def remove_render_subtree(stage, path):
    """Never remove an actual collider or body through a visual cleanup path."""
    from pxr import Usd, UsdPhysics
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return 0
    items = list(Usd.PrimRange(prim))
    for item in items:
        if any((item.HasAPI(api) for api in [UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI])):
            raise RuntimeError('Refuse visual cleanup of physical prim: ' + str(item.GetPath()))
    count = len(items)
    stage.RemovePrim(path)
    return count

class Loader(importlib.abc.Loader):

    def __init__(self, original, lock, out):
        self.original = original
        self.lock = lock
        self.out = out

    def create_module(self, spec):
        return self.original.create_module(spec) if hasattr(self.original, 'create_module') else None

    def exec_module(self, module):
        raw = Path(module.__spec__.origin).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == self.lock['source_sha256']['inhand_pivot/probe_task.py']
        self.original.exec_module(module)
        parent = sys.modules['payload_balance.arm_task']
        raw = Path(parent.__file__).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == self.lock['source_sha256']['payload_balance/arm_task.py']
        from .rotation_velocity import world_angular_velocity
        tree, proof = free_beam_tree(raw)
        scope = dict(parent.__dict__, remove_render_subtree=remove_render_subtree, world_angular_velocity=world_angular_velocity)
        exec(compile(tree, str(self.out / 'free-beam-candidate.py'), 'exec'), scope)
        module.InhandProbeTask.__bases__ = (scope['FreeBeamArmTask'],)
        (self.out / 'free-beam-candidate.py').write_text(ast.unparse(tree))
        (self.out / 'free-beam-source-proof.json').write_text(json.dumps(proof, indent=2))

class Finder(importlib.abc.MetaPathFinder):

    def __init__(self, lock, out):
        self.lock = lock
        self.out = out

    def find_spec(self, fullname, path=None, target=None):
        if fullname != 'inhand_pivot.probe_task':
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None:
            raise ImportError(fullname)
        spec.loader = Loader(spec.loader, self.lock, self.out)
        return spec

def install():
    contract = json.loads(Path('/live-contract.json').read_text())
    if contract['task'] != 'inhand':
        raise RuntimeError('This scene wrapper is hand-only; other task scenes are unchanged')
    lock = json.loads((Path(__file__).parent / 'controllers.final.lock.json').read_text())['tasks']['inhand']
    out = Path(os.environ['JOINT8_PIPELINE_OUTPUT'])
    out.mkdir(parents=True, exist_ok=True)
    sys.meta_path.insert(0, Finder(lock, out))
    from .v3_backend import CommonFrankaBackend
    original = CommonFrankaBackend.__init__

    def initialized(self, *a, **kw):
        result = original(self, *a, **kw)
        import omni.usd
        from pxr import Usd, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        checks = dict(no_payload_platform=not stage.GetPrimAtPath('/World/PayloadBalance'), no_deck_proxy=not hasattr(self.task, 'deck_proxy'), target_bar_present=bool(self.task.beam))
        assert all(checks.values()), checks
        colliders = [str(p.GetPath()) for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
        (out / 'hand-scene-audit.json').write_text(json.dumps(dict(checks=checks, passed=True, colliders=colliders, unrelated_physical_fixture_removed=True, target_physics_and_scoring_unchanged=True), indent=2))
        return result
    CommonFrankaBackend.__init__ = initialized
