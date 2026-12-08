"""Published payload mass/COM trials in the one current main-task scene.

Only original robot controllers, probe functions and the finite damped finger
driver are compiled. Placement, hidden properties and task scoring are absent.
"""
import ast
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

from .fixed_com_probe import selected,record_external_interval
from .fixed_probe_pool import FixedProbePool
from .probe_driver_owner import native_gripper_port


def optical_rendering_equivalent(probe_raw,main_raw):
    """Allow only the main source's extra read-only projection-mask evidence."""
    probe=ast.parse(probe_raw);main=ast.parse(main_raw)
    for node in ast.walk(main):
        if isinstance(node,ast.FunctionDef) and node.name=='compute_indentation_depth':
            node.body=[n for n in node.body if not (
                isinstance(n,ast.Assign) and len(n.targets)==1 and
                ast.unparse(n.targets[0])=='self.projection_mask' and
                ast.unparse(n.value)=='mask.copy()')]
    return ast.dump(probe,include_attributes=False)==ast.dump(main,include_attributes=False)


def _code_signature(code):
    from types import CodeType
    return (code.co_code,tuple(_code_signature(v) if isinstance(v,CodeType) else v for v in code.co_consts),
        code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,code.co_argcount,code.co_kwonlyargcount)


def _source_function_code(raw,path,name):
    from types import CodeType
    compiled=compile(raw,str(path),'exec')
    def find(code):
        for value in code.co_consts:
            if isinstance(value,CodeType):
                if value.co_name==name:return value
                nested=find(value)
                if nested is not None:return nested
    found=find(compiled)
    if found is None:raise RuntimeError('Missing frozen optical function: '+name)
    return found


def verified_optical_install_source(installer,expected_sha256,*,source_file=None,allowed_hook_sha256=()):
    # Native recording wraps the installer to preserve its N0 baseline gate.
    # Verify the exact wrapper bytecode/source, then keep calling the wrapper.
    original=installer;hooks=[]
    for _ in range(4):
        delegated=(getattr(original,'__kwdefaults__',None) or {}).get('_original')
        if delegated is None:break
        path=Path(original.__code__.co_filename);raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        if (digest not in allowed_hook_sha256 or original.__code__.co_name!='installed' or
            _code_signature(original.__code__)!=_code_signature(_source_function_code(raw,path,'installed'))):
            raise RuntimeError('Unregistered optical recording hook')
        hooks.append(digest);original=delegated
    else:raise RuntimeError('Optical recording wrapper chain is not bounded')
    source=Path(source_file or original.__code__.co_filename);raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise RuntimeError('Unregistered probe optical calibration source')
    if _code_signature(original.__code__)!=_code_signature(_source_function_code(raw,source,original.__code__.co_name)):
        raise RuntimeError('Optical installer differs from its frozen function body')
    return source,hooks


def establish_unloaded_optics(task,backend,*,installer,expected_sha256,directory,atom,
        source_file=None,allowed_hook_sha256=()):
    """Refresh the published unloaded optical reference; preserve native recording."""
    source,hooks=verified_optical_install_source(installer,expected_sha256,source_file=source_file,
        allowed_hook_sha256=allowed_hook_sha256)
    task.reaction_bridge.retrieve();pads=list(task.reaction_bridge.last.values())
    if len(pads)!=2 or any(not math.isfinite(p['contact_force_norm_N']) or p['contact_force_norm_N']>.05 for p in pads):
        raise RuntimeError('Optical reference requires genuinely unloaded fingers')
    before=backend.read();metadata=installer(task);after=backend.read()
    if before!=after:
        raise RuntimeError('Optical calibration advanced physics or changed robot state')
    result=dict(atom=atom,source_sha256=expected_sha256,control_step=before.control_step,
        physics_advanced=False,robot_state_changed=False,unloaded_force_limit_n=.05,
        actual_contact_force_norm_n=[p['contact_force_norm_N'] for p in pads],metadata=metadata,
        recording_hook_sources=hooks,original_recording_hook_preserved=True)
    (Path(directory)/(atom+'-optical-reference.json')).write_text(json.dumps(result,indent=2))
    return result


class TrialView:
    def __init__(self,task,backend,settings):
        object.__setattr__(self,'_task',task);object.__setattr__(self,'_backend',backend)
        object.__setattr__(self,'settings',settings)
    def __getattr__(self,name):
        if name in {'beam','can','mass_audit','platform_design','actual_com_local','mass_kg','physical_properties','origin'}:
            raise RuntimeError('Fixed trial cannot inspect object ground truth')
        return getattr(self._task,name)
    def __setattr__(self,name,value):
        if name not in {'probe_motion_private','damped_gripper_command'}:
            raise RuntimeError('Unregistered trial state write: '+name)
        setattr(self._task,name,value)
    def _step(self,**kwargs):
        before=self._backend.read();value=self._task._step(**kwargs);after=self._backend.read()
        record_external_interval(self._backend,before,after)
        return value


def compile_trial(root):
    """Isolated source scopes prevent legacy imports reaching main policies."""
    import numpy as np
    root=Path(root);scope=dict(np=np,math=math,json=json,Path=Path,__name__='registered_payload_trial')
    def load(name,*,functions=(),classes=(),namespace=None):
        target=scope if namespace is None else namespace;path=root/name
        exec(compile(selected(path.read_bytes(),functions=functions,classes=classes),str(path),'exec'),target)
        return target
    load('payload_balance/atomic_v1/friction_control.py',classes=['Controller'])
    scope['FrictionController']=scope.pop('Controller')
    load('payload_balance/atomic_v1/balance_control.py',classes=['Controller'])
    scope['BalanceController']=scope.pop('Controller')
    load('payload_balance/atomic_v1/stiffness_actions.py',classes=['Controller'],functions=['smooth_line'])
    mass=dict(scope);load('payload_balance/atomic_v1/mass_collision_actions.py',functions=['probe'],namespace=mass)
    com=dict(scope,Controller=scope['BalanceController'])
    load('payload_balance/atomic_v1/balance_actions.py',functions=['probe','pitch'],namespace=com)
    driver_path=root/'deploy/probe120_damped_driver.py'
    constants=[n for n in ast.parse(driver_path.read_bytes()).body if isinstance(n,ast.Assign) and
               len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in {'DAMPING','POSITION_STIFFNESS'}]
    if {n.targets[0].id for n in constants}!={'DAMPING','POSITION_STIFFNESS'}:
        raise ValueError('Published payload finger calibration constants changed')
    exec(compile(ast.fix_missing_locations(ast.Module(body=constants,type_ignores=[])),str(driver_path),'exec'),scope)
    load('deploy/probe120_damped_driver.py',classes=['Driver'])
    return mass,com,scope['Driver']


def build(task,backend,*,source,manifest,directory,capture):
    import numpy as np
    root=Path(source);directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if manifest['task']!='payload' or set(manifest['atoms'])!={'mass','com'}:
        raise ValueError('Wrong payload fixed trial registration')
    for name,digest in manifest['source_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Frozen payload trial changed: '+name)
    mass,com,Driver=compile_trial(root)
    from friction import tactile_optics as optics
    optics_name='friction/tactile_optics.py'
    if optics_name not in manifest['source_sha256']:
        raise ValueError('Payload trial must register its original sensor calibration source')
    main_sources=json.loads((Path(__file__).parent/'controllers.final.lock.json').read_text())['tasks']['payload']['source_sha256']
    main_optics_sha=main_sources[optics_name]
    optics_hooks={h for n,h in main_sources.items() if n in ['deploy/main8_collect_recording.py','deploy/main8_collect_recording_30_v1.py']}
    loaded_optics=Path(optics.__file__).read_bytes()
    if hashlib.sha256(loaded_optics).hexdigest()!=main_optics_sha or not optical_rendering_equivalent((root/optics_name).read_bytes(),loaded_optics):
        raise RuntimeError('Current optical rendering differs from the registered training probe')
    base=json.loads((root/'configs/payload-balance-arm-v1.json').read_text())
    # Geometry comes from the current scene, never an archived object pose.
    common={k:task.settings[k] for k in ['max_control_steps','open_joint_m']}
    common.update({k:base[k] for k in ['gripper_actuator','com_gripper_actuator']})
    keys={'mass':['open_joint_m','grasp_joint_m','probe_lift_m','probe_motion_m','probe_hold_s','probe_speed_m_s','probe_acceleration_m_s2'],
          'com':['open_joint_m','gripper_target_joint_m','probe_lift_m','probe_pitch_deg','probe_pitch_duration_s']}
    configs={'mass':'configs/mass-collision-curling-impulse-servo-v5.json','com':'configs/balance-candidate-v2.json'}
    views={}
    for atom in keys:
        recipe=json.loads((root/configs[atom]).read_text())
        views[atom]=TrialView(task,backend,{**common,**{k:recipe[k] for k in keys[atom]}})
    initial_step=task.step_count;controllers={};done=set();driver=None;release_owner=None

    def unloaded_ready():
        task.reaction_bridge.retrieve();pads=list(task.reaction_bridge.last.values())
        return len(pads)==2 and max(p['contact_force_norm_N'] for p in pads)<=.05

    def unloaded():
        if not unloaded_ready():
            raise RuntimeError('Published payload trial baseline needs genuinely unloaded fingers')

    @contextmanager
    def driven(atom):
        nonlocal driver
        view=views[atom];bridge=task.reaction_bridge
        # The released native main plant already has this physical drive.
        # Reject a different drive instead of silently converting the plant.
        native=backend.drive_snapshot();master=backend.finger_ids[0]
        if abs(native['stiffness'][master])>1e-6 or abs(native['damping'][master]-8000.)>1e-6:
            raise RuntimeError('Payload fixed trial requires its published K0/D8000 native finger drive')
        for i in backend.arm_ids:
            if abs(native['stiffness'][i]-400.)>1e-6 or abs(native['damping'][i]-80.)>1e-6:
                raise RuntimeError('Payload fixed trial requires native arm400/80')
        if driver is None:driver=Driver(view,directory,'payload')
        driver.task=view
        apply=bridge.apply
        def applied(*args,**kwargs):
            if release_owner is None:driver.update()
            else:release_owner()
            return apply(*args,**kwargs)
        bridge.apply=applied
        try:
            with native_gripper_port(task,directory):yield
        finally:bridge.apply=apply;driver.save()

    def controller(atom):
        scope=mass if atom=='mass' else com;ctrl=scope['Controller'](views[atom]);ctrl.initial_step=initial_step
        task.active_controller=ctrl;controllers[atom]=ctrl;return ctrl

    def prepare_mass():
        if done:raise ValueError('The published payload trial order is mass then COM')
        unloaded()
        establish_unloaded_optics(task,backend,installer=optics.install_fem_optics,
            expected_sha256=main_optics_sha,directory=directory,atom='mass',source_file=optics.__file__,allowed_hook_sha256=optics_hooks)

    def prepare_com():
        nonlocal release_owner
        if done!={'mass'}:raise ValueError('The published COM trial follows the completed mass trial')
        from sim.tcp import get_tcp_pose
        ctrl=controllers['mass'];task.active_controller=ctrl
        with driven('mass'):
            ctrl.phase='between_atoms_lower'
            target=np.asarray([*task.settings['object_origin_xy_m'],float(task.cfg.uipc_sim.ground_height)+task.settings['beam_size_m'][2]/2+.0001])
            mass['smooth_line'](ctrl,target-get_tcp_pose(ctrl.rm).p,.08,.5)
            # The old aperture recipe jumps its reference from a deep loaded
            # target to measured q. Driver.update clears contact memory on that
            # jump and can command -.02m/s (160N) while "opening". First unload
            # through a finite physical force ramp with a single command owner.
            import torch
            from .damped_release import DampedRelease
            rm=task._robot_manager;robot=rm.robot;ids=rm._gripper_ids
            # A zero damping-drive velocity can leave one pad lightly touching
            # the supported object. After unloading the closing force, separate
            # physically at0.5mm/s per finger until both actual force norms meet
            # the unchanged baseline gate. This is not a wait for contact to
            # disappear while commanding no separation.
            release=DampedRelease(driver.loads(),8000.,.75,ctrl.dt,driver.effort_limit,
                separation_speed_per_finger_m_s=.0005)
            records=[]
            def unloading():
                command=release.next();actual=robot.root_physx_view.get_dof_positions()[0,ids]
                q=torch.full_like(actual,float(actual.mean()));v=torch.full_like(q,command['velocity_per_finger_m_s'])
                rm.set_gripper(q,vel=v,force=False)
                records.append(dict(command,control_step=task.step_count,actual_force_per_jaw_n=driver.loads()))
            ctrl.phase='between_atoms_unload';release_owner=unloading
            try:
                for _ in range(math.ceil(1.75/ctrl.dt)):
                    ctrl.step()
                    if release.elapsed_s>=.75 and unloaded_ready():break
                else:raise RuntimeError('Physical payload unloading did not reach the original unloaded threshold')
            finally:
                release_owner=None
                (directory/'physical-unload-readback.json').write_text(json.dumps(dict(
                    protocol='finite-damped-smooth-force-release-v2-physical-separation',samples=records,
                    state_writes=False,native_gains_or_limits_changed=False),indent=2))
            unloaded()
            driver.previous_goal=float(robot.data.joint_pos_target[0,ids].mean())
            driver.contact_position=None;driver.contact_age=0.
            ctrl.phase='between_atoms_release';ctrl.aperture(task.settings['open_joint_m'],speed=.004)
            ctrl.phase='between_atoms_settle';unloaded()
            # Original preset handoff retains native K0/D8000 and clears only
            # this driver's contact-reference memory, not any physical state.
            driver.contact_position=None;driver.contact_age=0.;driver.task=views['com']
            driver.set_gains('unloaded_atom_transition:com');ctrl.hold(.5)
        unloaded()
        establish_unloaded_optics(task,backend,installer=optics.install_fem_optics,
            expected_sha256=main_optics_sha,directory=directory,atom='com',source_file=optics.__file__,allowed_hook_sha256=optics_hooks)

    def run(atom):
        ctrl=controller(atom);task.active_atom=atom
        try:
            with driven(atom):
                if atom=='mass':
                    ctrl.phase='initial_settle';capture();ctrl.hold(.15);mass['probe'](views[atom],ctrl);capture()
                else:
                    com['probe'](views[atom],ctrl,lambda _task,force=False:capture())
                    (directory/'com-motion-private.json').write_text(json.dumps(task.probe_motion_private,indent=2))
        finally:task.active_atom=None
        done.add(atom);return dict(completed=True)

    registrations={a:dict(manifest,atom=a,source=str(root),reads_GT=False,resets_scene=False) for a in ['mass','com']}
    return FixedProbePool(task='payload',registrations=registrations,
        preparations={'mass':prepare_mass,'com':prepare_com},runners={a:lambda a=a:run(a) for a in ['mass','com']})
