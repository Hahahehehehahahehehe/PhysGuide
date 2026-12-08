"""Retain the already-authorized mass/hand contact and baseline policies.

Only the current scene setup is adapted. Probe reference/controller files and
all native drive, material, solver and scoring values stay frozen.
"""
import ast
import importlib.util
import sys


def load(root,name,file):
    key='agent_harness.'+name
    spec=importlib.util.spec_from_file_location(key,root/'main-runtime/agent_harness'/file)
    module=importlib.util.module_from_spec(spec);sys.modules[key]=module
    spec.loader.exec_module(module)
    return module


def install(kind,root):
    from . import v3_integration
    if kind=='mass':
        policy=load(root,'_complete_mass_contacts','mass_hand_table_collision_ablation.py')
        original=v3_integration.configure_after_app
        def after_app():
            value=original()
            from mass_collision.task import MassCollisionTask
            setup=MassCollisionTask._setup_scene
            def scene(task,*args,**kwargs):
                value=setup(task,*args,**kwargs);policy.apply(task);return value
            MassCollisionTask._setup_scene=scene
            return value
        v3_integration.configure_after_app=after_app
    if kind=='inhand':
        rigid=load(root,'_complete_hand_rigid_contacts','inhand_table_contact_ablation.py')
        rigid.install()
        baseline=load(root,'_complete_hand_fem_baseline','inhand_fem_table_baseline.py')
        from . import inhand_free_scene,v3_backend
        original_after_app=v3_integration.configure_after_app
        def qualified_contact_setup():
            value=original_after_app()
            from inhand_pivot import probe_task
            baseline.install_contact_setup(probe_task)
            return value
        v3_integration.configure_after_app=qualified_contact_setup
        original_backend=v3_backend.from_task
        def from_task(task,**kwargs):
            backend=original_backend(task,**kwargs)
            baseline.qualify_initial_baseline(backend)
            return backend
        v3_backend.from_task=from_task
