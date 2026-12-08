"""Registered physical trial atoms; policy supplies only the property name.

The native runner is bound by the environment to a reviewed, immutable probe
program. It cannot be an Agent-provided callable, action list or motor tape.
"""
import hashlib
import json
from pathlib import Path


class FixedProbePool:
    def __init__(self,*,task,registrations,runners,preparations=None,post_seal=None):
        if not registrations or set(registrations)!=set(runners):raise ValueError('Incomplete fixed probe registration')
        self.task=task;self.registrations={};self.runners=dict(runners);self.completed=set();self.active=False
        self.preparations=dict(preparations or {})
        self.post_seal=dict(post_seal or {});self.finalized=set()
        if set(self.post_seal)-set(runners) or any(not callable(x) for x in self.post_seal.values()):raise ValueError('Unregistered post-seal physical handoff')
        if set(self.preparations)-set(runners) or any(not callable(x) for x in self.preparations.values()):
            raise ValueError('Unregistered fixed trial preparation')
        for atom,value in registrations.items():
            if atom not in {'mass','friction','com','inertia','youngs'} or value['task']!=task or value['atom']!=atom:
                raise ValueError('Unregistered task/property probe')
            if not value.get('source_sha256') or not value.get('recipe_id'):
                raise ValueError('Fixed trial needs frozen source and recipe identities')
            if value.get('reads_GT') is not False or value.get('resets_scene') is not False:
                raise ValueError('A probe may neither inspect GT nor reconstruct the scene')
            if not callable(runners[atom]):raise TypeError('Missing environment-bound native executor')
            self.registrations[atom]=dict(value)

    def catalog(self):
        return {atom:{k:value[k] for k in ['task','atom','recipe_id','source_id','reads_GT','resets_scene']}
                for atom,value in self.registrations.items()}

    def _validate(self,atom):
        if self.active or atom not in self.runners or atom in self.completed:
            raise ValueError('Trial is active, completed or absent from this environment pool')
        registered=self.registrations[atom]
        # Verify immutable source bytes immediately before physical execution.
        root=Path(registered['source'])
        for name,expected in registered['source_sha256'].items():
            path=(root/name).resolve()
            if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise RuntimeError('Registered fixed probe source changed: '+name)
        return registered

    def prepare(self,atom):
        """Fixed physical inter-probe handoff, before the next sensor origin.

        This is part of the registered trial, not an Agent motion parameter.
        It must never reset or reconstruct a scene.
        """
        self._validate(atom)
        if atom in self.preparations:
            self.active=True
            try:self.preparations[atom]()
            finally:self.active=False

    def execute(self,atom):
        registered=self._validate(atom)
        self.active=True
        try:result=self.runners[atom]()
        finally:self.active=False
        if not isinstance(result,dict) or result.get('completed') is not True:
            raise RuntimeError('Fixed physical trial did not complete its registered sequence')
        self.completed.add(atom)
        return dict(atom=atom,recipe_id=registered['recipe_id'],source_id=registered['source_id'],
                    completed=True,agent_motion_parameters_accepted=False,scene_reset=False)

    def after_seal(self,atom):
        """Environment-owned handoff after immutable checkpoint input sealing."""
        if atom not in self.completed or self.active:raise ValueError('Trial not ready for post-seal handoff')
        if atom in self.finalized:return
        if atom in self.post_seal:
            self.active=True
            try:self.post_seal[atom]()
            finally:self.active=False
        self.finalized.add(atom)
