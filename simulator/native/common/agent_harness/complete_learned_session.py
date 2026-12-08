"""One engineering c03 probe -> E130 -> autonomous main, on the same native scene.

The probe reference program is copied byte-for-byte from its actual training
acquisition release. Main motion remains the existing common executor. Nothing
in this module computes main-task actions or gives object coordinates to policy.
"""
import ast
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .live_session import LiveSession
from .stage_priority_predictor import CHECKPOINT_SHA, SENSOR_KEYS, exclusive_json, profile_read


class LearnedSession(LiveSession):
    def __init__(self, harness, scene, **kwargs):
        if kwargs['task_name'] not in {'mass','com','industrial','payload','inhand'}:
            raise ValueError('Only this six-task engineering registration is admitted')
        if kwargs['task_name']=='industrial':kwargs['main_force_choices_n']=None
        kwargs.update(automatic_main=False, require_fixed_probe=False, fixed_probe_pool=None)
        super().__init__(harness, scene, **kwargs)
        harness.limits = replace(harness.limits, max_gripper_force_per_jaw_n=80.)
        from .v3_initial_sensors import ensure_capture_cadence
        ensure_capture_cadence(scene.task, 30.)
        self.public_goal.pop('probe_pool',None)
        self.public_goal.pop('probe_timing',None)
        self.public_goal['property_mode']='learned'
        self.public_goal['workflow']='The complete registered probe and frozen E130 prediction have finished. Control the same physical main task with the common public actions and predicted properties.'
        if self.task_name=='industrial':
            self.public_goal.pop('transport_force_per_jaw_n',None)
            self.public_goal.pop('selection_objective',None)
        self.public_goal['robot_protocol'] = __import__('agent_harness.v3_config', fromlist=['load_config']).load_config()['architecture']['profile_id']

    def predict(self):
        raise ValueError('Prediction is an environment prelude, not an Agent tool')

    def begin_main(self):
        raise ValueError('Main entry is owned by the completed environment prelude')

    def write_evidence(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        value = dict(task=self.task_name, stage=self.scene.stage, checkpoint_sha256=CHECKPOINT_SHA,
            live_agent_atoms=self.policy_kind == 'live_agent', policy_kind=self.policy_kind,
            scene_transitions=self.scene.transitions,
            original_scene_identity_preserved=self.scene._identity() == self.scene.initial,
            main_entry_authority='environment_after_c03_probe_and_E130_prediction',
            main_start_control_step=self.main_start.control_step if self.main_start else None,
            main_start_tcp_wxyz=list(self.main_start.tcp_wxyz) if self.main_start else None,
            termination_reason=self.termination_reason, environment_success=self.harness.environment_success,
            environment_failure=self.harness.environment_failure, environment_score_timing=self.harness.environment_score_timing,
            executions=self.executions, timing=self.ledger.snapshot(), evaluation_condition='learned_c03_E130',
            privileged_geometry_assistance_used=False, geometry_assistance_receipts=[],
            geometry_distance_observations=[], private_motor_or_teacher_inputs_used=False)
        (directory / 'live-session.json').write_text(json.dumps(value, indent=2))
        return value

