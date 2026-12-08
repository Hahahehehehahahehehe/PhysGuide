"""One versioned robot configuration; no task/phase/environment selectors."""
import hashlib
import json
import math
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1]/'reports/controller-consistency-20261031/unified-executor-v3-candidate-03.json'


def load_config():
    c=json.loads(CONFIG_PATH.read_text())
    assert c['architecture']['task_controller_overrides_allowed'] is False
    assert c['robot_plant']['follower_K_D_effort']==[0,0,0]
    assert c['robot_plant']['mimic_sync_tolerance_m']==.0001
    assert c['gripper']['hardware_master_effort_cap_n']==200
    assert c['gripper']['force_mode']['candidate_positive_force_range_per_jaw_n']==[.5,80]
    assert type(c['robot_plant']['articulation_position_iterations']) is int and 1<=c['robot_plant']['articulation_position_iterations']<=255
    assert type(c['robot_plant']['articulation_velocity_iterations']) is int and 0<=c['robot_plant']['articulation_velocity_iterations']<=255
    D=c['gripper']['force_mode']['master_D_ns_m']
    if not math.isfinite(D) or D<=0:raise ValueError('Common native damping must be finite and positive')
    return c


def config_identity():
    return dict(path=str(CONFIG_PATH),sha256=hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                profile_id=load_config()['architecture']['profile_id'])
