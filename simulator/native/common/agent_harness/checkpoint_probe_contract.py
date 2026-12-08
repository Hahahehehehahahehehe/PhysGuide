"""Checkpoint acquisition physics are part of the sealed sensor contract.

The709d Youngs225/225 acquisition records used500um contact activation.
The latest25um insertion scene must not be advertised as that acquisition
by matching only the motor recipe and selected24 sensor frames.
"""
from pathlib import Path
import json
import math

CHECKPOINT='709d03cd5d2e98938ce2f62d92bf278e6e8dacde0511730f3a565f1de974e302'
YOUNGS_ACQUISITION={'contact.d_hat':.0005,'contact.eps_velocity':.001,
                    'linear_system.tol_rate':.001,'newton.velocity_tol':.001}

def validate_youngs_physics(actual,checkpoint):
    if checkpoint!=CHECKPOINT:raise ValueError('Unregistered Youngs checkpoint acquisition contract')
    errors={k:dict(expected=v,actual=actual.get(k)) for k,v in YOUNGS_ACQUISITION.items()
            if k not in actual or not math.isfinite(float(actual[k])) or not math.isclose(float(actual[k]),v,rel_tol=1e-10,abs_tol=0.)}
    return dict(checkpoint_sha256=checkpoint,expected=dict(YOUNGS_ACQUISITION),actual=dict(actual),
                valid=not errors,mismatches=errors,physics_changed=False)

def require_youngs_acquisition(task,checkpoint,directory):
    config=task.uipc_sim.sio.to_json()['__data__']['config']
    actual={k:float(config[k.split('.')[0]][k.split('.')[1]]) for k in YOUNGS_ACQUISITION}
    proof=validate_youngs_physics(actual,checkpoint)
    (Path(directory)/'live-probe-physics-contract.json').write_text(json.dumps(proof,indent=2))
    if not proof['valid']:
        raise RuntimeError('Checkpoint acquisition physics mismatch before Youngs probe: '+
            '; '.join(k+' expected='+str(v['expected'])+' actual='+str(v['actual']) for k,v in proof['mismatches'].items())+
            '. No physics or frame timing was changed to bypass this contract.')
    return proof
