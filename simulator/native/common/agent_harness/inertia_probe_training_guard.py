"""Read-only training/acquisition identity guard; never advances physics."""
import hashlib,json,math
from pathlib import Path

PROTOCOL='measured-speed-damped-torque-v2'
SOURCE_ID='7ac7fcbff2c2ac01367b23907a2ac6cf2071e7ed7bbfc9e0c6b84f6c551cd107'
CHECKPOINT='0d324da5b7be1d68a73db11cab53f6e4b8a57b40d944426cff20e48fb0378ac2'
MANIFEST='64da3b0f8b1b258723abe34ca295154acfc2d458709641bbd540b7b243306289'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def require(ok,message):
    if not ok:raise ValueError('Inertia training-probe mismatch: '+message)

def validate_registration(fixed,authority,profile):
    require(authority['source_id']==SOURCE_ID,'training acquisition source')
    require(authority['training_manifest_sha256']==MANIFEST,'training manifest identity')
    require(authority['training_rows']==225 and len(authority['training_audit_sha256'])==225,'225 training audits')
    require(fixed['source_id']==SOURCE_ID and fixed['source_manifest_sha256']==SOURCE_ID,'registered source')
    require(fixed['protocol']==PROTOCOL,'registered protocol')
    require(fixed['source_sha256']==authority['source_sha256'],'complete acquisition source map')
    require(profile['checkpoint_sha256']==authority['checkpoint_sha256']==CHECKPOINT,'estimator checkpoint')
    require(profile['identity']['manifest_sha256']==MANIFEST,'estimator dataset identity')
    require(profile['input_policy']==authority['input_policy'] and profile['policy_sha256']==authority['input_policy_sha256'],'estimator frame selection')

def verify(code,*,source=None,manifest_path=None,predictor_root=None,settings=None,out=None):
    code=Path(code)
    config_dir = code / 'configs'
    authority_path = config_dir / 'inertia-training-authority.json'
    if not authority_path.is_file():
        candidates = [p for p in config_dir.glob('inertia-training-authority-*.json')
                      if sha(p) == '4fd10dcfddd11628f0152f3c35ebf3fc9bf0b00a78ee20582fa3508bca7dd5b5']
        require(len(candidates) == 1, 'recorded acquisition authority')
        authority_path = candidates[0]
    authority = read(authority_path)
    fixed=read(manifest_path or code/'configs/inertia-fixed-probe.json')
    profile=read(code/'configs/stage-priority-predictor-profile.json')
    validate_registration(fixed,authority,profile)
    base=Path(source or fixed['source'])
    for name,digest in authority['source_sha256'].items():
        require(sha(base/name)==digest,'source file '+name)
    if predictor_root is not None:
        f=Path(predictor_root)/'manifest.json'
        require(sha(f)==MANIFEST,'mounted estimator manifest')
        rows=[r for r in read(f)['episodes'] if r['task']=='inertia']
        require({r['id']:r['audit_sha256'] for r in rows}==authority['training_audit_sha256'],'mounted training episode audits')
    if settings is not None:
        for name,value in authority['probe_settings'].items():
            require(name in settings and math.isclose(float(settings[name]),float(value),rel_tol=0,abs_tol=1e-12),'probe setting '+name)
    result=dict(passed=True,protocol=PROTOCOL,source_id=SOURCE_ID,checkpoint_sha256=CHECKPOINT,
                training_manifest_sha256=MANIFEST,source_files_verified=len(authority['source_sha256']),
                training_rows=225,physics_steps_advanced=0)
    if out is not None:Path(out,'inertia-training-version-before.json').write_text(json.dumps(result,indent=2))
    return result

def verify_completed(out):
    out=Path(out);before=read(out/'inertia-training-version-before.json')
    require(before.get('passed') and before['source_id']==SOURCE_ID,'before-probe proof')
    q=read(out/'live-original-probe-quality.json');e=read(out/'compliant-excitation.json')
    require(q.get('valid') is True and q['checkpoint_recipe_source_id']==SOURCE_ID,'executed source and original quality')
    require(e['protocol']==PROTOCOL and e['native_return_passed'] is True,'executed v2 and return')
    for name,value in dict(command_torque_cap_nm=.02,sinusoidal_torque_amplitude_nm=.016,
        continuous_velocity_damping_nm_s_rad=.08,centering_spring_nm_rad=.02,
        return_spring_nm_rad=.1,return_damping_nm_s_rad=.08,commanded_frequency_hz=1.,cycles=2).items():
        require(math.isclose(float(e[name]),value,rel_tol=0,abs_tol=1e-12),'executed parameter '+name)
    require(e.get('stop_reason') is None,'original v2 quality stop')
    expected='7498cf1ac0fa97c8869e22f10f7e897545f4e127e4f40d3cfe4731c0de32838c'
    require(q['source_sha256']['deploy/probe_inertia_compliant_excitation.py']==expected,'actual excitation SHA')
    proof=dict(passed=True,protocol=PROTOCOL,source_id=SOURCE_ID,actual_excitation_sha256=expected,
               original_quality_sha256=sha(out/'live-original-probe-quality.json'),
               actual_protocol_sha256=sha(out/'compliant-excitation.json'),physics_steps_advanced=0)
    (out/'inertia-training-version-after.json').write_text(json.dumps(proof,indent=2));return proof
