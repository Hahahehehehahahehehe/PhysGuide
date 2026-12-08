"""Native-tick recording fixes; never choose a row by its task outcome."""


def canonical_friction_rows(rows,dt=1/120):
    """Keep the first physical sample, rejecting conflicting duplicate poses.

    A forced final capture used to recompute velocity without a physical step.
    Only a same-position duplicate with the original velocity or zero is a
    recognized bookkeeping duplicate. Real adjacent-tick derivatives are
    checked before any time-window selection or success predicate is applied.
    """
    import math
    unique={};duplicates=0
    for row in rows:
        step=row['step']
        if not isinstance(step,int):raise ValueError('Noninteger native friction tick')
        for key in ['position_m','velocity_m_s']:
            if len(row[key])!=3 or not all(math.isfinite(v) for v in row[key]):
                raise ValueError('Invalid native friction measurement')
        if step in unique:
            first=unique[step]
            if max(abs(a-b) for a,b in zip(first['position_m'],row['position_m']))>1e-12:
                raise ValueError('Conflicting positions at one native friction tick')
            if not (all(abs(v)<=1e-12 for v in row['velocity_m_s']) or
                    max(abs(a-b) for a,b in zip(first['velocity_m_s'],row['velocity_m_s']))<=1e-12):
                raise ValueError('Unrecognized duplicate native friction derivative')
            duplicates+=1
        else:unique[step]=row
    ordered=[unique[k] for k in sorted(unique)]
    for previous,current in zip(ordered,ordered[1:]):
        if current['step']!=previous['step']+1:continue
        derivative=[(a-b)/dt for a,b in zip(current['position_m'],previous['position_m'])]
        if max(abs(a-b) for a,b in zip(derivative,current['velocity_m_s']))>1e-9:
            raise ValueError('Native friction velocity does not match adjacent measured poses')
    return ordered,dict(duplicate_rows=duplicates,first_physical_tick_retained=True,
        measured_adjacent_tick_derivatives_verified=True,task_success_used_to_select_rows=False)


def idempotent_friction_capture(tree,raw,proof):
    """Retain forced RGB/tactile capture; do not resample private kinematics."""
    import ast,copy,hashlib
    expected='84feaee88940182595db4e7b3bdc33bd5a235b283a80f3ec6c7a7fb318506f4a'
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise RuntimeError('Unreviewed A friction capture source')
    tree=copy.deepcopy(tree)
    captures=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='capture']
    if len(captures)!=1:raise RuntimeError('A friction capture owner changed')
    fn=captures[0]
    start=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and
        [ast.unparse(t) for t in n.targets]==['velocity'])
    end=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Expr) and
        isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='private.append')
    if end-start!=2:raise RuntimeError('A friction kinematic capture layout changed')
    check=ast.parse('''
if private and private[-1]['step']==env.step_count:
    if not np.array_equal(np.asarray(private[-1]['position_m']),pose):
        raise RuntimeError('Different measured poses at one native friction tick')
else:
    pass
''').body[0]
    check.orelse=fn.body[start:end+1]
    fn.body[start:end+1]=[check]
    return ast.fix_missing_locations(tree),dict(proof,native_private_capture_idempotent=True,
        forced_native_RGB_and_tactile_capture_preserved=True,robot_actions_and_score_unchanged=True)
