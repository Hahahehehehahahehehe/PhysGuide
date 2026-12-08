"""Incremental execution of the original numerical score AST, no control."""
import ast
import copy
import hashlib
import inspect
import time
from functools import lru_cache


def install_inhand(session):
    """Cache pure per-native-row measurements; preserve every score call."""
    from . import inhand_score, inhand_preparation_score
    original=session.success_monitor
    observe,score_trace=original.functions
    tree=ast.parse((original.source/'inhand_pivot/model.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='observe')
    keys=set()
    for n in ast.walk(node):
        if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='settings':
            assert isinstance(n.slice,ast.Constant);keys.add(n.slice.value)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='settings':
            assert n.func.attr=='get' and isinstance(n.args[0],ast.Constant);keys.add(n.args[0].value)
    assert keys=={'score_all_angular_axes','grip_x_m','grip_migration_axes'},'Review changed numerical observation dependencies'
    @lru_cache(maxsize=16384)
    def value(position,quaternion,linear,angular,origin,all_axes,grip,axes):
        return observe(position,quaternion,linear,angular,origin,
            dict(score_all_angular_axes=all_axes,grip_x_m=grip,grip_migration_axes=list(axes)))
    def cached(position,quaternion,linear,angular,origin,settings):
        result=value(*(tuple(x) for x in [position,quaternion,linear,angular,origin]),
            settings.get('score_all_angular_axes',False),settings['grip_x_m'],tuple(settings.get('grip_migration_axes',[0,2])))
        return dict(result,local_grip_m=list(result['local_grip_m']))
    original.functions=(cached,score_trace)
    native_forces=inhand_score.jaw_forces
    @lru_cache(maxsize=16384)
    def forces(key):
        contacts={i:dict(body_position_world_m=x[:3],contact_force_world_N=x[3:]) for i,x in enumerate(key)}
        return tuple(native_forces(contacts))
    def cached_forces(contacts):
        key=tuple(tuple(p['body_position_world_m'])+tuple(p['contact_force_world_N']) for p in contacts.values())
        return list(forces(key))
    inhand_score.jaw_forces=cached_forces
    session.shared_inhand_cache_stats=lambda:dict(observe=value.cache_info()._asdict(),forces=forces.cache_info()._asdict())
    # The v15 checker predates one TRACK_TCP per30Hz sample. Locate a real
    # upward command, rather than interpreting float32 holding jitter as lift.
    def preparation(native,proprio,executions,transitions,*,initial_step,main_start_step,source,source_hashes,finger_ids=(7,8),dt=1/120):
        robot={r['control_step']:r for r in proprio};force_start=None;lift_start=None;anchor=None
        if main_start_step is None:return dict(applicable=True,passed=False,reason='No physical main handoff')
        for chunk in executions:
            if chunk['stage']!='handoff':continue
            step=chunk['first_control_step']
            for atom in chunk['actions']:
                ticks=round(atom.get('duration_s',0.)/dt);before=robot.get(step);after=robot.get(step+ticks)
                if atom.get('gripper_force_per_jaw_n')==80. and force_start is None:
                    force_start=step;anchor=before['tcp_wxyz'][2] if before else None
                target=atom.get('target_tcp_wxyz')
                if force_start is not None and lift_start is None and anchor is not None and target and before and after:
                    if target[2]>anchor+.0005 and after['tcp_wxyz'][2]>before['tcp_wxyz'][2]:lift_start=step
                step+=ticks
        if force_start is None or lift_start is None or not force_start<lift_start<main_start_step:
            return dict(applicable=True,passed=False,reason='Measured80N grasp and upward public command not demonstrated')
        result=inhand_preparation_score._measured_windows(native,proprio,
            force_start=force_start-initial_step,lift_start=lift_start-initial_step,main_start=main_start_step-initial_step,
            initial_step=initial_step,source=source,source_hashes=source_hashes,finger_ids=finger_ids)
        result['window_source']='Public80N command and measured upward motion; exact original24-sample readiness,5deg and angular-speed predicates'
        return result
    inhand_preparation_score.evaluate_live=preparation

    # Keep the original monitor, its cadence, and original numerical AST.
    # Accumulate each native row once instead of rebuilding every old prefix.
    from .shared_hand_stream import HandScore
    score_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='score_trace')
    source_text=ast.unparse(score_node);evaluate=inhand_score.evaluate;stream=None
    def incremental(rows,*,initial_step,main_start_tick,main_ticks,origin,settings,ground_height,source,source_hashes,functions=None):
        nonlocal stream
        assert functions is original.functions
        if stream is None:
            stream=HandScore(functions[0],functions[1],source_text,settings,origin,ground_height,
                initial_step+main_start_tick,initial_step,inhand_score.jaw_forces)
            session.shared_hand_score_stream=stream
        if stream.start!=initial_step+main_start_tick or stream.origin!=origin:raise ValueError('Hand score window changed')
        return stream.evaluate(rows,main_ticks)
    inhand_score.evaluate=incremental
    session.shared_hand_score_restore=lambda:setattr(inhand_score,'evaluate',evaluate)


class IndustrialScore:
    def __init__(self, function, settings, ground, source_text=None):
        tree=ast.parse(source_text or inspect.getsource(function))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
        loop=next(n for n in node.body if isinstance(n,ast.For))
        index=node.body.index(loop)
        assert ast.unparse(node.body[0]).startswith('rows = [json.loads(')
        assert ast.unparse(loop.target)=='r' and ast.unparse(loop.iter)=='rows'
        assert isinstance(node.body[-1],ast.Return)
        self.scope=dict(function.__globals__,s=settings,ground=ground)
        init=node.body[1:index]
        self.step_code=compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(loop.body),type_ignores=[])),
                               '<original-industrial-score-loop>','exec')
        self.tail_code=compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(node.body[index+1:-1]),type_ignores=[])),
                               '<original-industrial-score-tail>','exec')
        self.result_code=compile(ast.fix_missing_locations(ast.Expression(copy.deepcopy(node.body[-1].value))),
                                 '<original-industrial-score-return>','eval')
        exec(compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(init),type_ignores=[])),
                     '<original-industrial-score-init>','exec'),self.scope)
        self.count=0
        self.numerical_AST_sha256=hashlib.sha256(ast.dump(ast.Module(body=copy.deepcopy(node.body[1:]),type_ignores=[])).encode()).hexdigest()

    def add(self,row):
        self.scope['r']=row;exec(self.step_code,self.scope)
        self.scope['rows']=[row];self.count+=1

    def result(self):
        if not self.count:return None
        exec(self.tail_code,self.scope)
        return eval(self.result_code,self.scope)


class InertiaScore:
    def __init__(self,function,settings,first_native_step,control_dt):
        node=ast.parse(inspect.getsource(function)).body[0]
        loop=next(n for n in node.body if isinstance(n,ast.For))
        index=node.body.index(loop)
        # This adapter is registered only for one native120Hz interval.
        body=copy.deepcopy(loop.body[1:])
        assert ast.unparse(loop.body[0]).startswith('interval = selected[')
        self.scope=dict(function.__globals__,settings=settings,first_native_step=first_native_step,
                        control_dt=control_dt,decimation=1,stable=0,quiet=False,stopped=False)
        from .geometry import norm
        self.scope['norm']=norm
        self.step_code=compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),'<original-inertia-score-loop>','exec')
        self.tail_code=compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(node.body[index+1:-1]),type_ignores=[])),'<original-inertia-score-tail>','exec')
        self.result_code=compile(ast.fix_missing_locations(ast.Expression(copy.deepcopy(node.body[-1].value))),'<original-inertia-score-return>','eval')
        self.count=0;self.first=first_native_step

    def add(self,row):
        if row['step']!=self.first+self.count:raise ValueError('Incremental inertia native clock gap')
        self.scope['interval']=[row];exec(self.step_code,self.scope)
        self.scope['selected']=LastRow(self.count+1,row);self.count+=1

    def result(self):
        if not self.count:return None
        exec(self.tail_code,self.scope)
        return eval(self.result_code,self.scope)


class LastRow:
    def __init__(self,length,last):self.length=length;self.last=last
    def __len__(self):return self.length
    def __getitem__(self,index):
        if index!=-1:raise IndexError('Original final score expected its last sample only')
        return self.last


def install_industrial(session):
    original=session.success_monitor
    stream=IndustrialScore(original.score,original.task.settings,float(original.task.cfg.uipc_sim.ground_height),original.original_score_source)
    # Preserve IndustrialSuccess.__call__, including its original phase
    # interpretation and success polling. Only supply newly read rows and
    # replace repeated JSON IO/full-prefix recomputation with its exact fold.
    read=original.tail.read;consumed=0;scored=0
    def recent():
        nonlocal consumed
        rows=read();new=rows[consumed:];consumed=len(rows);return new
    def score(path,settings,ground):
        nonlocal scored
        assert settings is original.task.settings and ground==float(original.task.cfg.uipc_sim.ground_height)
        for row in original.rows[scored:]:stream.add(row)
        scored=len(original.rows)
        return stream.result()
    original.tail.read=recent;original.score=score
    session.shared_score_stream=stream


def install_inertia(session):
    # Preserve the worker's original callback/closure: its `first` value is
    # also used by the independent final scorer after serve() returns.
    check=session.harness.environment_success_check
    # The real worker imports score_free_stop inside entry(), so check()
    # captures it in a closure. Preserve that callback and its `first` cell.
    # A module-global scorer is supported for the isolated numeric fixture.
    cells=dict(zip(check.__code__.co_freevars,check.__closure__ or ()))
    cell=cells.get('score_free_stop');scope=check.__globals__
    original=cell.cell_contents if cell is not None else scope['score_free_stop']
    stream=None;consumed=0
    def score(rows,settings,*,first_native_step,decimation,control_dt):
        nonlocal stream,consumed
        if decimation!=1:raise ValueError('Shared inertia needs native120Hz scoring')
        if stream is None:
            stream=InertiaScore(original,settings,first_native_step,control_dt);session.shared_score_stream=stream
        if stream.first!=first_native_step or len(rows)<consumed:raise ValueError('Original inertia score window changed')
        for row in rows[consumed:]:stream.add(row)
        consumed=len(rows)
        return stream.result() if stream.count else original(rows,settings,first_native_step=first_native_step,decimation=decimation,control_dt=control_dt)
    if cell is not None:
        cell.cell_contents=score
        def restore():cell.cell_contents=original
    else:
        scope['score_free_stop']=score
        def restore():scope['score_free_stop']=original
    session.shared_inertia_score_restore=restore
    # Establish the genuine next-interval anchor before the first action;
    # this call only reads the empty native prefix and never steps physics.
    check()
