"""Episode accounting for live policies; no teacher actions or task strategy.

The five evaluation groups are four environments. Infrastructure failures stay
in the denominator, and unfinished cases never become successful by omission.
"""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import time


GROUPS = ('com', 'industrial_push', 'industrial_lift', 'payload', 'inhand')
TIMING = ('initialization', 'probe', 'handoff', 'predictor_service', 'predictor_load',
          'predictor_preprocess', 'predictor_inference', 'agent_decision',
          'atom_execution', 'sensor_observation', 'geometry_assistance', 'scoring', 'quality_check', 'transport', 'idle')
CHECKPOINT_SHA = '709d03cd5d2e98938ce2f62d92bf278e6e8dacde0511730f3a565f1de974e302'
PREDICTOR_SOURCE = '4505f9b2749d35229df2168eb9715928e657725aefe9f95b4f83ffd8058dd285'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def make_plan(controller_ids, predictor_identity):
    """Freeze subjects before results; parameters are attached before admission."""
    if predictor_identity['source_id'] != PREDICTOR_SOURCE:
        raise ValueError('Predictor graph differs from the returned common best')
    tasks = {'industrial' if g.startswith('industrial_') else g for g in GROUPS}
    if not tasks <= set(controller_ids):
        raise ValueError('Missing current controller identity')
    cases = []
    for group_index, group in enumerate(GROUPS):
        task = 'industrial' if group.startswith('industrial_') else group
        for repeat in range(5):
            cases.append(dict(id=f'live-v2-{group.replace("_", "-")}-{repeat+1:02d}',
                              group=group, task=task, repeat=repeat+1,
                              seed=2026102900+group_index*100+repeat,
                              controller_source_id=controller_ids[task],
                              state='pending', parameters_frozen=False))
    plan = dict(schema_version=1, purpose='live Agent to public v2 atoms, probe and main',
                groups=list(GROUPS), per_group=5, cases=cases,
                checkpoint=dict(sha256=CHECKPOINT_SHA, epoch=88, seed=20261029,
                                selection='one common best for all tasks',
                                source_id=PREDICTOR_SOURCE,
                                recipe_identity=predictor_identity),
                raw_sensor_and_weights_location='server only',
                teacher_payloads_allowed=False, private_robot_reference_allowed=False,
                continuous_scene_required=True, automatic_physical_retries=False,
                completion_requires='25 terminal records, timing, original score and QC',
                timing_categories=list(TIMING))
    plan['plan_id'] = digest(plan)
    return plan


class TimingLedger:
    """Disjoint host wall intervals; robot simulated time is a separate clock."""
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.started = clock()
        self.active = None
        self.rows = []

    @contextmanager
    def measure(self, category, **scalars):
        if category not in TIMING or self.active is not None:
            raise ValueError('Unknown or overlapping timing category')
        if any(isinstance(v, (dict, list, tuple)) for v in scalars.values()):
            raise ValueError('Timing metadata must be scalar')
        start = self.clock()
        self.active = category
        try:
            yield
        finally:
            end = self.clock()
            self.active = None
            if not math.isfinite(end-start) or end < start:
                raise RuntimeError('Invalid host monotonic clock')
            self.rows.append(dict(category=category, start_s=start-self.started,
                                  end_s=end-self.started, wall_s=end-start, **scalars))

    def snapshot(self):
        if self.active is not None:
            raise RuntimeError('Cannot close an active timing interval')
        total = self.clock()-self.started
        totals = {k: sum(r['wall_s'] for r in self.rows if r['category'] == k) for k in TIMING}
        return dict(total_wall_s=total, categories_s=totals,
                    unclassified_wall_s=max(0., total-sum(totals.values())),
                    intervals=self.rows, clock='host monotonic; not physics time')


class ContinuousScene:
    """Bind one existing task/robot/object/gel scene across probe and main.

    This guard is only evidence of lifecycle and paused inference continuity.
    Native-state write auditing and full physical QC are required separately.
    """
    def __init__(self, task, *, entities, sample):
        self.task = task
        self.entities = entities
        self.bound_body,bound_gels=entities()
        self.bound_gels=tuple(bound_gels)
        if not self.bound_gels:
            raise ValueError('A tactile scene must bind its existing gels')
        self.robot = task._robot_manager.robot
        self.sample = sample
        self.stage = 'probe'
        self.transitions = []
        self.initial = self._identity()
        self._reset = task.reset
        self._had_reset_override = 'reset' in vars(task)
        self._reset_override = vars(task).get('reset')
        def forbidden(*args, **kwargs):
            raise RuntimeError('Reset is forbidden between live probe and main')
        task.reset = forbidden

    def _identity(self):
        body, gels = self.entities()
        return (id(self.task), id(self.task._robot_manager.robot), id(body),
                tuple(map(id, gels)))

    def assert_identity(self):
        if self._identity() != self.initial:
            raise RuntimeError('Task, robot, object or gels were replaced')

    def transition(self, destination, *, operation=None):
        allowed = {'probe': 'prediction', 'prediction': 'handoff',
                   'handoff': 'main', 'main': 'complete'}
        if allowed.get(self.stage) != destination:
            raise ValueError('Invalid continuous-episode lifecycle transition')
        before = self.sample()
        result = self.paused(operation)
        self.transitions.append(dict(source=self.stage, destination=destination,
                                     control_step=before['control_step'],
                                     native_step=before['native_step'],
                                     paused_state_sha256=digest(before)))
        self.stage = destination
        return result

    def paused(self, operation):
        self.assert_identity()
        before = self.sample()
        result = operation() if operation else None
        after = self.sample()
        if digest(before) != digest(after) or self._identity() != self.initial:
            raise RuntimeError('A lifecycle transition changed the scene or physics clock')
        return result

    def close(self):
        if self._had_reset_override:
            self.task.reset = self._reset_override
        else:
            del self.task.reset


def summarize(plan, records):
    expected = {r['id']: r for r in plan['cases']}
    found = {}
    for record in records:
        key = record['id']
        if key not in expected or key in found:
            raise ValueError('Unknown or duplicate evaluation subject')
        if record['plan_id'] != plan['plan_id']:
            raise ValueError('Result belongs to another frozen plan')
        if record['checkpoint_sha256'] != CHECKPOINT_SHA:
            raise ValueError('Result uses another predictor checkpoint')
        if record['controller_source_id'] != expected[key]['controller_source_id']:
            raise ValueError('Result uses another controller')
        if record['state'] not in {'passed', 'task_failed', 'probe_failed',
                                   'agent_failed', 'infrastructure_failed', 'qc_failed'}:
            raise ValueError('Only terminal records can be summarized')
        if record['state'] == 'passed' and not all(record.get(k) is True for k in
                ('original_goal_success', 'qc_passed', 'continuous_scene_passed', 'live_agent_atoms')):
            raise ValueError('A success needs original score, QC, continuity and live policy')
        found[key] = record
    groups = {}
    for group in plan['groups']:
        ids = [k for k, r in expected.items() if r['group'] == group]
        rows = [found[k] for k in ids if k in found]
        successes = sum(r['state'] == 'passed' for r in rows)
        groups[group] = dict(planned=len(ids), terminal=len(rows), successful=successes,
                             pending=len(ids)-len(rows),
                             success_rate=successes/len(ids) if len(rows) == len(ids) else None,
                             completed_attempt_rate=successes/len(rows) if rows else None,
                             failure_counts={s: sum(r['state'] == s for r in rows) for s in
                                 ('task_failed', 'probe_failed', 'agent_failed', 'infrastructure_failed', 'qc_failed')})
    return dict(plan_id=plan['plan_id'], groups=groups, complete=len(found) == len(expected),
                terminal=len(found), planned=len(expected), physical_retries_omitted=False)
