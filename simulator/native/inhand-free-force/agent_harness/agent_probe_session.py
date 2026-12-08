"""One Agent-owned RPC session over complete registered probes and main.

Construction/observe never execute a probe. Only execute_probe resumes the
registered recipe. predict only binds the frozen sensor prediction and main.
Duplicate completed calls query receipts; unfinished calls are never replayed.
"""
import copy
import json
import time
from pathlib import Path


class AgentProbeSession:
    def __init__(self, initial, *, atoms, run_probe, predict_main, directory,
                 observe_adapter=lambda x: x):
        self.current = initial
        self.atoms = tuple(atoms)
        if not self.atoms or len(set(self.atoms)) != len(self.atoms):
            raise ValueError('Invalid registered probe order')
        self.run_probe = run_probe
        self.predict_main = predict_main
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.observe_adapter = observe_adapter
        self.completed = {}
        self.attempted = set()
        self.main_bound = False
        self.prediction_attempted = False
        self.events = []
        self.main_entry_authority = ('environment_after_executed_public_preparation'
                                     if initial.task_name=='inhand' else 'environment_after_prediction')
        self.automatic_main = initial.task_name!='inhand'

    def __getattr__(self, name):
        return getattr(self.current, name)

    def record(self, operation, **values):
        item = dict(operation=operation, unix=time.time(),
                    control_step=self.harness.backend.read().control_step, **values)
        self.events.append(item)
        with (self.directory/'agent-owned-lifecycle.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(item)+'\n')

    def _public_observation(self, raw):
        # All observation exits share this adapter, including cached action
        # receipts. Copy metadata so formatting cannot mutate native history.
        # Never call observe() here: receipt clocks/images must remain bound
        # to the executed action, not a newly captured sensor frame.
        value = self.observe_adapter(copy.deepcopy(raw))
        value['episode']['completed_probes'] = list(self.completed)
        value['episode']['required_probes'] = list(self.atoms)
        value['episode']['next_probe'] = next((a for a in self.atoms if a not in self.completed), None)
        return value

    def _public_receipt(self, result):
        if 'next_observation' not in result:
            return result
        return dict(result, next_observation=self._public_observation(result['next_observation']))

    def observe(self):
        return self._public_observation(self.current.observe())

    def execute_probe(self, atom):
        if atom not in self.atoms:
            raise ValueError('Unregistered probe atom')
        if atom in self.completed:
            return dict(probe_atom=atom, probe_completed=True, already_completed=True,
                        physical_repeated=False, next_observation=self.observe())
        if self.main_bound or atom in self.attempted:
            raise ValueError('Probe is not replayable')
        expected = self.atoms[len(self.completed)]
        if atom != expected:
            raise ValueError('Execute the next registered probe atom: '+expected)
        self.attempted.add(atom)
        self.record('execute_probe', atom=atom, state='intent', authority='Agent_tool_call')
        with self.ledger.measure('probe', atom=atom):
            receipt = self.run_probe(atom)
        if receipt.get('completed') is not True:
            raise RuntimeError('Registered probe did not complete')
        self.completed[atom] = copy.deepcopy(receipt)
        self.record('execute_probe', atom=atom, state='complete')
        return dict(probe_atom=atom, probe_completed=True, already_completed=False,
                    physical_repeated=False, next_observation=self.observe())

    def predict(self):
        if self.main_bound:
            return dict(prediction_completed=True, already_completed=True,
                        model_inference_repeated=False, next_observation=self.observe())
        if tuple(self.completed) != self.atoms:
            raise ValueError('Every registered probe must complete before predict')
        if self.prediction_attempted:
            raise RuntimeError('Prediction outcome is unresolved; do not retry')
        self.prediction_attempted = True
        self.record('predict', state='intent', authority='Agent_tool_call')
        ledger = self.ledger
        before = self.harness.backend.read()
        with ledger.measure('predictor_service'):
            current = self.predict_main()
        if current.harness.backend.read() != before:
            raise RuntimeError('Prediction/main binding advanced physics')
        current.ledger = ledger
        self.current = current
        self.main_bound = True
        self.main_entry_authority=getattr(current,'main_entry_authority','environment_after_prediction')
        self.automatic_main=getattr(current,'automatic_main',self.automatic_main)
        self.record('predict', state='complete', same_SDK_session=True)
        return dict(prediction_completed=True, already_completed=False,
                    model_inference_repeated=False, next_observation=self.observe())

    def execute(self, request):
        if not self.main_bound:
            raise ValueError('Complete execute_probe and predict before main actions')
        return self._public_receipt(self.current.execute(request))

    def abort(self, reason):
        return self._public_receipt(self.current.abort(reason))

    def write_evidence(self, directory):
        value = self.current.write_evidence(directory)
        value.update(probe_authority='Agent_execute_probe_tool',
                     main_entry_authority=getattr(self.current,'main_entry_authority','environment_after_Agent_predict'),
                     registered_probe_order=list(self.atoms),
                     completed_probes=list(self.completed),
                     predictor_calls=int(self.main_bound),
                     agent_lifecycle_events=self.events, single_RPC_session=True)
        Path(directory, 'live-session.json').write_text(json.dumps(value, indent=2), encoding='utf8')
        return value


def atom_generator(frozen_serve):
    """Suspend the *whole* frozen worker only after each original atom seal.

    No motion/force/sampling statements are replaced. Its controller, sampler,
    try/finally, transitions and all local variables survive between calls.
    """
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(frozen_serve))
    fn = tree.body[0]
    matches = [n for n in ast.walk(fn) if isinstance(n, ast.For)
               and ast.unparse(n.iter) == "enumerate(config['tasks'][task_name])"]
    if len(matches) != 1:
        raise RuntimeError('Unknown canonical probe atom loop')
    loop = matches[0]
    if ast.unparse(loop.body[-1]) != 'save()':
        raise RuntimeError('Missing original per-atom durable seal')
    loop.body += ast.parse("yield dict(atom=atom, completed=True)").body
    scope = dict(frozen_serve.__globals__)
    exec(compile(ast.fix_missing_locations(tree), frozen_serve.__code__.co_filename, 'exec'), scope)
    return scope[fn.name]
