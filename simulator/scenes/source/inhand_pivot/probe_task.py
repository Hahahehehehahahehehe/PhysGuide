"""Pivot bar on the original flat support, with matching rigid mass moments.

The calibrated support has the fingertip material. Its coefficient is the same
declared material-pair coefficient as the downstream pivot contact.
"""
import numpy as np
from payload_balance.arm_task import PayloadBalanceArmTask
from envs.utils.transforms import Pose


class InhandProbeTask(PayloadBalanceArmTask):
    from inhand_pivot.probe_alignment import pre_move

    def _step(self,is_save=True):
        # Initialization has no episode trace yet. Record progress separately
        # so a slow first contact solve cannot masquerade as normal startup.
        initializing=not getattr(self,'physics_file',None)
        if initializing:
            import json,time
            before=time.monotonic()
            path=self.output_dir/'initialization-progress.json'
            path.write_text(json.dumps(dict(state='control_started',control_step=self.step_count+1,
                physics_step=self.physics_substep_count,unix=time.time())))
        super()._step(is_save=is_save)
        if initializing:
            path.write_text(json.dumps(dict(state='control_complete',control_step=self.step_count,
                physics_step=self.physics_substep_count,elapsed_s=time.monotonic()-before,unix=time.time())))

    def create_actors(self):
        super().create_actors()

    def _setup_scene(self):
        super()._setup_scene()
        tab = self.uipc_sim.scene.contact_tabular()
        obj, pad = [tab.create(n) for n in ('pivot_probe_bar', 'pivot_probe_pad')]
        obj.apply_to(self.beam.uipc_meshes[0])
        for sensor in self._tactile_manager.tactiles.values():
            pad.apply_to(sensor.gelpad.uipc_meshes[0])
        resistance = tab.default_model().resistance()
        mu = self.settings['finger_object_friction']
        tab.insert(obj, pad, mu, resistance)
        tab.insert(obj, tab.default_element(), mu, resistance)
        self.contacts_private = dict(bar_fingertip=float(tab.at(obj.id(), pad.id()).friction_rate()),
                                     bar_calibration_surface=float(tab.at(obj.id(), 0).friction_rate()))
        assert all(abs(v-mu)<1e-12 for v in self.contacts_private.values())

    def mass_audit(self):
        result = super().mass_audit()
        from payload_balance.model import cargo_properties
        expected = cargo_properties(self.settings['mass_kg'], self.com_x, self.settings['pivot_rigid_reference'])
        actual = np.asarray(result['inertia_about_com_kg_m2'])
        target = np.asarray(expected['inertia_com_kg_m2'])
        if not np.allclose(actual, target, rtol=2e-5, atol=1e-10):
            raise RuntimeError('Probe and pivot rigid inertia differ')
        result.update(pivot_rigid_reference=expected, rigid_moments_match=True,
                      contacts=self.contacts_private,
                      internal_geometry='Uniform-density equivalent shell/ballast; identical outer shape, mass, COM and inertia')
        return result
