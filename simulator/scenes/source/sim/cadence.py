"""Time-based observation sampling without slowing physical state updates."""
import math


class CaptureClock:
    def __init__(self, dt, hz, initial_step):
        if not 0 < hz <= 1 / dt:
            raise ValueError('Capture frequency must be positive and no faster than physics')
        self.dt, self.hz, self.initial_step = float(dt), float(hz), initial_step
        self.tick = 1

    def due(self, step):
        return (step - self.initial_step) * self.dt * self.hz + 1e-9 >= self.tick

    def consume(self, step):
        if not self.due(step):
            return False
        self.tick = math.floor((step - self.initial_step) * self.dt * self.hz + 1e-9) + 1
        return True


class RenderCadenceMixin:
    def enable_capture_cadence(self, hz=25):
        """Enable after reset so legacy initialization retains its original timing."""
        dt = float(self.physics_dt * self.cfg.decimation)
        self.capture_clock = CaptureClock(dt, hz, self.step_count)
        self.physical_state_step = self.step_count
        self.regular_capture_step = None

    def _refresh_physical_state(self):
        delta = self.step_count - self.physical_state_step
        if delta > 0:
            dt = delta * self.physics_dt * self.cfg.decimation
            self.scene.update(dt=dt)
            self._actor_manager.update(dt=dt)
            for manager in self._tactile_managers():
                for tact in manager.tactiles.values():
                    tact.gelpad.update(dt=dt)
            self.physical_state_step = self.step_count

    def _tactile_managers(self):
        managers = [self._tactile_manager]
        if self.cfg.dual_arm:
            managers.append(self._tactile_manager_b)
        return managers

    def _capture_sensors(self):
        self.uipc_sim.update_render_meshes()  # Includes legacy upload render.
        self.sim.render()  # Retain second pass for camera frame delivery.
        dt = self.physics_dt * self.cfg.decimation * max(1, self.step_count - self.last_render)
        for manager in self._tactile_managers():
            for tact in manager.tactiles.values():
                tact.sensor.update(dt=dt, force_recompute=True)
        self.last_render = self.step_count

    def _update_render(self):
        if not hasattr(self, 'capture_clock'):
            if getattr(self, 'physical_state_step', None) == self.step_count:
                return self._capture_sensors()
            return super()._update_render()
        self._refresh_physical_state()
        if self.capture_clock.consume(self.step_count):
            self._capture_sensors()
            self.regular_capture_step = self.step_count

    def ensure_fresh_observation(self):
        self._refresh_physical_state()
        if self.last_render != self.step_count:
            self._capture_sensors()

    def capture_metadata(self):
        return {'observation_hz': self.capture_clock.hz,
                'physics_dt_s': float(self.physics_dt),
                'control_dt_s': self.capture_clock.dt,
                'physics_substeps_per_control_step': self.cfg.decimation,
                'sensor_sim_step': self.last_render,
                'current_sim_step': self.step_count,
                'sensor_age_steps': self.step_count - self.last_render,
                'render_passes_per_capture': 2,
                'schedule': 'virtual-time grid; additional fresh chunk boundaries'}
