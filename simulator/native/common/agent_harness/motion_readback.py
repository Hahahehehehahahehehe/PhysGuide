"""Native motion verification, including prescribed-position robot plants."""
import math


class MotionReadback:
    def __init__(self,dt):
        self.dt=dt;self.previous=None;self.finite_difference=None

    def capture(self,state):
        positions=tuple(state.joint_positions)
        if not positions:raise RuntimeError('Native joint-position readback unavailable')
        if self.previous:
            step,seconds,prior=self.previous
            if state.control_step!=step+1 or abs(state.time_s-seconds-self.dt)>1e-8 or len(prior)!=len(positions):
                raise RuntimeError('Native motion readback clock discontinuity')
            self.finite_difference=tuple((b-a)/self.dt for a,b in zip(prior,positions))
        self.previous=(state.control_step,state.time_s,positions)

    def stopped(self,state,arm_ids,finger_ids):
        velocities=tuple(state.joint_velocities);positions=tuple(state.joint_positions)
        if not self.previous or self.finite_difference is None:
            return dict(verified=False,reason='No completed native position-difference interval')
        step,seconds,prior=self.previous
        if step!=state.control_step or abs(seconds-state.time_s)>1e-8 or positions!=prior or len(velocities)!=len(positions):
            return dict(verified=False,reason='Native motion readback changed outside recorded tick')
        if not all(math.isfinite(v) for v in [*velocities,*self.finite_difference]):
            return dict(verified=False,reason='Nonfinite native motion readback')
        native_arm=max(abs(velocities[i]) for i in arm_ids);native_fingers=max(abs(velocities[i]) for i in finger_ids)
        measured_arm=max(abs(self.finite_difference[i]) for i in arm_ids)
        measured_fingers=max(abs(self.finite_difference[i]) for i in finger_ids)
        arm=max(native_arm,measured_arm);fingers=max(native_fingers,measured_fingers)
        return dict(verified=arm<=.01 and fingers<=.001,
            maximum_arm_velocity_rad_s=arm,maximum_finger_velocity_m_s=fingers,
            native_arm_velocity_rad_s=native_arm,native_finger_velocity_m_s=native_fingers,
            position_difference_arm_velocity_rad_s=measured_arm,position_difference_finger_velocity_m_s=measured_fingers,
            arm_tolerance_rad_s=.01,finger_tolerance_m_s=.001,
            native_position_difference_interval_s=self.dt)
