"""Own measured TCP motion; no Jacobian or joint reasoning in the Agent."""
import math
from .geometry import multiply,norm

class TCPVelocityReadback:
    def __init__(self,dt):self.dt=dt;self.samples=[]
    def observe(self,state):
        item=(state.control_step,state.time_s,tuple(state.tcp_wxyz))
        if self.samples and item[0]==self.samples[-1][0]:return
        if self.samples and (item[0]!=self.samples[-1][0]+1 or abs(item[1]-self.samples[-1][1]-self.dt)>1e-8):
            self.samples=[]
        self.samples.append(item);self.samples=self.samples[-3:]
    def read(self,state):
        result=dict(valid=False,source='Own consecutive native TCP poses; second-order backward endpoint estimate',sample_time_s=state.time_s)
        if len(self.samples)!=3 or self.samples[-1][0]!=state.control_step:return result
        def interval(a,b):
            linear=[(y-x)/self.dt for x,y in zip(a[:3],b[:3])]
            qa=tuple(v/norm(a[3:]) for v in a[3:]);qb=tuple(v/norm(b[3:]) for v in b[3:]);delta=multiply(qb,(qa[0],-qa[1],-qa[2],-qa[3]))
            if delta[0]<0:delta=tuple(-v for v in delta)
            size=norm(delta[1:]);factor=2*math.atan2(size,delta[0])/size if size>1e-12 else 2.
            return linear,[v*factor/self.dt for v in delta[1:]]
        a,b,c=[v[2] for v in self.samples];old_v,old_w=interval(a,b);v,w=interval(b,c)
        result.update(valid=True,linear_velocity_m_s=[1.5*x-.5*y for x,y in zip(v,old_v)],
            angular_velocity_rad_s=[1.5*x-.5*y for x,y in zip(w,old_w)],
            last_interval_linear_velocity_m_s=v,native_samples=3,physical_state_or_reference_changed=False)
        return result

def explicit_velocity_status(atom,readback,limits):
    linear=atom.get('target_linear_velocity_m_s');angular=atom.get('target_angular_velocity_rad_s')
    if linear is None and angular is None:return None
    result=dict(readback=readback,linear_error_m_s=None,angular_error_rad_s=None,target_reached=False)
    if not readback['valid']:return result
    if linear is not None:result['linear_error_m_s']=norm([a-b for a,b in zip(readback['linear_velocity_m_s'],linear)])
    if angular is not None:result['angular_error_rad_s']=norm([a-b for a,b in zip(readback['angular_velocity_rad_s'],angular)])
    result['target_reached']=bool((linear is None or result['linear_error_m_s']<=limits.linear_velocity_tolerance_m_s) and
        (angular is None or result['angular_error_rad_s']<=limits.angular_velocity_tolerance_rad_s))
    return result
