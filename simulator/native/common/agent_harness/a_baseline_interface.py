"""Prototype baseline action inlet for original collection A controllers.

No B/C planner, IK, force law or driver is installed here. Native callbacks
must be bound to the exact source A instance after its normal initialization.
This module is a CPU-qualified inlet, not an eight-task physical qualification.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class APortProfile:
    source_id: str
    robot_hz: int = 120
    label_hz: int = 30
    minimum_aperture_m: float = 0.
    maximum_aperture_m: float | None = None
    native_callbacks_source_verified: bool = False
    original_position_channel_ready: bool = False
    unresolved_expert_stage_dependency: bool = True

    def validate(self):
        if not self.source_id or self.robot_hz != 120 or self.label_hz != 30:
            raise ValueError('A source identity and original120/30Hz contract required')
        if not isinstance(self.maximum_aperture_m,(float,int)) or not (0 <= self.minimum_aperture_m < self.maximum_aperture_m < .2):
            raise ValueError('A aperture must come from actual native robot limits')
        if not self.native_callbacks_source_verified:
            raise ValueError('Original A callback sources have not been verified')
        if not self.original_position_channel_ready:
            raise ValueError('A width input cannot silently replace an active force controller')
        if self.unresolved_expert_stage_dependency:
            raise ValueError('Unresolved A expert-stage dependency; port is not released')


def _quaternion(row):
    # Same world-frame rot6d column convention as the frozen training cache.
    a, b = np.asarray(row, dtype=np.float64).reshape(2, 3)
    na = np.linalg.norm(a)
    if na < 1e-8: raise ValueError('Degenerate rotation first column')
    a = a/na; b = b-a*np.dot(a,b); nb = np.linalg.norm(b)
    if nb < 1e-8: raise ValueError('Degenerate rotation second column')
    b = b/nb; m = np.column_stack((a,b,np.cross(a,b))); t = np.trace(m)
    if t > 0:
        s = math.sqrt(t+1)*2
        q = [s/4,(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s]
    else:
        i = int(np.argmax(np.diag(m))); j=(i+1)%3; k=(i+2)%3
        s=math.sqrt(max(0.,1+m[i,i]-m[j,j]-m[k,k]))*2
        if s < 1e-10: raise ValueError('Degenerate rotation matrix')
        q=[0.,0.,0.,0.];q[0]=(m[k,j]-m[j,k])/s
        q[i+1]=s/4;q[j+1]=(m[j,i]+m[i,j])/s;q[k+1]=(m[k,i]+m[i,k])/s
    q=np.asarray(q);return q/np.linalg.norm(q)


def _slerp(a,b,u):
    a=np.asarray(a,dtype=np.float64);a=a/np.linalg.norm(a)
    b=np.asarray(b,dtype=np.float64);b=b/np.linalg.norm(b)
    if np.dot(a,b)<0:b=-b
    dot=float(np.clip(np.dot(a,b),-1,1))
    if dot>1.-1e-12:
        q=(1-u)*a+u*b;return q/np.linalg.norm(q)
    theta=math.acos(dot)
    return (math.sin((1-u)*theta)*a+math.sin(u*theta)*b)/math.sin(theta)


def _angular_velocity(a,b,dt):
    # q_b * conjugate(q_a): rotation in the same world frame as TCP positions.
    aw,ax,ay,az=a;bw,bx,by,bz=b
    q=np.asarray([bw*aw+bx*ax+by*ay+bz*az,
        -bw*ax+bx*aw-by*az+bz*ay,-bw*ay+bx*az+by*aw-bz*ax,
        -bw*az-bx*ay+by*ax+bz*aw])
    if q[0]<0:q=-q
    v=q[1:];n=np.linalg.norm(v)
    return np.zeros(3) if n<1e-12 else v/n*(2*math.atan2(n,max(0.,q[0]))/dt)


class AReferenceInlet:
    """Consume decoded50x32 labels; call A-native functions four times/label.

    read_own_robot -> {'step','tcp_wxyz','full_width_m'} only.
    write_pose(pose_wxyz, world_linear_velocity, world_angular_velocity).
    write_aperture(total_width, total_width_velocity).
    advance invokes the original A native tick, not any task strategy macro.
    Mode selection and task evaluation are deliberately outside this inlet.
    """
    def __init__(self,profile,*,read_own_robot,write_pose,write_aperture,advance):
        profile.validate();self.profile=profile
        self.read=read_own_robot;self.pose=write_pose;self.width=write_aperture;self.advance=advance
        self.reference=None;self.receipts={};self.pending_action=None

    def execute(self,decoded,*,observation_step,action_id,count=10):
        if not isinstance(action_id,str) or not action_id:raise ValueError('Unique action id required')
        a=np.asarray(decoded,dtype=np.float64)
        if a.shape!=(50,32) or not np.isfinite(a).all() or np.any(a[:,10:]!=0):
            raise ValueError('Finite decoded50x32 with22 zero padding dimensions required')
        if type(count) is not int or not 1<=count<=50:raise ValueError('Invalid prefix length')
        # Validate every requested endpoint before the first native write.
        endpoints=[]
        for row in a[:count]:
            if not self.profile.minimum_aperture_m<=row[9]<=self.profile.maximum_aperture_m:
                raise ValueError('Predicted aperture exceeds actual A robot range; no silent clipping')
            endpoints.append((np.r_[row[:3],_quaternion(row[3:9])],float(row[9])))
        fingerprint=a[:count].tobytes()
        if action_id in self.receipts:
            old=self.receipts[action_id]
            if old['fingerprint']!=fingerprint or old['observation_step']!=observation_step:
                raise ValueError('Action id reused for different input')
            return dict(old['result'],duplicate_action_not_executed=True)
        if self.pending_action is not None:
            raise RuntimeError('An incomplete native action must be reconciled before a new command')
        observed=self.read()
        if observed['step']!=observation_step:raise ValueError('Stale observation: no native action submitted')
        if set(observed)!={'step','tcp_wxyz','full_width_m'}:raise ValueError('Own-robot readback whitelist violated')
        origin=self.reference or (np.asarray(observed['tcp_wxyz'],dtype=np.float64),observed['full_width_m'])
        dt=1/self.profile.robot_hz;interval=1/self.profile.label_hz
        start=observed['step'];records=[]
        # Reserve before writes. A runtime exception makes this action id
        # non-replayable; recovery must inspect actual native receipts.
        reservation=dict(fingerprint=fingerprint,observation_step=observation_step,
                         result=dict(state='incomplete_native_action',retry_requires_receipt_reconciliation=True))
        self.receipts[action_id]=reservation
        self.pending_action=action_id
        for target,w in endpoints:
            pose0,w0=origin
            for tick in range(1,5):
                u=tick/4;previous=(tick-1)/4
                q=_slerp(pose0[3:],target[3:],u);qp=_slerp(pose0[3:],target[3:],previous)
                pose=np.r_[(1-u)*pose0[:3]+u*target[:3],q]
                linear=(target[:3]-pose0[:3])/interval;angular=_angular_velocity(qp,q,dt)
                self.pose(pose.tolist(),linear.tolist(),angular.tolist())
                self.width((1-u)*w0+u*w,(w-w0)/interval)
                before=self.read()['step'];self.advance();after=self.read()
                if after['step']!=before+1:raise RuntimeError('Original A tick did not advance exactly once')
                records.append(dict(step=after['step'],position_error_m=float(np.linalg.norm(np.asarray(after['tcp_wxyz'][:3])-pose[:3])),
                                    width_error_m=float(after['full_width_m']-((1-u)*w0+u*w))))
            origin=(target,w);self.reference=origin
        result=dict(state='native_prefix_complete',action_id=action_id,first_step=start,last_step=self.read()['step'],
            native_ticks=len(records),simulation_s=len(records)*dt,original_A_source=self.profile.source_id,
            maximum_tracking_position_error_m=max(r['position_error_m'] for r in records),
            maximum_tracking_width_error_m=max(abs(r['width_error_m']) for r in records),
            used_B_C_planner=False,task_success_evaluated=False)
        reservation['result']=result;self.pending_action=None;return result
