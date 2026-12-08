"""Own-robot inverse-PD reference mapping; native A gains/caps stay intact."""
import numpy as np


def hermite(p0,p1,v0,v1,duration,u):
    p0,p1,v0,v1=map(np.asarray,(p0,p1,v0,v1));h=duration
    p=(2*u**3-3*u*u+1)*p0+(u**3-2*u*u+u)*h*v0+(-2*u**3+3*u*u)*p1+(u**3-u*u)*h*v1
    v=((6*u*u-6*u)*p0+(3*u*u-4*u+1)*h*v0+(-6*u*u+6*u)*p1+(3*u*u-2*u)*h*v1)/h
    return p,v


def submit(backend,target,linear,angular):
    import torch
    from .a_native_pose_reference import submit as decode_pose
    from .geometry import rotate
    evidence=decode_pose(backend,target);rm=backend.controller.rm;robot=rm.robot;view=robot.root_physx_view;ids=backend.arm_ids
    qdesired=backend.controller.joint_reference.clone()
    state=backend.read();offset=np.asarray(rotate(state.tcp_wxyz[3:],backend.offset))
    x,y,z=offset;skew=torch.as_tensor([[0.,-z,y],[z,0.,-x],[-y,x,0.]],device=backend.device,dtype=qdesired.dtype)
    jacobian=view.get_jacobians()[0,rm._jacobi_body_idx,:6][:,ids].clone();jacobian[:3]-=skew@jacobian[3:]
    twist=torch.as_tensor([*linear,*angular],device=backend.device,dtype=jacobian.dtype)
    qvelocity=jacobian.T@torch.linalg.solve(jacobian@jacobian.T+torch.eye(6,device=backend.device)*1e-8,twist)
    limits=view.get_dof_max_velocities()[0,ids].to(qvelocity.device)
    qvelocity*=min(1.,float(torch.min(limits/(qvelocity.abs()+1e-12))))
    previous=getattr(backend,'pd_previous_desired_velocity',view.get_dof_velocities()[0,ids].to(qvelocity.device))
    acceleration=(qvelocity-previous)/backend.dt;backend.pd_previous_desired_velocity=qvelocity.clone()
    mass=view.get_generalized_mass_matrices()[0][ids][:,ids].to(qvelocity.device)
    torque=mass@acceleration+view.get_coriolis_and_centrifugal_compensation_forces()[0,ids].to(qvelocity.device)
    disabled=rm.cfg.robot.spawn.rigid_props.disable_gravity
    if disabled is not True and disabled is not False:raise RuntimeError('Unknown native robot gravity setting')
    if not disabled:torque+=view.get_gravity_compensation_forces()[0,ids].to(qvelocity.device)
    cap=view.get_dof_max_forces()[0,ids].to(qvelocity.device);torque=torque.clamp(-cap,cap)
    stiffness=view.get_dof_stiffnesses()[0,ids].to(qvelocity.device)
    if not torch.all(stiffness>0):raise RuntimeError('Inverse-PD map requires original positive arm stiffness')
    # Real motor saturation still acts on the TOTAL native PD output. This
    # only biases its position reference; no state or external force is set.
    bounds=view.get_dof_limits()[0,ids].to(qvelocity.device)
    reference=(qdesired+torque/stiffness).clamp(bounds[:,0]+.005,bounds[:,1]-.005)
    rm.set_arm(reference,vel=qvelocity,force=False)
    backend.controller.joint_reference=reference.clone();backend.controller.joint_velocity=qvelocity.clone()
    evidence.update(adapter='own-robot-inverse-native-PD-v1',feedforward_torque_Nm=torque.detach().cpu().tolist(),
        native_PD_gains_and_effort_caps_changed=False,task_object_mass_or_pose_read=False)
    return evidence
