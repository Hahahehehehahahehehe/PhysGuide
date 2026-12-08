"""Robot-only pose-reference decoding before the unchanged A native boundary.

Read live PhysX FK/Jacobian, not a cached high-level pose or an expert servo's
internal integrator. No task-object pose, material, force target or phase tape.
This is an explicit new reference adapter, not a claim that A.track is an
inverse of its achieved-state recording.
"""


def submit(backend,target):
    import torch
    from isaaclab.utils.math import compute_pose_error
    from sim.tcp import tcp_to_hand_pose
    rm=backend.controller.rm;robot=rm.robot;view=robot.root_physx_view
    hand=view.get_link_transforms()[0,rm._body_idx]
    actual_p=hand[:3][None];actual_q=hand[[6,3,4,5]][None]
    desired=tcp_to_hand_pose(target,rm)
    tensor=lambda x:torch.as_tensor(x,device=backend.device,dtype=hand.dtype)[None]
    ep,er=compute_pose_error(actual_p,actual_q,tensor(desired.p),tensor(desired.q),rot_error_type='axis_angle')
    j=view.get_jacobians()[0,rm._jacobi_body_idx,:6][:,backend.arm_ids]
    dq=j.T@torch.linalg.solve(j@j.T+torch.eye(6,device=backend.device,dtype=j.dtype)*1e-8,torch.cat((ep[0],er[0])))
    limit=view.get_dof_max_velocities()[0,backend.arm_ids].to(dq.device)*backend.dt
    dq*=min(1.,float(torch.min(limit/(dq.abs()+1e-12))))
    q=view.get_dof_positions()[0,backend.arm_ids].to(dq.device)
    bounds=view.get_dof_limits()[0,backend.arm_ids].to(dq.device)
    reference=(q+dq).clamp(bounds[:,0]+.005,bounds[:,1]-.005)
    velocity=(reference-q)/backend.dt
    rm.set_arm(reference,vel=velocity,force=False)
    backend.controller.joint_reference=reference.clone();backend.controller.joint_velocity=velocity.clone()
    return dict(adapter='native-FK-pose-reference-v1',position_error_before_m=float(torch.linalg.norm(ep)),
        rotation_error_before_rad=float(torch.linalg.norm(er)),original_A_native_boundary=True,
        new_reference_inverse_kinematics=True,robot_or_object_state_written_by_adapter=False)
