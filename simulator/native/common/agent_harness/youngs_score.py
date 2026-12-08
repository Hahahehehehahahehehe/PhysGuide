"""Independent official1mm Youngs score from measured scalar quantities.

No teacher controller, grip state, seated flag, GT modulus or policy callback
is consumed. The evaluator owns the insertion window. Native floor force and
actual entering-segment centroid are measurements, never boolean verdicts.
"""
import math


def score_measurements(rows,settings,*,first_insertion_step,control_dt,
                       cylinder_floor_contact_n,gel_floor_separation_m,
                       entering_segment_error_m):
    if not rows or control_dt<=0:raise ValueError('Missing Youngs physical scoring clock')
    if abs(settings['socket_depth_m']-.002)>1e-12:
        raise ValueError('Official Youngs score requires original2mm socket')
    cap=settings['axial_force_cap_n']*(1+settings['axial_force_overshoot_fraction'])
    if abs(cap-.3125)>1e-12:raise ValueError('Official Youngs absolute axial budget changed')
    required=['left_normal_n','right_normal_n','depth_m','floor_contact_n','tilt_deg',
              'bottom_xy_error_to_hole_m','socket_axis_force_n','max_vertex_speed_m_s']
    previous=None;peak=0.;stable=0;maximum_stable=0;seated=False;seating_step=None;window_count=0
    tolerance=max(settings['clamp_force_tolerance_n'],4.*settings['clamp_force_tolerance_fraction'])
    for index,row in enumerate(rows,1):
        if row['step']!=index:raise ValueError('Youngs scoring trace must retain every control interval')
        if previous is not None and (row['task_control_step']!=previous['task_control_step']+1 or row['physics_substep']!=previous['physics_substep']+1):
            raise ValueError('Native Youngs robot clock discontinuity')
        if abs(row['time_s']-index*control_dt)>1e-8:raise ValueError('Youngs scoring time mismatch')
        if not math.isfinite(row['socket_axis_force_n']):raise ValueError('Nonfinite native axial force')
        previous=row;peak=max(peak,row['socket_axis_force_n'])
        if row['step']<first_insertion_step:continue
        if any(row.get(k) is None or not math.isfinite(row[k]) for k in required):
            raise ValueError('Missing/nonfinite measured Youngs scoring quantity')
        window_count+=1
        error=max(abs(row['left_normal_n']-4.),abs(row['right_normal_n']-4.))
        if abs(error-row['force_error_n'])>1e-10:raise ValueError('Youngs force-error measurement is not referenced to original4N')
        ready=(row['depth_m']>=.001 and row['floor_contact_n']>=settings['floor_contact_threshold_n']
            and error<=tolerance and row['tilt_deg']<=settings['max_tilt_deg']
            and row['bottom_xy_error_to_hole_m']<=settings['insertion_xy_tolerance_m']
            and row['socket_axis_force_n']<=cap and row['max_vertex_speed_m_s']<=settings['shape_speed_tolerance_m_s'])
        stable=stable+1 if ready else 0;maximum_stable=max(maximum_stable,stable)
        if not seated and stable*control_dt>=settings['seating_hold_s']:
            seated=True;seating_step=row['step']
    if not window_count:raise ValueError('Youngs insertion evaluation window is empty')
    floor_measurements=(cylinder_floor_contact_n,gel_floor_separation_m,entering_segment_error_m)
    if any(v is None or not math.isfinite(v) for v in floor_measurements):
        raise ValueError('Independent actual cylinder-floor/entering-geometry measurement unavailable')
    floor_ok=(cylinder_floor_contact_n>=settings['floor_contact_threshold_n']
        and gel_floor_separation_m>4*settings['contact_d_hat_m'])
    centered=entering_segment_error_m<=settings['insertion_xy_tolerance_m']
    budget=peak<=cap
    return dict(success=bool(seated and centered and budget and floor_ok),seated=bool(seated and centered),
        axial_force_budget_respected=budget,maximum_socket_axis_force_n=peak,
        actual_cylinder_floor_contact_audited=floor_ok,actual_cylinder_floor_contact_n=cylinder_floor_contact_n,
        gel_floor_separation_m=gel_floor_separation_m,entering_segment_error_m=entering_segment_error_m,
        scoring_protocol='youngs-compliant-seating-v3',minimum_immersion_m=.001,
        first_insertion_step=first_insertion_step,physics_steps=len(rows),insertion_intervals=window_count,
        maximum_ready_intervals=maximum_stable,maximum_ready_duration_s=maximum_stable*control_dt,
        first_seated_step=seating_step,force_target_per_jaw_n=4.,force_tolerance_n=tolerance,
        absolute_axial_limit_n=cap,original_thresholds_unchanged=True,teacher_flags_used=False)


def nearest_physical_hole(holes,bottom_center_xy):
    """Evaluator-only association of a measured body with public geometry.

    This neither locks a policy choice nor changes any fixture/robot state.
    Every original seating/centering/force predicate still has to pass.
    """
    if not holes or len(bottom_center_xy)!=2:raise ValueError('Missing public hole geometry or measured bottom centroid')
    return min(holes,key=lambda h:sum((float(a)-float(b))**2 for a,b in zip(h['center_world_xy_m'],bottom_center_xy)))


def native_floor_measurements(fixture,*,hole_target_xy=None):
    """Exact original bottom-vertex contact-gradient measurement, read-only."""
    import numpy as np
    from cylinder_task.geometry import inserted_segment_envelope
    points=fixture.positions('cylinder');floor_z=fixture.s['socket_top_m']-fixture.s['socket_depth_m']
    dhat=fixture.s['contact_d_hat_m'];near=fixture.bottom_ids[points[fixture.bottom_ids,2]<=floor_z+2*dhat]
    idx,gradient=fixture.task.uipc_sim.get_contact_gradient()
    start=int(fixture.task.uipc_sim._system_vertex_offsets['uipc::backend::cuda::GlobalVertexManager'][fixture.task.cylinder.global_system_id])
    selected=np.isin(idx,start+near)
    force=max(0.,float((-gradient[selected]/fixture.task.physics_dt**2).sum(0)[2]))
    gel_min=min(float(np.asarray(p.gelpad.geo_slot_list[0].geometry().positions().view()).reshape(-1,3)[:,2].min()) for p in fixture.task._tactile_manager.tactiles.values())
    body=fixture.bodies['cylinder']
    poly=inserted_segment_envelope(body['rest'],points,body['tets'],depth=fixture.s['socket_depth_m'],reference_xy=[0.,0.])
    target=fixture.hole_target_xy if hole_target_xy is None else hole_target_xy
    error=float(np.linalg.norm(np.asarray(poly.centroid.coords[0])-target))
    if getattr(fixture.task,'_v3_backend',None) is not None:
        from .v3_score_evidence import export_floor
        export_floor(fixture,points=points,idx=idx,gradient=gradient,start=start,target=target,
            gels=[np.asarray(p.gelpad.geo_slot_list[0].geometry().positions().view()).reshape(-1,3).copy()
                  for p in fixture.task._tactile_manager.tactiles.values()])
    return dict(cylinder_floor_contact_n=force,gel_floor_separation_m=gel_min-floor_z,entering_segment_error_m=error)
