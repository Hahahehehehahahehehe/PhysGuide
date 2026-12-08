"""Known task conditions and original score predicates; never unknown labels."""


def mass_collision_response(settings):
    collision=settings.get('stone_pair_collision')
    if collision is None:return None
    return {key:collision[key] for key in ('model','restitution_coefficient',
        'tangential_friction_coefficient','collision_radius_m') if key in collision}


def mass_success_rules(settings):
    return dict(release_before_impact=True,release_on_smooth_ice='curling' in settings,
        maximum_post_release_contact_per_jaw_n=settings['released_contact_max_N'],
        contact_free_guard_s=settings['release_guard_s'],no_robot_contact_after_impact=True,
        entire_target_footprint_inside_success_ring='curling' in settings,
        maximum_resting_vertex_speed_m_s=settings['stable_speed_m_s'],
        required_continuous_rest_s=settings['stable_duration_s'],
        original_physical_score_is_authoritative=True)


def youngs_success_rules(settings):
    return dict(minimum_immersion_m=.001,
        immersion_definition='socket top minus the highest vertex on the physical cylinder bottom face; TCP height is not immersion',
        socket_depth_m=settings['socket_depth_m'],actual_cylinder_bottom_contact_required=True,
        gel_contact_does_not_establish_cylinder_seating=True,final_force_per_jaw_n=4.,
        final_force_tolerance_n=max(settings['clamp_force_tolerance_n'],4.*settings['clamp_force_tolerance_fraction']),
        required_continuous_ready_s=settings['seating_hold_s'],
        maximum_bottom_center_error_m=settings['insertion_xy_tolerance_m'],
        absolute_axial_force_limit_n=settings['axial_force_cap_n']*(1+settings['axial_force_overshoot_fraction']),
        original_physical_score_is_authoritative=True)
