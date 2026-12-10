"""Public, known task conditions; independent of the striker mass estimate."""
import math


MODEL_CONSTANTS = dict(family="ipc_barrier", moving_body_model="affine_body",
                       time_integrator="bdf1", prescribed_restitution_coefficient=None)
MODEL_POSITIVE_FIELDS = (
    "physics_timestep_s", "normal_resistance_Pa", "contact_activation_distance_m",
    "friction_regularization_velocity_m_s", "newton_velocity_tolerance_m_s",
    "linear_solver_relative_tolerance",
)


def _number(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid environment condition: {name}")
    value = float(value)
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"Invalid environment condition: {name}")
    return value


def public_environment_conditions(value):
    """Validate required quantities and rebuild an explicit public whitelist."""
    if value.get("source") != "live_task_environment":
        raise ValueError("Task environment conditions must come from the live scene")
    raw = value["collision_model"]
    impulse = raw.get('family') == 'rigid_disk_normal_impulse'
    constants = (dict(family='rigid_disk_normal_impulse',moving_body_model='affine_body_with_rigid_pair_impulse',
                      time_integrator='bdf1_split_impulse',prescribed_restitution_coefficient=.20)
                 if impulse else MODEL_CONSTANTS)
    for key, expected in constants.items():
        if raw.get(key, object()) != expected:
            raise ValueError(f"Unsupported collision model condition: {key}")
    model = dict(constants)
    model.update({key: _number(raw[key], key) for key in MODEL_POSITIVE_FIELDS})
    model["object_object_friction_coefficient"] = _number(
        raw["object_object_friction_coefficient"], "object_object_friction_coefficient", zero=True)
    if impulse:
        if model['object_object_friction_coefficient'] != 0:
            raise ValueError('Rigid centre-normal impulse has no tangential friction')
        required=dict(normal='line_of_centres_xy',tangential_response='unchanged_no_torque',
                      other_contacts='uipc_ipc',uipc_stone_pair_contact_enabled=False,
                      activation='approaching_within_one_physics_step')
        law=raw['impulse_law']
        if set(law)!=set(required)|{'collision_radius_m','activation_gap_m'} or any(law[k]!=v for k,v in required.items()):
            raise ValueError('Invalid rigid impulse law')
        model['impulse_law']={**required, 'collision_radius_m':_number(law['collision_radius_m'],'rigid radius'),
                              'activation_gap_m':_number(law['activation_gap_m'],'impulse activation gap',zero=True)}
    friction = value["table_friction_coefficients"]
    result=dict(source="live_task_environment", collision_model=model,
                target_mass_kg=_number(value["target_mass_kg"], "target_mass_kg"),
                table_friction_coefficients={
                    body: _number(friction[body], f"table_friction_{body}", zero=True)
                    for body in ("striker", "target")})
    if 'curling_rink' in value:
        # This is an explicitly validated public description, not private state.
        from mass_collision.curling import validate_public_rink
        result['curling_rink']=validate_public_rink(value['curling_rink'])
    if impulse and ('curling_rink' not in result or model['impulse_law']['collision_radius_m']!=result['curling_rink']['stone_radius_m']
                    or model['impulse_law']['activation_gap_m']>1e-5):
        raise ValueError('Rigid disk collider must match the declared curling rink')
    return result


def read_task_environment_conditions(task, read_mass):
    """Read configured runtime physics and target mass, never striker mass."""
    active = task.uipc_sim.sio.to_json()['__data__']['config']
    tab = task.uipc_sim.scene.contact_tabular()
    elements = task.mass_contact_elements_private
    pair = tab.at(elements['striker'].id(), elements['target'].id())
    impulse = 'stone_pair_collision' in getattr(task,'settings',{})
    if not active['contact']['enable'] or not active['contact']['friction']['enable'] or pair.is_enabled()==impulse:
        raise RuntimeError('The public collision model requires enabled IPC contact and friction')
    raw=dict(source='live_task_environment',
        target_mass_kg=float(read_mass(task.target)['mass_kg']),
        table_friction_coefficients={
            body: float(tab.at(elements[body].id(), elements['ground'].id()).friction_rate())
            for body in ('striker', 'target')},
        collision_model=dict(
            family='ipc_barrier' if active['contact']['constitution'] == 'ipc' else active['contact']['constitution'],
            moving_body_model='affine_body', time_integrator=active['integrator']['type'],
            physics_timestep_s=active['dt'], normal_resistance_Pa=float(pair.resistance()),
            contact_activation_distance_m=active['contact']['d_hat'],
            object_object_friction_coefficient=float(pair.friction_rate()),
            friction_regularization_velocity_m_s=active['contact']['eps_velocity'],
            newton_velocity_tolerance_m_s=active['newton']['velocity_tol'],
            linear_solver_relative_tolerance=active['linear_system']['tol_rate'],
            prescribed_restitution_coefficient=None))
    if impulse:
        from mass_collision.impulse import validate_pair
        condition=validate_pair(task.settings)
        if condition['restitution_coefficient'] != .20:
            raise RuntimeError('This declared experiment requires prescribed e=0.20')
        raw['collision_model'].update(family='rigid_disk_normal_impulse',
            moving_body_model='affine_body_with_rigid_pair_impulse',time_integrator='bdf1_split_impulse',
            prescribed_restitution_coefficient=condition['restitution_coefficient'],object_object_friction_coefficient=0.,
            impulse_law=dict(normal='line_of_centres_xy',tangential_response='unchanged_no_torque',other_contacts='uipc_ipc',
                uipc_stone_pair_contact_enabled=False,activation='approaching_within_one_physics_step',
                collision_radius_m=condition['collision_radius_m'],activation_gap_m=condition['activation_gap_m']))
    if 'curling' in getattr(task,'settings',{}):
        from mass_collision.curling import public_curling
        raw['curling_rink']=public_curling(task.settings)
        for obj in (task.striker,task.target):
            if not math.isclose(float(obj.cfg.constitution_cfg.m_kappa)*1e6,
                                raw['curling_rink']['body_rigidity_Pa'],rel_tol=1e-10):
                raise RuntimeError('Live stone constitution differs from the public rigidity')
        for zone in raw['curling_rink']['surface_zones']:
            element=elements['ice']['smooth' if zone['name']=='smooth_launch' else 'rough']
            for body in ('striker','target'):
                contact=tab.at(elements[body].id(),element.id())
                if not contact.is_enabled() or not math.isclose(float(contact.friction_rate()),zone['friction_coefficient'],abs_tol=1e-8):
                    raise RuntimeError('Live ice friction does not match the public rink')
    return public_environment_conditions(raw)
