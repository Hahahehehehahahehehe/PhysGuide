"""Read-only collision scoring windows derived from actual native events.

The public verb does not choose a scoring stage. This module has no robot,
environment stepping, unknown-property or command interface.
"""


def impact_sample(row,settings):
    moving=row['target']['velocity_m_s'][0]>.01
    if 'stone_pair_collision' in settings:
        event=row.get('pair_impulse_index')
        return moving and isinstance(event,int) and not isinstance(event,bool) and event>=0
    return moving and row['gap_x_m']<=.003


def physical_scoring_rows(rows,settings):
    impacted=False;result=[]
    for row in rows:
        impacted=impacted or impact_sample(row,settings)
        result.append(dict(row,phase='collision_rest' if impacted else 'launch_motion'))
    return result


def irreversible_failure(score):
    """Only predicates fixed forever by the original first-impact history."""
    if not score or not score.get('collision_observed'):return None
    if score.get('released_before_impact') is False:return 'original_release_guard_failed'
    if score.get('no_robot_contact_after_impact') is False:return 'original_postimpact_contact_failed'
    return None
