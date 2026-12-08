"""Explicit privileged distance feedback; never executes a descent or force."""
import math
from .selected_hole_geometry import SelectedHoleAlignment,BottomGeometry

PROTOCOL='youngs-selected-hole-geometry-depth-v2'
CONDITION='privileged_bottom_geometry_XY_and_distance_assistance'


class SelectedHoleDepthAlignment(SelectedHoleAlignment):
    def __init__(self,*,holes,mouth_z_m,measure,minimum_immersion_m,**kwargs):
        super().__init__(holes=holes,mouth_z_m=mouth_z_m,measure=measure,**kwargs)
        self.depths={h['hole_id']:float(h['depth_m']) for h in holes}
        self.minimum_immersion_m=float(minimum_immersion_m)
        if (not math.isfinite(self.minimum_immersion_m) or self.minimum_immersion_m<=0 or
                any(not math.isfinite(d) or d<self.minimum_immersion_m for d in self.depths.values())):
            raise ValueError('Missing public hole depth/official immersion geometry')

    def catalog(self):
        return dict(super().catalog(),protocol=PROTOCOL,condition=CONDITION,
            vertical_distance_feedback=True,vertical_feedback_requires_Agent_selected_hole=True,
            distance_field='episode.selected_hole_distance',automatically_descends=False,
            positive_gap_means_above_surface=True,whole_bottom_immersion_uses_highest_bottom_vertex=True,
            distance_does_not_prove_contact_or_fit_or_success=True)

    def distance(self,*,hole_id,read):
        if hole_id not in self.depths:raise ValueError('Agent must explicitly select a public hole first')
        before=read()
        try:sample=self.measure()
        except (ValueError,TypeError) as error:raise RuntimeError('Invalid privileged distance measurement') from error
        after=read()
        if after!=before:raise RuntimeError('Distance measurement changed robot state or clock')
        if type(sample) is not BottomGeometry or sample.maximum_z_m is None:
            raise RuntimeError('Distance feedback requires measured minimum and maximum bottom heights')
        if not 0<=before.control_step-sample.sample_control_step<=1:
            raise RuntimeError('Stale or future bottom distance measurement')
        mouth=self.mouth_z_m;depth=self.depths[hole_id];floor=mouth-depth
        return dict(protocol=PROTOCOL,condition=CONDITION,privileged_geometry=True,hole_id=hole_id,
            control_step=before.control_step,geometry_sample_control_step=sample.sample_control_step,
            mouth_z_world_m=mouth,floor_z_world_m=floor,socket_depth_m=depth,
            bottom_lowest_clearance_above_mouth_m=sample.minimum_z_m-mouth,
            bottom_highest_clearance_above_mouth_m=sample.maximum_z_m-mouth,
            whole_bottom_immersion_m=mouth-sample.maximum_z_m,
            additional_geometric_descent_to_minimum_immersion_m=max(0.,sample.maximum_z_m-(mouth-self.minimum_immersion_m)),
            bottom_lowest_clearance_above_floor_m=sample.minimum_z_m-floor,
            bottom_highest_clearance_above_floor_m=sample.maximum_z_m-floor,
            bottom_face_height_span_m=sample.maximum_z_m-sample.minimum_z_m,
            minimum_immersion_m=self.minimum_immersion_m,
            positive_clearance_means_above_surface=True,negative_clearance_means_below_surface=True,
            descending_distance_is_geometric_not_a_force_or_fit_guarantee=True,
            floor_distance_is_not_contact_force=True,measurement_is_not_task_success=True,
            physics_steps_advanced=0,material_GT_used=False)
