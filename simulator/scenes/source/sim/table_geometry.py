"""Cross-check the UIPC tabletop against the native finite plate collider."""
import math

PLATE_TOP_M = .0025  # Frozen plate.usda: 5 mm box centred at world Z=0.


def finite_table_surface(bounds):
    kept, skipped = [], []
    for name, low, high in bounds:
        finite = all(math.isfinite(v) and abs(v) < 100 for v in (*low, *high))
        solid = all(b-a > 1e-7 for a, b in zip(low, high))
        (kept if finite and solid else skipped).append((name, low, high))
    if not kept:
        raise RuntimeError('No finite solid tabletop collider found')
    return {'top_height_m': max(high[2] for _, _, high in kept),
            'finite_colliders': [name for name, _, _ in kept],
            'excluded_non_solid_or_unbounded': [name for name, _, _ in skipped]}


def inspect_table_surface(stage, root_pattern):
    import re
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
    roots = [p for p in stage.Traverse() if re.fullmatch(root_pattern, str(p.GetPath()))]
    if len(roots) != 1:
        raise RuntimeError('Expected exactly one physical tabletop root')
    bounds = []
    for p in Usd.PrimRange(roots[0]):
        if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            box = cache.ComputeWorldBound(p).ComputeAlignedRange()
            bounds.append((str(p.GetPath()), list(box.GetMin()), list(box.GetMax())))
    return finite_table_surface(bounds)
