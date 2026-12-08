"""Policy camera boundary: remove render-only oracle widgets, never collision geometry.

Install before task construction in a NEW native engineering package. Old releases
and diagnostic videos remain unchanged. There is no force/pose/physics setter here.
"""
PROFILE = 'no_simulator_diagnostics_v1'
RULER_ROOT = '/World/GravityCompressionStyle/CompressionRuler'


def verify_render_only(prims):
    """Reject a subtree with any physics/collision registration before hiding it."""
    for prim in prims:
        schemas = [str(x).lower() for x in prim.GetAppliedSchemas()]
        if any(any(k in name for k in ('physics', 'physx', 'collision', 'rigidbody', 'uipc')) for name in schemas):
            raise ValueError('Policy mask cannot hide physics geometry')
        if any(str(a.GetName()).lower().startswith(('physics:', 'physx', 'uipc')) for a in prim.GetAttributes()):
            raise ValueError('Policy mask cannot hide physics properties')


def hide_ruler(ruler):
    from pxr import Usd, UsdGeom
    if ruler.root != RULER_ROOT or ruler.metadata.get('collisions') is not False or ruler.metadata.get('render_only') is not True:
        raise ValueError('Unknown diagnostic renderer')
    prim = ruler.stage.GetPrimAtPath(RULER_ROOT)
    if not prim.IsValid():
        raise ValueError('Missing diagnostic renderer')
    subtree = list(Usd.PrimRange(prim))
    verify_render_only(subtree)
    hidden = 0
    for item in subtree:
        imageable = UsdGeom.Imageable(item)
        if imageable:
            imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            hidden += 1
    if not hidden:
        raise ValueError('No actual render primitive was hidden')
    ruler.policy_visual_boundary = dict(profile=PROFILE,render_only=True,physics_modified=False,hidden_render_primitives=hidden)


def install():
    from gravity_compression.ruler import CompressionRuler
    from agent_harness.sensors import NativeSensorPort
    if getattr(NativeSensorPort, '_policy_v3_installed', False):
        raise RuntimeError('Visual policy boundary already installed')
    original_init, original_capture = CompressionRuler.__init__, NativeSensorPort.__call__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Hide before the first camera render, avoiding a cached oracle frame.
        hide_ruler(self)

    def capture(self):
        ruler = getattr(self.task, 'compression_ruler', None)
        if ruler is not None:
            hide_ruler(ruler)  # Recheck rather than trusting an earlier marker.
        result = original_capture(self)
        if ruler is not None:
            result['policy_visual_boundary'] = dict(ruler.policy_visual_boundary)
        return result

    CompressionRuler.__init__ = initialize
    NativeSensorPort.__call__ = capture
    NativeSensorPort._policy_v3_installed = True


def main():
    import argparse, runpy, sys
    parser = argparse.ArgumentParser()
    parser.add_argument('--module', choices=['gravity_compression.agent_worker'], required=True)
    args, rest = parser.parse_known_args()
    install()
    sys.argv = [args.module, *rest]
    runpy.run_module(args.module, run_name='__main__')


if __name__ == '__main__':
    main()
