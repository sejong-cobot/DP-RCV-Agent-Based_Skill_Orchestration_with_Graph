"""USD geometry for the stationary commissioned Lift100, without simulator APIs."""
import hashlib
from pathlib import Path

from pxr import Gf, Sdf, UsdGeom, UsdPhysics


def bundled_lift100_asset(runtime_root):
    """Resolve inside the copied runtime so frozen snapshots remain complete."""
    asset = Path(runtime_root).resolve() / 'assets/lift100/lift100_stationary.usda'
    if not asset.is_file():
        raise FileNotFoundError(f'Required bundled Lift100 CAD asset is missing: {asset}')
    return asset


def _cube(stage, path, size, position, color, *, collision=False, visible=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    cube.AddScaleOp().Set(Gf.Vec3d(*map(float, size)))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if not visible:
        cube.CreateVisibilityAttr('invisible')
    return cube


def build_lift100(stage, path, configuration, *, visual_asset=None):
    """Add fixed physical support; visual CAD never changes collision calibration."""
    if visual_asset is not None:
        visual_asset = Path(visual_asset)
        if not visual_asset.is_file():
            raise FileNotFoundError(visual_asset)
    root = UsdGeom.Xform.Define(stage, path)
    root.GetPrim().CreateAttribute('lift100:extensionMeters', Sdf.ValueTypeNames.Double).Set(
        configuration['extension_m'])
    root.GetPrim().CreateAttribute('lift100:axisDynamicallyActuated', Sdf.ValueTypeNames.Bool).Set(False)
    root.GetPrim().SetCustomDataByKey('stateSource', configuration['state_source'])
    support = configuration['planner_obstacles'][0]
    _cube(stage, path + '/SupportEnvelope', support['dims'], support['center_world_m'],
          [.25, .25, .25], collision=True, visible=False)
    base = configuration['world_from_robot_base']
    x, y, height = base[0][3], base[1][3], base[2][3]
    if visual_asset is not None:
        visual = UsdGeom.Xform.Define(stage, path + '/ManufacturerCAD')
        visual.AddTranslateOp().Set(Gf.Vec3d(x, y, 0))
        visual.GetPrim().GetReferences().AddReference(str(visual_asset))
        source = 'official_step_converted_with_calibrated_stationary_extension'
    else:
        # These visible dimensions are a declared simulation proxy. The exact
        # official dimensions are enforced by the separate physical envelope.
        _cube(stage, path + '/ProxyFloorPlate', [.325, .492, .015], [x, y + .036, .0075], [.2, .22, .24])
        _cube(stage, path + '/ProxyOuterColumn', [.305, .39, .65], [x, y, .34], [.78, .79, .8])
        _cube(stage, path + '/ProxyInnerColumn', [.27, .35, height - .665],
              [x, y, (.665 + height) / 2], [.66, .68, .7])
        _cube(stage, path + '/ProxyMountInterface', [.3, .35, .015],
              [x, y, height - .0075], [.25, .27, .28])
        source = 'dimensioned_simulation_proxy'
    return {'visual_source': source, 'visual_asset': str(visual_asset) if visual_asset else None,
            'visual_asset_sha256': hashlib.sha256(visual_asset.read_bytes()).hexdigest() if visual_asset else None,
            'visual_extension_model': ('Rigid CAD components; inferred equal 60/120 mm telescope-stage split'
                                       if visual_asset else 'Manufacturer-dimension simulation proxy'),
            'loose_cables': 'Omitted: supplied routing extends below floor; installed routing is not calibrated',
            'collision_source': 'manufacturer_dimension_conservative_static_envelope',
            'axis_dynamically_actuated': False,
            'support_prim': path + '/SupportEnvelope'}
