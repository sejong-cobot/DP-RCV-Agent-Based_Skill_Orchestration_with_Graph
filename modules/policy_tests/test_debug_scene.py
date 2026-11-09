"""H1 scene allocation and USD collision fidelity without starting Isaac Sim."""
import ast
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from layout import scene_profile_configuration
from test_camera_topology import plant_class


def debug_configuration(**kwargs):
    options = dict(camera_topology='active-pair', camera_station_indices=[0],
                   home_station_indices=[0])
    options.update(kwargs)
    return scene_profile_configuration('h1-debug', **options)


@pytest.mark.parametrize('options', [
    {'camera_topology': 'all'}, {'camera_station_indices': None},
    {'camera_station_indices': []}, {'camera_station_indices': [1]},
    {'camera_station_indices': [0, 1]}, {'camera_station_indices': [False]},
    {'home_station_indices': [1]}, {'home_station_indices': [0, 1]},
    {'source_layout': {'station_index': 1}}, {'source_layout': {'station_index': False}},
])
def test_debug_profile_rejects_station_remapping_before_native_allocation(options):
    with pytest.raises(ValueError, match='h1-debug'):
        debug_configuration(**options)


def test_profile_keeps_legacy_default_and_allows_h1_nominal_source():
    warehouse = scene_profile_configuration('warehouse')
    debug = debug_configuration(home_station_indices=None)
    assert warehouse['instantiated_station_indices'] == [0, 1, 2]
    assert warehouse['idle_robot_indices'] == [0, 1, 2, 3]
    assert warehouse['workspace_mark_count'] == 672
    assert debug['instantiated_station_indices'] == [0]
    assert debug['idle_robot_indices'] == []
    assert debug['workspace_mark_count'] == 0
    assert debug['appearance_matches_warehouse'] is False
    assert debug['retained_room_collision'] is True
    with pytest.raises(ValueError, match='Unknown scene'):
        scene_profile_configuration('minimal')


def extracted_functions(filename, names, dependencies):
    source = Path(__file__).with_name(filename)
    tree = ast.parse(source.read_text())
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(dependencies)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


def test_debug_room_keeps_every_commissioned_collider_and_all_lights():
    # The real USD authoring and visibility semantics run on CPU; only the
    # textured box wrapper is replaced, as its PhysX extension needs Isaac.
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
    from planning_scene import commissioned_room

    def native_box(stage, path, size, position, mat):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddScaleOp().Set(Gf.Vec3d(*size))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        return shape.GetPrim()

    build_room = extracted_functions('scene.py', {'build_room'}, dict(
        box=native_box, UsdGeom=UsdGeom, UsdLux=UsdLux, Gf=Gf))['build_room']
    mats = dict.fromkeys(('floor', 'wall', 'metal'))
    full, debug = Usd.Stage.CreateInMemory(), Usd.Stage.CreateInMemory()
    build_room(full, mats)
    build_room(debug, mats, scene_profile='h1-debug')
    bounds = []
    for stage in (full, debug):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'], False, True)
        rows = {}
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
                rows[str(prim.GetPath())] = (list(box.GetMin()), list(box.GetMax()))
        bounds.append(rows)
    assert bounds[0] == bounds[1]
    assert len(bounds[1]) == len(commissioned_room([0, 0, 0])) == 12
    for row in commissioned_room([0, 0, 0]):
        center, size = np.asarray(row['pose'][:3]), np.asarray(row['dims'])
        expected = np.array([center - size/2, center + size/2])
        assert sum(np.allclose(pair, expected, atol=2e-6, rtol=0)
                   for pair in bounds[1].values()) == 1
    for prim in debug.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            expected = 'inherited' if str(prim.GetPath()).endswith('/Floor') else 'invisible'
            assert UsdGeom.Imageable(prim).GetVisibilityAttr().Get() == expected
    lights = [prim for prim in full.Traverse() if prim.HasAPI(UsdLux.LightAPI)]
    assert len(lights) == 9
    for prim in lights:
        other = debug.GetPrimAtPath(prim.GetPath())
        assert other.GetTypeName() == prim.GetTypeName()
        assert {str(attr.GetName()): attr.Get() for attr in other.GetAttributes()} == {
            str(attr.GetName()): attr.Get() for attr in prim.GetAttributes()}


class AllocationComplete(Exception):
    """Stop at the simulator reset boundary after the real actor construction."""


def allocate_scene(tmp_path, monkeypatch, profile, *, source=None, lift100=False):
    from camera_topology import station_camera_indices

    calls = {key: [] for key in ('references', 'pallets', 'cartons', 'rings', 'lift', 'room')}
    class Prim:
        def __init__(self, path):
            self.path = path

        def GetReferences(self):
            return SimpleNamespace(AddReference=lambda asset: calls['references'].append((self.path, asset)))

    class Stage:
        def DefinePrim(self, path, kind):
            return Prim(path)

        def GetPrimAtPath(self, path):
            return Prim(path)

        def SetDefaultPrim(self, prim):
            pass

        def Traverse(self):
            return []

    class NativeWorld:
        def __init__(self, **kwargs):
            self.scene = SimpleNamespace(add=lambda actor: actor)

        def reset(self):
            raise AllocationComplete()

    stage = Stage()
    fake_sensor = SimpleNamespace(sensor_capture_profile=lambda profile: None)
    monkeypatch.setitem(sys.modules, 'zivid_sensor', fake_sensor)
    def no_cad(*args):
        raise AssertionError('debug mode must not load the Lift100 manufacturer CAD')
    def lift(stage, path, config, **options):
        calls['lift'].append((deepcopy(config), options))
        return {'visual_source': 'dimensioned_simulation_proxy'}
    monkeypatch.setitem(sys.modules, 'lift100_scene', SimpleNamespace(
        bundled_lift100_asset=no_cad, build_lift100=lift))
    cls = plant_class(Path=Path, deepcopy=deepcopy, DATA=Path('/unused-assets'), ROOT=tmp_path,
        station_camera_indices=station_camera_indices, Kinematics=lambda: object(),
        CalibratedGravity=lambda: object(), World=NativeWorld,
        omni=SimpleNamespace(usd=SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage))),
        make_materials=lambda stage: dict.fromkeys(('metal', 'yellow', 'blue')),
        build_room=lambda *args, **kw: calls['room'].append(kw),
        transform=lambda *args: None, pedestal=lambda *args: None,
        portable_robot_paint=lambda *args: None,
        SingleArticulation=lambda path, **kw: SimpleNamespace(path=path),
        SingleRigidPrim=lambda path, **kw: SimpleNamespace(path=path),
        GripperView=lambda **kw: kw,
        workspace_ring=lambda *args: calls['rings'].append(args),
        build_pallet=lambda *args, **kw: calls['pallets'].append((args[1], deepcopy(kw))),
        build_carton=lambda *args, **kw: calls['cartons'].append((args[1], np.array(args[2]),
                                                               list(args[3]), deepcopy(kw))))
    cls._create_cameras = lambda self, **kw: None
    plant = cls.__new__(cls)
    with pytest.raises(AllocationComplete):
        cls.__init__(plant, object(), tmp_path, scene_profile=profile,
                     camera_topology='active-pair', camera_station_indices=[0],
                     initial_home_station_indices=[0], source_layout=source,
                     lift100=lift100, runtime_verification='none')
    return plant, calls


@pytest.mark.parametrize('imported', [False, True])
def test_debug_constructor_allocates_only_h1_preserving_all_its_cartons(tmp_path, monkeypatch, imported):
    from source_layout import load_source_layout

    source = (load_source_layout(Path(__file__).with_name('fixtures') / '02_uniform_default.json',
        transform_mode='translation_only', contract='web_catalog', runtime_verification='none')
        if imported else None)
    original = deepcopy(source)
    full, full_calls = allocate_scene(tmp_path/'full', monkeypatch, 'warehouse', source=source)
    debug, calls = allocate_scene(tmp_path/'debug', monkeypatch, 'h1-debug', source=source)
    assert source == original
    assert len(full.robots) == 3 and len(full.idle_robots) == 4
    assert len(debug.robots) == 1 and len(debug.grippers) == 1 and len(debug.idle_robots) == 0
    assert len(calls['references']) == 1
    assert calls['references'][0][0] == '/World/Stations/H1'
    assert len(full_calls['rings']) == 7 and not calls['rings']
    assert calls['room'] == [{'scene_profile': 'h1-debug'}]
    assert len(debug.boxes) == (24 if imported else 16)
    assert debug.box_meta == [row for row in full.box_meta if row['station'] == 0]
    assert len(calls['pallets']) == 2
    assert calls['pallets'] == full_calls['pallets'][:2]
    assert debug.camera_station_indices == (0,)
    assert debug.scene_profile_metadata['instantiated_h2017_count'] == 1
    assert debug.scene_profile_metadata['instantiated_a0912_count'] == 0
    assert debug.scene_profile_metadata['instantiated_carton_count'] == len(debug.boxes)
    assert debug.scene_profile_metadata['carton_count_by_station'] == {'0': len(debug.boxes)}
    for actual, expected in zip(calls['cartons'], full_calls['cartons']):
        assert actual[0] == expected[0]
        np.testing.assert_array_equal(actual[1], expected[1])
        assert actual[2:] == expected[2:]


def test_debug_lift_uses_existing_calibration_without_loading_cad(tmp_path, monkeypatch):
    from lift100 import lift100_configuration

    plant, calls = allocate_scene(tmp_path, monkeypatch, 'h1-debug', lift100=True)
    assert len(calls['lift']) == 1
    config, options = calls['lift'][0]
    assert options == {'visual_asset': None}
    assert config['planner_obstacles'] == lift100_configuration(payload_mass_kg=4., verify=False)['planner_obstacles']
    assert plant.scene_profile_metadata['lift100_visual'] == 'dimensioned_simulation_proxy'


def test_lift_visual_proxy_keeps_the_native_support_collider(tmp_path):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from lift100 import lift100_configuration

    functions = extracted_functions('lift100_scene.py', {'_cube', 'build_lift100'}, dict(
        Gf=Gf, Sdf=Sdf, UsdGeom=UsdGeom, UsdPhysics=UsdPhysics, Path=Path, hashlib=hashlib))
    build_lift100 = functions['build_lift100']
    cad = Usd.Stage.CreateInMemory()
    cad.SetDefaultPrim(UsdGeom.Xform.Define(cad, '/LiftVisual').GetPrim())
    UsdGeom.Cube.Define(cad, '/LiftVisual/CosmeticMesh')
    asset = tmp_path/'lift.usda'
    cad.GetRootLayer().Export(str(asset))
    config = lift100_configuration(verify=False)
    full, debug = Usd.Stage.CreateInMemory(), Usd.Stage.CreateInMemory()
    build_lift100(full, '/Lift', config, visual_asset=asset)
    metadata = build_lift100(debug, '/Lift', config)
    for stage in (full, debug):
        colliders = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
        assert [str(prim.GetPath()) for prim in colliders] == ['/Lift/SupportEnvelope']
    support_full, support_debug = (stage.GetPrimAtPath('/Lift/SupportEnvelope') for stage in (full, debug))
    for name in ('xformOp:translate', 'xformOp:scale', 'visibility', 'physics:collisionEnabled'):
        assert support_full.GetAttribute(name).Get() == support_debug.GetAttribute(name).Get()
    assert not debug.GetPrimAtPath('/Lift/ManufacturerCAD')
    assert len(list(debug.GetPrimAtPath('/Lift').GetChildren())) == 5
    assert metadata['visual_source'] == 'dimensioned_simulation_proxy'
    assert metadata['visual_asset_sha256'] is None


def test_gui_debug_view_uses_viewport_without_allocating_a_sensor(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, 'isaacsim.core.utils.viewports',
                        SimpleNamespace(set_camera_view=lambda **kw: calls.append(kw)))
    cls = plant_class()
    plant = cls.__new__(cls)
    plant.scene_profile_metadata = {}
    plant._set_debug_view()
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0]['eye'], [5.1, -2.4, 3.6])
    np.testing.assert_array_equal(calls[0]['target'], [2.15, 1.8, .9])
    assert plant.scene_profile_metadata['gui_view_request'] == 'h1_workcell_perspective'
