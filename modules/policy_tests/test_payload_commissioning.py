"""Commissioned workpiece mass is an explicit planning input, not scene telemetry."""
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


HERE = Path(__file__).parent


def commissioned_workspace(tmp_path, monkeypatch, mass):
    source = HERE / 'run.py'
    tree = ast.parse(source.read_text())
    boundary = next(i for i, node in enumerate(tree.body)
                    if isinstance(node, ast.ImportFrom) and node.module == 'isaacsim')
    args = [str(source), '--output', str(tmp_path), '--stations', '1', '--limit', '1',
            '--source-layout', str(HERE / 'fixtures/02_uniform_default.json'),
            '--source-transform', 'translation_only', '--source-contract', 'web_catalog',
            '--source-offset-xy-m', '.12', '0', '--runtime-verification', 'none']
    if mass is not None:
        args += ['--payload-mass-kg', str(mass)]
    monkeypatch.setattr(sys, 'argv', args)
    namespace = {'__file__': str(source)}
    exec(compile(ast.Module(body=tree.body[:boundary], type_ignores=[]), str(source), 'exec'), namespace)
    imported = json.loads((tmp_path / 'source_layout.json').read_text())
    loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                and ast.unparse(node.target) == 'station' and ast.unparse(node.iter) == 'args.stations')
    start = next(i for i, node in enumerate(loop.body) if isinstance(node, ast.Assign)
                 and ast.unparse(node.targets[0]) == 'workspace')
    stop = next(i for i, node in enumerate(loop.body) if isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == 'address')
    from lift100 import lift100_configuration
    namespace.update(np=np, station=1, folder=tmp_path,
                     plant=SimpleNamespace(lift100_metadata=lift100_configuration(verify=False)))
    exec(compile(ast.Module(body=loop.body[start:stop], type_ignores=[]), str(source), 'exec'), namespace)
    return json.loads((tmp_path / 'commissioned_workspace.json').read_text()), imported


@pytest.mark.parametrize('specified,expected', [(None, 4.), (3., 3.), (2.5, 2.5)])
def test_mass_reaches_planning_without_changing_or_reading_scene_carton_mass(
        tmp_path, monkeypatch, specified, expected):
    recipe, imported = commissioned_workspace(tmp_path, monkeypatch, specified)
    from unchecked_worker import UncheckedWarehousePolicy
    policy = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    policy.recipe = recipe
    policy.current = {'size': [.4, .3, .24]}
    policy.grasp_tcp_to_top = np.eye(4)
    assert policy.payload()['mass_kg'] == expected
    assert len(imported['cartons']) == 24
    assert {box['mass_kg'] for box in imported['cartons']} == {3.}
    assert 'cartons' not in recipe and 'source_layout' not in recipe
    if specified is None:
        assert 'payload_mass_upper_kg' not in recipe
    else:
        assert recipe['payload_mass_upper_kg'] == specified
        assert recipe['payload_mass_source'] == 'explicit_workpiece_specification'
        assert policy.payload()['mass_source'] == 'explicit_workpiece_specification'


@pytest.mark.parametrize('mass', ['0', '-1', 'nan', 'inf'])
def test_invalid_commissioned_mass_stops_before_simulator_start(tmp_path, monkeypatch, capsys, mass):
    with pytest.raises(SystemExit) as stopped:
        commissioned_workspace(tmp_path, monkeypatch, mass)
    assert stopped.value.code == 2
    assert '--payload-mass-kg must be finite and positive' in capsys.readouterr().err
