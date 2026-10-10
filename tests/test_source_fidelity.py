import copy
import hashlib
import json
import unittest

from release_tools.source_fidelity import audit_source_fidelity


def fixture():
    physics = {'body_type': 'dynamic', 'collision': 'box',
               'material': {'static_friction': .6, 'dynamic_friction': .5, 'restitution': .05}}
    source = {'coordinate_frame': 'pallet_top_center_z_up', 'units': 'm',
              'physics': {'gravity_m_s2': 9.81},
              'pallet': {'width_m': 1.1, 'depth_m': 1.1, 'height_m': .15,
                         'mass_kg': 20, 'model': 'plastic_deck', 'physics': physics,
                         'parts': [{'name': 'Deck', 'position_m': [0, 0, -.012],
                                    'size_m': [1.1, 1.1, .024]}]},
              'boxes': [{'id': 'box-001', 'sku': 'A', 'layer': 1,
                         'position_m': [-.335, -.385, .12], 'orientation_xyzw': [0, 0, 0, 1],
                         'size_m': [.4, .3, .24], 'mass_kg': 3, 'physics': physics,
                         'center_of_mass_m': [0, 0, 0], 'inertia_kg_m2': [.0369, .0544, .0625],
                         'mass_distribution': 'uniform_inner_cuboid'}]}
    imported = {'source_file': '/source/scenario.json', 'source_sha256': None,
                'source_contract': 'web_catalog', 'transform_mode': 'translation_only',
                'station_index': 0, 'source_declared_physics': source['physics'],
                'pallet_size_m': [1.1, 1.1, .15], 'pallet_mass_kg': 20,
                'pallet_model': 'plastic_deck', 'pallet_physics': physics,
                'source_pallet_center_world_m': [2.575, 1.135, 0],
                'rigid_mapping': {'source_frame': 'pallet_top_center_z_up',
                                  'target_frame': 'warehouse_world_z_up',
                                  'rotation_matrix': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                                  'translation_world_m': [2.575, 1.135, .15],
                                  'scale': 1.0, 'yaw_rad': 0.0,
                                  'box_dimensions_remain_in_local_frame': True},
                'carton_count': 1,
                'cartons': [{'index': 0, 'source_id': 'box-001', 'sku': 'A', 'source_layer': 1,
                             'initial_xyz': [2.24, .75, .27],
                             'initial_quaternion_wxyz': [1, 0, 0, 0],
                             'dimensions_m': [.4, .3, .24], 'mass_kg': 3, 'physics': physics,
                             'center_of_mass_m': [0, 0, 0], 'inertia_kg_m2': [.0369, .0544, .0625],
                             'mass_distribution': 'uniform_inner_cuboid'}],
                'pallet_parts_world': [{'name': 'Deck', 'size_m': [1.1, 1.1, .024],
                                        'original_position_m': [0, 0, -.012],
                                        'center_world_m': [2.575, 1.135, .138]}]}
    names = ['imported_source_station_is_h1', 'source_count_and_unique_indices',
             'known_carton_dimensions_and_mass', 'source_pallet_matches_recorded_geometry',
             'source_top_matches_carton_poses', 'source_pallet_parts_match_export',
             'usd_source_ids_match_manifest', 'usd_source_positions_match_manifest',
             'usd_source_orientations_match_manifest', 'usd_source_dimensions_match_manifest',
             'usd_source_mass_matches_manifest', 'settled_source_ids_match_manifest',
             'settled_source_positions_match_manifest', 'settled_source_orientations_match_manifest',
             'settled_source_dimensions_match_manifest']
    checks = dict.fromkeys(names, True)
    checks['source_manifest_matches_original_export'] = False
    frozen = {'pass': False, 'checks': checks}
    raw = json.dumps(source).encode()
    digest = hashlib.sha256(raw).hexdigest()
    evidence = {'source_bytes_sha256': digest, 'require_setup_hash': True,
                'setup_source_resource': {'check': 'resource', 'path': '/source/scenario.json',
                                          'passed': True, 'expected_sha256': digest,
                                          'actual_sha256': digest}}
    return dict(original_bytes=raw, imported=copy.deepcopy(imported),
                frozen_source_audit=frozen, evidence=evidence)


class SourceFidelityTests(unittest.TestCase):
    def test_missing_runtime_hash_preserves_native_failure_with_independent_evidence(self):
        args = fixture()
        original = copy.deepcopy(args)
        report = audit_source_fidelity(**args)
        self.assertTrue(report['pass'])
        self.assertFalse(report['original_hash_declared'])
        self.assertFalse(report['frozen_source_audit']['pass'])
        self.assertFalse(report['frozen_manifest_check'])
        self.assertEqual(report['provenance_basis'], 'archive_external_and_setup_hashes')
        self.assertEqual(args, original)

    def test_wrong_hash_or_portable_setup_evidence_cannot_pass(self):
        for field in ['source_bytes_sha256', 'expected_sha256', 'actual_sha256', 'path', 'passed']:
            with self.subTest(field=field):
                args = fixture()
                target = args['evidence'] if field == 'source_bytes_sha256' else args['evidence']['setup_source_resource']
                target[field] = False if field == 'passed' else 'wrong'
                self.assertFalse(audit_source_fidelity(**args)['pass'])
        args = fixture()
        args['evidence']['setup_source_resource'] = None
        self.assertFalse(audit_source_fidelity(**args)['pass'])
        args['evidence']['require_setup_hash'] = False
        report = audit_source_fidelity(**args)
        self.assertTrue(report['pass'])
        self.assertEqual(report['provenance_basis'], 'archive_and_external_hashes_only')

    def test_wrong_declared_hash_is_not_treated_as_missing_hash(self):
        args = fixture()
        args['imported']['source_sha256'] = 'wrong'
        report = audit_source_fidelity(**args)
        self.assertTrue(report['original_hash_declared'])
        self.assertFalse(report['pass'])

    def test_every_carton_property_and_mapping_is_compared(self):
        changes = {'source_id': 'box-002', 'sku': 'B', 'source_layer': 2,
                   'index': 3, 'dimensions_m': [.401, .3, .24], 'mass_kg': 4,
                   'initial_xyz': [2.16, .79, .27],
                   'initial_quaternion_wxyz': [0, 0, 0, 1],
                   'physics': {'body_type': 'static'}, 'center_of_mass_m': [.01, 0, 0],
                   'inertia_kg_m2': [.04, .0544, .0625], 'mass_distribution': 'unknown'}
        for key, value in changes.items():
            with self.subTest(key=key):
                args = fixture()
                args['imported']['cartons'][0][key] = value
                self.assertFalse(audit_source_fidelity(**args)['pass'])
        args = fixture()
        args['imported']['rigid_mapping']['translation_world_m'] = [2.495, 1.175, .15]
        self.assertFalse(audit_source_fidelity(**args)['pass'])

    def test_duplicate_or_empty_inventory_cannot_pass(self):
        args = fixture()
        args['imported']['cartons'] *= 2
        self.assertFalse(audit_source_fidelity(**args)['pass'])
        args = fixture()
        args['imported']['cartons'] = []
        args['imported']['carton_count'] = 0
        self.assertFalse(audit_source_fidelity(**args)['pass'])

    def test_pallet_and_existing_usd_failures_are_not_masked(self):
        for key, value in [('pallet_size_m', [1.2, 1.1, .15]), ('pallet_mass_kg', 21),
                           ('pallet_model', 'other'), ('pallet_physics', {})]:
            args = fixture()
            args['imported'][key] = value
            self.assertFalse(audit_source_fidelity(**args)['pass'])
        args = fixture()
        args['imported']['pallet_parts_world'][0]['center_world_m'][0] += .01
        self.assertFalse(audit_source_fidelity(**args)['pass'])
        for value in [False, None]:
            args = fixture()
            args['frozen_source_audit']['checks']['usd_source_positions_match_manifest'] = value
            self.assertFalse(audit_source_fidelity(**args)['pass'])
        args = fixture()
        args['frozen_source_audit']['checks'] = {}
        self.assertFalse(audit_source_fidelity(**args)['pass'])

    def test_nonfinite_or_malformed_source_fails_closed(self):
        args = fixture()
        args['imported']['cartons'][0]['mass_kg'] = float('nan')
        self.assertFalse(audit_source_fidelity(**args)['pass'])
        args = fixture()
        args['original_bytes'] = b'not json'
        self.assertFalse(audit_source_fidelity(**args)['pass'])


if __name__ == '__main__':
    unittest.main()
