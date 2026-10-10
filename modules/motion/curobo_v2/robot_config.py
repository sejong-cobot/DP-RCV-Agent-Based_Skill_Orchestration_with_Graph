"""Conservative static CAD sphere cover and the exact six-axis/TCP chain."""
import hashlib
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

WAREHOUSE = Path(__file__).resolve().parents[1]
ROOT = WAREHOUSE.parents[1]
URDF = ROOT / 'examples/isaac_h2017_palletizing/vendor/doosan-robot2/dsr_description2/urdf/h2017.urdf'
URDF_SHA = '854b41b8c7b096ed5cf6c2bef0467f7c9f31430cf1b8fb4afe79ba46e1a69384'
JOINT_NAMES = [f'joint_{i}' for i in range(1, 7)]
TOOL = 'six_cup_tcp'
PAYLOAD = 'attached_object'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cover_box(dimensions, spacing):
    dims = np.asarray(dimensions, float)
    if dims.shape != (3,) or np.any(dims <= 0) or not np.isfinite(dims).all() or spacing <= 0:
        raise ValueError('Positive finite box dimensions and spacing required')
    count = np.ceil(dims / spacing).astype(int)
    steps = dims / count
    centers = np.array(list(itertools.product(*[
        (np.arange(n)+.5)*step-size/2 for n, step, size in zip(count, steps, dims, strict=True)
    ])))
    return np.c_[centers, np.full(len(centers), np.linalg.norm(steps/2)+1e-7)]


def cover_convex(planes, bounds, spacing):
    """Every hull-intersecting grid cell is retained and enclosed by its sphere.

    Plane rejection uses the minimum over the complete cell, so it cannot
    discard any cell intersecting the convex hull. False occupied cells are
    conservative. This covers volume, not merely sampled mesh vertices.
    """
    bounds, planes = np.asarray(bounds, float), np.asarray(planes, float)
    if bounds.shape != (2, 3) or planes.ndim != 2 or planes.shape[1] != 4:
        raise ValueError('Invalid static convex model')
    spheres = cover_box(bounds[1]-bounds[0], spacing)
    spheres[:, :3] += bounds.mean(0)
    dims = bounds[1]-bounds[0]
    half = dims / np.ceil(dims/spacing) / 2
    rhs = -planes[:, 3] + np.abs(planes[:, :3]) @ half
    retained = []
    for block in np.array_split(spheres, max(1, int(np.ceil(len(spheres)/512)))):
        retained.append(block[np.all(block[:, :3] @ planes[:, :3].T <= rhs+1e-10, axis=1)])
    return np.concatenate(retained)


def _sphere_rows(values):
    return [{'center': row[:3].tolist(), 'radius': float(row[3])} for row in values]


def build_robot_config(output, *, spacing=.04, runtime_verification='full'):
    from suction_geometry import tool_geometry

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    verify=runtime_verification!='none'
    if verify and sha(URDF) != URDF_SHA:
        raise ValueError('Official H2017 URDF changed')
    manifest_path = WAREHOUSE/'fixtures/h2017_collision_convex_hulls.json'
    manifest = json.loads(manifest_path.read_text())
    bindings = {str(manifest_path): sha(manifest_path)} if verify else {}
    for name, expected in (manifest['source_sha256'].items() if verify else []):
        path = ROOT/name
        if sha(path) != expected:
            raise ValueError('Official collision source changed: '+name)
        bindings[str(path.resolve())] = expected
    plane_path = ROOT/manifest['planes_file']
    if verify and sha(plane_path) != manifest['planes_sha256']:
        raise ValueError('Official convex plane cache changed')
    if verify:bindings[str(plane_path)] = sha(plane_path)
    spheres = {}
    # These hulls approach one another in valid folded and descent postures.
    # Finer complete-cell covers avoid false overlaps while retaining every
    # occupied cell and nonadjacent self-collision pair. Targeted refinement
    # keeps the default native sphere count within the 32-bit kernel extent.
    spacing_limits = {'link_2/collision_1':.025, 'link_2/collision_2':.025,
                      'link_4/collision_0':.021}
    component_spacing = {}
    with np.load(plane_path, allow_pickle=False) as arrays:
        for component in manifest['components']:
            cell_spacing=min(spacing,spacing_limits.get(component['name'],spacing))
            component_spacing[component['name']]=cell_spacing
            vals = cover_convex(arrays[component['plane_key']], component['local_bounds_m'], cell_spacing)
            transform = np.asarray(component['collision_origin'])
            vals[:, :3] = vals[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            spheres.setdefault(component['link'], []).extend(_sphere_rows(vals))
    geometry = tool_geometry()
    tool_spheres = []
    for primitive in geometry['primitives']:
        dims = (primitive['dimensions_m'] if primitive['kind']=='box' else
                [2*primitive['radius_m'], 2*primitive['radius_m'], primitive['height_m']])
        vals = cover_box(dims, min(spacing, .012))
        vals[:, :3] += primitive['center_tcp_m']
        # Cylinders use enclosing box cells, explicitly conservative.
        tool_spheres.extend(_sphere_rows(vals))
    spheres[TOOL] = tool_spheres
    tree = ET.parse(URDF)
    root = tree.getroot()
    package = URDF.resolve().parent.parent
    for mesh in root.findall('.//mesh'):
        name = mesh.get('filename')
        if name.startswith('package://dsr_description2/'):
            mesh.set('filename', str(package/name.split('package://dsr_description2/', 1)[1]))
    # Explicit planner dynamics approximation: official URDF tensor plus tool
    # inertia in its eigenbasis. The native USD uses an automatic principal-axis
    # sentinel; resolved PhysX tensor parity has NOT been established.
    inertial = root.find("link[@name='link_6']/inertial")
    mass = float(inertial.find('mass').get('value'))
    origin = inertial.find('origin')
    com = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    origin.set('xyz', ' '.join(map(str, (mass*com+1.2*np.array([0,0,.095]))/(mass+1.2))))
    inertial.find('mass').set('value', str(mass+1.2))
    inertia = inertial.find('inertia')
    mat = np.array([[float(inertia.get('i'+a+b if a<=b else 'i'+b+a)) for b in 'xyz'] for a in 'xyz'])
    vals, axes = np.linalg.eigh(mat)
    mat = axes @ np.diag(vals+np.array([.016,.020,.008])) @ axes.T
    for i,a in enumerate('xyz'):
        for k,b in enumerate('xyz'):
            if i<=k:inertia.set('i'+a+b, str(mat[i,k]))
    for name, parent, xyz in [(TOOL,'link_6','0 0 0.18'),(PAYLOAD,TOOL,'0 0 0')]:
        link = ET.SubElement(root,'link',name=name)
        inertial = ET.SubElement(link,'inertial')
        ET.SubElement(inertial,'origin',xyz='0 0 0',rpy='0 0 0')
        ET.SubElement(inertial,'mass',value='0.0')
        ET.SubElement(inertial,'inertia',ixx='0',ixy='0',ixz='0',iyy='0',iyz='0',izz='0')
        joint = ET.SubElement(root,'joint',name=name+'_fixed',type='fixed')
        ET.SubElement(joint,'parent',link=parent);ET.SubElement(joint,'child',link=name)
        ET.SubElement(joint,'origin',xyz=xyz,rpy='0 0 0')
    urdf_path = output/'h2017_six_cup.urdf'
    tree.write(urdf_path, encoding='utf-8', xml_declaration=True)
    # Native base spheres would falsely overlap the mounted lift and link_2.
    # Every returned path MUST pass the independent continuous fixed-base CAD
    # guard, including tool/payload; only adjacent base/link_1 is exempt.
    fixed_base_spheres = spheres.pop('base_link')
    links = [*[f'link_{i}' for i in range(1,7)], TOOL, PAYLOAD]
    ignores = {a: [b] for a,b in zip(links[:-1],links[1:],strict=True)}
    # Fixed tool is part of link_6; neighbouring wrist housings are contiguous.
    ignores['link_5'] += [TOOL]
    ignores['link_6'] += [PAYLOAD]
    config = {'robot_cfg': {'load_dynamics': True, 'kinematics': {
        'urdf_path':str(urdf_path), 'asset_root_path':str(package), 'base_link':'base_link',
        'tool_frames':[TOOL], 'collision_link_names':links, 'collision_spheres':spheres,
        'collision_sphere_buffer':0.0, 'self_collision_buffer':{k:0.0 for k in links},
        # Empty attachment capacity still consumes native self-collision shared
        # memory. 384 covers the commissioned payloads and a 9 x 7 x 6 grid.
        'self_collision_ignore':ignores, 'extra_collision_spheres':{PAYLOAD:384},
        'cspace':{'joint_names':JOINT_NAMES, 'default_joint_position':
                  [3.161993518,.279475243,-1.798018300,-.000407908,-1.623253353,.0201758034],
                  'cspace_distance_weight':[1.]*6,'null_space_weight':[1.]*6,
                  'max_acceleration':2.0,'max_jerk':10.0,'position_limit_clip':0.00001}}}}
    path = output/'robot.json'
    path.write_text(json.dumps(config, indent=2)+'\n')
    receipt = {'official_source_sha256':bindings,'generated_urdf_sha256':sha(urdf_path) if verify else None,
               'robot_config_sha256':sha(path) if verify else None, 'sphere_count_by_link':{k:len(v) for k,v in spheres.items()},
               'convex_component_grid_spacing_m':component_spacing,
               'tool_geometry':geometry, 'tool_flange_to_tcp_m':[0,0,.18],
               'fixed_base_guard_required':verify, 'omitted_fixed_base_sphere_count':len(fixed_base_spheres),
               'runtime_verification':runtime_verification,
               'dynamics':{'model':'official_URDF_plus_tool_eigenbasis_augmentation_approximation',
                           'native_inertia_parity_verified':False,
                           'native_torque_cost_uses_this_approximation':True,
                           'scope':'Mass/COM augmentation follows tool calibration; resolved native inertia tensor parity and actuator torque compliance are not certified.'},
               'scope':('Static official robot collision convex hulls and all authored six-cup primitives conservatively covered by enclosing grid-cell spheres. Native planner geometry approximation; per-tick physical guards retained. Dynamics metadata loaded; no torque-limit/servo-equivalence certification.' if verify else
                        'Native planning geometry only. Fixed-base spheres omitted; no complementary independent collision approval. No source hash verification or physical acceptance claim.')}
    (output/'robot_provenance.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return path


def interior_box_search_spheres(dimensions, spacing=.05):
    """Strictly interior native search aid; it is NOT a box collision cover.

    Every accepted loaded curve additionally requires exact continuous payload
    versus the unchanged world and nonadjacent robot CAD guards.
    """
    values=cover_box(dimensions,spacing)
    dimensions=np.asarray(dimensions,float)
    cell=dimensions/np.ceil(dimensions/spacing)
    # A millimetre of interior clearance avoids FP32 tangent-contact rejection
    # in the search proxy. The exact, unshrunk box still requires both guards.
    radius=float(np.min(cell)/2-.001)
    if radius<=0:raise ValueError('Payload too small for native search aid')
    values[:,3]=radius
    return values
