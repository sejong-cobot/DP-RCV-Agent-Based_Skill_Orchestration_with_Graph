"""Rebuild the seven locked runtime layers in an explicitly owned data root.

Standard-library entry point; downloads and compilation happen only in the named
stages. Checkpoints/assets and simulator validation are separate operations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


OWNER = '.gap-setup-owned.json'
STAGES = ('init', 'sources', 'packages', 'native', 'links', 'check')
PACKAGE_GROUPS = ('index', 'nvidia', 'torch', 'cu12_overrides')
NVIDIA_ONLY = {'isaacteleop', 'isaacsim-extscache-kit', 'isaacsim-extscache-kit-sdk'}
CU12_OVERRIDES = {'nvidia-cudnn-cu12', 'nvidia-nccl-cu12', 'nvidia-cusparselt-cu12',
                  'nvidia-nvshmem-cu12'}
RELATIVE_BINDINGS = {
    'ENV_ROOT': 'envs', 'BASE_ISAAC_ENV': 'envs/env_isaaclab',
    'PERCEPTION_ENV': 'envs/perception', 'ISAAC_PYTHON': 'envs/isaac-overlay/bin/python',
    'FOUNDATIONPOSE_PYTHON': 'envs/foundationpose/bin/python',
    'WAPR_PYTHON': 'envs/wapr/bin/python',
    'GRASPGEN_PYTHON': 'envs/graspgen/bin/python',
    'SAM3_PYTHON': 'envs/sam3-lift100-01/bin/python',
    'CUROBO_PYTHON': 'envs/curobo-v080/bin/python',
    'ISAACLAB_REPOSITORY': 'vendor/IsaacLab',
    'FOUNDATIONPOSE_REPOSITORY': 'vendor/FoundationPose',
    'WAPR_REPOSITORY': 'vendor/WAPR',
    'GRASPGEN_REPOSITORY': 'vendor/GraspGen', 'SAM3_REPOSITORY': 'vendor/sam3',
    'CUROBO_REPOSITORY': 'vendor/curobo-v0.8.0',
    'PYTORCH3D_REPOSITORY': 'vendor/pytorch3d',
    'NVDIFFRAST_REPOSITORY': 'vendor/nvdiffrast',
    'DOOSAN_REPOSITORY': 'vendor/doosan-robot2',
    'ZIVID_REPOSITORY': 'vendor/zivid-isaac-sim',
    'OPEN_ROBOT_SKILLS_REPOSITORY': 'vendor/open-robot-skills',
    'SAM3_CHECKPOINT': 'models/sam3/sam3.pt',
    'FOUNDATIONPOSE_MODEL_ROOT': 'models/foundationpose',
    'WAPR_CACHE_DIR': 'wapr',
    'GRASPGEN_MODEL_ROOT': 'models/graspgen/pretrained',
    'GRASPGEN_TRAINING_RUN': 'models/graspgen/finetuned_six_cup_v1',
    'FOUNDATIONPOSE_REFERENCE_ROOT': 'assets/foundationpose/web_layouts_03',
    'H2017_ROBOT_USD': 'assets/robots/h2017_six_cup_pbr.usdc',
    'A0912_ROBOT_USD': 'assets/robots/a0912_stationary.usdc',
    'BASELINE_ROBOT_ASSETS': 'assets/robots/baseline', 'VISION_TEXTURES': 'assets/textures',
    'ZIVID_ASSET_ROOT': 'assets/zivid', 'SOURCE_SCENARIO': 'assets/scenarios/02_uniform_default.json',
    'RUNTIME_ASSET_ROOT': 'release-assets/runtime-resources',
    'CACHE_ROOT': 'cache', 'HF_CACHE': 'cache/huggingface',
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def validate_cuda_arch(value):
    targets = value.replace(' ', ';').split(';')
    if not targets or any(not re.fullmatch(r'[0-9]+\.[0-9]+(?:\+PTX)?', x) for x in targets):
        raise ValueError('CUDA architecture must be explicit capabilities, e.g. --cuda-arch-list 8.9 or "8.9;12.0+PTX"')
    return ';'.join(dict.fromkeys(targets))


class Setup:
    def __init__(self, repository, data, cuda, *, cuda_arch=None, jobs=8,
                 pose_backend='foundationpose'):
        self.repository = Path(repository).resolve()
        self.data = Path(data).expanduser().absolute()
        self.cuda = Path(cuda).expanduser().absolute()
        self.cuda_arch = validate_cuda_arch(cuda_arch) if cuda_arch else None
        self.jobs = jobs
        if pose_backend not in ('foundationpose', 'wapr'):
            raise ValueError('--pose-backend must be foundationpose or wapr')
        self.pose_backend = pose_backend
        if jobs < 1:
            raise ValueError('--jobs must be positive')
        if self.data.resolve().is_relative_to(self.repository):
            raise ValueError('Keep environments and build artifacts outside the release repository')
        if self.data.is_symlink():
            raise ValueError('Data root must not be a symlink')
        self.index = read_json(self.repository / 'environments/environment-lock.json')
        self.layers = list(self.index['setup_order'])
        if pose_backend == 'wapr':
            self.layers[self.layers.index('foundationpose')] = 'wapr'
        self.python_version = self.index['python']
        self.bindings = {key: str(self.data / value) for key, value in RELATIVE_BINDINGS.items()}
        self.bindings.update(DATA_ROOT=str(self.data), CUDA_TOOLKIT=str(self.cuda), ROS_PREFIX='/opt/ros/jazzy')
        config = self.data / 'config/bindings.json'
        if config.is_file():
            saved = read_json(config)
            self.bindings.update(saved.get('bindings', saved))
        selection = self.data / 'config/setup.json'
        if selection.is_file() and read_json(selection).get('pose_backend') != pose_backend:
            raise ValueError('Existing setup selected a different pose backend; pass the same '
                             '--pose-backend or use a fresh --data-root')
        for key, value in self.bindings.items():
            if not isinstance(value, str) or not Path(value).is_absolute() or '@@' in value or '${' in value:
                raise ValueError(f'Binding {key} must be a concrete absolute path')
        if self.bindings['DATA_ROOT'] != str(self.data):
            raise ValueError('Existing bindings DATA_ROOT differs from --data-root')
        if self.bindings['CUDA_TOOLKIT'] != str(self.cuda):
            raise ValueError('Existing bindings CUDA_TOOLKIT differs from --cuda-toolkit; preserve or explicitly edit the configuration')
        self.bindings.pop('RUNTIME_ROOT', None)
        self.env = dict(os.environ)
        for name in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER',
                     'PYTORCH3D_FORCE_NO_CUDA', 'PYTORCH3D_NO_EXTENSION', 'UV_INDEX', 'UV_INDEX_URL',
                     'UV_EXTRA_INDEX_URL', 'UV_DEFAULT_INDEX', 'UV_NO_INDEX', 'UV_INDEX_STRATEGY',
                     'UV_NO_MANAGED_PYTHON', 'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'PIP_CONFIG_FILE',
                     'UV_NO_BUILD_ISOLATION', 'UV_NO_BUILD_ISOLATION_PACKAGE', 'PIP_NO_BUILD_ISOLATION'):
            self.env.pop(name, None)
        self.env.update(PYTHONNOUSERSITE='1', UV_NO_CONFIG='1', UV_MANAGED_PYTHON='1',
                        UV_CACHE_DIR=str(self.data / 'cache/uv'),
                        UV_PYTHON_INSTALL_DIR=str(self.data / 'toolchains/python'),
                        PIP_CACHE_DIR=str(self.data / 'cache/pip'),
                        TMPDIR=str(self.data / 'cache/tmp'),
                        XDG_CACHE_HOME=str(self.data / 'cache'), CUDA_HOME=str(self.cuda), CUDA_PATH=str(self.cuda),
                        CUDACXX=str(self.cuda / 'bin/nvcc'),
                        PATH=str(self.cuda / 'bin') + os.pathsep + self.env.get('PATH', ''),
                        LD_LIBRARY_PATH=str(self.cuda / 'lib64'), MAX_JOBS=str(jobs),
                        TORCH_EXTENSIONS_DIR=str(self.data / 'cache/torch_extensions'), CUROBO_USE_PYBIND='0')
        self.env.update(WAPR_CACHE_DIR=self.bindings['WAPR_CACHE_DIR'],
                        WAPR_BACKEND='torch', WAPR_RENDERER='ogl')

    def plan(self):
        prerequisites = ['uv==' + self.index['host_reference']['uv'], 'git', 'g++', 'make', 'cmake',
                         'pkg-config', 'CUDA toolkit 12.8', 'NVIDIA driver for simulation']
        if self.pose_backend == 'foundationpose':
            prerequisites += ['Eigen3 headers', 'Boost system/program_options headers']
        else:
            prerequisites += ['OpenGL and EGL development headers/libraries']
        return {'data_root': str(self.data), 'bindings': str(self.data / 'config/bindings.json'),
                'python': self.python_version, 'uv': self.index['host_reference']['uv'],
                'cuda_toolkit': str(self.cuda), 'cuda_arch_list': self.cuda_arch or 'detect on native stage',
                'pose_backend': self.pose_backend, 'layers': self.layers, 'stages': list(STAGES),
                'assets': 'Download models/assets separately; check does not claim simulator validation',
                'prerequisites': prerequisites}

    def safe_path(self, path):
        path = Path(path)
        if not path.resolve().is_relative_to(self.data.resolve()) or path == self.data:
            raise ValueError(f'Refusing writable path outside owned data root: {path}')
        current = path
        while current != self.data and current != current.parent:
            if current.is_symlink():
                raise ValueError(f'Refusing symlink in writable setup path: {current}')
            current = current.parent
        return path

    def require_owner(self, path):
        path = Path(path)
        if path != self.data:
            self.safe_path(path)
        marker = path / OWNER
        if marker.is_symlink() or not marker.is_file() or read_json(marker).get('data_root') != str(self.data):
            raise ValueError(f'Refusing unowned directory: {path}; use a fresh --data-root and run init')

    def initialize(self):
        marker = self.data / OWNER
        if not marker.exists():
            if self.data.exists() and any(self.data.iterdir()):
                raise ValueError(f'Refusing nonempty unowned data root: {self.data}; choose a fresh directory')
            self.data.mkdir(parents=True, exist_ok=True)
            write_json(marker, {'schema_version': 1, 'data_root': str(self.data)})
        self.require_owner(self.data)
        config = self.safe_path(self.data / 'config/bindings.json')
        if not config.exists():
            write_json(config, self.bindings)
        selection = self.safe_path(self.data / 'config/setup.json')
        if not selection.exists():
            write_json(selection, {'schema_version': 1, 'pose_backend': self.pose_backend})
        shell = self.safe_path(self.data / 'config/environment.sh')
        if not shell.exists():
            exports = dict(GAP_DATA=str(self.data), CUDA_TOOLKIT=str(self.cuda),
                           POSE_BACKEND=self.pose_backend,
                           CUDA_HOME=str(self.cuda), CUDA_PATH=str(self.cuda),
                           LD_LIBRARY_PATH=str(self.cuda / 'lib64'),
                           UV_CACHE_DIR=str(self.data / 'cache/uv'),
                           UV_PYTHON_INSTALL_DIR=str(self.data / 'toolchains/python'),
                           PIP_CACHE_DIR=str(self.data / 'cache/pip'),
                           TMPDIR=str(self.data / 'cache/tmp'),
                           XDG_CACHE_HOME=self.bindings['CACHE_ROOT'], HF_HOME=self.bindings['HF_CACHE'],
                           WAPR_CACHE_DIR=self.bindings['WAPR_CACHE_DIR'], WAPR_BACKEND='torch',
                           WAPR_RENDERER='ogl')
            content = '# Generated by release_tools.setup_environment; source this file in Bash.\n'
            content += ''.join(f'export {key}={shlex.quote(value)}\n' for key, value in exports.items())
            prefix = os.pathsep.join(map(str, (self.cuda / 'bin', self.data / 'envs/tools/bin', self.data / 'bin')))
            content += f'export PATH={shlex.quote(prefix)}:"$PATH"\n'
            shell.write_text(content)
        for relative in ('cache/pip', 'cache/uv', 'cache/tmp', 'cache/huggingface', 'setup-inputs', 'setup-logs'):
            self.safe_path(self.data / relative).mkdir(parents=True, exist_ok=True)

    def prepare_build_temp(self):
        self.require_owner(self.data)
        self.safe_path(self.data / 'cache/tmp').mkdir(parents=True, exist_ok=True)

    def run(self, command, *, capture=False, cwd=None, extra_env=None):
        command = list(map(str, command))
        print('+ ' + shlex.join(command), file=sys.stderr, flush=True)
        env = dict(self.env, **(extra_env or {}))
        result = subprocess.run(command, cwd=cwd or self.data, env=env, text=True,
                                stdout=subprocess.PIPE if capture else None, check=True)
        return result.stdout.strip() if capture else ''

    def require_uv(self):
        if not shutil.which('uv', path=self.env['PATH']):
            raise ValueError('Missing uv; install uv==0.11.32 in your tools environment and add its bin directory to PATH')
        actual = self.run(['uv', '--version'], capture=True).split()
        expected = self.index['host_reference']['uv']
        if len(actual) < 2 or actual[1] != expected:
            raise ValueError(f'Expected uv=={expected}; found {" ".join(actual)}')

    def lock(self, layer):
        row = next(row for row in self.index['environments'] if row['name'] == layer)
        path = self.repository / 'environments' / row['lock_file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['lock_sha256']:
            raise ValueError(f'Environment lock digest mismatch: {path}')
        return read_json(path)

    def lock_inputs(self, layer):
        inputs = {group: [] for group in (*PACKAGE_GROUPS, 'sources', 'bundled')}
        for item in self.lock(layer)['own_distributions']:
            direct = item.get('direct_url')
            if direct and '@@RUNTIME_ROOT@@' in direct['url']:
                inputs['bundled'].append(item['canonical_name'])
            elif direct:
                inputs['sources'].append(item)
            else:
                name = item['canonical_name']
                if name in ('torch', 'torchvision'):
                    group = 'torch'
                elif name in NVIDIA_ONLY:
                    group = 'nvidia'
                elif layer == 'env_isaaclab' and name in CU12_OVERRIDES:
                    group = 'cu12_overrides'
                else:
                    group = 'index'
                inputs[group].append(f"{item['name']}=={item['version']}")
        return inputs

    def environment(self, layer):
        if layer not in self.layers:
            raise ValueError(f'Unknown layer: {layer}')
        return self.safe_path(Path(self.bindings['ENV_ROOT']) / layer)

    def site(self, layer):
        return self.environment(layer) / 'lib/python3.12/site-packages'

    def ensure_environment(self, layer):
        self.require_owner(self.data)
        path = self.environment(layer)
        if path.exists():
            self.require_owner(path)
        else:
            path.mkdir(parents=True)
            write_json(path / OWNER, {'data_root': str(self.data)})
        executable = path / 'bin/python'
        if not executable.exists():
            self.run(['uv', 'venv', '--allow-existing', '--python', self.python_version, path])
        actual = self.run([executable, '-I', '-c', 'import platform;print(platform.python_version())'], capture=True)
        if actual != self.python_version:
            raise ValueError(f'{layer}: expected Python {self.python_version}, found {actual}')
        return executable

    def source_rows(self):
        excluded = ({'WAPR'} if self.pose_backend == 'foundationpose' else
                    {'FoundationPose', 'pytorch3d', 'nvdiffrast'})
        return [row for row in read_json(self.repository / 'environments/sources.lock.json')['repositories']
                if row.get('path_template') and '@@RUNTIME_ROOT@@' not in row['path_template']
                and row['name'] not in excluded]

    def expand(self, text):
        for key, value in self.bindings.items():
            text = text.replace('@@' + key + '@@', value)
        if '@@' in text:
            raise ValueError(f'Unbound path token: {text}')
        return text

    def validate_source(self, path, row):
        actual = self.run(['git', '-C', path, 'rev-parse', 'HEAD'], capture=True, cwd=self.repository)
        if actual != row['commit']:
            raise ValueError(f"Unexpected revision for {row['name']}: expected {row['commit']}, found {actual}; existing checkout was preserved")
        dirty = self.run(['git', '-C', path, 'diff', 'HEAD', '--name-only'], capture=True, cwd=self.repository)
        if dirty:
            raise ValueError(f"Tracked changes in {row['name']}; preserve/review them before setup: {dirty}")

    def sources(self):
        self.require_owner(self.data)
        self.prepare_build_temp()
        if not shutil.which('git'):
            raise ValueError('Missing prerequisite: git')
        for row in self.source_rows():
            path = self.safe_path(Path(self.expand(row['path_template'])))
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                self.run(['git', 'clone', '--no-checkout', row['origin'], path])
                self.run(['git', '-C', path, 'checkout', '--detach', row['commit']])
                self.run(['git', '-C', path, 'submodule', 'update', '--init', '--recursive'])
            self.validate_source(path, row)
            submodules = self.run(['git', '-C', path, 'submodule', 'status', '--recursive'], capture=True)
            if any(line.startswith(('-', '+', 'U')) for line in submodules.splitlines()):
                raise ValueError(f"Uninitialized or changed submodules in {path}; restore locked submodules explicitly before continuing")

    def own_inventory(self, layer):
        executable = self.environment(layer) / 'bin/python'
        code = ('import importlib.metadata as m,json,re,sys; '
                'print(json.dumps({re.sub(r"[-_.]+","-",d.metadata["Name"]).lower():d.version '
                'for d in m.distributions(path=[sys.argv[1]])}))')
        return json.loads(self.run([executable, '-I', '-c', code, self.site(layer)], capture=True))

    def packages(self):
        self.require_owner(self.data)
        self.prepare_build_temp()
        self.require_uv()
        for tool in ('g++', 'make', 'cmake'):
            if not shutil.which(tool, path=self.env['PATH']):
                raise ValueError(f'Missing package-build prerequisite: {tool}; install build-essential and cmake')
        # Refuse every existing unowned target before downloading or modifying any layer.
        for layer in self.layers:
            path = self.environment(layer)
            if path.exists():
                self.require_owner(path)
            self.lock(layer)
        self.run(['uv', 'python', 'install', self.python_version])
        for layer in self.layers:
            executable = self.ensure_environment(layer)
            inputs = self.lock_inputs(layer)
            own = self.own_inventory(layer)
            changed = False
            override_receipt = self.data / 'setup-inputs' / f'{layer}.cu12-overrides-installed.json'
            for group in PACKAGE_GROUPS:
                full = self.safe_path(self.data / 'setup-inputs' / f'{layer}.{group}.txt')
                full.write_text('\n'.join(inputs[group]) + '\n')
                missing = [pin for pin in inputs[group] if own.get(re.sub(r'[-_.]+', '-', pin.split('==')[0]).lower()) != pin.split('==')[1]]
                if group == 'cu12_overrides' and inputs[group]:
                    # CU13 owns the same library filenames. Restore CU12 last even
                    # when its distribution metadata already reports the right pin.
                    if changed or not override_receipt.is_file() or read_json(override_receipt).get('pins') != inputs[group]:
                        missing = inputs[group]
                if missing:
                    pending = full.with_suffix('.pending.txt')
                    pending.write_text('\n'.join(missing) + '\n')
                    url = {'torch': 'https://download.pytorch.org/whl/cu128',
                           'nvidia': 'https://pypi.nvidia.com'}.get(group, 'https://pypi.org/simple')
                    if inputs['cu12_overrides']:
                        # Invalidate before starting: an interrupted installer can
                        # update metadata and clobber libraries before returning.
                        write_json(override_receipt, {'pending': True})
                    self.run(['uv', 'pip', 'install', '--python', executable, '--no-deps', '--reinstall',
                              '--index-url', url, '-r', pending])
                    changed = True
                    if group == 'cu12_overrides':
                        write_json(override_receipt, {'pins': inputs[group], 'installed_after': list(PACKAGE_GROUPS[:-1]),
                                   'reason': 'Restore observed CU12 libraries after overlapping CU13 distributions'})
            write_json(self.data / 'setup-inputs' / f'{layer}.sources.json', inputs['sources'])
        self.write_inheritance()

    def write_inheritance(self):
        self.require_owner(self.data)
        base, overlay, perception = map(lambda layer: str(self.site(layer)),
                                        ('env_isaaclab', 'isaac-overlay', 'perception'))
        ros = Path(self.bindings['ROS_PREFIX']) / 'lib/python3.12/site-packages'
        rows = {
            ('isaac-overlay', 'isaac_base.pth'): base + '\n',
            ('perception', 'h2017_dependencies.pth'): '\n'.join(([str(ros)] if ros.is_dir() else []) + [overlay, base]) + '\n',
            ('foundationpose', 'perception_dependencies.pth'): '\n'.join([perception, overlay, base]) + '\n',
            ('wapr', 'perception_dependencies.pth'): '\n'.join([perception, overlay, base]) + '\n',
            ('wapr', 'wapr_source.pth'): self.bindings['WAPR_REPOSITORY'] + '\n',
            ('graspgen', 'perception_deps.pth'): f'import site; site.addsitedir({perception!r})\n',
        }
        for (layer, name), content in rows.items():
            if layer not in self.layers:
                continue
            self.require_owner(self.environment(layer))
            path = self.safe_path(self.site(layer) / name)
            if path.exists():
                if path.read_text() != content:
                    raise ValueError(f'Conflicting existing inheritance file preserved: {path}')
            else:
                if not path.parent.is_dir():
                    raise ValueError(f'Missing environment site-packages: run packages before links ({path.parent})')
                path.write_text(content)

    def architecture(self):
        if self.cuda_arch:
            return self.cuda_arch
        if shutil.which('nvidia-smi'):
            try:
                output = self.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], capture=True)
                return validate_cuda_arch(';'.join(line.strip() for line in output.splitlines()))
            except (subprocess.CalledProcessError, ValueError):
                pass
        executable = self.environment('foundationpose' if self.pose_backend == 'foundationpose' else 'wapr') / 'bin/python'
        try:
            output = self.run([executable, '-I', '-c', 'import torch; '
                               'print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) '
                               'for i in range(torch.cuda.device_count())})))'], capture=True)
            return validate_cuda_arch(output)
        except (OSError, subprocess.CalledProcessError, ValueError):
            raise ValueError('Cannot detect CUDA architecture; provide --cuda-arch-list, for example 8.9 or 12.0') from None

    def native(self):
        self.require_owner(self.data)
        self.prepare_build_temp()
        self.require_uv()
        for layer in self.layers:
            self.require_owner(self.environment(layer))
        for tool in ('g++', 'make', 'pkg-config'):
            if not shutil.which(tool):
                raise ValueError(f'Missing native prerequisite: {tool}; install build-essential and pkg-config')
        if self.pose_backend == 'foundationpose':
            for path in ('/usr/include/eigen3/Eigen/Core', '/usr/include/boost/program_options.hpp'):
                if not Path(path).is_file():
                    raise ValueError(f'Missing native prerequisite: {path}; install libeigen3-dev and libboost-program-options-dev/libboost-system-dev')
        else:
            for library in ('egl', 'gl'):
                probe = subprocess.run(['pkg-config', '--exists', library], env=self.env)
                if probe.returncode:
                    raise ValueError(f'Missing WAPR OpenGL prerequisite: pkg-config {library}; '
                                     'install OpenGL/EGL development headers and libraries')
        nvcc = self.cuda / 'bin/nvcc'
        if not nvcc.is_file():
            raise ValueError(f'Missing CUDA compiler: {nvcc}; set --cuda-toolkit to a complete CUDA 12.8 toolkit')
        version = self.run([nvcc, '--version'], capture=True)
        if 'release 12.8' not in version:
            raise ValueError(f'Expected CUDA 12.8 compiler at {nvcc}; found {version}')
        self.write_inheritance()
        for row in self.source_rows():
            self.validate_source(Path(self.expand(row['path_template'])), row)
        architecture = self.architecture()
        native_env = {'TORCH_CUDA_ARCH_LIST': architecture, 'FORCE_CUDA': '1'}
        receipt = self.safe_path(self.data / 'setup-inputs/native-build.json')
        build_identity = {'cuda_arch_list': architecture, 'cuda_compiler': version, 'force_cuda': True,
                          'source_lock': hashlib.sha256((self.repository / 'environments/sources.lock.json').read_bytes()).hexdigest()}
        same_build = receipt.is_file() and read_json(receipt) == build_identity
        # Record completion only after every build succeeds. Invalidate an old
        # target before a rebuild so an interrupted attempt cannot look current.
        if not same_build:
            write_json(receipt, {'pending': build_identity})
        for layer in self.layers:
            executable = self.environment(layer) / 'bin/python'
            layer_env = dict(native_env, PATH=os.pathsep.join(
                [str(self.cuda / 'bin'), str(executable.parent), self.env['PATH']]))
            own = self.own_inventory(layer)
            for item in self.lock_inputs(layer)['sources']:
                cuda_extension = item['canonical_name'] in ('pytorch3d', 'nvdiffrast')
                if own.get(item['canonical_name']) == item['version'] and (not cuda_extension or same_build):
                    continue
                direct = item['direct_url']
                url = self.expand(direct['url'])
                if 'vcs_info' in direct:
                    commit = direct['vcs_info']['commit_id']
                    if not re.fullmatch('[0-9a-f]{40}', commit):
                        raise ValueError(f'Expected exact VCS commit for {item["name"]}')
                    target = f'git+{url}@{commit}'
                else:
                    target = url.removeprefix('file://')
                    self.safe_path(Path(target))
                editable = ['--editable'] if direct.get('dir_info', {}).get('editable') else []
                rebuild = ['--reinstall', '--no-cache'] if cuda_extension else []
                # VCS packages declare standalone backends (rl_games uses Poetry).
                # Their isolated build dependencies must not enter the runtime lock.
                isolation = [] if 'vcs_info' in direct else ['--no-build-isolation']
                self.run(['uv', 'pip', 'install', '--python', executable, '--no-deps',
                          *isolation, *rebuild, *editable, target], extra_env=layer_env)
        if self.pose_backend == 'wapr':
            wapr = self.environment('wapr') / 'bin/python'
            self.run([wapr, '-I', '-c', 'from wapr.ogl import ensure_ogl; ensure_ogl()'],
                     extra_env=dict(native_env, WAPR_BACKEND='torch', WAPR_RENDERER='ogl',
                                    WAPR_CACHE_DIR=self.bindings['WAPR_CACHE_DIR']))
            write_json(receipt, build_identity)
            return
        fp = self.environment('foundationpose') / 'bin/python'
        cmake = self.environment('foundationpose') / 'bin/cmake'
        native_env = dict(native_env, PATH=os.pathsep.join(
            [str(self.cuda / 'bin'), str(fp.parent), self.env['PATH']]))
        source = self.safe_path(Path(self.bindings['FOUNDATIONPOSE_REPOSITORY']) / 'mycpp')
        build = self.safe_path(source / 'build')
        pybind = self.run([fp, '-I', '-m', 'pybind11', '--cmakedir'], capture=True)
        self.run([cmake, '-S', source, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
                  '-DPYBIND11_FINDPYTHON=ON', f'-DPython_EXECUTABLE={fp}',
                  f'-Dpybind11_DIR={pybind}'], extra_env=native_env)
        self.run([cmake, '--build', build, '--parallel', self.jobs], extra_env=native_env)
        write_json(receipt, build_identity)

    def links(self):
        self.write_inheritance()
        if self.pose_backend == 'wapr':
            return
        path = self.safe_path(Path(self.bindings['FOUNDATIONPOSE_REPOSITORY'])) / 'weights'
        target = Path(self.bindings['FOUNDATIONPOSE_MODEL_ROOT'])
        # The model downloader may populate the destination after this stage.
        if path.is_symlink():
            if path.resolve() != target.resolve():
                raise ValueError(f'Existing FoundationPose weights link conflicts and was preserved: {path}')
        elif path.exists():
            raise ValueError(f'Existing FoundationPose weights directory preserved: {path}; inspect it explicitly')
        else:
            if not path.parent.is_dir():
                raise ValueError('Run sources before links: FoundationPose checkout is missing')
            path.symlink_to(target, target_is_directory=True)

    def check(self):
        self.require_owner(self.data)
        failures = []
        for row in self.source_rows():
            self.validate_source(Path(self.expand(row['path_template'])), row)
        for layer in self.layers:
            self.require_owner(self.environment(layer))
            expected = self.lock(layer)['selected_visible_distributions']
            code = ('import importlib.metadata as m,json,platform,sys; '
                    'names=json.loads(sys.argv[1]); '
                    'print(json.dumps({"python":platform.python_version(),"versions":'
                    '{n:m.version(n) for n in names}}))')
            actual = json.loads(self.run([self.environment(layer) / 'bin/python', '-I', '-c', code,
                                          json.dumps(list(expected))], capture=True))
            if actual['python'] != self.python_version or actual['versions'] != expected:
                failures.append({'layer': layer, 'expected': expected, 'actual': actual})
            own = self.own_inventory(layer)
            bundled = self.lock_inputs(layer)['bundled']
            missing = {item['canonical_name']: item['version'] for item in self.lock(layer)['own_distributions']
                       if item['canonical_name'] not in bundled and own.get(item['canonical_name']) != item['version']}
            if missing:
                failures.append({'layer': layer, 'missing_own_distributions': missing})
        if self.pose_backend == 'foundationpose':
            for row in read_json(self.repository / 'environments/native-extensions.lock.json')['files']:
                path = Path(self.expand(row['path']))
                if not path.is_file():
                    failures.append({'missing_native_extension': str(path)})
        else:
            cache = Path(self.bindings['WAPR_CACHE_DIR']) / 'cache/native_build/ogl'
            if not any(cache.glob('*/_gpu_render*.so')):
                failures.append({'missing_wapr_opengl_renderer': str(cache)})
        report = {'passed': not failures, 'failures': failures,
                  'scope': 'Environment metadata and native files only; run doctor with assets, then one-box simulation separately'}
        write_json(self.data / 'setup-inputs/check.json', report)
        print(json.dumps(report, indent=2))
        if failures:
            raise ValueError('Environment check failed; see setup-inputs/check.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path, help='Fresh external directory, or one already owned by this installer')
    parser.add_argument('--cuda-toolkit', required=True, type=Path, help='Complete CUDA 12.8 toolkit directory')
    parser.add_argument('--cuda-arch-list', help='Target GPU capabilities; default detects using nvidia-smi, then Torch')
    parser.add_argument('--jobs', type=int, default=8, help='Native compilation parallelism (default: 8)')
    parser.add_argument('--pose-backend', choices=('foundationpose', 'wapr'), default='foundationpose',
                        help='Pose layer to install; selection is persisted per data root')
    parser.add_argument('stage', nargs='?', choices=('plan', *STAGES, 'all'), default='plan')
    args = parser.parse_args(argv)
    try:
        setup = Setup(Path(__file__).resolve().parents[1], args.data_root, args.cuda_toolkit,
                      cuda_arch=args.cuda_arch_list, jobs=args.jobs, pose_backend=args.pose_backend)
        if args.stage == 'plan':
            print(json.dumps(setup.plan(), indent=2))
            return 0
        for stage in STAGES if args.stage == 'all' else [args.stage]:
            print(f'=== setup stage: {stage} ===', file=sys.stderr, flush=True)
            getattr(setup, 'initialize' if stage == 'init' else stage)()
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f'Setup stopped: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
