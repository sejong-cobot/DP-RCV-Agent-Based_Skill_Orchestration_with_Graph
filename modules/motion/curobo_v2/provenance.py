"""Bind loaded wheel bytes to the pinned, unmodified official checkout."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind_installed_files(repository_package, installed_package, relative_names):
    repository_package=Path(repository_package).resolve()
    installed_package=Path(installed_package).resolve()
    result={}
    for name in relative_names:
        source=repository_package/name
        installed=installed_package/name
        if (not source.resolve().is_relative_to(repository_package)
                or not installed.resolve().is_relative_to(installed_package)):
            raise ValueError('Native source path escapes approved package')
        expected=sha(source)
        if sha(installed)!=expected:raise ValueError('Installed native source differs: '+name)
        result[name]={'installed_file':str(installed),'repository_file':str(source),'sha256':expected}
    return result


def native_provenance(repository, module, expected_commit):
    repository=Path(repository).resolve()
    def git(*args):
        return subprocess.check_output(['git','-C',str(repository),*args],text=True).strip()
    if git('rev-parse','HEAD')!=expected_commit:raise ValueError('Unapproved native commit')
    dirty=git('status','--porcelain','--untracked-files=no')
    if dirty:raise ValueError('Native checkout tracked sources modified')
    installed=Path(module.__file__).resolve().parent
    names=[str(Path(name).relative_to('curobo')) for name in git('ls-files','curobo').splitlines()]
    binding=bind_installed_files(repository/'curobo',installed,names)
    source_suffixes={'.py','.cu','.cuh','.cpp','.h','.yaml','.yml','.json'}
    extras=[str(p.relative_to(installed)) for p in installed.rglob('*')
            if p.is_file() and p.suffix in source_suffixes and str(p.relative_to(installed)) not in binding]
    if extras:raise ValueError('Unexpected source files in installed native package: '+str(extras))
    distribution=importlib.metadata.distribution('nvidia-curobo')
    direct=json.loads(distribution.read_text('direct_url.json'))
    if direct.get('url')!=repository.as_uri():raise ValueError('Native wheel origin differs')
    return {'module_file':str(Path(module.__file__).resolve()),'distribution_version':distribution.version,
            'direct_url':direct,'upstream_commit':expected_commit,'tracked_checkout_clean':True,
            'installed_source_files_exactly_match_count':len(binding),'source_files':binding,
            'scope':'All tracked curobo package files match the pinned clean checkout; dependency versions are separate environment provenance.'}
