"""Build and display the same workflow consumed by the simulator worker."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .project import write_json

RUNTIME_GRAPH = Path('examples/isaac_warehouse/graph_unchecked/workflow.json')
SOURCE_GRAPH = Path('modules/resources') / RUNTIME_GRAPH


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def validate_graph(repository, path):
    # The exported parser/validator is CPU-only; its type vocabulary uses NumPy.
    engine = Path(repository) / 'modules/engine'
    sys.path.insert(0, str(engine))
    try:
        from gap.runtime.workflow import load_workflow
        from gap.runtime.validate import validate_workflow
        from gap_core.errors import WorkflowValidationError
        try:
            issues = validate_workflow(load_workflow(path))
        except WorkflowValidationError as error:
            raise ValueError(str(error)) from error
        errors = [str(issue) for issue in issues if issue.severity == 'error']
        if errors:
            raise ValueError('Invalid workflow: ' + '; '.join(errors))
        return [str(issue) for issue in issues]
    except ModuleNotFoundError as error:
        raise ValueError('Graph tools dependency missing. Install requirements-tools.txt: '
                         + str(error)) from error
    finally:
        sys.path.remove(str(engine))


def build_graph(repository, output):
    source = Path(repository) / SOURCE_GRAPH
    warnings = validate_graph(repository, source)
    data = source.read_bytes()
    graph = json.loads(data)
    output = Path(output).absolute()
    if output.resolve() == source.parent.resolve():
        raise ValueError('Build into a separate directory, not the graph source folder')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'workflow.json').write_bytes(data)
    receipt = {'schema_version': 1, 'source': str(SOURCE_GRAPH), 'sha256': sha256(data),
               'graph_version': graph['version'], 'top_level_nodes': len(graph['nodes']),
               'subgraphs': len(graph.get('subgraphs', {})), 'validation_errors': [],
               'validation_warnings': warnings,
               'validation_scope': 'Native GaP syntax and structure, not runtime task success'}
    write_json(output / 'build.json', receipt)
    return {'graph': str(output / 'workflow.json'), **receipt}


def read_build(repository, directory):
    directory = Path(directory).absolute()
    path = directory / 'workflow.json'
    if not path.is_file() or not (directory / 'build.json').is_file():
        raise ValueError('Graph has not been built. Run python3 palletizing.py build-graph first')
    data = path.read_bytes()
    receipt = json.loads((directory / 'build.json').read_text())
    digest = sha256(data)
    if digest != receipt.get('sha256') or digest != sha256((Path(repository) / SOURCE_GRAPH).read_bytes()):
        raise ValueError('Built graph differs from its source or receipt. Run build-graph again')
    validate_graph(repository, path)
    return {'path': str(path), 'sha256': digest, 'bytes': data, 'graph': json.loads(data)}


def install_built_graph(runtime, artifact, build_receipt):
    """Install before snapshot hashes are frozen; no runtime graph substitution."""
    runtime = Path(runtime)
    (runtime / RUNTIME_GRAPH).write_bytes(artifact['bytes'])
    build_receipt['generated_sha256'][str(RUNTIME_GRAPH)] = artifact['sha256']
    build_receipt['graph_artifact'] = {'path': artifact['path'], 'sha256': artifact['sha256']}
    write_json(runtime / 'release_build.json', build_receipt)


def graph_dot(scope, title):
    quote = lambda value: json.dumps(str(value), ensure_ascii=False)
    lines = ['digraph workflow {', 'rankdir=LR;',
             'graph [bgcolor="transparent", pad="0.25", nodesep="0.4", ranksep="0.65"];',
             'node [shape=box, style="rounded,filled", fillcolor="#eef4ff", color="#7595bd", '
             'fontname="DejaVu Sans", fontsize=12, margin="0.18,0.12"];',
             'edge [color="#64748b", fontname="DejaVu Sans", fontsize=10];',
             f'label={quote(title)}; labelloc=t; fontname="DejaVu Sans"; fontsize=16;']
    edges = [(a, b, '') for a, b in scope.get('edges', [])]
    for source, route in scope.get('conditional_edges', {}).items():
        edges.extend((source, target, str(label)) for label, target in route['mapping'].items())
    nodes = scope.get('nodes', {})
    for endpoint in ('START', 'END'):
        if any(endpoint in (a, b) for a, b, _ in edges):
            lines.append(f'{quote(endpoint)} [shape=oval, fillcolor="#f1f5f9"];')
    for name, node in nodes.items():
        detail = node.get('tool') or node.get('ref') or node.get('status') or node['type']
        label = name + '\n' + detail
        color = '#dcfce7' if node['type'] == 'end' else '#eef4ff'
        lines.append(f'{quote(name)} [label={quote(label)}, fillcolor="{color}"];')
    for source, target, label in edges:
        lines.append(f'{quote(source)} -> {quote(target)} [label={quote(label)}];')
    lines.append('}')
    return '\n'.join(lines) + '\n'


def render_svg(dot, executable):
    process = subprocess.run([executable, '-Tsvg'], input=dot, text=True,
                             capture_output=True, timeout=30)
    if process.returncode:
        raise ValueError('Graphviz rendering failed: ' + process.stderr.strip())
    return process.stdout[process.stdout.index('<svg'):]


def visualize_graph(repository, directory):
    artifact = read_build(repository, directory)
    executable = shutil.which('dot')
    if not executable:
        raise ValueError('Graphviz is missing. Install graphviz, then run visualize-graph again')
    directory = Path(directory).absolute()
    graph = artifact['graph']
    name = graph.get('meta', {}).get('name', 'Workflow')
    dot = graph_dot(graph, name)
    svg = render_svg(dot, executable)
    panels = []
    for ref, subgraph in graph.get('subgraphs', {}).items():
        diagram = render_svg(graph_dot(subgraph, ref), executable)
        exits = ', '.join(subgraph.get('exit', {}).get('success_values', []))
        panels.append('<section><h2>' + html.escape(ref) + '</h2><p>Skill: <code>'
                      + html.escape(subgraph.get('skill', '')) + '</code> · exits: '
                      + html.escape(exits) + '</p><div class="diagram">' + diagram + '</div></section>')
    document = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>H2017 policy graph</title>
<style>body{font:16px/1.6 system-ui,sans-serif;margin:0;background:#f5f7fa;color:#172437}
main{max-width:1500px;margin:auto;padding:32px}h1{margin-bottom:8px}h2{font-size:19px}
section{background:white;border:1px solid #dce3ed;border-radius:12px;padding:20px;margin:20px 0}
.diagram{overflow:auto}.diagram svg{max-width:100%;height:auto}code{font-size:13px}
p{color:#536174}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}
.grid section{margin:0}@media(max-width:500px){.grid{display:block}.grid section{margin:20px 0}}</style>
<main><h1>H2017 palletizing policy</h1><p>Built GaP workflow and its atomic skill subgraphs.
Runtime verification is disabled. The done state means command completion.</p>'''
    document += '<p>Workflow SHA-256: <code>' + artifact['sha256'] + '</code></p>'
    document += '<section><div class="diagram">' + svg + '</div></section><div class="grid">'
    document += ''.join(panels) + '</div></main></html>\n'
    (directory / 'graph.dot').write_text(dot)
    (directory / 'graph.svg').write_text(svg)
    (directory / 'index.html').write_text(document)
    return {'html': str(directory / 'index.html'), 'svg': str(directory / 'graph.svg'),
            'dot': str(directory / 'graph.dot'), 'workflow_sha256': artifact['sha256']}
