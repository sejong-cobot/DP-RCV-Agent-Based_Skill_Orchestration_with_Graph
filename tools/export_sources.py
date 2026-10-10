#!/usr/bin/env python3
"""Export audited sources into portable templates without changing algorithms.

The audit stays outside the release because it records machine-specific origins.
Only named path prefixes are substituted; source hashes bind the original bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


TOKEN = re.compile(r"@@([A-Z][A-Z0-9_]*)@@")
MACHINE_PATH = re.compile(r"/(?:home|DATA)/[A-Za-z0-9_.-]+(?:/|\b)")
SMALL_TEXT_LIMIT = 1_000_000


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or "\\" in value:
        raise ValueError(f"Expected a safe relative path: {value!r}")
    return str(path)


def path_rules(runtime: Path, audit: Path):
    document = read_json(audit / "portable_path_bindings.json", {"bindings": []})
    definitions, rules = {}, {}

    def add(name, origin, *, kind="directory", description="", default=None):
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
            raise ValueError(f"Invalid path token {name!r}")
        if not origin or not Path(origin).is_absolute():
            raise ValueError(f"Token {name} needs an absolute audit origin")
        key = str(origin).rstrip("/")
        if key in rules and rules[key] != name:
            raise ValueError(f"Conflicting tokens for one origin: {name}, {rules[key]}")
        rules[key] = name
        entry = definitions.setdefault(name, {"kind": kind, "description": description})
        if default is not None:
            entry["default"] = default

    for row in document["bindings"]:
        for origin in [row["current_path"], *row.get("aliases", [])]:
            add(row["token"], origin, kind=row.get("kind", "directory"),
                description=row.get("notes", ""), default=row.get("portable_default"))
    add("RUNTIME_ROOT", str(runtime), description="Materialized graph-as-policy runtime root")
    closure = read_json(audit / "dependency_closure.json", {})
    if closure.get("source_root"):
        add("RUNTIME_ROOT", closure["source_root"])
    resolution = read_json(audit / "environment/worker-import-and-registry-resolution.json", {})
    if resolution.get("gap_origin"):
        add("RUNTIME_ROOT", str(Path(resolution["gap_origin"]).parents[1]))
    for row in resolution.get("registries", []):
        if row.get("name") == "open-robot-skills":
            add("OPEN_ROBOT_SKILLS_REPOSITORY", row["path"], kind="git_repository",
                description="Explicit GaP skill registry; preserve the audited checkout")
    base_isaac = read_json(audit / "environment/env_isaaclab/lock.json", {})
    if base_isaac.get("environment"):
        add("BASE_ISAAC_ENV", base_isaac["environment"], kind="python_environment",
            description="Pinned base Isaac Sim environment underlying the simulator overlay")
    definitions["RUNTIME_ASSET_ROOT"] = {
        "kind": "directory",
        "description": "Existing external runtime asset tree; distinct from each assembled runtime",
    }
    return sorted(rules.items(), key=lambda row: (-len(row[0]), row[0])), definitions


def tokenized(text: str, rules) -> str:
    # One pass prevents shorter prefixes from rewriting a previously substituted token.
    if not rules:
        return text
    mapping = dict(rules)
    pattern = re.compile("|".join(re.escape(origin) for origin, _ in rules))
    return pattern.sub(lambda match: "@@" + mapping[match.group()] + "@@", text)


def export_sources(runtime: Path, audit: Path, output: Path) -> dict:
    runtime, audit, output = runtime.resolve(), audit.resolve(), output.resolve()
    groups = read_json(audit / "module_group_manifest.json")
    if not groups or not groups.get("files"):
        raise ValueError("An audited module_group_manifest.json is required")
    rules, definitions = path_rules(runtime, audit)
    files, external, payloads = [], [], {}
    destinations = set()

    def queue_file(origin: Path, source: str, destination: str, group: str):
        source, destination = relative_path(source), relative_path(destination)
        if not source.startswith(("modules/", "third_party/")):
            raise ValueError("Exported source must have a relative modules/ or third_party/ path")
        if source in payloads or destination in destinations:
            raise ValueError(f"Duplicate source or runtime destination: {source}, {destination}")
        original = origin.read_bytes()
        text = original.decode("utf-8")
        if TOKEN.search(text):
            raise ValueError(f"Original source already contains a release token: {origin.name}")
        template = tokenized(text, rules)
        if MACHINE_PATH.search(template):
            raise ValueError(f"Unbound machine path remains in {source}; extend the audit bindings")
        if destination.endswith(".py"):
            compile(template, destination, "exec")
        elif destination.endswith(".json"):
            json.loads(template)
        encoded = template.encode("utf-8")
        tokens = sorted(set(TOKEN.findall(template)))
        files.append({"source": source, "destination": destination, "group": group,
                      "kind": "text", "original_source": tokenized(str(origin), rules),
                      "original_sha256": sha256(original), "template_sha256": sha256(encoded),
                      "bytes": len(encoded), "tokens": tokens})
        destinations.add(destination)
        payloads[source] = encoded

    for row in groups["files"]:
        relative = relative_path(row["file"])
        queue_file(runtime / relative, row["proposed_checked_in_path"],
                   row.get("generated_runtime_path", relative), row["source_group"])

    resources = read_json(audit / "non_python_resource_manifest.json", {"files": []})
    resource_root = Path(read_json(audit / "dependency_closure.json", {}).get("source_root", runtime))
    for row in resources["files"]:
        origin = Path(row["source"])
        try:
            relative = origin.relative_to(resource_root)
        except ValueError:
            relative = None
        if relative is not None:
            origin = runtime / relative
        if (relative is not None and origin.suffix == ".json" and origin.is_file()
                and origin.stat().st_size <= SMALL_TEXT_LIMIT):
            destination = relative_path(relative.as_posix())
            queue_file(origin, "modules/resources/" + destination, destination, "resources")
        elif origin.name not in {"LICENSE", "NOTICE.md"}:
            destination = relative.as_posix() if relative is not None else row.get("generated_destination")
            selector = ("@@RUNTIME_ASSET_ROOT@@/" + relative.as_posix()
                        if relative is not None else tokenized(str(origin), rules))
            if origin.name == 'DOOSAN_LICENSE.txt':
                # Both asset-side notices are exact copies of the pinned vendor
                # LICENSE. Bind that authoritative file, not a legacy DATA child.
                vendor = next((Path(prefix) for prefix, name in rules
                               if name == 'DOOSAN_REPOSITORY'), None)
                if vendor is None or sha256((vendor / 'LICENSE').read_bytes()) != row.get('sha256'):
                    raise ValueError('Doosan asset notice differs from the bound vendor license')
                selector = '@@DOOSAN_REPOSITORY@@/LICENSE'
            if MACHINE_PATH.search(selector):
                raise ValueError("External resource needs an audited named binding")
            external.append({"source": selector, "destination": destination,
                             "placement": "runtime" if relative is not None else "external",
                             "role": row.get("role", "runtime resource"),
                             "required": row.get("required_for_active_profile", True),
                             "sha256": row.get("sha256"), "bytes": row.get("bytes")})

    for name in ("LICENSE", "NOTICE.md"):
        origin = runtime / name
        if origin.is_file():
            queue_file(origin, "third_party/graph-as-policy/" + name, name, "licenses")

    licenses = read_json(audit / "license_inventory.json", {"components": []})
    for row in licenses["components"]:
        value = row.get("license_file")
        if not value or row.get("component") == "graph-as-policy":
            continue
        origin = Path(value)
        if not origin.is_file():
            continue
        component = re.sub(r"[^a-z0-9_.-]+", "-", row["component"].lower())
        for path in [origin, *sorted(origin.parent.glob("*LICENSE_ASSETS*")),
                     *sorted(origin.parent.glob("NOTICE*")),
                     *sorted(origin.parent.glob("LICENSE-3RD-PARTY"))]:
            destination = "third_party/licenses/" + component + "/" + path.name
            queue_file(path, "third_party/" + component + "/" + path.name, destination, "licenses")

    files.sort(key=lambda row: row["destination"])
    used = sorted({token for row in files for token in row["tokens"]})
    manifest = {"schema_version": 1, "format": "named-path-text-templates",
                "files": files, "external_resources": external,
                "required_tokens": used,
                "python_file_count": sum(row["destination"].endswith(".py") for row in files)}
    token_manifest = {"schema_version": 1, "syntax": "@@TOKEN@@",
                      "tokens": {name: {**description, "required_by_source": name in used}
                                 for name, description in sorted(definitions.items())}}
    # Validate everything before touching an existing export; never prune unrelated files.
    old = read_json(output / "manifests/source-map.json", {"files": []})
    for source, value in payloads.items():
        destination = output / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(value)
    for row in old["files"]:
        source = relative_path(row["source"])
        if source not in payloads and source.startswith(("modules/", "third_party/")):
            (output / source).unlink(missing_ok=True)
    (output / "manifests").mkdir(parents=True, exist_ok=True)
    for name, value in [("source-map.json", manifest), ("path-tokens.json", token_manifest)]:
        (output / "manifests" / name).write_text(json.dumps(value, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = export_sources(args.runtime, args.audit, args.output)
    except (OSError, ValueError, SyntaxError) as error:
        parser.exit(1, f"Source export failed: {error}\n")
    print(json.dumps({"python_files": manifest["python_file_count"],
                      "text_files": len(manifest["files"]),
                      "external_resources": len(manifest["external_resources"]),
                      "required_tokens": manifest["required_tokens"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
