"""Import labelled room impulse responses without sweep or laptop calibration."""

from pathlib import Path
import re

from .audio import process_rir
from .config import Config, read_json
from .data import _save_example, _write_dataset
from .geometry import Shell


def _identifier(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise ValueError(f"{field} must be a nonempty identifier (letters, numbers, underscores, hyphens)")
    return value


def import_rir_datasets(manifests, output, config: Config):
    """Build one training index with distinct namespaced room and measurement IDs."""
    output = Path(output)
    sources, records, seen = {}, [], set()
    for manifest in map(Path, manifests):
        metadata = read_json(manifest)
        dataset = _identifier(metadata["dataset_id"], "dataset_id")
        if dataset in sources or metadata["kind"] not in ("measured", "synthetic"):
            raise ValueError(f"{manifest}: duplicate dataset ID or invalid dataset kind")
        source = {key: metadata[key] for key in ("kind", "source_url", "license")}
        sources[dataset] = {**source, "manifest": str(manifest.resolve())}
        if not metadata["rooms"]:
            raise ValueError(f"{manifest}: no labelled rooms")
        for room, annotated in metadata["rooms"].items():
            room_id = f'{dataset}:{_identifier(room, "room ID")}'
            shell = Shell.from_dict(annotated["shell"])
            if len(shell.footprint) > config.model.max_walls or not annotated["takes"]:
                raise ValueError(f"{room_id}: too many walls or no RIRs")
            for take in annotated["takes"]:
                take_id = _identifier(take["id"], "take ID")
                measurement_id = f"{room_id}:{take_id}"
                if measurement_id in seen:
                    raise ValueError(f"duplicate RIR measurement: {measurement_id}")
                seen.add(measurement_id)
                path = manifest.parent / take["wav"]
                try:
                    feature = process_rir(path, config.audio, channel=take["channel"],
                                          arrival_seconds=take.get("arrival_seconds"))
                except (OSError, ValueError) as exc:
                    raise ValueError(f"{measurement_id}: {exc}") from exc
                records.append({"room_id": room_id, "measurement_id": measurement_id,
                                "session_id": dataset, "device_config_id": dataset, "take_id": take_id,
                                "origin": "imported-rir", "dataset_id": dataset, "dataset_kind": source["kind"],
                                "calibration": {"mode": "none", "method": "published RIR; no laptop correction"},
                                "pose": {"physics_approved": False}, "shell": shell.to_dict(),
                                "rir_provenance": {**take, "source_manifest": str(manifest.resolve())},
                                "label_basis": annotated["label_basis"],
                                "feature": _save_example(output, len(records), feature)})
    if not records:
        raise ValueError("no published impulse responses imported")
    _write_dataset(output, config, records, sources=sources)
    return len(records)
