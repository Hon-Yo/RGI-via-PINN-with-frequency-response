"""Extract selected upstream assets and generate local `import-rirs` manifests."""

import argparse
from io import BytesIO
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io.wavfile import write
from shapely.geometry import Point, Polygon

from rgi.config import write_json
from rgi.geometry import Shell
from rgi.scan import _mesh, extract_shell

ROOT = Path(__file__).resolve().parent


def fetch_asset(path, url):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with urlopen(url, timeout=90) as source, temporary.open("wb") as target:
        copyfileobj(source, target)
    temporary.replace(path)


def manifest(dataset_id, kind, url, license_id, rooms):
    write_json(ROOT / dataset_id / "raw/manifest.json", {"dataset_id": dataset_id, "kind": kind,
               "source_url": url, "license": license_id, "rooms": rooms})
    print(f"{dataset_id}: {len(rooms)} rooms, {sum(len(r['takes']) for r in rooms.values())} responses", flush=True)


def rectangle(length, width, height):
    return centered_shell([(0, 0), (length, 0), (length, width), (0, width)], height)


def centered_shell(footprint, height):
    xy = np.asarray(footprint)
    center = np.asarray(Polygon(xy).centroid.coords[0])
    return Shell(xy - center, 0, height)


def rochester():
    root = ROOT / "rochester/raw"
    fetch_asset(root / "RoomImpulseResponseDataset.zip", "https://ndownloader.figshare.com/files/48711175")
    fetch_asset(root / "RoomSummary.pdf", "https://ndownloader.figshare.com/files/48711157")
    # L, W, H from RoomSummary.pdf. Room 6's floor plan shows an internal
    # partition, and the documented dimensions alone cannot label rooms 8–14.
    sizes = {1: (3, 2.4, 2.4), 2: (3.4, 2.7, 2.4), 3: (12.8, 8.8, 2.7),
             4: (5.5, 3, 2.7), 5: (15.2, 8.4, 2.7), 7: (13.4, 7.9, 2.7)}
    rooms = {}
    with ZipFile(root / "RoomImpulseResponseDataset.zip") as archive:
        files = sorted(archive.namelist())
        for num, size in sizes.items():
            room = f"Room{num:03d}"
            takes = []
            for name in files:
                src = PurePosixPath(name)
                if not name.startswith(f"{room}/") or src.suffix.lower() != ".wav":
                    continue
                target = Path("wav") / room / src.name
                (root / target).parent.mkdir(parents=True, exist_ok=True)
                (root / target).write_bytes(archive.read(name))
                takes.append({"id": src.stem, "wav": target.as_posix(), "channel": 0, "archive_member": name})
            if not takes:
                raise ValueError(f"no Rochester WAVs for {room}")
            rooms[room] = {"shell": rectangle(*size).to_dict(), "takes": takes,
                           "label_basis": "Rectangular perimeter from published floor plan; metric dimensions from RoomSummary.pdf; long side along X, origin at footprint center."}
    manifest("rochester", "measured", "https://doi.org/10.60593/ur.d.26801089.v3", "CC-BY-4.0", rooms)


def raves():
    import h5py

    root = ROOT / "raves/raw"
    base = "https://zenodo.org/records/19809790/files"
    fetch_asset(root / "Floor_plans.zip", f"{base}/Floor_plans.zip?download=1")
    shells = {
        "H2505": (rectangle(9.95, 4.71, 3.15), "Published nominal rectangle; treat small window recesses as trim."),
        "ML2-102": (rectangle(6.06, 5.25, 2.65), "Published rectangle and dimensions."),
        "H1539b": (centered_shell([(0, 0.35), (4.81, 0), (4.81, 5.71), (0, 5.71)], 2.85),
                    "Trapezoid from dimensioned floor plan; 0.35 m rise at one end of slanted wall estimated from drawing."),
    }
    rooms = {}
    for room, (shell, basis) in shells.items():
        takes = []
        fetch_asset(root / f"SRIRs_{room}.zip", f"{base}/SRIRs_{room}.zip?download=1")
        with ZipFile(root / f"SRIRs_{room}.zip") as archive:
            for name in sorted(archive.namelist()):
                src = PurePosixPath(name)
                if src.suffix.lower() != ".sofa":
                    continue
                with h5py.File(BytesIO(archive.read(name))) as sofa:
                    ir = sofa["Data.IR"]
                    if ir.ndim != 3 or ir.shape[:2] != (5, 7):
                        raise ValueError(f"unexpected RAVes channel layout: {name}")
                    rate = int(sofa["Data.SamplingRate"][0])
                    for i, samples in enumerate(ir[:, 6, :]):
                        take = f"{src.stem}_s{i + 1}"
                        target = Path("wav") / room / f"{take}.wav"
                        (root / target).parent.mkdir(parents=True, exist_ok=True)
                        write(root / target, rate, samples.astype(np.float32))
                        takes.append({"id": take, "wav": target.as_posix(), "channel": 0,
                                      "archive_member": name, "sofa_source_index": i, "sofa_receiver_index": 6})
        rooms[room] = {"shell": shell.to_dict(), "takes": takes, "label_basis": basis}
    manifest("raves", "measured", "https://zenodo.org/records/19809790", "CC-BY-NC-SA-4.0", rooms)


def acousticrooms():
    import json
    from .fetch_acousticrooms import MEDIA, REPO, ROOMS, fetch

    root = ROOT / "acousticrooms/raw"
    if any(len(list((root / "wav" / f"MeetingRoom_idx_{i}").glob("*.wav"))) != 8 for i in ROOMS):
        fetch(None)
    fetch_asset(root / "metadata.zip", f"{MEDIA}/metadata.zip")
    rooms = {}
    with ZipFile(root / "metadata.zip") as metadata:
        for i in ROOMS:
            room = f"MeetingRoom_idx_{i}"
            room_dir = root / "wav" / room
            mesh = root / f"{room}.obj"
            fetch_asset(mesh, f"https://raw.githubusercontent.com/{REPO}/room_mesh_obj_format/MeetingRoom/{mesh.name}")
            vertices, _ = _mesh(mesh)
            takes, positions = [], []
            for path in sorted(room_dir.glob("*.wav")):
                take = path.stem.removesuffix("_hybrid_IR")
                key = f"metadata/MeetingRoom/{room}/{take}.json"
                entry = json.loads(metadata.read(key))
                src, rec = entry["src_loc"], entry["rec_loc"]
                positions.append((src, rec))
                takes.append({"id": take, "wav": path.relative_to(root).as_posix(), "channel": 0,
                              "metadata_member": key, "original_source_m": src, "original_receiver_m": rec})
            ceiling = float(vertices[:, 2].max())
            shell, _, _ = extract_shell(mesh, meters_per_unit=1, up_axis="z", inside=positions[0][1][:2],
                                        floor=0, ceiling=ceiling, slice_fractions=(.75, .8, .85, .9, .95),
                                        simplify_m=.015, agreement_m=.04, max_gap_m=0, max_walls=12)
            polygon = Polygon(shell.footprint)
            takes = [take for take, pair in zip(takes, positions, strict=True) if all(
                0 < pos[2] < ceiling and polygon.contains(Point(pos[:2])) for pos in pair)]
            if not takes:
                raise ValueError(f"no in-shell source/receiver pairs: {room}")
            rooms[room] = {"shell": centered_shell(shell.footprint, ceiling).to_dict(), "takes": takes,
                           "label_basis": "Consensus of five horizontal OBJ slices; translated to footprint centroid. Source and receiver provenance uses original OBJ coordinates."}
    manifest("acousticrooms", "synthetic", "https://github.com/facebookresearch/AcousticRooms", "CC-BY-4.0", rooms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    adapters = {"rochester": rochester, "raves": raves, "acousticrooms": acousticrooms}
    parser.add_argument("sources", choices=adapters, nargs="+")
    for choice in parser.parse_args().sources:
        adapters[choice]()
