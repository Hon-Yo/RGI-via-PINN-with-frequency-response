"""Fetch selected WAVs from the publisher's nested ZIP without downloading 4 GB."""

from io import RawIOBase
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZIP_STORED

ROOT = Path(__file__).resolve().parent / "acousticrooms" / "raw"
REPO = "facebookresearch/AcousticRooms/clean-main"
MEDIA = f"https://media.githubusercontent.com/media/{REPO}"
ARCHIVE = f"{MEDIA}/single_channel_ir.zip"
ARCHIVE_SIZE = 4111842040  # Git LFS pointer on clean-main
ROOMS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)


class RemoteZipBytes(RawIOBase):
    def __init__(self, url, length, offset=0):
        self.url, self.length, self.offset = url, length, offset
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.length)[whence]
        return self.position

    def read(self, size=-1):
        count = min(size if size >= 0 else self.length, self.length - self.position)
        if count <= 0:
            return b""
        start = self.offset + self.position
        end = start + count - 1
        with urlopen(Request(self.url, headers={"Range": f"bytes={start}-{end}"}), timeout=30) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                raise OSError(f"server did not return requested byte range {start}-{end}")
            data = response.read(count)
        if len(data) != count:
            raise OSError(f"incomplete byte range {start}-{end}")
        self.position += count
        return data


def meeting_archive(local=None):
    """Open MeetingRoom.zip from the full release or from its remote stored byte range."""
    if local:
        return ZipFile(local)
    outer = RemoteZipBytes(ARCHIVE, ARCHIVE_SIZE)
    with ZipFile(outer) as archive:
        member = next(m for m in archive.infolist() if m.filename.endswith("/MeetingRoom.zip"))
    if member.compress_type != ZIP_STORED:
        raise ValueError("outer ZIP compresses MeetingRoom.zip; extract that member locally and pass --local-meeting-zip")
    outer.seek(member.header_offset)
    header = outer.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("expected a ZIP local file header")
    variable = int.from_bytes(header[26:28], "little") + int.from_bytes(header[28:30], "little")
    return ZipFile(RemoteZipBytes(ARCHIVE, member.file_size, member.header_offset + 30 + variable))


def fetch(local):
    ROOT.mkdir(parents=True, exist_ok=True)
    with meeting_archive(local) as archive:
        by_room = {i: [] for i in ROOMS}
        for member in archive.namelist():
            if member.lower().endswith(".wav"):
                for i in ROOMS:
                    if f"MeetingRoom_idx_{i}/" in member:
                        by_room[i].append(member)
                        break
        for i, paths in by_room.items():
            paths.sort()
            if len(paths) < 8:
                raise ValueError(f"expected at least eight WAVs for MeetingRoom_idx_{i}")
            paths = [paths[j * len(paths) // 8] for j in range(8)]
            folder = ROOT / "wav" / f"MeetingRoom_idx_{i}"
            folder.mkdir(parents=True, exist_ok=True)
            for member in paths:
                target = folder / Path(member).name
                if not target.exists():
                    target.write_bytes(archive.read(member))
            print(f"MeetingRoom_idx_{i}: {len(paths)} RIRs", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-meeting-zip", type=Path)
    fetch(parser.parse_args().local_meeting_zip)
