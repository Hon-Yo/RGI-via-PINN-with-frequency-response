# AcousticRooms

[Source and citation](https://github.com/facebookresearch/AcousticRooms) · **CC BY 4.0** · simulated, not measured

Imported **80 single-channel, 22.05 kHz RIRs from 10 meeting-room geometries** (`MeetingRoom_idx_0` through `MeetingRoom_idx_9`). Eight entries evenly spaced through each room's sorted WAV paths were selected. The fetcher uses HTTP byte ranges against the publisher's nested ZIP, so it does not download the full 4.1 GB archive. If the host stops serving ranges, extract its `MeetingRoom.zip` locally and pass it to `uv run --locked python imported-data/fetch_acousticrooms.py --local-meeting-zip PATH` before preparing the dataset.

The adapter matches each RIR to source/receiver metadata and a metric OBJ shell. It uses agreeing horizontal slices to derive the footprint, checks that both positions lie inside it, and centers the room footprint for the CNN labels. The original OBJ-frame coordinates remain in `raw/manifest.json` for provenance, not physics training. These RIRs add geometry diversity, but their source and receiver are much farther apart than a laptop speaker and mic. The paper's hybrid simulator is distinct from the project's PyRoomAcoustics model.
