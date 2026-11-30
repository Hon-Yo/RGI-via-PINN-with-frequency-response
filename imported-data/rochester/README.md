# University of Rochester Room Impulse Response Dataset

[Source and citation](https://rochester.figshare.com/articles/dataset/University_of_Rochester_room_impulse_response_dataset/26801089) · **CC BY 4.0** · measured

Imported **42 mono, 48 kHz RIRs from six room groups**: Rooms **1, 2, 3, 4, 5, and 7**. Only rectangular perimeters were included in this first pass. Room 2's windowed and windowless variants share one group, so they cannot leak across splits. Room 6 was skipped because the floor plan shows a partition; Rooms 8–14 were skipped because the published summary dimensions alone don't establish a flat-ceiling rectangular shell. The complete upstream WAV archive is cached locally, but only the selected rooms enter the training index.

Footprints come from the floor plans, and dimensions from the [published room summary](https://ndownloader.figshare.com/files/48711157). Each rectangle is centered with its long side along X. These are room-geometry labels, not registered source/microphone poses. `raw/manifest.json` identifies the original archive member for each included take. A calibrated measurement microphone was used by the dataset authors; no laptop reference is applied here.
