# External impulse response data

These datasets are for **supervised pretraining**. [Rochester](rochester/README.md) and [RAVes](raves/README.md) are real measurements; [AcousticRooms](acousticrooms/README.md) adds simulated room geometries. The import marks their origins separately. Files under `raw/` and `prepared/` are local and ignored by Git. In particular, RAVes has noncommercial and share-alike terms; use the Rochester and AcousticRooms subset instead if those terms don't fit your intended use.

## Reproduce the import

From the repository root:

```sh
uv run --locked --with h5py python -m imported-data.prepare_sources rochester raves acousticrooms
uv run --locked main.py import-rirs imported-data/combined/prepared imported-data/rochester/raw/manifest.json imported-data/raves/raw/manifest.json imported-data/acousticrooms/raw/manifest.json --config imported-data/config.json
```

The first command caches upstream files in each dataset's `raw/` folder, selects the rooms listed in the dataset notes, and writes one source manifest per dataset. The manifests pair each WAV with a metric footprint, height, and source identifiers. The second command reads already-measured or simulated impulse responses directly: it selects the channel, resamples as needed, aligns to the strongest peak (or a supplied arrival marker), extracts a 250 ms window starting 20 ms before that point, and tapers the end. An FFT yields the transfer function; the model uses mean-centered dB over **300–4,200 Hz in 10 Hz steps**. The saved NPZ also retains complex values, the windowed-time segment before tapering, and a valid-bin mask. No sweep deconvolution or laptop-covered subtraction is applied to a published RIR. If the archive uses published peak-normalized WAVs, full-scale peaks are not treated as a recording-chain clipping diagnosis.

The importer builds `combined/prepared/dataset.json`. To prepare a single dataset, give `import-rirs` only that source manifest and a different output directory, e.g. `imported-data/rochester/prepared`. To omit RAVes, leave it out of both commands (no `h5py` needed).

## Train and transfer

```sh
uv run --locked main.py train imported-data/combined/prepared/dataset.json runs/external-pretrain --config imported-data/config.json
uv run --locked main.py train runs/measured-captures/dataset.json runs/external-finetune --config imported-data/config.json --split-file runs/capture-preparation/split.json --init runs/external-pretrain/best.pt
```

Room IDs are namespaced by dataset so all positions and configurations of a room stay together in a split. Rochester Room 2's two variants are deliberately grouped. Imported labels use centered room coordinates, not the arbitrary origin or heading of a laptop scan. Published and laptop recordings use the same feature grid but have different source/microphone setups. Pretraining transfers weights; fine-tuning refits standardization on laptop training rooms and keeps their existing validation/test partition. Use a new run directory. Imported RIRs are supervised-only because this import does not register and approve their exact poses and timing for the physics simulator.
