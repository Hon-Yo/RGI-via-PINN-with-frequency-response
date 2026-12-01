# Preliminary room reconstruction results

All runs used the same shallow 1D CNN. The 11 laptop rooms were split by room: train (1, 3, 4, 6, 7, 11, 12), validation (2, 8), and test (5, 9). Inputs were covered-corrected dB spectra on a 300–4,200 Hz grid.

The laptop-only run trained for 80 epochs and selected epoch 48 on validation. The transfer run pretrained for 30 epochs on the [external RIR collection](imported-data/README.md) (167 responses from 19 room groups across all partitions; 117 responses in pretraining), then fine-tuned for 80 epochs on the same laptop split. Validation selected fine-tuning epoch 5. No ResNet was trained.

| Metric | Laptop-only | External pretraining + fine-tuning | Laptop-only + physics |
| --- | ---: | ---: | ---: |
| Validation mean footprint IoU | 0.402 | 0.503 | 0.494 |
| Test mean footprint IoU | 0.509 | 0.422 | 0.390 |
| Test Room 5 footprint IoU | 0.294 | 0.111 | 0.108 |
| Test Room 9 footprint IoU | 0.725 | 0.733 | 0.672 |
| Valid test shells | 2/2 | 2/2 | 2/2 |
| Test mean wall-plane offset error | 0.416 m | 0.566 m | 0.386 m |
| Test mean room-height error | 0.200 m | 0.621 m | 0.307 m |

The physics run started from scratch, used the same seed and 80-epoch budget as the laptop-only baseline, and ramped the physics weight to 0.005 after five supervised warmup epochs. It compared the measured corrected spectrum with the simulated spectrum. Each nominal pose put the receiver 4 cm above the supplied placement point and one effective speaker 12 cm away along room +X at the same height. These are not surveyed speaker/mic positions. The simulator used correlation alignment to approximate the time origin of the measured sweep excerpts. Physics contributed on 68 of 75 attempted examples across training; the validation-selected checkpoint at epoch 14 had received six successful physics updates.

Both alternatives improved validation overlap but neither improved test overlap. The physics run reduced mean test wall-plane offset error while worsening overall test footprint overlap. Two test rooms are not enough to establish a general effect.

## Downloadable results

- [Laptop-only](results/laptop-only/)
- [External pretraining + fine-tuning](results/external-transfer/)
- [Laptop-only + physics](results/physics/)

Each folder includes run settings, room split, epoch history, validation/test metrics, predicted geometry, and SVG plots. The physics spectra overlay measured corrected dB with predicted-shell and reference-shell simulations where available. Raw recordings, raw room scans, and checkpoints remain local.
