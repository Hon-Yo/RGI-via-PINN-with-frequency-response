# Preliminary room reconstruction results

Both runs used the same shallow 1D CNN with the physics loss disabled. The 11 laptop rooms were split by room: train (1, 3, 4, 6, 7, 11, 12), validation (2, 8), and test (5, 9). Inputs were covered-corrected dB spectra on a 300–4,200 Hz grid.

The laptop-only run trained for 80 epochs and selected epoch 48 on validation. The transfer run pretrained for 30 epochs on the [external RIR collection](imported-data/README.md) (167 responses from 19 room groups across all partitions; 117 responses in pretraining), then fine-tuned for 80 epochs on the same laptop split. Validation selected fine-tuning epoch 5. No ResNet was trained.

| Metric | Laptop-only | External pretraining + fine-tuning |
| --- | ---: | ---: |
| Validation mean footprint IoU | 0.402 | 0.503 |
| Test mean footprint IoU | 0.509 | 0.422 |
| Test Room 5 footprint IoU | 0.294 | 0.111 |
| Test Room 9 footprint IoU | 0.725 | 0.733 |
| Valid test shells | 2/2 | 2/2 |
| Test mean wall-plane offset error | 0.416 m | 0.566 m |
| Test mean room-height error | 0.200 m | 0.621 m |

External pretraining improved validation overlap but did not improve this test split; the drop was concentrated in Room 5, which has an indented corner. Two test rooms are not enough to establish a general effect. Both runs are supervised baselines, not measurements of the benefit of physics loss. Raw recordings, room scans, and checkpoints are not included in this public repository.
