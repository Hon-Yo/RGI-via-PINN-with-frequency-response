# Room geometry inference results

Experiments are organized by model variant under `results/`:

| Model folder | Input | Pretraining | Status |
| --- | --- | --- | --- |
| [`results/pinn-fr/`](results/pinn-fr/) | Acoustic frequency response (FR, 300–4,200 Hz dB) | None | Complete |
| [`results/pinn-fr-rir/`](results/pinn-fr-rir/) | Acoustic FR + time-domain RIR | None | Complete |
| `results/pinn-fr-synth/` | Acoustic FR | Synthetic ISM pretraining | Planned |
| `results/pinn-fr-rir-synth/` | Acoustic FR + time-domain RIR | Synthetic ISM pretraining | Planned |

---

## Model 1: PINN with Acoustic FR (`results/pinn-fr/`)

- **Dataset:** 30 rooms (178 measurements) combining the 11 measured laptop rooms (covered-corrected dB spectra; nominal colocated pose at `z + 0.03 m` with 1 mm vertical ISM separation) and 19 external RIR rooms (Rochester, RAVes, AcousticRooms — with centered 3D source/receiver coordinates enabled for AcousticRooms physics loss).
- **Split:** 22 training rooms, 4 validation rooms (`room02`, `room08`, `rochester:Room002`, `acousticrooms:MeetingRoom_idx_0`), 4 test rooms (`room05`, `room09`, `rochester:Room003`, `acousticrooms:MeetingRoom_idx_1`).
- **Selection metric:** Room-macro `wall_plane_error = Δd (m) + Δθ (rad) + height_error (m) + (1 - presence_F1) + 0.25 * wall_count_error` (lower is better), with `dropout = 0.2`, `weight_decay = 0.03`.
- **3-fold room-level λ cross-validation** (26 dev rooms, excluding all 4 test rooms):
  - `λ = 0`: `1.510` · **`λ = 0.005`: `1.474` (selected)** · `λ = 0.02`: `1.507` · `λ = 0.05`: `1.530`
- **Final model** (`λ = 0.005`, selected epoch 19, 19 physics updates, threshold `0.45`):

| Split / Room | `wall_plane_error` | Wall offset `Δd` (m) | Wall angle `Δθ` (°) | Height error (m) | Wall count err | Valid | Footprint IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation (4 rooms)** | **1.930** | **0.859** | **12.1°** | **0.172** | **1.00** | **100%** | **0.409** |
| `acousticrooms:MeetingRoom_idx_0` | 0.542 | 0.222 | 2.2° | 0.281 | 0.00 | 100% | 0.834 |
| `rochester:Room002` | 1.371 | 0.263 | 3.2° | 0.302 | 0.00 | 100% | 0.336 |
| `room02` | 2.590 | 1.938 | 4.8° | 0.068 | 0.00 | 100% | 0.156 |
| `room08` | 3.217 | 1.013 | 38.1° | 0.038 | 4.00 | 100% | 0.308 |
| **Test (4 rooms)** | **1.792** | **0.685** | **9.5°** | **0.317** | **0.75** | **75%** | **0.306** |
| `acousticrooms:MeetingRoom_idx_1` | 0.622 | 0.301 | 2.0° | 0.192 | 0.00 | 100% | 0.780 |
| `rochester:Room003` | 1.714 | 1.036 | 4.1° | 0.106 | 0.00 | 100% | 0.229 |
| `room05` | 2.353 | 0.779 | 8.0° | 0.336 | 2.00 | 100% | 0.214 |
| `room09` | 2.480 | 0.623 | 23.9° | 0.634 | 1.00 | 0% | 0.000 |

Each validation and test folder in [`results/pinn-fr/`](results/pinn-fr/) contains `metrics.json`, `predictions.json`, representative plots, and per-room labeled geometry/spectrum SVGs (with probability-weighted candidate plane traces in top-down plots).

---

## Model 2: PINN with Acoustic FR + Time-Domain RIR (`results/pinn-fr-rir/`)

- **Architecture:** Dual-branch 1D CNN (`input_mode = "fr+rir"`, `rir_bins = 512`) combining the 391-bin FR branch with a separate 4-block Conv1d branch on the early 125 ms peak-normalized, anti-aliased time-domain RIR (`impulse_response` from sweep deconvolution), fused into the 128-unit hidden layer. Same dataset, split, regularization (`dropout = 0.2`, `weight_decay = 0.03`), and `wall_plane_error` selection as Model 1.
- **3-fold room-level λ cross-validation:**
  - `λ = 0`: `1.446` · **`λ = 0.005`: `1.427` (selected)** · `λ = 0.02`: `1.476` · `λ = 0.05`: `1.438`
- **Final model** (`λ = 0.005`, selected epoch 80, 137 physics updates, threshold `0.60`):

| Split / Room | `wall_plane_error` | Wall offset `Δd` (m) | Wall angle `Δθ` (°) | Height error (m) | Wall count err | Valid | Footprint IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation (4 rooms)** | **1.953** | **0.806** | **10.3°** | **0.221** | **0.83** | **57%** | **0.203** |
| `acousticrooms:MeetingRoom_idx_0` | 1.167 | 0.255 | 1.6° | 0.297 | 0.75 | 62% | 0.417 |
| `rochester:Room002` | 1.512 | 0.269 | 7.1° | 0.145 | 0.58 | 67% | 0.186 |
| `room02` | 2.673 | 1.710 | 3.5° | 0.402 | 0.00 | 100% | 0.208 |
| `room08` | 2.460 | 0.989 | 28.9° | 0.039 | 2.00 | 0% | 0.000 |
| **Test (4 rooms)** | **1.781** | **0.689** | **7.2°** | **0.295** | **0.91** | **68%** | **0.364** |
| `acousticrooms:MeetingRoom_idx_1` | 1.228 | 0.419 | 1.5° | 0.305 | 0.12 | 88% | 0.570 |
| `rochester:Room003` | 2.064 | 1.324 | 4.4° | 0.161 | 0.50 | 83% | 0.224 |
| `room05` | 1.491 | 0.405 | 9.4° | 0.022 | 2.00 | 100% | 0.660 |
| `room09` | 2.342 | 0.609 | 13.6° | 0.691 | 1.00 | 0% | 0.000 |

Adding the RIR branch improved CV `wall_plane_error` (`1.474 → 1.427`), cut test wall angle error (`9.5° → 7.2°`), and raised Room 5 footprint IoU to `0.660` (`0.405 m` offset error, `0.022 m` height error). Artifacts are in [`results/pinn-fr-rir/`](results/pinn-fr-rir/).

---

## Archived IoU-selected preliminary results (`results/archive-iou/`)

Earlier preliminary runs trained on the 11 laptop rooms only (with IoU-based checkpoint selection and 2 test rooms) are archived for comparison:

- [Laptop-only (archive)](results/archive-iou/laptop-only/) — Val IoU `0.402`, Test IoU `0.509`
- [External pretraining + fine-tuning (archive)](results/archive-iou/external-transfer/) — Val IoU `0.503`, Test IoU `0.422`
- [Laptop-only + physics (archive)](results/archive-iou/physics/) — Val IoU `0.494`, Test IoU `0.390`

Raw recordings, raw room scans, third-party RIR files, and `.pt` checkpoints remain local.
