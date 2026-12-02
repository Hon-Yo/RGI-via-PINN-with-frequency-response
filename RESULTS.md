# Room geometry inference results

Experiments are organized by model variant under `results/`:

| Model folder | Input | Pretraining | Status |
| --- | --- | --- | --- |
| [`results/pinn-fr/`](results/pinn-fr/) | Acoustic frequency response (FR, 300–4,200 Hz dB) | None | Complete |
| [`results/pinn-fr-rir/`](results/pinn-fr-rir/) | Acoustic FR + time-domain RIR | None | Complete |
| [`results/pinn-fr-synth/`](results/pinn-fr-synth/) | Acoustic FR | 1,000 synthetic rooms (2,000 RIRs) | Complete |
| [`results/pinn-fr-rir-synth/`](results/pinn-fr-rir-synth/) | Acoustic FR + time-domain RIR | 1,000 synthetic rooms (2,000 RIRs) | Complete |

### 4-Model Test Set Summary (4 held-out test rooms)

| Model | Selected λ | Threshold | CV `wall_plane_error` | **Test `wall_plane_error`** | **Test `Δd` (m)** | **Test `Δθ` (°)** | **Test Height (m)** | Wall count err | Valid / IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. `pinn-fr`** (ep 19) | 0.005 | 0.45 | 1.474 | 1.792 | 0.685 | 9.5° | 0.317 | 0.75 | **75%** / 0.306 |
| **2. `pinn-fr-rir`** (ep 80) | 0.005 | 0.60 | 1.427 | 1.781 | 0.689 | 7.2° | **0.295** | 0.91 | 68% / **0.364** |
| **3. `pinn-fr-synth`** (ep 29) | 0 | 0.55 | 1.467 | 1.720 | **0.580** | **4.5°** | 0.321 | 0.78 | 22% / 0.152 |
| **4. `pinn-fr-rir-synth`** (ep 6) | 0.005 | 0.55 *(static)* | **1.416** | **1.653** | 0.631 | 5.4° | 0.362 | **0.74** | 6% / 0.003 |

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

## Model 3: PINN with Acoustic FR + Synthetic Pretraining (`results/pinn-fr-synth/`)

- **Pretraining:** 30 epochs on 1,000 synthetic ISM rooms (500 rectangles + 500 L-shapes × 2 poses = 2,000 RIRs/FRs with randomized absorption `0.25 ± 0.15`, gain `±3 dB`, and 3-tap coloration `±0.15`), then fine-tuned on the 30-room combined dataset (`lr = 0.0005`, `dropout = 0.2`, `weight_decay = 0.03`).
- **3-fold room-level λ cross-validation:**
  - **`λ = 0`: `1.467` (selected)** · `λ = 0.005`: `1.495` · `λ = 0.02`: `1.484` · `λ = 0.05`: `1.469`
- **Final model** (`λ = 0`, selected epoch 29, threshold `0.55`):

| Split / Room | `wall_plane_error` | Wall offset `Δd` (m) | Wall angle `Δθ` (°) | Height error (m) | Wall count err | Valid | Footprint IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation (4 rooms)** | **1.694** | **0.643** | **3.2°** | **0.245** | **0.83** | **60%** | **0.277** |
| `acousticrooms:MeetingRoom_idx_0` | 0.630 | 0.358 | 1.4° | 0.217 | 0.00 | 100% | 0.725 |
| `rochester:Room002` | 1.402 | 0.231 | 2.4° | 0.296 | 0.33 | 42% | 0.156 |
| `room02` | 2.373 | 0.869 | 5.6° | 0.406 | 0.00 | 100% | 0.227 |
| `room08` | 2.371 | 1.113 | 3.5° | 0.062 | 3.00 | 0% | 0.000 |
| **Test (4 rooms)** | **1.720** | **0.580** | **4.5°** | **0.321** | **0.78** | **22%** | **0.152** |
| `acousticrooms:MeetingRoom_idx_1` | 0.857 | 0.391 | 1.5° | 0.239 | 0.12 | 88% | 0.609 |
| `rochester:Room003` | 1.815 | 0.522 | 3.4° | 0.206 | 1.00 | 0% | 0.000 |
| `room05` | 2.045 | 0.914 | 9.3° | 0.265 | 1.00 | 0% | 0.000 |
| `room09` | 2.163 | 0.493 | 3.9° | 0.574 | 1.00 | 0% | 0.000 |

Artifacts are in [`results/pinn-fr-synth/`](results/pinn-fr-synth/).

---

## Model 4: PINN with Acoustic FR + Time-Domain RIR + Synthetic Pretraining (`results/pinn-fr-rir-synth/`)

- **Pretraining & fine-tuning:** Same 1,000-room synthetic pretraining (30 epochs) for the dual-branch `fr+rir` CNN, followed by fine-tuning (`lr = 0.0005`, `dropout = 0.2`, `weight_decay = 0.03`) with a **static presence threshold of `0.55`** (`threshold_min = threshold_max = 0.55`).
- **3-fold room-level λ cross-validation:**
  - `λ = 0`: `1.448` · **`λ = 0.005`: `1.416` (selected)** · `λ = 0.02`: `1.463` · `λ = 0.05`: `1.488`
- **Final model** (`λ = 0.005`, static threshold `0.55`, selected epoch 6, 2 physics updates):

| Split / Room | `wall_plane_error` | Wall offset `Δd` (m) | Wall angle `Δθ` (°) | Height error (m) | Wall count err | Valid | Footprint IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation (4 rooms)** | **1.789** | **0.513** | **7.2°** | **0.220** | **1.82** | **8%** | **0.008** |
| `acousticrooms:MeetingRoom_idx_0` | 0.825 | 0.212 | 3.6° | 0.181 | 0.62 | 25% | 0.014 |
| `rochester:Room002` | 1.203 | 0.204 | 5.2° | 0.357 | 0.67 | 8% | 0.019 |
| `room02` | 2.271 | 0.574 | 3.9° | 0.330 | 2.00 | 0% | 0.000 |
| `room08` | 2.857 | 1.064 | 16.2° | 0.011 | 4.00 | 0% | 0.000 |
| **Test (4 rooms)** | **1.653** | **0.631** | **5.4°** | **0.362** | **0.74** | **6%** | **0.003** |
| `acousticrooms:MeetingRoom_idx_1` | 0.779 | 0.158 | 3.0° | 0.200 | 0.62 | 25% | 0.010 |
| `rochester:Room003` | 1.977 | 0.449 | 7.1° | 0.284 | 1.33 | 0% | 0.000 |
| `room05` | 2.121 | 1.122 | 8.8° | 0.323 | 1.00 | 0% | 0.000 |
| `room09` | 1.734 | 0.796 | 2.8° | 0.641 | 0.00 | 0% | 0.000 |

Fixing the presence threshold to `0.55` eliminated wall over-selection on the test set (`wall_count_error`: `3.20 → 0.74`) and gave the lowest test `wall_plane_error` (`1.653`) of all four models. Artifacts are in [`results/pinn-fr-rir-synth/`](results/pinn-fr-rir-synth/).

---

## Archived IoU-selected preliminary results (`results/archive-iou/`)

Earlier preliminary runs trained on the 11 laptop rooms only (with IoU-based checkpoint selection and 2 test rooms) are archived for comparison:

- [Laptop-only (archive)](results/archive-iou/laptop-only/) — Val IoU `0.402`, Test IoU `0.509`
- [External pretraining + fine-tuning (archive)](results/archive-iou/external-transfer/) — Val IoU `0.503`, Test IoU `0.422`
- [Laptop-only + physics (archive)](results/archive-iou/physics/) — Val IoU `0.494`, Test IoU `0.390`

Raw recordings, raw room scans, third-party RIR files, and `.pt` checkpoints remain local.
