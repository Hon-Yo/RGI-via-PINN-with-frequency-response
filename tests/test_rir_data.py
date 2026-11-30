import numpy as np
import pytest
from scipy.io.wavfile import write

from rgi.audio import AudioConfig, process_rir
from rgi.config import Config, write_json
from rgi.data import load_dataset
from rgi.rir_data import import_rir_datasets


def test_published_rir_retains_delayed_echo_on_shared_grid(tmp_path):
    path = tmp_path / "stereo.wav"
    rate = 8000
    samples = np.zeros((rate, 2), dtype=np.float32)
    samples[[10, 30], 1] = [1.0, 0.25]  # normalized peak is not WAV capture clipping
    write(path, rate, samples)
    settings = AudioConfig(sample_rate=rate, f_min=200, f_max=3000, frequency_step_hz=100,
                           pre_arrival_seconds=0.005, rir_seconds=0.1)
    feature = process_rir(path, settings, channel=1)
    expected = np.exp(-2j * np.pi * feature.frequency_hz * 20 / rate)
    np.testing.assert_allclose(abs(feature.transfer), abs(1 + 0.25 * expected), atol=0.004)
    assert feature.impulse_response[settings.pre_arrival_samples + 20] == 0.25
    assert feature.calibration == "none"
    assert feature.alignment_method is None


def test_labelled_import_preserves_source_and_groups_variants(tmp_path):
    audio = AudioConfig(sample_rate=8000, f_min=200, f_max=3000, frequency_step_hz=100)
    x = np.zeros(audio.sample_rate, dtype=np.float32)
    x[40] = 0.5
    write(tmp_path / "rir.wav", audio.sample_rate, x)
    room = {"shell": {"footprint": [[0, 0], [4, 0], [4, 3], [0, 3]], "floor": 0, "ceiling": 2.5},
            "label_basis": "survey", "takes": [{"id": take, "wav": "rir.wav", "channel": 0}
                                                 for take in ("empty", "furnished")]}
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"dataset_id": "external", "kind": "measured", "source_url": "https://example.org",
                          "license": "CC-BY-4.0", "rooms": {"studio": room}})
    output = tmp_path / "prepared"
    assert import_rir_datasets([manifest], output, Config(audio=audio)) == 2
    examples = load_dataset(output / "dataset.json", audio)
    assert {x.room_id for x in examples} == {"external:studio"}
    assert {x.record["measurement_id"] for x in examples} == {"external:studio:empty", "external:studio:furnished"}
    assert all(x.record["dataset_kind"] == "measured" and x.pose is None and not x.record["pose"]["physics_approved"]
               for x in examples)
    with pytest.raises(ValueError, match="duplicate dataset ID"):
        import_rir_datasets([manifest, manifest], output, Config(audio=audio))
