import numpy as np
import torch

from kannada_ocr.engine import RIGHT_PAD, Recogniser
from kannada_ocr.export import export_onnx, max_difference
from kannada_ocr.imaging import normalise_line, output_steps
from kannada_ocr.model import CRNN
from kannada_ocr.synth import Sample, collate, evaluation_scans, fits_ctc
from kannada_ocr.train import ctc_loss, learning_rate, load_model, predict, save_checkpoint, set_training_mode


def _samples() -> list[Sample]:
    texts = ["ಕನ್ನಡ", "ರಾಷ್ಟ್ರೀಯ", "ಕ್ಷೇತ್ರ ೧೨", "ಜ್ಞಾನ", "ಶ್ರೀ ಕೃಷ್ಣ", "Bengaluru"]
    return [Sample(normalise_line(g), t) for t, g in evaluation_scans(texts, "train", "kn", seed=0)]


def test_output_steps_match_the_network():
    model = CRNN(hidden=8).eval()
    for width in (16, 33, 100, 255):
        assert model(torch.zeros(1, 1, 48, width)).shape[1] == output_steps(width)


def test_tiny_overfit_reads_conjuncts_exactly():
    """Model, loss, labels and decoder agree well enough to memorise six images from scratch."""
    torch.manual_seed(0)
    torch.set_num_threads(2)
    samples = _samples()
    assert len(samples) == 6 and all(map(fits_ctc, samples))
    model = CRNN(hidden=64)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    model.rnn.dropout = 0.0
    optimiser = torch.optim.AdamW(model.parameters(), lr=5e-3)
    images, steps, labels, lengths = collate(samples)
    for _ in range(600):
        loss = ctc_loss(model(images), steps, labels, lengths)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimiser.step()
        if loss.item() < 0.03:
            break
    assert predict(model, samples, torch.device("cpu")) == [s.text for s in samples]


def test_fits_ctc_counts_the_blank_between_doubled_characters():
    assert fits_ctc(Sample(np.zeros((48, 16), np.float32), "abab"))  # 4 steps, 4 labels
    assert not fits_ctc(Sample(np.zeros((48, 16), np.float32), "aabb"))  # needs 6
    assert not fits_ctc(Sample(np.zeros((48, 16), np.float32), ""))


def test_onnx_matches_pytorch_and_checkpoint_round_trips(tmp_path):
    torch.manual_seed(1)
    model = CRNN(hidden=32)
    optimiser = torch.optim.AdamW(model.parameters())
    save_checkpoint(tmp_path / "m.pt", model, optimiser, 7, {"hidden": 32}, 1.0)
    loaded = load_model(tmp_path / "m.pt")
    export_onnx(loaded, tmp_path / "m.onnx")
    assert max_difference(model, tmp_path / "m.onnx") < 1e-4

    image = _samples()[0].image
    ours = Recogniser(tmp_path / "m.onnx", "greedy").log_probs(image)
    with torch.no_grad():
        padded = torch.nn.functional.pad(torch.from_numpy(image)[None, None], (0, RIGHT_PAD))
        theirs = loaded(padded)[0, : output_steps(image.shape[1])].numpy()
    np.testing.assert_allclose(ours, theirs, atol=1e-4)


def test_learning_rate_warms_up_then_decays():
    assert learning_rate(0, 0.0, 1.0, 10) == 0.1
    assert learning_rate(10, 0.0, 1.0, 10) == 1.0
    assert abs(learning_rate(99, 1.0, 1.0, 10) - 0.02) < 1e-9


def test_frozen_batchnorm_keeps_its_statistics_while_weights_still_train():
    model = CRNN(hidden=8)
    x = torch.rand(2, 1, 48, 64) * 5
    norm = model.cnn[1]
    before = norm.running_mean.clone()
    set_training_mode(model, freeze_batchnorm=True)
    model(x).sum().backward()
    assert torch.equal(norm.running_mean, before) and norm.weight.grad is not None and model.rnn.training
    set_training_mode(model, freeze_batchnorm=False)
    model(x)
    assert not torch.equal(norm.running_mean, before)
