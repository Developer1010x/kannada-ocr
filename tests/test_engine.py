"""The shipped weights, through the public entry points."""

import http.client
import io
import json
import threading

import numpy as np
import pytest
from PIL import Image

from kannada_ocr.cli import main as cli
from kannada_ocr.decode import greedy
from kannada_ocr.engine import MODEL_DIR, Recogniser
from kannada_ocr.imaging import normalise_line, output_steps
from kannada_ocr.metrics import error_rates
from kannada_ocr.render import load_font
from kannada_ocr.server import OCRServer

TEXTS = ["ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು", "ಅವರು ಶಾಲೆಗೆ ಹೋಗುತ್ತಾರೆ.", "The capital of Karnataka"]


def _page_png() -> bytes:
    page = np.full((300, 900), 255, np.uint8)
    for i, t in enumerate(TEXTS):
        ink = (load_font("notosanskannada/NotoSansKannada.ttf", 40).render(t) * 255).astype(np.uint8)
        page[20 + 90 * i :, 30:][: ink.shape[0], : ink.shape[1]] = 255 - ink
    buf = io.BytesIO()
    Image.fromarray(page).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def recogniser() -> Recogniser:
    return Recogniser()


def test_shipped_files_are_small_enough_for_git():
    assert sum(p.stat().st_size for p in MODEL_DIR.iterdir()) < 20_000_000


@pytest.mark.parametrize("decoder", ["greedy", "beam"])
def test_reads_a_clean_page(decoder):
    page = Recogniser(decoder=decoder).read_image(_page_png())
    assert len(page.lines) == 3
    pairs = zip(TEXTS, [line.text for line in page.lines], strict=True)
    assert error_rates(pairs)["cer"] < 0.08
    assert all(0 < line.confidence <= 1 for line in page.lines)


def test_engine_agrees_with_the_padded_batches_used_in_training(recogniser):
    """Regression: unpadded input made the shipped model misread last letters of real words."""
    ink = load_font("notosanskannada/NotoSansKannada.ttf", 40).render("ಕರ್ನಾಟಕ ರಾಜ್ಯದಲ್ಲಿ")
    line = normalise_line((255 - ink * 255).astype(np.uint8))
    wide = np.pad(line, ((0, 0), (0, 160)))[None, None]
    steps = output_steps(line.shape[1])
    in_batch = recogniser._session.run(None, {"image": wide})[0][0][:steps]
    alone = recogniser.log_probs(line)
    assert alone.shape == in_batch.shape
    assert greedy(alone)[0] == greedy(in_batch)[0]


def test_blank_page_gives_no_text(recogniser):
    assert recogniser.read_page(np.full((200, 300), 255, np.uint8)).text == ""


def test_cli(tmp_path, capsys):
    path = tmp_path / "page.png"
    path.write_bytes(_page_png())
    assert cli([str(path)]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 3
    assert cli([str(path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {"text", "confidence", "box"} <= out["lines"][0].keys()
    assert out["lines"][0]["box"]["bottom"] > out["lines"][0]["box"]["top"]
    path.write_bytes(b"nope")
    assert cli([str(path)]) == 1
    assert cli([str(tmp_path / "missing.png")]) == 1
    assert "Traceback" not in capsys.readouterr().err


@pytest.fixture(scope="module")
def server(recogniser):
    s = OCRServer(("127.0.0.1", 0), recogniser, max_bytes=100_000)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def _post(server, body: bytes, headers: dict | None = None, path: str = "/v1/ocr") -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    conn.request("POST", path, body, headers or {})
    r = conn.getresponse()
    result = r.status, json.loads(r.read())
    conn.close()
    return result


def test_server_reads_a_page(server):
    status, body = _post(server, _page_png())
    assert status == 200 and len(body["lines"]) == 3


def test_server_refuses_bad_requests(server):
    assert _post(server, b"not an image")[0] == 400
    assert _post(server, b"")[0] == 400
    assert _post(server, b"x", path="/other")[0] == 404
    assert _post(server, b"", {"Content-Length": "-5"})[0] == 411
    # refused from the header alone: the body is never sent, so a server that waited for it would hang
    assert _post(server, b"", {"Content-Length": "100001"})[0] == 413
