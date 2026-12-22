# kannada-ocr

[![ci](https://github.com/Developer1010x/kannada-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/kannada-ocr/actions/workflows/ci.yml)

A small OCR engine for printed Kannada and English. Binarisation, deskew, line segmentation, the
neural recogniser and the decoder are written here, not wrapped from an OCR library. It trains in about an
hour on a laptop, runs on a CPU, and is measured against Tesseract on real scans.

![sample page](docs/sample.png)

```
$ uv run ocr docs/sample.png
ಕತ್ತಿಗಳನ್ನು ಒರೆಯಲ್ಲಿ ಇಟ್ಟು, ಇಬ್ಬರು ಗೆಳೆಯರಂತೆ ಒಬ್ಬರನ್ನೊಬ್ಬರು
ತಬ್ಬಿಕೊಂಡರು. ಆ ರಾಜನ ಮಗಳನ್ನು ಅಜಿತನು ಮದುವೆ ಮಾಡಿ
ಕೊಂಡನು.
ಅದು ವರೆಗೆ ಜನರಲ್ಲಿ ಒಕ್ಕಟ್ಟೆಂಬದು ಇರಲಿಲ್ಲ. ಅಜಿತನು ತನ್ನ
ಗ್ರಾಮಗಳೊಳಗೆ ಪರಸ್ಪರ ಸ್ನೇಹವುಂಟಾಗುವಂತೆ ಮಾಡಿ, ಸುತ್ತುಮುತ್ತಲಿನ
```

The sample is from *ಅಜಿತ ಕುಮಾರ*, public domain, via
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:%E0%B2%85%E0%B2%9C%E0%B2%BF%E0%B2%A4_%E0%B2%95%E0%B3%81%E0%B2%AE%E0%B2%BE%E0%B2%B0.djvu).

## Why

Kannada stacks consonants under each other, fuses vowel signs to them and prints some letters in a
different order from the one they are typed in. Most OCR tutorials stop at Latin letters in a row. This
project works through what changes when the script does: shaping, normalisation, what "one character" means
when counting errors, and how far training on rendered text carries over to real paper.
[EXPLAINED.md](EXPLAINED.md) teaches the design.

## Quick start

The trained model is in the repository (12.5 MB, plus a 2.7 MB language model).

```bash
uv sync --no-default-groups          # inference only: NumPy, Pillow, ONNX Runtime
uv run --no-sync ocr page.png            # text
uv run --no-sync ocr page.png --json     # line boxes and confidences
uv run --no-sync ocr word.png --line     # the image is one line or one word
uv run --no-sync ocr-server --port 8000  # HTTP
curl --data-binary @page.png http://127.0.0.1:8000/v1/ocr
```

`uv sync` without the flag also installs PyTorch, the font tools and the tests.

## Results

Error rates, lower is better. CER counts code points. Akshara CER counts Kannada grapheme clusters, so one
wrong vowel sign spoils the whole cluster. WER counts words. "Shipped" is the committed model with beam
search.

### Real scans

**Words**, from [Mozhi-Kannada](https://ilocr.iiit.ac.in/dataset/8/): scanned book pages, transcribed by
people. The first row group is the one to quote, because no image from those books was used in training.

| test set | system | CER | akshara CER | words wrong |
|---|---|---|---|---|
| held-out books (2,804 words) | **shipped** | 1.13% | 1.96% | 6.31% |
| held-out books (2,804 words) | shipped model, greedy decoding | 1.77% | 3.27% | 10.38% |
| held-out books (2,804 words) | synthetic data only, beam | 4.80% | 8.07% | 23.72% |
| held-out books (2,804 words) | Tesseract fast | 23.51% | 35.08% | 57.24% |
| held-out books (2,804 words) | Tesseract fast, white border added | 7.76% | 12.01% | 30.10% |
| held-out books (2,804 words) | Tesseract best | 21.87% | 32.23% | 56.60% |
| held-out books (2,804 words) | Tesseract best, white border added | 7.55% | 11.40% | 29.32% |
| other books (7,034 words) | **shipped** | 0.92% | 1.69% | 5.00% |
| other books (7,034 words) | shipped model, greedy decoding | 1.07% | 2.02% | 5.97% |
| other books (7,034 words) | synthetic data only, beam | 4.29% | 7.43% | 18.40% |
| other books (7,034 words) | Tesseract fast | 22.26% | 34.22% | 56.16% |
| other books (7,034 words) | Tesseract fast, white border added | 5.66% | 8.97% | 20.43% |
| other books (7,034 words) | Tesseract best | 21.75% | 33.18% | 55.91% |
| other books (7,034 words) | Tesseract best, white border added | 5.16% | 8.08% | 19.85% |

**Whole pages**, 18 proofread pages from 18 books on Kannada Wikisource, none used in training. Here
finding the lines counts as well as reading them. White space is ignored.

| system | CER | akshara CER |
|---|---|---|
| **shipped** | 5.47% | 7.95% |
| shipped model, greedy decoding | 7.20% | 11.07% |
| Tesseract fast, automatic layout | 11.45% | 15.76% |
| Tesseract fast, single block | 8.76% | 12.49% |
| Tesseract best, automatic layout | 11.29% | 15.30% |
| Tesseract best, single block | 8.56% | 12.15% |

### Synthetic lines

These are rendered images with artificial damage. **They do not show real-world accuracy.** They show what
happens when fonts are unseen, and what fine-tuning costs.

| test set (1,000 lines each) | synthetic data only | shipped | best Tesseract run |
|---|---|---|---|
| Kannada, training fonts | 0.37% | 0.73% | 10.19% |
| Kannada, held-out fonts | 0.50% | 0.75% | 3.37% |
| English, training fonts | 0.19% | 0.58% | 0.78% |
| English, held-out fonts | 0.20% | 0.39% | 0.61% |

CER, beam search.

### What the numbers say

- **Reading words, the shipped model beats Tesseract** on this data: 1.13% CER against 7.55% for the best
  Tesseract setting. It was fine-tuned on the same kind of scans, which Tesseract was not. The model that
  never saw a real scan is the fairer comparison, and its lead is smaller: 4.80%.
- **On whole pages the lead is smaller still**, 5.47% against 8.56%. The engine is better on 16 of 18 pages.
  Tesseract wins on page 02 (3.3% against 5.8%) and clearly on the small-print page 03 (11.7% against 27.4%).
- **Rendered text does not carry over fully.** The synthetic-only model goes from 0.50% CER on unseen fonts to
  4.80% on real words, almost ten times worse. 6,762 real words close most of that gap.
- **Fine-tuning has a price.** Synthetic Kannada in unseen fonts went from 0.50% to 0.75%.
- **Conjuncts are harder:** 2.7% of them are wrong, against 1.1% of other Kannada aksharas.
- **Tesseract needs a margin.** On the tight word crops as supplied it has about 22% CER. A 12-pixel border
  brings that under 8%. Both are shown so that the weaker figure is not mistaken for its real ability. Its
  "best" model also crashed on one of the 9,838 words, which counts as read empty.
- **Some of the remaining errors are in the reference.** In the random gallery of 24, at least three
  transcriptions disagree with the picture (numbers 3, 13 and 19).

[docs/FAILURES.md](docs/FAILURES.md) has confusion counts, a random gallery of failures, and accuracy by
confidence.

### Speed

Median on the Apple M4 CPU, two threads, with other jobs running (load average about 3):

| | per word | per page |
|---|---|---|
| shipped model, greedy decoding | 4.1 ms | 676 ms |
| shipped model, beam search | 4.0 ms | 813 ms |
| Tesseract fast, new process per page | not measured | 1,717 ms |

The Tesseract time includes loading its models. The engine's does not; loading takes 0.31 s with the language
model. The two decoders differ by less than the noise on single words. Command:
`uv run python scripts/benchmark.py`, output in `results/benchmark.txt`.

## Training record

| stage | data | steps | minutes |
|---|---|---|---|
| 1 | synthetic lines only | 3,600 | 38.8 |
| 2, shipped | half synthetic, half real words | 1,096 (time cap) | 12.3 |
| 2, tried and dropped | the same with BatchNorm statistics frozen | 534 (time cap) | 10.3 |

An aborted start of about 3 minutes brings the total to about 64 minutes on the GPU of an Apple M4 that
other jobs were also using. The model has 3,102,591 parameters. Seeds and settings are in `configs/`, logs
in `results/`. GPU training is not bit-reproducible, and the stage 2 step count depends on machine speed.

The dropped run is worth knowing about. In stage 2 each batch is all real or all synthetic, and
BatchNorm's running averages moved. Freezing them kept synthetic CER lower (0.64% against 1.26%) but left
real validation words worse (2.07% against 1.39%). It also ran half as many steps, so this is not a clean
comparison. The choice was made on validation words, not on the test set.

## Data and licences

| what | source | licence | in this repository |
|---|---|---|---|
| Code and model weights | this project | MIT | yes |
| Training and test text | Kannada and Simple English Wikipedia, dumps of 2026-12-01 | CC BY-SA 4.0 | val and test lines, and n-gram counts |
| 11 fonts | Google Fonts, pinned commit, listed in `fonts/fonts.json` | SIL OFL 1.1 | yes, with licences |
| Real words | [Mozhi-Kannada](https://ilocr.iiit.ac.in/dataset/8/), IIIT Hyderabad ([paper](https://arxiv.org/abs/2205.06740)) | CC BY 4.0 | only the failure gallery |
| Real pages | Kannada Wikisource and Wikimedia Commons, per page in `data/pages/pages.json` | text CC BY-SA 4.0; scans public domain or CC BY-SA | text only, and the sample above |
| Tesseract "best" models (baseline) | tesseract-ocr/tessdata_best, pinned commit | Apache 2.0 | no |

The wiki-derived files in `data/text/`, `data/pages/` and `weights/charlm.json.gz` stay under CC BY-SA 4.0,
not MIT. Fonts held out from training: Tiro Kannada, Hubballi and Lora.

## Reproducing

```bash
uv sync
make data        # about 160 MB, checksummed
make train       # stage 1, at most 42 minutes; also exports ONNX to runs/synthetic/onnx
make finetune    # stage 2, at most 12 minutes; overwrites src/kannada_ocr/weights
uv run python scripts/tune_decoder.py    # validation data only
make evaluate    # needs `tesseract` with kan and eng on PATH, else pass --no-tesseract
uv run python scripts/benchmark.py
make test lint
```

`make train` resumes with `uv run python -m kannada_ocr.train --config configs/synthetic.json --resume`.

## Implemented and not implemented

| | |
|---|---|
| Sauvola binarisation, projection-profile deskew (up to 5 degrees), line segmentation | yes |
| CRNN with CTC, greedy and prefix beam search, character 6-gram language model | yes |
| Kannada and ASCII digits, punctuation, mixed Kannada and English lines | yes |
| ONNX Runtime inference without PyTorch | yes |
| HTTP endpoint with byte, pixel, format, queue and time limits | yes |
| Several columns, tables, figures, rotated pages | no: one column, upright |
| Word boxes | no, only line boxes |
| Handwriting, photographs of signs, other scripts | no |
| Authentication, TLS, rate limiting | no: the server binds to localhost, put a proxy in front |

## Limitations

- **Real test data is narrow.** It is printed books. Newspapers, forms, receipts and phone photographs were
  not tested.
- **"Book" in the word test is inferred** from the file-name prefix (`0214-0078_...`), which the dataset does
  not document. Neighbouring numbers may share a publisher and a typeface, so the held-out books may be easier
  than truly new ones. The page test has no such link, and its error is higher.
- **I looked at 60 test words** before the renderer was final, and added loose letter spacing after seeing
  them. Nothing was tuned on test scores.
- **Small print fails.** The worst page has 27% CER; its text fills less than half the width of a 960-pixel scan.
- **Page references leave out running headers**, so every system is charged for reading them.
- **English on real scans is weak and barely measured.** On the 39 held-out words with Latin letters CER is 4.8%.
- **The language model leans towards modern prose.** It can "correct" a rare or archaic word into a common one.
- **Tesseract was not tuned.** It ran with its published models, standard page modes and one added border.
- **Tight lines can clip.** Lines are cut by rows, so a deep subscript that reaches into the next line is cut.

## Layout

```
src/kannada_ocr/   text, imaging, segment, render, synth, mozhi, model, train, lm, decode, export,
                   engine, cli, server, weights/
scripts/           fetch_*, build_corpus, tune_decoder, evaluate, evaluate_pages, failures, benchmark
configs/ results/  training settings; logs and scores behind the tables above
data/ fonts/       evaluation text and page manifest; fonts with their licences
tests/             shaping, leakage, decoding against brute force, overfit, ONNX parity, limits
```

## Licence

MIT for the code and the recogniser weights. See the table above for data and fonts.
