# Kannada OCR, explained

A teaching companion to the code. It assumes you know what a neural network is, but not how OCR or
the Kannada script work. Every claim about this codebase points to a file. Results are in the
[README](README.md#results).

---

## 1. Why Kannada is harder than English for OCR

In English one letter is one code point and one shape, placed left to right. Kannada breaks all three.

| written | code points | what is printed |
|---|---|---|
| ಕಿ | ಕ + ಿ | vowel sign fused to the top of the consonant |
| ಕ್ಷ | ಕ + ್ + ಷ | a ligature that looks like neither part |
| ಸ್ತ್ರೀ | ಸ + ್ + ತ + ್ + ರ + ೀ | one base, two small consonants underneath, a sign on the right |
| ರ್ಕ | ರ + ್ + ಕ | ರ is typed first but drawn *after* ಕ, as a hook |

The unit a reader sees is the **akshara**: consonants joined by the virama (್), then vowel signs, then
modifiers such as ಂ. A reader counts "ಸ್ತ್ರೀ" as one character; Unicode counts six.

**Two spellings of one character.** ಕೊ can be stored as ಕ + ೊ or as ಕ + ೆ + ೂ. They print the same, so a
model trained on both would be punished at random. `text.normalise` applies Unicode NFC, which picks one.

**Joiners.** ZWNJ (an invisible character) after a virama forces it to be drawn instead of forming a
conjunct: ಸ್ಟ್ರೀಟ್‌ನಲ್ಲಿ. That changes the picture, so it stays in the training labels. Whether a human
transcriber typed it is a matter of habit, so it is removed before scoring, for every system.

**Why not standard grapheme clusters (`\X`)?** The Unicode rule that keeps conjuncts together (UAX #29, GB9c)
applies to a list of scripts, and Kannada is not on it: in Unicode 17.0, `DerivedCoreProperties.txt` has no
`InCB; Linker` entry for the Kannada virama, U+0CCD. So the standard algorithm cuts ಕ್ಷ into ಕ್ + ಷ.
`text.aksharas` is a small regular expression that follows the syllable structure instead.

## 2. The pipeline

```
image bytes -> load_gray -> binarise -> estimate_skew, rotate -> segment_lines
            -> normalise_line -> CRNN (ONNX) -> greedy / beam search -> text, box, confidence
```

### Loading (`imaging.load_gray`)
A 1 MB PNG can declare 60,000 x 60,000 pixels and take gigabytes to decode. The byte size is checked
first, then the pixel count from the header, and only then are pixels decoded. The order is the defence.

### Binarisation (`imaging.binarise`)
Sauvola's rule: each pixel is compared with a threshold made from the mean and standard deviation of its
neighbourhood. One global threshold fails when half the page is in shadow; a test shows that. Window sums
come from integral images, so the cost does not depend on the window size.

The recogniser itself is fed **grey** levels, not the binary image: thresholding throws away the soft
edges that tell a thin join from a gap. The binary image is only for finding skew and lines.

### Deskew (`imaging.estimate_skew`)
Count ink per row. Level text gives sharp peaks and empty gaps; tilted text gives a flat profile. Try
angles and keep the one with the largest squared difference between neighbouring rows. Shearing the ink
coordinates is enough to score an angle, so only the winner costs a real rotation.

### Line segmentation (`segment.segment_lines`)
Rows with ink form runs. The Kannada-specific step: below-base consonants often have a clear gap above
them, so a naive splitter reports "a line of tiny letters". Runs much thinner than a typical line are
merged into the nearer neighbour. Runs much taller are touching lines and are cut at the emptiest rows.

### The recogniser (`model.CRNN`)
- A CNN shrinks 48 rows to 1 and the width by 4, giving a sequence of feature vectors.
- Two bidirectional LSTM layers let each position see its context on both sides.
- A linear layer scores 174 characters plus the CTC blank at each step.

**Why divide width by only 4?** CTC emits at most one symbol per step. ಷ್ಟ್ರೀ is one narrow shape and six
code points, so the sequence must stay long enough. `synth.fits_ctc` rejects samples that cannot fit.

**Why predict code points and not aksharas?** Aksharas would match the picture better, but there are
thousands of them and most are rare. With code points a conjunct never seen in training can still be
spelled out. The cost is that one akshara can come out half right, which is why both error rates are
reported.

### CTC in one paragraph
We know the text of a line but not which pixel column each character is at. CTC adds a "blank" symbol and
says a frame-by-frame path spells a text if merging repeats and then deleting blanks gives that text. The
loss is minus the log of the total probability of *all* paths that spell the label, computed by dynamic
programming. So no character positions ever have to be annotated.

### Decoding (`decode.py`)
Greedy takes the best symbol at each step. That is the best *path*, not the best *text*. Example with two
steps, P(a) = 0.4 and P(blank) = 0.6 at each: the best path is blank-blank (0.36), but "a" is spelled by
three paths worth 0.64 together. Prefix beam search adds paths up per text. The tests check it against
brute-force enumeration.

The beam also adds a character 6-gram language model (`lm.py`): `log P_ctc + alpha * log P_lm + beta *
length`. `beta` is there because every extra character makes a language model's score worse, so without it
short outputs win. Both weights were chosen on validation data (`scripts/tune_decoder.py`).

## 3. Training data without annotation

Real labelled lines are scarce, so the first stage uses only rendered text (`synth.py`, `render.py`).

**Shaping is the trap.** Drawing code points one after another gives wrong Kannada: visible viramas and no
conjuncts. Pillow does exactly that, silently, when its Raqm library is missing, and it is missing in a
plain install on the Mac this was built on. So the code calls HarfBuzz (text to positioned glyphs) and
FreeType (glyphs to pixels) directly. The tests check glyph names in Noto Sans Kannada, check in all
eight Kannada fonts that conjuncts do not fall back to visible viramas, and check that text the font
cannot set raises an error. HarfBuzz also picks one shaper per run of text, so mixed Kannada and English
is split by script first.

**Damage.** Each line gets random slant, ink spread, blur, low resolution, fading, noise, uneven light,
JPEG artefacts and loose letter spacing. The model must not learn that text is always crisp.

**Leakage.** Wikipedia repeats boilerplate across articles, so splitting by article is not enough. Any
validation or test line sharing five consecutive words with the training text is dropped, and a test
checks that no such line is left.

**Fine-tuning.** The second stage mixes in real scanned words. The dataset's own train/val/test splits are
random crops from the same pages, so a model tuned on one split has met the typefaces, paper and words of
the others. This repository therefore holds out whole **books** and reports them separately. Quote that
number when asked how good the engine is.

## 4. How the numbers are computed

- **CER**: edit distance over code points, divided by reference length, pooled over the test set.
- **Akshara CER**: the same over aksharas. Stricter: one wrong vowel sign spoils the akshara.
- **WER**: the same over words. For single-word images it is roughly one minus the exact-match rate.
- Tesseract gets the same images, with two model sets ("fast" and "best"), and on words and lines both as is
  and with a border added, because it does badly on tight crops. Compare against its best row.

## 5. Two bugs worth telling

**Same weights, two scores.** The training loop reported 1.39% CER on real validation words; the engine, with
the same weights, 2.00%. Training batches are padded on the right to a common width, so the backward LSTM had
learned to start on blank paper. The engine passed each line alone with no padding, and last letters
suffered. Padding alone made it worse, because the CTC loss never covers padded steps and the model prints
rubbish there. Padding *and* cutting the output back to the true width gave 1.34%. See
`Recogniser.log_probs` and its regression test. The lesson: score the shipped path, not the training path.

**A hypothesis that was half right.** After fine-tuning, synthetic CER rose from 0.26% to 1.26%, and it was
still rising when the learning rate was almost zero. BatchNorm looked guilty, since batches were all-real or
all-synthetic and its running averages had moved. Freezing them did protect synthetic accuracy (0.64%) but
made real words worse (2.07% against 1.39%), with half as many steps. The engine is for real scans, so the
unfrozen model ships. The untested alternative is to mix real and synthetic lines *inside* each batch.

## 6. File tour

| file | what to read it for |
|---|---|
| `src/kannada_ocr/text.py` | normalisation, akshara segmentation, the alphabet |
| `src/kannada_ocr/imaging.py` | safe loading, Sauvola, deskew, line normalisation |
| `src/kannada_ocr/segment.py` | line finding and the subscript merge |
| `src/kannada_ocr/render.py` | HarfBuzz and FreeType rendering |
| `src/kannada_ocr/synth.py` | damage model, sample stream, batching |
| `src/kannada_ocr/mozhi.py` | real scans, book-level split, mixed batches |
| `src/kannada_ocr/model.py`, `train.py` | the network, the training loop, checkpoints |
| `src/kannada_ocr/decode.py`, `lm.py` | greedy, beam search, the n-gram model |
| `src/kannada_ocr/engine.py`, `cli.py`, `server.py` | inference without PyTorch |

## 7. Interview questions

**Why build this when Tesseract exists?**
To understand every stage, and to find out where a small model trained in under an hour stands. The README
table answers that, including the pages where Tesseract is better.

**Why CTC and not attention or a transformer decoder?**
Text in a line is monotonic, left to right, which is the assumption CTC bakes in. It trains quickly, cannot
skip or loop as an attention decoder can, and runs in one forward pass. The price is that outputs are
conditionally independent given the image, so language knowledge has to come from the beam's language model.

**ರ್ಕ is drawn with ರ after ಕ, but CTC is monotonic. How can it work?**
The order inside one akshara is local. The bidirectional LSTM sees the whole neighbourhood before emitting,
so it can output ರ, ್, ಕ in typing order at steps around the shape. CTC only needs output order to be
consistent, not aligned to exact pixels.

**You beat Tesseract. Really?**
On these book scans, yes, but part of the margin is domain: this model was fine-tuned on 6,762 words from
similar scans. Without them the lead on words shrinks from 1.1% against 7.6% to 4.8% against 7.6%. Tesseract
also handles columns, page layout and over a hundred languages, and wins on the small-print page.

**How do you know it is not memorising?**
Four separations: no shared five-word sequences with the training text, whole fonts held out, real scans
the synthetic model never saw, and whole books held out from fine-tuning.

**Why is synthetic accuracy so much better than real accuracy?**
The test images there come from the same generator as the training images. The model has learned that
generator's idea of damage. Metal type, uneven inking and old letterforms are outside it. This is why the
synthetic rows are never quoted as the engine's accuracy.

**What does the confidence mean?**
The geometric mean of the emitted characters' peak probabilities from the greedy path. It is not
calibrated, but it ranks well: [docs/FAILURES.md](docs/FAILURES.md) tabulates accuracy per confidence band.

**How would you make it better?**
More real lines from more books first, then typefaces closer to old metal type. After that, connected
components for line extraction, so that below-base glyphs of tightly set lines are not clipped, and column
detection.

**What stops a malicious upload?**
A byte limit checked from the header before the body is read, a pixel limit checked before decoding, an
allow-list of formats, a socket timeout, and a cap on queued requests. There is no authentication or TLS:
the server binds to localhost and expects a proxy.

**Why is the server single-file standard library?**
It has one endpoint and one CPU-bound worker. A framework would add dependencies and no capability. For
real traffic you would run several processes behind a load balancer and batch lines of similar width.

**What does running the ONNX model instead of PyTorch buy?**
Inference needs NumPy, Pillow and ONNX Runtime only. A test checks that both give the same log-probabilities.
