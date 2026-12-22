# What it gets wrong

Shipped model, beam decoder, 2804 real words from held-out books; 177 are wrong.
Written by `uv run python scripts/failures.py`.

## Error rate by akshara type

| type | in reference | wrong | rate |
|---|---|---|---|
| Kannada, no conjunct | 8749 | 94 | 1.1% |
| conjunct | 1611 | 43 | 2.7% |
| other | 1030 | 51 | 5.0% |

## Most frequent confusions

| printed | read as | count |
|---|---|---|
| (nothing) | (space) | 17 |
| . | , | 5 |
| . | (nothing) | 4 |
| (nothing) | . | 3 |
| ವೂ | ವಾ | 3 |
| ಪ | ಸ | 3 |
| ಱಿ | ಜಿ | 2 |
| ಸ | (nothing) | 2 |
| (nothing) | , | 2 |
| ; | , | 2 |
| - | . | 2 |
| ' | (nothing) | 2 |
| ಮ | ನು | 2 |
| " | (nothing) | 2 |
| ' | " | 2 |
| ನೆ | ನ | 2 |
| (nothing) | ೦ | 2 |
| ಆ | ಅ | 2 |
| ಪ | (nothing) | 1 |
| ರ್ಕ | ರ್ಪ | 1 |

## Is the confidence useful?

| confidence | words | exactly right |
|---|---|---|
| 0.99 to 1.00 | 2127 | 97.2% |
| 0.95 to 0.99 | 430 | 90.0% |
| 0.90 to 0.95 | 145 | 77.9% |
| 0.80 to 0.90 | 80 | 61.3% |
| 0.00 to 0.80 | 22 | 45.5% |

## Random sample of the errors

Images: Mozhi-Kannada (IIIT Hyderabad), CC BY 4.0, scaled and arranged in a grid,
numbered left to right, top to bottom. The transcriptions have mistakes of their own, so compare
with the picture: some rows are errors in the reference, not in the reading.

![failed words](failures.png)

| # | printed | this engine | Tesseract (best models) |
|---|---|---|---|
| 1 | ತಮ್ಮಪರಿಸರದೊಡನೆ | ತಮ್ಮ ಪರಿಸರದೊಡನೆ | ತಮ್ಮ ಪರಿಸರದೊಡನೆ |
| 2 | ವೊಕ್ಕೆಮ್ಮೊಳ್ | ವೊಕ್ಕೆಮ್ಮಳ್ | ವೊಕ್ಕೆಮೊ್ |
| 3 | ಪೊಣರ್ದನಾದೊಡ೦ | ಪೊಣರ್ದನಾದೊಡಂ | ಪೊಣರ್ದನಾದೊಡಂ |
| 4 | ಹಿಂಜರಿವಂತೆಯೂ | ಹಿಂಜರಿವಂತೆಯೂ, | ಹಿಂಜರಿವಂತೆಯೂ, |
| 5 | \|! | \| | (empty) |
| 6 | ಬರೆದು | ಬರೆದು, | ಬಗೆದು: |
| 7 | ಲೇಖಾಪಾಲ-- | ಲೇಖಾಪಾಲ.. | ಲೇಖಾಸಾಲ.. |
| 8 | ತಿದ್ದಬಹು | ತಿದ್ದ ಬಹು | ತಿದ್ದಬಹು |
| 9 | ನಿಯಮಗಳ | ನಿಯನುಗಳ | ನಿಯನುಗಳ |
| 10 | ಸ್ಥಾನಗಳ | ಸ್ಥಾನಗಳ್ಳ | LLRs |
| 11 | ನಗದು | ನೆಗದು | ನೆಗೆದು. |
| 12 | Co-operative | Co-operalite | Co-operative |
| 13 | ಆಕಾಶದಿ೦ದ | ಆಕಾಶದಿಂದ | ಆಕಾಶದಿಂದ |
| 14 | 5) | ೨) | ೨) |
| 15 | ಡಿಎನ್ಏಯನ್ನು | ಡಿಎನ್ವಯನ್ನು | ಡಿಎನ್ಏಯನ್ನು |
| 16 | ಸದುಸ್ಯೆಗಳನ್ನೆದುಸಿದರೂ | ಸದುಸ್ಥೆಗಳನ್ನೆದುಸಿದರೂ | ಸದುಸ್ಯೆಗಳನ್ನೈದುಸಿದರೂ |
| 17 | ಅಗತ್ಯಬಿದ್ದಾಗ | ಅಗತ್ಯ ಬಿದ್ದಾಗ | ಅಗತ್ಯಬಿದ್ದಾಗ |
| 18 | ಹುಡುಗಿ. | ಹುಡುಗಿ | ಹುಡುಗಿ. |
| 19 | ಇರುವಿಕೆಯು | ಎನ್ನಲಾದ | ಎನ್ನಲಾದ |
| 20 | ಘೋಷಿಸಿದ | ಫೋಹಿಸಿದ | ಘೋಷಿಸಿದ. |
| 21 | ಸಗುಣು-ಸಾಕಾರ | ಸಗುಣಸಾಕಾರ | ಸಗುಣ-ಸಾಕಾರ |
| 22 | ತಿದ್ದುಪಡಿ | ತಿದ್ದು ಪಡಿ | ತಿದ್ದು ಜಡಿ. |
| 23 | 3. | 3 | 3 |
| 24 | ಕಾರ್ಮಿಕರು | ಕಾರ್ಮಿಕ | ಕಾರ್ಮಿಕರು |
