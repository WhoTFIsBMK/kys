# KYS – Keep Yourself Safe

KYS (Keep Yourself Safe) is a browser-based scam checker developed as a university project. It helps users identify potentially suspicious SMS messages and phone-call transcripts by detecting common scam indicators.

## Features

- **SMS Checker:** Paste a text message to receive a scam-risk prediction.
- **Call Transcript Checker:** Analyze a phone conversation transcript for common scam warning signs.
- **Model Evaluation:** View the machine learning model's evaluation results.
- **Browser-Based:** The application runs directly in a web browser.
- **Privacy:** Text entered into the checker is processed locally and is not uploaded to a server.

## How to Use

1. Open `index.html` in a modern web browser.
2. Select either SMS Check or Call Transcript.
3. Paste the message or transcript into the input box.
4. Click the check button.
5. Review the results and suggested safety actions.
6. Visit the Evaluation section to view model performance.

## Technologies Used

- HTML
- CSS
- JavaScript
- Python
- scikit-learn
- NumPy
- pandas

## Machine Learning Model

The SMS classification model uses:

- **TF-IDF:** Converts text messages into numerical features.
- **Logistic Regression:** Classifies messages as spam or legitimate.

### Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Majority Baseline | 86.64% | 0.00% | 0.00% | 0.00% |
| Keyword and Link Rules | 96.05% | 81.44% | 91.28% | 86.08% |
| KYS (TF-IDF + Logistic Regression) | 99.10% | 98.60% | 94.63% | 96.58% |

These results are based on the project's recorded evaluation and do not guarantee the same performance on real-world messages.

## Call Transcript Checker

The call transcript checker uses experimental rule-based detection to identify potential scam indicators.

It is not a trained machine learning classifier, so its results should be treated as suggestions rather than guaranteed predictions.

## Project Structure

| File | Description |
|---|---|
| `index.html` | Main web application and embedded model |
| `spam.csv` | SMS spam dataset |
| `internet_scams_archive.csv` | Additional scam-related dataset |
| `metrics.json` | Model evaluation results |
| `train_eval.py` | Model training and evaluation script |

## Limitations

- The model may not recognize new or unfamiliar scam techniques.
- Legitimate messages may sometimes be flagged as suspicious.
- Some scam messages may go undetected.
- Call transcript detection is experimental.
- The application does not verify phone numbers, links, or senders in real time.

## Disclaimer

KYS is a university project developed for educational and awareness purposes.

It should not be used as the only basis for deciding whether a message or phone call is legitimate. Always verify suspicious requests through official channels.

## Project Information

**Project Name:** KYS – Keep Yourself Safe
