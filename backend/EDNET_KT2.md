# EdNet-KT2 + KT3 model

This trains a Deep Knowledge Tracing (DKT) model to predict a learner's chance of answering a candidate **EdNet question ID** correctly. KT3 is preferred for each student and its explanation/lecture activity actions are encoded into the model; KT2 is used only for students missing from KT3. The variants overlap heavily, so we do not count both files for the same learner.

## Dataset layout

```text
backend/data/ednet/
  KT2/                 # per-student CSV files
  KT3/                 # richer per-student action logs
  content/questions.csv
```

The trainer reads either the extracted layout above or the original `ednet-kt2.zip`, `ednet-kt3.zip`, and `ednet-content.zip` archives directly. Direct ZIP training avoids extracting several GB of logs. Keep the original archives unchanged; exact repeated source rows are filtered while preparing training sequences, and the removal counts are saved in model metadata.

KT2 and KT3 contain overlapping learner histories. The trainer uses the KT3 file for a learner whenever it exists and falls back to KT2 only for a learner missing from KT3. This avoids counting the same learner twice or placing copies of the same learner in different data splits.

The EdNet data is under a Creative Commons Attribution-NonCommercial 4.0 license for research use; it cannot be used commercially without separate permission. Do not upload the raw dataset archives to a public GitHub repository.

## Train

```powershell
$env:TEMP = "$PWD\training-temp"
$env:TMP = $env:TEMP
.\venv\Scripts\python.exe -B train_ednet_kt2.py --data-dir data/ednet --max-students 0 --max-events 0 --epochs 3 --batch-size 32 --chunk-len 100 --output-dir models/ednet_kt23_full
```

Zero for `--max-students` and `--max-events` means unlimited. The trainer streams per-learner logs into a compact temporary event cache so it does not keep every raw sequence in RAM. It keeps one sequence per learner, prefers KT3, uses KT2 only when KT3 is missing, splits learners (80/10/10), removes exact duplicate rows, and reports train, validation, and held-out test loss. It saves `model.pt` and metadata, including source counts, duplicate and invalid-row counts, split sizes, and activity features. Keep the temporary folder on a drive with enough free space; raw ZIP archives remain unchanged. The app prefers the validated `models/ednet_kt23_full` checkpoint when present, then falls back to `ednet_kt23` and `ednet_kt2`.

## Predict

`POST /api/ednet/predict` accepts a learner's EdNet question history and candidate EdNet question IDs:

```json
{
  "history": [
    {"question_id": "q2319", "correct": true},
    {"question_id": "q2320", "correct": false}
  ],
  "candidates": ["q2321", "q2322"]
}
```

This predictor runs locally without an API connection. The current AI-generated quizzes use unrelated question IDs, and the EdNet contents file does not include question wording. Therefore EdNet cannot verify or improve factual accuracy for generated quizzes on subjects such as data mining or operating systems. The online generation prompts instead use the user's saved domain and quiz performance to personalize topic emphasis and difficulty.
