# Fire & Smoke CCTV Detection (Streamlit)

This project is a complete, clean template that matches typical course requirements:
- Deep learning training (Transfer Learning)
- Hyperparameters (basic knobs: epochs/batch/threshold; easy to extend)
- Save trained model
- Streamlit UI for inference (image + video)
- Test evaluation script

## 1) Setup

```bash
pip install -r requirements.txt
```

## 2) Download a small dataset (no account)

Download ZIP:
- https://github.com/DeepQuestAI/Fire-Smoke-Detection-Dataset/archive/refs/heads/main.zip

After extracting, create a folder like:

```
D:\FireSmokeRaw\fire
D:\FireSmokeRaw\smoke
D:\FireSmokeRaw\normal   (copy NoFire here)
```

## 3) Split into train/val/test

```bash
python scripts/split_dataset.py --source D:\FireSmokeRaw --out dataset
```

## 4) Train

```bash
python scripts/train.py --data dataset --epochs 8 --batch 32
```

## 5) Evaluate (optional)

```bash
python scripts/evaluate.py --data dataset
```

## 6) Run the web app

```bash
streamlit run app.py
```
