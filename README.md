# Intel Image Classification

AI-powered natural scene classification using a trained MobileNetV2 model.

## Classes
- buildings
- forest
- glacier
- mountain
- sea
- street

## Project files
- `app.py` — Streamlit web dashboard
- `api.py` — FastAPI prediction endpoint
- `models/intel_mobilenet_savedmodel/` — trained TensorFlow SavedModel
- `requirements.txt` — Python dependencies

## Setup
Use Python 3.10 or 3.11 for the TensorFlow 2.15.1 environment.

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the Streamlit dashboard
```powershell
python -m streamlit run app.py
```
Open `http://localhost:8501`.

## Run the API
Open another terminal in the project folder, activate the same virtual environment, then run:
```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```
Open `http://127.0.0.1:8001/docs` to test the API.

The dashboard and API both use the included trained model. The full training dataset and virtual environment are not included in this source package.
