# CICIDS2017 NIDS - Streamlit application

## Folder layout
Place these files in the same folder as `app.py`:

    app.py
    xgboost.joblib
    random_forest (1).joblib      (random_forest__1_.joblib or random_forest.joblib also work)
    encoder.keras
    autoencoder.keras
    anomaly_models.joblib
    anomaly_config.joblib
    preprocessing.json
    mslf_config.json
    metadata.json

## Install and run
    python -m venv .venv
    # Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

The first start takes a little while: TensorFlow loads and every model runs one self-test.
Models are cached afterwards.

## Version notes
- The `.keras` files were saved with Keras 3.13.2, so Keras >= 3.13.2 is required.
- The scikit-learn pickles load with scikit-learn 1.9.1 (tested). If you see an
  "InconsistentVersionWarning" on the Dashboard, install the scikit-learn version used for training.
- Streamlit >= 1.50 is required (the app uses `width="stretch"`).

## Preprocessing (as implemented)
median imputation of non-finite values (batch only, opt-in) -> signed log1p -> (x - mean) / scale -> clip to +/-10.
The signed log1p step is inferred from the statistics in `preprocessing.json`; see the MSLF Analysis page.

## Privacy
History and counters live in the browser session only. Nothing is written to disk.
