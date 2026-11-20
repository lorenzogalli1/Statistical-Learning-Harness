# Staty sandbox image: OpenClaw sandbox base + Python statistics/ML stack.
# Everything is installed at BUILD time, because the running sandbox has no network.
FROM openclaw-sandbox:bookworm-slim

USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-pip python3-venv \
 && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages \
      numpy pandas scipy polars \
      statsmodels pingouin linearmodels lifelines \
      scikit-learn xgboost lightgbm catboost \
      optuna shap scikit-optimize mlxtend imbalanced-learn \
      matplotlib seaborn plotly \
      jupyter ipykernel openpyxl pyarrow tqdm joblib

# Matplotlib writes a font cache on first use; build it now so a read-only
# container does not fail on the first plot.
ENV MPLCONFIGDIR=/tmp/mpl

USER sandbox
