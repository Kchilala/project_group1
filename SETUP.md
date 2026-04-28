# Setup Guide

## Install uv (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Install dependencies

```bash
uv sync
```

## Run the Streamlit app

```bash
uv run streamlit run streamlit_app.py
```

The app will open at `http://localhost:8501`.