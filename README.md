# Bike Sharing Demand

> Forecast use of a city bikeshare system combining historical usage and weather data.

## About

| | |
|---|---|
| **Type** | Regression |
| **Metric** | RMSLE |
| **Kaggle** | [Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand) |
| **Live Demo** | [HuggingFace Space](https://huggingface.co/spaces/yusufbodur/KG_BikeSharingDemand_REG) |

## Project Files

| File | Purpose |
|------|---------|
| `notebook.ipynb` | End-to-end ML pipeline |
| `streamlit_app.py` | Interactive demo app |
| `data/` | Dataset files *(not tracked by Git)* |
| `models/` | Saved model artifacts |
| `outputs/` | Submission CSV |

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Add data** — Download from the [Kaggle competition page](https://www.kaggle.com/competitions/bike-sharing-demand) and place files in `data/`.

**3. Run the notebook**
```bash
jupyter notebook notebook.ipynb
```

**4. Launch the demo app**
```bash
streamlit run streamlit_app.py
```
