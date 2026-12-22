# ⚡ WattWise AI

**Behaviour-Aware Smart Meter Analytics and Intelligent Demand Response Platform**

WattWise AI analyses smart-meter consumption data to identify consumer behaviour patterns, detect peak-demand contributors and simulate potential demand-response strategies.

## Key Features

- **System Analytics:** 15-minute electricity demand visualisation and peak detection.
- **Consumer Segmentation:** K-Means clustering to identify consumption behaviour.
- **Peak Attribution:** Identifies consumer segments, consumers and feeders contributing to coincident peak demand.
- **Demand Response Simulator:** Simulates load shifting and estimates potential peak reduction.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Streamlit, Plotly.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run main.py
```

## Dataset

Uses smart-meter interval readings, consumer billing information and consumer metadata. The current demonstration uses July 2026 consumption data.

## Note

Demand-response results are illustrative simulations based on assumed consumer participation and flexible demand. They are not verified real-world savings.

---

**Developed for the Odisha Energy Innovation Hackathon.**
