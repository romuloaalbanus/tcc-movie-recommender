# Movie Recommender – Collaborative Filtering (Bachelor's Thesis)

Bachelor's thesis project (TCC) for my B.Sc. in Software Engineering at UNINTER. It compares three recommendation algorithms on the **MovieLens 100k** dataset and puts them into a small **Flask web app** that recommends movies from the user's own ratings.

> **Kurz auf Deutsch:** Abschlussprojekt meines Software-Engineering-Studiums. Vergleich von drei Empfehlungsverfahren (User-Based CF, Item-Based CF, SVD) auf dem MovieLens-100k-Datensatz, mit Auswertung über RMSE/MAE und Precision/Recall@k sowie einer Flask-Webanwendung.

## What it does

| Algorithm | Setup |
|---|---|
| User-Based Collaborative Filtering | KNN (k = 40), Pearson similarity |
| Item-Based Collaborative Filtering | KNN (k = 40), Pearson similarity |
| SVD (matrix factorisation) | 100 factors, 20 epochs |

- **Evaluation** (`evaluate.py`): 5-fold cross-validation with **RMSE** and **MAE**, plus **Precision@k** and **Recall@k** (relevance threshold: rating ≥ 4). Results are saved as CSV tables and charts.
- **Web app** (`app.py`): the user rates a few movies, the model is trained on the fly and the app shows personalised recommendations with movie posters.

## Tech stack

Python 3.11 · Flask · Surprise · pandas · NumPy · Matplotlib · HTML/CSS (Jinja templates)

## Run it locally

```bash
git clone https://github.com/romuloaalbanus/tcc-movie-recommender.git
cd tcc-movie-recommender
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**1 – Evaluation**

```bash
python evaluate.py
```

Creates in `results/`: `metricas_rmse_mae.csv`, `metricas_precision_recall.csv`, `grafico_rmse_mae.png`, `grafico_precision_k.png`, `grafico_recall_k.png`.

**2 – Web app**

```bash
python app.py
```

Then open `http://localhost:5000`. Movie posters are loaded through an external API; put your API key in a `.env` file (see `app.py`).

## Author

Romulo Albanus – [LinkedIn](https://www.linkedin.com/in/romulo-albanus/) · [GitHub](https://github.com/romuloaalbanus)
