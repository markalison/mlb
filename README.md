# Spring Training 2026 Spray Charts

This project scrapes 2026 MLB spring training batted-ball data from the MLB Stats API and serves an interactive spray chart app with filters for:

- Day
- Team
- Distance
- Player

## 1) Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Scrape 2026 Spring Training Data

```bash
python scrape_spring_training.py --season 2026
```

Default output:

- `data/spring_training_2026_spray.parquet`

Optional CSV output:

```bash
python scrape_spring_training.py --season 2026 --also-csv
```

## 3) Run the App

```bash
streamlit run app.py
```

The app will automatically look for:

- `data/spring_training_2026_spray.parquet`
- `data/spring_training_2026_spray.csv`

## Notes

- The scraper only keeps in-play batted balls that have both hit coordinates and hit distance.
- If you run the scraper before spring training is complete, it will pull all available games through the current date.
