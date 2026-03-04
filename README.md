# Spring Training 2026 Spray Charts

This project scrapes 2026 MLB spring training batted-ball data from the MLB Stats API and serves an interactive spray chart app with filters for:

- Day
- Team
- Distance
- Player

It also includes a separate ABS breakdown page with daily:

- Umpire success rate on challenged pitches
- Player challenge success rate
- Miss-location filtering for missed-zone analysis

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

## 4) Generate ABS Challenge Data (Optional, for AB Breakdown Page)

```bash
python scrape_abs_breakdown.py --season 2026 --also-csv
```

Default outputs:

- `data/spring_training_2026_abs_challenges.parquet`
- CSV copies when `--also-csv` is provided

When running Streamlit, open the `AB Breakdown` page from the left page menu.

## Notes

- The scraper only keeps in-play batted balls that have both hit coordinates and hit distance.
- If you run the scraper before spring training is complete, it will pull all available games through the current date.
- ABS breakdown data is sourced from Baseball Savant ABS challenge endpoints and includes challenged pitches only.
