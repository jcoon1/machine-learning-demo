# machine-learning-demo

Simple demonstration of basic concepts of machine learning (i.e., looking for patterns to predict future data)



\# Interactive Minutes Prediction Demo (Streamlit)



\## Files

\- app.py

\- requirements.txt

\- CollegeBasketballPlayers2022.csv (place in repo root)



\## Setup (local)

1\) Python 3.10–3.12 recommended.

2\) Create and activate a virtual environment:

&nbsp;  - python -m venv .venv

&nbsp;  - source .venv/bin/activate     # Windows: .venv\\Scripts\\activate

3\) Install dependencies:

&nbsp;  - pip install -r requirements.txt

4\) Run the app:

&nbsp;  - streamlit run app.py

5\) A browser tab will open; complete all phases and verify the Final Screen.



\## Data expectations

\- CSV must include exact lowercase headers: conf, treb, ast, stl, blk, pts, mp.

\- App filters to those columns, drops rows with any missing values, and samples 120 rows (seed=42).



\## Deployment (Streamlit Community Cloud)

1\) Push repo to GitHub (include app.py, requirements.txt, and the CSV).

&nbsp;  - git init

&nbsp;  - git add app.py requirements.txt CollegeBasketballPlayers2022.csv

&nbsp;  - git commit -m "Initial app"

&nbsp;  - git branch -M main

&nbsp;  - git remote add origin https://github.com/USERNAME/REPO.git

&nbsp;  - git push -u origin main

2\) Go to https://share.streamlit.io/ and sign in with GitHub.

3\) Click "New app" and select:

&nbsp;  - Repository: USERNAME/REPO

&nbsp;  - Branch: main

&nbsp;  - Main file path: app.py

4\) Deploy. You’ll receive a public URL.

5\) Redeploys happen automatically on git push to main.



\## Notes

\- GrandMean and GrandSD computed on mp with sample SD (ddof=1).

\- Plot shows integer y-ticks from 0 to ceil(1.5 \* current max).

\- Linear regressions: mp ~ treb + ast + stl + blk + pts

&nbsp; - Train on 61–80 → predict 81–100 (black dot at x=5)

&nbsp; - Train on 61–100 → predict 101–120 (black dot at x=6)

