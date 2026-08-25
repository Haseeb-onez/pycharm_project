# Deployment Instructions — Final Steps (10 minutes)

Everything below is already built for you. These are the last steps that need YOUR
GitHub, Streamlit, and LinkedIn accounts, so I can't do them for you — but they're quick.

## 1. Rename the notebook
Rename `Assignment7_YourName.ipynb` to `Assignment7_<YourActualName>.ipynb`
(as required by the assignment).

## 2. Create a public GitHub repository
1. Go to https://github.com/new
2. Name it e.g. `titanic-survival-prediction`, set it to **Public**, don't initialize with a README (you already have one).
3. On your computer, in the project folder, run:
   ```bash
   git init
   git add .
   git commit -m "Titanic survival prediction capstone project"
   git branch -M main
   git remote add origin https://github.com/<your-username>/titanic-survival-prediction.git
   git push -u origin main
   ```
4. Copy the repo URL — this is your **GitHub Repository Link** deliverable.

Files that should be in the repo: `Assignment7_<YourName>.ipynb`, `train_model.py`, `app.py`,
`titanic.csv`, `titanic_model.pkl`, `titanic_scaler.pkl`, `titanic_features.pkl`,
`requirements.txt`, `README.md`.

## 3. Deploy to Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **"New app"**, select your `titanic-survival-prediction` repo, branch `main`, and set the main file path to `app.py`.
3. Click **Deploy**. Wait a minute or two for the build to finish.
4. Copy the live URL (something like `https://titanic-survival-prediction-<random>.streamlit.app`) — this is your **Streamlit Cloud App Link** deliverable.

## 4. Post on LinkedIn
1. Open `LinkedIn_Post.md` — the caption is ready to go.
2. Fill in your GitHub and Streamlit links in the placeholders.
3. Attach 1–2 screenshots of the app in action (take a screenshot of your deployed app).
4. Post it publicly, then copy the post URL — this is your **LinkedIn Post Link** deliverable.

## 5. Finalize the SRS
`SRS_Titanic_Survival_Prediction.docx` is ready. Open it and fill in your Name, Roll No,
and Date at the top if required by your instructor's cover page format.

## 6. Submit
In one place (as instructed), list all five deliverables:
1. SRS Document — `SRS_Titanic_Survival_Prediction.docx`
2. Jupyter Notebook — `Assignment7_<YourName>.ipynb`
3. GitHub Repository Link — (from Step 2)
4. LinkedIn Post Link — (from Step 4)
5. Streamlit Cloud App Link — (from Step 3)
