# Deploy ChurnSense AI to Streamlit Community Cloud (free)

## 1. Test locally
```bash
pip install -r requirements.txt
streamlit run app/dashboard.py     # builds models automatically on first launch
```

## 2. Push to GitHub
```bash
git init && git add . && git commit -m "ChurnSense AI v2"
git branch -M main
git remote add origin https://github.com/<you>/churnsense-ai.git
git push -u origin main
```
The repository must be **public** on the free tier (or connect a private one through GitHub access).

## 3. Create the app
1. Go to https://share.streamlit.io and sign in with GitHub
2. **Create app** -> **Deploy a public app from GitHub**
3. Repository `<you>/churnsense-ai`, branch `main`, main file path **`app/dashboard.py`**
4. **Advanced settings** -> Python **3.11**, then paste the secrets (step 4)
5. Click **Deploy**. The first boot installs packages and then trains the models (5-10 minutes total)

## 4. Enable the GenAI layer (optional)
Get a free key at https://console.groq.com, then in **App settings -> Secrets**:
```toml
LLM_PROVIDER = "groq"
LLM_MODEL = "llama-3.1-8b-instant"
GROQ_API_KEY = "gsk_..."
```
Without secrets the app runs in offline mode (template text).

## Troubleshooting
| Symptom | Fix |
|---|---|
| App stuck on "training models" or restarts | The free tier has about 1 GB RAM. Set `tuning.n_trials: 5` in config.yaml, or commit `models/`, `reports/` and `data/processed/` after running `python main.py` locally (remove them from `.gitignore`) |
| Models disappear after a while | Free apps sleep and reset storage. They rebuild on the next visit, or commit the artifacts as above |
| `ModuleNotFoundError: src` | Main file path must be `app/dashboard.py` with the repo root as the project root |
| Dataset download fails | The app falls back to synthetic data automatically |
| Copilot says "No knowledge base yet" | The fast build includes GenAI; check the logs (Manage app -> Logs) for an LLM error |
