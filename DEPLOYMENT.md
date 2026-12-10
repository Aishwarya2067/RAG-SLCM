# Deploying RAG-SLCM on Streamlit Community Cloud (free)

## Before you start
- The code is on GitHub (see the repo steps in README). The repo can be private, but then you must let Streamlit access it when asked.
- `.env` and `.streamlit/secrets.toml` are **not** in the repo (`.gitignore` blocks them). Confirm with `git status`.
- You have a Gemini API key from https://aistudio.google.com/apikey

## Steps
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, choose your repository, branch `main`, and main file `app.py`.
3. Open **Advanced settings**:
   - **Python version:** pick 3.12 or 3.13.
   - **Secrets:** paste this (with your real values):
     ```
     GEMINI_API_KEY = "your_key_here"
     APP_PASSWORD = "choose_a_password"
     ```
4. Click **Deploy**. The first build installs PyTorch and takes several minutes.
5. Open the app, enter the password, upload a PDF, and test each page.

## Protect your key
Everyone who can open the link uses **your** Gemini quota. `APP_PASSWORD` makes the app ask for a password first. Share the password only with your team and examiners. Don't paste real keys into code, README or screenshots. If a key leaks, delete it in Google AI Studio and create a new one.

## If the build fails or the app crashes with "out of memory"
PyTorch and the embedding model are the heavy part. Switch to the light setup:
1. Replace the contents of `requirements.txt` with the contents of `requirements-light.txt`.
2. Commit and push. The app redeploys.

The app still works. It uses keyword search instead of semantic search, so it can miss questions worded differently from the slides.

## Updating the app
Push to `main`. Streamlit redeploys automatically. Edit secrets under **Manage app -> Settings -> Secrets**.

## Good to know
- Each visitor's uploaded PDFs live only in their own session and are gone when it ends.
- If the app is idle for a while the host may put it to sleep. The first visit afterwards takes a moment to wake it.
- Gemini may answer "high demand" (503). The app retries automatically and tries a backup model before showing an error.

## Other hosts
The app is a standard Python program started with `python -m streamlit run app.py`. Any host that runs Python and lets you set `GEMINI_API_KEY` as an environment variable (for example Render or Hugging Face Spaces) will also work, but those need their own setup, which isn't included here.
