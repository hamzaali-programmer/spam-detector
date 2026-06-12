# SMS Spam Detector

Simple Streamlit app that trains a Naive Bayes model on `sms_spam_dataset.csv` and predicts whether a message is spam.

Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the app locally:

```bash
streamlit run app.py
```

Deploy to GitHub and Streamlit Community Cloud

- Initialize git, commit, and push to a GitHub repo. If you have the `gh` CLI:

```bash
git init
git add .
git commit -m "Initial commit"
gh repo create hamzaali-programmer/spam-detector --public --source=. --remote=origin
git push -u origin main
```

- In Streamlit Community Cloud (https://share.streamlit.io) sign in with GitHub, select the repository `hamzaali-programmer/spam-detector`, and deploy. Set the main file to `app.py`.

If you prefer, I can prepare the local git commit here and give the exact push commands. I cannot push to your GitHub account without your credentials.

Container (Docker) and CI

- A `Dockerfile` is added to containerize the Streamlit app. Build locally:

```bash
docker build -t hamzaali-programmer/spam-detector:latest .
docker run -p 8501:8501 hamzaali-programmer/spam-detector:latest
```

- A GitHub Actions workflow `.github/workflows/docker-publish.yml` builds and pushes the image to GitHub Container Registry (`ghcr.io`) on every push to `main`.

After the workflow runs you will find images at `ghcr.io/hamzaali-programmer/spam-detector` (set the package visibility to public if you want anonymous pulls).


