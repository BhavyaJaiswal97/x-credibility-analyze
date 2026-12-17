# X Credibility Analyzer

Multimodal credibility, deepfake, and misinformation analysis tool built with FastAPI, Uvicorn, and PyTorch.

## Download & Run Locally

1. **Download the repository** (click **Code -> Download ZIP** on GitHub, or clone via terminal):
   ~~~bash
   git clone https://github.com/BhavyaJaiswal97/x-credibility-analyze.git
   cd x-credibility-analyze
   ~~~

2. **Create a virtual environment and install dependencies:**
   ~~~bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ~~~

3. **Configure environment variables (if needed):**
   Create a `.env` file from `.env.example` and add your API keys (such as NewsAPI).

4. **Start the server:**
   ~~~bash
   uvicorn main:app --reload
   ~~~
   Open the local URL shown in the terminal (typically `http://127.0.0.1:8000`).
