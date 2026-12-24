# 🛡️ AlphaSentinel — Multi-Agent AI Suite for Trading & Financial Research

**AlphaSentinel** is a comprehensive FinTech AI platform combining **Algorithmic Trading Risk Management** and **Document Intelligence (RAG)**.

## 🚀 Key Modules
1. **Multi-Agent Trade Filter:** Evaluates Crypto (`ccxt`) and Stocks (`yfinance`) in real-time using a 3-agent pipeline (Technical Analyst, Live News Researcher, Chief Risk Officer) to output deterministic `Pydantic` trade decisions.
2. **Financial Document RAG:** Allows users to upload financial reports, whitepapers, or contracts (PDF), chunks the text, computes vector embeddings (`text-embedding-3-small`), and answers questions strictly grounded in the source text.

## 🛠️ Tech Stack
- **Backend & AI:** Python, OpenAI API, Pydantic, NumPy (Vector Search), `pypdf`
- **Market Data:** `ccxt`, `yfinance`, `pandas`
- **UI & Deployment:** `Gradio`, hosted 24/7 on Render Cloud

## 💻 Local Setup
1. `git clone https://github.com`
2. `pip install -r requirements.txt`
3. Add `OPENAI_API_KEY=your_key` to a `.env` file.
4. Run `python app.py`
