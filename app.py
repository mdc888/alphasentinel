import os
import ccxt
import yfinance as yf
import pandas as pd
import numpy as np
import gradio as gr
from pypdf import PdfReader
from dotenv import load_dotenv
from pydantic import BaseModel
from openai import OpenAI

# 1. טעינת מפתח ה-API וניקוי רווחים נסתרים
load_dotenv()
api_key = os.environ.get("OPENAI_API_KEY", "").strip()
client = OpenAI(api_key=api_key, timeout=30.0)

# ==========================================
# חלק א': מנוע Multi-Agent למסחר (קריפטו ומניות)
# ==========================================

class AnalystReport(BaseModel):
    sentiment: str
    summary: str

class FinalDecision(BaseModel):
    allow_buy: bool
    risk_score: int
    short_reason: str

def calculate_indicators(closes: list[float]) -> dict:
    series = pd.Series(closes)
    sma_20 = round(series.rolling(window=20).mean().iloc[-1], 2)
    sma_50 = round(series.rolling(window=50).mean().iloc[-1], 2)
    
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    rsi_14 = round(100 - (100 / (1 + rs.iloc[-1])), 2)
    
    return {
        "price": round(closes[-1], 2),
        "rsi": rsi_14,
        "sma_20": sma_20,
        "sma_50": sma_50
    }

def get_asset_technicals(symbol: str) -> tuple[str, dict]:
    if "/" in symbol:
        exchange = ccxt.kraken()
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe="1h", limit=60)
        closes = [candle[4] for candle in ohlcv]
        return "Crypto (1H Chart)", calculate_indicators(closes)
    else:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="3mo", interval="1d")
        if hist.empty or len(hist) < 50:
            raise ValueError(f"לא נמצאו נתונים עבור '{symbol}'.")
        closes = hist["Close"].tolist()
        return "Stock (Daily Chart)", calculate_indicators(closes)

def run_technical_agent(symbol: str, tech: dict) -> AnalystReport:
    prompt = f"Analyze ONLY technicals for {symbol}: Price ${tech['price']}, RSI(14) {tech['rsi']}, SMA20 ${tech['sma_20']}, SMA50 ${tech['sma_50']}. Is it Bullish, Bearish, or Neutral? Give a 2-sentence summary."
    res = client.responses.parse(
        model="gpt-4o-mini",
        input=[{"role": "system", "content": "You are a pure quantitative technical analyst."}, {"role": "user", "content": prompt}],
        text_format=AnalystReport,
    )
    return res.output_parsed

def run_news_agent(symbol: str) -> AnalystReport:
    prompt = f"Search the web for today's breaking news for {symbol}. Based ONLY on news, is sentiment Bullish, Bearish, or Neutral? Give a 2-sentence summary."
    res = client.responses.parse(
        model="gpt-4o-mini",
        tools=[{"type": "web_search_preview"}],
        input=[{"role": "system", "content": "You are a financial news researcher."}, {"role": "user", "content": prompt}],
        text_format=AnalystReport,
    )
    return res.output_parsed

def run_risk_manager_agent(symbol: str, tech_report: AnalystReport, news_report: AnalystReport) -> FinalDecision:
    prompt = f"Review BUY trade for {symbol}.\nTechnical ({tech_report.sentiment}): {tech_report.summary}\nNews ({news_report.sentiment}): {news_report.summary}\nWeigh both and make final ruling."
    res = client.responses.parse(
        model="gpt-4o-mini",
        input=[{"role": "system", "content": "You are the Chief Risk Officer making the final trading decision."}, {"role": "user", "content": prompt}],
        text_format=FinalDecision,
    )
    return res.output_parsed

def analyze_multi_agent(symbol: str):
    try:
        clean_symbol = symbol.strip().upper()
        asset_type, tech = get_asset_technicals(clean_symbol)
        tech_report = run_technical_agent(clean_symbol, tech)
        news_report = run_news_agent(clean_symbol)
        final_decision = run_risk_manager_agent(clean_symbol, tech_report, news_report)

        status_text = "✅ מאושר לקנייה (BUY)" if final_decision.allow_buy else "🛑 חסום לקנייה (HOLD / BLOCK)"
        price_display = f"${tech['price']:,.2f} ({asset_type}) | RSI: {tech['rsi']}"
        return (
            price_display,
            f"[{tech_report.sentiment}] {tech_report.summary}",
            f"[{news_report.sentiment}] {news_report.summary}",
            status_text,
            f"{final_decision.risk_score} / 10",
            final_decision.short_reason
        )
    except Exception as e:
        return "שגיאה", "-", "-", "לא ניתן לבדוק", "-", f"פירוט השגיאה: {str(e)}"

# ==========================================
# חלק ב': מנוע RAG קל משקל לתחקור דוחות ו-PDF
# ==========================================

def analyze_pdf_rag(pdf_file, question: str) -> str:
    if pdf_file is None:
        return "אנא העלה קובץ PDF (למשל דוח רבעוני, תשקיף או Whitepaper) תחילה."
    if not question.strip():
        return "אנא הקלד שאלה."

    try:
        # 1. חילוץ טקסט מה-PDF
        reader = PdfReader(pdf_file.name)
        full_text = ""
        for idx, page in enumerate(reader.pages):
            txt = page.extract_text()
            if txt:
                full_text += f"\n--- Page {idx + 1} ---\n{txt}"

        # 2. חיתוך לפסקאות (Chunking)
        chunks = []
        chunk_size, overlap = 900, 150
        start = 0
        while start < len(full_text):
            chunk = full_text[start:start + chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            start += (chunk_size - overlap)

        if not chunks:
            return "לא הצלחתי לחלץ טקסט קריא מקובץ ה-PDF הזה."

        # הגבלה ל-40 פסקאות ראשונות להגנה על מהירות ועלויות בענן
        chunks = chunks[:40]

        # 3. חישוב Embeddings (וקטורים) דרך OpenAI וחיפוש הפסקאות הרלוונטיות ביותר
        emb_res = client.embeddings.create(
            model="text-embedding-3-small",
            input=chunks + [question]
        )
        vectors = [item.embedding for item in emb_res.data]
        chunk_vectors = np.array(vectors[:-1])
        query_vector = np.array(vectors[-1])

        # חישוב דמיון קוסינוס (Cosine Similarity) לשליפת 3 הפסקאות הקרובות ביותר
        similarities = np.dot(chunk_vectors, query_vector)
        top_indices = np.argsort(similarities)[-3:][::-1]
        best_excerpts = "\n\n".join([chunks[i] for i in top_indices])

        # 4. ניסוח תשובה מבוססת מקור בלבד
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a financial document analyst. Answer STRICTLY based on the provided PDF excerpts. Cite page numbers if visible. Answer in clear Hebrew."},
                {"role": "user", "content": f"PDF Excerpts:\n{best_excerpts}\n\nQuestion: {question}"}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"שגיאה בעיבוד המסמך: {str(e)}"

# ==========================================
# חלק ג': בניית ממשק המשתמש עם 2 לשוניות (Tabs)
# ==========================================

with gr.Blocks(title="AlphaSentinel AI Suite") as demo:
    gr.Markdown("# 🛡️ AlphaSentinel — פלטפורמת AI למחקר פיננסי וניהול סיכונים")
    
    with gr.Tabs():
        # לשונית 1: מערכת המסחר
        with gr.Tab("📊 סינון עסקאות בזמן אמת (Multi-Agent)"):
            gr.Markdown("הזן זוג קריפטו (כמו `BTC/USDT`) או מניה (כמו `NVDA`). 3 סוכנים עצמאיים ישקללו גרף טכני וחדשות חמות.")
            with gr.Row():
                symbol_input = gr.Textbox(label="נכס לבדיקה", value="NVDA")
                analyze_btn = gr.Button("הפעל צוות סוכנים", variant="primary")
            price_out = gr.Textbox(label="נתוני שוק חיים")
            with gr.Row():
                tech_agent_out = gr.Textbox(label="📊 דוח סוכן 1: אנליסט טכני", lines=3)
                news_agent_out = gr.Textbox(label="📰 דוח סוכן 2: חוקר חדשות", lines=3)
            with gr.Row():
                decision_out = gr.Textbox(label="⚖️ החלטת סוכן 3: מנהל סיכונים")
                risk_out = gr.Textbox(label="ציון סיכון")
            reason_out = gr.Textbox(label="סיכום מנהל הסיכונים הראשי", lines=2)

            analyze_btn.click(
                fn=analyze_multi_agent,
                inputs=symbol_input,
                outputs=[price_out, tech_agent_out, news_agent_out, decision_out, risk_out, reason_out]
            )

        # לשונית 2: תחקור מסמכים ו-PDF
        with gr.Tab("📄 תחקור דוחות כספיים ומסמכים (RAG)"):
            gr.Markdown("העלה קובץ **PDF** (דוח רבעוני, תשקיף השקעה, או Whitepaper) ושאל עליו שאלות. המערכת תשיב אך ורק מתוך המסמך.")
            with gr.Row():
                pdf_input = gr.File(label="העלה קובץ PDF", file_types=[".pdf"])
                with gr.Column():
                    pdf_question = gr.Textbox(label="השאלה שלך על המסמך", value="סכם לי את עיקרי המסמך והסיכונים המרכזיים המוזכרים בו.", lines=3)
                    pdf_btn = gr.Button("נתח מסמך עכשיו", variant="primary")
            pdf_answer = gr.Textbox(label="תשובת האנליסט (מבוסס מקור)", lines=7)

            pdf_btn.click(
                fn=analyze_pdf_rag,
                inputs=[pdf_input, pdf_question],
                outputs=pdf_answer
            )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
