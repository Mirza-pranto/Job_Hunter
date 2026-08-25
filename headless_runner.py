import os
import json
import sqlite3
import pandas as pd
import pdfplumber
import httpx
from datetime import datetime
from pydantic import BaseModel, Field
from groq import Groq
from jobspy import scrape_jobs

DB_PATH = "jobs_database.sqlite"
CV_PATH = os.getenv("CV_PATH", "resume.pdf")
MIN_FIT_SCORE = int(os.getenv("MIN_FIT_SCORE", "75"))
SEARCH_KEYWORDS = ["AI Engineer", "Machine Learning", "Data Scientist"]
SEARCH_LOCATIONS = ["Dhaka", "Remote"]

class CVSummary(BaseModel):
    candidate_name: str
    core_skills: list[str]
    years_of_experience: int
    profile_summary: str

class JobEvaluation(BaseModel):
    fit_score: int = Field(alias="match_score")
    summary_bullets: list[str]
    matching_skills: list[str]
    missing_skills: list[str]
    recommendation: str = Field(alias="reason")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_url TEXT UNIQUE,
            title TEXT,
            company TEXT,
            location TEXT,
            fit_score INTEGER,
            summary TEXT,
            recommendation TEXT,
            source TEXT,
            evaluated_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def is_job_processed(job_url: str) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM jobs WHERE job_url = ?", (job_url,))
    res = cursor.fetchone()
    conn.close()
    return res is not None

def save_job_record(job_url, title, company, location, score, summary, rec, source):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO jobs (job_url, title, company, location, fit_score, summary, recommendation, source, evaluated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (job_url, title, company, location, score, json.dumps(summary), rec, source, datetime.now().isoformat()))
        conn.commit()
    except sqlite3.IntegrityError:
        pass
    finally:
        conn.close()

def run_headless_pipeline():
    init_db()
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    # 1. Parse CV
    cv_text = os.environ.get("CV_TEXT")
    try:
        pdf_text = ""
        with pdfplumber.open(CV_PATH) as pdf:
            for p in pdf.pages:
                pdf_text += (p.extract_text() or "") + "\n"
        cv_text = pdf_text
    except FileNotFoundError:
        if not cv_text:
            raise FileNotFoundError(
                f"CV file not found at {CV_PATH} and CV_TEXT is not set"
            ) from None
            
    cv_prompt = (
        f"Analyze CV: {cv_text}\n"
        "Please return the output in JSON format. "
        "Use exactly these JSON keys: candidate_name, core_skills, "
        "years_of_experience, and profile_summary."
    )
    cv_res = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": cv_prompt}],
        response_format={"type": "json_object"},
        max_tokens=4096
    )
    cv_summary = CVSummary.model_validate_json(cv_res.choices[0].message.content)
    
    # 2. Fetch Jobs
    scraped_jobs = []
    for term in SEARCH_KEYWORDS:
        for loc in SEARCH_LOCATIONS:
            try:
                jobs = scrape_jobs(
                    site_name=["indeed", "linkedin"],
                    search_term=term,
                    location=loc,
                    results_wanted=15,
                    hours_old=48,
                    linkedin_fetch_description=True  # without this, LinkedIn rows come back with
                                                      # empty/near-empty descriptions, so the LLM
                                                      # has nothing to evaluate fit against
                )
                jobs = jobs.groupby('site').head(5)
                if not jobs.empty:
                    for _, r in jobs.iterrows():
                        def clean(val):
                            return "" if pd.isna(val) else str(val).strip()

                        scraped_jobs.append({
                            "title": clean(r.get("title", "")),
                            "company": clean(r.get("company", "")),
                            "location": clean(r.get("location", "")),
                            "job_url": clean(r.get("job_url", "")),
                            "description": clean(r.get("description", "")),
                            "source": clean(r.get("site", ""))
                        })
            except Exception as e:
                print(f"Error scraping {term} in {loc}: {e}")

    print(f"Scraped {len(scraped_jobs)} total jobs across all searches.")

    # 3. Evaluate & Alert
    for j in scraped_jobs:
        if not j['job_url'] or is_job_processed(j['job_url']) or len(j['description']) < 50:
            continue
            
        eval_prompt = (
            f"Evaluate fit between Candidate CV: {cv_summary.model_dump_json()} "
            f"and Job: {j['description']}\n"
            "Please return the evaluation in JSON format. "
            "You MUST return exactly these JSON keys: match_score (integer), "
            "reason (string), summary_bullets (list of strings), "
            "matching_skills (list of strings), and missing_skills (list of strings)."
        )
        eval_res = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": eval_prompt}],
            response_format={"type": "json_object"},
            max_tokens=2048
        )
        try:
            fit = JobEvaluation.model_validate_json(eval_res.choices[0].message.content)
        except Exception as e:
            print(f"Warning: skipping job due to invalid AI evaluation: {e}")
            continue
        print(f"[{fit.fit_score}% | {fit.recommendation}] {j['title']} @ {j['company']}")

        save_job_record(j['job_url'], j['title'], j['company'], j['location'], fit.fit_score, fit.model_dump(), fit.recommendation, j['source'])
        
        if fit.fit_score >= MIN_FIT_SCORE and fit.recommendation.upper() == "APPLY":
            msg = (
                f"🎯 *New Job Alert!* ({fit.fit_score}% Match)\n\n"
                f"*Title:* {j['title']}\n*Company:* {j['company']}\n"
                f"👉 [Apply Now]({j['job_url']})"
            )
            httpx.post(
                f"https://api.telegram.org/bot{os.getenv('TELEGRAM_BOT_TOKEN')}/sendMessage",
                json={"chat_id": os.getenv("TELEGRAM_CHAT_ID"), "text": msg, "parse_mode": "Markdown"}
            )

if __name__ == "__main__":
    run_headless_pipeline()