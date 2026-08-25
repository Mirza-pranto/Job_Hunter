import os
import json
import sqlite3
import pandas as pd
import pdfplumber
import httpx
import random
import concurrent.futures
from datetime import datetime
from pydantic import BaseModel, Field
from openai import OpenAI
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
    
    # Setup our pool of free AI clients using the OpenAI universal format
    AI_PROVIDERS = [
        {
            "name": "Groq",
            "client": OpenAI(
                api_key=os.getenv("GROQ_API_KEY"), 
                base_url="https://api.groq.com/openai/v1"
            ) if os.getenv("GROQ_API_KEY") else None,
            "model": "llama-3.1-8b-instant"
        },
        {
            "name": "Gemini",
            "client": OpenAI(
                api_key=os.getenv("GEMINI_API_KEY"), 
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
            ) if os.getenv("GEMINI_API_KEY") else None,
            "model": "gemini-1.5-flash"
        }
    ]
    
    # Remove any providers where the user forgot to supply an API key
    active_providers = [p for p in AI_PROVIDERS if p["client"] is not None]
    if not active_providers:
        raise ValueError("No AI APIs configured! Please set GROQ_API_KEY or GEMINI_API_KEY in your environment.")

    # A helper function that tries our APIs one by one until one succeeds
    def get_ai_json_response(prompt, max_tokens=2048):
        for provider in active_providers:
            try:
                res = provider["client"].chat.completions.create(
                    model=provider["model"],
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    max_tokens=max_tokens
                )
                return res.choices[0].message.content, provider["name"]
            except Exception as e:
                print(f"⚠️ {provider['name']} failed ({str(e)[:40]}...). Switching to next API.")
                continue
        raise Exception("All AI APIs failed!")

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
            raise FileNotFoundError(f"CV file not found at {CV_PATH} and CV_TEXT is not set") from None
            
    cv_prompt = (
        f"Analyze CV: {cv_text}\n"
        "Please return the output in JSON format. "
        "Use exactly these JSON keys: candidate_name, core_skills, "
        "years_of_experience, and profile_summary."
    )
    
    # Send CV to whichever API is ready
    cv_json_str, cv_provider = get_ai_json_response(cv_prompt, max_tokens=4096)
    cv_summary = CVSummary.model_validate_json(cv_json_str)
    print(f"📄 CV successfully parsed using {cv_provider}.")
    
    # 2. Fetch Jobs
    scraped_jobs = []
    for term in SEARCH_KEYWORDS:
        for loc in SEARCH_LOCATIONS:
            try:
                jobs = scrape_jobs(
                    site_name=["indeed", "linkedin", "bdjobs"],
                    search_term=term,
                    location=loc,
                    results_wanted=15,
                    hours_old=48,
                    linkedin_fetch_description=True
                )
                
                # Take top 5 from each site per search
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

    print(f"🔍 Scraped {len(scraped_jobs)} total jobs across all searches.")

    # 3. Filter for NEW jobs only
    new_jobs = []
    for j in scraped_jobs:
        if j['job_url'] and len(j['description']) >= 50 and not is_job_processed(j['job_url']):
            new_jobs.append(j)

    print(f"🧹 Filtered: {len(scraped_jobs) - len(new_jobs)} duplicate/invalid jobs. {len(new_jobs)} new jobs to evaluate.")

    # Shuffle to mix platforms and take top 15 (We can afford more now with 2 APIs!)
    random.shuffle(new_jobs)
    jobs_to_evaluate = new_jobs[:15]

    # Worker function for concurrent evaluation
    def evaluate_job(j):
        eval_prompt = (
            f"Evaluate fit between Candidate CV: {cv_summary.model_dump_json()} "
            f"and Job: {j['description']}\n"
            "Please return the evaluation in JSON format. "
            "You MUST return exactly these JSON keys: match_score (integer), "
            "reason (string), summary_bullets (list of strings), "
            "matching_skills (list of strings), and missing_skills (list of strings)."
        )
        try:
            # Use our fallback function for every single job evaluation
            eval_json_str, provider_used = get_ai_json_response(eval_prompt, 2048)
            fit = JobEvaluation.model_validate_json(eval_json_str)
            return j, fit, provider_used
        except Exception as e:
            print(f"Warning: skipping job due to invalid AI evaluation: {e}")
            return j, None, None

    # 4. Evaluate Concurrently
    results = []
    if jobs_to_evaluate:
        print(f"⚙️ Processing {len(jobs_to_evaluate)} jobs concurrently...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            future_to_job = {executor.submit(evaluate_job, j): j for j in jobs_to_evaluate}
            for future in concurrent.futures.as_completed(future_to_job):
                results.append(future.result())

    # 5. Save and Send Alerts
    for j, fit, provider_used in results:
        if not fit:
            continue
            
        print(f"✅ Saved: Score {fit.fit_score}% - {j['title']} @ {j['company']} (via {provider_used})")
        
        save_job_record(j['job_url'], j['title'], j['company'], j['location'], fit.fit_score, fit.model_dump(), fit.recommendation, j['source'])
        
        if fit.fit_score >= MIN_FIT_SCORE:
            msg = (
                f"🎯 *New Job Alert!* ({fit.fit_score}% Match)\n\n"
                f"*Title:* {j['title']}\n*Company:* {j['company']}\n"
                f"*Source:* {j['source'].capitalize()}\n"
                f"*AI Match:* Evaluated via {provider_used}\n"
                f"👉 [Apply Now]({j['job_url']})"
            )
            try:
                httpx.post(
                    f"https://api.telegram.org/bot{os.getenv('TELEGRAM_BOT_TOKEN')}/sendMessage",
                    json={"chat_id": os.getenv("TELEGRAM_CHAT_ID"), "text": msg, "parse_mode": "Markdown"}
                )
                print(f"📨 Alert sent — {fit.fit_score}% match!")
            except Exception as e:
                print(f"Failed to send telegram alert: {e}")

if __name__ == "__main__":
    run_headless_pipeline()