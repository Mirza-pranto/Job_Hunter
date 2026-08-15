import os
import json
import sqlite3
import pandas as pd
import streamlit as st
import pdfplumber
import httpx
from datetime import datetime
from pydantic import BaseModel, Field
from groq import Groq
from jobspy import scrape_jobs
from duckduckgo_search import DDGS

# -------------------------------------------------------------------
# 1. Page Configuration & Setup
# -------------------------------------------------------------------
st.set_page_config(
    page_title="AI Job Hunter Agent",
    page_icon="🎯",
    layout="wide"
)

DB_PATH = "jobs_database.sqlite"

# -------------------------------------------------------------------
# 2. API Credentials & Environment Check
# -------------------------------------------------------------------
groq_api_key = st.secrets.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
telegram_token = st.secrets.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
telegram_chat_id = st.secrets.get("TELEGRAM_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID")

if not groq_api_key:
    st.error("⚠️ GROQ_API_KEY missing! Add it to `.streamlit/secrets.toml` or environment variables.")
    st.stop()

groq_client = Groq(api_key=groq_api_key)

# -------------------------------------------------------------------
# 3. Database Layer (SQLite / Persistence)
# -------------------------------------------------------------------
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

init_db()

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

def get_all_jobs_df():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM jobs ORDER BY evaluated_at DESC", conn)
    conn.close()
    return df

# -------------------------------------------------------------------
# 4. Schemas & Core Modules (Parser & Evaluator)
# -------------------------------------------------------------------
class CVSummary(BaseModel):
    candidate_name: str
    core_skills: list[str] = Field(description="Top skills extracted from CV")
    years_of_experience: int
    profile_summary: str = Field(description="150-word profile summary")

class JobEvaluation(BaseModel):
    fit_score: int
    summary_bullets: list[str]
    matching_skills: list[str]
    missing_skills: list[str]
    recommendation: str

def extract_pdf_text(file_bytes) -> str:
    text = ""
    with pdfplumber.open(file_bytes) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    return text.strip()

def parse_cv(cv_text: str) -> CVSummary:
    prompt = f"""
    Analyze the following CV text. Extract candidate_name, core_skills, years_of_experience, and a 150-word profile_summary.
    CV Text:
    {cv_text}
    """
    res = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1
    )
    return CVSummary.model_validate_json(res.choices[0].message.content)

def evaluate_job(cv_data: CVSummary, description: str) -> JobEvaluation:
    prompt = f"""
    Evaluate candidate suitability for this job.
    Candidate CV: {cv_data.model_dump_json()}
    Job Description: {description}
    
    Return output matching JSON schema with fit_score (0-100), summary_bullets (3 points), matching_skills, missing_skills, recommendation ('APPLY' or 'SKIP').
    """
    res = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.1
    )
    return JobEvaluation.model_validate_json(res.choices[0].message.content)

def send_telegram_alert(job_dict: dict, eval_res: JobEvaluation):
    if not telegram_token or not telegram_chat_id:
        return
    msg = (
        f"🎯 *New Job Alert!* ({eval_res.fit_score}% Match)\n\n"
        f"*Title:* {job_dict['title']}\n"
        f"*Company:* {job_dict['company']}\n"
        f"*Location:* {job_dict['location']}\n\n"
        f"*Highlights:*\n"
        f"• {eval_res.summary_bullets[0]}\n"
        f"• {eval_res.summary_bullets[1]}\n"
        f"• {eval_res.summary_bullets[2]}\n\n"
        f"👉 [Apply Now]({job_dict['job_url']})"
    )
    try:
        httpx.post(
            f"https://api.telegram.org/bot{telegram_token}/sendMessage",
            json={"chat_id": telegram_chat_id, "text": msg, "parse_mode": "Markdown"}
        )
    except Exception as e:
        st.warning(f"Failed to dispatch Telegram alert: {e}")

# -------------------------------------------------------------------
# 5. Session State Initialization
# -------------------------------------------------------------------
if "parsed_cv" not in st.session_state:
    st.session_state.parsed_cv = None
if "search_keywords" not in st.session_state:
    st.session_state.search_keywords = "AI Engineer, Machine Learning, Data Scientist"
if "search_locations" not in st.session_state:
    st.session_state.search_locations = "Dhaka, Remote"
if "min_score" not in st.session_state:
    st.session_state.min_score = 75

# -------------------------------------------------------------------
# 6. Sidebar (CV Upload & Configurations)
# -------------------------------------------------------------------
with st.sidebar:
    st.title("🎯 Job Hunter Settings")
    
    st.subheader("1. Upload Candidate CV")
    uploaded_cv = st.file_uploader("Upload PDF CV", type=["pdf"])
    
    if uploaded_cv:
        if st.button("⚡ Process & Parse CV", use_container_width=True):
            with st.spinner("Extracting text and running Groq parsing..."):
                raw_text = extract_pdf_text(uploaded_cv)
                parsed = parse_cv(raw_text)
                st.session_state.parsed_cv = parsed
                st.success(f"Parsed CV for {parsed.candidate_name}")

    if st.session_state.parsed_cv:
        st.success(f"👤 **Active Candidate:** {st.session_state.parsed_cv.candidate_name}")
        st.caption(f"Years Exp: {st.session_state.parsed_cv.years_of_experience}")
    else:
        st.warning("⚠️ No parsed CV loaded. Upload a PDF CV above.")

    st.divider()
    st.subheader("2. Search Parameters")
    st.session_state.search_keywords = st.text_input("Keywords (comma separated)", st.session_state.search_keywords)
    st.session_state.search_locations = st.text_input("Locations (comma separated)", st.session_state.search_locations)
    st.session_state.min_score = st.slider("Min Alert Fit Score (%)", 50, 95, st.session_state.min_score)

    st.divider()
    st.subheader("3. System Status")
    st.markdown(f"**Groq API Key:** {'✅ Active' if groq_api_key else '❌ Missing'}")
    st.markdown(f"**Telegram Bot:** {'✅ Configured' if telegram_token and telegram_chat_id else '⚠️ Optional/Unconfigured'}")

# -------------------------------------------------------------------
# 7. Main Dashboard Interface
# -------------------------------------------------------------------
st.title("⚡ Autonomous Personal AI Job Agent")
st.caption("Scrapes job portals, matches listings against your CV using Groq Llama 3.3, and dispatches alerts.")

tab1, tab2, tab3 = st.tabs(["📊 Job Matches & History", "🚀 Run Job Scraper", "👤 Candidate Profile"])

with tab1:
    st.subheader("Evaluated Job Applications")
    df = get_all_jobs_df()
    
    if not df.empty:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Jobs Processed", len(df))
        col2.metric("High Match Jobs (>75%)", len(df[df['fit_score'] >= 75]))
        col3.metric("Recommended to Apply", len(df[df['recommendation'] == 'APPLY']))
        
        st.divider()
        
        # Display Table
        st.dataframe(
            df[['title', 'company', 'location', 'fit_score', 'recommendation', 'source', 'evaluated_at']],
            use_container_width=True,
            hide_index=True
        )
        
        # Expanders for detailed breakdown
        st.subheader("Job Match Breakdown")
        for idx, row in df.iterrows():
            with st.expander(f"[{row['fit_score']}% Match] {row['title']} at {row['company']} ({row['recommendation']})"):
                st.markdown(f"**Source:** {row['source']} | **Location:** {row['location']}")
                st.markdown(f"**URL:** [Apply Here]({row['job_url']})")
                
                if row['summary']:
                    try:
                        summary_data = json.loads(row['summary'])
                        st.markdown("**Match Highlights:**")
                        for bullet in summary_data.get('summary_bullets', []):
                            st.markdown(f"- {bullet}")
                    except Exception:
                        st.write(row['summary'])
    else:
        st.info("No evaluated jobs found in the database. Run the job scraper to begin.")

with tab2:
    st.subheader("Manual Execution Trigger")
    st.markdown("Fetch fresh listings from LinkedIn and Bdjobs, evaluate fit scores, and trigger Telegram alerts.")
    
    if not st.session_state.parsed_cv:
        st.warning("⚠️ Please upload and parse your CV in the sidebar before starting the search engine.")
    else:
        if st.button("🚀 Trigger Job Fetching & Evaluation", type="primary", use_container_width=True):
            kw_list = [k.strip() for k in st.session_state.search_keywords.split(",")]
            loc_list = [l.strip() for l in st.session_state.search_locations.split(",")]
            
            status_container = st.status("Running Job Search Pipeline...", expanded=True)
            
            # Step 1: Scrape
            status_container.write("🔍 Scraping target portals (LinkedIn & Bdjobs)...")
            scraped_jobs = []
            for term in kw_list:
                for loc in loc_list:
                    try:
                        jobs_df = scrape_jobs(
                            site_name=["linkedin", "bdjobs"],
                            search_term=term,
                            location=loc,
                            results_wanted=10,
                            hours_old=48
                        )
                        if not jobs_df.empty:
                            for _, r in jobs_df.iterrows():
                                scraped_jobs.append({
                                    "title": str(r.get("title", "")),
                                    "company": str(r.get("company", "")),
                                    "location": str(r.get("location", "")),
                                    "job_url": str(r.get("job_url", "")),
                                    "description": str(r.get("description", "")),
                                    "source": str(r.get("site", ""))
                                })
                    except Exception as e:
                        status_container.write(f"⚠️ Error scraping {term} in {loc}: {e}")
            
            status_container.write(f"✅ Found {len(scraped_jobs)} candidate listings.")
            
            # Step 2: Deduplicate & Evaluate
            status_container.write("🤖 Evaluating fit scores via Groq Llama 3.3...")
            eval_count = 0
            alert_count = 0
            
            for job in scraped_jobs:
                if not job['job_url'] or is_job_processed(job['job_url']):
                    continue
                if len(job['description']) < 50:
                    continue
                
                status_container.write(f"Evaluating: **{job['title']}** at **{job['company']}**")
                try:
                    eval_res = evaluate_job(st.session_state.parsed_cv, job['description'])
                    eval_count += 1
                    
                    # Save DB
                    save_job_record(
                        job['job_url'], job['title'], job['company'], job['location'],
                        eval_res.fit_score, eval_res.model_dump(), eval_res.recommendation, job['source']
                    )
                    
                    # Alert check
                    if eval_res.fit_score >= st.session_state.min_score and eval_res.recommendation.upper() == "APPLY":
                        send_telegram_alert(job, eval_res)
                        alert_count += 1
                except Exception as e:
                    status_container.write(f"❌ Error evaluating {job['title']}: {e}")
            
            status_container.update(label=f"Pipeline Complete! Evaluated: {eval_count} | Alerts Sent: {alert_count}", state="complete")
            st.rerun()

with tab3:
    st.subheader("Candidate Profile Information")
    if st.session_state.parsed_cv:
        cv = st.session_state.parsed_cv
        st.markdown(f"### Name: {cv.candidate_name}")
        st.markdown(f"**Experience:** {cv.years_of_experience} years")
        st.markdown("**Profile Summary:**")
        st.info(cv.profile_summary)
        
        st.markdown("**Core Extracted Skills:**")
        st.write(", ".join(f"`{s}`" for s in cv.core_skills))
    else:
        st.info("No active candidate profile loaded.")