import os
import json
import sqlite3
import pandas as pd
import streamlit as st
import pdfplumber
import httpx
from datetime import datetime
from pydantic import BaseModel, Field, field_validator
from groq import Groq
from jobspy import scrape_jobs

# -------------------------------------------------------------------
# Compatibility patch for a confirmed upstream jobspy bug:
# scrape_jobs() unconditionally calls scraper_class(proxies=..., ca_cert=...,
# user_agent=...) for every site, but jobspy.bdjobs.BDJobs.__init__() was
# never updated to accept `user_agent`, so every BDJobs search crashes with
# "BDJobs.__init__() got an unexpected keyword argument 'user_agent'".
# This patches the constructor to accept & discard that argument instead.
# Safe no-op if a future jobspy release fixes this upstream.
try:
    import inspect
    from jobspy.bdjobs import BDJobs as _BDJobsScraper

    _bdjobs_original_init = _BDJobsScraper.__init__
    if "user_agent" not in inspect.signature(_bdjobs_original_init).parameters:
        def _bdjobs_patched_init(self, *args, user_agent=None, **kwargs):
            return _bdjobs_original_init(self, *args, **kwargs)
        _BDJobsScraper.__init__ = _bdjobs_patched_init
except Exception:
    pass  # If jobspy's internals change shape entirely, don't block app startup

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
    
def clear_jobs_database():
    """Wipes all saved jobs from the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM jobs")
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

    @field_validator("years_of_experience", mode="before")
    @classmethod
    def coerce_years_of_experience(cls, v):
        # Groq occasionally returns a breakdown object instead of a plain
        # number, e.g. {"total": 4, "work_experience": 4, "education": 0}.
        # Pull the most sensible single value out rather than failing validation.
        if isinstance(v, dict):
            for key in ("total", "years", "work_experience", "value"):
                if key in v and isinstance(v[key], (int, float)):
                    return int(v[key])
            numeric_values = [x for x in v.values() if isinstance(x, (int, float))]
            return int(max(numeric_values)) if numeric_values else 0
        if isinstance(v, str):
            digits = "".join(ch for ch in v if ch.isdigit())
            return int(digits) if digits else 0
        if isinstance(v, float):
            return int(v)
        return v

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
    base_prompt = f"""
    Analyze the following CV text. Extract these fields and return them as a single flat JSON object:
    - candidate_name (string)
    - core_skills (array of strings)
    - years_of_experience (a single plain integer, e.g. 4 — NOT an object or breakdown, just one whole number representing total professional experience)
    - profile_summary (a ~150-word string)

    Example of the exact shape required:
    {{"candidate_name": "Jane Doe", "core_skills": ["Python", "SQL"], "years_of_experience": 4, "profile_summary": "..."}}

    You MUST return output strictly matching that shape. years_of_experience MUST be a bare number, never a nested object.

    CV Text:
    {cv_text}
    """

    last_error = None
    for attempt in range(2):
        prompt = base_prompt
        if attempt == 1:
            prompt += f"\n\nYour previous response was invalid: {last_error}\nReturn ONLY valid JSON matching the exact shape shown above, with years_of_experience as a single integer."

        res = groq_client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        try:
            return CVSummary.model_validate_json(res.choices[0].message.content)
        except Exception as e:
            last_error = e
            continue

    raise last_error

def evaluate_job(cv_data: CVSummary, description: str) -> JobEvaluation:
    prompt = f"""
    You are a strict technical recruiter evaluating job listings for candidate {cv_data.candidate_name}.
    
    FIRST CRITICAL STEP - JOB VERIFICATION:
    Inspect the Job Description text below carefully. 
    If this text is a blog post, news article, product description, company homepage, or general AI article (e.g., discussing ChatGPT, DeepAI, Google AI announcements), IT IS NOT A JOB VACANCY.
    If it is NOT an actual job posting/hiring vacancy, you MUST return:
    - fit_score: 0
    - summary_bullets: ["NOT A JOB POSTING", "Ignored generic web article or blog post", "N/A"]
    - matching_skills: []
    - missing_skills: []
    - recommendation: "SKIP"
    
    Candidate CV Details:
    {cv_data.model_dump_json()}
    
    Job Description Text:
    {description}
    
    If and ONLY IF it IS a legitimate job posting, compute the true fit score (0-100), 3 matching summary bullets, matching skills, missing skills, and recommendation ('APPLY' or 'SKIP').
    
    You MUST return the output strictly in JSON format matching the schema.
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
                try:
                    parsed = parse_cv(raw_text)
                    st.session_state.parsed_cv = parsed
                    st.success(f"Parsed CV for {parsed.candidate_name}")
                except Exception as e:
                    st.error(f"❌ Failed to parse CV after retry: {e}")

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
    col_title, col_btn = st.columns([4, 1])
    with col_title:
        st.subheader("Evaluated Job Applications")
    with col_btn:
        if st.button("🗑️ Clear History", type="primary", use_container_width=True):
            clear_jobs_database()
            st.success("Database cleared!")
            st.rerun()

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
            
            # Step 1: Scrape & Filter
            status_container.write("🔍 Scraping and filtering target portals...")
            scraped_jobs = []
            
            # Step 1: Scrape & Filter
            status_container.write("🔍 Scraping target portals (LinkedIn + BDJobs)...")
            scraped_jobs = []

            for term in kw_list:
                for loc in loc_list:
                    # --- 1. Bulletproof Location Logic for JobSpy ---
                    is_remote_flag = "remote" in loc.lower()

                    valid_jobspy_countries = [
                        "argentina", "australia", "austria", "bahrain", "bangladesh", "belgium",
                        "bulgaria", "brazil", "canada", "chile", "china", "colombia", "costa rica",
                        "croatia", "cyprus", "czech republic", "czechia", "denmark", "ecuador",
                        "egypt", "estonia", "finland", "france", "germany", "greece", "hong kong",
                        "hungary", "india", "indonesia", "ireland", "israel", "italy", "japan",
                        "kuwait", "latvia", "lithuania", "luxembourg", "malaysia", "malta", "mexico",
                        "morocco", "netherlands", "new zealand", "nigeria", "norway", "oman",
                        "pakistan", "panama", "peru", "philippines", "poland", "portugal", "qatar",
                        "romania", "saudi arabia", "singapore", "slovakia", "slovenia", "south africa",
                        "south korea", "spain", "sweden", "switzerland", "taiwan", "thailand",
                        "türkiye", "turkey", "ukraine", "united arab emirates", "uk", "united kingdom",
                        "usa", "us", "united states", "uruguay", "venezuela", "vietnam", "worldwide"
                    ]

                    jobspy_loc = loc.lower().strip()
                    if is_remote_flag or jobspy_loc not in valid_jobspy_countries:
                        jobspy_loc = "worldwide"

                    # --- 2. Scrape LinkedIn ---
                    try:
                        jobs_df = scrape_jobs(
                            site_name=["linkedin"],
                            search_term=term,
                            location=jobspy_loc,
                            is_remote=is_remote_flag,
                            results_wanted=15,
                            linkedin_fetch_description=True  # without this, descriptions come back
                                                              # empty/near-empty, so the evaluator has
                                                              # nothing to judge fit against and defaults
                                                              # to "NOT A JOB POSTING" / 0% every time
                        )

                        raw_count = len(jobs_df) if not jobs_df.empty else 0
                        status_container.write(f"ℹ️ **LinkedIn:** Found {raw_count} raw jobs for '{term}' in {loc}.")

                        if not jobs_df.empty:
                            valid_count = 0

                            def clean(val):
                                return "" if pd.isna(val) else str(val).strip()

                            for _, r in jobs_df.iterrows():
                                url = clean(r.get("job_url", ""))
                                if "linkedin.com" in url.lower():
                                    valid_count += 1
                                    scraped_jobs.append({
                                        "title": clean(r.get("title", "")),
                                        "company": clean(r.get("company", "")),
                                        "location": "Remote" if is_remote_flag else clean(r.get("location", "")),
                                        "job_url": url,
                                        "description": clean(r.get("description", "")),
                                        "source": "linkedin"
                                    })
                            status_container.write(f"  ↳ {valid_count} passed the filter.")
                    except Exception as e:
                        status_container.write(f"⚠️ Error scraping LinkedIn for {term} in {loc}: {e}")

                    # --- 1b. Region detection for market-specific sites ---
                    loc_lower = loc.lower()
                    is_bd_flag = any(k in loc_lower for k in ["dhaka", "bangladesh", "chittagong", "sylhet"])
                    is_uae_flag = any(k in loc_lower for k in ["dubai", "uae", "united arab emirates", "abu dhabi", "sharjah"])

                    # --- 3. Scrape BDJobs natively via JobSpy (Bangladesh-market searches only) ---
                    if is_bd_flag:
                        try:
                            bdjobs_df = scrape_jobs(
                                site_name=["bdjobs"],
                                search_term=term,
                                location=loc,
                                results_wanted=10
                            )

                            raw_count = len(bdjobs_df) if not bdjobs_df.empty else 0
                            status_container.write(f"ℹ️ **BDJobs:** Found {raw_count} raw jobs for '{term}' in {loc}.")

                            if not bdjobs_df.empty:
                                def clean(val):
                                    return "" if pd.isna(val) else str(val).strip()

                                valid_count = 0
                                for _, r in bdjobs_df.iterrows():
                                    url = clean(r.get("job_url", ""))
                                    if url:
                                        valid_count += 1
                                        scraped_jobs.append({
                                            "title": clean(r.get("title", "")),
                                            "company": clean(r.get("company", "")),
                                            "location": clean(r.get("location", "")) or loc,
                                            "job_url": url,
                                            "description": clean(r.get("description", "")),
                                            "source": "bdjobs"
                                        })
                                status_container.write(f"  ↳ {valid_count} passed the filter.")
                        except Exception as e:
                            status_container.write(f"⚠️ Error scraping BDJobs for {term} in {loc}: {e}")

                    # --- 4. Scrape Dubai/UAE market sites (Bayt + Indeed-UAE) ---
                    if is_uae_flag:
                        def clean(val):
                            return "" if pd.isna(val) else str(val).strip()

                        # Bayt: Gulf-region job board, widely used in UAE, search_term only (no country param)
                        try:
                            bayt_df = scrape_jobs(
                                site_name=["bayt"],
                                search_term=term,
                                results_wanted=10
                            )
                            raw_count = len(bayt_df) if not bayt_df.empty else 0
                            status_container.write(f"ℹ️ **Bayt:** Found {raw_count} raw jobs for '{term}'.")

                            if not bayt_df.empty:
                                valid_count = 0
                                for _, r in bayt_df.iterrows():
                                    url = clean(r.get("job_url", ""))
                                    if url:
                                        valid_count += 1
                                        scraped_jobs.append({
                                            "title": clean(r.get("title", "")),
                                            "company": clean(r.get("company", "")),
                                            "location": clean(r.get("location", "")) or "Dubai, UAE",
                                            "job_url": url,
                                            "description": clean(r.get("description", "")),
                                            "source": "bayt"
                                        })
                                status_container.write(f"  ↳ {valid_count} passed the filter.")
                        except Exception as e:
                            status_container.write(f"⚠️ Error scraping Bayt for {term}: {e}")

                        # Indeed UAE: requires country_indeed for the geo-targeted search
                        try:
                            indeed_df = scrape_jobs(
                                site_name=["indeed"],
                                search_term=term,
                                location="Dubai, United Arab Emirates",
                                country_indeed="united arab emirates",
                                results_wanted=10
                            )
                            raw_count = len(indeed_df) if not indeed_df.empty else 0
                            status_container.write(f"ℹ️ **Indeed UAE:** Found {raw_count} raw jobs for '{term}'.")

                            if not indeed_df.empty:
                                valid_count = 0
                                for _, r in indeed_df.iterrows():
                                    url = clean(r.get("job_url", ""))
                                    if url:
                                        valid_count += 1
                                        scraped_jobs.append({
                                            "title": clean(r.get("title", "")),
                                            "company": clean(r.get("company", "")),
                                            "location": clean(r.get("location", "")) or "Dubai, UAE",
                                            "job_url": url,
                                            "description": clean(r.get("description", "")),
                                            "source": "indeed_uae"
                                        })
                                status_container.write(f"  ↳ {valid_count} passed the filter.")
                        except Exception as e:
                            status_container.write(f"⚠️ Error scraping Indeed UAE for {term}: {e}")

            # --- PROTECT THE API: Cap the jobs ---
            MAX_JOBS_TO_EVALUATE = 10

            if len(scraped_jobs) > MAX_JOBS_TO_EVALUATE:
                import random
                random.shuffle(scraped_jobs)
                scraped_jobs = scraped_jobs[:MAX_JOBS_TO_EVALUATE]
                status_container.write(f"🛑 Capped at {len(scraped_jobs)} jobs to prevent Groq API overload.")

            # --- Step 2: Filter Duplicates & Protect API ---
            if not scraped_jobs:
                status_container.error("❌ No jobs were scraped to evaluate.")
                st.stop()

            # Check database for existing job URLs to avoid duplicate evaluations
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute("SELECT job_url FROM jobs")
            existing_urls = set(row[0] for row in cursor.fetchall())
            conn.close()

            # Filter out jobs already evaluated in prior runs
            new_jobs = [j for j in scraped_jobs if j["job_url"] not in existing_urls]
            status_container.write(f"ℹ️ **Filtered:** {len(scraped_jobs) - len(new_jobs)} duplicate jobs already in DB.")

            if not new_jobs:
                status_container.warning("⚠️ All scraped jobs are already in your database! Clear history to re-evaluate.")
                st.stop()

            # Cap maximum jobs to avoid API rate limits
            MAX_JOBS_TO_EVALUATE = 5
            jobs_to_process = new_jobs[:MAX_JOBS_TO_EVALUATE]
            status_container.write(f"⚙️ **Processing {len(jobs_to_process)} new job(s) with Groq AI...**")

            # --- Step 3: AI Evaluation Loop ---
            progress_bar = st.progress(0)
            
            for index, job in enumerate(jobs_to_process):
                status_container.write(f"🤖 Evaluating [{index + 1}/{len(jobs_to_process)}]: *{job['title']}* at *{job['company']}*...")
                
                try:
                    # Run AI evaluation using the real helper defined above
                    eval_result = evaluate_job(
                        cv_data=st.session_state.parsed_cv,
                        description=job["description"]
                    )

                    # Save evaluated result to SQLite via the shared helper
                    # (matches the actual jobs table schema and handles duplicate URLs)
                    save_job_record(
                        job["job_url"],
                        job["title"],
                        job["company"],
                        job["location"],
                        eval_result.fit_score,
                        eval_result.model_dump(),
                        eval_result.recommendation,
                        job["source"]
                    )

                    status_container.write(f"  ✅ Saved: Score {eval_result.fit_score}%")

                    if eval_result.fit_score >= st.session_state.min_score and eval_result.recommendation.upper() == "APPLY":
                        send_telegram_alert(job, eval_result)
                        status_container.write(f"  📨 Alert sent — {eval_result.fit_score}% match!")

                except Exception as e:
                    status_container.error(f"❌ Failed to evaluate *{job['title']}*: {e}")
                
                # Update progress bar
                progress_bar.progress((index + 1) / len(jobs_to_process))

            st.success("🎉 Evaluation batch complete! Refreshing dashboard...")
            st.rerun()

with tab3:
    st.subheader("Candidate Profile Information")
    
    if st.session_state.parsed_cv:
        cv = st.session_state.parsed_cv
        
        # Create an editable form for the profile
        with st.form("edit_profile_form"):
            st.markdown("### Edit Your AI Profile")
            st.caption("Fix any parsing mistakes manually before running the job search.")
            
            new_name = st.text_input("Full Name", value=cv.candidate_name)
            new_exp = st.number_input("Years of Experience", value=cv.years_of_experience, min_value=0, step=1)
            
            # Convert list to comma-separated string for editing
            skills_string = ", ".join(cv.core_skills)
            new_skills = st.text_area("Core Skills (comma-separated)", value=skills_string)
            
            new_summary = st.text_area("Profile Summary", value=cv.profile_summary, height=150)
            
            submit_edits = st.form_submit_button("💾 Save Profile Changes", type="primary")
            
            if submit_edits:
                # Convert the comma-separated string back into a Python list
                updated_skills_list = [s.strip() for s in new_skills.split(",") if s.strip()]
                
                # Overwrite the session state with the manually corrected data
                st.session_state.parsed_cv = CVSummary(
                    candidate_name=new_name,
                    years_of_experience=new_exp,
                    core_skills=updated_skills_list,
                    profile_summary=new_summary
                )
                st.success("✅ Profile updated successfully!")
                st.rerun()
    else:
        st.info("No active candidate profile loaded. Please upload and parse your CV in the sidebar first.")