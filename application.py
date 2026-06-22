# app.py — AI Resume Suite
# Four tools in one Streamlit app:
#   1. Resume Checker (score + feedback)
#   2. Cover Letter Generator
#   3. Resume Matcher & Scorer (vs JD)
#   4. Career Coach Chatbot

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

# ─────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Suite",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0f172a;
    padding-top: 1.5rem;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Tool buttons in sidebar */
div[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background: transparent;
    border: 1px solid #334155;
    color: #e2e8f0 !important;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    font-size: 0.95rem;
    text-align: left;
    margin-bottom: 0.4rem;
    transition: background 0.2s, border-color 0.2s;
}
div[data-testid="stSidebar"] .stButton > button:hover {
    background: #1e293b;
    border-color: #6366f1;
}
div[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #6366f1;
    border-color: #6366f1;
    color: #fff !important;
}

/* ── Main area ── */
.main-header {
    padding: 2rem 0 0.5rem 0;
    border-bottom: 2px solid #6366f1;
    margin-bottom: 1.5rem;
}
.main-header h1 {
    font-size: 2rem;
    font-weight: 700;
    color: #1e293b;
    margin: 0;
}
.main-header p {
    color: #64748b;
    margin: 0.25rem 0 0 0;
    font-size: 1rem;
}
.tool-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

/* Primary action button */
section.main .stButton > button[kind="primary"] {
    background: #6366f1;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    font-weight: 600;
    color: #fff;
}
section.main .stButton > button[kind="primary"]:hover {
    background: #4f46e5;
}

/* Download button */
section.main .stDownloadButton > button {
    border: 1px solid #6366f1;
    color: #6366f1;
    border-radius: 8px;
    background: transparent;
}

/* Welcome hero */
.hero {
    text-align: center;
    padding: 4rem 2rem;
    color: #334155;
}
.hero h2 { font-size: 2.4rem; font-weight: 700; color: #1e293b; }
.hero p  { font-size: 1.1rem; color: #64748b; max-width: 560px; margin: 0.75rem auto 0; }
.hero-chips {
    display: flex;
    gap: 0.75rem;
    justify-content: center;
    flex-wrap: wrap;
    margin-top: 2rem;
}
.hero-chip {
    background: #ede9fe;
    color: #4f46e5;
    border-radius: 999px;
    padding: 0.4rem 1.1rem;
    font-size: 0.9rem;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# API KEY
# ─────────────────────────────────────────────
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    st.error("⚠️  GOOGLE_API_KEY not found. Set it as an environment variable and restart.")
    st.stop()
os.environ["GOOGLE_API_KEY"] = google_api_key

# ─────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_llm(temperature=0.3, max_tokens=2000):
    return GoogleGenerativeAI(
        model="gemini-3-flash-preview",
        api_key=google_api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "active_tool" not in st.session_state:
    st.session_state.active_tool = "home"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "resume_context" not in st.session_state:
    st.session_state.resume_context = None
# Persist PDF bytes across reruns for tools that need both PDF + text input
if "cl_pdf_bytes" not in st.session_state:
    st.session_state.cl_pdf_bytes = None      # Cover Letter tool
if "cl_pdf_name" not in st.session_state:
    st.session_state.cl_pdf_name = None
if "scorer_pdf_bytes" not in st.session_state:
    st.session_state.scorer_pdf_bytes = None  # Resume Scorer tool
if "scorer_pdf_name" not in st.session_state:
    st.session_state.scorer_pdf_name = None

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def extract_pdf_text(uploaded_file) -> str:
    """Save upload to a temp file, extract text, clean up."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    os.unlink(tmp_path)
    return "\n\n".join(doc.page_content for doc in docs)

def set_tool(name: str):
    st.session_state.active_tool = name

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 AI Resume Suite")
    st.markdown("---")

    tools = [
        ("🏠", "home",           "Home"),
        ("✅", "resume_checker", "Resume Checker"),
        ("✉️", "cover_letter",   "Cover Letter Generator"),
        ("🎯", "resume_scorer",  "Resume Matcher & Scorer"),
        ("💬", "career_coach",   "Career Coach Chatbot"),
    ]

    for icon, key, label in tools:
        is_active = st.session_state.active_tool == key
        btn_type = "primary" if is_active else "secondary"
        if st.button(f"{icon}  {label}", key=f"nav_{key}", type=btn_type):
            set_tool(key)
            # Reset chat on tool switch (except career coach)
            if key != "career_coach":
                st.session_state.chat_history = []
                st.session_state.resume_context = None
            # Clear persisted PDF bytes when switching tools
            if key != "cover_letter":
                st.session_state.cl_pdf_bytes = None
                st.session_state.cl_pdf_name  = None
            if key != "resume_scorer":
                st.session_state.scorer_pdf_bytes = None
                st.session_state.scorer_pdf_name  = None
            st.rerun()

    st.markdown("---")
    st.caption("Powered by Google Gemini + LangChain")

# ─────────────────────────────────────────────
# ── TOOL: HOME ────────────────────────────────
# ─────────────────────────────────────────────
if st.session_state.active_tool == "home":
    st.markdown("""
    <div class="hero">
        <h2>Your AI-Powered Resume Suite</h2>
        <p>Four smart tools to help you land your next role — all in one place.</p>
        <div class="hero-chips">
            <span class="hero-chip">✅ Resume Checker</span>
            <span class="hero-chip">✉️ Cover Letter Generator</span>
            <span class="hero-chip">🎯 Resume Scorer</span>
            <span class="hero-chip">💬 Career Coach</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        with st.container():
            st.markdown("### ✅ Resume Checker")
            st.write("Upload your resume and get a score out of 100 with detailed strengths, weaknesses, skill gaps, and suggested career steps.")
            if st.button("Open Resume Checker →", key="home_checker"):
                set_tool("resume_checker"); st.rerun()

        with st.container():
            st.markdown("### 🎯 Resume Matcher & Scorer")
            st.write("Paste a job description and upload your resume. Get an ATS compatibility score, keyword gap analysis, and actionable improvements.")
            if st.button("Open Resume Scorer →", key="home_scorer"):
                set_tool("resume_scorer"); st.rerun()

    with col2:
        with st.container():
            st.markdown("### ✉️ Cover Letter Generator")
            st.write("Paste a job description, upload your resume, and get a tailored 200–250 word cover letter you can download instantly.")
            if st.button("Open Cover Letter Generator →", key="home_cover"):
                set_tool("cover_letter"); st.rerun()

        with st.container():
            st.markdown("### 💬 Career Coach Chatbot")
            st.write("Upload your resume once and have an ongoing conversation with an AI career coach about roles, skill gaps, interview prep, and more.")
            if st.button("Open Career Coach →", key="home_coach"):
                set_tool("career_coach"); st.rerun()

# ─────────────────────────────────────────────
# ── TOOL 1: RESUME CHECKER ───────────────────
# ─────────────────────────────────────────────
elif st.session_state.active_tool == "resume_checker":
    st.markdown('<div class="main-header"><h1>✅ Resume Checker</h1><p>Get a detailed score and actionable feedback on your resume.</p></div>', unsafe_allow_html=True)

    EVAL_PROMPT = PromptTemplate.from_template("""
You are an advanced resume evaluation assistant.
Analyze the provided resume text and score it out of 100 based on:
- Clarity, Relevance, Format, Comprehensiveness, Keywords / ATS compatibility

Your response MUST follow this exact structure:

1. **Score**: X/100

2. **Strengths**
• Point one
• Point two
• Point three (minimum 3)

3. **Weaknesses / Areas for Improvement**
• Point one
• Point two
• Point three (minimum 3)

4. **Skills Explicitly Mentioned**
• Skill 1
• Skill 2

5. **Recommended Additional Skills**
• Suggestion 1
• Suggestion 2
• Suggestion 3

6. **Suggested Next Career Steps / Roles**
• Realistic next role 1
• Realistic next role 2
• Longer-term direction (optional)

Be specific, honest, constructive, and professional.

Resume text:
{context}
""")

    uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"], key="checker_pdf")
    evaluate_btn = st.button("Evaluate Resume", type="primary", disabled=not uploaded_file)

    if evaluate_btn and uploaded_file:
        with st.spinner("Reading PDF and evaluating…"):
            try:
                context = extract_pdf_text(uploaded_file)
                if not context.strip():
                    st.error("No readable text found in the PDF.")
                    st.stop()
                llm = get_llm(temperature=0.1, max_tokens=2000)
                chain = EVAL_PROMPT | llm
                response = chain.invoke({"context": context})
                output = response.content if hasattr(response, "content") else str(response)
                st.subheader("Evaluation Result")
                st.markdown(output)
            except Exception as e:
                st.error("An error occurred during evaluation.")
                st.exception(e)

# ─────────────────────────────────────────────
# ── TOOL 2: COVER LETTER GENERATOR ───────────
# ─────────────────────────────────────────────
elif st.session_state.active_tool == "cover_letter":
    st.markdown('<div class="main-header"><h1>✉️ Cover Letter Generator</h1><p>Tailored cover letters in seconds — just paste the JD and upload your resume.</p></div>', unsafe_allow_html=True)

    COVER_PROMPT = PromptTemplate.from_template("""
Write a professional cover letter. Length: 200–250 words.

Requirements:
- Tailor specifically to the job description.
- Emphasize relevant skills and achievements.
- Use evidence from the resume only. Do not fabricate.
- Show enthusiasm.

Format: Header → Opening paragraph → 1–2 body paragraphs → Closing paragraph

Job Description:
{job_description}

Candidate Resume:
{resume_text}

Do not invent any experience, skills, or facts not found in the resume.
""")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Job Description")
        job_desc = st.text_area("Paste the full job description", height=320, key="cl_jd")
    with col2:
        st.subheader("Your Resume")
        uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], key="cl_pdf")
        # Persist bytes so the file survives reruns triggered by typing in the text area
        if uploaded_file is not None:
            st.session_state.cl_pdf_bytes = uploaded_file.getvalue()
            st.session_state.cl_pdf_name  = uploaded_file.name
        if st.session_state.cl_pdf_bytes is not None and uploaded_file is None:
            st.info(f"📎 Using previously uploaded: **{st.session_state.cl_pdf_name}**")

    pdf_ready = st.session_state.cl_pdf_bytes is not None
    generate_btn = st.button(
        "Generate Cover Letter", type="primary",
        disabled=not (pdf_ready and job_desc.strip())
    )

    if generate_btn:
        with st.spinner("Extracting resume text…"):
            try:
                import io
                fake_file = io.BytesIO(st.session_state.cl_pdf_bytes)
                fake_file.getvalue = lambda: st.session_state.cl_pdf_bytes
                resume_text = extract_pdf_text(fake_file)
            except Exception as e:
                st.error(f"Could not read PDF: {e}"); st.stop()

        with st.spinner("Writing your cover letter…"):
            try:
                llm = get_llm(temperature=0.3, max_tokens=1500)
                chain = COVER_PROMPT | llm
                response_container = st.empty()
                full_response = ""
                for chunk in chain.stream({"job_description": job_desc, "resume_text": resume_text}):
                    content = chunk.content if hasattr(chunk, "content") else str(chunk)
                    full_response += content
                    response_container.markdown(full_response + "▌")
                response_container.markdown(full_response)
                st.success("Cover letter ready!")
                st.download_button(
                    label="⬇ Download as Markdown",
                    data=full_response,
                    file_name="Cover_Letter.md",
                    mime="text/markdown",
                )
            except Exception as e:
                st.error(f"Generation failed: {e}")

# ─────────────────────────────────────────────
# ── TOOL 3: RESUME MATCHER & SCORER ──────────
# ─────────────────────────────────────────────
elif st.session_state.active_tool == "resume_scorer":
    st.markdown('<div class="main-header"><h1>🎯 Resume Matcher & Scorer</h1><p>See exactly how your resume stacks up against a job description.</p></div>', unsafe_allow_html=True)

    SCORER_PROMPT = """
You are an expert resume scorer and ATS optimization specialist.

Task: Analyze how well the candidate's resume matches the job description.

Job Description:
{job_description}

Candidate's Resume:
{context}

Produce the analysis using exactly the following structure:

Score: [integer]/100
Overall Match: [integer]%

Keywords matched:
• [keywords from JD that appear in the resume]

Missing keywords:
• [important keywords from JD absent from the resume]

Readability Score: [integer]/100
ATS Compatibility Score: [integer]/100

2-liner summary:
[One sentence: overall fit]
[One sentence: biggest weakness]

Skill gap analysis:
• [4–8 bullets: "Missing/weak: X → needed because Y"]

Overall improvement suggestions:
• [Prioritized actionable bullets including formatting/ATS tips]

Industry specific feedback:
• [2–5 bullets tailored to this industry/function]

Be honest, direct, and constructive. If the match is poor, say so clearly.
"""

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Job Description")
        job_description = st.text_area("Paste the full job description", height=320, placeholder="Responsibilities...\nRequirements...\nSkills...", key="scorer_jd")
    with col2:
        st.subheader("Your Resume")
        uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"], key="scorer_pdf")
        # Persist bytes so the file survives reruns triggered by typing in the text area
        if uploaded_file is not None:
            st.session_state.scorer_pdf_bytes = uploaded_file.getvalue()
            st.session_state.scorer_pdf_name  = uploaded_file.name
        if st.session_state.scorer_pdf_bytes is not None and uploaded_file is None:
            st.info(f"📎 Using previously uploaded: **{st.session_state.scorer_pdf_name}**")
        elif uploaded_file is not None:
            st.success("Resume uploaded ✓")

    pdf_ready = st.session_state.scorer_pdf_bytes is not None
    analyze_btn = st.button(
        "Analyze Resume Match", type="primary",
        disabled=not (pdf_ready and job_description.strip())
    )

    if analyze_btn:
        with st.spinner("Extracting resume text…"):
            try:
                import io
                fake_file = io.BytesIO(st.session_state.scorer_pdf_bytes)
                fake_file.getvalue = lambda: st.session_state.scorer_pdf_bytes
                context = extract_pdf_text(fake_file)
                if not context.strip():
                    st.error("No readable text found in the PDF."); st.stop()
            except Exception as e:
                st.error(f"Could not read the PDF: {e}"); st.stop()

        with st.spinner("Running match analysis…"):
            try:
                prompt = SCORER_PROMPT.format(
                    job_description=job_description.strip(),
                    context=context.strip()
                )
                llm = get_llm(temperature=0.2, max_tokens=2200)
                response = llm.invoke(prompt)
                analysis = response.content if hasattr(response, "content") else str(response)
                st.subheader("📊 Resume Analysis Result")
                st.markdown(analysis)
            except Exception as e:
                st.error(f"API error: {e}")
                if "rate limit" in str(e).lower():
                    st.warning("Rate limit reached – please wait a few minutes and try again.")

# ─────────────────────────────────────────────
# ── TOOL 4: CAREER COACH CHATBOT ─────────────
# ─────────────────────────────────────────────
elif st.session_state.active_tool == "career_coach":
    st.markdown('<div class="main-header"><h1>💬 Career Coach Chatbot</h1><p>Upload your resume once, then ask anything about your career.</p></div>', unsafe_allow_html=True)

    llm_chat = get_llm(temperature=0.5, max_tokens=1500)

    # ── Resume upload (only shown until loaded) ──
    if not st.session_state.resume_context:
        uploaded_file = st.file_uploader("Upload your resume (PDF) to begin", type=["pdf"], key="coach_pdf")
        if uploaded_file:
            with st.spinner("Processing resume…"):
                try:
                    context = extract_pdf_text(uploaded_file)
                    st.session_state.resume_context = context
                    st.session_state.chat_history = []
                    st.success("Resume loaded! Start chatting below.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not read PDF: {e}")
        st.stop()

    # ── Two-column layout once resume is ready ──
    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("Your Resume")
        with st.expander("View Resume Content", expanded=True):
            st.text_area("", st.session_state.resume_context, height=550, disabled=True, label_visibility="collapsed")
        if st.button("🔄 Upload a different resume", key="coach_reset"):
            st.session_state.resume_context = None
            st.session_state.chat_history = []
            st.rerun()

    with right_col:
        st.subheader("Chat with your Career Coach")

        system_message = SystemMessage(content=f"""
You are a professional career coach and resume mentor.
You help with: Career Guidance, Resume Improvements, Interview Preparation,
Job Search Strategy, and Skill Gap Analysis.

Candidate Resume:
{st.session_state.resume_context}
""")

        # Display history
        for message in st.session_state.chat_history:
            role = "user" if isinstance(message, HumanMessage) else "assistant"
            with st.chat_message(role):
                st.markdown(message.content)

        # Input
        user_input = st.chat_input("Ask about your career, resume, interview prep…")

        if user_input:
            st.session_state.chat_history.append(HumanMessage(content=user_input))
            messages = [system_message] + st.session_state.chat_history

            with st.chat_message("assistant"):
                placeholder = st.empty()
                response_text = ""
                for chunk in llm_chat.stream(messages):
                    chunk_text = chunk.content if hasattr(chunk, "content") else str(chunk)
                    response_text += chunk_text
                    placeholder.markdown(response_text + "▌")
                placeholder.markdown(response_text)

            st.session_state.chat_history.append(AIMessage(content=response_text))
            st.rerun()

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.caption("AI Resume Suite · Built with Streamlit + LangChain + Google Gemini")