# app.py

import streamlit as st
from langchain_google_genai import GoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

import os
import io
import tempfile

load_dotenv()


# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------

# Never commit this – use st.secrets in production

google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    st.error("GOOGLE_API_KEY missing")
    st.stop()

os.environ["GOOGLE_API_KEY"] = google_api_key

_api_key_missing = False


# The template we refined earlier
PROMPT_TEMPLATE = """
You are an expert resume scorer and ATS optimization specialist.

Task:
Carefully analyze how well the candidate's resume matches the job description below.

Job Description:

{job_description}


Candidate's Resume:

{context}


Produce the analysis using **exactly** the following structure and headings.


Score: [integer]/100

Overall Match: [integer]%


Keywords matched:
• [bullet list of important keywords/phrases from JD that DO appear in the resume]


Missing keywords:
• [bullet list of important/hard-required keywords/phrases from JD that are completely absent]


Readability Score: [integer]/100

ATS Compatibility Score: [integer]/100


2-liner summary:

[One strong, concise sentence summarizing the overall fit]

[One strong, concise sentence naming the single biggest current weakness]


Skill gap analysis:

• [Bullet points – clear skill/tool/experience gaps phrased as
"Missing/weak: X → needed"]

• Focus on the most impactful gaps only (4–8 bullets max)



Overall improvement suggestions:

• Prioritized actionable bullet points

• Include both content improvements and formatting/ATS tips



Industry specific feedback:

• 2–5 bullets tailored to this industry/function



Scoring rubrics to follow:

• Score (0–100)
  → weighted combination of keyword presence, skill relevance,
    experience match

• Overall Match %
  → estimated chance of passing ATS + recruiter screening

• Readability
  → clarity, grammar, formatting, action verbs

• ATS Compatibility
  → section headings, keyword density, ATS friendliness


Be honest, direct, and constructive.
If the match is very poor, say so clearly.
"""


# ---------------------------------------------------------
# STREAMLIT APP
# ---------------------------------------------------------

st.set_page_config(
    page_title="Resume Scorer",
    layout="wide"
)

st.title("📄 Resume Matcher & Scorer")

st.markdown(
    "Upload your resume (PDF) and paste the job description "
    "to get a detailed match analysis."
)


col1, col2 = st.columns([1, 1])


with col1:

    st.subheader("Job Description")

    job_description = st.text_area(

        "Paste the full job description here",

        height=320,

        placeholder="Responsibilities...\nRequirements...\nSkills...\n",

        key="jd_input"

    )


with col2:

    st.subheader("Your Resume")

    uploaded_file = st.file_uploader(

        "Upload your resume (PDF)",

        type=["pdf"],

        key="resume_upload"

    )

    if uploaded_file is not None:
        st.success("Resume uploaded ✓")


# ---------------------------------------------------------
# Analyze button
# ---------------------------------------------------------

if st.button(

        "Analyze Resume Match",

        type="primary",

        disabled=not (
                uploaded_file
                and
                job_description.strip()
        )
):


    with st.spinner("Extracting resume text..."):


        try:


            with tempfile.NamedTemporaryFile(

                    delete=False,

                    suffix=".pdf"

            ) as tmp_file:


                tmp_file.write(

                    uploaded_file.getvalue()

                )

                tmp_path = tmp_file.name



            loader = PyPDFLoader(tmp_path)

            documents = loader.load()



            context = "\n\n".join(

                doc.page_content

                for doc in documents

            )



            os.unlink(tmp_path)



        except Exception as e:


            st.error(

                f"Could not read the PDF: {e}"

            )

            st.stop()



    if not context.strip():

        st.error(

            "No readable text found in the resume PDF."

        )

        st.stop()



    # Build final prompt

    prompt = PROMPT_TEMPLATE.format(

        job_description=job_description.strip(),

        context=context.strip()

    )



    with st.spinner(

            "Analyzing with Grok-4 (this can take 20–60 seconds)..."

    ):


        try:


            chat = GoogleGenerativeAI(

                model="gemini-3-flash-preview",

                api_key=google_api_key,

                temperature=0.2,

                max_tokens=2200

            )



            response = chat.invoke(

                prompt

            )


            analysis_text = response.content if hasattr(response, "content") else str(response)



            st.subheader(

                "📊 Resume Analysis Result"

            )


            st.markdown(

                analysis_text

            )



        except Exception as e:


            st.error(

                f"API error: {str(e)}"

            )


            if "rate limit" in str(e).lower():

                st.warning(

                    "Rate limit reached – please wait a few minutes and try again."

                )


            elif "authentication" in str(e).lower():

                st.error(

                    "Invalid or missing XAI_API_KEY."

                )