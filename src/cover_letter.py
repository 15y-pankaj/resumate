# app.py

import os
import tempfile

import streamlit as st

from langchain_google_genai import  GoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()


#########################################################
# CONFIG
#########################################################

google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    st.error("GOOGLE_API_KEY missing")
    st.stop()

os.environ["GOOGLE_API_KEY"] = google_api_key

_api_key_missing = False


#########################################################
# LLM
#########################################################

# LLM
from langchain_google_genai import GoogleGenerativeAI
# Initialize model

@st.cache_resource(show_spinner=False)
def get_llm():

    return GoogleGenerativeAI(

        model="gemini-3-flash-preview",

        api_key=google_api_key,
        temperature=0.3,

        max_tokens=1500

    )


#########################################################
# PROMPT
#########################################################

COVER_LETTER_PROMPT = PromptTemplate.from_template("""
Write a professional cover letter.

Length: 200–250 words

Requirements:

- Tailor specifically to the job description.
- Emphasize relevant skills.
- Highlight achievements.
- Use evidence from resume.
- Do not fabricate information.
- Show enthusiasm.


Format:

Header

Opening paragraph

1–2 body paragraphs

Closing paragraph


Job Description:

{job_description}



Candidate Resume:

{resume_text}


Do not invent any experience, skills, or facts not found in the resume.

""")


#########################################################
# FIRST STREAMLIT COMMAND
#########################################################

st.set_page_config(

    page_title="AI Cover Letter Generator",

    page_icon="📄",

    layout="wide"

)


#########################################################
# UI
#########################################################

st.title("📄 AI-Powered Cover Letter Generator")

st.markdown(
    "Upload your resume and paste a job description."
)


if _api_key_missing:
    st.error("GOOGLE_API_KEY missing")
    st.stop()


llm = get_llm()



#########################################################
# LAYOUT
#########################################################

col1, col2 = st.columns([5,5])


with col1:

    st.subheader("Job Description")

    job_desc = st.text_area(

        "Paste the full job description",

        height=380,

        key="job_desc_input"

    )


with col2:

    st.subheader("Your Resume")

    uploaded_file = st.file_uploader(

        "Upload PDF",

        type=["pdf"],

        accept_multiple_files=False

    )



generate_clicked = st.button(

    "Generate Cover Letter",

    type="primary",

    disabled=not (
        uploaded_file
        and
        job_desc.strip()
    )

)



#########################################################
# GENERATE
#########################################################

if generate_clicked:


    if not uploaded_file:
        st.warning("Upload resume")
        st.stop()


    if not job_desc.strip():
        st.warning("Paste job description")
        st.stop()



    with st.spinner("Extracting resume text..."):


        try:


            with tempfile.NamedTemporaryFile(

                    delete=False,
                    suffix=".pdf"

            ) as tmp:


                tmp.write(uploaded_file.getvalue())

                tmp_path = tmp.name



            loader = PyPDFLoader(tmp_path)

            docs = loader.load()



            resume_text = "\n\n".join(

                doc.page_content

                for doc in docs

            )


            os.unlink(tmp_path)


        except Exception as e:

            st.error(f"Could not read PDF: {e}")

            st.stop()



    with st.spinner("Generating cover letter..."):


        try:


            chain = COVER_LETTER_PROMPT | llm


            response_container = st.empty()


            full_response = ""


            for chunk in chain.stream(


                {

                    "job_description": job_desc,

                    "resume_text": resume_text

                }

            ):


                content = (

                    chunk.content

                    if hasattr(chunk, "content")

                    else str(chunk)

                )


                full_response += content


                response_container.markdown(

                    full_response + "▌"

                )



            response_container.markdown(

                full_response

            )


            st.success("Cover letter generated!")



            st.download_button(

                label="Download Cover Letter",

                data=full_response,

                file_name="Cover_Letter.md",

                mime="text/markdown"

            )


        except Exception as e:

            st.error(

                f"Generation failed: {e}"

            )


st.markdown("---")

st.caption(

    " Review and personalize before sending."
)
