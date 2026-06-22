# resume_checker.py

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
import tempfile
import os
from dotenv import load_dotenv
load_dotenv()


google_api_key = os.getenv("GOOGLE_API_KEY")
os.environ["GOOGLE_API_KEY"] = google_api_key


# -------------------------------------------------
# Config
# -------------------------------------------------

st.set_page_config(
    page_title="Resume Checker ",
    layout="wide"
)



if not google_api_key:
    st.error("XAI_API_KEY not found. Please set it as an environment variable.")
    st.stop()


# -------------------------------------------------
# LLM
from langchain_google_genai import GoogleGenerativeAI
# Initialize model
chat = GoogleGenerativeAI(
    model="gemini-3-flash-preview",
    google_api_key=google_api_key,temperature =0.4,max_tokens = 500
    )

#result = chat.invoke("who is roger federee, answer in 2 lines")
#print(result)

# -------------------------------------------------

@st.cache_resource(show_spinner="Initializing Google  model...")
def get_llm():

    return GoogleGenerativeAI(
        model="gemini-3-flash-preview",
        api_key=google_api_key,
        temperature=0.1,
        max_tokens=2000
    )


llm = get_llm()


# -------------------------------------------------
# Prompt
# -------------------------------------------------

EVAL_PROMPT = """
You are an advanced resume evaluation assistant.

Analyze the provided resume text and score it out of 100 based on:

- Clarity
- Relevance
- Format
- Comprehensiveness
- Keywords / ATS compatibility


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
• Skill 3


5. **Recommended Additional Skills**
(To make the resume stronger, more ATS-friendly and future-proof)

• Suggestion 1
• Suggestion 2
• Suggestion 3


6. **Suggested Next Career Steps / Roles**

• Realistic next role 1
• Realistic next role 2
• Longer-term direction (optional)


Be specific.

Be honest.

Be constructive.

Be professional.


Resume text:

{context}

"""


prompt_template = PromptTemplate(
    input_variables=["context"],
    template=EVAL_PROMPT
)



# -------------------------------------------------
# UI
# -------------------------------------------------

st.title("📄 Resume Checker ")

st.markdown(
    "Upload your resume (PDF) to receive a detailed evaluation and improvement suggestions."
)

col1, col2 = st.columns([3, 2])


with col1:

    uploaded_file = st.file_uploader(

        "Upload Resume (PDF only)",

        type=["pdf"],

        accept_multiple_files=False,

        help="Only PDF files are supported."
    )



    evaluate_button = st.button(

        "Evaluate Resume",

        type="primary",

        disabled=not uploaded_file
    )



if evaluate_button and uploaded_file:


    with st.spinner(

        "Reading PDF → Extracting Text → Asking Grok to Evaluate..."
    ):


        try:


            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(

                    delete=False,

                    suffix=".pdf"

            ) as tmp_file:


                tmp_file.write(

                    uploaded_file.read()

                )

                tmp_path = tmp_file.name



            # Load PDF
            loader = PyPDFLoader(tmp_path)

            documents = loader.load()



            context = "\n\n".join(

                doc.page_content

                for doc in documents
            )



            # Cleanup
            os.unlink(tmp_path)



            if not context.strip():

                st.error(

                    "No readable text extracted from PDF."

                )

                st.stop()



            # Create chain
            chain = prompt_template | llm



            response = chain.invoke(

                {"context": context}

            )



            st.subheader("Evaluation Result")

            if hasattr(response, "content"):
                output_text = response.content
            else:
                output_text = str(response)

            st.markdown(output_text)


        except Exception as e:


            st.error(

                "An error occurred during processing."

            )

            st.exception(e)



# -------------------------------------------------
# Footer
# -------------------------------------------------

st.markdown("---")

st.caption(

    "Built with Streamlit + LangChain "

)