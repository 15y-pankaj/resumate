import streamlit as st
from langchain_google_genai import GoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

import os
import tempfile

from dotenv import load_dotenv
load_dotenv()


# ---------------------------------------------------
# Streamlit App
# ---------------------------------------------------

st.title("Resume-Based Career Coach Chatbot")
#API Key
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    st.error("GOOGLE_API_KEY missing")
    st.stop()

os.environ["GOOGLE_API_KEY"] = google_api_key

_api_key_missing = False



chat = GoogleGenerativeAI(

    model="gemini-3-flash-preview",

    api_key=google_api_key

)



# ---------------------------------------------------
# Session State
# ---------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "resume_context" not in st.session_state:
    st.session_state.resume_context = None



# ---------------------------------------------------
# Upload Resume
# ---------------------------------------------------

uploaded_file = st.file_uploader(

    "Upload your resume (PDF)",

    type="pdf"

)


if uploaded_file:

    with tempfile.NamedTemporaryFile(

        delete=False,

        suffix=".pdf"

    ) as temp_file:


        temp_file.write(

            uploaded_file.read()

        )


        temp_path = temp_file.name



    loader = PyPDFLoader(temp_path)

    documents = loader.load()



    context = "\n\n".join(

        doc.page_content

        for doc in documents

    )


    st.session_state.resume_context = context


    os.unlink(temp_path)


    st.success(

        "Resume uploaded and processed!"

    )



# ---------------------------------------------------
# Stop if Resume not uploaded
# ---------------------------------------------------

if not st.session_state.resume_context:

    st.info(

        "Please upload a resume to start the chatbot."

    )

    st.stop()



# ---------------------------------------------------
# System Prompt
# ---------------------------------------------------

system_message = SystemMessage(

content=f"""
You are a professional career coach and resume mentor.


You help with:

- Career Guidance
- Resume Improvements
- Interview Preparation
- Job Search Strategy
- Skill Gap Analysis



Candidate Resume:


{st.session_state.resume_context}

"""

)



# ---------------------------------------------------
# Two Column Layout
# ---------------------------------------------------

left_col, right_col = st.columns(2)



# ---------------------------------------------------
# Left Side Resume
# ---------------------------------------------------

with left_col:


    st.subheader(

        "Your Resume"

    )


    with st.expander(

        "View Resume Content",

        expanded=True

    ):


        st.text_area(

            "Resume Text",

            st.session_state.resume_context,

            height=600,

            disabled=True

        )



# ---------------------------------------------------
# Right Side Chatbot
# ---------------------------------------------------

with right_col:


    st.subheader(

        "Chat with Career Coach"

    )


    # Display History

    for message in st.session_state.chat_history:


        if isinstance(

            message,

            HumanMessage

        ):


            with st.chat_message(

                "user"

            ):


                st.markdown(

                    message.content

                )



        elif isinstance(

                message,

                AIMessage

        ):


            with st.chat_message(

                "assistant"

            ):


                st.markdown(

                    message.content

                )



    # Input Box

    user_input = st.chat_input(

        "Ask a question about your career or resume..."

    )



    if user_input:


        st.session_state.chat_history.append(

            HumanMessage(

                content=user_input

            )

        )


        messages = [

            system_message

        ] + st.session_state.chat_history



        with st.chat_message(

            "assistant"

        ):


            response_placeholder = st.empty()

            response_text = ""



            for chunk in chat.stream(

                messages

            ):


                chunk_text = chunk.content if hasattr(chunk, "content") else str(chunk)
                response_text += chunk_text


                response_placeholder.markdown(

                    response_text + "▌"

                )



            response_placeholder.markdown(

                response_text

            )



        st.session_state.chat_history.append(

            AIMessage(

                content=response_text

            )

        )


        st.rerun()