# AI Resume Suite

A comprehensive Streamlit application featuring four AI-powered tools to enhance your job search and career development process.

## 🚀 Features

The AI Resume Suite includes four specialized tools:

### 1. ✅ Resume Checker
Get a detailed evaluation of your resume including:
- Overall score out of 100
- Strengths and weaknesses analysis
- Explicitly mentioned skills
- Recommended additional skills
- Suggested career steps and roles

### 2. ✉️ Cover Letter Generator
Create tailored cover letters in seconds by:
- Pasting a job description
- Uploading your resume
- Generating a 300-350 word professional cover letter
- Downloading as Markdown

### 3. 🎯 Resume Matcher & Scorer
See exactly how your resume matches a specific job description with:
- Match score (0-100)
- Overall match percentage
- Keyword analysis (matched and missing)
- Readability and ATS compatibility scores
- Skill gap analysis with actionable recommendations
- Industry-specific feedback
- Improvement suggestions

### 4. 💬 Career Coach Chatbot
Have an ongoing conversation with an AI career coach about:
- Career guidance and job search strategy
- Resume improvements and skill gap analysis
- Interview preparation
- Role exploration and career development

## 📸 Screenshots

Below is a screenshot of the AI Resume Suite home page:

![AI Resume Suite Home Page](screenshot/home_interface.png)

The home page provides access to the four tools:
- ✅ Resume Checker
- ✉️ Cover Letter Generator
- 🎯 Resume Matcher & Scorer
- 💬 Career Coach Chatbot

## 🛠️ Technology Stack

- **Streamlit**: For the web application interface
- **LangChain**: For LLM integration and prompt management
- **Google Gemini**: As the underlying language model (gemini-3-flash-preview)
- **PyPDFLoader**: For PDF text extraction
- **dotenv**: For environment variable management

## 📋 Prerequisites

- Python 3.8+
- Google Gemini API key (set as `GOOGLE_API_KEY` environment variable)

## 🔧 Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd AI-Resume-Suite
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

   On Windows, use the project virtual environment so Streamlit and `pypdf`
   are installed into the same interpreter that runs the app:
   ```powershell
   .\r_venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Set your Google Gemini API key:
   ```bash
   # For Linux/Mac
   export GOOGLE_API_KEY="your_api_key_here"
   
   # For Windows (PowerShell)
   $env:GOOGLE_API_KEY="your_api_key_here"
   ```

## ▶️ Usage

Run the application:
```bash
streamlit run application.py
```

On Windows, the repository launcher avoids accidentally using a different
global Python installation:
```powershell
.\run_app.ps1
```

The application will open in your default web browser at `http://localhost:8501`.

## 📁 Project Structure

```
AI-Resume-Suite/
├── application.py      # Main Streamlit application
├── README.md           # This file
├── requirements.txt    # Python dependencies
├── screenshot/         # Screenshots of the application
└── .env                # Example environment file (if applicable)
```

## 🎯 How It Works

Each tool follows a similar workflow:
1. Upload your resume (PDF) or provide necessary inputs
2. The app extracts text from your resume using PyPDFLoader
3. The extracted text is combined with your inputs (like job description)
4. The combined prompt is sent to Google Gemini via LangChain
5. The AI processes the request and returns structured output
6. Results are displayed in the Streamlit interface

## ⚙️ Configuration

The application uses the following environment variable:
- `GOOGLE_API_KEY`: Your Google Gemini API key (required)

You can adjust model parameters in the code:
- Temperature: Controls creativity (0.0-1.0)
- Max tokens: Limits response length
- Model selection: Currently uses `gemini-3-flash-preview`

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Streamlit for the excellent framework
- LangChain for simplifying LLM integration
- Google for the Gemini model
- PyPDFLoader for reliable PDF text extraction

---

**Note**: This application is for educational and career development purposes. Always review and personalize AI-generated content before using it in professional contexts.