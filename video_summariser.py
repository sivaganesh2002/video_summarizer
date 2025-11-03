import os
import time
from pathlib import Path
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain.agents import initialize_agent, Tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun

import google.generativeai as genai
from google.generativeai import upload_file, get_file
export GOOGLE_APPLICATION_CREDENTIALS="C:\ssiva\Downloads\tutorial\iron-tea-457605-m6-f6ff8a1d3ca7.json"


# Load environment variables
load_dotenv()

# Configure API Key directly
API_KEY = "ADD_your_api_key_here"
if API_KEY:
    genai.configure(api_key=API_KEY)

# Streamlit page configuration
st.set_page_config(
    page_title="Multimodal AI Agent - Video Summarizer",
    page_icon="🎥",
    layout="wide"
)

st.title("Video AI Summarizer Agent 🎥🎤🖬")
st.header("by SIVAGANESH.S")

# Initialize Language Model and Agent
@st.cache_resource
def create_agent():
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest")
    tools = [
        Tool(
            name="DuckDuckGoSearch",
            func=DuckDuckGoSearchRun().run,
            description="Useful for web search when extra information is needed."
        )
    ]
    return initialize_agent(
        tools=tools,
        llm=llm,
        agent="zero-shot-react-description",
        verbose=True
    )

# Initialize the agent
multimodal_agent = create_agent()

# File uploader
video_file = st.file_uploader(
    "Upload a video file", type=['mp4', 'mov', 'avi'], help="Upload a video for AI analysis"
)

if video_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_video:
        temp_video.write(video_file.read())
        video_path = temp_video.name

    st.video(video_path, format="video/mp4", start_time=0)

    user_query = st.text_area(
        "What insights are you seeking from the video?",
        placeholder="Ask anything about the video content. The AI agent will analyze and gather additional context if needed.",
        help="Provide specific questions or insights you want from the video."
    )

    if st.button("🔍 Analyze Video", key="analyze_video_button"):
        if not user_query:
            st.warning("Please enter a question or insight to analyze the video.")
        else:
            try:
                with st.spinner("Processing video and gathering insights..."):
                    # Upload video to Google's generative AI service
                    processed_video = upload_file(video_path)
                    while processed_video.state.name == "PROCESSING":
                        time.sleep(1)
                        processed_video = get_file(processed_video.name)

                    # Formulate analysis prompt
                    analysis_prompt = (
                        f"""
                        Analyze the uploaded video for content and context.
                        Respond to the following query using video insights and supplementary web research:
                        {user_query}

                        Provide a detailed, user-friendly, and actionable response.
                        """
                    )

                    # Pass prompt to LangChain agent
                    result = multimodal_agent.run(analysis_prompt)

                st.subheader("Analysis Result")
                st.markdown(result)

            except Exception as error:
                st.error(f"An error occurred during analysis: {error}")
            finally:
                # Clean up temporary video file
                Path(video_path).unlink(missing_ok=True)
else:
    st.info("Upload a video file to begin analysis.")

# Customize text area height
st.markdown(
    """
    <style>
    .stTextArea textarea {
        height: 100px;
    }
    </style>
    """,
    unsafe_allow_html=True
)
