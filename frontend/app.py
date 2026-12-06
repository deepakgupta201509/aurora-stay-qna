
# Streamlit builds the staff-facing interface; requests sends queries to Flask.
import streamlit as st
import requests


# Address of the Flask backend running alongside this frontend.
BACKEND_URL = "http://localhost:7860"

# Set the browser tab title, icon, and page layout.
st.set_page_config(
    page_title="Aurora Stays",
    page_icon="\U0001F3E8",
    layout="wide",
)

# Let staff tune retrieval depth and answer-generation settings.
with st.sidebar:
    st.header("Parameters")
    k = st.slider(
        "Policy chunks to retrieve",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of policy passages used to answer the question.",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Lower values keep policy answers more consistent.",
    )
    max_tokens = st.slider(
        "Maximum answer length (tokens)",
        min_value=128,
        max_value=1024,
        value=512,
        step=64,
    )


# Present the question form in the main page area.
st.title("Aurora Stays")
st.write("Ask an internal question about AuroraStay hotel policies.")
# Choose whether the response should include its supporting source chunks.
response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)  
# Capture the staff member's natural-language policy question.
query = st.text_input(
    "Your question",
    placeholder="e.g., What is the pet fee at ASH-MIA Brickell?",
)

# Submit only when the staff member presses the primary button.
if st.button("Submit", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        # Select the API route that matches the chosen response mode.
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        # Send the question and selected model settings as JSON.
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens,
        }
        try:
            # Show progress while the backend retrieves evidence and generates an answer.
            with st.spinner("Checking the policy documents..."):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=120,
                )
            # Display the answer and, when requested, its retrieved source chunks.
            if response.ok:
                result = response.json()
                if response_type == "Answer only":
                    st.subheader("Answer")
                    st.write(result["answer"])
                else:
                    st.subheader("Answer")
                    st.write(result["answer"])
                    st.subheader("Supporting policy sources")
                    for index, chunk in enumerate(result["relevant_chunks"], start=1):
                        with st.expander(f"Source chunk {index}"):
                            st.write(chunk)
            # Surface an HTTP error returned by the backend.
            else:
                st.error(
                    f"The RAG API returned HTTP {response.status_code}: "
                    f"{response.text}"
                )
        # Handle network failures such as an unavailable backend.
        except requests.exceptions.RequestException as error:
            st.error(
                "Unable to connect to the RAG API. "
                "Please make sure the backend service is running."
            )
            st.caption(str(error))
