
import streamlit as st
import requests


BACKEND_URL = "http://localhost:7860"

st.set_page_config(
    page_title="Aurora Stays",
    page_icon="\U0001F3E8",
    layout="wide",
)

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


st.title("Aurora Stays")
st.write("Ask an internal question about AuroraStay hotel policies.")
response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)  
query = st.text_input(
    "Your question",
    placeholder="e.g., What is the pet fee at ASH-MIA Brickell?",
)

if st.button("Submit", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens,
        }
        try:
            with st.spinner("Checking the policy documents..."):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=120,
                )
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
            else:
                st.error(
                    f"The RAG API returned HTTP {response.status_code}: "
                    f"{response.text}"
                )
        except requests.exceptions.RequestException as error:
            st.error(
                "Unable to connect to the RAG API. "
                "Please make sure the backend service is running."
            )
            st.caption(str(error))
