import streamlit as st
import requests
import uuid

# 1. Page configuration

st.set_page_config(
    page_title="AI Personal Study Tutor",
    page_icon="📚",
    layout="wide"
)


API_URL = "http://127.0.0.1:8000"


# 2. Page title

st.title("📚 AI Personal Study Tutor")

st.write("Upload your notes and ask questions from them.")



# 3. Session state

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# 4. PDF upload

st.sidebar.header("Upload Study Notes")

uploaded_file = st.sidebar.file_uploader(
    "Choose your PDF",
    type=["pdf"]
)


if st.sidebar.button("Upload PDF"):

    if uploaded_file is None:

        st.sidebar.error("Please select a PDF.")

    else:

        try:

            with st.spinner("Uploading and processing PDF..."):

                response = requests.post(
                    f"{API_URL}/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    },
                    timeout=600
                )

            if response.status_code == 200:

                data = response.json()

                if data["already_uploaded"]:

                    st.sidebar.info("PDF already exists in ChromaDB.")

                else:

                    st.sidebar.success("PDF uploaded successfully!")

                st.sidebar.write(f"Pages: {data['pages']}")
                st.sidebar.write(f"Chunks: {data['chunks']}")
                st.sidebar.write(f"New chunks: {data['new_chunks']}")

            else:

                st.sidebar.error(response.json()["detail"])

        except requests.exceptions.RequestException as e:

            st.sidebar.error(f"FastAPI connection error: {e}")


# 5. Display previous messages

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# 6. Ask questions

question = st.chat_input("Ask a question from your notes...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            response = requests.post(
                f"{API_URL}/ask",
                json={
                    "question": question,
                    "session_id": st.session_state.session_id
                },
                stream=True,
                timeout=600
            )

            response.raise_for_status()

            answer_placeholder = st.empty()
            stop_button_placeholder = st.empty()

            answer = ""

            # Save an empty assistant message before streaming
            st.session_state.messages.append({
                "role": "assistant",
                "content": ""
            })

            assistant_message_index = len(st.session_state.messages) - 1

            stop_button = stop_button_placeholder.button(
                "⏹ Stop Generating",
                key="stop_generating"
            )

            for chunk in response.iter_content(
                chunk_size=1024,
                decode_unicode=True
            ):

                if chunk:

                    answer += chunk

                    # Display generated content
                    answer_placeholder.markdown(answer)

                    # Save generated content immediately
                    st.session_state.messages[assistant_message_index]["content"] = answer

            # Hide Stop button after streaming completes
            stop_button_placeholder.empty()

            # Display the final or incomplete answer
            answer_placeholder.markdown(answer)

            # Ensure final content is saved
            st.session_state.messages[
                assistant_message_index
            ]["content"] = answer

            response.close()

        except requests.exceptions.RequestException as e:

            st.error(f"Error connecting to FastAPI: {e}")
