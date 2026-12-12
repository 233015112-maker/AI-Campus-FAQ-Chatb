
import streamlit as st
from chatbot import get_response

# Page configuration
st.set_page_config(
    page_title="AI Campus FAQ Chatbot",
    page_icon="🎓",
    layout="centered"
)

# Application title
st.title("🎓 AI Campus FAQ Chatbot")
st.write("Welcome! Ask me anything about your university.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

# Accept user input
user_input = st.chat_input("Type your question here...")

if user_input:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    # Generate chatbot response
    response = get_response(user_input)

    # Store chatbot response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    # Refresh interface
    st.rerun()

