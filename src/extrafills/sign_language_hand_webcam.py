''''import streamlit as st

# List of messages
messages = [
    "HELLO", "WELCOME", "THANK YOU", "SORRY", "PLEASE", "HELP",
    "HOW ARE YOU", "I AM FINE", "GOOD MORNING", "GOOD NIGHT",
    "WHAT IS YOUR NAME", "I NEED HELP", "CALL DOCTOR", "I AM HUNGRY",
    "I AM THIRSTY"
]

st.title("Sign Language Messages")

st.write("Select a message to see it:")

selected_message = st.selectbox("Messages", messages)

st.write(f"**Your selected message:** {selected_message}")
''''