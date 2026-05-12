import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import os
import plotly.express as px
from streamlit_webrtc import webrtc_streamer

st.set_page_config(page_title="Face Recognition System", layout="wide")

st.image("assets/logo.png", width=180)
st.title("Face Recognition Attendance System")
st.markdown("---")

selected = option_menu(
    menu_title=None,
    options=["Home", "Register Face", "Start Recognition", "Attendance Dashboard"],
    icons=["house", "person-plus", "camera", "bar-chart"],
    orientation="horizontal"
)
if selected == "Home":
    st.header("Welcome")
    st.info("This application marks attendance using AI face recognition.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Register Face")
        if st.button("Register"):
            st.write("Opening registration")

    with col2:
        st.subheader("Start Recognition")
        if st.button("Start Camera"):
            st.write("Starting camera")

    with col3:
        st.subheader("Attendance Dashboard")
        if st.button("View Attendance"):
            st.write("Opening dashboard")

if selected == "Register Face":
    st.header("Register New Face")

    name = st.text_input("Enter Student Name")

    if st.button("Capture Face"):
        os.system("python add_faces.py")
        st.success("Face Registered Successfully")

if selected == "Start Recognition":
    st.header("Face Recognition Camera")

    webrtc_streamer(key="camera")

    if st.button("Start Face Recognition"):
        os.system("python main.py")

if selected == "Attendance Dashboard":
    st.header("Attendance Dashboard")

    try:
        df = pd.read_csv("reports/attendance.csv")

        st.dataframe(df)

        fig = px.bar(df, x="Name", title="Attendance Count")
        st.plotly_chart(fig)

    except:
        st.warning("No attendance data available")