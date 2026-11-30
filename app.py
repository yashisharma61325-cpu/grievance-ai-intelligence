import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

st.set_page_config(page_title="Grievance AI | MP", page_icon="🏛️", layout="wide")

# Synthetic demo data only. Replace with authorized, de-identified data if supplied.
SAMPLE = [
    {"id": 1, "district": "Bhopal", "department": "Water Supply", "category": "Water", "location": "Ward 12", "description": "No water supply for three days in Ward 12", "status": "Open", "date": "2026-11-20"},
    {"id": 2, "district": "Bhopal", "department": "Water Supply", "category": "Water", "location": "Ward 12", "description": "Water has not come for three days in Ward 12", "status": "Reopened", "date": "2026-11-22"},
    {"id": 3, "district": "Indore", "department": "Roads", "category": "Road", "location": "Vijay Nagar", "description": "Large pothole near the main market", "status": "Open", "date": "2026-11-21"},
    {"id": 4, "district": "Indore", "department": "Roads", "category": "Road", "location": "Vijay Nagar", "description": "Road pothole has not been repaired near market", "status": "Reopened", "date": "2026-11-24"},
    {"id": 5, "district": "Jabalpur", "department": "Sanitation", "category": "Garbage", "location": "Civil Lines", "description": "Garbage not collected from street for one week", "status": "Open", "date": "2026-11-23"},
    {"id": 6, "district": "Bhopal", "department": "Electricity", "category": "Electricity", "location": "Arera Colony", "description": "Frequent power cuts in the evening", "status": "Resolved", "date": "2026-11-18"},
    {"id": 7, "district": "Ujjain", "department": "Sanitation", "category": "Garbage", "location": "Freeganj", "description": "Garbage collection vehicle does not visit regularly", "status": "Open", "date": "2026-11-25"},
    {"id": 8, "district": "Indore", "department": "Water Supply", "category": "Water", "location": "Palasia", "description": "Dirty water coming from taps", "status": "Open", "date": "2026-11-26"},
    {"id": 9, "district": "Bhopal", "department": "Roads", "category": "Road", "location": "MP Nagar", "description": "Street light is not working near bus stop", "status": "Open", "date": "2026-11-26"},
    {"id": 10, "district": "Jabalpur", "department": "Water Supply", "category": "Water", "location": "Adhartal", "description": "Low water pressure every morning", "status": "Resolved", "date": "2026-11-19"},
]

if "complaints" not in st.session_state:
    st.session_state.complaints = pd.DataFrame(SAMPLE)

df = st.session_state.complaints.copy()

def classify(text):
    t = text.lower()
    rules = {
        "Water": ["water", "tap", "supply", "pressure", "dirty water"],
        "Road": ["road", "pothole", "street", "pavement"],
        "Garbage": ["garbage", "waste", "rubbish", "clean", "sanitation"],
        "Electricity": ["electricity", "power", " बिजली", "light", "outage"],
    }
    for category, words in rules.items():
        if any(word in t for word in words):
            return category
    return "Other"

def find_similar(text, data, threshold=0.30):
    if data.empty:
        return []
    corpus = data["description"].fillna("").astype(str).tolist() + [text]
    matrix = TfidfVectorizer(stop_words="english").fit_transform(corpus)
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    matches = []
    for idx, score in enumerate(sims):
        if score >= threshold:
            matches.append((data.iloc[idx], float(score)))
    return sorted(matches, key=lambda x: x[1], reverse=True)

st.title("🏛️ Grievance Root-Cause Intelligence")
st.caption("AI-assisted analytics demo • Synthetic sample data • Not connected to CM Helpline 181")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Choose a page", ["Overview", "Submit complaint", "Repeat pattern analysis", "All complaints"])
    st.divider()
    st.caption("Demo data is fictional. Do not upload personal or sensitive information.")

if page == "Overview":
    total = len(df)
    open_count = int(df["status"].isin(["Open", "Reopened"]).sum())
    repeat_count = int(df["status"].eq("Reopened").sum())
    resolved = int(df["status"].eq("Resolved").sum())
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total complaints", total)
    c2.metric("Open / reopened", open_count)
    c3.metric("Reopened", repeat_count)
    c4.metric("Resolved", resolved)
    left,right = st.columns(2)
    with left:
        st.subheader("Complaints by category")
        cat = df["category"].value_counts().rename_axis("Category").reset_index(name="Count")
        st.plotly_chart(px.bar(cat, x="Category", y="Count", color="Category"), use_container_width=True)
    with right:
        st.subheader("Complaints by district")
        dist = df["district"].value_counts().rename_axis("District").reset_index(name="Count")
        st.plotly_chart(px.pie(dist, names="District", values="Count", hole=0.45), use_container_width=True)
    st.subheader("Recent complaints")
    st.dataframe(df.sort_values("date", ascending=False).head(6), use_container_width=True, hide_index=True)

elif page == "Submit complaint":
    st.subheader("Register a complaint")
    with st.form("complaint_form"):
        district = st.selectbox("District", ["Bhopal", "Indore", "Jabalpur", "Ujjain", "Other"])
        location = st.text_input("Area / ward", placeholder="e.g. Ward 12")
        department = st.selectbox("Department", ["Water Supply", "Roads", "Sanitation", "Electricity", "Other"])
        description = st.text_area("Complaint description", placeholder="Describe the problem in simple words")
        status = st.selectbox("Status", ["Open", "Resolved"])
        submitted = st.form_submit_button("Analyse and save complaint")
    if submitted:
        if len(description.strip()) < 8:
            st.error("Please enter a little more detail (at least 8 characters).")
        else:
            category = classify(description)
            matches = find_similar(description, df)
            new_id = int(df["id"].max()) + 1 if not df.empty else 1
            new_row = {"id": new_id, "district": district, "department": department, "category": category,
                       "location": location or "Not specified", "description": description,
                       "status": "Reopened" if matches else status, "date": datetime.now().strftime("%Y-%m-%d")}
            st.session_state.complaints = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            st.success(f"Complaint saved. Predicted category: {category}.")
            if matches:
                st.warning("Possible repeat complaint detected:")
                for row, score in matches[:3]:
                    st.write(f"Complaint #{row['id']} • {row['district']} • {row['location']} • similarity {score:.0%}")
            else:
                st.info("No strong match found in the current demo data.")

elif page == "Repeat pattern analysis":
    st.subheader("Repeat patterns and likely root causes")
    groups = df.groupby(["district", "department", "category"]).size().reset_index(name="complaints")
    groups = groups.sort_values("complaints", ascending=False)
    st.write("These are signals for human review, not proof of a root cause.")
    st.dataframe(groups, use_container_width=True, hide_index=True)
    if not groups.empty:
        top = groups.iloc[0]
        st.markdown(f"**Highest-volume demo cluster:** {top['category']} complaints in {top['district']} — {top['department']} ({top['complaints']} records).")
    st.subheader("Suggested preventive actions")
    recommendations = {
        "Water": "Inspect the local supply line, pump schedule and water-quality checks; publish a repair timeline.",
        "Road": "Inspect the reported road segment, schedule pothole repair and verify completion with a field photo.",
        "Garbage": "Review collection route and vehicle attendance; add missed-pickup checks.",
        "Electricity": "Inspect feeder or transformer load and log outage frequency before planning maintenance.",
        "Other": "Review the complaint manually, identify the responsible service team and record the corrective action."
    }
    for cat in df["category"].value_counts().index:
        st.info(f"**{cat}:** {recommendations.get(cat, recommendations['Other'])}")

elif page == "All complaints":
    st.subheader("Complaint register")
    search = st.text_input("Search description, district, area or department")
    view = df.copy()
    if search:
        mask = view.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
        view = view[mask]
    st.dataframe(view.sort_values("date", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Download CSV", view.to_csv(index=False).encode("utf-8"), "grievance_demo_export.csv", "text/csv")

st.divider()
st.caption("Prototype limitation: category detection uses transparent keyword rules and repeat detection uses TF-IDF text similarity. Officer review is required before any real-world action.")
