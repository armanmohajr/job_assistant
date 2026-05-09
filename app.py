import streamlit as st

from job_assistant import run_pipeline

st.title("AI Job Application Assistant")
st.write("Paste your background and the job description. Get a tailored cover letter in seconds.")
st.markdown("---")

background = st.text_area("Your Background / CV")
job_description = st.text_area("Job Description")


if st.button("Generate Cover Letter"):
    if not background or not job_description:
        st.error("Please fill in both your background and the job description.")
    else:
        with st.spinner("Generating your cover letter..."):
            result = run_pipeline(job_description, background)
        st.success("Done")
        st.markdown("---")
        st.subheader("Your Cover Letter")
        st.write(result)
        st.markdown("---")
        st.download_button(
            label="Download Cover Letter",
            data=result,
            file_name="cover_letter.txt",
            mime="text/plain"
        )

