from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import random
import json
import os

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")

with open("cv.txt", "r") as f:
    cv = f.read()
    
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=50
)

cv_chunks = text_splitter.split_text(cv)
background = "\n\n".join(cv_chunks) 

MEMORY_FILE = "job_memory.json"
TONES = [
    "professional",
    "formal",
    "confident",
    "friendly",
    "concise",
    "enthusiastic",
    "polite",
    "assertive",
]

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return {}    
        
def save_memory(data):
        with open(MEMORY_FILE, "w") as f:
            json.dump(data, f, indent=2)

# write a some tones in a list       
def pick_tone(memory, tones):
    if not memory:
        return random.choice(tones)
    avg_scores = {}
    for tone in tones:
        if tone not in memory:
            avg_scores[tone] = 0
        else:
            avg_scores[tone] = memory[tone]["total_score"] / memory[tone]["count"]
    best = max(avg_scores, key=avg_scores.get)
    if random.random() < 0.7:
        return best
    else:
        others = [t for t in tones if t != best]
        return random.choice(others)          
    
    
analyst_template = PromptTemplate(
    input_variables=["job_description"],
    template="""
You are a job analyst.

Explain the role described in: {job_description}

Identify exactly 5 skills the company is looking for.
Return them as a numbered list like this:

1. Skill name — short explanation
2. Skill name — short explanation
3. Skill name — short explanation
4. Skill name — short explanation
5. Skill name — short explanation
"""
)

matcher_template = PromptTemplate(
    input_variables=["background", "requirements"],
    template="""
You are a job‑matching analyst. Your task is to compare a candidate's background with a job's requirements and identify how well the background satisfies each requirement.

Background:
{background}

Requirements:
{requirements}

Match each requirement to the background.
Return the results as a numbered list in this exact format:

1. <requirement> — <how the background matches or partially matches>
2. <requirement> — <how the background matches or partially matches>
3. <requirement> — <how the background matches or partially matches>
4. <requirement> — <how the background matches or partially matches>
5. <requirement> — <how the background matches or partially matches>

If a requirement is not met, clearly state: "Not demonstrated in background."
"""
)

writer_template = PromptTemplate(
    input_variables=["tone", "job_description", "requirements", "background"],
    template="""
You are a professional job‑application writer. Your task is to write a polished, compelling piece of content (cover letter, summary, or explanation) based on the user's background and the job's needs.
Tone to use: {tone}
Job Description:
{job_description}
Job Requirements:
{requirements}
Candidate Background:
{background}
Write a clear, structured response that:
- Aligns the candidate's background with the job requirements
- Highlights strengths and relevant experience
- Uses the specified tone consistently
- Avoids generic filler
- Sounds human, confident, and tailored
Return the final output in this format:
[Introduction — 2–3 sentences]
[Body — 2–3 short paragraphs connecting background to requirements]
[Closing — 1–2 sentences with a confident, positive tone]
"""
)

critic_template = PromptTemplate(
    input_variables=["job_description", "cover_letter"],
    template="""
You are a job‑application critic. Your task is to evaluate how well the cover letter aligns with the job description and provide clear, actionable feedback.

Job Description:
{job_description}

Cover Letter:
{cover_letter}

Analyze the cover letter and return:

1. Strengths — <bullet points>
2. Gaps — <bullet points>
3. Recommendations — <bullet points>
4. Score — <number>/10 — <short explanation>

At the end of your response, also return these two lines in this exact simple format:

Score: <number only>
Weakness: <one-sentence summary of the biggest issue>
"""
)

rewriter_template = PromptTemplate(
    input_variables=["cover_letter", "tone", "weakness"],
    template="""
You are a professional job‑application rewriter. Your task is to improve the cover letter while keeping the candidate's authentic voice and intent.

Tone to use: {tone}

Original Cover Letter:
{cover_letter}

Primary Weakness to Fix:
{weakness}

Rewrite the cover letter so that it:
- Fixes the identified weakness directly
- Strengthens clarity, flow, and relevance
- Highlights the candidate’s value more effectively
- Uses the specified tone consistently
- Removes filler, clichés, and generic statements
- Sounds polished, confident, and human

Return the final rewritten cover letter in this structure:

[Improved Cover Letter — 3–5 short paragraphs, concise and compelling]
"""
)

formatter_template = PromptTemplate(
    input_variables=["cover_letter"],
    template="""
You are a professional document formatter. Your job is to take the final cover letter and format it cleanly so it is ready to copy and paste into a job application.

Your formatting must:
- Use clear section spacing
- Use short, readable paragraphs
- Remove any leftover artifacts or template markers
- Ensure consistent tone, punctuation, and line breaks
- Make the letter look polished and professional

Do NOT change the meaning or content of the cover letter. Only improve structure, readability, and presentation.

Do not write a new letter. Do not use placeholder brackets. Use the exact content from the cover letter provided and only clean the formatting.
Cover Letter to format:
{cover_letter}
"""
)


def run_pipeline(job_description, background):
    memory = load_memory()
    tone = pick_tone(memory, TONES)
    print(f"Tone: {tone}")


    analyst_response = llm.invoke(
        analyst_template.format(job_description=job_description)
    ).content.strip()
    
    print(f"Requirements:\n{analyst_response}")
    
    
    matcher_response = llm.invoke(
        matcher_template.format(background=background, requirements=analyst_response)
    ).content.strip()
    
    print(f"Match:\n{matcher_response}")
    
    writer_response = llm.invoke(
        writer_template.format(tone=tone, job_description=job_description, requirements=analyst_response, background=background)
    ).content.strip()
    
    print(f"Cover Letter:\n{writer_response}")
    
    critic_response = llm.invoke(
        critic_template.format(job_description=job_description, cover_letter=writer_response)
    ).content.strip()
    
    print(f"Critic:\n{critic_response}")
    
    score = 5
    weakness = ""

    for line in critic_response.split("\n"):
        line = line.strip()
        if line.startswith("Score:"):
            try:
                score = int(''.join(filter(str.isdigit, line)))
            except:
                score = 5
        if line.startswith("Weakness:"):
            weakness = line.replace("Weakness:", "").strip()
    
    rewriter_response = llm.invoke(
        rewriter_template.format(tone=tone, cover_letter=writer_response, weakness=weakness)
    ).content.strip()
    
    print(f"Rewriter:\n{rewriter_response}")
    
    formatter_response = llm.invoke(
        formatter_template.format(cover_letter=rewriter_response)
    ).content.strip()
    
    print(f"Formatter:\n{formatter_response}")
    
    if tone not in memory:
        memory[tone] = {"total_score": 0, "count": 0}
    
    memory[tone]["total_score"] += score
    memory[tone]["count"] += 1
    
    save_memory(memory)
    
    return formatter_response


if __name__ == "__main__":
    job_description = """
    Looking for a Python developer for our AI team.
    Must have: Python, APIs, teamwork, fast learner.
    AI tools experience is a plus.
    """

    run_pipeline(job_description, background)

    