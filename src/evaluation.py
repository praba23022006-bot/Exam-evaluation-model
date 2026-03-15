import requests
def evaluate_with_ai(student_answer, key_answer, rubrics):

    prompt = f"""
    You are an academic answer evaluation system for Tamil language exam papers.

    Evaluate the student's answer based on the provided key answer and rubric.

    Key Answer:
    {key_answer}

    Student Answer:
    {student_answer}

    Rubric:
    {rubrics}

    Evaluation Requirements:
    1. Check if the student answer conveys the correct meaning.
    2. Identify spelling mistakes in Tamil.
    3. Compare the answer with the key answer for correctness.
    4. Evaluate according to the rubric marks distribution.
    5. Allocate marks for each rubric criterion.
    6. Provide a short justification for the marks given.

    Output Format:
    Return the evaluation as a table with the following columns:

    | Criteria | Max Marks | Marks Awarded | Explanation |
    |----------|-----------|---------------|-------------|

    Criteria should include:
    - Content Correctness
    - Meaning Similarity
    - Key Concept Coverage
    - Spelling Accuracy
    - Overall Answer Quality

    At the end provide:

    Total Marks: X / Total
    Overall Justification: (2–3 sentences explaining the evaluation)

    Important:
    Be fair in marking. Allow partial marks if the answer meaning is correct but wording differs.
    Do not penalize for minor spelling mistakes if the meaning is clear."""

    response = requests.post(
        "PUTER_API_ENDPOINT",
        json={"prompt": prompt}
    )

    return response.json()