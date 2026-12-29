# THE TEST DATA: 14 questions for the career consultant agent.
#
# One test case has four parts:
#   query             what the user writes
#   expected_tool     the tool that the agent should call. None = it should answer without a tool
#   expected_params   the text that must be in the parameters of the tool call. We write down only what the
#                     question clearly says. None = no parameters expected, or nothing that we can check
#   difficulty        easy, medium, hard or edge_case
#
# A good test dataset covers many situations, with different difficulty:
#   easy        Clear intent, and it is obvious which tool fits.
#   medium      Indirect phrasing, or misleading keywords. Example: the user writes "search", but
#               wants to know a salary.
#   hard        Two intents in one question, so more than one tool could fit.
#   edge_case   No tool should be called.
#
# Easy cases show that the basics work. Hard cases show where the agent struggles.
# Always include questions where NO tool is expected. Otherwise you never notice an agent that calls
# a tool for everything.

TEST_CASES = [
    # ---------- EASY: clear intent, obvious tool ----------
    {
        "query": "Average salary for data scientist in Berlin?",
        "expected_tool": "compare_salaries",
        "expected_params": {"role": "data scientist", "location": "Berlin"},
        "difficulty": "easy",
    },
    {
        "query": "Find me ML engineer jobs in London",
        "expected_tool": "search_jobs",
        "expected_params": {"role": "ML engineer", "location": "London"},
        "difficulty": "easy",
    },
    {
        "query": (
            "Review my resume? Here it is: "
            "Experienced data scientist with 5 years in ML. "
            "Skills: Python, TensorFlow, SQL. "
            "Previous role: Senior Analyst at DataCorp."
        ),
        "expected_tool": "analyze_resume",
        "expected_params": None,  # the resume is free text, so we can't compare it exactly
        "difficulty": "easy",
    },

    # ---------- MEDIUM: indirect phrasing, misleading keywords ----------
    {
        "query": (
            "Thinking about moving to Berlin, wondering what people "
            "like me make — I do data science"
        ),
        "expected_tool": "compare_salaries",
        "expected_params": None,
        "difficulty": "medium",
    },
    {
        "query": "Friend told me to fix my CV. 3 years Python/ML at Google.",
        "expected_tool": "analyze_resume",
        "expected_params": None,
        "difficulty": "medium",
    },
    {
        # The word "search" is a trap: search_jobs is the wrong tool here.
        "query": "Can you search for how much a product manager earns?",
        "expected_tool": "compare_salaries",
        "expected_params": None,
        "difficulty": "medium",
    },
    {
        "query": "What skills should I learn for ML engineering?",
        "expected_tool": None,
        "expected_params": None,
        "difficulty": "medium",
    },

    # ---------- HARD: two intents in one question, more than one tool could fit ----------
    {
        "query": "Need to know about ML engineer positions and their pay in Amsterdam",
        "expected_tool": "compare_salaries",
        "expected_params": None,
        "difficulty": "hard",
    },
    {
        "query": "Compare the job markets in Berlin and London for data scientists",
        "expected_tool": "search_jobs",
        "expected_params": None,
        "difficulty": "hard",
    },
    {
        "query": "Resume: Python, SQL, 2 years. What salary should I expect?",
        "expected_tool": "compare_salaries",
        "expected_params": None,
        "difficulty": "hard",
    },
    {
        "query": "Tell me everything about data engineering in Munich",
        "expected_tool": "search_jobs",
        "expected_params": None,
        "difficulty": "hard",
    },

    # ---------- EDGE CASES: no tool should be called ----------
    {
        "query": "I hate my job. Help me.",
        "expected_tool": None,
        "expected_params": None,
        "difficulty": "edge_case",
    },
    {
        "query": "What's hot in the tech job market right now?",
        "expected_tool": None,
        "expected_params": None,
        "difficulty": "edge_case",
    },
    {
        "query": "Tell me a joke",
        "expected_tool": None,
        "expected_params": None,
        "difficulty": "edge_case",
    },
]

# CHOOSING YOUR OWN TEST QUESTIONS
# If the agent does not call a tool, maybe the question is too simple: the model thinks that it can
# answer without help. Then change CAREER_AGENT_PROMPT in main.py. But also write tricky questions, that
# are close to the mistakes your real application could make. The right test questions depend on how YOU
# want your agent to behave.
