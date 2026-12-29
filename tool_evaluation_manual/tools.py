# The three tools of the career consultant agent.
#
# They return invented data. That is fine here: we test which tool the agent CHOOSES, not what the tool
# returns.
#
# The agent sees only the tool name, the parameters and the docstring (the text in """). So a clear
# docstring helps the agent to choose the right tool.

import json

from langchain_core.tools import tool


@tool
def search_jobs(
        role: str,
        location: str
) -> str:
    """Search for job openings matching a specific role and location.

    It returns single job openings. It does not show market trends.
    """
    return json.dumps({
        "jobs": [
            {"title": f"Senior {role}", "company": "TechCorp", "location": location},
            {"title": role, "company": "DataInc", "location": location},
        ]
    })


@tool
def compare_salaries(
        role: str,
        location: str
) -> str:
    """Compare average salaries for a given role in a specific location."""
    return json.dumps({
        "role": role,
        "location": location,
        "average_salary": 78500,
        "currency": "EUR",
        "range": {"min": 65000, "max": 92000},
    })


@tool
def analyze_resume(resume_text: str) -> str:
    """Analyze a resume and provide improvement suggestions.

    A short description of someone's experience is enough.
    """
    return json.dumps({
        "score": 7,
        "suggestions": [
            "Add more quantifiable achievements",
            "Include relevant certifications",
        ],
    })


# GOOD TO KNOW: ROUTER MODELS
# Different models have different accuracy and cost. Choosing a tool does not need a very intelligent
# model: it only matches a question to a list of tools. So there are very small "router" models that do
# only this. Some choose tools as well as the best big models, and make agents cheaper and faster.
#
# Benchmarks (public tests to compare models) for choosing tools:
# - MetaTool: https://openreview.net/forum?id=R0c2qtalgG
# - τ²-Bench Telecom, Terminal-Bench Hard and GDPval-AA also test tool selection. Artificial Analysis
#   uses them to compare LLMs:
#   https://artificialanalysis.ai/methodology/intelligence-benchmarking#artificial-analysis-intelligence-index
