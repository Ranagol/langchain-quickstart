# EDD: all settings that we may change between two runs, in one place. The other files import them.
#
# Change only ONE setting between two runs. The settings are saved together with the scores, so that
# we can see later which change made the scores better or worse.

# ---------- RETRIEVAL ----------

# In books this is called "top k".
CHUNKS_PER_QUESTION = 1

CHARACTERS_PER_CHUNK = 850
OVERLAPPING_CHARACTERS = 150  # the end of one chunk is repeated at the start of the next one

EMBEDDING_MODEL_NAME = "google/gemini-embedding-2"

# ---------- GENERATION ----------

CHAT_MODEL_NAME = "anthropic/claude-sonnet-5.5"

# The model already knows this movie. The system message forbids it to use that knowledge, so the
# answer really comes from our text, from our RAG.
SYSTEM_MESSAGE = (
    "Answer the question using only the context. Answer in one or two short sentences. "
    "If the answer is not in the context, say \"I don't know\"."
)

# Yes, the selected chunks are sent to the llm inside the HumanMessage
HUMAN_MESSAGE = "Context:\n{context}\nQuestion: {question}"

# ---------- JUDGE ----------
# Keep these the same in all runs. With another judge, we can't compare the scores.

JUDGE_MODEL_NAME = "anthropic/claude-haiku-5.5"
PENALIZE_AMBIGUOUS_CLAIMS = True  # makes the faithfulness metric stricter, see evaluation_metrics.py

# This is for the GEval Correctness
# What the judge has to do for the correctness metric, in our own words. GEval could write these steps
# itself, but then they could be different in every run, and we could not compare the scores.
CORRECTNESS_STEPS = [
    "List all facts in the expected output.",
    "Check for every fact whether the actual output contains it too. Different words are fine.",
    "Lower the score for every missing fact, in proportion to the number of facts.",
    "Lower the score strongly if the actual output contradicts the expected output.",
    "Do not lower the score for extra details that do not contradict the expected output.",
    ("If the expected output is \"I don't know\", give the full score only if the actual output also says "
    "that it does not know."),
]

# ---------- SAVED WITH THE SCORES ----------
# A new setting above must be added here too. Otherwise it is missing in the scores file.

RUN_SETTINGS = {
    # RETRIEVAL
    "chunks_per_question": CHUNKS_PER_QUESTION,
    "characters_per_chunk": CHARACTERS_PER_CHUNK,
    "overlapping_characters": OVERLAPPING_CHARACTERS,
    "embedding_model": EMBEDDING_MODEL_NAME,

    # GENERATION
    "chat_model": CHAT_MODEL_NAME,
    "system_message": SYSTEM_MESSAGE,
    "human_message": HUMAN_MESSAGE,

    # JUDGE
    "judge_model": JUDGE_MODEL_NAME,
    "penalize_ambiguous_claims": PENALIZE_AMBIGUOUS_CLAIMS,
    "correctness_steps": CORRECTNESS_STEPS,
}
