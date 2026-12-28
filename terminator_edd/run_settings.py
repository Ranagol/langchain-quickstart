# EDD: all settings that we may change between two runs. They are saved together with the scores, so
# that we can see later which change made the scores better or worse.
#
# Don't change the values here. They come from the files where the settings are used.

from augment_prompt import HUMAN_MESSAGE, SYSTEM_MESSAGE
from evaluation_metrics import CORRECTNESS_STEPS, JUDGE_MODEL_NAME, PENALIZE_AMBIGUOUS_CLAIMS
from generate_answer import CHAT_MODEL_NAME
from retrieve_chunks import CHUNKS_PER_QUESTION
from split_into_chunks import CHARACTERS_PER_CHUNK, OVERLAPPING_CHARACTERS
from store_in_chroma import EMBEDDING_MODEL_NAME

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

    # JUDGE: keep these the same in all runs. With another judge, we can't compare the scores.
    "judge_model": JUDGE_MODEL_NAME,
    "penalize_ambiguous_claims": PENALIZE_AMBIGUOUS_CLAIMS,
    "correctness_steps": CORRECTNESS_STEPS,
}
