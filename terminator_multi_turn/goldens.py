# The goldens: test conversations with the correct facts, written by hand from terminator_2.txt.
# The RAG sees only the questions (turns). The judge uses the correct facts (expected_outcome).
#
# Single turn: one Golden = one question and its correct answer (expected_output).
# Multi-turn:  one ConversationalGolden = all questions of one conversation, and one text with the
#              correct facts for the whole conversation (expected_outcome).
#
# The first question of each conversation is clear on its own. The next questions are not: "it" and
# "she" make sense only if the RAG remembers what was said before. This is what we want to test.

from deepeval.dataset import ConversationalGolden
from deepeval.test_case import Turn

GOLDENS = [
    ConversationalGolden(
        scenario="The user asks about the T-1000.",
        turns=[
            Turn(role="user", content="Who is the T-1000?"),
            Turn(role="user", content="What can it not turn into?"),
            Turn(role="user", content="How is it destroyed?"),
        ],
        expected_outcome=(
            "The T-1000 is the villain of the movie, a more advanced machine than the T-800. "
            "It cannot turn into a gun or a bomb, because these have moving parts and chemicals. "
            "The T-800 shoots a grenade into the T-1000, and it falls into the molten steel."
        ),
        user_description=None,  # not used here, but the type checker asks for it
        multimodal=False,  # text only, no images
    ),
    ConversationalGolden(
        scenario="The user asks about Sarah Connor.",
        turns=[
            Turn(role="user", content="Who is Sarah Connor?"),
            Turn(role="user", content="Where is she locked up?"),
            Turn(role="user", content="How does she open the lock of her room?"),
        ],
        expected_outcome=(
            "Sarah Connor is the mother of John Connor. "
            "She is locked up in the Pescadero State Hospital. "
            "Sarah opens the lock with a paper clip."
        ),
        user_description=None,
        multimodal=False,
    ),
]
