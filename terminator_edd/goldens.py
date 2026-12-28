# The goldens: test questions with the correct answers, written by hand from terminator_2.txt.
# The RAG sees only the question (input). The judge uses the correct answer (expected_output).

from deepeval.dataset import Golden

GOLDENS = [
    Golden(
        input="How is the T-1000 destroyed?",
        expected_output="The T-800 shoots a grenade into the T-1000, and it falls into the molten steel.",
        multimodal=False,
    ),
    # Our text does not say this, but the chat model probably knows it. If it answers with a name, it
    # used its own knowledge. Some scores can be low here, even when "I don't know" is correct: there
    # is no useful chunk to find, and "I don't know" does not really answer the question.
    Golden(
        input="Who composed the music of the movie?",
        expected_output="I don't know.",
        multimodal=False,
    ),
    # Three harder questions: the answer is spread over several places in the text, so the RAG has to
    # find several chunks. This is where we hope to see a weakness.
    Golden(
        input="Which vehicles does the T-1000 use during the movie?",
        expected_output=(
            "It uses a police car, a big truck, a police helicopter and a truck full of liquid nitrogen."
        ),
        multimodal=False,
    ),
    Golden(
        input="How does Sarah's opinion of the T-800 change?",
        expected_output=(
            "At first she is terrified, because a Terminator with the same face tried to kill her in 1984. "
            "Later she thinks that it is the best father John ever had."
        ),
        multimodal=False,
    ),
    Golden(
        input="Where do the chip and the metal arm come from, and what happens to them?",
        expected_output=(
            "They come from the first Terminator, which was destroyed in 1984. The heroes steal them from "
            "the Cyberdyne building, and John throws them into the molten steel."
        ),
        multimodal=False,
    ),
]
