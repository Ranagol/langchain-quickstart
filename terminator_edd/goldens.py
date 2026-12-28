# The goldens: test questions with the correct answers, written by hand from terminator_2.txt.
# The RAG sees only the question (input). The judge uses the correct answer (expected_output).

from deepeval.dataset import Golden

GOLDENS = [
    # SIMPLE: the whole answer is in one place in the text. We expect high scores. If they drop after a
    # change, the change broke something that worked before.
    Golden(
        input="How is the T-1000 destroyed?",
        expected_output="The T-800 shoots a grenade into the T-1000, and it falls into the molten steel.",
        multimodal=False,
    ),
    # TRAP, the answer is missing: our text does not say this, but the chat model probably knows it.
    # If it answers with a name, it used its own knowledge. Some scores can be low here, even when
    # "I don't know" is correct: there is no useful chunk to find, and "I don't know" does not really
    # answer the question. Only the correctness should be high.
    Golden(
        input="Who composed the music of the movie?",
        expected_output="I don't know.",
        multimodal=False,
    ),
    # TRAP, the answer is spread out: the four vehicles are in different parts of the text. With 3 chunks
    # per question, the RAG must find exactly the right 3. We expect a low contextual recall and a low
    # correctness, because one or more vehicles may be missing.
    Golden(
        input="Which vehicles does the T-1000 use during the movie?",
        expected_output=(
            "It uses a police car, a big truck, a police helicopter and a truck full of liquid nitrogen."
        ),
        multimodal=False,
    ),
    # SMALL TRAP, the answer has two parts: what Sarah thinks first, and what she thinks later. Both parts
    # are close together in the text, so they are easy to find. But the answer may contain only one of
    # them, and then the correctness drops.
    Golden(
        input="How does Sarah's opinion of the T-800 change?",
        expected_output=(
            "At first she is terrified, because a Terminator with the same face tried to kill her in 1984. "
            "Later she thinks that it is the best father John ever had."
        ),
        multimodal=False,
    ),
    # TRAP, two questions in one: where the parts come from, and what happens to them. The answer is spread
    # over at least two chunks. If one is not found, we expect a low contextual recall and correctness.
    Golden(
        input="Where do the chip and the metal arm come from, and what happens to them?",
        expected_output=(
            "They come from the first Terminator, which was destroyed in 1984. The heroes steal them from "
            "the Cyberdyne building, and John throws them into the molten steel."
        ),
        multimodal=False,
    ),
]
