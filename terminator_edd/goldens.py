# The goldens: test questions with the correct answers, written by hand from terminator_2.txt.
# The RAG sees only the question (input). The judge uses the correct answer (expected_output).

from deepeval.dataset import Golden

GOLDENS = [
    Golden(
        input="What can the T-1000 not turn into?",
        expected_output="It cannot turn into a gun or a bomb, because these have moving parts and chemicals.",
        multimodal=False,  # text only, no images
    ),
    Golden(
        input="How does Sarah open the lock of her room in the hospital?",
        expected_output="Sarah opens the lock with a paper clip.",
        multimodal=False,
    ),
    Golden(
        input="What is the real name of the dog?",
        expected_output="The real name of the dog is Max.",
        multimodal=False,
    ),
    Golden(
        input="How is the T-1000 destroyed?",
        expected_output="The T-800 shoots a grenade into the T-1000, and it falls into the molten steel.",
        multimodal=False,
    ),
    Golden(
        input="Who is the real father of John Connor?",
        expected_output="Kyle Reese, a soldier from the future who died in 1984.",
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
]
