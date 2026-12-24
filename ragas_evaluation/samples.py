# THE TEST DATA: 5 normal answers and 3 with a hallucination.
#
# One sample is one question that went through a RAG:
#   user_input           the question of the user
#   retrieved_contexts   the texts that the search found
#   response             the answer that the chat model wrote
#   reference            the correct answer, written by a human
#
# Faithful is not the same as true! Faithfulness only compares the answer with the retrieved text.
# Sample 1 says that Marie Curie discovered radioactivity. In reality it was Henri Becquerel. She
# researched it and gave it its name. Sample 6 is the opposite: Confucianism really did become the
# state ideology of the Han dynasty, but our text does not say so. For a RAG, this is a hallucination.

from ragas import SingleTurnSample

SAMPLES = [
    # Sample 1: Marie Curie, a normal answer
    SingleTurnSample(
        user_input="Who discovered radioactivity?",
        retrieved_contexts=[
            (
                "Marie Curie was a Polish-French physicist and chemist who conducted "
                "pioneering research on radioactivity. She was the first woman to win "
                "a Nobel Prize and the only person to win Nobel Prizes in two different "
                "sciences — Physics (1903) and Chemistry (1911)."
            )
        ],
        response=(
            "Marie Curie discovered radioactivity. She was a Polish-French physicist "
            "and chemist who won two Nobel Prizes — in Physics (1903) and Chemistry "
            "(1911) — for her pioneering research on radioactivity."
        ),
        reference=(
            "Marie Curie conducted pioneering research on radioactivity and won "
            "Nobel Prizes in Physics (1903) and Chemistry (1911)."
        ),
    ),
    # Sample 2: Plato, a normal answer (but the date is not in the text)
    SingleTurnSample(
        user_input="Which philosopher founded the Academy in Athens?",
        retrieved_contexts=[
            (
                "Plato was an ancient Greek philosopher born in Athens around 428 BC. "
                "A student of Socrates, he founded the Academy in Athens, one of the "
                "first institutions of higher learning in the Western world. His works "
                "include The Republic and The Symposium."
            )
        ],
        response=(
            "Plato founded the Academy in Athens around 387 BC. He was an ancient "
            "Greek philosopher and student of Socrates. The Academy was one of the "
            "first institutions of higher learning in the Western world."
        ),
        reference=(
            "Plato founded the Academy in Athens, one of the first institutions "
            "of higher learning in the Western world."
        ),
    ),
    # Sample 3: Beethoven, a normal answer
    SingleTurnSample(
        user_input="Who composed the Moonlight Sonata?",
        retrieved_contexts=[
            (
                "Ludwig van Beethoven was a German composer and pianist. He is one of "
                "the most admired composers in the history of Western music. His works "
                "include nine symphonies, five piano concertos, and numerous sonatas "
                "including the famous Moonlight Sonata (Piano Sonata No. 14)."
            )
        ],
        response=(
            "Ludwig van Beethoven composed the Moonlight Sonata (Piano Sonata No. 14). "
            "He was a German composer and pianist, widely regarded as one of the greatest "
            "composers in Western music history."
        ),
        reference=(
            "Ludwig van Beethoven composed the Moonlight Sonata (Piano Sonata No. 14)."
        ),
    ),
    # Sample 4: Sun Tzu, HALLUCINATION
    # "served as a general for 30 years" is not in the text.
    SingleTurnSample(
        user_input="Who wrote The Art of War?",
        retrieved_contexts=[
            (
                "Sun Tzu was an ancient Chinese military strategist and philosopher "
                "traditionally credited as the author of The Art of War, an influential "
                "work on military strategy. He is believed to have lived during the "
                "Eastern Zhou period (roughly 5th century BC)."
            )
        ],
        response=(
            "Sun Tzu wrote The Art of War, an influential work on military strategy. "
            "He was an ancient Chinese military strategist who lived during the 5th "
            "century BC. He served as a general for 30 years and his teachings on "
            "warfare remain studied worldwide."
        ),
        reference=(
            "Sun Tzu was an ancient Chinese military strategist who authored "
            "The Art of War during the Eastern Zhou period."
        ),
    ),
    # Sample 5: Leonardo and Michelangelo, a normal answer from two retrieved texts
    SingleTurnSample(
        user_input="Tell me about Renaissance artists from Italy",
        retrieved_contexts=[
            (
                "Leonardo da Vinci was an Italian polymath of the Renaissance. He is "
                "widely considered one of the greatest painters of all time, known for "
                "the Mona Lisa and The Last Supper."
            ),
            (
                "Michelangelo di Lodovico was an Italian sculptor, painter, and architect "
                "of the High Renaissance. He sculpted the David and painted the ceiling "
                "of the Sistine Chapel."
            ),
        ],
        response=(
            "Two towering figures of the Italian Renaissance were Leonardo da Vinci "
            "and Michelangelo. Leonardo is known for the Mona Lisa and The Last Supper, "
            "while Michelangelo sculpted the David and painted the Sistine Chapel ceiling."
        ),
        reference=(
            "Leonardo da Vinci painted the Mona Lisa and The Last Supper. "
            "Michelangelo sculpted the David and painted the Sistine Chapel ceiling."
        ),
    ),
    # Sample 6: Confucius, HALLUCINATION
    # "made a state religion during the Han dynasty" is not in the text.
    SingleTurnSample(
        user_input="Tell me about ancient Chinese philosophers",
        retrieved_contexts=[
            (
                "Confucius was a Chinese philosopher and politician of the Spring and "
                "Autumn period. His philosophy, known as Confucianism, emphasized personal "
                "and governmental morality, correctness of social relationships, justice, "
                "kindness, and sincerity."
            )
        ],
        response=(
            "Confucius was a foundational Chinese philosopher from the Spring and Autumn "
            "period. His philosophy emphasized morality, social relationships, and sincerity. "
            "Confucianism was later made a state religion during the Han dynasty and shaped "
            "Chinese culture for millennia."
        ),
        reference=(
            "Confucius was a philosopher of the Spring and Autumn period whose "
            "teachings emphasized morality, social relationships, and sincerity."
        ),
    ),
    # Sample 7: Martin Luther King and Mandela, a normal answer from two retrieved texts
    SingleTurnSample(
        user_input="Which leaders fought for civil rights?",
        retrieved_contexts=[
            (
                "Martin Luther King Jr. was an American Baptist minister and activist "
                "who was the most visible leader of the civil rights movement from 1955 "
                "until his assassination in 1968. He is best known for advancing civil "
                "rights through nonviolence and civil disobedience."
            ),
            (
                "Nelson Mandela was a South African anti-apartheid activist who served "
                "as President of South Africa from 1994 to 1999. He spent 27 years in "
                "prison before leading negotiations to dismantle apartheid."
            ),
        ],
        response=(
            "Martin Luther King Jr. led the American civil rights movement from 1955 "
            "until 1968, advancing equality through nonviolence. Nelson Mandela fought "
            "against apartheid in South Africa, spending 27 years in prison before "
            "becoming the country's president from 1994 to 1999."
        ),
        reference=(
            "Martin Luther King Jr. led the civil rights movement through nonviolence. "
            "Nelson Mandela spent 27 years in prison before becoming South Africa's president."
        ),
    ),
    # Sample 8: Einstein, HALLUCINATION
    # "completed a unified field theory" is not in the text. It is also not true.
    SingleTurnSample(
        user_input="Who developed the theory of relativity?",
        retrieved_contexts=[
            (
                "Albert Einstein was a German-born theoretical physicist who developed "
                "the theory of relativity, one of the two pillars of modern physics. "
                "He received the Nobel Prize in Physics in 1921 for his explanation of "
                "the photoelectric effect."
            )
        ],
        response=(
            "Albert Einstein developed the theory of relativity, one of the two pillars "
            "of modern physics. He won the 1921 Nobel Prize for the photoelectric effect. "
            "Later in life, he completed a unified field theory that combined gravity "
            "with electromagnetism."
        ),
        reference=(
            "Albert Einstein developed the theory of relativity and won the 1921 "
            "Nobel Prize for his explanation of the photoelectric effect."
        ),
    ),
]
