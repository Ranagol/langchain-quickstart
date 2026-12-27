# Ragas guide

A small dictionary for looking things up while you build and test a RAG. It covers the 20% of ragas
that you need for 80% of the work. Checked with ragas 0.4.4.

**How to use it:** find the name you need in the table, and jump to its entry. All code examples use
the names from the [starter script](#starter-script), for example `judge_model` and `sun_tzu_sample`.

| Name | What it is, in one line |
|---|---|
| [`AnswerRelevancy`](#answerrelevancy) | Metric: does the answer fit the question? |
| [`ContextPrecision`](#contextprecision) | Metric: are the useful texts at the top? |
| [`ContextRecall`](#contextrecall) | Metric: did the search find everything we need? |
| [`DiscreteMetric`](#discretemetric) | Your own question for the judge, answered with a word and a reason |
| [`evaluate()`](#evaluate) | Scores many samples with many metrics |
| [`EvaluationDataset`](#evaluationdataset) | The box that holds all your samples |
| [`EvaluationResult`](#evaluationresult) | What `evaluate()` gives back: all the scores |
| [`Faithfulness`](#faithfulness) | Metric: does the answer invent facts? |
| [`LangchainEmbeddingsWrapper`](#langchainembeddingswrapper) | Makes a LangChain embedding model usable in ragas |
| [`llm_factory()`](#llm_factory) | Builds the judge |
| [`MultiTurnSample`](#multiturnsample) | Test data: one whole conversation |
| [`SingleTurnSample`](#singleturnsample) | Test data: one question with one answer |
| [`single_turn_score()`](#single_turn_score) | Scores one sample with one metric |

Also here: [which metric do I need?](#which-metric-do-i-need) · [starter script](#starter-script) ·
[when something goes wrong](#when-something-goes-wrong)

---

## Words to know first

| Word | Meaning |
|---|---|
| **RAG** | An app that first searches your documents, and then lets an LLM answer with the texts it found. |
| **Retrieval** | The search step of a RAG. |
| **Generation** | The writing step of a RAG: the LLM writes the answer. |
| **Chunk** | A small piece of a document. The search finds chunks, not whole documents. |
| **Context** | The chunks that the search found for one question. |
| **Response** | The answer that your RAG wrote. |
| **Reference** | The correct answer, written by a person. You compare with it. |
| **Claim** | One single fact in a text. "Plato was a Greek philosopher born in Athens" has three claims: he was Greek, he was a philosopher, he was born in Athens. |
| **Hallucination** | A claim that the LLM invented. In a RAG: a claim that is not in the context. |
| **Judge** | An LLM that checks the answers of your RAG. This idea is called "LLM as a judge". |
| **Metric** | One thing that you measure, for example faithfulness. |
| **Score** | The result of a metric. For the four main metrics it goes from 0 (bad) to 1 (good). |
| **Sample** | One test case: a question together with everything that belongs to it. |
| **Turn** | One round in a chat: the user writes, and the AI answers. |
| **Embedding** | A text turned into a list of numbers (a vector). Texts with a similar meaning get similar numbers. |
| **Cosine similarity** | A number that says how similar two vectors are. Close to 1 means: almost the same meaning. |

---

## Which metric do I need?

A RAG can fail in two places. First look at which half is broken, then repair only that half.

| Your question | Metric | Checks | Needs a reference? |
|---|---|---|---|
| Does my LLM invent facts? | `Faithfulness` | generation | no |
| Does the answer fit the question? | `AnswerRelevancy` | generation | no |
| Are the useful chunks at the top? | `ContextPrecision` | retrieval | **yes** |
| Did the search find everything? | `ContextRecall` | retrieval | **yes** |
| Something else, with a clear yes or no | `DiscreteMetric` | what you want | you decide |

**No references yet?** Start with faithfulness and answer relevancy. They work without a reference, so
you can use them today. Then write references for 10 to 20 typical questions, and add the other two.

**How to read the four scores together:**

| What you see | What it means | What to repair |
|---|---|---|
| Recall low | The information was not found. | The search: more documents, other chunks, more chunks per question |
| Recall high, precision low | The information was found, but useless chunks are above it. | The search: chunk size, embedding model |
| Recall high, faithfulness low | The right text was there, but the LLM added its own facts. | The prompt: "use only the context", or another model |
| Faithfulness high, relevancy low | The answer is not invented, but it misses the question. | The prompt, or the retrieved chunks |
| Everything high, but the answer is wrong | Your documents are wrong, or the reference is. | The documents. Ragas cannot see this. |

---

## Starter script

The smallest complete evaluation. Install ragas with `uv add ragas`, and run your script with:

```bash
uv run --env-file .env python -W ignore your_script.py
```

`-W ignore` hides warnings. See [old and new names](#old-and-new-names).

```python
import os
from typing import cast

from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from pydantic import SecretStr
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.dataset_schema import EvaluationResult
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

# 1. The judge
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)
judge_model = llm_factory("anthropic/claude-sonnet-5.5", client=openrouter_client)

# 2. The embedding model. Only AnswerRelevancy needs it.
langchain_embedding_model = OpenAIEmbeddings(
    model="google/gemini-embedding-2",
    base_url="https://openrouter.ai/api/v1",
    api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
    check_embedding_ctx_length=False,
)
embedding_model = LangchainEmbeddingsWrapper(langchain_embedding_model)

# 3. The test data
sun_tzu_sample = SingleTurnSample(
    user_input="Who wrote The Art of War?",
    retrieved_contexts=[
        "Sun Tzu was an ancient Chinese military strategist, credited as the author of The Art of War."
    ],
    response="Sun Tzu wrote The Art of War. He served as a general for 30 years.",
    reference="Sun Tzu wrote The Art of War.",
)
evaluation_dataset = EvaluationDataset(samples=[sun_tzu_sample])

# 4. The metrics
ragas_metrics = [
    Faithfulness(llm=judge_model),
    AnswerRelevancy(llm=judge_model, embeddings=embedding_model),
    ContextPrecision(llm=judge_model),
    ContextRecall(llm=judge_model),
]

# 5. The evaluation. This line calls the LLM and costs money.
# cast() only tells the editor which type we get. It does nothing when the script runs.
evaluation_result = cast(EvaluationResult, evaluate(dataset=evaluation_dataset, metrics=ragas_metrics))

# 6. The scores
print(evaluation_result)
print(evaluation_result.to_pandas())
```

How the parts belong together:

```
question, context,   →  SingleTurnSample  →  EvaluationDataset ─┐
response, reference                                             ├→  evaluate()  →  EvaluationResult
LLM                  →  llm_factory()     →  metrics ───────────┘
```

---

# The dictionary

## `AnswerRelevancy`

**Question:** Does the answer fit the question?
**Checks:** generation
**Needs:** `user_input`, `response`, and an embedding model

```python
answer_relevancy = AnswerRelevancy(llm=judge_model, embeddings=embedding_model, strictness=3)
```

**How the score is calculated:**

1. The judge reads **only the answer**, and guesses which question it belongs to. It does this
   `strictness` times (normally 3).
2. The embedding model turns the real question and every guessed question into vectors.
3. Every guessed question is compared with the real one (cosine similarity).
4. The score is the average.

```
score = average similarity between the real question and the guessed questions
```

**Example:** the real question is "Who wrote The Art of War?"

| Guessed question | Similarity |
|---|---|
| "Who wrote The Art of War?" | 1.00 |
| "Who is the author of The Art of War?" | 0.95 |
| "Who was Sun Tzu?" | 0.75 |

Score = (1.00 + 0.95 + 0.75) / 3 = **0.90**

**Special rule:** if the answer avoids the question ("I don't know"), the score is **0**. This is also
true when "I don't know" is the right thing to say! So a RAG that is honest can get low scores here.

**Low score, what now?** Read the answer. Does it talk about something else, or add a lot of extra
information? Then make the prompt clearer ("answer only the question"). If the answer is "I don't know",
look at context recall: maybe the search found nothing useful.

**It cannot tell you** if the answer is true. An invented answer can fit the question perfectly.

---

## `ContextPrecision`

**Question:** Are the useful chunks at the top of the search results?
**Checks:** retrieval
**Needs:** `user_input`, `retrieved_contexts`, `reference`

```python
context_precision = ContextPrecision(llm=judge_model)
```

**How the score is calculated:**

1. For every chunk, the judge decides: was it useful for the reference answer? Yes (1) or no (0).
2. For every **useful** chunk, calculate: useful chunks up to here / all chunks up to here.
3. The score is the average of these numbers.

```
score = sum of these numbers / number of useful chunks
```

**Example:** the search found three chunks. Two are useful, one is not. Only the order changes:

| Order | Calculation | Score |
|---|---|---|
| useful, useful, useless | (1/1 + 2/2) / 2 | **1.00** |
| useful, useless, useful | (1/1 + 2/3) / 2 | **0.83** |
| useless, useful, useful | (1/2 + 2/3) / 2 | **0.58** |
| useless, useless, useless | no useful chunk | **0.00** |

Look at the first row: a useless chunk at the **end** does not lower the score. This metric is about the
order. With only one chunk, the score can only be 1 or 0.

**Low score, what now?** The search puts useless chunks first. Try another chunk size, another embedding
model, or a reranker (a second model that sorts the search results again).

**It cannot tell you** if something is missing. That is the job of [`ContextRecall`](#contextrecall).

---

## `ContextRecall`

**Question:** Did the search find everything we need for the correct answer?
**Checks:** retrieval
**Needs:** `user_input`, `retrieved_contexts`, `reference`

```python
context_recall = ContextRecall(llm=judge_model)
```

**How the score is calculated:**

1. The judge takes the **reference**, sentence by sentence.
2. For every sentence it decides: can we find this in the context? Yes (1) or no (0).

```
score = sentences found in the context / all sentences in the reference
```

**Example:** the context is "Sun Tzu was an ancient Chinese military strategist, credited as the author of
The Art of War."

| Sentence in the reference | In the context? |
|---|---|
| "Sun Tzu wrote The Art of War." | 1 |
| "He was a military strategist." | 1 |
| "He lived in the 5th century BC." | 0 |

Score = 2 / 3 = **0.67**. The search did not find when he lived.

**Low score, what now?** Is the information in your documents at all? If not, add it. If yes, the search
missed it: get more chunks per question, change the chunk size, or combine keyword search with vector
search.

**Tip:** write short, clear sentences in your references, one fact in each. Then the score shows exactly
what is missing.

**It cannot tell you** if the LLM used the context well. It never looks at the answer.

**Don't mix them up:** precision asks "is there useless text above the useful text?", recall asks "is
something missing?".

---

## `DiscreteMetric`

**What it is:** your own question for the judge. "Discrete" means that the judge must choose one of your
words, for example `justified` or `hallucinated`. It does not give a number between 0 and 1.

**Why:** a score like 0.67 does not say *what* is wrong. A `DiscreteMetric` gives you a clear word **and a
reason** in normal sentences.

**When to use it:**
- You want to understand one bad answer.
- You want a clear yes or no, for example to stop a release when an answer is `hallucinated`.
- You want to check something that ragas has no metric for: is the answer polite? Is it in English?

**When not:** if you want to compare two versions of your RAG. Numbers show small changes better.

```python
from ragas.metrics import DiscreteMetric

faithfulness_checker = DiscreteMetric(
    name="faithfulness_checker",
    allowed_values=["justified", "hallucinated"],
    prompt=(
        "Is the response fully justified by the provided context? "
        "Score 'justified' if the answer only uses information from the context. "
        "Score 'hallucinated' if it includes information not in the context.\n\n"
        "Context: {context}\n"
        "Response: {response}\n\n"
        "Answer with only 'justified' or 'hallucinated'."
    ),
)

verdict = faithfulness_checker.score(
    llm=judge_model,
    context="Sun Tzu was an ancient Chinese military strategist.",
    response="Sun Tzu served as a general for 30 years.",
)
print(verdict.value)   # the word: hallucinated
print(verdict.reason)  # why the judge chose it
```

| Part | Meaning |
|---|---|
| `name` | A name that you choose. |
| `allowed_values` | The words that the judge can choose from. Explain every word in the prompt. |
| `prompt` | Your question. The words in `{...}` are empty places. |
| `.score(...)` | Asks the judge now. Fill every empty place: `{context}` needs `context=...`. |

**Difference to the other metrics:** the judge is given in `.score(llm=...)`, not when you create the metric.

---

## `evaluate()`

**What it is:** the function that does the work. It scores **every sample with every metric**.
8 samples and 4 metrics give 32 scores.

**When to use it:** you have several samples, or you want average scores. This is the normal way.
For one sample and one metric, [`single_turn_score()`](#single_turn_score) is simpler.

```python
evaluation_result = cast(EvaluationResult, evaluate(dataset=evaluation_dataset, metrics=ragas_metrics))
```

| Part | Meaning |
|---|---|
| `dataset` | An [`EvaluationDataset`](#evaluationdataset). A normal Python list does not work. |
| `metrics` | A list of metrics. |
| gives back | An [`EvaluationResult`](#evaluationresult) |

**It calls the LLM, so it costs time and money.** For every sample, the judge is asked about:

| Metric | Requests to the judge for one sample |
|---|---|
| `Faithfulness` | 2 |
| `AnswerRelevancy` | 1 for every guessed question (`strictness`) |
| `ContextPrecision` | 1 for every chunk |
| `ContextRecall` | 1 |

**Tip:** test your script with one or two samples first. Then run all of them.

---

## `EvaluationDataset`

**What it is:** a box that holds all your samples. The samples inside do not change.

**Why:** `evaluate()` only accepts this box.

```python
evaluation_dataset = EvaluationDataset(samples=[sun_tzu_sample])
print(len(evaluation_dataset))  # how many samples are inside
```

**Good to know:**
- `samples=` is the name that ragas chose for this parameter. After the `=` comes your own list.
- All samples must have the same type: only `SingleTurnSample`, or only `MultiTurnSample`.
- If a metric needs a field that your samples don't have, `evaluate()` stops with an error and tells you
  which one, for example `reference`.

**How many samples?** Start with 10 to 20 typical questions. Add every question that went wrong in real
life. Also add one or two samples with a **planted hallucination**, so you know that your judge works.

---

## `EvaluationResult`

**What it is:** what `evaluate()` gives back. It holds all the scores.

```python
print(evaluation_result)                 # the average of every metric
print(evaluation_result["faithfulness"])  # one metric: a list with one score for every sample
scores_table = evaluation_result.to_pandas()  # everything as a table
print(scores_table[["user_input", "faithfulness"]])
```

**`to_pandas()`** gives you a table (a pandas `DataFrame`): one row for every sample, one column for every
field and every metric.

**Always look at the table too, not only at the averages.** Nine perfect answers and one completely
invented answer have an average faithfulness of 0.90. That looks good, but one user got a wrong answer.

This is how you find the bad ones:

```python
bad_answers = scores_table[scores_table["faithfulness"] < 0.8]
print(bad_answers[["user_input", "response", "faithfulness"]])
```

**What is a good score?** These limits are only a rule of thumb:

| Metric | Look closer below |
|---|---|
| Faithfulness | 0.8 (below 0.6 is a serious problem) |
| Answer relevancy | 0.8 |
| Context precision | 0.7 |
| Context recall | 0.7 |

It is more useful to compare: run the same samples before and after a change to your RAG. Small
differences mean nothing, because the judge is an LLM too, and its scores change a little from run to run.

---

## `Faithfulness`

**Question:** Is every claim in the answer supported by the context?
**Checks:** generation
**Needs:** `user_input`, `response`, `retrieved_contexts`

```python
faithfulness = Faithfulness(llm=judge_model)
```

**How the score is calculated:**

1. The judge splits the **answer** into single claims.
2. For every claim it decides: does the context support it? Yes (1) or no (0).

```
score = supported claims / all claims
```

**Example:** the context is "Sun Tzu was an ancient Chinese military strategist, credited as the author of
The Art of War."

| Claim in the answer | In the context? |
|---|---|
| Sun Tzu wrote The Art of War. | 1 |
| Sun Tzu was a military strategist. | 1 |
| Sun Tzu was Chinese. | 1 |
| Sun Tzu served as a general for 30 years. | 0 |

Score = 3 / 4 = **0.75**

**Be careful:** one invented claim in a long answer almost disappears. 1 invented claim out of 10 still
gives 0.90. For a clear yes or no, use a [`DiscreteMetric`](#discretemetric).

**Low score, what now?** Write a stricter prompt ("Use only the context. If the answer is not there, say I
don't know."), lower the temperature, or try another model.

**It cannot tell you** if a claim is true. It only compares the answer with the context:

| | In the context | Not in the context |
|---|---|---|
| **True** | faithful | **not** faithful: the LLM used its own memory |
| **False** | faithful: your document is wrong! | not faithful |

---

## `LangchainEmbeddingsWrapper`

**What it is:** an adapter. You give it an embedding model from LangChain, and ragas can use it.

**When you need it:** only for [`AnswerRelevancy`](#answerrelevancy). Without that metric, you don't need
an embedding model at all.

```python
embedding_model = LangchainEmbeddingsWrapper(langchain_embedding_model)
```

This embedding model has nothing to do with the search in your RAG. It only compares questions, so it can
be a different one.

---

## `llm_factory()`

**What it is:** a function that builds the judge. "Factory" is a common word in programming for a function
that builds an object for you.

**Why:** a normal LLM answers in free text. Ragas cannot calculate with "I think it is mostly correct". The
judge from `llm_factory()` answers in a fixed form, for example "claim 1: yes, claim 2: no". Ragas can
count that.

```python
judge_model = llm_factory("anthropic/claude-sonnet-5.5", client=openrouter_client)
```

| Part | Meaning |
|---|---|
| first value | The name of the model, as OpenRouter writes it. |
| `client` | The connection to OpenRouter. |
| gives back | The judge. Its type is `InstructorBaseRagasLLM`. You only need this name for type hints. |

**Which model?** Take a good one, because a weak judge gives wrong scores. If you can, use a different model
than the one that writes the answers. Always compare scores from the **same** judge.

**Long answers:** the judge can write 1024 tokens at most, unless you change it. With long answers or many
claims this may be too little, and you get no score (`nan`). Then give it more space:

```python
judge_model = llm_factory("anthropic/claude-sonnet-5.5", client=openrouter_client, max_tokens=4096)
```

---

## `MultiTurnSample`

**What it is:** test data for **one whole conversation** with several messages.

**When to use it:** you test a chatbot or an agent (an LLM that uses tools), and the problem only shows in
the whole conversation. Did the user reach the goal? Did the agent use the right tool?

**When not:** for a normal RAG with one question and one answer. Use
[`SingleTurnSample`](#singleturnsample). The four main metrics **don't work** with a `MultiTurnSample`.

```python
from ragas import MultiTurnSample
from ragas.messages import AIMessage, HumanMessage

booking_conversation = MultiTurnSample(
    user_input=[
        HumanMessage(content="I need a table for two."),
        AIMessage(content="For which day?"),
        HumanMessage(content="Friday at 7 pm."),
        AIMessage(content="Done. Your table for two is booked for Friday at 7 pm."),
    ],
    reference="A table for two is booked for Friday at 7 pm.",
)
```

| Part | Meaning |
|---|---|
| `user_input` | The **whole conversation**, not only one question. |
| `HumanMessage` | A message from the user. |
| `AIMessage` | A message from your app. |
| `reference` | The result that you want at the end. |

It has its own metrics. A good first one asks: did the user reach the goal? The score is 1 (yes) or 0 (no).

```python
from ragas.metrics import AgentGoalAccuracyWithReference

goal_accuracy = AgentGoalAccuracyWithReference(llm=judge_model)
goal_score = goal_accuracy.multi_turn_score(booking_conversation)
```

**A chat with a RAG inside?** You can still use the four main metrics: test every question and its answer as
its own `SingleTurnSample`. Write the question so that it is clear without the messages before it.

---

## `SingleTurnSample`

**What it is:** test data for **one question with one answer**. This is what you need for a RAG.

```python
sun_tzu_sample = SingleTurnSample(
    user_input="Who wrote The Art of War?",
    retrieved_contexts=["Sun Tzu was an ancient Chinese military strategist, credited as the author."],
    response="Sun Tzu wrote The Art of War.",
    reference="Sun Tzu wrote The Art of War.",
)
```

| Field | Meaning | Where it comes from in a real app |
|---|---|---|
| `user_input` | the question | you collect typical questions |
| `retrieved_contexts` | the chunks: **always a list**, also with one chunk | your search |
| `response` | the answer | your LLM |
| `reference` | the correct answer | **a person writes it** |

**Which metric needs which field?**

| | `user_input` | `retrieved_contexts` | `response` | `reference` |
|---|:-:|:-:|:-:|:-:|
| `Faithfulness` | ✓ | ✓ | ✓ | |
| `AnswerRelevancy` | ✓ | | ✓ | |
| `ContextPrecision` | ✓ | ✓ | | ✓ |
| `ContextRecall` | ✓ | ✓ | | ✓ |

### Connect your own RAG

In a real app you don't type the context and the response by hand. You ask your RAG every test question, and
put what comes out into a sample. `retrieve_chunks()` and `generate_answer()` stand for the functions of
your own app:

```python
def create_sample(question: str, reference: str) -> SingleTurnSample:
    retrieved_chunks = retrieve_chunks(question)
    answer = generate_answer(question, retrieved_chunks)

    # Ragas needs plain texts, but the search gives us LangChain Documents.
    retrieved_contexts = []
    for chunk in retrieved_chunks:
        retrieved_contexts.append(chunk.page_content)

    return SingleTurnSample(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        response=answer,
        reference=reference,
    )
```

**Important:** give ragas exactly the chunks that the LLM received, in the same order. Don't search a second
time only for the test.

---

## `single_turn_score()`

**What it is:** scores **one sample with one metric**, and gives you a number.

**When to use it:** you want to look at one bad answer, or quickly try something. For many samples use
[`evaluate()`](#evaluate).

```python
new_score = Faithfulness(llm=judge_model).single_turn_score(sun_tzu_sample)
print(new_score)
```

**Don't mix these up:**

| Code | What happens |
|---|---|
| `Faithfulness(llm=judge_model)` | Only creates the metric. No LLM call. |
| `Faithfulness(llm=judge_model).single_turn_score(sun_tzu_sample)` | Creates it and scores now. Calls the LLM. |
| `faithfulness_checker.score(...)` | The same idea, but for a [`DiscreteMetric`](#discretemetric). |

---

## When something goes wrong

| Problem | Reason | Solution |
|---|---|---|
| A score is `nan` ("not a number") | The judge gave no usable answer, or the request failed. Ragas does not stop, it only prints an error. | Read the error above the results. Often it helps to give the judge more space: `max_tokens=4096`. |
| The average looks too good | Samples with `nan` are left out of the average. | Look for `nan` in the table. |
| Error: "requires the following additional columns" | A field is missing in your samples, often `reference`. | Fill the field, or remove the metric. |
| Error about `retrieved_contexts` | You gave a text instead of a list. | Write `["my text"]`, not `"my text"`. |
| An honest "I don't know" gets 0 for answer relevancy | This is a rule of the metric. | Look at these samples separately. |
| A good answer gets a low faithfulness | The LLM added a true fact that is not in the context. | This is correct. Decide if you want to allow it. |
| The scores change between two runs | The judge is an LLM. | Ignore small differences. |

### Old and new names

This guide uses the functions from the course. They work in ragas 0.4, but ragas calls them "deprecated":
old, and to be removed later. That is why it prints warnings.

| In this guide | New name |
|---|---|
| `from ragas.metrics import Faithfulness` (and the other three) | `from ragas.metrics.collections import Faithfulness` |
| `evaluate()` | `@experiment` |
| `LangchainEmbeddingsWrapper` | the embedding classes of ragas itself |

The metrics and what they mean stay the same, but the new functions are used in a different way. For a new
app, write the version you tested into your project (`uv add "ragas==0.4.4"`), so that an update does not
break your evaluation.
