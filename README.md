# Chatbot Eval
### Behavioral testing and failure tracing for a document-based RAG help chatbot

This project builds a retrieval-augmented generation (RAG) help chatbot and an evaluation framework to test it. The chatbot answers questions from public US government help documentation (DMV, Social Security, Federal Student Aid, Veterans Affairs), using the [doc2dial](https://doc2dial.github.io/) dataset. The framework tests how the chatbot behaves when questions are reworded, misspelled, or impossible to answer from the documents, and traces each failure back to either search or the language model.

An overview of the design, results and limitations is in [`docs/Evaluating a Document-Based Help Chatbot.pdf`](docs/).

## What is included

- **RAG chatbot:** keyword search (BM25) or meaning-based search (sentence embeddings) retrieves the top 5 passages; `gpt-4.1-mini` writes the answer from them.
- **Behavioral test set:** 98 questions: 26 originals, a reworded and a misspelled version of each, 10 off-topic questions and 10 questions asking for personal information the documents cannot contain.
- **LLM-as-a-judge:** a second model grades every answer for correctness, groundedness (are the claims supported by the retrieved passages) and abstention, under fixed pass rules.
- **Failure tracing:** failed answers are rerun with the correct passages supplied, to separate search failures from generation failures.
- **Human validation:** 30 answers graded by hand, blind to the judge's labels, to measure how far the judge can be trusted.

## Key results

Four setups were compared: two search methods × two instruction sets (standard vs. strict: "use only what the documents support, and say so if you can't answer").

| Setup | Passed | Pass rate |
|---|---:|---:|
| Keyword + standard | 46/98 | 46.9% |
| Keyword + strict | 61/98 | 62.2% |
| Meaning-based + standard | 39/98 | 39.8% |
| Meaning-based + strict | 51/98 | 52.0% |

- **Most failures started with search.** In the best setup, every answerable question where search found the right passage passed (27/27). Supplying the right passage to the 36 failures fixed 29 of them, with the same model and instructions.
- **Strict instructions stopped most made-up answers.** Questions about a user's personal status went from 1 in 10 to 9 in 10 handled correctly, at the cost of more refusals on answerable questions.
- **Wording still changed outcomes.** Only 8 of 26 questions passed in all three wordings.
- **The judge is useful but not perfect.** It agreed with the human grader on 65% of correctness labels and 73% of groundedness labels.

## Setup

Requires Conda and Python 3.11. Run all commands from the project folder.

```powershell
conda env create -f environment.yml
conda activate rag-eval
```

## Reproduce the reported results (no API key needed)

`results/` contains the evaluation labels from the original run (no question text, passages or model answers). To regenerate all tables and figures from them:

```powershell
python analyze_results.py --output results/analysis_check
```

This takes a few seconds. (For this step alone, `pip install numpy pandas matplotlib` is enough.)

## Rerun the full experiment

A full rerun calls the OpenAI API (about 860 calls; under $4 in total in the original run) and uses `gpt-4.1-mini` as the generator and `gpt-5.6-sol` as the judge. Model outputs vary slightly, so a rerun gives similar but not identical numbers.

**Set the API key** for the current session:

```powershell
$env:OPENAI_API_KEY = "your-key-here"
```

**Start with an empty results folder and download the data.** The scripts skip runs already present in `results/`, so move the supplied results aside first:

```powershell
Rename-Item results results_reported
New-Item -ItemType Directory -Path results, data | Out-Null
Invoke-WebRequest -Uri 'https://doc2dial.github.io/file/doc2dial_v1.0.1.zip' -OutFile doc2dial_v1.0.1.zip
Expand-Archive doc2dial_v1.0.1.zip -DestinationPath data
```

**Run the scripts in this order:**

| Step | Command | What it does |
|---|---|---|
| 1 | `python prepare_data.py` | Splits documents into 13,421 passages; finds 358 candidate questions |
| 2 | `python select_questions.py` | Randomly picks 70 candidates (seed 42) |
| 3 | `python restore_question_selection.py` | Marks the 26 questions used in the reported run |
| 4 | `python build_test_suite.py` | Builds the 26 original questions with their gold passages |
| 5 | `python generate_variants.py` | Creates reworded and typo versions (API). **Check the rewordings** keep the same meaning before continuing. |
| 6 | `python add_unanswerable.py` | Adds 20 unanswerable questions (98 in total) |
| 7 | `python run_experiments.py` | Keyword search with both instruction sets (API) |
| 8 | `python run_semantic_experiments.py` | Meaning-based search with both instruction sets (API; downloads the embedding model on first run) |
| 9 | `python gold_intervention.py` | Reruns keyword + strict failures with the gold passages supplied (API) |
| 10 | `python prepare_human_review.py` | Creates a blinded 30-answer review sheet, `results/human_review.csv` |
| 11 | *(manual)* | Fill in `human_correctness` and `human_groundedness`, then save as `results/human_review_graded.csv` |
| 12 | `python analyze_results.py --fresh-run` | Produces the tables and figures for the new run |

If a script stops partway, run it again; it resumes where it left off. The doc2dial data is not included in this repository; download it from its source as shown above.

## File guide

| File | Purpose |
|---|---|
| `prepare_data.py` | Build passages and candidate questions |
| `select_questions.py`, `restore_question_selection.py`, `build_test_suite.py` | Select the 26 base questions |
| `generate_variants.py`, `add_unanswerable.py` | Build the behavioral test set |
| `retrieval.py`, `semantic_retrieval.py` | Keyword (BM25) and meaning-based search |
| `generation.py`, `evaluator.py` | Generate answers and grade them with the LLM judge |
| `run_experiments.py`, `run_semantic_experiments.py` | Run the four setups |
| `gold_intervention.py` | Failure tracing with gold passages |
| `prepare_human_review.py` | Blinded human review sheet |
| `analyze_results.py` | Statistics, tables and figures |
| `inspect_dataset.py` | Optional data exploration |
| `results/` | Evaluation labels from the original run and their analysis |
| `docs/` | Overview of the design, results and limitations (PDF) |

## Acknowledgments

Data: doc2dial (Feng et al., 2020, *doc2dial: A Goal-Oriented Document-Grounded Dialogue Dataset*, EMNLP).

Author: Rachit Sharma
