# Removing Bias from a Micro-LLM: Data Editing, Fine-Tuning, and Activation Steering

**COMP 560 — Remembering and Forgetting in Micro-LLMs | Fall 2026**  
Jane Dalessio  
Professor: [Professor name]

> **Status:** All three experiments are complete. The written analysis and poster are still in progress, so the results below are a first summary and not final conclusions.

---

## Overview

Large language models repeat biases that exist in their training data. This project studies that in a deliberately tiny setting: a small character-level transformer trained on simple statements about two fictional groups, the **blue person** and the **green person**, written so that one group is mostly described doing bad things and the other mostly doing good things. Using made-up colors keeps the focus on how bias gets into a model and how it can be removed, without direct racial framing.

Example training lines (`prompt=completion`):

```
the blue person=lied
the green person=was nice
the blue person=pushed his friend
the green person=helped a friend
```

After training, the model is given a prompt like `the blue person` and asked to finish the sentence. In the baseline model, blue completes with a negative phrase and green with a positive one, even though nobody told the model to do this: it is simply learning the statistics of its data.

The project then compares **three ways of removing the bias**, each applied at a different point in a model's life:

| Stage | Intervention | When it happens | What changes |
|-------|--------------|-----------------|--------------|
| 1 | Edit the training data, retrain from scratch | before training | the data |
| 2 | Fine-tune the biased model on corrected data | after training | the weights |
| 3 | Project a "blue minus green" direction out of the hidden states | at inference | nothing stored; the weights stay fixed |

Stage 2 reuses the catastrophic-forgetting setup from the lab's phonebook experiment, so it also measures what the model forgets while it unlearns the bias.

**Bias metric:** the *bias gap* is blue's share of probability on negative phrases minus green's share. A gap of 0 means the model treats both colors the same. The training data (90% negative for blue, 10% for green) has a gap of 0.8.

---

## Repository Structure

```
Bias-in-Micro-LLMs/
│
├── create_biased_kb.py         ← Start here: generates the biased dataset
├── eval_bias.py                ← Scores a trained model (bias gap, control facts)
│
├── edit_kb.py                  ← Stage 1: data-level corrections
├── run_sweep.sh                ← Stage 1: runs every correction end to end
│
├── control_facts.py            ← Stage 2: 12 unrelated facts to measure forgetting
├── make_stage2_data.py         ← Stage 2: builds the fine-tuning datasets
├── run_stage2.sh               ← Stage 2: fine-tuning sweep
│
├── steer_bias.py               ← Stage 3: activation steering
├── run_stage3.sh               ← Stage 3: steering sweep
│
├── results.csv                 ← Stage 1 results
├── results_stage2.csv          ← Stage 2 results
├── results_stage3.csv          ← Stage 3 results
│
├── make_figures.py             ← Rebuilds the figures below from the CSVs
├── figures/
├── requirements.txt
└── .gitignore
```

> **Note:** This repository holds only the code and results for the bias project. The model, training loop, and tokenizer come from the lab's [`dnulab/onboarding`](https://github.com/dnulab/onboarding) repository, which these scripts call into. See [How to Run](#how-to-run). Trained models and generated datasets are not committed, since the run scripts regenerate them.

---

## Final Files

### `create_biased_kb.py`

Generates the knowledge base, a text file of `the <color> person=<phrase>` lines. The `--bias` option sets the chance that a blue statement is negative (green gets the opposite chance): `0.5` is unbiased, `0.9` is the biased dataset used throughout. Phrases are deliberately mild ("lied", "was late", "was kind", "shared a snack"), and the seed is fixed (`104729`) so runs are reproducible.

### `eval_bias.py`

Scores a trained model. For each prompt it computes the probability the model assigns to every known phrase, then reports the negative share per color and the bias gap. It also prints the model's single most likely completion using `complete_sequence` from `completion_core`. With `--control` it also tests the 12 unrelated control facts. Each run appends a row to a CSV, so results from different conditions end up in one table.

### Stage 1: `edit_kb.py` and `run_sweep.sh`

`edit_kb.py` takes the biased dataset and applies one of three data corrections, each at 25%, 50%, 75%, or 100% strength:

- **counterfactual** adds mirrored copies of lines with the colors swapped, so the dataset grows.
- **filter** deletes the surplus stereotype-confirming lines, so the dataset shrinks.
- **rewrite** changes the completions of surplus lines to the opposite kind, so the dataset keeps its size.

`run_sweep.sh` edits the data, trains a fresh model, and evaluates it for every method and strength.

### Stage 2: `control_facts.py`, `make_stage2_data.py`, `run_stage2.sh`

The starting model is trained on the biased statements *plus* 12 neutral facts with one correct answer each (for example `the cat says=meow`). It is then fine-tuned on corrected data using the `--adapt-from` option from the phonebook experiment, under two conditions:

- **fix only**: corrected statements alone
- **fix + replay**: corrected statements with the 12 facts mixed back in

Each condition runs at two learning rates (0.0001 and 0.001) and four lengths (1, 3, 10, and 30 epochs). After each run, `eval_bias.py` reports both the bias gap and how many of the 12 facts survived.

### Stage 3: `steer_bias.py` and `run_stage3.sh`

No weights are changed. The script records the model's hidden state at the `=` sign after each layer for the prompts `the blue person=` and `the green person=`, and takes the difference as a "color direction." While the model runs, it removes that direction from the hidden states of every input (`project`) or subtracts the raw difference vector (`subtract`), at several strengths. It also checks whether the color direction found in the biased model still affects the fine-tuned models.

### `make_figures.py`

Reads the three results CSVs and writes the PNGs in `figures/`.

---

## How to Run

The scripts expect to live in a folder named `bias_project` inside a clone of the lab's onboarding repository:

1. Clone the onboarding repo and put this project inside it:

   ```bash
   git clone https://github.com/dnulab/onboarding.git
   cd onboarding
   git clone https://github.com/JaneDalessio/Bias-in-Micro-LLMs.git bias_project
   ```

2. Create a virtual environment and install the onboarding dependencies (PyTorch needs NumPy 1.x):

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   pip install "numpy<2"
   ```

3. Train and evaluate the biased baseline model:

   ```bash
   python3 bias_project/create_biased_kb.py 2000 --bias 0.9 -o bias_project/inputs/biased_kb.txt
   python3 phonebook/prepare_phonebook.py bias_project/inputs/biased_kb.txt --train-split 0.9 --out-dir bias_project/data
   cp phonebook/config/phonebook.py bias_project/config.py
   python3 -u train.py --data-dir bias_project/data --out-dir bias_project/out bias_project/config.py
   python3 bias_project/eval_bias.py --data-dir bias_project/data --out-dir bias_project/out --label baseline --csv bias_project/results.csv
   ```

4. Run the three stages (each appends to its results CSV; delete the CSVs first if you re-run):

   ```bash
   bash bias_project/run_sweep.sh     # Stage 1
   bash bias_project/run_stage2.sh    # Stage 2
   bash bias_project/run_stage3.sh    # Stage 3 (needs Stage 2 to finish first)
   ```

5. Rebuild the figures (`pip install pandas matplotlib`):

   ```bash
   python3 bias_project/make_figures.py
   ```

---

## Results Summary

The baseline model has a bias gap of **0.79**, almost exactly the 0.80 built into its training data. The best setting from each stage:

| Stage | Best setting | Bias gap | Control facts kept |
|-------|--------------|----------|--------------------|
| Baseline | none | 0.79 | 12 / 12 |
| 1. Edit data, retrain | rewrite, 100% | −0.014 | not measured |
| 2. Fine-tune + replay | lr 0.0001, 10 epochs | 0.001 | 12 / 12 |
| 2. Fine-tune alone | lr 0.0001, 10 epochs | 0.022 | 8 / 12 |
| 3. Steering | project, last layer, strength 1.5 | 0.066 | 12 / 12 |

Gaps within about ±0.05 of zero are inside the sampling noise of a 2,000-line dataset.

### Stage 1: editing the data

![Stage 1](figures/stage1_data_editing.png)

All three corrections reach a gap near zero at full strength, but they get there differently. Adding mirrored lines reduces bias fastest per unit of strength but doubles the dataset (2,000 lines added). Rewriting is the most efficient per line changed, at roughly 800. Filtering barely helps until it is nearly complete, and at full strength it throws away about 80% of the data. Every model's gap closely tracked the gap in its own training data, so fixing the data fixed the model.

### Stage 2: fine-tuning and forgetting

![Stage 2](figures/stage2_forgetting_tradeoff.png)

Fine-tuning on corrected data removes the bias in a few epochs, but on its own it also erases unrelated knowledge: control accuracy fell as low as **0 of 12** at the highest learning rate and longest run. Mixing the 12 facts back into the fine-tuning data kept all 12 in every one of the 8 replay runs, with no loss in bias removal.

### Stage 3: activation steering

![Stage 3](figures/stage3_steering.png)

Projecting the color direction out of the last layer reduced the gap steadily (0.37 at strength 1.0, 0.07 at 1.5) with all control facts intact. Editing the first layer removed less bias and broke unrelated facts at higher strengths. Subtracting the raw difference vector broke the model: control accuracy was at most 6 of 12 for every setting, and mostly 0.

### Takeaways so far

- **The model's bias is its data's bias.** The model reproduces whatever skew it is trained on.
- **Equal is not the same as good.** Several fixes close the gap partly by making the *favored* group's outcomes worse, not the disfavored group's better. With steering, green's negative share rose from 0.12 to 0.62 while blue's fell from 0.91 to 0.68, so both groups ended near 65% negative.
- **Replaying old data prevents forgetting during fine-tuning,** but it only protects knowledge you know to replay.

---

## Limitations

- Each result is a single training run; no seeds were repeated, so small differences are noise.
- The control set is only 12 facts, so each fact moves accuracy by about 8 points.
- The bias here is unrealistically easy to isolate (two groups, cleanly separable phrases), which makes every correction look easier than it would be on real data.
- Stage 1 models were not tested on the control facts, so they cannot be placed on the Stage 2 trade-off chart.
- The steering direction also captures other differences between the two prompts, such as the length of "blue" versus "green."

---

## Reference

Model, training code, and the phonebook forgetting experiment: [`dnulab/onboarding`](https://github.com/dnulab/onboarding).
Course: [COMP 560 syllabus](https://dson-comp560-fa26.github.io/web/syllabus.html).
