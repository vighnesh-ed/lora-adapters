# Eval set: how domain labels were assigned

File: `eval/eval_set.jsonl` (105 queries). Each row has `id`, `type` (`single` or `mixed`), `pair`, `labels`
(a weight per domain, summing to 1), `label_note`, `query` and `reference` (a reference answer).

- **Single-domain queries** (15 per domain, 60 total): `labels = {domain: 1.0}`.
- **Mixed queries** (15 per pair, 45 total) for the pairs programming+cybersecurity, healthcare+finance and
  programming+finance. Each was written on purpose to need both domains of its pair.

## Rule for the soft labels of mixed queries

Only the two domains of the pair can receive weight; the other domains get 0. For each query:

1. Write down what a correct, complete answer must contain (the reference answer is that content).
2. Ask, for each of the two domains: *if this domain's content were removed from the answer, would the
   answer still answer the question?*
   - If removing **either** domain's content leaves the answer incomplete or wrong, the query needs both
     substantially: **0.5 / 0.5**.
   - If one domain supplies the core of the answer and the other only sets the context or the purpose
     (it could be dropped or reduced to one sentence and the answer would still be usable):
     **0.7 for the core domain, 0.3 for the context domain**.
3. Practical tie-breakers used when step 2 was unclear:
   - A request for code ("write a function/script", "compute ... in Python") makes programming the core
     domain unless the code is trivial and the explanation of the other domain is the main content.
   - A request for a decision or plan about money (insurance, budgeting, paying for something) makes
     finance the core domain unless the medical content is needed to judge the decision.

Only two levels (0.5/0.5 and 0.7/0.3) are used, because a single annotator cannot reliably tell finer
proportions apart. `label_note` records the reason for each mixed label in a few words.

## Limitations (state these when reporting)

- Queries, reference answers and labels were written by one author; there is no second annotator, so no
  inter-annotator agreement is available. The labels are a stated prior, not ground truth.
- Reference answers are short, neutral, textbook-style answers. The reference-answer loss therefore measures
  how probable this content *and style* is under each system. Adapters trained on a very different style
  (Reddit-style finance answers, MedlinePlus-style health answers, coding-problem solutions, MITRE ATT&CK
  profiles) can be penalised for style as well as content.
- Overlap with the training data was checked (exact match, normalised match, MiniLM nearest-neighbour
  similarity and word 8-gram overlap against all `data/*.jsonl` instructions and responses); the result is in
  `eval/eval_set_overlap.json`.
