# Evaluation – Trigram Language Model Design

## 1. Data Structures for N‑gram Counts

I store trigram counts in a nested dictionary of the form:

- `trigram_counts[(w1, w2)][w3] = count`

Here `(w1, w2)` is the 2‑word context and `w3` is the next word. Internally this is implemented as:

- `defaultdict(lambda: defaultdict(int))` for `trigram_counts`
- `defaultdict(int)` for `context_totals`

This structure makes it efficient to:
- Update counts during training (`fit`) with `O(1)` average time per trigram.
- Look up all possible next words for a given context during generation.

I also maintain:
- `vocab` as a `set` of all tokens kept after rare‑word replacement.
- Simple boolean flags (`_is_fitted`, `_is_empty`) to safely handle edge cases like empty input text.

---

## 2. Text Cleaning, Padding, and Unknown Words

### Text Cleaning

The `fit` method first normalizes and tokenizes the text:

1. Convert to lowercase.
2. Use a regular expression to remove unwanted characters and keep only:
   - Letters, digits, whitespace
   - Basic sentence delimiters: `.`, `!`, `?`
3. Split the cleaned text into sentences using `re.split(r"[\.\!\?]+", text)`.
4. For each sentence, split on whitespace to obtain a list of tokens.

This gives a list of sentences where each sentence is a list of word tokens.

### Unknown Words (`<unk>`)

To handle rare or unknown words, I perform a two‑pass approach:

1. **First pass:** Count all tokens with a `Counter`.
2. **Vocabulary selection:** Any token with frequency `>= min_count` (default `2`) is kept in the vocabulary. Tokens with frequency `< min_count` are mapped to the special `<unk>` token.

This simulates a realistic handling of unknown words: infrequent tokens are collapsed into `<unk>`, which reduces sparsity and ensures the model can still assign probability mass to unseen or rare words. The special tokens `<s>`, `</s>`, and `<unk>` are always included in the vocabulary.

### Padding

For each sentence, after mapping rare tokens to `<unk>`, I pad it with:

- Two start tokens at the beginning: `<s> <s>`
- One end token at the end: `</s>`

So a sentence like:

> `["this", "is", "example"]`

becomes:

> `["<s>", "<s>", "this", "is", "example", "</s>"]`

From this padded sequence I extract trigrams by sliding a window of size 3 and update the counts.

This padding scheme explicitly models sentence boundaries and gives the model a well‑defined starting context `(<s>, <s>)` for generation.

---

## 3. Generate Function & Probabilistic Sampling

The `generate` method works as follows:

1. If the model was trained on empty text (or no valid trigrams were learned), it immediately returns an empty string. This satisfies the test case for `fit("")`.
2. Otherwise, it starts from the context `(<s>, <s>)`.
3. At each step:
   - Look up `trigram_counts[(w1, w2)]`, which is a dictionary: `next_word -> count`.
   - Convert counts to a probability distribution implicitly by using them as weights.
   - Use `random.choices(words, weights=counts, k=1)[0]` to **sample** the next word.
4. If the sampled word is the end token `</s>`, generation stops.
5. Otherwise, the word is appended to the generated sequence, and the context is shifted forward: `(w1, w2) <- (w2, next_word)`.
6. This repeats until:
   - An end token is sampled, or
   - The maximum length (`max_length`) is reached.

I do **not** simply take the most probable next word (greedy decoding). Instead, I sample from the empirical probability distribution defined by the trigram counts, which matches the requirement to “probabilistically sample from the distribution (not just pick the single most-likely word).”

---

## 4. Edge Cases and Design Decisions

### Empty and Short Text

- If `fit` receives an empty string or if cleaning removes all content, the `_is_empty` flag is set, and `generate` returns `""`. This matches the provided test case.
- For very short text (e.g., a tiny sentence), padding with `<s>` and `</s>` still yields at least one trigram. The tests only require that `generate` returns a string, so this behavior is robust.

### Simplicity vs. Extensibility

I intentionally kept the API surface small:

- `fit(text: str)` for training.
- `generate(max_length: int = 50)` for text generation.

Internal helper methods (`_clean_and_split_sentences`, `_sample_next_word`) encapsulate complexity and make the code easier to read and extend later (for example, adding smoothing, different tokenization strategies, or seed text for conditional generation).

Overall, this design balances:
- **Clarity:** Simple, well-structured code with clear responsibilities.
- **Correctness:** Proper trigram counting and probability-based sampling.
- **Practicality:** Handles real text with sentence boundaries, rare words, and edge cases.
