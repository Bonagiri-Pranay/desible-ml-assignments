# AI/ML Intern Assignment

Welcome to the AI/ML Intern assignment! This project is designed to test your core Python skills and your ability to design and build a clean and efficient system from scratch.

## Quick Start

1. Clone or fork this repository (or download it as a ZIP and extract it).
2. Create and activate a Python virtual environment (recommended).
3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Make sure the project structure looks like this:

   ```text
   .
   ├── requirements.txt
   ├── src/
   │   └── ngram_model.py
   └── tests/
       └── test_ngram.py
   ```

5. The main implementation lives in `src/ngram_model.py` in the `TrigramModel` class.

## Running the Tests

You can run the tests with `pytest`:

```bash
pytest tests/test_ngram.py
```

If everything is set up correctly, the tests for `TrigramModel` should pass.

## Trigram Language Model (Task 1)

The core of this assignment is a trigram (N=3) language model that:

- Cleans and tokenizes input text.
- Handles sentence padding with special tokens (`<s>` and `</s>`).
- Uses an `<unk>` token for rare/unknown words.
- Stores trigram counts as `(w1, w2) -> w3 -> count`.
- Generates new text by **probabilistically sampling** the next word from the learned distribution, not by greedily picking the most frequent word.

The main public methods are:

- `fit(text: str)` – trains the model on the given raw text.
- `generate(max_length: int = 50)` – generates a text sample using the trained model.

## Notes

- Any changes to the environment should be reflected in `requirements.txt`.
- Design choices and training/generation details are documented in `evaluation.md`.
- The second task mentioned in the assignment is optional; this repository currently focuses on Task 1 (Trigram Language Model).
