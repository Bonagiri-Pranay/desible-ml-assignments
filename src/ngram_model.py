import random
import re
from collections import defaultdict, Counter
from typing import Dict, Tuple, List


class TrigramModel:
    """
    A simple trigram (n=3) language model.

    Design highlights:
    - Stores counts as: counts[(w1, w2)][w3] = count
    - Handles text cleaning and sentence splitting
    - Uses <s>, </s> for padding and <unk> for rare / unknown words
    - Generates text by probabilistic sampling from the learned distribution
    """

    def __init__(self, min_count: int = 2):
        """
        Initializes the TrigramModel.

        Args:
            min_count (int): Minimum frequency for a token to be kept in the
                             vocabulary. Rarer tokens are mapped to <unk>.
        """
        # Trigram counts: (w1, w2) -> {w3: count}
        self.trigram_counts: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        # Total counts for each (w1, w2) context: (w1, w2) -> total_count
        self.context_totals: Dict[Tuple[str, str], int] = defaultdict(int)
        # Vocabulary of tokens observed after rare-word replacement
        self.vocab = set()

        # Special tokens
        self.START = "<s>"
        self.END = "</s>"
        self.UNK = "<unk>"

        # Hyperparameter for rare words
        self.min_count = min_count

        # Flags to handle edge cases (e.g., empty training text)
        self._is_fitted = False
        self._is_empty = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _clean_and_split_sentences(self, text: str) -> List[List[str]]:
        """
        Cleans the raw text and splits it into a list of tokenized sentences.

        Steps:
        - Lowercase
        - Keep only alphanumeric chars, whitespace, and basic sentence delimiters (.!?)
        - Split into sentences on [.?!]
        - Tokenize each sentence on whitespace
        """
        # Normalize case
        text = text.lower()

        # Keep letters, digits, whitespace, and sentence delimiters; replace others with space
        text = re.sub(r"[^a-z0-9\.\!\?\s]+", " ", text)

        # Split into sentences on ., !, or ?
        raw_sentences = re.split(r"[\.\!\?]+", text)

        sentences: List[List[str]] = []
        for sent in raw_sentences:
            tokens = sent.strip().split()
            if tokens:
                sentences.append(tokens)

        return sentences

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, text: str) -> None:
        """
        Trains the trigram model on the given text.

        Args:
            text (str): The text to train the model on.
        """
        # Reset any previous state
        self.trigram_counts.clear()
        self.context_totals.clear()
        self.vocab.clear()
        self._is_fitted = False
        self._is_empty = False

        if not text or not text.strip():
            # Handle completely empty text
            self._is_empty = True
            return

        # 1. Clean & tokenize into sentences
        sentences = self._clean_and_split_sentences(text)
        if not sentences:
            # If cleaning removed everything, treat as empty
            self._is_empty = True
            return

        # 2. First pass: build token frequency counts
        token_counter: Counter = Counter()
        for sent in sentences:
            token_counter.update(sent)

        # 3. Determine vocabulary (apply rare-word threshold)
        for token, count in token_counter.items():
            if count >= self.min_count:
                self.vocab.add(token)
        # Always include special tokens in vocab
        self.vocab.update({self.START, self.END, self.UNK})

        # 4. Second pass: build padded sentences and trigram counts
        for sent in sentences:
            # Map rare tokens to <unk>
            mapped = [tok if tok in self.vocab else self.UNK for tok in sent]

            # Pad with two start tokens and one end token
            padded = [self.START, self.START] + mapped + [self.END]

            # Extract trigrams
            for i in range(len(padded) - 2):
                w1, w2, w3 = padded[i], padded[i + 1], padded[i + 2]
                context = (w1, w2)
                self.trigram_counts[context][w3] += 1
                self.context_totals[context] += 1

        # If no trigrams were collected for some reason, mark as empty
        if not self.trigram_counts:
            self._is_empty = True
        else:
            self._is_fitted = True

    def _sample_next_word(self, context: Tuple[str, str]) -> str:
        """
        Samples the next word given a (w1, w2) context using the learned
        trigram distribution. Returns END if context not found.
        """
        # If context never seen during training, stop generation
        if context not in self.trigram_counts:
            return self.END

        next_words_dict = self.trigram_counts[context]
        words = list(next_words_dict.keys())
        counts = list(next_words_dict.values())

        total = sum(counts)
        if total == 0:
            return self.END

        # Convert counts into probabilities implicitly via weights
        # random.choices accepts weights directly
        next_word = random.choices(words, weights=counts, k=1)[0]
        return next_word

    def generate(self, max_length: int = 50) -> str:
        """
        Generates new text using the trained trigram model.

        Args:
            max_length (int): The maximum number of tokens in the generated text.

        Returns:
            str: The generated text. Returns an empty string if the model
                 was trained on empty text or could not be fitted.
        """
        # If we had empty or invalid training data, return empty string
        if self._is_empty or not self._is_fitted:
            return ""

        # 1. Start with the start tokens
        w1, w2 = self.START, self.START
        generated_tokens: List[str] = []

        # 2. Iteratively sample next words
        for _ in range(max_length):
            context = (w1, w2)
            next_word = self._sample_next_word(context)

            # Stop if we hit END token
            if next_word == self.END:
                break

            generated_tokens.append(next_word)

            # Slide the context window
            w1, w2 = w2, next_word

        # Join tokens into string
        return " ".join(generated_tokens)
