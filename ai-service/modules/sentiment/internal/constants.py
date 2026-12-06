"""
Sentiment module constants (Phase 4, Step 4.5).

Category: ML (inference only). FinBERT classifies headlines; nothing is
trained or fine-tuned here. The aggregate score is a Black-Litterman
*view* input (Step 4.8), not a feature of the Step 4.6 meta-model —
there are only ~30 days of headlines, so no historical weight for it
could be learned.
"""

# Pre-trained financial-sentiment checkpoint on the HuggingFace Hub.
FINBERT_MODEL_NAME = "ProsusAI/finbert"

# Headlines are short; 64 tokens covers essentially all of them and keeps
# CPU inference fast and memory flat.
MAX_TOKENS = 64
BATCH_SIZE = 16

# --- Aggregation (pure maths; see aggregation.py) ---
WINDOW_DAYS = 30          # docx: "last 30 days of headlines"
HALF_LIFE_DAYS = 10.0     # a headline's weight halves every 10 days
SHRINKAGE_K = 5.0         # score *= n / (n + K): few headlines -> pulled toward 0
MIN_HEADLINES = 5         # below this the score is flagged low_sample

# The three labels FinBERT emits; the model's own id2label decides order.
LABELS = ("positive", "negative", "neutral")

# A stored aggregate older than this no longer reflects the news and is flagged
# stale; Black-Litterman then declines to build a view from it.
STALE_AFTER_DAYS = 3.0
