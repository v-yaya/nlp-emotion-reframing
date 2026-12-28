# nlp-emotion-reframing

# Probing and Steering Valence in Large Language Models

Final project for BC3705 (Natural Language Processing) at Barnard College, completed with Aasiya Zaidi. We investigate how **Qwen3-1.7B** encodes positive and negative emotional valence across its hidden layers using **linear probing** and whether those internal representations can be used for **activation steering** during text generation.

## Research Questions
1. **Layer-wise Separability & Alignment:** Where does valence become most linearly separable across transformer layers, and how closely do linear probe weights align with difference-of-means steering vectors?
2. **Cross-Dataset Generalization:** Do TweetEval, GoEmotions, and Positive Reframings share a consistent internal valence direction?
3. **Controllable Generation:** How reliably can adding internal valence directions steer open-ended story continuations (ROCStories) without hurting coherence?

## Datasets
* **TweetEval (Sentiment Analysis):** Twitter sentiment data (positive vs. negative tweets)
* **GoEmotions:** Reddit posts mapped from 27 fine-grained emotions into positive/negative valence (excluding neutral/mixed)
* **Positive Reframings:** Topic-controlled negative tweets (`#stressed`) paired with crowd-sourced positive reframes

## Key Results (Qwen3-1.7B)
| Dataset | Best Layer | Test F1 | Test Accuracy |
| :--- | :---: | :---: | :---: |
| **Positive Reframings** | Layer 20 | **0.940** | **0.940** |
| **TweetEval** | Layer 25 | 0.845 | 0.845 |
| **GoEmotions** | Layer 13 | 0.740 | 0.740 |

* Valence becomes linearly decodable early in the network and peaks across middle-to-late layers.
* Comparing TweetEval and GoEmotions shows **high cosine similarity** for difference-of-means directions across layers, but **lower alignment** between linear probe weights—suggesting a shared coarse valence axis alongside dataset-specific decision boundaries.
* Activation steering shifted generated text across layers and strengths (with TweetEval/GoEmotions peaking around 2x–4x before drifting off-topic).

## My Contribution
* Led implementation of the **Positive Reframings** pipeline (dataset splitting, last-token activation extraction, layer-wise logistic regression probes, and multi-layer activation steering via PyTorch forward hooks).
* Set up the LaTeX report template, compiled Related Work, and updated the Introduction.

## Repository Contents
* `NLP_Default_project_Final.ipynb` — Full experiment notebook (data prep, activation extraction, linear probing, cosine similarity analysis, and steering).
* `paper.pdf` — Final 7-page research report.

## Tech Stack
`Python` · `PyTorch` · `Hugging Face Transformers` · `Datasets` · `scikit-learn` · `NumPy` · `pandas` · `Matplotlib`
