# Pipeline Diagram: Prompt and Design Idea for `pipeline.png`

Use this to generate **Figure 1 (pipeline)** for the paper: a diagram that shows how the model gets **Valence (V)** and **Arousal (A)** from text using XLM-RoBERTa and regression heads.

---

## 1. Complete prompt (for AI diagram generators / design tools)

Copy the text below into a diagram generator (e.g. “draw a diagram from this description”) or use it as a brief for a designer:

```
Draw a vertical research-paper-style architecture diagram for a BERT-based model that predicts Valence and Arousal scores from aspect–text pairs.

Top to bottom flow:

1) INPUT BOX
   - Label: "Input"
   - Content: One line showing the format: [aspect] [SEP] [text]
   - Subtext: "Example: food [SEP] The pizza was delicious but the service was slow."
   - Optional: small icon or bracket showing "aspect" and "sentence" segments.

2) TOKENIZER BOX
   - Label: "XLM-RoBERTa tokenizer"
   - Content: "Token IDs + attention mask, max length 192"
   - Arrow from Input to Tokenizer.

3) ENCODER BOX (main block)
   - Label: "XLM-RoBERTa encoder (BERT-style transformer)"
   - Subtext: "12 layers, 768 hidden size, 12 attention heads"
   - Content: "Sequence of contextual embeddings → [batch, seq_len, 768]"
   - Arrow from Tokenizer to Encoder.

4) POOLING BOX
   - Label: "Mean pooling (masked)"
   - Content: "Weighted by attention mask; output: single vector [768]"
   - Arrow from Encoder to Pooling.

5) SHARED LAYER BOX
   - Label: "Shared: FC + LayerNorm + Dropout"
   - Content: "768 → 768"
   - Arrow from Pooling to Shared layer.

6) TWO HEADS (side by side or branching)
   - Left branch: "Valence head" — "Linear(768 → 1)" — "Output: v̂ ∈ [1, 9]"
   - Right branch: "Arousal head" — "Linear(768 → 1)" — "Output: â ∈ [1, 9]"
   - Arrows from Shared layer to both heads.

7) OUTPUT BOX (optional)
   - "Predicted VA scores: (v̂, â)"

Style: clean boxes, arrows downward (and optionally sideways for the two heads). Use one color for input/tokenizer, one for encoder, one for pooling/shared, and two distinct colors for Valence vs Arousal heads. Suitable for a single-column or full-width figure in a research paper.
```

---

## 2. Design idea (step-by-step layout)

Use this if you build the diagram manually (Draw.io, PowerPoint, TikZ, etc.).

### Layout: vertical flow, one column until the two heads

| Step | Block name        | Content to show | Shape / color idea |
|------|-------------------|-----------------|--------------------|
| 1    | **Input**         | `[aspect] [SEP] [text]`; optional short example. | Rounded rectangle, light blue. |
| 2    | **Tokenizer**     | XLM-RoBERTa tokenizer; token IDs + attention mask; max length 192. | Rectangle, light gray. |
| 3    | **Encoder**       | XLM-RoBERTa encoder (BERT-style); 12 layers, 768-d, 12 heads; output: sequence [B, L, 768]. | Large rectangle, orange/amber. |
| 4    | **Mean pooling**  | Masked mean over sequence; output: one vector [768]. | Rectangle, green. |
| 5    | **Shared layer**  | Dropout → FC(768→768) → LayerNorm → Dropout; output: 768-d. | Rectangle, teal/cyan. |
| 6a   | **Valence head**  | Linear(768→1) → v̂ ∈ [1, 9]. | Small rectangle, red/coral. |
| 6b   | **Arousal head**  | Linear(768→1) → â ∈ [1, 9]. | Small rectangle, purple/violet. |

- **Arrows:** Downward from Input → Tokenizer → Encoder → Pooling → Shared; then one arrow from Shared splitting to Valence head and Arousal head.
- **Labels on arrows (optional):** e.g. “token ids”, “hidden states”, “pooled vector”, “v̂”, “â”.

### Optional: two-stage training (left–right)

If you want **Stage 1** and **Stage 2** in the same figure:

- **Left column:** “Stage 1: Multilingual pretraining”  
  - Data: eng, jpn, rus, ukr, tat, zho (multiple domains).  
  - Model: same architecture as above (input → … → v̂, â).  
  - Loss: MSE(v̂,v) + MSE(â,a).  
  - Output: “Pretrained VA-RoBERTa”.

- **Right column:** “Stage 2: Domain-specific fine-tuning”  
  - Input: pretrained checkpoint + one language/domain (e.g. eng restaurant).  
  - Same architecture, fine-tuned.  
  - Output: “Domain model”.

- **Arrow:** “Pretrained checkpoint” → from Stage 1 to Stage 2.

---

## 3. What we did in the paper (short summary for caption)

- **Input:** Aspect–text pairs as `[aspect] [SEP] [text]`, tokenized with XLM-RoBERTa (max 192).
- **Encoder:** XLM-RoBERTa produces contextual token embeddings.
- **Pooling:** Masked mean pooling gives one 768-d vector per example.
- **Heads:** One shared path (FC + LayerNorm + dropout), then **two separate linear regression heads**: one for valence, one for arousal.
- **Output:** Continuous scores v̂, â in [1, 9].
- **Training:** Stage 1 = multilingual pretraining on VA data; Stage 2 = domain-specific fine-tuning.

---

## 4. Suggested LaTeX caption (no blue note)

Use this in `main.tex` once the diagram is done:

```latex
\begin{figure*}[!t]
  \centering
  \includegraphics[width=\textwidth]{pics/pipeline.png}
  \caption{Two-stage training for multilingual Valence-Arousal prediction. 
  The diagram shows how input is fed into the model (\texttt{[aspect] [SEP] [text]}), 
  mean pooling over encoder outputs, and the separate regression heads for valence and arousal. 
  Stage~1: Multilingual pretraining. Stage~2: Domain-specific fine-tuning. 
  We use XLM-RoBERTa as the encoder.}
  \label{fig:pipeline}
\end{figure*}
```

---

## 5. Checklist for the diagram

- [ ] Input format `[aspect] [SEP] [text]` is visible.
- [ ] Encoder is clearly “XLM-RoBERTa” (or “BERT-style”).
- [ ] Mean pooling (masked) is shown between encoder and heads.
- [ ] **Two separate heads** for V and A (not one classification layer).
- [ ] Outputs labeled as valence (v̂) and arousal (â), range [1, 9] if space allows.
- [ ] Optional: Stage 1 vs Stage 2 if you want the two-stage story in one figure.

Save the final image as **`pics/pipeline.png`** and use the caption above in `main.tex`.
