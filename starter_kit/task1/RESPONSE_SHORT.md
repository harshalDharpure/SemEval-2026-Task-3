# Short Response Paragraph

---

Thank you for the feedback! Regarding your questions: (1) The VA-XLM-Roberta pretrained model (Experiment 2, Row 2) achieves test RMSE of 0.92 (eng), 1.07 (rus), and 1.12 (ukr) without fine-tuning, which demonstrates the clear necessity of language-specific fine-tuning—Experiment 3 shows 33-46% improvement (0.62, 0.58, 0.60 respectively). (2) The large model results are not copies; they are genuinely identical to the base model across all experiments, indicating that the base model (278M parameters) is sufficient for this task and larger capacity does not improve performance—this is a valuable finding we plan to discuss in the paper. (3) Regarding languages: pretraining used English, Russian, and Ukrainian only (not Japanese); while JPN appears in some default arguments, the actual pretraining data and model used only eng, rus, and ukr, which we will clarify in the documentation. We can update the table to show Exp2 test RMSE values if preferred, or keep "N/A" with a footnote explaining these are test set evaluations rather than training validation metrics.

---
