---
base_model: Qwen/Qwen3-4B
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen3-4B
- lora
- transformers
- vgu
- student-project
- disease-prediction
- medical-nlp
- text-classification
- clinical-text
---

# Model Card for VGU Student Project LoRA Adapter — Disease Prediction from Clinical Text

> A lightweight LoRA adapter fine-tuned on **Qwen/Qwen3-4B** for predicting diseases from clinical text descriptions. Developed as a university project at **Vietnamese-German University (VGU)**.

---

## Model Details

### Model Description

This is a **LoRA (Low-Rank Adaptation)** adapter trained on **Qwen/Qwen3-4B** for the task of **disease prediction from clinical text**. Given a patient's symptom description, clinical notes, or medical history in natural language, the model predicts the most likely disease(s) or provides a structured differential diagnosis.

- **Developed by:** VGU Student (Computer Science / AI Program)
- **Funded by:** Self-funded / University resources
- **Model type:** LoRA Adapter (PEFT) for Causal LM / Text Classification
- **Language(s):** English, Vietnamese (multilingual base)
- **License:** Apache-2.0 (inherits from base model Qwen3-4B)
- **Finetuned from model:** [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- **Task:** Disease prediction / Clinical text classification

### Model Sources

- **Repository:** [GitHub Repository URL - *add your repo link here*]
- **Demo (optional):** [Hugging Face Space / Gradio Demo URL - *add if available*]
- **Base Model:** [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)

---

## Uses

### Direct Use

This adapter can be loaded on top of the base Qwen3-4B model using PEFT for **disease prediction from clinical text**:

- Input: Patient symptom description, clinical notes, or medical history (free text)
- Output: Predicted disease label(s) or structured differential diagnosis
- Suitable for: Research, education, prototyping clinical decision support concepts

### Downstream Use

- Can be merged into the base model for standalone deployment
- Can be further fine-tuned on specific medical domains (cardiology, dermatology, etc.)
- Educational reference for medical NLP / clinical text classification with LLMs

### Out-of-Scope Use

⚠️ **CRITICAL: This model is NOT for clinical use.**

- **NOT a medical device** — not approved by FDA, CE, or any regulatory body
- **NOT for diagnosis, treatment planning, or any clinical decision making**
- **NOT evaluated for patient safety** — no clinical validation performed
- **May produce hallucinations, incorrect predictions, or biased outputs**
- Must NOT be used in real healthcare settings without rigorous clinical validation
- Intended **only** for research, education, and prototyping purposes

---

## Bias, Risks, and Limitations

- **Inherits biases** from base model (Qwen3-4B) and training data — may underperform on underrepresented populations, rare diseases, or non-English/Vietnamese text
- **Limited training data** (student project scale) → poor generalization to unseen conditions, noisy clinical notes, or out-of-distribution inputs
- **No safety alignment / RLHF** — no guardrails against harmful medical advice
- **Hallucination risk** — may invent plausible-sounding but incorrect disease predictions
- **No uncertainty quantification** — outputs predictions without confidence calibration
- **Vietnamese medical terminology** performance depends on training corpus coverage

### Recommendations

Users should:
- **Never use for real patient care** — this is a student research artifact
- Evaluate thoroughly on held-out clinical data before any prototyping use
- Apply strict input/output validation and medical expert review if prototyping
- Treat predictions as **hypotheses only**, never as definitive diagnoses
- Be aware of dataset shift: training data may not reflect real clinical distributions

---

## How to Get Started with the Model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = "Qwen/Qwen3-4B"
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

# Load LoRA adapter
adapter_path = "your-hf-username/your-repo-name"  # Replace with your HF repo ID
model = PeftModel.from_pretrained(model, adapter_path)

# Optional: Merge and unload for faster inference
# model = model.merge_and_unload()

# Inference: Disease prediction from clinical text
clinical_text = """
Patient presents with sudden onset severe headache, 
photophobia, and neck stiffness. No fever. 
History of migraine but this feels different.
"""

# Format prompt according to your training template
prompt = f"""### Instruction:
Predict the most likely disease based on the clinical description.

### Clinical Text:
{clinical_text}

### Prediction:
"""

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs, 
    max_new_tokens=128, 
    temperature=0.1,      # Low temp for deterministic predictions
    top_p=0.9,
    do_sample=True
)
prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(prediction)
```

---

## Training Details

### Training Data

- **Dataset:** [Describe your dataset — e.g., "MIMIC-IV clinical notes with ICD-10 labels", "Custom Vietnamese clinical QA dataset", "Synthetic clinical vignettes from medical textbooks", "PubMed abstracts with MeSH disease tags"]
- **Size:** [Number of samples / tokens — e.g., "5,000 clinical notes", "500K tokens"]
- **Preprocessing:** [De-identification, section extraction, label mapping (ICD-10 / SNOMED-CT / custom), train/val/test split strategy]
- **Label Space:** [Number of disease classes — e.g., "50 disease categories", "ICD-10 Chapter-level groups"]
- **Train/Val/Test Split:** [e.g., 80/10/10 or 70/15/15 with patient-level split to avoid leakage]

### Training Procedure

#### Preprocessing

- Tokenized with Qwen3 tokenizer (`trust_remote_code=True`)
- Formatted as **instruction-tuning template** (see inference example above)
- Max sequence length: [e.g., 2048 / 4096 tokens — clinical notes may need longer context]
- Special handling: [Truncation strategy — e.g., "keep last 2048 tokens", "sliding window"]

#### Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| **LoRA Rank (r)** | 16 / 32 / 64 |
| **LoRA Alpha** | 32 / 64 |
| **LoRA Dropout** | 0.05 / 0.1 |
| **Target Modules** | `q_proj, v_proj, k_proj, o_proj, gate_proj, up_proj, down_proj` (or subset) |
| **Learning Rate** | 2e-4 / 1e-4 |
| **Optimizer** | AdamW / paged_adamw_8bit |
| **Scheduler** | Cosine / Linear warmup |
| **Warmup Steps** | 50 / 100 |
| **Batch Size (per device)** | 2 / 4 |
| **Gradient Accumulation** | 4 / 8 |
| **Epochs** | 3 / 5 |
| **Precision** | bf16 / fp16 (mixed precision) |
| **Framework versions** | PEFT 0.22.0, Transformers 4.x, PyTorch 2.x |

#### Speeds, Sizes, Times

- **Training time:** [e.g., ~2 hours on 1× A100 / RTX 3090 / Colab T4]
- **Adapter size:** [e.g., ~15 MB / ~30 MB]
- **Peak GPU memory:** [e.g., ~14 GB / ~20 GB]

---

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

- **Eval dataset:** [Name / description / size — e.g., "Held-out 1,000 MIMIC-IV notes", "Custom Vietnamese test set of 500 vignettes"]
- **Split:** [Test split used — ensure patient-level separation from training]

#### Factors

- Evaluated on: [Language (EN/VI), disease frequency (common vs rare), note type (admission/discharge/summary), specialty]

#### Metrics

| Metric | Purpose |
|--------|---------|
| **Accuracy / Top-1 Accuracy** | Exact disease match |
| **Top-k Accuracy (k=3,5)** | Correct disease in top-k predictions |
| **Macro F1** | Balanced across disease classes |
| **Per-class Precision/Recall** | Performance on rare vs common diseases |
| **AUROC / AUPRC** | If outputting probabilities |
| **Calibration (ECE/Brier)** | Confidence reliability |

### Results

| Metric | Score |
|--------|-------|
| Top-1 Accuracy | [Value] |
| Top-3 Accuracy | [Value] |
| Top-5 Accuracy | [Value] |
| Macro F1 | [Value] |
| Perplexity | [Value] |

#### Summary

[Brief 2-3 sentence summary: e.g., "Model achieves 72% Top-1 accuracy on 50 common diseases. Performance drops significantly on rare conditions (<1% prevalence). Vietnamese clinical notes show 8-10% lower F1 than English. Calibration is poor — confidence scores should not be trusted."]

---

## Environmental Impact

Carbon emissions estimated via [ML CO2 Impact Calculator](https://mlco2.github.io/impact#compute).

- **Hardware Type:** [e.g., NVIDIA RTX 3090 / A100 / T4 (Colab)]
- **Hours used:** [Total GPU hours for training]
- **Cloud Provider:** [Local / Google Colab / RunPod / Lambda / Vast.ai / University cluster]
- **Compute Region:** [Vietnam / Singapore / US / EU]
- **Carbon Emitted:** [Estimated kg CO2eq]

---

## Technical Specifications

### Model Architecture and Objective

- **Base Architecture:** Qwen3-4B (Decoder-only Transformer)
- **Adapter Type:** LoRA (Low-Rank Adaptation)
- **Training Objective:** Causal Language Modeling with structured output (disease label generation)
- **Output Format:** Free-text disease name / JSON-structured prediction / ICD-10 code

### Compute Infrastructure

#### Hardware

- GPU: [e.g., 1× NVIDIA RTX 3090 (24GB) / A100 40GB / T4 16GB]

#### Software

- Python 3.10+
- PyTorch 2.x
- Transformers 4.40+
- PEFT 0.22.0
- Accelerate / bitsandbytes (if 8-bit/4-bit used)

---

## Citation

If you use this model in your research, please cite:

**BibTeX:**
```bibtex
@misc{vgu-student-lora-qwen3-4b-disease,
  author = {Your Name},
  title = {LoRA Adapter for Disease Prediction from Clinical Text on Qwen3-4B — VGU Student Project},
  year = {2025},
  publisher = {Hugging Face},
  journal = {Hugging Face Hub},
  howpublished = {\url{https://huggingface.co/your-username/your-repo-name}},
  note = {Student project at Vietnamese-German University (VGU) — NOT FOR CLINICAL USE}
}
```

**APA:**
> Your Name. (2025). *LoRA Adapter for Disease Prediction from Clinical Text on Qwen3-4B — VGU Student Project* [Model]. Hugging Face. https://huggingface.co/your-username/your-repo-name

---

## Glossary

- **LoRA:** Low-Rank Adaptation — parameter-efficient fine-tuning method
- **PEFT:** Parameter-Efficient Fine-Tuning
- **VGU:** Vietnamese-German University
- **Base Model:** The pre-trained model (Qwen3-4B) that the adapter is applied to
- **ICD-10:** International Classification of Diseases, 10th Revision
- **Clinical Text:** Unstructured medical narratives (notes, discharge summaries, referrals)
- **Differential Diagnosis:** List of possible conditions ranked by likelihood

---

## More Information

- **Project Report / Thesis:** [Link to PDF / Google Drive / Overleaf if available]
- **Training Logs:** [Weights & Biases / TensorBoard / CSV link if available]
- **Dataset Card (if separate):** [Link to Hugging Face Dataset]
- **Contact:** [your.email@vgu.edu.vn / GitHub profile]

---

## Model Card Authors

- **Primary Author:** [Your Name] — VGU Student (Class of 2025/2026)
- **Supervisor (optional):** [Lecturer Name] — VGU Faculty

---

## Model Card Contact

For questions about this model, please open an Issue on the [GitHub Repository] or contact via email: [your.email@vgu.edu.vn]

---

### Framework versions

- PEFT 0.22.0
- Transformers 4.40+
- PyTorch 2.x