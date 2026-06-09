import streamlit as st
import textwrap
import yaml

st.set_page_config(
    page_title="Autonomous Fine-Tuning Strategy Agent",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Autonomous Fine-Tuning Strategy Agent")

st.markdown("""
Designs a production-grade fine-tuning strategy for any pre-trained model.

Outputs:

- Transfer Learning Gap Assessment
- Data Curation Strategy
- Hyperparameter Configuration
- Training Script Template
- Post-Training Evaluation & Compression Plan
""")

with st.sidebar:
    st.header("Model Information")

    model_name = st.text_input(
        "Pre-trained Model",
        "Llama-3-8B"
    )

    source_task = st.text_input(
        "Source Task",
        "General Language Modeling"
    )

    target_task = st.text_input(
        "Target Task",
        "Customer Support Assistant"
    )

    domain = st.text_input(
        "Domain",
        "E-commerce"
    )

    dataset_size = st.number_input(
        "Dataset Size",
        value=50000
    )

    hardware = st.selectbox(
        "Hardware",
        [
            "Single RTX 4090",
            "A100 40GB",
            "A100 80GB",
            "H100",
            "Consumer GPU 24GB",
            "CPU Only"
        ]
    )

generate = st.button("Generate Strategy")


def transfer_gap(source_task, target_task):
    score = 75

    if source_task.lower() == target_task.lower():
        score = 95

    elif "classification" in target_task.lower():
        score = 85

    elif "chat" in target_task.lower():
        score = 80

    return score


def choose_method(gap_score, hardware):
    if gap_score >= 80:
        return "LoRA"

    if "24GB" in hardware:
        return "QLoRA"

    return "LoRA"


def generate_yaml(method):
    config = {
        "training": {
            "method": method,
            "learning_rate": 2e-4,
            "scheduler": "cosine",
            "warmup_ratio": 0.03,
            "weight_decay": 0.01,
            "epochs": 5,
            "batch_size": 4,
            "gradient_accumulation_steps": 8,
            "mixed_precision": "bf16"
        },
        "lora": {
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj"
            ]
        }
    }

    return yaml.dump(config, sort_keys=False)


def training_script():
    return textwrap.dedent(
        """
import torch
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer
from peft import LoraConfig
from peft import get_peft_model

model_name = "MODEL_NAME"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ]
)

model = get_peft_model(
    model,
    lora_config
)

model.print_trainable_parameters()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-4
)

for epoch in range(5):

    model.train()

    for batch in train_loader:

        outputs = model(**batch)

        loss = outputs.loss

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()
        optimizer.zero_grad()

    print(f"Epoch {epoch}")
"""
    )


if generate:

    gap_score = transfer_gap(
        source_task,
        target_task
    )

    method = choose_method(
        gap_score,
        hardware
    )

    st.success("Strategy Generated")

    st.header("STEP 1 — Transfer Learning Gap Assessment")

    st.markdown(f"""
**Feature Reuse Estimate:** {gap_score}%

### Layer Strategy

| Layer | Action | Reason |
|---------|---------|---------|
| Embeddings | Freeze | Generic language knowledge |
| Early Transformer Layers | Freeze | Syntax & grammar |
| Middle Layers | Partial Fine-Tune | Domain adaptation |
| Final Layers | Fine-Tune | Task specialization |

### Catastrophic Forgetting Risk

Moderate (30%)

Mitigation:

- LoRA adaptation
- Progressive unfreezing
- Layerwise LR decay
- Early stopping

### Recommended Method

**{method}**
""")

    st.header("STEP 2 — Data Curation Strategy")

    st.markdown(f"""
### Minimum Dataset Size

Recommended:

**{max(dataset_size, 10000):,} samples**

### Class Balance

Maximum imbalance ratio:

**4:1**

### Augmentation Pipeline

| Transform | Probability |
|------------|------------|
| Synonym Replacement | 0.20 |
| Back Translation | 0.10 |
| Random Deletion | 0.05 |
| Instruction Rewriting | 0.30 |

### Hard Negative Mining

1. Run baseline model
2. Collect incorrect predictions
3. Prioritize highest-confidence errors
4. Add to next training round

### Validation Checklist

1. Label correctness
2. Duplicate removal
3. Resolution consistency
4. Metadata completeness
5. Poison detection
6. Missing fields
7. Outlier detection
8. Format validation
9. Leakage prevention
10. Split verification
""")

    st.header("STEP 3 — Hyperparameter Configuration")

    st.code(
        generate_yaml(method),
        language="yaml"
    )

    st.header("STEP 4 — Training Script")

    st.code(
        training_script(),
        language="python"
    )

    st.header("STEP 5 — Post-Training Evaluation")

    st.markdown("""
### In-Distribution Metrics

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC

### OOD Evaluation

Evaluate across:

- Different domains
- Different data sources
- Different collection periods

### Compression Options

| Method | Size Reduction | Speedup | Accuracy Loss |
|----------|---------------|----------|---------------|
| INT8 | 4x | 1.5x | <1% |
| INT4 | 8x | 2x | 1-3% |
| Distillation | 10x | 3x | 2-5% |
| ONNX Runtime | 0x | 1.3x | 0% |

### Pareto Optimal Choice

INT8 Quantization

### Deployment Package

- model.bin
- tokenizer.json
- config.json
- inference.py
- requirements.txt
""")