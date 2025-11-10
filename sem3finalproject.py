# -*- coding: utf-8 -*-
# ================================================================
# 🧠 MENTAL HEALTH CHATBOT - FINAL STABLE VERSION (VS Code Ready)
# ================================================================

import os
import random
import math
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

# -----------------------------------------
# 🔹 STEP 1: Setup
# -----------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {device}")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if device == "cuda":
    torch.cuda.manual_seed_all(SEED)

# -----------------------------------------
# 🔹 STEP 2: Load Dataset
# -----------------------------------------
print("\n📥 Loading EmpatheticDialogues dataset...")
dataset = load_dataset("Jithendra-k/EmpatheticDialogues")
ds_train = dataset["train"]

# Split dataset for train, val, test
split1 = ds_train.train_test_split(test_size=0.20, seed=42)
ds_train, ds_temp = split1["train"], split1["test"]
split2 = ds_temp.train_test_split(test_size=0.50, seed=42)
ds_val, ds_test = split2["train"], split2["test"]

print(f"✅ Splits ready: Train={len(ds_train)}, Val={len(ds_val)}, Test={len(ds_test)}")

# -----------------------------------------
# 🔹 STEP 3: Preprocess Conversations
# -----------------------------------------
def normalize_conversation(obj):
    if obj is None:
        return []
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)):
        out = []
        for item in obj:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
        return out
    if isinstance(obj, str):
        return [x.strip() for x in obj.split("__eou__") if x.strip()]
    return [str(obj).strip()]

def build_pairs(df, window=3):
    pairs = []
    for row in df:
        utts = normalize_conversation(row["conversation"])
        if not utts or len(utts) < 2:
            continue
        for i in range(len(utts) - 1):
            ctx = "\n".join(utts[max(0, i - window + 1):i+1])
            rsp = utts[i + 1]
            pairs.append({"context": ctx, "response": rsp})
    return pd.DataFrame(pairs)

train_pairs = build_pairs(ds_train)
val_pairs   = build_pairs(ds_val)
test_pairs  = build_pairs(ds_test)

print(f"✅ Built pairs → Train={len(train_pairs)}, Val={len(val_pairs)}, Test={len(test_pairs)}")

# Limit datasets to prevent memory overflow (important!)
train_pairs = train_pairs.sample(n=min(15000, len(train_pairs)), random_state=42)
val_pairs   = val_pairs.sample(n=min(2000, len(val_pairs)), random_state=42)
test_pairs  = test_pairs.sample(n=min(2000, len(test_pairs)), random_state=42)

print(f"📉 Reduced sizes → Train={len(train_pairs)}, Val={len(val_pairs)}, Test={len(test_pairs)}")

# -----------------------------------------
# 🔹 STEP 4: Tokenization (Fixed for Pandas Column Bug)
# -----------------------------------------
MODEL_NAME = "microsoft/DialoGPT-small"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def join_texts(example):
    text = f"{example['context']} {tokenizer.eos_token} {example['response']} {tokenizer.eos_token}"
    return {"text": text}

# ✅ FIX: Convert columns to a normal Python list to avoid ambiguity error
train_ds = Dataset.from_pandas(train_pairs).map(join_texts, remove_columns=list(train_pairs.columns))
val_ds   = Dataset.from_pandas(val_pairs).map(join_texts, remove_columns=list(val_pairs.columns))
test_ds  = Dataset.from_pandas(test_pairs).map(join_texts, remove_columns=list(test_pairs.columns))

MAX_LEN = 128
def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
    )

train_tok = train_ds.map(tokenize, batched=True)
val_tok   = val_ds.map(tokenize, batched=True)
test_tok  = test_ds.map(tokenize, batched=True)

for ds in [train_tok, val_tok, test_tok]:
    ds.set_format(type="torch", columns=["input_ids", "attention_mask"])
print("✅ Tokenization complete.")

# -----------------------------------------
# 🔹 STEP 5: Model & Trainer Setup  (version-safe)
# -----------------------------------------
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.config.pad_token_id = tokenizer.pad_token_id

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

from pathlib import Path
training_args = TrainingArguments(
    output_dir="out_chatbot",
    logging_dir=str(Path.cwd() / "logs"),   # keeps logs in case your version needs it
    num_train_epochs=3,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=2,
    learning_rate=5e-5,
    warmup_steps=200,
    weight_decay=0.01,
    save_total_limit=2,
    # Use steps numbers without passing evaluation_strategy (older TF versions break on that)
    eval_steps=500,
    save_steps=500,
    logging_steps=100,
    fp16=False,           # keep False on CPU
    # DO NOT pass `report_to` on old versions
)

# If your installed transformers supports these, set them after init (won't crash on old versions)
if hasattr(training_args, "evaluation_strategy"):
    training_args.evaluation_strategy = "steps"   # new versions
if hasattr(training_args, "report_to"):
    training_args.report_to = []                  # disable W&B/TensorBoard cleanly

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    tokenizer=tokenizer,
    train_dataset=train_tok,
    eval_dataset=val_tok,
)

# -----------------------------------------
# 🔹 STEP 6: Train & Evaluate
# -----------------------------------------
print("\n🚀 Starting training...")
train_output = trainer.train()

print("\n===== Training Summary =====")
print(f"Global Steps: {trainer.state.global_step}")

# Small subset eval to avoid memory crash
subset_test = test_tok.select(range(min(200, len(test_tok))))
test_metrics = trainer.evaluate(eval_dataset=subset_test)
test_ppl = math.exp(test_metrics["eval_loss"]) if "eval_loss" in test_metrics else float("nan")
print(f"📊 Test Loss: {test_metrics['eval_loss']:.4f} | Perplexity: {test_ppl:.4f}")

# -----------------------------------------
# 🔹 STEP 7: Save Model
# -----------------------------------------
SAVE_DIR = Path.cwd() / "chatbot_model"
SAVE_DIR.mkdir(parents=True, exist_ok=True)
trainer.save_model(str(SAVE_DIR))
tokenizer.save_pretrained(str(SAVE_DIR))
print(f"✅ Model saved to: {SAVE_DIR}")
