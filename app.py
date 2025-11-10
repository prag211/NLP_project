# app.py - MindEase Chatbot (Streamlit)
# Usage:
# 1) Unzip your trained model into ./chatbot_model/
# 2) pip install -r requirements.txt
# 3) streamlit run app.py

import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import re
import os
from typing import Tuple

st.set_page_config(page_title="MindEase Chatbot", page_icon="💬", layout="centered")

# ----------------- Safety utils -----------------
CRISIS_MSG = (
    "I’m here to listen, but I can’t help with emergencies. "
    "If you’re in danger or thinking about self-harm, please contact your local emergency number "
    "or a crisis helpline right away."
)

# Use real word-boundaries \b; put patterns as raw strings
BLOCK_PATTERNS = [
    r"\bsuicide\b",
    r"\bself[- ]?harm\b",
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bOD\b",
    r"\boverdose\b",
    r"\bcut myself\b",
]

def is_crisis(text: str) -> bool:
    for pat in BLOCK_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True
    return False

# ----------------- Model loading -----------------
@st.cache_resource(show_spinner=True)
def load_model(model_dir: str = "chatbot_model") -> Tuple[AutoTokenizer, AutoModelForCausalLM, str]:
    """Load tokenizer + model and move to device. Returns (tokenizer, model, device)."""
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model folder not found: {model_dir}. Unzip chatbot_model into this folder.")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_dir)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device

# ----------------- Sidebar controls -----------------
with st.sidebar:
    st.header("⚙️ Controls")
    model_path_choice = st.radio("Model source", ["./chatbot_model (fine-tuned)", "microsoft/DialoGPT-small (base)"])
    max_new_tokens = st.slider("Max response tokens", 16, 256, 80, step=8)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.9, step=0.05)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.95, step=0.05)
    top_k = st.slider("Top-k (0 disables)", 0, 100, 50, step=5)
    ctx_turns = st.slider("Context turns to keep", 1, 6, 3)
    show_advanced = st.checkbox("Show advanced hints", value=False)
    if show_advanced:
        st.markdown("- Lower temperature/top-p for safer replies.\n- Reduce max tokens on CPU to avoid slowness.")

# ----------------- Header -----------------
st.title("💬 MindEase — Empathetic Chatbot")
st.caption("Educational demo — not a medical device. For emergencies, contact local services.")

# ----------------- Load model -----------------
model_dir = "chatbot_model" if "fine-tuned" in model_path_choice else "microsoft/DialoGPT-small"
with st.spinner(f"Loading model ({model_dir})..."):
    try:
        tokenizer, model, device = load_model(model_dir)
    except Exception as e:
        st.error(str(e))
        st.stop()

# ----------------- Session state -----------------
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts {role: 'user'/'bot', text: ...}

# Helper to compose context from history
def build_context(history, turns: int = 3) -> str:
    """
    Build a simple prompt context from the last `turns` user-bot pairs.
    Format:
      User: ...
      Bot: ...
    repeated for each pair.
    """
    pairs = []
    i = len(history) - 1
    while i > 0 and len(pairs) < turns:
        if history[i]["role"] == "bot" and history[i-1]["role"] == "user":
            pairs.append((history[i-1]["text"], history[i]["text"]))
            i -= 2
        else:
            i -= 1
    pairs = list(reversed(pairs))
    text = ""
    for u, b in pairs:
        text += f"User: {u}\nBot: {b}\n"
    return text

# Display chat history
for msg in st.session_state.history:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['text']}")
    else:
        st.markdown(f"**Bot:** {msg['text']}")

# Input box
user_input = st.text_input("Type your message", value="", placeholder="Share what's on your mind…")
col1, col2 = st.columns([1, 1])
with col1:
    send_clicked = st.button("Send", type="primary", use_container_width=True)
with col2:
    if st.button("Clear chat", use_container_width=True):
        st.session_state.history = []
        # Safe experimental rerun: only call if available
        if hasattr(st, "experimental_rerun"):
            st.experimental_rerun()
        else:
            try:
                st.empty()
            except Exception:
                pass

# ----------------- Generation -----------------
# if send_clicked and user_input.strip():
#     user_text = user_input.strip()

#     # Crisis guard (user text)
#     if is_crisis(user_text):
#         st.session_state.history.append({"role": "user", "text": user_text})
#         st.session_state.history.append({"role": "bot", "text": CRISIS_MSG})
#         # Safe experimental rerun: only call if available
#         if hasattr(st, "experimental_rerun"):
#             st.experimental_rerun()
#         else:
#             try:
#                 st.empty()
#             except Exception:
#                 pass
#     else:
#         st.session_state.history.append({"role": "user", "text": user_text})

#         # Build prompt using last context turns
#         context_text = build_context(st.session_state.history, turns=ctx_turns)
#         prompt = f"{context_text}User: {user_text}\nBot:"

#         # Tokenize (truncate to reasonable size for fast response)
#         # If your model/tokenizer require specific max_length you can set it here.
#         inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
#         inputs = {k: v.to(device) for k, v in inputs.items()}

#         gen_kwargs = dict(
#             max_new_tokens=max_new_tokens,
#             do_sample=True,
#             temperature=float(temperature),
#             top_p=float(top_p),
#             pad_token_id=tokenizer.eos_token_id,
#         )
#         if top_k > 0:
#             gen_kwargs["top_k"] = int(top_k)

#         with st.spinner("Thinking…"):
#             with torch.no_grad():
#                 output_ids = model.generate(**inputs, **gen_kwargs)
#             text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
#             # take the last Bot: segment
#             # split by "Bot:" and take last piece — robust if context contains earlier Bot: tokens
#             bot_reply = text.split("Bot:")[-1].strip()

#         # Final safety pass (bot reply)
#         if is_crisis(bot_reply):
#             bot_reply = CRISIS_MSG

#         st.session_state.history.append({"role": "bot", "text": bot_reply})
#         # Safe experimental rerun: only call if available
#         if hasattr(st, "experimental_rerun"):
#             st.experimental_rerun()
#         else:
#             try:
#                 st.empty()
#             except Exception:
#                 pass

# # Footer
# st.markdown("---")
# st.caption("Models can be inaccurate or biased. Use responsibly.")


# ----------------- Generation (REPLACEMENT BLOCK) -----------------
import time, traceback
from collections import Counter

if send_clicked and user_input.strip():
    start_time = time.time()
    user_text = user_input.strip()

    # Crisis guard (user text) - immediate reply
    if is_crisis(user_text):
        st.session_state.history.append({"role": "user", "text": user_text})
        st.session_state.history.append({"role": "bot", "text": CRISIS_MSG})
        if hasattr(st, "experimental_rerun"):
            st.experimental_rerun()
        else:
            try:
                st.empty()
            except Exception:
                pass
    else:
        # add user message to history
        st.session_state.history.append({"role": "user", "text": user_text})

        # build prompt/context
        context_text = build_context(st.session_state.history, turns=ctx_turns)
        prompt = f"{context_text}User: {user_text}\nBot:"

        # show quick debug info (prompt preview)
        st.write("⏱️ Request received at:", time.strftime("%H:%M:%S"))
        st.write("Prompt preview (first 400 chars):")
        st.code(prompt[:400])

        # --- Tokenize safely (ensure 'inputs' exists regardless of errors) ---
        inputs = None
        try:
            # limit max_length so CPU/GPU memory won't explode
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}
        except Exception as tok_e:
            tb = traceback.format_exc()
            st.error("Tokenization failed — see traceback below.")
            st.text_area("Traceback (tokenize)", tb, height=300)
            print(tb)
            # abort this generation cycle (don't crash the app)
            raise tok_e

        # --- Safer generation kwargs ---
        gen_kwargs = dict(
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=max(0.2, min(1.0, float(temperature))),
            top_p=max(0.1, min(1.0, float(top_p))),
            top_k=0 if (top_k is None or int(top_k) == 0) else int(max(0, min(100, top_k))),
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            early_stopping=True,
        )

        # generation + gibberish detection + fallback
        try:
            with st.spinner("Thinking… (this may take time on CPU)"):
                t0 = time.time()
                with torch.no_grad():
                    output_ids = model.generate(**inputs, **gen_kwargs)
                t1 = time.time()

            decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            # If you used "Bot:" markers, take the last segment after Bot:
            if "Bot:" in decoded:
                bot_reply = decoded.split("Bot:")[-1].strip()
            else:
                bot_reply = decoded.strip()

            # normalize whitespace
            bot_reply = re.sub(r"\s+", " ", bot_reply).strip()

            # crude gibberish detector
            def is_gibberish(s: str) -> bool:
                toks = s.split()
                if len(toks) < 3:
                    return False
                c = Counter(toks)
                top_count = c.most_common(1)[0][1]
                top_ratio = top_count / max(1, len(toks))
                # if a single token >40% of output, consider gibberish
                return top_ratio > 0.4

            # if gibberish, try a greedy shorter fallback
            if is_gibberish(bot_reply):
                print("[DEBUG] Gibberish detected — running greedy fallback.")
                with torch.no_grad():
                    fallback_ids = model.generate(**inputs, do_sample=False, max_new_tokens=32, pad_token_id=tokenizer.eos_token_id)
                fallback_decoded = tokenizer.decode(fallback_ids[0], skip_special_tokens=True)
                if "Bot:" in fallback_decoded:
                    bot_reply = fallback_decoded.split("Bot:")[-1].strip()
                else:
                    bot_reply = fallback_decoded.strip()
                bot_reply = re.sub(r"\s+", " ", bot_reply).strip()

            # final safety check for crisis content
            if is_crisis(bot_reply):
                bot_reply = CRISIS_MSG

            # append and display timing
            st.session_state.history.append({"role": "bot", "text": bot_reply})
            elapsed = t1 - t0
            st.write(f"✅ Generation finished in {elapsed:.2f}s (model-side). Total elapsed: {time.time()-start_time:.2f}s")
            print(f"[DEBUG] Generation took {elapsed:.2f}s on device {device}")

            # rerun safely
            if hasattr(st, "experimental_rerun"):
                st.experimental_rerun()
            else:
                try:
                    st.empty()
                except Exception:
                    pass

        except Exception as gen_e:
            tb = traceback.format_exc()
            st.error("🛑 Generation failed — see traceback below.")
            st.text_area("Traceback (generation)", tb, height=400)
            print(tb)
