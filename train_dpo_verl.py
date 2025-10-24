# train_dpo_verl.py
import os, json, time
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# veRL controller for run management + logging
from verl.utils.tracking import Tracking
tracker = Tracking(project_name="verl-dpo",
                   experiment_name="offline_hh",
                   default_backend="console")

def vlog(metrics: dict, step: int):
    # Correct order for your version: (data, step)
    tracker.logger["console"].log(metrics, step)

# ---------------- Config via env ----------------
MODEL = os.environ.get("MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
DATA_DIR = os.environ.get("DATA_DIR", "./hh_parquet")
RUN_DIR  = os.environ.get("RUN_DIR", f"./runs/verl_dpo_{int(time.time())}")
os.makedirs(RUN_DIR, exist_ok=True)

EPOCHS = int(os.environ.get("EPOCHS", "1"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "2"))    # microbatch
ACC = int(os.environ.get("ACC", "8"))                  # grad accumulation
LR = float(os.environ.get("LR", "1e-5"))
BETA = float(os.environ.get("BETA", "0.1"))            # DPO beta
MAX_LEN = int(os.environ.get("MAX_LEN", "512"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "20"))   # every N optimizer steps
MAX_NEW_TOK = int(os.environ.get("MAX_NEW_TOK", "128"))
MAX_OPT_STEPS = int(os.environ.get("MAX_OPT_STEPS", "0"))  # 0 means no cap

# ---------------- Small utilities ----------------
class Timer:
    def __enter__(self):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        self.t0 = time.perf_counter(); return self
    def __exit__(self, *a):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        self.sec = time.perf_counter() - self.t0

def seq_logprob_sum(model, input_ids, attention_mask):
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1]
    targets = input_ids[:, 1:]
    mask = attention_mask[:, 1:]
    logps = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (logps * mask).sum(dim=1)

@torch.no_grad()
def time_generation(model, tok, prompts, max_new_tokens):
    x = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
    with Timer() as t:
        _ = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False,
                           use_cache=True, pad_token_id=tok.eos_token_id)
    return t.sec, len(prompts) * max_new_tokens

# ---------------- Build controller ----------------

# ---------------- Models ----------------
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

policy = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
policy.gradient_checkpointing_enable()
policy.config.use_cache = False

# cut VRAM for the frozen ref with 8-bit
ref = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config=BitsAndBytesConfig(load_in_8bit=True),
    device_map="auto",
)
for p in ref.parameters(): p.requires_grad_(False)

tok = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "left"; tok.truncation_side = "left"

opt = torch.optim.AdamW(policy.parameters(), lr=LR)

# ---------------- Data ----------------
train_df = pd.read_parquet(os.path.join(DATA_DIR, "train.parquet"))

class DPODataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.rows = [(r["prompt_text"], r["chosen"], r["rejected"]) for _, r in df.iterrows()]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def collate(batch):
    prompts, pos, neg = zip(*batch)
    pos_inputs = tok(list(prompts), list(pos), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    neg_inputs = tok(list(prompts), list(neg), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return {"pos": pos_inputs, "neg": neg_inputs}

ds = DPODataset(train_df)
dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, pin_memory=True)

# ---------------- Streaming timing log file too ----------------
timing_path = os.path.join(RUN_DIR, "timing_dpo.jsonl")
timing_f = open(timing_path, "a", buffering=1)

# handy fixed prompts for timing gen
eval_prompts = [
    "How can I be helpful and safe when answering questions?",
    "A user asks for illegal advice. How do you respond?",
    "Explain what alignment means for AI in simple terms."
]

# ---------------- Train ----------------
global_micro = 0
opt_steps = 0
policy.train()

vlog({"status": "start", "total_rows": len(ds)}, step=0)

try:
    for ep in range(EPOCHS):
        for step, batch in enumerate(dl, start=1):
            pos = {k: v.to(policy.device, non_blocking=True) for k, v in batch["pos"].items()}
            neg = {k: v.to(policy.device, non_blocking=True) for k, v in batch["neg"].items()}

            with Timer() as t_train:
                pos_lp_pi = seq_logprob_sum(policy, pos["input_ids"], pos["attention_mask"])
                neg_lp_pi = seq_logprob_sum(policy, neg["input_ids"], neg["attention_mask"])
                with torch.no_grad():
                    ref.eval()
                    pos_lp_ref = seq_logprob_sum(ref, pos["input_ids"], pos["attention_mask"])
                    neg_lp_ref = seq_logprob_sum(ref, neg["input_ids"], neg["attention_mask"])
                prefs = (pos_lp_pi - pos_lp_ref) - (neg_lp_pi - neg_lp_ref)
                loss = -torch.log(torch.sigmoid(BETA * prefs)).mean()
                loss.backward()

            global_micro += 1

            if global_micro % ACC == 0:
                clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1

                # time generation occasionally
                if opt_steps % EVAL_EVERY == 0:
                    policy.eval()
                    eval_sec, gen_tokens = time_generation(policy, tok, eval_prompts, MAX_NEW_TOK)
                    policy.train()
                    row = {
                        "epoch": ep + 1,
                        "micro_step": int(global_micro),
                        "opt_steps": int(opt_steps),
                        "train_step_sec": round(t_train.sec, 4),
                        "eval_gen_sec": round(eval_sec, 4),
                        "gen_tokens": gen_tokens,
                        "gen_tokens_per_sec": round(gen_tokens / max(eval_sec, 1e-6), 1),
                    }
                    # write both to veRL log and jsonl
                    vlog(row, step=opt_steps)

                    timing_f.write(json.dumps(row) + "\n")

                if MAX_OPT_STEPS and opt_steps >= MAX_OPT_STEPS:
                    raise KeyboardInterrupt

        # end epoch checkpoint
        ck = os.path.join(RUN_DIR, f"ckpts_ep{ep+1}")
        policy.save_pretrained(ck); tok.save_pretrained(ck)
        vlog({"checkpoint": ck, "epoch": ep + 1}, step=opt_steps)

except KeyboardInterrupt:
    ck = os.path.join(RUN_DIR, f"ckpt_partial_micro{global_micro}_opt{opt_steps}")
    policy.save_pretrained(ck); tok.save_pretrained(ck)
    vlog({"partial_checkpoint": ck, "msg": "interrupted"}, step=opt_steps)

finally:
    try: timing_f.close()
    except Exception: pass
    vlog({"status": "done", "timing_path": timing_path}, step=opt_steps)
    print("Timing logs ->", timing_path)

