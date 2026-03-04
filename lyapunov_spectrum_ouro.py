import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "ByteDance/Ouro-1.4B"
PROMPTS = [
    "The fundamental theorem of calculus states that",
    "In a distant galaxy far away from Earth",
    "The president of the United States announced",
    "To solve this problem we need to first consider",
    "Machine learning models can be trained using",
]
T_STEPS = 64
K_PROBES = 50
DTYPE = torch.float32
SEED = 42
OUTPUT_DIR = Path("output")
OUTPUT_PNG = OUTPUT_DIR / "ouro_top5_convergence.png"

# Determinsim
if hasattr(torch.backends, "cudnn"):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
    torch.backends.cuda.matmul.allow_tf32 = False
torch.use_deterministic_algorithms(True)

device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
config.total_ut_steps = 1
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    config=config,
    trust_remote_code=True,
    torch_dtype=DTYPE,
    attn_implementation="eager",
).to(device).eval()
model.requires_grad_(False)

all_prompt_convergence = []
for idx, prompt in enumerate(PROMPTS, start=1):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    hidden_dim = model.config.hidden_size
    dim = seq_len * hidden_dim

    with torch.no_grad():
        z = model.model.embed_tokens(input_ids).squeeze(0).to(DTYPE)

    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    with torch.no_grad():
        cos, sin = model.model.rotary_emb(z.unsqueeze(0), position_ids)

    causal_mask = torch.full(
        (1, 1, seq_len, seq_len),
        torch.finfo(DTYPE).min,
        device=device,
        dtype=DTYPE,
    )
    causal_mask = torch.triu(causal_mask, diagonal=1)

    def loop_fn(z_flat):
        hidden = z_flat.view(1, seq_len, hidden_dim)
        for layer in model.model.layers:
            hidden = layer(
                hidden,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=(cos, sin),
            )
        hidden = model.model.norm(hidden)
        return hidden.view(-1)

    Q = torch.randn(dim, K_PROBES, device=device, dtype=DTYPE)
    Q, _ = torch.linalg.qr(Q)
    running_log_R = torch.zeros(K_PROBES, device=device, dtype=torch.float64)
    z_flat = z.reshape(-1).clone()
    convergence = []

    for t in range(T_STEPS):
        W = torch.empty(dim, K_PROBES, device=device, dtype=DTYPE)
        z_next = None

        for i in range(K_PROBES):
            primals, tangents = torch.func.jvp(loop_fn, (z_flat,), (Q[:, i],))
            W[:, i] = tangents.detach()
            if i == 0:
                z_next = primals.detach()

        Q, R = torch.linalg.qr(W)
        r_diag = torch.diag(R).abs()
        running_log_R += torch.log(r_diag.double().clamp(min=1e-300))
        convergence.append((running_log_R / (t + 1)).float().cpu().numpy()[:5])
        z_flat = z_next

    all_prompt_convergence.append(np.stack(convergence, axis=0))

all_prompt_convergence = np.stack(all_prompt_convergence, axis=0)
avg_convergence = all_prompt_convergence.mean(axis=0)

steps = np.arange(1, T_STEPS + 1)
colors = plt.cm.tab10.colors
plt.figure(figsize=(9, 6))
for i in range(5):
    plt.plot(
        steps,
        avg_convergence[:, i],
        linewidth=1.6,
        color=colors[i],
        label=fr"$\lambda_{{{i + 1}}}$",
    )
    for p in range(all_prompt_convergence.shape[0]):
        plt.plot(
            steps,
            all_prompt_convergence[p, :, i],
            linewidth=0.5,
            color=colors[i],
            alpha=0.15,
        )

plt.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.6)
plt.xlabel("Loop Number")
plt.ylabel(r"Running $\lambda_i(L)$")
plt.title("Ouro Convergence of Top-5 Lyapunov Exponents")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
plt.close()
