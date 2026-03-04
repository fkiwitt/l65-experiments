import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "tomg-group-umd/huginn-0125"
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
OUTPUT_PNG = OUTPUT_DIR / "huginn_top5_convergence.png"

# Determinism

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
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=DTYPE,
).to(device).eval()
model.requires_grad_(False)

all_prompt_convergence = []
for idx, prompt in enumerate(PROMPTS, start=1):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    n_embd = model.config.n_embd
    dim = seq_len * n_embd

    with torch.no_grad():
        input_embeds = model.transformer.wte(input_ids)
        if model.emb_scale != 1:
            input_embeds = input_embeds * model.emb_scale

        freqs_cis = model.freqs_cis[:, :seq_len]
        block_idx = torch.tensor(-1, device=torch.device("cpu"), dtype=torch.long)
        for block in model.transformer.prelude:
            block_idx += 1
            with sdpa_kernel(SDPBackend.MATH):
                input_embeds = block(input_embeds, freqs_cis, block_idx, None, None)

    input_embeds = input_embeds.detach()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    with torch.no_grad():
        z = model.initialize_state(input_embeds)

    def loop_fn(z_flat):
        h = z_flat.view(1, seq_len, n_embd)
        h = model.transformer.adapter(torch.cat([h, input_embeds], dim=-1))
        bi = torch.tensor(1, device=torch.device("cpu"), dtype=torch.long)
        for block in model.transformer.core_block:
            bi = bi + 1
            h = block(h, freqs_cis, bi, None, None)
        return h.view(-1)

    Q = torch.randn(dim, K_PROBES, device=device, dtype=DTYPE)
    Q, _ = torch.linalg.qr(Q)
    running_log_R = torch.zeros(K_PROBES, device=device, dtype=torch.float64)
    z_flat = z.reshape(-1).clone()
    convergence = []

    for t in range(T_STEPS):
        W = torch.empty(dim, K_PROBES, device=device, dtype=DTYPE)
        z_next = None

        for i in range(K_PROBES):
            with sdpa_kernel(SDPBackend.MATH):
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
plt.xlabel("Recurrence step T")
plt.ylabel(r"Running $\lambda_i(T)$")
plt.title("Huginn Convergence of Top-5 Lyapunov Exponents")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
plt.close()
