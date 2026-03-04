import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "ByteDance/Ouro-1.4B"
T_STEPS = 32
K_PROBES = 50
DTYPE = torch.float32
SEED = 42
OUTPUT_DIR = Path("output")

PROMPTS = [
    "The fundamental theorem of calculus states that",
    "In a distant galaxy far away from Earth",
    "The president of the United States announced",
    "To solve this problem we need to first consider",
    "Machine learning models can be trained using",
]
PROMPT_LABELS = ["Calculus", "Galaxy", "President", "Problem", "ML"]


# Deterministic setup
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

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

n_layers = len(model.model.layers)
n_sublayers = n_layers + 1


all_results = {}
for prompt, label in zip(PROMPTS, PROMPT_LABELS):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    hidden_dim = model.config.hidden_size
    dim = seq_len * hidden_dim

    with torch.no_grad():
        hidden = model.model.embed_tokens(input_ids).to(DTYPE)

    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    causal_mask = torch.triu(
        torch.full(
            (1, 1, seq_len, seq_len),
            torch.finfo(DTYPE).min,
            device=device,
            dtype=DTYPE,
        ),
        diagonal=1,
    )
    with torch.no_grad():
        cos, sin = model.model.rotary_emb(hidden, position_ids)

    Q = torch.randn(dim, K_PROBES, device=device, dtype=DTYPE)
    Q, _ = torch.linalg.qr(Q)
    per_layer_logs = torch.zeros(
        T_STEPS, n_sublayers, K_PROBES, device=device, dtype=torch.float64
    )

    t_start = time.time()

    for t in range(T_STEPS):
        h = hidden.clone()

        for l in range(n_layers):
            layer = model.model.layers[l]

            def layer_fn(h_flat, _layer=layer):
                h_3d = h_flat.view(1, seq_len, hidden_dim)
                out = _layer(
                    h_3d,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    position_embeddings=(cos, sin),
                )
                return out.view(-1)

            h_flat = h.view(-1).detach()
            W = torch.empty(dim, K_PROBES, device=device, dtype=DTYPE)
            h_next_flat = None

            for i in range(K_PROBES):
                with sdpa_kernel(SDPBackend.MATH):
                    primals, tangents = torch.func.jvp(layer_fn, (h_flat,), (Q[:, i],))
                W[:, i] = tangents.detach()
                if i == 0:
                    h_next_flat = primals.detach()

            Q_new, R = torch.linalg.qr(W)
            r_diag = torch.diag(R).abs()
            per_layer_logs[t, l] = torch.log(r_diag.double().clamp(min=1e-300))
            Q = Q_new
            h = h_next_flat.view(1, seq_len, hidden_dim)

        def norm_fn(h_flat):
            h_3d = h_flat.view(1, seq_len, hidden_dim)
            return model.model.norm(h_3d).view(-1)

        h_flat = h.view(-1).detach()
        W = torch.empty(dim, K_PROBES, device=device, dtype=DTYPE)
        h_next_flat = None

        for i in range(K_PROBES):
            with sdpa_kernel(SDPBackend.MATH):
                primals, tangents = torch.func.jvp(norm_fn, (h_flat,), (Q[:, i],))
            W[:, i] = tangents.detach()
            if i == 0:
                h_next_flat = primals.detach()

        Q_new, R = torch.linalg.qr(W)
        r_diag = torch.diag(R).abs()
        per_layer_logs[t, n_layers] = torch.log(r_diag.double().clamp(min=1e-300))
        Q = Q_new
        hidden = h_next_flat.view(1, seq_len, hidden_dim)

    full_step_logs = per_layer_logs.sum(dim=1)
    spectrum = (full_step_logs.sum(dim=0) / T_STEPS).float().cpu().tolist()
    avg_per_layer = (per_layer_logs.sum(dim=0) / T_STEPS).float().cpu().numpy()

    all_results[label] = {
        "prompt": prompt,
        "n_tokens": int(seq_len),
        "spectrum": spectrum,
        "avg_per_layer": avg_per_layer.tolist(),
        "full_step_logs": full_step_logs.float().cpu().tolist(),
    }


avg_per_layer = np.mean([all_results[l]["avg_per_layer"] for l in PROMPT_LABELS], axis=0)
avg_spectrum = np.mean([all_results[l]["spectrum"] for l in PROMPT_LABELS], axis=0)

json_path = OUTPUT_DIR / "per_layer_lyapunov.json"
json_payload = {
    "config": {
        "model": MODEL_ID,
        "T_steps": T_STEPS,
        "K_probes": K_PROBES,
        "n_layers": n_layers,
        "n_sublayers": n_sublayers,
        "dtype": str(DTYPE),
        "device": str(device),
        "seed": SEED,
    },
    "avg_spectrum": avg_spectrum.tolist(),
    "avg_per_layer": avg_per_layer.tolist(),
    "per_prompt": {
        label: {
            "prompt": all_results[label]["prompt"],
            "n_tokens": all_results[label]["n_tokens"],
            "spectrum": all_results[label]["spectrum"],
            "avg_per_layer": all_results[label]["avg_per_layer"],
        }
        for label in PROMPT_LABELS
    },
}
with open(json_path, "w") as f:
    json.dump(json_payload, f, indent=2)


layer_labels = [f"L{i}" for i in range(n_sublayers - 1)] + ["Norm"]
x_layers = np.arange(n_sublayers)

# Heatmap: per-layer contribution across all directions
fig, ax = plt.subplots(1, 1, figsize=(14, 7))
vmax = np.abs(avg_per_layer).max()
im = ax.imshow(
    avg_per_layer,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-vmax,
    vmax=vmax,
    interpolation="nearest",
)
ax.set_yticks(range(n_sublayers))
ax.set_yticklabels(layer_labels, fontsize=8)
ax.set_xlabel("Lyapunov Exponent Index", fontsize=11)
ax.set_ylabel("Sublayer", fontsize=11)
# ax.set_title(
#     "Per-Layer Lyapunov Contributions (Ouro-1.4B)\n"
#     "Red = expanding, Blue = contracting",
#     fontsize=13,
#     fontweight="bold",
# )
fig.colorbar(im, ax=ax, shrink=0.8, label="Time-avg log|R_ii|")

col_sums = avg_per_layer.sum(axis=0)
zero_cross = np.argmin(np.abs(col_sums))
# ax.axvline(x=zero_cross - 0.5, color="black", linestyle="--", linewidth=1, alpha=0.5)
ax.text(zero_cross, -0.7, f"zero ({zero_cross})", fontsize=7, ha="center", va="bottom")

plt.tight_layout()
png_path = OUTPUT_DIR / "per_layer_heatmap.png"
plt.savefig(png_path, dpi=150, bbox_inches="tight")
plt.close()

# Plot 1: lambda_1 contribution
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
vals = avg_per_layer[:, 0]
colors = ["tab:red" if v > 0 else "tab:blue" for v in vals]
ax.bar(x_layers, vals, color=colors, alpha=0.8, edgecolor="gray", linewidth=0.5)
ax.axhline(y=0, color="black", linewidth=0.8)
ax.set_xticks(x_layers)
ax.set_xticklabels(layer_labels, fontsize=6, rotation=45, ha="right")
ax.set_ylabel("log|R_ii| contribution")
# ax.set_title(f"Per-Layer Contribution to $\\lambda_1$ ({avg_spectrum[0]:+.4f})")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
png_path = OUTPUT_DIR / "per_layer_lambda1.png"
plt.savefig(png_path, dpi=150, bbox_inches="tight")
plt.close()

# Plot 2: lambda_50 contribution
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
vals = avg_per_layer[:, -1]
colors = ["tab:red" if v > 0 else "tab:blue" for v in vals]
ax.bar(x_layers, vals, color=colors, alpha=0.8, edgecolor="gray", linewidth=0.5)
ax.axhline(y=0, color="black", linewidth=0.8)
ax.set_xticks(x_layers)
ax.set_xticklabels(layer_labels, fontsize=6, rotation=45, ha="right")
ax.set_ylabel("log|R_ii| contribution")
# ax.set_title(f"Per-Layer Contribution to $\\lambda_{{50}}$ ({avg_spectrum[-1]:+.4f})")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
png_path = OUTPUT_DIR / "per_layer_lambda50.png"
plt.savefig(png_path, dpi=150, bbox_inches="tight")
plt.close()

# Plot 3: cumulative top-5 through layers
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
colors_5 = plt.cm.tab10.colors
for j in range(5):
    cumsum = np.cumsum(avg_per_layer[:, j])
    ax.plot(
        x_layers,
        cumsum,
        "o-",
        color=colors_5[j],
        linewidth=1.5,
        markersize=4,
        label=f"$\\lambda_{{{j+1}}}$ = {avg_spectrum[j]:+.4f}",
    )
ax.axhline(y=0, color="red", linestyle="--", linewidth=1, alpha=0.6)
ax.set_xticks(x_layers)
ax.set_xticklabels(layer_labels, fontsize=6, rotation=45, ha="right")
ax.set_ylabel("Cumulative log|R_ii|")
# ax.set_title("Cumulative Exponent Through Layers")
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)
plt.tight_layout()
png_path = OUTPUT_DIR / "per_layer_cumulative_top5.png"
plt.savefig(png_path, dpi=150, bbox_inches="tight")
plt.close()
