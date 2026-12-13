"""Interactive CLI and geometric workspace inspector for ARO models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from tokenizers import Tokenizer

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.observer import RelaxOrderConfig, relax_bipolar_ordering

if TYPE_CHECKING:
    from collections.abc import Sequence


def load_lm_checkpoint(
    checkpoint_path: Path,
    *,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[AROLanguageModel | StandardGPTBaseline, str]:
    """Load an `AROLanguageModel` or `StandardGPTBaseline` preserving exact checkpoint precision."""
    raw = cast("dict[str, object]", torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    kind = str(raw["model_kind"])
    cfg_dict = cast("dict[str, object]", raw["model_cfg"])
    state = cast("dict[str, torch.Tensor]", raw["state_dict"])
    ckpt_dtype = next((t.dtype for t in state.values() if t.is_floating_point()), torch.float32)
    target_dtype = ckpt_dtype if dtype is None else dtype
    target_dev = torch.device(device)
    if kind == "aro":
        model: AROLanguageModel | StandardGPTBaseline = AROLanguageModel(
            AROLMConfig(
                vocab_size=int(str(cfg_dict["vocab_size"])),
                max_seq_len=int(str(cfg_dict["max_seq_len"])),
                num_channels=int(str(cfg_dict["num_channels"])),
                spatial_dim=int(str(cfg_dict["spatial_dim"])),
                n_layers=int(str(cfg_dict["n_layers"])),
                n_heads=int(str(cfg_dict["n_heads"])),
                scalar_dim=int(str(cfg_dict["scalar_dim"])),
                scalar_mult=int(str(cfg_dict["scalar_mult"])),
                dropout=float(str(cfg_dict["dropout"])),
                time_ruler_mode="linear" if cfg_dict["time_ruler_mode"] == "linear" else "log",
                use_bipolar_roles=bool(cfg_dict.get("use_bipolar_roles", False)),
                use_spatial_frame=bool(cfg_dict.get("use_spatial_frame", False)),
                attn_kernel="algebraic" if cfg_dict.get("attn_kernel") == "algebraic" else "exp_rbf",
                attn_log2_power=int(str(cfg_dict.get("attn_log2_power", 4))),
                gate_mode="algebraic" if cfg_dict.get("gate_mode") == "algebraic" else "sigmoid_tanh",
                readout_mode="alg_gap" if cfg_dict.get("readout_mode") == "alg_gap" else "softmax",
                readout_log2_power=int(str(cfg_dict.get("readout_log2_power", 5))),
                midpoint_refinement=bool(cfg_dict.get("midpoint_refinement", False)),
                midpoint_eta=float(str(cfg_dict.get("midpoint_eta", 0.5))),
                use_witness=bool(cfg_dict.get("use_witness", False)),
                witness_hops=int(str(cfg_dict.get("witness_hops", 2))),
                witness_heads=int(str(cfg_dict.get("witness_heads", 2))),
                witness_match_channels=int(str(cfg_dict.get("witness_match_channels", 16))),
                witness_window=int(str(cfg_dict.get("witness_window", 4))),
                use_recursive_mediator=bool(cfg_dict.get("use_recursive_mediator", False)),
                recursive_rounds=int(str(cfg_dict.get("recursive_rounds", 3))),
                recursive_hops=int(str(cfg_dict.get("recursive_hops", 2))),
                recursive_channels=int(str(cfg_dict.get("recursive_channels", 24))),
                recursive_struct_heads=int(str(cfg_dict.get("recursive_struct_heads", 4))),
                recursive_use_addr_pointers=bool(cfg_dict.get("recursive_use_addr_pointers", False)),
                recursive_learned_boundary=bool(cfg_dict.get("recursive_learned_boundary", False)),
                recursive_evidence_gate=bool(cfg_dict.get("recursive_evidence_gate", False)),
                recursive_use_contextual_struct=bool(cfg_dict.get("recursive_use_contextual_struct", False)),
                recursive_adaptive_halt=bool(cfg_dict.get("recursive_adaptive_halt", False)),
                recursive_use_relation_match=bool(cfg_dict.get("recursive_use_relation_match", True)),
            )
        )
    else:
        model = StandardGPTBaseline(
            GPTConfig(
                vocab_size=int(str(cfg_dict["vocab_size"])),
                max_seq_len=int(str(cfg_dict["max_seq_len"])),
                d_model=int(str(cfg_dict["d_model"])),
                n_layers=int(str(cfg_dict["n_layers"])),
                n_heads=int(str(cfg_dict["n_heads"])),
                ffn_mult=int(str(cfg_dict["ffn_mult"])),
                dropout=float(str(cfg_dict["dropout"])),
            )
        )
    model = model.to(device=target_dev, dtype=target_dtype)
    _ = model.load_state_dict(state)
    _ = model.eval()
    return model, kind


def format_workspace_inspection(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    top_k: int = 5,
) -> str:
    """Inspect live Euclidean workspace distances, gaps, and Non-Coincidence for `prompt`."""
    ids = tokenizer.encode(prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device=model.token_emb.device)
    with torch.no_grad():
        ws = model.forward_with_workspace(inp)
    last_pt = ws.predicted_points[(0, -1)]
    nearest = model.nearest_tokens(last_pt, top_k=top_k)
    last_diag = ws.layer_diagnostics[-1]
    mean_alpha = last_diag.alpha[0, :, -1, :].mean(dim=0)
    mean_dhat = last_diag.d_hat[0, :, -1, :].mean(dim=0)

    lines = [
        f"Prompt: {prompt!r} ({len(ids)} tokens)",
        f"Space: R^{model.cfg.spatial_dim} x {model.cfg.num_channels} channels "
        + f"| vocab_scale={float(ws.vocab_scale.item()):.4f} "
        + f"| non_coincidence_E={float(ws.non_coincidence.mean().item()):.6f}",
        "Nearest vocabulary points to constructed next-point position:",
    ]
    for tok_id, norm_d in nearest:
        piece = tokenizer.decode([tok_id])
        lines.append(f"  {piece!r:<16} (id={tok_id:4d})  d/D_vocab = {norm_d:.4f}")
    lines.append("Final-layer mean attention & normalized metric gap from last token:")
    for pos_idx, tok_id in enumerate(ids):
        piece = tokenizer.decode([tok_id])
        lines.append(
            f"  pos {pos_idx:2d} {piece!r:<14}  attn={float(mean_alpha[pos_idx].item()):.3f}  "
            + f"d_hat={float(mean_dhat[pos_idx].item()):.3f}"
        )
    return "\n".join(lines)


def format_concept_triangle(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    word_a: str,
    word_b: str,
    word_c: str,
) -> str:
    """Measure the Euclidean triangle `(A, B, C)` and its gaps in trained ARO-LM space."""
    id_a = tokenizer.encode(word_a).ids[0]
    id_b = tokenizer.encode(word_b).ids[0]
    id_c = tokenizer.encode(word_c).ids[0]
    d_ab = model.token_distance(id_a, id_b)
    d_bc = model.token_distance(id_b, id_c)
    d_ac = model.token_distance(id_a, id_c)
    ordered = sorted([(d_ab, f"({word_a},{word_b})"), (d_bc, f"({word_b},{word_c})"), (d_ac, f"({word_a},{word_c})")])
    return "\n".join(
        [
            f"Concept Triangle in R^{model.cfg.spatial_dim} (normalized by vocab RMS scale):",
            f"  d({word_a}, {word_b}) = {d_ab:.4f}",
            f"  d({word_b}, {word_c}) = {d_bc:.4f}",
            f"  d({word_a}, {word_c}) = {d_ac:.4f}",
            f"  Ordering: {ordered[0][1]} ({ordered[0][0]:.4f}) <= {ordered[1][1]} ({ordered[1][0]:.4f}) <= {ordered[2][1]} ({ordered[2][0]:.4f})",
            f"  Triangle gap defect (d_max - d_mid - d_min): {ordered[2][0] - ordered[1][0] - ordered[0][0]:.4f} (<= 0 exact)",
        ]
    )


def check_order_premises(edges_spec: str, spatial_dim: int = 12, steps: int = 200) -> str:
    """Parse `a<b,b<c,...` premises and check consistency via Observer relaxation."""
    pairs: list[tuple[int, int]] = []
    names: dict[str, int] = {}
    for raw_edge in edges_spec.split(","):
        item = raw_edge.strip()
        if not item:
            continue
        left, right = (part.strip() for part in item.split("<", maxsplit=1))
        if left not in names:
            names[left] = len(names)
        if right not in names:
            names[right] = len(names)
        pairs.append((names[left], names[right]))

    edge_tensor = torch.tensor(pairs, dtype=torch.long)
    pts, axis, energy = relax_bipolar_ordering(
        len(names),
        edge_tensor,
        RelaxOrderConfig(spatial_dim=spatial_dim, steps=steps, seed=0),
    )
    status = "CONTRADICTION DETECTED" if energy > 0.05 else "CONSISTENT"
    proj_t = pts @ axis
    proj = [float(proj_t[i].item()) for i in range(len(names))]
    ranked = sorted(names.items(), key=lambda kv: proj[kv[1]])
    order_str = " < ".join(name for name, _ in ranked)
    return f"Status: {status} (Axiom Energy = {energy:.5f} in R^{spatial_dim})\nInferred order: {order_str}"


class _CLIArgs(argparse.Namespace):
    """Typed argparse namespace for `aro-cli`."""

    cmd: str = ""
    checkpoint: Path = Path()
    tokenizer: Path = Path()
    prompt: str = ""
    max_tokens: int = 40
    temperature: float = 0.0
    top_k: int = 5
    a: str = ""
    b: str = ""
    c: str = ""
    edges: str = ""
    dim: int = 12
    steps: int = 200


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aro-cli", description="ARO geometric AI inspector")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Generate text from an ARO-LM or GPT checkpoint")
    _ = p_gen.add_argument("--checkpoint", type=Path, required=True)
    _ = p_gen.add_argument("--tokenizer", type=Path, required=True)
    _ = p_gen.add_argument("--prompt", type=str, required=True)
    _ = p_gen.add_argument("--max-tokens", type=int, default=40)
    _ = p_gen.add_argument("--temperature", type=float, default=0.0)

    p_ins = sub.add_parser("inspect", help="Inspect ARO-LM workspace geometry and gaps")
    _ = p_ins.add_argument("--checkpoint", type=Path, required=True)
    _ = p_ins.add_argument("--tokenizer", type=Path, required=True)
    _ = p_ins.add_argument("--prompt", type=str, required=True)
    _ = p_ins.add_argument("--top-k", type=int, default=5)

    p_tri = sub.add_parser("triangle", help="Inspect concept triangle distances in ARO-LM space")
    _ = p_tri.add_argument("--checkpoint", type=Path, required=True)
    _ = p_tri.add_argument("--tokenizer", type=Path, required=True)
    _ = p_tri.add_argument("--a", type=str, required=True)
    _ = p_tri.add_argument("--b", type=str, required=True)
    _ = p_tri.add_argument("--c", type=str, required=True)

    p_ord = sub.add_parser("check-order", help="Detect transitivity/cycles via Observer relaxation")
    _ = p_ord.add_argument("--edges", type=str, required=True)
    _ = p_ord.add_argument("--dim", type=int, default=12)
    _ = p_ord.add_argument("--steps", type=int, default=200)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ARO CLI."""
    args = _build_parser().parse_args(argv, namespace=_CLIArgs())
    if args.cmd == "check-order":
        print(check_order_premises(args.edges, spatial_dim=args.dim, steps=args.steps))
        return

    model, _ = load_lm_checkpoint(args.checkpoint)
    tok = Tokenizer.from_file(str(args.tokenizer))
    if args.cmd == "generate":
        ids = tok.encode(args.prompt).ids
        gen_row = model.generate(
            torch.tensor([ids], dtype=torch.long),
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
        )[0]
        print(tok.decode([int(t.item()) for t in gen_row]))
        return

    if not isinstance(model, AROLanguageModel):
        raise TypeError("Workspace and triangle inspection require an ARO-LM checkpoint.")
    if args.cmd == "inspect":
        print(format_workspace_inspection(model, tok, args.prompt, top_k=args.top_k))
    else:
        print(format_concept_triangle(model, tok, args.a, args.b, args.c))


if __name__ == "__main__":  # pragma: no cover
    main()
