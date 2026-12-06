"""Reproducible sizing verification, real Python AST structural audit,
and Matryoshka prefix-filtering micro-benchmark for:

  "From Vector Retrieval to Agentic Context Synthesis for
   Repository-Scale Code Intelligence: A Critical Survey"

All outputs are saved deterministically to ../results/benchmark_results.json
and ../figures/*.pdf.
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def count_code_tokens(text: str) -> int:
    """Count lexical code tokens via identifier/operator regex."""
    return len(TOKEN_RE.findall(text))


def verify_5m_loc_sizing() -> Dict[str, float]:
    """Verify first-order storage calculations for the 5M-LOC reference model."""
    n_chunks = 450_000
    n_edges = 1_200_000
    avg_tokens = 180
    d_dense = 1536
    m_hnsw = 32
    d_colbert = 128

    s_raw_bytes = n_chunks * d_dense * 4  # FP32
    # HNSW adjacency: Layer 0 holds up to 2*M neighbors; upper layers average ~M/(m_L-1)
    # Using classic simplified 1.25 * M * 8 bytes (64-bit) vs uint32 (4-byte) Layer-0-aware
    s_hnsw_graph_64 = n_chunks * m_hnsw * 8 * 1.25
    s_hnsw_graph_32_layer0 = n_chunks * (2 * m_hnsw + 8) * 4  # 2M at L0 + ~8 upper links, uint32
    s_hnsw_total_gb = (s_raw_bytes + s_hnsw_graph_64) / 1e9

    # 10^8 chunks (~18B tokens at 180 tok/chunk)
    s_100m_raw_gb = (100_000_000 * d_dense * 4) / 1e9
    s_100m_graph_gb = (100_000_000 * m_hnsw * 8 * 1.25) / 1e9

    # DiskANN PQ m=32 bytes/vector in RAM
    s_diskann_ram_mb = (n_chunks * 32) / 1e6

    # ColBERT token vectors
    total_tok_vecs = n_chunks * avg_tokens
    s_colbert_fp16_gb = (total_tok_vecs * d_colbert * 2) / 1e9
    s_colbert_fp32_gb = (total_tok_vecs * d_colbert * 4) / 1e9
    # ColBERTv2: 2-bit residual (128 * 2 / 8 = 32 B) + 2-byte centroid ID = 34 B/token
    s_colbertv2_32b_gb = (total_tok_vecs * 32) / 1e9
    s_colbertv2_34b_gb = (total_tok_vecs * 34) / 1e9

    # CSR Graph: indptr (N+1) * 8B + indices |E| * 8B (or 4B)
    s_csr_64_mb = ((n_chunks + 1) * 8 + n_edges * 8) / 1e6
    s_csr_32_mb = ((n_chunks + 1) * 8 + n_edges * 4) / 1e6

    return {
        "n_chunks": n_chunks,
        "n_edges": n_edges,
        "s_raw_gb": round(s_raw_bytes / 1e9, 4),
        "s_raw_gib": round(s_raw_bytes / (1024**3), 4),
        "s_hnsw_graph_64_mb": round(s_hnsw_graph_64 / 1e6, 2),
        "s_hnsw_graph_32_l0_mb": round(s_hnsw_graph_32_layer0 / 1e6, 2),
        "s_hnsw_total_gb": round(s_hnsw_total_gb, 4),
        "s_100m_raw_gb": round(s_100m_raw_gb, 2),
        "s_100m_graph_gb": round(s_100m_graph_gb, 2),
        "s_100m_total_gb": round(s_100m_raw_gb + s_100m_graph_gb, 2),
        "s_diskann_ram_mb": round(s_diskann_ram_mb, 2),
        "total_token_vectors": total_tok_vecs,
        "s_colbert_fp16_gb": round(s_colbert_fp16_gb, 4),
        "s_colbert_fp32_gb": round(s_colbert_fp32_gb, 4),
        "s_colbertv2_32b_gb": round(s_colbertv2_32b_gb, 4),
        "s_colbertv2_34b_gb": round(s_colbertv2_34b_gb, 4),
        "s_csr_64_mb": round(s_csr_64_mb, 2),
        "s_csr_32_mb": round(s_csr_32_mb, 2),
    }


def collect_python_corpus() -> List[Tuple[str, pathlib.Path]]:
    """Collect real multi-file Python sources from Python stdlib and matplotlib."""
    lib_dir = pathlib.Path(sys.executable).parent / "Lib"
    corpus: List[Tuple[str, pathlib.Path]] = []

    for f in sorted(lib_dir.rglob("*.py")):
        parts = set(f.parts)
        if "site-packages" in parts or "test" in parts or "tests" in parts or "__pycache__" in parts:
            continue
        corpus.append(("stdlib", f))

    mp_dir = lib_dir / "site-packages" / "matplotlib"
    if mp_dir.exists():
        for f in sorted(mp_dir.rglob("*.py")):
            if "tests" in f.parts or "testing" in f.parts or "__pycache__" in f.parts:
                continue
            corpus.append(("matplotlib", f))

    return corpus


def extract_skeleton_tokens(source: str, tree: ast.Module, keep_docstrings: bool) -> int:
    """Measure token count of AST interface skeletons (classes, signatures, optional docstrings)."""
    lines = source.splitlines()
    kept_segments: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            # Header lines up to first body statement
            start = node.lineno - 1
            if node.body:
                first_stmt = node.body[0]
                header_end = max(start + 1, first_stmt.lineno - 1)
                kept_segments.append("\n".join(lines[start:header_end]))
                if keep_docstrings and isinstance(first_stmt, ast.Expr) and isinstance(
                    first_stmt.value, ast.Constant
                ) and isinstance(first_stmt.value.value, str):
                    ds_start = first_stmt.lineno - 1
                    ds_end = first_stmt.end_lineno or (ds_start + 1)
                    kept_segments.append("\n".join(lines[ds_start:ds_end]))
                kept_segments.append("    ...")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            s = node.lineno - 1
            e = node.end_lineno or (s + 1)
            kept_segments.append("\n".join(lines[s:e]))

    return count_code_tokens("\n".join(kept_segments))


def run_python_structural_audit() -> Dict[str, object]:
    """Audit real multi-file Python code for chunk severance, skeletonization, and call-graph skew."""
    corpus = collect_python_corpus()
    window_sizes = [128, 256, 512]

    total_files = 0
    parse_failures = 0
    total_loc = 0
    total_tokens = 0
    skeleton_with_doc_tokens = 0
    skeleton_sig_only_tokens = 0

    total_functions = 0
    severed_counts = {w: 0 for w in window_sizes}
    # Function spans that fit within a single window (eligible to be intact) vs total
    eligible_counts = {w: 0 for w in window_sizes}
    severed_eligible_counts = {w: 0 for w in window_sizes}

    call_target_counts: Counter[str] = Counter()
    attr_call_counts: Counter[str] = Counter()
    name_call_counts: Counter[str] = Counter()

    for _pkg, path in corpus:
        try:
            source = path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(source)
        except SyntaxError:
            parse_failures += 1
            continue

        total_files += 1
        lines = source.splitlines()
        total_loc += len(lines)

        # Tokenize line by line to compute exact token offsets per line
        line_token_counts = [count_code_tokens(ln) for ln in lines]
        cum_tokens = [0]
        for c in line_token_counts:
            cum_tokens.append(cum_tokens[-1] + c)
        file_tokens = cum_tokens[-1]
        total_tokens += file_tokens

        skeleton_with_doc_tokens += extract_skeleton_tokens(source, tree, keep_docstrings=True)
        skeleton_sig_only_tokens += extract_skeleton_tokens(source, tree, keep_docstrings=False)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno:
                s_tok = cum_tokens[node.lineno - 1]
                e_tok = cum_tokens[min(node.end_lineno, len(lines))]
                if e_tok <= s_tok:
                    continue
                total_functions += 1
                fn_len = e_tok - s_tok
                for w in window_sizes:
                    chunk_start = s_tok // w
                    chunk_end = (e_tok - 1) // w
                    if chunk_end > chunk_start:
                        severed_counts[w] += 1
                    if fn_len <= w:
                        eligible_counts[w] += 1
                        if chunk_end > chunk_start:
                            severed_eligible_counts[w] += 1

            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    target = node.func.id
                    call_target_counts[target] += 1
                    name_call_counts[target] += 1
                elif isinstance(node.func, ast.Attribute):
                    target = f".{node.func.attr}"
                    call_target_counts[target] += 1
                    attr_call_counts[node.func.attr] += 1

    # Compute Pareto / Lorenz concentration of static call targets
    total_calls = sum(call_target_counts.values())
    unique_targets = len(call_target_counts)
    sorted_counts = [c for _, c in call_target_counts.most_common()]
    top_1_pct_k = max(1, int(math.ceil(0.01 * unique_targets)))
    top_5_pct_k = max(1, int(math.ceil(0.05 * unique_targets)))
    top_10_pct_k = max(1, int(math.ceil(0.10 * unique_targets)))

    top_1_share = sum(sorted_counts[:top_1_pct_k]) / total_calls * 100.0
    top_5_share = sum(sorted_counts[:top_5_pct_k]) / total_calls * 100.0
    top_10_share = sum(sorted_counts[:top_10_pct_k]) / total_calls * 100.0

    # Lorenz points (every 1% of unique targets)
    cum_edges = np.cumsum(sorted_counts) / total_calls * 100.0
    lorenz_x = np.linspace(0, 100, 101)
    lorenz_y = [0.0]
    for p in range(1, 101):
        idx = min(unique_targets - 1, max(0, int(math.ceil(p / 100.0 * unique_targets)) - 1))
        lorenz_y.append(float(cum_edges[idx]))

    return {
        "total_files": total_files,
        "parse_failures": parse_failures,
        "total_loc": total_loc,
        "total_tokens": total_tokens,
        "total_functions": total_functions,
        "skeleton_with_doc_tokens": skeleton_with_doc_tokens,
        "skeleton_sig_only_tokens": skeleton_sig_only_tokens,
        "compression_with_doc_ratio": round(total_tokens / max(1, skeleton_with_doc_tokens), 2),
        "compression_sig_only_ratio": round(total_tokens / max(1, skeleton_sig_only_tokens), 2),
        "token_reduction_with_doc_pct": round(
            (1.0 - skeleton_with_doc_tokens / max(1, total_tokens)) * 100.0, 2
        ),
        "token_reduction_sig_only_pct": round(
            (1.0 - skeleton_sig_only_tokens / max(1, total_tokens)) * 100.0, 2
        ),
        "severed_rate_all_pct": {
            str(w): round(severed_counts[w] / total_functions * 100.0, 2) for w in window_sizes
        },
        "severed_rate_fitting_pct": {
            str(w): round(severed_eligible_counts[w] / max(1, eligible_counts[w]) * 100.0, 2)
            for w in window_sizes
        },
        "eligible_fraction_pct": {
            str(w): round(eligible_counts[w] / total_functions * 100.0, 2) for w in window_sizes
        },
        "total_static_calls": total_calls,
        "unique_call_targets": unique_targets,
        "top_1_pct_share": round(top_1_share, 2),
        "top_5_pct_share": round(top_5_share, 2),
        "top_10_pct_share": round(top_10_share, 2),
        "top_10_targets": call_target_counts.most_common(10),
        "lorenz_x": lorenz_x.tolist(),
        "lorenz_y": lorenz_y,
    }


def run_mrl_funnel_benchmark() -> Dict[str, object]:
    """Reproducible NumPy micro-benchmark of two-stage MRL prefix filtering vs exact d=1536 scan.

    Constructs a clustered synthetic corpus (N=20,000, d=1536) where early prefix dimensions
    capture coarse repository-topic clusters while trailing dimensions carry fine-grained
    intra-cluster signature discrimination, yielding a realistic Recall@10 vs. latency frontier.
    """
    rng = np.random.default_rng(42)
    n_docs = 20_000
    n_queries = 200
    d_full = 1536
    n_clusters = 150  # ~133 docs/cluster so small candidate pools stress prefix ranking

    # Coarse semantic structure decays smoothly across prefix dims; intra-cluster signal is isotropic
    coarse_weights = np.exp(-np.arange(d_full) / 220.0).astype(np.float32)
    centroids = rng.normal(0.0, 1.0, size=(n_clusters, d_full)).astype(np.float32) * coarse_weights

    doc_assign = rng.integers(0, n_clusters, size=n_docs)
    docs = centroids[doc_assign] + 0.85 * rng.normal(0.0, 1.0, size=(n_docs, d_full)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)

    q_assign = rng.integers(0, n_clusters, size=n_queries)
    queries = centroids[q_assign] + 0.70 * rng.normal(0.0, 1.0, size=(n_queries, d_full)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    # Exact baseline at d=1536
    exact_latencies_ms: List[float] = []
    exact_top10 = np.empty((n_queries, 10), dtype=np.int64)
    # Warm-up
    _ = docs @ queries[0]
    for qi in range(n_queries):
        t0 = time.perf_counter()
        scores = docs @ queries[qi]
        top10 = np.argpartition(scores, -10)[-10:]
        top10 = top10[np.argsort(-scores[top10])]
        exact_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        exact_top10[qi] = top10

    exact_median_ms = float(np.median(exact_latencies_ms))

    prefix_dims = [64, 128, 256, 512]
    cand_budgets = [25, 60, 150, 300]
    funnel_results: List[Dict[str, float]] = []

    for d_pref in prefix_dims:
        docs_pref = np.ascontiguousarray(docs[:, :d_pref])
        docs_pref /= np.linalg.norm(docs_pref, axis=1, keepdims=True)
        q_pref = np.ascontiguousarray(queries[:, :d_pref])
        q_pref /= np.linalg.norm(q_pref, axis=1, keepdims=True)

        # Warm-up
        _ = docs_pref @ q_pref[0]

        for k_cand in cand_budgets:
            lats: List[float] = []
            recalls: List[float] = []
            for qi in range(n_queries):
                t0 = time.perf_counter()
                coarse_scores = docs_pref @ q_pref[qi]
                cands = np.argpartition(coarse_scores, -k_cand)[-k_cand:]
                fine_scores = docs[cands] @ queries[qi]
                fine_top10 = cands[np.argsort(-fine_scores)[:10]]
                lats.append((time.perf_counter() - t0) * 1000.0)
                overlap = len(set(fine_top10.tolist()) & set(exact_top10[qi].tolist()))
                recalls.append(overlap / 10.0)

            med_ms = float(np.median(lats))
            funnel_results.append({
                "d_prefix": d_pref,
                "k_cand": k_cand,
                "median_latency_ms": round(med_ms, 3),
                "speedup_vs_exact": round(exact_median_ms / med_ms, 2),
                "recall_at_10": round(float(np.mean(recalls)) * 100.0, 2),
                "prefix_ram_reduction_x": round(d_full / d_pref, 1),
            })

    return {
        "n_docs": n_docs,
        "n_queries": n_queries,
        "d_full": d_full,
        "exact_median_latency_ms": round(exact_median_ms, 3),
        "results": funnel_results,
    }


def plot_fig2_oracle_gap() -> None:
    """Plot verified CrossCodeEval StarCoder-15.5B Code Match EM from Ding et al. (NeurIPS 2023)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    labels = ["In-File\nOnly", "BM25\nSparse", "UniXcoder\nDense", "OpenAI Ada\nDense", "Oracle\nContext"]
    py_scores = [8.82, 15.72, 15.87, 16.47, 21.01]
    avg_scores = [7.40, 13.77, 13.13, 14.46, 18.39]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.4, 3.25))
    bars_py = ax.bar(x - width / 2, py_scores, width, label="Python Split", color="#2B5B84", edgecolor="black", linewidth=0.5)
    bars_avg = ax.bar(x + width / 2, avg_scores, width, label="4-Language Mean (Py/Java/TS/C#)", color="#6BAED6", edgecolor="black", linewidth=0.5)

    ax.axhline(21.01, color="#B2182B", linestyle="--", linewidth=0.9, alpha=0.85)
    ax.text(0.02, 21.55, "Python Oracle Ceiling (21.01%)", color="#B2182B", fontsize=8, fontweight="bold")

    # Annotate Delta_gap on Python cleanly above bar label
    ax.annotate(
        "",
        xy=(3 - width / 2, 21.01),
        xytext=(3 - width / 2, 17.55),
        arrowprops=dict(arrowstyle="<->", color="#B2182B", lw=1.2),
    )
    ax.text(2.78, 19.35, "$\\Delta_{\\mathrm{gap}}=21.6\\%$", ha="right", color="#B2182B", fontsize=8, fontweight="bold")

    for bars in (bars_py, bars_avg):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.32, f"{h:.2f}%", ha="center", va="bottom", fontsize=6.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Code Match Exact Match (%)")
    ax.set_ylim(0, 26.8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.02), fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_oracle_gap.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_structural_audit(audit: Dict[str, object]) -> None:
    """Plot real empirical AST severance & call-graph hub skew across 1,119 Python files."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

    # Panel A: Fixed-Window AST Severance
    windows = ["128 tok", "256 tok", "512 tok"]
    all_sev = [audit["severed_rate_all_pct"][w] for w in ("128", "256", "512")]
    fit_sev = [audit["severed_rate_fitting_pct"][w] for w in ("128", "256", "512")]

    x = np.arange(len(windows))
    width = 0.35
    b1 = ax1.bar(x - width / 2, all_sev, width, label="All Functions", color="#D95F02", edgecolor="black", linewidth=0.5)
    b2 = ax1.bar(x + width / 2, fit_sev, width, label="Functions $\\leq W$ (Avoidable)", color="#7570B3", edgecolor="black", linewidth=0.5)

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7)

    ax1.set_xticks(x)
    ax1.set_xticklabels(windows)
    ax1.set_ylabel("Functions Severed by Window (%)")
    ax1.set_title("(a) Fixed-Token AST Fragmentation", fontsize=9)
    ax1.set_ylim(0, 78)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Panel B: Static Call-Graph Hub-Node Concentration
    lx = np.array(audit["lorenz_x"])
    ly = np.array(audit["lorenz_y"])
    ax2.plot(lx, ly, color="#1B9E77", linewidth=1.8, label="Observed Call Targets")
    ax2.plot([0, 100], [0, 100], color="#888888", linestyle="--", linewidth=0.9, label="Uniform Degree")
    ax2.scatter([1, 5, 10], [audit["top_1_pct_share"], audit["top_5_pct_share"], audit["top_10_pct_share"]], color="#B2182B", zorder=5, s=22)

    ax2.annotate(
        f"Top 1% targets:\n{audit['top_1_pct_share']:.1f}% of calls",
        xy=(1, audit["top_1_pct_share"]),
        xytext=(14, audit["top_1_pct_share"] - 10),
        arrowprops=dict(arrowstyle="->", color="#B2182B", lw=0.9),
        fontsize=7.5,
        color="#B2182B",
        fontweight="bold",
    )
    ax2.annotate(
        f"Top 5%: {audit['top_5_pct_share']:.1f}%",
        xy=(5, audit["top_5_pct_share"]),
        xytext=(24, audit["top_5_pct_share"] - 6),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8),
        fontsize=7.5,
    )

    ax2.set_xlabel("Top-Ranked Unique Callee Symbols (%)")
    ax2.set_ylabel("Cumulative Call Edges (%)")
    ax2.set_title("(b) Static Call-Edge Concentration", fontsize=9)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_structural_audit.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_vector_scaling(sizing: Dict[str, float], mrl: Dict[str, object]) -> None:
    """Plot 5M-LOC index storage breakdown and measured MRL funnel trade-offs."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05))

    # Panel A: 5M-LOC Storage Breakdown (Log scale, GB)
    backends = ["CSR Graph", "DiskANN (RAM)", "ColBERTv2 (34B)", "HNSW (FP32)", "ColBERT (FP16)", "ColBERT (FP32)"]
    ram_gb = [
        sizing["s_csr_64_mb"] / 1000.0,
        sizing["s_diskann_ram_mb"] / 1000.0,
        sizing["s_colbertv2_34b_gb"],
        sizing["s_hnsw_total_gb"],
        sizing["s_colbert_fp16_gb"],
        sizing["s_colbert_fp32_gb"],
    ]
    colors = ["#1B9E77", "#2B5B84", "#6BAED6", "#7570B3", "#D95F02", "#B2182B"]
    xpos = np.arange(len(backends))
    bars = ax1.bar(xpos, ram_gb, width=0.62, color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_yscale("log")
    ax1.set_ylim(0.005, 115)
    for b, val in zip(bars, ram_gb):
        lbl = f"{val*1000:.1f} MB" if val < 0.1 else f"{val:.2f} GB"
        ax1.text(b.get_x() + b.get_width() / 2, val * 1.20, lbl, ha="center", va="bottom", fontsize=6.3)

    ax1.set_xticks(xpos)
    ax1.set_xticklabels(backends, rotation=24, ha="right", fontsize=7.0)
    ax1.set_ylabel("Primary Index Footprint (GB, log)")
    ax1.set_title("(a) 5M-LOC Index Footprint ($N=450$K)", fontsize=9)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: MRL Two-Stage Funnel (Latency vs Recall@10)
    results = mrl["results"]
    palette = {64: "#B2182B", 128: "#D95F02", 256: "#2B5B84", 512: "#1B9E77"}
    for d_pref in [64, 128, 256, 512]:
        sub = [r for r in results if r["d_prefix"] == d_pref]
        xs = [r["median_latency_ms"] for r in sub]
        ys = [r["recall_at_10"] for r in sub]
        ax2.plot(xs, ys, marker="o", markersize=4.2, linewidth=1.4, color=palette[d_pref], label=f"Prefix $d'={d_pref}$")

    min_rec = min(r["recall_at_10"] for r in results)
    y_bot = max(0, math.floor((min_rec - 8) / 10.0) * 10)
    ax2.axvline(mrl["exact_median_latency_ms"], color="#444444", linestyle="--", linewidth=1.0)
    ax2.text(
        mrl["exact_median_latency_ms"] - 0.35,
        82,
        f"Exact $d=1536$\n({mrl['exact_median_latency_ms']:.2f} ms)",
        ha="right",
        va="center",
        fontsize=7.0,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
    )

    ax2.set_xlabel("Median Query Latency (ms, $N=20$K)")
    ax2.set_ylabel("Recall@10 vs. Exact $d=1536$ (%)")
    ax2.set_title("(b) Two-Stage MRL Prefix Re-Ranking", fontsize=9)
    ax2.set_xlim(0, mrl["exact_median_latency_ms"] + 1.0)
    ax2.set_ylim(y_bot, 105)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="#CCCCCC", fontsize=7.0, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_vector_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("1. Verifying 5M-LOC analytical sizing model...")
    sizing = verify_5m_loc_sizing()

    print("2. Running structural AST & call-skew audit on local Python codebase...")
    audit = run_python_structural_audit()

    print("3. Running reproducible MRL prefix-filtering micro-benchmark...")
    mrl = run_mrl_funnel_benchmark()

    payload = {
        "sizing_5m_loc": sizing,
        "python_structural_audit": audit,
        "mrl_funnel_benchmark": mrl,
    }
    out_json = RESULTS_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("4. Rendering vector figures...")
    plot_fig2_oracle_gap()
    plot_fig3_structural_audit(audit)
    plot_fig4_vector_scaling(sizing, mrl)

    print("Done. Summary:")
    print(f"  Corpus files analyzed: {audit['total_files']} ({audit['total_loc']} LOC, {audit['total_functions']} functions)")
    print(f"  Severed (all / fitting @256 tok): {audit['severed_rate_all_pct']['256']}% / {audit['severed_rate_fitting_pct']['256']}%")
    print(f"  Skeleton compression (w/ doc / sig-only): {audit['compression_with_doc_ratio']}x / {audit['compression_sig_only_ratio']}x")
    print(f"  Static call skew (top 1% / top 5% targets): {audit['top_1_pct_share']}% / {audit['top_5_pct_share']}%")
    print(f"  Exact d=1536 median latency: {mrl['exact_median_latency_ms']} ms")


if __name__ == "__main__":
    main()
