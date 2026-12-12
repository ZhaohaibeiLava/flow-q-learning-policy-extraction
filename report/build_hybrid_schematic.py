"""Draw an explanatory Hybrid FQL schematic without running an experiment."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BLUE = "#075781"
GOLD = "#A58A50"
GRAY = "#647988"
INK = "#21313C"
PALE_BLUE = "#EEF4F7"
PALE_GOLD = "#F8F3E6"
PALE_GRAY = "#F3F5F6"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box(ax, x, y, width, height, label, *, color=BLUE, fill=PALE_BLUE):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=0.9, edgecolor=color, facecolor=fill,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
            fontsize=8.1, linespacing=1.18, color=INK, transform=ax.transAxes)


def arrow(ax, start, end, *, color=GRAY, dashed=False):
    patch = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8,
        linewidth=0.9, color=color,
        linestyle=(0, (2, 1.8)) if dashed else "-",
        shrinkA=1.5, shrinkB=1.5,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)


def main():
    source = ROOT / "src/hybrid_fql.py"
    code = source.read_text()
    # Guard the inference mechanism represented by the diagram.
    for phrase in ("actor_onestep_flow", 'select("critic")',
                   'values.min(axis=0)', 'values.mean(axis=0)',
                   "jnp.argmax(scores)", "if count == 1:",
                   "return agent.sample_actions(observation, seed=seed)"):
        assert phrase in code, phrase

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.1,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.85),
                             gridspec_kw={"wspace": 0.22})
    fig.subplots_adjust(left=0.015, right=0.995, bottom=0.035, top=0.84)
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")

    left, right = axes
    left.set_title("(a) Train once with FQL", fontsize=9, pad=7, color=INK)
    left.text(0.5, 0.97, "Offline data", ha="center", va="center",
              fontsize=8.1, color=GRAY, transform=left.transAxes)
    arrow(left, (0.43, 0.92), (0.235, 0.88))
    arrow(left, (0.57, 0.92), (0.765, 0.88))
    box(left, 0.035, 0.63, 0.40, 0.25, "BC flow\nFlow matching")
    box(left, 0.565, 0.63, 0.40, 0.25, "Critic pair\nTD learning",
        color=GRAY, fill=PALE_GRAY)
    box(left, 0.265, 0.18, 0.47, 0.25,
        "One-step actor\n" + r"$Q$ + distillation", color=GOLD, fill=PALE_GOLD)
    arrow(left, (0.235, 0.63), (0.39, 0.43), color=BLUE)
    arrow(left, (0.765, 0.63), (0.61, 0.43), color=GRAY)
    left.text(0.18, 0.51, "Distillation", ha="center", va="center",
              fontsize=8.0, color=BLUE, transform=left.transAxes)
    left.text(0.82, 0.51, "Q gradient", ha="center", va="center",
              fontsize=8.0, color=GRAY, transform=left.transAxes)
    left.text(0.5, 0.055, "Retain the same checkpoint", ha="center", va="center",
              fontsize=8.0, color=GRAY, transform=left.transAxes)

    right.set_title("(b) Select actions at inference", fontsize=9, pad=7, color=INK)
    right.text(0.23, 0.97, r"State $s$, noise $z_{1:K}$", ha="center", va="center",
               fontsize=8.0, color=GRAY, transform=right.transAxes)
    box(right, 0.035, 0.56, 0.37, 0.28, "Frozen actor\nOne step",
        color=GOLD, fill=PALE_GOLD)
    box(right, 0.605, 0.56, 0.37, 0.28, "Frozen critics\nMean Q / Min Q",
        color=GRAY, fill=PALE_GRAY)
    arrow(right, (0.405, 0.70), (0.605, 0.70), color=GOLD)
    right.text(0.505, 0.82, r"$a_{1:K}$", ha="center", va="center",
               fontsize=8.1, color=INK, transform=right.transAxes)
    right.text(0.505, 0.59, r"$K>1$", ha="center", va="center",
               fontsize=8.0, color=GRAY, transform=right.transAxes)
    box(right, 0.605, 0.18, 0.37, 0.23,
        r"$\arg\max_i S(s,a_i)$" + "\nOne action " + r"$a^*$")
    arrow(right, (0.79, 0.56), (0.79, 0.41))
    box(right, 0.035, 0.18, 0.37, 0.23,
        "Environment\n" + r"$a^*\ \rightarrow\ s'$", color=GRAY, fill=PALE_GRAY)
    arrow(right, (0.605, 0.295), (0.405, 0.295), color=BLUE)
    arrow(right, (0.22, 0.56), (0.22, 0.41), color=GOLD, dashed=True)
    right.text(0.355, 0.48, r"$K=1$", ha="center", va="center",
               fontsize=8.0, color=GOLD, transform=right.transAxes)
    right.text(0.5, 0.055, "BC flow is unused at inference", ha="center", va="center",
               fontsize=8.0, color=GRAY, transform=right.transAxes)

    figures = HERE / "figures"
    generated = HERE / "generated"
    figures.mkdir(exist_ok=True)
    generated.mkdir(exist_ok=True)
    pdf = figures / "hybrid_schematic.pdf"
    png = figures / "hybrid_schematic.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=240)
    plt.close(fig)
    provenance = {
        "date": "2026-12-11",
        "kind": "Explanatory schematic, not a measured experiment result.",
        "experimental_values_embedded": False,
        "training_updates_run": 0,
        "source": {"path": "src/hybrid_fql.py", "sha256": digest(source)},
        "training_entry_point": {
            "path": "scripts/train_original_fql.py",
            "sha256": digest(ROOT / "scripts/train_original_fql.py"),
        },
        "official_upstream_commit": json.loads(
            (ROOT / "outputs/results/fql_cube_task5_seed0_1m/config.json").read_text()
        )["upstream_commit"],
        "builder_sha256": digest(Path(__file__)),
        "figure_inches": [5.5, 1.85],
        "notes": [
            "Training is the existing official FQL run; no Hybrid retraining is introduced.",
            "The actor and both critics use one frozen checkpoint during evaluation.",
            "For K>1, actions come from the one-step actor, not the behavior flow.",
            "Mean-Q and min-Q reductions score the same actor-generated candidates.",
            "K=1 directly calls the official actor sampler and bypasses critic scoring.",
            "Only one selected action is executed before the environment changes state.",
        ],
        "outputs": {p.name: digest(p) for p in (pdf, png)},
    }
    (generated / "hybrid_schematic_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n")
    print("Built hybrid_schematic.pdf/png: 5.5 x 1.85 inches; no experiment data used.")


if __name__ == "__main__":
    main()
