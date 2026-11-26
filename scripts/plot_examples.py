"""Cortical surface plotting, five worked examples, on a released subject.

    SBCI_HCP_DIR=hcp-ya python scripts/plot_examples.py [SUBJECT]

The subject is sub-100307, or SUBJECT, as ``sbci download hcp-ya`` writes it into the
folder ``SBCI_HCP_DIR`` names (``hcp-ya`` in the current folder when it is unset). The
figures go into ``sbci-figures`` in the current folder.
"""

# Agg must be selected BEFORE pyplot is imported: a compute node has no display.
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sbci import ContinuousConnectome, load_atlas

if __name__ != "__main__":  # a program read top to bottom; imported, it would run
    raise ImportError(f"{__file__} is a program: run it, do not import it")

DATA = os.environ.get("SBCI_HCP_DIR") or "hcp-ya"  # the folder sbci download hcp-ya wrote
SUBJECT = sys.argv[1] if len(sys.argv) > 1 else "sub-100307"
SUBJECT = SUBJECT if SUBJECT.startswith("sub-") else f"sub-{SUBJECT}"
if not os.path.isfile(f"{DATA}/{SUBJECT}_sc.h5"):
    raise SystemExit(
        f"{DATA}/{SUBJECT}_sc.h5 is missing: `sbci download hcp-ya --subject "
        f"{SUBJECT.removeprefix('sub-')} --out {DATA}` fetches it, the HCP's terms accepted at its "
        "prompt, or SBCI_HCP_DIR names the folder that holds it"
    )
OUT = "sbci-figures"  # in the current folder
os.makedirs(OUT, exist_ok=True)

sc = ContinuousConnectome.load(f"{DATA}/{SUBJECT}_sc.h5")


# --------------------------------------------------------------- 1. simplest
# A per-vertex map, one value for each of the 5124 vertices. Defaults to the
# inflated surface and a lateral + medial view of each hemisphere. The
# connectivity strength of each vertex, its row of the connectome integrated
# against the vertex areas, is the map used throughout.
strength = sc.dense() @ sc.area
strength = strength / strength.max()

figure = sc.plot(strength)
figure.savefig(f"{OUT}/ex1_default.png", dpi=110)
plt.close(figure)
print("1. sc.plot(map)                       -> ex1_default.png")


# ------------------------------------------------------- 2. choosing surfaces
for surface in ("inflated", "white", "sphere"):
    figure = sc.plot(strength, surface=surface, title=f"connectivity strength, {surface}")
    figure.savefig(f"{OUT}/ex2_{surface}.png", dpi=110)
    plt.close(figure)
print("2. surface='inflated'|'white'|'sphere' -> ex2_*.png")


# ------------------------------------------------------------- 3. more views
# Any of: lateral, medial, dorsal, ventral, anterior, posterior.
figure = sc.plot(
    strength,
    views=("lateral", "medial", "dorsal"),
    cmap="viridis",
    title="three views per hemisphere",
)
figure.savefig(f"{OUT}/ex3_views.png", dpi=110)
plt.close(figure)
print("3. views=('lateral','medial','dorsal') -> ex3_views.png")


# ------------------------------------------------ 4. a seed profile, log scale
# Raw density values are around 1e-10 because the file is normalized to unit
# mass over 13 million vertex pairs, so a linear scale shows almost nothing.
profile = sc.seed(vertex=1234)
# np.where would still evaluate log10 on the zeros and warn; the `where`
# argument skips them instead, leaving NaN.
log_profile = np.full_like(profile, np.nan)
np.log10(profile, out=log_profile, where=profile > 0)

figure = sc.plot(
    log_profile,
    cmap="inferno",
    title="seed profile at vertex 1234 (log10 density)",
)
figure.savefig(f"{OUT}/ex4_seed.png", dpi=110)
plt.close(figure)
print("4. log10 of a seed profile             -> ex4_seed.png")


# ---------------------------------------------------------- 5. an atlas, and
#                                                     thresholding a map
# Label 0 means "no region"; set it to NaN so the medial wall is not coloured.
atlas = load_atlas("Desikan")
labels = atlas.labels.astype(float)
labels[labels == 0] = np.nan

figure = sc.plot(labels, cmap="tab20", title=f"{atlas.name}, {atlas.n_regions} regions")
figure.savefig(f"{OUT}/ex5_atlas.png", dpi=110)
plt.close(figure)

# threshold hides values whose magnitude is below the cut, letting the
# underlying surface show through.
figure = sc.plot(
    strength,
    threshold=0.3,
    cmap="viridis",
    title="strength above 0.3 of its peak only",
)
figure.savefig(f"{OUT}/ex5_threshold.png", dpi=110)
plt.close(figure)
print("5. an atlas, and threshold=0.3         -> ex5_atlas.png, ex5_threshold.png")


# ------------------------------------------------------------ what you can set
print("\nArguments to sc.plot():")
print("  surface    'inflated' (default), 'white', 'sphere'")
print("  views      any of lateral, medial, dorsal, ventral, anterior, posterior")
print("  cmap       any matplotlib colormap")
print("  threshold  hide values with |value| below this")
print("  vmin/vmax  fix the colour range; default is the map's own range")
print("  symmetric  centre the scale on zero; defaults to True if the map has both signs")
print("  title      figure title")
print("\nNaN vertices are left uncoloured, which is how the medial wall is shown.")
print("plot() returns a matplotlib Figure, so savefig/close are yours to call.")
