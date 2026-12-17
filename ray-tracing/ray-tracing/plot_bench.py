import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("benchmark.csv")))
pixels = [int(r["pixels"]) for r in rows]
cpu = [float(r["cpu_us"]) / 1000 for r in rows]
gpu = [float(r["gpu_us"]) / 1000 for r in rows]
labels = [f'{r["nx"]}x{r["ny"]}' for r in rows]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
ax.plot(pixels, cpu, "o-", label="CPU (OpenMP)", color="#d62728")
ax.plot(pixels, gpu, "s-", label="GPU (OpenCL)", color="#1f77b4")
ax.set_xlabel("Image size, pixels")
ax.set_ylabel("Frame time, ms")
ax.set_title("Ray tracing: frame time vs image size")
ax.set_xscale("log")
ax.set_yscale("log")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
for x, y, lab in zip(pixels, cpu, labels):
    ax.annotate(lab, (x, y), textcoords="offset points", xytext=(0, 8), fontsize=8)

ax = axes[1]
speedup = [float(r["speedup"]) for r in rows]
ax.bar(labels, speedup, color="#2ca02c")
ax.set_ylabel("Speedup (CPU / GPU)")
ax.set_title("GPU speedup vs image size")
ax.grid(True, axis="y", alpha=0.3)
for i, s in enumerate(speedup):
    ax.text(i, s, f"{s:.0f}x", ha="center", va="bottom", fontsize=9)

fig.tight_layout()
fig.savefig("benchmark.png", dpi=150)
print("saved benchmark.png")