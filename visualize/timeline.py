# add a new optional arg: context_windows
def plot_timeline(scene_list, ad_slots, output_path="timeline.png", context_windows=None):
    import matplotlib.pyplot as plt

    def to_sec(x):
        try: return float(x.get_seconds())
        except AttributeError: return float(x)

    scene_secs = [(to_sec(s), to_sec(e)) for (s, e) in scene_list]
    ad_secs = [to_sec(t) for t in ad_slots]

    fig, ax = plt.subplots(figsize=(12, max(2, 0.3 * len(scene_secs) + 1)))

    # scenes as thick bars
    for i, (s, e) in enumerate(scene_secs):
        ax.plot([s, e], [i, i], linewidth=6, label="Scene" if i == 0 else None)

    # shaded context windows (optional)
    if context_windows:
        for j, (a, b) in enumerate(context_windows):
            ax.axvspan(a, b, alpha=0.15, label="Context window" if j == 0 else None)

    # ad slot markers
    for k, t in enumerate(ad_secs):
        ax.axvline(t, linestyle="--", label="Ad slot" if k == 0 else None)

    ax.set_title("Scene timeline with proposed ad slots & STT context")
    ax.set_xlabel("Seconds")
    ax.set_yticks(range(len(scene_secs)))
    ax.set_yticklabels([f"S{i+1}" for i in range(len(scene_secs))])
    if scene_secs:
        ax.set_xlim(left=min(s for s, _ in scene_secs), right=max(e for _, e in scene_secs))
    ax.grid(True, axis="x", linestyle=":", alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
