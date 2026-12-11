# Loads the XPINN's definitions from xpinn_hepatic_colab.py without running its training

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "xpinn_hepatic_colab.py"
TRAIN_MARKER = "history_adam = train_xpinn(nets, log10_K, epochs=cfg.epochs)"


def load(npz_path, quiet=True, patches=None):
    text = SRC.read_text()
    cut = text.index(TRAIN_MARKER)
    prefix = text[:cut]
    # the default NPZ_PATH is a Colab path
    prefix = prefix.replace('self.NPZ_PATH = "hepatic_xpinn_dataset.npz"',
                            f'self.NPZ_PATH = r"{npz_path}"')
    for a, b in (patches or []):
        assert a in prefix, f"patch target not found: {a[:60]}"
        prefix = prefix.replace(a, b)
    # the HVPG helpers are defined after the training call, so add them separately
    hvpg_start = text.index("def _hvpg_from_pressures")
    hvpg_end = text.index("def compare_hvpg_to_cfd")
    prefix = prefix + "\n\n" + text[hvpg_start:hvpg_end]

    ns = {"__name__": "xpinn_prefix", "__file__": str(SRC)}
    if quiet:
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(prefix, str(SRC), "exec"), ns)
        ns["_setup_log"] = buf.getvalue()
    else:
        exec(compile(prefix, str(SRC), "exec"), ns)
    return ns
