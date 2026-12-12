"""Slim export of trained policies for local use (Rivanna, CPU). Leaves the checkpoints untouched.

    python export_policy.py <out_root> <run_dir> [<run_dir> ...]

Per run, <out_root>/<run name>/ gets:
    policy.pt        EMA policy weights (normalizer included) + resolved config + step, as a plain dict of
                     tensors saved in the legacy (non-zip) format so an older local torch can read it
    config.yaml      the same config, readable
    DONE.json, logs.json.txt, run_info.json   copied from the run
and <out_root>/MD5SUMS lists every file.
"""
import hashlib
import pathlib
import shutil
import sys

import dill
import torch
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export(run, out_root):
    out = out_root / run.name
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(str(run / "checkpoints" / "latest.ckpt"), map_location="cpu", pickle_module=dill)
    cfg = ck["cfg"]
    cfg_yaml = OmegaConf.to_yaml(cfg, resolve=True)
    payload = {
        "state_dict": ck["state_dicts"]["ema_model"],
        "cfg_yaml": cfg_yaml,
        "global_step": dill.loads(ck["pickles"]["global_step"]),
        "epoch": dill.loads(ck["pickles"]["epoch"]),
        "source": str(cfg.source),
        "task_key": str(cfg.task_key),
        "exported_with_torch": torch.__version__,
    }
    torch.save(payload, str(out / "policy.pt"), _use_new_zipfile_serialization=False)
    (out / "config.yaml").write_text(cfg_yaml)
    for name in ("DONE.json", "logs.json.txt", "run_info.json"):
        shutil.copy2(str(run / name), str(out / name))
    size = (out / "policy.pt").stat().st_size / 1e6
    print("{}: step {}, policy.pt {:.0f} MB".format(run.name, payload["global_step"], size), flush=True)


def main():
    out_root = pathlib.Path(sys.argv[1])
    for arg in sys.argv[2:]:
        export(pathlib.Path(arg), out_root)
    lines = ["{}  {}".format(md5(p), p.relative_to(out_root).as_posix())
             for p in sorted(out_root.rglob("*")) if p.is_file() and p.name != "MD5SUMS"]
    (out_root / "MD5SUMS").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
