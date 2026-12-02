"""Loads the pretrained V-JEPA2 video encoder and applies LoRA to its attention projections."""
import contextlib
import io
import os
import sys

NUM_CONTEXT_FRAMES = 8

_vjepa2_import_ready = False


def init_vjepa2_import(vjepa2_dir):
    """Adds the V-JEPA2 clone and its parent folder to sys.path; call before load_encoder().

    V-JEPA2 is not pip-installable and imports itself by name, so it is imported from the clone.

    Args:
        vjepa2_dir: path to the clone; the folder must be named `vjepa2`.
    """
    global _vjepa2_import_ready
    if not os.path.isdir(vjepa2_dir):
        raise FileNotFoundError(
            f"No directory found at {vjepa2_dir!r} -- clone "
            f"https://github.com/facebookresearch/vjepa2 there first."
        )
    if os.path.basename(os.path.normpath(vjepa2_dir)) != "vjepa2":
        raise ValueError(
            f"vjepa2_dir={vjepa2_dir!r} must be a folder literally named 'vjepa2' (its own code "
            f"imports itself as `import vjepa2....`) -- rename the clone, or re-clone without "
            f"renaming it."
        )
    vjepa2_parent_dir = os.path.dirname(os.path.abspath(vjepa2_dir))
    for p in (vjepa2_dir, vjepa2_parent_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    _vjepa2_import_ready = True


def _import_init_module():
    if not _vjepa2_import_ready:
        raise RuntimeError(
            "init_vjepa2_import(vjepa2_dir) must be called before load_encoder()."
        )
    from vjepa2.evals.image_classification_frozen.modelcustom.vit_encoder import init_module
    return init_module


_ENCODER_MODEL_KWARGS = {
    "encoder": {
        "checkpoint_key": "target_encoder",
        "img_temporal_dim_size": None,
        "model_name": "vit_large",
        "patch_size": 16,
        "tubelet_size": 2,
        "uniform_power": True,
        "use_rope": True,
        "use_activation_checkpointing": True,
    }
}


def load_encoder(checkpoint_path, num_context_frames=NUM_CONTEXT_FRAMES, resolution=(256, 512),
                  out_layers=None):
    """Loads the pretrained V-JEPA2 ViT-L encoder.

    Args:
        out_layers: 0-based block indices to tap; the encoder then returns a list of their
            normed outputs instead of the final-layer tensor.
    """
    if num_context_frames % 2 != 0:
        raise ValueError(f"num_context_frames={num_context_frames} must be even (tubelet_size=2)")
    init_module = _import_init_module()
    with contextlib.redirect_stdout(io.StringIO()):   # init_module prints the whole ViT architecture
        encoder = init_module(
            resolution=resolution,
            checkpoint=checkpoint_path,
            model_kwargs=_ENCODER_MODEL_KWARGS,
            wrapper_kwargs={"img_as_video_nframes": num_context_frames},
            register_prehook=False,
        )
    if out_layers:
        encoder.out_layers = list(out_layers)
    return encoder


def apply_lora(encoder, rank=8, alpha=16, dropout=0.05):
    """Injects LoRA into the packed `qkv` projection of every attention block (the rest is untouched)."""
    from peft import LoraConfig, inject_adapter_in_model
    lora_config = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=["qkv"], bias="none",
    )
    inject_adapter_in_model(lora_config, encoder, adapter_name="default")
    return encoder
