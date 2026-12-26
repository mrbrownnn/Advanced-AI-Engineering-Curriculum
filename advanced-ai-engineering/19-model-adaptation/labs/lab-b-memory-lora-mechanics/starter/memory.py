"""Training-state memory: prediction and inventory (Lesson 19.2). You write this file.

All results are bytes. `shapes` is a list of (d_out, d_in), one per adapted layer.
"""
from __future__ import annotations


def trainable_bytes(n: int, *, weight: int, grad: int, master: int, moments: int) -> int:
    """State bytes for n trained parameters. Each argument is bytes per parameter for that state."""
    raise NotImplementedError("HINT: every trained parameter pays for every state it has.")


def full_finetune_bytes(psi: int) -> int:
    """Full fine-tuning of psi parameters in the ZeRO mixed-precision Adam layout."""
    raise NotImplementedError("HINT: Lesson 19.2 lists five states: two in fp16 and three in fp32.")


def lora_bytes(psi: int, psi_lora: int) -> int:
    """Frozen 16-bit base of psi parameters plus psi_lora adapter parameters, all adapter state in fp32."""
    raise NotImplementedError("HINT: what does a frozen parameter not have?")


def qlora_bytes(psi_4bit: int, psi_lora: int, *, constants: int = 0, psi_16bit: int = 0) -> int:
    """As lora_bytes, with psi_4bit parameters stored in 4 bits.

    constants  bytes of quantization scales
    psi_16bit  frozen parameters that stay in 16 bits (embeddings, norms, output head)
    psi_4bit is even.
    """
    raise NotImplementedError("HINT: two parameters share one byte. List what is not quantized separately.")


def lora_param_count(shapes, r: int) -> int:
    """Trainable parameters when every layer in `shapes` gets rank r."""
    raise NotImplementedError("HINT: count the entries of A and of B.")


def flop_ratio(shapes, r: int) -> float:
    """Unmerged adapter FLOPs divided by base FLOPs, over the layers in `shapes` only."""
    raise NotImplementedError("HINT: sum both sides over layers before you divide.")


def inventory(model, optimizer) -> dict[str, int]:
    """Measured state bytes, keyed "<group>:<dtype>", for example "grad:float32".

    Groups: "frozen" (parameters that do not require gradients, and buffers), "trainable",
    "grad", and "optimizer" (every tensor in optimizer.state). Write dtypes without the
    "torch." prefix. Leave out groups with no bytes. Tensors that share storage, such as
    tied weights, count once: compare tensor.untyped_storage().data_ptr().
    """
    raise NotImplementedError("HINT: model.parameters() removes shared Parameter objects, not shared storage.")
