"""Rewrite a GGUF with this repo's chat template (export_merged.TEMPLATE), a name, newline as EOS, and
default sampler settings that llama-server applies when the client doesn't send its own.

    python stamp_gguf.py spite-4b.gguf --name spite-4b [--llama-cpp ~/llama.cpp]
Needs llama.cpp's gguf-py (--llama-cpp, default ~/models/llama.cpp). Writes a temp copy, then replaces the file.
"""
import argparse
import os
import sys
from pathlib import Path

from export_merged import TEMPLATE

SAMPLING = {"temp": 0.9, "top_p": 0.95}  # no repeat penalty: it suppresses repeated swears (A/B: hostile 83% vs 98%)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--llama-cpp", type=Path, default=Path("~/models/llama.cpp").expanduser())
    a = ap.parse_args()
    sys.path[:0] = [str(a.llama_cpp / "gguf-py"), str(a.llama_cpp / "gguf-py/gguf/scripts")]
    import gguf
    from gguf_new_metadata import MetadataDetails, copy_with_new_metadata

    F, I = gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.INT32
    meta = {gguf.Keys.General.NAME: MetadataDetails(gguf.GGUFValueType.STRING, a.name),
            gguf.Keys.Tokenizer.CHAT_TEMPLATE: MetadataDetails(gguf.GGUFValueType.STRING, TEMPLATE),
            gguf.Keys.Tokenizer.EOS_ID: MetadataDetails(gguf.GGUFValueType.UINT32, 198)}
    for k, v in SAMPLING.items():
        meta[f"general.sampling.{k}"] = MetadataDetails(I if isinstance(v, int) else F, v)
    reader = gguf.GGUFReader(a.gguf, "r")
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    tmp = a.gguf.with_suffix(".tmp.gguf")
    writer = gguf.GGUFWriter(tmp, arch=arch, endianess=reader.endianess)
    align = reader.get_field(gguf.Keys.General.ALIGNMENT)
    if align is not None:
        writer.data_alignment = align.contents()
    copy_with_new_metadata(reader, writer, meta, ["general.sampling.penalty_repeat", "general.sampling.penalty_last_n"])
    os.replace(tmp, a.gguf)
    print(f"stamped {a.gguf}")


if __name__ == "__main__":
    main()
