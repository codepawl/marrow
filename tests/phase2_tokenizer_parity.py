"""Differential parity test comparing marrow_tokenizer against HuggingFace tokenizers."""

import ctypes
import json
import sys
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, __version__ as tokenizers_version

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
DLL_PATH = REPO_ROOT / "build" / "marrow_py.dll"
RECEIPT_PATH = REPO_ROOT / "results" / "phase2-tokenizer-parity.json"


def load_marrow_library():
    library = ctypes.CDLL(str(DLL_PATH))
    library.blood_thread_enter.argtypes = []
    library.blood_thread_enter.restype = None
    library.blood_thread_leave.argtypes = []
    library.blood_thread_leave.restype = None
    library.blood_last_trap_code.argtypes = []
    library.blood_last_trap_code.restype = ctypes.c_int32

    library.marrow_tokenize_encode_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    library.marrow_tokenize_encode_json.restype = ctypes.c_int32

    library.marrow_tokenize_decode_json.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    library.marrow_tokenize_decode_json.restype = ctypes.c_int32
    return library


def call_marrow_encode(library, spec_bytes: bytes, sample_text: str, add_special: bool):
    text_bytes = sample_text.encode("utf-8")
    capacity = 4096
    output_ids = (ctypes.c_uint32 * capacity)()
    output_length = (ctypes.c_uint64 * 1)()
    status = library.marrow_tokenize_encode_json(
        spec_bytes,
        len(spec_bytes),
        text_bytes,
        len(text_bytes),
        1 if add_special else 0,
        output_ids,
        capacity,
        output_length,
        1,
    )
    trap_code = library.blood_last_trap_code()
    if status != 0 or trap_code != 0:
        raise RuntimeError(f"marrow_tokenize_encode_json failed: status={status} trap={trap_code}")
    return [int(output_ids[position]) for position in range(int(output_length[0]))]


def call_marrow_decode(library, spec_bytes: bytes, token_ids, skip_special: bool) -> str:
    id_count = len(token_ids)
    id_array = (ctypes.c_uint32 * max(id_count, 1))(*token_ids) if id_count > 0 else (ctypes.c_uint32 * 1)()
    capacity = 16384
    output_buffer = ctypes.create_string_buffer(capacity)
    output_length = (ctypes.c_uint64 * 1)()
    status = library.marrow_tokenize_decode_json(
        spec_bytes,
        len(spec_bytes),
        id_array,
        id_count,
        1 if skip_special else 0,
        output_buffer,
        capacity,
        output_length,
        1,
    )
    trap_code = library.blood_last_trap_code()
    if status != 0 or trap_code != 0:
        raise RuntimeError(f"marrow_tokenize_decode_json failed: status={status} trap={trap_code}")
    return output_buffer.raw[: int(output_length[0])].decode("utf-8")


def build_bpe_tokenizer() -> Tokenizer:
    alphabet_chars = list(pre_tokenizers.ByteLevel.alphabet())
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    for character in alphabet_chars:
        if character not in vocab:
            vocab[character] = len(vocab)
    merge_pairs = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        ("Ġ", "w"),
        ("Ġw", "o"),
        ("r", "l"),
        ("rl", "d"),
        ("Ġwo", "rld"),
        ("t", "h"),
        ("th", "e"),
        ("Ġ", "q"),
        ("u", "i"),
        ("c", "k"),
        ("d", "e"),
        ("de", "e"),
        ("dee", "p"),
        ("Ġ", "l"),
        ("e", "a"),
        ("r", "n"),
        ("i", "n"),
        ("in", "g"),
        ("1", "2"),
        ("12", "3"),
        ("123", "4"),
        ("1234", "5"),
    ]
    for first, second in merge_pairs:
        merged = first + second
        if merged not in vocab:
            vocab[merged] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merge_pairs, unk_token="<unk>"))
    tokenizer.add_special_tokens(
        [
            AddedToken("<unk>", special=True),
            AddedToken("<bos>", special=True),
            AddedToken("<eos>", special=True),
        ]
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[("<bos>", bos_id), ("<eos>", eos_id)],
    )
    return tokenizer


def build_wordpiece_tokenizer() -> Tokenizer:
    vocab = {
        "[UNK]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "hello": 3,
        "world": 4,
        ",": 5,
        "un": 6,
        "##break": 7,
        "##able": 8,
        "tensor": 9,
        "##s": 10,
        ".": 11,
        "deep": 12,
        "learn": 13,
        "##ing": 14,
        "in": 15,
        "blood": 16,
        "is": 17,
        "fast": 18,
        "!": 19,
        "word": 20,
    }
    tokenizer = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tokenizer.add_special_tokens(
        [
            AddedToken("[UNK]", special=True),
            AddedToken("[CLS]", special=True),
            AddedToken("[SEP]", special=True),
        ]
    )
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    cls_id = tokenizer.token_to_id("[CLS]")
    sep_id = tokenizer.token_to_id("[SEP]")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
    )
    return tokenizer


def build_unigram_tokenizer() -> Tokenizer:
    vocab = [
        ("<unk>", -100.0),
        ("▁", -5.0),
        ("h", -4.0),
        ("e", -4.0),
        ("l", -4.0),
        ("o", -4.0),
        ("w", -4.0),
        ("r", -4.0),
        ("d", -4.0),
        ("he", -2.0),
        ("ll", -2.0),
        ("▁hello", -0.5),
        ("▁world", -0.5),
    ]
    tokenizer = Tokenizer(models.Unigram(vocab=vocab, unk_id=0))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tokenizer.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    return tokenizer


def run_suite():
    library = load_marrow_library()
    library.blood_thread_enter()
    cases = []
    passed = 0
    try:
        suites = [
            (
                "bpe_bytelevel",
                build_bpe_tokenizer(),
                [
                    ("hello world", True),
                    ("the quick brown fox", False),
                    ("numbers 12345 and punctuation, hello!", True),
                    ("deep <eos> learning", False),
                ],
            ),
            (
                "wordpiece_bert",
                build_wordpiece_tokenizer(),
                [
                    ("Hello world, unbreakable tensors.", True),
                    ("Deep learning in Blood is fast!", False),
                    ("unknownxyz word", True),
                ],
            ),
            (
                "unigram_metaspace",
                build_unigram_tokenizer(),
                [
                    ("hello world", False),
                    ("world hello", False),
                ],
            ),
        ]

        for suite_name, hf_tokenizer, inputs in suites:
            spec_bytes = hf_tokenizer.to_str().encode("utf-8")
            for sample_text, add_special in inputs:
                expected_encoding = hf_tokenizer.encode(sample_text, add_special_tokens=add_special)
                expected_ids = list(expected_encoding.ids)
                actual_ids = call_marrow_encode(library, spec_bytes, sample_text, add_special)

                expected_text = hf_tokenizer.decode(expected_ids, skip_special_tokens=True)
                actual_text = call_marrow_decode(library, spec_bytes, actual_ids, True)

                encode_match = actual_ids == expected_ids
                decode_match = actual_text == expected_text
                ok = encode_match and decode_match
                if ok:
                    passed += 1
                cases.append(
                    {
                        "suite": suite_name,
                        "text": sample_text,
                        "add_special": add_special,
                        "expected_ids": expected_ids,
                        "actual_ids": actual_ids,
                        "expected_decoded": expected_text,
                        "actual_decoded": actual_text,
                        "pass": ok,
                    }
                )
                status_label = "PASS" if ok else "FAIL"
                print(f"[{status_label}] {suite_name}: {sample_text!r} add_special={add_special}")
                if not ok:
                    print(f"  expected_ids={expected_ids} actual_ids={actual_ids}")
                    print(f"  expected_dec={expected_text!r} actual_dec={actual_text!r}")
    finally:
        library.blood_thread_leave()

    total = len(cases)
    receipt = {
        "dll_path": "build/marrow_py.dll",
        "tokenizers_version": tokenizers_version,
        "total": total,
        "passed": passed,
        "all_pass": passed == total,
        "cases": cases,
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Tokenizer parity: {passed}/{total} PASS")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    run_suite()
