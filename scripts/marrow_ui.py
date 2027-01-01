"""Render the source command in a terminal. File and JSON output stay plain."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import textwrap


def color_enabled(stream):
    if not stream.isatty() or "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb":
        return False
    if os.name != "nt":
        return True
    import atexit
    import ctypes
    import msvcrt
    console = ctypes.windll.kernel32
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
    mode = ctypes.c_ulong()
    if not console.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    if mode.value & 4:
        return True
    if not console.SetConsoleMode(handle, mode.value | 4):
        return False
    atexit.register(console.SetConsoleMode, handle, mode.value)
    return True


TTY = sys.stdout.isatty()
COLOR = color_enabled(sys.stdout)


def light_background():
    theme = os.environ.get("COLORFGBG", "")
    if ";" in theme:
        return theme.rsplit(";", 1)[1] in ("7", "15")
    if os.name == "nt" and TTY:
        import ctypes
        import msvcrt
        info = (ctypes.c_short * 11)()
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdout.fileno()))
        if ctypes.windll.kernel32.GetConsoleScreenBufferInfo(handle, ctypes.byref(info)):
            return (info[4] & 0x70) == 0x70
    return False


BRAND = "1;38;2;255;250;247;48;2;188;26;40"
ACCENT = "38;2;164;25;36" if light_background() else "38;2;255;125;114"


def style(value, code=ACCENT):
    return f"\033[{code}m{value}\033[0m" if COLOR else value


def width():
    return shutil.get_terminal_size((80, 24)).columns


def title(label):
    print(f"\n  {style(' marrow ', BRAND)}   {style(label, '1')}")


def section(label, items):
    print(f"\n  {style(label, '1')}")
    size = max(len(command) for command, _ in items)
    for command, hint in items:
        if size + len(hint) + 8 <= width():
            print(f"    {style(command.ljust(size))}   {hint}".rstrip())
        else:
            print(f"    {style(command)}")
            print(textwrap.fill(hint, width=width() - 1, initial_indent="      ", subsequent_indent="      "))


def help_screen(project, trained):
    title("Train and run models")
    if project:
        print(f"  {style('Project   ' + Path.cwd().name, '2')}")
    if trained:
        section("Continue this project", [
            ('marrow generate "A red bird"', "Complete a prompt"),
            ("marrow inspect", "See the latest checkpoint"),
            ("marrow resume --steps 5", "Train for five more steps"),
            ("marrow benchmark", "Measure generation speed"),
            ("marrow export", "Save weights for reuse"),
        ])
    elif project:
        section("Start training", [
            ("marrow train", "Use the settings in marrow.json"),
            ("marrow train --help", "Choose a device or change the step count"),
        ])
    else:
        section("First model", [
            ("marrow new birds", "Create a project with sample data"),
            ("cd birds", "Open the project"),
            ("marrow train", "Train and save a checkpoint"),
            ('marrow generate "A red bird"', "Complete a prompt"),
        ])
    section("Explore", [
        ("marrow dashboard", "Watch training and compare runs"),
        ("marrow templates", "See training recipes and Blood examples"),
        ("marrow doctor", "Check devices and memory"),
        ("marrow update", "Install the latest stable release"),
        ("marrow models", "List downloaded models"),
    ])
    print(f"\n  {style('More commands', '1')}")
    for line in ("new   train   resume   inspect   generate", "benchmark   export   register   registry",
                 "pull   hub   chat   fit   eval   perplexity", "quantize   pack   finetune   merge-lora   hybrid",
                 "serve   bench   mcp"):
        print(textwrap.fill(line, width=width() - 1, initial_indent="    ", subsequent_indent="    "))
    print(f"\n  {style('Run marrow COMMAND --help for options.', '2')}\n")


def created(target, arch):
    path = os.path.relpath(target) if target.parent == Path.cwd() else str(target)
    path = f'"{path}"' if " " in path else path
    name = "Hybrid 25M" if arch == "hybrid25" else arch
    print(f"\n  {style('✓', '1')}  Created {style(name, '1')} in {path}")
    if arch == "hybrid25":
        print("     Data      train.bin and tokenizer.json")
    else:
        print("     Data      train.jsonl  (3 sample sentences)")
    print("     Settings  marrow.json")
    section("Next", [(f"cd {path}", ""), ("marrow train", "")])
    print()


def saved(info):
    print(f"\n  {style('✓', '1')}  Saved step {info['step']} in {style('runs/' + info['run'], '1')}")
    section("Next", [('marrow generate "A red bird"', "Try the model"),
                     ("marrow resume --steps 5", "Keep training"),
                     ("marrow dashboard", "Compare training runs")])
    print()


def inspect_checkpoint(fields):
    title("Checkpoint")
    keys = [("arch", "Model"), ("step", "Saved step"), ("seq_len", "Context"),
            ("layers", "Layers"), ("width", "Width"), ("vocab", "Vocabulary"),
            ("data_mode", "Data")]
    for key, label in keys:
        if fields.get(key) is not None:
            value = fields[key]
            if value == "marrow_ssd":
                value = "Hybrid 25M" if fields.get("vocab") == 8192 else "Marrow SSD"
            print(f"    {label:13}{style(str(value))}")
    if fields.get("can_generate") is False:
        print("\n  Synthetic demo. Train on JSONL to generate text.")
    print()


def hybrid_training(command, device, steps, start, tokens, log, quiet):
    if TTY and not quiet:
        title("Training Hybrid 25M")
        print(f"  {style(device.upper() + '   FP32   25,174,528 trainable parameters', '2')}\n", flush=True)
    last = first = lr = None
    size = 0
    detail = b""
    with log.path.open("x", encoding="utf8") as metrics, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for raw in process.stdout:
            line = raw.decode("utf8", "replace").strip()
            detail = (detail + raw)[-2048:]
            if not TTY and not quiet:
                sys.stderr.buffer.write(raw)
                sys.stderr.flush()
            if line.startswith("params=") and " lr=" in line:
                lr = float(line.split(" lr=")[1].split()[0])
            match = re.match(r"step=(\d+) loss=([\d.eE+-]+) gradients=(\d+) elapsed_ms=(\d+)", line)
            if not match:
                if TTY and not quiet and line and not line.startswith(("params=", "live_allocations=0->0")):
                    print(line, file=sys.stderr)
                continue
            step, loss, grads, elapsed = match.groups()
            last = float(loss)
            first = last if first is None else first
            done = int(step) - start
            ms = int(elapsed)
            row = dict(step=int(step) - 1, loss=last, gradients=int(grads), elapsed_ms=ms)
            if lr is not None:
                row["lr"] = lr
            if ms > 0:
                row["tok_s"] = 1000 * tokens * done / ms
            metrics.write(json.dumps(row, allow_nan=False) + "\n")
            metrics.flush()
            log.tracking.log(row)
            if quiet or not TTY:
                continue
            meter = f"  {done / steps:4.0%}   {done}/{steps} steps   loss {last:.4f}"
            if ms and width() >= 72:
                rate = row["tok_s"]
                meter += f"   {rate:,.0f} tok/s"
                if done < steps:
                    meter += f"   ETA {tokens * (steps - done) / rate:.1f}s"
            print("\r" + style(meter.ljust(size)), end="", flush=True)
            size = len(meter)
        result = process.wait()
    if TTY and not quiet:
        print()
        if first is not None and steps > 1:
            print(f"  Loss     {first:.4f}  →  {last:.4f}")
    return subprocess.CompletedProcess(command, result, stdout=b"", stderr=detail), last


def comparison(results, device, runs):
    title(f"Generation speed  /  {device.upper()}")
    print(f"  One warmup, then {runs} measured runs per model\n")
    wide = width() >= 75
    if wide:
        print("    Model                Total    Prefill     Decode     Output   Tokens")
    for row in results:
        name = row["model"]
        if not name.startswith("@"):
            name = Path(name).name or name
        speed = row["decode_tok_s"]
        rate = f"{speed:,.1f}" if speed else "n/a"
        count = row["warmup"]["generated_tokens"]
        wall = row["median_ms"]
        ms = row["prefill_ms"]
        prefill = f"{ms:.3f}" if ms is not None else "n/a"
        size = row["median_bytes_s"]
        if wide and len(name) <= 16:
            print(f"    {style(name.ljust(16))} {wall:9.2f} {prefill:>10} {rate:>10} {size:10,.1f} {count:8}")
        else:
            print(f"    {style(name)}")
            print(f"    Total {wall:.2f} ms   Prefill {prefill} ms")
            print(f"    Decode {rate} tok/s")
            print(f"    {size:,.1f} bytes/s   {count} tokens")
    print()
    for note in ("Total time and bytes/s include startup and loading.",
                 "Prefill measures prompt processing. Times are medians in ms. Decode is in tokens/s."):
        print(textwrap.fill(note, width=width() - 1, initial_indent="  ", subsequent_indent="  "))
    print()
