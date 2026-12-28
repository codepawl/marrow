"""Compare compiled edge predictions with fresh native Marrow logits."""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
EDGE = ROOT / "examples" / "edge"
THUMB = "thumbv7em-none-eabihf"
ANDROID = "aarch64-linux-android24"
IOS = "arm64-apple-ios14.0"
F32 = ct.c_float
PTR = ct.POINTER(F32)
U32 = ct.c_uint


def read_logits(path, rows, width):
    blob = path.read_bytes()
    size, = struct.unpack_from("<Q", blob)
    meta = json.loads(blob[8:8 + size])["logits"]
    assert meta["dtype"] == "F32" and meta["shape"] == [rows, width]
    start, end = meta["data_offsets"]
    assert end - start == rows * width * 4
    offset = 8 + size + start
    return list(struct.iter_unpack(f"<{width}f", blob[offset:offset + end - start]))


def samples(data):
    rows = (data / "test.bin").read_bytes()
    assert len(rows) == 357 * 65
    return [(tuple(v / 16 for v in rows[i:i + 64]), rows[i + 64]) for i in range(0, len(rows), 65)]


def verify(label, predict, inputs, expected):
    worst = 0
    hits = 0
    for (values, target), ref in zip(inputs, expected, strict=True):
        logits = predict(values)
        for x, y in zip(logits, ref, strict=True):
            assert math.isfinite(x) and math.isfinite(y)
            assert abs(x - y) <= 2e-5 + 1e-5 * abs(y), (label, x, y)
            worst = max(worst, abs(x - y))
        best = max(range(len(logits)), key=logits.__getitem__)
        assert best == max(range(len(ref)), key=ref.__getitem__)
        if target is not None:
            hits += int(best == target)
    score = f" correct={hits}" if inputs[0][1] is not None else ""
    print(f"{label} rows={len(inputs)}{score} max_abs={worst:.8g}")


def native(lib):
    ni = lib.marrow_input_count()
    no = lib.marrow_output_count()
    na = lib.marrow_scratch_count()
    print(f"F32 counts input={ni} output={no} scratch={na}")
    run = lib.marrow_predict
    run.argtypes = [PTR, U32, PTR, U32, PTR, U32]
    # Keep a guard on either side of each buffer, including the scratch arena.
    buffers = [(F32 * (n + 2))() for n in (ni, no, na)]
    for buf in buffers:
        buf[0], buf[-1] = 12345, -6789
    x, y, a = [(F32 * (len(buf) - 2)).from_buffer(buf, ct.sizeof(F32)) for buf in buffers]
    y[0], a[0] = 99, 98
    args = [x, ni, y, no, a, na]
    for i in range(6):
        invalid = args.copy()
        invalid[i] = args[i] - 1 if i % 2 else None
        assert run(*invalid) == -1 and y[0] == 99 and a[0] == 98
    assert run(x, ni + 1, y, no, a, na) == -1 and y[0] == 99 and a[0] == 98

    def predict(values):
        assert len(values) == ni
        x[:] = values
        assert run(*args) == 0
        assert tuple(x) == tuple(values)
        assert all(buf[0] == 12345 and buf[-1] == -6789 for buf in buffers)
        return tuple(y)

    return predict, (ni, no, na)


def emulator(folder, target, sizes):
    import unicorn as uc
    from unicorn import arm_const as arm
    from unicorn import arm64_const as arm64

    elf = folder / f"{target}.elf"
    binary = folder / f"{target}.bin"
    subprocess.run([shutil.which("ld.lld"), "-N", "--image-base=0", "-Ttext=0x10000", "--entry=marrow_predict",
                    str(folder / f"{target}.o"), "-o", str(elf)], check=True)
    subprocess.run(["llvm-objcopy", "-O", "binary", str(elf), str(binary)], check=True)
    symbols = subprocess.check_output(["llvm-nm", str(elf)], text=True)
    address, = [int(line.split()[0], 16) for line in symbols.splitlines() if line.endswith(" T marrow_predict")]
    ni, no, na = sizes
    assert max(sizes) <= 4096
    block = binary.read_bytes()
    assert len(block) < 65536
    code, stop, x, y, a, sp = 0x10000, 0x20000, 0x30000, 0x34000, 0x38000, 0x4ff00
    thumb = target == THUMB
    if thumb:
        machine = uc.Uc(uc.UC_ARCH_ARM, uc.UC_MODE_THUMB | uc.UC_MODE_MCLASS)
        machine.ctl_set_cpu_model(arm.UC_CPU_ARM_CORTEX_M4)
        machine.reg_write(arm.UC_ARM_REG_C1_C0_2, 0xf00000)
        machine.reg_write(arm.UC_ARM_REG_FPEXC, 1 << 30)
        args = [arm.UC_ARM_REG_R0 + i for i in range(4)]
        lr, stack, pc = arm.UC_ARM_REG_LR, arm.UC_ARM_REG_SP, arm.UC_ARM_REG_PC
    else:
        machine = uc.Uc(uc.UC_ARCH_ARM64, uc.UC_MODE_ARM)
        machine.reg_write(arm64.UC_ARM64_REG_CPACR_EL1, 3 << 20)
        args = [arm64.UC_ARM64_REG_X0 + i for i in range(6)]
        lr, stack, pc = arm64.UC_ARM64_REG_LR, arm64.UC_ARM64_REG_SP, arm64.UC_ARM64_REG_PC
    machine.mem_map(code, 0x10000, uc.UC_PROT_READ | uc.UC_PROT_EXEC)
    machine.mem_map(x, 0x20000, uc.UC_PROT_READ | uc.UC_PROT_WRITE)
    machine.mem_write(code, block)
    print(f"{target} linked bytes={len(block)}")

    def predict(values):
        machine.mem_write(x, struct.pack(f"<{ni}f", *values))
        machine.reg_write(stack, sp)
        machine.reg_write(lr, stop | int(thumb))
        for reg, value in zip(args, (x, ni, y, no, a, na)):
            machine.reg_write(reg, value)
        if thumb:
            machine.mem_write(sp, struct.pack("<II", a, na))
        machine.emu_start(address | int(thumb), stop, count=2_000_000)
        assert machine.reg_read(pc) == stop and machine.reg_read(args[0]) == 0
        return struct.unpack(f"<{no}f", machine.mem_read(y, no * 4))

    return predict


def check_jni(out, src, flags, shared, inputs, logits):
    android = EDGE / "android"
    jdk = Path(os.environ["JAVA_HOME"])
    exe, libname, platform = {
        "win32": (".exe", "marrow_edge.dll", "win32"),
        "linux": ("", "libmarrow_edge.so", "linux"),
        "darwin": ("", "libmarrow_edge.dylib", "darwin"),
    }[sys.platform]
    javac = jdk / "bin" / f"javac{exe}"
    java = jdk / "bin" / f"java{exe}"
    check = ROOT / "tests" / "edge" / "MarrowEdgeCheck.java"
    subprocess.run([javac, "--release", "17", "-d", out, android / "MarrowEdge.java", check], check=True)
    includes = ["-I", str(jdk / "include"), "-I", str(jdk / "include" / platform)]
    subprocess.run(["clang", "-std=c99", *flags, *shared, *includes, src, android / "marrow_jni.c",
                    "-o", out / libname], check=True)
    payload = struct.pack(">i", len(inputs))
    payload += b"".join(struct.pack(f">{len(row)}f", *row) for row, _ in inputs)
    raw = subprocess.check_output([java, "--enable-native-access=ALL-UNNAMED", "-Xcheck:jni", f"-Djava.library.path={out}",
                                   "-cp", out, "MarrowEdgeCheck"], input=payload)
    width = len(logits[0])
    assert len(raw) == len(inputs) * width * 4
    rows = struct.iter_unpack(f">{width}f", raw)
    verify("JNI", lambda _: next(rows), inputs, logits)


def build_and_verify(work, data, name, inputs, logits, args):
    out = work / name
    out.mkdir()
    print(f"Checking {name}")
    flags = ["-Os", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-I", str(data)]
    src = str(EDGE / "predict.c")
    dll = out / ("model.dll" if os.name == "nt" else "model.so")
    shared = ["-shared"] if os.name == "nt" else ["-shared", "-fPIC"]
    subprocess.run(["clang", "-std=c99", *flags, *shared, src, "-o", str(dll)], check=True)
    subprocess.run(["clang", "-x", "c++", "-std=c++17", *flags, "-fsyntax-only", src], check=True)
    lib = ct.CDLL(str(dll))
    try:
        predict, sizes = native(lib)
        verify("host", predict, inputs, logits)
    finally:
        if os.name == "nt":
            from _ctypes import FreeLibrary
            FreeLibrary(lib._handle)
    if args.jni:
        check_jni(out, src, flags, shared, inputs, logits)
    if not args.arm:
        return
    for target in (IOS, ANDROID, THUMB):
        obj = out / f"{target}.o"
        extra = ["-mcpu=cortex-m4", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"] if target == THUMB else []
        subprocess.run(["clang", f"--target={target}", *extra, "-std=c99", "-ffreestanding",
                        *flags, "-c", src, "-o", str(obj)], check=True)
        undefined = subprocess.check_output(["llvm-nm", "-u", str(obj)], text=True)
        assert not undefined.strip(), (target, undefined)
        print(f"{target} object has no undefined symbols")
        if target != IOS:
            verify(target, emulator(out, target, sizes), inputs, logits)


def gate(work, args):
    project = work / "digits"
    data = project / "data"
    blood = os.environ.get("BLOOD_BIN", "blood")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "new_project.py"), str(project),
                    "--example", "digits", "--blood", blood], check=True)
    if args.records:
        data.mkdir()
        for filename in ("train.bin", "test.bin"):
            shutil.copyfile(args.records / filename, data / filename)
    else:
        subprocess.run(["uv", "run", "--no-project", "--script", "prepare.py"], cwd=project, check=True)
    exe = work / ("digits.exe" if os.name == "nt" else "digits-run")
    build = [blood, "build", "--release", "--frozen", "marrow_digits.main", "-o", str(exe)]
    subprocess.run(build, cwd=project, check=True)
    subprocess.run([exe], cwd=project, check=True)
    subprocess.run([exe, "export-c"], cwd=project, check=True)
    if args.webgpu_dir:
        subprocess.run([exe, "export-webgpu"], cwd=project, check=True)
    expected = read_logits(data / "after.safetensors", 357, 10)
    build_and_verify(work, data, "classifier", samples(data), expected, args)

    # Only the temporary fixture changes. All Marrow sources stay untouched.
    shutil.copyfile(Path(__file__).with_name("edge_residual.blood"), project / "app" / "main.blood")
    subprocess.run(build, cwd=project, check=True)
    subprocess.run([exe], cwd=project, check=True)
    shutil.copyfile(data / "residual.h", data / "marrow_edge.h")
    expected = read_logits(data / "residual.safetensors", 7, 4)
    vals = [((i * 7) % 31) / 16 - 1 for i in range(210)]
    rows = [(vals[i:i + 30], None) for i in range(0, 210, 30)]
    build_and_verify(work, data, "residual", rows, expected, args)
    shutil.copyfile(data / "cancellation.h", data / "marrow_edge.h")
    expected = read_logits(data / "cancellation.safetensors", 1, 2)
    assert expected == [(1.0, 1.5)]
    build_and_verify(work, data, "cancellation", [([1.0, 1.0], None)], expected, args)
    if args.webgpu_dir:
        args.webgpu_dir.mkdir(parents=True)
        for prefix in ("", "residual.", "cancellation."):
            for name in ("model.json", "weights.bin", "model.wgsl"):
                shutil.copyfile(data / (prefix + name), args.webgpu_dir / (prefix + name))
        for name in ("after.safetensors", "test.bin", "residual.safetensors", "cancellation.safetensors"):
            shutil.copyfile(data / name, args.webgpu_dir / name)


def main():
    if not __debug__:
        sys.exit("Run this check without Python optimization so all assertions execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Re-use prepared train.bin and test.bin")
    parser.add_argument("--arm", action="store_true", help="Cross-compile and emulate ARM code with Unicorn")
    parser.add_argument("--jni", action="store_true", help="Check the Android JNI adapter on the host JDK")
    parser.add_argument("--webgpu-dir", type=Path, help="Save browser parity fixtures to a new directory")
    args = parser.parse_args()
    if args.webgpu_dir and args.webgpu_dir.exists():
        parser.error("--webgpu-dir requires a new directory")
    with tempfile.TemporaryDirectory(prefix="marrow-edge-") as temp:
        gate(Path(temp), args)
    print("Edge deployment passed")


if __name__ == "__main__":
    main()
