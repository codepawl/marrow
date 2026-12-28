#!/usr/bin/env bash
# Run the shipping binaries offline, without libraries from the build host.
set -euo pipefail

runner="$(realpath "${1:?Pass the built Linux runner}")"
hub="$(realpath "${2:?Pass the built Linux Hub}")"
baseline=2.39
for exe in "$runner" "$hub"; do
    required="$(readelf --version-info "$exe" | grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' | cut -d_ -f2 | sort -V | tail -1)"
    echo "$(basename "$exe") requires glibc $required. Ubuntu 24.04 provides $baseline."
    if [[ "$(printf '%s\n' "$baseline" "$required" | sort -V | tail -1)" != "$baseline" ]]; then
        echo "Incompatible Linux binary. Build on Ubuntu 24.04 or an older supported system." >&2
        exit 1
    fi
done

docker run --rm --network none --workdir /tmp \
    --mount "type=bind,source=$runner,target=/marrow_run,readonly" \
    --mount "type=bind,source=$hub,target=/marrow_hub,readonly" \
    ubuntu:24.04 bash -euo pipefail -c '
        getconf GNU_LIBC_VERSION
        /marrow_run --version
        /marrow_hub --version
        /marrow_run train --device cpu --demo --steps 1 --save-ckpt first --json | tee result.json
        grep -q "\"status\":\"ok\"" result.json
        grep -q "\"step\":1," result.json
        /marrow_hub inspect first/model-1-of-1.safetensors > inspect.json
        grep -q "\"status\":\"ok\"" inspect.json
        grep -Eq "\"tensor_count\":[1-9][0-9]*," inspect.json
        /marrow_run train --device cpu --demo --steps 1 --resume first --json | tee resumed.json
        grep -q "\"status\":\"ok\"" resumed.json
        grep -q "\"step\":2," resumed.json
    '
