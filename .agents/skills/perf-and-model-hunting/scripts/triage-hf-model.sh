#!/usr/bin/env bash
# Triage a Hugging Face model against the local llama.cpp source tree:
# does upstream already know this architecture / can it map onto an existing one?
#
# Usage: triage-hf-model.sh <org/model-id> [llama.cpp checkout or bare mirror]
# Set LLAMA_SRC to override the default source tree.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <org/model-id> [llama.cpp checkout]" >&2
    exit 2
fi
repo_id=$1
root=$(git rev-parse --show-toplevel)
src=${2:-${LLAMA_SRC:-$root/arch/src/build/llama.cpp-git/src/llama.cpp-git}}
if [[ ! -d "$src" ]]; then
    src="$root/arch/src/llama.cpp-git"
fi
if [[ ! -d "$src" ]]; then
    echo "ERROR: no llama.cpp source found (set LLAMA_SRC or pass a checkout path)" >&2
    exit 1
fi

cfg=$(mktemp "${TMPDIR:-/tmp}/hf-config.XXXXXX.json")
trap 'rm -f "$cfg"' EXIT

for attempt in 1 2 3 4; do
    code=$(curl -s -o "$cfg" -w '%{http_code}' -L "https://huggingface.co/${repo_id}/resolve/main/config.json" || true)
    if [[ "$code" == "200" ]]; then
        break
    fi
    if [[ "$attempt" == "4" ]]; then
        echo "ERROR: could not fetch config.json for $repo_id (last HTTP $code)" >&2
        exit 1
    fi
    sleep $((attempt * 5))
done

src_grep() {
    local pattern=$1
    if [[ -d "$src/conversion" ]]; then
        grep -ril -- "$pattern" "$src/conversion" "$src/src" "$src/convert_hf_to_gguf.py" "$src/tools" "$src/gguf-py" 2>/dev/null | sed "s#^$src/##" | head -12
    else
        git -C "$src" grep -il -- "$pattern" HEAD -- conversion src convert_hf_to_gguf.py tools gguf-py 2>/dev/null \
            | sed 's/^HEAD://' | head -12
    fi
}

echo "== model: $repo_id =="
echo "== source: $src =="
if [[ -d "$src/.git" ]]; then
    echo "== revision: $(git -C "$src" log -1 --format='%h %s' HEAD 2>/dev/null || echo unknown) =="
fi

python3 - "$cfg" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
print("architectures      :", cfg.get("architectures"))
print("model_type         :", cfg.get("model_type"))
tc = cfg.get("text_config") or cfg
vc = cfg.get("vision_config") or {}
print("text model_type    :", (cfg.get("text_config") or {}).get("model_type"))
print("vision model_type  :", vc.get("model_type"))
layers = tc.get("layer_types") or []
uniq = sorted(set(layers))
if len(layers) > 20:
    print(f"layer_types        : {len(layers)} layers, unique={uniq}")
elif layers:
    print("layer_types        :", layers)
else:
    print("layer_types        : (none)")
keys = [k for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                    "num_key_value_heads", "num_experts", "num_experts_per_tok",
                    "moe_intermediate_size", "vocab_size", "max_position_embeddings")
        if k in tc]
print("shape              :", {k: tc[k] for k in keys})
extra = sorted(k for k in tc if any(t in k.lower() for t in
              ("ngram", "ple", "indexer", "hc_", "hyper", "mtp", "delta", "rope",
               "partial_rotary", "engram", "gate")))
print("special keys       :", extra)
PY

echo
echo "== upstream search =="
archs=$(python3 - "$cfg" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
names = list(cfg.get("architectures") or [])
for sub in ("text_config", "vision_config"):
    if (cfg.get(sub) or {}).get("model_type"):
        names.append(cfg[sub]["model_type"])
if cfg.get("model_type"):
    names.append(cfg["model_type"])
print("\n".join(dict.fromkeys(names)))
PY
)
found=0
while IFS= read -r name; do
    [[ -z "$name" ]] && continue
    hits=$(src_grep "$name" || true)
    if [[ -n "$hits" ]]; then
        found=1
        echo "name '$name' FOUND in:"
        echo "$hits" | sed 's/^/  /'
    else
        echo "name '$name' not found"
    fi
done <<< "$archs"

echo
echo "== layer type aliases =="
while IFS= read -r lt; do
    [[ -z "$lt" ]] && continue
    hits=$(src_grep "$lt" || true)
    if [[ -n "$hits" ]]; then
        echo "layer_type '$lt' FOUND in: $(echo "$hits" | tr '\n' ' ')"
    else
        echo "layer_type '$lt' not found"
    fi
done < <(python3 - "$cfg" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
tc = cfg.get("text_config") or cfg
for t in sorted(set(tc.get("layer_types") or [])):
    print(t)
PY
)

echo
echo "== known runtime architectures (sample grep) =="
if [[ -d "$src/src" ]]; then
    grep -o 'LLM_ARCH_[A-Z0-9_]*' "$src/src/llama-arch.h" 2>/dev/null | sort -u | tr '\n' ' ' | fold -sw 110 | head -8
else
    git -C "$src" show HEAD:src/llama-arch.h 2>/dev/null | grep -o 'LLM_ARCH_[A-Z0-9_]*' | sort -u | tr '\n' ' ' | fold -sw 110 | head -8
fi

echo
if [[ $found -eq 0 ]]; then
    echo "VERDICT HINT: no architecture/model_type string matches in upstream converter or runtime."
    echo "  Next: check PRs/issues on GitHub, look for a community GGUF plus converter patch,"
    echo "  and compare the config keys above against the closest existing family in conversion/."
else
    echo "VERDICT HINT: at least one name string is present upstream; inspect the hits above to see"
    echo "  whether full support or only a similar family exists, then check layer_types aliases."
fi
