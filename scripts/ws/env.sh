# Workstation environment of the teacher prefill (sourced by run_teacher_ws.sh). Paths follow the layout of
# mercurius-az-ul scripts/ws/env.sh on the shared RTX 5080 machine; adjust before the first run.
export HGRT_REPO=${HGRT_REPO:-/datos/mercurius/hgrt-teacher}
export TEACHER_PY=${TEACHER_PY:-/datos/mercurius/venv/azul/bin/python}
export TEACHER_LOGS=${TEACHER_LOGS:-/datos/mercurius/logs}
export TMPDIR=/datos/mercurius/tmp HF_HOME=/datos/mercurius/hf TRITON_CACHE_DIR=/datos/mercurius/triton
export XDG_CACHE_HOME=/datos/mercurius/cache HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# the teacher: GGUF + the HF config.json (text_config) of Qwen/Qwen3.6-35B-A3B
export TEACHER_GGUF=${TEACHER_GGUF:-/datos/mercurius/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}
export TEACHER_CONFIG=${TEACHER_CONFIG:-/datos/mercurius/models/Qwen3.6-35B-A3B-meta/config.json}
