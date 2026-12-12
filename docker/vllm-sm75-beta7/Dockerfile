ARG BASE_IMAGE=vllm-sm75:v0.1.7-ultra-beta6-stable-20261212
FROM ${BASE_IMAGE}
ARG FROM_PREFILL=0
LABEL org.opencontainers.image.version="v0.1.7-ultra-beta7" io.vllm-sm75.qsa-nvfp4="sm75-fp16-dcp2"
LABEL io.vllm-sm75.qwen4-fp8="concurrent-dcp2"
ENV SM75_EDITION=ultra SM75_VERSION=v0.1.7-ultra-beta7
COPY 0007-nvfp4.patch 0008-prefill.patch 0009-fp8-concurrency.patch 0010-four-way.patch 0011-ipc-warmup.patch baseline.sha256 prefill.sha256 qsa_nvfp4_sm75.py qsa_prefill_sm75.py sm75_kv_report.py /tmp/sm75-beta7/
RUN set -eu; site=$(python3 -c 'import importlib.metadata as m;print(m.distribution("vllm").locate_file(""))'); \
    test -f /opt/vllm-sm75/runtime-entrypoint.py; command -v vllm; \
    cd "$site"; \
    if [ "$FROM_PREFILL" = 0 ]; then \
      sha256sum -c /tmp/sm75-beta7/baseline.sha256; \
      for diff in 0007-nvfp4.patch 0008-prefill.patch; do \
        patch -p1 --batch --forward --fuzz=0 < "/tmp/sm75-beta7/$diff"; \
      done; \
    else test "$FROM_PREFILL" = 1; fi; \
    sha256sum -c /tmp/sm75-beta7/prefill.sha256; \
    patch -p1 --batch --forward --fuzz=0 < /tmp/sm75-beta7/0009-fp8-concurrency.patch; \
    patch -p1 --batch --forward --fuzz=0 < /tmp/sm75-beta7/0010-four-way.patch; \
    patch -p1 --batch --forward --fuzz=0 < /tmp/sm75-beta7/0011-ipc-warmup.patch; \
    install -m 0644 /tmp/sm75-beta7/qsa_nvfp4_sm75.py /tmp/sm75-beta7/qsa_prefill_sm75.py vllm/models/qwen4_exp/nvidia/ops/; \
    install -m 0644 /tmp/sm75-beta7/sm75_kv_report.py vllm/v1/; \
    python3 -m py_compile $(awk '{print $2}' /tmp/sm75-beta7/baseline.sha256) \
      $(awk '$1=="+++" && $2 ~ /^b\/vllm\/.*\.py$/ {print substr($2,3)}' /tmp/sm75-beta7/0008-prefill.patch) \
      vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py \
      vllm/v1/core/sched/scheduler.py vllm/v1/sm75_kv_report.py vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_sm75.py \
      vllm/models/qwen4_exp/nvidia/ops/qsa_prefill_sm75.py
COPY profiles/ /opt/vllm-sm75/profiles/
COPY patch_console.py /tmp/sm75-beta7/
COPY serve.sh /usr/local/bin/sm75-serve
RUN set -eu; chmod 0755 /usr/local/bin/sm75-serve; bash -n /usr/local/bin/sm75-serve; \
    cp /opt/vllm-sm75/profiles/*.json /opt/sm75-workbench/profiles/; \
    for base in /opt/vllm-sm75 /opt/sm75-workbench; do \
      test "$(find "$base/profiles" -name '*.json' | wc -l)" = 14; \
    done; \
    if [ "$FROM_PREFILL" = 0 ]; then python3 /tmp/sm75-beta7/patch_console.py; fi; \
    cd /opt/sm75-workbench/console; \
    for js in server.mjs config.mjs engine-ready.mjs; do node --check "$js"; done; \
    node verify-client-bundles.mjs
COPY cards/ /tmp/sm75-cards/
COPY serve_four.py /usr/local/bin/sm75-serve-four
RUN set -eu; cd /tmp/sm75-cards; \
    python3 -B install.py; python3 -B patch_flashinfer.py; python3 -B patch_sidebar.py; \
    chmod 0755 /usr/local/bin/sm75-serve-four; \
    node test-rules.mjs /opt/vllm-sm75/legacy-profiles; \
    node test-store.mjs /opt/sm75-workbench/console; \
    node test_ui.mjs /opt/sm75-workbench/console /opt/vllm-sm75/legacy-profiles; \
    cd /opt/sm75-workbench/console; node verify-client-bundles.mjs; \
    for base in /opt/vllm-sm75 /opt/sm75-workbench; do \
      test "$(find "$base/profiles" -name '*.json' | wc -l)" = 4; \
      test "$(find "$base/legacy-profiles" -name '*.json' | wc -l)" = 14; \
    done
LABEL io.vllm-sm75.cards="four-v1"
ENTRYPOINT ["python3"]
CMD ["/opt/vllm-sm75/runtime-entrypoint.py"]
