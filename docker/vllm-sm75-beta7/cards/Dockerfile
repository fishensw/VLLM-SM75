ARG BASE_IMAGE=vllm-sm75:v0.1.7-ultra-beta7
FROM ${BASE_IMAGE}
COPY serve.sh /usr/local/bin/sm75-serve
RUN chmod 0755 /usr/local/bin/sm75-serve && bash -n /usr/local/bin/sm75-serve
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
