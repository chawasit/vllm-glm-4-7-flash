# FROM vllm/vllm-openai:v0.15.1-x86_64-cu130 warning
# FROM vllm/vllm-openai:cu130-nightly-b96f7314b451c01d2c727a93636c023b07adf732 runtime crash
# FROM vllm/vllm-openai:v0.15.0-cu130
FROM vllm/vllm-openai:cu130-nightly-dcf6ee8592b4f33593feb579b7a420d155ada374
# FROM vllm/vllm-openai:cu130-nightly-a49ea5a58fc0f8170027abd79168d6f7ca3e4789 zeroing oom

ENV LD_LIBRARY_PATH=/usr/lib64:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib
ENV CUDA_VERSION=130
ENV UV_TORCH_BACKEND=cu130

RUN uv pip install --system -U https://github.com/huggingface/transformers/archive/refs/heads/main.zip
RUN uv pip install --system --force-reinstall numba


# HOT FIX https://github.com/vllm-project/vllm/issues/34561

RUN ATTN_FILE=$(python3 -c "import vllm; print(vllm.__file__.replace('__init__.py', ''))") && \
    ATTN_FILE="${ATTN_FILE}model_executor/layers/attention/mla_attention.py" && \
    sed -i 's/self\.kv_b_proj\.weight\.dtype/(self.kv_b_proj.weight.dtype if hasattr(self.kv_b_proj, "weight") else torch.bfloat16)/g' "$ATTN_FILE" && \
    python3 -c "import ast; ast.parse(open('$ATTN_FILE').read()); print('Syntax OK')"

EXPOSE 8000
ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server"]
