FROM rocm/dev-ubuntu-22.04:5.7
RUN pip install torch --index-url https://download.pytorch.org/whl/rocm5.7
COPY . /app
WORKDIR /app
CMD ["torchrun", "--nproc_per_node=8", "pretrain_gpt.py"]
