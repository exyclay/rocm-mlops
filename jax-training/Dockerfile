FROM rocm/dev-ubuntu-22.04:5.7
RUN pip install jax[rocm] flax optuna
COPY . /app
WORKDIR /app
CMD ["python", "train.py"]
