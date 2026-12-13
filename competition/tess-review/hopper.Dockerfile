FROM public.ecr.aws/whitecircle/halo:hopper-1.3.0
RUN python3 -m pip install --no-cache-dir tilelang==0.1.16
ENV PYTHONPATH=/workspace WANDB_DISABLED=true
WORKDIR /workspace
