import torch
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass

@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    dimensions: int | None
    batch_size: int
    trust_remote_code: bool = False
    large_model: bool = False

MODEL_CONFIGS = {
    "all-mini": ModelConfig("sentence-transformers/all-MiniLM-L12-v2", 384, 64),
    "gte-modernbert": ModelConfig("Alibaba-NLP/gte-modernbert-base", 768, 16),
    "bge-large": ModelConfig("BAAI/bge-large-en-v1.5", 1024, 32),
    "snowflake": ModelConfig("Snowflake/snowflake-arctic-embed-m-v2.0", 768, 16, trust_remote_code=True),
    "qwen3-8b": ModelConfig("Qwen/Qwen3-Embedding-8B", 4096, 4, large_model=True),
    "giga": ModelConfig("ai-sage/Giga-Embeddings-instruct-10B-A1.8B-0826", 1536, 2, trust_remote_code=True, large_model=True)
}

MODELS = list(MODEL_CONFIGS.keys())

def get_model(name):
    if name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {name}")

    config = MODEL_CONFIGS[name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    if config.large_model:
        if device == "cpu":
            raise RuntimeError(f"{name} requires a CUDA device in the current configuration")

        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)

    model = SentenceTransformer(config.model_id, device=device, cache_folder="models", trust_remote_code=config.trust_remote_code, model_kwargs={"torch_dtype": dtype})
    model.eval()

    # Do not introduce task-specific instructions
    model.default_prompt_name = None

    tokenizer = model.tokenizer
    dimensions = model.get_sentence_embedding_dimension()

    if (config.dimensions is not None and dimensions != config.dimensions):
        raise ValueError(f"Unexpected embedding dimension for {name}: {dimensions}")

    # TO-DO The context window for all models is provisionally limited to the smallest (all-mini)
    model.max_seq_length = 256

    print(f"\nModel: {config.model_id}")
    print(f"Device: {device}")
    print(f"Precision: {dtype}")
    print(f"Embedding dimensions: {dimensions}")
    print(f"Context length: {model.max_seq_length}")

    return model, tokenizer, dimensions