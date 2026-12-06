import time

from transformers import pipeline


def build_delivery_prompts(records):
    if records < 1:
        raise ValueError("records must be at least 1.")
    statuses = ["picked up", "being prepared", "out for delivery", "delivered"]
    return [
        f"Food delivery status: {statuses[i % len(statuses)]}. Customer update:"
        for i in range(records)
    ]


def generate_updates(records=40000, batch_size=16, max_new_tokens=12,
                     model_name="sshleifer/tiny-gpt2"):
    """Run local Hugging Face text-generation pipeline over the requested prompts.

    The first run downloads model files from Hugging Face. Later runs use the
    local cache. For production, pin a reviewed model revision and use a
    task-appropriate, quality-evaluated model.
    """
    if records < 1 or batch_size < 1 or max_new_tokens < 1:
        raise ValueError("records, batch_size and max_new_tokens must be positive.")
    if not model_name or model_name.strip() != model_name:
        raise ValueError("model_name must be a non-empty trimmed string.")

    prompts = build_delivery_prompts(records)
    generator = pipeline(
        task="text-generation",
        model=model_name,
        device=-1,  # portable CPU default; change only after checking hardware
    )
    # GPT-2 tokenizers commonly have no padding token; reuse EOS for batching.
    if generator.tokenizer.pad_token_id is None:
        generator.tokenizer.pad_token = generator.tokenizer.eos_token

    start = time.perf_counter()
    generated_count = 0
    first_output = None
    for offset in range(0, len(prompts), batch_size):
        batch = prompts[offset:offset + batch_size]
        outputs = generator(
            batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            truncation=True,
            pad_token_id=generator.tokenizer.eos_token_id,
        )
        generated_count += len(outputs)
        if first_output is None and outputs:
            first_output = outputs[0][0]["generated_text"]

    elapsed = time.perf_counter() - start
    return {
        "task": "delivery_update_sequence_generation",
        "model": model_name,
        "records": records,
        "generated_records": generated_count,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "generation_seconds": elapsed,
        "records_per_second": generated_count / elapsed if elapsed else 0.0,
        "sample_output": first_output,
        "note": "Generation timing excludes model loading and download.",
    }
