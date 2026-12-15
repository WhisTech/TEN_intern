import time


def generate_finance_narrative(values, config):
    """Generate optional narrative text from validated aggregate finance metrics."""
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError("Install dependencies from requirements.txt for text generation.") from exc

    settings = config["transformers"]
    model_name = settings.get("model_name", "distilgpt2")
    cache_dir = settings.get("cache_dir", "./model_cache")
    max_tokens = int(settings.get("max_new_tokens", 100))
    temperature = float(settings.get("temperature", 0.8))
    top_p = float(settings.get("top_p", 0.9))
    if not 1 <= max_tokens <= 300:
        raise ValueError("max_new_tokens must be between 1 and 300.")
    if not 0.1 <= temperature <= 2.0:
        raise ValueError("temperature must be between 0.1 and 2.0.")
    if not 0.1 <= top_p <= 1.0:
        raise ValueError("top_p must be between 0.1 and 1.0.")

    prompt = (
        "Write a brief cautious budget summary using only these figures. Do not invent facts "
        "or give investment advice. "
        f"Income: {values['income']:.2f}. Expenses: {values['expenses']:.2f}. "
        f"Remaining: {values['remaining']:.2f}. Savings goal: {values['savings_goal']:.2f}. "
        f"Savings rate: {values['savings_rate_percent']:.2f} percent. Budget summary:"
    )
    start = time.perf_counter()
    try:
        generator = pipeline(
            "text-generation", model=model_name, tokenizer=model_name,
            model_kwargs={"cache_dir": cache_dir}, device=-1
        )
        output = generator(
            prompt, max_new_tokens=max_tokens, do_sample=True,
            temperature=temperature, top_p=top_p,
            pad_token_id=generator.tokenizer.eos_token_id, num_return_sequences=1
        )
    except Exception as exc:
        raise RuntimeError(
            f"Text generation failed for {model_name}. Check model download/cache and RAM: {exc}"
        ) from exc
    print(f"Generation latency including model initialization: {time.perf_counter() - start:.3f}s")
    generated = output[0]["generated_text"]
    continuation = generated[len(prompt):].strip() if generated.startswith(prompt) else generated.strip()
    return continuation or "No additional text was generated; review the aggregate figures directly."
