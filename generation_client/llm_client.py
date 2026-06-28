import sys
import torch
import requests
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextStreamer

# 1. Core Service Configurations
RETRIEVAL_API_URL = "http://localhost:8002/api/v1/retrieve"
LLM_MODEL_NAME = "HuggingFaceTB/SmolLM-3B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Hydrate LLM in VRAM (8-bit quantized to guarantee VRAM budget)
print(f"Loading {LLM_MODEL_NAME} in 8-bit precision on {device}...")
quantization_config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)

llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
llm_model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_NAME,
    quantization_config=quantization_config,
    device_map="auto"
)

def run_inference_cycle(user_query):
    # Step A: Request matching chunks over HTTP API
    print("\n[Client] Querying FastAPI Retrieval Engine microservice...")
    try:
        response = requests.post(RETRIEVAL_API_URL, json={"query": user_query, "top_n": 3})
        response.raise_for_status()
        retrieved_data = response.json()
    except Exception as e:
        print(f"CRITICAL: Failed connecting to Retrieval API. Stack Trace: {e}")
        return

    # Extract text from the response payloads
    contexts = [item["text"] for item in retrieved_data]
    merged_context = "\n\n".join([f"--- Context Block ---\n{c}" for c in contexts])

    # Step B: Construct System Instruction Template
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise academic research assistant. Synthesize a direct answer to the user's question "
                "using ONLY the facts explicitly stated within the context blocks below.\n"
                "If the context does not contain the answer, reply exactly with: "
                "\"I cannot find the answer in the provided documents.\"\n\n"
                f"Context:\n{merged_context}"
            )
        },
        {"role": "user", "content": user_query}
    ]

    prompt_tokenized = llm_tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(device)

    print("[Client] Response Generation Stream:")
    print("Assistant: ", end="")

    # Step C: Stream Tokens to Stdout in Real-Time
    streamer = TextStreamer(llm_tokenizer, skip_prompt=True, skip_special_tokens=True)
    with torch.no_grad():
        llm_model.generate(
            input_ids=prompt_tokenized,
            max_new_tokens=512,
            temperature=0.1,
            top_p=0.9,
            do_sample=True,
            streamer=streamer,
            pad_token_id=llm_tokenizer.eos_token_id
        )
    print("\n" + "="*60)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("DECOUPLED GENERATION CLIENT ONLINE")
    print("Type 'exit' to terminate session context loop.")
    print("="*60)
    
    while True:
        try:
            query_input = input("\nEnter Question: ").strip()
            if not query_input or query_input.lower() == 'exit':
                break
            run_inference_cycle(query_input)
        except KeyboardInterrupt:
            break