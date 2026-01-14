import os
import json
import time
from typing import Dict, Any, List
from openai import OpenAI

# --- CONFIGURATION ---
if "OPENROUTER_API_KEY" not in os.environ:
    print("❌ Error: OPENROUTER_API_KEY environment variable not set.")
    exit(1)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

OUTPUT_FILE = "reasoning_compatibility_matrix.json"
EFFORT_LEVELS = ["low", "minimal", "none"]

def load_models(filename="models.json") -> List[str]:
    try:
        with open(filename, 'r') as f:
            return json.load(f).get("models", [])
    except FileNotFoundError:
        print(f"❌ Error: {filename} not found.")
        return []

def get_reasoning_tokens(response) -> int:
    """Extracts reasoning token count from various possible locations."""
    try:
        usage = response.usage
        # Standard OpenAI location
        if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
            return getattr(usage.completion_tokens_details, "reasoning_tokens", 0)
        # Top-level OpenRouter location
        if hasattr(usage, "reasoning_tokens"):
            return usage.reasoning_tokens
    except:
        pass
    return 0

def test_budget_style(model: str) -> Dict[str, Any]:
    """Tests the 'max_tokens' budget style."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Return the word 'Test'."}],
            max_tokens=500,  # Total limit
            extra_body={
                "reasoning": {
                    "max_tokens": 200  # Budget must be < max_tokens
                }
            }
        )
        tokens = get_reasoning_tokens(response)
        return {"supported": True, "tokens": tokens}
    except Exception as e:
        # FIX: Ensure 'tokens' key exists even on error
        return {"supported": False, "error": str(e), "tokens": 0}

def test_effort_style(model: str, level: str) -> Dict[str, Any]:
    """Tests the 'effort' style at a specific level."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Return the word 'Test'."}],
            extra_body={
                "reasoning": {
                    "effort": level
                }
            }
        )
        tokens = get_reasoning_tokens(response)
        
        # Special case: 'none' effort should result in 0 tokens, which is a SUCCESS
        if level == "none":
            return {"supported": True, "tokens": tokens}
        
        # For other levels, we ideally want >0 tokens, but acceptance without crash is also 'supported'
        return {"supported": True, "tokens": tokens}
    except Exception as e:
        # FIX: Ensure 'tokens' key exists even on error
        return {"supported": False, "error": str(e), "tokens": 0}

def main():
    models = load_models()
    results = {}

    print(f"🔍 Deep Probing {len(models)} models against ALL styles...\n")
    
    # Table Header
    print(f"{'Model ID':<40} | {'Budget':<8} | {'Low':<8} | {'Min':<8} | {'None':<8}")
    print("-" * 85)

    for model in models:
        model_results = {
            "budget_supported": False,
            "effort_supported": False,
            "supported_efforts": [],
            "preferred_style": "unknown"
        }

        # 1. Test Budget
        budget_res = test_budget_style(model)
        model_results["budget_supported"] = budget_res["supported"]
        
        # 2. Test Effort Levels
        efforts_map = {}
        for level in EFFORT_LEVELS:
            res = test_effort_style(model, level)
            if res["supported"]:
                model_results["supported_efforts"].append(level)
                model_results["effort_supported"] = True
            efforts_map[level] = res

        # 3. Determine Preference & Visualization
        # FIX: Use .get() or rely on the fixed return structure to avoid KeyError
        budget_visual = "✅" if budget_res["supported"] else "❌"
        if budget_res.get("tokens", 0) > 0: budget_visual = "🧠" 

        effort_visuals = []
        for level in EFFORT_LEVELS:
            res = efforts_map[level]
            if not res["supported"]:
                effort_visuals.append("❌")
            elif res.get("tokens", 0) > 0:
                effort_visuals.append("🧠")
            else:
                effort_visuals.append("⚪") # Supported but no thinking output

        print(f"{model[:40]:<40} | {budget_visual:<8} | {effort_visuals[0]:<8} | {effort_visuals[1]:<8} | {effort_visuals[2]:<8}")

        # Logic for final JSON "preferred" field
        if model_results["budget_supported"] and not model_results["effort_supported"]:
            model_results["preferred_style"] = "budget"
        elif model_results["effort_supported"] and not model_results["budget_supported"]:
            model_results["preferred_style"] = "effort"
        elif model_results["budget_supported"] and model_results["effort_supported"]:
            # If both are supported, prefer the one that actually produced tokens
            if budget_res.get("tokens", 0) > 0:
                model_results["preferred_style"] = "budget"
            else:
                model_results["preferred_style"] = "effort"
        else:
            model_results["preferred_style"] = "none"

        results[model] = model_results
        time.sleep(1) # Rate limit protection

    # Save detailed JSON
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✨ Compatibility Matrix saved to {OUTPUT_FILE}")
    print("Legend: 🧠 = Thinking Tokens Verified | ✅ = Accepted (No Tokens) | ⚪ = Effort Accepted | ❌ = Error")

if __name__ == "__main__":
    main()