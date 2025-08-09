#!/usr/bin/env python3
"""
Test script for OpenAI gpt-oss-20b on Apple M4 Mac
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def test_gpt_oss_20b():
    print("Loading OpenAI gpt-oss-20b on Apple M4...")
    
    # Check MPS availability
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ Using Apple Metal Performance Shaders (MPS)")
    else:
        device = torch.device("cpu")
        print("⚠️  MPS not available, falling back to CPU")
    
    # OpenAI's 20B model - optimized for Apple Silicon
    model_name = "openai/gpt-oss-20b-fp16"
    
    try:
        print("Downloading model (this may take a while on first run)...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map={"": "mps"},
                low_cpu_mem_usage=True
            )
        
        # Move to MPS device
        model = model.to(device)
        
        # Set pad token if needed
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print(f"✅ gpt-oss-20b loaded successfully on {device}!")
        print(f"📊 Model parameters: ~20B")
        print(f"🔧 Using dtype: {model.dtype}")
        
        # Test prompts
        prompts = [
            "What is artificial intelligence?",
            "Explain Python programming briefly.",
            "Write a haiku about technology.",
            "What are the pros and cons of renewable energy?"
        ]
        
        print("\n" + "="*60)
        print("TESTING OPENAI GPT-OSS-20B")
        print("="*60)
        
        for i, prompt in enumerate(prompts, 1):
            print(f"\n🔸 Test {i}: {prompt}")
            print("-" * 50)
            
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_length=inputs['input_ids'].shape[1] + 80,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                    top_p=0.9,
                    repetition_penalty=1.1
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = response[len(prompt):].strip()
            print(f"Answer: {answer}")
        
        print(f"\n✅ All tests completed on Apple M4!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTroubleshooting for M4 Mac:")
        print("1. Install MPS-compatible PyTorch: pip install torch torchvision")
        print("2. Ensure you have enough RAM (model needs ~40GB)")
        print("3. Login to HuggingFace: huggingface-cli login")
        print("4. Free up disk space for model download (~40GB)")

if __name__ == "__main__":
    test_gpt_oss_20b()