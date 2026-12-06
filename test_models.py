#!/usr/bin/env python3
"""Test which models are available and working."""
import os
from dotenv import load_dotenv

load_dotenv()

# Test Groq models
print("=" * 60)
print("Testing Groq Models")
print("=" * 60)
from groq import Groq

groq_models = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant", 
    "llama-3.1-70b-versatile",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
for model in groq_models:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5
        )
        print(f"✅ {model} - WORKS!")
        break
    except Exception as e:
        error_msg = str(e)
        if "decommissioned" in error_msg.lower():
            print(f"❌ {model} - Decommissioned")
        elif "not found" in error_msg.lower() or "404" in error_msg:
            print(f"❌ {model} - Not found")
        else:
            print(f"❌ {model} - Error: {error_msg[:60]}")

# Test Claude models
print("\n" + "=" * 60)
print("Testing Claude Models")
print("=" * 60)
from anthropic import Anthropic

claude_models = [
    "claude-3-haiku-20240307",
    "claude-3-sonnet-20240229",
    "claude-3-opus-20240229",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
]

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
for model in claude_models:
    try:
        response = client.messages.create(
            model=model,
            max_tokens=5,
            messages=[{"role": "user", "content": "hi"}]
        )
        print(f"✅ {model} - WORKS!")
        break
    except Exception as e:
        error_msg = str(e)
        if "not found" in error_msg.lower() or "404" in error_msg:
            print(f"❌ {model} - Not found")
        elif "401" in error_msg or "unauthorized" in error_msg.lower():
            print(f"❌ {model} - Auth error")
        else:
            print(f"❌ {model} - Error: {error_msg[:60]}")

