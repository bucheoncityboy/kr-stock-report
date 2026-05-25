#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for pi.dev with fine-tuned Qwen2.5-1.5B model

This script tests the connection to the local Ollama server and verifies
the fine-tuned Qwen2.5-1.5B model is ready to use.
"""

import json
import requests
import sys
from pathlib import Path

def test_ollama_connection():
    """Test Ollama API connection"""
    print("Testing Ollama server connection...")
    url = "http://127.0.0.1:11434/api/generate"

    payload = {
        "model": "qwen2.5-1.5b-instruct:finetuned",
        "prompt": "안녕하세요, 한국 주식 시장 분석에 대해 설명해 주세요.",
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 32768
        }
    }

    try:
        response = requests.post(url, json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            print(f"[OK] Connected to Ollama server")
            print(f"[OK] Model: {result.get('model', 'unknown')}")
            print(f"[OK] Response length: {len(result.get('response', ''))} characters")
            return True
        else:
            print(f"[FAIL] Ollama returned status {response.status_code}")
            return False
    except requests.exceptions.Timeout:
        print("[FAIL] Request timed out (30s)")
        return False
    except Exception as e:
        print(f"[FAIL] Error: {e}")
        return False

def test_pi_dev_models_json():
    """Test models.json configuration"""
    print("\nTesting models.json configuration...")

    models_path = Path.home() / ".pi" / "agent" / "models.json"

    with open(models_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    ollama_config = config.get("providers", {}).get("ollama", {})
    models = ollama_config.get("models", [])

    if not models:
        print("[FAIL] No models configured")
        return False

    # Check for fine-tuned model
    finetuned_model = next((m for m in models if m.get("id") == "qwen2.5-1.5b-instruct:finetuned"), None)

    if not finetuned_model:
        print("[FAIL] Fine-tuned model not found")
        return False

    print(f"[OK] Fine-tuned model configured:")
    print(f"      ID: {finetuned_model.get('id')}")
    print(f"      Context Window: {finetuned_model.get('contextWindow')}")
    print(f"      Auto-launch: {finetuned_model.get('_launch', False)}")

    return True

def test_model_pull():
    """Test if model exists in Ollama"""
    print("\nChecking if fine-tuned model exists in Ollama...")

    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [m["name"] for m in models]

            if "qwen2.5-1.5b-instruct:finetuned" in model_names:
                print("[OK] Fine-tuned model found in Ollama")
                return True
            else:
                print("[WARN] Fine-tuned model not found in Ollama")
                print("      Available models:", ", ".join(model_names))
                print("      Run: ollama create qwen2.5-1.5b-instruct:finetuned -f Modelfile_qwen2.5-1.5b-finetuned")
                return False
        else:
            print(f"[FAIL] Ollama API error: {response.status_code}")
            return False
    except Exception as e:
        print(f"[FAIL] Error checking models: {e}")
        return False

def main():
    """Main test function"""
    print("=" * 60)
    print("pi.dev Fine-Tuned Qwen2.5-1.5B Model Test")
    print("=" * 60)
    print()

    results = []

    # Run tests
    results.append(("Ollama Connection", test_ollama_connection()))
    results.append(("models.json Config", test_pi_dev_models_json()))
    results.append(("Model Availability", test_model_pull()))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    for test_name, result in results:
        status = "[OK]" if result else "[FAIL]"
        print(f"{status} {test_name}")

    all_passed = all(result for _, result in results)

    if all_passed:
        print("\n[OK] All tests passed!")
        print("\nThe fine-tuned Qwen2.5-1.5B model is ready for use with pi.dev")
        print("\nYou can now run:")
        print("  pi -p \"삼성전자 리포트 생성\"")
        return 0
    else:
        print("\n[FAIL] Some tests failed")
        print("\nPlease review the errors above and fix the issues")
        return 1

if __name__ == "__main__":
    sys.exit(main())