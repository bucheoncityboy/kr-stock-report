#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verification script for pi.dev local server configuration

Checks:
1. Ollama server is running
2. models.json is valid JSON
3. Qwen2.5-1.5B model is configured
"""

import json
import requests
import sys
from pathlib import Path

def check_ollama_server():
    """Check if Ollama server is running"""
    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=5)
        if response.status_code == 200:
            print("[OK] Ollama server is running")
            models = response.json().get("models", [])
            print(f"   Found {len(models)} models:")
            for model in models[:5]:  # Show first 5
                print(f"   - {model['name']}")
            return True
        else:
            print(f"[FAIL] Ollama server returned status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("[FAIL] Ollama server is not running on http://127.0.0.1:11434")
        print("   Please start Ollama server with: ollama serve")
        return False
    except Exception as e:
        print(f"[FAIL] Error connecting to Ollama server: {e}")
        return False

def check_models_json():
    """Check if models.json is valid and contains Qwen2.5-1.5B"""
    models_path = Path.home() / ".pi" / "agent" / "models.json"

    if not models_path.exists():
        print(f"[FAIL] models.json not found at {models_path}")
        return False

    try:
        with open(models_path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        print(f"[OK] models.json found at {models_path}")

        # Check providers
        if "providers" not in config:
            print("[FAIL] No providers found in models.json")
            return False

        ollama_config = config["providers"].get("ollama", {})
        if not ollama_config:
            print("[FAIL] Ollama provider not configured")
            return False

        # Check base URL
        base_url = ollama_config.get("baseUrl", "")
        if "127.0.0.1:11434" not in base_url:
            print(f"[WARN] Ollama base URL: {base_url}")
            print("   Expected: http://127.0.0.1:11434/v1")

        # Check models
        models = ollama_config.get("models", [])
        if not models:
            print("[FAIL] No models configured")
            return False

        print(f"   Found {len(models)} configured model(s):")
        qwen_found = False
        finetuned_found = False

        for model in models:
            model_id = model.get("id", "")
            context_window = model.get("contextWindow", 0)

            if "qwen2.5-1.5b" in model_id.lower():
                qwen_found = True
                print(f"   [OK] Qwen2.5-1.5B model configured")
                print(f"      - ID: {model_id}")
                print(f"      - Context Window: {context_window}")
                if "_launch" in model and model["_launch"]:
                    print(f"      - Auto-launch: YES")
                finetuned_found = True

        if not qwen_found:
            print("[FAIL] Qwen2.5-1.5B model not found in configuration")
            return False

        if not finetuned_found:
            print("[WARN] Finetuned model (qwen2.5-1.5b-instruct:finetuned) not found")
            print("   Please convert the fine-tuned model to GGUF format")

        return True

    except json.JSONDecodeError as e:
        print(f"[FAIL] Invalid JSON in models.json: {e}")
        return False
    except Exception as e:
        print(f"[FAIL] Error reading models.json: {e}")
        return False

def main():
    """Main verification"""
    print("=" * 60)
    print("pi.dev Local Server Configuration Verification")
    print("=" * 60)
    print()

    ollama_ok = check_ollama_server()
    print()
    models_ok = check_models_json()
    print()

    if ollama_ok and models_ok:
        print("[OK] All checks passed!")
        print()
        print("Next steps:")
        print("1. Ensure the fine-tuned Qwen2.5-1.5B model is converted to GGUF format")
        print("2. Pull or load the model in Ollama:")
        print("   ollama pull qwen2.5-1.5b-instruct:finetuned")
        print("   OR")
        print("   ollama create qwen2.5-1.5b-instruct:finetuned -f Modelfile")
        print("3. Test pi.dev connection:")
        print("   pi -p \"삼성전자 리포트 생성\"")
        return 0
    else:
        print("[FAIL] Some checks failed")
        print()
        print("Please fix the issues above before proceeding")
        return 1

if __name__ == "__main__":
    sys.exit(main())