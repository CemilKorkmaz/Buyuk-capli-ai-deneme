"""
Nemotron 3 Ultra (NVIDIA) test scripti.
Kullanim:
  export NVIDIA_API_KEY="nvapi-..."
  python nemotron_test.py
"""
import os
import sys

from openai import OpenAI

MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
BASE_URL = "https://integrate.api.nvidia.com/v1"

DEFAULT_PROMPT = "Write a limerick about the wonders of GPU computing."


def main() -> None:
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        print("HATA: NVIDIA_API_KEY ortam degiskeni yok.", file=sys.stderr)
        print('Calistirmadan once: export NVIDIA_API_KEY="nvapi-..."', file=sys.stderr)
        sys.exit(1)

    prompt = os.environ.get("NEMOTRON_PROMPT") or DEFAULT_PROMPT
    print(f">>> PROMPT: {prompt}\n\n", flush=True)

    client = OpenAI(base_url=BASE_URL, api_key=api_key)

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        top_p=0.95,
        max_tokens=16384,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        stream=True,
    )

    saw_reasoning = False
    answer_started = False
    for chunk in completion:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            saw_reasoning = True
            print(reasoning, end="")
        if delta.content is not None:
            if saw_reasoning and not answer_started:
                print("\n\n----- CEVAP -----\n")
            answer_started = True
            print(delta.content, end="")
    print()


if __name__ == "__main__":
    main()
