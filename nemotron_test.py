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


def main() -> None:
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        print("HATA: NVIDIA_API_KEY ortam degiskeni yok.", file=sys.stderr)
        print('Calistirmadan once: export NVIDIA_API_KEY="nvapi-..."', file=sys.stderr)
        sys.exit(1)

    client = OpenAI(base_url=BASE_URL, api_key=api_key)

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Write a limerick about the wonders of GPU computing."}],
        temperature=0.8,
        top_p=0.95,
        max_tokens=16384,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        stream=True,
    )

    for chunk in completion:
        if not chunk.choices:
            continue
        reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
        if reasoning:
            print(reasoning, end="")
        if chunk.choices[0].delta.content is not None:
            print(chunk.choices[0].delta.content, end="")
    print()


if __name__ == "__main__":
    main()
