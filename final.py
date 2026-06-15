#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import requests

QWEN_API_KEY = "sk-"
QWEN_MODEL = "qwen3-max"


def build_integration_prompt(
    sentence,
    target_aspect,
    expression_type,
    sentiment_polarity,
    output_a,
    output_b,
    output_c
):
    return f"""# Role & Mission
You are the chief analyst. Your goal is to integrate three experts' independent analyses and produce ONE final, high-quality synthesis.

# Context & Target
Target sentence: {sentence}
Target aspect: {target_aspect}
Consensus expression type: {expression_type}
Consensus sentiment polarity: {sentiment_polarity}

# Expert Reports
[Expert A]: {output_a}
[Expert B]: {output_b}
[Expert C]: {output_c}

# Your Core Tasks
1) Final Refined Explanation (MANDATORY)
Compare the three reports and keep the best logic, insights, and clarity. Remove redundancy, errors, and ambiguities.
Produce a single explanation that is maximally clear, concise, and correct.

2) Best Example Sentence
Select or lightly rewrite ONE best example that: Correctly conveys {sentiment_polarity} sentiment toward
"{target_aspect}". Reads naturally like a real user review:
Is stylistically different from the original sentence?
Is brief and crisp (one sentence)?
If none is good enough, you MUST create a new, better one.

# Output Format (STRICT)
Output EXACTLY and ONLY the following two blocks:
[Final Refined Explanation]: (Your final explanation text only. No numbering, no quotes, no extra notes.)
[Final Example]: (One single sentence. No extra text, no quotes, no line breaks.)"""


def call_qwen_api(prompt, max_retries=3):
    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"

    headers = {
        "Authorization": f"Bearer {QWEN_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "model": QWEN_MODEL,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        },
        "parameters": {
            "result_format": "message"
        }
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=60)

            if response.status_code == 200:
                result = response.json()
                return result["output"]["choices"][0]["message"]["content"].strip()

            print(f"API请求失败: {response.status_code}")
            print(response.text)

        except Exception as e:
            print(f"API调用异常: {e}")

        if attempt < max_retries - 1:
            time.sleep(2)

    return None


def load_data(file_path):
    with open(file_path, "r", encoding="utf-8") as fin:
        lines = fin.read().splitlines()

    samples = []

    def is_start(index):
        return (
            index + 3 < len(lines)
            and lines[index].strip()
            and lines[index + 1].strip()
            and lines[index + 2].strip() in {"-1", "0", "1"}
            and lines[index + 3].strip() in {"Y", "N"}
        )

    i = 0

    while i < len(lines):
        if not is_start(i):
            i += 1
            continue

        sentence = lines[i].strip()
        aspect = lines[i + 1].strip()
        label = lines[i + 2].strip()
        implicit_label = lines[i + 3].strip()

        i += 4
        content = []

        while i < len(lines) and not is_start(i):
            content.append(lines[i])
            i += 1

        samples.append(
            (
                sentence,
                aspect,
                label,
                implicit_label,
                "\n".join(content).strip()
            )
        )

    return samples


def process_integration():
    deepseek_file = "deepseek_result.txt"
    qwen_file = "qwen_result.txt"
    wenxin_file = "wenxin_result.txt"
    output_file = "Final_Reasoning_result.txt"

    for file_path in [deepseek_file, qwen_file, wenxin_file]:
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            return

    deepseek_samples = load_data(deepseek_file)
    qwen_samples = load_data(qwen_file)
    wenxin_samples = load_data(wenxin_file)

    if not (
        len(deepseek_samples)
        == len(qwen_samples)
        == len(wenxin_samples)
    ):
        print("三个文件的记录数不一致")
        return

    sentiment_mapping = {
        "-1": "negative",
        "0": "neutral",
        "1": "positive"
    }

    type_mapping = {
        "Y": "implicit",
        "N": "explicit"
    }

    with open(output_file, "w", encoding="utf-8") as fout:
        for idx in range(len(deepseek_samples)):
            deepseek_data = deepseek_samples[idx]
            qwen_data = qwen_samples[idx]
            wenxin_data = wenxin_samples[idx]

            sentence, aspect, label, implicit_label, output_a = deepseek_data

            if deepseek_data[:4] != qwen_data[:4] or deepseek_data[:4] != wenxin_data[:4]:
                print(f"第 {idx + 1} 条数据不一致")
                return

            output_b = qwen_data[4]
            output_c = wenxin_data[4]

            prompt = build_integration_prompt(
                sentence,
                aspect,
                type_mapping[implicit_label],
                sentiment_mapping[label],
                output_a,
                output_b,
                output_c
            )

            response = call_qwen_api(prompt)

            if not response:
                response = "ERROR: API调用失败"

            fout.write(
                f"{sentence}\n"
                f"{aspect}\n"
                f"{label}\n"
                f"{implicit_label}\n"
                f"{response}\n\n"
            )

            fout.flush()
            print(f"{idx + 1}/{len(deepseek_samples)}")
            time.sleep(1.2)

    print(f"已保存到: {output_file}")


if __name__ == "__main__":
    process_integration()