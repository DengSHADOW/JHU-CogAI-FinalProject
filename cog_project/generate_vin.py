import json
import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

ISSUE_INDICES = [3, 4, 5, 8, 10, 11, 14, 16, 18, 19, 26, 28, 29, 32, 35, 36, 37, 38, 40, 41, 43, 45, 46, 47, 48, 49]

IMPLICIT_PROMPT = """Rewrite the following Theory-of-Mind vignette. Remove all explicit fork signal words (e.g., "while X was away", "without X noticing", "unknowingly", "while X is attending to") but preserve the fork structure using temporal separation: the focal agent should leave the scene for a neutral reason, the state change should occur, and the agent should return. Do not use any explicit absence markers like "while", "away", "unbeknownst". Keep names, objects, and locations unchanged. Keep story length similar to the original.

Original vignette:
{story}

Rewritten vignette (output only the rewritten story, no explanation):"""

ABSENT_PROMPT = """Rewrite the following Theory-of-Mind vignette. Remove all information about the focal agent's absence and all reference to who caused the state change. Describe the state change using passive voice as a bare fact (e.g., "The milk was replaced with almond milk", "The net was torn apart", "The mangoes were eaten"). Do not use words like "while", "away", "attending", "unknowingly", "unbeknownst". Do not mention any agent performing the action. Keep all other story elements unchanged.

Original vignette:
{story}

Rewritten vignette (output only the rewritten story, no explanation):"""


def rewrite(story, prompt_template):
    prompt = prompt_template.format(story=story)
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    return response.choices[0].message.content.strip()


def main():
    with open("vignettes_generated.json") as f:
        results = json.load(f)

    explicit_signals = ['while', 'unbeknownst', 'unknowingly', 'without noticing', 'was away', 'is away', 'had left']
    temporal_markers = ['steps away', 'headed', 'heads', 'went to', 'goes to', 'during this time', 'returns', 'returned', 'left to', 'leaves']
    absence_markers = ['while', 'away', 'attending', 'unbeknownst', 'unknowingly', 'steps away', 'heads to', 'went to', 'returns', 'returned', 'during this time']

    for idx in ISSUE_INDICES:
        item = results[idx]
        story = item["explicit"]
        print(f"[{idx}] Fixing index={item['original_index']}...")

        # 检查implicit问题
        implicit = item['implicit']
        implicit_signals_found = [kw for kw in explicit_signals if kw.lower() in implicit.lower()]
        temporal_found = [kw for kw in temporal_markers if kw.lower() in implicit.lower()]
        implicit_ok = len(implicit_signals_found) == 0 and len(temporal_found) > 0

        if not implicit_ok:
            print(f"  Re-generating Implicit...")
            item['implicit'] = rewrite(story, IMPLICIT_PROMPT)

        # 检查absent问题
        absent = item['absent']
        absent_issues = [kw for kw in absence_markers if kw.lower() in absent.lower()]
        has_passive = any(x in absent.lower() for x in ['was ', 'were ', 'had been'])
        absent_ok = len(absent_issues) == 0 and has_passive

        if not absent_ok:
            print(f"  Re-generating Absent...")
            item['absent'] = rewrite(story, ABSENT_PROMPT)

    with open("vignettes_generated.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Done. Fixed entries saved.")


if __name__ == "__main__":
    main()