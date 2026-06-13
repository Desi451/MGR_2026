# Skill: Work Summary

This document defines the procedure for generating a condensed work summary after completing a task.

## Purpose

After completing a task, generate a concise report documenting the process and results. Output directory: `d:\MGR_2026\project_analysis\summary\`.

## When to Execute

When the user requests a summary.

## Output Filename

```
summary_YYYYMMDD_HHmmss.md
```

Use current date and time (24h format, user's timezone). Example: `summary_20260613_143012.md`.

Save to: `d:\MGR_2026\project_analysis\summary\`

## Report Structure

The report must be **maximally condensed** — no filler, no repetition. Every sentence must carry information. Use bullet points and concise phrasing.

```markdown
# Summary: [short task title, max 8 words]
**Date**: YYYY-MM-DD HH:mm
**Conversation**: [conversation ID]

## Task
[1–3 sentences: what the user requested, what was the goal]

## Completed (✅)
- [what succeeded, with brief result description]
- [next item...]

## Failed / Skipped (❌)
- [what failed + why (1 sentence)]
- [if none — write "None"]

## Conclusions
- [key observations, discoveries, recommendations]
- [e.g. "Dataset X has 15% duplicates — needs deduplication"]
- [e.g. "Model achieves F1=0.82, acceptance threshold is 0.85 — retraining needed"]

## Files Changed/Created
- [file path] — [what was done, 3–5 words]
```

## Writing Rules

1. **Brevity**: Total report should not exceed 30–40 lines. If longer — cut it down.
2. **Specifics**: Provide numerical values (metrics, record counts, percentages) instead of generalities.
3. **No fluff**: Do not write "In summary...", "It's worth noting...", "In conclusion...". Information, not rhetoric.
4. **Language**: English.
5. **No duplication**: Do not repeat the same information across sections.
6. **Failures and errors**: The "Failed / Skipped" section is mandatory. If everything succeeded — write "None". Never omit this section.

## Example

```markdown
# Summary: UOKiK dataset analysis post-optimization
**Date**: 2026-06-13 14:30
**Conversation**: abc-123-def

## Task
Analyze the optimized UOKiK dataset for fine-tuning readiness. Check refusal ratios, response lengths, and context uniqueness.

## Completed (✅)
- Analyzed dataset_uokik_optimized.jsonl: 4312 records, 27% refusals (within norm)
- Average assistant response length: 43 words (below 100-word limit)
- Identified 892 unique contexts, avg 4.8 questions/context

## Failed / Skipped (❌)
- Slop phrase check skipped — baseline file unavailable for comparison

## Conclusions
- Dataset ready for training, refusal ratio within 20–30% range
- Duplication rate (4.8) acceptable — no overfitting risk
- Recommendation: provide missing baseline file before next iteration

## Files Changed/Created
- project_analysis/summary/summary_20260613_1430.md — this report
```

## Implementation

1. Analyze the current conversation history (steps taken, results obtained).
2. Fill in the report template per the structure above.
3. Save the file to `d:\MGR_2026\project_analysis\summary\` with the appropriate name.
4. Inform the user that the summary was saved (provide the path as a clickable link).
