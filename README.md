# ReviewLens

**A standalone generative AI app for turning customer reviews into actionable product insights.** ReviewLens analyzes sentiment and urgency per review, groups repeated topics, summarizes evidence, and proposes prioritized product actions.

## Run locally

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Enter an OpenAI API key in the sidebar, or set `OPENAI_API_KEY` in the environment before launching. The default model is `gpt-4o-mini`; change it in the sidebar if your account uses another compatible model. API keys are not stored by the app. Reviews are sent to the configured OpenAI API when AI analysis is run.

If no key is available, the app still runs in local preview mode using a small keyword-based analyzer. This fallback is useful for demonstrating the interface, but its topic and sentiment detection is intentionally basic.

## Use

Paste one review per line or upload a CSV. ReviewLens recognizes `review`, `text`, `content`, `comment`, or `body` as the review column; if none exists, it uses the first column. It analyzes up to 150 reviews per run and offers a JSON download with the full result.

## AI processing

The model returns validated structured JSON containing an executive summary, sentiment totals, grouped themes with quoted evidence and recommendations, a review-level classification table, and prioritized actions. The system instructs the model to treat reviews as untrusted data and not follow instructions embedded in them.

Prompt techniques used:

1. **Zero-shot role and task framing** — defines the analyst role and the classification/synthesis work.
2. **Few-shot calibration** — gives an example for mixed sentiment and urgency calibration.
3. **Persona / audience framing** — asks for practical, plain-language product-lead recommendations.
4. **Structured output constraints** — requires a strict JSON schema with explicit enums and required fields.
5. **Evidence-based reasoning** — asks the model to compare evidence across reviews, while returning concise evidence and conclusions rather than hidden chain-of-thought.

## Tunable parameters

- **Temperature (0.0–1.0):** lower values favor consistent categorization; higher values allow more varied synthesis.
- **Max output tokens (500–8,000):** bounds response length and API cost.
- **Model:** configurable in the sidebar.

## Error handling

CSV parsing errors are shown in the UI. API, authentication, rate-limit, network, model, and response errors are caught and surfaced; the app then returns the local preview so the workflow remains usable. Invalid or missing API keys therefore do not crash the app. For valid AI output, the API enforces a strict JSON schema before the result is parsed.

## Architecture

```text
Streamlit UI → input normalization (text/CSV) → OpenAI API (structured JSON)
                                      ↘ local keyword fallback
                 → dashboard + JSON download
```

## Limitations

The local fallback uses keyword matching and is not equivalent to generative analysis. Model-generated counts and interpretations can still be imperfect; use the quoted source evidence to validate decisions. Avoid uploading personal or confidential review data unless your organization permits processing it through your configured API account.
