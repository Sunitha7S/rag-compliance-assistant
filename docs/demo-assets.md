# Demo assets — what to capture

The service serves a browsable demo at `/`, which is what these assets
capture. Screenshots of that page show the answer, its citations and the
abstention behaviour directly, so no terminal recording is needed.

## The two screenshots that matter

Both are taken from the live deployment, at a viewport around 1200 px wide.
Save them into `docs/images/`.

### 1. `demo.png` — it answers, with sources

Open the live URL, click the **first** example ("What is the deadline for
notifying a personal data breach…"), wait for the answer, then scroll so that the
answer **and** the "Cited passages" block are both in frame.

This one image shows retrieval, grounding, citations, latency and a working
deployment together. It belongs directly under the live-demo line at the
top of the README:

```markdown
![The demo answering a GDPR question, with the passage behind every citation](docs/images/demo.png)
```

### 2. `abstain.png` — it refuses

Click the **"Off-topic"** example and capture the `abstained` badge with the
empty citation list.

Asked something the corpus cannot support, it abstains instead of guessing:

```markdown
Asked something the corpus cannot support, it abstains instead of guessing:

![An out-of-corpus question returning an abstention with no citations](docs/images/abstain.png)
```

## What not to bother with

| Asset | Why not |
|---|---|
| A demo GIF | Several times the effort of a screenshot and harder to scan. The live URL already covers anyone who wants motion. |
| A Swagger screenshot | `/docs` is generated, so it says nothing about this project. |
| A CI screenshot | The badge already does that job, and it stays current. |
| A terminal recording | The live demo shows the same behaviour in the browser. |

## Keeping them honest

Retake both after any change to the demo page or the answerer, and **never**
edit a screenshot to show a better answer than the deployed service gives.

Note that the hosted instance runs the lexical embedder, so a German question
abstains there. That is a genuine measured limitation, documented in the README
and visible in the demo — do not capture it as though it were a success, and do
not hide it either.

## Alt text

Write the alt text as a description of what happened, not as a label, so
screen readers convey the result; `![screenshot](…)` tells them nothing.
