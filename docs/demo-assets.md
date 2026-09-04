# Demo assets — what to capture

A reviewer scrolls for about twenty seconds before deciding whether to read
anything. In that window they look at pictures, so the pictures have to carry
the claims the README makes.

The service now serves a browsable demo at `/`, which is what these assets
capture. An earlier version of this file told you to film a terminal beside
Swagger; that is obsolete — nobody needs to watch `curl` when the live URL
answers a question in one click.

## The two screenshots that matter

Both are taken from the live deployment, at a viewport around 1200 px wide.
Save them into `docs/images/`.

### 1. `demo.png` — it answers, with sources

Open the live URL, click the **first** example ("What is the deadline for
notifying a personal data breach…"), wait for the answer, then scroll so that the
answer **and** the "Cited passages" block are both in frame.

This one image proves retrieval, grounding, citations, latency and a working
deployment simultaneously. It belongs directly under the live-demo line at the
top of the README:

```markdown
![The demo answering a GDPR question, with the passage behind every citation](docs/images/demo.png)
```

### 2. `abstain.png` — it refuses

Click the **"Off-topic"** example and capture the `abstained` badge with the
empty citation list.

Almost nothing in a junior portfolio demonstrates a system declining to answer.
It is the most distinctive thing this project does, so it gets its own image
rather than a sentence:

```markdown
Asked something the corpus cannot support, it abstains instead of guessing:

![An out-of-corpus question returning an abstention with no citations](docs/images/abstain.png)
```

## What not to bother with

| Asset | Why not |
|---|---|
| A demo GIF | Several times the effort of a screenshot, harder to scan, and it cannot be read at a glance in a PDF or a printed CV. The live URL already covers anyone who wants motion. |
| A Swagger screenshot | `/docs` is generated, so it says nothing about this project. |
| A CI screenshot | The badge already does that job, and it stays current. |
| A terminal recording | Reviewers do not read terminals; they click links. |

## Keeping them honest

Retake both after any change to the demo page or the answerer, and **never**
edit a screenshot to show a better answer than the deployed service gives. The
whole argument of this repository is that the numbers and the behaviour are
real; a touched-up screenshot forfeits that for nothing.

Note that the hosted instance runs the lexical embedder, so a German question
abstains there. That is a genuine measured limitation, documented in the README
and visible in the demo — do not capture it as though it were a success, and do
not hide it either.

## Alt text

Write the alt text as a description of what happened, not as a label. Screen
readers and, increasingly, recruiters' preview tooling read it, and
`![screenshot](…)` tells neither anything.
