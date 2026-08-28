"""The golden evaluation set.

Relevance is judged at *article* level rather than chunk level: chunk ids shift
whenever the chunker changes, so chunk-level labels would silently rot and make
the benchmark unfalsifiable. Article labels stay stable, which means this set
still measures the right thing after a chunking change.

Each entry carries the language of the question, so retrieval quality can be
reported per language instead of hiding a weak German half inside a healthy
average.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GoldenQuery:
    query_id: str
    question: str
    doc_id: str
    relevant_articles: tuple[str, ...]
    language: str
    unanswerable: bool = False


GOLDEN_SET: tuple[GoldenQuery, ...] = (
    GoldenQuery(
        "q01",
        "What is the deadline for notifying a personal data breach to the supervisory authority?",
        "gdpr_excerpt",
        ("33",),
        "en",
    ),
    GoldenQuery(
        "q02",
        "Was sind die Meldefristen bei einer Datenpanne an die Aufsichtsbehörde?",
        "gdpr_excerpt",
        ("33",),
        "de",
    ),
    GoldenQuery(
        "q03",
        "When must a controller communicate a data breach to the data subject?",
        "gdpr_excerpt",
        ("34",),
        "en",
    ),
    GoldenQuery(
        "q04",
        "When is communication to the data subject not required because of encryption?",
        "gdpr_excerpt",
        ("34",),
        "en",
    ),
    GoldenQuery(
        "q05",
        "What is the right to erasure and when does it apply?",
        "gdpr_excerpt",
        ("17",),
        "en",
    ),
    GoldenQuery(
        "q06",
        "Wann gilt das Recht auf Löschung nicht?",
        "gdpr_excerpt",
        ("17",),
        "de",
    ),
    GoldenQuery(
        "q07",
        "When is a data protection impact assessment required?",
        "gdpr_excerpt",
        ("35",),
        "en",
    ),
    GoldenQuery(
        "q08",
        "Which processing operations require a DPIA for large scale monitoring?",
        "gdpr_excerpt",
        ("35",),
        "en",
    ),
    GoldenQuery(
        "q09",
        "When is an AI system classified as high-risk?",
        "ai_act_excerpt",
        ("6",),
        "en",
    ),
    GoldenQuery(
        "q10",
        "Wann gilt ein KI-System als Hochrisiko-System?",
        "ai_act_excerpt",
        ("6",),
        "de",
    ),
    GoldenQuery(
        "q11",
        "What must a risk management system for high-risk AI systems include?",
        "ai_act_excerpt",
        ("9",),
        "en",
    ),
    GoldenQuery(
        "q12",
        "What quality criteria apply to training validation and testing data sets?",
        "ai_act_excerpt",
        ("10",),
        "en",
    ),
    GoldenQuery(
        "q13",
        "What data governance practices are required for high-risk AI training data?",
        "ai_act_excerpt",
        ("10",),
        "en",
    ),
    GoldenQuery(
        "q14",
        "What transparency information must accompany a high-risk AI system?",
        "ai_act_excerpt",
        ("13",),
        "en",
    ),
    GoldenQuery(
        "q15",
        "What is automation bias and how must human oversight address it?",
        "ai_act_excerpt",
        ("14",),
        "en",
    ),
    GoldenQuery(
        "q16",
        "Must deepfake content be disclosed to users?",
        "ai_act_excerpt",
        ("50",),
        "en",
    ),
    GoldenQuery(
        "q17",
        "Müssen KI-generierte Inhalte maschinenlesbar gekennzeichnet werden?",
        "ai_act_excerpt",
        ("50",),
        "de",
    ),
    GoldenQuery(
        "q18",
        "Who must be enabled to override the output of a high-risk AI system?",
        "ai_act_excerpt",
        ("14",),
        "en",
    ),
    # Answerable from neither document. Present so that abstention is measured:
    # a system that never abstains will be caught here rather than in production.
    GoldenQuery(
        "q19",
        "What is the maximum administrative fine for a cartel under competition law?",
        "gdpr_excerpt",
        (),
        "en",
        unanswerable=True,
    ),
    GoldenQuery(
        "q20",
        "Welche Vorschriften gelten für die Zulassung von Medizinprodukten?",
        "ai_act_excerpt",
        (),
        "de",
        unanswerable=True,
    ),
)


def answerable() -> tuple[GoldenQuery, ...]:
    return tuple(q for q in GOLDEN_SET if not q.unanswerable)


def unanswerable() -> tuple[GoldenQuery, ...]:
    return tuple(q for q in GOLDEN_SET if q.unanswerable)
