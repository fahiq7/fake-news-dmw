"""Synthetic fallback dataset so the project runs out-of-the-box.

IMPORTANT: this data is generated from templates. It is only meant for demos and
tests; it is NOT a substitute for a real corpus (see README -> "Using a real dataset").
All source names are fictional. A few rows deliberately borrow the opposite style so
the classifiers do not reach a trivially perfect score.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from .config import RANDOM_STATE, SAMPLE_CSV

# share of FAKE rows per topic (gives the warehouse some topic-level signal)
FAKE_SHARE = {"politics": 0.60, "health": 0.55, "technology": 0.40,
              "business": 0.35, "science": 0.30, "sports": 0.20}

REAL_SOURCES = ["Daily Ledger", "Metro Times", "National Wire", "Science Today"]
FAKE_SOURCES = ["TruthLeaks Blog", "ViralBuzz24", "PatriotAlert", "RealNewsExposed"]

# topic -> (real templates, fake templates). {n} is filled with a random number.
TEMPLATES = {
    "politics": (
        ["The senate committee approved a {n} billion infrastructure bill after weeks of negotiation",
         "Election officials reported {n} percent turnout in the regional vote, according to the official count",
         "The ministry published a draft budget proposal for public comment ahead of the parliamentary session",
         "Lawmakers from both parties agreed to extend the transport funding programme for {n} months",
         "A court ruled on the appeal after reviewing documents submitted by the city council"],
        ["SHOCKING: secret leaked memo EXPOSES politicians planning to cancel the election",
         "BREAKING!!! Insider reveals government hid the truth about {n} million missing votes",
         "You won't believe what this senator did, the mainstream media is hiding it from you",
         "Deep state conspiracy EXPOSED: forbidden documents prove the whole vote was rigged",
         "Politician DESTROYED in bombshell scandal, they don't want you to see this video"],
    ),
    "health": (
        ["Researchers published results of a clinical trial involving {n} hundred patients in a peer reviewed journal",
         "The health department recommended seasonal vaccination for adults and reported mild side effects",
         "Hospital officials said admissions fell {n} percent compared with the previous winter",
         "A study found moderate exercise was associated with lower blood pressure in older adults",
         "Regulators approved a new treatment after reviewing safety data from several trials"],
        ["Doctors HATE this miracle cure that big pharma banned, it heals everything in {n} days",
         "URGENT: deadly secret in your food, the government is covering up the truth",
         "Shocking cancer cure suppressed for years, share before they delete this post!!!",
         "This one weird trick destroys disease overnight and the medical industry is furious",
         "Leaked report proves vaccines are a hoax, wake up before it is too late"],
    ),
    "technology": (
        ["The company announced a new processor with {n} percent better battery efficiency, analysts said",
         "Engineers released a security update addressing vulnerabilities reported by independent researchers",
         "A report from the standards body outlined guidelines for responsible deployment of machine learning",
         "The startup raised {n} million in funding to expand its cloud platform, according to a filing",
         "Developers published an open source library and documented the release on the project website"],
        ["SHOCKING: your phone is secretly spying on you and tech giants are hiding the truth",
         "Hackers EXPOSED a hoax, the secret chip in every device will destroy your privacy",
         "Unbelievable! New gadget banned by the government because it gives free energy forever",
         "Leaked: robots will replace everyone by next week, wake up and share this now",
         "Stunning conspiracy: social media companies are mind controlling {n} million people"],
    ),
    "business": (
        ["The central bank held interest rates steady and said inflation eased to {n} percent",
         "Quarterly earnings rose {n} percent, the company said in a statement to shareholders",
         "Unemployment figures published by the statistics office showed a modest decline",
         "Retail sales increased in the third quarter, according to data released on Tuesday",
         "The merger received regulatory approval after a review of competition concerns"],
        ["BREAKING: banks will freeze all accounts tomorrow, withdraw your money NOW",
         "Secret billionaire plot EXPOSED, the economy will collapse in {n} days, insiders say",
         "Shocking truth the media will never tell you about your savings and the hidden tax",
         "You must see this: stock market is a hoax controlled by a secret elite",
         "Miracle investment makes everyone rich overnight and experts are furious"],
    ),
    "science": (
        ["Astronomers observed a distant galaxy using the space telescope and published the findings",
         "A university team reported a {n} percent improvement in solar cell efficiency in laboratory tests",
         "Scientists analysed ocean temperature data collected over several decades, the journal reported",
         "Researchers identified a new species of beetle during a field survey, the museum said",
         "The agency confirmed the launch window for the next satellite mission after technical review"],
        ["NASA HIDING proof of aliens, leaked photos EXPOSE the cover-up!!!",
         "Scientists SHOCKED: the earth is secretly flat and they banned the evidence",
         "Unbelievable discovery proves ancient conspiracy, the truth they forbid you to know",
         "Miracle device creates free energy, big science is destroying the inventor",
         "WARNING: {n} secret planets will hit earth next week, the government is lying"],
    ),
    "sports": (
        ["The home side won the match {n} goals to two after a strong second half performance",
         "The coach confirmed the squad for the upcoming tournament at a press conference",
         "Organisers announced the schedule for the championship and ticket details on the official website",
         "The striker returned from injury and played the final {n} minutes, the club said",
         "League officials reviewed the referee decision and published a statement on Monday"],
        ["SHOCKING: star player secretly BANNED, the league is hiding the real reason",
         "Match was RIGGED, leaked video exposes the cover-up and nobody is talking about it",
         "Unbelievable! Coach destroyed in bombshell scandal, you won't believe what happened",
         "BREAKING!!! Secret deal revealed, the championship was fixed all along",
         "Miracle recovery: injured star healed overnight by forbidden remedy, doctors baffled"],
    ),
}

REAL_TAILS = ["", " The announcement was made on Monday.", " Officials said further details would follow.",
              " The statement was published on the official website.", " Analysts described the figures as in line with expectations."]
FAKE_TAILS = ["", " Share this before it gets deleted!!!", " Mainstream media will NOT tell you this.",
              " Wake up people, the truth is out!", " They don't want you to know. Is this the end?"]


def generate_sample_dataset(n_per_topic: int = 160, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for topic, (real_t, fake_t) in TEMPLATES.items():
        n_fake = int(n_per_topic * FAKE_SHARE[topic])
        plan = [(1, n_fake), (0, n_per_topic - n_fake)]
        for label, count in plan:
            for _ in range(count):
                # ~4% of rows use the opposite style entirely, ~25% only borrow the opposite tail
                flip_all = rng.random() < 0.04
                flip_tail = flip_all or rng.random() < 0.25
                body_fake = (label == 1) != flip_all
                tail_fake = (label == 1) != flip_tail
                text = rng.choice(fake_t if body_fake else real_t).format(n=rng.randint(2, 60))
                text += rng.choice(FAKE_TAILS if tail_fake else REAL_TAILS)
                src_fake = (label == 1) != (rng.random() < 0.08)
                rows.append({"text": text, "label": label, "topic": topic,
                             "source": rng.choice(FAKE_SOURCES if src_fake else REAL_SOURCES)})
    df = pd.DataFrame(rows).drop_duplicates(subset="text")
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def ensure_sample_csv(path: Path = SAMPLE_CSV) -> Path:
    """Create the bundled sample CSV if it does not exist yet."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_sample_dataset().to_csv(path, index=False)
    return path


if __name__ == "__main__":
    p = ensure_sample_csv()
    print(f"Sample dataset ready at {p}")
