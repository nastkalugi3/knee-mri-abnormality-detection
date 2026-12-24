"""Write the result tables of the documents from reports/metrics/*.csv.

A table lives between <!-- table:NAME --> and <!-- /table:NAME --> and is never typed by hand.

    python scripts/make_tables.py            # rewrite the tables
    python scripts/make_tables.py --check    # used in CI: fail if a table does not match the data
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports" / "metrics"
sys.path.insert(0, str(ROOT / "src"))

from knee_common import LABELS  # noqa: E402
from knee_stats import Interval, auc_interval, paired_difference  # noqa: E402

log = logging.getLogger("tables")
DOCUMENTS = {"README.md": "en", "README.ru.md": "ru", "docs/experiments.md": "en"}
FOLDS = ["0", "1", "2", "3", "4"]
MODELS = [("v1", 10), ("v1", 16), ("v2", 10)]
WORDS = {
    "en": {
        "epochs": "{} epochs",
        "cv": ["Model", "ROC-AUC on 5 held-out folds, mean ± SD", "Change from the row above [95% CI]", "Folds improved",
               "58 expert-labelled studies", "Private leaderboard"],
        "not_sent": "not submitted alone",
        "submissions": ["Submission", "Own share", "Public (~30%)", "Private (~70%)"],
        "folds": ["Model", *[f"Fold {f}" for f in FOLDS], "Mean"],
        "yes": "yes", "no": "**no**",
    },
    "ru": {
        "epochs": "{} эпох",
        "cv": ["Модель", "ROC-AUC на 5 отложенных фолдах, среднее ± SD", "Изменение к строке выше [95% ДИ]",
               "Улучшено фолдов", "58 исследований с разметкой экспертов", "Private leaderboard"],
        "not_sent": "отдельно не отправляли",
        "submissions": ["Отправка", "Доля своих моделей", "Public (~30%)", "Private (~70%)"],
        "folds": ["Модель", *[f"Фолд {f}" for f in FOLDS], "Среднее"],
        "yes": "да", "no": "**нет**",
    },
}


def number(value: float, digits: int, lang: str, sign: bool = False) -> str:
    """Format a number the way the language writes it: decimal comma in Russian, a real minus sign."""
    value = round(value, digits) + 0.0  # + 0.0 turns -0.0 into 0.0
    text = f"{value:{'+' if sign else ''}.{digits}f}".replace("-", "−")
    return text.replace(".", ",") if lang == "ru" else text


def interval(result: Interval, digits: int, lang: str) -> str:
    """'+0.011 [0.000, 0.022]' (a semicolon between the limits in Russian)."""
    low, high = (number(v, digits, lang) for v in result[1:])
    return f"{number(result.value, digits, lang, sign=True)} [{low}{'; ' if lang == 'ru' else ', '}{high}]"


def markdown(header: list[str], rows: list[list[str]]) -> str:
    """Render a Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def fold_scores(model: str, epochs: int, column: str = "val_auc") -> list[float]:
    """Scores of the five cross-validation models in the order of the folds."""
    table = pd.read_csv(METRICS / "cv_results.csv", dtype={"fold": str})
    part = table[(table["model"] == model) & (table["epochs"] == epochs)].set_index("fold").loc[FOLDS]
    return part[column].tolist()


def cv_table(lang: str) -> str:
    """Models compared on the same five folds."""
    words, rows, previous = WORDS[lang], [], None
    sent = pd.read_csv(METRICS / "submissions.csv").query("kind == 'own'")
    private = {("v1", 10): sent.iloc[0]["private_auc"], ("v2", 10): sent.iloc[1]["private_auc"]}
    for model, epochs in MODELS:
        scores = pd.Series(fold_scores(model, epochs))
        gold = pd.Series(fold_scores(model, epochs, "gold_auc")).mean()
        change = interval(paired_difference(scores.tolist(), previous), 3, lang) if previous else "–"
        better = f"{sum(a > b for a, b in zip(scores, previous, strict=True))} / 5" if previous else "–"
        board = number(private[(model, epochs)], 3, lang) if (model, epochs) in private else words["not_sent"]
        rows.append([f"{model}, {words['epochs'].format(epochs)}",
                     f"{number(scores.mean(), 3, lang)} ± {number(scores.std(), 3, lang)}", change, better,
                     number(gold, 3, lang), board])
        previous = scores.tolist()
    return markdown(words["cv"], rows)


def folds_table(lang: str) -> str:
    """Validation AUC of every fold."""
    rows = []
    for model, epochs in MODELS:
        scores = fold_scores(model, epochs)
        rows.append([f"{model}, {WORDS[lang]['epochs'].format(epochs)}", *[number(s, 4, lang) for s in scores],
                     number(sum(scores) / 5, 4, lang)])
    return markdown(WORDS[lang]["folds"], rows)


def finding_scores() -> pd.DataFrame:
    """v2 and v1 (16 epochs) for each finding: mean over the five folds, with intervals."""
    table = pd.read_csv(METRICS / "findings.csv", dtype={"fold": str})
    table = table[table["fold"].isin(FOLDS)].set_index(["model", "epochs", "finding"]).sort_index()
    experts = pd.read_csv(METRICS / "expert_labels.csv", index_col="finding")
    rows = []
    for finding in LABELS:
        old, new = table.loc[("v1", 16, finding)], table.loc[("v2", 10, finding)]
        positive, studies = experts.loc[finding]
        rows.append({"finding": finding, "val": new["val_auc"].mean(),
                     "change": paired_difference(new["val_auc"].tolist(), old["val_auc"].tolist()),
                     "better": int((new["val_auc"].to_numpy() > old["val_auc"].to_numpy()).sum()),
                     "gold": auc_interval(new["gold_auc"].mean(), positive, studies - positive), "positive": positive})
    return pd.DataFrame(rows).set_index("finding")


def findings_table(lang: str) -> str:
    """Where v2 is right and wrong: every finding against both kinds of labels."""
    header = ["Finding", "Reports", "Change from v1 [95% CI]", "Folds better", "Experts [95% CI]", "Cases of 58"]
    rows = []
    for name, row in finding_scores().sort_values("gold", key=lambda c: c.str[0], ascending=False).iterrows():
        low, high = (number(v, 2, lang) for v in row["gold"][1:])
        cells = [name, number(row["val"], 3, lang), interval(row["change"], 3, lang), f"{row['better']} / 5",
                 f"{number(row['gold'].value, 3, lang)} [{low}, {high}]", str(row["positive"])]
        rows.append([cell.replace(" ", "\u00a0") for cell in cells])  # an interval stays on one line
    return markdown(header, rows)


def views_table(lang: str) -> str:
    """Averaging the standard slice positions with shifted ones; shifts are fractions of the step between slices."""
    table = pd.read_csv(METRICS / "shift_tta.csv")
    header = ["Model", "Shifts", "Folds", "Change on validation", "95% CI by fold", "Change against experts",
              "At least +0.001?"]
    rows = []
    for shifts, label in (("-0.33 +0.33", "±0.33"), ("-0.5 -0.33 -0.25 +0.25 +0.33 +0.5", "±0.25, ±0.33, ±0.5")):
        for (model, epochs), part in table[table["shifts"] == shifts].groupby(["model", "epochs"]):
            limits = "<br>".join(f"[{number(row.low, 4, lang)}, {number(row.high, 4, lang)}]" for row in part.itertuples())
            gain = part["d_val_auc"].mean()
            cells = [f"{model}, {WORDS[lang]['epochs'].format(epochs)}", label, ", ".join(map(str, part["fold"])),
                     number(gain, 4, lang, sign=True), limits, number(part["d_gold_auc"].mean(), 4, lang, sign=True),
                     WORDS[lang]["yes" if gain >= 0.001 else "no"]]
            rows.append([cell.replace(" ", "\u00a0") for cell in cells])
    return markdown(header, rows)


def submissions_table(lang: str) -> str:
    """All 13 submissions with the share of own models."""
    table = pd.read_csv(METRICS / "submissions.csv")
    rows = [[row.description, f"{row.own_share:.0%}", number(row.public_auc, 3, lang), number(row.private_auc, 3, lang)]
            for row in table.itertuples()]
    return markdown(WORDS[lang]["submissions"], rows)


def overfit_table(lang: str) -> str:
    """Can the network learn a handful of studies by heart?"""
    table = pd.read_csv(METRICS / "overfit_test.csv", dtype=str, keep_default_na=False)
    header = ["Model (notebook version)", "Studies", "Steps", "Learning rate of the head", "Windows per series",
              "Precision", "Final loss", "Below 0.1"]
    rows = [[f"{r.model} ({r.run.split()[-1]})", r.studies, r.steps, r.head_lr or "not logged", r.windows, r.precision,
             r.final_loss, WORDS[lang][r.passed]] for r in table.itertuples()]
    return markdown(header, rows)


def speed_table(lang: str) -> str:
    """Speed and memory of the candidate backbones on one T4."""
    table = pd.read_csv(METRICS / "speed_t4.csv", dtype=str, keep_default_na=False)
    header = ["Backbone", "Resolution", "Studies per batch", "Training, images/s", "Training memory, GB",
              "Inference, images/s"]
    return markdown(header, [[value or "–" for value in row] for row in table.itertuples(index=False)])


TABLES = {"cv": cv_table, "folds": folds_table, "findings": findings_table, "views": views_table,
          "submissions": submissions_table, "overfit": overfit_table, "speed": speed_table}


def fill(text: str, lang: str) -> str:
    """Replace every marked block of a document with the table built from the data."""
    for name, build in TABLES.items():
        block = f"<!-- table:{name} -->\n{build(lang)}\n<!-- /table:{name} -->"
        text = re.sub(rf"<!-- table:{name} -->.*?<!-- /table:{name} -->", lambda _, b=block: b, text, flags=re.S)
    return text


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="change nothing, fail if a table is out of date")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    outdated = []
    for name, lang in DOCUMENTS.items():
        path = ROOT / name
        old = path.read_text()
        new = fill(old, lang)
        if new != old:
            outdated.append(name)
            if not args.check:
                path.write_text(new)
    log.info("%s: %s", "out of date" if args.check else "updated", ", ".join(outdated) or "nothing")
    return int(args.check and bool(outdated))


if __name__ == "__main__":
    raise SystemExit(main())
