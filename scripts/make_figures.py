"""Draw the figures of the README from reports/metrics/*.csv and from synthetic DICOM files.

    python scripts/make_figures.py

Every figure is written twice, with English and with Russian text (suffix _ru).
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import demo_synthetic  # noqa: E402
import knee_pre  # noqa: E402
import knee_synth  # noqa: E402
from knee_common import LABELS  # noqa: E402
from make_tables import METRICS, MODELS, finding_scores, fold_scores, number  # noqa: E402

log = logging.getLogger("figures")
FIGURES = ROOT / "reports" / "figures"
ACCENT, OTHER, INK, MUTED, GRID, SURFACE = "#257de0", "#9a9a9a", "#191919", "#666666", "#e6e6e6", "#ffffff"
FIRST_PLACE = 0.960
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE})

TEXT = {
    "en": {
        "sub_title": "Own models reach 0.918. Everything above it needed public models of other participants",
        "sub_note": "ROC-AUC, mean of 12 findings; 13 submissions, October 2026. Percent: weight of own models in the blend",
        "own": "Own models only", "blend": "Own + public models", "public": "Public notebook",
        "names": ["v1, 10 epochs, 5 models", "v1 (10 ep) + reader", "v1 (10 ep) + public blend", "v1 (16 ep) + reader",
                  "v1 (16 ep) + public blend", "v2, 4 models", "v2 ×4 + v1 + reader", "v2 ×4 + v1 + public blend",
                  "v2 ×6 + v1 + reader", "v2 ×6 + v1 + public blend", "v2 ×6 + S6 + reader", "v2 ×6 + Raptor + S6",
                  "fork, no own model inside"],
        "public_part": "public part of the test (~30%)", "private_part": "private part (~70%), decides the rank",
        "first": "1st place,\nprivate {}",
        "fold_title": "Longer training and then the second model each improved all five folds",
        "fold_note": "ROC-AUC on the held-out fold, labels from radiology reports; grey: single folds, blue: mean",
        "variants": ["v1, 10 epochs", "v1, 16 epochs", "v2, 10 epochs"], "fold": "fold {}", "mean": "mean",
        "find_title": "Synovitis: fine against reports, weakest against experts",
        "find_note": "ROC-AUC by finding, v2, mean of 5 folds. Line: 95% interval, wide because experts labelled 58 studies",
        "experts": "against experts", "reports": "against labels from reports", "positive": "cases\namong 58",
        "findings": ["ACL injury", "MCL injury", "Medial meniscus tear", "Lateral meniscus tear", "Medial osteoarthritis",
                     "Lateral osteoarthritis", "Osteoarthritis behind the kneecap", "Effusion", "Synovitis", "Baker's cyst",
                     "Bone contusion", "Fracture"],
        "ori_title": "Files come in any orientation; the model always sees a knee the same way",
        "ori_note": "Synthetic images of a right and a left knee with the same two findings (wide and narrow stripes)",
        "right": "Right knee", "left": "Left knee", "raw": "as stored", "fixed": "as the model sees it",
        "planes": ["sagittal", "coronal", "axial"],
    },
    "ru": {
        "sub_title": "Свои модели дают 0,918. Всё, что выше, получено с публичными моделями других участников",
        "sub_note": "ROC-AUC, среднее по 12 находкам; 13 отправок за октябрь 2026. Процент: вес своих моделей в ансамбле",
        "own": "Только свои модели", "blend": "Свои + публичные модели", "public": "Публичный ноутбук",
        "names": ["v1, 10 эпох, 5 моделей", "v1 (10 эпох) + reader", "v1 (10 эпох) + публичные", "v1 (16 эпох) + reader",
                  "v1 (16 эпох) + публичные", "v2, 4 модели", "v2 ×4 + v1 + reader", "v2 ×4 + v1 + публичные",
                  "v2 ×6 + v1 + reader", "v2 ×6 + v1 + публичные", "v2 ×6 + S6 + reader", "v2 ×6 + Raptor + S6",
                  "форк, своей модели нет"],
        "public_part": "public, ~30% теста", "private_part": "private, ~70% теста, определяет место",
        "first": "1-е место,\nprivate {}",
        "fold_title": "И более долгое обучение, и вторая модель улучшили все пять фолдов",
        "fold_note": "ROC-AUC на отложенном фолде, метки из заключений; серое: отдельные фолды, синее: среднее",
        "variants": ["v1, 10 эпох", "v1, 16 эпох", "v2, 10 эпох"], "fold": "фолд {}", "mean": "среднее",
        "find_title": "Синовит: против заключений хорошо, против экспертов хуже всего",
        "find_note": "ROC-AUC по находкам, v2, среднее 5 фолдов. Линия: 95% интервал, экспертных исследований всего 58",
        "experts": "против экспертов", "reports": "против меток из заключений", "positive": "случаев\nиз 58",
        "findings": ["Передняя крестообразная связка", "Внутренняя боковая связка", "Внутренний мениск", "Наружный мениск",
                     "Артроз внутреннего отдела", "Артроз наружного отдела", "Артроз за надколенником", "Выпот", "Синовит",
                     "Киста Бейкера", "Ушиб кости", "Перелом"],
        "ori_title": "Файлы приходят в любой ориентации, а модель всегда видит колено одинаково",
        "ori_note": "Синтетические снимки правого и левого колена с одними и теми же находками: широкие и узкие полосы",
        "right": "Правое колено", "left": "Левое колено", "raw": "в файле", "fixed": "на входе модели",
        "planes": ["сагиттальная", "корональная", "аксиальная"],
    },
}


def title(fig: plt.Figure, head: str, note: str, left: float = 0.01) -> None:
    """Conclusion on the first line, what is plotted on the second."""
    height = fig.get_figheight()
    fig.text(left, 1 - 0.12 / height, head, fontsize=12.5, fontweight="semibold", va="top")
    fig.text(left, 1 - 0.40 / height, note, fontsize=9.5, color=MUTED, va="top")


def save(fig: plt.Figure, name: str, lang: str) -> None:
    """Write reports/figures/NAME.png or NAME_ru.png."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}{'_ru' if lang == 'ru' else ''}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    log.info("wrote %s", path.relative_to(ROOT))


def submissions(lang: str) -> None:
    """Public and private score of the 13 submissions, grouped by whose models are inside."""
    text = TEXT[lang]
    table = pd.read_csv(METRICS / "submissions.csv").assign(name=text["names"])
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    fig.subplots_adjust(left=0.36, right=0.965, top=0.80, bottom=0.075)
    y, ticks = 0.0, []
    for kind in ("own", "blend", "public"):
        color = ACCENT if kind == "own" else OTHER
        ax.text(-0.58, y, text[kind], transform=ax.get_yaxis_transform(), fontweight="semibold", va="center")
        y -= 0.95
        for row in table[table["kind"] == kind].sort_values("private_auc").itertuples():
            ax.plot([row.private_auc, row.public_auc], [y, y], color=color, lw=2, alpha=0.45, zorder=2)
            ax.plot(row.public_auc, y, "o", ms=7.5, mfc=SURFACE, mec=color, mew=1.6, zorder=3)
            ax.plot(row.private_auc, y, "o", ms=9, mfc=color, mec=SURFACE, mew=1.5, zorder=4)
            ax.text(row.private_auc - 0.0014, y, number(row.private_auc, 3, lang), ha="right", va="center", fontsize=9.5,
                    fontweight="semibold" if kind == "own" else "normal")
            ticks.append((y, row.name))
            if kind == "blend":
                ax.text(-0.015, y, f"{row.own_share:.0%}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                        color=MUTED, fontsize=9.5)
            y -= 0.8
        y -= 0.25
    ax.axvline(FIRST_PLACE, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.text(FIRST_PLACE + 0.0008, 0.15, text["first"].format(number(FIRST_PLACE, 3, lang)), color=MUTED, fontsize=9,
            va="center")
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.set_xlim(0.893, 0.9695)
    ax.set_ylim(y + 0.3, 0.6)
    ax.set_xticks(np.arange(0.90, 0.961, 0.01))
    ax.xaxis.set_major_formatter(lambda v, _: number(v, 2, lang))
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", pad=38)  # room for the column with the share of own models
    ax.spines[:].set_visible(False)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=9, mfc=MUTED, mec=SURFACE, label=text["private_part"]),
               plt.Line2D([], [], ls="", marker="o", ms=7.5, mfc=SURFACE, mec=MUTED, mew=1.6, label=text["public_part"])]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.888), ncol=2, frameon=False, fontsize=9.5,
               handletextpad=0.2, columnspacing=1.6, labelcolor=INK)
    title(fig, text["sub_title"], text["sub_note"])
    save(fig, "submissions", lang)


def folds(lang: str) -> None:
    """The same five folds under the three training variants."""
    text = TEXT[lang]
    scores = np.array([fold_scores(model, epochs) for model, epochs in MODELS])  # [variant, fold]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    fig.subplots_adjust(left=0.075, right=0.86, top=0.80, bottom=0.10)
    x = np.arange(len(scores))
    for f in range(scores.shape[1]):
        ax.plot(x, scores[:, f], color=OTHER, lw=1.6, marker="o", ms=6, mec=SURFACE, mew=1.2, zorder=2)
    lowest = int(scores[-1].argmin())
    ax.text(x[-1] + 0.06, scores[-1, lowest], text["fold"].format(lowest), color=MUTED, va="center", fontsize=9.5)
    mean = scores.mean(axis=1)
    ax.plot(x, mean, color=ACCENT, lw=2.4, marker="o", ms=9, mec=SURFACE, mew=1.6, zorder=4)
    for i, value in enumerate(mean[:-1]):
        ax.annotate(number(value, 3, lang), (x[i], value), xytext=(0, -17), textcoords="offset points", ha="center",
                    fontweight="semibold", zorder=5)
    ax.text(x[-1] + 0.06, mean[-1], f"{number(mean[-1], 3, lang)} {text['mean']}", va="center", fontweight="semibold")
    ax.set_xticks(x, text["variants"])
    ax.set_xlim(-0.25, x[-1] + 0.25)
    ax.set_ylim(0.808, 0.892)
    ax.yaxis.set_major_formatter(lambda v, _: number(v, 2, lang))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelcolor=MUTED)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.spines[:].set_visible(False)
    title(fig, text["fold_title"], text["fold_note"], left=0.015)
    save(fig, "folds", lang)


def findings(lang: str) -> None:
    """Every finding against the labels of experts (with intervals) and against the labels from reports."""
    text = TEXT[lang]
    table = finding_scores()
    table["name"] = text["findings"]
    table = table.iloc[np.argsort([-row.value for row in table["gold"]])].reset_index(drop=True)
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    fig.subplots_adjust(left=0.31, right=0.90, top=0.78, bottom=0.07)
    ax.hlines(y, [g.low for g in table["gold"]], [g.high for g in table["gold"]], color=ACCENT, lw=2.4, alpha=0.45, zorder=2)
    reports = ax.scatter(table["val"], y, s=52, facecolor=SURFACE, edgecolor=OTHER, lw=1.8, zorder=3)
    experts = ax.scatter([g.value for g in table["gold"]], y, s=64, color=ACCENT, edgecolor=SURFACE, lw=1.2, zorder=4)
    for i, row in table.iterrows():
        ax.text(-0.02, i, row["name"], transform=ax.get_yaxis_transform(), ha="right", va="center")
        ax.text(1.085, i, str(row["positive"]), transform=ax.get_yaxis_transform(), ha="right", va="center", color=MUTED,
                fontsize=9.5)
    ax.text(1.085, -0.75, text["positive"], transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=MUTED,
            fontsize=8.5, linespacing=1.15)
    ax.set_ylim(len(table) - 0.4, -0.7)
    ax.set_xlim(0.62, 1.004)
    ax.set_xticks(np.arange(0.65, 1.001, 0.05))
    ax.xaxis.set_major_formatter(lambda v, _: number(v, 2, lang))
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.legend([experts, reports], [text["experts"], text["reports"]], loc="upper left", bbox_to_anchor=(0.0, 0.900), ncol=2,
               frameon=False, fontsize=9.5, handletextpad=0.4, columnspacing=2.0)
    title(fig, text["find_title"], text["find_note"], left=0.015)
    save(fig, "findings", lang)


def orientation(lang: str, seed: int = 1) -> None:
    """Centre slices of a synthetic right and left knee: as stored in the files and after canonicalisation."""
    text = TEXT[lang]
    rng = np.random.default_rng(seed)
    findings = np.array([name in ("Medial OA", "Baker's") for name in LABELS], dtype=int)
    fig, axes = plt.subplots(2, 6, figsize=(9.2, 4.1))
    fig.subplots_adjust(left=0.115, right=0.995, top=0.735, bottom=0.015, wspace=0.05, hspace=0.05)
    with tempfile.TemporaryDirectory() as tmp:
        for row, side in enumerate(("R", "L")):
            for column, slot in enumerate(("SAG_FS", "COR_FS", "AX_FS")):
                folder = Path(tmp) / f"{side}_{slot}"
                folder.mkdir()
                demo_synthetic.write_series(folder, demo_synthetic.SERIES[slot], side, findings, rng,
                                            knee_synth.SYNTAXES[0], 15, 192, ("1.2.3", "1.2.3.4"))
                raw, meta = knee_pre.load_series(folder)
                fixed, meta = knee_pre.canonicalize(raw, meta, side)
                index = len(fixed) // 2 + (2 if slot == "SAG_FS" else 0)  # sagittal: a slice through the inner half
                same_raw = len(raw) - 1 - index if meta["reversed"] else index
                for part, picture in enumerate((raw[same_raw], fixed[index])):
                    ax = axes[row, column * 2 + part]
                    ax.imshow(picture, cmap="gray", vmin=0, vmax=1300)
                    ax.set_axis_off()
                    if row == 0:
                        ax.set_title(text["fixed"] if part else text["raw"], fontsize=9, color=INK if part else MUTED, pad=4,
                                     fontweight="semibold" if part else "normal")
    for column, plane in enumerate(text["planes"]):
        left, right = axes[0, column * 2].get_position(), axes[0, column * 2 + 1].get_position()
        fig.text((left.x0 + right.x1) / 2, right.y1 + 0.075, plane, ha="center", fontsize=10.5)
    for row, name in enumerate((text["right"], text["left"])):
        box = axes[row, 0].get_position()
        fig.text(0.01, (box.y0 + box.y1) / 2, name.replace(" ", "\n"), va="center", fontsize=10.5)
    title(fig, text["ori_title"], text["ori_note"])
    save(fig, "orientation", lang)


def main() -> None:
    """Draw all figures in both languages."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    for lang in TEXT:
        submissions(lang)
        folds(lang)
        findings(lang)
        orientation(lang)


if __name__ == "__main__":
    main()
