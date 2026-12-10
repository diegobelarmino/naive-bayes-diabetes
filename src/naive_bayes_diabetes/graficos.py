"""Figuras do relatório, geradas com Matplotlib em modo Agg."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .dados import ALVO
from .perfil import pares_frequentes

AZUL = "#2563eb"
VERMELHO = "#dc2626"
VERDE = "#16a34a"
CINZA = "#64748b"
AMARELO = "#d97706"


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def balanceamento(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    contagem = base[ALVO].value_counts().sort_index()
    fig, eixo = plt.subplots(figsize=(6.2, 3.8))
    barras = eixo.bar(
        ["Sem diabetes", "Com diabetes"],
        contagem.to_numpy(),
        color=[AZUL, VERMELHO],
        width=0.55,
    )
    for barra, valor in zip(barras, contagem.to_numpy(), strict=True):
        eixo.text(
            barra.get_x() + barra.get_width() / 2,
            valor + 8,
            f"{valor} ({valor / len(base):.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    eixo.set_ylim(0, contagem.max() * 1.18)
    eixo.set_ylabel("pacientes")
    eixo.set_title("Distribuição das classes")
    eixo.grid(axis="y", linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def distribuicoes(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(11, 3.8))
    for eixo, coluna, titulo in zip(
        eixos,
        ["glicemia", "pressao_arterial"],
        ["Glicemia", "Pressão arterial"],
        strict=True,
    ):
        sem = base.loc[base[ALVO] == 0, coluna]
        com = base.loc[base[ALVO] == 1, coluna]
        bins = np.arange(base[coluna].min(), base[coluna].max() + 2.5, 2.5)
        eixo.hist(sem, bins=bins, alpha=0.65, color=AZUL, label="Sem diabetes")
        eixo.hist(com, bins=bins, alpha=0.65, color=VERMELHO, label="Com diabetes")
        eixo.axvline(sem.mean(), color=AZUL, linestyle="--", linewidth=1.2)
        eixo.axvline(com.mean(), color=VERMELHO, linestyle="--", linewidth=1.2)
        eixo.set_title(f"{titulo} por classe")
        eixo.set_xlabel(titulo.lower())
        eixo.set_ylabel("pacientes")
        eixo.legend(frameon=False, fontsize=8)
        eixo.grid(axis="y", linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def dispersao(base: pd.DataFrame, modelo, limiar: float, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(7.2, 5.2))
    sem = base[base[ALVO] == 0]
    com = base[base[ALVO] == 1]
    eixo.scatter(
        sem["pressao_arterial"], sem["glicemia"], s=14, alpha=0.45, color=AZUL, label="Sem diabetes"
    )
    eixo.scatter(
        com["pressao_arterial"],
        com["glicemia"],
        s=14,
        alpha=0.45,
        color=VERMELHO,
        label="Com diabetes",
    )

    x = np.linspace(base["pressao_arterial"].min() - 5, base["pressao_arterial"].max() + 5, 200)
    y = np.linspace(base["glicemia"].min() - 5, base["glicemia"].max() + 5, 200)
    xx, yy = np.meshgrid(x, y)
    grade = pd.DataFrame({"glicemia": yy.ravel(), "pressao_arterial": xx.ravel()})
    prob = modelo.predict_proba(grade)[:, 1].reshape(xx.shape)
    eixo.contour(xx, yy, prob, levels=[limiar], colors=[CINZA], linewidths=1.8, linestyles="--")
    eixo.set_xlabel("pressão arterial")
    eixo.set_ylabel("glicemia")
    eixo.set_title(f"Separação das classes e fronteira em {limiar:.2f}")
    eixo.legend(frameon=False, fontsize=8, loc="lower right")
    return _salvar(fig, destino)


def pares_repetidos(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    tabela = pares_frequentes(base, n=12).iloc[::-1]
    rotulos = [
        f"{int(linha.glicemia)} / {int(linha.pressao_arterial)}" for linha in tabela.itertuples()
    ]
    negativos = tabela["linhas"] * (1 - tabela["taxa"])
    positivos = tabela["linhas"] * tabela["taxa"]

    fig, eixo = plt.subplots(figsize=(7.6, 5.0))
    eixo.barh(rotulos, negativos, color=AZUL, label="Sem diabetes")
    eixo.barh(rotulos, positivos, left=negativos, color=VERMELHO, label="Com diabetes")
    for posicao, linha in enumerate(tabela.itertuples()):
        eixo.text(
            linha.linhas + 0.4,
            posicao,
            f"{int(linha.linhas)}× · {linha.taxa:.0%}",
            va="center",
            fontsize=8,
            color=CINZA,
        )
    eixo.set_xlabel("linhas com a mesma medição")
    eixo.set_ylabel("glicemia / pressão")
    eixo.set_title("Medições mais repetidas e mistura de rótulos")
    eixo.set_xlim(0, tabela["linhas"].max() * 1.28)
    eixo.legend(frameon=False, fontsize=8, loc="lower right")
    return _salvar(fig, destino)


def curvas(y_real, probabilidade, destino: Path) -> Path:
    _estilo()
    fpr, tpr, _ = roc_curve(y_real, probabilidade)
    precisao, revocacao, _ = precision_recall_curve(y_real, probabilidade)
    auc = roc_auc_score(y_real, probabilidade)
    ap = average_precision_score(y_real, probabilidade)

    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.0))
    eixos[0].plot(fpr, tpr, color=AZUL, linewidth=2, label=f"AUC = {auc:.3f}")
    eixos[0].plot([0, 1], [0, 1], color=CINZA, linestyle="--", linewidth=1)
    eixos[0].set_xlabel("1 - especificidade")
    eixos[0].set_ylabel("sensibilidade")
    eixos[0].set_title("Curva ROC (out-of-fold)")
    eixos[0].legend(frameon=False, loc="lower right")
    eixos[0].grid(linestyle=":", alpha=0.5)

    eixos[1].plot(revocacao, precisao, color=VERMELHO, linewidth=2, label=f"AP = {ap:.3f}")
    eixos[1].axhline(0.5, color=CINZA, linestyle="--", linewidth=1, label="acaso")
    eixos[1].set_xlabel("sensibilidade")
    eixos[1].set_ylabel("precisão")
    eixos[1].set_title("Curva precisão-revocação (out-of-fold)")
    eixos[1].legend(frameon=False, loc="lower left")
    eixos[1].grid(linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def limiar(tabela: pd.DataFrame, escolhido: float, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(7.8, 4.4))
    eixo.plot(tabela["limiar"], tabela["sensibilidade"], color=VERMELHO, label="sensibilidade")
    eixo.plot(tabela["limiar"], tabela["especificidade"], color=AZUL, label="especificidade")
    eixo.plot(tabela["limiar"], tabela["precisao"], color=VERDE, label="precisão")
    eixo.axvline(0.5, color=CINZA, linestyle=":", linewidth=1.2, label="limiar 0,50")
    eixo.axvline(
        escolhido,
        color=AMARELO,
        linestyle="--",
        linewidth=1.4,
        label=f"limiar escolhido {escolhido:.2f}",
    )
    eixo.set_xlim(0, 1)
    eixo.set_ylim(0, 1.02)
    eixo.set_xlabel("limiar de decisão")
    eixo.set_ylabel("valor da métrica")
    eixo.set_title("Sensibilidade, especificidade e precisão por limiar")
    eixo.legend(frameon=False, fontsize=8, loc="lower left")
    eixo.grid(linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def matriz_confusao(y_real, probabilidade, limiar_escolhido: float, destino: Path) -> Path:
    _estilo()
    cm = confusion_matrix(y_real, (np.asarray(probabilidade) >= limiar_escolhido).astype(int))
    fig, eixo = plt.subplots(figsize=(5.4, 4.6))
    imagem = eixo.imshow(cm, cmap="Blues")
    fig.colorbar(imagem, ax=eixo, fraction=0.046, pad=0.04)
    nomes = ["sem diabetes", "com diabetes"]
    eixo.set_xticks([0, 1], nomes)
    eixo.set_yticks([0, 1], nomes)
    eixo.set_xlabel("previsto")
    eixo.set_ylabel("real")
    eixo.set_title(f"Matriz de confusão no limiar {limiar_escolhido:.2f}")
    limite = cm.max() * 0.55
    for i in range(2):
        for j in range(2):
            eixo.text(
                j,
                i,
                f"{cm[i, j]:,}".replace(",", "."),
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if cm[i, j] > limite else "#0f172a",
            )
    return _salvar(fig, destino)


def calibracao(y_real, probabilidade, destino: Path) -> Path:
    _estilo()
    fracao, media = calibration_curve(y_real, probabilidade, n_bins=6, strategy="quantile")
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.0))

    eixos[0].plot([0, 1], [0, 1], color=CINZA, linestyle="--", linewidth=1, label="ideal")
    eixos[0].plot(media, fracao, marker="o", color=AZUL, linewidth=2, label="GaussianNB")
    eixos[0].set_xlabel("probabilidade prevista")
    eixos[0].set_ylabel("frequência observada")
    eixos[0].set_title("Calibração (out-of-fold)")
    eixos[0].legend(frameon=False, loc="upper left")
    eixos[0].grid(linestyle=":", alpha=0.5)

    eixos[1].hist(
        np.asarray(probabilidade)[np.asarray(y_real) == 0],
        bins=20,
        alpha=0.6,
        color=AZUL,
        label="sem diabetes",
    )
    eixos[1].hist(
        np.asarray(probabilidade)[np.asarray(y_real) == 1],
        bins=20,
        alpha=0.6,
        color=VERMELHO,
        label="com diabetes",
    )
    eixos[1].set_xlabel("probabilidade prevista")
    eixos[1].set_ylabel("pacientes")
    eixos[1].set_title("Distribuição das probabilidades")
    eixos[1].legend(frameon=False, fontsize=8)
    eixos[1].grid(axis="y", linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def normalidade(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(2, 2, figsize=(10.4, 7.2))
    for linha, feature in enumerate(["glicemia", "pressao_arterial"]):
        for coluna, classe in enumerate((0, 1)):
            eixo = eixos[linha, coluna]
            valores = base.loc[base[ALVO] == classe, feature]
            stats.probplot(valores, dist="norm", plot=eixo)
            eixo.set_title(f"{feature} — {'com' if classe == 1 else 'sem'} diabetes")
            eixo.set_xlabel("quantis teóricos da normal")
            eixo.set_ylabel("valores observados")
            eixo.grid(linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def erros(base: pd.DataFrame, probabilidade, limiar: float, destino: Path) -> Path:
    _estilo()
    y = base[ALVO].to_numpy()
    previsto = (np.asarray(probabilidade) >= limiar).astype(int)
    condicoes = {
        "TN": (y == 0) & (previsto == 0),
        "FP": (y == 0) & (previsto == 1),
        "FN": (y == 1) & (previsto == 0),
        "TP": (y == 1) & (previsto == 1),
    }
    cores = {"TN": AZUL, "FP": AMARELO, "FN": VERMELHO, "TP": VERDE}
    rotulos = [f"{nome}\n{int(mascara.sum())}" for nome, mascara in condicoes.items()]

    fig, eixos = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for eixo, feature, titulo in zip(
        eixos,
        ["pressao_arterial", "glicemia"],
        ["Pressão arterial", "Glicemia"],
        strict=True,
    ):
        dados = [base.loc[mascara, feature] for mascara in condicoes.values()]
        caixas = eixo.boxplot(
            dados,
            tick_labels=rotulos,
            patch_artist=True,
            medianprops={"color": "#0f172a", "linewidth": 1.4},
        )
        for caixa, nome in zip(caixas["boxes"], condicoes, strict=True):
            caixa.set_facecolor(cores[nome])
            caixa.set_alpha(0.65)
        eixo.set_title(f"{titulo} por resultado no limiar {limiar:.2f}")
        eixo.set_ylabel(titulo.lower())
        eixo.grid(axis="y", linestyle=":", alpha=0.5)
    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    modelo,
    y_real,
    probabilidade,
    tabela: pd.DataFrame,
    limiar_escolhido: float,
    pasta: Path,
) -> dict[str, Path]:
    """Gera as oito figuras e devolve os caminhos por chave."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    return {
        "balanceamento": balanceamento(base, pasta / "balanceamento.png"),
        "distribuicoes": distribuicoes(base, pasta / "distribuicoes.png"),
        "normalidade": normalidade(base, pasta / "normalidade.png"),
        "dispersao": dispersao(base, modelo, limiar_escolhido, pasta / "dispersao.png"),
        "pares": pares_repetidos(base, pasta / "pares_repetidos.png"),
        "curvas": curvas(y_real, probabilidade, pasta / "curvas.png"),
        "limiar": limiar(tabela, limiar_escolhido, pasta / "limiar.png"),
        "matriz": matriz_confusao(
            y_real, probabilidade, limiar_escolhido, pasta / "matriz_confusao.png"
        ),
        "erros": erros(base, probabilidade, limiar_escolhido, pasta / "erros.png"),
        "calibracao": calibracao(y_real, probabilidade, pasta / "calibracao.png"),
    }
