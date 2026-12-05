import pandas as pd
import plotly.express as px


distances = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

def plot_gemma():
    scores = [
            0.0,
            0.7833333333333333,
            0.8472222222222223,
            0.7333333333333334,
            0.7333333333333334,
            0.7333333333333334,
            0.7333333333333334,
            0.7333333333333334,
            0.7333333333333334,
        ]
    avg_recalls = [0.0, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    avg_precisions = [
                0.0,
                0.75,
                0.5416666666666667,
                0.2,
                0.2,
                0.2,
                0.2,
                0.2,
                0.2,
            ]
    avg_mrrs = [0.0, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    df = pd.DataFrame({
        "Distance Max": distances,
        "Score": scores,
        "Average Recall":   avg_recalls,
        "Average Precision": avg_precisions,
        "Average MRR": avg_mrrs,
    })

    fig = px.line(
        df,
        x="Distance Max",
        y=["Score", "Average Recall", "Average Precision", "Average MRR"],
        markers=True,
        labels={"value": "Valeur", "variable": "Métrique"},
        template="plotly_white",
    )

    # Titre et sous-titre détaillé (compatible Plotly >= 5.24)
    fig.update_layout(
        title={
            "text": "Évaluation des performances — Modèle d'embedding Gemma",
            "subtitle": {
                "text": (
                    "Le Score correspond à la moyenne du Recall, de la"
                    " Precision et du MRR (meilleur score : 0.847 à Distance"
                    " Max = 0.3)"
                )
            },
        },
        hovermode="x unified",
    )

    # Ligne verticale pour repérer visuellement le seuil optimal de 0.3
    fig.add_vline(
        x=0.3,
        line_dash="dash",
        line_color="green",
        annotation_text="Meilleur score (0.847)",
        annotation_position="top right",
    )

    fig.show()


def plot_baai():
    scores = [0.0, 0.0, 0.20000000000000004, 0.7777777777777777, 0.9611111111111111, 0.7688888888888888, 0.7333333333333334, 0.7333333333333334, 0.7333333333333334]
    avg_recalls = [0.0, 0.0, 0.2, 0.7333333333333333, 1.0, 1.0, 1.0, 1.0, 1.0]
    avg_precisions = [0.0, 0.0, 0.2, 0.8, 0.8833333333333334, 0.30666666666666664, 0.2, 0.2, 0.2]
    avg_mrrs = [0.0, 0.0, 0.2, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0]
    df = pd.DataFrame({
        "Distance Max": distances,
        "Score": scores,
        "Average Recall":   avg_recalls,
        "Average Precision": avg_precisions,
        "Average MRR": avg_mrrs,
    })

    fig = px.line(
        df,
        x="Distance Max",
        y=["Score", "Average Recall", "Average Precision", "Average MRR"],
        markers=True,
        labels={"value": "Valeur", "variable": "Métrique"},
        template="plotly_white",
    )

    # Titre et sous-titre détaillé (compatible Plotly >= 5.24)
    fig.update_layout(
        title={
            "text": "Évaluation des performances — Modèle d'embedding Baai",
            "subtitle": {
                "text": (
                    "Le Score correspond à la moyenne du Recall, de la"
                    " Precision et du MRR (meilleur score : 0.961 à Distance"
                    " Max = 0.5)"
                )
            },
        },
        hovermode="x unified",
    )

    # Ligne verticale pour repérer visuellement le seuil optimal de 0.5
    fig.add_vline(
        x=0.5,
        line_dash="dash",
        line_color="green",
        annotation_text="Meilleur score (0.961)",
        annotation_position="top right",
    )

    fig.show()


def plot_qwen():
    scores = [0.0, 0.15555555555555556, 0.37777777777777777, 0.7277777777777779, 0.9277777777777777, 0.8822222222222221, 0.7688888888888888, 0.7333333333333334, 0.7333333333333334]
    avg_recalls = [0.0, 0.06666666666666667, 0.3333333333333333, 0.7, 0.9, 1.0, 1.0, 1.0, 1.0]
    avg_precisions = [0.0, 0.2, 0.4, 0.6833333333333333, 0.8833333333333334, 0.6466666666666667, 0.30666666666666664, 0.2, 0.2]
    avg_mrrs = [0.0, 0.2, 0.4, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0]
    df = pd.DataFrame({
        "Distance Max": distances,
        "Score": scores,
        "Average Recall":   avg_recalls,
        "Average Precision": avg_precisions,
        "Average MRR": avg_mrrs,
    })

    fig = px.line(
        df,
        x="Distance Max",
        y=["Score", "Average Recall", "Average Precision", "Average MRR"],
        markers=True,
        labels={"value": "Valeur", "variable": "Métrique"},
        template="plotly_white",
    )

    # Titre et sous-titre détaillé (compatible Plotly >= 5.24)
    fig.update_layout(
        title={
            "text": "Évaluation des performances — Modèle d'embedding Qwen",
            "subtitle": {
                "text": (
                    "Le Score correspond à la moyenne du Recall, de la"
                    " Precision et du MRR (meilleur score : 0.927 à Distance"
                    " Max = 0.5)"
                )
            },
        },
        hovermode="x unified",
    )

    # Ligne verticale pour repérer visuellement le seuil optimal de 0.5
    fig.add_vline(
        x=0.5,
        line_dash="dash",
        line_color="green",
        annotation_text="Meilleur score (0.927)",
        annotation_position="top right",
    )

    fig.show()

if __name__ == "__main__":
    plot_gemma()
    plot_baai()
    plot_qwen()
