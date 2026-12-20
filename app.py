"""
EduPredict - Student Performance Prediction (Streamlit UI)
Run:  streamlit run app.py
"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
FEATURES = ["average_grade", "study_hours", "attendance_rate"]
CLASSES = ["At Risk", "Average", "Good", "Excellent"]
COLORS = {"Excellent": "#10b981", "Good": "#3b82f6", "Average": "#f59e0b", "At Risk": "#ef4444"}
ICONS = {"Excellent": "🏆", "Good": "👍", "Average": "📘", "At Risk": "⚠️"}

# ------------------------------------------------------------------ i18n
T = {
    "en": {
        "title": "EduPredict",
        "subtitle": "Predict student performance with Machine Learning",
        "lang": "Language",
        "model": "Model",
        "logistic": "Logistic Regression",
        "tree": "Decision Tree",
        "tab_predict": "🎯 Predict",
        "tab_insights": "📊 Model Insights",
        "tab_history": "🕘 History",
        "tab_about": "ℹ️ About",
        "grade": "Average grade (%)",
        "hours": "Study hours per week",
        "attendance": "Attendance rate (%)",
        "name": "Student name (optional)",
        "predict": "Predict performance",
        "result": "Predicted level",
        "confidence": "Confidence",
        "probs": "Probability per level",
        "why": "Why this result?",
        "why_help": "How much each factor pushes the prediction (vs. an average student).",
        "recs": "Personalized recommendations",
        "levels": {"Excellent": "Excellent", "Good": "Good", "Average": "Average", "At Risk": "At Risk"},
        "feat": {"average_grade": "Grades", "study_hours": "Study hours", "attendance_rate": "Attendance"},
        "acc": "Accuracy", "f1": "Macro F1", "cv": "5-fold CV",
        "cm": "Confusion matrix", "imp": "Feature importance",
        "best": "Best model", "samples": "Training samples",
        "no_hist": "No predictions yet. Make one from the Predict tab.",
        "download": "Download CSV", "clear": "Clear history",
        "about_text": (
            "**How it works**\n\n"
            "1. Enter the student's grades, weekly study hours and attendance.\n"
            "2. The selected model (Logistic Regression or Decision Tree) analyses the data.\n"
            "3. You get the predicted level, confidence, explanation and tips.\n\n"
            "The models are trained on a synthetic dataset of 3,000 students. "
            "This is an educational project; do not use it for real academic decisions."
        ),
        "rec_att_low": "Attendance is low. Aim for at least 85% by attending all lectures and labs.",
        "rec_hours_low": "Study time is low. Try adding 1-2 focused hours per day with a fixed schedule.",
        "rec_grade_low": "Grades need attention. Review weak topics and ask the instructor for help.",
        "rec_good": "Great work! Keep your routine and help peers to reinforce your knowledge.",
        "rec_mid": "You are close to the next level. Improve the weakest factor above to move up.",
        "time": "Time", "student": "Student",
    },
    "ar": {
        "title": "EduPredict",
        "subtitle": "تنبؤ بأداء الطلاب باستخدام تعلّم الآلة",
        "lang": "اللغة",
        "model": "النموذج",
        "logistic": "الانحدار اللوجستي",
        "tree": "شجرة القرار",
        "tab_predict": "🎯 التنبؤ",
        "tab_insights": "📊 تحليل النموذج",
        "tab_history": "🕘 السجل",
        "tab_about": "ℹ️ عن المشروع",
        "grade": "متوسط الدرجات (%)",
        "hours": "ساعات المذاكرة أسبوعيًا",
        "attendance": "نسبة الحضور (%)",
        "name": "اسم الطالب (اختياري)",
        "predict": "توقّع الأداء",
        "result": "المستوى المتوقع",
        "confidence": "نسبة الثقة",
        "probs": "احتمال كل مستوى",
        "why": "ليه الناتج ده؟",
        "why_help": "تأثير كل عامل على التوقع مقارنةً بالطالب المتوسط.",
        "recs": "نصائح مخصصة",
        "levels": {"Excellent": "ممتاز", "Good": "جيد", "Average": "متوسط", "At Risk": "معرّض للخطر"},
        "feat": {"average_grade": "الدرجات", "study_hours": "ساعات المذاكرة", "attendance_rate": "الحضور"},
        "acc": "الدقة", "f1": "F1 الكلي", "cv": "تحقق تقاطعي (5)",
        "cm": "مصفوفة الالتباس", "imp": "أهمية العوامل",
        "best": "أفضل نموذج", "samples": "عدد العينات",
        "no_hist": "لا توجد توقعات بعد. جرّب تبويب التنبؤ.",
        "download": "تحميل CSV", "clear": "مسح السجل",
        "about_text": (
            "**طريقة العمل**\n\n"
            "1. أدخل درجات الطالب وساعات المذاكرة ونسبة الحضور.\n"
            "2. يحلل النموذج المختار (انحدار لوجستي أو شجرة قرار) البيانات.\n"
            "3. تحصل على المستوى المتوقع ونسبة الثقة والتفسير والنصائح.\n\n"
            "النماذج متدربة على بيانات اصطناعية لـ 3000 طالب. "
            "المشروع تعليمي ولا يُستخدم لاتخاذ قرارات أكاديمية حقيقية."
        ),
        "rec_att_low": "نسبة الحضور منخفضة. حاول توصل لـ 85% على الأقل بحضور المحاضرات والمعامل.",
        "rec_hours_low": "وقت المذاكرة قليل. زوّد ساعة أو اتنين مركّزين يوميًا بجدول ثابت.",
        "rec_grade_low": "الدرجات محتاجة اهتمام. راجع النقاط الضعيفة واسأل المحاضر.",
        "rec_good": "شغل ممتاز! حافظ على روتينك وساعد زمايلك عشان تثبّت معلوماتك.",
        "rec_mid": "انت قريب من المستوى الأعلى. حسّن أضعف عامل فوق عشان تتقدم.",
        "time": "الوقت", "student": "الطالب",
    },
}

# ------------------------------------------------------------------ page setup
st.set_page_config(page_title="EduPredict", page_icon="🎓", layout="wide")


def inject_css(rtl: bool, dark: bool):
    direction = "rtl" if rtl else "ltr"
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Inter:wght@400;600;700&display=swap');
        html, body, [class*="css"], .stApp {{ font-family: 'Cairo','Inter',sans-serif; }}
        .stApp {{ direction: {direction}; }}
        .block-container {{ padding-top: 2rem; max-width: 1150px; }}
        .hero {{
            background: linear-gradient(135deg,#6366f1 0%,#8b5cf6 55%,#a855f7 100%);
            color:#fff; padding: 1.8rem 2rem; border-radius: 22px; margin-bottom: 1.2rem;
            box-shadow: 0 12px 30px rgba(99,102,241,.35);
        }}
        .hero h1 {{ margin:0; font-size:2.2rem; font-weight:700; color:#fff; }}
        .hero p {{ margin:.3rem 0 0; opacity:.92; font-size:1.05rem; }}
        .card {{
            border-radius: 20px; padding: 1.2rem 1.4rem;
            background: {"#1e1e2e" if dark else "#ffffff"};
            border: 1px solid {"#2e2e44" if dark else "#e5e7eb"};
            box-shadow: 0 4px 18px rgba(0,0,0,.06);
        }}
        .badge {{
            display:inline-block; padding:.5rem 1.4rem; border-radius:999px;
            color:#fff; font-weight:700; font-size:1.6rem;
        }}
        .rec {{
            border-radius:14px; padding:.8rem 1rem; margin:.5rem 0;
            background: {"#27273a" if dark else "#f5f3ff"};
            border-inline-start: 5px solid #8b5cf6;
        }}
        div.stButton > button {{
            width:100%; border-radius:14px; padding:.7rem 1rem; font-weight:700; font-size:1.05rem;
            background: linear-gradient(135deg,#6366f1,#8b5cf6); color:#fff; border:none;
        }}
        div.stButton > button:hover {{ filter:brightness(1.08); color:#fff; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ model loading
@st.cache_resource(show_spinner="Training models for the first time...")
def load_artifacts():
    if not (MODELS_DIR / "models.joblib").exists():
        subprocess.run([sys.executable, str(BASE / "train_model.py")], check=True)
    models = joblib.load(MODELS_DIR / "models.joblib")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text())
    data = pd.read_csv(MODELS_DIR / "dataset.csv")
    return models, metrics, data


def predict(model, x: pd.DataFrame):
    proba = model.predict_proba(x)[0]
    classes = list(model.classes_)
    idx = int(np.argmax(proba))
    return classes[idx], float(proba[idx]), dict(zip(classes, proba.tolist()))


def contributions(model, x: pd.DataFrame, means: pd.Series, label: str):
    """Model-agnostic: drop in P(label) when a feature is replaced by the dataset mean."""
    base = model.predict_proba(x)[0][list(model.classes_).index(label)]
    out = {}
    for f in FEATURES:
        x2 = x.copy()
        x2[f] = means[f]
        p = model.predict_proba(x2)[0][list(model.classes_).index(label)]
        out[f] = base - p
    return out


def recommendations(t, g, h, a, label):
    recs = []
    if a < 75:
        recs.append(t["rec_att_low"])
    if h < 8:
        recs.append(t["rec_hours_low"])
    if g < 60:
        recs.append(t["rec_grade_low"])
    if label in ("Excellent", "Good") and not recs:
        recs.append(t["rec_good"])
    if label in ("Average", "Good") and not recs:
        recs.append(t["rec_mid"])
    if not recs:
        recs.append(t["rec_mid"])
    return recs


# ------------------------------------------------------------------ charts
def gauge(value, color, title):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            number={"suffix": "%", "font": {"size": 38}},
            title={"text": title, "font": {"size": 16}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}, "bgcolor": "rgba(0,0,0,0.05)"},
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def bar_chart(labels, values, colors, horizontal=False, fmt="{:.0%}"):
    fig = go.Figure(
        go.Bar(
            x=values if horizontal else labels,
            y=labels if horizontal else values,
            orientation="h" if horizontal else "v",
            marker_color=colors,
            text=[fmt.format(v) for v in values],
            textposition="auto",
        )
    )
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)")
    return fig


def heatmap(cm, labels):
    fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale="Purples", text=cm,
                               texttemplate="%{text}", showscale=False))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed",
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ------------------------------------------------------------------ main
def main():
    models, metrics, data = load_artifacts()
    means = data[FEATURES].mean()

    with st.sidebar:
        st.markdown("### ⚙️")
        lang_choice = st.radio("Language / اللغة", ["العربية", "English"], horizontal=True)
        lang = "ar" if lang_choice == "العربية" else "en"
        t = T[lang]
        dark = st.toggle("🌙 Dark", value=False, help="Match your Streamlit theme (Settings → Theme)")
        model_key = st.radio(t["model"], ["logistic", "tree"], format_func=lambda k: t[k])
        st.divider()
        st.caption(f"{t['best']}: **{t[metrics['best_model']]}**")
        st.caption(f"{t['samples']}: **{metrics['n_samples']:,}**")

    inject_css(lang == "ar", dark)
    st.markdown(
        f'<div class="hero"><h1>🎓 {t["title"]}</h1><p>{t["subtitle"]}</p></div>',
        unsafe_allow_html=True,
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    tab_p, tab_i, tab_h, tab_a = st.tabs([t["tab_predict"], t["tab_insights"], t["tab_history"], t["tab_about"]])

    # ---------------- Predict
    with tab_p:
        left, right = st.columns([1, 1.25], gap="large")
        with left:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            name = st.text_input(t["name"])
            g = st.slider(t["grade"], 0, 100, 70)
            h = st.slider(t["hours"], 0, 60, 12)
            a = st.slider(t["attendance"], 0, 100, 85)
            go_btn = st.button(t["predict"])
            st.markdown("</div>", unsafe_allow_html=True)

        if go_btn:
            x = pd.DataFrame([[g, h, a]], columns=FEATURES)
            model = models[model_key]
            label, conf, probs = predict(model, x)
            contrib = contributions(model, x, means, label)
            st.session_state.last = dict(label=label, conf=conf, probs=probs, contrib=contrib, g=g, h=h, a=a)
            st.session_state.history.append(
                {
                    t["time"]: datetime.now().strftime("%Y-%m-%d %H:%M"),
                    t["student"]: name or "-",
                    "grade": g, "hours": h, "attendance": a,
                    "model": t[model_key], "prediction": label, "confidence": round(conf, 3),
                }
            )

        with right:
            res = st.session_state.get("last")
            if not res:
                st.info("👈 " + t["predict"])
            else:
                label = res["label"]
                st.markdown(
                    f'<div class="card" style="text-align:center">'
                    f'<div style="opacity:.7">{t["result"]}</div>'
                    f'<span class="badge" style="background:{COLORS[label]}">{ICONS[label]} {t["levels"][label]}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(gauge(res["conf"], COLORS[label], t["confidence"]), width="stretch")

        res = st.session_state.get("last")
        if res:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.subheader(t["probs"])
                order = CLASSES[::-1]
                st.plotly_chart(
                    bar_chart([t["levels"][c] for c in order], [res["probs"].get(c, 0) for c in order],
                              [COLORS[c] for c in order]),
                    width="stretch",
                )
            with c2:
                st.subheader(t["why"])
                st.caption(t["why_help"])
                items = sorted(res["contrib"].items(), key=lambda kv: kv[1])
                st.plotly_chart(
                    bar_chart([t["feat"][k] for k, _ in items], [v for _, v in items],
                              ["#10b981" if v >= 0 else "#ef4444" for _, v in items],
                              horizontal=True, fmt="{:+.0%}"),
                    width="stretch",
                )
            st.subheader("💡 " + t["recs"])
            for r in recommendations(t, res["g"], res["h"], res["a"], res["label"]):
                st.markdown(f'<div class="rec">{r}</div>', unsafe_allow_html=True)

    # ---------------- Insights
    with tab_i:
        c1, c2 = st.columns(2, gap="large")
        for col, key in ((c1, "logistic"), (c2, "tree")):
            m = metrics[key]
            with col:
                st.subheader(t[key] + (" ⭐" if metrics["best_model"] == key else ""))
                k1, k2, k3 = st.columns(3)
                k1.metric(t["acc"], f"{m['accuracy']:.1%}")
                k2.metric(t["f1"], f"{m['f1_macro']:.1%}")
                k3.metric(t["cv"], f"{m['cv_mean']:.1%}")
                st.caption(t["cm"])
                st.plotly_chart(heatmap(m["confusion_matrix"], [t["levels"][c] for c in CLASSES]),
                                width="stretch", key=f"cm_{key}")
        st.subheader(t["imp"])
        imp = pd.DataFrame(metrics["importance"]).rename(index=t["feat"], columns={"logistic": t["logistic"], "tree": t["tree"]})
        fig = go.Figure()
        for col, color in zip(imp.columns, ["#6366f1", "#10b981"]):
            fig.add_bar(name=col, x=imp.index, y=imp[col], marker_color=color)
        fig.update_layout(barmode="group", height=320, paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    # ---------------- History
    with tab_h:
        if not st.session_state.history:
            st.info(t["no_hist"])
        else:
            df = pd.DataFrame(st.session_state.history)
            st.dataframe(df, width="stretch", hide_index=True)
            b1, b2 = st.columns(2)
            b1.download_button(t["download"], df.to_csv(index=False).encode("utf-8-sig"),
                               "predictions.csv", "text/csv")
            if b2.button(t["clear"]):
                st.session_state.history = []
                st.session_state.pop("last", None)
                st.rerun()

    # ---------------- About
    with tab_a:
        st.markdown(t["about_text"])


main()
