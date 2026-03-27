"""
日本地価予測シミュレーター
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import plotly.express as px

# ────────────────────────────────────────────────
#  ページ設定
# ────────────────────────────────────────────────
st.set_page_config(
    page_title="日本地価予測シミュレーター",
    page_icon="🏠",
    layout="wide",
)

# ────────────────────────────────────────────────
#  グローバル CSS（ダークモダンテーマ）
# ────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── ベース背景 ── */
    .stApp {
        background: linear-gradient(160deg, #080f1a 0%, #0d1b2e 55%, #091422 100%);
    }

    /* ── メインコンテンツ ── */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .stApp, .stApp p, .stApp li, .stApp label,
    .stApp div, .stApp span {
        color: #c9d6e8;
    }

    /* ── タイトル ── */
    h1 { color: #e8f0ff !important; font-weight: 700; letter-spacing: -0.5px; }
    h2, h3 { color: #a8c4f0 !important; }

    /* ── サイドバー ── */
    section[data-testid="stSidebar"] {
        background: rgba(10, 20, 40, 0.92) !important;
        border-right: 1px solid rgba(80, 140, 255, 0.14) !important;
    }
    section[data-testid="stSidebar"] * { color: #b8cce4 !important; }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] header { color: #dde8f8 !important; }

    /* ── セレクトボックス ── */
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(80,140,255,0.25) !important;
        border-radius: 10px !important;
        color: #c9d6e8 !important;
        cursor: pointer !important;
    }
    .stSelectbox > div > div * {
        cursor: pointer !important;
    }
    /* ドロップダウンリスト内の各オプション */
    [data-baseweb="select"] * {
        cursor: pointer !important;
    }
    [data-baseweb="popover"] li,
    [data-baseweb="menu"] li,
    [role="option"] {
        cursor: pointer !important;
    }

    /* ── 数値入力 ── */
    .stNumberInput input {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(80,140,255,0.25) !important;
        border-radius: 10px !important;
        color: #000000 !important;
    }

    /* ── スライダー ── */
    .stSlider [data-baseweb="slider"] div[role="slider"] {
        background: #4f8ef7 !important;
        border-color: #4f8ef7 !important;
    }
    .stSlider [data-baseweb="slider"] [data-testid="stTickBarMin"],
    .stSlider [data-baseweb="slider"] [data-testid="stTickBarMax"] {
        color: #6e8cba !important;
    }

    /* ── メトリクスカード ── */
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(80,140,255,0.18);
        border-radius: 14px;
        padding: 18px 22px !important;
        transition: box-shadow .2s;
    }
    [data-testid="stMetric"]:hover {
        box-shadow: 0 0 20px rgba(79,142,247,0.15);
    }
    [data-testid="stMetricLabel"] { color: #7fa4d4 !important; font-size: 0.82rem !important; }
    [data-testid="stMetricValue"] { color: #e2f0ff !important; font-weight: 700 !important; }
    [data-testid="stMetricDelta"] { color: #60d4a0 !important; }

    /* ── タブ ── */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255,255,255,0.03);
        border-radius: 10px 10px 0 0;
        gap: 4px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #7a9bbf !important;
        font-weight: 500;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(79,142,247,0.18) !important;
        color: #7ec8ff !important;
    }
    .stTabs [data-baseweb="tab-panel"] {
        background: rgba(255,255,255,0.025);
        border: 1px solid rgba(80,140,255,0.1);
        border-radius: 0 0 12px 12px;
        padding: 12px;
    }

    /* ── 区切り線 ── */
    hr { border-color: rgba(80,140,255,0.14) !important; margin: 1.4rem 0 !important; }

    /* ── キャプション ── */
    .stCaption, .stCaption * { color: #4e6a8a !important; }

    /* ── Plotly ツールバー ── */
    .modebar { background: transparent !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ────────────────────────────────────────────────
#  都道府県・市区町村データ
# ────────────────────────────────────────────────
PREFECTURE_DATA: dict[str, dict] = {
    "東京都": {
        "base": 920_000,
        "cities": {
            "千代田区": 2.00, "中央区": 1.75, "港区": 1.85,
            "新宿区": 1.40, "渋谷区": 1.55, "品川区": 1.20,
            "目黒区": 1.30, "世田谷区": 1.05, "杉並区": 0.95,
            "練馬区": 0.82, "足立区": 0.72, "葛飾区": 0.70,
        },
    },
    "神奈川県": {
        "base": 420_000,
        "cities": {
            "横浜市西区": 1.45, "横浜市中区": 1.35, "横浜市港北区": 1.15,
            "川崎市川崎区": 1.25, "川崎市中原区": 1.20,
            "藤沢市": 0.92, "横須賀市": 0.75, "相模原市": 0.78,
        },
    },
    "埼玉県": {
        "base": 235_000,
        "cities": {
            "さいたま市大宮区": 1.25, "さいたま市浦和区": 1.18,
            "川口市": 1.05, "所沢市": 0.88,
            "越谷市": 0.82, "熊谷市": 0.68,
        },
    },
    "千葉県": {
        "base": 225_000,
        "cities": {
            "千葉市中央区": 1.12, "市川市": 1.05,
            "船橋市": 0.98, "浦安市": 1.15,
            "松戸市": 0.88, "柏市": 0.85,
        },
    },
    "大阪府": {
        "base": 360_000,
        "cities": {
            "大阪市中央区": 1.65, "大阪市北区": 1.50, "大阪市浪速区": 1.25,
            "大阪市西区": 1.35, "大阪市天王寺区": 1.15,
            "豊中市": 0.85, "吹田市": 0.80, "堺市": 0.65,
        },
    },
    "京都府": {
        "base": 305_000,
        "cities": {
            "京都市中京区": 1.55, "京都市東山区": 1.45,
            "京都市下京区": 1.35, "京都市左京区": 1.15,
            "宇治市": 0.76, "亀岡市": 0.62,
        },
    },
    "兵庫県": {
        "base": 255_000,
        "cities": {
            "神戸市中央区": 1.35, "神戸市灘区": 1.12,
            "西宮市": 1.15, "尼崎市": 0.92,
            "姫路市": 0.76, "明石市": 0.82,
        },
    },
    "愛知県": {
        "base": 285_000,
        "cities": {
            "名古屋市中区": 1.55, "名古屋市東区": 1.35,
            "名古屋市千種区": 1.22, "名古屋市守山区": 0.90,
            "豊田市": 0.82, "岡崎市": 0.76,
            "一宮市": 0.70, "刈谷市": 0.88,
        },
    },
    "福岡県": {
        "base": 255_000,
        "cities": {
            "福岡市中央区": 1.52, "福岡市博多区": 1.42,
            "福岡市早良区": 1.12, "福岡市東区": 1.02,
            "北九州市小倉北区": 0.82, "久留米市": 0.70,
            "春日市": 0.88, "大野城市": 0.84,
        },
    },
    "北海道": {
        "base": 155_000,
        "cities": {
            "札幌市中央区": 1.42, "札幌市豊平区": 1.02,
            "旭川市": 0.70, "函館市": 0.65,
            "釧路市": 0.58, "帯広市": 0.63,
        },
    },
    "宮城県": {
        "base": 162_000,
        "cities": {
            "仙台市青葉区": 1.42, "仙台市宮城野区": 1.12,
            "仙台市泉区": 1.02, "石巻市": 0.64,
            "大崎市": 0.58,
        },
    },
    "広島県": {
        "base": 182_000,
        "cities": {
            "広島市中区": 1.42, "広島市南区": 1.12,
            "広島市安佐南区": 0.92, "呉市": 0.68,
            "福山市": 0.76,
        },
    },
    "沖縄県": {
        "base": 205_000,
        "cities": {
            "那覇市": 1.32, "浦添市": 1.12,
            "宜野湾市": 1.02, "沖縄市": 0.90,
            "名護市": 0.76,
        },
    },
}

# ────────────────────────────────────────────────
#  Plotly 共通レイアウト（ダークテーマ）
# ────────────────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.025)",
    font_color="#94afc8",
    title_font_color="#a8c4f0",
    title_font_size=15,
    margin=dict(l=10, r=10, t=48, b=10),
    xaxis=dict(
        gridcolor="rgba(80,140,255,0.08)",
        linecolor="rgba(80,140,255,0.2)",
        tickcolor="#3a5070",
        color="#7a9bbf",
    ),
    yaxis=dict(
        gridcolor="rgba(80,140,255,0.08)",
        linecolor="rgba(80,140,255,0.2)",
        tickcolor="#3a5070",
        color="#7a9bbf",
        tickformat=",",
    ),
    hoverlabel=dict(
        bgcolor="#0d1f38",
        bordercolor="#4f8ef7",
        font_color="#d0e4ff",
    ),
)


# ────────────────────────────────────────────────
#  データ生成 & モデル学習（起動時1回のみ）
# ────────────────────────────────────────────────
@st.cache_resource(show_spinner="モデルを準備中...")
def build_model_and_data():
    rng = np.random.default_rng(42)
    rows = []
    rows_per_pref = max(1, 1000 // len(PREFECTURE_DATA))

    for pref, info in PREFECTURE_DATA.items():
        base = info["base"]
        cities = info["cities"]
        city_names = list(cities.keys())

        for _ in range(rows_per_pref):
            city = rng.choice(city_names)
            city_mult = cities[city]
            age = int(rng.integers(0, 51))
            area = float(rng.uniform(20, 200))

            age_factor = max(0.60, 1.0 - age * 0.009)
            area_factor = max(0.80, 1.0 - (area - 20) * 0.0008)
            noise = float(np.clip(rng.normal(1.0, 0.11), 0.70, 1.40))

            price = base * city_mult * age_factor * area_factor * noise
            rows.append({
                "都道府県": pref,
                "市区町村": city,
                "築年数": age,
                "面積": round(area, 1),
                "単価": round(max(40_000.0, price), 0),
            })

    df = pd.DataFrame(rows)

    le_pref = LabelEncoder().fit(df["都道府県"])
    le_city = LabelEncoder().fit(df["市区町村"])

    df_enc = df.copy()
    df_enc["都道府県_enc"] = le_pref.transform(df["都道府県"])
    df_enc["市区町村_enc"] = le_city.transform(df["市区町村"])

    X = df_enc[["都道府県_enc", "市区町村_enc", "築年数", "面積"]]
    y = df_enc["単価"]

    rf = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    rf.fit(X, y)

    return rf, le_pref, le_city, df


model, le_pref, le_city, df = build_model_and_data()

# ────────────────────────────────────────────────
#  ヘッダー
# ────────────────────────────────────────────────
st.title("🏠 日本地価予測シミュレーター")
st.markdown(
    "<p style='color:#6e90b8; font-size:1.0rem; margin-top:-8px;'>"
    "都道府県・市区町村・築年数・面積から不動産の推定単価・推定総額をリアルタイムで算出します。"
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

# ────────────────────────────────────────────────
#  サイドバー
# ────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<h2 style='font-size:1.15rem; margin-bottom:4px;'>📋 物件情報を入力</h2>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr style='margin:8px 0 16px 0;'>", unsafe_allow_html=True)

    selected_pref = st.selectbox("都道府県", list(PREFECTURE_DATA.keys()), index=0)

    city_options = list(PREFECTURE_DATA[selected_pref]["cities"].keys())
    selected_city = st.selectbox("市区町村", city_options, index=0)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    age = st.slider("築年数（年）", min_value=0, max_value=50, value=10, step=1, format="%d年")
    area = st.number_input(
        "面積（㎡）", min_value=10.0, max_value=1_000.0, value=70.0, step=0.5, format="%.1f"
    )

# ────────────────────────────────────────────────
#  予測
# ────────────────────────────────────────────────
pref_enc = int(le_pref.transform([selected_pref])[0])
city_enc = int(le_city.transform([selected_city])[0])

X_pred = pd.DataFrame(
    [[pref_enc, city_enc, age, area]],
    columns=["都道府県_enc", "市区町村_enc", "築年数", "面積"],
)
price_per_sqm: float = float(model.predict(X_pred)[0])
total_price: float = price_per_sqm * area

# ────────────────────────────────────────────────
#  結果カード（メトリクス）
# ────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("推定合計価格", f"¥ {total_price:,.0f}", f"≈ {total_price / 10_000:.0f} 万円")
with col2:
    st.metric("1㎡あたり単価", f"¥ {price_per_sqm:,.0f} / ㎡")
with col3:
    st.metric("対象物件", f"{selected_pref}  {selected_city}", f"築{age}年  /  {area:.1f}㎡")

# 大型価格バナー
st.markdown(
    f"""
    <div style="
        background: linear-gradient(135deg,
            rgba(30, 64, 140, 0.55) 0%,
            rgba(60, 30, 120, 0.45) 100%);
        border: 1px solid rgba(100, 160, 255, 0.28);
        border-radius: 18px;
        padding: 36px 40px;
        text-align: center;
        margin: 22px 0 8px 0;
        box-shadow: 0 8px 40px rgba(20, 60, 180, 0.25),
                    inset 0 1px 0 rgba(255,255,255,0.06);
        backdrop-filter: blur(12px);
    ">
        <p style="
            font-size: 0.9rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: #7aaee0;
            margin: 0 0 10px 0;
        ">推定合計価格</p>
        <p style="
            font-size: 3.4rem;
            font-weight: 800;
            color: #e8f4ff;
            margin: 0 0 8px 0;
            letter-spacing: -1px;
            text-shadow: 0 0 30px rgba(100,180,255,0.35);
        ">¥ {total_price:,.0f}</p>
        <p style="
            font-size: 1.25rem;
            color: #60d4a0;
            margin: 0;
            font-weight: 600;
        ">約 {total_price / 10_000:.0f} 万円</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ────────────────────────────────────────────────
#  グラフ
# ────────────────────────────────────────────────
st.markdown(
    "<h3 style='margin-bottom:4px;'>📈 地価の傾向分析</h3>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    ["　都道府県別 平均単価　", "　市区町村別 単価　", "　築年数と単価の関係　"]
)

# ── タブ1 ───────────────────────────────────────
with tab1:
    pref_avg = (
        df.groupby("都道府県")["単価"]
        .mean()
        .reset_index()
        .rename(columns={"単価": "平均単価（円/㎡）"})
        .sort_values("平均単価（円/㎡）", ascending=False)
    )
    pref_avg["色"] = pref_avg["都道府県"].apply(
        lambda x: "選択中" if x == selected_pref else "その他"
    )

    fig1 = px.bar(
        pref_avg,
        x="都道府県",
        y="平均単価（円/㎡）",
        color="色",
        color_discrete_map={"選択中": "#4f8ef7", "その他": "#1e3a6e"},
        title="都道府県別 平均地価（1㎡あたり）",
        height=420,
    )
    fig1.update_layout(xaxis_tickangle=-45, showlegend=False, **CHART_LAYOUT)
    fig1.update_traces(hovertemplate="%{x}<br>¥%{y:,.0f}/㎡<extra></extra>")
    st.plotly_chart(fig1, use_container_width=True)

# ── タブ2 ───────────────────────────────────────
with tab2:
    city_avg = (
        df[df["都道府県"] == selected_pref]
        .groupby("市区町村")["単価"]
        .mean()
        .reset_index()
        .rename(columns={"単価": "平均単価（円/㎡）"})
        .sort_values("平均単価（円/㎡）", ascending=False)
    )
    city_avg["色"] = city_avg["市区町村"].apply(
        lambda x: "選択中" if x == selected_city else "その他"
    )

    fig2 = px.bar(
        city_avg,
        x="市区町村",
        y="平均単価（円/㎡）",
        color="色",
        color_discrete_map={"選択中": "#f05c7a", "その他": "#5c1e30"},
        title=f"{selected_pref} の市区町村別 平均地価",
        height=420,
    )
    fig2.update_layout(xaxis_tickangle=-30, showlegend=False, **CHART_LAYOUT)
    fig2.update_traces(hovertemplate="%{x}<br>¥%{y:,.0f}/㎡<extra></extra>")
    st.plotly_chart(fig2, use_container_width=True)

# ── タブ3 ───────────────────────────────────────
with tab3:
    age_df = (
        df[df["都道府県"] == selected_pref]
        .groupby("築年数")["単価"]
        .mean()
        .reset_index()
        .rename(columns={"単価": "平均単価（円/㎡）"})
    )

    fig3 = px.line(
        age_df,
        x="築年数",
        y="平均単価（円/㎡）",
        markers=True,
        title=f"{selected_pref}：築年数と平均地価の関係",
        labels={"築年数": "築年数（年）", "平均単価（円/㎡）": "平均単価（円/㎡）"},
        height=420,
    )
    fig3.add_vline(
        x=age,
        line_dash="dash",
        line_color="#4f8ef7",
        annotation_text=f"現在の築年数: {age}年",
        annotation_position="top right",
        annotation_font_color="#7ec8ff",
    )
    fig3.update_layout(**CHART_LAYOUT)
    fig3.update_traces(
        hovertemplate="築%{x}年<br>¥%{y:,.0f}/㎡<extra></extra>",
        line=dict(color="#4fc3f7", width=2.5),
        marker=dict(color="#4f8ef7", size=7),
    )
    st.plotly_chart(fig3, use_container_width=True)
