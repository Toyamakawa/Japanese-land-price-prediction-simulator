"""
日本地価予測シミュレーター
都道府県・市区町村・築年数・面積から不動産単価・総額を推定します。
起動時に内部でダミーデータを自動生成しランダムフォレストで学習します。
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
import plotly.express as px
import plotly.graph_objects as go

# ────────────────────────────────────────────────
#  ページ設定
# ────────────────────────────────────────────────
st.set_page_config(
    page_title="日本地価予測シミュレーター",
    page_icon="🏠",
    layout="wide",
)

# ────────────────────────────────────────────────
#  都道府県・市区町村データ（価格倍率付き）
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
#  データ生成 & モデル学習（起動時1回のみ実行）
# ────────────────────────────────────────────────
@st.cache_resource(show_spinner="データ生成・モデル学習中...")
def build_model_and_data():
    rng = np.random.default_rng(42)
    rows = []
    n_prefs = len(PREFECTURE_DATA)
    rows_per_pref = max(1, 1000 // n_prefs)

    for pref, info in PREFECTURE_DATA.items():
        base = info["base"]
        cities = info["cities"]
        city_names = list(cities.keys())

        for _ in range(rows_per_pref):
            city = rng.choice(city_names)
            city_mult = cities[city]
            age = int(rng.integers(0, 51))
            area = float(rng.uniform(20, 200))

            # 築年数：新築ほど高い（最大40%減）
            age_factor = max(0.60, 1.0 - age * 0.009)
            # 面積：広いほど単価が若干下がる（スケールメリット）
            area_factor = max(0.80, 1.0 - (area - 20) * 0.0008)
            noise = float(rng.normal(1.0, 0.11))
            noise = max(0.70, min(noise, 1.40))

            price_per_sqm = base * city_mult * age_factor * area_factor * noise
            price_per_sqm = max(40_000.0, price_per_sqm)

            rows.append(
                {
                    "都道府県": pref,
                    "市区町村": city,
                    "築年数": age,
                    "面積": round(area, 1),
                    "単価": round(price_per_sqm, 0),
                }
            )

    df = pd.DataFrame(rows)

    # ── エンコード ──────────────────────────────
    le_pref = LabelEncoder().fit(df["都道府県"])
    le_city = LabelEncoder().fit(df["市区町村"])

    df_enc = df.copy()
    df_enc["都道府県_enc"] = le_pref.transform(df["都道府県"])
    df_enc["市区町村_enc"] = le_city.transform(df["市区町村"])

    X = df_enc[["都道府県_enc", "市区町村_enc", "築年数", "面積"]]
    y = df_enc["単価"]

    # ── ランダムフォレスト学習 ──────────────────
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)

    # モデル精度指標
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)

    return model, le_pref, le_city, df, r2, mae


model, le_pref, le_city, df, r2, mae = build_model_and_data()


# ────────────────────────────────────────────────
#  ヘッダー
# ────────────────────────────────────────────────
st.title("🏠 日本地価予測シミュレーター")
st.markdown(
    "都道府県・市区町村・築年数・面積を選択するだけで、"
    "不動産の**推定単価**と**推定総額**をリアルタイムで表示します。"
)
st.divider()

# ────────────────────────────────────────────────
#  サイドバー：入力フォーム
# ────────────────────────────────────────────────
with st.sidebar:
    st.header("📋 物件情報を入力")

    selected_pref = st.selectbox(
        "都道府県",
        list(PREFECTURE_DATA.keys()),
        index=0,
    )

    city_options = list(PREFECTURE_DATA[selected_pref]["cities"].keys())
    selected_city = st.selectbox(
        "市区町村",
        city_options,
        index=0,
    )

    st.markdown("---")

    age = st.slider(
        "築年数（年）",
        min_value=0,
        max_value=50,
        value=10,
        step=1,
        format="%d年",
    )

    area = st.number_input(
        "面積（㎡）",
        min_value=10.0,
        max_value=1_000.0,
        value=70.0,
        step=0.5,
        format="%.1f",
    )

    st.markdown("---")
    st.caption(f"📊 学習データ：{len(df):,} 件 | R² = {r2:.3f} | MAE ≈ {mae:,.0f} 円/㎡")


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
#  結果表示
# ────────────────────────────────────────────────
st.subheader("💰 推定価格")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(
        label="推定合計価格",
        value=f"¥ {total_price:,.0f}",
        delta=f"≈ {total_price / 10_000:.0f} 万円",
    )
with col2:
    st.metric(
        label="1㎡あたり単価",
        value=f"¥ {price_per_sqm:,.0f} / ㎡",
    )
with col3:
    st.metric(
        label="対象物件",
        value=f"{selected_pref} {selected_city}",
        delta=f"築{age}年 / {area:.1f}㎡",
    )

# 大きな金額バナー
st.markdown(
    f"""
    <div style="
        background: linear-gradient(135deg, #1a73e8, #0d47a1);
        border-radius: 12px;
        padding: 28px 32px;
        text-align: center;
        color: white;
        margin: 16px 0;
    ">
        <p style="font-size: 1.1rem; margin: 0; opacity: 0.85;">推定合計価格</p>
        <p style="font-size: 3.2rem; font-weight: 700; margin: 4px 0; letter-spacing: 1px;">
            ¥ {total_price:,.0f}
        </p>
        <p style="font-size: 1.3rem; margin: 0; opacity: 0.85;">
            （約 {total_price / 10_000:.0f} 万円）
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ────────────────────────────────────────────────
#  グラフ
# ────────────────────────────────────────────────
st.subheader("📈 地価の傾向分析")

tab1, tab2, tab3 = st.tabs(
    ["都道府県別 平均単価", "選択都道府県の市区町村別単価", "築年数と単価の関係"]
)

# ── タブ1：都道府県別 ────────────────────────────
with tab1:
    pref_avg = (
        df.groupby("都道府県")["単価"]
        .mean()
        .reset_index()
        .rename(columns={"単価": "平均単価（円/㎡）"})
        .sort_values("平均単価（円/㎡）", ascending=False)
    )

    # 選択都道府県をハイライト
    pref_avg["色"] = pref_avg["都道府県"].apply(
        lambda x: "選択中" if x == selected_pref else "その他"
    )

    fig1 = px.bar(
        pref_avg,
        x="都道府県",
        y="平均単価（円/㎡）",
        color="色",
        color_discrete_map={"選択中": "#1a73e8", "その他": "#90caf9"},
        title="都道府県別 平均地価（1㎡あたり）",
        labels={"都道府県": "都道府県", "平均単価（円/㎡）": "平均単価（円/㎡）"},
        height=420,
    )
    fig1.update_layout(
        xaxis_tickangle=-45,
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(tickformat=","),
    )
    fig1.update_traces(hovertemplate="%{x}<br>¥%{y:,.0f}/㎡<extra></extra>")
    st.plotly_chart(fig1, use_container_width=True)

# ── タブ2：選択都道府県の市区町村別 ──────────────
with tab2:
    city_df = df[df["都道府県"] == selected_pref]
    city_avg = (
        city_df.groupby("市区町村")["単価"]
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
        color_discrete_map={"選択中": "#e53935", "その他": "#ef9a9a"},
        title=f"{selected_pref} の市区町村別 平均地価",
        height=420,
    )
    fig2.update_layout(
        xaxis_tickangle=-30,
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(tickformat=","),
    )
    fig2.update_traces(hovertemplate="%{x}<br>¥%{y:,.0f}/㎡<extra></extra>")
    st.plotly_chart(fig2, use_container_width=True)

# ── タブ3：築年数 vs 単価 ──────────────────────
with tab3:
    # 選択都道府県のデータで築年数ごとの平均単価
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

    # 現在の築年数を縦線で表示
    fig3.add_vline(
        x=age,
        line_dash="dash",
        line_color="#1a73e8",
        annotation_text=f"現在の築年数: {age}年",
        annotation_position="top right",
    )
    fig3.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(tickformat=","),
    )
    fig3.update_traces(
        hovertemplate="築%{x}年<br>¥%{y:,.0f}/㎡<extra></extra>",
        line_color="#e53935",
    )
    st.plotly_chart(fig3, use_container_width=True)

# ────────────────────────────────────────────────
#  補足情報
# ────────────────────────────────────────────────
st.divider()
with st.expander("ℹ️ このアプリについて"):
    st.markdown(
        """
        **データについて**
        - アプリ起動時に主要都市を含む約 **1,000件** のリアルなダミーデータを内部生成します。
        - 外部APIへのアクセスは一切行いません。すべてブラウザ（サーバー）内で完結します。

        **予測モデル**
        - アルゴリズム：**ランダムフォレスト回帰**（決定木 200本）
        - 特徴量：都道府県（ラベルエンコード）、市区町村（ラベルエンコード）、築年数、面積
        - 目的変数：1㎡あたり地価（円）

        **価格の根拠**
        - 各都道府県のベース単価 × 市区町村倍率 × 築年数割引 × 面積スケール係数 + ランダムノイズ
        - あくまで学習用シミュレーターです。実際の取引価格とは異なります。
        """
    )
