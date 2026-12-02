import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


TEAL = "#087F78"
AMBER = "#C57A2B"
SLATE = "#78879A"


def thousands(price):
    return f"{price / 1000:,.1f}".replace(",", " ").removesuffix(".0").replace(".", ",")


def show_market(train):
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("#### Распределение цен")
        prices = train["selling_price"] / 1000
        edges = np.geomspace(prices.min(), prices.max(), 29)
        counts, _ = np.histogram(prices, bins=edges)
        bins = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts})
        scale = alt.Scale(type="log", domain=[float(edges[0]), float(edges[-1])], nice=False)
        bars = alt.Chart(bins).mark_bar(color=TEAL, binSpacing=1).encode(
            x=alt.X("start:Q", bin="binned", title="Цена, тыс. ₹ · логарифмическая шкала",
                    scale=scale, axis=alt.Axis(values=[30, 100, 300, 1000, 3000, 10000], format="~g")),
            x2="end:Q",
            y=alt.Y("count:Q", title="Число машин"),
            tooltip=[alt.Tooltip("start:Q", title="От, тыс. ₹", format=".1f"),
                     alt.Tooltip("end:Q", title="До, тыс. ₹", format=".1f"),
                     alt.Tooltip("count:Q", title="Машин")],
        )
        median = prices.median()
        line = alt.Chart(pd.DataFrame({"median": [median]})).mark_rule(
            color=AMBER, strokeDash=[5, 3], size=2
        ).encode(x=alt.X("median:Q", scale=scale))
        caption = f"Пунктиром отмечена медиана — {thousands(median * 1000)} тыс. ₹."
        st.altair_chart((bars + line).properties(height=215), width="stretch",
                        alt="Распределение цен обучающей выборки. " + caption)
        st.caption(caption)

    with right:
        st.markdown("#### Цены по типу коробки")
        by_gearbox = train.groupby("transmission")["selling_price"]
        groups = by_gearbox.quantile([0.25, 0.5, 0.75]).unstack() / 1000
        groups.columns = ["q1", "median", "q3"]
        groups["count"] = by_gearbox.size()
        groups.index = groups.index.map({"Automatic": "Автомат", "Manual": "Механика"})
        groups = groups.rename_axis("gearbox").reset_index()
        base = alt.Chart(groups).encode(
            y=alt.Y("gearbox:N", title=None, sort=["Автомат", "Механика"]),
            tooltip=[alt.Tooltip("gearbox:N", title="Коробка"),
                     alt.Tooltip("count:Q", title="Машин"),
                     alt.Tooltip("q1:Q", title="25-й процентиль, тыс. ₹", format=".1f"),
                     alt.Tooltip("median:Q", title="Медиана, тыс. ₹", format=".1f"),
                     alt.Tooltip("q3:Q", title="75-й процентиль, тыс. ₹", format=".1f")],
        )
        band = base.mark_bar(color=TEAL, opacity=0.35, size=16, cornerRadius=4).encode(
            x=alt.X("q1:Q", title="Цена, тыс. ₹", scale=alt.Scale(zero=True)), x2="q3:Q",
        )
        point = base.mark_point(color=TEAL, size=125, filled=True).encode(x="median:Q")
        labels = base.mark_text(dy=-17, fontSize=13, color=SLATE).encode(
            x="median:Q", text=alt.Text("median:Q", format="~g")
        )
        caption = "Точка — медиана. Полоса охватывает средние 50% цен в каждой группе."
        st.altair_chart((band + point + labels).properties(height=215), width="stretch",
                        alt="Медианы цен автоматов и механики и диапазоны средних 50% цен.")
        st.caption(caption)


def show_weights(model, labels):
    names = model.named_steps["preprocessor"].get_feature_names_out()
    weights = pd.Series(model.named_steps["ridge"].coef_ / 1000, index=names)
    weights = weights.sort_values(key=abs, ascending=False)
    data = pd.DataFrame({"feature": weights.index.map(labels), "weight": weights.values})
    top = data.head(8)

    st.markdown("#### Самые большие коэффициенты Ridge")
    st.caption("На графике восемь признаков с наибольшими весами по модулю. "
               "Вес показывает изменение прогноза в тыс. ₹ при увеличении признака "
               "на одно стандартное отклонение при прочих равных. Категории закодированы как 0 или 1 и тоже стандартизированы.")
    bars = alt.Chart(top).mark_bar(size=16, cornerRadius=2).encode(
        y=alt.Y("feature:N", title=None, sort=top["feature"].tolist(),
                axis=alt.Axis(labelLimit=200)),
        x=alt.X("weight:Q", title="Коэффициент, тыс. ₹", scale=alt.Scale(zero=True)),
        color=alt.condition(alt.datum.weight >= 0, alt.value(TEAL), alt.value(AMBER)),
        tooltip=[alt.Tooltip("feature:N", title="Признак"),
                 alt.Tooltip("weight:Q", title="Вес, тыс. ₹", format="+.1f")],
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color=SLATE).encode(x="zero:Q")
    st.altair_chart((bars + zero).properties(height=260), width="stretch",
                    alt="Восемь наибольших по модулю весов Ridge. Полный список доступен в таблице ниже.")
    with st.expander("Все коэффициенты"):
        st.dataframe(data.rename(columns={"feature": "Признак", "weight": "Вес, тыс. ₹"}),
                     hide_index=True, width="stretch",
                     column_config={"Вес, тыс. ₹": st.column_config.NumberColumn(format="%.1f")})


def show_market_patterns(train):
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("#### Как меняется цена по годам выпуска")
        by_year = train.groupby("year")["selling_price"]
        years = by_year.quantile([0.25, 0.5, 0.75]).unstack().div(1000)
        years.columns = ["q1", "median", "q3"]
        years["count"] = by_year.size()
        years = years.loc[years["count"] >= 20].reset_index()
        base = alt.Chart(years).encode(
            x=alt.X("year:Q", title="Год выпуска", scale=alt.Scale(zero=False, nice=False),
                    axis=alt.Axis(format="d", tickMinStep=1, tickCount=6)),
        )
        band = base.mark_area(color=TEAL, opacity=0.22).encode(
            y=alt.Y("q1:Q", title="Цена, тыс. ₹"), y2="q3:Q",
        )
        line = base.mark_line(color=TEAL, strokeWidth=2).encode(y="median:Q")
        points = base.mark_circle(color=TEAL, size=45, opacity=1).encode(
            y="median:Q",
            tooltip=[alt.Tooltip("year:Q", title="Год выпуска", format="d"),
                     alt.Tooltip("count:Q", title="Машин"),
                     alt.Tooltip("median:Q", title="Медиана, тыс. ₹", format="~g"),
                     alt.Tooltip("q1:Q", title="25-й процентиль, тыс. ₹", format="~g"),
                     alt.Tooltip("q3:Q", title="75-й процентиль, тыс. ₹", format="~g")],
        )
        st.altair_chart((band + line + points).properties(height=225), width="stretch",
                        alt="Медианная цена по годам выпуска и диапазон средних 50% цен.")
        first, last = years.iloc[0], years.iloc[-1]
        st.caption(f"Медиана машин {int(first.year)} года — {thousands(first['median'] * 1000)} тыс. ₹, "
                   f"{int(last.year)} года — {thousands(last['median'] * 1000)} тыс. ₹. "
                   "Полоса охватывает средние 50% цен. В каждом показанном году хотя бы 20 машин.")

    with right:
        st.markdown("#### Медианная цена по пробегу, тыс. ₹")
        cohorts = ["До 2010", "2010–2014", "2015–2020"]
        mileage_bins = ["До 50", "50–<100", "100–<150", "От 150"]
        cohort = pd.cut(train["year"], [-np.inf, 2009, 2014, 2020], labels=cohorts)
        mileage = pd.cut(train["km_driven"], [0, 50000, 100000, 150000, np.inf],
                         labels=mileage_bins, right=False)
        cells = train.groupby([cohort.rename("cohort"), mileage.rename("mileage")],
                              observed=True)["selling_price"].agg(["median", "size"]).reset_index()
        cells["median"] /= 1000
        base = alt.Chart(cells).encode(
            x=alt.X("mileage:N", title="Пробег, тыс. км", sort=mileage_bins, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("cohort:N", title="Год выпуска", sort=cohorts),
            tooltip=[alt.Tooltip("cohort:N", title="Год выпуска"), alt.Tooltip("mileage:N", title="Пробег, тыс. км"),
                     alt.Tooltip("median:Q", title="Медиана, тыс. ₹", format="~g"),
                     alt.Tooltip("size:Q", title="Машин")],
        )
        heat = base.mark_rect().encode(
            color=alt.Color("median:Q", scale=alt.Scale(zero=False, range=["#d4eeeb", "#085651"]), legend=None),
        )
        middle = (cells["median"].min() + cells["median"].max()) / 2
        labels = base.mark_text(fontSize=13, fontWeight="bold").encode(
            text=alt.Text("median:Q", format="~g"),
            color=alt.condition(alt.datum.median >= middle, alt.value("#ffffff"), alt.value("#102d32")),
        )
        recent = cells.loc[cells["cohort"] == cohorts[-1], "median"]
        caption = (f"У машин 2015–2020 годов медианы по пробегу лежат между "
                   f"{thousands(recent.min() * 1000)} и {thousands(recent.max() * 1000)} тыс. ₹. "
                   "Наведи курсор на ячейку, чтобы увидеть число машин.")
        st.altair_chart((heat + labels).properties(height=225), width="stretch",
                        alt="Медианы цен по четырём интервалам пробега и трём группам годов выпуска. " + caption)
        st.caption(caption)


def show_test_errors(test):
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("#### Прогноз и фактическая цена")
        cars = test[["name", "year", "selling_price", "prediction"]].copy()
        cars["actual_k"] = cars["selling_price"] / 1000
        cars["predicted_k"] = cars["prediction"] / 1000
        limit = float(cars[["actual_k", "predicted_k"]].max().max())
        scale = alt.Scale(type="symlog", constant=200)
        ticks = [0, 250, 500, 1000, 3000, 6000]
        x = alt.X("actual_k:Q", title="Фактическая цена, тыс. ₹", scale=scale,
                  axis=alt.Axis(values=ticks, format="d"))
        y = alt.Y("predicted_k:Q", title="Прогноз, тыс. ₹", scale=scale,
                  axis=alt.Axis(values=[-250, *ticks], format="d", labelOverlap=False))
        points = alt.Chart(cars).mark_circle(size=25, opacity=0.55).encode(
            x=x, y=y,
            color=alt.condition(alt.datum.predicted_k < 0, alt.value(AMBER), alt.value(TEAL)),
            tooltip=[alt.Tooltip("name:N", title="Автомобиль"),
                     alt.Tooltip("year:O", title="Год выпуска"),
                     alt.Tooltip("selling_price:Q", title="Фактическая цена, ₹", format=",.0f"),
                     alt.Tooltip("prediction:Q", title="Прогноз, ₹", format=",.0f")],
        )
        equality = pd.DataFrame({"actual_k": [0, limit], "predicted_k": [0, limit]})
        diagonal = alt.Chart(equality).mark_line(color=SLATE, strokeDash=[5, 3]).encode(x=x, y=y)
        zero = alt.Chart(pd.DataFrame({"predicted_k": [0]})).mark_rule(color=SLATE, opacity=0.5).encode(y=y)
        st.altair_chart((zero + diagonal + points).properties(height=270), width="stretch",
                        alt="Тестовые машины по фактической и предсказанной цене. Пунктир показывает точное совпадение.")
        st.caption("Выше пунктира цена завышена, ниже — занижена. Обе шкалы растянуты у нуля. "
                   "Оранжевым отмечены отрицательные прогнозы.")

    with right:
        st.markdown("#### Где прогноз попал в ±10%")
        labels = ["До 250", "250–<500", "500–<1 000", "От 1 000"]
        price_group = pd.cut(test["selling_price"], bins=[0, 250000, 500000, 1000000, np.inf],
                             labels=labels, right=False)
        groups = test.groupby(price_group, observed=True)["within_ten"].agg(count="size", hits="sum")
        groups = groups.rename_axis("group").reset_index()
        groups["share"] = groups["hits"] / groups["count"]
        groups["percent"] = groups["share"].map(lambda value: f"{value:.1%}".replace(".", ","))
        base = alt.Chart(groups).encode(
            y=alt.Y("group:N", title="Фактическая цена, тыс. ₹", sort=labels),
            x=alt.X("share:Q", title="Доля машин в группе", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("group:N", title="Цена, тыс. ₹"),
                     alt.Tooltip("count:Q", title="Машин в группе"),
                     alt.Tooltip("hits:Q", title="В пределах ±10%"),
                     alt.Tooltip("percent:N", title="Доля")],
        )
        bars = base.mark_bar(color=TEAL, size=22, cornerRadiusEnd=2)
        values = base.mark_text(align="left", dx=5, color=SLATE).encode(text="percent:N")
        average = test["within_ten"].mean()
        reference = alt.Chart(pd.DataFrame({"average": [average]})).mark_rule(
            color=AMBER, strokeDash=[5, 3]
        ).encode(x="average:Q")
        st.altair_chart((bars + reference + values).properties(height=270), width="stretch",
                        alt="Доля прогнозов в пределах десяти процентов от фактической цены в каждой ценовой группе.")
        strongest = groups.loc[groups["share"].idxmax()]
        overall = f"{average:.1%}".replace(".", ",")
        st.caption(f"Лучший результат в группе {strongest['group']} тыс. ₹ — "
                   f"{strongest['hits']} из {strongest['count']} машин. Пунктир — {overall} по всему тесту.")
