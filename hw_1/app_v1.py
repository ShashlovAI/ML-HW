import pickle
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(layout="wide")
st.title("Оценка стоимости автомобиля")
estimate_tab, charts_tab, model_tab = st.tabs(["Расчёт цены", "Цены в данных", "Коэффициенты модели"])

model_path = Path(__file__).resolve().parent / "model.pickle"

with model_path.open("rb") as file:
    model = pickle.load(file)

with estimate_tab.form("car_form"):
    year = st.number_input("Год выпуска", min_value=1983, max_value=2020, value=2014)
    km_driven = st.number_input("Пробег, км", min_value=0, value=70000, step=1000)
    engine = st.number_input("Объём двигателя, см³", min_value=1, value=1248)
    max_power = st.number_input("Мощность, bhp", min_value=0.0, value=81.86)
    mileage = st.number_input("Экономичность, км/л или км/кг", min_value=0.0, value=19.37)

    fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "LPG", "CNG"])
    seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
    transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
    owner = st.selectbox("Владение", [
        "First Owner", "Second Owner", "Third Owner",
        "Fourth & Above Owner", "Test Drive Car",
    ])
    seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)

    submitted = st.form_submit_button("Рассчитать цену")

if submitted:
    car = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
    }])

    price = model.predict(car)[0]
    estimate_tab.metric("Прогноз цены", f"{price:,.0f} ₹")

@st.cache_data
def load_eda_data():
    url = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
    train = pd.read_csv(url)
    feature_columns = train.columns.drop("selling_price")
    return train.drop_duplicates(subset=feature_columns, keep="first")


def show_chart(fig, ax, grid_axis="y", width="stretch"):
    ink = "#d5dce4" if st.context.theme.type == "dark" else "#334155"
    ax.tick_params(axis="both", colors=ink, labelsize=10, length=0)
    ax.xaxis.label.set_color(ink)
    ax.yaxis.label.set_color(ink)
    for label in ax.texts:
        label.set_color(ink)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#8997a5", alpha=0.22)
    sns.despine(ax=ax, left=True, bottom=True)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    st.pyplot(fig, width=width)
    plt.close(fig)


def price_label(value):
    return f"{value:g}".replace(".", ",")


train_eda = load_eda_data()
train_eda["price_thousands"] = train_eda["selling_price"] / 1000
prices = train_eda["price_thousands"]
blue = "#428bb1"
orange = "#d48a42"

charts_tab.caption(f"Подержанные автомобили в Индии. После удаления повторов осталось {len(train_eda):,} машин.".replace(",", " "))
distribution, gearbox = charts_tab.columns(2)
years, mileage_groups = charts_tab.columns(2)

with distribution.container(border=True):
    st.markdown("#### Распределение цен")
    fig, ax = plt.subplots(figsize=(5.6, 2.6), layout="constrained")
    sns.histplot(x=prices, bins=30, log_scale=True, color=blue, ax=ax)
    low, median, high = prices.quantile([0.25, 0.5, 0.75])
    ax.axvline(median, color=orange, linestyle="--", linewidth=2)
    ax.set_xticks([30, 100, 300, 1000, 3000, 10000], ["30", "100", "300", "1 000", "3 000", "10 000"])
    ax.set(xlabel="Цена, тыс. ₹ · логарифмическая шкала", ylabel="Число машин")
    show_chart(fig, ax)
    st.caption(f"Пунктир — медиана, {price_label(median)} тыс. ₹. Половина машин стоила "
               f"от {price_label(low)} до {price_label(high)} тыс. ₹.")

with gearbox.container(border=True):
    st.markdown("#### Цена и коробка передач")
    fig, ax = plt.subplots(figsize=(5.6, 2.6), layout="constrained")
    order = ["Manual", "Automatic"]
    sns.boxplot(data=train_eda, x="transmission", y="price_thousands", order=order, color=blue,
                width=0.45, fliersize=2, linecolor="#8494a0", ax=ax)
    ax.set(yscale="log", xlabel=None, ylabel="Цена, тыс. ₹ · лог. шкала")
    ax.set_xticks([0, 1], ["Механика", "Автомат"])
    ax.set_yticks([30, 100, 300, 1000, 3000, 10000], ["30", "100", "300", "1 000", "3 000", "10 000"])
    show_chart(fig, ax)
    medians = train_eda.groupby("transmission")["price_thousands"].median()
    st.caption(f"Медиана у механики — {price_label(medians['Manual'])} тыс. ₹, "
               f"у автомата — {price_label(medians['Automatic'])} тыс. ₹. Прямоугольники показывают средние 50% цен.")

with years.container(border=True):
    st.markdown("#### Цена и год выпуска")
    by_year = train_eda.groupby("year")["price_thousands"]
    quartiles = by_year.quantile([0.25, 0.5, 0.75]).unstack()
    quartiles = quartiles[by_year.size() >= 20]
    fig, ax = plt.subplots(figsize=(5.6, 2.6), layout="constrained")
    ax.fill_between(quartiles.index, quartiles[0.25], quartiles[0.75], color=blue, alpha=0.22)
    ax.plot(quartiles.index, quartiles[0.5], color=blue, marker="o", markersize=3)
    ax.set_xticks(quartiles.index[::3])
    ax.set(xlabel="Год выпуска · от 20 машин за год", ylabel="Цена, тыс. ₹", ylim=(0, None))
    show_chart(fig, ax)
    st.caption(f"Медиана у машин 2010 года — {price_label(quartiles.loc[2010, 0.5])} тыс. ₹, "
               f"2019 года — {price_label(quartiles.loc[2019, 0.5])} тыс. ₹. Полоса — средние 50% цен.")

with mileage_groups.container(border=True):
    st.markdown("#### Цена и пробег")
    groups = pd.cut(train_eda["km_driven"], bins=[0, 50000, 100000, 150000, float("inf")],
                    labels=["До 50", "50–100", "100–150", "От 150"], right=False)
    medians = prices.groupby(groups, observed=True).median()
    fig, ax = plt.subplots(figsize=(5.6, 2.6), layout="constrained")
    bars = ax.barh(medians.index.astype(str), medians, color=blue, height=0.6)
    ax.bar_label(bars, labels=[price_label(v) for v in medians], padding=4)
    ax.invert_yaxis()
    ax.set(xlabel="Медианная цена, тыс. ₹", ylabel="Пробег, тыс. км", xlim=(0, medians.max() * 1.2))
    show_chart(fig, ax, grid_axis="x")
    st.caption(f"При пробеге до 50 тыс. км медиана — {price_label(medians.iloc[0])} тыс. ₹, "
               f"от 150 тыс. км — {price_label(medians.iloc[-1])} тыс. ₹. В группах машины разных годов выпуска.")

preprocessor = model.named_steps["preprocessor"]
ridge = model.named_steps["ridge"]

weights = pd.Series(ridge.coef_, index=preprocessor.get_feature_names_out())
weights = weights.sort_values(key=abs)

with model_tab:
    st.subheader("Коэффициенты Ridge")
    st.caption("Восемь самых больших коэффициентов по модулю. Справа от нуля прогноз растёт, слева — снижается.")
    top = weights.tail(8) / 1000
    labels = {"max_power": "Мощность", "year": "Год выпуска", "owner_Test Drive Car": "Тест-драйв",
              "transmission_Manual": "Механика", "seats_4": "4 места", "engine": "Объём двигателя",
              "mileage": "Экономичность", "seller_type_Individual": "Частный продавец"}
    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
    ax.barh(top.rename(index=labels).index, top, color=[blue if v >= 0 else orange for v in top])
    ax.axvline(0, color="#8494a0", linewidth=1)
    ax.set(xlabel="Коэффициент после стандартизации, тыс. ₹")
    show_chart(fig, ax, grid_axis="x", width=720)
    with st.expander("Все коэффициенты"):
        table = weights.iloc[::-1].div(1000).rename("Коэффициент, тыс. ₹").rename_axis("Признак")
        st.dataframe(table.round(1))

